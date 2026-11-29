/* wubu_cuda_f16.cu -- the resident single-f16 dense lane, split out of wubu_cuda_quant.cu.
 *
 * cuBLAS matvec/GEMM over a resident fp16 copy of the dense weights: the tier that measured
 * 23.5-24.4 ms/token for the whole 3.22 GB set at 132-137 GB/s, against 80-100 ms reading the
 * quantised weights from DRAM on the CPU (commit 794216dc). It has its own 4096-slot table and
 * no dependency on the quant kernels, which is what made it the cleanest region left.
 */
#include "wubu_cuda_shared.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- f16 DENSE LANE: resident single-f16 matvec via cuBLAS (f16 x f16 -> f32 accum). ----
 * The fast lane: the engine hands us the PRE-dequantized f16 weight (from the materialized set), we hold it
 * resident keyed by ident and run a pure cuBLAS GEMM at M=n_cols, N=1, K. No per-token dequant. Its own cache
 * namespace (g_f16_*) so it never collides with the quantized resident slots. */
static void   *g_f16_d[4096];
static int64_t g_f16_id[4096];
static size_t  g_f16_b[4096];
static int     g_f16_n = 0;
static size_t  g_f16_budget = 0, g_f16_used = 0;          /* bytes; 0 = unbounded */
static unsigned long long g_f16_clock = 0, g_f16_use[4096];
static long long g_f16_ups = 0, g_f16_reuse = 0, g_f16_evict = 0;
static cublasHandle_t g_f16_h = NULL;
static __half *g_f16_sx = NULL; static int g_f16_sx_cap = 0;
static float  *g_f16_sy = NULL; static int g_f16_sy_cap = 0;
/* DMA, done properly: page-LOCKED host staging + async copies on a dedicated non-blocking stream, one sync per
 * call. The old path used malloc'd (pageable) buffers and blocking cudaMemcpy, which makes the driver stage through
 * an internal pinned buffer and stalls the caller - the classic reason a small GPU GEMM measures no faster than the
 * CPU it replaces. */
static __half *g_hx_pin = NULL; static long long g_hx_pin_cap = 0;
static float  *g_hy_pin = NULL; static long long g_hy_pin_cap = 0;
static cudaStream_t g_f16_stream = NULL;
/* Fetch (or upload) the resident f16 slab for ident, applying the bounded LRU ring. Returns slot >= 0 or a negative
 * error code. Shared by the single matvec, the batched GEMM and the grouped GEMM so a group uploads each weight once. */
static int f16_slot_get(int64_t ident, const void *h_w_f16, size_t wbytes)
{
    if (!g_f16_h) { if (cublasCreate(&g_f16_h) != CUBLAS_STATUS_SUCCESS) { g_f16_h = NULL; return -2; } }
    int slot = -1;
    for (int i = 0; i < g_f16_n; ++i) if (g_f16_id[i] == ident && g_f16_b[i] == wbytes && g_f16_d[i]) { slot = i; break; }
    if (slot >= 0) { g_f16_use[slot] = ++g_f16_clock; g_f16_reuse++; }
    if (slot < 0) {
        if (!g_f16_budget) { const char *bg = getenv("IN2_F16_BUDGET_MB"); g_f16_budget = (bg && bg[0]) ? (size_t)(atof(bg)*1048576.0) : 0; }
        /* bounded VRAM ring: evict the least-recently-used slab until this one fits */
        if (g_f16_budget) {
            int guard = 0;
            while (g_f16_used + wbytes > g_f16_budget && guard++ < 4096) {
                int victim = -1; unsigned long long oldest = ~0ull;
                for (int i = 0; i < g_f16_n; ++i) if (g_f16_d[i] && g_f16_use[i] < oldest) { oldest = g_f16_use[i]; victim = i; }
                if (victim < 0) break;
                cudaDeviceSynchronize();
                cudaFree(g_f16_d[victim]); g_f16_d[victim] = NULL;
                g_f16_used -= g_f16_b[victim]; g_f16_b[victim] = 0; g_f16_id[victim] = 0; g_f16_evict++;
            }
        }
        /* reuse a freed slot if one exists, else append */
        for (int i = 0; i < g_f16_n; ++i) if (!g_f16_d[i]) { slot = i; break; }
        if (slot < 0) { if (g_f16_n >= 4096) return -3; slot = g_f16_n++; }
        /* Ordering hazard (found by test_f16_group): the GEMMs run on g_f16_stream (non-blocking) but this upload
         * uses the default stream. A blocking memcpy there does NOT order against a non-blocking stream, so a
         * mid-group cache miss could overlap pending GEMMs (measured: the 3rd op of a group came back cos 0.95 with
         * its first element correct). Drain the compute stream before touching memory on the default stream. */
        if (g_f16_stream) cudaStreamSynchronize(g_f16_stream);
        if (cudaMalloc(&g_f16_d[slot], wbytes) != cudaSuccess) { g_f16_d[slot] = NULL; return -4; }
        if (cudaMemcpy(g_f16_d[slot], h_w_f16, wbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(g_f16_d[slot]); g_f16_d[slot] = NULL; return -5;
        }
        g_f16_id[slot] = ident; g_f16_b[slot] = wbytes; g_f16_use[slot] = ++g_f16_clock;
        g_f16_used += wbytes; g_f16_ups++;
    }
    return slot;
}

/* Core: Y[M][n_cols] = X[M][K] * W[n_cols][K]^T with f16 weights resident. M==1 is the decode GEMV; M>1 is a
 * whole-prompt prefill GEMM in ONE cuBLAS call (the caller passes the full batch instead of looping tokens). */
static int f16_gemm_core(int64_t ident, const void *h_w_f16, size_t wbytes,
    const float *h_act, int M, int K, float *h_y, int n_cols)
{
    if (!h_w_f16 || !h_act || !h_y || wbytes == 0 || K <= 0 || n_cols <= 0 || M <= 0) return -1;
    int slot = f16_slot_get(ident, h_w_f16, wbytes);
    if (slot < 0) return slot;
    const long long nact = (long long) M * (long long) K;      /* activation elements (f16 on device) */
    const long long nout = (long long) n_cols * (long long) M; /* output elements (f32) */
    if (nact > (long long) g_f16_sx_cap) { if (g_f16_sx) cudaFree(g_f16_sx); if (cudaMalloc(&g_f16_sx, (size_t)nact * 2) != cudaSuccess) { g_f16_sx = NULL; g_f16_sx_cap = 0; return -6; } g_f16_sx_cap = (int) nact; }
    if (nout > (long long) g_f16_sy_cap) { if (g_f16_sy) cudaFree(g_f16_sy); if (cudaMalloc(&g_f16_sy, (size_t)nout * 4) != cudaSuccess) { g_f16_sy = NULL; g_f16_sy_cap = 0; return -7; } g_f16_sy_cap = (int) nout; }
    /* convert the f32 activations to f16 (M*K elements) into PAGE-LOCKED staging, then DMA async */
    if (nact > g_hx_pin_cap) {
        if (g_hx_pin) cudaFreeHost(g_hx_pin);
        if (cudaHostAlloc((void **) &g_hx_pin, (size_t) nact * 2, cudaHostAllocDefault) != cudaSuccess) { g_hx_pin = NULL; g_hx_pin_cap = 0; return -8; }
        g_hx_pin_cap = nact;
    }
    if (nout > g_hy_pin_cap) {
        if (g_hy_pin) cudaFreeHost(g_hy_pin);
        if (cudaHostAlloc((void **) &g_hy_pin, (size_t) nout * 4, cudaHostAllocDefault) != cudaSuccess) { g_hy_pin = NULL; g_hy_pin_cap = 0; return -8; }
        g_hy_pin_cap = nout;
    }
    if (!g_f16_stream) {
        if (cudaStreamCreateWithFlags(&g_f16_stream, cudaStreamNonBlocking) != cudaSuccess) return -8;
        cublasSetStream(g_f16_h, g_f16_stream);
    }
    for (long long i = 0; i < nact; ++i) g_hx_pin[i] = __float2half_rn(h_act[i]);
    if (cudaMemcpyAsync(g_f16_sx, g_hx_pin, (size_t) nact * 2, cudaMemcpyHostToDevice, g_f16_stream) != cudaSuccess) return -9;
    /* CUBLAS_COMPUTE_32F requires alpha/beta as FLOAT pointers, not half - a half* here reads 4 bytes from 2
     * and yields NaN (caught by the standalone DLL test, y came back all-NaN). */
    float one = 1.0f, zero = 0.0f;
    /* W is [out][in] row-major (= col-major K x n_cols, lda=K); OP_T -> C(n_cols x M) = W * X^T, which read
     * row-major is Y[M][n_cols] = X * W^T. CUBLAS_OP_N on X (col-major K x M, lda=K) folds the batch in. */
    cublasStatus_t st = cublasGemmEx(g_f16_h, CUBLAS_OP_T, CUBLAS_OP_N, n_cols, M, K,
        &one, g_f16_d[slot], CUDA_R_16F, K, g_f16_sx, CUDA_R_16F, K,
        &zero, g_f16_sy, CUDA_R_32F, n_cols, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) return -10;
    /* No explicit cudaDeviceSynchronize: cublas and this cudaMemcpy share the default stream, so the D2H copy
     * is already ordered after the GEMM. The old full-device barrier here was redundant and measured ~2x/call. */
    /* DMA back through pinned staging on the same stream, then ONE sync per call. */
    if (cudaMemcpyAsync(g_hy_pin, g_f16_sy, (size_t) nout * 4, cudaMemcpyDeviceToHost, g_f16_stream) != cudaSuccess) return -11;
    if (cudaStreamSynchronize(g_f16_stream) != cudaSuccess) return -11;
    memcpy(h_y, g_hy_pin, (size_t) nout * 4);
    return 0;
}

WUBU_EXPORT int wubu_cuda_resident_f16_matvec(int64_t ident, const void *h_w_f16, size_t wbytes,
    const float *h_act, int K, float *h_y, int n_cols)
{ return f16_gemm_core(ident, h_w_f16, wbytes, h_act, 1, K, h_y, n_cols); }

/* Batched entry: one GEMM for M tokens (prefill). x is [M][K] row-major, y is [M][n_cols] row-major. */
WUBU_EXPORT int wubu_cuda_resident_f16_gemm(int64_t ident, const void *h_w_f16, size_t wbytes,
    const float *h_acts, int M, int K, float *h_y, int n_cols)
{ return f16_gemm_core(ident, h_w_f16, wbytes, h_acts, M, K, h_y, n_cols); }

/* GROUPED entry: n_ops matvecs that share ONE activation, with a SINGLE H2D, n_ops GEMMs on device and a SINGLE D2H.
 * This is the round-trip fix: {wq,wk,wv} (and {wgate,wrel}) all consume the same input, so 3 round trips become 1.
 * h_out is n_ops contiguous blocks, block i being M*n_cols[i] floats in row-major [M][n_cols[i]]. */
static float *g_f16_gout = NULL; static long long g_f16_gout_cap = 0;
/* one device output region per op (see the per-op comment in wubu_cuda_f16_group) */
static float *g_pb[16]; static long long g_pb_cap[16];
WUBU_EXPORT int wubu_cuda_f16_group(const long long *idents, const void *const *ws, const unsigned long long *wbytes,
    const int *n_cols, int n_ops, const float *h_act, int M, int K, float *h_out)
{
    if (!idents || !ws || !wbytes || !n_cols || !h_act || !h_out || n_ops <= 0 || M <= 0 || K <= 0) return -1;
    if (!g_f16_h) { if (cublasCreate(&g_f16_h) != CUBLAS_STATUS_SUCCESS) { g_f16_h = NULL; return -2; } }
    if (!g_f16_stream) { if (cudaStreamCreateWithFlags(&g_f16_stream, cudaStreamNonBlocking) != cudaSuccess) return -8;
                         cublasSetStream(g_f16_h, g_f16_stream); }
    const long long nact = (long long) M * (long long) K;
    long long nout = 0;
    for (int i = 0; i < n_ops; ++i) { if (n_cols[i] <= 0) return -1; nout += (long long) n_cols[i] * M; }
    /* pinned staging, sized for both directions */
    if (nact > g_hx_pin_cap) {
        if (g_hx_pin) cudaFreeHost(g_hx_pin);
        if (cudaHostAlloc((void **) &g_hx_pin, (size_t) nact * 2, cudaHostAllocDefault) != cudaSuccess) { g_hx_pin = NULL; g_hx_pin_cap = 0; return -8; }
        g_hx_pin_cap = nact;
    }
    if (nout > g_hy_pin_cap) {
        if (g_hy_pin) cudaFreeHost(g_hy_pin);
        if (cudaHostAlloc((void **) &g_hy_pin, (size_t) nout * 4, cudaHostAllocDefault) != cudaSuccess) { g_hy_pin = NULL; g_hy_pin_cap = 0; return -8; }
        g_hy_pin_cap = nout;
    }
    if (nact > (long long) g_f16_sx_cap) { if (g_f16_sx) cudaFree(g_f16_sx); if (cudaMalloc(&g_f16_sx, (size_t)nact * 2) != cudaSuccess) { g_f16_sx = NULL; g_f16_sx_cap = 0; return -6; } g_f16_sx_cap = (int) nact; }
    for (long long i = 0; i < nact; ++i) g_hx_pin[i] = __float2half_rn(h_act[i]);
    if (cudaMemcpyAsync(g_f16_sx, g_hx_pin, (size_t) nact * 2, cudaMemcpyHostToDevice, g_f16_stream) != cudaSuccess) return -9;
    float one = 1.0f, zero = 0.0f;
    long long offs[16], off = 0;
    for (int i = 0; i < n_ops && i < 16; ++i) { offs[i] = off; off += (long long) n_cols[i] * M; }
    for (int i = 0; i < n_ops; ++i) {
        int slot = f16_slot_get(idents[i], ws[i], (size_t) wbytes[i]);
        if (slot < 0) return slot;
        /* One device region PER OP. Writing several different-width ops into ONE buffer (changing ldc at a non-zero
         * offset) silently dropped the tail of the narrower op on this driver: test_f16_group reported op2
         * (n_cols=1536) cos=0.953 with the last ~150 elements wrong, non-deterministically, while compute-sanitizer
         * found no memory error - cuBLAS just did not write them. Separate allocations remove that hazard. */
        const long long bytes_i = (long long) n_cols[i] * M * 4;
        if (i >= 16) return -1;
        if (bytes_i > g_pb_cap[i]) {
            if (g_pb[i]) { cudaStreamSynchronize(g_f16_stream); cudaFree(g_pb[i]); }
            if (cudaMalloc(&g_pb[i], (size_t) bytes_i) != cudaSuccess) { g_pb[i] = NULL; g_pb_cap[i] = 0; return -7; }
            g_pb_cap[i] = bytes_i;
        }
        cublasStatus_t st = cublasGemmEx(g_f16_h, CUBLAS_OP_T, CUBLAS_OP_N, n_cols[i], M, K,
            &one, g_f16_d[slot], CUDA_R_16F, K, g_f16_sx, CUDA_R_16F, K,
            &zero, g_pb[i], CUDA_R_32F, n_cols[i], CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) return -10;
    }
    /* Drain ALL work, then copy each op's region straight into the caller's buffer. One sync per GROUP (not per op),
     * so the round-trip win stands. */
    if (cudaDeviceSynchronize() != cudaSuccess) return -11;
    for (int i = 0; i < n_ops; ++i) {
        const size_t nb = (size_t) n_cols[i] * M * 4;
        if (cudaMemcpy(h_out + offs[i], g_pb[i], nb, cudaMemcpyDeviceToHost) != cudaSuccess) return -11;
    }
    return 0;
}

/* Stats for the bounded f16 VRAM ring + a VRAM probe, so the engine/tests can report residency and thrash. */
WUBU_EXPORT int wubu_cuda_f16_stats(long long *ups, long long *reuse, long long *evict, long long *used_mb, int *slabs)
{
    if (ups) *ups = g_f16_ups; if (reuse) *reuse = g_f16_reuse; if (evict) *evict = g_f16_evict;
    if (used_mb) *used_mb = (long long)(g_f16_used / 1048576); if (slabs) *slabs = g_f16_n;
    return 0;
}
WUBU_EXPORT int wubu_cuda_vram_free_mb(void)
{
    size_t fr, tot; if (cudaMemGetInfo(&fr, &tot) != cudaSuccess) return -1; return (int)(fr / 1048576);
}
