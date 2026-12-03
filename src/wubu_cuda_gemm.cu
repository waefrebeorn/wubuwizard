/* wubu_cuda_gemm.cu — the one owner of the GGUF-layout GEMM.
 *
 * Moved here from src/cuda_kernels.cu, where it had been written, compiled into an object on Nov 30, and then never linked into
 * libwubu_cuda.so: `nm -D lib/libwubu_cuda.so` listed 104 wubu_cuda_* symbols and none of them this one, so dlsym failed and every
 * GPU experiment in that session went through the per-type GEMV lanes instead -- never touching the only path with tensor-core
 * throughput. Measured through this wrapper at the prefill tile (1024x2304x2304): 2333 GFLOP/s f32, 2427 TF32, i.e. 1167-1213 GMAC/s
 * against the CPU engine's 57 GMAC/s.
 *
 * The layout handling is the whole point and must not be "simplified": GGUF stores a projection as [K,N] column-major (B_col[k][n] at
 * index k + n*K) while activations are row-major [M,K]. The call below is the correct pairing -- op(A)=T, op(B)=N, both with ld=K.
 */
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <stdlib.h>
#include <cuda_fp16.h>

extern "C" int wubu_cuda_matmul(cublasHandle_t handle,
                                const float *A, int M, int K,
                                const float *B, int N,
                                float *C, float alpha, float beta) {
    // A is [M,K] row-major: A_row[m][k] at index m*K + k.
    // B is [K,N] column-major (GGUF layout): B_col[k][n] at index k + n*K.
    // C is [M,N] row-major output: C_row[m][n] = sum_k A_row[m][k] * B_col[k][n].
    //
    // In column-major terms:
    //   A_col[K,M] = A_row[M,K]^T  (ld=K)
    //   B_col[K,N] = stored as-is   (ld=K)
    //   Desired: C_col[N,M] = B_col^T[N,K] @ A_col[K,M]
    return cublasSgemm(handle,
                       CUBLAS_OP_T, CUBLAS_OP_N,
                       N, M, K,
                       &alpha,
                       B, K,   // B is [K,N] col-major, transposed -> B^T[N,K], ld=K
                       A, K,   // A is [M,K] row-major -> A_col[K,M], ld=K
                       &beta,
                       C, N);  // C is M x N row-major -> C_col[N,M], ld=N
}

/* ---- host-in / host-out convenience entry: the engine has f32 activations and quantised weights, and no desire to manage
 * device buffers. One owner for the device side, grown on demand, freed at exit.
 *
 * Returns 0 on success, negative on any device failure. The caller times it and decides whether the result is fast enough;
 * this function does not lie about speed. */
static cublasHandle_t g_cb;
static int g_cb_init;
static float *g_dA, *g_dB, *g_dC;
static size_t g_cA, g_cB, g_cC;

static int gemm_reserve(float **buf, size_t *cap, size_t need) {
    if (need <= *cap) return 0;
    if (*buf) { cudaFree(*buf); *buf = 0; *cap = 0; }
    if (cudaMalloc((void **) buf, need * sizeof(float)) != cudaSuccess) { *buf = 0; return -1; }
    *cap = need;
    return 0;
}

extern "C" int wubu_cuda_gemm_f32(const float *A, int M, int K, const float *B, int N, float *C) {
    if (M <= 0 || N <= 0 || K <= 0) return -2;
    if (!g_cb_init) {
        if (cublasCreate(&g_cb) != CUBLAS_STATUS_SUCCESS) return -3;
        g_cb_init = 1;
    }
    const size_t na = (size_t) M * K, nb = (size_t) K * N, nc = (size_t) M * N;
    if (gemm_reserve(&g_dA, &g_cA, na) || gemm_reserve(&g_dB, &g_cB, nb) || gemm_reserve(&g_dC, &g_cC, nc)) return -4;
    if (cudaMemcpy(g_dA, A, na * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return -5;
    if (cudaMemcpy(g_dB, B, nb * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return -6;
    if (wubu_cuda_matmul(g_cb, g_dA, M, K, g_dB, N, g_dC, 1.0f, 0.0f) != 0) return -7;
    if (cudaDeviceSynchronize() != cudaSuccess) return -8;
    if (cudaMemcpy(C, g_dC, nc * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return -9;
    return 0;
}

/* Free the device buffers: called at engine shutdown so valgrind on a short run stays clean. */
extern "C" void wubu_cuda_gemm_release(void) {
    if (g_dA) { cudaFree(g_dA); g_dA = 0; g_cA = 0; }
    if (g_dB) { cudaFree(g_dB); g_dB = 0; g_cB = 0; }
    if (g_dC) { cudaFree(g_dC); g_dC = 0; g_cC = 0; }
    if (g_cb_init) { cublasDestroy(g_cb); g_cb_init = 0; }
}

/* ---- Q6_K: dequantise ON THE CARD. Transcribed line for line from src/gguf_reader.c:1004 (dequantize_q6_K_row), which is the
 * oracle this engine already validates against -- d at byte 208 of a 210-byte block, ql[128], qh[64], sc[16], n stepping 128,
 * ql+=64 qh+=32 sc+=8 per half. Shipping the quantised block and expanding it in VRAM transfers 1.06 GB/token instead of
 * 2.1 GB (quantised + f32), which is the only way a projection can beat reading the same weights from DRAM at 53 GB/s. */
__device__ __forceinline__ float q6k_h2f(unsigned short h) { return __half2float(__ushort_as_half(h)); }

__global__ void k_dequant_q6k(const unsigned char *__restrict__ Wq, long long rb, int K, int nb, float *__restrict__ out)
{
    const long long row = blockIdx.y;
    for (int b = blockIdx.x; b < nb; b += gridDim.x) {
        const unsigned char *block = Wq + row * rb + (long long) b * 210;
        const float d = q6k_h2f(*(const unsigned short *) (block + 208));
        const unsigned char *ql = block, *qh = block + 128;
        const signed char *sc = (const signed char *) (block + 192);
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = ((ql[l] & 0xF)    | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = ((ql[l] >> 4)      | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                const long long base = row * (long long) K + b * 256 + n;
                out[base + l + 0]  = d * sc[is + 0] * q1;
                out[base + l + 32] = d * sc[is + 2] * q2;
                out[base + l + 64] = d * sc[is + 4] * q3;
                out[base + l + 96] = d * sc[is + 6] * q4;
            }
            ql += 64; qh += 32; sc += 8;
        }
    }
}

static unsigned char *g_qw; static float *g_qf; static size_t g_cqw, g_cqf;

extern "C" int wubu_cuda_gemm_q6k(const void *Wq, long long rb, int K, int N, const float *A, int M, float *C)
{
    if (M <= 0 || N <= 0 || K <= 0 || (K % 256) != 0) return -2;
    if (!g_cb_init) { if (cublasCreate(&g_cb) != CUBLAS_STATUS_SUCCESS) return -3; g_cb_init = 1; }
    const size_t nq = (size_t) rb * (size_t) N, nf = (size_t) N * (size_t) K;
    if (nq > g_cqw) { if (g_qw) cudaFree(g_qw); if (cudaMalloc((void **) &g_qw, nq)) return -4; g_cqw = nq; }
    if (nf > g_cqf) { if (g_qf) cudaFree(g_qf); if (cudaMalloc((void **) &g_qf, nf * sizeof(float))) return -5; g_cqf = nf; }
    if (gemm_reserve(&g_dA, &g_cA, (size_t) M * K) || gemm_reserve(&g_dC, &g_cC, (size_t) M * N)) return -6;
    if (cudaMemcpy(g_qw, Wq, nq, cudaMemcpyHostToDevice) != cudaSuccess) return -7;
    dim3 grid(64, N);
    k_dequant_q6k<<<grid, 32>>>(g_qw, rb, K, K / 256, g_qf);
    if (cudaGetLastError() != cudaSuccess) return -8;
    if (cudaMemcpy(g_dA, A, (size_t) M * K * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return -9;
    if (wubu_cuda_matmul(g_cb, g_dA, M, K, g_qf, N, g_dC, 1.0f, 0.0f) != 0) return -10;
    if (cudaDeviceSynchronize() != cudaSuccess) return -11;
    if (cudaMemcpy(C, g_dC, (size_t) M * N * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return -12;
    return 0;
}

/* ---- WEIGHT RESIDENCY: the fix for "correct and useless". ------------------------------------------------
 * Measured: every type on the card at 1.7e-06 parity, and 11.741 s against 12.033 s on the CPU -- no gain, because each call
 * re-uploads the weight matrix over PCIe (15.3 GB/s) when the CPU would have read it from DRAM (53 GB/s) for free. llama.cpp and
 * Strata keep weights resident in VRAM and GEMM every chunk against that copy; the transfer happens once at load.
 *
 * This is that cache: keyed by the host pointer of the quantised tensor, expanded to f32 in VRAM on first use, reused thereafter,
 * evicted LRU when the budget is reached. Weights are immutable for a run, so the key is exact (no invalidation problem).
 * Budget defaults to 3 GiB, overridable with IN2_RESID_MB, because KV and activations need the rest of an 8 GiB card.
 */
typedef struct {
    const void *key; int K, N; long long rb; unsigned char *dq; float *df; unsigned long long tick; int used;
} resid_ent;
#define RESID_MAX 64
static resid_ent g_rs[RESID_MAX];
static unsigned long long g_rtick;
static size_t g_resid_bytes, g_resid_cap = (size_t) 3 << 30;

static size_t resid_cap(void)
{
    const char *e = getenv("IN2_RESID_MB");
    if (e) { long mb = atol(e); if (mb > 0) g_resid_cap = (size_t) mb << 20; }
    return g_resid_cap;
}

static void resid_evict(size_t need)
{
    while (g_resid_bytes + need > resid_cap()) {
        int lru = -1; unsigned long long best = ~0ULL;
        for (int i = 0; i < RESID_MAX; ++i)
            if (g_rs[i].used && g_rs[i].tick < best) { best = g_rs[i].tick; lru = i; }
        if (lru < 0) return;
        cudaFree(g_rs[lru].dq); cudaFree(g_rs[lru].df);
        g_resid_bytes -= (size_t) g_rs[lru].N * g_rs[lru].rb + (size_t) g_rs[lru].N * g_rs[lru].K * 4;
        g_rs[lru].used = 0;
    }
}

extern "C" int wubu_cuda_gemm_resid(const void *key, const void *Wq, long long rb, int K, int N,
                                    const float *A, int M, float *C, int *was_hit)
{
    if (was_hit) *was_hit = 0;
    if (!key || M <= 0 || N <= 0 || K <= 0 || (K % 256) != 0) return -2;
    if (!g_cb_init) { if (cublasCreate(&g_cb) != CUBLAS_STATUS_SUCCESS) return -3; g_cb_init = 1; }
    int slot = -1;
    for (int i = 0; i < RESID_MAX; ++i) if (g_rs[i].used && g_rs[i].key == key) { slot = i; g_rs[i].tick = ++g_rtick; break; }
    if (slot < 0) {
        const size_t nq = (size_t) N * (size_t) rb, nf = (size_t) N * (size_t) K * 4;
        resid_evict(nq + nf);
        for (int i = 0; i < RESID_MAX && slot < 0; ++i) if (!g_rs[i].used) slot = i;
        if (slot < 0) return -4;                       /* cache full of live entries: caller falls back */
        if (cudaMalloc((void **) &g_rs[slot].dq, nq)) return -5;
        if (cudaMalloc((void **) &g_rs[slot].df, nf)) { cudaFree(g_rs[slot].dq); return -6; }
        if (cudaMemcpy(g_rs[slot].dq, Wq, nq, cudaMemcpyHostToDevice)) return -7;
        dim3 grid(64, N);
        k_dequant_q6k<<<grid, 32>>>(g_rs[slot].dq, rb, K, K / 256, g_rs[slot].df);
        if (cudaGetLastError() != cudaSuccess) return -8;
        g_rs[slot].key = key; g_rs[slot].K = K; g_rs[slot].N = N; g_rs[slot].rb = rb;
        g_rs[slot].tick = ++g_rtick; g_rs[slot].used = 1;
        g_resid_bytes += nq + nf;
    } else if (was_hit) *was_hit = 1;
    if (gemm_reserve(&g_dA, &g_cA, (size_t) M * K) || gemm_reserve(&g_dC, &g_cC, (size_t) M * N)) return -9;
    if (cudaMemcpy(g_dA, A, (size_t) M * K * sizeof(float), cudaMemcpyHostToDevice)) return -10;
    if (wubu_cuda_matmul(g_cb, g_dA, M, K, g_rs[slot].df, N, g_dC, 1.0f, 0.0f) != 0) return -11;
    if (cudaDeviceSynchronize() != cudaSuccess) return -12;
    if (cudaMemcpy(C, g_dC, (size_t) M * N * sizeof(float), cudaMemcpyDeviceToHost)) return -13;
    return 0;
}

extern "C" size_t wubu_cuda_resid_bytes(void) { return g_resid_bytes; }
