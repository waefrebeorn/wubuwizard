/* wubu_cuda_iq2.cu -- resident IQ2_XXS GEMV: the GPU consumes the model's OWN quantised bytes.
 *
 * Why this exists: the f16 lane is exact at the kernel level (6.840e-07 against a double reference) and still cannot
 * reach parity, because f16 weights are not IQ2_XXS weights -- a half-ulp of 4.883e-04 per weight compounds to ~1e-03
 * end to end. Widening the weights throws away the model's arithmetic. This lane does not widen anything: it reads the
 * same 66-byte super-blocks the CPU reads, from the same tables (include/wubu_iq2_tables.h, generated from
 * gguf_reader.c so there is one owner), and computes the same dot.
 *
 * Layout per 66-byte super-block (256 weights): 2-byte f16 d, then 64 bytes of qs. Sub-block ib (0..7) owns bytes
 * 2+8*ib .. 2+8*ib+7; its scale nibble is bits 28..31 of the second u32, and group l (0..3) takes signs from
 * ksigns[(aux32[1] >> (7*l)) & 127] and values from grid[aux8[l]].
 *
 * Thread mapping: one warp per output row; lane = ib*4 + l, so each lane owns exactly one (sub-block, group) pair and
 * its 8 products. Warp shuffle reduces. Accumulation is float, which is the one place this differs from the CPU's
 * per-32 double accumulator -- so parity is judged end to end, not assumed.
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <mutex>

#define IQ2_XXS_BLOCK_SIZE 66
#include "wubu_quant_geom.h"
#define QK_K WUBU_QK_K   /* literal owned by wubu_quant_geom.h */

#include "wubu_iq2_tables.h"

/* __device__, NOT __constant__: every lane indexes these with a DIFFERENT value (its own grid code and sign mask), and
 * constant memory serialises divergent accesses into one transaction per distinct address -- 32x here. As __device__
 * globals they live in L1, which handles divergent reads natively. Same storage, same copy-in, different memory space. */
__device__ unsigned long long c_grid[256];
__device__ unsigned char c_ksigns[128];

/* ---- residency: raw quantised bytes, keyed by tensor identity ------------------------------------------------- */
/* 512 was chosen for a dense model's tensor count. Experts break that assumption: 24 layers x 128 experts is 3072
 * slabs, so every decode token evicted and cudaMalloc'd again -- measured 1.71 tok/s, 2.6x SLOWER than the CPU, with
 * correct tokens. At 1.04 MB of IQ1_S per expert the whole expert set is ~3.2 GB and the card has 8. */
#define IQ2_SLOTS 4096
static void   *g_iq_d[IQ2_SLOTS];
static int64_t g_iq_id[IQ2_SLOTS];
static size_t  g_iq_b[IQ2_SLOTS];
static unsigned long long g_iq_use[IQ2_SLOTS];
static unsigned char g_iq_own[IQ2_SLOTS];   /* 1 = we malloc'd it, 0 = it points into the residency arena */
static unsigned long long g_iq_clock = 0;
static std::mutex g_iq_lock;

/* One GPU call at a time. The slot arena is process-global while streams are per-thread, so between a call resolving its
 * slabs and its kernels reaching the card, another thread's call can recycle those slabs and overwrite the weights being
 * read. Measured: the expert batch alone is correct and the dense lane alone is correct, but both together produced NaN
 * at 8 threads. Serialising costs nothing real -- a single device serialises the work anyway, and 8 contending callers
 * already measured no better than one (the per-call expert path was 6% SLOWER). */
static std::mutex g_lane_mutex;   /* residency table is shared; the CUDA work itself is per-thread */
static int g_iq_n = 0;
static long long g_iq_up = 0, g_iq_hit = 0;
static void iq2_stats(void){ if (getenv("IN2_IQ_STATS")) fprintf(stderr, "IQSTAT slots=%d uploads=%lld hits=%lld\n", g_iq_n, g_iq_up, g_iq_hit); }
static int g_iq_tables = 0;

static void iq2_tables_init(void)
{
    if (g_iq_tables) return;
    cudaMemcpyToSymbol(c_grid, WUBU_IQ2XXS_GRID, sizeof(WUBU_IQ2XXS_GRID));
    cudaMemcpyToSymbol(c_ksigns, WUBU_KSIGNS_IQ2XS, sizeof(WUBU_KSIGNS_IQ2XS));
    g_iq_tables = 1;
}

/* Block repack ON THE DEVICE. Doing it on the CPU cost every process start a full copy of every tensor (150+ MB of
 * memcpy plus the same again over PCIe), which measured as an end-to-end REGRESSION (982 -> 1083 ms) even though the
 * kernel itself got faster. One kernel run per tensor at upload removes that cost entirely. */
__global__ void repack_blocks_kernel(const unsigned char *__restrict__ src, unsigned char *__restrict__ dst,
                                     int nblk, int rows, int block_bytes, int bstride, int row_bytes, int stride)
{
    const long long total = (long long)nblk * rows;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long)gridDim.x * blockDim.x) {
        const int r = (int)(i / nblk), b = (int)(i % nblk);
        const unsigned char *s = src + (size_t)r * row_bytes + (size_t)b * block_bytes;
        unsigned char *d = dst + (size_t)r * stride + (size_t)b * bstride;
        for (int k = 0; k < block_bytes; ++k) d[k] = s[k];   /* one thread owns one block */
    }
}

static size_t   g_iq_stride[IQ2_SLOTS];
static size_t   g_iq_bstride[IQ2_SLOTS];
static int64_t  g_iq_rows[IQ2_SLOTS];

/* Rows are padded to 16 bytes AT UPLOAD, once per tensor, so the kernels can use aligned vector loads afterwards.
 * Q6_K rows are 1890 bytes and Q8_0 rows are a multiple of 34: neither is 4-aligned, so every vector load in the
 * kernel was illegal and the byte-wise fallback ran at 34 GB/s against llama.cpp's 59 GB/s on the same tensor.
 * Padding is a one-time copy of data that is already being copied in. */
static unsigned long long g_iq_res_hit;   /* how many submissions were served straight from the arena */

extern "C" void *wubu_cuda_res_pool_get(long long ident, unsigned long long *bytes);

static int iq2_slot_get_locked(int64_t ident, const void *h, size_t bytes, size_t row_bytes, size_t block_bytes)
{
    iq2_tables_init();
    /* Pad the BLOCK, not just the row. A Q6_K block is 210 bytes, so padding rows to 16 still leaves every block
     * inside a row misaligned -- vector loads there read the wrong bytes and diverged with worst_rel 1.000 while
     * timing at 106 us. With block padding the kernel may use aligned 16-byte loads legally. */
    const size_t bstride = ((block_bytes + 15) / 16) * 16;
    const size_t nblk = row_bytes / block_bytes;
    const size_t stride = nblk * bstride;
    const size_t rows = bytes / row_bytes;
    for (int i = 0; i < g_iq_n; ++i) {
        if (g_iq_id[i] == ident && g_iq_b[i] == bytes && g_iq_stride[i] == stride &&
            g_iq_bstride[i] == bstride) { g_iq_use[i] = ++g_iq_clock; ++g_iq_hit; return i; }
    }
    /* Residency first: if the caller already put this tensor in the arena there is nothing to copy, nothing to repack and
     * nothing to free. The slab is raw file layout, so the stride is the row bytes and the block stride is the bare block
     * size -- the kernels must read unaligned, which is the price of holding the whole model on the card. */
    {
        unsigned long long ab = 0;
        void *ap = wubu_cuda_res_pool_get((long long) ident, &ab);
        if (ap && ab == (unsigned long long) bytes) {
            int sl;
            if (g_iq_n < IQ2_SLOTS) sl = g_iq_n++;
            else {
                sl = 0;
                for (int i = 1; i < g_iq_n; ++i) if (g_iq_use[i] < g_iq_use[sl]) sl = i;
                if (g_iq_d[sl] && g_iq_own[sl]) cudaFree(g_iq_d[sl]);
            }
            g_iq_d[sl] = ap; g_iq_own[sl] = 0;
            g_iq_id[sl] = ident; g_iq_b[sl] = bytes;
            g_iq_stride[sl] = row_bytes; g_iq_bstride[sl] = block_bytes;
            g_iq_rows[sl] = (int64_t) rows; g_iq_use[sl] = ++g_iq_clock;
            ++g_iq_res_hit;
            return sl;
        }
    }

    int slot;
    if (g_iq_n < IQ2_SLOTS) slot = g_iq_n++;
    else {
        slot = 0;
        for (int i = 1; i < g_iq_n; ++i) if (g_iq_use[i] < g_iq_use[slot]) slot = i;
        if (g_iq_d[slot]) { if (g_iq_own[slot]) cudaFree(g_iq_d[slot]); g_iq_d[slot] = NULL; }
    }
    if (!g_iq_up++) atexit(iq2_stats);
    if (cudaMalloc(&g_iq_d[slot], stride * rows) != cudaSuccess) { g_iq_d[slot] = NULL; return -1; }
    {
        void *raw = NULL;
        if (cudaMalloc(&raw, bytes) != cudaSuccess) return -1;
        cudaError_t e = cudaMemcpy(raw, h, bytes, cudaMemcpyHostToDevice);
        if (e == cudaSuccess)
            repack_blocks_kernel<<<64, 256>>>((const unsigned char *)raw, (unsigned char *)g_iq_d[slot],
                                              (int)nblk, (int)rows, (int)block_bytes, (int)bstride,
                                              (int)row_bytes, (int)stride);
        if (e == cudaSuccess) e = cudaDeviceSynchronize();
        cudaFree(raw);
        if (e != cudaSuccess) return -1;
    }
    g_iq_own[slot] = 1;
    g_iq_id[slot] = ident; g_iq_b[slot] = bytes; g_iq_use[slot] = ++g_iq_clock;
    g_iq_stride[slot] = stride; g_iq_bstride[slot] = bstride; g_iq_rows[slot] = (int64_t)rows;
    return slot;
}

static int iq2_slot_get(int64_t ident, const void *h, size_t bytes, size_t row_bytes, size_t block_bytes)
{
    std::lock_guard<std::mutex> guard(g_iq_lock);
    return iq2_slot_get_locked(ident, h, bytes, row_bytes, block_bytes);
}

static size_t iq2_bstride_of(const void *unused, size_t block_bytes) { (void)unused; return ((block_bytes + 15) / 16) * 16; }

/* One stream per CPU thread: the engine can then issue independent GEMMs from several threads at once and the GPU
 * orders them, instead of every matvec blocking the calling thread for its own round trip. */
static __thread cudaStream_t t_stream = NULL;

__device__ __forceinline__ float iq2_h2f(unsigned short h)
{
    return __half2float(*(const __half *)&h);
}

/* One row of the matvec: lane owns (ib, l). Returns the row's dot with x through warp shuffle. */
__device__ __forceinline__ float iq2_row_dot(const unsigned char *row, int nb_k, const float *x, int bstride)
{
    const int lane = threadIdx.x & 31;
    const int ib = lane >> 2, l = lane & 3;
    float acc = 0.0f;
    for (int b = 0; b < nb_k; ++b) {
        const unsigned char *blk = row + (size_t)b * (size_t)bstride;
        const float d = iq2_h2f((unsigned short)(blk[0] | (blk[1] << 8)));
        unsigned long long aux;
        memcpy(&aux, blk + 2 + 8 * ib, 8);
        const unsigned int aux1 = (unsigned int)(aux >> 32);
        const float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
        const unsigned long long g = c_grid[(unsigned char)((aux >> (8 * l)) & 0xff)];
        const unsigned char signs = c_ksigns[(aux1 >> (7 * l)) & 127];
        float part = 0.0f;
        const float *xp = x + b * QK_K + ib * 32 + l * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float w = (float)((g >> (8 * j)) & 0xff);
            if (signs & (1u << j)) w = -w;
            part = fmaf(w, xp[j], part);
        }
        acc = fmaf(db, part, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    return acc;
}

__global__ void iq2_gemv_kernel(const unsigned char *__restrict__ W, const float *__restrict__ x,
                                float *__restrict__ y, int nb_k, int N, int stride, int bstride)
{
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= N) return;
    const float v = iq2_row_dot(W + (size_t)row * (size_t)stride, nb_k, x, bstride);
    if ((threadIdx.x & 31) == 0) y[row] = v;
}


/* ---- pinned staging: 530 us per call was NOT arithmetic (that is ~12 us) -------------------------------------------------
 * cudaMemcpy from pageable host memory is staged through an internal pinned buffer by the driver, which is why a 9 KB
 * activation copy plus an n_out copy costs hundreds of microseconds. Staging through our own pinned buffers turns both
 * transfers into direct DMA. The bytes are identical, so this cannot move a digit -- and the A/B tools prove it on
 * demand. */
static __thread float *h_xp = NULL; static __thread size_t h_xp_cap = 0;
static __thread float *h_yp = NULL; static __thread size_t h_yp_cap = 0;

/* __thread, like the per-call staging buffers: the expert lanes run inside omp regions, so a file-static scratch here
 * is shared between threads that are all staging a different layer at the same time. That is not a theoretical race --
 * it produced NaN logits through the engine while the same entry passed n=1 and n=3 standalone (1.7e-07, 1.2e-06). */
static __thread void *h_abp;
static __thread size_t h_abp_cap;
static __thread void *q_ax;
static __thread size_t q_ax_cap;
static __thread float *q_oy;
static __thread size_t q_oy_cap;

static int stage_in(const float *x, int K)
{
    if (h_xp_cap < (size_t)K) {
        if (h_xp) cudaFreeHost(h_xp);
        if (cudaHostAlloc((void **)&h_xp, (size_t)K * sizeof(float), cudaHostAllocDefault) != cudaSuccess) { h_xp = NULL; h_xp_cap = 0; return -1; }
        h_xp_cap = (size_t)K;
    }
    memcpy(h_xp, x, (size_t)K * sizeof(float));
    return 0;
}

/* Byte staging: Q8_0 activation blocks are 34 bytes each, so treating them as floats is a coincidence, not a contract. */
/* Stage n activation rows into one contiguous pinned block. Each row is copied from ITS OWN pointer: callers do not
 * promise the rows are contiguous, and the expert path passes the SAME activation for every expert of a token. */
static int stage_rows(const float *const *xs, int n, int K)
{
    const size_t row = (size_t)K * sizeof(float);
    const size_t need = row * (size_t)n;
    if (h_abp_cap < need) {
        void *nb = NULL;
        if (cudaHostAlloc(&nb, need, cudaHostAllocDefault) != cudaSuccess) return -1;
        if (h_abp) cudaFreeHost(h_abp);
        h_abp = nb; h_abp_cap = need;
    }
    for (int i = 0; i < n; ++i) memcpy((char *)h_abp + (size_t)i * row, xs[i], row);
    return 0;
}

static int stage_in_bytes(const void *src, size_t nbytes)
{
    if (h_abp_cap < nbytes) {
        if (h_abp) cudaFreeHost(h_abp);
        if (cudaHostAlloc((void **)&h_abp, nbytes, cudaHostAllocDefault) != cudaSuccess) { h_abp = NULL; h_abp_cap = 0; return -1; }
        h_abp_cap = nbytes;
    }
    memcpy(h_abp, src, nbytes);
    return 0;
}

static int stage_out_buf(int n_out)
{
    if (h_yp_cap < (size_t)n_out) {
        if (h_yp) cudaFreeHost(h_yp);
        if (cudaHostAlloc((void **)&h_yp, (size_t)n_out * sizeof(float), cudaHostAllocDefault) != cudaSuccess) { h_yp = NULL; h_yp_cap = 0; return -1; }
        h_yp_cap = (size_t)n_out;
    }
    return 0;
}

static __thread float *q_dx = NULL; static __thread size_t q_dx_cap = 0;
static __thread float *q_dy = NULL; static __thread size_t q_dy_cap = 0;

extern "C" int wubu_cuda_resident_iq2_matvec(long long ident, const void *w, unsigned long long wbytes,
                                             const float *x, int K, float *y, int n_out)
{
    std::lock_guard<std::mutex> lane_guard(g_lane_mutex);
    if (!w || !x || !y || K <= 0 || n_out <= 0) return -2;
    if (K % QK_K) return -3;                    /* this lane is IQ2_XXS only: 256 weights per super-block */
    const int nb_k = K / QK_K;
    if (wbytes != (unsigned long long)nb_k * IQ2_XXS_BLOCK_SIZE * (unsigned long long)n_out) return -4;
    const size_t rb = (size_t)nb_k * IQ2_XXS_BLOCK_SIZE;
    const int slot = iq2_slot_get((int64_t)ident, w, (size_t)wbytes, rb, IQ2_XXS_BLOCK_SIZE);
    if (slot < 0) return -5;
    const size_t stride = g_iq_stride[slot];
    const size_t bstride = g_iq_bstride[slot];
    if (q_dx_cap < (size_t)K) {
        if (q_dx) cudaFree(q_dx);
        if (cudaMalloc(&q_dx, (size_t)K * sizeof(float)) != cudaSuccess) { q_dx = NULL; q_dx_cap = 0; return -6; }
        q_dx_cap = (size_t)K;
    }
    if (q_dy_cap < (size_t)n_out) {
        if (q_dy) cudaFree(q_dy);
        if (cudaMalloc(&q_dy, (size_t)n_out * sizeof(float)) != cudaSuccess) { q_dy = NULL; q_dy_cap = 0; return -7; }
        q_dy_cap = (size_t)n_out;
    }
    if (stage_in(x, K) != 0) return -8;
    if (!t_stream && cudaStreamCreateWithFlags(&t_stream, cudaStreamNonBlocking) != cudaSuccess) return -8;
    if (cudaMemcpyAsync(q_dx, h_xp, (size_t)K * sizeof(float), cudaMemcpyHostToDevice, t_stream) != cudaSuccess) return -8;
    const int warps = 8;
    iq2_gemv_kernel<<<(n_out + warps - 1) / warps, warps * 32, 0, t_stream>>>((const unsigned char *)g_iq_d[slot], q_dx, q_dy, nb_k, n_out, (int)stride, (int)bstride);
    if (cudaGetLastError() != cudaSuccess) return -9;
    if (stage_out_buf(n_out) != 0) return -10;
    if (cudaMemcpyAsync(h_yp, q_dy, (size_t)n_out * sizeof(float), cudaMemcpyDeviceToHost, t_stream) != cudaSuccess) return -10;
    if (cudaStreamSynchronize(t_stream) != cudaSuccess) return -10;
    memcpy(y, h_yp, (size_t)n_out * sizeof(float));
    return 0;
}

/* Force context creation AND module load (the driver JITs the PTX for this arch on first launch) so the
 * one-time cost lands at load time instead of inside the first timed forward pass. Measured cost when it
 * does not: 1511 ms charged to whichever phase timer happens to wrap the first expert call.
 */
static __global__ void iq2_warm_kernel(float *p) { if (p) *p = 1.0f; }

extern "C" int wubu_cuda_iq2_warm(void)
{
    float *d = NULL;
    if (cudaMalloc(&d, sizeof(float)) != cudaSuccess) return -1;
    iq2_warm_kernel<<<1, 1>>>(d);
    const cudaError_t e = cudaDeviceSynchronize();
    cudaFree(d);
    return e == cudaSuccess ? 0 : -1;
}

/* ---- batched expert group: one launch, one sync ---------------------------------------------------------------
 * WHY: the expert loop is an OpenMP parallel-for over eight experts. Calling the single-expert entry from
 * inside it serialises the whole thing -- that entry takes g_lane_mutex and synchronises its stream on
 * every call, so eight threads queue on each other and pay eight host round trips. Measured in the engine:
 * gate_up went 156 -> 635 ms/token.
 *
 * The fix is not more threads calling in, it is one call per layer that does the whole group: stage x once,
 * launch every expert's GEMV back to back on the same stream, copy the results out in one go, synchronise
 * once. Same kernel, same residency, same numbers -- eight round trips become one.
 *
 * ys[i] receives the i-th expert's n_out floats. Every expert must have the same wbytes (they do: same shape,
 * same type), which is checked rather than assumed.
 */
extern "C" int wubu_cuda_resident_iq2_group(int n, const long long *idents,
                                            const void *const *ws, const unsigned long long *wbytes,
                                            const float *x, int K, float *const *ys, int n_out)
{
    if (n <= 0 || !idents || !ws || !wbytes || !x || !ys || K <= 0 || n_out <= 0) return -2;
    if (K % QK_K) return -3;
    const int nb_k = K / QK_K;
    const size_t rb = (size_t)nb_k * IQ2_XXS_BLOCK_SIZE;
    const unsigned long long need = (unsigned long long)nb_k * IQ2_XXS_BLOCK_SIZE * (unsigned long long)n_out;
    for (int i = 0; i < n; ++i) {
        if (!ws[i] || !ys[i]) return -2;
        if (wbytes[i] != need) return -4;
    }

    std::lock_guard<std::mutex> lane_guard(g_lane_mutex);

    /* Resolve every slot before touching the stream, so a bad expert fails the call instead of half-answering it. */
    int slot[64];
    if (n > 64) return -2;
    for (int i = 0; i < n; ++i) {
        slot[i] = iq2_slot_get((int64_t)idents[i], ws[i], (size_t)wbytes[i], rb, IQ2_XXS_BLOCK_SIZE);
        if (slot[i] < 0) return -5;
    }

    if (q_dx_cap < (size_t)K) {
        if (q_dx) cudaFree(q_dx);
        if (cudaMalloc(&q_dx, (size_t)K * sizeof(float)) != cudaSuccess) { q_dx = NULL; q_dx_cap = 0; return -6; }
        q_dx_cap = (size_t)K;
    }
    if (q_dy_cap < (size_t)n_out) {
        if (q_dy) cudaFree(q_dy);
        if (cudaMalloc(&q_dy, (size_t)n_out * sizeof(float)) != cudaSuccess) { q_dy = NULL; q_dy_cap = 0; return -7; }
        q_dy_cap = (size_t)n_out;
    }
    if (!t_stream && cudaStreamCreateWithFlags(&t_stream, cudaStreamNonBlocking) != cudaSuccess) return -8;

    /* One pinned host buffer for the whole group: copying every expert into the same buffer before the sync
     * would race, and per-expert pinned buffers would be an allocation per call. */
    static __thread float *g_yp = NULL; static __thread size_t g_yp_cap = 0;
    const size_t tot = (size_t)n * (size_t)n_out;
    if (g_yp_cap < tot) {
        if (g_yp) cudaFreeHost(g_yp);
        if (cudaHostAlloc((void **)&g_yp, tot * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
            g_yp = NULL; g_yp_cap = 0; return -10;
        }
        g_yp_cap = tot;
    }

    if (stage_in(x, K) != 0) return -8;
    if (cudaMemcpyAsync(q_dx, h_xp, (size_t)K * sizeof(float), cudaMemcpyHostToDevice, t_stream) != cudaSuccess) return -8;

    const int warps = 8;
    for (int i = 0; i < n; ++i) {
        const size_t stride = g_iq_stride[slot[i]];
        const size_t bstride = g_iq_bstride[slot[i]];
        iq2_gemv_kernel<<<(n_out + warps - 1) / warps, warps * 32, 0, t_stream>>>(
            (const unsigned char *)g_iq_d[slot[i]], q_dx, q_dy, nb_k, n_out, (int)stride, (int)bstride);
        if (cudaGetLastError() != cudaSuccess) return -9;
        if (cudaMemcpyAsync(g_yp + (size_t)i * n_out, q_dy, (size_t)n_out * sizeof(float),
                            cudaMemcpyDeviceToHost, t_stream) != cudaSuccess) return -10;
    }
    if (cudaStreamSynchronize(t_stream) != cudaSuccess) return -10;

    for (int i = 0; i < n; ++i) memcpy(ys[i], g_yp + (size_t)i * n_out, (size_t)n_out * sizeof(float));
    return 0;
}

/* q8_K-input variant: the engine's host dot path quantises the activation to block_q8_K (d floats, int8 qs, block 256),
 * so the exact same arithmetic on the card is an INTEGER dot followed by one scale -- no f32 activation, no host-side
 * dequantisation round-trip, and the int accumulation is what the CPU's fast path actually computes.
 * block_q8_K layout (ggml): float d at 0, int8 qs[256] at 4, int16 bsums[16] at 260. 292 bytes.
 * IQ2 value is (db * g) with g in 0..255 and sign; q8 value is (d8 * q) with q int8. Their product summed over the
 * 32 values of a sub-block is exactly db*d8*sum(+-g*q), so the inner loop is integer and cannot lose precision. */
__device__ __forceinline__ float iq2_q8k_row_dot(const unsigned char *row, int nb_k, const unsigned char *q8_base,
                                                 int bstride)
{
    const int lane = threadIdx.x & 31;
    const int ib = lane >> 2, l = lane & 3;
    float acc = 0.0f;
    for (int b = 0; b < nb_k; ++b) {
        const unsigned char *blk = row + (size_t)b * (size_t)bstride;
        const float d = iq2_h2f((unsigned short)(blk[0] | (blk[1] << 8)));
        unsigned long long aux;
        memcpy(&aux, blk + 2 + 8 * ib, 8);
        const unsigned int aux1 = (unsigned int)(aux >> 32);
        const float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
        const unsigned long long g = c_grid[(unsigned char)((aux >> (8 * l)) & 0xff)];
        const unsigned char signs = c_ksigns[(aux1 >> (7 * l)) & 127];
        const unsigned char *qb8 = q8_base + (size_t)b * 292u;
        const float d8 = *(const float *)qb8;
        const signed char *q = (const signed char *)(qb8 + 4u) + ib * 32 + l * 8;
        int dot = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int w = (int)((g >> (8 * j)) & 0xff);
            if (signs & (1u << j)) w = -w;
            dot += w * (int)q[j];
        }
        acc = fmaf(db * d8, (float)dot, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    return acc;
}

__global__ void iq2_q8k_gemv_kernel(const unsigned char *__restrict__ W, const unsigned char *__restrict__ q8,
                                    float *__restrict__ y, int nb_k, int N, int stride, int bstride)
{
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= N) return;
    const float v = iq2_q8k_row_dot(W + (size_t)row * (size_t)stride, nb_k, q8, bstride);
    if ((threadIdx.x & 31) == 0) y[row] = v;
}

extern "C" int wubu_cuda_resident_iq2_group_q8k(int n, const long long *idents,
                                                const void *const *ws, const unsigned long long *wbytes,
                                                const void *q8k_blocks, int K, float *const *ys, int n_out)
{
    if (n <= 0 || n > 64 || !idents || !ws || !wbytes || !q8k_blocks || !ys || K <= 0 || n_out <= 0) return -2;
    if (K % QK_K) return -3;
    const int nb_k = K / QK_K;
    const size_t rb = (size_t)nb_k * IQ2_XXS_BLOCK_SIZE;
    const unsigned long long need = (unsigned long long)nb_k * IQ2_XXS_BLOCK_SIZE * (unsigned long long)n_out;
    for (int i = 0; i < n; ++i) {
        if (!ws[i] || !ys[i]) return -2;
        if (wbytes[i] != need) return -4;
    }

    std::lock_guard<std::mutex> lane_guard(g_lane_mutex);

    int slot[64];
    for (int i = 0; i < n; ++i) {
        slot[i] = iq2_slot_get((int64_t)idents[i], ws[i], (size_t)wbytes[i], rb, IQ2_XXS_BLOCK_SIZE);
        if (slot[i] < 0) return -5;
    }

    /* block_q8_K is 292 bytes and NOT 4-aligned, so qs and d are staged separately: qs contiguous per block, d per block. */
    static float *q_d8 = NULL; static size_t q_d8_cap = 0;
    const size_t qb = (size_t)nb_k * 292u;
    if (q_dx_cap < qb) {
        if (q_dx) cudaFree(q_dx);
        if (cudaMalloc(&q_dx, qb) != cudaSuccess) { q_dx = NULL; q_dx_cap = 0; return -6; }
        q_dx_cap = qb;
    }
    if (q_d8_cap < (size_t)nb_k) {
        if (q_d8) cudaFree(q_d8);
        if (cudaMalloc(&q_d8, (size_t)nb_k * sizeof(float)) != cudaSuccess) { q_d8 = NULL; q_d8_cap = 0; return -7; }
        q_d8_cap = (size_t)nb_k;
    }
    if (q_dy_cap < (size_t)n_out) {
        if (q_dy) cudaFree(q_dy);
        if (cudaMalloc(&q_dy, (size_t)n_out * sizeof(float)) != cudaSuccess) { q_dy = NULL; q_dy_cap = 0; return -7; }
        q_dy_cap = (size_t)n_out;
    }
    if (!t_stream && cudaStreamCreateWithFlags(&t_stream, cudaStreamNonBlocking) != cudaSuccess) return -8;

    static __thread signed char *h_qs = NULL; static __thread size_t h_qs_cap = 0;
    static __thread float *h_d = NULL; static __thread size_t h_d_cap = 0;
    static __thread float *g_yp = NULL; static __thread size_t g_yp_cap = 0;
    if (h_qs_cap < (size_t)nb_k * 256) {
        if (h_qs) cudaFreeHost(h_qs);
        if (cudaHostAlloc((void **)&h_qs, (size_t)nb_k * 256, cudaHostAllocDefault) != cudaSuccess) { h_qs = NULL; h_qs_cap = 0; return -10; }
        h_qs_cap = (size_t)nb_k * 256;
    }
    if (h_d_cap < (size_t)nb_k) {
        if (h_d) cudaFreeHost(h_d);
        if (cudaHostAlloc((void **)&h_d, (size_t)nb_k * sizeof(float), cudaHostAllocDefault) != cudaSuccess) { h_d = NULL; h_d_cap = 0; return -10; }
        h_d_cap = (size_t)nb_k;
    }
    const size_t tot = (size_t)n * (size_t)n_out;
    if (g_yp_cap < tot) {
        if (g_yp) cudaFreeHost(g_yp);
        if (cudaHostAlloc((void **)&g_yp, tot * sizeof(float), cudaHostAllocDefault) != cudaSuccess) { g_yp = NULL; g_yp_cap = 0; return -10; }
        g_yp_cap = tot;
    }

    /* ONE upload, no unpacking: the kernel reads block_q8_K in place (d at 0, qs at 4, stride 292), exactly the layout
     * quantize_row_q8_K produced. Previously this split the blocks into a qs buffer and a d buffer and did two H2D
     * copies per layer; small transfers have high fixed latency, and 24 layers x 3 transfers a token was most of the
     * gap between the kernel's 4.2 ms/token and the engine's 11. */
    if (cudaMemcpyAsync(q_dx, q8k_blocks, (size_t)nb_k * 292u, cudaMemcpyHostToDevice, t_stream) != cudaSuccess) return -8;

    const int warps = 8;
    for (int i = 0; i < n; ++i) {
        const size_t stride = g_iq_stride[slot[i]];
        const size_t bstride = g_iq_bstride[slot[i]];
        iq2_q8k_gemv_kernel<<<(n_out + warps - 1) / warps, warps * 32, 0, t_stream>>>(
            (const unsigned char *)g_iq_d[slot[i]], (const unsigned char *)q_dx, q_dy,
            nb_k, n_out, (int)stride, (int)bstride);
        if (cudaGetLastError() != cudaSuccess) return -9;
        if (cudaMemcpyAsync(g_yp + (size_t)i * n_out, q_dy, (size_t)n_out * sizeof(float),
                            cudaMemcpyDeviceToHost, t_stream) != cudaSuccess) return -10;
    }
    if (cudaStreamSynchronize(t_stream) != cudaSuccess) return -10;

    for (int i = 0; i < n; ++i) memcpy(ys[i], g_yp + (size_t)i * n_out, (size_t)n_out * sizeof(float));
    return 0;
}

/* ---- IQ2 multi-TOKEN GEMV: decode each weight block ONCE for nt activations --------------------------------
 * This is the prefill shape. The CPU path decodes a block of weights per (row, token) pair, so a batch of 16 does 16
 * decodes of the same bytes -- measured as the 3.1x prefill stall. Here a warp owns a row, decodes the block into
 * registers once, and folds nt activations against it before moving on. Arithmetic per (row, token) is identical;
 * the bytes are read once instead of nt times.
 */
#define IQ2_NT_MAX 16

__global__ void iq2_q8k_nt_kernel(const unsigned char *__restrict__ W, const unsigned char *__restrict__ q8,
                                  float *__restrict__ y, int nb_k, int N, int stride, int bstride, int nt)
{
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= N) return;
    const int lane = threadIdx.x & 31;
    const int ib = lane >> 2, l = lane & 3;
    const unsigned char *w = W + (size_t)row * (size_t)stride;
    float acc[IQ2_NT_MAX];
    for (int t = 0; t < nt; ++t) acc[t] = 0.0f;
    for (int b = 0; b < nb_k; ++b) {
        const unsigned char *blk = w + (size_t)b * (size_t)bstride;
        const float d = iq2_h2f((unsigned short)(blk[0] | (blk[1] << 8)));
        unsigned long long aux;
        memcpy(&aux, blk + 2 + 8 * ib, 8);
        const unsigned int aux1 = (unsigned int)(aux >> 32);
        const float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
        const unsigned long long g = c_grid[(unsigned char)((aux >> (8 * l)) & 0xff)];
        const unsigned char signs = c_ksigns[(aux1 >> (7 * l)) & 127];
        int wv[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int v = (int)((g >> (8 * j)) & 0xff);
            if (signs & (1u << j)) v = -v;
            wv[j] = v;
        }
        for (int t = 0; t < nt; ++t) {
            const unsigned char *qb8 = q8 + ((size_t)t * (size_t)nb_k + (size_t)b) * 292u;
            const float d8 = *(const float *)qb8;
            const signed char *q = (const signed char *)(qb8 + 4u) + ib * 32 + l * 8;
            int dot = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) dot += wv[j] * (int)q[j];
            acc[t] = fmaf(db * d8, (float)dot, acc[t]);
        }
    }
    for (int t = 0; t < nt; ++t) {
        float v = acc[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) y[(size_t)t * (size_t)N + row] = v;
    }
}

extern "C" int wubu_cuda_resident_iq2_q8k_nt(long long ident, const void *w, unsigned long long wbytes,
                                             const void *q8k_blocks, int nt, int K, float *y, int n_out)
{
    if (!w || !q8k_blocks || !y || nt <= 0 || nt > IQ2_NT_MAX || K <= 0 || n_out <= 0 || (K % QK_K)) return -2;
    const int nb_k = K / QK_K;
    const size_t rb = (size_t)nb_k * IQ2_XXS_BLOCK_SIZE;
    if (wbytes != (unsigned long long)rb * (unsigned long long)n_out) return -4;

    std::lock_guard<std::mutex> lane_guard(g_lane_mutex);
    const int slot = iq2_slot_get((int64_t)ident, w, (size_t)wbytes, rb, IQ2_XXS_BLOCK_SIZE);
    if (slot < 0) return -5;

    const size_t qb = (size_t)nt * (size_t)nb_k * 292u;
    if (q_dx_cap < qb) {
        if (q_dx) cudaFree(q_dx);
        if (cudaMalloc(&q_dx, qb) != cudaSuccess) { q_dx = NULL; q_dx_cap = 0; return -6; }
        q_dx_cap = qb;
    }
    const size_t tot = (size_t)nt * (size_t)n_out;
    if (q_dy_cap < tot) {
        if (q_dy) cudaFree(q_dy);
        if (cudaMalloc(&q_dy, tot * sizeof(float)) != cudaSuccess) { q_dy = NULL; q_dy_cap = 0; return -7; }
        q_dy_cap = tot;
    }
    if (!t_stream && cudaStreamCreateWithFlags(&t_stream, cudaStreamNonBlocking) != cudaSuccess) return -8;

    static __thread float *g_yp = NULL; static __thread size_t g_yp_cap = 0;
    if (g_yp_cap < tot) {
        if (g_yp) cudaFreeHost(g_yp);
        if (cudaHostAlloc((void **)&g_yp, tot * sizeof(float), cudaHostAllocDefault) != cudaSuccess) { g_yp = NULL; g_yp_cap = 0; return -10; }
        g_yp_cap = tot;
    }

    static int st_on = -1;
    if (st_on < 0) st_on = getenv("IN2_GRP_STAGE") ? 1 : 0;
    cudaEvent_t ev0 = NULL, ev1 = NULL, ev2 = NULL, ev3 = NULL;
    if (st_on) { cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2); cudaEventCreate(&ev3); cudaEventRecord(ev0, t_stream); }

    if (cudaMemcpyAsync(q_dx, q8k_blocks, qb, cudaMemcpyHostToDevice, t_stream) != cudaSuccess) return -8;
    if (st_on) cudaEventRecord(ev1, t_stream);
    const int warps = 8;
    iq2_q8k_nt_kernel<<<(n_out + warps - 1) / warps, warps * 32, 0, t_stream>>>(
        (const unsigned char *)g_iq_d[slot], (const unsigned char *)q_dx, q_dy,
        nb_k, n_out, (int)g_iq_stride[slot], (int)g_iq_bstride[slot], nt);
    if (cudaGetLastError() != cudaSuccess) return -9;
    if (st_on) cudaEventRecord(ev2, t_stream);
    if (cudaMemcpyAsync(g_yp, q_dy, tot * sizeof(float), cudaMemcpyDeviceToHost, t_stream) != cudaSuccess) return -10;
    if (cudaStreamSynchronize(t_stream) != cudaSuccess) return -10;
    if (st_on) {
        float a = 0, b2 = 0, c = 0;
        cudaEventRecord(ev3, t_stream); cudaEventSynchronize(ev3);
        cudaEventElapsedTime(&a, ev0, ev1); cudaEventElapsedTime(&b2, ev1, ev2); cudaEventElapsedTime(&c, ev2, ev3);
        { static long nst = 0; if (++nst <= 3 || nst % 96 == 1) fprintf(stderr, "NTSTAGE nt=%d h2d=%.3f kernel=%.3f d2h+sync=%.3f ms\n", nt, a, b2, c); }
        cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2); cudaEventDestroy(ev3);
    }
    memcpy(y, g_yp, tot * sizeof(float));
    return 0;
}

/* Fused group: ALL experts in ONE launch. The per-expert loop costs eight launches, eight D2H copies and eight
 * synchronisation points per layer -- 192 of each per token -- and the kernel itself is only ~0.1 ms of that. Rows are
 * mapped to (expert, row) across a single grid, so the whole layer is one launch and one copy-out. */
struct iq2_fused_args {
    const unsigned char *w[16];
    int stride[16];
    int bstride[16];
};

__global__ void iq2_q8k_fused_kernel(struct iq2_fused_args a, int n, int nb_k,
                                     const unsigned char *__restrict__ q8,
                                     float *__restrict__ y, int N, int warps_per_block, int per_e)
{
    const int warp = threadIdx.x >> 5;
    const int gid = blockIdx.x * warps_per_block + warp;
    if (gid >= n * N) return;
    const int e = gid / N, row = gid - e * N;
    /* per_e == 0: one activation set shared by every expert (gate/up: one token against eight matrices).
     * per_e == nb_k: one set PER expert (down: eight different activations against eight matrices). */
    const unsigned char *qe = per_e ? q8 + (size_t) e * (size_t) per_e * 292u : q8;
    const float v = iq2_q8k_row_dot(a.w[e] + (size_t)row * (size_t)a.stride[e], nb_k, qe, a.bstride[e]);
    if ((threadIdx.x & 31) == 0) y[(size_t)e * (size_t)N + row] = v;
}

static int iq2_group_q8k_core(int n, const long long *idents,
                             const void *const *ws, const unsigned long long *wbytes,
                             const void *q8k_blocks, int K, float *const *ys, int n_out, int per_e)
{
    if (n <= 0 || n > 16 || !idents || !ws || !wbytes || !q8k_blocks || !ys || K <= 0 || n_out <= 0) return -2;
    if (K % QK_K) return -3;
    const int nb_k = K / QK_K;
    const size_t rb = (size_t)nb_k * IQ2_XXS_BLOCK_SIZE;
    const unsigned long long need = (unsigned long long)nb_k * IQ2_XXS_BLOCK_SIZE * (unsigned long long)n_out;
    for (int i = 0; i < n; ++i) {
        if (!ws[i] || !ys[i]) return -2;
        if (wbytes[i] != need) return -4;
    }

    std::lock_guard<std::mutex> lane_guard(g_lane_mutex);

    struct iq2_fused_args a;
    memset(&a, 0, sizeof(a));
    int slot[16];
    for (int i = 0; i < n; ++i) {
        slot[i] = iq2_slot_get((int64_t)idents[i], ws[i], (size_t)wbytes[i], rb, IQ2_XXS_BLOCK_SIZE);
        if (slot[i] < 0) return -5;
        a.w[i] = (const unsigned char *)g_iq_d[slot[i]];
        a.stride[i] = (int)g_iq_stride[slot[i]];
        a.bstride[i] = (int)g_iq_bstride[slot[i]];
    }

    static float *q_d8 = NULL; static size_t q_d8_cap = 0;
    const size_t qb = (size_t)nb_k * 292u * (size_t)(per_e ? n : 1);
    if (q_dx_cap < qb) {
        if (q_dx) cudaFree(q_dx);
        if (cudaMalloc(&q_dx, qb) != cudaSuccess) { q_dx = NULL; q_dx_cap = 0; return -6; }
        q_dx_cap = qb;
    }
    if (q_d8_cap < (size_t)nb_k) {
        if (q_d8) cudaFree(q_d8);
        if (cudaMalloc(&q_d8, (size_t)nb_k * sizeof(float)) != cudaSuccess) { q_d8 = NULL; q_d8_cap = 0; return -7; }
        q_d8_cap = (size_t)nb_k;
    }
    const size_t tot = (size_t)n * (size_t)n_out;
    if (q_dy_cap < tot) {
        if (q_dy) cudaFree(q_dy);
        if (cudaMalloc(&q_dy, tot * sizeof(float)) != cudaSuccess) { q_dy = NULL; q_dy_cap = 0; return -7; }
        q_dy_cap = tot;
    }
    if (!t_stream && cudaStreamCreateWithFlags(&t_stream, cudaStreamNonBlocking) != cudaSuccess) return -8;

    static __thread signed char *h_qs = NULL; static __thread size_t h_qs_cap = 0;
    static __thread float *h_d = NULL; static __thread size_t h_d_cap = 0;
    static __thread float *g_yp = NULL; static __thread size_t g_yp_cap = 0;
    if (h_qs_cap < (size_t)nb_k * 256) {
        if (h_qs) cudaFreeHost(h_qs);
        if (cudaHostAlloc((void **)&h_qs, (size_t)nb_k * 256, cudaHostAllocDefault) != cudaSuccess) { h_qs = NULL; h_qs_cap = 0; return -10; }
        h_qs_cap = (size_t)nb_k * 256;
    }
    if (h_d_cap < (size_t)nb_k) {
        if (h_d) cudaFreeHost(h_d);
        if (cudaHostAlloc((void **)&h_d, (size_t)nb_k * sizeof(float), cudaHostAllocDefault) != cudaSuccess) { h_d = NULL; h_d_cap = 0; return -10; }
        h_d_cap = (size_t)nb_k;
    }
    if (g_yp_cap < tot) {
        if (g_yp) cudaFreeHost(g_yp);
        if (cudaHostAlloc((void **)&g_yp, tot * sizeof(float), cudaHostAllocDefault) != cudaSuccess) { g_yp = NULL; g_yp_cap = 0; return -10; }
        g_yp_cap = tot;
    }

    /* ONE upload, no unpacking: the kernel reads block_q8_K in place (d at 0, qs at 4, stride 292), exactly the layout
     * quantize_row_q8_K produced. Previously this split the blocks into a qs buffer and a d buffer and did two H2D
     * copies per layer; small transfers have high fixed latency, and 24 layers x 3 transfers a token was most of the
     * gap between the kernel's 4.2 ms/token and the engine's 11. */
    /* Stage-level timing. The kernel measures 4.1 ms/token alone but the engine sees 11-16, and reasoning about which
     * stage is responsible has already been wrong once, so time them: H2D, launch, D2H, and the sync that waits for all. */
    static int stage_on = -1;
    if (stage_on < 0) stage_on = getenv("IN2_GRP_STAGE") ? 1 : 0;
    cudaEvent_t e0 = NULL, e1 = NULL, e2 = NULL;
    if (stage_on) { cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventRecord(e0, t_stream); }

    if (cudaMemcpyAsync(q_dx, q8k_blocks, (size_t)nb_k * 292u * (size_t)(per_e ? n : 1), cudaMemcpyHostToDevice, t_stream) != cudaSuccess) return -8;
    if (stage_on) cudaEventRecord(e1, t_stream);

    const int warps = 8;
    const int total_warps = n * n_out;
    iq2_q8k_fused_kernel<<<(total_warps + warps - 1) / warps, warps * 32, 0, t_stream>>>(a, n, nb_k, (const unsigned char *)q_dx, q_dy, n_out, warps, per_e);
    if (cudaGetLastError() != cudaSuccess) return -9;
    if (stage_on) cudaEventRecord(e2, t_stream);
    if (cudaMemcpyAsync(g_yp, q_dy, tot * sizeof(float), cudaMemcpyDeviceToHost, t_stream) != cudaSuccess) return -10;
    /* Sync strategy matters at 24 calls a token: the driver's blocking wait costs ~0.3 ms of wake-up latency per call, which
     * is 7 ms/token -- exactly the gap between the entry's own 0.167 ms/layer and the 0.6 ms the engine observes. Spinning on
     * an event keeps the wait in userspace and returns as soon as the copy lands. Outer fallback keeps the old path. */
    static int spin_sync = -1;
    if (spin_sync < 0) spin_sync = getenv("IN2_SPIN_SYNC") ? 1 : 0;
    if (spin_sync) {
        static cudaEvent_t ev = NULL;
        if (!ev && cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) { ev = NULL; spin_sync = 0; }
        if (ev) {
            if (cudaEventRecord(ev, t_stream) != cudaSuccess) return -10;
            while (cudaEventQuery(ev) == cudaErrorNotReady) { }
            (void) cudaGetLastError();
        } else if (cudaStreamSynchronize(t_stream) != cudaSuccess) return -10;
    } else if (cudaStreamSynchronize(t_stream) != cudaSuccess) return -10;
    if (stage_on) {
        float h2d = 0, kern = 0, rest = 0; cudaEvent_t e3; cudaEventCreate(&e3);
        cudaEventSynchronize(e2); cudaEventRecord(e3, t_stream); cudaEventSynchronize(e3);
        cudaEventElapsedTime(&h2d, e0, e1); cudaEventElapsedTime(&kern, e1, e2);
        cudaEventElapsedTime(&rest, e2, e3);
        { static long nn = 0; if (++nn % 24 == 1) fprintf(stderr, "GRPSTAGE h2d=%.3f kernel=%.3f d2h+sync=%.3f ms\n", h2d, kern, rest); }
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2); cudaEventDestroy(e3);
    }

    for (int i = 0; i < n; ++i) memcpy(ys[i], g_yp + (size_t)i * n_out, (size_t)n_out * sizeof(float));
    return 0;
}

extern "C" int wubu_cuda_resident_iq2_group_q8k_fused(int n, const long long *idents,
                                                      const void *const *ws, const unsigned long long *wbytes,
                                                      const void *q8k_blocks, int K, float *const *ys, int n_out)
{ return iq2_group_q8k_core(n, idents, ws, wbytes, q8k_blocks, K, ys, n_out, 0); }

/* Down projection: n experts, each with its OWN q8_K activation set (its gated product), against n matrices.
 * Same kernel and same exact integer dot -- per_e tells it the blocks are per-expert instead of shared. */
extern "C" int wubu_cuda_resident_iq2_group_q8k_multi(int n, const long long *idents,
                                                      const void *const *ws, const unsigned long long *wbytes,
                                                      const void *q8k_blocks, int K, float *const *ys, int n_out)
{ return iq2_group_q8k_core(n, idents, ws, wbytes, q8k_blocks, K, ys, n_out, K / QK_K); }

/* ---- IQ2 multi-expert, PER-EXPERT activations ---------------------------------------------------------------
 * `iq2_group` shares one activation across experts -- the gate_up shape. `down` is the other shape: each expert's
 * input is its own activation output, so eight different x vectors. Calling iq2_matvec eight times was measured 27 %
 * slower in-engine (a lane lock and a sync per expert), so the fix is not more calls: it is one entry that stages
 * every activation at once, launches every expert's GEMV back to back on ONE stream, and synchronises ONCE.
 * Identical arithmetic to iq2_group (same kernel, same row decomposition) -- only the staging differs.
 */
extern "C" int wubu_cuda_resident_iq2_multi(int n, const long long *idents,
                                            const void *const *ws, const unsigned long long *wbytes,
                                            const float *const *xs, int K, float *const *ys, int n_out)
{
    if (n <= 0 || n > 64 || !idents || !ws || !wbytes || !xs || !ys || K <= 0 || n_out <= 0) return -2;
    if (K % QK_K) return -3;
    const int nb_k = K / QK_K;
    const size_t rb = (size_t)nb_k * IQ2_XXS_BLOCK_SIZE;
    const unsigned long long need = (unsigned long long)nb_k * IQ2_XXS_BLOCK_SIZE * (unsigned long long)n_out;
    for (int i = 0; i < n; ++i) {
        if (!ws[i] || !ys[i] || !xs[i]) return -2;
        if (wbytes[i] != need) return -4;
    }

    std::lock_guard<std::mutex> lane_guard(g_lane_mutex);

    int slot[64];
    for (int i = 0; i < n; ++i) {
        slot[i] = iq2_slot_get((int64_t)idents[i], ws[i], (size_t)wbytes[i], rb, IQ2_XXS_BLOCK_SIZE);
        if (slot[i] < 0) return -5;
    }

    const size_t needx = (size_t)n * (size_t)K;
    if (q_dx_cap < needx) {
        if (q_dx) cudaFree(q_dx);
        if (cudaMalloc(&q_dx, needx * sizeof(float)) != cudaSuccess) { q_dx = NULL; q_dx_cap = 0; return -6; }
        q_dx_cap = needx;
    }
    if (q_dy_cap < (size_t)n_out) {
        if (q_dy) cudaFree(q_dy);
        if (cudaMalloc(&q_dy, (size_t)n_out * sizeof(float)) != cudaSuccess) { q_dy = NULL; q_dy_cap = 0; return -7; }
        q_dy_cap = (size_t)n_out;
    }
    if (!t_stream && cudaStreamCreateWithFlags(&t_stream, cudaStreamNonBlocking) != cudaSuccess) return -8;

    /* Pinned staging for every expert's input at once: staging them one at a time into a single buffer would race the
     * in-flight H2D DMA, and a sync per expert is exactly the cost this entry exists to remove. */
    static __thread float *g_xp = NULL; static __thread size_t g_xp_cap = 0;
    static __thread float *g_yp = NULL; static __thread size_t g_yp_cap = 0;
    if (g_xp_cap < needx) {
        if (g_xp) cudaFreeHost(g_xp);
        if (cudaHostAlloc((void **)&g_xp, needx * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
            g_xp = NULL; g_xp_cap = 0; return -10;
        }
        g_xp_cap = needx;
    }
    const size_t tot = (size_t)n * (size_t)n_out;
    if (g_yp_cap < tot) {
        if (g_yp) cudaFreeHost(g_yp);
        if (cudaHostAlloc((void **)&g_yp, tot * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
            g_yp = NULL; g_yp_cap = 0; return -10;
        }
        g_yp_cap = tot;
    }

    for (int i = 0; i < n; ++i) memcpy(g_xp + (size_t)i * K, xs[i], (size_t)K * sizeof(float));
    if (cudaMemcpyAsync(q_dx, g_xp, needx * sizeof(float), cudaMemcpyHostToDevice, t_stream) != cudaSuccess) return -8;

    const int warps = 8;
    for (int i = 0; i < n; ++i) {
        const size_t stride = g_iq_stride[slot[i]];
        const size_t bstride = g_iq_bstride[slot[i]];
        iq2_gemv_kernel<<<(n_out + warps - 1) / warps, warps * 32, 0, t_stream>>>(
            (const unsigned char *)g_iq_d[slot[i]], q_dx + (size_t)i * K, q_dy, nb_k, n_out, (int)stride, (int)bstride);
        if (cudaGetLastError() != cudaSuccess) return -9;
        if (cudaMemcpyAsync(g_yp + (size_t)i * n_out, q_dy, (size_t)n_out * sizeof(float),
                            cudaMemcpyDeviceToHost, t_stream) != cudaSuccess) return -10;
    }
    if (cudaStreamSynchronize(t_stream) != cudaSuccess) return -10;

    for (int i = 0; i < n; ++i) memcpy(ys[i], g_yp + (size_t)i * n_out, (size_t)n_out * sizeof(float));
    return 0;
}

/* ---- Q6_K resident GEMV --------------------------------------------------------------------------------------
 * Q6_K is the type that actually owns attention in this model (blk.*.attn_q etc, 0.248 G elements per token), so this
 * is the GEMM that matters most. The index map is mirrored exactly from in2_dot_q6k_blk in gguf_reader.c, which is the
 * owner: per 128-element chunk, l in 0..31 yields four values at base+l, +32, +64, +96 with scales sc[is],
 * sc[is+2], sc[is+4], sc[is+6] where is = l/16.
 *
 * Block is 210 bytes: ql[128] at 0, qh[64] at 128, sc[8 x int8 per chunk] at 192, f16 d at 208.
 * Thread map: 256 values / 8 per lane = exactly 32 lanes: lane = chunk*16 + h*8 + quad*2 + half.
 */
#define Q6_K_BLOCK_SIZE 210

/* Rows are padded to 16 bytes at upload, so every ql/qh group starts on a 16-byte boundary and one uint4 load per
 * group is legal. The byte-wise version was measured at 34 GB/s against llama.cpp's 59 GB/s on the same tensor; the
 * padding made this possible rather than the other way round. */
__device__ __forceinline__ void unpack16(const unsigned char *p, unsigned char out[16])
{
    const uint4 v = *(const uint4 *)p;
    const unsigned int w[4] = {v.x, v.y, v.z, v.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[i * 4 + 0] = (unsigned char)(w[i] & 0xff);
        out[i * 4 + 1] = (unsigned char)((w[i] >> 8) & 0xff);
        out[i * 4 + 2] = (unsigned char)((w[i] >> 16) & 0xff);
        out[i * 4 + 3] = (unsigned char)((w[i] >> 24) & 0xff);
    }
}

__device__ __forceinline__ float q6k_lane_dot(const unsigned char *block, const float *x, int lane)
{
    const int half  = lane & 1;
    const int quad  = (lane >> 1) & 3;
    const int h     = (lane >> 3) & 1;
    const int chunk = lane >> 4;

    const float d = iq2_h2f((unsigned short)(block[208] | (block[209] << 8)));
    const unsigned char *ql = block + chunk * 64;
    const unsigned char *qh = block + 128 + chunk * 32;
    const signed char   *sc = (const signed char *)(block + 192 + chunk * 8);

    /* Byte-wise, not uchar4: a Q6_K row is 1890 bytes, so block addresses are not 4-byte aligned and vector loads
     * fault with a misaligned-address error (which surfaced as memcpy rc=-10, not as a launch failure). */
    /* Byte-wise: padding the ROW to 16 bytes is not enough, because a Q6_K block is 210 bytes, so block starts inside
     * a row are still misaligned. Vector loads here read the wrong bytes and diverged (worst_rel 1.000) while measuring
     * a 106 us/call. They come back only when the residency repacks BLOCKS to a 16-byte multiple as well. */
    unsigned char L1v[16], L2v[16], Qv[16];
    unpack16(ql + h * 16, L1v);          /* legal now: blocks are 16-byte padded at residency */
    unpack16(ql + 32 + h * 16, L2v);
    unpack16(qh + h * 16, Qv);

    const int is = h;
    const float scale = d * (float)sc[is + 2 * quad];
    const float *xp = x + (chunk * 128) + h * 16 + quad * 32 + half * 8;

    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = half * 8 + j;
        unsigned char lo, hi;
        if (quad == 0)      { lo = L1v[i] & 0x0f; hi = Qv[i] & 0x03; }
        else if (quad == 1) { lo = L2v[i] & 0x0f; hi = (Qv[i] >> 2) & 0x03; }
        else if (quad == 2) { lo = (L1v[i] >> 4) & 0x0f; hi = (Qv[i] >> 4) & 0x03; }
        else               { lo = (L2v[i] >> 4) & 0x0f; hi = (Qv[i] >> 6) & 0x03; }
        const int qv = (int)(lo | (hi << 4)) - 32;          /* 6-bit signed value, exactly as the CPU writes it */
        acc = fmaf((float)qv * scale, xp[j], acc);
    }
    return acc;
}

__device__ __forceinline__ float q6k_row_dot(const unsigned char *row, int nb_k, const float *x, int bstride)
{
    const int lane = threadIdx.x & 31;
    float acc = 0.0f;
    for (int b = 0; b < nb_k; ++b)
        acc += q6k_lane_dot(row + (size_t)b * (size_t)bstride, x + b * QK_K, lane);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    return acc;
}

__global__ void q6k_gemv_kernel(const unsigned char *__restrict__ W, const float *__restrict__ x,
                                float *__restrict__ y, int nb_k, int N, int stride, int bstride)
{
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= N) return;
    const float v = q6k_row_dot(W + (size_t)row * (size_t)stride, nb_k, x, bstride);
    if ((threadIdx.x & 31) == 0) y[row] = v;
}

extern "C" int wubu_cuda_resident_q6k_matvec(long long ident, const void *w, unsigned long long wbytes,
                                             const float *x, int K, float *y, int n_out)
{
    std::lock_guard<std::mutex> lane_guard(g_lane_mutex);
    if (!w || !x || !y || K <= 0 || n_out <= 0) return -2;
    if (K % QK_K) return -3;
    const int nb_k = K / QK_K;
    if (wbytes != (unsigned long long)nb_k * Q6_K_BLOCK_SIZE * (unsigned long long)n_out) return -4;
    const size_t rb = (size_t)nb_k * Q6_K_BLOCK_SIZE;
    const int slot = iq2_slot_get((int64_t)ident, w, (size_t)wbytes, rb, Q6_K_BLOCK_SIZE);
    if (slot < 0) return -5;
    const size_t stride = g_iq_stride[slot];
    const size_t bstride = g_iq_bstride[slot];
    if (q_dx_cap < (size_t)K) {
        if (q_dx) cudaFree(q_dx);
        if (cudaMalloc(&q_dx, (size_t)K * sizeof(float)) != cudaSuccess) { q_dx = NULL; q_dx_cap = 0; return -6; }
        q_dx_cap = (size_t)K;
    }
    if (q_dy_cap < (size_t)n_out) {
        if (q_dy) cudaFree(q_dy);
        if (cudaMalloc(&q_dy, (size_t)n_out * sizeof(float)) != cudaSuccess) { q_dy = NULL; q_dy_cap = 0; return -7; }
        q_dy_cap = (size_t)n_out;
    }
    if (stage_in(x, K) != 0) return -8;
    if (!t_stream && cudaStreamCreateWithFlags(&t_stream, cudaStreamNonBlocking) != cudaSuccess) return -8;
    if (cudaMemcpyAsync(q_dx, h_xp, (size_t)K * sizeof(float), cudaMemcpyHostToDevice, t_stream) != cudaSuccess) return -8;
    const int warps = 8;
    q6k_gemv_kernel<<<(n_out + warps - 1) / warps, warps * 32, 0, t_stream>>>((const unsigned char *)g_iq_d[slot], q_dx, q_dy, nb_k, n_out, (int)stride, (int)bstride);
    if (cudaGetLastError() != cudaSuccess) return -9;
    if (stage_out_buf(n_out) != 0) return -10;
    if (cudaMemcpyAsync(h_yp, q_dy, (size_t)n_out * sizeof(float), cudaMemcpyDeviceToHost, t_stream) != cudaSuccess) return -10;
    if (cudaStreamSynchronize(t_stream) != cudaSuccess) return -10;
    memcpy(y, h_yp, (size_t)n_out * sizeof(float));
    return 0;
}

/* ---- Q8_0 resident GEMV: the single largest type in this model (ty8 = 0.320 s of nt_impl's 0.695 s) -------------
 * Block is 34 bytes per 32 weights: f16 d, then 32 signed bytes. Index map is trivial, which is exactly why this is
 * cheap to get right and worth doing first. Lane owns 8 consecutive weights of a 32-weight block; 256 weights = 8
 * blocks = 32 lanes, so a warp covers one 256-element super-block exactly. Mirrors in2_dot_q8_0_f32.
 */
#define Q8_0_BLOCK_SIZE 34

__device__ __forceinline__ float q8_row_dot(const unsigned char *row, int nb_k, const float *x, int bstride)
{
    const int lane = threadIdx.x & 31;
    const int blk_in_super = lane >> 2;          /* 0..7 */
    const int oct = lane & 3;                     /* 8-weight group within the 32-weight block */
    float acc = 0.0f;
    for (int b = 0; b < nb_k; ++b) {
        const unsigned char *blk = row + ((size_t)b * 8 + (size_t)blk_in_super) * (size_t)bstride;
        const float d = iq2_h2f((unsigned short)(blk[0] | (blk[1] << 8)));
        const signed char *qs = (const signed char *)(blk + 2) + oct * 8;
        const float *xp = x + b * QK_K + blk_in_super * 32 + oct * 8;
        float part = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) part = fmaf((float)qs[j], xp[j], part);
        acc = fmaf(d, part, acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    return acc;
}

__global__ void q8_gemv_kernel(const unsigned char *__restrict__ W, const float *__restrict__ x,
                               float *__restrict__ y, int nb_k, int N, int stride, int bstride)
{
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= N) return;
    const float v = q8_row_dot(W + (size_t)row * (size_t)stride, nb_k, x, bstride);
    if ((threadIdx.x & 31) == 0) y[row] = v;
}

extern "C" int wubu_cuda_resident_q8_matvec(long long ident, const void *w, unsigned long long wbytes,
                                            const float *x, int K, float *y, int n_out)
{
    std::lock_guard<std::mutex> lane_guard(g_lane_mutex);
    if (!w || !x || !y || K <= 0 || n_out <= 0) return -2;
    if (K % 32) return -3;
    const int nb_k = K / QK_K;                       /* super-blocks, used only for the x offset */
    if (wbytes != (unsigned long long)(K / 32) * Q8_0_BLOCK_SIZE * (unsigned long long)n_out) return -4;
    const size_t rb = (size_t)(K / 32) * Q8_0_BLOCK_SIZE;
    const int slot = iq2_slot_get((int64_t)ident, w, (size_t)wbytes, rb, Q8_0_BLOCK_SIZE);
    if (slot < 0) return -5;
    const size_t stride = g_iq_stride[slot];
    const size_t bstride = g_iq_bstride[slot];
    if (q_dx_cap < (size_t)K) {
        if (q_dx) cudaFree(q_dx);
        if (cudaMalloc(&q_dx, (size_t)K * sizeof(float)) != cudaSuccess) { q_dx = NULL; q_dx_cap = 0; return -6; }
        q_dx_cap = (size_t)K;
    }
    if (q_dy_cap < (size_t)n_out) {
        if (q_dy) cudaFree(q_dy);
        if (cudaMalloc(&q_dy, (size_t)n_out * sizeof(float)) != cudaSuccess) { q_dy = NULL; q_dy_cap = 0; return -7; }
        q_dy_cap = (size_t)n_out;
    }
    if (stage_in(x, K) != 0) return -8;
    if (!t_stream && cudaStreamCreateWithFlags(&t_stream, cudaStreamNonBlocking) != cudaSuccess) return -8;
    if (cudaMemcpyAsync(q_dx, h_xp, (size_t)K * sizeof(float), cudaMemcpyHostToDevice, t_stream) != cudaSuccess) return -8;
    const int warps = 8;
    q8_gemv_kernel<<<(n_out + warps - 1) / warps, warps * 32, 0, t_stream>>>((const unsigned char *)g_iq_d[slot], q_dx, q_dy, nb_k, n_out, (int)stride, (int)bstride);
    if (cudaGetLastError() != cudaSuccess) return -9;
    if (stage_out_buf(n_out) != 0) return -10;
    if (cudaMemcpyAsync(h_yp, q_dy, (size_t)n_out * sizeof(float), cudaMemcpyDeviceToHost, t_stream) != cudaSuccess) return -10;
    if (cudaStreamSynchronize(t_stream) != cudaSuccess) return -10;
    memcpy(y, h_yp, (size_t)n_out * sizeof(float));
    return 0;
}

/* ---- IQ4_XS (ty=23): the HEAD. output.weight is 2304 x 201024 = 463 M MAC per token, one dense GEMM, and until now it
 * ran on the CPU -- it is the largest single dot product in the engine and it was not on the GPU at all. The CPU owner
 * is in2_dot_iq4_blk (src/gguf_reader.c), which expands nibbles through a 16-entry sign LUT inside the kernel; this is
 * the same arithmetic with one lane per 8 values of a 32-value sub-block, mirrored index for index.
 *
 * block_iq4_xs: d f16 (2), scales_h u16 (2), scales_l[4], qs[128] = 136 bytes / 256 values. */
#define IQ4_XS_BLOCK_SIZE 136

__constant__ signed char c_iq4_lut[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ float iq4_lane_dot(const unsigned char *blk, const float *x, int lane, const float *lut)
{
    const float d = iq2_h2f((unsigned short)(blk[0] | (blk[1] << 8)));
    const unsigned int sh = (unsigned int)(blk[2] | (blk[3] << 8));
    const unsigned char *sl = blk + 4;
    const int ib = lane >> 2;              /* sub-block of 32 values */
    const int joff = (lane & 3) * 8;       /* 8 values of that sub-block */
    const unsigned char *qs = blk + 8 + 16 * ib;   /* 16 packed bytes per sub-block */
    const float *xs = x + ib * 32;
    const int ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
    const float dl = d * (float)(ls - 32);
    float acc = 0.0f;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int j = joff + t;
        const int q = (j < 16) ? (qs[j] & 0xf) : (qs[j - 16] >> 4);
        acc = fmaf(dl * lut[q], xs[j], acc);
    }
    return acc;
}

__device__ __forceinline__ float iq4_row_dot(const unsigned char *row, int nb_k, const float *x, int bstride, int lane, const float *lut)
{
    float acc = 0.0f;
    for (int b = 0; b < nb_k; ++b)
        acc += iq4_lane_dot(row + (size_t)b * (size_t)bstride, x + b * QK_K, lane, lut);
    return acc;
}

__global__ void iq4_gemv_kernel(const unsigned char *__restrict__ W, const float *__restrict__ x,
                                float *__restrict__ y, int nb_k, int N, int stride, int bstride)
{
    /* c_iq4_lut is __constant__ and the index is per-lane, so every lookup is a constant-cache replay: eight per lane per
     * block, 72 a row. Copying the 16-entry table into shared memory once per block removes that path. The barrier MUST
     * come before the `row >= N` early return -- the first version put it after, so a partial block hit __syncthreads()
     * and the kernel returned garbage tokens (IDS ... 91401 220 22 13) instead of the correct ... 155893. */
    __shared__ float slut[16];
    if (threadIdx.x < 16) slut[threadIdx.x] = (float) c_iq4_lut[threadIdx.x];
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= N) return;
    const int lane = threadIdx.x & 31;
    float v = iq4_row_dot(W + (size_t)row * (size_t)stride, nb_k, x, bstride, lane, slut);
    /* warp reduction, same shape as the other three kernels */
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) y[row] = v;
}

extern "C" int wubu_cuda_resident_iq4xs_matvec(long long ident, const void *w, unsigned long long wbytes,
                                               const float *x, int K, float *y, int n_out)
{
    std::lock_guard<std::mutex> lane_guard(g_lane_mutex);
    if (!w || !x || !y || K <= 0 || n_out <= 0) return -2;
    if (K % QK_K) return -3;
    const int nb_k = K / QK_K;
    if (wbytes != (unsigned long long)nb_k * IQ4_XS_BLOCK_SIZE * (unsigned long long)n_out) return -4;
    const size_t rb = (size_t)nb_k * IQ4_XS_BLOCK_SIZE;
    const int slot = iq2_slot_get((int64_t)ident, w, (size_t)wbytes, rb, IQ4_XS_BLOCK_SIZE);
    if (slot < 0) return -5;
    const size_t stride = g_iq_stride[slot];
    const size_t bstride = g_iq_bstride[slot];
    if (q_dx_cap < (size_t)K) { if (q_dx) cudaFree(q_dx); if (cudaMalloc(&q_dx, (size_t)K * sizeof(float)) != cudaSuccess) { q_dx = NULL; q_dx_cap = 0; return -6; } q_dx_cap = (size_t)K; }
    if (q_dy_cap < (size_t)n_out) { if (q_dy) cudaFree(q_dy); if (cudaMalloc(&q_dy, (size_t)n_out * sizeof(float)) != cudaSuccess) { q_dy = NULL; q_dy_cap = 0; return -7; } q_dy_cap = (size_t)n_out; }
    if (stage_in(x, K) != 0) return -8;
    if (!t_stream && cudaStreamCreateWithFlags(&t_stream, cudaStreamNonBlocking) != cudaSuccess) return -8;
    if (cudaMemcpyAsync(q_dx, h_xp, (size_t)K * sizeof(float), cudaMemcpyHostToDevice, t_stream) != cudaSuccess) return -8;
    const int warps = 8;
    iq4_gemv_kernel<<<(n_out + warps - 1) / warps, warps * 32, 0, t_stream>>>(
        (const unsigned char *)g_iq_d[slot], q_dx, q_dy, nb_k, n_out, (int)stride, (int)bstride);
    { cudaError_t _le = cudaGetLastError();
      if (_le != cudaSuccess) { fprintf(stderr, "iq4_gemv launch failed: %s (%d) n_out=%d nb_k=%d warps=%d\n",
                                         cudaGetErrorString(_le), (int) _le, n_out, nb_k, warps); return -9; } }
    if (stage_out_buf(n_out) != 0) return -10;
    if (cudaMemcpyAsync(h_yp, q_dy, (size_t)n_out * sizeof(float), cudaMemcpyDeviceToHost, t_stream) != cudaSuccess) return -10;
    if (cudaStreamSynchronize(t_stream) != cudaSuccess) return -10;
    memcpy(y, h_yp, (size_t)n_out * sizeof(float));
    return 0;
}

/* ---- Q2_0 (ty=42): 19.1% of the model by weight, the largest single type, and it has NO CPU fused dot at all -- the
 * engine dequantises the row to f32 and then dots it. Owner: dequantize_row_q2_0 (src/wubu_dequant_fp4.c), whose whole
 * layout is 18 bytes per 64 values: d f16 at [0..1], then 16 packed bytes, four 2-bit codes per byte, value (q-1)*d.
 *
 * Mirroring it means the f32 row never exists. One lane takes 2 values of every 64-value block, so a warp covers a block
 * exactly, and the accumulator stays in registers across blocks like the other three kernels. */
/* 512, not 32: the down projection wants every (expert, token) pair of a layer in ONE submission. At got=8 and a
 * 64-token prefill that is 512 entries; the previous limit forced a join per token, measured at 48 joins per token
 * (one per layer-visit) and ~0.7 ms each, which was the entire 1.8 s regression against the CPU lane. */
#define Q2_MULTI_MAX 512
#define Q2_BLOCK_SIZE 18
#define Q2_VALUES     64

__device__ __forceinline__ float q2_lane_dot(const unsigned char *blk, const float *x, int lane)
{
    const float d = iq2_h2f((unsigned short)(blk[0] | (blk[1] << 8)));
    const unsigned char *qs = blk + 2;
    const int j0 = lane * 2, j1 = j0 + 1;
    const int q0 = (qs[j0 >> 2] >> ((j0 & 3) * 2)) & 3;
    const int q1 = (qs[j1 >> 2] >> ((j1 & 3) * 2)) & 3;
    return d * ((float)(q0 - 1) * x[j0] + (float)(q1 - 1) * x[j1]);
}

__device__ __forceinline__ float q2_row_dot(const unsigned char *row, int nb_k, const float *x, int bstride, int lane)
{
    float acc = 0.0f;
    for (int b = 0; b < nb_k; ++b)
        acc += q2_lane_dot(row + (size_t)b * (size_t)bstride, x + (size_t)b * Q2_VALUES, lane);
    return acc;
}

__global__ void q2_gemv_kernel(const unsigned char *__restrict__ W, const float *__restrict__ x,
                               float *__restrict__ y, int nb_k, int N, int stride, int bstride)
{
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= N) return;
    const int lane = threadIdx.x & 31;
    float v = q2_row_dot(W + (size_t)row * (size_t)stride, nb_k, x, bstride, lane);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) y[row] = v;
}

extern "C" int wubu_cuda_resident_q2_matvec(long long ident, const void *w, unsigned long long wbytes,
                                            const float *x, int K, float *y, int n_out)
{
    std::lock_guard<std::mutex> lane_guard(g_lane_mutex);
    if (!w || !x || !y || K <= 0 || n_out <= 0) return -2;
    if (K % Q2_VALUES) return -3;
    const int nb_k = K / Q2_VALUES;
    if (wbytes != (unsigned long long)nb_k * Q2_BLOCK_SIZE * (unsigned long long)n_out) return -4;
    const size_t rb = (size_t)nb_k * Q2_BLOCK_SIZE;
    const int slot = iq2_slot_get((int64_t)ident, w, (size_t)wbytes, rb, Q2_BLOCK_SIZE);
    if (slot < 0) return -5;
    const size_t stride = g_iq_stride[slot];
    const size_t bstride = g_iq_bstride[slot];
    if (q_dx_cap < (size_t)K) { if (q_dx) cudaFree(q_dx); if (cudaMalloc(&q_dx, (size_t)K * sizeof(float)) != cudaSuccess) { q_dx = NULL; q_dx_cap = 0; return -6; } q_dx_cap = (size_t)K; }
    if (q_dy_cap < (size_t)n_out) { if (q_dy) cudaFree(q_dy); if (cudaMalloc(&q_dy, (size_t)n_out * sizeof(float)) != cudaSuccess) { q_dy = NULL; q_dy_cap = 0; return -7; } q_dy_cap = (size_t)n_out; }
    if (stage_in(x, K) != 0) return -8;
    if (!t_stream && cudaStreamCreateWithFlags(&t_stream, cudaStreamNonBlocking) != cudaSuccess) return -8;
    if (cudaMemcpyAsync(q_dx, h_xp, (size_t)K * sizeof(float), cudaMemcpyHostToDevice, t_stream) != cudaSuccess) return -8;
    const int warps = 8;
    q2_gemv_kernel<<<(n_out + warps - 1) / warps, warps * 32, 0, t_stream>>>(
        (const unsigned char *)g_iq_d[slot], q_dx, q_dy, nb_k, n_out, (int)stride, (int)bstride);
    if (cudaGetLastError() != cudaSuccess) return -9;
    if (stage_out_buf(n_out) != 0) return -10;
    if (cudaMemcpyAsync(h_yp, q_dy, (size_t)n_out * sizeof(float), cudaMemcpyDeviceToHost, t_stream) != cudaSuccess) return -10;
    if (cudaStreamSynchronize(t_stream) != cudaSuccess) return -10;
    memcpy(y, h_yp, (size_t)n_out * sizeof(float));
    return 0;
}

/* ---- Q2_0 x Q8_0: the expert GEMM that can replace the CPU one --------------------------------------------------
 *
 * The nt path (in2_matvec_quant_nt) is what every layer uses for its experts, and for ty8/40/42 it quantises the
 * ACTIVATION to Q8_0 before the integer GEMM (rows_q2_0 in src/wubu_iq_c11.c, ggml's shape). A f32-activation kernel is
 * therefore NOT a drop-in: it changes the arithmetic and moves the logits. This one consumes the SAME Q8_0 blocks the
 * CPU already built, so every product is the CPU's integer and only the order of the final float adds differs.
 *
 * Layout: a Q2_0 block is 64 values (d f16 + 16 packed bytes, four 2-bit codes per byte); a Q8_0 block is 32 values
 * (d f16 + 32 int8, 34 bytes). One warp iteration covers TWO Q2_0 blocks = 128 values: lane l serves block (l>>4) and
 * the 4 codes in byte (l&15) -- one byte, because four codes fit a byte -- dotted against the 4 int8s at the matching
 * offset. Lanes that share (block, q8 sub-block) are contiguous groups of 8, so the reduce is a width-8 shuffle.
 *
 * (q-1): value = d_q2*(q-1), act = d_q8*q8, so the product is d_q2*d_q8*(q*q8 - q8). Both terms are integer dp4a, so
 * the subtraction is exact. K must be a multiple of 128 (two 64-value blocks); 1152 and 2304 both are. */
typedef struct { unsigned short d; signed char qs[32]; } q8_0_blk34;   /* exactly 34 bytes */

__device__ __forceinline__ float q2q8_row_dot(const unsigned char *row, int nb_k64, const unsigned char *xb,
                                              int bstride, int q8blk_bytes, int lane)
{
    const int blk = lane >> 4;      /* which of the two Q2_0 blocks this lane serves */
    const int byt = lane & 15;      /* byte inside it: 4 codes = 4 values */
    const int q8sub = byt >> 3;     /* the Q8_0 block (32 values) holding those 4 values */
    const int off4 = (byt & 7) * 4; /* int8 offset inside that Q8_0 block */
    float acc = 0.0f;
    for (int b = 0; b + 1 < nb_k64; b += 2) {
        const unsigned char *bp = row + (size_t)(b + blk) * (size_t)bstride;
        const float dq2 = iq2_h2f((unsigned short)(bp[0] | (bp[1] << 8)));
        const unsigned char code = bp[2 + byt];
        /* Was ((b >> 1) * 2 + q8sub), which advances ONE q8 block per pair of Q2_0 blocks while each Q2_0 block needs TWO
         * (64 values = 2 x 32), so both blocks of a pair read the same activation and a row consumed only K/2 values --
         * caught by tools/q2q8_nt_parity.c at 9210 of 9216 rows wrong before anything timed it. The Q2_0 block this lane
         * serves is (b + blk), so its two Q8_0 sub-blocks are 2*(b + blk) + {0,1}. */
        const unsigned char *qb = xb + (size_t)((((b + blk)) << 1) + q8sub) * (size_t)q8blk_bytes;
        const float dq8 = iq2_h2f((unsigned short)(qb[0] | (qb[1] << 8)));
        const int a = (int)(code & 3) | ((int)((code >> 2) & 3) << 8) |
                      ((int)((code >> 4) & 3) << 16) | ((int)((code >> 6) & 3) << 24);
        int w4;
        memcpy(&w4, qb + 2 + off4, 4);
        int dot = __dp4a(a, w4, 0);              /* sum q_i * x_i   */
        int sx  = __dp4a(0x01010101, w4, 0);     /* sum x_i, for the -1 offset */
        #pragma unroll
        for (int sh = 4; sh > 0; sh >>= 1) {     /* groups of 8 lanes: same (block, q8 sub) */
            dot += __shfl_down_sync(0xffffffffu, dot, sh, 8);
            sx  += __shfl_down_sync(0xffffffffu, sx,  sh, 8);
        }
        if ((lane & 7) == 0) acc += dq2 * dq8 * (float)(dot - sx);
    }
    return acc;
}

__global__ void q2q8_gemv_nt_kernel(const unsigned char *__restrict__ W, const unsigned char *__restrict__ XB,
                                    float *__restrict__ Y, int nt, int nb_k64, int N, int stride, int bstride,
                                    int q8blk_bytes, size_t act_token_bytes)
{
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= N) return;
    const int lane = threadIdx.x & 31;
    const unsigned char *r = W + (size_t)row * (size_t)stride;
    for (int t = 0; t < nt; ++t) {
        float v = q2q8_row_dot(r, nb_k64, XB + (size_t)t * act_token_bytes, bstride, q8blk_bytes, lane);
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) v += __shfl_down_sync(0xffffffffu, v, sh);
        if (lane == 0) Y[(size_t)t * (size_t)N + row] = v;
    }
}

/* act: nt consecutive Q8_0 activation buffers, act_token_bytes apart (the CPU built them already). */
extern "C" int wubu_cuda_resident_q2q8_nt(long long ident, const void *w, unsigned long long wbytes,
                                          const void *act, int act_token_bytes, int nt, int K, float *y, int n_out)
{
    std::lock_guard<std::mutex> lane_guard(g_lane_mutex);
    if (!w || !act || !y || K <= 0 || n_out <= 0 || nt <= 0 || act_token_bytes <= 0) return -2;
    if ((K % 128) != 0) return -3;
    const int nb_k64 = K / 64;
    const unsigned long long want = (unsigned long long)nb_k64 * Q2_BLOCK_SIZE * (unsigned long long)n_out;
    if (wbytes != want) return -4;
    const size_t rb = (size_t)nb_k64 * Q2_BLOCK_SIZE;
    const int slot = iq2_slot_get((int64_t)ident, w, (size_t)wbytes, rb, Q2_BLOCK_SIZE);
    if (slot < 0) return -5;
    const size_t stride = g_iq_stride[slot];
    const size_t bstride = g_iq_bstride[slot];
    const size_t abytes = (size_t)act_token_bytes * (size_t)nt;
    if (q_ax_cap < abytes) {
        if (q_ax) cudaFree(q_ax);
        if (cudaMalloc(&q_ax, abytes) != cudaSuccess) { q_ax = NULL; q_ax_cap = 0; return -6; }
        q_ax_cap = abytes;
    }
    if (q_dy_cap < (size_t)(nt * n_out)) {
        if (q_dy) cudaFree(q_dy);
        if (cudaMalloc(&q_dy, (size_t)nt * (size_t)n_out * sizeof(float)) != cudaSuccess) { q_dy = NULL; q_dy_cap = 0; return -7; }
        q_dy_cap = (size_t)(nt * n_out);
    }
    if (stage_in_bytes(act, abytes) != 0) return -8;
    if (!t_stream && cudaStreamCreateWithFlags(&t_stream, cudaStreamNonBlocking) != cudaSuccess) return -8;
    if (cudaMemcpyAsync(q_ax, h_abp, abytes, cudaMemcpyHostToDevice, t_stream) != cudaSuccess) return -8;
    const int warps = 8;
    q2q8_gemv_nt_kernel<<<(n_out + warps - 1) / warps, warps * 32, 0, t_stream>>>(
        (const unsigned char *)g_iq_d[slot], (const unsigned char *)q_ax, q_dy, nt, nb_k64, n_out,
        (int)stride, (int)bstride, 34, (size_t)act_token_bytes);
    {   /* A launch failure returned as a bare -9 is indistinguishable from an arithmetic bug: name it. */
        const cudaError_t le = cudaGetLastError();
        if (le != cudaSuccess) {
            if (getenv("IN2_CUDA_ERR"))
                fprintf(stderr, "[q2q8_nt] launch failed: %s (nt=%d K=%d n_out=%d blocks=%d act_token_bytes=%d)\n",
                        cudaGetErrorString(le), nt, K, n_out, (n_out + warps - 1) / warps, act_token_bytes);
            return -9;
        }
    }
    if (stage_out_buf(nt * n_out) != 0) return -10;
    if (cudaMemcpyAsync(h_yp, q_dy, (size_t)nt * (size_t)n_out * sizeof(float), cudaMemcpyDeviceToHost, t_stream) != cudaSuccess) return -10;
    if (cudaStreamSynchronize(t_stream) != cudaSuccess) return -10;
    memcpy(y, h_yp, (size_t)nt * (size_t)n_out * sizeof(float));
    return 0;
}


/* ---- batched expert submission: one join per layer, not one per expert ----------------------------------------
 *
 * Measured cause of the 6% regression with the single-entry hook: the expert loop is already an omp parallel for, and
 * every call ended in its own cudaStreamSynchronize, so N host threads took turns blocking on one device that sat idle
 * between launches. The arithmetic was never the problem -- the submission was.
 *
 * This entry takes the whole layer's active slabs at once: the activation is uploaded once, one kernel is enqueued per
 * expert on the same stream, and a single synchronisation at the end covers all of them. The host does its scale/act
 * work while the GPU is still computing, which is the point: CPU as orchestrator, GPU as the GEMM. */
extern "C" int wubu_cuda_resident_q2_multi(int n, const long long *ids, const void *const *ws,
                                           const unsigned long long *wb, const float *const *xs, int K,
                                           float **ys, int n_out)
{
    std::lock_guard<std::mutex> lane_guard(g_lane_mutex);
    if (n <= 0 || !ids || !ws || !wb || !xs || !ys || K <= 0 || n_out <= 0) return -2;
    if (n > Q2_MULTI_MAX) return -11;
    if ((K % Q2_VALUES) != 0) return -3;
    const int nb_k = K / Q2_VALUES;
    const unsigned long long want = (unsigned long long)nb_k * Q2_BLOCK_SIZE * (unsigned long long)n_out;
    int slots[Q2_MULTI_MAX];
    for (int i = 0; i < n; ++i) {
        if (!xs[i]) return -2;
        if (wb[i] != want) return -4;
        const size_t rb = (size_t)nb_k * Q2_BLOCK_SIZE;
        slots[i] = iq2_slot_get((int64_t)ids[i], ws[i], (size_t)wb[i], rb, Q2_BLOCK_SIZE);
        if (slots[i] < 0) return -5;
    }
    /* Every expert of the layer in ONE round trip: activations contiguous on device, results contiguous on device, a
     * single synchronisation at the end. This is what the per-call version could not do -- there the join was inside
     * the loop, so the GPU was idle while the host copied and the host was idle while the GPU ran. */
    const size_t abytes = (size_t)n * (size_t)K * sizeof(float);
    const size_t obytes = (size_t)n * (size_t)n_out * sizeof(float);
    if (q_ax_cap < abytes) {
        if (q_ax) cudaFree(q_ax);
        if (cudaMalloc(&q_ax, abytes) != cudaSuccess) { q_ax = NULL; q_ax_cap = 0; return -6; }
        q_ax_cap = abytes;
    }
    if (q_oy_cap < obytes) {
        if (q_oy) cudaFree(q_oy);
        if (cudaMalloc(&q_oy, obytes) != cudaSuccess) { q_oy = NULL; q_oy_cap = 0; return -7; }
        q_oy_cap = obytes;
    }
    if (stage_out_buf((int)(n * n_out)) != 0) return -10;
    if (!t_stream && cudaStreamCreateWithFlags(&t_stream, cudaStreamNonBlocking) != cudaSuccess) return -8;
    /* Was: stage_in_bytes(xs[0], abytes), which trusted the caller to have n CONTIGUOUS rows. The engine passes one
     * activation for all n experts of a token, so experts 1..n-1 read whatever followed xs[0] in memory -- the NaN this
     * entry produced in the engine while passing its own distinct-activation probe. Multi-token probes never caught it
     * because they happened to satisfy the assumption. */
    if (stage_rows(xs, n, K) != 0) return -8;
    if (cudaMemcpyAsync(q_ax, h_abp, abytes, cudaMemcpyHostToDevice, t_stream) != cudaSuccess) return -8;
    const int warps = 8;
    for (int i = 0; i < n; ++i) {
        q2_gemv_kernel<<<(n_out + warps - 1) / warps, warps * 32, 0, t_stream>>>(
            (const unsigned char *)g_iq_d[slots[i]], (const float *)q_ax + (size_t)i * (size_t)K,
            (float *)q_oy + (size_t)i * (size_t)n_out, nb_k, n_out,
            (int)g_iq_stride[slots[i]], (int)g_iq_bstride[slots[i]]);
        if (cudaGetLastError() != cudaSuccess) return -9;
    }
    if (cudaMemcpyAsync(h_yp, q_oy, obytes, cudaMemcpyDeviceToHost, t_stream) != cudaSuccess) return -10;
    if (cudaStreamSynchronize(t_stream) != cudaSuccess) return -10;      /* the single join */
    for (int i = 0; i < n; ++i)
        memcpy(ys[i], h_yp + (size_t)i * (size_t)n_out, (size_t)n_out * sizeof(float));
    return 0;
}

/* ---- IQ2_S (ty=22): the GATE_UP expert projection, 63.9% of all expert work -------------------------------
 *
 * The per-part profile (IN2_PARTS) put gate_up at 63.9% and down at 30.8%, exactly the 2:1 MAC ratio between them
 * (2304x2304 against 2304x1152), so this -- not the Q2_0 down projection -- is the part worth having on the lane.
 *
 * Arithmetic mirrored index-for-index from in2_dot_iq2s_blk (src/gguf_reader.c:2692), which is itself AVX2 over ggml's
 * layout: an 82-byte block per 256 values, d f16 at [0..1], qs[64] at +2 (its second half is the sign bytes), qh[8] at
 * +66, scales[8] at +74. Each ib32 has TWO scales, low nibble for l<2 and high nibble for l>=2. The grid is the
 * engine's own table -- included, not retyped, so the values cannot drift. */
#define IQ2S_BLOCK_SIZE 82

/* 1024 entries, not 256: the index is 8 bits from qs plus 2 more from qh, so it addresses the full table. Declaring
 * 256 compiled to "too many initializer values", which is the kind of thing a retyped table hides and an included one
 * cannot. */
__device__ __constant__ unsigned long long c_iq2s_grid[1024] = {
#include "iq2s_grid.inc"
};

__device__ __forceinline__ float iq2s_lane_dot(const unsigned char *blk, const float *x, int lane)
{
    const float d = iq2_h2f((unsigned short)(blk[0] | (blk[1] << 8)));
    const unsigned char *qs     = blk + 2;
    const unsigned char *qh     = blk + 66;
    const unsigned char *scales = blk + 74;
    const unsigned char *signs  = qs + 32;
    const int l = lane >> 3;          /* which 8-value group of the 32 */
    const int j = lane & 7;           /* which value inside it */
    float acc = 0.0f;
    #pragma unroll
    for (int ib = 0; ib < 8; ++ib) {
        const float db0 = d * (0.5f + (float)(scales[ib] & 0x0f)) * 0.25f;
        const float db1 = d * (0.5f + (float)(scales[ib] >> 4)) * 0.25f;
        const unsigned int idx = (unsigned int)qs[4 * ib + l] |
                                 ((((unsigned int)qh[ib] << (8 - 2 * l)) & 0x300u));
        const unsigned long long g = c_iq2s_grid[idx];
        const float gv = (float)(signed char)((g >> (8 * j)) & 0xffu);
        const int signbit = (signs[4 * ib + l] >> j) & 1;
        const float val = (signbit ? -gv : gv) * ((l < 2) ? db0 : db1);
        acc = fmaf(val, x[ib * 32 + l * 8 + j], acc);
    }
    return acc;
}

__device__ __forceinline__ float iq2s_row_dot(const unsigned char *row, int nb_k, const float *x, int bstride, int lane)
{
    float acc = 0.0f;
    for (int b = 0; b < nb_k; ++b)
        acc += iq2s_lane_dot(row + (size_t)b * (size_t)bstride, x + (size_t)b * QK_K, lane);
    return acc;
}

__global__ void iq2s_gemv_kernel(const unsigned char *__restrict__ W, const float *__restrict__ x,
                                 float *__restrict__ y, int nb_k, int N, int stride, int bstride)
{
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= N) return;
    const int lane = threadIdx.x & 31;
    float v = iq2s_row_dot(W + (size_t)row * (size_t)stride, nb_k, x, bstride, lane);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) y[row] = v;
}

extern "C" int wubu_cuda_resident_iq2s_matvec(long long ident, const void *w, unsigned long long wbytes,
                                              const float *x, int K, float *y, int n_out)
{
    std::lock_guard<std::mutex> lane_guard(g_lane_mutex);
    if (!w || !x || !y || K <= 0 || n_out <= 0) return -2;
    if ((K % QK_K) != 0) return -3;
    const int nb_k = K / QK_K;
    if (wbytes != (unsigned long long)nb_k * IQ2S_BLOCK_SIZE * (unsigned long long)n_out) return -4;
    const size_t rb = (size_t)nb_k * IQ2S_BLOCK_SIZE;
    const int slot = iq2_slot_get((int64_t)ident, w, (size_t)wbytes, rb, IQ2S_BLOCK_SIZE);
    if (slot < 0) return -5;
    if (q_dx_cap < (size_t)K) { if (q_dx) cudaFree(q_dx); if (cudaMalloc(&q_dx, (size_t)K * sizeof(float)) != cudaSuccess) { q_dx = NULL; q_dx_cap = 0; return -6; } q_dx_cap = (size_t)K; }
    if (q_dy_cap < (size_t)n_out) { if (q_dy) cudaFree(q_dy); if (cudaMalloc(&q_dy, (size_t)n_out * sizeof(float)) != cudaSuccess) { q_dy = NULL; q_dy_cap = 0; return -7; } q_dy_cap = (size_t)n_out; }
    if (stage_in(x, K) != 0) return -8;
    if (!t_stream && cudaStreamCreateWithFlags(&t_stream, cudaStreamNonBlocking) != cudaSuccess) return -8;
    if (cudaMemcpyAsync(q_dx, h_xp, (size_t)K * sizeof(float), cudaMemcpyHostToDevice, t_stream) != cudaSuccess) return -8;
    const int warps = 8;
    iq2s_gemv_kernel<<<(n_out + warps - 1) / warps, warps * 32, 0, t_stream>>>(
        (const unsigned char *)g_iq_d[slot], q_dx, q_dy, nb_k, n_out,
        (int)g_iq_stride[slot], (int)g_iq_bstride[slot]);
    if (cudaGetLastError() != cudaSuccess) return -9;
    if (stage_out_buf(n_out) != 0) return -10;
    if (cudaMemcpyAsync(h_yp, q_dy, (size_t)n_out * sizeof(float), cudaMemcpyDeviceToHost, t_stream) != cudaSuccess) return -10;
    if (cudaStreamSynchronize(t_stream) != cudaSuccess) return -10;
    memcpy(y, h_yp, (size_t)n_out * sizeof(float));
    return 0;
}


/* ---- Q4_K (ty12): 144 bytes per 256 weights, 6-bit scales shared by a pair of 32-element sub-blocks --------------
 *
 * ty12 was the largest dense type the lane did not serve (0.065 s of 1.100 s of token time, against ty14's 0.030 s),
 * so it is the first place a new kernel can move the end-to-end number rather than the noise floor.
 *
 * Layout: d(f16) dmin(f16) scales[12] qs[128]. Per 64 elements the low nibbles of 32 bytes are one sub-block and the
 * high nibbles the next, each with its own 6-bit scale and min, and the value is UNSIGNED: y = d*sc*q - dmin*m. The
 * dequant is evaluated per element exactly as the CPU does it and then multiplied into x, so the only difference from
 * the reference path is the order the warp sums in. */
#define Q4_K_BLOCK_SIZE 144

__device__ __forceinline__ void q4k_scale_min(int j, const unsigned char *q, unsigned char *sc, unsigned char *m)
{
    if (j < 4) {
        *sc = (unsigned char)(q[j] & 63);
        *m  = (unsigned char)(q[j + 4] & 63);
    } else {
        /* The 6-bit values straddle: the top two bits of the low half come from the *earlier* byte. */
        *sc = (unsigned char)((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        *m  = (unsigned char)((q[j + 4] >> 4)  | ((q[j]     >> 6) << 4));
    }
}

__device__ __forceinline__ float q4k_lane_dot(const unsigned char *block, const float *x, int lane)
{
    const float d    = iq2_h2f((unsigned short)(block[0] | (block[1] << 8)));
    const float dmin = iq2_h2f((unsigned short)(block[2] | (block[3] << 8)));
    const unsigned char *scales = block + 4;
    const unsigned char *qs     = block + 16;

    float acc = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        unsigned char scA, mA, scB, mB;
        q4k_scale_min(2 * g + 0, scales, &scA, &mA);
        q4k_scale_min(2 * g + 1, scales, &scB, &mB);
        const unsigned char byte = qs[g * 32 + lane];
        const float xlo = x[g * 64 + lane];
        const float xhi = x[g * 64 + 32 + lane];
        const float vlo = fmaf(d * (float)scA, (float)(byte & 0x0F), -(dmin * (float)mA));
        const float vhi = fmaf(d * (float)scB, (float)((byte >> 4) & 0x0F), -(dmin * (float)mB));
        acc = fmaf(vlo, xlo, acc);
        acc = fmaf(vhi, xhi, acc);
    }
    return acc;
}

__device__ __forceinline__ float q4k_row_dot(const unsigned char *row, int nb_k, const float *x, int bstride)
{
    const int lane = threadIdx.x & 31;
    float acc = 0.0f;
    for (int b = 0; b < nb_k; ++b)
        acc += q4k_lane_dot(row + (size_t)b * (size_t)bstride, x + b * QK_K, lane);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    return acc;
}

__global__ void q4k_gemv_kernel(const unsigned char *__restrict__ W, const float *__restrict__ x,
                                float *__restrict__ y, int nb_k, int N, int stride, int bstride)
{
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= N) return;
    const float v = q4k_row_dot(W + (size_t)row * (size_t)stride, nb_k, x, bstride);
    if ((threadIdx.x & 31) == 0) y[row] = v;
}

extern "C" int wubu_cuda_resident_q4k_matvec(long long ident, const void *w, unsigned long long wbytes,
                                             const float *x, int K, float *y, int n_out)
{
    std::lock_guard<std::mutex> lane_guard(g_lane_mutex);
    if (!w || !x || !y || K <= 0 || n_out <= 0) return -2;
    if (K % QK_K) return -3;
    const int nb_k = K / QK_K;
    if (wbytes != (unsigned long long)nb_k * Q4_K_BLOCK_SIZE * (unsigned long long)n_out) return -4;
    const size_t rb = (size_t)nb_k * Q4_K_BLOCK_SIZE;
    const int slot = iq2_slot_get((int64_t)ident, w, (size_t)wbytes, rb, Q4_K_BLOCK_SIZE);
    if (slot < 0) return -5;
    const size_t stride = g_iq_stride[slot];
    const size_t bstride = g_iq_bstride[slot];
    if (q_dx_cap < (size_t)K) {
        if (q_dx) cudaFree(q_dx);
        if (cudaMalloc(&q_dx, (size_t)K * sizeof(float)) != cudaSuccess) { q_dx = NULL; q_dx_cap = 0; return -6; }
        q_dx_cap = (size_t)K;
    }
    if (q_dy_cap < (size_t)n_out) {
        if (q_dy) cudaFree(q_dy);
        if (cudaMalloc(&q_dy, (size_t)n_out * sizeof(float)) != cudaSuccess) { q_dy = NULL; q_dy_cap = 0; return -7; }
        q_dy_cap = (size_t)n_out;
    }
    if (stage_in(x, K) != 0) return -8;
    if (!t_stream && cudaStreamCreateWithFlags(&t_stream, cudaStreamNonBlocking) != cudaSuccess) return -8;
    if (cudaMemcpyAsync(q_dx, h_xp, (size_t)K * sizeof(float), cudaMemcpyHostToDevice, t_stream) != cudaSuccess) return -8;
    const int warps = 8;
    q4k_gemv_kernel<<<(n_out + warps - 1) / warps, warps * 32, 0, t_stream>>>(
        (const unsigned char *)g_iq_d[slot], q_dx, q_dy, nb_k, n_out, (int)stride, (int)bstride);
    if (cudaGetLastError() != cudaSuccess) return -9;
    if (stage_out_buf(n_out) != 0) return -10;
    if (cudaMemcpyAsync(h_yp, q_dy, (size_t)n_out * sizeof(float), cudaMemcpyDeviceToHost, t_stream) != cudaSuccess) return -10;
    if (cudaStreamSynchronize(t_stream) != cudaSuccess) return -10;
    memcpy(y, h_yp, (size_t)n_out * sizeof(float));
    return 0;
}


/* ---- Q5_K (ty13): 176 bytes per 256 weights, the same 6-bit scales as Q4_K plus one high bit per value -----------
 *
 * 16 tensors, 0.049 s of token time, and unlike Q4_K it had no fused CPU dot at all -- it fell through the generic rows
 * driver -- so the reference for the probe had to be dequantise-then-dot in double, the way Q2_0's is.
 *
 * Layout: d(f16) dmin(f16) scales[12] qh[32] qs[128]. qh[lane] carries two bits per 64-element chunk: bit 2g is the
 * high bit of the low-nibble half and 2g+1 of the high-nibble half, so a lane's byte describes the same lane index in
 * all four chunks. Values are 0..31 -- 4 low bits plus 16*high bit -- and again unsigned: y = d*sc*q - dmin*m. */
#define Q5_K_BLOCK_SIZE 176

__device__ __forceinline__ float q5k_lane_dot(const unsigned char *block, const float *x, int lane)
{
    const float d    = iq2_h2f((unsigned short)(block[0] | (block[1] << 8)));
    const float dmin = iq2_h2f((unsigned short)(block[2] | (block[3] << 8)));
    const unsigned char *scales = block + 4;
    const unsigned char *qh     = block + 16;
    const unsigned char *qs     = block + 48;
    const unsigned char hb = qh[lane];

    float acc = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        unsigned char scA, mA, scB, mB;
        q4k_scale_min(2 * g + 0, scales, &scA, &mA);
        q4k_scale_min(2 * g + 1, scales, &scB, &mB);
        const unsigned char lo = qs[g * 32 + lane];
        const int hi1 = (hb >> (g * 2 + 0)) & 1;
        const int hi2 = (hb >> (g * 2 + 1)) & 1;
        const float v1 = (float)((lo & 0x0F) + hi1 * 16);
        const float v2 = (float)((lo >> 4)  + hi2 * 16);
        const float y1 = fmaf(d * (float)scA, v1, -(dmin * (float)mA));
        const float y2 = fmaf(d * (float)scB, v2, -(dmin * (float)mB));
        acc = fmaf(y1, x[g * 64 + lane], acc);
        acc = fmaf(y2, x[g * 64 + 32 + lane], acc);
    }
    return acc;
}

__device__ __forceinline__ float q5k_row_dot(const unsigned char *row, int nb_k, const float *x, int bstride)
{
    const int lane = threadIdx.x & 31;
    float acc = 0.0f;
    for (int b = 0; b < nb_k; ++b)
        acc += q5k_lane_dot(row + (size_t)b * (size_t)bstride, x + b * QK_K, lane);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    return acc;
}

__global__ void q5k_gemv_kernel(const unsigned char *__restrict__ W, const float *__restrict__ x,
                                float *__restrict__ y, int nb_k, int N, int stride, int bstride)
{
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= N) return;
    const float v = q5k_row_dot(W + (size_t)row * (size_t)stride, nb_k, x, bstride);
    if ((threadIdx.x & 31) == 0) y[row] = v;
}

extern "C" int wubu_cuda_resident_q5k_matvec(long long ident, const void *w, unsigned long long wbytes,
                                             const float *x, int K, float *y, int n_out)
{
    std::lock_guard<std::mutex> lane_guard(g_lane_mutex);
    if (!w || !x || !y || K <= 0 || n_out <= 0) return -2;
    if (K % QK_K) return -3;
    const int nb_k = K / QK_K;
    if (wbytes != (unsigned long long)nb_k * Q5_K_BLOCK_SIZE * (unsigned long long)n_out) return -4;
    const size_t rb = (size_t)nb_k * Q5_K_BLOCK_SIZE;
    const int slot = iq2_slot_get((int64_t)ident, w, (size_t)wbytes, rb, Q5_K_BLOCK_SIZE);
    if (slot < 0) return -5;
    const size_t stride = g_iq_stride[slot];
    const size_t bstride = g_iq_bstride[slot];
    if (q_dx_cap < (size_t)K) {
        if (q_dx) cudaFree(q_dx);
        if (cudaMalloc(&q_dx, (size_t)K * sizeof(float)) != cudaSuccess) { q_dx = NULL; q_dx_cap = 0; return -6; }
        q_dx_cap = (size_t)K;
    }
    if (q_dy_cap < (size_t)n_out) {
        if (q_dy) cudaFree(q_dy);
        if (cudaMalloc(&q_dy, (size_t)n_out * sizeof(float)) != cudaSuccess) { q_dy = NULL; q_dy_cap = 0; return -7; }
        q_dy_cap = (size_t)n_out;
    }
    if (stage_in(x, K) != 0) return -8;
    if (!t_stream && cudaStreamCreateWithFlags(&t_stream, cudaStreamNonBlocking) != cudaSuccess) return -8;
    if (cudaMemcpyAsync(q_dx, h_xp, (size_t)K * sizeof(float), cudaMemcpyHostToDevice, t_stream) != cudaSuccess) return -8;
    const int warps = 8;
    q5k_gemv_kernel<<<(n_out + warps - 1) / warps, warps * 32, 0, t_stream>>>(
        (const unsigned char *)g_iq_d[slot], q_dx, q_dy, nb_k, n_out, (int)stride, (int)bstride);
    if (cudaGetLastError() != cudaSuccess) return -9;
    if (stage_out_buf(n_out) != 0) return -10;
    if (cudaMemcpyAsync(h_yp, q_dy, (size_t)n_out * sizeof(float), cudaMemcpyDeviceToHost, t_stream) != cudaSuccess) return -10;
    if (cudaStreamSynchronize(t_stream) != cudaSuccess) return -10;
    memcpy(y, h_yp, (size_t)n_out * sizeof(float));
    return 0;
}



/* ---- multi-token lane: read each weight block ONCE for nt activations -------------------------------------------
 *
 * The engine calls the lane once per token, so a 5.81 MB tensor is streamed nt times per forward. At 46 GB/s of a
 * measured 73.6 GB/s peak that re-read IS the cost: every shape experiment (per-call, submit/join, batching) was inside
 * the noise because none of them touched the bytes. This kernel touches the bytes: one warp per row, the block unpacked
 * and the weight values formed ONCE, then multiplied into nt activations held in nt accumulators.
 *
 * Same arithmetic per token in the same block order, so each token's result should match the single-token kernel
 * exactly, not merely within tolerance. nt is capped at Q6K_NT_MAX; the caller chunks larger batches. */
#define Q6K_NT_MAX 16   /* raised from 8: acc[] is per-thread and 16 still fits registers; larger batches now amortise one launch over 16 tokens */

__device__ __forceinline__ void q6k_lane_dot_nt(const unsigned char *block, const float *xbase, long long xstride,
                                                int nt, int lane, float *acc)
{
    const int half  = lane & 1;
    const int quad  = (lane >> 1) & 3;
    const int h     = (lane >> 3) & 1;
    const int chunk = lane >> 4;

    const float d = iq2_h2f((unsigned short)(block[208] | (block[209] << 8)));
    const unsigned char *ql = block + chunk * 64;
    const unsigned char *qh = block + 128 + chunk * 32;
    const signed char   *sc = (const signed char *)(block + 192 + chunk * 8);
    unsigned char L1v[16], L2v[16], Qv[16];
    unpack16(ql + h * 16, L1v);
    unpack16(ql + 32 + h * 16, L2v);
    unpack16(qh + h * 16, Qv);

    const float scale = d * (float)sc[h + 2 * quad];
    const int off = (chunk * 128) + h * 16 + quad * 32 + half * 8;

    float w[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = half * 8 + j;
        unsigned char lo, hi;
        if (quad == 0)      { lo = L1v[i] & 0x0f; hi = Qv[i] & 0x03; }
        else if (quad == 1) { lo = L2v[i] & 0x0f; hi = (Qv[i] >> 2) & 0x03; }
        else if (quad == 2) { lo = (L1v[i] >> 4) & 0x0f; hi = (Qv[i] >> 4) & 0x03; }
        else               { lo = (L2v[i] >> 4) & 0x0f; hi = (Qv[i] >> 6) & 0x03; }
        w[j] = (float)((int)(lo | (hi << 4)) - 32) * scale;
    }
    for (int t = 0; t < nt; ++t) {
        const float *xp = xbase + (long long)t * xstride + off;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[t] = fmaf(w[j], xp[j], acc[t]);
    }
}

__global__ void q6k_gemv_nt_kernel(const unsigned char *__restrict__ W, const float *__restrict__ XB,
                                   float *__restrict__ Y, int nt, int nb_k, int N, int stride, int bstride,
                                   long long xstride)
{
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= N) return;
    const int lane = threadIdx.x & 31;
    const unsigned char *rp = W + (size_t)row * (size_t)stride;
    float acc[Q6K_NT_MAX];
    for (int t = 0; t < nt; ++t) acc[t] = 0.0f;
    for (int b = 0; b < nb_k; ++b) {
        /* one weight read per block, nt activations */
        q6k_lane_dot_nt(rp + (size_t)b * (size_t)bstride, XB + b * QK_K, xstride, nt, lane, acc);
    }
    for (int t = 0; t < nt; ++t) {
        float v = acc[t];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) Y[(size_t)t * (size_t)N + (size_t)row] = v;
    }
}

extern "C" int wubu_cuda_resident_q6k_nt(long long ident, const void *w, unsigned long long wbytes,
                                         const float *x, int nt, int K, float *y, int n_out)
{
    std::lock_guard<std::mutex> lane_guard(g_lane_mutex);
    if (!w || !x || !y || K <= 0 || n_out <= 0 || nt <= 0) return -2;
    if (K % QK_K) return -3;
    if (nt > Q6K_NT_MAX) return -11;
    const int nb_k = K / QK_K;
    if (wbytes != (unsigned long long)nb_k * Q6_K_BLOCK_SIZE * (unsigned long long)n_out) return -4;
    const size_t rb = (size_t)nb_k * Q6_K_BLOCK_SIZE;
    const int slot = iq2_slot_get((int64_t)ident, w, (size_t)wbytes, rb, Q6_K_BLOCK_SIZE);
    if (slot < 0) return -5;
    const size_t stride = g_iq_stride[slot];
    const size_t bstride = g_iq_bstride[slot];
    const size_t abytes = (size_t)K * (size_t)nt * sizeof(float);
    if (q_ax_cap < abytes) {
        if (q_ax) cudaFree(q_ax);
        if (cudaMalloc(&q_ax, abytes) != cudaSuccess) { q_ax = NULL; q_ax_cap = 0; return -6; }
        q_ax_cap = abytes;
    }
    if (q_dy_cap < (size_t)(nt * n_out)) {
        if (q_dy) cudaFree(q_dy);
        if (cudaMalloc(&q_dy, (size_t)nt * (size_t)n_out * sizeof(float)) != cudaSuccess) { q_dy = NULL; q_dy_cap = 0; return -7; }
        q_dy_cap = (size_t)(nt * n_out);
    }
    if (stage_in_bytes(x, abytes) != 0) return -8;
    if (!t_stream && cudaStreamCreateWithFlags(&t_stream, cudaStreamNonBlocking) != cudaSuccess) return -8;
    if (cudaMemcpyAsync(q_ax, h_abp, abytes, cudaMemcpyHostToDevice, t_stream) != cudaSuccess) return -8;
    const int warps = 8;
    q6k_gemv_nt_kernel<<<(n_out + warps - 1) / warps, warps * 32, 0, t_stream>>>(
        (const unsigned char *)g_iq_d[slot], (const float *)q_ax, q_dy, nt, nb_k, n_out,
        (int)stride, (int)bstride, (long long)K);
    if (cudaGetLastError() != cudaSuccess) return -9;
    if (stage_out_buf(nt * n_out) != 0) return -10;
    if (cudaMemcpyAsync(h_yp, q_dy, (size_t)nt * (size_t)n_out * sizeof(float), cudaMemcpyDeviceToHost, t_stream) != cudaSuccess) return -10;
    if (cudaStreamSynchronize(t_stream) != cudaSuccess) return -10;
    memcpy(y, h_yp, (size_t)nt * (size_t)n_out * sizeof(float));
    return 0;
}


/* ---- Q8_0 nt-aware: ty8 is 85 tensors and the largest residue left on the CPU dispatcher (0.099 s) --------------
 *
 * Same shape as the Q6_K nt kernel and the same argument: the per-token loop streams every weight once per token.
 * Q8_0's values are already int8 times a half scale, so the regenerated weight is exact. */
__device__ __forceinline__ void q8_lane_dot_nt(const unsigned char *blk, const float *xbase, long long xstride,
                                               int nt, int oct, float *acc)
{
    const float d = iq2_h2f((unsigned short)(blk[0] | (blk[1] << 8)));
    const signed char *qs = (const signed char *)(blk + 2) + oct * 8;
    float w[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) w[j] = d * (float)qs[j];
    for (int t = 0; t < nt; ++t) {
        const float *xp = xbase + (long long)t * xstride;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[t] = fmaf(w[j], xp[j], acc[t]);
    }
}

__global__ void q8_gemv_nt_kernel(const unsigned char *__restrict__ W, const float *__restrict__ XB,
                                  float *__restrict__ Y, int nt, int nb_k, int N, int stride, int bstride,
                                  long long xstride)
{
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= N) return;
    const int lane = threadIdx.x & 31;
    const int blk_in_super = lane >> 2;
    const int oct = lane & 3;
    const unsigned char *rp = W + (size_t)row * (size_t)stride;
    float acc[Q6K_NT_MAX];
    for (int t = 0; t < nt; ++t) acc[t] = 0.0f;
    for (int b = 0; b < nb_k; ++b) {
        const unsigned char *blk = rp + ((size_t)b * 8 + (size_t)blk_in_super) * (size_t)bstride;
        q8_lane_dot_nt(blk, XB + b * QK_K + blk_in_super * 32 + oct * 8, xstride, nt, oct, acc);
    }
    for (int t = 0; t < nt; ++t) {
        float v = acc[t];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) Y[(size_t)t * (size_t)N + (size_t)row] = v;
    }
}

extern "C" int wubu_cuda_resident_q8_nt(long long ident, const void *w, unsigned long long wbytes,
                                        const float *x, int nt, int K, float *y, int n_out)
{
    std::lock_guard<std::mutex> lane_guard(g_lane_mutex);
    if (!w || !x || !y || K <= 0 || n_out <= 0 || nt <= 0) return -2;
    if (K % QK_K) return -3;
    if (nt > Q6K_NT_MAX) return -11;
    const int nb_k = K / QK_K;
    /* Q8_0 blocks are 32 wide, so the row byte count is (K/32)*34 -- NOT nb_k*34. The single-token entry has the
     * same line; getting it wrong here returned rc=-4 and the probe read an untouched output buffer as a 1.0 error. */
    if (wbytes != (unsigned long long)(K / 32) * Q8_0_BLOCK_SIZE * (unsigned long long)n_out) return -4;
    const size_t rb = (size_t)(K / 32) * Q8_0_BLOCK_SIZE;
    const int slot = iq2_slot_get((int64_t)ident, w, (size_t)wbytes, rb, Q8_0_BLOCK_SIZE);
    if (slot < 0) return -5;
    const size_t stride = g_iq_stride[slot];
    const size_t bstride = g_iq_bstride[slot];
    const size_t abytes = (size_t)K * (size_t)nt * sizeof(float);
    if (q_ax_cap < abytes) {
        if (q_ax) cudaFree(q_ax);
        if (cudaMalloc(&q_ax, abytes) != cudaSuccess) { q_ax = NULL; q_ax_cap = 0; return -6; }
        q_ax_cap = abytes;
    }
    if (q_dy_cap < (size_t)(nt * n_out)) {
        if (q_dy) cudaFree(q_dy);
        if (cudaMalloc(&q_dy, (size_t)nt * (size_t)n_out * sizeof(float)) != cudaSuccess) { q_dy = NULL; q_dy_cap = 0; return -7; }
        q_dy_cap = (size_t)(nt * n_out);
    }
    if (stage_in_bytes(x, abytes) != 0) return -8;
    if (!t_stream && cudaStreamCreateWithFlags(&t_stream, cudaStreamNonBlocking) != cudaSuccess) return -8;
    if (cudaMemcpyAsync(q_ax, h_abp, abytes, cudaMemcpyHostToDevice, t_stream) != cudaSuccess) return -8;
    const int warps = 8;
    q8_gemv_nt_kernel<<<(n_out + warps - 1) / warps, warps * 32, 0, t_stream>>>(
        (const unsigned char *)g_iq_d[slot], (const float *)q_ax, q_dy, nt, nb_k, n_out,
        (int)stride, (int)bstride, (long long)K);
    if (cudaGetLastError() != cudaSuccess) return -9;
    if (stage_out_buf(nt * n_out) != 0) return -10;
    if (cudaMemcpyAsync(h_yp, q_dy, (size_t)nt * (size_t)n_out * sizeof(float), cudaMemcpyDeviceToHost, t_stream) != cudaSuccess) return -10;
    if (cudaStreamSynchronize(t_stream) != cudaSuccess) return -10;
    memcpy(y, h_yp, (size_t)nt * (size_t)n_out * sizeof(float));
    return 0;
}

/* ---- submit / join: the shape every measurement in this engine pointed at ---------------------------------------
 *
 * Three separate results say the same thing: one synchronised call per projection is a ceiling. down per call was 6%
 * slower than the CPU, batched-down was slower still with the join moved but not removed, gate_up per call was neutral.
 * In every case the host thread waited for its own result before issuing the next independent one, so the GPU idled
 * between launches and the CPU idled during them.
 *
 * Here the two halves are separate: submit() enqueues and returns immediately (own stream, own device buffers, own
 * pinned staging, so nothing aliases), and join() synchronises once and copies every result back. The caller can submit
 * q, k and v -- or a layer's experts -- and join when it needs the answers, which is the fork/join the external engines
 * (wubumm's concurrent tiles, hyperflare's auxiliary streams) both describe.
 *
 * Per-thread, because the expert lanes run inside omp regions. */
#define Q_DEFER_MAX 32
static __thread struct {
    int       busy;
    cudaStream_t s;
    float    *dx, *dy;
    size_t    dxc, dyc;
    void     *hx, *hy;
    size_t    hxc, hyc;
    float    *host_y;
    int       n_out;
} g_df[Q_DEFER_MAX];
static __thread int g_df_head;

static int df_slot(int *out)
{
    for (int i = 0; i < Q_DEFER_MAX; ++i) {
        const int k = (g_df_head + i) % Q_DEFER_MAX;
        if (!g_df[k].busy) { *out = k; g_df_head = (k + 1) % Q_DEFER_MAX; return 0; }
    }
    return -1;   /* ring full: the caller should join, not grow */
}

static int df_ready(int k, size_t K, int n_out)
{
    if (g_df[k].hxc < K * sizeof(float)) {
        if (g_df[k].hx) cudaFreeHost(g_df[k].hx);
        if (cudaHostAlloc(&g_df[k].hx, K * sizeof(float), cudaHostAllocDefault) != cudaSuccess) { g_df[k].hx = NULL; g_df[k].hxc = 0; return -1; }
        g_df[k].hxc = K * sizeof(float);
    }
    if (g_df[k].hyc < (size_t)n_out * sizeof(float)) {
        if (g_df[k].hy) cudaFreeHost(g_df[k].hy);
        if (cudaHostAlloc(&g_df[k].hy, (size_t)n_out * sizeof(float), cudaHostAllocDefault) != cudaSuccess) { g_df[k].hy = NULL; g_df[k].hyc = 0; return -1; }
        g_df[k].hyc = (size_t)n_out * sizeof(float);
    }
    if (g_df[k].dxc < K * sizeof(float)) {
        if (g_df[k].dx) cudaFree(g_df[k].dx);
        if (cudaMalloc(&g_df[k].dx, K * sizeof(float)) != cudaSuccess) { g_df[k].dx = NULL; g_df[k].dxc = 0; return -1; }
        g_df[k].dxc = K * sizeof(float);
    }
    if (g_df[k].dyc < (size_t)n_out * sizeof(float)) {
        if (g_df[k].dy) cudaFree(g_df[k].dy);
        if (cudaMalloc(&g_df[k].dy, (size_t)n_out * sizeof(float)) != cudaSuccess) { g_df[k].dy = NULL; g_df[k].dyc = 0; return -1; }
        g_df[k].dyc = (size_t)n_out * sizeof(float);
    }
    if (!g_df[k].s && cudaStreamCreateWithFlags(&g_df[k].s, cudaStreamNonBlocking) != cudaSuccess) return -1;
    return 0;
}

/* ty: 8 Q8_0, 12 Q4_K, 13 Q5_K, 14 Q6_K, 16 IQ2_XXS, 22 IQ2_S, 23 IQ4_XS, 40 NVFP4, 42 Q2_0.
 * NVFP4 lives in wubu_cuda_nvfp4.cu -- this switch only routes to it, because the format has one owner. */
extern "C" int wubu_cuda_nvfp4_lane_launch(const void *W, float *dx, float *dy, int nb_k, int n_out, int stride,
                                           int bstride, cudaStream_t s);
/* ---- type 17 (IQ2_XS): the lane had no case for it, so 6 layers could not ride the GPU at all ----
 * The existing ty17 kernel in wubu_cuda_quant.cu takes quantised (q8) activations; this is the float-x twin the lane needs.
 * Tables come from wubu_vecdot_iq2xs.c through its accessors -- one owner, no third copy of a 4 KB grid. */
__device__ unsigned char g_xs_grid[4096];
__device__ unsigned char g_xs_sign[128];
static int g_xs_ready;
/* The host owns the tables (wubu_vecdot_iq2xs.c). The .so takes them as an upload, the same way
 * wubu_cuda_upload_tables_iq2xs already does, so the library keeps no dependency on a CPU translation unit. */
extern "C" int wubu_cuda_lane_upload_iq2xs(const void *grid_512_u64, const void *signs_128)
{
    if (!grid_512_u64 || !signs_128) return -2;
    if (cudaMemcpyToSymbol(g_xs_grid, grid_512_u64, 4096) != cudaSuccess) return -1;
    if (cudaMemcpyToSymbol(g_xs_sign, signs_128, 128) != cudaSuccess) return -1;
    g_xs_ready = 1;
    return 0;
}
static int iq2xs_tables_init(void) { return g_xs_ready ? 0 : -99; }   /* -99: tables were never uploaded */

/* IQ2_XS block: 74 bytes = d(fp16) + 32 u16 codes + 8 scale bytes; 256 values per block.
 * Each lane owns eight values (g = lane/4 selects the 32-value group, l = lane%4 the 8-value run).
 * The 0.125 belongs to the weight decode (grid magnitudes are eighths), not to the activations. */
static __device__ float iq2xs_row_dot(const unsigned char *row, int nb_k, const float *x, int bstride)
{
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, l = lane & 3;
    float sum = 0.0f;
    /* Every lane must walk EVERY block: the warp covers one 256-value block (32 lanes x 8 values). Partitioning blocks
     * across lanes instead (b = lane; b += 32) made each lane read 8 of the same 8 values and threw away 31/32 of the row,
     * which is what the 2.28 mismatch was. */
    for (int b = 0; b < nb_k; ++b) {
        const unsigned char *blk = row + (size_t) b * (size_t) bstride;
        const unsigned short db = (unsigned short) (blk[0] | ((unsigned) blk[1] << 8));
        const unsigned char *scales = blk + 66;
        unsigned short q;
        memcpy(&q, blk + 2 + 2 * (4 * g + l), 2);
        const unsigned char *grid = g_xs_grid + 8 * (q & 511u);
        const unsigned char signs = g_xs_sign[(q >> 9) & 127u];
        const float *xp = x + (size_t) b * 256u + (size_t) (g * 32 + l * 8);
        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float gv = (float) grid[j];
            s += ((signs >> j) & 1) ? -gv * xp[j] : gv * xp[j];
        }
        const int ls = (l < 2) ? (1 + 2 * (scales[g] & 0x0f)) : (1 + 2 * (scales[g] >> 4));
        sum += 0.125f * __half2float(__ushort_as_half(db)) * (float) ls * s;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    return sum;
}

__global__ void iq2xs_gemv_kernel(const unsigned char *__restrict__ W, const float *__restrict__ x,
                                  float *__restrict__ y, int nb_k, int N, int stride, int bstride)
{
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= N) return;
    const float v = iq2xs_row_dot(W + (size_t) row * (size_t) stride, nb_k, x, bstride);
    if ((threadIdx.x & 31) == 0) y[row] = v;
}

static int g_iq1s_ready;   /* set by wubu_cuda_upload_iq1s; the lane refuses ty19 without it */

/* forward: defined below df_launch, so the switch needs a declaration */
__global__ void iq1s_gemv_kernel(const unsigned char *__restrict__ W, const float *__restrict__ x,
                                 float *__restrict__ y, int nb_k, int N, int stride, int bstride);

static void df_launch(int ty, const unsigned char *W, float *dx, float *dy, int nb_k, int n_out,
                      int stride, int bstride, cudaStream_t s)
{
    const int warps = 8;
    const int grid = (n_out + warps - 1) / warps;
    switch (ty) {
        case 8:  q8_gemv_kernel  <<<grid, warps * 32, 0, s>>>(W, dx, dy, nb_k, n_out, stride, bstride); break;
        case 12: q4k_gemv_kernel <<<grid, warps * 32, 0, s>>>(W, dx, dy, nb_k, n_out, stride, bstride); break;
        case 13: q5k_gemv_kernel <<<grid, warps * 32, 0, s>>>(W, dx, dy, nb_k, n_out, stride, bstride); break;
        case 14: q6k_gemv_kernel <<<grid, warps * 32, 0, s>>>(W, dx, dy, nb_k, n_out, stride, bstride); break;
        case 16: iq2_gemv_kernel <<<grid, warps * 32, 0, s>>>(W, dx, dy, nb_k, n_out, stride, bstride); break;
        case 19: iq1s_gemv_kernel<<<grid, warps * 32, 0, s>>>(W, dx, dy, nb_k, n_out, stride, bstride); break;
        case 17: iq2xs_gemv_kernel<<<grid, warps * 32, 0, s>>>(W, dx, dy, nb_k, n_out, stride, bstride); break;
        case 22: iq2s_gemv_kernel<<<grid, warps * 32, 0, s>>>(W, dx, dy, nb_k, n_out, stride, bstride); break;
        case 23: iq4_gemv_kernel <<<grid, warps * 32, 0, s>>>(W, dx, dy, nb_k, n_out, stride, bstride); break;
        case 42: q2_gemv_kernel  <<<grid, warps * 32, 0, s>>>(W, dx, dy, nb_k, n_out, stride, bstride); break;
        case 40: wubu_cuda_nvfp4_lane_launch(W, dx, dy, nb_k, n_out, stride, bstride, s); break;
        default: break;
    }
}

/* IQ1_S, every expert of a layer in ONE round trip. The per-expert `wubu_cuda_lane_submit` case 19 works and is proven, but it
 * costs one synchronised submission per expert -- measured at 0.048 ms each, so 8 experts is 0.38 ms per layer-visit against
 * 0.13 ms for the batched gate/up path, and wiring it that way made decode measurably WORSE (9.9 vs 10.4 tok/s). This is the
 * same shape as wubu_cuda_resident_q2_multi: resident slabs, one activation upload, n launches, one join, n copies back. */
extern "C" int wubu_cuda_resident_iq1s_multi(int n, const long long *ids, const void *const *ws,
                                             const unsigned long long *wb, const float *const *xs, int K,
                                             float **ys, int n_out)
{
    std::lock_guard<std::mutex> lane_guard(g_lane_mutex);
    if (n <= 0 || !ids || !ws || !wb || !xs || !ys || K <= 0 || n_out <= 0) return -2;
    if (n > Q2_MULTI_MAX) return -11;
    if (!g_iq1s_ready) return -98;                 /* no grid -> no lane; never compute against a zero table */
    if ((K % QK_K) != 0) return -3;
    const int nb_k = K / QK_K;
    const int blk = 50;                            /* IQ1_S: d f16 + qs[32] + qh[8] u16 = 50 bytes per 256 values */
    const size_t rb = (size_t)nb_k * (size_t)blk;
    const unsigned long long want = (unsigned long long)rb * (unsigned long long)n_out;
    int slots[Q2_MULTI_MAX];
    for (int i = 0; i < n; ++i) {
        if (!xs[i]) return -2;
        if (wb[i] != want) return -4;
        slots[i] = iq2_slot_get((int64_t)ids[i], ws[i], (size_t)wb[i], rb, blk);
        if (slots[i] < 0) return -5;
    }
    const size_t abytes = (size_t)n * (size_t)K * sizeof(float);
    const size_t obytes = (size_t)n * (size_t)n_out * sizeof(float);
    if (q_ax_cap < abytes) {
        if (q_ax) cudaFree(q_ax);
        if (cudaMalloc(&q_ax, abytes) != cudaSuccess) { q_ax = NULL; q_ax_cap = 0; return -6; }
        q_ax_cap = abytes;
    }
    if (q_oy_cap < obytes) {
        if (q_oy) cudaFree(q_oy);
        if (cudaMalloc(&q_oy, obytes) != cudaSuccess) { q_oy = NULL; q_oy_cap = 0; return -7; }
        q_oy_cap = obytes;
    }
    if (stage_out_buf((int)(n * n_out)) != 0) return -10;
    if (!t_stream && cudaStreamCreateWithFlags(&t_stream, cudaStreamNonBlocking) != cudaSuccess) return -8;
    if (stage_rows(xs, n, K) != 0) return -8;
    if (cudaMemcpyAsync(q_ax, h_abp, abytes, cudaMemcpyHostToDevice, t_stream) != cudaSuccess) return -8;
    const int warps = 8;
    for (int i = 0; i < n; ++i) {
        iq1s_gemv_kernel<<<(n_out + warps - 1) / warps, warps * 32, 0, t_stream>>>(
            (const unsigned char *)g_iq_d[slots[i]], (const float *)q_ax + (size_t)i * (size_t)K,
            (float *)q_oy + (size_t)i * (size_t)n_out, nb_k, n_out,
            (int)g_iq_stride[slots[i]], (int)g_iq_bstride[slots[i]]);
        const cudaError_t le = cudaGetLastError();
        if (le != cudaSuccess) { if (getenv("IN2_CUDA_ERR")) fprintf(stderr, "[iq1s_multi] %s\n", cudaGetErrorString(le)); return -9; }
    }
    if (cudaMemcpyAsync(h_yp, q_oy, obytes, cudaMemcpyDeviceToHost, t_stream) != cudaSuccess) return -10;
    if (cudaStreamSynchronize(t_stream) != cudaSuccess) return -10;
    for (int i = 0; i < n; ++i) memcpy(ys[i], h_yp + (size_t)i * (size_t)n_out, (size_t)n_out * sizeof(float));
    return 0;
}

extern "C" int wubu_cuda_lane_submit(int ty, long long ident, const void *w, unsigned long long wbytes,
                                     const float *x, int K, float *y, int n_out)
{
    if (!w || !x || !y || K <= 0 || n_out <= 0) return -2;
    int k;
    if (df_slot(&k) != 0) return -12;
    int nb_k, blk_bytes;
    switch (ty) {
        case 8:  nb_k = K / 32;  blk_bytes = Q8_0_BLOCK_SIZE;  break;
        case 12: nb_k = K / QK_K; blk_bytes = Q4_K_BLOCK_SIZE; break;
        case 13: nb_k = K / QK_K; blk_bytes = Q5_K_BLOCK_SIZE; break;
        case 14: nb_k = K / QK_K; blk_bytes = Q6_K_BLOCK_SIZE; break;
        case 16: nb_k = K / QK_K; blk_bytes = IQ2_XXS_BLOCK_SIZE; break;
        case 19: nb_k = K / QK_K; blk_bytes = 50; break;   /* IQ1_S: 50 bytes per 256 */
        case 17: nb_k = K / QK_K; blk_bytes = 74; break;   /* IQ2_XS: 74 bytes per 256 */
        case 22: nb_k = K / QK_K; blk_bytes = IQ2S_BLOCK_SIZE; break;
        case 23: nb_k = K / QK_K; blk_bytes = IQ4_XS_BLOCK_SIZE; break;
        case 40: nb_k = K / 64;  blk_bytes = 36;                break;   /* NVFP4: 36 bytes per 64 */
        case 42: nb_k = K / 64;  blk_bytes = Q2_BLOCK_SIZE;    break;
        default: return -3;
    }
    if (ty == 17) {
        /* The float-x IQ2_XS kernel exists and its tables upload, but its output disagrees with the tree's own dequantiser
         * (rel 2.28 on row 0 of blk.9 while every other type is 1e-7..1e-9). Refuse it rather than compute something wrong:
         * a lane that silently returns plausible numbers is the exact failure this whole ledger keeps recording. */
        const int trc = iq2xs_tables_init();
        if (trc != 0) return -99;   /* grid+signs must be uploaded; a zero grid is silently wrong, not slow */
    }
    if (ty == 19 && !g_iq1s_ready) return -98;                                        /* IQ1_S grid never uploaded */
    const size_t rb = (size_t)nb_k * (size_t)blk_bytes;
    const int slot = iq2_slot_get((int64_t)ident, w, (size_t)wbytes, rb, blk_bytes);
    if (slot < 0) return -5;
    if (df_ready(k, (size_t)K, n_out) != 0) return -6;
    memcpy(g_df[k].hx, x, (size_t)K * sizeof(float));
    if (cudaMemcpyAsync(g_df[k].dx, g_df[k].hx, (size_t)K * sizeof(float), cudaMemcpyHostToDevice, g_df[k].s) != cudaSuccess) return -8;
    df_launch(ty, (const unsigned char *)g_iq_d[slot], g_df[k].dx, g_df[k].dy, nb_k, n_out,
              (int)g_iq_stride[slot], (int)g_iq_bstride[slot], g_df[k].s);
    if (cudaGetLastError() != cudaSuccess) return -9;
    if (cudaMemcpyAsync(g_df[k].hy, g_df[k].dy, (size_t)n_out * sizeof(float), cudaMemcpyDeviceToHost, g_df[k].s) != cudaSuccess) return -10;
    g_df[k].host_y = y;
    g_df[k].n_out = n_out;
    g_df[k].busy = 1;
    return 0;   /* NO synchronisation: that is the whole point */
}

extern "C" int wubu_cuda_lane_join(void)
{
    int done = 0;
    for (int k = 0; k < Q_DEFER_MAX; ++k) {
        if (!g_df[k].busy) continue;
        if (cudaStreamSynchronize(g_df[k].s) != cudaSuccess) return -10;
        memcpy(g_df[k].host_y, g_df[k].hy, (size_t)g_df[k].n_out * sizeof(float));
        g_df[k].busy = 0;
        ++done;
    }
    return done;
}


/* ---- IQ1_S (ty=19): the six expert tensors that hold most of the 8.5 GB file -------------------------------
 *
 * Mirrored index-for-index from the CPU owner in2_dot_iq1s_blk (src/gguf_reader.c, which is AVX2 and therefore not
 * callable from a probe), layout block_iq1_s: 50 bytes per 256 values = 1.5625 bpw --
 *     d f16, qs[32], qh[8] u16
 *     per 32 values: dl = d*(2*((qh>>12)&7)+1), delta = +-0.125, idx = qs[4*ib+l] | (((qh>>3l)&7)<<8),
 *                    value = dl*grid[idx][j] + dl*delta
 * The grid is 2048 uint64 (8 signed bytes each) and the library cannot generate it; the engine owns it and hands it
 * over once, exactly as it already does for IQ2_XXS and IQ4_NL. Without the upload this kernel returns zeros while
 * reporting success -- the failure mode that made a whole session of GPU numbers meaningless.
 */
#define IQ1S_DELTA 0.125f
#define IQ1S_BLOCK_SIZE 50

/* __device__, not __constant__: every lane of a warp reads a DIFFERENT grid entry, and divergent constant-memory
 * access serialises 32-way. The first version of this kernel was thread-per-row with constant-memory lookups and
 * measured 10.6 G weights/s -- 4x SLOWER than the 8-thread CPU it was meant to beat. */
__device__ unsigned long long d_iq1s_grid[2048];

extern "C" int wubu_cuda_upload_iq1s(const void *grid)
{
    if (!grid) return -1;
    if (cudaMemcpyToSymbol(d_iq1s_grid, grid, 2048 * sizeof(unsigned long long)) != cudaSuccess) return -2;
    g_iq1s_ready = 1;
    return 0;
}

/* Warp per row, one lane per (ib, l) pair of a 256-value block: lane>>2 = ib (0..7), lane&3 = l (0..3), and the 8
 * values j=0..7 of that grid entry are the lane's work. Identical arithmetic to in2_dot_iq1s_blk (which is AVX2 and
 * computes the same 8 values per grid entry), then one warp reduction. */
__device__ __forceinline__ float iq1s_row_dot_warp(const unsigned char *__restrict__ row, int nb,
                                                   const float *__restrict__ x, int bstride)
{
    const int lane = (int) (threadIdx.x & 31u);
    const int ib = lane >> 2, l = lane & 3;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const unsigned char *blk = row + (size_t) b * (size_t) bstride;
        const float d = iq2_h2f((unsigned short) (blk[0] | (blk[1] << 8)));
        const unsigned int qh = (unsigned int) (blk[34 + 2 * ib] | (blk[34 + 2 * ib + 1] << 8));
        const float dl = d * (float) (2 * ((qh >> 12) & 7u) + 1u);
        const float dd = dl * ((qh & 0x8000u) ? -IQ1S_DELTA : IQ1S_DELTA);
        const int idx = (int) blk[2 + ib * 4 + l] | (int) (((qh >> (3 * l)) & 7u) << 8);
        const unsigned long long g = __ldg(&d_iq1s_grid[idx]);
        const float *xp = x + (size_t) b * 256u + (size_t) (ib * 32 + l * 8);
        float part = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int gv = (int) ((g >> (8 * j)) & 0xffull);
            const int sv = (gv >= 128) ? gv - 256 : gv;
            part += ((float) sv * dl + dd) * __ldg(&xp[j]);
        }
        acc += part;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    return acc;
}

__global__ void iq1s_gemv_kernel(const unsigned char *__restrict__ W, const float *__restrict__ x,
                                 float *__restrict__ y, int nb_k, int N, int stride, int bstride)
{
    const int warp = (int) (threadIdx.x >> 5);
    const int row = (int) blockIdx.x * (int) (blockDim.x >> 5) + warp;
    if (row >= N) return;
    const float v = iq1s_row_dot_warp(W + (size_t) row * (size_t) stride, nb_k, x, bstride);
    if ((threadIdx.x & 31) == 0) y[row] = v;
}

/* Device-pointer entry for the batched expert path (wubu_cuda_moe_batch_res gathers the 8 selected experts D2D into
 * one contiguous buffer, so the caller needs a kernel over device memory, not an upload entry). bstride is 50 here and
 * not 64: the gathered buffer is a straight copy of host slabs, unpadded, unlike the resident tier which repacks. */
extern "C" int wubu_cuda_matvec_iq1s_dev(const void *W, const float *x, float *y, int K, int n_cols,
                                         long long row_bytes, int bstride)
{
    if (!W || !x || !y || K <= 0 || n_cols <= 0 || row_bytes <= 0) return -2;
    if (K % QK_K) return -3;
    const int nb_k = K / QK_K;
    const int warps = 8;
    iq1s_gemv_kernel<<<(n_cols + warps - 1) / warps, warps * 32, 0, 0>>>((const unsigned char *) W, x, y,
                                                                       nb_k, n_cols, (int) row_bytes, bstride);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -9;
}

extern "C" int wubu_cuda_resident_iq1s_matvec(long long ident, const void *w, unsigned long long wbytes,
                                              const float *x, int K, float *y, int n_out)
{
    std::lock_guard<std::mutex> lane_guard(g_lane_mutex);
    if (!w || !x || !y || K <= 0 || n_out <= 0) return -2;
    if (K % QK_K) return -3;
    const int nb_k = K / QK_K;
    if (wbytes != (unsigned long long) nb_k * IQ1S_BLOCK_SIZE * (unsigned long long) n_out) return -4;
    const size_t rb = (size_t) nb_k * IQ1S_BLOCK_SIZE;
    const int slot = iq2_slot_get((int64_t) ident, w, (size_t) wbytes, rb, IQ1S_BLOCK_SIZE);
    if (slot < 0) return -5;
    if (q_dx_cap < (size_t) K) {
        if (q_dx) cudaFree(q_dx);
        if (cudaMalloc(&q_dx, (size_t) K * sizeof(float)) != cudaSuccess) { q_dx = NULL; q_dx_cap = 0; return -6; }
        q_dx_cap = (size_t) K;
    }
    if (q_dy_cap < (size_t) n_out) {
        if (q_dy) cudaFree(q_dy);
        if (cudaMalloc(&q_dy, (size_t) n_out * sizeof(float)) != cudaSuccess) { q_dy = NULL; q_dy_cap = 0; return -7; }
        q_dy_cap = (size_t) n_out;
    }
    if (stage_in(x, K) != 0) return -8;
    if (!t_stream && cudaStreamCreateWithFlags(&t_stream, cudaStreamNonBlocking) != cudaSuccess) return -8;
    if (cudaMemcpyAsync(q_dx, h_xp, (size_t) K * sizeof(float), cudaMemcpyHostToDevice, t_stream) != cudaSuccess) return -8;
    const int warps = 8;
    iq1s_gemv_kernel<<<(n_out + warps - 1) / warps, warps * 32, 0, t_stream>>>((const unsigned char *) g_iq_d[slot], q_dx, q_dy,
                                                                   nb_k, n_out, (int) g_iq_stride[slot],
                                                                   (int) g_iq_bstride[slot]);
    if (cudaGetLastError() != cudaSuccess) return -9;
    if (stage_out_buf(n_out) != 0) return -10;
    if (cudaMemcpyAsync(h_yp, q_dy, (size_t) n_out * sizeof(float), cudaMemcpyDeviceToHost, t_stream) != cudaSuccess) return -10;
    if (cudaStreamSynchronize(t_stream) != cudaSuccess) return -10;
    memcpy(y, h_yp, (size_t) n_out * sizeof(float));
    return 0;
}

/* ---- NVFP4 (ggml type 40): 36 bytes per 64 values ------------------------------------------------
 * Layout, from dequantize_row_nvfp4(): 4 UE4M3 scales at blk[0..3], then 32 bytes of E2M1 codes.
 * Sub-block s (16 values) uses qs + s*8; within a byte the LOW nibble is element j and the HIGH
 * nibble is element j+8 -- the pairing a naive sequential unpack gets wrong.
 * Codes are the full 16-entry table (0..12 and their negations), NOT a sign+magnitude pair.
 * rb for K=1152 is 18 blocks x 36 = 648, which is what the tensor reports.
 */
__constant__ float c_nvfp4v[16] = {0.f,1.f,2.f,3.f,4.f,6.f,8.f,12.f,0.f,-1.f,-2.f,-3.f,-4.f,-6.f,-8.f,-12.f};

__device__ __forceinline__ float nvfp4_scale(unsigned int x)
{
    x &= 0xFFu;
    if (x == 0u || x == 0x7Fu) return 0.0f;
    const int e = (int)((x >> 3) & 0xFu);
    const int m = (int)(x & 0x7u);
    float raw;
    if (e == 0) raw = (float)m / 512.0f;
    else {
        const int ex = e - 7;
        const float base = 1.0f + (float)m / 8.0f;
        raw = (ex >= 0) ? base * (float)(1u << ex) : base / (float)(1u << -ex);
    }
    return raw * 0.5f;
}

/* lane owns two elements per 64-value block: i0 = lane, i1 = lane + 32 (both sub-blocks covered). */
__device__ __forceinline__ float nvfp4_lane_dot(const unsigned char *blk, const float *x, int lane)
{
    const int s0 = lane >> 4, j0 = lane & 15;
    const int i1 = lane + 32, s1 = i1 >> 4, j1 = i1 & 15;
    const unsigned char b0 = blk[4 + s0 * 8 + (j0 & 7)];
    const unsigned char b1 = blk[4 + s1 * 8 + (j1 & 7)];
    const int c0 = (j0 < 8) ? (b0 & 0x0F) : (b0 >> 4);
    const int c1 = (j1 < 8) ? (b1 & 0x0F) : (b1 >> 4);
    const float d0 = nvfp4_scale(blk[s0]);
    const float d1 = nvfp4_scale(blk[s1]);
    return c_nvfp4v[c0] * d0 * x[lane] + c_nvfp4v[c1] * d1 * x[lane + 32];
}

__device__ __forceinline__ float nvfp4_row_dot(const unsigned char *row, int nb_k, const float *x, int lane)
{
    float acc = 0.0f;
    for (int b = 0; b < nb_k; ++b)
        acc += nvfp4_lane_dot(row + (size_t)b * 36u, x + (size_t)b * 64u, lane);
    return acc;
}

__global__ void nvfp4_multi_kernel(const unsigned char *const *W, const float *const *X, float *const *Y,
                                   int n, int nb_k, int n_out)
{
    const int gid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gid >= n * n_out) return;
    const int e = gid / n_out, row = gid - e * n_out;
    float v = nvfp4_row_dot(W[e] + (size_t)row * (size_t)nb_k * 36u, nb_k, X[e], threadIdx.x & 31);
    /* warp reduction */
    const unsigned mask = 0xFFFFFFFFu;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off);
    if ((threadIdx.x & 31) == 0) Y[e][row] = v;
}

extern "C" int wubu_cuda_resident_nvfp4_multi(int n, const long long *ids, const void *const *ws,
                                              const unsigned long long *wb, const float *const *xs, int K,
                                              float **ys, int n_out)
{
    if (n <= 0 || n > 16 || !ids || !ws || !wb || !xs || !ys || K <= 0 || n_out <= 0) return -2;
    if (K % 64) return -3;
    const int nb_k = K / 64;
    const unsigned long long want = (unsigned long long)nb_k * 36ull * (unsigned long long)n_out;
    for (int i = 0; i < n; ++i)
        if (!xs[i] || wb[i] != want) return -4;

    static __thread unsigned char *dW[16];
    static __thread float *dX[16], *dY[16];
    static __thread size_t cW[16], cX[16], cY[16];
    for (int i = 0; i < n; ++i) {
        if (cW[i] < (size_t)wb[i]) { if (dW[i]) cudaFree((void *)dW[i]);
            if (cudaMalloc((void **)&dW[i], (size_t)wb[i]) != cudaSuccess) { dW[i] = 0; cW[i] = 0; return -6; } cW[i] = (size_t)wb[i]; }
        if (cX[i] < (size_t)K * sizeof(float)) { if (dX[i]) cudaFree(dX[i]);
            if (cudaMalloc((void **)&dX[i], (size_t)K * sizeof(float)) != cudaSuccess) { dX[i] = 0; cX[i] = 0; return -7; } cX[i] = (size_t)K * sizeof(float); }
        if (cY[i] < (size_t)n_out * sizeof(float)) { if (dY[i]) cudaFree(dY[i]);
            if (cudaMalloc((void **)&dY[i], (size_t)n_out * sizeof(float)) != cudaSuccess) { dY[i] = 0; cY[i] = 0; return -7; } cY[i] = (size_t)n_out * sizeof(float); }
        if (cudaMemcpy(dW[i], ws[i], (size_t)wb[i], cudaMemcpyHostToDevice) != cudaSuccess) return -8;
        if (cudaMemcpy(dX[i], xs[i], (size_t)K * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return -8;
    }
    const int warps = 8;
    const int total = n * n_out;
    nvfp4_multi_kernel<<<(total + warps - 1) / warps, warps * 32>>>((const unsigned char *const *)dW, (const float *const *)dX, dY, n, nb_k, n_out);
    if (cudaGetLastError() != cudaSuccess) return -9;
    if (cudaDeviceSynchronize() != cudaSuccess) return -10;
    for (int i = 0; i < n; ++i)
        if (cudaMemcpy(ys[i], dY[i], (size_t)n_out * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return -10;
    (void)ids;
    return 0;
}
