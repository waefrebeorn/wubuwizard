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

#define IQ2_XXS_BLOCK_SIZE 66
#define QK_K 256

#include "wubu_iq2_tables.h"

__constant__ unsigned long long c_grid[256];
__constant__ unsigned char c_ksigns[128];

/* ---- residency: raw quantised bytes, keyed by tensor identity ------------------------------------------------- */
#define IQ2_SLOTS 512
static void   *g_iq_d[IQ2_SLOTS];
static int64_t g_iq_id[IQ2_SLOTS];
static size_t  g_iq_b[IQ2_SLOTS];
static unsigned long long g_iq_use[IQ2_SLOTS];
static unsigned long long g_iq_clock = 0;
static int g_iq_n = 0;
static int g_iq_tables = 0;

static void iq2_tables_init(void)
{
    if (g_iq_tables) return;
    cudaMemcpyToSymbol(c_grid, WUBU_IQ2XXS_GRID, sizeof(WUBU_IQ2XXS_GRID));
    cudaMemcpyToSymbol(c_ksigns, WUBU_KSIGNS_IQ2XS, sizeof(WUBU_KSIGNS_IQ2XS));
    g_iq_tables = 1;
}

static int iq2_slot_get(int64_t ident, const void *h, size_t bytes)
{
    iq2_tables_init();
    for (int i = 0; i < g_iq_n; ++i) {
        if (g_iq_id[i] == ident && g_iq_b[i] == bytes) { g_iq_use[i] = ++g_iq_clock; return i; }
    }
    int slot;
    if (g_iq_n < IQ2_SLOTS) slot = g_iq_n++;
    else {
        slot = 0;
        for (int i = 1; i < g_iq_n; ++i) if (g_iq_use[i] < g_iq_use[slot]) slot = i;
        if (g_iq_d[slot]) { cudaFree(g_iq_d[slot]); g_iq_d[slot] = NULL; }
    }
    if (cudaMalloc(&g_iq_d[slot], bytes) != cudaSuccess) { g_iq_d[slot] = NULL; return -1; }
    if (cudaMemcpy(g_iq_d[slot], h, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    g_iq_id[slot] = ident; g_iq_b[slot] = bytes; g_iq_use[slot] = ++g_iq_clock;
    return slot;
}

__device__ __forceinline__ float iq2_h2f(unsigned short h)
{
    return __half2float(*(const __half *)&h);
}

/* One row of the matvec: lane owns (ib, l). Returns the row's dot with x through warp shuffle. */
__device__ __forceinline__ float iq2_row_dot(const unsigned char *row, int nb_k, const float *x)
{
    const int lane = threadIdx.x & 31;
    const int ib = lane >> 2, l = lane & 3;
    float acc = 0.0f;
    for (int b = 0; b < nb_k; ++b) {
        const unsigned char *blk = row + (size_t)b * IQ2_XXS_BLOCK_SIZE;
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
                                float *__restrict__ y, int nb_k, int N)
{
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= N) return;
    const float v = iq2_row_dot(W + (size_t)row * (size_t)nb_k * IQ2_XXS_BLOCK_SIZE, nb_k, x);
    if ((threadIdx.x & 31) == 0) y[row] = v;
}

static __thread float *q_dx = NULL; static __thread size_t q_dx_cap = 0;
static __thread float *q_dy = NULL; static __thread size_t q_dy_cap = 0;

extern "C" int wubu_cuda_resident_iq2_matvec(long long ident, const void *w, unsigned long long wbytes,
                                             const float *x, int K, float *y, int n_out)
{
    if (!w || !x || !y || K <= 0 || n_out <= 0) return -2;
    if (K % QK_K) return -3;                    /* this lane is IQ2_XXS only: 256 weights per super-block */
    const int nb_k = K / QK_K;
    if (wbytes != (unsigned long long)nb_k * IQ2_XXS_BLOCK_SIZE * (unsigned long long)n_out) return -4;
    const int slot = iq2_slot_get((int64_t)ident, w, (size_t)wbytes);
    if (slot < 0) return -5;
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
    if (cudaMemcpy(q_dx, x, (size_t)K * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return -8;
    const int warps = 8;
    iq2_gemv_kernel<<<(n_out + warps - 1) / warps, warps * 32>>>((const unsigned char *)g_iq_d[slot], q_dx, q_dy, nb_k, n_out);
    if (cudaGetLastError() != cudaSuccess) return -9;
    if (cudaMemcpy(y, q_dy, (size_t)n_out * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return -10;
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
    unsigned char L1v[16], L2v[16], Qv[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        L1v[i] = ql[h * 16 + i];
        L2v[i] = ql[32 + h * 16 + i];
        Qv[i]  = qh[h * 16 + i];
    }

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

__device__ __forceinline__ float q6k_row_dot(const unsigned char *row, int nb_k, const float *x)
{
    const int lane = threadIdx.x & 31;
    float acc = 0.0f;
    for (int b = 0; b < nb_k; ++b)
        acc += q6k_lane_dot(row + (size_t)b * Q6_K_BLOCK_SIZE, x + b * QK_K, lane);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    return acc;
}

__global__ void q6k_gemv_kernel(const unsigned char *__restrict__ W, const float *__restrict__ x,
                                float *__restrict__ y, int nb_k, int N)
{
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= N) return;
    const float v = q6k_row_dot(W + (size_t)row * (size_t)nb_k * Q6_K_BLOCK_SIZE, nb_k, x);
    if ((threadIdx.x & 31) == 0) y[row] = v;
}

extern "C" int wubu_cuda_resident_q6k_matvec(long long ident, const void *w, unsigned long long wbytes,
                                             const float *x, int K, float *y, int n_out)
{
    if (!w || !x || !y || K <= 0 || n_out <= 0) return -2;
    if (K % QK_K) return -3;
    const int nb_k = K / QK_K;
    if (wbytes != (unsigned long long)nb_k * Q6_K_BLOCK_SIZE * (unsigned long long)n_out) return -4;
    const int slot = iq2_slot_get((int64_t)ident, w, (size_t)wbytes);
    if (slot < 0) return -5;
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
    if (cudaMemcpy(q_dx, x, (size_t)K * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return -8;
    const int warps = 8;
    q6k_gemv_kernel<<<(n_out + warps - 1) / warps, warps * 32>>>((const unsigned char *)g_iq_d[slot], q_dx, q_dy, nb_k, n_out);
    if (cudaGetLastError() != cudaSuccess) return -9;
    if (cudaMemcpy(y, q_dy, (size_t)n_out * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return -10;
    return 0;
}

/* ---- Q8_0 resident GEMV: the single largest type in this model (ty8 = 0.320 s of nt_impl's 0.695 s) -------------
 * Block is 34 bytes per 32 weights: f16 d, then 32 signed bytes. Index map is trivial, which is exactly why this is
 * cheap to get right and worth doing first. Lane owns 8 consecutive weights of a 32-weight block; 256 weights = 8
 * blocks = 32 lanes, so a warp covers one 256-element super-block exactly. Mirrors in2_dot_q8_0_f32.
 */
#define Q8_0_BLOCK_SIZE 34

__device__ __forceinline__ float q8_row_dot(const unsigned char *row, int nb_k, const float *x)
{
    const int lane = threadIdx.x & 31;
    const int blk_in_super = lane >> 2;          /* 0..7 */
    const int oct = lane & 3;                     /* 8-weight group within the 32-weight block */
    float acc = 0.0f;
    for (int b = 0; b < nb_k; ++b) {
        const unsigned char *blk = row + ((size_t)b * 8 + (size_t)blk_in_super) * Q8_0_BLOCK_SIZE;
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
                               float *__restrict__ y, int nb_k, int N)
{
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= N) return;
    const float v = q8_row_dot(W + (size_t)row * (size_t)nb_k * 8 * Q8_0_BLOCK_SIZE, nb_k, x);
    if ((threadIdx.x & 31) == 0) y[row] = v;
}

extern "C" int wubu_cuda_resident_q8_matvec(long long ident, const void *w, unsigned long long wbytes,
                                            const float *x, int K, float *y, int n_out)
{
    if (!w || !x || !y || K <= 0 || n_out <= 0) return -2;
    if (K % 32) return -3;
    const int nb_k = K / QK_K;                       /* super-blocks, used only for the x offset */
    if (wbytes != (unsigned long long)(K / 32) * Q8_0_BLOCK_SIZE * (unsigned long long)n_out) return -4;
    const int slot = iq2_slot_get((int64_t)ident, w, (size_t)wbytes);
    if (slot < 0) return -5;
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
    if (cudaMemcpy(q_dx, x, (size_t)K * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return -8;
    const int warps = 8;
    q8_gemv_kernel<<<(n_out + warps - 1) / warps, warps * 32>>>((const unsigned char *)g_iq_d[slot], q_dx, q_dy, nb_k, n_out);
    if (cudaGetLastError() != cudaSuccess) return -9;
    if (cudaMemcpy(y, q_dy, (size_t)n_out * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return -10;
    return 0;
}
