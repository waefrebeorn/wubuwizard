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
