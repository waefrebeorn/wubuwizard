/* NVFP4 (type 40) resident GEMV.
 *
 * 36 bytes hold 64 values: four UE4M3 scales (one per 16-element sub-block), then 32 bytes of nibbles. Inside a sub-block the
 * 8 code bytes pair element j with element j+8 -- LOW nibble is j, HIGH nibble is j+8. That pairing is the thing a naive
 * sequential unpack gets wrong, and 1.34 GB of this model's down projections are in this format with a CPU path that runs at
 * 1.74 G weights/s, the slowest fallback in the model.
 *
 * Written to the Q2_0 template: one thread per output row (x is shared by every row, so its reads broadcast and stay in
 * L1/L2), float4 activations, and __launch_bounds__ carrying an occupancy target that ptxas is held to. Residency comes from
 * wubu_cuda_res_pool -- one owner for the arena, not a third slot table.
 */
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdint.h>

#define NVFP4_BLK 36
#define NVFP4_NE  64

extern "C" void *wubu_cuda_res_pool_put(long long ident, const void *h, unsigned long long bytes);
extern "C" void *wubu_cuda_res_pool_get(long long ident, unsigned long long *bytes);

/* UE4M3 -> float, the same rules as the CPU reference: exponent 0 is subnormal (man/512), 0x7F is zero, and the value is
 * scaled by 0.5 at the end. Integer path so a disagreement is diagnosable rather than hidden in a cast. */
__device__ __forceinline__ float nvfp4_scale(unsigned x)
{
    if (x == 0 || x == 0x7F) return 0.0f;
    const int ex = (x >> 3) & 0xF;
    if (ex == 0) return ((float) (x & 7) / 512.0f) * 0.5f;
    const int e = ex - 7;
    const float base = 1.0f + (float) (x & 7) / 8.0f;
    const float raw = (e >= 0) ? base * (float) (1u << e) : base / (float) (1u << -e);
    return raw * 0.5f;
}

/* The 16-entry code table is COMPUTED, not stored. Stored in __constant__ it serialised into a divergent constant load
 * (18.0 G weights/s); stored in shared memory it disagreed with the reference on 1550 of 2304 rows (1.5e-3), because the
 * table was being written per block and read as a generic pointer -- a correctness bug traded for 10 G weights/s, which is
 * not a trade worth making. The E2M1 ladder is 0,1,2,3,4,6,8,12 and the top bit is the sign, so three predicates give the
 * exact value with no memory access and no divergence.
 *
 * The predicate order matters: code 8 is -0.0f here and 0 in the reference table, and -0.0f == 0.0f compares equal, which is
 * why the shared-memory scout did not simply read zeros. */
__device__ __forceinline__ float nvfp4_val(unsigned c)
{
    const unsigned k = c & 7u;
    const float m = (k < 5u) ? (float) k : ((k == 5u) ? 6.0f : ((k == 6u) ? 8.0f : 12.0f));
    return (c & 8u) ? -m : m;
}

/* Lane-partitioned: this lane handles blocks lane, lane+32, ... and the warp reduction in the caller sums the partials.
 * The first version ignored the lane and computed the WHOLE row in every one of the 32 lanes, so the shuffle reduction added
 * 32 copies and the result came out exactly 32x too large (measured max|d| 377501 against a reference of ~11800). */
__device__ __forceinline__ float nvfp4_row_dot_lane(const unsigned char *row, int nb, const float *x, int n, int bstride,
                                                    int lane)
{
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const unsigned char *blk = row + (size_t) b * (size_t) bstride;
        const int base = b * NVFP4_NE;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float d = nvfp4_scale(blk[s]);
            const unsigned char *sub = blk + 4 + s * 8;
            const int o = base + s * 16;
            if (o >= n) break;
            const float4 xlo = *reinterpret_cast<const float4 *>(x + o);
            const float4 xhi = *reinterpret_cast<const float4 *>(x + o + 4);
            const float4 xlo8 = *reinterpret_cast<const float4 *>(x + o + 8);
            const float4 xhi8 = *reinterpret_cast<const float4 *>(x + o + 12);
            float s0 = nvfp4_val(sub[0] & 0xF) * xlo.x + nvfp4_val(sub[1] & 0xF) * xlo.y +
                       nvfp4_val(sub[2] & 0xF) * xlo.z + nvfp4_val(sub[3] & 0xF) * xlo.w;
            float s1 = nvfp4_val(sub[4] & 0xF) * xhi.x + nvfp4_val(sub[5] & 0xF) * xhi.y +
                       nvfp4_val(sub[6] & 0xF) * xhi.z + nvfp4_val(sub[7] & 0xF) * xhi.w;
            float s2 = nvfp4_val(sub[0] >> 4) * xlo8.x + nvfp4_val(sub[1] >> 4) * xlo8.y +
                       nvfp4_val(sub[2] >> 4) * xlo8.z + nvfp4_val(sub[3] >> 4) * xlo8.w;
            float s3 = nvfp4_val(sub[4] >> 4) * xhi8.x + nvfp4_val(sub[5] >> 4) * xhi8.y +
                       nvfp4_val(sub[6] >> 4) * xhi8.z + nvfp4_val(sub[7] >> 4) * xhi8.w;
            acc += d * ((s0 + s1) + (s2 + s3));
        }
    }
    return acc;
}

__device__ __forceinline__ float nvfp4_row_dot_s(const unsigned char *row, int nb, const float *x, int n, int bstride)
{
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const unsigned char *blk = row + (size_t) b * (size_t) bstride;
        const int base = b * NVFP4_NE;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float d = nvfp4_scale(blk[s]);
            const unsigned char *sub = blk + 4 + s * 8;
            const int o = base + s * 16;
            if (o >= n) break;
            const float4 xlo = *reinterpret_cast<const float4 *>(x + o);       /* elements j   = 0..3 */
            const float4 xhi = *reinterpret_cast<const float4 *>(x + o + 4);   /* elements j   = 4..7 */
            const float4 xlo8 = *reinterpret_cast<const float4 *>(x + o + 8);  /* elements j+8 = 0..3 */
            const float4 xhi8 = *reinterpret_cast<const float4 *>(x + o + 12); /* elements j+8 = 4..7 */
            float s0 = nvfp4_val(sub[0] & 0xF) * xlo.x + nvfp4_val(sub[1] & 0xF) * xlo.y +
                       nvfp4_val(sub[2] & 0xF) * xlo.z + nvfp4_val(sub[3] & 0xF) * xlo.w;
            float s1 = nvfp4_val(sub[4] & 0xF) * xhi.x + nvfp4_val(sub[5] & 0xF) * xhi.y +
                       nvfp4_val(sub[6] & 0xF) * xhi.z + nvfp4_val(sub[7] & 0xF) * xhi.w;
            float s2 = nvfp4_val(sub[0] >> 4) * xlo8.x + nvfp4_val(sub[1] >> 4) * xlo8.y +
                       nvfp4_val(sub[2] >> 4) * xlo8.z + nvfp4_val(sub[3] >> 4) * xlo8.w;
            float s3 = nvfp4_val(sub[4] >> 4) * xhi8.x + nvfp4_val(sub[5] >> 4) * xhi8.y +
                       nvfp4_val(sub[6] >> 4) * xhi8.z + nvfp4_val(sub[7] >> 4) * xhi8.w;
            acc += d * ((s0 + s1) + (s2 + s3));
        }
    }
    return acc;
}

__global__ void __launch_bounds__(256, 8) nvfp4_gemv_kernel(const unsigned char *W, int nb, const float *x, float *y,
                                                           int n_rows, int n_in)
{
    /* The table is loaded and the barrier passed BEFORE any early return. The first version returned for out-of-range rows
     * first, so the threads that left skipped __syncthreads() and the block could read a half-written shared table -- parity
     * dropped from 8.9e-05 to 4.2e-04 and max|d| doubled, which is exactly what a partly loaded LUT looks like. */
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_rows) return;
    y[r] = nvfp4_row_dot_s(W + (size_t) r * (size_t) nb * NVFP4_BLK, nb, x, n_in, NVFP4_BLK);
}

/* Resolve the slab through the arena: resident if present, uploaded once otherwise. Never silently computes from zeros --
 * a NULL from the arena means the caller must fall back, so this returns -1 instead of a number. */
static int nvfp4_dev_ptr(long long ident, const void *h, size_t bytes, unsigned char **out)
{
    void *d = wubu_cuda_res_pool_get(ident, NULL);
    if (!d) d = wubu_cuda_res_pool_put(ident, h, (unsigned long long) bytes);
    if (!d) return -1;
    *out = (unsigned char *) d;
    return 0;
}

extern "C" int wubu_cuda_resident_nvfp4_matvec(long long ident, const void *h_w, const float *h_x, float *h_y,
                                               int K, int n_rows)
{
    if (!h_w || !h_x || !h_y || K <= 0 || n_rows <= 0 || (K % NVFP4_NE) != 0) return -2;
    const int nb = K / NVFP4_NE;
    const size_t bytes = (size_t) nb * NVFP4_BLK * (size_t) n_rows;
    unsigned char *dW = NULL;
    if (nvfp4_dev_ptr(ident, h_w, bytes, &dW)) return -3;

    float *dx = NULL, *dy = NULL;
    if (cudaMalloc(&dx, (size_t) K * sizeof(float))) return -4;
    if (cudaMalloc(&dy, (size_t) n_rows * sizeof(float))) { cudaFree(dx); return -4; }
    if (cudaMemcpy(dx, h_x, (size_t) K * sizeof(float), cudaMemcpyHostToDevice)) { cudaFree(dx); cudaFree(dy); return -4; }

    const int tpb = 256;
    nvfp4_gemv_kernel<<<(n_rows + tpb - 1) / tpb, tpb>>>(dW, nb, dx, dy, n_rows, K);
    if (cudaGetLastError() != cudaSuccess) { cudaFree(dx); cudaFree(dy); return -9; }
    if (cudaDeviceSynchronize() != cudaSuccess) { cudaFree(dx); cudaFree(dy); return -9; }
    if (cudaMemcpy(h_y, dy, (size_t) n_rows * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) { cudaFree(dx); cudaFree(dy); return -6; }
    cudaFree(dx);
    cudaFree(dy);
    return 0;
}

/* Lane entry, shaped exactly like q2_gemv_kernel so wubu_cuda_lane_submit can dispatch it: warp per row, the resident slot's
 * row stride and block stride applied here rather than assumed. Belongs in this TU because NVFP4 is this file's format; the
 * lane dispatcher only routes to it. */
__global__ void __launch_bounds__(256, 8) nvfp4_lane_kernel(const unsigned char *__restrict__ W, const float *__restrict__ x,
                                                            float *__restrict__ y, int nb_k, int N, int stride, int bstride)
{
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= N) return;
    const int lane = threadIdx.x & 31;
    float v = nvfp4_row_dot_lane(W + (size_t) row * (size_t) stride, nb_k, x, nb_k * 64, bstride, lane);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (lane == 0) y[row] = v;
}

extern "C" int wubu_cuda_nvfp4_lane_launch(const void *W, float *dx, float *dy, int nb_k, int n_out, int stride,
                                           int bstride, cudaStream_t s)
{
    if (!W || !dx || !dy || nb_k <= 0 || n_out <= 0) return -2;
    const int warps = 8;
    nvfp4_lane_kernel<<<(n_out + warps - 1) / warps, warps * 32, 0, s>>>((const unsigned char *) W, dx, dy, nb_k, n_out,
                                                                      stride, bstride);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -9;
}
