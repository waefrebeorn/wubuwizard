/* Spike: IQ2_S dot on GPU (Q8_K activations), gated against wubu_vec_dot_iq2_s_q8_k_scalar.
 *
 * Third format: IQ2_S is 5 expert tensors / 1.013 GiB here. Unlike Q2_0/IQ2_XS its reference takes
 * Q8_K-quantised activations, so the kernel works on int8 activations and a per-block float scale --
 * the same shape the engine's IQ2 paths already use.
 *
 * Block (82 bytes, 256 elements, 8 groups of 32):
 *   d(f16) | qs[64] | qh[8] | scales[8]      signs live inside qs at offset QK_K/8 = 32
 * Per group g: grid index = qs[4g+l] | ((qh[g] << (8-2l)) & 0x300), l = 0..3 (two 8-value halves per
 * nibble of scales[g]); final result scaled by 0.125.
 *
 * The 1024-entry grid lives in __device__ memory, not __constant__: the IQ2_XS spike measured a 8x
 * difference for this exact divergent-lookup pattern (3.46 -> 27.8 GB/s).
 *
 * Build:
 *   gcc -O2 -mavx2 -mfma -c src/gguf_reader.c        -o /tmp/ggufr.o   -Iinclude -Isrc
 *   gcc -O2 -mavx2 -mfma -c src/wubu_vecdot_iq.c     -o /tmp/vecdot_iq.o -Iinclude -Isrc
 *   gcc -O2 -mavx2 -mfma -c src/wubu_wall.c          -o /tmp/wall.o     -Iinclude
 *   gcc -O2 -mavx2 -mfma -c src/wubu_dequant_fp4.c   -o /tmp/fp4.o      -Iinclude -Isrc
 *   nvcc -std=c++17 -O3 -arch=compute_80 -code=compute_80 -Iinclude -Isrc \
 *        -o /tmp/spike_iq2_s tools/spike_iq2_s_gpu.cu /tmp/ggufr.o /tmp/vecdot_iq.o /tmp/wall.o /tmp/fp4.o -lcudart
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <ctime>
#include <vector>
#include <algorithm>

extern "C" int wubu_vec_dot_iq2_s_q8_k_scalar(int n, float *s, const void *w, const void *q8);
extern "C" int wubu_vec_dot_iq2_s_q8_k_avx2(int n, float *s, const void *w, const void *q8);

struct block_q8_K {
    float   d;
    int8_t  qs[256];
    int16_t bsums[16];
};
extern "C" void quantize_row_q8_K(const float *x, block_q8_K *y, int64_t k);

#define QK_K 256
#define S_BLK 82

static const uint64_t h_iq2s_grid[1024] = {
#include "iq2s_grid.inc"
};
__device__ uint64_t d_iq2s_grid[1024];

__global__ void iq2_s_dot_kernel(const uint8_t *__restrict__ W, const block_q8_K *__restrict__ q8,
                                 int n_rows, int n_in, float *__restrict__ y)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const int row = blockIdx.x * warps + warp;
    if (row >= n_rows) return;

    const int nb = n_in / QK_K;
    const int ngroups = nb * 8;
    const uint8_t *rowp = W + (size_t)row * nb * S_BLK;
    float acc = 0.0f;

    for (int gi = lane; gi < ngroups; gi += 32) {
        const int b = gi >> 3, g = gi & 7;
        const uint8_t *blk = rowp + (size_t)b * S_BLK;
        __half dh; memcpy(&dh, blk, 2);
        const float d = __half2float(dh) * q8[b].d;
        const uint8_t qh = blk[66 + g];
        const uint8_t sc = blk[74 + g];
        const int ls1 = 1 + 2 * (sc & 0xf), ls2 = 1 + 2 * (sc >> 4);
        const int8_t *q8v = q8[b].qs + g * 32;
        int sumi1 = 0, sumi2 = 0;
        for (int l = 0; l < 4; l++) {
            const int idx = (int)blk[2 + 4 * g + l] | (((int)qh << (8 - 2 * l)) & 0x300);
            const uint8_t *grid = (const uint8_t *)(&d_iq2s_grid[idx]);
            const uint8_t signs = blk[34 + 4 * g + l];      /* signs live at qs + QK_K/8 */
            int *dst = (l < 2) ? &sumi1 : &sumi2;
            const int8_t *qv = q8v + l * 8;
            for (int j = 0; j < 8; j++)
                *dst += qv[j] * (int)grid[j] * (((signs >> j) & 1) ? -1 : 1);
        }
        acc += d * (float)(ls1 * sumi1 + ls2 * sumi2) * 0.125f;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = acc;
}

static void fill_rows(std::vector<uint8_t> &W, std::vector<float> &x, int n_rows, int n_in, uint32_t seed)
{
    uint32_t st = seed;
    auto rnd = [&]() { st = st * 1664525u + 1013904223u; return st >> 8; };
    const int nb = n_in / QK_K;
    W.assign((size_t)n_rows * nb * S_BLK, 0);
    for (int r = 0; r < n_rows; r++)
        for (int b = 0; b < nb; b++) {
            uint8_t *blk = W.data() + ((size_t)r * nb + b) * S_BLK;
            uint16_t bits = (uint16_t)(0x0800 | (rnd() & 0x0FFF));
            memcpy(blk, &bits, 2);
            for (int i = 0; i < 64; i++) blk[2 + i]  = (uint8_t)rnd();   /* qs (incl. sign area) */
            for (int i = 0; i < 8; i++)  blk[66 + i] = (uint8_t)rnd();   /* qh */
            for (int i = 0; i < 8; i++)  blk[74 + i] = (uint8_t)rnd();   /* scales */
        }
    x.resize(n_in);
    for (auto &v : x) v = (float)((int)(rnd() % 2001) - 1000) / 500.0f;
}

int main(void)
{
    cudaMemcpyToSymbol(d_iq2s_grid, h_iq2s_grid, sizeof(h_iq2s_grid));

    int failures = 0, cases = 0;
    const int shapes[][2] = { {1152, 2304}, {64, 2304}, {1, 256}, {33, 2560} };
    for (auto &sh : shapes) {
        const int n_rows = sh[0], n_in = sh[1], nb = n_in / QK_K;
        std::vector<uint8_t> W; std::vector<float> x;
        fill_rows(W, x, n_rows, n_in, 313u + n_rows);
        std::vector<block_q8_K> q8(nb);
        quantize_row_q8_K(x.data(), q8.data(), n_in);

        std::vector<float> yc(n_rows), yg(n_rows);
        for (int r = 0; r < n_rows; r++)
            wubu_vec_dot_iq2_s_q8_k_scalar(n_in, &yc[r], W.data() + (size_t)r * nb * S_BLK, q8.data());

        uint8_t *dW; block_q8_K *dq8; float *dy;
        cudaMalloc(&dW, W.size()); cudaMalloc(&dq8, nb * sizeof(block_q8_K)); cudaMalloc(&dy, n_rows * sizeof(float));
        cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dq8, q8.data(), nb * sizeof(block_q8_K), cudaMemcpyHostToDevice);
        const int TPB = 256, warps = TPB / 32;
        iq2_s_dot_kernel<<<(n_rows + warps - 1) / warps, TPB>>>(dW, dq8, n_rows, n_in, dy);
        cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { printf("  CUDA error: %s\n", cudaGetErrorString(e)); return 1; }
        cudaMemcpy(yg.data(), dy, n_rows * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(dW); cudaFree(dq8); cudaFree(dy);

        double worst = 0, sc = 1e-30;
        for (int r = 0; r < n_rows; r++) {
            worst = std::max(worst, fabs((double)yc[r] - (double)yg[r]));
            sc = std::max(sc, fabs((double)yc[r]));
        }
        const double rel = worst / sc;
        const bool ok = rel < 5e-5;
        cases++; if (!ok) failures++;
        printf("  rows=%-4d n_in=%-5d nb=%-2d rel=%.2e %s\n", n_rows, n_in, nb, rel, ok ? "OK" : "MISMATCH");
    }

    {   /* real per-layer work: 8 experts x 1152 rows x 2304 dot-dim */
        const int n_exp = 8, rows_e = 1152, n_in = 2304, reps = 10;
        const int nb = n_in / QK_K, n_rows = n_exp * rows_e;
        std::vector<uint8_t> W; std::vector<float> x, yc(n_rows), yg(n_rows);
        fill_rows(W, x, n_rows, n_in, 909u);
        std::vector<block_q8_K> q8(nb);
        quantize_row_q8_K(x.data(), q8.data(), n_in);

        /* Time the path production actually uses (AVX2), and the scalar reference separately: the
         * scalar is the parity oracle, not the baseline anyone would replace. */
        clock_t c0 = clock();
        for (int i = 0; i < reps; i++)
            for (int r = 0; r < n_rows; r++)
                wubu_vec_dot_iq2_s_q8_k_avx2(n_in, &yc[r], W.data() + (size_t)r * nb * S_BLK, q8.data());
        const double cms = 1000.0 * (double)(clock() - c0) / CLOCKS_PER_SEC / reps;
        clock_t c1 = clock();
        for (int i = 0; i < reps; i++)
            for (int r = 0; r < n_rows; r++)
                wubu_vec_dot_iq2_s_q8_k_scalar(n_in, &yg[r], W.data() + (size_t)r * nb * S_BLK, q8.data());
        const double sms = 1000.0 * (double)(clock() - c1) / CLOCKS_PER_SEC / reps;

        uint8_t *dW; block_q8_K *dq8; float *dy;
        cudaMalloc(&dW, W.size()); cudaMalloc(&dq8, nb * sizeof(block_q8_K)); cudaMalloc(&dy, n_rows * sizeof(float));
        cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dq8, q8.data(), nb * sizeof(block_q8_K), cudaMemcpyHostToDevice);
        const int TPB = 256, warps = TPB / 32;
        iq2_s_dot_kernel<<<(n_rows + warps - 1) / warps, TPB>>>(dW, dq8, n_rows, n_in, dy);
        cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { printf("  CUDA error: %s\n", cudaGetErrorString(e)); return 1; }
        cudaEvent_t a0, a1; cudaEventCreate(&a0); cudaEventCreate(&a1);
        cudaEventRecord(a0);
        for (int i = 0; i < reps; i++)
            iq2_s_dot_kernel<<<(n_rows + warps - 1) / warps, TPB>>>(dW, dq8, n_rows, n_in, dy);
        cudaEventRecord(a1); cudaEventSynchronize(a1);
        float gms = 0; cudaEventElapsedTime(&gms, a0, a1); gms /= reps;
        cudaMemcpy(yg.data(), dy, n_rows * sizeof(float), cudaMemcpyDeviceToHost);
        double worst = 0, sc = 1e-30;
        for (int r = 0; r < n_rows; r++) { worst = std::max(worst, fabs((double)yc[r]-(double)yg[r])); sc = std::max(sc, fabs((double)yc[r])); }
        const double bytes = (double)n_rows * nb * S_BLK;
        printf("\n  per-layer (8 experts x 1152x2304, %.1f MB):\n", bytes / 1e6);
        printf("    CPU AVX2 (production) %8.3f ms %6.2f GB/s\n", cms, bytes / (cms * 1e6));
        printf("    CPU scalar (oracle)   %8.3f ms %6.2f GB/s\n", sms, bytes / (sms * 1e6));
        printf("    GPU                   %8.3f ms %6.2f GB/s   %.2fx vs AVX2 (%.2fx vs scalar)   rel=%.1e %s\n",
               gms, bytes / (gms * 1e6), cms / gms, sms / gms, worst / sc, (worst / sc) < 5e-5 ? "OK" : "MISMATCH");
        printf("    -> 24-layer token: CPU %.1f ms vs GPU %.1f ms\n", 24 * cms, 24 * gms);
        cudaFree(dW); cudaFree(dq8); cudaFree(dy);
    }

    printf("\nIQ2_S GPU vs CPU wubu_vec_dot_iq2_s_q8_k_scalar: %d/%d shapes matched\n", cases - failures, cases);
    if (failures) { printf("FAIL\n"); return 1; }
    printf("PASS\n");
    return 0;
}
