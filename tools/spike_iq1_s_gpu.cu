/* Spike: IQ1_S dot on GPU, gated against in2_dot_iq1s_f32 -- the engine's own kernel.
 *
 * The last of the six expert formats (6 tensors, 0.742 GiB). 50-byte block per 256 elements:
 *   d(f16) | qs[32] | qh[8] as uint16
 * Per 32-value group ib:
 *   qh   = u16 at 34 + 2*ib
 *   dl   = d * (2*((qh >> 12) & 7) + 1)
 *   delt = (qh & 0x8000) ? -0.125 : +0.125
 *   idx  = qs[4*ib + l] | (((qh >> (3*l)) & 7) << 8)      l = 0..3
 *   v[j] = dl * (grid[idx][j] + delt)                      value = dl*g + dl*delt
 *
 * The oracle is not a transcription: in2_dot_iq1s_f32 is the engine's own AVX2 kernel, which is the
 * strongest gate available -- if the GPU disagrees, one of the two is wrong and the engine is the
 * reference of record. The 512-entry grid comes from gguf_get_iq1s_grid() and is copied to
 * __device__ memory (never __constant__: divergent lookups serialise there).
 *
 * Build:
 *   gcc -O2 -mavx2 -mfma -c src/gguf_reader.c -o /tmp/ggufr.o -Iinclude -Isrc
 *   nvcc -std=c++17 -O3 -arch=compute_80 -code=compute_80 -Iinclude -Isrc \
 *        -o /tmp/spike_iq1_s tools/spike_iq1_s_gpu.cu /tmp/ggufr.o /tmp/wall.o /tmp/fp4.o -lcudart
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

extern "C" float in2_dot_iq1s_f32(const uint8_t *row, const float *x, int n_in);
extern "C" const uint64_t *gguf_get_iq1s_grid(void);

#define QK_K 256
#define S_BLK 50
#define IQ1S_DELTA 0.125f

#define NGRID_IQ1S 2048   /* idx = qs | (((qh>>3l)&7)<<8) reaches 2047 */
__device__ uint64_t d_iq1s_grid[NGRID_IQ1S];

__global__ void iq1_s_dot_kernel(const uint8_t *__restrict__ W, const float *__restrict__ x,
                                 int n_rows, int n_in, float *__restrict__ y)
{
    __shared__ float sx[4096];
    for (int i = threadIdx.x; i < n_in && i < 4096; i += blockDim.x) sx[i] = x[i];
    __syncthreads();

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const int row = blockIdx.x * warps + warp;
    if (row >= n_rows) return;

    const int nb = (n_in + QK_K - 1) / QK_K;
    const int ngroups = nb * 8;
    const uint8_t *rowp = W + (size_t)row * nb * S_BLK;
    float acc = 0.0f;

    for (int gi = lane; gi < ngroups; gi += 32) {
        const int b = gi >> 3, g = gi & 7;
        const uint8_t *blk = rowp + (size_t)b * S_BLK;
        __half dh; memcpy(&dh, blk, 2);
        const float d = __half2float(dh);
        const uint8_t *qhp = blk + 34;
        const uint16_t qh = (uint16_t)(qhp[2 * g] | (qhp[2 * g + 1] << 8));
        const float dl = d * (float)(2 * ((qh >> 12) & 7) + 1);
        const float dld = dl * ((qh & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA);
        const int base = gi * 32;
        float sum = 0.0f;
        for (int l = 0; l < 4; l++) {
            const int idx = (int)blk[2 + 4 * g + l] | (((qh >> (3 * l)) & 7) << 8);
            const int8_t *grid = (const int8_t *)(&d_iq1s_grid[idx]);   /* SIGNED: the engine uses cvtepi8 */
            const int off = base + l * 8;
            if (off >= n_in) break;
            const int lim = (off + 8 <= n_in) ? 8 : (n_in - off);
            for (int j = 0; j < lim; j++)
                sum += dl * (float)grid[j] * sx[off + j] + dld * sx[off + j];
        }
        acc += sum;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = acc;
}

static void fill_rows(std::vector<uint8_t> &W, std::vector<float> &x, int n_rows, int n_in, uint32_t seed)
{
    uint32_t st = seed;
    auto rnd = [&]() { st = st * 1664525u + 1013904223u; return st >> 8; };
    const int nb = (n_in + QK_K - 1) / QK_K;
    W.assign((size_t)n_rows * nb * S_BLK, 0);
    for (int r = 0; r < n_rows; r++)
        for (int b = 0; b < nb; b++) {
            uint8_t *blk = W.data() + ((size_t)r * nb + b) * S_BLK;
            uint16_t bits = (uint16_t)(0x0800 | (rnd() & 0x0FFF));
            memcpy(blk, &bits, 2);
            for (int i = 0; i < 32; i++) blk[2 + i] = (uint8_t)rnd();    /* qs */
            for (int i = 0; i < 16; i++) blk[34 + i] = (uint8_t)rnd();   /* qh as 8 uint16 */
        }
    x.resize(n_in);
    for (auto &v : x) v = (float)((int)(rnd() % 2001) - 1000) / 500.0f;
}

int main(void)
{
    const uint64_t *hgrid = gguf_get_iq1s_grid();
    if (!hgrid) { printf("no iq1s grid\n"); return 1; }
    cudaMemcpyToSymbol(d_iq1s_grid, hgrid, NGRID_IQ1S * sizeof(uint64_t));

    int failures = 0, cases = 0;
    const int shapes[][2] = { {1152, 2304}, {64, 2304}, {1, 256}, {33, 2560} };
    for (auto &sh : shapes) {
        const int n_rows = sh[0], n_in = sh[1], nb = (n_in + QK_K - 1) / QK_K;
        std::vector<uint8_t> W; std::vector<float> x;
        fill_rows(W, x, n_rows, n_in, 61u + n_rows);
        std::vector<float> yc(n_rows), yg(n_rows);
        for (int r = 0; r < n_rows; r++)
            yc[r] = in2_dot_iq1s_f32(W.data() + (size_t)r * nb * S_BLK, x.data(), n_in);

        uint8_t *dW; float *dx, *dy;
        cudaMalloc(&dW, W.size()); cudaMalloc(&dx, x.size() * sizeof(float)); cudaMalloc(&dy, n_rows * sizeof(float));
        cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);
        const int TPB = 256, warps = TPB / 32;
        iq1_s_dot_kernel<<<(n_rows + warps - 1) / warps, TPB>>>(dW, dx, n_rows, n_in, dy);
        cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { printf("  CUDA error: %s\n", cudaGetErrorString(e)); return 1; }
        cudaMemcpy(yg.data(), dy, n_rows * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(dW); cudaFree(dx); cudaFree(dy);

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
        const int nb = (n_in + QK_K - 1) / QK_K, n_rows = n_exp * rows_e;
        std::vector<uint8_t> W; std::vector<float> x, yc(n_rows), yg(n_rows);
        fill_rows(W, x, n_rows, n_in, 606u);
        clock_t c0 = clock();
        for (int i = 0; i < reps; i++)
            for (int r = 0; r < n_rows; r++)
                yc[r] = in2_dot_iq1s_f32(W.data() + (size_t)r * nb * S_BLK, x.data(), n_in);
        const double cms = 1000.0 * (double)(clock() - c0) / CLOCKS_PER_SEC / reps;

        uint8_t *dW; float *dx, *dy;
        cudaMalloc(&dW, W.size()); cudaMalloc(&dx, x.size() * sizeof(float)); cudaMalloc(&dy, n_rows * sizeof(float));
        cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);
        const int TPB = 256, warps = TPB / 32;
        iq1_s_dot_kernel<<<(n_rows + warps - 1) / warps, TPB>>>(dW, dx, n_rows, n_in, dy);
        cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { printf("  CUDA error: %s\n", cudaGetErrorString(e)); return 1; }
        cudaEvent_t a0, a1; cudaEventCreate(&a0); cudaEventCreate(&a1);
        cudaEventRecord(a0);
        for (int i = 0; i < reps; i++)
            iq1_s_dot_kernel<<<(n_rows + warps - 1) / warps, TPB>>>(dW, dx, n_rows, n_in, dy);
        cudaEventRecord(a1); cudaEventSynchronize(a1);
        float gms = 0; cudaEventElapsedTime(&gms, a0, a1); gms /= reps;
        cudaMemcpy(yg.data(), dy, n_rows * sizeof(float), cudaMemcpyDeviceToHost);
        double worst = 0, sc = 1e-30;
        for (int r = 0; r < n_rows; r++) { worst = std::max(worst, fabs((double)yc[r]-(double)yg[r])); sc = std::max(sc, fabs((double)yc[r])); }
        const double bytes = (double)n_rows * nb * S_BLK;
        printf("\n  per-layer (8 experts x 1152x2304, %.1f MB):\n", bytes / 1e6);
        printf("    CPU in2_dot_iq1s_f32  %8.3f ms %6.2f GB/s\n", cms, bytes / (cms * 1e6));
        printf("    GPU                  %8.3f ms %6.2f GB/s   %.2fx   rel=%.1e %s\n",
               gms, bytes / (gms * 1e6), cms / gms, worst / sc, (worst / sc) < 5e-5 ? "OK" : "MISMATCH");
        printf("    -> 24-layer token: CPU %.1f ms vs GPU %.1f ms\n", 24 * cms, 24 * gms);
        cudaFree(dW); cudaFree(dx); cudaFree(dy);
    }

    printf("\nIQ1_S GPU vs CPU in2_dot_iq1s_f32: %d/%d shapes matched\n", cases - failures, cases);
    if (failures) { printf("FAIL\n"); return 1; }
    printf("PASS\n");
    return 0;
}
