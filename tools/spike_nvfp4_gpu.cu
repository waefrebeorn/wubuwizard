/* Spike: NVFP4 dot on GPU, gated against dot_row_nvfp4 -- the reference the engine calls.
 *
 * NVFP4 is the largest remaining expert format: 7 tensors, 1.246 GiB. It is NOT a ggml integer
 * quant: it is a float4 with per-16-element scales.
 *   block (36 bytes, 64 elements): scales[4] (ue4m3, one per 16-element sub-block) then 32 bytes of
 *   4-bit codes, two per byte, low nibble first.
 *   value = kvalues_fp4[code] * ue4m3_to_f32(scale)   kvalues_fp4 = {0,1,2,3,4,6,8,12,0,-1,..,-12}
 *   ue4m3: 4-bit exponent (bias 7), 3-bit mantissa, x0.5; 0 and 0x7F mean zero.
 *
 * Kernel shape: one warp per row, LANE PER 16-ELEMENT SUB-BLOCK. Consecutive lanes read consecutive
 * 8-byte code runs, so a warp moves 256 contiguous bytes per step. The 16-entry LUT is in __device__
 * memory, not __constant__: the IQ2_XS spike measured 8x for divergent constant-memory lookups.
 *
 * Build (the CPU oracle lives in wubu_dequant_fp4.c and needs AVX2, so it is compiled separately):
 *   gcc -O2 -mavx2 -mfma -c src/wubu_dequant_fp4.c -o /tmp/fp4.o -Iinclude -Isrc
 *   nvcc -std=c++17 -O3 -arch=compute_80 -code=compute_80 -Iinclude -Isrc \
 *        -o /tmp/spike_nvfp4 tools/spike_nvfp4_gpu.cu /tmp/fp4.o -lcudart
 */
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <ctime>
#include <vector>
#include <algorithm>

extern "C" void dot_row_nvfp4(const unsigned char *data, const float *x, long n_elems, float *out);
extern "C" void dot_row_nvfp4_fast(const unsigned char *data, const float *x, long n_elems, float *out);

#define NG 64        /* 64 elements per block */
#define NB_BYTES 36  /* 4 scale bytes + 32 code bytes */

__device__ int8_t d_kvalues[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

__device__ __forceinline__ float ue4m3_to_f32_dev(uint8_t x)
{
    if (x == 0 || x == 0x7F) return 0.0f;
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    float raw;
    if (exp == 0) {
        raw = (float)man / 512.0f;
    } else {
        const int e = exp - 7;
        const float base = 1.0f + (float)man / 8.0f;
        raw = (e >= 0) ? base * (float)(1u << e) : base / (float)(1u << -e);
    }
    return raw * 0.5f;
}

/* One warp per row; lane handles sub-block (lane + 32*it), i.e. 16 elements of that row. */
__global__ void nvfp4_dot_kernel(const uint8_t *__restrict__ W, const float *__restrict__ x,
                                 int n_rows, int n_in, float *__restrict__ y)
{
    __shared__ float sx[4096];
    for (int i = threadIdx.x; i < n_in && i < 4096; i += blockDim.x) sx[i] = x[i];
    __syncthreads();

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const int row = blockIdx.x * warps + warp;
    if (row >= n_rows) return;

    const int nb = (n_in + NG - 1) / NG;
    const int nsub = nb * 4;
    const uint8_t *rowp = W + (size_t)row * nb * NB_BYTES;
    float acc = 0.0f;

    for (int gi = lane; gi < nsub; gi += 32) {
        const int b = gi >> 2, s = gi & 3;
        const uint8_t *blk = rowp + (size_t)b * NB_BYTES;
        const float d = ue4m3_to_f32_dev(blk[s]);
        const uint8_t *codes = blk + 4 + s * 8;          /* 8 bytes = 16 codes */
        const int base = gi * 16;
        if (base >= n_in) break;
        float sum = 0.0f;
        for (int i = 0; i < 8; i++) {
            const int lo = codes[i] & 0x0f, hi = codes[i] >> 4;
            const int o0 = base + i, o1 = base + i + 8;
            if (o0 < n_in) sum += (float)d_kvalues[lo] * sx[o0];
            if (o1 < n_in) sum += (float)d_kvalues[hi] * sx[o1];
        }
        acc += d * sum;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = acc;
}

static void fill_rows(std::vector<uint8_t> &W, std::vector<float> &x, int n_rows, int n_in, uint32_t seed)
{
    uint32_t st = seed;
    auto rnd = [&]() { st = st * 1664525u + 1013904223u; return st >> 8; };
    const int nb = (n_in + NG - 1) / NG;
    W.assign((size_t)n_rows * nb * NB_BYTES, 0);
    for (int r = 0; r < n_rows; r++)
        for (int b = 0; b < nb; b++) {
            uint8_t *blk = W.data() + ((size_t)r * nb + b) * NB_BYTES;
            for (int s = 0; s < 4; s++) {
                uint8_t sc;
                do { sc = (uint8_t)(rnd() & 0xFF); } while (sc == 0x7F);   /* avoid the NaN sentinel */
                blk[s] = sc;
            }
            for (int i = 0; i < 32; i++) blk[4 + i] = (uint8_t)rnd();
        }
    x.resize(n_in);
    for (auto &v : x) v = (float)((int)(rnd() % 2001) - 1000) / 500.0f;
}

int main(void)
{
    int failures = 0, cases = 0;
    const int shapes[][2] = { {1152, 2304}, {64, 2304}, {1, 64}, {33, 2304 + 64} };
    for (auto &sh : shapes) {
        const int n_rows = sh[0], n_in = sh[1], nb = (n_in + NG - 1) / NG;
        std::vector<uint8_t> W; std::vector<float> x;
        fill_rows(W, x, n_rows, n_in, 2024u + n_rows);
        std::vector<float> yc(n_rows), yg(n_rows);
        for (int r = 0; r < n_rows; r++)
            dot_row_nvfp4(W.data() + (size_t)r * nb * NB_BYTES, x.data(), n_in, &yc[r]);

        uint8_t *dW; float *dx, *dy;
        cudaMalloc(&dW, W.size()); cudaMalloc(&dx, x.size() * sizeof(float)); cudaMalloc(&dy, n_rows * sizeof(float));
        cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);
        const int TPB = 256, warps = TPB / 32;
        nvfp4_dot_kernel<<<(n_rows + warps - 1) / warps, TPB>>>(dW, dx, n_rows, n_in, dy);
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
        const int nb = (n_in + NG - 1) / NG, n_rows = n_exp * rows_e;
        std::vector<uint8_t> W; std::vector<float> x, yc(n_rows), yg(n_rows);
        fill_rows(W, x, n_rows, n_in, 4321u);
        clock_t c0 = clock();
        for (int i = 0; i < reps; i++)
            for (int r = 0; r < n_rows; r++)
                dot_row_nvfp4(W.data() + (size_t)r * nb * NB_BYTES, x.data(), n_in, &yc[r]);
        const double cms = 1000.0 * (double)(clock() - c0) / CLOCKS_PER_SEC / reps;
        clock_t c1 = clock();
        for (int i = 0; i < reps; i++)
            for (int r = 0; r < n_rows; r++)
                dot_row_nvfp4_fast(W.data() + (size_t)r * nb * NB_BYTES, x.data(), n_in, &yg[r]);
        const double fms = 1000.0 * (double)(clock() - c1) / CLOCKS_PER_SEC / reps;

        uint8_t *dW; float *dx, *dy;
        cudaMalloc(&dW, W.size()); cudaMalloc(&dx, x.size() * sizeof(float)); cudaMalloc(&dy, n_rows * sizeof(float));
        cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);
        const int TPB = 256, warps = TPB / 32;
        nvfp4_dot_kernel<<<(n_rows + warps - 1) / warps, TPB>>>(dW, dx, n_rows, n_in, dy);
        cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { printf("  CUDA error: %s\n", cudaGetErrorString(e)); return 1; }
        cudaEvent_t a0, a1; cudaEventCreate(&a0); cudaEventCreate(&a1);
        cudaEventRecord(a0);
        for (int i = 0; i < reps; i++)
            nvfp4_dot_kernel<<<(n_rows + warps - 1) / warps, TPB>>>(dW, dx, n_rows, n_in, dy);
        cudaEventRecord(a1); cudaEventSynchronize(a1);
        float gms = 0; cudaEventElapsedTime(&gms, a0, a1); gms /= reps;
        cudaMemcpy(yg.data(), dy, n_rows * sizeof(float), cudaMemcpyDeviceToHost);
        double worst = 0, sc = 1e-30;
        for (int r = 0; r < n_rows; r++) { worst = std::max(worst, fabs((double)yc[r]-(double)yg[r])); sc = std::max(sc, fabs((double)yc[r])); }
        const double bytes = (double)n_rows * nb * NB_BYTES;
        printf("\n  per-layer (8 experts x 1152x2304, %.1f MB):\n", bytes / 1e6);
        printf("    CPU dot_row_nvfp4 (engine)  %8.3f ms %6.2f GB/s\n", cms, bytes / (cms * 1e6));
        printf("    CPU dot_row_nvfp4_fast      %8.3f ms %6.2f GB/s\n", fms, bytes / (fms * 1e6));
        printf("    GPU                         %8.3f ms %6.2f GB/s   %.2fx vs engine (%.2fx vs fast)   rel=%.1e %s\n",
               gms, bytes / (gms * 1e6), cms / gms, fms / gms, worst / sc, (worst / sc) < 5e-5 ? "OK" : "MISMATCH");
        printf("    -> 24-layer token: CPU %.1f ms vs GPU %.1f ms\n", 24 * cms, 24 * gms);
        cudaFree(dW); cudaFree(dx); cudaFree(dy);
    }

    printf("\nNVFP4 GPU vs CPU dot_row_nvfp4: %d/%d shapes matched\n", cases - failures, cases);
    if (failures) { printf("FAIL\n"); return 1; }
    printf("PASS\n");
    return 0;
}
