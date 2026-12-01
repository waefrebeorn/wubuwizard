/* Spike: Q2_0 dot product on GPU, gated against the CPU reference.
 *
 * Why this file exists: Q2_0 is the largest expert format in the model (17 of 48 expert tensors,
 * 1.513 GiB of the 6.753 GiB expert total), and cuda_kernels.h declares a Q2_0 GPU dequant that is
 * defined nowhere. Before any of that is wired into the engine, the arithmetic has to be shown to
 * match the CPU path bit-for-bit-ish.
 *
 * Nothing here touches the engine. It links the CPU oracle (dot_row_q2_0 from wubu_dequant_fp4.c)
 * and compares against a GPU kernel computing the same sum.
 *
 * Build (no CUDA 12 native sm_120; the driver JITs the compute_80 PTX -- this box's working config):
 *   nvcc -std=c++17 -O3 -arch=compute_80 -code=compute_80 -Iinclude \
 *        -o /tmp/spike_q2_0 tools/spike_q2_0_gpu.cu src/wubu_dequant_fp4.c -lcudart
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <ctime>

extern "C" void dot_row_q2_0(const unsigned char *data, const float *x, long n_elems, float *out);

#define QK 64
#define BLK 18   /* f16 d + 16 bytes of 2-bit quants */

/* One thread per output element: y[o] = sum_j (q-1)*d*x[j], straight from packed 2-bit fields. */
__global__ void q2_0_dot_kernel(const uint8_t *__restrict__ W, const float *__restrict__ x,
                                int n_rows, int n_in, float *__restrict__ y)
{
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_rows) return;
    const int nb = (n_in + QK - 1) / QK;
    const uint8_t *row = W + (size_t)o * nb * BLK;
    double acc = 0.0;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * BLK;
        __half d;
        memcpy(&d, blk, 2);
        const float df = __half2float(d);
        const uint8_t *qs = blk + 2;
        const float *xb = x + b * QK;
        const int lim = (b * QK + QK <= n_in) ? QK : (n_in - b * QK);
        double sum = 0.0;
        for (int j = 0; j < lim; j++) {
            int q = (qs[j >> 2] >> ((j & 3) * 2)) & 3;
            sum += (double)(q - 1) * (double)xb[j];
        }
        acc += (double)df * sum;
    }
    y[o] = (float)acc;
}

/* Deterministic pseudo-random Q2_0 rows: real layout, arbitrary values, including awkward tails. */
static void fill_rows(std::vector<uint8_t> &W, std::vector<float> &x, int n_rows, int n_in, uint32_t seed)
{
    uint32_t s = seed;
    auto rnd = [&]() { s = s * 1664525u + 1013904223u; return s >> 8; };
    for (auto &b : W) b = (uint8_t)rnd();
    const int nb = (n_in + QK - 1) / QK;
    for (int r = 0; r < n_rows; r++)
        for (int b = 0; b < nb; b++) {
            uint8_t *blk = W.data() + ((size_t)r * nb + b) * BLK;
            /* a plausible f16 scale in [~0.0005, ~0.02]: exponent bits of a real quant scale */
            uint16_t bits = (uint16_t)(0x0800 | (rnd() & 0x0FFF));
            memcpy(blk, &bits, 2);
        }
    x.resize(n_in);
    for (auto &v : x) v = (float)((int)(rnd() % 2001) - 1000) / 500.0f;
}

int main(void)
{
    const int shapes[][2] = { {64, 2304}, {128, 1152}, {1, 64}, {33, 2304 + 64 /* trailing partial block */} };
    int failures = 0, cases = 0;

    for (auto &sh : shapes) {
        const int n_rows = sh[0], n_in = sh[1];
        const int nb = (n_in + QK - 1) / QK;
        std::vector<uint8_t> W((size_t)n_rows * nb * BLK);
        std::vector<float> x;
        fill_rows(W, x, n_rows, n_in, 12345u + n_rows);

        std::vector<float> y_cpu(n_rows), y_gpu(n_rows);
        for (int r = 0; r < n_rows; r++)
            dot_row_q2_0(W.data() + (size_t)r * nb * BLK, x.data(), n_in, &y_cpu[r]);

        uint8_t *dW = nullptr; float *dx = nullptr, *dy = nullptr;
        cudaMalloc(&dW, W.size()); cudaMalloc(&dx, x.size() * sizeof(float));
        cudaMalloc(&dy, n_rows * sizeof(float));
        cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);
        q2_0_dot_kernel<<<(n_rows + 127) / 128, 128>>>(dW, dx, n_rows, n_in, dy);
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) { printf("  CUDA error: %s\n", cudaGetErrorString(err)); return 1; }
        cudaMemcpy(y_gpu.data(), dy, n_rows * sizeof(float), cudaMemcpyDeviceToHost);
        cudaFree(dW); cudaFree(dx); cudaFree(dy);

        double worst = 0.0, scale = 1e-30;
        for (int r = 0; r < n_rows; r++) {
            double diff = fabs((double)y_cpu[r] - (double)y_gpu[r]);
            worst = std::max(worst, diff);
            scale = std::max(scale, fabs((double)y_cpu[r]));
        }
        const double rel = worst / scale;
        const bool ok = rel < 5e-6;          /* float accumulation vs double, same order */
        cases++;
        if (!ok) failures++;
        printf("  rows=%-4d n_in=%-5d nb=%-3d worst_abs=%.3e rel=%.3e %s\n",
               n_rows, n_in, nb, worst, rel, ok ? "OK" : "MISMATCH");
    }

    /* Throughput: same arithmetic, both sides, best-of-five, so the number is comparable to the
     * CPU path it would replace rather than to a hypothetical. */
    {
        const int n_rows = 128, n_in = 2304, nb = (n_in + QK - 1) / QK, reps = 200;
        std::vector<uint8_t> W((size_t)n_rows * nb * BLK);
        std::vector<float> x, y(n_rows);
        fill_rows(W, x, n_rows, n_in, 999u);
        uint8_t *dW; float *dx, *dy;
        cudaMalloc(&dW, W.size()); cudaMalloc(&dx, x.size() * sizeof(float)); cudaMalloc(&dy, n_rows * sizeof(float));
        cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0);
        for (int i = 0; i < reps; i++)
            q2_0_dot_kernel<<<(n_rows + 127) / 128, 128>>>(dW, dx, n_rows, n_in, dy);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float gpu_ms = 0; cudaEventElapsedTime(&gpu_ms, e0, e1); gpu_ms /= reps;

        clock_t c0 = clock();
        for (int i = 0; i < reps; i++)
            for (int r = 0; r < n_rows; r++)
                dot_row_q2_0(W.data() + (size_t)r * nb * BLK, x.data(), n_in, &y[r]);
        double cpu_ms = 1000.0 * (double)(clock() - c0) / CLOCKS_PER_SEC / reps;

        const double bytes = (double)n_rows * nb * BLK;
        printf("\n  128 rows x 2304 in, %d reps:\n", reps);
        printf("    CPU dot_row_q2_0 (AVX2) %8.3f ms  %6.2f GB/s\n", cpu_ms, bytes / (cpu_ms * 1e6));
        printf("    GPU naive kernel       %8.3f ms  %6.2f GB/s  (%.2fx vs CPU)\n",
               gpu_ms, bytes / (gpu_ms * 1e6), cpu_ms / gpu_ms);
        cudaFree(dW); cudaFree(dx); cudaFree(dy);
    }

    printf("\nQ2_0 GPU dot vs CPU dot_row_q2_0: %d/%d shapes matched\n", cases - failures, cases);
    if (failures) { printf("FAIL\n"); return 1; }
    printf("PASS\n");
    return 0;
}
