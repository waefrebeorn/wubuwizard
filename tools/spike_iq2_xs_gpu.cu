/* Spike: IQ2_XS dot product on GPU, gated against the CPU oracle dot_row_iq2_xs.
 *
 * Second format after Q2_0. IQ2_XS is 6 expert tensors / 1.098 GiB in this model, and unlike Q2_0
 * it is grid-and-sign coded: a 74-byte block holds f16 d, 32 uint16 code words (low 9 bits = grid
 * index, top 7 = sign pattern) and 8 packed 4-bit scales, covering 256 elements in 8 groups of 32.
 *
 * Kernel shape: one WARP per output row, LANE PER 32-ELEMENT GROUP. A warp's lanes therefore walk
 * contiguous code words of the same row (lane g reads qs[4g..4g+3] = 8 contiguous bytes), and each
 * lane's 32-element dot is one shuffle-reduced partial.
 *
 * Build:
 *   gcc -O2 -mavx2 -mfma -c src/gguf_reader.c -o /tmp/ggufr.o -Iinclude -Isrc
 *   nvcc -std=c++17 -O3 -arch=compute_80 -code=compute_80 -Iinclude -Isrc \
 *        -o /tmp/spike_iq2_xs tools/spike_iq2_xs_gpu.cu /tmp/ggufr.o -lcudart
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

extern "C" void dot_row_iq2_xs(const uint8_t *data, const float *x, int64_t n_elems, float *out);

#define QK_K 256
#define XS_BLK 74

static const uint64_t h_iq2xs_grid[512] = {
#include "iq2xs_grid.inc"
};
static const uint8_t h_ksigns[128] = {
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};

/* NOT __constant__: every lane indexes a different grid entry, and constant memory serialises on
 * divergent addresses (it only broadcasts when all lanes read the same word). 4 KB of grid + 128 B of
 * signs live in global memory and stay resident in L1/L2 instead. */
__device__ uint64_t d_grid[512];
__constant__ uint8_t  d_ksigns[128];

/* One warp per row; lane handles 32-element group (lane + 32*it) of that row. */
__global__ void iq2_xs_dot_kernel(const uint8_t *__restrict__ W, const float *__restrict__ x,
                                  int n_rows, int n_in, float *__restrict__ y)
{
    __shared__ float sx[4096];
    for (int i = threadIdx.x; i < n_in && i < 4096; i += blockDim.x) sx[i] = x[i];
    __syncthreads();

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    const int row = blockIdx.x * warps + warp;
    if (row >= n_rows) return;

    const int nb = (n_in + QK_K - 1) / QK_K;
    const int ngroups = nb * 8;                      /* 8 groups of 32 per 256-element block */
    const uint8_t *rowp = W + (size_t)row * nb * XS_BLK;
    float acc = 0.0f;

    for (int gi = lane; gi < ngroups; gi += 32) {
        const int b = gi >> 3, g = gi & 7;
        const uint8_t *blk = rowp + (size_t)b * XS_BLK;
        __half dh; memcpy(&dh, blk, 2);
        const float d = __half2float(dh);
        const uint16_t *qs = (const uint16_t *)(blk + 2);
        const uint8_t *scales = blk + 2 + 64;
        /* scales[g] packs BOTH nibbles for this group: low for the first two 8-value
         * sub-blocks, high for the last two (ggml's layout, not one nibble per group). */
        const float db0 = d * (0.5f + (float)(scales[g] & 0xf)) * 0.25f;
        const float db1 = d * (0.5f + (float)(scales[g] >> 4)) * 0.25f;
        const int base = gi * 32;
        float s = 0.0f;
        for (int l = 0; l < 4; l++) {
            const uint16_t q = qs[4 * g + l];
            const uint8_t *grid = (const uint8_t *)(&d_grid[q & 511]);
            const uint8_t signs = d_ksigns[q >> 9];
            const float db = (l < 2) ? db0 : db1;
            const int off = base + l * 8;
            if (off >= n_in) break;
            const int lim = (off + 8 <= n_in) ? 8 : (n_in - off);
            for (int j = 0; j < lim; j++)
                s += db * (float)grid[j] * (((signs >> j) & 1) ? -1.0f : 1.0f) * sx[off + j];
        }
        acc += s;
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = acc;
}

static void fill_rows(std::vector<uint8_t> &W, std::vector<float> &x, int n_rows, int n_in, uint32_t seed)
{
    uint32_t st = seed;
    auto rnd = [&]() { st = st * 1664525u + 1013904223u; return st >> 8; };
    const int nb = (n_in + QK_K - 1) / QK_K;
    W.assign((size_t)n_rows * nb * XS_BLK, 0);
    for (int r = 0; r < n_rows; r++)
        for (int b = 0; b < nb; b++) {
            uint8_t *blk = W.data() + ((size_t)r * nb + b) * XS_BLK;
            uint16_t bits = (uint16_t)(0x0800 | (rnd() & 0x0FFF));    /* plausible f16 scale */
            memcpy(blk, &bits, 2);
            for (int i = 0; i < 32; i++) {                            /* legal code words */
                uint16_t q = (uint16_t)(rnd() & 511);                 /* 9-bit grid index */
                q |= (uint16_t)((rnd() & 127) << 9);                  /* 7-bit sign pattern */
                memcpy(blk + 2 + i * 2, &q, 2);
            }
            for (int i = 0; i < 8; i++) blk[66 + i] = (uint8_t)rnd(); /* packed 4-bit scales */
        }
    x.resize(n_in);
    for (auto &v : x) v = (float)((int)(rnd() % 2001) - 1000) / 500.0f;
}

int main(void)
{
    cudaMemcpyToSymbol(d_grid, h_iq2xs_grid, sizeof(h_iq2xs_grid));
    cudaMemcpyToSymbol(d_ksigns, h_ksigns, sizeof(h_ksigns));

    int failures = 0, cases = 0;
    /* n_in must be a multiple of QK_K: the ggml format has no partial blocks, and the CPU oracle
     * reads a full block past the end when handed one, so such a case tests nothing. */
    const int shapes[][2] = { {1152, 2304}, {64, 2304}, {1, 256}, {33, 2560} };
    for (auto &sh : shapes) {
        const int n_rows = sh[0], n_in = sh[1], nb = (n_in + QK_K - 1) / QK_K;
        std::vector<uint8_t> W; std::vector<float> x;
        fill_rows(W, x, n_rows, n_in, 555u + n_rows);
        std::vector<float> yc(n_rows), yg(n_rows);
        for (int r = 0; r < n_rows; r++)
            dot_row_iq2_xs(W.data() + (size_t)r * nb * XS_BLK, x.data(), n_in, &yc[r]);

        uint8_t *dW; float *dx, *dy;
        cudaMalloc(&dW, W.size()); cudaMalloc(&dx, x.size() * sizeof(float)); cudaMalloc(&dy, n_rows * sizeof(float));
        cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);
        const int TPB = 256, warps = TPB / 32;
        iq2_xs_dot_kernel<<<(n_rows + warps - 1) / warps, TPB>>>(dW, dx, n_rows, n_in, dy);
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

    /* Throughput at the real per-layer shape: 8 experts x 2304 x 1152. */
    {
        const int n_exp = 8, rows_e = 1152, n_in = 2304, reps = 10;   /* the real orientation: 1152x2304 per expert */
        const int nb = (n_in + QK_K - 1) / QK_K, n_rows = n_exp * rows_e;
        std::vector<uint8_t> W; std::vector<float> x, yc(n_rows), yg(n_rows);
        fill_rows(W, x, n_rows, n_in, 777u);
        clock_t c0 = clock();
        for (int i = 0; i < reps; i++)
            for (int r = 0; r < n_rows; r++)
                dot_row_iq2_xs(W.data() + (size_t)r * nb * XS_BLK, x.data(), n_in, &yc[r]);
        const double cms = 1000.0 * (double)(clock() - c0) / CLOCKS_PER_SEC / reps;

        uint8_t *dW; float *dx, *dy;
        cudaMalloc(&dW, W.size()); cudaMalloc(&dx, x.size() * sizeof(float)); cudaMalloc(&dy, n_rows * sizeof(float));
        cudaMemcpy(dW, W.data(), W.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);
        const int TPB = 256, warps = TPB / 32;
        iq2_xs_dot_kernel<<<(n_rows + warps - 1) / warps, TPB>>>(dW, dx, n_rows, n_in, dy);
        cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess) { printf("  CUDA error: %s\n", cudaGetErrorString(e)); return 1; }
        cudaEvent_t a0, a1; cudaEventCreate(&a0); cudaEventCreate(&a1);
        cudaEventRecord(a0);
        for (int i = 0; i < reps; i++)
            iq2_xs_dot_kernel<<<(n_rows + warps - 1) / warps, TPB>>>(dW, dx, n_rows, n_in, dy);
        cudaEventRecord(a1); cudaEventSynchronize(a1);
        float gms = 0; cudaEventElapsedTime(&gms, a0, a1); gms /= reps;
        cudaMemcpy(yg.data(), dy, n_rows * sizeof(float), cudaMemcpyDeviceToHost);
        double worst = 0, sc = 1e-30;
        for (int r = 0; r < n_rows; r++) { worst = std::max(worst, fabs((double)yc[r]-(double)yg[r])); sc = std::max(sc, fabs((double)yc[r])); }
        const double bytes = (double)n_rows * nb * XS_BLK;
        printf("\n  per-layer (8 experts x 2304x1152, %.1f MB):\n", bytes / 1e6);
        printf("    CPU  %7.3f ms  %6.2f GB/s\n", cms, bytes / (cms * 1e6));
        printf("    GPU  %7.3f ms  %6.2f GB/s   %.2fx   rel=%.1e %s\n",
               gms, bytes / (gms * 1e6), cms / gms, worst / sc, (worst / sc) < 5e-5 ? "OK" : "MISMATCH");
        printf("    -> 24-layer token: CPU %.1f ms vs GPU %.1f ms\n", 24 * cms, 24 * gms);
        cudaFree(dW); cudaFree(dx); cudaFree(dy);
    }

    printf("\nIQ2_XS GPU vs CPU dot_row_iq2_xs: %d/%d shapes matched\n", cases - failures, cases);
    if (failures) { printf("FAIL\n"); return 1; }
    printf("PASS\n");
    return 0;
}
