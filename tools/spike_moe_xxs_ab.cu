/* A/B the production MoE kernel's table placement: __constant__ vs __device__.
 *
 * No oracle is needed here: both builds run the same arithmetic on the same values, only the memory
 * space of the lookup tables differs. What is being measured is the cost of divergent lookups into
 * constant memory, on the REAL kernel (moe_expert_kernel in src/gpu_moe_kernel.cu) rather than on
 * the IQ2_XS cousin that first showed it.
 *
 * Build twice, same harness:
 *   nvcc ... -o /tmp/ab_const  tools/spike_moe_xxs_ab.cu src/gpu_moe_kernel.cu
 *   nvcc ... -DWUBU_MOE_GRID_DEVICE -o /tmp/ab_device [same]
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <ctime>
#include <vector>

extern "C" {
void wubu_gpu_moe_init(void);
void wubu_gpu_moe_forward_experts(
    const float *x,
    const uint8_t *const *gate_q, const int64_t gate_bytes,
    const uint8_t *const *up_q, const int64_t up_bytes,
    const uint8_t *const *down_q, const int64_t down_bytes,
    int gate_type, int up_type, int down_type,
    const float *weights,
    float *output,
    cudaStream_t stream,
    uint8_t *d_gate_buf, uint8_t *d_up_buf, uint8_t *d_down_buf,
    float *d_x_buf,
    float *d_out_buf, float *d_weights_buf,
    bool use_gpu_ptrs);
}

/* The dims this kernel was built for (gpu_moe_kernel.cu defines them as macros). */
static const int D_MODEL = 2048, D_FF = 512;

/* IQ2_XXS: 256 elements per 66-byte block (f16 d + 4 x uint16 aux + 32 bytes qs). */
static const int IQ2_XXS = 16;

int main(void)
{
    cudaSetDevice(0);
    wubu_gpu_moe_init();
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { printf("init failed: %s\n", cudaGetErrorString(e)); return 1; }

    const int64_t n_gate = (int64_t)D_MODEL * D_FF;      /* 1,048,576 elements */
    const int64_t elems_per_blk = 256;
    const int64_t blk_bytes = 66;
    const int64_t gate_bytes = (n_gate / elems_per_blk) * blk_bytes;   /* 270,336 */
    const int64_t down_bytes = gate_bytes;

    std::vector<uint8_t> gate[8], up[8], down[8];
    const uint8_t *gp[8], *upp[8], *dp[8];
    uint32_t st = 424242u;
    auto rnd = [&]() { st = st * 1664525u + 1013904223u; return st >> 8; };
    for (int i = 0; i < 8; i++) {
        gate[i].assign(gate_bytes, 0); up[i].assign(gate_bytes, 0); down[i].assign(down_bytes, 0);
        for (auto *v : {&gate[i], &up[i], &down[i]})
            for (auto &b : *v) b = (uint8_t)rnd();
        /* plausible f16 block scales so the arithmetic is not all-denormal */
        for (size_t off = 0; off + 2 <= (size_t)gate_bytes; off += blk_bytes) {
            uint16_t bits = (uint16_t)(0x0800 | (rnd() & 0x0FFF));
            memcpy(gate[i].data() + off, &bits, 2);
            memcpy(up[i].data() + off, &bits, 2);
            memcpy(down[i].data() + off, &bits, 2);
        }
        gp[i] = gate[i].data(); upp[i] = up[i].data(); dp[i] = down[i].data();
    }

    std::vector<float> x(D_MODEL), out((size_t)8 * D_MODEL);
    for (auto &v : x) v = (float)((int)(rnd() % 2001) - 1000) / 500.0f;
    float weights[8] = {0.15f, 0.14f, 0.13f, 0.12f, 0.12f, 0.11f, 0.11f, 0.12f};

    uint8_t *d_gate, *d_up, *d_down; float *d_x, *d_out, *d_wgt;
    cudaMalloc(&d_gate, gate_bytes); cudaMalloc(&d_up, gate_bytes); cudaMalloc(&d_down, down_bytes);
    cudaMalloc(&d_x, D_MODEL * sizeof(float)); cudaMalloc(&d_out, (size_t)8 * D_MODEL * sizeof(float));
    cudaMalloc(&d_wgt, 8 * sizeof(float));

    const int reps = 200;
    /* warm-up: first call allocates/pages everything */
    wubu_gpu_moe_forward_experts(x.data(), gp, gate_bytes, upp, gate_bytes, dp, down_bytes,
                                 IQ2_XXS, IQ2_XXS, IQ2_XXS, weights, out.data(), 0,
                                 d_gate, d_up, d_down, d_x, d_out, d_wgt, false);
    e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { printf("warmup failed: %s\n", cudaGetErrorString(e)); return 1; }

    cudaEvent_t a0, a1; cudaEventCreate(&a0); cudaEventCreate(&a1);
    cudaEventRecord(a0);
    for (int i = 0; i < reps; i++)
        wubu_gpu_moe_forward_experts(x.data(), gp, gate_bytes, upp, gate_bytes, dp, down_bytes,
                                     IQ2_XXS, IQ2_XXS, IQ2_XXS, weights, out.data(), 0,
                                     d_gate, d_up, d_down, d_x, d_out, d_wgt, false);
    cudaEventRecord(a1); cudaEventSynchronize(a1);
    float ms = 0; cudaEventElapsedTime(&ms, a0, a1);
    ms /= reps;

    /* 8 experts, each gate+up+down over 1,048,576 elements */
    const double bytes = 8.0 * 3.0 * (double)gate_bytes;
    double sum = 0; for (float v : out) sum += fabsf(v);
    printf("  MoE 8 experts, %dx%d: %.3f ms/call  %.1f GB/s  (checksum %.6e)\n",
           D_MODEL, D_FF, ms, bytes / (ms * 1e6), sum);

    cudaFree(d_gate); cudaFree(d_up); cudaFree(d_down); cudaFree(d_x); cudaFree(d_out); cudaFree(d_wgt);
    return 0;
}
