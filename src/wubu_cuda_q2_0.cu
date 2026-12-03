/* Q2_0 (ggml type 42) on the card -- the largest resident tensor type in this model (1.62 GB over 17 tensors) and the
 * MoE down projection that every earlier GPU lane left on the CPU.
 *
 * Format, from src/wubu_dequant_fp4.c:dequantize_row_q2_0 (the CPU truth this must match):
 *   18-byte block = fp16 d + 16 bytes of 2-bit codes, 64 values, value[j] = ((qs[j>>2] >> ((j&3)*2)) & 3) - 1) * d
 * so a block's contribution is d * sum_j (code_j - 1) * x_j  -- the scale factors out of the inner loop.
 *
 * Weights are uploaded once and cached by a stable ident (the tensor file offset), so decode pays a kernel launch and two
 * small activation transfers, never a weight upload.
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mutex>

#define Q2_0_BLK 18
#define Q2_0_NE 64

/* ident is stored and compared, not just hashed: the first version keyed on (ident % Q2_SLOTS) and checked only the byte
 * count, so any collision returned a DIFFERENT expert's weights with no error. In the engine that showed up as correct
 * reach (130 lane=5 submissions) and wrong tokens (IDS 7570 at position 3 against 220). */
typedef struct { unsigned char *d; size_t bytes; long long ident; } q2slot;

#define Q2_SLOTS 4096
static q2slot g_slots[Q2_SLOTS];
static std::mutex g_mtx;

/* One thread per output row. Two things make this fast enough to matter:
 *  - a block is exactly 16 bytes of codes, so one uint4 load fetches all 64 of them (4 x uint32 = 64 x 2-bit codes);
 *  - x is shared by every row, so the float4 reads are broadcast and stay in L1/L2.
 * The earlier warp-per-row version measured 31.4 G weights/s against 121.86 for the IQ1_S kernel, because it did a shift
 * per element and a scalar x read per element. */
__device__ __forceinline__ float q2_0_row_dot(const unsigned char *row, int nb, const float *x, int n)
{
    float acc = 0.0f;
    const float lut[4] = { -1.0f, 0.0f, 1.0f, 2.0f };
    for (int b = 0; b < nb; ++b) {
        const unsigned char *blk = row + (size_t) b * Q2_0_BLK;
        const unsigned short db = (unsigned short) (blk[0] | (blk[1] << 8));
        const __half dh = *reinterpret_cast<const __half *>(&db);
        /* NOT a uint4 load: blocks are 18 bytes apart, so blk+2 is never 16-byte aligned and a vector load faults
         * (measured: the D2H copy returned rc=-6 because the kernel aborted with a misaligned address). Assembled
         * byte-wise instead; the compiler folds these into 4 LDS/LDG.32 reads. */
        const unsigned char *cp = blk + 2;
        uint32_t w[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const unsigned char *p = cp + k * 4;
            w[k] = (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
        }
        const int base = b * Q2_0_NE;
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int idx = base + k * 16 + g * 4;
                if (idx >= n) break;
                const float4 xv = *reinterpret_cast<const float4 *>(x + idx);
                const uint32_t word = w[k];
                const unsigned sh = (unsigned) (g * 8);
                s += lut[(word >> sh) & 3] * xv.x;
                s += lut[(word >> (sh + 2)) & 3] * xv.y;
                s += lut[(word >> (sh + 4)) & 3] * xv.z;
                s += lut[(word >> (sh + 6)) & 3] * xv.w;
            }
        }
        acc += __half2float(dh) * s;
    }
    return acc;
}

/* 35 registers measured with ptxas put this at 7 of the 8 thread-blocks an SM can hold (256 threads, 64K regs). The
 * launch bound asks ptxas for 32 so eight fit; the compiler spilled nothing at 35, so it is trading an unused register for
 * a block of occupancy rather than pushing values to local memory.
 * (Reference for the reasoning: CUDA C++ Best Practices Guide, "Occupancy" and register usage; and ptxas -v is the only
 * source of the actual number, which is why it is quoted here rather than assumed.) */
__global__ void __launch_bounds__(256, 8) q2_0_gemv_kernel(const unsigned char *W, int nb, const float *x, float *y, int n_rows, int n_in)
{
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_rows) return;
    y[r] = q2_0_row_dot(W + (size_t) r * (size_t) nb * Q2_0_BLK, nb, x, n_in);
}

static int q2_slot_get(long long ident, const void *h_w, size_t bytes)
{
    std::lock_guard<std::mutex> g(g_mtx);
    const int s = (int) (((unsigned long long) ident) % Q2_SLOTS);
    q2slot &sl = g_slots[s];
    if (sl.d && sl.bytes == bytes && sl.ident == ident) return s;
    if (sl.d) { cudaFree(sl.d); sl.d = NULL; sl.bytes = 0; sl.ident = 0; }
    if (cudaMalloc(&sl.d, bytes) != cudaSuccess) return -1;
    if (cudaMemcpy(sl.d, h_w, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(sl.d); sl.d = NULL; sl.bytes = 0; return -1;
    }
    sl.bytes = bytes;
    sl.ident = ident;
    return s;
}

/* Resident entry: weights cached on the card, activation in, rows out. Returns 0 on success. */
extern "C" int wubu_cuda_resident_q2_0_matvec(long long ident, const void *h_w, unsigned long long wbytes,
                                              const float *x, int K, float *y, int n_rows)
{
    if (!h_w || !x || !y || K <= 0 || n_rows <= 0 || (K % Q2_0_NE) != 0) return -2;
    const size_t need = (size_t) (K / Q2_0_NE) * Q2_0_BLK * (size_t) n_rows;
    if (wbytes && wbytes != need) return -3;

    float *d_x = NULL, *d_y = NULL;
    if (cudaMalloc(&d_x, (size_t) K * sizeof(float)) != cudaSuccess) return -4;
    if (cudaMalloc(&d_y, (size_t) n_rows * sizeof(float)) != cudaSuccess) { cudaFree(d_x); return -4; }
    if (cudaMemcpy(d_x, x, (size_t) K * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_x); cudaFree(d_y); return -4;
    }

    const int s = q2_slot_get(ident, h_w, need);
    if (s < 0) { cudaFree(d_x); cudaFree(d_y); return -5; }

    const int nb = K / Q2_0_NE;
    const int tpb = 256;
    q2_0_gemv_kernel<<<(n_rows + tpb - 1) / tpb, tpb>>>(g_slots[s].d, nb, d_x, d_y, n_rows, K);
    const cudaError_t le = cudaGetLastError();
    if (le != cudaSuccess) { cudaFree(d_x); cudaFree(d_y); return -9; }
    if (cudaMemcpy(y, d_y, (size_t) n_rows * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaFree(d_x); cudaFree(d_y); return -6;
    }
    cudaFree(d_x); cudaFree(d_y);
    return 0;
}

/* Device-pointer entry for a batched lane that already gathered slabs on the card. 0 = ok. */
extern "C" int wubu_cuda_matvec_q2_0_dev(const void *d_W, const float *d_x, float *d_y, int K, int n_rows)
{
    if (!d_W || !d_x || !d_y || K <= 0 || n_rows <= 0 || (K % Q2_0_NE) != 0) return -2;
    const int nb = K / Q2_0_NE, tpb = 256;
    q2_0_gemv_kernel<<<(n_rows + tpb - 1) / tpb, tpb>>>((const unsigned char *) d_W, nb, d_x, d_y, n_rows, K);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -9;
}

/* Group entry: the layer's experts in one submission, one synchronisation. Per-expert calls inside an OpenMP region each
 * pay a launch, a sync and a mutex, which is the pattern that has lost every time in this engine; a layer's experts do not
 * need to be independent round trips. Weights are resident by ident, so after the first token this crosses only activations. */
extern "C" int wubu_cuda_resident_q2_0_group(const long long *idents, const void *const *h_w, int n_exp,
                                             unsigned long long wbytes_each, const float *h_act, int act_stride,
                                             float *h_y, int K, int n_rows, int y_stride)
{
    if (!idents || !h_w || !h_act || !h_y || n_exp <= 0 || n_exp > 64 || K <= 0 || n_rows <= 0) return -2;
    if ((K % Q2_0_NE) != 0) return -2;
    const size_t need = (size_t) (K / Q2_0_NE) * Q2_0_BLK * (size_t) n_rows;
    if (wbytes_each && wbytes_each != need) return -3;

    float *d_x = NULL, *d_y = NULL;
    if (cudaMalloc(&d_x, (size_t) n_exp * (size_t) K * sizeof(float)) != cudaSuccess) return -4;
    if (cudaMalloc(&d_y, (size_t) n_exp * (size_t) n_rows * sizeof(float)) != cudaSuccess) { cudaFree(d_x); return -4; }
    if (cudaMemcpy2D(d_x, (size_t) K * sizeof(float), h_act, (size_t) act_stride * sizeof(float),
                     (size_t) K * sizeof(float), (size_t) n_exp, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_x); cudaFree(d_y); return -4;
    }

    const int nb = K / Q2_0_NE, tpb = 256;
    for (int e = 0; e < n_exp; ++e) {
        const int sl = q2_slot_get(idents[e], h_w[e], need);
        if (sl < 0) { cudaFree(d_x); cudaFree(d_y); return -5; }
        q2_0_gemv_kernel<<<(n_rows + tpb - 1) / tpb, tpb>>>(g_slots[sl].d, nb, d_x + (size_t) e * K,
                                                            d_y + (size_t) e * n_rows, n_rows, K);
        const cudaError_t le = cudaGetLastError();
        if (le != cudaSuccess) { cudaFree(d_x); cudaFree(d_y); return -9; }
    }
    if (cudaDeviceSynchronize() != cudaSuccess) { cudaFree(d_x); cudaFree(d_y); return -9; }
    if (cudaMemcpy2D(h_y, (size_t) y_stride * sizeof(float), d_y, (size_t) n_rows * sizeof(float),
                     (size_t) n_rows * sizeof(float), (size_t) n_exp, cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaFree(d_x); cudaFree(d_y); return -6;
    }
    cudaFree(d_x); cudaFree(d_y);
    return 0;
}
