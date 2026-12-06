#ifndef WUBU_CUDA_SHARED_H
#define WUBU_CUDA_SHARED_H

/* wubu_cuda_shared.h — the device surface that more than one device TU needs.
 *
 * Deliberately small: one block type, the export macro, and the prototypes of the kernels
 * and host wrappers that are defined in one translation unit and launched from another.
 * Anything used inside a single TU stays inside that TU.
 *
 * The rule this header exists to carry: a prototype here must match its definition
 * character for character. A mismatch does not fail to compile — nvcc accepts the
 * declaration and MSVC fails at link with "unresolved external symbol" plus a hint that
 * shows the two mangled names. That cost one build cycle on this split
 * (iq2s_matvec_v3_kernel: int col_stride here, int64_t in the definition).
 */

#include <cuda_runtime.h>
#include <stdint.h>

#include "wubu_quant_geom.h"
#define QK_K WUBU_QK_K   /* literal owned by wubu_quant_geom.h */

#ifdef _WIN32
#define WUBU_EXPORT extern "C" __declspec(dllexport)
#else
#define WUBU_EXPORT extern "C" __attribute__((visibility("default")))
#endif

typedef struct { float d; int8_t qs[256]; int16_t bsums[16]; } c_q8_k;

/* ---- kernels defined in the kernel TU, launched from elsewhere ---- */

__global__ void quantize_q8k_kernel(const float * __restrict__ x, c_q8_k * __restrict__ y,
                                    int K, int xrow_stride, int yrow_stride);

__global__ void iq2s_matvec_v3_kernel(const uint8_t * __restrict__ w, const c_q8_k * __restrict__ q8,
                                      float * __restrict__ y, int64_t col_stride, int nblocks, int n_cols);

__global__ void gelu_mul_kernel(const float * __restrict__ g, float * __restrict__ u, int n);

__global__ void rms_norm_row_kernel(const float * __restrict__ x, const float * __restrict__ w,
                                    float * __restrict__ out, int n, float eps, int has_w);

__global__ void residual_add_kernel(float * __restrict__ x, const float * __restrict__ y, int n);

__global__ void rope_kernel(float * __restrict__ q, float * __restrict__ k,
                            float pos, int d_head, int q_stride, int k_stride,
                            int n_rot, float theta_scale, const float * __restrict__ freqs,
                            int n_q_heads, int n_k_heads);

__global__ void kv_append_kernel(float * __restrict__ kc, float * __restrict__ vc,
                                 const float * __restrict__ ksrc, const float * __restrict__ vsrc,
                                 int pos, int kvd);

__global__ void attn_decode_kernel(const float * __restrict__ q,
                                   const float * __restrict__ kc,
                                   const float * __restrict__ vc,
                                   float * __restrict__ out,
                                   int n_heads, int n_kv_heads, int hd,
                                   int kv_start, int kv_len, int kvd);

/* ---- host wrappers defined in the attention-ops TU ---- */

WUBU_EXPORT int wubu_cuda_attn_dev(const float *d_q, const float *d_kc, const float *d_vc,
                                   float *d_out, int n_heads, int n_kv_heads, int hd,
                                   int kv_start, int kv_len, int kvd);

#endif /* WUBU_CUDA_SHARED_H */
