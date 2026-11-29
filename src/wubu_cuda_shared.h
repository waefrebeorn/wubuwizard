#ifndef WUBU_CUDA_SHARED_H
#define WUBU_CUDA_SHARED_H

/* wubu_cuda_shared.h - the two device symbols and the one block type that more than one
 * device translation unit needs. Deliberately tiny: a CUDA split that needs rdc=true
 * changes codegen, so this header exists to be tried, not to be depended on. */

#include <cuda_runtime.h>
#include <stdint.h>

#define QK_K 256

#ifdef _WIN32
#define WUBU_EXPORT extern "C" __declspec(dllexport)
#else
#define WUBU_EXPORT extern "C" __attribute__((visibility("default")))
#endif

typedef struct { float d; int8_t qs[256]; int16_t bsums[16]; } c_q8_k;

__global__ void quantize_q8k_kernel(const float * __restrict__ x, c_q8_k * __restrict__ y,
                                    int K, int xrow_stride, int yrow_stride);
/* col_stride is int64_t in the definition: a wrong prototype here does not fail to
 * compile, it fails to LINK, and the hint it prints is the only thing that says why. */
__global__ void iq2s_matvec_v3_kernel(const uint8_t * __restrict__ w, const c_q8_k * __restrict__ q8,
                                      float * __restrict__ y, int64_t col_stride, int nblocks, int n_cols);

#endif
