/* wubu_k_repack.h -- K-quant (Q4_K/Q5_K/Q6_K) rows into the affine int8 form the Vulkan int8 GEMV can serve.
 * See wubu_k_repack.c for the layouts (taken from llama.cpp's Vulkan dequant shaders) and the affine identity. */
#ifndef WUBU_K_REPACK_H
#define WUBU_K_REPACK_H

#include <stddef.h>
#include <stdint.h>

/* Repack one row of `n_in` values (multiple of 256) of quant type ty (12/13/14).
 * q must hold n_in bytes; ab must hold (n_in/16)*2 floats. Returns n_in, or 0 for an unsupported type/shape. */
size_t wubu_k_repack(const uint8_t *row, int ty, int n_in, int8_t *q, float *ab);

/* sum over each 16-value half: n_in/16 floats. Do this once per activation, not per row. */
void wubu_k_sumx(const float *x, int n_in, float *sumx);

/* The affine dot, identical in form to the shader: sum_sub a*sum(q*x) + b*sum(x). */
float wubu_k_affine_dot(const int8_t *q, const float *ab, const float *x, const float *sumx, int n_in);

#endif
