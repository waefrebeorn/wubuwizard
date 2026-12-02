/* q8_0 row quantiser for the KV cache - see src/wubu_kv_q8.c */
#ifndef WUBU_KV_Q8_H
#define WUBU_KV_Q8_H
#include <stddef.h>
size_t kvq8_quantize_row(const float *x, unsigned char *out, int n);
void   kvq8_dequantize_row(const unsigned char *in, float *x, int n);
/* Scalar reference for the vector path; the public entry dispatches to AVX2 when the host has it. Exposed so a test can
 * prove the two agree bit-for-bit instead of assuming it. */
void   kvq8_dequantize_row_ref(const unsigned char *in, float *x, int n);
/* Decode only [off, off+len) of a row; both multiples of 32. Used by the head-slice KV accessors. */
void   kvq8_dequantize_range(const unsigned char *row, float *x, int off, int len);
size_t kvq8_row_bytes(int n);
#endif
