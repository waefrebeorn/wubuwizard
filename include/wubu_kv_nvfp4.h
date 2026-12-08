/* wubu_kv_nvfp4.h -- NVFP4 KV cache quantization (G17), own C11 implementation.
 *
 * Format per NVIDIA NVFP4 recipe (Transformer Engine / cuDNN docs, cited in
 * GAP-REGISTER): E2M1 elements (1s/2e/1m, magnitudes {0,.5,1,1.5,2,3,4,6}),
 * one E4M3 block scale per 16 elements, one FP32 global scale per tensor.
 *   sf_block = e4m3(amax_block * gs * (1/6))     (nearest-even, saturate 448)
 *   code     = e2m1(x * min(1/(sf*(1/gs)), FLT_MAX))  (nearest-even, saturate +-6)
 *   x ~= code * sf * (1/gs)
 * Row layout (ours, linear): [packed E2M1 codes (k/2 bytes, low nibble =
 * even element)] [E4M3 scales (k/16 bytes)]. k must be a multiple of 16.
 */
#ifndef WUBU_KV_NVFP4_H
#define WUBU_KV_NVFP4_H

#include <stddef.h>
#include <stdint.h>

/* Bytes per encoded row: k/2 code bytes + k/16 scale bytes. 0 if k invalid. */
size_t wubu_kv_nvfp4_row_bytes(int k);

/* Pick a global scale so the largest block scale saturates at E4M3 max (448):
 * gs = 2688 / amax_tensor (0 tensor -> 1.0). x holds n_rows rows of k. */
float wubu_kv_nvfp4_pick_gs(const float *x, int n_rows, int k, float gs_cap);

/* Encode one row. Returns 0 ok, -1 bad args. */
int wubu_kv_nvfp4_encode_row(const float *x, int k, float gs, uint8_t *out);

/* Decode one row. Returns 0 ok, -1 bad args. */
int wubu_kv_nvfp4_decode_row(const uint8_t *in, int k, float gs, float *out);

/* E2M1 magnitude table (index 0..7) and E4M3 decode, exposed for gates. */
extern const float wubu_kv_e2m1_mag[8];
float wubu_kv_e4m3_decode(uint8_t b);
uint8_t wubu_kv_e4m3_encode(float v);   /* nearest-even, saturate 448, NaN->0 */
uint8_t wubu_kv_e2m1_encode(float v);   /* nearest-even, saturate +-6 */

#endif /* WUBU_KV_NVFP4_H */
