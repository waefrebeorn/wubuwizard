#ifndef WUBU_DEQUANT_IQ4NL_H
#define WUBU_DEQUANT_IQ4NL_H

/* IQ4_NL row dequantiser -- the format of Qwen4's PLE table (per_layer_token_embd, [128, 160003584]).
 *
 * A row is 4 blocks of 32 elements, so 4 * 18 = 72 bytes; the table is 11.5 GB, so rows are dequantised on demand
 * rather than materialised. Block (from ggml dequantize_row_iq4_nl):
 *     struct { ggml_half d; uint8_t qs[16]; }
 *     y[j]      = d * kvalues[qs[j] & 0x0f]
 *     y[j + 16] = d * kvalues[qs[j] >>   4]
 */

#include <stdint.h>

#define WUBU_IQ4NL_BLOCK_ELEMS 32
#define WUBU_IQ4NL_BLOCK_BYTES 18

void wubu_dequant_iq4nl_row(const uint8_t *raw, float *out, int64_t n_elems);

#endif
