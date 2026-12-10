/* dequant_iq4nl.c -- IQ4_NL, the PLE table's format. Copied from ggml's dequantize_row_iq4_nl, not guessed:
 * the table is 11.5 GB of 72-byte rows, so the caller dequantises only the 16 rows a token hashes to. */

#include <string.h>

#include "wubu_dequant_iq4nl.h"

/* kvalues_iq4nl, verbatim from ggml/src/ggml-common.h (GGML_TABLE_BEGIN(int8_t, kvalues_iq4nl, 16)). */
static const int8_t KV[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

static float fp16_to_f32(uint16_t h)
{
    const uint32_t sign = (uint32_t) (h >> 15) & 1u;
    const uint32_t exp  = (uint32_t) (h >> 10) & 0x1fu;
    const uint32_t man  = (uint32_t) h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign << 31;
        } else {
            int e = -1;
            uint32_t m = man;
            do { m <<= 1; ++e; } while (!(m & 0x400u));
            bits = (sign << 31) | ((uint32_t) (127 - 15 - e) << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (exp == 0x1f) {
        bits = (sign << 31) | 0x7f800000u | (man << 13);
    } else {
        bits = (sign << 31) | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

void wubu_dequant_iq4nl_row(const uint8_t *raw, float *out, int64_t n_elems)
{
    const int64_t nb = n_elems / WUBU_IQ4NL_BLOCK_ELEMS;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t *blk = raw + (size_t) b * WUBU_IQ4NL_BLOCK_BYTES;
        uint16_t dh;
        memcpy(&dh, blk, sizeof dh);
        const float d = fp16_to_f32(dh);
        const uint8_t *qs = blk + 2;
        float *y = out + (size_t) b * WUBU_IQ4NL_BLOCK_ELEMS;
        for (int j = 0; j < 16; ++j) {
            y[j]      = d * (float) KV[qs[j] & 0x0f];
            y[j + 16] = d * (float) KV[qs[j] >> 4];
        }
    }
}
