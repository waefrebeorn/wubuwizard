/**
 * IQ2_XXS block-level operations for on-the-fly dequant dot product.
 *
 * The block format matches llama.cpp's block_iq2_xxs:
 *   d (fp16, 2 bytes) + qs (uint16_t[32], 64 bytes) = 66 bytes per 256 elements
 *
 * For each group of 32 elements (ib32 = 0..7):
 *   aux32[0] = grid indices for 4 sub-groups (1 byte each => 4 bytes)
 *   aux32[1] = sign info packed in bits 7*l (7 bits each) + scale in top 4 bits
 *   aux8[l] = grid index for sub-group l (0..255)
 *   signs = ksigns_iq2xs[(aux32[1] >> (7*l)) & 0x7F]
 *   db = d * (0.5f + (aux32[1] >> 28)) * 0.25f
 *   For j=0..7: output[8*l+j] = db * grid[aux8[l]][j] * (signs bit j ? -1 : +1)
 */

#include <stdint.h>
#include <string.h>

// IQ2 block constants
#include "gguf_reader.h"   /* IQ2_XXS_BLOCK_SIZE + geom owners */
#include "wubu_quant_geom.h"   /* WUBU_QK_K */
#include "wubu_f16_bits.h"

/* The float16 decode is not a local copy any more: three copies of these rules existed (this one, gguf_reader.c
 * and tools/f16_oracle.c) and this one normalised subnormals with a loop where clz does it in one instruction.
 * include/wubu_f16_bits.h is the owner; the arithmetic is unchanged, so the weights decode to the same bits. */
#define f16_to_f32_local(h) wubu_f16_to_f32((uint16_t)(h))
// ============================================================
// IQ2_XXS grid and sign tables
// ============================================================

// ksigns_iq2xs decodes 7-bit packed sign bits
static const uint8_t ksigns_iq2xs[128] = {
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};

// iq2xxs_grid (256 entries, each uint64_t packs 8 uint8_t values) is owned by gguf_reader.c.

// Sign bit masks
static const uint8_t kmask_iq2xs[8] = {1, 2, 4, 8, 16, 32, 64, 128};

// ============================================================
// Block-level: dequantize one IQ2_XXS block (66 bytes -> 256 floats)
// ============================================================

void dequantize_iq2_xxs_block(const uint8_t *block, float *output) {
    // d is fp16 at bytes 0-1
    uint16_t d_bits;
    d_bits = wubu_f16_from_bytes((const uint8_t *)(block), 0);
    float d = f16_to_f32_local(d_bits);
    // qs is at bytes 2..65 (64 bytes interpreted as 32 uint16_t)
    const uint16_t *qs16 = (const uint16_t *)(block + 2);

    uint32_t aux32[2];
    const uint8_t *aux8 = (const uint8_t *)aux32;

    for (int ib32 = 0; ib32 < WUBU_QK_K/32; ib32++) {
        // Read 8 bytes: 2 uint32_t
        memcpy(aux32, qs16 + 4*ib32, 2*sizeof(uint32_t));
        // db = d * (0.5f + scale_factor) * 0.25f, where scale_factor = aux32[1] >> 28
        float db = d * (0.5f + (float)(aux32[1] >> 28)) * 0.25f;
        for (int l = 0; l < 4; l++) {
            // Grid index from aux8[l] (1 byte), lookup in iq2xxs_grid[256]
            const uint8_t *grid = (const uint8_t *)(&iq2xxs_grid[aux8[l]]);
            // Sign bits: ksigns_iq2xs[(aux32[1] >> (7*l)) & 127]
            uint8_t signs = ksigns_iq2xs[(aux32[1] >> (7*l)) & 127];
            int base = ib32 * 32 + l * 8;
            for (int j = 0; j < 8; j++) {
                float val = db * (float)grid[j];
                if (signs & kmask_iq2xs[j]) {
                    output[base + j] = -val;
                } else {
                    output[base + j] = val;
                }
            }
        }
    }
}

// ============================================================
// Integer form of the same block: weights as int8 (grid x sign, so +-8/25/43) with the
// sub-block scale split out as a small integer. db = d * (2l+1) / 8, and (2l+1) is 1..31, so
// the scale factorises exactly into a float (d/8) and an integer. That is what lets a panel
// accumulate a whole 256-weight block in int32 and touch float once, instead of once per
// 8-weight group -- measured bit-exact against a float64 reference where the per-group form
// carries ~8.7e-07 (tools/iq2_panel_probe.c).
// ============================================================

void iq2_xxs_decode_int8(const uint8_t *block, int8_t *w256, int8_t *isc8, float *dfac)
{
    uint16_t d_bits = wubu_f16_from_bytes((const uint8_t *)(block), 0);
    const float d = f16_to_f32_local(d_bits);
    const uint16_t *qs16 = (const uint16_t *)(block + 2);
    uint32_t aux32[2];
    const uint8_t *aux8 = (const uint8_t *)aux32;
    if (dfac) *dfac = d * 0.125f;
    for (int ib32 = 0; ib32 < WUBU_QK_K/32; ib32++) {
        memcpy(aux32, qs16 + 4*ib32, 2*sizeof(uint32_t));
        const int l4 = (int)(aux32[1] >> 28);
        if (isc8) isc8[ib32] = (int8_t)(1 + 2*l4);
        for (int l = 0; l < 4; l++) {
            const uint8_t *grid = (const uint8_t *)(&iq2xxs_grid[aux8[l]]);
            const uint8_t signs = ksigns_iq2xs[(aux32[1] >> (7*l)) & 127];
            const int base = ib32 * 32 + l * 8;
            for (int j = 0; j < 8; j++)
                w256[base + j] = (int8_t)((signs & kmask_iq2xs[j]) ? -(int)grid[j] : (int)grid[j]);
        }
    }
}

// ============================================================
// Fused: dequantize one IQ2_XXS block AND compute dot product
// with input vector x[base:base+256]
// ============================================================

float iq2_xxs_dot_block(const uint8_t *block, const float *x) {
    // d is fp16 at bytes 0-1
    uint16_t d_bits;
    d_bits = wubu_f16_from_bytes((const uint8_t *)(block), 0);
    float d = f16_to_f32_local(d_bits);
    const uint16_t *qs16 = (const uint16_t *)(block + 2);

    uint32_t aux32[2];
    const uint8_t *aux8 = (const uint8_t *)aux32;

    float total = 0.0f;

    for (int ib32 = 0; ib32 < WUBU_QK_K/32; ib32++) {
        memcpy(aux32, qs16 + 4*ib32, 2*sizeof(uint32_t));
        float db = d * (0.5f + (float)(aux32[1] >> 28)) * 0.25f;
        for (int l = 0; l < 4; l++) {
            const uint8_t *grid = (const uint8_t *)(&iq2xxs_grid[aux8[l]]);
            uint8_t signs = ksigns_iq2xs[(aux32[1] >> (7*l)) & 127];
            int base = ib32 * 32 + l * 8;
            for (int j = 0; j < 8; j++) {
                float val = db * (float)grid[j];
                if (signs & kmask_iq2xs[j]) {
                    total += -val * x[base + j];
                } else {
                    total += val * x[base + j];
                }
            }
        }
    }
    return total;
}

// ============================================================
// Dequantize one row (multiple blocks) and compute dot product
// with input vector x. n_elems must be a multiple of 256.
// ============================================================

float iq2_xxs_dot_row(const uint8_t *qdata, int n_elems, const float *x) {
    int n_blocks = (int) (n_elems / gguf_block_elems(GGML_TYPE_IQ2_XXS));
    float total = 0.0f;
    for (int b = 0; b < n_blocks; b++) {
        total += iq2_xxs_dot_block(qdata + b * IQ2_XXS_BLOCK_SIZE, x + b * gguf_block_elems(GGML_TYPE_IQ2_XXS));
    }
    return total;
}

/* ---------------------------------------------------------------------------
 * Accessors for the CUDA upload path. The tables are static in this file and the
 * device kernel needs exactly these bytes; returning them keeps the DLL free of a
 * link dependency on this translation unit (the caller uploads them).
 * ------------------------------------------------------------------------- */
