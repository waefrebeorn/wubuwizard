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

// iq2xxs_grid from ggml-common.h: 256 entries, each uint64_t holds 8 uint8_t values
static const uint64_t iq2xxs_grid[256] = {
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819,
    0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b,
    0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08,
    0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819,
    0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808,
    0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808,
    0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919,
    0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b081919082b, 0x08082b082b082b08,
    0x08082b1908081908, 0x08082b1919080808, 0x08082b2b0808082b, 0x08082b2b08191908,
    0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082b0819,
    0x0819080819080808, 0x08190808192b0808, 0x081908082b081908, 0x081908082b190808,
    0x081908082b191919, 0x0819081908080808, 0x0819081908082b08, 0x08190819082b0808,
    0x0819081919190808, 0x0819081919192b2b, 0x081908192b080808, 0x0819082b082b1908,
    0x0819082b19081919, 0x0819190808080808, 0x0819190808082b08, 0x08191908082b0808,
    0x08191908082b1919, 0x0819190819082b19, 0x081919082b080808, 0x0819191908192b08,
    0x08191919192b082b, 0x0819192b08080808, 0x0819192b0819192b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b0808190808, 0x08192b0819080808, 0x08192b082b080819,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b192b2b0808, 0x08192b2b19190819,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808082b2b, 0x082b080819081908,
    0x082b0808192b0819, 0x082b08082b080808, 0x082b08082b08082b, 0x082b0819082b2b19,
    0x082b081919082b08, 0x082b082b08080808, 0x082b082b0808082b, 0x082b190808080819,
    0x082b190808081908, 0x082b190808190808, 0x082b190819080808, 0x082b19081919192b,
    0x082b191908080808, 0x082b191919080819, 0x082b1919192b1908, 0x082b192b2b190808,
    0x082b2b0808082b08, 0x082b2b08082b0808, 0x082b2b082b191908, 0x082b2b2b19081908,
    0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192b08,
    0x19080808082b0819, 0x19080808082b1908, 0x1908080819080808, 0x1908080819082b08,
    0x190808081919192b, 0x19080808192b0808, 0x190808082b080819, 0x190808082b081908,
    0x190808082b190808, 0x1908081908080808, 0x19080819082b0808, 0x19080819192b0819,
    0x190808192b080808, 0x190808192b081919, 0x1908082b08080819, 0x1908082b08190808,
    0x1908082b19082b08, 0x1908082b1919192b, 0x1908082b192b2b08, 0x1908190808080808,
    0x1908190808082b08, 0x19081908082b0808, 0x190819082b080808, 0x190819082b192b19,
    0x190819190819082b, 0x19081919082b1908, 0x1908192b08080808, 0x19082b0808080819,
    0x19082b0808081908, 0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919,
    0x19082b1908080808, 0x19082b1919192b08, 0x19082b19192b0819, 0x19082b192b08082b,
    0x19082b2b19081919, 0x19082b2b2b190808, 0x1919080808080808, 0x1919080808082b08,
    0x1919080808190819, 0x1919080808192b19, 0x19190808082b0808, 0x191908082b080808,
    0x191908082b082b08, 0x1919081908081908, 0x191908191908082b, 0x191908192b2b1908,
    0x1919082b2b190819, 0x191919082b190808, 0x191919082b19082b, 0x1919191908082b2b,
    0x1919192b08080819, 0x1919192b19191908, 0x19192b0808080808, 0x19192b0808190819,
    0x19192b0808192b19, 0x19192b08192b1908, 0x19192b1919080808, 0x19192b2b08082b08,
    0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b0808192b2b08,
    0x192b081908080808, 0x192b081919191919, 0x192b082b08192b08, 0x192b082b192b0808,
    0x192b190808080808, 0x192b190808081919, 0x192b191908190808, 0x192b19190819082b,
    0x192b19192b081908, 0x192b2b081908082b, 0x2b08080808080808, 0x2b0808080808082b,
    0x2b08080808082b2b, 0x2b08080819080819, 0x2b0808082b08082b, 0x2b08081908081908,
    0x2b08081908192b08, 0x2b08081919080808, 0x2b08082b08190819, 0x2b08190808080819,
    0x2b08190808081908, 0x2b08190808190808, 0x2b08190808191919, 0x2b08190819080808,
    0x2b081908192b0808, 0x2b08191908080808, 0x2b0819191908192b, 0x2b0819192b191908,
    0x2b08192b08082b19, 0x2b08192b19080808, 0x2b08192b192b0808, 0x2b082b080808082b,
    0x2b082b1908081908, 0x2b082b2b08190819, 0x2b19080808081908, 0x2b19080808190808,
    0x2b190808082b1908, 0x2b19080819080808, 0x2b1908082b2b0819, 0x2b1908190819192b,
    0x2b1908192b080808, 0x2b19082b19081919, 0x2b19190808080808, 0x2b191908082b082b,
    0x2b19190819081908, 0x2b19191919190819, 0x2b192b082b080819, 0x2b192b19082b0808,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19,
    0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908,
};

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
    int n_blocks = n_elems / 256;
    float total = 0.0f;
    for (int b = 0; b < n_blocks; b++) {
        total += iq2_xxs_dot_block(qdata + b * 66, x + b * 256);
    }
    return total;
}

/* ---------------------------------------------------------------------------
 * Accessors for the CUDA upload path. The tables are static in this file and the
 * device kernel needs exactly these bytes; returning them keeps the DLL free of a
 * link dependency on this translation unit (the caller uploads them).
 * ------------------------------------------------------------------------- */
