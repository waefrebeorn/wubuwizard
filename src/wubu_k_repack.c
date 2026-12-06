/* wubu_k_repack.c -- turn a K-quant row into the affine int8 form the Vulkan int8 GEMV can serve.
 *
 * WHY THIS EXISTS
 *   The layer projections are Q4_K/Q5_K/Q6_K (ty 12/13/14) and the Vulkan lane has no K-quant kernel, so 33 ms of
 *   every token is CPU work with no card path at all (measured: IN2_TYSEEN on the projection shapes; nt_impl 4.3 s
 *   per 128 tokens). Writing three more shaders would mean three more bit layouts to get wrong, and every dispatch
 *   added so far has been judged by one rule: a dispatch pays only if it reduces submissions.
 *
 *   A K-quant block is AFFINE, not merely scaled: Q4_K/Q5_K give v = d*sc*q - dmin*m, Q6_K gives v = d*sc*(q-32).
 *   So a row can be rewritten as int8 values plus a per-16-value (scale, offset) pair, which the existing int8
 *   kernel can dot once it carries one extra term:
 *
 *       dot(row, x) = sum_sub [ a*sum(q*x) + b*sum(x) ]
 *
 *   The repack happens ONCE per tensor at upload and stays resident; the per-token extra work is sum(x) over 16-value
 *   halves, which is n_in/16 adds against ~16 MB of weights a layer.
 *
 * LAYOUTS, read from llama.cpp's own Vulkan dequant shaders
 * (ggml/src/ggml-vulkan/vulkan-shaders/dequant_q4_k.comp, dequant_q5_k.comp, dequant_q6_k.comp) -- not from memory:
 *
 *   block_q4_K  144 B / 256 values: half d, half dmin, uint8_t scales[12], uint8_t qs[128]
 *   block_q5_K  176 B / 256 values: half d, half dmin, uint8_t scales[12], uint8_t qh[32], uint8_t qs[128]
 *   block_q6_K  210 B / 256 values: uint8_t ql[128], uint8_t qh[64], int8_t scales[16], half d
 *
 *   Value mapping, group j of 64 values (Q4_K/Q5_K):
 *       value[j*64 + l]      = d*sc*( qs[32j+l] & 0x0F        [+ qh bit (2j+0) << 4 for Q5_K] ) - dmin*m
 *       value[j*64 + 32 + l] = d*sc*( qs[32j+l] >> 4          [+ qh bit (2j+1) << 4 for Q5_K] ) - dmin*m
 *   Six-bit scale/min unpack (get_scale_min_k4), 12 bytes:
 *       j <  4: sc = q[j] & 63,                              m = q[j+4] & 63
 *       j >= 4: sc = (q[j+4] & 0x0F) | ((q[j-4] >> 6) << 4), m = (q[j+4] >> 4) | ((q[j] >> 6) << 4)
 *   Q6_K (16-value scales), for half ip (0,1) and lane il (0..31), is = 8*ip + il/16:
 *       value[128*ip + il +  0] = d*sc[is+0]*( int8((ql[64ip+il]    & 0xF) | (((qh[32ip+il]>>0)&3)<<4)) - 32 )
 *       value[128*ip + il + 32] = d*sc[is+2]*( int8((ql[64ip+il+32] & 0xF) | (((qh[32ip+il]>>2)&3)<<4)) - 32 )
 *       value[128*ip + il + 64] = d*sc[is+4]*( int8((ql[64ip+il]    >>  4) | (((qh[32ip+il]>>4)&3)<<4)) - 32 )
 *       value[128*ip + il + 96] = d*sc[is+6]*( int8((ql[64ip+il+32] >>  4) | (((qh[32ip+il]>>6)&3)<<4)) - 32 )
 *
 * This file owns the bit layouts so they can be checked against an independent oracle without dragging the model in,
 * and because wubu_inkling2_fwd.c is already the monolith this project keeps having to break up.
 */

#include "wubu_k_repack.h"
#include "gguf_reader.h"   /* Q4_K/Q5_K/Q6_K block sizes: one owner */

#include <stdint.h>
#include <string.h>
#include <math.h>

#include "wubu_quant_geom.h"
#define K_QK WUBU_QK_K   /* values per K-quant super-block: literal owned by wubu_quant_geom.h */

static float k_half(const uint8_t *p)
{
    /* ggml_half is IEEE binary16. */
    const uint16_t h = (uint16_t) (p[0] | (p[1] << 8));
    const uint32_t s = (uint32_t) (h >> 15);
    const uint32_t e = (uint32_t) ((h >> 10) & 0x1F);
    const uint32_t m = (uint32_t) (h & 0x3FF);
    float v;
    if (e == 0) v = ldexpf((float) m, -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = ldexpf((float) (m | 0x400), (int) e - 25);
    return s ? -v : v;
}

static void k_scale_min(const uint8_t *q, int j, int *sc, int *m)
{
    if (j < 4) {
        *sc = q[j] & 63;
        *m  = q[j + 4] & 63;
    } else {
        *sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        *m  = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

static void put_ab(float *ab, int sub, float a, float b)
{
    ab[sub * 2 + 0] = a;
    ab[sub * 2 + 1] = b;
}

size_t wubu_k_repack(const uint8_t *row, int ty, int n_in, int8_t *q, float *ab)
{
    if (!row || !q || !ab || n_in <= 0 || (n_in % K_QK) != 0) return 0;
    const int nblk = n_in / K_QK;

    switch (ty) {
    case 12: {  /* Q4_K: 144 B */
        for (int b = 0; b < nblk; ++b) {
            const uint8_t *blk = row + (size_t) b * Q4_K_BLOCK_SIZE;
            const float d = k_half(blk), dmin = k_half(blk + 2);
            const uint8_t *scales = blk + 4;
            const uint8_t *qs = blk + 16;
            /* TWO scale/min pairs per 64-value group: get_scale_min_k4(2g) scales the LOW nibbles (values 0..31 of
             * the group) and get_scale_min_k4(2g+1) the HIGH nibbles (values 32..63). Using one pair for both was the
             * first bug here and it read rel 1.57; the low/high halves are independently scaled. */
            for (int g = 0; g < 4; ++g) {
                int sc0, m0, sc1, m1;
                k_scale_min(scales, 2 * g + 0, &sc0, &m0);
                k_scale_min(scales, 2 * g + 1, &sc1, &m1);
                const float a0 = d * (float) sc0, b0 = -dmin * (float) m0;
                const float a1 = d * (float) sc1, b1 = -dmin * (float) m1;
                const int base = b * K_QK + g * 64;
                for (int l = 0; l < 32; ++l) {
                    const uint8_t byte = qs[32 * g + l];
                    q[base + l]      = (int8_t) (byte & 0x0F);
                    q[base + 32 + l] = (int8_t) ((byte >> 4) & 0x0F);
                }
                put_ab(ab, base / 16 + 0, a0, b0);
                put_ab(ab, base / 16 + 1, a0, b0);
                put_ab(ab, base / 16 + 2, a1, b1);
                put_ab(ab, base / 16 + 3, a1, b1);
            }
        }
        break;
    }
    case 13: {  /* Q5_K: 176 B */
        for (int b = 0; b < nblk; ++b) {
            const uint8_t *blk = row + (size_t) b * Q5_K_BLOCK_SIZE;
            const float d = k_half(blk), dmin = k_half(blk + 2);
            const uint8_t *scales = blk + 4;
            const uint8_t *qh = blk + 16;
            const uint8_t *qs = blk + 48;
            for (int g = 0; g < 4; ++g) {
                int sc0, m0, sc1, m1;
                k_scale_min(scales, 2 * g + 0, &sc0, &m0);
                k_scale_min(scales, 2 * g + 1, &sc1, &m1);
                const float a0 = d * (float) sc0, b0 = -dmin * (float) m0;
                const float a1 = d * (float) sc1, b1 = -dmin * (float) m1;
                const int base = b * K_QK + g * 64;
                const int u1 = 1 << (2 * g), u2 = 1 << (2 * g + 1);
                for (int l = 0; l < 32; ++l) {
                    const uint8_t byte = qs[32 * g + l];
                    q[base + l]      = (int8_t) ((byte & 0x0F) | (((qh[l] & u1) ? 1 : 0) << 4));
                    q[base + 32 + l] = (int8_t) (((byte >> 4) & 0x0F) | (((qh[l] & u2) ? 1 : 0) << 4));
                }
                put_ab(ab, base / 16 + 0, a0, b0);
                put_ab(ab, base / 16 + 1, a0, b0);
                put_ab(ab, base / 16 + 2, a1, b1);
                put_ab(ab, base / 16 + 3, a1, b1);
            }
        }
        break;
    }
    case 14: {  /* Q6_K: 210 B */
        for (int b = 0; b < nblk; ++b) {
            const uint8_t *blk = row + (size_t) b * Q6_K_BLOCK_SIZE;
            const uint8_t *ql = blk;
            const uint8_t *qh = blk + 128;
            const int8_t *scales = (const int8_t *) (const void *) (blk + 192);
            const float d = k_half(blk + 208);
            for (int ip = 0; ip < 2; ++ip) {
                for (int il = 0; il < 32; ++il) {
                    const int is = 8 * ip + il / 16;
                    const int y = b * K_QK + 128 * ip + il;
                    const uint8_t qhb = qh[32 * ip + il];
                    const int qli = 64 * ip + il;
                    const int vals[4] = {
                        (int) ((int8_t) ((ql[qli +  0] & 0x0F) | (((qhb >> 0) & 3) << 4))) - 32,
                        (int) ((int8_t) ((ql[qli + 32] & 0x0F) | (((qhb >> 2) & 3) << 4))) - 32,
                        (int) ((int8_t) ((ql[qli +  0] >> 4)  | (((qhb >> 4) & 3) << 4))) - 32,
                        (int) ((int8_t) ((ql[qli + 32] >> 4)  | (((qhb >> 6) & 3) << 4))) - 32,
                    };
                    const int offs[4] = { 0, 32, 64, 96 };
                    const int scl[4]  = { is + 0, is + 2, is + 4, is + 6 };
                    for (int v = 0; v < 4; ++v) {
                        const int idx = y + offs[v];
                        q[idx] = (int8_t) vals[v];
                        put_ab(ab, idx / 16, d * (float) scales[scl[v]], 0.0f);
                    }
                }
            }
        }
        break;
    }
    default:
        return 0;
    }
    return (size_t) n_in;
}

void wubu_k_sumx(const float *x, int n_in, float *sumx)
{
    const int nsub = n_in / 16;
    for (int s = 0; s < nsub; ++s) {
        float t = 0.0f;
        for (int i = 0; i < 16; ++i) t += x[s * 16 + i];
        sumx[s] = t;
    }
}

float wubu_k_affine_dot(const int8_t *q, const float *ab, const float *x, const float *sumx, int n_in)
{
    /* Mirrors what the shader does, so the layout can be checked against the engine's own dot without a GPU. */
    float acc = 0.0f;
    const int nsub = n_in / 16;
    for (int s = 0; s < nsub; ++s) {
        float dq = 0.0f;
        for (int i = 0; i < 16; ++i) dq += (float) q[s * 16 + i] * x[s * 16 + i];
        acc += ab[s * 2 + 0] * dq + ab[s * 2 + 1] * sumx[s];
    }
    return acc;
}
