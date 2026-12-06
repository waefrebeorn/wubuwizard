
/* Q2_0 x q8_0 dot: the VNNI form of the 2-bit expert dot.
 *
 * Reference: llama.cpp ggml_vec_dot_q2_0_q8_0 (ggml/src/ggml-cpu/arch/x86/quants.c:752) -- the codes 0..3 are used
 * UNSIGNED straight into vpdpbusd against int8 activations, and the "-1" that turns codes into values -1,0,1,2 is
 * applied as a BIAS: sum((q-1)*y) = sum(q*y) - sum(y), so one extra dpbusd against all-ones gives sum(y).
 * 32 elements in 2 VNNI instructions plus unpack, instead of a scalar shift per 8.
 *
 * Our layout: 18 bytes per 64 elements -- f16 scale, then 16 bytes; element j of a 32-element half is bits (2j) of
 * the little-endian 16-bit word, i.e. byte j>>2, bits ((j&3)*2). The AVX2 unpack below is the reference's own.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <immintrin.h>
#include <stdint.h>
#include "gguf_reader.h"   /* Q2_0 geometry owner */

__attribute__((target("avx2")))
static inline __m256i q2_0_unpack_32(const uint8_t *qs)
{
    __m256i v = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *) (const void *) qs));
    v = _mm256_or_si256(v, _mm256_slli_epi32(v, 12));
    v = _mm256_or_si256(v, _mm256_slli_epi32(v, 6));
    return _mm256_and_si256(v, _mm256_set1_epi32(0x03030303));
}

static inline float f16_to_f32_local(uint16_t h)
{
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, f;
    if (exp == 0) { if (!man) { f = sign; } else { exp = 127 - 15 + 1; while (!(man & 0x400u)) { man <<= 1; --exp; } man &= 0x3FFu; f = sign | (exp << 23) | (man << 13); } }
    else if (exp == 31) f = sign | 0x7F800000u | (man << 13);
    else f = sign | ((exp + 127 - 15) << 23) | (man << 13);
    float r; memcpy(&r, &f, 4); return r;
}

/* Quantise activations to int8, one float scale per 32 elements (Q2_0's block is 64, halves are 32). */
void q2_quant_act32(const float *x, long n, signed char *q, float *sc)
{
    for (long g = 0; g < n / 32; ++g) {
        const float *xs = x + g * 32;
        float amax = 0.f;
        for (int i = 0; i < 32; ++i) { const float a = fabsf(xs[i]); if (a > amax) amax = a; }
        const float s = amax > 0.f ? amax / 127.0f : 0.f;
        sc[g] = s;
        const float inv = s > 0.f ? 1.0f / s : 0.f;
        for (int i = 0; i < 32; ++i) {
            float v = xs[i] * inv;
            v = v > 127.f ? 127.f : (v < -127.f ? -127.f : v);
            q[g * 32 + i] = (signed char) lrintf(v);
        }
    }
}

__attribute__((target("avx2,avxvnni,fma")))
float q2_0_dot_q8(const unsigned char *data, const signed char *xq, const float *xsc, long n_elems)
{
    const long nb = n_elems / 64;
    const __m256i ones = _mm256_set1_epi8(1);
    __m256 acc = _mm256_setzero_ps();
    for (long b = 0; b < nb; ++b) {
        const unsigned char *blk = data + b * (size_t) gguf_block_bytes(GGML_TYPE_Q2_0);
        const float dw = f16_to_f32_local((uint16_t) (blk[0] | (blk[1] << 8)));
        for (int half = 0; half < 2; ++half) {
            const __m256i v = q2_0_unpack_32(blk + 2 + half * 8);
            const __m256i y = _mm256_loadu_si256((const __m256i *) (const void *) (xq + b * 64 + half * 32));
            const __m256i p = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), v, y);
            const __m256i s = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), ones, y);
            const __m256i d = _mm256_sub_epi32(p, s);
            const float sc = dw * xsc[b * 2 + half];
            acc = _mm256_fmadd_ps(_mm256_set1_ps(sc), _mm256_cvtepi32_ps(d), acc);
        }
    }
    __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
    __m128 s2 = _mm_add_ps(lo, hi);
    s2 = _mm_hadd_ps(s2, s2); s2 = _mm_hadd_ps(s2, s2);
    return _mm_cvtss_f32(s2);
}
