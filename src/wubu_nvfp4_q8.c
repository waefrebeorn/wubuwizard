
/* nvfp4_q8: activation-quantised dot for the NVFP4 dense weights.
 *
 * Why: dot_row_nvfp4_fast (the shipped kernel) converts every weight to float, multiplies in float, then converts to
 * double to accumulate -- ~1.06 instructions per weight element. The reference implementation (llama.cpp
 * ggml_vec_dot_nvfp4_q8_0, ggml/src/ggml-cpu/arch/x86/quants.c:1086) quantises the ACTIVATION once to int8 and then
 * does integer maddubs/maddd, applying the per-16 UE4M3 scale in float at the end: ~0.47 instructions per element.
 *
 * The signedness trick is theirs: vpmaddubsw takes an UNSIGNED first operand, so signed*unsigned is emulated as
 *   mul_add_epi8(x,y) = maddubs(|x|, sign(y,x))
 * which is 3 instructions and exact.
 *
 * NOT bit-identical to the f32 path: the activation is quantised to int8 per 16 elements. The probe reports the error
 * against the f32 reference rather than pretending parity.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>

extern const signed char kvalues_fp4[16];
/* The owner's conversion, not a copy: ggml's ue4m3_to_fp32 carries a x0.5 and a hand-rolled duplicate here was
 * exactly 2x off. */
extern float ue4m3_to_f32(unsigned char b);

/* Quantise n activations to int8, one scale per 16 elements (matches the NVFP4 sub-block). */
void nvfp4_quant_act16(const float *x, long n, signed char *q, float *sc)
{
    for (long g = 0; g < n / 16; ++g) {
        const float *xs = x + g * 16;
        float amax = 0.f;
        for (int i = 0; i < 16; ++i) { const float a = fabsf(xs[i]); if (a > amax) amax = a; }
        const float s = amax > 0.f ? amax / 127.0f : 0.f;
        sc[g] = s;
        const float inv = s > 0.f ? 1.0f / s : 0.f;
        for (int i = 0; i < 16; ++i) {
            float v = xs[i] * inv;
            v = v > 127.f ? 127.f : (v < -127.f ? -127.f : v);
            q[g * 16 + i] = (signed char) lrintf(v);
        }
    }
}

static inline __m256i mul_add_epi8_signed(const __m256i x, const __m256i y) {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    return _mm256_maddubs_epi16(ax, sy);
}

/* One weight row against quantised activations. Layout: 36 B / 64 elements -- 4 UE4M3 scales, then 4 sub-blocks of 8
 * bytes, low nibble = element j, high nibble = element j+8. */
__attribute__((target("avx2,fma")))
float nvfp4_dot_q8(const unsigned char *data, const signed char *xq, const float *xsc, long n_elems)
{
    const long nb = n_elems / 64;
    const __m128i lut = _mm_loadu_si128((const __m128i *) (const void *) kvalues_fp4);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m256i one = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();

    for (long b = 0; b < nb; ++b) {
        const unsigned char *blk = data + b * 36;
        const __m128i codes01 = _mm_loadu_si128((const __m128i *) (const void *) (blk + 4));      /* sub-blocks 0,1 */
        const __m128i codes23 = _mm_loadu_si128((const __m128i *) (const void *) (blk + 20));     /* sub-blocks 2,3 */
        for (int half = 0; half < 2; ++half) {
            const __m128i c = half ? codes23 : codes01;
            const __m128i lo = _mm_and_si128(c, m4);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(c, 4), m4);
            const __m128i vlo = _mm_shuffle_epi8(lut, lo);   /* elements 0-7 of each sub-block */
            const __m128i vhi = _mm_shuffle_epi8(lut, hi);   /* elements 8-15 */
            const __m256i w32 = _mm256_set_m128i(_mm_unpackhi_epi64(vlo, vhi), _mm_unpacklo_epi64(vlo, vhi));
            const long g = b * 4 + half * 2;
            const __m256i a32 = _mm256_loadu_si256((const __m256i *) (const void *) (xq + g * 16));
            const __m256i pr = mul_add_epi8_signed(w32, a32);
            const __m256i is = _mm256_madd_epi16(pr, one);
            const unsigned char s0 = blk[half * 2], s1 = blk[half * 2 + 1];
            const float sc0 = ue4m3_to_f32(s0) * xsc[g];
            const float sc1 = ue4m3_to_f32(s1) * xsc[g + 1];
            const __m256 scales = _mm256_set_m128(_mm_set1_ps(sc1), _mm_set1_ps(sc0));
            acc = _mm256_fmadd_ps(scales, _mm256_cvtepi32_ps(is), acc);
        }
    }
    __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}
