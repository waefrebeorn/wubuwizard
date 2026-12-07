/* wubu_vecdot_iq2xs.c -- fused IQ2_XS x Q8_K dot product. Strict C11.
 *
 * The 5 IQ2_XS tensors in the 12B Gemma-4 IQ2 GGUF cost 7.2 ms per 3840x3840
 * matvec (WUBU_GPU_STATS) because the type had no vec_dot at all: the engine
 * dequantised the whole tensor per call. This kernel reads the 2.3125 bpw blocks
 * directly against Q8_K activations.
 *
 * Layout: block_iq2_xs = fp16 d(2) + uint16 qs[32] + uint8 scales[8]
 *         = 74 bytes / 256 elements.
 *   qs[g] : low 9 bits = iq2xs_grid index, top 7 bits = sign pattern for the
 *           8 values of that 32-element group (expanded through ksigns_iq2xs)
 *   scales[g/4]: two 4-bit scales, low nibble for group g, high for g+1
 *
 * Reference: ggml_vec_dot_iq2_xs_q8_K(_generic).
 */
#include "wubu_vecdot_iq2xs.h"
#include "gguf_reader.h"

#include <stdint.h>
#include <string.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "wubu_quant_geom.h"   /* WUBU_QK_K: superblock elems, one owner */

typedef struct {
    uint16_t d;
    uint16_t qs[WUBU_QK_K / 8];      /* 32 */
    uint8_t  scales[WUBU_QK_K / 32]; /* 8  */
} wubu_block_iq2_xs;

static const uint64_t iq2xs_grid[512] = {
#include "iq2xs_grid.inc"
};

static const uint8_t wubu_ksigns_iq2xs[128] = {
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};

const void *wubu_vecdot_iq2_xs_grid(void) { return (const void *)iq2xs_grid; }
/* The 7-bit sign table lives here too; expose it rather than let the device side define a third copy. */
const void *wubu_vecdot_iq2_xs_signs(void) { return (const void *)wubu_ksigns_iq2xs; }

int wubu_vec_dot_iq2_xs_q8_k_scalar(int n, float *s, const void *w, const void *q8v)
{
    const wubu_block_iq2_xs *x = (const wubu_block_iq2_xs *)w;
    const block_q8_K        *y = (const block_q8_K *)q8v;
    const int nb = n / WUBU_QK_K;

    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float d = gguf_f16_to_f32(x[i].d) * y[i].d;
        const int8_t *q8 = y[i].qs;
        /* Per 32-element group there are FOUR grid entries (8 values each); the
         * low nibble of scales[g] covers entries 0-1, the high nibble 2-3, and
         * the dequant carries the IQ2 family's 0.125 * (1 + 2*scale) factor. */
        int bsum = 0;
        for (int g = 0; g < WUBU_QK_K / 32; ++g) {
            const int ls_lo = 1 + 2 * (x[i].scales[g] & 0x0f);
            const int ls_hi = 1 + 2 * (x[i].scales[g] >> 4);
            for (int l = 0; l < 4; ++l) {
                const uint16_t q = x[i].qs[4 * g + l];
                const uint8_t *grid = (const uint8_t *)(iq2xs_grid + (q & 511));
                const uint8_t signs = wubu_ksigns_iq2xs[(q >> 9) & 127];
                int sumi = 0;
                for (int j = 0; j < 8; ++j)
                    sumi += q8[g * 32 + l * 8 + j] * grid[j] * ((signs >> j) & 1 ? -1 : 1);
                bsum += sumi * ((l < 2) ? ls_lo : ls_hi);
            }
        }
        sumf += 0.125f * d * (float)bsum;
    }
    *s = sumf;
    return 0;
}

int wubu_vec_dot_iq2_xs_q8_k_scalar(int n, float *s, const void *w, const void *q8v);

#if defined(__AVX2__)
/* AVX2 body ported from llama.cpp ggml-cpu/arch/x86/quants.c
 * ggml_vec_dot_iq2_xs_q8_K (MIT) — same grid/sign/scale arithmetic as
 * the scalar kernel above; verified by token-exact gen runs. */
#define WUBU_MM256_SET_M128I(a, b) _mm256_insertf128_si256(_mm256_castsi128_si256(b), (a), 1)
static inline float wubu_hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}
static inline __m128i wubu_get_scale_shuffle(int i) {
    static const uint8_t k_shuffle[128] = {
         0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
         2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
         4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
         6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
         8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
        10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,
        12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,
        14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15
    };
    return _mm_loadu_si128((const __m128i*)k_shuffle + i);
}

static int wubu_vec_dot_iq2_xs_q8_k_avx2(int n, float *s, const void *w, const void *q8v)
{
    const wubu_block_iq2_xs *x = (const wubu_block_iq2_xs *)w;
    const block_q8_K        *y = (const block_q8_K *)q8v;
    const int nb = n / WUBU_QK_K;

    const __m256i mone = _mm256_set1_epi8(1);
    static const char block_sign_shuffle_mask_1[32] = {
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
        0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06,
    };
    static const char block_sign_shuffle_mask_2[32] = {
        0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a,
        0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e,
    };
    static const uint8_t bit_selector_mask_bytes[32] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    };

    const __m256i bit_selector_mask = _mm256_loadu_si256((const __m256i*)bit_selector_mask_bytes);
    const __m256i block_sign_shuffle_1 = _mm256_loadu_si256((const __m256i*)block_sign_shuffle_mask_1);
    const __m256i block_sign_shuffle_2 = _mm256_loadu_si256((const __m256i*)block_sign_shuffle_mask_2);

    static const uint8_t k_bit_helper[32] = {
        0x00, 0x80, 0x80, 0x00, 0x80, 0x00, 0x00, 0x80, 0x80, 0x00, 0x00, 0x80, 0x00, 0x80, 0x80, 0x00,
        0x00, 0x80, 0x80, 0x00, 0x80, 0x00, 0x00, 0x80, 0x80, 0x00, 0x00, 0x80, 0x00, 0x80, 0x80, 0x00,
    };
    const __m256i bit_helper = _mm256_loadu_si256((const __m256i*)k_bit_helper);
    const __m256i m511 = _mm256_set1_epi16(511);
    const __m128i m4 = _mm_set1_epi8(0xf);
    const __m128i m1 = _mm_set1_epi8(1);

    uint64_t aux64;
    __m256i aux_gindex;
    const uint16_t * gindex = (const uint16_t *)&aux_gindex;

    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = gguf_f16_to_f32(x[i].d) * y[i].d;
        const uint16_t * q2 = x[i].qs;
        const int8_t   * q8 = y[i].qs;

        memcpy(&aux64, x[i].scales, 8);
        __m128i stmp = _mm_set1_epi64x((long long)aux64);
        stmp = _mm_unpacklo_epi8(_mm_and_si128(stmp, m4), _mm_and_si128(_mm_srli_epi16(stmp, 4), m4));
        const __m128i scales = _mm_add_epi8(_mm_slli_epi16(stmp, 1), m1);

        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < WUBU_QK_K/32; ib32 += 4) {

            const __m256i q2_data = _mm256_loadu_si256((const __m256i*)q2);  q2 += 16;
            aux_gindex = _mm256_and_si256(q2_data, m511);

            const __m256i partial_sign_bits = _mm256_srli_epi16(q2_data, 9);
            const __m256i partial_sign_bits_upper = _mm256_srli_epi16(q2_data, 13);
            const __m256i partial_sign_bits_for_counting = _mm256_xor_si256(partial_sign_bits, partial_sign_bits_upper);

            const __m256i odd_bits = _mm256_shuffle_epi8(bit_helper, partial_sign_bits_for_counting);
            const __m256i full_sign_bits = _mm256_or_si256(partial_sign_bits, odd_bits);

            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8_3 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8_4 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;

            const __m256i q2_1 = _mm256_set_epi64x((long long)iq2xs_grid[gindex[ 3]], (long long)iq2xs_grid[gindex[ 2]],
                                                   (long long)iq2xs_grid[gindex[ 1]], (long long)iq2xs_grid[gindex[ 0]]);
            const __m256i q2_2 = _mm256_set_epi64x((long long)iq2xs_grid[gindex[ 7]], (long long)iq2xs_grid[gindex[ 6]],
                                                   (long long)iq2xs_grid[gindex[ 5]], (long long)iq2xs_grid[gindex[ 4]]);
            const __m256i q2_3 = _mm256_set_epi64x((long long)iq2xs_grid[gindex[11]], (long long)iq2xs_grid[gindex[10]],
                                                   (long long)iq2xs_grid[gindex[ 9]], (long long)iq2xs_grid[gindex[ 8]]);
            const __m256i q2_4 = _mm256_set_epi64x((long long)iq2xs_grid[gindex[15]], (long long)iq2xs_grid[gindex[14]],
                                                   (long long)iq2xs_grid[gindex[13]], (long long)iq2xs_grid[gindex[12]]);

            const __m128i full_signs_l = _mm256_castsi256_si128(full_sign_bits);
            const __m128i full_signs_h = _mm256_extractf128_si256(full_sign_bits, 1);
            const __m256i full_signs_1 = WUBU_MM256_SET_M128I(full_signs_l, full_signs_l);
            const __m256i full_signs_2 = WUBU_MM256_SET_M128I(full_signs_h, full_signs_h);

            __m256i signs;
            signs = _mm256_shuffle_epi8(full_signs_1, block_sign_shuffle_1);
            signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
            const __m256i q8s_1 = _mm256_sign_epi8(q8_1, _mm256_or_si256(signs, mone));

            signs = _mm256_shuffle_epi8(full_signs_1, block_sign_shuffle_2);
            signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
            const __m256i q8s_2 = _mm256_sign_epi8(q8_2, _mm256_or_si256(signs, mone));

            signs = _mm256_shuffle_epi8(full_signs_2, block_sign_shuffle_1);
            signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
            const __m256i q8s_3 = _mm256_sign_epi8(q8_3, _mm256_or_si256(signs, mone));

            signs = _mm256_shuffle_epi8(full_signs_2, block_sign_shuffle_2);
            signs = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit_selector_mask), bit_selector_mask);
            const __m256i q8s_4 = _mm256_sign_epi8(q8_4, _mm256_or_si256(signs, mone));

            const __m256i dot1  = _mm256_maddubs_epi16(q2_1, q8s_1);
            const __m256i dot2  = _mm256_maddubs_epi16(q2_2, q8s_2);
            const __m256i dot3  = _mm256_maddubs_epi16(q2_3, q8s_3);
            const __m256i dot4  = _mm256_maddubs_epi16(q2_4, q8s_4);

            const __m256i sc1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, wubu_get_scale_shuffle(ib32+0)));
            const __m256i sc2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, wubu_get_scale_shuffle(ib32+1)));
            const __m256i sc3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, wubu_get_scale_shuffle(ib32+2)));
            const __m256i sc4 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, wubu_get_scale_shuffle(ib32+3)));

            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot1, sc1));
            sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot2, sc2));
            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot3, sc3));
            sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot4, sc4));
        }

#if defined(__FMA__)
        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);
#else
        accumf = _mm256_add_ps(accumf, _mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2))));
#endif
    }

    *s = 0.125f * wubu_hsum_float_8(accumf);
    return 0;
}
#endif /* __AVX2__ */

int wubu_vec_dot_iq2_xs_q8_k(int n, float *s, const void *w, const void *q8)
{
    if (!s || !w || !q8 || n <= 0 || (n % WUBU_QK_K) != 0) return -1;
#if defined(__AVX2__)
    return wubu_vec_dot_iq2_xs_q8_k_avx2(n, s, w, q8);
#else
    return wubu_vec_dot_iq2_xs_q8_k_scalar(n, s, w, q8);
#endif
}

void wubu_vec_dot_iq2_xs_q8_k_vd(int n, float *s, size_t bs, const void *vx,
                                 size_t bx, const void *vy, size_t by, int nrc)
{
    (void)bs; (void)bx; (void)by;
    if (nrc != 1) { if (s) *s = 0.0f; return; }
    if (wubu_vec_dot_iq2_xs_q8_k(n, s, vx, vy) != 0 && s) *s = 0.0f;
}
