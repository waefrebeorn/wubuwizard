/* wubu_iq2_panel.c -- see include/wubu_iq2_panel.h for why this exists.
 *
 * Shape of the work, per 256-weight super-block:
 *   decode   8 rows x 256 weights to int8 ONCE (paying the grid/sign work once per panel, not once per token)
 *   GEMM     per token, 8 rows x 8 sub-blocks = 64 dpbusd, i.e. exactly 32 MACs per instruction-pair, no waste
 *   scales   int32 across the whole super-block, isc applied in integer, float touched once per (row, block)
 *
 * dpbusd is unsigned x signed, so activations go in as y+128 and the spurious 128*sum(w) term is subtracted using bias,
 * which was computed at decode time. Both operands stay in range: weights are +-8/25/43 and activations +-127, so a 32-byte
 * dpbusd pair can reach 2*43*128 = 11008, far inside int16, unlike the q8_0 case where the +128 bias saturated.
 */
#include "wubu_iq2_panel.h"
#include "gguf_reader.h"   /* IQ2_XXS geometry owner */

#include <string.h>

#if defined(__AVXVNNI__) || defined(__AVX2__)
#include <immintrin.h>
#endif

void iq2_xxs_decode_int8(const uint8_t *block, int8_t *w256, int8_t *isc8, float *dfac);

#define PANEL_BLOCK_BYTES IQ2_XXS_BLOCK_SIZE   /* literal owned by gguf_reader.h */

void in2_iq2_panel_build(const uint8_t *w8, size_t row_stride, int blk, in2_iq2_panel *p)
{
    for (int r = 0; r < IN2_PANEL_ROWS; ++r) {
        const uint8_t *bytes = w8 + (size_t) r * row_stride + (size_t) blk * PANEL_BLOCK_BYTES;
        iq2_xxs_decode_int8(bytes, p->q[r], p->isc[r], &p->dfac[r]);
        int32_t b = 0;
        for (int sb = 0; sb < 8; ++sb) {
            int32_t sw = 0;
            for (int j = 0; j < 32; ++j) sw += p->q[r][sb * 32 + j];
            b += (int32_t) p->isc[r][sb] * sw;
        }
        p->bias[r] = 128 * b;
    }
}

#if defined(__AVXVNNI__)
static inline int32_t panel_hsum(__m256i v)
{
    __m128i lo = _mm256_castsi256_si128(v), hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}
#endif

int in2_iq2_panel_gemm8(const uint8_t *w8, size_t row_stride, int n_in,
                        const int8_t *act, int act_stride, int nt,
                        float *out, int out_stride)
{
#if defined(__AVXVNNI__)
    const int BE = gguf_block_elems(GGML_TYPE_IQ2_XXS);
    if (!w8 || !act || !out || nt <= 0 || n_in <= 0 || (n_in % BE) != 0) return -1;
    const int nblk = n_in / BE;
    const __m256i flip = _mm256_set1_epi8((char) 0x80);
    in2_iq2_panel p;

    for (int blk = 0; blk < nblk; ++blk) {
        in2_iq2_panel_build(w8, row_stride, blk, &p);
        for (int t = 0; t < nt; ++t) {
            const int8_t *a = act + (size_t) t * (size_t) act_stride + (size_t) blk * (size_t) BE;
            for (int r = 0; r < IN2_PANEL_ROWS; ++r) {
                int32_t acc = 0;
                for (int sb = 0; sb < 8; ++sb) {
                    const __m256i wv = _mm256_loadu_si256((const __m256i *) (p.q[r] + sb * 32));
                    const __m256i av = _mm256_loadu_si256((const __m256i *) (a + sb * 32));
                    const __m256i au = _mm256_xor_si256(av, flip);          /* unsigned activation */
                    const int32_t dot = panel_hsum(_mm256_dpbusd_epi32(_mm256_setzero_si256(), au, wv));
                    acc += (int32_t) p.isc[r][sb] * dot;
                }
                out[(size_t) t * (size_t) out_stride + r] +=
                    (float) (acc - p.bias[r]) * p.dfac[r] * (1.0f / 16.0f);
            }
        }
    }
    return 0;
#else
    (void) w8; (void) row_stride; (void) n_in; (void) act; (void) act_stride; (void) nt; (void) out; (void) out_stride;
    return -1;
#endif
}
