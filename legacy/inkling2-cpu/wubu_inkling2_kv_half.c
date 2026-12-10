/* wubu_inkling2_kv_half.c - IEEE-754 half conversion for the f16 KV tier, and nothing else.
 *
 * The conversion runs once per row READ, and the attention loops call the KV accessor per (query, head, key), so this
 * is a hot path: F16C converts 8 halves per instruction, and one runtime check selects the scalar form on a CPU
 * without it. Both forms produce the same bits -- round-to-nearest-even on store, exact widening on read -- which
 * tools/f16_codec_probe.c proves over 1,048,576 values spanning normals, f16 subnormals, ties, 6e4 magnitudes and 1/3
 * (encode bits differ 0, decoded differ 0, and the vector path equals the language-level `_Float16` cast).
 *
 * This leaf exists so the cache layout file owns the LAYOUT and this one owns the CODEC: the tier's numbers and the
 * verdict that keeps it opt-in belong with the cache, not with the bit pattern.
 */
#include "wubu_inkling2_kv_half.h"

#include <stdint.h>
#include <string.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define IN2_KV_HALF_X86 1
#endif

int in2_kv_half_have_f16c(void)
{
    static int v = -1;
    if (v < 0) {
#ifdef IN2_KV_HALF_X86
        v = __builtin_cpu_supports("f16c") ? 1 : 0;
#else
        v = 0;
#endif
    }
    return v;
}

static void half_dec_scalar(float *dst, const unsigned short *src, int n)
{
    for (int i = 0; i < n; ++i) {
        const uint32_t h = src[i];
        const uint32_t s = (h & 0x8000u) << 16;
        const uint32_t e = (h >> 10) & 0x1fu;
        uint32_t m = h & 0x3ffu, bits;
        if (e == 0) {
            if (m == 0) bits = s;
            else {
                uint32_t ee = 113u;
                while (!(m & 0x400u)) { m <<= 1; --ee; }   /* subnormal: normalise, exponent falls below 2^-14 */
                bits = s | (ee << 23) | ((m & 0x3ffu) << 13);
            }
        } else if (e == 31u) {
            bits = s | 0x7f800000u | (m << 13);            /* inf / nan, payload preserved */
        } else {
            bits = s | ((e + 112u) << 23) | (m << 13);     /* bias 15 -> 127 */
        }
        float f;
        memcpy(&f, &bits, sizeof f);
        dst[i] = f;
    }
}

#ifdef IN2_KV_HALF_X86
__attribute__((target("avx,f16c")))
static void half_dec_avx(float *dst, const unsigned short *src, int n)
{
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (const void *) (src + i))));
    for (; i < n; ++i) dst[i] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) src[i])));
}
#endif

void in2_kv_half_dec(float *dst, const unsigned short *src, int n)
{
#ifdef IN2_KV_HALF_X86
    if (in2_kv_half_have_f16c()) { half_dec_avx(dst, src, n); return; }
#endif
    half_dec_scalar(dst, src, n);
}

static void half_enc_scalar(unsigned short *dst, const float *src, int n)
{
    for (int i = 0; i < n; ++i) {
        /* _Float16 is the language-level round-to-nearest-even conversion; the bits are what F16C stores. */
        _Float16 h = (_Float16) src[i];
        memcpy(&dst[i], &h, sizeof dst[i]);
    }
}

#ifdef IN2_KV_HALF_X86
__attribute__((target("avx,f16c")))
static void half_enc_avx(unsigned short *dst, const float *src, int n)
{
    const int rn = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm_storeu_si128((__m128i *) (void *) (dst + i), _mm256_cvtps_ph(_mm256_loadu_ps(src + i), rn));
    for (; i < n; ++i) {
        _Float16 h = (_Float16) src[i];
        memcpy(&dst[i], &h, sizeof dst[i]);
    }
}
#endif

void in2_kv_half_enc(unsigned short *dst, const float *src, int n)
{
#ifdef IN2_KV_HALF_X86
    if (in2_kv_half_have_f16c()) { half_enc_avx(dst, src, n); return; }
#endif
    half_enc_scalar(dst, src, n);
}
