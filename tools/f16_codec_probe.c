/* f16 codec probe: does the F16C encode/decode pair reproduce the language-level round-trip bit for bit?
 * Compares, over values in the range a K/V row actually holds (|x| < 1e3) plus denormals and ties:
 *   (a) float -> _Float16 -> float          (what IN2_KV_F16SIM does)
 *   (b) float -> cvtps2ph -> cvtph2ps       (what the IN2_KV_F16 store/read does)
 * and prints every bit mismatch.
 *   gcc -O3 -std=c11 -march=native -o /tmp/f16probe tools/f16_codec_probe.c -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <immintrin.h>

__attribute__((target("avx,f16c")))
static void enc_avx(unsigned short *dst, const float *src, int n)
{
    const int rn = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm_storeu_si128((__m128i *) (void *) (dst + i), _mm256_cvtps_ph(_mm256_loadu_ps(src + i), rn));
    for (; i < n; ++i) { _Float16 h = (_Float16) src[i]; memcpy(&dst[i], &h, 2); }
}
__attribute__((target("avx,f16c")))
static void dec_avx(float *dst, const unsigned short *src, int n)
{
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (const void *) (src + i))));
    for (; i < n; ++i) dst[i] = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) src[i])));
}
static unsigned short enc_scalar(float f) { _Float16 h = (_Float16) f; unsigned short u; memcpy(&u, &h, 2); return u; }

int main(void)
{
    const int N = 1 << 20;
    float *x = malloc(sizeof(float) * N);
    unsigned short *a = malloc(2 * N), *b = malloc(2 * N);
    float *ya = malloc(sizeof(float) * N), *yb = malloc(sizeof(float) * N);
    srand(12345);
    for (int i = 0; i < N; ++i) {
        const double r = (double) rand() / RAND_MAX;
        /* K/V rows here have |value| up to ~100; cover that densely plus a wide tail and exact ties */
        if (i % 7 == 0)      x[i] = (float) ((r - 0.5) * 200.0);
        else if (i % 7 == 1) x[i] = (float) ((r - 0.5) * 2e-3);        /* near zero / denormal boundary */
        else if (i % 7 == 2) x[i] = (float) ((r - 0.5) * 6.0e4);       /* large */
        else if (i % 7 == 3) x[i] = (float) ((int) ((r - 0.5) * 20000)) + 0.5f;  /* f16 ties */
        else if (i % 7 == 4) x[i] = 1.0f / 3.0f;                       /* non-representable */
        else if (i % 7 == 5) x[i] = (float) pow(2.0, -24.0 + 30.0 * r); /* subnormal f16 range */
        else                 x[i] = (float) ((r - 0.5) * 2.0);
    }
    for (int i = 0; i < N; ++i) { a[i] = enc_scalar(x[i]); }
    enc_avx(b, x, N);
    dec_avx(ya, a, N);
    dec_avx(yb, b, N);
    long nbad = 0, nbadbits = 0, nbadround = 0;
    for (int i = 0; i < N; ++i) {
        float sa; _Float16 h = (_Float16) x[i]; sa = (float) h;
        if (a[i] != b[i]) ++nbadbits;
        if (memcmp(&ya[i], &yb[i], 4) != 0) ++nbad;
        if (memcmp(&ya[i], &sa, 4) != 0) ++nbadround;
    }
    printf("N=%d  enc bits differ=%ld  decoded differ=%ld  decode-vs-cast differ=%ld\n", N, nbadbits, nbad, nbadround);
    for (int i = 0, shown = 0; i < N && shown < 5; ++i)
        if (a[i] != b[i]) { printf("  enc: x=%.9g scalar=%04x avx=%04x\n", x[i], a[i], b[i]); ++shown; }
    printf("done\n");
    return 0;
}
