/* wubu_kv_nvfp4.c -- NVFP4 encode/decode, own implementation of the NVIDIA
 * recipe (see header). Nearest-even rounding everywhere, saturating ranges:
 * E2M1 codes saturate at +-6, E4M3 scales at 448. */
#include "wubu_kv_nvfp4.h"

#include <float.h>
#include <math.h>
#include <string.h>

const float wubu_kv_e2m1_mag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };

float wubu_kv_e4m3_decode(uint8_t b)
{
    const int s = (b >> 7) & 1;
    const int e = (b >> 3) & 0xF;
    const int m = b & 7;
    if (e == 15 && m == 7) return NAN;
    double v;
    if (e == 0) v = (m / 8.0) * pow(2.0, -6);          /* subnormal: (m/8) * 2^-6 */
    else v = (1.0 + m / 8.0) * pow(2.0, (double) e - 7);
    return (float) (s ? -v : v);
}

/* Round to nearest-even integer of v / quantum in units of the last ulp. */
static int rne_int(double v)
{
    double fl = floor(v);
    double frac = v - fl;
    long long i = (long long) fl;
    if (frac > 0.5) return (int) (i + 1);
    if (frac < 0.5) return (int) i;
    return (int) ((i & 1LL) ? i + 1 : i);   /* tie: to even */
}

uint8_t wubu_kv_e4m3_encode(float v)
{
    if (isnan(v)) return 0x7F;
    if (v == 0.0f) return 0x00;
    const int s = signbit(v) ? 1 : 0;
    const double a = fabs((double) v);
    if (a >= 448.0) return (uint8_t) ((s << 7) | 0x7E);
    int e;
    double m = frexp(a, &e);              /* a = m * 2^e, m in [0.5,1) */
    e -= 1;                               /* unbiased exponent of the [1,2) form */
    /* value = (1 + f/8) * 2^e  <=>  mantissa units */
    if (e < -6) {                          /* subnormal range: ulp = 2^-9 */
        int q = rne_int(a * 512.0);        /* units of 2^-9 */
        if (q > 7) q = 7;
        if (q < 0) q = 0;
        return (uint8_t) ((s << 7) | q);
    }
    if (e > 8) return (uint8_t) ((s << 7) | 0x7E);
    double frac = (m * 2.0 - 1.0) * 8.0;   /* mantissa bits value */
    int q = rne_int(frac);
    if (q == 8) { q = 0; ++e; if (e > 8) return (uint8_t) ((s << 7) | 0x7E); }
    return (uint8_t) ((s << 7) | ((e + 7) << 3) | q);
}

uint8_t wubu_kv_e2m1_encode(float v)
{
    if (isnan(v)) return 0;
    const int s = signbit(v) ? 1 : 0;
    const double a = fabs((double) v);
    if (a > 5.0) return (uint8_t) ((s << 3) | 7);   /* saturate at 6 (a==5 is a tie -> even code 6) */
    /* nearest magnitude by midpoint thresholds, ties to even code index */
    static const double mid[7] = { 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0 };
    int idx = 0;
    while (idx < 7 && a > mid[idx]) ++idx;
    if (idx < 7 && a == mid[idx] && (idx & 1)) ++idx;   /* tie at midpoint: choose even */
    /* idx is now the magnitude code: a in (mid[idx-1], mid[idx]) -> code idx,
     * a == mid[idx] with idx odd already bumped to even idx+1. */
    if (idx > 7) idx = 7;
    return (uint8_t) ((s << 3) | idx);
}

size_t wubu_kv_nvfp4_row_bytes(int k)
{
    if (k <= 0 || (k % 16) != 0) return 0;
    return (size_t) (k / 2 + k / 16);
}

float wubu_kv_nvfp4_pick_gs(const float *x, int n_rows, int k, float gs_cap)
{
    if (!x || n_rows <= 0 || k <= 0) return 1.0f;
    double amax = 0.0;
    const float *p = x;
    for (int i = 0; i < n_rows * k; ++i) {
        double a = fabs((double) *p++);
        if (a > amax) amax = a;
    }
    if (amax == 0.0) return 1.0f;
    double gs = 2688.0 / amax;             /* largest block scale lands at 448 */
    if (gs_cap > 0.0f && gs > (double) gs_cap) gs = gs_cap;
    return (float) gs;
}

int wubu_kv_nvfp4_encode_row(const float *x, int k, float gs, uint8_t *out)
{
    if (!x || !out || k <= 0 || (k % 16) != 0 || !(gs > 0.0f) || !isfinite(gs)) return -1;
    uint8_t *codes = out;
    uint8_t *scales = out + k / 2;
    const double inv_gs = 1.0 / (double) gs;
    for (int b = 0; b < k; b += 16) {
        double amax = 0.0;
        for (int j = 0; j < 16; ++j) {
            double a = fabs((double) x[b + j]);
            if (a > amax) amax = a;
        }
        const float sf_f = (float) (amax * (double) gs * (1.0 / 6.0));
        const uint8_t sf = wubu_kv_e4m3_encode(sf_f);
        scales[b / 16] = sf;
        const double sf_v = (double) wubu_kv_e4m3_decode(sf);
        double enc = (sf_v == 0.0) ? FLT_MAX : 1.0 / (sf_v * inv_gs);
        if (enc > (double) FLT_MAX) enc = (double) FLT_MAX;
        /* zero block: amax 0 -> sf 0 -> enc inf -> codes saturate; force zeros instead */
        if (amax == 0.0) enc = 0.0;
        for (int j = 0; j < 16; j += 2) {
            const uint8_t c0 = wubu_kv_e2m1_encode((float) ((double) x[b + j] * enc));
            const uint8_t c1 = wubu_kv_e2m1_encode((float) ((double) x[b + j + 1] * enc));
            codes[(b + j) / 2] = (uint8_t) (c0 | (c1 << 4));
        }
    }
    return 0;
}

int wubu_kv_nvfp4_decode_row(const uint8_t *in, int k, float gs, float *out)
{
    if (!in || !out || k <= 0 || (k % 16) != 0 || !(gs > 0.0f) || !isfinite(gs)) return -1;
    const uint8_t *codes = in;
    const uint8_t *scales = in + k / 2;
    const double inv_gs = 1.0 / (double) gs;
    for (int b = 0; b < k; b += 16) {
        const double sf = (double) wubu_kv_e4m3_decode(scales[b / 16]);
        const double mul = sf * inv_gs;
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = codes[(b + j) / 2];
            const uint8_t c = (j & 1) ? (uint8_t) (byte >> 4) : (uint8_t) (byte & 0xF);
            double v = wubu_kv_e2m1_mag[c & 7] * mul;
            out[b + j] = (float) ((c & 8) ? -v : v);
        }
    }
    return 0;
}
