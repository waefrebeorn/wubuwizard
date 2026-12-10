/* test_kv_nvfp4.c -- gates for wubu_kv_nvfp4.c against an independent
 * double-precision reference (brute-force nearest over the format tables).
 * Checks: E2M1/E4M3 encode-decode tables, recipe round-trip error bounds,
 * zero/edge/saturating rows, gs picking. Exit 0 = all pass. */
#include "wubu_kv_nvfp4.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int nfail, nchk;
#define CHECK(cond, ...) do { ++nchk; if (!(cond)) { ++nfail; fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } } while (0)

/* Independent E4M3 decode via ldexp formulation. */
static double ref_e4m3(uint8_t b)
{
    const int s = (b >> 7) & 1, e = (b >> 3) & 15, m = b & 7;
    if (e == 15 && m == 7) return NAN;
    if (e == 0) return (s ? -1 : 1) * ldexp((double) m, -9);
    return (s ? -1 : 1) * ldexp(8.0 + m, e - 10);
}

/* Independent E2M1 encode: brute-force nearest magnitude, ties to even code. */
static uint8_t ref_e2m1(double v)
{
    static const double mag[8] = { 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    const int s = v < 0 ? 1 : 0;
    const double a = fabs(v);
    int best = 7;
    double bd = 1e300;
    for (int i = 0; i < 8; ++i) {
        double d = fabs(a - mag[i]);
        if (d < bd - 1e-12 || (fabs(d - bd) <= 1e-12 && (i % 2 == 0) && (best % 2 == 1))) { bd = d; best = i; }
    }
    return (uint8_t) ((s << 3) | best);
}

static unsigned long long rng = 88172645463325252ull;
static double rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (double) (rng >> 11) / 9007199254740992.0; }

int main(void)
{
    /* E2M1 table encode/decode exactness on representable values. */
    static const double mags[8] = { 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    for (int i = 0; i < 8; ++i) {
        CHECK(wubu_kv_e2m1_encode((float) mags[i]) == (uint8_t) i, "e2m1 enc %d", i);
        CHECK(wubu_kv_e2m1_encode((float) -mags[i]) == (uint8_t) (8 | i), "e2m1 enc neg %d", i);
        CHECK(fabsf(wubu_kv_e2m1_mag[i] - (float) mags[i]) == 0.0f, "e2m1 mag %d", i);
    }
    /* E2M1 nearest-even at every midpoint. */
    static const double mids[7] = { 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0 };
    for (int i = 0; i < 7; ++i) {
        const uint8_t got = wubu_kv_e2m1_encode((float) mids[i]);
        const uint8_t want = ref_e2m1(mids[i]);
        CHECK(got == want, "e2m1 midpoint %d got %d want %d", i, got, want);
    }
    CHECK(wubu_kv_e2m1_encode(100.0f) == 7, "e2m1 saturate +");
    CHECK(wubu_kv_e2m1_encode(-100.0f) == 15, "e2m1 saturate -");

    /* E4M3 decode vs independent reference, all 256 bytes. */
    for (int b = 0; b < 256; ++b) {
        const double got = wubu_kv_e4m3_decode((uint8_t) b);
        const double want = ref_e4m3((uint8_t) b);
        if (isnan(want)) CHECK(isnan(got), "e4m3 %d want NaN", b);
        else CHECK(fabs(got - want) <= 1e-12 * (1 + fabs(want)), "e4m3 dec %d got %g want %g", b, got, want);
    }
    /* E4M3 encode: round-trip on representable values + saturation. */
    for (int b = 0; b < 128; ++b) {
        const double v = ref_e4m3((uint8_t) b);
        if (isnan(v) || v == 0.0) continue;
        const uint8_t rt = wubu_kv_e4m3_encode((float) v);
        CHECK(rt == (uint8_t) b, "e4m3 rt %d got %d (v=%g)", b, rt, v);
    }
    CHECK(wubu_kv_e4m3_encode(500.0f) == 0x7E, "e4m3 saturate");
    CHECK(wubu_kv_e4m3_encode(448.0f) == 0x7E, "e4m3 max");
    CHECK(wubu_kv_e4m3_encode(0.0f) == 0, "e4m3 zero");
    /* nearest-even spot checks: 1.0 -> 0x38; ties at 1.0625 (between 1.0 code 0x38 and 1.125 code 0x39) -> even 0x38 */
    CHECK(wubu_kv_e4m3_encode(1.0f) == 0x38, "e4m3 1.0");
    CHECK(wubu_kv_e4m3_encode(1.0625f) == 0x38, "e4m3 tie-even down");
    CHECK(wubu_kv_e4m3_encode(1.1875f) == 0x3A, "e4m3 tie-even up");

    /* Row encode/decode vs independent double recipe. */
    enum { K = 256, ROWS = 64 };
    static float x[ROWS][K], y[ROWS][K];
    static uint8_t enc[ROWS][K / 2 + K / 16];
    for (int r = 0; r < ROWS; ++r)
        for (int j = 0; j < K; ++j) x[r][j] = (float) ((rnd() * 2 - 1) * pow(10.0, rnd() * 4 - 2));
    x[0][0] = 0.0f;                      /* exact zeros mixed in */
    for (int j = 0; j < 16; ++j) x[1][j] = 0.0f;   /* a zero block */
    const float gs = wubu_kv_nvfp4_pick_gs(&x[0][0], ROWS, K, 0.0f);
    CHECK(gs > 0.0f && isfinite(gs), "pick_gs sane %g", gs);
    double worst_rel = 0.0;
    for (int r = 0; r < ROWS; ++r) {
        CHECK(wubu_kv_nvfp4_encode_row(x[r], K, gs, enc[r]) == 0, "encode row %d", r);
        CHECK(wubu_kv_nvfp4_decode_row(enc[r], K, gs, y[r]) == 0, "decode row %d", r);
        /* independent recipe check on block 0 codes */
        {
            double amax = 0;
            for (int j = 0; j < 16; ++j) amax = fmax(amax, fabs((double) x[r][j]));
            const double sf_want = amax * (double) gs / 6.0;
            const double sf_got = (double) wubu_kv_e4m3_decode(enc[r][K / 2]);
            /* scale byte must be the E4M3 nearest of sf_want (within one ulp) */
            CHECK(fabs(sf_got - sf_want) <= fabs(sf_want) * 0.07 + 1e-12, "row %d sf got %g want %g", r, sf_got, sf_want);
            const double enc_f = amax == 0.0 ? 0.0 : 1.0 / (sf_got / (double) gs);
            for (int j = 0; j < 4; ++j) {
                const uint8_t byte = enc[r][j / 2];
                const uint8_t c = (j & 1) ? (uint8_t) (byte >> 4) : (uint8_t) (byte & 0xF);
                const uint8_t want_c = (uint8_t) (ref_e2m1((double) x[r][j] * enc_f) & 8) | (ref_e2m1((double) x[r][j] * enc_f) & 7);
                CHECK(c == want_c, "row %d code %d got %d want %d", r, j, c, want_c);
            }
        }
        double amax_row = 0;
        for (int j = 0; j < K; ++j) amax_row = fmax(amax_row, fabs((double) x[r][j]));
        for (int j = 0; j < K; ++j) {
            if (x[r][j] == 0.0f) { CHECK(y[r][j] == 0.0f, "zero stays zero row %d j %d", r, j); continue; }
            const double rel = fabs((double) y[r][j] - (double) x[r][j]) / amax_row;
            /* NVFP4 block-relative error bound: < 0.35 of block amax/row amax worst case;
             * assert the looser universal bound vs row amax. */
            if (rel > worst_rel) worst_rel = rel;
        }
    }
    CHECK(worst_rel < 0.20, "worst rel err vs row amax %.4f < 0.20", worst_rel);
    fprintf(stderr, "worst rel err vs row amax: %.4f\n", worst_rel);

    /* Bad args and sizes. */
    CHECK(wubu_kv_nvfp4_row_bytes(256) == (size_t) (128 + 16), "row bytes");
    CHECK(wubu_kv_nvfp4_row_bytes(15) == 0, "row bytes bad k");
    CHECK(wubu_kv_nvfp4_encode_row(x[0], 15, 1.0f, enc[0]) == -1, "encode bad k");
    CHECK(wubu_kv_nvfp4_encode_row(x[0], K, 0.0f, enc[0]) == -1, "encode bad gs");
    CHECK(wubu_kv_nvfp4_decode_row(enc[0], K, -1.0f, y[0]) == -1, "decode bad gs");

    /* gs pick: larger tensor amax -> smaller gs; cap respected. */
    float big[16] = { 0 };
    big[3] = 1000.0f;
    const float g1 = wubu_kv_nvfp4_pick_gs(big, 1, 16, 0.0f);
    CHECK(fabsf(g1 - 2688.0f / 1000.0f) < 1e-3, "pick gs value %g", g1);
    const float g2 = wubu_kv_nvfp4_pick_gs(big, 1, 16, 1.0f);
    CHECK(g2 <= 1.0f, "pick gs cap %g", g2);
    const float gz = wubu_kv_nvfp4_pick_gs(big, 1, 16, 0.0f);
    float zero[16] = { 0 };
    CHECK(wubu_kv_nvfp4_pick_gs(zero, 1, 16, 0.0f) == 1.0f, "pick gs zero tensor");
    (void) gz;

    printf("test_kv_nvfp4: %d checks, %d failed\n", nchk, nfail);
    return nfail ? 1 : 0;
}
