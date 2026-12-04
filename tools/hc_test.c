/* Gate for src/wubu_hc.c */
#include "wubu_hc.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static float fr(void) { return (float) ((rand() / (double) RAND_MAX) * 2.0 - 1.0); }

int main(void)
{
    srand(17);
    int fails = 0, total = 0;
    struct { int ne, hc, lr; const char *label; } cs[] = {
        { 2048, 4, 256, "Qwen4 hyper-connection (2048 x 4 streams, rank 256)" },
        {   16, 4,   8, "small" },
        {    8, 2,   4, "hc 2" },
        {    6, 3,   5, "hc 3, odd" },
    };
    for (size_t c = 0; c < sizeof(cs) / sizeof(cs[0]); ++c) {
        const int NE = cs[c].ne, HC = cs[c].hc, LR = cs[c].lr;
        const int hc_dim = HC * NE;
        const size_t nX = (size_t) HC * NE, nW = (size_t) (LR + HC) * hc_dim, nU = (size_t) hc_dim * LR;
        float *x = malloc(nX * 4), *gam = malloc((size_t) NE * HC * 4), *wd = malloc(nW * 4), *wu = malloc(nU * 4);
        for (size_t i = 0; i < nX; ++i) x[i] = fr();
        for (size_t i = 0; i < (size_t) NE * HC; ++i) gam[i] = fr();
        for (size_t i = 0; i < nW; ++i) wd[i] = fr() * 0.05f;
        for (size_t i = 0; i < nU; ++i) wu[i] = fr() * 0.05f;
        float *m1 = malloc((size_t) NE * 4), *m2 = malloc((size_t) NE * 4), *i1 = malloc((size_t) HC * 4), *i2 = malloc((size_t) HC * 4);
        const size_t nscr = nX + (size_t) (LR + HC) + LR + hc_dim + 8;
        float *s1 = malloc(nscr * 4), *s2 = malloc(nscr * 8);
        wubu_hc_mix(x, gam, wd, wu, m1, i1, s1, NE, HC, LR, 1e-6f);
        wubu_hc_mix_ref(x, gam, wd, wu, m2, i2, s2, NE, HC, LR, 1e-6f);
        double sc = 0.0, w = 0.0, iw = 0.0;
        for (int i = 0; i < NE; ++i) if (fabs(m2[i]) > sc) sc = fabs(m2[i]);
        if (sc <= 0) sc = 1.0;
        for (int i = 0; i < NE; ++i) { double d = fabs(m1[i] - m2[i]) / sc; if (d > w) w = d; }
        double isc = 1.0;
        for (int s = 0; s < HC; ++s) { double d = fabs(i1[s] - i2[s]) / isc; if (d > iw) iw = d; }

        /* combine: zero injection must be a plain residual add; per-stream weight must scale the block output */
        float *res = malloc(nX * 4), *bo = malloc((size_t) NE * 4), *out = malloc(nX * 4), *inj = calloc(HC, 4);
        for (size_t i = 0; i < nX; ++i) res[i] = fr();
        for (int i = 0; i < NE; ++i) bo[i] = fr();
        wubu_hc_combine(res, bo, inj, out, NE, HC);
        int cbad = 0;
        for (size_t i = 0; i < nX; ++i) if (fabs(out[i] - (res[i] + bo[i % NE])) > 1e-6f) { cbad = 1; break; }
        for (int s = 0; s < HC; ++s) inj[s] = fr() * 2.0f;
        wubu_hc_combine(res, bo, inj, out, NE, HC);
        for (int s = 0; s < HC && !cbad; ++s) {
            const double ww = 2.0 / (1.0 + exp(-(double) inj[s]));
            for (int i = 0; i < NE; ++i) {
                const double want = (double) res[(size_t) s * NE + i] + (double) bo[i] * ww;
                if (fabs((double) out[(size_t) s * NE + i] - want) > 1e-5) { cbad = 1; break; }
            }
        }
        const int bad = (w > 1e-5 || iw > 1e-5 || cbad);
        printf("%-46s mix_rel=%.3e inj_abs=%.3e combine=%s  %s\n", cs[c].label, w, iw,
               cbad ? "FAIL" : "ok", bad ? "FAIL" : "PASS");
        if (bad) ++fails;
        ++total;
        free(x); free(gam); free(wd); free(wu); free(m1); free(m2); free(i1); free(i2); free(s1); free(s2);
        free(res); free(bo); free(out); free(inj);
    }
    printf("%s (%d/%d checks)\n", fails ? "HC GATE FAILED" : "HC GATE PASSED", fails, total);
    return fails ? 1 : 0;
}
