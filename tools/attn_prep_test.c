/* Gate for src/wubu_attn_prep.c */
#include "wubu_attn_prep.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float fr(void) { return (float) ((rand() / (double) RAND_MAX) * 2.0 - 1.0); }
static int fails = 0, total = 0;
static void chk(const char *w, int ok) { if (!ok) ++fails; ++total; printf("%-56s %s\n", w, ok ? "PASS" : "FAIL"); }

int main(void)
{
    srand(67);
    const int NH = 16, D = 256, NP = 64, RATIO = 4;
    float *g = malloc((size_t) D * 4), *x = malloc((size_t) NH * D * 4), *y = malloc((size_t) NH * D * 4);
    for (int i = 0; i < D; ++i) g[i] = 0.5f + fr() * 0.2f;
    for (size_t i = 0; i < (size_t) NH * D; ++i) x[i] = fr();

    memcpy(y, x, (size_t) NH * D * 4);
    wubu_rmsnorm_heads(y, NH, D, g, 1e-6f);
    double worst = 0.0;
    for (size_t i = 0; i < (size_t) NH * D; ++i) {
        double ss = 0.0;
        const int h = (int) (i / D);
        for (int k = 0; k < D; ++k) ss += (double) x[(size_t) h * D + k] * x[(size_t) h * D + k];
        const double want = (double) x[i] * (1.0 / sqrt(ss / D + 1e-6)) * (double) g[i % D];
        const double d = fabs(want - (double) y[i]);
        if (d > worst) worst = d;
    }
    chk("rmsnorm matches an independent evaluation", worst < 1e-5);

    /* property: scaling the input by a constant must not change the normalised output (that is what RMS means) */
    {
        float *a = malloc((size_t) NH * D * 4), *b = malloc((size_t) NH * D * 4);
        memcpy(a, x, (size_t) NH * D * 4);
        for (size_t i = 0; i < (size_t) NH * D; ++i) b[i] = x[i] * 7.5f;
        wubu_rmsnorm_heads(a, NH, D, g, 1e-6f);
        wubu_rmsnorm_heads(b, NH, D, g, 1e-6f);
        double md = 0.0;
        for (size_t i = 0; i < (size_t) NH * D; ++i) { double d = fabs((double) a[i] - (double) b[i]); if (d > md) md = d; }
        chk("scale invariance (x and 7.5x give the same output)", md < 1e-5);
        free(a); free(b);
    }

    /* pool */
    {
        const int NKV = 2, DK = 256;
        float *k = malloc((size_t) NP * NKV * DK * 4), *v = malloc((size_t) NP * NKV * DK * 4);
        for (size_t i = 0; i < (size_t) NP * NKV * DK; ++i) { k[i] = fr(); v[i] = fr(); }
        float *pk = malloc((size_t) (NP / RATIO + 1) * NKV * DK * 4), *pv = malloc((size_t) (NP / RATIO + 1) * NKV * DK * 4);
        const int n = wubu_kv_pool(k, v, NP, RATIO, pk, pv, NKV, DK);
        int ok = (n == NP / RATIO);
        for (int p = 0; p < n && ok; ++p)
            for (int h = 0; h < NKV && ok; ++h)
                for (int i = 0; i < DK && ok; ++i) {
                    double acc = 0.0;
                    for (int j = 0; j < RATIO; ++j) acc += (double) k[((size_t) (p * RATIO + j) * NKV + h) * DK + i];
                    if (fabs(acc / RATIO - (double) pk[((size_t) p * NKV + h) * DK + i]) > 1e-6) ok = 0;
                }
        chk("kv pool is the mean over each group of 4", ok);

        /* ragged tail: 10 positions at ratio 4 must give 2 pools and drop the remainder */
        const int n2 = wubu_kv_pool(k, v, 10, RATIO, pk, pv, NKV, DK);
        chk("ragged tail drops the remainder (10/4 -> 2)", n2 == 2);
        free(k); free(v); free(pk); free(pv);
    }
    printf("%s (%d/%d checks)\n", fails ? "ATTN PREP GATE FAILED" : "ATTN PREP GATE PASSED", fails, total);
    return fails ? 1 : 0;
}
