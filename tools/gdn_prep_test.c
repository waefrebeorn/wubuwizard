/* Gate for src/wubu_gdn_prep.c: float vs double reference, and conv-state carry across tokens. */
#include "wubu_gdn_prep.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float fr(void) { return (float) ((rand() / (double) RAND_MAX) * 2.0 - 1.0); }

static double rel(const float *a, const float *b, int n)
{
    double sc = 0.0, w = 0.0;
    for (int i = 0; i < n; ++i) if (fabs(b[i]) > sc) sc = fabs(b[i]);
    if (sc <= 0) sc = 1.0;
    for (int i = 0; i < n; ++i) { double d = fabs((double) a[i] - (double) b[i]) / sc; if (d > w) w = d; }
    return w;
}

int main(void)
{
    srand(5);
    int fails = 0, total = 0;
    struct { int kd, vd, dc, nk, dk; const char *label; } cs[] = {
        { 2048, 4096, 4, 16, 128, "Qwen4: 16 k-heads x128, 32 v-heads, conv 4 over 8192" },
        {   64,  128, 4,  4,  16, "small" },
        {   32,   32, 3,  4,   8, "conv 3" },
        {  128,  256, 2,  2,  64, "conv 2" },
    };
    for (size_t c = 0; c < sizeof(cs) / sizeof(cs[0]); ++c) {
        const int KD = cs[c].kd, VD = cs[c].vd, DC = cs[c].dc, NK = cs[c].nk, DK = cs[c].dk;
        const int conv_dim = 2 * KD + VD, qz = conv_dim + VD;
        const size_t nW = (size_t) DC * conv_dim, nSt = (size_t) (DC - 1) * conv_dim;
        float *w = malloc(nW * 4);
        for (size_t i = 0; i < nW; ++i) w[i] = fr();
        float *qkvz = malloc((size_t) qz * 4);
        for (int i = 0; i < qz; ++i) qkvz[i] = fr();

        /* two sequential tokens through both paths; carry must agree */
        float *s1 = calloc(nSt, 4), *s2 = calloc(nSt, 4);
        double worst = 0.0;
        for (int step = 0; step < 2; ++step) {
            float *q1 = malloc((size_t) KD * 4), *k1 = malloc((size_t) KD * 4), *v1 = malloc((size_t) VD * 4), *z1 = malloc((size_t) VD * 4);
            float *q2 = malloc((size_t) KD * 4), *k2 = malloc((size_t) KD * 4), *v2 = malloc((size_t) VD * 4), *z2 = malloc((size_t) VD * 4);
            wubu_gdn_prep(qkvz, w, s1, q1, k1, v1, z1, KD, VD, DC, NK, DK, 1e-6f);
            wubu_gdn_prep_ref(qkvz, w, s2, q2, k2, v2, z2, KD, VD, DC, NK, DK, 1e-6f);
            double d = rel(q1, q2, KD); if (d > worst) worst = d;
            d = rel(k1, k2, KD); if (d > worst) worst = d;
            d = rel(v1, v2, VD); if (d > worst) worst = d;
            d = rel(z1, z2, VD); if (d > worst) worst = d;
            d = rel(s1, s2, (int) nSt); if (d > worst) worst = d;
            free(q1); free(k1); free(v1); free(z1); free(q2); free(k2); free(v2); free(z2);
        }
        /* the split must be exact: v_out must equal the silu'd conv of channels [2*key_dim, conv_dim) */
        const int bad = (worst > 2e-6);
        printf("%-52s rel=%.3e  %s\n", cs[c].label, worst, bad ? "FAIL" : "PASS");
        if (bad) ++fails;
        ++total;
        free(w); free(qkvz); free(s1); free(s2);
    }
    printf("%s (%d/%d checks)\n", fails ? "GDN PREP GATE FAILED" : "GDN PREP GATE PASSED", fails, total);
    return fails ? 1 : 0;
}
