/* Gate for src/wubu_gdn.c: float delta rule vs double reference, plus state carry. */
#include "wubu_gdn.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float fr(void) { return (float) ((rand() / (double) RAND_MAX) * 2.0 - 1.0); }

int main(void)
{
    srand(31);
    struct { int nv, nk, dk, dv; const char *label; } cs[] = {
        { 32, 16, 128, 128, "Qwen4: 32 v-heads, 16 k-heads, 128x128" },
        {  4,  2,  16,  16, "small" },
        {  8,  8,  32,  32, "ratio 1" },
        {  1,  1,   4,   4, "single head" },
    };
    int fails = 0, total = 0;
    for (size_t c = 0; c < sizeof(cs) / sizeof(cs[0]); ++c) {
        const int NV = cs[c].nv, NK = cs[c].nk, DK = cs[c].dk, DV = cs[c].dv;
        const size_t nq = (size_t) NK * DK, nv = (size_t) NV * DV, nst = (size_t) NV * DV * DK;
        float *q = malloc(nq * 4), *k = malloc(nq * 4), *v = malloc(nv * 4), *z = malloc(nv * 4);
        float *b = malloc(NV * 4), *a = malloc(NV * 4), *al = malloc(NV * 4), *db = malloc(NV * 4);
        float *y1 = malloc(nv * 4), *o1 = malloc(nv * 4), *y2 = malloc(nv * 4), *o2 = malloc(nv * 4);
        float *s1 = malloc(nst * 4), *s2 = malloc(nst * 4);
        for (size_t i = 0; i < nq; ++i) { q[i] = fr(); k[i] = fr(); }
        for (size_t i = 0; i < nv; ++i) { v[i] = fr(); z[i] = fr(); }
        for (int i = 0; i < NV; ++i) { b[i] = fr(); a[i] = fr(); al[i] = -1.0f + 0.5f * fr(); db[i] = fr() * 0.3f; }
        memset(s1, 0, nst * 4); memset(s2, 0, nst * 4);
        const float qs = 1.0f / sqrtf((float) DK);

        wubu_gdn_step(q, k, v, z, b, a, al, db, s1, y1, o1, NV, NK, DK, DV, qs);
        wubu_gdn_step_ref(q, k, v, z, b, a, al, db, s2, y2, o2, NV, NK, DK, DV, qs);
        double scale = 0.0;
        for (size_t i = 0; i < nv; ++i) if (fabs(o2[i]) > scale) scale = fabs(o2[i]);
        if (scale <= 0) scale = 1.0;
        double worst = 0.0;
        for (size_t i = 0; i < nv; ++i) { double d = fabs(o1[i] - o2[i]) / scale; if (d > worst) worst = d; }
        double sworst = 0.0;
        for (size_t i = 0; i < nst; ++i) { double d = fabs((double) s1[i] - (double) s2[i]); if (d > sworst) sworst = d; }

        /* CARRY: two sequential steps, float vs ref. The previous version re-ran the SAME step from the updated
         * state and compared against the first output -- that can never match, because the second step applies the
         * delta again. A carry test must advance BOTH paths and compare like with like. */
        int carry_bad = 0;
        {
            float *ya = malloc(nv * 4), *oa = malloc(nv * 4), *yb = malloc(nv * 4), *ob = malloc(nv * 4);
            wubu_gdn_step(q, k, v, z, b, a, al, db, s1, ya, oa, NV, NK, DK, DV, qs);
            wubu_gdn_step_ref(q, k, v, z, b, a, al, db, s2, yb, ob, NV, NK, DK, DV, qs);
            for (size_t i = 0; i < nv; ++i)
                if (fabs(oa[i] - ob[i]) > 5e-5f * (fabs(ob[i]) + 1.0f)) { carry_bad = 1; break; }
            free(ya); free(oa); free(yb); free(ob);
        }
        const int bad = (worst > 5e-5 || sworst > 5e-5 || carry_bad);
        printf("%-42s out_rel=%.3e  state_abs=%.3e  %s\n", cs[c].label, worst, sworst, bad ? "FAIL" : "PASS");
        if (bad) ++fails;
        ++total;
        free(q); free(k); free(v); free(z); free(b); free(a); free(al); free(db);
        free(y1); free(o1); free(y2); free(o2); free(s1); free(s2);
    }
    printf("%s (%d/%d checks)\n", fails ? "GDN GATE FAILED" : "GDN GATE PASSED", fails, total);
    return fails ? 1 : 0;
}
