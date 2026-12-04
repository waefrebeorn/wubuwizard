/* Gate for src/wubu_moe.c against a double reference, plus the invariants routing must satisfy. */
#include "wubu_moe.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static float fr(void) { return (float) ((rand() / (double) RAND_MAX) * 2.0 - 1.0); }

int main(void)
{
    srand(11);
    int fails = 0, total = 0;
    struct { int ne, nu, ties; const char *label; } cs[] = {
        { 256, 8, 0, "Qwen4: 256 experts, top-8" },
        { 256, 8, 1, "Qwen4 with heavy ties (integer logits)" },
        {  32, 4, 0, "small" },
        {   8, 8, 0, "n_use == n_expert" },
        {   5, 1, 0, "top-1" },
    };
    for (size_t c = 0; c < sizeof(cs) / sizeof(cs[0]); ++c) {
        const int NE = cs[c].ne, NU = cs[c].nu, TI = cs[c].ties;
        float *lg = malloc((size_t) NE * 4), *sc = malloc((size_t) NE * 4);
        for (int i = 0; i < NE; ++i) lg[i] = TI ? (float) (rand() % 3) : fr() * 4.0f;
        int *i1 = malloc((size_t) NU * 4), *i2 = malloc((size_t) NU * 4);
        float *w1 = malloc((size_t) NU * 4), *w2 = malloc((size_t) NU * 4);
        const int ok = wubu_moe_route(lg, NE, NU, i1, w1, sc);
        wubu_moe_route_ref(lg, NE, NU, i2, w2);
        int bad = !ok;
        for (int i = 0; i < NU && !bad; ++i)
            if (i1[i] != i2[i] || fabs((double) w1[i] - (double) w2[i]) > 1e-6) bad = 1;
        /* invariants a wrong implementation breaks while still comparing equal to another wrong one */
        double ws = 0.0;
        for (int i = 0; i < NU; ++i) ws += w1[i];
        if (fabs(ws - 1.0) > 1e-5) bad = 1;
        for (int i = 1; i < NU; ++i) if (w1[i] > w1[i - 1] + 1e-7f) bad = 1;      /* descending */
        if (w1[0] < 0.0f || w1[0] > 1.0f) bad = 1;
        printf("%-40s wsum=%.6f  %s\n", cs[c].label, ws, bad ? "FAIL" : "PASS");
        if (bad) ++fails;
        ++total;
        free(lg); free(sc); free(i1); free(i2); free(w1); free(w2);
    }
    /* shared expert gate: sigmoid(dot) must be in (0,1) and match a direct evaluation */
    {
        const int NE = 2048;
        float *w = malloc(NE * 4), *x = malloc(NE * 4);
        for (int i = 0; i < NE; ++i) { w[i] = fr(); x[i] = fr(); }
        double d = 0.0;
        for (int i = 0; i < NE; ++i) d += (double) w[i] * x[i];
        const float want = (float) (1.0 / (1.0 + exp(-d)));
        const float got = wubu_moe_shexp_gate(w, x, NE);
        const int bad = (fabs((double) got - (double) want) > 1e-6) || got <= 0.0f || got >= 1.0f;
        printf("%-40s got=%.6f want=%.6f  %s\n", "shared-expert gate sigmoid(dot)", got, want, bad ? "FAIL" : "PASS");
        if (bad) ++fails;
        ++total;
        free(w); free(x);
    }
    printf("%s (%d/%d checks)\n", fails ? "MOE GATE FAILED" : "MOE GATE PASSED", fails, total);
    return fails ? 1 : 0;
}
