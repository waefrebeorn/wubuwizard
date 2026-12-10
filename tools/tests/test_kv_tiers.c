/* test_kv_tiers.c -- gates for the water-filling tier solver (wubu_kv_tiers.c).
 * Hand-computed cases from the published defaults:
 * costs {1, .25, 1/16, 1/64}, utils {1, .85, .50, .20}
 * r32 = .30/.046875 = 6.4, r21 = .35/.1875 = 1.8667, r10 = .15/.75 = 0.2. */
#include "wubu_kv_tiers.h"

#include <math.h>
#include <stdio.h>

static int g_pass, g_fail;
#define CHECK(cond, ...) do { \
    if (cond) { ++g_pass; } else { ++g_fail; \
        fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } \
} while (0)

static const double C4[4] = { 1.0, 0.25, 1.0 / 16.0, 1.0 / 64.0 };
static const double U4[4] = { 1.0, 0.85, 0.50, 0.20 };

int main(void)
{
    /* diminishing-returns validation */
    {
        double sc[2] = { 1.0, 1.0 };
        const double bad_u[4] = { 1.0, 0.4, 0.5, 0.2 };   /* r21 < r10 */
        const double bad_c[4] = { 1.0, 1.0, 0.5, 0.1 };   /* equal costs */
        int8_t t[2];
        CHECK(wubu_kv_tiers_solve(sc, 2, 1.0, C4, bad_u, t, NULL, NULL, NULL) == -1, "bad utils must decline");
        CHECK(wubu_kv_tiers_solve(sc, 2, 1.0, bad_c, U4, t, NULL, NULL, NULL) == -1, "bad costs must decline");
        CHECK(wubu_kv_tiers_solve(NULL, 2, 1.0, C4, U4, t, NULL, NULL, NULL) == -1, "NULL scores must decline");
        CHECK(wubu_kv_tiers_solve(sc, 0, 1.0, C4, U4, t, NULL, NULL, NULL) == 0, "n=0 ok");
    }
    /* budget extremes */
    {
        double sc[3] = { 0.9, 0.5, 0.1 };
        int8_t t[3];
        double lam, cost, util;
        CHECK(wubu_kv_tiers_solve(sc, 3, 100.0, C4, U4, t, &lam, &cost, &util) == 0, "huge budget solves");
        CHECK(t[0] == 0 && t[1] == 0 && t[2] == 0, "huge budget -> all tier0 (%d %d %d)", t[0], t[1], t[2]);
        CHECK(lam == 0.0 && fabs(cost - 3.0) < 1e-12, "huge budget lam/cost (%g %g)", lam, cost);
        CHECK(wubu_kv_tiers_solve(sc, 3, 0.0, C4, U4, t, &lam, &cost, &util) == 0, "zero budget solves");
        CHECK(t[0] == 3 && t[1] == 3 && t[2] == 3, "zero budget -> all tier3");
        CHECK(isinf(lam), "zero budget lam=inf (%g)", lam);
    }
    /* hand case: scores {1.0, 0.1}, budget 1.0.
     * ratios: e0 6.4/1.8667/0.2, e1 0.64/0.18667/0.02; dcosts .046875/.1875/.75.
     * rem=1-2/64=.96875: take 6.4, 1.8667, 0.64, skip 0.2 (dc .75 > rem .6875),
     * take 0.18667, skip 0.02. Tiers {1,1}, cost .5, util .85*1.1=.935, lam=.18667. */
    {
        double sc[2] = { 1.0, 0.1 };
        int8_t t[2] = { -1, -1 };
        double lam, cost, util;
        CHECK(wubu_kv_tiers_solve(sc, 2, 1.0, C4, U4, t, &lam, &cost, &util) == 0, "hand case solves");
        CHECK(t[0] == 1 && t[1] == 1, "hand tiers (%d,%d) want (1,1)", t[0], t[1]);
        CHECK(fabs(cost - 0.5) < 1e-12, "hand cost %g want .5", cost);
        CHECK(fabs(util - 0.935) < 1e-9, "hand util %g want .935", util);
        CHECK(fabs(lam - 0.1 * (0.35 / 0.1875)) < 1e-9, "hand lam %g", lam);
    }
    /* nothing fits: budget = min + 0.01, cheapest upgrade costs .046875.
     * lambda* = first rejected ratio in scan order = max ratio = 6.4. */
    {
        double sc[2] = { 1.0, 0.1 };
        int8_t t[2] = { -1, -1 };
        double lam, cost, util;
        const double budget = 2.0 / 64.0 + 0.01;
        CHECK(wubu_kv_tiers_solve(sc, 2, budget, C4, U4, t, &lam, &cost, &util) == 0, "nofit solves");
        CHECK(t[0] == 3 && t[1] == 3, "nofit tiers stay 3 (%d,%d)", t[0], t[1]);
        CHECK(fabs(lam - 6.4) < 1e-9, "nofit lam %g want 6.4", lam);
        CHECK(fabs(util - (1.0 + 0.1) * 0.20) < 1e-9, "nofit util %g", util);
    }
    /* random scores: budget respected, utility between floor and ceiling */
    {
        enum { N = 257 };
        double sc[N];
        unsigned st = 0xBADC0DEu;
        double slo = 0.0;
        for (int i = 0; i < N; ++i) {
            st = st * 1664525u + 1013904223u;
            sc[i] = ((st >> 8) & 0xFFFF) / 65536.0;
            slo += sc[i];
        }
        int8_t t[N];
        double lam, cost, util;
        const double budget = 20.0;
        CHECK(wubu_kv_tiers_solve(sc, N, budget, C4, U4, t, &lam, &cost, &util) == 0, "rand solves");
        CHECK(cost <= budget + 1e-9, "rand cost %g over budget %g", cost, budget);
        CHECK(util >= slo * U4[3] - 1e-9 && util <= slo * U4[0] + 1e-9, "rand util %g outside [%g,%g]", util, slo * U4[3], slo * U4[0]);
        for (int i = 0; i < N; ++i) CHECK(t[i] >= 0 && t[i] <= 3, "rand tier[%d]=%d", i, t[i]);
    }
    /* Sched A group sizes */
    CHECK(wubu_kv_sched_a_group(0, 40) == 32, "sched layer0 -> 32");
    CHECK(wubu_kv_sched_a_group(39, 40) == 32, "sched last -> 32");
    CHECK(wubu_kv_sched_a_group(24, 40) == 16, "sched mid (24/39=.615) -> 16");
    CHECK(wubu_kv_sched_a_group(35, 40) == 16, "sched 35/39=.897 -> 16");
    CHECK(wubu_kv_sched_a_group(36, 40) == 32, "sched 36/39=.923 -> 32");
    CHECK(wubu_kv_sched_a_group(21, 40) == 32, "sched 21/39=.538 -> 32");

    printf("test_kv_tiers: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail != 0;
}
