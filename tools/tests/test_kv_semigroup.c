/* test_kv_semigroup.c -- gates for semigroup parent composition:
 * exact mass conservation (M1+M2 == G*Cb), simplex weights, G=1 identity,
 * and the semigroup property: parent-from-raw == weighted merge of child
 * slots computed independently through wubu_dualslot_apply. */
#include "wubu_kv_semigroup.h"
#include "wubu_kv_dualslot.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass, g_fail;
#define CHECK(cond, ...) do { \
    if (cond) { ++g_pass; } else { ++g_fail; \
        fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } \
} while (0)

static unsigned g_st = 0x5EED1234u;
static float frand(void)
{
    g_st = g_st * 1664525u + 1013904223u;
    return ((g_st >> 8) & 0xFFFF) / 65536.0f * 8.0f - 4.0f;
}

int main(void)
{
    enum { CB = 32, G = 16, D = 8 };
    const int N = G * CB;
    wubu_dualslot_t *ch = (wubu_dualslot_t *) calloc(G, sizeof(wubu_dualslot_t));
    float *K = (float *) malloc(sizeof(float) * (size_t) N * D);
    float *V = (float *) malloc(sizeof(float) * (size_t) N * D);
    float *PP1 = (float *) malloc(sizeof(float) * (size_t) N);
    float *PP2 = (float *) malloc(sizeof(float) * (size_t) N);
    CHECK(ch && K && V && PP1 && PP2, "alloc");
    for (int c = 0; c < G; ++c) {
        float lg[CB];
        for (int i = 0; i < CB; ++i) lg[i] = frand();
        CHECK(wubu_dualslot_compute(lg, CB, 1.0, &ch[c]) == 0, "child %d compute", c);
    }
    for (int i = 0; i < N * D; ++i) { K[i] = frand(); V[i] = frand(); }

    double M1, M2;
    CHECK(wubu_kv_semigroup_compose(ch, G, PP1, PP2, &M1, &M2) == 0, "compose");
    CHECK(fabs(M1 + M2 - (double) N) < 1e-9, "mass conservation M1+M2=%g want %d", M1 + M2, N);
    double s1 = 0, s2 = 0;
    for (int i = 0; i < N; ++i) { s1 += PP1[i]; s2 += PP2[i]; }
    CHECK(fabs(s1 - 1.0) < 1e-5, "parent p1 sum %g", s1);
    CHECK(fabs(s2 - 1.0) < 1e-5, "parent p2 sum %g", s2);
    for (int i = 0; i < N; ++i)
        CHECK(PP1[i] >= 0.0f && PP2[i] >= 0.0f, "parent weight[%d] negative (%g,%g)", i, PP1[i], PP2[i]);

    /* semigroup property: parent-from-raw == mass-weighted merge of child slots */
    float pk1[D], pv1[D], pk2[D], pv2[D];
    CHECK(wubu_kv_semigroup_apply(PP1, PP2, N, K, V, D, pk1, pv1, pk2, pv2) == 0, "parent apply");
    double rk1[D] = {0}, rv1[D] = {0}, rk2[D] = {0}, rv2[D] = {0};
    for (int c = 0; c < G; ++c) {
        float ck1[D], cv1[D], ck2[D], cv2[D];
        CHECK(wubu_dualslot_apply(&ch[c], K + (size_t) c * CB * D, V + (size_t) c * CB * D, D,
                                  ck1, cv1, ck2, cv2) == 0, "child %d apply", c);
        const double w1 = ch[c].m1 / M1, w2 = ch[c].m2 / M2;
        for (int d = 0; d < D; ++d) {
            rk1[d] += w1 * ck1[d]; rv1[d] += w1 * cv1[d];
            rk2[d] += w2 * ck2[d]; rv2[d] += w2 * cv2[d];
        }
    }
    for (int d = 0; d < D; ++d) {
        CHECK(fabs(pk1[d] - (float) rk1[d]) < 1e-4, "semigroup k1[d=%d] %g vs %g", d, pk1[d], rk1[d]);
        CHECK(fabs(pv1[d] - (float) rv1[d]) < 1e-4, "semigroup v1[d=%d] %g vs %g", d, pv1[d], rv1[d]);
        CHECK(fabs(pk2[d] - (float) rk2[d]) < 1e-4, "semigroup k2[d=%d] %g vs %g", d, pk2[d], rk2[d]);
        CHECK(fabs(pv2[d] - (float) rv2[d]) < 1e-4, "semigroup v2[d=%d] %g vs %g", d, pv2[d], rv2[d]);
    }

    /* G=1 degenerates to the child itself */
    {
        double m1, m2;
        CHECK(wubu_kv_semigroup_compose(ch, 1, PP1, PP2, &m1, &m2) == 0, "G=1 compose");
        CHECK(fabs(m1 - ch[0].m1) < 1e-12 && fabs(m2 - ch[0].m2) < 1e-12, "G=1 masses (%g,%g) vs (%g,%g)", m1, m2, ch[0].m1, ch[0].m2);
        int same = 1;
        for (int i = 0; i < CB; ++i) if (PP1[i] != ch[0].p1[i] || PP2[i] != ch[0].p2[i]) same = 0;
        CHECK(same, "G=1 weights identical to child");
    }
    /* bad args decline */
    CHECK(wubu_kv_semigroup_compose(ch, 0, PP1, PP2, &M1, &M2) == -1, "G=0 declines");
    CHECK(wubu_kv_semigroup_compose(NULL, G, PP1, PP2, &M1, &M2) == -1, "NULL children declines");
    CHECK(wubu_kv_semigroup_apply(NULL, PP2, N, K, V, D, pk1, pv1, pk2, pv2) == -1, "NULL p1 declines");

    for (int c = 0; c < G; ++c) wubu_dualslot_free(&ch[c]);
    free(ch); free(K); free(V); free(PP1); free(PP2);
    printf("test_kv_semigroup: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail != 0;
}
