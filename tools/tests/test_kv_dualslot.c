/* test_kv_dualslot.c -- equation-level gates for the PHOTON/Lux dual-slot split
 * (wubu_kv_dualslot.c). Checks the algebraic invariants the compression relies
 * on: exact mass conservation (m1+m2 == Cb to f64 rounding), alpha in [0,1],
 * p1/p2 on the simplex, uniform/peak limiting cases, and slot application. */
#include "wubu_kv_dualslot.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int g_pass, g_fail;
#define CHECK(cond, ...) do { \
    if (cond) { ++g_pass; } else { ++g_fail; \
        fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } \
} while (0)

static double dsum(const float *x, int n) { double s = 0; for (int i = 0; i < n; ++i) s += x[i]; return s; }

static void check_invariants(const wubu_dualslot_t *w, const char *tag)
{
    CHECK(fabs(w->m1 + w->m2 - (double) w->cb) < 1e-9, "%s: mass %g+%g != cb %d", tag, w->m1, w->m2, w->cb);
    CHECK(fabs(dsum(w->p1, w->cb) - 1.0) < 1e-5, "%s: p1 sum %g", tag, dsum(w->p1, w->cb));
    CHECK(fabs(dsum(w->p2, w->cb) - 1.0) < 1e-5, "%s: p2 sum %g", tag, dsum(w->p2, w->cb));
    CHECK(w->m1 >= 1.0 - 1e-9 && w->m2 >= 1.0 - 1e-9, "%s: mass below 1 (m1=%g m2=%g)", tag, w->m1, w->m2);
    CHECK(w->m1 <= (double) (w->cb - 1) + 1e-9 && w->m2 <= (double) (w->cb - 1) + 1e-9,
          "%s: mass above cb-1 (m1=%g m2=%g)", tag, w->m1, w->m2);
    for (int i = 0; i < w->cb; ++i)
        CHECK(w->alpha[i] >= 0.0f && w->alpha[i] <= 1.0f, "%s: alpha[%d]=%g out of [0,1]", tag, i, w->alpha[i]);
}

int main(void)
{
    /* uniform logits: pi = 1/cb -> m2 clipped to cb-1, alpha = (cb-1)/cb everywhere */
    {
        enum { CB = 32 };
        float lg[CB];
        for (int i = 0; i < CB; ++i) lg[i] = 0.0f;
        wubu_dualslot_t w;
        CHECK(wubu_dualslot_compute(lg, CB, 1.0, &w) == 0, "uniform compute");
        check_invariants(&w, "uniform");
        CHECK(fabs(w.m2 - (CB - 1)) < 1e-6, "uniform m2=%g want %d", w.m2, CB - 1);
        CHECK(fabs(w.m1 - 1.0) < 1e-6, "uniform m1=%g want 1", w.m1);
        for (int i = 0; i < CB; ++i) {
            CHECK(fabsf(w.alpha[i] - (float) (CB - 1) / CB) < 1e-6, "uniform alpha[%d]=%g", i, w.alpha[i]);
            CHECK(fabsf(w.p1[i] - 1.0f / CB) < 1e-6, "uniform p1[%d]=%g", i, w.p1[i]);
            CHECK(fabsf(w.p2[i] - 1.0f / CB) < 1e-6, "uniform p2[%d]=%g", i, w.p2[i]);
        }
        wubu_dualslot_free(&w);
    }
    /* one hot peak: m2 -> 1, slot2 = the peak token, slot1 = flat background over the rest */
    {
        enum { CB = 32, PK = 5 };
        float lg[CB];
        for (int i = 0; i < CB; ++i) lg[i] = 0.0f;
        lg[PK] = 20.0f;
        wubu_dualslot_t w;
        CHECK(wubu_dualslot_compute(lg, CB, 1.0, &w) == 0, "peak compute");
        check_invariants(&w, "peak");
        CHECK(w.m2 < 1.01, "peak m2=%g want ~1", w.m2);
        CHECK(w.p2[PK] > 0.999, "peak p2[peak]=%g want ~1", w.p2[PK]);
        CHECK(fabsf(w.p1[PK]) < 1e-4, "peak p1[peak]=%g want ~0", w.p1[PK]);
        for (int i = 0; i < CB; ++i) if (i != PK)
            CHECK(fabsf(w.p1[i] - 1.0f / (CB - 1)) < 1e-4, "peak p1[%d]=%g want ~1/31", i, w.p1[i]);
        wubu_dualslot_free(&w);
    }
    /* deterministic pseudo-random logits across block sizes: invariants hold */
    {
        unsigned st = 0xC0FFEE11u;
        const int cbs[] = { 2, 3, 16, 32, 64, 256 };
        for (unsigned ci = 0; ci < sizeof cbs / sizeof cbs[0]; ++ci) {
            const int cb = cbs[ci];
            float *lg = (float *) malloc(sizeof(float) * (size_t) cb);
            for (int i = 0; i < cb; ++i) {
                st = st * 1664525u + 1013904223u;
                lg[i] = ((st >> 8) & 0xFFFF) / 65536.0f * 8.0f - 4.0f;
            }
            wubu_dualslot_t w;
            CHECK(wubu_dualslot_compute(lg, cb, 0.7, &w) == 0, "rand cb=%d compute", cb);
            check_invariants(&w, "rand");
            /* alpha sums back to the exact masses */
            CHECK(fabs(dsum(w.alpha, cb) - w.m2) < 1e-5, "rand cb=%d sum(alpha)=%g m2=%g", cb, dsum(w.alpha, cb), w.m2);
            wubu_dualslot_free(&w);
            free(lg);
        }
    }
    /* bad args decline */
    {
        float lg[4] = { 0, 0, 0, 0 };
        wubu_dualslot_t w;
        CHECK(wubu_dualslot_compute(lg, 1, 1.0, &w) == -1, "cb=1 must decline");
        CHECK(wubu_dualslot_compute(lg, 4, 0.0, &w) == -1, "tau=0 must decline");
        CHECK(wubu_dualslot_compute(NULL, 4, 1.0, &w) == -1, "NULL logits must decline");
        CHECK(wubu_dualslot_apply(NULL, lg, lg, 2, lg, lg, lg, lg) == -1, "NULL apply must decline");
    }
    /* apply(): uniform split -> both slots are the block mean */
    {
        enum { CB = 4, D = 2 };
        float lg[CB] = { 0, 0, 0, 0 };
        float K[CB * D] = { 1, 2, 3, 4, 5, 6, 7, 8 };
        float V[CB * D] = { 10, 20, 30, 40, 50, 60, 70, 80 };
        float k1[D], v1[D], k2[D], v2[D];
        wubu_dualslot_t w;
        CHECK(wubu_dualslot_compute(lg, CB, 1.0, &w) == 0, "apply compute");
        CHECK(wubu_dualslot_apply(&w, K, V, D, k1, v1, k2, v2) == 0, "apply run");
        const float mk[2] = { 4.0f, 5.0f }, mv[2] = { 40.0f, 50.0f };
        for (int d = 0; d < D; ++d) {
            CHECK(fabsf(k1[d] - mk[d]) < 1e-5 && fabsf(k2[d] - mk[d]) < 1e-5, "apply k slot d=%d (%g,%g)", d, k1[d], k2[d]);
            CHECK(fabsf(v1[d] - mv[d]) < 1e-4 && fabsf(v2[d] - mv[d]) < 1e-4, "apply v slot d=%d (%g,%g)", d, v1[d], v2[d]);
        }
        wubu_dualslot_free(&w);
    }
    printf("test_kv_dualslot: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail != 0;
}
