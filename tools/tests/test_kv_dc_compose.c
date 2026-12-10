/* test_kv_dc_compose.c -- semigroup DC composition must equal whole-block
 * compression: dc_dot(parent) == dc_dot(whole) == direct sum, at several t.
 * (Centers may differ -- mass-weighted vs plain mean -- dots must not.) */
#include "wubu_kv_dc.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass, g_fail;
#define CHECK(cond, ...) do { \
    if (cond) { ++g_pass; } else { ++g_fail; \
        fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } \
} while (0)

static unsigned g_st = 0xC0DEC001u;
static float frand(void)
{
    g_st = g_st * 1664525u + 1013904223u;
    return ((g_st >> 8) & 0xFFFF) / 65536.0f * 2.0f - 1.0f;
}

int main(void)
{
    wubu_rope_spec_t spec = { 64, 32, 1000000.0 };
    enum { D = 64, CB = 32, G = 4, NP = 16 };
    const int N = CB * G;
    double omega[NP];
    CHECK(wubu_rope_omega(&spec, omega) == 0, "omega");
    float *keys = (float *) malloc(sizeof(float) * (size_t) N * D);
    float *mu = (float *) calloc(D, sizeof(float));
    float *q = (float *) malloc(sizeof(float) * (size_t) D);
    double *pos = (double *) malloc(sizeof(double) * (size_t) N);
    float *cw = (float *) malloc(sizeof(float) * (size_t) N);   /* per-child convex weights */
    CHECK(keys && mu && q && pos && cw, "alloc");
    for (int i = 0; i < N; ++i) pos[i] = 2000.0 + i;
    for (int c = 0; c < G; ++c) {
        double s = 0;
        for (int i = 0; i < CB; ++i) { cw[c * CB + i] = expf(frand() * 1.5f); s += cw[c * CB + i]; }
        for (int i = 0; i < CB; ++i) cw[c * CB + i] = (float) (cw[c * CB + i] / s);
    }
    for (int i = 0; i < N * D; ++i) keys[i] = frand();
    for (int i = 0; i < N; ++i) for (int d = 0; d < D; ++d) mu[d] += keys[(size_t) i * D + d] / N;
    for (int d = 0; d < D; ++d) q[d] = frand();

    /* per-child compression */
    float *ckrel = (float *) malloc(sizeof(float) * (size_t) G * D);
    double *cpc = (double *) malloc(sizeof(double) * (size_t) G * NP);
    double *cps = (double *) malloc(sizeof(double) * (size_t) G * NP);
    double centers[G], masses[G];
    for (int c = 0; c < G; ++c) {
        centers[c] = pos[c * CB] + (CB - 1) / 2.0;
        masses[c] = (double) CB;
        CHECK(wubu_kv_dc_compress(&spec, omega, keys + (size_t) c * CB * D, pos + c * CB,
                                  cw + c * CB, CB, mu, centers[c],
                                  ckrel + (size_t) c * D, cpc + (size_t) c * NP, cps + (size_t) c * NP) == 0,
              "child %d compress", c);
    }
    float *pkrel = (float *) malloc(sizeof(float) * (size_t) D);
    double ppc[NP], pps[NP], pcenter, pmass;
    CHECK(wubu_kv_dc_compose(&spec, omega, ckrel, centers, masses, G, cpc, cps,
                             pkrel, ppc, pps, &pcenter, &pmass) == 0, "compose");
    CHECK(fabs(pmass - (double) N) < 1e-9, "parent mass %g want %d", pmass, N);

    /* whole-block compression with combined weights W_i = cw_i / G (masses equal) */
    float *ww = (float *) malloc(sizeof(float) * (size_t) N);
    float *wkrel = (float *) malloc(sizeof(float) * (size_t) D);
    double wpc[NP], wps[NP];
    for (int i = 0; i < N; ++i) ww[i] = cw[i] / (float) G;
    const double wcenter = 2000.0 + (N - 1) / 2.0;
    CHECK(wubu_kv_dc_compress(&spec, omega, keys, pos, ww, N, mu, -1.0, wkrel, wpc, wps) == 0, "whole compress");

    /* dots at several query positions: parent == whole == direct */
    float *qt = (float *) malloc(sizeof(float) * (size_t) D);
    float *kt = (float *) malloc(sizeof(float) * (size_t) D);
    const double tvals[] = { 2100.0, 2127.0, 1500.0, 3000.0 };
    for (unsigned ti = 0; ti < sizeof tvals / sizeof tvals[0]; ++ti) {
        const double t = tvals[ti];
        const double dp = wubu_kv_dc_dot(&spec, omega, q, t, pkrel, pcenter, mu, ppc, pps);
        const double dw = wubu_kv_dc_dot(&spec, omega, q, t, wkrel, wcenter, mu, wpc, wps);
        double ref = 0.0;
        CHECK(wubu_rope_apply(&spec, omega, q, t, qt) == 0, "rope q t=%g", t);
        for (int i = 0; i < N; ++i) {
            CHECK(wubu_rope_apply(&spec, omega, keys + (size_t) i * D, pos[i], kt) == 0, "rope k");
            double dot = 0;
            for (int d = 0; d < D; ++d) dot += (double) qt[d] * kt[d];
            ref += ww[i] * dot;
        }
        const double tol = 1e-3 + 1e-5 * fabs(ref);
        CHECK(fabs(dp - ref) < tol, "t=%g parent dot %g vs direct %g", t, dp, ref);
        CHECK(fabs(dw - ref) < tol, "t=%g whole dot %g vs direct %g", t, dw, ref);
        CHECK(fabs(dp - dw) < tol, "t=%g parent vs whole %g/%g", t, dp, dw);
    }
    free(qt); free(kt);

    /* bad args */
    {
        double badm[G] = { 32, 0, 32, 32 };
        float dummy_rel[D] = {0};
        double dummy_pc[NP] = {0}, dummy_ps[NP] = {0}, cc, mm;
        float *big_krel = (float *) calloc((size_t) G * D, sizeof(float));
        double *big_pc = (double *) calloc((size_t) G * NP, sizeof(double));
        double *big_ps = (double *) calloc((size_t) G * NP, sizeof(double));
        CHECK(wubu_kv_dc_compose(&spec, omega, big_krel, centers, badm, G, big_pc, big_ps,
                                 dummy_rel, dummy_pc, dummy_ps, &cc, &mm) == -1, "zero mass declines");
        CHECK(wubu_kv_dc_compose(&spec, omega, big_krel, centers, masses, 0, big_pc, big_ps,
                                 dummy_rel, dummy_pc, dummy_ps, &cc, &mm) == -1, "G=0 declines");
        free(big_krel); free(big_pc); free(big_ps);
    }

    free(keys); free(mu); free(q); free(pos); free(cw);
    free(ckrel); free(cpc); free(cps); free(pkrel); free(ww); free(wkrel);
    printf("test_kv_dc_compose: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail != 0;
}
