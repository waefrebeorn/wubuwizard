/* test_kv_dc.c -- exactness gates for separated-DC compression:
 * the identity sum_i w_i <R(t)q, R(p_i)k_i> == dc_dot(...) must hold to
 * float storage precision, plus Dirichlet/filter identities. */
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

static unsigned g_st = 0xDC001234u;
static float frand(void)
{
    g_st = g_st * 1664525u + 1013904223u;
    return ((g_st >> 8) & 0xFFFF) / 65536.0f * 2.0f - 1.0f;
}

static void run_case(const wubu_rope_spec_t *spec, const char *tag)
{
    const int D = spec->head_dim, CB = 32;
    const int NP = spec->rotary_dim / 2;
    double *omega = NP ? (double *) malloc(sizeof(double) * (size_t) NP) : NULL;
    CHECK(wubu_rope_omega(spec, omega) == 0, "%s omega", tag);
    float *keys = (float *) malloc(sizeof(float) * (size_t) CB * D);
    float *mu = (float *) calloc((size_t) D, sizeof(float));
    float *wts = (float *) malloc(sizeof(float) * CB);
    double *pos = (double *) malloc(sizeof(double) * CB);
    float *q = (float *) malloc(sizeof(float) * (size_t) D);
    float *krel = (float *) malloc(sizeof(float) * (size_t) D);
    double *pc = NP ? (double *) malloc(sizeof(double) * (size_t) NP) : NULL;
    double *ps = NP ? (double *) malloc(sizeof(double) * (size_t) NP) : NULL;
    CHECK(keys && mu && wts && pos && q && krel, "%s alloc", tag);
    double wsum = 0;
    for (int i = 0; i < CB; ++i) {
        pos[i] = 1000.0 + i;
        wts[i] = expf(frand() * 2.0f);
        wsum += wts[i];
        for (int d = 0; d < D; ++d) keys[(size_t) i * D + d] = frand();
    }
    for (int i = 0; i < CB; ++i) wts[i] = (float) ((double) wts[i] / wsum);
    for (int i = 0; i < CB; ++i)
        for (int d = 0; d < D; ++d) mu[d] += keys[(size_t) i * D + d] / CB;
    for (int d = 0; d < D; ++d) q[d] = frand();

    const double p_bar = 1000.0 + (CB - 1) / 2.0;
    CHECK(wubu_kv_dc_compress(spec, omega, keys, pos, wts, CB, mu, -1.0, krel, pc, ps) == 0, "%s compress", tag);
    const double t = 1050.0;
    const double got = wubu_kv_dc_dot(spec, omega, q, t, krel, p_bar, mu, pc, ps);
    /* direct reference: sum_i w_i <R(t)q, R(p_i)k_i> via the public rope apply */
    double ref = 0.0;
    {
        float *qt = (float *) malloc(sizeof(float) * (size_t) D);
        float *kt = (float *) malloc(sizeof(float) * (size_t) D);
        CHECK(wubu_rope_apply(spec, omega, q, t, qt) == 0, "%s rope q", tag);
        for (int i = 0; i < CB; ++i) {
            CHECK(wubu_rope_apply(spec, omega, keys + (size_t) i * D, pos[i], kt) == 0, "%s rope k%d", tag, i);
            double dot = 0;
            for (int d = 0; d < D; ++d) dot += (double) qt[d] * kt[d];
            ref += wts[i] * dot;
        }
        free(qt); free(kt);
    }
    const double tol = 1e-3 + 1e-5 * fabs(ref);
    CHECK(fabs(got - ref) < tol, "%s DC identity: got %.9g ref %.9g (tol %g)", tag, got, ref, tol);

    free(omega); free(keys); free(mu); free(wts); free(pos); free(q); free(krel); free(pc); free(ps);
}

int main(void)
{
    /* Dirichlet kernel identities */
    CHECK(fabs(wubu_kv_dc_dirichlet(0.0, 32) - 1.0) < 1e-12, "D(0)=1");
    CHECK(fabs(wubu_kv_dc_dirichlet(2.0 * M_PI, 32) - 1.0) < 1e-9, "D(2pi)=1");
    CHECK(fabs(wubu_kv_dc_dirichlet(2.0 * M_PI * 3.0 / 32.0, 32)) < 1e-9, "D(2pi*3/32)=0");
    CHECK(isnan(wubu_kv_dc_dirichlet(1.0, 0)), "D(cb=0) NaN");

    /* uniform weights: psi_sin == 0, psi_cos == D_C(omega) */
    {
        wubu_rope_spec_t spec = { 32, 32, 1000000.0 };
        double omega[16];
        CHECK(wubu_rope_omega(&spec, omega) == 0, "omega uniform");
        enum { CB = 32, D = 32 };
        float *keys = (float *) malloc(sizeof(float) * CB * D);
        float *mu = (float *) calloc(D, sizeof(float));
        float wts[CB];
        double pos[CB], pc[16], ps[16];
        float krel[D];
        for (int i = 0; i < CB; ++i) { pos[i] = 500 + i; wts[i] = 1.0f / CB; }
        for (int i = 0; i < CB * D; ++i) keys[i] = frand();
        for (int i = 0; i < CB; ++i) for (int d = 0; d < D; ++d) mu[d] += keys[i * D + d] / CB;
        CHECK(wubu_kv_dc_compress(&spec, omega, keys, pos, wts, CB, mu, -1.0, krel, pc, ps) == 0, "uniform compress");
        for (int m = 0; m < 16; ++m) {
            CHECK(fabs(ps[m]) < 1e-9, "uniform psi_sin[%d]=%g want ~0", m, ps[m]);
            CHECK(fabs(pc[m] - wubu_kv_dc_dirichlet(omega[m], CB)) < 1e-9,
                  "uniform psi_cos[%d]=%g dirichlet=%g", m, pc[m], wubu_kv_dc_dirichlet(omega[m], CB));
        }
        free(keys); free(mu);
    }

    const wubu_rope_spec_t partial = { 64, 32, 1000000.0 };
    const wubu_rope_spec_t full = { 64, 64, 500000.0 };
    const wubu_rope_spec_t nope = { 48, 0, 1000000.0 };
    run_case(&partial, "partial64/32");
    run_case(&full, "full64");
    run_case(&nope, "nope48");

    /* bad args */
    {
        wubu_rope_spec_t spec = { 32, 32, 1000000.0 };
        double omega[16];
        float x[32] = {0}, y[32] = {0};
        double pc[16] = {0}, ps[16] = {0}, pos1[1] = {0};
        float w1[1] = {1.0f};
        CHECK(wubu_rope_omega(&spec, omega) == 0, "omega badargs setup");
        CHECK(wubu_kv_dc_compress(&spec, omega, x, pos1, w1, 0, y, -1.0, y, pc, ps) == -1, "cb=0 declines");
        CHECK(wubu_kv_dc_compress(&spec, omega, x, pos1, w1, 1, NULL, -1.0, y, pc, ps) == -1, "NULL mu declines");
        CHECK(isnan(wubu_kv_dc_dot(&spec, omega, NULL, 0, y, 0, y, pc, ps)), "dot NULL q is NaN");
        CHECK(wubu_rope_apply(&spec, omega, NULL, 0, y) == -1, "rope NULL declines");
    }

    printf("test_kv_dc: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail != 0;
}
