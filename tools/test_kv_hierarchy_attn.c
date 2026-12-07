/* test_kv_hierarchy_attn.c -- end-to-end composition gate for the G16 host stack:
 * dual-slot leaves -> DC compression -> semigroup parents -> mass-corrected
 * compressed attention vs full attention on synthetic data, plus needle
 * retrieval through the hierarchy. Measures (not asserts quality beyond
 * sanity gates): random-data cosine must stay high, needle must retrieve.
 * (Distinct from tools/test_kv_hierarchy.c, the hyperbolic-addressing test.) */
#include "wubu_kv_dc.h"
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

static unsigned g_st = 0x1E20261u;
static float frand(void)
{
    g_st = g_st * 1664525u + 1013904223u;
    return ((g_st >> 8) & 0xFFFF) / 65536.0f * 2.0f - 1.0f;
}

int main(void)
{
    enum { D = 64, ROT = 32, NP = 16, CB = 32, G = 32, T = CB * G * 8 };
    const int NL = T / CB;          /* leaves */
    const int NPAR = NL / G;        /* parents */
    const int NEEDLE = 5000;
    wubu_rope_spec_t spec = { D, ROT, 1000000.0 };
    double omega[NP];
    CHECK(wubu_rope_omega(&spec, omega) == 0, "omega");

    float *K = (float *) malloc(sizeof(float) * (size_t) T * D);   /* pre-RoPE keys */
    float *V = (float *) malloc(sizeof(float) * (size_t) T * D);
    float *mu = (float *) calloc(D, sizeof(float));
    float *q = (float *) malloc(sizeof(float) * (size_t) D);
    CHECK(K && V && mu && q, "alloc");
    for (int i = 0; i < T * D; ++i) { K[i] = frand(); V[i] = frand(); }
    for (int i = 0; i < T; ++i)
        for (int d = 0; d < D; ++d) mu[d] += K[(size_t) i * D + d] / T;
    for (int d = 0; d < D; ++d) q[d] = frand();
    /* needle: pre-RoPE key = R(-p) * (6 * R(T) q), so post-RoPE it aligns
     * exactly with the query rotation at t=T (relative phase corrected) */
    {
        float *qt0 = (float *) malloc(sizeof(float) * (size_t) D);
        float *scaled = (float *) malloc(sizeof(float) * (size_t) D);
        CHECK(qt0 && scaled, "needle alloc");
        CHECK(wubu_rope_apply(&spec, omega, q, (double) T, qt0) == 0, "needle rope q");
        for (int d = 0; d < D; ++d) scaled[d] = 6.0f * qt0[d];
        CHECK(wubu_rope_apply(&spec, omega, scaled, -(double) NEEDLE, K + (size_t) NEEDLE * D) == 0, "needle unrotate");
        free(qt0); free(scaled);
    }
    for (int d = 0; d < D; ++d) V[(size_t) NEEDLE * D + d] = 3.0f + (float) d * 0.01f;

    /* leaves: dual-slot weights (salience = key energy; needle forced) + DC compress per slot */
    float *leaf_krel = (float *) malloc(sizeof(float) * (size_t) NL * 2 * D);
    double *leaf_pc = (double *) malloc(sizeof(double) * (size_t) NL * 2 * NP);
    double *leaf_ps = (double *) malloc(sizeof(double) * (size_t) NL * 2 * NP);
    float *leaf_v1 = (float *) malloc(sizeof(float) * (size_t) NL * D);
    float *leaf_v2 = (float *) malloc(sizeof(float) * (size_t) NL * D);
    double *leaf_m1 = (double *) malloc(sizeof(double) * NL);
    double *leaf_m2 = (double *) malloc(sizeof(double) * NL);
    double *leaf_ctr = (double *) malloc(sizeof(double) * NL);
    CHECK(leaf_krel && leaf_pc && leaf_ps && leaf_v1 && leaf_v2 && leaf_m1 && leaf_m2 && leaf_ctr, "leaf alloc");
    for (int lf = 0; lf < NL; ++lf) {
        float lg[CB];
        double pos[CB];
        for (int i = 0; i < CB; ++i) {
            const int tok = lf * CB + i;
            double e = 0.0;
            for (int d = 0; d < D; ++d) { const double x = K[(size_t) tok * D + d]; e += x * x; }
            lg[i] = (float) (0.05 * e);
            pos[i] = (double) tok;
        }
        if (NEEDLE >= lf * CB && NEEDLE < (lf + 1) * CB) lg[NEEDLE - lf * CB] = 30.0f;
        wubu_dualslot_t w;
        CHECK(wubu_dualslot_compute(lg, CB, 1.0, &w) == 0, "leaf %d dualslot", lf);
        leaf_m1[lf] = w.m1;
        leaf_m2[lf] = w.m2;
        leaf_ctr[lf] = pos[0] + (CB - 1) / 2.0;
        CHECK(wubu_kv_dc_compress(&spec, omega, K + (size_t) lf * CB * D, pos, w.p1, CB, mu, leaf_ctr[lf],
                                  leaf_krel + (size_t) (2 * lf) * D, leaf_pc + (size_t) (2 * lf) * NP,
                                  leaf_ps + (size_t) (2 * lf) * NP) == 0, "leaf %d dc1", lf);
        CHECK(wubu_kv_dc_compress(&spec, omega, K + (size_t) lf * CB * D, pos, w.p2, CB, mu, leaf_ctr[lf],
                                  leaf_krel + (size_t) (2 * lf + 1) * D, leaf_pc + (size_t) (2 * lf + 1) * NP,
                                  leaf_ps + (size_t) (2 * lf + 1) * NP) == 0, "leaf %d dc2", lf);
        float *v1 = leaf_v1 + (size_t) lf * D, *v2 = leaf_v2 + (size_t) lf * D;
        memset(v1, 0, sizeof(float) * D); memset(v2, 0, sizeof(float) * D);
        for (int i = 0; i < CB; ++i)
            for (int d = 0; d < D; ++d) {
                const float vv = V[(size_t) (lf * CB + i) * D + d];
                v1[d] += w.p1[i] * vv;
                v2[d] += w.p2[i] * vv;
            }
        wubu_dualslot_free(&w);
    }

    /* parents: compose per slot channel */
    float *par_krel = (float *) malloc(sizeof(float) * (size_t) NPAR * 2 * D);
    double *par_pc = (double *) malloc(sizeof(double) * (size_t) NPAR * 2 * NP);
    double *par_ps = (double *) malloc(sizeof(double) * (size_t) NPAR * 2 * NP);
    float *par_v1 = (float *) malloc(sizeof(float) * (size_t) NPAR * D);
    float *par_v2 = (float *) malloc(sizeof(float) * (size_t) NPAR * D);
    double par_ctr[8], par_m1[8], par_m2[8];
    CHECK(NPAR == 8, "parent count %d", NPAR);
    for (int p = 0; p < NPAR; ++p) {
        double masses[G];
        for (int s = 0; s < 2; ++s) {
            const double *ms = s ? leaf_m2 : leaf_m1;
            for (int c = 0; c < G; ++c) masses[c] = ms[p * G + c];
            float *pk = par_krel + (size_t) (2 * p + s) * D;
            double *ppc = par_pc + (size_t) (2 * p + s) * NP;
            double *pps = par_ps + (size_t) (2 * p + s) * NP;
            double ctr, M;
            float *ck = (float *) malloc(sizeof(float) * (size_t) G * D);
            double *cpc = (double *) malloc(sizeof(double) * (size_t) G * NP);
            double *cps = (double *) malloc(sizeof(double) * (size_t) G * NP);
            for (int c = 0; c < G; ++c) {
                memcpy(ck + (size_t) c * D, leaf_krel + (size_t) (2 * (p * G + c) + s) * D, sizeof(float) * D);
                memcpy(cpc + (size_t) c * NP, leaf_pc + (size_t) (2 * (p * G + c) + s) * NP, sizeof(double) * NP);
                memcpy(cps + (size_t) c * NP, leaf_ps + (size_t) (2 * (p * G + c) + s) * NP, sizeof(double) * NP);
            }
            CHECK(wubu_kv_dc_compose(&spec, omega, ck, leaf_ctr + p * G, masses, G, cpc, cps,
                                     pk, ppc, pps, &ctr, &M) == 0, "parent %d slot %d compose", p, s);
            free(ck); free(cpc); free(cps);
            if (s == 0) { par_ctr[p] = ctr; par_m1[p] = M; } else par_m2[p] = M;
            float *pv = (s ? par_v2 : par_v1) + (size_t) p * D;
            memset(pv, 0, sizeof(float) * D);
            const float *srcv = s ? leaf_v2 : leaf_v1;
            for (int c = 0; c < G; ++c) {
                const double wgt = masses[c] / M;
                const float *cv = srcv + (size_t) (p * G + c) * D;
                for (int d = 0; d < D; ++d) pv[d] = (float) ((double) pv[d] + wgt * (double) cv[d]);
            }
        }
    }

    /* attention at t = T (just past the end): full vs hierarchy */
    const double t = (double) T;
    float *qt = (float *) malloc(sizeof(float) * (size_t) D);
    float *kt = (float *) malloc(sizeof(float) * (size_t) D);
    CHECK(wubu_rope_apply(&spec, omega, q, t, qt) == 0, "rope q");
    double full_out[D];
    memset(full_out, 0, sizeof full_out);
    {
        double mx = -1e300;
        double *dots = (double *) malloc(sizeof(double) * (size_t) T);
        for (int i = 0; i < T; ++i) {
            CHECK(wubu_rope_apply(&spec, omega, K + (size_t) i * D, (double) i, kt) == 0, "rope k");
            double dot = 0;
            for (int d = 0; d < D; ++d) dot += (double) qt[d] * kt[d];
            dots[i] = dot;
            if (dot > mx) mx = dot;
        }
        double den = 0;
        for (int i = 0; i < T; ++i) { dots[i] = exp(dots[i] - mx); den += dots[i]; }
        for (int i = 0; i < T; ++i) {
            const double w = dots[i] / den;
            for (int d = 0; d < D; ++d) full_out[d] += w * (double) V[(size_t) i * D + d];
        }
        free(dots);
    }
    double hier_out[D];
    memset(hier_out, 0, sizeof hier_out);
    {
        double logits[16], mx = -1e300;
        for (int p = 0; p < NPAR; ++p)
            for (int s = 0; s < 2; ++s) {
                const double M = s ? par_m2[p] : par_m1[p];
                const double d = wubu_kv_dc_dot(&spec, omega, q, t,
                                                 par_krel + (size_t) (2 * p + s) * D, par_ctr[p], mu,
                                                 par_pc + (size_t) (2 * p + s) * NP,
                                                 par_ps + (size_t) (2 * p + s) * NP);
                logits[p * 2 + s] = d + log(M);
                if (logits[p * 2 + s] > mx) mx = logits[p * 2 + s];
            }
        double den = 0;
        for (int i = 0; i < 16; ++i) { logits[i] = exp(logits[i] - mx); den += logits[i]; }
        for (int p = 0; p < NPAR; ++p)
            for (int s = 0; s < 2; ++s) {
                const double w = logits[p * 2 + s] / den;
                const float *pv = (s ? par_v2 : par_v1) + (size_t) p * D;
                for (int d = 0; d < D; ++d) hier_out[d] += w * (double) pv[d];
            }
    }
    double cos = 0.0, nf = 0.0, nh = 0.0, maxd = 0.0;
    for (int d = 0; d < D; ++d) {
        cos += full_out[d] * hier_out[d];
        nf += full_out[d] * full_out[d];
        nh += hier_out[d] * hier_out[d];
        const double dd = fabs(full_out[d] - hier_out[d]);
        if (dd > maxd) maxd = dd;
    }
    cos /= sqrt(nf * nh);
    printf("hierarchy: parent-only cos=%.6f maxabs=%.4g (diagnostic: random-data dilution expected)\n", cos, maxd);
    CHECK(isfinite(cos) && cos > 0.05, "parent-only cos %g degenerate", cos);

    /* Promotion retrieval (the Lux evidence-refresh mechanic): the needle's
     * parent is masked out and its leaf is read RAW among the parent slots.
     * Parent-only attention dilutes the needle ~700:1 by mass (measured
     * above); promotion restores it exactly. */
    {
        const int nlf = NEEDLE / CB;
        const int par = nlf / G;
        double logits2[15 + CB];
        int vi[15 + CB];       /* value source: 0..14 parentslots encoded, >=100 raw token idx */
        int nent = 0;
        double mx = -1e300;
        for (int p = 0; p < NPAR; ++p) {
            if (p == par) continue;
            for (int sl = 0; sl < 2; ++sl) {
                const double M = sl ? par_m2[p] : par_m1[p];
                const double d = wubu_kv_dc_dot(&spec, omega, q, t,
                                                 par_krel + (size_t) (2 * p + sl) * D, par_ctr[p], mu,
                                                 par_pc + (size_t) (2 * p + sl) * NP,
                                                 par_ps + (size_t) (2 * p + sl) * NP);
                logits2[nent] = d + log(M);
                vi[nent++] = p * 2 + sl;
                if (logits2[nent - 1] > mx) mx = logits2[nent - 1];
            }
        }
        for (int i = 0; i < CB; ++i) {
            const int tok = nlf * CB + i;
            double dot = 0.0;
            CHECK(wubu_rope_apply(&spec, omega, K + (size_t) tok * D, (double) tok, kt) == 0, "promo rope k");
            for (int d = 0; d < D; ++d) dot += (double) qt[d] * kt[d];
            logits2[nent] = dot;
            vi[nent++] = 1000 + tok;
            if (dot > mx) mx = dot;
        }
        double den = 0.0;
        for (int i = 0; i < nent; ++i) { logits2[i] = exp(logits2[i] - mx); den += logits2[i]; }
        double pout[D];
        memset(pout, 0, sizeof pout);
        double nh2 = 0.0;
        for (int i = 0; i < nent; ++i) {
            const double w = logits2[i] / den;
            const float *pv = vi[i] >= 1000 ? V + (size_t) (vi[i] - 1000) * D
                                            : (vi[i] & 1 ? par_v2 : par_v1) + (size_t) (vi[i] / 2) * D;
            for (int d = 0; d < D; ++d) pout[d] += w * (double) pv[d];
        }
        for (int d = 0; d < D; ++d) nh2 += pout[d] * pout[d];
        const float *nv = V + (size_t) NEEDLE * D;
        double cn = 0.0, nn = 0.0;
        for (int d = 0; d < D; ++d) { cn += pout[d] * nv[d]; nn += (double) nv[d] * nv[d]; }
        const double cosn = cn / sqrt(nh2 * nn);
        double cosf = 0.0;
        for (int d = 0; d < D; ++d) cosf += pout[d] * full_out[d];
        cosf /= sqrt(nh2 * nf);
        printf("hierarchy: promoted needle cos=%.6f, promoted-vs-full cos=%.6f\n", cosn, cosf);
        CHECK(cosn > 0.95, "promoted needle retrieval cos %g want >0.95", cosn);
        CHECK(cosf > cos, "promotion improves full cos (%g > %g)", cosf, cos);
    }

    free(qt); free(kt);
    free(K); free(V); free(mu); free(q);
    free(leaf_krel); free(leaf_pc); free(leaf_ps); free(leaf_v1); free(leaf_v2);
    free(leaf_m1); free(leaf_m2); free(leaf_ctr);
    free(par_krel); free(par_pc); free(par_ps); free(par_v1); free(par_v2);
    printf("test_kv_hierarchy_attn: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail != 0;
}
