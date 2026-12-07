/* test_kv_deltanet.c -- chunkwise WY scan must equal the sequential scan
 * (outputs and final state) across chunk sizes, decays, and dims. */
#include "wubu_kv_deltanet.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_pass, g_fail;
#define CHECK(cond, ...) do { \
    if (cond) { ++g_pass; } else { ++g_fail; \
        fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } \
} while (0)

static unsigned g_st = 0xD317A001u;
static float frand(float lo, float hi)
{
    g_st = g_st * 1664525u + 1013904223u;
    return lo + (hi - lo) * (((g_st >> 8) & 0xFFFF) / 65536.0f);
}

static void run_case(int T, int dk, int dv, int chunk, float gmax_neg, const char *tag)
{
    float *q = (float *) malloc(sizeof(float) * (size_t) T * dk);
    float *k = (float *) malloc(sizeof(float) * (size_t) T * dk);
    float *v = (float *) malloc(sizeof(float) * (size_t) T * dv);
    float *beta = (float *) malloc(sizeof(float) * (size_t) T);
    float *gate = (float *) malloc(sizeof(float) * (size_t) T);
    float *S0 = (float *) malloc(sizeof(float) * (size_t) dk * dv);
    float *o1 = (float *) malloc(sizeof(float) * (size_t) T * dv);
    float *o2 = (float *) malloc(sizeof(float) * (size_t) T * dv);
    float *s1 = (float *) malloc(sizeof(float) * (size_t) dk * dv);
    float *s2 = (float *) malloc(sizeof(float) * (size_t) dk * dv);
    CHECK(q && k && v && beta && gate && S0 && o1 && o2 && s1 && s2, "%s alloc", tag);
    for (int i = 0; i < T * dk; ++i) { q[i] = frand(-1, 1); k[i] = frand(-1, 1); }
    for (int i = 0; i < T * dv; ++i) v[i] = frand(-1, 1);
    for (int i = 0; i < T; ++i) { beta[i] = frand(0.05f, 1.0f); gate[i] = frand(gmax_neg, 0.0f); }
    for (int i = 0; i < dk * dv; ++i) S0[i] = frand(-0.5f, 0.5f);
    CHECK(wubu_gdn_scan_sequential(q, k, v, beta, gate, T, dk, dv, S0, o1, s1) == 0, "%s seq rc", tag);
    CHECK(wubu_gdn_scan_chunkwise(q, k, v, beta, gate, T, dk, dv, chunk, S0, o2, s2) == 0, "%s chunk rc", tag);
    double maxd = 0.0, maxs = 0.0;
    for (int i = 0; i < T * dv; ++i) { const double d = fabs((double) o1[i] - o2[i]); if (d > maxd) maxd = d; }
    for (int i = 0; i < dk * dv; ++i) { const double d = fabs((double) s1[i] - s2[i]); if (d > maxs) maxs = d; }
    CHECK(maxd < 1e-4, "%s output maxdiff %g", tag, maxd);
    CHECK(maxs < 1e-4, "%s state maxdiff %g", tag, maxs);
    free(q); free(k); free(v); free(beta); free(gate); free(S0);
    free(o1); free(o2); free(s1); free(s2);
}

int main(void)
{
    run_case(200, 8, 8, 64, -0.05f, "T200 d8 c64");
    run_case(200, 8, 8, 16, -0.05f, "T200 d8 c16");
    run_case(200, 8, 8, 7, -0.05f, "T200 d8 c7 (tail)");
    run_case(200, 8, 8, 1, -0.05f, "T200 d8 c1");
    run_case(200, 8, 8, 200, -0.05f, "T200 d8 c200(one chunk)");
    run_case(257, 16, 12, 64, -0.2f, "T257 d16x12 c64 strong-decay");
    run_case(129, 4, 4, 64, 0.0f, "T129 d4 no-decay");
    run_case(1, 8, 8, 64, -0.05f, "T1");
    run_case(63, 8, 8, 64, -0.05f, "T63 <chunk");
    /* zero initial state path */
    {
        float q[4] = {1, 0, 0, 1}, k[4] = {1, 0, 0, 1}, v[4] = {2, 3, 4, 5};
        float beta[1] = {1.0f}, gate[1] = {0.0f}, o1[2], o2[2], st[4];
        CHECK(wubu_gdn_scan_sequential(q, k, v, beta, gate, 1, 2, 2, NULL, o1, st) == 0, "zero-state seq");
        CHECK(wubu_gdn_scan_chunkwise(q, k, v, beta, gate, 1, 2, 2, 64, NULL, o2, NULL) == 0, "zero-state chunk");
        CHECK(fabsf(o1[0] - o2[0]) < 1e-6 && fabsf(o1[1] - o2[1]) < 1e-6, "zero-state equal (%g,%g vs %g,%g)", o1[0], o1[1], o2[0], o2[1]);
    }
    /* engine-form equivalence: wubu_ssm.c steps 8a-8e with h = S^T, zero init.
     * h[v][k]: decay, hk = h@k, delta=(v-hk)*beta, h[v][k] += k * delta[v],
     * out = h@q (no scale on either side here). */
    {
        enum { D = 4, T = 17 };
        float q[T * D], k[T * D], v[T * D], beta[T], gate[T];
        float o1[T * D], o2[T * D], h0[D * D];
        for (int i = 0; i < T * D; ++i) { q[i] = frand(-1, 1); k[i] = frand(-1, 1); v[i] = frand(-1, 1); }
        for (int i = 0; i < T; ++i) { beta[i] = frand(0.05f, 1.0f); gate[i] = frand(-0.1f, 0.0f); }
        memset(h0, 0, sizeof h0);
        for (int t = 0; t < T; ++t) {
            const float gg = expf(gate[t]);
            for (int i = 0; i < D * D; ++i) h0[i] *= gg;
            float hk[D], delta[D];
            for (int i2 = 0; i2 < D; ++i2) {
                float s = 0.0f;
                for (int j = 0; j < D; ++j) s += h0[i2 * D + j] * k[t * D + j];
                hk[i2] = s;
            }
            for (int i2 = 0; i2 < D; ++i2) delta[i2] = (v[t * D + i2] - hk[i2]) * beta[t];
            for (int i2 = 0; i2 < D; ++i2)
                for (int j = 0; j < D; ++j) h0[i2 * D + j] += k[t * D + j] * delta[i2];
            for (int i2 = 0; i2 < D; ++i2) {
                float s = 0.0f;
                for (int j = 0; j < D; ++j) s += h0[i2 * D + j] * q[t * D + j];
                o2[t * D + i2] = s;
            }
        }
        CHECK(wubu_gdn_scan_sequential(q, k, v, beta, gate, T, D, D, NULL, o1, NULL) == 0, "engine-form module seq");
        double maxd = 0.0;
        for (int i = 0; i < T * D; ++i) { const double d = fabs((double) o1[i] - o2[i]); if (d > maxd) maxd = d; }
        CHECK(maxd < 1e-5, "engine-form (h=S^T) maxdiff %g", maxd);
    }
    /* bad args */
    {
        float x[4] = {0};
        CHECK(wubu_gdn_scan_sequential(NULL, x, x, x, x, 1, 2, 2, NULL, x, NULL) == -1, "seq NULL declines");
        CHECK(wubu_gdn_scan_chunkwise(x, x, x, x, x, 1, 2, 2, 0, NULL, x, NULL) == -1, "chunk=0 declines");
    }
    printf("test_kv_deltanet: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail != 0;
}
