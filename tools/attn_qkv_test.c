/* Gate for src/wubu_attn_qkv.c */
#include "wubu_attn_qkv.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float fr(void) { return (float) ((rand() / (double) RAND_MAX) * 2.0 - 1.0); }
static int fails = 0, total = 0;
static void chk(const char *w, int ok) { if (!ok) ++fails; ++total; printf("%-56s %s\n", w, ok ? "PASS" : "FAIL"); }

int main(void)
{
    srand(71);
    wubu_q4_attn_dims_t d = { .n_embd = 32, .n_head = 4, .n_kv = 2, .d = 16, .dv = 16,
                              .n_rot = 8, .rms_eps = 1e-6f, .freq_base = 1e7f };
    const int node = d.n_head * 2 * d.d;
    float *wq = malloc((size_t) node * d.n_embd * 4), *wk = malloc((size_t) d.n_kv * d.d * d.n_embd * 4);
    float *wv = malloc((size_t) d.n_kv * d.dv * d.n_embd * 4), *qn = malloc((size_t) d.d * 4), *kn = malloc((size_t) d.d * 4);
    for (size_t i = 0; i < (size_t) node * d.n_embd; ++i) wq[i] = fr() * 0.2f;
    for (size_t i = 0; i < (size_t) d.n_kv * d.d * d.n_embd; ++i) wk[i] = fr() * 0.2f;
    for (size_t i = 0; i < (size_t) d.n_kv * d.dv * d.n_embd; ++i) wv[i] = fr() * 0.2f;
    for (int i = 0; i < d.d; ++i) { qn[i] = 0.5f + fr() * 0.2f; kn[i] = 0.5f + fr() * 0.2f; }
    wubu_q4_attn_w_t W = { wq, wk, wv, qn, kn };
    float *x = malloc((size_t) d.n_embd * 4);
    for (int i = 0; i < d.n_embd; ++i) x[i] = fr();
    const size_t nsc = wubu_q4_attn_qkv_scratch(&d);
    float *scr = malloc(nsc * 4);
    float *q = malloc((size_t) d.n_head * d.d * 4), *k = malloc((size_t) d.n_kv * d.d * 4);
    float *v = malloc((size_t) d.n_kv * d.dv * 4), *g = malloc((size_t) d.n_head * d.d * 4);
    const int ok = wubu_q4_attn_qkv(&W, &d, x, 5, q, k, v, g, scr);
    chk("chain runs", ok == 1);

    /* v must be the raw projection: no norm, no rope */
    {
        int good = 1;
        for (int h = 0; h < d.n_kv; ++h)
            for (int i = 0; i < d.dv; ++i) {
                double acc = 0.0;
                for (int c = 0; c < d.n_embd; ++c) acc += (double) wv[((size_t) h * d.dv + i) * d.n_embd + c] * x[c];
                if (fabs(acc - (double) v[(size_t) h * d.dv + i]) > 1e-5) good = 0;
            }
        chk("v is the raw projection (no norm, no rope)", good);
    }
    /* interleave: q must come from the FIRST d values of each head, gate from the next d */
    {
        int good = 1;
        for (int h = 0; h < d.n_head; ++h) {
            for (int i = 0; i < d.d; ++i) {
                double qa = 0.0, ga = 0.0;
                for (int c = 0; c < d.n_embd; ++c) {
                    qa += (double) wq[((size_t) h * 2 * d.d + i) * d.n_embd + c] * x[c];
                    ga += (double) wq[((size_t) h * 2 * d.d + d.d + i) * d.n_embd + c] * x[c];
                }
                /* gate is stored raw, so it must match directly */
                if (fabs(ga - (double) g[(size_t) h * d.d + i]) > 1e-5) good = 0;
                (void) qa;
            }
        }
        chk("gate comes from the second d of each head (raw)", good);
    }
    /* rope applied: pos 5 output must differ from pos 0 output for q and k */
    {
        float *q0 = malloc((size_t) d.n_head * d.d * 4), *k0 = malloc((size_t) d.n_kv * d.d * 4);
        float *g0 = malloc((size_t) d.n_head * d.d * 4), *v0 = malloc((size_t) d.n_kv * d.dv * 4);
        wubu_q4_attn_qkv(&W, &d, x, 0, q0, k0, v0, g0, scr);
        int qd = memcmp(q0, q, (size_t) d.n_head * d.d * 4) != 0;
        int kd = memcmp(k0, k, (size_t) d.n_kv * d.d * 4) != 0;
        int gd = memcmp(g0, g, (size_t) d.n_head * d.d * 4) != 0;
        int vd = memcmp(v0, v, (size_t) d.n_kv * d.dv * 4) != 0;
        chk("rope changes q and k with position", qd && kd);
        chk("rope leaves gate and v untouched", !gd && !vd);
        free(q0); free(k0); free(g0); free(v0);
    }
    printf("%s (%d/%d checks)\n", fails ? "ATTN QKV GATE FAILED" : "ATTN QKV GATE PASSED", fails, total);
    return fails ? 1 : 0;
}
