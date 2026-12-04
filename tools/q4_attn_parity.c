// q4_attn_parity.c -- a full-attention block at position 0, against llama.cpp's own dumps.
//
// Layer 3 is the first layer of type full attention and has no indexer (only layers 11, 15, ... carry one), so it is plain gated
// attention: q and a gate from one projection, k/v with 2 KV heads for 16 query heads, per-head RMS norms, then the attention output
// scaled by sigmoid(gate) before the output projection.
//
// At position 0 of a single-token sequence RoPE is the identity (theta*0 gives cos 1, sin 0) and softmax over one key is 1, so the
// attention output IS v. That isolates the projections, the q/gate split and the per-head norms: the three things most likely to be
// laid out wrong. The tool prints BOTH candidate splits of the q projection and lets the numbers choose -- a head-interleaved
// [q|gate] and a half-and-half [all q | all gate] differ only by which indices are read as what.
//
// Build: make q4_attn_parity
// Usage: ./q4_attn_parity <shard1.gguf> <refdir> <layer>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "gguf_reader.h"

#define NE      2048
#define N_HEAD  16
#define N_KV    2
#define HD      256
#define EPS     1e-6f

static float *ld(gguf_ctx *c, const char *n, int64_t *nn)
{
    gguf_tensor_info *t = gguf_find_tensor(c, n);
    if (!t) { fprintf(stderr, "missing %s\n", n); return NULL; }
    int64_t k = 1; for (int i = 0; i < t->n_dims; ++i) k *= t->dims[i];
    float *o = malloc((size_t) k * sizeof(float));
    if (!gguf_read_tensor_f32(c, t, o, k)) { fprintf(stderr, "dequant %s failed\n", n); return NULL; }
    *nn = k; return o;
}

static float *ldref(const char *d, const char *n, int64_t *nn)
{
    char p[512]; snprintf(p, sizeof p, "%s/%s.f32", d, n);
    FILE *f = fopen(p, "rb"); if (!f) { fprintf(stderr, "missing %s\n", p); return NULL; }
    fseek(f, 0, SEEK_END); long z = ftell(f); fseek(f, 0, SEEK_SET);
    float *o = malloc((size_t) z);
    if (fread(o, 1, (size_t) z, f) != (size_t) z) { fclose(f); free(o); return NULL; }
    fclose(f); *nn = z / 4; return o;
}

/* rms over HD, one gamma of HD shared by every head */
static void head_norm(const float *x, const float *g, int n_head, float *out)
{
    for (int h = 0; h < n_head; ++h) {
        const float *xs = x + (size_t) h * HD;
        double ss = 0;
        for (int i = 0; i < HD; ++i) ss += (double) xs[i] * xs[i];
        const float inv = 1.0f / sqrtf((float) (ss / HD) + EPS);
        for (int i = 0; i < HD; ++i) out[(size_t) h * HD + i] = xs[i] * inv * g[i];
    }
}

static void cmp(const char *w, const float *a, const float *b, int64_t n)
{
    if (!a || !b) { printf("%-28s (missing)\n", w); return; }
    double sa = 0, sb = 0, sab = 0; float mx = 0;
    for (int64_t i = 0; i < n; ++i) {
        sa += (double) a[i] * a[i]; sb += (double) b[i] * b[i]; sab += (double) a[i] * b[i];
        if (fabsf(a[i] - b[i]) > mx) mx = fabsf(a[i] - b[i]);
    }
    printf("%-28s our_rms=%9.6f ref_rms=%9.6f max|d|=%9.6f cos=%9.6f\n", w,
           sqrt(sa / n), sqrt(sb / n), (double) mx, sab / sqrt(sa * sb + 1e-30));
}

int main(int argc, char **argv)
{
    if (argc < 4) { fprintf(stderr, "usage: %s <shard1> <refdir> <layer>\n", argv[0]); return 2; }
    const int il = atoi(argv[3]);
    gguf_ctx *c = gguf_open(argv[1]);
    if (!c || !gguf_buffer_data(c)) { fprintf(stderr, "gguf open failed\n"); return 2; }

    char nm[128];
    int64_t nq = 0, nk = 0, nv = 0, no = 0, nqn = 0, nkn = 0;
    snprintf(nm, sizeof nm, "blk.%d.attn_q.weight", il);      float *Wq = ld(c, nm, &nq);
    snprintf(nm, sizeof nm, "blk.%d.attn_k.weight", il);      float *Wk = ld(c, nm, &nk);
    snprintf(nm, sizeof nm, "blk.%d.attn_v.weight", il);      float *Wv = ld(c, nm, &nv);
    snprintf(nm, sizeof nm, "blk.%d.attn_output.weight", il); float *Wo = ld(c, nm, &no);
    snprintf(nm, sizeof nm, "blk.%d.attn_q_norm.weight", il); float *gq = ld(c, nm, &nqn);
    snprintf(nm, sizeof nm, "blk.%d.attn_k_norm.weight", il); float *gk = ld(c, nm, &nkn);
    if (!Wq || !Wk || !Wv || !gq || !gk) return 2;
    printf("layer %d: Wq %lld out, Wk %lld, Wv %lld, Wo %lld, q_norm %lld, k_norm %lld\n",
           il, (long long) (nq / NE), (long long) (nk / NE), (long long) (nv / NE), (long long) (no / (N_HEAD * HD)),
           (long long) nqn, (long long) nkn);

    int64_t nx = 0;
    char fn[128]; snprintf(fn, sizeof fn, "hc_mixed_L%d_0", il);
    float *x = ldref(argv[2], fn, &nx);
    if (!x || nx != NE) { fprintf(stderr, "input missing or not %d wide (n=%lld)\n", NE, (long long) nx); return 2; }

    const int nout = (int) (nq / NE);          /* 8192 = q | gate */
    float *qg = calloc((size_t) nout, sizeof(float));
    for (int r = 0; r < nout; ++r) {
        const float *W = Wq + (size_t) r * NE;
        float acc = 0;
        for (int i = 0; i < NE; ++i) acc += W[i] * x[i];
        qg[r] = acc;
    }
    float *vv = calloc((size_t) N_KV * HD, sizeof(float));
    for (int r = 0; r < N_KV * HD; ++r) {
        const float *W = Wv + (size_t) r * NE;
        float acc = 0;
        for (int i = 0; i < NE; ++i) acc += W[i] * x[i];
        vv[r] = acc;
    }
    float *kk = calloc((size_t) N_KV * HD, sizeof(float));
    for (int r = 0; r < N_KV * HD; ++r) {
        const float *W = Wk + (size_t) r * NE;
        float acc = 0;
        for (int i = 0; i < NE; ++i) acc += W[i] * x[i];
        kk[r] = acc;
    }

    int64_t r1 = 0, r2 = 0, r3 = 0, r4 = 0, r5 = 0;
    snprintf(fn, sizeof fn, "Qcur_normed_L%d_0", il); float *rq = ldref(argv[2], fn, &r1);
    snprintf(fn, sizeof fn, "Kcur_normed_L%d_0", il); float *rk = ldref(argv[2], fn, &r2);
    snprintf(fn, sizeof fn, "Vcur_L%d_0", il);        float *rv = ldref(argv[2], fn, &r3);
    snprintf(fn, sizeof fn, "gate_sigmoid_L%d_0", il); float *rg = ldref(argv[2], fn, &r4);
    snprintf(fn, sizeof fn, "attn_pregate_L%d_0", il); float *rp = ldref(argv[2], fn, &r5);

    printf("--- Vcur (no norm, no rope) ---\n");
    cmp("Wv @ x", vv, rv, N_KV * HD);

    printf("--- q/gate split A: [all q (4096) | all gate (4096)] ---\n");
    {
        float *q = malloc((size_t) N_HEAD * HD * sizeof(float));
        float *g = malloc((size_t) N_HEAD * HD * sizeof(float));
        memcpy(q, qg, (size_t) N_HEAD * HD * sizeof(float));
        memcpy(g, qg + N_HEAD * HD, (size_t) N_HEAD * HD * sizeof(float));
        float *qn = malloc((size_t) N_HEAD * HD * sizeof(float));
        head_norm(q, gq, N_HEAD, qn);
        cmp("rms_norm(Wq@x)[0:4096]", qn, rq, N_HEAD * HD);
        for (int i = 0; i < N_HEAD * HD; ++i) g[i] = 1.0f / (1.0f + expf(-g[i]));
        cmp("sigmoid(Wq@x)[4096:]", g, rg, N_HEAD * HD);
    }
    printf("--- q/gate split B: per head [q(256) | gate(256)] ---\n");
    {
        float *q = malloc((size_t) N_HEAD * HD * sizeof(float));
        float *g = malloc((size_t) N_HEAD * HD * sizeof(float));
        for (int h = 0; h < N_HEAD; ++h) {
            memcpy(q + (size_t) h * HD, qg + (size_t) h * 2 * HD, (size_t) HD * sizeof(float));
            memcpy(g + (size_t) h * HD, qg + (size_t) h * 2 * HD + HD, (size_t) HD * sizeof(float));
        }
        float *qn = malloc((size_t) N_HEAD * HD * sizeof(float));
        head_norm(q, gq, N_HEAD, qn);
        cmp("rms_norm(q per head)", qn, rq, N_HEAD * HD);
        for (int i = 0; i < N_HEAD * HD; ++i) g[i] = 1.0f / (1.0f + expf(-g[i]));
        cmp("sigmoid(gate per head)", g, rg, N_HEAD * HD);
    }

    float *kn = malloc((size_t) N_KV * HD * sizeof(float));
    head_norm(kk, gk, N_KV, kn);
    printf("--- k norm ---\n");
    cmp("rms_norm(Wk@x)", kn, rk, N_KV * HD);

    printf("--- attention at position 0 (softmax of one key = 1, so out = v) ---\n");
    if (rp) {
        /* which kv head each q head reads: interleaved (h % n_kv) or blocked (h / (n_head/n_kv)). The numbers choose --
         * h % 2 gave cos 0.526, so the broadcast is not interleaved and the blocked form is the candidate. */
        float *rep = malloc((size_t) N_HEAD * HD * sizeof(float));
        for (int h = 0; h < N_HEAD; ++h)
            memcpy(rep + (size_t) h * HD, vv + (size_t) (h % N_KV) * HD, (size_t) HD * sizeof(float));
        cmp("v repeated  h % 2", rep, rp, N_HEAD * HD);
        for (int h = 0; h < N_HEAD; ++h)
            memcpy(rep + (size_t) h * HD, vv + (size_t) (h / (N_HEAD / N_KV)) * HD, (size_t) HD * sizeof(float));
        cmp("v repeated  h / 8", rep, rp, N_HEAD * HD);
        /* and the gate placement: pregate is the raw attention output, so pregate * sigmoid is NOT it */
        float *gg = ldref(argv[2], rg ? "gate_sigmoid_L3_0" : "gate_sigmoid_L3_0", &r4);
        if (gg) {
            for (int h = 0; h < N_HEAD; ++h)
                memcpy(rep + (size_t) h * HD, vv + (size_t) (h / (N_HEAD / N_KV)) * HD, (size_t) HD * sizeof(float));
            for (int i = 0; i < N_HEAD * HD; ++i) rep[i] *= gg[i];
            cmp("v(h/8) * sigmoid(gate)", rep, rp, N_HEAD * HD);
        }
    }
    (void) Wo; (void) no;
    return 0;
}
