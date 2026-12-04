// q4_idx_parity.c -- QSA's pooled indexer: raw keys, mean pooling, norm, rope, and the lightning-indexer score.
//
// The indexer is retrieval, not attention: it scores blocks of `compress_ratio` cache cells so that only `top_k` of them are kept.
// Every part of it is ordinary arithmetic once the order is known, and the order is unusual in one place -- pooling happens BEFORE
// the norm and the rope, so a pooled key is the mean of raw keys and then normed and rotated at the block's FIRST member position.
// Reversing that (norm, then mean) gives a different vector and no error.
//
// This computes the live pools from the reference's own layer input and compares the score matrix against its indexer_score.
// Pools the reference masked out come back as -inf; those are skipped, and the count is reported so a silent mismatch is visible.
//
// Build: make q4_idx_parity
// Usage: ./q4_idx_parity <shard1.gguf> <refdir> <layer> <n_tok> <kpool>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "gguf_reader.h"

#define NE       2048
#define IDX_DIM  128
#define N_IDX_H  4
#define ROPE_DIM 64
#define EPS      1e-6f
#define FREQ_BASE 10000000.0f

static float *ldg(gguf_ctx *c, const char *n, int64_t *nn)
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

static void rms_norm(const float *x, const float *g, int n, float *out)
{
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += (double) x[i] * x[i];
    const float inv = 1.0f / sqrtf((float) (ss / n) + EPS);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * g[i];
}

/* IMRoPE as measured on the attention path: NeoX halves over the first rope_dim of each head, theta = base^(-i/(rope_dim/2)) */
static void rope(float *x, int pos, int hd, int rd)
{
    const int np = rd / 2;
    for (int i = 0; i < np; ++i) {
        const float theta = powf(FREQ_BASE, -(float) i / (float) np);
        const float ang = (float) pos * theta;
        const float c = cosf(ang), s = sinf(ang);
        const float a = x[i], b = x[i + np];
        x[i] = a * c - b * s;
        x[i + np] = a * s + b * c;
    }
    (void) hd;
}

int main(int argc, char **argv)
{
    if (argc < 6) { fprintf(stderr, "usage: %s <shard1> <refdir> <layer> <n_tok> <kpool>\n", argv[0]); return 2; }
    const int il = atoi(argv[3]), nt = atoi(argv[4]), kpool = atoi(argv[5]);
    gguf_ctx *c = gguf_open(argv[1]);
    if (!c || !gguf_buffer_data(c)) { fprintf(stderr, "gguf open failed\n"); return 2; }

    char nm[128];
    int64_t nq = 0, nk = 0, nqn = 0, nkn = 0;
    snprintf(nm, sizeof nm, "blk.%d.indexer.q_proj.weight", il); float *Wq = ldg(c, nm, &nq);
    snprintf(nm, sizeof nm, "blk.%d.indexer.k_proj.weight", il); float *Wk = ldg(c, nm, &nk);
    snprintf(nm, sizeof nm, "blk.%d.indexer.q_norm.weight", il); float *gq = ldg(c, nm, &nqn);
    snprintf(nm, sizeof nm, "blk.%d.indexer.k_norm.weight", il); float *gk = ldg(c, nm, &nkn);
    if (!Wq || !Wk || !gq || !gk) return 2;
    printf("layer %d: q_proj %lld out, k_proj %lld out, norms %lld/%lld, %d tokens, kpool %d\n",
           il, (long long) (nq / NE), (long long) (nk / NE), (long long) nqn, (long long) nkn, nt, kpool);

    char fn[128];
    int64_t nx = 0;
    snprintf(fn, sizeof fn, "hc_mixed_L%d_0", il);
    float *x = ldref(argv[2], fn, &nx);
    if (!x || nx != (int64_t) nt * NE) { fprintf(stderr, "input missing or wrong size (%lld)\n", (long long) nx); return 2; }

    /* raw keys, one per token */
    float *kraw = calloc((size_t) nt * IDX_DIM, sizeof(float));
    for (int t = 0; t < nt; ++t)
        for (int o = 0; o < IDX_DIM; ++o) {
            const float *row = Wk + (size_t) o * NE;
            const float *xt = x + (size_t) t * NE;
            double acc = 0;
            for (int i = 0; i < NE; ++i) acc += (double) row[i] * xt[i];
            kraw[(size_t) t * IDX_DIM + o] = (float) acc;
        }

    /* pooled keys: mean of the block's raw keys, THEN norm and rope at the block's first position */
    const int npool = (nt + kpool - 1) / kpool;
    float *kpoolv = calloc((size_t) npool * IDX_DIM, sizeof(float));
    for (int b = 0; b < npool; ++b) {
        float mean[IDX_DIM] = {0};
        int cnt = 0;
        for (int j = b * kpool; j < (b + 1) * kpool && j < nt; ++j, ++cnt)
            for (int i = 0; i < IDX_DIM; ++i) mean[i] += kraw[(size_t) j * IDX_DIM + i];
        for (int i = 0; i < IDX_DIM; ++i) mean[i] /= (float) cnt;
        float *dst = kpoolv + (size_t) b * IDX_DIM;
        rms_norm(mean, gk, IDX_DIM, dst);
        rope(dst, b * kpool, IDX_DIM, ROPE_DIM);
    }

    /* q: project, reshape [idx_dim, n_head], per-head norm, rope at the token's position */
    float *qv = calloc((size_t) nt * N_IDX_H * IDX_DIM, sizeof(float));
    for (int t = 0; t < nt; ++t)
        for (int h = 0; h < N_IDX_H; ++h)
            for (int o = 0; o < IDX_DIM; ++o) {
                const float *row = Wq + (size_t) ((size_t) h * IDX_DIM + o) * NE;
                const float *xt = x + (size_t) t * NE;
                double acc = 0;
                for (int i = 0; i < NE; ++i) acc += (double) row[i] * xt[i];
                qv[((size_t) t * N_IDX_H + h) * IDX_DIM + o] = (float) acc;
            }
    for (int t = 0; t < nt; ++t)
        for (int h = 0; h < N_IDX_H; ++h) {
            float *qh = qv + ((size_t) t * N_IDX_H + h) * IDX_DIM;
            float tmp[IDX_DIM];
            rms_norm(qh, gq, IDX_DIM, tmp);
            rope(tmp, t, IDX_DIM, ROPE_DIM);
            memcpy(qh, tmp, sizeof tmp);
        }

    /* score[p][t] = sum_h (1/sqrt(idx_dim)) * relu(q_t,h . k_p) */
    int64_t ns = 0;
    snprintf(fn, sizeof fn, "indexer_score_L%d_0", il);
    float *refscore = ldref(argv[2], fn, &ns);
    if (!refscore) return 2;
    const int ncell = (int) (ns / nt);
    printf("score shape: %lld values -> %d pool cells x %d tokens (ne0 = pool cells)\n", (long long) ns, ncell, nt);
    const float w = 1.0f / sqrtf((float) IDX_DIM);
    int cmp_n = 0, inf_agree = 0, inf_disagree = 0;
    double sa = 0, sb = 0, sab = 0; float mx = 0;
    for (int b = 0; b < npool; ++b) {
        for (int t = 0; t < nt; ++t) {
            double acc = 0;
            for (int h = 0; h < N_IDX_H; ++h) {
                const float *qh = qv + ((size_t) t * N_IDX_H + h) * IDX_DIM;
                const float *kh = kpoolv + (size_t) b * IDX_DIM;
                double d = 0;
                for (int i = 0; i < IDX_DIM; ++i) d += (double) qh[i] * kh[i];
                if (d > 0) acc += w * d;                      /* rectified */
            }
            const float ours = (float) acc;
            /* ggml names this [n_pool, n_tokens] with ne0 = n_pool, so the pool index varies fastest */
            const float ref = refscore[(size_t) t * ncell + b];
            if (!isfinite(ref) || ref < -1e30f) { inf_agree++; continue; }   /* masked: ggml fills a huge negative, not -inf */
            if (!isfinite(ours)) { inf_disagree++; continue; }
            sa += (double) ours * ours; sb += (double) ref * ref; sab += (double) ours * ref;
            if (fabsf(ours - ref) > mx) mx = fabsf(ours - ref);
            cmp_n++;
        }
    }
    printf("pool cells in dump: %d, live compared: %d, ref-masked: %d\n", ncell, cmp_n, inf_agree);
    /* which pools the reference leaves visible, per token -- the causal rule for pooling is not documented anywhere */
    for (int t = 0; t < nt && t < 4; ++t) {
        printf("  token %d visible pools:", t);
        for (int b = 0; b < ncell && b < 12; ++b) {
            const float r = refscore[(size_t) t * ncell + b];
            if (isfinite(r) && r > -1e30f) printf(" %d", b);
        }
        printf("\n");
    }
    if (cmp_n) printf("indexer_score  our_rms=%9.6f ref_rms=%9.6f max|d|=%9.6f cos=%9.6f\n",
                      sqrt(sa / cmp_n), sqrt(sb / cmp_n), (double) mx, sab / sqrt(sa * sb + 1e-30));

    /* the pooled keys themselves */
    int64_t nrk = 0;
    snprintf(fn, sizeof fn, "indexer_k_L%d_0", il);
    float *refk = ldref(argv[2], fn, &nrk);
    if (refk && nrk >= (int64_t) npool * IDX_DIM) {
        double a = 0, bb = 0, ab = 0; float m2 = 0;
        for (int i = 0; i < npool * IDX_DIM; ++i) {
            a += (double) kpoolv[i] * kpoolv[i]; bb += (double) refk[i] * refk[i]; ab += (double) kpoolv[i] * refk[i];
            if (fabsf(kpoolv[i] - refk[i]) > m2) m2 = fabsf(kpoolv[i] - refk[i]);
        }
        printf("indexer_k (pooled)  our_rms=%9.6f ref_rms=%9.6f max|d|=%9.6f cos=%9.6f\n",
               sqrt(a / (npool * IDX_DIM)), sqrt(bb / (npool * IDX_DIM)), (double) m2, ab / sqrt(a * bb + 1e-30));
    }
    (void) inf_disagree;
    return 0;
}
