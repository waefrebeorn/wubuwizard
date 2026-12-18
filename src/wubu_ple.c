/* wubu_ple.c -- Qwen4 per-layer embedding: host-side n-gram hash, row gather, gated projections, dilated causal conv.
 *
 * The arithmetic was verified against llama.cpp before this module existed (tools/q4_ple_hash.c, tools/q4_ple_gate.c): the gather
 * is bit-exact on all 16 heads and the gate matches to 1e-5. This file adds the one dimension those tools could not cover -- the
 * sequence history that both the hash window and the dilated conv need.
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "wubu_ple.h"
#include "wubu_dequant_iq4nl.h"
#include "gguf_reader.h"                     /* dequantize_q8_0_row for the Q8_0 --ple table */

#define PLE_EPS 1e-6f

void wubu_ple_group_norm(const float *x, const float *w, int n_embd, int hc, float eps, float *out)
{
    for (int s = 0; s < hc; ++s) {
        const float *xs = x + (size_t) s * n_embd;
        double ss = 0.0;
        for (int i = 0; i < n_embd; ++i) ss += (double) xs[i] * xs[i];
        const float inv = 1.0f / sqrtf((float) (ss / n_embd) + eps);
        for (int i = 0; i < n_embd; ++i) out[(size_t) s * n_embd + i] = xs[i] * inv * w[(size_t) s * n_embd + i];
    }
}

int wubu_ple_gate(const wubu_ple_t *p, const float *key, const float *query, float *gate_out)
{
    const size_t ne = (size_t) p->n_embd;
    for (int s = 0; s < p->hc; ++s) {
        double d = 0.0;
        for (int i = 0; i < p->n_embd; ++i) d += (double) key[(size_t) s * ne + i] * query[(size_t) s * ne + i];
        const float sc = (float) d / sqrtf((float) p->n_embd);
        float a = fabsf(sc);
        if (a < 1e-6f) a = 1e-6f;
        const float mag = sqrtf(a);
        const float sg = (sc > 0.0f) - (sc < 0.0f);
        gate_out[s] = 1.0f / (1.0f + expf(-sg * mag));
    }
    return 1;
}

int wubu_ple_hash_rows(const wubu_ple_t *p, const int32_t *prev, int n_prev, int32_t tok, int64_t *rows)
{
    if (!p || !rows || p->ngram < 2 || p->ngram > 8) return 0;

    /* ctx[0] is this token, ctx[s] the one s positions back. A missing predecessor reads as EOS, and an EOS cuts the window, so
     * every older slot also becomes EOS -- that is what the reference does and it is not the same as skipping them. */
    int32_t ctx[8];
    ctx[0] = tok;
    int cut = 0;
    for (int s = 1; s < p->ngram; ++s) {
        int32_t t = PLE_EOS_UNSET;
        const int back = n_prev - s;
        if (!cut && back >= 0 && prev) t = prev[back];
        if (cut || t < 0 || t == p->eos_id) cut = 1;
        ctx[s] = cut ? p->eos_id : t;
    }

    for (int n = 2; n <= p->ngram; ++n) {
        uint64_t mixed = (uint64_t) (int64_t) ctx[0] * p->mult[0];
        for (int j = 1; j < n; ++j) mixed ^= (uint64_t) (int64_t) ctx[j] * p->mult[j];
        const int base = (n - 2) * p->per_gram;
        for (int g = 0; g < p->per_gram; ++g) {
            const int h = base + g;
            if (h >= p->n_heads) return 0;
            rows[h] = (int64_t) (mixed % (uint64_t) p->vocab[h]) + p->offset[h];
            if (rows[h] < 0 || rows[h] >= p->n_rows) return 0;
        }
    }
    return 1;
}

int wubu_ple_state_init(const wubu_ple_t *p, wubu_ple_state_t *st)
{
    if (!p || !st) return 0;
    memset(st, 0, sizeof *st);
    const size_t hc_dim = (size_t) p->hc * p->n_embd;
    /* taps at t, t-dilation, ... t-(kern-1)*dilation */
    st->n_taps = (p->kern - 1) * p->dilation;
    if (st->n_taps < 1) st->n_taps = 1;
    st->conv_hist = calloc((size_t) st->n_taps * hc_dim, sizeof(float));
    st->rows   = calloc((size_t) p->n_heads, sizeof(int64_t));
    st->emb    = calloc(hc_dim, sizeof(float));
    st->key    = calloc(hc_dim, sizeof(float));
    st->kn     = calloc(hc_dim, sizeof(float));
    st->qn     = calloc(hc_dim, sizeof(float));
    st->gated  = calloc(hc_dim, sizeof(float));
    st->nrm    = calloc(hc_dim, sizeof(float));
    st->co     = calloc(hc_dim, sizeof(float));
    st->value  = calloc((size_t) p->n_embd, sizeof(float));
    return st->conv_hist && st->rows && st->emb && st->key && st->kn && st->qn && st->gated && st->nrm && st->co && st->value;
}

void wubu_ple_state_free(wubu_ple_state_t *st)
{
    if (!st) return;
    free(st->conv_hist); free(st->rows); free(st->emb); free(st->key); free(st->kn);
    free(st->qn); free(st->gated); free(st->nrm); free(st->co); free(st->value);
    memset(st, 0, sizeof *st);
}

static float silu(float x) { return x / (1.0f + expf(-x)); }

int wubu_ple_step(const wubu_ple_t *p, wubu_ple_state_t *st,
                  const int32_t *prev, int n_prev, int32_t tok,
                  const float *hidden, float *out)
{
    if (!p || !st || !hidden || !out) return 0;
    const size_t ne = (size_t) p->n_embd;
    const size_t hc_dim = (size_t) p->hc * ne;

    if (!wubu_ple_hash_rows(p, prev, n_prev, tok, st->rows)) return 0;

    /* gather: head-major slowest, matching ggml_get_rows then a flatten of [head_dim, n_heads] */
    for (int h = 0; h < p->n_heads; ++h) {
        const uint8_t *row = p->table + (size_t) st->rows[h] * p->row_bytes;
        float *dst = st->emb + (size_t) h * p->head_dim;
        if (p->table_type == GGML_TYPE_Q8_0)
            dequantize_q8_0_row(row, dst, p->head_dim);
        else
            wubu_dequant_iq4nl_row(row, dst, p->head_dim);
    }

    const int in = p->head_dim * p->n_heads;
    for (int r = 0; r < (int) hc_dim; ++r) {
        const float *W = p->w_key + (size_t) r * in;
        float acc = 0.0f;
        for (int c = 0; c < in; ++c) acc += W[c] * st->emb[c];
        st->key[r] = acc;
    }
    for (int r = 0; r < p->n_embd; ++r) {
        const float *W = p->w_value + (size_t) r * in;
        float acc = 0.0f;
        for (int c = 0; c < in; ++c) acc += W[c] * st->emb[c];
        st->value[r] = acc;
    }

    wubu_ple_group_norm(st->key, p->w_norm_key, p->n_embd, p->hc, PLE_EPS, st->kn);
    wubu_ple_group_norm(hidden, p->w_norm_query, p->n_embd, p->hc, PLE_EPS, st->qn);

    float gate[16];
    if (p->hc > 16) return 0;
    if (!wubu_ple_gate(p, st->kn, st->qn, gate)) return 0;
    for (int s = 0; s < p->hc; ++s)
        for (int i = 0; i < p->n_embd; ++i) st->gated[(size_t) s * ne + i] = st->value[i] * gate[s];

    wubu_ple_group_norm(st->gated, p->w_norm_conv, p->n_embd, p->hc, PLE_EPS, st->nrm);

    /* causal, dilated-by-ngram depthwise conv over the hc_dim channels:
     *     out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
     * The history holds the last n_taps normalised vectors, oldest first, and the current one goes last. */
    const int K = p->kern;
    for (int c = 0; c < (int) hc_dim; ++c) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) {
            const int back = (K - 1 - k) * p->dilation;    /* how far before t this tap reads */
            const float x = back == 0 ? st->nrm[c]
                                      : st->conv_hist[(size_t) (st->n_taps - back) * hc_dim + c];
            acc += (double) p->w_conv1d[(size_t) k + (size_t) K * c] * x;
        }
        st->co[c] = silu((float) acc);
    }

    for (size_t i = 0; i < hc_dim; ++i) out[i] = hidden[i] + st->gated[i] + st->co[i];

    /* push the current normalised vector into the history ring (oldest first) */
    if (st->n_taps > 1)
        memmove(st->conv_hist, st->conv_hist + hc_dim, (size_t) (st->n_taps - 1) * hc_dim * sizeof(float));
    memcpy(st->conv_hist + (size_t) (st->n_taps - 1) * hc_dim, st->nrm, hc_dim * sizeof(float));
    if (st->filled < st->n_taps) st->filled++;
    return 1;
}
