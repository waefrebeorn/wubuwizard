/* wubu_attn_qkv.c -- the q/k/v projection chain of a Qwen4 attention layer.
 *
 * ORDER, from llama.cpp qwen4exp.cpp build_layer_attn:
 *   1. wq holds [q | gate] INTERLEAVED PER HEAD  ("full attention: wq holds [q|gate] interleaved per head", q4.cpp:268)
 *      so head h's q is at offset h*2*d within the projection and its gate is the NEXT d values.
 *   2. q is reshaped per head and RMS-normalised with attn_q_norm [d] (one gamma shared across heads)
 *   3. k = wk @ x, normalised with attn_k_norm [d]; v = wv @ x with NO norm
 *   4. rotary is applied to q and k ONLY, never to v, and in INTERLEAVED style (IMRoPE -- see wubu_rope.h)
 *   5. the gate half is untouched by norm and rotary; it is sigmoided at the end and multiplies the attention output
 *
 * Getting the q|gate interleave wrong is a silent failure: taking the first 4096 values as q and the last 4096 as gate
 * gives the right shapes, the right norms, and a model that attends with half its own gate vector as queries.
 *
 * GATE: `make attn_qkv_test` -- against an independent evaluation, plus the interleave property: perturbing one value in
 * the gate half must leave q unchanged and vice versa.
 */
#include "wubu_attn_qkv.h"
#include "wubu_attn_prep.h"
#include "wubu_rope.h"

#include <string.h>

static void mv(const float *W, const float *x, int out, int in, float *y)
{
    for (int r = 0; r < out; ++r) {
        const float *Wr = W + (size_t) r * in;
        float acc = 0.0f;
        for (int c = 0; c < in; ++c) acc += Wr[c] * x[c];
        y[r] = acc;
    }
}

int wubu_q4_attn_qkv(const wubu_q4_attn_w_t *W, const wubu_q4_attn_dims_t *d, const float *x, int pos,
                     float *q, float *k, float *v, float *gate, float *scratch)
{
    if (!W || !d || !x || !q || !k || !v || !gate || !scratch) return 0;
    const int NH = d->n_head, NKV = d->n_kv, DH = d->d, DV = d->dv;

    /* 1. fused q|gate projection: 2*d per head, q first then gate within each head */
    float *qg = scratch;                                   /* NH * 2 * DH */
    mv(W->attn_q, x, NH * 2 * DH, d->n_embd, qg);
    for (int h = 0; h < NH; ++h) {
        memcpy(q + (size_t) h * DH, qg + (size_t) h * 2 * DH, (size_t) DH * sizeof(float));
        memcpy(gate + (size_t) h * DH, qg + (size_t) h * 2 * DH + DH, (size_t) DH * sizeof(float));
    }

    /* 2. k and v */
    mv(W->attn_k, x, NKV * DH, d->n_embd, k);
    mv(W->attn_v, x, NKV * DV, d->n_embd, v);

    /* 3. QK RMS norms (v and gate are NOT normalised) */
    if (!wubu_rmsnorm_heads(q, NH, DH, W->attn_q_norm, d->rms_eps)) return 0;
    if (!wubu_rmsnorm_heads(k, NKV, DH, W->attn_k_norm, d->rms_eps)) return 0;

    /* 4. interleaved rotary on q and k only */
    if (!wubu_rope_apply(q, NH, DH, d->n_rot, pos, d->freq_base, 1)) return 0;
    if (!wubu_rope_apply(k, NKV, DH, d->n_rot, pos, d->freq_base, 1)) return 0;
    return 1;
}

size_t wubu_q4_attn_qkv_scratch(const wubu_q4_attn_dims_t *d)
{
    return (size_t) d->n_head * 2 * d->d + 8;
}
