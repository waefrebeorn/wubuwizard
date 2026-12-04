#ifndef WUBU_Q4_ATTN_H
#define WUBU_Q4_ATTN_H

/* Qwen4's full-attention block. Every layout here was settled by measurement against llama.cpp, not by reading names:
 *
 *   q projection      per head [q(hd) | gate(hd)] -- NOT [all q | all gate]; the half-and-half split is uncorrelated (cos 0.116)
 *   q/k norms         RMS over hd per head, one gamma of hd shared by every head
 *   rope              NeoX halves (i, i + rope_dim/2) over the first rope_dim of each head -- the mode constant says IMROPE
 *                     ("interleaved"), which is the mRoPE section layout, not the rotation pairing; the interleaved pairing scores
 *                     0.987, close enough to pass a careless glance
 *   GQA               blocked: query head h reads KV head h / (n_head / n_kv), not h % n_kv (which is uncorrelated, cos 0.526)
 *   attention         causal softmax scaled by 1/sqrt(hd); the no-scale control scores 0.975
 *   gate              applied AFTER attention, on the output, before the projection (pregate has v's rms, not v*gate's)
 */

#include <stddef.h>

#include "wubu_qwen4_layer.h"

typedef struct {
    const float *wq;        /* [2*n_head*hd][n_embd]  per-head interleaved [q|gate] */
    const float *wk;        /* [n_kv*hd][n_embd] */
    const float *wv;        /* [n_kv*hd][n_embd] */
    const float *wo;        /* [n_embd][n_head*hd] */
    const float *gq, *gk;   /* [hd] each */
    int n_embd, n_head, n_kv, hd, rope_dim;
    float rope_base;
} wubu_q4_attn_t;

/* KV cache: one slot per position, k and v each [n_kv*hd] wide. */
typedef struct {
    float *k, *v;
    int   cap;      /* positions allocated */
    int   len;      /* positions written */
} wubu_q4_attn_cache_t;

size_t wubu_q4_attn_scratch(const wubu_q4_attn_t *a);

int wubu_q4_attn_forward(const wubu_q4_attn_t *a, const float *x, int pos,
                         wubu_q4_attn_cache_t *cache, float *out, float *scratch,
                         float *q_out_opt, float *pregate_opt, float *gate_opt);

#endif
