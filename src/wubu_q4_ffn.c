/* wubu_q4_ffn.c -- Qwen4 feed-forward half: routed experts plus the shared expert.
 *
 * One owner for the block's FFN. The layer calls it; tools/q4_ffn_parity calls it with llama.cpp's own `mixed` tensor so
 * the comparison exercises production code rather than a test-local copy of it.
 */

#include <math.h>
#include <stddef.h>
#include <stdlib.h>

#include "wubu_q4_ffn.h"
#include "wubu_moe.h"

void wubu_q4_mv(const float *W, const float *x, int out, int in, float *y)
{
    for (int r = 0; r < out; ++r) {
        const float *Wr = W + (size_t) r * in;
        float acc = 0.0f;
        for (int c = 0; c < in; ++c) acc += Wr[c] * x[c];
        y[r] = acc;
    }
}

size_t wubu_q4_ffn_scratch(const wubu_q4_dims_t *d)
{
    const size_t nuse = (size_t) d->n_expert_use;
    const size_t e_dn = (size_t) (d->n_embd > d->n_ff_shexp ? d->n_embd : d->n_ff_shexp);
    return (size_t) d->n_expert                       /* route logits            */
         + 2u * (size_t) d->n_expert                  /* router scratch          */
         + 2u * nuse                                  /* idx, wsel               */
         + 2u * (size_t) d->n_ff_exp                  /* e_gate, e_up            */
         + e_dn                                       /* e_dn                    */
         + 2u * (size_t) d->n_ff_shexp;               /* s_gate, s_up            */
}

int wubu_q4_ffn(const wubu_q4_dims_t *d, const wubu_q4_layer_t *L, const float *mixed,
                float *block, float *scratch,
                float *moe_out_opt, float *shexp_out_opt, float *gate_out_opt)
{
    if (!d || !L || !mixed || !block || !scratch) return 0;
    if (d->n_embd <= 0 || d->n_expert <= 0 || d->n_expert_use <= 0) return 0;

    const int NE = d->n_embd;
    float *p = scratch;
    float *route = p; p += d->n_expert;
    float *rscr  = p; p += 2 * d->n_expert;
    int   *idx   = (int *) p; p += d->n_expert_use;
    float *wsel  = p; p += d->n_expert_use;
    float *e_gate = p; p += d->n_ff_exp;
    float *e_up   = p; p += d->n_ff_exp;
    float *e_dn   = p; p += (NE > d->n_ff_shexp ? NE : d->n_ff_shexp);
    float *s_gate = p; p += d->n_ff_shexp;
    float *s_up   = p;

    wubu_q4_mv(L->ffn_gate_inp, mixed, d->n_expert, NE, route);
    if (!wubu_moe_route(route, d->n_expert, d->n_expert_use, idx, wsel, rscr)) return 0;

    for (int i = 0; i < NE; ++i) block[i] = 0.0f;
    for (int s = 0; s < d->n_expert_use; ++s) {
        const int e = idx[s];
        const float *Wg = L->ffn_gate_exps + (size_t) e * d->n_ff_exp * NE;
        const float *Wu = L->ffn_up_exps   + (size_t) e * d->n_ff_exp * NE;
        const float *Wd = L->ffn_down_exps + (size_t) e * NE * d->n_ff_exp;
        wubu_q4_mv(Wg, mixed, d->n_ff_exp, NE, e_gate);
        wubu_q4_mv(Wu, mixed, d->n_ff_exp, NE, e_up);
        for (int i = 0; i < d->n_ff_exp; ++i) {
            const float g = e_gate[i];
            e_gate[i] = (g / (1.0f + expf(-g))) * e_up[i];      /* silu(gate) * up */
        }
        wubu_q4_mv(Wd, e_gate, NE, d->n_ff_exp, e_dn);
        for (int i = 0; i < NE; ++i) block[i] += wsel[s] * e_dn[i];
    }
    if (moe_out_opt) for (int i = 0; i < NE; ++i) moe_out_opt[i] = block[i];

    /* shared expert: a plain silu FFN scaled by ONE per-token sigmoid gate */
    const float sg = wubu_moe_shexp_gate(L->ffn_gate_inp_shexp, mixed, NE);
    wubu_q4_mv(L->ffn_gate_shexp, mixed, d->n_ff_shexp, NE, s_gate);
    wubu_q4_mv(L->ffn_up_shexp,   mixed, d->n_ff_shexp, NE, s_up);
    for (int i = 0; i < d->n_ff_shexp; ++i) {
        const float g = s_gate[i];
        s_gate[i] = (g / (1.0f + expf(-g))) * s_up[i];
    }
    wubu_q4_mv(L->ffn_down_shexp, s_gate, NE, d->n_ff_shexp, e_dn);
    for (int i = 0; i < NE; ++i) block[i] += sg * e_dn[i];

    if (shexp_out_opt) for (int i = 0; i < NE; ++i) shexp_out_opt[i] = sg * e_dn[i];
    if (gate_out_opt)  gate_out_opt[0] = sg;
    return 1;
}
