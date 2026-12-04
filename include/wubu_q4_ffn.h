#ifndef WUBU_Q4_FFN_H
#define WUBU_Q4_FFN_H

/* The feed-forward half of a Qwen4 block: router -> top-k experts -> shared expert.
 *
 * Extracted from wubu_qwen4_layer.c so a parity tool can run exactly this code on the reference's own `mixed` tensor
 * instead of reimplementing it (a second copy would be verified against itself, which proves nothing).
 *
 *   block = sum_k wsel[k] * down_k(silu(gate_k(x)) * up_k(x))  +  sigmoid(shexp_gate . x) * shexp(x)
 *
 * moe_out_opt / shexp_out_opt / gate_out_opt may be NULL; when given they receive the two halves and the scalar gate,
 * which is what llama.cpp names ffn_moe_out, ffn_shexp*gate and shared_expert_gate_sigmoid.
 */

#include "wubu_qwen4_layer.h"

void   wubu_q4_mv(const float *W, const float *x, int out, int in, float *y);
size_t wubu_q4_ffn_scratch(const wubu_q4_dims_t *d);

int wubu_q4_ffn(const wubu_q4_dims_t *d, const wubu_q4_layer_t *L, const float *mixed,
                float *block, float *scratch,
                float *moe_out_opt, float *shexp_out_opt, float *gate_out_opt);

#endif
