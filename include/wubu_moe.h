#ifndef WUBU_MOE_H
#define WUBU_MOE_H

#ifdef __cplusplus
extern "C" {
#endif

/* Qwen4 routing: softmax over n_expert, top n_use, weights renormalised to sum 1 (norm_w).
 * scratch must hold n_expert floats. Ties resolve to the lower index. Returns 1 on success. */
int wubu_moe_route(const float *logits, int n_expert, int n_use, int *out_idx, float *out_w, float *scratch);
int wubu_moe_route_ref(const float *logits, int n_expert, int n_use, int *out_idx, float *out_w);

/* Shared-expert gate: sigmoid(w . x) -- ONE scalar per token (Qwen4's ffn_gate_inp_shexp is [n_embd]). */
float wubu_moe_shexp_gate(const float *w, const float *x, int n_embd);

#ifdef __cplusplus
}
#endif
#endif
