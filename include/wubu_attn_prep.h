#ifndef WUBU_ATTN_PREP_H
#define WUBU_ATTN_PREP_H

#ifdef __cplusplus
extern "C" {
#endif

/* Per-head RMS norm with ONE gamma of head_dim shared across heads (Qwen4's attn_q_norm / attn_k_norm are [256]).
 * Applied BEFORE rotary. In place on x[n_head][d]. */
int wubu_rmsnorm_heads(float *x, int n_head, int d, const float *gamma, float eps);
int wubu_rmsnorm_heads_ref(float *x, int n_head, int d, const float *gamma, float eps);

/* Mean-pool KV over `ratio` consecutive positions (Qwen4: compress_ratios 4 on the attention layers only).
 * k,v [n_pos][n_head][d] -> pk,pv [n_pos/ratio][n_head][d]. Returns the number of pooled entries. */
int wubu_kv_pool(const float *k, const float *v, int n_pos, int ratio,
                 float *pk, float *pv, int n_head, int d);

#ifdef __cplusplus
}
#endif
#endif
