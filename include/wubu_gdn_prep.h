#ifndef WUBU_GDN_PREP_H
#define WUBU_GDN_PREP_H

#ifdef __cplusplus
extern "C" {
#endif

/* Gated DeltaNet preprocessing, one token:
 *   qkvz      [2*key_dim + 2*value_dim]   output of attn_qkv_gate
 *   conv_w    [d_conv][2*key_dim + value_dim]    depthwise, NO bias in Qwen4's GGUF
 *   conv_state[d_conv-1][2*key_dim + value_dim]   in/out
 *   q_out [key_dim], k_out [key_dim], v_out [value_dim], z_out [value_dim] (z_out may be NULL)
 * Convolves only the qkv slice (never z), applies silu, then L2-normalises q and k per k-head.
 * Returns 1 on success. key_dim must equal n_k_head * d_k. */
int wubu_gdn_prep(const float *qkvz, const float *conv_w, float *conv_state,
                  float *q_out, float *k_out, float *v_out, float *z_out,
                  int key_dim, int value_dim, int d_conv, int n_k_head, int d_k, float eps);
int wubu_gdn_prep_ref(const float *qkvz, const float *conv_w, float *conv_state,
                      float *q_out, float *k_out, float *v_out, float *z_out,
                      int key_dim, int value_dim, int d_conv, int n_k_head, int d_k, float eps);

#ifdef __cplusplus
}
#endif
#endif
