#ifndef WUBU_GDN_H
#define WUBU_GDN_H

#ifdef __cplusplus
extern "C" {
#endif

/* One Gated DeltaNet step (Qwen4's 30 recurrent layers; llama.cpp qwen3next family).
 *   q       [n_k_head][d_k]      L2-normalised, already scaled by qscale if desired
 *   k       [n_k_head][d_k]      L2-normalised
 *   v, z    [n_v_head][d_v]      z = output gate (may be NULL)
 *   beta_raw, alpha_raw, A_log, dt_bias   [n_v_head]
 *   state   [n_v_head][d_v][d_k] in/out
 *   y, out  [n_v_head][d_v]      y = pre-gate output; out = y * sigmoid(z)
 * n_v_head must be a multiple of n_k_head. Returns 1 on success. */
int wubu_gdn_step(const float *q, const float *k, const float *v, const float *z,
                  const float *beta_raw, const float *alpha_raw,
                  const float *A_log, const float *dt_bias,
                  float *state, float *y, float *out,
                  int n_v_head, int n_k_head, int d_k, int d_v, float qscale);
int wubu_gdn_step_ref(const float *q, const float *k, const float *v, const float *z,
                      const float *beta_raw, const float *alpha_raw,
                      const float *A_log, const float *dt_bias,
                      float *state, float *y, float *out,
                      int n_v_head, int n_k_head, int d_k, int d_v, float qscale);

#ifdef __cplusplus
}
#endif
#endif
