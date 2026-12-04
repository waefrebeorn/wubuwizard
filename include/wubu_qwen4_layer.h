#ifndef WUBU_QWEN4_LAYER_H
#define WUBU_QWEN4_LAYER_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Qwen4-35B-A3B geometry, from the GGUF metadata and the 882 tensor shapes:
 *   n_embd 2048, hc 4 (streams), hc_lr 256, n_k_head 16 x d_k 128, n_v_head 32 x d_v 128,
 *   conv_dim 8192, dt_rank 32, n_expert 256, n_expert_use 8, ff_exp 512, ff_shexp 512, d_conv 4. */
typedef struct {
    int n_embd, hc, hc_lr;
    int n_k_head, d_k, n_v_head, d_v;
    int key_dim, conv_dim, dt_rank, d_conv;
    int n_expert, n_expert_use, n_ff_exp, n_ff_shexp;
    /* full-attention layers only (0 = none): Qwen4 alternates linear-attention layers with these */
    int n_head_attn, n_kv_attn, attn_hd, rope_dim;
    float rope_base;
    float rms_eps, qscale;
} wubu_q4_dims_t;

/* All weights are float32, row-major [out][in] (GGUF ne0 = in). */
typedef struct {
    const float *hc_attn_norm, *hc_attn_down_inject, *hc_attn_up;
    const float *hc_ffn_norm,  *hc_ffn_down_inject,  *hc_ffn_up;
    const float *attn_qkv_gate;
    const float *ssm_conv1d, *ssm_beta_alpha, *ssm_a, *ssm_dt_bias, *ssm_norm, *ssm_out;
    const float *ffn_gate_inp, *ffn_gate_exps, *ffn_up_exps, *ffn_down_exps;
    const float *ffn_gate_inp_shexp, *ffn_gate_shexp, *ffn_up_shexp, *ffn_down_shexp;
    /* full-attention weights; is_attn selects this block instead of the delta block */
    int is_attn;
    const float *attn_q, *attn_k, *attn_v, *attn_o, *attn_q_norm, *attn_k_norm;
} wubu_q4_layer_t;

/* One recurrent layer step. `streams` is [hc][n_embd] in/out (the four residual streams);
 * `state` is wubu_qwen4_state_floats() floats, carried across tokens; `scratch` must be
 * wubu_qwen4_scratch_floats(). Returns 1 on success. */
int wubu_qwen4_layer_moe(const wubu_q4_layer_t *L, const wubu_q4_dims_t *d,
                         float *streams, float *state, float *scratch);

/* The same layer, for layers that need a position and a KV cache (full attention). `kv_cache` is a
 * wubu_q4_attn_cache_t*, opaque here so this header does not drag the attention block in; pass NULL for
 * linear-attention layers. wubu_qwen4_layer_moe is this with pos 0 and no cache. */
int wubu_qwen4_layer_step(const wubu_q4_layer_t *L, const wubu_q4_dims_t *d, float *streams,
                          int pos, void *kv_cache, float *state, float *scratch);

size_t wubu_qwen4_scratch_floats(const wubu_q4_dims_t *d);
size_t wubu_qwen4_state_floats(const wubu_q4_dims_t *d);

#ifdef __cplusplus
}
#endif
#endif
