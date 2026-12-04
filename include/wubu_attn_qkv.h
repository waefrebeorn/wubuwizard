#ifndef WUBU_ATTN_QKV_H
#define WUBU_ATTN_QKV_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int n_embd, n_head, n_kv, d, dv;    /* Qwen4: 2048, 16, 2, 256, 256 */
    int n_rot;                          /* 64 (of d=256) */
    float rms_eps, freq_base;           /* 1e-6, 1e7 */
} wubu_q4_attn_dims_t;

/* Row-major [out][in]. attn_q is [2*n_head*d][n_embd] because q and gate are interleaved per head. */
typedef struct {
    const float *attn_q, *attn_k, *attn_v;
    const float *attn_q_norm, *attn_k_norm;      /* [d] each, shared across heads */
} wubu_q4_attn_w_t;

/* Produces q[n_head][d] (normed+roped), k[n_kv][d] (normed+roped), v[n_kv][dv] (raw), gate[n_head][d] (raw). */
int wubu_q4_attn_qkv(const wubu_q4_attn_w_t *W, const wubu_q4_attn_dims_t *d, const float *x, int pos,
                     float *q, float *k, float *v, float *gate, float *scratch);
size_t wubu_q4_attn_qkv_scratch(const wubu_q4_attn_dims_t *d);

#ifdef __cplusplus
}
#endif
#endif
