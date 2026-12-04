#ifndef WUBU_GQA_H
#define WUBU_GQA_H

#ifdef __cplusplus
extern "C" {
#endif

/* Grouped-query attention for ONE query token over a selected set of cached positions.
 *   q   [n_head][d]              (already RoPE'd and QK-normed by the caller)
 *   k   [n_kv_pos][n_kv][d]
 *   v   [n_kv_pos][n_kv][dv]
 *   sel_idx [n_sel]              token positions to attend; NULL = all n_kv_pos
 *   out [n_head][dv]   scratch [n_sel]
 * n_head must be a multiple of n_kv (Qwen4: 16 / 2 = 8). Returns 1 on success. */
int wubu_gqa_attend(const float *q, const float *k, const float *v,
                    const int *sel_idx, int n_sel,
                    float *out, float *scratch,
                    int n_head, int n_kv, int d, int dv, int n_kv_pos, float scale);

int wubu_gqa_attend_ref(const float *q, const float *k, const float *v,
                        const int *sel_idx, int n_sel,
                        float *out, float *scratch,
                        int n_head, int n_kv, int d, int dv, int n_kv_pos, float scale);

#ifdef __cplusplus
}
#endif
#endif
