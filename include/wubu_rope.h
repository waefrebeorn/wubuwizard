#ifndef WUBU_ROPE_H
#define WUBU_ROPE_H

#ifdef __cplusplus
extern "C" {
#endif

/* Partial rotary embedding, in place.
 *   x[n_head][head_dim]; rotates the first n_rot dims of each head, leaves the rest untouched.
 *   interleaved = 0 -> rotate_half halves; 1 -> adjacent pairs (interleaved).
 * Qwen4: head_dim 256, n_rot 64, freq_base 1e7, rotate_half. Returns 1 on success. */
int wubu_rope_apply(float *x, int n_head, int head_dim, int n_rot, int pos, float freq_base, int interleaved);
int wubu_rope_apply_ref(float *x, int n_head, int head_dim, int n_rot, int pos, float freq_base, int interleaved);

#ifdef __cplusplus
}
#endif
#endif
