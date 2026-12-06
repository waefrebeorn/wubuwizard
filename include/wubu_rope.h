#ifndef WUBU_ROPE_H
#define WUBU_ROPE_H

#define WUBU_ROPE_MAX_HALF 256   /* rotary half-dimension guard */

#ifdef __cplusplus
extern "C" {
#endif

/* Partial rotary embedding, in place.
 *   x[n_head][head_dim]; rotates the first n_rot dims of each head, leaves the rest untouched.
 *   interleaved = 0 -> rotate_half halves; 1 -> adjacent pairs (interleaved).
 * Qwen4: head_dim 256, n_rot 64, freq_base 1e7, style = INTERLEAVED (1).
 * Verified against ggml's dispatch: GGML_ROPE_TYPE_NEOX and _MROPE both call rotate_pairs(n_dims, n_dims/2, ...), i.e.
 * half-split, while _IMROPE is the adjacent-pair variant -- and qwen4exp.cpp says "// Apply IMRoPE". Defaulting to
 * rotate_half here would be the wrong style for this model and invisible to every norm/parity check. */
int wubu_rope_apply(float *x, int n_head, int head_dim, int n_rot, int pos, float freq_base, int interleaved);
int wubu_rope_apply_ref(float *x, int n_head, int head_dim, int n_rot, int pos, float freq_base, int interleaved);

#ifdef __cplusplus
}
#endif
#endif
