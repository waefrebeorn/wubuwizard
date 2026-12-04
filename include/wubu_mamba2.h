#ifndef WUBU_MAMBA2_H
#define WUBU_MAMBA2_H

/* Mamba-2 selective scan core for hybrid models (Qwen4-35B-A3B: 30 of 40 layers are SSM).
 * See src/wubu_mamba2.c for the parameterisation and the discretisation used. */

/* Depthwise causal conv with (d_conv-1) carried columns, then bias and silu.
 *   w[d_conv][d_inner], b[d_inner], x/y[T][d_inner], state[d_conv-1][d_inner] (oldest first, in/out) */
int wubu_mamba2_conv1d(const float *w, const float *b, const float *x,
                       float *state, float *y, int T, int d_inner, int d_conv);
int wubu_mamba2_conv1d_ref(const float *w, const float *b, const float *x,
                           float *state, float *y, int T, int d_inner, int d_conv);

#ifdef __cplusplus
extern "C" {
#endif

/* Carry the recurrence forward by T steps.
 *   A_log  [n_head][d_state]        per-head decay, shared across head_dim
 *   D      [n_head][head_dim]       skip connection
 *   dt_bias[n_head]                 dt_raw[T][n_head]
 *   B, C   [T][n_head][d_state]
 *   x, z   [T][n_head][head_dim]    z may be NULL (no gate)
 *   y      [T][n_head][head_dim]
 *   state  [n_head][head_dim][d_state]  in/out, carried across calls
 * Returns 1 on success, 0 on bad arguments. */
int wubu_mamba2_scan(const float *A_log, const float *D, const float *dt_bias,
                     const float *dt_raw, const float *B, const float *C,
                     const float *x, const float *z,
                     float *y, float *state,
                     int T, int n_head, int head_dim, int d_state);

/* Same signature, double-precision scalar implementation. This is the oracle the float path is gated against; it is not
 * a faster or slower variant, it exists so the gate has something independent to compare with. */
int wubu_mamba2_scan_ref(const float *A_log, const float *D, const float *dt_bias,
                         const float *dt_raw, const float *B, const float *C,
                         const float *x, const float *z,
                         float *y, float *state,
                         int T, int n_head, int head_dim, int d_state);

/* Geometry contract from llama.cpp's mamba2.cpp. Returns 0 unless every shape relation holds.
 *   conv_dim  = d_inner + 2*n_group*d_state      (the conv covers x, B and C)
 *   d_in_proj = d_inner + conv_dim + dt_rank
 * Qwen4: 4096 + 2*16*128 = 8192 conv width, 12320 d_in_proj. */
int wubu_mamba2_check_geometry(int d_inner, int n_head, int head_dim, int n_group, int d_state,
                               int dt_rank, int d_conv, int d_model);
int wubu_mamba2_conv_dim(int d_inner, int n_group, int d_state);
int wubu_mamba2_in_proj_dim(int d_inner, int n_group, int d_state, int dt_rank);

#ifdef __cplusplus
}
#endif
#endif
