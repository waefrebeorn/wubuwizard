#ifndef WUBU_MAMBA2_H
#define WUBU_MAMBA2_H

/* Mamba-2 selective scan core for hybrid models (Qwen4-35B-A3B: 30 of 40 layers are SSM).
 * See src/wubu_mamba2.c for the parameterisation and the discretisation used. */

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

#ifdef __cplusplus
}
#endif
#endif
