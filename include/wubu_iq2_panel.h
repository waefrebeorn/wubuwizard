/* wubu_iq2_panel.h -- batched integer GEMM over decoded IQ2_XXS weight panels.
 *
 * The defect this addresses: at prefill, every weight of every expert row is decoded once per token, which is why the engine
 * runs at a flat 17.3 tok/s regardless of prompt length. A panel decodes 8 weight rows into int8 once and runs an integer
 * dot over the whole batch of tokens, so the decode is paid once per panel instead of once per token.
 *
 * The scale split (d/8 in float, 2l+1 in int) is what makes the accumulation exact: the entire 256-weight super-block
 * accumulates in int32 and float is touched once, which measured bit-exact against float64 where the shipped per-group form
 * carries ~8.7e-07.
 *
 * Inputs are plain int8 activations (the caller owns quantisation and its scale) so this file has no engine dependency.
 */
#ifndef WUBU_IQ2_PANEL_H
#define WUBU_IQ2_PANEL_H

#include <stddef.h>
#include <stdint.h>

#define IN2_PANEL_ROWS 8

/* Decode 8 consecutive weight rows of one 256-weight super-block into an integer panel. */
typedef struct {
    float   dfac[IN2_PANEL_ROWS];             /* d/8 per row */
    int32_t bias[IN2_PANEL_ROWS];             /* 128 * sum over sub-blocks of isc * sum(w) */
    int8_t  isc[IN2_PANEL_ROWS][8];           /* (2l+1) per row, per 32-weight sub-block */
    int8_t  q[IN2_PANEL_ROWS][256];           /* decoded int8 weights */
} in2_iq2_panel;

/* 8 rows x n_in (n_in a multiple of 256), activations act[nt][act_stride] int8.
 * Writes out[t][r] += sum_i W[r][i] * act[t][i] / 16 for r < 8, t < nt, with the caller's
 * activation scale applied by choosing act_stride units. Returns 0 on success. */
int in2_iq2_panel_gemm8(const uint8_t *w8, size_t row_stride, int n_in,
                        const int8_t *act, int act_stride, int nt,
                        float *out, int out_stride);

/* Build one panel from 8 rows at byte offset blk*66 into each row. Exposed for the probe. */
void in2_iq2_panel_build(const uint8_t *w8, size_t row_stride, int blk, in2_iq2_panel *p);

#endif
