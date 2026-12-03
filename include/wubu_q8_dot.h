/* wubu_q8_dot.h -- Q8_0 dot against f32 activations, register-blocked and K-tiled.
 *
 * WHY THIS EXISTS (2026-12-03). The exact lane for the 85 Q8_0 tensors in the Inkling-2 model is 29 % slower than the
 * int8-activation lane, and the ledger traced that to instruction density: ~0.75 ops/element against ~0.1 for the
 * maddubs kernels. The per-element arithmetic cannot be removed -- f32 is not dense the way int8 is -- but three things
 * around it can:
 *
 *   1. BLOCK SCALE HOISTED. The old kernel multiplied every 8-element group by the block scale d, i.e. 32 multiplies
 *      per 256-weight super-block for a value that is constant across the block. Summing q*x first and applying d once
 *      at the end is the same mathematics, one rounding instead of 32 (so it is MORE accurate against float64), and
 *      ~12 % fewer operations.
 *   2. REGISTER BLOCKING over output rows. Four weight rows are dotted against the SAME activation vector in one pass,
 *      so the four 8-wide activation loads are shared by all four rows instead of repeated per row.
 *   3. K-TILING. The accumulation stays in ymm registers across a whole block and the row block is walked K-major, so
 *      each weight block is touched exactly once, in address order.
 *
 * This is the "register + tiling" answer to the exact lane's cost; it changes no arithmetic policy -- activations are
 * still f32, weights are still read in their packed 34-byte blocks, and no f32 weight matrix is ever materialised.
 *
 * Every entry point is exact in the sense that matters here: it computes sum_b d_b * sum_i q_bi * x_i in floating
 * point with one rounding per (block, row), so a float64 reference is the only thing it can be compared against.
 */
#ifndef WUBU_Q8_DOT_H
#define WUBU_Q8_DOT_H

#include <stddef.h>
#include <stdint.h>

/* One output row: y = dot(row, x) for a Q8_0 row of n_in elements. n_in must be a multiple of 32 (every tensor this
 * serves is: d_model 2304 = 72 blocks). */
float wubu_q8_f32_dot(const uint8_t *row, const float *x, int n_in);

/* Four output rows at once -- the register-blocked form. W points at the first row, rows are `stride` bytes apart.
 * y[0..3] receive the four dots. Shares the activation loads across all four rows. */
void wubu_q8_f32_dot4(const uint8_t *W, size_t stride, const float *x, int n_in, float *y);

/* Rows remaining after the 4-row blocks: same contract as wubu_q8_f32_dot, kept so call sites never hand-roll a tail. */
float wubu_q8_f32_dot_tail(const uint8_t *row, const float *x, int n_in);

#endif /* WUBU_Q8_DOT_H */
