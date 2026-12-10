/* f16 weight materialisation: the 16-bit cell for weights that were being staged as f32.
 *
 * WHY. The dequant cache in wubu_inkling2_fwd.c keeps quantised weights as f32 once they are touched, and the decode
 * path reads that working set (measured: ~558 MB of borrows per token) out of DRAM alongside the 8.49 GB of quantised
 * weights. On a box measuring 48-54 GB/s of an 83.2 GB/s DDR5 peak, bytes are the budget, so a weight staged as f16
 * instead of f32 halves what that path costs to read.
 *
 * The evidence that this is the right lever, and where it is not: wubu-f16-bits measured the CPU ladder at a 2304-wide
 * dot over 1024 rows -- f32 FFMA 1 instr / 8 values, f16 + vcvtph2ps 2 instr / 8 values -- and the f16 arm only wins
 * as the working set leaves cache: 1.01-1.28x in L3, 1.40x at 37.7 MB, 1.47x at 151 MB. vcvtph2ps divides BYTES, not
 * cycles, so this is a DRAM-streaming win and would be a loss for a hot in-cache matrix. Decode here streams, so the
 * conversion is paid once per row and the saving is on every read.
 *
 * The narrowing is inexact by definition (rounding belongs to the format) and the widening is exact, so a weight that
 * fits f16's 11-bit significand round-trips exactly; the ones that do not are the reason this is an opt-in arm with an
 * oracle gate rather than the default.
 */
#ifndef WUBU_INKLING2_W16_H
#define WUBU_INKLING2_W16_H

#include <stdint.h>
#include "wubu_inkling2.h"

/* y = W16 . x for one row-major f16 matrix, n_out rows of n_in. Uses F16C when the CPU has it, scalar exact widening
 * otherwise -- the two agree bit-for-bit because vcvtph2ps and the integer widening both decode the same IEEE value. */
void in2_matvec_w16(const unsigned short *W, const float *x, int n_in, int n_out, float *y);

/* Table-owned f16 view of a weight matrix, dequantised once and packed once, never freed by the caller.
 *
 * Returns NULL when the tensor cannot be materialised. Callers keep their f32 path as the fallback, so an entry that
 * does not fit the budget costs a dequantisation, not a wrong answer. */
const unsigned short *in2_tensor_w16(gguf_ctx *ctx, const wubu_in2_tensor_t *t);

/* Bookkeeping for the ledger and for IN2_W16 trace. */
void in2_w16_stats(unsigned long long *bytes, unsigned long long *entries);

#endif
