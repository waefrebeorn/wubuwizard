/* wubu_vecdot_iq2xs.c -- fused IQ2_XS x Q8_K dot product. Strict C11.
 *
 * The 5 IQ2_XS tensors in the 12B Gemma-4 IQ2 GGUF cost 7.2 ms per 3840x3840
 * matvec (WUBU_GPU_STATS) because the type had no vec_dot at all: the engine
 * dequantised the whole tensor per call. This kernel reads the 2.3125 bpw blocks
 * directly against Q8_K activations.
 *
 * Layout: block_iq2_xs = fp16 d(2) + uint16 qs[32] + uint8 scales[8]
 *         = 74 bytes / 256 elements.
 *   qs[g] : low 9 bits = iq2xs_grid index, top 7 bits = sign pattern for the
 *           8 values of that 32-element group (expanded through ksigns_iq2xs)
 *   scales[g/4]: two 4-bit scales, low nibble for group g, high for g+1
 *
 * Reference: ggml_vec_dot_iq2_xs_q8_K(_generic).
 */

/* The dot-product kernels live in wubu_vecdot_iq2xs_kernels.c; this TU owns
 * the block layout definitions, the lookup tables, and the public entry points. */
#include "wubu_vecdot_iq2xs.h"
#include "wubu_vecdot_iq2xs_internal.h"
#include "wubu_quant_geom.h"   /* WUBU_QK_K: superblock elems, one owner */

#include <stdint.h>

const uint64_t iq2xs_grid[512] = {
#include "iq2xs_grid.inc"
};

const uint8_t wubu_ksigns_iq2xs[128] = {
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};

const void *wubu_vecdot_iq2_xs_grid(void) { return (const void *)iq2xs_grid; }
/* The 7-bit sign table lives here too; expose it rather than let the device side define a third copy. */
const void *wubu_vecdot_iq2_xs_signs(void) { return (const void *)wubu_ksigns_iq2xs; }

int wubu_vec_dot_iq2_xs_q8_k(int n, float *s, const void *w, const void *q8)
{
    if (!s || !w || !q8 || n <= 0 || (n % WUBU_QK_K) != 0) return -1;
#if defined(__AVX2__)
    return wubu_vec_dot_iq2_xs_q8_k_avx2(n, s, w, q8);
#else
    return wubu_vec_dot_iq2_xs_q8_k_scalar(n, s, w, q8);
#endif
}

void wubu_vec_dot_iq2_xs_q8_k_vd(int n, float *s, size_t bs, const void *vx,
                                 size_t bx, const void *vy, size_t by, int nrc)
{
    (void)bs; (void)bx; (void)by;
    if (nrc != 1) { if (s) *s = 0.0f; return; }
    if (wubu_vec_dot_iq2_xs_q8_k(n, s, vx, vy) != 0 && s) *s = 0.0f;
}
