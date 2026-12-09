/* wubu_vecdot_iq2xs_internal.h -- shared block layout + kernel decls for the
 * IQ2_XS x Q8_K dot product. Split out of wubu_vecdot_iq2xs.c so the portable
 * and AVX2 kernel implementations and the public entry/dispatch TU all see the
 * same wubu_block_iq2_xs layout and the single pair of lookup tables. */
#ifndef WUBU_VECDOT_IQ2XS_INTERNAL_H
#define WUBU_VECDOT_IQ2XS_INTERNAL_H

#include <stdint.h>
#include "wubu_quant_geom.h"   /* WUBU_QK_K: superblock elems, one owner */

typedef struct {
    uint16_t d;
    uint16_t qs[WUBU_QK_K / 8];      /* 32 */
    uint8_t  scales[WUBU_QK_K / 32]; /* 8  */
} wubu_block_iq2_xs;

/* The two lookup tables are defined once, in wubu_vecdot_iq2xs.c, and shared
 * (via extern) by every translation unit that dereferences them. */
extern const uint64_t iq2xs_grid[512];
extern const uint8_t wubu_ksigns_iq2xs[128];

int wubu_vec_dot_iq2_xs_q8_k_scalar(int n, float *s, const void *w, const void *q8v);
#if defined(__AVX2__)
int wubu_vec_dot_iq2_xs_q8_k_avx2(int n, float *s, const void *w, const void *q8v);
#endif

#endif /* WUBU_VECDOT_IQ2XS_INTERNAL_H */
