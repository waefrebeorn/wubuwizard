/* block_iso.c -- one row, eight blocks, per-block comparison. Where does the card's 1.2e-7 come from?
 *
 * The 12,288-row projection averaged the answer away. This asks at the smallest honest scale that still uses the lane's
 * proven geometry (n_in must be a multiple of 256 for Q6_K, and 2048 = eight 256-weight super-blocks):
 *
 *   per block: the ORACLE's own block dot, and the PANEL's affine form evaluated in long double on the CPU;
 *   whole row: the CARD's value and the oracle's double sum of the block dots.
 *
 * Reading it:
 *   - block dots differ        -> the loss is systematic, in wubu_k_repack or its scale handling.
 *   - block dots match, total  -> the loss is the accumulation only.
 *   - panel matches, card not  -> the loss is in the kernel/dispatch.
 *   - q bytes differ           -> the repack's byte order is wrong and nothing else means anything.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "wubu_k_repack.h"

extern float in2_dot_q6k_f32(const unsigned char *row, const float *x, int n_in);
/* SEVEN arguments, no nn: include/wubu_vk_lane.h:38. An eight-argument declaration here (with nn before y) silently
 * passed 1 as the output pointer and the lane memcpy'd to address 0x1 -- the "lane segfaults at n_rows=1" report was this
 * probe's bug, not the lane's. */
extern int wubu_vk_matvec(int64_t tensor_id, const void *rows, int ty, int n_rows, int n_in,
                          const float *x, float *y);

#define NB  8
#define NIN (NB * 256)

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    unsigned char blk[NB * 210];
    srand(4242);
    for (int b = 0; b < NB; ++b) {
        unsigned char *p = blk + b * 210;
        for (int i = 0; i < 208; ++i) p[i] = (unsigned char) (rand() & 0xff);
        for (int s = 0; s < 16; ++s) {                 /* non-zero 6-bit scales, or every weight is zero */
            int sc = (rand() % 63) - 31;
            p[192 + s] = (unsigned char) (signed char) (sc ? sc : 17);
        }
        const unsigned short d16 = 0x2400;             /* ~0.0313, same for every block */
        memcpy(p + 208, &d16, 2);
    }

    float x[NIN];
    for (int i = 0; i < NIN; ++i) x[i] = (float) ((rand() % 2001) - 1000) / 500.0f;

    int8_t qrow[NIN];
    float abrow[NB * 8 * 4];
    if (!wubu_k_repack(blk, 14, NIN, qrow, abrow)) { printf("repack FAILED\n"); return 1; }

    double oracle_sum = 0.0;
    long double panel_sum = 0.0L;
    double worst_block = 0.0;
    for (int b = 0; b < NB; ++b) {
        const float ob = in2_dot_q6k_f32(blk + b * 210, x + b * 256, 256);
        oracle_sum += (double) ob;

        long double aff = 0.0L;
        for (int p = 0; p < 8; ++p) {
            const int pi = b * 8 + p;                  /* panel block index over the whole row */
            for (int hlf = 0; hlf < 2; ++hlf) {
                const double a = abrow[pi * 4 + hlf * 2], bb = abrow[pi * 4 + hlf * 2 + 1];
                const int base = pi * 32 + hlf * 16;
                double s = 0.0, sx = 0.0;
                for (int i = 0; i < 16; ++i) {
                    s += (double) qrow[base + i] * (double) x[base + i];
                    sx += (double) x[base + i];
                }
                aff += (long double) a * s + (long double) bb * sx;
            }
        }
        panel_sum += aff;
        const double dd = fabs((double) aff - (double) ob);
        if (dd > worst_block) worst_block = dd;
        printf("block %d: oracle %.9g  panel %.9g  delta %.3e  (%s)\n", b, (double) ob, (double) aff, dd,
               dd == 0.0 ? "exact" : "differs");
    }

    int q_mismatch = 0, first_bad = -1;
    for (int b = 0; b < NB; ++b) {
        const unsigned char *p = blk + b * 210;
        for (int n = 0; n < 2; ++n) {
            const unsigned char *ql = p + n * 64;
            const unsigned char *qh = p + 128 + n * 32;
            for (int l = 0; l < 32; ++l) {
                const int q1 = ((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                const int idx[4] = { b * 256 + n * 128 + l + 0, b * 256 + n * 128 + l + 32,
                                     b * 256 + n * 128 + l + 64, b * 256 + n * 128 + l + 96 };
                const int val[4] = { q1, q2, q3, q4 };
                for (int k = 0; k < 4; ++k)
                    if ((int) qrow[idx[k]] != val[k]) { ++q_mismatch; if (first_bad < 0) first_bad = idx[k]; }
            }
        }
    }

    float y = 0.0f;
    const int ok = wubu_vk_matvec(0x6002, blk, 14, 1, NIN, x, &y);

    printf("\nrow totals\n");
    printf("  oracle (double sum of block dots) : %.9g\n", oracle_sum);
    printf("  panel  (long double)              : %.9g\n", (double) panel_sum);
    if (ok) printf("  card                              : %.9g   vs oracle %.3e   vs panel %.3e\n",
                   (double) y, fabs((double) y - oracle_sum), fabs((double) y - (double) panel_sum));
    else    printf("  card                              : declined\n");
    printf("  worst per-block |panel-oracle|    : %.3e\n", worst_block);
    printf("  panel q vs oracle q6-32           : %d/%d mismatches%s\n", q_mismatch, NIN,
           q_mismatch ? "  <-- BYTE ORDER WRONG" : "  (panel is faithful)");
    if (first_bad >= 0) printf("  first mismatch at weight index %d\n", first_bad);
    return 0;
}
