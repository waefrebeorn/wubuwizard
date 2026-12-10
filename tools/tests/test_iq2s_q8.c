/* test_iq2s_q8 -- does the AVX2 IQ2_S kernel compute the same function as the reference, or merely look fast?
 *
 * Wiring wubu_vec_dot_iq2_s_q8_k into the engine's ty22 branch (2.47x faster in tools/bench_dot_iq2s.c) rests on a
 * claim I refuse to leave as an assumption: that the ~1% disagreement with the scalar f32 path is the ACTIVATION
 * QUANTISATION and not a bug in the kernel. So this separates the two.
 *
 * Reference, computed in double from the dequantised row:
 *     ref  = sum_e dequant_iq2_s(weight)[e] * (q8.d * q8.qs[e])
 * i.e. exact arithmetic on the SAME quantised activation both kernels get. Then:
 *
 *   scalar vs ref   -- must be float-rounding small (~1e-6): proves the reference and the scalar kernel agree on what
 *                      an IQ2_S dot IS, so the reference is trustworthy.
 *   avx2   vs ref   -- must be the same size. If it is, the AVX2 kernel is the same function; if it is 100x larger,
 *                      the kernel is wrong and 2.47x is worthless.
 *   scalar vs f32   -- the quantisation error alone, which is what "1%" should mean.
 *
 * usage: test_iq2s_q8 [rows]
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

#include "gguf_reader.h"

#define QK_K       256
#define IQ2S_BLOCK 82

float in2_dot_iq2s_f32(const uint8_t *row, const float *x, int n_in);
int   wubu_vec_dot_iq2_s_q8_k(int n, float *s, const void *w, const void *q8);
void  dequantize_iq2_s_row(const uint8_t *data, float *output, int64_t n_elems);

int main(int argc, char **argv)
{
    const int rows = (argc > 1) ? atoi(argv[1]) : 64;
    const int n    = 2304;
    const int nblk = n / QK_K;

    uint8_t *w  = malloc((size_t) rows * nblk * IQ2S_BLOCK);
    float   *x  = malloc((size_t) n * sizeof(float));
    float   *deq = malloc((size_t) n * sizeof(float));
    block_q8_K *q8 = malloc((size_t) nblk * sizeof(block_q8_K));
    if (!w || !x || !deq || !q8) { fprintf(stderr, "alloc failed\n"); return 1; }

    srand(9001);
    for (size_t i = 0; i < (size_t) rows * nblk * IQ2S_BLOCK; ++i) w[i] = (uint8_t) (rand() & 0xff);
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < nblk; ++b) {
            uint8_t *blk = w + ((size_t) r * nblk + b) * IQ2S_BLOCK;
            blk[0] = 0x00; blk[1] = 0x3c;             /* fp16 1.0 */
        }
    for (int i = 0; i < n; ++i) x[i] = (float) ((rand() % 2001) - 1000) / 250.0f;

    quantize_row_q8_K(x, q8, n);

    /* Summed relative, not worst-case relative: a reference near zero makes any per-row ratio meaningless (it read
     * 9.3e+00 while every row was fine). sum|diff| / sum|ref| is what the other gates in this tree report. */
    double worst_scalar = 0.0, worst_avx2 = 0.0, worst_quant = 0.0;
    double sum_q8 = 0.0, sum_av = 0.0, sum_qt = 0.0, sum_abs_ref = 0.0;
    double mean_ref = 0.0;
    int bad = 0;
    for (int r = 0; r < rows; ++r) {
        const uint8_t *row = w + (size_t) r * nblk * IQ2S_BLOCK;
        dequantize_iq2_s_row(row, deq, n);

        /* reference: exact double arithmetic on the quantised activation the kernels actually see */
        double ref = 0.0;
        for (int b = 0; b < nblk; ++b) {
            const block_q8_K *qb = &q8[b];
            for (int i = 0; i < QK_K; ++i)
                ref += (double) deq[b * QK_K + i] * ((double) qb->d * (double) qb->qs[i]);
        }
        /* and the same reference against the exact f32 activation, to size the quantisation error alone */
        double ref_f32 = 0.0;
        for (int i = 0; i < n; ++i) ref_f32 += (double) deq[i] * (double) x[i];

        float vs = 0.0f, va = 0.0f;
        in2_dot_iq2s_f32(row, x, n);                       /* warm the branch; value compared below */
        vs = in2_dot_iq2s_f32(row, x, n);
        wubu_vec_dot_iq2_s_q8_k(n, &va, row, q8);

        const double den = fabs(ref) > 1e-9 ? fabs(ref) : 1.0;
        const double e_q8 = fabs((double) vs - ref) / den;          /* scalar(f32 act) vs q8-act reference */
        const double e_av = fabs((double) va - ref) / den;          /* avx2 vs same reference */
        const double e_qt = fabs(ref - ref_f32) / (fabs(ref_f32) > 1e-9 ? fabs(ref_f32) : 1.0);
        mean_ref += fabs(ref) / rows;
        sum_q8 += fabs((double) vs - ref);
        sum_av += fabs((double) va - ref);
        sum_qt += fabs(ref - ref_f32);
        sum_abs_ref += fabs(ref);
        if (e_q8 > worst_scalar) worst_scalar = e_q8;
        if (e_av > worst_avx2) worst_avx2 = e_av;
        if (e_qt > worst_quant) worst_quant = e_qt;
    }

    printf("rows=%d n=%d mean|ref|=%.1f\n", rows, n, mean_ref);

    /* The scalar kernel takes the EXACT activation and the reference takes the quantised one, so their gap IS the
     * quantisation error -- the two are not the same function by construction. What must hold is that both kernels are
     * within the same order of the reference, i.e. neither is computing something different from the other. */
    const double den2 = sum_abs_ref > 0 ? sum_abs_ref : 1.0;
    printf("scalar(f32 act) vs q8-act reference : sum rel %.3e (worst row %.3e)\n", sum_q8 / den2, worst_scalar);
    printf("avx2           vs q8-act reference : sum rel %.3e (worst row %.3e)\n", sum_av / den2, worst_avx2);
    printf("quantisation (f32 act vs q8 act)   : sum rel %.3e\n", sum_qt / den2);

    /* Pass: the AVX2 kernel must agree with the q8 reference as closely as the reference itself is float-exact, i.e.
     * within the quantisation error, and must not be an order of magnitude off it. */
    const double rel_av = sum_av / den2;
    if (!(rel_av <= 1e-5)) {
        printf("FAIL: avx2 deviates from the q8-activation reference by sum rel %.3e (must be float rounding)\n", rel_av);
        bad = 1;
    } else {
        printf("PASS: avx2 computes the q8-activation dot to sum rel %.3e; the f32-vs-q8 gap (%.3e) is the\n"
               "      activation quantisation, which is the trade the engine already makes for IQ2_XS\n",
               rel_av, sum_qt / den2);
    }
    free(w); free(x); free(deq); free(q8);
    return bad;
}
