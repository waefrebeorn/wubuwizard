/* bench_dot_iq2s -- is the AVX2 IQ2_S kernel actually faster than the scalar one the engine uses?
 *
 * The Inkling engine's IQ2_S branch (type 22 -- the fused gate_up experts, 69.6% of expert work) calls
 * in2_dot_iq2s_f32, a scalar fused dequant-and-dot. The tree already contains wubu_vec_dot_iq2_s_q8_k_avx2, which the
 * quantized_matmul dispatch uses but the Inkling path never reaches. Before wiring it in, measure the ceiling and check
 * the two agree -- a faster kernel that returns different numbers is not a candidate.
 *
 * Both kernels take the SAME weight bytes (block_iq2_s, 82 per 256 elements). The AVX2 one consumes an activation
 * quantised once to Q8_K (256-element blocks), which is the point: amortise the activation over every row.
 *
 * usage: bench_dot_iq2s [rows] [reps]
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>

#include "gguf_reader.h"

#define QK_K          256
#define IQ2S_BLOCK    82

float in2_dot_iq2s_f32(const uint8_t *row, const float *x, int n_in);
int   wubu_vec_dot_iq2_s_q8_k_avx2(int n, float *s, const void *w, const void *q8v);

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv)
{
    const int rows = (argc > 1) ? atoi(argv[1]) : 2048;
    const int reps = (argc > 2) ? atoi(argv[2]) : 10;
    const int n    = 2304;                       /* the engine's IQ2_S n_in */
    const int nblk = n / QK_K;

    uint8_t *w = malloc((size_t) rows * nblk * IQ2S_BLOCK);
    float   *x = malloc((size_t) n * sizeof(float));
    float   *ya = malloc((size_t) rows * sizeof(float));
    float   *yb = malloc((size_t) rows * sizeof(float));
    block_q8_K *q8 = malloc((size_t) nblk * sizeof(block_q8_K));
    if (!w || !x || !ya || !yb || !q8) { fprintf(stderr, "alloc failed\n"); return 1; }

    /* Deterministic pseudo-random bytes: the kernels must agree on ANY bytes, not on a nice distribution. Scales get
     * plausible fp16 values so neither path sees inf/nan and the comparison is about arithmetic, not sanitising. */
    srand(12345);
    for (size_t i = 0; i < (size_t) rows * nblk * IQ2S_BLOCK; ++i) w[i] = (uint8_t) (rand() & 0xff);
    for (int r = 0; r < rows; ++r)
        for (int b = 0; b < nblk; ++b) {
            uint8_t *blk = w + ((size_t) r * nblk + b) * IQ2S_BLOCK;
            blk[0] = 0x00; blk[1] = 0x3c;        /* fp16 1.0 */
        }
    for (int i = 0; i < n; ++i) x[i] = (float) ((rand() % 2001) - 1000) / 250.0f;

    quantize_row_q8_K(x, q8, n);

    for (int r = 0; r < rows; ++r) ya[r] = in2_dot_iq2s_f32(w + (size_t) r * nblk * IQ2S_BLOCK, x, n);
    int rc_ok = 1;
    for (int r = 0; r < rows; ++r) {
        float v = 0.0f;
        wubu_vec_dot_iq2_s_q8_k_avx2(n, &v, w + (size_t) r * nblk * IQ2S_BLOCK, q8);
        yb[r] = v;
    }
    double sref = 0.0, sdiff = 0.0, maxd = 0.0;
    for (int r = 0; r < rows; ++r) {
        const double d = fabs((double) ya[r] - (double) yb[r]);
        sref += fabs((double) ya[r]); sdiff += d;
        if (d > maxd) maxd = d;
    }

    const double macs = (double) rows * (double) n * (double) reps;
    double t0 = now_s();
    volatile float sink = 0.0f;
    for (int k = 0; k < reps; ++k)
        for (int r = 0; r < rows; ++r) sink += in2_dot_iq2s_f32(w + (size_t) r * nblk * IQ2S_BLOCK, x, n);
    double t1 = now_s();
    double t2 = now_s();
    for (int k = 0; k < reps; ++k)
        for (int r = 0; r < rows; ++r) {
            float v = 0.0f;
            wubu_vec_dot_iq2_s_q8_k_avx2(n, &v, w + (size_t) r * nblk * IQ2S_BLOCK, q8);
            sink += v;
        }
    double t3 = now_s();

    printf("rows=%d reps=%d n=%d macs=%.0f\n", rows, reps, n, macs);
    printf("scalar in2_dot_iq2s_f32       : %.3f s  %.2f GMAC/s  %.0f MB/s weights\n",
           t1 - t0, macs / (t1 - t0) / 1e9, (double) rows * nblk * IQ2S_BLOCK * reps / (t1 - t0) / 1e6);
    printf("avx2   vec_dot_iq2_s_q8_k     : %.3f s  %.2f GMAC/s  %.0f MB/s weights\n",
           t3 - t2, macs / (t3 - t2) / 1e9, (double) rows * nblk * IQ2S_BLOCK * reps / (t3 - t2) / 1e6);
    printf("speedup avx2/scalar = %.2fx   agreement: mean|diff|/mean|ref| = %.3e   max|diff| = %.3e\n",
           (t1 - t0) / (t3 - t2), sdiff / (sref > 0 ? sref : 1.0), maxd);
    (void) sink; (void) rc_ok;
    free(w); free(x); free(ya); free(yb); free(q8);
    return 0;
}
