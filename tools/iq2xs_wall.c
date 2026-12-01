/* iq2xs_wall.c -- price two IQ2_XS kernels against each other, standalone.
 *
 * The engine A/B could not resolve these: IQ2_XS is ~17 % of a token, so even a 1.5x kernel moves the end-to-end
 * number by ~4 %, which is this box's run-to-run spread. The kernels themselves are public entry points, so the ratio
 * can be measured directly instead of inferred.
 *
 * Data is random rather than model weights on purpose: the instruction mix, the 512-entry grid lookup and the scale
 * arithmetic are all identical for random bytes, and bit-identity between the two kernels is checked on the same
 * buffer -- so this measures the code, not the data.
 *
 *   gcc -O3 -march=native -std=c11 -I include -o /tmp/iq2xs_wall tools/iq2xs_wall.c src/gguf_reader.c ... -lm
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "wubu_iq2q8.h"

#define QK_K 256
#define IQ2_XS_BLOCK_SIZE 74   /* d(2) + qs 32x u16 (64) + scales[8]; same value gguf_reader.c uses */
#define ROW_ELEMS 2304
#define ROW_BYTES ((ROW_ELEMS / QK_K) * IQ2_XS_BLOCK_SIZE)
#define GROUPS (ROW_ELEMS / 32)
#define REPS 20000

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

int main(void)
{
    unsigned char *row = malloc(ROW_BYTES);
    in2_act_q8 *act = malloc(sizeof(in2_act_q8) * GROUPS);
    if (!row || !act) { puts("alloc failed"); return 2; }

    srand(12345);
    for (long i = 0; i < ROW_BYTES; ++i) row[i] = (unsigned char)(rand() & 0xff);
    for (int g = 0; g < GROUPS; ++g) {
        for (int j = 0; j < 32; ++j) act[g].q[j] = (int8_t)((rand() % 255) - 127);
        act[g].scale = 0.001f * (float)(1 + rand() % 100);
    }

    /* correctness first: the two kernels must agree exactly, on every row of the buffer */
    double worst = 0.0;
    long differ = 0;
    for (int r = 0; r < 16; ++r) {
        const unsigned char *rp = row;   /* one row is the whole path: block loop, 8 groups, 4 words each */
        const float a = dot_row_iq2_xs_q8(rp, act, GROUPS);
        const float b = dot_row_iq2_xs_q8_fast(rp, act, GROUPS);
        const double d = fabs((double)a - (double)b);
        if (d != 0.0) ++differ;
        if (d > worst) worst = d;
    }
    printf("bit-identity over 16 runs : differing=%ld  worst|d|=%.3e\n", differ, worst);

    double t0 = now_s();
    double sink = 0.0;
    for (int i = 0; i < REPS; ++i) sink += dot_row_iq2_xs_q8(row, act, GROUPS);
    double t1 = now_s();
    for (int i = 0; i < REPS; ++i) sink += dot_row_iq2_xs_q8_fast(row, act, GROUPS);
    double t2 = now_s();

    const double n_scalar = (double)REPS * ROW_ELEMS;
    const double s_scalar = (t1 - t0), s_fast = (t2 - t1);
    printf("shipped (8-wide)  : %.3f ns/row  %.2f G weights/s  %.2f ns/elem\n",
           s_scalar / REPS * 1e9, n_scalar / s_scalar / 1e9, s_scalar / n_scalar * 1e9);
    printf("32-wide           : %.3f ns/row  %.2f G weights/s  %.2f ns/elem\n",
           s_fast / REPS * 1e9, n_scalar / s_fast / 1e9, s_fast / n_scalar * 1e9);
    printf("ratio             : %.3fx  (%s)\n", s_scalar / s_fast,
           s_scalar / s_fast > 1.0 ? "32-wide faster" : "32-wide NOT faster");
    printf("(sink %.6f -- keeps both loops from being optimised away)\n", sink);

    free(row); free(act);
    return differ ? 1 : 0;
}
