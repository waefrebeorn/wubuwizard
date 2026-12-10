/* tools/test_sd_ops_q40.c -- behaviour gate for the Q4_0 path in src/wubu_sd_ops.c.
 *
 * wubu_sd_linear_q() used to locate each column and each block through a literal `* 18` at twelve sites. It now asks
 * gguf_block_bytes(GGML_TYPE_Q4_0) through one const-marked helper. This gate exists so a wrong stride is a wrong
 * NUMBER in a test rather than a silently misread weight in a diffusion model.
 *
 * The reference here is written from the FORMAT, not from the implementation: a Q4_0 block is a 2-byte f16 scale
 * followed by 16 bytes carrying 32 values; the low nibble of byte i is element i (0..15) and the high nibble is element
 * i+16, each centred on 8. A scale of 0.5 is exactly representable (0x3800), so the reference is exact.
 */
#define _POSIX_C_SOURCE 200809L
#include "gguf_reader.h"
#include "wubu_sd_ops.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TOL 1e-4

static double ref_dot(const float *x, const unsigned char *w, int nblk)
{
    double acc = 0.0;
    for (int b = 0; b < nblk; ++b) {
        const unsigned char *blk = w + (size_t) b * 18;
        const uint16_t sh = (uint16_t) (blk[0] | (blk[1] << 8));
        /* fp16 0x3800 == 0.5; anything else here means the fixture is wrong, not the kernel */
        const double d = (sh == 0x3800u) ? 0.5 : (double) wubu_sd_f16_to_f32(sh);
        for (int i = 0; i < 16; ++i) {
            const int lo = (blk[2 + i] & 0x0F) - 8;
            const int hi = ((blk[2 + i] >> 4) & 0x0F) - 8;
            acc += d * (double) lo * (double) x[b * 32 + i];
            acc += d * (double) hi * (double) x[b * 32 + 16 + i];
        }
    }
    return acc;
}

int main(void)
{
    enum { M = 3, K = 128, N = 5 };
    const int nblk = K / 32;

    float *x = malloc(sizeof(float) * (size_t) M * K);
    float *y = malloc(sizeof(float) * (size_t) M * N);
    unsigned char *W = malloc((size_t) N * nblk * 18);
    if (!x || !y || !W) { printf("FAIL: allocation\n"); return 1; }

    /* deterministic, non-symmetric fixture */
    for (int m = 0; m < M; ++m)
        for (int k = 0; k < K; ++k)
            x[m * K + k] = (float) (((m * 31 + k * 17) % 41) - 20) / 20.0f;

    for (int n = 0; n < N; ++n) {
        for (int b = 0; b < nblk; ++b) {
            unsigned char *blk = W + ((size_t) n * nblk + b) * 18;
            blk[0] = 0x00; blk[1] = 0x38;                       /* f16 0.5 */
            for (int i = 0; i < 16; ++i) {
                const int lo = ((n * 13 + b * 7 + i * 5) % 16);
                const int hi = ((n * 11 + b * 3 + i * 9) % 16);
                blk[2 + i] = (unsigned char) ((hi << 4) | lo);
            }
        }
    }

    memset(y, 0, sizeof(float) * (size_t) M * N);
    wubu_sd_linear_q(x, W, GGML_TYPE_Q4_0, M, K, N, y);

    double worst = 0.0, scale = 0.0;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            const double ref = ref_dot(x + (size_t) m * K, W + (size_t) n * nblk * 18, nblk);
            const double got = (double) y[m * N + n];
            const double d = fabs(got - ref);
            if (fabs(ref) > scale) scale = fabs(ref);
            if (d > worst) worst = d;
        }
    }
    const double rel = worst / (scale > 0.0 ? scale : 1.0);
    free(x); free(y); free(W);

    if (rel > TOL) {
        printf("FAIL: wubu_sd_linear_q Q4_0 -- worst %.6f against |ref| %.6f (rel %.3e > %.0e)\n",
               worst, scale, rel, TOL);
        return 1;
    }
    printf("PASS: wubu_sd_linear_q Q4_0 (%dx%d x %d, worst %.3e rel)\n", M, K, N, rel);
    return 0;
}
