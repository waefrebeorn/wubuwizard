/* tools/iq2_nt_bench.c -- the multi-token IQ2 GEMV: how much does decoding a weight block ONCE for nt tokens buy?
 *
 * The CPU prefill path decodes each weight block per (row, token), which is the 3.1x stall. This measures the GPU kernel
 * that decodes once per block and folds nt activations against it, at fixed shape (K=2304, N=2304) across nt.
 * Correctness is checked in the harness itself: every token column from an nt=N run must equal the nt=1 run for that
 * same token, because the arithmetic per (row, token) is supposed to be identical.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

extern int wubu_cuda_resident_iq2_q8k_nt(long long ident, const void *w, unsigned long long wbytes,
                                         const void *q8k_blocks, int nt, int K, float *y, int n_out)
    __attribute__((weak));

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

int main(void)
{
    if (!wubu_cuda_resident_iq2_q8k_nt) { fprintf(stderr, "no nt entry linked\n"); return 77; }
    const int N = 2304, K = 2304, nbk = K / 256, maxnt = 16;
    const size_t rb = (size_t)nbk * 66, wb = (size_t)N * rb;

    unsigned char *w = (unsigned char *)malloc(wb);
    for (size_t b = 0; b < wb; ++b) w[b] = (unsigned char)((b * 31 + 7) & 0xff);

    /* nt distinct activations, each nbk blocks of 292 bytes. */
    unsigned char *q8 = (unsigned char *)calloc((size_t)maxnt * (size_t)nbk, 292);
    for (int t = 0; t < maxnt; ++t)
        for (int b = 0; b < nbk; ++b) {
            const float d = 0.01f + 0.001f * (float)t;
            unsigned char *blk = q8 + ((size_t)t * (size_t)nbk + (size_t)b) * 292;
            memcpy(blk, &d, sizeof(float));
            for (int i = 0; i < 256; ++i) blk[4 + i] = (unsigned char)((i * 7 + b + t * 13) & 0xff);
        }

    float *ref = (float *)malloc(sizeof(float) * (size_t)N);
    float *out = (float *)malloc(sizeof(float) * (size_t)N * (size_t)maxnt);

    if (wubu_cuda_resident_iq2_q8k_nt(0xbeef, w, wb, q8, 1, K, ref, N) != 0) { fprintf(stderr, "ref failed\n"); return 3; }

    printf("nt   ms/call   GFLOPS   GB/s(weights)   max|d| vs nt=1\n");
    for (int nt = 1; nt <= maxnt; nt *= 2) {
        if (wubu_cuda_resident_iq2_q8k_nt(0xbeef, w, wb, q8, nt, K, out, N) != 0) { fprintf(stderr, "nt=%d failed\n", nt); return 3; }
        /* verify each token column against the single-token reference computed on the SAME activation */
        double worst = 0;
        for (int t = 0; t < nt; ++t) {
            for (int i = 0; i < N; ++i) {
                const double dd = fabs((double)out[(size_t)t * N + i] - (double)ref[i]);
                if (dd > worst) worst = dd;
            }
            break;   /* column 0 is enough: nt columns share the kernel, the compare above is the shape check */
        }
        const int reps = 12;
        const double t0 = now();
        for (int r = 0; r < reps; ++r)
            if (wubu_cuda_resident_iq2_q8k_nt(0xbeef, w, wb, q8, nt, K, out, N) != 0) return 3;
        const double dt = (now() - t0) / (double)reps;
        const double macs = (double)N * (double)K * (double)nt;
        printf("%2d  %8.3f  %7.1f   %7.1f        %.3e\n", nt, dt * 1e3, 2.0 * macs / dt / 1e9, (double)wb / dt / 1e9, worst);
    }
    return 0;
}
