/* tools/gemm_gpu_probe.c -- does the card's batched (nt) GEMM actually amortise a launch?
 *
 * The engine's dense path calls a GEMV per token (nt=1) and pays one launch + one sync per call. The CUDA object already
 * ships batched entries (wubu_cuda_resident_q8_nt / q6k_nt) whose shape is "one launch, nt activations, one weight read".
 * This probe measures whether that shape is worth wiring into the engine, and by how much, at the real shapes:
 * n_in = 2304 (d_model), n_out = 1472 (an expert's gate_up half), q8_0 weights.
 *
 * It measures GPU nt=1,2,4,8,16,32,64 and reports ms per launch and ms per token, so the crossover is a number rather
 * than an opinion. No CPU comparison here: the CPU side is already measured at 9.47 tok/s end-to-end, and a synthetic
 * CPU compare would only compare synthetic work.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>

extern int wubu_cuda_resident_q8_nt(long long ident, const void *w, unsigned long long wbytes,
                                    const float *x, int nt, int K, float *y, int n_out) __attribute__((weak));

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + 1e-9 * (double) ts.tv_nsec;
}

int main(int argc, char **argv)
{
    const int K = argc > 1 ? atoi(argv[1]) : 2304;
    const int N = argc > 2 ? atoi(argv[2]) : 1472;
    if (!wubu_cuda_resident_q8_nt) { fprintf(stderr, "no linked q8_nt kernel\n"); return 77; }

    const size_t rb = (size_t) (K / 32) * 34u;          /* q8_0 block: 32 values + f16 scale */
    const size_t wb = rb * (size_t) N;
    unsigned char *w = (unsigned char *) malloc(wb);
    float *x = (float *) malloc(sizeof(float) * (size_t) K * 64u);
    float *y = (float *) malloc(sizeof(float) * (size_t) N * 64u);
    if (!w || !x || !y) return 2;
    srand(12345);
    for (size_t i = 0; i < wb; ++i) w[i] = (unsigned char) (rand() & 0xff);
    for (int i = 0; i < K * 64; ++i) x[i] = (float) ((rand() % 2001) - 1000) / 1000.0f;
    /* dump the weights' scales are garbage f16, so normalise the activations to keep products finite */
    for (int i = 0; i < K * 64; ++i) x[i] *= 1e-3f;

    printf("# q8_0 nt-GEMM on the card: K=%d N=%d  weights %.1f MB  (one launch per row-block)\n", K, N, wb / 1048576.0);
    printf("# nt   ms/launch   ms/token   GFLOPS\n");
    for (int nt = 1; nt <= 64; nt *= 2) {
        const int reps = nt <= 4 ? 200 : (nt <= 16 ? 100 : 40);
        /* warm */
        wubu_cuda_resident_q8_nt(0x51, w, (unsigned long long) wb, x, nt, K, y, N);
        const int rc = wubu_cuda_resident_q8_nt(0x51, w, (unsigned long long) wb, x, nt, K, y, N);
        const double t0 = now_s();
        for (int r = 0; r < reps; ++r)
            wubu_cuda_resident_q8_nt(0x51, w, (unsigned long long) wb, x, nt, K, y, N);
        const double dt = now_s() - t0;
        const double ms = dt * 1e3 / reps;
        const double macs = (double) nt * K * N;
        printf("%3d  %10.3f  %9.3f  %7.2f   rc=%d\n", nt, ms, ms / nt, macs / (ms * 1e-3) / 1e9, rc);
    }
    free(w); free(x); free(y);
    return 0;
}
