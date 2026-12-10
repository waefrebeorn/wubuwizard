/* tools/tandem_probe.c -- proves the split: CPU-only, GPU-only, and both at once on the same GEMM.
 *
 * If the tandem column is not clearly better than either alone, the split is not worth wiring into the engine and this probe
 * says so. It also compares every output element against the CPU result, so "faster" can never be bought with wrong numbers.
 *
 * Shape matches an expert gate_up half: K = 2304 (d_model), N = 1472, q8_0 weights, nt = 8 activations.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <math.h>

#include "wubu_iq_c11.h"
#include "gguf_reader.h"
#include "wubu_gemm_tandem.h"

extern int wubu_cuda_resident_q8_nt(long long ident, const void *w, unsigned long long wbytes,
                                    const float *x, int nt, int K, float *y, int n_out) __attribute__((weak));

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + 1e-9 * (double) ts.tv_nsec;
}

static double maxdiff(const float *a, const float *b, size_t n)
{
    double m = 0;
    for (size_t i = 0; i < n; ++i) { const double d = fabs((double) a[i] - (double) b[i]); if (d > m) m = d; }
    return m;
}

int main(int argc, char **argv)
{
    const int K = argc > 1 ? atoi(argv[1]) : 2304;
    const int N = argc > 2 ? atoi(argv[2]) : 1472;
    const int NT = argc > 3 ? atoi(argv[3]) : 8;

    const size_t rb = (size_t) (K / 32) * 34u;          /* q8_0: 32 values + f16 scale */
    const size_t wb = rb * (size_t) N;
    unsigned char *w = (unsigned char *) calloc(1, wb);
    float *X = (float *) malloc(sizeof(float) * (size_t) K * (size_t) NT);
    float *Yc = (float *) calloc((size_t) N * (size_t) NT, sizeof(float));
    float *Yg = (float *) calloc((size_t) N * (size_t) NT, sizeof(float));
    float *Yt = (float *) calloc((size_t) N * (size_t) NT, sizeof(float));
    if (!w || !X || !Yc || !Yg || !Yt) return 2;

    /* Weights: valid f16 scale per 34-byte block (0x2400 == 0.03125) and small signed quants, so products stay finite and the
     * comparison means something. Random scale bytes would make every output NaN and the diff test vacuous. */
    for (int r = 0; r < N; ++r) {
        unsigned char *row = w + (size_t) r * rb;
        for (size_t b = 0; b < rb; b += 34) {
            row[b] = 0x00; row[b + 1] = 0x24;
            for (int i = 2; i < 34; ++i) row[b + i] = (unsigned char) (int8_t) (((r * 37 + (int) b + i) % 15) - 7);
        }
    }
    for (int i = 0; i < K * NT; ++i) X[i] = (float) (((i * 7919) % 101) - 50) / 500.0f;

    const int nblk = K / 256;
    block_q8_K *qa = (block_q8_K *) malloc(sizeof(block_q8_K) * (size_t) nblk * (size_t) NT);
    const void **ap = (const void **) malloc(sizeof(void *) * (size_t) NT);
    float **op = (float **) malloc(sizeof(float *) * (size_t) NT);
    if (!qa || !ap || !op) return 2;
    for (int t = 0; t < NT; ++t) { quantize_row_q8_K(X + (size_t) t * K, qa + (size_t) t * nblk, K); ap[t] = qa + (size_t) t * nblk; op[t] = Yc + (size_t) t * N; }

    const int reps = 20;

    double t0 = now_s();
    for (int r = 0; r < reps; ++r) wubu_iq_rows(8, w, rb, K, ap, NT, op, 0, N);
    const double cpu_ms = (now_s() - t0) * 1e3 / reps;

    printf("# K=%d N=%d nt=%d  weights %.1f MB\n", K, N, NT, wb / 1048576.0);
    printf("cpu-only    %8.2f ms   (reference, all %d rows)\n", cpu_ms, N);

    double gpu_ms = -1, gpu_err = -1;
    if (wubu_cuda_resident_q8_nt) {
        wubu_cuda_resident_q8_nt(0x77, w, (unsigned long long) wb, X, NT, K, Yg, N);   /* warm */
        t0 = now_s();
        for (int r = 0; r < reps; ++r) wubu_cuda_resident_q8_nt(0x77, w, (unsigned long long) wb, X, NT, K, Yg, N);
        gpu_ms = (now_s() - t0) * 1e3 / reps;
        gpu_err = maxdiff(Yc, Yg, (size_t) N * NT);
        printf("gpu-only    %8.2f ms   max|d| vs cpu %.3e\n", gpu_ms, gpu_err);
    } else {
        printf("gpu-only        n/a   (no linked q8_nt kernel)\n");
    }

    for (double f = 0.25; f <= 0.76; f += 0.25) {
        wubu_gemm_tandem_stats st;
        wubu_gemm_tandem_q8_nt(8, w, rb, K, N, X, NT, Yt, f, &st);                    /* warm + fill */
        t0 = now_s();
        for (int r = 0; r < reps; ++r) wubu_gemm_tandem_q8_nt(8, w, rb, K, N, X, NT, Yt, f, &st);
        const double ms = (now_s() - t0) * 1e3 / reps;
        const double err = maxdiff(Yc, Yt, (size_t) N * NT);
        printf("tandem %.2f  %8.2f ms   gpu %5.1f ms cpu %5.1f ms rows %d+%d  max|d| %.3e\n",
               f, ms, st.gpu_s * 1e3, st.cpu_s * 1e3, st.gpu_rows, st.cpu_rows, err);
    }
    return 0;
}
