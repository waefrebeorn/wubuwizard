
/* Parity + speed: nvfp4_dot_q8 (int8 activation, integer madd) vs dot_row_nvfp4_fast (f32 products, fp64 accumulate).
 * Reports the error against the f32 kernel, because the int8 activation is an approximation and saying "parity" would lie. */
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

void dot_row_nvfp4_fast(const unsigned char *data, const float *x, long n_elems, float *out);
float nvfp4_dot_q8(const unsigned char *data, const signed char *xq, const float *xsc, long n_elems);
void nvfp4_quant_act16(const float *x, long n, signed char *q, float *sc);

static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+1e-9*t.tv_nsec; }

int main(int argc, char **argv)
{
    const long n = (argc > 1) ? atol(argv[1]) : 2304;
    const long rows = (argc > 2) ? atol(argv[2]) : 4096;
    const long nb = n / 64;
    unsigned char *w = malloc((size_t) rows * nb * 36);
    float *x = malloc(sizeof(float) * n);
    signed char *xq = malloc((size_t) n);
    float *xsc = malloc(sizeof(float) * (n / 16));
    float *yr = malloc(sizeof(float) * rows), *yq = malloc(sizeof(float) * rows);
    srand(12345);
    for (long i = 0; i < rows * nb * 36; ++i) w[i] = (unsigned char) (rand() & 0xFF);
    for (long i = 0; i < n; ++i) x[i] = ((float) rand() / RAND_MAX - 0.5f) * 4.0f;
    nvfp4_quant_act16(x, n, xq, xsc);

    for (long r = 0; r < rows; ++r) dot_row_nvfp4_fast(w + r * nb * 36, x, n, &yr[r]);
    for (long r = 0; r < rows; ++r) yq[r] = nvfp4_dot_q8(w + r * nb * 36, xq, xsc, n);

    double maxabs = 0, maxrel = 0; long worst = -1;
    for (long r = 0; r < rows; ++r) {
        const double d = fabs((double) yr[r] - (double) yq[r]);
        const double rel = fabs(yr[r]) > 1e-6 ? d / fabs((double) yr[r]) : 0.0;
        if (d > maxabs) maxabs = d;
        if (rel > maxrel) { maxrel = rel; worst = r; }
    }
    printf("PARITY n=%ld rows=%ld maxabs=%.3e maxrel=%.3e", n, rows, maxabs, maxrel);
    if (worst >= 0) printf(" (worst row %ld: f32=%.6g q8=%.6g)", worst, yr[worst], yq[worst]);
    printf("\n");

    const int rep = 3;
    double tr = 1e9, tq = 1e9;
    for (int i = 0; i < rep; ++i) {
        double t0 = now();
        for (long r = 0; r < rows; ++r) dot_row_nvfp4_fast(w + r * nb * 36, x, n, &yr[r]);
        double t1 = now();
        for (long r = 0; r < rows; ++r) yq[r] = nvfp4_dot_q8(w + r * nb * 36, xq, xsc, n);
        double t2 = now();
        if (t1 - t0 < tr) tr = t1 - t0;
        if (t2 - t1 < tq) tq = t2 - t1;
    }
    const double elems = (double) rows * n;
    printf("SPEED  f32=%.2f ms (%.2f G elem/s)   q8=%.2f ms (%.2f G elem/s)   ratio=%.2fx\n",
           tr * 1e3, elems / tr / 1e9, tq * 1e3, elems / tq / 1e9, tr / tq);
    return 0;
}
