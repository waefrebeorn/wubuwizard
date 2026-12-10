/* bw_probe -- what this box can actually stream, so "we are memory-bound" is a measurement and not a mood.
 *
 * Single-threaded and OpenMP read (sum), read+write (copy) over a buffer far larger than LLC, reported in GB/s.
 * A decode step at batch 1 cannot go faster than (bytes of weights it must read) / (bandwidth measured here), so this
 * number is the denominator of every optimisation claim about the engine's tok/s.
 *
 * usage: bw_probe [GiB] [threads]
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <omp.h>

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv)
{
    const double gib = (argc > 1) ? atof(argv[1]) : 1.5;
    const int threads = (argc > 2) ? atoi(argv[2]) : omp_get_max_threads();
    const size_t n = (size_t) (gib * 1024.0 * 1024.0 * 1024.0 / 4.0);   /* floats */

    float *a = (float *) malloc(n * sizeof(float));
    float *b = (float *) malloc(n * sizeof(float));
    if (!a || !b) { fprintf(stderr, "bw_probe: alloc failed (%.2f GiB x2)\n", gib); return 1; }
    for (size_t i = 0; i < n; i += 4096) a[i] = 1.0f;     /* touch one float per page */

    const double gb = (double) n * sizeof(float) / 1e9;

    /* read: sum (compiler must not elide it) */
    omp_set_num_threads(threads);
    double t0 = now_s();
    double s = 0.0;
    #pragma omp parallel for reduction(+:s) schedule(static)
    for (long long i = 0; i < (long long) n; ++i) s += (double) a[i];
    double t1 = now_s();
    const double read_gbs = gb / (t1 - t0);

    /* copy: read + write */
    double t2 = now_s();
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long) n; ++i) b[i] = a[i];
    double t3 = now_s();
    const double copy_gbs = (2.0 * gb) / (t3 - t2);

    fprintf(stderr, "bw_probe: %zu MiB buffer, %d threads, checksum %.1f\n",
            n * sizeof(float) / (1024u * 1024u), threads, s);
    printf("BANDWIDTH read=%.1f GB/s  copy=%.1f GB/s (read+write)  threads=%d  bytes=%.1f GB\n",
           read_gbs, copy_gbs, threads, gb);
    free(a); free(b);
    return 0;
}
