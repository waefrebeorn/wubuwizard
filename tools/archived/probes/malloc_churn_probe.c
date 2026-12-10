/* Does the grouped fill's per-expert malloc/free churn explain the missing ~16 s?
 *
 * The fill allocated two multi-MB staging buffers inside its expert loop: 117 experts x 24 layers = 2,808 iterations,
 * each malloc'ing n*d floats + n*2*DFF floats (up to 1.76 MB + 1.76 MB at max_group=191) and touching every page of
 * them before freeing. glibc serves large allocations with mmap, so every one of those touches is a fresh page fault
 * and every free is a munmap: the petals of the cost never appear in a timer wrapped around the matvec call itself,
 * which is exactly what was measured (fill 0.257 s/layer against a phase that rose 16 s).
 *
 * Two variants, same work: (A) malloc/free per iteration, (B) buffers allocated once and reused.
 * Build: gcc -O2 -o mallocprobe mallocprobe.c
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + 1e-9 * (double) ts.tv_nsec;
}

/* Touch one byte per 4 KiB so every page is really faulted in, the way a gather/x.copy would. */
static void touch(void *p, size_t bytes)
{
    char *c = (char *) p;
    for (size_t i = 0; i < bytes; i += 4096) c[i] = (char) (i & 0x7f);
}

int main(int argc, char **argv)
{
    const int iters = argc > 1 ? atoi(argv[1]) : 2808;
    const size_t d = 2304, dff2 = 2304; /* n_in and 2*DFF at max_group scale below */
    /* Weight the sizes like the real groups: most groups are ~22 tokens, the largest 191. */
    size_t total = 0;

    double t0 = now();
    for (int i = 0; i < iters; ++i) {
        const size_t n = (i % 8 == 0) ? 191 : (size_t) (8 + (i % 23));
        const size_t xb = n * d * sizeof(float), yb = n * dff2 * sizeof(float);
        float *X = (float *) malloc(xb);
        float *Y = (float *) malloc(yb);
        if (!X || !Y) { free(X); free(Y); continue; }
        touch(X, xb);
        touch(Y, yb);
        total += xb + yb;
        free(X);
        free(Y);
    }
    double t1 = now();

    /* Variant B: one allocation each, reused. */
    float *X = (float *) malloc(191 * d * sizeof(float));
    float *Y = (float *) malloc(191 * dff2 * sizeof(float));
    double t2 = now();
    for (int i = 0; i < iters; ++i) {
        const size_t n = (i % 8 == 0) ? 191 : (size_t) (8 + (i % 23));
        const size_t xb = n * d * sizeof(float), yb = n * dff2 * sizeof(float);
        touch(X, xb);
        touch(Y, yb);
    }
    double t3 = now();

    printf("iters=%d touched=%.2f GB\n", iters, (double) total / 1e9);
    printf("A malloc/free per iter : %.3f s\n", t1 - t0);
    printf("B reused buffers      : %.3f s\n", t3 - t2);
    printf("difference            : %.3f s\n", (t1 - t0) - (t3 - t2));
    free(X);
    free(Y);
    return 0;
}
