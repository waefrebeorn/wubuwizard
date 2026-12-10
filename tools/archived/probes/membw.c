/* membw -- raw read bandwidth on this box, 1/2/4/6/8 threads, from a buffer too big for LLC.
 *
 * WHY: the engine moves 1240 MB of weights per token at 10.5 GB/s aggregate. That number means nothing until
 * it is compared with what the same cores can read at all: if raw reads are 10 GB/s the engine is at the memory
 * wall and no kernel change will help; if they are 40 GB/s the kernels are leaving 4x on the table and the
 * target is unpack cost, not memory.
 *
 *   membw [MB] [ITERS]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdint.h>
#include <omp.h>

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv)
{
    const int mb    = (argc > 1) ? atoi(argv[1]) : 1024;
    const int iters = (argc > 2) ? atoi(argv[2]) : 10;
    const size_t n = (size_t)mb << 20;
    const size_t nq = n / sizeof(uint64_t);
    uint64_t *buf = aligned_alloc(64, n);
    if (!buf) { fprintf(stderr, "oom\n"); return 1; }
    for (size_t i = 0; i < nq; ++i) buf[i] = i * 2654435761u;

    printf("buffer %d MB\n", mb);
    for (int T = 1; T <= 8; T *= 2) {
        double best = 1e30;
        for (int it = 0; it < iters; ++it) {
            uint64_t acc = 0;
            const double t0 = now();
            #pragma omp parallel for num_threads(T) reduction(+:acc) schedule(static)
            for (size_t i = 0; i < nq; ++i) acc += buf[i];
            const double dt = now() - t0;
            if (dt < best) best = dt;
            if (acc == 42) buf[0] += 1;
        }
        printf("  thr=%d  best %7.2f ms  %6.2f GB/s  (%.2f GB/s per thread)\n",
               T, best * 1e3, (double)n / best * 1e-9, (double)n / best * 1e-9 / T);
    }
    return 0;
}
