/* mmapbw -- is the engine's 10.5 GB/s the kernels, or the fact that it reads a 7.9 GB file through mmap?
 *
 * WHY: membw measures 64.5 GB/s from an anon buffer at 8 threads, while the same kernels reading the model top out
 * near 31 GB/s (rows_bench, cold) and the engine averages 10.5. One difference is the memory: anon pages get
 * transparent huge pages, file-backed page-cache pages are 4 KB, and a token walk touches ~310 000 of them. This
 * tool reads the same bytes down the same access pattern from (a) anon memory and (b) the mmap'd file and reports
 * both, so "promote the weights into anon memory at load" can be decided on evidence.
 *
 *   mmapbw PATH [MB] [THREADS]
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <omp.h>

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* same access shape for both sources: each thread sums its own contiguous slice of uint64 */
static double stream_read(const uint64_t *p, size_t nq, int thr)
{
    double best = 1e30;
    for (int it = 0; it < 5; ++it) {
        uint64_t acc = 0;
        const double t0 = now();
        #pragma omp parallel for num_threads(thr) reduction(+:acc) schedule(static)
        for (size_t i = 0; i < nq; ++i) acc += p[i];
        const double dt = now() - t0;
        if (dt < best) best = dt;
        if (acc == 42) { ((uint64_t *)p)[0] += 1; }
    }
    return best;
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: %s PATH [MB] [THREADS]\n", argv[0]); return 2; }
    const char *path = argv[1];
    const int mb  = (argc > 2) ? atoi(argv[2]) : 1024;
    const int thr = (argc > 3) ? atoi(argv[3]) : 8;

    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open"); return 1; }
    struct stat st;
    if (fstat(fd, &st) != 0) { perror("fstat"); return 1; }
    if ((size_t)mb << 20 > (size_t)st.st_size) { fprintf(stderr, "file smaller than %d MB\n", mb); return 1; }

    /* (a) the file, mapped read-only -- exactly how the engine reads weights */
    void *fm = mmap(NULL, (size_t)mb << 20, PROT_READ, MAP_PRIVATE, fd, 0);
    if (fm == MAP_FAILED) { perror("mmap"); return 1; }
    /* fault it in first so we time reads, not page-cache population */
    uint64_t sink = 0;
    for (size_t i = 0; i < ((size_t)mb << 20) / 4096; ++i) sink += ((const char *)fm)[i * 4096];
    if (sink == 42) fprintf(stderr, " ");

    /* (b) the same bytes copied into anon memory with huge pages requested */
    uint64_t *anon = aligned_alloc(2u << 20, (size_t)mb << 20);
    if (!anon) { fprintf(stderr, "anon alloc failed\n"); return 1; }
    madvise(anon, (size_t)mb << 20, MADV_HUGEPAGE);
    memcpy(anon, fm, (size_t)mb << 20);

    const size_t nq = ((size_t)mb << 20) / sizeof(uint64_t);
    const double ta = stream_read((const uint64_t *)fm, nq, thr);
    const double tb = stream_read(anon, nq, thr);

    printf("file-mmap  %d MB thr=%d  %7.2f ms  %6.2f GB/s\n", mb, thr, ta * 1e3, (double)((size_t)mb << 20) / ta * 1e-9);
    printf("anon+THP   %d MB thr=%d  %7.2f ms  %6.2f GB/s\n", mb, thr, tb * 1e3, (double)((size_t)mb << 20) / tb * 1e-9);
    printf("ratio anon/file: %.2fx\n", tb / ta);
    return 0;
}
