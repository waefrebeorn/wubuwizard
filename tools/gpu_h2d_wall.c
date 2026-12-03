/* Host-to-device bandwidth, because that number decides the expert-offload design.
 *
 * The batched expert lane is 3.6x faster than the CPU on pinned weights (12.17 ms vs 43.6 ms for a token's expert work)
 * and yet made the engine 10% slower. The difference is that in the engine the expert slabs CHANGE every token: 8 experts
 * x 1.04 MB x 22 layers is 183 MB crossed per token. This measures what that crossing costs on this laptop, so the design
 * question (experts resident, experts in host RAM, or experts on CPU) is answered by arithmetic and not by opinion.
 *
 * Build: gcc -O2 tools/gpu_h2d_wall.c -o tools/gpu_h2d_wall -ldl
 * Run:   ./tools/gpu_h2d_wall 183 20
 */
#include <stdio.h>
#include <stdlib.h>
#include <dlfcn.h>
#include <time.h>

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double) t.tv_sec * 1e3 + (double) t.tv_nsec / 1e6;
}

int main(int argc, char **argv)
{
    const int mb = (argc > 1) ? atoi(argv[1]) : 183;
    const int reps = (argc > 2) ? atoi(argv[2]) : 20;

    void *cr = dlopen("libcudart.so", RTLD_NOW);
    if (!cr) cr = dlopen("libcudart.so.12", RTLD_NOW);
    if (!cr) { fprintf(stderr, "no cudart: %s\n", dlerror()); return 2; }
    typedef int (*malloc_t)(void **, size_t);
    typedef int (*memcpy_t)(void *, const void *, size_t, int);
    typedef int (*free_t)(void *);
    typedef int (*sync_t)(void);
    typedef int (*hostalloc_t)(void **, size_t, unsigned);
    malloc_t dmalloc = (malloc_t) dlsym(cr, "cudaMalloc");
    memcpy_t dmemcpy = (memcpy_t) dlsym(cr, "cudaMemcpy");
    free_t dfree = (free_t) dlsym(cr, "cudaFree");
    sync_t dsync = (sync_t) dlsym(cr, "cudaDeviceSynchronize");
    hostalloc_t halloc = (hostalloc_t) dlsym(cr, "cudaHostAlloc");
    if (!dmalloc || !dmemcpy || !dfree || !dsync || !halloc) { fprintf(stderr, "missing cudart symbol\n"); return 2; }

    const size_t n = (size_t) mb << 20;
    void *d = NULL, *hpage = NULL, *hpinned = NULL;
    if (dmalloc(&d, n)) { fprintf(stderr, "cudaMalloc %d MB failed\n", mb); return 2; }
    if (halloc(&hpinned, n, 1 /* cudaHostAllocDefault */)) { fprintf(stderr, "cudaHostAlloc failed\n"); return 2; }
    hpage = malloc(n);
    if (!hpage) return 2;
    for (size_t i = 0; i < n; i += 4096) ((char *) hpinned)[i] = (char) i;
    for (size_t i = 0; i < n; i += 4096) ((char *) hpage)[i] = (char) i;

    const char *names[2] = { "pageable", "pinned  " };
    void *bufs[2] = { hpage, hpinned };
    for (int a = 0; a < 2; ++a) {
        dmemcpy(d, bufs[a], n, 1);           /* warm */
        dsync();
        const double t0 = now();
        for (int r = 0; r < reps; ++r) dmemcpy(d, bufs[a], n, 1);
        dsync();
        const double t1 = now();
        const double ms = (t1 - t0) / reps;
        printf("H2D %s %4d MB  %7.3f ms  %6.1f GB/s\n", names[a], mb, ms, (double) mb / 1024.0 / (ms / 1e3));
    }
    /* the per-token H2D the batched expert lane pays, at the measured rate */
    printf("\n8 experts x 1.04 MB x 22 layers = 183 MB per token\n");
    dfree(d);
    return 0;
}
