/* Is the GPU losing because of the kernel, or because of the sync?
 *
 * Every GPU lane in this engine is per-op: launch, wait, copy back, proceed. The kernels are exact (rel 1e-7 against
 * independent oracles) and 2.85x faster than the CPU per call, and the engine is still no faster, because a token is
 * ~352 of those round trips. This probe holds the weights and the arithmetic constant and varies ONLY the number of
 * host synchronisations, so the answer is not a theory about a theory:
 *
 *   arm A (sync-per-op)   : 352 x (kernel + device sync)          <- what the engine does today
 *   arm B (queue, one sync): 352 x kernel on one stream, sync once <- what whole-token dispatch would do
 *
 * Build: gcc -O2 tools/gpu_queue_wall.c -o tools/gpu_queue_wall -ldl -lm
 * Run:   ./tools/gpu_queue_wall lib/libwubu_cuda.so /tmp/iq1s_grid.bin /tmp/iq1s_e8.bin /tmp/iq1s_x.bin 2304 2304 352
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <time.h>

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double) t.tv_sec * 1e3 + (double) t.tv_nsec / 1e6;
}

static void *slurp(const char *p, size_t want)
{
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(2); }
    void *b = malloc(want);
    if (fread(b, 1, want, f) != want) { fprintf(stderr, "short read %s\n", p); exit(2); }
    fclose(f);
    return b;
}

int main(int argc, char **argv)
{
    if (argc < 8) {
        fprintf(stderr, "usage: %s <so> <grid.bin> <slabs.bin> <x.bin> <K> <n_rows> <calls_per_token> [n_exp]\n", argv[0]);
        return 2;
    }
    const int K = atoi(argv[5]), NR = atoi(argv[6]), CALLS = atoi(argv[7]);
    const int NE = (argc > 8) ? atoi(argv[8]) : 8;
    const size_t rb = (size_t) (K / 256) * 50u, wb_each = rb * (size_t) NR;

    unsigned long long *grid = (unsigned long long *) slurp(argv[2], 2048 * sizeof(unsigned long long));
    unsigned char *slabs = (unsigned char *) slurp(argv[3], wb_each * (size_t) NE);
    float *x = (float *) slurp(argv[4], (size_t) K * sizeof(float));
    float *y = (float *) calloc((size_t) NR * (size_t) 8, sizeof(float));

    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    void *cr = dlopen("libcudart.so", RTLD_NOW);
    if (!cr) cr = dlopen("libcudart.so.12", RTLD_NOW);
    if (!cr) { fprintf(stderr, "no cudart: %s\n", dlerror()); return 2; }

    typedef int (*up_t)(const void *);
    typedef int (*mv_t)(long long, const void *, unsigned long long, const float *, int, float *, int);
    typedef int (*dev_t)(const void *, const float *, float *, int, int, long long, int);
    typedef int (*sync_t)(void);
    typedef int (*malloc_t)(void **, size_t);
    typedef int (*memcpy_t)(void *, const void *, size_t, int);
    typedef const char *(*err_t)(int);
    up_t up = (up_t) dlsym(h, "wubu_cuda_upload_iq1s");
    mv_t mv = (mv_t) dlsym(h, "wubu_cuda_resident_iq1s_matvec");
    dev_t dev = (dev_t) dlsym(h, "wubu_cuda_matvec_iq1s_dev");
    sync_t dsync = (sync_t) dlsym(cr, "cudaDeviceSynchronize");
    malloc_t dmalloc = (malloc_t) dlsym(cr, "cudaMalloc");
    memcpy_t dmemcpy = (memcpy_t) dlsym(cr, "cudaMemcpy");
    err_t dstr = (err_t) dlsym(cr, "cudaGetErrorString");
    if (!up || !mv || !dev || !dsync || !dmalloc || !dmemcpy) { fprintf(stderr, "missing symbol\n"); return 2; }
    /* dev() takes DEVICE pointers. The first version of this probe handed it host pointers, every launch failed on an
     * invalid address, and the "queue + 1 sync" arm measured 0.199 ms/op -- an error path read as a slow kernel. Same
     * class of mistake as the four dead switches earlier: the code has to be shown to reach the device. */
    void *d_slabs = NULL, *d_x = NULL, *d_y = NULL;
    const size_t slab_bytes = wb_each * (size_t) NE;
    if (dmalloc(&d_slabs, slab_bytes) || dmalloc(&d_x, (size_t) K * sizeof(float)) ||
        dmalloc(&d_y, (size_t) NR * sizeof(float))) { fprintf(stderr, "cudaMalloc failed\n"); return 2; }
    if (dmemcpy(d_slabs, slabs, slab_bytes, 1) || dmemcpy(d_x, x, (size_t) K * sizeof(float), 1)) {
        fprintf(stderr, "cudaMemcpy H2D failed\n"); return 2;
    }
    if (up(grid)) { fprintf(stderr, "grid upload failed\n"); return 2; }

    /* warm the resident tier: every slab touched once so neither arm pays upload */
    for (int i = 0; i < NE; ++i)
        mv(0x5EED00 + i, slabs + (size_t) i * wb_each, (unsigned long long) wb_each, x, K, y, NR);

    long long idents[8];
    for (int i = 0; i < NE; ++i) idents[i] = 0x5EED00 + i;

    const int reps = 20;
    /* arm A: what the engine does -- one sync per op, through the resident (mutex-holding) entry */
    const double a0 = now();
    for (int r = 0; r < reps; ++r)
        for (int c = 0; c < CALLS; ++c)
            mv(idents[c % NE], slabs + (size_t) (c % NE) * wb_each, (unsigned long long) wb_each, x, K, y, NR);
    const double a1 = now();

    /* arm B: same arithmetic, queued on one stream, one synchronisation for the whole token */
    const double b0 = now();
    for (int r = 0; r < reps; ++r) {
        for (int c = 0; c < CALLS; ++c) {
            const int drc = dev((const char *) d_slabs + (size_t) (c % NE) * wb_each, (const float *) d_x,
                                (float *) d_y, K, NR, (long long) rb, 50);
            if (drc) { fprintf(stderr, "dev launch refused rc=%d at call %d\n", drc, c); return 3; }
        }
        const int src = dsync();
        if (src) { fprintf(stderr, "dsync after %d launches: %d (%s)\n", CALLS, src, dstr ? dstr(src) : "?"); return 3; }
    }
    const double b1 = now();

    const double ams = (a1 - a0) / reps, bms = (b1 - b0) / reps;
    printf("calls/token=%d  n_exp=%d  K=%d rows=%d\n", CALLS, NE, K, NR);
    printf("A sync-per-op   %8.3f ms/token  (%.4f ms/op)\n", ams, ams / CALLS);
    printf("B queue+1 sync  %8.3f ms/token  (%.4f ms/op)  %.2fx\n", bms, bms / CALLS, ams / bms);
    printf("sync overhead per op: %.4f ms -> %.1f ms per token at %d ops\n", (ams - bms) / CALLS, ams - bms, CALLS);
    printf("cpu reference for the same work: %.1f ms/token (352 experts at 0.124 ms each)\n", 0.124 * CALLS);
    return 0;
}
