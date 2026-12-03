/* Can the resident set actually be filled and held? Measured before any engine surgery.
 *
 * The plan (from llama.cpp's source: i_gpu_start, dev_layer, one backend per layer) is 22 of 24 layers resident = 7.47 GB by
 * the GGUF offset table. Two things can still kill it: the fill rate, because 7.5 GB over PCIe is user-visible startup time,
 * and whether the allocator can hold that much in 8151 MiB with KV and scratch alongside.
 *
 * Reads a manifest of absolute file offsets and byte counts (written by the caller from the GGUF index), allocates them,
 * copies them in layer order, and reports rate and VRAM at each layer boundary. No kernels: this is purely about memory.
 *
 * Build: gcc -O2 tools/gpu_resident_fill.c -o tools/gpu_resident_fill -ldl -lm
 * Run:   ./tools/gpu_resident_fill <manifest> <gguf>
 *        manifest lines: <abs_offset> <bytes> <layer>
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
    return (double) t.tv_sec + (double) t.tv_nsec / 1e9;
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: %s <manifest> <gguf>\n", argv[0]); return 2; }

    void *cr = dlopen("libcudart.so", RTLD_NOW);
    if (!cr) cr = dlopen("libcudart.so.12", RTLD_NOW);
    if (!cr) { fprintf(stderr, "no cudart: %s\n", dlerror()); return 2; }
    typedef int (*malloc_t)(void **, size_t);
    typedef int (*memcpy_t)(void *, const void *, size_t, int);
    typedef int (*meminfo_t)(size_t *, size_t *);
    typedef int (*sync_t)(void);
    malloc_t dmalloc = (malloc_t) dlsym(cr, "cudaMalloc");
    memcpy_t dmemcpy = (memcpy_t) dlsym(cr, "cudaMemcpy");
    meminfo_t minfo = (meminfo_t) dlsym(cr, "cudaMemGetInfo");
    sync_t dsync = (sync_t) dlsym(cr, "cudaDeviceSynchronize");
    if (!dmalloc || !dmemcpy || !minfo || !dsync) { fprintf(stderr, "missing cudart symbol\n"); return 2; }

    FILE *f = fopen(argv[2], "rb");
    if (!f) { perror(argv[2]); return 2; }
    FILE *m = fopen(argv[1], "r");
    if (!m) { perror(argv[1]); return 2; }

    long long off, bytes;
    int layer, layer_cur = -1;
    size_t used = 0;
    void **slabs = NULL;
    size_t n_slabs = 0, cap = 0;
    const double t_start = now();
    size_t free0 = 0, tot0 = 0;
    minfo(&free0, &tot0);
    printf("VRAM before: %.2f GB total, %.2f GB free\n", tot0 / 1e9, free0 / 1e9);

    while (fscanf(m, "%lld %lld %d", &off, &bytes, &layer) == 3) {
        if (n_slabs == cap) { cap = cap ? cap * 2 : 4096; slabs = realloc(slabs, cap * sizeof *slabs); }
        void *d = NULL;
        if (dmalloc(&d, (size_t) bytes)) { fprintf(stderr, "cudaMalloc %.1f MB failed at %zu slabs (%.2f GB in)\n",
                                               bytes / 1e6, n_slabs, used / 1e9); break; }
        if (fseek(f, (long) off, SEEK_SET)) { fprintf(stderr, "seek failed\n"); break; }
        unsigned char *buf = malloc((size_t) bytes);
        if (!buf || fread(buf, 1, (size_t) bytes, f) != (size_t) bytes) { fprintf(stderr, "read failed\n"); break; }
        if (dmemcpy(d, buf, (size_t) bytes, 1)) { fprintf(stderr, "H2D failed\n"); break; }
        free(buf);
        slabs[n_slabs++] = d;
        used += (size_t) bytes;
        if (layer != layer_cur) {
            layer_cur = layer;
            size_t fr = 0, tt = 0;
            minfo(&fr, &tt);
            const double el = now() - t_start;
            printf("layer %2d: %.2f GB resident, %.2f GB free, %.1f GB/s, %.0f s elapsed\n",
                   layer, used / 1e9, fr / 1e9, used / 1e9 / (el > 0 ? el : 1), el);
            fflush(stdout);
        }
    }
    dsync();
    const double el = now() - t_start;
    size_t freen = 0, totn = 0;
    minfo(&freen, &totn);
    printf("\nfilled %zu slabs, %.2f GB in %.1f s = %.1f GB/s\n", n_slabs, used / 1e9, el, used / 1e9 / el);
    printf("VRAM after: %.2f GB free of %.2f GB (held %.2f GB)\n", freen / 1e9, totn / 1e9,
           (double) (free0 - freen) / 1e9);
    return 0;
}
