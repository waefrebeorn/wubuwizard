/* gguf_gather -- the cost the Vulkan plan actually has to pay: copy the routed expert slabs out of the mmap.
 *
 * gguf_randbw touches one byte per cache line, so it measures page traffic, not a gather. The staging path cannot do
 * that: it must COPY every byte of the eight routed experts per layer into a buffer before the upload. This probe does
 * exactly that copy, with the sizes the lane reports (stage_pack: gate_up wb=127401984 for 128 experts => 995,328 B
 * each; down wb=84934656 => 663,552 B each), so the plan's per-token number stops being an estimate.
 *
 * Usage: gguf_gather <file.gguf> [n_layer=24] [n_used=8] [reps=5]
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>

#define GU_SLAB 995328u    /* 2304 rows x 432 B/row, ty19 gate_up, per expert */
#define DN_SLAB 663552u    /* 2304 rows x 288 B/row, ty42 down, per expert */

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + 1e-9 * (double) ts.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <file.gguf> [n_layer] [n_used] [reps]\n", argv[0]); return 2; }
    const int n_layer = argc > 2 ? atoi(argv[2]) : 24;
    const int n_used  = argc > 3 ? atoi(argv[3]) : 8;
    const int reps    = argc > 4 ? atoi(argv[4]) : 5;

    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) { perror("open"); return 1; }
    struct stat st;
    if (fstat(fd, &st) != 0) { perror("fstat"); return 1; }
    const size_t len = (size_t) st.st_size;
    void *base = mmap(NULL, len, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { perror("mmap"); return 1; }
    madvise(base, len, MADV_WILLNEED);
#ifdef MADV_HUGEPAGE
    madvise(base, len, MADV_HUGEPAGE);
#endif
    const uint8_t *p = (const uint8_t *) base;

    /* One visit's staging buffer: 8 experts x (gate_up + down). This is what a per-expert path would upload. */
    uint8_t *stage = malloc((size_t) n_used * (GU_SLAB + DN_SLAB));
    if (!stage) { perror("malloc"); return 1; }

    for (int r = 0; r < reps; r++) {
        const double t0 = now_s();
        uint32_t seed = 99991u + (uint32_t) r;
        uint64_t h = 0;
        size_t moved = 0;
        for (int l = 0; l < n_layer; l++) {
            for (int e = 0; e < n_used; e++) {
                seed = seed * 1664525u + 1013904223u;
                size_t off = ((size_t) (seed >> 8) % (len / GU_SLAB)) * GU_SLAB;
                if (off + GU_SLAB > len) off = len - GU_SLAB;
                uint8_t *d = stage + (size_t) e * (GU_SLAB + DN_SLAB);
                memcpy(d, p + off, GU_SLAB);
                h += d[0] + d[GU_SLAB - 1];
                moved += GU_SLAB;

                seed = seed * 1664525u + 1013904223u;
                off = ((size_t) (seed >> 8) % (len / DN_SLAB)) * DN_SLAB;
                if (off + DN_SLAB > len) off = len - DN_SLAB;
                memcpy(d + GU_SLAB, p + off, DN_SLAB);
                h += d[GU_SLAB] + d[GU_SLAB + DN_SLAB - 1];
                moved += DN_SLAB;
            }
        }
        const double dt = now_s() - t0;
        printf("GATHER rep %d  %.3f s  %.2f GB/s  %.1f ms/token  (%d layers x %d experts, %.0f MB, hash %llu)\n",
               r, dt, (double) moved / dt / 1e9, dt * 1e3,
               n_layer, n_used, (double) moved / 1e6, (unsigned long long) h);
    }
    free(stage);
    munmap(base, len);
    return 0;
}
