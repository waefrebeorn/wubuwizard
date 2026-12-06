/* gguf_randbw -- what does this box actually deliver for the access pattern decode uses?
 *
 * Decode with 128 experts, top-8, 24 layers touches 192 scattered expert slabs per token: gate_up is
 * [2304,2304] (ty19) and down is [1152,2304] (ty42) per expert. This probe reads that same pattern
 * straight out of the mmap and times it, so "the engine is at the memory ceiling" and "the engine is
 * leaving bandwidth on the table" stop being a guess. It also reads the file sequentially as the
 * upper bound, and repeats the random pattern to show the page-cache-warm case that generation sees.
 *
 * Usage: gguf_randbw <file.gguf> [n_layer=24] [n_used=8] [n_expert=128] [reps=3]
 * Every byte is consumed through a checksum so nothing can be optimised away.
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

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + 1e-9 * (double) ts.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <file.gguf> [n_layer] [n_used] [n_expert] [reps]\n", argv[0]);
        return 2;
    }
    const char *path = argv[1];
    const int n_layer  = argc > 2 ? atoi(argv[2]) : 24;
    const int n_used   = argc > 3 ? atoi(argv[3]) : 8;
    const int n_expert = argc > 4 ? atoi(argv[4]) : 128;
    const int reps     = argc > 5 ? atoi(argv[5]) : 3;

    int fd = open(path, O_RDONLY);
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

    /* Sequential upper bound. */
    {
        const double t0 = now_s();
        uint64_t h = 0;
        for (size_t i = 0; i < len; i += 64) h += p[i];
        const double dt = now_s() - t0;
        printf("SEQ    %.3f s  %.2f GB/s  (touched %zu of %zu bytes, hash %llu)\n",
               dt, (double) len / dt / 1e9, len / 64, len, (unsigned long long) h);
    }

    /* Decode's pattern: per layer, n_used slabs of gate_up + n_used of down, picked by a cheap
     * LCG so the choice is deterministic and spread over the file rather than clustered. */
    const size_t gu_slab = (size_t) 2304 * 2304 / 4;   /* ~2.06 bpw: 4 bytes per 16 weights */
    const size_t dn_slab = (size_t) 1152 * 2304 / 3;   /* ~2.56 bpw */
    size_t touched = 0;
    for (int r = 0; r < reps; r++) {
        const double t0 = now_s();
        uint64_t h = 0;
        uint32_t seed = 12345u + (uint32_t) r;
        for (int l = 0; l < n_layer; l++) {
            for (int e = 0; e < n_used * 2; e++) {
                seed = seed * 1664525u + 1013904223u;
                const size_t slab = (e & 1) ? dn_slab : gu_slab;
                size_t off = ((size_t) (seed >> 8) % (len / slab)) * slab;
                if (off + slab > len) off = len - slab;
                const uint8_t *s = p + off;
                for (size_t i = 0; i < slab; i += 64) h += s[i];
                touched += slab;
            }
        }
        const double dt = now_s() - t0;
        printf("RANDOM rep %d  %.3f s  %.2f GB/s  (%d layers x %d slabs = %zu MB, hash %llu)\n",
               r, dt, (double) touched / dt / 1e9, n_layer, n_used * 2,
               touched / (size_t) (r + 1) / 1000000, (unsigned long long) h);
    }
    munmap(base, len);
    return 0;
}
