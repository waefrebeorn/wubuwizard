/* IQ1_S on the card against an independent oracle.
 *
 * IQ1_S is 6 of the 8 expert tensors -- most of the 8.5 GB file -- and until now it had no device kernel at all. The
 * kernel in src/wubu_cuda_iq2.cu mirrors in2_dot_iq1s_blk index for index, but a mirror is not evidence: this compares
 * it against a decoding written separately in Python straight from ggml's block_iq1_s layout (50 bytes: d f16, qs[32],
 * qh[8] u16) and ggml's own 2048-entry grid.
 *
 * Inputs are files so the oracle can live outside C:
 *   grid.bin  2048 x uint64 little-endian   (/tmp/iq1s_grid.bin, extracted from gguf_reader.c)
 *   slab.bin  n_out rows of nb_k*50 bytes   (a real expert slab from the GGUF, aligned data section)
 *   x.bin     n_in floats
 *   ref.bin   n_out floats                  (the Python oracle)
 *
 * Build: gcc -O2 tools/gpu_iq1s_parity.c -o tools/gpu_iq1s_parity -ldl -lm
 * Run:   ./tools/gpu_iq1s_parity lib/libwubu_cuda.so /tmp/iq1s_grid.bin /tmp/iq1s_slab.bin /tmp/iq1s_x.bin /tmp/iq1s_y_ref.bin 2304 2304
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <dlfcn.h>
#include <time.h>

static void *slurp(const char *p, size_t want)
{
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "open %s\n", p); exit(2); }
    void *b = malloc(want);
    const size_t g = fread(b, 1, want, f);
    fclose(f);
    if (g != want) { fprintf(stderr, "%s: %zu of %zu bytes\n", p, g, want); exit(2); }
    return b;
}

int main(int argc, char **argv)
{
    if (argc < 8) {
        fprintf(stderr, "usage: %s <so> <grid.bin> <slab.bin> <x.bin> <ref.bin> <K> <n_out>\n", argv[0]);
        return 2;
    }
    const char *so = argv[1];
    const int K = atoi(argv[6]), N = atoi(argv[7]);
    const size_t nb = (size_t) K / 256, rb = nb * 50u;
    const size_t wb = rb * (size_t) N;

    unsigned long long *grid = (unsigned long long *) slurp(argv[2], 2048 * sizeof(unsigned long long));
    unsigned char *W = (unsigned char *) slurp(argv[3], wb);
    float *x = (float *) slurp(argv[4], (size_t) K * sizeof(float));
    float *ref = (float *) slurp(argv[5], (size_t) N * sizeof(float));
    float *y = (float *) calloc((size_t) N, sizeof(float));

    void *h = dlopen(so, RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    typedef int (*up_t)(const void *);
    typedef int (*mv_t)(long long, const void *, unsigned long long, const float *, int, float *, int);
    up_t up = (up_t) dlsym(h, "wubu_cuda_upload_iq1s");
    mv_t mv = (mv_t) dlsym(h, "wubu_cuda_resident_iq1s_matvec");
    if (!up || !mv) { fprintf(stderr, "missing upload/matvec symbol\n"); return 2; }

    const int urc = up(grid);
    const int rc = mv(0x19AB, W, (unsigned long long) wb, x, K, y, N);
    printf("upload rc=%d  matvec rc=%d  K=%d n_out=%d  slab %.2f MB\n", urc, rc, K, N, wb / 1048576.0);
    if (urc || rc) return 1;

    double mx = 0.0, nref = 0.0;
    int at = -1, bad = 0;
    for (int i = 0; i < N; ++i) {
        if (!isfinite(y[i]) || !isfinite(ref[i])) { ++bad; continue; }
        const double d = fabs((double) y[i] - (double) ref[i]);
        if (d > mx) { mx = d; at = i; }
        if (fabs((double) ref[i]) > nref) nref = fabs((double) ref[i]);
    }
    printf("y[0]=%.4f ref[0]=%.4f | y[1]=%.4f ref[1]=%.4f\n", y[0], ref[0], y[1], ref[1]);
    printf("max|d|=%.6g at row %d  (max|ref|=%.6g)  rel=%.3g  non-finite=%d\n", mx, at, nref, nref > 0 ? mx / nref : mx, bad);
    /* IQ1_S accumulates in f32 on both sides over 2304 terms of magnitude ~1e3, so 1e-4 relative is a tight gate. */
    const int ok = (bad == 0) && (mx <= 1e-4 * (nref > 1 ? nref : 1));
    printf("%s\n", ok ? "IQ1S PARITY OK" : "IQ1S PARITY FAIL");

    /* Pinned speed: the same call again, 200 times, slab already device-resident. This is the number the expert cache
     * lives on -- tools/gpu_pin_wall.c showed the mechanism at 152 G weights/s for q8_0 against 42.7 G for an 8-thread
     * CPU, and this is IQ1_S at its real shape. */
    {
        struct timespec t0, t1;
        for (int i = 0; i < 5; ++i) mv(0x19AB, W, (unsigned long long) wb, x, K, y, N);
        const int reps = 200;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int i = 0; i < reps; ++i) mv(0x19AB, W, (unsigned long long) wb, x, K, y, N);
        clock_gettime(CLOCK_MONOTONIC, &t1);
        const double ms = ((double) t1.tv_sec - t0.tv_sec) * 1e3 + ((double) t1.tv_nsec - t0.tv_nsec) / 1e6;
        const double gws = (double) K * (double) N * reps / (ms / 1e3) / 1e9;
        printf("pinned: %.4f ms/call over %d calls = %.2f G weights/s (%.1f GB/s)\n",
               ms / reps, reps, gws, gws * 50.0 / 256.0);
        printf("cpu 8 threads reference: 42.7 G weights/s\n");
    }
    return ok ? 0 : 1;
}
