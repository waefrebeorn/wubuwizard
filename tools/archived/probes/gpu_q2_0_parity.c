/* Q2_0 (type 42) resident GEMV: parity against an independent reference, and the cost of a cold vs warm call.
 *
 * The reference here does NOT call the engine's dequantiser -- it decodes the 18-byte blocks from the format description
 * (fp16 d, 16 bytes of 2-bit codes, value = (code-1)*d) with its own fp16 split, so a wrong block layout in the kernel
 * cannot be hidden by sharing code with it.
 *
 * Build: gcc -O2 tools/gpu_q2_0_parity.c -o tools/gpu_q2_0_parity -ldl -lm
 * Run:   ./tools/gpu_q2_0_parity lib/libwubu_cuda.so model.gguf <offset> <n_rows> <K>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "wubu_f16_bits.h"
#include <stdint.h>
#include <math.h>
#include <dlfcn.h>
#include <time.h>
#include <omp.h>

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double) t.tv_sec * 1e3 + (double) t.tv_nsec / 1e6;
}

/* f16 bits are NOT re-owned here: include/wubu_f16_bits.h is the one owner (integer-only, exhaustively proven by
 * tools/f16_oracle.c). The parity below is about the Q2_0 BLOCK LAYOUT, which stays decoded independently -- sharing the
 * bit-level split does not let a layout bug hide, it only stops this tool being the fourth copy of it. */
#define f16_to_f32 wubu_f16_to_f32

int main(int argc, char **argv)
{
    if (argc < 6) { fprintf(stderr, "usage: %s <so> <gguf> <offset> <n_rows> <K>\n", argv[0]); return 2; }
    const long long off = atoll(argv[3]);
    const int NR = atoi(argv[4]), K = atoi(argv[5]);
    const int nb = K / 64;
    const size_t row_bytes = (size_t) nb * 18, bytes = row_bytes * (size_t) NR;

    FILE *f = fopen(argv[2], "rb");
    if (!f) { perror(argv[2]); return 2; }
    unsigned char *W = malloc(bytes);
    if (fseek(f, off, SEEK_SET) || fread(W, 1, bytes, f) != bytes) { fprintf(stderr, "short read\n"); return 2; }
    fclose(f);

    float *x = malloc((size_t) K * sizeof(float));
    for (int i = 0; i < K; ++i) x[i] = sinf(0.01f * (float) i) * 0.5f + 0.25f;

    /* reference, independent decode */
    float *ref = malloc((size_t) NR * sizeof(float));
    for (int r = 0; r < NR; ++r) {
        const unsigned char *row = W + (size_t) r * row_bytes;
        double acc = 0.0;
        for (int b = 0; b < nb; ++b) {
            const unsigned char *blk = row + (size_t) b * 18;
            const float d = f16_to_f32((uint16_t) (blk[0] | (blk[1] << 8)));
            const unsigned char *qs = blk + 2;
            double s = 0.0;
            for (int j = 0; j < 64; ++j) {
                const int q = (qs[j >> 2] >> ((j & 3) * 2)) & 3;
                s += (double) (q - 1) * (double) x[b * 64 + j];
            }
            acc += (double) d * s;
        }
        ref[r] = (float) acc;
    }

    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    typedef int (*mv_t)(long long, const void *, unsigned long long, const float *, int, float *, int);
    mv_t mv = (mv_t) dlsym(h, "wubu_cuda_resident_q2_0_matvec");
    if (!mv) { fprintf(stderr, "no wubu_cuda_resident_q2_0_matvec\n"); return 2; }

    float *y = calloc((size_t) NR, sizeof(float));
    int rc = mv(0x4200000000LL + off, W, (unsigned long long) bytes, x, K, y, NR);
    if (rc) { fprintf(stderr, "resident call refused rc=%d\n", rc); return 3; }

    double num = 0.0, den = 0.0;
    int nf = 0;
    float maxd = 0.0f;
    for (int r = 0; r < NR; ++r) {
        if (!isfinite(y[r])) { ++nf; continue; }
        const double d = fabs((double) y[r] - (double) ref[r]);
        num += d * d; den += (double) ref[r] * (double) ref[r];
        if (d > maxd) maxd = (float) d;
    }
    const double rel = sqrt(num / (den > 0 ? den : 1));
    printf("Q2_0 resident  rows=%d K=%d  rel=%.3e  max|d|=%.6f  non-finite=%d  %s\n",
           NR, K, rel, maxd, nf, (rel < 1e-3 && nf == 0) ? "PARITY OK" : "PARITY FAIL");

    const int reps = 20;
    const double t0 = now();
    for (int i = 0; i < reps; ++i) mv(0x4200000000LL + off, W, (unsigned long long) bytes, x, K, y, NR);
    const double t1 = now();
    const double gms = (t1 - t0) / reps;
    printf("resident warm  %.3f ms/call = %.1f G weights/s\n", gms,
           (double) NR * K / (gms / 1e3) / 1e9);

    /* The comparison that decides the lane: the engine's CPU tier is dequantise-row-then-f32-dot, spread over the pool.
     * Same arithmetic, same data, 8 threads. */
    const double c0 = now();
    #pragma omp parallel for num_threads(8) schedule(static)
    for (int r = 0; r < NR; ++r) {
        const unsigned char *row = W + (size_t) r * row_bytes;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const unsigned char *blk = row + (size_t) b * 18;
            const float d = f16_to_f32((uint16_t) (blk[0] | (blk[1] << 8)));
            const unsigned char *qs = blk + 2;
            float s = 0.0f;
            for (int j = 0; j < 64; ++j) {
                const int q = (qs[j >> 2] >> ((j & 3) * 2)) & 3;
                s += (float) (q - 1) * x[b * 64 + j];
            }
            acc += d * s;
        }
        y[r] = acc;
    }
    const double c1 = now();
    const double cms = (c1 - c0);
    printf("cpu 8-thread   %.3f ms/call = %.1f G weights/s   -> gpu %.2fx\n", cms,
           (double) NR * K / (cms / 1e3) / 1e9, cms / gms);
    return (rel < 1e-3 && nf == 0) ? 0 : 1;
}
