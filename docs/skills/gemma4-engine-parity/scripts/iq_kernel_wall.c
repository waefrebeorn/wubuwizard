/* iq_kernel_wall.c - how fast is a quantised dot kernel really, per thread?
 *
 * The point of this probe is to separate "the kernel is slow" from "the engine is slow". A per-type table built
 * from clock() CPU-seconds summed over threads looks like a per-thread rate and is not: measured here, the same
 * engine reported 8.57 GOPS for IQ2_XXS across eight threads while this probe measured 38.2 GFLOPS from ONE thread.
 * Always take the standalone number before rewriting a kernel.
 *
 * It drives the real kernel over a CACHE-RESIDENT matrix, so it measures compute. That is deliberate: the
 * streaming number is a different, lower figure, and the gap between the two is usually the finding.
 *
 * Build (mirror the engine's include paths so ggml-common.h resolves):
 *   gcc -O2 -std=c11 -march=native -static -I include \
 *       -I "$UP/ggml/src" -I "$UP/ggml/include" \
 *       -o iq_wall.exe scripts/iq_kernel_wall.c src/wubu_iq_c11.c -lm
 * Run:
 *   ./iq_wall.exe 16          # 16 = IQ2_XXS (this checkout's numbering; verify against ggml.h)
 *   ./iq_wall.exe 17 5        # type, reps
 * Compare against the reference engine's per-core figure: upstream quotes ~17.1 G weights/s (14.94 ns per
 * 256-weight block) for IQ2_XXS on one Zen 4 core. Ratio near 1.0 means the kernel is not your problem.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include "wubu_iq_c11.h"
#include "wubu_iq2q8.h"

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double) t.tv_sec + 1e-9 * (double) t.tv_nsec;
}

/* Minimal IEEE half encoder so the probe does not have to link the engine at all. Only small positive scales
 * are needed to keep the float path from short-circuiting. */
static uint16_t half_of(float f)
{
    uint32_t x;
    memcpy(&x, &f, sizeof x);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t) ((x >> 23) & 0xffu) - 127 + 15;
    const uint32_t mant = x & 0x7fffffu;
    if (e <= 0) return (uint16_t) sign;
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    return (uint16_t) (sign | ((uint32_t) e << 10) | (mant >> 13));
}

/* Bytes per block from the static_asserts in ggml-common.h. Extend for the types you care about, and take the
 * NUMBERS from the header rather than from memory - the enum is renumbered between llama.cpp versions. */
static int block_bytes(int ty)
{
    switch (ty) {
        case 16: return 66;   /* iq2_xxs */
        case 17: return 74;   /* iq2_xs  */
        case 19: return 50;   /* iq1_s   */
        case 22: return 82;   /* iq2_s   */
        case 42: return 34;   /* q8_0    */
        default: return -1;
    }
}

int main(int argc, char **argv)
{
    const int ty   = argc > 1 ? atoi(argv[1]) : 16;
    const int reps = argc > 2 ? atoi(argv[2]) : 5;
    const int n    = 2048;      /* elements per row: a real matrix width, big enough to amortise call overhead */
    const int rows = 2048;      /* keep rows*n*bytes_per_weight inside L3 so this measures compute */

    if (!wubu_iq_rows1_supported(ty)) {
        printf("type %d not supported by the rows1 path here\n", ty);
        return 1;
    }
    const int bb = block_bytes(ty);
    if (bb < 0) { printf("unknown type %d\n", ty); return 1; }
    const int be = wubu_iq_block_elems(ty);          /* 256 for the K-quants/IQ2/IQ1, 32 for Q8_0 */
    const size_t row_bytes = (size_t) (n / be) * (size_t) bb;
    const size_t wbytes = row_bytes * (size_t) rows;
    const char *kind = wubu_iq_act_kind(ty);
    printf("type %d (%s), block_elems=%d, bytes/block=%d, %d rows x %d elems = %.2f MB\n",
           ty, kind ? kind : "?", be, bb, rows, n, (double) wbytes / 1048576.0);

    unsigned char *w = (unsigned char *) malloc(wbytes);
    const size_t ablocks = (size_t) (n / be);
    in2_q8k_blk *act = (in2_q8k_blk *) calloc(ablocks, sizeof(in2_q8k_blk));
    float *out = (float *) malloc((size_t) rows * sizeof(float));
    if (!w || !act || !out) { printf("alloc failed\n"); return 1; }

    /* Pseudo-random weights, NOT zeros: an all-zero block makes every grid/sign lookup hit one cache line and
     * flatters the result. Set each block scale to a small positive value so the float path is exercised. */
    unsigned long long s = 12345;
    for (size_t i = 0; i < wbytes; ++i) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        w[i] = (unsigned char) (s >> 33);
    }
    for (int r = 0; r < rows; ++r) {
        unsigned char *row = w + (size_t) r * row_bytes;
        for (int b = 0; b < n / be; ++b) {
            uint16_t h = half_of(0.01f);
            memcpy(row + (size_t) b * bb, &h, sizeof h);
        }
    }
    for (size_t b = 0; b < ablocks; ++b) {
        act[b].d = 0.02f;
        for (int i = 0; i < 256; ++i) act[b].qs[i] = (int8_t) ((i * 7 + 3) % 31 - 15);
        for (int i = 0; i < 16; ++i) act[b].bsums[i] = (int16_t) ((i % 5) - 2);
    }

    const void *acts[1] = { act };
    float *outs[1] = { out };
    double best = 1e9;
    for (int r = 0; r < reps; ++r) {
        const double t0 = now_s();
        wubu_iq_rows1(ty, w, row_bytes, n, acts, 1, outs, 0, rows);
        const double dt = now_s() - t0;
        if (dt < best) best = dt;
        printf("  rep %d: %.4f s (%.1f ns/block, %.2f G weights/s)\n",
               r, dt, 1e9 * dt / ((double) rows * n / 256.0),
               (double) rows * n / dt / 1e9);
    }

    const double gws = (double) rows * (double) n / best / 1e9;
    printf("\nbest %.2f G weights/s single-threaded = %.2f GFLOPS, %.2f ns per 256-weight block\n",
           gws, 2.0 * gws, 1e9 * best / ((double) rows * n / 256.0));
    printf("reference: upstream AVX2 IQ2_XXS = 17.1 G weights/s per core (14.94 ns/block)\n");
    printf("this kernel is %.2fx that reference - near 1.0 means it is not the bottleneck\n", gws / 17.1);

    free(w); free(act); free(out);
    return 0;
}
