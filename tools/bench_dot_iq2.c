/* bench_dot_iq2.c -- what does the hot kernel actually deliver?
 *
 * docs/INKLING2-REALITY-CHECK.md measures the whole engine at 0.169 GFLOP/s (0.2% of one Zen4 core)
 * and concludes the inner loop is the problem, not memory. This measures the INNER LOOP ITSELF, alone,
 * with no GGUF, no model and no streaming in the way -- so the number is a property of the kernel:
 *
 *   dot_row_iq2_xs()   the fused IQ2_XS dequant-and-dot that the Inkling path calls (gguf_reader.c)
 *   f32 dot            what "dequantise to floats, then multiply" costs for the same MACs
 *
 * Both run over the same element count. GMAC/s is MACs / time, where a MAC is one multiply-add of one
 * weight by one activation -- the unit the reality check uses (6.52 GMAC/token).
 *
 * Usage: bench_dot_iq2 [rows] [reps]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdint.h>

#define QK_K 256
#define BLOCK 74

void dot_row_iq2_xs(const uint8_t *data, const float *x, int64_t n_elems, float *out);

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    const int rows = argc > 1 ? atoi(argv[1]) : 4096;
    const int reps = argc > 2 ? atoi(argv[2]) : 20;
    const int64_t blocks = rows;                 /* one block (256 elems) per row */
    const int64_t elems = blocks * (int64_t)QK_K;

    uint8_t *w = malloc((size_t)blocks * BLOCK);
    float *x = malloc((size_t)QK_K * sizeof(float));
    float *xf = malloc((size_t)blocks * QK_K * sizeof(float));
    if (!w || !x || !xf) { fprintf(stderr, "alloc failed\n"); return 1; }

    /* Deterministic pseudo-random bytes: every byte pattern is a legal (if meaningless) IQ2_XS block,
     * and the timing does not depend on which grid entries get hit. */
    uint32_t s = 0x12345678u;
    for (size_t i = 0; i < (size_t)blocks * BLOCK; i++) { s = s * 1664525u + 1013904223u; w[i] = (uint8_t)(s >> 24); }
    for (int i = 0; i < QK_K; i++) x[i] = (float)((i % 17) - 8) * 0.03125f;
    /* The f32 corpus the naive path would build: same element count, already dequantised. */
    for (int64_t i = 0; i < elems; i++) xf[i] = (float)((i % 251) - 125) * 0.0078125f;

    float sink = 0.0f, out = 0.0f;
    double t0, t1;

    /* warm the pages so the first rep is not a page-fault measurement */
    for (int r = 0; r < rows; r++) dot_row_iq2_xs(w + (size_t)r * BLOCK, x, QK_K, &out);
    sink += out;

    t0 = now_s();
    for (int rep = 0; rep < reps; rep++)
        for (int r = 0; r < rows; r++) dot_row_iq2_xs(w + (size_t)r * BLOCK, x, QK_K, &out);
    t1 = now_s();
    const double t_fused = t1 - t0;

    /* the naive path: a plain f32 dot over the same MAC count (this is the second half of
     * "dequantise then multiply"; the dequant itself is measured against it below) */
    t0 = now_s();
    for (int rep = 0; rep < reps; rep++) {
        for (int64_t i = 0; i < elems; i += QK_K) {
            float acc = 0.0f;
            for (int k = 0; k < QK_K; k++) acc += xf[i + k] * x[k];
            sink += acc;
        }
    }
    t1 = now_s();
    const double t_naive = t1 - t0;

    const double macs = (double)elems * reps;
    printf("rows=%d reps=%d elems=%lld macs=%.0f\n", rows, reps, (long long)elems, macs);
    printf("fused iq2_xs : %.3f s  %.2f GMAC/s  %.1f MB/s weights (%.2f bpw)\n",
           t_fused, macs / t_fused / 1e9, ((double)blocks * BLOCK * reps) / t_fused / 1e6,
           (double)BLOCK * 8.0 / QK_K);
    printf("f32 dot      : %.3f s  %.2f GMAC/s  %.1f MB/s weights (32 bpw)\n",
           t_naive, macs / t_naive / 1e9, ((double)elems * 4 * reps) / t_naive / 1e6);
    printf("ratio fused/f32-dot = %.2fx\n", t_fused / t_naive);
    printf("sink %.4f\n", sink);
    free(w); free(x); free(xf);
    return 0;
}
