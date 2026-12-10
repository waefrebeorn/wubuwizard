/* q6k_bench — the two Q6_K dots, head to head, isolated from the engine.
 *
 * The engine A/B (f32 11.48 vs integer 11.01 tok/s) mixed kernel time with per-call Q8_K quantisation and with whatever the
 * surrounding row loop does, so it cannot say which kernel is faster. This measures only the dot, on the same blocks, with the
 * same row count the engine actually calls: 2304 rows x 2304 columns = 9 blocks of 256.
 *
 * usage: q6k_bench [rows] [K] [iters]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <stdint.h>

typedef struct { float d; int8_t qs[256]; int16_t bsums[16]; } block_q8_K;

/* wubu_iq_c11.c reads these telemetry globals; every other bench in this tree defines them the same way. */
double in2_ty_sec[256]; long in2_ty_calls[256]; int in2_ty_par = 0; int in2_ty_depth = 0;
#include "wubu_wall.h"
double in2_hires_now(void) { return wubu_wall_now(); }

extern float in2_dot_q6k_f32(const uint8_t *row, const float *x, int n_in);
extern float wubu_iq_dot_q6_K_q8K(const unsigned char *row, int nb, const void *y);
extern float wubu_iq_dot_q8_0_q8(const unsigned char *row, int nb, const void *y);
extern float in2_dot_q8_0_f32(const uint8_t *row, const float *x, int n_in);
extern void gguf_dequantize(const uint8_t *data, int ggml_type, int64_t n_elems, float *output);
extern void  quantize_row_q8_K(const float *x, block_q8_K *y, int64_t k);

static double now(void)
{
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + 1e-9 * (double) ts.tv_nsec;
}

int main(int argc, char **argv)
{
    const int rows  = (argc > 1) ? atoi(argv[1]) : 2304;
    const int K     = (argc > 2) ? atoi(argv[2]) : 2304;
    const int iters = (argc > 3) ? atoi(argv[3]) : 20;
    const int nb    = K / 256;
    const size_t rb = (size_t) nb * 210;          /* Q6_K: 210 bytes per 256 values */

    uint8_t *W = (uint8_t *) malloc(rb * (size_t) rows);
    float   *x = (float *) malloc(sizeof(float) * (size_t) K);
    block_q8_K *yq = (block_q8_K *) malloc(sizeof(block_q8_K) * (size_t) nb);
    float   *out = (float *) malloc(sizeof(float) * (size_t) rows);
    if (!W || !x || !yq || !out) { fprintf(stderr, "oom\n"); return 2; }

    /* deterministic, in-range bytes: d = 1.0 as f16 (0x3c00), scales and codes arbitrary but fixed */
    for (size_t i = 0; i < rb * (size_t) rows; ++i) W[i] = (uint8_t) ((i * 37u + 11u) & 0xff);
    for (int o = 0; o < rows; ++o) { W[o * rb + 0] = 0x00; W[o * rb + 1] = 0x3c; }
    for (int i = 0; i < K; ++i) x[i] = (float) ((i % 17) - 8) * 0.125f;
    quantize_row_q8_K(x, yq, K);

    double t0 = now();
    for (int it = 0; it < iters; ++it)
        for (int o = 0; o < rows; ++o) out[o] = in2_dot_q6k_f32(W + (size_t) o * rb, x, K);
    const double tf = (now() - t0) / (double) iters;

    t0 = now();
    for (int it = 0; it < iters; ++it)
        for (int o = 0; o < rows; ++o) out[o] = wubu_iq_dot_q6_K_q8K(W + (size_t) o * rb, nb, yq);
    const double ti = (now() - t0) / (double) iters;

    const double macs = (double) rows * (double) K;
    printf("Q6_K %d rows x %d = %.1f MMAC per call, %d iters\n", rows, K, macs / 1e6, iters);
    printf("  in2_dot_q6k_f32    %8.3f ms/call  %6.2f GMAC/s\n", tf * 1e3, macs / tf / 1e9);
    printf("  iq_dot_q6_K_q8K    %8.3f ms/call  %6.2f GMAC/s\n", ti * 1e3, macs / ti / 1e9);
    printf("  integer/f32        %8.3fx\n", ti / tf);
    /* ---- Q8_0: 34 bytes per 32 values, so 72 blocks at K=2304 ---- */
    {
        const int nb8 = K / 32;
        const size_t rb8 = (size_t) nb8 * 34;
        uint8_t *W8 = (uint8_t *) malloc(rb8 * (size_t) rows);
        block_q8_K *unused = NULL; (void) unused;
        /* a Q8_0 activation buffer: d + 32 int8 per block, same 34-byte shape */
        uint8_t *y8 = (uint8_t *) malloc(rb8);
        for (size_t i = 0; i < rb8 * (size_t) rows; ++i) W8[i] = (uint8_t) ((i * 53u + 7u) & 0xff);
        for (int b = 0; b < nb8; ++b) { W8[b * 34] = 0x00; W8[b * 34 + 1] = 0x3c; y8[b * 34] = 0x00; y8[b * 34 + 1] = 0x3c; }
        for (int b = 0; b < nb8; ++b) for (int j = 0; j < 32; ++j) y8[b * 34 + 2 + j] = (uint8_t) ((j * 8) - 100);
        double a0 = now();
        for (int it = 0; it < iters; ++it)
            for (int o = 0; o < rows; ++o) out[o] = in2_dot_q8_0_f32(W8 + (size_t) o * rb8, x, K);
        const double t8f = (now() - a0) / (double) iters;
        a0 = now();
        for (int it = 0; it < iters; ++it)
            for (int o = 0; o < rows; ++o) out[o] = wubu_iq_dot_q8_0_q8(W8 + (size_t) o * rb8, nb8, y8);
        const double t8i = (now() - a0) / (double) iters;
        printf("Q8_0 %d rows x %d = %.1f MMAC\n", rows, K, macs / 1e6);
        printf("  in2_dot_q8_0_f32   %8.3f ms/call  %6.2f GMAC/s\n", t8f * 1e3, macs / t8f / 1e9);
        printf("  iq_dot_q8_0_q8     %8.3f ms/call  %6.2f GMAC/s\n", t8i * 1e3, macs / t8i / 1e9);
        printf("  integer/f32        %8.3fx\n", t8i / t8f);
        free(W8); free(y8);
    }
    /* ---- host dequant throughput: decides host-dequant+GEMM vs a fused on-device kernel ---- */
    {
        float *dst = (float *) malloc(sizeof(float) * (size_t) rows * (size_t) K);
        double d0 = now();
        for (int it = 0; it < 5; ++it)
            for (int o = 0; o < rows; ++o)
                gguf_dequantize(W + (size_t) o * rb, 14, nb, dst + (size_t) o * K);
        const double tq = (now() - d0) / 5.0;
        printf("  dequant Q6_K -> f32: %7.3f ms/call  %.2f Gval/s  (%.0f MB f32 written)\n",
               tq * 1e3, macs / tq / 1e9, (double) rows * K * 4 / 1e6);
        printf("  H2D of that %.0f MB at 15.3 GB/s (pageable): %.2f ms  -> pipeline vs CPU dot %.3f ms\n",
               (double) rows * K * 4 / 1e6, (double) rows * K * 4 / 15.3e9 * 1e3, tf * 1e3);
        free(dst);
    }
    (void) out;
    return 0;
}
