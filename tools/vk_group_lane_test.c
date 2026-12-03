/* Does wubu_vk_iq_group hand back what the tree's own decoder says it should?
 *
 * The engine can only tell you "the tokens are wrong", which is four subsystems away from the fault. This asks the lane
 * the same question the bench asks the shader -- one tensor of n_exps slabs, a random activation through the same q8
 * quantisation the lane uses, and a float64 reference built from dequantize_<fmt>_row. Build:
 *
 *   gcc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -Iinclude tools/vk_group_lane_test.c src/wubu_vk_lane.c \
 *       src/gguf_reader.c src/quantized_dot_generic.c src/wubu_wall.c src/wubu_dequant_fp4.c src/dequant_iq2_xxs.c \
 *       -lvulkan -lm -o vk_group_lane_test
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#include "wubu_vk_lane.h"

void dequantize_iq2_xxs_row(const uint8_t *data, float *output, long long n_elems);
void dequantize_iq2_xs_row(const uint8_t *data, float *output, long long n_elems);
void dequantize_iq2_s_row(const uint8_t *data, float *output, int64_t n_elems);
void dequantize_iq1_s_row(const uint8_t *data, float *output, int64_t n_elems);

typedef void (*deq_fn)(const uint8_t *, float *, long long);

static uint64_t rs = 0x243f6a8885a308d3ULL;
static double rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (double) (rs >> 11) / 9007199254740992.0; }

int main(int argc, char **argv) {
    const int ty = argc > 1 ? atoi(argv[1]) : 16;
    const int n_exps = argc > 2 ? atoi(argv[2]) : 8;
    const int n_out = argc > 3 ? atoi(argv[3]) : 16;
    const int K = argc > 4 ? atoi(argv[4]) : 256;

    int blk = 0; const char *nm = 0; deq_fn deq = 0;
    switch (ty) {
        case 16: blk = 66; nm = "iq2_xxs"; deq = (deq_fn) dequantize_iq2_xxs_row; break;
        case 17: blk = 74; nm = "iq2_xs";  deq = (deq_fn) dequantize_iq2_xs_row;  break;
        case 22: blk = 82; nm = "iq2_s";   deq = (deq_fn) dequantize_iq2_s_row;   break;
        case 19: blk = 50; nm = "iq1_s";   deq = (deq_fn) dequantize_iq1_s_row;   break;
        default: fprintf(stderr, "type %d has no lane\n", ty); return 2;
    }
    if (K % 256) { fprintf(stderr, "K must be a multiple of 256\n"); return 2; }
    const int nb = K / 256, n_rows = n_exps * n_out;
    const size_t rb = (size_t) nb * (size_t) blk;
    uint8_t *tensor = malloc((size_t) n_rows * rb);
    float *x = malloc((size_t) K * sizeof(float));
    float *y = malloc((size_t) n_rows * sizeof(float));
    float *row = malloc((size_t) K * sizeof(float));
    if (!tensor || !x || !y || !row) return 2;

    for (size_t i = 0; i < (size_t) n_rows * rb; ++i) tensor[i] = (uint8_t) (rs = rs * 6364136223846793005ULL + 1442695040888963407ULL, rs >> 33);
    for (int i = 0; i < K; ++i) x[i] = (float) (2.0 * rnd() - 1.0);
    /* Keep every block's f16 d a small finite value: a random half could be inf or NaN, and inf*0 is a difference
     * between the card and the reference that says nothing about the packing. */
    for (int r = 0; r < n_rows; ++r)
        for (int b = 0; b < nb; ++b) {
            uint8_t *d = tensor + (size_t) r * rb + (size_t) b * (size_t) blk;
            d[0] = 0x24; d[1] = 0x30;                      /* f16 0x3024 */
        }

    /* the activation as the lane sees it: 32 values per block, one f32 scale each, int8 payload */
    int8_t *aq = malloc((size_t) K);
    float *asc = malloc((size_t) (K / 32) * sizeof(float));
    for (int b = 0; b < K / 32; ++b) {
        float amax = 1e-9f;
        for (int i = 0; i < 32; ++i) { float v = fabsf(x[b * 32 + i]); if (v > amax) amax = v; }
        const float inv = 127.0f / amax;
        asc[b] = amax / 127.0f;
        for (int i = 0; i < 32; ++i) {
            int v = (int) lrintf(x[b * 32 + i] * inv);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            aq[b * 32 + i] = (int8_t) v;
        }
    }

    int idx[64];
    for (int e = 0; e < n_exps; ++e) idx[e] = e;
    const double t0 = (double) clock() / CLOCKS_PER_SEC;
    if (!wubu_vk_iq_group(0x1234, tensor, ty, n_rows, K, idx, n_exps, n_out, x, y)) {
        fprintf(stderr, "%s: lane declined (no device, no kernel, or IN2_VK_EXPS unset)\n", nm);
        return 3;
    }
    const double t1 = (double) clock() / CLOCKS_PER_SEC;

    double worst = 0.0;
    int first_bad = -1;
    for (int r = 0; r < n_rows; ++r) {
        double acc = 0.0;
        for (int b = 0; b < nb; ++b) {
            deq(tensor + (size_t) r * rb + (size_t) b * (size_t) blk, row, 256);   /* one 256-block, not the row */
            /* the reference sums the whole row in one go; per-block scales are per-32 so do it per 32 */
            (void) 0;
            for (int g = 0; g < 256 / 32; ++g) {
                const int base = b * 256 + g * 32;
                double s = 0.0;
                for (int i = 0; i < 32; ++i) s += (double) row[g * 32 + i] * (double) aq[base + i];   /* row holds one block */
                acc += s * (double) asc[base / 32];
            }
        }
        const double ref = acc;
        const double d = fabs((double) y[r] - ref);
        const double rel = d / (fabs(ref) > 1e-30 ? fabs(ref) : 1.0);
        if (rel > worst) worst = rel;
        if (rel > 1e-4 && first_bad < 0) {
            first_bad = r;
            printf("row %d (expert %d row %d): lane %.6f  ref %.6f  rel %.3e\n", r, r / n_out, r % n_out, (double) y[r], ref, rel);
        }
    }
    printf("%s  exps=%d n_out=%d K=%d  worst rel=%.3e  %s  (%.1f ms, %.2f GB/s)\n", nm, n_exps, n_out, K, worst,
           worst < 1e-4 ? "PASS" : "FAIL", (t1 - t0) * 1e3,
           (double) n_rows * (double) rb / ((t1 - t0) * 1e9));
    return worst < 1e-4 ? 0 : 1;
}
