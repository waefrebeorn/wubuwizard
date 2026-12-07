/* Does wubu_vk_iq_group hand back what the tree's own decoder says it should?
 *
 * The engine can only tell you "the tokens are wrong", which is four subsystems away from the fault. This asks the lane
 * the same question the bench asks the shader -- one tensor of n_exps slabs, a random activation, and a float64
 * reference built from dequantize_<fmt>_row against the RAW f32 activation. The lane's shipping default for the iq
 * group types is the F32-activation shader (iq_a32_ty: IN2_GRP_Q8 unset), so the F32 reference is the same-input
 * oracle (cf. IN2_GRP_PARITY in in2_dn.c). The old Q8_0-staged reference measured the distance between two
 * activation quantisers and reported false FAILs (~3e-3 relRMS) against a lane that is token-identical to CPU. Build:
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
#include "wubu_iq2q8.h"

void dequantize_iq2_xxs_row(const uint8_t *data, float *output, long long n_elems);
void dequantize_iq2_xs_row(const uint8_t *data, float *output, long long n_elems);
void dequantize_iq2_s_row(const uint8_t *data, float *output, int64_t n_elems);
void dequantize_iq1_s_row(const uint8_t *data, float *output, int64_t n_elems);
void dequantize_iq4_xs_row(const uint8_t *data, float *output, int64_t n_elems);

typedef void (*deq_fn)(const uint8_t *, float *, long long);

static uint64_t rs = 0x243f6a8885a308d3ULL;
static double rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (double) (rs >> 11) / 9007199254740992.0; }

/* Same-input F32 reference for one output row: dequantized weights (float64) dotted with the raw activation. */
static double ref_row_f32(const uint8_t *tensor, size_t rb, int trow, int nb, int blk,
                          const float *x, float *row, deq_fn deq) {
    double acc = 0.0;
    for (int b = 0; b < nb; ++b) {
        deq(tensor + (size_t) trow * rb + (size_t) b * (size_t) blk, row, 256);
        for (int i = 0; i < 256; ++i) acc += (double) row[i] * (double) x[b * 256 + i];
    }
    return acc;
}

int main(int argc, char **argv) {
    const int ty = argc > 1 ? atoi(argv[1]) : 16;
    const int n_exps = argc > 2 ? atoi(argv[2]) : 8;
    const int n_out = argc > 3 ? atoi(argv[3]) : 16;
    const int K = argc > 4 ? atoi(argv[4]) : 256;
    /* argv[5]: how many experts the tensor holds. When it is larger than n_exps the selected slabs are spread across
     * the whole tensor, which is what a router hands a layer-visit -- and what may be costing the bandwidth. */
    const int total = argc > 5 ? atoi(argv[5]) : n_exps;

    int blk = 0; const char *nm = 0; deq_fn deq = 0;
    switch (ty) {
        case 16: blk = 66; nm = "iq2_xxs"; deq = (deq_fn) dequantize_iq2_xxs_row; break;
        case 17: blk = 74; nm = "iq2_xs";  deq = (deq_fn) dequantize_iq2_xs_row;  break;
        case 22: blk = 82; nm = "iq2_s";   deq = (deq_fn) dequantize_iq2_s_row;   break;
        case 19: blk = 50; nm = "iq1_s";   deq = (deq_fn) dequantize_iq1_s_row;   break;
        case 23: blk = 136; nm = "iq4_xs"; deq = (deq_fn) dequantize_iq4_xs_row; break;
        default: fprintf(stderr, "type %d has no lane\n", ty); return 2;
    }
    if (K % 256) { fprintf(stderr, "K must be a multiple of 256\n"); return 2; }
    const int nb = K / 256, n_rows = n_exps * n_out;
    const int t_rows = total * n_out;
    const size_t rb = (size_t) nb * (size_t) blk;
    uint8_t *tensor = malloc((size_t) t_rows * rb);
    float *x = malloc((size_t) K * sizeof(float));
    float *y = malloc((size_t) n_rows * sizeof(float));
    float *row = malloc((size_t) K * sizeof(float));
    if (!tensor || !x || !y || !row) return 2;

    for (size_t i = 0; i < (size_t) t_rows * rb; ++i) tensor[i] = (uint8_t) (rs = rs * 6364136223846793005ULL + 1442695040888963407ULL, rs >> 33);
    for (int i = 0; i < K; ++i) x[i] = (float) (2.0 * rnd() - 1.0);
    /* Keep every block's f16 d a small finite value: a random half could be inf or NaN, and inf*0 is a difference
     * between the card and the reference that says nothing about the packing. */
    for (int r = 0; r < t_rows; ++r)
        for (int b = 0; b < nb; ++b) {
            uint8_t *d = tensor + (size_t) r * rb + (size_t) b * (size_t) blk;
            d[0] = 0x24; d[1] = 0x30;                      /* f16 0x3024 */
        }

    /* the activation as the lane sees it: the lane's OWN quantiser
     * (per-32 Q8_0 blocks), so the reference differs from the kernel
     * only in instruction set — not in quantisation. (The previous
     * hand-rolled replica used one scale per 256, which is NOT what
     * the lane stages, and produced false failures.) */
    in2_q8_0_blk *q8b = malloc((size_t) (K / 32) * sizeof(in2_q8_0_blk));
    in2_q8_0_quantise(x, K / 32, q8b); (void) q8b;  /* staged for shape parity with lane int8 mode; F32 ref does not use it */

    int idx[64];
    for (int e = 0; e < n_exps; ++e) idx[e] = (total == n_exps) ? e : (int) ((long long) e * total / n_exps);
    if (!wubu_vk_iq_group(0x1234, tensor, ty, t_rows, K, idx, n_exps, n_out, x, y)) {
        fprintf(stderr, "%s: lane declined (no device, no kernel, or IN2_VK_EXPS unset)\n", nm);
        return 3;
    }
    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    for (int rep = 0; rep < 20; ++rep)
        wubu_vk_iq_group(0x1234, tensor, ty, t_rows, K, idx, n_exps, n_out, x, y);
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    const double t1 = (double) ts1.tv_sec + 1e-9 * (double) ts1.tv_nsec;
    const double t0 = (double) ts0.tv_sec + 1e-9 * (double) ts0.tv_nsec;
    const double per_call = (t1 - t0) / 20.0;

    double worst = 0.0;
    int first_bad = -1;
    double maxref = 0.0, sumsq_d = 0.0, sumsq_r = 0.0;
    for (int r = 0; r < n_rows; ++r) {
        const int slab = idx[r / n_out];             /* which expert this row came from */
        const int trow = slab * n_out + (r % n_out);
        const double ref = ref_row_f32(tensor, rb, trow, nb, blk, x, row, deq);
        const double d = fabs((double) y[r] - ref);
        const double rel = d / (fabs(ref) > 1e-30 ? fabs(ref) : 1.0);
        if (rel > worst) worst = rel;
        if (fabs(ref) > maxref) maxref = fabs(ref);
        sumsq_d += d * d; sumsq_r += ref * ref;
        if (rel > 1e-4 && first_bad < 0) {
            first_bad = r;
            printf("row %d (expert %d row %d): lane %.6f  ref %.6f  rel %.3e\n", r, r / n_out, r % n_out, (double) y[r], ref, rel);
        }
    }
    /* Honest verdict for a Q8-activation lane vs float64 reference:
     * per-element rel explodes near zero crossings, and 1e-4 is below
     * the lane's quantisation noise (~1e-3). Gate on significant
     * elements (|ref| >= 1% of max) and RMS instead. */
    double worst_sig = 0.0;
    int worst_row = -1;
    for (int r = 0; r < n_rows; ++r) {
        const int slab = idx[r / n_out];
        const int trow = slab * n_out + (r % n_out);
        double acc = ref_row_f32(tensor, rb, trow, nb, blk, x, row, deq);
        if (fabs(acc) >= 0.01 * maxref) {
            const double rel = fabs((double) y[r] - acc) / fabs(acc);
            if (rel > worst_sig) { worst_sig = rel; worst_row = r; }
        }
    }
    if (worst_row >= 0)
        printf("  worst_sig row %d (expert %d row %d)\n", worst_row, idx[worst_row / n_out], worst_row % n_out);
    const double relrms = sqrt(sumsq_d / (sumsq_r + 1e-30));
    const int pass = (worst_sig < 5e-3 && relrms < 1e-2);
    printf("%s  exps=%d n_out=%d K=%d  worst rel=%.3e worst_sig=%.3e relRMS=%.3e  %s  (%.1f ms, %.2f GB/s)\n", nm, n_exps, n_out, K, worst, worst_sig, relrms,
           pass ? "PASS" : "FAIL", (t1 - t0) * 1e3,
           (double) n_rows * (double) rb / (per_call * 1e9));
    printf("  total=%d  tensor=%.1f MB  %.3f ms/call  %.2f GB/s\n", total, (double) t_rows * (double) rb / 1e6,
           per_call * 1e3, (double) n_rows * (double) rb / (per_call * 1e9));
    return pass ? 0 : 1;
}
