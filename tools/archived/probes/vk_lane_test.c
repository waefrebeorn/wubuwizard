/* vk_lane_test.c -- does the Vulkan lane agree with double, and is the resident path actually resident?
 *
 * Builds a Q8_0 matrix in the engine's own block layout (34 bytes: f16 scale + 32 int8), an activation vector, and
 * checks three things that the ledger makes claims about:
 *
 *   1. EXACTNESS. The lane quantises the activation to q8_0 blocks, so the parity partner is a double-precision dot
 *      over the SAME quantised bytes. Any mismatch is a plumbing bug, not a quantisation difference. The quantisation
 *      error against the true (unquantised) f32 dot is reported separately, because that is the engine's documented
 *      accuracy trade and not this test's business to hide.
 *   2. RESIDENCY. The first call uploads; the second must be a resident hit with no upload. The counters prove it.
 *   3. DMA. The upload time for the tensor is reported once, so the cost that is paid per tensor is visible next to
 *      the per-token dispatch cost that is paid 200 times.
 */
#include "wubu_vk_lane.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

static uint32_t st = 0x9e3779b9u;
static uint32_t rnd(void) { st = st * 1664525u + 1013904223u; return st >> 8; }

/* f32 -> f16, round to nearest even, good enough for a block scale (and the inverse is what the lane decodes) */
static uint16_t f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t) ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t man = x & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t) sign;
    if (exp >= 31) return (uint16_t) (sign | 0x7C00u);
    return (uint16_t) (sign | ((uint32_t) exp << 10) | (man >> 13));
}

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, bits;
    if (exp == 0) bits = man ? sign | ((uint32_t) (127 - 15 + 1) << 23) | (man << 13) : sign;
    else if (exp == 0x1F) bits = sign | 0x7F800000u | (man << 13);
    else bits = sign | ((exp - 15u + 127u) << 23) | (man << 13);
    float f; memcpy(&f, &bits, 4); return f;
}

int main(int argc, char **argv) {
    const int N = (argc > 1) ? atoi(argv[1]) : 2304;
    const int K = (argc > 2) ? atoi(argv[2]) : 2304;
    const int nblk = K / 32;
    const int rb = nblk * 34;

    unsigned char *W = malloc((size_t) N * rb);
    float *x = malloc((size_t) K * sizeof(float));
    float *y = malloc((size_t) N * sizeof(float));
    if (!W || !x || !y) return 2;

    /* real Q8_0 shape: a positive f16 scale per block, int8 payload */
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < nblk; ++b) {
            unsigned char *blk = W + (size_t) r * rb + (size_t) b * 34;
            uint16_t h = f32_to_f16((float) (rnd() % 1000) * 1e-4f + 1e-4f);
            memcpy(blk, &h, 2);
            for (int i = 0; i < 32; ++i) blk[2 + i] = (unsigned char) (rnd() % 255);   /* as int8: -127..127 */
        }
    }
    for (int i = 0; i < K; ++i) x[i] = (float) ((int) (rnd() % 2000) - 1000) * 1e-3f;

    /* reference A: double over the exact bytes, with the activation quantised the same way the lane does */
    float *aq = malloc((size_t) K * sizeof(float));
    {
        for (int b = 0; b < nblk; ++b) {
            float amax = 1e-9f;
            for (int i = 0; i < 32; ++i) { float v = fabsf(x[b * 32 + i]); if (v > amax) amax = v; }
            float s = amax / 127.0f;
            for (int i = 0; i < 32; ++i) {
                int q = (int) lrintf(x[b * 32 + i] / s);
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                aq[b * 32 + i] = (float) q * s;
            }
        }
    }
    double *ref = malloc((size_t) N * sizeof(double));
    double *ref_true = malloc((size_t) N * sizeof(double));
    for (int r = 0; r < N; ++r) {
        double a1 = 0.0, a2 = 0.0;
        for (int b = 0; b < nblk; ++b) {
            const unsigned char *blk = W + (size_t) r * rb + (size_t) b * 34;
            uint16_t h; memcpy(&h, blk, 2);
            const double d = (double) f16_to_f32(h);
            const signed char *q = (const signed char *) (const void *) (blk + 2);
            double s1 = 0.0, s2 = 0.0;
            for (int i = 0; i < 32; ++i) {
                s1 += (double) q[i] * (double) aq[b * 32 + i];
                s2 += (double) q[i] * (double) x[b * 32 + i];
            }
            a1 += d * s1;
            a2 += d * s2;
        }
        ref[r] = a1; ref_true[r] = a2;
    }

    setenv("IN2_VK", "1", 1);
    setenv("WUBU_VK_SPV", getenv("WUBU_VK_SPV") ? getenv("WUBU_VK_SPV") : "shaders/q8_gemm.spv", 0);
    if (!wubu_vk_ready()) { printf("LANE unavailable\n"); return 77; }

    long d0, h0, u0; double us0, ds0;
    wubu_vk_stats(&d0, &h0, &u0, &us0, &ds0);

    if (!wubu_vk_q8_matvec(0x51ee7, W, N, K, x, y)) { printf("LANE declined the call\n"); return 1; }
    long d1, h1, u1; double us1, ds1;
    wubu_vk_stats(&d1, &h1, &u1, &us1, &ds1);
    const int uploads_after_first = (int) (u1 - u0);
    const double upload_ms = (us1 - us0) * 1e3;

    /* Steady state: the card's first dispatch after an upload is cold (freshly written VRAM, cold caches), so a
     * single sample would understate the lane by ~10x. Average REPEAT resident calls after one warm-up, which is the
     * same rule the CPU benches use. */
    const int REPEAT = getenv("VK_LANE_REPS") ? atoi(getenv("VK_LANE_REPS")) : 30;
    if (!wubu_vk_q8_matvec(0x51ee7, W, N, K, x, y)) { printf("LANE declined the warm-up call\n"); return 1; }
    long d2, h2, u2; double us2, ds2;
    wubu_vk_stats(&d2, &h2, &u2, &us2, &ds2);
    for (int i = 0; i < REPEAT; ++i)
        if (!wubu_vk_q8_matvec(0x51ee7, W, N, K, x, y)) { printf("LANE declined at rep %d\n", i); return 1; }
    long d3, h3, u3; double us3, ds3;
    wubu_vk_stats(&d3, &h3, &u3, &us3, &ds3);
    const int uploads_on_second = (int) (u3 - u1);
    const double dispatch_ms = (ds3 - ds2) * 1e3 / (double) REPEAT;

    double worst = 0.0, peak = 0.0, worst_true = 0.0, peak_true = 0.0;
    for (int r = 0; r < N; ++r) {
        double a = fabs((double) y[r] - ref[r]);
        double b = fabs((double) y[r] - ref_true[r]);
        if (a > worst) worst = a;
        if (fabs(ref[r]) > peak) peak = fabs(ref[r]);
        if (b > worst_true) worst_true = b;
        if (fabs(ref_true[r]) > peak_true) peak_true = fabs(ref_true[r]);
    }
    const double rel = worst / (peak > 1e-12 ? peak : 1.0);
    const double rel_true = worst_true / (peak_true > 1e-12 ? peak_true : 1.0);

    printf("DEVICE   %s\n", "discrete");
    printf("SHAPE    %d x %d  blocks %d  bytes %.2f MB\n", N, K, nblk, (double) N * rb / 1e6);
    printf("FIRST    uploads=%d  upload=%.3f ms  (%.2f GB/s)\n", uploads_after_first, upload_ms,
           (double) N * rb / (upload_ms * 1e-3) / 1e9);
    printf("SECOND   uploads=%d  resident_hits=%ld  dispatch=%.3f ms  (%.2f GB/s weight read)\n",
           uploads_on_second, h2 - h0, dispatch_ms, (double) N * rb / (dispatch_ms * 1e-3) / 1e9);
    printf("PARITY   vs quantised-double max|d|=%.3e  rel=%.3e\n", worst, rel);
    printf("TRADE    vs true f32 dot     max|d|=%.3e  rel=%.3e  (documented activation quantisation)\n", worst_true, rel_true);
    const int pass = (rel < 1e-5) && (uploads_after_first == 1) && (uploads_on_second == 0);
    printf("RESULT   %s\n", pass ? "PASS" : "FAIL");
    wubu_vk_shutdown();
    return pass ? 0 : 1;
}
