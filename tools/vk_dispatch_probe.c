/* vk_dispatch_probe -- fit t = a + b*N for the Vulkan lane's dispatch cost.
 *
 * Every earlier estimate of this lane's fixed overhead was INFERRED (wall time minus the kernel time the engine
 * happened to report). None was fitted, and the engine's dispatch counter excludes the waits. This probe calls one
 * fixed matvec N times on an already-resident slab and solves a least-squares line through (N, t), so the intercept `a`
 * (per-call fixed cost: submit + fence + cache lookup) and the slope `b` (marginal dispatch cost) are measured
 * constants rather than guesses.
 *
 * The question it answers decides the whole GPU strategy for prefill: if `a` is milliseconds, no kernel work can make
 * the lane competitive for the CPU path's 26 s; if `a` is tens of microseconds, the earlier "dispatch-bound" reading
 * was wrong and the lane deserves to be pushed.
 *
 * Exit 77 when the lane declines (honest-gate convention: not run, not passed).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include "wubu_vk_lane.h"

#define N_ROWS 64
#define N_IN   2048
#define NB     (N_IN / 32)


/* Multi-position entries live in wubu_vk_lane.c but not in the public header. Declared here so the probe can price the
 * one question that matters for prefill: does putting a GROUP behind one dispatch actually beat one dispatch per token? */
extern int wubu_vk_matvec_multi(int64_t tensor_id, const void *rows, int ty, int n_rows, int n_in,
                                const float *X, int nn, float *Y);

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double) t.tv_sec + 1e-9 * (double) t.tv_nsec;
}

int main(void)
{
    if (!wubu_vk_ready()) { printf("vk_dispatch_probe: lane unavailable (skip)\n"); return 77; }

    const size_t rb = (size_t) NB * 34;              /* Q8_0: f16 scale + 32 int8 per 32 values */
    uint8_t *slab = (uint8_t *) malloc(rb * (size_t) N_ROWS);
    float *x = (float *) malloc(sizeof(float) * (size_t) N_IN);
    float *y = (float *) malloc(sizeof(float) * (size_t) N_ROWS);
    if (!slab || !x || !y) { free(slab); free(x); free(y); return 2; }

    for (int r = 0; r < N_ROWS; ++r)
        for (int b = 0; b < NB; ++b) {
            uint8_t *blk = slab + (size_t) r * rb + (size_t) b * 34;
            _Float16 d = (_Float16) 0.01f;
            memcpy(blk, &d, 2);
            int8_t *q = (int8_t *) (void *) (blk + 2);
            for (int i = 0; i < 32; ++i) q[i] = (int8_t) (((i * 37 + b * 11 + r) % 255) - 127);
        }
    for (int i = 0; i < N_IN; ++i) x[i] = (float) ((i % 17) - 8) * 0.03125f;

    /* One call is also the upload: tensor_id is constant afterwards, so every later call should be resident. */
    if (!wubu_vk_matvec(1, slab, 8, N_ROWS, N_IN, x, y)) {
        printf("vk_dispatch_probe: lane declined Q8_0 (skip)\n");
        free(slab); free(x); free(y);
        return 77;
    }
    const float y_sanity = y[0];

    static const int Ns[] = { 1, 8, 64, 256, 1024 };
    const int m = (int) (sizeof(Ns) / sizeof(Ns[0]));
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    printf("%-6s %-12s %-14s %-12s\n", "N", "total_s", "per_call_us", "G_mac_s");
    for (int i = 0; i < m; ++i) {
        const int n = Ns[i];
        double best = 1e30;
        for (int rep = 0; rep < 3; ++rep) {          /* best of 3: the box is shared and noisy */
            const double t0 = now_s();
            for (int k = 0; k < n; ++k) wubu_vk_matvec(1, slab, 8, N_ROWS, N_IN, x, y);
            const double t = now_s() - t0;
            if (t < best) best = t;
        }
        const double macs = (double) n * (double) N_ROWS * (double) N_IN;
        printf("%-6d %-12.6f %-14.1f %-12.1f\n", n, best, best * 1e6 / (double) n, macs / best / 1e9);
        sx += (double) n; sy += best; sxx += (double) n * (double) n; sxy += (double) n * best;
    }
    const double den = (double) m * sxx - sx * sx;
    const double b = den != 0.0 ? ((double) m * sxy - sx * sy) / den : 0.0;
    const double a = ((double) m > 0.0) ? (sy - b * sx) / (double) m : 0.0;
    printf("\nFIT  t = a + b*N   a = %.1f us (fixed per call)   b = %.1f us (marginal per dispatch)\n",
           a * 1e6, b * 1e6);
    printf("fitted per-call at N=4620 (a prefill's dispatch count): %.2f s\n", a + b * 4620.0);
    printf("y[0]=%.6f (finite=%d)\n", (double) y_sanity, isfinite((double) y_sanity) ? 1 : 0);

    /* Rows sweep: the same kernel with more work per dispatch. Throughput per dispatch is what decides whether the
     * lane can carry prefill -- 23 us of fixed cost needs >= 1 GMAC behind it to look like a GPU instead of a bus. */
    {
        static const int rows[] = { 64, 256, 1024, 4096 };
        printf("\n%-6s %-12s %-14s %-10s\n", "rows", "total_s", "per_call_us", "G_mac_s");
        for (int ri = 0; ri < 4; ++ri) {
            const int nr = rows[ri];
            uint8_t *big = (uint8_t *) malloc(rb * (size_t) nr);
            float *yb = (float *) malloc(sizeof(float) * (size_t) nr);
            if (!big || !yb) { free(big); free(yb); continue; }
            memcpy(big, slab, rb * (size_t) (nr < N_ROWS ? nr : N_ROWS));
            for (int r = N_ROWS; r < nr; ++r) memcpy(big + (size_t) r * rb, slab + (size_t) (r % N_ROWS) * rb, rb);
            wubu_vk_matvec(2 + ri, big, 8, nr, N_IN, x, yb);     /* upload once, outside the timing */
            const int n = 16;
            double best = 1e30;
            for (int rep = 0; rep < 3; ++rep) {
                const double t0 = now_s();
                for (int k = 0; k < n; ++k) wubu_vk_matvec(2 + ri, big, 8, nr, N_IN, x, yb);
                const double t = now_s() - t0;
                if (t < best) best = t;
            }
            printf("%-6d %-12.6f %-14.1f %-10.1f\n", nr, best, best * 1e6 / (double) n,
                   (double) n * (double) nr * (double) N_IN / best / 1e9);
            free(big); free(yb);
        }
    }
    /* OCCUPANCY TEST: the same multi-position entry at a row count big enough to fill the device. If throughput at
     * 2048 rows x 8 tokens approaches the 4096-row single-token rate (~130 GMAC/s), the limit is threads in flight --
     * i.e. rows per dispatch -- and NOT the activation re-read the previous entry inferred. */
    {
        const int nr = 2048;
        uint8_t *big = (uint8_t *) malloc(rb * (size_t) nr);
        for (int r = 0; r < nr; ++r) memcpy(big + (size_t) r * rb, slab + (size_t) (r % N_ROWS) * rb, rb);
        static const int tt[] = { 8, 16, 32 };
        printf("\n%-6s %-4s %-12s %-14s %-11s\n", "rows", "nn", "total_s", "per_call_us", "G_mac_s");
        for (int i = 0; i < 3; ++i) {
            const int nn = tt[i];
            float *Xb = (float *) malloc(sizeof(float) * (size_t) nn * (size_t) N_IN);
            float *Yb = (float *) malloc(sizeof(float) * (size_t) nn * (size_t) nr);
            for (int t = 0; t < nn; ++t)
                for (int j = 0; j < N_IN; ++j) Xb[(size_t) t * N_IN + j] = x[j] * (float) ((t % 5) + 1) * 0.25f;
            if (wubu_vk_matvec_multi(200 + i, big, 8, nr, N_IN, Xb, nn, Yb)) {
                const int reps = 8; double best = 1e30;
                for (int rep = 0; rep < 3; ++rep) {
                    const double t0 = now_s();
                    for (int k = 0; k < reps; ++k) wubu_vk_matvec_multi(200 + i, big, 8, nr, N_IN, Xb, nn, Yb);
                    const double t = now_s() - t0; if (t < best) best = t;
                }
                const double macs = (double) reps * (double) nn * (double) nr * (double) N_IN;
                printf("%-6d %-4d %-12.6f %-14.1f %-11.1f\n", nr, nn, best, best * 1e6 / (double) reps, macs / best / 1e9);
            } else printf("%-6d %-4d declined\n", nr, nn);
            free(Xb); free(Yb);
        }
        free(big);
    }
    /* Multi-position: one submission, nn activations against the same resident slab. G MAC/s shows whether a group turns
     * the lane compute-bound; G B/s shows whether it is simply reading the slab once per group instead of once per token. */
    {
        static const int nns[] = { 1, 4, 8, 16, 31, 48 };
        printf("\n%-4s %-12s %-14s %-11s %-9s\n", "nn", "total_s", "per_call_us", "G_mac_s", "G_bytes_s");
        for (int i = 0; i < 6; ++i) {
            const int nn = nns[i];
            float *Xb = (float *) malloc(sizeof(float) * (size_t) nn * (size_t) N_IN);
            float *Yb = (float *) malloc(sizeof(float) * (size_t) nn * (size_t) N_ROWS);
            if (!Xb || !Yb) { free(Xb); free(Yb); continue; }
            for (int t = 0; t < nn; ++t)
                for (int j = 0; j < N_IN; ++j) Xb[(size_t) t * N_IN + j] = x[j] * (float) ((t % 5) + 1) * 0.25f;
            if (!wubu_vk_matvec_multi(99, slab, 8, N_ROWS, N_IN, Xb, nn, Yb)) {
                printf("%-4d declined\n", nn); free(Xb); free(Yb); continue;
            }
            const int reps = 16;
            double best = 1e30;
            for (int rep = 0; rep < 3; ++rep) {
                const double t0 = now_s();
                for (int k = 0; k < reps; ++k) wubu_vk_matvec_multi(99, slab, 8, N_ROWS, N_IN, Xb, nn, Yb);
                const double t = now_s() - t0;
                if (t < best) best = t;
            }
            const double macs = (double) reps * (double) nn * (double) N_ROWS * (double) N_IN;
            const double bytes = (double) reps * (double) N_ROWS * (double) N_IN * 1.0625;  /* slab read once per call */
            printf("%-4d %-12.6f %-14.1f %-11.1f %-9.1f\n", nn, best, best * 1e6 / (double) reps,
                   macs / best / 1e9, bytes / best / 1e9);
            free(Xb); free(Yb);
        }
    }
    long d = 0, h = 0, u = 0; double us = 0.0, ds = 0.0;
    wubu_vk_stats(&d, &h, &u, &us, &ds);
    printf("stats dispatches=%ld resident_hits=%ld uploads=%ld upload=%.3fs dispatch_time=%.3fs\n", d, h, u, us, ds);
    wubu_vk_shutdown();
    free(slab); free(x); free(y);
    return 0;
}
