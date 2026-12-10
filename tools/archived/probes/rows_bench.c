/* rows_bench -- time wubu_iq_rows(type 8) at the exact shapes the decode path issues, in isolation.
 *
 * WHY: the engine's ty8 fast path reports 80 us of region for a 1024-row Q8_0 projection (2.5 MB) and 98 us
 * per call, where head_bench does the same-sized chunk of the LM head in 53 us. Either the kernel is slower
 * on this shape or the engine is paying ~45 us around it. This bench holds the kernel, the shape and the
 * thread count fixed and reports min/best only -- no model, no engine, no activation quantise.
 *
 *   rows_bench [N_OUT] [N_IN] [THREADS] [ITERS]
 */
#include "wubu_iq2q8.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <omp.h>

void wubu_iq_rows(int ggml_type, const void *w, size_t row_bytes, int n,
                  const void *const *act, int nt, float *const *out, int r0, int r1);

/* the kernel file's timing guards, normally owned by the engine */
int in2_ty_par, in2_ty_depth;
double in2_ty_sec[256]; long in2_ty_calls[256];
double in2_hires_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv)
{
    const int n_out = (argc > 1) ? atoi(argv[1]) : 1024;
    const int n_in  = (argc > 2) ? atoi(argv[2]) : 2304;
    const int nth   = (argc > 3) ? atoi(argv[3]) : 8;
    const int iters = (argc > 4) ? atoi(argv[4]) : 200;
    if (n_in % 32) { fprintf(stderr, "n_in must be a multiple of 32\n"); return 2; }

    /* Q8_0 row: one fp16 scale + 32 int8 per 32 values. 2 + 32 bytes per block. */
    const size_t row_bytes = (size_t)(n_in / 32) * 34u;
    unsigned char *w = aligned_alloc(64, row_bytes * (size_t)n_out);
    float *x = aligned_alloc(64, sizeof(float) * (size_t)n_in);
    float *y = aligned_alloc(64, sizeof(float) * (size_t)n_out);
    in2_q8_0_blk *aq = aligned_alloc(64, sizeof(in2_q8_0_blk) * (size_t)(n_in / 32));
    if (!w || !x || !y || !aq) { fprintf(stderr, "oom\n"); return 1; }

    for (size_t i = 0; i < row_bytes * (size_t)n_out; ++i) w[i] = (unsigned char)(i * 37u + 11u);
    for (int i = 0; i < n_in; ++i) x[i] = (float)((i % 97) - 48) / 48.0f;
    in2_q8_0_quantise(x, n_in / 32, aq);

    const void *act[1] = { aq };
    float *out[1] = { y };
    const double bytes = (double)row_bytes * (double)n_out;
    const double macs  = (double)n_out * (double)n_in;

    /* warmup */
    for (int i = 0; i < 5; ++i)
        #pragma omp parallel for schedule(static) num_threads(nth)
        for (int c = 0; c < nth; ++c) {
            const int r0 = n_out * c / nth, r1 = n_out * (c + 1) / nth;
            if (r1 > r0) wubu_iq_rows(8, w, row_bytes, n_in, act, 1, out, r0, r1);
        }

    double best = 1e30, sum = 0.0, best1 = 1e30;
    /* COLD: stream a buffer larger than L3 between iterations, so the 2.5-7.5 MB weight slab cannot survive in cache.
     * Without this the bench measures L3 (66-76 GB/s) while the engine, which walks 7.9 GB of weights between visits,
     * measures DRAM -- the same hot-vs-cold trap that made moe_bench's first numbers 68 % optimistic. */
    const int cold_mb = getenv("COLD") ? atoi(getenv("COLD")) : 0;
    char *cold = cold_mb > 0 ? malloc((size_t)cold_mb << 20) : NULL;
    if (cold_mb > 0 && !cold) { fprintf(stderr, "cold alloc failed\n"); return 1; }
    /* Evict by READING the cold buffer, not by memsetting it. A 512 MB memset leaves 512 MB of dirty pages whose
     * writeback competes with the timed region and made the first version of this control report 12.9 GB/s where
     * mmapbw proves the same bytes stream at 64-73 GB/s -- i.e. the control was measuring its own dirty page
     * traffic. A read-only sweep evicts the weights without adding writes. */
    volatile uint64_t cold_sink = 0;
    for (int it = 0; it < iters; ++it) {
        if (cold) {
            const uint64_t *cq = (const uint64_t *)cold;
            const size_t cn = ((size_t)cold_mb << 20) / sizeof(uint64_t);
            uint64_t s = 0;
            for (size_t i = 0; i < cn; i += 8) s += cq[i];
            cold_sink += s;
        }
        const double t0 = now();
        #pragma omp parallel for schedule(static) num_threads(nth)
        for (int c = 0; c < nth; ++c) {
            const int r0 = n_out * c / nth, r1 = n_out * (c + 1) / nth;
            if (r1 > r0) wubu_iq_rows(8, w, row_bytes, n_in, act, 1, out, r0, r1);
        }
        const double dt = now() - t0;
        if (dt < best) best = dt;
        sum += dt;
        if (y[it % n_out] == 1e30f) { x[0] += 1e-9f; }
    }
    /* The single-thread control runs in its OWN loop. Interleaving it with the region loop was a bench bug: the control
     * call walks the whole tensor, so the next region iteration found the 2.5-7.5 MB slab in L3 and the region timing
     * measured cache, not memory. Two configurations of the same bench disagreed by 3x because of it. */
    for (int it = 0; it < 5; ++it) {
        if (cold) {
            const uint64_t *cq = (const uint64_t *)cold;
            const size_t cn = ((size_t)cold_mb << 20) / sizeof(uint64_t);
            uint64_t s = 0;
            for (size_t i = 0; i < cn; i += 8) s += cq[i];
            cold_sink += s;
        }
        const double t1 = now();
        wubu_iq_rows(8, w, row_bytes, n_in, act, 1, out, 0, n_out);
        const double d1 = now() - t1;
        if (d1 < best1) best1 = d1;
    }

    printf("rows8 n_out=%-6d n_in=%-5d thr=%d  region best %8.1f us (%.1f GB/s, %.1f GMAC/s, %.0f ns/row)\n",
           n_out, n_in, nth, best * 1e6, bytes / best * 1e-9, macs / best * 1e-9, best * 1e9 / n_out);
    printf("       single-thread whole-tensor     %8.1f us (%.1f GB/s) -> %s\n",
           best1 * 1e6, bytes / best1 * 1e-9,
           (best1 / best) > 1.5 ? "region is parallel" : "REGION IS NOT PARALLEL");
    return 0;
}
