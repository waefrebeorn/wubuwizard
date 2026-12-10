/* tools/iq2_gemv_bw.c -- the fused IQ2 GEMV measured ALONE: no engine, no model, no KV, no scheduler.
 *
 * The engine reports the group call at 15 ms/token, which could be kernel time or copy/sync overhead. This harness
 * calls the same entry with the same shapes (8 experts, n_out 2304, K 2304 = 9 blocks) on synthetic weights and an
 * already-quantised activation, so the only thing inside the timer is the kernel and its copies.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>

extern int wubu_cuda_resident_iq2_group_q8k_fused(int n, const long long *idents, const void *const *ws,
                                                  const unsigned long long *wbytes, const void *q8k_blocks,
                                                  int K, float *const *ys, int n_out) __attribute__((weak));

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec; }

int main(int argc, char **argv)
{
    if (!wubu_cuda_resident_iq2_group_q8k_fused) { fprintf(stderr, "no fused entry linked\n"); return 77; }
    const int n = 8, N = 2304, K = 2304, nbk = K / 256, reps = argc > 1 ? atoi(argv[1]) : 24;
    /* NSLAB: how many DISTINCT expert slabs exist in the working set. The engine keeps 192 (24 layers x 8) resident, so
     * the card reads 262 MB a token and nothing survives in cache between tokens. A harness that rotates freshly-built
     * slabs reproduces that; a harness with 8 slabs measures L2, not VRAM. */
    const int ns = argc > 2 ? atoi(argv[2]) : 8;
    const size_t rb = (size_t)nbk * 66, wb = (size_t)N * rb;

    unsigned char **w = (unsigned char **)malloc(sizeof(void *) * (size_t)n);
    const void *ws[8]; unsigned long long wbs[8]; long long ids[8]; float **ys = (float **)malloc(sizeof(void *) * (size_t)n);
    unsigned char **all = (unsigned char **)malloc(sizeof(void *) * (size_t)ns);
    for (int i = 0; i < ns; ++i) {
        all[i] = (unsigned char *)malloc(wb);
        for (size_t b = 0; b < wb; ++b) all[i][b] = (unsigned char)((b * 31 + i * 17) & 0xff);
    }
    for (int i = 0; i < n; ++i) {
        ys[i] = (float *)malloc(sizeof(float) * (size_t)N);
        w[i] = all[i % ns]; ws[i] = all[i % ns]; wbs[i] = wb; ids[i] = 0x9000 + (i % ns);
    }
    /* q8_K blocks: 292 bytes each, d at 0, qs at 4. */
    unsigned char *q8 = (unsigned char *)calloc((size_t)nbk, 292);
    for (int b = 0; b < nbk; ++b) {
        const float d = 0.01f;
        memcpy(q8 + (size_t)b * 292, &d, sizeof(float));
        for (int i = 0; i < 256; ++i) q8[(size_t)b * 292 + 4 + i] = (unsigned char)((i * 7 + b) & 0xff);
    }

    /* Upload every slab once (the engine pays this on the first token), then rotate through the whole set per rep, which
     * is what a token does: 24 layers, each a different 8 of the 192 resident slabs. */
    for (int i = 0; i < ns; i += n) {
        for (int k = 0; k < n && i + k < ns; ++k) {
            w[k] = all[i + k]; ws[k] = all[i + k]; ids[k] = 0x9000 + (i + k);
        }
        if (wubu_cuda_resident_iq2_group_q8k_fused(n, ids, ws, wbs, q8, K, ys, N) != 0) { fprintf(stderr, "warm failed\n"); return 3; }
    }

    const double t0 = now();
    int calls = 0;
    for (int r = 0; r < reps; ++r)
        for (int base = 0; base + n <= ns; base += n) {
            for (int k = 0; k < n; ++k) { ws[k] = all[base + k]; ids[k] = 0x9000 + (base + k); }
            if (wubu_cuda_resident_iq2_group_q8k_fused(n, ids, ws, wbs, q8, K, ys, N) != 0) { fprintf(stderr, "call failed\n"); return 3; }
            ++calls;
        }
    const double dt = (now() - t0) / (double)calls;

    const double bytes = (double)wb * (double)n;              /* weight bytes read per layer */
    const double macs = (double)n * (double)N * (double)K;
    printf("fused: %.3f ms per layer  %.1f GB/s  %.1f GFLOPS  (%.1f MB, %.1f MMAC)\n",
           dt * 1e3, bytes / dt / 1e9, 2.0 * macs / dt / 1e9, bytes / 1e6, macs / 1e6);
    printf("per token (24 layers): %.1f ms\n", dt * 24e3);
    return 0;
}
