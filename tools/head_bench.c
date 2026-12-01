/* head_bench -- time the LM head alone, in ms/call and MAC/s, against its own arithmetic floor.
 *
 * WHY: the CALLSITE CENSUS attributes 28 % of all call time to output.weight and its mean-per-call figure drifts 20 %
 * between runs on this laptop, so it cannot distinguish "the head is slow" from "the box got hot". This bench fixes the
 * input, fixes the number of iterations, and reports the minimum -- the only number that is stable when the CPU is
 * being shared.
 *
 *   head_bench MODEL.gguf [ITERS]
 *
 * Prints, per iteration: ms and MAC/s for the full 201024 x 2304 head. The floor for these weights is ~492 MB of
 * Q8_0 at DRAM speed, so anything within ~2x of that is bandwidth-normal; 20-40x is a bug.
 */
#include "wubu_inkling2.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

int in2_matvec_quant(gguf_ctx *, const wubu_in2_tensor_t *, int64_t, const float *, int, int, float *);
double in2_wall_now(void);

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: %s MODEL.gguf [ITERS]\n", argv[0]); return 2; }
    const int iters = (argc > 2) ? atoi(argv[2]) : 20;

    gguf_ctx *ctx = gguf_open(argv[1]);
    if (!ctx) { fprintf(stderr, "open failed\n"); return 1; }
    wubu_inkling2_cfg_t cfg;
    if (wubu_inkling2_probe(ctx, &cfg) != WUBU_INKLING2_OK) { fprintf(stderr, "probe failed\n"); return 1; }
    wubu_inkling2_model_t *m = calloc(1, sizeof *m);
    if (!m) return 1;
    if (wubu_inkling2_load(ctx, &cfg, m) != WUBU_INKLING2_OK) { fprintf(stderr, "load failed\n"); return 1; }

    const int d = (int)cfg.d_model, V = (int)cfg.vocab_size;
    float *x = calloc((size_t)d, sizeof(float));
    float *y = calloc((size_t)V, sizeof(float));
    if (!x || !y) { fprintf(stderr, "oom\n"); return 1; }
    /* deterministic, non-degenerate activation: an RMS-normed ramp would be a fine stand-in, but a plain ramp keeps
     * the bench free of any dependency on the model's own normalisation and cannot silently all-zero. */
    for (int i = 0; i < d; ++i) x[i] = (float)((i % 97) - 48) / 48.0f;

    /* warmup: first touch faults the pages in, and on a 7.9 GB mmap that is the difference between 900 ms and 20 ms */
    for (int i = 0; i < 2; ++i)
        in2_matvec_quant(ctx, &m->out_w, 0, x, V, d, y);

    /* The engine does not call this once for the whole vocab: the census records the head as 2304>8192, i.e. 25
     * chunked calls of 8192 outputs. If a chunk costs what the whole vocabulary costs, the per-chunk setup is the bug
     * and this loop is the proof. Same function, same weights, same total work -- only the call granularity differs. */
    const double macs = (double)V * (double)d;
    const int chunk = getenv("CHUNK") ? atoi(getenv("CHUNK")) : 0;
    if (chunk > 0) {
        double b2 = 1e30;
        for (int it = 0; it < iters; ++it) {
            const double t0 = in2_wall_now();
            for (int off = 0; off < V; off += chunk) {
                const int nn = (V - off < chunk) ? (V - off) : chunk;
                if (in2_matvec_quant(ctx, &m->out_w, (int64_t)off * d, x, nn, d, y + off) != WUBU_INKLING2_OK) {
                    fprintf(stderr, "chunked matvec failed at off=%d\n", off); return 1;
                }
            }
            const double dt = in2_wall_now() - t0;
            if (dt < b2) b2 = dt;
        }
        const int nch = (V + chunk - 1) / chunk;
        printf("CHUNKED %d calls of %d  best %.2f ms total  %.3f ms/call  %.2f GMAC/s\n",
               nch, chunk, b2 * 1e3, b2 * 1e3 / nch, macs / b2 / 1e9);
        return 0;
    }
    double best = 1e30, sum = 0.0;
    for (int i = 0; i < iters; ++i) {
        const double t0 = in2_wall_now();
        const int rc = in2_matvec_quant(ctx, &m->out_w, 0, x, V, d, y);
        const double dt = in2_wall_now() - t0;
        if (rc != WUBU_INKLING2_OK) { fprintf(stderr, "matvec rc=%d\n", rc); return 1; }
        if (dt < best) best = dt;
        sum += dt;
        printf("  it %2d  %8.2f ms  %6.2f GMAC/s\n", i, dt * 1e3, macs / dt / 1e9);
    }
    const double bytes = (double)V * (double)d * 1.0625;   /* Q8_0: 34 B per 32 values */
    printf("HEAD %d x %d  best %.2f ms  mean %.2f ms  best %.2f GMAC/s  %.0f MB/weight-pass\n",
           V, d, best * 1e3, (sum / iters) * 1e3, macs / best / 1e9, bytes / 1e6);
    /* the floor: what the weight bytes alone cost at a stated sustainable bandwidth */
    printf("FLOOR at 50 GB/s: %.2f ms   -> head is %.1fx the bandwidth floor\n",
           bytes / 50e9 * 1e3, best / (bytes / 50e9));
    return 0;
}
