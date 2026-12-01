/* down_bench.c -- the DOWN projection, measured the way moe_bench measured gate_up.
 *
 * WHY: gate_up was shown to be 9.1x above its memory floor, i.e. compute-bound, which is what made a GPU
 * lane worth considering for it. `dn` is 0.45 s of a ~2.2 s token -- the second largest MoE cost -- and it
 * is types 40/42, which the resident lane cannot speak. Before any work on it, the same question has to be
 * answered: is it anywhere near the memory floor, or is it compute-bound too?
 *
 * Floor = bytes_read / 50 GB/s (a deliberately generous CPU DRAM figure for this box). The ratio
 * measured/floor is what says whether there is headroom to chase and where it is.
 *
 * usage: OMP_NUM_THREADS=8 ./down_bench <model.gguf> [layer] [iters]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>

#include "gguf_reader.h"
#include "wubu_inkling2.h"

extern int in2_matvec_quant_nt(gguf_ctx *, const wubu_in2_tensor_t *, int64_t, const float *,
                               int, int, int, float *);

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv)
{
    const char *path = argc > 1 ? argv[1] : "/home/wubu/models/inkling-2-mini/Inkling-2-Mini-UD-IQ2_XXS.gguf";
    const int layer = argc > 2 ? atoi(argv[2]) : 12;
    const int iters = argc > 3 ? atoi(argv[3]) : 20;

    gguf_ctx *ctx = gguf_open(path);
    if (!ctx) { fprintf(stderr, "open failed\n"); return 1; }
    wubu_inkling2_cfg_t cfg;
    if (wubu_inkling2_probe(ctx, &cfg) != WUBU_INKLING2_OK) { fprintf(stderr, "probe failed\n"); return 1; }
    wubu_inkling2_model_t *m = calloc(1, sizeof *m);
    if (!m || wubu_inkling2_load(ctx, &cfg, m) != WUBU_INKLING2_OK) { fprintf(stderr, "load failed\n"); return 1; }

    wubu_in2_tensor_t *t = &m->layer[layer].down;
    if (!t->info) { fprintf(stderr, "layer %d has no down tensor\n", layer); return 1; }

    const int nin = (int)cfg.d_ff_expert;      /* down reads the activation the experts produced */
    const int nout = (int)cfg.d_model;
    const int used = (int)cfg.n_expert_used;
    const int ty = t->info->ggml_type;
    if (t->info->dims[0] != nin || t->info->dims[1] != nout) {
        fprintf(stderr, "shape mismatch: dims=[%lld,%lld] expected [%d,%d]\n",
                (long long)t->info->dims[0], (long long)t->info->dims[1], nin, nout);
        return 1;
    }

    const char *need = "wubu_inkling2_map_ptr";
    const unsigned char *base = wubu_inkling2_map_ptr(ctx, t);
    if (!base) { (void)need; fprintf(stderr, "map_ptr NULL\n"); return 77; }

    /* row bytes come from the reader, never from a hand-written block size: that is how the two-copies bug
     * in the tiling work started. */
    extern int64_t gguf_raw_size(int, int64_t);
    const int64_t rbytes = gguf_raw_size(ty, nin);
    const int64_t per_expert = (int64_t)nout * rbytes;

    float *x = calloc((size_t)nin, sizeof(float)), *y = calloc((size_t)nout, sizeof(float));
    if (!x || !y) return 1;
    for (int i = 0; i < nin; ++i) x[i] = (float)((i % 97) - 48) / 48.0f;

    printf("layer %d  down  type %d  %dx%d  row %lld B  per expert %.2f MB  experts %d\n",
           layer, ty, nout, nin, (long long)rbytes, (double)per_expert / 1e6, used);

    double best = 1e30;
    printf("%6s %10s\n", "expert", "ms");
    for (int e = 0; e < used; ++e) {
        const int64_t elem = (int64_t)e * nout * nin;
        double b = 1e30;
        for (int it = 0; it < iters; ++it) {
            const double a = now_s();
            if (in2_matvec_quant_nt(ctx, t, elem, x, 1, nout, nin, y) != WUBU_INKLING2_OK) {
                fprintf(stderr, "rc != OK at expert %d\n", e);
                return 1;
            }
            const double dt = now_s() - a;
            if (dt < b) b = dt;
        }
        if (b < best) best = b;
        printf("%6d %10.3f\n", e, b * 1e3);
    }

    /* one expert is the unit the engine schedules; the group is what a token actually pays */
    const double macs_one = (double)nout * (double)nin;
    const double gmac = macs_one / best / 1e9;
    const double gbs = (double)per_expert / 1e9 / best;
    const double floor_s = (double)per_expert / 50e9;
    printf("\nbest expert: %.3f ms  %.1f GMAC/s  %.1f GB/s   floor@50GB/s %.3f ms  -> %.1fx above floor\n",
           best * 1e3, gmac, gbs, floor_s * 1e3, best / floor_s);
    printf("group of %d sequential: %.3f ms   (per token per layer)\n", used, best * used * 1e3);
    return 0;
}
