/* proj_bench.c -- the DENSE projections measured against their own memory floor.
 *
 * WHY: the MoE front closed at 67.8 ms of a 275 ms token, so ~207 ms lives elsewhere and the phase profile
 * puts most of it in the dense matvecs (q and gate_wo). Those are the same question the experts were asked
 * -- GMAC/s, GB/s, and how far above the memory floor -- and they are asked here with the row bytes coming
 * from gguf_raw_size rather than a hand-written block size.
 *
 * One tool for all four families so the numbers are comparable by construction: same activation, same
 * timer, same best-of-N, same floor constant.
 *
 * usage: OMP_NUM_THREADS=8 ./proj_bench <model.gguf> [layer] [family] [iters]
 *        family: wq | wk | wv | wo | wgate          (default wq)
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
extern int64_t gguf_raw_size(int, int64_t);

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* name in, tensor out. A typo must fail loudly, not silently measure another projection. */
static wubu_in2_tensor_t *pick(wubu_inkling2_model_t *m, int layer, const char *fam)
{
    wubu_in2_layer_t *L = &m->layer[layer];
    if (!strcmp(fam, "wq"))    return &L->wq;
    if (!strcmp(fam, "wk"))    return &L->wk;
    if (!strcmp(fam, "wv"))    return &L->wv;
    if (!strcmp(fam, "wo"))    return &L->wo;
    if (!strcmp(fam, "wgate")) return &L->wgate;
    /* the global tensors: the LM head is the largest matvec in the model by an order of magnitude */
    if (!strcmp(fam, "out"))  return &m->out_w;
    if (!strcmp(fam, "emb"))  return &m->tok_embd;
    return NULL;
}

int main(int argc, char **argv)
{
    const char *path = argc > 1 ? argv[1] : "/home/wubu/models/inkling-2-mini/Inkling-2-Mini-UD-IQ2_XXS.gguf";
    const int layer = argc > 2 ? atoi(argv[2]) : 5;
    const char *fam = argc > 3 ? argv[3] : "wq";
    const int iters = argc > 4 ? atoi(argv[4]) : 20;

    gguf_ctx *ctx = gguf_open(path);
    if (!ctx) { fprintf(stderr, "open failed\n"); return 1; }
    wubu_inkling2_cfg_t cfg;
    if (wubu_inkling2_probe(ctx, &cfg) != WUBU_INKLING2_OK) { fprintf(stderr, "probe failed\n"); return 1; }
    wubu_inkling2_model_t *m = calloc(1, sizeof *m);
    if (!m || wubu_inkling2_load(ctx, &cfg, m) != WUBU_INKLING2_OK) { fprintf(stderr, "load failed\n"); return 1; }

    wubu_in2_tensor_t *t = pick(m, layer, fam);
    if (!t || !t->info) { fprintf(stderr, "layer %d has no %s\n", layer, fam); return 2; }

    const int nin = (int)t->info->dims[0], nout = (int)t->info->dims[1];
    const int ty = t->info->ggml_type;
    const int64_t rbytes = gguf_raw_size(ty, nin);
    if (nin <= 0 || nout <= 0 || rbytes <= 0) { fprintf(stderr, "bad shape/row bytes\n"); return 2; }

    float *x = calloc((size_t)nin, sizeof(float)), *y = calloc((size_t)nout, sizeof(float));
    if (!x || !y) return 1;
    for (int i = 0; i < nin; ++i) x[i] = (float)((i % 97) - 48) / 48.0f;

    double best = 1e30;
    for (int it = 0; it < iters; ++it) {
        const double a = now_s();
        if (in2_matvec_quant_nt(ctx, t, 0, x, 1, nout, nin, y) != WUBU_INKLING2_OK) {
            fprintf(stderr, "matvec rc != OK\n");
            return 1;
        }
        const double dt = now_s() - a;
        if (dt < best) best = dt;
    }

    const double bytes = (double)rbytes * (double)nout;
    const double macs = (double)nout * (double)nin;
    const double floor_s = bytes / 50e9;
    printf("L=%d %-5s type %2d  %dx%d  %.2f MB  %.3f ms  %.1f GMAC/s  %.1f GB/s  floor@50GB/s %.3f ms -> %.1fx\n",
           layer, fam, ty, nout, nin, bytes / 1e6, best * 1e3, macs / best / 1e9, bytes / 1e9 / best,
           floor_s * 1e3, best / floor_s);
    return 0;
}
