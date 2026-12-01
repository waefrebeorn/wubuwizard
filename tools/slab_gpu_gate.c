/* slab_gpu_gate.c -- does the resident IQ2_XXS GPU lane reproduce the engine's CPU expert GEMV?
 *
 * WHY THIS EXISTS: the engine's expert loop (src/wubu_inkling2_fwd.c) has no GPU call, and the GPU MoE
 * kernel in src/gpu_moe_kernel.cu is compiled for D_MODEL 2048 / D_FF 512. src/wubu_cuda_iq2.cu
 * exposes a dimension-generic resident lane that is already built and has no caller. Before any of it
 * is wired into the token path, one real expert slab has to come out the same way from both.
 *
 * What it does for one layer's gate_up:
 *   1. CPU   : in2_matvec_quant() exactly as the engine calls it (nb = 1, n_out = 2*d_ff, n_in = d_model)
 *   2. GPU   : wubu_cuda_resident_iq2_matvec() on the same bytes, same activations
 *   3. reports the relative error of every expert and both timings
 *
 * A mismatch here means the bytes handed over (offset, wbytes) or the lane's contract is wrong; the
 * point is to find that out in a tool with a printed number, not in a decode that quietly drifts.
 *
 * Build (see tools/build_slab_gate.sh):
 *   nvcc -c -O3 -std=c++14 -arch=compute_80 -code=sm_80 src/wubu_cuda_iq2.cu -I include -o <obj>
 *   gcc  -O3 -std=c11 -march=native -fopenmp tools/slab_gpu_gate.c <engine sources> <obj> -lcudart -lstdc++ -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <math.h>

#include "gguf_reader.h"
#include "wubu_inkling2.h"

extern int in2_matvec_quant(gguf_ctx *, const wubu_in2_tensor_t *, int64_t,
                            const float *, int, int, float *);
extern const unsigned char *wubu_inkling2_map_ptr(gguf_ctx *, wubu_in2_tensor_t *);
extern int64_t gguf_raw_size(int ggml_type, int64_t n);
extern int wubu_cuda_resident_iq2_matvec(long long ident, const void *w, unsigned long long wbytes,
                                         const float *x, int K, float *y, int n_out);
extern int wubu_cuda_resident_iq2_group(int n, const long long *idents, const void *const *ws,
                                        const unsigned long long *wbytes, const float *x, int K,
                                        float *const *ys, int n_out);

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double rel_err(const float *a, const float *b, int n)
{
    double num = 0.0, den = 1e-30;
    for (int i = 0; i < n; i++) {
        const double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)a[i] * (double)a[i];
    }
    return sqrt(num / den);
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

    const int d = (int)cfg.d_model, DFF = (int)cfg.d_ff_expert, used = (int)cfg.n_expert_used;
    wubu_in2_tensor_t *t = &m->layer[layer].gate_up;
    if (!t->info) { fprintf(stderr, "layer %d has no gate_up\n", layer); return 1; }

    const int ty = t->info->ggml_type;
    const int64_t rbytes = gguf_raw_size(ty, d);
    printf("layer %d  type %d  d_model %d  d_ff %d  experts %d  row %lld bytes\n",
           layer, ty, d, DFF, used, (long long)rbytes);
    if (ty != 16) { printf("NOT IQ2_XXS (type 16) -- this lane is IQ2_XXS only, nothing to compare\n"); return 77; }
    if (d % 256) { printf("d_model %d is not a multiple of 256, the lane rejects it\n", d); return 77; }

    const int64_t per_expert = 2 * (int64_t)DFF * rbytes;
    const unsigned char *base = wubu_inkling2_map_ptr(ctx, t);
    if (!base) { printf("map_ptr returned NULL -- the blob is not mapped, cannot hand bytes to the card\n"); return 77; }

    float *x = calloc((size_t)d, sizeof(float));
    float *yc = calloc((size_t)2 * DFF, sizeof(float));
    float *yg = calloc((size_t)2 * DFF, sizeof(float));
    if (!x || !yc || !yg) { fprintf(stderr, "oom\n"); return 1; }
    for (int i = 0; i < d; ++i) x[i] = (float)((i % 89) - 44) / 44.0f;
    /* XSCALE: the engine feeds real RMSNorm'd activations, which are far from a +-1 ramp. If the lane's
     * quantisation of the activation is what differs between the tool (1.48e-07) and the engine (NaN
     * logits), a large activation scale should reproduce it here, in a tool that prints numbers. */
    {
        const char *xs = getenv("XSCALE");
        if (xs) {
            const float k = (float)atof(xs);
            for (int i = 0; i < d; ++i) x[i] *= k;
            printf("XSCALE %g applied\n", (double)k);
        }
    }

    double worst = 0.0, cpu_s = 1e30, gpu_s = 1e30;
    printf("%6s %12s %12s  %s\n", "expert", "cpu ms", "gpu ms", "rel");
    for (int e = 0; e < used; ++e) {
        const int64_t elem = (int64_t)e * 2 * DFF * d;
        const void *w = base + (int64_t)e * per_expert;

        memset(yc, 0, (size_t)2 * DFF * sizeof(float));
        memset(yg, 0, (size_t)2 * DFF * sizeof(float));

        double cbest = 1e30, gbest = 1e30;
        for (int it = 0; it < iters; ++it) {
            const double a = now_s();
            if (in2_matvec_quant(ctx, t, elem, x, 2 * DFF, d, yc) != 0) { fprintf(stderr, "cpu rc != 0\n"); return 1; }
            const double dt = now_s() - a;
            if (dt < cbest) cbest = dt;
        }
        /* COLD: a fresh residency ident every iteration, i.e. what the engine actually does when it walks
         * new experts. The steady-state number above is a cache HIT; this one is the upload + repack. */
        const int cold = getenv("COLD") != NULL;
        for (int it = 0; it < iters; ++it) {
            const double a = now_s();
            const long long id = cold ? (1000 + layer * 100 + e) * 1000 + it : (1000 + layer * 100 + e);
            const int rc = wubu_cuda_resident_iq2_matvec(id, w, (unsigned long long)per_expert,
                                                         x, d, yg, 2 * DFF);
            if (rc != 0) { printf("gpu rc=%d (ident %d) -- lane refused\n", rc, 1000 + layer * 100 + e); return 1; }
            const double dt = now_s() - a;
            if (dt < gbest) gbest = dt;
        }
        const double r = rel_err(yc, yg, 2 * DFF);
        if (r > worst) worst = r;
        if (cbest < cpu_s) cpu_s = cbest;
        if (gbest < gpu_s) gpu_s = gbest;
        printf("%6d %12.3f %12.3f  %.2e\n", e, cbest * 1e3, gbest * 1e3, r);
    }

    /* The engine does not run one expert across eight threads -- it runs eight experts, one per thread
     * (that is what moe_bench measures: 1.985 ms for the group). So the number that decides anything is
     * a back-to-back group on each device, not a per-expert best. */
    double gpu_group = 1e30;
    for (int rep = 0; rep < 5; ++rep) {
        const double a = now_s();
        for (int e = 0; e < used; ++e) {
            const void *w = base + (int64_t)e * per_expert;
            if (wubu_cuda_resident_iq2_matvec(1000 + layer * 100 + e, w, (unsigned long long)per_expert,
                                              x, d, yg, 2 * DFF) != 0) { fprintf(stderr, "group rc\n"); return 1; }
        }
        const double dt = now_s() - a;
        if (dt < gpu_group) gpu_group = dt;
    }

    /* The batched entry: one launch sequence, one sync, for the whole group. This is the call the engine's
     * parallel expert loop needs -- eight callers through the single-expert entry serialise on its mutex. */
    long long g_ids[64]; const void *g_ws[64]; unsigned long long g_wb[64];
    float *g_ys[64]; float *gyt = calloc((size_t)used * (size_t)2 * DFF, sizeof(float));
    if (!gyt) { fprintf(stderr, "oom\n"); return 1; }
    for (int e = 0; e < used; ++e) {
        g_ids[e] = 1000 + layer * 100 + e;
        g_ws[e] = base + (int64_t)e * per_expert;
        g_wb[e] = (unsigned long long)per_expert;
        g_ys[e] = gyt + (size_t)e * (size_t)2 * DFF;
    }
    double grp_best = 1e30, grp_worst = 0.0;
    for (int rep = 0; rep < 5; ++rep) {
        const double a = now_s();
        const int rc = wubu_cuda_resident_iq2_group(used, g_ids, g_ws, g_wb, x, d, g_ys, 2 * DFF);
        const double dt = now_s() - a;
        if (rc != 0) { printf("group entry rc=%d\n", rc); return 1; }
        if (dt < grp_best) grp_best = dt;
    }
    for (int e = 0; e < used; ++e) {
        /* check the batched answers against the CPU path itself, not against the single-call output */
        const int64_t elem = (int64_t)e * 2 * DFF * d;
        if (in2_matvec_quant(ctx, t, elem, x, 2 * DFF, d, yc) != 0) { fprintf(stderr, "cpu rc\n"); return 1; }
        const double r = rel_err(yc, g_ys[e], 2 * DFF);
        if (r > grp_worst) grp_worst = r;
    }
    printf("group entry (one call, 8 experts): %.3f ms  worst rel vs cpu %.2e\n", grp_best * 1e3, grp_worst);
    printf("  vs 8 single calls %.3f ms -> %.2fx   vs engine group 1.985 ms -> %.2fx\n",
           gpu_group * 1e3, gpu_group / grp_best, 1.985e-3 / grp_best);


    const double gb = (double)(used * per_expert) / 1e9;
    const double macs = (double)used * 2.0 * DFF * d;
    printf("\n8-expert group: cpu %.3f ms (%.1f GMAC/s)   gpu %.3f ms (%.1f GMAC/s)   %.2fx   worst rel %.2e\n",
           cpu_s * 1e3, macs / cpu_s / 1e9, gpu_s * 1e3, macs / gpu_s / 1e9, cpu_s / gpu_s, worst);
    /* Bandwidth per expert, not per group: dividing the GROUP's bytes by the PER-EXPERT time is a 8x
     * overstatement and the first version of this line did exactly that. */
    printf("one expert: %.2f MB -> cpu %.1f GB/s  gpu %.1f GB/s\n",
           (double)per_expert / 1e6, (double)per_expert / 1e9 / cpu_s, (double)per_expert / 1e9 / gpu_s);
    printf("group of %d back-to-back on the card: %.3f ms  (%.1f GMAC/s, %.1f GB/s)\n",
           used, gpu_group * 1e3, macs / gpu_group / 1e9, gb / gpu_group);
    printf("  vs the engine's own group (moe_bench, 8 experts one-per-thread): 1.985 ms -> %.2fx\n",
           1.985e-3 / gpu_group);
    return (worst < 2e-2) ? 0 : 1;
}
