/* moe_bench -- time the MoE expert gate_up group for one token, the way decode actually calls it.
 *
 * WHY: PHASE says moe is 66 % of the forward and the expert gate_up is ~74 % of that, so this is the largest single
 * component in the engine. The CALLSITE CENSUS cannot say whether it is slow (it double-counts overlapping thread
 * spans -- see INKLING2-BANDWIDTH-LEDGER.md), and end-to-end tok/s drifts 20 % between runs. So: fixed input,
 * min-of-N, and a bandwidth floor computed from the tensor's own quantised row size.
 *
 *   moe_bench MODEL.gguf [LAYER] [ITERS]
 *
 * Decode shape: nb = 1 token, n_expert_used experts, each n_out = 2*d_ff_expert rows of n_in = d_model.
 * A GEMV per expert is what a single token can do -- but the floor tells us if it is already at memory speed.
 */
#include "wubu_inkling2.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

int in2_matvec_quant(gguf_ctx *, const wubu_in2_tensor_t *, int64_t, const float *, int, int, float *);
int64_t gguf_raw_size(int ty, int64_t n_in);
double in2_wall_now(void);
float gguf_f16_to_f32(unsigned short);
float in2_dot_iq2s_f32(const unsigned char *, const float *, int);
const unsigned char *wubu_inkling2_map_ptr(gguf_ctx *, wubu_in2_tensor_t *);

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: %s MODEL.gguf [LAYER] [ITERS]\n", argv[0]); return 2; }
    gguf_ctx *ctx = gguf_open(argv[1]);
    if (!ctx) { fprintf(stderr, "open failed\n"); return 1; }
    wubu_inkling2_cfg_t cfg;
    if (wubu_inkling2_probe(ctx, &cfg) != WUBU_INKLING2_OK) { fprintf(stderr, "probe failed\n"); return 1; }
    wubu_inkling2_model_t *m = calloc(1, sizeof *m);
    if (!m) return 1;
    if (wubu_inkling2_load(ctx, &cfg, m) != WUBU_INKLING2_OK) { fprintf(stderr, "load failed\n"); return 1; }

    const int layer = (argc > 2) ? atoi(argv[2]) : 6;
    const int iters = (argc > 3) ? atoi(argv[3]) : 20;
    const int d = (int)cfg.d_model, DFF = (int)cfg.d_ff_expert, used = (int)cfg.n_expert_used;
    /* MOE_EXP=n: bench only the first n experts. If the cost of 8 is not 8x the cost of 1, the difference is fixed
     * per-call overhead (a parallel-region fork/join per expert, 8 of them per layer visit, 12 layers, 3 passes) and
     * that -- not the unpack -- is what a batched GEMM would remove. */
    int used_bench = used, rot = 0;
    { const char *rv = getenv("MOE_ROT"); if (rv) rot = atoi(rv); }
    { const char *ev = getenv("MOE_EXP"); if (ev) { int v = atoi(ev); if (v > 0 && v <= used) used_bench = v; } }
    const wubu_in2_tensor_t *t = &m->layer[layer].gate_up;

    const int ty = t->info ? t->info->ggml_type : -1;
    const int64_t rbytes = gguf_raw_size(ty, d);                    /* bytes in one output row of the expert */
    if (rbytes <= 0) { fprintf(stderr, "unknown type %d\n", ty); return 1; }
    const int64_t per_expert = 2 * (int64_t)DFF * rbytes;           /* gate_up rows for one expert */

    float *x = calloc((size_t)d, sizeof(float));
    float *y = calloc((size_t)2 * DFF, sizeof(float));
    if (!x || !y) { fprintf(stderr, "oom\n"); return 1; }
    for (int i = 0; i < d; ++i) x[i] = (float)((i % 89) - 44) / 44.0f;

    /* ROWTEST: one row through BOTH paths. Generic = in2_matvec_quant with n_out=1 and the fused branch disabled by
     * the caller (IN2_I2S_FUSED unset) -> dequantise to f32, then dot. Fused = the same bytes straight into
     * in2_dot_iq2s_f32. Equal sums everywhere proves the offsets; any row differing proves the kernel. */
    if (getenv("ROWTEST")) {
        const int e = getenv("EXPERT") ? atoi(getenv("EXPERT")) : 0;
        /* Who is lying: the mapping or the kernel? Read the row's first 16 bytes straight off the FILE, then the same
         * 16 bytes through map_ptr with the tensor's own offset. Equal bytes mean the pointer is right and the NaN is
         * inside in2_dot_iq2s_blk; different bytes mean the fused branches' file_offset trick is the bug. */
        {
            wubu_in2_tensor_t sh0 = *t;
            const unsigned char *mp0 = wubu_inkling2_map_ptr(ctx, &sh0);
            unsigned char from_file[16] = {0};
            FILE *ff = fopen(argv[1], "rb");
            if (ff) { fseek(ff, (long)t->file_offset, SEEK_SET); fread(from_file, 1, 16, ff); fclose(ff); }
            printf("  tensor file_offset=%lld\n", (long long)t->file_offset);
            printf("  file   :"); for (int i = 0; i < 16; ++i) printf(" %02x", from_file[i]); printf("\n");
            if (mp0) { printf("  mapped :"); for (int i = 0; i < 16; ++i) printf(" %02x", mp0[i]); printf("\n"); }
            else printf("  mapped : <null>\n");
            /* the f16 scale of block 0, both ways */
        }
        for (int o = 0; o < 4; ++o) {
            const int64_t elem = (int64_t)e * 2 * DFF * d + (int64_t)o * d;
            float gen = 0.0f;
            if (in2_matvec_quant(ctx, t, elem, x, 1, d, &gen) != WUBU_INKLING2_OK) { fprintf(stderr, "generic failed\n"); return 1; }
            wubu_in2_tensor_t sh = *t;
            const int64_t bo = gguf_raw_size(ty, elem);
            sh.file_offset = t->file_offset + bo;
            const unsigned char *mp = wubu_inkling2_map_ptr(ctx, &sh);
            if (!mp) { fprintf(stderr, "map failed row %d\n", o); return 1; }
            const float fus = in2_dot_iq2s_f32(mp, x, d);
            printf("  row %d expert %d  generic %.6f  fused %.6f  diff %.3e\n",
                   o, e, (double)gen, (double)fus, fabs((double)gen - (double)fus));
        }
        return 0;
    }
    /* warmup: first touch faults in the expert slabs */
    for (int e = 0; e < used_bench; ++e)
        in2_matvec_quant(ctx, t, (int64_t)e * 2 * DFF * d, x, 2 * DFF, d, y);

    const double macs = (double)used_bench * 2.0 * DFF * d;         /* used_bench experts x (2*DFF x d) */
    /* MOE_COLD=MB: stream an MB-sized buffer between iterations so the expert slab cannot survive in LLC. The
     * engine touches 7.9 GB of weights between two visits to the same expert, so every expert read is DRAM-cold;
     * a bench that repeats the same 8 slabs measures an L3-hot loop and credits the kernel with a rate the engine
     * can never reach. This is the control for that claim: same loop, same kernel, slab evicted. */
    const int cold_mb = getenv("MOE_COLD") ? atoi(getenv("MOE_COLD")) : 0;
    unsigned char *cold = NULL;
    if (cold_mb > 0) {
        cold = (unsigned char *) malloc((size_t) cold_mb << 20);
        if (!cold) { fprintf(stderr, "cold buffer alloc failed (%d MB)\n", cold_mb); return 1; }
        memset(cold, 1, (size_t) cold_mb << 20);
    }
    double best = 1e30;
    for (int it = 0; it < iters; ++it) {
        if (cold) {
            volatile unsigned long long sink = 0;
            for (size_t o = 0; o < ((size_t) cold_mb << 20); o += 64) sink += cold[o];
            (void) sink;
        }
        const double t0 = in2_wall_now();
        for (int e = 0; e < used_bench; ++e)
            /* MOE_ROT=n: rotate the expert slab each iteration over n slabs. The default repeats the same 8 experts,
             * and 8 x ~2 MB fits in a 30 MB L3 -- so the default measures an L3-hot loop, not the DRAM-cold stream the
             * engine actually does (the weights were last touched a whole pass ago). Rotating over 32 slabs puts
             * 64 MB between visits, which no L3 survives. */
            if (in2_matvec_quant(ctx, t, (int64_t)((rot > 0 ? (it * used_bench + e) % rot : e)) * 2 * DFF * d,
                                 x, 2 * DFF, d, y) != WUBU_INKLING2_OK) {
                fprintf(stderr, "matvec failed e=%d\n", e); return 1;
            }
        const double dt = in2_wall_now() - t0;
        if (dt < best) best = dt;
    }

    const double bytes = (double)used * (double)per_expert;
    printf("MOE layer %d type %d  %d experts x (%d x %d)\n", layer, ty, used, 2 * DFF, d);
    printf("  best %.3f ms   %.2f GMAC/s   %.1f MB/group   floor@50GB/s %.2f ms -> %.1fx\n",
           best * 1e3, macs / best / 1e9, bytes / 1e6, bytes / 50e9 * 1e3, best / (bytes / 50e9));
    return 0;
}
