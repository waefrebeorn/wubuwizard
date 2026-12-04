// q4_attn_layer.c -- a whole full-attention LAYER (mix, attention, combine, mix, FFN, combine) against the reference.
//
// The arithmetic was verified piece by piece in tools; this runs the assembled layer through the production modules
// (wubu_hc_mix, wubu_q4_attn, wubu_q4_ffn, wubu_hc_combine) starting from the reference's own *input streams* for layer 3
// (l_last of layer 2), and compares against the reference's layer-3 output. A per-block pass with a wrong composition still
// produces plausible numbers, so the composition itself has to be measured.
//
// Build: make q4_attn_layer
// Usage: ./q4_attn_layer <shard1.gguf> <refdir> <layer> <n_pos>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "gguf_reader.h"
#include "wubu_qwen4_layer.h"
#include "wubu_q4_attn.h"
#include "wubu_q4_ffn.h"
#include "wubu_hc.h"

#define NE 2048
#define HC 4

static float *ldg(gguf_ctx *c, const char *n, int64_t *nn)
{
    gguf_tensor_info *t = gguf_find_tensor(c, n);
    if (!t) { fprintf(stderr, "missing %s\n", n); return NULL; }
    int64_t k = 1; for (int i = 0; i < t->n_dims; ++i) k *= t->dims[i];
    float *o = malloc((size_t) k * sizeof(float));
    if (!gguf_read_tensor_f32(c, t, o, k)) { fprintf(stderr, "dequant %s failed\n", n); return NULL; }
    *nn = k; return o;
}

static float *ldref(const char *d, const char *n, int64_t *nn)
{
    char p[512]; snprintf(p, sizeof p, "%s/%s.f32", d, n);
    FILE *f = fopen(p, "rb"); if (!f) { fprintf(stderr, "missing %s\n", p); return NULL; }
    fseek(f, 0, SEEK_END); long z = ftell(f); fseek(f, 0, SEEK_SET);
    float *o = malloc((size_t) z);
    if (fread(o, 1, (size_t) z, f) != (size_t) z) { fclose(f); free(o); return NULL; }
    fclose(f); *nn = z / 4; return o;
}

static void cmp(const char *w, const float *a, const float *b, int64_t n)
{
    if (!a || !b) { printf("%-28s (missing)\n", w); return; }
    double sa = 0, sb = 0, sab = 0; float mx = 0;
    for (int64_t i = 0; i < n; ++i) {
        sa += (double) a[i] * a[i]; sb += (double) b[i] * b[i]; sab += (double) a[i] * b[i];
        if (fabsf(a[i] - b[i]) > mx) mx = fabsf(a[i] - b[i]);
    }
    printf("%-28s our_rms=%9.6f ref_rms=%9.6f max|d|=%9.6f cos=%9.6f\n", w,
           sqrt(sa / n), sqrt(sb / n), (double) mx, sab / sqrt(sa * sb + 1e-30));
}

int main(int argc, char **argv)
{
    if (argc < 5) { fprintf(stderr, "usage: %s <shard1> <refdir> <layer> <n_pos>\n", argv[0]); return 2; }
    const int il = atoi(argv[3]), npos = atoi(argv[4]);
    gguf_ctx *c = gguf_open(argv[1]);
    if (!c || !gguf_buffer_data(c)) { fprintf(stderr, "gguf open failed\n"); return 2; }

    char nm[128];
    int64_t n1 = 0, n2 = 0, n3 = 0, n4 = 0, n5 = 0, n6 = 0;
    wubu_q4_attn_t a; memset(&a, 0, sizeof a);
    a.n_embd = NE; a.n_head = 16; a.n_kv = 2; a.hd = 256; a.rope_dim = 64; a.rope_base = 10000000.0f;
    #define L(field, fam, len) do { snprintf(nm, sizeof nm, "blk.%d." fam, il); a.field = ldg(c, nm, &len); \
        if (!a.field) return 2; } while (0)
    L(wq, "attn_q.weight", n1);
    L(wk, "attn_k.weight", n2);
    L(wv, "attn_v.weight", n3);
    L(wo, "attn_output.weight", n4);
    L(gq, "attn_q_norm.weight", n5);
    L(gk, "attn_k_norm.weight", n6);

    /* layer tensors for the hyper-connections and the FFN */
    wubu_q4_dims_t d; memset(&d, 0, sizeof d);
    d.n_embd = NE; d.hc = HC; d.hc_lr = 256; d.n_expert = 256; d.n_expert_use = 8;
    d.n_ff_exp = 512; d.n_ff_shexp = 512;
    wubu_q4_layer_t L3; memset(&L3, 0, sizeof L3);
    int64_t z = 0;
    L3.hc_attn_norm = ldg(c, "blk.3.hc_attn_norm.weight", &z);
    L3.hc_attn_down_inject = ldg(c, "blk.3.hc_attn_down_inject.weight", &z);
    L3.hc_attn_up = ldg(c, "blk.3.hc_attn_up.weight", &z);
    L3.hc_ffn_norm = ldg(c, "blk.3.hc_ffn_norm.weight", &z);
    L3.hc_ffn_down_inject = ldg(c, "blk.3.hc_ffn_down_inject.weight", &z);
    L3.hc_ffn_up = ldg(c, "blk.3.hc_ffn_up.weight", &z);
    L3.ffn_gate_inp = ldg(c, "blk.3.ffn_gate_inp.weight", &z);
    L3.ffn_gate_inp_shexp = ldg(c, "blk.3.ffn_gate_inp_shexp.weight", &z);
    L3.ffn_gate_exps = ldg(c, "blk.3.ffn_gate_exps.weight", &z);
    L3.ffn_up_exps = ldg(c, "blk.3.ffn_up_exps.weight", &z);
    L3.ffn_down_exps = ldg(c, "blk.3.ffn_down_exps.weight", &z);
    L3.ffn_gate_shexp = ldg(c, "blk.3.ffn_gate_shexp.weight", &z);
    L3.ffn_up_shexp = ldg(c, "blk.3.ffn_up_shexp.weight", &z);
    L3.ffn_down_shexp = ldg(c, "blk.3.ffn_down_shexp.weight", &z);
    if (!L3.hc_attn_norm || !L3.hc_attn_down_inject || !L3.hc_attn_up || !L3.hc_ffn_norm ||
        !L3.hc_ffn_down_inject || !L3.hc_ffn_up || !L3.ffn_gate_inp || !L3.ffn_gate_exps || !L3.ffn_down_shexp) return 2;

    const size_t hcdim = (size_t) NE * HC;
    float *hcscratch = malloc((size_t) (HC * NE + 260 + HC + 256 + 2 * NE + 16) * sizeof(float));
    float *attnscratch = malloc(wubu_q4_attn_scratch(&a) * sizeof(float));
    float *ffnscratch = malloc(wubu_q4_ffn_scratch(&d) * sizeof(float));
    float *mixed = calloc(NE, sizeof(float));
    float *inject = calloc(HC, sizeof(float));
    float *block = calloc(NE, sizeof(float));
    float *moe = calloc(NE, sizeof(float)), *shexp = calloc(NE, sizeof(float));
    float gsc = 0;
    wubu_q4_attn_cache_t cache;
    cache.cap = npos; cache.len = 0;
    cache.k = calloc((size_t) npos * 2 * 256, sizeof(float));
    cache.v = calloc((size_t) npos * 2 * 256, sizeof(float));

    int64_t nstreams = 0;
    char fn[128];
    snprintf(fn, sizeof fn, "l_last_L%d_0", il - 1);
    float *streams_in = ldref(argv[2], fn, &nstreams);
    if (!streams_in || nstreams < (int64_t) npos * hcdim) { fprintf(stderr, "missing/short %s\n", fn); return 2; }

    float *streams = malloc(hcdim * sizeof(float));
    for (int p = 0; p < npos; ++p) {
        memcpy(streams, streams_in + (size_t) p * hcdim, hcdim * sizeof(float));

        /* attention half */
        if (!wubu_hc_mix(streams, L3.hc_attn_norm, L3.hc_attn_down_inject, L3.hc_attn_up,
                         mixed, inject, hcscratch, NE, HC, 256, 1e-6f)) { fprintf(stderr, "mix failed\n"); return 1; }
        float *pregate = calloc((size_t) a.n_head * a.hd, sizeof(float));
        float *gate = calloc((size_t) a.n_head * a.hd, sizeof(float));
        if (!wubu_q4_attn_forward(&a, mixed, p, &cache, block, attnscratch, NULL, pregate, gate)) { fprintf(stderr, "attn failed\n"); return 1; }
        if (p == npos - 1) {
            snprintf(fn, sizeof fn, "attn_pregate_L%d_0", il);
            int64_t nr = 0; float *rp = ldref(argv[2], fn, &nr);
            if (rp && nr >= (int64_t) npos * a.n_head * a.hd)
                cmp("attn_pregate", pregate, rp + (size_t) p * a.n_head * a.hd, (int64_t) a.n_head * a.hd);
            snprintf(fn, sizeof fn, "attn_output_L%d_0", il);
            int64_t no = 0; float *ro = ldref(argv[2], fn, &no);
            if (ro && no >= (int64_t) npos * NE)
                cmp("attn_output", block, ro + (size_t) p * NE, NE);
        }
        if (!wubu_hc_combine(streams, block, inject, streams, NE, HC)) return 1;

        /* ffn half */
        if (!wubu_hc_mix(streams, L3.hc_ffn_norm, L3.hc_ffn_down_inject, L3.hc_ffn_up,
                         mixed, inject, hcscratch, NE, HC, 256, 1e-6f)) { fprintf(stderr, "mix2 failed\n"); return 1; }
        if (!wubu_q4_ffn(&d, &L3, mixed, block, ffnscratch, moe, shexp, &gsc)) { fprintf(stderr, "ffn failed\n"); return 1; }
        if (!wubu_hc_combine(streams, block, inject, streams, NE, HC)) return 1;
        free(pregate); free(gate);

        if (p == npos - 1) {
            snprintf(fn, sizeof fn, "l_last_L%d_0", il);
            int64_t nl = 0; float *rl = ldref(argv[2], fn, &nl);
            printf("--- layer %d, position %d: assembled layer vs reference ---\n", il, p);
            if (rl && nl >= (int64_t) npos * hcdim) cmp("l_last (layer output)", streams, rl + (size_t) p * hcdim, hcdim);
        }
    }
    return 0;
}
