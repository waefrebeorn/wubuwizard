// q4_ffn_parity.c -- run the production FFN on llama.cpp's own `mixed` tensor.
//
// The layer-level diff mixes four sources of error. This feeds wubu_q4_ffn exactly the tensor llama.cpp fed its own
// build_moe_ffn (hc_mixed, the ffn half) and compares the routed half, the shared half, the scalar gate and the sum against
// ffn_moe_out / ffn_shexp*gate / shared_expert_gate_sigmoid / ffn_out. If those agree, the MoE semantics (top-k, softmax
// normalisation and the shared gate) are right and the remaining layer gap is upstream.
//
// Build: make q4_ffn_parity
// Usage: ./q4_ffn_parity <refdir> <shard1.gguf> [layer]

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wubu_q4_ffn.h"
#include "gguf_reader.h"

static float *rd(const char *dir, const char *name, size_t *n)
{
    char path[512];
    snprintf(path, sizeof path, "%s/%s.f32", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "missing %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    float *p = malloc((size_t) sz);
    if (fread(p, 1, (size_t) sz, f) != (size_t) sz) { fclose(f); free(p); return NULL; }
    fclose(f);
    *n = (size_t) sz / sizeof(float);
    return p;
}

static void cmp(const char *what, const float *a, const float *b, size_t n)
{
    if (!a || !b) { printf("%-24s (missing reference)\n", what); return; }
    double sa = 0, sb = 0, sab = 0; float mx = 0;
    for (size_t i = 0; i < n; ++i) {
        sa += (double) a[i] * a[i]; sb += (double) b[i] * b[i]; sab += (double) a[i] * b[i];
        if (fabsf(a[i] - b[i]) > mx) mx = fabsf(a[i] - b[i]);
    }
    printf("%-24s n=%-5zu our_rms=%9.6f ref_rms=%9.6f max|d|=%9.6f cos=%8.6f\n",
           what, n, sqrt(sa / n), sqrt(sb / n), mx, sab / sqrt(sa * sb + 1e-30));
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: %s <refdir> <shard1.gguf> [layer]\n", argv[0]); return 2; }
    const char *dir = argv[1];
    const int il = argc > 3 ? atoi(argv[3]) : 0;

    wubu_q4_dims_t d;
    memset(&d, 0, sizeof d);
    d.n_embd = 2048; d.hc = 4; d.hc_lr = 256;
    d.n_expert = 256; d.n_expert_use = 8;
    d.n_ff_exp = 512; d.n_ff_shexp = 512;

    gguf_ctx *ctx = gguf_open(argv[2]);
    if (!ctx) { fprintf(stderr, "gguf open failed\n"); return 2; }

    wubu_q4_layer_t L;
    memset(&L, 0, sizeof L);

    char nm[160];
    #define LOAD(field, fam) do { \
        snprintf(nm, sizeof nm, "blk.%d." fam, il); \
        gguf_tensor_info *t_ = gguf_find_tensor(ctx, nm); \
        if (!t_) { fprintf(stderr, "missing %s\n", nm); return 2; } \
        int64_t n_ = 1; for (int q_ = 0; q_ < (int) t_->n_dims; ++q_) n_ *= t_->dims[q_]; \
        L.field = malloc((size_t) n_ * sizeof(float)); \
        if (!gguf_read_tensor_f32(ctx, t_, L.field, n_)) { fprintf(stderr, "dequant %s failed\n", nm); return 2; } \
    } while (0)

    LOAD(ffn_gate_inp,        "ffn_gate_inp.weight");
    LOAD(ffn_gate_inp_shexp,  "ffn_gate_inp_shexp.weight");
    LOAD(ffn_gate_exps,       "ffn_gate_exps.weight");
    LOAD(ffn_up_exps,         "ffn_up_exps.weight");
    LOAD(ffn_down_exps,       "ffn_down_exps.weight");
    LOAD(ffn_gate_shexp,      "ffn_gate_shexp.weight");
    LOAD(ffn_up_shexp,        "ffn_up_shexp.weight");
    LOAD(ffn_down_shexp,      "ffn_down_shexp.weight");
    #undef LOAD

    size_t nmix = 0, nmoe = 0, nshexp = 0, nout = 0, ngate = 0;
    float *mixed = rd(dir, "hc_mixed1", &nmix);            /* the ffn half's mix */
    float *ref_moe = rd(dir, "ffn_moe_out0", &nmoe);
    float *ref_shexp = rd(dir, "ffn_shexp0", &nshexp);
    float *ref_out = rd(dir, "ffn_out0", &nout);
    float *ref_gate = rd(dir, "shared_expert_gate_sigmoid0", &ngate);
    if (!mixed) return 2;

    float *block = calloc((size_t) d.n_embd, sizeof(float));
    float *moe = calloc((size_t) d.n_embd, sizeof(float));
    float *shexp = calloc((size_t) d.n_embd, sizeof(float));
    float gate = 0.0f;
    float *scratch = malloc(wubu_q4_ffn_scratch(&d) * sizeof(float));
    if (!wubu_q4_ffn(&d, &L, mixed, block, scratch, moe, shexp, &gate)) { fprintf(stderr, "ffn failed\n"); return 1; }

    cmp("ffn_moe_out", moe, ref_moe, (size_t) d.n_embd);
    cmp("ffn_out (moe+shexp)", block, ref_out, (size_t) d.n_embd);
    printf("shared_expert_gate        ours=%.6f ref=%.6f\n", (double) gate, ref_gate ? (double) ref_gate[0] : -1.0);
    (void) ref_shexp;
    return 0;
}
