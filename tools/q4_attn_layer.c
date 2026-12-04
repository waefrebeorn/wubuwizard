// q4_attn_layer.c -- a whole full-attention layer, driven through the production layer function.
//
// Earlier versions of this tool composed the layer themselves (mix, block, combine, mix, FFN, combine) because
// wubu_qwen4_layer_moe only knew the linear-attention path. That made the tool the only place the composition existed, i.e. a copy --
// exactly what a parity harness must not be. Now the layer function owns both block types: this sets is_attn and passes a KV cache,
// and what is measured is the shipped code path.
//
// Input is the reference's own layer-2 output (l_last_L2), so the comparison starts from real streams rather than from our own drift.
// Position 1 is used deliberately: rope is live there and the softmax has two terms.
//
// Build: make q4_attn_layer
// Usage: IN2_Q4_DUMP=/tmp/ourad ./q4_attn_layer <shard1.gguf> <refdir> <layer> <n_pos>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "gguf_reader.h"
#include "wubu_qwen4_layer.h"
#include "wubu_q4_attn.h"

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

    wubu_q4_dims_t d; memset(&d, 0, sizeof d);
    d.n_embd = NE; d.hc = HC; d.hc_lr = 256;
    d.n_expert = 256; d.n_expert_use = 8; d.n_ff_exp = 512; d.n_ff_shexp = 512;
    d.n_head_attn = 16; d.n_kv_attn = 2; d.attn_hd = 256; d.rope_dim = 64; d.rope_base = 10000000.0f;
    d.rms_eps = 1e-6f; d.qscale = 1.0f;

    wubu_q4_layer_t L; memset(&L, 0, sizeof L);
    L.is_attn = 1;
    char nm[160]; int64_t z = 0;
    #define F(field, fam) do { snprintf(nm, sizeof nm, "blk.%d." fam, il); L.field = ldg(c, nm, &z); \
        if (!L.field) { fprintf(stderr, "missing %s\n", nm); return 2; } } while (0)
    F(hc_attn_norm, "hc_attn_norm.weight");
    F(hc_attn_down_inject, "hc_attn_down_inject.weight");
    F(hc_attn_up, "hc_attn_up.weight");
    F(hc_ffn_norm, "hc_ffn_norm.weight");
    F(hc_ffn_down_inject, "hc_ffn_down_inject.weight");
    F(hc_ffn_up, "hc_ffn_up.weight");
    F(ffn_gate_inp, "ffn_gate_inp.weight");
    F(ffn_gate_exps, "ffn_gate_exps.weight");
    F(ffn_up_exps, "ffn_up_exps.weight");
    F(ffn_down_exps, "ffn_down_exps.weight");
    F(ffn_gate_shexp, "ffn_gate_shexp.weight");
    F(ffn_up_shexp, "ffn_up_shexp.weight");
    F(ffn_down_shexp, "ffn_down_shexp.weight");
    F(attn_q, "attn_q.weight");
    F(attn_k, "attn_k.weight");
    F(attn_v, "attn_v.weight");
    F(attn_o, "attn_output.weight");
    F(attn_q_norm, "attn_q_norm.weight");
    F(attn_k_norm, "attn_k_norm.weight");
    /* the shared-expert gate weight is optional in the reference (absent means the routed gate is reused) */
    L.ffn_gate_inp_shexp = ldg(c, "blk.3.ffn_gate_inp_shexp.weight", &z);

    const size_t hcdim = (size_t) NE * HC;
    size_t nscr = wubu_qwen4_scratch_floats(&d);
    float *scratch = malloc(nscr * sizeof(float));
    float *state = calloc(wubu_qwen4_state_floats(&d), sizeof(float));

    wubu_q4_attn_cache_t kv;
    kv.cap = npos; kv.len = 0;
    kv.k = calloc((size_t) npos * d.n_kv_attn * d.attn_hd, sizeof(float));
    kv.v = calloc((size_t) npos * d.n_kv_attn * d.attn_hd, sizeof(float));

    char fn[128];
    snprintf(fn, sizeof fn, "l_last_L%d_0", il - 1);
    int64_t nsin = 0;
    float *sin_ = ldref(argv[2], fn, &nsin);
    if (!sin_ || nsin < (int64_t) npos * hcdim) { fprintf(stderr, "missing/short %s\n", fn); return 2; }

    float *streams = malloc(hcdim * sizeof(float));
    for (int p = 0; p < npos; ++p) {
        memcpy(streams, sin_ + (size_t) p * hcdim, hcdim * sizeof(float));
        if (!wubu_qwen4_layer_step(&L, &d, streams, p, &kv, state, scratch)) { fprintf(stderr, "layer step failed\n"); return 1; }
    }
    printf("layer %d through wubu_qwen4_layer_step: scratch %.1f KB, %d positions, KV len %d\n",
           il, (double) nscr * 4 / 1024, npos, kv.len);

    /* the stages are compared from IN2_Q4_DUMP output; the decisive one is the layer's own output streams */
    snprintf(fn, sizeof fn, "l_last_L%d_0", il);
    int64_t nl = 0;
    float *rl = ldref(argv[2], fn, &nl);
    if (rl && nl >= (int64_t) npos * hcdim) cmp("l_last (layer output)", streams, rl + (size_t) (npos - 1) * hcdim, hcdim);
    return 0;
}
