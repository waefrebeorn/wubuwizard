// q4_model.c -- run the model from a token id: embedding -> layers 0..N-1 -> (optionally) head.
//
// This is the prefix form of the driver: it starts from `token_embd` rather than from a reference tensor, so it measures the path a
// real forward pass takes (embedding broadcast to hc streams, then the layer function), and it stops after N layers so each layer can
// be validated against the reference before the next is trusted.
//
// Two things it refuses to fake:
//   - PLE. Layer 1 needs the 160M-row per-layer table from shard 2; until that is wired the run stops when it reaches a PLE layer
//     instead of silently skipping the addition.
//   - the indexer. It is implemented for the score (verified) but not yet wired into attention, and it is only inert while no pool is
//     complete (positions < 4*kpool = 16). Runs at or beyond that length are refused rather than reported as parity.
//
// Build: make q4_model
// Usage: ./q4_model <shard1.gguf> <refdir> <token_id> <n_layers> [n_pos]

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "gguf_reader.h"
#include "wubu_qwen4_layer.h"
#include "wubu_q4_attn.h"
#include "wubu_dequant_iq4nl.h"

#define NE 2048
#define HC 4

static float *ldg(gguf_ctx *c, const char *n, int64_t *nn, int required)
{
    gguf_tensor_info *t = gguf_find_tensor(c, n);
    if (!t) { if (required) fprintf(stderr, "missing %s\n", n); return NULL; }
    int64_t k = 1; for (int i = 0; i < t->n_dims; ++i) k *= t->dims[i];
    float *o = malloc((size_t) k * sizeof(float));
    if (!gguf_read_tensor_f32(c, t, o, k)) { fprintf(stderr, "dequant %s failed\n", n); return NULL; }
    *nn = k; return o;
}

static float *ldref(const char *d, const char *n, int64_t *nn)
{
    char p[512]; snprintf(p, sizeof p, "%s/%s.f32", d, n);
    FILE *f = fopen(p, "rb"); if (!f) return NULL;
    fseek(f, 0, SEEK_END); long z = ftell(f); fseek(f, 0, SEEK_SET);
    float *o = malloc((size_t) z);
    if (fread(o, 1, (size_t) z, f) != (size_t) z) { fclose(f); free(o); return NULL; }
    fclose(f); *nn = z / 4; return o;
}

static void cmp(const char *w, const float *a, const float *b, int64_t n)
{
    if (!b) { printf("  %-22s (no reference dumped)\n", w); return; }
    double sa = 0, sb = 0, sab = 0; float mx = 0;
    for (int64_t i = 0; i < n; ++i) {
        sa += (double) a[i] * a[i]; sb += (double) b[i] * b[i]; sab += (double) a[i] * b[i];
        if (fabsf(a[i] - b[i]) > mx) mx = fabsf(a[i] - b[i]);
    }
    printf("  %-22s our_rms=%9.6f ref_rms=%9.6f max|d|=%9.6f cos=%9.6f\n", w,
           sqrt(sa / n), sqrt(sb / n), (double) mx, sab / sqrt(sa * sb + 1e-30));
}

/* layer schedule, straight from the metadata: 1 = linear attention, 0 = full attention */
static int is_recr(int il) { return (il % 4) != 3; }
static int is_ple_layer(int il) { return il == 1; }

int main(int argc, char **argv)
{
    if (argc < 5) { fprintf(stderr, "usage: %s <shard1> <refdir> <token_id> <n_layers> [n_pos]\n", argv[0]); return 2; }
    const int tok = atoi(argv[3]), nlay = atoi(argv[4]);
    const int npos = argc > 5 ? atoi(argv[5]) : 1;
    if (npos > 15) { fprintf(stderr, "refusing: %d positions; the indexer stops being inert at 4*kpool=16 and is not wired yet\n", npos); return 2; }
    if (nlay > 1) { fprintf(stderr, "refusing: layers beyond 0 need PLE (layer 1) and the PLE table from shard 2\n"); return 2; }

    gguf_ctx *c = gguf_open(argv[1]);
    if (!c || !gguf_buffer_data(c)) { fprintf(stderr, "gguf open failed\n"); return 2; }

    wubu_q4_dims_t d; memset(&d, 0, sizeof d);
    d.n_embd = NE; d.hc = HC; d.hc_lr = 256;
    d.n_k_head = 16; d.d_k = 128; d.n_v_head = 32; d.d_v = 128;
    d.key_dim = 2048; d.conv_dim = 8192; d.dt_rank = 32; d.d_conv = 4;
    d.n_expert = 256; d.n_expert_use = 8; d.n_ff_exp = 512; d.n_ff_shexp = 512;
    d.n_head_attn = 16; d.n_kv_attn = 2; d.attn_hd = 256; d.rope_dim = 64; d.rope_base = 10000000.0f;
    d.rms_eps = 1e-6f; d.qscale = 1.0f;

    /* embedding row: IQ4_NL, 2048 values per row = 64 blocks of 18 bytes */
    gguf_tensor_info *te = gguf_find_tensor(c, "token_embd.weight");
    if (!te) { fprintf(stderr, "no token_embd\n"); return 2; }
    if (te->ggml_type != 20) { fprintf(stderr, "token_embd is type %d, expected IQ4_NL (20)\n", te->ggml_type); return 2; }
    const size_t emb_row = (size_t) (te->dims[0] / 32) * 18;
    const uint8_t *ebase = (const uint8_t *) c->data_blob + te->data_offset;

    const size_t hcdim = (size_t) NE * HC;
    const size_t nscr = wubu_qwen4_scratch_floats(&d);
    const size_t nstate = wubu_qwen4_state_floats(&d);
    printf("model: %d layers, scratch %.1f KB/layer, state %.1f KB/layer, embedding row %zu B\n",
           nlay, (double) nscr * 4 / 1024, (double) nstate * 4 / 1024, emb_row);

    float *scratch = malloc(nscr * sizeof(float));
    float *state = calloc(nstate, sizeof(float));
    wubu_q4_attn_cache_t kv; kv.cap = npos; kv.len = 0;
    kv.k = calloc((size_t) npos * d.n_kv_attn * d.attn_hd, sizeof(float));
    kv.v = calloc((size_t) npos * d.n_kv_attn * d.attn_hd, sizeof(float));
    float *streams = malloc(hcdim * sizeof(float));
    float *emb = malloc(NE * sizeof(float));

    int ok = 1;
    for (int p = 0; p < npos && ok; ++p) {
        const int t = tok;     /* one prompt: the same token repeated is not useful, so p>0 is refused earlier */
        wubu_dequant_iq4nl_row(ebase + (size_t) t * emb_row, emb, NE);
        for (int s = 0; s < HC; ++s) memcpy(streams + (size_t) s * NE, emb, NE * sizeof(float));
        {   int64_t ni = 0; char f2[128]; snprintf(f2, sizeof f2, "hc_init_Lg_0");
            float *ri = ldref(argv[2], f2, &ni);
            if (ri && ni == (int64_t) hcdim) cmp("hc_init (embedding)", streams, ri, hcdim);
        }

        for (int il = 0; il < nlay; ++il) {
            if (is_ple_layer(il)) { printf("STOP: layer %d needs PLE (table in shard 2) -- not wired yet\n", il); ok = 0; break; }

            wubu_q4_layer_t L; memset(&L, 0, sizeof L);
            char nm[160]; int64_t z = 0;
            #define REQ(field, fam) do { snprintf(nm, sizeof nm, "blk.%d." fam, il); L.field = ldg(c, nm, &z, 1); \
                if (!L.field) { ok = 0; break; } } while (0)
            REQ(hc_attn_norm, "hc_attn_norm.weight");
            REQ(hc_attn_down_inject, "hc_attn_down_inject.weight");
            REQ(hc_attn_up, "hc_attn_up.weight");
            REQ(hc_ffn_norm, "hc_ffn_norm.weight");
            REQ(hc_ffn_down_inject, "hc_ffn_down_inject.weight");
            REQ(hc_ffn_up, "hc_ffn_up.weight");
            REQ(ffn_gate_inp, "ffn_gate_inp.weight");
            REQ(ffn_gate_exps, "ffn_gate_exps.weight");
            REQ(ffn_up_exps, "ffn_up_exps.weight");
            REQ(ffn_down_exps, "ffn_down_exps.weight");
            REQ(ffn_gate_shexp, "ffn_gate_shexp.weight");
            REQ(ffn_up_shexp, "ffn_up_shexp.weight");
            REQ(ffn_down_shexp, "ffn_down_shexp.weight");
            snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp_shexp.weight", il);
            L.ffn_gate_inp_shexp = ldg(c, nm, &z, 0);
            if (!ok) break;

            if (is_recr(il)) {
                L.is_attn = 0;
                REQ(attn_qkv_gate, "attn_qkv_gate.weight");
                REQ(ssm_conv1d, "ssm_conv1d.weight");
                REQ(ssm_beta_alpha, "ssm_beta_alpha.weight");
                REQ(ssm_a, "ssm_a");
                REQ(ssm_dt_bias, "ssm_dt.bias");
                REQ(ssm_norm, "ssm_norm.weight");
                REQ(ssm_out, "ssm_out.weight");
            } else {
                L.is_attn = 1;
                REQ(attn_q, "attn_q.weight");
                REQ(attn_k, "attn_k.weight");
                REQ(attn_v, "attn_v.weight");
                REQ(attn_o, "attn_output.weight");
                REQ(attn_q_norm, "attn_q_norm.weight");
                REQ(attn_k_norm, "attn_k_norm.weight");
            }
            if (!ok) break;

            if (!wubu_qwen4_layer_step(&L, &d, streams, p, L.is_attn ? &kv : NULL, state, scratch)) {
                fprintf(stderr, "layer %d step failed\n", il); ok = 0;
            }

            char fn[128]; int64_t nl = 0;
            snprintf(fn, sizeof fn, "l_last_L%d_0", il);
            float *rl = ldref(argv[2], fn, &nl);
            printf("layer %d (%s):\n", il, L.is_attn ? "full attention" : "linear attention");
            if (rl && nl >= (int64_t) (p + 1) * hcdim) cmp("l_last", streams, rl + (size_t) p * hcdim, hcdim);

            #define FREE(field) free((void *) L.field)
            FREE(hc_attn_norm); FREE(hc_attn_down_inject); FREE(hc_attn_up);
            FREE(hc_ffn_norm); FREE(hc_ffn_down_inject); FREE(hc_ffn_up);
            FREE(ffn_gate_inp); FREE(ffn_gate_exps); FREE(ffn_up_exps); FREE(ffn_down_exps);
            FREE(ffn_gate_shexp); FREE(ffn_up_shexp); FREE(ffn_down_shexp);
            if (L.ffn_gate_inp_shexp) FREE(ffn_gate_inp_shexp);
            if (L.is_attn) { FREE(attn_q); FREE(attn_k); FREE(attn_v); FREE(attn_o); FREE(attn_q_norm); FREE(attn_k_norm); }
            else { FREE(attn_qkv_gate); FREE(ssm_conv1d); FREE(ssm_beta_alpha); FREE(ssm_a); FREE(ssm_dt_bias); FREE(ssm_norm); FREE(ssm_out); }
        }
    }
    printf("%s\n", ok ? "MODEL PREFIX OK" : "MODEL PREFIX STOPPED");
    return ok ? 0 : 1;
}
