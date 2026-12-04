/* q4_bind.c -- bind Qwen4-35B-A3B's real GGUF tensors to the engine's Qwen4 layer geometry.
 *
 * The engine already has the Qwen4 pieces (wubu_gdn.c gated delta net, wubu_hc.c hyper-connections,
 * wubu_moe.c, wubu_gqa.c) but nothing had ever read the published file's shapes. This tool does no
 * arithmetic: it resolves blk.0 (a recurrent layer) tensor by tensor and prints what the file says,
 * so the geometry the modules were written against can be checked against the bytes on disk instead
 * of against a comment.
 *
 * Usage: ./q4_bind <shard1.gguf> [layer]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gguf_reader.h"

/* From include/wubu_qwen4_layer.h, which documents these as "from the GGUF metadata and the 882
 * tensor shapes". The point of this tool is to re-derive them from the file. */
typedef struct {
    int n_embd, hc, hc_lr;
    int n_k_head, d_k, n_v_head, d_v;
    int key_dim, conv_dim, dt_rank, d_conv;
    int n_expert, n_expert_use, n_ff_exp, n_ff_shexp;
} q4g_t;

static const char *TYPES[] = { "F32","F16","Q4_0","Q4_1","?4","?5","Q5_0","Q5_1",
                               "Q8_0","Q8_1","Q2_K","Q3_K","Q4_K","Q5_K","Q6_K","Q8_K",
                               "IQ2_XXS","IQ2_XS","IQ2_S","IQ3_XXS","IQ3_S","IQ1_S","IQ1_M" };

static const char *tname(int t) { return (t >= 0 && t < 23) ? TYPES[t] : "?"; }

static int nfail;
static void want(const char *what, long long got, long long exp)
{
    const int ok = (got == exp);
    if (!ok) nfail++;
    printf("    %-26s %8lld  expected %8lld   %s\n", what, got, exp, ok ? "ok" : "MISMATCH");
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: %s <shard1.gguf> [layer]\n", argv[0]); return 2; }
    const int il = (argc > 2) ? atoi(argv[2]) : 0;

    gguf_ctx *ctx = gguf_open(argv[1]);
    if (!ctx) { fprintf(stderr, "open failed\n"); return 1; }

    q4g_t g = { 0 };
    int v = 0;
    /* Every one of these comes from a qwen4exp.* key; a zero means the file disagrees with the header. */
    gguf_kv_get_i32(ctx, "qwen4exp.embedding_length", &g.n_embd);
    gguf_kv_get_i32(ctx, "qwen4exp.hyper_connection.count", &g.hc);
    gguf_kv_get_i32(ctx, "qwen4exp.hyper_connection.low_rank", &g.hc_lr);
    gguf_kv_get_i32(ctx, "qwen4exp.attention.head_count", &g.n_k_head);
    gguf_kv_get_i32(ctx, "qwen4exp.attention.head_count_kv", &v);
    gguf_kv_get_i32(ctx, "qwen4exp.attention.value_length", &g.d_v);
    gguf_kv_get_i32(ctx, "qwen4exp.ssm.inner_size", &g.conv_dim);
    gguf_kv_get_i32(ctx, "qwen4exp.ssm.time_step_rank", &g.dt_rank);
    gguf_kv_get_i32(ctx, "qwen4exp.ssm.conv_kernel", &g.d_conv);
    gguf_kv_get_i32(ctx, "qwen4exp.expert_count", &g.n_expert);
    gguf_kv_get_i32(ctx, "qwen4exp.expert_used_count", &g.n_expert_use);
    gguf_kv_get_i32(ctx, "qwen4exp.expert_feed_forward_length", &g.n_ff_exp);
    gguf_kv_get_i32(ctx, "qwen4exp.expert_shared_feed_forward_length", &g.n_ff_shexp);
    g.d_k = 128;              /* header documents 16 x 128 for k and 32 x 128 for v */
    g.n_v_head = 32;
    g.key_dim = g.d_k * g.n_k_head;

    printf("metadata: n_embd=%d hc=%d hc_lr=%d k_head=%d d_k=%d v_head=%d d_v=%d\n",
           g.n_embd, g.hc, g.hc_lr, g.n_k_head, g.d_k, g.n_v_head, g.d_v);
    printf("          conv_dim=%d dt_rank=%d d_conv=%d experts=%d used=%d ff_exp=%d ff_shexp=%d\n\n",
           g.conv_dim, g.dt_rank, g.d_conv, g.n_expert, g.n_expert_use, g.n_ff_exp, g.n_ff_shexp);
    if (!g.n_embd || !g.n_expert) { fprintf(stderr, "metadata keys missing -- wrong file?\n"); return 1; }

    static const char *fams[] = {
        "hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight",
        "hc_ffn_norm.weight",  "hc_ffn_down_inject.weight",  "hc_ffn_up.weight",
        "attn_qkv_gate.weight",
        "ssm_a", "ssm_beta_alpha.weight", "ssm_conv1d.weight", "ssm_dt.bias", "ssm_norm.weight", "ssm_out.weight",
        "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight",
        "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
        "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
    };

    int found = 0, missing = 0;
    printf("blk.%d tensors:\n", il);
    for (size_t i = 0; i < sizeof(fams) / sizeof(fams[0]); ++i) {
        char name[160], rows[64] = "";
        snprintf(name, sizeof name, "blk.%d.%s", il, fams[i]);
        gguf_tensor_info *t = gguf_find_tensor(ctx, name);
        if (!t) { printf("  %-34s MISSING\n", fams[i]); missing++; continue; }
        found++;
        for (int d = (int)t->n_dims - 1; d >= 0; --d) {          /* GGUF ne0 is innermost; print [out][in] */
            char one[24];
            snprintf(one, sizeof one, "%s%lld", d == (int)t->n_dims - 1 ? "" : "x", (long long)t->dims[d]);
            strncat(rows, one, sizeof rows - strlen(rows) - 1);
        }
        printf("  %-34s %-8s ndims=%lld  [%s]\n", fams[i], tname(t->ggml_type), (long long)t->n_dims, rows);
    }
    printf("\nresolved %d/%zu, missing %d\n", found, sizeof(fams) / sizeof(fams[0]), missing);

    /* Internal-consistency checks: these are the relations the layer modules rely on, so a shape that
     * disagrees here is a real blocker rather than a cosmetic difference. */
    printf("\nconsistency:\n");
    gguf_tensor_info *qkv = gguf_find_tensor(ctx, "blk.0.attn_qkv_gate.weight");
    gguf_tensor_info *ge  = gguf_find_tensor(ctx, "blk.0.ffn_gate_exps.weight");
    gguf_tensor_info *ue  = gguf_find_tensor(ctx, "blk.0.ffn_up_exps.weight");
    gguf_tensor_info *de  = gguf_find_tensor(ctx, "blk.0.ffn_down_exps.weight");
    gguf_tensor_info *gi  = gguf_find_tensor(ctx, "blk.0.ffn_gate_inp.weight");
    gguf_tensor_info *cn  = gguf_find_tensor(ctx, "blk.0.ssm_conv1d.weight");
    gguf_tensor_info *sa  = gguf_find_tensor(ctx, "blk.0.ssm_a");
    if (qkv && qkv->n_dims == 2) want("qkv_gate ne0 (in)", qkv->dims[0], g.n_embd);
    if (ge && ge->n_dims == 3) {
        want("gate_exps ne0 (in)", ge->dims[0], g.n_embd);
        want("gate_exps ne1 (ff)", ge->dims[1], g.n_ff_exp);
        want("gate_exps ne2 (exp)", ge->dims[2], g.n_expert);
    }
    if (ue && ue->n_dims == 3) {
        want("up_exps  ne0 (in)", ue->dims[0], g.n_embd);
        want("up_exps  ne1 (ff)", ue->dims[1], g.n_ff_exp);
        want("up_exps  ne2 (exp)", ue->dims[2], g.n_expert);
    }
    if (de && de->n_dims == 3) {
        want("down_exps ne0 (ff)", de->dims[0], g.n_ff_exp);
        want("down_exps ne2 (exp)", de->dims[2], g.n_expert);
    }
    if (gi && gi->n_dims == 2) want("gate_inp ne1 (exp)", gi->dims[1], g.n_expert);
    /* The conv runs over TWO streams (the delta net's k and v), so its channel count is 2 * inner_size -- which is
     * what include/wubu_qwen4_layer.h documents as conv_dim 8192. Deriving it from ssm.inner_size alone was my
     * error, not the file's: the first run of this probe reported the mismatch and the header was right. */
    if (cn && cn->n_dims >= 2) want("ssm_conv1d ne1 (2*inner)", cn->dims[1], 2 * g.conv_dim);
    if (sa && (sa->n_dims == 1 || sa->n_dims == 2)) want("ssm_a ne0 (heads)", sa->dims[0], g.n_v_head);

    /* The 7 full-attention layers (every 4th, so blk.3) carry a different tensor set: no ssm_*, real q/k/v. */
    printf("\nblk.3 (full attention) for contrast:\n");
    static const char *fattn[] = { "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                   "attn_q_norm.weight", "attn_k_norm.weight" };
    for (size_t i = 0; i < sizeof(fattn) / sizeof(fattn[0]); ++i) {
        char name[160], rows[72] = "";
        snprintf(name, sizeof name, "blk.3.%s", fattn[i]);
        gguf_tensor_info *t = gguf_find_tensor(ctx, name);
        if (!t) { printf("  %-24s MISSING\n", fattn[i]); continue; }
        for (int d = (int)t->n_dims - 1; d >= 0; --d) {
            char one[24];
            snprintf(one, sizeof one, "%s%lld", d == (int)t->n_dims - 1 ? "" : "x", (long long)t->dims[d]);
            strncat(rows, one, sizeof rows - strlen(rows) - 1);
        }
        printf("  %-24s %-8s [%s]\n", fattn[i], tname(t->ggml_type), rows);
    }

    printf("\n%s (%d mismatch%s)\n", nfail ? "BIND FAILED" : "BIND OK", nfail, nfail == 1 ? "" : "es");
    return nfail ? 1 : 0;
}
