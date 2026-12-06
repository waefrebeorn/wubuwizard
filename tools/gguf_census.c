/*
 * gguf_census -- one descriptor for any GGUF, so the loader stops being model-shaped.
 *
 * The zoo doctrine (skills: wubu-model-zoo) says ingest is b -> a: normalise the shipped file once, then stop branching
 * on the source format. What made the engine myopic was not the kernels -- the tree owns SSM, MoE, shared experts and
 * hyper-connections -- it was that `wubu_inkling2_load` demands Inkling's tensor names by construction. This tool
 * prints the descriptor that a generic loader needs, derived from the header and the tensor families rather than from
 * a hardcoded config, and it drives the type table from elements-per-block rather than from the format's name.
 *
 * usage: gguf_census <file.gguf> [--json]
 *
 * Exit: 0 census printed, 2 usage, 3 open failed.
 */
#include "gguf_reader.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* KV lookup with the architecture prefix, because a GGUF names its own geometry as "<arch>.<field>" and the arch is
 * the first thing we read. A model whose arch we do not recognise still censuses: the fields come back as the values
 * the file states, never as defaults that would describe Inkling. */
static int64_t kv(gguf_ctx *ctx, const char *arch, const char *field, int64_t dflt)
{
    char key[160];
    snprintf(key, sizeof key, "%s.%s", arch, field);
    return gguf_read_kv_i64(ctx, key, dflt);
}

/* Every layer's kind, from the tensor families it actually carries. This is the probe the revolver doctrine asks for:
 * the model states its own shape, the code stops assuming one. */
enum { K_ATTN = 1, K_SSM = 2, K_MOE = 4, K_SHEXP = 8, K_HC = 16, K_LOOP = 32 };

static unsigned layer_kind(const gguf_ctx *ctx, int l)
{
    unsigned k = 0;
    const char *fam[] = { "attn_", "ssm_", "ffn_", "", "hc_", "loop_" };
    (void) fam;
    for (int i = 0; i < ctx->n_tensors; ++i) {
        const char *n = ctx->tensors[i].name;
        int blk = -1, off = 0;
        if (sscanf(n, "blk.%d.%n", &blk, &off) != 1 || blk != l) continue;
        const char *rest = n + off;
        if (!strncmp(rest, "ssm_", 4)) k |= K_SSM;
        if (!strncmp(rest, "attn_", 5)) k |= K_ATTN;
        if (!strncmp(rest, "hc_", 3)) k |= K_HC;
        if (!strncmp(rest, "loop_", 5)) k |= K_LOOP;
        if (strstr(rest, "_exps")) k |= K_MOE;
        if (strstr(rest, "shexp")) k |= K_SHEXP;
    }
    return k;
}

int main(int argc, char **argv)
{
    const int json = argc > 2 && !strcmp(argv[2], "--json");
    if (argc < 2) { fprintf(stderr, "usage: %s <file.gguf> [--json]\n", argv[0]); return 2; }
    gguf_ctx *ctx = gguf_open(argv[1]);
    if (!ctx) { fprintf(stderr, "FAIL: cannot open %s\n", argv[1]); return 3; }

    /* Convention-agnostic: this reader has callers that treat 0 as success and callers that treat 1 as success, and
     * the census must not inherit either. Read, then judge by the buffer. */
    char arch[64] = "";
    gguf_kv_get_str(ctx, "general.architecture", arch, sizeof arch);
    if (!arch[0]) snprintf(arch, sizeof arch, "?");
    const char *a = arch;

    const int64_t n_layer = kv(ctx, a, "block_count", 0);
    const int64_t d_model = kv(ctx, a, "embedding_length", 0);
    const int64_t n_head  = kv(ctx, a, "attention.head_count", 0);
    const int64_t n_kv    = kv(ctx, a, "attention.head_count_kv", 0);
    const int64_t n_ff    = kv(ctx, a, "feed_forward_length", 0);
    const int64_t n_exp   = kv(ctx, a, "expert_count", 0);
    const int64_t n_used  = kv(ctx, a, "expert_used_count", 0);
    const int64_t ctx_len = kv(ctx, a, "context_length", 0);
    const int64_t vocab   = gguf_tokenizer_token_count(ctx);

    /* Type table keyed by BLOCK LAYOUT, not by name: two formats with the same elements-per-block and the same bytes
     * take the same kernel, and a format we have never seen appears here with its own numbers instead of vanishing. */
    struct { int ty; long n; } types[64];
    int n_types = 0;
    for (int i = 0; i < ctx->n_tensors; ++i) {
        const int ty = (int) ctx->tensors[i].ggml_type;
        int j = 0;
        while (j < n_types && types[j].ty != ty) ++j;
        if (j == n_types && n_types < 64) { types[n_types].ty = ty; types[n_types].n = 0; ++n_types; }
        if (j < n_types) types[j].n++;
    }

    int n_kinds[6] = { 0 };   /* attn, ssm, moe, shexp, hc, loop -- how many layers carry each */
    for (int l = 0; l < n_layer; ++l) {
        const unsigned k = layer_kind(ctx, l);
        if (k & K_ATTN) n_kinds[0]++;
        if (k & K_SSM)  n_kinds[1]++;
        if (k & K_MOE)  n_kinds[2]++;
        if (k & K_SHEXP) n_kinds[3]++;
        if (k & K_HC)   n_kinds[4]++;
        if (k & K_LOOP) n_kinds[5]++;
    }

    /* --dims <substr>: every tensor whose name contains <substr>, with its true shape. Loader work needs this before
     * any binding is written: a FUSED tensor (qwen4's ssm_beta_alpha, attn_qkv_gate) answers two roles from one shape,
     * and resolving it twice without knowing that reads half a weight as the whole of one. */
    if (argc > 2 && !strcmp(argv[2], "--dims")) {
        const char *want = argc > 3 ? argv[3] : "";
        for (int i = 0; i < ctx->n_tensors; ++i) {
            const gguf_tensor_info *t = &ctx->tensors[i];
            if (want[0] && !strstr(t->name, want)) continue;
            printf("%-44s ty=%-3d dims=[", t->name, (int) t->ggml_type);
            for (int k = 0; k < t->n_dims; ++k) printf("%s%lld", k ? "," : "", (long long) t->dims[k]);
            printf("]\n");
        }
        gguf_close(ctx);
        return 0;
    }

    if (json) {
        printf("{\"file\":\"%s\",\"arch\":\"%s\",\"tensors\":%lld,\"n_layer\":%lld,\"d_model\":%lld,"
               "\"n_head\":%lld,\"n_head_kv\":%lld,\"n_ff\":%lld,\"n_expert\":%lld,\"n_expert_used\":%lld,"
               "\"context\":%lld,\"vocab\":%lld,\"layers_attn\":%d,\"layers_ssm\":%d,\"layers_moe\":%d,"
               "\"layers_shexp\":%d,\"layers_hc\":%d,\"layers_loop\":%d,\"types\":[",
               argv[1], arch, (long long) ctx->n_tensors, (long long) n_layer, (long long) d_model, (long long) n_head,
               (long long) n_kv, (long long) n_ff, (long long) n_exp, (long long) n_used, (long long) ctx_len,
               (long long) vocab, n_kinds[0], n_kinds[1], n_kinds[2], n_kinds[3], n_kinds[4], n_kinds[5]);
        for (int i = 0; i < n_types; ++i) {
            const int el = gguf_block_elems(types[i].ty), by = gguf_block_bytes(types[i].ty);
            printf("%s{\"ty\":%d,\"tensors\":%ld,\"block_elems\":%d,\"block_bytes\":%d,\"bits_per_weight\":%.3f}",
                   i ? "," : "", types[i].ty, types[i].n, el, by, el ? 8.0 * by / el : 0.0);
        }
        printf("]}\n");
    } else {
        printf("arch=%s tensors=%lld\n", arch, (long long) ctx->n_tensors);
        printf("geometry: n_layer=%lld d_model=%lld heads=%lld kv_heads=%lld ffn=%lld experts=%lld used=%lld "
               "ctx=%lld vocab=%lld\n", (long long) n_layer, (long long) d_model, (long long) n_head,
               (long long) n_kv, (long long) n_ff, (long long) n_exp, (long long) n_used,
               (long long) ctx_len, (long long) vocab);
        printf("kinds: attn=%d ssm=%d moe=%d shared_expert=%d hyperconn=%d loop=%d (of %lld layers)\n",
               n_kinds[0], n_kinds[1], n_kinds[2], n_kinds[3], n_kinds[4], n_kinds[5], (long long) n_layer);
        printf("types (block layout, not name):\n");
        for (int i = 0; i < n_types; ++i) {
            const int el = gguf_block_elems(types[i].ty), by = gguf_block_bytes(types[i].ty);
            printf("  ty=%-3d tensors=%-4ld block=%d elem / %d bytes = %.3f bits per weight\n",
                   types[i].ty, types[i].n, el, by, el ? 8.0 * by / el : 0.0);
        }
    }
    gguf_close(ctx);
    return 0;
}
