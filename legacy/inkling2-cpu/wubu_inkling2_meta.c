/* wubu_inkling2_meta.c -- Inkling-2 GGUF probe and tensor map. Strict C11.
 *
 * Step 1 of the six in docs/research/inkling2-gguf-inventory.md: no forward pass
 * yet, just the metadata contract and the tensor slots the forward will need,
 * validated against the file instead of assumed.
 */
#include "wubu_inkling2.h"
#include "gguf_reader.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The gguf_kv_get_* helpers return 1 on success and 0 when the key is absent
 * (or has the wrong type) - a detail worth stating because it is inverted
 * relative to the file-level gguf_read_* conventions. */
/* TWO NAMESPACES, ONE MODEL. The engine was written against a locally respelled file ("inkling2." +
 * "num_loops"/"loop.core_start"/"loop.core_end"). The published Inkling-2-Mini GGUF names its
 * architecture "inkling2_loop" and calls the same three keys loop.count / loop.start / loop.end. Same
 * values, same model -- a prefix and a rename, nothing semantic. Reading only the local spelling meant
 * the published file failed the probe with ERR_ARCH on a box whose only model is the published one.
 *
 * So every lookup tries, in order: the local key, the published prefix with the same suffix, then the
 * published prefix with its own name for the key. One table, no second parser. */
static const struct { const char *local, *published; } k_alias[] = {
    { "inkling2.num_loops",     "inkling2_loop.loop.count" },
    { "inkling2.loop.core_start","inkling2_loop.loop.start" },
    { "inkling2.loop.core_end",  "inkling2_loop.loop.end" },
    { "inkling2.loop.gate_rank", "inkling2_loop.loop.gate_rank" },
};
#define K_ALIAS_N ((int)(sizeof k_alias / sizeof k_alias[0]))

static int kv_alt(gguf_ctx *ctx, const char *key, char *buf, size_t cap)
{
    for (int i = 0; i < K_ALIAS_N; ++i)
        if (strcmp(key, k_alias[i].local) == 0) { snprintf(buf, cap, "%s", k_alias[i].published); return 1; }
    if (strncmp(key, "inkling2.", 9) == 0) { snprintf(buf, cap, "inkling2_loop.%s", key + 9); return 1; }
    return 0;
}

static int kv_i32(gguf_ctx *ctx, const char *key, int *out)
{
    if (gguf_kv_get_i32(ctx, key, out) != 0) return 1;
    char alt[96];
    return kv_alt(ctx, key, alt, sizeof alt) && gguf_kv_get_i32(ctx, alt, out) != 0;
}

static int kv_f32(gguf_ctx *ctx, const char *key, float *out)
{
    if (gguf_kv_get_f32(ctx, key, out) != 0) return 1;
    char alt[96];
    return kv_alt(ctx, key, alt, sizeof alt) && gguf_kv_get_f32(ctx, alt, out) != 0;
}

/* Qwen4Exp ("qwen4exp"): a different architecture that shares this engine's quant kernels and llama-style tensor names but not its
 * attention semantics. Two things make the Inkling probe unusable as-is: the key namespace is qwen4exp.*, and every Inkling-only
 * knob (situ betas, relative bias, loop core, log-scale alpha, shortconv, attn_res) is absent while RoPE -- which Inkling rejects
 * outright -- is present.
 *
 * The values filled in below for those absent knobs are INERT PLACEHOLDERS chosen so the loader can proceed to tensor binding and
 * report the next real blocker. They are not numerically meaningful and nothing here should be used to run inference: the recurrent
 * (gated delta net) layers, mRoPE, the shared expert, hyper-connections and the PLE tables have no implementation in this engine yet.
 * See docs/QWEN4EXP-ARCH.md. */
static int probe_qwen4exp(gguf_ctx *ctx, wubu_inkling2_cfg_t *cfg)
{
    int64_t nm = 0;
    /* Each key reports itself when it cannot be read: a probe that only says "missing" costs a rebuild to diagnose. */
#define Q4_I32(key, field) do { if (!kv_i32(ctx, key, &cfg->field)) { \
        if (getenv("IN2_Q4_DBG")) fprintf(stderr, "q4probe: missing %s\n", key); \
        return WUBU_INKLING2_ERR_MISSING; } } while (0)
#define Q4_F32(key, field) do { if (!kv_f32(ctx, key, &cfg->field)) { \
        if (getenv("IN2_Q4_DBG")) fprintf(stderr, "q4probe: missing %s\n", key); \
        return WUBU_INKLING2_ERR_MISSING; } } while (0)
    Q4_I32("qwen4exp.block_count", n_layer);
    Q4_I32("qwen4exp.embedding_length", d_model);
    Q4_I32("qwen4exp.expert_count", n_expert);
    Q4_I32("qwen4exp.expert_used_count", n_expert_used);
    Q4_I32("qwen4exp.expert_feed_forward_length", d_ff_expert);
    Q4_I32("qwen4exp.attention.head_count", n_head);
    Q4_I32("qwen4exp.attention.head_count_kv", n_kv_head);
    Q4_I32("qwen4exp.attention.key_length", head_dim);
    Q4_I32("qwen4exp.rope.dimension_count", rope_dim);
    Q4_F32("qwen4exp.attention.layer_norm_rms_epsilon", rms_eps);

    /* The shared expert is the only always-on FFN, and it is the same width as a routed expert. */
    if (!kv_i32(ctx, "qwen4exp.expert_shared_feed_forward_length", &cfg->d_ff))
        cfg->d_ff = cfg->d_ff_expert;

    gguf_tensor_info *te = gguf_find_tensor(ctx, "token_embd.weight");
    if (getenv("IN2_Q4_DBG")) {
        fprintf(stderr, "q4probe: d_ff=%d token_embd=%p dims=%d n_tensors=%lld\n", cfg->d_ff, (void *)te,
                te ? te->n_dims : -1, (long long)ctx->n_tensors);
        if (!te && ctx->n_tensors > 0)
            fprintf(stderr, "q4probe: t[0]='%s' t[last]='%s'\n", ctx->tensors[0].name,
                    ctx->tensors[ctx->n_tensors - 1].name);
    }
    if (!te || te->n_dims != 2) return WUBU_INKLING2_ERR_SHAPE;
    nm = te->dims[1];
    if (getenv("IN2_Q4_DBG")) fprintf(stderr, "q4probe: vocab=%lld head_dim=%d n_head=%d nkv=%d layers=%d\n",
                                       (long long)nm, cfg->head_dim, cfg->n_head, cfg->n_kv_head, cfg->n_layer);
    if (nm <= 0 || nm > 0x7fffffff) return WUBU_INKLING2_ERR_SHAPE;
    cfg->vocab_size = cfg->vocab_size_unpadded = (int)nm;

    /* No loop structure: the 41 blocks are 41 distinct stored blocks. */
    cfg->n_loops = 1;
    cfg->loop_core_start = 0;
    cfg->loop_core_end = cfg->n_layer;
    cfg->loop_gate_rank = 0;

    /* Inert placeholders for the Inkling-only knobs (see the comment above). */
    cfg->log_scale_alpha = 1.0f;
    cfg->log_scale_floor = 0;
    cfg->qk_clip = 0.0f;
    cfg->rel_clip = 0.0f;
    cfg->rel_extent = 0;
    cfg->rel_length = 0;
    cfg->swa_window = 0;
    cfg->conv_lcache = 0;
    cfg->attn_res_block = 1;
    cfg->expert_weights_scale = 1.0f;
    cfg->situ_beta = 0.0f;
    cfg->situ_linear_beta = 0.0f;
    cfg->logit_softcap = 0.0f;

    if (cfg->n_layer <= 0 || cfg->d_model <= 0 || cfg->head_dim <= 0) return WUBU_INKLING2_ERR_SHAPE;
    if (cfg->n_head <= 0 || cfg->n_kv_head <= 0) return WUBU_INKLING2_ERR_SHAPE;
    cfg->n_layer_phys = cfg->n_layer;   /* one stored block per logical layer */
    return WUBU_INKLING2_OK;
}

int wubu_inkling2_probe(gguf_ctx *ctx, wubu_inkling2_cfg_t *cfg)
{
    if (!ctx || !cfg) return WUBU_INKLING2_ERR_ARCH;
    memset(cfg, 0, sizeof(*cfg));

    char arch[64] = {0};
    if (gguf_kv_get_str(ctx, "general.architecture", arch, sizeof(arch)) == 0) return WUBU_INKLING2_ERR_ARCH;
    if (getenv("IN2_Q4_DBG")) fprintf(stderr, "probe: arch='%s'\n", arch);
    if (strcmp(arch, "qwen4exp") == 0) return probe_qwen4exp(ctx, cfg);
    /* Both published spellings of this architecture; the rest of the probe reads either namespace. */
    if (strcmp(arch, "inkling2") != 0 && strcmp(arch, "inkling2_loop") != 0) return WUBU_INKLING2_ERR_ARCH;

    /* Every key below is required: a missing one is a load failure, not a default. */
    if (!kv_i32(ctx, "inkling2.block_count", &cfg->n_layer) ||
        !kv_i32(ctx, "inkling2.embedding_length", &cfg->d_model) ||
        !kv_i32(ctx, "inkling2.feed_forward_length", &cfg->d_ff) ||
        !kv_i32(ctx, "inkling2.expert_count", &cfg->n_expert) ||
        !kv_i32(ctx, "inkling2.expert_used_count", &cfg->n_expert_used) ||
        !kv_i32(ctx, "inkling2.expert_feed_forward_length", &cfg->d_ff_expert) ||
        !kv_f32(ctx, "inkling2.attention.log_scale_alpha", &cfg->log_scale_alpha) ||
        !kv_i32(ctx, "inkling2.attention.log_scale_floor", &cfg->log_scale_floor) ||
        !kv_f32(ctx, "inkling2.attention.qk_clip", &cfg->qk_clip) ||
        !kv_f32(ctx, "inkling2.attention.relative_clip", &cfg->rel_clip) ||
        !kv_i32(ctx, "inkling2.attention.relative_extent", &cfg->rel_extent) ||
        !kv_i32(ctx, "inkling2.attention.relative_length", &cfg->rel_length) ||
        !kv_i32(ctx, "inkling2.attention.key_length", &cfg->head_dim) ||
        !kv_i32(ctx, "inkling2.num_loops", &cfg->n_loops) ||
        !kv_i32(ctx, "inkling2.loop.core_start", &cfg->loop_core_start) ||
        !kv_i32(ctx, "inkling2.loop.core_end", &cfg->loop_core_end) ||
        !kv_i32(ctx, "inkling2.loop.gate_rank", &cfg->loop_gate_rank) ||
        !kv_i32(ctx, "inkling2.attention.sliding_window", &cfg->swa_window) ||
        !kv_i32(ctx, "inkling2.shortconv.l_cache", &cfg->conv_lcache) ||
        !kv_i32(ctx, "inkling2.attn_res.block_size", &cfg->attn_res_block) ||
        !kv_i32(ctx, "inkling2.vocab_size", &cfg->vocab_size) ||
        !kv_i32(ctx, "inkling2.vocab_size_unpadded", &cfg->vocab_size_unpadded) ||
        !kv_i32(ctx, "inkling2.rope.dimension_count", &cfg->rope_dim))
        return WUBU_INKLING2_ERR_MISSING;

    if (!kv_f32(ctx, "inkling2.attention.layer_norm_rms_epsilon", &cfg->rms_eps) ||
        !kv_f32(ctx, "inkling2.expert_weights_scale", &cfg->expert_weights_scale) ||
        !kv_f32(ctx, "inkling2.activation.situ_beta", &cfg->situ_beta) ||
        !kv_f32(ctx, "inkling2.activation.situ_linear_beta", &cfg->situ_linear_beta) ||
        !kv_f32(ctx, "inkling2.final_logit_softcapping", &cfg->logit_softcap))
        return WUBU_INKLING2_ERR_MISSING;

    /* Inkling has no RoPE; a non-zero value here means the file is a different
     * architecture generation and the relative-bias path would be wrong. */
    if (cfg->rope_dim != 0) return WUBU_INKLING2_ERR_SHAPE;

    if (cfg->n_layer <= 0 || cfg->d_model <= 0 || cfg->head_dim <= 0) return WUBU_INKLING2_ERR_SHAPE;
    /* Head counts come from the file when published (they are not derivable from
     * d_model: q is 3072 wide for a 2304-wide model = 24 heads of 128). */
    if (!kv_i32(ctx, "inkling2.attention.head_count", &cfg->n_head) || cfg->n_head <= 0) {
        int64_t qw = 0;
        gguf_tensor_info *tq = gguf_find_tensor(ctx, "blk.0.attn_q.weight");
        if (!tq || tq->n_dims != 2) return WUBU_INKLING2_ERR_SHAPE;
        qw = tq->dims[1];
        cfg->n_head = (int)(qw / cfg->head_dim);
    }
    if (!kv_i32(ctx, "inkling2.attention.head_count_kv", &cfg->n_kv_head) || cfg->n_kv_head <= 0) {
        gguf_tensor_info *tk = gguf_find_tensor(ctx, "blk.0.attn_k.weight");
        if (!tk || tk->n_dims != 2) return WUBU_INKLING2_ERR_SHAPE;
        cfg->n_kv_head = (int)(tk->dims[1] / cfg->head_dim);
    }
    if (cfg->n_head <= 0 || cfg->n_kv_head <= 0) return WUBU_INKLING2_ERR_SHAPE;

    if (cfg->loop_core_end <= cfg->loop_core_start || cfg->n_loops < 1)
        return WUBU_INKLING2_ERR_SHAPE;

    /* The core layers are stored once and run n_loops times, so the number of physical blocks is
     * smaller than the logical count: 48 logical = 24 stored.
     *
     * TWO CONVENTIONS EXIST, and the published file uses the other one. A pure-logical block_count
     * (48 for this model) gives n_layer_phys = 48 - 2*12 = 24. The published Inkling-2-Mini GGUF
     * stores block_count = 24 -- the STORED count -- which under the logical reading gives 24 - 24 = 0
     * and ERR_SHAPE. That is exactly the inverse of the trap my own writer fell into, and both are the
     * same loop factor seen from opposite ends. So: read it as logical if that is coherent, otherwise
     * treat it as physical and derive the logical count. */
    const int core_len = cfg->loop_core_end - cfg->loop_core_start;
    int phys = cfg->n_layer - (cfg->n_loops - 1) * core_len;
    if (phys <= 0) {
        phys = cfg->n_layer;
        cfg->n_layer = phys + (cfg->n_loops - 1) * core_len;   /* logical, for the forward */
    }
    if (phys <= 0 || cfg->loop_core_end > phys) return WUBU_INKLING2_ERR_SHAPE;
    cfg->n_layer_phys = phys;

    return WUBU_INKLING2_OK;
}

int wubu_inkling2_phys_block(const wubu_inkling2_cfg_t *cfg, int il)
{
    if (!cfg || il < 0 || il >= cfg->n_layer) return -1;
    const int core_len = cfg->loop_core_end - cfg->loop_core_start;
    if (il < cfg->loop_core_start) return il;
    const int after = il - cfg->loop_core_start;
    if (after < core_len * cfg->n_loops) return cfg->loop_core_start + (after % core_len);
    return cfg->loop_core_end + (after - core_len * cfg->n_loops);
}

int wubu_inkling2_layer_tensor(gguf_ctx *ctx, int il, const char *family, char *buf, size_t cap)
{
    if (!ctx || !family || !buf || cap == 0) return 0;
    snprintf(buf, cap, "blk.%d.%s", il, family);
    return gguf_find_tensor(ctx, buf) ? 1 : 0;
}

int wubu_inkling2_global_tensor(gguf_ctx *ctx, const char *name, gguf_tensor_info **out)
{
    if (!ctx || !name || !out) return 0;
    gguf_tensor_info *t = gguf_find_tensor(ctx, name);
    if (!t) return 0;
    *out = t;
    return 1;
}

/* dims[0] is the innermost (row) dimension in GGUF, so the projections are
 * stored as (out_features, in_features): attn_q is (d_model, 2*d_model). */
/* Quant types present in Inkling GGUFs that this engine cannot decode yet. The
 * ids come from ggml's enum; 30 is BF16 in upstream ggml, 40/42 are the newer
 * 4-bit float family (project-maya documents NVFP4/MXFP4 for the same model).
 * Everything else in the file already has a dequantiser. */
static int inkling2_type_supported(int ggml_type)
{
    switch (ggml_type) {
    case GGML_TYPE_F32: case GGML_TYPE_F16: case GGML_TYPE_BF16:
    case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1:
    case GGML_TYPE_Q8_0: case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K:
    case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
    case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ1_M: case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS:
    case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ4_XS:
    case GGML_TYPE_IQ4_NL:
    /* 4-bit-float / 2-bit microscaling: NVFP4 (40) and Q2_0 (42) are what this
     * file's routed experts use; MXFP4 (39) is the same family. Decoders in
     * src/wubu_dequant_fp4.c, gated by test_eg119_fp4_upstream. */
    case 39: case 40: case 42:
        return 1;
    default:
        return 0;
    }
}

int wubu_inkling2_tensor_f32(gguf_ctx *ctx, const char *name, float *out,
                             int64_t max_elems, int64_t *n_out)
{
    if (!ctx || !name || !out) return WUBU_INKLING2_ERR_IO;
    gguf_tensor_info *t = gguf_find_tensor(ctx, name);
    if (!t) return WUBU_INKLING2_ERR_MISSING_TENSOR;
    if (!inkling2_type_supported(t->ggml_type)) return WUBU_INKLING2_ERR_UNKNOWN_TYPE;

    int64_t n = 1;
    for (int i = 0; i < t->n_dims; ++i) n *= t->dims[i];
    if (n <= 0 || n > max_elems) return WUBU_INKLING2_ERR_SHAPE;
    if (n_out) *n_out = n;

    const uint8_t *raw = NULL;
    uint8_t *owned = NULL;
    if (ctx->data_blob) {
        raw = (const uint8_t *)ctx->data_blob + t->data_offset;
    } else {
        const int64_t bytes = gguf_raw_size(t->ggml_type, n);
        if (bytes <= 0) return WUBU_INKLING2_ERR_UNKNOWN_TYPE;
        owned = (uint8_t *)malloc((size_t)bytes);
        if (!owned) return WUBU_INKLING2_ERR_IO;
        if (!gguf_read_raw_tensor(ctx, t, owned)) { free(owned); return WUBU_INKLING2_ERR_IO; }
        raw = owned;
    }
    gguf_dequantize(raw, t->ggml_type, n, out);
    free(owned);
    return 0;
}

static int check2(gguf_ctx *ctx, int il, const char *family, int64_t d0, int64_t d1,
                  int *problems, int *shown)
{
    char name[WUBU_GGUF_NAME_MAX];
    if (!wubu_inkling2_layer_tensor(ctx, il, family, name, sizeof(name))) {
        if (*problems < 8 && shown) { fprintf(stderr, "[INKLING2] missing %s\n", name); ++*shown; }
        ++*problems;
        return 0;
    }
    const gguf_tensor_info *t = gguf_find_tensor(ctx, name);
    if (t->n_dims != 2 || t->dims[0] != d0 || t->dims[1] != d1) {
        if (*problems < 8 && shown) {
            fprintf(stderr, "[INKLING2] %s dims %lldx%lld, want %lldx%lld\n", name,
                    (long long)t->dims[0], (long long)t->dims[1], (long long)d0, (long long)d1);
            ++*shown;
        }
        ++*problems;
        return 0;
    }
    return 1;
}

/* One family, two names in the wild: the original `loop_k_gain` and the shipped `loop_k_ctrl_gain`.
 * The loader (wubu_inkling2_load.c) already tries both; this checker only knew one, so a perfectly
 * valid model reported 36 "missing" tensors and the EG-118 gate went red once it was pointed at a
 * real GGUF instead of skipping on a hardcoded Windows path. */
static void check2_either(gguf_ctx *ctx, int il, const char *a, const char *b,
                          int64_t d0, int64_t d1, int *problems, int *shown)
{
    const int p0 = *problems, s0 = *shown;
    if (check2(ctx, il, a, d0, d1, problems, shown)) return;
    *problems = p0;   /* discard the first attempt: only report if BOTH names are absent */
    *shown = s0;
    check2(ctx, il, b, d0, d1, problems, shown);
}

static int check3(gguf_ctx *ctx, int il, const char *family,
                  int64_t d0, int64_t d1, int64_t d2, int *problems, int *shown)
{
    char name[WUBU_GGUF_NAME_MAX];
    if (!wubu_inkling2_layer_tensor(ctx, il, family, name, sizeof(name))) {
        if (*problems < 8 && shown) { fprintf(stderr, "[INKLING2] missing %s\n", name); ++*shown; }
        ++*problems;
        return 0;
    }
    const gguf_tensor_info *t = gguf_find_tensor(ctx, name);
    if (t->n_dims != 3 || t->dims[0] != d0 || t->dims[1] != d1 || t->dims[2] != d2) {
        if (*problems < 8 && shown) {
            fprintf(stderr, "[INKLING2] %s dims %lldx%lldx%lld, want %lldx%lldx%lld\n", name,
                    (long long)t->dims[0], (long long)t->dims[1], (long long)t->dims[2],
                    (long long)d0, (long long)d1, (long long)d2);
            ++*shown;
        }
        ++*problems;
        return 0;
    }
    return 1;
}

int wubu_inkling2_validate(gguf_ctx *ctx, const wubu_inkling2_cfg_t *cfg)
{
    if (!ctx || !cfg) return 1;
    int problems = 0, shown = 0;
    const int64_t D = cfg->d_model;
    const int64_t QD = (int64_t)cfg->n_head * cfg->head_dim;   /* 3072 for the 2304 model */
    const int64_t KVD = (int64_t)cfg->n_kv_head * cfg->head_dim;

    /* Iterate the STORED blocks; the loop expansion happens in the forward. */
    for (int il = 0; il < cfg->n_layer_phys; ++il) {
        check2(ctx, il, "attn_q.weight", D, QD, &problems, &shown);
        check2(ctx, il, "attn_k.weight", D, KVD, &problems, &shown);
        check2(ctx, il, "attn_v.weight", D, KVD, &problems, &shown);
        check2(ctx, il, "attn_output.weight", QD, D, &problems, &shown);
        check2(ctx, il, "attn_gate.weight", D, QD, &problems, &shown);
        check2(ctx, il, "attn_rel.weight", D, (int64_t)cfg->head_dim * 3, &problems, &shown);
        check2(ctx, il, "attn_rel_bias.weight", 16, cfg->swa_window, &problems, &shown);
        check2(ctx, il, "attn_sink_proj.weight", D, cfg->n_head, &problems, &shown);
        check2(ctx, il, "attn_k_conv.weight", cfg->conv_lcache, KVD, &problems, &shown);
        check2(ctx, il, "attn_v_conv.weight", cfg->conv_lcache, KVD, &problems, &shown);
        check2(ctx, il, "ffn_gate_inp.weight", D, cfg->n_expert, &problems, &shown);
        /* Routed experts are 3-D: [rows, cols, n_expert]. */
        check3(ctx, il, "ffn_down_exps.weight", cfg->d_ff_expert, D, cfg->n_expert,
               &problems, &shown);
        check3(ctx, il, "ffn_gate_up_exps.weight", D, 2 * (int64_t)cfg->d_ff_expert, cfg->n_expert,
               &problems, &shown);

        /* Loop gates exist only on the looped core. */
        if (il >= cfg->loop_core_start && il < cfg->loop_core_end) {
            check2_either(ctx, il, "loop_k_gain.weight", "loop_k_ctrl_gain.weight",
                          cfg->loop_gate_rank, D, &problems, &shown);
            check2_either(ctx, il, "loop_k_forget.weight", "loop_k_ctrl_forget.weight",
                          cfg->loop_gate_rank, D, &problems, &shown);
            check2_either(ctx, il, "loop_k_down.weight", "loop_k_ctrl_down.weight",
                          2 * D, cfg->loop_gate_rank, &problems, &shown);
        }
    }

    gguf_tensor_info *t = NULL;
    if (!wubu_inkling2_global_tensor(ctx, "token_embd.weight", &t) ||
        t->dims[0] != D || t->dims[1] != cfg->vocab_size) {
        fprintf(stderr, "[INKLING2] token_embd.weight missing or wrong dims\n");
        ++problems;
    }
    if (!wubu_inkling2_global_tensor(ctx, "output.weight", &t) ||
        t->dims[0] != D || t->dims[1] != cfg->vocab_size) {
        fprintf(stderr, "[INKLING2] output.weight missing or wrong dims\n");
        ++problems;
    }

    if (problems) fprintf(stderr, "[INKLING2] %d tensor problems (%d shown)\n", problems, shown);
    return problems;
}
