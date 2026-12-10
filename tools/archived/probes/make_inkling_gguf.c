/* make_inkling_gguf -- author an Inkling-2-architecture GGUF ourselves, weights included.
 *
 * No vendor file and no download: the container and the values are written here. That also turns the
 * engine's model gate from a SKIP (it printed "no model" and returned 0 wherever the 8 GB download was
 * absent -- a gate that cannot fail) into a real one: a model we wrote, loaded by the engine's own
 * probe and validated by its own tensor contract.
 *
 * TWO TRAPS, both hit for real before this file worked:
 *
 * 1. block_count in the file is the LOGICAL layer count. Inkling-2 is looped, so the stored blocks are
 *    n_phys = block_count - (loops - 1) * core_len. Writing the physical count makes n_phys <= 0 and the
 *    probe rejects the file with ERR_SHAPE (a 4-layer / 3-loop / 2-core file gives 4 - 2*2 = 0).
 * 2. Dims are in the order wubu_inkling2_validate() checks them -- dims[0], dims[1], dims[2] exactly as
 *    written there. Routed experts are 3-D; the loop gates exist only on the core.
 *
 * 3. validate() IS NOT THE LOAD CONTRACT. A file can report "tensor map problems=0" and still fail
 *    wubu_inkling2_load(), because the loader resolves ~30 families per block and validate() checks 15.
 *    The full per-block requirement, enumerated from the loader itself, is what this writer still owes:
 *      required : attn_norm(D)[optional on full-attn blocks], attn_q, attn_k, attn_v, attn_output,
 *                 attn_gate, attn_rel, attn_rel_bias, attn_q_clip, attn_rel_clip, attn_sink_proj,
 *                 attn_k_conv, attn_v_conv, attn_post_conv, ffn_norm(D), ffn_gate_up_exps,
 *                 ffn_down_exps, ffn_gate_inp, exp_probs_b.bias, ffn_post_conv, ffn_res_query,
 *                 attn_res_query (absent on block 0 by design)
 *      loop core:  loop_{attn,k,v,mlp}_{down,gain,forget}   (12 tensors; validate() checks only k)
 *      full-attn : attn_{q,k,v}_inp_norm, attn_{k,v}_conv_proj
 *      globals   : token_embd, output, output_norm, loop_res_query  (+ optional output_res_query,
 *                 loop_kv_res_query)
 *      optional  : ffn_gate_up_exps.scale, ffn_down_exps.scale (20 of 24 layers in the real model)
 *    Emitting these with the correct shapes is the next step; it is what stands between this file and a
 *    real forward pass on Linux.
 *
 * usage: make_inkling_gguf <out.gguf> [phys_layers] [d_model] [experts] [loops]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

typedef struct { FILE *f; uint64_t n_kv; } gguf_w;

typedef struct {
    char name[64];
    uint32_t n_dims;
    uint64_t dims[3];
    uint32_t type;     /* ggml type: 0 = F32, 42 = Q2_0 (64 elements, 18 bytes/block) */
    uint64_t offset;   /* relative to the data section, 32-byte aligned */
    uint64_t nelem;
} tensor_t;

static void w_u32(gguf_w *g, uint32_t v) { fwrite(&v, 4, 1, g->f); }
static void w_u64(gguf_w *g, uint64_t v) { fwrite(&v, 8, 1, g->f); }
static void w_i32(gguf_w *g, int32_t v)  { fwrite(&v, 4, 1, g->f); }
static void w_f32(gguf_w *g, float v)    { fwrite(&v, 4, 1, g->f); }
static void w_str(gguf_w *g, const char *s) { uint64_t n = strlen(s); w_u64(g, n); fwrite(s, 1, (size_t)n, g->f); }

enum { T_INT32 = 5, T_FLOAT32 = 6, T_STRING = 8 };
static void kv_str(gguf_w *g, const char *k, const char *v) { w_str(g, k); w_u32(g, T_STRING);  w_str(g, v); g->n_kv++; }
static void kv_i32(gguf_w *g, const char *k, int32_t v)     { w_str(g, k); w_u32(g, T_INT32);   w_i32(g, v); g->n_kv++; }
static void kv_f32(gguf_w *g, const char *k, float v)       { w_str(g, k); w_u32(g, T_FLOAT32); w_f32(g, v); g->n_kv++; }

#define MAX_TENSORS 512
static tensor_t T[MAX_TENSORS];
static int n_tensor;

/* Deterministic small weights: the same file every run, no RNG state to explain, finite at this width.
 * A test model exists to exercise code, not to produce quality. */
static float wval(uint64_t i, uint32_t kind)
{
    const uint64_t h = (i * 2654435761ull + kind * 40503ull) >> 7;
    const float u = (float)(h % 2000) / 1000.0f - 1.0f;   /* -1..1 */
    const float s = (kind == 2) ? 1.00f : (kind == 3 ? 0.10f : 0.02f);
    return u * s;
}

static uint64_t tensor_bytes(const tensor_t *t)
{
    if (t->type == 42) return (t->nelem / 64) * 18;   /* one f16 scale + 16 bytes of 2-bit codes */
    return t->nelem * 4;
}

static void add_typed(const char *fmt, int il, uint32_t type, uint64_t d0, uint64_t d1, uint64_t d2)
{
    if (n_tensor >= MAX_TENSORS) { fprintf(stderr, "too many tensors\n"); exit(2); }
    tensor_t *t = &T[n_tensor++];
    if (il >= 0) snprintf(t->name, sizeof(t->name), "blk.%d.%s", il, fmt);
    else         snprintf(t->name, sizeof(t->name), "%s", fmt);
    t->type = type;
    t->n_dims = d2 ? 3u : (d1 ? 2u : 1u);
    t->dims[0] = d0; t->dims[1] = d1; t->dims[2] = d2;
    t->nelem = d0 * (d1 ? d1 : 1) * (d2 ? d2 : 1);
}

static void add(const char *fmt, int il, uint64_t d0, uint64_t d1, uint64_t d2)
{
    add_typed(fmt, il, 0, d0, d1, d2);
}

/* f32 -> f16, round to nearest even. Needed because a Q2_0 block stores its scale as ggml_half. */
static uint16_t f32_to_f16(float f)
{
    uint32_t x; memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23) & 0xff) - 127 + 15;
    uint32_t man = x & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        man |= 0x800000u;
        const uint32_t shift = (uint32_t)(14 - exp);
        uint32_t h = man >> shift;
        if ((man >> (shift - 1)) & 1) h++;          /* round half up on the discarded bit */
        return (uint16_t)(sign | h);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    uint32_t h = (uint32_t)exp << 10 | (man >> 13);
    if ((man >> 12) & 1) h++;                        /* mantissa overflow rolls into the exponent */
    return (uint16_t)(sign | h);
}

static uint32_t kind_of(const char *name)
{
    if (strstr(name, "exps")) return 1;
    if (strstr(name, "token_embd") || strcmp(name, "output.weight") == 0) return 2;
    if (strstr(name, "attn_q") || strstr(name, "attn_k") || strstr(name, "attn_v") ||
        strstr(name, "attn_output") || strstr(name, "attn_gate")) return 0;
    return 3;
}

/* Q2_0 block: 64 values, one f16 scale, 16 bytes of 2-bit codes; value = (q - 1) * d. */
static void write_q2_0_block(FILE *f, const float *x, int n)
{
    float amax = 0.0f;
    for (int i = 0; i < n; ++i) { const float a = x[i] < 0 ? -x[i] : x[i]; if (a > amax) amax = a; }
    const float d = amax > 0 ? amax : 1.0f;
    const uint16_t dh = f32_to_f16(d);
    fwrite(&dh, 2, 1, f);
    unsigned char qs[16] = {0};
    for (int i = 0; i < n; ++i) {
        int q = (int)(x[i] / d + 0.5f) + 1;          /* (q-1) = round(x/d) */
        if (q < 0) q = 0;
        if (q > 3) q = 3;
        qs[i / 4] |= (unsigned char)(q << (2 * (i % 4)));
    }
    if (n < 16 * 4) memset(qs + (n + 3) / 4, 0, (size_t)(16 - (n + 3) / 4));
    fwrite(qs, 1, 16, f);
}

int main(int argc, char **argv)
{
    const char *out = argc > 1 ? argv[1] : "inkling-tiny.gguf";
    const int phys    = argc > 2 ? atoi(argv[2]) : 4;
    const int D       = argc > 3 ? atoi(argv[3]) : 64;
    const int experts = argc > 4 ? atoi(argv[4]) : 4;
    const int loops   = argc > 5 ? atoi(argv[5]) : 3;

    if (phys < 3) { fprintf(stderr, "phys_layers must be >= 3 (prelude + core + tail)\n"); return 2; }
    const int core_start = 1, core_len = phys - 2, core_end = core_start + core_len;
    const int block_count = core_start + core_len * loops + (phys - core_start - core_len);
    const int n_head = D / 16, n_kv_head = (n_head / 4) > 0 ? n_head / 4 : 1;
    const int head_dim = 16, QD = n_head * head_dim, KVD = n_kv_head * head_dim;
    const int swa = 64, conv = 4, gate_rank = 8, vocab = 256, d_ff_expert = D;

    for (int il = 0; il < phys; ++il) {
        add("attn_q.weight",           il, (uint64_t)D, (uint64_t)QD, 0);
        add("attn_k.weight",           il, (uint64_t)D, (uint64_t)KVD, 0);
        add("attn_v.weight",           il, (uint64_t)D, (uint64_t)KVD, 0);
        add("attn_output.weight",      il, (uint64_t)QD, (uint64_t)D, 0);
        add("attn_gate.weight",        il, (uint64_t)D, (uint64_t)QD, 0);
        add("attn_rel.weight",         il, (uint64_t)D, (uint64_t)head_dim * 3, 0);
        add("attn_rel_bias.weight",    il, 16u, (uint64_t)swa, 0);
        add("attn_sink_proj.weight",   il, (uint64_t)D, (uint64_t)n_head, 0);
        add("attn_k_conv.weight",      il, (uint64_t)conv, (uint64_t)KVD, 0);
        add("attn_v_conv.weight",      il, (uint64_t)conv, (uint64_t)KVD, 0);
        add("ffn_gate_inp.weight",     il, (uint64_t)D, (uint64_t)experts, 0);
        /* The loader requires these and validate() never checks them; shapes come from how the forward
         * uses each one, not from a guess: clips are indexed [h*head_dim + d] (fwd.c:1289), post-convs are
         * the conv_stream weight with l_cache rows and d channels, res-queries are a per-channel mix. */
        add("attn_norm.weight",        il, (uint64_t)D, 0, 0);
        add("ffn_norm.weight",         il, (uint64_t)D, 0, 0);
        add("attn_q_clip.weight",      il, (uint64_t)head_dim, (uint64_t)n_head, 0);
        add("attn_rel_clip.weight",    il, (uint64_t)head_dim, (uint64_t)n_head, 0);
        add("attn_post_conv.weight",   il, (uint64_t)conv, (uint64_t)D, 0);
        add("ffn_post_conv.weight",    il, (uint64_t)conv, (uint64_t)D, 0);
        add("ffn_res_query.weight",    il, (uint64_t)D, 0, 0);
        if (il >= 1) add("attn_res_query.weight", il, (uint64_t)D, 0, 0);   /* block 0 has none by design */
        add("exp_probs_b.bias",        il, (uint64_t)experts, 0, 0);
        /* The down projection is the tensor the real model stores as Q2_0 (type 42), so it is the honest
         * place to put a quantised tensor here: it exercises the decoder and the type routing instead of
         * leaving every kernel on the F32 path. */
        add_typed("ffn_down_exps.weight", il, 42, (uint64_t)d_ff_expert, (uint64_t)D, (uint64_t)experts);
        add("ffn_gate_up_exps.weight", il, (uint64_t)D, (uint64_t)(2 * d_ff_expert), (uint64_t)experts);
        if (il >= core_start && il < core_end) {
            /* Four slots, not one: the loop has a message gate per slot (attn/k/v/mlp), and validate()
             * only ever checked the k trio. */
            static const char *slots[4] = { "attn", "k", "v", "mlp" };
            for (int s = 0; s < 4; ++s) {
                char fam[48];
                snprintf(fam, sizeof fam, "loop_%s_gain.weight", slots[s]);
                add(fam, il, (uint64_t)gate_rank, (uint64_t)D, 0);
                snprintf(fam, sizeof fam, "loop_%s_forget.weight", slots[s]);
                add(fam, il, (uint64_t)gate_rank, (uint64_t)D, 0);
                snprintf(fam, sizeof fam, "loop_%s_down.weight", slots[s]);
                add(fam, il, (uint64_t)(2 * D), (uint64_t)gate_rank, 0);
            }
        }
    }
    add("token_embd.weight", -1, (uint64_t)D, (uint64_t)vocab, 0);
    add("output.weight",     -1, (uint64_t)D, (uint64_t)vocab, 0);
    add("output_norm.weight", -1, (uint64_t)D, 0, 0);
    add("loop_res_query.weight", -1, (uint64_t)D, 0, 0);

    const uint64_t align = 32;
    uint64_t off = 0;
    for (int i = 0; i < n_tensor; ++i) {
        off = (off + align - 1) / align * align;
        T[i].offset = off;
        off += tensor_bytes(&T[i]);
    }
    const uint64_t data_bytes = off;

    gguf_w g = {0};
    g.f = fopen(out, "wb");
    if (!g.f) { perror(out); return 1; }

    w_u32(&g, 0x46554747u);   /* "GGUF" */
    w_u32(&g, 3);
    const long tcount_pos = ftell(g.f);  w_u64(&g, 0);
    const long kvcount_pos = ftell(g.f); w_u64(&g, 0);

    /* Every key below is required by wubu_inkling2_probe(): a missing one is a load failure there, not
     * a default, so the writer has to match it exactly. */
    kv_str(&g, "general.architecture", "inkling2");
    kv_i32(&g, "inkling2.block_count", block_count);
    kv_i32(&g, "inkling2.embedding_length", D);
    kv_i32(&g, "inkling2.feed_forward_length", D * 2);
    kv_i32(&g, "inkling2.expert_count", experts);
    kv_i32(&g, "inkling2.expert_used_count", experts > 1 ? 2 : 1);
    kv_i32(&g, "inkling2.expert_feed_forward_length", d_ff_expert);
    kv_f32(&g, "inkling2.attention.log_scale_alpha", 0.1f);
    kv_i32(&g, "inkling2.attention.log_scale_floor", -8);
    kv_f32(&g, "inkling2.attention.qk_clip", 24.0f);
    kv_f32(&g, "inkling2.attention.relative_clip", 8.0f);
    kv_i32(&g, "inkling2.attention.relative_extent", 8);
    kv_i32(&g, "inkling2.attention.relative_length", 4);
    kv_i32(&g, "inkling2.attention.key_length", head_dim);
    kv_i32(&g, "inkling2.attention.head_count", n_head);
    kv_i32(&g, "inkling2.attention.head_count_kv", n_kv_head);
    kv_i32(&g, "inkling2.num_loops", loops);
    kv_i32(&g, "inkling2.loop.core_start", core_start);
    kv_i32(&g, "inkling2.loop.core_end", core_end);
    kv_i32(&g, "inkling2.loop.gate_rank", gate_rank);
    kv_i32(&g, "inkling2.attention.sliding_window", swa);
    kv_i32(&g, "inkling2.shortconv.l_cache", conv);
    kv_i32(&g, "inkling2.attn_res.block_size", 8);
    kv_i32(&g, "inkling2.vocab_size", vocab);
    kv_i32(&g, "inkling2.vocab_size_unpadded", vocab);
    kv_i32(&g, "inkling2.rope.dimension_count", 0);   /* Inkling has no RoPE; non-zero is rejected */
    kv_f32(&g, "inkling2.attention.layer_norm_rms_epsilon", 1e-5f);
    kv_f32(&g, "inkling2.expert_weights_scale", 1.0f);
    kv_f32(&g, "inkling2.activation.situ_beta", 4.0f);
    kv_f32(&g, "inkling2.activation.situ_linear_beta", 1.0f);
    kv_f32(&g, "inkling2.final_logit_softcapping", 30.0f);
    kv_str(&g, "general.name", "WuBu Inkling-tiny (our own weights)");
    kv_i32(&g, "general.alignment", (int32_t)align);

    for (int i = 0; i < n_tensor; ++i) {
        w_str(&g, T[i].name);
        w_u32(&g, T[i].n_dims);
        for (uint32_t d = 0; d < T[i].n_dims; ++d) w_u64(&g, T[i].dims[d]);
        w_u32(&g, T[i].type);
        w_u64(&g, T[i].offset);
    }

    fseek(g.f, tcount_pos, SEEK_SET);  w_u64(&g, (uint64_t)n_tensor);
    fseek(g.f, kvcount_pos, SEEK_SET); w_u64(&g, g.n_kv);
    fseek(g.f, 0, SEEK_END);
    while ((uint64_t)ftell(g.f) % align) fputc(0, g.f);

    const long data_start = ftell(g.f);
    for (int i = 0; i < n_tensor; ++i) {
        const long want = data_start + (long)T[i].offset;
        while (ftell(g.f) < want) fputc(0, g.f);
        const uint32_t k = kind_of(T[i].name);
        if (T[i].type == 42) {
            for (uint64_t b = 0; b + 64 <= T[i].nelem; b += 64) {
                float buf[64];
                for (int j = 0; j < 64; ++j) buf[j] = wval(b + (uint64_t)j, k);
                write_q2_0_block(g.f, buf, 64);
            }
        } else {
            for (uint64_t e = 0; e < T[i].nelem; ++e) {
                const float v = wval(e, k);
                fwrite(&v, 4, 1, g.f);
            }
        }
    }
    while (ftell(g.f) < data_start + (long)data_bytes) fputc(0, g.f);

    const long end = ftell(g.f);
    fclose(g.f);
    printf("wrote %s: %ld bytes | %d tensors, %llu kv | phys=%d logical=%d core=[%d,%d) loops=%d d=%d experts=%d data=%.1f KB\n",
           out, end, n_tensor, (unsigned long long)g.n_kv, phys, block_count,
           core_start, core_end, loops, D, experts, (double)data_bytes / 1024.0);
    return 0;
}
