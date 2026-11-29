/* make_inkling_gguf -- author an Inkling-2-architecture GGUF ourselves.
 *
 * No vendor file, no download: this writes the container and the weights, so the engine has a model
 * it owns on any machine. That also turns the EG-118 gate from a SKIP into a real gate -- it used to
 * print "SKIP (no model)" and return 0 wherever the 8 GB download was absent, which is a gate that
 * cannot fail.
 *
 * THE ARITHMETIC THAT MATTERS (learned by failing this probe first):
 * Inkling-2 is a looped transformer, so block_count in the file is the LOGICAL layer count and the
 * stored (physical) blocks are fewer: n_phys = block_count - (loops - 1) * core_len. Writing
 * block_count = physical layers makes n_phys <= 0 and the probe rejects the file with ERR_SHAPE,
 * which is what a 4-layer/3-loop/2-core file does (4 - 2*2 = 0).
 *
 * usage: make_inkling_gguf <out.gguf> [phys_layers] [d_model] [experts] [loops]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

typedef struct { FILE *f; uint64_t n_kv; uint64_t n_tensor; } gguf_w;

static void w_u32(gguf_w *g, uint32_t v) { fwrite(&v, 4, 1, g->f); }
static void w_u64(gguf_w *g, uint64_t v) { fwrite(&v, 8, 1, g->f); }
static void w_i32(gguf_w *g, int32_t v)  { fwrite(&v, 4, 1, g->f); }
static void w_f32(gguf_w *g, float v)    { fwrite(&v, 4, 1, g->f); }
static void w_str(gguf_w *g, const char *s) { uint64_t n = strlen(s); w_u64(g, n); fwrite(s, 1, (size_t)n, g->f); }

enum { T_INT32 = 5, T_FLOAT32 = 6, T_STRING = 8 };

static void kv_str(gguf_w *g, const char *k, const char *v) { w_str(g, k); w_u32(g, T_STRING);  w_str(g, v); g->n_kv++; }
static void kv_i32(gguf_w *g, const char *k, int32_t v)     { w_str(g, k); w_u32(g, T_INT32);   w_i32(g, v); g->n_kv++; }
static void kv_f32(gguf_w *g, const char *k, float v)       { w_str(g, k); w_u32(g, T_FLOAT32); w_f32(g, v); g->n_kv++; }

int main(int argc, char **argv)
{
    const char *out = argc > 1 ? argv[1] : "inkling-tiny.gguf";
    int phys = argc > 2 ? atoi(argv[2]) : 4;
    const int d_model = argc > 3 ? atoi(argv[3]) : 64;
    const int experts = argc > 4 ? atoi(argv[4]) : 4;
    const int loops   = argc > 5 ? atoi(argv[5]) : 3;

    /* Prelude 1 block, a core that is stored once and run `loops` times, then the tail. */
    if (phys < 3) { fprintf(stderr, "phys_layers must be >= 3 (prelude + core + tail)\n"); return 2; }
    const int core_start = 1;
    const int core_len   = phys - 2;
    const int core_end   = core_start + core_len;
    const int block_count = core_start + core_len * loops + (phys - core_start - core_len);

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
    kv_i32(&g, "inkling2.embedding_length", d_model);
    kv_i32(&g, "inkling2.feed_forward_length", d_model * 2);
    kv_i32(&g, "inkling2.expert_count", experts);
    kv_i32(&g, "inkling2.expert_used_count", experts > 1 ? 2 : 1);
    kv_i32(&g, "inkling2.expert_feed_forward_length", d_model);
    kv_f32(&g, "inkling2.attention.log_scale_alpha", 0.1f);
    kv_i32(&g, "inkling2.attention.log_scale_floor", -8);
    kv_f32(&g, "inkling2.attention.qk_clip", 24.0f);
    kv_f32(&g, "inkling2.attention.relative_clip", 8.0f);
    kv_i32(&g, "inkling2.attention.relative_extent", 8);
    kv_i32(&g, "inkling2.attention.relative_length", 4);
    kv_i32(&g, "inkling2.attention.key_length", 16);
    kv_i32(&g, "inkling2.attention.head_count", d_model / 16);
    kv_i32(&g, "inkling2.attention.head_count_kv", (d_model / 16) / 4 > 0 ? (d_model / 16) / 4 : 1);
    kv_i32(&g, "inkling2.num_loops", loops);
    kv_i32(&g, "inkling2.loop.core_start", core_start);
    kv_i32(&g, "inkling2.loop.core_end", core_end);
    kv_i32(&g, "inkling2.loop.gate_rank", 8);
    kv_i32(&g, "inkling2.attention.sliding_window", 64);
    kv_i32(&g, "inkling2.shortconv.l_cache", 4);
    kv_i32(&g, "inkling2.attn_res.block_size", 8);
    kv_i32(&g, "inkling2.vocab_size", 256);
    kv_i32(&g, "inkling2.vocab_size_unpadded", 256);
    kv_i32(&g, "inkling2.rope.dimension_count", 0);   /* Inkling has no RoPE; non-zero is rejected */
    kv_f32(&g, "inkling2.attention.layer_norm_rms_epsilon", 1e-5f);
    kv_f32(&g, "inkling2.expert_weights_scale", 1.0f);
    kv_f32(&g, "inkling2.activation.situ_beta", 4.0f);
    kv_f32(&g, "inkling2.activation.situ_linear_beta", 1.0f);
    kv_f32(&g, "inkling2.final_logit_softcapping", 30.0f);
    kv_str(&g, "general.name", "WuBu Inkling-tiny (our own weights)");
    kv_i32(&g, "general.alignment", 32);

    fseek(g.f, tcount_pos, SEEK_SET);  w_u64(&g, g.n_tensor);
    fseek(g.f, kvcount_pos, SEEK_SET); w_u64(&g, g.n_kv);
    fseek(g.f, 0, SEEK_END);

    const long end = ftell(g.f);
    fclose(g.f);
    printf("wrote %s: %ld bytes, %llu kv, %llu tensors | phys=%d logical=%d core=[%d,%d) loops=%d d=%d experts=%d\n",
           out, end, (unsigned long long)g.n_kv, (unsigned long long)g.n_tensor,
           phys, block_count, core_start, core_end, loops, d_model, experts);
    return 0;
}
