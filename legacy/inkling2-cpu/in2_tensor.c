/* in2_tensor.c -- whole-tensor dequantisation, its once-cache, and the embedding gather.
 *
 * Split leaf 5 of wubu_inkling2_fwd.c, same method as leaves 1-4. This cluster was already
 * self-contained: the dequantise-once cache (in2_dq_tab), its byte budget, and every dq counter
 * are used nowhere else in the forward, and its only external inputs are the public read APIs
 * (wubu_inkling2_read_f32 / read_row_f32) plus g_force_cache, which stays defined in the forward
 * next to in2_dq_force_begin/end and is declared extern in the seam.
 *
 * Contracts preserved verbatim from the forward: in2_tensor_to_f32 returns a caller-owned copy
 * (cache hit = memcpy out, so every existing free() stays correct; IN2_DQ_CACHE on by default,
 * IN2_NO_DQ_CACHE disables, forced on inside borrow), in2_tensor_borrow returns the table's own
 * buffer and the caller must NEVER free it. The long comments on those two trades move with the
 * code -- they are measured (28 MB x 8 full-layer visits per token), not decoration.
 */
#define _GNU_SOURCE 1
#include "in2_fwd_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

/* Dequantise a whole tensor into f32. Caller frees. Returns NULL on failure. */
/* Dequantise-once cache for the dense weights.
 *
 * A dense weight never changes, yet in2_tensor_to_f32 re-dequantised it on EVERY layer visit: wq/wo/wgate are
 * 2304x3072 and wk/wv 2304x1024, so a layer pulls ~110 MB of floats through scalar dequantisation, and 24
 * layers x 3 passes = 72 visits do it again every token - roughly 8 GB of redundant dequantisation per token.
 *
 * The cache keeps the float copy and returns a malloc'd DUPLICATE, so every existing caller's free() stays
 * correct and no call site changes. The duplicate costs a memcpy (a few ms at 28 MB) against the
 * dequantisation it replaces (tens of ms), which is the whole trade. Off by default; IN2_DQ_CACHE=1 enables.
 * Memory: the dense set is ~2.6 GB for this file, so it is opt-in rather than always-on. */
typedef struct { const gguf_tensor_info *key; float *buf; int64_t n; } in2_dq_ent;
static in2_dq_ent in2_dq_tab[2048];
#define IN2_DQ_MAX 2048
int in2_dq_n;
size_t in2_dq_bytes;   /* bytes currently held by the dequant cache */
/* One budget for the whole cache, shared by the insert path and the borrow/evict path. It was a function-local static
 * inside the insert path, which meant the eviction code could not see it. */
static size_t dq_budget = 0;
long in2_dq_miss;      /* dequantisations that could not be cached (table full or over budget) */
/* Traffic accounting for the f32 materialisation path. `to_f32` copies on a cache hit and dequantises on a miss;
 * `borrow` hands out the table's own buffer. Without these the cost of turning quantised weights into floats is
 * invisible - the GGUF byte counts say nothing about it. */
unsigned long long in2_dq_produced;   /* f32 bytes dequantised (cache miss) */
unsigned long long in2_dq_copied;     /* f32 bytes memcpy'd out of the cache (hit) */
unsigned long long in2_dq_fast_calls; /* calls into in2_tensor_to_f32 */
unsigned long long in2_dq_borrow_hit; /* borrow hits: no copy, no dequant */
unsigned long long in2_dq_borrow_miss;/* borrow misses: dequantised and installed */

float *in2_tensor_to_f32(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t *n_out)
{
    if (!ctx || !t || !t->info) return NULL;
    int64_t ne = 1;
    for (int d = 0; d < t->info->n_dims; ++d) ne *= t->info->dims[d];

    /* On by default. It was a 0.8%% effect when the big matrices still went through the float path, which is why it
     * was left behind a flag. The per-visit tensors are the hot spot, but not for the reason an earlier comment
     * gave: attn_res_q is a 2304-float vector (9 KB), measured from the GGUF header, not a 2304x2304 matrix.
     * caller's ownership contract is unchanged. IN2_NO_DQ_CACHE disables it. */
    const int cache_on = g_force_cache || getenv("IN2_NO_DQ_CACHE") == NULL;
    ++in2_dq_fast_calls;
    if (cache_on) {
        for (int i = 0; i < in2_dq_n; ++i) {
            if (in2_dq_tab[i].key == t->info) {
                float *cp = (float *)malloc((size_t)in2_dq_tab[i].n * sizeof(float));
                if (!cp) return NULL;
                memcpy(cp, in2_dq_tab[i].buf, (size_t)in2_dq_tab[i].n * sizeof(float));
                in2_dq_copied += (unsigned long long) in2_dq_tab[i].n * sizeof(float);
                if (in2_dq_tab[i].n > 262144)   /* >1 MB of floats: these are the ones worth naming */
                    fprintf(stderr, "DQTRACE copy %-40s %.1f MB\n", t->info->name ? t->info->name : "?",
                            (double) in2_dq_tab[i].n * sizeof(float) / 1048576.0);
                if (n_out) *n_out = in2_dq_tab[i].n;
                return cp;
            }
        }
    }

    float *buf = (float *)malloc((size_t)ne * sizeof(float));
    if (!buf) return NULL;
    if (wubu_inkling2_read_f32(ctx, t, buf, ne) != WUBU_INKLING2_OK) { free(buf); return NULL; }
    /* Name the tensor if the materialised floats contain non-finite values. Under IN2_NOFAST this path is the only
     * one that runs, and a NaN at layer 0 pass 0 means one of these buffers is already bad when it is handed over:
     * the caller cannot tell which, and the file itself has been verified clean through both readers. */
    if (getenv("IN2_DQNAN")) {
        int64_t bad = 0, first = -1;
        for (int64_t i = 0; i < ne; ++i) if (!isfinite(buf[i])) { if (first < 0) first = i; ++bad; }
        if (bad) fprintf(stderr, "DQNAN %-42s type=%d elems=%lld bad=%lld first=%lld\n",
                         t->info->name ? t->info->name : "?", t->info->ggml_type,
                         (long long)ne, (long long)bad, (long long)first);
    }
    in2_dq_produced += (unsigned long long) ne * sizeof(float);

    /* Byte budget, not just an entry count: 512 entries of "whatever was touched" is unbounded in practice, and the
     * model is 8.5 GB on a 16 GB box. Measured peak working set of a 24-token run was 10.1 GB; the cache is a pure
     * speed cache, so capping it changes no arithmetic. IN2_DQ_MB overrides. */
    if (dq_budget == 0) {
        const char *_dqmb = getenv("IN2_DQ_MB");
        /* 1024 MB, not 512: once the router and the loop message gates borrow (4c7e6f5) the borrowed working set is
         * ~558 MB, so a 512 MB budget sits just under it and thrashes - measured 2.41 tok/s with 1880 misses and
         * 4460 MB re-dequantised per 8 tokens, against 3.63 tok/s, 235 misses and 557 MB at 1024. Going higher buys
         * nothing (2048 and 3000 measure the same), which is what a working-set-sized cache looks like. */
        dq_budget = (size_t)(_dqmb ? atoi(_dqmb) : 1024) * 1024u * 1024u;
    }
    if (cache_on && in2_dq_n < IN2_DQ_MAX && in2_dq_bytes + (size_t)ne * sizeof(float) <= dq_budget) {
        float *keep = (float *)malloc((size_t)ne * sizeof(float));
        if (keep) {
            memcpy(keep, buf, (size_t)ne * sizeof(float));
            in2_dq_tab[in2_dq_n].key = t->info;
            in2_dq_tab[in2_dq_n].buf = keep;
            in2_dq_tab[in2_dq_n].n   = ne;
            in2_dq_bytes += (size_t)ne * sizeof(float);
            ++in2_dq_n;
        }
    } else if (cache_on) {
        ++in2_dq_miss;
    }
    if (n_out) *n_out = ne;
    return buf;
}

int in2_dq_force_begin(void);
void in2_dq_force_end(int);

/* Borrowed, table-owned view of a weight matrix.
 *
 * The DQ cache returns a COPY so every caller's free() stays valid - correct, but it means a constant 3072x2304
 * weight matrix gets copied out of the cache on every layer visit, which is 28 MB x 8 full-layer visits per token.
 * This returns the table's buffer instead and never hands back caller-owned memory (it forces the cache on for the
 * call), so a caller that does not free anything cannot leak.
 *
 * Only for read-only weight use. Never free the result. */
const float *in2_tensor_borrow(gguf_ctx *ctx, const wubu_in2_tensor_t *t)
{
    extern int in2_dq_force_begin(void);
    extern void in2_dq_force_end(int);
    if (!ctx || !t || !t->info) return NULL;
    /* Hit path must NOT go through in2_tensor_to_f32: that contract is "return a copy the caller owns", so it
     * memcpy's the whole matrix (28 MB for a 3072x2304 path) and the copy is dropped immediately after. That copy
     * was ~448 MB of pure memcpy per decode token, 11 ms per full-layer visit, and it made the full-attention
     * layers look 10x more expensive than sliding ones doing identical arithmetic. Look the table up directly. */
    for (int i = 0; i < in2_dq_n; ++i)
        if (in2_dq_tab[i].key == t->info) { ++in2_dq_borrow_hit; return in2_dq_tab[i].buf; }
    ++in2_dq_borrow_miss;

    const int saved = in2_dq_force_begin();
    int64_t ne = 0;
    float *v = in2_tensor_to_f32(ctx, t, &ne);
    in2_dq_force_end(saved);
    if (!v) return NULL;
    /* first touch: the cache now owns a copy of its own, so drop ours and hand back the table's pointer */
    for (int i = 0; i < in2_dq_n; ++i)
        if (in2_dq_tab[i].key == t->info) { free(v); return in2_dq_tab[i].buf; }

    /* The table refused it (entry cap or byte budget). Handing `v` back here would be a LEAK, not a fallback: every
     * caller holds the returned pointer as table-owned and never frees it - that is the contract of borrow. It used to
     * do exactly that, and the cost was measured at 200-390 MB of new pages per decode token (WorkingSetSize climbing
     * 3090 -> 3726 MB over four steps, 95k page faults per step with zero disk reads, and peak RSS 7.0 GB at 12 tokens
     * vs 10.3 GB at 24). Bounded memory is worth an occasional re-dequantise; an unbounded leak is not.
     * Slot 0 is the oldest entry because nothing here ever removes or reorders, so index order is insertion order. */
    const size_t want = (size_t) ne * sizeof(float);
    while (in2_dq_n > 0 && (in2_dq_n >= IN2_DQ_MAX || in2_dq_bytes + want > dq_budget)) {
        in2_dq_bytes -= (size_t) in2_dq_tab[0].n * sizeof(float);
        free(in2_dq_tab[0].buf);
        memmove(&in2_dq_tab[0], &in2_dq_tab[1], sizeof in2_dq_tab[0] * (size_t) (in2_dq_n - 1));
        --in2_dq_n;
    }
    in2_dq_tab[in2_dq_n].key = t->info;
    in2_dq_tab[in2_dq_n].buf = v;
    in2_dq_tab[in2_dq_n].n   = ne;
    in2_dq_bytes += want;
    ++in2_dq_n;
    return v;   /* now owned by the table, so a later eviction frees it */
}

/* Token embedding lookup: token_embd is (n_embd, n_vocab) so token t occupies columns t.
 * Rows are the embedding axis, which is dims[0], so the gather is strided over the vocab axis. */
int in2_embed(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
              int token, float *out)
{
    if (!m->tok_embd.info) return WUBU_INKLING2_ERR_MISSING_TENSOR;
    const gguf_tensor_info *ti = m->tok_embd.info;
    if (ti->n_dims != 2 || ti->dims[0] != (int64_t)cfg->d_model) return WUBU_INKLING2_ERR_SHAPE;
    if (token < 0 || token >= cfg->vocab_size) return WUBU_INKLING2_ERR_SHAPE;

    /* One row, not the whole matrix. This used to dequantise all 201024 x 2304 embedding values (1.85 GB, past any
     * cache budget, so it happened again on every single token) to copy out 2304 floats. The row path reads 1.2 MB of
     * quantised bytes when the row is block-aligned and produces exactly the same floats; if it is not aligned (a
     * file-dependent property) fall back to the whole-tensor path rather than reading shifted blocks. */
    const int64_t stride = ti->dims[0];
    if (wubu_inkling2_read_row_f32(ctx, &m->tok_embd, (int64_t)token, out, stride) == WUBU_INKLING2_OK)
        return WUBU_INKLING2_OK;

    int64_t ne = 0;
    float *emb = in2_tensor_to_f32(ctx, &m->tok_embd, &ne);
    if (!emb) return WUBU_INKLING2_ERR_IO;
    for (int64_t i = 0; i < stride; ++i) out[i] = emb[(int64_t)token * stride + i];
    free(emb);
    return WUBU_INKLING2_OK;
}
