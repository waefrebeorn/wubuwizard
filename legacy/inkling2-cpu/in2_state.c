/* in2_state.c -- KV-cache visit/stream state, conv-history helpers, and the probe row reader.
 *
 * Split leaf 6 of wubu_inkling2_fwd.c, same method as leaves 1-5. The state that lived here
 * (g_kv/g_kv2, visit numbering, the stream table, conv ids, the KV window) is written by the
 * layer bodies that remain in the forward, so the definitions move here and the forward sees
 * them as externs through in2_fwd_internal.h -- one owner, same names, no accessor churn at
 * ~20 use sites. IN2_MAX_STREAMS and in2_stream_t moved to the seam with them.
 *
 * in2_conv_one/in2_conv_stream were static; they are exported now because in2_conv_stream_res /
 * _moe (declared in wubu_inkling2_kv.h) are the public face and the leaf is their only home.
 * The KV-hook comment that introduced this block in the forward ("nothing consumes the cache
 * yet") moved with the pointer comment left behind there.
 */
#define _GNU_SOURCE 1
#include "in2_fwd_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

in2_kv_t *g_kv;
int g_visit;
int g_kv_pos;

/* shared with the full-attention layers, which live in another translation unit but must use the same visit
 * numbering or their rows land in a different slot every pass */
in2_kv_t *in2_kv_current(int *visit, int *pos0)
{
    if (visit) *visit = g_visit;
    if (pos0) *pos0 = g_kv_pos;
    return g_kv;
}
void in2_kv_advance(void) { ++g_visit; }

/* Called once per forward: visits always start at zero for a step, and the step's first token sits at pos0.
 * Without this a second step would number its visits 45..90 and every lookup past the allocation would return
 * NULL, which the attention loops skip - a silently truncated context rather than a loud failure. */
void in2_kv_begin(int pos0) { g_visit = 0; g_kv_pos = pos0; }

/* Second history record for the two convs that are not K/V: the residual conv after attention and the MoE conv.
 * They carry three positions of history each, at d_model rather than kdim, so they get their own cache instance
 * with the same visit numbering (kraw = residual stream, vraw = moe stream). Missing these is why a 1-token step
 * produced different tokens from a full recompute: K and V were cached, these two were still pad-with-zeros. */
in2_kv_t *g_kv2;

/* --- Per-stream state, step 1: N streams, one active ------------------------------------------------
 * A stream is a pair of cache instances (rows + the residual-stream conv, and the conv-only companion) plus the base
 * position it owns. That is all the state this engine keeps per sequence: the 4-tap conv history already lives inside
 * in2_kv_t as kraw/vraw, so nothing needs lifting out of the hot path. With one stream attached the pointers are
 * byte-for-byte what the single-stream code used, which is what makes this inert until a second stream exists. */
in2_stream_t g_streams[IN2_MAX_STREAMS];
int          g_stream_cur = 0;
in2_kv_t     g_boot2[IN2_MAX_STREAMS];   /* one conv-only companion per stream */

int in2_stream_attach(int i, in2_kv_t *kv, in2_kv_t *kv2, int base)
{
    if (i < 0 || i >= IN2_MAX_STREAMS) return -1;
    g_streams[i].kv = kv; g_streams[i].kv2 = kv2; g_streams[i].base = base;
    return 0;
}

int in2_stream_use(int i)
{
    if (i < 0 || i >= IN2_MAX_STREAMS) return -1;
    g_stream_cur = i;
    if (g_streams[i].kv)  g_kv  = g_streams[i].kv;
    if (g_streams[i].kv2) g_kv2 = g_streams[i].kv2;
    g_kv_pos = g_streams[i].base;
    return 0;
}

int in2_stream_current(void) { return g_stream_cur; }

/* Create stream N sharing this cache's K/V rows but owning its conv history, at a base position far from stream 0's.
 * Nothing calls this yet; it exists so a two-stream harness is three calls (new, use, forward) instead of re-deriving the
 * companion cache. Returns the stream id, or -1. */
int in2_stream_new(int base)
{
    const in2_kv_t *ref = g_streams[0].kv2 ? g_streams[0].kv2 : g_kv2;
    if (!ref) return -1;
    const int dim = ref->dim, n_visit = ref->n_visit;
    for (int i = 1; i < IN2_MAX_STREAMS; ++i) {
        if (g_streams[i].kv2) continue;
        if (in2_kv_init(&g_boot2[i], n_visit, dim, 3, 3) != 0) return -1;
        g_streams[i].kv  = g_streams[0].kv;
        g_streams[i].kv2 = &g_boot2[i];
        g_streams[i].base = base;
        return i;
    }
    return -1;
}
/* The first absolute position the active stream owns. A token must never attend a row below it, even when the sliding
 * window would reach there: with one stream the base is 0 and every bound below is unchanged. */
int in2_stream_base(void) { return g_streams[g_stream_cur].base; }

/* Sequence-state rollback for speculative verification. g_kv carries the residual stream's 4-tap conv history, g_kv2 the
 * attention-output and MoE convs (window 3). Save before verifying drafts, restore + rewind when fewer are accepted than
 * were verified, and replay the accepted tokens so both histories are rebuilt at the true prefix. */
int in2_state_save(void)
{
    int rc = -1;
    if (g_kv)  { if (in2_kv_conv_save(g_kv)  == 0) rc = 0; }
    if (g_kv2) { if (in2_kv_conv_save(g_kv2) == 0) rc = 0; }
    return rc;
}

void in2_state_restore(void)
{
    if (g_kv)  in2_kv_conv_restore(g_kv);
    if (g_kv2) in2_kv_conv_restore(g_kv2);
}

void in2_state_rewind(int from_pos)
{
    if (g_kv)  in2_kv_rewind(g_kv,  from_pos);
    if (g_kv2) in2_kv_rewind(g_kv2, from_pos);
}
/* Probe support: copy the stored K row for every visit at one absolute position, so a batched forward and a sequential
 * one can be compared row by row and the first differing visit identified. Stride is caller-supplied and must be >=
 * g_kv->dim (1024 here, NOT d_model). */
int in2_probe_rows(int pos, float *out, int stride, int *out_dim)
{
    if (!g_kv || !out) return -1;
    const int dim = g_kv->dim;
    if (stride < dim) return -1;
    if (out_dim) *out_dim = dim;
    for (int v = 0; v < g_kv->n_visit; ++v) {
        const float *r = in2_kv_k(g_kv, v, pos);
        if (r) memcpy(out + (size_t)v * (size_t)stride, r, sizeof(float) * (size_t)dim);
        else   memset(out + (size_t)v * (size_t)stride, 0, sizeof(float) * (size_t)stride);
    }
    return g_kv->n_visit;
}

int g_kv_window = 0;   /* ring size of the K/V cache, 0 = linear slots */

/* Per-token stream ids for a batch that spans sequences. NULL (every caller today) keeps the batch conv. When it is set,
 * the tokens cannot share one convolution: the 4-tap history is per stream, so the batch is walked token by token on the
 * single-token path, which reads that stream's three rows and appends to it. Correctness first -- the batching win lives
 * in the dense and MoE blocks, which stay batched either way. */
const int *g_conv_ids;
void in2_conv_set_ids(const int *ids) { g_conv_ids = ids; }

/* One token's conv against that stream's stored three rows. A leaf on purpose: the batch walk below used to recurse into
 * in2_conv_stream itself, which cost the single-token path its inlining and turned a 0.1 s token into a 45 s one
 * (measured: e6cc222a 418 ms vs 5e0ff6d4 >45 s at n_tok=1, identical source apart from the recursive call). */
void in2_conv_one(in2_kv_t *kvc, int vvis, int which, const float *x, int ch, const float *w, int k, float *out)
{
    const float *hist = which ? in2_kv_hist_v(kvc, vvis, 3) : in2_kv_hist_k(kvc, vvis, 3);
    in2_kv_conv_row(hist, x, ch, w, k, out);
    if (which) in2_kv_store_row_v(kvc, vvis, x);
    else       in2_kv_store_row_k(kvc, vvis, x);
}

void in2_conv_stream(in2_kv_t *kvc, int vvis, int which, const float *x, int n_tok,
                            int ch, const float *w, int k, float *out)
{
    if (!kvc) { in2_shortconv(x, n_tok, ch, w, k, out); return; }
    if (g_conv_ids && n_tok > 1) {
        const int keep = kvc->conv_stream;
        for (int t = 0; t < n_tok; ++t) {
            /* Clamp to the cache's own stream count. The conv buffers are sized [stream][visit][3][dim] at init from
             * IN2_KV_STREAMS, so an id at or above n_stream would write past kraw/vraw -- a heap overflow reachable the
             * moment a harness passes ids {0,1} while the cache was built with the default of one stream. Clamping turns
             * that into "two streams share the first history", which is wrong but bounded and visible in the output. */
            int sid = g_conv_ids[t];
            if (sid < 0) sid = 0;
            if (sid >= kvc->n_stream) sid = kvc->n_stream - 1;
            kvc->conv_stream = sid;
            in2_conv_one(kvc, vvis, which, x + (size_t)t * ch, ch, w, k, out + (size_t)t * ch);
        }
        kvc->conv_stream = keep;
        return;
    }
    if (n_tok == 1) {
        in2_conv_one(kvc, vvis, which, x, ch, w, k, out);
    } else {
        /* A real batch. The batch conv alone is NOT enough: it convolves inside the batch and pads the first taps with
         * zeros, so at pos0 > 0 the first tokens lose the three history rows that precede them. That made every
         * multi-token call at a non-zero offset wrong (chunked prefill, speculative verification) while pos0 == 0 -
         * full prefill - stayed correct, because there is no history there. Seed the conv with the stored history and
         * keep only the rows belonging to the batch. */
        const float *hist = which ? in2_kv_hist_v(kvc, vvis, 3) : in2_kv_hist_k(kvc, vvis, 3);
        const int seeded = 3 + n_tok;
        float *cat = (float *)malloc(sizeof(float) * (size_t)seeded * (size_t)ch);
        float *tmp = (float *)malloc(sizeof(float) * (size_t)seeded * (size_t)ch);
        if (cat && tmp) {
            if (hist) memcpy(cat, hist, sizeof(float) * 3u * (size_t)ch);
            else      memset(cat, 0, sizeof(float) * 3u * (size_t)ch);
            memcpy(cat + 3u * (size_t)ch, x, sizeof(float) * (size_t)n_tok * (size_t)ch);
            in2_shortconv(cat, seeded, ch, w, k, tmp);
            memcpy(out, tmp + 3u * (size_t)ch, sizeof(float) * (size_t)n_tok * (size_t)ch);
        } else {
            in2_shortconv(x, n_tok, ch, w, k, out);   /* fall back rather than fail */
        }
        free(cat); free(tmp);
        const int from = n_tok > 3 ? n_tok - 3 : 0;
        for (int t = from; t < n_tok; ++t) {
            if (which) in2_kv_store_row_v(kvc, vvis, x + (size_t)t * ch);
            else       in2_kv_store_row_k(kvc, vvis, x + (size_t)t * ch);
        }
    }
}

/* same two streams, reachable from the full-attention translation unit */
void in2_conv_stream_res(int vvis, const float *x, int n_tok, int ch, const float *w, int k, float *out)
{ in2_conv_stream(g_kv2, vvis, 0, x, n_tok, ch, w, k, out); }
void in2_conv_stream_moe(int vvis, const float *x, int n_tok, int ch, const float *w, int k, float *out)
{ in2_conv_stream(g_kv2, vvis, 1, x, n_tok, ch, w, k, out); }

void in2_kv_attach(in2_kv_t *kv, int pos0)
{
    g_kv = kv;
    g_visit = 0;
    g_kv_pos = pos0;
}
