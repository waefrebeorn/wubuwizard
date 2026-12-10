/* wubu_inkling2_model.c -- the full depth path: embed -> layers -> final mix -> norm -> logits.
 *
 * Single token for now. At one token every attention is degenerate (one key plus the sink), so this
 * exercises the depth machinery without needing a KV cache or a sliding window.
 *
 * SCOPE: runs the 24 physical layers exactly once, i.e. loop pass 1 of cfg->n_loops. The remaining passes
 * need the message gates over the previous pass's hidden and block states, which are not implemented yet,
 * so in2_forward_token REFUSES when n_loops > 1 instead of quietly returning the output of a shallower
 * model. A partial graph that answers anyway is worse than one that says what it cannot do.
 */
#include <stdio.h>
#include "wubu_quant_geom.h"
#include "wubu_inkling2_mem.h"
#include <stdlib.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <math.h>
#include <string.h>

/* The Vulkan lane, optional at link time exactly as in fwd.c: a build without libvulkan must still link, and the
 * address test is what keeps it honest. */
extern int wubu_vk_rmsnorm(const float *x, const float *w, int n, float eps, float *out, int rows);
int wubu_vk_matvec(int64_t, const void *, int, int, int, const float *, float *) __attribute__((weak));   /* int64_t: header-exact (seam owns the canonical decl) */

#include <time.h>
#include "wubu_inkling2.h"

void in2_ph3_begin(void);
void in2_fwd_mark(int i);
void in2_ph3_end(void);
#include "wubu_inkling2_kv.h"
#include "wubu_inkling2_kv_hier.h"

/* Debug dumps: in2_dumpdir/in2_dumpf live in in2_probe.c (seam header) -- one helper, one place,
 * IN2_DUMPDIR-overridable. This file carried an identical static copy; a second owner is how the
 * two drift (they had not yet, which is luck, not design). */
#include "in2_fwd_internal.h"
int in2_matvec_quant(gguf_ctx *, const wubu_in2_tensor_t *, int64_t, const float *, int, int, float *);

void in2_rmsnorm_unweighted(const float *x, int n, float eps, float *out);
void in2_rmsnorm(const float *x, const float *w, int n, float eps, float *out);
void in2_matvec(const float *W, const float *x, int n_in, int n_out, float *y);
/* Installed by whoever drives a multi-sequence batch; NULL restores the contiguous single-sequence behaviour.
 * It is a scope pointer rather than a parameter so that in2_forward_at's signature -- and its many callers -- stay
 * exactly as they are, and so the contiguous path is provably untouched. */
static const int *in2_pos_cur = NULL;
void in2_set_pos(const int *pos) { in2_pos_cur = pos; }

int  in2_wt_drain(float *hbuf, int d);
void in2_wt_seed(const float *h, int d);
void in2_wt_restart(const float *preh, int d);
int  in2_layer_sliding(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                       int il, float *h, int n_tok, int pos0, const float *blocks, int n_blocks,
                       const float *msgs, const int *pos);
void in2_messages(const float *srcs, int n_src, int n_tok,
                  const float *qres, const float *qkv, int li, int d, float eps, float *out);
int  in2_layer_full_seq(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                        int il, float *h, int n_tok, int pos0, const float *blocks, int n_blocks,
                        const float *msgs, const int *pos);
int  in2_embed(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
               int token, float *out);
float *in2_tensor_to_f32(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t *n_out);

static float *global_f32(gguf_ctx *ctx, const char *name)
{
    gguf_tensor_info *info = NULL;
    if (wubu_inkling2_global_tensor(ctx, name, &info) != 1 || !info) return NULL;
    wubu_in2_tensor_t t;
    memset(&t, 0, sizeof t);
    t.info = info;
    t.file_offset = (int64_t)ctx->data_blob_offset + (int64_t)info->data_offset;
    return in2_tensor_to_f32(ctx, &t, NULL);
}

/* Depth mix: one learned query over [block_states; partial] after an unweighted RMS norm. With one state
 * and one query it degenerates to a bare norm - which is why layer 0's mlp_input is a norm in disguise. */
static void in2_model_mix(const float *blocks, int n_blocks, int block_stride, int pos_off,
                    const float *partial, const float *query, int d, float eps, float *out)
{
    const int n = n_blocks + 1;
    float *st = (float *)malloc((size_t)n * d * sizeof(float));
    float *nr = (float *)malloc((size_t)n * d * sizeof(float));
    float *al = (float *)malloc((size_t)n * sizeof(float));
    if (!st || !nr || !al) { free(st); free(nr); free(al); return; }
    for (int i = 0; i < n_blocks; ++i)
        memcpy(st + (size_t)i * d, blocks + (size_t)i * block_stride + pos_off, sizeof(float) * d);
    memcpy(st + (size_t)n_blocks * d, partial, sizeof(float) * d);
    if (!getenv("IN2_NO_GPU_NORM")) { if (!wubu_vk_rmsnorm(st, NULL, d, eps, nr, n)) in2_stinky_die("model:stream_norms", -1); }
    else for (int i = 0; i < n; ++i) in2_rmsnorm_unweighted(st + (size_t)i * d, d, eps, nr + (size_t)i * d);
    const float inv = 1.0f / sqrtf((float)d);
    float mx = -1e30f;
    for (int i = 0; i < n; ++i) {
        double acc = 0.0;
        for (int j = 0; j < d; ++j) acc += (double)query[j] * nr[(size_t)i * d + j];
        al[i] = (float)acc * inv;
        if (al[i] > mx) mx = al[i];
    }
    double sum = 0.0;
    for (int i = 0; i < n; ++i) { al[i] = expf(al[i] - mx); sum += al[i]; }
    for (int i = 0; i < n; ++i) al[i] = (float)(al[i] / sum);
    for (int j = 0; j < d; ++j) {
        double acc = 0.0;
        for (int i = 0; i < n; ++i) acc += (double)al[i] * nr[(size_t)i * d + j];
        out[j] = (float)acc;
    }
    free(st); free(nr); free(al);
}

/* pos0 = index of the first token in `tokens`. With a cache attached the layers only compute those positions and
 * read everything earlier from the cache; with pos0 = 0 and no cache this is the original full recompute. */
/* Non-NULL => in2_forward_at also writes logits for EVERY position, [n_tok][vocab]. Used by speculative
 * verification, which needs argmax at each drafted position. NULL (the default) preserves prior behaviour. */
static float *g_logits_all = NULL;
void in2_set_logits_all(float *p) { g_logits_all = p; }

/* Every return path from in2_forward_at must close the per-forward bracket, and this function has many returns; a
 * cleanup-attributed local does it once instead of at each of them. */
static void in2_fwd_split_cleanup(int *ntok) { extern void in2_fwd_split_end(int); in2_fwd_split_end(*ntok); }

/* Whole-head single dispatch (promoted from the IN2_VK_HEAD fallback): read output.weight's packed
 * bytes ONCE, keep them for the process, dispatch the full vocab projection in one submission per token.
 * Returns 1 when the head is done. Type/shape mismatch or first-dispatch decline -> 0 (chunked kernel next). */
static int in2_head_vk_whole(gguf_ctx *ctx, const wubu_inkling2_cfg_t *cfg, int d, const float *fin, float *logits_out)
{
    static int _hvk_off = 0, _hvk_up = 0;
    static unsigned char *_hbuf = NULL;
    if (_hvk_off || !wubu_vk_matvec) return 0;
    gguf_tensor_info *oinfo = NULL;
    if (wubu_inkling2_global_tensor(ctx, "output.weight", &oinfo) != 1 || !oinfo) return 0;
    if (oinfo->ggml_type != GGML_TYPE_IQ4_XS || d <= 0 || (d % WUBU_QK_K) != 0) return 0;
    wubu_in2_tensor_t ot;
    memset(&ot, 0, sizeof ot);
    ot.info = oinfo;
    ot.file_offset = (int64_t)ctx->data_blob_offset + (int64_t)oinfo->data_offset;
    if (!_hvk_up) {
        const int64_t _rb = gguf_raw_size(23, d);
        const int64_t _nb = _rb * (int64_t) cfg->vocab_size;
        if (!_hbuf && _rb > 0 && _nb > 0) _hbuf = (unsigned char *)malloc((size_t) _nb);
        if (!_hbuf || wubu_inkling2_read(ctx, &ot, _hbuf, _nb) != WUBU_INKLING2_OK) { _hvk_off = 1; return 0; }
        _hvk_up = 1;
    }
    const int _hr = wubu_vk_matvec((long long) ot.file_offset, _hbuf, 23, cfg->vocab_size, d, fin, logits_out);
    if (!_hr) _hvk_off = 1;   /* declined once: never pay again, chunked kernel takes over */
    return _hr;
}
int in2_forward_at(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                   const int *tokens, int n_tok, int pos0, float *h, float *logits)
{
    in2_pool_boot();      /* idempotent: pins the allocator before anything big is allocated */
    in2_pool_reset();     /* per-forward bump arena: scratch is reused, not malloc'd, next token */
    in2_pool_trim();     /* hand back what the previous pass left mapped; measured cost is a syscall per token */
    in2_pool_stats("forward-in");
    extern void in2_fwd_split_begin(void);
    in2_fwd_split_begin();
    __attribute__((cleanup(in2_fwd_split_cleanup))) int _in2_split_tok = n_tok;
    { static long _nf = 0; if (getenv("IN2_PATH") && _nf < 3)
        fprintf(stderr, "PATH in2_forward_at n_tok=%d pos0=%d call=%ld\n", n_tok, pos0, _nf);
      ++_nf; }
    in2_kv_begin(pos0);
    /* IN2_SINGLE_PASS runs pass 1 only. It exists to exercise the depth path before the message gates
     * land; anything it prints is a 1-of-3-pass number and must be labelled as such. */
    /* IN2_SINGLE_PASS=1 still forces one pass, which is useful for A/B against the pre-message graph. */
    const int n_loops = getenv("IN2_SINGLE_PASS") ? 1 : cfg->n_loops;
    (void)n_loops;
    const int d = cfg->d_model;
    const float eps = cfg->rms_eps;

    const size_t ND = (size_t)n_tok * d;
    float *emb = (float *)calloc(ND, sizeof(float));
    if (!emb) return WUBU_INKLING2_ERR_IO;
    int rc = WUBU_INKLING2_OK;
    float *en = global_f32(ctx, "token_embd_norm.weight");
    for (int t = 0; t < n_tok && rc == WUBU_INKLING2_OK; ++t) {
        rc = in2_embed(ctx, m, cfg, tokens[t], emb + (size_t)t * d);
        if (rc != WUBU_INKLING2_OK) break;
        if (en) in2_rmsnorm(emb + (size_t)t * d, en, d, eps, h + (size_t)t * d);
        else    memcpy(h + (size_t)t * d, emb + (size_t)t * d, sizeof(float) * d);
    }
    free(en); free(emb);
    if (rc != WUBU_INKLING2_OK) return rc;
    extern double in2_wall_now(void);
    const double _fw0 = in2_wall_now();

    if (getenv("IN2_DUMP_EMBD")) {
        FILE *ef = in2_dumpf("our_embd.bin");
        if (ef) { fwrite(h, sizeof(float), (size_t)ND, ef); fclose(ef);
                  fprintf(stderr, "dumped post-embedding stream (%d x %d)\n", n_tok, d); }
    }

    /* block states hold a whole sequence per entry: 16 entries x n_tok positions */
    float *blocks = (float *)calloc((size_t)16 * ND, sizeof(float));
    int n_blocks = 0;
    if (!blocks) return WUBU_INKLING2_ERR_IO;

    float *qres = global_f32(ctx, "loop_res_query.weight");
    float *qkv  = global_f32(ctx, "loop_kv_res_query.weight");
    /* THE PUBLISHED FILE HAS NO GLOBALS. It carries blk.N.loop_msg_query.weight [4, d] per core block, in the spec's
     * role order (q, moe, k, v), and `test -e` on the two global names returns nothing -- verified by enumerating
     * the GGUF: loop_res_query 0 tensors, loop_kv_res_query 0, loop_msg_query 12. The forward asked for the global
     * names, got NULL, and line ~340 therefore passed msgs = NULL to every loop pass, so passes 2 and 3 ran as if
     * they were pass 1. That is the measured defect: pass 1 matched the reference at 1.4e-07 on every token and the
     * later passes were 0.37-0.69 off, and the reference dumps its message seams only for the later passes.
     * Assemble the two globals from the per-block tensors, same rows, same order as the reference's own wrapper. */
    int q_owned = 0;
    const int n_core = cfg->loop_core_end - cfg->loop_core_start;
    if ((!qres || !qkv) && n_core > 0 && getenv("IN2_NO_MSGQ") == NULL) {   /* IN2_NO_MSGQ=1 reproduces the pre-fix behaviour (msgs NULL for passes 2/3) */
        float *ar = (float *)calloc((size_t)2 * n_core * d, sizeof(float));
        float *ak = (float *)calloc((size_t)2 * n_core * d, sizeof(float));
        if (ar && ak) {
            int n_found = 0;
            for (int li = 0; li < n_core; ++li) {
                const wubu_in2_layer_t *Lc = &m->layer[cfg->loop_core_start + li];
                int64_t nn = 0;
                float *q4 = in2_tensor_to_f32(ctx, &Lc->loop_msg_query, &nn);
                if (!q4 || nn < (int64_t)4 * d) { free(q4); continue; }
                memcpy(ar + (size_t)(2 * li) * d,     q4,            sizeof(float) * (size_t)d);  /* q    */
                memcpy(ar + (size_t)(2 * li + 1) * d, q4 + (size_t)d, sizeof(float) * (size_t)d); /* moe  */
                memcpy(ak + (size_t)(2 * li) * d,     q4 + 2 * (size_t)d, sizeof(float) * (size_t)d); /* k */
                memcpy(ak + (size_t)(2 * li + 1) * d, q4 + 3 * (size_t)d, sizeof(float) * (size_t)d); /* v */
                free(q4);
                ++n_found;
            }
            if (n_found == n_core) { qres = ar; qkv = ak; q_owned = 1; }
            else { free(ar); free(ak); }
            if (getenv("IN2_MSGQ_TRACE"))
                fprintf(stderr, "MSGQ assembled from %d/%d per-block loop_msg_query tensors\n", n_found, n_core);
        }
    }
    /* The reference has ONE message-query tensor of [n_core, 4, d]: four queries per loop layer. The four roles
     * therefore come from four consecutive rows of loop_res_query.weight, not from a second tensor. Dump the rows
     * so the row->role order can be settled against the reference's softmax instead of assumed. */
    if (qres && getenv("IN2_DUMP_MSGQ")) {
        FILE *qf = fopen(getenv("IN2_DUMP_MSGQ"), "wb");
        if (qf) { fwrite(qres, sizeof(float), (size_t)12 * 4 * d, qf); fclose(qf); }
        /* This wrote to a Windows user's Temp directory, so on Linux the kv half of the dump silently never
         * existed -- the run still printed the clean half and looked complete. Dump beside the file the caller
         * named instead, so both halves land where they were asked for. */
        if (qkv) { char _kp[600]; snprintf(_kp, sizeof _kp, "%s.kv", getenv("IN2_DUMP_MSGQ"));
                   FILE *kf = fopen(_kp, "wb");
                   if (kf) { fwrite(qkv, sizeof(float), (size_t)12 * 4 * d, kf); fclose(kf); } }
    }
    float *msgs = (float *)calloc((size_t)4 * (size_t)n_tok * d, sizeof(float));
    float *pre_h = (float *)malloc(sizeof(float) * ND);
    float *prev_h = (float *)malloc(sizeof(float) * ND);
    float *prev_blocks = (float *)calloc((size_t)16 * ND, sizeof(float));
    int pre_blocks = 0, n_prev = 0;
    if (!msgs || !pre_h || !prev_h || !prev_blocks) rc = WUBU_INKLING2_ERR_IO;

    /* helper: run one layer and bank the block residual at boundaries */
    int ltseq = 0;
    /* Block list handed to the depth mix. Pass 1 grows it as blocks close (live `n_blocks`). A loop pass reuses the
     * SAME pass-1 bank, truncated to the entries that were active at this layer's position: the reference's mix for
     * layer 6 of pass 2 is one query over node_92 (rms of the embedding) and node_1165 (rms of l_out-5) - the pass-1
     * block starts - plus the running partial. Only the MESSAGES use the previous pass's core block ends. */
    int use_pass_bank = 0;
    int pass_bank_n = 0;
    const int blk_len = cfg->attn_res_block > 0 ? cfg->attn_res_block : 6;
    const int _wt_on = (n_tok == 1 && getenv("IN2_WHOLE_TOKEN") != NULL); /* T5c whole-token deferred polls */
    /* Message sources for loop passes: the previous pass's core block ends, per token (declared here because the
     * layer macro reads them). */
    float *src_cur  = (float *)calloc((size_t)4 * ND, sizeof(float));
    float *src_next = (float *)calloc((size_t)4 * ND, sizeof(float));
    int n_src_cur = 0, n_src_next = 0;
    if (!src_cur || !src_next) rc = WUBU_INKLING2_ERR_IO;
    static int in2_dump_pass = 0;   /* 0 = pre/post layers and the first loop pass; N = loop pass N */
    /* Visit index: counts every RUN_LAYER invocation across the whole 48-visit schedule. Physical layer + pass
     * counter cannot distinguish the loop core's repeated visits (visits 23 and 41 both land on core layers with
     * equal pass counters), and the DSpark drafter taps visits 5, 23, 41 and the final state. */
    int in2_visit_no = 0;
    #define RUN_LAYER(IL, MSG) do {                                                    \
        extern double in2_wall_now(void);                                              \
        /* The visit starts HERE, at its malloc, not at the layer call: the block buffer, the snapshot memcpy and \
         * the trailing free are all visit work, and timing from the layer call put them outside every timer. */  \
        const double _L0 = in2_wall_now();                                             \
        extern double in2_phase[8], in2_unacc_sec;                                     \
        extern long in2_lay_n;                                                        \
        double _ph0 = 0; for (int _i = 0; _i < 8; ++_i) _ph0 += in2_phase[_i];          \
        if (_wt_on && (IL) % blk_len == blk_len - 1) in2_wt_drain(h, d);                \
        if (_wt_on && cfg->attn_res_block > 0 && (IL) % cfg->attn_res_block == 0)       \
            in2_wt_drain(h, d); /* host bank write below needs current h; device bank leg is in-visit */ \
        float *_br = (float *)malloc(sizeof(float) * ND);                              \
        if (!_br) { rc = WUBU_INKLING2_ERR_IO; break; }                                \
        memcpy(_br, h, sizeof(float) * ND);                                            \
        if (rc == WUBU_INKLING2_OK && (IL) % cfg->attn_res_block == 0 &&                 \
            (IL) / cfg->attn_res_block < 4) {                                           \
            const int _slot = (IL) / cfg->attn_res_block;                               \
            memcpy(blocks + (size_t)_slot * ND, _br, sizeof(float) * ND);                \
            if (_slot + 1 > n_blocks) n_blocks = _slot + 1;                              \
        }                                                                               \
        const float *_bs = blocks;                                                      \
        const int _bn = use_pass_bank ? pass_bank_n : n_blocks;                          \
        /* in2_layer_full_seq carries no phase ticks, so every full-attention layer's whole cost was dumped into the
         * timer's "0-entry" bucket -- which then read as 99 % of a 10x cliff and pointed at nothing. Time the call site
         * instead: it cannot be invisible here. */                                     \
        { const double _t0 = omp_get_wtime();                                           \
        if ((IL) % cfg->attn_res_block == cfg->attn_res_block - 1)                     \
            rc = in2_layer_full_seq(ctx, m, cfg, (IL), h, n_tok, pos0, _bs, _bn, (MSG), in2_pos_cur); \
        else                                                                            \
            rc = in2_layer_sliding(ctx, m, cfg, (IL), h, n_tok, pos0, _bs, _bn, (MSG), in2_pos_cur); \
        const double _dt = omp_get_wtime() - _t0;                                       \
        if (getenv("IN2_LAYER_T"))                                                      \
            fprintf(stderr, "LAYERT il=%d kind=%d t=%.4f\n", (IL),                     \
                    ((IL) % cfg->attn_res_block == cfg->attn_res_block - 1), _dt); }    \
        { const char *_dp = getenv("IN2_DUMP_L");                                       \
          if (_dp && atoi(_dp) == (IL)) {                                               \
              char _p[512]; snprintf(_p, sizeof _p,                                     \
                  "%s/our_l%d.bin", in2_dumpdir(), (IL));               \
              FILE *_df = fopen(_p, "wb");                                              \
              if (_df) { fwrite(h, sizeof(float), (size_t)ND, _df); fclose(_df);        \
                         fprintf(stderr, "dumped l_out-%d to %s\n", (IL), _p); } } }    \
        if (rc == WUBU_INKLING2_OK && getenv("IN2_LTRACE")) {                           \
            const int _t = n_tok - 1;                                                   \
            double _s = 0.0;                                                            \
            for (int _i = 0; _i < d; ++_i) { double _v = h[(size_t)_t * d + _i]; _s += _v * _v; } \
            fprintf(stderr, "LT seq=%d il=%02d pos0=%d ntok=%d l2_last=%.12e\n", ltseq++, (IL), pos0, n_tok, _s); \
        }                                                                               \
        { const int _vin = in2_visit_no++;                                             \
          if (rc == WUBU_INKLING2_OK && getenv("IN2_DUMP_VISITS")) {                      \
              const char *_vd = getenv("IN2_DUMP_VISITS");                              \
              char _vp[512]; snprintf(_vp, sizeof _vp, "%s/V%03d_il%02d_p%d.bin",       \
                  _vd, _vin, (IL), in2_dump_pass);                                      \
              FILE *_vf = fopen(_vp, "wb");                                             \
              if (_vf) { fwrite(h, sizeof(float), (size_t)ND, _vf); fclose(_vf); }      \
          } }                                                                           \
        if (rc == WUBU_INKLING2_OK && getenv("IN2_DUMP_LAYERS")) {                     \
            char _lp[512]; snprintf(_lp, sizeof _lp, "%s/L%02d_p%d.bin",                \
                getenv("IN2_DUMP_LAYERS"), (IL), in2_dump_pass);                        \
            FILE *_lf = fopen(_lp, "wb");                                              \
            if (_lf) { fwrite(h, sizeof(float), (size_t)ND, _lf); fclose(_lf); }        \
        }                                                                               \
        if (!_wt_on && rc == WUBU_INKLING2_OK && getenv("IN2_NANSCAN")) {                          \
            long _bad = 0;                                                              \
            /* BIT test, not isfinite(): -ffast-math folds isfinite() to false, so the   \
             * original version of this scan reported clean for a NaN residual and the    \
             * layer-0 -> layer-1 boundary went unnoticed. */                            \
            for (long _i = 0; _i < (long)ND; ++_i) {                                    \
                union { float f; unsigned u; } _v; _v.f = h[_i];                        \
                if ((_v.u & 0x7f800000u) == 0x7f800000u) ++_bad;                        \
            }                                                                           \
            if (_bad) fprintf(stderr, "NANSCAN layer %d pass %d: %ld of %ld non-finite\n", \
                              (IL), in2_dump_pass, _bad, (long)ND);                     \
        }                                                                               \
        if (rc == WUBU_INKLING2_OK && (IL) >= cfg->loop_core_start && (IL) < cfg->loop_core_end && \
            (((IL) - cfg->loop_core_start + 1) % blk_len) == 0 && n_src_next < 4) {      \
            memcpy(src_next + (size_t)n_src_next * n_tok * d, h,                        \
                   sizeof(float) * (size_t)n_tok * d);                                  \
            ++n_src_next;                                                               \
        }                                                                               \
        if (getenv("IN2_TIMETY")) {                                                     \
            extern double in2_lay_sec, in2_moe_sec, in2_full_sec, in2_slide_sec;        \
            const double _dt = in2_wall_now() - _L0;                                    \
            in2_lay_sec += _dt;                                                         \
            { double _ph1 = 0; for (int _i = 0; _i < 8; ++_i) _ph1 += in2_phase[_i];      \
              if (in2_lay_n <= 48 && getenv("IN2_VGAP"))                                   \
                  fprintf(stderr, "VGAP v=%ld layer=%d dt=%.4f phases=%.4f unacc=%.4f\n",  \
                          in2_lay_n, (int)(IL), _dt, _ph1 - _ph0, _dt - (_ph1 - _ph0));     \
              in2_unacc_sec += _dt - (_ph1 - _ph0); }                                   \
            { extern long in2_lay_n; ++in2_lay_n;                                       \
              if (in2_lay_n <= 4) fprintf(stderr, "VISIT %ld layer=%d start=%.6f dt=%.6f\n", \
                                          in2_lay_n, (int)(IL), _L0, _dt); }              \
            if ((IL) % cfg->attn_res_block == cfg->attn_res_block - 1) in2_full_sec += _dt; \
            else                                                       in2_slide_sec += _dt; \
        }                                                                               \
        free(_br);                                                                      \
    } while (0)

    /* pre-loop layers */
    in2_fwd_mark(0);   /* end of prologue: embedding gather, KV setup, mixing buffers */
    if (_wt_on) in2_wt_seed(h, d);
    for (int il = 0; il < cfg->loop_core_start && rc == WUBU_INKLING2_OK; ++il) RUN_LAYER(il, NULL);
    if (rc == WUBU_INKLING2_OK) { memcpy(pre_h, h, sizeof(float) * ND); pre_blocks = n_blocks; }

    /* first pass over the loop core: no messages yet, but its block ends are the first pass's message sources */
    for (int il = cfg->loop_core_start; il < cfg->loop_core_end && rc == WUBU_INKLING2_OK; ++il)
        RUN_LAYER(il, NULL);
    { float *sw = src_cur; src_cur = src_next; src_next = sw; n_src_cur = n_src_next; n_src_next = 0; }
    const int bank_full = n_blocks;   /* the pass-1 block bank the loop passes and the coda both mix over */

    /* LoopCD (arXiv 2610.02185, Eq. 2): the first recurrent state h_1 is a WEAK prediction of the same next
     * token, because it embodies less computation than h_R. Standard decoding throws it away. Keeping it lets
     * us extrapolate away from the weak prediction before the coda, at zero extra head passes:
     *     h' = h_R + w * (h_R - h_1)
     * w = 0 must reproduce the baseline bit for bit - that is this feature's instrument check. */
    float *h1 = NULL;
    if (getenv("IN2_LOOPCD") && n_loops > 1 && rc == WUBU_INKLING2_OK) {
        h1 = (float *)malloc(sizeof(float) * ND);
        if (h1) memcpy(h1, h, sizeof(float) * ND);
    }

    /* each later pass restarts from the pre-loop state and carries only the messages.
     *
     * Message sources (reference: node_2321 / node_3488 for every core layer of pass 2, node_5130 / node_6797 for
     * pass 3): exactly the residuals at the END of each attn_res_block chunk of the core, per token, from the pass
     * that just finished. So a pass banks its own block ends and consumes the previous pass's bank - it never
     * consumes its own. The old scheme (every core residual, anchored at batch position 0) was wrong on both counts:
     * l_out-11 and l_out-17 are the only two sources, and the message softmax is per token. */

    for (int pass = 1; pass < n_loops && rc == WUBU_INKLING2_OK; ++pass) {
        in2_dump_pass = pass;   /* per-pass layer dumps must not overwrite each other */
        if (_wt_on) in2_wt_drain(h, d);
        memcpy(prev_h, h, sizeof(float) * ND);
        memcpy(h, pre_h, sizeof(float) * ND);
        if (_wt_on) in2_wt_restart(pre_h, d);
        n_blocks = pre_blocks;
        n_src_next = 0;
        /* loop passes reuse the pass-1 block bank, truncated to this layer's position */
        use_pass_bank = 1;
        for (int il = cfg->loop_core_start; il < cfg->loop_core_end && rc == WUBU_INKLING2_OK; ++il) {
            const int li = il - cfg->loop_core_start;
            pass_bank_n = 1 + il / blk_len;
            if (qres && qkv && n_src_cur > 0)
                in2_messages(src_cur, n_src_cur, n_tok, qres, qkv, li, d, eps, msgs);
            if (getenv("IN2_MTRACE") && li == 0) {
                double _m = 0.0;
                for (int _i = 0; _i < n_tok * d; ++_i) { double _v = msgs[_i]; _m += _v * _v; }
                fprintf(stderr, "MSG pass=%d li=%d n_src=%d ntok=%d l2_tok0=%.12e\n",
                        pass, li, n_src_cur, n_tok, _m);
            }
            RUN_LAYER(il, (qres && qkv && n_src_cur > 0) ? msgs : NULL);
            /* Bisect hook: dump the residual stream after a chosen layer, in the same layout as llama.cpp's
             * eval-callback node dump (l_out-<il>): d floats per token, token-major. */
            { const char *dp = getenv("IN2_DUMP_L");
              if (dp && atoi(dp) == il) {
                  char path[512];
                  snprintf(path, sizeof path, "%s/our_l%d.bin", in2_dumpdir(), il);
                  FILE *df = fopen(path, "wb");
                  if (df) { fwrite(h, sizeof(float), (size_t)ND, df); fclose(df);
                            fprintf(stderr, "dumped l_out-%d (%d x %d) to %s\n", il, n_tok, d, path); } } }
        }
        /* this pass's block ends become the next pass's message sources */
        { float *sw = src_cur; src_cur = src_next; src_next = sw; }
        n_src_cur = n_src_next;
    }
    /* the coda mixes over the full pass-1 bank again */
    n_blocks = bank_full;
    use_pass_bank = 0;

    if (h1 && rc == WUBU_INKLING2_OK) {
        const float w = (float)atof(getenv("IN2_LOOPCD"));
        for (size_t i = 0; i < (size_t)ND; ++i) h[i] = h[i] + w * (h[i] - h1[i]);
        if (getenv("IN2_VERBOSE"))
            fprintf(stderr, "LoopCD-Hidden: w=%g over %d positions (h_R extrapolated away from h_1)\n", w, n_tok);
        free(h1); h1 = NULL;
    }

    /* post-loop layers */
    for (int il = cfg->loop_core_end; il < cfg->n_layer_phys && rc == WUBU_INKLING2_OK; ++il)
        RUN_LAYER(il, NULL);
    if (_wt_on) in2_wt_drain(h, d);
    in2_fwd_mark(1);   /* end of the layer loops: everything after this is norm + head + sampling */
    #undef RUN_LAYER

    /* IN2_DUMP_FINAL=<dir>: the per-position residual after the last tail layer, before output_norm - both raw and
     * after the output_res_query mix. This is the state the DSpark drafter wants as its fourth tap (dflash.target_layers
     * ends at 48, one past the 48 visits, i.e. the final residual), and neither variant was dumpable before. */
    if (getenv("IN2_DUMP_FINAL") && rc == WUBU_INKLING2_OK) {
        const char *fd = getenv("IN2_DUMP_FINAL");
        char fp1[600];
        snprintf(fp1, sizeof fp1, "%s/final_resid.bin", fd);
        FILE *f1 = fopen(fp1, "wb");
        if (f1) { fwrite(h, sizeof(float), (size_t)ND, f1); fclose(f1); }
        float *qm = global_f32(ctx, "output_res_query.weight");
        if (qm) {
            float *mixt = (float *)malloc(sizeof(float) * (size_t)ND);
            float *tmp  = (float *)malloc(sizeof(float) * (size_t)d);
            if (mixt && tmp) {
                for (int p = 0; p < n_tok; ++p) {
                    in2_model_mix(blocks, n_blocks, n_tok * d, p * d, h + (size_t)p * d, qm, d, eps, tmp);
                    memcpy(mixt + (size_t)p * d, tmp, sizeof(float) * (size_t)d);
                }
                char fp2[600];
                snprintf(fp2, sizeof fp2, "%s/final_mixed.bin", fd);
                FILE *f2 = fopen(fp2, "wb");
                if (f2) { fwrite(mixt, sizeof(float), (size_t)ND, f2); fclose(f2); }
                fprintf(stderr, "dumped final_resid + final_mixed (n_tok=%d d=%d) to %s\n", n_tok, d, fd);
            }
            free(mixt); free(tmp); free(qm);
        } else {
            fprintf(stderr, "dumped final_resid only (no output_res_query) to %s\n", fd);
        }
    }


    if (q_owned) { free(qres); free(qkv); }   /* only the assembled pair is ours; global_f32 borrows from the cache */
    free(msgs); free(pre_h); free(prev_h); free(prev_blocks);
    if (rc != WUBU_INKLING2_OK) { free(blocks); return rc; }

    float *fin = (float *)malloc(sizeof(float) * d);
    float *fq = global_f32(ctx, "output_res_query.weight");
    if (!fin) { free(blocks); free(fq); return WUBU_INKLING2_ERR_IO; }
    /* Per-position logits for speculative verification. g_logits_all is NULL for every existing caller, so this
     * loop runs exactly once with pos = n_tok-1 and logits_out = logits - the same instructions as before.
     * Set it with in2_set_logits_all(buf) where buf is n_tok * vocab_size floats. */
    const int _n_hp = g_logits_all ? n_tok : 1;
    if (getenv("IN2_HP_TRACE"))
        fprintf(stderr, "[hp] n_tok=%d n_hp=%d g_logits_all=%p\n", n_tok, _n_hp, (void *) g_logits_all);
    for (int _hp = 0; _hp < _n_hp; ++_hp) {
    const int pos = g_logits_all ? _hp : (n_tok - 1);
    float *logits_out = g_logits_all ? g_logits_all + (size_t)pos * (size_t)cfg->vocab_size : logits;
    /* logits are only meaningful for the last position */
    const double _fw1 = in2_wall_now();
    const float *last = h + (size_t)pos * d;
    if (fq) in2_model_mix(blocks, n_blocks, n_tok * d, pos * d, last, fq, d, eps, fin);
    else    memcpy(fin, last, sizeof(float) * d);

    float *on = global_f32(ctx, "output_norm.weight");
    float out_h[1];
    (void)out_h;
    if (on) { in2_rmsnorm(fin, on, d, eps, fin); free(on); }
    if (getenv("IN2_DUMP_H")) {
        const char *hp = getenv("IN2_DUMP_H");
        FILE *hf = fopen(hp, "wb");
        if (hf) { fwrite(fin, sizeof(float), (size_t)d, hf); fclose(hf); }
        fprintf(stderr, "dumped final h (%d floats) to %s\n", d, hp);
    }


    /* LM head: 201024 x 2304 = 463M MACs per token, previously done as a scalar double dot over a 1.85 GB float
     * copy of the matrix. output.weight is Q8_0, so it goes through the translated AVX2 kernel in row chunks -
     * chunked because the kernel path reads a whole row block at a time and one call over all 201024 rows would
     * malloc ~492 MB. elem_off is a multiple of both the weight block (32) and the activation block, and d = 2304
     * keeps it a multiple of 64, so every chunk is legal for the kernels. Falls back to the float path unchanged
     * when the kernels are unavailable, so the old numbers stay reproducible with IN2_NOFAST=1. */
    int head_done = 0;
    /* IN2_SKIP_HEAD: run the whole forward and skip the head entirely (logits stay zero, tokens are meaningless, the
     * TIMING is the point). Only way to price the head in wall seconds without a thread-time sum, which is what the
     * phase counters are and what twice led me to the wrong answer. */
    if (getenv("IN2_SKIP_HEAD")) head_done = 1;
    /* FIRST attempt: whole-head single dispatch (one submit/token vs 24 chunk submits). */
    if (!head_done && !getenv("IN2_HEAD_EXACT") && !getenv("IN2_NO_VK_HEAD") && in2_head_vk_whole(ctx, cfg, d, fin, logits_out)) head_done = 1;
    /* IN2_HEAD_KERNEL turns on the chunked Q8_0 head on its own. IN2_FAST gates it together with every other kernel
     * call site, and that combination measures 2.60 tok/s against 8.13 -- so the head's win was never available
     * without the rest of the tree's slower kernel lane coming with it. The head is ~489 MB of Q8_0 read every token
     * (the largest single read in the model) against a 1.85 GB float copy through in2_matvec on the fallback. */
    /* GPU-or-die (user order): the Q8_0 kernel head is DEFAULT (in2_matvec_quant crash-gates inside);
     * IN2_HEAD_EXACT / IN2_NOFAST keep the exact-float CPU oracle reachable. */
    if (!head_done && !getenv("IN2_NOFAST") && !getenv("IN2_HEAD_EXACT")) {
        gguf_tensor_info *oinfo = NULL;
    in2_ph3_begin();
        if (wubu_inkling2_global_tensor(ctx, "output.weight", &oinfo) == 1 && oinfo) {
            wubu_in2_tensor_t ot;
            memset(&ot, 0, sizeof ot);
            ot.info = oinfo;
            ot.file_offset = (int64_t)ctx->data_blob_offset + (int64_t)oinfo->data_offset;
            /* Score an external vector against named unembed rows. This is the ground-truth hook for the DSpark
             * drafter: in2_matvec_quant takes an element offset, so a single row costs one row-length matvec
             * instead of the 201024-row head. Reads d floats little-endian from IN2_SCORE_VEC and prints
             * "SCORE <id> <dot>" per id in the comma-separated IN2_SCORE_IDS. Runs once per process. */
            { const char *_sv = getenv("IN2_SCORE_VEC");
              static int _scored = 0;
              if (_sv && !_scored) {
                  FILE *_sf = fopen(_sv, "rb");
                  if (_sf) {
                      float *_vec = (float *)malloc(sizeof(float) * (size_t)d);
                      if (_vec && fread(_vec, sizeof(float), (size_t)d, _sf) == (size_t)d) {
                          const char *_si = getenv("IN2_SCORE_IDS");
                          if (_si) {
                              const char *_p2 = _si;
                              while (*_p2) {
                                  char *_end = NULL;
                                  const long _id = strtol(_p2, &_end, 10);
                                  if (_end == _p2) break;
                                  _p2 = _end;
                                  while (*_p2 == ',' || *_p2 == ' ') ++_p2;
                                  if (_id <= 0 || _id >= cfg->vocab_size) continue;
                                  float _s = 0.0f;
                                  if (in2_matvec_quant(ctx, &ot, (int64_t)_id * d, _vec, 1, d, &_s) == WUBU_INKLING2_OK)
                                      fprintf(stderr, "SCORE %ld %.6f\n", _id, _s);
                              }
                          }
                      }
                      /* Full-vocabulary argmax for the same vector: chunked like the head so the kernel path
                       * sees legal blocks, keeping a running top-5. This is what turns a 12-candidate sanity
                       * check into a real acceptance measurement for the DSpark drafter. */
                      if (getenv("IN2_SCORE_ALL")) {
                          const int CH = 8192;
                          float *_buf = (float *)malloc(sizeof(float) * CH);
                          if (_buf) {
                              int _best[5] = { -1, -1, -1, -1, -1 };
                              float _bs[5] = { -1e30f, -1e30f, -1e30f, -1e30f, -1e30f };
                              for (int _r = 0; _r < cfg->vocab_size; _r += CH) {
                                  const int _n = (_r + CH <= cfg->vocab_size) ? CH : (cfg->vocab_size - _r);
                                  if (in2_matvec_quant(ctx, &ot, (int64_t)_r * d, _vec, _n, d, _buf) != WUBU_INKLING2_OK) break;
                                  for (int _i = 0; _i < _n; ++_i) {
                                      const float _s = _buf[_i];
                                      if (_s > _bs[4]) {
                                          int _k = 4;
                                          while (_k > 0 && _s > _bs[_k - 1]) {
                                              _bs[_k] = _bs[_k - 1]; _best[_k] = _best[_k - 1]; --_k;
                                          }
                                          _bs[_k] = _s; _best[_k] = _r + _i;
                                      }
                                  }
                              }
                              fprintf(stderr, "TOP5");
                              for (int _k = 0; _k < 5; ++_k) fprintf(stderr, " %d:%.6f", _best[_k], _bs[_k]);
                              fprintf(stderr, "\n");
                              free(_buf);
                          }
                      }
                      free(_vec); fclose(_sf);
                  }
                  _scored = 1;
              } }

            const int CHUNK = 8192;
            /* Keep the LM head's pages resident. The head is ~119 MB at 2.06 bpw and is read EVERY token, which is
             * ~64% of the measured 186 MB/token of disk traffic (READIO) for a tensor used once per token. Locking the
             * mapped pages changes no arithmetic - same pointer, same bytes, same kernel - it only stops the OS evicting
             * them, so token identity is exact by construction. Opt-in via IN2_LOCK_HEAD. */
            if (getenv("IN2_LOCK_HEAD")) {
                static int _hl_done;
                if (!_hl_done) {
                    extern int wubu_try_lock(void *, size_t);
                    const int _hty = ot.info ? ot.info->ggml_type : -1;
                    const int64_t _hrb = gguf_raw_size(_hty, d);
                    _hl_done = 1;
                    if (_hrb > 0 && ctx->data_blob)
                        fprintf(stderr, "HEADLOCK %s (%lld MB)\n",
                                wubu_try_lock((void *) (ctx->data_blob + ot.file_offset),
                                              (size_t) (_hrb * (int64_t) cfg->vocab_size)) ? "ok" : "refused",
                                (long long) (_hrb * (int64_t) cfg->vocab_size / (1024 * 1024)));
                }
            }
            head_done = 1;
            if (getenv("IN2_HEADTYPE"))
                fprintf(stderr, "HEADTYPE %s ty=%d dims=%d d=%d vocab=%d\n",
                        (ot.info && ot.info->name) ? ot.info->name : "?",
                        ot.info ? ot.info->ggml_type : -1,
                        ot.info ? ot.info->n_dims : -1, d, cfg->vocab_size);
            /* in2_wall_now(), not clock(): on Windows clock() sums CPU time across threads, so a threaded
             * head reports ~7x its wall cost (measured 0.281 "s" for a ~40 ms GEMM). This is the same trap
             * that produced the impossible "4.44 s of experts inside a 3.4 s run". */
            extern double in2_wall_now(void);
            const double _h0 = in2_wall_now();
            if (getenv("IN2_GPU_F16")) {
                /* whole-vocab in ONE call: the f16 lane already holds output.weight resident (it is part of the
                 * 646-tensor dense set), so this is one cuBLAS GEMM instead of 25 chunked CPU row-block matvecs.
                 * If the f16 file/dispatch is unavailable in2_matvec_quant falls back to its CPU path unchanged. */
                if (in2_matvec_quant(ctx, &ot, 0, fin, cfg->vocab_size, d, logits_out) != WUBU_INKLING2_OK)
                    head_done = 0;
            } else {
                /* Chunks write disjoint slices of logits_out and each row is an independent dot, so this is
                 * identity-safe. It was serial: 25 chunks x ~650 us = 16 ms of a 172 ms step on one thread. */
                int _hbad = 0;
#ifdef _OPENMP
                #pragma omp parallel for schedule(dynamic) num_threads(wubu_in2_threads())
#endif
                for (int r = 0; r < cfg->vocab_size; r += CHUNK) {
                    const int n = (r + CHUNK <= cfg->vocab_size) ? CHUNK : (cfg->vocab_size - r);
                    if (in2_matvec_quant(ctx, &ot, (int64_t)r * d, fin, n, d, logits_out + r) != WUBU_INKLING2_OK) {
                        _hbad = 1;
                    }
                }
                if (_hbad) head_done = 0;
            }
            if (!_hp && getenv("IN2_TIMETY")) {
                extern double in2_ty_sec[WUBU_TYPE_DOMAIN]; extern long in2_ty_calls[WUBU_TYPE_DOMAIN]; extern double in2_ty_macs[WUBU_TYPE_DOMAIN];
                double tot = 0.0;
                for (int _t = 0; _t < WUBU_TYPE_DOMAIN; ++_t) tot += in2_ty_sec[_t];
                for (int _t = 0; _t < WUBU_TYPE_DOMAIN; ++_t) if (in2_ty_sec[_t] > 0.0)
                    fprintf(stderr, "TY %3d calls=%5ld  %.3f s  %5.1f%%  %6.2f GOPS\n", _t, in2_ty_calls[_t],
                            in2_ty_sec[_t], 100.0 * in2_ty_sec[_t] / (tot > 0 ? tot : 1.0),
                            in2_ty_macs[_t] / (in2_ty_sec[_t] > 0 ? in2_ty_sec[_t] : 1.0) / 1e9);
                { extern double in2_lay_sec, in2_phase[8], in2_full_sec, in2_slide_sec;
                  static const char *_pn[8] = {"mix","q","k+v+conv","rel+sink","attn","gate+wo","resconv","moe"};
                  { extern double in2_arq_sec; extern long in2_arq_calls;
                    extern double in2_mixfn_sec, in2_alloc_sec;
                    fprintf(stderr, "  arq load   %.3f s  %ld calls\n", in2_arq_sec, in2_arq_calls);
                    extern double in2_tail_sec;
                    fprintf(stderr, "  in2_model_mix    %.3f s   mixh calloc %.3f s\n", in2_mixfn_sec, in2_alloc_sec);
                    fprintf(stderr, "  tailconv   %.3f s\n", in2_tail_sec);
                    in2_tail_sec = 0;
                    in2_arq_sec = 0; in2_arq_calls = 0; in2_mixfn_sec = 0; in2_alloc_sec = 0; }
                  { extern double in2_kvproj_sec, in2_kvconv_sec;
                    fprintf(stderr, "  kv proj %.3f s   kv conv+clip+store %.3f s\n", in2_kvproj_sec, in2_kvconv_sec);
                    in2_kvproj_sec = 0; in2_kvconv_sec = 0; }
                  { extern size_t in2_dq_bytes; extern int in2_dq_n; extern long in2_dq_miss;
                    fprintf(stderr, "  dequant cache: %d entries, %.0f MB, %ld uncached dequants\n", in2_dq_n, (double)in2_dq_bytes / 1048576.0, in2_dq_miss); }
                  fprintf(stderr, "PHASE layers=%.3f s   full=%.3f s  sliding=%.3f s\n", in2_lay_sec, in2_full_sec, in2_slide_sec);
                  in2_full_sec = 0; in2_slide_sec = 0;
                  { extern double in2_fph[8];
                    static const char *_fn2[7] = {"f_loads","f_mix+gate","f_q","f_kv+conv","f_attn","f_gate+wo","f_mlp+moe"};
                    for (int _i = 0; _i < 7; ++_i) if (in2_fph[_i] > 0.0)
                        fprintf(stderr, "  %-11s %.3f s\n", _fn2[_i], in2_fph[_i]);
                    for (int _i = 0; _i < 8; ++_i) in2_fph[_i] = 0; }
                  for (int _i = 0; _i < 8; ++_i)
                      fprintf(stderr, "  %-10s %.3f s  %5.1f%%\n", _pn[_i], in2_phase[_i],
                              100.0 * in2_phase[_i] / (in2_lay_sec > 0 ? in2_lay_sec : 1.0));
                  in2_lay_sec = 0;
                  for (int _i = 0; _i < 8; ++_i) in2_phase[_i] = 0; }
                /* in2_ty_* deliberately NOT reset here: they accumulate across the run so the exit dump in
                 * inkling_gen (IN2_TIMETY) shows totals instead of the already-cleared last forward. */
            }
            if (getenv("IN2_TIME")) fprintf(stderr, "HEAD %.3f s for %d rows x %d\n",
                    in2_wall_now() - _h0, cfg->vocab_size, d);
            if (!head_done) fprintf(stderr, "lm_head kernel path failed at vocab %d, falling back\n", cfg->vocab_size);
        }
    in2_ph3_end();
    }
    if (!head_done && !getenv("IN2_HEAD_EXACT")) in2_stinky_die("model:lm_head", -1);
    if (!head_done) {
        /* The default lane used to fall through to this: materialise the WHOLE unembed matrix, then one serial
         * in2_matvec over 201024 rows. Measured 0.698 s of a 3.0 s token -- 23% of the step, on the serial tail,
         * single-threaded. Read the rows straight out of the mapping and chunk the row space across threads instead:
         * each row is an independent dot writing its own logit, so this is identity-safe and needs no materialisation.
         * IN2_HEAD_SERIAL restores the old path for A/B. */
        gguf_tensor_info *oinfo = NULL;
        int done2 = 0;
        if (!getenv("IN2_HEAD_SERIAL") && wubu_inkling2_global_tensor(ctx, "output.weight", &oinfo) == 1 && oinfo) {
            wubu_in2_tensor_t ot;
            memset(&ot, 0, sizeof ot);
            ot.info = oinfo;
            ot.file_offset = (int64_t)ctx->data_blob_offset + (int64_t)oinfo->data_offset;
            /* 8192 rows a call is 24 dispatches for a 201024-row head, and the card path carries a stream sync per call,
             * so the chunk size is pure overhead there; 32768 gives 7 calls and the buffers are 131 KB. */
            const int CH = getenv("IN2_HEAD_CH") ? atoi(getenv("IN2_HEAD_CH")) : 8192;
            /* THE HEAD ON THE CARD, WHOLE, and note where this sits: the fast head block above is gated on
             * IN2_FAST/IN2_HEAD_KERNEL, and IN2_FAST measured 2.60 tok/s against 8.13, so in the default lane THIS is
             * the head -- 25 chunked row-block matvecs across threads, 2.44 ms each, 58.6 ms a token. The card does
             * the same 201024 x 2304 in one dispatch: 2.384 ms at 218.6 GB/s, measured. One weight read, one submit.
             * Any decline (no ICD, unmapped tensor, an unsupported type) leaves bad2/done2 untouched and the chunk
             * loop below runs exactly as before. */
            int bad2 = 0;
            /* The head's bytes are READ, not mapped: wubu_inkling2_map_ptr returns a non-canonical address for this
             * tensor in the lazy-read build (measured: map=0xfffffffff4b6ccc0), so leaning on the mapping here would be
             * a segfault dressed as a fast path. One 246 MB read, once, then the lane keeps the packed copy in VRAM and
             * no later token touches it again. */
            static int _hvk_off = 0;    /* declined, or the one read failed: stop trying */
            static int _hvk_up = 0;     /* bytes read and resident in VRAM: dispatch every token from now on */
            if (!_hvk_off && wubu_vk_matvec && getenv("IN2_VK_HEAD") &&
                oinfo->ggml_type == GGML_TYPE_IQ4_XS && d > 0 && (d % WUBU_QK_K) == 0) {
                const int64_t _rb = gguf_raw_size(23, d);
                const int64_t _nb = _rb * (int64_t) cfg->vocab_size;
                /* Read ONCE for the life of the process, and keep the buffer: the lane answers later calls from VRAM
                 * without touching these bytes, but if its cache ever wanted them again they must still be valid. The
                 * first version freed the buffer and re-read it on every token -- 246 MB at ~2.8 GB/s, 87 ms a token,
                 * which turned a 24x head win into a 40% token loss until the wall clock showed it. */
                static unsigned char *_hbuf = NULL;
                /* READ once; DISPATCH every token. The previous version set one flag for both, so the card answered the
                 * very first token and then switched itself off for the life of the process -- 95 of 96 tokens ran the
                 * head on the CPU after paying the 246 MB read and the upload, which is exactly the -8 % it measured.
                 * Residency means the bytes stop moving, not that the kernel stops running. */
                if (!_hvk_up) {
                    if (!_hbuf && _rb > 0 && _nb > 0) _hbuf = (unsigned char *) malloc((size_t) _nb);
                    if (!_hbuf || wubu_inkling2_read(ctx, &ot, _hbuf, _nb) != WUBU_INKLING2_OK) _hvk_off = 1;
                    else _hvk_up = 1;
                }
                if (_hvk_up) {
                    struct timespec _ts; clock_gettime(CLOCK_MONOTONIC, &_ts);
                    const double _h0 = (double) _ts.tv_sec + (double) _ts.tv_nsec * 1e-9;
                    const int _hr = wubu_vk_matvec((long long) ot.file_offset, _hbuf, 23, cfg->vocab_size, d, fin, logits_out);
                    if (getenv("IN2_VK_HEAD_DBG")) {
                        static long _hn; static double _hs;
                        clock_gettime(CLOCK_MONOTONIC, &_ts);
                        ++_hn; _hs += ((double) _ts.tv_sec + (double) _ts.tv_nsec * 1e-9) - _h0;
                        if (_hn % 8 == 0) fprintf(stderr, "HEADVK matvec %.2f ms/call avg over %ld calls, rows=%d\n",
                                                  1e3 * _hs / (double) _hn, _hn, (int) cfg->vocab_size);
                    }
                    if (_hr)
                        done2 = 1;
                    else _hvk_off = 1;                   /* declined once, never pay the read again */
                }
            }
            if (getenv("IN2_VK_HEAD") && !done2) {
                static int _once;
                if (!_once) { _once = 1;
                    fprintf(stderr, "HEADVK declined: global=%d type=%d d=%d vocab=%d matvec=%p vk_off=%d vk_up=%d\n",
                            (int) wubu_inkling2_global_tensor(ctx, "output.weight", &oinfo),
                            oinfo ? (int) oinfo->ggml_type : -1, d, (int) cfg->vocab_size,
                            (void *) (size_t) wubu_vk_matvec, _hvk_off, _hvk_up); }
            }
            if (!done2) {
#ifdef _OPENMP
                #pragma omp parallel for schedule(dynamic) num_threads(wubu_in2_threads())
#endif
                for (int r2 = 0; r2 < cfg->vocab_size; r2 += CH) {
                    const int n2 = (r2 + CH <= cfg->vocab_size) ? CH : (cfg->vocab_size - r2);
                    if (in2_matvec_quant(ctx, &ot, (int64_t)r2 * d, fin, n2, d, logits_out + r2) != WUBU_INKLING2_OK)
                        bad2 = 1;
                }
                done2 = !bad2;
            }
        }
        if (!done2) {
            float *Wo = global_f32(ctx, "output.weight");
            if (!Wo) { free(blocks); free(fin); free(fq); return WUBU_INKLING2_ERR_IO; }
            in2_matvec(Wo, fin, d, cfg->vocab_size, logits_out);
            free(Wo);
        }
    }
    /* Phase breakdown, OUTSIDE the head block.
     *
     * The existing in2_phase report lives inside `if (!head_done)`'s predecessor -- the block gated on IN2_FAST -- so in
     * the default lane it has been unreachable since that gate was added. Every IN2_TIMETY run this session printed
     * nothing from it, which is indistinguishable from a timer that does not exist. Printing here means it fires in
     * whatever lane is running.
     */
    if (getenv("IN2_TIMETY")) {
        extern double in2_phase[8], in2_lay_sec;
        static const char *pn[8] = {"mix", "q", "k+v+conv", "rel+sink", "attn", "gate+wo", "resconv", "moe"};
        double tot = 0.0;
        for (int i = 0; i < 8; ++i) tot += in2_phase[i];
        { extern double in2_norm_sec;
          fprintf(stderr, "PHASE layers=%.3f s  sum=%.3f s  norms=%.3f s (%.1f%%)  gap=%.3f s\n",
                  in2_lay_sec, tot, in2_norm_sec,
                  tot > 0 ? 100.0 * in2_norm_sec / tot : 0.0, in2_lay_sec - tot); }
        for (int i = 0; i < 8; ++i)
            fprintf(stderr, "  %-10s %7.3f s  %5.1f%%\n", pn[i], in2_phase[i],
                    tot > 0 ? 100.0 * in2_phase[i] / tot : 0.0);
    }
    const double _fw2 = in2_wall_now();
    if (!_hp && getenv("IN2_TIMETY"))
        fprintf(stderr, "FWD wall: embed+layers=%.3f s  head=%.3f s  (ntok=%d)\n", _fw1 - _fw0, _fw2 - _fw1, n_tok);
    const float cap = 30.0f;
    for (int i = 0; i < cfg->vocab_size; ++i) logits_out[i] = tanhf(logits_out[i] / cap) * cap;
    }

    /* Combined score for DSpark verification: final_i = base_i + dot(vec, unembed_i), which is exactly
     * k_dspark_score_cand_eval dot(corr, unembed_i) + cand_base[i] with cand_base being the head own logits.
     * Both terms are computed here in one process from the same tensor, so nothing is stitched together by hand.
     * base is recomputed from fin rather than reusing logits_out, which is scoped to the per-position loop.
     * IN2_ADD_VEC names a d-float little-endian vector; top-5 by combined score goes to stderr. */
    if (getenv("IN2_ADD_VEC")) {
        gguf_tensor_info *_aoi = NULL;
        wubu_in2_tensor_t _ot;
        memset(&_ot, 0, sizeof _ot);
        if (wubu_inkling2_global_tensor(ctx, "output.weight", &_aoi) == 1 && _aoi) {
            _ot.info = _aoi;
            _ot.file_offset = (int64_t)ctx->data_blob_offset + (int64_t)_aoi->data_offset;
            FILE *_af = fopen(getenv("IN2_ADD_VEC"), "rb");
            float *_av = (float *)malloc(sizeof(float) * (size_t)d);
            float *_bb = (float *)malloc(sizeof(float) * 8192);
            float *_cb = (float *)malloc(sizeof(float) * 8192);
            /* Base vector: default is this forward pass final hidden, but the DSpark drafting loop needs the
             * base logits of a *drafted slot*, so IN2_BASE_VEC overrides it with a file. */
            const char *_bp = getenv("IN2_BASE_VEC");
            float *_bv = NULL;
            if (_bp) {
                _bv = (float *)malloc(sizeof(float) * (size_t)d);
                FILE *_bf = _bv ? fopen(_bp, "rb") : NULL;
                if (_bf) { if (fread(_bv, sizeof(float), (size_t)d, _bf) != (size_t)d) { free(_bv); _bv = NULL; } fclose(_bf); }
                else { free(_bv); _bv = NULL; }
            }
            const float *_base = _bv ? _bv : fin;
            if (_af && _av && _bb && _cb && fread(_av, sizeof(float), (size_t)d, _af) == (size_t)d) {
                const int CH = 8192;
                int _best[5] = { -1, -1, -1, -1, -1 };
                float _bs[5] = { -1e30f, -1e30f, -1e30f, -1e30f, -1e30f };
                for (int _r = 0; _r < cfg->vocab_size; _r += CH) {
                    const int _n = (_r + CH <= cfg->vocab_size) ? CH : (cfg->vocab_size - _r);
                    if (in2_matvec_quant(ctx, &_ot, (int64_t)_r * d, _base, _n, d, _bb) != WUBU_INKLING2_OK) break;
                    if (in2_matvec_quant(ctx, &_ot, (int64_t)_r * d, _av, _n, d, _cb) != WUBU_INKLING2_OK) break;
                    for (int _i = 0; _i < _n; ++_i) {
                        const float _s = _bb[_i] + _cb[_i];
                        if (_s > _bs[4]) {
                            int _k = 4;
                            while (_k > 0 && _s > _bs[_k - 1]) { _bs[_k] = _bs[_k - 1]; _best[_k] = _best[_k - 1]; --_k; }
                            _bs[_k] = _s; _best[_k] = _r + _i;
                        }
                    }
                }
                fprintf(stderr, "ADD5");
                for (int _k = 0; _k < 5; ++_k) fprintf(stderr, " %d:%.6f", _best[_k], _bs[_k]);
                fprintf(stderr, "\n");
            }
            free(_av); free(_bb); free(_cb); free(_bv);
            if (_af) fclose(_af);
        }
    }
    /* The output matrix has 201024 rows but only 200058 are real tokens; the rest are padding rows whose
     * embeddings are meaningless. The reference drops the padded vocab before sampling, and without this
     * the first generation run selected id 200567 - an empty padding row - as its second token. */
    if (cfg->vocab_size_unpadded > 0 && cfg->vocab_size_unpadded < cfg->vocab_size)
        for (int i = cfg->vocab_size_unpadded; i < cfg->vocab_size; ++i) logits[i] = -1e30f;

    free(blocks); free(fin); free(fq);
    in2_kv_hier_shadow();   /* G16 shadow: read-only tier solve, env-gated inside */
    /* src_cur/src_next are the two 4*ND ping-pong buffers this forward cycles layer state through, allocated at the
     * top of the function and never released. Measured with tools/heaptrack-lite.c: two sites at one block per token,
     * 35.4 KB each, so ~71 KB per token -- 21 GB over a 300k context, after the 4.2 MB/token leak in the expert
     * matvec was fixed. Same class of defect: a buffer whose lifetime is the function, freed on some exits only. */
    free(src_cur); free(src_next);
    return WUBU_INKLING2_OK;
}

/* Full-prefix entry point: unchanged contract, so every existing caller keeps working. */
int in2_forward_seq(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                    const int *tokens, int n_tok, float *h, float *logits)
{
    in2_pool_boot();      /* idempotent: pins the allocator before anything big is allocated */
    in2_pool_reset();     /* per-forward bump arena: scratch is reused, not malloc'd, next token */
    in2_pool_trim();     /* hand back what the previous pass left mapped; measured cost is a syscall per token */
    in2_pool_stats("forward-in");
    return in2_forward_at(ctx, m, cfg, tokens, n_tok, 0, h, logits);
}
