/* wubu_inkling2_fullseq.c -- the full-attention layer over a token sequence.
 *
 * Same maths as in2_layer_full but generalised to n_tok with causal masking, so prefill and generation
 * share one code path. Differences from the sliding layer: three depth-mixed states with their own input
 * norms, tau-scaled q, dynamic k/v short convs, and attention over every earlier key (the relative bias
 * still dies outside 0..1023).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "wubu_inkling2.h"
#include "wubu_inkling2_kv.h"
#include "wubu_inkling2_kv_hier.h"
#include "wubu_inkling2_w16.h"
#include "wubu_vk_lane.h"

int wubu_vk_rmsnorm(const float *x, const float *w, int n, float eps, float *out, int rows);
int wubu_vk_bt_defer_begin(void);
int wubu_vk_bt_defer_collect(void);
int wubu_vk_rmsnorm3(const float *x, const float *w0, const float *w1, const float *w2, int n, float eps, float *out);
void in2_rmsnorm_unweighted(const float *x, int n, float eps, float *out);
void in2_rmsnorm(const float *x, const float *w, int n, float eps, float *out);
void in2_matvec(const float *W, const float *x, int n_in, int n_out, float *y);
long g_mv_full[6]; /* 0 span sink, 1 qkv disc, 2 wrel disc, 3 sink disc, 4 gate, 5 wo */
void in2_shortconv(const float *x, int n_tok, int channels, const float *w, int k, float *out);
void in2_shortconv_dynamic(const float *x, int n_tok, int channels, const float *stat,
                           const float *dyn_proj, const float *dyn_input, int hidden,
                           int n_head, int k, float *out);
void in2_l2_clip(float *x, const float *scale, int n_head, int dim, float threshold);
int wubu_vk_attn_win(const float *q, const float *K, const float *V, const float *bias, const float *sink, int nh, int hd, int kdim, int nkey, int kvh_stride, int gp, int jlo, int ext, float *out);
void in2_stinky_die(const char *site, int ty);
void in2_rel_bias_table(const float *rel_states, const float *P, int n_head, int d_rel, int extent, float *bias);
void in2_mix(const float *blocks, int n_blocks, int block_stride, int pos_off,
             const float *partial, const float *queries, int n_q, int d, float eps, float *out);
void in2_message_gate(const float *h, const float *message, const float *down, const float *forget,
                      const float *msgp, int d, int rank, float eps, float *out);
int  in2_moe(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
             int il, const float *x, int n_tok, float *out);
float *in2_tensor_to_f32(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t *n_out);

int in2_matvec_nt(gguf_ctx *ctx, const wubu_in2_tensor_t *t,
                  const float *X, int in_par, int n_in, int n_out, float *Y);
/* three type-8 projections in one region (see wubu_inkling2_fwd.c); returns 0 if it declined */
int in2_matvec_nt3(gguf_ctx *ctx, const wubu_in2_tensor_t *t0, const float *x0, int n0, float *y0,
                   const wubu_in2_tensor_t *t1, const float *x1, int n1, float *y1,
                   const wubu_in2_tensor_t *t2, const float *x2, int n2, float *y2, int n_in);
const float *in2_tensor_borrow(gguf_ctx *, const wubu_in2_tensor_t *);
int  in2_stream_base(void);
const unsigned char *wubu_inkling2_map_ptr(gguf_ctx *, const wubu_in2_tensor_t *);


/* IN2_FULL_CB seg1 span: steps 1-3 + relbias of a fullseq decode visit as ONE recorded graph
 * (mix, slot msggates, rmsnorm3, wq/clip/tau, wk+dynconv/clip, wv+dynconv/vnorms, wrel/clip/tau,
 * relbias). io_in packs [h | blocks(n_blocks) | msgs(4)]; io_out packs [xq | q | k | v | bias].
 * Host between segments: sink matvec (xq is graph-internal), KV stores, then the EXISTING attn_win
 * block runs unchanged on the span's q/bias/sink + host-cache K/V (stored post rows). Declines
 * (return 0, no stores made) fall back to the direct GPU path -- never to CPU compute. */
typedef struct {
    int state; /* 0 untried, 1 ready, 2 declined */
    vk_graph_t *g;
    float *io_in_map, *io_out_map;
    uint32_t *gpb;
    float *hk_map, *hv_map, *kraw_map, *vraw_map;
    int has_msgs, n_blocks, n_attn;
} full_span_t;
static full_span_t g_full_span[128][2][9]; /* [il][has_msgs][n_blocks]: pass shapes vary (2026-12-09) */

static int full_cb_tid(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t *tid, const void **rows, int *ty)
{
    if (!t || !t->info) return 0;
    wubu_in2_tensor_t sh = *t;
    const unsigned char *mp = wubu_inkling2_map_ptr(ctx, &sh);
    if (!mp) return 0;
    *tid = (int64_t) t->file_offset; *rows = mp; *ty = (int) t->info->ggml_type;
    return 1;
}
static uint64_t fbuf_t(vk_graph_t *g, gguf_ctx *ctx, const wubu_in2_tensor_t *t)
{
    int64_t n = 0;
    float *f = in2_tensor_to_f32(ctx, t, &n);
    if (!f || n <= 0) return 0;
    float *m = NULL;
    const uint64_t b = wubu_vk_graph_buf(g, (size_t) n * 4, 1, &m);
    if (b && m) memcpy(m, f, (size_t) n * 4);
    free(f);
    return b;
}
static int full_span_record(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                            int il, int vvis, int pos, int n_blocks, int has_msgs)
{
    const wubu_in2_layer_t *L = &m->layer[il];
    const int d = cfg->d_model, NH = cfg->n_head, NKV = cfg->n_kv_head, HD = cfg->head_dim;
    const int qdim = NH * HD, kdim = NKV * HD, DREL = 16, EXT = 1024;
    const float eps = cfg->rms_eps;
    const int n_attn = (cfg->attn_res_block > 0 && il % cfg->attn_res_block == 0) ? n_blocks - 1 : n_blocks;
    if (n_blocks < 0 || n_blocks > 8) return 0;
    full_span_t *S = &g_full_span[il][has_msgs ? 1 : 0][n_blocks];
    S->has_msgs = has_msgs; S->n_blocks = n_blocks; S->n_attn = n_attn;
    vk_graph_t *g = wubu_vk_graph_new();
    if (!g) return 0;
    S->g = g;
    const size_t in_floats = (size_t) d + (size_t) n_blocks * d + (has_msgs ? (size_t) 4 * d : 0);
    const size_t off_blk = (size_t) d, off_msg = (size_t) d + (size_t) n_blocks * d;
    const size_t o_xq = 0, o_q = (size_t) d, o_k = (size_t) d + qdim, o_v = o_k + kdim, o_bias = o_v + kdim;
    const size_t out_floats = o_bias + (size_t) NH * EXT;
    float *inm = NULL, *outm = NULL, *tmpm = NULL;
    const uint64_t io_in = wubu_vk_graph_buf(g, in_floats * 4, 1, &inm);
    const uint64_t io_out = wubu_vk_graph_buf(g, out_floats * 4, 1, &outm);
    const uint64_t gpb = wubu_vk_graph_buf(g, 8, 1, (float **) &S->gpb);
    const uint64_t streams = wubu_vk_graph_buf(g, (size_t) (n_attn + 1) * d * 4, 0, NULL);
    const uint64_t nr = wubu_vk_graph_buf(g, (size_t) (n_attn + 1) * d * 4, 0, NULL);
    const uint64_t stateb = wubu_vk_graph_buf(g, (size_t) 3 * d * 4, 0, NULL);
    const uint64_t gated = wubu_vk_graph_buf(g, (size_t) 3 * d * 4, 0, NULL);
    const uint64_t xq = wubu_vk_graph_buf(g, (size_t) d * 4, 0, NULL);
    const uint64_t xk = wubu_vk_graph_buf(g, (size_t) d * 4, 0, NULL);
    const uint64_t xv = wubu_vk_graph_buf(g, (size_t) d * 4, 0, NULL);
    const uint64_t qb = wubu_vk_graph_buf(g, (size_t) qdim * 4, 0, NULL);
    const uint64_t qcl = fbuf_t(g, ctx, &L->q_clip);
    const uint64_t krawb = wubu_vk_graph_buf(g, (size_t) kdim * 4, 1, &S->kraw_map);
    const uint64_t vrawb = wubu_vk_graph_buf(g, (size_t) kdim * 4, 1, &S->vraw_map);
    const uint64_t hk = wubu_vk_graph_buf(g, (size_t) 4 * kdim * 4, 1, &S->hk_map);
    const uint64_t hv = wubu_vk_graph_buf(g, (size_t) 4 * kdim * 4, 1, &S->hv_map);
    const uint64_t hkout = wubu_vk_graph_buf(g, (size_t) 4 * kdim * 4, 0, NULL);
    const uint64_t hvout = wubu_vk_graph_buf(g, (size_t) 4 * kdim * 4, 0, NULL);
    float *dibk_m = NULL, *dibv_m = NULL;
    const uint64_t dibk = wubu_vk_graph_buf(g, (size_t) 4 * d * 4, 1, &dibk_m);
    const uint64_t dibv = wubu_vk_graph_buf(g, (size_t) 4 * d * 4, 1, &dibv_m);
    if (dibk_m) memset(dibk_m, 0, (size_t) 4 * d * 4);
    if (dibv_m) memset(dibv_m, 0, (size_t) 4 * d * 4);
    const uint64_t dwk = wubu_vk_graph_buf(g, (size_t) 4 * NKV * 4 * 4, 0, NULL);
    const uint64_t dwv = wubu_vk_graph_buf(g, (size_t) 4 * NKV * 4 * 4, 0, NULL);
    const uint64_t rsb = wubu_vk_graph_buf(g, (size_t) NH * DREL * 4, 0, NULL);
    const uint64_t kclip = wubu_vk_graph_buf(g, (size_t) kdim * 4, 0, NULL);
    const uint64_t rcl = fbuf_t(g, ctx, &L->rel_clip);
    const uint64_t Pb = fbuf_t(g, ctx, &L->rel_bias);
    const uint64_t biasb = wubu_vk_graph_buf(g, (size_t) NH * EXT * 4, 0, NULL);
    const uint64_t hsx_q = wubu_vk_graph_buf(g, (size_t) (d / 16) * 4, 0, NULL);
    const uint64_t hsx_k = wubu_vk_graph_buf(g, (size_t) (d / 16) * 4, 0, NULL);
    const uint64_t hsx_v = wubu_vk_graph_buf(g, (size_t) (d / 16) * 4, 0, NULL);
    const uint64_t hsx_r = wubu_vk_graph_buf(g, (size_t) (d / 16) * 4, 0, NULL);
    const uint64_t qn = fbuf_t(g, ctx, &L->q_inp_norm), kn = fbuf_t(g, ctx, &L->k_inp_norm), vn = fbuf_t(g, ctx, &L->v_inp_norm);
    const uint64_t arq = fbuf_t(g, ctx, &L->attn_res_q);
    const uint64_t kcb = fbuf_t(g, ctx, &L->k_conv), vcb = fbuf_t(g, ctx, &L->v_conv);
    const uint64_t kpb = fbuf_t(g, ctx, &L->k_conv_proj), vpb = fbuf_t(g, ctx, &L->v_conv_proj);
    uint64_t dw_[3] = {0,0,0}, fw_[3] = {0,0,0}, gw_[3] = {0,0,0};
    if (has_msgs) for (int sl = 0; sl < 3; ++sl) {
        dw_[sl] = fbuf_t(g, ctx, &L->loop_down[sl]);
        fw_[sl] = fbuf_t(g, ctx, &L->loop_forget[sl]);
        gw_[sl] = fbuf_t(g, ctx, &L->loop_gain[sl]);
    }
    int64_t tid_q = 0, tid_k = 0, tid_v = 0, tid_r = 0;
    const void *rows_q = NULL, *rows_k = NULL, *rows_v = NULL, *rows_r = NULL;
    int ty_q = 0, ty_k = 0, ty_v = 0, ty_r = 0;
    const int tids_ok = full_cb_tid(ctx, &L->wq, &tid_q, &rows_q, &ty_q)
                     && full_cb_tid(ctx, &L->wk, &tid_k, &rows_k, &ty_k)
                     && full_cb_tid(ctx, &L->wv, &tid_v, &rows_v, &ty_v)
                     && full_cb_tid(ctx, &L->wrel, &tid_r, &rows_r, &ty_r);
    if (!io_in || !io_out || !gpb || !streams || !nr || !stateb || !gated || !xq || !xk || !xv || !qb || !qcl
        || !krawb || !vrawb || !hk || !hv || !hkout || !hvout || !dibk || !dibv || !dwk || !dwv || !rsb || !kclip || !rcl || !Pb || !biasb
        || !hsx_q || !hsx_k || !hsx_v || !hsx_r || !qn || !kn || !vn || !arq || !kcb || !vcb || !kpb || !vpb || !tids_ok
        || (has_msgs && (!dw_[0] || !dw_[1] || !dw_[2] || !fw_[0] || !fw_[1] || !fw_[2] || !gw_[0] || !gw_[1] || !gw_[2]))) {
        if (getenv("IN2_FULLDBG")) fprintf(stderr, "[FULLSPAN] decline-pre il=%d tids_ok=%d tys=%d/%d/%d/%d nulls io=%d/%d gpb=%d str=%d nr=%d xq=%d qcl=%d hk=%d dib=%d/%d hsx=%d qn=%d arq=%d kcb=%d kpb=%d rcl=%d Pb=%d bias=%d\n",
            il, tids_ok, ty_q, ty_k, ty_v, ty_r, !io_in, !io_out, !gpb, !streams, !nr, !xq, !qcl, !hk, !dibk, !dibv, !(hsx_q && hsx_k && hsx_v && hsx_r), !qn, !arq, !kcb, !kpb, !rcl, !Pb, !biasb);
        return 0;
    }
    S->io_in_map = inm; S->io_out_map = outm;
    S->gpb[0] = (uint32_t) pos; S->gpb[1] = 1024;
    if (!wubu_vk_graph_begin(g)) return 0;
    int ok = 1;
#define FOK(x) do { if (!(x)) ok = 0; } while (0)
    /* streams = [blocks(0..n_attn) | h]; in2_mix rmsnorms unweighted rows then mixattn(arq, nq=3) */
    FOK(wubu_vk_graph_rec_copy(g, io_in, off_blk * 4, streams, 0, (size_t) n_attn * d * 4));
    FOK(wubu_vk_graph_rec_copy(g, io_in, 0, streams, (size_t) n_attn * d * 4, (size_t) d * 4));
    wubu_vk_graph_rec_barrier(g);   /* copy legs -> rmsnorm */
    FOK(wubu_vk_graph_rec_rmsnorm(g, streams, 0, 0, 0, nr, 0, d, n_attn + 1, eps, 0));
    wubu_vk_graph_rec_barrier(g);
    FOK(wubu_vk_graph_rec_mixattn(g, nr, 0, arq, 0, stateb, 0, n_attn + 1, 3, d));
    wubu_vk_graph_rec_barrier(g);
    if (has_msgs) {
        for (int sl = 0; sl < 3; ++sl)
            FOK(wubu_vk_graph_rec_msggate_wide(g, stateb, (size_t) sl * d * 4, io_in, (off_msg + (size_t) sl * d) * 4,
                                               dw_[sl], 0, fw_[sl], 0, gw_[sl], 0, gated, (size_t) sl * d * 4, d, cfg->loop_gate_rank, eps));
        wubu_vk_graph_rec_barrier(g);
    }
    const uint64_t gatesrc = has_msgs ? gated : stateb;
    FOK(wubu_vk_graph_rec_rmsnorm(g, gatesrc, 0, qn, 0, xq, 0, d, 1, eps, 1));
    FOK(wubu_vk_graph_rec_rmsnorm(g, gatesrc, (size_t) d * 4, kn, 0, xk, 0, d, 1, eps, 1));
    FOK(wubu_vk_graph_rec_rmsnorm(g, gatesrc, (size_t) 2 * d * 4, vn, 0, xv, 0, d, 1, eps, 1));
    wubu_vk_graph_rec_barrier(g);
    /* q: bt + clip(tau) */
    FOK(wubu_vk_graph_rec_sumx(g, xq, 0, hsx_q, 0, 1, d));
    wubu_vk_graph_rec_barrier(g);
    FOK(wubu_vk_graph_rec_bt(g, tid_q, rows_q, ty_q, NH * HD, d, xq, hsx_q, qb));
    wubu_vk_graph_rec_barrier(g);
    FOK(wubu_vk_graph_rec_l2clip_tau(g, qb, qcl, gpb, NH, HD, cfg->qk_clip, 1, cfg->log_scale_alpha, cfg->log_scale_floor));
    wubu_vk_graph_rec_barrier(g);
    if (ok) wubu_vk_graph_rec_ts_mid(g, 8); /* TSFULL: pre (norms+bt-q+clip) done */
    /* k: bt -> kraw -> hk[3]; dynconv(4 rows, dib=[0,0,0,xk]) -> hkout; clip row3 (alpha=0: tau=1) */
    FOK(wubu_vk_graph_rec_sumx(g, xk, 0, hsx_k, 0, 1, d));
    wubu_vk_graph_rec_barrier(g);
    FOK(wubu_vk_graph_rec_bt(g, tid_k, rows_k, ty_k, kdim, d, xk, hsx_k, krawb));
    FOK(wubu_vk_graph_rec_sumx(g, xv, 0, hsx_v, 0, 1, d));
    wubu_vk_graph_rec_barrier(g);
    FOK(wubu_vk_graph_rec_bt(g, tid_v, rows_v, ty_v, kdim, d, xv, hsx_v, vrawb));
    wubu_vk_graph_rec_barrier(g);
    if (ok) wubu_vk_graph_rec_ts_mid(g, 4); /* TSFULL2: bt-k/v done */
    FOK(wubu_vk_graph_rec_copy(g, krawb, 0, hk, (size_t) 3 * kdim * 4, (size_t) kdim * 4));
    FOK(wubu_vk_graph_rec_copy(g, vrawb, 0, hv, (size_t) 3 * kdim * 4, (size_t) kdim * 4));
    FOK(wubu_vk_graph_rec_copy(g, xk, 0, dibk, (size_t) 3 * d * 4, (size_t) d * 4));
    FOK(wubu_vk_graph_rec_copy(g, xv, 0, dibv, (size_t) 3 * d * 4, (size_t) d * 4));
    wubu_vk_graph_rec_barrier(g);
    FOK(wubu_vk_graph_rec_dynconv(g, hk, kcb, dibk, kpb, dwk, hkout, 4, kdim, d, NKV, 4));
    FOK(wubu_vk_graph_rec_dynconv(g, hv, vcb, dibv, vpb, dwv, hvout, 4, kdim, d, NKV, 4));
    wubu_vk_graph_rec_barrier(g);
    if (ok) wubu_vk_graph_rec_ts_mid(g, 6); /* TSFULL2: dynconv done */
    FOK(wubu_vk_graph_rec_copy(g, hkout, (size_t) 3 * kdim * 4, kclip, 0, (size_t) kdim * 4));
    wubu_vk_graph_rec_barrier(g);
    FOK(wubu_vk_graph_rec_l2clip_tau(g, kclip, kclip, gpb, NKV, HD, 22.6274166f, 0, 0.0f, 1.0f));
    FOK(wubu_vk_graph_rec_rmsnorm(g, hvout, (size_t) 3 * kdim * 4, 0, 0, hvout, (size_t) 3 * kdim * 4, HD, NKV, eps, 0));
    wubu_vk_graph_rec_barrier(g);
    if (ok) wubu_vk_graph_rec_ts_mid(g, 9); /* TSFULL: mid (bt-k/v+dynconv) done */
    /* relbias: bt(wrel, xq) -> rs; clip(tau) -> relbias -> bias buf */
    FOK(wubu_vk_graph_rec_sumx(g, xq, 0, hsx_r, 0, 1, d));
    wubu_vk_graph_rec_barrier(g);
    FOK(wubu_vk_graph_rec_bt(g, tid_r, rows_r, ty_r, NH * DREL, d, xq, hsx_r, rsb));
    wubu_vk_graph_rec_barrier(g);
    FOK(wubu_vk_graph_rec_l2clip_tau(g, rsb, rcl, gpb, NH, DREL, cfg->rel_clip, 1, cfg->log_scale_alpha, cfg->log_scale_floor));
    wubu_vk_graph_rec_barrier(g);
    FOK(wubu_vk_graph_rec_relbias(g, rsb, Pb, biasb, NH, DREL, EXT));
    wubu_vk_graph_rec_barrier(g);
    /* io_out pack: [xq | q | k(hkout[3]) | v(hvout[3]) | bias] */
    FOK(wubu_vk_graph_rec_copy(g, xq, 0, io_out, o_xq * 4, (size_t) d * 4));
    FOK(wubu_vk_graph_rec_copy(g, qb, 0, io_out, o_q * 4, (size_t) qdim * 4));
    FOK(wubu_vk_graph_rec_copy(g, kclip, 0, io_out, o_k * 4, (size_t) kdim * 4));
    FOK(wubu_vk_graph_rec_copy(g, hvout, (size_t) 3 * kdim * 4, io_out, o_v * 4, (size_t) kdim * 4));
    FOK(wubu_vk_graph_rec_copy(g, biasb, 0, io_out, o_bias * 4, (size_t) NH * EXT * 4));
#undef FOK
    if (!ok || !wubu_vk_graph_end(g)) { if (getenv("IN2_FULLDBG")) fprintf(stderr, "[FULLSPAN] decline-rec il=%d tys=%d/%d/%d/%d\n", il, ty_q, ty_k, ty_v, ty_r); return 0; }
    wubu_vk_graph_set_io(g, S->io_in_map, in_floats * 4, S->io_out_map, out_floats * 4);
    return 1;
}

static int in2_full_span1(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                          int il, const float *h, const float *blocks, int n_blocks, const float *msgs,
                          in2_kv_t *kv, int vvis, int pos,
                          float **q_out, float **k_out, float **v_out, float **bias_out, float **sink_out, float **xq_out)
{
    const int d = cfg->d_model, NH = cfg->n_head, NKV = cfg->n_kv_head, HD = cfg->head_dim;
    const int qdim = NH * HD, kdim = NKV * HD, EXT = 1024;
    const int has_msgs = msgs != NULL;
    if (n_blocks < 0 || n_blocks > 8) return 0;
    full_span_t *S = &g_full_span[il][has_msgs ? 1 : 0][n_blocks];   /* keyed by layer: fullseq vvis cycles per token, unlike sliding */
    if (S->state == 0) S->state = full_span_record(ctx, m, cfg, il, vvis, pos, n_blocks, has_msgs) ? 1 : 2;
    if (getenv("IN2_FULLDBG") && S->state == 1) { static int _fdone; if (!_fdone) { _fdone = 1; fprintf(stderr, "[FULLSPAN] engaged il=%d\n", il); } }
    if (S->state != 1 || S->has_msgs != has_msgs || S->n_blocks != n_blocks) return 0;
    float *inm = S->io_in_map;
    memcpy(inm, h, (size_t) d * 4);
    memcpy(inm + d, blocks, (size_t) n_blocks * d * 4);
    if (has_msgs) memcpy(inm + (size_t) d + (size_t) n_blocks * d, msgs, (size_t) 4 * d * 4);
    S->gpb[0] = (uint32_t) pos;
    /* dynconv history: previous 3 raw rows (same source the direct path prepends) */
    const float *hkh = kv ? in2_kv_hist_k(kv, vvis, 3) : NULL;
    const float *hvh = kv ? in2_kv_hist_v(kv, vvis, 3) : NULL;
    if (hkh) memcpy(S->hk_map, hkh, (size_t) 3 * kdim * 4); else memset(S->hk_map, 0, (size_t) 3 * kdim * 4);
    if (hvh) memcpy(S->hv_map, hvh, (size_t) 3 * kdim * 4); else memset(S->hv_map, 0, (size_t) 3 * kdim * 4);
    if (!wubu_vk_graph_submit_io(S->g, inm)) { if (getenv("IN2_FULLDBG")) fprintf(stderr, "[FULLSPAN] run-fail submit il=%d\n", il); return 0; }
    if (!wubu_vk_graph_poll_io(S->g, S->io_out_map)) { if (getenv("IN2_FULLDBG")) fprintf(stderr, "[FULLSPAN] run-fail poll il=%d\n", il); return 0; }
    const size_t o_xq = 0, o_q = (size_t) d, o_k = (size_t) d + qdim, o_v = o_k + kdim, o_bias = o_v + kdim;
    const size_t out_floats_ = o_bias + (size_t) NH * EXT;
    float *qo = (float *) malloc((size_t) qdim * 4), *ko = (float *) malloc((size_t) kdim * 4);
    float *xqo = (float *) malloc((size_t) d * 4);
    float *vo = (float *) malloc((size_t) kdim * 4), *bo = (float *) malloc((size_t) NH * EXT * 4);
    float *so = (float *) malloc((size_t) NH * 4), *xqt = (float *) malloc((size_t) d * 4);
    if (!qo || !ko || !vo || !bo || !so || !xqt || !xqo) { free(qo); free(ko); free(vo); free(bo); free(so); free(xqt); free(xqo); return 0; }
    memcpy(xqt, S->io_out_map + o_xq, (size_t) d * 4);
    memcpy(xqo, S->io_out_map + o_xq, (size_t) d * 4);
    memcpy(qo, S->io_out_map + o_q, (size_t) qdim * 4);
    memcpy(ko, S->io_out_map + o_k, (size_t) kdim * 4);
    memcpy(vo, S->io_out_map + o_v, (size_t) kdim * 4);
    memcpy(bo, S->io_out_map + o_bias, (size_t) NH * EXT * 4);
    /* sink from the graph-internal xq (host matvec, the sliding span's sib pattern) -- before any KV store,
     * so a decline here still leaves the direct path untouched */
    if ((++g_mv_full[0], in2_matvec_nt(ctx, &m->layer[il].sink, xqt, 1, d, NH, so)) != WUBU_INKLING2_OK) { if (getenv("IN2_FULLDBG")) fprintf(stderr, "[FULLSPAN] run-fail sink il=%d\n", il); free(qo); free(ko); free(vo); free(bo); free(so); free(xqt); free(xqo); return 0; }
    free(xqt);
    if (kv) {
        in2_kv_store_raw(kv, vvis, S->kraw_map, S->vraw_map);
        in2_kv_store_post_k(kv, vvis, pos, ko);
        in2_kv_store_post_v(kv, vvis, pos, vo);
    }
    *q_out = qo; *k_out = ko; *v_out = vo; *bias_out = bo; *sink_out = so; *xq_out = xqo;
    return 1;
}


/* IN2_FPREP_CB: fullseq step8 prep span (rmsnorm [blocks|res] -> mixattn(ffn_res_q) ->
 * msggate_wide slot3 -> ffn rmsnorm -> moein), recorded graph keyed by il. Mirrors the
 * sliding step8 prep span. Decline -> direct GPU path below. */
typedef struct { vk_graph_t *g; int state; int n_blocks; float *streams_map; } fprep_span_t;
static fprep_span_t g_fprep_span[128][9]; /* [il][n_blocks] */

static int in2_fprep_span_record(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                                 int il, int n_blocks, const float *fq, const float *fn,
                                 const float *dw, const float *fw, const float *gw)
{
    if (n_blocks < 0 || n_blocks > 8) return 0;
    fprep_span_t *S = &g_fprep_span[il][n_blocks];
    const int d = cfg->d_model, nstr = n_blocks + 1, rank = cfg->loop_gate_rank;
    const float eps = cfg->rms_eps;
    vk_graph_t *g = wubu_vk_graph_new();
    if (!g) return 0;
    float *pfrq = NULL, *pdw = NULL, *pfw = NULL, *pgw = NULL, *pfn = NULL, *pmoein = NULL, *pmsg = NULL;
    const uint64_t hs = wubu_vk_graph_buf(g, sizeof(float) * (size_t) (nstr + 1) * d, 1, &S->streams_map);
    const uint64_t hnr = wubu_vk_graph_buf(g, sizeof(float) * (size_t) nstr * d, 0, NULL);
    const uint64_t htmp = wubu_vk_graph_buf(g, sizeof(float) * d, 0, NULL);
    const uint64_t hgated = wubu_vk_graph_buf(g, sizeof(float) * d, 0, NULL);
    const uint64_t hmsg_off = sizeof(float) * (size_t) nstr * d; /* offset INSIDE hs buf (handle stays hs) */
    (void) pmsg;
    const uint64_t hfrq = wubu_vk_graph_buf(g, sizeof(float) * d, 1, &pfrq);
    const uint64_t hdw = wubu_vk_graph_buf(g, sizeof(float) * (size_t) d * rank * 2, 1, &pdw);
    const uint64_t hfw = wubu_vk_graph_buf(g, sizeof(float) * (size_t) d * rank, 1, &pfw);
    const uint64_t hgw = wubu_vk_graph_buf(g, sizeof(float) * (size_t) d * rank, 1, &pgw);
    const uint64_t hfn = wubu_vk_graph_buf(g, sizeof(float) * d, 1, &pfn);
    const uint64_t hmoein = wubu_vk_graph_buf(g, sizeof(float) * d, 1, &pmoein);
    int ok = hs && hnr && htmp && hgated && hfrq && hdw && hfw && hgw && hfn && hmoein
          && S->streams_map && pfrq && pdw && pfw && pgw && pfn && pmoein;
    if (ok) {
        memcpy(pfrq, fq, sizeof(float) * d);
        memcpy(pdw, dw, sizeof(float) * (size_t) d * rank * 2);
        memcpy(pfw, fw, sizeof(float) * (size_t) d * rank);
        memcpy(pgw, gw, sizeof(float) * (size_t) d * rank);
        memcpy(pfn, fn, sizeof(float) * d);
        ok = wubu_vk_graph_begin(g) != 0
          && wubu_vk_graph_rec_rmsnorm(g, hs, 0, 0, 0, hnr, 0, d, nstr, eps, 0) != 0
          && (wubu_vk_graph_rec_barrier(g), 1)
          && wubu_vk_graph_rec_mixattn(g, hnr, 0, hfrq, 0, htmp, 0, nstr, 1, d) != 0
          && (wubu_vk_graph_rec_barrier(g), 1)
          && wubu_vk_graph_rec_msggate_wide(g, htmp, 0, hs, hmsg_off, hdw, 0, hfw, 0, hgw, 0, hgated, 0, d, rank, eps) != 0
          && (wubu_vk_graph_rec_barrier(g), 1)
          && wubu_vk_graph_rec_rmsnorm(g, hgated, 0, hfn, 0, hmoein, 0, d, 1, eps, 1) != 0
          && wubu_vk_graph_end(g) != 0;
        if (ok) wubu_vk_graph_set_io(g, S->streams_map, sizeof(float) * (size_t) (nstr + 1) * d, pmoein, sizeof(float) * d);
    }
    if (!ok) { wubu_vk_graph_free(g); S->g = NULL; S->streams_map = NULL; return 0; }
    S->g = g; S->n_blocks = n_blocks;
    return 1;
}

static int in2_fprep_span_run(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                              int il, int n_blocks, const float *blocks, const float *res,
                              const float *fq, const float *fn, const float *dw, const float *fw, const float *gw,
                              const float *msg3, float *moein_out)
{
    if (n_blocks < 0 || n_blocks > 8) return 0;
    fprep_span_t *S = &g_fprep_span[il][n_blocks];
    const int d = cfg->d_model;
    if (S->state == 0) S->state = in2_fprep_span_record(ctx, m, cfg, il, n_blocks, fq, fn, dw, fw, gw) ? 1 : 2;
    if (S->state != 1 || S->n_blocks != n_blocks || !S->g) return 0;
    memcpy(S->streams_map, blocks, sizeof(float) * (size_t) n_blocks * d);
    memcpy(S->streams_map + (size_t) n_blocks * d, res, sizeof(float) * d);
    memcpy(S->streams_map + (size_t) (n_blocks + 1) * d, msg3, sizeof(float) * d);
    if (!wubu_vk_graph_submit_io(S->g, S->streams_map)) return 0;
    return wubu_vk_graph_poll_io(S->g, moein_out) == 1;
}

/* No-msgs fprep variant (2026-12-09): il5/il23 fullseq layers have msgs==NULL every visit, so the msggate
 * fprep span never engages there (272 discrete mix submits @64 measured at fullseq step8). Same chain minus
 * msggate_wide. Keyed [il][n_blocks]. */
static fprep_span_t g_fprep_span_nm[128][9];
static int in2_fprep_nm_record(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                               int il, int n_blocks, const float *fq, const float *fn)
{
    (void) ctx;
    if (n_blocks < 0 || n_blocks > 8) return 0;
    fprep_span_t *S = &g_fprep_span_nm[il][n_blocks];
    const int d = cfg->d_model, nstr = n_blocks + 1;
    const float eps = cfg->rms_eps;
    vk_graph_t *g = wubu_vk_graph_new();
    if (!g) return 0;
    float *pfrq = NULL, *pfn = NULL, *pmoein = NULL;
    const uint64_t hs = wubu_vk_graph_buf(g, sizeof(float) * (size_t) nstr * d, 1, &S->streams_map);
    const uint64_t hnr = wubu_vk_graph_buf(g, sizeof(float) * (size_t) nstr * d, 0, NULL);
    const uint64_t htmp = wubu_vk_graph_buf(g, sizeof(float) * d, 0, NULL);
    const uint64_t hfrq = wubu_vk_graph_buf(g, sizeof(float) * d, 1, &pfrq);
    const uint64_t hfn = wubu_vk_graph_buf(g, sizeof(float) * d, 1, &pfn);
    const uint64_t hmoein = wubu_vk_graph_buf(g, sizeof(float) * d, 1, &pmoein);
    int ok = hs && hnr && htmp && hfrq && hfn && hmoein && S->streams_map && pfrq && pfn && pmoein;
    if (ok) {
        memcpy(pfrq, fq, sizeof(float) * d);
        memcpy(pfn, fn, sizeof(float) * d);
        ok = wubu_vk_graph_begin(g) != 0
          && wubu_vk_graph_rec_rmsnorm(g, hs, 0, 0, 0, hnr, 0, d, nstr, eps, 0) != 0
          && (wubu_vk_graph_rec_barrier(g), 1)
          && wubu_vk_graph_rec_mixattn(g, hnr, 0, hfrq, 0, htmp, 0, nstr, 1, d) != 0
          && (wubu_vk_graph_rec_barrier(g), 1)
          && wubu_vk_graph_rec_rmsnorm(g, htmp, 0, hfn, 0, hmoein, 0, d, 1, eps, 1) != 0
          && wubu_vk_graph_end(g) != 0;
        if (ok) wubu_vk_graph_set_io(g, S->streams_map, sizeof(float) * (size_t) nstr * d, pmoein, sizeof(float) * d);
    }
    if (!ok) { wubu_vk_graph_free(g); S->g = NULL; S->streams_map = NULL; return 0; }
    S->g = g; S->n_blocks = n_blocks;
    return 1;
}
static int in2_fprep_nm_run(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                            int il, int n_blocks, const float *blocks, const float *res,
                            const float *fq, const float *fn, float *moein_out)
{
    if (n_blocks < 0 || n_blocks > 8) return 0;
    fprep_span_t *S = &g_fprep_span_nm[il][n_blocks];
    const int d = cfg->d_model;
    if (S->state == 0) S->state = in2_fprep_nm_record(ctx, m, cfg, il, n_blocks, fq, fn) ? 1 : 2;
    if (S->state != 1 || S->n_blocks != n_blocks || !S->g) return 0;
    memcpy(S->streams_map, blocks, sizeof(float) * (size_t) n_blocks * d);
    memcpy(S->streams_map + (size_t) n_blocks * d, res, sizeof(float) * d);
    if (!wubu_vk_graph_submit_io(S->g, S->streams_map)) return 0;
    return wubu_vk_graph_poll_io(S->g, moein_out) == 1;
}

/* fullseq seg2 span (IN2_SEG2_CB, default on): step5 gated output projection in one graph.
 * io_in (one contiguous graph buffer) = [xq(d) | attn_out(qdim)], io_out = [ao(d)].
 * rec: copy attn_out slice -> sumx(xq) -> bt Wg -> barrier -> gatemul -> barrier -> sumx -> bt Wo.
 * Handles never carry byte offsets (fprep lesson); decline -> direct GPU path (never CPU). */
typedef struct { vk_graph_t *g; int state; float *io_in_map, *io_out_map; } seg2_span_t;
static seg2_span_t g_seg2_span[128];

static int in2_seg2_span_record(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg, int il)
{
    const wubu_in2_layer_t *L = &m->layer[il];
    const int d = cfg->d_model, NH = cfg->n_head, HD = cfg->head_dim;
    const int qdim = NH * HD;
    int64_t tid_wg = 0, tid_wo = 0; const void *rwg = NULL, *rwo = NULL; int ty_wg = -1, ty_wo = -1;
    if (!full_cb_tid(ctx, &L->wgate, &tid_wg, &rwg, &ty_wg)) return 0;
    if (!full_cb_tid(ctx, &L->wo, &tid_wo, &rwo, &ty_wo)) return 0;
    /* (2026-12-09: an early alloc of 4 floats for hsx/hsg let rec_sumx overrun into neighbours at
     * il23; bt K-quant correctness itself is proven by tools/test_bt_kquant.c.) */
    seg2_span_t *S = &g_seg2_span[il];
    vk_graph_t *g = wubu_vk_graph_new();
    if (!g) return 0;
    S->g = g;
    const uint64_t hin = wubu_vk_graph_buf(g, sizeof(float) * (size_t) (d + qdim), 1, &S->io_in_map);
    const uint64_t hao = wubu_vk_graph_buf(g, sizeof(float) * (size_t) d, 1, &S->io_out_map);
    const uint64_t hao_in = wubu_vk_graph_buf(g, sizeof(float) * (size_t) qdim, 1, NULL);
    const uint64_t hsx = wubu_vk_graph_buf(g, sizeof(float) * (size_t) (d / 16), 1, NULL); /* sumx writes n/16 floats */
    const uint64_t hgate = wubu_vk_graph_buf(g, sizeof(float) * (size_t) qdim, 1, NULL);
    const uint64_t hgated = wubu_vk_graph_buf(g, sizeof(float) * (size_t) qdim, 1, NULL);
    const uint64_t hsg = wubu_vk_graph_buf(g, sizeof(float) * (size_t) (qdim / 16), 1, NULL);
    if (!hin || !hao || !hao_in || !hsx || !hgate || !hgated || !hsg || !S->io_in_map || !S->io_out_map) { wubu_vk_graph_free(g); S->g = NULL; return 0; }
    const size_t ao_off = sizeof(float) * (size_t) d;
    int ok = 1;
    ok = ok && wubu_vk_graph_rec_copy(g, hin, ao_off, hao_in, 0, sizeof(float) * (size_t) qdim) != 0; wubu_vk_graph_rec_barrier(g);
    ok = ok && wubu_vk_graph_rec_sumx(g, hin, 0, hsx, 0, 1, d) != 0; wubu_vk_graph_rec_barrier(g);
    ok = ok && wubu_vk_graph_rec_bt(g, tid_wg, rwg, ty_wg, qdim, d, hin, hsx, hgate) != 0; wubu_vk_graph_rec_barrier(g);
    ok = ok && wubu_vk_graph_rec_gatemul(g, hao_in, hgate, hgated, qdim) != 0; wubu_vk_graph_rec_barrier(g);
    ok = ok && wubu_vk_graph_rec_sumx(g, hgated, 0, hsg, 0, 1, qdim) != 0; wubu_vk_graph_rec_barrier(g);
    ok = ok && wubu_vk_graph_rec_bt(g, tid_wo, rwo, ty_wo, d, qdim, hgated, hsg, hao) != 0; wubu_vk_graph_rec_barrier(g);
    ok = ok && wubu_vk_graph_end(g) != 0;
    if (!ok) { wubu_vk_graph_free(g); S->g = NULL; return 0; }
    wubu_vk_graph_set_io(g, S->io_in_map, sizeof(float) * (size_t) (d + qdim), S->io_out_map, sizeof(float) * (size_t) d);
    return 1;
}

static int in2_seg2_span_run(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                             int il, const float *xq, const float *attn_out, float *ao_out)
{
    seg2_span_t *S = &g_seg2_span[il];
    const int d = cfg->d_model, NH = cfg->n_head, HD = cfg->head_dim;
    const int qdim = NH * HD;
    if (S->state == 0) S->state = in2_seg2_span_record(ctx, m, cfg, il) ? 1 : 2;
    if (S->state != 1 || !S->g) return 0;
    memcpy(S->io_in_map, xq, sizeof(float) * (size_t) d);
    memcpy(S->io_in_map + d, attn_out, sizeof(float) * (size_t) qdim);
    if (!wubu_vk_graph_submit_io(S->g, S->io_in_map)) return 0;
    return wubu_vk_graph_poll_io(S->g, ao_out) == 1;
}


void in2_full_states_dump(void) {
    fprintf(stderr, "SPANSTATES fullseg1[128]: ");
    for (int i = 0; i < 128; ++i) for (int h2 = 0; h2 < 2; ++h2) for (int j = 0; j < 9; ++j) if (g_full_span[i][h2][j].state) fprintf(stderr, "%d.%d.%d:%d ", i, h2, j, g_full_span[i][h2][j].state);
    fprintf(stderr, "\nSPANSTATES seg2[128]: ");
    for (int i = 0; i < 128; ++i) if (g_seg2_span[i].state) fprintf(stderr, "%d:%d ", i, g_seg2_span[i].state);
    fprintf(stderr, "\nSPANSTATES fprep[128]: ");
    for (int i = 0; i < 128; ++i) for (int j = 0; j < 9; ++j) if (g_fprep_span[i][j].state) fprintf(stderr, "%d.%d:%d ", i, j, g_fprep_span[i][j].state);
    fprintf(stderr, "\n");
}
int  in2_layer_full_seq(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                       int il, float *h, int n_tok, int pos0, const float *blocks, int n_blocks,
                       const float *msgs, const int *pos)
{
    const wubu_in2_layer_t *L = &m->layer[il];
    const int d = cfg->d_model, NH = cfg->n_head, NKV = cfg->n_kv_head, HD = cfg->head_dim;
    const int qdim = NH * HD, kdim = NKV * HD, DREL = 16, EXT = 1024;
    /* pos == NULL is the contiguous batch every existing caller produces (position pos0 + t). A non-NULL array
     * carries one absolute position per token, which is what several independent sequences sharing one cache
     * need: sequence i sits at its own base + len, so a batch can serve N streams at once. Nothing else in the
     * layer changes -- the same code runs with POS(t) == pos0 + t when pos is NULL, so the oracle gate is the
     * regression test for the contiguous path. */
    #define POS(t) (pos ? (pos)[(size_t)(t)] : (pos0 + (t)))
    int _maxp = pos0 + (n_tok > 0 ? n_tok - 1 : 0);
    if (pos) { for (int _t = 0; _t < n_tok; ++_t) if (pos[_t] > _maxp) _maxp = pos[_t]; }
    int vvis = 0, kv_pos0 = pos0;
    in2_kv_t *kv = in2_kv_current(&vvis, &kv_pos0);
    if (!kv) kv_pos0 = pos0;
    if (kv && getenv("IN2_KV_TRACE")) fprintf(stderr, "FULL il=%d visit=%d pos0=%d n_tok=%d\n", il, vvis, kv_pos0, n_tok);
    const float eps = cfg->rms_eps;
    const size_t ND = (size_t)n_tok * d;
    extern double in2_wall_now(void);
    extern double in2_fph[8];
    double _fph = in2_wall_now();
    #define FP2(i) do { const double _n = in2_wall_now(); in2_fph[i] += _n - _fph; _fph = _n; } while (0)

    /* Borrowed rather than copied: in2_mix takes const float*, so the dequant cache's own buffer is usable
     * directly and the pointer must not be freed here. MEASURED SIZE: this tensor is 2304 floats (9 KB), not
     * the 2304x2304 matrix an earlier comment claimed - reading the GGUF header shows dims=[2304] type=0 for
     * blk.N.attn_res_query.weight. The change is therefore neutral in time (~3.00 vs 3.03 tok/s); it is kept
     * only because it removes the per-visit allocation. */
    const float *arq = in2_tensor_borrow(ctx, &L->attn_res_q);
    float *qn = in2_tensor_to_f32(ctx, &L->q_inp_norm, NULL);
    float *kn = in2_tensor_to_f32(ctx, &L->k_inp_norm, NULL);
    float *vn = in2_tensor_to_f32(ctx, &L->v_inp_norm, NULL);
    if (!arq || !qn || !kn || !vn) {
        free(qn); free(kn); free(vn);
        return WUBU_INKLING2_ERR_IO;
    }

    FP2(0); /* loads */
    float *span_q = NULL, *span_k = NULL, *span_v = NULL, *span_bias = NULL, *span_sink = NULL, *span_xq = NULL;
    int span_done = 0;
    if (!getenv("IN2_NO_FULL_CB") && n_tok == 1 && !pos && kv && !getenv("IN2_KV_HIER_WIRE")
        && !getenv("IN2_NO_FULL_KERNEL") && !getenv("IN2_QKV_FUSED") && !getenv("IN2_QNT") && !getenv("IN2_NO_GPU_ATTN"))
        span_done = in2_full_span1(ctx, m, cfg, il, h, blocks, n_blocks, msgs, kv, vvis, POS(0),
                                   &span_q, &span_k, &span_v, &span_bias, &span_sink, &span_xq);
    /* 1. three depth-mixed states per position (q, k, v inputs), then the message gates. */
    float *state = (float *)calloc((size_t)3 * ND, sizeof(float));
    if (!state) { free(qn); free(kn); free(vn); return WUBU_INKLING2_ERR_IO; }
    /* boundary: exclude the entry this layer's caller already appended (see the sliding layer) */
    const int n_attn = (cfg->attn_res_block > 0 && il % cfg->attn_res_block == 0)
                     ? n_blocks - 1 : n_blocks;
    for (int t = 0; !span_done && t < n_tok; ++t) {
        in2_mix(blocks, n_attn, n_tok * d, t * d, h + (size_t)t * d, arq, 3, d, eps,
                state + (size_t)t * 3 * d);
    }
    if (il == 5 && getenv("IN2_DUMP_FULLMIX")) {
        char mp[512]; snprintf(mp, sizeof mp, "%s/L%02d_mix.bin", getenv("IN2_DUMP_FULLMIX"), il);
        FILE *mf = fopen(mp, "wb");
        if (mf) { fwrite(state, sizeof(float), (size_t)n_tok * 3 * d, mf); fclose(mf); }
    }

    /* GATEW: the block that the 19.9 ms "mix+gate" bracket is mostly made of, timed on its own. It was never
     * separated from the mix, which is only 1.6 ms of that bracket (see MIXW). */
    const double _gw0 = in2_wall_now();
    for (int sl = 0; sl < 3 && msgs && !span_done; ++sl) {
        /* Borrowed: read-only message-gate weights. These were copied and freed per visit. */
        const float *dw = in2_tensor_borrow(ctx, &L->loop_down[sl]);
        const float *fw = in2_tensor_borrow(ctx, &L->loop_forget[sl]);
        const float *gw = in2_tensor_borrow(ctx, &L->loop_gain[sl]);
        if (dw && fw && gw) {
            for (int t = 0; t < n_tok; ++t) {
                float *dst = state + (size_t)t * 3 * d + (size_t)sl * d;
                float *gated = (float *)calloc((size_t)d, sizeof(float));
                in2_message_gate(dst, msgs + ((size_t)t * 4 + sl) * d, dw, fw, gw, d, cfg->loop_gate_rank, eps, gated);
                memcpy(dst, gated, sizeof(float) * d);
                free(gated);
            }
        }
        /* dw/fw/gw are borrowed from the dequant cache, not owned here */
    }
    { extern double in2_gate_sec; extern long in2_gate_n;
      in2_gate_sec += in2_wall_now() - _gw0; ++in2_gate_n; }

    float *xq = (float *)calloc(ND, sizeof(float));
    if (span_done && xq && span_xq) { memcpy(xq, span_xq, sizeof(float) * ND); free(span_xq); span_xq = NULL; }   /* step5 Wg reads host xq */
    float *xk = (float *)calloc(ND, sizeof(float));
    float *xv = (float *)calloc(ND, sizeof(float));
    if (!xq || !xk || !xv) {
        free(qn); free(kn); free(vn); free(state); free(xq); free(xk); free(xv);
        return WUBU_INKLING2_ERR_IO;
    }
    if (!span_done && !getenv("IN2_NO_GPU_NORM")) {
        float *_n3 = (float *)malloc(sizeof(float) * (size_t)3 * d);
        if (!_n3) { free(qn); free(kn); free(vn); free(state); free(xq); free(xk); free(xv); return WUBU_INKLING2_ERR_IO; }
        for (int t = 0; t < n_tok; ++t) {   /* one submit for q/k/v norms (3 weights, test_rmsnorm rmsnorm3 PASS) */
            if (!wubu_vk_rmsnorm3(state + (size_t)t * 3 * d, qn, kn, vn, d, eps, _n3)) { free(_n3); in2_stinky_die("fullseq:qkv_norms3", il); }
            memcpy(xq + (size_t)t * d, _n3,             sizeof(float) * (size_t) d);
            memcpy(xk + (size_t)t * d, _n3 + (size_t)d, sizeof(float) * (size_t) d);
            memcpy(xv + (size_t)t * d, _n3 + (size_t)2 * d, sizeof(float) * (size_t) d);
        }
        free(_n3);
    } else if (!span_done) for (int t = 0; t < n_tok; ++t) {
        const float *s = state + (size_t)t * 3 * d;
        in2_rmsnorm(s,         qn, d, eps, xq + (size_t)t * d);
        in2_rmsnorm(s + d,     kn, d, eps, xk + (size_t)t * d);
        in2_rmsnorm(s + 2 * d, vn, d, eps, xv + (size_t)t * d);
    }

    if (!span_done && il == 5 && getenv("IN2_DUMP_FULLQ")) {
        /* the three depth-mixed states, their norms' outputs, and q - so the state->norm->q/k/v mapping
         * (an ordering assumption) can be checked rather than trusted */
        FILE *qf = fopen(getenv("IN2_DUMP_FULLQ"), "wb");
        if (qf) {
            fwrite(state, sizeof(float), 3 * (size_t)n_tok * d, qf);
            fwrite(xq, sizeof(float), (size_t)n_tok * d, qf);
            fwrite(xk, sizeof(float), (size_t)n_tok * d, qf);
            fwrite(xv, sizeof(float), (size_t)n_tok * d, qf);
            fclose(qf);
        }
    }

    FP2(1); /* mix+gates */
    /* IN2_QSPLIT: the q phase is FP2(1)..FP2(2) and covers a q_clip dequant, a calloc AND the wq matvec.
     * Split it so the 16 % is attributed to what costs it rather than to the label. */
    static double qs_prep = 0.0, qs_mm = 0.0; static int qs_cnt = 0;
    const int qsplit = getenv("IN2_QSPLIT") != NULL;
    const double _qt0 = qsplit ? in2_wall_now() : 0.0;
    /* 2. q with scaled clip and tau (tau is 1.0 at positions below 8192, so it only bites on long context) */
    /* q/k/v are the only projections with no quantised path, so they read a borrowed float view: 38.2 MB per layer
     * per position, 1,836 MB across 48 layers, against 488 MB for the same weights quantised. IN2_FULL_KERNEL routes
     * them through in2_matvec_nt like wrel/sink/gate/wo, and the borrow is skipped entirely when it does - the point
     * is to stop touching the float view, not merely to add a second way to read it. */
    const int qkv_kernel = !getenv("IN2_NO_FULL_KERNEL");
    /* IN2_QKV_FUSED (decode only): wq/wk/wv run as one region so each thread streams a long contiguous run instead
     * of three short ones. It needs kraw/vraw, which are allocated below, so the q matvec and the k/v matvec are
     * skipped here and all three run after the k/v buffers exist. Any tensor that is not type 8 makes it decline and
     * the skipped work is redone the normal way, so the fallback is exact rather than approximate. */
    const int fuse3 = qkv_kernel && n_tok == 1 && getenv("IN2_QKV_FUSED") != NULL;
    /* IN2_W16: stage wq as f16 instead of f32 -- half the bytes for a matrix decode streams eight times a token. The
     * f32 borrow stays available and is the fallback when the tensor does not fit the f16 budget. */
    const int w16on = getenv("IN2_W16") != NULL;
    const unsigned short *Wq16 = (qkv_kernel || !w16on) ? NULL : in2_tensor_w16(ctx, &L->wq);
    const float *Wq = (qkv_kernel || Wq16) ? NULL : in2_tensor_borrow(ctx, &L->wq);   /* table-owned, never freed */
    float *qcl = in2_tensor_to_f32(ctx, &L->q_clip, NULL);
    float *q = span_done ? span_q : (float *)calloc((size_t)n_tok * qdim, sizeof(float));
    if ((!qkv_kernel && !Wq && !Wq16) || !q) { free(qn); free(kn); free(vn); free(state); free(xq); free(xk); free(xv);
                     free(qcl); free(q); return WUBU_INKLING2_ERR_IO; }
    const double _qt1 = qsplit ? in2_wall_now() : 0.0;
    /* The whole projection batch in ONE call instead of one call per token. The per-token form passes n0 = 1, so the
     * weight row is re-read for every position and no kernel can amortise it -- that is why prefill is flat in prompt
     * length. Gated (IN2_QNT) until measured against the per-token form on the same binary. */
    const int q_batch = (!span_done && qkv_kernel && !fuse3 && n_tok > 1 && getenv("IN2_QNT")) ? 1 : 0;
    if (q_batch) (++g_mv_full[1], in2_matvec_nt(ctx, &L->wq, xq, n_tok, d, qdim, q));
    for (int t = 0; !span_done && t < n_tok; ++t) {
        float *qt = q + (size_t)t * qdim;
        if (fuse3) continue;   /* in2_matvec_nt3 below does wq, then clip+tau, in the same region as wk/wv */
        if (q_batch) { /* computed above for the whole batch */ }
        else if (qkv_kernel) in2_matvec_nt(ctx, &L->wq, xq + (size_t)t * d, 1, d, qdim, qt);
        else if (Wq16)  in2_matvec_w16(Wq16, xq + (size_t)t * d, d, qdim, qt);
        else            in2_matvec(Wq, xq + (size_t)t * d, d, qdim, qt);
        in2_l2_clip(qt, qcl, NH, HD, cfg->qk_clip);
        /* tau = 1 + alpha * log(max(1, (pos+1)/floor)); reads 1.0 for every position below the floor.
         * It scales the relative-bias query as well as q (llama.cpp inkling2.cpp:357-358), which the
         * port previously missed - invisible at short context, wrong past the floor. */
        const float tau = 1.0f + cfg->log_scale_alpha *
            logf(fmaxf(((float)(POS(t)) + 1.0f) / (float)cfg->log_scale_floor, 1.0f));
        for (int i = 0; i < qdim; ++i) qt[i] *= tau;
    }
    if (!fuse3 && omp_get_thread_num() == 0 && getenv("IN2_KV_HIER_QCMP")) {
        in2_kv_hier_set_query(q + (size_t) (n_tok - 1) * (size_t) qdim, qdim, HD, NH, vvis);
    }
    /* FP2(2) closes at the end of the q loop. It used to sit 45 lines lower, past the k/v borrows and six callocs,
     * so the "q" label measured a 0.40 ms projection plus ~2.1 ms of buffer churn per visit -- eight visits a token,
     * 17 ms of a 120 ms token wearing the wrong name. The borrow/calloc block now has its own bracket, [7]. */
    FP2(2); /* q */

    if (qsplit) {
        const double _qt2 = in2_wall_now();
        qs_prep += _qt1 - _qt0;
        qs_mm   += _qt2 - _qt1;
        if (++qs_cnt <= 3)
            fprintf(stderr, "QSPLIT avg/%d: prep=%.2f ms  wq+clip+tau=%.2f ms%c", qs_cnt,
                    qs_prep / qs_cnt * 1e3, qs_mm / qs_cnt * 1e3, 10);
    }
    FP2(7); /* k/v prep: six borrows + six callocs per visit, previously charged to q */
    /* 3. k and v with the dynamic short conv */
    /* Borrowed, not copied. in2_tensor_to_f32 returns memory the caller owns, so every one of these paid a full
     * matrix memcpy per full-layer visit (wk/wv are 9.4 MB each) and the copies were used once and freed. The
     * borrowed pointer is the dequant cache's own buffer - identical floats, no copy - and must NOT be freed, which is
     * why the free list at the end of this function no longer mentions them. */
    const unsigned short *Wk16 = (qkv_kernel || !w16on) ? NULL : in2_tensor_w16(ctx, &L->wk);
    const unsigned short *Wv16 = (qkv_kernel || !w16on) ? NULL : in2_tensor_w16(ctx, &L->wv);
    const float *Wk = (qkv_kernel || Wk16) ? NULL : in2_tensor_borrow(ctx, &L->wk);
    const float *Wv = (qkv_kernel || Wv16) ? NULL : in2_tensor_borrow(ctx, &L->wv);
    const float *kc = in2_tensor_borrow(ctx, &L->k_conv);
    const float *vc = in2_tensor_borrow(ctx, &L->v_conv);
    const float *kp = in2_tensor_borrow(ctx, &L->k_conv_proj);
    const float *vp = in2_tensor_borrow(ctx, &L->v_conv_proj);
    float *kraw = (float *)calloc((size_t)n_tok * kdim, sizeof(float));
    float *vraw = (float *)calloc((size_t)n_tok * kdim, sizeof(float));
    float *kt = (float *)calloc((size_t)n_tok * kdim, sizeof(float));
    float *vt = (float *)calloc((size_t)n_tok * kdim, sizeof(float));
    float *k = span_done ? span_k : (float *)calloc((size_t)n_tok * kdim, sizeof(float));
    float *v = span_done ? span_v : (float *)calloc((size_t)n_tok * kdim, sizeof(float));
    int rc = WUBU_INKLING2_OK;
    if (!span_done && ((!qkv_kernel && ((!Wk && !Wk16) || (!Wv && !Wv16))) || !kc || !vc || !kp || !vp || !kraw || !vraw || !kt || !vt || !k || !v)) rc = WUBU_INKLING2_ERR_IO;
    if (!span_done && rc == WUBU_INKLING2_OK) {
        for (int t = 0; t < n_tok; ++t) {
            if (fuse3) break;   /* done below with wq in one region */
            if (qkv_kernel) {   /* wk+wv one deferred submit (serial loop; bt ctx is not OMP-safe) */
                const int _dz = wubu_vk_bt_defer_begin();
                in2_matvec_nt(ctx, &L->wk, xk + (size_t)t * d, 1, d, kdim, kraw + (size_t)t * kdim);
                in2_matvec_nt(ctx, &L->wv, xv + (size_t)t * d, 1, d, kdim, vraw + (size_t)t * kdim);
                if (_dz) wubu_vk_bt_defer_collect();
            } else {
                if (Wk16) in2_matvec_w16(Wk16, xk + (size_t)t * d, d, kdim, kraw + (size_t)t * kdim);
                else      in2_matvec(Wk, xk + (size_t)t * d, d, kdim, kraw + (size_t)t * kdim);
                if (Wv16) in2_matvec_w16(Wv16, xv + (size_t)t * d, d, kdim, vraw + (size_t)t * kdim);
                else      in2_matvec(Wv, xv + (size_t)t * d, d, kdim, vraw + (size_t)t * kdim);
            }
        }
        if (fuse3) {
            int ok3 = in2_matvec_nt3(ctx, &L->wq, xq, qdim, q,
                                          &L->wk, xk, kdim, kraw,
                                          &L->wv, xv, kdim, vraw, d);
            if (!ok3) {   /* declined (non type-8 tensor, unmapped): redo all three the normal way */
                in2_matvec_nt(ctx, &L->wq, xq, 1, d, qdim, q);
                in2_matvec_nt(ctx, &L->wk, xk, 1, d, kdim, kraw);
                in2_matvec_nt(ctx, &L->wv, xv, 1, d, kdim, vraw);
            }
            in2_l2_clip(q, qcl, NH, HD, cfg->qk_clip);
            const float tau3 = 1.0f + cfg->log_scale_alpha *
                logf(fmaxf(((float)(POS(0)) + 1.0f) / (float)cfg->log_scale_floor, 1.0f));
            for (int i = 0; i < qdim; ++i) q[i] *= tau3;
            if (omp_get_thread_num() == 0 && getenv("IN2_KV_HIER_QCMP")) {
                in2_kv_hier_set_query(q, qdim, HD, NH, vvis);
            }
        }
        if (kv) {
            /* Prepend the three cached raw rows as if they were part of this batch, run the tested conv over
             * history+new, keep only the new outputs. Placed HERE, before the loop that builds k[]/v[] from kt/vt -
             * an earlier attempt inserted this after that loop, so the rows were built from an unfilled buffer and
             * the run quietly used zeros (22.0042 instead of 26.9567). */
            const int H3 = 3, rows = H3 + n_tok;
            float *hx = (float *)calloc((size_t)rows * (size_t)d, sizeof(float));
            float *hk = (float *)malloc((size_t)rows * (size_t)kdim * sizeof(float));
            float *hv = (float *)malloc((size_t)rows * (size_t)kdim * sizeof(float));
            float *okb = (float *)malloc((size_t)rows * (size_t)kdim * sizeof(float));
            float *ovb = (float *)malloc((size_t)rows * (size_t)kdim * sizeof(float));
            if (hx && hk && hv && okb && ovb) {
                const float *hkh = in2_kv_hist_k(kv, vvis, 3);
                const float *hvh = in2_kv_hist_v(kv, vvis, 3);
                if (hkh) memcpy(hk, hkh, (size_t)H3 * (size_t)kdim * sizeof(float));
                if (hvh) memcpy(hv, hvh, (size_t)H3 * (size_t)kdim * sizeof(float));
                memcpy(hk + (size_t)H3 * kdim, kraw, (size_t)n_tok * (size_t)kdim * sizeof(float));
                memcpy(hv + (size_t)H3 * kdim, vraw, (size_t)n_tok * (size_t)kdim * sizeof(float));
                memcpy(hx + (size_t)H3 * d, xk, (size_t)n_tok * (size_t)d * sizeof(float));
                in2_shortconv_dynamic(hk, rows, kdim, kc, kp, hx, d, NKV, 4, okb);
                memcpy(kt, okb + (size_t)H3 * kdim, (size_t)n_tok * (size_t)kdim * sizeof(float));
                memcpy(hx + (size_t)H3 * d, xv, (size_t)n_tok * (size_t)d * sizeof(float));
                in2_shortconv_dynamic(hv, rows, kdim, vc, vp, hx, d, NKV, 4, ovb);
                memcpy(vt, ovb + (size_t)H3 * kdim, (size_t)n_tok * (size_t)kdim * sizeof(float));
                for (int t = 0; t < n_tok; ++t)
                    in2_kv_store_raw(kv, vvis, kraw + (size_t)t * kdim, vraw + (size_t)t * kdim);
            } else rc = WUBU_INKLING2_ERR_IO;
            free(hx); free(hk); free(hv); free(okb); free(ovb);
        } else {
            in2_shortconv_dynamic(kraw, n_tok, kdim, kc, kp, xk, d, NKV, 4, kt);
        }
        if (il == 5 && getenv("IN2_DUMP_DYNCONV")) {
            FILE *df = fopen(getenv("IN2_DUMP_DYNCONV"), "wb");
            if (df) {
                fwrite(kraw, sizeof(float), (size_t)n_tok * kdim, df);   /* pre-conv k */
                fwrite(kt,   sizeof(float), (size_t)n_tok * kdim, df);   /* post-conv k */
                fwrite(kc,   sizeof(float), 4 * (size_t)kdim, df);       /* static filter */
                fwrite(xk,   sizeof(float), (size_t)n_tok * d, df);      /* dynamic input */
                fwrite(kp,   sizeof(float), 32 * (size_t)d, df);         /* the [2304,32] projection */
                fclose(df);
            }
        }
        if (!kv) in2_shortconv_dynamic(vraw, n_tok, kdim, vc, vp, xv, d, NKV, 4, vt);
        for (int t = 0; t < n_tok; ++t) {
            memcpy(k + (size_t)t * kdim, kt + (size_t)t * kdim, sizeof(float) * kdim);
            in2_l2_clip(k + (size_t)t * kdim, NULL, NKV, HD, 22.6274166f);
            memcpy(v + (size_t)t * kdim, vt + (size_t)t * kdim, sizeof(float) * kdim);
            { float *row = v + (size_t)t * kdim;
              if (!getenv("IN2_NO_GPU_NORM")) { if (!wubu_vk_rmsnorm(row, NULL, HD, eps, row, NKV)) in2_stinky_die("fullseq:kv_head_norms", il); }
              else for (int hh = 0; hh < NKV; ++hh) in2_rmsnorm_unweighted(row + hh * HD, HD, eps, row + hh * HD); }
            /* Stored here, before attention: the read path serves these same rows, and the earlier attempt wrote V
             * only at the end of the layer, so the same visit read calloc'd zeros. */
            if (kv) {
                float *ck = in2_kv_k(kv, vvis, POS(t));
                float *cv = in2_kv_v(kv, vvis, POS(t));
                in2_kv_store_post_k(kv, vvis, POS(t), k + (size_t)t * kdim);
                in2_kv_store_post_v(kv, vvis, POS(t), v + (size_t)t * kdim);
                /* raw rows are pushed by the conv branch above, once each */
            }
        }
    }

    if (il == 5 && getenv("IN2_DUMP_FULLKV")) {
        FILE *df = fopen(getenv("IN2_DUMP_FULLKV"), "wb");
        if (df) {
            fwrite(q, sizeof(float), (size_t)n_tok * qdim, df);
            fwrite(k, sizeof(float), (size_t)n_tok * kdim, df);
            fwrite(v, sizeof(float), (size_t)n_tok * kdim, df);
            fclose(df);
        }
    }

    FP2(3); /* kv+conv */
    /* 4. attention: causal, over every earlier key (no window), with the per-query relative bias and sink */
    const float *Wrel = in2_tensor_borrow(ctx, &L->wrel);
    float *rcl = in2_tensor_to_f32(ctx, &L->rel_clip, NULL);
    float *P = in2_tensor_to_f32(ctx, &L->rel_bias, NULL);
    const float *Wsk = in2_tensor_borrow(ctx, &L->sink);
    float *rs = (float *)calloc((size_t)NH * DREL, sizeof(float));
    float *bias = (float *)calloc((size_t)NH * EXT, sizeof(float));
    float *sink = (float *)calloc((size_t)n_tok * NH, sizeof(float));
    /* sized for the visible prefix, not the batch: with a cache n_key = pos0 + t + 1 */
    float *logit = (float *)malloc(sizeof(float) * ((size_t)_maxp + 1u));
    float *alpha = (float *)malloc(sizeof(float) * ((size_t)_maxp + 1u));
    float *attn_out = (float *)calloc((size_t)n_tok * qdim, sizeof(float));
    if (!(Wrel && rcl && P && Wsk && rs && bias && sink && logit && alpha && attn_out)) rc = WUBU_INKLING2_ERR_IO;
    /* GPU-or-die full attention: bias tables are externalized per token, then attn_win runs serially (lane mutex). */
    const int gpu_attn = !getenv("IN2_NO_GPU_ATTN");
    float *bias_all = NULL, *gpuKs = NULL, *gpuVs = NULL;
    if (gpu_attn && rc == WUBU_INKLING2_OK) {
        bias_all = (float *)malloc(sizeof(float) * (size_t) n_tok * NH * EXT);
        if (span_done && bias_all) { memcpy(bias_all, span_bias, sizeof(float) * (size_t) n_tok * NH * EXT); free(span_bias); span_bias = NULL; }
        gpuKs = (float *)malloc(sizeof(float) * 4096u * (size_t) kdim);
        gpuVs = (float *)malloc(sizeof(float) * 4096u * (size_t) kdim);
        if (!bias_all || !gpuKs || !gpuVs) in2_stinky_die("fullseq:attn_scratch", il);
    }

    if (rc == WUBU_INKLING2_OK && !(span_done && gpu_attn)) {   /* span seg1 already produced bias+sink; OMP recompute is pure waste */
        /* Tokens are independent: each writes attn_out[t*qdim] and sink[t*NH], both indexed by t. What was NOT
         * independent were four single-buffer scratches (rs, bias, logit, alpha) shared by every token, which is
         * why this loop was serial. They are per-thread now, so fork/join happens once per layer instead of once
         * per token. Arithmetic untouched - a surviving race changes the 12-token oracle IDS line immediately. */
        #pragma omp parallel
        {
            float *rs_t    = (float *) calloc((size_t) NH * DREL, sizeof(float));
            float *bias_t  = (float *) calloc((size_t) NH * EXT,  sizeof(float));
            /* nkey counts keys up to the largest absolute position in the batch, which is _maxp -- not
             * pos0 + n_tok. With contiguous positions the two are equal; with positions from different bases
             * (several sequences in one cache) pos0 + n_tok under-allocates and the very first attention loop
             * writes past the end (ASan: heap-buffer-overflow at fullseq.c:374, 24-byte region from :339). */
            const size_t npos = (size_t) _maxp + 1u;
            float *logit_t = (float *) malloc(sizeof(float) * (npos + 64));
            float *alpha_t = (float *) malloc(sizeof(float) * (npos + 64));
            int *jpos_t = (int *) malloc(sizeof(int) * (npos + 64));   /* logit index -> absolute position (V reads must use it); <0: parent slot */
            extern int in2_kv_hier_parents(int, const float **, const float **, const float **, const float **, int *, const unsigned char **, int *, int);
            /* G16 wired read (IN2_KV_HIER_WIRE): parent slots for this visit, if built */
            const float *hpK = NULL, *hpV = NULL, *hpCtr = NULL, *hpMass = NULL; const unsigned char *hpCold = NULL;
            int hpN = 0, hpCap = 0;
            static int hier_lse = -1;
            if (hier_lse < 0) hier_lse = getenv("IN2_KV_HIER_NO_LSE") ? 0 : 1;   /* default on (QCMP-measured) */
            /* Promotion policy v1 (measured cos by visit: v11 0.67 -> v47 0.99): wire only visits
             * at/above IN2_KV_HIER_WIRE_MINVISIT (default 0 = all); early visits read raw. */
            static int wire_minvisit = -1;
            if (wire_minvisit < 0) { const char *e = getenv("IN2_KV_HIER_WIRE_MINVISIT"); wire_minvisit = e ? atoi(e) : 0; }
            const int hp_on = getenv("IN2_KV_HIER_WIRE") && kv && vvis >= wire_minvisit &&
                in2_kv_hier_parents(vvis, &hpK, &hpV, &hpCtr, &hpMass, &hpN, &hpCold, &hpCap, kdim);
            if (rs_t && bias_t && logit_t && alpha_t && jpos_t) {
            #pragma omp for schedule(dynamic)
            for (int t = 0; t < n_tok; ++t) {
                /* IN2_FULL_KERNEL: the int8 kernel path the sliding layers already use, instead of the fp32 float path.
                 * Behind a flag because it changes top1 (149876 -> 220) when applied: the engine is inconsistent today -
                 * sliding int8, full fp32 - and which contract it keeps is a decision that needs a text-level A/B, not a
                 * one-token comparison. Default keeps the fp32 path so nothing silently changes. */
                if (!getenv("IN2_NO_FULL_KERNEL")) (++g_mv_full[2], in2_matvec_nt(ctx, &L->wrel, xq + (size_t)t * d, 1, d, NH * DREL, rs_t));
                else                        in2_matvec(Wrel, xq + (size_t)t * d, d, NH * DREL, rs_t);
                in2_l2_clip(rs_t, rcl, NH, DREL, cfg->rel_clip);
                /* the relative-bias_t query carries the same log-position tau as q (inkling2.cpp:357-358).
                 * No effect below the 8192 floor, which is why it survived every short-context check. */
                {
                    const float tau = 1.0f + cfg->log_scale_alpha *
                        logf(fmaxf(((float)(POS(t)) + 1.0f) / (float)cfg->log_scale_floor, 1.0f));
                    if (tau != 1.0f) for (int i = 0; i < NH * DREL; ++i) rs_t[i] *= tau;
                }
                in2_rel_bias_table(rs_t, P, NH, DREL, EXT, bias_t);
                if (t == n_tok - 1 && omp_get_thread_num() == 0 && getenv("IN2_KV_HIER_QCMP")) {
                    extern void in2_kv_hier_set_bias(const float *, int, int, int);
                    in2_kv_hier_set_bias(bias_t, NH, EXT, vvis);
                }
                if (!getenv("IN2_NO_FULL_KERNEL")) (++g_mv_full[3], in2_matvec_nt(ctx, &L->sink, xq + (size_t)t * d, 1, d, NH, sink + (size_t)t * NH));
                else                          in2_matvec(Wsk, xq + (size_t)t * d, d, NH, sink + (size_t)t * NH);
                if (gpu_attn) {
                    if (hp_on) in2_stinky_die("fullseq:attn_hier(parents have no GPU kernel)", il);
                    memcpy(bias_all + (size_t)t * NH * EXT, bias_t, sizeof(float) * (size_t) NH * EXT);
                    continue;   /* head loop skipped: serial attn_win below consumes bias_all */
                }
                for (int hh = 0; hh < NH; ++hh) {
                    const int kvh = hh / (NH / NKV);
                    int n_key = 0;
                    const int gp = POS(t);
                    /* the cache is a ring over the window, so keys older than it are no longer resident */
                    const int jstart = (g_kv_window > 0 && gp + 1 > g_kv_window) ? gp + 1 - g_kv_window : 0;
                    const int jlo = jstart > in2_stream_base() ? jstart : in2_stream_base();
                    for (int j = jlo; j <= gp; ++j) {      /* causal, global positions */
                        if (hp_on && j < hpCap && hpCold[j]) continue;   /* cold token: its parent slot covers it (below) */
                        const int dist = gp - j;
                        const float *kbp;
                        if (kv) { kbp = in2_kv_k_head(kv, vvis, j, kvh * HD, HD); if (!kbp) continue; }
                        else    { kbp = k + (size_t)(j - kv_pos0) * kdim + kvh * HD; }
                        double acc = 0.0;
                        for (int e = 0; e < HD; ++e) acc += (double)q[(size_t)t * qdim + hh * HD + e] * (double)kbp[e];
                        logit_t[n_key] = (float)acc * (1.0f / sqrtf((float)HD))
                                     + (dist < EXT ? bias_t[hh * EXT + dist] : 0.0f);
                        jpos_t[n_key] = j;
                        ++n_key;
                    }
                    if (hp_on) {   /* parent slots: logit at center-distance bias, V from slot rows */
                        for (int s2 = 0; s2 < hpN; ++s2) {
                            const float *kbp = hpK + (size_t) s2 * kdim + kvh * HD;
                            double acc = 0.0;
                            for (int e = 0; e < HD; ++e) acc += (double)q[(size_t)t * qdim + hh * HD + e] * (double)kbp[e];
                            int dist = gp - (int) (hpCtr[s2] + 0.5f);
                            if (dist < 0) dist = 0;
                            /* LSE-exact pooling (IN2_KV_HIER_LSE): a parent covering m tokens
                             * aggregates m logits; logsumexp over children ~= q.k_parent + log(mass).
                             * Without it parents are underweighted by their coverage factor. */
                            const float lse_term = (hier_lse && hpMass && hpMass[s2] > 1.0f) ? logf(hpMass[s2]) : 0.0f;
                            logit_t[n_key] = (float)acc * (1.0f / sqrtf((float)HD))
                                         + (dist < EXT ? bias_t[hh * EXT + dist] : 0.0f) + lse_term;
                            jpos_t[n_key] = -1 - s2;
                            ++n_key;
                        }
                    }
                    /* sink-aware softmax: the weights sum to less than 1 by the sink's share */
                    float mx = sink[(size_t)t * NH + hh];
                    for (int i = 0; i < n_key; ++i) if (logit_t[i] > mx) mx = logit_t[i];
                    double tot = exp((double)(sink[(size_t)t * NH + hh] - mx));
                    for (int i = 0; i < n_key; ++i) { alpha_t[i] = expf(logit_t[i] - mx); tot += alpha_t[i]; }
                    const float inv = (float)(1.0 / tot);
                    for (int i = 0; i < n_key; ++i) alpha_t[i] *= inv;
                    float *o = attn_out + (size_t)t * qdim + hh * HD;
                    for (int j = 0; j < n_key; ++j) {
                        const float *vbp;
                        if (jpos_t[j] < 0) vbp = hpV + (size_t) (-1 - jpos_t[j]) * kdim + kvh * HD;
                        else if (kv) { vbp = in2_kv_v_head(kv, vvis, jpos_t[j], kvh * HD, HD); if (!vbp) continue; }
                        else    { vbp = v + (size_t)(j - kv_pos0) * kdim + kvh * HD; }
                        for (int e = 0; e < HD; ++e) o[e] += alpha_t[j] * vbp[e];
                    }
                }
            }
            }
            free(rs_t); free(bias_t); free(logit_t); free(alpha_t); free(jpos_t);
        }
    }

    if (span_done && sink) { memcpy(sink, span_sink, sizeof(float) * (size_t) n_tok * NH); free(span_sink); span_sink = NULL; }
    if (gpu_attn && rc == WUBU_INKLING2_OK) {
        for (int t = 0; t < n_tok; ++t) {
            const int gp = POS(t);
            const int jstart = (g_kv_window > 0 && gp + 1 > g_kv_window) ? gp + 1 - g_kv_window : 0;
            const int jlo = jstart > in2_stream_base() ? jstart : in2_stream_base();
            const int nkey = gp - jlo + 1;
            if (nkey <= 0) continue;   /* attn_out pre-zeroed */
            const float *Kp = NULL, *Vp = NULL;
            if (kv) {
                int okrows = nkey <= 4096;
                for (int j = jlo; okrows && j <= gp; ++j) {
                    const float *kr = in2_kv_k(kv, vvis, j), *vr = in2_kv_v(kv, vvis, j);
                    if (!kr || !vr) { okrows = 0; break; }
                    memcpy(gpuKs + (size_t)(j - jlo) * (size_t) kdim, kr, sizeof(float) * (size_t) kdim);
                    memcpy(gpuVs + (size_t)(j - jlo) * (size_t) kdim, vr, sizeof(float) * (size_t) kdim);
                }
                if (okrows) { Kp = gpuKs; Vp = gpuVs; }
            } else {
                Kp = k + (size_t)(jlo - kv_pos0) * (size_t) kdim;
                Vp = v + (size_t)(jlo - kv_pos0) * (size_t) kdim;
            }
            if (Kp && wubu_vk_attn_win(q + (size_t)t * qdim, Kp, Vp, bias_all + (size_t)t * NH * EXT, sink + (size_t)t * NH, NH, HD, kdim, nkey, NH / NKV, gp, jlo, EXT, attn_out + (size_t)t * qdim)) continue;
            fprintf(stderr, "attn_win decline il=%d gp=%d nkey=%d kv_ok=%d -- raise IN2_KV_POS (lane key cap 4096)\n", il, gp, nkey, Kp != NULL);
            in2_stinky_die("fullseq:attn_win", il);
        }
    }
    FP2(4); /* attention */
    /* 5. gated output projection */
    /* Do NOT borrow these unless the float path is actually going to read them. Borrowing dequantises the whole
     * tensor to f32; with the kernel path taken that is ~56 MB per visit of pure waste, and it kept this phase at
     * ~1 G weights/s. This is the same rule q already follows a few lines above. */
    const int gk = !getenv("IN2_NO_FULL_KERNEL");
    const float *Wg = gk ? NULL : in2_tensor_borrow(ctx, &L->wgate);
    const float *Wo = gk ? NULL : in2_tensor_borrow(ctx, &L->wo);
    float *gate = (float *)calloc((size_t)n_tok * qdim, sizeof(float));
    float *ao = (float *)calloc(ND, sizeof(float));
    int seg2_done = 0;
    if (!getenv("IN2_NO_SEG2_CB") && gk && n_tok == 1 && !pos && il < 128)
        seg2_done = in2_seg2_span_run(ctx, m, cfg, il, xq, attn_out, ao);
    if (!seg2_done && (gk || (Wg && Wo)) && gate && ao && rc == WUBU_INKLING2_OK) {
        for (int t = 0; t < n_tok; ++t) {
            float *gt = gate + (size_t)t * qdim;
            if (gk)                       (++g_mv_full[4], in2_matvec_nt(ctx, &L->wgate, xq + (size_t)t * d, 1, d, qdim, gt));
            else                          in2_matvec(Wg, xq + (size_t)t * d, d, qdim, gt);
            for (int i = 0; i < qdim; ++i)
                gt[i] = attn_out[(size_t)t * qdim + i] * (1.0f / (1.0f + expf(-gt[i])));
            if (gk)                       (++g_mv_full[5], in2_matvec_nt(ctx, &L->wo, gt, 1, qdim, d, ao + (size_t)t * d));
            else                          in2_matvec(Wo, gt, qdim, d, ao + (size_t)t * d);
        }
    } else if (!seg2_done) rc = WUBU_INKLING2_ERR_IO;

    if (il == 5 && getenv("IN2_DUMP_FULLATTN")) {
        FILE *af = fopen(getenv("IN2_DUMP_FULLATTN"), "wb");
        if (af) {
            fwrite(attn_out, sizeof(float), (size_t)n_tok * qdim, af);   /* pre-gate attention out */
            fwrite(ao, sizeof(float), (size_t)n_tok * d, af);            /* post attn_output projection */
            fwrite(bias, sizeof(float), (size_t)NH * EXT, af);
            fwrite(sink, sizeof(float), (size_t)n_tok * NH, af);
            fclose(af);
        }
    }

    FP2(5); /* gate_after */
    /* 6. post-attn conv + the boundary rule */
    float *pc = in2_tensor_to_f32(ctx, &L->attn_post_conv, NULL);
    float *res = (float *)calloc(ND, sizeof(float));
    if (pc && res && rc == WUBU_INKLING2_OK) {
        in2_conv_stream_res(vvis, ao, n_tok, d, pc, 4, res);
        const int boundary = (cfg->attn_res_block > 0) && (il % cfg->attn_res_block == 0);
        if (!boundary) for (size_t i = 0; i < ND; ++i) res[i] = h[i] + res[i];
    } else rc = WUBU_INKLING2_ERR_IO;

    /* 7. mlp_input mix (+ mlp message gate), ffn norm, MoE, post-mlp conv, residual */
    float *fq = in2_tensor_to_f32(ctx, &L->ffn_res_q, NULL);
    float *mixed = (float *)calloc(ND, sizeof(float));
    float *fn = in2_tensor_to_f32(ctx, &L->ffn_norm, NULL);
    float *moein = (float *)calloc(ND, sizeof(float));
    float *moeout = (float *)calloc(ND, sizeof(float));
    if (fq && mixed && fn && moein && moeout && rc == WUBU_INKLING2_OK) {
        int fprep_done = 0;
        if (!getenv("IN2_NO_FPREP_CB") && n_tok == 1 && !pos && msgs && il < 128) {
            const float *dw3 = in2_tensor_borrow(ctx, &L->loop_down[3]);
            const float *fw3 = in2_tensor_borrow(ctx, &L->loop_forget[3]);
            const float *gw3 = in2_tensor_borrow(ctx, &L->loop_gain[3]);
            if (dw3 && fw3 && gw3)
                fprep_done = in2_fprep_span_run(ctx, m, cfg, il, n_blocks, blocks, res, fq, fn, dw3, fw3, gw3,
                                                msgs + (size_t) 3 * d, moein);
        } else if (!getenv("IN2_NO_FPREP_NM_CB") && n_tok == 1 && !pos && !msgs && il < 128) {
            fprep_done = in2_fprep_nm_run(ctx, m, cfg, il, n_blocks, blocks, res, fq, fn, moein);
        }
        for (int t = 0; !fprep_done && t < n_tok; ++t) {
            in2_mix(blocks, n_blocks, n_tok * d, t * d, res + (size_t)t * d, fq, 1, d, eps,
                    mixed + (size_t)t * d);
            if (msgs) {
                const float *dw = in2_tensor_borrow(ctx, &L->loop_down[3]);
                const float *fw = in2_tensor_borrow(ctx, &L->loop_forget[3]);
                const float *gw = in2_tensor_borrow(ctx, &L->loop_gain[3]);
                if (dw && fw && gw) {
                    float *gated = (float *)calloc((size_t)d, sizeof(float));
                    in2_message_gate(mixed + (size_t)t * d, msgs + ((size_t)t * 4 + 3) * d, dw, fw, gw,
                                     d, cfg->loop_gate_rank, eps, gated);
                    memcpy(mixed + (size_t)t * d, gated, sizeof(float) * d);
                    free(gated);
                }
                /* dw/fw/gw are borrowed from the dequant cache, not owned here */
            }
            in2_rmsnorm(mixed + (size_t)t * d, fn, d, eps, moein + (size_t)t * d);
        }
        rc = in2_moe(ctx, m, cfg, il, moein, n_tok, moeout);
    } else rc = WUBU_INKLING2_ERR_IO;

    float *pm = in2_tensor_to_f32(ctx, &L->ffn_post_conv, NULL);
    float *mo = (float *)calloc(ND, sizeof(float));
    if (pm && mo && rc == WUBU_INKLING2_OK) {
        const char *fl = getenv("IN2_DUMPX_LAYER");
        if (getenv("IN2_DUMPX") && n_tok == 1 && fl && atoi(fl) == il) {
            FILE *f1 = fopen("d_fres.bin","wb"); if (f1) { fwrite(res,sizeof(float),(size_t)ND,f1); fclose(f1); }
            FILE *f2 = fopen("d_fmoe.bin","wb"); if (f2) { fwrite(moeout,sizeof(float),(size_t)ND,f2); fclose(f2); }
        }
        in2_conv_stream_moe(vvis, moeout, n_tok, d, pm, 4, mo);
        for (size_t i = 0; i < ND; ++i) h[i] = res[i] + mo[i];
        /* IN2_DUMP_OUT=<dir>: this block's output, in the oracle's vocabulary (`blk.<V>.out`). Written here because
         * this line is where the layer's result becomes `h`; anything later is the next block's input, not this one's
         * output. Appended across calls, like the picks dump, so a 3-token prefill plus single-token steps lands as
         * one row per token. */
        if (getenv("IN2_DUMP_OUT")) {
            char po[512];
            snprintf(po, sizeof po, "%s/blk.%d.out.bin", getenv("IN2_DUMP_OUT"), il);
            FILE *of = fopen(po, "ab");
            if (of) { fwrite(h, sizeof(float), (size_t)n_tok * (size_t)d, of); fclose(of); }
        }
    } else rc = WUBU_INKLING2_ERR_IO;

    free(qn); free(kn); free(vn); free(state); free(xq); free(xk); free(xv);
    free(qcl); free(q);   /* Wk/Wv/kc/vc/kp/vp are borrowed from the dequant cache, not owned here */
    free(kraw); free(vraw); free(kt); free(vt); free(k); free(v);
    free(span_bias); free(span_sink); free(span_xq);
    free(rcl); free(P); free(rs); free(bias); free(sink);
    free(logit); free(alpha); free(attn_out); free(gate); free(ao); free(bias_all); free(gpuKs); free(gpuVs);
    free(pc); free(res); free(fq); free(mixed); free(fn); free(moein); free(moeout); free(pm); free(mo);
    if (kv) in2_kv_advance();
    FP2(6); /* mlp+moe+postconv */
    return rc;
}
