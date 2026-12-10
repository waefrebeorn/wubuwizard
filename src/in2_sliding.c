/* in2_sliding.c -- the sliding-attention layer body (one function, in2_layer_sliding).
 *
 * Split leaf 10 of wubu_inkling2_fwd.c, same method as leaves 1-9: body moved whole, same name.
 * Its callees stay where they were (matvec dispatch in in2_lane.c, KV in in2_state.c, MoE in
 * in2_moe.c, norms/mix/message_gate/region counters in the forward, de-staticed via the seam).
 */
#define _GNU_SOURCE 1
#include "in2_fwd_internal.h"
int wubu_vk_rmsnorm(const float *x, const float *w, int n, float eps, float *out, int rows);
int wubu_vk_l2clip(const float *x, const float *scale, int nh, int hd, float thr, int rows, float *out);
int wubu_vk_attn_win(const float *q, const float *K, const float *V, const float *bias, const float *sink, int nh, int hd, int kdim, int nkey, int kvh_stride, int gp, int jlo, int ext, float *out);
void in2_stinky_die(const char *site, int ty);
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include "wubu_wall.h"
#include "wubu_vk_lane.h"   /* wubu_vk_bt_defer_* (M2 recording span) */
#include "wubu_inkling2_kv_hier.h"


/* ---- IN2_LAYER_CB (slice 7g-d): per-(layer,visit) replayed CB for the attn segment.
 * One recorded CB per visit replays at any position: gp {pos,EXT} buffer rewritten per
 * token, mixh through set_io, bias/sink host tables rewritten per token (step4 stays
 * host-side: rs/sink are cheap matvecs on xn, and the lane body reads them from mapped
 * bib_/sib_ buffers). K/V + conv-ring snapshots filled once at record from the CPU
 * per-visit pools (post rows per slot occupant; raw ring needs only the last-3 tap rows,
 * older slots are overwritten by bt before ever being read). Pool refresh per token
 * (raw + post + g_kv2 conv hist) keeps the CPU pools exact for fallback/snap paths.
 * Passes 2-3 (msgs!=NULL) use the msg-gated body variant (7g-e): three message-gated
 * q/k/v inputs from the caller msgs buffer (rewritten per token), slot0 normed input
 * feeds wgate. Host seam remains at MoE (step 8+), unchanged. */
typedef struct { vk_graph_t *g; float *hb, *gpb, *bib, *sib, *ring, *pcb, *ao, *gat, *msgm; int visit, state, relb, sinkbt; vk_graph_t *post; float *post_mb; vk_graph_t *prelude; int prelude_ready, prelude_tried;
    int pend, p_slot, p_pos, p_visit, p_d, p_kdim; float *p_krm, *p_vrm, *p_kcm, *p_vcm; } in2_layer_cb_t; /* pend: deferred pool refresh (7j) */
static void in2_cb_refresh(in2_layer_cb_t *E) { /* pool refresh for a completed CB visit (7j overlap) */
    if (!E->pend) return;
    const int kdim = E->p_kdim;
    if (E->p_krm && E->p_vrm) in2_kv_store_raw(g_kv, E->p_visit, E->p_krm + (size_t) E->p_slot * kdim, E->p_vrm + (size_t) E->p_slot * kdim);
    if (E->p_kcm) in2_kv_store_post_k(g_kv, E->p_visit, E->p_pos, E->p_kcm + (size_t) E->p_slot * kdim);
    if (E->p_vcm) in2_kv_store_post_v(g_kv, E->p_visit, E->p_pos, E->p_vcm + (size_t) E->p_slot * kdim);
    if (E->ring) in2_kv_store_row_k(g_kv2, E->p_visit, E->ring + (size_t) (E->p_pos % 4) * E->p_d);
    E->pend = 0;
} /* post: moe_finish addvec graph (7g-h); post_mb = moeout-conv input map */ /* relb: bias/sink computed in-CB (2026-12-09) */
static in2_layer_cb_t g_layer_cb[128]; /* state: 0 empty, 1 ready, 2 declined */
long g_mv_esc[6]; /* discrete matvec escapes: 0 relb-span, 1 sink-span, 2 wq, 3 wk/wv, 4 wrel-disc, 5 sink-disc */
static int in2_cb_tid(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t *tid, const void **rows, int *ty)
{
    if (!t || !t->info) return 0;
    wubu_in2_tensor_t sh = *t;
    const unsigned char *mp = wubu_inkling2_map_ptr(ctx, &sh);
    if (!mp) return 0;
    *tid = (int64_t) t->file_offset; *rows = mp; *ty = (int) t->info->ggml_type;
    return 1;
}
static int in2_layer_cb_record(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                               int il, const float *an, int vvis, int pos, int has_msgs)
{
    const wubu_in2_layer_t *L = &m->layer[il];
    const int d = cfg->d_model, NH = cfg->n_head, NKV = cfg->n_kv_head, HD = cfg->head_dim;
    const int qdim = NH * HD, kdim = NKV * HD, EXT = cfg->swa_window;
    const float eps = cfg->rms_eps;
    const int boundary = cfg->attn_res_block > 0 && (il % cfg->attn_res_block) == 0;
    if (EXT <= 0 || !g_kv || !g_kv2 || !an) return 0;
    int64_t tid_q, tid_k, tid_v, tid_wg, tid_wo;
    const void *rq = NULL, *rk = NULL, *rvv = NULL, *rwg = NULL, *rwo = NULL;
    int ty_q = 0, ty_k = 0, ty_v = 0, ty_wg = 0, ty_wo = 0;
    if (!in2_cb_tid(ctx, &L->wq, &tid_q, &rq, &ty_q)) return 0;
    if (!in2_cb_tid(ctx, &L->wk, &tid_k, &rk, &ty_k)) return 0;
    if (!in2_cb_tid(ctx, &L->wv, &tid_v, &rvv, &ty_v)) return 0;
    if (!in2_cb_tid(ctx, &L->wgate, &tid_wg, &rwg, &ty_wg)) return 0;
    if (!in2_cb_tid(ctx, &L->wo, &tid_wo, &rwo, &ty_wo)) return 0;
    int64_t tid_wrel = 0, tid_sink = 0; const void *rwrel = NULL, *rsink2 = NULL; int ty_wrel = 0, ty_sink = 0;
    const int relb_ok = in2_cb_tid(ctx, &L->wrel, &tid_wrel, &rwrel, &ty_wrel) && /* sink stays host: BF16 ty30 has no bt packer (2026-12-09); bias chain only */
                        (ty_wrel == 8 || ty_wrel == 12 || ty_wrel == 13 || ty_wrel == 14 || ty_wrel == 23) &&
                        in2_tensor_borrow(ctx, &L->rel_bias) && in2_tensor_borrow(ctx, &L->rel_clip);
    const float *relP = relb_ok ? in2_tensor_borrow(ctx, &L->rel_bias) : NULL;
    const float *relscale = relb_ok ? in2_tensor_borrow(ctx, &L->rel_clip) : NULL;
    const int use_relb = relb_ok && EXT == 1024; /* body bib_ alloc is nh*1024 */
    if (!getenv("IN2_NO_CB_SINKBT") && !in2_cb_tid(ctx, &L->sink, &tid_sink, &rsink2, &ty_sink)) return 0; /* sinkbt default ON (skip_xn win); escape IN2_NO_CB_SINKBT */
    /* bt entry upload packs only Q8_0/K-quants/IQ3_S(23); IQ3_XXS(18) wq (il20-22)
     * uploads garbage -> NaN at replay. Decline CB for unsupported tys (7g-d). */
    { const int tys5[5] = { ty_q, ty_k, ty_v, ty_wg, ty_wo };
      for (int i5 = 0; i5 < 5; ++i5) { const int t5 = tys5[i5]; if (!(t5 == 8 || t5 == 12 || t5 == 13 || t5 == 14 || t5 == 18 || t5 == 23)) return 0; /* 18 IQ3_XXS: lane requantise branch (2026-12-09) */ } }
    if (has_msgs && cfg->loop_gate_rank <= 0) return 0; /* msg passes need loop_gate_rank for the in-CB wide msggate (2026-12-09) */
    const float *mdw[3] = {0}, *mfw[3] = {0}, *mgw[3] = {0};
    if (has_msgs) for (int s3 = 0; s3 < 3; ++s3) {
        mdw[s3] = in2_tensor_borrow(ctx, &L->loop_down[s3]);
        mfw[s3] = in2_tensor_borrow(ctx, &L->loop_forget[s3]);
        mgw[s3] = in2_tensor_borrow(ctx, &L->loop_gain[s3]);
        if (!mdw[s3] || !mfw[s3] || !mgw[s3]) return 0;
    }
    float *qcl = in2_tensor_to_f32(ctx, &L->q_clip, NULL);
    float *kc = in2_tensor_to_f32(ctx, &L->k_conv, NULL);
    float *vc = in2_tensor_to_f32(ctx, &L->v_conv, NULL);
    float *pcw = in2_tensor_to_f32(ctx, &L->attn_post_conv, NULL);
    float *Kh = (float *)calloc((size_t)EXT * kdim, sizeof(float));
    float *Vh = (float *)calloc((size_t)EXT * kdim, sizeof(float));
    float *kcs = (float *)calloc((size_t)EXT * kdim, sizeof(float));
    float *vcs = (float *)calloc((size_t)EXT * kdim, sizeof(float));
    float *ringh = (float *)calloc((size_t)4 * d, sizeof(float));
    float *zb = (float *)calloc((size_t)NH * 1024, sizeof(float));
    float *zs = (float *)calloc((size_t)NH, sizeof(float));
    if (!qcl || !kc || !vc || !pcw || !Kh || !Vh || !kcs || !vcs || !ringh || !zb || !zs) {
        free(qcl); free(kc); free(vc); free(pcw); free(Kh); free(Vh); free(kcs); free(vcs); free(ringh); free(zb); free(zs);
        return 0;
    }
    const float *hk = in2_kv_hist_k(g_kv, vvis, 3), *hv = in2_kv_hist_v(g_kv, vvis, 3);
    for (int j = 0; j < 3; ++j) {
        const int p = pos - 3 + j;
        if (p < 0) continue;
        if (hk) memcpy(Kh + (size_t)(p % EXT) * kdim, hk + (size_t)j * kdim, sizeof(float) * kdim);
        if (hv) memcpy(Vh + (size_t)(p % EXT) * kdim, hv + (size_t)j * kdim, sizeof(float) * kdim);
    }
    { const int r1 = ((pos - 1) % EXT + EXT) % EXT;
      for (int sl = 0; sl < EXT; ++sl) {
          const int p = pos - 1 - ((r1 - sl + EXT) % EXT);
          if (p < 0) continue;
          const float *kr = in2_kv_k(g_kv, vvis, p);
          if (kr) memcpy(kcs + (size_t)sl * kdim, kr, sizeof(float) * kdim);
          const float *vr = in2_kv_v(g_kv, vvis, p);
          if (vr) memcpy(vcs + (size_t)sl * kdim, vr, sizeof(float) * kdim);
      } }
    { const float *hc = in2_kv_hist_k(g_kv2, vvis, 3);
      for (int j = 0; j < 3; ++j) {
          const int p = pos - 3 + j;
          if (p >= 0 && hc) memcpy(ringh + (size_t)(p % 4) * d, hc + (size_t)j * d, sizeof(float) * d);
      } }
    vk_graph_t *g = wubu_vk_graph_new();
    if (!g) { free(qcl); free(kc); free(vc); free(pcw); free(Kh); free(Vh); free(kcs); free(vcs); free(ringh); free(zb); free(zs); return 0; }
    float *pxb = NULL, *phb = NULL, *pob = NULL, *pgpb = NULL, *pwn = NULL, *pring = NULL, *ppcw = NULL;
    uint64_t hxb = wubu_vk_graph_buf(g, sizeof(float) * d, 1, &pxb);
    uint64_t hhb = wubu_vk_graph_buf(g, sizeof(float) * d, 1, &phb);
    uint64_t hob = wubu_vk_graph_buf(g, sizeof(float) * d, 1, &pob);
    uint64_t hgpb = wubu_vk_graph_buf(g, 8, 1, &pgpb);
    uint64_t hwn = wubu_vk_graph_buf(g, sizeof(float) * d, 1, &pwn);
    uint64_t hring = wubu_vk_graph_buf(g, sizeof(float) * 4 * d, 1, &pring);
    uint64_t hpw = wubu_vk_graph_buf(g, sizeof(float) * 4 * d, 1, &ppcw);
    uint64_t hxn = wubu_vk_graph_buf(g, sizeof(float) * d, 0, NULL);
    uint64_t hsxn = wubu_vk_graph_buf(g, sizeof(float) * (d / 16), 0, NULL);
    uint64_t hgr = wubu_vk_graph_buf(g, sizeof(float) * qdim, 0, NULL);
    float *ppgat = NULL;
    uint64_t hgat = wubu_vk_graph_buf(g, sizeof(float) * qdim, 1, &ppgat);
    uint64_t hsg = wubu_vk_graph_buf(g, sizeof(float) * (qdim / 16), 0, NULL);
    float *ppao = NULL;
    uint64_t hao = wubu_vk_graph_buf(g, sizeof(float) * d, 1, &ppao);
    float *ppcb = NULL;
    uint64_t hpcb = wubu_vk_graph_buf(g, sizeof(float) * d, 1, &ppcb);
    float *pmsg = NULL;
    uint64_t hmsg = wubu_vk_graph_buf(g, sizeof(float) * 4 * (size_t) d, 1, &pmsg); /* per-token msgs rows (wide msggate, 2026-12-09) */
    int ok = hxb && hhb && hob && hgpb && hwn && hring && hpw && hxn && hsxn && hgr && hgat && hsg && hao && hpcb && hmsg;
    uint64_t ao = 0, xn0b = 0, xn1b = 0, xn2b = 0;
    float *bib = NULL, *sib = NULL;
    if (ok) {
        memcpy(pwn, an, sizeof(float) * d);
        memcpy(pring, ringh, sizeof(float) * 4 * d);
        memcpy(ppcw, pcw, sizeof(float) * 4 * d);
        ((uint32_t *) pgpb)[0] = (uint32_t) pos;
        ((uint32_t *) pgpb)[1] = (uint32_t) EXT;
        ok = wubu_vk_graph_begin(g) != 0;
    }
    wubu_vk_graph_ts_set_mode(g, has_msgs ? 1 : 0);
    if (ok) wubu_vk_graph_rec_ts_mid(g, 2); /* TS bracket: attn leg (IN2_TS) */
    if (ok && !has_msgs) { ok = wubu_vk_graph_rec_rmsnorm(g, hxb, 0, hwn, 0, hxn, 0, d, 1, eps, 1) != 0; wubu_vk_graph_rec_barrier(g); }
    if (ok && has_msgs) { ok = wubu_vk_graph_rec_attn2_prewo_dgp_snap_msg(g, tid_q, rq, ty_q, tid_k, rk, ty_k, tid_v, rvv, ty_v,
                       tid_wo, rwo, ty_wo, d, an, qcl, eps, d, NH, HD, NKV, pos, EXT, 4, kc, vc, Kh, Vh, zb, zs,
                       kcs, vcs, hxb, hgpb, hmsg, mdw, mfw, mgw, cfg->loop_gate_rank, &ao, &xn0b, &bib, &sib, 0, &xn1b, &xn2b, use_relb, tid_wrel, rwrel, ty_wrel, tid_sink, rsink2, ty_sink, relP, relscale, (3 * HD) / NH, EXT, !getenv("IN2_NO_CB_SINKBT") ? 1 : 0) != 0; /* wide msggate in-CB; sinkbt default ON 2026-12-09 */ wubu_vk_graph_rec_barrier(g); }
    if (ok && !has_msgs) { ok = wubu_vk_graph_rec_attn2_prewo_dgp_snap_relb(g, tid_q, rq, ty_q, tid_k, rk, ty_k, tid_v, rvv, ty_v,
                       tid_wo, rwo, ty_wo, d, an, qcl, eps, d, NH, HD, NKV, pos, EXT, 4, kc, vc, Kh, Vh, zb, zs,
                       kcs, vcs, hxb, hgpb, &ao, &bib, &sib, use_relb, tid_wrel, rwrel, ty_wrel, tid_sink, rsink2, ty_sink, relP, relscale, (3 * HD) / NH, EXT, !getenv("IN2_NO_CB_SINKBT") ? 1 : 0) != 0; wubu_vk_graph_rec_barrier(g); } /* pass-1 relbias in-CB (7i) */
    if (ok) wubu_vk_graph_rec_ts_mid(g, 3);
    { const uint64_t hxw = has_msgs ? xn0b : hxn; /* wgate source: slot0 normed input */
      if (ok) { ok = wubu_vk_graph_rec_sumx(g, hxw, 0, hsxn, 0, 1, d) != 0; wubu_vk_graph_rec_barrier(g); }
      if (ok) { ok = wubu_vk_graph_rec_bt(g, tid_wg, rwg, ty_wg, qdim, d, hxw, hsxn, hgr) != 0; wubu_vk_graph_rec_barrier(g); } }
    if (ok) { ok = wubu_vk_graph_rec_gatemul(g, ao, hgr, hgat, qdim) != 0; wubu_vk_graph_rec_barrier(g); }
    if (ok) wubu_vk_graph_rec_ts_mid(g, 8); /* TS: post Wg+gatemul */
    if (ok) { ok = wubu_vk_graph_rec_sumx(g, hgat, 0, hsg, 0, 1, qdim) != 0; wubu_vk_graph_rec_barrier(g); }
    if (ok) { ok = wubu_vk_graph_rec_bt(g, tid_wo, rwo, ty_wo, d, qdim, hgat, hsg, hao) != 0; wubu_vk_graph_rec_barrier(g); }
    if (ok) wubu_vk_graph_rec_ts_mid(g, 9); /* TS: post Wo */
    if (ok) { ok = wubu_vk_graph_rec_conv_stream_dgp(g, hao, hring, hpw, hpcb, hgpb, 4, d, 4) != 0; wubu_vk_graph_rec_barrier(g); }
    if (ok && !boundary) ok = wubu_vk_graph_rec_addvec(g, hhb, hpcb, hob, d) != 0;
    if (ok) ok = wubu_vk_graph_end(g) != 0;
    free(qcl); free(kc); free(vc); free(pcw); free(Kh); free(Vh); free(kcs); free(vcs); free(ringh); free(zb); free(zs);
    if (!ok) { wubu_vk_graph_free(g); return 0; }
    float *out_map = boundary ? wubu_vk_graph_buf_map(g, hpcb) : pob;
    if (!pxb || !out_map || !bib || !sib) { wubu_vk_graph_free(g); return 0; }
    wubu_vk_graph_set_io(g, pxb, sizeof(float) * d, out_map, sizeof(float) * d);
    in2_layer_cb_t *E = &g_layer_cb[vvis];
    E->g = g; E->hb = phb; E->gpb = pgpb; E->bib = bib; E->sib = sib; E->ring = pring; E->pcb = ppcb; E->ao = ppao; E->gat = ppgat; E->visit = vvis; E->relb = use_relb; E->sinkbt = !getenv("IN2_NO_CB_SINKBT"); /* pass-1 + msg passes both in-CB now (7i) */
    E->msgm = has_msgs ? pmsg : NULL;
    if (has_msgs && !E->msgm) { wubu_vk_graph_free(g); return 0; }
    /* post[l] graph (7g-h): residual finish h = res + mo, launched after the host pool (mo moeout-conv).
     * in=res(io) via set_io, mb=mapped mo input, out=h_new. Second graph per visit, Strata shape. */
    { vk_graph_t *pg = wubu_vk_graph_new();
      float *pmb = NULL, *pob2 = NULL, *phb2 = NULL;
      uint64_t hmb2 = 0, hob2 = 0, hhb2 = 0;
      int pok = pg && wubu_vk_graph_begin(pg);
      if (pok) { hhb2 = wubu_vk_graph_buf(pg, sizeof(float) * d, 1, &phb2); hmb2 = wubu_vk_graph_buf(pg, sizeof(float) * d, 1, &pmb); hob2 = wubu_vk_graph_buf(pg, sizeof(float) * d, 1, &pob2); pok = hhb2 && hmb2 && hob2; }
      if (pok) pok = wubu_vk_graph_rec_addvec(pg, hhb2, hmb2, hob2, d) != 0;
      if (pok) pok = wubu_vk_graph_end(pg) != 0;
      if (pok) { wubu_vk_graph_set_io(pg, phb2, sizeof(float) * d, pob2, sizeof(float) * d); E->post = pg; E->post_mb = pmb; }
      else if (pg) wubu_vk_graph_free(pg); /* post is an optimization seam: pre alone still correct with host add */ }
    return 1;
}

/* ---- T2 whole-token MoE segment (2026-12-09): step8-prep graph + router seam + MoE segment graph.
 * Gate test: tools/test_vk_graph_moeseg.c (bit-exact vs immediates at engine dims).
 * Decode-only (n_tok==1), decline-safe: gate_up must be IQ1_S (19, the guact kernel's layout),
 * down must be Q2_0 (42), msgs and ffn_res_q must exist. Env IN2_CB_MOE. Any replay failure
 * returns 0 and the caller runs the existing CPU/immediate step8 block untouched. */
typedef struct {
    vk_graph_t *prep, *seg;
    int ready, tried;
    float *streams_host;   /* assembled [blocks..., res] rows, prep set_io in */
    float *moein;          /* prep set_io out / segment set_io in */
    float *msgmap;         /* prep slot-3 msg row (mapped fill per replay) */
    uint64_t hmoein;       /* prep moein buffer handle (cross-graph: seg2 router reads it) */
    vk_graph_t *rgraph;    /* router-only graph (prep->router device chain) */
    float *ridx_map, *rwt_map;
    int rgraph_tried, rgraph_ready;
    vk_graph_t *seg2;      /* device-router segment (IN2_CB_CHAIN) */
    vk_graph_t *prep3, *seg3; /* chained-over-CB variants (lead copy leg; router reads prep3 moein) */
    vk_graph_t *seg3a; uint32_t *idx3map, *slots3map; int dn_arena3; int64_t down_off3; size_t dn_slab3; const unsigned char *vbase3; /* arena dn leg (Strata segment) */
    int ready3, tried3;
    uint64_t hmoein3;
    int gu_ty;               /* gate_up ggml type baked at build1 (19 IQ1_S / 16 IQ2_XXS) */
    int dn_ty;               /* T6: down ggml type baked at build1 (42 Q2_0 / 40 NVFP4) */
    float *msgmap3;
    uint32_t *gpb9map;      /* seg3 step9 dgp gp buffer {pos,cap=4} (mapped, filled per run) */
    uint32_t s9pos;         /* step9 ring append counter (device ring mirrors host g_kv2 v-ring) */
    int s9dead;             /* run3 failure: device step9 ring desynced from host -- never chain again */
    int n_blocks;          /* baked at prep1 record; prep3 streams must match */
    int ready2, tried2;
    float *escb, *wtsb;    /* segment mapped fills */
    uint32_t *expb, *ednb; /* segment expo mapped fills */
    const float *Wr, *cbias, *gs, *ds; /* router/scale tensors (borrowed, ctx-owned) */
    int topk;
} in2_moe_cb_t;
static uint64_t g_hdev;
static long g_hdev_seq, g_seq;
static in2_moe_cb_t g_moe_cb[128];

static int in2_moe_cb_build(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                            int il, int vvis, int n_blocks)
{
    in2_moe_cb_t *E = &g_moe_cb[vvis];
    if (E->tried) return E->ready;
    E->tried = 1;
    const wubu_in2_layer_t *L = &m->layer[il];
    const int d = cfg->d_model, DFF = cfg->d_ff_expert, TOPK = cfg->n_expert_used;
    const float eps = cfg->rms_eps;
    const int rank = cfg->loop_gate_rank;
    if (!L->gate_up.info || !L->down.info || rank <= 0 || TOPK < 1 || TOPK > 8 || n_blocks < 1 || n_blocks > 8) return 0;
    if (L->gate_up.info->ggml_type != 19 && L->gate_up.info->ggml_type != 16 && L->gate_up.info->ggml_type != 17) return 0; /* fused guact types (T4/T6) */
    if (L->down.info->ggml_type != 42 && L->down.info->ggml_type != 40) return 0; /* dn types: Q2_0 + NVFP4 (T6) */
    const unsigned char *gbase = wubu_inkling2_map_ptr(ctx, &L->gate_up);
    const int64_t grows = (L->gate_up.info->n_dims >= 3) ? (L->gate_up.info->dims[1] * L->gate_up.info->dims[2])
                                                         : L->gate_up.info->dims[1];
    const int dn_rows = (L->down.info->n_dims >= 3) ? (int)(L->down.info->dims[1] * L->down.info->dims[2])
                     : ((L->down.info->n_dims >= 2) ? (int)L->down.info->dims[1] : 0);
    const int rb_dn = (int) gguf_raw_size(42, DFF);
    const unsigned char *dbase = (rb_dn > 0 && dn_rows > 0)
        ? wubu_inkling2_map_ptr_n(ctx, &L->down, (size_t)dn_rows * (size_t)rb_dn) : NULL;
    const int64_t gid = (int64_t)0x9A0000000000LL | (int64_t)(L->gate_up.info->data_offset >> 6);
    if (!gbase || !dbase || grows <= 0 || dn_rows <= 0) return 0;
    float *frq = in2_tensor_to_f32(ctx, &L->ffn_res_q, NULL);
    float *fnw = in2_tensor_to_f32(ctx, &L->ffn_norm, NULL);
    const float *dw = in2_tensor_borrow(ctx, &L->loop_down[3]);
    const float *fw = in2_tensor_borrow(ctx, &L->loop_forget[3]);
    const float *gw = in2_tensor_borrow(ctx, &L->loop_gain[3]);
    const float *Wr = in2_tensor_borrow(ctx, &L->router);
    float *cbias = in2_tensor_to_f32(ctx, &L->exp_bias, NULL);
    float *gs = in2_tensor_to_f32(ctx, &L->gate_up_scale, NULL);
    float *ds = in2_tensor_to_f32(ctx, &L->down_scale, NULL);
    if (!frq || !fnw || !dw || !fw || !gw || !Wr) { free(frq); free(fnw); return 0; }
    const int nstr = n_blocks + 1;
    vk_graph_t *gp = wubu_vk_graph_new();
    vk_graph_t *gsg = wubu_vk_graph_new();
    float *pstreams = NULL, *pnr = NULL, *pfrq = NULL, *pmix = NULL, *pmsg = NULL, *pmm = NULL;
    float *pdw = NULL, *pfw = NULL, *pgw = NULL, *pfn = NULL;
    uint64_t hstreams = 0, hnr = 0, hfrq = 0, hmix = 0, hmsg = 0, hmm = 0, hdw = 0, hfw = 0, hgw = 0, hfn = 0, hmoein = 0;
    int ok = gp && gsg;
    if (ok) {
        hstreams = wubu_vk_graph_buf(gp, sizeof(float) * (size_t)nstr * d, 1, &pstreams);
        hnr = wubu_vk_graph_buf(gp, sizeof(float) * (size_t)nstr * d, 0, NULL);
        hfrq = wubu_vk_graph_buf(gp, sizeof(float) * d, 1, &pfrq);
        hmix = wubu_vk_graph_buf(gp, sizeof(float) * d, 0, NULL);
        hmsg = wubu_vk_graph_buf(gp, sizeof(float) * d, 1, &pmsg);
        hmm = wubu_vk_graph_buf(gp, sizeof(float) * d, 0, NULL);
        hdw = wubu_vk_graph_buf(gp, sizeof(float) * (size_t)d * rank * 2, 1, &pdw);
        hfw = wubu_vk_graph_buf(gp, sizeof(float) * (size_t)d * rank, 1, &pfw);
        hgw = wubu_vk_graph_buf(gp, sizeof(float) * (size_t)d * rank, 1, &pgw);
        hfn = wubu_vk_graph_buf(gp, sizeof(float) * d, 1, &pfn);
        hmoein = wubu_vk_graph_buf(gp, sizeof(float) * d, 1, &E->moein);
        ok = hstreams && hnr && hfrq && hmix && hmsg && hmm && hdw && hfw && hgw && hfn && hmoein;
    }
    if (ok) {
        E->msgmap = pmsg;
        memcpy(pfrq, frq, sizeof(float) * d);
        memcpy(pdw, dw, sizeof(float) * (size_t)d * rank * 2);
        memcpy(pfw, fw, sizeof(float) * (size_t)d * rank);
        memcpy(pgw, gw, sizeof(float) * (size_t)d * rank);
        memcpy(pfn, fnw, sizeof(float) * d);
        ok = wubu_vk_graph_begin(gp) != 0
          && wubu_vk_graph_rec_rmsnorm(gp, hstreams, 0, 0, 0, hnr, 0, d, nstr, eps, 0) != 0
          && (wubu_vk_graph_rec_barrier(gp), 1)
          && wubu_vk_graph_rec_mixattn(gp, hnr, 0, hfrq, 0, hmix, 0, nstr, 1, d) != 0
          && (wubu_vk_graph_rec_barrier(gp), 1)
          && wubu_vk_graph_rec_msggate_wide(gp, hmix, 0, hmsg, 0, hdw, 0, hfw, 0, hgw, 0, hmm, 0, d, rank, eps) != 0
          && (wubu_vk_graph_rec_barrier(gp), 1)
          && wubu_vk_graph_rec_rmsnorm(gp, hmm, 0, hfn, 0, hmoein, 0, d, 1, eps, 1) != 0
          && wubu_vk_graph_end(gp) != 0;
        if (ok) wubu_vk_graph_set_io(gp, pstreams, sizeof(float) * (size_t)nstr * d, E->moein, sizeof(float) * d);
    }
    float *phin = NULL, *pdx = NULL, *pdnout = NULL, *phout = NULL;
    uint64_t hhin = 0, hes = 0, hdx = 0, hexp = 0, hdnout = 0, hednexp = 0, hwts = 0, hhout = 0;
    if (ok) {
        E->streams_host = (float *)malloc(sizeof(float) * (size_t)nstr * d);
        hhin = wubu_vk_graph_buf(gsg, sizeof(float) * d, 1, &phin);
        hes = wubu_vk_graph_buf(gsg, sizeof(float) * TOPK, 1, &E->escb);
        hdx = wubu_vk_graph_buf(gsg, sizeof(float) * (size_t)TOPK * DFF, 0, NULL);
        hexp = wubu_vk_graph_buf(gsg, sizeof(float) * TOPK, 1, (float **)&E->expb);
        hdnout = wubu_vk_graph_buf(gsg, sizeof(float) * (size_t)TOPK * d, 0, NULL);
        hednexp = wubu_vk_graph_buf(gsg, sizeof(float) * TOPK, 1, (float **)&E->ednb);
        hwts = wubu_vk_graph_buf(gsg, sizeof(float) * TOPK, 1, &E->wtsb);
        hhout = wubu_vk_graph_buf(gsg, sizeof(float) * d, 1, &phout);
        ok = E->streams_host && hhin && hes && hdx && hexp && hdnout && hednexp && hwts && hhout
          && wubu_vk_graph_begin(gsg) != 0
          && wubu_vk_graph_rec_guact_t(gsg, gid, gbase, L->gate_up.info->ggml_type, (int)grows, d, TOPK, DFF, hhin, hes, hdx, hexp) != 0
          && (wubu_vk_graph_rec_barrier(gsg), 1)
          && wubu_vk_graph_rec_dn(gsg, (int64_t)L->down.file_offset, dbase, L->down.info->ggml_type, dn_rows, DFF, d, TOPK, hdx, hdx, hdnout, hednexp) != 0
          && (wubu_vk_graph_rec_barrier(gsg), 1)
          && wubu_vk_graph_rec_escadd(gsg, hdnout, hwts, hhout, TOPK, d, 1.0f) != 0
          && wubu_vk_graph_end(gsg) != 0;
        if (ok) wubu_vk_graph_set_io(gsg, phin, sizeof(float) * d, phout, sizeof(float) * d);
    }
    free(frq); free(fnw);
    if (ok) {
        E->prep = gp; E->seg = gsg; E->Wr = Wr; E->cbias = cbias; E->gs = gs; E->ds = ds; E->topk = TOPK;
        E->hmoein = hmoein; E->n_blocks = n_blocks; E->gu_ty = L->gate_up.info->ggml_type; E->dn_ty = L->down.info->ggml_type;
        E->ready = 1;
        if (getenv("IN2_CB_MOE_DBG")) fprintf(stderr, "[CB_MOE] built il=%d vvis=%d gu_ty=%d dn_ty=%d\n", il, vvis, L->gate_up.info->ggml_type, L->down.info->ggml_type);
        return 1;
    }
    if (getenv("IN2_CB_MOE_DBG")) fprintf(stderr, "[CB_MOE] decline il=%d vvis=%d gu_ty=%d dn_ty=%d\n", il, vvis, L->gate_up.info ? L->gate_up.info->ggml_type : -1, L->down.info ? L->down.info->ggml_type : -1);
    if (gp) wubu_vk_graph_free(gp);
    if (gsg) wubu_vk_graph_free(gsg);
    free(E->streams_host); E->streams_host = NULL;
    return 0;
}

static int in2_rgraph_build(in2_moe_cb_t *E, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg, int il)
{
    (void)m;
    if (E->rgraph_tried) return E->rgraph_ready;
    E->rgraph_tried = 1;
    if (!E->ready || !E->Wr || !E->hmoein) return 0;
    const int d = cfg->d_model, TOPK = E->topk, NE = cfg->n_expert;
    vk_graph_t *g = wubu_vk_graph_new();
    if (!g) return 0;
    float *pW = NULL, *pb = NULL, *pidx = NULL, *pwt = NULL, *pdum = NULL;
    uint64_t hW = wubu_vk_graph_buf(g, sizeof(float) * (size_t)NE * d, 1, &pW);
    uint64_t hb = wubu_vk_graph_buf(g, sizeof(float) * NE, 1, &pb);
    uint64_t hidx = wubu_vk_graph_buf(g, sizeof(float) * TOPK, 1, &pidx);
    uint64_t hwt = wubu_vk_graph_buf(g, sizeof(float) * TOPK, 1, &pwt);
    uint64_t hdum = wubu_vk_graph_buf(g, sizeof(float) * d, 1, &pdum);
    int ok = hW && hb && hidx && hwt && hdum && pW && pidx && pwt;
    if (ok) {
        memcpy(pW, E->Wr, sizeof(float) * (size_t)NE * d);
        if (E->cbias) memcpy(pb, E->cbias, sizeof(float) * NE);
        ok = wubu_vk_graph_begin(g) != 0
          && wubu_vk_graph_rec_router(g, E->hmoein, 0, hW, 0, hb, 0, hidx, 0, hwt, 0, NE, d, TOPK,
                                      cfg->expert_weights_scale, E->cbias ? 1 : 0) != 0
          && wubu_vk_graph_end(g) != 0;
        if (ok) wubu_vk_graph_set_io(g, pdum, sizeof(float) * d, pidx, sizeof(float) * TOPK);
    }
    if (ok) { E->rgraph = g; E->ridx_map = pidx; E->rwt_map = pwt; E->rgraph_ready = 1; return 1; }
    wubu_vk_graph_free(g);
    (void)il;
    return 0;
}

static int in2_moe_cb_run(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                          int il, int vvis, const float *res, const float *blocks, int n_blocks,
                          const float *msgs, float *moeout)
{
    in2_moe_cb_t *E = &g_moe_cb[vvis];
    if (!in2_moe_cb_build(ctx, m, cfg, il, vvis, n_blocks)) return 0;
    const int d = cfg->d_model, DFF = cfg->d_ff_expert, TOPK = E->topk;
    for (int i = 0; i < n_blocks; ++i)
        memcpy(E->streams_host + (size_t)i * d, blocks + (size_t)i * d, sizeof(float) * d);
    memcpy(E->streams_host + (size_t)n_blocks * d, res, sizeof(float) * d);
    memcpy(E->msgmap, msgs + (size_t)3 * d, sizeof(float) * d);
    int idx[8]; float wp[8];
    const int use_rdev = getenv("IN2_ROUTERDEV") != NULL && in2_rgraph_build(E, m, cfg, il); /* opt-in: rec_router kernel slower than split-K discrete (wall 12.00 vs 10.76 @64) */
    if (use_rdev) {
        /* prep -> router device chain: router runs behind prep on-GPU; host polls prep (moein for mc) then router idx */
        if (!wubu_vk_graph_submit_io(E->prep, E->streams_host)) return 0;
        if (!wubu_vk_graph_submit_noin(E->rgraph)) { if (wubu_vk_graph_poll_io(E->prep, E->moein) != 1) return 0; return 0; }
        if (wubu_vk_graph_poll_io(E->prep, E->moein) != 1) return 0;
        float idxf[8];
        if (wubu_vk_graph_poll_io(E->rgraph, idxf) != 1) return 0;
        for (int k = 0; k < TOPK; ++k) { idx[k] = (int)(idxf[k] + 0.5f); wp[k] = E->rwt_map[k]; }
    } else if (getenv("IN2_ROUTER_CHAIN")) {
        /* prep -> router chain: split-K router CB (copy-in from prep out buffer) submits
         * BEHIND prep on the same queue; host polls prep (moein for mc) then collects idx. */
        if (!wubu_vk_graph_submit_io(E->prep, E->streams_host)) return 0;
        const uint64_t po = wubu_vk_graph_io_out_handle(E->prep);
        if (!po || !wubu_vk_router_dev_submit(po, E->Wr, E->cbias, cfg->n_expert, d, TOPK, cfg->expert_weights_scale)) {
            if (po) (void) wubu_vk_router_dev_collect(NULL, NULL, TOPK); /* drain A.fence if submitted */
            if (wubu_vk_graph_poll_io(E->prep, E->moein) != 1) return 0;
            return 0;
        }
        if (wubu_vk_graph_poll_io(E->prep, E->moein) != 1) { (void) wubu_vk_router_dev_collect(NULL, NULL, TOPK); return 0; }
        if (!wubu_vk_router_dev_collect(idx, wp, TOPK)) return 0;
    } else {
        if (wubu_vk_graph_replay_io(E->prep, E->streams_host, E->moein) != 1) return 0;
        const int got = in2_router(E->moein, E->Wr, E->cbias, cfg->n_expert, d, TOPK,
                                   cfg->expert_weights_scale, idx, wp);
        if (got < TOPK) return 0;
    }
    for (int k = 0; k < TOPK; ++k) {
        E->expb[k] = (uint32_t)((size_t)idx[k] * (size_t)(2 * DFF));
        E->ednb[k] = (uint32_t)((size_t)idx[k] * (size_t)d);
        E->escb[k] = E->gs ? E->gs[idx[k]] : 1.0f;
        E->wtsb[k] = wp[k] * (E->ds ? E->ds[idx[k]] : 1.0f); /* ds[e] folded from escadd's scalar dsc */
    }
    { static unsigned long long dbg_calls; const int dbg = getenv("IN2_CB_MOE_DBG") != NULL;
      const double _d0 = in2_now();
      const int _rc = wubu_vk_graph_replay_io(E->seg, E->moein, moeout) == 1;
      if (dbg && (dbg_calls++ % 200) == 0) fprintf(stderr, "[CB_MOE] seg replay il=%d %s %.1f us\n", il, _rc ? "ok" : "FAIL", (in2_now() - _d0) * 1e6);
      return _rc; }
}

/* Chain segment (T3 Phase 1): router + derive + guact + dn + escadd in one graph,
 * router reading prep's moein buffer directly (cross-graph handle). Run: submit prep,
 * submit seg2, poll seg2 once -- queue order serializes the chain, one fence wait. */
static int in2_moe_cb_build2(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                             int il, int vvis)
{
    in2_moe_cb_t *E = &g_moe_cb[vvis];
    if (E->tried2) return E->ready2;
    E->tried2 = 1;
    if (!E->ready) return 0;
    const wubu_in2_layer_t *L = &m->layer[il];
    const int d = cfg->d_model, DFF = cfg->d_ff_expert, TOPK = E->topk, NE = cfg->n_expert;
    const unsigned char *gbase = wubu_inkling2_map_ptr(ctx, &L->gate_up);
    const int64_t grows = (L->gate_up.info->n_dims >= 3) ? (L->gate_up.info->dims[1] * L->gate_up.info->dims[2])
                                                         : L->gate_up.info->dims[1];
    const int dn_rows = (L->down.info->n_dims >= 3) ? (int)(L->down.info->dims[1] * L->down.info->dims[2])
                     : ((L->down.info->n_dims >= 2) ? (int)L->down.info->dims[1] : 0);
    const int rb_dn = (int) gguf_raw_size(42, DFF);
    const unsigned char *dbase = (rb_dn > 0 && dn_rows > 0)
        ? wubu_inkling2_map_ptr_n(ctx, &L->down, (size_t)dn_rows * (size_t)rb_dn) : NULL;
    const int64_t gid = (int64_t)0x9A0000000000LL | (int64_t)(L->gate_up.info->data_offset >> 6);
    if (!gbase || !dbase || grows <= 0 || dn_rows <= 0 || !E->Wr) return 0;
    vk_graph_t *g2 = wubu_vk_graph_new();
    float *pW = NULL, *pb = NULL, *pgs = NULL, *pds = NULL, *phin = NULL, *phout = NULL;
    uint64_t hW = 0, hb = 0, hgs = 0, hds = 0, hidx = 0, hwt = 0, hgue = 0, hdne = 0, hesc = 0, hwts = 0, hdx = 0, hdnout = 0, hhin = 0, hhout = 0;
    int ok = g2 != NULL;
    if (ok) {
        hW = wubu_vk_graph_buf(g2, sizeof(float) * (size_t)NE * d, 1, &pW);
        hb = wubu_vk_graph_buf(g2, sizeof(float) * NE, 1, &pb);
        hgs = wubu_vk_graph_buf(g2, sizeof(float) * NE, 1, &pgs);
        hds = wubu_vk_graph_buf(g2, sizeof(float) * NE, 1, &pds);
        hidx = wubu_vk_graph_buf(g2, sizeof(float) * TOPK, 0, NULL);
        hwt = wubu_vk_graph_buf(g2, sizeof(float) * TOPK, 0, NULL);
        hgue = wubu_vk_graph_buf(g2, sizeof(float) * TOPK, 0, NULL);
        hdne = wubu_vk_graph_buf(g2, sizeof(float) * TOPK, 0, NULL);
        hesc = wubu_vk_graph_buf(g2, sizeof(float) * TOPK, 0, NULL);
        hwts = wubu_vk_graph_buf(g2, sizeof(float) * TOPK, 0, NULL);
        hdx = wubu_vk_graph_buf(g2, sizeof(float) * (size_t)TOPK * DFF, 0, NULL);
        hdnout = wubu_vk_graph_buf(g2, sizeof(float) * (size_t)TOPK * d, 0, NULL);
        hhin = wubu_vk_graph_buf(g2, sizeof(float) * d, 1, &phin);
        hhout = wubu_vk_graph_buf(g2, sizeof(float) * d, 1, &phout);
        ok = hW && hb && hgs && hds && hidx && hwt && hgue && hdne && hesc && hwts && hdx && hdnout && hhin && hhout;
    }
    if (ok) {
        memcpy(pW, E->Wr, sizeof(float) * (size_t)NE * d);
        if (E->cbias) memcpy(pb, E->cbias, sizeof(float) * NE);
        if (E->gs) memcpy(pgs, E->gs, sizeof(float) * NE);
        if (E->ds) memcpy(pds, E->ds, sizeof(float) * NE);
        ok = wubu_vk_graph_begin(g2) != 0
          && wubu_vk_graph_rec_router(g2, E->hmoein, 0, hW, 0, hb, 0, hidx, 0, hwt, 0, NE, d, TOPK,
                                      cfg->expert_weights_scale, E->cbias ? 1 : 0) != 0
          && (wubu_vk_graph_rec_barrier(g2), 1)
          && wubu_vk_graph_rec_router_expo(g2, hidx, 0, hwt, 0, hgs, 0, hds, 0, hgue, 0, hdne, 0, hesc, 0, hwts, 0,
                                           TOPK, DFF, d, E->gs ? 1 : 0, E->ds ? 1 : 0) != 0
          && (wubu_vk_graph_rec_barrier(g2), 1)
          && wubu_vk_graph_rec_guact_t(g2, gid, gbase, E->gu_ty, (int)grows, d, TOPK, DFF, E->hmoein, hesc, hdx, hgue) != 0
          && (wubu_vk_graph_rec_barrier(g2), 1)
          && wubu_vk_graph_rec_dn(g2, (int64_t)L->down.file_offset, dbase, L->down.info->ggml_type, dn_rows, DFF, d, TOPK, hdx, hdx, hdnout, hdne) != 0
          && (wubu_vk_graph_rec_barrier(g2), 1)
          && wubu_vk_graph_rec_escadd(g2, hdnout, hwts, hhout, TOPK, d, 1.0f) != 0
          && wubu_vk_graph_end(g2) != 0;
        if (ok) wubu_vk_graph_set_io(g2, phin, sizeof(float) * d, phout, sizeof(float) * d);
    }
    if (ok) { E->seg2 = g2; E->ready2 = 1; return 1; }
    if (g2) wubu_vk_graph_free(g2);
    return 0;
}

/* Chained-over-CB variants (T3 Phase 1b): prep3 gains a lead copy leg (CB res buffer ->
 * streams last row, device-to-device) so the whole visit runs as ONE queue chain:
 * CB submit -> prep3 submit -> seg3 submit -> single poll. */
static vk_graph_t *g_bank_g;
static uint64_t g_bank_blocks, g_bank_preh;
static float *g_bank_map, *g_preh_map;
static int g_bank_ok;
static int in2_bank_ensure(int d)
{
    if (g_bank_ok) return 1;
    g_bank_g = wubu_vk_graph_new();
    if (!g_bank_g) return 0;
    g_bank_blocks = wubu_vk_graph_buf(g_bank_g, sizeof(float) * 8 * (size_t) d, 1, &g_bank_map);
    g_bank_preh = wubu_vk_graph_buf(g_bank_g, sizeof(float) * (size_t) d, 1, &g_preh_map);
    g_bank_ok = g_bank_blocks != 0 && g_bank_preh != 0 && g_bank_map && g_preh_map;
    return g_bank_ok;
}
static int in2_moe_cb_build3(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                             int il, int vvis, in2_layer_cb_t *cbE, int wt)
{
    in2_moe_cb_t *E = &g_moe_cb[vvis];
    if (E->tried3) return E->ready3;
    E->tried3 = 1;
    if (!E->ready || !cbE || !cbE->g || E->n_blocks < 1) { if (getenv("IN2_CB_MOE_DBG")) fprintf(stderr, "[CB3] decline il=%d ready=%d cbE=%p n_blocks=%d\n", il, E->ready, (void*)cbE, E->n_blocks); return 0; }
    const uint64_t hresdev = wubu_vk_graph_io_out_handle(cbE->g);
    if (!hresdev) { if (getenv("IN2_CB_MOE_DBG")) fprintf(stderr, "[CB3] decline il=%d no resdev handle\n", il); return 0; }
    const wubu_in2_layer_t *L = &m->layer[il];
    const int d = cfg->d_model, DFF = cfg->d_ff_expert, TOPK = E->topk, NE = cfg->n_expert;
    const int rank = cfg->loop_gate_rank, nstr = E->n_blocks + 1;
    const float eps = cfg->rms_eps;
    const unsigned char *gbase = wubu_inkling2_map_ptr(ctx, &L->gate_up);
    const int64_t grows = (L->gate_up.info->n_dims >= 3) ? (L->gate_up.info->dims[1] * L->gate_up.info->dims[2])
                                                         : L->gate_up.info->dims[1];
    const int dn_rows = (L->down.info->n_dims >= 3) ? (int)(L->down.info->dims[1] * L->down.info->dims[2])
                     : ((L->down.info->n_dims >= 2) ? (int)L->down.info->dims[1] : 0);
    const int rb_dn = (int) gguf_raw_size(42, DFF);
    const unsigned char *dbase = (rb_dn > 0 && dn_rows > 0)
        ? wubu_inkling2_map_ptr_n(ctx, &L->down, (size_t)dn_rows * (size_t)rb_dn) : NULL;
    const int64_t gid = (int64_t)0x9A0000000000LL | (int64_t)(L->gate_up.info->data_offset >> 6);
    if (!gbase || !dbase || grows <= 0 || dn_rows <= 0) return 0;
    const int arena3 = ((int)L->down.info->ggml_type == 42) && wubu_vk_q20_arena_init(d, DFF);
    float *pm9 = in2_tensor_to_f32(ctx, &L->ffn_post_conv, NULL);
    if (!pm9) return 0;
    float *frq = in2_tensor_to_f32(ctx, &L->ffn_res_q, NULL);
    float *fnw = in2_tensor_to_f32(ctx, &L->ffn_norm, NULL);
    const float *dw = in2_tensor_borrow(ctx, &L->loop_down[3]);
    const float *fw = in2_tensor_borrow(ctx, &L->loop_forget[3]);
    const float *gw = in2_tensor_borrow(ctx, &L->loop_gain[3]);
    if (!frq || !fnw || !dw || !fw || !gw) { free(frq); free(fnw); free(pm9); return 0; }
    vk_graph_t *gp = wubu_vk_graph_new();
    vk_graph_t *g3 = wubu_vk_graph_new();
    float *pstreams = NULL, *pfrq = NULL, *pmsg = NULL, *pdw = NULL, *pfw = NULL, *pgw = NULL, *pfn = NULL, *pmoein = NULL;
    uint64_t hstreams = 0, hnr = 0, hfrq = 0, hmix = 0, hmsg = 0, hmm = 0, hdw = 0, hfw = 0, hgw = 0, hfn = 0, hmoein = 0;
    int ok = gp && g3;
    if (ok) {
        if (wt) { if (!in2_bank_ensure(d)) ok = 0; hstreams = g_bank_blocks; }
        else hstreams = wubu_vk_graph_buf(gp, sizeof(float) * (size_t)nstr * d, 1, &pstreams);
        hnr = wubu_vk_graph_buf(gp, sizeof(float) * (size_t)nstr * d, 0, NULL);
        hfrq = wubu_vk_graph_buf(gp, sizeof(float) * d, 1, &pfrq);
        hmix = wubu_vk_graph_buf(gp, sizeof(float) * d, 0, NULL);
        hmsg = wubu_vk_graph_buf(gp, sizeof(float) * d, 1, &pmsg);
        hmm = wubu_vk_graph_buf(gp, sizeof(float) * d, 0, NULL);
        hdw = wubu_vk_graph_buf(gp, sizeof(float) * (size_t)d * rank * 2, 1, &pdw);
        hfw = wubu_vk_graph_buf(gp, sizeof(float) * (size_t)d * rank, 1, &pfw);
        hgw = wubu_vk_graph_buf(gp, sizeof(float) * (size_t)d * rank, 1, &pgw);
        hfn = wubu_vk_graph_buf(gp, sizeof(float) * d, 1, &pfn);
        hmoein = wubu_vk_graph_buf(gp, sizeof(float) * d, 1, &pmoein);
        ok = hstreams && hnr && hfrq && hmix && hmsg && hmm && hdw && hfw && hgw && hfn && hmoein;
    }
    if (ok) {
        memcpy(pfrq, frq, sizeof(float) * d);
        memcpy(pdw, dw, sizeof(float) * (size_t)d * rank * 2);
        memcpy(pfw, fw, sizeof(float) * (size_t)d * rank);
        memcpy(pgw, gw, sizeof(float) * (size_t)d * rank);
        memcpy(pfn, fnw, sizeof(float) * d);
        ok = wubu_vk_graph_begin(gp) != 0
          && wubu_vk_graph_rec_copy(gp, hresdev, 0, hstreams, (uint64_t)(E->n_blocks * d * 4), sizeof(float) * d) != 0
          && (wubu_vk_graph_rec_barrier(gp), 1)
          && wubu_vk_graph_rec_rmsnorm(gp, hstreams, 0, 0, 0, hnr, 0, d, nstr, eps, 0) != 0
          && (wubu_vk_graph_rec_barrier(gp), 1)
          && wubu_vk_graph_rec_mixattn(gp, hnr, 0, hfrq, 0, hmix, 0, nstr, 1, d) != 0
          && (wubu_vk_graph_rec_barrier(gp), 1)
          && wubu_vk_graph_rec_msggate_wide(gp, hmix, 0, hmsg, 0, hdw, 0, hfw, 0, hgw, 0, hmm, 0, d, rank, eps) != 0
          && (wubu_vk_graph_rec_barrier(gp), 1)
          && wubu_vk_graph_rec_rmsnorm(gp, hmm, 0, hfn, 0, hmoein, 0, d, 1, eps, 1) != 0
          && wubu_vk_graph_end(gp) != 0;
        if (ok && wt) { float *pd2 = NULL; uint64_t hd2 = wubu_vk_graph_buf(gp, sizeof(float) * 4, 1, &pd2); if (hd2) wubu_vk_graph_set_io(gp, pd2, sizeof(float) * 4, pmoein, sizeof(float) * d); }
        else if (ok) wubu_vk_graph_set_io(gp, pstreams, sizeof(float) * (size_t)nstr * d, pmoein, sizeof(float) * d);
    }
    float *pW = NULL, *pb = NULL, *pgs = NULL, *pds = NULL, *phin = NULL, *phout = NULL;
    uint64_t hW = 0, hb = 0, hgs = 0, hds = 0, hidx = 0, hwt = 0, hgue = 0, hdne = 0, hesc = 0, hwts = 0, hdx = 0, hdnout = 0, hhin = 0, hhout = 0;
    uint64_t hring9 = 0, hgpb9 = 0, hpm9 = 0, hmo9 = 0;
    uint64_t hsl3 = 0; uint32_t *psl3 = NULL;
    vk_graph_t *g3a = NULL; uint64_t hgueA = 0, hescA = 0, hwtsA = 0;
    if (ok) {
        hW = wubu_vk_graph_buf(g3, sizeof(float) * (size_t)NE * d, 1, &pW);
        hb = wubu_vk_graph_buf(g3, sizeof(float) * NE, 1, &pb);
        hgs = wubu_vk_graph_buf(g3, sizeof(float) * NE, 1, &pgs);
        hds = wubu_vk_graph_buf(g3, sizeof(float) * NE, 1, &pds);
        hidx = wubu_vk_graph_buf(g3, sizeof(float) * TOPK, 0, NULL);
        hwt = wubu_vk_graph_buf(g3, sizeof(float) * TOPK, 0, NULL);
        hgue = wubu_vk_graph_buf(g3, sizeof(float) * TOPK, 0, NULL);
        hdne = wubu_vk_graph_buf(g3, sizeof(float) * TOPK, 0, NULL);
        hesc = wubu_vk_graph_buf(g3, sizeof(float) * TOPK, 0, NULL);
        hwts = wubu_vk_graph_buf(g3, sizeof(float) * TOPK, 0, NULL);
        hdx = wubu_vk_graph_buf(g3, sizeof(float) * (size_t)TOPK * DFF, 0, NULL);
        hdnout = wubu_vk_graph_buf(g3, sizeof(float) * (size_t)TOPK * d, 0, NULL);
        hhin = wubu_vk_graph_buf(g3, sizeof(float) * d, 1, &phin);
        hhout = wubu_vk_graph_buf(g3, sizeof(float) * d, 1, &phout);
        float *pring9 = NULL, *pgpb9 = NULL, *ppm9 = NULL;
        hring9 = wubu_vk_graph_buf(g3, sizeof(float) * 4 * (size_t)d, 1, &pring9);
        hgpb9 = wubu_vk_graph_buf(g3, 8, 1, &pgpb9);
        hpm9 = wubu_vk_graph_buf(g3, sizeof(float) * 4 * (size_t)d, 1, &ppm9);
        hmo9 = wubu_vk_graph_buf(g3, sizeof(float) * d, 0, NULL);
        ok = hW && hb && hgs && hds && hidx && hwt && hgue && hdne && hesc && hwts && hdx && hdnout && hhin && hhout && hring9 && hgpb9 && hpm9 && hmo9;
        if (ok && arena3) { hsl3 = wubu_vk_graph_buf(g3, sizeof(uint32_t) * (size_t)TOPK, 1, (float **) &psl3); ok = hsl3 && psl3; }
        E->slots3map = psl3;
        if (ok) { memset(pring9, 0, sizeof(float) * 4 * (size_t)d); memcpy(ppm9, pm9, sizeof(float) * 4 * (size_t)d); E->gpb9map = (uint32_t *)pgpb9; E->s9pos = 0; }
    }
    if (ok) {
        memcpy(pW, E->Wr, sizeof(float) * (size_t)NE * d);
        if (E->cbias) memcpy(pb, E->cbias, sizeof(float) * NE);
        if (E->gs) memcpy(pgs, E->gs, sizeof(float) * NE);
        if (E->ds) memcpy(pds, E->ds, sizeof(float) * NE);
        if (ok && arena3) {   /* seg3a: router+expo graph (slot resolve needs ids host-side) */
            g3a = wubu_vk_graph_new();
            float *pWA = NULL, *pbA = NULL, *pgsA = NULL, *pdsA = NULL, *pidxA = NULL, *pdumI = NULL, *pdumO = NULL;
            uint64_t hWA = 0, hbA = 0, hgsA = 0, hdsA = 0, hidxA = 0, hwtA = 0, hdneA = 0, hdumI = 0, hdumO = 0;
            int oka = g3a != NULL;
            if (oka) {
                hWA = wubu_vk_graph_buf(g3a, sizeof(float) * (size_t)NE * d, 1, &pWA);
                hbA = wubu_vk_graph_buf(g3a, sizeof(float) * NE, 1, &pbA);
                hgsA = wubu_vk_graph_buf(g3a, sizeof(float) * NE, 1, &pgsA);
                hdsA = wubu_vk_graph_buf(g3a, sizeof(float) * NE, 1, &pdsA);
                hidxA = wubu_vk_graph_buf(g3a, sizeof(float) * TOPK, 1, &pidxA);
                hwtA = wubu_vk_graph_buf(g3a, sizeof(float) * TOPK, 0, NULL);
                hgueA = wubu_vk_graph_buf(g3a, sizeof(float) * TOPK, 0, NULL);
                hdneA = wubu_vk_graph_buf(g3a, sizeof(float) * TOPK, 0, NULL);
                hescA = wubu_vk_graph_buf(g3a, sizeof(float) * TOPK, 0, NULL);
                hwtsA = wubu_vk_graph_buf(g3a, sizeof(float) * TOPK, 0, NULL);
                hdumI = wubu_vk_graph_buf(g3a, 16, 1, &pdumI);
                hdumO = wubu_vk_graph_buf(g3a, 16, 1, &pdumO);
                oka = hWA && hbA && hgsA && hdsA && hidxA && hwtA && hgueA && hdneA && hescA && hwtsA && hdumI && hdumO;
            }
            if (oka) {
                memcpy(pWA, E->Wr, sizeof(float) * (size_t) NE * d);
                if (E->cbias) memcpy(pbA, E->cbias, sizeof(float) * NE);
                if (E->gs) memcpy(pgsA, E->gs, sizeof(float) * NE);
                if (E->ds) memcpy(pdsA, E->ds, sizeof(float) * NE);
                oka = wubu_vk_graph_begin(g3a) != 0
                  && wubu_vk_graph_rec_router(g3a, hmoein, 0, hWA, 0, hbA, 0, hidxA, 0, hwtA, 0, NE, d, TOPK,
                                              cfg->expert_weights_scale, E->cbias ? 1 : 0) != 0
                  && (wubu_vk_graph_rec_barrier(g3a), 1)
                  && wubu_vk_graph_rec_router_expo(g3a, hidxA, 0, hwtA, 0, hgsA, 0, hdsA, 0, hgueA, 0, hdneA, 0, hescA, 0, hwtsA, 0,
                                                   TOPK, DFF, d, E->gs ? 1 : 0, E->ds ? 1 : 0) != 0
                  && wubu_vk_graph_end(g3a) != 0;
                if (oka) wubu_vk_graph_set_io(g3a, pdumI, 16, pdumO, 16);
            }
            if (oka) { E->seg3a = g3a; E->idx3map = (uint32_t *) pidxA; }
            ok = ok && oka;
        }
        ok = wubu_vk_graph_begin(g3) != 0
          && (arena3 || wubu_vk_graph_rec_router(g3, hmoein, 0, hW, 0, hb, 0, hidx, 0, hwt, 0, NE, d, TOPK,
                                      cfg->expert_weights_scale, E->cbias ? 1 : 0) != 0)
          && (wubu_vk_graph_rec_barrier(g3), 1)
          && (arena3 || wubu_vk_graph_rec_router_expo(g3, hidx, 0, hwt, 0, hgs, 0, hds, 0, hgue, 0, hdne, 0, hesc, 0, hwts, 0,
                                           TOPK, DFF, d, E->gs ? 1 : 0, E->ds ? 1 : 0) != 0)
          && (wubu_vk_graph_rec_barrier(g3), 1)
          && wubu_vk_graph_rec_guact_t(g3, gid, gbase, E->gu_ty, (int)grows, d, TOPK, DFF, hmoein, arena3 ? hescA : hesc, hdx, arena3 ? hgueA : hgue) != 0
          && (wubu_vk_graph_rec_barrier(g3), 1)
          && (arena3 ? (wubu_vk_graph_rec_dn_arena(g3, hdx, hsl3, hdnout, dn_rows / NE, DFF, DFF / 64, TOPK) != 0)
                     : (wubu_vk_graph_rec_dn(g3, (int64_t)L->down.file_offset, dbase, L->down.info->ggml_type, dn_rows, DFF, d, TOPK, hdx, hdx, hdnout, hdne) != 0))
          && (wubu_vk_graph_rec_barrier(g3), 1)
          && wubu_vk_graph_rec_escadd(g3, hdnout, arena3 ? hwtsA : hwts, hhout, TOPK, d, 1.0f) != 0
          && (wubu_vk_graph_rec_barrier(g3), 1)
          && wubu_vk_graph_rec_conv_stream_dgp(g3, hhout, hring9, hpm9, hmo9, hgpb9, 4, d, 4) != 0
          && (wubu_vk_graph_rec_barrier(g3), 1)
          && wubu_vk_graph_rec_addvec(g3, hresdev, hmo9, hhout, d) != 0
          && wubu_vk_graph_end(g3) != 0;
        if (ok) wubu_vk_graph_set_io(g3, phin, sizeof(float) * d, phout, sizeof(float) * d);
    }
    free(frq); free(fnw); free(pm9);
    if (getenv("IN2_CB_MOE_DBG")) fprintf(stderr, "[CB3] %s il=%d vvis=%d ok=%d\n", ok ? "built" : "FAIL", il, vvis, ok);
    if (ok) {
        E->prep3 = gp; E->seg3 = g3; E->hmoein3 = hmoein;
        E->dn_arena3 = arena3; E->down_off3 = (int64_t) L->down.file_offset;
        E->dn_slab3 = (size_t) (dn_rows / NE) * (size_t) (DFF / 64) * 18u; E->vbase3 = dbase; /* raw Q2_0 slab bytes (per-expert rows) */
        E->msgmap3 = pmsg;
        E->ready3 = 1;
        return 1;
    }
    if (gp) wubu_vk_graph_free(gp);
    if (g3) wubu_vk_graph_free(g3);
    return 0;
}

/* Complete a chained visit (CB already submitted by the CB branch): submit prep3+seg3
 * behind it, poll seg3 once, then land res + deferred KV stores + g_visit increment.
 * On any failure: drain CB into res host + land stores, return 0 (CPU step8 proceeds). */
static int in2_moe_chain3_run(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                              int il, int vvis, const float *blocks, const float *msgs,
                              float *res, float *moeout, in2_layer_cb_t *cbE)
{
    (void)ctx; (void)m; (void)cfg; (void)il;
    in2_moe_cb_t *E = &g_moe_cb[vvis];
    const int d = cfg->d_model;
    int done = 0;
    for (int i = 0; i < E->n_blocks; ++i)
        memcpy(E->streams_host + (size_t)i * d, blocks + (size_t)i * d, sizeof(float) * d);
    memcpy(E->msgmap3, msgs + (size_t)3 * d, sizeof(float) * d);
    E->gpb9map[0] = E->s9pos; E->gpb9map[1] = 4;
    { static int _dbg3 = -1; if (_dbg3 < 0) _dbg3 = getenv("IN2_CB_MOE_DBG") ? 1 : 0;
      const int _sp = wubu_vk_graph_submit_io(E->prep3, E->streams_host);
      int _ss = 0;
      if (_sp && E->dn_arena3 && E->seg3a && E->idx3map && E->slots3map) {
          /* Strata-segment slot resolve: seg3a (router) ran behind prep3; read ids,
           * GPU-pack any misses (one batched CB), write slot SSBO, then fused seg3. */
          float dum4[4] = {0, 0, 0, 0};
          _ss = wubu_vk_graph_submit_io(E->seg3a, dum4) && wubu_vk_graph_poll_io(E->seg3a, dum4) == 1;
          if (_ss) {
              if (_dbg3) fprintf(stderr, "[CB3A] idx=%u %u %u %u topk=%d\n", E->idx3map[0], E->idx3map[1], E->idx3map[2], E->idx3map[3], E->topk);
              if (_dbg3) fprintf(stderr, "[CB3A] vbase=%p slab=%zu off=%lld\n", (const void*)E->vbase3, E->dn_slab3, (long long)E->down_off3);
              int64_t mkeys[8]; const void *mraws[8]; int mk[8], nmiss = 0;
              for (int k = 0; k < E->topk && k < 8; ++k) {
                  const uint32_t idx = E->idx3map[k];
                  const int64_t key = (E->down_off3 << 8) | (int64_t) (idx & 0xffu);
                  if (wubu_vk_q20_arena_slot(key) < 0 && nmiss < 8) {
                      mkeys[nmiss] = key; mraws[nmiss] = E->vbase3 + (size_t) idx * E->dn_slab3; mk[nmiss] = k; ++nmiss;
                  }
              }
              int mslots[8]; int filled = 0;
              if (nmiss > 0 && wubu_vk_q20_arena_fill_batch(mkeys, mraws, nmiss, mslots)) filled = 1;
              if (_dbg3) fprintf(stderr, "[CB3A] nmiss=%d filled=%d\n", nmiss, filled);
              for (int k = 0; k < E->topk && k < 8; ++k) {
                  const uint32_t idx = E->idx3map[k];
                  const int64_t key = (E->down_off3 << 8) | (int64_t) (idx & 0xffu);
                  int sl = wubu_vk_q20_arena_slot(key);
                  if (sl < 0) { _ss = 0; break; }
                  E->slots3map[k] = (uint32_t) sl;
              }
              (void)filled; (void)mk;
          }
          _ss = _ss && wubu_vk_graph_submit_io(E->seg3, E->moein);
      } else {
          _ss = _sp && wubu_vk_graph_submit_io(E->seg3, E->moein);
      }
      const int _pl = _ss && wubu_vk_graph_poll_io(E->seg3, moeout) == 1;
      if (_dbg3) fprintf(stderr, "[CB3] run il=%d vvis=%d prep=%d seg=%d poll=%d\n", il, vvis, _sp, _ss, _pl);
      if (_pl) done = 1; }
    if (!done && E->prep3) {
        float dummy[1]; (void)dummy;
        (void)wubu_vk_graph_poll_io(E->prep3, E->moein); /* drain prep3 if submitted; harmless if fence already signalled */
    }
    if (!wubu_vk_graph_poll_io(cbE->g, res)) done = 0;
    if (!done && !getenv("IN2_ALLOW_STINKY_CPU")) { fprintf(stderr, "CRASH(cpu-stinky): chain3 visit declined il=%d vvis=%d -- GPU must complete or die\n", il, vvis); abort(); }
    if (done) ++E->s9pos; else E->s9dead = 1;
    in2_cb_refresh(cbE);
    ++g_visit;
    if (done && E->seg3) { g_hdev = wubu_vk_graph_io_out_handle(E->seg3); g_hdev_seq = g_seq; }
    else if (!done) g_hdev = 0;
    return done;
}

typedef struct { vk_graph_t *seg3, *cbG; in2_layer_cb_t *cbE; float *moe, *res; } wt_pend_t;
static wt_pend_t g_wt_pend[128];
static int g_wt_npend;
static float *g_wt_res[128], *g_wt_moe[128];
/* T5c: chain3 submit-half for whole-token mode. Identical submits to in2_moe_chain3_run
 * (prep3w streams = device bank, raw submits), but NO polls: completion is deferred to
 * in2_wt_drain at seams. g_visit ++ here matches run3's tail count exactly. */
static int in2_moe_chain3_submit_wt(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                                    int il, int vvis, const float *msgs,
                                    float *res, float *moeout, in2_layer_cb_t *cbE)
{
    (void)ctx; (void)m; (void)cfg; (void)il;
    in2_moe_cb_t *E = &g_moe_cb[vvis];
    const int d = cfg->d_model;
    if (!E->prep3 || !E->seg3 || !msgs || g_wt_npend >= 128) return 0;
    if (E->dn_arena3) return 0;   /* arena leg needs the seg3a poll; wt defers polls */
    memcpy(E->msgmap3, msgs + (size_t) 3 * d, sizeof(float) * d);
    E->gpb9map[0] = E->s9pos; E->gpb9map[1] = 4;
    if (!wubu_vk_graph_submit_raw(E->prep3)) return 0;
    if (!wubu_vk_graph_submit_raw(E->seg3)) {
        (void) wubu_vk_graph_poll_io(E->prep3, moeout); /* drain prep3 into scratch; CPU step8 recomputes */
        E->s9dead = 1;
        return 0;
    }
    ++E->s9pos;
    { wt_pend_t *P = &g_wt_pend[g_wt_npend++];
      P->seg3 = E->seg3; P->cbG = cbE->g; P->cbE = cbE; P->moe = moeout; P->res = res; }
    g_hdev = wubu_vk_graph_io_out_handle(E->seg3);
    g_hdev_seq = g_seq;
    ++g_visit;
    return 1;
}
static int in2_moe_chain_run(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                             int il, int vvis, const float *res, const float *blocks, int n_blocks,
                             const float *msgs, float *moeout)
{
    in2_moe_cb_t *E = &g_moe_cb[vvis];
    if (!in2_moe_cb_build(ctx, m, cfg, il, vvis, n_blocks)) return 0;
    if (!in2_moe_cb_build2(ctx, m, cfg, il, vvis)) return 0;
    const int d = cfg->d_model;
    for (int i = 0; i < n_blocks; ++i)
        memcpy(E->streams_host + (size_t)i * d, blocks + (size_t)i * d, sizeof(float) * d);
    memcpy(E->streams_host + (size_t)n_blocks * d, res, sizeof(float) * d);
    memcpy(E->msgmap, msgs + (size_t)3 * d, sizeof(float) * d);
    if (!wubu_vk_graph_submit_io(E->prep, E->streams_host)) return 0;
    if (!wubu_vk_graph_submit_io(E->seg2, E->moein)) { /* wasted 9KB copy-in; host moein untouched by prep (device buf) */
        (void)wubu_vk_graph_poll_io(E->prep, E->moein); /* drain prep, fall back clean */
        return 0;
    }
    return wubu_vk_graph_poll_io(E->seg2, moeout) == 1;
}


/* ---- T5b whole-token: device blocks bank + mix prelude (Strata s.R analog).
 * Stream row for current h lands at bank[n_attn] (== boundary slot when il%blk==0).
 * Valid only chained immediately after a chain3 visit (seq discipline); else declines. ---- */
/* ---- T5c whole-token deferred polls: chain3 visits submit without polling; polls land at
 * seams (full layers, pass restarts, token end). Pending order = visit order; drain writes the
 * latest h into the caller's buffer last. ---- */
static int in2_wt_active(int n_tok) { return n_tok == 1 && getenv("IN2_WHOLE_TOKEN") != NULL; }
static float *in2_wt_slot(float **arr, int vvis, int d)
{
    if (vvis < 0 || vvis >= 128) return NULL;
    if (!arr[vvis]) arr[vvis] = (float *) calloc((size_t) d, sizeof(float));
    return arr[vvis];
}
int in2_wt_drain(float *hbuf, int d)
{
    for (int i = 0; i < g_wt_npend; ++i) {
        wt_pend_t *P = &g_wt_pend[i];
        if (P->cbG && !wubu_vk_graph_poll_io(P->cbG, P->res)) return 0;
        if (P->cbE) in2_cb_refresh(P->cbE);
        if (P->seg3 && !wubu_vk_graph_poll_io(P->seg3, P->moe)) return 0;
        if (hbuf && P->moe) memcpy(hbuf, P->moe, sizeof(float) * (size_t) d);
    }
    g_wt_npend = 0;
    return 1;
}
void in2_wt_seed(const float *h, int d)
{
    if (!in2_bank_ensure(d)) return;
    memcpy(g_bank_map, h, sizeof(float) * (size_t) d); /* bank[0] = entry h */
    g_hdev = g_bank_blocks;
    g_hdev_seq = g_seq;
}
void in2_wt_restart(const float *preh, int d)
{
    if (!in2_bank_ensure(d)) return;
    memcpy(g_preh_map, preh, sizeof(float) * (size_t) d);
    g_hdev = g_bank_preh;
    g_hdev_seq = g_seq;
}
/* boundary bank write (slot = il/blk): prev visit is always a full layer (drained by caller),
 * so hbuf is current; copy-in leg writes bank[slot] on device for future preludes/prep3w. */
static vk_graph_t *g_bankw[4];
static int in2_wt_boundary(float *hbuf, int slot, int d)
{
    if (slot < 0 || slot > 3 || !in2_bank_ensure(d)) return 0;
    if (!g_bankw[slot]) {
        vk_graph_t *gp = wubu_vk_graph_new();
        if (!gp) return 0;
        float *pin = NULL, *pdum = NULL;
        uint64_t hin = wubu_vk_graph_buf(gp, sizeof(float) * d, 1, &pin);
        uint64_t hdum = wubu_vk_graph_buf(gp, sizeof(float) * 4, 1, &pdum);
        if (!hin || !hdum) return 0;
        int ok = wubu_vk_graph_begin(gp)
            && wubu_vk_graph_rec_copy(gp, hin, 0, g_bank_blocks, (uint64_t) slot * d * 4, (uint64_t) d * 4)
            && wubu_vk_graph_end(gp);
        if (!ok) return 0;
        wubu_vk_graph_set_io(gp, pin, sizeof(float) * d, pdum, sizeof(float) * 4);
        g_bankw[slot] = gp;
    }
    return wubu_vk_graph_submit_io(g_bankw[slot], hbuf);
}
static int in2_prelude_build(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg, int il, int n_attn, int d, in2_layer_cb_t *E)
{
    if (E->prelude_tried) return E->prelude_ready;
    E->prelude_tried = 1;
    if (!g_hdev || g_hdev_seq != g_seq - 1 || n_attn < 0 || n_attn > 7) return 0;
    const wubu_in2_layer_t *L = &m->layer[il];
    const float *arq = in2_tensor_borrow(ctx, &L->attn_res_q);
    if (!arq || il == 0) return 0;
    if (!in2_bank_ensure(d)) return 0;
    uint64_t hxb = wubu_vk_graph_io_in_handle(E->g);
    if (!hxb) return 0;
    vk_graph_t *gp = wubu_vk_graph_new();
    if (!gp) return 0;
    float *parq = NULL;
    uint64_t harq = wubu_vk_graph_buf(gp, sizeof(float) * d, 1, &parq);
    uint64_t hnr = wubu_vk_graph_buf(gp, sizeof(float) * 8 * (size_t) d, 0, NULL);
    float *pdum = NULL;
    uint64_t hdum = wubu_vk_graph_buf(gp, sizeof(float) * 4, 1, &pdum);
    if (!harq || !hnr || !hdum || !parq) return 0;
    memcpy(parq, arq, sizeof(float) * d);
    const float eps = cfg->rms_eps;
    int ok = wubu_vk_graph_begin(gp)
        && wubu_vk_graph_rec_copy(gp, g_hdev, 0, g_bank_blocks, (uint64_t) n_attn * d * 4, (uint64_t) d * 4)
        && wubu_vk_graph_rec_rmsnorm(gp, g_bank_blocks, 0, 0, 0, hnr, 0, d, n_attn + 1, eps, 0);
    wubu_vk_graph_rec_barrier(gp);
    ok = ok && wubu_vk_graph_rec_mixattn(gp, hnr, 0, harq, 0, hxb, 0, n_attn + 1, 1, d)
        && wubu_vk_graph_end(gp);
    if (!ok) return 0;
    wubu_vk_graph_set_io(gp, pdum, sizeof(float) * 4, pdum, sizeof(float) * 4);
    E->prelude = gp;
    E->prelude_ready = 1;
    if (getenv("IN2_CB_MOE_DBG")) fprintf(stderr, "[PRELUDE] built il=%d n_attn=%d\n", il, n_attn);
    return 1;
}
/* IN2_PREP_CB step8 span: mlp depth mix (rmsnorm streams + mixattn) + slot3 msggate_wide +
 * ffn rmsnorm as ONE recorded graph (the prep3 leg, standalone without chain3/seg3).
 * Recorded once per layer keyed by il; per visit host fills streams=[blocks|res] in the
 * mapped io_in and the slot3 message row in its mapped buffer. Decline -> direct GPU path. */
typedef struct { vk_graph_t *g; int state; int n_blocks; float *streams_map, *msg_map; } prep_span_t;
static prep_span_t g_prep_span[128][9]; /* [il][n_blocks 0..8] */

static int in2_prep_span_record(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                                int il, int n_blocks)
{
    if (n_blocks < 0 || n_blocks > 8) return 0;
    prep_span_t *S = &g_prep_span[il][n_blocks];
    const wubu_in2_layer_t *L = &m->layer[il];
    const int d = cfg->d_model, rank = cfg->loop_gate_rank, nstr = n_blocks + 1;
    const float eps = cfg->rms_eps;
    float *frq = in2_tensor_to_f32(ctx, &L->ffn_res_q, NULL);
    float *fnw = in2_tensor_to_f32(ctx, &L->ffn_norm, NULL);
    const float *dw = in2_tensor_borrow(ctx, &L->loop_down[3]);
    const float *fw = in2_tensor_borrow(ctx, &L->loop_forget[3]);
    const float *gw = in2_tensor_borrow(ctx, &L->loop_gain[3]);
    if (!frq || !fnw || !dw || !fw || !gw) { free(frq); free(fnw); return 0; }
    vk_graph_t *g = wubu_vk_graph_new();
    if (!g) { free(frq); free(fnw); return 0; }
    float *pfrq = NULL, *pdw = NULL, *pfw = NULL, *pgw = NULL, *pfn = NULL, *pmoein = NULL;
    const uint64_t hs = wubu_vk_graph_buf(g, sizeof(float) * (size_t) nstr * d, 1, &S->streams_map);
    const uint64_t hnr = wubu_vk_graph_buf(g, sizeof(float) * (size_t) nstr * d, 0, NULL);
    const uint64_t hfrq = wubu_vk_graph_buf(g, sizeof(float) * d, 1, &pfrq);
    const uint64_t hmix = wubu_vk_graph_buf(g, sizeof(float) * d, 0, NULL);
    const uint64_t hmsg = wubu_vk_graph_buf(g, sizeof(float) * d, 1, &S->msg_map);
    const uint64_t hmm = wubu_vk_graph_buf(g, sizeof(float) * d, 0, NULL);
    const uint64_t hdw = wubu_vk_graph_buf(g, sizeof(float) * (size_t) d * rank * 2, 1, &pdw);
    const uint64_t hfw = wubu_vk_graph_buf(g, sizeof(float) * (size_t) d * rank, 1, &pfw);
    const uint64_t hgw = wubu_vk_graph_buf(g, sizeof(float) * (size_t) d * rank, 1, &pgw);
    const uint64_t hfn = wubu_vk_graph_buf(g, sizeof(float) * d, 1, &pfn);
    const uint64_t hmoein = wubu_vk_graph_buf(g, sizeof(float) * d, 1, &pmoein);
    int ok = hs && hnr && hfrq && hmix && hmsg && hmm && hdw && hfw && hgw && hfn && hmoein
             && S->streams_map && S->msg_map && pfrq && pdw && pfw && pgw && pfn && pmoein;
    if (ok) {
        memcpy(pfrq, frq, sizeof(float) * d);
        memcpy(pdw, dw, sizeof(float) * (size_t) d * rank * 2);
        memcpy(pfw, fw, sizeof(float) * (size_t) d * rank);
        memcpy(pgw, gw, sizeof(float) * (size_t) d * rank);
        memcpy(pfn, fnw, sizeof(float) * d);
        ok = wubu_vk_graph_begin(g) != 0
          && wubu_vk_graph_rec_rmsnorm(g, hs, 0, 0, 0, hnr, 0, d, nstr, eps, 0) != 0
          && (wubu_vk_graph_rec_barrier(g), 1)
          && wubu_vk_graph_rec_mixattn(g, hnr, 0, hfrq, 0, hmix, 0, nstr, 1, d) != 0
          && (wubu_vk_graph_rec_barrier(g), 1)
          && wubu_vk_graph_rec_msggate_wide(g, hmix, 0, hmsg, 0, hdw, 0, hfw, 0, hgw, 0, hmm, 0, d, rank, eps) != 0
          && (wubu_vk_graph_rec_barrier(g), 1)
          && wubu_vk_graph_rec_rmsnorm(g, hmm, 0, hfn, 0, hmoein, 0, d, 1, eps, 1) != 0
          && wubu_vk_graph_end(g) != 0;
        if (ok) wubu_vk_graph_set_io(g, S->streams_map, sizeof(float) * (size_t) nstr * d, pmoein, sizeof(float) * d);
    }
    free(frq); free(fnw);
    if (!ok) { wubu_vk_graph_free(g); S->g = NULL; S->streams_map = NULL; S->msg_map = NULL; return 0; }
    S->g = g; S->n_blocks = n_blocks;
    return 1;
}

static int in2_prep_span_run(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                             int il, int n_blocks, const float *blocks, const float *res,
                             const float *msg3, float *moein_out)
{
    if (n_blocks < 0 || n_blocks > 8) return 0;
    prep_span_t *S = &g_prep_span[il][n_blocks];
    const int d = cfg->d_model;
    if (S->state == 0) S->state = in2_prep_span_record(ctx, m, cfg, il, n_blocks) ? 1 : 2;
    if (S->state != 1 || S->n_blocks != n_blocks || !S->g) return 0;
    memcpy(S->streams_map, blocks, sizeof(float) * (size_t) n_blocks * d);
    memcpy(S->streams_map + (size_t) n_blocks * d, res, sizeof(float) * d);
    memcpy(S->msg_map, msg3, sizeof(float) * d);
    if (!wubu_vk_graph_submit_io(S->g, S->streams_map)) return 0;
    return wubu_vk_graph_poll_io(S->g, moein_out) == 1;
}

/* No-msgs prep variant (2026-12-09): non-core ils have msgs==NULL on every visit, so the msggate prep span
 * above never engages there (21 discrete mix+norm submits/token measured at sliding step8). Same chain minus
 * msggate_wide: streams rmsnorm -> mixattn(ffn_res_q) -> ffn rmsnorm. Handles carry no byte offsets. */
static prep_span_t g_prep_span_nm[128][9];
static int in2_prep_nm_record(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                              int il, int n_blocks)
{
    if (n_blocks < 0 || n_blocks > 8) return 0;
    prep_span_t *S = &g_prep_span_nm[il][n_blocks];
    const wubu_in2_layer_t *L = &m->layer[il];
    const int d = cfg->d_model, nstr = n_blocks + 1;
    const float eps = cfg->rms_eps;
    float *frq = in2_tensor_to_f32(ctx, &L->ffn_res_q, NULL);
    float *fnw = in2_tensor_to_f32(ctx, &L->ffn_norm, NULL);
    if (!frq || !fnw) { free(frq); free(fnw); return 0; }
    vk_graph_t *g = wubu_vk_graph_new();
    if (!g) { free(frq); free(fnw); return 0; }
    float *pfrq = NULL, *pfn = NULL, *pmoein = NULL;
    const uint64_t hs = wubu_vk_graph_buf(g, sizeof(float) * (size_t) nstr * d, 1, &S->streams_map);
    const uint64_t hnr = wubu_vk_graph_buf(g, sizeof(float) * (size_t) nstr * d, 0, NULL);
    const uint64_t hfrq = wubu_vk_graph_buf(g, sizeof(float) * d, 1, &pfrq);
    const uint64_t hmix = wubu_vk_graph_buf(g, sizeof(float) * d, 0, NULL);
    const uint64_t hfn = wubu_vk_graph_buf(g, sizeof(float) * d, 1, &pfn);
    const uint64_t hmoein = wubu_vk_graph_buf(g, sizeof(float) * d, 1, &pmoein);
    int ok = hs && hnr && hfrq && hmix && hfn && hmoein && S->streams_map && pfrq && pfn && pmoein;
    if (ok) {
        memcpy(pfrq, frq, sizeof(float) * d);
        memcpy(pfn, fnw, sizeof(float) * d);
        ok = wubu_vk_graph_begin(g) != 0
          && wubu_vk_graph_rec_rmsnorm(g, hs, 0, 0, 0, hnr, 0, d, nstr, eps, 0) != 0
          && (wubu_vk_graph_rec_barrier(g), 1)
          && wubu_vk_graph_rec_mixattn(g, hnr, 0, hfrq, 0, hmix, 0, nstr, 1, d) != 0
          && (wubu_vk_graph_rec_barrier(g), 1)
          && wubu_vk_graph_rec_rmsnorm(g, hmix, 0, hfn, 0, hmoein, 0, d, 1, eps, 1) != 0
          && wubu_vk_graph_end(g) != 0;
        if (ok) wubu_vk_graph_set_io(g, S->streams_map, sizeof(float) * (size_t) nstr * d, pmoein, sizeof(float) * d);
    }
    free(frq); free(fnw);
    if (!ok) { wubu_vk_graph_free(g); S->g = NULL; S->streams_map = NULL; return 0; }
    S->g = g; S->n_blocks = n_blocks;
    return 1;
}
static int in2_prep_nm_run(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                           int il, int n_blocks, const float *blocks, const float *res, float *moein_out)
{
    if (n_blocks < 0 || n_blocks > 8) return 0;
    prep_span_t *S = &g_prep_span_nm[il][n_blocks];
    const int d = cfg->d_model;
    if (S->state == 0) S->state = in2_prep_nm_record(ctx, m, cfg, il, n_blocks) ? 1 : 2;
    if (S->state != 1 || S->n_blocks != n_blocks || !S->g) return 0;
    memcpy(S->streams_map, blocks, sizeof(float) * (size_t) n_blocks * d);
    memcpy(S->streams_map + (size_t) n_blocks * d, res, sizeof(float) * d);
    if (!wubu_vk_graph_submit_io(S->g, S->streams_map)) return 0;
    return wubu_vk_graph_poll_io(S->g, moein_out) == 1;
}


/* IN2_STEP1_CB step1 span: attention_input depth mix (rmsnorm over [blocks|h] streams +
 * mixattn with attn_res_q) as one recorded graph keyed by il. Decline -> direct in2_mix. */
typedef struct { vk_graph_t *g; int state; int n_attn; float *streams_map; } step1_span_t;
static step1_span_t g_step1_span[128][9]; /* [il][n_attn 0..8]: pass-varying shapes each get a slot (2026-12-09) */
void in2_span_states_dump(void) {
    fprintf(stderr, "SPANSTATES layerCB[128]: ");
    for (int i = 0; i < 128; ++i) if (g_layer_cb[i].state) fprintf(stderr, "%d:%d ", i, g_layer_cb[i].state);
    fprintf(stderr, "\nSPANSTATES prep[128]: ");
    for (int i = 0; i < 128; ++i) for (int j = 0; j < 9; ++j) if (g_prep_span[i][j].state) fprintf(stderr, "%d.%d:%d ", i, j, g_prep_span[i][j].state);
    fprintf(stderr, "\nSPANSTATES prepNM[128]: ");
    for (int i = 0; i < 128; ++i) for (int j = 0; j < 9; ++j) if (g_prep_span_nm[i][j].state) fprintf(stderr, "%d.%d:%d ", i, j, g_prep_span_nm[i][j].state);
    fprintf(stderr, "\nSPANSTATES step1[128]: ");
    for (int i = 0; i < 128; ++i) for (int j = 0; j < 9; ++j) if (g_step1_span[i][j].state) fprintf(stderr, "%d.%d:%d ", i, j, g_step1_span[i][j].state);
    fprintf(stderr, "\n");
}

static int in2_step1_span_record(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                                 int il, int n_attn, const float *arq)
{
    if (n_attn < 0 || n_attn > 8) return 0;
    step1_span_t *S = &g_step1_span[il][n_attn];
    const int d = cfg->d_model, nstr = n_attn + 1;
    const float eps = cfg->rms_eps;
    vk_graph_t *g = wubu_vk_graph_new();
    if (!g) return 0;
    float *parq = NULL, *pmix = NULL;
    const uint64_t hs = wubu_vk_graph_buf(g, sizeof(float) * (size_t) nstr * d, 1, &S->streams_map);
    const uint64_t hnr = wubu_vk_graph_buf(g, sizeof(float) * (size_t) nstr * d, 0, NULL);
    const uint64_t harq = wubu_vk_graph_buf(g, sizeof(float) * d, 1, &parq);
    const uint64_t hmix = wubu_vk_graph_buf(g, sizeof(float) * d, 1, &pmix);
    int ok = hs && hnr && harq && hmix && S->streams_map && parq && pmix;
    if (ok) {
        memcpy(parq, arq, sizeof(float) * d);
        ok = wubu_vk_graph_begin(g) != 0
          && wubu_vk_graph_rec_rmsnorm(g, hs, 0, 0, 0, hnr, 0, d, nstr, eps, 0) != 0
          && (wubu_vk_graph_rec_barrier(g), 1)
          && wubu_vk_graph_rec_mixattn(g, hnr, 0, harq, 0, hmix, 0, nstr, 1, d) != 0
          && wubu_vk_graph_end(g) != 0;
        if (ok) wubu_vk_graph_set_io(g, S->streams_map, sizeof(float) * (size_t) nstr * d, pmix, sizeof(float) * d);
    }
    if (!ok) { wubu_vk_graph_free(g); S->g = NULL; S->streams_map = NULL; return 0; }
    S->g = g; S->n_attn = n_attn;
    return 1;
}

static int in2_step1_span_run(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                              int il, int n_attn, const float *blocks, const float *hrow,
                              const float *arq, float *mixh_out)
{
    if (n_attn < 0 || n_attn > 8) return 0;
    step1_span_t *S = &g_step1_span[il][n_attn];
    const int d = cfg->d_model;
    if (S->state == 0) S->state = in2_step1_span_record(ctx, m, cfg, il, n_attn, arq) ? 1 : 2;
    if (S->state != 1 || S->n_attn != n_attn || !S->g) return 0;
    memcpy(S->streams_map, blocks, sizeof(float) * (size_t) n_attn * d);
    memcpy(S->streams_map + (size_t) n_attn * d, hrow, sizeof(float) * d);
    if (!wubu_vk_graph_submit_io(S->g, S->streams_map)) return 0;
    return wubu_vk_graph_poll_io(S->g, mixh_out) == 1;
}

int in2_layer_sliding(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                      int il, float *h, int n_tok, int pos0, const float *blocks, int n_blocks,
                      const float *msgs, const int *pos)
{
    ++g_seq;
    const wubu_in2_layer_t *L = &m->layer[il];
    if (getenv("IN2_LAYERWHY")) {
        static long c;
        if ((c++ % 500) == 0) fprintf(stderr, "LAYERWHY sliding calls=%ld il=%d n_tok=%d\n", c, il, n_tok);
    }
    /* Same contract as the full-attention path: pos == NULL means the contiguous batch (pos0 + t) that every
     * existing caller produces; a non-NULL array is one absolute position per token, for several sequences
     * sharing one cache. The non-cache recompute path indexes the batch buffer as (j - pos0), which only makes
     * sense contiguously, so a disjoint batch is served from the cache. */
    #define POS(t) (pos ? (pos)[(size_t)(t)] : (pos0 + (t)))
    int _maxp = pos0 + (n_tok > 0 ? n_tok - 1 : 0);
    if (pos) { for (int _t = 0; _t < n_tok; ++_t) if (pos[_t] > _maxp) _maxp = pos[_t]; }
    const int d = cfg->d_model, NH = cfg->n_head, NKV = cfg->n_kv_head, HD = cfg->head_dim;
    const float eps = cfg->rms_eps;

    const int DBG = getenv("IN2_DEBUG") != NULL;
    /* Timer origin for the phase split. It MUST be set at function entry: it was previously set further down,
     * after the first TKPH had already fired, so the "mix" phase was timing the PREVIOUS layer's uninstrumented
     * tail and reporting 81% of layer time for code that measured 0.000 s when instrumented directly. */
    _tk = clock(); _tkh = in2_now();
    float *an = in2_tensor_to_f32(ctx, &L->attn_norm, NULL);
    if (!an) { if (DBG) fprintf(stderr, "[L%d] attn_norm failed\n", il); return WUBU_INKLING2_ERR_IO; }
    in2_region_tick(1); if (DBG) fprintf(stderr, "[L%d] step1 ok\n", il);

    /* 0. attention_input: the depth mix that runs on every layer above 0 (blk.0 has no attn_res_query).
     *    The layer was previously norming the raw hidden state and skipping this entirely, which is why
     *    the sliding and full layers disagreed about what they were looking at. */
    const double _al0 = in2_now();
    float *mixh = (float *)calloc((size_t)n_tok * d, sizeof(float));
    in2_alloc_sec += (in2_now() - _al0);
    if (!mixh) { free(an); return WUBU_INKLING2_ERR_IO; }
    const double _a0 = in2_now();
    /* Borrowed rather than copied: in2_mix takes const float*, so the dequant cache's own buffer is usable
     * directly and the pointer must not be freed here. MEASURED SIZE: this tensor is 2304 floats (9 KB), not
     * the 2304x2304 matrix an earlier comment claimed - reading the GGUF header shows dims=[2304] type=0 for
     * blk.N.attn_res_query.weight. The change is therefore neutral in time (~3.00 vs 3.03 tok/s); it is kept
     * only because it removes the per-visit allocation. */
    const float *arq = in2_tensor_borrow(ctx, &L->attn_res_q);
    in2_arq_sec += (in2_now() - _a0); in2_arq_calls++;
    if (arq && il > 0) {
        /* At a boundary the reference banks this layer's input between the two mixes, so the
         * attention_input mix must exclude the entry the caller has already appended, while the
         * mlp_input mix below must include it. */
        const int n_attn = (cfg->attn_res_block > 0 && il % cfg->attn_res_block == 0)
                         ? n_blocks - 1 : n_blocks;
        int step1_done = 0;
        if (!getenv("IN2_NO_STEP1_CB") && n_tok == 1 && !pos && il < 128)
            step1_done = in2_step1_span_run(ctx, m, cfg, il, n_attn, blocks, h, arq, mixh);
        for (int t = 0; !step1_done && t < n_tok; ++t) {
            const double _m0 = in2_now();
            in2_mix(blocks, n_attn, n_tok * d, t * d, h + (size_t)t * d, arq, 1, d, eps,
                    mixh + (size_t)t * d);
            in2_mixfn_sec += (in2_now() - _m0);
        }
    } else {
        memcpy(mixh, h, sizeof(float) * (size_t)n_tok * d);
    }
    if ((il == 1 || il == 5) && getenv("IN2_DUMP_FULLMIX")) {
        /* blk.5 is the first full layer: its mix takes THREE queries, a path blk.1 never exercises */
        char mp[512]; snprintf(mp, sizeof mp, "%s/L%02d_mix.bin", getenv("IN2_DUMP_FULLMIX"), il);
        FILE *mf = fopen(mp, "wb");
        if (mf) { fwrite(mixh, sizeof(float), (size_t)n_tok * d * 3, mf); fclose(mf); }
    }
    if (il == 1 && getenv("IN2_DUMP_MIX")) {
        FILE *mf = fopen(getenv("IN2_DUMP_MIX"), "wb");
        if (mf) { fwrite(mixh, sizeof(float), (size_t)n_tok * d, mf); fclose(mf); }
    }
    if (il == cfg->loop_core_start && getenv("IN2_DUMP_CTRL")) {
        /* blk.6's four ctrl triples, so the gate formula can be solved against the reference numerically */
        static const char *_nm[4] = { "attn", "k", "v", "mlp" };
        (void)_nm;
        char _p[512];
        for (int s = 0; s < 4; ++s) {
            static const char *part[3] = { "down", "forget", "gain" };
            for (int q = 0; q < 3; ++q) {
                wubu_in2_tensor_t *tt = (q == 0) ? &((wubu_in2_layer_t *)L)->loop_down[s]
                                      : (q == 1) ? &((wubu_in2_layer_t *)L)->loop_forget[s]
                                                 : &((wubu_in2_layer_t *)L)->loop_gain[s];
                int64_t nn = 0;
                float *vv = in2_tensor_to_f32(ctx, tt, &nn);
                if (!vv) continue;
                snprintf(_p, sizeof _p, "%s/ctrl_%d_%s.bin", getenv("IN2_DUMP_CTRL"), s, part[q]);
                FILE *_f = fopen(_p, "wb");
                if (_f) { fwrite(vv, sizeof(float), (size_t)nn, _f); fclose(_f); }
                free(vv);
            }
        }
        /* the k/v short-conv kernels, to test whether the conv state is zeroed per pass */
        {
            float *kc = in2_tensor_to_f32(ctx, &((wubu_in2_layer_t *)L)->k_conv, NULL);
            float *vc = in2_tensor_to_f32(ctx, &((wubu_in2_layer_t *)L)->v_conv, NULL);
            if (kc) { FILE *_f = in2_dumpf("ctrl_kconv.bin");
                      if (_f) { fwrite(kc, sizeof(float), 4u * 1024u, _f); fclose(_f); } free(kc); }
            if (vc) { FILE *_f = in2_dumpf("ctrl_vconv.bin");
                      if (_f) { fwrite(vc, sizeof(float), 4u * 1024u, _f); fclose(_f); } free(vc); }
        }
    }

    if (il == cfg->loop_core_start && getenv("IN2_DUMP_MSG2")) {
        /* the true depth-mix output, before any gate overwrites mixh (slot 3 reuses the buffer) */
        static int _vm = 0;
        char _p[512];
        snprintf(_p, sizeof _p, "%s/mix_v%d.bin", getenv("IN2_DUMP_MSG2"), _vm++);
        FILE *_f = fopen(_p, "wb");
        if (_f) { fwrite(mixh, sizeof(float), (size_t)n_tok * d, _f); fclose(_f); }
    }

    TKPH(0);
    const double _qn0 = in2_now();
    /* 1. attn_norm applied to the mixed state. In passes after the first, q/k/v each get their own
     *    message-gated input and the same norm is applied to all three (the reference uses one
     *    input_layernorm for sliding layers, unlike the full layers' three). */
    int slot0only = 0;   /* CB span will engage: host phase A computes slot0 only (xn for sink/wrel); slots1/2 completed lazily if CB replay fails */
    int skip_xn = 0;     /* CB entry has relb+sinkbt in-graph: xn unneeded host-side; late-filled at the :1358 lazy completion if replay fails */
    float *xn = (float *)calloc((size_t)n_tok * d, sizeof(float));
    float *xkk = (float *)calloc((size_t)n_tok * d, sizeof(float));
    float *xvv = (float *)calloc((size_t)n_tok * d, sizeof(float));
    if (msgs) {
        float *g_k = getenv("IN2_DUMP_MSG2") ? (float *)calloc((size_t)n_tok * d, sizeof(float)) : NULL;
        /* One scratch buffer for the whole block. This used to calloc and free d floats per slot per token --
         * three alloc/free pairs on every visit, in the same loop where the weights above were already made
         * borrowed because copying them was waste. in2_message_gate and the memcpy path both write all of d. */
        g_q_rank = cfg->loop_gate_rank;
        float *gated_scratch = (float *)calloc((size_t)3 * n_tok * d, sizeof(float));   /* [s][t][d]: phase A stores all slots, phase B norms batched */
        if (!gated_scratch) { free(xn); free(xkk); free(xvv); return WUBU_INKLING2_ERR_IO; }
        {   /* CB eligibility mirror (branch at cb_done below): if the recorded span will replay this visit,
             * it recomputes all slot gates in-graph; host needs only slot0 normed (xn) for sink/wrel. */
            static int cb_on_pre = -1;
            if (cb_on_pre < 0) cb_on_pre = !getenv("IN2_NO_LAYER_CB");
            const int vvis_pre = g_visit;
            if (cb_on_pre && !getenv("IN2_NO_CB_SLOT0") && !getenv("IN2_LAYER_CB_MASK") && !getenv("IN2_LAYER_CB_IL")
                && !getenv("IN2_DUMP_MSG2") && !getenv("IN2_DUMP_QDIR") && !getenv("IN2_GATE_DUMP")
                && n_tok == 1 && !pos && g_kv && g_kv2 && vvis_pre >= 0 && vvis_pre < 128) {
                in2_layer_cb_t *Epre = &g_layer_cb[vvis_pre];
                if (Epre->state == 1 && Epre->visit == vvis_pre && ((Epre->msgm != NULL) == (msgs != NULL))) {
                    slot0only = 1;
                    if (Epre->relb && Epre->sinkbt && !getenv("IN2_NO_SKIP_XN")) skip_xn = 1;
                }
            }
        }
        for (int s = 0; s < (skip_xn ? 0 : (slot0only ? 1 : 3)); ++s) {   /* slot 3 (mlp) is gated later, on the MLP depth mix, not on mixh */
            /* Borrowed: read-only message-gate weights, previously copied and freed per visit. */
            const float *dw = in2_tensor_borrow(ctx, &L->loop_down[s]);
            const float *fw = in2_tensor_borrow(ctx, &L->loop_forget[s]);
            const float *gw = in2_tensor_borrow(ctx, &L->loop_gain[s]);
            if (s == 0 && getenv("IN2_GATE_DUMP")) { static int _sd; if (!_sd) { _sd = 1;
                const wubu_in2_tensor_t *_t[3] = { &L->loop_down[0], &L->loop_forget[0], &L->loop_gain[0] };
                fprintf(stderr, "GATE_TY down=%d forget=%d gain=%d (f32 dequant = 1.12 MB each at rank 64)\n",
                        _t[0]->info ? (int)_t[0]->info->ggml_type : -1,
                        _t[1]->info ? (int)_t[1]->info->ggml_type : -1,
                        _t[2]->info ? (int)_t[2]->info->ggml_type : -1); } }
            for (int t = 0; t < n_tok; ++t) {
                float *gated = gated_scratch + ((size_t)s * n_tok + t) * d;
                const double _gm0 = in2_now();
                if (dw && fw && gw) in2_message_gate(mixh + (size_t)t * d, msgs + ((size_t)t * 4 + s) * d, dw, fw, gw,
                                                     d, cfg->loop_gate_rank, eps, gated);
                else                memcpy(gated, mixh + (size_t)t * d, sizeof(float) * d);
                if (g_k && s == 1) memcpy(g_k + (size_t)t * d, gated, sizeof(float) * d);
                /* IN2_DUMP_QDIR: the oracle's `loop_q_in` is exactly this -- the control() output for slot 0 BEFORE
                 * the input norm. Passes 2 and 3 are the wrong ones, and this seam exists on both sides only for them,
                 * which is the reference saying where to look. */
                if (s == 0 && getenv("IN2_DUMP_QDIR")) {
                    char pl[600];
                    snprintf(pl, sizeof pl, "%s/blk.%d.v%d.loop_q_in.bin", getenv("IN2_DUMP_QDIR"), il, g_visit);  /* vvis is declared below; g_visit is its source */
                    FILE *lf = fopen(pl, "ab");
                    if (lf) { fwrite(gated, sizeof(float), (size_t)d, lf); fclose(lf); }
                }
                if (omp_get_thread_num() == 0) g_q_gate += in2_now() - _gm0;
                /* norm deferred to phase B (batched rows=3 over slots) */
            }
        }
        {   /* Phase B: ONE weighted rmsnorm submit for the 3 slot rows per token (was 3). */
            float *tmp3 = (float *)malloc(sizeof(float) * (size_t)3 * d);
            if (!tmp3) { free(gated_scratch); free(xn); free(xkk); free(xvv); return WUBU_INKLING2_ERR_IO; }
            for (int t = 0; t < n_tok; ++t) {
                const double _gr0 = in2_now();
                if (slot0only) {
                    if (skip_xn) { if (omp_get_thread_num() == 0) g_q_rms += in2_now() - _gr0; continue; }
                    if (!getenv("IN2_NO_GPU_NORM")) {
                        if (!wubu_vk_rmsnorm(gated_scratch + (size_t)t * d, an, d, eps, xn + (size_t)t * d, 1)) { free(tmp3); free(gated_scratch); in2_stinky_die("sliding:qkv_norms_slot0", il); }
                    } else in2_rmsnorm(gated_scratch + (size_t)t * d, an, d, eps, xn + (size_t)t * d);
                    if (omp_get_thread_num() == 0) g_q_rms += in2_now() - _gr0;
                    continue;
                }
                for (int s2 = 0; s2 < 3; ++s2) memcpy(tmp3 + (size_t)s2 * d, gated_scratch + ((size_t)s2 * n_tok + t) * d, sizeof(float) * (size_t) d);
                if (!getenv("IN2_NO_GPU_NORM")) {
                    if (!wubu_vk_rmsnorm(tmp3, an, d, eps, tmp3, 3)) { free(tmp3); free(gated_scratch); in2_stinky_die("sliding:qkv_norms_batch", il); }
                } else for (int s2 = 0; s2 < 3; ++s2) in2_rmsnorm(tmp3 + (size_t)s2 * d, an, d, eps, tmp3 + (size_t)s2 * d);
                if (omp_get_thread_num() == 0) g_q_rms += in2_now() - _gr0;
                memcpy(xn  + (size_t)t * d, tmp3,             sizeof(float) * (size_t) d);
                memcpy(xkk + (size_t)t * d, tmp3 + (size_t)d, sizeof(float) * (size_t) d);
                memcpy(xvv + (size_t)t * d, tmp3 + (size_t)2 * d, sizeof(float) * (size_t) d);
            }
            free(tmp3);
        }
        free(gated_scratch);
        if (g_k && il == cfg->loop_core_start) {
            static int _vg = 0;
            char _p[512];
            snprintf(_p, sizeof _p, "%s/gate_k_v%d.bin", getenv("IN2_DUMP_MSG2"), _vg++);
            FILE *_f = fopen(_p, "wb");
            if (_f) { fwrite(g_k, sizeof(float), (size_t)n_tok * d, _f); fclose(_f); }
        }
        free(g_k);
    } else {
        /* no-msgs xn skip: CB no-msgs entry with relb+sinkbt in-graph needs no host xn (mirror of skip_xn) */
        {
            static int cb_on_nm = -1;
            if (cb_on_nm < 0) cb_on_nm = !getenv("IN2_NO_LAYER_CB");
            const int vvis_nm = g_visit;
            if (cb_on_nm && !getenv("IN2_NO_SKIP_XN") && n_tok == 1 && !pos && g_kv && g_kv2 && vvis_nm >= 0 && vvis_nm < 128) {
                in2_layer_cb_t *Enm = &g_layer_cb[vvis_nm];
                if (Enm->state == 1 && Enm->visit == vvis_nm && Enm->msgm == NULL && Enm->relb && Enm->sinkbt) skip_xn = 1;
            }
        }
        for (int t = 0; t < n_tok && !skip_xn; ++t) {
            in2_rmsnorm(mixh + (size_t)t * d, an, d, eps, xn + (size_t)t * d);
            memcpy(xkk + (size_t)t * d, xn + (size_t)t * d, sizeof(float) * d);
            memcpy(xvv + (size_t)t * d, xn + (size_t)t * d, sizeof(float) * d);
        }
    }

    if (omp_get_thread_num() == 0) g_q_norm += in2_now() - _qn0;
    const int vvis = g_visit;
    int rc = WUBU_INKLING2_OK;
    float *q = NULL, *k = NULL, *v = NULL, *kt = NULL, *vt = NULL;
    float *kraw = NULL, *vraw = NULL, *rs_all = NULL, *bias = NULL, *sink = NULL;
    float *attn_out = NULL, *alpha = NULL, *logits = NULL, *gate = NULL, *ao = NULL, *pc = NULL;
    float *gpuKs = NULL, *gpuVs = NULL;   /* GPU attn slice scratch (declared here: freed at fn end) */
    float *qcl = NULL, *kc = NULL, *vc = NULL;
    float *res = NULL;
    int cb_done = 0;
    const int g_wt_on = in2_wt_active(n_tok);
    {
        static int cb_on = -1;
        if (cb_on < 0) cb_on = !getenv("IN2_NO_LAYER_CB");   /* default ON since GPU-or-die era: A/B @128 4.20 vs 3.98 tok/s, subs 140079->93089 (was opt-in when direct path was mostly CPU) */
        const int vvis_cb = g_visit;
        const int kdim_cb = NKV * HD;
        const int qdim_cb2 = NH * HD;
        static unsigned long long cb_il_mask = ~0ULL;
        if (cb_il_mask == ~0ULL) { const char *_e = getenv("IN2_LAYER_CB_MASK"); const char *_i = getenv("IN2_LAYER_CB_IL"); if (_e) cb_il_mask = strtoull(_e, NULL, 0); else if (_i) cb_il_mask = 1ULL << (atoi(_i) & 63); }
        if (cb_on && ((cb_il_mask >> (il & 63)) & 1ULL) && n_tok == 1 && !pos && g_kv && g_kv2 && vvis_cb >= 0 && vvis_cb < 128) {
            in2_layer_cb_t *E = &g_layer_cb[vvis_cb];
            if (E->pend && E->visit != vvis_cb) in2_cb_refresh(E); /* slot reused: flush deferred refresh first (7j) */
            if (E->state == 0) E->state = in2_layer_cb_record(ctx, m, cfg, il, an, vvis_cb, pos0, msgs != NULL) ? 1 : 2;
            if (E->state == 1 && E->visit == vvis_cb && ((E->msgm != NULL) == (msgs != NULL))) {
                const int DREL2 = (3 * HD) / NH, EXT2 = cfg->swa_window;
                const float *rcl2 = in2_tensor_borrow(ctx, &L->rel_clip);
                const float *P2 = in2_tensor_borrow(ctx, &L->rel_bias);
                static float *rs2s, *sink2s, *bias2s; static size_t cap_rs, cap_bi, cap_sk; /* session scratch carved once (7g-h): zero token-path allocs */
                if ((size_t) NH * DREL2 > cap_rs) { free(rs2s); rs2s = (float *) calloc((size_t) NH * DREL2, sizeof(float)); cap_rs = (size_t) NH * DREL2; }
                if ((size_t) NH > cap_sk) { free(sink2s); sink2s = (float *) calloc((size_t) NH, sizeof(float)); cap_sk = (size_t) NH; }
                if ((size_t) NH * EXT2 > cap_bi) { free(bias2s); bias2s = (float *) calloc((size_t) NH * EXT2, sizeof(float)); cap_bi = (size_t) NH * EXT2; }
                float *rs2 = rs2s, *sink2 = sink2s, *bias2 = bias2s;
                int ok2 = E->relb ? 1 : (rcl2 && P2 && rs2 && sink2 && bias2);
                if (!E->relb && ok2 && (++g_mv_esc[0], in2_matvec_nt(ctx, &L->wrel, xn, 1, d, NH * DREL2, rs2) != WUBU_INKLING2_OK)) ok2 = 0;
                if (ok2 && !E->sinkbt && (++g_mv_esc[1], in2_matvec_nt(ctx, &L->sink, xn, 1, d, NH, sink2) != WUBU_INKLING2_OK)) ok2 = 0; /* sinkbt: in-graph bt */
                if (ok2) {
                    if (!E->relb) { /* relb: bias computed in-CB from xn0 (2026-12-09); sink host-filled below either way */
                        in2_l2_clip(rs2, rcl2, NH, DREL2, 8.0f);
                        in2_rel_bias_table(rs2, P2, NH, DREL2, EXT2, bias2);
                        memcpy(E->bib, bias2, sizeof(float) * (size_t)NH * EXT2);
                    }
                    if (!E->sinkbt) memcpy(E->sib, sink2, sizeof(float) * NH);
                    memcpy(E->hb, h, sizeof(float) * d);
                    if (E->msgm && msgs) memcpy(E->msgm, msgs, sizeof(float) * 4 * (size_t) d); /* wide msggate reads msgs rows in-CB (2026-12-09); n_tok==1 in this branch */
                    ((uint32_t *) E->gpb)[0] = (uint32_t) pos0;
                    ((uint32_t *) E->gpb)[1] = (uint32_t) EXT2;
                    res = g_wt_on ? in2_wt_slot(g_wt_res, vvis_cb, d) : (float *)calloc((size_t)d, sizeof(float));
                    { static double _last_poll = 0.0, _ms_host = 0.0; static long _nv = 0;
                      const double _ts = in2_now(); if (_last_poll) _ms_host += (_ts - _last_poll) * 1e3;
                      int chain3_visit = 0;
                      if (getenv("IN2_CB_CHAIN") && msgs && !g_moe_cb[vvis_cb].s9dead && in2_moe_cb_build(ctx, m, cfg, il, vvis_cb, n_blocks)
                          && in2_moe_cb_build3(ctx, m, cfg, il, vvis_cb, E, in2_wt_active(n_tok))) chain3_visit = 1;
                      int wt_cb_ok = 0;
                      if (g_wt_on && chain3_visit && res && E->g && E->state == 1) {
                          if (cfg->attn_res_block > 0 && il % cfg->attn_res_block == 0 && il > 0)
                              in2_wt_boundary(h, il / cfg->attn_res_block, d);
                          wt_cb_ok = wubu_vk_graph_submit_raw(E->g);
                      }
                      int pre_ok = 0;
                      if (chain3_visit && res && getenv("IN2_WHOLE_TOKEN") && in2_prelude_build(ctx, m, cfg, il, (cfg->attn_res_block > 0 && il % cfg->attn_res_block == 0) ? n_blocks - 1 : n_blocks, d, E))
                          pre_ok = wubu_vk_graph_submit_raw(E->prelude);
                      if (chain3_visit && res && (g_wt_on ? wt_cb_ok : (pre_ok ? wubu_vk_graph_submit_raw(E->g) : wubu_vk_graph_submit_io(E->g, mixh)))) {
                          const int slot2 = ((pos0 % EXT2) + EXT2) % EXT2;
                          float *krm = NULL, *vrm = NULL, *kcm = NULL, *vcm = NULL;
                          wubu_vk_graph_ring_maps(E->g, &krm, &vrm, &kcm, &vcm);
                          E->p_slot = slot2; E->p_pos = pos0; E->p_visit = vvis_cb; E->p_d = d; E->p_kdim = kdim_cb;
                          E->p_krm = krm; E->p_vrm = vrm; E->p_kcm = kcm; E->p_vcm = vcm; E->pend = 1;
                          cb_done = 2; /* submitted only; chain3 completes at step8 site */
                      } else if (res && getenv("IN2_CB_OVERLAP") && wubu_vk_graph_submit_io(E->g, mixh)) {
                          in2_cb_refresh(E); /* previous visit's pool refresh hides under this replay (7j) */
                          if (wubu_vk_graph_poll_io(E->g, res) == 1) {
                              const int slot2 = ((pos0 % EXT2) + EXT2) % EXT2;
                              float *krm = NULL, *vrm = NULL, *kcm = NULL, *vcm = NULL;
                              wubu_vk_graph_ring_maps(E->g, &krm, &vrm, &kcm, &vcm);
                              E->p_slot = slot2; E->p_pos = pos0; E->p_visit = vvis_cb; E->p_d = d; E->p_kdim = kdim_cb;
                              E->p_krm = krm; E->p_vrm = vrm; E->p_kcm = kcm; E->p_vcm = vcm; E->pend = 1;
                              ++g_visit; cb_done = 1;
                          } else { if (!g_wt_on) free(res); res = NULL; }
                      } else if (res && ((getenv("IN2_CB_DOORBELL") ? (wubu_vk_graph_submit_io(E->g, mixh) && wubu_vk_graph_poll_io(E->g, res) == 1) /* doorbell measured slower than fence replay 2026-12-09: PCIe flag spin vs driver poll; env opt-in */
                                          : (wubu_vk_graph_replay_io(E->g, mixh, res) == 1)))) {
                          _last_poll = in2_now();
                          if ((++_nv % 512) == 0 && getenv("IN2_CB_DIAG")) fprintf(stderr, "CBDIAG visits=%ld ms_to_ring=%.3f ms_host=%.3f rings_mid=%ld polls=%ld\n", _nv, wubu_vk_graph_ms_to_ring(E->g), _ms_host, wubu_vk_graph_rings_mid(E->g), wubu_vk_graph_polls(E->g));
                          { /* fallthrough to refresh below */ }
                        in2_cb_refresh(E); /* flush any deferred visit before inline refresh (7j) */
                        const int slot2 = ((pos0 % EXT2) + EXT2) % EXT2;
                        float *krm = NULL, *vrm = NULL, *kcm = NULL, *vcm = NULL;
                        wubu_vk_graph_ring_maps(E->g, &krm, &vrm, &kcm, &vcm);
                        {
                        if (krm && vrm) in2_kv_store_raw(g_kv, vvis_cb, krm + (size_t)slot2 * kdim_cb, vrm + (size_t)slot2 * kdim_cb);
                        if (kcm) in2_kv_store_post_k(g_kv, vvis_cb, pos0, kcm + (size_t)slot2 * kdim_cb);
                        if (vcm) in2_kv_store_post_v(g_kv, vvis_cb, pos0, vcm + (size_t)slot2 * kdim_cb);
                        if (E->ring) in2_kv_store_row_k(g_kv2, vvis_cb, E->ring + (size_t)(pos0 % 4) * d); }
                        ++g_visit;
                        cb_done = 1;
                      } else { if (!g_wt_on) free(res); res = NULL; }
                    }
                }
                /* carved scratch: not freed per visit (7g-h) */
            }
        }
    }
    if (!cb_done && skip_xn && !msgs) {   /* CB replay failed after no-msgs skip: late-fill xn/xkk/xvv */
        for (int t = 0; t < n_tok; ++t) {
            in2_rmsnorm(mixh + (size_t)t * d, an, d, eps, xn + (size_t)t * d);
            memcpy(xkk + (size_t)t * d, xn + (size_t)t * d, sizeof(float) * d);
            memcpy(xvv + (size_t)t * d, xn + (size_t)t * d, sizeof(float) * d);
        }
    }
    if (!cb_done && slot0only && msgs) {   /* CB replay failed after slot0-only phase A: complete slots 1/2 now */
        float *gtmp = (float *)malloc(sizeof(float) * (size_t) d);
        if (!gtmp) { free(xn); free(xkk); free(xvv); return WUBU_INKLING2_ERR_IO; }
        for (int s = skip_xn ? 0 : 1; s < 3; ++s) {
            const float *dw = in2_tensor_borrow(ctx, &L->loop_down[s]);
            const float *fw = in2_tensor_borrow(ctx, &L->loop_forget[s]);
            const float *gw = in2_tensor_borrow(ctx, &L->loop_gain[s]);
            if (dw && fw && gw) in2_message_gate(mixh, msgs + (size_t)s * d, dw, fw, gw, d, cfg->loop_gate_rank, eps, gtmp);
            else                memcpy(gtmp, mixh, sizeof(float) * (size_t) d);
            float *dst = (s == 0) ? xn : (s == 1) ? xkk : xvv;
            if (!getenv("IN2_NO_GPU_NORM")) { if (!wubu_vk_rmsnorm(gtmp, an, d, eps, dst, 1)) { free(gtmp); in2_stinky_die("sliding:qkv_norms_complete", il); } }
            else in2_rmsnorm(gtmp, an, d, eps, dst);
        }
        free(gtmp);
    }
    if (!cb_done) {
    /* 2. q: project, scale+clip per head. */
    const int qdim = NH * HD, kdim = NKV * HD;
    if (il == cfg->loop_core_start && getenv("IN2_DUMP_MSG2")) {
        /* one file per visit of the first core layer: visit 2 is loop pass 2 (the first pass with messages) */
        static int _v6 = 0;
        char _p[512];
        snprintf(_p, sizeof _p, "%s/il6_v%d.bin", getenv("IN2_DUMP_MSG2"), _v6++);
        FILE *_f = fopen(_p, "wb");
        if (_f) {
            fwrite(mixh, sizeof(float), (size_t)n_tok * d, _f);                 /* the 1-query depth mix */
            if (msgs) fwrite(msgs, sizeof(float), (size_t)n_tok * 4 * d, _f);   /* 4 role messages per token */
            fwrite(xn, sizeof(float), (size_t)n_tok * d, _f);                   /* gated+normed q input */
            fwrite(xkk, sizeof(float), (size_t)n_tok * d, _f);                  /* gated+normed k input */
            fwrite(xvv, sizeof(float), (size_t)n_tok * d, _f);                  /* gated+normed v input */
            fclose(_f);
        }
    }
    if (!g_kv && in2_kv_enabled()) {
        /* Real sizing. Sliding layers never look past EXT keys, so the ring holds EXT rows per visit:
         * 72 x 1024 x 1024 x 4 B x 2 = 604 MB, which is the honest cost of a 1024-token window on this model.
         * IN2_KV_POS lowers it for short-context work. */
        static in2_kv_t boot;
        const char *pz = getenv("IN2_KV_POS");
        const int ctx  = pz ? atoi(pz) : 2048; /* default raised 1024->2048 (2026-12-09): >1024 total
           positions crashed loud at fullseq attn; attn_win lane cap is 4096 keys. IN2_KV_POS overrides. */
        /* PER-VISIT CAPACITY. IN2_KV_TRACE puts full attention at visits 5,11,17,23,29,35,41,47 only - every other
         * visit is sliding and can never read past cfg->swa_window (1024 in this model). Allocating `ctx` rows for all
         * 72 visits, as this line used to, is what made a long context unaffordable: 72 x 1M x 1024 x 4 B x 2 = 603 GB
         * for a 1M context. Sized per visit the same context is 8 x 1M x 1024 x 8 B = 68.7 GB in f32, and the 64
         * sliding visits stay at 1024 rows forever (0.5 GB). The layer rule is the same one is_full_attn_layer uses,
         * restated here because the cache is built before the model is loaded. */
        const int swa = cfg->swa_window > 0 ? cfg->swa_window : 1024;
        const int rb  = cfg->attn_res_block > 1 ? cfg->attn_res_block : 6;
        int *rows = (int *)malloc(72 * sizeof(int));
        if (rows) {
            for (int v = 0; v < 72; ++v)
                rows[v] = (v < 48 && (v % rb) == (rb - 1)) ? ctx : (swa < ctx ? swa : ctx);
            if (in2_kv_init_pervisit(&boot, 72, kdim, swa, rows) == 0) {
                g_kv = &boot; g_kv_window = swa;
                g_streams[g_stream_cur].kv  = &boot;
                g_streams[g_stream_cur].base = 0;
                fprintf(stderr, "KV    ctx=%d rows/visit: %d full x %d + %d sliding x %d = %.1f MB\n",
                        ctx, 8, ctx, 64, swa, (double) in2_kv_bytes(&boot) / 1048576.0);
            }
            free(rows);
        }
    }
    if (!g_streams[g_stream_cur].kv2 && in2_kv_enabled()) {   /* per stream, not per process */
        /* The residual and MoE convs only ever need the last three rows, so this record is a 3-row window per
         * visit rather than a position ring: 72 x 3 x 2304 x 4 B x 2 = 4 MB, against 1.36 GB if it were sized
         * like the K/V cache. */
        in2_kv_t *boot2 = &g_boot2[g_stream_cur];
        if (in2_kv_init(boot2, 72, d, 3, 3) == 0) { g_kv2 = boot2; g_streams[g_stream_cur].kv2 = boot2; }
    }
    /* pinned for the whole layer: the store advances g_visit at the end, so attention must not re-read it or it
     * would attend to the next visit's empty rows */
    if (il == 6 && getenv("IN2_VTRACE")) fprintf(stderr, "VISIT il=6 vvis=%d pos0=%d ntok=%d\n", vvis, pos0, n_tok);
    if (il == 6) in2_pool_stats("visit");   /* per-visit allocator growth: names the phase, not the theory */
    qcl = in2_tensor_to_f32(ctx, &L->q_clip, NULL);
    q = (float *)calloc((size_t)n_tok * qdim, sizeof(float));
    if (!q) { if (DBG) fprintf(stderr, "[L%d] q alloc failed\n", il);
        free(an); free(xn); free(qcl); free(q); return WUBU_INKLING2_ERR_IO; }
    in2_region_tick(2); if (DBG) fprintf(stderr, "[L%d] step2 ok (qcl=%p)\n", il, (void*)qcl);
    const double _qm0 = in2_now();
    g_q_calls++;
    if (getenv("IN2_Q_DUMP")) { static int said;
        if (!said) { said = 1;
            fprintf(stderr, "Q_WQ ty=%d n_in=%d n_out=%d n_tok=%d il=%d thr=%d in_par=%d maxthr=%d\n",
                    L->wq.info ? (int) L->wq.info->ggml_type : -1,
                    d, qdim, n_tok, il, omp_get_thread_num(), omp_in_parallel(), omp_get_max_threads()); } }
    /* NTBENCH: does one n_tok=3 pass cost less than three n_tok=1 passes on the same weights? The dense path reads
     * every weight 2.99 times a token (2079 MB against 696 MB), so this is the measurement that decides whether batching
     * the three slots is worth a layer-loop refactor. Same tensor, same shapes, same kernel. */
    if (getenv("IN2_NTBENCH")) {
        static int _ntb_done;
        if (!_ntb_done) {
            _ntb_done = 1;
            const int _nt = 3;
            float *_x3 = malloc(sizeof(float) * (size_t) _nt * (size_t) d);
            float *_y1 = malloc(sizeof(float) * (size_t) qdim);
            float *_y3 = malloc(sizeof(float) * (size_t) _nt * (size_t) qdim);
            if (_x3 && _y1 && _y3) {
                for (size_t _i = 0; _i < (size_t) _nt * (size_t) d; ++_i)
                    _x3[_i] = (float) (((_i * 2654435761u) % 1000u) - 500) / 1000.0f;
                const double _a0 = in2_now();
                for (int _r = 0; _r < _nt; ++_r) in2_matvec_nt(ctx, &L->wq, _x3 + (size_t) _r * d, 1, d, qdim, _y1);
                const double _a1 = in2_now();
                in2_matvec_nt(ctx, &L->wq, _x3, _nt, d, qdim, _y3);
                const double _a2 = in2_now();
                double _er = 0.0;
                for (int _j = 0; _j < qdim; ++_j) {
                    const double _dv = fabs((double) _y3[(size_t) (_nt - 1) * qdim + _j] - (double) _y1[_j]);
                    if (_dv > _er) _er = _dv;
                }
                fprintf(stderr, "NTBENCH three nt=1: %.1f us   one nt=3: %.1f us   speedup %.2fx   max|d| last row %.3e\n",
                        (_a1 - _a0) * 1e6, (_a2 - _a1) * 1e6, (_a1 - _a0) / (_a2 - _a1), _er);
            }
            free(_x3); free(_y1); free(_y3);
        }
    }

    /* wq joins the wk/wv defer span below (collect after wv): q's clip is deferred to the k point and
     * no production reader touches q in between -- only IN2_DUMP_Q_PRE does, hence the guard. */
    const int _dzq = (n_tok <= 8 && !getenv("IN2_DUMP_Q_PRE")) ? wubu_vk_bt_defer_begin() : 0;
    if ((++g_mv_esc[2], in2_matvec_nt(ctx, &L->wq, xn, n_tok, d, qdim, q)) != WUBU_INKLING2_OK) {
        if (_dzq) wubu_vk_bt_defer_collect();
        free(an); free(xn); free(qcl); free(q); return WUBU_INKLING2_ERR_IO;
    }
    if (omp_get_thread_num() == 0) g_q_mm += in2_now() - _qm0;
    /* Before the scale+clip, on request. The reference records its q seam at some point around here and the
     * post-clip dump cannot say WHICH: the two candidate vectors have similar norms (32.61 vs 32.62), so a
     * mismatch of 1.6% looks identical to a mispaired seam. Writing both lets the seam be validated instead of
     * assumed -- if the pre-clip vector is the one that matches, every divergence measured post-clip is suspect. */
    if (il == (getenv("IN2_DUMP_QLAYER") ? atoi(getenv("IN2_DUMP_QLAYER")) : 1) && getenv("IN2_DUMP_Q_PRE")) {
        FILE *pf = fopen(getenv("IN2_DUMP_Q_PRE"), "wb");
        if (pf) { fwrite(q, sizeof(float), (size_t)n_tok * qdim, pf); fclose(pf); }
    }
    /* q clip MERGED with k clip at the k point below (one submit instead of two; same thr/scale
     * semantics: concat [q(NH*HD, qcl), k(NKV*HD, scale=1)] -> l2clip(NH+NKV) -> scatter back).
     * The post-clip diagnostics (QCMP probe, QDIR/DUMP_Q dumps) relocated to after that clip. */

    TKPH(1);
    /* 3. k, v: project, static short conv, then bare L2 clip (k) / unweighted rms (v). */
    /* Wk/Wv used to be materialised here as full float matrices and then never read - the projections call
     * in2_matvec_nt on the tensors directly. At 1024x2304 that is 9.4 MB x 2 per layer visit, ~750 MB of dead
     * memcpy per decode token (and, since neither was in the free list, a leak of the same size). */
    kc = in2_tensor_to_f32(ctx, &L->k_conv, NULL);
    vc = in2_tensor_to_f32(ctx, &L->v_conv, NULL);
    kraw = (float *)calloc((size_t)n_tok * kdim, sizeof(float));
    vraw = (float *)calloc((size_t)n_tok * kdim, sizeof(float));
    kt = (float *)calloc((size_t)n_tok * kdim, sizeof(float));
    vt = (float *)calloc((size_t)n_tok * kdim, sizeof(float));
    k = (float *)calloc((size_t)n_tok * kdim, sizeof(float));
    v = (float *)calloc((size_t)n_tok * kdim, sizeof(float));
    if (!kc || !vc || !kraw || !vraw || !kt || !vt || !k || !v) rc = WUBU_INKLING2_ERR_IO;
    extern double in2_wall_now(void);
    const double _kp0 = in2_wall_now();
    if (rc == WUBU_INKLING2_OK) {
        { const int _dz = !_dzq && (n_tok <= 8) ? wubu_vk_bt_defer_begin() : 0;   /* one submission wq+wk+wv (M2 span) */
          if ((++g_mv_esc[3], in2_matvec_nt(ctx, &L->wk, xkk, n_tok, d, kdim, kraw)) != WUBU_INKLING2_OK) rc = WUBU_INKLING2_ERR_IO;
          else if ((++g_mv_esc[3], in2_matvec_nt(ctx, &L->wv, xvv, n_tok, d, kdim, vraw)) != WUBU_INKLING2_OK) rc = WUBU_INKLING2_ERR_IO;
          if ((_dz || _dzq) && rc == WUBU_INKLING2_OK) wubu_vk_bt_defer_collect();   /* also closes _dzq's span */
          else if (_dzq) wubu_vk_bt_defer_collect(); }   /* error: reset defer state, never leak the span */
    }
    in2_kvproj_sec += in2_wall_now() - _kp0;
    const double _kc0 = in2_wall_now();
    if (rc == WUBU_INKLING2_OK) {
        if (g_kv) {
            /* Cache mode: conv each row against the cached raw neighbours and push the raw row immediately, so
             * the next row in this same batch sees it. The batch conv cannot do this - it only knows the rows it
             * was handed, so a single new position would pad the first taps with zeros. */
            for (int t = 0; t < n_tok; ++t) {
                in2_kv_conv_row2(in2_kv_hist_k(g_kv, vvis, 3), kraw + (size_t)t * kdim, kc, kt + (size_t)t * kdim,
                                   in2_kv_hist_v(g_kv, vvis, 3), vraw + (size_t)t * kdim, vc, vt + (size_t)t * kdim, kdim, 4);
                in2_kv_store_raw(g_kv, vvis, kraw + (size_t)t * kdim, vraw + (size_t)t * kdim);
            }
        } else {
            in2_shortconv(kraw, n_tok, kdim, kc, 4, kt);
        }
        if (il == 1 && getenv("IN2_DUMP_KV")) {
            /* kraw then post-conv k, so the conv formula can be checked in isolation from the matvec */
            FILE *kf = fopen(getenv("IN2_DUMP_KV"), "wb");
            if (kf) {
                fwrite(kraw, sizeof(float), (size_t)n_tok * kdim, kf);
                fwrite(kt,   sizeof(float), (size_t)n_tok * kdim, kf);
                fwrite(kc,   sizeof(float), 4 * (size_t)kdim, kf);
                fclose(kf);
            }
        }
        if (!g_kv) in2_shortconv(vraw, n_tok, kdim, vc, 4, vt);
        if (il == 1 && getenv("IN2_DUMP_V")) {
            FILE *vf = fopen(getenv("IN2_DUMP_V"), "wb");
            if (vf) { fwrite(vraw, sizeof(float), (size_t)n_tok*kdim, vf);
                      fwrite(vt,   sizeof(float), (size_t)n_tok*kdim, vf);
                      fwrite(vc,   sizeof(float), 4*(size_t)kdim, vf);
                      fclose(vf); }
        }
        for (int t = 0; t < n_tok; ++t) {
            memcpy(k + (size_t)t * kdim, kt + (size_t)t * kdim, sizeof(float) * kdim);
            {   /* merged q+k clip (see q point above): one submit; escape falls back to the pair */
                static __thread float *_mcat = NULL, *_mscale = NULL; static __thread int _mcap = 0;
                const int tot_h = NH + NKV;
                if (!getenv("IN2_NO_GPU_CLIP") && tot_h <= 64 && qcl) {
                    const int need = tot_h * HD;
                    if (need > _mcap) { free(_mcat); free(_mscale); _mcat = (float *)malloc(sizeof(float)*(size_t)need); _mscale = (float *)malloc(sizeof(float)*(size_t)need); _mcap = (_mcat && _mscale) ? need : 0; }
                    if (_mcat && _mscale) {
                        float *qr = q + (size_t)t * qdim, *kr = k + (size_t)t * kdim;
                        memcpy(_mcat, qr, sizeof(float)*(size_t)NH*HD);
                        memcpy(_mcat + NH*HD, kr, sizeof(float)*(size_t)NKV*HD);
                        memcpy(_mscale, qcl, sizeof(float)*(size_t)NH*HD);
                        for (int u = NH*HD; u < need; ++u) _mscale[u] = 1.0f;
                        if (!wubu_vk_l2clip(_mcat, _mscale, tot_h, HD, 22.6274166f, 1, _mcat)) in2_stinky_die("sliding:qk_clip_merged", il);
                        memcpy(qr, _mcat, sizeof(float)*(size_t)NH*HD);
                        memcpy(kr, _mcat + NH*HD, sizeof(float)*(size_t)NKV*HD);
                    } else { in2_l2_clip(q + (size_t)t * qdim, qcl, NH, HD, 22.6274166f); in2_l2_clip(k + (size_t)t * kdim, NULL, NKV, HD, 22.6274166f); }
                } else { in2_l2_clip(q + (size_t)t * qdim, qcl, NH, HD, 22.6274166f); in2_l2_clip(k + (size_t)t * kdim, NULL, NKV, HD, 22.6274166f); }
            }
            if (g_kv) {
                const int gp = g_kv_pos + t, vis = vvis;
                in2_kv_store_post_k(g_kv, vis, gp, k + (size_t)t * kdim);
            }
            memcpy(v + (size_t)t * kdim, vt + (size_t)t * kdim, sizeof(float) * kdim);
            float *row = v + (size_t)t * kdim;
            /* Batched KV-head norms: ONE rmsnorm submit for all NKV head rows (was NKV). */
            if (!getenv("IN2_NO_GPU_NORM")) {
                if (!wubu_vk_rmsnorm(row, NULL, HD, eps, row, NKV)) in2_stinky_die("sliding:kv_head_norms", il);
            } else for (int hh = 0; hh < NKV; ++hh) in2_rmsnorm_unweighted(row + hh * HD, HD, eps, row + hh * HD);
            if (g_kv) {
                in2_kv_store_post_v(g_kv, vvis, g_kv_pos + t, row);
            }
        }
        /* (relocated post-q-clip diagnostics: merged clip above keeps them post-clip) */
    if (omp_get_thread_num() == 0 && getenv("IN2_KV_HIER_QCMP")) {   /* G16 probe: hand the shadow this visit's last-token query */
        in2_kv_hier_set_query(q + (size_t) (n_tok - 1) * (size_t) qdim, qdim, HD, NH, vvis);
    }
    /* The layer used to be hardcoded to 1, which made the q seam unmeasurable at the one layer that matters:
     * layer 0 is where the layer-wise comparison says the 1% gap is born. IN2_DUMP_QLAYER picks it; the
     * default stays 1 so every recorded run keeps meaning what it meant. */
    /* IN2_DUMP_QDIR=<dir>: post-clip q per (layer, visit), appended across calls, in the oracle's own vocabulary
     * (`blk.<V>.q`, shape [tokens, heads, head_dim]). IN2_DUMP_Q above overwrites a single file, so it only ever
     * kept the last forward -- unusable for a per-pass, per-token comparison, which is exactly what the layer-6
     * decode question needs. */
    if (getenv("IN2_DUMP_QDIR")) {
        char pq[600];
        snprintf(pq, sizeof pq, "%s/blk.%d.v%d.q.bin", getenv("IN2_DUMP_QDIR"), il, vvis);
        FILE *qf = fopen(pq, "ab");
        if (qf) { fwrite(q, sizeof(float), (size_t)n_tok * qdim, qf); fclose(qf); }
    }
    if (il == (getenv("IN2_DUMP_QLAYER") ? atoi(getenv("IN2_DUMP_QLAYER")) : 1) && getenv("IN2_DUMP_Q")) {
        FILE *qf = fopen(getenv("IN2_DUMP_Q"), "wb");
        if (qf) {
            fwrite(xn, sizeof(float), (size_t)n_tok * d, qf);        /* attn-normed input */
            fwrite(q,  sizeof(float), (size_t)n_tok * qdim, qf);     /* post-clip q */
            fclose(qf);
        }
    }
        /* IN2_DUMP_QDIR also receives k and v (post-clip / post-rms, the oracle's `blk.<V>.k` and `.v`). The point of
         * dumping them: q matched the reference to 2.4e-07 on the very rows where the layer's output is wrong, so the
         * divergence is k, v, attention or ffn -- and k/v are the pair computed by two different code paths depending
         * on whether the cache is on (row-by-row shortconv with a per-visit history vs one whole-block conv). */
        if (getenv("IN2_DUMP_QDIR")) {
            char pk[600];
            snprintf(pk, sizeof pk, "%s/blk.%d.v%d.k.bin", getenv("IN2_DUMP_QDIR"), il, vvis);
            FILE *kf = fopen(pk, "ab");
            if (kf) { fwrite(k, sizeof(float), (size_t)n_tok * kdim, kf); fclose(kf); }
            snprintf(pk, sizeof pk, "%s/blk.%d.v%d.v.bin", getenv("IN2_DUMP_QDIR"), il, vvis);
            FILE *vf = fopen(pk, "ab");
            if (vf) { fwrite(v, sizeof(float), (size_t)n_tok * kdim, vf); fclose(vf); }
        }
        if (g_kv && getenv("IN2_KV_VERIFY")) {
            /* read back what was just stored and compare with the live rows: this is an index test, not a numerics
             * test - the cache is written from these same bytes, so anything nonzero here means the slot mapping
             * or the visit identity is wrong, which is the failure a later read path would silently inherit. */
            float worst = 0.0f;
            for (int t = 0; t < n_tok; ++t) {
                const float *ck = in2_kv_k(g_kv, vvis, g_kv_pos + t);
                const float *cv = in2_kv_v(g_kv, vvis, g_kv_pos + t);
                if (!ck || !cv) { worst = 1e30f; break; }
                for (int e = 0; e < kdim; ++e) {
                    float e1 = fabsf(ck[e] - k[(size_t)t * kdim + e]);
                    float e2 = fabsf(cv[e] - v[(size_t)t * kdim + e]);
                    if (e1 > worst) worst = e1;
                    if (e2 > worst) worst = e2;
                }
            }
            if (worst > 1e-6f) fprintf(stderr, "KV STORE MISMATCH L%d visit=%d worst=%.3e\n", il, vvis, worst);
            else if (il == 0 && n_tok > 0) fprintf(stderr, "KV store ok L%d visit=%d n_tok=%d worst=%.3e\n", il, vvis, n_tok, worst);
        }
        if (g_kv) {
            if (g_kv->n_stored < g_kv_pos + n_tok) g_kv->n_stored = g_kv_pos + n_tok;
            ++g_visit;
        }
    }

    in2_kvconv_sec += in2_wall_now() - _kc0;
    TKPH(2);
    /* 4. relative bias table from the normed input, plus sinks. */
    /* Borrow, do not copy: in2_tensor_to_f32 returns a copy the caller owns, so this pair memcpy'd on every layer
     * visit even on a cache hit. Both callees take const, and the borrow's own comment puts the waste at ~448 MB per
     * decode token when the same mistake was made on the big matrices. */
    const float *rcl = in2_tensor_borrow(ctx, &L->rel_clip);
    const float *P = in2_tensor_borrow(ctx, &L->rel_bias);
    /* The relative-projection width is 3*head_dim (the tensor is stored [d, 3*head_dim]), so DREL is
     * 3*HD/NH. The old constant 16 produced NH*16, which equals 3*head_dim ONLY on the real model
     * (24*16 = 384 = 3*128). The authored model stores 48 against 64, so the call read 1024 floats past the
     * end of a 3072-float buffer: garbage, every hidden value non-finite, then the router crash. Deriving the
     * width keeps both models exact instead of one lucky. */
    const int RELW = 3 * HD;
    const int DREL = (NH > 0 && RELW >= NH) ? RELW / NH : 16;
    const int EXT = cfg->swa_window;
    /* Relative-position vectors are kept for every token instead of being recomputed inside the query loop:
     * the old code called this same projection once in the pre-pass and AGAIN for each query, n_tok times over,
     * on weights that do not depend on the query. */
    if (DREL * NH != RELW)
        fprintf(stderr, "[L%d] relative width %d does not split evenly over %d heads (DREL=%d)\n", il, RELW, NH, DREL);
    rs_all = (float *)calloc((size_t)n_tok * NH * DREL, sizeof(float));
    bias = (float *)calloc((size_t)NH * EXT, sizeof(float));
    sink = (float *)calloc((size_t)n_tok * NH, sizeof(float));
    if (rcl && P && rs_all && bias && sink && rc == WUBU_INKLING2_OK) {
        { const int _dz = (n_tok <= 8) ? wubu_vk_bt_defer_begin() : 0;
          if ((++g_mv_esc[4], in2_matvec_nt(ctx, &L->wrel, xn, n_tok, d, NH * DREL, rs_all)) != WUBU_INKLING2_OK) rc = WUBU_INKLING2_ERR_IO;
          else if ((++g_mv_esc[5], in2_matvec_nt(ctx, &L->sink, xn, n_tok, d, NH, sink)) != WUBU_INKLING2_OK) rc = WUBU_INKLING2_ERR_IO;
          if (_dz && rc == WUBU_INKLING2_OK) wubu_vk_bt_defer_collect(); }
        for (int t = 0; t < n_tok; ++t) in2_l2_clip(rs_all + (size_t)t * NH * DREL, rcl, NH, DREL, 8.0f);
    } else { rc = WUBU_INKLING2_ERR_IO; if (DBG) fprintf(stderr, "[L%d] rel/sink failed rcl=%p P=%p\n", il, (void*)rcl, (void*)P); }

/* Ordered scan of layer-0's non-matvec intermediates. MVNAN proved the matrix products are finite in and finite
 * out up to blk.1, so the NaN is produced by one of these buffers; the FIRST tag to report bad elements is the
 * operation responsible, in execution order. */
#define IN2_NAST(tag, ptr, n) do {                                                   \
    if (getenv("IN2_NANSTEP") && (ptr)) {                                            \
        int64_t _b = 0, _f = -1;                                                     \
        for (int64_t _i = 0; _i < (int64_t)(n); ++_i)                                \
            if (!isfinite((ptr)[_i])) { if (_f < 0) _f = _i; ++_b; }                 \
        if (_b) fprintf(stderr, "NANSTEP %-10s bad=%lld first=%lld\n", (tag),         \
                        (long long)_b, (long long)_f);                               \
    } } while (0)
    in2_region_tick(4); if (DBG) fprintf(stderr, "[L%d] step4 rc=%d\n", il, rc);
    IN2_NAST("rs_all", rs_all, (int64_t)n_tok * NH * DREL);
    IN2_NAST("sink",   sink,   (int64_t)n_tok * NH);

    TKPH(3);
    /* 5. attention per head. The bias table is token-dependent, so it is recomputed per token; the
     *    loop below therefore walks queries and rebuilds only the distances it needs. */
    attn_out = (float *)calloc((size_t)n_tok * qdim, sizeof(float));
    if (g_kv && EXT > 0) { gpuKs = (float *)malloc(sizeof(float) * (size_t) EXT * (size_t) kdim); gpuVs = (float *)malloc(sizeof(float) * (size_t) EXT * (size_t) kdim); }
    /* sized for the visible window, not the batch: with a cache n_key = min(pos0+t+1, EXT) and a 1-token step at
     * pos0 = 3 writes four entries into a one-element buffer (that is the silent death on step 1). */
    /* One slice per thread: the head loop is parallel now (heads write disjoint attn_out slices), so the logits/alpha
     * workspaces can no longer be shared. Capacity is unchanged -- only multiplied by the thread count. */
    const int nthreads_attn = omp_get_max_threads();
    /* Sized by the WINDOW, not by the position. The key loop reads at most EXT keys (j0 clamps to gp+1-EXT), so
     * allocating n_tok + pos0 + 1 grew this scratch linearly with context and re-touched a bigger block every token.
     * Freed each visit, but glibc keeps the arena: measured 4.5 MB/token of RssAnon growth, dozens of 64 MB arena
     * chunks, heading for OOM a few thousand tokens in. The window is the real bound. */
    const size_t key_cap = ((size_t)(EXT > 0 ? EXT : (_maxp + 1)) + (size_t)n_tok + 1u);
    float *lg_all, *al_all;   /* aliases so the parallel body can shadow 'logits'/'alpha' with its own slice */
    alpha = (float *)calloc(key_cap * (size_t)nthreads_attn, sizeof(float));
    logits = (float *)calloc(key_cap * (size_t)nthreads_attn, sizeof(float));
    lg_all = logits; al_all = alpha;
    if (attn_out && alpha && logits && rc == WUBU_INKLING2_OK) {
        if (g_ap_on < 0) {
            g_ap_on = getenv("IN2_ATTN_PARTS") ? 1 : 0;
            if (g_ap_on && !g_ap_armed) { g_ap_armed = 1; atexit(in2_ap_report); }
        }
        for (int t = 0; t < n_tok; ++t) {
            const int kvh_stride = NH / NKV;
            /* bias table from the already-clipped per-token relative vector */
            in2_rel_bias_table(rs_all + (size_t)t * NH * DREL, P, NH, DREL, EXT, bias);
            if (t == n_tok - 1 && omp_get_thread_num() == 0 && getenv("IN2_KV_HIER_QCMP")) {
                extern void in2_kv_hier_set_bias(const float *, int, int, int);
                in2_kv_hier_set_bias(bias, NH, EXT, vvis);
            }
            IN2_NAST("bias", bias, (int64_t)NH * EXT);
            /* GPU-or-die attention (user order): wubu_vk_attn_win implements exactly this block's semantics
             * (window slice, dist bias, sink softmax; gate test_vk_attn PASS relRMS ~3e-7). Cache rows are
             * gathered into a contiguous slice (ring wrap-safe); local arrays are already contiguous. */
            if (!getenv("IN2_NO_GPU_ATTN")) {
                const int gp = POS(t);
                const int j0 = (gp + 1 > EXT) ? (gp + 1 - EXT) : 0;
                const int jlo = j0 > in2_stream_base() ? j0 : in2_stream_base();
                const int nkey = gp - jlo + 1;
                const float *Kp = NULL, *Vp = NULL;
                if (g_kv && gpuKs && gpuVs && nkey > 0 && nkey <= EXT) {
                    int okrows = 1;
                    for (int j = jlo; j <= gp; ++j) {
                        const float *kr = in2_kv_k(g_kv, vvis, j), *vr = in2_kv_v(g_kv, vvis, j);
                        if (!kr || !vr) { okrows = 0; break; }
                        memcpy(gpuKs + (size_t)(j - jlo) * (size_t) kdim, kr, sizeof(float) * (size_t) kdim);
                        memcpy(gpuVs + (size_t)(j - jlo) * (size_t) kdim, vr, sizeof(float) * (size_t) kdim);
                    }
                    if (okrows) { Kp = gpuKs; Vp = gpuVs; }
                } else if (!g_kv && nkey > 0) {
                    Kp = k + (size_t)(jlo - pos0) * (size_t) kdim;
                    Vp = v + (size_t)(jlo - pos0) * (size_t) kdim;
                }
                if (Kp && wubu_vk_attn_win(q + (size_t)t * qdim, Kp, Vp, bias, sink + (size_t)t * NH, NH, HD, kdim, nkey, NH / NKV, gp, jlo, EXT, attn_out + (size_t)t * qdim)) continue;
                in2_stinky_die("sliding:attn_win", il);
            }
            /* Heads are independent: each writes attn_out[t][hh], reads only the bias/sink tables and the KV. Parallel
             * over heads therefore changes no arithmetic -- every head computes exactly what it computed serially --
             * which is why the reference ids stay identical rather than merely close. The head loop was the remaining
             * single-threaded region in the forward; at 192 tokens of context the attention core was 20 % of the wall
             * and all of it ran on one core. */
            #pragma omp parallel for schedule(static)
            for (int hh = 0; hh < NH; ++hh) {
                float *logits = lg_all + (size_t)omp_get_thread_num() * key_cap;
                float *alpha  = al_all + (size_t)omp_get_thread_num() * key_cap;
                double _a0 = 0.0, _a1 = 0.0;
                if (g_ap_on) _a0 = omp_get_wtime();
                const int kvh = hh / kvh_stride;
                /* Positions are addressed globally so the same loop serves a full recompute (pos0 = 0, every key
                 * local) and an incremental step (pos0 = already-cached prefix, keys read from the cache). With no
                 * cache attached the lookup is the local array and the arithmetic is bit-identical to before. */
                const int gp = POS(t);
                if (il == 6 && getenv("IN2_KROW") && t == 0 && hh == 0) {
                    const float *sk = g_kv ? in2_kv_k(g_kv, vvis, 0) : k;
                    const float *sv = g_kv ? in2_kv_v(g_kv, vvis, 0) : v;
                    fprintf(stderr, "ATT row0 mode=%s pos0=%d nkey=%d k=[%.8g %.8g] v=[%.8g %.8g]\n",
                            g_kv ? "cache" : "local", pos0, gp + 1,
                            sk ? sk[0] : 0.f, sk ? sk[1] : 0.f, sv ? sv[0] : 0.f, sv ? sv[1] : 0.f);
                }
                /* 1/sqrt(HD) was recomputed per (head, key): 9216 sqrt+div per token at 384 keys. Loop-invariant. */
                const float inv_sqrt_hd = 1.0f / sqrtf((float)HD);
                const int j0 = (gp + 1 > EXT) ? (gp + 1 - EXT) : 0;
                int n_key = 0;
                const int jlo = j0 > in2_stream_base() ? j0 : in2_stream_base();
                for (int j = jlo; j <= gp; ++j) {
                    const int dist = gp - j;
                    const float *qa = q + (size_t)t * qdim + hh * HD;
                    const float *kb;
                    if (g_kv) {
                        kb = in2_kv_k_head(g_kv, vvis, j, kvh * HD, HD);
                        if (!kb) continue;
                    } else {
                        kb = k + (size_t)(j - pos0) * kdim + kvh * HD;
                    }
                    logits[n_key] = in2_attn_dot(qa, kb, HD) * inv_sqrt_hd + bias[hh * EXT + dist];
                    ++n_key;
                }
                if (g_ap_on) { _a1 = omp_get_wtime(); 
                    #pragma omp atomic
                    g_ap[0] += _a1 - _a0; _a0 = _a1; }
                in2_softmax_sink(logits, n_key, sink[(size_t)t * NH + hh], alpha);
                if (g_ap_on) { _a1 = omp_get_wtime(); 
                    #pragma omp atomic
                    g_ap[1] += _a1 - _a0; _a0 = _a1; }
                /* Layer index in the tag this time: a scan that prints only failures cannot say where the first
                 * one is, which is exactly how the previous NANSTEP line got misread as layer 0. */
                if (getenv("IN2_ATTNTRACE")) {
                    long bl = 0, ba = 0; float lmx = -1e30f;
                    for (int j = 0; j < n_key; ++j) { if (!isfinite(logits[j])) ++bl; if (logits[j] > lmx) lmx = logits[j]; }
                    for (int j = 0; j < n_key; ++j) if (!isfinite(alpha[j])) ++ba;
                    if (bl || ba) fprintf(stderr, "ATTNTRACE il=%d t=%d h=%d n_key=%d bad_logits=%ld bad_alpha=%ld maxlogit=%g\n",
                                          il, t, hh, n_key, bl, ba, (double)lmx);
                }
                float *o = attn_out + (size_t)t * qdim + hh * HD;
                for (int j = 0; j < n_key; ++j) {
                    const float a = alpha[j];
                    const float *vb;
                    if (g_kv) {
                        vb = in2_kv_v_head(g_kv, vvis, j0 + j, kvh * HD, HD);
                        if (!vb) continue;
                    } else {
                        vb = v + (size_t)(j0 + j - pos0) * kdim + kvh * HD;
                    }
                    in2_attn_accum(o, vb, a, HD);
                }
                if (g_ap_on) g_ap[2] += omp_get_wtime() - _a0;
            }
        }
        if (getenv("IN2_ATTNTRACE")) {
            long bad = 0;
            for (int64_t i = 0; i < (int64_t)n_tok * qdim; ++i) if (!isfinite(attn_out[i])) ++bad;
            if (bad) fprintf(stderr, "ATTNTRACE il=%d attn_out bad=%ld of %lld\n", il, bad, (long long)n_tok * qdim);
        }
    } else { rc = WUBU_INKLING2_ERR_IO; in2_region_tick(5); if (DBG) fprintf(stderr, "[L%d] step5 failed attn_out=%p alpha=%p logits=%p\n", il, (void*)attn_out, (void*)alpha, (void*)logits); }
    if (DBG) fprintf(stderr, "[L%d] step5 rc=%d\n", il, rc);
    if (il == 1 && getenv("IN2_DUMP_ATTN")) {
        FILE *af = fopen(getenv("IN2_DUMP_ATTN"), "wb");
        if (af) {
            fwrite(sink, sizeof(float), (size_t)n_tok * NH, af);
            for (int hh2 = 0; hh2 < NH; ++hh2) fwrite(&bias[hh2 * EXT], sizeof(float), 1, af);
            fwrite(attn_out, sizeof(float), (size_t)n_tok * qdim, af);
            fclose(af);
        }
    }

    TKPH(4);
    /* 6. gated output projection into its own buffer: h still holds the layer input, which the
     *    residual needs. sigmoid(attn_gate(xn)) * attn_out, then attn_output. */
    gate = (float *)calloc((size_t)n_tok * qdim, sizeof(float));
    ao = (float *)calloc((size_t)n_tok * d, sizeof(float));
    if (gate && ao && rc == WUBU_INKLING2_OK) {
        /* gated output projection: batch the gate across positions, apply sigmoid*attn_out elementwise, then batch
         * attn_output over the gated buffer. attn_output is (qdim, d), so out[o] = sum_u W[o*qdim+u] * gate[u]. */
        if (in2_matvec_nt(ctx, &L->wgate, xn, n_tok, d, qdim, gate) != WUBU_INKLING2_OK) rc = WUBU_INKLING2_ERR_IO;
        else {
            for (int t = 0; t < n_tok; ++t)
                for (int i = 0; i < qdim; ++i) {
                    const float gv = 1.0f / (1.0f + expf(-gate[(size_t)t * qdim + i]));
                    gate[(size_t)t * qdim + i] = attn_out[(size_t)t * qdim + i] * gv;
                }
            /* IN2_DUMP_QDIR: `gate` is now the oracle's `attn_gated` (raw attention output times sigmoid(gate)),
             * dumped before the output projection so it matches seam for seam. q, k and v were already exact here
             * on the decode rows that fail, which puts the error inside attention itself or in this gate. */
            if (getenv("IN2_DUMP_QDIR")) {
                char pg[600];
                snprintf(pg, sizeof pg, "%s/blk.%d.v%d.attn_gated.bin", getenv("IN2_DUMP_QDIR"), il, vvis);
                FILE *gf = fopen(pg, "ab");
                if (gf) { fwrite(gate, sizeof(float), (size_t)n_tok * qdim, gf); fclose(gf); }
            }
            if (in2_matvec_nt(ctx, &L->wo, gate, n_tok, qdim, d, ao) != WUBU_INKLING2_OK) rc = WUBU_INKLING2_ERR_IO;
        }
    } else { rc = WUBU_INKLING2_ERR_IO; in2_region_tick(6); if (DBG) fprintf(stderr, "[L%d] step6 failed gate=%p ao=%p\n", il, (void*)gate, (void*)ao); }
    if (DBG) fprintf(stderr, "[L%d] step6 rc=%d\n", il, rc);

    if (getenv("IN2_DUMPX")) {
        static int _visits[64];
        const int _visit = (il >= 0 && il < 64) ? _visits[il]++ : 0;
        /* Layer-scoped: this site is inside the per-layer function, so an unscoped fixed path
         * silently keeps the LAST layer's buffers (the instrument lied once already). */
        const char *_dl = getenv("IN2_DUMPX_L");
        const int _want = _dl ? atoi(_dl) : -1;
        if (_want < 0 || _want == il) {
            char p[512];
            #define IN2_DX(NAME, PTR, N) do {                                       \
                snprintf(p, sizeof p, "%s/d_%s_l%d_v%d.bin", in2_dumpdir(), (NAME), il, _visit); \
                FILE *_f = fopen(p, "wb");                                          \
                if (_f) { fwrite((PTR), sizeof(float), (size_t)(N), _f); fclose(_f); } \
            } while (0)
            IN2_DX("xn", xn, n_tok * d);
            IN2_DX("q", q, n_tok * qdim);
            IN2_DX("k", k, n_tok * kdim);
            IN2_DX("v", v, n_tok * kdim);
            IN2_DX("attn", attn_out, n_tok * qdim);
            IN2_DX("ao", ao, n_tok * d);
            IN2_DX("gate", gate, n_tok * qdim);
            IN2_DX("bias", bias, NH * EXT);
            IN2_DX("rs", rs_all, n_tok * NH * DREL);
            IN2_DX("sink", sink, n_tok * NH);
            IN2_DX("alpha", alpha, n_tok + pos0 + 1);
            IN2_DX("logits", logits, n_tok + pos0 + 1);
            IN2_DX("kraw", kraw, n_tok * kdim);
            IN2_DX("kt", kt, n_tok * kdim);
            IN2_DX("vraw", vraw, n_tok * kdim);
            IN2_DX("vt", vt, n_tok * kdim);
            IN2_DX("kc", kc, 4 * kdim);
            IN2_DX("vc", vc, 4 * kdim);
            #undef IN2_DX
            if (_want == 0 && getenv("IN2_DUMP_W")) {
                float *W = in2_tensor_to_f32(ctx, &L->wo, NULL);
                FILE *_f = in2_dumpf("d_wo_l0.bin");
                if (W && _f) {
                    fwrite(W, sizeof(float), (size_t)d * qdim, _f);
                    fprintf(stderr, "dumped wo layer0 %d x %d\n", d, qdim);
                }
                if (_f) fclose(_f);
                free(W);
            }
            fprintf(stderr, "dumped layer %d vectors (xn/q/k/v/attn/ao/gate)\n", il);
        }
    }

    TKPH(5);
    /* 7. post-attention short conv, then the residual rule:
     *    boundary (il % block_size == 0): the attention output becomes the residual and block_residual
     *    is banked into block_states (a no-op here, single block);
     *    otherwise: residual = block_residual + attention output. */
    pc = in2_tensor_to_f32(ctx, &L->attn_post_conv, NULL);
    res = (float *)calloc((size_t)n_tok * d, sizeof(float));
    if (pc && res && rc == WUBU_INKLING2_OK) {
        /* ao is the attention output after the wo projection; the conv below is the 4-tap stream conv. Dump the two
         * separately: attn_gated (pre-wo) is exact on the decode rows while r (= out - ffn_out) is not, so the fault is
         * in one of these two steps and nothing else. */
        if (getenv("IN2_DUMP_QDIR")) {
            char pw[600];
            snprintf(pw, sizeof pw, "%s/blk.%d.v%d.ao.bin", getenv("IN2_DUMP_QDIR"), il, vvis);
            FILE *wf = fopen(pw, "ab");
            if (wf) { fwrite(ao, sizeof(float), (size_t)n_tok * (size_t)d, wf); fclose(wf); }
        }
        in2_conv_stream(g_kv2, vvis, 0, ao, n_tok, d, pc, 4, res);
        if (getenv("IN2_DUMP_QDIR")) {
            char pa[600];
            snprintf(pa, sizeof pa, "%s/blk.%d.v%d.attn_out.bin", getenv("IN2_DUMP_QDIR"), il, vvis);
            FILE *af = fopen(pa, "ab");
            if (af) { fwrite(res, sizeof(float), (size_t)n_tok * (size_t)d, af); fclose(af); }
        }
        const int boundary = (cfg->attn_res_block > 0) && (il % cfg->attn_res_block == 0);
        for (int t = 0; t < n_tok; ++t)
            for (int i = 0; i < d; ++i) {
                const size_t idx = (size_t)t * d + i;
                if (!boundary) res[idx] = h[idx] + res[idx];
            }
    } else { rc = WUBU_INKLING2_ERR_IO; in2_region_tick(7); if (DBG) fprintf(stderr, "[L%d] step7 failed pc=%p res=%p\n", il, (void*)pc, (void*)res); }
    if (DBG) fprintf(stderr, "[L%d] step7 rc=%d\n", il, rc);
    if (il == 1 && getenv("IN2_DUMP_AO")) {
        FILE *of = fopen(getenv("IN2_DUMP_AO"), "wb");
        if (of) { fwrite(ao,  sizeof(float), (size_t)n_tok * d, of);
                  fwrite(res, sizeof(float), (size_t)n_tok * d, of); fclose(of); }
    }

    }
    TKPH(6);
    /* 8. mlp_input: the same depth mix, one query, over [block_states; residual]. With no banked blocks
     *    it degenerates to an unweighted RMS norm. */
    float *fn = in2_tensor_to_f32(ctx, &L->ffn_norm, NULL);
    float *moein = (float *)calloc((size_t)n_tok * d, sizeof(float));
    float *moeout = (g_wt_on && vvis >= 0 && vvis < 128) ? in2_wt_slot(g_wt_moe, vvis, d) : (float *)calloc((size_t)n_tok * d, sizeof(float));
    /* IN2_DUMP_QDIR: the FFN input, i.e. the oracle's `loop_ffn_in` (its control() output feeding the mlp/moe). The
     * q/k/v/attn_gated chain is exact on the decode rows, so if this differs the error is in the mlp message path
     * (msgs[3] / loop_ffn control) rather than in attention -- and routing is decided from exactly this tensor. */
    if (getenv("IN2_DUMP_QDIR")) {
        char pn[600];
        snprintf(pn, sizeof pn, "%s/blk.%d.v%d.ffn_in.bin", getenv("IN2_DUMP_QDIR"), il, vvis);
        FILE *nf = fopen(pn, "ab");
        if (nf) { fwrite(moein, sizeof(float), (size_t)n_tok * d, nf); fclose(nf); }
    }
    if (getenv("IN2_WHY_MOE")) { static int _o; if (!_o) { _o = 1;
        fprintf(stderr, "MOEPATH fn=%p moein=%p moeout=%p rc=%d n_tok=%d\n",
                (const void *) fn, (void *) moein, (void *) moeout, rc, n_tok); } }
    int cbmoe_done = 0;
    int chain3_h_done = 0;
    int wt_done = 0;
    if (!cbmoe_done && g_wt_on && cb_done == 2 && rc == WUBU_INKLING2_OK && n_tok == 1 && msgs && moeout && res && vvis >= 0 && vvis < 128) {
        if (in2_moe_chain3_submit_wt(ctx, m, cfg, il, vvis, msgs, res, moeout, &g_layer_cb[vvis])) { cbmoe_done = 1; wt_done = 1; }
        else if (wubu_vk_graph_poll_io(g_layer_cb[vvis].g, res) == 1) { in2_cb_refresh(&g_layer_cb[vvis]); ++g_visit; }
        else cb_done = 0;
    }
    if (!cbmoe_done && cb_done == 2 && rc == WUBU_INKLING2_OK && n_tok == 1 && msgs && moeout && res && vvis >= 0 && vvis < 128) {
        cbmoe_done = in2_moe_chain3_run(ctx, m, cfg, il, vvis, blocks, msgs, res, moeout, &g_layer_cb[vvis]);
        chain3_h_done = cbmoe_done; /* seg3 out is final h (step9 folded in-graph) */
    }
    if (!cbmoe_done && getenv("IN2_CB_CHAIN") && rc == WUBU_INKLING2_OK && n_tok == 1 && msgs && fn && moein && moeout && vvis >= 0 && vvis < 128)
        cbmoe_done = in2_moe_chain_run(ctx, m, cfg, il, vvis, res, blocks, n_blocks, msgs, moeout);
    if (!cbmoe_done && getenv("IN2_CB_MOE") && rc == WUBU_INKLING2_OK && n_tok == 1 && msgs && fn && moein && moeout && vvis >= 0 && vvis < 128)
        cbmoe_done = in2_moe_cb_run(ctx, m, cfg, il, vvis, res, blocks, n_blocks, msgs, moeout);
    if (cbmoe_done) { /* moeout filled by segment graph (T2); step9 below consumes it as usual */ }
    else if (fn && moein && moeout && rc == WUBU_INKLING2_OK) {
        const double _p0 = in2_now();
        int prep_done = 0;
        if (!getenv("IN2_NO_PREP_CB") && n_tok == 1 && !pos && msgs && il < 128)
            prep_done = in2_prep_span_run(ctx, m, cfg, il, n_blocks, blocks, res, msgs + (size_t) 3 * d, moein);
        else if (!getenv("IN2_NO_PREP_NM_CB") && n_tok == 1 && !pos && !msgs && il < 128)
            prep_done = in2_prep_nm_run(ctx, m, cfg, il, n_blocks, blocks, res, moein);
        for (int t = 0; !prep_done && t < n_tok; ++t) {
            float *tmp = (float *)calloc((size_t)d, sizeof(float));
            float *g2 = (float *)calloc((size_t)d, sizeof(float));
            float *frq = in2_tensor_to_f32(ctx, &L->ffn_res_q, NULL);
            if (frq) in2_mix(blocks, n_blocks, n_tok * d, t * d, res + (size_t)t * d, frq, 1, d, eps, tmp);
            else      in2_rmsnorm_unweighted(res + (size_t)t * d, d, eps, tmp);
            free(frq);
            /* the mlp slot's message gate acts on THIS mix (the reference's node_3652 = [mlp mix, msg]),
             * and its output is normalised with ffn_norm - not attn_norm. */
            if (msgs && g2) {
                const float *dw = in2_tensor_borrow(ctx, &L->loop_down[3]);
                const float *fw = in2_tensor_borrow(ctx, &L->loop_forget[3]);
                const float *gw = in2_tensor_borrow(ctx, &L->loop_gain[3]);
                if (dw && fw && gw) in2_message_gate(tmp, msgs + ((size_t)t * 4 + 3) * d, dw, fw, gw,
                                                     d, cfg->loop_gate_rank, eps, g2);
                else                memcpy(g2, tmp, sizeof(float) * d);
                
                in2_rmsnorm(g2, fn, d, eps, moein + (size_t)t * d);
            } else {
                in2_rmsnorm(tmp, fn, d, eps, moein + (size_t)t * d);
            }
            free(g2);
            free(tmp);
        }
        { extern double in2_moe_prep_sec; in2_moe_prep_sec += in2_now() - _p0; }
        { const double _p1 = in2_now();
          rc = in2_moe(ctx, m, cfg, il, moein, n_tok, moeout);
          /* Per-layer MoE output dump, the numeric oracle the chain path has never had: run twice (chain on/off) and diff L00..L23.
           * Without it a path can return success and emit zeros, which is exactly what IN2_MOE_CHAIN does today. */
          { const char *dp = getenv("IN2_DUMP_MOE");
            if (dp && *dp && moeout) {
                char _p[600];
                snprintf(_p, sizeof _p, "%s/L%02d.bin", dp, il);
                FILE *_f = fopen(_p, "wb");
                if (_f) { if (fwrite(moeout, sizeof(float), (size_t) d, _f) != (size_t) d) {} fclose(_f); }
            } }
          extern double in2_moe_call_sec; extern long in2_moe_calls_ext;
          in2_moe_call_sec += in2_now() - _p1; ++in2_moe_calls_ext; }
        /* The MoE is the one block in layer 0's post-attention half that no instrument has covered: MVNAN watches the
         * fallback's in2_matvec, while experts go through in2_dequant_slice. Scan its output here, with the layer. */
        if (getenv("IN2_MOENAN")) {
            long bad = 0, badexp = 0;
            for (int64_t i = 0; i < (int64_t)n_tok * d; ++i) {
                if (!isfinite(moeout[i])) ++bad;
                if (!isfinite(moein[i])) ++badexp;
            }
            /* Which lane produced it: the file counts five MoE implementations in in2_moe_path[1..5], and the fused
             * one at :2656 DOES check its dequant return -- so a NaN with rc=0 means a different lane ran. */
            /* Addresses too: a scan of a buffer the engine never wrote is indistinguishable from a clean buffer. */
            if (bad || badexp || getenv("IN2_PTRID"))
                fprintf(stderr, "MOENANPTR il=%d moein=%p moeout=%p\n", il, (void *)moein, (void *)moeout);
            if (bad || badexp) fprintf(stderr, "MOENAN il=%d rc=%d bad_out=%ld bad_in=%ld of %lld paths=%lld/%lld/%lld/%lld/%lld\n",
                                       il, rc, bad, badexp, (long long)n_tok * d,
                                       in2_moe_path[1], in2_moe_path[2], in2_moe_path[3],
                                       in2_moe_path[4], in2_moe_path[5]);
        }
        TKPH(7);
        if (il == cfg->loop_core_start && getenv("IN2_DUMP_MSG2")) {
            static int _vr = 0;
            char _p[512];
            const char *_dn = getenv("IN2_DUMP_MSG2");
            snprintf(_p, sizeof _p, "%s/res_v%d.bin", _dn, _vr);
            FILE *_f = fopen(_p, "wb"); if (_f) { fwrite(res, sizeof(float), (size_t)n_tok * d, _f); fclose(_f); }
            snprintf(_p, sizeof _p, "%s/moein_v%d.bin", _dn, _vr);
            _f = fopen(_p, "wb"); if (_f) { fwrite(moein, sizeof(float), (size_t)n_tok * d, _f); fclose(_f); }
            snprintf(_p, sizeof _p, "%s/moeout_v%d.bin", _dn, _vr);
            _f = fopen(_p, "wb"); if (_f) { fwrite(moeout, sizeof(float), (size_t)n_tok * d, _f); fclose(_f); }
            ++_vr;
        }
    } else {
        /* The old line assigned ERR_IO and then printed that same variable as "(moe rc=%d)", so it reported
         * -6 no matter what had actually failed -- a diagnostic that could only ever name itself. Keep the
         * original cause and say which buffer was missing. */
        const int _mrc = rc;
        if (_mrc == WUBU_INKLING2_OK) rc = WUBU_INKLING2_ERR_IO;
        in2_region_tick(8); if (DBG) fprintf(stderr, "[L%d] step8 failed fn=%p moein=%p moeout=%p real rc=%d\n",
                         il, (void*)fn, (void*)moein, (void*)moeout, _mrc);
    }
    if (DBG) fprintf(stderr, "[L%d] step8 rc=%d\n", il, rc);

    /* IN2_DUMPX_LAYER selects one layer; without it every layer overwrites the same files and only the
     * last survives - which is why the MoE had only ever been checked on blk.22, the one layer with no
     * expert .scale. Layers 0..19 carry one and had never been verified. */
    const char *dl = getenv("IN2_DUMPX_LAYER");
    if (getenv("IN2_DUMPX") && n_tok == 1 && (!dl || atoi(dl) == il)) {
        FILE *r1 = fopen("d_res.bin","wb"); if (r1) { fwrite(res,sizeof(float),(size_t)n_tok*d,r1); fclose(r1); }
        FILE *r2 = fopen("d_moein.bin","wb"); if (r2) { fwrite(moein,sizeof(float),(size_t)n_tok*d,r2); fclose(r2); }
        FILE *r3 = fopen("d_moe.bin","wb"); if (r3) { fwrite(moeout,sizeof(float),(size_t)n_tok*d,r3); fclose(r3); }
    }

    /* 9. post-mlp conv, then residual + h. */
    if (wt_done && (getenv("IN2_DUMP_QDIR") || getenv("IN2_DUMP_OUT"))) in2_wt_drain(h, d);
    float *pm = (chain3_h_done || wt_done) ? NULL : in2_tensor_to_f32(ctx, &L->ffn_post_conv, NULL);
    if (chain3_h_done) memcpy(h, moeout, sizeof(float) * (size_t) d); /* h already final from seg3 */
    float *mo = (float *)calloc((size_t)n_tok * d, sizeof(float));
    if (pm && mo && rc == WUBU_INKLING2_OK) {
        const double _tl0 = in2_now();
        in2_conv_stream(g_kv2, vvis, 1, moeout, n_tok, d, pm, 4, mo);
        { in2_layer_cb_t *E9 = (cb_done && vvis >= 0 && vvis < 128) ? &g_layer_cb[vvis] : NULL;
          static float *hn9 = NULL; static size_t hn9_cap = 0;
          if ((size_t) d > hn9_cap) { free(hn9); hn9 = (float *) malloc(sizeof(float) * (size_t) d); hn9_cap = (size_t) d; }
          if (E9 && E9->post && E9->post_mb && n_tok == 1 && getenv("IN2_CB_POST")) { /* post[l] graph: h = res + mo (7g-h moe_finish); env-gated: measured slower than host addvec (extra submit+wait/visit) */
              memcpy(E9->post_mb, mo, sizeof(float) * (size_t) d);
              if (wubu_vk_graph_replay_io(E9->post, res, hn9) == 1) memcpy(h, hn9, sizeof(float) * (size_t) d);
              else for (size_t i = 0; i < (size_t)n_tok * d; ++i) h[i] = res[i] + mo[i];
          } else for (size_t i = 0; i < (size_t)n_tok * d; ++i) h[i] = res[i] + mo[i]; }
        /* IN2_DUMP_OUT=<dir>: this (sliding) block's output, same vocabulary as the oracle's `blk.<V>.out` and the
         * same dump as in2_layer_full_seq. Only layers 5/11/17/23 go through the full-attention function, so without
         * this the 20 sliding layers had no value seam at all -- which is how layer 6 turned out to be undumpable. */
        if (getenv("IN2_DUMP_QDIR")) {
            char pf[600];
            snprintf(pf, sizeof pf, "%s/blk.%d.v%d.ffn_out.bin", getenv("IN2_DUMP_QDIR"), il, vvis);
            FILE *ff = fopen(pf, "ab");
            if (ff) { fwrite(mo, sizeof(float), (size_t)n_tok * (size_t)d, ff); fclose(ff); }
        }
        /* Per VISIT, not per layer: each forward call runs all three loop passes, so a per-layer file interleaves them
         * and its row 3 is pass 2's first token, not token 3. That cost two wrong conclusions in INKLING2-PARITY.md. */
        if (getenv("IN2_DUMP_OUT")) {
            char po[640];
            snprintf(po, sizeof po, "%s/blk.%d.v%d.out.bin", getenv("IN2_DUMP_OUT"), il, vvis);
            FILE *of = fopen(po, "ab");
            if (of) { fwrite(h, sizeof(float), (size_t)n_tok * (size_t)d, of); fclose(of); }
        }
        in2_tail_sec += (in2_now() - _tl0);
    } else if (!chain3_h_done && !wt_done) rc = WUBU_INKLING2_ERR_IO;

    free(an); free(xn); free(qcl); free(q);
    free(kc); free(vc); free(kraw); free(vraw); free(kt); free(vt); free(k); free(v);
    /* rcl and P are BORROWED views of the dequant cache now -- freeing them aborts the process (free(): invalid
     * size), which is exactly the contract in2_tensor_borrow documents. Only the buffers this function allocated are
     * freed here. */
    free(rs_all); free(bias); free(sink);
    free(attn_out); free(alpha); free(logits); free(gate); free(ao); free(gpuKs); free(gpuVs);
    free(pc); if (!g_wt_on) free(res); free(fn); free(moein); if (!g_wt_on) free(moeout); free(pm); free(mo); free(mixh);
    free(xkk); free(xvv);
    return rc;
}

/* Parallel row-split of the quant matvec.
 *
 * Splitting the OUTPUT ROWS is race-free by construction (each row of y is written by exactly one chunk) and needs
 * no per-thread scratch beyond what the kernel already allocates locally. Row granularity keeps the weight walk
 * contiguous: chunk r reads elements [off + r*n_in, off + (r+chunk)*n_in), so the split is a partition of the same
 * byte range the serial call would have read.
 *
 * IN2_THREADS overrides the count; 1 restores the serial call exactly (same code path, bit-identical output). */

int in2_gpu_moe_batch_res(int type, const int64_t *ids, const void *const *w, int n_exp, size_t wbytes_each,
                                 const void *act, int act_bytes, float *y, int K, int n_rows)
{
    if (!in2_gpu_batch_res_fn) return -1;
    typedef int (*sig_t)(int, const int64_t *, const void *const *, int, size_t, const void *, int, float *, int, int);
    return ((sig_t) in2_gpu_batch_res_fn)(type, ids, w, n_exp, wbytes_each, act, act_bytes, y, K, n_rows);
}

int in2_gpu_moe_batch(int type, const void *const *w, int n_exp, size_t wbytes_each,
                             const void *act, int act_bytes, float *y, int K, int n_rows)
{
    if (!in2_gpu_batch_fn) return -1;
    /* Time the card's batched MoE call for what it is, so a 6 % loss cannot be argued about: the engine's own phase lines
     * only cover the CPU path. */
    {   typedef int (*in2gpu_fn_t)(int, const void *const *, int, size_t, const void *, int, float *, int, int);
        static long nc = 0; static double sc = 0; const double _t0 = in2_now();
        in2gpu_fn_t _f = (in2gpu_fn_t) in2_gpu_batch_fn;
        const int _r = _f(type, w, n_exp, wbytes_each, act, act_bytes, y, K, n_rows);
        sc += in2_now() - _t0;
        if (++nc % 128 == 0)
            fprintf(stderr, "GPUMOE ty=%d n=%ld avg=%.3f ms (n_exp=%d K=%d rows=%d rc=%d)\n",
                    type, nc, sc * 1e3 / (double) nc, n_exp, K, n_rows, _r);
        return _r;
    }
    typedef int (*sig_t)(int, const void *const *, int, size_t, const void *, int, float *, int, int);
    return ((sig_t) in2_gpu_batch_fn)(type, w, n_exp, wbytes_each, act, act_bytes, y, K, n_rows);
}

/* The slab for one expert: mapped when the file is mapped, else read into the caller's scratch. NULL means "let the
 * caller take the existing per-expert path", never a silent zero. */
const unsigned char *in2_expert_slab(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t elem_off,
                                            int ty, int n_in, int n_out, unsigned char *scratch, size_t *wbytes)
{
    const int64_t rb = gguf_raw_size(ty, n_in);
    const int64_t boff = (elem_off == 0) ? 0 : gguf_raw_size(ty, elem_off);
    if (rb <= 0 || boff < 0) return NULL;
    wubu_in2_tensor_t sh = *t;
    sh.file_offset = t->file_offset + boff;
    const unsigned char *msrc = wubu_inkling2_map_ptr(ctx, &sh);
    *wbytes = (size_t) rb * (size_t) n_out;
    if (msrc) return msrc;
    if (wubu_inkling2_read(ctx, &sh, scratch, (int64_t) *wbytes) != WUBU_INKLING2_OK) return NULL;
    return scratch;
}
