#define _GNU_SOURCE 1
/* wubu_vk_lane_rec.c -- recorded-graph recording API: attn2 chain body,
 * device-gp kernels, graph_rec_* ops, msggate/mixattn (leaf 10 of the
 * wubu_vk_lane.c split, 2026-12-10). Shared types: wubu_vk_lane_internal.h. */
#include "wubu_vk_lane_internal.h"
#include "wubu_vk_lane_wait.h"
#include "gguf_reader.h"
#include "wubu_iq2q8.h"
#include "wubu_k_repack.h"
#include <omp.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int graph_pin(vk_graph_t *g, entry *e);
/* Record the full sliding-attention decode chain for one position gp:
 * rmsnorm -> sumx -> wq -> l2clip(q) -> wk -> kraw[slot] -> shortconv_ring -> l2clip(k)
 * -> wv -> vraw[slot] -> shortconv_ring -> rmsnorm-unweighted(v) -> attn_ring -> sumx -> wo.
 * Ring contents before slot are whatever the caller uploaded at record time (gate-grade:
 * engine slice appends by replaying with gp advancing via re-record per slot phase). */
/* dgp_kernel_t: internal header */
dgp_kernel_t SRD, ARD, BTD, LCDK, RNDK, REL; /* slice 7g-b device-gp kernels (defs below); REL = relbias (2026-12-09) */
int srd_ready(void); static int ard_ready(void);
int btd_ready(void); static int lcdk_ready(void); static int rndk_ready(void); static int rel_ready(void);
int graph_attn2_body(vk_graph_t *g, int64_t tid_q, const void *rows_q, int ty_q,
                               int64_t tid_k, const void *rows_k, int ty_k,
                               int64_t tid_v, const void *rows_v, int ty_v,
                               int64_t tid_o, const void *rows_o, int ty_o, int n_orows,
                               const float *norm_w, const float *q_clip, float eps, int n_in,
                               int nh, int hd, int nkv, int gp, int cap, int conv_k,
                               const float *k_conv_w, const float *v_conv_w,
                               const float *K_hist, const float *V_hist,
                               const float *bias_host, const float *sink_host,
                               uint64_t xb_in_, uint64_t *out_buf, int stop_before_wo, uint64_t *attn_out_buf, int use_dgp, uint64_t gpb_h,
                            const float *kcb_snap, const float *vcb_snap, float **bib_map, float **sib_map,
                               uint64_t msgsb_h, const float *const *msg_dw, const float *const *msg_fw, const float *const *msg_gw, int msg_rank, uint64_t *xn0_out, int pre_normed, uint64_t *xn1_out, uint64_t *xn2_out, int has_relbias, int64_t tid_wrel, const void *rows_wrel, int ty_wrel, int64_t tid_sink, const void *rows_sink, int ty_sink, const float *relP, const float *relscale, int drel, int extent, int has_sinkbt)
{
    if (!g || !lc_ready() || !sr_ready() || !ar_ready() || !sx_ready()) return 0;
    if (use_dgp && !gpb_h) return 0; /* slice 7g-b: device-gp needs caller's gp buffer */
    const int msg_mode = msg_rank > 0; /* slice 7g-e: per-slot message-gated q/k/v inputs (loop passes 2-3); dgp-only */
    if (msg_mode && (!use_dgp || !pre_normed && (!msgsb_h || !msg_dw || !msg_fw || !msg_gw))) return 0;
    if (has_relbias && (!rel_ready() || drel <= 0 || extent != 1024 || !relP || !relscale)) return 0; /* bib_ alloc is nh*1024 */
    static int dgp_mask = -1; /* IN2_DGP_MASK debug bisect: 1 bt, 2 hist, 4 conv, 8 attn; 16/32/64/128 disable SRDk/LCDK/SRDv/RNDK */
    if (dgp_mask < 0) { const char *_e = getenv("IN2_DGP_MASK"); dgp_mask = _e ? atoi(_e) : 15; }
    const int dgp_hist = use_dgp && (dgp_mask & 2);
    const int qdim = nh * hd, kdim = nkv * hd;
    if (n_in <= 0 || (n_in % 32) || nh <= 0 || nh > 64 || hd <= 0 || hd > 8192 || nkv <= 0 || nkv > nh ||
        cap <= 0 || conv_k <= 0 || conv_k > 16 || gp < 0 ||
        (size_t) cap * (size_t) kdim > (size_t) WUBU_STAGE_ELEMS) return 0;
    entry *eq = graph_entry_resolve(tid_q, rows_q, ty_q, qdim, n_in);
    if (!eq) return 0;
    entry *ek = graph_entry_resolve(tid_k, rows_k, ty_k, kdim, n_in);
    if (!ek) { entry_unpin(eq); return 0; }
    entry *ev = graph_entry_resolve(tid_v, rows_v, ty_v, kdim, n_in);
    if (!ev) { entry_unpin(eq); entry_unpin(ek); return 0; }
    entry *eo = graph_entry_resolve(tid_o, rows_o, ty_o, n_orows, qdim);
    if (!eo) { entry_unpin(eq); entry_unpin(ek); entry_unpin(ev); return 0; }
    const VkDeviceSize ring_sz = (VkDeviceSize) cap * (size_t) kdim * 4;
    float *xmap_=NULL,*wmap_=NULL,*qclp_=NULL,*krawp_=NULL,*vrawp_=NULL,*bibp_=NULL,*sibp_=NULL,*omap_=NULL;
    VkBuffer xb_,wb_,ab_,sb_,qb_,qclb_,krawb_,vrawb_,kcb_,vcb_,kcw_,vcw_,bib_,sib_,aob_,ob_,sb2buf;
    float *kcp=NULL,*vcp=NULL,*kcbp_=NULL,*vcbp_=NULL,*aobp_=NULL,*abp_=NULL,*ab1p_=NULL,*ab2p_=NULL; /* snap-filled kcb/vcb when kcb_snap (7g-c) */
    xb_ = xb_in_ ? (VkBuffer)(uintptr_t) xb_in_ : graph_buf_impl(g, (VkDeviceSize) n_in * 4, 1, &xmap_);
    wb_ = graph_buf_impl(g, (VkDeviceSize) n_in * 4, 1, &wmap_);
    ab_ = graph_buf_impl(g, (VkDeviceSize) n_in * 4, 0, NULL);
    sb_ = graph_buf_impl(g, (VkDeviceSize) (n_in / 16) * 4, 0, NULL);
    qb_ = graph_buf_impl(g, (VkDeviceSize) qdim * 4, 0, NULL);
    qclb_ = graph_buf_impl(g, (VkDeviceSize) qdim * 4, 1, &qclp_);
    krawb_ = graph_buf_impl(g, ring_sz, 1, &krawp_);
    vrawb_ = graph_buf_impl(g, ring_sz, 1, &vrawp_);
    kcb_ = graph_buf_impl(g, ring_sz, kcb_snap ? 1 : 0, kcb_snap ? &kcbp_ : NULL);
    vcb_ = graph_buf_impl(g, ring_sz, vcb_snap ? 1 : 0, vcb_snap ? &vcbp_ : NULL);
    kcw_ = graph_buf_impl(g, (VkDeviceSize) kdim * (size_t) conv_k * 4, 1, &kcp);
    vcw_ = graph_buf_impl(g, (VkDeviceSize) kdim * (size_t) conv_k * 4, 1, &vcp);
    bib_ = graph_buf_impl(g, (VkDeviceSize) nh * (size_t) 1024 * 4, 1, &bibp_);
    sib_ = graph_buf_impl(g, (VkDeviceSize) nh * 4, 1, &sibp_);
    VkBuffer rs2_ = 0, prel_ = 0, pscl_ = 0; float *prelp_ = NULL, *psclp_ = NULL;
    if (has_relbias) { /* relbias chain buffers (2026-12-09): rs2 scratch, P + clip-scale record-time copies */
        rs2_ = graph_buf_impl(g, (VkDeviceSize) nh * (size_t) drel * 4, 0, NULL);
        prel_ = graph_buf_impl(g, (VkDeviceSize) extent * (size_t) drel * 4, 1, &prelp_);
        pscl_ = graph_buf_impl(g, (VkDeviceSize) nh * (size_t) drel * 4, 1, &psclp_);
    }
    aob_ = graph_buf_impl(g, (VkDeviceSize) qdim * 4, 1, &aobp_); /* mapped: attn_out readback (7g-e gate/wiring) */
    ab_ = graph_buf_impl(g, (VkDeviceSize) n_in * 4, 1, &abp_); /* mapped: xn0 readback (7g-e) */
    ob_ = graph_buf_impl(g, (VkDeviceSize) n_orows * 4, 1, &omap_);
    sb2buf = graph_buf_impl(g, (VkDeviceSize) (qdim / 16) * 4, 0, NULL);
    VkBuffer ab1_ = 0, ab2_ = 0, mgg_[3] = {0, 0, 0}, mdw_[3] = {0, 0, 0}, mfw_[3] = {0, 0, 0}, mgw_[3] = {0, 0, 0};
    if (msg_mode) { /* host msg-gate weights copied once at record; msgs buffer rewritten per token by caller */
        float *mp = NULL;
        ab1_ = graph_buf_impl(g, (VkDeviceSize) n_in * 4, pre_normed ? 1 : 0, pre_normed ? &ab1p_ : NULL);
        ab2_ = graph_buf_impl(g, (VkDeviceSize) n_in * 4, pre_normed ? 1 : 0, pre_normed ? &ab2p_ : NULL);
        for (int s3 = 0; s3 < 3; ++s3) {
            mgg_[s3] = graph_buf_impl(g, (VkDeviceSize) n_in * 4, 0, NULL);
            mdw_[s3] = graph_buf_impl_dlp(g, (VkDeviceSize) (size_t) msg_rank * 2 * (size_t) n_in * 4, &mp);
            if (mdw_[s3] && msg_dw && msg_dw[s3]) memcpy(mp, msg_dw[s3], sizeof(float) * (size_t) msg_rank * 2 * (size_t) n_in);
            mfw_[s3] = graph_buf_impl_dlp(g, (VkDeviceSize) (size_t) msg_rank * (size_t) n_in * 4, &mp);
            if (mfw_[s3] && msg_fw && msg_fw[s3]) memcpy(mp, msg_fw[s3], sizeof(float) * (size_t) msg_rank * (size_t) n_in);
            mgw_[s3] = graph_buf_impl_dlp(g, (VkDeviceSize) (size_t) msg_rank * (size_t) n_in * 4, &mp);
            if (mgw_[s3] && msg_gw && msg_gw[s3]) memcpy(mp, msg_gw[s3], sizeof(float) * (size_t) msg_rank * (size_t) n_in);
        }
        if (!ab1_ || !ab2_ || !mgg_[0] || !mgg_[1] || !mgg_[2] || !mdw_[0] || !mdw_[1] || !mdw_[2] ||
            !mfw_[0] || !mfw_[1] || !mfw_[2] || !mgw_[0] || !mgw_[1] || !mgw_[2]) {
            entry_unpin(eq); entry_unpin(ek); entry_unpin(ev); entry_unpin(eo); return 0;
        }
    }
    if (xn0_out) *xn0_out = ab_; /* slot0 normed input handle (engine wgate bt source in msg mode) */
    if (xn1_out) *xn1_out = ab1_;
    if (xn2_out) *xn2_out = ab2_;
    g->kcb = kcb_; g->vcb = vcb_; g->aob = aob_; g->krawb = krawb_; g->vrawb = vrawb_;
    if (!wb_ || !ab_ || !sb_ || !qb_ || !qclb_ || !krawb_ || !vrawb_ || !kcb_ || !vcb_ || !kcw_ || !vcw_ || !bib_ || !sib_ || (has_relbias && (!rs2_ || !prel_ || !pscl_)) || !aob_ || !ob_ || !sb2buf || (!xb_in_ && !xb_)) {
        entry_unpin(eq); entry_unpin(ek); entry_unpin(ev); entry_unpin(eo); return 0;
    }
    if (!xb_in_) { xb_ = xb_; g->xmap = xmap_; }
    ob_ = ob_; g->omap = omap_;
    if (norm_w) memcpy(wmap_, norm_w, sizeof(float) * (size_t) n_in);
    if (q_clip) memcpy(qclp_, q_clip, sizeof(float) * (size_t) qdim);
    if (bib_map) *bib_map = bibp_;   /* slice 7g-d: per-token bias/sink rewrite by engine */
    if (sib_map) *sib_map = sibp_;
    if (kcb_snap && kcbp_) memcpy(kcbp_, kcb_snap, sizeof(float) * (size_t) cap * (size_t) kdim);
    if (vcb_snap && vcbp_) memcpy(vcbp_, vcb_snap, sizeof(float) * (size_t) cap * (size_t) kdim);
    memcpy(krawp_, K_hist, sizeof(float) * (size_t) cap * (size_t) kdim);
    memcpy(vrawp_, V_hist, sizeof(float) * (size_t) cap * (size_t) kdim);
    memcpy(kcp, k_conv_w, sizeof(float) * (size_t) kdim * (size_t) conv_k);
    memcpy(vcp, v_conv_w, sizeof(float) * (size_t) kdim * (size_t) conv_k);
    if (!has_relbias) memcpy(bibp_, bias_host, sizeof(float) * (size_t) nh * 1024);
    if (!has_sinkbt) memcpy(sibp_, sink_host, sizeof(float) * (size_t) nh); /* sink may stay host (BF16 ty30, 2026-12-09) */
    if (has_relbias && prelp_ && psclp_) { memcpy(prelp_, relP, sizeof(float) * (size_t) extent * (size_t) drel); memcpy(psclp_, relscale, sizeof(float) * (size_t) nh * (size_t) drel); }
    const uint32_t slot = (uint32_t) (gp % cap);
    entry *erel = NULL, *esink = NULL;
    if (has_relbias) { /* resolved late so early exits above never pin them */
        erel = graph_entry_resolve(tid_wrel, rows_wrel, ty_wrel, nh * drel, n_in);
        if (!erel) { entry_unpin(eq); entry_unpin(ek); entry_unpin(ev); entry_unpin(eo); return 0; }
    }
    if (has_sinkbt) {
        esink = graph_entry_resolve(tid_sink, rows_sink, ty_sink, nh, n_in);
        if (!esink) { entry_unpin(erel); entry_unpin(eq); entry_unpin(ek); entry_unpin(ev); entry_unpin(eo); return 0; }
    }
    VkDescriptorSet ds_rn, ds_sx1, ds_bq, ds_lcq, ds_bk, ds_bvv, ds_av, ds_sx2, ds_bo;
    if (!graph_ds_alloc(g, RN.dsl, &ds_rn) || !graph_ds_alloc(g, g_dsl_sx, &ds_sx1) ||
        !graph_ds_alloc(g, L.dsl, &ds_bq) || !graph_ds_alloc(g, LC.dsl, &ds_lcq) ||
        !graph_ds_alloc(g, L.dsl, &ds_bk) || !graph_ds_alloc(g, L.dsl, &ds_bvv) ||
        !graph_ds_alloc(g, AR.dsl, &ds_av) || !graph_ds_alloc(g, g_dsl_sx, &ds_sx2) ||
        !graph_ds_alloc(g, L.dsl, &ds_bo)) {
        entry_unpin(erel); entry_unpin(esink); entry_unpin(eq); entry_unpin(ek); entry_unpin(ev); entry_unpin(eo); return 0;
    }
    VkDescriptorSet ds_brel = VK_NULL_HANDLE, ds_bsink = VK_NULL_HANDLE, ds_lcrs = VK_NULL_HANDLE, ds_rel = VK_NULL_HANDLE;
    if (has_relbias) {
        if (!graph_ds_alloc(g, L.dsl, &ds_brel) || !graph_ds_alloc(g, LC.dsl, &ds_lcrs) || !graph_ds_alloc(g, REL.dsl, &ds_rel)) {
            entry_unpin(erel); entry_unpin(esink); entry_unpin(eq); entry_unpin(ek); entry_unpin(ev); entry_unpin(eo); return 0; }
        { VkBuffer bufs[5] = { erel->w, erel->ws, ab_, sb_, rs2_ }; graph_ds_write(ds_brel, bufs, 5); }
        { VkBuffer bufs[2] = { rs2_, pscl_ }; graph_ds_write(ds_lcrs, bufs, 2); }
        { VkBuffer bufs[3] = { rs2_, prel_, bib_ }; graph_ds_write(ds_rel, bufs, 3); }
    }
    if (has_sinkbt) {
        if (!graph_ds_alloc(g, L.dsl, &ds_bsink)) { entry_unpin(erel); entry_unpin(esink); entry_unpin(eq); entry_unpin(ek); entry_unpin(ev); entry_unpin(eo); return 0; }
        { VkBuffer bufs[5] = { esink->w, esink->ws, ab_, sb_, sib_ }; graph_ds_write(ds_bsink, bufs, 5); }
    }
    { VkBuffer bufs[3] = { xb_, wb_, ab_ }; graph_ds_write(ds_rn, bufs, 3); }
    { VkBuffer bufs[2] = { ab_, sb_ }; graph_ds_write(ds_sx1, bufs, 2); }
    { VkBuffer bufs[5] = { eq->w, eq->ws, ab_, sb_, qb_ }; graph_ds_write(ds_bq, bufs, 5); }
    { VkBuffer bufs[2] = { qb_, qclb_ }; graph_ds_write(ds_lcq, bufs, 2); }
    { VkBuffer bufs[5] = { ek->w, ek->ws, msg_mode ? ab1_ : ab_, sb_, krawb_ }; graph_ds_write(ds_bk, bufs, 5); }
    { VkBuffer bufs[5] = { ev->w, ev->ws, msg_mode ? ab2_ : ab_, sb_, vrawb_ }; graph_ds_write(ds_bvv, bufs, 5); }
    { VkBuffer bufs[6] = { qb_, kcb_, vcb_, bib_, sib_, aob_ }; graph_ds_write(ds_av, bufs, 6); }
    { VkBuffer bufs[2] = { aob_, sb2buf }; graph_ds_write(ds_sx2, bufs, 2); }
    { VkBuffer bufs[5] = { eo->w, eo->ws, aob_, sb2buf, ob_ }; graph_ds_write(ds_bo, bufs, 5); }
    /* rmsnorm x -> act (msg_mode: three message-gated inputs, one norm each) */
    if (msg_mode && pre_normed) { /* caller host-fills ab_/ab1_/ab2_ with normed inputs per replay (7g-e host seam) */ }
    else if (msg_mode) {
        VkBuffer abs3[3] = { ab_, ab1_, ab2_ };
        for (int s3 = 0; s3 < 3; ++s3) {
            if (!wubu_vk_graph_rec_msggate_wide(g, xb_, 0, (VkBuffer)(uintptr_t) msgsb_h, (VkDeviceSize) s3 * (size_t) n_in * 4,
                                            mdw_[s3], 0, mfw_[s3], 0, mgw_[s3], 0, mgg_[s3], 0, n_in, msg_rank, eps)) {
                entry_unpin(eq); entry_unpin(ek); entry_unpin(ev); entry_unpin(eo); return 0;
            }
            graph_barrier(g->cb); /* rec_* elementwise ops do not barrier (7g-e lesson) */
            if (!wubu_vk_graph_rec_rmsnorm(g, mgg_[s3], 0, wb_, 0, abs3[s3], 0, n_in, 1, eps, norm_w ? 1 : 0)) {
                entry_unpin(eq); entry_unpin(ek); entry_unpin(ev); entry_unpin(eo); return 0;
            }
            /* no barrier: next msggate reads xb_ (disjoint); slot0->sumx dominated by later barriers (2026-12-09 pruning) */
        }
    } else {
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, RN.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, RN.pl, 0, 1, &ds_rn, 0, NULL);
    { struct { uint32_t n, rows; float eps; uint32_t weighted; } pc = { (uint32_t) n_in, 1u, eps, norm_w ? 1u : 0u };
      vkCmdPushConstants(g->cb, RN.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, 1u, 1u, 1u);
    graph_barrier(g->cb);
    }
    wubu_vk_graph_rec_ts_mid(g, 6); /* TS: norms/msggate end */
    /* sumx act -> sb */
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pipe_sx);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl_sx, 0, 1, &ds_sx1, 0, NULL);
    { struct { uint32_t rows, nsub; } pc = { 1u, (uint32_t) (n_in / 16) };
      vkCmdPushConstants(g->cb, g_pl_sx, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, (uint32_t) ((n_in / 16 + 255) / 256), 1u, 1u);
    graph_barrier(g->cb);
    wubu_vk_graph_rec_ts_mid(g, 7); /* TS: norms/sumx/msggate end, relb chain follows */
    if (has_relbias) { /* relbias chain (2026-12-09): bt(wrel)->rs2, bt(sink)->sib_, l2clip(rs2,scale,8.0), relbias->bib_. Source ab_ (slot0 act; host-filled when pre_normed). */
        vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.pipe);
        vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.pl, 0, 1, &ds_brel, 0, NULL);
        { struct { uint32_t n_rows, nblk, xbase, ybase; } pc2 = { (uint32_t) (nh * drel), (uint32_t) (n_in / 32), 0u, 0u };
          vkCmdPushConstants(g->cb, L.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc2, &pc2); }
        vkCmdDispatch(g->cb, (uint32_t) (((nh * drel) + VK_LANE_ROWS_WG - 1) / VK_LANE_ROWS_WG), 1, 1);
        graph_barrier(g->cb);
        vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, LC.pipe);
        vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, LC.pl, 0, 1, &ds_lcrs, 0, NULL);
        { struct { uint32_t nh2, hd2; float thr; uint32_t use_scale; } pc3 = { (uint32_t) nh, (uint32_t) drel, 8.0f, 1u };
          vkCmdPushConstants(g->cb, LC.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc3, &pc3); }
        vkCmdDispatch(g->cb, (uint32_t) nh, 1u, 1u);
        graph_barrier(g->cb);
        wubu_vk_graph_rec_ts_mid(g, 5); /* TS: bt(wrel)+l2clip end */
        vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, REL.pipe);
        vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, REL.pl, 0, 1, &ds_rel, 0, NULL);
        { struct { uint32_t nh2, drel2, ext2; } pc4 = { (uint32_t) nh, (uint32_t) drel, (uint32_t) extent };
          vkCmdPushConstants(g->cb, REL.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc4, &pc4); }
        vkCmdDispatch(g->cb, (uint32_t) ((nh * extent + 127) / 128), 1u, 1u);
        /* no barrier: bib_ is first read by attn, with bt-q/lcq barriers intervening (2026-12-09 deferred-barrier pruning) */
    }
    if (has_sinkbt) { /* bt(sink)->sib_ (2026-12-09 split: engine sink is BF16 ty30, stays host there) */
        vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.pipe);
        vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.pl, 0, 1, &ds_bsink, 0, NULL);
        { struct { uint32_t n_rows, nblk, xbase, ybase; } pc2 = { (uint32_t) nh, (uint32_t) (n_in / 32), 0u, 0u };
          vkCmdPushConstants(g->cb, L.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc2, &pc2); }
        vkCmdDispatch(g->cb, (uint32_t) ((nh + VK_LANE_ROWS_WG - 1) / VK_LANE_ROWS_WG), 1, 1);
        /* no barrier: sib_ first read at attn (2026-12-09 deferred-barrier pruning) */
    }
    /* bt wq act -> q */
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.pl, 0, 1, &ds_bq, 0, NULL);
    { struct { uint32_t n_rows, nblk, xbase, ybase; } pc = { (uint32_t) qdim, (uint32_t) (n_in / 32), 0u, 0u };
      vkCmdPushConstants(g->cb, L.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, (uint32_t) ((qdim + VK_LANE_ROWS_WG - 1) / VK_LANE_ROWS_WG), 1, 1);
    graph_barrier(g->cb);
    /* l2clip q (learned scale) */
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, LC.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, LC.pl, 0, 1, &ds_lcq, 0, NULL);
    { struct { uint32_t nh, hd; float thr; uint32_t use_scale; } pc = { (uint32_t) nh, (uint32_t) hd, 22.6274166f, q_clip ? 1u : 0u };
      vkCmdPushConstants(g->cb, LC.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, (uint32_t) nh, 1u, 1u);
    graph_barrier(g->cb);
    /* (q5 bracket removed: bt-q leg measured 21us) */
    /* window setup: conv the HISTORICAL window JLO..GP-1 BEFORE wk/wv overwrites
       slot GP%CAP. The immediate's hist loop conv'd JLO..GP-1 against the ORIGINAL
       ring slot GP%CAP (the value before the current token was written); wk/wv then
       writes the current token into slot GP%CAP and convs only the current position.
       Per-position descriptors: a recorded CB cannot mutate one descriptor set between
       dispatches, so each window position gets its own set for the 4 ops. */
    const int jlo = dgp_hist ? cap : (gp + 1 > cap ? gp + 1 - cap : 0); /* dgp: virtual window cap..2cap-1 = every slot, position-independent */
    const int nkey = gp - (gp + 1 > cap ? gp + 1 - cap : 0) + 1;
    const int nwin = kcb_snap ? 0 : (dgp_hist ? cap : nkey); /* snap: hist convs host-filled once, CB carries none (7g-c) */
    VkDescriptorSet *dkc = malloc(sizeof(VkDescriptorSet) * (size_t)nwin);
    VkDescriptorSet *dck = malloc(sizeof(VkDescriptorSet) * (size_t)nwin);
    VkDescriptorSet *dvv = malloc(sizeof(VkDescriptorSet) * (size_t)nwin);
    VkDescriptorSet *drv = malloc(sizeof(VkDescriptorSet) * (size_t)nwin);
    int okm = dkc && dck && dvv && drv;
    for (int t = 0; okm && t < nwin; ++t) {
        int p = jlo + t;
        VkDeviceSize poff = (VkDeviceSize)(p % cap) * (size_t) kdim * 4;
        if (!graph_ds_alloc(g, SR.dsl, &dkc[t])) { okm = 0; break; }
        { VkBuffer b[3] = { krawb_, kcw_, kcb_ }; const VkDeviceSize o[3] = { 0, 0, poff };
          graph_ds_write_off(dkc[t], b, o, 3); }
        if (!graph_ds_alloc(g, LC.dsl, &dck[t])) { okm = 0; break; }
        { VkBuffer b[2] = { kcb_, kcw_ }; const VkDeviceSize o[2] = { poff, 0 };
          graph_ds_write_off(dck[t], b, o, 2); }
        if (!graph_ds_alloc(g, SR.dsl, &dvv[t])) { okm = 0; break; }
        { VkBuffer b[3] = { vrawb_, vcw_, vcb_ }; const VkDeviceSize o[3] = { 0, 0, poff };
          graph_ds_write_off(dvv[t], b, o, 3); }
        if (!graph_ds_alloc(g, RN.dsl, &drv[t])) { okm = 0; break; }
        { VkBuffer b[3] = { vcb_, wb_, vcb_ }; const VkDeviceSize o[3] = { poff, 0, poff };
          graph_ds_write_off(drv[t], b, o, 3); }
    }
    if (!okm) { free(dkc); free(dck); free(dvv); free(drv);
        entry_unpin(eq); entry_unpin(ek); entry_unpin(ev); entry_unpin(eo); return 0; }
    /* conv JLO..GP-1 (historical) with slot GP%CAP = the original random from K_hist
       (the hist loop's value; wk/wv has not written the current yet). */
    for (int t = 0; t < (dgp_hist ? nwin : nwin - 1); ++t) {
        const int p = jlo + t;
        vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, SR.pipe);
        vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, SR.pl, 0, 1, &dkc[t], 0, NULL);
        { struct { uint32_t channels, k, gp, cap; } pc = { (uint32_t) kdim, (uint32_t) conv_k, (uint32_t) p, (uint32_t) cap };
          vkCmdPushConstants(g->cb, SR.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
        vkCmdDispatch(g->cb, (uint32_t) ((kdim + VK_LANE_CONV_WG - 1) / VK_LANE_CONV_WG), 1u, 1u);
        graph_barrier(g->cb);
        vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, LC.pipe);
        vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, LC.pl, 0, 1, &dck[t], 0, NULL);
        { struct { uint32_t nh, hd; float thr; uint32_t use_scale; } pc = { (uint32_t) nkv, (uint32_t) hd, 22.6274166f, 0u };
          vkCmdPushConstants(g->cb, LC.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
        vkCmdDispatch(g->cb, (uint32_t) nkv, 1u, 1u);
        /* no barrier: SR-v reads vrawb_ (disjoint from kcb_ just written; 2026-12-09 pruning) */
        vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, SR.pipe);
        vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, SR.pl, 0, 1, &dvv[t], 0, NULL);
        { struct { uint32_t channels, k, gp, cap; } pc = { (uint32_t) kdim, (uint32_t) conv_k, (uint32_t) p, (uint32_t) cap };
          vkCmdPushConstants(g->cb, SR.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
        vkCmdDispatch(g->cb, (uint32_t) ((kdim + VK_LANE_CONV_WG - 1) / VK_LANE_CONV_WG), 1u, 1u);
        graph_barrier(g->cb);
        vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, RN.pipe);
        vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, RN.pl, 0, 1, &drv[t], 0, NULL);
        { struct { uint32_t n, rows; float eps; uint32_t weighted; } pc = { (uint32_t) hd, (uint32_t) nkv, eps, 0u };
          vkCmdPushConstants(g->cb, RN.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
        vkCmdDispatch(g->cb, (uint32_t) nkv, 1u, 1u);
        /* no barrier: next position's SR-k reads krawb_ (disjoint; 2026-12-09 pruning) */
    }
    if (msg_mode) { /* sumx slot1 act -> sb_ (per-slot activation scales) */
        VkDescriptorSet ds_sxk;
        if (!graph_ds_alloc(g, g_dsl_sx, &ds_sxk)) { free(dkc); free(dck); free(dvv); free(drv); entry_unpin(eq); entry_unpin(ek); entry_unpin(ev); entry_unpin(eo); return 0; }
        { VkBuffer bufs[2] = { ab1_, sb_ }; graph_ds_write(ds_sxk, bufs, 2); }
        vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pipe_sx);
        vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl_sx, 0, 1, &ds_sxk, 0, NULL);
        { struct { uint32_t rows, nsub; } pc = { 1u, (uint32_t) (n_in / 16) };
          vkCmdPushConstants(g->cb, g_pl_sx, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
        vkCmdDispatch(g->cb, (uint32_t) ((n_in / 16 + 255) / 256), 1u, 1u);
        graph_barrier(g->cb);
    }
    /* single-token wk act -> kraw[slot]  (writes the CURRENT token into slot GP%CAP) */
    if (use_dgp && (dgp_mask & 1)) {
        VkDescriptorSet dbk;
        if (!btd_ready() || !graph_ds_alloc(g, BTD.dsl, &dbk)) { free(dkc); free(dck); free(dvv); free(drv); entry_unpin(eq); entry_unpin(ek); entry_unpin(ev); entry_unpin(eo); return 0; }
        { VkBuffer bufs[6] = { ek->w, ek->ws, msg_mode ? ab1_ : ab_, sb_, krawb_, (VkBuffer)(uintptr_t) gpb_h };
          graph_ds_write_off(dbk, bufs, (const VkDeviceSize[]){0,0,0,0,0,0}, 6); }
        vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, BTD.pipe);
        vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, BTD.pl, 0, 1, &dbk, 0, NULL);
        { struct { uint32_t n_rows, nblk, xbase, ybase, use_dgp; } pc = { (uint32_t) kdim, (uint32_t) (n_in / 32), 0u, 0u, 1u };
          vkCmdPushConstants(g->cb, BTD.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
        vkCmdDispatch(g->cb, (uint32_t) ((kdim + VK_LANE_ROWS_WG - 1) / VK_LANE_ROWS_WG), 1, 1);
    } else {
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.pl, 0, 1, &ds_bk, 0, NULL);
    { struct { uint32_t n_rows, nblk, xbase, ybase; } pc = { (uint32_t) kdim, (uint32_t) (n_in / 32), 0u, slot * (uint32_t) kdim };
      vkCmdPushConstants(g->cb, L.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, (uint32_t) ((kdim + VK_LANE_ROWS_WG - 1) / VK_LANE_ROWS_WG), 1, 1);
    }
    graph_barrier(g->cb);
    if (msg_mode) { /* sumx slot2 act -> sb_ (per-slot activation scales) */
        VkDescriptorSet ds_sxv;
        if (!graph_ds_alloc(g, g_dsl_sx, &ds_sxv)) { free(dkc); free(dck); free(dvv); free(drv); entry_unpin(eq); entry_unpin(ek); entry_unpin(ev); entry_unpin(eo); return 0; }
        { VkBuffer bufs[2] = { ab2_, sb_ }; graph_ds_write(ds_sxv, bufs, 2); }
        vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pipe_sx);
        vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl_sx, 0, 1, &ds_sxv, 0, NULL);
        { struct { uint32_t rows, nsub; } pc = { 1u, (uint32_t) (n_in / 16) };
          vkCmdPushConstants(g->cb, g_pl_sx, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
        vkCmdDispatch(g->cb, (uint32_t) ((n_in / 16 + 255) / 256), 1u, 1u);
        graph_barrier(g->cb);
    }
    /* bt wv act -> vraw[slot]  (writes the CURRENT token into slot GP%CAP) */
    if (use_dgp && (dgp_mask & 1)) {
        VkDescriptorSet dbv;
        if (!btd_ready() || !graph_ds_alloc(g, BTD.dsl, &dbv)) { free(dkc); free(dck); free(dvv); free(drv); entry_unpin(eq); entry_unpin(ek); entry_unpin(ev); entry_unpin(eo); return 0; }
        { VkBuffer bufs[6] = { ev->w, ev->ws, msg_mode ? ab2_ : ab_, sb_, vrawb_, (VkBuffer)(uintptr_t) gpb_h };
          graph_ds_write_off(dbv, bufs, (const VkDeviceSize[]){0,0,0,0,0,0}, 6); }
        vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, BTD.pipe); /* rebind: intervening dispatch may have bound another pipe */
        vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, BTD.pl, 0, 1, &dbv, 0, NULL);
        { struct { uint32_t n_rows, nblk, xbase, ybase, use_dgp; } pc = { (uint32_t) kdim, (uint32_t) (n_in / 32), 0u, 0u, 1u };
          vkCmdPushConstants(g->cb, BTD.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
        vkCmdDispatch(g->cb, (uint32_t) ((kdim + VK_LANE_ROWS_WG - 1) / VK_LANE_ROWS_WG), 1, 1);
    } else {
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.pl, 0, 1, &ds_bvv, 0, NULL);
    { struct { uint32_t n_rows, nblk, xbase, ybase; } pc = { (uint32_t) kdim, (uint32_t) (n_in / 32), 0u, slot * (uint32_t) kdim };
      vkCmdPushConstants(g->cb, L.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, (uint32_t) ((kdim + VK_LANE_ROWS_WG - 1) / VK_LANE_ROWS_WG), 1, 1);
    }
    graph_barrier(g->cb);
    /* conv GP (current) after wk/wv with slot GP%CAP = the current token */
    if (!(use_dgp && ((dgp_mask & 4) || kcb_snap))) {
        const int p = gp;
        vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, SR.pipe);
        VkDescriptorSet gp_dkc; int gp_ok = graph_ds_alloc(g, SR.dsl, &gp_dkc);
        if (gp_ok) { VkBuffer b[3] = { krawb_, kcw_, kcb_ }; const VkDeviceSize o[3] = { 0, 0, (VkDeviceSize) slot * (size_t) kdim * 4 };
          graph_ds_write_off(gp_dkc, b, o, 3); }
        vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, SR.pl, 0, 1, gp_ok ? &gp_dkc : &dkc[nwin - 1], 0, NULL);
        { struct { uint32_t channels, k, gp, cap; } pc = { (uint32_t) kdim, (uint32_t) conv_k, (uint32_t) p, (uint32_t) cap };
          vkCmdPushConstants(g->cb, SR.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
        vkCmdDispatch(g->cb, (uint32_t) ((kdim + VK_LANE_CONV_WG - 1) / VK_LANE_CONV_WG), 1u, 1u);
        graph_barrier(g->cb);
        vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, LC.pipe);
        vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, LC.pl, 0, 1, &dck[nwin - 1], 0, NULL);
        { struct { uint32_t nh, hd; float thr; uint32_t use_scale; } pc = { (uint32_t) nkv, (uint32_t) hd, 22.6274166f, 0u };
          vkCmdPushConstants(g->cb, LC.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
        vkCmdDispatch(g->cb, (uint32_t) nkv, 1u, 1u);
        graph_barrier(g->cb);
        vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, SR.pipe);
        vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, SR.pl, 0, 1, &dvv[nwin - 1], 0, NULL);
        { struct { uint32_t channels, k, gp, cap; } pc = { (uint32_t) kdim, (uint32_t) conv_k, (uint32_t) p, (uint32_t) cap };
          vkCmdPushConstants(g->cb, SR.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
        vkCmdDispatch(g->cb, (uint32_t) ((kdim + VK_LANE_CONV_WG - 1) / VK_LANE_CONV_WG), 1u, 1u);
        graph_barrier(g->cb);
        vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, RN.pipe);
        vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, RN.pl, 0, 1, &drv[nwin - 1], 0, NULL);
        { struct { uint32_t n, rows; float eps; uint32_t weighted; } pc = { (uint32_t) hd, (uint32_t) nkv, eps, 0u };
          vkCmdPushConstants(g->cb, RN.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
        vkCmdDispatch(g->cb, (uint32_t) nkv, 1u, 1u);
        graph_barrier(g->cb);
    } else {
        /* slice 7g-b device-gp current convs: slot addressed in-shader from gpb_h */
        VkDescriptorSet d1, d2, d3, d4;
        if (!srd_ready() || !lcdk_ready() || !rndk_ready() ||
            !graph_ds_alloc(g, SRD.dsl, &d1) || !graph_ds_alloc(g, LCDK.dsl, &d2) ||
            !graph_ds_alloc(g, SRD.dsl, &d3) || !graph_ds_alloc(g, RNDK.dsl, &d4)) {
            free(dkc); free(dck); free(dvv); free(drv);
            entry_unpin(eq); entry_unpin(ek); entry_unpin(ev); entry_unpin(eo); return 0; }
        { VkBuffer bufs[4] = { krawb_, kcw_, kcb_, (VkBuffer)(uintptr_t) gpb_h };
          graph_ds_write_off(d1, bufs, (const VkDeviceSize[]){0,0,0,0}, 4); }
        { VkBuffer bufs[3] = { kcb_, kcw_, (VkBuffer)(uintptr_t) gpb_h };
          graph_ds_write_off(d2, bufs, (const VkDeviceSize[]){0,0,0}, 3); }
        { VkBuffer bufs[4] = { vrawb_, vcw_, vcb_, (VkBuffer)(uintptr_t) gpb_h };
          graph_ds_write_off(d3, bufs, (const VkDeviceSize[]){0,0,0,0}, 4); }
        { VkBuffer bufs[4] = { vcb_, wb_, vcb_, (VkBuffer)(uintptr_t) gpb_h };
          graph_ds_write_off(d4, bufs, (const VkDeviceSize[]){0,0,0,0}, 4); }
        if (!(dgp_mask & 16)) /* 16 = disable this op (bisect) */ { vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, SRD.pipe);
        vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, SRD.pl, 0, 1, &d1, 0, NULL);
        { struct { uint32_t channels, k, cap, out_ring; } pc = { (uint32_t) kdim, (uint32_t) conv_k, (uint32_t) cap, 1u };
          vkCmdPushConstants(g->cb, SRD.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
        vkCmdDispatch(g->cb, (uint32_t) ((kdim + VK_LANE_CONV_WG - 1) / VK_LANE_CONV_WG), 1u, 1u); }
        graph_barrier(g->cb);
        if (!(dgp_mask & 32)) /* 32 = disable this op (bisect) */ { vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, LCDK.pipe);
        vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, LCDK.pl, 0, 1, &d2, 0, NULL);
        { struct { uint32_t nh; uint32_t hd; float thr; uint32_t use_scale; uint32_t use_dgp; } pc =
              { (uint32_t) nkv, (uint32_t) hd, 22.6274166f, 0u, 1u };
          vkCmdPushConstants(g->cb, LCDK.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
        vkCmdDispatch(g->cb, (uint32_t) nkv, 1u, 1u); }
        graph_barrier(g->cb);
        if (!(dgp_mask & 64)) /* 64 = disable this op (bisect) */ { vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, SRD.pipe);
        vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, SRD.pl, 0, 1, &d3, 0, NULL);
        { struct { uint32_t channels, k, cap, out_ring; } pc = { (uint32_t) kdim, (uint32_t) conv_k, (uint32_t) cap, 1u };
          vkCmdPushConstants(g->cb, SRD.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
        vkCmdDispatch(g->cb, (uint32_t) ((kdim + VK_LANE_CONV_WG - 1) / VK_LANE_CONV_WG), 1u, 1u); }
        graph_barrier(g->cb);
        if (!(dgp_mask & 128)) /* 128 = disable this op (bisect) */ { vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, RNDK.pipe);
        vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, RNDK.pl, 0, 1, &d4, 0, NULL);
        { struct { uint32_t n, rows; float eps; uint32_t weighted; uint32_t use_dgp; } pc =
            { (uint32_t) hd, (uint32_t) nkv, eps, 0u, 1u };
          vkCmdPushConstants(g->cb, RNDK.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
        vkCmdDispatch(g->cb, (uint32_t) nkv, 1u, 1u); }
        graph_barrier(g->cb);
    }
    free(dkc); free(dck); free(dvv); free(drv);
    wubu_vk_graph_rec_ts_mid(g, 4); /* TS: pre-attn (qkv+relb+conv-setup) ends */
    /* attn_ring q + kc/vc rings -> aob */
    if (use_dgp && ((dgp_mask & 8) || kcb_snap)) {
        VkDescriptorSet dav;
        if (!ard_ready() || !graph_ds_alloc(g, ARD.dsl, &dav)) { entry_unpin(eq); entry_unpin(ek); entry_unpin(ev); entry_unpin(eo); return 0; }
        { VkBuffer bufs[7] = { qb_, kcb_, vcb_, bib_, sib_, aob_, (VkBuffer)(uintptr_t) gpb_h };
          graph_ds_write_off(dav, bufs, (const VkDeviceSize[]){0,0,0,0,0,0,0}, 7); }
        vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, ARD.pipe);
        vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, ARD.pl, 0, 1, &dav, 0, NULL);
        { struct { uint32_t nh, hd, kdim, kvh_stride, ext, cap; } pc =
            { (uint32_t) nh, (uint32_t) hd, (uint32_t) kdim, (uint32_t) (nh / nkv), 1024u, (uint32_t) cap };
          vkCmdPushConstants(g->cb, ARD.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
        vkCmdDispatch(g->cb, (uint32_t) nh, 1u, 1u);
    } else {
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, AR.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, AR.pl, 0, 1, &ds_av, 0, NULL);
    { struct { uint32_t nh, hd, kdim, nkey, kvh_stride, gp, jlo, ext, cap; } pc =
        { (uint32_t) nh, (uint32_t) hd, (uint32_t) kdim, (uint32_t) nkey, (uint32_t) (nh / nkv), (uint32_t) gp, (uint32_t) jlo, 1024u, (uint32_t) cap };
      vkCmdPushConstants(g->cb, AR.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, (uint32_t) nh, 1u, 1u);
    }
    graph_barrier(g->cb); /* attn sub-bracket dropped 2026-12-09 (54us measured) */
    if (stop_before_wo) {
        if (attn_out_buf) *attn_out_buf = (uint64_t) (uintptr_t) aob_;
        if (out_buf) *out_buf = (uint64_t) (uintptr_t) aob_;
        if (!graph_pin(g, eq) || !graph_pin(g, ek) || !graph_pin(g, ev) || !graph_pin(g, eo) || (has_relbias && !graph_pin(g, erel)) || (has_sinkbt && !graph_pin(g, esink))) return 0; /* relbias entries owned by graph too (2026-12-09) */
        g->e_q = eq; g->e_k = ek; g->e_v = ev; g->e_o = eo;
        g->n_in = n_in; g->n_rows = n_orows; g->rows_tok = 1;
        g->eps = eps; g->weighted = norm_w != NULL;
        return 1;
    }
    /* sumx aob -> sb2 */
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pipe_sx);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl_sx, 0, 1, &ds_sx2, 0, NULL);
    { struct { uint32_t rows, nsub; } pc = { 1u, (uint32_t) (qdim / 16) };
      vkCmdPushConstants(g->cb, g_pl_sx, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, (uint32_t) ((qdim / 16 + 255) / 256), 1u, 1u);
    graph_barrier(g->cb);
    /* bt wo aob -> ob */
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.pl, 0, 1, &ds_bo, 0, NULL);
    { struct { uint32_t n_rows, nblk, xbase, ybase; } pc = { (uint32_t) n_orows, (uint32_t) (qdim / 32), 0u, 0u };
      vkCmdPushConstants(g->cb, L.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, (uint32_t) ((n_orows + VK_LANE_ROWS_WG - 1) / VK_LANE_ROWS_WG), 1, 1);
    if (!graph_pin(g, eq) || !graph_pin(g, ek) || !graph_pin(g, ev) || !graph_pin(g, eo) || (has_relbias && !graph_pin(g, erel)) || (has_sinkbt && !graph_pin(g, esink))) return 0; /* relbias entries owned by graph too (2026-12-09) */
    g->e_q = eq; g->e_k = ek; g->e_v = ev; g->e_o = eo;
    g->n_in = n_in; g->n_rows = n_orows; g->rows_tok = 1;
    g->eps = eps; g->weighted = norm_w != NULL;
    if (out_buf) *out_buf = (uint64_t) (uintptr_t) ob_;
    return 1;
}

/* Standalone attn2 graph (legacy): begin + body + end; replay() compatible. */
int wubu_vk_graph_record_attn2(vk_graph_t *g, int64_t tid_q, const void *rows_q, int ty_q,
                               int64_t tid_k, const void *rows_k, int ty_k,
                               int64_t tid_v, const void *rows_v, int ty_v,
                               int64_t tid_o, const void *rows_o, int ty_o, int n_orows,
                               const float *norm_w, const float *q_clip, float eps, int n_in,
                               int nh, int hd, int nkv, int gp, int cap, int conv_k,
                               const float *k_conv_w, const float *v_conv_w,
                               const float *K_hist, const float *V_hist,
                               const float *bias_host, const float *sink_host)
{
    if (!g || g->recorded) return 0;
    if (!wubu_vk_graph_begin(g)) return 0;
    if (!graph_attn2_body(g, tid_q, rows_q, ty_q, tid_k, rows_k, ty_k, tid_v, rows_v, ty_v,
                          tid_o, rows_o, ty_o, n_orows, norm_w, q_clip, eps, n_in,
                          nh, hd, nkv, gp, cap, conv_k, k_conv_w, v_conv_w,
                          K_hist, V_hist, bias_host, sink_host, 0, NULL, 0, NULL, 0, 0, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, 0, NULL, 0, NULL, NULL, 0, 0, NULL, 0, 0, NULL, 0, NULL, NULL, 0, 0, 0)) return 0;
    return wubu_vk_graph_end(g);
}
/* Append-form attn2 (slice 6f): record into an OPEN graph CB. xb_in=0 allocates own input
 * (standalone replay compat); *out_buf (if nonnull) receives the output buffer handle. */
int wubu_vk_graph_rec_attn2(vk_graph_t *g, int64_t tid_q, const void *rows_q, int ty_q,
                            int64_t tid_k, const void *rows_k, int ty_k,
                            int64_t tid_v, const void *rows_v, int ty_v,
                            int64_t tid_o, const void *rows_o, int ty_o, int n_orows,
                            const float *norm_w, const float *q_clip, float eps, int n_in,
                            int nh, int hd, int nkv, int gp, int cap, int conv_k,
                            const float *k_conv_w, const float *v_conv_w,
                            const float *K_hist, const float *V_hist,
                            const float *bias_host, const float *sink_host,
                            uint64_t xb_in, uint64_t *out_buf)
{
    if (!g || g->recorded) return 0;
    return graph_attn2_body(g, tid_q, rows_q, ty_q, tid_k, rows_k, ty_k, tid_v, rows_v, ty_v,
                            tid_o, rows_o, ty_o, n_orows, norm_w, q_clip, eps, n_in,
                            nh, hd, nkv, gp, cap, conv_k, k_conv_w, v_conv_w,
                            K_hist, V_hist, bias_host, sink_host, xb_in, out_buf, 0, NULL, 0, 0, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, 0, NULL, 0, NULL, NULL, 0, 0, NULL, 0, 0, NULL, 0, NULL, NULL, 0, 0, 0);
}

/* ---- GPU loop message gate (overhaul slice 5): in2_message_gate in one dispatch. */
/* One banked resident matrix triple: exact-size (down,forget,msgp) key. The engine cycles all
 * 48 layer visits per token, so the matrices stay resident instead of re-uploading per call. */
typedef struct {
    const float *dk, *fk, *gk; int d, rank; uint32_t fpk;
    VkBuffer db, fb, gb; VkDeviceMemory dbm, fbm, gbm; float *dp, *fp, *gp_;
    VkDescriptorSet ds;
} wubu_vk_msggate_bank;

static struct {
    VkDescriptorSetLayout dsl; VkDescriptorPool pool; VkDescriptorSet ds;
    VkPipelineLayout pl; VkPipeline pipe;
    VkBuffer hb, mb, db, fb, gb, ob; VkDeviceMemory hbm, mbm, dbm, fbm, gbm, obm;
    float *hp, *mp, *dp, *fp, *gp_, *op;
    int ready, failed;
    /* Banked resident matrices: one exact-size triple per (down,forget,msgp) key -- the engine cycles all
     * 48 layer visits per token, so per-call re-upload (~4.7MB) was the msggate tax. Spill = legacy buffers. */
    wubu_vk_msggate_bank banks[48];
    int nbank;
} MG;
int mg_ready(void)
{
    if (MG.ready) return 1;
    if (MG.failed) return 0;
    if (!wubu_vk_ds_layout(&MG.dsl, 6)) { MG.failed = 1; return 0; }
    if (!wubu_vk_kernel2("shaders/msggate.spv", MG.dsl, 12, &MG.pl, &MG.pipe)) { MG.failed = 1; return 0; }
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6 };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = 49; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;   /* 1 legacy + 48 bank sets */
    if (vkCreateDescriptorPool(L.dev, &dpi, NULL, &MG.pool) != VK_SUCCESS) { MG.failed = 1; return 0; }
    if (!wubu_vk_ds_make(MG.pool, MG.dsl, &MG.ds)) { MG.failed = 1; return 0; }
    const VkMemoryPropertyFlags hp = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (!buf_make((VkDeviceSize) 8192 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &MG.hb, &MG.hbm, (void **) &MG.hp) ||
        !buf_make((VkDeviceSize) 8192 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &MG.mb, &MG.mbm, (void **) &MG.mp) ||
        !buf_make((VkDeviceSize) 512 * 2 * 8192 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &MG.db, &MG.dbm, (void **) &MG.dp) ||
        !buf_make((VkDeviceSize) 8192 * 512 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &MG.fb, &MG.fbm, (void **) &MG.fp) ||
        !buf_make((VkDeviceSize) 8192 * 512 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &MG.gb, &MG.gbm, (void **) &MG.gp_) ||
        !buf_make((VkDeviceSize) 8192 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &MG.ob, &MG.obm, (void **) &MG.op)) { MG.failed = 1; return 0; }
    { VkBuffer bufs[6] = { MG.hb, MG.mb, MG.db, MG.fb, MG.gb, MG.ob }; wubu_vk_ds_pool_set(&MG.pool, MG.dsl, &MG.ds, bufs, 6); }
    MG.ready = 1;
    return 1;
}
int wubu_vk_msggate_inner(const float *h, const float *message, const float *down, const float *forget,
                                 const float *msgp, int d, int rank, float eps, float *out)
{
    g_vk_tag = T_MSG;
    if (!wubu_vk_ready() || !act_ready() || !mg_ready()) return 0;
    if (d <= 0 || d > 8192 || rank <= 0 || rank > 512) return 0;
    memcpy(MG.hp, h, sizeof(float) * (size_t) d);
    memcpy(MG.mp, message, sizeof(float) * (size_t) d);
    /* Bank lookup: key = (down,forget,msgp ptrs, d, rank, sampled-content fingerprint). Hit skips the
     * ~4.7MB matrix re-upload; miss banks exact-size buffers (table full -> legacy spill buffers). */
    const size_t ndn = (size_t) rank * 2u * (size_t) d, nfr = (size_t) d * (size_t) rank;
    uint32_t fp_; { uint32_t a,b,c,e; memcpy(&a, down, 4); memcpy(&b, down + ndn - 1, 4); memcpy(&c, forget, 4); memcpy(&e, msgp + nfr - 1, 4); fp_ = a*31u + b*17u + c*101u + e*13u; }
    VkDescriptorSet use_ds = MG.ds;
    int bslot = -1;
    for (int i = 0; i < MG.nbank; ++i) { wubu_vk_msggate_bank *B = &MG.banks[i];
        if (B->dk == down && B->fk == forget && B->gk == msgp && B->d == d && B->rank == rank && B->fpk == fp_) { bslot = i; break; } }
    if (bslot < 0 && MG.nbank < 48) {
        const VkMemoryPropertyFlags hp = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        wubu_vk_msggate_bank *B = &MG.banks[MG.nbank];
        memset(B, 0, sizeof *B);
        if (buf_make((VkDeviceSize) ndn * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &B->db, &B->dbm, (void **) &B->dp) &&
            buf_make((VkDeviceSize) nfr * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &B->fb, &B->fbm, (void **) &B->fp) &&
            buf_make((VkDeviceSize) nfr * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &B->gb, &B->gbm, (void **) &B->gp_) &&
            wubu_vk_ds_make(MG.pool, MG.dsl, &B->ds)) {
            memcpy(B->dp, down, sizeof(float) * ndn);
            memcpy(B->fp, forget, sizeof(float) * nfr);
            memcpy(B->gp_, msgp, sizeof(float) * nfr);
            VkBuffer bufs[6] = { MG.hb, MG.mb, B->db, B->fb, B->gb, MG.ob };
            wubu_vk_ds_pool_set(&MG.pool, MG.dsl, &B->ds, bufs, 6);
            B->dk = down; B->fk = forget; B->gk = msgp; B->d = d; B->rank = rank; B->fpk = fp_;
            bslot = MG.nbank++;
        }
    }
    if (bslot >= 0) use_ds = MG.banks[bslot].ds;
    else {   /* spill: legacy single buffers, per-call upload (correct, slower) */
        memcpy(MG.dp, down, sizeof(float) * ndn);
        memcpy(MG.fp, forget, sizeof(float) * nfr);
        memcpy(MG.gp_, msgp, sizeof(float) * nfr);
    }
    struct { uint32_t d, rank; float eps; } pc = { (uint32_t) d, (uint32_t) rank, eps };
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(A.cb, &bi);
    vkCmdBindPipeline(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, MG.pipe);
    vkCmdBindDescriptorSets(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, MG.pl, 0, 1, &use_ds, 0, NULL);
    vkCmdPushConstants(A.cb, MG.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
    vkCmdDispatch(A.cb, 1u, 1u, 1u);
    vkEndCommandBuffer(A.cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &A.cb;
    vkResetFences(L.dev, 1, &A.fence);
    ++g_vk_subs; if (vk_submit_locked(&si, A.fence) != VK_SUCCESS) return 0;
    if (vk_counted_wait(L.dev, 1, &A.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return 0;
    memcpy(out, MG.op, sizeof(float) * (size_t) d);
    return 1;
}
int wubu_vk_msggate(const float *h, const float *message, const float *down, const float *forget,
                    const float *msgp, int d, int rank, float eps, float *out)
{
    pthread_mutex_lock(&g_vk_lane_mtx);
    const int rc = wubu_vk_msggate_inner(h, message, down, forget, msgp, d, rank, eps, out);
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}

/* ---- GPU mix/messages attention (overhaul slice 5b): in2_mix core over pre-normed streams. */
static struct {
    VkDescriptorSetLayout dsl; VkDescriptorPool pool; VkDescriptorSet ds;
    VkPipelineLayout pl; VkPipeline pipe;
    VkBuffer nb, qb, ob; VkDeviceMemory nbm, qbm, obm;
    float *np, *qp, *op;
    int ready, failed;
} MX;
int mx_ready(void)
{
    if (MX.ready) return 1;
    if (MX.failed) return 0;
    if (!wubu_vk_ds_layout(&MX.dsl, 3)) { MX.failed = 1; return 0; }
    if (!wubu_vk_kernel2("shaders/mixattn.spv", MX.dsl, 12, &MX.pl, &MX.pipe)) { MX.failed = 1; return 0; }
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(L.dev, &dpi, NULL, &MX.pool) != VK_SUCCESS) { MX.failed = 1; return 0; }
    if (!wubu_vk_ds_make(MX.pool, MX.dsl, &MX.ds)) { MX.failed = 1; return 0; }
    const VkMemoryPropertyFlags hp = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (!buf_make((VkDeviceSize) 64 * 8192 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &MX.nb, &MX.nbm, (void **) &MX.np) ||
        !buf_make((VkDeviceSize) 64 * 8192 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &MX.qb, &MX.qbm, (void **) &MX.qp) ||
        !buf_make((VkDeviceSize) 64 * 8192 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &MX.ob, &MX.obm, (void **) &MX.op)) { MX.failed = 1; return 0; }
    { VkBuffer bufs[3] = { MX.nb, MX.qb, MX.ob }; wubu_vk_ds_pool_set(&MX.pool, MX.dsl, &MX.ds, bufs, 3); }
    MX.ready = 1;
    return 1;
}
int wubu_vk_mixattn_inner(const float *streams_nr, const float *queries, int n, int nq, int d, float *out)
{
    g_vk_tag = T_MSG;
    if (!wubu_vk_ready() || !act_ready() || !mx_ready()) return 0;
    if (n <= 0 || n > 64 || nq <= 0 || nq > 64 || d <= 0 || d > 8192) return 0;
    memcpy(MX.np, streams_nr, sizeof(float) * (size_t) n * (size_t) d);
    memcpy(MX.qp, queries, sizeof(float) * (size_t) nq * (size_t) d);
    struct { uint32_t n, nq, d; } pc = { (uint32_t) n, (uint32_t) nq, (uint32_t) d };
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(A.cb, &bi);
    vkCmdBindPipeline(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, MX.pipe);
    vkCmdBindDescriptorSets(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, MX.pl, 0, 1, &MX.ds, 0, NULL);
    vkCmdPushConstants(A.cb, MX.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
    vkCmdDispatch(A.cb, (uint32_t) nq, 1u, 1u);
    vkEndCommandBuffer(A.cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &A.cb;
    vkResetFences(L.dev, 1, &A.fence);
    ++g_vk_subs; if (vk_submit_locked(&si, A.fence) != VK_SUCCESS) return 0;
    if (vk_counted_wait(L.dev, 1, &A.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return 0;
    memcpy(out, MX.op, sizeof(float) * (size_t) nq * (size_t) d);
    return 1;
}
int wubu_vk_mixattn(const float *streams_nr, const float *queries, int n, int nq, int d, float *out)
{
    pthread_mutex_lock(&g_vk_lane_mtx);
    const int rc = wubu_vk_mixattn_inner(streams_nr, queries, n, nq, d, out);
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}

/* ---- graph record ops (slice 5c): append ONE kernel dispatch into an OPEN graph CB.
 * Caller owns buffers; descriptor sets are allocated from the graph pool per call.
 *901 All take (buf, byte_offset) pairs so chains alias buffers without copies. */
int graph_rec_ds(vk_graph_t *g, VkDescriptorSetLayout dsl, VkDescriptorSet *ds)
{
    return graph_ds_alloc(g, dsl, ds);
}
int wubu_vk_graph_begin(vk_graph_t *g)
{
    if (!g || g->recorded) return 0;
    if (!g->dbb) { float *mp = NULL; g->dbb = graph_buf_impl(g, 64, 1, (float **) &mp); g->dbp = (uint32_t *) mp; if (g->dbp) g->dbp[0] = 0; } /* doorbell (7g-h): no alloc in token path after begin */
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    if (vkBeginCommandBuffer(g->cb, &bi) != VK_SUCCESS) return 0;
    if (g->ts_pool) { vkCmdWriteTimestamp(g->cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g->ts_pool, 0); g->ts_armed = 1; } /* reset is host-side in submit_io */
    return 1;
}
int wubu_vk_graph_end(vk_graph_t *g)
{
    if (!g || g->recorded) return 0;
    if (g->dbb) vkCmdFillBuffer(g->cb, g->dbb, 0, 4, 1); /* doorbell: last act, after every dispatch (7g-h) */
    if (g->ts_pool && g->ts_armed) { vkCmdWriteTimestamp(g->cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g->ts_pool, 1); g->ts_armed = 0; g->ts_done = 1; g->ts_rec = 1; }
    if (vkEndCommandBuffer(g->cb) != VK_SUCCESS) return 0;
    g->recorded = 1;
    return 1;
}
int wubu_vk_graph_rec_rmsnorm(vk_graph_t *g, uint64_t xb_, uint64_t xoff, uint64_t wb_, uint64_t woff,
                              uint64_t ob_, uint64_t ooff, int n, int rows, float eps, int weighted)
{
    VkBuffer xb = (VkBuffer)(uintptr_t) xb_, wb = (VkBuffer)(uintptr_t) wb_, ob = (VkBuffer)(uintptr_t) ob_;
    if (!g || !rn_ready()) return 0;
    VkDescriptorSet ds;
    if (!graph_rec_ds(g, RN.dsl, &ds)) return 0;
    { VkBuffer bufs[3] = { xb, wb, ob }; const VkDeviceSize offs[3] = { xoff, woff, ooff }; graph_ds_write_off(ds, bufs, offs, 3); }
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, RN.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, RN.pl, 0, 1, &ds, 0, NULL);
    struct { uint32_t n, rows; float eps; uint32_t weighted; } pc = { (uint32_t) n, (uint32_t) rows, eps, weighted ? 1u : 0u };
    vkCmdPushConstants(g->cb, RN.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
    vkCmdDispatch(g->cb, (uint32_t) rows, 1u, 1u);
    return 1;
}
int wubu_vk_graph_rec_msggate(vk_graph_t *g, uint64_t hb_, uint64_t hoff, uint64_t mb_, uint64_t moff,
                              uint64_t db_, uint64_t doff, uint64_t fb_, uint64_t foff,
                              uint64_t gb_, uint64_t goff, uint64_t ob_, uint64_t ooff,
                              int d, int rank, float eps)
{
    VkBuffer hb = (VkBuffer)(uintptr_t) hb_, mb = (VkBuffer)(uintptr_t) mb_, db = (VkBuffer)(uintptr_t) db_;
    VkBuffer fb = (VkBuffer)(uintptr_t) fb_, gb = (VkBuffer)(uintptr_t) gb_, ob = (VkBuffer)(uintptr_t) ob_;
    if (!g || !mg_ready()) return 0;
    VkDescriptorSet ds;
    if (!graph_rec_ds(g, MG.dsl, &ds)) return 0;
    { VkBuffer bufs[6] = { hb, mb, db, fb, gb, ob }; const VkDeviceSize offs[6] = { hoff, moff, doff, foff, goff, ooff }; graph_ds_write_off(ds, bufs, offs, 6); }
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, MG.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, MG.pl, 0, 1, &ds, 0, NULL);
    struct { uint32_t d, rank; float eps; } pc = { (uint32_t) d, (uint32_t) rank, eps };
    vkCmdPushConstants(g->cb, MG.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
    vkCmdDispatch(g->cb, 1u, 1u, 1u);
    return 1;
}
/* ---- wide msggate (3 dispatches; Strata loop-controller shape, 2026-12-09) ---- */
static struct { VkDescriptorSetLayout dsl; VkPipelineLayout pl; VkPipeline pipe; int ready, failed; } MGW1, MGW2, MGW3;
int mgw_ready(void)
{
    if (MGW1.ready) return 1;
    if (MGW1.failed) return 0;
    if (!wubu_vk_ds_layout(&MGW1.dsl, 3) || !wubu_vk_kernel2("shaders/msggate_scales.spv", MGW1.dsl, 8, &MGW1.pl, &MGW1.pipe) ||
        !wubu_vk_ds_layout(&MGW2.dsl, 5) || !wubu_vk_kernel2("shaders/msggate_g.spv", MGW2.dsl, 8, &MGW2.pl, &MGW2.pipe) ||
        !wubu_vk_ds_layout(&MGW3.dsl, 6) || !wubu_vk_kernel2("shaders/msggate_gate.spv", MGW3.dsl, 8, &MGW3.pl, &MGW3.pipe)) { MGW1.failed = 1; return 0; }
    MGW1.ready = 1;
    return 1;
}
int wubu_vk_graph_rec_msggate_wide(vk_graph_t *g, uint64_t hb_, uint64_t hoff, uint64_t mb_, uint64_t moff,
                                   uint64_t db_, uint64_t doff, uint64_t fb_, uint64_t foff,
                                   uint64_t gb_, uint64_t goff, uint64_t ob_, uint64_t ooff,
                                   int d, int rank, float eps)
{
    VkBuffer hb = (VkBuffer)(uintptr_t) hb_, mb = (VkBuffer)(uintptr_t) mb_, db = (VkBuffer)(uintptr_t) db_;
    VkBuffer fb = (VkBuffer)(uintptr_t) fb_, gb = (VkBuffer)(uintptr_t) gb_, ob = (VkBuffer)(uintptr_t) ob_;
    if (!g || !g->cb || !mgw_ready() || d <= 0 || rank <= 0) return 0;
    VkBuffer scb = graph_buf_impl(g, 64, 0, NULL);
    VkBuffer gbuf = graph_buf_impl(g, (VkDeviceSize) rank * 4, 0, NULL);
    if (!scb || !gbuf) return 0;
    VkDescriptorSet ds;
    if (!graph_rec_ds(g, MGW1.dsl, &ds)) return 0;
    { VkBuffer bufs[3] = { hb, mb, scb }; const VkDeviceSize offs[3] = { hoff, moff, 0 }; graph_ds_write_off(ds, bufs, offs, 3); }
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, MGW1.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, MGW1.pl, 0, 1, &ds, 0, NULL);
    { struct { uint32_t d; float eps; } pc = { (uint32_t) d, eps };
      vkCmdPushConstants(g->cb, MGW1.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, 1u, 1u, 1u);
    graph_barrier(g->cb);
    if (!graph_rec_ds(g, MGW2.dsl, &ds)) return 0;
    { VkBuffer bufs[5] = { hb, mb, db, scb, gbuf }; const VkDeviceSize offs[5] = { hoff, moff, doff, 0, 0 }; graph_ds_write_off(ds, bufs, offs, 5); }
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, MGW2.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, MGW2.pl, 0, 1, &ds, 0, NULL);
    { struct { uint32_t d, rank; } pc = { (uint32_t) d, (uint32_t) rank };
      vkCmdPushConstants(g->cb, MGW2.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, (uint32_t) rank, 1u, 1u);
    graph_barrier(g->cb);
    if (!graph_rec_ds(g, MGW3.dsl, &ds)) return 0;
    { VkBuffer bufs[6] = { hb, mb, fb, gb, gbuf, ob }; const VkDeviceSize offs[6] = { hoff, moff, foff, goff, 0, ooff }; graph_ds_write_off(ds, bufs, offs, 6); }
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, MGW3.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, MGW3.pl, 0, 1, &ds, 0, NULL);
    { struct { uint32_t d, rank; } pc = { (uint32_t) d, (uint32_t) rank };
      vkCmdPushConstants(g->cb, MGW3.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, (uint32_t) ((d + 255) / 256), 1u, 1u);
    return 1;
}
/* ---- device router + expo derive (whole-token T3, 2026-12-09): router.comp (exact f32
 * W, CPU-order topk) and router_expo.comp recorded into an open graph CB, so routing and
 * expo derivation happen on-GPU between prep and segment with no host seam. ---- */
static struct { VkDescriptorSetLayout dsl; VkPipelineLayout pl; VkPipeline pipe; int ready, failed; } RTR, REX;
int rtr_ready(void)
{
    if (RTR.ready) return 1;
    if (RTR.failed) return 0;
    if (!wubu_vk_ds_layout(&RTR.dsl, 5) || !wubu_vk_kernel2("shaders/router.spv", RTR.dsl, 8, &RTR.pl, &RTR.pipe) ||
        !wubu_vk_ds_layout(&REX.dsl, 8) || !wubu_vk_kernel2("shaders/router_expo.spv", REX.dsl, 8, &REX.pl, &REX.pipe)) { RTR.failed = 1; return 0; }
    RTR.ready = 1;
    return 1;
}
int wubu_vk_graph_rec_router(vk_graph_t *g, uint64_t xb_, uint64_t xoff, uint64_t wb_, uint64_t woff,
                             uint64_t bb_, uint64_t boff, uint64_t ib_, uint64_t ioff,
                             uint64_t ob_, uint64_t ooff, int n_expert, int d_model, int top_k,
                             float scale, int use_bias)
{
    VkBuffer xb = (VkBuffer)(uintptr_t) xb_, wb = (VkBuffer)(uintptr_t) wb_, bb = (VkBuffer)(uintptr_t) bb_;
    VkBuffer ib = (VkBuffer)(uintptr_t) ib_, ob = (VkBuffer)(uintptr_t) ob_;
    if (!g || !g->cb || !rtr_ready() || n_expert <= 0 || n_expert > 256 || d_model <= 0 || top_k <= 0 || top_k > 64) return 0;
    VkDescriptorSet ds;
    if (!graph_rec_ds(g, RTR.dsl, &ds)) return 0;
    { VkBuffer bufs[5] = { xb, wb, bb, ib, ob }; const VkDeviceSize offs[5] = { xoff, woff, boff, ioff, ooff }; graph_ds_write_off(ds, bufs, offs, 5); }
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, RTR.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, RTR.pl, 0, 1, &ds, 0, NULL);
    { struct { uint32_t n_expert, d_model, top_k; float scale; uint32_t use_bias; } pc =
        { (uint32_t) n_expert, (uint32_t) d_model, (uint32_t) top_k, scale, use_bias ? 1u : 0u };
      vkCmdPushConstants(g->cb, RTR.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, 1u, 1u, 1u);
    return 1;
}
int wubu_vk_graph_rec_router_expo(vk_graph_t *g, uint64_t ib_, uint64_t ioff, uint64_t wtb_, uint64_t wtoff,
                                  uint64_t gsb_, uint64_t gsoff, uint64_t dsb_, uint64_t dsoff,
                                  uint64_t guexb_, uint64_t guexoff, uint64_t dnexb_, uint64_t dnexoff,
                                  uint64_t escb_, uint64_t escoff, uint64_t wtsb_, uint64_t wtsoff,
                                  int topk, int dff, int d, int use_gs, int use_ds)
{
    VkBuffer ib = (VkBuffer)(uintptr_t) ib_, wtb = (VkBuffer)(uintptr_t) wtb_;
    VkBuffer gsb = (VkBuffer)(uintptr_t) gsb_, dsb = (VkBuffer)(uintptr_t) dsb_;
    VkBuffer guexb = (VkBuffer)(uintptr_t) guexb_, dnexb = (VkBuffer)(uintptr_t) dnexb_;
    VkBuffer escb = (VkBuffer)(uintptr_t) escb_, wtsb = (VkBuffer)(uintptr_t) wtsb_;
    if (!g || !g->cb || !rtr_ready() || topk <= 0 || dff <= 0 || d <= 0) return 0;
    VkDescriptorSet ds;
    if (!graph_rec_ds(g, REX.dsl, &ds)) return 0;
    { VkBuffer bufs[8] = { ib, wtb, gsb, dsb, guexb, dnexb, escb, wtsb };
      const VkDeviceSize offs[8] = { ioff, wtoff, gsoff, dsoff, guexoff, dnexoff, escoff, wtsoff };
      graph_ds_write_off(ds, bufs, offs, 8); }
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, REX.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, REX.pl, 0, 1, &ds, 0, NULL);
    { struct { uint32_t topk, dff, d, use_gs, use_ds; } pc =
        { (uint32_t) topk, (uint32_t) dff, (uint32_t) d, use_gs ? 1u : 0u, use_ds ? 1u : 0u };
      vkCmdPushConstants(g->cb, REX.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, 1u, 1u, 1u);
    return 1;
}
/* ---- msgs assembly (T5 whole-token enabler): in2_messages scores + softmax mix,
 * recorded so core-pass msgs are produced on-device from the pass bank. ---- */
static struct { VkDescriptorSetLayout dsl; VkPipelineLayout pl; VkPipeline pipe; int ready, failed; } MSC, MMX;
int msc_ready(void)
{
    if (MSC.ready) return 1;
    if (MSC.failed) return 0;
    if (!wubu_vk_ds_layout(&MSC.dsl, 3) || !wubu_vk_kernel2("shaders/msgscore.spv", MSC.dsl, 8, &MSC.pl, &MSC.pipe) ||
        !wubu_vk_ds_layout(&MMX.dsl, 3) || !wubu_vk_kernel2("shaders/msgmix.spv", MMX.dsl, 8, &MMX.pl, &MMX.pipe)) { MSC.failed = 1; return 0; }
    MSC.ready = 1;
    return 1;
}
int wubu_vk_graph_rec_msgscore(vk_graph_t *g, uint64_t nrb_, uint64_t qb_, uint64_t scb_, int n_src, int d)
{
    VkBuffer nrb = (VkBuffer)(uintptr_t) nrb_, qb = (VkBuffer)(uintptr_t) qb_, scb = (VkBuffer)(uintptr_t) scb_;
    if (!g || !g->cb || !msc_ready() || n_src <= 0 || n_src > 64 || d <= 0) return 0;
    VkDescriptorSet ds;
    if (!graph_rec_ds(g, MSC.dsl, &ds)) return 0;
    { VkBuffer bufs[3] = { nrb, qb, scb }; const VkDeviceSize offs[3] = { 0, 0, 0 }; graph_ds_write_off(ds, bufs, offs, 3); }
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, MSC.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, MSC.pl, 0, 1, &ds, 0, NULL);
    { struct { uint32_t n_src, d; float inv; } pc = { (uint32_t) n_src, (uint32_t) d, 1.0f / sqrtf((float) d) };
      vkCmdPushConstants(g->cb, MSC.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, (uint32_t) ((4 * n_src + 255) / 256), 1u, 1u);
    return 1;
}
int wubu_vk_graph_rec_msgmix(vk_graph_t *g, uint64_t nrb_, uint64_t scb_, uint64_t ob_, int n_src, int d)
{
    VkBuffer nrb = (VkBuffer)(uintptr_t) nrb_, scb = (VkBuffer)(uintptr_t) scb_, ob = (VkBuffer)(uintptr_t) ob_;
    if (!g || !g->cb || !msc_ready() || n_src <= 0 || n_src > 64 || d <= 0) return 0;
    VkDescriptorSet ds;
    if (!graph_rec_ds(g, MMX.dsl, &ds)) return 0;
    { VkBuffer bufs[3] = { nrb, scb, ob }; const VkDeviceSize offs[3] = { 0, 0, 0 }; graph_ds_write_off(ds, bufs, offs, 3); }
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, MMX.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, MMX.pl, 0, 1, &ds, 0, NULL);
    { struct { uint32_t n_src, d; } pc = { (uint32_t) n_src, (uint32_t) d };
      vkCmdPushConstants(g->cb, MMX.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, (uint32_t) ((4 * d + 255) / 256), 1u, 1u);
    return 1;
}
int wubu_vk_graph_rec_mixattn(vk_graph_t *g, uint64_t nb_, uint64_t noff, uint64_t qb_, uint64_t qoff,
                              uint64_t ob_, uint64_t ooff, int n, int nq, int d)
{
    VkBuffer nb = (VkBuffer)(uintptr_t) nb_, qb = (VkBuffer)(uintptr_t) qb_, ob = (VkBuffer)(uintptr_t) ob_;
    if (!g || !mx_ready()) return 0;
    VkDescriptorSet ds;
    if (!graph_rec_ds(g, MX.dsl, &ds)) return 0;
    { VkBuffer bufs[3] = { nb, qb, ob }; const VkDeviceSize offs[3] = { noff, qoff, ooff }; graph_ds_write_off(ds, bufs, offs, 3); }
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, MX.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, MX.pl, 0, 1, &ds, 0, NULL);
    struct { uint32_t n, nq, d; } pc = { (uint32_t) n, (uint32_t) nq, (uint32_t) d };
    vkCmdPushConstants(g->cb, MX.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
    vkCmdDispatch(g->cb, (uint32_t) nq, 1u, 1u);
    return 1;
}
int wubu_vk_graph_rec_sumx(vk_graph_t *g, uint64_t xb_, uint64_t xoff, uint64_t sb_, uint64_t soff, int rows, int n)
{
    VkBuffer xb = (VkBuffer)(uintptr_t) xb_, sb = (VkBuffer)(uintptr_t) sb_;
    if (!g || !sx_ready()) return 0;
    VkDescriptorSet ds;
    if (!graph_rec_ds(g, g_dsl_sx, &ds)) return 0;
    { VkBuffer bufs[2] = { xb, sb }; const VkDeviceSize offs[2] = { xoff, soff }; graph_ds_write_off(ds, bufs, offs, 2); }
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pipe_sx);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl_sx, 0, 1, &ds, 0, NULL);
    struct { uint32_t rows, nsub; } pc = { (uint32_t) rows, (uint32_t) (n / 16) };
    vkCmdPushConstants(g->cb, g_pl_sx, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
    vkCmdDispatch(g->cb, (uint32_t) (((size_t) rows * (size_t) (n / 16) + 255) / 256), 1u, 1u);
    return 1;
}
/* Graph MoE gate_up record (slice 6a): guact dispatch bound to get-or-upload entry.
 * expo buffer is graph-owned HOST memory: caller rewrites expert rows between replays
 * (routing changes per token; descriptor set unchanged). x/esc buffers are caller-owned. */
static VkPipeline g_pipe_guact3;
VkPipeline pipe_guact3(void) {
    if (g_pipe_guact3) return g_pipe_guact3;
    if (!g_pl_guact) { if (!pipe_guact()) return VK_NULL_HANDLE; }
    VkShaderModule sh = load_spv("shaders/iq2xs_guact.spv");
    if (sh == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = sh; cpi.stage.pName = "main";
    cpi.layout = g_pl_guact;
    if (vkCreateComputePipelines(L.dev, VK_NULL_HANDLE, 1, &cpi, NULL, &g_pipe_guact3) != VK_SUCCESS) return VK_NULL_HANDLE;
    return g_pipe_guact3;
}
static VkPipeline g_pipe_guact2;
VkPipeline pipe_guact2(void) {
    if (g_pipe_guact2) return g_pipe_guact2;
    if (!g_pl_guact) { if (!pipe_guact()) return VK_NULL_HANDLE; }
    VkShaderModule sh = load_spv("shaders/iq2xxs_guact.spv");
    if (sh == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = sh; cpi.stage.pName = "main";
    cpi.layout = g_pl_guact;
    if (vkCreateComputePipelines(L.dev, VK_NULL_HANDLE, 1, &cpi, NULL, &g_pipe_guact2) != VK_SUCCESS) return VK_NULL_HANDLE;
    return g_pipe_guact2;
}
int wubu_vk_graph_rec_guact_t(vk_graph_t *g, int64_t tid, const void *rows, int ty, int n_rows_total, int n_in,
                            int n_exps, int dff, uint64_t xb_, uint64_t escb_, uint64_t dxqb_, uint64_t expob_)
{
    if (!g || !g->cb || !wubu_vk_ready() || !act_ready()) return 0;
    if (ty != GGML_TYPE_IQ1_S && ty != GGML_TYPE_IQ2_XXS && ty != GGML_TYPE_IQ2_XS) return 0;
    VkPipeline pipe = (ty == GGML_TYPE_IQ2_XXS) ? pipe_guact2() : (ty == GGML_TYPE_IQ2_XS) ? pipe_guact3() : pipe_guact();
    if (pipe == VK_NULL_HANDLE) return 0;
    if (n_exps <= 0 || n_exps > VK_LANE_MAX_EXPS || dff <= 0 || 2 * dff * n_exps > n_rows_total ||
        n_in <= 0 || n_in > VK_LANE_MAX_IN || (n_in % 256)) return 0;
    entry *e = cache_get_pinned(tid);
    if (!e) { e = cache_upload_iq(tid, rows, ty, n_rows_total, n_in); if (!e) return 0; entry_pin(e); }
    else { L.hits++; if (e->ty != ty || e->n_in != n_in || e->n_rows != n_rows_total) { entry_unpin(e); return 0; } }
    /* pin into graph entry slot: reuse g->e_q..e_o chain sequentially is wrong for multi-layer;
       graphs here hold ONE guact visit (slice 6a gate scope). Whole-token builder owns pin list. */
    g->e_q = e;
    VkDescriptorSet ds;
    if (!graph_ds_alloc(g, L.dslg, &ds)) { entry_unpin(e); return 0; }
    VkBuffer bufs[6] = { e->w, e->ws, (VkBuffer)(uintptr_t) xb_, (VkBuffer)(uintptr_t) escb_,
                         (VkBuffer)(uintptr_t) dxqb_, (VkBuffer)(uintptr_t) expob_ };
    graph_ds_write(ds, bufs, 6);
    struct { uint32_t n_out, nblk, n_exps, n_pos, astride, dff, ystride; } pc = {
        (uint32_t) (2 * dff), (uint32_t) (n_in / 256), (uint32_t) n_exps, 1u,
        (uint32_t) n_in, (uint32_t) dff, (uint32_t) (n_exps * dff) };
    const uint32_t per = (uint32_t) ((dff + IQ_ROWS_WG(iq_slot(ty)) - 1) / IQ_ROWS_WG(iq_slot(ty)));
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl_guact, 0, 1, &ds, 0, NULL);
    vkCmdPushConstants(g->cb, g_pl_guact, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
    vkCmdDispatch(g->cb, (uint32_t) n_exps * per, 1, 1);
    return 1;
}
int wubu_vk_graph_rec_guact(vk_graph_t *g, int64_t tid, const void *rows, int n_rows_total, int n_in,
                            int n_exps, int dff, uint64_t xb_, uint64_t escb_, uint64_t dxqb_, uint64_t expob_)
{
    return wubu_vk_graph_rec_guact_t(g, tid, rows, GGML_TYPE_IQ1_S, n_rows_total, n_in, n_exps, dff, xb_, escb_, dxqb_, expob_);
}
int graph_pin(vk_graph_t *g, entry *e)
{
    if (g->npins >= 256) return 0;
    g->pins[g->npins++] = e;
    return 1;
}
/* Graph MoE down record (slice 6b): q20 group_m dispatch. Input f32 stage buffer is
 * copied into the dxq activation buffer inside the graph; expo_dn rewritten per replay. */
/* Recorded DENSE projection (single activation, n_exps=1) on the gemm_m-class kernel
 * immediates use (iq2_gemm_m PC4 push), vs rec_dn's {rows,nblk,out,pos} push which only
 * matches q2_0/nvfp4 gemm_m. ty16 only until other slots' push contracts are mapped. */
int wubu_vk_graph_rec_dense_m(vk_graph_t *g, int64_t tid, const void *rows, int ty, int n_rows_total,
                              int n_in, int n_out, uint64_t x_, uint64_t outb_)
{
    if (!g || !g->cb || !wubu_vk_ready() || ty != GGML_TYPE_IQ2_XXS) return 0;
    if (n_in <= 0 || (n_in % 256) != 0 || n_out <= 0 || n_rows_total < n_out) return 0;
    VkPipeline pipe = pipe_for(iq_slot_m(ty));
    if (pipe == VK_NULL_HANDLE) return 0;
    entry *e = cache_get_pinned(tid);
    if (!e) { e = cache_upload_iq(tid, rows, ty, n_rows_total, n_in); if (!e) return 0; entry_pin(e); }
    else { L.hits++; if (e->ty != ty || e->n_in != n_in || e->n_rows != n_rows_total) { entry_unpin(e); return 0; } }
    if (!graph_pin(g, e)) { entry_unpin(e); return 0; }
    uint64_t expo_ = wubu_vk_graph_buf(g, sizeof(uint32_t), 1, NULL);
    if (!expo_) { entry_unpin(e); return 0; }
    { uint32_t *mp = (uint32_t *) wubu_vk_graph_buf_map(g, expo_); if (mp) mp[0] = 0; }
    VkDescriptorSet ds;
    if (!graph_ds_alloc(g, L.dslg, &ds)) { entry_unpin(e); return 0; }
    uint64_t dxq_ = wubu_vk_graph_buf(g, (size_t) n_in * 4u, 0, NULL);
    if (!dxq_) { entry_unpin(e); return 0; }
    { VkBufferCopy ca = { 0, 0, (VkDeviceSize) n_in * 4u };
      vkCmdCopyBuffer(g->cb, (VkBuffer)(uintptr_t) x_, (VkBuffer)(uintptr_t) dxq_, 1, &ca);
      VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
      mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      vkCmdPipelineBarrier(g->cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL); }
    { VkBuffer bufs[6] = { e->w, e->ws, (VkBuffer)(uintptr_t) dxq_, L.acts, (VkBuffer)(uintptr_t) outb_, (VkBuffer)(uintptr_t) expo_ };
      graph_ds_write(ds, bufs, 6); }
    const uint32_t per = (uint32_t) ((n_out + VK_LANE_ROWS_WG - 1) / VK_LANE_ROWS_WG);
    if (getenv("IN2_DENSE_DBG")) fprintf(stderr, "[DENSE_M] ty=%d n_in=%d n_out=%d e_nblk=%d per=%u w=%p ws=%p x=%llx dxq=%llx y=%llx expo=%llx\n", ty, n_in, n_out, e->nblk, per, (void*)e->w, (void*)e->ws, (unsigned long long)x_, (unsigned long long)dxq_, (unsigned long long)outb_, (unsigned long long)expo_);
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.plg, 0, 1, &ds, 0, NULL);
    { struct { uint32_t n_out_, nblk_, n_exps, n_pos_, astride, asstride, ystride; } pc =
          { (uint32_t) n_out, (uint32_t) e->nblk, 1u, 1u, (uint32_t) n_in, 0u, (uint32_t) n_out };
      vkCmdPushConstants(g->cb, L.plg, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, per, 1, 1);
    return 1;
}

/* GPU q2_0 pack (Strata shape: pack on device). raw graph buffer -> packed graph buffer. */
int q20pack_ready(void) {
    if (g_pipe_q20pack) return 1;
    VkDescriptorSetLayoutBinding b[2];
    for (int i = 0; i < 2; ++i) { b[i].binding = (uint32_t) i; b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; b[i].descriptorCount = 1; b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; b[i].pImmutableSamplers = NULL; }
    VkDescriptorSetLayoutCreateInfo li = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    li.bindingCount = 2; li.pBindings = b;
    if (vkCreateDescriptorSetLayout(L.dev, &li, NULL, &g_dsl_q20pack) != VK_SUCCESS) return 0;
    VkPushConstantRange r = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 24 };
    VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    pli.setLayoutCount = 1; pli.pSetLayouts = &g_dsl_q20pack; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &r;
    if (vkCreatePipelineLayout(L.dev, &pli, NULL, &g_pl_q20pack) != VK_SUCCESS) return 0;
    VkShaderModule sh = load_spv("shaders/q20_pack.spv");
    if (sh == VK_NULL_HANDLE) return 0;
    VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = sh; cpi.stage.pName = "main";
    cpi.layout = g_pl_q20pack;
    if (vkCreateComputePipelines(L.dev, VK_NULL_HANDLE, 1, &cpi, NULL, &g_pipe_q20pack) != VK_SUCCESS) return 0;
    vkDestroyShaderModule(L.dev, sh, NULL);
    return 1;
}
int wubu_vk_graph_rec_q20pack(vk_graph_t *g, uint64_t raw_, uint64_t out_, int rows, int nblk) {
    if (!g || !g->cb || !wubu_vk_ready() || rows <= 0 || nblk <= 0 || (nblk & 1)) return 0;
    if (!q20pack_ready()) return 0;
    VkDescriptorSet ds;
    if (!graph_ds_alloc(g, g_dsl_q20pack, &ds)) return 0;
    { VkBuffer bufs[2] = { (VkBuffer)(uintptr_t) raw_, (VkBuffer)(uintptr_t) out_ };
      graph_ds_write(ds, bufs, 2); }
    const uint32_t qbytes_words = (uint32_t) (rows * nblk * 4);   /* 16 B/block = 4 words */
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pipe_q20pack);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl_q20pack, 0, 1, &ds, 0, NULL);
    { struct { uint32_t qoff, soff, roff, nblk_, mode, n_items; } pc =
          { 0u, qbytes_words, 0u, (uint32_t) nblk, 0u, (uint32_t) (rows * nblk) };
      vkCmdPushConstants(g->cb, g_pl_q20pack, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
      vkCmdDispatch(g->cb, (pc.n_items + 255u) / 256u, 1, 1); }
    graph_barrier(g->cb);
    { struct { uint32_t qoff, soff, roff, nblk_, mode, n_items; } pc =
          { 0u, qbytes_words, 0u, (uint32_t) nblk, 1u, (uint32_t) (rows * (nblk / 2)) };
      vkCmdPushConstants(g->cb, g_pl_q20pack, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
      vkCmdDispatch(g->cb, (pc.n_items + 255u) / 256u, 1, 1); }
    return 1;
}

/* Recorded arena dn (Strata segment shape): ONE dispatch does all `got` experts from
 * resident arena slabs; slot indices come from a host-updated SSBO (memcpy per visit). */
static VkPipeline g_pipe_dn_arena; static VkPipelineLayout g_pl_dn_arena; static VkDescriptorSetLayout g_dsl_dn_arena;
int dn_arena_ready(void) {
    if (g_pipe_dn_arena) return 1;
    VkDescriptorSetLayoutBinding b[5];
    for (int i = 0; i < 5; ++i) { b[i].binding = (uint32_t) i; b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; b[i].descriptorCount = 1; b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; b[i].pImmutableSamplers = NULL; }
    VkDescriptorSetLayoutCreateInfo li = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    li.bindingCount = 5; li.pBindings = b;
    if (vkCreateDescriptorSetLayout(L.dev, &li, NULL, &g_dsl_dn_arena) != VK_SUCCESS) return 0;
    VkPushConstantRange r = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 12 };
    VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    pli.setLayoutCount = 1; pli.pSetLayouts = &g_dsl_dn_arena; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &r;
    if (vkCreatePipelineLayout(L.dev, &pli, NULL, &g_pl_dn_arena) != VK_SUCCESS) return 0;
    VkShaderModule sh = load_spv("shaders/q2_0_arena_m.spv");
    if (sh == VK_NULL_HANDLE) return 0;
    VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = sh; cpi.stage.pName = "main";
    cpi.layout = g_pl_dn_arena;
    if (vkCreateComputePipelines(L.dev, VK_NULL_HANDLE, 1, &cpi, NULL, &g_pipe_dn_arena) != VK_SUCCESS) return 0;
    vkDestroyShaderModule(L.dev, sh, NULL);
    return 1;
}
int wubu_vk_graph_rec_dn_arena(vk_graph_t *g, uint64_t actbuf, uint64_t slotsbuf, uint64_t outbuf, int rows, int n_in, int nblk, int got) {
    if (!g || !g->cb || !wubu_vk_ready() || !Q20A.ready || rows <= 0 || n_in <= 0 || got <= 0) return 0;
    if (!dn_arena_ready()) return 0;
    VkDescriptorSet ds;
    if (!graph_ds_alloc(g, g_dsl_dn_arena, &ds)) return 0;
    { VkBuffer bufs[5] = { Q20A.buf, Q20A.buf, (VkBuffer)(uintptr_t) actbuf, (VkBuffer)(uintptr_t) outbuf, (VkBuffer)(uintptr_t) slotsbuf };
      graph_ds_write(ds, bufs, 5); }
    struct { uint32_t n_rows, nblk_, n_in_; } pc = { (uint32_t) rows, (uint32_t) nblk, (uint32_t) n_in };
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pipe_dn_arena);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl_dn_arena, 0, 1, &ds, 0, NULL);
    vkCmdPushConstants(g->cb, g_pl_dn_arena, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
    vkCmdDispatch(g->cb, (uint32_t) ((rows + 7) / 8), 1, (uint32_t) got);
    return 1;
}

int wubu_vk_graph_rec_dn(vk_graph_t *g, int64_t tid, const void *rows, int ty, int n_rows_total,
                         int n_in, int n_out, int n_exps, uint64_t xq_, uint64_t dxq_, uint64_t outb_,
                         uint64_t expo_)
{
    if (!g || !g->cb || !wubu_vk_ready() || !act_ready()) return 0;
    if (n_exps <= 0 || n_exps > VK_LANE_MAX_EXPS || n_in <= 0 || (n_in % 64) != 0 || n_in > VK_LANE_MAX_IN ||
        n_out <= 0 || n_rows_total < n_out) return 0;
    if (ty <= 0 || iq_slot(ty) < 0) return 0;
    VkPipeline pipe = pipe_for(iq_slot_m(ty));
    if (pipe == VK_NULL_HANDLE) return 0;
    entry *e = cache_get_pinned(tid);
    if (!e) { e = cache_upload_iq(tid, rows, ty, n_rows_total, n_in); if (!e) return 0; entry_pin(e); }
    else { L.hits++; if (e->ty != ty || e->n_in != n_in || e->n_rows != n_rows_total) { entry_unpin(e); return 0; } }
    if (!graph_pin(g, e)) { entry_unpin(e); return 0; }
    VkDescriptorSet ds;
    if (!graph_ds_alloc(g, L.dslg, &ds)) return 0;
    /* write_set_q bindings: [w, ws, dxq, (unused staging), out, expo] -- check exact layout in write_set_q */
    { VkBuffer bufs[6] = { e->w, e->ws, (VkBuffer)(uintptr_t) dxq_, L.acts, (VkBuffer)(uintptr_t) outb_, (VkBuffer)(uintptr_t) expo_ };
      graph_ds_write(ds, bufs, 6); }
    { VkBufferCopy ca = { 0, 0, (VkDeviceSize) n_exps * (VkDeviceSize) n_in * 4u };
      vkCmdCopyBuffer(g->cb, (VkBuffer)(uintptr_t) xq_, (VkBuffer)(uintptr_t) dxq_, 1, &ca);
      VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
      mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      vkCmdPipelineBarrier(g->cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL); }
    const uint32_t total_rows = (uint32_t) n_exps * (uint32_t) n_out;
    const uint32_t groups = (total_rows + VK_LANE_ROWS_WG - 1) / VK_LANE_ROWS_WG;
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.plg, 0, 1, &ds, 0, NULL);
    { struct { uint32_t n_rows, nblk_, n_out_, n_pos_; } pc = { total_rows, (uint32_t) e->nblk, (uint32_t) n_out, 1u }; /* e->nblk: ty-true blocks/row (64 for Q2_0/NVFP4, 256 for IQ) */
      vkCmdPushConstants(g->cb, L.plg, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &pc); }
    vkCmdDispatch(g->cb, groups, 1, 1);
    return 1;
}

/* Graph dynamic-shortconv record (slice 6d): dw matvec + reversed-tap conv, two dispatches. */
int wubu_vk_graph_rec_dynconv(vk_graph_t *g, uint64_t xb_, uint64_t stb_, uint64_t dib_, uint64_t dpb_,
                              uint64_t dwb_, uint64_t ob_, int n_tok, int channels, int hidden, int n_head, int k)
{
    if (!g || !g->cb || !sd_ready()) return 0;
    if (n_tok <= 0 || channels <= 0 || channels > 8192 || n_head <= 0 || k <= 0 || k > 16 || hidden <= 0 || hidden > 8192 ||
        channels % n_head != 0) return 0;
    VkDescriptorSet ds_dw, ds_cv;
    if (!graph_ds_alloc(g, SD.dsl_dw, &ds_dw) || !graph_ds_alloc(g, SD.dsl_cv, &ds_cv)) return 0;
    { VkBuffer bufs[3] = { (VkBuffer)(uintptr_t) dib_, (VkBuffer)(uintptr_t) dpb_, (VkBuffer)(uintptr_t) dwb_ }; graph_ds_write(ds_dw, bufs, 3); }
    { VkBuffer bufs[4] = { (VkBuffer)(uintptr_t) xb_, (VkBuffer)(uintptr_t) stb_, (VkBuffer)(uintptr_t) dwb_, (VkBuffer)(uintptr_t) ob_ }; graph_ds_write(ds_cv, bufs, 4); }
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, SD.pipe_dw);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, SD.pl_dw, 0, 1, &ds_dw, 0, NULL);
    { struct { uint32_t n_tok, hidden, n_out; } pc1 = { (uint32_t) n_tok, (uint32_t) hidden, (uint32_t) (n_head * k) };
      vkCmdPushConstants(g->cb, SD.pl_dw, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc1, &pc1); }
    vkCmdDispatch(g->cb, (uint32_t) n_tok * (uint32_t) (n_head * k), 1u, 1u); /* dw: one WG per (token,output) */
    { VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT };
      vkCmdPipelineBarrier(g->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL); }
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, SD.pipe_cv);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, SD.pl_cv, 0, 1, &ds_cv, 0, NULL);
    { struct { uint32_t n_tok, channels, n_head, k; } pc2 = { (uint32_t) n_tok, (uint32_t) channels, (uint32_t) n_head, (uint32_t) k };
      vkCmdPushConstants(g->cb, SD.pl_cv, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc2, &pc2); }
    { const uint32_t tot = (uint32_t) ((size_t) n_tok * (size_t) channels);
      vkCmdDispatch(g->cb, (tot + 255u) / 256u, 1u, 1u); }
    return 1;
}

void wubu_vk_graph_rec_ts_mid(vk_graph_t *g, int idx) { if (g && g->ts_pool && idx >= 2 && idx < 10) vkCmdWriteTimestamp(g->cb, idx == 2 ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g->ts_pool, (uint32_t) idx); }
void wubu_vk_graph_ts_set_mode(vk_graph_t *g, int mode) { if (g) g->ts_mode = mode; }
void wubu_vk_graph_rec_barrier(vk_graph_t *g)
{
    if (g) graph_barrier(g->cb);
}

/* ---- GPU expert combine (overhaul slice 6c): out = sum_k w[k]*dn[k]*dsc. */
static struct {
    VkDescriptorSetLayout dsl; VkDescriptorPool pool; VkDescriptorSet ds;
    VkPipelineLayout pl; VkPipeline pipe;
    VkBuffer db, wb, ob; VkDeviceMemory dbm, wbm, obm;
    float *dp, *wp, *op;
    int ready, failed;
} EA;
int ea_ready(void)
{
    if (EA.ready) return 1;
    if (EA.failed) return 0;
    if (!wubu_vk_ds_layout(&EA.dsl, 3)) { EA.failed = 1; return 0; }
    if (!wubu_vk_kernel2("shaders/escadd.spv", EA.dsl, 12, &EA.pl, &EA.pipe)) { EA.failed = 1; return 0; }
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(L.dev, &dpi, NULL, &EA.pool) != VK_SUCCESS) { EA.failed = 1; return 0; }
    if (!wubu_vk_ds_make(EA.pool, EA.dsl, &EA.ds)) { EA.failed = 1; return 0; }
    const VkMemoryPropertyFlags hp = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (!buf_make((VkDeviceSize) 64 * 8192 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &EA.db, &EA.dbm, (void **) &EA.dp) ||
        !buf_make((VkDeviceSize) 64 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &EA.wb, &EA.wbm, (void **) &EA.wp) ||
        !buf_make((VkDeviceSize) 8192 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &EA.ob, &EA.obm, (void **) &EA.op)) { EA.failed = 1; return 0; }
    { VkBuffer bufs[3] = { EA.db, EA.wb, EA.ob }; wubu_vk_ds_pool_set(&EA.pool, EA.dsl, &EA.ds, bufs, 3); }
    EA.ready = 1;
    return 1;
}
int wubu_vk_escadd_inner(const float *dn, const float *w, float dsc, int n_exps, int d, float *out)
{
    if (!wubu_vk_ready() || !act_ready() || !ea_ready()) return 0;
    if (n_exps <= 0 || n_exps > 64 || d <= 0 || d > 8192) return 0;
    memcpy(EA.dp, dn, sizeof(float) * (size_t) n_exps * (size_t) d);
    memcpy(EA.wp, w, sizeof(float) * (size_t) n_exps);
    struct { uint32_t n_exps, d; float dsc; } pc = { (uint32_t) n_exps, (uint32_t) d, dsc };
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(A.cb, &bi);
    vkCmdBindPipeline(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, EA.pipe);
    vkCmdBindDescriptorSets(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, EA.pl, 0, 1, &EA.ds, 0, NULL);
    vkCmdPushConstants(A.cb, EA.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
    vkCmdDispatch(A.cb, (uint32_t) ((d + 255) / 256), 1u, 1u);
    vkEndCommandBuffer(A.cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &A.cb;
    vkResetFences(L.dev, 1, &A.fence);
    ++g_vk_subs; if (vk_submit_locked(&si, A.fence) != VK_SUCCESS) return 0;
    if (vk_counted_wait(L.dev, 1, &A.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return 0;
    memcpy(out, EA.op, sizeof(float) * (size_t) d);
    return 1;
}
int wubu_vk_escadd(const float *dn, const float *w, float dsc, int n_exps, int d, float *out)
{
    pthread_mutex_lock(&g_vk_lane_mtx);
    const int rc = wubu_vk_escadd_inner(dn, w, dsc, n_exps, d, out);
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}
int wubu_vk_graph_rec_escadd(vk_graph_t *g, uint64_t dnb_, uint64_t wb_, uint64_t ob_, int n_exps, int d, float dsc)
{
    if (!g || !g->cb || !ea_ready()) return 0;
    VkDescriptorSet ds;
    if (!graph_ds_alloc(g, EA.dsl, &ds)) return 0;
    { VkBuffer bufs[3] = { (VkBuffer)(uintptr_t) dnb_, (VkBuffer)(uintptr_t) wb_, (VkBuffer)(uintptr_t) ob_ }; graph_ds_write(ds, bufs, 3); }
    struct { uint32_t n_exps, d; float dsc; } pc = { (uint32_t) n_exps, (uint32_t) d, dsc };
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, EA.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, EA.pl, 0, 1, &ds, 0, NULL);
    vkCmdPushConstants(g->cb, EA.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
    vkCmdDispatch(g->cb, (uint32_t) ((d + 255) / 256), 1u, 1u);
    return 1;
}

/* Append-form attn2 stopping before wo (slice 7a): emits attn_out for gatemul; wo via rec_bt. */
int wubu_vk_graph_rec_attn2_prewo(vk_graph_t *g, int64_t tid_q, const void *rows_q, int ty_q,
                                  int64_t tid_k, const void *rows_k, int ty_k,
                                  int64_t tid_v, const void *rows_v, int ty_v,
                                  int64_t tid_o, const void *rows_o, int ty_o, int n_orows,
                                  const float *norm_w, const float *q_clip, float eps, int n_in,
                                  int nh, int hd, int nkv, int gp, int cap, int conv_k,
                                  const float *k_conv_w, const float *v_conv_w,
                                  const float *K_hist, const float *V_hist,
                                  const float *bias_host, const float *sink_host,
                                  uint64_t xb_in, uint64_t *attn_out_buf)
{
    if (!g || g->recorded) return 0;
    return graph_attn2_body(g, tid_q, rows_q, ty_q, tid_k, rows_k, ty_k, tid_v, rows_v, ty_v,
                            tid_o, rows_o, ty_o, n_orows, norm_w, q_clip, eps, n_in,
                            nh, hd, nkv, gp, cap, conv_k, k_conv_w, v_conv_w,
                            K_hist, V_hist, bias_host, sink_host, xb_in, NULL, 1, attn_out_buf, 0, 0, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, 0, NULL, 0, NULL, NULL, 0, 0, NULL, 0, 0, NULL, 0, NULL, NULL, 0, 0, 0);
}
/* Device-gp prewo (slice 7g-b): ONE recorded CB replays at any position; caller owns
 * gpb (4B mapped graph buffer) and writes *(uint32_t *)map = gp before each replay.
 * gp arg is the record-time snapshot position (history through gp-1 in K_hist/V_hist). */
int wubu_vk_graph_rec_attn2_prewo_dgp(vk_graph_t *g, int64_t tid_q, const void *rows_q, int ty_q,
                                      int64_t tid_k, const void *rows_k, int ty_k,
                                      int64_t tid_v, const void *rows_v, int ty_v,
                                      int64_t tid_o, const void *rows_o, int ty_o, int n_orows,
                                      const float *norm_w, const float *q_clip, float eps, int n_in,
                                      int nh, int hd, int nkv, int gp, int cap, int conv_k,
                                      const float *k_conv_w, const float *v_conv_w,
                                      const float *K_hist, const float *V_hist,
                                      const float *bias_host, const float *sink_host,
                                      uint64_t xb_in, uint64_t gpb, uint64_t *attn_out_buf)
{
    if (!g || g->recorded) return 0;
    return graph_attn2_body(g, tid_q, rows_q, ty_q, tid_k, rows_k, ty_k, tid_v, rows_v, ty_v,
                            tid_o, rows_o, ty_o, n_orows, norm_w, q_clip, eps, n_in,
                            nh, hd, nkv, gp, cap, conv_k, k_conv_w, v_conv_w,
                            K_hist, V_hist, bias_host, sink_host, xb_in, NULL, 1, attn_out_buf, 1, gpb, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, 0, NULL, 0, NULL, NULL, 0, 0, NULL, 0, 0, NULL, 0, NULL, NULL, 0, 0, 0);
}
/* Snapshot variant (slice 7g-c): kcb_snap/vcb_snap are POST-conv/clip/rmsnorm ring rows
 * (cap*kdim floats each), host-filled into the graph's persistent kcb_/vcb_ buffers at
 * record time. The CB contains NO hist loop: replays only append the current token
 * (bt_dgp) and conv its slot (SRD/LCDK/RNDK dgp); other slots persist on device. */
int wubu_vk_graph_rec_attn2_prewo_dgp_snap(vk_graph_t *g, int64_t tid_q, const void *rows_q, int ty_q,
                                           int64_t tid_k, const void *rows_k, int ty_k,
                                           int64_t tid_v, const void *rows_v, int ty_v,
                                           int64_t tid_o, const void *rows_o, int ty_o, int n_orows,
                                           const float *norm_w, const float *q_clip, float eps, int n_in,
                                           int nh, int hd, int nkv, int gp, int cap, int conv_k,
                                           const float *k_conv_w, const float *v_conv_w,
                                           const float *K_hist, const float *V_hist,
                                           const float *bias_host, const float *sink_host,
                                           const float *kcb_snap, const float *vcb_snap,
                                           uint64_t xb_in, uint64_t gpb, uint64_t *attn_out_buf,
                                           float **bib_map, float **sib_map)
{
    if (!g || g->recorded || !kcb_snap || !vcb_snap) return 0;
    return graph_attn2_body(g, tid_q, rows_q, ty_q, tid_k, rows_k, ty_k, tid_v, rows_v, ty_v,
                            tid_o, rows_o, ty_o, n_orows, norm_w, q_clip, eps, n_in,
                            nh, hd, nkv, gp, cap, conv_k, k_conv_w, v_conv_w,
                            K_hist, V_hist, bias_host, sink_host, xb_in, NULL, 1, attn_out_buf, 1, gpb,
                            kcb_snap, vcb_snap, bib_map, sib_map, 0, NULL, NULL, NULL, 0, NULL, 0, NULL, NULL, 0, 0, NULL, 0, 0, NULL, 0, NULL, NULL, 0, 0, 0);
}


/* Pass-1 snapshot variant with relbias chain in-CB (slice 7i): same as snap but has_relbias
 * forwarded (bt(wrel)->l2clip->relbias->bib_ sourced from ab_ = rmsnorm(xb_) inside the CB,
 * removing the host bias table from the engine CB prelude). */
int wubu_vk_graph_rec_attn2_prewo_dgp_snap_relb(vk_graph_t *g, int64_t tid_q, const void *rows_q, int ty_q,
                                           int64_t tid_k, const void *rows_k, int ty_k,
                                           int64_t tid_v, const void *rows_v, int ty_v,
                                           int64_t tid_o, const void *rows_o, int ty_o, int n_orows,
                                           const float *norm_w, const float *q_clip, float eps, int n_in,
                                           int nh, int hd, int nkv, int gp, int cap, int conv_k,
                                           const float *k_conv_w, const float *v_conv_w,
                                           const float *K_hist, const float *V_hist,
                                           const float *bias_host, const float *sink_host,
                                           const float *kcb_snap, const float *vcb_snap,
                                           uint64_t xb_in, uint64_t gpb, uint64_t *attn_out_buf,
                                           float **bib_map, float **sib_map,
                                           int has_relbias, int64_t tid_wrel, const void *rows_wrel, int ty_wrel,
                                           int64_t tid_sink, const void *rows_sink, int ty_sink,
                                           const float *relP, const float *relscale, int drel, int extent, int has_sinkbt)
{
    if (!g || g->recorded || !kcb_snap || !vcb_snap) return 0;
    return graph_attn2_body(g, tid_q, rows_q, ty_q, tid_k, rows_k, ty_k, tid_v, rows_v, ty_v,
                            tid_o, rows_o, ty_o, n_orows, norm_w, q_clip, eps, n_in,
                            nh, hd, nkv, gp, cap, conv_k, k_conv_w, v_conv_w,
                            K_hist, V_hist, bias_host, sink_host, xb_in, NULL, 1, attn_out_buf, 1, gpb,
                            kcb_snap, vcb_snap, bib_map, sib_map, 0, NULL, NULL, NULL, 0, NULL, 0, NULL, NULL, has_relbias, tid_wrel, rows_wrel, ty_wrel, tid_sink, rows_sink, ty_sink, relP, relscale, drel, extent, has_sinkbt);
}

/* Message-gated snapshot variant (slice 7g-e): loop passes 2-3. msgsb is a caller-owned
 * mapped graph buffer (4*n_in floats; slots 0-2 used here, rewritten per token).
 * msg_dw/fw/gw are host f32 arrays [3] (borrowed tensors OK: copied at record).
 * xn0_buf (if nonnull) receives the slot0 normed-input buffer handle (wgate source). */
int wubu_vk_graph_rec_attn2_prewo_dgp_snap_msg(vk_graph_t *g, int64_t tid_q, const void *rows_q, int ty_q,
                                           int64_t tid_k, const void *rows_k, int ty_k,
                                           int64_t tid_v, const void *rows_v, int ty_v,
                                           int64_t tid_o, const void *rows_o, int ty_o, int n_orows,
                                           const float *norm_w, const float *q_clip, float eps, int n_in,
                                           int nh, int hd, int nkv, int gp, int cap, int conv_k,
                                           const float *k_conv_w, const float *v_conv_w,
                                           const float *K_hist, const float *V_hist,
                                           const float *bias_host, const float *sink_host,
                                           const float *kcb_snap, const float *vcb_snap,
                                           uint64_t xb_in, uint64_t gpb, uint64_t msgsb,
                                           const float *const *msg_dw, const float *const *msg_fw, const float *const *msg_gw, int msg_rank,
                                           uint64_t *attn_out_buf, uint64_t *xn0_buf, float **bib_map, float **sib_map,
                                           int pre_normed, uint64_t *xn1_buf, uint64_t *xn2_buf, int has_relbias, int64_t tid_wrel, const void *rows_wrel, int ty_wrel, int64_t tid_sink, const void *rows_sink, int ty_sink, const float *relP, const float *relscale, int drel, int extent, int has_sinkbt)
{
    if (!g || g->recorded || !kcb_snap || !vcb_snap || msg_rank <= 0 || (!pre_normed && !msgsb)) return 0;
    return graph_attn2_body(g, tid_q, rows_q, ty_q, tid_k, rows_k, ty_k, tid_v, rows_v, ty_v,
                            tid_o, rows_o, ty_o, n_orows, norm_w, q_clip, eps, n_in,
                            nh, hd, nkv, gp, cap, conv_k, k_conv_w, v_conv_w,
                            K_hist, V_hist, bias_host, sink_host, xb_in, NULL, 1, attn_out_buf, 1, gpb,
                            kcb_snap, vcb_snap, bib_map, sib_map, msgsb, msg_dw, msg_fw, msg_gw, msg_rank, xn0_buf, pre_normed, xn1_buf, xn2_buf, has_relbias, tid_wrel, rows_wrel, ty_wrel, tid_sink, rows_sink, ty_sink, relP, relscale, drel, extent, has_sinkbt);
}

/* ---- elementwise gate/residual kernels (slice 7 prep): gatemul + addvec, entry + graph record. */
typedef struct {
    VkDescriptorSetLayout dsl; VkDescriptorPool pool; VkDescriptorSet ds;
    VkPipelineLayout pl; VkPipeline pipe;
    VkBuffer ab, bb, ob; VkDeviceMemory abm, bbm, obm;
    float *ap, *bp, *op;
    int ready, failed;
} elem3_t;
int elem3_init(elem3_t *E, const char *spv)
{
    if (E->ready) return 1;
    if (E->failed) return 0;
    if (!wubu_vk_ready()) { E->failed = 1; return 0; }
    if (!wubu_vk_ds_layout(&E->dsl, 3)) { E->failed = 1; return 0; }
    if (!wubu_vk_kernel2(spv, E->dsl, 4, &E->pl, &E->pipe)) { E->failed = 1; return 0; }
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(L.dev, &dpi, NULL, &E->pool) != VK_SUCCESS) { E->failed = 1; return 0; }
    if (!wubu_vk_ds_make(E->pool, E->dsl, &E->ds)) { E->failed = 1; return 0; }
    const VkMemoryPropertyFlags hp = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (!buf_make((VkDeviceSize) 8192 * 4 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &E->ab, &E->abm, (void **) &E->ap) ||
        !buf_make((VkDeviceSize) 8192 * 4 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &E->bb, &E->bbm, (void **) &E->bp) ||
        !buf_make((VkDeviceSize) 8192 * 4 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &E->ob, &E->obm, (void **) &E->op)) { E->failed = 1; return 0; }
    { VkBuffer bufs[3] = { E->ab, E->bb, E->ob }; wubu_vk_ds_pool_set(&E->pool, E->dsl, &E->ds, bufs, 3); }
    E->ready = 1;
    return 1;
}
int elem3_run(elem3_t *E, const float *a, const float *b, int n, float *out)
{
    if (!wubu_vk_ready() || !act_ready() || !E->ready) return 0;
    if (n <= 0 || n > 8192 * 4) return 0;
    memcpy(E->ap, a, sizeof(float) * (size_t) n);
    memcpy(E->bp, b, sizeof(float) * (size_t) n);
    struct { uint32_t n; } pc = { (uint32_t) n };
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(A.cb, &bi);
    vkCmdBindPipeline(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, E->pipe);
    vkCmdBindDescriptorSets(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, E->pl, 0, 1, &E->ds, 0, NULL);
    vkCmdPushConstants(A.cb, E->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
    vkCmdDispatch(A.cb, (uint32_t) ((n + 255) / 256), 1u, 1u);
    vkEndCommandBuffer(A.cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &A.cb;
    vkResetFences(L.dev, 1, &A.fence);
    ++g_vk_subs; if (vk_submit_locked(&si, A.fence) != VK_SUCCESS) return 0;
    if (vk_counted_wait(L.dev, 1, &A.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return 0;
    memcpy(out, E->op, sizeof(float) * (size_t) n);
    return 1;
}
static elem3_t GM, AD;
int wubu_vk_gatemul(const float *a, const float *g, int n, float *out)
{
    pthread_mutex_lock(&g_vk_lane_mtx);
    const int rc = elem3_init(&GM, "shaders/gatemul.spv") && elem3_run(&GM, a, g, n, out);
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}
int wubu_vk_addvec(const float *a, const float *b, int n, float *out)
{
    pthread_mutex_lock(&g_vk_lane_mtx);
    const int rc = elem3_init(&AD, "shaders/addvec.spv") && elem3_run(&AD, a, b, n, out);
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}
int elem3_rec(elem3_t *E, vk_graph_t *g, uint64_t ab_, uint64_t bb_, uint64_t ob_, int n)
{
    if (!g || !g->cb || !E->ready || n <= 0) return 0;
    VkDescriptorSet ds;
    if (!graph_ds_alloc(g, E->dsl, &ds)) return 0;
    { VkBuffer bufs[3] = { (VkBuffer)(uintptr_t) ab_, (VkBuffer)(uintptr_t) bb_, (VkBuffer)(uintptr_t) ob_ }; graph_ds_write(ds, bufs, 3); }
    struct { uint32_t n; } pc = { (uint32_t) n };
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, E->pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, E->pl, 0, 1, &ds, 0, NULL);
    vkCmdPushConstants(g->cb, E->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
    vkCmdDispatch(g->cb, (uint32_t) ((n + 255) / 256), 1u, 1u);
    return 1;
}
int wubu_vk_graph_rec_gatemul(vk_graph_t *g, uint64_t ab, uint64_t gb, uint64_t ob, int n)
{
    if (!wubu_vk_ready() || !act_ready()) return 0;
    if (!elem3_init(&GM, "shaders/gatemul.spv")) return 0;
    return elem3_rec(&GM, g, ab, gb, ob, n);
}
int wubu_vk_graph_rec_addvec(vk_graph_t *g, uint64_t ab, uint64_t bb, uint64_t ob, int n)
{
    if (!wubu_vk_ready() || !act_ready()) return 0;
    if (!elem3_init(&AD, "shaders/addvec.spv")) return 0;
    return elem3_rec(&AD, g, ab, bb, ob, n);
}
/* Graph buffer->buffer copy record (ring appends for conv_stream in whole-token assembly). */
/* Graph bt (quantized matvec) record: entry-bound tensor, x+sx -> y. Slice 7a (wgate/wo legs). */
int wubu_vk_graph_rec_bt(vk_graph_t *g, int64_t tid, const void *rows, int ty, int n_rows, int n_in,
                         uint64_t xb_, uint64_t sb_, uint64_t yb_)
{
    if (!g || !g->cb || !wubu_vk_ready() || !act_ready()) return 0;
    if (n_rows <= 0 || n_in <= 0 || (n_in % 32)) return 0;
    entry *e = graph_entry_resolve(tid, rows, ty, n_rows, n_in);
    if (!e) return 0;
    if (!graph_pin(g, e)) { entry_unpin(e); return 0; }
    VkDescriptorSet ds;
    if (!graph_ds_alloc(g, L.dsl, &ds)) return 0;
    { VkBuffer bufs[5] = { e->w, e->ws, (VkBuffer)(uintptr_t) xb_, (VkBuffer)(uintptr_t) sb_, (VkBuffer)(uintptr_t) yb_ }; graph_ds_write(ds, bufs, 5); }
    struct { uint32_t n_rows, nblk, xbase, ybase; } pc = { (uint32_t) n_rows, (uint32_t) (n_in / 32), 0u, 0u };
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, (!getenv("IN2_NO_BT1") && L.pipe_bt1 != VK_NULL_HANDLE) ? L.pipe_bt1 : L.pipe_bt);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.pl, 0, 1, &ds, 0, NULL);
    vkCmdPushConstants(g->cb, L.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
    vkCmdDispatch(g->cb, (uint32_t) ((n_rows + VK_LANE_ROWS_WG - 1) / VK_LANE_ROWS_WG), 1, 1);
    return 1;
}

int wubu_vk_graph_rec_copy(vk_graph_t *g, uint64_t sb_, uint64_t soff, uint64_t db_, uint64_t doff, size_t bytes)
{
    if (!g || !g->cb || !bytes) return 0;
    VkBufferCopy c = { soff, doff, bytes };
    vkCmdCopyBuffer(g->cb, (VkBuffer)(uintptr_t) sb_, (VkBuffer)(uintptr_t) db_, 1, &c);
    return 1;
}

/* Device-gp variants (slice 7g-a): gp read from a fixed-address gp buffer (last
 * binding) instead of push constants, so ONE recorded CB replays at any position.
 * Caller owns the gp buffer (wubu_vk_graph_buf(g,4,1,&map)) and writes
 * *(uint32_t *)map = gp before each replay (Strata rounds 211-214 shape). */
/* dgp_kernel_t + SRD/ARD/BTD/LCDK/RNDK declared before graph_attn2_body (slice 7g-b) */
int srd_ready(void)
{
    if (SRD.ready) return 1;
    if (SRD.failed) return 0;
    if (!wubu_vk_ds_layout(&SRD.dsl, 4)) { SRD.failed = 1; return 0; }
    if (!wubu_vk_kernel2("shaders/shortconv_ring_dgp.spv", SRD.dsl, 16, &SRD.pl, &SRD.pipe)) { SRD.failed = 1; return 0; }
    SRD.ready = 1; return 1;
}
int ard_ready(void)
{
    if (ARD.ready) return 1;
    if (ARD.failed) return 0;
    if (!wubu_vk_ds_layout(&ARD.dsl, 7)) { ARD.failed = 1; return 0; } if (!wubu_vk_kernel2("shaders/attn_ring_dgp.spv", ARD.dsl, 24, &ARD.pl, &ARD.pipe)) { ARD.failed = 1; return 0; }
    ARD.ready = 1; return 1;
}
int btd_ready(void)
{
    if (BTD.ready) return 1;
    if (BTD.failed) return 0;
    if (!wubu_vk_ds_layout(&BTD.dsl, 6)) { BTD.failed = 1; return 0; }
    if (!wubu_vk_kernel2("shaders/q8_gemm_dgp.spv", BTD.dsl, 20, &BTD.pl, &BTD.pipe)) { BTD.failed = 1; return 0; }
    BTD.ready = 1; return 1;
}
int lcdk_ready(void)
{
    if (LCDK.ready) return 1;
    if (LCDK.failed) return 0;
    if (!wubu_vk_ds_layout(&LCDK.dsl, 3)) { LCDK.failed = 1; return 0; }
    if (!wubu_vk_kernel2("shaders/l2clip_dgp.spv", LCDK.dsl, 32, &LCDK.pl, &LCDK.pipe)) { LCDK.failed = 1; return 0; }
    LCDK.ready = 1; return 1;
}
int rel_ready(void) /* relbias.comp: bias[h][d] = rs[h].P[d] (2026-12-09) */
{
    if (REL.ready) return 1;
    if (REL.failed) return 0;
    if (!wubu_vk_ds_layout(&REL.dsl, 3)) { REL.failed = 1; return 0; }
    if (!wubu_vk_kernel2("shaders/relbias.spv", REL.dsl, 12, &REL.pl, &REL.pipe)) { REL.failed = 1; return 0; }
    REL.ready = 1; return 1;
}
static dgp_kernel_t COPYK; /* slice 7g-d: device-gp copy (3 bindings) */
int copyk_ready(void)
{
    if (COPYK.ready) return 1;
    if (COPYK.failed) return 0;
    if (!wubu_vk_ds_layout(&COPYK.dsl, 3)) { COPYK.failed = 1; return 0; }
    if (!wubu_vk_kernel2("shaders/copy_dgp.spv", COPYK.dsl, 8, &COPYK.pl, &COPYK.pipe)) { COPYK.failed = 1; return 0; }
    COPYK.ready = 1; return 1;
}
int rndk_ready(void)
{
    if (RNDK.ready) return 1;
    if (RNDK.failed) return 0;
    if (!wubu_vk_ds_layout(&RNDK.dsl, 4)) { RNDK.failed = 1; return 0; }
    if (!wubu_vk_kernel2("shaders/rmsnorm_dgp.spv", RNDK.dsl, 20, &RNDK.pl, &RNDK.pipe)) { RNDK.failed = 1; return 0; }
    RNDK.ready = 1; return 1;
}
int wubu_vk_graph_rec_shortconv_ring_dgp(vk_graph_t *g, uint64_t xb_, uint64_t wb_, uint64_t ob_, uint64_t gpb_,
                                         int cap, int channels, int k)
{
    if (!g || !g->cb || !srd_ready()) return 0;
    if (cap <= 0 || channels <= 0 || channels > 8192 || k <= 0 || k > 16) return 0;
    VkDescriptorSet ds;
    if (!graph_ds_alloc(g, SRD.dsl, &ds)) return 0;
    { VkBuffer bufs[4] = { (VkBuffer)(uintptr_t) xb_, (VkBuffer)(uintptr_t) wb_, (VkBuffer)(uintptr_t) ob_, (VkBuffer)(uintptr_t) gpb_ };
      graph_ds_write_off(ds, bufs, (const VkDeviceSize[]){0,0,0,0}, 4); }
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, SRD.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, SRD.pl, 0, 1, &ds, 0, NULL);
    { struct { uint32_t channels, k, cap, out_ring; } pc = { (uint32_t) channels, (uint32_t) k, (uint32_t) cap, 0u };
      vkCmdPushConstants(g->cb, SRD.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, (uint32_t) ((channels + 255) / 256), 1u, 1u);
    return 1;
}
/* l2clip with device-gp slot offset (slice 7g-b): in-place clip of slot gp%cap heads. */
int wubu_vk_graph_rec_relbias(vk_graph_t *g, uint64_t rsb_, uint64_t pb_, uint64_t biasb_, int nh, int drel, int extent)
{
    if (!g || !g->cb || !rel_ready()) return 0;
    if (nh <= 0 || drel <= 0 || extent <= 0) return 0;
    VkDescriptorSet ds;
    if (!graph_ds_alloc(g, REL.dsl, &ds)) return 0;
    { VkBuffer bufs[3] = { (VkBuffer)(uintptr_t) rsb_, (VkBuffer)(uintptr_t) pb_, (VkBuffer)(uintptr_t) biasb_ };
      graph_ds_write_off(ds, bufs, (const VkDeviceSize[]){0,0,0}, 3); }
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, REL.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, REL.pl, 0, 1, &ds, 0, NULL);
    { struct { uint32_t nh2, drel2, ext2; } pc = { (uint32_t) nh, (uint32_t) drel, (uint32_t) extent };
      vkCmdPushConstants(g->cb, REL.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, (uint32_t) ((nh * extent + 127) / 128), 1u, 1u);
    return 1;
}
/* l2clip with fullseq log-position tau folded in (clip, then x *= 1+alpha*log(max((gp+1)/floor,1))).
 * use_dgp=0: rows are the buffer's own [0..nh) (single-token q/rs rows in a span). */
int wubu_vk_graph_rec_l2clip_tau(vk_graph_t *g, uint64_t xb_, uint64_t sb_, uint64_t gpb_,
                                 int nh, int hd, float thr, int use_scale, float tau_alpha, float tau_floor)
{
    if (!g || !g->cb || !lcdk_ready()) return 0;
    if (nh <= 0 || nh > 8192 || hd <= 0 || hd > 8192) return 0;
    VkDescriptorSet ds;
    if (!graph_ds_alloc(g, LCDK.dsl, &ds)) return 0;
    { VkBuffer bufs[3] = { (VkBuffer)(uintptr_t) xb_, (VkBuffer)(uintptr_t) sb_, (VkBuffer)(uintptr_t) gpb_ };
      graph_ds_write_off(ds, bufs, (const VkDeviceSize[]){0,0,0}, 3); }
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, LCDK.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, LCDK.pl, 0, 1, &ds, 0, NULL);
    { struct { uint32_t nh; uint32_t hd; float thr; uint32_t use_scale; uint32_t use_dgp; float tau_alpha; float tau_floor; uint32_t use_tau; } pc =
        { (uint32_t) nh, (uint32_t) hd, thr, (uint32_t) use_scale, 0u, tau_alpha, tau_floor, 1u };
      vkCmdPushConstants(g->cb, LCDK.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, (uint32_t) nh, 1u, 1u);
    return 1;
}
int wubu_vk_graph_rec_l2clip_dgp(vk_graph_t *g, uint64_t xb_, uint64_t sb_, uint64_t gpb_,
                                 int nh, int hd, float thr, int use_scale)
{
    if (!g || !g->cb || !lcdk_ready()) return 0;
    if (nh <= 0 || nh > 8192 || hd <= 0 || hd > 8192) return 0;
    VkDescriptorSet ds;
    if (!graph_ds_alloc(g, LCDK.dsl, &ds)) return 0;
    { VkBuffer bufs[3] = { (VkBuffer)(uintptr_t) xb_, (VkBuffer)(uintptr_t) sb_, (VkBuffer)(uintptr_t) gpb_ };
      graph_ds_write_off(ds, bufs, (const VkDeviceSize[]){0,0,0}, 3); }
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, LCDK.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, LCDK.pl, 0, 1, &ds, 0, NULL);
    { struct { uint32_t nh; uint32_t hd; float thr; uint32_t use_scale; uint32_t use_dgp; float tau_alpha; float tau_floor; uint32_t use_tau; } pc =
        { (uint32_t) nh, (uint32_t) hd, thr, (uint32_t) use_scale, 1u, 0.0f, 1.0f, 0u };
      vkCmdPushConstants(g->cb, LCDK.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, (uint32_t) nh, 1u, 1u);
    return 1;
}
/* rmsnorm with device-gp row offset (slice 7g-b): rows at slot gp%cap of a ring. */
int wubu_vk_graph_rec_rmsnorm_dgp(vk_graph_t *g, uint64_t xb_, uint64_t wb_, uint64_t ob_, uint64_t gpb_,
                                  int n, int rows, float eps, int weighted)
{
    if (!g || !g->cb || !rndk_ready()) return 0;
    if (n <= 0 || n > 8192 || rows <= 0 || rows > 8192) return 0;
    VkDescriptorSet ds;
    if (!graph_ds_alloc(g, RNDK.dsl, &ds)) return 0;
    { VkBuffer bufs[4] = { (VkBuffer)(uintptr_t) xb_, (VkBuffer)(uintptr_t) wb_, (VkBuffer)(uintptr_t) ob_, (VkBuffer)(uintptr_t) gpb_ };
      graph_ds_write_off(ds, bufs, (const VkDeviceSize[]){0,0,0,0}, 4); }
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, RNDK.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, RNDK.pl, 0, 1, &ds, 0, NULL);
    { struct { uint32_t n, rows; float eps; uint32_t weighted; uint32_t use_dgp; } pc =
        { (uint32_t) n, (uint32_t) rows, eps, (uint32_t) weighted, 1u };
      vkCmdPushConstants(g->cb, RNDK.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, (uint32_t) rows, 1u, 1u);
    return 1;
}
/* Device-gp copy (slice 7g-d): dst[slot(gp)*n + i] = src[i]. */
int wubu_vk_graph_rec_copy_dgp(vk_graph_t *g, uint64_t xb_, uint64_t db_, uint64_t gpb_, int n, int cap)
{
    if (!g || !g->cb || !copyk_ready()) return 0;
    if (n <= 0 || n > 1048576 || cap <= 0) return 0;
    VkDescriptorSet ds;
    if (!graph_ds_alloc(g, COPYK.dsl, &ds)) return 0;
    { VkBuffer bufs[3] = { (VkBuffer)(uintptr_t) xb_, (VkBuffer)(uintptr_t) db_, (VkBuffer)(uintptr_t) gpb_ };
      graph_ds_write_off(ds, bufs, (const VkDeviceSize[]){0,0,0}, 3); }
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, COPYK.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, COPYK.pl, 0, 1, &ds, 0, NULL);
    { struct { uint32_t n, cap; } pc = { (uint32_t) n, (uint32_t) cap };
      vkCmdPushConstants(g->cb, COPYK.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, (uint32_t) ((n + 255) / 256), 1u, 1u);
    return 1;
}
/* Device-gp conv_stream (slice 7g-d): append x to ring slot gp%cap, then ring-conv
 * (in2_conv_one semantics) into ob (single row). cap>=k required. */
int wubu_vk_graph_rec_conv_stream_dgp(vk_graph_t *g, uint64_t xb_, uint64_t ringb_, uint64_t wb_, uint64_t ob_, uint64_t gpb_,
                                      int cap, int channels, int k)
{
    if (!g || !g->cb) return 0;
    if (cap < k || channels <= 0 || channels > 1048576 || k <= 0 || k > 16) return 0;
    if (!wubu_vk_graph_rec_copy_dgp(g, xb_, ringb_, gpb_, channels, cap)) return 0;
    graph_barrier(g->cb);
    return wubu_vk_graph_rec_shortconv_ring_dgp(g, ringb_, wb_, ob_, gpb_, cap, channels, k);
}
/* Ring-output variant (slice 7g-b): writes o[(gp%cap)*channels + c] in-shader, for
 * conv into a whole ring buffer at the device-gp slot. */
int wubu_vk_graph_rec_shortconv_ring_dgp_ring(vk_graph_t *g, uint64_t xb_, uint64_t wb_, uint64_t ob_, uint64_t gpb_,
                                              int cap, int channels, int k)
{
    if (!g || !g->cb || !srd_ready()) return 0;
    if (cap <= 0 || channels <= 0 || channels > 8192 || k <= 0 || k > 16) return 0;
    VkDescriptorSet ds;
    if (!graph_ds_alloc(g, SRD.dsl, &ds)) return 0;
    { VkBuffer bufs[4] = { (VkBuffer)(uintptr_t) xb_, (VkBuffer)(uintptr_t) wb_, (VkBuffer)(uintptr_t) ob_, (VkBuffer)(uintptr_t) gpb_ };
      graph_ds_write_off(ds, bufs, (const VkDeviceSize[]){0,0,0,0}, 4); }
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, SRD.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, SRD.pl, 0, 1, &ds, 0, NULL);
    { struct { uint32_t channels, k, cap, out_ring; } pc = { (uint32_t) channels, (uint32_t) k, (uint32_t) cap, 1u };
      vkCmdPushConstants(g->cb, SRD.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, (uint32_t) ((channels + 255) / 256), 1u, 1u);
    return 1;
}
int wubu_vk_graph_rec_attn_ring_dgp(vk_graph_t *g, uint64_t qb_, uint64_t kb_, uint64_t vb_, uint64_t bib_,
                                    uint64_t sib_, uint64_t ob_, uint64_t gpb_,
                                    int nh, int hd, int kdim, int kvh_stride, int ext, int cap)
{
    if (!g || !g->cb || !ard_ready()) { return 0; }
    if (nh <= 0 || nh > 64 || hd <= 0 || hd > 8192 || kdim <= 0 || cap <= 0 || ext <= 0 || kvh_stride <= 0) { return 0; }
    VkDescriptorSet ds;
    if (!graph_ds_alloc(g, ARD.dsl, &ds)) { return 0; }
    { VkBuffer bufs[7] = { (VkBuffer)(uintptr_t) qb_, (VkBuffer)(uintptr_t) kb_, (VkBuffer)(uintptr_t) vb_,
                           (VkBuffer)(uintptr_t) bib_, (VkBuffer)(uintptr_t) sib_, (VkBuffer)(uintptr_t) ob_,
                           (VkBuffer)(uintptr_t) gpb_ };
      graph_ds_write_off(ds, bufs, (const VkDeviceSize[]){0,0,0,0,0,0,0}, 7); }
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, ARD.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, ARD.pl, 0, 1, &ds, 0, NULL);
    { struct { uint32_t nh, hd, kdim, kvh_stride, ext, cap; } pc =
        { (uint32_t) nh, (uint32_t) hd, (uint32_t) kdim, (uint32_t) kvh_stride, (uint32_t) ext, (uint32_t) cap };
      vkCmdPushConstants(g->cb, ARD.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, (uint32_t) nh, 1u, 1u);
    return 1;
}

/* Graph conv_stream decode record (slice 7b): the post-attn/post-mlp step of
 * in2_layer_sliding for ONE token -- in2_conv_one over [hist3, x] with the
 * 4-tap depthwise conv, then the caller applies the residual rule
 * (res = h+conv, or conv alone at a block boundary) via rec_addvec.
 * Append-first is equivalent to the CPU hist3+xrow form only when the ring
 * holds at least k taps: the appended slot gp%cap is a tap source only for
 * the current row, and no tap gp-k+1..gp-1 shares that slot when cap >= k.
 * cap < k is declined rather than silently clobbering the oldest tap.
 * gp is baked per record: re-record when the position advances. */
int wubu_vk_graph_rec_conv_stream(vk_graph_t *g, uint64_t xb_, uint64_t ringb_, uint64_t wb_, uint64_t ob_,
                                  int gp, int cap, int channels, int k)
{
    if (!g || !g->cb || !sr_ready()) return 0;
    if (cap <= 0 || gp < 0 || channels <= 0 || channels > 8192 || k <= 0 || k > 16 ||
        cap < k || (size_t) cap * (size_t) channels > (size_t) WUBU_STAGE_ELEMS ||
        (size_t) channels * (size_t) k > (size_t) 131072) return 0;
    { VkBufferCopy ca = { 0, (VkDeviceSize)(gp % cap) * (VkDeviceSize) channels * 4u, (VkDeviceSize) channels * 4u };
      vkCmdCopyBuffer(g->cb, (VkBuffer)(uintptr_t) xb_, (VkBuffer)(uintptr_t) ringb_, 1, &ca);
      VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
      mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      vkCmdPipelineBarrier(g->cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL); }
    VkDescriptorSet ds;
    if (!graph_ds_alloc(g, SR.dsl, &ds)) return 0;
    { VkBuffer bufs[3] = { (VkBuffer)(uintptr_t) ringb_, (VkBuffer)(uintptr_t) wb_, (VkBuffer)(uintptr_t) ob_ }; graph_ds_write(ds, bufs, 3); }
    struct { uint32_t channels, k, gp, cap; } pc = { (uint32_t) channels, (uint32_t) k, (uint32_t) gp, (uint32_t) cap };
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, SR.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, SR.pl, 0, 1, &ds, 0, NULL);
    vkCmdPushConstants(g->cb, SR.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
    vkCmdDispatch(g->cb, (uint32_t) ((channels + VK_LANE_CONV_WG - 1) / VK_LANE_CONV_WG), 1u, 1u);
    return 1;
}

int wubu_vk_act_inner(const float *gu, const float *sc, int n, int n_exps, int stride, float *out);
int wubu_vk_act(const float *gu, const float *sc, int n, int n_exps, int stride, float *out)
{
    g_vk_tag = T_ACT;
    /* A.cb/A.fence/A.* are recorded here AND by wubu_vk_moe_chain: serialize every record+submit+wait. */
    pthread_mutex_lock(&g_vk_lane_mtx);
    const int rc = wubu_vk_act_inner(gu, sc, n, n_exps, stride, out);
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}
int wubu_vk_act_inner(const float *gu, const float *sc, int n, int n_exps, int stride, float *out)
{
    if (!wubu_vk_ready() || !act_ready()) return 0;
    if (n <= 0 || n_exps <= 0 || n_exps > VK_LANE_MAX_EXPS || stride < 2 * n) return 0;
    if ((size_t) n_exps * (size_t) stride > (size_t) VK_LANE_MAX_ROWS) return 0;
    memcpy(A.gup, gu, sizeof(float) * (size_t) n_exps * (size_t) stride);
    memcpy(A.scp, sc, sizeof(float) * (size_t) n_exps);
    struct { uint32_t n, n_exps, stride; } pc = { (uint32_t) n, (uint32_t) n_exps, (uint32_t) stride };
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(A.cb, &bi);
    vkCmdBindPipeline(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, A.pipe);
    vkCmdBindDescriptorSets(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, A.pl, 0, 1, &A.ds, 0, NULL);
    vkCmdPushConstants(A.cb, A.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
    const uint32_t tot = (uint32_t) n * (uint32_t) n_exps;
    vkCmdDispatch(A.cb, (tot + WUBU_VK_WG_X - 1u) / WUBU_VK_WG_X, 1u, 1u);
    vkEndCommandBuffer(A.cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &A.cb;
    vkResetFences(L.dev, 1, &A.fence);
    ++g_vk_subs; if (vk_submit_locked(&si, A.fence) != VK_SUCCESS) return 0;
    if (vk_counted_wait(L.dev, 1, &A.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return 0;
    memcpy(out, A.acp, sizeof(float) * (size_t) tot);
    return 1;
}

/* ---- one submission for a whole expert visit: gate_up -> act -> down ------------------------------------------
 * The three steps all existed; what they lacked was a command buffer in common. gate_up submitted and waited, the host
 * read the answers to run the activation, then the down projected and waited again: two fences and a host round trip for
 * every layer-visit, 24 of them a token. The queue is in-order and every intermediate already sits in memory the device
 * can read, so all three fit in ONE submission behind ONE fence -- G is copied device-side into the act's input, the
 * act's output is copied device-side into the down activation, and the host sees only the final n_exps x dn_out floats.
 *
 * The gate_up and the down carry DIFFERENT expert row tables. They used to share expo[]; here the down's lives in the
 * second half of that buffer (write_set_q binds that offset), so writing it cannot disturb a gate_up dispatch that is
 * still executing. The down's output lands on top of G in the shared host buffer, which is safe only because the act has
 * already consumed G: the copy and the dispatch that reads it are both before the barrier that precedes the down.
 *
 * Returns 0 on success, negative on decline -- the convention of the down call site this replaces.
 */
/* Down-contract twin of write_set_g_ctx: binding 2 is this ctx's dxq (the act's output),
 * binding 5 is this ctx's expo at offset 0 (the chain writes its table there). */
void write_set_q_ctx(VkDescriptorSet ds, VkBuffer w, VkBuffer ws, const iq_ctx_t *cx,
                            VkDeviceSize dxq_off, VkDeviceSize out_off) {
    VkDescriptorBufferInfo dbi[6] = {
        { w, 0, VK_WHOLE_SIZE }, { ws, 0, VK_WHOLE_SIZE },
        { cx->dxq, dxq_off, VK_WHOLE_SIZE }, { cx->dacts, 0, VK_WHOLE_SIZE }, { cx->out, out_off, VK_WHOLE_SIZE },
        { cx->expo_dn ? cx->expo_dn : cx->expo, 0, VK_WHOLE_SIZE }   /* chain down reads its own expo table */
    };
    VkWriteDescriptorSet wr[6];
    memset(wr, 0, sizeof wr);
    for (int i = 0; i < 6; ++i) {
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[i].dstSet = ds; wr[i].dstBinding = (uint32_t) i; wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(L.dev, 6, wr, 0, NULL);
}

double g_cts_s[2]; long g_cts_n;   /* CHAIN_TS: [0]=gu+act leg, [1]=dn leg */
