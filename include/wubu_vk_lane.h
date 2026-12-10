/* wubu_vk_lane.h -- Vulkan compute lane for Q8_0 projections, with VRAM residency.
 *
 * The card lane this replaces (src/wubu_cuda_gemm.cu through the dlopen in wubu_inkling2_fwd.c) copies the weight
 * slab host->device on every call and calls cudaDeviceSynchronize on every call, and the kernels dequantise int8 to f32
 * on the device before each use. A 384 GB/s card measured 0.5 GB/s through that path and produced wrong tokens.
 *
 * This lane keeps three promises, each measured by tools/vk_q8_bench.c:
 *
 *   VRAM RESIDENCY  A Q8_0 tensor is packed once -- int8 into 32-bit words, the f16 block scale widened to f32 once --
 *                   uploaded once through a staging buffer, and then held in device-local memory keyed by the tensor's
 *                   file offset. Every later token reads it from there. The cache is fixed-size and open-addressed so a
 *                   tensor's slot address never moves, which is what makes it safe to keep descriptor sets bound.
 *   DMA             Upload is staging -> vkCmdCopyBuffer (measured 13 GB/s for a 6 MB tensor, i.e. 0.45 ms, paid once
 *                   per tensor). Per token the only traffic is the activation (K floats) and the result (N floats),
 *                   both in persistently mapped host-visible buffers, so no copy command and no wait per call.
 *   PACKING+TILING  int8 packed four per word, SPLIT=8 threads per output row each walking a contiguous eighth of the
 *                   block range, four accumulators in registers. Measured 133.6 GB/s of weight read (45 us for a
 *                   2304x2304 projection) against 60 GB/s for one thread per row and 11 GB/s for a transposed panel.
 *
 * All entry points return 1 on success and 0 when the lane is unavailable or declined, so callers fall through to the
 * CPU path rather than being silently wrong.
 */
#ifndef WUBU_VK_LANE_H
#define WUBU_VK_LANE_H

#include <stdint.h>
#include <stddef.h>

enum {
    WUBU_VK_DEVNAME_MAX = 256,  /* device-name buffer, sized once here */
    WUBU_VK_WG_X = 256,         /* workgroup size: MUST match local_size_x in shaders/act.comp */
    WUBU_VK_F16_TILE = 256,     /* f16 GEMM tile: MUST match TM/TN in shaders/mul_mm_f16_nv2.comp */
};

/* Lazily creates the device on first use. Returns 1 when a discrete compute device is usable. */
/* Lane row ceiling (the LM head is 201024 rows; also sizes lane staging). Owner: wubu_vk_lane.c;
 * engine dispatchers ask this fact instead of restating 320*1024. */
#define VK_LANE_MAX_ROWS (320 * 1024)
#define VK_LANE_MAX_POS 256   /* positions per union launch: expo packs position in its top byte */

int wubu_vk_ready(void);

/* y[n_rows] = rows [n_rows][n_in] . x[n_in] on the card, where `ty` is the ggml type of `rows`:
 *   8   Q8_0   -- packed straight through (int8 payload, f16 block scale -> f32 once)
 *   23  IQ4_XS -- dequantised ONCE at upload with the tree's own dequantize_iq4_xs_row and re-quantised to 32-element
 *                int8 blocks, then resident. This is what puts the 201024-row LM head on the card: that shape measures
 *                2.384 ms at 218.6 GB/s against 9.23 ms on the CPU.
 * tensor_id (the tensor's file offset, plus any chunk byte offset) keys the VRAM-residency cache. Returns 1 if it ran,
 * 0 if the lane declined -- the caller must then take the CPU path. */
int wubu_vk_matvec(int64_t tensor_id, const void *rows, int ty, int n_rows, int n_in, const float *x, float *y);
int wubu_vk_bt_defer_begin(void);
int wubu_vk_bt_defer_collect(void);

/* One launch for a whole layer-visit of routed experts: n_exps slabs of n_out rows inside one tensor of n_rows_total
 * rows, sharing one activation. Returns 1 with y filled, 0 when the lane declines (no device, no kernel for the type, or
 * IN2_VK_EXPS unset) so the caller falls back to the CPU path rather than guessing. */
/* Submit a layer-visit's experts without waiting, then collect when the CPU has done its half. One submission may be in
 * flight at a time. */
int wubu_vk_iq_prefetch(int64_t id, const void *rows, int ty, int n_rows, int n_in);
int wubu_vk_iq_group_begin(int64_t id, const void *rows, int ty, int n_rows_total, int n_in,
                           const int *idx, int n_exps, int n_out, const float *x);
int wubu_vk_iq_group_collect(float *y);
int wubu_vk_iq_group(int64_t tensor_id, const void *rows, int ty, int n_rows_total, int n_in,
                     const int *idx, int n_exps, int n_out, const float *x, float *y);

/* Q8_0 form, kept because it is what the standalone harness and most call sites want. */
int wubu_vk_q8_matvec(int64_t tensor_id, const void *rows, int n_rows, int n_in, const float *x, float *y);

/* Counters, for the ledger and for the engine's PHASE dump. */
void wubu_vk_stats(long *dispatches, long *resident_hits, long *uploads, double *upload_s, double *dispatch_s);

/* Release every device resource (tests call this between cases). */
void wubu_vk_shutdown(void);

/* GPU RMSNorm (M2): out = x*rsqrt(mean(x^2)+eps) [* w], rows independent. 1=done, 0=declined. */
int wubu_vk_rmsnorm(const float *x, const float *w, int n, float eps, float *out, int rows);
int wubu_vk_rmsnorm3(const float *x, const float *w0, const float *w1, const float *w2, int n, float eps, float *out);   /* 3 rows x 3 weights, one submit */
/* GPU MoE router (M2): sigmoid scores, bias-adjusted topk in CPU selection order. 1=done, 0=declined. */
int wubu_vk_router(const float *x, const float *W, const float *bias, int n_expert, int d_model, int top_k, float scale, int *idx_out, float *w_out);
int wubu_vk_router_dev_submit(uint64_t xsrc, const float *W, const float *bias, int n_expert, int d_model, int top_k, float scale);
int wubu_vk_router_dev_collect(int *idx_out, float *w_out, int top_k); /* NULL outs = discard-wait */
/* GPU sliding-window attention, decode slice (M2): K/V are the window rows [nkey][kdim]. 1=done, 0=declined. */
int wubu_vk_attn_win(const float *q, const float *K, const float *V, const float *bias, const float *sink, int nh, int hd, int kdim, int nkey, int kvh_stride, int gp, int jlo, int ext, float *out);
/* GPU depthwise shortconv (M2): in2_shortconv semantics over supplied history rows. 1=done, 0=declined. */
int wubu_vk_shortconv(const float *x, int n_tok, int channels, const float *w, int k, float *out);
/* GPU dynamic shortconv (M2): in2_shortconv_dynamic semantics (reversed dyn taps). 1=done, 0=declined. */
int wubu_vk_shortconv_dyn(const float *x, int n_tok, int channels, const float *stat, const float *dyn_proj, const float *dyn_input, int hidden, int n_head, int k, float *out);
/* GPU q8_0 activation quantise (overhaul): block_q8_0 array out (34B/block). 1=done, 0=declined. */
int wubu_vk_actq(const float *x, int rows, int n_in, uint8_t *out);
int wubu_vk_act(const float *gu, const float *sc, int n, int n_exps, int stride, float *out);
/* Token graph (Strata-shape overhaul): record rmsnorm->sumx->bt once, replay per token.
 * Opaque handle; record pins the tensor entry for the graph lifetime. */
typedef struct vk_graph_s vk_graph_t;
vk_graph_t *wubu_vk_graph_new(void);
void wubu_vk_graph_free(vk_graph_t *g);
int wubu_vk_graph_record_rmsnorm_bt(vk_graph_t *g, int64_t tensor_id, const void *rows, int ty,
                                    int n_rows, int n_in, const float *norm_w, float eps, int rows_tok);
int wubu_vk_graph_replay(vk_graph_t *g, const float *x, float *out);
/* Record rmsnorm->wq->attn->wo chain (one decode token; K/V window+ bias/sink uploaded at record). */
int wubu_vk_graph_record_attn(vk_graph_t *g, int64_t tid_q, const void *rows_q, int ty_q, int n_qrows,
                              int64_t tid_o, const void *rows_o, int ty_o, int n_orows,
                              const float *norm_w, float eps, int n_in,
                              int nh, int hd, int kdim, int nkey, int kvh_stride, int gp, int jlo, int ext,
                              const float *K_host, const float *V_host, const float *bias_host, const float *sink_host);
/* GPU L2 clip (M2): in2_l2_clip semantics in-place per head row. 1=done, 0=declined. */
int wubu_vk_l2clip(const float *x, const float *scale, int nh, int hd, float thr, int rows, float *out);
int wubu_vk_argmax(const float *x, int n, int *out_idx);   /* greedy first-occurrence argmax; 1=done */
int wubu_vk_sampler(const float *x, int n, float mx, float temp, float minp, float *w_out, float *sum_out);   /* temp weights+sum; 1=done */
int wubu_vk_topk_sort(const float *w, int n, unsigned *idx_out);   /* descending (weight,idx) sort; one submit; 1=done */
/* GPU ring attention (M2): K/V addressed by (j % cap). 1=done, 0=declined. */
int wubu_vk_attn_ring(const float *q, const float *Kring, const float *Vring, const float *bias, const float *sink,
                      int nh, int hd, int kdim, int nkey, int kvh_stride, int gp, int jlo, int ext, int cap, float *out);
/* GPU ring shortconv (M2): conv output for current pos gp over ring rows. 1=done, 0=declined. */
int wubu_vk_shortconv_ring(const float *ring, int cap, int gp, int channels, const float *w, int k, float *out);
/* Record full sliding-attention decode chain (rmsnorm..wo) for one position gp into a graph. */
int wubu_vk_graph_record_attn2(vk_graph_t *g, int64_t tid_q, const void *rows_q, int ty_q,
                               int64_t tid_k, const void *rows_k, int ty_k,
                               int64_t tid_v, const void *rows_v, int ty_v,
                               int64_t tid_o, const void *rows_o, int ty_o, int n_orows,
                               const float *norm_w, const float *q_clip, float eps, int n_in,
                               int nh, int hd, int nkv, int gp, int cap, int conv_k,
                               const float *k_conv_w, const float *v_conv_w,
                               const float *K_hist, const float *V_hist,
                               const float *bias_host, const float *sink_host);
/* GPU loop message gate (M2): in2_message_gate semantics. 1=done, 0=declined. */
int wubu_vk_msggate(const float *h, const float *message, const float *down, const float *forget,
                    const float *msgp, int d, int rank, float eps, float *out);
/* GPU mix/messages attention over pre-normed streams (M2): softmax(q.nr/sqrt(d)) mix. 1=done, 0=declined. */
int wubu_vk_mixattn(const float *streams_nr, const float *queries, int n, int nq, int d, float *out);
/* Graph record ops (slice 5c): append dispatches into an open graph CB. Buffers are caller-owned. */
int wubu_vk_graph_begin(vk_graph_t *g);
int wubu_vk_graph_end(vk_graph_t *g);
int wubu_vk_graph_rec_rmsnorm(vk_graph_t *g, uint64_t xb, uint64_t xoff, uint64_t wb, uint64_t woff,
                              uint64_t ob, uint64_t ooff, int n, int rows, float eps, int weighted);
int wubu_vk_graph_rec_msggate(vk_graph_t *g, uint64_t hb, uint64_t hoff, uint64_t mb, uint64_t moff,
                              uint64_t db, uint64_t doff, uint64_t fb, uint64_t foff,
                              uint64_t gb, uint64_t goff, uint64_t ob, uint64_t ooff,
                              int d, int rank, float eps);
int wubu_vk_graph_rec_msggate_wide(vk_graph_t *g, uint64_t hb, uint64_t hoff, uint64_t mb, uint64_t moff,
                                   uint64_t db, uint64_t doff, uint64_t fb, uint64_t foff,
                                   uint64_t gb, uint64_t goff, uint64_t ob, uint64_t ooff,
                                   int d, int rank, float eps); /* wide 3-dispatch msggate (2026-12-09) */

/* Device router + expo derive record (whole-token T3): router.comp into idx/wt buffers,
 * then derive gu/dn expo + esc + folded wts. Buffers are caller graph buffers. */
int wubu_vk_graph_rec_router(vk_graph_t *g, uint64_t xb, uint64_t xoff, uint64_t wb, uint64_t woff,
                             uint64_t bb, uint64_t boff, uint64_t ib, uint64_t ioff,
                             uint64_t ob, uint64_t ooff, int n_expert, int d_model, int top_k,
                             float scale, int use_bias);
int wubu_vk_graph_rec_router_expo(vk_graph_t *g, uint64_t ib, uint64_t ioff, uint64_t wtb, uint64_t wtoff,
                                  uint64_t gsb, uint64_t gsoff, uint64_t dsb, uint64_t dsoff,
                                  uint64_t guexb, uint64_t guexoff, uint64_t dnexb, uint64_t dnexoff,
                                  uint64_t escb, uint64_t escoff, uint64_t wtsb, uint64_t wtsoff,
                                  int topk, int dff, int d, int use_gs, int use_ds);
/* in2_messages device assembly (T5): scores[r][s]=dot(q[r],nr[s])/sqrt(d), then softmax mix.
 * nr is the rmsnormed bank buffer (caller rec_rmsnorm); q is 4 staged query rows. */
int wubu_vk_graph_rec_msgscore(vk_graph_t *g, uint64_t nrb, uint64_t qb, uint64_t scb, int n_src, int d);
int wubu_vk_graph_rec_msgmix(vk_graph_t *g, uint64_t nrb, uint64_t scb, uint64_t ob, int n_src, int d);
int wubu_vk_graph_rec_mixattn(vk_graph_t *g, uint64_t nb, uint64_t noff, uint64_t qb, uint64_t qoff,
                              uint64_t ob, uint64_t ooff, int n, int nq, int d);
int wubu_vk_graph_rec_sumx(vk_graph_t *g, uint64_t xb, uint64_t xoff, uint64_t sb, uint64_t soff, int rows, int n);
void wubu_vk_graph_rec_barrier(vk_graph_t *g);
void wubu_vk_graph_rec_ts_mid(vk_graph_t *g, int idx);
void wubu_vk_graph_ts_set_mode(vk_graph_t *g, int mode);
/* Generic graph IO: map caller buffers at record time, replay rewrites in / collects out. */
void wubu_vk_graph_set_io(vk_graph_t *g, float *in_map, size_t in_bytes, float *out_map, size_t out_bytes);
int wubu_vk_graph_replay_io(vk_graph_t *g, const float *x, float *out);
uint64_t wubu_vk_graph_io_out_handle(vk_graph_t *g);
uint64_t wubu_vk_graph_io_in_handle(vk_graph_t *g); /* set_io in VkBuffer as uint64 */
int wubu_vk_graph_submit_raw(vk_graph_t *g); /* submit recorded CB with NO io copy-in (prelude-filled inputs) */ /* set_io out VkBuffer as uint64 (cross-graph chaining) */
int wubu_vk_graph_submit_io(vk_graph_t *g, const float *x);
int wubu_vk_graph_submit_noin(vk_graph_t *g); /* doorbell submit, no wait (7g-h) */
int wubu_vk_graph_poll_io(vk_graph_t *g, float *out);        /* spin doorbell flag, then fence-wait + copy out */
double wubu_vk_graph_ms_to_ring(vk_graph_t *g);
long wubu_vk_graph_rings_mid(vk_graph_t *g);
long wubu_vk_graph_polls(vk_graph_t *g);
/* Graph-owned buffer (HOST_VISIBLE|COHERENT storage); mapped=1 returns host pointer. Freed at graph_free. */
uint64_t wubu_vk_graph_buf(vk_graph_t *g, size_t bytes, int mapped, float **out_map);
/* Graph MoE gate_up (IQ1_S fused guact) record; expo buffer rewritten per replay by caller. */
/* Type-dispatched fused guact: ty 19 (IQ1_S) or 16 (IQ2_XXS, coverage T4). */
int wubu_vk_graph_rec_guact_t(vk_graph_t *g, int64_t tid, const void *rows, int ty, int n_rows_total, int n_in,
                              int n_exps, int dff, uint64_t xb, uint64_t escb, uint64_t dxqb, uint64_t expob);
int wubu_vk_graph_rec_guact(vk_graph_t *g, int64_t tid, const void *rows, int n_rows_total, int n_in,
                            int n_exps, int dff, uint64_t xb, uint64_t escb, uint64_t dxqb, uint64_t expob);
/* Graph MoE down (q20 group) record; expo_dn buffer rewritten per replay by caller. */
int wubu_vk_graph_rec_dense_m(vk_graph_t *g, int64_t tid, const void *rows, int ty, int n_rows_total,
                              int n_in, int n_out, uint64_t x_, uint64_t outb_);
int wubu_vk_graph_rec_dn_arena(vk_graph_t *g, uint64_t actbuf, uint64_t slotsbuf, uint64_t outbuf, int rows, int n_in, int nblk, int got);
int wubu_vk_graph_rec_dn(vk_graph_t *g, int64_t tid, const void *rows, int ty, int n_rows_total,
                         int n_in, int n_out, int n_exps, uint64_t xq, uint64_t dxq, uint64_t outb, uint64_t expo);
/* GPU expert combine: out = sum_k w[k]*dn[k]*dsc (M2). Graph record variant below. */
int wubu_vk_escadd(const float *dn, const float *w, float dsc, int n_exps, int d, float *out);
int wubu_vk_graph_rec_escadd(vk_graph_t *g, uint64_t dnb, uint64_t wb, uint64_t ob, int n_exps, int d, float dsc);
/* Graph dynamic-shortconv record (M2): dw matvec + reversed-tap conv into open graph CB. */
int wubu_vk_graph_rec_dynconv(vk_graph_t *g, uint64_t xb, uint64_t stb, uint64_t dib, uint64_t dpb,
                              uint64_t dwb, uint64_t ob, int n_tok, int channels, int hidden, int n_head, int k);
/* Append-form sliding-attention chain record into an OPEN graph CB (slice 6f). */
int wubu_vk_graph_rec_attn2(vk_graph_t *g, int64_t tid_q, const void *rows_q, int ty_q,
                            int64_t tid_k, const void *rows_k, int ty_k,
                            int64_t tid_v, const void *rows_v, int ty_v,
                            int64_t tid_o, const void *rows_o, int ty_o, int n_orows,
                            const float *norm_w, const float *q_clip, float eps, int n_in,
                            int nh, int hd, int nkv, int gp, int cap, int conv_k,
                            const float *k_conv_w, const float *v_conv_w,
                            const float *K_hist, const float *V_hist,
                            const float *bias_host, const float *sink_host,
                            uint64_t xb_in, uint64_t *out_buf);
/* Host map pointer for a graph-created buffer (NULL if not created mapped). */
float *wubu_vk_graph_buf_map(vk_graph_t *g, uint64_t h);
/* Elementwise kernels (slice 7 prep): out = a*sigmoid(g) gate; out = a+b residual. Entry + graph record. */
int wubu_vk_gatemul(const float *a, const float *g, int n, float *out);
int wubu_vk_addvec(const float *a, const float *b, int n, float *out);
int wubu_vk_graph_rec_gatemul(vk_graph_t *g, uint64_t ab, uint64_t gb, uint64_t ob, int n);
int wubu_vk_graph_rec_addvec(vk_graph_t *g, uint64_t ab, uint64_t bb, uint64_t ob, int n);
/* Recorded buffer copy (ring append): src[soff..] -> dst[doff..], bytes long. */
int wubu_vk_graph_rec_copy(vk_graph_t *g, uint64_t sb, uint64_t soff, uint64_t db, uint64_t doff, size_t bytes);
/* Append-form attn2 stopping before wo (slice 7a): emits attn_out for gatemul; wo via rec_bt. */
/* Snapshot prewo (slice 7g-c): dgp record with host-filled kcb/vcb ring rows; no hist loop in CB. */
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
                                           const float *relP, const float *relscale, int drel, int extent, int has_sinkbt);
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
                                           float **bib_map, float **sib_map);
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
                                           uint64_t *attn_out_buf, uint64_t *xn0_buf,
                                           float **bib_map, float **sib_map, int pre_normed, uint64_t *xn1_buf, uint64_t *xn2_buf, int has_relbias, int64_t tid_wrel, const void *rows_wrel, int ty_wrel, int64_t tid_sink, const void *rows_sink, int ty_sink, const float *relP, const float *relscale, int drel, int extent, int has_sinkbt);
int wubu_vk_graph_rec_attn2_prewo(vk_graph_t *g, int64_t tid_q, const void *rows_q, int ty_q,
                                  int64_t tid_k, const void *rows_k, int ty_k,
                                  int64_t tid_v, const void *rows_v, int ty_v,
                                  int64_t tid_o, const void *rows_o, int ty_o, int n_orows,
                                  const float *norm_w, const float *q_clip, float eps, int n_in,
                                  int nh, int hd, int nkv, int gp, int cap, int conv_k,
                                  const float *k_conv_w, const float *v_conv_w,
                                  const float *K_hist, const float *V_hist,
                                  const float *bias_host, const float *sink_host,
                                  uint64_t xb_in, uint64_t *attn_out_buf);
/* Append-form bt quantized matvec into open graph CB (entry-bound). */
int wubu_vk_graph_rec_bt(vk_graph_t *g, int64_t tid, const void *rows, int ty, int n_rows, int n_in,
                         uint64_t xb, uint64_t sb, uint64_t yb);
/* conv_stream decode record (slice 7b): append x to ring slot gp%cap, then ring-conv
 * (in2_conv_one semantics). Declines when cap < k. Residual rule is the caller's (rec_addvec). */
int wubu_vk_graph_rec_conv_stream(vk_graph_t *g, uint64_t xb, uint64_t ringb, uint64_t wb, uint64_t ob,
                                  int gp, int cap, int channels, int k);
/* Device-gp ring ops (slice 7g-a): gp read from caller-owned gp buffer (graph_buf 4B mapped);
 * write *(uint32_t*)map = gp before replay. One CB replays at any position. */
int wubu_vk_graph_rec_shortconv_ring_dgp(vk_graph_t *g, uint64_t xb, uint64_t wb, uint64_t ob, uint64_t gpb,
                                         int cap, int channels, int k);
int wubu_vk_graph_rec_relbias(vk_graph_t *g, uint64_t rsb, uint64_t pb, uint64_t biasb, int nh, int drel, int extent); /* 2026-12-09 */
int wubu_vk_graph_rec_l2clip_dgp(vk_graph_t *g, uint64_t xb, uint64_t sb, uint64_t gpb,
                                  int nh, int hd, float thr, int use_scale);
int wubu_vk_graph_rec_l2clip_tau(vk_graph_t *g, uint64_t xb, uint64_t sb, uint64_t gpb, int nh, int hd, float thr, int use_scale, float tau_alpha, float tau_floor); /* clip+logtau, use_dgp=0 */
int wubu_vk_graph_rec_rmsnorm_dgp(vk_graph_t *g, uint64_t xb, uint64_t wb, uint64_t ob, uint64_t gpb,
                                   int n, int rows, float eps, int weighted);
int wubu_vk_graph_rec_copy_dgp(vk_graph_t *g, uint64_t xb, uint64_t db, uint64_t gpb, int n, int cap);
void wubu_vk_graph_ring_maps(vk_graph_t *g, float **kraw, float **vraw, float **kcb, float **vcb);
/* conv_stream with device-gp append slot (slice 7g-d): ringb holds cap rows of raw history. */
int wubu_vk_graph_rec_conv_stream_dgp(vk_graph_t *g, uint64_t xb, uint64_t ringb, uint64_t wb, uint64_t ob, uint64_t gpb,
                                      int cap, int channels, int k);
int wubu_vk_graph_rec_shortconv_ring_dgp_ring(vk_graph_t *g, uint64_t xb, uint64_t wb, uint64_t ob, uint64_t gpb,
                                              int cap, int channels, int k);
/* Device-gp prewo record (slice 7g-b): same args as rec_attn2_prewo plus caller gp buffer.
 * GP BUFFER CONTRACT: {uint32 gp; uint32 cap;} -- BOTH words written by caller before replay
 * (cap=0 divides by zero in-shader: GPU fault/hang, found 2026-12-08). */
int wubu_vk_graph_rec_attn2_prewo_dgp(vk_graph_t *g, int64_t tid_q, const void *rows_q, int ty_q,
                                      int64_t tid_k, const void *rows_k, int ty_k,
                                      int64_t tid_v, const void *rows_v, int ty_v,
                                      int64_t tid_o, const void *rows_o, int ty_o, int n_orows,
                                      const float *norm_w, const float *q_clip, float eps, int n_in,
                                      int nh, int hd, int nkv, int gp, int cap, int conv_k,
                                      const float *k_conv_w, const float *v_conv_w,
                                      const float *K_hist, const float *V_hist,
                                      const float *bias_host, const float *sink_host,
                                      uint64_t xb_in, uint64_t gpb, uint64_t *attn_out_buf);
int wubu_vk_graph_rec_attn_ring_dgp(vk_graph_t *g, uint64_t qb, uint64_t kb, uint64_t vb, uint64_t bib,
                                    uint64_t sib, uint64_t ob, uint64_t gpb,
                                    int nh, int hd, int kdim, int kvh_stride, int ext, int cap);
#endif /* WUBU_VK_LANE_H */

/* Q2_0 (ggml type 42) down projection: n experts, one f32 activation each, results written into ys[i]. Returns 0 on
 * success, negative on decline -- the same convention as the CUDA multi-expert entry the engine calls. */
/* Multi-position Q2_0 down projection (slot 5, shaders/q2_0_gemm_m.comp): one expert slab read serves n_pos tokens.
 * xs is [expert][pos][n_in] and ys is [expert][pos][n_out], expert-major flat. Returns 0 or negative. */
int wubu_vk_q20_group_m(int64_t id, const void *rows, int n_rows_total, int n_in,
                        const int *idx, int n_exps, int n_out, int n_pos,
                        const float *xs, float *ys, int ty);
int wubu_vk_graph_rec_q20pack(vk_graph_t *g, uint64_t raw_, uint64_t out_, int rows, int nblk);
int wubu_vk_q20_arena_init(int rows, int n_in); /* dn arena carve (7h): WUBU_VK_DN_ARENA_MB opt-in */
int wubu_vk_q20_arena_ready(void);
int wubu_vk_q20_arena_slot(int64_t key);
int wubu_vk_q20_arena_fill(int64_t key, const void *raw_slab);
int wubu_vk_q20_arena_fill_batch(const int64_t *keys, const void **raws, int n, int *slots_out);
int wubu_vk_q20_arena_run(const int64_t *keys, const float *act, float *eo, int got);
void wubu_vk_q20_arena_stats(long *hits, long *misses, long *fills, int *slots_used, int *slots_total);
int wubu_vk_q20_group(int64_t id, const void *rows, int n_rows_total, int n_in,
                      const int *idx, int n_exps, int n_out, const float *const *xs, float **ys);
/* Multi-position IQ2_XXS gate_up (slot 10, shaders/iq2_gemm_m.comp): xs is [expert][pos][n_in] f32,
 * ys is [pos][expert][n_out]. Returns 0 or negative. */
int wubu_vk_iq2_group_m(int64_t id, const void *rows, int n_rows_total, int n_in,
                        const int *idx, int n_exps, int n_out, int n_pos,
                        const float *xs, float *ys);
/* Fused IQ1_S gate_up + softcapped-SwiGLU (one dispatch, F32 activations shared across experts,
 * per-expert scales esc[], ys [pos][expert][dff]). >0 success, 0 decline. */
int wubu_vk_iq_guact(int64_t id, const void *rows, int n_rows_total, int n_in,
                     const int *idx, int n_exps, int dff, const float *xs, int n_pos,
                     const float *esc, float *ys);

