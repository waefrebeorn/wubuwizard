#ifndef WUBU_VK_LANE_INTERNAL_H
#define WUBU_VK_LANE_INTERNAL_H
/* Internal to the wubu_vk_lane split: shared types/state for the leaves.
 * Public surface stays wubu_vk_lane.h. IQ_SLOTS, entry and the lane state
 * struct live here (single owner) -- leaves include this, never copy. */
#include <stdint.h>
#include <stddef.h>
#include <pthread.h>
#include <vulkan/vulkan.h>
#include "wb_hive.h"
#include "wubu_vk_lane.h"   /* WUBU_VK_DEVNAME_MAX etc. (public surface) */

#define WUBU_VK_HIVE_MAX 8192            /* hive cap: entry slots (grown in 64-entry chunks) */
#define WUBU_VK_HIVE_CHUNK 64

#define IQ_SLOTS 11   /* +1: iq2m multi-position IQ2_XXS gate_up (iq2_gemm_m) */

typedef struct {
    int64_t id;
    int n_rows, n_in, nblk, ty;
    VkBuffer w, ws;
    VkDeviceMemory wm, wsm;
    VkDescriptorSet ds;
    VkDescriptorSet dsg;      /* the group layout: one extra binding for the expert row bases */
    size_t bytes;             /* device bytes this entry holds, for the residency budget */
    int nb256;                /* 256-weight blocks per row; 0 for the Q8 tensors */
    unsigned long long lru_tick;   /* last-use stamp: eviction takes the coldest, not the oldest inserted */
    unsigned hits;                 /* resolve hits: >= HOT_HITS means proven-hot (Atomic/qwen4_fast placement lesson:
                                      * hot experts must survive eviction rounds, not just be recently touched) */
    int pool;                      /* residency pool: 0 = expert/DN unions, 1 = dense (partitioned budgets) */
    uint64_t gen;                  /* bumped on every (re)upload into this slot: ctx descriptor sets key on it,
                                      because eviction destroys e->w/e->ws while cached sets may still bind them */
    int pins;                      /* >0 while a submission between begin and collect reads e->w/e->ws:
                                      eviction must not destroy buffers mid-record (dispatch fault wedge) */
    int uploading;                 /* async DMA in flight: eviction skips, cache_get_pinned waits */
    int hive_idx;                  /* stable slot index in the entry hive (-1 for scratch entries) */
    int arena_chunk;               /* >=0: w/ws are buffer objects bound into this arena chunk range */
    pthread_mutex_t pk_mtx; pthread_cond_t pk_cv; int pk_state; /* async-pack reservation: 0 packing, 1 recorded, 2 failed (memset-zero = valid init) */
    VkDeviceSize arena_off, arena_need;
} entry;

typedef struct {
    int state;                 /* 0 = untried, 1 = ready, -1 = unavailable */
    VkInstance inst; VkPhysicalDevice phys; VkDevice dev; VkQueue q; uint32_t qfam; uint32_t qidx;   /* queue index in family (async-compute modes) */
    VkCommandPool pool; VkCommandBuffer cb; VkFence fence;
    VkCommandBuffer up_cb[2]; VkFence up_fence[2];   /* upload DMA: own CBs/fences (2 slots, IN2_UPDBL) -- recording L.cb here raced np/ns/matvec recorders (cross-mutex) */
    VkDescriptorSetLayout dsl; VkPipelineLayout pl; VkPipeline pipe;
    VkDescriptorPool dp;
    /* IQ2/IQ1 expert lane: the original packed blocks, dispatched as one group per layer-visit */
    VkDescriptorSetLayout dslg; VkPipelineLayout plg; VkPipeline pipeg[IQ_SLOTS];
    VkPipelineLayout plg_np; VkPipeline pipeg_np[IQ_SLOTS];   /* 4-row batched expert lane, per format */
    VkPipeline pipeg_ns[IQ_SLOTS];                            /* N-stationary lane (NS_N positions per dispatch), per format */
    int dot4;
    int cmat;   /* VK_KHR_cooperative_matrix enabled on the device (prefill GEMM) */   /* shaderIntegerDotProduct: packed 4x8 dot products are available */
    /* Q2_0 down lane: f32 activation, one per expert, staged host-side then mirrored device-local in the same submission */
    VkBuffer xq, dxq; VkDeviceMemory xqm, dxqm; float *xq_map;
    long q_calls; double q_fill;
    VkDescriptorPool dpg;
    VkBuffer expo; VkDeviceMemory expom, expond; uint32_t *expo_map;
    uint32_t *expo_dn_map;   /* second region of the same buffer: the down lane's expert table, so it can be written
                              * while a gate_up dispatch is still in flight without disturbing it */
    long iq_dispatches, iq_uploads; double iq_upload_s, iq_dispatch_s;
    VkBuffer act, acts, out;
    VkBuffer sx;              /* sum(x) per 16-value half -- the affine offset term, PRIVATE to the q8/matvec set */
    VkDeviceMemory actm, actsm, outm;
    VkDeviceMemory sxm;
    /* device-local mirrors of the activation: the kernel reads these, so a 2304-element activation is not fetched over
     * PCIe by every workgroup. The host-written copies stay where they are and are a two-command copy away. */
    VkBuffer dact, dacts;
    VkDeviceMemory dactm, dactsm;
    long iq_pending;             /* floats owed to the caller by collect() */
    float *act_map; float *acts_map; float *out_map;
    float *sx_map;
    /* Entry hive: WuBuHIVE wb_hive (stable slots, O(1) drop, grows on demand). Entry addresses never
     * move (no compaction slide), so pinned entry* stay valid across uploads/evictions. */
    wb_hive cache_hive;
    int cache_n;   /* live entries (mirrors wb_hive_live; kept for the existing counters/prints) */
    VkPipeline pipe_bt;    /* q8_gemm_bt: weight-stationary over an 8-token tile */
    VkPipeline pipe_bt1;   /* q8_gemm_bt1: TOK=1 coalesced staged variant (IN2_BT1) */
    long dispatches, hits, uploads;
    double upload_s, dispatch_s, copy_s;
    char devname[WUBU_VK_DEVNAME_MAX];
} vk_lane_state_t;

extern vk_lane_state_t L;

/* buf_make/vk_fail: defined in wubu_vk_lane.c core, used by leaves */
int vk_fail(const char *what, VkResult r);
int buf_make(VkDeviceSize bytes, VkBufferUsageFlags usage, VkMemoryPropertyFlags props, int map,
             VkBuffer *buf, VkDeviceMemory *mem, void **mapped);

/* arena leaf (wubu_vk_lane_arena.c) */
size_t pool_budget(int pool);
int pool_of_ty(int ty);
size_t cache_budget(void);
int evict_make_room(size_t need, int pool);
int arena_pair_alloc(VkDeviceSize wb, VkDeviceSize sb, VkBufferUsageFlags usage, entry *e);
void entry_release_buffers(entry *e);
entry *hive_alloc_entry(void);
void hive_free_entry(entry *e);
void entry_pin(entry *e);
void entry_unpin(entry *e);
extern size_t L_res_bytes;
extern size_t L_pool_bytes[3];
extern long g_evict_pool[3];
extern size_t g_q20_arena_bytes;
extern int g_up_fault;
extern pthread_mutex_t g_cache_mtx;   /* residency cache mutex (arena leaf def) */


/* ---- leaf 3 (ctx): slot/ctx types, shared decls ---- */
#define VK_LANE_MAX_EXPS  8              /* experts visited per layer-visit */
#define VK_LANE_MAX_OUT   (4u * 1024u * 1024u)
#define VK_LANE_MAX_IN    (16 * 1024)
#define VK_LANE_CACHE     512
#define VK_LANE_ROWS_WG_NV4 4
#define VK_LANE_ROWS_WG   8
#define VK_LANE_CONV_WG    256
#define VK_LANE_POS_SHARE 8
#define VK_LANE_MAX_ENTRIES (VK_LANE_MAX_EXPS * VK_LANE_MAX_POS)
#ifndef VK_MULTI_MAX
#define VK_MULTI_MAX 64
#endif

typedef struct {
    const char *name;      /* for diagnostics: a mismatch names the format, not just a number */
    int ty;                /* the ggml type whose geometry this slot uses: bytes and elements come from gguf_reader */
    int words;             /* push-constant words the kernel reads: the layout MUST cover the max of these */
    int rows_wg;           /* rows per workgroup: MUST match ROWS_PER_WG in this row's shader, and drives the dispatch grid */
    const char *spv;       /* single-position kernel */
    const char *spv_np;    /* multi-position kernel, NULL when the format has none yet */
} iq_slot_t;

extern const iq_slot_t iq_slots[];
typedef struct { VkBuffer b; VkDeviceMemory m; void *map; size_t cap; } stage_slot_t;
typedef struct iq_ctx {
    VkCommandPool pool; VkCommandBuffer cb; VkFence fence; VkDescriptorPool dpool;
    VkBuffer act, acts, dact, dacts, out, expo;
    VkDeviceMemory actm, actsm, dactm, dactsm, outm, expom;
    VkCommandBuffer cb_dn; VkFence fence2;   /* split-submit chain: dn leg CB/fence */
    VkBuffer gu_stage, dxq;      /* chain-only: gate_up output staging + act output/down input (f32) */
    VkBuffer expo_dn; VkDeviceMemory expo_dnm; uint32_t *expo_dn_map;   /* down-only expo table (gate expo lives in cx->expo) */
    VkBuffer dng_w, dng_ws; VkDeviceMemory dng_wm, dng_wsm; size_t dng_cap;   /* device gather of resident dn slabs */
    VkBuffer gug_w, gug_ws; VkDeviceMemory gug_wm, gug_wsm; size_t gug_cap, gug_scap;   /* gather-mode visit buffers (iq_begin_inner) */
    entry *gat[64]; int gat_n;   /* slab entries pinned for the in-flight gathered visit */
    uint64_t gat_gen;   /* bumped when the gather buffers realloc: invalidates the fake entry's cached set */
    VkDeviceMemory gusm, dxqm;
    VkDescriptorSet act_ds;      /* act kernel set over THIS ctx's buffers (from the arena pool: never reset) */
    VkQueryPool tsq;             /* chain-leg timestamps (IN2_CHAIN_TS) */
    struct { int64_t id; VkDescriptorSet ds; uint64_t gen; } qsets[64];   /* down-contract sets, keyed like sets[] */
    int nqsets;
    VkDescriptorSet qds_slot[VK_LANE_MAX_EXPS];   /* persistent chain down sets per expert slot (2026-12-09) */
    int64_t qds_slot_id[VK_LANE_MAX_EXPS]; uint64_t qds_slot_gen[VK_LANE_MAX_EXPS];
    VkBuffer qds_slot_w[VK_LANE_MAX_EXPS]; int qds_slot_gather[VK_LANE_MAX_EXPS];
    float *act_map; float *acts_map; float *out_map; uint32_t *expo_map;
    long pending;
    entry *pinned;   /* residency entry pinned for the in-flight submission (NULL when none) */
    struct { int64_t id; VkDescriptorSet ds; uint64_t gen; } sets[512];   /* keyed by tensor id+gen: entry ADDRESSES move under eviction compaction */
    int nsets;
} iq_ctx_t;

extern _Thread_local iq_ctx_t *g_iq_ctx;
typedef struct mv_ctx {
    VkCommandPool pool; VkCommandBuffer cb; VkFence fence; VkDescriptorPool dpool;
    VkBuffer act, sx, out; VkDeviceMemory actm, sxm, outm;
    float *act_map, *sx_map, *out_map;
    size_t out_cap;   /* floats */
    struct { int64_t id; VkDescriptorSet ds; uint64_t gen; } sets[512];
    int nsets;
    /* Deferred recording (wubu_vk_bt_defer_*): several bt calls record into cx->cb back-to-back
     * (own act/sx/out slices via pc.xbase/ybase), ONE submit+wait at collect. */
    int deferring;
    size_t def_act, def_sx, def_out;
    struct { float *y; size_t off, n; } def_pend[16];
    int def_n;
} mv_ctx_t;

VkShaderModule load_spv(const char *path);
extern pthread_mutex_t g_iq_submit_mtx;
extern double g_gap_total_s; extern long g_gap_n; extern double g_gap_last_s; extern int g_gap_on;
extern double g_gap2_total_s; extern long g_gap2_n;
void iq_ctx_destroy(iq_ctx_t *cx);
int mv_ctx_reserve_out(mv_ctx_t *cx, size_t need_floats);
VkDescriptorSet mv_ctx_ds(const entry *e, mv_ctx_t *cx);
void write_set_guact_ctx(VkDescriptorSet ds, VkBuffer w, VkBuffer ws, const iq_ctx_t *cx);
void write_set_g_ctx(VkDescriptorSet ds, VkBuffer w, VkBuffer ws, const iq_ctx_t *cx);
VkDescriptorSet iq_ctx_ds(const entry *e, iq_ctx_t *cx);
void up_flush(void);
void up_drain(void);
int stage_begin(size_t wbytes, size_t sbytes,                        VkBuffer *sw, VkDeviceMemory *swm, void **swm_map,                        VkBuffer *sws, VkDeviceMemory *swsm, void **swsm_map);
void stage_abort(VkBuffer sw, VkDeviceMemory swm, VkBuffer sws, VkDeviceMemory swsm, size_t wcap, size_t scap);
int entry_alloc_buffers(entry *e, int ty, size_t wbytes, size_t sbytes, int pool, int scratch);
void write_set_q(VkDescriptorSet ds, VkBuffer w, VkBuffer ws);
void write_set_g(VkDescriptorSet ds, VkBuffer w, VkBuffer ws);
void write_set_g_dxq(VkDescriptorSet ds, VkBuffer w, VkBuffer ws);
VkPipeline pipe_for(int slot);
VkPipeline pipe_tiled(void);
VkResult vk_submit_locked(VkSubmitInfo *si, VkFence fence);
void in2_submit_hist_dump(void);
void up_stage_free_range(int lo, int hi);
int stage_pool_pop(stage_slot_t *pool, int *pn, size_t need, VkBuffer *b, VkDeviceMemory *m, void **map);
void stage_pool_push(stage_slot_t *pool, int *pn, VkBuffer b, VkDeviceMemory m, void *map, size_t cap);

extern _Thread_local mv_ctx_t *g_mv_ctx;
extern double g_gup_ev, g_gup_st, g_gup_pk, g_gup_fn; extern long g_gup_n;
extern long g_gather_first_n, g_gather_remiss_n;
extern long g_pipe_creates, g_pipe_fails, g_spv_fails;
extern void *g_rn_hist_p[16]; extern long g_rn_hist_n[16];
extern pthread_mutex_t g_ctx_init_mtx;
extern unsigned long long g_lru_tick;   /* LRU stamp counter (main-file def) */
float vk_f16(uint16_t h);   /* main-file def (preamble helper, shared with leaves) */
void write_set(VkDescriptorSet ds, VkBuffer w, VkBuffer ws);
const char *iq_spv_a32(int slot);

entry *cache_get_inner(int64_t id);
entry *cache_get_pinned(int64_t id);
entry *stage_reserve(int64_t id, int ty, int n_rows, int n_in, int nblk, size_t wbytes, size_t sbytes, int pool);
entry *stage_finish(int64_t id, int ty, int n_rows, int n_in, int nblk,                            VkBuffer sw, VkDeviceMemory swm, VkBuffer sws, VkDeviceMemory swsm,                            size_t wbytes, size_t sbytes, entry *scratch, int pool, int async, entry *reserved);
entry *cache_upload(int64_t id, const void *rows, int ty, int n_rows, int n_in, int nblk);
entry *cache_upload_ex(int64_t id, const void *rows, int ty, int n_rows, int n_in, int nblk, entry *scratch, int pool);
iq_ctx_t *iq_ctx_create(void);
iq_ctx_t *iq_ctx_get(void);
mv_ctx_t *mv_ctx_get(void);
int buf_make_pair(VkDeviceSize wb, VkDeviceSize sb, VkBufferUsageFlags usage, VkBuffer *wbuf, VkDeviceMemory *mem, VkBuffer *sbuf);

/* ---- leaf 4 (pack) ---- */
extern _Thread_local float *tl_act_map;
extern _Thread_local float *tl_acts_map;
void iq_pack_into(int ty, const unsigned char *base, int n_rows, int nb256, int W, int dstride, int BB, size_t rb, int32_t *pw, float *ps, int nth);
entry *cache_upload_iq_async(int64_t id, const void *rows, int ty, int n_rows, int n_in, int async);
entry *cache_upload_iq(int64_t id, const void *rows, int ty, int n_rows, int n_in);
void iq_gather_promise(int64_t sid, const void *rows_ex, int ty, int n_rows_ex, int n_in);
entry *cache_upload_iq_inner(int64_t id, const void *rows, int ty, int n_rows, int n_in, int async);
void quant_act_at(const float *x, int nblk, int woff, int soff);
void quant_act_q80_at(const float *x, int ngroups, int woff, int soff);
void quant_act(const float *x, int nblk);
void act_f32_at(const float *x, int n, int foff);
int iq_a32_ty(int ty);
int iq_a32_slot(int slot);
int prefetch_enqueue(int64_t id, const void *rows, int ty, int n_rows, int n_in);
int pk_enqueue(entry *e, const void *rows, int ty, int n_rows, int n_in);
/* IQ slot geometry accessors (defs in wubu_vk_lane.c preamble) */
int iq_slot(int ty);
float ue4m3_to_f32(unsigned char);   /* owner: wubu_dequant_fp4.c (decl was main-preamble only) */
int sid_seen_before(int64_t sid);    /* ctx leaf def */
int cache_evict_oldest(int pool);    /* arena leaf def */
int iq_blk_of(int s);
int iq_elems_of(int s);
#define IQ_WORDS(s)   (iq_slots[(s)].words)
#define IQ_BLK(s)     iq_blk_of(s)
#define IQ_ELEMS(s)   iq_elems_of(s)
#define IQ_ROWS_WG(s) (iq_slots[(s)].rows_wg)
#define IQ_SPV(s)     (iq_slots[(s)].spv)
#define IQ_SPV_NP(s)  (iq_slots[(s)].spv_np)
extern pthread_mutex_t g_vk_lane_mtx;   /* group leaf def */
extern long g_vk_inits;                 /* main-file def */
extern double g_ts_ns; extern long g_ts_n;
extern long g_ready_calls, g_ready_inits;
extern unsigned long long g_lane_threads;
extern _Thread_local double g_iq_checks;
extern VkPipeline g_pipe_guact; extern VkPipelineLayout g_pl_guact;    /* group leaf defs */
extern VkPipeline g_pipe_q20pack; extern VkPipelineLayout g_pl_q20pack; extern VkDescriptorSetLayout g_dsl_q20pack;
typedef struct {
    VkBuffer buf; VkDeviceMemory mem;          /* carved arena (device-local) */
    VkBuffer stage; VkDeviceMemory stagem; unsigned char *stagep; /* thin-pack staging (mapped) */
    VkBuffer xbuf, obuf; VkDeviceMemory xm, om; float *xmap, *omap; /* activation/output staging (mapped) */
    VkCommandBuffer cb; VkFence fence;
    VkDescriptorSetLayout dsl; VkPipelineLayout pl; VkPipeline pipe; VkDescriptorSet ds; VkDescriptorSet pack_ds;
    struct { int64_t key; int32_t slot; } *tab; int tmask, nused;
    long *slot_cnt, *slot_last; int64_t *slot_key; long tick; long fills_since_decay;
    size_t slot_bytes, qbytes; int nslots, rows, n_in, nblk, ready, failed;
    long hits, misses, fills;
} q20_arena_t;
extern q20_arena_t Q20A;   /* group leaf def */
extern _Thread_local int t_iq_hold;   /* group leaf def */
extern _Thread_local double g_up_s; extern size_t g_up_b; extern long g_up_n;
extern VkQueryPool g_ts_pool; extern int g_ts_on; extern float g_ts_period;
extern long wubu_vk_rows_ty[64];
int iq_slot_m(int ty);
int wubu_vk_matvec_locked(int64_t tensor_id, const void *rows, int ty, int n_rows, int n_in, const float *x, int nn, float *y, mv_ctx_t *cx);
VkPipeline pipe_guact(void);
int iq_begin_inner(int64_t id, const void *rows, int ty, int n_rows_total, int n_in, const int *idx, const int *epos, int n_entries, int n_pos, int n_out, const float *x, int defer);
int act_ready(void);
int bt_defer_collect_ctx(mv_ctx_t *cx);
int q20pack_ready(void);
VkDescriptorSet iq_ctx_qds(iq_ctx_t *cx, const entry *e);
int iq_ctx_chain_ensure(iq_ctx_t *cx);
typedef struct {
    VkDescriptorSetLayout dsl; VkDescriptorPool pool; VkDescriptorSet ds;
    VkPipelineLayout pl; VkPipeline pipe;
    VkBuffer gu, sc, ac; VkDeviceMemory gum, scm, acm; float *gup, *scp, *acp;
    VkCommandBuffer cb; VkFence fence;   /* own submission: the expert lane keeps ITS command buffer open across a visit */
    int ready, failed;
} vk_act_state_t;
typedef struct {
    VkDescriptorSetLayout dsl; VkDescriptorPool pool; VkDescriptorSet ds;
    VkPipelineLayout pl; VkPipeline pipe;
    VkBuffer xb, wb, ob; VkDeviceMemory xbm, wbm, obm; float *xp, *wp, *op;
    int ready, failed;
} vk_rn_state_t;
extern vk_act_state_t A; extern vk_rn_state_t RN;
typedef struct vk_graph_s {
    VkCommandBuffer cb; VkFence fence;
    VkDescriptorPool pool;
    VkBuffer xb, wb, ab, sb, ob; VkDeviceMemory xbm, wbm, abm, sbm, obm;
    float *xmap, *wmap, *omap;
    entry *e;
    float *io_in_map, *io_out_map;      /* generic replay IO (slice 5c rec-op graphs) */
    VkBuffer gbufs[512]; VkDeviceMemory gmems[512]; float *gmaps[512]; int gnbufs;   /* graph-owned rec-op buffers */
    entry *pins[256]; int npins;                                /* whole-token entry pins (slice 6b) */
    VkBuffer gtmpb; VkDeviceMemory gtmpm; float *gtmpp;        /* set_io staging if caller passes none */
    size_t io_in_bytes, io_out_bytes;
    /* attn-chain slice: q/k/v projections + window K/V + bias/sink + proj-out entries */
    VkBuffer qb, kb, vb, bib, sib, aob;
    VkDeviceMemory qbm, kbm, vbm, bibm, sbm2, aobm;
    float *kmap, *vmap, *bibp, *sibp;
    entry *e_q, *e_k, *e_v, *e_o;
    VkBuffer krawb, vrawb, kcb, vcb, kcw, vcw, qclb;
    VkDeviceMemory krawm, vrawm, kcm, vcm, kcwm, vcwm, qclm;
    float *krawp, *vrawp, *qclp;
    int n_in, n_rows, rows_tok, recorded;
    float eps; int weighted;
    VkBuffer dbb; uint32_t *dbp; /* doorbell: fill at CB end, host spin-polls (7g-h) */
    double t_submit, ms_to_ring; long rings_mid, polls;
    VkQueryPool ts_pool;   /* IN2_TS: per-graph GPU timestamps (TOP at begin, BOTTOM at end) */
    int ts_armed;          /* begin wrote TOP; end writes BOTTOM only when armed (end-without-begin crashes NVIDIA) */
    int ts_mode;           /* TS split: set by record (1=msgs CB graph, 0=plain) */
    int ts_done;           /* poll may read results (re-armed per submit) */
    int ts_rec;            /* graph was timestamp-recorded (begin/end writes present) */
} vk_graph_t;

enum { WUBU_STAGE_ELEMS = 4194304 };   /* single owner (was duplicated in ops+graph sections) */
typedef struct {
    VkDescriptorSetLayout dsl; VkDescriptorPool pool; VkDescriptorSet ds;
    VkPipelineLayout pl; VkPipeline pipe;
    VkBuffer qb, kb, vb, bb, sb, ob; VkDeviceMemory qbm, kbm, vbm, bbm, sbm, obm;
    float *qp, *kp, *vp, *bp, *sp, *op;
    int ready, failed;
} vk_av_state_t;
extern vk_av_state_t AV;
extern VkDescriptorSetLayout g_dsl_sx; extern VkPipelineLayout g_pl_sx; extern VkPipeline g_pipe_sx;
extern double g_ts_gpu_ns; extern long g_ts_gpu_n;
extern double g_ts_mid_s; extern long g_ts_mid_n;
extern double g_ts_sub_s[2]; extern long g_ts_sub_n;
extern double g_ts_post_s[3]; extern long g_ts_post_n;
extern double g_ts_bt_s[3]; extern long g_ts_bt_n;
extern double g_ts_norm_s[2]; extern long g_ts_norm_n[2];
extern double g_ts_full_s[3]; extern long g_ts_full_n;
extern double g_ts_full2_s[3]; extern long g_ts_full2_n;
typedef struct {
    VkDescriptorSetLayout dsl_dw, dsl_cv; VkDescriptorPool pool; VkDescriptorSet ds_dw, ds_cv;
    VkPipelineLayout pl_dw, pl_cv; VkPipeline pipe_dw, pipe_cv;
    VkBuffer xb, stb, dib, dpb, dwb, ob; VkDeviceMemory xbm, stbm, dibm, dpbm, dwbm, obm;
    float *xp, *stp, *dip, *dpp, *dwp, *op;
    int ready, failed;
} vk_sd_state_t;

extern vk_sd_state_t SD;
int rn_ready(void); int sx_ready(void); int av_ready(void); int sd_ready(void);
void ts_bucket_add(void *ra, double sec);
void graph_barrier(VkCommandBuffer cb);
VkBuffer graph_buf_impl(vk_graph_t *g, size_t bytes, int mapped, float **out_map);
VkBuffer graph_buf_impl_dlp(vk_graph_t *g, size_t bytes, float **out_map); /* fwd: device-local variant for compute-read-heavy weight buffers */ VkBuffer graph_buf_impl(vk_graph_t *g, size_t bytes, int mapped, float **out_map);
int graph_ds_alloc(vk_graph_t *g, VkDescriptorSetLayout dsl, VkDescriptorSet *out);
void graph_ds_write(VkDescriptorSet ds, VkBuffer *bufs, int nbuf);
void graph_ds_write_off(VkDescriptorSet ds, VkBuffer *bufs, const VkDeviceSize *offs, int nbuf);
entry *graph_entry_resolve(int64_t tid, const void *rows, int ty, int n_rows, int n_in);
typedef struct {
    VkDescriptorSetLayout dsl; VkDescriptorPool pool; VkDescriptorSet ds;
    VkPipelineLayout pl; VkPipeline pipe;
    VkBuffer xb, sb; VkDeviceMemory xbm, sbm; float *xp, *sp;
    int ready, failed;
} vk_lc_state_t;

extern vk_lc_state_t LC;
typedef struct {
    VkDescriptorSetLayout dsl; VkDescriptorPool pool; VkDescriptorSet ds;
    VkPipelineLayout pl; VkPipeline pipe;
    VkBuffer qb, kb, vb, bib, sib, ob; VkDeviceMemory qbm, kbm, vbm, bibm, sbm, obm;
    float *qp, *kp, *vp, *bibp, *sibp, *op;
    int ready, failed;
} vk_ar_state_t;

extern vk_ar_state_t AR;
typedef struct {
    VkDescriptorSetLayout dsl; VkDescriptorPool pool; VkDescriptorSet ds;
    VkPipelineLayout pl; VkPipeline pipe;
    VkBuffer xb, wb, ob; VkDeviceMemory xbm, wbm, obm;
    float *xp, *wp, *op;
    int ready, failed;
} vk_sr_state_t;

extern vk_sr_state_t SR;
typedef struct { VkDescriptorSetLayout dsl; VkPipelineLayout pl; VkPipeline pipe; int ready, failed; } dgp_kernel_t;
extern dgp_kernel_t SRD, ARD, BTD, LCDK, RNDK, REL;
extern double g_cts_s[2]; extern long g_cts_n;
int wubu_vk_kernel2(const char *spv, VkDescriptorSetLayout dsl, uint32_t pcrange, VkPipelineLayout *pl_out, VkPipeline *pipe_out);
int wubu_vk_ds_layout(VkDescriptorSetLayout *dsl, int nbind);
int wubu_vk_ds_pool_set(VkDescriptorPool *pool, VkDescriptorSetLayout dsl, VkDescriptorSet *ds, VkBuffer *bufs, int nbuf);
int wubu_vk_ds_make(VkDescriptorPool pool, VkDescriptorSetLayout dsl, VkDescriptorSet *ds);
int lc_ready(void);
int ar_ready(void);
int sr_ready(void);
void write_set_q_ctx(VkDescriptorSet ds, VkBuffer w, VkBuffer ws, const iq_ctx_t *cx, VkDeviceSize dxq_off, VkDeviceSize out_off);
#endif
