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

#endif
