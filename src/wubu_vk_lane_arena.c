#define _GNU_SOURCE 1
/* wubu_vk_lane_arena.c -- residency pools/arena/eviction (leaf 2 of the
 * wubu_vk_lane.c split, 2026-12-10). Owns pool budgets, the pool-2 slab
 * arena, the entry hive alloc/free, pinning, LRU eviction. Shared types:
 * wubu_vk_lane_internal.h (entry, vk_lane_state_t L). */
#include "wubu_vk_lane_internal.h"
#include "wubu_vk_lane_wait.h"   /* vk_stinky_die */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

size_t L_res_bytes;
size_t L_pool_bytes[3]; /* 0 legacy/expert union, 1 dense, 2 expert slabs (2026-12-09) */
long g_evict_pool[3];   /* evictions per pool (cyclic-thrash detector) */
size_t g_q20_arena_bytes; /* dn arena carve, deducted from pool budgets (7h) */

/* Two-pool residency (llama.cpp MoE-cache lesson: dense weights resident FIRST, experts spill).
 * IMPLEMENTED BUT DEFAULT OFF -- measured verdict on this box/model (2026-12-06): total device
 * working set (DN unions ~6.5 GB + dense ty8/12/13/14 ~0.63 GB + ty23 head ~0.5 GB) exceeds the
 * 7523 MB budget, so any split starves one pool into the cyclic-eviction cliff (pool1=640MB:
 * 1057 evictions, 28.5s; pool1=768MB with head in pool0: 789 pool-0 evictions, 48s; single-pool
 * legacy: 34 uploads, 5.3s -- all same 15-token DN input, IDS identical). The plumbing stays for
 * experimentation (WUBU_VK_DENSE_MB>0; WUBU_VK_NO_DENSE_POOL=1 forces legacy): on a larger card
 * the upstream layout (dense resident + expert LRU) is the right shape and this is its on-ramp. */
size_t dense_pool_bytes(void) {
    static size_t d; static int init;
    if (!init) {
        init = 1;
        const char *ev = getenv("WUBU_VK_DENSE_MB");
        d = (ev && !getenv("WUBU_VK_NO_DENSE_POOL")) ? (size_t) atoll(ev) * 1024u * 1024u : 0;   /* default OFF: see verdict above */
    }
    return d;
}
size_t slab_pool_bytes(void) { /* pool 2: expert slabs (ty42 down), own budget so slab misses can never evict dense entries */
    static size_t d; static int init;
    if (!init) { init = 1; const char *ev = getenv("WUBU_VK_SLAB_MB"); d = ev ? (size_t) atoll(ev) * 1024u * 1024u : (size_t) 4096u * 1024u * 1024u; } /* default: slab pool on (measured 1.33 vs 0.81 tok/s) */
    return d;
}
size_t pool_budget(int pool) {
    size_t total = cache_budget();
    if (total > g_q20_arena_bytes) total -= g_q20_arena_bytes; /* arena carve comes off the top (7h) */
    const size_t dense = dense_pool_bytes();
    const size_t slab = slab_pool_bytes();
    if (pool == 1) return dense < total ? dense : total;
    if (pool == 2) return slab < total ? slab : total;
    return total > dense + slab ? total - dense - slab : 0;
}
int pool_of_ty(int ty) {
    if ((ty == 42 || ty == 16 || ty == 17 || ty == 19 || ty == 22) && slab_pool_bytes()) return 2; /* expert slabs (gu IQ types + dn Q2_0): bounded LRU pool, dense untouchable (Strata Phase-3 shape, 2026-12-09) */
    if (!dense_pool_bytes()) return 0;
    /* ty23 (IQ4_XS) stays pool 0: the LM-head entry alone is ~500MB device bytes, which thrashes a
     * 640MB dense pool cyclically against ty8/12/13/14 (measured: 1057 pool-1 evictions, 28.5 s run).
     * Pool 1 is the small dense projections reused every token; pool 0 keeps head + expert unions. */
    return (ty == 8 || ty == 12 || ty == 13 || ty == 14) ? 1 : 0;
}
/* ---- Pool-2 slab arena (2026-12-09): per-slab buffer OBJECTS bound into chunked device
 * memory -- vkAllocateMemory once per 256MB chunk instead of twice per slab (measured pair
 * alloc 171 us/finish; create+bind ~3 us). Descriptors/copies unchanged (own VkBuffer each,
 * offset 0). Exact-size range bins recycle; chunks live for the process. Escape IN2_NO_ARENA=1. */
#define ARENA_CHUNK ((VkDeviceSize) 256ull * 1024 * 1024)
static struct { VkDeviceMemory mem; VkDeviceSize used; } g_arena[64];
static int g_arena_n; static VkDeviceSize g_arena_bytes;
static struct { int chunk; VkDeviceSize off, need; } g_arena_free[16384];
static int g_arena_free_n;
static VkDeviceSize g_arena_align;
int arena_ensure_align(void)
{
    if (g_arena_align) return 1;
    VkBuffer b; VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bi.size = 256; bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (vkCreateBuffer(L.dev, &bi, NULL, &b) != VK_SUCCESS) return 0;
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(L.dev, b, &mr);
    vkDestroyBuffer(L.dev, b, NULL);
    g_arena_align = mr.alignment < 256 ? 256 : mr.alignment;
    return 1;
}
int arena_new_chunk(void)
{
    if (g_arena_n >= 64) return -1;
    VkBuffer b; VkDeviceMemory m;
    if (!buf_make(ARENA_CHUNK, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &b, &m, NULL)) return -1;
    vkDestroyBuffer(L.dev, b, NULL);   /* memory outlives the probe buffer */
    g_arena[g_arena_n].mem = m; g_arena[g_arena_n].used = 0;
    g_arena_bytes += ARENA_CHUNK;
    return g_arena_n++;
}
int arena_range_alloc(VkDeviceSize need, int *chunk_out, VkDeviceSize *off_out)
{
    for (int i = g_arena_free_n - 1; i >= 0; --i)
        if (g_arena_free[i].need == need) {
            *chunk_out = g_arena_free[i].chunk; *off_out = g_arena_free[i].off;
            g_arena_free[i] = g_arena_free[--g_arena_free_n]; return 1;
        }
    if (need > ARENA_CHUNK) return 0;
    if (g_arena_n == 0 || g_arena[g_arena_n - 1].used + need > ARENA_CHUNK) {
        if (g_arena_bytes + ARENA_CHUNK > pool_budget(2) + ARENA_CHUNK) return 0;
        if (arena_new_chunk() < 0) return 0;
    }
    *chunk_out = g_arena_n - 1; *off_out = g_arena[g_arena_n - 1].used;
    g_arena[g_arena_n - 1].used += need;
    return 1;
}
void arena_range_free(int chunk, VkDeviceSize off, VkDeviceSize need)
{
    if (g_arena_free_n < 16384) {
        g_arena_free[g_arena_free_n].chunk = chunk;
        g_arena_free[g_arena_free_n].off = off;
        g_arena_free[g_arena_free_n].need = need;
        ++g_arena_free_n;
    }
}
int arena_pair_alloc(VkDeviceSize wb, VkDeviceSize sb, VkBufferUsageFlags usage, entry *e)
{
    if (!arena_ensure_align()) return 0;
    const VkDeviceSize aw = (wb + g_arena_align - 1) & ~(g_arena_align - 1);
    const VkDeviceSize need = aw + sb;
    int chunk; VkDeviceSize off;
    if (!arena_range_alloc(need, &chunk, &off)) return 0;
    VkDeviceMemory mem = g_arena[chunk].mem;
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bi.usage = usage; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    bi.size = wb;
    if (vkCreateBuffer(L.dev, &bi, NULL, &e->w) != VK_SUCCESS) { arena_range_free(chunk, off, need); return 0; }
    bi.size = sb;
    if (vkCreateBuffer(L.dev, &bi, NULL, &e->ws) != VK_SUCCESS) { vkDestroyBuffer(L.dev, e->w, NULL); e->w = VK_NULL_HANDLE; arena_range_free(chunk, off, need); return 0; }
    if (vkBindBufferMemory(L.dev, e->w, mem, off) != VK_SUCCESS || vkBindBufferMemory(L.dev, e->ws, mem, off + aw) != VK_SUCCESS) {
        vkDestroyBuffer(L.dev, e->w, NULL); vkDestroyBuffer(L.dev, e->ws, NULL);
        e->w = e->ws = VK_NULL_HANDLE; arena_range_free(chunk, off, need); return 0; }
    e->wm = mem; e->wsm = VK_NULL_HANDLE;
    e->arena_chunk = chunk; e->arena_off = off; e->arena_need = need;
    return 1;
}
void entry_release_buffers(entry *e)
{
    if (e->w) vkDestroyBuffer(L.dev, e->w, NULL);
    if (e->ws) vkDestroyBuffer(L.dev, e->ws, NULL);
    e->w = VK_NULL_HANDLE; e->ws = VK_NULL_HANDLE;
    if (e->arena_chunk >= 0) { arena_range_free(e->arena_chunk, e->arena_off, e->arena_need); e->arena_chunk = -1; }
    else { if (e->wm) vkFreeMemory(L.dev, e->wm, NULL); if (e->wsm) vkFreeMemory(L.dev, e->wsm, NULL); }
    e->wm = VK_NULL_HANDLE; e->wsm = VK_NULL_HANDLE;
}

/* FIFO eviction was the residency cache's worst policy for this workload: the visit order is layer-major and cyclic
 * (every token walks layers 0..39), so the oldest-inserted entries are exactly the ones the next token needs first.
 * Hits stamp a tick; eviction takes the coldest. Pointer-safe (no struct moves -- callers hold entry pointers). */
pthread_mutex_t g_cache_mtx = PTHREAD_MUTEX_INITIALIZER;   /* residency cache: lookup + upload + descriptor alloc */
entry *hive_alloc_entry(void)
{
    if (L.cache_hive.elem_size == 0 &&
        wb_hive_init(&L.cache_hive, sizeof(entry), WUBU_VK_HIVE_CHUNK) != 0) return NULL;
    if (wb_hive_live(&L.cache_hive) >= WUBU_VK_HIVE_MAX) return NULL;
    entry *e = wb_hive_emit(&L.cache_hive);
    if (!e) return NULL;
    memset(e, 0, sizeof *e); e->hive_idx = 1;   /* >0: hive-owned, drop-safe (scratch entries stay <=0) */
    L.cache_n++;
    return e;
}
void hive_free_entry(entry *e)
{
    if (!e || e->hive_idx <= 0) return;   /* scratch/foreign entries are never dropped through the hive */
    wb_hive_drop(&L.cache_hive, e);
    e->hive_idx = -1;                     /* double-free safe (the old index-keeping free was not) */
    L.cache_n--;
}
int g_up_fault;   /* upload-batch fault latch (defined here: eviction lanes read it) */
#define WUBU_VK_HOT_HITS 8u   /* hits at which an entry counts as proven-hot for eviction classing */
unsigned wubu_vk_hot_hits(void) { static unsigned v; static int init; if (!init) { init = 1; const char *e2 = getenv("IN2_HOT_HITS"); v = e2 ? (unsigned) atoi(e2) : WUBU_VK_HOT_HITS; } return v; }
struct evict_scan { int pool, hot_guard; entry *best_nh, *best_pool, *best_any;
                    unsigned long long t_nh, t_pool, t_any; };
static int evict_scan_cb(void *elem, void *user) {
    entry *ce = elem;
    struct evict_scan *sc = user;
    if (ce->pins > 0 || (ce->uploading && !g_up_fault)) return 0;
    if (!sc->best_any || ce->lru_tick < sc->t_any) { sc->best_any = ce; sc->t_any = ce->lru_tick; }
    if (ce->pool != sc->pool) return 0;
    if (!sc->best_pool || ce->lru_tick < sc->t_pool) { sc->best_pool = ce; sc->t_pool = ce->lru_tick; }
    if (sc->hot_guard && ce->hits >= wubu_vk_hot_hits()) return 0;   /* proven-hot: pass A skips */
    if (!sc->best_nh || ce->lru_tick < sc->t_nh) { sc->best_nh = ce; sc->t_nh = ce->lru_tick; }
    return 0;
}
int cache_evict_oldest(int pool) {
    if (L.cache_n <= 0) return 0;
    /* one foreach pass computes the old three sequential minima at once:
     * pass A non-hot-in-pool, pass B any-in-pool, pass C global coldest unpinned */
    struct evict_scan sc = { pool, !getenv("IN2_NO_HITSCORE"), NULL, NULL, NULL, 0, 0, 0 };
    wb_hive_foreach(&L.cache_hive, evict_scan_cb, &sc);
    entry *e = sc.best_nh ? sc.best_nh : (sc.best_pool ? sc.best_pool : sc.best_any);
    if (!e) return 0;   /* everything pinned: caller declines the upload (CPU fallback) */
    /* no vkDeviceWaitIdle here: evict_make_room idles ONCE before the whole batch (below) */
    if (getenv("IN2_VK_EVICT")) fprintf(stderr, "EVICT id=%lld ty=%d bytes=%zu res=%zu cache_n=%d pins=%d\n",
        (long long) e->id, e->ty, e->bytes, L_res_bytes, L.cache_n, e->pins);
    entry_release_buffers(e);
    if (e->ds)  vkFreeDescriptorSets(L.dev, L.dp, 1, &e->ds);
    if (e->dsg) vkFreeDescriptorSets(L.dev, L.dpg, 1, &e->dsg);
    L_res_bytes -= (e->bytes < L_res_bytes ? e->bytes : L_res_bytes);
    L_pool_bytes[e->pool] -= (e->bytes < L_pool_bytes[e->pool] ? e->bytes : L_pool_bytes[e->pool]);
    ++g_evict_pool[e->pool];
    hive_free_entry(e);   /* stable slots: no compaction slide */
    return 1;
}
void entry_pin(entry *e) {
    pthread_mutex_lock(&g_cache_mtx);
    e->pins++;
    pthread_mutex_unlock(&g_cache_mtx);
}
void entry_unpin(entry *e) {
    if (!e) return;
    pthread_mutex_lock(&g_cache_mtx);
    if (e->pins > 0) e->pins--;
    pthread_mutex_unlock(&g_cache_mtx);
}
size_t cache_budget(void) {
    static size_t b;
    if (!b) {
        const char *ev = getenv("WUBU_VK_BUDGET_MB");
        if (ev) {
            b = (size_t) atoll(ev) * 1024u * 1024u;
        } else {
            /* Ask the device instead of guessing: the largest device-local heap, minus a reserve for KV, output
             * and slack. The old flat 5500 MB sat below this model's per-token working set (~6.5 GB of down-proj
             * unions on the DN lane), so the residency cache thrashed -- 465 uploads / 84 GB re-sent in one
             * 15-token run, 38.6 s of a 48.4 s wall. At 6800 MB the same run uploads 31 tensors in 5.6 s (measured
             * both, DN lane, same input). WUBU_VK_RESERVE_MB resizes the reserve; WUBU_VK_BUDGET_MB overrides all. */
            const char *rv = getenv("WUBU_VK_RESERVE_MB");
            const size_t reserve = (size_t) (rv ? atoll(rv) : 1024) * 1024u * 1024u;
            size_t heap = 0;
            if (L.phys) {
                VkPhysicalDeviceMemoryProperties mp;
                vkGetPhysicalDeviceMemoryProperties(L.phys, &mp);
                for (uint32_t t = 0; t < mp.memoryTypeCount; ++t) {
                    if (!(mp.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) continue;
                    const size_t hs = (size_t) mp.memoryHeaps[mp.memoryTypes[t].heapIndex].size;
                    if (hs > heap) heap = hs;
                }
            }
            b = heap > reserve ? heap - reserve : (size_t) 5500 * 1024u * 1024u;
            if (getenv("IN2_VK_DEBUG"))
                fprintf(stderr, "cache_budget: heap=%.0f MB reserve=%.0f MB budget=%.0f MB\n",
                        (double) heap / 1e6, (double) reserve / 1e6, (double) b / 1e6);
        }
    }
    return b;
}

/* Evict until a tensor of `need` bytes fits the budget and the slot array. Returns whether it fits after eviction.
 * Callers ask BEFORE repacking, so a declined upload costs nothing. */
int evict_make_room(size_t need, int pool) {
    if (L.cache_n > 0 && (L.cache_n >= WUBU_VK_HIVE_MAX
           || L_pool_bytes[pool] + need > pool_budget(pool)
           || L_res_bytes + need > cache_budget()))
        vkDeviceWaitIdle(L.dev);   /* once per batch, not per eviction: destroys below are then safe */
    while (L.cache_n > 0 && (L.cache_n >= WUBU_VK_HIVE_MAX
           || L_pool_bytes[pool] + need > pool_budget(pool)
           || L_res_bytes + need > cache_budget())) {
        if (!cache_evict_oldest(pool)) break;   /* all pinned: decline rather than destroy live buffers */
    }
    int ok = L.cache_n < WUBU_VK_HIVE_MAX && L_pool_bytes[pool] + need <= pool_budget(pool)
           && L_res_bytes + need <= cache_budget();
    if (!ok) vk_stinky_die("evict_make_room:residency-exhausted");   /* decline would fall back to CPU */
    return ok;
}

