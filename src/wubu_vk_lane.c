#define _GNU_SOURCE 1
/* wubu_vk_lane.c -- Vulkan compute lane for Q8_0 projections, with VRAM residency. See wubu_vk_lane.h.
 *
 * One owner of the card for this engine. Everything here is measured by tools/vk_q8_bench.c and tools/vk_lane_test.c:
 *   - upload once per tensor through a staging buffer (DMA), then resident in device-local memory keyed by tensor id;
 *   - per call only the activation and the result cross the bus, both in persistently mapped host-visible memory;
 *   - int8 weights packed four per word and never expanded to f32 on the device.
 *
 * The arithmetic is sum_b (dw[b] * da[b] * dot(w_b, a_b)) with f32 accumulation, i.e. the q8_0 x q8_0 shape ggml
 * uses, which is what the engine's shipping CPU lane computes too -- so the two are parity partners.
 */
#include "wubu_vk_lane.h"
#include "wb_hive.h"
#include <omp.h>   /* omp_in_parallel (dn ctx shared-path guard) */   /* WuBuHIVE library: the entry hive below is the real wb_hive, not a hand-rolled copy */
#include "wubu_k_repack.h"
#include <pthread.h>
#include <dlfcn.h>

#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "gguf_reader.h"   /* the enum that OWNS the type ids: this file must not carry its own copy of 16/17/22/19/40/42 */
#include "wubu_iq2q8.h"    /* in2_q8_0_quantise: the Q8_0 activation owner (nvfp4 staging below) */

#define VK_LANE_MAX_OUT   (4u * 1024u * 1024u)  /* output rows one launch may write: n_entries x n_out, 512 x 2304 = 1.18 M */
#define VK_LANE_MAX_IN    (16 * 1024)
#define VK_LANE_CACHE     512            /* distinct tensors held resident (legacy bound, pools) */
#define WUBU_VK_HIVE_MAX 8192            /* hive cap: entry slots (grown in 64-entry chunks) */
#define WUBU_VK_HIVE_CHUNK 64
#define VK_LANE_ROWS_WG_NV4 4            /* must match ROWS_PER_WG in shaders/nvfp4_group.comp (default 4) */
#define VK_LANE_ROWS_WG   8              /* must match ROWS_PER_WG in q8_gemm.comp and in every iq *_group.comp */
#define VK_LANE_CONV_WG    256            /* threads per workgroup for the SR/LC conv GEMV kernels; dispatch grid = ceil(kdim/VK_LANE_CONV_WG) */
#define VK_LANE_MAX_EXPS  8              /* experts visited per layer-visit */
/* Staging for the multi-position down GEMM (q2_0_gemm_m): the same expert set but n_pos tokens' activations and results.
 * A single-vector staging buffer holds only 16384/1152 = 14 positions at this model's DFF, so the buffers carry 8x that:
 * 4 MB host-cached in, 4 MB device-local. The output buffer (VK_LANE_MAX_ROWS*4*VK_MULTI_MAX = 10.5 MB) already covers
 * 113 positions x 8 experts x 2304 outputs, so only the input pair needs the multiplier. */
#define VK_LANE_POS_SHARE 8
#define VK_LANE_MAX_ENTRIES (VK_LANE_MAX_EXPS * VK_LANE_MAX_POS)   /* expert entries in a union launch */
/* Payload words and source bytes per 256-weight block, indexed by the format's slot. The card reads the block as it
 * sits in the file: no dequantise, no re-quantise, so the bytes moved are the bytes the file has. */
/* The fifth slot is Q2_0: 18-byte blocks of 64 weights, so its block COUNT per row is K/64, not K/256, and it is the
 * only slot whose kernel takes an f32 activation (the CPU's dot_row_q2_0 does, and this must match it token for token). */
/* slot 5 is the MULTI-POSITION Q2_0 down kernel (q2_0_gemm_m): same block layout as slot 4, same six-binding layout,
 * its 4th push word carries n_pos instead of the always-zero ybase. */
typedef struct {
    const char *name;      /* for diagnostics: a mismatch names the format, not just a number */
    int ty;                /* the ggml type whose geometry this slot uses: bytes and elements come from gguf_reader */
    int words;             /* push-constant words the kernel reads: the layout MUST cover the max of these */
    int rows_wg;           /* rows per workgroup: MUST match ROWS_PER_WG in this row's shader, and drives the dispatch grid */
    const char *spv;       /* single-position kernel */
    const char *spv_np;    /* multi-position kernel, NULL when the format has none yet */
} iq_slot_t;

/* ONE row per slot. These were five parallel arrays (iq_words, iq_blk, iq_elems, iq_spv, iq_spv_np) of two different
 * lengths, so a format could be added to four of them and silently not the fifth -- which is how slot 2 (iq2_s) ended up
 * with a NULL np entry and slot 5 (the q2_0 multi-position kernel) became unreachable from the np dispatch, whose bound was
 * a literal 4. A slot cannot be selected now without its shape and its shaders travelling with it. */
/* GPU-SIDE TIMING (IN2_TS). Every bandwidth figure in the ledger was submit-and-wait wall time: VKEXPS total includes the fence,
 * dispatch= is the submit path, and IN2_VK_NOWAIT measured 2x SLOWER while also changing the logit, so it is not an instrument.
 * These two queries bracket the iq dispatch inside the command buffer -- the only way to see the kernel, not the round trip. */
static VkQueryPool g_ts_pool = VK_NULL_HANDLE;
static int    g_ts_on = 0;
static float  g_ts_period = 1.0f;
static double g_ts_ns = 0.0;
static long   g_ts_n = 0;
__attribute__((destructor)) static void ts_at_exit(void) {
    if (g_ts_n) fprintf(stderr, "TSPROBE n=%ld total=%.4f s mean=%.2f us/dispatch\n",
                        g_ts_n, g_ts_ns / 1e9, g_ts_ns / 1e3 / (double) g_ts_n);
}

#define IQ_SLOTS 11   /* +1: iq2m multi-position IQ2_XXS gate_up (iq2_gemm_m) */   /* one owner for the slot count (table below; g_iq_slot counter sizes from it) */
static const iq_slot_t iq_slots[IQ_SLOTS] = {
    { "iq2",    GGML_TYPE_IQ2_XXS, 16, 8, "shaders/iq2_group.spv",     "shaders/iq2_group_np.spv"   },
    { "iq2xs",  GGML_TYPE_IQ2_XS,  16, 8, "shaders/iq2xs_group.spv",   "shaders/iq2xs_group_np.spv" },
    { "iq2s",   GGML_TYPE_IQ2_S,   20, 8, "shaders/iq2s_group.spv",    NULL                         },
    { "iq1s",   GGML_TYPE_IQ1_S,   12,  8, "shaders/iq1s_group.spv",    "shaders/iq1s_gemm_m.spv"    },
    { "q2_0",   GGML_TYPE_Q2_0,     4, 8, "shaders/q2_0_gemm.spv",     NULL                         },
    { "q2_0m",  GGML_TYPE_Q2_0,     4, 8, "shaders/q2_0_gemm_m.spv",   NULL                         },
    { "nvfp4",  GGML_TYPE_NVFP4,    8, 4, "shaders/nvfp4_group.spv",   NULL                         },
    { "nvfp4m", GGML_TYPE_NVFP4,    8, 8, "shaders/nvfp4_gemm_m.spv",  NULL                         },
    { "iq3xxs", GGML_TYPE_IQ3_XXS, 24, 8, "shaders/iq3xxs_group.spv", NULL },   /* 96 B payload: qs[64] + aux[8] */
    { "iq4xs",  GGML_TYPE_IQ4_XS,  32, 8, "shaders/iq4xs_group_f32.spv", "shaders/iq4xs_group_f32.spv" },   /* LM head: qs[128] words; dl in ws (dstride 8) */
    { "iq2m",   GGML_TYPE_IQ2_XXS, 16, 8, "shaders/iq2_gemm_m.spv",    NULL                         },   /* multi-position gate_up: decode once, MAXPOS positions per tile */
};
/* Derived, never restated: the widest push-constant block any slot reads, as bytes. Every group layout must cover this or
 * a shader reads past the declared range -- undefined behaviour the driver has been papering over. */
static uint32_t iq_pc_bytes(void) {
    static uint32_t sz;
    if (!sz) { int m = 0; for (int i = 0; i < IQ_SLOTS; ++i) if (iq_slots[i].words > m) m = iq_slots[i].words; sz = (uint32_t) m * 4u; }
    return sz;
}
#define IQ_WORDS(s)   (iq_slots[(s)].words)
/* Geometry is ASKED of its owner (gguf_reader.c), never restated here: bytes = gguf_raw_size() at one block. */
static int iq_elems_of(int s) { return gguf_block_elems(iq_slots[s].ty); }
static int iq_blk_of(int s)   { return (int) gguf_raw_size(iq_slots[s].ty, iq_elems_of(s)); }
#define IQ_BLK(s)     iq_blk_of(s)
#define IQ_ELEMS(s)   iq_elems_of(s)
#define IQ_ROWS_WG(s) (iq_slots[(s)].rows_wg)
/* Declared here because the pipeline loader reads the slot table long before the helpers below are defined: without a
 * prototype the call is an implicit declaration and the later definition then conflicts with it. */
static const char *iq_spv_a32(int slot);
static int iq_a32_ty(int ty);
static int iq_a32_slot(int slot);
#define IQ_SPV(s)     (iq_slots[(s)].spv)
#define IQ_SPV_NP(s)  (iq_slots[(s)].spv_np)
/* ONE owner for the slot count. It was a literal 7 in three places and 5 in the counter's declaration, so the counter
 * walked 8 bytes past its array on every nvfp4 (slot 6) call -- ASAN: global-buffer-overflow, wubu_vk_lane.c:919. */
long g_iq_slot[IQ_SLOTS];
float ue4m3_to_f32(unsigned char);   /* owner: wubu_dequant_fp4.c */
static int iq_slot(int ty) {
    switch (ty) { case GGML_TYPE_IQ2_XXS: return 0; case GGML_TYPE_IQ2_XS: return 1; case GGML_TYPE_IQ2_S: return 2;
                  case GGML_TYPE_IQ1_S: return 3; case GGML_TYPE_Q2_0: return 4; case GGML_TYPE_NVFP4: return 6;
                  case GGML_TYPE_IQ3_XXS: return 8; case GGML_TYPE_IQ4_XS: return 9; }
    return -1;
}

/* Slot for a MULTI-POSITION dispatch. iq_slot() maps 42 -> 4, which is q2_0_gemm.spv and only ever writes position 0;
 * slot 5 is q2_0_gemm_m.spv, the same block layout with the n_pos loop. Routing n_pos > 1 work through slot 4 is a silent
 * coverage hole -- position 0 correct, every later position zero -- so the choice has to be made on n_pos, not on type alone. */
/* The caller used to restate the handled types as a literal list (16 || 17 || 22 || 19 || 40), which is a second owner:
 * adding a format to the table left that list stale, and 42 was exactly the type it omitted. Ask the table. */
int wubu_vk_iq_supports(int ty) { return iq_slot(ty) >= 0; }

static int iq_slot_m(int ty) {
    switch (ty) { case GGML_TYPE_Q2_0: return 5; case GGML_TYPE_NVFP4: return 7; case GGML_TYPE_IQ2_XXS: return 10; default: return iq_slot(ty); }
}

static double vk_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

/* f16 -> f32 without pulling in another module: Q8_0 block scales are the only f16 in this path. */
static float vk_f16(uint16_t h) {
    uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t man  = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) bits = sign;
        else {                                  /* subnormal f16 -> normal f32 */
            int e = -1;
            do { ++e; man <<= 1; } while ((man & 0x400u) == 0);
            man &= 0x3FFu;
            bits = sign | ((uint32_t) (127 - 15 - e) << 23) | (man << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15u + 127u) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

/* The tree's IQ4_XS decoder, reused rather than re-derived. Weak so this module still links into harnesses that do not
 * carry gguf_reader.c; a build without it simply declines type 23. */
/* Types must match gguf_reader.h EXACTLY: `long long` against its `int64_t` is a conflicting declaration on LP64, and the
 * include below is what made the mismatch visible -- two prototypes for one function, one of them wrong. */
extern void dequantize_iq4_xs_row(const uint8_t *data, float *output, int64_t n_elems) __attribute__((weak));
extern void dequantize_iq3_xxs_row(const uint8_t *data, float *output, int64_t n_elems) __attribute__((weak));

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

long g_vk_subs, g_vk_waits;
/* Submit census by arena (IN2_VK_COUNT): g_vk_tag is set at each arena's entry (lane mutex
 * serializes, so the tag is exact); both vkQueueSubmit sites count it. Names index-aligned. */
enum { T_OTHER=0, T_IQ, T_MV, T_NORM, T_ROUTER, T_ATTN, T_CONV, T_ACTQ, T_CLIP, T_MSG, T_ACT, T_SMP };
static __thread int g_vk_tag = T_OTHER;   /* thread-local: OMP workers run ctx submits concurrently with lane-mutex arenas */
static long g_vk_tagc[12];
static const char *const g_vk_tagn[12] = { "other","iq","matvec","norm","router","attn","conv","actq","clip","msg","act","sampler" };
long g_iq_slot[IQ_SLOTS];
/* Wall time genuinely blocked on a fence, accumulated at every wait site. The point is the split the phase tree cannot
 * give: of an 81 ms token, how much is spent waiting for the GPU versus doing anything else. */
static double g_vk_wait_us;
/* Exposed so a report that actually runs can print it: the only place that read this accumulator was an exit path
 * that never executes in this program. */
double in2_vk_wait_us(void) { return g_vk_wait_us; }
long in2_vk_tagc(int i) { return (i >= 0 && i < 12) ? g_vk_tagc[i] : 0; }
/* Named-wait watchdog (Strata StreamWatch + watchdog_limits pattern, 2026-12-09):
 * vk_counted_wait registers (name, fence, start); a thread reports any wait older than
 * IN2_WATCHDOG_MS (strtol-clamped; 0/unset = off) with a non-blocking vkGetFenceStatus
 * classification -- SIGNALED = host asleep (wake bug), not-signaled = GPU running/wedged --
 * then abort()s loud instead of hanging forever. Names via vk_wait_name() (TLS). */
static __thread const char *g_wait_name_tls = "wait";
static void vk_wait_name(const char *n) { g_wait_name_tls = n ? n : "wait"; }
static long vk_env_ms_clamped(const char *name, long def, long mx)
{
    const char *e = getenv(name);
    if (!e || !*e) return def;
    char *end = NULL; errno = 0;
    const long v = strtol(e, &end, 10);
    if (errno || end == e || *end || v < 0 || v > mx) { fprintf(stderr, "[WATCHDOG] %s=%s invalid, using %ld\n", name, e, def); return def; }
    return v;
}
#define VK_WAIT_SLOTS 32
static struct { const char *name; VkFence fence; VkDevice dev; double t0; int active; } g_wait_slots[VK_WAIT_SLOTS];
static pthread_mutex_t g_wait_mtx = PTHREAD_MUTEX_INITIALIZER;
static long g_watchdog_ms;
static int vk_wait_register(VkDevice d, VkFence f)
{
    pthread_mutex_lock(&g_wait_mtx);
    for (int i = 0; i < VK_WAIT_SLOTS; ++i) if (!g_wait_slots[i].active) {
        g_wait_slots[i].name = g_wait_name_tls; g_wait_slots[i].fence = f; g_wait_slots[i].dev = d;
        g_wait_slots[i].t0 = vk_now(); g_wait_slots[i].active = 1;
        pthread_mutex_unlock(&g_wait_mtx); return i;
    }
    pthread_mutex_unlock(&g_wait_mtx);
    return -1;
}
static void vk_wait_unregister(int i)
{
    if (i < 0) return;
    pthread_mutex_lock(&g_wait_mtx); g_wait_slots[i].active = 0; pthread_mutex_unlock(&g_wait_mtx);
}
static void *vk_watchdog_main(void *arg)
{
    (void) arg;
    for (;;) {
        long poll_ms = g_watchdog_ms / 10; if (poll_ms < 10) poll_ms = 10; if (poll_ms > 1000) poll_ms = 1000;
        struct timespec ts = { poll_ms / 1000, (poll_ms % 1000) * 1000000L }; nanosleep(&ts, NULL);
        const double now = vk_now();
        int fire = 0;
        pthread_mutex_lock(&g_wait_mtx);
        for (int i = 0; i < VK_WAIT_SLOTS; ++i)
            if (g_wait_slots[i].active && (now - g_wait_slots[i].t0) * 1e3 > (double) g_watchdog_ms) ++fire;
        if (fire) {
            fprintf(stderr, "\n[WATCHDOG] %d wait(s) older than %ld ms -- stall report:\n", fire, g_watchdog_ms);
            for (int i = 0; i < VK_WAIT_SLOTS; ++i) if (g_wait_slots[i].active) {
                const VkResult st = vkGetFenceStatus(g_wait_slots[i].dev, g_wait_slots[i].fence);
                fprintf(stderr, "  %-14s waited %.1f s  fence=%s\n", g_wait_slots[i].name ? g_wait_slots[i].name : "?",
                        now - g_wait_slots[i].t0,
                        st == VK_SUCCESS ? "SIGNALED (host asleep -- wake bug)" : (st == VK_NOT_READY ? "not signaled (GPU still running or wedged)" : "query failed"));
            }
            fflush(stderr);
            pthread_mutex_unlock(&g_wait_mtx);
            abort();
        }
        pthread_mutex_unlock(&g_wait_mtx);
    }
    return NULL;
}
static void vk_watchdog_maybe_start(void)
{
    static int started;
    if (started) return;
    started = 1;
    g_watchdog_ms = vk_env_ms_clamped("IN2_WATCHDOG_MS", 0, 3600L * 1000 * 7);
    if (g_watchdog_ms > 0) {
        pthread_t th;
        if (pthread_create(&th, NULL, vk_watchdog_main, NULL) == 0) pthread_detach(th);
        fprintf(stderr, "[WATCHDOG] on, limit %ld ms\n", g_watchdog_ms);
    }
}

static VkResult vk_counted_wait(VkDevice d, uint32_t n, const VkFence *f, VkBool32 all, uint64_t to) {
    struct timespec t0, t1;
    /* ABLATION, timing only: not waiting is numerically invalid (the caller reads the buffer while the GPU may still be
     * writing it). It exists to price the round-trip stall, i.e. the ceiling for batching submissions. */
    if (getenv("IN2_VK_NOWAIT")) return VK_SUCCESS;
    const int _wslot = g_watchdog_ms > 0 ? vk_wait_register(d, n ? f[0] : VK_NULL_HANDLE) : -1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    /* Poll before blocking. A blocking vkWaitForFences goes through the driver's wait queue, so the thread is put to
     * sleep and woken when the fence signals -- that wakeup costs scheduler latency, which is where the ~208 us per
     * round trip in the ledger comes from. The fence here is signalling within a couple of hundred microseconds, so
     * polling it is cheaper than sleeping. Fall back to the blocking call if it has not signalled in time. */
    VkResult r = VK_NOT_READY;
    if (n == 1) {
        for (unsigned spin = 0; spin < 100000u; ++spin) {
            r = vkGetFenceStatus(d, f[0]);
            if (r != VK_NOT_READY) break;
            if ((spin & 63u) == 63u) {
                /* TSC budget check (rdtsc ~20 cycles vs clock_gettime vdso ~70ns+): the spin loop polls
                 * vkGetFenceStatus thousands of times per token; wall-clock reads inside it showed up in
                 * profiles under the fence waits. TSC rate calibrated once against CLOCK_MONOTONIC. */
                static double spin_us = -1.0, tsc_per_us = 0.0;
                static unsigned long long tsc0 = 0;
                if (spin_us < 0) {
                    const char *e = getenv("IN2_VK_SPIN_US"); spin_us = e ? atof(e) : 2000.0;   /* A/B: 2000us 13.41s vs 250us 14.91s @128tok decode, token-identical */
#if defined(__x86_64__)
                    struct timespec a0, a1;
                    clock_gettime(CLOCK_MONOTONIC, &a0);
                    unsigned long long c0 = __builtin_ia32_rdtsc();
                    struct timespec req = {0, 10*1000*1000};
                    nanosleep(&req, 0);
                    unsigned long long c1 = __builtin_ia32_rdtsc();
                    clock_gettime(CLOCK_MONOTONIC, &a1);
                    double us = (double)(a1.tv_sec-a0.tv_sec)*1e6 + (double)(a1.tv_nsec-a0.tv_nsec)/1e3;
                    if (us > 100.0) tsc_per_us = (double)(c1-c0)/us;
#endif
                    (void)tsc0;
                }
                if (spin_us > 0) {
#if defined(__x86_64__)
                    if (tsc_per_us > 0) {
                        static __thread unsigned long long spin_t0 = 0;
                        if (spin == 63u) spin_t0 = __builtin_ia32_rdtsc();   /* first budget check anchors, approx: waits are short */
                        if (spin > 63u && (double)(__builtin_ia32_rdtsc() - spin_t0) / tsc_per_us > spin_us) break;
                    } else
#endif
                    {
                        struct timespec a;
                        clock_gettime(CLOCK_MONOTONIC, &a);
                        const double us = (double) (a.tv_sec - t0.tv_sec) * 1e6 + (double) (a.tv_nsec - t0.tv_nsec) / 1e3;
                        if (us > spin_us) break;
                    }
                }
            }
        }
    }
    if (r == VK_NOT_READY) r = vkWaitForFences(d, n, f, all, to);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    g_vk_wait_us += (double) (t1.tv_sec - t0.tv_sec) * 1e6 + (double) (t1.tv_nsec - t0.tv_nsec) / 1e3;
    ++g_vk_waits;
    vk_wait_unregister(_wslot);
    return r;
}

/* Submissions and fence waits, counted at every site in this file. The microsecond timers above reported 6.4 ms per iq
 * call, which x56 calls/token exceeds the whole token: too unreliable to plan from. These two integers are not. */
__attribute__((destructor)) static void vk_count_report(void) {
    if (getenv("IN2_VK_COUNT")) { for (int i = 1; i < 12; ++i) if (g_vk_tagc[i]) fprintf(stderr, "VKSUB %-8s %ld\n", g_vk_tagn[i], g_vk_tagc[i]); }
    if (getenv("IN2_VK_COUNT")) fprintf(stderr, "VKCOUNT iq16=%ld iq17=%ld iq22=%ld iq19=%ld iq42=%ld subs=%ld waits=%ld\n", g_iq_slot[0],g_iq_slot[1],g_iq_slot[2],g_iq_slot[3],g_iq_slot[4], g_vk_subs, g_vk_waits), fprintf(stderr, "VKDONE subs=%ld waits=%ld blocked=%.1f ms\n", g_vk_subs, g_vk_waits, g_vk_wait_us/1000.0), fprintf(stderr, "VKX subs=%ld waits=%ld blocked=%.1f ms (%.0f%% of the run)\n", g_vk_subs, g_vk_waits, g_vk_wait_us/1000.0, 100.0*g_vk_wait_us/1e6/ (getenv("IN2_VK_TOKS") ? atof(getenv("IN2_VK_TOKS"))*0.081 : 1.0));
}

static struct {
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
} L;


static int vk_fail(const char *what, VkResult r) {
    fprintf(stderr, "wubu_vk_lane: %s failed (%d)\n", what, (int) r);
    return 0;
}

static uint32_t mem_type(uint32_t bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(L.phys, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
    return UINT32_MAX;
}

static int buf_make(VkDeviceSize bytes, VkBufferUsageFlags usage, VkMemoryPropertyFlags props, int map,
                    VkBuffer *buf, VkDeviceMemory *mem, void **mapped) {
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bi.size = bytes; bi.usage = usage; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(L.dev, &bi, NULL, buf) != VK_SUCCESS) return vk_fail("vkCreateBuffer", -1);
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(L.dev, *buf, &mr);
    uint32_t mt = mem_type(mr.memoryTypeBits, props);
    if (mt == UINT32_MAX) return vk_fail("memory type", -1);
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = mr.size; ai.memoryTypeIndex = mt;
    if (getenv("IN2_VK_DEBUG")) fprintf(stderr, "    alloc %llu B type %u (props %u)\n",
                                        (unsigned long long) ai.allocationSize, mt, (unsigned) props);
    if (vkAllocateMemory(L.dev, &ai, NULL, mem) != VK_SUCCESS) return vk_fail("vkAllocateMemory", -1);
    if (getenv("IN2_VK_DEBUG")) fprintf(stderr, "    alloc ok\n");
    if (vkBindBufferMemory(L.dev, *buf, *mem, 0) != VK_SUCCESS) return vk_fail("vkBindBufferMemory", -1);
    if (map && vkMapMemory(L.dev, *mem, 0, VK_WHOLE_SIZE, 0, mapped) != VK_SUCCESS) return vk_fail("vkMapMemory", -1);
    return 1;
}

/* Paired entry allocation (2026-12-09): ONE vkAllocateMemory backs both entry buffers
 * (w at 0, ws at aligned offset; e->wsm stays NULL). Halves driver alloc calls on the
 * upload hot path (measured 171 us/finish for the pair). Escape: IN2_NO_PAIRALLOC=1. */
static int buf_make_pair(VkDeviceSize wb, VkDeviceSize sb, VkBufferUsageFlags usage,
                         VkBuffer *wbuf, VkDeviceMemory *mem, VkBuffer *sbuf)
{
    *wbuf = VK_NULL_HANDLE; *sbuf = VK_NULL_HANDLE; *mem = VK_NULL_HANDLE;
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    bi.usage = usage; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    bi.size = wb;
    if (vkCreateBuffer(L.dev, &bi, NULL, wbuf) != VK_SUCCESS) return vk_fail("vkCreateBuffer(pair w)", -1);
    bi.size = sb;
    if (vkCreateBuffer(L.dev, &bi, NULL, sbuf) != VK_SUCCESS) { vkDestroyBuffer(L.dev, *wbuf, NULL); *wbuf = VK_NULL_HANDLE; return vk_fail("vkCreateBuffer(pair s)", -1); }
    VkMemoryRequirements rw, rs; vkGetBufferMemoryRequirements(L.dev, *wbuf, &rw); vkGetBufferMemoryRequirements(L.dev, *sbuf, &rs);
    const uint32_t mt = mem_type(rw.memoryTypeBits & rs.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) { vkDestroyBuffer(L.dev, *wbuf, NULL); vkDestroyBuffer(L.dev, *sbuf, NULL); return vk_fail("memory type(pair)", -1); }
    VkDeviceSize al = rw.alignment > rs.alignment ? rw.alignment : rs.alignment;
    if (al < 256) al = 256;
    const VkDeviceSize offs = (wb + al - 1) & ~(al - 1);
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.allocationSize = offs + rs.size; ai.memoryTypeIndex = mt;
    if (vkAllocateMemory(L.dev, &ai, NULL, mem) != VK_SUCCESS) { vk_fail("vkAllocateMemory(pair)", -1); vkDestroyBuffer(L.dev, *wbuf, NULL); vkDestroyBuffer(L.dev, *sbuf, NULL); *wbuf = *sbuf = VK_NULL_HANDLE; return 0; }
    if (vkBindBufferMemory(L.dev, *wbuf, *mem, 0) != VK_SUCCESS || vkBindBufferMemory(L.dev, *sbuf, *mem, offs) != VK_SUCCESS) {
        vk_fail("vkBindBufferMemory(pair)", -1); vkFreeMemory(L.dev, *mem, NULL); *mem = VK_NULL_HANDLE;
        vkDestroyBuffer(L.dev, *wbuf, NULL); vkDestroyBuffer(L.dev, *sbuf, NULL); *wbuf = *sbuf = VK_NULL_HANDLE; return 0; }
    return 1;
}

static VkShaderModule load_spv(const char *path) {
    if (getenv("IN2_VK_SPV")) fprintf(stderr, "SPV loaded: %s\n", path);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "wubu_vk_lane: cannot open %s\n", path); return VK_NULL_HANDLE; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *code = malloc((size_t) n);
    if (!code || fread(code, 1, (size_t) n, f) != (size_t) n) { fclose(f); free(code); return VK_NULL_HANDLE; }
    fclose(f);
    VkShaderModuleCreateInfo ci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    ci.codeSize = (size_t) n; ci.pCode = code;
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateShaderModule(L.dev, &ci, NULL, &m) != VK_SUCCESS) fprintf(stderr, "wubu_vk_lane: bad SPIR-V %s\n", path);
    free(code);
    return m;
}

static void write_set(VkDescriptorSet ds, VkBuffer w, VkBuffer ws) {
    VkDescriptorBufferInfo dbi[5] = {
        { w, 0, VK_WHOLE_SIZE }, { ws, 0, VK_WHOLE_SIZE },
        { L.act, 0, VK_WHOLE_SIZE }, { L.sx, 0, VK_WHOLE_SIZE }, { L.out, 0, VK_WHOLE_SIZE }
    };
    VkWriteDescriptorSet wr[5];
    memset(wr, 0, sizeof wr);
    for (int i = 0; i < 5; ++i) {
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[i].dstSet = ds; wr[i].dstBinding = (uint32_t) i; wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(L.dev, 5, wr, 0, NULL);
}

#ifndef VK_MULTI_MAX
#define VK_MULTI_MAX 64  /* tokens per batched submission. Was 8, with a note that 64 had been "tried and REVERTED" because
                          * it did not reduce the dispatch count -- but that comparison ran while the staging buffers were
                          * sized for ONE position, so at n_pos>14 every batched visit overran them and the numbers measured
                          * corruption, not chunk size. Now that acts/dact/dacts carry the same factor as act, this constant
                          * is a pure memory/time trade: 64 positions costs ~18 MB of staging and turns eight submissions
                          * per layer-visit into one. The chunking still lives at the call sites. */
#endif

long g_vk_inits;
static long g_ready_calls, g_ready_inits;   /* how many ready() calls actually entered initialisation */
static unsigned long long g_lane_threads;   /* one bit per omp thread that entered the lane */
static _Thread_local double g_iq_checks;    /* the validation block: slot lookup, bounds, IQ_ELEMS, getenv */
static _Thread_local double g_up_s; static size_t g_up_b; static long g_up_n;   /* weight residency uploads */
static void iq_pool_init(void);
/* Init probe (Strata-pattern, 2026-12-09): empty-CB submit->fence-wake distribution.
 * Zero GPU work, so the numbers are pure host/driver round trip -- they bound how much of
 * every later fence wait can possibly be wake latency vs real GPU execution. Escape: IN2_NO_INITPROBE=1. */
static void vk_init_probe(void)
{
    if (getenv("IN2_NO_INITPROBE")) return;
    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkCreateFence(L.dev, &fci, NULL, &fence) != VK_SUCCESS) return;
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkResetCommandBuffer(L.cb, 0);
    vkBeginCommandBuffer(L.cb, &bi);
    vkEndCommandBuffer(L.cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &L.cb;
    enum { N = 200 };
    static double samp[N]; double sub_s = 0.0; int got = 0;
    for (int i = 0; i < N; ++i) {
        vkResetFences(L.dev, 1, &fence);
        const double t0 = vk_now();
        if (vkQueueSubmit(L.q, 1, &si, fence) != VK_SUCCESS) break;
        const double t1 = vk_now();
        if (vkWaitForFences(L.dev, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) break;
        samp[got++] = (vk_now() - t1) * 1e6;
        sub_s += t1 - t0;
    }
    vkDestroyFence(L.dev, fence, NULL);
    if (got < 10) return;
    for (int i = 1; i < got; ++i) { const double v = samp[i]; int j = i - 1; while (j >= 0 && samp[j] > v) { samp[j + 1] = samp[j]; --j; } samp[j + 1] = v; }
    double sum = 0.0; for (int i = 0; i < got; ++i) sum += samp[i];
    vk_watchdog_maybe_start();
    fprintf(stderr, "[INITPROBE] empty-CB fence wake us: med=%.1f p90=%.1f max=%.1f mean=%.1f | submit us mean=%.1f (N=%d)\n",
            samp[got / 2], samp[(int) (got * 0.9)], samp[got - 1], sum / got, sub_s / got * 1e6, got);
}

int wubu_vk_ready(void) {
    __atomic_fetch_add(&g_ready_calls, 1, __ATOMIC_RELAXED);
    if (L.state) return L.state == 1;
    __atomic_fetch_add(&g_ready_inits, 1, __ATOMIC_RELAXED);
    L.state = -1;
    __atomic_fetch_add(&g_vk_inits, 1, __ATOMIC_RELAXED);

    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO };
    app.pApplicationName = "wubu vk lane"; app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, NULL, &L.inst) != VK_SUCCESS) { fprintf(stderr, "wubu_vk_lane: no Vulkan instance\n"); return 0; }

    uint32_t ndev = 0;
    if (vkEnumeratePhysicalDevices(L.inst, &ndev, NULL) != VK_SUCCESS || !ndev) return 0;
    VkPhysicalDevice *devs = malloc(ndev * sizeof(*devs));
    vkEnumeratePhysicalDevices(L.inst, &ndev, devs);

    uint32_t qfam = 0;
    int have_idp = 0;
    /* Which GPU this lane gets. It used to be hard-wired to a DISCRETE device, which on this box is the RTX 5050 -- the
     * same device the CUDA lane already uses for the dense projections, so the integrated GPU sat idle for the whole
     * session while the expert lane and the dense lane serialised on one card. IN2_VK_DEV=integrated moves the experts to
     * the iGPU so the two GPUs work at once; a plain substring (e.g. IN2_VK_DEV=Intel) also works. */
    const char *want = getenv("IN2_VK_DEV");
    for (uint32_t d = 0; d < ndev && !L.phys; ++d) {
        VkPhysicalDeviceProperties pr; vkGetPhysicalDeviceProperties(devs[d], &pr);
        int ok;
        if (!want) ok = (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);
        else if (!strcmp(want, "integrated")) ok = (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);
        else if (!strcmp(want, "discrete"))   ok = (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU);
        else if (!strcmp(want, "cpu"))        ok = (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU);
        else ok = (strstr(pr.deviceName, want) != NULL);
        if (!ok) continue;
        uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(devs[d], &nq, NULL);
        VkQueueFamilyProperties *qf = malloc(nq * sizeof(*qf));
        vkGetPhysicalDeviceQueueFamilyProperties(devs[d], &nq, qf);
        /* Queue choice (IN2_VK_QMODE): 0 = first COMPUTE family queue 0 (the DIRECT graphics+compute queue);
         * 1 = prefer a compute-only family (async compute); 2 = prefer queue index 1 (async queue in the same
         * family). NVIDIA guidance: fewer/lighter submissions win; the DIRECT queue carries graphics driver work
         * and preemption. Measured by VKPH wait before/after (mode printed at init). Fallbacks chain 1/2 -> 0. */
        static int qmode = -1;
        /* DEFAULT 2 (async queue idx1 in the DIRECT family): measured 12.85/13.14s solo x2 vs 13.93 mode0 @128tok,
         * visit wall 535 vs 724us; tokens identical. Mode 1 (compute-only family) measured 156s -- REJECTED, stays
         * env-only. IN2_VK_QMODE=0 restores queue 0. Fallback to 0 when no second queue exists. */
        if (qmode < 0) { const char *qm = getenv("IN2_VK_QMODE"); qmode = qm ? atoi(qm) : 2; }
        uint32_t qidx = 0;
        if (qmode == 1) {
            for (uint32_t i = 0; i < nq && !L.phys; ++i)
                if ((qf[i].queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT)) == VK_QUEUE_COMPUTE_BIT) { qfam = i; L.phys = devs[d]; }
        }
        if (!L.phys && qmode == 2) {
            for (uint32_t i = 0; i < nq && !L.phys; ++i)
                if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qf[i].queueCount > 1) { qfam = i; qidx = 1; L.phys = devs[d]; }
        }
        if (!L.phys) {
            for (uint32_t i = 0; i < nq; ++i)
                if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = i; qidx = 0; L.phys = devs[d]; break; }
        }
        if (L.phys) fprintf(stderr, "vk-queue mode=%d fam=%u idx=%u flags=0x%x nq=%u\n", qmode, qfam, qidx, qf[qfam].queueFlags, qf[qfam].queueCount);
        L.qidx = qidx;
        free(qf);
        if (L.phys) {
            snprintf(L.devname, sizeof L.devname, "%s", pr.deviceName);
            VkPhysicalDeviceShaderIntegerDotProductFeatures idp = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES };
            VkPhysicalDeviceFeatures2 f2 = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
            f2.pNext = &idp; vkGetPhysicalDeviceFeatures2(L.phys, &f2);
            have_idp = idp.shaderIntegerDotProduct;
        }
    }
    free(devs);
    fprintf(stderr, "wubu_vk_lane: selected device '%s'\n", L.devname);   /* which GPU the expert lane actually got */
    if (!L.phys) { fprintf(stderr, "wubu_vk_lane: no matching compute device (IN2_VK_DEV=%s)\n", want ? want : "discrete"); return 0; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qci.queueFamilyIndex = qfam; qci.queueCount = L.qidx + 1; qci.pQueuePriorities = &prio;
    /* Hardware DP4A. The 5050 reports integerDotProduct4x8BitPackedSignedAccelerated = true, so SPIR-V OpSDot with
     * packed 4x8 operands maps to one instruction. Vulkan 1.3 makes the feature core, so no extension string is needed;
     * it must be enabled at device creation or a pipeline using it fails to create. Queried, never assumed. */
    VkPhysicalDeviceShaderIntegerDotProductFeatures dotq = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES };
    VkPhysicalDeviceFeatures2 f2q = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
    f2q.pNext = &dotq;
    vkGetPhysicalDeviceFeatures2(L.phys, &f2q);
    L.dot4 = dotq.shaderIntegerDotProduct;
    VkPhysicalDeviceShaderIntegerDotProductFeatures dotf = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES };
    dotf.shaderIntegerDotProduct = L.dot4;

    /* COOPERATIVE MATRICES, for the prefill GEMM (shaders/mul_mm_i8.comp). Two requirements, both queried rather than
     * assumed: VkPhysicalDeviceCooperativeMatrixFeaturesKHR::cooperativeMatrix, and the Vulkan memory model, which
     * cooperative matrices REQUIRE in SPIR-V (vulkanMemoryModel). The extension also has to be named in the device
     * extension list -- this device was created with an EMPTY list, so nothing but core/Vulkan-1.3 features was ever
     * available to a shader. Cooperative matrix support is advisory here: if it is missing, the lane keeps running the
     * GEMV paths and the prefill GEMM simply is not offered. */
    int has_cm = 0;
    {
        uint32_t ec = 0;
        if (vkEnumerateDeviceExtensionProperties(L.phys, NULL, &ec, NULL) == VK_SUCCESS && ec) {
            VkExtensionProperties *ep = calloc(ec, sizeof(*ep));
            if (vkEnumerateDeviceExtensionProperties(L.phys, NULL, &ec, ep) == VK_SUCCESS)
                for (uint32_t i = 0; i < ec; ++i)
                    if (!strcmp(ep[i].extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) has_cm = 1;
            free(ep);
        }
        VkPhysicalDeviceVulkan12Features v12q = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmq = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR };
        v12q.pNext = &cmq;
        cmq.pNext = &dotq;
        VkPhysicalDeviceFeatures2 f2c = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
        f2c.pNext = &v12q;
        vkGetPhysicalDeviceFeatures2(L.phys, &f2c);
        has_cm = has_cm && cmq.cooperativeMatrix && v12q.vulkanMemoryModel;
    }
    static const char *cm_exts[1] = { VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME };
    VkPhysicalDeviceVulkan12Features v12f = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    v12f.vulkanMemoryModel = VK_TRUE;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf = { VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR };
    cmf.cooperativeMatrix = VK_TRUE;
    cmf.pNext = L.dot4 ? &dotf : NULL;
    v12f.pNext = &cmf;
    L.cmat = has_cm;

    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    if (has_cm) {
        dci.pNext = &v12f;
        dci.enabledExtensionCount = 1;
        dci.ppEnabledExtensionNames = cm_exts;
        fprintf(stderr, "[vk-lane] cooperative matrix: ENABLED (khr, vulkan memory model)\n");
    } else {
        if (L.dot4) dci.pNext = &dotf;
        fprintf(stderr, "[vk-lane] cooperative matrix: unavailable -- prefill GEMM not offered\n");
    }
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    if (vkCreateDevice(L.phys, &dci, NULL, &L.dev) != VK_SUCCESS) return vk_fail("vkCreateDevice", -1);
    vkGetDeviceQueue(L.dev, qfam, L.qidx, &L.q);
    L.qfam = qfam;
    /* The weight-stationary GEMM (src/wubu_vk_gemm_i8.c) has been in the tree with a bench, a test and 256/256 exact int32
     * verification -- and no callers. Initialise it on the lane's own device so the prefill path can reach it: a batched,
     * weight-stationary matmul is the only shape that amortises a weight slab over tokens, and that is where prefill's gap
     * lives (measured 104.8 G int8 MAC/s in the bench against ~12.8 G MAC/s of counted engine prefill). Readiness is
     * REPORTED, not assumed: the engine keeps running the matvec path until the call sites are actually wired. */
    {
        extern int wubu_vk_gemm_i8_init(VkPhysicalDevice, VkDevice, VkQueue, uint32_t, const char *, int, int, int);
        extern int wubu_vk_gemm_f16_ready(void);
        /* activation_k_major=1 selects the nv2 contraction (xt[k][t]) that mul_mm_f16_nv2.comp indexes; the i8 shader
         * named here is the matching nv2 variant, not the column-major one. */
        const int gi = wubu_vk_gemm_i8_init(L.phys, L.dev, L.q, qfam, "shaders/mul_mm_i8_nv2.spv", 1, 0, 0);
        fprintf(stderr, "[vk-lane] gemm module init=%d f16_ready=%d (lane device %p)\n", gi, wubu_vk_gemm_f16_ready(), (void *) (uintptr_t) L.dev);
    }
    /* TRANSFER_SRC is not decoration: the gate_up records vkCmdCopyBuffer(L.act -> L.dact) in every visit, and the
     * validation layer rejects that as VUID-vkCmdCopyBuffer-srcBuffer-00118. It has run for months on the NVIDIA driver
     * because the driver does not enforce the usage bit; the spec does, and the layer says so. */
    /* x8: a batched dispatch stages every token's activation at once, so the windows are token-strided. Sizing this for
     * one token is what forces a round trip per token -- the 2.1 ms each that made the wired Q6_K slot a wash. */
    if (!buf_make((VkDeviceSize) VK_LANE_MAX_IN * 2 * VK_MULTI_MAX * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1,
                  &L.act, &L.actm, (void **) &L.act_map)) return 0;
    /* x VK_MULTI_MAX, like L.act directly below/above: a batched dispatch stages one scale per 32-group per POSITION, so
     * n_pos * (n_in/32) floats. Sized for one position it held 1024 floats while the union path asked for 4608 at n_pos=64
     * -- a 4.5x overrun, and the crash that had twice been dismissed as driver flakiness. */
    if (!buf_make((VkDeviceSize) (VK_LANE_MAX_IN / 16) * 4 * VK_MULTI_MAX, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1,
                  &L.acts, &L.actsm, (void **) &L.acts_map)) return 0;
    /* The affine offset term gets its OWN buffer. It shared L.acts_map with the IQ group path, which stages per-32
     * activation scales there (lane:708/806/834/959), so both kernels were handed the same bytes for the same dispatch
     * and whichever wrote last won -- which is why the card's stream diverged at position 8. */
    if (!buf_make((VkDeviceSize) (VK_LANE_MAX_IN / 16) * 4 * VK_MULTI_MAX, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1,
                  &L.sx, &L.sxm, (void **) &L.sx_map)) return 0;
    /* HOST_CACHED, not COHERENT: reading results straight out of write-combined host-visible memory measured 227 us for
     * 74 KB (0.3 GB/s) and was most of a layer-visit's cost. Cached system memory copies at RAM speed; the fence orders
     * the writes and vkInvalidateMappedMemoryRanges below makes them visible. */
    if (!buf_make((VkDeviceSize) VK_LANE_MAX_ROWS * sizeof(float) * VK_MULTI_MAX,
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 1,
                  &L.out, &L.outm, (void **) &L.out_map)) {
        if (!buf_make((VkDeviceSize) VK_LANE_MAX_ROWS * sizeof(float) * VK_MULTI_MAX, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1,
                      &L.out, &L.outm, (void **) &L.out_map)) return 0;
    }
    /* The device twin of L.act carries the same VK_MULTI_MAX factor: the visit copies n_pos*n_in bytes into it, so a
     * buffer sized for one position truncated 63 of 64 tokens silently on the card side. */
    if (!buf_make((VkDeviceSize) VK_LANE_MAX_IN * 2 * VK_MULTI_MAX, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &L.dact, &L.dactm, NULL)) return 0;
    if (!buf_make((VkDeviceSize) (VK_LANE_MAX_IN / 16) * 4 * VK_MULTI_MAX, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &L.dacts, &L.dactsm, NULL)) return 0;

    VkCommandPoolCreateInfo pci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    pci.queueFamilyIndex = qfam; pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (vkCreateCommandPool(L.dev, &pci, NULL, &L.pool) != VK_SUCCESS) return vk_fail("vkCreateCommandPool", -1);
    VkCommandBufferAllocateInfo cbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    cbi.commandPool = L.pool; cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbi.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(L.dev, &cbi, &L.cb) != VK_SUCCESS) return vk_fail("allocate cmd buffer", -1);
    VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkCreateFence(L.dev, &fci, NULL, &L.fence) != VK_SUCCESS) return vk_fail("vkCreateFence", -1);
    { VkCommandBuffer _uc[2]; cbi.commandBufferCount = 2; if (vkAllocateCommandBuffers(L.dev, &cbi, _uc) != VK_SUCCESS) return vk_fail("allocate upload cmd buffer", -1); L.up_cb[0] = _uc[0]; L.up_cb[1] = _uc[1]; }
    if (vkCreateFence(L.dev, &fci, NULL, &L.up_fence[0]) != VK_SUCCESS) return vk_fail("vkCreateFence upload", -1);
    if (vkCreateFence(L.dev, &fci, NULL, &L.up_fence[1]) != VK_SUCCESS) return vk_fail("vkCreateFence upload2", -1);
    {   /* timestamp pool for the iq dispatch probe; refuse silently if the queue family has no timestamp bits */
        const char *tsenv = getenv("IN2_TS");
        g_ts_on = (tsenv && tsenv[0] == '1') ? 1 : 0;
        if (g_ts_on) {
            uint32_t nqf = 0; vkGetPhysicalDeviceQueueFamilyProperties(L.phys, &nqf, NULL);
            VkQueueFamilyProperties qfp[32];
            if (nqf > 32u) nqf = 32u;
            vkGetPhysicalDeviceQueueFamilyProperties(L.phys, &nqf, qfp);
            fprintf(stderr, "TSINIT env=%s qfam=%u nqf=%u validbits=%u\n", tsenv,
                    (unsigned) qfam, (unsigned) nqf, (unsigned) (qfam < nqf ? qfp[qfam].timestampValidBits : 0u));
            if (qfam >= nqf || qfp[qfam].timestampValidBits == 0u) { g_ts_on = 0; }
            else {
                VkPhysicalDeviceProperties tprops; vkGetPhysicalDeviceProperties(L.phys, &tprops);
                g_ts_period = tprops.limits.timestampPeriod;
                VkQueryPoolCreateInfo qpci = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
                qpci.queryType = VK_QUERY_TYPE_TIMESTAMP; qpci.queryCount = 2;
                if (vkCreateQueryPool(L.dev, &qpci, NULL, &g_ts_pool) != VK_SUCCESS) { g_ts_pool = VK_NULL_HANDLE; g_ts_on = 0; }
            }
        }
    }

    VkDescriptorSetLayoutBinding bnd[5];
    memset(bnd, 0, sizeof bnd);
    for (int i = 0; i < 5; ++i) {
        bnd[i].binding = (uint32_t) i; bnd[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bnd[i].descriptorCount = 1; bnd[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dli = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    dli.bindingCount = 5; dli.pBindings = bnd;
    if (vkCreateDescriptorSetLayout(L.dev, &dli, NULL, &L.dsl) != VK_SUCCESS) return vk_fail("descriptor set layout", -1);

    /* 16, not 8: the union/group shaders declare a 16-byte push block ({n_out, nblk, n_exps} padded) and the union
     * pushes 12. A range of 8 made every one of those pushes UNDEFINED per spec -- validation reported it as
     * VUID-vkCmdPushConstants-offset-01795 on all 672 pushes of a 16-token run, and VUID-...-layout-07987 at pipeline
     * creation (shader block [0,16] outside layout range [0,8]). A layout range may be larger than a shader's block, so
     * 16 still admits the 8-byte single-position shaders. */
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, iq_pc_bytes() };
    VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    pli.setLayoutCount = 1; pli.pSetLayouts = &L.dsl; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(L.dev, &pli, NULL, &L.pl) != VK_SUCCESS) return vk_fail("pipeline layout", -1);

    const char *spv = getenv("WUBU_VK_SPV");
    VkShaderModule sh = load_spv(spv && spv[0] ? spv : "shaders/q8_gemm.spv");
    if (sh == VK_NULL_HANDLE) return 0;
    VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = sh; cpi.stage.pName = "main";
    cpi.layout = L.pl;
    if (vkCreateComputePipelines(L.dev, VK_NULL_HANDLE, 1, &cpi, NULL, &L.pipe) != VK_SUCCESS) return vk_fail("pipeline", -1);
    vkDestroyShaderModule(L.dev, sh, NULL);

    /* The token-tiled kernel: one weight load, TOK activations. Only useful when more than one activation arrives
     * together, which today means prefill; a missing SPIR-V simply leaves the pointer null. */
    {
        VkShaderModule shb = load_spv("shaders/q8_gemm_bt.spv");
        if (shb != VK_NULL_HANDLE) {
            VkComputePipelineCreateInfo cib = cpi;
            cib.stage.module = shb;
            if (vkCreateComputePipelines(L.dev, VK_NULL_HANDLE, 1, &cib, NULL, &L.pipe_bt) != VK_SUCCESS)
                L.pipe_bt = VK_NULL_HANDLE;
            vkDestroyShaderModule(L.dev, shb, NULL);
        }
    }
    {   /* bt1: same interface, staged coalesced loads; selected for nn==1 under IN2_BT1 (probe) */
        VkShaderModule shb1 = load_spv("shaders/q8_gemm_bt1.spv");
        if (shb1 != VK_NULL_HANDLE) {
            VkComputePipelineCreateInfo cib = cpi;
            cib.stage.module = shb1;
            if (vkCreateComputePipelines(L.dev, VK_NULL_HANDLE, 1, &cib, NULL, &L.pipe_bt1) != VK_SUCCESS)
                L.pipe_bt1 = VK_NULL_HANDLE;
            vkDestroyShaderModule(L.dev, shb1, NULL);
        }
    }

    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 5 * WUBU_VK_HIVE_MAX };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = WUBU_VK_HIVE_MAX; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    dpi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;   /* eviction frees e->ds individually (VUID-00312 otherwise) */
    if (vkCreateDescriptorPool(L.dev, &dpi, NULL, &L.dp) != VK_SUCCESS) return vk_fail("descriptor pool", -1);

    /* ---- the group layout: six storage buffers (the fifth is the expert row bases), 12 bytes of push constants ---- */
    if (!buf_make((VkDeviceSize) 2 * VK_LANE_MAX_ENTRIES * 4   /* a union launch indexes positions x experts here, and
                                                               * the down lane gets its own table past that */, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1,
                  &L.expo, &L.expom, (void **) &L.expo_map)) return 0;
    L.expo_dn_map = L.expo_map + VK_LANE_MAX_ENTRIES;
    {
        VkDescriptorSetLayoutBinding gb[6];
        memset(gb, 0, sizeof gb);
        for (int i = 0; i < 6; ++i) {
            gb[i].binding = (uint32_t) i; gb[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            gb[i].descriptorCount = 1; gb[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo gl = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
        gl.bindingCount = 6; gl.pBindings = gb;
        if (vkCreateDescriptorSetLayout(L.dev, &gl, NULL, &L.dslg) != VK_SUCCESS) return vk_fail("group set layout", -1);
        /* 16, not 12: the Q2_0 kernel carries an output row offset in its fourth word. A 12-byte push inside a 16-byte
         * range is legal, so the four IQ group kernels keep their own 12-byte blocks and share this layout. */
        VkPushConstantRange gpcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, iq_pc_bytes() };
        VkPipelineLayoutCreateInfo gpli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        gpli.setLayoutCount = 1; gpli.pSetLayouts = &L.dslg;
        gpli.pushConstantRangeCount = 1; gpli.pPushConstantRanges = &gpcr;
        if (vkCreatePipelineLayout(L.dev, &gpli, NULL, &L.plg) != VK_SUCCESS) return vk_fail("group pipeline layout", -1);
        VkDescriptorPoolSize gps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6 * WUBU_VK_HIVE_MAX };
        VkDescriptorPoolCreateInfo gdpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
        gdpi.maxSets = WUBU_VK_HIVE_MAX; gdpi.poolSizeCount = 1; gdpi.pPoolSizes = &gps;
        gdpi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        if (vkCreateDescriptorPool(L.dev, &gdpi, NULL, &L.dpg) != VK_SUCCESS) return vk_fail("group pool", -1);
    }

    if (!buf_make((VkDeviceSize) VK_LANE_MAX_EXPS * (VkDeviceSize) VK_LANE_MAX_IN * 4 * VK_LANE_POS_SHARE,
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 1,
                  &L.xq, &L.xqm, (void **) &L.xq_map)) return 0;
    if (!buf_make((VkDeviceSize) VK_LANE_MAX_EXPS * (VkDeviceSize) VK_LANE_MAX_IN * 4 * VK_LANE_POS_SHARE,
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &L.dxq, &L.dxqm, NULL)) return 0;

    (void) have_idp;
    /* iq_pool_init NOT called here: ready() can run under g_vk_lane_mtx (first touch inside a lane
     * wrapper), and pool init takes that mutex for act_ready -- self-deadlock. Checkout inits instead,
     * before the wrapper takes the lane lock. */
    vk_init_probe();
    L.state = 1;
    return 1;
}

/* Residency is a BYTE budget, not a slot count: one layer of gate_up is 255 MB and one of down 96 MB, so both fully
 * resident is 8.41 GB against an 8151 MiB card. The cache used to refuse the upload when its slot array filled, which
 * left the engine reading a stale result rather than streaming the layer it needed. Evicting the oldest keeps the
 * working set inside the budget and lets the kernel see real data. */
/* Rows served per weight type. The point is coverage measurement: Q6_K is 86% of prefill CPU samples while the lane
 * demonstrably serves only three of its tensors, so the question is whether the lane declines shapes or the caller
 * never offers them. Counted in rows*positions so the two sides are directly comparable. */
long wubu_vk_rows_ty[64];
static size_t L_res_bytes;
static size_t L_pool_bytes[3]; /* 0 legacy/expert union, 1 dense, 2 expert slabs (2026-12-09) */
static long g_evict_pool[3];   /* evictions per pool (cyclic-thrash detector) */
static size_t g_q20_arena_bytes; /* dn arena carve, deducted from pool budgets (7h) */
static unsigned long long g_lru_tick;
static size_t cache_budget(void);
/* Two-pool residency (llama.cpp MoE-cache lesson: dense weights resident FIRST, experts spill).
 * IMPLEMENTED BUT DEFAULT OFF -- measured verdict on this box/model (2026-12-06): total device
 * working set (DN unions ~6.5 GB + dense ty8/12/13/14 ~0.63 GB + ty23 head ~0.5 GB) exceeds the
 * 7523 MB budget, so any split starves one pool into the cyclic-eviction cliff (pool1=640MB:
 * 1057 evictions, 28.5s; pool1=768MB with head in pool0: 789 pool-0 evictions, 48s; single-pool
 * legacy: 34 uploads, 5.3s -- all same 15-token DN input, IDS identical). The plumbing stays for
 * experimentation (WUBU_VK_DENSE_MB>0; WUBU_VK_NO_DENSE_POOL=1 forces legacy): on a larger card
 * the upstream layout (dense resident + expert LRU) is the right shape and this is its on-ramp. */
static size_t dense_pool_bytes(void) {
    static size_t d; static int init;
    if (!init) {
        init = 1;
        const char *ev = getenv("WUBU_VK_DENSE_MB");
        d = (ev && !getenv("WUBU_VK_NO_DENSE_POOL")) ? (size_t) atoll(ev) * 1024u * 1024u : 0;   /* default OFF: see verdict above */
    }
    return d;
}
static size_t slab_pool_bytes(void) { /* pool 2: expert slabs (ty42 down), own budget so slab misses can never evict dense entries */
    static size_t d; static int init;
    if (!init) { init = 1; const char *ev = getenv("WUBU_VK_SLAB_MB"); d = ev ? (size_t) atoll(ev) * 1024u * 1024u : (size_t) 4096u * 1024u * 1024u; } /* default: slab pool on (measured 1.33 vs 0.81 tok/s) */
    return d;
}
static size_t pool_budget(int pool) {
    size_t total = cache_budget();
    if (total > g_q20_arena_bytes) total -= g_q20_arena_bytes; /* arena carve comes off the top (7h) */
    const size_t dense = dense_pool_bytes();
    const size_t slab = slab_pool_bytes();
    if (pool == 1) return dense < total ? dense : total;
    if (pool == 2) return slab < total ? slab : total;
    return total > dense + slab ? total - dense - slab : 0;
}
static int pool_of_ty(int ty) {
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
static int arena_ensure_align(void)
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
static int arena_new_chunk(void)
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
static int arena_range_alloc(VkDeviceSize need, int *chunk_out, VkDeviceSize *off_out)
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
static void arena_range_free(int chunk, VkDeviceSize off, VkDeviceSize need)
{
    if (g_arena_free_n < 16384) {
        g_arena_free[g_arena_free_n].chunk = chunk;
        g_arena_free[g_arena_free_n].off = off;
        g_arena_free[g_arena_free_n].need = need;
        ++g_arena_free_n;
    }
}
static int arena_pair_alloc(VkDeviceSize wb, VkDeviceSize sb, VkBufferUsageFlags usage, entry *e)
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
static void entry_release_buffers(entry *e)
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
static pthread_mutex_t g_cache_mtx = PTHREAD_MUTEX_INITIALIZER;   /* residency cache: lookup + upload + descriptor alloc */
static entry *hive_alloc_entry(void)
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
static void hive_free_entry(entry *e)
{
    if (!e || e->hive_idx <= 0) return;   /* scratch/foreign entries are never dropped through the hive */
    wb_hive_drop(&L.cache_hive, e);
    e->hive_idx = -1;                     /* double-free safe (the old index-keeping free was not) */
    L.cache_n--;
}
static int g_up_fault;   /* upload-batch fault latch (defined here: eviction lanes read it) */
#define WUBU_VK_HOT_HITS 8u   /* hits at which an entry counts as proven-hot for eviction classing */
static unsigned wubu_vk_hot_hits(void) { static unsigned v; static int init; if (!init) { init = 1; const char *e2 = getenv("IN2_HOT_HITS"); v = e2 ? (unsigned) atoi(e2) : WUBU_VK_HOT_HITS; } return v; }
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
static int cache_evict_oldest(int pool) {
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
static void entry_pin(entry *e) {
    pthread_mutex_lock(&g_cache_mtx);
    e->pins++;
    pthread_mutex_unlock(&g_cache_mtx);
}
static void entry_unpin(entry *e) {
    if (!e) return;
    pthread_mutex_lock(&g_cache_mtx);
    if (e->pins > 0) e->pins--;
    pthread_mutex_unlock(&g_cache_mtx);
}
static size_t cache_budget(void) {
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
static int evict_make_room(size_t need, int pool) {
    if (L.cache_n > 0 && (L.cache_n >= WUBU_VK_HIVE_MAX
           || L_pool_bytes[pool] + need > pool_budget(pool)
           || L_res_bytes + need > cache_budget()))
        vkDeviceWaitIdle(L.dev);   /* once per batch, not per eviction: destroys below are then safe */
    while (L.cache_n > 0 && (L.cache_n >= WUBU_VK_HIVE_MAX
           || L_pool_bytes[pool] + need > pool_budget(pool)
           || L_res_bytes + need > cache_budget())) {
        if (!cache_evict_oldest(pool)) break;   /* all pinned: decline rather than destroy live buffers */
    }
    return L.cache_n < WUBU_VK_HIVE_MAX && L_pool_bytes[pool] + need <= pool_budget(pool)
           && L_res_bytes + need <= cache_budget();
}

/* ---- Per-thread iq execution contexts -----------------------------------------------------------
 * iq visits used to record into ONE command buffer under g_vk_lane_mtx held begin->collect: correct
 * (two threads in one CB segfaulted the driver) but every expert thread queued behind every fence
 * wait (261 us/visit measured). Per the Khronos threading guide, command pools are externally
 * synchronized and the sanctioned pattern is one pool per thread. Each context owns its pool/CB/fence,
 * staging buffers, output buffer and descriptor pool; weights/pipelines stay shared (immutable after
 * upload), the residency cache is under g_cache_mtx, and only the vkQueueSubmit call itself serializes
 * (g_iq_submit_mtx). The np/ns/q20/matvec paths keep the shared CB + g_vk_lane_mtx unchanged. */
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
static _Thread_local iq_ctx_t *g_iq_ctx;
double g_gap_total_s = 0.0; long g_gap_n = 0; double g_gap_last_s = 0.0; int g_gap_on = -1; /* host turnaround: poll-return -> next submit (IN2_GAP) */
double g_gap2_total_s = 0.0; long g_gap2_n = 0;
static double gap_now_(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static pthread_mutex_t g_iq_submit_mtx = PTHREAD_MUTEX_INITIALIZER;
/* Every vkQueueSubmit in the lane funnels through here: queue submits serialize (Khronos guide),
 * record/wait stay parallel. Lock hold is the submit call only. */
static void *g_sub_hist[16]; static long g_sub_hist_n[16]; static long g_sub_hist_other = 0;
void *g_rn_hist_p[16]; long g_rn_hist_n[16];
extern void *g_ts_buck_p[16]; extern double g_ts_buck_s[16]; extern long g_ts_buck_n[16];
extern double g_ts_mid_s; extern long g_ts_mid_n; extern double g_ts_sub_s[2]; extern long g_ts_sub_n; extern double g_ts_full2_s[3]; extern long g_ts_full2_n; extern double g_ts_full_s[3]; extern long g_ts_full_n; extern double g_ts_post_s[3]; extern long g_ts_post_n; extern double g_ts_bt_s[3]; extern long g_ts_bt_n; extern double g_ts_norm_s[2]; extern long g_ts_norm_n[2];
void in2_submit_hist_dump(void) {
    uintptr_t base = 0; { Dl_info di; if (dladdr((const void *) in2_submit_hist_dump, &di)) base = (uintptr_t) di.dli_fbase; }
    for (int i = 0; i < 16; ++i) if (g_sub_hist_n[i]) fprintf(stderr, "SUBHIST %lx %ld\n", (unsigned long) ((uintptr_t) g_sub_hist[i] - base), g_sub_hist_n[i]);
    if (g_sub_hist_other) fprintf(stderr, "SUBHIST other %ld\n", g_sub_hist_other);
    for (int i = 0; i < 16; ++i) if (g_rn_hist_n[i]) fprintf(stderr, "RNHIST %lx %ld\n", (unsigned long) ((uintptr_t) g_rn_hist_p[i] - base), g_rn_hist_n[i]);
    for (int i = 0; i < 16; ++i) if (g_ts_buck_n[i]) fprintf(stderr, "TSBUCK %lx %.3f %ld\n", (unsigned long) ((uintptr_t) g_ts_buck_p[i] - base), g_ts_buck_s[i], g_ts_buck_n[i]);
    if (g_ts_mid_n) fprintf(stderr, "TSCBMID attn-leg %.3fs/%ld\n", g_ts_mid_s, g_ts_mid_n);
    if (g_ts_sub_n) fprintf(stderr, "TSSUB qkv=%.3fs attn=%.3fs/%ld\n", g_ts_sub_s[0], g_ts_sub_s[1], g_ts_sub_n);
    if (g_ts_bt_n) fprintf(stderr, "TSBT norms=%.3fs sumx=%.3fs relbbt=%.3fs/%ld\n", g_ts_bt_s[0], g_ts_bt_s[1], g_ts_bt_s[2], g_ts_bt_n);
    if (g_ts_post_n) fprintf(stderr, "TSPOST wg=%.3fs wo=%.3fs tail=%.3fs/%ld\n", g_ts_post_s[0], g_ts_post_s[1], g_ts_post_s[2], g_ts_post_n);
    if (g_ts_full_n) fprintf(stderr, "TSFULL pre=%.3fs mid=%.3fs tail=%.3fs/%ld\n", g_ts_full_s[0], g_ts_full_s[1], g_ts_full_s[2], g_ts_full_n);
    if (g_ts_full2_n) fprintf(stderr, "TSFULL2 btkv=%.3fs dynconv=%.3fs clip=%.3fs/%ld\n", g_ts_full2_s[0], g_ts_full2_s[1], g_ts_full2_s[2], g_ts_full2_n);
    if (g_ts_norm_n[1]) fprintf(stderr, "TSNORM plain=%.3fs/%ld msgs=%.3fs/%ld\n", g_ts_norm_s[0], g_ts_norm_n[0], g_ts_norm_s[1], g_ts_norm_n[1]);
}
static VkResult vk_submit_locked(VkSubmitInfo *si, VkFence fence) {
    if (g_gap_on > 0) { void *ra = __builtin_return_address(0); int i; for (i = 0; i < 16; ++i) { if (g_sub_hist[i] == ra) break; if (!g_sub_hist[i]) { g_sub_hist[i] = ra; break; } } if (i < 16) g_sub_hist_n[i]++; else g_sub_hist_other++; }
    if (g_gap_on > 0 && g_gap_last_s > 0) { g_gap2_total_s += gap_now_() - g_gap_last_s; ++g_gap2_n; g_gap_last_s = 0; }
    pthread_mutex_lock(&g_iq_submit_mtx);
    g_vk_tagc[g_vk_tag & 11]++; g_vk_tag = T_OTHER;   /* census honesty: leakage lands in other */
    const VkResult r = vkQueueSubmit(L.q, 1, si, fence);
    pthread_mutex_unlock(&g_iq_submit_mtx);
    return r;
}

static void iq_ctx_destroy(iq_ctx_t *cx) {
    if (!cx) return;
    if (cx->dpool) vkDestroyDescriptorPool(L.dev, cx->dpool, NULL);
    if (cx->fence) vkDestroyFence(L.dev, cx->fence, NULL);
    if (cx->pool) vkDestroyCommandPool(L.dev, cx->pool, NULL);
    if (cx->act) { vkDestroyBuffer(L.dev, cx->act, NULL); vkFreeMemory(L.dev, cx->actm, NULL); }
    if (cx->acts) { vkDestroyBuffer(L.dev, cx->acts, NULL); vkFreeMemory(L.dev, cx->actsm, NULL); }
    if (cx->dact) { vkDestroyBuffer(L.dev, cx->dact, NULL); vkFreeMemory(L.dev, cx->dactm, NULL); }
    if (cx->dacts) { vkDestroyBuffer(L.dev, cx->dacts, NULL); vkFreeMemory(L.dev, cx->dactsm, NULL); }
    if (cx->out) { vkDestroyBuffer(L.dev, cx->out, NULL); vkFreeMemory(L.dev, cx->outm, NULL); }
    if (cx->expo) { vkDestroyBuffer(L.dev, cx->expo, NULL); vkFreeMemory(L.dev, cx->expom, NULL); }
    if (cx->gug_w) { vkDestroyBuffer(L.dev, cx->gug_w, NULL); vkFreeMemory(L.dev, cx->gug_wm, NULL); }
    if (cx->gug_ws) { vkDestroyBuffer(L.dev, cx->gug_ws, NULL); vkFreeMemory(L.dev, cx->gug_wsm, NULL); }
    if (cx->gu_stage) { vkDestroyBuffer(L.dev, cx->gu_stage, NULL); vkFreeMemory(L.dev, cx->gusm, NULL); }
    if (cx->dxq) { vkDestroyBuffer(L.dev, cx->dxq, NULL); vkFreeMemory(L.dev, cx->dxqm, NULL); }
    free(cx);
}

static pthread_mutex_t g_ctx_init_mtx = PTHREAD_MUTEX_INITIALIZER;   /* first-touch ctx creation serialises (driver segfaults on concurrent buf_make) */
static iq_ctx_t *iq_ctx_create(void);
static iq_ctx_t *iq_ctx_get(void) {
    iq_ctx_t *cx = g_iq_ctx;
    if (cx) return cx;
    /* buf_make on an uninitialised device aborts in the driver when an OMP worker touches the lane
     * first (batch prefill dn). ready() is the cheap atomic gate; callers already handle NULL. */
    if (!wubu_vk_ready()) return NULL;
    pthread_mutex_lock(&g_ctx_init_mtx);
    cx = g_iq_ctx;
    if (cx) { pthread_mutex_unlock(&g_ctx_init_mtx); return cx; }
    cx = iq_ctx_create();
    if (cx) g_iq_ctx = cx;
    pthread_mutex_unlock(&g_ctx_init_mtx);
    return cx;
}
static iq_ctx_t *iq_ctx_create(void) {
    iq_ctx_t *cx = (iq_ctx_t *) calloc(1, sizeof(iq_ctx_t));
    if (!cx) return NULL;
    /* Sizing to the iq contract, not the shared buffers': act holds MAX_POS positions of int8 words
     * (MAX_IN/4 words each) == MAX_IN*MAX_POS bytes, and equally 64 positions of f32 (the a32 path
     * declines beyond 64, checked in iq_begin_inner). acts: per-32-group scales for MAX_POS positions. */
    const VkDeviceSize actb = (VkDeviceSize) VK_LANE_MAX_IN * (VkDeviceSize) VK_LANE_MAX_POS;
    const VkDeviceSize actsb = (VkDeviceSize) (VK_LANE_MAX_IN / 32) * (VkDeviceSize) VK_LANE_MAX_POS * sizeof(float);
    const VkDeviceSize outb = (VkDeviceSize) VK_LANE_MAX_OUT * sizeof(float);
    const VkDeviceSize expob = (VkDeviceSize) VK_LANE_MAX_ENTRIES * sizeof(uint32_t);
    if (!buf_make(actb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1,
                  &cx->act, &cx->actm, (void **) &cx->act_map)) goto fail;
    if (!buf_make(actsb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1,
                  &cx->acts, &cx->actsm, (void **) &cx->acts_map)) goto fail;
    if (!buf_make(actb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &cx->dact, &cx->dactm, NULL)) goto fail;
    if (!buf_make(actsb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &cx->dacts, &cx->dactsm, NULL)) goto fail;
    if (!buf_make(outb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 1,
                  &cx->out, &cx->outm, (void **) &cx->out_map) &&
        !buf_make(outb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1,
                  &cx->out, &cx->outm, (void **) &cx->out_map)) goto fail;
    if (!buf_make(expob, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1,
                  &cx->expo, &cx->expom, (void **) &cx->expo_map)) goto fail;
    {
        VkCommandPoolCreateInfo pci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
        pci.queueFamilyIndex = L.qfam; pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        if (vkCreateCommandPool(L.dev, &pci, NULL, &cx->pool) != VK_SUCCESS) goto fail;
        VkCommandBufferAllocateInfo cbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        cbi.commandPool = cx->pool; cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbi.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(L.dev, &cbi, &cx->cb) != VK_SUCCESS) goto fail;
        VkFenceCreateInfo fi = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        if (vkCreateFence(L.dev, &fi, NULL, &cx->fence) != VK_SUCCESS) goto fail;
        VkDescriptorPoolSize psz = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6 * 512 };
        VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
        dpi.maxSets = 512; dpi.poolSizeCount = 1; dpi.pPoolSizes = &psz;
        if (vkCreateDescriptorPool(L.dev, &dpi, NULL, &cx->dpool) != VK_SUCCESS) goto fail;
    }
    return cx;
fail:
    iq_ctx_destroy(cx);
    return NULL;
}


/* Per-thread matvec contexts (IN2_MV_CTX): the matvec/bt paths recorded into the SHARED
 * L.cb/staging under g_vk_lane_mtx, so OMP worker threads serialised whole visits (worker
 * VKPH showed sub=270us queueing). Each thread gets its own CB/fence/staging + descriptor
 * sets keyed (id,gen), mirroring iq_ctx. out grows on demand (pool reset kills cached sets). */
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
static _Thread_local mv_ctx_t *g_mv_ctx;

static int mv_ctx_reserve_out(mv_ctx_t *cx, size_t need_floats) {
    if (need_floats <= cx->out_cap) return 1;
    size_t cap = need_floats * 2;
    if (cap < (size_t) 1 << 20) cap = (size_t) 1 << 20;
    if (cx->out) { vkDestroyBuffer(L.dev, cx->out, NULL); vkFreeMemory(L.dev, cx->outm, NULL); cx->out = VK_NULL_HANDLE; }
    const VkDeviceSize bytes = (VkDeviceSize) cap * sizeof(float);
    if (!buf_make(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 1,
                  &cx->out, &cx->outm, (void **) &cx->out_map) &&
        !buf_make(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1,
                  &cx->out, &cx->outm, (void **) &cx->out_map)) return 0;
    cx->out_cap = cap;
    if (cx->dpool) vkResetDescriptorPool(L.dev, cx->dpool, 0);   /* sets referenced the old out buffer */
    cx->nsets = 0;
    return 1;
}

static mv_ctx_t *mv_ctx_get(void) {
    mv_ctx_t *cx = g_mv_ctx;
    if (cx) return cx;
    /* First-touch from an OMP thread can race lane init (batch prefill bt calls): buf_make on a NULL
     * device aborts in the driver. Decline to the locked path until ready() has run. */
    if (!wubu_vk_ready()) return NULL;
    cx = (mv_ctx_t *) calloc(1, sizeof(mv_ctx_t));
    if (!cx) return NULL;
    const VkDeviceSize actb = (VkDeviceSize) VK_LANE_MAX_IN * 2 * VK_MULTI_MAX * sizeof(float);
    const VkDeviceSize sxb = (VkDeviceSize) (VK_LANE_MAX_IN / 16) * VK_MULTI_MAX * sizeof(float);
    if (!buf_make(actb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1,
                  &cx->act, &cx->actm, (void **) &cx->act_map)) goto fail;
    if (!buf_make(sxb, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1,
                  &cx->sx, &cx->sxm, (void **) &cx->sx_map)) goto fail;
    if (!mv_ctx_reserve_out(cx, (size_t) 1 << 20)) goto fail;
    {
        VkCommandPoolCreateInfo pci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
        pci.queueFamilyIndex = L.qfam; pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        if (vkCreateCommandPool(L.dev, &pci, NULL, &cx->pool) != VK_SUCCESS) goto fail;
        VkCommandBufferAllocateInfo cbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        cbi.commandPool = cx->pool; cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbi.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(L.dev, &cbi, &cx->cb) != VK_SUCCESS) goto fail;
        VkFenceCreateInfo fi = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        if (vkCreateFence(L.dev, &fi, NULL, &cx->fence) != VK_SUCCESS) goto fail;
        VkDescriptorPoolSize psz = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6 * 512 };
        VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
        dpi.maxSets = 512; dpi.poolSizeCount = 1; dpi.pPoolSizes = &psz;
        if (vkCreateDescriptorPool(L.dev, &dpi, NULL, &cx->dpool) != VK_SUCCESS) goto fail;
    }
    g_mv_ctx = cx;
    return cx;
fail:
    if (cx->dpool) vkDestroyDescriptorPool(L.dev, cx->dpool, NULL);
    if (cx->fence) vkDestroyFence(L.dev, cx->fence, NULL);
    if (cx->pool) vkDestroyCommandPool(L.dev, cx->pool, NULL);
    if (cx->act) { vkDestroyBuffer(L.dev, cx->act, NULL); vkFreeMemory(L.dev, cx->actm, NULL); }
    if (cx->sx) { vkDestroyBuffer(L.dev, cx->sx, NULL); vkFreeMemory(L.dev, cx->sxm, NULL); }
    if (cx->out) { vkDestroyBuffer(L.dev, cx->out, NULL); vkFreeMemory(L.dev, cx->outm, NULL); }
    free(cx);
    return NULL;
}

static VkDescriptorSet mv_ctx_ds(const entry *e, mv_ctx_t *cx) {
    for (int i = 0; i < cx->nsets; ++i) if (cx->sets[i].id == e->id && cx->sets[i].gen == e->gen) return cx->sets[i].ds;
    if (cx->nsets >= 512) { vkResetDescriptorPool(L.dev, cx->dpool, 0); cx->nsets = 0; }
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dsa = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    dsa.descriptorPool = cx->dpool; dsa.descriptorSetCount = 1; dsa.pSetLayouts = &L.dsl;
    if (vkAllocateDescriptorSets(L.dev, &dsa, &ds) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkDescriptorBufferInfo dbi[5] = {
        { e->w, 0, VK_WHOLE_SIZE }, { e->ws, 0, VK_WHOLE_SIZE },
        { cx->act, 0, VK_WHOLE_SIZE }, { cx->sx, 0, VK_WHOLE_SIZE }, { cx->out, 0, VK_WHOLE_SIZE }
    };
    VkWriteDescriptorSet wr[5];
    memset(wr, 0, sizeof wr);
    for (int i = 0; i < 5; ++i) {
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[i].dstSet = ds; wr[i].dstBinding = (uint32_t) i; wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(L.dev, 5, wr, 0, NULL);
    cx->sets[cx->nsets].id = e->id;
    cx->sets[cx->nsets].ds = ds;
    cx->sets[cx->nsets].gen = e->gen;
    cx->nsets++;
    return ds;
}

/* guact ctx set: like write_set_g_ctx but binding 4 is this ctx's dxq (down input), written by the
 * fused gate_up+swiglu epilogue instead of the act dispatch. Same dslg layout. */
static void write_set_guact_ctx(VkDescriptorSet ds, VkBuffer w, VkBuffer ws, const iq_ctx_t *cx) {
    VkDescriptorBufferInfo dbi[6] = {
        { w, 0, VK_WHOLE_SIZE }, { ws, 0, VK_WHOLE_SIZE },
        { cx->dact, 0, VK_WHOLE_SIZE }, { cx->dacts, 0, VK_WHOLE_SIZE }, { cx->dxq, 0, VK_WHOLE_SIZE },
        { cx->expo, 0, VK_WHOLE_SIZE }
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

static void write_set_g_ctx(VkDescriptorSet ds, VkBuffer w, VkBuffer ws, const iq_ctx_t *cx) {
    VkDescriptorBufferInfo dbi[6] = {
        { w, 0, VK_WHOLE_SIZE }, { ws, 0, VK_WHOLE_SIZE },
        { cx->dact, 0, VK_WHOLE_SIZE }, { cx->dacts, 0, VK_WHOLE_SIZE }, { cx->out, 0, VK_WHOLE_SIZE },
        { cx->expo, 0, VK_WHOLE_SIZE }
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

/* This context's descriptor set for one residency entry. Sets bind THIS context's staging/output
 * buffers, so they cannot be the shared entry->dsg. The pool holds 512; resetting it is safe here
 * because the owning thread has no submission in flight when begin runs (t_iq_hold declines otherwise),
 * so every live set in the pool belongs to a completed submission. */
static VkDescriptorSet iq_ctx_ds(const entry *e, iq_ctx_t *cx) {
    for (int i = 0; i < cx->nsets; ++i) if (cx->sets[i].id == e->id && cx->sets[i].gen == e->gen) return cx->sets[i].ds;
    if (cx->nsets >= 512) {
        vkResetDescriptorPool(L.dev, cx->dpool, 0);
        cx->nsets = 0;
        cx->act_ds = VK_NULL_HANDLE;   /* pool reset kills every set from it, ours included */
        cx->nqsets = 0;
        for (int i = 0; i < VK_LANE_MAX_EXPS; ++i) { cx->qds_slot[i] = VK_NULL_HANDLE; cx->qds_slot_w[i] = VK_NULL_HANDLE; }
    }
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dsa = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    dsa.descriptorPool = cx->dpool; dsa.descriptorSetCount = 1; dsa.pSetLayouts = &L.dslg;
    if (vkAllocateDescriptorSets(L.dev, &dsa, &ds) != VK_SUCCESS) {
        /* pool is shared (act/qpack draws too): exhaust hits before our own 512-set reset. Reset + retry once. */
        vkResetDescriptorPool(L.dev, cx->dpool, 0);
        cx->nsets = 0; cx->nqsets = 0; cx->act_ds = VK_NULL_HANDLE;
        for (int i = 0; i < VK_LANE_MAX_EXPS; ++i) { cx->qds_slot[i] = VK_NULL_HANDLE; cx->qds_slot_w[i] = VK_NULL_HANDLE; }
        if (vkAllocateDescriptorSets(L.dev, &dsa, &ds) != VK_SUCCESS) return VK_NULL_HANDLE;
    }
    write_set_g_ctx(ds, e->w, e->ws, cx);
    cx->sets[cx->nsets].id = e->id;
    cx->sets[cx->nsets].ds = ds;
    cx->nsets++;
    cx->sets[cx->nsets - 1].gen = e->gen;
    return ds;
}

static int find_entry_cb(void *elem, void *user) {
    entry *ce = elem;
    struct { int64_t id; entry *found; } *ctx = user;
    if (ce->id == ctx->id) { ctx->found = ce; return 1; }   /* nonzero stops the walk */
    return 0;
}
static entry *cache_get_inner(int64_t id) {
    struct find_ctx { int64_t id; entry *found; } ctx = { id, NULL };
    wb_hive_foreach(&L.cache_hive, find_entry_cb, &ctx);
    if (ctx.found) { ctx.found->lru_tick = ++g_lru_tick; ++ctx.found->hits; }
    return ctx.found;
}
/* Lookup AND pin under one lock hold: eviction cannot destroy the entry between
 * resolve and pin (the iq begin window). Pair with entry_unpin at collect. */
/* ---- Async upload batches (MFlashKV-pattern prefetch) -------------------------------------------
 * Resident uploads record copies into up_cb and submit in BATCHES under up_fence. Demand uploads
 * flush+drain immediately (unchanged semantics); prefetch uploads only record, and the first
 * cache_get_pinned that finds an uploading entry drains the batch. Same-queue submission ordering
 * plus pin-held-to-collect makes this safe; staging buffers of async entries live until drain. */
static int g_up_recording;
static long g_up_faults;   /* fault latch itself is declared above cache_evict_oldest */
static pthread_mutex_t g_up_mtx = PTHREAD_MUTEX_INITIALIZER;   /* serializes up_cb recording vs get-path flush/drain */
static struct { VkBuffer sw, sws; VkDeviceMemory swm, wsm; } g_up_stage[512];
static int g_up_stage_n;
/* Double-buffered upload batches (IN2_UPDBL): two CB/fence slots alternate per flush, so the
 * next batch records while the previous DMA is in flight; entry.uploading carries the batch
 * generation (nonzero = in flight). nslot=1 reproduces the original drain-previous-at-flush. */
static int g_up_nslot, g_up_init, g_up_cur;
static int g_up_pend[2], g_up_gen[2] = { 1, 2 }, g_up_pend_gen[2], g_up_gen_next = 3;
static int g_up_stage_lo[2], g_up_stage_hi[2];
static void up_drain_slot_locked(int sl);
static int clear_uploading_cb(void *elem, void *user);
static void up_init_locked(void) { if (!g_up_init) { g_up_init = 1; g_up_nslot = getenv("IN2_UPDBL") ? 2 : 1; } }
static void up_flush_locked(void)
{
    up_init_locked();
    if (!g_up_recording) return;
    const int sl = g_up_cur;
    vkEndCommandBuffer(L.up_cb[sl]);
    g_up_recording = 0;
    if (g_up_pend[sl]) up_drain_slot_locked(sl);   /* same slot reuse (nslot=1: original semantics) */
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &L.up_cb[sl];
    ++g_vk_subs;
    g_up_stage_hi[sl] = g_up_stage_n;
    if (g_up_fault) return;   /* latched: never submit again; drain reaps the batch's entries */
    if (vk_submit_locked(&si, L.up_fence[sl]) != VK_SUCCESS) {
        g_up_fault = 1; ++g_up_faults;
        fprintf(stderr, "VKUPLOAD-FAULT: async batch submit failed (device lost?) -- latch set (#%ld), uploads declining to CPU fallback; uploading entries will be reaped on touch/eviction\n", g_up_faults);
        return;
    }
    g_up_pend[sl] = 1; g_up_pend_gen[sl] = g_up_gen[sl];
    g_up_cur = (sl + 1) % g_up_nslot; g_up_gen[g_up_cur] = g_up_gen_next++;
}
static void up_flush(void) { pthread_mutex_lock(&g_up_mtx); up_flush_locked(); pthread_mutex_unlock(&g_up_mtx); }
static void up_stage_free_range(int lo, int hi)
{
    for (int i = lo; i < hi; ++i) {
        if (g_up_stage[i].sw)  { vkDestroyBuffer(L.dev, g_up_stage[i].sw, NULL);  vkFreeMemory(L.dev, g_up_stage[i].swm, NULL); g_up_stage[i].sw = VK_NULL_HANDLE; }
        if (g_up_stage[i].sws) { vkDestroyBuffer(L.dev, g_up_stage[i].sws, NULL);  vkFreeMemory(L.dev, g_up_stage[i].wsm, NULL); g_up_stage[i].sws = VK_NULL_HANDLE; }
    }
}
static void up_drain_slot_locked(int sl)
{
    if (g_up_fault) {   /* batch never submitted (or submit failed): reap staging; entries die in get/evict */
        up_stage_free_range(0, g_up_stage_n);
        g_up_stage_n = 0; g_up_pend[0] = g_up_pend[1] = 0; g_up_stage_lo[0] = g_up_stage_lo[1] = g_up_stage_hi[0] = g_up_stage_hi[1] = 0;
        return;
    }
    if (!g_up_pend[sl]) return;
    { static double _uw = 0.0; static long _un = 0; const double _u0 = vk_now(); vk_wait_name("upload"); vk_counted_wait(L.dev, 1, &L.up_fence[sl], VK_TRUE, UINT64_MAX); _uw += vk_now() - _u0; vk_wait_name("wait"); if (getenv("IN2_UPWAIT") && (++_un % 512) == 0) fprintf(stderr, "[UPWAIT] waits=%ld total=%.3f s\n", _un, _uw); }
    vkResetFences(L.dev, 1, &L.up_fence[sl]);
    g_up_pend[sl] = 0;
    wb_hive_foreach(&L.cache_hive, clear_uploading_cb, (void *) (intptr_t) g_up_pend_gen[sl]);
    up_stage_free_range(g_up_stage_lo[sl], g_up_stage_hi[sl]);
    if (!g_up_pend[0] && !g_up_pend[1] && !g_up_recording) { g_up_stage_n = 0; g_up_stage_lo[0] = g_up_stage_lo[1] = g_up_stage_hi[0] = g_up_stage_hi[1] = 0; }
}
static void up_drain_locked(void)
{
    up_init_locked();
    up_drain_slot_locked(0);
    if (g_up_nslot > 1) up_drain_slot_locked(1);
}
static int clear_uploading_cb(void *elem, void *user) { entry *e = (entry *) elem; if (e->uploading == (int) (intptr_t) user) e->uploading = 0; return 0; }
static void up_drain(void) { pthread_mutex_lock(&g_up_mtx); up_drain_locked(); pthread_mutex_unlock(&g_up_mtx); }
static void up_drain_gen_locked(int gen)
{
    for (int sl = 0; sl < 2; ++sl) if (g_up_pend[sl] && g_up_pend_gen[sl] == gen) up_drain_slot_locked(sl);
}
double g_pin_s = 0.0, g_pin_up_s = 0.0; long g_pin_n = 0, g_pin_up_n = 0;
long g_mt2_guact_n = 0, g_mt2_def_n = 0, g_gu_up_n = 0, g_gather_up_n = 0;
double g_gup_ev = 0.0, g_gup_st = 0.0, g_gup_pk = 0.0, g_gup_fn = 0.0; long g_gup_n = 0; /* gather-slab upload segments */
long g_gather_first_n = 0, g_gather_remiss_n = 0;
static int64_t g_seen_sids[1 << 16];
static int sid_seen_before(int64_t sid) {
    const uint64_t h = (uint64_t) sid * 0x9E3779B97F4A7C15ull >> 48;
    for (int i = 0; i < 64; ++i) { const int k = (int) ((h + i) & ((1 << 16) - 1)); if (!g_seen_sids[k]) { g_seen_sids[k] = sid; return 0; } if (g_seen_sids[k] == sid) return 1; }
    return 1; /* table full: assume seen (remiss) */
} double g_gu_up_s = 0.0, g_gather_up_s = 0.0; long g_mt2_ty_n[8]; /* cache_get_pinned accounting (GU-leg hunt) */
static entry *cache_get_pinned(int64_t id) {
    const double _p0 = vk_now(); ++g_pin_n;
    pthread_mutex_lock(&g_cache_mtx);
    entry *e = cache_get_inner(id);
    if (e && e->uploading == -1) {   /* async-pack reservation in flight: wait for the worker's record signal */
        pthread_mutex_unlock(&g_cache_mtx);
        pthread_mutex_lock(&e->pk_mtx);
        while (!e->pk_state) pthread_cond_wait(&e->pk_cv, &e->pk_mtx);
        const int pk_failed = e->pk_state == 2;
        pthread_mutex_unlock(&e->pk_mtx);
        if (pk_failed) return NULL;   /* worker destroyed the entry: sync fallback upstream */
        pthread_mutex_lock(&g_cache_mtx);
        e = cache_get_inner(id);
    }
    if (e && e->uploading && g_up_fault) {
        /* faulted batch entry: weights never landed -- destroy + free under the lock, report miss */
        entry_release_buffers(e);
        if (e->ds)  vkFreeDescriptorSets(L.dev, L.dp, 1, &e->ds);
        if (e->dsg) vkFreeDescriptorSets(L.dev, L.dpg, 1, &e->dsg);
        L_res_bytes -= (e->bytes < L_res_bytes ? e->bytes : L_res_bytes);
        L_pool_bytes[e->pool] -= (e->bytes < L_pool_bytes[e->pool] ? e->bytes : L_pool_bytes[e->pool]);
        hive_free_entry(e);
        pthread_mutex_unlock(&g_cache_mtx);
        return NULL;
    }
    if (e && e->uploading) {
        const int egen = e->uploading;
        const double _up0 = vk_now(); ++g_pin_up_n;
        pthread_mutex_unlock(&g_cache_mtx);
        up_flush(); { pthread_mutex_lock(&g_up_mtx); up_drain_gen_locked(egen); pthread_mutex_unlock(&g_up_mtx); }
        g_pin_up_s += vk_now() - _up0;   /* wait OUTSIDE the lock; eviction skips uploading entries, so e survives (refind anyway) */
        pthread_mutex_lock(&g_cache_mtx);
        e = cache_get_inner(id);
    }
    if (e) e->pins++;
    pthread_mutex_unlock(&g_cache_mtx);
    g_pin_s += vk_now() - _p0;
    return e;
}

/* Stage one tensor's packed words and scales into device-local memory and hand back a cache entry. Split out of
 * cache_upload when the IQ2/IQ1 formats arrived: they pack differently (the file's own blocks, 16 to 20 words each)
 * but the DMA, the descriptor set and the residency bookkeeping are identical, and a second copy of this tail would
 * be a second thing to get wrong. */
/* Staging allocation, split from the finish so callers repack STRAIGHT into the mapped staging buffers.
 * The old flow malloc'd pw/ps, repacked, then memcpy'd the whole tensor again into staging -- an extra full pass
 * (84 GB of memcpy traffic on a 15-token DN run) plus two 100+ MB malloc/free cycles per upload. */
/* Staging buffer pool (2026-12-09): stage_begin used to vkCreateBuffer+AllocateMemory+Map per upload
 * (x2: weights+scales) and stage_abort destroyed them -- driver alloc churn inside every cache miss
 * (~0.45 ms of the measured finish cost). Buffers return here ONLY at points where no GPU work can still
 * read them (sync path drains first; failure paths never submitted). Escape: IN2_NO_STAGE_POOL=1. */
typedef struct { VkBuffer b; VkDeviceMemory m; void *map; size_t cap; } stage_slot_t;
static stage_slot_t g_stage_pool_w[32], g_stage_pool_s[32];
static int g_stage_pool_wn = 0, g_stage_pool_sn = 0;
static pthread_mutex_t g_stage_pool_mtx = PTHREAD_MUTEX_INITIALIZER;
long g_stage_pop_hit = 0, g_stage_pop_miss = 0;
static int stage_pool_pop(stage_slot_t *pool, int *pn, size_t need, VkBuffer *b, VkDeviceMemory *m, void **map) {
    if (getenv("IN2_NO_STAGE_POOL")) return 0;
    pthread_mutex_lock(&g_stage_pool_mtx);
    int best = -1;   /* best-fit: smallest cap >= need (first-fit ate whole-tensor buffers on slab pops: 58% miss) */
    for (int i = 0; i < *pn; ++i)
        if (pool[i].cap >= need && (best < 0 || pool[i].cap < pool[best].cap)) best = i;
    if (best >= 0) {
        *b = pool[best].b; *m = pool[best].m;
        ++g_stage_pop_hit;
        if (vkMapMemory(L.dev, *m, 0, pool[best].cap, 0, map) != VK_SUCCESS) *map = NULL;
        pool[best] = pool[*pn - 1]; --(*pn);
        pthread_mutex_unlock(&g_stage_pool_mtx);
        return 1;
    }
    ++g_stage_pop_miss;
    pthread_mutex_unlock(&g_stage_pool_mtx);
    return 0;
}
static void stage_pool_push(stage_slot_t *pool, int *pn, VkBuffer b, VkDeviceMemory m, void *map, size_t cap) {
    (void) map;
    if (!b || getenv("IN2_NO_STAGE_POOL")) return;
    pthread_mutex_lock(&g_stage_pool_mtx);
    if (*pn < 32) { vkUnmapMemory(L.dev, m); pool[*pn].b = b; pool[*pn].m = m; pool[*pn].map = NULL; pool[*pn].cap = cap; ++(*pn); pthread_mutex_unlock(&g_stage_pool_mtx); return; }
    pthread_mutex_unlock(&g_stage_pool_mtx);
    vkDestroyBuffer(L.dev, b, NULL); vkFreeMemory(L.dev, m, NULL);
}
static void stage_abort(VkBuffer sw, VkDeviceMemory swm, VkBuffer sws, VkDeviceMemory swsm, size_t wcap, size_t scap);
static int stage_begin(size_t wbytes, size_t sbytes,
                       VkBuffer *sw, VkDeviceMemory *swm, void **swm_map,
                       VkBuffer *sws, VkDeviceMemory *swsm, void **swsm_map) {
    *sw = VK_NULL_HANDLE; *sws = VK_NULL_HANDLE; *swm = VK_NULL_HANDLE; *swsm = VK_NULL_HANDLE;
    *swm_map = NULL; *swsm_map = NULL;
    /* HOST_CACHED for the staging copy as well: a plain memcpy into write-combined memory ran at 1.07 GB/s and turned the
     * one-off 4.3 GB upload into 4.3 s, which is a third of a hundred-token run. Cached system memory copies at RAM
     * speed and the device still reads it across PCIe. */
    if (!stage_pool_pop(g_stage_pool_w, &g_stage_pool_wn, wbytes, sw, swm, swm_map) &&
        !buf_make((VkDeviceSize) wbytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                  1, sw, swm, swm_map) &&
        !buf_make((VkDeviceSize) wbytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1, sw, swm, swm_map)) { stage_abort(*sw, *swm, *sws, *swsm, wbytes, sbytes); return 0; }
    if (!stage_pool_pop(g_stage_pool_s, &g_stage_pool_sn, sbytes, sws, swsm, swsm_map) &&
        !buf_make((VkDeviceSize) sbytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                  1, sws, swsm, swsm_map)) { stage_abort(*sw, *swm, *sws, *swsm, wbytes, sbytes); return 0; }
    return 1;
}
static void stage_abort(VkBuffer sw, VkDeviceMemory swm, VkBuffer sws, VkDeviceMemory swsm, size_t wcap, size_t scap) {
    /* Pool maps are keyed to the buffer; the map pointer is re-derived from the slot, so pass NULL map here
     * and recover it on pop via vkMapMemory is NOT done -- instead push stores map=NULL and pop re-maps. */
    if (sw) {
        if (!getenv("IN2_NO_STAGE_POOL")) {
            stage_pool_push(g_stage_pool_w, &g_stage_pool_wn, sw, swm, NULL, wcap);
        } else { vkDestroyBuffer(L.dev, sw, NULL); vkFreeMemory(L.dev, swm, NULL); }
    }
    if (sws) {
        if (!getenv("IN2_NO_STAGE_POOL")) {
            stage_pool_push(g_stage_pool_s, &g_stage_pool_sn, sws, swsm, NULL, scap);
        } else { vkDestroyBuffer(L.dev, sws, NULL); vkFreeMemory(L.dev, swsm, NULL); }
    }
}
/* Device buffers + DMA for an already-staged tensor. Resident mode (scratch == NULL): room must already
 * have been made with evict_make_room(wbytes + sbytes) and the slot at L.cache_n is ours. Streaming mode
 * (scratch != NULL, prefill): buffers live in the caller's entry, no residency accounting, nothing enters
 * the cache -- one-shot weights must not evict the decode working set (measured: resident prefill uploads
 * under DN_LANE thrashed both sets, 49 s vs 5.4 s). The caller destroys scratch buffers after the wait. */
/* Device buffers for a fresh entry: arena -> paired -> single, evict-retry (extracted from
 * stage_finish verbatim 2026-12-09 so stage_reserve shares it). Returns 1 on success. */
static int entry_alloc_buffers(entry *e, int ty, size_t wbytes, size_t sbytes, int pool, int scratch) {
    const VkBufferUsageFlags pair_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    int okpk = 0;
    if (pool == 2 && !scratch && !getenv("IN2_NO_ARENA")) {
        okpk = arena_pair_alloc((VkDeviceSize) wbytes, (VkDeviceSize) sbytes, pair_usage, e);
        if (!okpk) {
            for (int t = 0; t < 64 && !okpk && cache_evict_oldest(pool); ++t)
                okpk = arena_pair_alloc((VkDeviceSize) wbytes, (VkDeviceSize) sbytes, pair_usage, e);
        }
    }
    if (!okpk && !getenv("IN2_NO_PAIRALLOC")) {
        okpk = buf_make_pair((VkDeviceSize) wbytes, (VkDeviceSize) sbytes, pair_usage, &e->w, &e->wm, &e->ws);
        e->wsm = VK_NULL_HANDLE;   /* paired memory: wm owns both (destroy sites guard wsm) */
        if (!okpk && !scratch) {
            vkDeviceWaitIdle(L.dev);
            for (int t = 0; t < 64 && !okpk && cache_evict_oldest(pool); ++t)
                okpk = buf_make_pair((VkDeviceSize) wbytes, (VkDeviceSize) sbytes, pair_usage, &e->w, &e->wm, &e->ws);
            e->wsm = VK_NULL_HANDLE;
        }
    }
    if (!okpk) {
        int okw = buf_make((VkDeviceSize) wbytes, pair_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &e->w, &e->wm, NULL);
        if (!okw && !scratch) {
            vkDeviceWaitIdle(L.dev);
            for (int t = 0; t < 64 && !okw && cache_evict_oldest(pool); ++t)
                okw = buf_make((VkDeviceSize) wbytes, pair_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &e->w, &e->wm, NULL);
        }
        if (!okw) {
            if (getenv("IN2_UNION_WHY")) fprintf(stderr, "UPFAIL buf(w) %.1f MB ty=%d\n", (double) wbytes / 1e6, ty);
            return 0; }
        int oks = buf_make((VkDeviceSize) sbytes, pair_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &e->ws, &e->wsm, NULL);
        if (!oks && !scratch) {
            vkDeviceWaitIdle(L.dev);
            for (int t = 0; t < 64 && !oks && cache_evict_oldest(pool); ++t)
                oks = buf_make((VkDeviceSize) sbytes, pair_usage, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &e->ws, &e->wsm, NULL);
        }
        if (!oks) {
            if (getenv("IN2_UNION_WHY")) fprintf(stderr, "UPFAIL buf(scales) %.1f MB ty=%d\n", (double) sbytes / 1e6, ty);
            return 0; }
    }
    return 1;
}
static uint64_t g_entry_gen; /* global monotonic entry gen (file scope: stage_reserve shares it) */
/* Reserve a cache entry with device buffers for the async-pack worker (2026-12-09):
 * caller holds g_cache_mtx. uploading=-1 sentinel + pk_state=0 until the worker records
 * the copy (stage_finish reserved mode sets the real up-gen, then pk_state=1). */
static entry *stage_reserve(int64_t id, int ty, int n_rows, int n_in, int nblk, size_t wbytes, size_t sbytes, int pool) {
    if (g_up_fault) return NULL;
    entry *e = hive_alloc_entry();
    if (!e) return NULL;
    const int hidx = e->hive_idx;
    memset(e, 0, sizeof *e);
    e->hive_idx = hidx;
    e->gen = ++g_entry_gen;
    e->arena_chunk = -1;
    e->id = id; e->ty = ty; e->n_rows = n_rows; e->n_in = n_in; e->nblk = nblk; e->nb256 = nblk;
    e->lru_tick = ++g_lru_tick;
    e->bytes = wbytes + sbytes; e->pool = pool;
    L_res_bytes += e->bytes; L_pool_bytes[pool] += e->bytes;
    if (!entry_alloc_buffers(e, ty, wbytes, sbytes, pool, 0)) goto sfail;
    {
        VkDescriptorSetAllocateInfo dsa = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        dsa.descriptorPool = L.dp; dsa.descriptorSetCount = 1; dsa.pSetLayouts = &L.dsl;
        if (vkAllocateDescriptorSets(L.dev, &dsa, &e->ds) != VK_SUCCESS) goto sfail;
    }
    write_set(e->ds, e->w, e->ws);
    e->uploading = -1; e->pk_state = 0;
    return e;
sfail:
    entry_release_buffers(e);
    if (e->ds) vkFreeDescriptorSets(L.dev, L.dp, 1, &e->ds);
    L_res_bytes -= (e->bytes < L_res_bytes ? e->bytes : L_res_bytes);
    L_pool_bytes[pool] -= (e->bytes < L_pool_bytes[pool] ? e->bytes : L_pool_bytes[pool]);
    hive_free_entry(e);
    return NULL;
}

static entry *stage_finish(int64_t id, int ty, int n_rows, int n_in, int nblk,
                           VkBuffer sw, VkDeviceMemory swm, VkBuffer sws, VkDeviceMemory swsm,
                           size_t wbytes, size_t sbytes, entry *scratch, int pool, int async, entry *reserved) {
    entry *e = NULL;
    const double _sf0 = vk_now(); static int _sfon = -1; if (_sfon < 0) _sfon = getenv("IN2_MOETIME2") ? 1 : 0;
    entry *he = NULL;
    if (reserved) { e = reserved; if (g_up_fault) { e = NULL; goto done; } goto sf_tail; } /* async-pack worker: entry pre-reserved, buffers+ds live */
    if (g_up_fault) goto done;   /* latched fault: decline (CPU fallback upstream); staging aborted at done */
    if (getenv("IN2_VK_DEBUG")) fprintf(stderr, "stage_pack: id=%lld ty=%d rows=%d nblk=%d wb=%zu sb=%zu dev=%p\n",
                                       (long long) id, ty, n_rows, nblk, wbytes, sbytes, (void *) L.dev);

    /* The entry has to exist before the device-local buffers: the refactor that split this out of cache_upload lost these
     * five lines and kept the descriptor write, which handed Vulkan null buffers and faulted inside the driver. */
    e = scratch ? scratch : hive_alloc_entry();
    he = scratch ? NULL : e;   /* hive-owned slot to release on failure paths */
    if (!e) goto done;
    /* GLOBAL monotonic gen: per-slot counters collide across eviction compaction
     * (a tensor re-uploaded into a different slot can cold-hit a stale (id,gen) set
     * whose buffers were destroyed -- VUID-08114 at dispatch). */
    { const int hidx = he ? he->hive_idx : -1;
      memset(e, 0, sizeof *e);
      if (he) e->hive_idx = hidx; }
    e->gen = ++g_entry_gen;
    e->arena_chunk = -1; e->arena_off = 0; e->arena_need = 0;
    e->id = id; e->ty = ty; e->n_rows = n_rows; e->n_in = n_in; e->nblk = nblk;
    if (!scratch) e->lru_tick = ++g_lru_tick;
    e->bytes = wbytes + sbytes;
    e->pool = scratch ? 0 : pool;
    if (!scratch) { L_res_bytes += e->bytes; L_pool_bytes[pool] += e->bytes; }
    if (getenv("IN2_VK_EVICT") && !scratch) fprintf(stderr, "INSERT id=%lld ty=%d bytes=%zu res=%zu cache_n=%d\n",
        (long long) id, ty, e->bytes, L_res_bytes, L.cache_n);
    /* Heap can still exhaust despite budget accounting (KV/graph/arena live outside the entry
     * budget): on alloc failure, idle + evict coldest resident entries and retry (2026-12-09
     * long-prompt OOM: 27 failures then a loud crash; reserve-raise A/B cost 2.3 tok/s decode). */
    if (!entry_alloc_buffers(e, ty, wbytes, sbytes, pool, scratch)) { e = NULL; goto done; }

    const double _sf1 = vk_now(); if (_sfon) { extern double g_sf_alloc; extern long g_sf_n; g_sf_alloc += _sf1 - _sf0; ++g_sf_n; }
    VkDescriptorSetAllocateInfo dsa = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    dsa.descriptorPool = L.dp; dsa.descriptorSetCount = 1; dsa.pSetLayouts = &L.dsl;
    if (vkAllocateDescriptorSets(L.dev, &dsa, &e->ds) != VK_SUCCESS) {
        if (getenv("IN2_UNION_WHY")) fprintf(stderr, "UPFAIL descset ty=%d\n", ty);
        e = NULL; goto done; }
    write_set(e->ds, e->w, e->ws);
    const double _sf2 = vk_now(); if (_sfon) { extern double g_sf_ds; g_sf_ds += _sf2 - _sf1; }

sf_tail:;
    pthread_mutex_lock(&g_up_mtx);
    up_init_locked();
    if (!g_up_recording) {
        if (g_up_pend[g_up_cur]) up_drain_slot_locked(g_up_cur);   /* never reset a CB whose submission is still pending */
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        vkResetCommandBuffer(L.up_cb[g_up_cur], 0);
        vkBeginCommandBuffer(L.up_cb[g_up_cur], &bi);
        g_up_recording = 1;
        g_up_stage_lo[g_up_cur] = g_up_stage_n;
    }
    VkBufferCopy c1 = { 0, 0, (VkDeviceSize) wbytes };
    vkCmdCopyBuffer(L.up_cb[g_up_cur], sw, e->w, 1, &c1);
    VkBufferCopy c2 = { 0, 0, (VkDeviceSize) sbytes };
    vkCmdCopyBuffer(L.up_cb[g_up_cur], sws, e->ws, 1, &c2);
    double t0 = vk_now();
    if (async && !scratch) {
        /* Record-only: staging stays alive in the pending list until up_drain. */
        if (g_up_stage_n >= 512) { up_flush(); up_drain(); }
        e->uploading = g_up_gen[g_up_cur];
        g_up_stage[g_up_stage_n].sw = sw; g_up_stage[g_up_stage_n].swm = swm;
        g_up_stage[g_up_stage_n].sws = sws; g_up_stage[g_up_stage_n].wsm = swsm;
        ++g_up_stage_n;
        sw = sws = VK_NULL_HANDLE; swm = swsm = NULL;   /* ownership moved to the pending list */
        L.uploads++;
        /* hive_alloc_entry already counted this slot */
        pthread_mutex_unlock(&g_up_mtx);
        goto done;
    }
    up_flush_locked(); up_drain_locked();
    if (_sfon) { extern double g_sf_fin; g_sf_fin += vk_now() - _sf2; }
    pthread_mutex_unlock(&g_up_mtx);
    if (g_up_fault) { e = NULL; goto done; }   /* batch never landed: fail the entry (he freed at done) */
    L.upload_s += vk_now() - t0;
    if (getenv("IN2_VK_STATS"))
        fprintf(stderr, "VKUPLOAD id=%lld ty=%d %.1f MB in %.0f ms (%.2f GB/s)\n", (long long) id, ty, (double) (wbytes + sbytes) / 1e6,
                (vk_now() - t0) * 1e3, (double) (wbytes + sbytes) / (vk_now() - t0 + 1e-9) / 1e9);
    L.uploads++;
    /* hive_alloc_entry already counted this slot */

done:
    if (!e && he) {   /* failed upload: uncount bytes + destroy partials, then release the slot */
        if (!scratch) {
            const size_t b = wbytes + sbytes;
            L_res_bytes -= (b < L_res_bytes ? b : L_res_bytes);
            L_pool_bytes[pool] -= (b < L_pool_bytes[pool] ? b : L_pool_bytes[pool]);
            entry_release_buffers(he);
        }
        hive_free_entry(he);
    }
    stage_abort(sw, swm, sws, swsm, wbytes, sbytes);
    return e;
}

/* Pack one Q8_0 tensor and hand it to the card once. This is the whole DMA budget for a tensor's lifetime. */
static entry *cache_upload_ex_inner(int64_t id, const void *rows, int ty, int n_rows, int n_in, int nblk, entry *scratch, int pool, int async);
static entry *cache_upload_ex(int64_t id, const void *rows, int ty, int n_rows, int n_in, int nblk, entry *scratch, int pool) {
    pthread_mutex_lock(&g_cache_mtx);   /* stage_finish allocates from L.dpg and mutates L.cache: serialized for ALL upload paths */
    entry *e = cache_upload_ex_inner(id, rows, ty, n_rows, n_in, nblk, scratch, pool, 0);
    pthread_mutex_unlock(&g_cache_mtx);
    return e;
}
static entry *cache_upload_ex_inner(int64_t id, const void *rows, int ty, int n_rows, int n_in, int nblk, entry *scratch, int pool, int async) {
    const size_t wpr = (size_t) nblk * 8;                 /* words per row */
    const size_t wbytes = (size_t) n_rows * wpr * 4;
    const size_t sbytes = (size_t) n_rows * (size_t) nblk * 16;
    /* make room first (coldest-out), then repack straight into the mapped staging buffers.
     * Streaming (scratch != NULL) skips residency entirely: no eviction, no insertion. */
    if (!scratch && !evict_make_room(wbytes + sbytes, pool)) return NULL;
   /* per block: [a0,b0,a1,b1] */

    VkBuffer sw = VK_NULL_HANDLE, sws = VK_NULL_HANDLE;
    VkDeviceMemory swm = VK_NULL_HANDLE, swsm = VK_NULL_HANDLE;
    void *swmap = NULL, *swsmap = NULL;
    if (!stage_begin(wbytes, sbytes, &sw, &swm, &swmap, &sws, &swsm, &swsmap)) return NULL;
    int32_t *pw = swmap;
    float *ps = swsmap;
    entry *e = NULL;
    if (ty == 23) {
        /* IQ4_XS: 256 weights per 136-byte block. Dequantise once to f32 with the tree's own decoder, then re-quantise
         * to the 32-element int8 blocks this kernel reads. The second quantisation is far finer (8.5 bpw against 4.25),
         * so the error it adds is small next to the IQ4_XS error already in the model -- and it is measured against the
         * engine's own logits gate, not asserted. */
        if (!dequantize_iq4_xs_row) goto done;
        {
            const unsigned char *base = rows;
            const int rb23 = (n_in / gguf_block_elems(GGML_TYPE_IQ4_XS)) * gguf_block_bytes(GGML_TYPE_IQ4_XS);
            /* Rows are independent and write disjoint slices; the old serial loop made the first head call cost
             * ~1 s of dequant+requant on one core (measured: DN+VK_HEAD was 1.0 s SLOWER than DN-only despite
             * removing 1.0 s of CPU head matvec). Per-thread scratch, same pattern as the IQ repack. */
            #pragma omp parallel if (n_rows > 512)
            {
            float tmp[n_in];   /* per-thread scratch (n_in <= VK_LANE_MAX_IN); no allocation failure path */
            #pragma omp for schedule(static)
            for (int r = 0; r < n_rows; ++r) {
                dequantize_iq4_xs_row(base + (size_t) r * (size_t) rb23, tmp, (long long) n_in);
                int32_t *dstw = pw + (size_t) r * wpr;
                float *dstsc = ps + (size_t) r * (size_t) nblk * 4;   /* four floats per block: [a0,b0,a1,b1] */
                for (int b = 0; b < nblk; ++b) {
                    const float *t32 = tmp + (size_t) b * 32;
                    float amax = 1e-9f;
                    for (int i = 0; i < 32; ++i) { float v = fabsf(t32[i]); if (v > amax) amax = v; }
                    const float sc = amax / 127.0f;
                    dstsc[b * 4 + 0] = sc; dstsc[b * 4 + 1] = 0.0f;
                    dstsc[b * 4 + 2] = sc; dstsc[b * 4 + 3] = 0.0f;
                    const float inv = 127.0f / amax;
                    for (int w = 0; w < 8; ++w) {
                        int32_t word = 0;
                        for (int k = 0; k < 4; ++k) {
                            int v = (int) lrintf(t32[w * 4 + k] * inv);
                            if (v > 127) v = 127;
                            if (v < -127) v = -127;
                            word |= (int32_t) ((uint32_t) (uint8_t) (int8_t) v << (8 * k));
                        }
                        dstw[(size_t) b * 8 + (size_t) w] = word;
                    }
                }
            }
            }
        }
    } else if (ty == 18) {
        /* IQ4_XS: 256 weights per 136-byte block. Dequantise once to f32 with the tree's own decoder, then re-quantise
         * to the 32-element int8 blocks this kernel reads. The second quantisation is far finer (8.5 bpw against 4.25),
         * so the error it adds is small next to the IQ4_XS error already in the model -- and it is measured against the
         * engine's own logits gate, not asserted. */
        if (!dequantize_iq3_xxs_row) goto done;
        {
            const unsigned char *base = rows;
            const int rb18 = (n_in / gguf_block_elems(GGML_TYPE_IQ3_XXS)) * gguf_block_bytes(GGML_TYPE_IQ3_XXS);
            /* Rows are independent and write disjoint slices; the old serial loop made the first head call cost
             * ~1 s of dequant+requant on one core (measured: DN+VK_HEAD was 1.0 s SLOWER than DN-only despite
             * removing 1.0 s of CPU head matvec). Per-thread scratch, same pattern as the IQ repack. */
            #pragma omp parallel if (n_rows > 512)
            {
            float tmp[n_in];   /* per-thread scratch (n_in <= VK_LANE_MAX_IN); no allocation failure path */
            #pragma omp for schedule(static)
            for (int r = 0; r < n_rows; ++r) {
                dequantize_iq3_xxs_row(base + (size_t) r * (size_t) rb18, tmp, (long long) n_in);
                int32_t *dstw = pw + (size_t) r * wpr;
                float *dstsc = ps + (size_t) r * (size_t) nblk * 4;   /* four floats per block: [a0,b0,a1,b1] */
                for (int b = 0; b < nblk; ++b) {
                    const float *t32 = tmp + (size_t) b * 32;
                    float amax = 1e-9f;
                    for (int i = 0; i < 32; ++i) { float v = fabsf(t32[i]); if (v > amax) amax = v; }
                    const float sc = amax / 127.0f;
                    dstsc[b * 4 + 0] = sc; dstsc[b * 4 + 1] = 0.0f;
                    dstsc[b * 4 + 2] = sc; dstsc[b * 4 + 3] = 0.0f;
                    const float inv = 127.0f / amax;
                    for (int w = 0; w < 8; ++w) {
                        int32_t word = 0;
                        for (int k = 0; k < 4; ++k) {
                            int v = (int) lrintf(t32[w * 4 + k] * inv);
                            if (v > 127) v = 127;
                            if (v < -127) v = -127;
                            word |= (int32_t) ((uint32_t) (uint8_t) (int8_t) v << (8 * k));
                        }
                        dstw[(size_t) b * 8 + (size_t) w] = word;
                    }
                }
            }
            }
        }
    } else if (ty == 30) {
        /* BF16 (sink tensors): widen to f32, requantise to the int8 blocks this kernel reads (ty23 pattern).
         * Previously ty30 fell into the Q8_0-layout else branch below and produced a garbage entry. */
        {
            const unsigned short *base = (const unsigned short *) rows;
            #pragma omp parallel if (n_rows > 512)
            {
            float tmp[n_in];
            #pragma omp for schedule(static)
            for (int r = 0; r < n_rows; ++r) {
                const unsigned short *row = base + (size_t) r * n_in;
                for (int i = 0; i < n_in; ++i) { uint32_t u = (uint32_t) row[i] << 16; memcpy(&tmp[i], &u, 4); }
                int32_t *dstw = pw + (size_t) r * wpr;
                float *dstsc = ps + (size_t) r * (size_t) nblk * 4;
                for (int b = 0; b < nblk; ++b) {
                    const float *t32 = tmp + (size_t) b * 32;
                    float amax = 1e-9f;
                    for (int i = 0; i < 32; ++i) { float v = fabsf(t32[i]); if (v > amax) amax = v; }
                    const float sc = amax / 127.0f;
                    dstsc[b * 4 + 0] = sc; dstsc[b * 4 + 1] = 0.0f;
                    dstsc[b * 4 + 2] = sc; dstsc[b * 4 + 3] = 0.0f;
                    const float inv = 127.0f / amax;
                    for (int w = 0; w < 8; ++w) {
                        int32_t word = 0;
                        for (int k = 0; k < 4; ++k) {
                            int v = (int) lrintf(t32[w * 4 + k] * inv);
                            if (v > 127) v = 127;
                            if (v < -127) v = -127;
                            word |= (int32_t) ((uint32_t) (uint8_t) (int8_t) v << (8 * k));
                        }
                        dstw[(size_t) b * 8 + (size_t) w] = word;
                    }
                }
            }
            }
        }
    } else if (ty == 12 || ty == 13 || ty == 14) {
        /* Q4_K / Q5_K / Q6_K: affine int8 via src/wubu_k_repack.c, whose layouts were checked against the engine's own
         * K-quant dot at rel 4.0e-7 / 2.0e-6 / 1.8e-7 (IN2_KPARITY) before any of this was wired. */
        const unsigned char *base = rows;
        const int bb = gguf_block_bytes(ty);   /* Q4_K/Q5_K/Q6_K bytes belong to gguf_reader.c, not to a ladder here */
        const long rb = (long) (n_in / gguf_block_elems(ty)) * bb;
        /* Rows independent, disjoint writes: parallel with per-thread VLA scratch (the serial loop charged the
         * first call full price; same defect class as the ty23 repack above). */
        int fail23 = 0;
        #pragma omp parallel if (n_rows > 512)
        {
        int8_t qrow[n_in];
        float abrow[nblk * 4];
        #pragma omp for schedule(static)
        for (int r = 0; r < n_rows; ++r) {
            if (!wubu_k_repack(base + (size_t) r * (size_t) rb, ty, n_in, qrow, abrow)) {
                #pragma omp atomic write
                fail23 = 1;
                continue;
            }
            memcpy(pw + (size_t) r * wpr, qrow, (size_t) n_in);
            memcpy(ps + (size_t) r * (size_t) nblk * 4, abrow, (size_t) nblk * 4 * sizeof(float));
        }
        }
        if (fail23) goto done;
    } else if (ty == GGML_TYPE_Q8_0) {
        const unsigned char *base = rows;
        const int rb = (n_in / gguf_block_elems(GGML_TYPE_Q8_0)) * gguf_block_bytes(GGML_TYPE_Q8_0);
        const int blk8 = gguf_block_bytes(GGML_TYPE_Q8_0);
        /* Packing is byte-identical to the engine's block layout but must not cost a byte loop: the first version
         * assembled each 4-byte word from four int8 loads and paid ~1.5 s for the 85 dense tensors (476 MB), which
         * landed inside the kv phase timer on the first token. A Q8_0 block is [f16][32 int8], i.e. exactly eight
         * 32-bit words after the scale, so the payload is eight dword copies and the scale is one f16 widening. */
        #pragma omp parallel for schedule(static) if (n_rows > 512)
        for (int r = 0; r < n_rows; ++r) {
            const unsigned char *row = base + (size_t) r * (size_t) rb;
            int32_t *dstw = pw + (size_t) r * wpr;
            float *dstsc = ps + (size_t) r * (size_t) nblk * 4;   /* four floats per block: [a0,b0,a1,b1] */
            for (int b = 0; b < nblk; ++b) {
                const unsigned char *blk = row + (size_t) b * (size_t) blk8;
                uint16_t h; memcpy(&h, blk, 2);
                const float dsc = vk_f16(h);
                dstsc[b * 4 + 0] = dsc; dstsc[b * 4 + 1] = 0.0f;    /* offset is 0: a pure scale */
                dstsc[b * 4 + 2] = dsc; dstsc[b * 4 + 3] = 0.0f;
                memcpy(dstw + (size_t) b * 8, blk + 2, 32);
            }
        }
    } else {
        fprintf(stderr, "CACHEUPLOAD-DECLINE: no requantise branch for ty=%d (%d x %d) -- decline, never garbage-pack\n", ty, n_rows, n_in);
        goto done;
    }
    e = stage_finish(id, ty, n_rows, n_in, nblk, sw, swm, sws, swsm, wbytes, sbytes, scratch, pool, async, NULL);
    return e;

done:
    stage_abort(sw, swm, sws, swsm, wbytes, sbytes);
    return NULL;
}

static entry *cache_upload(int64_t id, const void *rows, int ty, int n_rows, int n_in, int nblk) {
    return cache_upload_ex(id, rows, ty, n_rows, n_in, nblk, NULL, pool_of_ty(ty));
}

/* Six-binding descriptor set write: the Q8 set plus the expert row bases. */
/* Same six-binding layout as the group set, except binding 2 is the f32 activation (Q2_0's kernel reads floats, not the
 * q8_K ints the IQ kernels read) and binding 3 is a dummy: the shader has no per-32 scales. Declaring all six and
 * pointing the unused one at an existing buffer lets the SAME descriptor set layout and pipeline layout be reused. */
static void write_set_q(VkDescriptorSet ds, VkBuffer w, VkBuffer ws) {
    VkDescriptorBufferInfo dbi[6] = {
        { w, 0, VK_WHOLE_SIZE }, { ws, 0, VK_WHOLE_SIZE },
        { L.dxq, 0, VK_WHOLE_SIZE }, { L.acts, 0, VK_WHOLE_SIZE }, { L.out, 0, VK_WHOLE_SIZE },
        { L.expo, (VkDeviceSize) VK_LANE_MAX_ENTRIES * 4, VK_WHOLE_SIZE }   /* the down lane's own table */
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

static void write_set_g(VkDescriptorSet ds, VkBuffer w, VkBuffer ws) {
    VkDescriptorBufferInfo dbi[6] = {
        { w, 0, VK_WHOLE_SIZE }, { ws, 0, VK_WHOLE_SIZE },
        { L.dact, 0, VK_WHOLE_SIZE }, { L.dacts, 0, VK_WHOLE_SIZE }, { L.out, 0, VK_WHOLE_SIZE },
        { L.expo, 0, VK_WHOLE_SIZE }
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

/* write_set_g twin with the STAGED dxq activation buffer at binding 2 (iq2_gemm_m stages
 * per-expert position tiles into L.dxq; L.dact is sized for the union's int8/f32 staging). */
static void write_set_g_dxq(VkDescriptorSet ds, VkBuffer w, VkBuffer ws) {
    VkDescriptorBufferInfo dbi[6] = {
        { w, 0, VK_WHOLE_SIZE }, { ws, 0, VK_WHOLE_SIZE },
        { L.dxq, 0, VK_WHOLE_SIZE }, { L.dacts, 0, VK_WHOLE_SIZE }, { L.out, 0, VK_WHOLE_SIZE },
        { L.expo, 0, VK_WHOLE_SIZE }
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

static long g_pipe_creates, g_pipe_fails, g_spv_fails;
static VkPipeline pipe_for(int slot) {
    if (L.pipeg[slot] != VK_NULL_HANDLE) return L.pipeg[slot];
    __atomic_fetch_add(&g_pipe_creates, 1, __ATOMIC_RELAXED);
    VkShaderModule sh = load_spv(iq_spv_a32(slot));
    if (getenv("IN2_SPV_DBG")) fprintf(stderr, "SPVLOAD single slot=%d path=%s\n", slot, iq_spv_a32(slot));
    if (sh == VK_NULL_HANDLE) { __atomic_fetch_add(&g_spv_fails, 1, __ATOMIC_RELAXED); return VK_NULL_HANDLE; }
    VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = sh; cpi.stage.pName = "main";
    cpi.layout = L.plg;
    if (vkCreateComputePipelines(L.dev, VK_NULL_HANDLE, 1, &cpi, NULL, &L.pipeg[slot]) != VK_SUCCESS) {
        __atomic_fetch_add(&g_pipe_fails, 1, __ATOMIC_RELAXED);
        L.pipeg[slot] = VK_NULL_HANDLE;
    }
    vkDestroyShaderModule(L.dev, sh, NULL);
    return L.pipeg[slot];
}

/* ---- tiled GEMM pipeline: shaders/q8_gemm_tiled.comp, same descriptor layout as L.pipe ---- */
static VkPipeline g_pipe_tiled;
static VkPipeline pipe_tiled(void) {
    if (g_pipe_tiled != VK_NULL_HANDLE) return g_pipe_tiled;
    VkShaderModule sh = load_spv("shaders/q8_gemm_tiled.spv");
    if (sh == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = sh; cpi.stage.pName = "main";
    cpi.layout = L.pl;
    if (vkCreateComputePipelines(L.dev, VK_NULL_HANDLE, 1, &cpi, NULL, &g_pipe_tiled) != VK_SUCCESS)
        g_pipe_tiled = VK_NULL_HANDLE;
    vkDestroyShaderModule(L.dev, sh, NULL);
    return g_pipe_tiled;
}

/* Upload one expert tensor as the file's own blocks: payload words plus one f32 d per 256-weight block. Nothing is
 * dequantised and nothing is re-quantised, so the card reads 3 % more bytes than the file and not 4x. */
/* Repack gguf rows into staging layout (extracted verbatim from cache_upload_iq_inner
 * 2026-12-09 so the async-pack worker shares it). */
static void iq_pack_into(int ty, const unsigned char *base, int n_rows, int nb256, int W, int dstride, int BB, size_t rb, int32_t *pw, float *ps, int nth) {
    #pragma omp parallel for schedule(static) if (n_rows > 512) num_threads(nth)
    for (int r = 0; r < n_rows; ++r) {
        const unsigned char *row = base + (size_t) r * rb;
        int32_t *dstw = pw + (size_t) r * (size_t) nb256 * (size_t) W;
        float *dstsc = ps + (size_t) r * (size_t) nb256 * (size_t) dstride;
        for (int b = 0; b < nb256; ++b) {
            const unsigned char *blk = row + (size_t) b * (size_t) BB;
            if (ty == 40) {
                for (int s = 0; s < 4; ++s) dstsc[(size_t) b * 4 + s] = ue4m3_to_f32(blk[s]);
                memcpy(dstw + (size_t) b * (size_t) W, blk + 4, (size_t) (W * 4));   /* 32 code bytes */
                continue;
            }
            if (ty == 23) {
                /* IQ4_XS: precompute dl[8] per block here, once per tensor (the shader reads
                 * qs nibbles x kvalues x dl -- mirrors dequantize_iq4_xs_row exactly). */
                uint16_t h23; memcpy(&h23, blk, 2);
                uint16_t sh23; memcpy(&sh23, blk + 2, 2);
                const float d23 = vk_f16(h23);
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = ((blk[4 + ib/2] >> 4*(ib%2)) & 0xf) | (((sh23 >> 2*ib) & 3) << 4);
                    dstsc[(size_t) b * 8 + ib] = d23 * (float) (ls - 32);
                }
                memcpy(dstw + (size_t) b * (size_t) W, blk + 8, (size_t) (W * 4));   /* qs[128] */
                continue;
            }
            uint16_t h; memcpy(&h, blk, 2);
            dstsc[(size_t) b * (size_t) dstride] = vk_f16(h);
            if (dstride == 3) {
                memcpy(&dstsc[(size_t) b * 3 + 1], blk + gguf_block_bytes(GGML_TYPE_IQ2_XS) - 8, 4);   /* scales[0..3], bit pattern kept */
                memcpy(&dstsc[(size_t) b * 3 + 2], blk + gguf_block_bytes(GGML_TYPE_IQ2_XS) - 4, 4);   /* scales[4..7] */
            }
            memcpy(dstw + (size_t) b * (size_t) W, blk + 2, (size_t) (W * 4));   /* 64, 64, 80 or 48 bytes */
        }
    }
}
static entry *cache_upload_iq_inner(int64_t id, const void *rows, int ty, int n_rows, int n_in, int async);
static entry *cache_upload_iq_async(int64_t id, const void *rows, int ty, int n_rows, int n_in, int async) {
    /* No lock here: the pack (the expensive part) runs unlocked inside the inner;
     * only evict-check and stage_finish take g_cache_mtx (see cache_upload_iq_inner). */
    return cache_upload_iq_inner(id, rows, ty, n_rows, n_in, async);
}
static entry *cache_upload_iq(int64_t id, const void *rows, int ty, int n_rows, int n_in) {
    /* Async batch (2026-12-09): sync path flushed+drained after EVERY slab (pack/DMA serialized
     * inside the visit). Async enqueues the copy; flush at 512 staging slots or drain-on-touch
     * (cache_get_pinned) -- GPU-side readers are queue-ordered behind the copies anyway.
     * Escape: IN2_SYNC_UP=1 restores per-upload drain. */
    return cache_upload_iq_async(id, rows, ty, n_rows, n_in, getenv("IN2_ASYNC_UP") ? 1 : 0);   /* async measured SLOWER (see GAP) -- opt-in only */
}
/* Prefetch worker: pack+record off the calling thread (the pack is ~75ms/tensor of CPU work --
 * measured 2026-12-07: on-thread prefetch lost 43s vs 6.5s split-only). One process-lifetime
 * detached thread drains a 64-deep ring; rows pointers are mmap-stable. Drops when full. */
typedef struct { int64_t id; const void *rows; int ty, n_rows, n_in; } pf_job_t;
static pf_job_t g_pfq[256];
static int g_pf_head, g_pf_tail, g_pf_count, g_pf_started;
static pthread_mutex_t g_pf_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_pf_cv = PTHREAD_COND_INITIALIZER;
static void *pf_worker(void *arg)
{
    (void) arg;
    for (;;) {
        pthread_mutex_lock(&g_pf_mtx);
        while (!g_pf_count) pthread_cond_wait(&g_pf_cv, &g_pf_mtx);
        pf_job_t job = g_pfq[g_pf_head];
        g_pf_head = (g_pf_head + 1) & 255; --g_pf_count;
        pthread_mutex_unlock(&g_pf_mtx);
        cache_upload_iq_async(job.id, job.rows, job.ty, job.n_rows, job.n_in, 1);
    }
    return NULL;
}
static int prefetch_enqueue(int64_t id, const void *rows, int ty, int n_rows, int n_in)
{
    pthread_mutex_lock(&g_pf_mtx);
    if (!g_pf_started) {
        pthread_t th; pthread_attr_t at;
        pthread_attr_init(&at); pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
        const char *nte = getenv("IN2_PF_THREADS"); const int nw = nte ? atoi(nte) : 1;
        int started = 0;
        for (int i2 = 0; i2 < nw; ++i2) { if (pthread_create(&th, &at, pf_worker, NULL) == 0) ++started; }
        pthread_attr_destroy(&at);
        if (!started) { pthread_mutex_unlock(&g_pf_mtx); return 0; }
        g_pf_started = 1;
    }
    if (g_pf_count >= 256) { pthread_mutex_unlock(&g_pf_mtx); return 0; }
    g_pfq[g_pf_tail].id = id; g_pfq[g_pf_tail].rows = rows; g_pfq[g_pf_tail].ty = ty;
    g_pfq[g_pf_tail].n_rows = n_rows; g_pfq[g_pf_tail].n_in = n_in;
    g_pf_tail = (g_pf_tail + 1) & 255; ++g_pf_count;
    pthread_cond_signal(&g_pf_cv);
    pthread_mutex_unlock(&g_pf_mtx);
    return 1;
}
/* Prefetch (MFlashKV pattern): record the DMA now, drain at first use. 1 = resident-or-recording. */
int wubu_vk_iq_prefetch(int64_t id, const void *rows, int ty, int n_rows, int n_in)
{
    pthread_mutex_lock(&g_cache_mtx);
    entry *hit = cache_get_inner(id);
    if (!hit) {
        /* Headroom gate (measured 2026-12-07): unconditional prefetch insertions cycle-evict under
         * the 7523MB budget (working set ~8.9GB) -- 17 re-packs/token erased the overlap win.
         * Prefetch only when it costs no eviction: conservative 3x file-size estimate. */
        const size_t need = (size_t) n_rows * (size_t) gguf_raw_size(ty, n_in) * 3u;
        if (!getenv("IN2_PF_FORCE") && (L.cache_n >= WUBU_VK_HIVE_MAX - 4 || L_pool_bytes[0] + need > pool_budget(0)
            || L_res_bytes + need > cache_budget())) {
            pthread_mutex_unlock(&g_cache_mtx);
            return 0;
        }
    }
    pthread_mutex_unlock(&g_cache_mtx);
    if (hit) return 1;
    return prefetch_enqueue(id, rows, ty, n_rows, n_in);
}
/* Async-pack worker (2026-12-09): first-touch gather slab packs (~121us) run here while the
 * visit thread does dn pins (preA window). Entry is reserved+visible (uploading=-1); this worker
 * packs into staging, records the DMA (stage_finish reserved mode), then signals pk_state=1.
 * cache_get_pinned waits pk_state, then the normal uploading/drain machinery takes over. */
static void pk_fail_entry(entry *e) {
    pthread_mutex_lock(&g_cache_mtx);
    entry_release_buffers(e);
    if (e->ds)  vkFreeDescriptorSets(L.dev, L.dp, 1, &e->ds);
    if (e->dsg) vkFreeDescriptorSets(L.dev, L.dpg, 1, &e->dsg);
    L_res_bytes -= (e->bytes < L_res_bytes ? e->bytes : L_res_bytes);
    if (e->pool >= 0 && e->pool < 3) L_pool_bytes[e->pool] -= (e->bytes < L_pool_bytes[e->pool] ? e->bytes : L_pool_bytes[e->pool]);
    hive_free_entry(e);
    pthread_mutex_unlock(&g_cache_mtx);
}
typedef struct { entry *e; const void *rows; int ty, n_rows, n_in; } pk_job_t;
static pk_job_t g_pkq[256];
static int g_pk_head, g_pk_tail, g_pk_count, g_pk_started;
static pthread_mutex_t g_pk_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_pk_cv = PTHREAD_COND_INITIALIZER;
static void *pk_worker(void *arg)
{
    (void) arg;
    for (;;) {
        pthread_mutex_lock(&g_pk_mtx);
        while (!g_pk_count) pthread_cond_wait(&g_pk_cv, &g_pk_mtx);
        pk_job_t job = g_pkq[g_pk_head];
        g_pk_head = (g_pk_head + 1) & 255; --g_pk_count;
        pthread_mutex_unlock(&g_pk_mtx);
        entry *e = job.e;
        int ok = 0;
        const int slot = iq_slot(job.ty);
        VkBuffer sw = VK_NULL_HANDLE, sws = VK_NULL_HANDLE;
        VkDeviceMemory swm = VK_NULL_HANDLE, swsm = VK_NULL_HANDLE;
        void *swmap = NULL, *swsmap = NULL;
        size_t wbytes = 0, sbytes = 0; int nb256 = 0;
        if (slot >= 0) {
            const int W = IQ_WORDS(slot), BB = IQ_BLK(slot);
            nb256 = job.n_in / IQ_ELEMS(slot);
            const int dstride = (job.ty == 17) ? 3 : (job.ty == 40 ? 4 : (job.ty == 23 ? 8 : 1));
            wbytes = (size_t) job.n_rows * (size_t) nb256 * (size_t) W * 4;
            sbytes = (size_t) job.n_rows * (size_t) nb256 * (size_t) dstride * 4;
            if (stage_begin(wbytes, sbytes, &sw, &swm, &swmap, &sws, &swsm, &swsmap)) {
                iq_pack_into(job.ty, (const unsigned char *) job.rows, job.n_rows, nb256, W, dstride, BB, (size_t) nb256 * (size_t) BB, swmap, swsmap, 1); /* serial: overlap beats team contention */
                ok = stage_finish(e->id, job.ty, job.n_rows, job.n_in, nb256, sw, swm, sws, swsm, wbytes, sbytes, NULL, e->pool, 1, e) != NULL;
            }
        }
        pthread_mutex_lock(&e->pk_mtx);
        e->pk_state = ok ? 1 : 2;
        pthread_cond_broadcast(&e->pk_cv);
        pthread_mutex_unlock(&e->pk_mtx);
        if (!ok) pk_fail_entry(e);
    }
    return NULL;
}
static int pk_enqueue(entry *e, const void *rows, int ty, int n_rows, int n_in)
{
    pthread_mutex_lock(&g_pk_mtx);
    if (!g_pk_started) {
        pthread_t th; pthread_attr_t at;
        pthread_attr_init(&at); pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
        int started = 0;
        for (int i2 = 0; i2 < 2; ++i2) { if (pthread_create(&th, &at, pk_worker, NULL) == 0) ++started; }
        pthread_attr_destroy(&at);
        if (!started) { pthread_mutex_unlock(&g_pk_mtx); return 0; }
        g_pk_started = 1;
    }
    if (g_pk_count >= 256) { pthread_mutex_unlock(&g_pk_mtx); return 0; }
    g_pkq[g_pk_tail].e = e; g_pkq[g_pk_tail].rows = rows; g_pkq[g_pk_tail].ty = ty;
    g_pkq[g_pk_tail].n_rows = n_rows; g_pkq[g_pk_tail].n_in = n_in;
    g_pk_tail = (g_pk_tail + 1) & 255; ++g_pk_count;
    pthread_cond_signal(&g_pk_cv);
    pthread_mutex_unlock(&g_pk_mtx);
    return 1;
}
/* Promise one gather slab: reserve now, pack on the worker. Best-effort -- any miss here just
 * leaves the synchronous path in iq_begin_inner to handle it. Caller need not hold any lock. */
static void iq_gather_promise(int64_t sid, const void *rows_ex, int ty, int n_rows_ex, int n_in)
{
    const int slot = iq_slot(ty);
    if (slot < 0 || !rows_ex) return;
    const int nb256 = n_in / IQ_ELEMS(slot);
    const int dstride = (ty == 17) ? 3 : (ty == 40 ? 4 : (ty == 23 ? 8 : 1));
    const size_t wbytes = (size_t) n_rows_ex * (size_t) nb256 * (size_t) IQ_WORDS(slot) * 4u;
    const size_t sbytes = (size_t) n_rows_ex * (size_t) nb256 * (size_t) dstride * 4u;
    pthread_mutex_lock(&g_cache_mtx);
    if (cache_get_inner(sid)) { pthread_mutex_unlock(&g_cache_mtx); return; }
    if (!evict_make_room(wbytes + sbytes, pool_of_ty(ty))) { pthread_mutex_unlock(&g_cache_mtx); return; }
    entry *e = stage_reserve(sid, ty, n_rows_ex, n_in, nb256, wbytes, sbytes, pool_of_ty(ty));
    pthread_mutex_unlock(&g_cache_mtx);
    if (!e) return;
    if (!pk_enqueue(e, rows_ex, ty, n_rows_ex, n_in)) {
        pthread_mutex_lock(&e->pk_mtx); e->pk_state = 2; pthread_cond_broadcast(&e->pk_cv); pthread_mutex_unlock(&e->pk_mtx);
        pk_fail_entry(e);
    }
}

static entry *cache_upload_iq_inner(int64_t id, const void *rows, int ty, int n_rows, int n_in, int async) {
    const double _ut0 = vk_now(); double _ut1 = _ut0, _ut3 = _ut0; /* UPTIME segments (IN2_UP_TIME) */
    const int slot = iq_slot(ty);
    if (slot < 0) return NULL;
    const int W = IQ_WORDS(slot), BB = IQ_BLK(slot), nb256 = n_in / IQ_ELEMS(slot);
    /* IQ2_XS keeps its 8 sub-scale bytes out of the payload (they do not divide into 32-bit words evenly with qs), so
     * its kernel reads three float slots per block -- d, then the two words through floatBitsToUint. Every other format
     * carries its scales inside the payload and needs one. */
    /* NVFP4: the four UE4M3 scales are converted to f32 HERE, once per tensor, so the shader holds no E4M3 decode (and
     * the subnormal branch that broke the first nvfp4 kernel cannot bite). Payload is the 32 code bytes, scales separate. */
    const int dstride = (ty == 17) ? 3 : (ty == 40 ? 4 : (ty == 23 ? 8 : 1));   /* ty23: dl per 32-group, precomputed host-side */
    const size_t wbytes = (size_t) n_rows * (size_t) nb256 * (size_t) W * 4;
    const size_t sbytes = (size_t) n_rows * (size_t) nb256 * (size_t) dstride * 4;
    /* Lock segment 1: hit-check + room. The pack below runs UNLOCKED (71ms-class CPU work must not
     * stall every other thread's cache_get_pinned); race losers discard their staging at segment 2. */
    pthread_mutex_lock(&g_cache_mtx);
    {   entry *hit = cache_get_inner(id);
        if (hit) { hit->lru_tick = ++g_lru_tick; pthread_mutex_unlock(&g_cache_mtx); return hit; } }
    if (!evict_make_room(wbytes + sbytes, pool_of_ty(ty))) { pthread_mutex_unlock(&g_cache_mtx); return NULL; } /* pool 2 for ty42 slabs when enabled (2026-12-09) */
    _ut1 = vk_now();
    pthread_mutex_unlock(&g_cache_mtx);
    VkBuffer sw = VK_NULL_HANDLE, sws = VK_NULL_HANDLE;
    VkDeviceMemory swm = VK_NULL_HANDLE, swsm = VK_NULL_HANDLE;
    void *swmap = NULL, *swsmap = NULL;
    if (!stage_begin(wbytes, sbytes, &sw, &swm, &swmap, &sws, &swsm, &swsmap)) return NULL;
    const double _ut2 = vk_now();
    int32_t *pw = swmap;   /* repack writes straight into staging: no malloc, no extra memcpy pass */
    float *ps = swsmap;
    const unsigned char *base = rows;
    const size_t rb = (size_t) nb256 * (size_t) BB;
    /* This loop is 1.3 M block headers on a gate_up tensor -- 71 ms of a 79 ms upload, single threaded, and it is OUTSIDE
     * every timer in this file because iq_upload_s wraps stage_finish alone. Rows are independent and write disjoint slices, so
     * it parallelises exactly. A MoE layer repacks all 256 experts to run 8 of them; the parallel form is what keeps that
     * affordable until the repack itself moves to the card. */
    iq_pack_into(ty, base, n_rows, nb256, W, dstride, BB, rb, pw, ps, omp_get_max_threads());
    if (getenv("IN2_UP_DBG") && ty == 40) { static int _u; if (_u < 2) { ++_u;
        fprintf(stderr, "UP40 slot=%d W=%d BB=%d nbblk=%d dstride=%d pw0=%08x pw1=%08x ps0=%g ps1=%g ps2=%g ps3=%g\n",
                slot, W, BB, nb256, dstride, (unsigned) pw[0], (unsigned) pw[1],
                (double) ps[0], (double) ps[1], (double) ps[2], (double) ps[3]); } }
    _ut3 = vk_now();
    /* Lock segment 2: re-check (a racing thread may have uploaded this id while we packed),
     * then finish under the lock exactly as before. */
    pthread_mutex_lock(&g_cache_mtx);
    {   entry *hit = cache_get_inner(id);
        if (hit) {
            hit->lru_tick = ++g_lru_tick;
            pthread_mutex_unlock(&g_cache_mtx);
            stage_abort(sw, swm, sws, swsm, wbytes, sbytes);
            return hit;
        } }
    if (getenv("IN2_CHAIN_SLAB_DBG") && ty == 42) fprintf(stderr, "PACKDBG id=%lld rows=%d pw0=%08x pw1=%08x ps0=%g\n", (long long) id, n_rows, (unsigned) pw[0], (unsigned) pw[1], (double) ps[0]);
    const double up0 = vk_now();
    entry *e = stage_finish(id, ty, n_rows, n_in, nb256, sw, swm, sws, swsm, wbytes, sbytes, NULL, pool_of_ty(ty), async, NULL);
    if (id & (1LL << 40)) { const double _ut4 = vk_now(); g_gup_ev += _ut1 - _ut0; g_gup_st += _ut2 - _ut1; g_gup_pk += _ut3 - _ut2; g_gup_fn += _ut4 - _ut3; ++g_gup_n; }   /* iq uploads: ty42 slabs -> pool 2 when WUBU_VK_SLAB_MB set */
    if (getenv("IN2_UP_TIME") && ty == 42) { static double a_ev, a_st, a_pk, a_fn; static int n_; ++n_;
        a_ev += _ut1 - _ut0; a_st += _ut2 - _ut1; a_pk += _ut3 - _ut2; a_fn += vk_now() - _ut3;
        fprintf(stderr, "UPTIME %d evict=%.3f stage=%.3f pack=%.3f finish=%.3f ms\n", n_, a_ev/n_*1e3, a_st/n_*1e3, a_pk/n_*1e3, a_fn/n_*1e3); }
    L.iq_upload_s += vk_now() - up0;
    if (!e) { pthread_mutex_unlock(&g_cache_mtx); return NULL; }
    e->nb256 = nb256;
    VkDescriptorSetAllocateInfo dsa = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    dsa.descriptorPool = L.dpg; dsa.descriptorSetCount = 1; dsa.pSetLayouts = &L.dslg;
    if (vkAllocateDescriptorSets(L.dev, &dsa, &e->dsg) != VK_SUCCESS) { pthread_mutex_unlock(&g_cache_mtx); return NULL; }
    if (slot == 4) write_set_q(e->dsg, e->w, e->ws); else write_set_g(e->dsg, e->w, e->ws);
    L.iq_uploads++;
    pthread_mutex_unlock(&g_cache_mtx);
    return e;
}

/* The activation, quantised EXACTLY as quantize_row_q8_K does it: one scale per 256 values, taken from the signed value
 * with the largest magnitude, and therefore usually negative, with the integers correspondingly negated so the product
 * is unchanged. The kernels read one scale per 32-group, so all eight groups of a 256-block get the same d -- which
 * multiplies through to the same answer. Matching this matters: quantising per 32 instead moved the logits by about a
 * percent, which is invisible in a dot product and fatal to a token. */
/* Staging maps the quantisers write into. Thread-local so the iq path can stage into a per-thread
 * context (see iq_ctx below) while the shared-buffer paths point them at L.act/L.acts. Every staging
 * site sets both pointers before quantising; a stale value is a wrong-buffer write, so keep it explicit. */
static _Thread_local float *tl_act_map;
static _Thread_local float *tl_acts_map;

static void quant_act_at(const float *x, int nblk, int woff, int soff) {
    /* Block shapes asked of their owner: 32 = Q8_0's block, 256 = q8_K's super-block. */
    const int q8e = gguf_block_elems(GGML_TYPE_Q8_0);
    const int q8k = gguf_block_elems(GGML_TYPE_Q8_K);
    for (int b = 0; b < nblk; ++b) {
        const float *xb = x + (size_t) b * 32;
        float d = 0.0f;
        if (b % 8 == 0) {
            /* q8_K shares one scale per 256-element super-block, but n_in is not necessarily a multiple of 256 --
             * DFF is 1152 = 4.5 super-blocks, so the tail used to read 128 floats past the activation row (ASAN:
             * heap-buffer-overflow, quant_act_at). Read what exists, treat the rest as zero. */
            const int avail = ((nblk - b) * q8e < q8k) ? (nblk - b) * q8e : q8k;
            /* Groups that actually exist in this super-block: nblk is not always a multiple of 8 (DFF 1152 -> 36), and
             * writing the full 8 groups for the last, partial super-block wrote up to 4 blocks past act_map -- the
             * segfault that had twice been dismissed as driver flakiness, because it only faults when the overrun
             * crosses a page. The reads were clamped here for the same reason; the writes were not. */
            const int ng = ((nblk - b) < 8) ? (nblk - b) : 8;
            float amax = 0.0f, max_val = 0.0f;
            for (int j = 0; j < avail; ++j) {
                const float ax = fabsf(xb[j]);
                if (ax > amax) { amax = ax; max_val = xb[j]; }
            }
            if (amax != 0.0f) {
                const float iscale = -127.0f / max_val;
                for (int g = 0; g < ng; ++g) {
                    for (int w = 0; w < 8; ++w) {
                        int32_t word = 0;
                        for (int k = 0; k < 4; ++k) {
                            const int ei = g * 32 + w * 4 + k;
                            const float xv = (ei < avail) ? xb[ei] : 0.0f;
                            int v = (int) (iscale * xv + (xv >= 0 ? 0.5f : -0.5f));
                            if (v > 127) v = 127;
                            if (v < -128) v = -128;
                            word |= (int32_t) ((uint32_t) (uint8_t) (int8_t) v << (8 * k));
                        }
                        tl_act_map[(size_t) woff + (size_t) (b + g) * 8 + (size_t) w] = word;
                    }
                }
                d = (iscale != 0.0f) ? 1.0f / iscale : 0.0f;
            } else {
                for (int g = 0; g < ng; ++g)
                    for (int w = 0; w < 8; ++w) tl_act_map[(size_t) woff + (size_t) (b + g) * 8 + (size_t) w] = 0;
            }
            for (int g = 0; g < ng; ++g) tl_acts_map[soff + b + g] = d;
        }
    }
}
/* Q8_0 staging for the nvfp4 slot, mirroring quant_act_at's contract at a different quantisation:
 * the CPU oracle for ty40 (in2_matvec_quant) dots a Q8_0-quantised activation -- per-32 groups, f16
 * scale amax/127 -- while quant_act_at stages Q8_K (one signed scale per 256 super-block). Same int8
 * packing, different values: feeding the wrong one yields plausible numbers and flipped tokens
 * (wubu_iq2q8.h's own warning), which is exactly the DN lane's token-21 divergence. Ask the owner's
 * quantiser so the staged bytes match the oracle's by construction. */
static void quant_act_q80_at(const float *x, int ngroups, int woff, int soff) {
    in2_q8_0_blk *blk = (in2_q8_0_blk *) malloc(sizeof(in2_q8_0_blk) * (size_t) ngroups);
    if (!blk) {
        memset(tl_act_map + woff, 0, sizeof(int32_t) * (size_t) ngroups * 8);
        memset(tl_acts_map + soff, 0, sizeof(float) * (size_t) ngroups);
        return;
    }
    in2_q8_0_quantise(x, ngroups, blk);
    for (int g = 0; g < ngroups; ++g) {
        tl_acts_map[soff + g] = in2_f16_to_f32(blk[g].d);
        for (int w = 0; w < 8; ++w) {
            uint32_t word = 0;
            for (int k = 0; k < 4; ++k)
                word |= (uint32_t) (uint8_t) blk[g].qs[w * 4 + k] << (8 * k);
            tl_act_map[woff + g * 8 + w] = (int32_t) word;
        }
    }
    free(blk);
}

static void quant_act(const float *x, int nblk) { quant_act_at(x, nblk, 0, 0); }

/* F32-ACTIVATION MODE (IN2_GRP_A32), iq1s only. The kernel that carries the gate_up is the one lane still rounding its
 * activation to int8; this hands it the raw activation instead, the way the !iq group lane was already fixed ("stop
 * rounding, multiply the float"). The cost is 4 bytes per activation element instead of 1, which L.act already covers:
 * it is allocated VK_LANE_MAX_IN * 2 * VK_MULTI_MAX * sizeof(float). The block-scale buffer the int8 kernel uses is
 * simply left unwritten -- the f32 shader does not declare it. */
static int iq_a32_ty(int ty)
{
    /* DEFAULT ON. The f32 activation is the oracle-exact configuration: with all four gate_up types on it the gate passes
     * 15/15 and GRPPARITY sits at 2e-7, where the int8 lane sat at 1.2e-2 and failed from the fourth token. The int8 lane
     * is kept, not deleted, behind IN2_GRP_Q8 for measurement and for the bandwidth case on a GPU that cannot afford the
     * 4x activation traffic. */
    return getenv("IN2_GRP_Q8") == NULL
        && (ty == GGML_TYPE_IQ1_S || ty == GGML_TYPE_IQ2_XXS || ty == GGML_TYPE_IQ2_XS || ty == GGML_TYPE_IQ2_S
            || ty == GGML_TYPE_IQ3_XXS || ty == GGML_TYPE_IQ4_XS || ty == GGML_TYPE_NVFP4);   /* +NVFP4: f32 twin slot (parity-gated) */
}
static int iq_a32_slot(int slot)
{
    return slot == 9 || (getenv("IN2_GRP_Q8") == NULL && (slot == 3 || slot == 0 || slot == 1 || slot == 2 || slot == 8 || slot == 6));   /* 3=iq1s, 0=iq2, 1=iq2xs, 2=iq2s, 8=iq3xxs, 6=nvfp4, 9=iq4xs (f32 only) */
}
static const char *iq_spv_a32(int slot)
{
    if (!iq_a32_slot(slot)) return IQ_SPV(slot);
    if (slot == 8) return "shaders/iq3xxs_group_f32.spv";
    if (slot == 3) return "shaders/iq1s_group_f32.spv";
    if (slot == 0) return "shaders/iq2_group_f32.spv";
    if (slot == 9) return "shaders/iq4xs_group_f32.spv";
    if (slot == 6) return "shaders/nvfp4_group_f32.spv";
    return slot == 1 ? "shaders/iq2xs_group_f32.spv" : "shaders/iq2s_group_f32.spv";
}
static void act_f32_at(const float *x, int n, int foff)
{
    if (!tl_act_map || !x || n <= 0) return;
    memcpy((float *) tl_act_map + (size_t) foff, x, (size_t) n * sizeof(float));
}

int wubu_vk_iq_group_begin(int64_t id, const void *rows, int ty, int n_rows_total, int n_in,
                           const int *idx, int n_exps, int n_out, const float *x);
int wubu_vk_iq_group_collect(float *y);

/* One launch for a whole layer-visit: n_exps experts of n_out rows each, sharing one activation. Eight launches would
 * pay eight submissions (46 us each, measured) against about 290 us of work. */
static _Thread_local double g_iq_pipe, g_iq_cache, g_iq_ready, g_iq_getenv;

static _Thread_local double g_iq_entry;   /* wall clock at the wrapper's entry, so the inner function can charge the front of the call */
static _Thread_local long g_iq_calls; static _Thread_local double g_iq_total, g_iq_upload_t, g_iq_quant, g_iq_rec, g_iq_copy, g_iq_head, g_iq_prep;
/* The fence wait was never timed, so "dispatch" carried both the submission and the device's execution, and there was no
 * way to tell a kernel that is slow from a queue round trip that is slow. head is not it either: it reads 837 us because
 * the engine calls begin/collect directly, so the wrapper's entry stamp is stale when begin measures against it. */
static _Thread_local double g_iq_wait;
/* Per-visit phase report over the union path (IN2_VK_STATS). The existing VKEXPS block only prints from the exps probe, so the
 * path the engine actually runs had counters but no reporter. */
static _Thread_local long g_ph_calls; static _Thread_local double g_ph_wall, g_ph_t0;
void wubu_vk_iq_phase_report(void) {
    if (!getenv("IN2_VK_STATS") || !g_ph_calls) return;
    const double n = (double) g_ph_calls;
    fprintf(stderr, "VKPH calls=%ld wall=%.1f prep=%.1f rec=%.1f sub=%.1f wait=%.1f copy=%.1f quant=%.1f us/visit\n",
            g_ph_calls, g_ph_wall / n * 1e6, g_iq_prep / n * 1e6, g_iq_rec / n * 1e6,
            L.iq_dispatch_s / n * 1e6, g_iq_wait / n * 1e6, g_iq_copy / n * 1e6, g_iq_quant / n * 1e6);
    fprintf(stderr, "VKPH   creates=%ld fails=%ld spv_fails=%ld\n", g_pipe_creates, g_pipe_fails, g_spv_fails);
    fprintf(stderr, "VKPH   head=%.1f pipe=%.1f cache=%.1f ready=%.1f getenv=%.1f (us/visit, inside the visit)\n",
            g_iq_head / n * 1e6, g_iq_pipe / n * 1e6, g_iq_cache / n * 1e6, g_iq_ready / n * 1e6, g_iq_getenv / n * 1e6);
}
int wubu_vk_iq_group(int64_t id, const void *rows, int ty, int n_rows_total, int n_in,
                     const int *idx, int n_exps, int n_out, const float *x, float *y) {
    const double e0 = vk_now();
    g_iq_entry = e0;
    const long u0 = L.iq_uploads;
    int rc = wubu_vk_iq_group_begin(id, rows, ty, n_rows_total, n_in, idx, n_exps, n_out, x);
    if (rc) rc = wubu_vk_iq_group_collect(y);
    /* The same-input oracle the parity meter needed all along. In2_matvec_quant quantises the activation its own way, so
     * comparing the card against it measured the DISTANCE BETWEEN TWO QUANTISERS, never the kernel -- which is why four
     * rounds of parity work kept moving the question. Here the CPU recomputes one output row from the lane's OWN staged
     * activation bytes (L.act_map / L.acts_map) and the same raw weight blocks, mirroring nvfp4_group.comp exactly. Same
     * inputs in, only the instruction set differs, so any disagreement is the kernel. */
    if (rc && ty == 40 && getenv("IN2_LANE_SELFCHECK")) {
        static const float KV[16] = { 0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12 };
        const unsigned char *raw = (const unsigned char *) rows;
        const size_t rbb = (size_t) (n_in / 64) * 36;
        const int rq = 0;                                  /* one row is enough to convict or clear */
        for (int e_ = 0; e_ < n_exps && e_ < 1; ++e_) {
            const unsigned char *rw = raw + ((size_t) idx[e_] * (size_t) n_out + (size_t) rq) * rbb;
            double acc = 0.0;
            for (int j = 0; j < n_in; ++j) {
                const int blk = j >> 6, wj = j & 63, sub = wj >> 4;
                const unsigned char *blk_p = rw + (size_t) blk * 36;
                const float dsc = ue4m3_to_f32(blk_p[sub]);
                const int t16 = wj & 15;
                const unsigned char by = blk_p[4 + sub * 8 + (t16 & 7)];
                const int nib = (t16 < 8) ? (by & 0xF) : (by >> 4);
                const int gidx = blk * 2 + (wj >> 5);
                const int ebyte = wj & 31;
                const int32_t w32 = (int32_t) L.act_map[(size_t) gidx * 8 + (size_t) (ebyte >> 2)];
                const int a8 = (int) ((w32 << (24 - 8 * (ebyte & 3))) >> 24);
                acc += (double) KV[nib] * (double) dsc * (double) a8 * (double) L.acts_map[gidx];
            }
            fprintf(stderr, "SELFCHECK e=%d row=%d cpu_sameinput=%.9g card=%.9g rel=%.3e\n",
                    e_, rq, acc, (double) y[rq],
                    fabs(acc) > 1e-9 ? fabs(acc - (double) y[rq]) / fabs(acc) : 0.0);
        }
    }
    g_iq_total += vk_now() - e0;
    if (L.iq_uploads != u0) g_iq_upload_t += vk_now() - e0;
    if (getenv("IN2_VK_STATS") && (++g_iq_calls % 8) == 0) {
        fprintf(stderr, "VKEXPS total=%.1f us/call dispatch=%.1f quant=%.1f rec=%.1f copy=%.1f calls=%ld\n",
                g_iq_total / (double) g_iq_calls * 1e6,
                L.iq_dispatches ? L.iq_dispatch_s / (double) L.iq_dispatches * 1e6 : 0.0,
                g_iq_quant / (double) g_iq_calls * 1e6, g_iq_rec / (double) g_iq_calls * 1e6,
                g_iq_copy / (double) g_iq_calls * 1e6, g_iq_calls);
        fprintf(stderr, "VKEXPS   head=%.1f prep=%.1f pipe=%.1f cache=%.1f\n",
                g_iq_head / (double) g_iq_calls * 1e6, g_iq_prep / (double) g_iq_calls * 1e6,
                g_iq_pipe / (double) g_iq_calls * 1e6, g_iq_cache / (double) g_iq_calls * 1e6);
        fprintf(stderr, "VKEXPS   wait=%.1f us/call  (device execution + queue latency: the part total loses)\n",
                g_iq_wait / (double) g_iq_calls * 1e6);
        fprintf(stderr, "VKEXPS   inits=%ld hits=%ld\n", g_vk_inits, L.hits);
        fprintf(stderr, "VKEXPS   subs=%ld waits=%ld blocked=%.1fms\n", g_vk_subs, g_vk_waits, g_vk_wait_us / 1e3);
        { long ah=0, am=0, af=0; int asu=0, ast=0; wubu_vk_q20_arena_stats(&ah, &am, &af, &asu, &ast);
          if (ast || ah || am) fprintf(stderr, "VKEXPS   arena hits=%ld misses=%ld fills=%ld slots=%d/%d\n", ah, am, af, asu, ast); }
        if (g_ts_n) fprintf(stderr, "TSPROBE n=%ld total=%.4f s mean=%.2f us/dispatch\n",
                            g_ts_n, g_ts_ns / 1e9, g_ts_ns / 1e3 / (double) g_ts_n);
        fprintf(stderr, "VKEXPS   ready=%.1f getenv=%.1f\n",
                g_iq_ready / (double) g_iq_calls * 1e6, g_iq_getenv / (double) g_iq_calls * 1e6);
        fprintf(stderr, "VKEXPS   ready_calls=%ld ready_inits=%ld state=%d  <-- if inits > 1, ready() is re-initialising per call\n",
                g_ready_calls, g_ready_inits, L.state);
        fprintf(stderr, "VKEXPS   threads_that_called=%d\n", __builtin_popcountll((unsigned long long) g_lane_threads));
        fprintf(stderr, "VKEXPS   pools: p0=%.0fMB evict=%ld | p1=%.0fMB evict=%ld | p2=%.0fMB evict=%ld (budgets %.0f/%.0f/%.0f MB)\n", (double) L_pool_bytes[0] / 1e6, g_evict_pool[0], (double) L_pool_bytes[1] / 1e6, g_evict_pool[1], (double) L_pool_bytes[2] / 1e6, g_evict_pool[2], (double) pool_budget(0) / 1e6, (double) pool_budget(1) / 1e6, (double) pool_budget(2) / 1e6);
        fprintf(stderr, "VKEXPS   uploads=%ld calls=%ld  <-- uploads ~ calls means the residency cache is thrashing, and each\n"
                        "                 miss re-sends the whole tensor: that is where a 10 ms prologue comes from\n",
                L.iq_uploads, g_iq_calls);
        fprintf(stderr, "VKEXPS   checks=%.1f us/call  <-- slot bounds + IQ_ELEMS(gguf_block_elems) + getenv\n",
                g_iq_checks / (double) g_iq_calls * 1e6);
    }
    return rc;
}

/* g_vk_lane_mtx serializes the paths that still record into the SHARED command buffer (np/ns/q20/
 * matvec). The iq begin/collect pair no longer takes it: each thread records into its own iq_ctx
 * (see iq_ctx_get), so concurrent expert threads no longer queue behind one another's fence waits.
 * Two threads in ONE command buffer segfaulted the driver (2026-12-07); per-thread pools remove the
 * sharing instead of serializing it. t_iq_hold remains as the same-thread re-entry guard. */
static pthread_mutex_t g_vk_lane_mtx = PTHREAD_MUTEX_INITIALIZER;
static _Thread_local int t_iq_hold;

/* One implementation, two entry points: the plain visit passes epos = NULL, n_pos = 1 and packs position 0, which is
 * the pre-union behaviour exactly. A union launch passes one entry per (position, expert) and packs the position into the
 * top 8 bits of expo, so the shader can index a different activation per entry without a seventh binding. */
static int iq_begin_inner(int64_t id, const void *rows, int ty, int n_rows_total, int n_in,
                         const int *idx, const int *epos, int n_entries, int n_pos, int n_out, const float *x, int defer);
static int iq_collect_inner(float *y);

static int iq_begin_impl(int64_t id, const void *rows, int ty, int n_rows_total, int n_in,
                         const int *idx, const int *epos, int n_entries, int n_pos, int n_out, const float *x) {
    g_vk_tag = T_IQ;
    if (t_iq_hold) return 0;   /* this thread already has a submission in flight; decline, caller falls back */
    t_iq_hold = 1;
    const int rc = iq_begin_inner(id, rows, ty, n_rows_total, n_in, idx, epos, n_entries, n_pos, n_out, x, 0);
    if (!rc) t_iq_hold = 0;   /* declined: collect will not run */
    return rc;
}

static int iq_begin_inner(int64_t id, const void *rows, int ty, int n_rows_total, int n_in,
                         const int *idx, const int *epos, int n_entries, int n_pos, int n_out, const float *x, int defer) {
    /* ASAN caught this as a global-buffer-overflow: g_iq_slot was [5] while slots 5 and 6 (q2_0, nvfp4) exist, so every
     * nvfp4 down call wrote 8 bytes past the array -- in the DECODE path too, not just the probe. */
    { const int _sl = iq_slot(ty); if (_sl >= 0 && _sl < IQ_SLOTS) ++g_iq_slot[_sl]; }
    /* Which threads reach this entry. The accumulated totals exceed the process wall time, which is only possible if more
     * than one thread is inside this function at once -- one bitmask says whether that is true. */
    if (omp_get_thread_num() < 64) __atomic_fetch_or(&g_lane_threads, 1ull << omp_get_thread_num(), __ATOMIC_RELAXED);
    /* Set here, not in the wrapper: iq_begin_impl is also entered from the position-batched path, where the wrapper's entry
     * stamp is stale, and `head` was then measuring the span BETWEEN calls (7.5 ms of "prologue" that no stage accounted for). */
    g_iq_entry = vk_now();
    g_ph_t0 = vk_now();
    float *y = NULL; (void) y;
    const double tr0 = vk_now();
    if (!wubu_vk_ready()) { if (getenv("IN2_UNION_WHY")) fprintf(stderr, "IQWHY line %d\n", __LINE__); return 0; }
    g_iq_ready += vk_now() - tr0;
    const double tg0 = vk_now();
    /* Default ON, measured by three interleaved pairs at prefix 8 on the same box, same logit (24.5231):
     *   default path  4.30 / 4.23 / 4.50 s      group lane  3.94 / 3.95 / 3.83 s
     * A single pair had suggested 5.542 -> 3.877, which was cold-vs-warm, not the flag. The honest number is ~8%.
     * It sat behind an opt-in for want of a measurement nobody took. IN2_NO_VK_EXPS restores the old path. */
    if (getenv("IN2_NO_VK_EXPS")) { if (getenv("IN2_UNION_WHY")) fprintf(stderr, "IQWHY line %d\n", __LINE__); return 0; }
    g_iq_getenv += vk_now() - tg0;
    const double tchk0 = vk_now();
    const int slot = iq_slot(ty);
    if (slot < 0 || n_entries <= 0 || n_entries > VK_LANE_MAX_ENTRIES) { if (getenv("IN2_UNION_WHY")) fprintf(stderr, "IQWHY line %d\n", __LINE__); return 0; }
    if (n_pos <= 0 || n_pos > VK_LANE_MAX_POS) { if (getenv("IN2_UNION_WHY")) fprintf(stderr, "IQWHY line %d\n", __LINE__); return 0; }
    /* Per-format block size, not a hard-coded 256: q2_0 and nvfp4 count 64-element blocks, so a legitimate 1152-wide
     * expert row (1152 % 256 == 128) was rejected here and every nvfp4 visit silently fell back to the CPU. */
    if (n_in <= 0 || n_in > VK_LANE_MAX_IN || (n_in % IQ_ELEMS(slot))) { if (getenv("IN2_UNION_WHY")) fprintf(stderr, "IQWHY line %d\n", __LINE__); return 0; }
    if (n_out <= 0 || n_rows_total <= 0 || n_rows_total > VK_LANE_MAX_ROWS) { if (getenv("IN2_UNION_WHY")) fprintf(stderr, "IQWHY line %d\n", __LINE__); return 0; }
    /* The output size, NOT the weight size: a layer-major launch writes n_entries x n_out rows (512 x 2304 = 1.18 M),
     * while each expert's weights are n_out rows. Conflating them declined every batch launch, and because this function
     * returns 1 on success and 0 on any decline, the caller read the decline as success. */
    if ((size_t) n_entries * (size_t) n_out > (size_t) VK_LANE_MAX_OUT) { if (getenv("IN2_UNION_WHY")) fprintf(stderr, "IQWHY line %d\n", __LINE__); return 0; }
    if (getenv("IN2_VK_CALLS")) {
        double _h = 0.0;
        for (int _i = 0; _i < n_in; ++_i) _h += (double) x[_i] * (double) (_i & 15);   /* cheap fingerprint of the input */
        fprintf(stderr, "IQCALL id=%lld ty=%d rows=%d n_in=%d exps=%d n_out=%d xh=%.9f x0=%.6f\n",
                (long long) id, ty, n_rows_total, n_in, n_entries, n_out, _h, (double) x[0]);
    }
    g_iq_checks += vk_now() - tchk0;
    const double tp0 = vk_now();
    VkPipeline pipe = pipe_for(slot);
    if (pipe == VK_NULL_HANDLE) { if (getenv("IN2_UNION_WHY")) fprintf(stderr, "IQWHY line %d\n", __LINE__); return 0; }
    g_iq_pipe += vk_now() - tp0;

    const double tc0 = vk_now();
    /* GATHER mode (2026-12-09, ExactMoE slot shape): group/deferred visits over a multi-expert tensor resolve
     * PER-EXPERT slab entries (keyed id + expert*(slab_bytes>>6), uploaded only on miss) and device-copy the
     * routed slabs into this ctx's visit buffer; expo indexes the SLOT. Whole-tensor upload to use 8 of 128
     * experts measured 424 uploads / 17.9 s at 32 tokens. IN2_NO_GATHER restores the whole-tensor path. */
    int gathered = 0;
    size_t slab_w_g = 0, slab_s_g = 0;
    entry fake_e; memset(&fake_e, 0, sizeof fake_e);
    if (!getenv("IN2_NO_GATHER") && !(getenv("IN2_GATHER_ONLYTY") && ty != atoi(getenv("IN2_GATHER_ONLYTY"))) && !epos && n_entries >= 1 && n_entries <= 64 &&
        n_out > 0 && n_rows_total > n_out && (n_rows_total % n_out) == 0 && slot >= 0) {
        iq_ctx_t *cx0 = iq_ctx_get();
        if (cx0) {
            const size_t srb = (size_t) gguf_raw_size(ty, n_in);
            const size_t slab_raw = (size_t) n_out * srb;
            const int dstride_g = (ty == 17) ? 3 : (ty == 40 ? 4 : (ty == 23 ? 8 : 1));
            slab_w_g = (size_t) n_out * (size_t) (n_in / IQ_ELEMS(slot)) * (size_t) IQ_WORDS(slot) * 4u;
            slab_s_g = (size_t) n_out * (size_t) (n_in / IQ_ELEMS(slot)) * (size_t) dstride_g * 4u;
            const size_t need_w = slab_w_g * (size_t) n_entries, need_s = slab_s_g * (size_t) n_entries;
            int ok = 1;
            /* Independent caps: the scales buffer's need depends on the format's dstride (ty17=3, ty40=4),
             * the words buffer's does not (ty19/17 share word size but ty17 needs 3x the scales) -- sizing
             * ws off the words cap handed ty17 a third of the scales buffer it needed (gate: collect fault). */
            if (need_w > cx0->gug_cap) {
                if (cx0->gug_w) { vkDestroyBuffer(L.dev, cx0->gug_w, NULL); vkFreeMemory(L.dev, cx0->gug_wm, NULL); cx0->gug_w = VK_NULL_HANDLE; }
                if (buf_make(need_w, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &cx0->gug_w, &cx0->gug_wm, NULL)) { cx0->gug_cap = need_w; cx0->gat_gen++; }
            }
            if (need_s > cx0->gug_scap) {
                if (cx0->gug_ws) { vkDestroyBuffer(L.dev, cx0->gug_ws, NULL); vkFreeMemory(L.dev, cx0->gug_wsm, NULL); cx0->gug_ws = VK_NULL_HANDLE; }
                if (buf_make(need_s, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &cx0->gug_ws, &cx0->gug_wsm, NULL)) { cx0->gug_scap = need_s; cx0->gat_gen++; }
            }
            if (cx0->gug_w == VK_NULL_HANDLE || cx0->gug_ws == VK_NULL_HANDLE) ok = 0;
            cx0->gat_n = 0;
            for (int k = 0; k < n_entries && ok; ++k) {
                const int ex = idx[k];
                if (ex < 0 || ex >= n_rows_total / n_out) { ok = 0; break; }
                const int64_t sid = id + (int64_t) (1LL << 40) + (int64_t) ex * (int64_t) (slab_raw >> 6);   /* salted: expert 0 must not alias the whole-tensor id */
                entry *se = cache_get_pinned(sid);
                if (!se) { extern long g_gather_up_n; extern double g_gather_up_s; const double _ga0 = vk_now(); ++g_gather_up_n; if (sid_seen_before(sid)) ++g_gather_remiss_n; else ++g_gather_first_n; se = cache_upload_iq(sid, (const unsigned char *) rows + (size_t) ex * slab_raw, ty, n_out, n_in); g_gather_up_s += vk_now() - _ga0; if (se) entry_pin(se); }
                if (!se || se->ty != ty || se->n_in != n_in || se->n_rows != n_out) { if (se) entry_unpin(se); ok = 0; break; }
                cx0->gat[cx0->gat_n++] = se;
            }
            if (!ok) { for (int k = 0; k < cx0->gat_n; ++k) entry_unpin(cx0->gat[k]); cx0->gat_n = 0; }
            else {
                gathered = 1;
                /* ONE cached set per ctx (id from the ctx pointer, gen bumps on realloc): a fresh set per
                 * visit churned the descriptor pool into resets that kill act_ds mid-chain. */
                fake_e.id = (int64_t) (uintptr_t) cx0 | (int64_t) 0xA700000000000000LL;
                fake_e.gen = cx0->gat_gen;
                fake_e.w = cx0->gug_w; fake_e.ws = cx0->gug_ws;
                fake_e.ty = ty; fake_e.n_in = n_in; fake_e.n_rows = n_rows_total;
            }
        }
    }
    entry *e = gathered ? &fake_e : cache_get_pinned(id);
    g_iq_cache += vk_now() - tc0;
    if (!e) {
        const double _up0 = vk_now();
        e = cache_upload_iq(id, rows, ty, n_rows_total, n_in);
        {   const double _du = vk_now() - _up0;
            const size_t _b = (size_t) gguf_raw_size(ty, n_in) * (size_t) n_rows_total;
            g_up_s += _du; g_up_b += _b; ++g_up_n;
            if (getenv("IN2_VK_STATS")) fprintf(stderr, "UPLOAD ty=%d rows=%d n_in=%d %.1f MB in %.1f ms = %.0f MB/s\n",
                    ty, n_rows_total, n_in, (double) _b / 1e6, _du * 1e3, _du > 0 ? (double) _b / _du / 1e6 : 0.0); }
        if (!e) { if (getenv("IN2_UNION_WHY")) fprintf(stderr, "IQWHY2 line %d upfail ty=%d rows=%d n_in=%d res=%.0f MB cache=%.0f MB budget=%.0f MB\n",
                        __LINE__, ty, n_rows_total, n_in, (double) L_res_bytes / 1e6, (double) L_res_bytes / 1e6,
                        (double) cache_budget() / 1e6); return 0; }
        entry_pin(e);
    } else {
        L.hits++;
        if (e->ty != ty || e->n_in != n_in || e->n_rows != n_rows_total) { entry_unpin(e); if (getenv("IN2_UNION_WHY")) fprintf(stderr, "IQWHY2 line %d\n", __LINE__); return 0; }
    }
    g_iq_head += vk_now() - g_iq_entry;   /* device ready + residency lookup + upload check */
    /* pin held from resolve to collect on both paths (hit: cache_get_pinned above;
       miss: entry_pin in the upload branch) -- eviction cannot destroy e mid-visit */
    const double tqa = vk_now();
    if (getenv("IN2_UNION_DBG"))
        fprintf(stderr, "UNPB epos=%s n_entries=%d n_pos=%d n_in=%d n_out=%d\n",
                epos ? "set" : "NULL", n_entries, n_pos, n_in, n_out);
    const int a32 = iq_a32_ty(ty);
    iq_ctx_t *cx = iq_ctx_get();
    if (!cx) { entry_unpin(e); if (getenv("IN2_UNION_WHY")) fprintf(stderr, "IQWHY nocx line %d\n", __LINE__); return 0; }
    cx->pinned = e;
    tl_act_map = cx->act_map; tl_acts_map = cx->acts_map;
    if (a32 && (epos ? n_pos : 1) > 64) { entry_unpin(e); cx->pinned = NULL; for (int k = 0; k < cx->gat_n; ++k) entry_unpin(cx->gat[k]); cx->gat_n = 0; if (getenv("IN2_UNION_WHY")) fprintf(stderr, "IQWHY a32 line %d\n", __LINE__); return 0; }   /* ctx act staging holds 64 f32 positions (q8 staging covers all MAX_POS) */
    if (a32) {
        /* raw activation, one float block per position: float offset p * n_in, exactly what the f32 shader indexes */
        for (int p = 0; p < (epos ? n_pos : 1); ++p) act_f32_at(x + (size_t) p * (size_t) n_in, n_in, p * n_in);
    } else if (!epos) { if (ty == 40) quant_act_q80_at(x, n_in / 32, 0, 0); else quant_act(x, n_in / 32); }   /* blocks of 32; the quantiser handles eight at a time */
    else for (int p = 0; p < n_pos; ++p) {  /* one contiguous activation block per position */
             if (ty == 40) quant_act_q80_at(x + (size_t) p * (size_t) n_in, n_in / 32, p * (n_in / 4), p * (n_in / 32));
             else quant_act_at(x + (size_t) p * (size_t) n_in, n_in / 32, p * (n_in / 4), p * (n_in / 32));
         }
    if (getenv("IN2_UNION_DBG") && n_pos > 1) {
        long h0 = 0, h1 = 0; float s0 = 0, s1 = 0;
        for (int i = 0; i < n_in / 4; ++i) h0 += L.act_map[i], h1 += L.act_map[(size_t) (n_in / 4) + i];
        s0 = L.acts_map[0]; s1 = L.acts_map[n_in / 32];
        fprintf(stderr, "UNPB staged words: p0 sum=%ld p1 sum=%ld (%s) | scale p0=%.6f p1=%.6f | w0=%d w576=%d\n",
                h0, h1, h0 == h1 ? "IDENTICAL - staging did not write p1" : "distinct",
                (double) s0, (double) s1, L.act_map[0], L.act_map[n_in / 4]);
    }
    g_iq_quant += vk_now() - tqa;
    const double tqa2 = vk_now();
    if (epos) for (int k = 0; k < n_entries; ++k)
        if (epos[k] < 0 || epos[k] > 255) {   /* top byte only: a global position >= 256 would alias silently */
            if (getenv("IN2_UNION_WHY")) fprintf(stderr, "IQWHY epos range line %d\n", __LINE__);
            return 0;
        }
    for (int k = 0; k < n_entries; ++k)
        cx->expo_map[k] = (uint32_t) (((uint32_t) (epos ? epos[k] : 0) << 24) | ((uint32_t) (gathered ? k : idx[k]) * (uint32_t) n_out));

    /* nblk is per-format: the iq formats count 256-element blocks, q2_0 and nvfp4 count 64-element ones. */
    const int blk_elems = IQ_ELEMS(slot);
    struct { uint32_t n_out, nblk, n_exps; } pc = { (uint32_t) n_out, (uint32_t) (n_in / blk_elems), (uint32_t) n_entries };
    /* The grid must be derived from the SAME rows-per-workgroup the pipeline was compiled with. nvfp4_group.comp uses
     * ROWS_PER_WG 4 while the older shaders use 8: dispatching with 8 here covered 288 x 4 = 1152 of 2304 rows and left the
     * other half untouched, which reads as a huge parity error ending at the last row instead of as the coverage hole it is.
     * (The bench had this same defect and it once printed a fake 10.9x.) */
    const uint32_t rwg = (uint32_t) IQ_ROWS_WG(slot);
    const uint32_t per = (uint32_t) ((n_out + rwg - 1) / rwg);
    const uint32_t groups = (uint32_t) n_entries * per;

    if (getenv("IN2_UNION_DBG")) {
        fprintf(stderr, "UNPB pc n_out=%u nblk=%u n_ents=%u groups=%u | expo:", pc.n_out, pc.nblk, pc.n_exps, groups);
        for (int k = 0; k < n_entries && k < 26; ++k) fprintf(stderr, " %08x", cx->expo_map[k]);
        fprintf(stderr, "\n");
    }
    g_iq_prep += vk_now() - tqa2;
    const double trec = vk_now();
    VkDescriptorSet _ds = iq_ctx_ds(e, cx);
    if (_ds == VK_NULL_HANDLE) { entry_unpin(e); cx->pinned = NULL; for (int k = 0; k < cx->gat_n; ++k) entry_unpin(cx->gat[k]); cx->gat_n = 0; if (getenv("IN2_UNION_WHY")) fprintf(stderr, "IQWHY nods line %d\n", __LINE__); return 0; }
    vkResetCommandBuffer(cx->cb, 0);   /* spec-clean re-begin (was relying on driver tolerance) */
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(cx->cb, &bi);
    {   /* the activation the kernel will read: 32 KB and 2 KB, staged in the same submission as the compute */
        const VkDeviceSize ab = a32 ? (VkDeviceSize) n_in * 4u * (VkDeviceSize) n_pos
                                    : (VkDeviceSize) (n_in / 32) * 8u * 4u * (VkDeviceSize) n_pos;
        const VkDeviceSize sb = (VkDeviceSize) (n_in / 32) * 4u * (VkDeviceSize) n_pos;
        VkBufferCopy ca = { 0, 0, ab }, cs = { 0, 0, sb };
        vkCmdCopyBuffer(cx->cb, cx->act, cx->dact, 1, &ca);
        vkCmdCopyBuffer(cx->cb, cx->acts, cx->dacts, 1, &cs);
        VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cx->cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, NULL, 0, NULL);
    }
    if (gathered) {
        for (int k = 0; k < cx->gat_n; ++k) {
            VkBufferCopy cw = { 0, (VkDeviceSize) k * (VkDeviceSize) slab_w_g, (VkDeviceSize) slab_w_g };
            VkBufferCopy cs2 = { 0, (VkDeviceSize) k * (VkDeviceSize) slab_s_g, (VkDeviceSize) slab_s_g };
            vkCmdCopyBuffer(cx->cb, cx->gat[k]->w, cx->gug_w, 1, &cw);
            vkCmdCopyBuffer(cx->cb, cx->gat[k]->ws, cx->gug_ws, 1, &cs2);
        }
        VkMemoryBarrier mbg = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        mbg.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; mbg.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cx->cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mbg, 0, NULL, 0, NULL);
    }
    if (getenv("IN2_NP_DBG")) fprintf(stderr, "VKDBG begin: id=%lld slot=%d n_in=%d n_out=%d n_exps=%d act[0..3]=%d %d %d %d "
            "scale[0..1]=%.4f %.4f ds=%p pipe=%p\n", (long long) id, slot, n_in, n_out, n_entries,
            cx->act_map[0], cx->act_map[1], cx->act_map[2], cx->act_map[3], (double) cx->acts_map[0], (double) cx->acts_map[1],
            (void *) e->dsg, (void *) pipe);
    if (g_ts_on) { vkCmdResetQueryPool(cx->cb, g_ts_pool, 0, 2); vkCmdWriteTimestamp(cx->cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_ts_pool, 0); }
    vkCmdBindPipeline(cx->cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cx->cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.plg, 0, 1, &_ds, 0, NULL);
    vkCmdPushConstants(cx->cb, L.plg, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, &pc);
    vkCmdDispatch(cx->cb, groups, 1, 1);
    /* TIMING ONLY (IN2_DOUBLE): record the same dispatch a second time into the SAME submission. If the per-call fixed
     * cost is per-submission, this costs ~nothing; if it is per-dispatch, it costs the full fixed cost again. */
    if (getenv("IN2_DOUBLE")) vkCmdDispatch(cx->cb, groups, 1, 1);
    if (defer) { g_iq_rec += vk_now() - trec; return 1; }   /* chain continues recording on cx->cb; caller ends+submits */
    if (g_ts_on) vkCmdWriteTimestamp(cx->cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_ts_pool, 1);
    vkEndCommandBuffer(cx->cb);
    g_iq_rec += vk_now() - trec;
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &cx->cb;
    double t0 = vk_now();
    vkResetFences(L.dev, 1, &cx->fence);   /* signaled by the previous collect on this thread; reset before re-submit */
    ++g_vk_subs;
    { pthread_mutex_lock(&g_iq_submit_mtx);   /* queue submits serialize (Khronos guide); record/wait stay parallel */
      g_vk_tagc[g_vk_tag & 11]++; g_vk_tag = T_OTHER;   /* census honesty: leakage lands in other */
      const VkResult _sr = vkQueueSubmit(L.q, 1, &si, cx->fence);
      pthread_mutex_unlock(&g_iq_submit_mtx);
      if (_sr != VK_SUCCESS) { entry_unpin(cx->pinned); cx->pinned = NULL; for (int k = 0; k < cx->gat_n; ++k) entry_unpin(cx->gat[k]); cx->gat_n = 0; if (getenv("IN2_UNION_WHY")) fprintf(stderr, "IQWHY2 line %d\n", __LINE__); return 0; } }
    L.iq_dispatch_s += vk_now() - t0;
    L.iq_dispatches++;
    if (g_ts_on) {
        if (vkWaitForFences(L.dev, 1, &cx->fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS) {
            uint64_t ts2[4] = { 0u, 0u, 0u, 0u };
            if (vkGetQueryPoolResults(L.dev, g_ts_pool, 0, 2, sizeof ts2, ts2, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                g_ts_ns += (double) (ts2[1] - ts2[0]) * (double) g_ts_period; g_ts_n++;
            }
        }
    }
    cx->pending = n_entries * n_out;   /* what collect() must copy, and that a wait is owed */
    return 1;
}

int wubu_vk_iq_group_begin(int64_t id, const void *rows, int ty, int n_rows_total, int n_in,
                           const int *idx, int n_exps, int n_out, const float *x) {
    return iq_begin_impl(id, rows, ty, n_rows_total, n_in, idx, NULL, n_exps, 1, n_out, x);
}

/* One launch for every (position, expert) pair of a batched decode step. Position p's answers land at entries
 * [p * topk, (p + 1) * topk) of y, which is exactly the layout the caller already reads per position. */
int wubu_vk_iq_group_union(int64_t id, const void *rows, int ty, int n_rows_total, int n_in,
                           const int *idx, const int *epos, int n_entries, int n_pos, int n_out,
                           const float *x, float *y) {
    {
        const int rb_ = iq_begin_impl(id, rows, ty, n_rows_total, n_in, idx, epos, n_entries, n_pos, n_out, x);
        const long pend_ = g_iq_ctx ? g_iq_ctx->pending : 0;
        const int rc_ = rb_ ? wubu_vk_iq_group_collect(y) : 0;
        if (getenv("IN2_UNION_WHY"))
            fprintf(stderr, "UNIONWHY begin=%d pending_before_collect=%ld collect=%d n_entries=%d n_pos=%d n_out=%d\n",
                    rb_, pend_, rc_, n_entries, n_pos, n_out);
        return rc_;
    }
}

/* Waits for the submission begin() made and hands the caller the results. Splitting the two is the point: a layer visit
 * can put half its experts on the card and half on the CPU threads in the same wall time instead of taking turns. */
/* Reads the output buffer PAST the floats collect() copies back -- the canary region. Returns -1 when unusable so a
 * missing marker is distinguishable from a marker of value -1. */
float wubu_vk_out_probe(int i) {
    if (!L.out_map || i < 0 || i >= (int) (VK_LANE_MAX_ROWS)) return -1.0f;
    return L.out_map[i];
}

/* Legacy shared-CB collect for the np/ns lanes: they submit on L.cb/L.fence with L.iq_pending
 * (not a per-thread ctx), so the ctx collect above declines instantly (pending==0 there).
 * Restored inline here: wait the shared fence, copy the pending rows out of L.out. */
static int iq_collect_shared(float *y) {
    if (vk_counted_wait(L.dev, 1, &L.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return 0;
    vkResetFences(L.dev, 1, &L.fence);
    {   VkMappedMemoryRange mr = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE };
        mr.memory = L.outm; mr.offset = 0; mr.size = VK_WHOLE_SIZE;
        vkInvalidateMappedMemoryRanges(L.dev, 1, &mr); }
    memcpy(y, L.out_map, (size_t) L.iq_pending * sizeof(float));
    L.iq_pending = 0;
    return 1;
}

int wubu_vk_iq_group_collect(float *y) {
    if (!t_iq_hold) return 0;   /* only the thread that began may collect */
    const int rc = iq_collect_inner(y);
    t_iq_hold = 0;
    return rc;
}

static int iq_collect_inner(float *y) {
    iq_ctx_t *cx = iq_ctx_get();
    if (!cx || !cx->pending) { if (getenv("IN2_UNION_WHY")) fprintf(stderr, "IQWHY2 line %d\n", __LINE__); return 0; }
    const double t0 = vk_now();
    {   const double _w0 = vk_now();
        const VkResult _wr = vk_counted_wait(L.dev, 1, &cx->fence, VK_TRUE, UINT64_MAX);
        g_iq_wait += vk_now() - _w0;
        if (_wr != VK_SUCCESS) { if (getenv("IN2_UNION_WHY")) fprintf(stderr, "IQWHY2 line %d\n", __LINE__); return 0; } }
    /* the fence stays signaled until the next begin on this thread resets it before re-submit */
    /* no iq_dispatch_s here: this span is the fence WAIT (already in g_iq_wait above), not dispatch.
     * Booking it as dispatch made VKPH report sub=7.7 ms/visit for what is really wait time. */
    g_ph_calls++; g_ph_wall += vk_now() - g_ph_t0;
    if (getenv("IN2_VK_STATS") && (g_ph_calls % 8) == 0) wubu_vk_iq_phase_report();
    const double tcp = vk_now();
    {   /* HOST_CACHED memory needs the driver told the GPU stopped writing */
        VkMappedMemoryRange mr = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE };
        mr.memory = cx->outm; mr.offset = 0; mr.size = VK_WHOLE_SIZE;
        vkInvalidateMappedMemoryRanges(L.dev, 1, &mr);
    }
    memcpy(y, cx->out_map, (size_t) cx->pending * sizeof(float));
    g_iq_copy += vk_now() - tcp;
    cx->pending = 0;
    entry_unpin(cx->pinned); cx->pinned = NULL; for (int k = 0; k < cx->gat_n; ++k) entry_unpin(cx->gat[k]); cx->gat_n = 0;
    for (int k = 0; k < cx->gat_n; ++k) entry_unpin(cx->gat[k]); cx->gat_n = 0;
    return 1;
}

/* ---- 4-row batched expert visit -------------------------------------------------------------------------------
 * Same expert set, same submission, four activation rows. The stride fields are the only new state: astride words per
 * row in the q8_0 staging buffer, asstride scales per row, ystride floats per row in the output. */
static VkPipeline pipe_np(int slot) {
    if (slot < 0 || slot >= IQ_SLOTS || !IQ_SPV_NP(slot)) return VK_NULL_HANDLE;
    if (L.pipeg_np[slot] != VK_NULL_HANDLE) return L.pipeg_np[slot];
    if (L.plg_np == VK_NULL_HANDLE) {
        VkPushConstantRange r = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 28 };
        VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        pli.setLayoutCount = 1; pli.pSetLayouts = &L.dslg;
        pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &r;
        if (vkCreatePipelineLayout(L.dev, &pli, NULL, &L.plg_np) != VK_SUCCESS) { L.plg_np = VK_NULL_HANDLE; return VK_NULL_HANDLE; }
    }
    VkShaderModule sh = load_spv(IQ_SPV_NP(slot));
    if (getenv("IN2_SPV_DBG")) fprintf(stderr, "SPVLOAD np slot=%d path=%s\n", slot, IQ_SPV_NP(slot));
    if (sh == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = sh; cpi.stage.pName = "main";
    cpi.layout = L.plg_np;
    if (vkCreateComputePipelines(L.dev, VK_NULL_HANDLE, 1, &cpi, NULL, &L.pipeg_np[slot]) != VK_SUCCESS)
        L.pipeg_np[slot] = VK_NULL_HANDLE;
    vkDestroyShaderModule(L.dev, sh, NULL);
    return L.pipeg_np[slot];
}

/* The MoE visit has four separable costs -- CPU staging, command recording, submit, and the fence wait that contains the GPU
 * work. Only the fence wait contains the kernel, and splitting them is the only way to tell a slow kernel from a slow hand-off. */
/* Forward declarations: the *_inner kernels are defined below their *_group wrappers,
 * which call them (avoids implicit declaration / default-argument promotions). */
int wubu_vk_iq_group_np_inner(int64_t id, const void *rows, int ty, int n_rows_total, int n_in,
                             const int *idx, int n_exps, int n_out, const float *X, int n_pos, float *Y);
int wubu_vk_iq_group_ns_inner(int64_t id, const void *rows, int ty, int n_rows_total, int n_in,
                             const int *idx, int n_exps, int n_out, const float *X, int n_pos, float *Y);
int wubu_vk_q20_group_inner(int64_t id, const void *rows, int n_rows_total, int n_in,
                            const int *idx, int n_exps, int n_out, const float *const *xs, float **ys);

int wubu_vk_iq_group_np(int64_t id, const void *rows, int ty, int n_rows_total, int n_in,
                        const int *idx, int n_exps, int n_out, const float *X, int n_pos, float *Y){
    if (t_iq_hold) return 0;   /* caller thread already owns an iq submission; decline to CPU */
    pthread_mutex_lock(&g_vk_lane_mtx);
    t_iq_hold = 1;
    const int rc = wubu_vk_iq_group_np_inner(id, rows, ty, n_rows_total, n_in, idx, n_exps, n_out, X, n_pos, Y);
    t_iq_hold = 0;
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}

int wubu_vk_iq_group_np_inner(int64_t id, const void *rows, int ty, int n_rows_total, int n_in,
                        const int *idx, int n_exps, int n_out, const float *X, int n_pos, float *Y) {
    /* IN2_GU_NP reaches this entry directly from the grouped gate_up; requiring IN2_VK_EXPS here coupled the kernel to
     * an unrelated experiment that also enables the union path, and the mixture produced garbage tokens at 32. */
    if (!wubu_vk_ready() || (!getenv("IN2_VK_EXPS") && !getenv("IN2_GU_NP") && !getenv("IN2_IQ2M"))) return 0;
    /* The kernel walks positions in chunks of four INSIDE the launch, so any n_pos is one submission. Four was the only
     * value when the shader was a single unrolled vec4; the chunk loop is what makes a whole expert group fit in one. */
    if (n_pos < 1 || n_pos > VK_LANE_MAX_POS) { if (getenv("IN2_IQ2M_DBG")) fprintf(stderr, "NPDECLINE npos ty=%d npos=%d nin=%d nout=%d rows=%d\n", ty, n_pos, n_in, n_out, n_rows_total); return 0; }   /* was a literal 32: a 64-token batch of 8 experts needs 512 */
    if ((size_t) n_pos * (size_t) (n_in / 4) > 65536u) { if (getenv("IN2_IQ2M_DBG")) fprintf(stderr, "NPDECLINE pos4 ty=%d npos=%d nin=%d nout=%d rows=%d\n", ty, n_pos, n_in, n_out, n_rows_total); return 0; }
    const int slot = iq_slot(ty);
    if (slot < 0 || n_exps <= 0 || n_exps > VK_LANE_MAX_EXPS) { if (getenv("IN2_IQ2M_DBG")) fprintf(stderr, "NPDECLINE slot ty=%d npos=%d nin=%d nout=%d rows=%d\n", ty, n_pos, n_in, n_out, n_rows_total); return 0; }
    const int be = gguf_block_elems(ty);   /* elements per block for this type: ask the owner */
    if (n_in <= 0 || n_in > VK_LANE_MAX_IN / 4 || (n_in % be)) { if (getenv("IN2_IQ2M_DBG")) fprintf(stderr, "NPDECLINE nin ty=%d npos=%d nin=%d nout=%d rows=%d\n", ty, n_pos, n_in, n_out, n_rows_total); return 0; }
    if (n_out <= 0 || n_rows_total <= 0 || n_rows_total > VK_LANE_MAX_ROWS) { if (getenv("IN2_IQ2M_DBG")) fprintf(stderr, "NPDECLINE nout ty=%d npos=%d nin=%d nout=%d rows=%d\n", ty, n_pos, n_in, n_out, n_rows_total); return 0; }
    if (getenv("IN2_NSDBG")) fprintf(stderr, "NSDBG np n_in=%d n_out=%d n_rows=%d nblocks=%d astride=%d expo0=%u\n",
                                     n_in, n_out, n_rows_total, n_in / be, (n_in / 32) * 8,
                                     (unsigned) ((size_t) idx[0] * (size_t) n_out));
    if ((size_t) n_exps * (size_t) n_out > (size_t) VK_LANE_MAX_ROWS) { if (getenv("IN2_IQ2M_DBG")) fprintf(stderr, "NPDECLINE rows ty=%d npos=%d nin=%d nout=%d rows=%d\n", ty, n_pos, n_in, n_out, n_rows_total); return 0; }
    /* The staging buffers hold VK_MULTI_MAX positions. Declining is the honest answer beyond that: a clamp would drop
     * tokens silently and produce a plausible wrong answer, which is worse than the CPU path. */
    if (n_pos <= 0 || n_pos > VK_MULTI_MAX) { if (getenv("IN2_IQ2M_DBG")) fprintf(stderr, "NPDECLINE multi ty=%d npos=%d nin=%d nout=%d rows=%d\n", ty, n_pos, n_in, n_out, n_rows_total); return 0; }
    /* HARNESS TEST: dispatch the shipped 1-row pipeline through this code path (same buffers, same push constants).
     * If that matches the reference, the harness is sound and the difference is the shader; if it does not, the
     * harness is the bug and no amount of shader reading will find it. */
    const int old_pipe = getenv("IN2_NP_OLDPIPE") != NULL;
    VkPipeline pipe = old_pipe ? pipe_for(slot) : pipe_np(slot);
    if (pipe == VK_NULL_HANDLE) { if (getenv("IN2_IQ2M_DBG")) fprintf(stderr, "NPDECLINE pipe ty=%d npos=%d nin=%d nout=%d rows=%d\n", ty, n_pos, n_in, n_out, n_rows_total); return 0; }
    entry *e = cache_get_pinned(id);
    if (!e) { e = cache_upload_iq(id, rows, ty, n_rows_total, n_in); if (!e) { if (getenv("IN2_IQ2M_DBG")) fprintf(stderr, "NPDECLINE uploadnull ty=%d npos=%d nin=%d nout=%d rows=%d\n", ty, n_pos, n_in, n_out, n_rows_total); return 0; } entry_pin(e); }
    else { L.hits++; if (e->ty != ty || e->n_in != n_in || e->n_rows != n_rows_total) { entry_unpin(e); { if (getenv("IN2_IQ2M_DBG")) fprintf(stderr, "NPDECLINE mismatch ty=%d npos=%d nin=%d nout=%d rows=%d\n", ty, n_pos, n_in, n_out, n_rows_total); return 0; } } }
    const double _t0 = vk_now();
    const int ngroups = n_in / 32;      /* 32-element groups: one activation scale each */
    const int nblocks = n_in / be;     /* one block per be weights: one f16 d each, what the kernel walks */
    tl_act_map = L.act_map; tl_acts_map = L.acts_map;   /* shared staging (lane mutex held by caller) */
    for (int p = 0; p < n_pos; ++p) quant_act_at(X + (size_t) p * (size_t) n_in, ngroups, p * ngroups * 8, p * ngroups);
    const double _t1 = vk_now();
    for (int k = 0; k < n_exps; ++k) L.expo_map[k] = (uint32_t) ((size_t) idx[k] * (size_t) n_out);
    struct { uint32_t n_out, nblk, n_exps, n_pos, astride, asstride, ystride; } pc = {
        (uint32_t) n_out, (uint32_t) nblocks, (uint32_t) n_exps, (uint32_t) n_pos,
        (uint32_t) (ngroups * 8), (uint32_t) ngroups, (uint32_t) (n_exps * n_out) };
    const uint32_t per = (uint32_t) ((n_out + VK_LANE_ROWS_WG - 1) / VK_LANE_ROWS_WG);
    const uint32_t groups = (uint32_t) n_exps * per;
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(L.cb, &bi);
    {
        const VkDeviceSize ab = (VkDeviceSize) n_pos * (VkDeviceSize) ngroups * 8u * 4u;
        const VkDeviceSize sb = (VkDeviceSize) n_pos * (VkDeviceSize) ngroups * 4u;
        VkBufferCopy ca = { 0, 0, ab }, cs = { 0, 0, sb };
        vkCmdCopyBuffer(L.cb, L.act, L.dact, 1, &ca);
        vkCmdCopyBuffer(L.cb, L.acts, L.dacts, 1, &cs);
        VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(L.cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, NULL, 0, NULL);
    }
    if (getenv("IN2_NP_DBG")) fprintf(stderr, "VKDBG np:    id=%lld slot=%d n_in=%d nblocks=%d ngroups=%d n_out=%d n_exps=%d "
            "act[0..3]=%d %d %d %d scale[0..1]=%.4f %.4f ds=%p pipe=%p\n", (long long) id, slot, n_in, nblocks, ngroups,
            n_out, n_exps, L.act_map[0], L.act_map[1], L.act_map[2], L.act_map[3],
            (double) L.acts_map[0], (double) L.acts_map[1], (void *) e->dsg, (void *) (old_pipe ? pipe_for(slot) : pipe));
    VkPipelineLayout lay = (old_pipe || getenv("IN2_NP_USEPLG")) ? L.plg : L.plg_np;
    vkCmdBindPipeline(L.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(L.cb, VK_PIPELINE_BIND_POINT_COMPUTE, lay, 0, 1, &e->dsg, 0, NULL);
    vkCmdPushConstants(L.cb, lay, VK_SHADER_STAGE_COMPUTE_BIT, 0, old_pipe ? 12u : (uint32_t) sizeof pc, &pc);
    vkCmdDispatch(L.cb, groups, 1, 1);
    vkEndCommandBuffer(L.cb);
    const double _t2 = vk_now();
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &L.cb;
    const double _t3 = vk_now();
        up_flush();   /* ASYNC_UP boundary flush (no-op when nothing pending) */
    ++g_vk_subs; if (vk_submit_locked(&si, L.fence) != VK_SUCCESS) { entry_unpin(e); { if (getenv("IN2_IQ2M_DBG")) fprintf(stderr, "NPDECLINE submit ty=%d npos=%d nin=%d nout=%d rows=%d\n", ty, n_pos, n_in, n_out, n_rows_total); return 0; } }
    L.iq_dispatches++;
    L.iq_pending = n_pos * n_exps * n_out;
    { const int rc = iq_collect_shared(Y); const double _t4 = vk_now();
      if (getenv("IN2_SPLIT"))
          fprintf(stderr, "SPLIT np n_pos=%d exps=%d stage=%.4f rec=%.4f sub=%.4f fence=%.4f | gpu_share=%.2f\n",
                  n_pos, n_exps, _t1 - _t0, _t2 - _t1, _t3 - _t2, _t4 - _t3,
                  (_t4 - _t3) > 0.0 ? (_t4 - _t3) / ((_t4 - _t0) > 0.0 ? (_t4 - _t0) : 1.0) : 0.0);
      entry_unpin(e); return rc; }
}

/* ---- Fused gate_up + softcapped-SwiGLU (iq1s_guact): Strata native_gu_fused shape adapted here.
 * One dispatch: F32 activations [pos][n_in] shared across experts, per-expert scales esc[], output
 * swiglu(gate,up) to [pos][expert][dff]. Replaces gate_up-dispatch + act-dispatch + host round-trip
 * in the chain. Bindings match write_set_g (dsg): w, ws, dact(F32), dacts(escales), out, expo. */
static VkPipeline g_pipe_guact;
static VkPipelineLayout g_pl_guact;
static VkPipeline pipe_guact(void) {
    if (g_pipe_guact) return g_pipe_guact;
    if (!g_pl_guact) {
        VkPushConstantRange r = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 28 };
        VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        pli.setLayoutCount = 1; pli.pSetLayouts = &L.dslg; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &r;
        if (vkCreatePipelineLayout(L.dev, &pli, NULL, &g_pl_guact) != VK_SUCCESS) return VK_NULL_HANDLE;
    }
    VkShaderModule sh = load_spv("shaders/iq1s_guact.spv");
    if (sh == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = sh; cpi.stage.pName = "main";
    cpi.layout = g_pl_guact;
    if (vkCreateComputePipelines(L.dev, VK_NULL_HANDLE, 1, &cpi, NULL, &g_pipe_guact) != VK_SUCCESS)
        g_pipe_guact = VK_NULL_HANDLE;
    vkDestroyShaderModule(L.dev, sh, NULL);
    return g_pipe_guact;
}

/* esc: per-expert swiglu scales (n_exps floats). xs: [pos][n_in] F32 shared across experts.
 * ys: [pos][expert][dff]. Returns >0 on success (np convention), 0 decline. IQ1_S only for now. */
int wubu_vk_iq_guact_inner(int64_t id, const void *rows, int n_rows_total, int n_in,
                     const int *idx, int n_exps, int dff, const float *xs, int n_pos,
                     const float *esc, float *ys) {
    if (!wubu_vk_ready()) return 0;
    const int ty = GGML_TYPE_IQ1_S;
    if (n_pos < 1 || n_pos > VK_LANE_MAX_POS || n_exps <= 0 || n_exps > VK_LANE_MAX_EXPS) return 0;
    if (n_in <= 0 || n_in > VK_LANE_MAX_IN || (n_in % 256)) return 0;
    if (dff <= 0 || 2 * dff * n_exps > n_rows_total || n_rows_total > VK_LANE_MAX_ROWS) return 0;
    if ((size_t) n_pos * (size_t) n_in * sizeof(float) > (size_t) VK_LANE_MAX_IN * 2 * VK_MULTI_MAX * sizeof(float)) return 0;
    VkPipeline pipe = pipe_guact();
    if (pipe == VK_NULL_HANDLE) return 0;
    entry *e = cache_get_pinned(id);
    if (!e) { e = cache_upload_iq(id, rows, ty, n_rows_total, n_in); if (!e) return 0; entry_pin(e); }
    else { L.hits++; if (e->ty != ty || e->n_in != n_in || e->n_rows != n_rows_total) { entry_unpin(e); return 0; } }
    /* stage F32 activations + escales into the shared host buffers (lane mutex held by the wrapper) */
    memcpy(L.act_map, xs, (size_t) n_pos * (size_t) n_in * sizeof(float));
    memcpy(L.acts_map, esc, (size_t) n_exps * sizeof(float));
    for (int k = 0; k < n_exps; ++k) L.expo_map[k] = (uint32_t) ((size_t) idx[k] * (size_t) (2 * dff));
    struct { uint32_t n_out, nblk, n_exps, n_pos, astride, dff, ystride; } pc = {
        (uint32_t) (2 * dff), (uint32_t) (n_in / 256), (uint32_t) n_exps, (uint32_t) n_pos,
        (uint32_t) n_in, (uint32_t) dff, (uint32_t) (n_exps * dff) };
    const uint32_t per = (uint32_t) ((dff + IQ_ROWS_WG(iq_slot(ty)) - 1) / IQ_ROWS_WG(iq_slot(ty)));
    const uint32_t groups = (uint32_t) n_exps * per;
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(L.cb, &bi);
    {
        VkBufferCopy ca = { 0, 0, (VkDeviceSize) n_pos * (VkDeviceSize) n_in * 4u };
        VkBufferCopy cs = { 0, 0, (VkDeviceSize) n_exps * 4u };
        vkCmdCopyBuffer(L.cb, L.act, L.dact, 1, &ca);
        vkCmdCopyBuffer(L.cb, L.acts, L.dacts, 1, &cs);
        VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(L.cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, NULL, 0, NULL);
    }
    vkCmdBindPipeline(L.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(L.cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl_guact, 0, 1, &e->dsg, 0, NULL);
    vkCmdPushConstants(L.cb, g_pl_guact, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
    vkCmdDispatch(L.cb, groups, 1, 1);
    vkEndCommandBuffer(L.cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &L.cb;
    ++g_vk_subs;
        up_flush();   /* ASYNC_UP boundary flush (no-op when nothing pending) */
    if (vk_submit_locked(&si, L.fence) != VK_SUCCESS) { entry_unpin(e); return 0; }
    if (vk_counted_wait(L.dev, 1, &L.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) { entry_unpin(e); return 0; }
    vkResetFences(L.dev, 1, &L.fence);
    { VkMappedMemoryRange mr = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE };
      mr.memory = L.outm; mr.offset = 0; mr.size = VK_WHOLE_SIZE;
      vkInvalidateMappedMemoryRanges(L.dev, 1, &mr); }
    memcpy(ys, L.out_map, (size_t) n_pos * (size_t) n_exps * (size_t) dff * sizeof(float));
    entry_unpin(e);
    return 1;
}


int wubu_vk_iq_guact(int64_t id, const void *rows, int n_rows_total, int n_in,
                     const int *idx, int n_exps, int dff, const float *xs, int n_pos,
                     const float *esc, float *ys) {
    if (t_iq_hold) return 0;
    pthread_mutex_lock(&g_vk_lane_mtx);
    t_iq_hold = 1;
    const int rc = wubu_vk_iq_guact_inner(id, rows, n_rows_total, n_in, idx, n_exps, dff, xs, n_pos, esc, ys);
    t_iq_hold = 0;
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}

/* ---- N-stationary expert lane ------------------------------------------------------------------------------------
 * _np loads a 256-block once and dots FOUR positions (vec4). The measured marginal cost of the union path is flat at
 * ~81 ms/token -- one slab read per four positions -- so the lever is positions-per-slab-read, not IQ decode (the earlier
 * in-shader experiment found decode-skipped == same speed: loads were the floor). This dispatches the same work with NS_N
 * positions per launch (shaders/iq2_group_ns.comp, NS_N=8), halving the passes over the slab. It reuses the 12-byte PC2
 * layout and the same descriptor set as the 1-row pipeline: no new bindings, no new staging, no new buffers.
 * Opt-in behind IN2_NS until it beats _np at equal n_tok on the marginal term. */
static VkPipeline pipe_ns(int slot) {
    if (slot < 0 || slot > 4) return VK_NULL_HANDLE;
    if (L.pipeg_ns[slot] != VK_NULL_HANDLE) return L.pipeg_ns[slot];
    if (L.plg == VK_NULL_HANDLE && pipe_for(slot) == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    VkShaderModule sh = load_spv("shaders/iq2_group_ns.spv");
    if (sh == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = sh; cpi.stage.pName = "main";
    cpi.layout = L.plg;
    if (vkCreateComputePipelines(L.dev, VK_NULL_HANDLE, 1, &cpi, NULL, &L.pipeg_ns[slot]) != VK_SUCCESS)
        L.pipeg_ns[slot] = VK_NULL_HANDLE;
    vkDestroyShaderModule(L.dev, sh, NULL);
    return L.pipeg_ns[slot];
}

int wubu_vk_iq_group_ns(int64_t id, const void *rows, int ty, int n_rows_total, int n_in,
                        const int *idx, int n_exps, int n_out, const float *X, int n_pos, float *Y){
    if (t_iq_hold) return 0;   /* caller thread already owns an iq submission; decline to CPU */
    pthread_mutex_lock(&g_vk_lane_mtx);
    t_iq_hold = 1;
    const int rc = wubu_vk_iq_group_ns_inner(id, rows, ty, n_rows_total, n_in, idx, n_exps, n_out, X, n_pos, Y);
    t_iq_hold = 0;
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}

int wubu_vk_iq_group_ns_inner(int64_t id, const void *rows, int ty, int n_rows_total, int n_in,
                        const int *idx, int n_exps, int n_out, const float *X, int n_pos, float *Y) {
    if (!wubu_vk_ready() || !getenv("IN2_NS")) return 0;
    /* NS_N is baked into the shader at build time (-DNS_N=...). Handing it any other count writes a different number of output
     * rows than the caller expects, so the count is a contract, not a hint: decline rather than silently do partial work. The
     * value must be kept in step with whatever shaders/iq2_group_ns.spv was compiled from, which is what IN2_NSN exists for --
     * it lets N=1, 2, 8 be tested against the same code path instead of against three different callers. */
    static int ns_n = 0;
    if (!ns_n) { const char *_e = getenv("IN2_NSN"); ns_n = _e ? atoi(_e) : 8; if (ns_n < 1 || ns_n > 64) ns_n = 8; }
    if (n_pos != ns_n) return 0;
    if ((size_t) n_pos * (size_t) (n_in / 4) > 65536u) return 0;
    const int slot = iq_slot(ty);
    if (slot < 0 || n_exps <= 0 || n_exps > VK_LANE_MAX_EXPS) return 0;
    const int be = gguf_block_elems(ty);   /* elements per block for this type: ask the owner */
    if (n_in <= 0 || n_in > VK_LANE_MAX_IN / 4 || (n_in % be)) return 0;
    if ((size_t) n_exps * (size_t) n_out > (size_t) VK_LANE_MAX_ROWS) return 0;
    if (getenv("IN2_NSDBG")) fprintf(stderr, "NSDBG ns n_in=%d n_out=%d n_rows=%d nblocks=%d astride=%d expo0=%u\n",
                                     n_in, n_out, n_rows_total, n_in / be, (n_in / be) * 64,
                                     (unsigned) ((size_t) idx[0] * (size_t) n_out));
    VkPipeline pipe = pipe_ns(slot);
    if (pipe == VK_NULL_HANDLE) return 0;
    entry *e = cache_get_pinned(id);
    if (!e) { e = cache_upload_iq(id, rows, ty, n_rows_total, n_in); if (!e) return 0; entry_pin(e); }
    else { L.hits++; if (e->ty != ty || e->n_in != n_in || e->n_rows != n_rows_total) { entry_unpin(e); return 0; } }
    const int ngroups = n_in / 32, nblocks = n_in / be;
    tl_act_map = L.act_map; tl_acts_map = L.acts_map;   /* shared staging (lane mutex held by caller) */
    for (int p = 0; p < n_pos; ++p) quant_act_at(X + (size_t) p * (size_t) n_in, ngroups, p * ngroups * 8, p * ngroups);
    for (int k = 0; k < n_exps; ++k) L.expo_map[k] = (uint32_t) ((size_t) idx[k] * (size_t) n_out);
    struct { uint32_t n_out, nblk, n_exps; } pc = { (uint32_t) n_out, (uint32_t) nblocks, (uint32_t) n_exps };
    const uint32_t per = (uint32_t) ((n_out + VK_LANE_ROWS_WG - 1) / VK_LANE_ROWS_WG);
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(L.cb, &bi);
    {
        const VkDeviceSize ab = (VkDeviceSize) n_pos * (VkDeviceSize) ngroups * 8u * 4u;
        const VkDeviceSize sb = (VkDeviceSize) n_pos * (VkDeviceSize) ngroups * 4u;
        VkBufferCopy ca = { 0, 0, ab }, cs = { 0, 0, sb };
        vkCmdCopyBuffer(L.cb, L.act, L.dact, 1, &ca);
        vkCmdCopyBuffer(L.cb, L.acts, L.dacts, 1, &cs);
        VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(L.cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, NULL, 0, NULL);
    }
    vkCmdBindPipeline(L.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(L.cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.plg, 0, 1, &e->dsg, 0, NULL);
    vkCmdPushConstants(L.cb, L.plg, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
    vkCmdDispatch(L.cb, (uint32_t) n_exps * per, 1, 1);
    vkEndCommandBuffer(L.cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &L.cb;
        up_flush();   /* ASYNC_UP boundary flush (no-op when nothing pending) */
    ++g_vk_subs; if (vk_submit_locked(&si, L.fence) != VK_SUCCESS) { entry_unpin(e); return 0; }
    L.iq_dispatches++;
    L.iq_pending = n_pos * n_exps * n_out;
    const int _rc = iq_collect_shared(Y); entry_unpin(e); return _rc;
}

/* ---- Q2_0 down projection: the whole tensor, once per layer, indexed by expert -------------------------------
 * Down is ty42 Q2_0 (18-byte blocks of 64 weights, K=1152), which the group lane refuses because it is built on 256-
 * weight blocks -- so it gets the fifth slot, a hand-written kernel and this entry point. It is also the only projection
 * where the eight experts of a visit do NOT share an input, so the activation is per expert (n_exps * K floats, expert e
 * at e * K, staged device-local in the same submission).
 *
 * The tensor is uploaded ONCE PER LAYER (128 slabs, 95 MB) and the eight experts of a visit are picked out with expo[],
 * exactly as the IQ group lane does. Uploading per expert instead is what the first version did, and it is wrong twice
 * over: the same 746 KB slab arrives again whenever the router picks that expert on a later token, and the cache (512
 * entries) is exhausted after two tokens by a set that can reach 3072 slabs -- at which point the call declines, the
 * engine keeps the previous token's result, and the sequence degenerates into the same token forever. Fifteen layers of
 * that is a 128-token run reporting a single repeated id.
 *
 * Returns 0 on success (the convention the engine's multi-expert call site uses), negative on decline. */
int wubu_vk_q20_group(int64_t id, const void *rows, int n_rows_total, int n_in,
                      const int *idx, int n_exps, int n_out, const float *const *xs, float **ys){
    if (t_iq_hold) return 0;   /* caller thread already owns an iq submission; decline to CPU */
    pthread_mutex_lock(&g_vk_lane_mtx);
    t_iq_hold = 1;
    const int rc = wubu_vk_q20_group_inner(id, rows, n_rows_total, n_in, idx, n_exps, n_out, xs, ys);
    t_iq_hold = 0;
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}


/* ============================================================
 * dn arena (7h): Strata expert-cache shape for ty42 Q2_0 down slabs.
 * ONE carved device buffer; a slab is an offset (slot). Residency table
 * key->slot, NO eviction (Strata base policy): first-come fills, the rest
 * stay CPU misses. Fill = thin pack (strided memcpy) + one staged copy.
 * Slots are uniform size (dn slabs are one shape per model). */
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
static q20_arena_t Q20A;
static VkPipeline g_pipe_q20pack; static VkPipelineLayout g_pl_q20pack; static VkDescriptorSetLayout g_dsl_q20pack;
static int q20pack_ready(void);
int wubu_vk_q20_arena_ready(void) { return Q20A.ready; }
void wubu_vk_q20_arena_stats(long *hits, long *misses, long *fills, int *slots_used, int *slots_total) {
    if (hits) *hits = Q20A.hits; if (misses) *misses = Q20A.misses; if (fills) *fills = Q20A.fills;
    if (slots_used) *slots_used = Q20A.nused; if (slots_total) *slots_total = Q20A.nslots;
}
static int q20a_kernel_ready(void) {
    if (Q20A.pipe) return 1;
    if (Q20A.failed) return 0;
    VkDescriptorSetLayoutBinding b[4];
    for (int i = 0; i < 4; ++i) { b[i].binding = (uint32_t) i; b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; b[i].descriptorCount = 1; b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; b[i].pImmutableSamplers = NULL; }
    VkDescriptorSetLayoutCreateInfo li = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    li.bindingCount = 4; li.pBindings = b;
    if (vkCreateDescriptorSetLayout(L.dev, &li, NULL, &Q20A.dsl) != VK_SUCCESS) { Q20A.failed = 1; return 0; }
    VkPushConstantRange r = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 24 };
    VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    pli.setLayoutCount = 1; pli.pSetLayouts = &Q20A.dsl; pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &r;
    if (vkCreatePipelineLayout(L.dev, &pli, NULL, &Q20A.pl) != VK_SUCCESS) { Q20A.failed = 1; return 0; }
    VkShaderModule sh = load_spv("shaders/q2_0_arena.spv");
    if (sh == VK_NULL_HANDLE) { Q20A.failed = 1; return 0; }
    VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = sh; cpi.stage.pName = "main";
    cpi.layout = Q20A.pl;
    if (vkCreateComputePipelines(L.dev, VK_NULL_HANDLE, 1, &cpi, NULL, &Q20A.pipe) != VK_SUCCESS) { Q20A.failed = 1; return 0; }
    vkDestroyShaderModule(L.dev, sh, NULL);
    static VkDescriptorPool pool;
    VkDescriptorPoolSize psz = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4 };
    VkDescriptorPoolCreateInfo dp = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dp.maxSets = 1; dp.poolSizeCount = 1; dp.pPoolSizes = &psz;
    if (!pool && vkCreateDescriptorPool(L.dev, &dp, NULL, &pool) != VK_SUCCESS) { Q20A.failed = 1; return 0; }
    VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    ai.descriptorPool = pool; ai.descriptorSetCount = 1; ai.pSetLayouts = &Q20A.dsl;
    if (vkAllocateDescriptorSets(L.dev, &ai, &Q20A.ds) != VK_SUCCESS) { Q20A.failed = 1; return 0; }
    /* GPU-pack set (raw staging -> arena buf), same insert path as the graph helper below */
    { static VkDescriptorPool ppool; static VkDescriptorSet pds;
      if (!q20pack_ready()) { Q20A.failed = 1; return 0; }
      VkDescriptorPoolSize psz2 = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 };
      VkDescriptorPoolCreateInfo dp2 = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
      dp2.maxSets = 1; dp2.poolSizeCount = 1; dp2.pPoolSizes = &psz2;
      if (!ppool && vkCreateDescriptorPool(L.dev, &dp2, NULL, &ppool) != VK_SUCCESS) { Q20A.failed = 1; return 0; }
      VkDescriptorSetAllocateInfo ai2 = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
      ai2.descriptorPool = ppool; ai2.descriptorSetCount = 1; ai2.pSetLayouts = &g_dsl_q20pack;
      if (!pds && vkAllocateDescriptorSets(L.dev, &ai2, &pds) != VK_SUCCESS) { Q20A.failed = 1; return 0; }
      Q20A.pack_ds = pds;
    }
    return 1;
}
int wubu_vk_q20_arena_init(int rows, int n_in) {
    if (Q20A.ready) return (Q20A.rows == rows && Q20A.n_in == n_in) ? 1 : 0;
    if (Q20A.failed || rows <= 0 || n_in <= 0 || (n_in % 64) || ((n_in / 64) & 1)) return 0;
    const char *ev = getenv("WUBU_VK_DN_ARENA_MB");
    const size_t want = ev ? (size_t) atoll(ev) * 1024u * 1024u : (size_t) 768u * 1024u * 1024u;
    if (!want) return 0;   /* WUBU_VK_DN_ARENA_MB=0 disables */
    if (!wubu_vk_ready() || !q20a_kernel_ready()) { Q20A.failed = 1; return 0; }
    const int nblk = n_in / 64;
    const size_t qbytes = (size_t) rows * (size_t) nblk * 16u;
    const size_t slot_bytes = (qbytes + (size_t) rows * (size_t) (nblk / 2) * 4u + 15u) & ~(size_t) 15u;
    const int nslots = (int) (want / slot_bytes);
    if (nslots < 16) return 0;
    const size_t abytes = (size_t) nslots * slot_bytes;
    pthread_mutex_lock(&g_vk_lane_mtx);
    int ok = buf_make(abytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &Q20A.buf, &Q20A.mem, NULL);
    ok = ok && buf_make(slot_bytes * 8u, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1,
                        &Q20A.stage, &Q20A.stagem, (float **) &Q20A.stagep);
    ok = ok && buf_make((size_t) VK_LANE_MAX_EXPS * (size_t) n_in * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1,
                        &Q20A.xbuf, &Q20A.xm, &Q20A.xmap);
    ok = ok && buf_make((size_t) VK_LANE_MAX_EXPS * (size_t) rows * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 1,
                        &Q20A.obuf, &Q20A.om, &Q20A.omap);
    if (getenv("IN2_Q20A_DBG")) fprintf(stderr, "Q20A ckpt bufs ok=%d qfam=%u\n", ok, L.qfam);
    if (ok) {
        static VkCommandPool pool;
        VkCommandPoolCreateInfo cpi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
        cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpi.queueFamilyIndex = L.qfam;
        if (!pool) ok = vkCreateCommandPool(L.dev, &cpi, NULL, &pool) == VK_SUCCESS;
        if (ok) {
            VkCommandBufferAllocateInfo cai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
            cai.commandPool = pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
            ok = vkAllocateCommandBuffers(L.dev, &cai, &Q20A.cb) == VK_SUCCESS;
        }
        if (getenv("IN2_Q20A_DBG")) fprintf(stderr, "Q20A ckpt pool+cb ok=%d\n", ok);
        VkFenceCreateInfo fi = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        ok = ok && vkCreateFence(L.dev, &fi, NULL, &Q20A.fence) == VK_SUCCESS;
    }
    pthread_mutex_unlock(&g_vk_lane_mtx);
    if (!ok) { Q20A.failed = 1; return 0; }
    Q20A.tab = calloc(16384, sizeof(*Q20A.tab));
    if (!Q20A.tab) { Q20A.failed = 1; return 0; }
    for (int i = 0; i < 16384; ++i) Q20A.tab[i].slot = -1;
    Q20A.slot_cnt = calloc((size_t) nslots, sizeof(long));
    Q20A.slot_last = calloc((size_t) nslots, sizeof(long));
    Q20A.slot_key = calloc((size_t) nslots, sizeof(int64_t));
    if (!Q20A.slot_cnt || !Q20A.slot_last || !Q20A.slot_key) { Q20A.failed = 1; return 0; }
    Q20A.tmask = 16383;
    Q20A.slot_bytes = slot_bytes; Q20A.qbytes = qbytes; Q20A.nslots = nslots;
    Q20A.rows = rows; Q20A.n_in = n_in; Q20A.nblk = nblk;
    g_q20_arena_bytes = abytes;
    if (getenv("IN2_Q20A_DBG")) fprintf(stderr, "Q20A ckpt fence+tab ok\n");
    /* descriptors: whole arena bound twice (quants view + scale view), x, y */
    VkDescriptorBufferInfo dbi[4] = {0};
    dbi[0].buffer = Q20A.buf; dbi[0].offset = 0; dbi[0].range = abytes;
    dbi[1].buffer = Q20A.buf; dbi[1].offset = 0; dbi[1].range = abytes;
    dbi[2].buffer = Q20A.xbuf; dbi[2].offset = 0; dbi[2].range = VK_WHOLE_SIZE;
    dbi[3].buffer = Q20A.obuf; dbi[3].offset = 0; dbi[3].range = VK_WHOLE_SIZE;
    VkWriteDescriptorSet wr[4] = {0};
    if (getenv("IN2_Q20A_DBG")) fprintf(stderr, "Q20A ckpt ds=%p buf=%p x=%p o=%p\n", (void*) Q20A.ds, (void*) Q20A.buf, (void*) Q20A.xbuf, (void*) Q20A.obuf);
    for (int i = 0; i < 4; ++i) { wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wr[i].dstSet = Q20A.ds; wr[i].dstBinding = (uint32_t) i; wr[i].descriptorCount = 1; wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr[i].pBufferInfo = &dbi[i]; }
    vkUpdateDescriptorSets(L.dev, 4, wr, 0, NULL);
    Q20A.ready = 1;
    if (getenv("IN2_VK_DEBUG")) fprintf(stderr, "q20 arena: %d slots x %zu B = %.0f MB\n", nslots, slot_bytes, abytes / 1e6);
    return 1;
}
static int q20a_slot_of(int64_t key) {
    if (!Q20A.tab) return -1;
    uint32_t h = (uint32_t) (key * 0x9E3779B97F4A7C15ULL >> 32) ^ (uint32_t) key;
    for (int i = 0; i < 16384; ++i) {
        const int idx = (h + i) & Q20A.tmask;
        if (Q20A.tab[idx].slot == -1) return -1;
        if (Q20A.tab[idx].slot == -2) continue;   /* eviction tombstone */
        if (Q20A.tab[idx].key == key) return Q20A.tab[idx].slot;
    }
    return -1;
}
/* Adaptive tier (Strata --adapt shape, LFU+recency victim per Mira/FlashMoE):
 * evict lowest (hit count, then oldest use); counts halve every 2048 fills (window). */
static void q20a_tab_insert(int64_t key, int slot) {
    uint32_t h = (uint32_t) (key * 0x9E3779B97F4A7C15ULL >> 32) ^ (uint32_t) key;
    int place = -1;
    for (int i = 0; i < 16384; ++i) {
        const int idx = (h + i) & Q20A.tmask;
        if (Q20A.tab[idx].slot == -1) { if (place < 0) place = idx; break; }
        if (Q20A.tab[idx].slot == -2 && place < 0) place = idx;
        else if (Q20A.tab[idx].slot >= 0 && Q20A.tab[idx].key == key) { Q20A.tab[idx].slot = slot; return; }
    }
    if (place >= 0) { Q20A.tab[place].key = key; Q20A.tab[place].slot = slot; }
}
static void q20a_tab_invalidate(int64_t key) {
    uint32_t h = (uint32_t) (key * 0x9E3779B97F4A7C15ULL >> 32) ^ (uint32_t) key;
    for (int i = 0; i < 16384; ++i) {
        const int idx = (h + i) & Q20A.tmask;
        if (Q20A.tab[idx].slot == -1) return;
        if (Q20A.tab[idx].slot >= 0 && Q20A.tab[idx].key == key) { Q20A.tab[idx].slot = -2; return; }
    }
}
static int q20a_slot_alloc(int64_t key) {
    if (++Q20A.fills_since_decay >= 2048) {
        Q20A.fills_since_decay = 0;
        for (int i = 0; i < Q20A.nslots; ++i) Q20A.slot_cnt[i] >>= 1;
    }
    int slot;
    if (Q20A.nused < Q20A.nslots) slot = Q20A.nused++;
    else {
        slot = 0;
        for (int i = 1; i < Q20A.nslots; ++i)
            if (Q20A.slot_cnt[i] < Q20A.slot_cnt[slot] ||
                (Q20A.slot_cnt[i] == Q20A.slot_cnt[slot] && Q20A.slot_last[i] < Q20A.slot_last[slot])) slot = i;
        q20a_tab_invalidate(Q20A.slot_key[slot]);
    }
    Q20A.slot_key[slot] = key;
    Q20A.slot_cnt[slot] = 2;                 /* admission credit: not instantly evictable (LRU pollution guard) */
    if (getenv("IN2_Q20A_STATS") && (Q20A.fills % 1000) == 999)
        fprintf(stderr, "[Q20A] fills=%ld hits=%ld misses=%ld slots=%d/%d\n", Q20A.fills, Q20A.hits, Q20A.misses, Q20A.nused, Q20A.nslots);
    Q20A.slot_last[slot] = ++Q20A.tick;
    return slot;
}
int wubu_vk_q20_arena_slot(int64_t key) {
    if (!Q20A.ready) return -1;
    const int s = q20a_slot_of(key);
    if (s >= 0) { ++Q20A.hits; Q20A.slot_cnt[s]++; Q20A.slot_last[s] = ++Q20A.tick; } else ++Q20A.misses;
    return s;
}
int wubu_vk_q20_arena_fill(int64_t key, const void *raw_slab) {
    if (!Q20A.ready || !raw_slab) return -1;
    const int have = q20a_slot_of(key);
    if (have >= 0) return have;
    if (!getenv("IN2_Q20A_NOEVICT") && Q20A.nused >= Q20A.nslots) { /* adaptive: alloc evicts coldest */ }
    else if (Q20A.nused >= Q20A.nslots) return -1;   /* IN2_Q20A_NOEVICT: Strata base policy */
    const int rows = Q20A.rows, nblk = Q20A.nblk;
    const unsigned char *src = raw_slab;
    /* GPU pack (default): CPU is only the DMA feeder (memcpy raw -> staging);
     * pack dispatch writes the arena slot directly. Host loop is the fallback. */
    if (!getenv("IN2_Q20A_HOSTPACK") && Q20A.pack_ds && g_pipe_q20pack) {
        const size_t raw_bytes = (size_t) rows * (size_t) nblk * 18u;
        memcpy(Q20A.stagep, src, raw_bytes);
        const int slot = q20a_slot_alloc(key);
        { VkDescriptorBufferInfo dbi[2] = { { Q20A.stage, 0, VK_WHOLE_SIZE }, { Q20A.buf, 0, VK_WHOLE_SIZE } };
          VkWriteDescriptorSet wr[2]; memset(wr, 0, sizeof wr);
          for (int i = 0; i < 2; ++i) { wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wr[i].dstSet = Q20A.pack_ds; wr[i].dstBinding = (uint32_t) i; wr[i].descriptorCount = 1; wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr[i].pBufferInfo = &dbi[i]; }
          vkUpdateDescriptorSets(L.dev, 2, wr, 0, NULL); }
        vkResetCommandBuffer(Q20A.cb, 0);
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        vkBeginCommandBuffer(Q20A.cb, &bi);
        vkCmdBindPipeline(Q20A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pipe_q20pack);
        vkCmdBindDescriptorSets(Q20A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl_q20pack, 0, 1, &Q20A.pack_ds, 0, NULL);
        const uint32_t qoff = (uint32_t) ((size_t) slot * Q20A.slot_bytes / 4u);
        const uint32_t soff = qoff + (uint32_t) (Q20A.qbytes / 4u);
        { struct { uint32_t qoff, soff, roff, nblk_, mode, n_items; } pc = { qoff, soff, 0u, (uint32_t) nblk, 0u, (uint32_t) (rows * nblk) };
          vkCmdPushConstants(Q20A.cb, g_pl_q20pack, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
          vkCmdDispatch(Q20A.cb, (pc.n_items + 255u) / 256u, 1, 1); }
        { VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
          mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
          vkCmdPipelineBarrier(Q20A.cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL); }
        { struct { uint32_t qoff, soff, roff, nblk_, mode, n_items; } pc = { qoff, soff, 0u, (uint32_t) nblk, 1u, (uint32_t) (rows * (nblk / 2)) };
          vkCmdPushConstants(Q20A.cb, g_pl_q20pack, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
          vkCmdDispatch(Q20A.cb, (pc.n_items + 255u) / 256u, 1, 1); }
        vkEndCommandBuffer(Q20A.cb);
        VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
        si.commandBufferCount = 1; si.pCommandBuffers = &Q20A.cb;
        vkResetFences(L.dev, 1, &Q20A.fence);
        ++g_vk_subs;
        if (vk_submit_locked(&si, Q20A.fence) == VK_SUCCESS &&
            vk_counted_wait(L.dev, 1, &Q20A.fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS) {
            q20a_tab_insert(key, slot);
            ++Q20A.fills;
            return slot;
        }
        return -1;   /* GPU pack failed: decline (caller falls back) */
    }
    unsigned char *qd = Q20A.stagep;
    uint32_t *sw = (uint32_t *) (Q20A.stagep + Q20A.qbytes);
    const int rb = nblk * 18;   /* raw Q2_0 row bytes: 18 B/block */
    #pragma omp parallel for schedule(static) if (rows > 512)
    for (int r = 0; r < rows; ++r) {
        const unsigned char *srow = src + (size_t) r * rb;
        unsigned char *drow = qd + (size_t) r * nblk * 16;
        for (int b = 0; b < nblk; ++b) memcpy(drow + (size_t) b * 16, srow + (size_t) b * 18 + 2, 16);
        uint32_t *srow_w = sw + (size_t) r * (nblk / 2);
        for (int wb = 0; wb < nblk / 2; ++wb) {
            uint16_t h0, h1;
            memcpy(&h0, srow + (size_t) (2 * wb) * 18, 2);
            memcpy(&h1, srow + (size_t) (2 * wb + 1) * 18, 2);
            srow_w[wb] = (uint32_t) h0 | ((uint32_t) h1 << 16);
        }
    }
    const int slot = q20a_slot_alloc(key);
    vkResetCommandBuffer(Q20A.cb, 0);
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(Q20A.cb, &bi);
    VkBufferCopy cp = { 0, (VkDeviceSize) slot * Q20A.slot_bytes, Q20A.slot_bytes };
    vkCmdCopyBuffer(Q20A.cb, Q20A.stage, Q20A.buf, 1, &cp);
    vkEndCommandBuffer(Q20A.cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &Q20A.cb;
    vkResetFences(L.dev, 1, &Q20A.fence);
    ++g_vk_subs;
    if (vk_submit_locked(&si, Q20A.fence) != VK_SUCCESS) return -1;
    if (vk_counted_wait(L.dev, 1, &Q20A.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return -1;
    q20a_tab_insert(key, slot);
    ++Q20A.fills;
    return slot;
}
/* Batched fill: host memcpy (DMA feeder) + ONE CB of pack dispatches + one submit/wait. */
int wubu_vk_q20_arena_fill_batch(const int64_t *keys, const void **raws, int n, int *slots_out) {
    if (!Q20A.ready || !keys || !raws || !slots_out || n < 1 || n > 8) return 0;
    if (getenv("IN2_Q20A_HOSTPACK") || !Q20A.pack_ds || !g_pipe_q20pack) return 0;
    const int rows = Q20A.rows, nblk = Q20A.nblk;
    const size_t raw_bytes = (size_t) rows * (size_t) nblk * 18u;
    for (int i = 0; i < n; ++i) {
        slots_out[i] = q20a_slot_alloc(keys[i]);
        memcpy(Q20A.stagep + (size_t) i * Q20A.slot_bytes, raws[i], raw_bytes);
    }
    { VkDescriptorBufferInfo dbi[2] = { { Q20A.stage, 0, VK_WHOLE_SIZE }, { Q20A.buf, 0, VK_WHOLE_SIZE } };
      VkWriteDescriptorSet wr[2]; memset(wr, 0, sizeof wr);
      for (int i = 0; i < 2; ++i) { wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wr[i].dstSet = Q20A.pack_ds; wr[i].dstBinding = (uint32_t) i; wr[i].descriptorCount = 1; wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr[i].pBufferInfo = &dbi[i]; }
      vkUpdateDescriptorSets(L.dev, 2, wr, 0, NULL); }
    vkResetCommandBuffer(Q20A.cb, 0);
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(Q20A.cb, &bi);
    vkCmdBindPipeline(Q20A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pipe_q20pack);
    vkCmdBindDescriptorSets(Q20A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl_q20pack, 0, 1, &Q20A.pack_ds, 0, NULL);
    for (int i = 0; i < n; ++i) {
        const uint32_t qoff = (uint32_t) ((size_t) slots_out[i] * Q20A.slot_bytes / 4u);
        const uint32_t soff = qoff + (uint32_t) (Q20A.qbytes / 4u);
        const uint32_t roff = (uint32_t) ((size_t) i * Q20A.slot_bytes / 4u);
        { struct { uint32_t qoff, soff, roff, nblk_, mode, n_items; } pc = { qoff, soff, roff, (uint32_t) nblk, 0u, (uint32_t) (rows * nblk) };
          vkCmdPushConstants(Q20A.cb, g_pl_q20pack, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
          vkCmdDispatch(Q20A.cb, (pc.n_items + 255u) / 256u, 1, 1); }
        { VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
          mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
          vkCmdPipelineBarrier(Q20A.cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL); }
        { struct { uint32_t qoff, soff, roff, nblk_, mode, n_items; } pc = { qoff, soff, roff, (uint32_t) nblk, 1u, (uint32_t) (rows * (nblk / 2)) };
          vkCmdPushConstants(Q20A.cb, g_pl_q20pack, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
          vkCmdDispatch(Q20A.cb, (pc.n_items + 255u) / 256u, 1, 1); }
        { VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
          mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
          vkCmdPipelineBarrier(Q20A.cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL); }
    }
    vkEndCommandBuffer(Q20A.cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &Q20A.cb;
    vkResetFences(L.dev, 1, &Q20A.fence);
    ++g_vk_subs;
    if (vk_submit_locked(&si, Q20A.fence) != VK_SUCCESS) return 0;
    if (vk_counted_wait(L.dev, 1, &Q20A.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return 0;
    for (int i = 0; i < n; ++i) { q20a_tab_insert(keys[i], slots_out[i]); ++Q20A.fills; }
    return 1;
}
int wubu_vk_q20_arena_run(const int64_t *keys, const float *act, float *eo, int got) {
    if (!Q20A.ready || got < 1 || got > VK_LANE_MAX_EXPS) return 0;
    int slots[VK_LANE_MAX_EXPS];
    for (int i = 0; i < got; ++i) { slots[i] = q20a_slot_of(keys[i]); if (slots[i] < 0) return 0; }
    memcpy(Q20A.xmap, act, sizeof(float) * (size_t) got * Q20A.n_in);
    vkResetCommandBuffer(Q20A.cb, 0);
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(Q20A.cb, &bi);
    vkCmdBindPipeline(Q20A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, Q20A.pipe);
    vkCmdBindDescriptorSets(Q20A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, Q20A.pl, 0, 1, &Q20A.ds, 0, NULL);
    for (int i = 0; i < got; ++i) {
        struct { uint32_t qoff, soff, n_rows, nblk, ybase, xoff; } pc;
        pc.qoff = (uint32_t) ((size_t) slots[i] * Q20A.slot_bytes / 16u);
        pc.soff = (uint32_t) (((size_t) slots[i] * Q20A.slot_bytes + Q20A.qbytes) / 4u);
        pc.n_rows = (uint32_t) Q20A.rows; pc.nblk = (uint32_t) Q20A.nblk;
        pc.ybase = (uint32_t) ((size_t) i * Q20A.rows);
        pc.xoff = (uint32_t) ((size_t) i * Q20A.n_in);
        vkCmdPushConstants(Q20A.cb, Q20A.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        vkCmdDispatch(Q20A.cb, (uint32_t) ((Q20A.rows + 7) / 8), 1, 1);
    }
    vkEndCommandBuffer(Q20A.cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &Q20A.cb;
    vkResetFences(L.dev, 1, &Q20A.fence);
    ++g_vk_subs;
    const double _at0 = getenv("IN2_Q20A_TIME") ? vk_now() : 0;
    if (vk_submit_locked(&si, Q20A.fence) != VK_SUCCESS) return 0;
    const double _at1 = getenv("IN2_Q20A_TIME") ? vk_now() : 0;
    if (vk_counted_wait(L.dev, 1, &Q20A.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return 0;
    ++g_vk_waits;
    if (getenv("IN2_Q20A_TIME")) { static double a_sub, a_wait; static long n_; ++n_; a_sub += _at1-_at0; a_wait += vk_now()-_at1;
        if ((n_ & 63) == 0) fprintf(stderr, "Q20ATIME n=%ld submit=%.1fus wait=%.1fus (got=%d)\n", n_, a_sub/n_*1e6, a_wait/n_*1e6, got); }
    memcpy(eo, Q20A.omap, sizeof(float) * (size_t) got * Q20A.rows);
    for (int i = 0; i < got; ++i) ++Q20A.hits;
    return 1;
}

int wubu_vk_q20_group_inner(int64_t id, const void *rows, int n_rows_total, int n_in,
                      const int *idx, int n_exps, int n_out, const float *const *xs, float **ys)
{
    if (!wubu_vk_ready()) return -1;
    if (n_exps <= 0 || n_exps > VK_LANE_MAX_EXPS || n_in <= 0 || (n_in % 64) != 0 || n_in > VK_LANE_MAX_IN) return -2;
    if (n_out <= 0 || n_rows_total < n_out) return -3;
    if ((size_t) n_exps * (size_t) n_out > (size_t) VK_LANE_MAX_ROWS) return -4;
    if (L.iq_pending) return -5;                     /* one submission in flight, as the group lane keeps it */
    if (getenv("IN2_DN_W")) { static int once; if (!once) { once = 1; fprintf(stderr, "VKQ20 fired: the down projection is on Vulkan\n"); } }
    const int nblk = n_in / 64;
    const unsigned long long rb = (unsigned long long) nblk * (unsigned long long) gguf_block_bytes(GGML_TYPE_Q2_0);
    if (!rows || (unsigned long long) n_rows_total * rb > (unsigned long long) VK_LANE_MAX_ROWS * rb) return -6;
    const double t0 = vk_now();
    for (int i = 0; i < n_exps; ++i) {
        if (!xs[i] || !ys[i] || idx[i] < 0 || idx[i] >= n_rows_total / n_out) return -7;
        L.expo_dn_map[i] = (uint32_t) (idx[i] * n_out);       /* expert e's slab starts here, in rows */
        memcpy(L.xq_map + (size_t) i * (size_t) n_in, xs[i], (size_t) n_in * sizeof(float));
    }
    entry *e = cache_get_pinned(id);
    if (!e) { e = cache_upload_iq(id, rows, 42, n_rows_total, n_in); if (e) entry_pin(e); }
    if (!e || e->ty != 42 || e->n_in != n_in || e->n_rows != n_rows_total) { if (e) entry_unpin(e); return -8; }
    L.q_fill += vk_now() - t0;
    VkPipeline pipe = pipe_for(4);
    if (pipe == VK_NULL_HANDLE) { entry_unpin(e); return -9; }
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(L.cb, &bi);
    {   /* the per-expert f32 activation, staged device-local so no workgroup fetches it over PCIe */
        const VkBufferCopy ca = { 0, 0, (VkDeviceSize) n_exps * (VkDeviceSize) n_in * 4u };
        vkCmdCopyBuffer(L.cb, L.xq, L.dxq, 1, &ca);
        VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(L.cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, NULL, 0, NULL);
    }
    const uint32_t total_rows = (uint32_t) n_exps * (uint32_t) n_out;
    const uint32_t groups = (total_rows + VK_LANE_ROWS_WG - 1) / VK_LANE_ROWS_WG;
    vkCmdBindPipeline(L.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(L.cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.plg, 0, 1, &e->dsg, 0, NULL);
    {   struct { uint32_t n_rows, nblk_, n_out_, ybase; } pc = { total_rows, (uint32_t) nblk, (uint32_t) n_out, 0u };
        vkCmdPushConstants(L.cb, L.plg, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &pc); }
    vkCmdDispatch(L.cb, groups, 1, 1);
    vkEndCommandBuffer(L.cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &L.cb;
    const double tw = vk_now();
        up_flush();   /* ASYNC_UP boundary flush (no-op when nothing pending) */
    ++g_vk_subs; if (vk_submit_locked(&si, L.fence) != VK_SUCCESS) { entry_unpin(e); return -10; }
    if (vk_counted_wait(L.dev, 1, &L.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) { entry_unpin(e); return -11; }
    vkResetFences(L.dev, 1, &L.fence);
    {   VkMappedMemoryRange mr = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE };
        mr.memory = L.outm; mr.offset = 0; mr.size = VK_WHOLE_SIZE;
        vkInvalidateMappedMemoryRanges(L.dev, 1, &mr); }
    L.iq_dispatch_s += vk_now() - tw;
    for (int i = 0; i < n_exps; ++i)
        memcpy(ys[i], L.out_map + (size_t) i * (size_t) n_out, (size_t) n_out * sizeof(float));
    L.q_calls++;
    if (getenv("IN2_Q2_DBG")) {
        extern void dot_row_q2_0(const unsigned char *, const float *, long, float *);
        float ref = 0.0f;
        const unsigned char *slab = (const unsigned char *) rows + (size_t) idx[0] * (size_t) n_out * (size_t) rb;
        dot_row_q2_0(slab, xs[0], (long) n_in, &ref);
        fprintf(stderr, "Q2VK n=%d K=%d n_out=%d total=%d nblk=%d e0=%d y0=%.6f ref=%.6f\n",
                n_exps, n_in, n_out, n_rows_total, nblk, idx[0], ys[0][0], ref);
        for (int q = 0; q < n_exps && q < 8; ++q) {
            const unsigned char *sl = (const unsigned char *) rows + (size_t) idx[q] * (size_t) n_out * (size_t) rb;
            float rf0 = 0.0f, rf7 = 0.0f;
            dot_row_q2_0(sl, xs[q], (long) n_in, &rf0);
            dot_row_q2_0((const unsigned char *) sl + (size_t) 7 * (size_t) rb, xs[q], (long) n_in, &rf7);
            fprintf(stderr, "Q2EXP q=%d e=%d expo=%u y0=%.6f ref=%.6f | y7=%.6f ref7=%.6f\n", q, idx[q],
                    L.expo_dn_map[q], ys[q][0], rf0, ys[q][7], rf7);
        }
    }
    entry_unpin(e); return 0;
}

static int bt_defer_collect_ctx(mv_ctx_t *cx);
static int wubu_vk_matvec_locked(int64_t tensor_id, const void *rows, int ty, int n_rows, int n_in, const float *x, int nn, float *y, mv_ctx_t *cx) {
    if (!wubu_vk_ready()) return 0;
    /* Two independent opt-ins, because the two call sites have opposite economics: the head is ONE 201024-row dispatch
     * where the card wins 3.9x, the layer projections are 203 small dispatches where it loses. A single flag forced
     * both, and the loss swamped the win (measured 4.32 tok/s against 8.00). */
    /* Type-aware opt-in. The K-quant projections (ty 12/13/14) are decided by the CALLER -- in2_matvec_nt defaults
     * them on now that they are parity-checked and measured 14% faster -- so this gate must not demand an env var for
     * them, or the caller's default is unreachable. Q8_0 projections (ty 8) stay behind IN2_VK and the head behind
     * IN2_VK_HEAD, each of which has its own economics. */
    if ((ty == 12 || ty == 13 || ty == 14) ? getenv("IN2_K_GPU") != NULL && atoi(getenv("IN2_K_GPU")) == 0
                                           : getenv("IN2_NO_VK8") != NULL)
        return 0;   /* ty8/23 default-on (measured 2026-12-08 post mv_ctx+spin: IN2_VK=1 13.06s vs def 15.00s @128tok, token-identical; opt out IN2_NO_VK8) */
    if (n_rows <= 0 || n_rows > VK_LANE_MAX_ROWS || n_in <= 0 || n_in > VK_LANE_MAX_IN || (n_in % 32)) return 0;
    if (ty != 8 && ty != 23 && ty != 12 && ty != 13 && ty != 14) return 0;
    if (ty >= 0 && ty < 64) wubu_vk_rows_ty[ty] += (long) n_rows * (long) (nn > 0 ? nn : 1);

    const int nblk = n_in / 32;
    entry *e = cache_get_pinned(tensor_id);
    if (!e) {
        e = cache_upload(tensor_id, rows, ty, n_rows, n_in, nblk);
        if (getenv("IN2_KDBG")) { static long mc, hc;
            if (!e) { if (mc++ < 4) fprintf(stderr, "VMISS id=%lld ty=%d rows=%d n_in=%d upload=NULL cache_n=%d\n", (long long) tensor_id, ty, n_rows, n_in, L.cache_n); }
            else { if (hc++ < 3) fprintf(stderr, "VNEW id=%lld ty=%d rows=%d n_in=%d\n", (long long) tensor_id, ty, n_rows, n_in); } }
        if (!e) return 0;
        entry_pin(e);   /* upload path: pin like the hit path (cache_get_pinned) */
    } else {
        L.hits++;
        if (e->n_rows != n_rows || e->n_in != n_in || e->ty != ty) { entry_unpin(e); return 0; }   /* same id, different shape: refuse */
    }

    /* The activation goes to the card as f32, exactly as the CPU dot consumes it (src/wubu_q8_dot.c: d * sum(q*x)
     * with x untouched). The int8 rounding that used to happen here -- amax/127, lrintf -- is what made this kernel
     * 11 % faster than the CPU path and wrong: it produced a different token stream at position 8. Same error class as
     * the down projection's activation rounding, fixed the same way: stop rounding, multiply the float. */
    if (nn < 1) { entry_unpin(e); return 0; }
    if (nn > VK_MULTI_MAX) { entry_unpin(e); return 0; }
    /* per-thread ctx (IN2_MV_CTX): own CB/fence/staging/sets; shared L.* otherwise */
    float *act_map = L.act_map, *sx_map = L.sx_map, *out_map = L.out_map;
    VkCommandBuffer cb = L.cb; VkFence fence = L.fence; VkDescriptorSet ds = e->ds;
    if (cx) {
        if (!mv_ctx_reserve_out(cx, (size_t) nn * (size_t) n_rows)) { entry_unpin(e); return 0; }
        act_map = cx->act_map; sx_map = cx->sx_map; out_map = cx->out_map;
        cb = cx->cb; fence = cx->fence;
        ds = mv_ctx_ds(e, cx);
        if (ds == VK_NULL_HANDLE) { entry_unpin(e); return 0; }
        if (cx->deferring) {
            const size_t act_cap = (size_t) VK_LANE_MAX_IN * 2u * VK_MULTI_MAX;
            const size_t sx_cap = (size_t) (VK_LANE_MAX_IN / 16) * VK_MULTI_MAX;
            if (cx->def_n >= 16 ||
                cx->def_act + (size_t) nn * (size_t) n_in > act_cap ||
                cx->def_sx + (size_t) nn * (size_t) (n_in / 16) > sx_cap ||
                cx->def_out + (size_t) nn * (size_t) n_rows > cx->out_cap) {
                if (!bt_defer_collect_ctx(cx)) { entry_unpin(e); return 0; }   /* flush, run immediate */
            }
        }
    }
    const size_t act_base = (cx && cx->deferring) ? cx->def_act : 0;
    const size_t sx_base = (cx && cx->deferring) ? cx->def_sx : 0;
    const size_t out_base = (cx && cx->deferring) ? cx->def_out : 0;
    for (int t = 0; t < nn; ++t)
        memcpy(act_map + act_base + (size_t) t * (size_t) n_in, x + (size_t) t * (size_t) n_in, (size_t) n_in * sizeof(float));
    /* The affine offset term: sum(x) over each 16-value sub-block, shared by every row of this dispatch. */
    for (int t = 0; t < nn; ++t)
        wubu_k_sumx(x + (size_t) t * (size_t) n_in, n_in, sx_map + sx_base + (size_t) t * (size_t) (n_in / 16));

    struct { uint32_t n_rows, nblk, xbase, ybase; } pc = { (uint32_t) n_rows, (uint32_t) nblk, 0u, 0u };
    const uint32_t groups = (uint32_t) ((n_rows + VK_LANE_ROWS_WG - 1) / VK_LANE_ROWS_WG);

    const int rec_defer = (cx && cx->deferring);
    if (!rec_defer) {
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        vkBeginCommandBuffer(cb, &bi);
    }
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.pl, 0, 1, &ds, 0, NULL);
    /* One recording, nn dispatches, ONE fence. The push-constant windows move per token, so the kernel costs the same
     * per token while the round trip is paid once for the batch instead of once per token. */
    for (int t = 0; t < nn; ++t) {
        pc.xbase = (uint32_t) (act_base + (size_t) t * (size_t) n_in);
        pc.ybase = (uint32_t) (out_base + (size_t) t * (size_t) n_rows);
        vkCmdPushConstants(cb, L.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &pc);
        vkCmdDispatch(cb, groups, 1, 1);
    }
    if (rec_defer) {
        cx->def_pend[cx->def_n].y = y;
        cx->def_pend[cx->def_n].off = out_base;
        cx->def_pend[cx->def_n].n = (size_t) nn * (size_t) n_rows;
        ++cx->def_n;
        cx->def_act += (size_t) nn * (size_t) n_in;
        cx->def_sx += (size_t) nn * (size_t) (n_in / 16);
        cx->def_out += (size_t) nn * (size_t) n_rows;
        entry_unpin(e);
        return 1;   /* recorded; submit+wait+copy happen at defer_collect */
    }
    vkEndCommandBuffer(cb);

    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    double t0 = vk_now();
    ++g_vk_subs; if (vk_submit_locked(&si, fence) != VK_SUCCESS) { entry_unpin(e); return 0; }
    if (vk_counted_wait(L.dev, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) { entry_unpin(e); return 0; }
    vkResetFences(L.dev, 1, &fence);
    L.dispatch_s += vk_now() - t0;
    L.dispatches++;

    const double tc = vk_now();
    memcpy(y, out_map, (size_t) nn * (size_t) n_rows * sizeof(float));
    L.copy_s += vk_now() - tc;

    entry_unpin(e); return 1;
}

/* EXTERNAL SYNCHRONISATION. The lane owns one command buffer, one fence and one residency cache, and Vulkan requires
 * external synchronisation for a VkQueue and for a command buffer in the recording state (spec "Threading Behavior":
 * commands may be called from several threads, but objects needing external sync must not be used concurrently).
 *
 * This was not academic: hooking the K projections in in2_matvec_nt put the lane inside the parallel expert loop, and
 * the validation layer reported, in one run,
 *     UNASSIGNED-Threading-MultipleThreads-Write
 *     VUID-vkBindBufferMemory-buffer-07459          (a buffer bound to memory twice)
 *     VUID-vkBeginCommandBuffer-commandBuffer-00049 (CB begun while already recording)
 *     VUID-vkQueueSubmit-fence-00064                (fence resubmitted while in flight)
 * i.e. 24 threads corrupting the shared state and the heap, which is why the upload "succeeded" and then the process
 * vanished. A mutex is the fix that matches the single-fence submission model: concurrent projections queue, and they
 * would be serialised by that one fence anyway. */

/* Multi-position Q2_0 down projection: one expert slab read serves n_pos tokens (shaders/q2_0_gemm_m.spv, slot 5).
 *
 * The M=1 entry above (wubu_vk_q20_group) is what makes prefill traffic per-token: its activation binding holds one vector per
 * expert, so the engine calls it once per token and every slab is re-read for every token -- MEASURED at 918 MB/token flat, 606 GB
 * for a 660-token prompt. Here the weight block is the outer loop and n_pos accumulators share it, so slab traffic drops by n_pos.
 *
 * xs is [expert][pos][n_in] and ys is [expert][pos][n_out], both flat and expert-major, matching binding 2 and binding 4. Every
 * expert must resolve to the same n_out and the same n_in; a caller with more tokens than capacity (see VK_LANE_POS_SHARE) chunks
 * by position, which costs a round trip per chunk instead of one per token.
 *
 * Returns 0 on success, negative on refusal --- the same contract as the M=1 entry, extended with:
 *   -12 n_pos out of range or staging capacity, -13 a pointer that does not match the layout. */
static int iq_ctx_chain_ensure(iq_ctx_t *cx);
static VkDescriptorSet iq_ctx_qds(iq_ctx_t *cx, const entry *e);
static int act_ready(void);

/* ---- iq_ctx POOL (worker-safe dn contexts) ----------------------------------------------------
 * First-touch iq_ctx creation from OMP workers deadlocked batch prefill: the holder wedged inside a
 * driver allocation under g_ctx_init_mtx while every other thread queued on it (gdb-verified).
 * The pool is created ONCE at lane ready() (serial, no submissions in flight), then checked out /
 * returned by pointer -- workers never allocate. Exhaustion declines to the shared path. */
#define WUBU_IQ_POOL 32
static iq_ctx_t *g_iq_pool[WUBU_IQ_POOL];
static int g_iq_pool_n, g_iq_pool_tried;
static pthread_mutex_t g_iq_pool_mtx = PTHREAD_MUTEX_INITIALIZER;
static void iq_pool_init(void) {
    pthread_mutex_lock(&g_iq_pool_mtx);
    if (g_iq_pool_tried) { pthread_mutex_unlock(&g_iq_pool_mtx); return; }
    g_iq_pool_tried = 1;
    pthread_mutex_lock(&g_vk_lane_mtx);   /* act_ready under the lane mutex (existing discipline) */
    const int aok = act_ready();
    pthread_mutex_unlock(&g_vk_lane_mtx);
    if (!aok) return;
    for (int i = 0; i < WUBU_IQ_POOL; ++i) {
        iq_ctx_t *cx = iq_ctx_create();
        if (!cx) break;
        if (!iq_ctx_chain_ensure(cx)) { iq_ctx_destroy(cx); break; }
        g_iq_pool[g_iq_pool_n++] = cx;   /* pool mutex held across init loop (checkout blocks briefly) */
    }
    pthread_mutex_unlock(&g_iq_pool_mtx);
    fprintf(stderr, "vk-iq-pool: %d contexts pre-created\n", g_iq_pool_n);
}
static iq_ctx_t *iq_pool_checkout(void) {
    if (!wubu_vk_ready()) return NULL;   /* device not up (batch first-touch): shared path/inner handles ready */
    if (!g_iq_pool_tried) iq_pool_init();   /* lazy, serialized; safe here: wrapper has not taken the lane lock yet */
    pthread_mutex_lock(&g_iq_pool_mtx);
    iq_ctx_t *cx = g_iq_pool_n > 0 ? g_iq_pool[--g_iq_pool_n] : NULL;
    pthread_mutex_unlock(&g_iq_pool_mtx);
    return cx;
}
static void iq_pool_return(iq_ctx_t *cx) {
    if (!cx) return;
    pthread_mutex_lock(&g_iq_pool_mtx);
    if (g_iq_pool_n < WUBU_IQ_POOL) g_iq_pool[g_iq_pool_n++] = cx;
    pthread_mutex_unlock(&g_iq_pool_mtx);
}
static int wubu_vk_q20_group_m_inner(int64_t id, const void *rows, int n_rows_total, int n_in,
                        const int *idx, int n_exps, int n_out, int n_pos,
                        const float *xs, float *ys, int ty, iq_ctx_t *cx);
int wubu_vk_q20_group_m(int64_t id, const void *rows, int n_rows_total, int n_in,
                        const int *idx, int n_exps, int n_out, int n_pos,
                        const float *xs, float *ys, int ty)
{
    /* Per-thread ctx path (default on): parallel expert-loop calls stop serializing on the lane
     * mutex. Declines to the shared path when the ctx staging cannot hold the shape or a deferred
     * visit is outstanding on this thread. */
    /* Pool ctx (pre-created at ready()): worker-safe, no first-touch allocations in parallel contexts.
     * Exhaustion declines to the shared path below. */
    if (!getenv("IN2_NO_DN_CTX") && xs && ys && n_exps > 0 && n_pos > 0 && n_in > 0 && n_out > 0 &&
        (size_t) n_exps * (size_t) n_pos * (size_t) n_in <= (size_t) VK_LANE_MAX_EXPS * (size_t) VK_LANE_MAX_IN &&
        (size_t) n_exps * (size_t) n_pos * (size_t) n_in <= (size_t) VK_LANE_MAX_IN * (VK_LANE_MAX_POS / 4) &&
        (size_t) n_exps * (size_t) n_pos * (size_t) n_out <= (size_t) VK_LANE_MAX_OUT) {
        iq_ctx_t *cx = iq_pool_checkout();
        if (cx && !cx->pending && !t_iq_hold) {
            const int rc = wubu_vk_q20_group_m_inner(id, rows, n_rows_total, n_in, idx, n_exps, n_out, n_pos, xs, ys, ty, cx);
            iq_pool_return(cx);
            return rc;
        }
        if (cx) iq_pool_return(cx);
    }
    pthread_mutex_lock(&g_vk_lane_mtx);
    t_iq_hold = 1;
    const int rc = wubu_vk_q20_group_m_inner(id, rows, n_rows_total, n_in, idx, n_exps, n_out, n_pos, xs, ys, ty, NULL);
    t_iq_hold = 0;
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}

static int wubu_vk_q20_group_m_inner(int64_t id, const void *rows, int n_rows_total, int n_in,
                        const int *idx, int n_exps, int n_out, int n_pos,
                        const float *xs, float *ys, int ty, iq_ctx_t *cx)
{
    if (!wubu_vk_ready()) return -1;
    if (n_exps <= 0 || n_exps > VK_LANE_MAX_EXPS || n_in <= 0 || (n_in % 64) != 0 || n_in > VK_LANE_MAX_IN) return -2;
    if (n_out <= 0 || n_rows_total < n_out) return -3;
    if (n_pos <= 0 || n_pos > 4096) return -12;
    if ((size_t) n_exps * (size_t) n_out > (size_t) VK_LANE_MAX_ROWS) return -4;
    if ((size_t) n_exps * (size_t) n_pos * (size_t) n_in > (size_t) VK_LANE_MAX_EXPS * (size_t) VK_LANE_MAX_IN * VK_LANE_POS_SHARE) return -12;
    if ((size_t) n_exps * (size_t) n_pos * (size_t) n_out > (size_t) VK_LANE_MAX_ROWS * VK_MULTI_MAX) return -12;
    if (!cx && L.iq_pending) return -5;   /* shared path only: ctx pending is per-thread (checked by wrapper) */
    if (!xs || !ys) return -13;
    uint32_t *expo_dn = cx ? cx->expo_dn_map : L.expo_dn_map;
    for (int i = 0; i < n_exps; ++i) {
        if (idx[i] < 0 || idx[i] >= n_rows_total / n_out) return -7;
        expo_dn[i] = (uint32_t) (idx[i] * n_out);       /* expert e's slab starts here, in rows */
    }
    const int nblk = n_in / 64;
    const double t0 = vk_now();
    /* per-thread ctx: own staging (cx->act, f32 view), cb, fence, ds; shared L.* otherwise */
    float *xq_map = cx ? (float *) cx->act_map : L.xq_map;
    VkCommandBuffer cb = cx ? cx->cb : L.cb;
    VkFence fence = cx ? cx->fence : L.fence;
    VkBuffer xq_buf = cx ? cx->act : L.xq;
    VkBuffer dxq_buf = cx ? cx->dxq : L.dxq;
    float *out_map = cx ? cx->out_map : L.out_map;
    VkDeviceMemory out_mem = cx ? cx->outm : L.outm;
    memcpy(xq_map, xs, (size_t) n_exps * (size_t) n_pos * (size_t) n_in * sizeof(float));
    /* Was hardcoded to 42 (nvfp4) while the pipeline below is slot 5 (q2_0) and the down tensor IS q2_0: the upload used one
     * format's layout, the check demanded 42, and EVERY call declined into the CPU fallback. That constant, not the kernel,
     * is why the down projection was 93% of expert time on the CPU. */
    if (ty <= 0 || iq_slot(ty) < 0) return -14;
    entry *e;
    if (cx) {
        /* Concurrent first-touch uploads from the expert loop deadlock in the async-batch drain
         * (measured: ctx path hangs >1200s). Serialize resolve+upload only; record/submit/wait
         * stay parallel per thread. */
        static pthread_mutex_t g_dn_resolve_mtx = PTHREAD_MUTEX_INITIALIZER;
        pthread_mutex_lock(&g_dn_resolve_mtx);
        e = cache_get_pinned(id);
        if (!e) { e = cache_upload_iq(id, rows, ty, n_rows_total, n_in); if (e) entry_pin(e); }
        pthread_mutex_unlock(&g_dn_resolve_mtx);
    } else {
        e = cache_get_pinned(id);
        if (!e) { e = cache_upload_iq(id, rows, ty, n_rows_total, n_in); if (e) entry_pin(e); }
    }
    if (!e || e->ty != ty || e->n_in != n_in || e->n_rows != n_rows_total) { if (e) entry_unpin(e); return -8; }
    L.q_fill += vk_now() - t0;
    /* Was pipe_for(5) -- the q2_0 MULTI-POSITION slot -- for every type, so nvfp4 (slot 6) was decoded by the q2_0 shader.
     * Derive the slot from the type AND from n_pos: slot 4 (q2_0_gemm) computes position 0 only, slot 5 (q2_0_gemm_m) is
     * the one with the position loop, and picking 4 for a multi-position call zeroes every position after the first. */
    VkPipeline pipe = pipe_for(iq_slot_m(ty));
    if (pipe == VK_NULL_HANDLE) { entry_unpin(e); return -9; }
    /* Re-bind the q-contract every dispatch. cache_upload_iq picks its descriptor writer from iq_slot(ty): ty 42 maps to
     * slot 4 -> write_set_q (binding 2 = L.dxq f32 activations, binding 5 = L.expo at the DOWN-LANE offset), while ty 40
     * maps to slot 6 -> write_set_g (binding 2 = L.dact int8, binding 5 = L.expo at offset 0, the union path's table that
     * this function never writes). So an nvfp4 entry came back with expo[0] = 0 -- measured: the kernel read row 0 for
     * expert 43, i.e. a correlated but wrong row. The shader here is always the q-contract one, so the bindings must be
     * the q-contract ones, whoever uploaded the entry. */
    VkDescriptorSet ds;
    if (cx) {
        ds = iq_ctx_qds(cx, e);
        if (ds == VK_NULL_HANDLE) { entry_unpin(e); return -9; }
    } else {
        write_set_q(e->dsg, e->w, e->ws);
        ds = e->dsg;
    }
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(cb, &bi);
    {   const VkBufferCopy ca = { 0, 0, (VkDeviceSize) n_exps * (VkDeviceSize) n_pos * (VkDeviceSize) n_in * 4u };
        vkCmdCopyBuffer(cb, xq_buf, dxq_buf, 1, &ca);
        VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, NULL, 0, NULL);
    }
    const uint32_t total_rows = (uint32_t) n_exps * (uint32_t) n_out;
    const uint32_t groups = (total_rows + VK_LANE_ROWS_WG - 1) / VK_LANE_ROWS_WG;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.plg, 0, 1, &ds, 0, NULL);
    {   /* word 3 is n_pos, not ybase: the M=1 kernel never used ybase (always 0), so the field was free and the pipeline
         * layout, the descriptor set layout and the IQ kernels' 12-byte pushes all stay exactly as they were. */
        struct { uint32_t n_rows, nblk_, n_out_, n_pos_; } pc = { total_rows, (uint32_t) nblk, (uint32_t) n_out, (uint32_t) n_pos };
        vkCmdPushConstants(cb, L.plg, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &pc); }
    vkCmdDispatch(cb, groups, 1, 1);
    vkEndCommandBuffer(cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    const double tw = vk_now();
    ++g_vk_subs; if (vk_submit_locked(&si, fence) != VK_SUCCESS) { entry_unpin(e); return -10; }
    if (vk_counted_wait(L.dev, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) { entry_unpin(e); return -11; }
    vkResetFences(L.dev, 1, &fence);
    {   VkMappedMemoryRange mr = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE };
        mr.memory = out_mem; mr.offset = 0; mr.size = VK_WHOLE_SIZE;
        vkInvalidateMappedMemoryRanges(L.dev, 1, &mr); }
    L.iq_dispatch_s += vk_now() - tw;
    memcpy(ys, out_map, (size_t) n_exps * (size_t) n_pos * (size_t) n_out * sizeof(float));
    entry_unpin(e); return 0;
}

/* Multi-position IQ2_XXS gate_up (shaders/iq2_gemm_m.spv, slot 10): xs is [n_exps][n_pos][n_in]
 * f32 (each expert's tokens gathered), ys is [n_pos][n_exps][n_out]. One slab read serves all
 * positions in a tile. Caller holds NO lock; the wrapper serializes on the lane mutex. */
static int wubu_vk_iq2_group_m_inner(int64_t id, const void *rows, int n_rows_total, int n_in,
                                     const int *idx, int n_exps, int n_out, int n_pos,
                                     const float *xs, float *ys)
{
    if (!wubu_vk_ready()) return -1;
    if (n_exps <= 0 || n_exps > VK_LANE_MAX_EXPS || n_in <= 0 || (n_in % gguf_block_elems(GGML_TYPE_IQ2_XXS)) != 0 || n_in > VK_LANE_MAX_IN) return -2;
    if (n_out <= 0 || n_rows_total < n_out) return -3;
    if (n_pos <= 0 || n_pos > 4096) return -12;
    if ((size_t) n_exps * (size_t) n_out > (size_t) VK_LANE_MAX_ROWS) return -4;
    if ((size_t) n_exps * (size_t) n_pos * (size_t) n_in > (size_t) VK_LANE_MAX_EXPS * (size_t) VK_LANE_MAX_IN * VK_LANE_POS_SHARE) return -12;
    if ((size_t) n_exps * (size_t) n_pos * (size_t) n_out > (size_t) VK_LANE_MAX_ROWS * VK_MULTI_MAX) return -12;
    if (L.iq_pending) return -5;
    if (!xs || !ys) return -13;
    for (int i = 0; i < n_exps; ++i) {
        if (idx[i] < 0 || idx[i] >= n_rows_total / n_out) return -7;
        L.expo_map[i] = (uint32_t) (idx[i] * n_out);   /* row base; top byte (position) stays 0 in this contract */
    }
    const int nblk = n_in / gguf_block_elems(GGML_TYPE_IQ2_XXS);
    const double t0 = vk_now();
    memcpy(L.xq_map, xs, (size_t) n_exps * (size_t) n_pos * (size_t) n_in * sizeof(float));
    entry *e = cache_get_pinned(id);
    if (!e) { e = cache_upload_iq(id, rows, GGML_TYPE_IQ2_XXS, n_rows_total, n_in); if (e) entry_pin(e); }
    if (!e || e->ty != GGML_TYPE_IQ2_XXS || e->n_in != n_in || e->n_rows != n_rows_total) { if (e) entry_unpin(e); return -8; }
    L.q_fill += vk_now() - t0;
    VkPipeline pipe = pipe_for(iq_slot_m(GGML_TYPE_IQ2_XXS));
    if (pipe == VK_NULL_HANDLE) { entry_unpin(e); return -9; }
    write_set_g_dxq(e->dsg, e->w, e->ws);   /* dxq activations for THIS kernel, whatever uploaded the entry */
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(L.cb, &bi);
    {   const VkBufferCopy ca = { 0, 0, (VkDeviceSize) n_exps * (VkDeviceSize) n_pos * (VkDeviceSize) n_in * 4u };
        vkCmdCopyBuffer(L.cb, L.xq, L.dxq, 1, &ca);
        VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(L.cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, NULL, 0, NULL);
    }
    const uint32_t per = (uint32_t) ((n_out + VK_LANE_ROWS_WG - 1) / VK_LANE_ROWS_WG);
    const uint32_t groups = (uint32_t) n_exps * per;
    vkCmdBindPipeline(L.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(L.cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.plg, 0, 1, &e->dsg, 0, NULL);
    {   struct { uint32_t n_out, nblk_, n_exps, n_pos_, astride, asstride, ystride; } pc =
            { (uint32_t) n_out, (uint32_t) nblk, (uint32_t) n_exps, (uint32_t) n_pos,
              (uint32_t) n_in, 0u, (uint32_t) (n_exps * n_out) };
        vkCmdPushConstants(L.cb, L.plg, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(L.cb, groups, 1, 1);
    vkEndCommandBuffer(L.cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &L.cb;
    const double tw = vk_now();
        up_flush();   /* ASYNC_UP boundary flush (no-op when nothing pending) */
    ++g_vk_subs; if (vk_submit_locked(&si, L.fence) != VK_SUCCESS) { entry_unpin(e); return -10; }
    if (vk_counted_wait(L.dev, 1, &L.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) { entry_unpin(e); return -11; }
    vkResetFences(L.dev, 1, &L.fence);
    {   VkMappedMemoryRange mr = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE };
        mr.memory = L.outm; mr.offset = 0; mr.size = VK_WHOLE_SIZE;
        vkInvalidateMappedMemoryRanges(L.dev, 1, &mr); }
    L.iq_dispatch_s += vk_now() - tw;
    memcpy(ys, L.out_map, (size_t) n_exps * (size_t) n_pos * (size_t) n_out * sizeof(float));
    entry_unpin(e); return 0;
}

int wubu_vk_iq2_group_m(int64_t id, const void *rows, int n_rows_total, int n_in,
                        const int *idx, int n_exps, int n_out, int n_pos,
                        const float *xs, float *ys)
{
    if (t_iq_hold) return 0;   /* caller thread already owns an iq submission; decline to CPU */
    pthread_mutex_lock(&g_vk_lane_mtx);
    t_iq_hold = 1;
    const int rc = wubu_vk_iq2_group_m_inner(id, rows, n_rows_total, n_in, idx, n_exps, n_out, n_pos, xs, ys);
    t_iq_hold = 0;
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}

int wubu_vk_matvec(int64_t tensor_id, const void *rows, int ty, int n_rows, int n_in, const float *x, float *y) {
    if (!getenv("IN2_NO_MV_CTX"))   /* default on: measured 8% decode win, token-identical; opt out with IN2_NO_MV_CTX */ {   /* per-thread CB/staging: no lane-mutex serialisation */
        mv_ctx_t *cx = mv_ctx_get();
        if (cx) return wubu_vk_matvec_locked(tensor_id, rows, ty, n_rows, n_in, x, 1, y, cx);
    }
    pthread_mutex_lock(&g_vk_lane_mtx);
    const int rc = wubu_vk_matvec_locked(tensor_id, rows, ty, n_rows, n_in, x, 1, y, NULL);
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}

/* WEIGHT-STATIONARY TOKEN TILE -- the shape that makes a bandwidth-bound kernel pay.
 *
 * The plain entry dispatches once per activation and each dispatch streams the whole weight matrix; measured, a
 * 12288x2048 Q6_K projection costs ~185 us for one activation and ~178 us per activation for eight, i.e. the weight is
 * read eight times and the arithmetic is free. Here the eight words of a block stay live across TOK activations, so one
 * read serves all of them.
 *
 * v1 takes exactly TOK (8) activations. A tile smaller than TOK stays on the plain kernel, where the old per-token loop
 * is already the right shape; a larger batch calls this once per tile.
 */
#define VK_BT_TOK 8

static int bt_dispatch(entry *e, VkPipeline pipe, const float *x, int nn, int n_in, int n_rows, float *y, mv_ctx_t *cx);

static int wubu_vk_matvec_bt_locked(int64_t tensor_id, const void *rows, int ty, int n_rows, int n_in,
                                    const float *x, int nn, float *y, VkPipeline pipe, mv_ctx_t *cx) {
    g_vk_tag = T_IQ;
    if (!wubu_vk_ready() || pipe == VK_NULL_HANDLE) return 0;
    /* 1..VK_BT_TOK, not exactly VK_BT_TOK: prefill's M is whatever the prompt left over, so a ragged tail must be padded
     * rather than refused. The extra token columns are computed against zeros and simply not copied back. */
    if (nn < 1 || nn > VK_BT_TOK) return 0;
    if ((ty == 12 || ty == 13 || ty == 14) ? getenv("IN2_K_GPU") != NULL && atoi(getenv("IN2_K_GPU")) == 0
                                           : getenv("IN2_NO_VK8") != NULL)
        return 0;   /* ty8/23 default-on (measured 2026-12-08 post mv_ctx+spin: IN2_VK=1 13.06s vs def 15.00s @128tok, token-identical; opt out IN2_NO_VK8) */
    if (n_rows <= 0 || n_rows > VK_LANE_MAX_ROWS || n_in <= 0 || n_in > VK_LANE_MAX_IN || (n_in % 32)) return 0;
    if (ty != 8 && ty != 23 && ty != 12 && ty != 13 && ty != 14) return 0;
    if ((size_t) nn * (size_t) n_in > (size_t) VK_LANE_MAX_IN * 8u) return 0;

    const int nblk = n_in / 32;
    entry *e = cache_get_pinned(tensor_id);
    if (!e) { e = cache_upload(tensor_id, rows, ty, n_rows, n_in, nblk); if (!e) return 0; entry_pin(e); }
    else { L.hits++; if (e->n_rows != n_rows || e->n_in != n_in || e->ty != ty) { entry_unpin(e); return 0; } }
    { const int _rc = bt_dispatch(e, pipe, x, nn, n_in, n_rows, y, cx); entry_unpin(e); return _rc; }
}

static int bt_defer_collect_ctx(mv_ctx_t *cx) {
    if (!cx || !cx->deferring) return 1;
    if (cx->def_n == 0) {   /* nothing recorded (callers routed elsewhere): skip the empty submit entirely */
        vkResetCommandBuffer(cx->cb, 0);
        cx->deferring = 0; cx->def_act = cx->def_sx = cx->def_out = 0;
        return 1;
    }
    vkEndCommandBuffer(cx->cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &cx->cb;
    ++g_vk_subs;
    if (vk_submit_locked(&si, cx->fence) != VK_SUCCESS) { cx->deferring = 0; cx->def_n = 0; return 0; }
    if (vk_counted_wait(L.dev, 1, &cx->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) { cx->deferring = 0; cx->def_n = 0; return 0; }
    vkResetFences(L.dev, 1, &cx->fence);
    {   VkMappedMemoryRange mr = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE };
        mr.memory = cx->outm; mr.offset = 0; mr.size = VK_WHOLE_SIZE;
        vkInvalidateMappedMemoryRanges(L.dev, 1, &mr); }
    for (int i = 0; i < cx->def_n; ++i)
        memcpy(cx->def_pend[i].y, cx->out_map + cx->def_pend[i].off, cx->def_pend[i].n * sizeof(float));
    cx->deferring = 0; cx->def_n = 0; cx->def_act = cx->def_sx = cx->def_out = 0;
    return 1;
}
/* Deferred bt recording groups (Strata token-graph, per-layer span): begin, issue sibling matvec_bt
 * calls (they record into the open CB), collect (one submit+wait+copy-out for all). Returns 1 when a
 * recording was opened on this thread's mv_ctx; 0 = callers run the immediate path unchanged. */
int wubu_vk_bt_defer_begin(void) {
    /* OPT-IN (IN2_BT_DEFER=1): measured SLOWER as default (14.46 vs 12.75s @128tok, tokens identical) --
     * grouping submissions loses the CPU-staging/GPU-exec overlap the immediate path gets for free.
     * Machinery stays for the token-graph arc (M2+), where recording spans replace staging overlap. */
    if (getenv("IN2_NO_BT_DEFER")) return 0;   /* default ON since GPU-or-die era (A/B 3.89 vs 3.75 @128); was opt-in when lane was CPU-hybrid */
    mv_ctx_t *cx = mv_ctx_get();
    if (!cx || cx->deferring) return 0;
    if (!mv_ctx_reserve_out(cx, (size_t) VK_BT_TOK * VK_LANE_MAX_ROWS)) return 0;
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    if (vkBeginCommandBuffer(cx->cb, &bi) != VK_SUCCESS) return 0;
    cx->deferring = 1; cx->def_act = cx->def_sx = cx->def_out = 0; cx->def_n = 0;
    return 1;
}
int wubu_vk_bt_defer_collect(void) {
    mv_ctx_t *cx = g_mv_ctx;
    if (!cx || !cx->deferring) return 1;
    return bt_defer_collect_ctx(cx);
}
static int bt_dispatch(entry *e, VkPipeline pipe, const float *x, int nn, int n_in, int n_rows, float *y, mv_ctx_t *cx) {
    const int nblk = n_in / 32;
    /* per-thread ctx (IN2_MV_CTX): own CB/fence/staging/sets; shared L.* otherwise */
    float *act_map = L.act_map, *sx_map = L.sx_map, *out_map = L.out_map;
    VkCommandBuffer cb = L.cb; VkFence fence = L.fence; VkDescriptorSet ds = e->ds;
    const int defer = (cx && cx->deferring);
    if (cx) {
        const size_t need = (size_t) (nn > VK_BT_TOK ? nn : VK_BT_TOK) * (size_t) n_rows;
        if (!mv_ctx_reserve_out(cx, need)) return 0;
        act_map = cx->act_map; sx_map = cx->sx_map; out_map = cx->out_map;
        cb = cx->cb; fence = cx->fence;
        ds = mv_ctx_ds(e, cx);
        if (ds == VK_NULL_HANDLE) return 0;
        if (defer) {
            /* slice capacity: act/sx buffers are fixed-size; out grows via reserve_out above */
            const size_t act_cap = (size_t) VK_LANE_MAX_IN * 2u * VK_MULTI_MAX;
            const size_t sx_cap = (size_t) (VK_LANE_MAX_IN / 16) * VK_MULTI_MAX;
            if (cx->def_n >= 16 ||
                cx->def_act + (size_t) VK_BT_TOK * (size_t) n_in > act_cap ||
                cx->def_sx + (size_t) VK_BT_TOK * (size_t) (n_in / 16) > sx_cap ||
                cx->def_out + (size_t) nn * (size_t) n_rows > cx->out_cap) {
                if (!bt_defer_collect_ctx(cx)) return 0;   /* flush pending, then run this call immediate below */
            }
        }
    }
    const size_t act_base = (cx && cx->deferring) ? cx->def_act : 0;
    const size_t sx_base = (cx && cx->deferring) ? cx->def_sx : 0;
    const size_t out_base = (cx && cx->deferring) ? cx->def_out : 0;
    for (int t = 0; t < VK_BT_TOK; ++t) {
        float *act = act_map + act_base + (size_t) t * (size_t) n_in;
        float *sx = sx_map + sx_base + (size_t) t * (size_t) (n_in / 16);
        if (t < nn) {
            memcpy(act, x + (size_t) t * (size_t) n_in, (size_t) n_in * sizeof(float));
            wubu_k_sumx(x + (size_t) t * (size_t) n_in, n_in, sx);
        } else {
            /* padding: zero activation AND zero sum(x), or the affine offset term would inject a term the padded token
             * never had. The result is discarded, but leaving it uninitialised would be reading stale activations. */
            memset(act, 0, (size_t) n_in * sizeof(float));
            memset(sx, 0, (size_t) (n_in / 16) * sizeof(float));
        }
    }

    struct { uint32_t n_rows, nblk, xbase, ybase; } pc = { (uint32_t) n_rows, (uint32_t) nblk, 0u, 0u };
    const uint32_t groups = (uint32_t) ((n_rows + VK_LANE_ROWS_WG - 1) / VK_LANE_ROWS_WG);

    const int rec_defer = (cx && cx->deferring);
    if (!rec_defer) {
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        vkBeginCommandBuffer(cb, &bi);
    }
    pc.xbase = (uint32_t) act_base;
    pc.ybase = (uint32_t) out_base;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, (nn == 1 && !getenv("IN2_NO_BT1") && L.pipe_bt1 != VK_NULL_HANDLE) ? L.pipe_bt1 : pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.pl, 0, 1, &ds, 0, NULL);
    vkCmdPushConstants(cb, L.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &pc);
    vkCmdDispatch(cb, groups, 1, 1);
    if (rec_defer) {
        cx->def_pend[cx->def_n].y = y;
        cx->def_pend[cx->def_n].off = out_base;
        cx->def_pend[cx->def_n].n = (size_t) nn * (size_t) n_rows;
        ++cx->def_n;
        cx->def_act += (size_t) VK_BT_TOK * (size_t) n_in;
        cx->def_sx += (size_t) VK_BT_TOK * (size_t) (n_in / 16);
        cx->def_out += (size_t) nn * (size_t) n_rows;
        entry_unpin(e);
        return 1;   /* recorded; submit+wait+copy happen at defer_collect */
    }
    vkEndCommandBuffer(cb);

    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    const double t0 = vk_now();
    ++g_vk_subs; if (vk_submit_locked(&si, fence) != VK_SUCCESS) return 0;
    if (vk_counted_wait(L.dev, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return 0;
    vkResetFences(L.dev, 1, &fence);
    L.dispatch_s += vk_now() - t0;
    L.dispatches++;
    memcpy(y, out_map, (size_t) nn * (size_t) n_rows * sizeof(float));
    return 1;
}

int wubu_vk_matvec_bt(int64_t tensor_id, const void *rows, int ty, int n_rows, int n_in,
                      const float *x, int nn, float *y) {
    if (!getenv("IN2_NO_MV_CTX"))   /* default on: measured 8% decode win, token-identical; opt out with IN2_NO_MV_CTX */ {
        mv_ctx_t *cx = mv_ctx_get();
        if (cx) return wubu_vk_matvec_bt_locked(tensor_id, rows, ty, n_rows, n_in, x, nn, y, L.pipe_bt, cx);
    }
    pthread_mutex_lock(&g_vk_lane_mtx);
    const int rc = wubu_vk_matvec_bt_locked(tensor_id, rows, ty, n_rows, n_in, x, nn, y, L.pipe_bt, NULL);
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}

/* Weight-stationary tile, ragged M: pads to VK_BT_TOK and copies back only the live tokens. This is what lets the
 * prefill batch (any M) use the kernel that measured 1.9-2.0x on projection shapes. */
/* Streaming prefill entry: weights are repacked + DMA'd ONCE for this batch into ephemeral device buffers,
 * NOTE (2026-12-06): layer_full already batches dense projections (nt=n_tok into the nt dispatcher);
 * the per-position loops are norms/attention/SSM between them. This entry fires from those nt branches
 * at nt>=512 (fb549524). It does NOT help decode (nt=1) -- that remains the resident group/matvec paths.
 * dispatched weight-stationary over nn<=8 positions, then freed -- nothing enters the residency cache, so
 * prefill cannot evict the decode working set (the failure mode that made resident nt under DN_LANE measure
 * 49 s vs 5.4 s). One streaming buffer set at a time under the lane mutex; the fence wait inside bt_dispatch
 * makes the frees safe. */
int wubu_vk_matvec_bt_stream(const void *rows, int ty, int n_rows, int n_in, const float *x, int nn, float *y) {
    if (nn < 1) return 0;   /* the whole batch: ONE upload, tile loop below (per-chunk calls re-uploaded per chunk) */
    if (ty != 8 && ty != 23 && ty != 12 && ty != 13 && ty != 14) return 0;
    if (n_rows <= 0 || n_rows > VK_LANE_MAX_ROWS || n_in <= 0 || n_in > VK_LANE_MAX_IN || (n_in % 32)) return 0;
    /* no nn*n_in cap here (unlike the single-tile entry): staging is per-tile inside the loop */
    if (!wubu_vk_ready() || L.pipe_bt == VK_NULL_HANDLE) return 0;
    pthread_mutex_lock(&g_vk_lane_mtx);
    entry scratch;
    entry *e = cache_upload_ex(0, rows, ty, n_rows, n_in, n_in / 32, &scratch, 0);   /* streaming: pool ignored */
    int rc = 0;
    if (e) {
        rc = 1;
        for (int g = 0; g < nn && rc; g += VK_BT_TOK) {
            const int tn = (nn - g < VK_BT_TOK) ? (nn - g) : VK_BT_TOK;
            rc = bt_dispatch(e, L.pipe_bt, x + (size_t) g * n_in, tn, n_in, n_rows, y + (size_t) g * n_rows, NULL);
        }
        if (scratch.w)  { vkDestroyBuffer(L.dev, scratch.w, NULL);  vkFreeMemory(L.dev, scratch.wm, NULL); }
        if (scratch.ws) { vkDestroyBuffer(L.dev, scratch.ws, NULL); vkFreeMemory(L.dev, scratch.wsm, NULL); }
        if (scratch.ds) vkFreeDescriptorSets(L.dev, L.dp, 1, &scratch.ds);
    }
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}

int wubu_vk_matvec_bt_any(int64_t tensor_id, const void *rows, int ty, int n_rows, int n_in, const float *X, int nn, float *Y) {
    if (nn < 1 || nn > VK_BT_TOK) return 0;
    if (!getenv("IN2_NO_MV_CTX"))   /* default on: measured 8% decode win, token-identical; opt out with IN2_NO_MV_CTX */ {
        mv_ctx_t *cx = mv_ctx_get();
        if (cx) return wubu_vk_matvec_bt_locked(tensor_id, rows, ty, n_rows, n_in, X, nn, Y, L.pipe_bt, cx);
    }
    pthread_mutex_lock(&g_vk_lane_mtx);
    const int rc = wubu_vk_matvec_bt_locked(tensor_id, rows, ty, n_rows, n_in, X, nn, Y, L.pipe_bt, NULL);
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}

/* Batched entry: nn activations against the SAME weights, one submission. Nonzero = handled (same convention as the
 * single-token entry); 0 = decline, caller falls back. */
int wubu_vk_matvec_multi(int64_t tensor_id, const void *rows, int ty, int n_rows, int n_in,
                         const float *X, int nn, float *Y) {
    if (nn <= 1) return wubu_vk_matvec(tensor_id, rows, ty, n_rows, n_in, X, Y);
    /* Prefer the weight-stationary tile: it measured 1.9-2.0x over per-token dispatches on the same weights, because one
     * block load serves VK_BT_TOK activations. Falls through to the multi-token dispatcher when it declines. */
    if (nn <= VK_BT_TOK && wubu_vk_matvec_bt_any(tensor_id, rows, ty, n_rows, n_in, X, nn, Y)) return 1;
    if (!getenv("IN2_NO_MV_CTX"))   /* default on: measured 8% decode win, token-identical; opt out with IN2_NO_MV_CTX */ {
        mv_ctx_t *cx = mv_ctx_get();
        if (cx) return wubu_vk_matvec_locked(tensor_id, rows, ty, n_rows, n_in, X, nn, Y, cx);
    }
    pthread_mutex_lock(&g_vk_lane_mtx);
    const int rc = wubu_vk_matvec_locked(tensor_id, rows, ty, n_rows, n_in, X, nn, Y, NULL);
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}

/* Tiled dispatch: ONE submission for the whole (rows x tokens) tile grid. Nonzero = handled.
 * This exists because the per-token entry measured 2.1 ms of round trip per token and landed level with the scalar
 * CPU dot; a tile amortises the weight slab over 64 token columns instead of one. */
int wubu_vk_matvec_tiled(int64_t tensor_id, const void *rows, int ty, int n_rows, int n_in,
                         const float *X, int nn, float *Y) {
    if (nn < 1 || nn > VK_MULTI_MAX || !wubu_vk_ready()) return 0;
    VkPipeline pp = pipe_tiled();
    if (pp == VK_NULL_HANDLE) return 0;
    if (n_rows <= 0 || n_rows > VK_LANE_MAX_ROWS || n_in <= 0 || (n_in % 32)) return 0;
    pthread_mutex_lock(&g_vk_lane_mtx);
    int rc = 0;
    do {
        const int nblk = n_in / 32;
        entry *e = cache_get_pinned(tensor_id);
        if (!e) { e = cache_upload(tensor_id, rows, ty, n_rows, n_in, nblk); if (!e) break; entry_pin(e); }
        else if (e->n_rows != n_rows || e->n_in != n_in || e->ty != ty) { entry_unpin(e); break; }
        for (int t = 0; t < nn; ++t) {
            memcpy(L.act_map + (size_t) t * (size_t) n_in, X + (size_t) t * (size_t) n_in,
                   (size_t) n_in * sizeof(float));
            wubu_k_sumx(X + (size_t) t * (size_t) n_in, n_in, L.sx_map + (size_t) t * (size_t) (n_in / 16));
        }
        struct { uint32_t n_rows, nblk, nt, n_in; } pc = { (uint32_t) n_rows, (uint32_t) nblk, (uint32_t) nn, (uint32_t) n_in };
        const uint32_t gx = (uint32_t) ((n_rows + 63) / 64), gy = (uint32_t) ((nn + 63) / 64);
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        vkBeginCommandBuffer(L.cb, &bi);
        vkCmdBindPipeline(L.cb, VK_PIPELINE_BIND_POINT_COMPUTE, pp);
        vkCmdBindDescriptorSets(L.cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.pl, 0, 1, &e->ds, 0, NULL);
        vkCmdPushConstants(L.cb, L.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &pc);
        vkCmdDispatch(L.cb, gx, gy, 1);
        vkEndCommandBuffer(L.cb);
        VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
        si.commandBufferCount = 1; si.pCommandBuffers = &L.cb;
        ++g_vk_subs;
        up_flush();   /* ASYNC_UP boundary flush (no-op when nothing pending) */
        if (vk_submit_locked(&si, L.fence) != VK_SUCCESS) { entry_unpin(e); break; }
        if (vk_counted_wait(L.dev, 1, &L.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) { entry_unpin(e); break; }
        vkResetFences(L.dev, 1, &L.fence);
        VkMappedMemoryRange mr = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE };
        mr.memory = L.outm; mr.offset = 0; mr.size = VK_WHOLE_SIZE;
        vkInvalidateMappedMemoryRanges(L.dev, 1, &mr);
        memcpy(Y, L.out_map, (size_t) nn * (size_t) n_rows * sizeof(float));
        entry_unpin(e);
        rc = 1;
    } while (0);
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}

int wubu_vk_q8_matvec(int64_t tensor_id, const void *rows, int n_rows, int n_in, const float *x, float *y) {
    return wubu_vk_matvec(tensor_id, rows, 8, n_rows, n_in, x, y);
}

void wubu_vk_stats(long *dispatches, long *resident_hits, long *uploads, double *upload_s, double *dispatch_s) {
    if (dispatches) *dispatches = L.dispatches;
    if (resident_hits) *resident_hits = L.hits;
    if (uploads) *uploads = L.uploads;
    if (upload_s) *upload_s = L.upload_s;
    if (dispatch_s) *dispatch_s = L.dispatch_s;
}

static int shutdown_entry_cb(void *elem, void *user) {
    (void) user;
    entry *ce = elem;
    entry_release_buffers(ce);
    return 0;
}
void wubu_vk_shutdown(void) {
    if (L.state != 1) { L.state = 0; return; }
    vkDeviceWaitIdle(L.dev);
    wb_hive_foreach(&L.cache_hive, shutdown_entry_cb, NULL);
    L.cache_n = 0;
    if (L.act) { vkDestroyBuffer(L.dev, L.act, NULL); vkFreeMemory(L.dev, L.actm, NULL); }
    if (L.acts) { vkDestroyBuffer(L.dev, L.acts, NULL); vkFreeMemory(L.dev, L.actsm, NULL); }
    if (L.sx) { vkDestroyBuffer(L.dev, L.sx, NULL); vkFreeMemory(L.dev, L.sxm, NULL); }
    if (L.out) { vkDestroyBuffer(L.dev, L.out, NULL); vkFreeMemory(L.dev, L.outm, NULL); }
    vkDestroyDescriptorPool(L.dev, L.dp, NULL);
    vkDestroyPipeline(L.dev, L.pipe, NULL);
    vkDestroyPipelineLayout(L.dev, L.pl, NULL);
    vkDestroyDescriptorSetLayout(L.dev, L.dsl, NULL);
    vkDestroyFence(L.dev, L.fence, NULL);
    if (L.up_cb[0]) vkFreeCommandBuffers(L.dev, L.pool, 2, L.up_cb);
    if (L.up_fence[0]) vkDestroyFence(L.dev, L.up_fence[0], NULL);
    if (L.up_fence[1]) vkDestroyFence(L.dev, L.up_fence[1], NULL);
    vkDestroyCommandPool(L.dev, L.pool, NULL);
    vkDestroyDevice(L.dev, NULL);
    vkDestroyInstance(L.inst, NULL);
    if (getenv("IN2_VK_EXPS") && (L.iq_dispatches || L.iq_uploads))
        fprintf(stderr, "VKEXPS calls=%ld dispatch=%.3f s (%.1f us/call) uploads=%ld upload=%.3f s\n",
                L.iq_dispatches, L.iq_dispatch_s, L.iq_dispatches ? L.iq_dispatch_s / (double) L.iq_dispatches * 1e6 : 0.0,
                L.iq_uploads, L.iq_upload_s);
    memset(&L, 0, sizeof L);
}

/* ---- softcapped SwiGLU on the card ----------------------------------------------------------------------------
 * The CPU activation (in2_expert_act_s) sits between the gate_up dispatch and the down dispatch, which is precisely
 * why those two can never share a command buffer today: the host has to read gate_up, activate, then hand the result
 * back. Moving the activation onto the card removes that fence rather than making it cheaper.
 * Its own layout and pool: three storage buffers and 12 bytes of push constants, nothing in common with the expert
 * lane, and a separate set keeps the expert lane's binding order untouched.
 */
static struct {
    VkDescriptorSetLayout dsl; VkDescriptorPool pool; VkDescriptorSet ds;
    VkPipelineLayout pl; VkPipeline pipe;
    VkBuffer gu, sc, ac; VkDeviceMemory gum, scm, acm; float *gup, *scp, *acp;
    VkCommandBuffer cb; VkFence fence;   /* own submission: the expert lane keeps ITS command buffer open across a visit */
    int ready, failed;
} A;

static int act_ready(void)
{
    if (A.ready) return 1;
    if (A.failed) return 0;
    VkDescriptorSetLayoutBinding b[3];
    for (int i = 0; i < 3; ++i) {
        b[i].binding = (uint32_t) i; b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1; b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; b[i].pImmutableSamplers = NULL;
    }
    VkDescriptorSetLayoutCreateInfo li = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    li.bindingCount = 3; li.pBindings = b;
    if (vkCreateDescriptorSetLayout(L.dev, &li, NULL, &A.dsl) != VK_SUCCESS) { A.failed = 1; return 0; }
    VkPushConstantRange r = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 12 };
    VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    pli.setLayoutCount = 1; pli.pSetLayouts = &A.dsl;
    pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &r;
    if (vkCreatePipelineLayout(L.dev, &pli, NULL, &A.pl) != VK_SUCCESS) { A.failed = 1; return 0; }
    VkShaderModule sh = load_spv("shaders/act.spv");
    if (sh == VK_NULL_HANDLE) { A.failed = 1; return 0; }
    VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = sh; cpi.stage.pName = "main";
    cpi.layout = A.pl;
    const VkResult pr = vkCreateComputePipelines(L.dev, VK_NULL_HANDLE, 1, &cpi, NULL, &A.pipe);
    vkDestroyShaderModule(L.dev, sh, NULL);
    if (pr != VK_SUCCESS) { A.pipe = VK_NULL_HANDLE; A.failed = 1; return 0; }
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(L.dev, &dpi, NULL, &A.pool) != VK_SUCCESS) { A.failed = 1; return 0; }
    VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    ai.descriptorPool = A.pool; ai.descriptorSetCount = 1; ai.pSetLayouts = &A.dsl;
    if (vkAllocateDescriptorSets(L.dev, &ai, &A.ds) != VK_SUCCESS) { A.failed = 1; return 0; }
    const VkMemoryPropertyFlags hp = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (!buf_make((VkDeviceSize) VK_LANE_MAX_ROWS * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &A.gu, &A.gum, (void **) &A.gup) ||
        !buf_make((VkDeviceSize) VK_LANE_MAX_EXPS * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, hp, 1, &A.sc, &A.scm, (void **) &A.scp) ||
        !buf_make((VkDeviceSize) VK_LANE_MAX_ROWS * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &A.ac, &A.acm, (void **) &A.acp)) {
        A.failed = 1; return 0;
    }
    VkDescriptorBufferInfo dbi[3] = { { A.gu, 0, VK_WHOLE_SIZE }, { A.sc, 0, VK_WHOLE_SIZE }, { A.ac, 0, VK_WHOLE_SIZE } };
    VkWriteDescriptorSet wr[3];
    for (int i = 0; i < 3; ++i) {
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wr[i].pNext = NULL;
        wr[i].dstSet = A.ds; wr[i].dstBinding = (uint32_t) i; wr[i].dstArrayElement = 0;
        wr[i].descriptorCount = 1; wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pImageInfo = NULL; wr[i].pBufferInfo = &dbi[i]; wr[i].pTexelBufferView = NULL;
    }
    vkUpdateDescriptorSets(L.dev, 3, wr, 0, NULL);
    VkCommandBufferAllocateInfo cbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    cbi.commandPool = L.pool; cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbi.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(L.dev, &cbi, &A.cb) != VK_SUCCESS) { A.failed = 1; return 0; }
    VkFenceCreateInfo fi = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkCreateFence(L.dev, &fi, NULL, &A.fence) != VK_SUCCESS) { A.failed = 1; return 0; }
    A.ready = 1;
    return 1;
}

/* ---- GPU RMSNorm (M2 kernel): parity-gated vs in2_rmsnorm. Own ds/pipe, shares A.cb/A.fence
 * under g_vk_lane_mtx (act pattern: submit+wait+memcpy is synchronous). Buffers sized like A. */
static struct {
    VkDescriptorSetLayout dsl; VkDescriptorPool pool; VkDescriptorSet ds;
    VkPipelineLayout pl; VkPipeline pipe;
    VkBuffer xb, wb, ob; VkDeviceMemory xbm, wbm, obm; float *xp, *wp, *op;
    int ready, failed;
} RN;
static int rn_ready(void)
{
    if (RN.ready) return 1;
    if (RN.failed) return 0;
    VkDescriptorSetLayoutBinding b[3];
    for (int i = 0; i < 3; ++i) {
        b[i].binding = (uint32_t) i; b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1; b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; b[i].pImmutableSamplers = NULL;
    }
    VkDescriptorSetLayoutCreateInfo li = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    li.bindingCount = 3; li.pBindings = b;
    if (vkCreateDescriptorSetLayout(L.dev, &li, NULL, &RN.dsl) != VK_SUCCESS) { RN.failed = 1; return 0; }
    VkPushConstantRange r = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 20 };   /* +wrow (per-row weights) */
    VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    pli.setLayoutCount = 1; pli.pSetLayouts = &RN.dsl;
    pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &r;
    if (vkCreatePipelineLayout(L.dev, &pli, NULL, &RN.pl) != VK_SUCCESS) { RN.failed = 1; return 0; }
    VkShaderModule sh = load_spv("shaders/rmsnorm.spv");
    if (sh == VK_NULL_HANDLE) { RN.failed = 1; return 0; }
    VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = sh; cpi.stage.pName = "main";
    cpi.layout = RN.pl;
    const VkResult pr = vkCreateComputePipelines(L.dev, VK_NULL_HANDLE, 1, &cpi, NULL, &RN.pipe);
    vkDestroyShaderModule(L.dev, sh, NULL);
    if (pr != VK_SUCCESS) { RN.pipe = VK_NULL_HANDLE; RN.failed = 1; return 0; }
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(L.dev, &dpi, NULL, &RN.pool) != VK_SUCCESS) { RN.failed = 1; return 0; }
    VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    ai.descriptorPool = RN.pool; ai.descriptorSetCount = 1; ai.pSetLayouts = &RN.dsl;
    if (vkAllocateDescriptorSets(L.dev, &ai, &RN.ds) != VK_SUCCESS) { RN.failed = 1; return 0; }
    const VkMemoryPropertyFlags hp = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (!buf_make((VkDeviceSize) VK_LANE_MAX_ROWS * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &RN.xb, &RN.xbm, (void **) &RN.xp) ||
        !buf_make((VkDeviceSize) 3 * 8192 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &RN.wb, &RN.wbm, (void **) &RN.wp) ||
        !buf_make((VkDeviceSize) VK_LANE_MAX_ROWS * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &RN.ob, &RN.obm, (void **) &RN.op)) {
        RN.failed = 1; return 0;
    }
    VkDescriptorBufferInfo dbi[3] = { { RN.xb, 0, VK_WHOLE_SIZE }, { RN.wb, 0, VK_WHOLE_SIZE }, { RN.ob, 0, VK_WHOLE_SIZE } };
    VkWriteDescriptorSet wr[3];
    for (int i = 0; i < 3; ++i) {
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wr[i].pNext = NULL;
        wr[i].dstSet = RN.ds; wr[i].dstBinding = (uint32_t) i; wr[i].dstArrayElement = 0;
        wr[i].descriptorCount = 1; wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pImageInfo = NULL; wr[i].pBufferInfo = &dbi[i]; wr[i].pTexelBufferView = NULL;
    }
    vkUpdateDescriptorSets(L.dev, 3, wr, 0, NULL);
    RN.ready = 1;
    return 1;
}
static int wubu_vk_rmsnorm_inner(const float *x, const float *w, int n, float eps, float *out, int rows)
{
    g_vk_tag = T_NORM;
    if (!wubu_vk_ready() || !act_ready() || !rn_ready()) return 0;
    if (n <= 0 || n > 8192 || rows <= 0 || (size_t) rows * (size_t) n > (size_t) VK_LANE_MAX_ROWS) return 0;
    memcpy(RN.xp, x, sizeof(float) * (size_t) rows * (size_t) n);
    if (w) memcpy(RN.wp, w, sizeof(float) * (size_t) n);
    struct { uint32_t n, rows; float eps; uint32_t weighted, wrow; } pc = { (uint32_t) n, (uint32_t) rows, eps, w ? 1u : 0u, 0u };
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(A.cb, &bi);
    vkCmdBindPipeline(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, RN.pipe);
    vkCmdBindDescriptorSets(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, RN.pl, 0, 1, &RN.ds, 0, NULL);
    vkCmdPushConstants(A.cb, RN.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
    vkCmdDispatch(A.cb, (uint32_t) rows, 1u, 1u);
    vkEndCommandBuffer(A.cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &A.cb;
    vkResetFences(L.dev, 1, &A.fence);
    ++g_vk_subs; if (vk_submit_locked(&si, A.fence) != VK_SUCCESS) return 0;
    if (vk_counted_wait(L.dev, 1, &A.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return 0;
    memcpy(out, RN.op, sizeof(float) * (size_t) rows * (size_t) n);
    return 1;
}
int wubu_vk_rmsnorm(const float *x, const float *w, int n, float eps, float *out, int rows)
{
    if (g_gap_on > 0) { void *ra = __builtin_return_address(0); int i; for (i = 0; i < 16; ++i) { if (g_rn_hist_p[i] == ra) break; if (!g_rn_hist_p[i]) { g_rn_hist_p[i] = ra; break; } } if (i < 16) g_rn_hist_n[i]++; }
    pthread_mutex_lock(&g_vk_lane_mtx);
    const int rc = wubu_vk_rmsnorm_inner(x, w, n, eps, out, rows);
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}
/* Three rows, three DIFFERENT weights (full-layer q/k/v norms): weights packed [3][n] into RN.wp,
 * wrow=1 selects per-row weights in the shader. One submit instead of three. */
static int wubu_vk_rmsnorm3_inner(const float *x, const float *w0, const float *w1, const float *w2, int n, float eps, float *out)
{
    g_vk_tag = T_NORM;
    if (!wubu_vk_ready() || !act_ready() || !rn_ready()) return 0;
    if (!x || !w0 || !w1 || !w2 || !out || n <= 0 || n > 8192 || (size_t) 3 * (size_t) n > (size_t) VK_LANE_MAX_ROWS) return 0;
    memcpy(RN.xp, x, sizeof(float) * (size_t) 3 * (size_t) n);
    memcpy(RN.wp, w0, sizeof(float) * (size_t) n);
    memcpy(RN.wp + n, w1, sizeof(float) * (size_t) n);
    memcpy(RN.wp + 2 * n, w2, sizeof(float) * (size_t) n);
    struct { uint32_t n, rows; float eps; uint32_t weighted, wrow; } pc = { (uint32_t) n, 3u, eps, 1u, 1u };
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(A.cb, &bi);
    vkCmdBindPipeline(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, RN.pipe);
    vkCmdBindDescriptorSets(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, RN.pl, 0, 1, &RN.ds, 0, NULL);
    vkCmdPushConstants(A.cb, RN.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
    vkCmdDispatch(A.cb, 3u, 1u, 1u);
    vkEndCommandBuffer(A.cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &A.cb;
    vkResetFences(L.dev, 1, &A.fence);
    ++g_vk_subs; if (vk_submit_locked(&si, A.fence) != VK_SUCCESS) return 0;
    if (vk_counted_wait(L.dev, 1, &A.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return 0;
    memcpy(out, RN.op, sizeof(float) * (size_t) 3 * (size_t) n);
    return 1;
}
int wubu_vk_rmsnorm3(const float *x, const float *w0, const float *w1, const float *w2, int n, float eps, float *out)
{
    pthread_mutex_lock(&g_vk_lane_mtx);
    const int rc = wubu_vk_rmsnorm3_inner(x, w0, w1, w2, n, eps, out);
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}

/* ---- GPU MoE router (M2 kernel): sigmoid scores + bias-adjusted topk, CPU-order selection.
 * W is uploaded per call (gate-grade; the graph arc pins it resident keyed by tensor). */
static struct {
    VkDescriptorSetLayout dsl; VkDescriptorPool pool; VkDescriptorSet ds;
    VkPipelineLayout pl; VkPipeline pipe; VkPipeline pipe2;
    VkBuffer xb, wb, bb, ib, ob, pb; VkDeviceMemory xbm, wbm, bbm, ibm, obm, pbm;
    float *xp, *wp, *bp; int *ip; float *op;
    int ready, failed;
    /* Banked resident W: 48 layer slots keyed by host ptr (engine cycles all layers per token,
     * so a single-entry pin thrashes; per-call 1.2-2.4MB re-upload was the router tax). */
    struct { const float *key; int ne, d; uint32_t fp; } banks[48]; int nbank;   /* fp: sampled-content fingerprint (ptr alone aliases after free+remalloc) */
} RV;
#define RV_BANKF (256u * 2304u)   /* floats per bank: max router W this engine uploads (ne<=256, d<=2304) */
static int rv_ready(void)
{
    if (RV.ready) return 1;
    if (RV.failed) return 0;
    VkDescriptorSetLayoutBinding b[6];
    for (int i = 0; i < 6; ++i) {
        b[i].binding = (uint32_t) i; b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1; b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; b[i].pImmutableSamplers = NULL;
    }
    VkDescriptorSetLayoutCreateInfo li = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    li.bindingCount = 6; li.pBindings = b;
    if (vkCreateDescriptorSetLayout(L.dev, &li, NULL, &RV.dsl) != VK_SUCCESS) { RV.failed = 1; return 0; }
    VkPushConstantRange r = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 32 };
    VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    pli.setLayoutCount = 1; pli.pSetLayouts = &RV.dsl;
    pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &r;
    if (vkCreatePipelineLayout(L.dev, &pli, NULL, &RV.pl) != VK_SUCCESS) { RV.failed = 1; return 0; }
    VkShaderModule sh = load_spv("shaders/router_dots.spv");   /* split-K dots (2026-12-09) */
    if (sh == VK_NULL_HANDLE) { RV.failed = 1; return 0; }
    VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = sh; cpi.stage.pName = "main";
    cpi.layout = RV.pl;
    const VkResult pr = vkCreateComputePipelines(L.dev, VK_NULL_HANDLE, 1, &cpi, NULL, &RV.pipe);
    vkDestroyShaderModule(L.dev, sh, NULL);
    if (pr != VK_SUCCESS) { RV.pipe = VK_NULL_HANDLE; RV.failed = 1; return 0; }
    { VkShaderModule sh2 = load_spv("shaders/router_topk.spv");
      if (sh2 == VK_NULL_HANDLE) { RV.failed = 1; return 0; }
      cpi.stage.module = sh2;
      const VkResult pr2 = vkCreateComputePipelines(L.dev, VK_NULL_HANDLE, 1, &cpi, NULL, &RV.pipe2);
      vkDestroyShaderModule(L.dev, sh2, NULL);
      if (pr2 != VK_SUCCESS) { RV.pipe2 = VK_NULL_HANDLE; RV.failed = 1; return 0; } }
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6 };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(L.dev, &dpi, NULL, &RV.pool) != VK_SUCCESS) { RV.failed = 1; return 0; }
    VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    ai.descriptorPool = RV.pool; ai.descriptorSetCount = 1; ai.pSetLayouts = &RV.dsl;
    if (vkAllocateDescriptorSets(L.dev, &ai, &RV.ds) != VK_SUCCESS) { RV.failed = 1; return 0; }
    const VkMemoryPropertyFlags hp = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    /* Router banks DEVICE_LOCAL (2026-12-09): host-visible-only picked sysmem (~5 GB/s GPU reads;
     * router CB measured 226 us/call GPU-busy). DLP|HV|COHERENT via ReBAR keeps host memcpy writes;
     * fallback to plain hostmem. Escape: IN2_RV_HOSTMEM=1. */
    const VkMemoryPropertyFlags dlp = getenv("IN2_RV_HOSTMEM") ? hp : (hp | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    const int okx = buf_make((VkDeviceSize) 8192 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, dlp, 1, &RV.xb, &RV.xbm, (void **) &RV.xp) ||
                    buf_make((VkDeviceSize) 8192 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &RV.xb, &RV.xbm, (void **) &RV.xp);
    const int okw = buf_make((VkDeviceSize) 48ull * RV_BANKF * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, dlp, 1, &RV.wb, &RV.wbm, (void **) &RV.wp) ||
                    buf_make((VkDeviceSize) 48ull * RV_BANKF * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &RV.wb, &RV.wbm, (void **) &RV.wp);
    const int okp = buf_make((VkDeviceSize) 256 * 16 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &RV.pb, &RV.pbm, NULL);
    if (!okp || !okx || !okw ||
        !buf_make((VkDeviceSize) 256 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &RV.bb, &RV.bbm, (void **) &RV.bp) ||
        !buf_make((VkDeviceSize) 256 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &RV.bb, &RV.bbm, (void **) &RV.bp) ||
        !buf_make((VkDeviceSize) 64 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hp, 1, &RV.ib, &RV.ibm, (void **) &RV.ip) ||
        !buf_make((VkDeviceSize) 64 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hp, 1, &RV.ob, &RV.obm, (void **) &RV.op)) {
        RV.failed = 1; return 0;
    }
    VkDescriptorBufferInfo dbi[6] = { { RV.xb, 0, VK_WHOLE_SIZE }, { RV.wb, 0, VK_WHOLE_SIZE }, { RV.bb, 0, VK_WHOLE_SIZE }, { RV.ib, 0, VK_WHOLE_SIZE }, { RV.ob, 0, VK_WHOLE_SIZE }, { RV.pb, 0, VK_WHOLE_SIZE } };
    VkWriteDescriptorSet wr[6];
    for (int i = 0; i < 6; ++i) {
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wr[i].pNext = NULL;
        wr[i].dstSet = RV.ds; wr[i].dstBinding = (uint32_t) i; wr[i].dstArrayElement = 0;
        wr[i].descriptorCount = 1; wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pImageInfo = NULL; wr[i].pBufferInfo = &dbi[i]; wr[i].pTexelBufferView = NULL;
    }
    vkUpdateDescriptorSets(L.dev, 6, wr, 0, NULL);
    RV.ready = 1;
    return 1;
}
double g_rtr_s[4]; long g_rtr_n[4];
double g_sf_alloc, g_sf_ds, g_sf_fin; long g_sf_n; /* router sub-times: in, submit, wait_incl_submit */
static VkQueryPool g_rtrq; double g_rtr_gpu = 0.0; long g_rtr_gpun = 0;
static int wubu_vk_router_inner(const float *x, const float *W, const float *bias, int n_expert, int d_model, int top_k, float scale, int *idx_out, float *w_out, VkBuffer xsrc, int defer)
{
    g_vk_tag = T_ROUTER;
    if (!wubu_vk_ready() || !act_ready() || !rv_ready()) return 0;
    if (n_expert <= 0 || n_expert > 256 || d_model <= 0 || d_model > 2304 || top_k <= 0 || top_k > 64) return 0;
    if ((uint32_t) n_expert * (uint32_t) d_model > RV_BANKF) return 0;
    const double _rs0 = vk_now();
    if (!xsrc) memcpy(RV.xp, x, sizeof(float) * (size_t) d_model); /* xsrc: in-CB copy staged below */
    if (bias) memcpy(RV.bp, bias, sizeof(float) * (size_t) n_expert);
    /* Resident bank lookup: hit -> skip the 1.2-2.4MB re-upload; table full -> slot 0 spills (re-uploads same slot).
     * Key = (ptr, ne, d, sampled-content fingerprint): a bare pointer key false-hits when a freed W's address is
     * remalloc'd for different weights (test_vk_router k=16 caught exactly that). */
    const size_t nn_ = (size_t) n_expert * (size_t) d_model;
    uint32_t fp_; { uint32_t a, b, c; memcpy(&a, W, 4); memcpy(&b, W + nn_ - 1, 4); memcpy(&c, W + nn_ / 2, 4); fp_ = a * 31u + b * 17u + c * 101u; }
    int rslot = -1;
    for (int i = 0; i < RV.nbank; ++i) if (RV.banks[i].key == W && RV.banks[i].ne == n_expert && RV.banks[i].d == d_model && RV.banks[i].fp == fp_) { rslot = i; break; }
    if (rslot < 0) {
        rslot = (RV.nbank < 48) ? RV.nbank++ : 0;
        memcpy(RV.wp + (size_t) rslot * RV_BANKF, W, sizeof(float) * nn_);   /* row-major banks for split-K dots */
        RV.banks[rslot].key = W; RV.banks[rslot].ne = n_expert; RV.banks[rslot].d = d_model; RV.banks[rslot].fp = fp_;
    }
    { const double _rn = vk_now(); g_rtr_s[0] += _rn - _rs0; ++g_rtr_n[0]; }
    (void) 0; /* old single-dispatch pc removed: split-K pushes inline at dispatch */
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    const uint32_t nchunks = (uint32_t)((d_model + 255) / 256);
    vkBeginCommandBuffer(A.cb, &bi);
    if (xsrc) { /* copy-in from a foreign buffer (prep graph out): submits BEHIND its CB on the same queue */
        VkBufferCopy rg = { 0, 0, sizeof(float) * (size_t) d_model };
        vkCmdCopyBuffer(A.cb, xsrc, RV.xb, 1, &rg);
        VkBufferMemoryBarrier bm3 = { VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER };
        bm3.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; bm3.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        bm3.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; bm3.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bm3.buffer = RV.xb; bm3.offset = 0; bm3.size = sizeof(float) * (size_t) d_model;
        vkCmdPipelineBarrier(A.cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 1, &bm3, 0, NULL);
    }
    if (!g_rtrq) { VkQueryPoolCreateInfo _q = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO }; _q.queryType = VK_QUERY_TYPE_TIMESTAMP; _q.queryCount = 2; if (vkCreateQueryPool(L.dev, &_q, NULL, &g_rtrq) == VK_SUCCESS) vkCmdResetQueryPool(A.cb, g_rtrq, 0, 2); } else vkCmdResetQueryPool(A.cb, g_rtrq, 0, 2);
    if (g_rtrq) vkCmdWriteTimestamp(A.cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, g_rtrq, 0); /* RTRTS q0 */
    vkCmdBindPipeline(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, RV.pipe);
    vkCmdBindDescriptorSets(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, RV.pl, 0, 1, &RV.ds, 0, NULL);
    /* split-K pushes inline at dispatch (2026-12-09) */
    { struct { uint32_t n_expert, d_model, woff, nchunks; } pcd = { (uint32_t) n_expert, (uint32_t) d_model, (uint32_t) rslot * RV_BANKF, nchunks };
      vkCmdPushConstants(A.cb, RV.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pcd), &pcd);
      vkCmdDispatch(A.cb, (uint32_t) n_expert * nchunks, 1u, 1u);
      VkBufferMemoryBarrier bm2 = { VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER };
      bm2.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; bm2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      bm2.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; bm2.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      bm2.buffer = RV.pb; bm2.offset = 0; bm2.size = VK_WHOLE_SIZE;
      vkCmdPipelineBarrier(A.cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL, 1, &bm2, 0, NULL);
      vkCmdBindPipeline(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, RV.pipe2);
      struct { uint32_t n_expert, top_k; float scale; uint32_t use_bias; uint32_t nchunks; } pct = { (uint32_t) n_expert, (uint32_t) top_k, scale, bias ? 1u : 0u, nchunks };
      vkCmdPushConstants(A.cb, RV.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pct), &pct);
      vkCmdDispatch(A.cb, 1u, 1u, 1u); }
    if (g_rtrq) vkCmdWriteTimestamp(A.cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_rtrq, 1); /* RTRTS q1 */
    vkEndCommandBuffer(A.cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &A.cb;
    vkResetFences(L.dev, 1, &A.fence);
    { /* RTRSUB submit time (recorded after submit below via _rs1->wait line) */ }
    const double _rs1 = vk_now();
    ++g_vk_subs; if (vk_submit_locked(&si, A.fence) != VK_SUCCESS) return 0;
    if (defer) return 1; /* caller collects via wubu_vk_router_dev_collect */
    vk_wait_name("router");
    if (vk_counted_wait(L.dev, 1, &A.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return 0;
    vk_wait_name("wait");
    { const double _rn = vk_now(); g_rtr_s[3] += _rn - _rs1; ++g_rtr_n[3]; } /* RTRSUB wait incl submit */
    if (g_rtrq) { uint64_t _tv[2] = {0,0}; if (vkGetQueryPoolResults(L.dev, g_rtrq, 0, 2, sizeof(_tv), _tv, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) { g_rtr_gpu += (double)(_tv[1] - _tv[0]) * (double)g_ts_period * 1e-9; ++g_rtr_gpun; } } /* RTRTS read */
    memcpy(idx_out, RV.ip, sizeof(int) * (size_t) top_k);
    memcpy(w_out, RV.op, sizeof(float) * (size_t) top_k);
    return 1;
}
int wubu_vk_router(const float *x, const float *W, const float *bias, int n_expert, int d_model, int top_k, float scale, int *idx_out, float *w_out)
{
    pthread_mutex_lock(&g_vk_lane_mtx);
    const int rc = wubu_vk_router_inner(x, W, bias, n_expert, d_model, top_k, scale, idx_out, w_out, VK_NULL_HANDLE, 0);
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}
/* Router copy-in: stage x from a device buffer in-CB (submits behind the producer's CB on the
 * same queue), collect later. Caller MUST collect (even to discard) before any other A.cb use. */
int wubu_vk_router_dev_submit(uint64_t xsrc, const float *W, const float *bias, int n_expert, int d_model, int top_k, float scale)
{
    pthread_mutex_lock(&g_vk_lane_mtx);
    const int rc = wubu_vk_router_inner(NULL, W, bias, n_expert, d_model, top_k, scale, NULL, NULL, (VkBuffer)(uintptr_t) xsrc, 1);
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}
int wubu_vk_router_dev_collect(int *idx_out, float *w_out, int top_k)
{
    pthread_mutex_lock(&g_vk_lane_mtx);
    int rc = 1;
    vk_wait_name("router");
    if (vk_counted_wait(L.dev, 1, &A.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) rc = 0;
    vk_wait_name("wait");
    if (rc && g_rtrq) { uint64_t _tv[2] = {0,0}; if (vkGetQueryPoolResults(L.dev, g_rtrq, 0, 2, sizeof(_tv), _tv, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) { g_rtr_gpu += (double)(_tv[1] - _tv[0]) * (double)g_ts_period * 1e-9; ++g_rtr_gpun; } }
    if (rc && idx_out) memcpy(idx_out, RV.ip, sizeof(int) * (size_t) top_k);
    if (rc && w_out) memcpy(w_out, RV.op, sizeof(float) * (size_t) top_k);
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}

/* ---- GPU sliding-window attention, decode slice (M2 kernel): WG per head, sink softmax.
 * K/V are the window slice [nkey][kdim] uploaded per call (gate-grade; graph arc keeps KV resident). */
static struct {
    VkDescriptorSetLayout dsl; VkDescriptorPool pool; VkDescriptorSet ds;
    VkPipelineLayout pl; VkPipeline pipe;
    VkBuffer qb, kb, vb, bb, sb, ob; VkDeviceMemory qbm, kbm, vbm, bbm, sbm, obm;
    float *qp, *kp, *vp, *bp, *sp, *op;
    int ready, failed;
} AV;
static int av_ready(void)
{
    if (AV.ready) return 1;
    if (AV.failed) return 0;
    VkDescriptorSetLayoutBinding b[6];
    for (int i = 0; i < 6; ++i) {
        b[i].binding = (uint32_t) i; b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1; b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; b[i].pImmutableSamplers = NULL;
    }
    VkDescriptorSetLayoutCreateInfo li = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    li.bindingCount = 6; li.pBindings = b;
    if (vkCreateDescriptorSetLayout(L.dev, &li, NULL, &AV.dsl) != VK_SUCCESS) { AV.failed = 1; return 0; }
    VkPushConstantRange r = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 32 };
    VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    pli.setLayoutCount = 1; pli.pSetLayouts = &AV.dsl;
    pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &r;
    if (vkCreatePipelineLayout(L.dev, &pli, NULL, &AV.pl) != VK_SUCCESS) { AV.failed = 1; return 0; }
    VkShaderModule sh = load_spv("shaders/attn_win.spv");
    if (sh == VK_NULL_HANDLE) { AV.failed = 1; return 0; }
    VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = sh; cpi.stage.pName = "main";
    cpi.layout = AV.pl;
    const VkResult pr = vkCreateComputePipelines(L.dev, VK_NULL_HANDLE, 1, &cpi, NULL, &AV.pipe);
    vkDestroyShaderModule(L.dev, sh, NULL);
    if (pr != VK_SUCCESS) { AV.pipe = VK_NULL_HANDLE; AV.failed = 1; return 0; }
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6 };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(L.dev, &dpi, NULL, &AV.pool) != VK_SUCCESS) { AV.failed = 1; return 0; }
    VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    ai.descriptorPool = AV.pool; ai.descriptorSetCount = 1; ai.pSetLayouts = &AV.dsl;
    if (vkAllocateDescriptorSets(L.dev, &ai, &AV.ds) != VK_SUCCESS) { AV.failed = 1; return 0; }
    const VkMemoryPropertyFlags hp = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkDeviceSize kv_cap = (VkDeviceSize) 4096 * 8192 * 4;
    if (!buf_make((VkDeviceSize) 64 * 8192 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &AV.qb, &AV.qbm, (void **) &AV.qp) ||
        !buf_make(kv_cap, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &AV.kb, &AV.kbm, (void **) &AV.kp) ||
        !buf_make(kv_cap, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &AV.vb, &AV.vbm, (void **) &AV.vp) ||
        !buf_make((VkDeviceSize) 64 * 4096 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &AV.bb, &AV.bbm, (void **) &AV.bp) ||
        !buf_make((VkDeviceSize) 64 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &AV.sb, &AV.sbm, (void **) &AV.sp) ||
        !buf_make((VkDeviceSize) 64 * 8192 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &AV.ob, &AV.obm, (void **) &AV.op)) {
        AV.failed = 1; return 0;
    }
    VkDescriptorBufferInfo dbi[6] = { { AV.qb, 0, VK_WHOLE_SIZE }, { AV.kb, 0, VK_WHOLE_SIZE }, { AV.vb, 0, VK_WHOLE_SIZE }, { AV.bb, 0, VK_WHOLE_SIZE }, { AV.sb, 0, VK_WHOLE_SIZE }, { AV.ob, 0, VK_WHOLE_SIZE } };
    VkWriteDescriptorSet wr[6];
    for (int i = 0; i < 6; ++i) {
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wr[i].pNext = NULL;
        wr[i].dstSet = AV.ds; wr[i].dstBinding = (uint32_t) i; wr[i].dstArrayElement = 0;
        wr[i].descriptorCount = 1; wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pImageInfo = NULL; wr[i].pBufferInfo = &dbi[i]; wr[i].pTexelBufferView = NULL;
    }
    vkUpdateDescriptorSets(L.dev, 6, wr, 0, NULL);
    AV.ready = 1;
    return 1;
}
static int wubu_vk_attn_win_inner(const float *q, const float *K, const float *V, const float *bias, const float *sink,
                                  int nh, int hd, int kdim, int nkey, int kvh_stride, int gp, int jlo, int ext, float *out)
{
    g_vk_tag = T_ATTN;
    if (!wubu_vk_ready() || !act_ready() || !av_ready()) return 0;
    if (nh <= 0 || nh > 64 || hd <= 0 || hd > 8192 || kdim <= 0 || kdim > 8192 || nkey <= 0 || nkey > 4096 ||
        kvh_stride <= 0 || ext <= 0 || (size_t) nkey * (size_t) kdim > (size_t) 4096 * 8192) return 0;
    memcpy(AV.qp, q, sizeof(float) * (size_t) nh * (size_t) hd);
    memcpy(AV.kp, K, sizeof(float) * (size_t) nkey * (size_t) kdim);
    memcpy(AV.vp, V, sizeof(float) * (size_t) nkey * (size_t) kdim);
    memcpy(AV.bp, bias, sizeof(float) * (size_t) nh * (size_t) ext);
    memcpy(AV.sp, sink, sizeof(float) * (size_t) nh);
    struct { uint32_t nh, hd, kdim, nkey, kvh_stride, gp, jlo, ext; } pc =
        { (uint32_t) nh, (uint32_t) hd, (uint32_t) kdim, (uint32_t) nkey, (uint32_t) kvh_stride, (uint32_t) gp, (uint32_t) jlo, (uint32_t) ext };
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(A.cb, &bi);
    vkCmdBindPipeline(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, AV.pipe);
    vkCmdBindDescriptorSets(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, AV.pl, 0, 1, &AV.ds, 0, NULL);
    vkCmdPushConstants(A.cb, AV.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
    vkCmdDispatch(A.cb, (uint32_t) nh, 1u, 1u);
    vkEndCommandBuffer(A.cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &A.cb;
    vkResetFences(L.dev, 1, &A.fence);
    ++g_vk_subs; if (vk_submit_locked(&si, A.fence) != VK_SUCCESS) return 0;
    if (vk_counted_wait(L.dev, 1, &A.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return 0;
    memcpy(out, AV.op, sizeof(float) * (size_t) nh * (size_t) hd);
    return 1;
}
int wubu_vk_attn_win(const float *q, const float *K, const float *V, const float *bias, const float *sink,
                     int nh, int hd, int kdim, int nkey, int kvh_stride, int gp, int jlo, int ext, float *out)
{
    pthread_mutex_lock(&g_vk_lane_mtx);
    const int rc = wubu_vk_attn_win_inner(q, K, V, bias, sink, nh, hd, kdim, nkey, kvh_stride, gp, jlo, ext, out);
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}

/* ---- GPU depthwise shortconv (M2 kernel): in2_shortconv semantics, history rows supplied by caller. */
static struct {
    VkDescriptorSetLayout dsl; VkDescriptorPool pool; VkDescriptorSet ds;
    VkPipelineLayout pl; VkPipeline pipe;
    VkBuffer xb, wb, ob; VkDeviceMemory xbm, wbm, obm; float *xp, *wp, *op;
    int ready, failed;
} SC;
static int sc_ready(void)
{
    if (SC.ready) return 1;
    if (SC.failed) return 0;
    VkDescriptorSetLayoutBinding b[3];
    for (int i = 0; i < 3; ++i) {
        b[i].binding = (uint32_t) i; b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1; b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; b[i].pImmutableSamplers = NULL;
    }
    VkDescriptorSetLayoutCreateInfo li = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    li.bindingCount = 3; li.pBindings = b;
    if (vkCreateDescriptorSetLayout(L.dev, &li, NULL, &SC.dsl) != VK_SUCCESS) { SC.failed = 1; return 0; }
    VkPushConstantRange r = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 12 };
    VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    pli.setLayoutCount = 1; pli.pSetLayouts = &SC.dsl;
    pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &r;
    if (vkCreatePipelineLayout(L.dev, &pli, NULL, &SC.pl) != VK_SUCCESS) { SC.failed = 1; return 0; }
    VkShaderModule sh = load_spv("shaders/shortconv.spv");
    if (sh == VK_NULL_HANDLE) { SC.failed = 1; return 0; }
    VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = sh; cpi.stage.pName = "main";
    cpi.layout = SC.pl;
    const VkResult pr = vkCreateComputePipelines(L.dev, VK_NULL_HANDLE, 1, &cpi, NULL, &SC.pipe);
    vkDestroyShaderModule(L.dev, sh, NULL);
    if (pr != VK_SUCCESS) { SC.pipe = VK_NULL_HANDLE; SC.failed = 1; return 0; }
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(L.dev, &dpi, NULL, &SC.pool) != VK_SUCCESS) { SC.failed = 1; return 0; }
    VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    ai.descriptorPool = SC.pool; ai.descriptorSetCount = 1; ai.pSetLayouts = &SC.dsl;
    if (vkAllocateDescriptorSets(L.dev, &ai, &SC.ds) != VK_SUCCESS) { SC.failed = 1; return 0; }
    const VkMemoryPropertyFlags hp = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkDeviceSize xcap = (VkDeviceSize) 4194304 * 4;
    if (!buf_make(xcap, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &SC.xb, &SC.xbm, (void **) &SC.xp) ||
        !buf_make((VkDeviceSize) 131072 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &SC.wb, &SC.wbm, (void **) &SC.wp) ||
        !buf_make(xcap, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &SC.ob, &SC.obm, (void **) &SC.op)) {
        SC.failed = 1; return 0;
    }
    VkDescriptorBufferInfo dbi[3] = { { SC.xb, 0, VK_WHOLE_SIZE }, { SC.wb, 0, VK_WHOLE_SIZE }, { SC.ob, 0, VK_WHOLE_SIZE } };
    VkWriteDescriptorSet wr[3];
    for (int i = 0; i < 3; ++i) {
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wr[i].pNext = NULL;
        wr[i].dstSet = SC.ds; wr[i].dstBinding = (uint32_t) i; wr[i].dstArrayElement = 0;
        wr[i].descriptorCount = 1; wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pImageInfo = NULL; wr[i].pBufferInfo = &dbi[i]; wr[i].pTexelBufferView = NULL;
    }
    vkUpdateDescriptorSets(L.dev, 3, wr, 0, NULL);
    SC.ready = 1;
    return 1;
}
static int wubu_vk_shortconv_inner(const float *x, int n_tok, int channels, const float *w, int k, float *out)
{
    g_vk_tag = T_CONV;
    if (!wubu_vk_ready() || !act_ready() || !sc_ready()) return 0;
    if (n_tok <= 0 || channels <= 0 || channels > 8192 || k <= 0 || k > 16 ||
        (size_t) n_tok * (size_t) channels > (size_t) 4194304 || (size_t) channels * (size_t) k > (size_t) 131072) return 0;
    memcpy(SC.xp, x, sizeof(float) * (size_t) n_tok * (size_t) channels);
    memcpy(SC.wp, w, sizeof(float) * (size_t) channels * (size_t) k);
    struct { uint32_t n_tok, channels, k; } pc = { (uint32_t) n_tok, (uint32_t) channels, (uint32_t) k };
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(A.cb, &bi);
    vkCmdBindPipeline(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, SC.pipe);
    vkCmdBindDescriptorSets(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, SC.pl, 0, 1, &SC.ds, 0, NULL);
    vkCmdPushConstants(A.cb, SC.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
    const uint32_t tot = (uint32_t) ((size_t) n_tok * (size_t) channels);
    vkCmdDispatch(A.cb, (tot + 255u) / 256u, 1u, 1u);
    vkEndCommandBuffer(A.cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &A.cb;
    vkResetFences(L.dev, 1, &A.fence);
    ++g_vk_subs; if (vk_submit_locked(&si, A.fence) != VK_SUCCESS) return 0;
    if (vk_counted_wait(L.dev, 1, &A.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return 0;
    memcpy(out, SC.op, sizeof(float) * (size_t) n_tok * (size_t) channels);
    return 1;
}
int wubu_vk_shortconv(const float *x, int n_tok, int channels, const float *w, int k, float *out)
{
    pthread_mutex_lock(&g_vk_lane_mtx);
    const int rc = wubu_vk_shortconv_inner(x, n_tok, channels, w, k, out);
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}

/* ---- GPU dynamic shortconv (M2 kernel): dw matvec + reversed-tap conv, in2_shortconv_dynamic. */
static struct {
    VkDescriptorSetLayout dsl_dw, dsl_cv; VkDescriptorPool pool; VkDescriptorSet ds_dw, ds_cv;
    VkPipelineLayout pl_dw, pl_cv; VkPipeline pipe_dw, pipe_cv;
    VkBuffer xb, stb, dib, dpb, dwb, ob; VkDeviceMemory xbm, stbm, dibm, dpbm, dwbm, obm;
    float *xp, *stp, *dip, *dpp, *dwp, *op;
    int ready, failed;
} SD;
static int sd_pipe(const char *spv, VkDescriptorSetLayout dsl, VkPipelineLayout *pl_out, VkPipeline *pipe_out, uint32_t pcrange)
{
    VkPushConstantRange r = { VK_SHADER_STAGE_COMPUTE_BIT, 0, pcrange };
    VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    pli.setLayoutCount = 1; pli.pSetLayouts = &dsl;
    pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &r;
    if (vkCreatePipelineLayout(L.dev, &pli, NULL, pl_out) != VK_SUCCESS) return 0;
    VkShaderModule sh = load_spv(spv);
    if (sh == VK_NULL_HANDLE) return 0;
    VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = sh; cpi.stage.pName = "main";
    cpi.layout = *pl_out;
    const VkResult pr = vkCreateComputePipelines(L.dev, VK_NULL_HANDLE, 1, &cpi, NULL, pipe_out);
    vkDestroyShaderModule(L.dev, sh, NULL);
    return pr == VK_SUCCESS;
}
static int sd_ready(void)
{
    if (SD.ready) return 1;
    if (SD.failed) return 0;
    VkDescriptorSetLayoutBinding bdw[3], bcv[4];
    for (int i = 0; i < 3; ++i) { bdw[i].binding = (uint32_t) i; bdw[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; bdw[i].descriptorCount = 1; bdw[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; bdw[i].pImmutableSamplers = NULL; }
    for (int i = 0; i < 4; ++i) { bcv[i].binding = (uint32_t) i; bcv[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; bcv[i].descriptorCount = 1; bcv[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; bcv[i].pImmutableSamplers = NULL; }
    VkDescriptorSetLayoutCreateInfo li = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    li.bindingCount = 3; li.pBindings = bdw;
    if (vkCreateDescriptorSetLayout(L.dev, &li, NULL, &SD.dsl_dw) != VK_SUCCESS) { SD.failed = 1; return 0; }
    li.bindingCount = 4; li.pBindings = bcv;
    if (vkCreateDescriptorSetLayout(L.dev, &li, NULL, &SD.dsl_cv) != VK_SUCCESS) { SD.failed = 1; return 0; }
    if (!sd_pipe("shaders/shortconv_dyn_dw.spv", SD.dsl_dw, &SD.pl_dw, &SD.pipe_dw, 12) ||
        !sd_pipe("shaders/shortconv_dyn.spv", SD.dsl_cv, &SD.pl_cv, &SD.pipe_cv, 16)) { SD.failed = 1; return 0; }
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 7 };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = 2; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(L.dev, &dpi, NULL, &SD.pool) != VK_SUCCESS) { SD.failed = 1; return 0; }
    VkDescriptorSetLayout lts[1];
    lts[0] = SD.dsl_dw;
    VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    ai.descriptorPool = SD.pool; ai.descriptorSetCount = 1; ai.pSetLayouts = lts;
    if (vkAllocateDescriptorSets(L.dev, &ai, &SD.ds_dw) != VK_SUCCESS) { SD.failed = 1; return 0; }
    lts[0] = SD.dsl_cv;
    if (vkAllocateDescriptorSets(L.dev, &ai, &SD.ds_cv) != VK_SUCCESS) { SD.failed = 1; return 0; }
    const VkMemoryPropertyFlags hp = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (!buf_make((VkDeviceSize) 4194304 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &SD.xb, &SD.xbm, (void **) &SD.xp) ||
        !buf_make((VkDeviceSize) 131072 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &SD.stb, &SD.stbm, (void **) &SD.stp) ||
        !buf_make((VkDeviceSize) 4194304 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &SD.dib, &SD.dibm, (void **) &SD.dip) ||
        !buf_make((VkDeviceSize) 4194304 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &SD.dpb, &SD.dpbm, (void **) &SD.dpp) ||
        !buf_make((VkDeviceSize) 262144 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &SD.dwb, &SD.dwbm, (void **) &SD.dwp) ||
        !buf_make((VkDeviceSize) 4194304 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &SD.ob, &SD.obm, (void **) &SD.op)) {
        SD.failed = 1; return 0;
    }
    VkDescriptorBufferInfo dbi_dw[3] = { { SD.dib, 0, VK_WHOLE_SIZE }, { SD.dpb, 0, VK_WHOLE_SIZE }, { SD.dwb, 0, VK_WHOLE_SIZE } };
    VkDescriptorBufferInfo dbi_cv[4] = { { SD.xb, 0, VK_WHOLE_SIZE }, { SD.stb, 0, VK_WHOLE_SIZE }, { SD.dwb, 0, VK_WHOLE_SIZE }, { SD.ob, 0, VK_WHOLE_SIZE } };
    VkWriteDescriptorSet wr[4];
    for (int i = 0; i < 4; ++i) {
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wr[i].pNext = NULL;
        wr[i].dstArrayElement = 0; wr[i].descriptorCount = 1;
        wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr[i].pImageInfo = NULL; wr[i].pTexelBufferView = NULL;
    }
    for (int i = 0; i < 3; ++i) { wr[i].dstSet = SD.ds_dw; wr[i].dstBinding = (uint32_t) i; wr[i].pBufferInfo = &dbi_dw[i]; }
    vkUpdateDescriptorSets(L.dev, 3, wr, 0, NULL);
    for (int i = 0; i < 4; ++i) { wr[i].dstSet = SD.ds_cv; wr[i].dstBinding = (uint32_t) i; wr[i].pBufferInfo = &dbi_cv[i]; }
    vkUpdateDescriptorSets(L.dev, 4, wr, 0, NULL);
    SD.ready = 1;
    return 1;
}
static int wubu_vk_shortconv_dyn_inner(const float *x, int n_tok, int channels, const float *stat,
                                       const float *dyn_proj, const float *dyn_input, int hidden, int n_head, int k, float *out)
{
    g_vk_tag = T_CONV;
    if (!wubu_vk_ready() || !act_ready() || !sd_ready()) return 0;
    if (n_tok <= 0 || channels <= 0 || channels > 8192 || n_head <= 0 || k <= 0 || k > 16 || hidden <= 0 || hidden > 8192 ||
        channels % n_head != 0 || (size_t) n_tok * (size_t) channels > (size_t) 4194304 ||
        (size_t) channels * (size_t) k > (size_t) 131072 || (size_t) n_head * (size_t) k > 512 ||
        (size_t) n_tok * (size_t) hidden > (size_t) 4194304 || (size_t) n_head * (size_t) k * (size_t) hidden > (size_t) 4194304) return 0;
    memcpy(SD.xp, x, sizeof(float) * (size_t) n_tok * (size_t) channels);
    memcpy(SD.stp, stat, sizeof(float) * (size_t) channels * (size_t) k);
    memcpy(SD.dip, dyn_input, sizeof(float) * (size_t) n_tok * (size_t) hidden);
    memcpy(SD.dpp, dyn_proj, sizeof(float) * (size_t) n_head * (size_t) k * (size_t) hidden);
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(A.cb, &bi);
    vkCmdBindPipeline(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, SD.pipe_dw);
    vkCmdBindDescriptorSets(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, SD.pl_dw, 0, 1, &SD.ds_dw, 0, NULL);
    struct { uint32_t n_tok, hidden, n_out; } pc1 = { (uint32_t) n_tok, (uint32_t) hidden, (uint32_t) (n_head * k) };
    vkCmdPushConstants(A.cb, SD.pl_dw, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc1, &pc1);
    vkCmdDispatch(A.cb, (uint32_t) n_tok * (uint32_t) (n_head * k), 1u, 1u); /* dw: one WG per (token,output) */
    VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT };
    vkCmdPipelineBarrier(A.cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    vkCmdBindPipeline(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, SD.pipe_cv);
    vkCmdBindDescriptorSets(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, SD.pl_cv, 0, 1, &SD.ds_cv, 0, NULL);
    struct { uint32_t n_tok, channels, n_head, k; } pc2 = { (uint32_t) n_tok, (uint32_t) channels, (uint32_t) n_head, (uint32_t) k };
    vkCmdPushConstants(A.cb, SD.pl_cv, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc2, &pc2);
    const uint32_t tot = (uint32_t) ((size_t) n_tok * (size_t) channels);
    vkCmdDispatch(A.cb, (tot + 255u) / 256u, 1u, 1u);
    vkEndCommandBuffer(A.cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &A.cb;
    vkResetFences(L.dev, 1, &A.fence);
    ++g_vk_subs; if (vk_submit_locked(&si, A.fence) != VK_SUCCESS) return 0;
    if (vk_counted_wait(L.dev, 1, &A.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return 0;
    memcpy(out, SD.op, sizeof(float) * (size_t) n_tok * (size_t) channels);
    return 1;
}
int wubu_vk_shortconv_dyn(const float *x, int n_tok, int channels, const float *stat,
                          const float *dyn_proj, const float *dyn_input, int hidden, int n_head, int k, float *out)
{
    pthread_mutex_lock(&g_vk_lane_mtx);
    const int rc = wubu_vk_shortconv_dyn_inner(x, n_tok, channels, stat, dyn_proj, dyn_input, hidden, n_head, k, out);
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}

/* ---- GPU q8_0 activation quantise (overhaul slice 1): device-side staging for iq-group path. */
enum { WUBU_STAGE_ELEMS = 4194304 };
static struct {
    VkDescriptorSetLayout dsl; VkDescriptorPool pool; VkDescriptorSet ds;
    VkPipelineLayout pl; VkPipeline pipe;
    VkBuffer xb, yb; VkDeviceMemory xbm, ybm; float *xp; uint8_t *yp;
    int ready, failed;
} AQ;
static int aq_ready(void)
{
    if (AQ.ready) return 1;
    if (AQ.failed) return 0;
    VkDescriptorSetLayoutBinding b[2];
    for (int i = 0; i < 2; ++i) {
        b[i].binding = (uint32_t) i; b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[i].descriptorCount = 1; b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; b[i].pImmutableSamplers = NULL;
    }
    VkDescriptorSetLayoutCreateInfo li = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    li.bindingCount = 2; li.pBindings = b;
    if (vkCreateDescriptorSetLayout(L.dev, &li, NULL, &AQ.dsl) != VK_SUCCESS) { AQ.failed = 1; return 0; }
    VkPushConstantRange r = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 4 };
    VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    pli.setLayoutCount = 1; pli.pSetLayouts = &AQ.dsl;
    pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &r;
    if (vkCreatePipelineLayout(L.dev, &pli, NULL, &AQ.pl) != VK_SUCCESS) { AQ.failed = 1; return 0; }
    VkShaderModule sh = load_spv("shaders/actq.spv");
    if (sh == VK_NULL_HANDLE) { AQ.failed = 1; return 0; }
    VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = sh; cpi.stage.pName = "main";
    cpi.layout = AQ.pl;
    const VkResult pr = vkCreateComputePipelines(L.dev, VK_NULL_HANDLE, 1, &cpi, NULL, &AQ.pipe);
    vkDestroyShaderModule(L.dev, sh, NULL);
    if (pr != VK_SUCCESS) { AQ.pipe = VK_NULL_HANDLE; AQ.failed = 1; return 0; }
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(L.dev, &dpi, NULL, &AQ.pool) != VK_SUCCESS) { AQ.failed = 1; return 0; }
    VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    ai.descriptorPool = AQ.pool; ai.descriptorSetCount = 1; ai.pSetLayouts = &AQ.dsl;
    if (vkAllocateDescriptorSets(L.dev, &ai, &AQ.ds) != VK_SUCCESS) { AQ.failed = 1; return 0; }
    const VkMemoryPropertyFlags hp = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (!buf_make((VkDeviceSize) (VkDeviceSize) WUBU_STAGE_ELEMS * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &AQ.xb, &AQ.xbm, (void **) &AQ.xp) ||
        !buf_make((VkDeviceSize) WUBU_STAGE_ELEMS, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &AQ.yb, &AQ.ybm, (void **) &AQ.yp)) {
        AQ.failed = 1; return 0;
    }
    VkDescriptorBufferInfo dbi[2] = { { AQ.xb, 0, VK_WHOLE_SIZE }, { AQ.yb, 0, VK_WHOLE_SIZE } };
    VkWriteDescriptorSet wr[2];
    for (int i = 0; i < 2; ++i) {
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; wr[i].pNext = NULL;
        wr[i].dstSet = AQ.ds; wr[i].dstBinding = (uint32_t) i; wr[i].dstArrayElement = 0;
        wr[i].descriptorCount = 1; wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pImageInfo = NULL; wr[i].pBufferInfo = &dbi[i]; wr[i].pTexelBufferView = NULL;
    }
    vkUpdateDescriptorSets(L.dev, 2, wr, 0, NULL);
    AQ.ready = 1;
    return 1;
}
static int wubu_vk_actq_inner(const float *x, int rows, int n_in, uint8_t *out)
{
    g_vk_tag = T_ACTQ;
    if (!wubu_vk_ready() || !act_ready() || !aq_ready()) return 0;
    if (rows <= 0 || n_in <= 0 || (n_in % 32) || (size_t) rows * (size_t) n_in > (size_t) WUBU_STAGE_ELEMS) return 0;
    const uint32_t groups = (uint32_t) ((size_t) rows * (size_t) (n_in / 32));
    memcpy(AQ.xp, x, sizeof(float) * (size_t) rows * (size_t) n_in);
    memset(AQ.yp, 0, (size_t) groups * 34u);
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(A.cb, &bi);
    vkCmdBindPipeline(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, AQ.pipe);
    vkCmdBindDescriptorSets(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, AQ.pl, 0, 1, &AQ.ds, 0, NULL);
    vkCmdPushConstants(A.cb, AQ.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof groups, &groups);
    vkCmdDispatch(A.cb, (groups + 255u) / 256u, 1u, 1u);
    vkEndCommandBuffer(A.cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &A.cb;
    vkResetFences(L.dev, 1, &A.fence);
    ++g_vk_subs; if (vk_submit_locked(&si, A.fence) != VK_SUCCESS) return 0;
    if (vk_counted_wait(L.dev, 1, &A.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return 0;
    memcpy(out, AQ.yp, (size_t) groups * 34u);
    return 1;
}
int wubu_vk_actq(const float *x, int rows, int n_in, uint8_t *out)
{
    pthread_mutex_lock(&g_vk_lane_mtx);
    const int rc = wubu_vk_actq_inner(x, rows, n_in, out);
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}

/* ---- token graph (overhaul slice 2): record rmsnorm -> sumx -> bt ONCE, replay per token.
 * Strata shape: activations chain device-side through aliased buffers (rmsnorm out == bt act);
 * replay only rewrites the input rows. bt quantises device-side from f32 act + sx (sumx kernel). */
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
double g_ts_gpu_ns = 0.0; long g_ts_gpu_n = 0;   /* graph-span GPU time accumulator (IN2_TS) */
double g_ts_mid_s = 0.0; long g_ts_mid_n = 0;   /* CB attn-leg bracket (queries 2->3) */
double g_ts_sub_s[2] = { 0.0, 0.0 }; long g_ts_sub_n = 0; /* 0=qkv+relb pre-attn (2->4), 1=attn_win (4->6) */
double g_ts_full2_s[3] = { 0.0, 0.0, 0.0 }; long g_ts_full2_n = 0; /* mid split: 0=q8->q4(bt-k/v), 1=q4->q6(dynconv), 2=q6->q9(clip+norm) */
double g_ts_full_s[3] = { 0.0, 0.0, 0.0 }; long g_ts_full_n = 0; /* full_span1 legs: 0=start->q8(bt-q), 1=q8->q9(dynconv), 2=q9->end(relb+pack) */
double g_ts_post_s[3] = { 0.0, 0.0, 0.0 }; long g_ts_post_n = 0; /* 0=Wg+gatemul (3->8), 1=Wo (8->9), 2=tail conv+addvec (9->span end) */
double g_ts_bt_s[3] = { 0.0, 0.0, 0.0 }; long g_ts_bt_n = 0; /* 0=relb chain (2->7), 1=bt-q+clip (7->5), 2=bt-kv+conv (5->4) */
double g_ts_norm_s[2] = { 0.0, 0.0 }; long g_ts_norm_n[2] = { 0, 0 }; /* norms leg by mode: 0=plain, 1=msgs */
void *g_ts_buck_p[16]; double g_ts_buck_s[16]; long g_ts_buck_n[16];
static void ts_bucket_add(void *ra, double sec) { for (int i2 = 0; i2 < 16; ++i2) { if (!g_ts_buck_p[i2]) { g_ts_buck_p[i2] = ra; break; } if (g_ts_buck_p[i2] == ra) break; } for (int i2 = 0; i2 < 16; ++i2) if (g_ts_buck_p[i2] == ra) { g_ts_buck_s[i2] += sec; ++g_ts_buck_n[i2]; return; } }
static VkDescriptorSetLayout g_dsl_sx = VK_NULL_HANDLE;
static VkPipelineLayout g_pl_sx = VK_NULL_HANDLE;
static VkPipeline g_pipe_sx = VK_NULL_HANDLE;
static int g_sx_failed = 0;
static int sx_ready(void)
{
    if (g_pipe_sx) return 1;
    if (g_sx_failed) return 0;
    VkDescriptorSetLayoutBinding b[2];
    for (int i = 0; i < 2; ++i) { b[i].binding = (uint32_t) i; b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; b[i].descriptorCount = 1; b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; b[i].pImmutableSamplers = NULL; }
    VkDescriptorSetLayoutCreateInfo li = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    li.bindingCount = 2; li.pBindings = b;
    if (vkCreateDescriptorSetLayout(L.dev, &li, NULL, &g_dsl_sx) != VK_SUCCESS) { g_sx_failed = 1; return 0; }
    VkPushConstantRange r = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 8 };
    VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    pli.setLayoutCount = 1; pli.pSetLayouts = &g_dsl_sx;
    pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &r;
    if (vkCreatePipelineLayout(L.dev, &pli, NULL, &g_pl_sx) != VK_SUCCESS) { g_sx_failed = 1; return 0; }
    VkShaderModule sh = load_spv("shaders/sumx.spv");
    if (sh == VK_NULL_HANDLE) { g_sx_failed = 1; return 0; }
    VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = sh; cpi.stage.pName = "main";
    cpi.layout = g_pl_sx;
    const VkResult pr = vkCreateComputePipelines(L.dev, VK_NULL_HANDLE, 1, &cpi, NULL, &g_pipe_sx);
    vkDestroyShaderModule(L.dev, sh, NULL);
    if (pr != VK_SUCCESS) { g_pipe_sx = VK_NULL_HANDLE; g_sx_failed = 1; return 0; }
    return 1;
}
static int graph_ds_alloc(vk_graph_t *g, VkDescriptorSetLayout dsl, VkDescriptorSet *out)
{
    VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    ai.descriptorPool = g->pool; ai.descriptorSetCount = 1; ai.pSetLayouts = &dsl;
    return vkAllocateDescriptorSets(L.dev, &ai, out) == VK_SUCCESS;
}
static void graph_ds_write(VkDescriptorSet ds, VkBuffer *bufs, int nbuf)
{
    VkDescriptorBufferInfo dbi[6];
    VkWriteDescriptorSet wr[6];
    memset(wr, 0, sizeof wr);
    for (int i = 0; i < nbuf; ++i) {
        dbi[i].buffer = bufs[i]; dbi[i].offset = 0; dbi[i].range = VK_WHOLE_SIZE;
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[i].dstSet = ds; wr[i].dstBinding = (uint32_t) i; wr[i].dstArrayElement = 0;
        wr[i].descriptorCount = 1; wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(L.dev, (uint32_t) nbuf, wr, 0, NULL);
}
vk_graph_t *wubu_vk_graph_new(void)
{
    if (!wubu_vk_ready() || !act_ready() || !rn_ready() || !sx_ready()) return NULL;
    vk_graph_t *g = (vk_graph_t *) calloc(1, sizeof(*g));
    if (!g) return NULL;
    const char *stage = getenv("IN2_GRAPH_NEW_STAGE");
    VkCommandBufferAllocateInfo cbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    cbi.commandPool = L.pool; cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbi.commandBufferCount = 1;
    if (stage && (!strcmp(stage, "nocb") || !strcmp(stage, "skipall"))) g->cb = L.cb;
    else if (vkAllocateCommandBuffers(L.dev, &cbi, &g->cb) != VK_SUCCESS) { free(g); return NULL; }
    VkFenceCreateInfo fi = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    if (stage && (!strcmp(stage, "nofence") || !strcmp(stage, "skipall"))) g->fence = L.fence;
    else if (vkCreateFence(L.dev, &fi, NULL, &g->fence) != VK_SUCCESS) { free(g); return NULL; }
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4096 };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = 512; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    dpi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    if (stage && (!strcmp(stage, "nopool") || !strcmp(stage, "skipall"))) g->pool = L.dp;
    else if (vkCreateDescriptorPool(L.dev, &dpi, NULL, &g->pool) != VK_SUCCESS) { free(g); return NULL; }
    if (g_ts_on) {
        VkQueryPoolCreateInfo qpci = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP; qpci.queryCount = 10; /* 0/1 span, 2/3 CB attn-leg, 4=qkv end, 6=attn end, 8=post-Wg+gatemul, 9=post-Wo */
        if (vkCreateQueryPool(L.dev, &qpci, NULL, &g->ts_pool) != VK_SUCCESS) g->ts_pool = VK_NULL_HANDLE; /* count set below */
    }
    return g;
}
static VkBuffer graph_buf_impl_dlp(vk_graph_t *g, size_t bytes, float **out_map); /* fwd: device-local variant for compute-read-heavy weight buffers */
static VkBuffer graph_buf_impl(vk_graph_t *g, size_t bytes, int mapped, float **out_map)
{
    if (!g || g->gnbufs >= 512 || bytes == 0) return VK_NULL_HANDLE;
    const VkMemoryPropertyFlags hp = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    float *mp = NULL;
    if (!buf_make(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                  hp, mapped, &g->gbufs[g->gnbufs], &g->gmems[g->gnbufs], mapped ? (void **) &mp : NULL)) return VK_NULL_HANDLE;
    g->gmaps[g->gnbufs] = mp;
    if (out_map) *out_map = mp;
    return g->gbufs[g->gnbufs++];
}
/* Device-local|host-visible variant: compute reads of weight-sized graph buffers from
 * sysmem-backed hostmem ran ~10x slower (MGW down/fw/gw: msgs norms leg 382us -> 89us
 * measured 2026-12-09). Scoped to read-heavy weights only: device-local graph buffers
 * consume the cache budget heap (all-dlp regressed @512 evictions 3044 -> 8281). */
static VkBuffer graph_buf_impl_dlp(vk_graph_t *g, size_t bytes, float **out_map)
{
    if (!g || g->gnbufs >= 512 || bytes == 0) return VK_NULL_HANDLE;
    const VkMemoryPropertyFlags dlp = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags hp = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    float *mp = NULL;
    int okb = getenv("IN2_GRAPHBUF_HOSTMEM") ? 0 : buf_make(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                  dlp, 1, &g->gbufs[g->gnbufs], &g->gmems[g->gnbufs], (void **) &mp);
    if (!okb) okb = buf_make(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                  hp, 1, &g->gbufs[g->gnbufs], &g->gmems[g->gnbufs], (void **) &mp);
    if (!okb) return VK_NULL_HANDLE;
    g->gmaps[g->gnbufs] = mp;
    if (out_map) *out_map = mp;
    return g->gbufs[g->gnbufs++];
}
float *wubu_vk_graph_buf_map(vk_graph_t *g, uint64_t h)
{
    if (!g) return NULL;
    for (int i = 0; i < g->gnbufs; ++i) if ((uint64_t) (uintptr_t) g->gbufs[i] == h) return g->gmaps[i];
    return NULL;
}
/* Host maps of a recorded attn2 body's ring buffers (slice 7g-d pool refresh). */
void wubu_vk_graph_ring_maps(vk_graph_t *g, float **kraw, float **vraw, float **kcb, float **vcb)
{
    if (kraw) *kraw = g ? wubu_vk_graph_buf_map(g, (uint64_t) (uintptr_t) g->krawb) : NULL;
    if (vraw) *vraw = g ? wubu_vk_graph_buf_map(g, (uint64_t) (uintptr_t) g->vrawb) : NULL;
    if (kcb) *kcb = g ? wubu_vk_graph_buf_map(g, (uint64_t) (uintptr_t) g->kcb) : NULL;
    if (vcb) *vcb = g ? wubu_vk_graph_buf_map(g, (uint64_t) (uintptr_t) g->vcb) : NULL;
}
uint64_t wubu_vk_graph_buf(vk_graph_t *g, size_t bytes, int mapped, float **out_map)
{
    return (uint64_t) (uintptr_t) graph_buf_impl(g, bytes, mapped, out_map);
}
void wubu_vk_graph_free(vk_graph_t *g)
{
    if (!g) return;
    for (int i = 0; i < g->gnbufs; ++i) { if (g->gbufs[i]) vkDestroyBuffer(L.dev, g->gbufs[i], NULL); if (g->gmems[i]) vkFreeMemory(L.dev, g->gmems[i], NULL); }
    for (int i = 0; i < g->npins; ++i) entry_unpin(g->pins[i]);
    if (g->e) { entry_unpin(g->e); g->e = NULL; }
    if (g->e_q) entry_unpin(g->e_q);
    if (g->e_k) entry_unpin(g->e_k);
    if (g->e_v) entry_unpin(g->e_v);
    if (g->e_o) entry_unpin(g->e_o);
    if (g->pool) vkDestroyDescriptorPool(L.dev, g->pool, NULL);
    if (g->ts_pool) vkDestroyQueryPool(L.dev, g->ts_pool, NULL);
    if (g->fence) vkDestroyFence(L.dev, g->fence, NULL);
    free(g);
}
/* Record rmsnorm(x*norm_w[eps]) -> sumx -> bt(tensor) into g->cb. Tensor must already be uploadable
 * via the bt entry cache (rows/ty as in wubu_vk_matvec_bt). Returns 1 when recorded. */
int wubu_vk_graph_record_rmsnorm_bt(vk_graph_t *g, int64_t tensor_id, const void *rows, int ty,
                                     int n_rows, int n_in, const float *norm_w, float eps, int rows_tok)
{
    if (!g || g->recorded || n_in <= 0 || (n_in % 32) || n_rows <= 0 || rows_tok <= 0) return 0;
    if ((size_t) rows_tok * (size_t) n_in > (size_t) WUBU_STAGE_ELEMS || (size_t) rows_tok * (size_t) n_rows > (size_t) WUBU_STAGE_ELEMS) return 0;
    const int nblk = n_in / 32;
    entry *e = cache_get_pinned(tensor_id);
    if (!e) { e = cache_upload(tensor_id, rows, ty, n_rows, n_in, nblk); if (!e) return 0; entry_pin(e); }
    else if (e->n_rows != n_rows || e->n_in != n_in || e->ty != ty) { entry_unpin(e); return 0; }
    const VkMemoryPropertyFlags hp = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkDeviceSize act_sz = (VkDeviceSize) rows_tok * (size_t) n_in * 4;
    if (!buf_make(act_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &g->xb, &g->xbm, (void **) &g->xmap) ||
        !buf_make((VkDeviceSize) n_in * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &g->wb, &g->wbm, (void **) &g->wmap) ||
        !buf_make(act_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 0, &g->ab, &g->abm, NULL) ||
        !buf_make((VkDeviceSize) rows_tok * (size_t) (n_in / 16) * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 0, &g->sb, &g->sbm, NULL) ||
        !buf_make((VkDeviceSize) rows_tok * (size_t) n_rows * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &g->ob, &g->obm, (void **) &g->omap)) {
        entry_unpin(e); return 0;
    }
    if (norm_w) memcpy(g->wmap, norm_w, sizeof(float) * (size_t) n_in);
    VkDescriptorSet ds_rn, ds_sx, ds_bt;
    if (!graph_ds_alloc(g, RN.dsl, &ds_rn) || !graph_ds_alloc(g, g_dsl_sx, &ds_sx) || !graph_ds_alloc(g, L.dsl, &ds_bt)) { entry_unpin(e); return 0; }
    { VkBuffer bufs[3] = { g->xb, g->wb, g->ab }; graph_ds_write(ds_rn, bufs, 3); }
    { VkBuffer bufs[2] = { g->ab, g->sb }; graph_ds_write(ds_sx, bufs, 2); }
    { VkBuffer bufs[5] = { e->w, e->ws, g->ab, g->sb, g->ob }; graph_ds_write(ds_bt, bufs, 5); }
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    if (vkBeginCommandBuffer(g->cb, &bi) != VK_SUCCESS) { entry_unpin(e); return 0; }
    /* rmsnorm: x -> act */
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, RN.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, RN.pl, 0, 1, &ds_rn, 0, NULL);
    { struct { uint32_t n, rows; float eps; uint32_t weighted; } pc = { (uint32_t) n_in, (uint32_t) rows_tok, eps, norm_w ? 1u : 0u };
      vkCmdPushConstants(g->cb, RN.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, (uint32_t) rows_tok, 1u, 1u);
    { VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT };
      vkCmdPipelineBarrier(g->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL); }
    /* sumx: act -> sx */
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pipe_sx);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl_sx, 0, 1, &ds_sx, 0, NULL);
    { struct { uint32_t rows, nsub; } pc = { (uint32_t) rows_tok, (uint32_t) (n_in / 16) };
      vkCmdPushConstants(g->cb, g_pl_sx, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    { const uint32_t tot = (uint32_t) ((size_t) rows_tok * (size_t) (n_in / 16));
      vkCmdDispatch(g->cb, (tot + 255u) / 256u, 1u, 1u); }
    { VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT };
      vkCmdPipelineBarrier(g->cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL); }
    /* bt: act+sx -> out (per-token dispatches, xbase/ybase windows like bt_dispatch) */
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, (!getenv("IN2_NO_BT1") && L.pipe_bt1 != VK_NULL_HANDLE) ? L.pipe_bt1 : L.pipe_bt);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.pl, 0, 1, &ds_bt, 0, NULL);
    { const uint32_t groups = (uint32_t) ((n_rows + VK_LANE_ROWS_WG - 1) / VK_LANE_ROWS_WG);
      for (int t = 0; t < rows_tok; ++t) {
          struct { uint32_t n_rows, nblk, xbase, ybase; } pc = { (uint32_t) n_rows, (uint32_t) nblk,
              (uint32_t) ((size_t) t * (size_t) n_in), (uint32_t) ((size_t) t * (size_t) n_rows) };
          vkCmdPushConstants(g->cb, L.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
          vkCmdDispatch(g->cb, groups, 1, 1);
      } }
    if (vkEndCommandBuffer(g->cb) != VK_SUCCESS) { entry_unpin(e); return 0; }
    g->e = e; g->n_in = n_in; g->n_rows = n_rows; g->rows_tok = rows_tok;
    g->eps = eps; g->weighted = norm_w != NULL; g->recorded = 1;
    return 1;
}
/* Replay: rewrite input rows, submit the recorded CB, collect outputs. 1=done, 0=declined. */
/* Record rmsnorm -> sumx -> bt(wq) -> attn_win -> sumx -> bt(wo) for one decode token.
 * K/V window rows + rel-bias + sink are uploaded at record time (gate-grade; the engine slice
 * appends wk/wv rows into ring buffers). Replay rewrites only x. */
static entry *graph_entry_resolve(int64_t tid, const void *rows, int ty, int n_rows, int n_in)
{
    const int nblk = n_in / 32;
    entry *e = cache_get_pinned(tid);
    if (!e) { e = cache_upload(tid, rows, ty, n_rows, n_in, nblk); if (!e) return NULL; entry_pin(e); }
    else if (e->n_rows != n_rows || e->n_in != n_in || e->ty != ty) { entry_unpin(e); return NULL; }
    return e;
}
static void graph_barrier(VkCommandBuffer cb)
{
    /* IN2_GRAPH_NOBAR experiment (2026-12-09, user-steered GPU-first): price the barrier tax in
     * recorded graphs. CUDA graphs (Strata) are stream-ordered with no explicit barriers; Vulkan
     * needs them for true hazards, so this is a measurement probe, NOT a candidate default. */
    static int nobar = -1;
    if (nobar < 0) nobar = getenv("IN2_GRAPH_NOBAR") ? 1 : 0;
    if (nobar) return;
    VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT };
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
}
int wubu_vk_graph_record_attn(vk_graph_t *g, int64_t tid_q, const void *rows_q, int ty_q, int n_qrows,
                              int64_t tid_o, const void *rows_o, int ty_o, int n_orows,
                              const float *norm_w, float eps, int n_in,
                              int nh, int hd, int kdim, int nkey, int kvh_stride, int gp, int jlo, int ext,
                              const float *K_host, const float *V_host, const float *bias_host, const float *sink_host)
{
    if (!g || g->recorded || !av_ready() || !sx_ready()) return 0;
    const int qdim = nh * hd;
    if (n_in <= 0 || (n_in % 32) || n_qrows != qdim || nh <= 0 || nh > 64 || hd <= 0 || hd > 8192 ||
        kdim <= 0 || kdim > 8192 || nkey <= 0 || nkey > 4096 || kvh_stride <= 0 || ext <= 0 ||
        (size_t) nkey * (size_t) kdim > (size_t) WUBU_STAGE_ELEMS) return 0;
    entry *eq = graph_entry_resolve(tid_q, rows_q, ty_q, n_qrows, n_in);
    if (!eq) return 0;
    entry *eo = graph_entry_resolve(tid_o, rows_o, ty_o, n_orows, qdim);
    if (!eo) { entry_unpin(eq); return 0; }
    const VkMemoryPropertyFlags hp = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (!buf_make((VkDeviceSize) n_in * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &g->xb, &g->xbm, (void **) &g->xmap) ||
        !buf_make((VkDeviceSize) n_in * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &g->wb, &g->wbm, (void **) &g->wmap) ||
        !buf_make((VkDeviceSize) n_in * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 0, &g->ab, &g->abm, NULL) ||
        !buf_make((VkDeviceSize) (n_in / 16) * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 0, &g->sb, &g->sbm, NULL) ||
        !buf_make((VkDeviceSize) qdim * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 0, &g->qb, &g->qbm, NULL) ||
        !buf_make((VkDeviceSize) nkey * (size_t) kdim * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &g->kb, &g->kbm, (void **) &g->kmap) ||
        !buf_make((VkDeviceSize) nkey * (size_t) kdim * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &g->vb, &g->vbm, (void **) &g->vmap) ||
        !buf_make((VkDeviceSize) nh * (size_t) ext * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &g->bib, &g->bibm, (void **) &g->bibp) ||
        !buf_make((VkDeviceSize) nh * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &g->sib, &g->sbm2, (void **) &g->sibp) ||
        !buf_make((VkDeviceSize) qdim * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 0, &g->aob, &g->aobm, NULL) ||
        !buf_make((VkDeviceSize) n_orows * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &g->ob, &g->obm, (void **) &g->omap)) {
        entry_unpin(eq); entry_unpin(eo); return 0;
    }
    /* second sx buffer reuses sb storage via separate buffer object */
    VkBuffer sb2buf = VK_NULL_HANDLE; VkDeviceMemory sb2mem = VK_NULL_HANDLE;
    if (!buf_make((VkDeviceSize) (qdim / 16) * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 0, &sb2buf, &sb2mem, NULL)) {
        entry_unpin(eq); entry_unpin(eo); return 0;
    }
    if (norm_w) memcpy(g->wmap, norm_w, sizeof(float) * (size_t) n_in);
    memcpy(g->kmap, K_host, sizeof(float) * (size_t) nkey * (size_t) kdim);
    memcpy(g->vmap, V_host, sizeof(float) * (size_t) nkey * (size_t) kdim);
    memcpy(g->bibp, bias_host, sizeof(float) * (size_t) nh * (size_t) ext);
    memcpy(g->sibp, sink_host, sizeof(float) * (size_t) nh);
    VkDescriptorSet ds_rn, ds_sx1, ds_bq, ds_av, ds_sx2, ds_bo;
    if (!graph_ds_alloc(g, RN.dsl, &ds_rn) || !graph_ds_alloc(g, g_dsl_sx, &ds_sx1) ||
        !graph_ds_alloc(g, L.dsl, &ds_bq) || !graph_ds_alloc(g, AV.dsl, &ds_av) ||
        !graph_ds_alloc(g, g_dsl_sx, &ds_sx2) || !graph_ds_alloc(g, L.dsl, &ds_bo)) {
        entry_unpin(eq); entry_unpin(eo); return 0;
    }
    { VkBuffer bufs[3] = { g->xb, g->wb, g->ab }; graph_ds_write(ds_rn, bufs, 3); }
    { VkBuffer bufs[2] = { g->ab, g->sb }; graph_ds_write(ds_sx1, bufs, 2); }
    { VkBuffer bufs[5] = { eq->w, eq->ws, g->ab, g->sb, g->qb }; graph_ds_write(ds_bq, bufs, 5); }
    { VkBuffer bufs[6] = { g->qb, g->kb, g->vb, g->bib, g->sib, g->aob }; graph_ds_write(ds_av, bufs, 6); }
    { VkBuffer bufs[2] = { g->aob, sb2buf }; graph_ds_write(ds_sx2, bufs, 2); }
    { VkBuffer bufs[5] = { eo->w, eo->ws, g->aob, sb2buf, g->ob }; graph_ds_write(ds_bo, bufs, 5); }
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    if (vkBeginCommandBuffer(g->cb, &bi) != VK_SUCCESS) { entry_unpin(eq); entry_unpin(eo); return 0; }
    /* rmsnorm x -> act */
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, RN.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, RN.pl, 0, 1, &ds_rn, 0, NULL);
    { struct { uint32_t n, rows; float eps; uint32_t weighted; } pc = { (uint32_t) n_in, 1u, eps, norm_w ? 1u : 0u };
      vkCmdPushConstants(g->cb, RN.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, 1u, 1u, 1u);
    graph_barrier(g->cb);
    /* sumx act -> sb */
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pipe_sx);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl_sx, 0, 1, &ds_sx1, 0, NULL);
    { struct { uint32_t rows, nsub; } pc = { 1u, (uint32_t) (n_in / 16) };
      vkCmdPushConstants(g->cb, g_pl_sx, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, (uint32_t) ((n_in / 16 + 255) / 256), 1u, 1u);
    graph_barrier(g->cb);
    /* bt wq: act+sb -> q */
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, (!getenv("IN2_NO_BT1") && L.pipe_bt1 != VK_NULL_HANDLE) ? L.pipe_bt1 : L.pipe_bt);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.pl, 0, 1, &ds_bq, 0, NULL);
    { struct { uint32_t n_rows, nblk, xbase, ybase; } pc = { (uint32_t) n_qrows, (uint32_t) (n_in / 32), 0u, 0u };
      vkCmdPushConstants(g->cb, L.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, (uint32_t) ((n_qrows + VK_LANE_ROWS_WG - 1) / VK_LANE_ROWS_WG), 1, 1);
    graph_barrier(g->cb);
    /* attn_win: q + K/V windows -> aob */
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, AV.pipe);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, AV.pl, 0, 1, &ds_av, 0, NULL);
    { struct { uint32_t nh, hd, kdim, nkey, kvh_stride, gp, jlo, ext; } pc =
          { (uint32_t) nh, (uint32_t) hd, (uint32_t) kdim, (uint32_t) nkey, (uint32_t) kvh_stride, (uint32_t) gp, (uint32_t) jlo, (uint32_t) ext };
      vkCmdPushConstants(g->cb, AV.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, (uint32_t) nh, 1u, 1u);
    graph_barrier(g->cb);
    /* sumx aob -> sb2 */
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pipe_sx);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl_sx, 0, 1, &ds_sx2, 0, NULL);
    { struct { uint32_t rows, nsub; } pc = { 1u, (uint32_t) (qdim / 16) };
      vkCmdPushConstants(g->cb, g_pl_sx, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, (uint32_t) ((qdim / 16 + 255) / 256), 1u, 1u);
    graph_barrier(g->cb);
    /* bt wo: aob+sb2 -> ob */
    vkCmdBindPipeline(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, (!getenv("IN2_NO_BT1") && L.pipe_bt1 != VK_NULL_HANDLE) ? L.pipe_bt1 : L.pipe_bt);
    vkCmdBindDescriptorSets(g->cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.pl, 0, 1, &ds_bo, 0, NULL);
    { struct { uint32_t n_rows, nblk, xbase, ybase; } pc = { (uint32_t) n_orows, (uint32_t) (qdim / 32), 0u, 0u };
      vkCmdPushConstants(g->cb, L.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc); }
    vkCmdDispatch(g->cb, (uint32_t) ((n_orows + VK_LANE_ROWS_WG - 1) / VK_LANE_ROWS_WG), 1, 1);
    if (vkEndCommandBuffer(g->cb) != VK_SUCCESS) { entry_unpin(eq); entry_unpin(eo); return 0; }
    g->e_q = eq; g->e_o = eo; g->n_in = n_in; g->n_rows = n_orows; g->rows_tok = 1;
    g->eps = eps; g->weighted = norm_w != NULL; g->recorded = 1;
    (void) sb2buf; (void) sb2mem;   /* leaked into graph lifetime (freed with graph pool in slice 4) */
    return 1;
}

static void graph_ds_write_off(VkDescriptorSet ds, VkBuffer *bufs, const VkDeviceSize *offs, int nbuf)
{
    if (nbuf <= 0 || nbuf > 16) return; /* was fixed [6]: 7-binding devgp layouts overflowed (2026-12-08) */
    VkDescriptorBufferInfo dbi[16];
    VkWriteDescriptorSet wr[16];
    memset(wr, 0, sizeof wr);
    for (int i = 0; i < nbuf; ++i) {
        dbi[i].buffer = bufs[i]; dbi[i].offset = offs[i]; dbi[i].range = VK_WHOLE_SIZE; /* sentinel stays whole: WHOLE-off wraps past maxStorageBufferRange (validation VUID-00333/00342, 2026-12-08) */
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[i].dstSet = ds; wr[i].dstBinding = (uint32_t) i; wr[i].dstArrayElement = 0;
        wr[i].descriptorCount = 1; wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(L.dev, (uint32_t) nbuf, wr, 0, NULL);
}
/* Generic IO replay for rec-op graphs: caller buffers mapped at record time via set_io. */
void wubu_vk_graph_set_io(vk_graph_t *g, float *in_map, size_t in_bytes, float *out_map, size_t out_bytes)
{
    if (!g) return;
    g->io_in_map = in_map; g->io_in_bytes = in_bytes;
    g->io_out_map = out_map; g->io_out_bytes = out_bytes;
}
static double graph_now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void gap_init(void) { if (g_gap_on < 0) g_gap_on = getenv("IN2_GAP") ? 1 : 0; }
static void gap_mark_poll(void) { gap_init(); if (g_gap_on) g_gap_last_s = graph_now_s(); }
static void gap_mark_submit(void) { gap_init(); if (g_gap_on && g_gap_last_s > 0) { g_gap_total_s += graph_now_s() - g_gap_last_s; ++g_gap_n; g_gap_last_s = 0; } }
/* Doorbell submit/poll (7g-h, Strata session_loop shape): submit WITHOUT waiting, host does other
 * work, then poll the mapped doorbell flag the CB fills as its last act. Plain memory spin vs
 * vkGetFenceStatus driver-call polling in vk_counted_wait. Fence is still waited after the flag
 * (instant if signalled) for the same memory-visibility guarantee replay_io provides today. */
uint64_t wubu_vk_graph_io_in_handle(vk_graph_t *g)
{
    if (!g || !g->io_in_map) return 0;
    for (int i = 0; i < g->gnbufs; ++i)
        if (g->gmaps[i] == g->io_in_map) return (uint64_t)(uintptr_t)g->gbufs[i];
    return 0;
}
int wubu_vk_graph_submit_raw(vk_graph_t *g)
{
    gap_mark_submit();
    if (!g || !g->recorded) return 0;
    if (vkGetFenceStatus(L.dev, g->fence) != VK_SUCCESS) return 0; /* previous submit still in flight: caller must poll first */
    if (g->ts_pool) { vkResetQueryPool(L.dev, g->ts_pool, 0, 10); if (g->ts_rec) g->ts_done = 1; }
    if (g->dbp) __atomic_store_n(g->dbp, 0u, __ATOMIC_RELEASE);
    vkResetFences(L.dev, 1, &g->fence);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &g->cb;
    ++g_vk_subs;
    if (vk_submit_locked(&si, g->fence) != VK_SUCCESS) return 0;
    g->t_submit = graph_now_s();
    return 1;
}
uint64_t wubu_vk_graph_io_out_handle(vk_graph_t *g)
{
    if (!g || !g->io_out_map) return 0;
    for (int i = 0; i < g->gnbufs; ++i)
        if (g->gmaps[i] == g->io_out_map) return (uint64_t)(uintptr_t)g->gbufs[i];
    return 0;
}
int wubu_vk_graph_submit_noin(vk_graph_t *g)
{
    gap_mark_submit();
    if (!g || !g->recorded) return 0;
    if (vkGetFenceStatus(L.dev, g->fence) != VK_SUCCESS) return 0; /* previous submit in flight: poll first */
    if (g->ts_pool) { vkResetQueryPool(L.dev, g->ts_pool, 0, 10); if (g->ts_rec) g->ts_done = 1; }
    if (g->dbp) __atomic_store_n(g->dbp, 0u, __ATOMIC_RELEASE);
    vkResetFences(L.dev, 1, &g->fence);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &g->cb;
    ++g_vk_subs;
    if (vk_submit_locked(&si, g->fence) != VK_SUCCESS) return 0;
    g->t_submit = graph_now_s();
    return 1;
}
int wubu_vk_graph_submit_io(vk_graph_t *g, const float *x)
{
    gap_mark_submit();
    if (!g || !g->recorded || !g->io_in_map || !x) return 0;
    if (vkGetFenceStatus(L.dev, g->fence) != VK_SUCCESS) return 0; /* previous submit still in flight: caller must poll first */
    if (g->ts_pool) { vkResetQueryPool(L.dev, g->ts_pool, 0, 10); if (g->ts_rec) g->ts_done = 1; } /* host-side reset (in-CB reset crashed the NVIDIA driver) */
    if (g->dbp) __atomic_store_n(g->dbp, 0u, __ATOMIC_RELEASE);
    memcpy(g->io_in_map, x, g->io_in_bytes);
    vkResetFences(L.dev, 1, &g->fence);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &g->cb;
    ++g_vk_subs;
    if (vk_submit_locked(&si, g->fence) != VK_SUCCESS) return 0;
    g->t_submit = graph_now_s();
    return 1;
}
int wubu_vk_graph_poll_io(vk_graph_t *g, float *out)
{
    if (!g || !g->recorded || !g->io_out_map || !out) return 0;
    ++g->polls;
    if (g->dbp) {
        struct timespec t0; clock_gettime(CLOCK_MONOTONIC, &t0);
        unsigned spin = 0;
        for (;;) {
            if (__atomic_load_n(g->dbp, __ATOMIC_ACQUIRE) != 0) break;
            if (((++spin & 8191u) == 0)) { /* clock check every 8192 spins, not per iteration (7g-h fix) */
                struct timespec t1; clock_gettime(CLOCK_MONOTONIC, &t1);
                double us = (t1.tv_sec - t0.tv_sec) * 1e6 + (t1.tv_nsec - t0.tv_nsec) / 1e3;
                if (us > 3000.0) break; /* fall through to the fence wait */
            }
        }
        if (__atomic_load_n(g->dbp, __ATOMIC_ACQUIRE) != 0 && vkGetFenceStatus(L.dev, g->fence) == VK_NOT_READY) ++g->rings_mid; /* saw ring mid-graph: pool had a window */
        g->ms_to_ring += (graph_now_s() - g->t_submit) * 1e3;
    }
    if (vk_counted_wait(L.dev, 1, &g->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return 0;
    if (g->ts_pool && g->ts_done) {
        uint64_t ts2[4] = { 0u, 0u, 0u, 0u };
        g->ts_done = 0;
        if (vkGetQueryPoolResults(L.dev, g->ts_pool, 0, 2, sizeof ts2, ts2, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
            g_ts_gpu_ns += (double) (ts2[1] - ts2[0]) * (double) g_ts_period; ++g_ts_gpu_n; ts_bucket_add(__builtin_return_address(0), (double) (ts2[1] - ts2[0]) * (double) g_ts_period / 1e9); { uint64_t mq[10] = {0u,0u,0u,0u,0u,0u,0u,0u,0u,0u}; int mok6[10] = {0,0,0,0,0,0,0,0,0,0}; for (int qi = 2; qi < 10; ++qi) { uint64_t one = 0; if (vkGetQueryPoolResults(L.dev, g->ts_pool, (uint32_t) qi, 1, sizeof one, &one, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) { mq[qi] = one; mok6[qi] = 1; } } if (mok6[2] && mok6[3] && mq[3] > mq[2]) { g_ts_mid_s += (double) (mq[3] - mq[2]) * (double) g_ts_period / 1e9; ++g_ts_mid_n; } if (mok6[2] && mok6[4] && mq[4] > mq[2]) g_ts_sub_s[0] += (double) (mq[4] - mq[2]) * (double) g_ts_period / 1e9; if (mok6[2] && mok6[4] && mq[4] > mq[2]) ++g_ts_sub_n; /* n==pre-attn valid count */ if (mok6[2] && mok6[6] && mq[6] > mq[2]) { g_ts_bt_s[0] += (double) (mq[6] - mq[2]) * (double) g_ts_period / 1e9; { int mm2 = g->ts_mode & 1; g_ts_norm_s[mm2] += (double) (mq[6] - mq[2]) * (double) g_ts_period / 1e9; ++g_ts_norm_n[mm2]; } } if (mok6[6] && mok6[7] && mq[7] > mq[6]) g_ts_bt_s[1] += (double) (mq[7] - mq[6]) * (double) g_ts_period / 1e9; if (mok6[7] && mok6[5] && mq[5] > mq[7]) { g_ts_bt_s[2] += (double) (mq[5] - mq[7]) * (double) g_ts_period / 1e9; ++g_ts_bt_n; }  if (mok6[3] && mok6[8] && mq[8] > mq[3]) { g_ts_post_s[0] += (double) (mq[8] - mq[3]) * (double) g_ts_period / 1e9; if (mok6[9] && mq[9] > mq[8]) g_ts_post_s[1] += (double) (mq[9] - mq[8]) * (double) g_ts_period / 1e9; if (mok6[9] && ts2[1] > mq[9]) g_ts_post_s[2] += (double) (ts2[1] - mq[9]) * (double) g_ts_period / 1e9; ++g_ts_post_n; } if (!mok6[3] && mok6[8] && mok6[9] && mq[8] > ts2[0] && mq[9] > mq[8] && ts2[1] > mq[9]) { g_ts_full_s[0] += (double)(mq[8]-ts2[0])*(double)g_ts_period/1e9; g_ts_full_s[1] += (double)(mq[9]-mq[8])*(double)g_ts_period/1e9; g_ts_full_s[2] += (double)(ts2[1]-mq[9])*(double)g_ts_period/1e9; ++g_ts_full_n; } if (!mok6[3] && mok6[8] && mok6[4] && mq[4] > mq[8] && mok6[6] && mq[6] > mq[4] && mok6[9] && mq[9] > mq[6]) { g_ts_full2_s[0] += (double)(mq[4]-mq[8])*(double)g_ts_period/1e9; g_ts_full2_s[1] += (double)(mq[6]-mq[4])*(double)g_ts_period/1e9; g_ts_full2_s[2] += (double)(mq[9]-mq[6])*(double)g_ts_period/1e9; ++g_ts_full2_n; } }
        }
    }
    memcpy(out, g->io_out_map, g->io_out_bytes);
    gap_mark_poll();
    return 1;
}
double wubu_vk_graph_ms_to_ring(vk_graph_t *g) { return g ? g->ms_to_ring : 0.0; }
long wubu_vk_graph_rings_mid(vk_graph_t *g) { return g ? g->rings_mid : 0; }
long wubu_vk_graph_polls(vk_graph_t *g) { return g ? g->polls : 0; }
int wubu_vk_graph_replay_io(vk_graph_t *g, const float *x, float *out)
{
    gap_mark_submit();
    if (!g || !g->recorded || !g->io_in_map || !g->io_out_map || !x || !out) return 0;
    if (vkGetFenceStatus(L.dev, g->fence) != VK_SUCCESS) return 0;
    if (g->ts_pool) { vkResetQueryPool(L.dev, g->ts_pool, 0, 10); if (g->ts_rec) g->ts_done = 1; }
    memcpy(g->io_in_map, x, g->io_in_bytes);
    vkResetFences(L.dev, 1, &g->fence);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &g->cb;
    ++g_vk_subs;
    if (vk_submit_locked(&si, g->fence) != VK_SUCCESS) return 0;
    if (vk_counted_wait(L.dev, 1, &g->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return 0;
    if (g->ts_pool && g->ts_done) {
        uint64_t ts2[4] = { 0u, 0u, 0u, 0u }; g->ts_done = 0;
        if (vkGetQueryPoolResults(L.dev, g->ts_pool, 0, 2, sizeof ts2, ts2, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS)
            g_ts_gpu_ns += (double) (ts2[1] - ts2[0]) * (double) g_ts_period, ++g_ts_gpu_n; ts_bucket_add(__builtin_return_address(0), (double) (ts2[1] - ts2[0]) * (double) g_ts_period / 1e9); { uint64_t mq[10] = {0u,0u,0u,0u,0u,0u,0u,0u,0u,0u}; int mok6[10] = {0,0,0,0,0,0,0,0,0,0}; for (int qi = 2; qi < 10; ++qi) { uint64_t one = 0; if (vkGetQueryPoolResults(L.dev, g->ts_pool, (uint32_t) qi, 1, sizeof one, &one, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) { mq[qi] = one; mok6[qi] = 1; } } if (mok6[2] && mok6[3] && mq[3] > mq[2]) { g_ts_mid_s += (double) (mq[3] - mq[2]) * (double) g_ts_period / 1e9; ++g_ts_mid_n; } if (mok6[2] && mok6[4] && mq[4] > mq[2]) g_ts_sub_s[0] += (double) (mq[4] - mq[2]) * (double) g_ts_period / 1e9; if (mok6[2] && mok6[4] && mq[4] > mq[2]) ++g_ts_sub_n; /* n==pre-attn valid count */ if (mok6[2] && mok6[6] && mq[6] > mq[2]) { g_ts_bt_s[0] += (double) (mq[6] - mq[2]) * (double) g_ts_period / 1e9; { int mm2 = g->ts_mode & 1; g_ts_norm_s[mm2] += (double) (mq[6] - mq[2]) * (double) g_ts_period / 1e9; ++g_ts_norm_n[mm2]; } } if (mok6[6] && mok6[7] && mq[7] > mq[6]) g_ts_bt_s[1] += (double) (mq[7] - mq[6]) * (double) g_ts_period / 1e9; if (mok6[7] && mok6[5] && mq[5] > mq[7]) { g_ts_bt_s[2] += (double) (mq[5] - mq[7]) * (double) g_ts_period / 1e9; ++g_ts_bt_n; }  if (mok6[3] && mok6[8] && mq[8] > mq[3]) { g_ts_post_s[0] += (double) (mq[8] - mq[3]) * (double) g_ts_period / 1e9; if (mok6[9] && mq[9] > mq[8]) g_ts_post_s[1] += (double) (mq[9] - mq[8]) * (double) g_ts_period / 1e9; if (mok6[9] && ts2[1] > mq[9]) g_ts_post_s[2] += (double) (ts2[1] - mq[9]) * (double) g_ts_period / 1e9; ++g_ts_post_n; } if (!mok6[3] && mok6[8] && mok6[9] && mq[8] > ts2[0] && mq[9] > mq[8] && ts2[1] > mq[9]) { g_ts_full_s[0] += (double)(mq[8]-ts2[0])*(double)g_ts_period/1e9; g_ts_full_s[1] += (double)(mq[9]-mq[8])*(double)g_ts_period/1e9; g_ts_full_s[2] += (double)(ts2[1]-mq[9])*(double)g_ts_period/1e9; ++g_ts_full_n; } if (!mok6[3] && mok6[8] && mok6[4] && mq[4] > mq[8] && mok6[6] && mq[6] > mq[4] && mok6[9] && mq[9] > mq[6]) { g_ts_full2_s[0] += (double)(mq[4]-mq[8])*(double)g_ts_period/1e9; g_ts_full2_s[1] += (double)(mq[6]-mq[4])*(double)g_ts_period/1e9; g_ts_full2_s[2] += (double)(mq[9]-mq[6])*(double)g_ts_period/1e9; ++g_ts_full2_n; } }
    }
    memcpy(out, g->io_out_map, g->io_out_bytes);
    return 1;
}

int wubu_vk_graph_replay(vk_graph_t *g, const float *x, float *out)
{
    gap_mark_submit();
    if (!g || !g->recorded || !x || !out) return 0;
    if (vkGetFenceStatus(L.dev, g->fence) != VK_SUCCESS) return 0;   /* previous replay still in flight: caller must not overwrite */
    if (g->ts_pool) { vkResetQueryPool(L.dev, g->ts_pool, 0, 10); if (g->ts_rec) g->ts_done = 1; }
    memcpy(g->xmap, x, sizeof(float) * (size_t) g->rows_tok * (size_t) g->n_in);
    vkResetFences(L.dev, 1, &g->fence);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &g->cb;
    ++g_vk_subs;
    if (vk_submit_locked(&si, g->fence) != VK_SUCCESS) return 0;
    if (vk_counted_wait(L.dev, 1, &g->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return 0;
    if (g->ts_pool && g->ts_done) {
        uint64_t ts2[4] = { 0u, 0u, 0u, 0u }; g->ts_done = 0;
        if (vkGetQueryPoolResults(L.dev, g->ts_pool, 0, 2, sizeof ts2, ts2, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS)
            g_ts_gpu_ns += (double) (ts2[1] - ts2[0]) * (double) g_ts_period, ++g_ts_gpu_n; ts_bucket_add(__builtin_return_address(0), (double) (ts2[1] - ts2[0]) * (double) g_ts_period / 1e9); { uint64_t mq[10] = {0u,0u,0u,0u,0u,0u,0u,0u,0u,0u}; int mok6[10] = {0,0,0,0,0,0,0,0,0,0}; for (int qi = 2; qi < 10; ++qi) { uint64_t one = 0; if (vkGetQueryPoolResults(L.dev, g->ts_pool, (uint32_t) qi, 1, sizeof one, &one, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) { mq[qi] = one; mok6[qi] = 1; } } if (mok6[2] && mok6[3] && mq[3] > mq[2]) { g_ts_mid_s += (double) (mq[3] - mq[2]) * (double) g_ts_period / 1e9; ++g_ts_mid_n; } if (mok6[2] && mok6[4] && mq[4] > mq[2]) g_ts_sub_s[0] += (double) (mq[4] - mq[2]) * (double) g_ts_period / 1e9; if (mok6[2] && mok6[4] && mq[4] > mq[2]) ++g_ts_sub_n; /* n==pre-attn valid count */ if (mok6[2] && mok6[6] && mq[6] > mq[2]) { g_ts_bt_s[0] += (double) (mq[6] - mq[2]) * (double) g_ts_period / 1e9; { int mm2 = g->ts_mode & 1; g_ts_norm_s[mm2] += (double) (mq[6] - mq[2]) * (double) g_ts_period / 1e9; ++g_ts_norm_n[mm2]; } } if (mok6[6] && mok6[7] && mq[7] > mq[6]) g_ts_bt_s[1] += (double) (mq[7] - mq[6]) * (double) g_ts_period / 1e9; if (mok6[7] && mok6[5] && mq[5] > mq[7]) { g_ts_bt_s[2] += (double) (mq[5] - mq[7]) * (double) g_ts_period / 1e9; ++g_ts_bt_n; }  if (mok6[3] && mok6[8] && mq[8] > mq[3]) { g_ts_post_s[0] += (double) (mq[8] - mq[3]) * (double) g_ts_period / 1e9; if (mok6[9] && mq[9] > mq[8]) g_ts_post_s[1] += (double) (mq[9] - mq[8]) * (double) g_ts_period / 1e9; if (mok6[9] && ts2[1] > mq[9]) g_ts_post_s[2] += (double) (ts2[1] - mq[9]) * (double) g_ts_period / 1e9; ++g_ts_post_n; } if (!mok6[3] && mok6[8] && mok6[9] && mq[8] > ts2[0] && mq[9] > mq[8] && ts2[1] > mq[9]) { g_ts_full_s[0] += (double)(mq[8]-ts2[0])*(double)g_ts_period/1e9; g_ts_full_s[1] += (double)(mq[9]-mq[8])*(double)g_ts_period/1e9; g_ts_full_s[2] += (double)(ts2[1]-mq[9])*(double)g_ts_period/1e9; ++g_ts_full_n; } if (!mok6[3] && mok6[8] && mok6[4] && mq[4] > mq[8] && mok6[6] && mq[6] > mq[4] && mok6[9] && mq[9] > mq[6]) { g_ts_full2_s[0] += (double)(mq[4]-mq[8])*(double)g_ts_period/1e9; g_ts_full2_s[1] += (double)(mq[6]-mq[4])*(double)g_ts_period/1e9; g_ts_full2_s[2] += (double)(mq[9]-mq[6])*(double)g_ts_period/1e9; ++g_ts_full2_n; } }
    }
    memcpy(out, g->omap, sizeof(float) * (size_t) g->rows_tok * (size_t) g->n_rows);
    return 1;
}

/* ---- GPU L2 clip + ring attention (overhaul slice 4a): in2_l2_clip + attn over ring K/V. */
static int wubu_vk_kernel2(const char *spv, VkDescriptorSetLayout dsl, uint32_t pcrange,
                           VkPipelineLayout *pl_out, VkPipeline *pipe_out)
{
    VkPushConstantRange r = { VK_SHADER_STAGE_COMPUTE_BIT, 0, pcrange };
    VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    pli.setLayoutCount = 1; pli.pSetLayouts = &dsl;
    pli.pushConstantRangeCount = 1; pli.pPushConstantRanges = &r;
    if (vkCreatePipelineLayout(L.dev, &pli, NULL, pl_out) != VK_SUCCESS) return 0;
    VkShaderModule sh = load_spv(spv);
    if (sh == VK_NULL_HANDLE) return 0;
    VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cpi.stage.module = sh; cpi.stage.pName = "main";
    cpi.layout = *pl_out;
    const VkResult pr = vkCreateComputePipelines(L.dev, VK_NULL_HANDLE, 1, &cpi, NULL, pipe_out);
    vkDestroyShaderModule(L.dev, sh, NULL);
    return pr == VK_SUCCESS;
}
static int wubu_vk_ds_layout(VkDescriptorSetLayout *dsl, int nbind)
{
    if (nbind <= 0 || nbind > 16) return 0; /* was fixed [6] (2026-12-08) */
    VkDescriptorSetLayoutBinding b[16];
    for (int i = 0; i < nbind; ++i) { b[i].binding = (uint32_t) i; b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; b[i].descriptorCount = 1; b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; b[i].pImmutableSamplers = NULL; }
    VkDescriptorSetLayoutCreateInfo li = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    li.bindingCount = (uint32_t) nbind; li.pBindings = b;
    return vkCreateDescriptorSetLayout(L.dev, &li, NULL, dsl) == VK_SUCCESS;
}
static int wubu_vk_ds_pool_set(VkDescriptorPool *pool, VkDescriptorSetLayout dsl, VkDescriptorSet *ds, VkBuffer *bufs, int nbuf)
{
    if (nbuf <= 0 || nbuf > 16) return 0;
    VkDescriptorBufferInfo dbi[16];
    VkWriteDescriptorSet wr[16];
    memset(wr, 0, sizeof wr);
    for (int i = 0; i < nbuf; ++i) {
        dbi[i].buffer = bufs[i]; dbi[i].offset = 0; dbi[i].range = VK_WHOLE_SIZE;
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[i].dstSet = *ds; wr[i].dstBinding = (uint32_t) i; wr[i].dstArrayElement = 0;
        wr[i].descriptorCount = 1; wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr[i].pBufferInfo = &dbi[i];
    }
    vkUpdateDescriptorSets(L.dev, (uint32_t) nbuf, wr, 0, NULL);
    (void) pool;
    return 1;
}
static int wubu_vk_ds_make(VkDescriptorPool pool, VkDescriptorSetLayout dsl, VkDescriptorSet *ds)
{
    VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    ai.descriptorPool = pool; ai.descriptorSetCount = 1; ai.pSetLayouts = &dsl;
    return vkAllocateDescriptorSets(L.dev, &ai, ds) == VK_SUCCESS;
}
/* L2 clip arena */
static struct {
    VkDescriptorSetLayout dsl; VkDescriptorPool pool; VkDescriptorSet ds;
    VkPipelineLayout pl; VkPipeline pipe;
    VkBuffer xb, sb; VkDeviceMemory xbm, sbm; float *xp, *sp;
    int ready, failed;
} LC;
static int lc_ready(void)
{
    if (LC.ready) return 1;
    if (LC.failed) return 0;
    if (!wubu_vk_ds_layout(&LC.dsl, 2)) { LC.failed = 1; return 0; }
    if (!wubu_vk_kernel2("shaders/l2clip.spv", LC.dsl, 16, &LC.pl, &LC.pipe)) { LC.failed = 1; return 0; }
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(L.dev, &dpi, NULL, &LC.pool) != VK_SUCCESS) { LC.failed = 1; return 0; }
    if (!wubu_vk_ds_make(LC.pool, LC.dsl, &LC.ds)) { LC.failed = 1; return 0; }
    const VkMemoryPropertyFlags hp = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (!buf_make((VkDeviceSize) WUBU_STAGE_ELEMS * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hp, 1, &LC.xb, &LC.xbm, (void **) &LC.xp) ||
        !buf_make((VkDeviceSize) 64 * 8192 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &LC.sb, &LC.sbm, (void **) &LC.sp)) { LC.failed = 1; return 0; }
    { VkBuffer bufs[2] = { LC.xb, LC.sb }; wubu_vk_ds_pool_set(&LC.pool, LC.dsl, &LC.ds, bufs, 2); }
    LC.ready = 1;
    return 1;
}
static int wubu_vk_l2clip_inner(const float *x, const float *scale, int nh, int hd, float thr, int rows, float *out)
{
    g_vk_tag = T_CLIP;
    if (!wubu_vk_ready() || !act_ready() || !lc_ready()) return 0;
    if (nh <= 0 || nh > 64 || hd <= 0 || hd > 8192 || rows <= 0 || (size_t) rows * (size_t) nh * (size_t) hd > (size_t) WUBU_STAGE_ELEMS) return 0;
    memcpy(LC.xp, x, sizeof(float) * (size_t) rows * (size_t) nh * (size_t) hd);
    if (scale) memcpy(LC.sp, scale, sizeof(float) * (size_t) nh * (size_t) hd);
    struct { uint32_t nh, hd; float thr; uint32_t use_scale; } pc = { (uint32_t) nh, (uint32_t) hd, thr, scale ? 1u : 0u };
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(A.cb, &bi);
    vkCmdBindPipeline(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, LC.pipe);
    vkCmdBindDescriptorSets(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, LC.pl, 0, 1, &LC.ds, 0, NULL);
    vkCmdPushConstants(A.cb, LC.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
    vkCmdDispatch(A.cb, (uint32_t) (nh * rows), 1u, 1u);
    vkEndCommandBuffer(A.cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &A.cb;
    vkResetFences(L.dev, 1, &A.fence);
    ++g_vk_subs; if (vk_submit_locked(&si, A.fence) != VK_SUCCESS) return 0;
    if (vk_counted_wait(L.dev, 1, &A.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return 0;
    memcpy(out, LC.xp, sizeof(float) * (size_t) rows * (size_t) nh * (size_t) hd);
    return 1;
}
int wubu_vk_l2clip(const float *x, const float *scale, int nh, int hd, float thr, int rows, float *out)
{
    pthread_mutex_lock(&g_vk_lane_mtx);
    const int rc = wubu_vk_l2clip_inner(x, scale, nh, hd, thr, rows, out);
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}
/* Argmax arena (argmax.comp): greedy first-occurrence pick over a logits row. */
static struct {
    VkDescriptorSetLayout dsl; VkDescriptorPool pool; VkDescriptorSet ds;
    VkPipelineLayout pl; VkPipeline pipe;
    VkBuffer xb, ob; VkDeviceMemory xbm, obm; float *xp; uint32_t *op;
    int ready, failed;
} AMX;
static int amx_ready(void)
{
    if (AMX.ready) return 1;
    if (AMX.failed) return 0;
    if (!wubu_vk_ds_layout(&AMX.dsl, 2)) { AMX.failed = 1; return 0; }
    if (!wubu_vk_kernel2("shaders/argmax.spv", AMX.dsl, 16, &AMX.pl, &AMX.pipe)) { AMX.failed = 1; return 0; }
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(L.dev, &dpi, NULL, &AMX.pool) != VK_SUCCESS) { AMX.failed = 1; return 0; }
    if (!wubu_vk_ds_make(AMX.pool, AMX.dsl, &AMX.ds)) { AMX.failed = 1; return 0; }
    const VkMemoryPropertyFlags hp = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (!buf_make((VkDeviceSize) WUBU_STAGE_ELEMS * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hp, 1, &AMX.xb, &AMX.xbm, (void **) &AMX.xp) ||
        !buf_make(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hp, 1, &AMX.ob, &AMX.obm, (void **) &AMX.op)) { AMX.failed = 1; return 0; }
    { VkBuffer bufs[2] = { AMX.xb, AMX.ob }; wubu_vk_ds_pool_set(&AMX.pool, AMX.dsl, &AMX.ds, bufs, 2); }
    AMX.ready = 1;
    return 1;
}
static int wubu_vk_argmax_inner(const float *x, int n, int *out_idx)
{
    if (!wubu_vk_ready() || !act_ready() || !amx_ready()) return 0;
    if (!x || n <= 0 || (size_t) n > (size_t) WUBU_STAGE_ELEMS) return 0;
    memcpy(AMX.xp, x, sizeof(float) * (size_t) n);
    struct { uint32_t n; } pc = { (uint32_t) n };
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(A.cb, &bi);
    vkCmdBindPipeline(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, AMX.pipe);
    vkCmdBindDescriptorSets(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, AMX.pl, 0, 1, &AMX.ds, 0, NULL);
    vkCmdPushConstants(A.cb, AMX.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
    vkCmdDispatch(A.cb, 1u, 1u, 1u);
    vkEndCommandBuffer(A.cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &A.cb;
    vkResetFences(L.dev, 1, &A.fence);
    ++g_vk_subs; if (vk_submit_locked(&si, A.fence) != VK_SUCCESS) return 0;
    if (vk_counted_wait(L.dev, 1, &A.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return 0;
    *out_idx = (int) AMX.op[0];
    return 1;
}
int wubu_vk_argmax(const float *x, int n, int *out_idx)
{
    pthread_mutex_lock(&g_vk_lane_mtx);
    const int rc = wubu_vk_argmax_inner(x, n, out_idx);
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}
/* Sampler arena (sampler.comp): temperature weights + min_p mask + sum, one submit. */
static struct {
    VkDescriptorSetLayout dsl; VkDescriptorPool pool; VkDescriptorSet ds;
    VkPipelineLayout pl; VkPipeline pipe;
    VkBuffer xb, wb, sb; VkDeviceMemory xbm, wbm, sbm; float *xp, *wp, *sp;
    int ready, failed;
} SMP;
static int smp_ready(void)
{
    if (SMP.ready) return 1;
    if (SMP.failed) return 0;
    if (!wubu_vk_ds_layout(&SMP.dsl, 3)) { SMP.failed = 1; return 0; }
    if (!wubu_vk_kernel2("shaders/sampler.spv", SMP.dsl, 16, &SMP.pl, &SMP.pipe)) { SMP.failed = 1; return 0; }
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(L.dev, &dpi, NULL, &SMP.pool) != VK_SUCCESS) { SMP.failed = 1; return 0; }
    if (!wubu_vk_ds_make(SMP.pool, SMP.dsl, &SMP.ds)) { SMP.failed = 1; return 0; }
    const VkMemoryPropertyFlags hp = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (!buf_make((VkDeviceSize) WUBU_STAGE_ELEMS * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hp, 1, &SMP.xb, &SMP.xbm, (void **) &SMP.xp) ||
        !buf_make((VkDeviceSize) WUBU_STAGE_ELEMS * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hp, 1, &SMP.wb, &SMP.wbm, (void **) &SMP.wp) ||
        !buf_make(16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hp, 1, &SMP.sb, &SMP.sbm, (void **) &SMP.sp)) { SMP.failed = 1; return 0; }
    { VkBuffer bufs[3] = { SMP.xb, SMP.wb, SMP.sb }; wubu_vk_ds_pool_set(&SMP.pool, SMP.dsl, &SMP.ds, bufs, 3); }
    SMP.ready = 1;
    return 1;
}
static int wubu_vk_sampler_inner(const float *x, int n, float mx, float temp, float minp, float *w_out, float *sum_out)
{
    g_vk_tag = T_SMP;
    if (!wubu_vk_ready() || !act_ready() || !smp_ready()) return 0;
    if (!x || n <= 0 || (size_t) n > (size_t) WUBU_STAGE_ELEMS || !(temp > 0.0f)) return 0;
    memcpy(SMP.xp, x, sizeof(float) * (size_t) n);
    struct { uint32_t n; float mx, invT, minp; } pc = { (uint32_t) n, mx, 1.0f / temp, minp };
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(A.cb, &bi);
    vkCmdBindPipeline(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, SMP.pipe);
    vkCmdBindDescriptorSets(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, SMP.pl, 0, 1, &SMP.ds, 0, NULL);
    vkCmdPushConstants(A.cb, SMP.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
    vkCmdDispatch(A.cb, 1u, 1u, 1u);
    vkEndCommandBuffer(A.cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &A.cb;
    vkResetFences(L.dev, 1, &A.fence);
    ++g_vk_subs; if (vk_submit_locked(&si, A.fence) != VK_SUCCESS) return 0;
    if (vk_counted_wait(L.dev, 1, &A.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return 0;
    memcpy(w_out, SMP.wp, sizeof(float) * (size_t) n);
    *sum_out = SMP.sp[0];
    return 1;
}
int wubu_vk_sampler(const float *x, int n, float mx, float temp, float minp, float *w_out, float *sum_out)
{
    pthread_mutex_lock(&g_vk_lane_mtx);
    const int rc = wubu_vk_sampler_inner(x, n, mx, temp, minp, w_out, sum_out);
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}
/* Top-k sort arena (topk_sort.comp): bitonic descending sort of sampling weights, all stages
 * recorded into ONE command buffer (one submit). Padded to pow2 <= 262144 with -inf keys. */
#define WUBU_TK_ELEMS 262144
static struct {
    VkDescriptorSetLayout dsl; VkDescriptorPool pool; VkDescriptorSet ds;
    VkPipelineLayout pl; VkPipeline pipe;
    VkBuffer kb, ib; VkDeviceMemory kbm, ibm; float *kp; uint32_t *ip;
    int ready, failed;
} TS;
static int ts_ready(void)
{
    if (TS.ready) return 1;
    if (TS.failed) return 0;
    if (!wubu_vk_ds_layout(&TS.dsl, 2)) { TS.failed = 1; return 0; }
    if (!wubu_vk_kernel2("shaders/topk_sort.spv", TS.dsl, 12, &TS.pl, &TS.pipe)) { TS.failed = 1; return 0; }
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(L.dev, &dpi, NULL, &TS.pool) != VK_SUCCESS) { TS.failed = 1; return 0; }
    if (!wubu_vk_ds_make(TS.pool, TS.dsl, &TS.ds)) { TS.failed = 1; return 0; }
    const VkMemoryPropertyFlags hp = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (!buf_make((VkDeviceSize) WUBU_TK_ELEMS * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hp, 1, &TS.kb, &TS.kbm, (void **) &TS.kp) ||
        !buf_make((VkDeviceSize) WUBU_TK_ELEMS * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hp, 1, &TS.ib, &TS.ibm, (void **) &TS.ip)) { TS.failed = 1; return 0; }
    { VkBuffer bufs[2] = { TS.kb, TS.ib }; wubu_vk_ds_pool_set(&TS.pool, TS.dsl, &TS.ds, bufs, 2); }
    TS.ready = 1;
    return 1;
}
static int wubu_vk_topk_sort_inner(const float *w, int n, uint32_t *idx_out)
{
    if (!wubu_vk_ready() || !act_ready() || !ts_ready()) return 0;
    if (!w || n <= 0 || n > WUBU_TK_ELEMS) return 0;
    uint32_t np = 1; while (np < (uint32_t) n) np <<= 1;
    memcpy(TS.kp, w, sizeof(float) * (size_t) n);
    for (uint32_t i = (uint32_t) n; i < np; ++i) TS.kp[i] = -INFINITY;
    for (uint32_t i = 0; i < np; ++i) TS.ip[i] = i;
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(A.cb, &bi);
    vkCmdBindPipeline(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, TS.pipe);
    vkCmdBindDescriptorSets(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, TS.pl, 0, 1, &TS.ds, 0, NULL);
    for (uint32_t k = 2; k <= np; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0; j >>= 1) {
            struct { uint32_t k, j, n; } pc = { k, j, np };
            vkCmdPushConstants(A.cb, TS.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
            vkCmdDispatch(A.cb, (np + 255u) / 256u, 1u, 1u);
            /* stage barrier: SSBO write -> next dispatch read, same submission */
            VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            vkCmdPipelineBarrier(A.cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
        }
    }
    vkEndCommandBuffer(A.cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &A.cb;
    vkResetFences(L.dev, 1, &A.fence);
    ++g_vk_subs; if (vk_submit_locked(&si, A.fence) != VK_SUCCESS) return 0;
    if (vk_counted_wait(L.dev, 1, &A.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return 0;
    memcpy(idx_out, TS.ip, sizeof(uint32_t) * (size_t) n);
    return 1;
}
int wubu_vk_topk_sort(const float *w, int n, uint32_t *idx_out)
{
    pthread_mutex_lock(&g_vk_lane_mtx);
    const int rc = wubu_vk_topk_sort_inner(w, n, idx_out);
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}
/* Ring attention arena (attn_ring.comp) */
static struct {
    VkDescriptorSetLayout dsl; VkDescriptorPool pool; VkDescriptorSet ds;
    VkPipelineLayout pl; VkPipeline pipe;
    VkBuffer qb, kb, vb, bib, sib, ob; VkDeviceMemory qbm, kbm, vbm, bibm, sbm, obm;
    float *qp, *kp, *vp, *bibp, *sibp, *op;
    int ready, failed;
} AR;
static int ar_ready(void)
{
    if (AR.ready) return 1;
    if (AR.failed) return 0;
    if (!wubu_vk_ds_layout(&AR.dsl, 6)) { AR.failed = 1; return 0; }
    if (!wubu_vk_kernel2("shaders/attn_ring.spv", AR.dsl, 36, &AR.pl, &AR.pipe)) { AR.failed = 1; return 0; }
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6 };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(L.dev, &dpi, NULL, &AR.pool) != VK_SUCCESS) { AR.failed = 1; return 0; }
    if (!wubu_vk_ds_make(AR.pool, AR.dsl, &AR.ds)) { AR.failed = 1; return 0; }
    const VkMemoryPropertyFlags hp = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkDeviceSize kv_cap = (VkDeviceSize) WUBU_STAGE_ELEMS * 4;
    if (!buf_make((VkDeviceSize) 64 * 8192 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &AR.qb, &AR.qbm, (void **) &AR.qp) ||
        !buf_make(kv_cap, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &AR.kb, &AR.kbm, (void **) &AR.kp) ||
        !buf_make(kv_cap, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &AR.vb, &AR.vbm, (void **) &AR.vp) ||
        !buf_make((VkDeviceSize) 64 * 4096 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &AR.bib, &AR.bibm, (void **) &AR.bibp) ||
        !buf_make((VkDeviceSize) 64 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &AR.sib, &AR.sbm, (void **) &AR.sibp) ||
        !buf_make((VkDeviceSize) 64 * 8192 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &AR.ob, &AR.obm, (void **) &AR.op)) { AR.failed = 1; return 0; }
    { VkBuffer bufs[6] = { AR.qb, AR.kb, AR.vb, AR.bib, AR.sib, AR.ob }; wubu_vk_ds_pool_set(&AR.pool, AR.dsl, &AR.ds, bufs, 6); }
    AR.ready = 1;
    return 1;
}
static int wubu_vk_attn_ring_inner(const float *q, const float *Kring, const float *Vring, const float *bias, const float *sink,
                                   int nh, int hd, int kdim, int nkey, int kvh_stride, int gp, int jlo, int ext, int cap, float *out)
{
    g_vk_tag = T_ATTN;
    if (!wubu_vk_ready() || !act_ready() || !ar_ready()) return 0;
    if (nh <= 0 || nh > 64 || hd <= 0 || hd > 8192 || kdim <= 0 || kdim > 8192 || nkey <= 0 || nkey > 4096 ||
        kvh_stride <= 0 || ext <= 0 || cap <= 0 || (size_t) cap * (size_t) kdim > (size_t) WUBU_STAGE_ELEMS) return 0;
    memcpy(AR.qp, q, sizeof(float) * (size_t) nh * (size_t) hd);
    memcpy(AR.kp, Kring, sizeof(float) * (size_t) cap * (size_t) kdim);
    memcpy(AR.vp, Vring, sizeof(float) * (size_t) cap * (size_t) kdim);
    memcpy(AR.bibp, bias, sizeof(float) * (size_t) nh * (size_t) ext);
    memcpy(AR.sibp, sink, sizeof(float) * (size_t) nh);
    struct { uint32_t nh, hd, kdim, nkey, kvh_stride, gp, jlo, ext, cap; } pc =
        { (uint32_t) nh, (uint32_t) hd, (uint32_t) kdim, (uint32_t) nkey, (uint32_t) kvh_stride, (uint32_t) gp, (uint32_t) jlo, (uint32_t) ext, (uint32_t) cap };
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(A.cb, &bi);
    vkCmdBindPipeline(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, AR.pipe);
    vkCmdBindDescriptorSets(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, AR.pl, 0, 1, &AR.ds, 0, NULL);
    vkCmdPushConstants(A.cb, AR.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
    vkCmdDispatch(A.cb, (uint32_t) nh, 1u, 1u);
    vkEndCommandBuffer(A.cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &A.cb;
    vkResetFences(L.dev, 1, &A.fence);
    ++g_vk_subs; if (vk_submit_locked(&si, A.fence) != VK_SUCCESS) return 0;
    if (vk_counted_wait(L.dev, 1, &A.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return 0;
    memcpy(out, AR.op, sizeof(float) * (size_t) nh * (size_t) hd);
    return 1;
}
int wubu_vk_attn_ring(const float *q, const float *Kring, const float *Vring, const float *bias, const float *sink,
                      int nh, int hd, int kdim, int nkey, int kvh_stride, int gp, int jlo, int ext, int cap, float *out)
{
    pthread_mutex_lock(&g_vk_lane_mtx);
    const int rc = wubu_vk_attn_ring_inner(q, Kring, Vring, bias, sink, nh, hd, kdim, nkey, kvh_stride, gp, jlo, ext, cap, out);
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}

/* ---- GPU ring shortconv (overhaul slice 4b-1): in2_shortconv over ring rows, current pos only. */
static struct {
    VkDescriptorSetLayout dsl; VkDescriptorPool pool; VkDescriptorSet ds;
    VkPipelineLayout pl; VkPipeline pipe;
    VkBuffer xb, wb, ob; VkDeviceMemory xbm, wbm, obm;
    float *xp, *wp, *op;
    int ready, failed;
} SR;
static int sr_ready(void)
{
    if (SR.ready) return 1;
    if (SR.failed) return 0;
    if (!wubu_vk_ds_layout(&SR.dsl, 3)) { SR.failed = 1; return 0; }
    if (!wubu_vk_kernel2("shaders/shortconv_ring.spv", SR.dsl, 16, &SR.pl, &SR.pipe)) { SR.failed = 1; return 0; }
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = 1; dpi.poolSizeCount = 1; dpi.pPoolSizes = &ps;
    if (vkCreateDescriptorPool(L.dev, &dpi, NULL, &SR.pool) != VK_SUCCESS) { SR.failed = 1; return 0; }
    if (!wubu_vk_ds_make(SR.pool, SR.dsl, &SR.ds)) { SR.failed = 1; return 0; }
    const VkMemoryPropertyFlags hp = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (!buf_make((VkDeviceSize) WUBU_STAGE_ELEMS * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &SR.xb, &SR.xbm, (void **) &SR.xp) ||
        !buf_make((VkDeviceSize) 131072 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &SR.wb, &SR.wbm, (void **) &SR.wp) ||
        !buf_make((VkDeviceSize) 8192 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, hp, 1, &SR.ob, &SR.obm, (void **) &SR.op)) { SR.failed = 1; return 0; }
    { VkBuffer bufs[3] = { SR.xb, SR.wb, SR.ob }; wubu_vk_ds_pool_set(&SR.pool, SR.dsl, &SR.ds, bufs, 3); }
    SR.ready = 1;
    return 1;
}
static int wubu_vk_shortconv_ring_inner(const float *ring, int cap, int gp, int channels, const float *w, int k, float *out)
{
    if (!wubu_vk_ready() || !act_ready() || !sr_ready()) return 0;
    if (cap <= 0 || gp < 0 || channels <= 0 || channels > 8192 || k <= 0 || k > 16 ||
        (size_t) cap * (size_t) channels > (size_t) WUBU_STAGE_ELEMS || (size_t) channels * (size_t) k > (size_t) 131072) return 0;
    memcpy(SR.xp, ring, sizeof(float) * (size_t) cap * (size_t) channels);
    memcpy(SR.wp, w, sizeof(float) * (size_t) channels * (size_t) k);
    struct { uint32_t channels, k, gp, cap; } pc = { (uint32_t) channels, (uint32_t) k, (uint32_t) gp, (uint32_t) cap };
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(A.cb, &bi);
    vkCmdBindPipeline(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, SR.pipe);
    vkCmdBindDescriptorSets(A.cb, VK_PIPELINE_BIND_POINT_COMPUTE, SR.pl, 0, 1, &SR.ds, 0, NULL);
    vkCmdPushConstants(A.cb, SR.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
    vkCmdDispatch(A.cb, (uint32_t) ((channels + 255) / 256), 1u, 1u);
    vkEndCommandBuffer(A.cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &A.cb;
    vkResetFences(L.dev, 1, &A.fence);
    ++g_vk_subs; if (vk_submit_locked(&si, A.fence) != VK_SUCCESS) return 0;
    if (vk_counted_wait(L.dev, 1, &A.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return 0;
    memcpy(out, SR.op, sizeof(float) * (size_t) channels);
    return 1;
}
int wubu_vk_shortconv_ring(const float *ring, int cap, int gp, int channels, const float *w, int k, float *out)
{
    pthread_mutex_lock(&g_vk_lane_mtx);
    const int rc = wubu_vk_shortconv_ring_inner(ring, cap, gp, channels, w, k, out);
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}

static int graph_pin(vk_graph_t *g, entry *e);
/* Record the full sliding-attention decode chain for one position gp:
 * rmsnorm -> sumx -> wq -> l2clip(q) -> wk -> kraw[slot] -> shortconv_ring -> l2clip(k)
 * -> wv -> vraw[slot] -> shortconv_ring -> rmsnorm-unweighted(v) -> attn_ring -> sumx -> wo.
 * Ring contents before slot are whatever the caller uploaded at record time (gate-grade:
 * engine slice appends by replaying with gp advancing via re-record per slot phase). */
typedef struct { VkDescriptorSetLayout dsl; VkPipelineLayout pl; VkPipeline pipe; int ready, failed; } dgp_kernel_t;
static dgp_kernel_t SRD, ARD, BTD, LCDK, RNDK, REL; /* slice 7g-b device-gp kernels (defs below); REL = relbias (2026-12-09) */
static int srd_ready(void); static int ard_ready(void);
static int btd_ready(void); static int lcdk_ready(void); static int rndk_ready(void); static int rel_ready(void);
static int graph_attn2_body(vk_graph_t *g, int64_t tid_q, const void *rows_q, int ty_q,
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
static struct {
    VkDescriptorSetLayout dsl; VkDescriptorPool pool; VkDescriptorSet ds;
    VkPipelineLayout pl; VkPipeline pipe;
    VkBuffer hb, mb, db, fb, gb, ob; VkDeviceMemory hbm, mbm, dbm, fbm, gbm, obm;
    float *hp, *mp, *dp, *fp, *gp_, *op;
    int ready, failed;
    /* Banked resident matrices: one exact-size triple per (down,forget,msgp) key -- the engine cycles all
     * 48 layer visits per token, so per-call re-upload (~4.7MB) was the msggate tax. Spill = legacy buffers. */
    struct { const float *dk, *fk, *gk; int d, rank; uint32_t fpk;
             VkBuffer db, fb, gb; VkDeviceMemory dbm, fbm, gbm; float *dp, *fp, *gp_;
             VkDescriptorSet ds; } banks[48];
    int nbank;
} MG;
static int mg_ready(void)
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
static int wubu_vk_msggate_inner(const float *h, const float *message, const float *down, const float *forget,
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
    for (int i = 0; i < MG.nbank; ++i) { const typeof(MG.banks[0]) *B = &MG.banks[i];
        if (B->dk == down && B->fk == forget && B->gk == msgp && B->d == d && B->rank == rank && B->fpk == fp_) { bslot = i; break; } }
    if (bslot < 0 && MG.nbank < 48) {
        const VkMemoryPropertyFlags hp = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        typeof(MG.banks[0]) *B = &MG.banks[MG.nbank];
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
static int mx_ready(void)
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
static int wubu_vk_mixattn_inner(const float *streams_nr, const float *queries, int n, int nq, int d, float *out)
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
static int graph_rec_ds(vk_graph_t *g, VkDescriptorSetLayout dsl, VkDescriptorSet *ds)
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
static int mgw_ready(void)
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
static int rtr_ready(void)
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
static int msc_ready(void)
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
static VkPipeline pipe_guact3(void) {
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
static VkPipeline pipe_guact2(void) {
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
static int graph_pin(vk_graph_t *g, entry *e)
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
static int q20pack_ready(void) {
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
static int dn_arena_ready(void) {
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
static int ea_ready(void)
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
static int wubu_vk_escadd_inner(const float *dn, const float *w, float dsc, int n_exps, int d, float *out)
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
static int elem3_init(elem3_t *E, const char *spv)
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
static int elem3_run(elem3_t *E, const float *a, const float *b, int n, float *out)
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
static int elem3_rec(elem3_t *E, vk_graph_t *g, uint64_t ab_, uint64_t bb_, uint64_t ob_, int n)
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
static int srd_ready(void)
{
    if (SRD.ready) return 1;
    if (SRD.failed) return 0;
    if (!wubu_vk_ds_layout(&SRD.dsl, 4)) { SRD.failed = 1; return 0; }
    if (!wubu_vk_kernel2("shaders/shortconv_ring_dgp.spv", SRD.dsl, 16, &SRD.pl, &SRD.pipe)) { SRD.failed = 1; return 0; }
    SRD.ready = 1; return 1;
}
static int ard_ready(void)
{
    if (ARD.ready) return 1;
    if (ARD.failed) return 0;
    if (!wubu_vk_ds_layout(&ARD.dsl, 7)) { ARD.failed = 1; return 0; } if (!wubu_vk_kernel2("shaders/attn_ring_dgp.spv", ARD.dsl, 24, &ARD.pl, &ARD.pipe)) { ARD.failed = 1; return 0; }
    ARD.ready = 1; return 1;
}
static int btd_ready(void)
{
    if (BTD.ready) return 1;
    if (BTD.failed) return 0;
    if (!wubu_vk_ds_layout(&BTD.dsl, 6)) { BTD.failed = 1; return 0; }
    if (!wubu_vk_kernel2("shaders/q8_gemm_dgp.spv", BTD.dsl, 20, &BTD.pl, &BTD.pipe)) { BTD.failed = 1; return 0; }
    BTD.ready = 1; return 1;
}
static int lcdk_ready(void)
{
    if (LCDK.ready) return 1;
    if (LCDK.failed) return 0;
    if (!wubu_vk_ds_layout(&LCDK.dsl, 3)) { LCDK.failed = 1; return 0; }
    if (!wubu_vk_kernel2("shaders/l2clip_dgp.spv", LCDK.dsl, 32, &LCDK.pl, &LCDK.pipe)) { LCDK.failed = 1; return 0; }
    LCDK.ready = 1; return 1;
}
static int rel_ready(void) /* relbias.comp: bias[h][d] = rs[h].P[d] (2026-12-09) */
{
    if (REL.ready) return 1;
    if (REL.failed) return 0;
    if (!wubu_vk_ds_layout(&REL.dsl, 3)) { REL.failed = 1; return 0; }
    if (!wubu_vk_kernel2("shaders/relbias.spv", REL.dsl, 12, &REL.pl, &REL.pipe)) { REL.failed = 1; return 0; }
    REL.ready = 1; return 1;
}
static dgp_kernel_t COPYK; /* slice 7g-d: device-gp copy (3 bindings) */
static int copyk_ready(void)
{
    if (COPYK.ready) return 1;
    if (COPYK.failed) return 0;
    if (!wubu_vk_ds_layout(&COPYK.dsl, 3)) { COPYK.failed = 1; return 0; }
    if (!wubu_vk_kernel2("shaders/copy_dgp.spv", COPYK.dsl, 8, &COPYK.pl, &COPYK.pipe)) { COPYK.failed = 1; return 0; }
    COPYK.ready = 1; return 1;
}
static int rndk_ready(void)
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

static int wubu_vk_act_inner(const float *gu, const float *sc, int n, int n_exps, int stride, float *out);
int wubu_vk_act(const float *gu, const float *sc, int n, int n_exps, int stride, float *out)
{
    g_vk_tag = T_ACT;
    /* A.cb/A.fence/A.* are recorded here AND by wubu_vk_moe_chain: serialize every record+submit+wait. */
    pthread_mutex_lock(&g_vk_lane_mtx);
    const int rc = wubu_vk_act_inner(gu, sc, n, n_exps, stride, out);
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}
static int wubu_vk_act_inner(const float *gu, const float *sc, int n, int n_exps, int stride, float *out)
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
static void write_set_q_ctx(VkDescriptorSet ds, VkBuffer w, VkBuffer ws, const iq_ctx_t *cx,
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
static int chain_ts_on(void) { static int on = -1; if (on < 0) on = getenv("IN2_CHAIN_TS") ? 1 : 0; return on; }
static VkQueryPool chain_ts_pool(iq_ctx_t *cx) {
    if (!cx->tsq && chain_ts_on()) {
        VkQueryPoolCreateInfo q = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
        q.queryType = VK_QUERY_TYPE_TIMESTAMP; q.queryCount = 4;
        if (vkCreateQueryPool(L.dev, &q, NULL, &cx->tsq) != VK_SUCCESS) cx->tsq = VK_NULL_HANDLE;
    }
    return cx->tsq;
}
static void chain_ts_write(VkCommandBuffer cb, iq_ctx_t *cx, uint32_t qi, VkPipelineStageFlagBits st) {
    if (!chain_ts_on()) return;
    VkQueryPool qp = chain_ts_pool(cx);
    if (qp) vkCmdWriteTimestamp(cb, st, qp, qi);
}
static VkDescriptorSet iq_ctx_qds(iq_ctx_t *cx, const entry *e) {
    for (int i = 0; i < cx->nqsets; ++i) if (cx->qsets[i].id == e->id && cx->qsets[i].gen == e->gen) return cx->qsets[i].ds;
    if (cx->nqsets >= 64) return VK_NULL_HANDLE;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dsa = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    dsa.descriptorPool = cx->dpool; dsa.descriptorSetCount = 1; dsa.pSetLayouts = &L.dslg;
    if (vkAllocateDescriptorSets(L.dev, &dsa, &ds) != VK_SUCCESS) return VK_NULL_HANDLE;
    write_set_q_ctx(ds, e->w, e->ws, cx, 0, 0);
    cx->qsets[cx->nqsets].id = e->id;
    cx->qsets[cx->nqsets].ds = ds;
    cx->qsets[cx->nqsets].gen = e->gen;
    cx->nqsets++;
    return ds;
}

/* Chain-only ctx buffers + act set, allocated lazily (first chain visit on this thread).
 * act_ds comes from the ctx pool: iq_ctx_ds's reset clears it (see there). */
static int iq_ctx_chain_ensure(iq_ctx_t *cx) {
    pthread_mutex_lock(&g_ctx_init_mtx);
    if (!cx->gu_stage) {
        if (!buf_make((VkDeviceSize) VK_LANE_MAX_EXPS * 2 * VK_LANE_MAX_IN * 4,
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &cx->gu_stage, &cx->gusm, NULL)) { pthread_mutex_unlock(&g_ctx_init_mtx); return 0; }
        if (!buf_make((VkDeviceSize) VK_LANE_MAX_EXPS * VK_LANE_MAX_IN * 4,
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &cx->dxq, &cx->dxqm, NULL)) { pthread_mutex_unlock(&g_ctx_init_mtx); return 0; }
        if (!buf_make((VkDeviceSize) VK_LANE_MAX_EXPS * sizeof(uint32_t),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      1, &cx->expo_dn, &cx->expo_dnm, (void **) &cx->expo_dn_map)) { pthread_mutex_unlock(&g_ctx_init_mtx); return 0; }
        /* device gather buffers sized by need at first use (packed row bytes are type-dependent) */
    }
    if (cx->act_ds == VK_NULL_HANDLE) {
        VkDescriptorSetAllocateInfo dsa = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        dsa.descriptorPool = cx->dpool; dsa.descriptorSetCount = 1; dsa.pSetLayouts = &A.dsl;
        if (vkAllocateDescriptorSets(L.dev, &dsa, &cx->act_ds) != VK_SUCCESS) { pthread_mutex_unlock(&g_ctx_init_mtx); return 0; }
        VkDescriptorBufferInfo dbi[3] = {
            { cx->gu_stage, 0, VK_WHOLE_SIZE }, { cx->dacts, 0, VK_WHOLE_SIZE }, { cx->dxq, 0, VK_WHOLE_SIZE }
        };
        VkWriteDescriptorSet wr[3];
        memset(wr, 0, sizeof wr);
        for (int i = 0; i < 3; ++i) {
            wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            wr[i].dstSet = cx->act_ds; wr[i].dstBinding = (uint32_t) i; wr[i].descriptorCount = 1;
            wr[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; wr[i].pBufferInfo = &dbi[i];
        }
        vkUpdateDescriptorSets(L.dev, 3, wr, 0, NULL);
    }
    pthread_mutex_unlock(&g_ctx_init_mtx);
    return 1;
}

int wubu_vk_moe_chain(int64_t gu_id, const void *gu_rows, int ty, int gu_rows_total, int n_in,
                      const int *idx, int n_exps, int n_out, const float *x,
                      const float *act_scale, int n_act, int act_stride,
                      int dn_ty, int64_t dn_id, const void *dn_rows, int dn_rows_total, int dn_out, float *y_out)
{
    g_vk_tag = T_IQ;
    const double _mt2_t0 = vk_now(); double _mt2_tsub = 0.0; /* MOETIME2 split */
    if (!wubu_vk_ready()) return -1;
    { pthread_mutex_lock(&g_vk_lane_mtx); const int _ar = act_ready(); pthread_mutex_unlock(&g_vk_lane_mtx);
      if (!_ar) return -1; }   /* A.scp/A.gu exist before the staging memcpy below; init under the lane lock */
    if (!getenv("IN2_VK_EXPS")) return -2;
    /* DECLINED by default (measured 2026-12-07): ctx-native body below engages cleanly (no wedge,
     * no lane mutex) but measured 0.50 tok/s with ~1% logit drift -- the down tensor's
     * synchronous upload at visit start serialized. Revival attempt: dn prefetch on the worker
     * (below) removes that serialization; IN2_MOE_CHAIN_FORCE engages for measurement. */
    if (getenv("IN2_NO_MOE_CHAIN_FORCE")) return -14;   /* default engaged (cpu-stinky crash order): one submission per visit */
    /* CTX-NATIVE chain (2026-12-07): gate_up records DEFERRED on this thread's iq_ctx,
     * then act + down append on the SAME command buffer -- one submission, no lane mutex,
     * no host round-trip between legs. Replaces the bolt-on (collect to the host mirror +
     * shared A.cb leg under g_vk_lane_mtx) that serialized every visit (0.40 tok/s, wrong
     * tokens measured). Decline codes preserved from the bolt-on contract. */
    if (n_exps <= 0 || n_exps > VK_LANE_MAX_EXPS) return -3;
    if (n_act <= 0 || n_act > VK_LANE_MAX_IN || (n_act % 64) || act_stride < 2 * n_act) return -4;
    if ((size_t) n_exps * (size_t) n_out > (size_t) VK_LANE_MAX_ROWS) return -5;
    if (dn_out <= 0 || (size_t) n_exps * (size_t) dn_out > (size_t) VK_LANE_MAX_ROWS) return -6;
    iq_ctx_t *cx = iq_ctx_get();
    if (!cx) return -16;
    if (cx->pending) return -7;      /* another visit on this thread is still owed a wait */
    if (!iq_ctx_chain_ensure(cx)) return -17;
    /* SPLIT-SUBMIT chain (IN2_CHAIN_SPLIT): GU leg submits while async dn-slab
     * staging (worker pack) overlaps its GPU execution; dn pin waits move after
     * the GU submit. Strata doorbell shape at chain granularity. */
    int split = 0;
    if (getenv("IN2_CHAIN_SPLIT") && ty == GGML_TYPE_IQ1_S && !getenv("IN2_NO_CHAIN_GUACT")) {
        if (!cx->cb_dn) {
            VkCommandBufferAllocateInfo cai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
            cai.commandPool = cx->pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
            if (vkAllocateCommandBuffers(L.dev, &cai, &cx->cb_dn) != VK_SUCCESS) cx->cb_dn = VK_NULL_HANDLE;
            VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
            if (!cx->fence2 && vkCreateFence(L.dev, &fci, NULL, &cx->fence2) != VK_SUCCESS) cx->fence2 = VK_NULL_HANDLE;
        }
        split = (cx->cb_dn != VK_NULL_HANDLE && cx->fence2 != VK_NULL_HANDLE);
    }
    /* TILED dn, per-expert slab residency: one hive entry per (down tensor, expert), keyed by the
     * slab's file offset; uploaded only on miss (hot experts recur across tokens and stay resident).
     * Dispatch is per-expert on this CB (one submission) with descriptor-offset dxq/out rows.
     * Whole-tensor dn residency was the budget blowup: default mode never uploads ty42/40 dn at
     * all (CPU down), so chain-unique dn tensors (3.6GB) cycled the 7473MB budget (805 packs/8tok). */
    const size_t rb_dn = (size_t) gguf_raw_size(dn_ty, n_act);
    const int64_t slab_bytes = (int64_t) dn_out * (int64_t) rb_dn;
    entry *eds[VK_LANE_MAX_EXPS]; int ned = 0;
    VkDescriptorSet qds_arr[VK_LANE_MAX_EXPS];
    for (int i = 0; i < VK_LANE_MAX_EXPS; ++i) qds_arr[i] = VK_NULL_HANDLE;
    /* Async gather-pack promise: reserve this visit's gate_up slabs BEFORE the dn pin loop so
     * first-touch packs overlap preA host work (2026-12-09). Opt-in IN2_GATHER_ASYNC_PACK. */
    if (getenv("IN2_GATHER_ASYNC_PACK") && !getenv("IN2_NO_GATHER") && !(ty == 19 && !getenv("IN2_NO_CHAIN_GUACT")) &&
        n_out > 0 && gu_rows_total > n_out && (gu_rows_total % n_out) == 0 && iq_slot(ty) >= 0) {
        const size_t slab_raw_g = (size_t) n_out * (size_t) gguf_raw_size(ty, n_in);
        for (int k = 0; k < n_exps; ++k) {
            if (idx[k] < 0 || idx[k] >= gu_rows_total / n_out) continue;
            iq_gather_promise(gu_id + (int64_t) (1LL << 40) + (int64_t) idx[k] * (int64_t) (slab_raw_g >> 6),
                              (const unsigned char *) gu_rows + (size_t) idx[k] * slab_raw_g, ty, n_out, n_in);
        }
    }
    if (split) for (int k = 0; k < n_exps; ++k) {
        if (idx[k] < 0 || idx[k] >= dn_rows_total / dn_out) continue;
        iq_gather_promise(dn_id + (int64_t) idx[k] * slab_bytes,
                          (const unsigned char *) dn_rows + (size_t) idx[k] * (size_t) slab_bytes, dn_ty, dn_out, n_act);
    }
    int dn_bad = 0;
    if (!split) for (int i = 0; i < n_exps && !dn_bad; ++i) {
        if (idx[i] < 0 || idx[i] >= dn_rows_total / dn_out) { dn_bad = -8; break; }
        const int64_t sid = dn_id + (int64_t) idx[i] * slab_bytes;
        entry *se = cache_get_pinned(sid);
        const int was_pinned = (se != NULL);
        if (!se) se = cache_upload_iq(sid, (const unsigned char *) dn_rows + (size_t) idx[i] * (size_t) slab_bytes, dn_ty, dn_out, n_act);
        if (!se || se->ty != dn_ty || se->n_in != n_act || se->n_rows != dn_out) { dn_bad = -10; break; }
        if (!was_pinned) entry_pin(se);
        eds[ned++] = se;
    }
    VkPipeline dnp = (dn_bad || split) ? VK_NULL_HANDLE : pipe_for(iq_slot_m(dn_ty));
    if (!split && !dn_bad && dnp == VK_NULL_HANDLE) dn_bad = -11;
    /* Gathered dispatch (IN2_CHAIN_GATHERDISP): device-copy resident slabs into one visit buffer
     * and dispatch ONCE (vs per-expert dispatches). Packed row sizes follow the upload packing. */
    const int dn_slot = split ? -1 : iq_slot(dn_ty);
    const int dn_dstride = (dn_ty == 17) ? 3 : (dn_ty == 40 ? 4 : (dn_ty == 23 ? 8 : 1));
    const size_t slab_w = (size_t) dn_out * (size_t) (n_act / IQ_ELEMS(dn_slot)) * (size_t) IQ_WORDS(dn_slot) * 4u;
    const size_t slab_s = (size_t) dn_out * (size_t) (n_act / IQ_ELEMS(dn_slot)) * (size_t) dn_dstride * 4u;
    int use_gather = 0;
    if (!dn_bad && getenv("IN2_CHAIN_GATHERDISP") && dn_slot >= 0) {   /* default OFF (2026-12-09): measured slower, exec +12% */
        const size_t need_w = slab_w * (size_t) ned, need_s = slab_s * (size_t) ned;
        if (need_w > cx->dng_cap) {
            if (cx->dng_w) { vkDestroyBuffer(L.dev, cx->dng_w, NULL); vkFreeMemory(L.dev, cx->dng_wm, NULL); cx->dng_w = VK_NULL_HANDLE; }
            if (cx->dng_ws) { vkDestroyBuffer(L.dev, cx->dng_ws, NULL); vkFreeMemory(L.dev, cx->dng_wsm, NULL); cx->dng_ws = VK_NULL_HANDLE; }
            if (buf_make(need_w, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &cx->dng_w, &cx->dng_wm, NULL) &&
                buf_make(need_s, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &cx->dng_ws, &cx->dng_wsm, NULL)) {
                cx->dng_cap = need_w;   /* capacity tracked on the words buffer (scales sized alongside) */
                use_gather = 1;
            }
        } else use_gather = cx->dng_w != VK_NULL_HANDLE;
    }
    for (int i = 0; i < ned && !dn_bad; ++i) {
        if (use_gather && i > 0) break;   /* gathered: one set over the visit buffer */
        /* Persistent per-slot sets (2026-12-09): was vkAllocate+write+free x8 per visit (~29K pairs/64tok).
         * Keyed by (entry id+gen+buffer, gather mode); rewritten only on key change. Safe: visits are
         * synchronous per thread (cx->pending gate + fence wait), so no in-flight CB reads a stale set. */
        VkBuffer kw = use_gather ? cx->dng_w : eds[i]->w;
        const int64_t kid = use_gather ? -1 : eds[i]->id;
        const uint64_t kgen = use_gather ? 0 : eds[i]->gen;
        if (cx->qds_slot[i] == VK_NULL_HANDLE || cx->qds_slot_id[i] != kid || cx->qds_slot_gen[i] != kgen ||
            cx->qds_slot_w[i] != kw || cx->qds_slot_gather[i] != use_gather) {
            if (cx->qds_slot[i] == VK_NULL_HANDLE) {
                VkDescriptorSetAllocateInfo dsa = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
                dsa.descriptorPool = cx->dpool; dsa.descriptorSetCount = 1; dsa.pSetLayouts = &L.dslg;
                if (vkAllocateDescriptorSets(L.dev, &dsa, &cx->qds_slot[i]) != VK_SUCCESS) { dn_bad = -11; break; }
            }
            if (use_gather) write_set_q_ctx(cx->qds_slot[i], cx->dng_w, cx->dng_ws, cx, 0, 0);
            else write_set_q_ctx(cx->qds_slot[i], eds[i]->w, eds[i]->ws, cx,
                            (VkDeviceSize) i * (VkDeviceSize) n_act * 4u,
                            (VkDeviceSize) i * (VkDeviceSize) dn_out * 4u);
            cx->qds_slot_id[i] = kid; cx->qds_slot_gen[i] = kgen; cx->qds_slot_w[i] = kw; cx->qds_slot_gather[i] = use_gather;
        }
        qds_arr[i] = cx->qds_slot[i];
    }
    if (use_gather) for (int i = 0; i < ned; ++i) cx->expo_dn_map[i] = (uint32_t) (i * dn_out);
    if (dn_bad) {
        for (int i = 0; i < ned; ++i) { entry_unpin(eds[i]); /* qds persistent: no free */ }
        return dn_bad;
    }
    cx->expo_dn_map[0] = 0;   /* per-expert dispatch: entry 0 rows start at slab base */
    memcpy(cx->acts_map, act_scale, sizeof(float) * (size_t) n_exps);
    t_iq_hold = 1;
    const double _mt2_tA = vk_now();
    /* Fused GU+swiglu (IN2_CHAIN_GUACT, IQ1_S): one dispatch replaces gate_up-deferred + copies + act.
     * Records on cx->cb, writes cx->dxq directly; the down leg below is shared. */
    extern long g_mt2_guact_n, g_mt2_def_n;
    { extern long g_mt2_ty_n[8]; ++g_mt2_ty_n[ty == 17 ? 0 : ty == 19 ? 1 : ty == 22 ? 2 : 3]; }
    const int use_guact = !getenv("IN2_NO_CHAIN_GUACT") && ty == GGML_TYPE_IQ1_S;   /* IQ1_S only: ty16/17 whole tensors thrash pool2 (1292 uploads/43.5s measured) -- gather slabs win there */
    VkDescriptorSet gds_keep = VK_NULL_HANDLE;
    VkCommandBuffer cb = cx->cb;
    if (use_guact) { ++g_mt2_guact_n;
        entry *ge = cache_get_pinned(gu_id);
        if (!ge) { extern long g_gu_up_n; extern double g_gu_up_s; const double _gu0 = vk_now(); ++g_gu_up_n; ge = cache_upload_iq(gu_id, gu_rows, ty, gu_rows_total, n_in); g_gu_up_s += vk_now() - _gu0; if (!ge) { for (int i = 0; i < ned; ++i) { entry_unpin(eds[i]); /* qds persistent: no free */ } t_iq_hold = 0; return -9; } entry_pin(ge); }
        else if (ge->ty != ty || ge->n_in != n_in || ge->n_rows != gu_rows_total) { entry_unpin(ge); for (int i = 0; i < ned; ++i) { entry_unpin(eds[i]); /* qds persistent: no free */ } t_iq_hold = 0; return -9; }
        cx->pinned = ge;
        VkPipeline gp = pipe_guact();
        if (gp == VK_NULL_HANDLE) { entry_unpin(ge); cx->pinned = NULL; for (int i = 0; i < ned; ++i) { entry_unpin(eds[i]); /* qds persistent: no free */ } t_iq_hold = 0; return -9; }
        const double _mt2_g1 = vk_now(); /* GU pin done */
        memcpy(cx->act_map, x, (size_t) n_in * sizeof(float));   /* F32 activation, one position (chain is decode) */
        for (int k = 0; k < n_exps; ++k) cx->expo_map[k] = (uint32_t) ((size_t) idx[k] * (size_t) n_out);
        VkDescriptorSet gds = VK_NULL_HANDLE;
        {   VkDescriptorSetAllocateInfo dsa = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
            dsa.descriptorPool = cx->dpool; dsa.descriptorSetCount = 1; dsa.pSetLayouts = &L.dslg;
            if (vkAllocateDescriptorSets(L.dev, &dsa, &gds) != VK_SUCCESS) gds = VK_NULL_HANDLE; }
        if (gds == VK_NULL_HANDLE) { entry_unpin(ge); cx->pinned = NULL; for (int i = 0; i < ned; ++i) { entry_unpin(eds[i]); /* qds persistent: no free */ } t_iq_hold = 0; return -9; }
        write_set_guact_ctx(gds, ge->w, ge->ws, cx);
        const double _mt2_g2 = vk_now(); /* GU ds done */
        vkResetCommandBuffer(cb, 0);
        VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        vkBeginCommandBuffer(cb, &bi);
        if (chain_ts_on()) { VkQueryPool _qp = chain_ts_pool(cx); if (_qp) { vkCmdResetQueryPool(cb, _qp, 0, 4); vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, _qp, 0); } } /* CHAIN_TS q0 */
        VkBufferCopy ca = { 0, 0, (VkDeviceSize) n_in * 4u };
        VkBufferCopy cs = { 0, 0, (VkDeviceSize) n_exps * 4u };
        vkCmdCopyBuffer(cb, cx->act, cx->dact, 1, &ca);
        vkCmdCopyBuffer(cb, cx->acts, cx->dacts, 1, &cs);
        if (use_gather) for (int i = 0; i < ned; ++i) {
            VkBufferCopy cw = { 0, (VkDeviceSize) i * slab_w, (VkDeviceSize) slab_w };
            VkBufferCopy cs2 = { 0, (VkDeviceSize) i * slab_s, (VkDeviceSize) slab_s };
            vkCmdCopyBuffer(cb, eds[i]->w, cx->dng_w, 1, &cw);
            vkCmdCopyBuffer(cb, eds[i]->ws, cx->dng_ws, 1, &cs2);
        }
        VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
        struct { uint32_t n_out, nblk, n_exps_, n_pos, astride, dff, ystride; } gpc = {
            (uint32_t) n_out, (uint32_t) (n_in / 256), (uint32_t) n_exps, 1u,
            (uint32_t) n_in, (uint32_t) n_act, (uint32_t) (n_exps * n_act) };
        const uint32_t gper = (uint32_t) ((n_act + IQ_ROWS_WG(iq_slot(ty)) - 1) / IQ_ROWS_WG(iq_slot(ty)));
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, gp);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl_guact, 0, 1, &gds, 0, NULL);
        vkCmdPushConstants(cb, g_pl_guact, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof gpc, &gpc);
        vkCmdDispatch(cb, (uint32_t) n_exps * gper, 1, 1);
        VkMemoryBarrier mb2 = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        mb2.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb2, 0, NULL, 0, NULL);
        { extern double g_mt2_gPin, g_mt2_gDs, g_mt2_gRec; const double _gn = vk_now(); g_mt2_gPin += _mt2_g1 - _mt2_tA; g_mt2_gDs += _mt2_g2 - _mt2_g1; g_mt2_gRec += _gn - _mt2_g2; }
        gds_keep = gds;   /* freed after the fence wait (success tail / submit-fail paths) */
    } else { ++g_mt2_def_n; if (!iq_begin_inner(gu_id, gu_rows, ty, gu_rows_total, n_in, idx, NULL, n_exps, 1, n_out, x, 1)) {
        for (int i = 0; i < ned; ++i) { entry_unpin(eds[i]); /* qds persistent: no free */ }
        t_iq_hold = 0; return -9;
    } }
        if (!use_guact) chain_ts_write(cb, cx, 0, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT); /* CHAIN_TS q0 (deferred: copies+act start) */
    if (!use_guact) {
    VkCommandBuffer cb = cx->cb;   /* begun by the deferred begin; still open */
    {   /* gate_up wrote cx->out: barrier, then stage scales + copy out -> gu_stage for the act */
        VkMemoryBarrier mb0 = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        mb0.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb0.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb0, 0, NULL, 0, NULL);
        VkBufferCopy cs = { 0, 0, (VkDeviceSize) n_exps * 4u };
        vkCmdCopyBuffer(cb, cx->acts, cx->dacts, 1, &cs);
        VkBufferCopy cg = { 0, 0, (VkDeviceSize) n_exps * (VkDeviceSize) act_stride * 4u };
        vkCmdCopyBuffer(cb, cx->out, cx->gu_stage, 1, &cg);
        if (use_gather) for (int i = 0; i < ned; ++i) {   /* resident slabs -> visit buffer (packed slices) */
            VkBufferCopy cw = { 0, (VkDeviceSize) i * slab_w, (VkDeviceSize) slab_w };
            VkBufferCopy cs2 = { 0, (VkDeviceSize) i * slab_s, (VkDeviceSize) slab_s };
            vkCmdCopyBuffer(cb, eds[i]->w, cx->dng_w, 1, &cw);
            vkCmdCopyBuffer(cb, eds[i]->ws, cx->dng_ws, 1, &cs2);
        }
        VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    }
    {   struct { uint32_t n, n_exps, stride; } pc = { (uint32_t) n_act, (uint32_t) n_exps, (uint32_t) act_stride };
        const uint32_t tot = (uint32_t) n_act * (uint32_t) n_exps;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, A.pipe);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, A.pl, 0, 1, &cx->act_ds, 0, NULL);
        vkCmdPushConstants(cb, A.pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t) sizeof pc, &pc);
        vkCmdDispatch(cb, (tot + WUBU_VK_WG_X - 1u) / WUBU_VK_WG_X, 1u, 1u);
        VkMemoryBarrier mb = { VK_STRUCTURE_TYPE_MEMORY_BARRIER };
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL); }
    }   /* !use_guact: deferred gate_up + copies + act leg */
    chain_ts_write(cb, cx, 1, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT); /* CHAIN_TS q1: gu+act done */
    if (split) {  /* GU leg executes while dn staging finishes (worker pack in flight) */
        vkEndCommandBuffer(cb);
        VkSubmitInfo gsi = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
        gsi.commandBufferCount = 1; gsi.pCommandBuffers = &cb;
        vkResetFences(L.dev, 1, &cx->fence);
        ++g_vk_subs;
        up_flush();
        if (vk_submit_locked(&gsi, cx->fence) != VK_SUCCESS) { if (gds_keep) vkFreeDescriptorSets(L.dev, cx->dpool, 1, &gds_keep); entry_unpin(cx->pinned); cx->pinned = NULL; for (int k = 0; k < cx->gat_n; ++k) entry_unpin(cx->gat[k]); cx->gat_n = 0; cx->pending = 0; t_iq_hold = 0; return -12; }
    for (int i = 0; i < n_exps && !dn_bad; ++i) {
        const int64_t sid = dn_id + (int64_t) idx[i] * slab_bytes;
        entry *se = cache_get_pinned(sid);
        const int was_pinned = (se != NULL);
        if (!se) se = cache_upload_iq(sid, (const unsigned char *) dn_rows + (size_t) idx[i] * (size_t) slab_bytes, dn_ty, dn_out, n_act);
        if (!se || se->ty != dn_ty || se->n_in != n_act || se->n_rows != dn_out) { dn_bad = -10; break; }
        if (!was_pinned) entry_pin(se);
        eds[ned++] = se;
    }
    dnp = dn_bad ? VK_NULL_HANDLE : pipe_for(iq_slot_m(dn_ty));
    if (!dn_bad && dnp == VK_NULL_HANDLE) dn_bad = -11;
    for (int i = 0; i < ned && !dn_bad; ++i) {
        if (use_gather && i > 0) break;   /* gathered: one set over the visit buffer */
        /* Persistent per-slot sets (2026-12-09): was vkAllocate+write+free x8 per visit (~29K pairs/64tok).
         * Keyed by (entry id+gen+buffer, gather mode); rewritten only on key change. Safe: visits are
         * synchronous per thread (cx->pending gate + fence wait), so no in-flight CB reads a stale set. */
        VkBuffer kw = use_gather ? cx->dng_w : eds[i]->w;
        const int64_t kid = use_gather ? -1 : eds[i]->id;
        const uint64_t kgen = use_gather ? 0 : eds[i]->gen;
        if (cx->qds_slot[i] == VK_NULL_HANDLE || cx->qds_slot_id[i] != kid || cx->qds_slot_gen[i] != kgen ||
            cx->qds_slot_w[i] != kw || cx->qds_slot_gather[i] != use_gather) {
            if (cx->qds_slot[i] == VK_NULL_HANDLE) {
                VkDescriptorSetAllocateInfo dsa = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
                dsa.descriptorPool = cx->dpool; dsa.descriptorSetCount = 1; dsa.pSetLayouts = &L.dslg;
                if (vkAllocateDescriptorSets(L.dev, &dsa, &cx->qds_slot[i]) != VK_SUCCESS) { dn_bad = -11; break; }
            }
            if (use_gather) write_set_q_ctx(cx->qds_slot[i], cx->dng_w, cx->dng_ws, cx, 0, 0);
            else write_set_q_ctx(cx->qds_slot[i], eds[i]->w, eds[i]->ws, cx,
                            (VkDeviceSize) i * (VkDeviceSize) n_act * 4u,
                            (VkDeviceSize) i * (VkDeviceSize) dn_out * 4u);
            cx->qds_slot_id[i] = kid; cx->qds_slot_gen[i] = kgen; cx->qds_slot_w[i] = kw; cx->qds_slot_gather[i] = use_gather;
        }
        qds_arr[i] = cx->qds_slot[i];
    }
    if (use_gather) for (int i = 0; i < ned; ++i) cx->expo_dn_map[i] = (uint32_t) (i * dn_out);
    if (dn_bad) {  /* GU leg in flight: wait it before freeing its descriptor set */
        vk_counted_wait(L.dev, 1, &cx->fence, VK_TRUE, UINT64_MAX);
        for (int i = 0; i < ned; ++i) entry_unpin(eds[i]);
        if (gds_keep) vkFreeDescriptorSets(L.dev, cx->dpool, 1, &gds_keep);
        entry_unpin(cx->pinned); cx->pinned = NULL;
        for (int k = 0; k < cx->gat_n; ++k) entry_unpin(cx->gat[k]);
        cx->gat_n = 0; cx->pending = 0; t_iq_hold = 0;
        return dn_bad;
    }
    } /* split: dn pinned, GU leg running */

    const double _mt2_tB = vk_now(); /* preB1 end: GU leg recorded */
    if (split) { cb = cx->cb_dn; vkResetCommandBuffer(cb, 0); VkCommandBufferBeginInfo _bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO }; vkBeginCommandBuffer(cb, &_bi); }
    {   struct { uint32_t n_rows, nblk_, n_out_, n_pos_; } pc = { (uint32_t) dn_out, (uint32_t) (n_act / 64), (uint32_t) dn_out, 1u };
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, dnp);
        if (use_gather) {   /* single dispatch over the gathered visit buffer */
            const uint32_t total_rows = (uint32_t) ned * (uint32_t) dn_out;
            pc.n_rows = total_rows;
            const uint32_t groups = (total_rows + VK_LANE_ROWS_WG - 1) / VK_LANE_ROWS_WG;
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.plg, 0, 1, &qds_arr[0], 0, NULL);
            vkCmdPushConstants(cb, L.plg, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &pc);
            vkCmdDispatch(cb, groups, 1, 1);
        } else {
            const uint32_t groups = ((uint32_t) dn_out + VK_LANE_ROWS_WG - 1) / VK_LANE_ROWS_WG;
            for (int i = 0; i < ned; ++i) {   /* per-expert dispatch: same CB, one submission */
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, L.plg, 0, 1, &qds_arr[i], 0, NULL);
                vkCmdPushConstants(cb, L.plg, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, &pc);
                vkCmdDispatch(cb, groups, 1, 1);
            }
        } }
    chain_ts_write(cb, cx, 2, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT); /* CHAIN_TS q2: dn done */
    const double _mt2_tD = vk_now(); /* preB2 end: dn recorded */
    vkEndCommandBuffer(cb);
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.commandBufferCount = 1; si.pCommandBuffers = &cb;
    VkFence wfence = split ? cx->fence2 : cx->fence;
    vkResetFences(L.dev, 1, &wfence);
    ++g_vk_subs;
    up_flush();   /* ASYNC_UP: submit pending slab copies before this CB reads them (queue order) */
    { extern double g_mt2_preA, g_mt2_preB, g_mt2_pB1, g_mt2_pB2, g_mt2_pB3; const double _mn = vk_now(); g_mt2_preA += _mt2_tA - _mt2_t0; g_mt2_preB += _mn - _mt2_tA; g_mt2_pB1 += _mt2_tB - _mt2_tA; g_mt2_pB2 += _mt2_tD - _mt2_tB; g_mt2_pB3 += _mn - _mt2_tD; } /* MOETIME2 pre split */
    _mt2_tsub = vk_now();
    if (vk_submit_locked(&si, wfence) != VK_SUCCESS) { for (int i = 0; i < ned; ++i) { entry_unpin(eds[i]); /* qds persistent: no free */ } if (gds_keep) vkFreeDescriptorSets(L.dev, cx->dpool, 1, &gds_keep); entry_unpin(cx->pinned); cx->pinned = NULL; for (int k = 0; k < cx->gat_n; ++k) entry_unpin(cx->gat[k]); cx->gat_n = 0; t_iq_hold = 0; return -12; }
    vk_wait_name("moe_chain");
    if (vk_counted_wait(L.dev, 1, &wfence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) { for (int i = 0; i < ned; ++i) { entry_unpin(eds[i]); /* qds persistent: no free */ } if (gds_keep) vkFreeDescriptorSets(L.dev, cx->dpool, 1, &gds_keep); entry_unpin(cx->pinned); cx->pinned = NULL; for (int k = 0; k < cx->gat_n; ++k) entry_unpin(cx->gat[k]); cx->gat_n = 0; t_iq_hold = 0; return -13; }
    { extern double g_mt2_pre, g_mt2_exec; g_mt2_pre += _mt2_tsub - _mt2_t0; g_mt2_exec += vk_now() - _mt2_tsub; } /* MOETIME2 split */
    vk_wait_name("wait");
    if (chain_ts_on() && cx->tsq) { uint64_t _tv[3] = {0,0,0}; if (vkGetQueryPoolResults(L.dev, cx->tsq, 0, 3, sizeof(_tv), _tv, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) { const float _per = g_ts_period; g_cts_s[0] += (double)(_tv[1] - _tv[0]) * _per * 1e-9; g_cts_s[1] += (double)(_tv[2] - _tv[1]) * _per * 1e-9; ++g_cts_n; } } /* CHAIN_TS readback */
    {   VkMappedMemoryRange mr = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE };
        mr.memory = cx->outm; mr.offset = 0; mr.size = VK_WHOLE_SIZE;
        vkInvalidateMappedMemoryRanges(L.dev, 1, &mr); }
    memcpy(y_out, cx->out_map, (size_t) n_exps * (size_t) dn_out * sizeof(float));
    if (getenv("IN2_CHAIN_SLAB_DBG")) { static int _sd; if (_sd < 3) { ++_sd;
        fprintf(stderr, "SLABDBG visit=%d ty=%d dnty=%d y0=%.6f y1=%.6f expo0=%u idx0=%d rb=%zu\n",
                _sd, ty, dn_ty, y_out[0], y_out[1], cx->expo_map[0], idx[0], rb_dn); } }
    L.q_calls++;
    for (int i = 0; i < ned; ++i) { entry_unpin(eds[i]); /* qds persistent: no free */ }
    if (gds_keep) vkFreeDescriptorSets(L.dev, cx->dpool, 1, &gds_keep);
    entry_unpin(cx->pinned); cx->pinned = NULL; for (int k = 0; k < cx->gat_n; ++k) entry_unpin(cx->gat[k]); cx->gat_n = 0; cx->pending = 0; t_iq_hold = 0;   /* sets freed only after the wait above */
    return 0;
}

/* Debug accessor for the chain's parity gate: after wubu_vk_moe_chain has waited, hand out the two intermediates it
 * produced on the card -- the gate_up answer the activation consumed (A.gup) and the activation the down consumed
 * (L.xq_map). Both are host-readable and the submission is closed, so this is a copy, not a probe inside a submission. */
int wubu_vk_chain_dump(float *g_out, float *a_out, int n_exps, int stride, int n_act)
{
    if (!wubu_vk_ready()) return 0;
    if ((size_t) n_exps * (size_t) stride > (size_t) VK_LANE_MAX_ROWS) return 0;
    if ((size_t) n_exps * (size_t) n_act > (size_t) VK_LANE_MAX_ROWS) return 0;
    if (L.iq_pending) return 0;
    if (g_out && A.gup) memcpy(g_out, A.gup, sizeof(float) * (size_t) n_exps * (size_t) stride);
    if (a_out && L.xq_map) {
        /* L.xq is HOST_CACHED: without this invalidate the host reads whatever it last saw, which made a probe report the
         * chain wrong on every other visit when the chain was right. */
        VkMappedMemoryRange mr = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE };
        mr.memory = L.xqm; mr.offset = 0; mr.size = VK_WHOLE_SIZE;
        vkInvalidateMappedMemoryRanges(L.dev, 1, &mr);
        memcpy(a_out, L.xq_map, sizeof(float) * (size_t) n_exps * (size_t) n_act);
    }
    return 1;
}
