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
#include "wubu_vk_lane_wait.h"
#include "wubu_vk_lane_internal.h"   /* leaf 2: entry/L/IQ_SLOTS + arena decls (split 2026-12-10) */   /* leaf 1: vk_now/vk_counted_wait/watchdog/census (split 2026-12-10) */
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

/* VK_LANE_MAX_OUT/IN/CACHE: wubu_vk_lane_internal.h (single owner) */
/* WUBU_VK_HIVE_MAX/CHUNK: wubu_vk_lane_internal.h (single owner) */
/* VK_LANE_ROWS_WG_NV4/ROWS_WG/CONV_WG: wubu_vk_lane_internal.h */
/* VK_LANE_MAX_EXPS: wubu_vk_lane_internal.h (single owner) */
/* Staging for the multi-position down GEMM (q2_0_gemm_m): the same expert set but n_pos tokens' activations and results.
 * A single-vector staging buffer holds only 16384/1152 = 14 positions at this model's DFF, so the buffers carry 8x that:
 * 4 MB host-cached in, 4 MB device-local. The output buffer (VK_LANE_MAX_ROWS*4*VK_MULTI_MAX = 10.5 MB) already covers
 * 113 positions x 8 experts x 2304 outputs, so only the input pair needs the multiplier. */
/* VK_LANE_POS_SHARE/MAX_ENTRIES: wubu_vk_lane_internal.h */
/* Payload words and source bytes per 256-weight block, indexed by the format's slot. The card reads the block as it
 * sits in the file: no dequantise, no re-quantise, so the bytes moved are the bytes the file has. */
/* The fifth slot is Q2_0: 18-byte blocks of 64 weights, so its block COUNT per row is K/64, not K/256, and it is the
 * only slot whose kernel takes an f32 activation (the CPU's dot_row_q2_0 does, and this must match it token for token). */
/* slot 5 is the MULTI-POSITION Q2_0 down kernel (q2_0_gemm_m): same block layout as slot 4, same six-binding layout,
 * its 4th push word carries n_pos instead of the always-zero ybase. */
/* iq_slot_t: wubu_vk_lane_internal.h (single owner) */

/* ONE row per slot. These were five parallel arrays (iq_words, iq_blk, iq_elems, iq_spv, iq_spv_np) of two different
 * lengths, so a format could be added to four of them and silently not the fifth -- which is how slot 2 (iq2_s) ended up
 * with a NULL np entry and slot 5 (the q2_0 multi-position kernel) became unreachable from the np dispatch, whose bound was
 * a literal 4. A slot cannot be selected now without its shape and its shaders travelling with it. */
/* GPU-SIDE TIMING (IN2_TS). Every bandwidth figure in the ledger was submit-and-wait wall time: VKEXPS total includes the fence,
 * dispatch= is the submit path, and IN2_VK_NOWAIT measured 2x SLOWER while also changing the logit, so it is not an instrument.
 * These two queries bracket the iq dispatch inside the command buffer -- the only way to see the kernel, not the round trip. */
VkQueryPool g_ts_pool = VK_NULL_HANDLE;
int    g_ts_on = 0;
float  g_ts_period = 1.0f;
double g_ts_ns = 0.0;
long   g_ts_n = 0;
__attribute__((destructor)) static void ts_at_exit(void) {
    if (g_ts_n) fprintf(stderr, "TSPROBE n=%ld total=%.4f s mean=%.2f us/dispatch\n",
                        g_ts_n, g_ts_ns / 1e9, g_ts_ns / 1e3 / (double) g_ts_n);
}

/* IQ_SLOTS: wubu_vk_lane_internal.h (single owner) */
const iq_slot_t iq_slots[IQ_SLOTS] = {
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
/* IQ_WORDS/IQ_BLK/IQ_ELEMS/IQ_ROWS_WG + iq_elems_of/iq_blk_of: wubu_vk_lane_internal.h */
int iq_elems_of(int s) { return gguf_block_elems(iq_slots[s].ty); }
int iq_blk_of(int s)   { return (int) gguf_raw_size(iq_slots[s].ty, iq_elems_of(s)); }
/* Declared here because the pipeline loader reads the slot table long before the helpers below are defined: without a
 * prototype the call is an implicit declaration and the later definition then conflicts with it. */
const char *iq_spv_a32(int slot);
/* iq_a32_ty/iq_a32_slot decls: wubu_vk_lane_internal.h (leaf 4) */
/* IQ_SPV/IQ_SPV_NP: wubu_vk_lane_internal.h */
/* ONE owner for the slot count. It was a literal 7 in three places and 5 in the counter's declaration, so the counter
 * walked 8 bytes past its array on every nvfp4 (slot 6) call -- ASAN: global-buffer-overflow, wubu_vk_lane.c:919. */
long g_iq_slot[IQ_SLOTS];
float ue4m3_to_f32(unsigned char);   /* owner: wubu_dequant_fp4.c */
int iq_slot(int ty) {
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

int iq_slot_m(int ty) {
    switch (ty) { case GGML_TYPE_Q2_0: return 5; case GGML_TYPE_NVFP4: return 7; case GGML_TYPE_IQ2_XXS: return 10; default: return iq_slot(ty); }
}


/* f16 -> f32 without pulling in another module: Q8_0 block scales are the only f16 in this path. */
float vk_f16(uint16_t h) {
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

/* entry typedef: wubu_vk_lane_internal.h (single owner, leaf-2 split) */


vk_lane_state_t L;   /* lane state (type: wubu_vk_lane_internal.h) */


int vk_fail(const char *what, VkResult r) {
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

int buf_make(VkDeviceSize bytes, VkBufferUsageFlags usage, VkMemoryPropertyFlags props, int map,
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
int buf_make_pair(VkDeviceSize wb, VkDeviceSize sb, VkBufferUsageFlags usage,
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

VkShaderModule load_spv(const char *path) {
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

void write_set(VkDescriptorSet ds, VkBuffer w, VkBuffer ws) {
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
long g_ready_calls, g_ready_inits;   /* how many ready() calls actually entered initialisation */
unsigned long long g_lane_threads;   /* one bit per omp thread that entered the lane */
_Thread_local double g_iq_checks;    /* the validation block: slot lookup, bounds, IQ_ELEMS, getenv */
_Thread_local double g_up_s; size_t g_up_b; long g_up_n;   /* weight residency uploads */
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
unsigned long long g_lru_tick;
/* iq_ctx/mv_ctx/upload-staging/entry-alloc: wubu_vk_lane_ctx.c (leaf 3 split) */
/* iq_pack_into/pf+pk queues/quant_act: wubu_vk_lane_pack.c (leaf 4 split) */
/* iq group family + q20 arena: wubu_vk_lane_group.c (leaf 5 split) */
/* matvec family + stats/shutdown: wubu_vk_lane_matvec.c (leaf 6 split) */
/* ops cluster (rmsnorm/router/sx): wubu_vk_lane_ops.c (leaf 7 split) */
/* recorded graph exec: wubu_vk_lane_graph.c (leaf 8 split) */
/* kernel2 + ds helpers + small ops: wubu_vk_lane_smallops.c (leaf 9 split) */
/* recorded-graph recording API: wubu_vk_lane_rec.c (leaf 10 split) */
/* IQ ctx chain exec: wubu_vk_lane_chain.c (leaf 11 split; main is now init/preamble core only) */
