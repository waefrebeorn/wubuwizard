#define _GNU_SOURCE 1
/* wubu_vk_lane_ctx.c -- per-thread execution contexts + upload staging +
 * entry buffer allocation (leaf 3 of the wubu_vk_lane.c split, 2026-12-10).
 * Owns iq_ctx/mv_ctx pools, descriptor write_sets, the upload-staging pool
 * (up/stage staging), entry_alloc_buffers and pipe creation helpers. Shared
 * types: wubu_vk_lane_internal.h. */
#include "wubu_vk_lane_internal.h"
#include "wubu_vk_lane_wait.h"
#include "gguf_reader.h"
#include "wubu_k_repack.h"   /* wubu_k_repack (size_t ret: implicit decl would truncate) */   /* GGML_TYPE_* + dequantize_*_row decls */
#include <omp.h>
#include <math.h>   /* fabsf/lrintf: implicit decl truncates float->int (leaf-4 flip bug class) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>

/* ---- Per-thread iq execution contexts -----------------------------------------------------------
 * iq visits used to record into ONE command buffer under g_vk_lane_mtx held begin->collect: correct
 * (two threads in one CB segfaulted the driver) but every expert thread queued behind every fence
 * wait (261 us/visit measured). Per the Khronos threading guide, command pools are externally
 * synchronized and the sanctioned pattern is one pool per thread. Each context owns its pool/CB/fence,
 * staging buffers, output buffer and descriptor pool; weights/pipelines stay shared (immutable after
 * upload), the residency cache is under g_cache_mtx, and only the vkQueueSubmit call itself serializes
 * (g_iq_submit_mtx). The np/ns/q20/matvec paths keep the shared CB + g_vk_lane_mtx unchanged. */
/* iq_ctx_t: wubu_vk_lane_internal.h (single owner) */
_Thread_local iq_ctx_t *g_iq_ctx;
double g_gap_total_s = 0.0; long g_gap_n = 0; double g_gap_last_s = 0.0; int g_gap_on = -1; /* host turnaround: poll-return -> next submit (IN2_GAP) */
double g_gap2_total_s = 0.0; long g_gap2_n = 0;
static double gap_now_(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
pthread_mutex_t g_iq_submit_mtx = PTHREAD_MUTEX_INITIALIZER;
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
VkResult vk_submit_locked(VkSubmitInfo *si, VkFence fence) {
    if (g_gap_on > 0) { void *ra = __builtin_return_address(0); int i; for (i = 0; i < 16; ++i) { if (g_sub_hist[i] == ra) break; if (!g_sub_hist[i]) { g_sub_hist[i] = ra; break; } } if (i < 16) g_sub_hist_n[i]++; else g_sub_hist_other++; }
    if (g_gap_on > 0 && g_gap_last_s > 0) { g_gap2_total_s += gap_now_() - g_gap_last_s; ++g_gap2_n; g_gap_last_s = 0; }
    pthread_mutex_lock(&g_iq_submit_mtx);
    g_vk_tagc[g_vk_tag & 11]++; g_vk_tag = T_OTHER;   /* census honesty: leakage lands in other */
    const VkResult r = vkQueueSubmit(L.q, 1, si, fence);
    pthread_mutex_unlock(&g_iq_submit_mtx);
    return r;
}

void iq_ctx_destroy(iq_ctx_t *cx) {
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

pthread_mutex_t g_ctx_init_mtx = PTHREAD_MUTEX_INITIALIZER;   /* first-touch ctx creation serialises (driver segfaults on concurrent buf_make) */
iq_ctx_t *iq_ctx_create(void);
iq_ctx_t *iq_ctx_get(void) {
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
iq_ctx_t *iq_ctx_create(void) {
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
/* mv_ctx_t: wubu_vk_lane_internal.h (single owner) */
_Thread_local mv_ctx_t *g_mv_ctx;

int mv_ctx_reserve_out(mv_ctx_t *cx, size_t need_floats) {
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

mv_ctx_t *mv_ctx_get(void) {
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

VkDescriptorSet mv_ctx_ds(const entry *e, mv_ctx_t *cx) {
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
void write_set_guact_ctx(VkDescriptorSet ds, VkBuffer w, VkBuffer ws, const iq_ctx_t *cx) {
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

void write_set_g_ctx(VkDescriptorSet ds, VkBuffer w, VkBuffer ws, const iq_ctx_t *cx) {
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
VkDescriptorSet iq_ctx_ds(const entry *e, iq_ctx_t *cx) {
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

int find_entry_cb(void *elem, void *user) {
    entry *ce = elem;
    struct { int64_t id; entry *found; } *ctx = user;
    if (ce->id == ctx->id) { ctx->found = ce; return 1; }   /* nonzero stops the walk */
    return 0;
}
entry *cache_get_inner(int64_t id) {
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
void up_drain_slot_locked(int sl);
int clear_uploading_cb(void *elem, void *user);
void up_init_locked(void) { if (!g_up_init) { g_up_init = 1; g_up_nslot = getenv("IN2_UPDBL") ? 2 : 1; } }
void up_flush_locked(void)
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
        vk_stinky_die("up_flush_locked:async-submit-fault");   /* device lost: crash, never stink to CPU */
        return;
    }
    g_up_pend[sl] = 1; g_up_pend_gen[sl] = g_up_gen[sl];
    g_up_cur = (sl + 1) % g_up_nslot; g_up_gen[g_up_cur] = g_up_gen_next++;
}
void up_flush(void) { pthread_mutex_lock(&g_up_mtx); up_flush_locked(); pthread_mutex_unlock(&g_up_mtx); }
void up_stage_free_range(int lo, int hi)
{
    for (int i = lo; i < hi; ++i) {
        if (g_up_stage[i].sw)  { vkDestroyBuffer(L.dev, g_up_stage[i].sw, NULL);  vkFreeMemory(L.dev, g_up_stage[i].swm, NULL); g_up_stage[i].sw = VK_NULL_HANDLE; }
        if (g_up_stage[i].sws) { vkDestroyBuffer(L.dev, g_up_stage[i].sws, NULL);  vkFreeMemory(L.dev, g_up_stage[i].wsm, NULL); g_up_stage[i].sws = VK_NULL_HANDLE; }
    }
}
void up_drain_slot_locked(int sl)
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
void up_drain_locked(void)
{
    up_init_locked();
    up_drain_slot_locked(0);
    if (g_up_nslot > 1) up_drain_slot_locked(1);
}
int clear_uploading_cb(void *elem, void *user) { entry *e = (entry *) elem; if (e->uploading == (int) (intptr_t) user) e->uploading = 0; return 0; }
void up_drain(void) { pthread_mutex_lock(&g_up_mtx); up_drain_locked(); pthread_mutex_unlock(&g_up_mtx); }
void up_drain_gen_locked(int gen)
{
    for (int sl = 0; sl < 2; ++sl) if (g_up_pend[sl] && g_up_pend_gen[sl] == gen) up_drain_slot_locked(sl);
}
double g_pin_s = 0.0, g_pin_up_s = 0.0; long g_pin_n = 0, g_pin_up_n = 0;
long g_mt2_guact_n = 0, g_mt2_def_n = 0, g_gu_up_n = 0, g_gather_up_n = 0;
double g_gup_ev = 0.0, g_gup_st = 0.0, g_gup_pk = 0.0, g_gup_fn = 0.0; long g_gup_n = 0; /* gather-slab upload segments */
long g_gather_first_n = 0, g_gather_remiss_n = 0;
static int64_t g_seen_sids[1 << 16];
int sid_seen_before(int64_t sid) {
    const uint64_t h = (uint64_t) sid * 0x9E3779B97F4A7C15ull >> 48;
    for (int i = 0; i < 64; ++i) { const int k = (int) ((h + i) & ((1 << 16) - 1)); if (!g_seen_sids[k]) { g_seen_sids[k] = sid; return 0; } if (g_seen_sids[k] == sid) return 1; }
    return 1; /* table full: assume seen (remiss) */
} double g_gu_up_s = 0.0, g_gather_up_s = 0.0; long g_mt2_ty_n[8]; /* cache_get_pinned accounting (GU-leg hunt) */
entry *cache_get_pinned(int64_t id) {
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
/* stage_slot_t: wubu_vk_lane_internal.h */
static stage_slot_t g_stage_pool_w[32], g_stage_pool_s[32];
static int g_stage_pool_wn = 0, g_stage_pool_sn = 0;
static pthread_mutex_t g_stage_pool_mtx = PTHREAD_MUTEX_INITIALIZER;
long g_stage_pop_hit = 0, g_stage_pop_miss = 0;
int stage_pool_pop(stage_slot_t *pool, int *pn, size_t need, VkBuffer *b, VkDeviceMemory *m, void **map) {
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
void stage_pool_push(stage_slot_t *pool, int *pn, VkBuffer b, VkDeviceMemory m, void *map, size_t cap) {
    (void) map;
    if (!b || getenv("IN2_NO_STAGE_POOL")) return;
    pthread_mutex_lock(&g_stage_pool_mtx);
    if (*pn < 32) { vkUnmapMemory(L.dev, m); pool[*pn].b = b; pool[*pn].m = m; pool[*pn].map = NULL; pool[*pn].cap = cap; ++(*pn); pthread_mutex_unlock(&g_stage_pool_mtx); return; }
    pthread_mutex_unlock(&g_stage_pool_mtx);
    vkDestroyBuffer(L.dev, b, NULL); vkFreeMemory(L.dev, m, NULL);
}
void stage_abort(VkBuffer sw, VkDeviceMemory swm, VkBuffer sws, VkDeviceMemory swsm, size_t wcap, size_t scap);
int stage_begin(size_t wbytes, size_t sbytes,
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
void stage_abort(VkBuffer sw, VkDeviceMemory swm, VkBuffer sws, VkDeviceMemory swsm, size_t wcap, size_t scap) {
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
int entry_alloc_buffers(entry *e, int ty, size_t wbytes, size_t sbytes, int pool, int scratch) {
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
entry *stage_reserve(int64_t id, int ty, int n_rows, int n_in, int nblk, size_t wbytes, size_t sbytes, int pool) {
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

entry *stage_finish(int64_t id, int ty, int n_rows, int n_in, int nblk,
                           VkBuffer sw, VkDeviceMemory swm, VkBuffer sws, VkDeviceMemory swsm,
                           size_t wbytes, size_t sbytes, entry *scratch, int pool, int async, entry *reserved) {
    entry *e = NULL;
    const double _sf0 = vk_now(); static int _sfon = -1; if (_sfon < 0) _sfon = getenv("IN2_MOETIME2") ? 1 : 0;
    entry *he = NULL;
    if (reserved) { e = reserved; if (g_up_fault) { vk_stinky_die("stage_finish:upload-fault-latched"); e = NULL; goto done; } goto sf_tail; } /* async-pack worker: entry pre-reserved, buffers+ds live */
    if (g_up_fault) { vk_stinky_die("stage_finish:upload-fault-latched"); goto done; }   /* latched fault: crash (was: decline to CPU) */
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
entry *cache_upload_ex_inner(int64_t id, const void *rows, int ty, int n_rows, int n_in, int nblk, entry *scratch, int pool, int async);
entry *cache_upload_ex(int64_t id, const void *rows, int ty, int n_rows, int n_in, int nblk, entry *scratch, int pool) {
    pthread_mutex_lock(&g_cache_mtx);   /* stage_finish allocates from L.dpg and mutates L.cache: serialized for ALL upload paths */
    entry *e = cache_upload_ex_inner(id, rows, ty, n_rows, n_in, nblk, scratch, pool, 0);
    pthread_mutex_unlock(&g_cache_mtx);
    return e;
}
entry *cache_upload_ex_inner(int64_t id, const void *rows, int ty, int n_rows, int n_in, int nblk, entry *scratch, int pool, int async) {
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

entry *cache_upload(int64_t id, const void *rows, int ty, int n_rows, int n_in, int nblk) {
    return cache_upload_ex(id, rows, ty, n_rows, n_in, nblk, NULL, pool_of_ty(ty));
}

/* Six-binding descriptor set write: the Q8 set plus the expert row bases. */
/* Same six-binding layout as the group set, except binding 2 is the f32 activation (Q2_0's kernel reads floats, not the
 * q8_K ints the IQ kernels read) and binding 3 is a dummy: the shader has no per-32 scales. Declaring all six and
 * pointing the unused one at an existing buffer lets the SAME descriptor set layout and pipeline layout be reused. */
void write_set_q(VkDescriptorSet ds, VkBuffer w, VkBuffer ws) {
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

void write_set_g(VkDescriptorSet ds, VkBuffer w, VkBuffer ws) {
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
void write_set_g_dxq(VkDescriptorSet ds, VkBuffer w, VkBuffer ws) {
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

long g_pipe_creates, g_pipe_fails, g_spv_fails;
VkPipeline pipe_for(int slot) {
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
VkPipeline pipe_tiled(void) {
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
