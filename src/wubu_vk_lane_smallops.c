#define _GNU_SOURCE 1
/* wubu_vk_lane_smallops.c -- generic kernel/ds builders + small compute ops
 * (l2clip, argmax, sampler, topk, attn_ring, shortconv_ring); leaf 9 of the
 * wubu_vk_lane.c split, 2026-12-10. Shared types: wubu_vk_lane_internal.h. */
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

int wubu_vk_kernel2(const char *spv, VkDescriptorSetLayout dsl, uint32_t pcrange,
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
int wubu_vk_ds_layout(VkDescriptorSetLayout *dsl, int nbind)
{
    if (nbind <= 0 || nbind > 16) return 0; /* was fixed [6] (2026-12-08) */
    VkDescriptorSetLayoutBinding b[16];
    for (int i = 0; i < nbind; ++i) { b[i].binding = (uint32_t) i; b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; b[i].descriptorCount = 1; b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; b[i].pImmutableSamplers = NULL; }
    VkDescriptorSetLayoutCreateInfo li = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    li.bindingCount = (uint32_t) nbind; li.pBindings = b;
    return vkCreateDescriptorSetLayout(L.dev, &li, NULL, dsl) == VK_SUCCESS;
}
int wubu_vk_ds_pool_set(VkDescriptorPool *pool, VkDescriptorSetLayout dsl, VkDescriptorSet *ds, VkBuffer *bufs, int nbuf)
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
int wubu_vk_ds_make(VkDescriptorPool pool, VkDescriptorSetLayout dsl, VkDescriptorSet *ds)
{
    VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    ai.descriptorPool = pool; ai.descriptorSetCount = 1; ai.pSetLayouts = &dsl;
    return vkAllocateDescriptorSets(L.dev, &ai, ds) == VK_SUCCESS;
}
/* L2 clip arena */
vk_lc_state_t LC;   /* smallops leaf def; type in internal header */
int lc_ready(void)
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
int wubu_vk_l2clip_inner(const float *x, const float *scale, int nh, int hd, float thr, int rows, float *out)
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
int amx_ready(void)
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
int wubu_vk_argmax_inner(const float *x, int n, int *out_idx)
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
int smp_ready(void)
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
int wubu_vk_sampler_inner(const float *x, int n, float mx, float temp, float minp, float *w_out, float *sum_out)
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
int ts_ready(void)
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
int wubu_vk_topk_sort_inner(const float *w, int n, uint32_t *idx_out)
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
vk_ar_state_t AR;   /* smallops leaf def; type in internal header */
int ar_ready(void)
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
int wubu_vk_attn_ring_inner(const float *q, const float *Kring, const float *Vring, const float *bias, const float *sink,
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
vk_sr_state_t SR;   /* smallops leaf def; type in internal header */
int sr_ready(void)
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
int wubu_vk_shortconv_ring_inner(const float *ring, int cap, int gp, int channels, const float *w, int k, float *out)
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

