#define _GNU_SOURCE 1
/* wubu_vk_lane_ops.c -- elementwise/attention-adjacent ops: rmsnorm family,
 * router (+device router), sx/act helpers (leaf 7 of the wubu_vk_lane.c
 * split, 2026-12-10). Shared types: wubu_vk_lane_internal.h. */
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

int rn_ready(void)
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
int wubu_vk_rmsnorm_inner(const float *x, const float *w, int n, float eps, float *out, int rows)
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
int wubu_vk_rmsnorm3_inner(const float *x, const float *w0, const float *w1, const float *w2, int n, float eps, float *out)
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
int rv_ready(void)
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
int wubu_vk_router_inner(const float *x, const float *W, const float *bias, int n_expert, int d_model, int top_k, float scale, int *idx_out, float *w_out, VkBuffer xsrc, int defer)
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
vk_av_state_t AV;   /* ops leaf def; type in internal header */
int av_ready(void)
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
int wubu_vk_attn_win_inner(const float *q, const float *K, const float *V, const float *bias, const float *sink,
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
int sc_ready(void)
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
int wubu_vk_shortconv_inner(const float *x, int n_tok, int channels, const float *w, int k, float *out)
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
vk_sd_state_t SD;   /* ops leaf def; type in internal header */
int sd_pipe(const char *spv, VkDescriptorSetLayout dsl, VkPipelineLayout *pl_out, VkPipeline *pipe_out, uint32_t pcrange)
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
int sd_ready(void)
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
int wubu_vk_shortconv_dyn_inner(const float *x, int n_tok, int channels, const float *stat,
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
static struct {
    VkDescriptorSetLayout dsl; VkDescriptorPool pool; VkDescriptorSet ds;
    VkPipelineLayout pl; VkPipeline pipe;
    VkBuffer xb, yb; VkDeviceMemory xbm, ybm; float *xp; uint8_t *yp;
    int ready, failed;
} AQ;
int aq_ready(void)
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
int wubu_vk_actq_inner(const float *x, int rows, int n_in, uint8_t *out)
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
/* vk_graph_t: wubu_vk_lane_internal.h (single owner; graph leaf 8 uses it too) */
double g_ts_gpu_ns = 0.0; long g_ts_gpu_n = 0;   /* graph-span GPU time accumulator (IN2_TS) */
double g_ts_mid_s = 0.0; long g_ts_mid_n = 0;   /* CB attn-leg bracket (queries 2->3) */
double g_ts_sub_s[2] = { 0.0, 0.0 }; long g_ts_sub_n = 0; /* 0=qkv+relb pre-attn (2->4), 1=attn_win (4->6) */
double g_ts_full2_s[3] = { 0.0, 0.0, 0.0 }; long g_ts_full2_n = 0; /* mid split: 0=q8->q4(bt-k/v), 1=q4->q6(dynconv), 2=q6->q9(clip+norm) */
double g_ts_full_s[3] = { 0.0, 0.0, 0.0 }; long g_ts_full_n = 0; /* full_span1 legs: 0=start->q8(bt-q), 1=q8->q9(dynconv), 2=q9->end(relb+pack) */
double g_ts_post_s[3] = { 0.0, 0.0, 0.0 }; long g_ts_post_n = 0; /* 0=Wg+gatemul (3->8), 1=Wo (8->9), 2=tail conv+addvec (9->span end) */
double g_ts_bt_s[3] = { 0.0, 0.0, 0.0 }; long g_ts_bt_n = 0; /* 0=relb chain (2->7), 1=bt-q+clip (7->5), 2=bt-kv+conv (5->4) */
double g_ts_norm_s[2] = { 0.0, 0.0 }; long g_ts_norm_n[2] = { 0, 0 }; /* norms leg by mode: 0=plain, 1=msgs */
void *g_ts_buck_p[16]; double g_ts_buck_s[16]; long g_ts_buck_n[16];
void ts_bucket_add(void *ra, double sec) { for (int i2 = 0; i2 < 16; ++i2) { if (!g_ts_buck_p[i2]) { g_ts_buck_p[i2] = ra; break; } if (g_ts_buck_p[i2] == ra) break; } for (int i2 = 0; i2 < 16; ++i2) if (g_ts_buck_p[i2] == ra) { g_ts_buck_s[i2] += sec; ++g_ts_buck_n[i2]; return; } }
VkDescriptorSetLayout g_dsl_sx = VK_NULL_HANDLE;
VkPipelineLayout g_pl_sx = VK_NULL_HANDLE;
VkPipeline g_pipe_sx = VK_NULL_HANDLE;
static int g_sx_failed = 0;
int sx_ready(void)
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
