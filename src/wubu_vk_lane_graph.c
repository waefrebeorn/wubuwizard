#define _GNU_SOURCE 1
/* wubu_vk_lane_graph.c -- recorded-graph execution: ds alloc, graph buffers,
 * submit/poll/replay (leaf 8 of the wubu_vk_lane.c split, 2026-12-10).
 * vk_graph_t: wubu_vk_lane_internal.h. */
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

int graph_ds_alloc(vk_graph_t *g, VkDescriptorSetLayout dsl, VkDescriptorSet *out)
{
    VkDescriptorSetAllocateInfo ai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    ai.descriptorPool = g->pool; ai.descriptorSetCount = 1; ai.pSetLayouts = &dsl;
    return vkAllocateDescriptorSets(L.dev, &ai, out) == VK_SUCCESS;
}
void graph_ds_write(VkDescriptorSet ds, VkBuffer *bufs, int nbuf)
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
VkBuffer graph_buf_impl_dlp(vk_graph_t *g, size_t bytes, float **out_map); /* fwd: device-local variant for compute-read-heavy weight buffers */
VkBuffer graph_buf_impl(vk_graph_t *g, size_t bytes, int mapped, float **out_map)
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
VkBuffer graph_buf_impl_dlp(vk_graph_t *g, size_t bytes, float **out_map)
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
entry *graph_entry_resolve(int64_t tid, const void *rows, int ty, int n_rows, int n_in)
{
    const int nblk = n_in / 32;
    entry *e = cache_get_pinned(tid);
    if (!e) { e = cache_upload(tid, rows, ty, n_rows, n_in, nblk); if (!e) return NULL; entry_pin(e); }
    else if (e->n_rows != n_rows || e->n_in != n_in || e->ty != ty) { entry_unpin(e); return NULL; }
    return e;
}
void graph_barrier(VkCommandBuffer cb)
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

void graph_ds_write_off(VkDescriptorSet ds, VkBuffer *bufs, const VkDeviceSize *offs, int nbuf)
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
double graph_now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
void gap_init(void) { if (g_gap_on < 0) g_gap_on = getenv("IN2_GAP") ? 1 : 0; }
void gap_mark_poll(void) { gap_init(); if (g_gap_on) g_gap_last_s = graph_now_s(); }
void gap_mark_submit(void) { gap_init(); if (g_gap_on && g_gap_last_s > 0) { g_gap_total_s += graph_now_s() - g_gap_last_s; ++g_gap_n; g_gap_last_s = 0; } }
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
