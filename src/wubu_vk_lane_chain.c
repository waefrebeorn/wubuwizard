#define _GNU_SOURCE 1
/* wubu_vk_lane_chain.c -- IQ ctx chain execution: moe_chain (gu/act/dn
 * recording into iq_ctx), chain timestamps, chain_dump (leaf 11 of the
 * wubu_vk_lane.c split, 2026-12-10). Shared types: wubu_vk_lane_internal.h. */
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

int chain_ts_on(void) { static int on = -1; if (on < 0) on = getenv("IN2_CHAIN_TS") ? 1 : 0; return on; }
VkQueryPool chain_ts_pool(iq_ctx_t *cx) {
    if (!cx->tsq && chain_ts_on()) {
        VkQueryPoolCreateInfo q = { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
        q.queryType = VK_QUERY_TYPE_TIMESTAMP; q.queryCount = 4;
        if (vkCreateQueryPool(L.dev, &q, NULL, &cx->tsq) != VK_SUCCESS) cx->tsq = VK_NULL_HANDLE;
    }
    return cx->tsq;
}
void chain_ts_write(VkCommandBuffer cb, iq_ctx_t *cx, uint32_t qi, VkPipelineStageFlagBits st) {
    if (!chain_ts_on()) return;
    VkQueryPool qp = chain_ts_pool(cx);
    if (qp) vkCmdWriteTimestamp(cb, st, qp, qi);
}
VkDescriptorSet iq_ctx_qds(iq_ctx_t *cx, const entry *e) {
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
int iq_ctx_chain_ensure(iq_ctx_t *cx) {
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
