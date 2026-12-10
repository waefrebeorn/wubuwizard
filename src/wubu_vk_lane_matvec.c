#define _GNU_SOURCE 1
/* wubu_vk_lane_matvec.c -- dense matvec family (plain/bt/stream/any/multi/
 * tiled/q8) + lane stats/shutdown (leaf 6 of the wubu_vk_lane.c split,
 * 2026-12-10). Shared types: wubu_vk_lane_internal.h. */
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

int bt_dispatch(entry *e, VkPipeline pipe, const float *x, int nn, int n_in, int n_rows, float *y, mv_ctx_t *cx);

int wubu_vk_matvec_bt_locked(int64_t tensor_id, const void *rows, int ty, int n_rows, int n_in,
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

int bt_defer_collect_ctx(mv_ctx_t *cx) {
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
int bt_dispatch(entry *e, VkPipeline pipe, const float *x, int nn, int n_in, int n_rows, float *y, mv_ctx_t *cx) {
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
vk_act_state_t A;   /* leaf 6 def; type in internal header */

int act_ready(void)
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
vk_rn_state_t RN;   /* leaf 6 def; type in internal header */
