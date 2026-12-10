#define _GNU_SOURCE 1
/* wubu_vk_lane_pack.c -- IQ weight packing + prefetch/pack worker queues +
 * activation quantisers (leaf 4 of the wubu_vk_lane.c split, 2026-12-10).
 * Owns iq_pack_into, cache_upload_iq family, pf and pk thread queues,
 * quant_act family. Shared types: wubu_vk_lane_internal.h. */
#include "wubu_vk_lane_internal.h"
#include "wubu_vk_lane_wait.h"
#include "gguf_reader.h"
#include "wubu_iq2q8.h"   /* in2_q8_0_blk / quantise (leaf 4) */
#include <omp.h>
#include <math.h>   /* fabsf in quant_act (implicit decl would truncate to int -- the leaf-4 flip bug) */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void iq_pack_into(int ty, const unsigned char *base, int n_rows, int nb256, int W, int dstride, int BB, size_t rb, int32_t *pw, float *ps, int nth) {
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
entry *cache_upload_iq_inner(int64_t id, const void *rows, int ty, int n_rows, int n_in, int async);
entry *cache_upload_iq_async(int64_t id, const void *rows, int ty, int n_rows, int n_in, int async) {
    /* No lock here: the pack (the expensive part) runs unlocked inside the inner;
     * only evict-check and stage_finish take g_cache_mtx (see cache_upload_iq_inner). */
    return cache_upload_iq_inner(id, rows, ty, n_rows, n_in, async);
}
entry *cache_upload_iq(int64_t id, const void *rows, int ty, int n_rows, int n_in) {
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
int prefetch_enqueue(int64_t id, const void *rows, int ty, int n_rows, int n_in)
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
void pk_fail_entry(entry *e) {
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
int pk_enqueue(entry *e, const void *rows, int ty, int n_rows, int n_in)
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
void iq_gather_promise(int64_t sid, const void *rows_ex, int ty, int n_rows_ex, int n_in)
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

entry *cache_upload_iq_inner(int64_t id, const void *rows, int ty, int n_rows, int n_in, int async) {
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
_Thread_local float *tl_act_map;
_Thread_local float *tl_acts_map;

void quant_act_at(const float *x, int nblk, int woff, int soff) {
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
void quant_act_q80_at(const float *x, int ngroups, int woff, int soff) {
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

void quant_act(const float *x, int nblk) { quant_act_at(x, nblk, 0, 0); }

/* F32-ACTIVATION MODE (IN2_GRP_A32), iq1s only. The kernel that carries the gate_up is the one lane still rounding its
 * activation to int8; this hands it the raw activation instead, the way the !iq group lane was already fixed ("stop
 * rounding, multiply the float"). The cost is 4 bytes per activation element instead of 1, which L.act already covers:
 * it is allocated VK_LANE_MAX_IN * 2 * VK_MULTI_MAX * sizeof(float). The block-scale buffer the int8 kernel uses is
 * simply left unwritten -- the f32 shader does not declare it. */
int iq_a32_ty(int ty)
{
    /* DEFAULT ON. The f32 activation is the oracle-exact configuration: with all four gate_up types on it the gate passes
     * 15/15 and GRPPARITY sits at 2e-7, where the int8 lane sat at 1.2e-2 and failed from the fourth token. The int8 lane
     * is kept, not deleted, behind IN2_GRP_Q8 for measurement and for the bandwidth case on a GPU that cannot afford the
     * 4x activation traffic. */
    return getenv("IN2_GRP_Q8") == NULL
        && (ty == GGML_TYPE_IQ1_S || ty == GGML_TYPE_IQ2_XXS || ty == GGML_TYPE_IQ2_XS || ty == GGML_TYPE_IQ2_S
            || ty == GGML_TYPE_IQ3_XXS || ty == GGML_TYPE_IQ4_XS || ty == GGML_TYPE_NVFP4);   /* +NVFP4: f32 twin slot (parity-gated) */
}
int iq_a32_slot(int slot)
{
    return slot == 9 || (getenv("IN2_GRP_Q8") == NULL && (slot == 3 || slot == 0 || slot == 1 || slot == 2 || slot == 8 || slot == 6));   /* 3=iq1s, 0=iq2, 1=iq2xs, 2=iq2s, 8=iq3xxs, 6=nvfp4, 9=iq4xs (f32 only) */
}
const char *iq_spv_a32(int slot)
{
    if (!iq_a32_slot(slot)) return IQ_SPV(slot);
    if (slot == 8) return "shaders/iq3xxs_group_f32.spv";
    if (slot == 3) return "shaders/iq1s_group_f32.spv";
    if (slot == 0) return "shaders/iq2_group_f32.spv";
    if (slot == 9) return "shaders/iq4xs_group_f32.spv";
    if (slot == 6) return "shaders/nvfp4_group_f32.spv";
    return slot == 1 ? "shaders/iq2xs_group_f32.spv" : "shaders/iq2s_group_f32.spv";
}
void act_f32_at(const float *x, int n, int foff)
{
    if (!tl_act_map || !x || n <= 0) return;
    memcpy((float *) tl_act_map + (size_t) foff, x, (size_t) n * sizeof(float));
}

