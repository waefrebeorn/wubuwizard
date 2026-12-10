#define _GNU_SOURCE 1
/* wubu_vk_lane_group.c -- grouped-IQ launch family + q20 arena (leaf 5 of
 * the wubu_vk_lane.c split, 2026-12-10). Owns iq_begin_impl/collect, the
 * np/ns/guact group variants, q20 group + arena. Shared types:
 * wubu_vk_lane_internal.h; ctx/pack services via their leaves. */
#include "wubu_vk_lane_internal.h"
#include "wubu_vk_lane_wait.h"
#include "gguf_reader.h"
#include "wubu_iq2q8.h"
#include "wubu_k_repack.h"   /* wubu_k_sumx */
#include <omp.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
pthread_mutex_t g_vk_lane_mtx = PTHREAD_MUTEX_INITIALIZER;
_Thread_local int t_iq_hold;

/* One implementation, two entry points: the plain visit passes epos = NULL, n_pos = 1 and packs position 0, which is
 * the pre-union behaviour exactly. A union launch passes one entry per (position, expert) and packs the position into the
 * top 8 bits of expo, so the shader can index a different activation per entry without a seventh binding. */
int iq_begin_inner(int64_t id, const void *rows, int ty, int n_rows_total, int n_in,
                         const int *idx, const int *epos, int n_entries, int n_pos, int n_out, const float *x, int defer);
int iq_collect_inner(float *y);

int iq_begin_impl(int64_t id, const void *rows, int ty, int n_rows_total, int n_in,
                         const int *idx, const int *epos, int n_entries, int n_pos, int n_out, const float *x) {
    g_vk_tag = T_IQ;
    if (t_iq_hold) { vk_stinky_die("iq_begin:reentrant"); return 0; }   /* already in flight: crash, never stink */
    t_iq_hold = 1;
    const int rc = iq_begin_inner(id, rows, ty, n_rows_total, n_in, idx, epos, n_entries, n_pos, n_out, x, 0);
    if (!rc) t_iq_hold = 0;   /* declined: collect will not run */
    return rc;
}

int iq_begin_inner(int64_t id, const void *rows, int ty, int n_rows_total, int n_in,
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
int iq_collect_shared(float *y) {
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
    if (!t_iq_hold) { vk_stinky_die("iq_collect:no-begin"); return 0; }   /* only the thread that began may collect */
    const int rc = iq_collect_inner(y);
    t_iq_hold = 0;
    return rc;
}

int iq_collect_inner(float *y) {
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
VkPipeline pipe_np(int slot) {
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
    if (t_iq_hold) { vk_stinky_die("iq2_group_m:reentrant"); return 0; }   /* caller thread already owns an iq submission; crash, never stink */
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
VkPipeline g_pipe_guact;
VkPipelineLayout g_pl_guact;
VkPipeline pipe_guact(void) {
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
    if (t_iq_hold) { vk_stinky_die("iq_group:reentrant"); return 0; }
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
VkPipeline pipe_ns(int slot) {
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
    if (t_iq_hold) { vk_stinky_die("iq2_group_m:reentrant"); return 0; }   /* caller thread already owns an iq submission; crash, never stink */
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
    if (t_iq_hold) { vk_stinky_die("iq2_group_m:reentrant"); return 0; }   /* caller thread already owns an iq submission; crash, never stink */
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
/* q20_arena_t: wubu_vk_lane_internal.h (single owner) */
q20_arena_t Q20A;
VkPipeline g_pipe_q20pack; VkPipelineLayout g_pl_q20pack; VkDescriptorSetLayout g_dsl_q20pack;
int q20pack_ready(void);
int wubu_vk_q20_arena_ready(void) { return Q20A.ready; }
void wubu_vk_q20_arena_stats(long *hits, long *misses, long *fills, int *slots_used, int *slots_total) {
    if (hits) *hits = Q20A.hits; if (misses) *misses = Q20A.misses; if (fills) *fills = Q20A.fills;
    if (slots_used) *slots_used = Q20A.nused; if (slots_total) *slots_total = Q20A.nslots;
}
int q20a_kernel_ready(void) {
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
int q20a_slot_of(int64_t key) {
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
void q20a_tab_insert(int64_t key, int slot) {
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
void q20a_tab_invalidate(int64_t key) {
    uint32_t h = (uint32_t) (key * 0x9E3779B97F4A7C15ULL >> 32) ^ (uint32_t) key;
    for (int i = 0; i < 16384; ++i) {
        const int idx = (h + i) & Q20A.tmask;
        if (Q20A.tab[idx].slot == -1) return;
        if (Q20A.tab[idx].slot >= 0 && Q20A.tab[idx].key == key) { Q20A.tab[idx].slot = -2; return; }
    }
}
int q20a_slot_alloc(int64_t key) {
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

int bt_defer_collect_ctx(mv_ctx_t *cx);
int wubu_vk_matvec_locked(int64_t tensor_id, const void *rows, int ty, int n_rows, int n_in, const float *x, int nn, float *y, mv_ctx_t *cx) {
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
int iq_ctx_chain_ensure(iq_ctx_t *cx);
VkDescriptorSet iq_ctx_qds(iq_ctx_t *cx, const entry *e);
int act_ready(void);

/* ---- iq_ctx POOL (worker-safe dn contexts) ----------------------------------------------------
 * First-touch iq_ctx creation from OMP workers deadlocked batch prefill: the holder wedged inside a
 * driver allocation under g_ctx_init_mtx while every other thread queued on it (gdb-verified).
 * The pool is created ONCE at lane ready() (serial, no submissions in flight), then checked out /
 * returned by pointer -- workers never allocate. Exhaustion declines to the shared path. */
#define WUBU_IQ_POOL 32
static iq_ctx_t *g_iq_pool[WUBU_IQ_POOL];
static int g_iq_pool_n, g_iq_pool_tried;
static pthread_mutex_t g_iq_pool_mtx = PTHREAD_MUTEX_INITIALIZER;
void iq_pool_init(void) {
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
iq_ctx_t *iq_pool_checkout(void) {
    if (!wubu_vk_ready()) return NULL;   /* device not up (batch first-touch): shared path/inner handles ready */
    if (!g_iq_pool_tried) iq_pool_init();   /* lazy, serialized; safe here: wrapper has not taken the lane lock yet */
    pthread_mutex_lock(&g_iq_pool_mtx);
    iq_ctx_t *cx = g_iq_pool_n > 0 ? g_iq_pool[--g_iq_pool_n] : NULL;
    pthread_mutex_unlock(&g_iq_pool_mtx);
    return cx;
}
void iq_pool_return(iq_ctx_t *cx) {
    if (!cx) return;
    pthread_mutex_lock(&g_iq_pool_mtx);
    if (g_iq_pool_n < WUBU_IQ_POOL) g_iq_pool[g_iq_pool_n++] = cx;
    pthread_mutex_unlock(&g_iq_pool_mtx);
}
int wubu_vk_q20_group_m_inner(int64_t id, const void *rows, int n_rows_total, int n_in,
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

int wubu_vk_q20_group_m_inner(int64_t id, const void *rows, int n_rows_total, int n_in,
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
int wubu_vk_iq2_group_m_inner(int64_t id, const void *rows, int n_rows_total, int n_in,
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
    if (t_iq_hold) { vk_stinky_die("iq2_group_m:reentrant"); return 0; }   /* caller thread already owns an iq submission; crash, never stink */
    pthread_mutex_lock(&g_vk_lane_mtx);
    t_iq_hold = 1;
    const int rc = wubu_vk_iq2_group_m_inner(id, rows, n_rows_total, n_in, idx, n_exps, n_out, n_pos, xs, ys);
    t_iq_hold = 0;
    pthread_mutex_unlock(&g_vk_lane_mtx);
    return rc;
}

