/* in2_moe.c -- the MoE dispatch bodies: resident fill, the batched expert visit, the histogram,
 * and in2_moe itself (route -> experts -> mix).
 *
 * Split leaf 7 of wubu_inkling2_fwd.c, same method as leaves 1-6: bodies moved whole, same names,
 * the DN group-lane helpers they call (in2_moe_expert_one, in2_moe_gpu_group*, in2_moe_chain_visit,
 * in2_moe_gpu_probe) stay in the forward and are de-staticed through in2_fwd_internal.h, as are the
 * globals they share (g_mv_eo/g_mv_on/g_dn_defer, in2_gpu_batch_fn, in2_dn_vk_hits, g_ph/g_ph_on).
 * in2_moe_xargs moved to the seam verbatim (positional initialisers at every lane build it).
 * in2_moe itself is still one ~1550-line function; splitting inside it is future work, not this move.
 */
#define _GNU_SOURCE 1
#include "in2_fwd_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubu_vk_lane.h"   /* iq_group_union/collect for the DN visit path */
#include "wubu_iq2q8.h"     /* in2_q8k_blk / in2_q8k_quantise (shared with the forward) */

/* The exact-lane knobs must reach the MoE projections, not only the dense lane.
 * IN2_NO_QA8/IN2_NO_EXPERT_Q8 ask for true f32 (oracle parity); the fused q8-activation
 * matvec (in2_matvec_quant_mt) is the default fast path and was NOT gated here, so the
 * "exact" lane still ran the quantized NVFP4/Q2_0 down and scored ~2e-1. When either
 * knob is set, force the staged f32 path (in2_dequant_slice + in2_matvec) instead. */
static int in2_exact_lane(void)
{
    static int cached = -1;
    if (cached < 0)
        cached = (getenv("IN2_NO_QA8") != NULL || getenv("IN2_NO_EXPERT_Q8") != NULL);
    return cached;
}

void *in2_cuda_mod(void)   /* de-staticed: the forward's init cluster also calls it */
{
    /* VULKAN IS THE BACKEND. Every CUDA entry point in this file -- the expert group, the multi-expert down, the lane
     * submit/upload, the f32 gemm, the resident GEMMs -- is resolved through this one handle, and the direct externs are
     * weak so they are NULL until it is loaded. Making the handle opt-in therefore removes CUDA from the path in exactly
     * one place, with the CPU as the only fallback: a fallback that is deterministic and is the oracle the tokens follow,
     * unlike the dlopen'd module, which silently answered for ty=40 layers and poisoned the run from layer 5.
     * Only an explicit IN2_CUDA_DLL names a library, so CUDA is reachable only when someone asks for it by name. */
    /* VULKAN ONLY: this handle is how the expert group, the multi-expert down, the lane submit/upload and the resident
     * GEMMs reached libwubu_cuda. It is never opened, not even with an env var, so CUDA cannot become a backend again by
     * accident or by memo. The weak externs below are NULL exactly because nothing is ever dlopen'd, which is why every
     * `wubu_cuda_*` check in this file now reads as "not available" and the CPU is the fallback everywhere. */
    return NULL;
}

static void in2_moe_resident_fill(gguf_ctx *ctx, const wubu_inkling2_model_t *m, int il)
{
    static int ready = 0, dead = 0;
    static unsigned long long done_mask = 0;
    if (!getenv("IN2_MOE_RESIDENT") || dead || il < 0 || il >= 64) return;
    /* Refuse the combination that computes wrong numbers: the batched MoE entry walks slabs at its own idea of the block
     * stride, while an arena slab is raw file layout. Measured: identical text until token 5, then it diverges
     * (152652 -> 149876) -- so residency is switched off here rather than silently producing different tokens. */
    if (getenv("IN2_MOE_BATCH_1T") && !getenv("IN2_LANE_SUB")) {
        fprintf(stderr, "[RESIDENT] disabled: IN2_MOE_BATCH_1T walks padded slabs, arena slabs are raw (diverges at token 5)\n");
        dead = 1;
        return;
    }
    if (done_mask & (1ULL << il)) return;
    /* Resolve through the engine's own dlopen handle: the library is loaded at runtime, so weak symbols stay NULL and a
     * weak-only fill silently never runs (measured: 9.66 vs 9.43 tok/s with zero [RESIDENT] lines, i.e. noise). */
    typedef int  (*pinit_f)(unsigned long long);
    typedef void *(*pput_f)(long long, const void *, unsigned long long);
    typedef int  (*pstat_f)(unsigned long long *, unsigned long long *, int *);
    static pinit_f pinit; static pput_f pput; static pstat_f pstat;
    if (!pinit) {
        in2_cuda_mod();
        pinit = (pinit_f) (void *) GetProcAddress((HMODULE) in2_dlopen_decline(NULL), "wubu_cuda_res_pool_init");
        pput  = (pput_f)  (void *) GetProcAddress((HMODULE) in2_dlopen_decline(NULL), "wubu_cuda_res_pool_put");
        pstat = (pstat_f) (void *) GetProcAddress((HMODULE) in2_dlopen_decline(NULL), "wubu_cuda_res_pool_stats");
    }
    if (!pinit || !pput) { fprintf(stderr, "[RESIDENT] pool entry points not exported by the loaded library\n"); dead = 1; return; }
    if (!ready) {
        ready = 1;
        if (pinit(7600ULL << 20) != 0) {
            /* No arena means no residency; say so once and fall back to the streaming path rather than pretending. */
            fprintf(stderr, "[RESIDENT] pool init failed -- experts will stream\n");
            dead = 1;
            return;
        }
    }
    const wubu_in2_layer_t *L = &m->layer[il];
    const wubu_in2_tensor_t *ts[2] = { &L->gate_up, &L->down };
    int puts = 0;
    for (int ti = 0; ti < 2; ++ti) {
        const wubu_in2_tensor_t *tt = ts[ti];
        if (!tt || !tt->info) continue;
        const int ty = tt->info->ggml_type;
        const int64_t K = tt->info->dims[0], NO = tt->info->dims[1];
        const int nexp = (tt->info->n_dims > 2) ? (int) tt->info->dims[2] : 1;
        const long long eb = gguf_raw_size(ty, K * NO);
        if (eb <= 0) continue;
        for (int e = 0; e < nexp; ++e) {
            wubu_in2_tensor_t sh = *tt;
            sh.file_offset = tt->file_offset + (int64_t) eb * e;
            const unsigned char *hp = wubu_inkling2_map_ptr(ctx, &sh);
            if (hp && pput((long long) sh.file_offset, hp, (unsigned long long) eb)) ++puts;
        }
    }
    done_mask |= 1ULL << il;
    unsigned long long cap = 0, used = 0; int cnt = 0;
    if (pstat) pstat(&cap, &used, &cnt);
    fprintf(stderr, "[RESIDENT] layer %d: %d puts, %.2f of %.2f GB, %d slabs\n",
            il, puts, (double) used / 1e9, (double) cap / 1e9, cnt);
}

long in2_dn_grp_calls;   /* definition owner: this leaf (leaf 7) */
static int in2_moe_batch(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                         int il, const float *x, int n_tok, float *out,
                         const float *Wr, const float *cb, const float *gs, const float *ds)
{
    const wubu_in2_layer_t *L = &m->layer[il];
    const int d = cfg->d_model, NE = cfg->n_expert, TOPK = cfg->n_expert_used, DFF = cfg->d_ff_expert;
    /* Chunk the tokens so the per-(token,slot) expert outputs stay bounded - a 1M prefill cannot allocate
     * n_tok * TOPK * d at once (74 GB), so chunking is not optional. But the chunk IS the win: with 128 experts and
     * 8-of-128 routing, a chunk of 32 tokens already selects almost every expert, so the slab is read 128 times per
     * chunk either way and a small chunk only halves the reads (measured 47.5 -> 38.4 s at 320 tokens, 19%). At
     * CH = 512 the same 320 tokens fit in one chunk, every slab is read once, and the amortisation is real:
     * 512 x 8 x 2304 floats = 37.7 MB of per-(token,slot) output, which is a fair trade. */
    /* Chunk cap is a knob: B=64/128 measured the MoE at 0.61x sequential, and the only difference from B=16 (1.07x) is how
     * many tokens one bucketing pass covers. IN2_MOE_CH=16 tests that directly without touching the default. */
    const int CH_max = getenv("IN2_MOE_CH") ? atoi(getenv("IN2_MOE_CH")) : 512;
    const int CH = n_tok < CH_max ? n_tok : (CH_max > 0 ? CH_max : 1);
    int rc = WUBU_INKLING2_OK;

    int *idx = (int *) malloc((size_t) CH * TOPK * sizeof(int));
    float *wt = (float *) malloc((size_t) CH * TOPK * sizeof(float));
    /* Zeroed, not just allocated. Each lane writes the expert slabs it uses and then reads them back through the
     * `ok = eo + k*d` view, so an unwritten slab is not a latent value but a live input to out += w*ok*dsc: on a
     * recycled heap that is allocator garbage, and garbage read as float is frequently NaN. */
    float *ok = (float *) calloc((size_t) CH * TOPK * (size_t) d, sizeof(float));
    int *cnt = (int *) malloc((size_t) NE * sizeof(int));
    int *start = (int *) malloc(((size_t) NE + 1) * sizeof(int));
    int *fill = (int *) malloc((size_t) NE * sizeof(int));
    int *bt = (int *) malloc((size_t) CH * TOPK * sizeof(int));
    int *bk = (int *) malloc((size_t) CH * TOPK * sizeof(int));
    if (!idx || !wt || !ok || !cnt || !start || !fill || !bt || !bk) {
        rc = WUBU_INKLING2_ERR_IO;
        goto done;
    }

    for (int t0 = 0; t0 < n_tok; t0 += CH) {
        const int nt_ = (n_tok - t0 < CH) ? (n_tok - t0) : CH;

        const double _rt0 = in2_now();
        for (int t = 0; t < nt_; ++t) {
            int *ip = idx + (size_t) t * TOPK;
            float *wp = wt + (size_t) t * TOPK;
            const int got = in2_router(x + (size_t) (t0 + t) * d, Wr, cb, NE, d, TOPK,
                                       cfg->expert_weights_scale, ip, wp);
            /* the batched/prefill site; the single-token decode site below has its own dump, and between them every
             * routing decision reaches blk.<V>.picks.bin (found by running with IN2_DUMP_PICKS and getting _no file_
             * at all for n_gen=1: the decode path routes elsewhere). */
            if (getenv("IN2_DUMP_PICKS")) {
                char pp[512];
                snprintf(pp, sizeof pp, "%s/blk.%d.picks.bin", getenv("IN2_DUMP_PICKS"), il);
                FILE *pf = fopen(pp, "ab");
                if (pf) { fwrite(ip, sizeof(int), (size_t)got, pf); fclose(pf); }
            }
            for (int k = got; k < TOPK; ++k) { ip[k] = -1; wp[k] = 0.0f; }
            for (int i = 0; i < d; ++i) out[(size_t) (t0 + t) * d + i] = 0.0f;
        }

        /* counting sort of (token, slot) by expert */
        for (int e = 0; e < NE; ++e) cnt[e] = 0;
        for (int t = 0; t < nt_; ++t)
            for (int k = 0; k < TOPK; ++k)
                if (idx[(size_t) t * TOPK + k] >= 0) ++cnt[idx[(size_t) t * TOPK + k]];
        start[0] = 0;
        for (int e = 0; e < NE; ++e) start[e + 1] = start[e] + cnt[e];
        memcpy(fill, start, (size_t) NE * sizeof(int));
        for (int t = 0; t < nt_; ++t)
            for (int k = 0; k < TOPK; ++k) {
                const int e = idx[(size_t) t * TOPK + k];
                if (e < 0) continue;
                const int at = fill[e]++;
                bt[at] = t;
                bk[at] = k;
            }

        in2_ms_route += in2_now() - _rt0;
        /* Expert-major: one slab read per expert for its whole bucket, instead of once per token. */
        int bad = 0;
        /* The scratch used to be malloc'd and freed inside the expert loop: 4 allocations per expert per layer, so
         * 256 x 24 = 24,576 per 512-token chunk. The nt kernel below saves 2.39x on the row job (tools/iq2nt_probe,
         * exact parity) and that allocator traffic was handing the saving straight back -- which is how bucketing came
         * out 0.60-1.24x SLOWER than the per-token path while the kernel underneath was twice as fast. Sized to the
         * largest bucket, allocated once per thread. */
        int nbmax = 1;
        for (int e = 0; e < NE; ++e) if (cnt[e] > nbmax) nbmax = cnt[e];
        /* Grouped down on the card: the slab is 18 B per 64 weights, so a row of DFF is (DFF/64)*18 bytes and the tensor is
         * NE*d rows -- the same addressing the M=1 lane and the chain visitor use. Resolved once per layer, not per expert. */
        /* The grouped lane's own gate_up hook is CUDA-ONLY (in2_moe_gpu_gate_up needs wubu_cuda_resident_*, IN2_MOE_GPU and
         * ty==16), so under Vulkan-only it returns -1 on every expert and the CPU multi-token call does 100% of gate_up --
         * measured as gu=80% of expert work while down dropped to 18%. Here the layer's gate_up goes to the card in ONE
         * submission through the same union entry the default per-token path uses: all n_tok*TOPK pairs, entry index
         * t*TOPK+k, output row [entry][2*DFF]. The expert loop below then only copies its rows out. */
        float *upG = NULL;
        int up_ok_g = 0;
        /* CAPPED at 8 positions: group_u is the CUDA-shaped entry and its buffers hold VK_MULTI_MAX tokens; measured a
         * CORE DUMP at 64 positions and clean behaviour at 8. It is a stopgap, not the Vulkan answer -- the real one is a
         * multi-position gate_up kernel built like q2_0_gemm_m (shaders/iq1s_group_m.comp, not yet written). */
        if (getenv("IN2_GU_GROUP") || getenv("IN2_IQ2M")) {   /* union chunked <=64, or iq2_gemm_m per expert bucket */
            const size_t ne_g = (size_t) n_tok * (size_t) TOPK;
            int *ents_g = (int *) malloc(sizeof(int) * ne_g);
            int *eps_g  = (int *) malloc(sizeof(int) * ne_g);
            upG = (float *) malloc(sizeof(float) * ne_g * (size_t) (2 * DFF));
            {   /* iq2_gemm_m path: per expert bucket, one multi-position launch per expert.
                 * upG slots are chunk-local ((bt*TOPK+bk) rows), matching the consumer at the
                 * expert loop; the union branch below indexes the whole batch (pre-existing). */
                const int gty = L->gate_up.info ? (int) L->gate_up.info->ggml_type : -1;
                if (getenv("IN2_IQ2M_DBG")) fprintf(stderr, "IQ2MTRY il=%d gty=%d want=%d upG=%p nt=%d\n", il, gty, GGML_TYPE_IQ2_XXS, (void*)upG, nt_);
                if (upG && getenv("IN2_IQ2M") && ((gty == GGML_TYPE_IQ2_XXS) ||
                                                  (gty == GGML_TYPE_IQ1_S))) {
                    const int gu_rows = (int) (L->gate_up.info->dims[1] * L->gate_up.info->dims[2]);
                    const int rbg = (int) gguf_raw_size(gty, d);
                    const unsigned char *gub = wubu_inkling2_map_ptr_n(ctx, &L->gate_up, (size_t) gu_rows * (size_t) rbg);
                    float *xs_e = (float *) malloc(sizeof(float) * (size_t) nt_ * (size_t) d);
                    float *ys_e = (float *) malloc(sizeof(float) * (size_t) nt_ * (size_t) (2 * DFF));
                    up_ok_g = (gub && xs_e && ys_e) ? 1 : 0;
                    for (int e = 0; e < NE && up_ok_g; ++e) {
                        if (cnt[e] <= 0) continue;
                        for (int j = 0; j < cnt[e]; ++j)
                            memcpy(xs_e + (size_t) j * d, x + ((size_t) t0 + (size_t) bt[start[e] + j]) * (size_t) d,
                                   sizeof(float) * (size_t) d);
                        int rc = 1;
                        for (int cb = 0; cb < cnt[e] && rc; cb += 64) {   /* lane staging caps positions per launch */
                            const int np = (cnt[e] - cb < 64) ? (cnt[e] - cb) : 64;
                            rc = (gty == GGML_TYPE_IQ1_S)
                                ? wubu_vk_iq_group_np((int64_t) 0x9A0000000000LL | (int64_t) (L->gate_up.info->data_offset >> 6), gub, gty, gu_rows, d,
                                                      &e, 1, 2 * DFF, xs_e + (size_t) cb * d, np,
                                                      ys_e + (size_t) cb * (size_t) (2 * DFF))
                                : wubu_vk_iq2_group_m((int64_t) 0x9A0000000000LL | (int64_t) (L->gate_up.info->data_offset >> 6), gub, gu_rows, d,
                                                      &e, 1, 2 * DFF, np, xs_e + (size_t) cb * d,
                                                      ys_e + (size_t) cb * (size_t) (2 * DFF));
                            if ((gty == GGML_TYPE_IQ1_S) ? (rc <= 0) : (rc != 0)) { rc = 0; break; }
                            rc = 1;
                        }
                        if (!rc) { if (getenv("IN2_IQ2M_DBG")) fprintf(stderr, "IQ2MFAIL il=%d e=%d cnt=%d rc=%d gty=%d\n", il, e, cnt[e], rc, gty); up_ok_g = 0; break; }
                        for (int j = 0; j < cnt[e]; ++j) {
                            const int at = start[e] + j;
                            memcpy(upG + ((size_t) bt[at] * TOPK + (size_t) bk[at]) * (size_t) (2 * DFF),
                                   ys_e + (size_t) j * (size_t) (2 * DFF), sizeof(float) * (size_t) (2 * DFF));
                        }
                    }
                    free(xs_e); free(ys_e);
                    if (getenv("IN2_IQ2M_DBG")) fprintf(stderr, "IQ2M il=%d nt=%d ok=%d\n", il, nt_, up_ok_g);
                }
            }
            if (!up_ok_g && ents_g && eps_g && upG && n_tok == nt_) {   /* union branch indexes idx by whole batch: only valid single-chunk */
                for (int t = 0; t < n_tok; ++t)
                    for (int k = 0; k < TOPK; ++k) {
                        ents_g[(size_t) t * TOPK + k] = idx[(size_t) t * TOPK + k];
                        eps_g[(size_t) t * TOPK + k]  = t;
                    }
                up_ok_g = 1;
                for (int base = 0; base < n_tok && up_ok_g; base += 64) {
                    const int np8 = (n_tok - base < 64) ? (n_tok - base) : 64;
                    up_ok_g = in2_moe_gpu_group_u(ctx, &L->gate_up,
                                                  ents_g + (size_t) base * TOPK, TOPK,
                                                  x + ((size_t) t0 + (size_t) base) * (size_t) d,
                                                  upG + (size_t) base * TOPK * (size_t) (2 * DFF), d, 2 * DFF,
                                                  L->gate_up.info ? L->gate_up.info->ggml_type : -1,
                                                  eps_g + (size_t) base * TOPK, np8 * TOPK, np8) > 0;
                }
            }
            free(ents_g); free(eps_g);
        }
        /* 4-row gate_up: the position kernel decodes a block once and multiplies it against four activation rows, so an
         * expert with nb tokens costs ceil(nb/4) decodes of the weights instead of nb. Only formats with a position main
         * qualify; IQ1_S is ty19 and slot 3. */
        /* 32-token-per-weight-load gate_up, behind an env var nothing sets. Measured both ways at prefix 128 and the
         * difference changes SIGN between runs (12.351 vs 13.081, then 13.062 vs 12.579): it is +-0.7 s of noise on a
         * 13 s run, so it is NOT a default-on change. Left opt-in until the down projection stops dominating. */
        const int gu_np = (getenv("IN2_GU_NP") != NULL);
        const unsigned char *gubase_g = NULL;
        int64_t gurid_g = 0;
        int gur_g = 0, gty_g = -1;
        if (gu_np) {
            gubase_g = wubu_inkling2_map_ptr(ctx, &L->gate_up);
            gty_g = L->gate_up.info ? L->gate_up.info->ggml_type : -1;
            gur_g = (int) ((L->gate_up.info->n_dims >= 3)
                           ? (L->gate_up.info->dims[1] * L->gate_up.info->dims[2]) : L->gate_up.info->dims[1]);
            gurid_g = (int64_t) 0x9A0000000000LL | (int64_t) (L->gate_up.info->data_offset >> 6);
        }
        /* Bytes per 64-weight block BY TYPE. NVFP4 (40) is 36 B (d[4] UE4M3 + qs[32]); Q2_0 (42) is 18 B. This
         * literal 18 sized the map at 5.97 MB against an 11.95 MB tensor, so wubu_inkling2_map_ptr_n returned NULL
         * and the multi-position down never ran -- which is why down sat on the CPU at 93% of expert time. */
        const int _dnty = L->down.info ? L->down.info->ggml_type : -1;
        /* Asked of the owner, not spelled: this ternary was the literal that sized the map at 5.97 MB against an 11.95 MB
         * tensor, so the multi-position down never ran. gguf_raw_size(type, elems) IS ggml_row_size. */
        const size_t rb_dn_grp = (size_t) gguf_raw_size(_dnty, DFF);
        const unsigned char *db_dn_grp = NULL;
        const int dn_grp = (getenv("IN2_DN_GROUP") != NULL);
        if (dn_grp) db_dn_grp = wubu_inkling2_map_ptr_n(ctx, &L->down, (size_t) NE * (size_t) d * rb_dn_grp);
        if (getenv("IN2_DN_WHY")) { static int _o2; if (_o2 < 26) { ++_o2;
            fprintf(stderr, "DNWHY il=%d gate dn_grp=%d db=%p ty=%d n_dims=%d dims=%lld,%lld,%lld,%lld rb=%zu\n",
                    il, dn_grp, (const void *) db_dn_grp, _dnty,
                    L->down.info ? L->down.info->n_dims : -1,
                    (long long)(L->down.info ? L->down.info->dims[0] : -1), (long long)(L->down.info ? L->down.info->dims[1] : -1),
                    (long long)(L->down.info ? L->down.info->dims[2] : -1), (long long)(L->down.info ? L->down.info->dims[3] : -1),
                    rb_dn_grp); } }
        if (dn_grp && !db_dn_grp && getenv("IN2_DN_WHY")) { static int _o; if (!_o) { _o = 1;
            fprintf(stderr, "DNWHY map NULL want=%.1f MB ty=%d n_rows=%zu\n",
                    (double) ((size_t) NE * (size_t) d * rb_dn_grp) / 1e6,
                    L->down.info ? L->down.info->ggml_type : -1,
                    (size_t) NE * (size_t) d); } }
#ifdef _OPENMP
        #pragma omp parallel num_threads(wubu_in2_threads())
#endif
        {
        float *Xe = (float *) malloc((size_t) nbmax * d * sizeof(float));
        float *Ge = (float *) malloc((size_t) nbmax * 2 * DFF * sizeof(float));
        float *Ae = (float *) malloc((size_t) nbmax * DFF * sizeof(float));
        float *Oe = (float *) malloc((size_t) nbmax * d * sizeof(float));
        const int scratch_ok = (Xe && Ge && Ae && Oe);
#ifdef _OPENMP
        #pragma omp for schedule(dynamic) reduction(|:bad)
#endif
        for (int e = 0; e < NE; ++e) {
            const int nb = cnt[e];
            if (nb <= 0) continue;
            double _mt = in2_now();
            in2_ms_setup += in2_now() - _mt; _mt = in2_now();
            if (!scratch_ok) { bad = 1; continue; }
            for (int i = 0; i < nb; ++i)
                memcpy(Xe + (size_t) i * d, x + (size_t) (t0 + bt[start[e] + i]) * d, sizeof(float) * (size_t) d);
            in2_ms_gath += in2_now() - _mt; _mt = in2_now();
in2_moe_path[1]++; if (getenv("IN2_REACH")) fprintf(stderr, "REACH lane=1 il=%d\n", il);
            const int64_t _gu_off = (int64_t) e * 2 * DFF * d;
            /* weight bytes touched by this expert's gate_up: one read per 4-token chunk when the position kernel runs,
             * one read per token when it does not. */
            double _pub = 0.0;
            int _gu_gpu = 0;
            /* Vulkan gate_up for the whole bucket: the union launch with epos[i] = i and n_pos = nb -- the same shape that
             * is now proven on the down (<5e-6 across nb = 1..128). Two other paths were tried and both failed by
             * measurement: wubu_vk_iq_group_np is a FOUR-position vec4 kernel and mis-addresses rows for some experts
             * (finite X in, Y = [-3.569e+19, nan, nan] out for experts 1 and 50 at row 0 col 1), and
             * in2_moe_gpu_gate_up is CUDA plus ty-16-only while this tensor is ty 19 -- which is why this bucket path had
             * gate_up, 67.7% of its expert time, on the CPU. */
            if (gu_np && nb >= 2) {
                /* One union launch per (token, expert) -- the exact call shape the per-token default makes at line 6641,
                 * there with got = TOPK. The bucket-wide single launch (idx[k] = e, epos[k] = k, n_entries = nb) reads
                 * correctly against the contract -- entry k is position k, expo's high byte shifts the activation groups
                 * by n_in/4 words, y[ex*n_out + row] has no position term -- and is still WRONG by measurement
                 * (n=8: batch 24.3082, single launch 27.0554, per-token 24.4x matching the batch's own drift). Per
                 * launch per token is what measures correct, so that is what stays; the wide form's defect is still
                 * open and is recorded in the ledger. */
                const int n_og3 = 2 * DFF;
                _gu_gpu = 0;
                if (getenv("IN2_GU_WIDE")) {
                    /* ONE launch for the bucket: entry k = (position k, expert e). Measured bit-identical to the
                     * per-token loop (IN2_WIDE_DBG: maxabs 0.0000e+00 at every position and expert), and it turns nb
                     * submissions into one -- the whole point, since a submission costs 46 us and the group's work is
                     * ~290 us. */
                    int *_ix = (int *) malloc(sizeof(int) * (size_t) nb);
                    int *_ex = (int *) malloc(sizeof(int) * (size_t) nb);
                    if (_ix && _ex) {
                        for (int _i = 0; _i < nb; ++_i) { _ix[_i] = e; _ex[_i] = _i; }
                        #pragma omp critical(in2_gu_np)
                        { _gu_gpu = (in2_moe_gpu_group_u(ctx, &L->gate_up, _ix, nb, Xe, Ge, d, n_og3,
                                                         gty_g, _ex, nb, nb) > 0); }
                    }
                    free(_ix); free(_ex);
                } else {
                    int _ep1[1] = { 0 };
                    _gu_gpu = 1;
                    for (int i0 = 0; i0 < nb && _gu_gpu; ++i0) {
                        int _e1 = e;
                        #pragma omp critical(in2_gu_np)
                        { _gu_gpu = (in2_moe_gpu_group_u(ctx, &L->gate_up, &_e1, 1, Xe + (size_t) i0 * d,
                                                         Ge + (size_t) i0 * n_og3, d, n_og3, gty_g, _ep1, 1, 1) > 0); }
                    }
                }
                /* WIDE PROBE: the same bucket as ONE launch with n_entries = nb (entry k = position k). Compared per
                 * position against the per-token result so the disagreement is localised instead of averaged: if only
                 * positions > 0 differ the entry->position mapping is wrong, if position 0 differs the weights are. */
                if (_gu_gpu && getenv("IN2_WIDE_DBG") && nb >= 2) {
                    float *Wd = (float *) malloc(sizeof(float) * (size_t) nb * (size_t) n_og3);
                    int *_ix = (int *) malloc(sizeof(int) * (size_t) nb);
                    int *_ex = (int *) malloc(sizeof(int) * (size_t) nb);
                    if (Wd && _ix && _ex) {
                        for (int _i = 0; _i < nb; ++_i) { _ix[_i] = e; _ex[_i] = _i; }
                        int _wok;
                        #pragma omp critical(in2_gu_np)
                        { _wok = in2_moe_gpu_group_u(ctx, &L->gate_up, _ix, nb, Xe, Wd, d, n_og3, gty_g, _ex, nb, nb) > 0; }
                        if (_wok) {
                            { /* the INPUT itself: if a bucket row is all zero the card is right to answer zero */
                              fprintf(stderr, "XROW ty=%d e=%d nb=%d", gty_g, e, nb);
                              for (int _p = 0; _p < nb && _p < 4; ++_p) {
                                  double mx = 0;
                                  for (int i = 0; i < d; ++i) { const double v = fabs((double) Xe[(size_t) _p * d + i]); if (v > mx) mx = v; }
                                  fprintf(stderr, " p%d=%.3e", _p, mx);
                              }
                              fprintf(stderr, "\n"); }
                            { extern float wubu_vk_out_probe(int);
                              fprintf(stderr, "CANARYW e=%d nb=%d", e, nb);
                              for (int _k = 0; _k < nb && _k < 8; ++_k)
                                  fprintf(stderr, " m%d=%.0f", _k, (double) wubu_vk_out_probe(nb * n_og3 + _k));
                              fprintf(stderr, "  | a[gb*8]:");
                              for (int _k = 0; _k < nb && _k < 8; ++_k)
                                  fprintf(stderr, " %.0f", (double) wubu_vk_out_probe(nb * n_og3 + nb + _k));
                              fprintf(stderr, " | as_[gb]:");
                              for (int _k = 0; _k < nb && _k < 8; ++_k)
                                  fprintf(stderr, " %.4f", (double) wubu_vk_out_probe(nb * n_og3 + 2 * nb + _k));
                              fprintf(stderr, " | t(row0):");
                              for (int _k = 0; _k < nb && _k < 8; ++_k)
                                  fprintf(stderr, " %.6g", (double) wubu_vk_out_probe(nb * n_og3 + 3 * nb + _k));
                              fprintf(stderr, " | Wd[row0]: %.6g %.6g\n",
                                      (double) Wd[0], (double) Wd[(size_t) n_og3]); }
                            /* DISCRIMINATOR 2: position 1 fed a byte-for-byte COPY of position 0. Same expert, same data,
                             * only the position byte differs. entry1 == entry0 => the position path reads correctly and the
                             * earlier zeros come from what position 1 holds. entry1 == 0 => the gb > 0 read itself is dead. */
                            if (nb >= 2) {
                                float *_x2 = (float *) malloc(sizeof(float) * 2u * (size_t) d);
                                float *_o2 = (float *) malloc(sizeof(float) * 2u * (size_t) n_og3);
                                int _p2[2] = { 0, 1 }, _e2[2] = { e, e };
                                int _ok3 = 0;
                                if (_x2 && _o2) {
                                    memcpy(_x2, Xe, sizeof(float) * (size_t) d);
                                    memcpy(_x2 + d, Xe, sizeof(float) * (size_t) d);
                                    #pragma omp critical(in2_gu_np)
                                    { _ok3 = in2_moe_gpu_group_u(ctx, &L->gate_up, _e2, 2, _x2, _o2, d, n_og3,
                                                                 gty_g, _p2, 2, 2) > 0; }
                                    if (_ok3) {
                                        double m3 = 0, s3 = 0;
                                        for (int i = 0; i < n_og3; ++i) {
                                            const double dd = fabs((double) _o2[(size_t) n_og3 + i] - (double) _o2[i]);
                                            if (dd > m3) m3 = dd;
                                            if (fabs((double) _o2[i]) > s3) s3 = fabs((double) _o2[i]);
                                        }
                                        fprintf(stderr, "SAMEVAL e=%d dup_pos maxabs=%.4e maxrel=%.3e e0=%.6g e1=%.6g\n",
                                                e, m3, s3 > 0 ? m3 / s3 : 0.0, (double) _o2[0], (double) _o2[n_og3]);
                                    }
                                }
                                free(_x2); free(_o2);
                            }
                            /* DISCRIMINATOR 3: position 1 = NEGATION of position 0. Three outcomes with three meanings:
                             * entry1 == -entry0 -> position 1's own activation AND scale are read correctly;
                             * entry1 == +entry0 -> the kernel is reading position 0's data for entry 1;
                             * entry1 == 0       -> a factor is zero (the scale hypothesis). */
                            if (nb >= 2) {
                                float *_x3 = (float *) malloc(sizeof(float) * 2u * (size_t) d);
                                float *_o3 = (float *) malloc(sizeof(float) * 2u * (size_t) n_og3);
                                int _p3[2] = { 0, 1 }, _e3[2] = { e, e };
                                int _ok4 = 0;
                                if (_x3 && _o3) {
                                    memcpy(_x3, Xe, sizeof(float) * (size_t) d);
                                    for (int i = 0; i < d; ++i) _x3[d + i] = -Xe[i];
                                    #pragma omp critical(in2_gu_np)
                                    { _ok4 = in2_moe_gpu_group_u(ctx, &L->gate_up, _e3, 2, _x3, _o3, d, n_og3,
                                                                 gty_g, _p3, 2, 2) > 0; }
                                    if (_ok4) {
                                        double mneg = 0, mpos = 0, s3 = 0;
                                        for (int i = 0; i < n_og3; ++i) {
                                            const double a0 = (double) _o3[i], a1 = (double) _o3[(size_t) n_og3 + i];
                                            if (fabs(a1 + a0) > mneg) mneg = fabs(a1 + a0);
                                            if (fabs(a1 - a0) > mpos) mpos = fabs(a1 - a0);
                                            if (fabs(a0) > s3) s3 = fabs(a0);
                                        }
                                        fprintf(stderr, "NEG e=%d |e1+e0|maxrel=%.3e |e1-e0|maxrel=%.3e e0=%.6g e1=%.6g\n",
                                                e, s3 > 0 ? mneg / s3 : 0.0, s3 > 0 ? mpos / s3 : 0.0,
                                                (double) _o3[0], (double) _o3[n_og3]);
                                    }
                                }
                                free(_x3); free(_o3);
                            }
                            /* DISCRIMINATOR: two entries that are the SAME expert at the SAME position. If entry 1 is
                             * still zero the kernel is not running for ex >= 1 at all; if it equals entry 0 the kernel
                             * runs and the fault is reading a non-zero activation position. Same weights, same
                             * activation, so any difference is geometry. */
                            {
                                int _z[2] = { 0, 0 };
                                const float *W2 = Xe;
                                float *_o = (float *) malloc(sizeof(float) * 2u * (size_t) n_og3);
                                int _ok2 = 0;
                                if (_o) {
                                    #pragma omp critical(in2_gu_np)
                                    { _ok2 = in2_moe_gpu_group_u(ctx, &L->gate_up, _ix, 2, W2, _o, d, n_og3, gty_g, _z, 2, 1) > 0; }
                                    if (_ok2) {
                                        double m2 = 0, s2 = 0;
                                        for (int i = 0; i < n_og3; ++i) {
                                            const double dd = fabs((double) _o[(size_t) n_og3 + i] - (double) _o[i]);
                                            if (dd > m2) m2 = dd;
                                            if (fabs((double) _o[i]) > s2) s2 = fabs((double) _o[i]);
                                        }
                                        fprintf(stderr, "SAME e=%d entry0_vs_entry1 maxabs=%.4e maxrel=%.3e e0=%.6g e1=%.6g\n",
                                                e, m2, s2 > 0 ? m2 / s2 : 0.0, (double) _o[0], (double) _o[n_og3]);
                                        { extern float wubu_vk_out_probe(int);
                                          fprintf(stderr, "CANARY e=%d n_ents=2 n_out=%d marker0=%.0f marker1=%.0f\n",
                                                  e, n_og3, (double) wubu_vk_out_probe(2 * n_og3), (double) wubu_vk_out_probe(2 * n_og3 + 1)); }
                                    }
                                    free(_o);
                                }
                            }
                            for (int p = 0; p < nb && p < 4; ++p) {
                                double ma = 0, sc = 0;
                                for (int i = 0; i < n_og3; ++i) {
                                    const double dd = fabs((double) Wd[(size_t) p * n_og3 + i] - (double) Ge[(size_t) p * n_og3 + i]);
                                    if (dd > ma) ma = dd;
                                    if (fabs((double) Ge[(size_t) p * n_og3 + i]) > sc) sc = fabs((double) Ge[(size_t) p * n_og3 + i]);
                                }
                                fprintf(stderr, "WIDE ty=%d e=%d nb=%d pos=%d maxabs=%.4e maxrel=%.3e wide0=%.6g tok0=%.6g\n",
                                        gty_g, e, nb, p, ma, sc > 0 ? ma / sc : 0.0, (double) Wd[(size_t) p * n_og3],
                                        (double) Ge[(size_t) p * n_og3]);
                            }
                        }
                    }
                    free(Wd); free(_ix); free(_ex);
                }
            }
            if (!_gu_gpu)
                _gu_gpu = (in2_moe_gpu_gate_up(ctx, &L->gate_up, _gu_off, Xe, nb, 2 * DFF, d, Ge,
                                               L->gate_up.info ? L->gate_up.info->ggml_type : -1) == 0);
            if (_gu_gpu) in2_moe_gpu_calls++; else in2_moe_cpu_calls++;
            /* Exact count of weight ELEMENTS the gate_up touched: one row-set per 4-token chunk on the position kernel,
             * one per token on the CPU multi-token call. No bits-per-weight assumption, so the ratio is the measurement. */
            _pub = (_gu_gpu && gu_np && nb >= 2)
                 ? (double) (2 * DFF) * (double) d          /* the union decodes each row once for all nb tokens */
                 : (double) nb * (double) (2 * DFF) * (double) d;
            if (gty_g >= 0) in2_ph_bytes[gty_g] += _pub;
            if (!_gu_gpu && up_ok_g) {
                /* the layer-level union already produced every one of this expert's rows */
                for (int i = 0; i < nb; ++i)
                    memcpy(Ge + (size_t) i * 2 * DFF,
                           upG + ((size_t) bt[start[e] + i] * TOPK + (size_t) bk[start[e] + i]) * (size_t) (2 * DFF),
                           sizeof(float) * (size_t) (2 * DFF));
            } else if (!_gu_gpu &&
                in2_matvec_quant_nt(ctx, &L->gate_up, _gu_off, Xe, nb, 2 * DFF, d, Ge) != WUBU_INKLING2_OK) {
                bad = 1;
            } else {
                in2_ms_gu += in2_now() - _mt; _mt = in2_now();
                in2_moe_gpu_probe(ctx, &L->gate_up, (int64_t) e * 2 * DFF * d, Xe, nb, 2 * DFF, d, Ge, il, e,
                                  L->gate_up.info ? L->gate_up.info->ggml_type : -1);
                const float gsc = gs ? gs[e] : 1.0f;
                for (int i = 0; i < nb * 2 * DFF; ++i) Ge[i] *= gsc;
                for (int i = 0; i < nb; ++i)
                    in2_expert_act(Ge + (size_t) i * 2 * DFF, Ge + (size_t) i * 2 * DFF + DFF, DFF,
                                   Ae + (size_t) i * DFF);
                in2_ms_act += in2_now() - _mt; _mt = in2_now();
                /* IN2_DN_GROUP: this expert's nb tokens are already gathered contiguously in Ae, which is exactly the
                 * [expert][pos][n_in] layout the multi-position kernel wants (n_exps=1, n_pos=nb), so the whole grouped
                 * down for the expert becomes one lane call and the CPU multi-token call stays as the fallback. */
                int _dn_g = 0;
                /* ty 42 (Q2_0, q2_0_gemm_m) is served at 1e-3 across nb=1..121. ty 40 (NVFP4) is NOT: its kernel speaks a
                 * different push contract, so the card returns zeros for nb>1 and 8% low for nb=1. Decline 40 explicitly --
                 * a decline is honest, a zero is not. */
                if (!in2_exact_lane() && dn_grp && db_dn_grp) {
                    int _e1 = e;
                    /* The lane owns ONE command buffer and ONE fence, so concurrent calls from the omp expert loop
                     * corrupt it -- measured as an immediate core dump right after "cooperative matrix: ENABLED".
                     * Serialised: each call is still ~5x the CPU on this shape, and the expert loop is the only
                     * caller. A future version submits all experts in one recording instead of contending here. */
                    {   /* no omp critical: ctx path is per-thread; shared path locks the lane mutex itself */
                    {   /* The model MIXES down types by layer: parity is 1e-3 for ty 42 (Q2_0, 18 B/block, q2_0_gemm_m
                         * with its n_pos loop) and the alarm fires from the first ty 40 slab (NVFP4, 36 B/block) --
                         * nvfp4_group.comp speaks a different push contract (n_exps), so q20_group_m cannot serve it.
                         * Route by type: 42 -> q20_group_m (multi-position, verified), 40 -> the expert lane that the
                         * decode path already uses with token identity. */
                        /* ty 40 (NVFP4) needs the UNION launch, not q20_group_m: that entry speaks q2_0's push contract
                         * and nvfp4_group.comp speaks epos/n_entries. The union takes epos[] = the expert SLOT per
                         * (position, entry); one expert over nb positions is epos[i] = 0 with n_entries = nb. */
                        /* ONE contract for both types: q20_group_m's, proven at 5e-7 on ty 42. nvfp4_gemm_m.comp (slot 7)
                         * is that same kernel with the 36-byte block decode, so ty 40 no longer goes through the union
                         * launch, whose geometry returned a different row (ratio 0.30..1.64 at n_pos=1). */
                        const int _rc = wubu_vk_q20_group_m(L->down.file_offset, db_dn_grp, (int) ((size_t) NE * (size_t) d),
                                                           DFF, &_e1, 1, d, nb, Ae, Oe, _dnty);
                        if (getenv("IN2_DN_PARITY2")) { static int _rcp; if (_dnty == 40 && _rcp < 5) { ++_rcp;
                            fprintf(stderr, "DNRC rc=%d ty=%d nb=%d y=[%.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f]\n",
                                    _rc, _dnty, nb, (double) Oe[0], (double) Oe[1], (double) Oe[2],
                                    (double) Oe[3], (double) Oe[4], (double) Oe[5], (double) Oe[6],
                                    (double) Oe[7], (double) Oe[8], (double) Oe[9], (double) Oe[10], (double) Oe[11]); } }
                        if (getenv("IN2_DN_WHY")) { static int _once; if (!_once) { _once = 1;
                            fprintf(stderr, "DNWHY rc=%d ty=%d DFF=%d d=%d rows_tot=%d e=%d nb=%d\n", _rc,
                                    L->down.info ? L->down.info->ggml_type : -1, DFF, d,
                                    (int) ((size_t) NE * (size_t) d), _e1, nb); } }
                        _dn_g = (_rc == 0); }
                    }
                    if (_dn_g) {
                        #pragma omp atomic
                        ++in2_dn_grp_calls;
                    }
                    /* In-situ parity for THIS call: same expert, same activations, same nb, CPU reference beside the card's
                     * answer. The old DNPAR probe lived in the decode lane and compared a different shape. */
                    if (_dn_g && getenv("IN2_DN_PARITY2")) {
                        float *_ref = (float *) malloc(sizeof(float) * (size_t) nb * (size_t) d);
                        if (_ref && in2_matvec_quant_nt(ctx, &L->down, (int64_t) e * d * DFF, Ae, nb, d, DFF, _ref)
                                     == WUBU_INKLING2_OK) {
                            double _ma = 0.0, _mr = 0.0; int _at = -1;
                            double _rs = 0.0, _rmin = 1e300, _rmax = -1e300; long _rn = 0;
                            for (int _i = 0; _i < nb * d; ++_i) {
                                const double _df = fabs((double) Oe[_i] - (double) _ref[_i]);
                                if (_df > _ma) { _ma = _df; _at = _i; }
                                const double _r = _df / (fabs((double) _ref[_i]) + 1e-9);
                                if (_r > _mr) _mr = _r;
                                if (fabs((double) _ref[_i]) > 1e3) {
                                    const double _q = (double) Oe[_i] / (double) _ref[_i];
                                    _rs += _q; ++_rn;
                                    if (_q < _rmin) _rmin = _q; if (_q > _rmax) _rmax = _q;
                                }
                            }
                            #pragma omp critical(in2_dn_par2)
                            { static int _o3, _bad; ++_o3;
                              if (_ma > 0.05 && _bad < 8) { ++_bad;
                                fprintf(stderr, "DNPAR2-ALARM call=%d e=%d nb=%d ty=%d maxabs=%.4e ratio mean=%.5f min=%.5f max=%.5f n=%ld\n",
                                        _o3, e, nb, _dnty, _ma, (_rn ? _rs / (double) _rn : 0.0),
                                        (_rn ? _rmin : 0.0), (_rn ? _rmax : 0.0), _rn); } }
                        }
                        free(_ref);
                    }
                }
                /* the position kernel walks 32 positions per slab read (MAXPOS), the CPU call one per token */
                in2_ph_bytes[L->down.info ? L->down.info->ggml_type : 0] +=
                    (_dn_g ? (double) ((nb + 31) / 32) : (double) nb) * (double) d * (double) DFF;
                if (!_dn_g) {
                                    if (in2_exact_lane()) {
                                        /* exact lane: f32 batched down -- dequant the expert slab once, dot each position in f32.
                                         * The default in2_matvec_quant_nt quantises the activation to q8 and is NOT gated by the
                                         * exact knobs; that was the residual ~7.9e-4 on the batched 3-token real model. */
                                        static _Thread_local float *g_dn_f32;
                                        static _Thread_local size_t g_dn_f32_cap;
                                        if (g_dn_f32_cap < (size_t)d * (size_t)DFF) {
                                            free(g_dn_f32);
                                            g_dn_f32 = (float *)malloc((size_t)d * (size_t)DFF * sizeof(float));
                                            g_dn_f32_cap = g_dn_f32 ? (size_t)d * (size_t)DFF : 0;
                                        }
                                        if (g_dn_f32 && in2_dequant_slice(ctx, &L->down, (int64_t)e * d * DFF, (int64_t)d * DFF, g_dn_f32) == WUBU_INKLING2_OK) {
                                            for (int i = 0; i < nb; ++i)
                                                in2_matvec(g_dn_f32, Ae + (size_t)i * DFF, DFF, d, Oe + (size_t)i * d);
                                        } else bad = 1;
                                    } else if (in2_matvec_quant_nt(ctx, &L->down, (int64_t)e * d * DFF, Ae, nb, d, DFF, Oe)
                                               != WUBU_INKLING2_OK) bad = 1;
                                }
                in2_ms_dn += in2_now() - _mt; _mt = in2_now();
            }
            if (!bad)
                for (int i = 0; i < nb; ++i) {
                    const int t = bt[start[e] + i], k = bk[start[e] + i];
                    memcpy(ok + ((size_t) t * TOPK + (size_t) k) * d, Oe + (size_t) i * d,
                           sizeof(float) * (size_t) d);
                }
            in2_ms_scat += in2_now() - _mt; _mt = in2_now();
            in2_ms_free += in2_now() - _mt;
        }
        free(Xe); free(Ge); free(Ae); free(Oe);
        }
        free(upG);   /* outside the parallel expert loop: freeing inside double-freed per thread */
        if (bad) { rc = WUBU_INKLING2_ERR_IO; break; }

        /* Serial k-order accumulation - the same expression in the same order as the per-token path, so the bits
         * are unchanged. This is the constraint that makes the restructure more than a loop swap. */
        const double _at0 = in2_now();
        for (int t = 0; t < nt_; ++t) {
            float *o = out + (size_t) (t0 + t) * d;
            for (int k = 0; k < TOPK; ++k) {
                const int e = idx[(size_t) t * TOPK + k];
                if (e < 0) continue;
                const float dsc = ds ? ds[e] : 1.0f;
                const float *op = ok + ((size_t) t * TOPK + (size_t) k) * d;
                const float wv = wt[(size_t) t * TOPK + k];
                for (int i = 0; i < d; ++i) o[i] += wv * op[i] * dsc;
            }
        }
        in2_ms_acc += in2_now() - _at0;
    }

    /* The split counters existed and were never printed, so the bucketed MoE's own accounting was invisible and its
     * 0.60-1.24x came out as a mystery. Under IN2_MOESPLIT they are printed on the last chunk. */
    if (getenv("IN2_MOESPLIT")) {
        const double tot = in2_ms_route + in2_ms_setup + in2_ms_gath + in2_ms_gu + in2_ms_act +
                           in2_ms_dn + in2_ms_scat + in2_ms_free;
        fprintf(stderr, "MOESPLIT il=%d chunks=%d total=%.3f s: route=%.3f setup=%.3f gath=%.3f gu=%.3f act=%.3f dn=%.3f scat=%.3f free=%.3f\n",
                il, (n_tok + CH - 1) / CH, tot, in2_ms_route, in2_ms_setup, in2_ms_gath, in2_ms_gu,
                in2_ms_act, in2_ms_dn, in2_ms_scat, in2_ms_free);
    }

done:
    free(idx); free(wt); free(ok); free(cnt); free(start); free(fill); free(bt); free(bk);
    return rc;
}


/* MoE over n_tok tokens: route, then accumulate the selected experts. */
static long *g_moe_hist = NULL;
static void moe_hist_set(long *h) { g_moe_hist = h; }
void moe_hist_dump(void);   /* de-staticed: seam decl (leaf 7) */
/* The lane's __attribute__((destructor)) hooks print reliably (VKDONE, VKCOUNT); this file's histogram was registered with
 * atexit() and printed NOTHING at any prefix length -- 0 MOEHIST lines at n=4 and at n=512, while a print at the top of the
 * same function fired 48 times. Registering both ways costs one duplicate guard and removes the question. */
__attribute__((destructor)) static void moe_hist_at_exit(void) { moe_hist_dump(); }
void moe_hist_dump(void)
{
    static int dumped;
    if (!g_moe_hist || dumped) return;
    dumped = 1;
    for (int L = 0; L < 64; ++L) {
        long tot = 0;
        for (int e = 0; e < 512; ++e) tot += g_moe_hist[(size_t)L * 512 + e];
        if (!tot) continue;
        for (int e = 0; e < 512; ++e) if (g_moe_hist[(size_t)L * 512 + e])
            fprintf(stderr, "MOEHIST %d %d %ld%c", L, e, g_moe_hist[(size_t)L * 512 + e], 10);
    }
}

/* One device launch for a whole layer's active experts. Priced in isolation at 2.39x against per-expert calls and
 * bit-identical to them (tools/moe_batch_price.c), which matters because the per-expert path is 192 launches per token. */

/* Temporal expert prefetch (MoE-Infinity pattern): previous visit's router picks for this
 * layer predict this visit's slabs; enqueue async uploads at entry, store picks after routing. */
static int pf_last_idx[128][8];
static int pf_last_n[128];
extern int wubu_vk_iq_prefetch(int64_t id, const void *rows, int ty, int n_rows, int n_in);
static void in2_moe_pf_enqueue(gguf_ctx *ctx, const wubu_in2_layer_t *L, int il, int d, int NE, int DFF)
{
    if (!(il >= 0 && il < 128) || pf_last_n[il] <= 0 || !L->gate_up.info || !L->down.info) return;
    const int ty_gu = (int) L->gate_up.info->ggml_type, ty_dn = (int) L->down.info->ggml_type;
    const size_t slab_gu = (size_t) (2 * DFF) * (size_t) gguf_raw_size(ty_gu, d);
    const size_t slab_dn = (size_t) d * (size_t) gguf_raw_size(ty_dn, DFF);
    if (!slab_gu || !slab_dn) return;
    const unsigned char *gbase = wubu_inkling2_map_ptr_n(ctx, &L->gate_up, (size_t) NE * slab_gu);
    const unsigned char *dnbase = wubu_inkling2_map_ptr_n(ctx, &L->down, (size_t) NE * slab_dn);
    if (!gbase || !dnbase) return;
    const int64_t gid = (int64_t) 0x9A0000000000LL | (int64_t) (L->gate_up.info->data_offset >> 6);
    for (int k = 0; k < pf_last_n[il]; ++k) {
        const int ex = pf_last_idx[il][k];
        if (ex < 0 || ex >= NE) continue;
        (void) wubu_vk_iq_prefetch(gid + (int64_t) (1LL << 40) + (int64_t) ex * (int64_t) (slab_gu >> 6),
                                   gbase + (size_t) ex * slab_gu, ty_gu, 2 * DFF, d);
        (void) wubu_vk_iq_prefetch((int64_t) L->down.file_offset + (int64_t) ex * (int64_t) slab_dn,
                                   dnbase + (size_t) ex * slab_dn, ty_dn, d, DFF);
    }
}

double g_mt2_chain = 0.0; long g_mt2_n = 0; double g_mt2_pre = 0.0, g_mt2_exec = 0.0;
double g_mt2_preA = 0.0, g_mt2_preB = 0.0;
double g_mt2_pB1 = 0.0, g_mt2_pB2 = 0.0, g_mt2_pB3 = 0.0;
double g_mt2_gPin = 0.0, g_mt2_gDs = 0.0, g_mt2_gRec = 0.0;
int in2_moe(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
            int il, const float *x, int n_tok, float *out)
{
    IN2_PH_SCOPE(_ph, 1);
    const double _moe_entry = in2_now();
    if (getenv("IN2_MOE_NTOK")) fprintf(stderr, "MOENT il=%d n_tok=%d%c", il, n_tok, 10);
    in2_moe_resident_fill(ctx, m, il);   /* first visit to this layer: put its experts in the arena */
    /* IN2_GEMMF16 PROBE -- changes nothing the engine computes; it prints a parity number and returns.
     *
     * The stationary f16 GEMM (wubu_vk_gemm_f16) is the only shape that amortises a weight slab over tokens, and it declines
     * below nn=64, so this runs at 64+ tokens on ONE real expert slab at the real gate_up shape. Expert 0 is used on purpose:
     * the comparison needs the same slab on both sides, and taking it from the router would make the probe depend on routing
     * state that is filled later in this function. Host side is the per-token product the engine actually computes today.
     * The gate for this route is not 1e-6 -- dequantising IQ to f16 has an 11-bit mantissa -- it is "same tokens, small
     * recorded drift", which is why the number is printed rather than asserted. */
    /* Gate on READINESS, not on a one-shot: the lane is brought up lazily on the first kernel dispatch, so at this point in
     * the first layer the GEMM module is not initialised yet. Skipping until it is costs nothing and keeps the probe honest --
     * a probe that fires before the module exists reports ok=0 and looks like a numerical answer. */
    { extern int wubu_vk_gemm_f16_ready(void);
      if (getenv("IN2_GEMMF16") && n_tok >= IN2_GEMMF16_MIN_TOK && wubu_vk_gemm_f16_ready()) {
        /* Own scope with own names: the layer/dim declarations sit below this point in the function. */
        const wubu_in2_layer_t *L = &m->layer[il];
        const int d = cfg->d_model, DFF = cfg->d_ff_expert;
        static int _g16_done = 0;
        if (!_g16_done) {
            _g16_done = 1;
            extern int wubu_vk_gemm_f16(const uint16_t *, const uint16_t *, int, int, int, float *);
            extern uint16_t in2_f32_to_f16(float);
            const int n_rows = 2 * DFF;
            const int tyg = L->gate_up.info ? L->gate_up.info->ggml_type : -1;
            const size_t rb = (size_t) gguf_raw_size(tyg, (int64_t) d);
            size_t wb = 0;
            unsigned char *scr = rb ? (unsigned char *) malloc(rb * (size_t) n_rows) : NULL;
            const unsigned char *sp = scr ? in2_expert_slab(ctx, &L->gate_up, 0, tyg, d, n_rows, scr, &wb) : NULL;
            uint16_t *wf = sp ? (uint16_t *) malloc(sizeof(uint16_t) * (size_t) n_rows * (size_t) d) : NULL;
            uint16_t *xt = wf ? (uint16_t *) malloc(sizeof(uint16_t) * (size_t) n_tok * (size_t) d) : NULL;
            float *yf = xt ? (float *) malloc(sizeof(float) * (size_t) n_tok * (size_t) n_rows) : NULL;
            float *row = yf ? (float *) malloc(sizeof(float) * (size_t) d) : NULL;
            float *refr = row ? (float *) malloc(sizeof(float) * (size_t) n_rows) : NULL;
            if (refr) {
                /* The dequant is PART of the GEMM's cost and the first version of this probe left it outside the timer,
                 * which is how a 3.91x reads better than the thing it measures. Timed separately, and parallel: rows are
                 * independent and 2304 of them at 2304 weights each is 5.3 M conversions per expert slab. */
                const double _dq0 = in2_now();
                #pragma omp parallel for schedule(static)
                for (int r = 0; r < n_rows; ++r) {
                    float *rw = (float *) malloc(sizeof(float) * (size_t) d);
                    if (!rw) continue;
                    gguf_dequantize(sp + (size_t) r * rb, tyg, d, rw);
                    for (int k = 0; k < d; ++k) wf[(size_t) r * (size_t) d + (size_t) k] = in2_f32_to_f16(rw[k]);
                    free(rw);
                }
                const double _dq = in2_now() - _dq0;
                fprintf(stderr, "GEMMF16DQ dequant=%.4fs rows=%d in=%d\n", _dq, n_rows, d);
                for (int tt = 0; tt < n_tok; ++tt)
                    for (int k = 0; k < d; ++k)
                        xt[(size_t) k * (size_t) n_tok + (size_t) tt] = in2_f32_to_f16(x[(size_t) tt * (size_t) d + (size_t) k]);
                extern int wubu_vk_gemm_f16_ready(void);
                const int gready = wubu_vk_gemm_f16_ready();
                /* Interleaved drag race, both sides in the same process on the same slab: the GEMM includes its weight upload
                 * (streaming slabs is the real prefill cost -- a visit is a new slab), the host side is the per-token product
                 * the engine computes today, run the same number of times. */
                const double _t_g0 = in2_now();
                const int gok = wubu_vk_gemm_f16(wf, xt, n_rows, d, n_tok, yf);
                const double _t_gpu = in2_now() - _t_g0;
                double _t_host = 0.0;
                fprintf(stderr, "GEMMF16GUARD ready=%d n_rows=%d nn=%d n_in=%d mod32=%d\n", gready, n_rows, n_tok, d, d % 32);
                double mx = 0.0, sc = 0.0;
                int ncmp = 0;
                const double _t_h0 = in2_now();
                for (int tt = 0; tt < n_tok; ++tt) {
                    if (in2_matvec_quant(ctx, &L->gate_up, 0, x + (size_t) tt * (size_t) d, n_rows, d, refr)
                            != WUBU_INKLING2_OK) continue;
                    ++ncmp;
                    for (int r = 0; r < n_rows; ++r) {
                        const double a = (double) yf[(size_t) tt * (size_t) n_rows + (size_t) r];
                        const double b = (double) refr[r];
                        double dd = a - b; if (dd < 0.0) dd = -dd;
                        if (dd > mx) mx = dd;
                        double bb = b < 0.0 ? -b : b;
                        if (bb > sc) sc = bb;
                    }
                }
                _t_host = in2_now() - _t_h0;
                fprintf(stderr, "GEMMF16 il=%d ok=%d ty=%d n_rows=%d n_in=%d nn=%d cmp=%d maxabs=%.3e rel=%.3e "
                        "gpu=%.3fs host=%.3fs speedup=%.2fx\n",
                        il, gok, tyg, n_rows, d, n_tok, ncmp, mx, sc > 0.0 ? mx / sc : 0.0,
                        _t_gpu, _t_host, _t_host > 0.0 ? _t_host / _t_gpu : 0.0);
            }
            free(scr); free(wf); free(xt); free(yf); free(row); free(refr);
        }
    } }
    const wubu_in2_layer_t *L = &m->layer[il];
    const int d = cfg->d_model, NE = cfg->n_expert, TOPK = cfg->n_expert_used, DFF = cfg->d_ff_expert;
    if (getenv("IN2_MOE_PF") && n_tok == 1 && !getenv("IN2_NO_GATHER")) in2_moe_pf_enqueue(ctx, L, il, d, NE, DFF);
    /* Borrowed: the router matrix is a read-only matvec weight and was being copied (1.1 MB) and freed on every visit. */
    const float *Wr = in2_tensor_borrow(ctx, &L->router);
    float *cb = in2_tensor_to_f32(ctx, &L->exp_bias, NULL);
    float *gs = in2_tensor_to_f32(ctx, &L->gate_up_scale, NULL);
    float *ds = in2_tensor_to_f32(ctx, &L->down_scale, NULL);
    if (!Wr) return WUBU_INKLING2_ERR_IO;
    /* Pointer identity, not values. Every "finite" claim in this hunt has been about a name; these two prints say
     * whether the name inside the lane is the same object the caller's instrument scanned. */
    if (getenv("IN2_PTRID"))
        fprintf(stderr, "PTRID il=%d x=%p out=%p Wr=%p gs=%p ds=%p\n",
                il, (const void *)x, (void *)out, (const void *)Wr, (void *)gs, (void *)ds);

    /* gu/dn are ONLY used by the opt-in IN2_STAGE branch. Allocating them up front cost two mallocs and two frees
     * of 42 MB per layer visit (2*DFF*d + d*DFF floats) on the default fused path, where they are never touched -
     * 456 visits in a 12-token run. Lazy now. */
    float *gu = NULL, *dn = NULL;
    /* IN2_MOE_EAGER=1 restores the old up-front 42 MB allocation so the lazy-alloc change can be A/B'd INTERLEAVED
     * (same binary, same session) instead of before/after across minutes, which is how the earlier +6% claim got
     * exposed as unproven. */
    if (getenv("IN2_MOE_EAGER")) {
        gu = (float *)malloc((size_t)2 * DFF * d * sizeof(float));
        dn = (float *)malloc((size_t)d * DFF * sizeof(float));
    }
    float *g  = (float *)malloc((size_t)TOPK * 2 * DFF * sizeof(float));
    float *act = (float *)malloc((size_t)TOPK * DFF * sizeof(float));
    float *eo = (float *)malloc((size_t)TOPK * d * sizeof(float));
    int rc = (g && act && eo) ? WUBU_INKLING2_OK : WUBU_INKLING2_ERR_IO;
    if (getenv("IN2_DEBUG"))
        fprintf(stderr, "[moe L%d] d=%d NE=%d TOPK=%d DFF=%d scale=%.3f bufs=%p/%p/%p/%p/%p rc=%d\n",
                il, d, NE, TOPK, DFF, (double)cfg->expert_weights_scale, (void*)gu, (void*)dn, (void*)g,
                (void*)act, (void*)eo, rc);
    if (rc != WUBU_INKLING2_OK) { free(cb); free(gs); free(ds); free(gu); free(dn); free(g); free(act); free(eo); return rc; }

    const double moe_t0 = in2_now();
    in2_moe_setup_sec += moe_t0 - _moe_entry;
    /* Snapshots so the phase counters (route / zero / gate_up / act / down / acc) can be reported per layer. They have
     * been accumulated for a long time and never printed, which is why "the MoE costs 0.15 s" never had a cause. */
    const double _tk0_route = in2_tk_route, _tk0_zero = in2_tk_zero, _tk0_gu = in2_tk_gu,
                 _tk0_act = in2_tk_act, _tk0_dn = in2_tk_dn, _tk0_acc = in2_tk_acc;
    /* Multi-token forwards go expert-major (IN2_MOE_1T=1 restores the per-token path for A/B). The per-token loop
     * below streams each selected expert's slab once per token, so prefill re-reads ~1.5 GB of weights for every
     * position - measured as TY16 calls scaling exactly with token count at a flat 8.7 GOPS, and as prefill gaining
     * only 2.24x from 1 to 8 threads. Bucketing by expert reads each slab once per bucket instead. */
    /* Expert-major bucketing, gated to long batches because it MEASURABLY LOSES on short ones: at B=4 it costs
     * 47.4 ms/token against 29.7 for the per-token path (IN2_BATCH_SPEED, IN2_MOE_1T=1), a 1.6x regression that
     * was dragging the whole batched forward down from 1.39x to 1.10x. Bucketing only pays when a batch is long
     * enough that most experts carry many tokens each. It does not, at any batch size this engine can run: measured
     * at B=4, 8, 16 and 32 the bucketed MoE is 47-50 ms/token against 28-30 for the per-token path (0.60-0.66x),
     * because the router spreads 8 picks over 256 experts near-uniformly, so a batch of 32 tokens still lands ~1
     * token per expert and no slab is shared. Gated to 64 to keep the code reachable (IN2_MOE_1T forces it off). */
    /* OFF by default: the bucketing was measured at 0.60-0.66x and never been faster, so leaving it on the default path
     * for long prompts was paying that regression on every prefill. Re-measured today at 256 tokens: 0.976
     * ms/token/layer bucketed against 0.745 with IN2_MOE_1T, and the per-token figure matches the 16-token case (0.71),
     * so the "batching" was the entire difference between short and long prompts. IN2_MOE_BATCH=1 restores it for A/B. */
    /* IN2_MOE_BATCH_FORCE opens the expert-major path to the small batches a speculative verify would use (k = 2..16).
     * The gate was 64 because that is where prefill lives; a verify pass never gets there. */
    if ((n_tok >= 64 || (n_tok == 1 && getenv("IN2_MOE_BATCH_1T")) || (n_tok >= 2 && getenv("IN2_MOE_BATCH_FORCE")))
        && getenv("IN2_MOE_BATCH") && !getenv("IN2_MOE_1T")) {
        rc = in2_moe_batch(ctx, m, cfg, il, x, n_tok, out, Wr, cb, gs, ds);
        free(cb); free(gs); free(ds); free(gu); free(dn); free(g); free(act); free(eo);
        if (getenv("IN2_TIME"))
            fprintf(stderr, "  moe L%-2d %.3fs [expert-major]\n", il,
                    (in2_now() - moe_t0));
        return rc;
    }
    /* ---- one launch for all positions (IN2_UNION). Routing is a per-token matvec against the router, so computing it
     * for every position up front costs nothing measurable and buys the thing that matters: a single dispatch can then
     * serve every (position, expert) entry, instead of one dispatch per position at ~180 us of fixed cost each. The
     * per-position path below stays as the fallback AND as the definition of correct. */
    int up_hoisted = 0, up_ok = 0, up_stride = 0;
    /* Was four positions in fixed arrays, which capped the whole union dispatch at a 4-token prefill -- and a prompt is
     * 330+ tokens, so the one-submission path could never fire where it matters. Sized to the prompt instead, bounded by
     * the staging buffer: entries = n_tok*got, stride = 2*DFF floats each. The 512 cap keeps up_G under ~200 MB for this
     * model (330 x 8 x 2 x 2304 x 4 B = 49 MB) and the guard falls back to the per-position path above it. */
    static int *up_got = NULL; static int *up_idx = NULL; static float *up_w = NULL; static int up_cap = 0;
    static float *up_G = NULL; static size_t up_Gn = 0;
    const int up_max = 8192;   /* union calls chunk at 256 positions (lane epos byte); buffers grow dynamically */
    /* DEFAULT ON as of the 330-token A/B in docs/INKLING2-BANDWIDTH-LEDGER.md: with the union the lane does fewer, larger
     * submissions and mlp_moe measured 12.181 s against 12.716 s without it (total 23.6 vs 24.1 s), exactly. IN2_NO_UNION=1
     * keeps the per-position path reachable -- it remains the definition of correct. Decode is untouched: this needs n_tok > 1. */
    /* UNION IS OPT-IN. Measured 2026-12-05 on the 26.07B MoE, 40 layers, all tokens identical:
     *   n=14  union  6 s / logit 24.0891      n=14  per-position  5 s / 24.3401
     *   n=17  union 57 s / 24.1260            n=17  per-position  5 s / 24.1463
     *   n=24  union 77 s / 23.6489            n=24  per-position  6 s / 23.9008
     * and the union's answer is not reproducible: 24.1260, 24.2559, 24.0694 for the same command, while the per-position
     * path -- the one the code below calls "the definition of correct" -- returns 24.1815 three times running. So the union
     * is both the slower path and the wrong one above 14 tokens; it stays reachable behind IN2_UNION for the comparison to
     * be re-run, but it is not what the engine does by default. */
    if (getenv("IN2_UNION") && n_tok > 1 && n_tok <= up_max && !getenv("IN2_NO_UNION") && !getenv("IN2_VK_SPLIT")) {
        if (up_cap < n_tok) {
            int *ng = (int *) realloc(up_got, sizeof(int) * (size_t) n_tok);
            int *ni = (int *) realloc(up_idx, sizeof(int) * (size_t) n_tok * NE);
            float *nw = (float *) realloc(up_w, sizeof(float) * (size_t) n_tok * NE);
            if (ng && ni && nw) { up_got = ng; up_idx = ni; up_w = nw; up_cap = n_tok; }
        }
        if (getenv("IN2_UNI"))
            fprintf(stderr, "UNI il=%d n_tok=%d up_cap=%d hoist=%d\n", il, n_tok, up_cap, up_cap >= n_tok);
        if (up_cap >= n_tok) {
            up_hoisted = 1;
            { const double _r0 = in2_now();
            for (int tt = 0; tt < n_tok; ++tt)
                up_got[tt] = in2_router(x + (size_t) tt * d, Wr, cb, NE, d, TOPK, cfg->expert_weights_scale,
                                        up_idx + (size_t) tt * NE, up_w + (size_t) tt * NE);
            if (getenv("IN2_MOET")) fprintf(stderr, "MOET il=%d router=%.4f\n", il, in2_now() - _r0); }
            /* GROUP BENCH: the premise of the whole grouped-MoE idea, measured before it is wired. For layer 0 on the real
             * weights and the REAL routing of this prompt: (A) every (token, expert) pair through the per-token entry, as
             * the engine does today; (B) each touched expert ONCE against its whole token group through
             * in2_matvec_quant_rows. Same arithmetic, same pairs, different number of weight-slab reads. If (B) is not
             * faster here, the graft is not worth writing. */
            if (getenv("IN2_GROUP_BENCH") && il == 0 && n_tok >= 2 && !getenv("IN2_GROUP_BENCH_DONE")) {
                const int no = 2 * DFF;
                const int npk = n_tok * TOPK;
                static int pk[32768], cn[1024], of[1025], orr[32768], pr[32768];
                float *Yb = (float *) malloc(sizeof(float) * (size_t) npk * (size_t) no);
                float *Yg = (float *) malloc(sizeof(float) * (size_t) npk * (size_t) no);
                float *Xg = (float *) malloc(sizeof(float) * (size_t) n_tok * (size_t) d);
                if (Yb && Yg && Xg && npk <= 32768 && NE <= 1024) {
                    for (int tt = 0; tt < n_tok; ++tt)
                        for (int k = 0; k < TOPK; ++k) pk[tt * TOPK + k] = up_idx[(size_t) tt * NE + k];
                    const int placed = wubu_moe_group_pairs(n_tok, TOPK, pk, NE, cn, of, orr, pr);
                    /* A: per-token, exactly what the engine does */
                    const double tA0 = in2_now();
                    for (int i = 0; i < placed; ++i) {
                        const int tt = pr[i], e = pk[orr[i]];
                        if (in2_matvec_quant(ctx, &L->gate_up, (int64_t) e * no * d, x + (size_t) tt * d, no, d,
                                             Yb + (size_t) i * no) != WUBU_INKLING2_OK) { placed; }
                    }
                    const double tA = in2_now() - tA0;
                    /* B: grouped -- one slab read per expert, whole token group at once */
                    const double tB0 = in2_now();
                    for (int e = 0; e < NE; ++e) {
                        const int n = cn[e];
                        if (!n) continue;
                        for (int j = 0; j < n; ++j) {
                            const int tt = pr[of[e] + j];
                            memcpy(Xg + (size_t) j * d, x + (size_t) tt * d, sizeof(float) * (size_t) d);
                        }
                        if (in2_matvec_quant_rows(ctx, &L->gate_up, (int64_t) e * no * d, Xg, n, no, d, Yg + (size_t) of[e] * no, no) != WUBU_INKLING2_OK)
                            fprintf(stderr, "GROUP BENCH: rows call failed e=%d n=%d\n", e, n);
                    }
                    const double tB = in2_now() - tB0;
                    int touched = 0; for (int e = 0; e < NE; ++e) if (cn[e]) ++touched;
                    fprintf(stderr, "GROUP BENCH pairs=%d touched=%d slab_reads=%d->%d per_token=%.3fs grouped=%.3fs speedup=%.2fx gmac_s=%.1f->%.1f\n",
                            placed, touched, placed, touched, tA, tB, (tA > 0.0 && tB > 0.0) ? tA / tB : 0.0,
                            tA > 0 ? (double) placed * (double) no * (double) d / tA / 1e9 : 0.0,
                            tB > 0 ? (double) placed * (double) no * (double) d / tB / 1e9 : 0.0);
                    setenv("IN2_GROUP_BENCH_DONE", "1", 1);
                }
                free(Yb); free(Yg); free(Xg);
            }
            /* Gate for in2_matvec_quant_rows on real weights: the batched call must be bit-identical to the per-token
             * calls it replaces, because the only thing that changes is loop order (rows outside, tokens inside) and
             * each (o,t) product is the same dot with the same operand order. */
            if (getenv("IN2_ROWS_GATE") && il == 0 && n_tok >= 2 && !getenv("IN2_ROWS_GATE_DONE")) {
                const int n = n_tok < 8 ? n_tok : 8;
                const int no = 2 * DFF;
                float *Yr = (float *) malloc(sizeof(float) * (size_t) n * (size_t) no);
                float *Ys = (float *) malloc(sizeof(float) * (size_t) n * (size_t) no);
                if (Yr && Ys) {
                    const int rc = in2_matvec_quant_rows(ctx, &L->gate_up, 0, x, n, no, d, Yr, no);
                    double mx = 0.0, scale = 0.0;
                    for (int tt = 0; tt < n; ++tt) {
                        if (in2_matvec_quant(ctx, &L->gate_up, 0, x + (size_t) tt * d, no, d, Ys + (size_t) tt * no) != WUBU_INKLING2_OK)
                            { fprintf(stderr, "ROWS GATE: scalar call failed\n"); break; }
                        for (int i = 0; i < no; ++i) {
                            const double a = (double) Yr[(size_t) tt * no + i] - (double) Ys[(size_t) tt * no + i];
                            if (fabs(a) > mx) mx = fabs(a);
                            if (fabs((double) Ys[(size_t) tt * no + i]) > scale) scale = fabs((double) Ys[(size_t) tt * no + i]);
                        }
                    }
                    fprintf(stderr, "ROWS GATE rc=%d nt=%d n_out=%d max_abs=%.3e scale=%.1f identical=%d\n",
                            rc, n, no, mx, scale, mx == 0.0);
                    setenv("IN2_ROWS_GATE_DONE", "1", 1);
                }
                free(Yr); free(Ys);
            }
            /* Gate for the MULTI-POSITION down GEMM (shaders/q2_0_gemm_m.comp, lane entry wubu_vk_q20_group_m).
             * The claim it has to earn is not speed but exactness: for every position the result must equal the same
             * CPU dot the engine uses for the down projection, because the kernel only reorders the loop (weight block
             * outside, positions inside). M=1 must therefore reproduce the existing path to the last bit, and M=8/22/330
             * must reproduce independent CPU calls. Deterministic pseudo-activations keep the gate independent of routing. */
            if (getenv("IN2_Q20M_GATE") && il == 0 && !getenv("IN2_Q20M_GATE_DONE")) {
                const int npos = getenv("IN2_Q20M_POS") ? atoi(getenv("IN2_Q20M_POS")) : 8;
                const int nexp = 8;
                const size_t nv = (size_t) nexp * (size_t) npos * (size_t) DFF;
                float *xs = (float *) malloc(sizeof(float) * nv);
                float *yl = (float *) malloc(sizeof(float) * (size_t) nexp * (size_t) npos * (size_t) d);
                float *yc = (float *) malloc(sizeof(float) * (size_t) nexp * (size_t) npos * (size_t) d);
                int idx[8]; for (int i = 0; i < nexp; ++i) idx[i] = i;
                if (xs && yl && yc) {
                    for (int e = 0; e < nexp; ++e)
                        for (int m = 0; m < npos; ++m)
                            for (int j = 0; j < DFF; ++j)
                                xs[((size_t) e * npos + m) * DFF + j] =
                                    sinf(0.001f * (float) (e * 7919 + m * 104729 + j));
                    /* The down slab is 18 B per 64 weights, so a row of DFF is (DFF/64)*18 bytes and the tensor is
                     * d*NE rows -- the same addressing the chain visitor uses (src/wubu_inkling2_fwd.c:908). */
                    const size_t rb_dn = (size_t) (DFF / gguf_block_elems(GGML_TYPE_Q2_0)) * (size_t) gguf_block_bytes(GGML_TYPE_Q2_0);
                    const size_t dn_rows_tot = (size_t) NE * (size_t) d;
                    const unsigned char *db = wubu_inkling2_map_ptr_n(ctx, &L->down, dn_rows_tot * rb_dn);
                    const double t0 = in2_now();
                    const int rc = wubu_vk_q20_group_m(L->down.file_offset, db, (int) dn_rows_tot,
                                                       DFF, idx, nexp, d, npos, xs, yl, L->down.info ? L->down.info->ggml_type : -1);
                    const double tl = in2_now() - t0;
                    int cpu_bad = 0;
                    double mx = 0.0, scale = 0.0;
                    for (int e = 0; e < nexp; ++e) {
                        for (int m = 0; m < npos; ++m) {
                            float *o = yc + ((size_t) e * npos + m) * (size_t) d;
                            if (in2_matvec_quant(ctx, &L->down, (size_t) e * (size_t) d * (size_t) DFF,
                                                 xs + ((size_t) e * npos + m) * (size_t) DFF, d, DFF, o) != WUBU_INKLING2_OK) { ++cpu_bad; continue; }
                            if (rc != 0) continue;
                            const float *l = yl + ((size_t) e * npos + m) * (size_t) d;
                            for (int i = 0; i < d; ++i) {
                                const double dif = fabs((double) l[i] - (double) o[i]);
                                if (dif > mx) mx = dif;
                                if (fabs((double) o[i]) > scale) scale = fabs((double) o[i]);
                            }
                        }
                    }
                    fprintf(stderr, "Q20M GATE rc=%d n_pos=%d n_exps=%d n_in=%d n_out=%d lane=%.3fs cpu_bad=%d max_abs=%.3e scale=%.1f identical=%d\n",
                            rc, npos, nexp, DFF, d, tl, cpu_bad, mx, scale, (rc == 0 && cpu_bad == 0 && mx == 0.0));
                    /* Warm loop. The single-shot numbers above are dominated by the cold 95 MB tensor upload, so they say
                     * nothing about the kernel's steady-state rate. After one warm call the slab is resident and the only
                     * cost left is per-call staging plus arithmetic; the CPU reference is timed over the same work, so the
                     * ratio is like-for-like on this exact shape (8 experts x d x DFF x n_pos). */
                    if (rc == 0) {
                        const int rep = getenv("IN2_Q20M_REP") ? atoi(getenv("IN2_Q20M_REP")) : 20;
                        const double t_w0 = in2_now();
                        (void) wubu_vk_q20_group_m(L->down.file_offset, db, (int) dn_rows_tot, DFF, idx, nexp, d, npos, xs, yl, L->down.info ? L->down.info->ggml_type : -1);
                        const double warm = in2_now() - t_w0;
                        const double t_l0 = in2_now();
                        int last_rc = 0;
                        for (int r = 0; r < rep; ++r)
                            last_rc = wubu_vk_q20_group_m(L->down.file_offset, db, (int) dn_rows_tot, DFF, idx, nexp, d, npos, xs, yl, L->down.info ? L->down.info->ggml_type : -1);
                        const double lane_s = (in2_now() - t_l0) / (double) rep;
                        (void) last_rc;
                        const double t_c0 = in2_now();
                        for (int e = 0; e < nexp; ++e)
                            for (int m = 0; m < npos; ++m)
                                (void) in2_matvec_quant(ctx, &L->down, (size_t) e * (size_t) d * (size_t) DFF,
                                                        xs + ((size_t) e * npos + m) * (size_t) DFF, d, DFF,
                                                        yc + ((size_t) e * npos + m) * (size_t) d);
                        const double cpu_s = in2_now() - t_c0;
                        const double gmacs = (double) nexp * (double) d * (double) DFF * (double) npos / 1e9;
                        fprintf(stderr, "Q20M WARM n_pos=%d rep=%d rc=%d warm=%.3fs lane=%.4fs cpu=%.4fs gmac=%.3f lane_G=%.2f cpu_G=%.2f ratio=%.2f\n",
                                npos, rep, last_rc, warm, lane_s, cpu_s, gmacs, gmacs / (lane_s > 0 ? lane_s : 1e-9),
                                gmacs / (cpu_s > 0 ? cpu_s : 1e-9), cpu_s / (lane_s > 0 ? lane_s : 1e-9));
                    }
                    setenv("IN2_Q20M_GATE_DONE", "1", 1);
                }
                free(xs); free(yl); free(yc);
            }
            /* Load balance of the real routing, once per process: this is the factor a grouped MoE GEMM divides weight
             * traffic by -- not the prompt length -- so it decides whether the fix is worth 10x or 330x. */
            if (getenv("IN2_GROUP_DBG") && !getenv("IN2_GROUP_DBG_DONE") && n_tok * TOPK <= 32768 && NE <= 1024) {
                static int pk[32768], cn[1024], of[1025], orr[32768], pr[32768];
                for (int tt = 0; tt < n_tok; ++tt)
                    for (int k = 0; k < TOPK; ++k) pk[tt * TOPK + k] = up_idx[(size_t) tt * NE + k];
                const int placed = wubu_moe_group_pairs(n_tok, TOPK, pk, NE, cn, of, orr, pr);
                int touched = 0, mx = 0;
                for (int e = 0; e < NE; ++e) { if (cn[e]) ++touched; if (cn[e] > mx) mx = cn[e]; }
                fprintf(stderr, "GROUP n_tok=%d TOPK=%d NE=%d placed=%d touched=%d max_group=%d avg=%.2f\n",
                        n_tok, TOPK, NE, placed, touched, mx, touched ? (double) placed / (double) touched : 0.0);
                setenv("IN2_GROUP_DBG_DONE", "1", 1);
            }
        }
    }
    /* IN2_MOE_BATCH_VK: layer-major MoE. One gate_up group call per token but ONE down launch for the whole batch,
     * because the down weights are per LAYER, not per token: at 648 B/row x 2304 rows x 8 experts a per-token launch
     * re-uploads 11.9 MB per token-layer, and 191 MB when the lane falls back to uploading the whole 256-expert tensor.
     * The routing for every token is already hoisted into up_idx/up_w/up_got before this loop, so no lane needs to change. */
    int mv_ok = 0, mv_ready = 0, mv_ne = 0;
    int *mv_idx = NULL, *mv_pos = NULL;
    static int *s_mv_idx, *s_mv_pos, s_mv_cap; static float *s_mv_act, *s_mv_eo, *s_mv_gy;
    static float mv_ref[4096]; float *mv_act = NULL, *mv_eo = NULL, *mv_gy = NULL;
    const int mv_tyd = L->down.info ? (int) L->down.info->ggml_type : -1;
    const int mv_tygu = L->gate_up.info ? (int) L->gate_up.info->ggml_type : -1;
    for (int t = 0; t < n_tok && rc == WUBU_INKLING2_OK; ++t) {
        int idx[IN2_MAX_EXPERTS]; float w[IN2_MAX_EXPERTS];
        const double _rt = in2_now();
        int got;
        if (up_hoisted) {
            got = up_got[t];
            if (got > 0 && got <= IN2_MAX_EXPERTS) { memcpy(idx, up_idx + (size_t) t * NE, sizeof(int) * (size_t) got);
                                         memcpy(w, up_w + (size_t) t * NE, sizeof(float) * (size_t) got); }
        } else if (getenv("IN2_VK_ROUTER") && wubu_vk_router(x + (size_t)t * d, Wr, cb, NE, d, TOPK, cfg->expert_weights_scale, idx, w))
            got = TOPK;   /* GPU router (M2): exact idx match gated; CPU fallback on decline */
        else
            got = in2_router(x + (size_t)t * d, Wr, cb, NE, d, TOPK, cfg->expert_weights_scale, idx, w);

        /* IN2_DUMP_PICKS=<dir>: the router's decision per visit, in the oracle's own vocabulary
         * (ref/inkling2.py dumps `blk.<V>.picks` as [tokens, topk]). Routing is discrete, so this seam either
         * matches or it does not -- unlike the f32 seams, there is no tolerance to argue about. Appended across
         * calls so a prefill of 3 plus three single-token steps lands as 6 rows, which is what the teacher-forced
         * oracle produced for the same six tokens. */
        if (getenv("IN2_DUMP_PICKS")) {
            char pp[512];
            snprintf(pp, sizeof pp, "%s/blk.%d.picks.bin", getenv("IN2_DUMP_PICKS"), il);
            FILE *pf = fopen(pp, "ab");
            if (pf) { fwrite(idx, sizeof(int), (size_t)got, pf); fclose(pf); }
        }
        if (il >= 0 && il < 128 && got > 0 && got <= 8) {
            if (getenv("IN2_MOE_PF_STATS")) { static long _pv, _ph; ++_pv; for (int q_ = 0; q_ < got; ++q_) for (int r_ = 0; r_ < pf_last_n[il]; ++r_) if (idx[q_] == pf_last_idx[il][r_]) { ++_ph; break; } if ((_pv % 512) == 0) fprintf(stderr, "[PFSTAT] visits=%ld hit_experts=%ld (%.1f%% of picks)\n", _pv, _ph, 100.0 * (double) _ph / ((double) _pv * 4.0)); }
            pf_last_n[il] = got; for (int q_ = 0; q_ < got; ++q_) pf_last_idx[il][q_] = idx[q_];
        }
        in2_tk_route += in2_now() - _rt; const double _zt = in2_now();
        /* IN2_MOE_HIST: routing histogram keyed by (layer, expert). Answers the only question that decides whether a
         * hot-expert cache is worth building - how concentrated the router actually is - before any cache exists. */
        if (getenv("IN2_MOE_HIST")) {
            static long *mh = NULL; static int mh_n = 0;
            if (!mh) { mh = (long *)calloc((size_t)64 * 512, sizeof(long)); mh_n = 1;
                       atexit(moe_hist_dump); moe_hist_set(mh); }
            for (int k = 0; k < got && k < TOPK; ++k)
                if (il >= 0 && il < 64 && idx[k] >= 0 && idx[k] < 512) mh[(size_t)il * 512 + idx[k]]++;
            /* IN2_MOE_IDS: the same picks stamped with the token ordinal, so hot-set drift over a long run can be
             * split into halves and compared. The aggregate histogram cannot show drift. */
            if (getenv("IN2_MOE_IDS")) {
                { static long mhseq = 0; fprintf(stderr, "MOEIDS %ld %d", mhseq++, il); }
                for (int k = 0; k < got && k < TOPK; ++k) fprintf(stderr, " %d", idx[k]);
                fprintf(stderr, "%c", 10);
            }
        }
        for (int i = 0; i < d; ++i) out[(size_t)t * d + i] = 0.0f;
        in2_tk_zero += in2_now() - _zt;
        if (t == 0 && getenv("IN2_MOE_BATCH_VK") && up_hoisted && n_tok >= 2
            && (mv_tyd == GGML_TYPE_NVFP4 || mv_tyd == GGML_TYPE_Q2_0) && wubu_vk_iq_group_union) {
            const int TK = TOPK;
            /* Grown once and kept: this block runs at t==0 of EVERY layer, so allocating here meant ~50 MB
             * malloc'd and first-touched 24 times per prefill -- 1.2 GB of page-fault churn inside the hottest
             * path in the model, which is most of why the batched path measured 60 % slower than the default. */
            if (s_mv_cap < n_tok) {
                int *ni2 = (int *) realloc(s_mv_idx, sizeof(int) * (size_t) n_tok * TK);
                int *np2 = (int *) realloc(s_mv_pos, sizeof(int) * (size_t) n_tok * TK);
                float *na2 = (float *) realloc(s_mv_act, sizeof(float) * (size_t) n_tok * TK * DFF);
                float *ne2 = (float *) realloc(s_mv_eo, sizeof(float) * (size_t) n_tok * TK * d);
                float *ng2 = (float *) realloc(s_mv_gy, sizeof(float) * (size_t) n_tok * TK * 2 * DFF);
                if (ni2 && np2 && na2 && ne2 && ng2) {
                    s_mv_idx = ni2; s_mv_pos = np2; s_mv_act = na2; s_mv_eo = ne2; s_mv_gy = ng2; s_mv_cap = n_tok;
                }
            }
            mv_idx = s_mv_idx; mv_pos = s_mv_pos; mv_act = s_mv_act; mv_eo = s_mv_eo; mv_gy = s_mv_gy;
            mv_ok = (s_mv_cap >= n_tok && mv_idx && mv_pos && mv_act && mv_eo && mv_gy);
            int ne = 0;                                        /* entries packed contiguously, not n_tok x TK slots */
            /* ONE submission for the whole layer's gate_up, not one per token. Every (token, expert) pair is an entry;
             * `epos` names the ACTIVATION ROW for that entry, and all eight experts of a token read the same hidden row,
             * so n_pos is n_tok while n_entries is n_tok*TOPK. The lane already takes that shape
             * (wubu_vk_iq_group_union -> iq_begin_impl(idx, epos, n_entries, n_pos)), and it collapses n_tok fence round
             * trips into one: measured cost of a round trip on this part is 779 us, so at n=128 the per-token form pays
             * ~100 ms of pure waiting per layer. This is the fix ik_llama.cpp's Vulkan notes describe -- record the batch,
             * submit once, wait once -- applied per layer, which is where the dependency actually is. */
            for (int tt = 0; tt < n_tok && mv_ok; ++tt) {
                const int gt = up_got[tt];
                if (getenv("IN2_MOE_BATCH_DBG")) fprintf(stderr, "MVGT il=%d tt=%d gt=%d TK=%d\n", il, tt, gt, TK);
                if (gt <= 0 || gt > TK) { mv_ok = 0; break; }
                const int *it = up_idx + (size_t) tt * NE;
                for (int k = 0; k < gt; ++k) { mv_idx[ne] = it[k]; mv_pos[ne] = tt; ++ne; }   /* epos = token row */
            }
            if (mv_ok && ne > 0) {
                const int gu_rows = (int) (L->gate_up.info->dims[1] * L->gate_up.info->dims[2]);
                const int rbg = (int) gguf_raw_size(mv_tygu, d);
                int rg_ = 1;
                {   /* chunked at 256 positions: lane epos packs position in one byte (declines >255) */
                    static int *s_ep = NULL; static int s_ep_cap = 0;
                    if (s_ep_cap < ne) { free(s_ep); s_ep = (int *) malloc(sizeof(int) * (size_t) ne); s_ep_cap = s_ep ? ne : 0; }
                    int ebase = 0;
                    for (int tb = 0; tb < n_tok && rg_ > 0; tb += VK_LANE_MAX_POS) {
                        const int np = (n_tok - tb < VK_LANE_MAX_POS) ? (n_tok - tb) : VK_LANE_MAX_POS;
                        int eend = ebase;
                        while (eend < ne && mv_pos[eend] < tb + np) { s_ep[eend - ebase] = mv_pos[eend] - tb; ++eend; }
                        rg_ = wubu_vk_iq_group_union((int64_t) L->gate_up.file_offset,
                                wubu_inkling2_map_ptr_n(ctx, &L->gate_up, (size_t) gu_rows * (size_t) rbg), mv_tygu,
                                gu_rows, d, mv_idx + ebase, s_ep, eend - ebase, np, 2 * DFF,
                                x + (size_t) tb * (size_t) d, mv_gy + (size_t) ebase * (size_t) (2 * DFF));
                        ebase = eend;
                    }
                }
                if (getenv("IN2_MOE_BATCH_DBG")) fprintf(stderr, "MVG il=%d ty=%d ne=%d npos=%d rc=%d\n", il, mv_tygu, ne, n_tok, rg_);
                if (rg_ <= 0) mv_ok = 0;
                if (rg_ > 0 && getenv("IN2_MOE_CMP") && il == 0) {
                    /* Same row, same run, computed by the CPU path: the union's answer is only meaningful next to this. */
                    float ref[4] = { 0, 0, 0, 0 };
                    /* First row of the first pair, with the expert and the position it claims to belong to. This exists
                     * because I judged the magnitude wrong (12422) with no reference beside it -- an assumption, not a
                     * measurement. A reference for the same (expert, position) still has to come from somewhere that does
                     * not decline: the CPU entry returns -6 here and a plain single-entry lane call returns 0, so both
                     * routes to a reference need fixing before this number can be called wrong. */
                    fprintf(stderr, "CMP union il=0 pair0 ex=%d pos=%d y=%.6f %.6f %.6f %.6f\n",
                            mv_idx[0], mv_pos[0], (double) mv_gy[0], (double) mv_gy[1], (double) mv_gy[2], (double) mv_gy[3]);
                }
            }
            if (mv_ok) {
                for (int i = 0; i < ne; ++i) {
                    const float gsc = gs ? gs[mv_idx[i]] : 1.0f;
                    in2_expert_act_s(mv_gy + (size_t) i * 2 * DFF, mv_gy + (size_t) i * 2 * DFF + DFF, DFF,
                                     mv_act + (size_t) i * DFF, gsc);
                    mv_pos[i] = i;                          /* for the down, the activation row IS the pair index */
                }
            }
            if (mv_ok) {
                mv_ne = ne;
                const int dn_rows = (int) (L->down.info->dims[1] * L->down.info->dims[2]);
                const int rb = (int) gguf_raw_size(mv_tyd, DFF);
                int rc2 = 1;
                {   /* chunked at 256 entries (epos byte limit); mv_pos[i]==i here, so locals are chunk-relative */
                    static int *s_epd = NULL; static int s_epd_cap = 0;
                    if (s_epd_cap < mv_ne) { free(s_epd); s_epd = (int *) malloc(sizeof(int) * (size_t) mv_ne); s_epd_cap = s_epd ? mv_ne : 0; }
                    for (int eb = 0; eb < mv_ne && rc2 > 0; eb += VK_LANE_MAX_POS) {
                        const int np = (mv_ne - eb < VK_LANE_MAX_POS) ? (mv_ne - eb) : VK_LANE_MAX_POS;
                        for (int i2 = 0; i2 < np; ++i2) s_epd[i2] = i2;
                        rc2 = wubu_vk_iq_group_union((int64_t) L->down.file_offset,
                                wubu_inkling2_map_ptr_n(ctx, &L->down, (size_t) dn_rows * (size_t) rb), mv_tyd,
                                dn_rows, DFF, mv_idx + eb, s_epd, np, np, d,
                                mv_act + (size_t) eb * (size_t) DFF, mv_eo + (size_t) eb * (size_t) d);
                    }
                }
                if (rc2 > 0) mv_ready = 1; else mv_ok = 0;   /* 1 = submitted, 0 = declined (IN2_UNION_WHY names the line) */
                if (mv_ready && getenv("IN2_MV_PARITY")) {
                    /* Two-level parity on ONE entry: (1) is mv_act the same swiglu the CPU lane builds, and (2) does the
                     * card's down match a CPU dot over that same activation? That separates staging from kernel, which a
                     * logit delta cannot do. */
                    static int once;
                    if (!once) {
                        once = 1;
                        const int e0 = mv_idx[0];
                        float *gr = (float *) malloc(sizeof(float) * (size_t) 2 * DFF);
                        float *ar = (float *) malloc(sizeof(float) * (size_t) DFF);
                        float *oy = (float *) malloc(sizeof(float) * (size_t) d);
                        if (gr && ar && oy &&
                            in2_matvec_quant(ctx, &L->gate_up, (int64_t) e0 * 2 * DFF * d, x, 2 * DFF, d, gr) == WUBU_INKLING2_OK) {
                            const float gsc = gs ? gs[e0] : 1.0f;
                            for (int i = 0; i < 2 * DFF; ++i) gr[i] *= gsc;      /* the CPU lane's own order */
                            in2_expert_act(gr, gr + DFF, DFF, ar);
                            double mr = 0, sc = 0; long wi = -1;
                            for (int i = 0; i < DFF; ++i) {
                                const double dd = fabs((double) ar[i] - (double) mv_act[i]);
                                if (dd > mr) { mr = dd; wi = i; }
                                if (fabs((double) ar[i]) > sc) sc = fabs((double) ar[i]);
                            }
                            fprintf(stderr, "MVPACT il=%d e=%d maxabs=%.3e maxrel=%.3e at=%ld card=%.9g cpu=%.9g\n",
                                    il, e0, mr, sc > 0 ? mr / sc : 0.0, wi, wi >= 0 ? mv_act[wi] : 0.0,
                                    wi >= 0 ? ar[wi] : 0.0);
                            if (in2_matvec_quant(ctx, &L->down, (int64_t) e0 * d * DFF, ar, d, DFF, oy) == WUBU_INKLING2_OK) {
                                mr = 0; sc = 0; wi = -1;
                                for (int i = 0; i < d; ++i) {
                                    const double dd = fabs((double) oy[i] - (double) mv_eo[i]);
                                    if (dd > mr) { mr = dd; wi = i; }
                                    if (fabs((double) oy[i]) > sc) sc = fabs((double) oy[i]);
                                }
                                fprintf(stderr, "MVDN il=%d e=%d maxabs=%.3e maxrel=%.3e at=%ld card=%.9g cpu=%.9g\n",
                                        il, e0, mr, sc > 0 ? mr / sc : 0.0, wi, wi >= 0 ? mv_eo[wi] : 0.0,
                                        wi >= 0 ? oy[wi] : 0.0);
                            }
                        }
                        free(gr); free(ar); free(oy);
                    }
                }
                if (getenv("IN2_MOE_BATCH_DBG"))
                    fprintf(stderr, "MVB il=%d ne=%d rc=%d ready=%d\n", il, mv_ne, rc2, mv_ready);
            }
        }
        /* The batch result is folded in where every other lane folds it: the token body's own combine loop reads `eo`,
         * so this path fills `eo` and skips only the dot. Ending the body with `continue` here (the first attempt) skipped
         * the rest of the layer's work for that token and moved the logit from 23.2879 to 22.6991. */
        g_mv_eo = mv_eo; g_mv_on = mv_ready;

        /* Experts are independent, so the k loop is the natural parallel axis: with n_tok == 1 it is the only one
         * that gives a thread a whole contiguous expert block to stream, which is what this phase is bound by.
         * Each k writes its own g/act/eo slice, so nothing races, and the weighted sum stays a SERIAL loop in k
         * order - the same expression in the same order as the one-expert-at-a-time version, so the bits match. */
        /* Batched expert gate_up: gather the layer's active slabs and issue ONE matvec for all of them. Opt-in because
         * it changes the hottest loop in the model; the per-expert path below stays the default and the fallback. */
        if (getenv("IN2_MOE_BATCH") && got > 1) {
            const int ty_b = (L->gate_up.info) ? L->gate_up.info->ggml_type : -1;
            in2_gpu_init();
            /* ty19 (IQ1_S) added: six of the 88 expert tensors and the biggest ones. Its kernel dots floats, so the
             * activation is handed over unquantised, unlike the q8_K path the ty16/22 kernels want. */
            const int ty19_b = (ty_b == 19);
            /* IN2_LANE_SUB must be testable without the batch entry: this build's in2_gpu_init() is the no-CUDA stub, so
             * in2_gpu_state is -1 and every line below was unreachable -- the lane could not be measured at all. */
            if (getenv("IN2_LANE_SUB") || ((ty_b == 16 || ty_b == 22 || ty19_b) && in2_gpu_state == 1 && in2_gpu_batch_fn)) {
                const size_t rb_b = (size_t) gguf_raw_size(ty_b, d);
                const size_t wb_b = rb_b * (size_t) (2 * DFF);
                const void **srcs = (const void **) calloc((size_t) got, sizeof(void *));
                unsigned char *scr = (unsigned char *) malloc(wb_b * (size_t) got);
                float *gy = (float *) malloc((size_t) got * (size_t) (2 * DFF) * sizeof(float));
                if (getenv("IN2_PTRID") && il == 0)
                    fprintf(stderr, "LANE3 il=%d gy=%p out=%p w=%p ds=%p got=%d\n",
                            il, (void *)gy, (void *)out, (void *)w, (void *)ds, got);
                int okall = (srcs && scr && gy) ? 1 : 0;
                for (int k = 0; okall && k < got; ++k) {
                    size_t wbk = 0;
                    const unsigned char *sp = in2_expert_slab(ctx, &L->gate_up, (int64_t) idx[k] * 2 * DFF * d,
                                                              ty_b, d, 2 * DFF, scr + wb_b * (size_t) k, &wbk);
                    if (!sp || wbk != wb_b) okall = 0; else srcs[k] = sp;
                }
                if (okall) {
                    void *aq = ty19_b ? NULL : malloc(((size_t) d / in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */) * sizeof(in2_q8k_blk));
                    const int ab = ty19_b ? d * (int) sizeof(float) : (d / in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */) * (int) sizeof(in2_q8k_blk);
                    const void *act_b = ty19_b ? (const void *) (x + (size_t) t * d) : (const void *) aq;
                    if (aq || ty19_b) {
                        if (aq) in2_q8k_quantise(x + (size_t) t * d, d / in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */, (in2_q8k_blk *) aq);
                        int64_t ids[64];
                        if (got > 64) okall = 0;
                        for (int k = 0; okall && k < got; ++k) {
                            const int64_t eo = (int64_t) idx[k] * 2 * DFF * d;
                            ids[k] = L->gate_up.file_offset + ((eo == 0) ? 0 : gguf_raw_size(ty_b, eo));
                        }
                        if (okall) {
in2_moe_path[2]++; if (getenv("IN2_REACH")) fprintf(stderr, "REACH lane=2 il=%d\n", il);
                            int r1;
                            /* One submit per expert, ONE join per layer: exactly the configuration tools/gpu_res_layer
                             * measured at 0.541 ms/layer with 24/24 parity. The lane takes float activations, so the q8_K
                             * block pass above is only needed by the padded-stride batch entry this replaces. */
                            static void *ls_fn, *lj_fn;
                            if (!ls_fn) {
                                void *hm = in2_cuda_mod();
                                if (hm) {
                                    ls_fn = (void *) (size_t) GetProcAddress(hm, "wubu_cuda_lane_submit");
                                    lj_fn = (void *) (size_t) GetProcAddress(hm, "wubu_cuda_lane_join");
                                }
                            }
                            if (getenv("IN2_LANE_SUB") && ls_fn && lj_fn) {
                                {   static int warned = 0;
                                    if (!warned) { warned = 1;
                                        fprintf(stderr, "[LANE_SUB] UNVALIDATED: the lane runs and returns, but its tokens diverge from the CPU path at token 3 (220 41876 30911 -> 149876 220 36838). Numbers below are from a path that computes something else.\n"); } }
                                typedef int (*lsub_t)(int, long long, const void *, unsigned long long, const float *, int, float *, int);
                                typedef int (*ljoin_t)(void);
                                /* The lane refuses a type whose grid tables it lacks (-98 IQ1_S grid, -99 IQ2_XS tables).
                                 * Nobody had uploaded them on this path, so the first submit returned -1 and the whole lane
                                 * looked useless. Upload once, then submit. */
                                {
                                    static int up = 0;
                                    if (!up) {
                                        up = 1;
                                        void *hm = in2_cuda_mod();
                                        typedef int (*up1_t)(const void *);
                                        typedef int (*up2_t)(const void *, const void *);
                                        up1_t u1 = hm ? (up1_t) (void *) GetProcAddress(hm, "wubu_cuda_upload_iq1s") : NULL;
                                        up2_t u2 = hm ? (up2_t) (void *) GetProcAddress(hm, "wubu_cuda_lane_upload_iq2xs") : NULL;
                                        if (u1) u1((const void *) gguf_get_iq1s_grid());
                                        if (u2) u2((const void *) wubu_vecdot_iq2_xs_grid(), (const void *) wubu_vecdot_iq2_xs_signs());
                                    }
                                }
                                if (getenv("IN2_ACT_TRACE") && il == 0) { static int _an2=0; if (_an2++ < 2) {
                                    const float *xp = x + (size_t) t * d;
                                    fprintf(stderr, "ACT_LANE t=%d d=%d x=[%.5f %.5f %.5f %.5f]\n",
                                            t, d, xp[0], xp[1], xp[2], xp[3]); } }
                                if (getenv("IN2_GPU_TRACE") && il == 0 && srcs[0]) {
                                    wubu_in2_tensor_t zsh = L->gate_up; zsh.file_offset = 0;
                                    const char *base = (const char *) wubu_inkling2_map_ptr(ctx, &zsh);
                                    const long long got_off = base ? (long long) ((const char *) srcs[0] - base) : -1;
                                    const long long want_off = (long long) ids[0];
                                    fprintf(stderr, "LANE_OFFSET got=%lld want=%lld  %s\n", got_off, want_off,
                                            got_off == want_off ? "MATCH" : "*** OFFSET ERROR ***");
                                }
                                if (getenv("IN2_GPU_TRACE") && il == 0)
                                    fprintf(stderr, "LANE_ARGS ty=%d d=%d DFF=%d n_out=%d rb=%zu wb=%zu dims=[%lld,%lld,%lld] ident0=%lld\n",
                                            ty_b, d, DFF, 2 * DFF, rb_b, wb_b,
                                            (long long) L->gate_up.info->dims[0], (long long) L->gate_up.info->dims[1],
                                            (long long) L->gate_up.info->dims[2], (long long) ids[0]);
                                int ok2 = 1, first_bad = 0;
                                for (int k = 0; ok2 && k < got; ++k) {
                                    const int rk = ((lsub_t) ls_fn)(ty_b, (long long) ids[k], srcs[k],
                                                                    (unsigned long long) wb_b, x + (size_t) t * d, d,
                                                                    gy + (size_t) (2 * DFF) * k, 2 * DFF);
                                    if (rk != 0) { ok2 = 0; first_bad = rk; }
                                }
                                /* lane_join returns the NUMBER OF JOINED LANES, not 0 on success: treating its 8 as a
                                 * failure made a working lane look broken and cost an hour. Negative means error. */
                                if (ok2) { const int rj = ((ljoin_t) lj_fn)(); if (rj < 0) { ok2 = 0; first_bad = rj; } }
                                r1 = ok2 ? 0 : first_bad;
                                if (getenv("IN2_GPU_TRACE"))
                                    fprintf(stderr, "LANE_SUB il=%d got=%d rc=%d\n", il, got, r1);
                            } else
                                r1 = in2_gpu_moe_batch_res(ty_b, ids, srcs, got, wb_b, act_b, ab, gy, d, 2 * DFF);
                            if (r1 != 0 && !ty19_b)
                                okall = (in2_gpu_moe_batch(ty_b, srcs, got, wb_b, act_b, ab, gy, d, 2 * DFF) == 0);
                            else if (r1 != 0 && getenv("IN2_GPU_TRACE"))
                                fprintf(stderr, "MOE_BATCH ty19 refused rc=%d il=%d got=%d\n", r1, il, got);
                        }
                    } else okall = 0;
                    free(aq);
                }
                if (okall) {
                    int bad = 0;
                    if (getenv("IN2_MOE_CMP") && il == 0 && t == 0)
                        fprintf(stderr, "CMP pertok il=0 t=%d ex=%d got=%d y=%.6f %.6f %.6f %.6f\n",
                                t, up_idx[(size_t) t * NE], got, (double) gy[0], (double) gy[1], (double) gy[2], (double) gy[3]);
                    /* gy is the batched gate_up output and every expert's gk is copied from it, so a NaN there is
                     * upstream of the per-expert work. Report it per INTERLEAVED k, not per k: a stride that walks
                     * expert k out of expert k+1's slab shows up as the same index repeated across k. */
                    if (getenv("IN2_MOENAN")) {
                        int64_t first_bad = -1; int64_t nbad = 0;
                        for (int64_t i = 0; i < (int64_t)got * 2 * DFF; ++i)
                            if (!isfinite(gy[i])) { if (first_bad < 0) first_bad = i; ++nbad; }
                        /* The two values that enter the per-expert arithmetic from OUTSIDE it. w[] is the router's
                         * weight (the component that already built a NaN this session), dsc the expert scale. */
                        long bw = 0, bds = 0, bgs = 0;
                        for (int kk = 0; kk < got; ++kk) if (!isfinite(w[kk])) ++bw;
                        for (int kk = 0; kk < got; ++kk) {
                            const int e2 = idx[kk];
                            if (ds && !isfinite(ds[e2])) ++bds;
                            if (gs && !isfinite(gs[e2])) ++bgs;
                        }
                        if (bw || bds || bgs) fprintf(stderr, "WNAN il=%d got=%d bad_w=%ld bad_dsc=%ld bad_gsc=%ld\n",
                                                     il, got, bw, bds, bgs);
                        if (nbad) fprintf(stderr, "GYNAN il=%d got=%d bad=%lld of %lld first=%lld (expert=%lld off=%lld)\n",
                                          il, got, (long long)nbad, (long long)((int64_t)got * 2 * DFF),
                                          (long long)first_bad, (long long)(first_bad / (2 * DFF)),
                                          (long long)(first_bad % (2 * DFF)));
                    }
                    /* ty42 down projections of the whole layer, one submission, one synchronisation. Weights are resident
                     * by tensor offset, so after the first token the card crosses activations only. Gated because the only
                     * number that matters is the engine A/B. */
                    int dn_card = 0;
                    {
                        const int ty_dn = L->down.info ? L->down.info->ggml_type : -1;
                        /* The Vulkan lane has carried a Q2_0 GROUP entry since the q20 gate proved it 5.26x the CPU at n_pos=8,
                         * and the engine never called it: the only caller below asks for a CUDA symbol BY NAME, so on a box with
                         * no CUDA the entire down projection stays on the CPU -- REACH lane=5 never fires once in a full run.
                         * Wired here, opt-in until the A/B says otherwise. */
                        if (getenv("IN2_VK_DN") && (ty_dn == GGML_TYPE_Q2_0 || ty_dn == GGML_TYPE_NVFP4) && got > 1 && got <= 64) {
                            /* q20_group_m takes the TYPE, so one entry serves both down formats -- which is what the union path
                             * already noted ("ONE contract for both types"). The per-expert path (IN2_DN_LANE) proves the work
                             * can move (nvfp4 calls 16.7M -> 0) but pays a submission and a fence PER EXPERT behind an omp
                             * critical, and measured 5.78 vs 4.43 s median. This is the same move, once per visit. */
                            const size_t rb_dn = (size_t) gguf_raw_size(ty_dn, DFF);
                            const size_t dn_rows_tot = (size_t) NE * (size_t) d;
                            const unsigned char *db = wubu_inkling2_map_ptr_n(ctx, &L->down, dn_rows_tot * rb_dn);
                            if (db) {
                                const float *xs[64]; float *ys[64];
                                for (int k = 0; k < got; ++k) {
                                    const float *gsk = gy + (size_t) k * 2 * DFF;
                                    const float gsc = gs ? gs[idx[k]] : 1.0f;
                                    if (gsc == 1.0f) in2_expert_act(gsk, gsk + DFF, DFF, act + (size_t) k * DFF);
                                    else in2_expert_act_s(gsk, gsk + DFF, DFF, act + (size_t) k * DFF, gsc);
                                    xs[k] = act + (size_t) k * DFF;
                                    ys[k] = eo + (size_t) k * d;
                                }
                                const int rcd = wubu_vk_q20_group_m(L->down.file_offset, db, (int) dn_rows_tot, DFF,
                                                                    idx, got, d, 1, act, eo, ty_dn);
                                (void) xs; (void) ys;
                                if (rcd == 0) { dn_card = 1; in2_dn_vk_hits++; }
                                else if (getenv("IN2_DN_W")) fprintf(stderr, "VKDN declined rc=%d il=%d got=%d\n", rcd, il, got);
                            }
                        }
                        if (getenv("IN2_GPU_DN") && ty_dn == 42 && got > 1) {
                            extern int wubu_cuda_resident_q2_0_group(const long long *, const void *const *, int,
                                                                     unsigned long long, const float *, int, float *, int,
                                                                     int, int) __attribute__((weak));
                            in2_gpu_init();
                            if (in2_gpu_state == 1 && in2_gpu_q2_0_grp) {
                                long long ids[64];
                                const void *ws[64];
                                const size_t rb_d = (size_t) gguf_raw_size(42, DFF);
                                int okd = 1;
                                for (int k = 0; okd && k < got; ++k) {
                                    const int64_t eo = (int64_t) idx[k] * d * DFF;
                                    ids[k] = L->down.file_offset + ((eo == 0) ? 0 : gguf_raw_size(42, eo));
                                    const float *gsk = gy + (size_t) k * 2 * DFF;
                                    const float gsc = gs ? gs[idx[k]] : 1.0f;
                                    if (gsc == 1.0f) in2_expert_act(gsk, gsk + DFF, DFF, act + (size_t) k * DFF);
                                    else in2_expert_act_s(gsk, gsk + DFF, DFF, act + (size_t) k * DFF, gsc);
                                if (getenv("IN2_ACT_PROBE") && !getenv("IN2_ACT_DONE")) {
                                    extern int wubu_vk_act(const float *, const float *, int, int, int, float *);
                                    float *gub = (float *) malloc(sizeof(float) * (size_t) got * 2 * DFF);
                                    float *scb = (float *) malloc(sizeof(float) * (size_t) got);
                                    float *outb = (float *) malloc(sizeof(float) * (size_t) got * DFF);
                                    double md = 0.0, rel = 0.0;
                                    for (int k = 0; k < got; ++k) {
                                        memcpy(gub + (size_t) k * 2 * DFF, g + (size_t) k * 2 * DFF, sizeof(float) * 2 * DFF);
                                        /* g is ALREADY pre-scaled: in2_moe_expert_one folds gsc into gk in place (line 850) before
                         * calling in2_expert_act, so the activation is a pure s=1 nonlinearity on these values. */
                        scb[k] = 1.0f;
                                    }
                                    const double t0 = in2_now();
                                    const int rc = wubu_vk_act(gub, scb, DFF, got, 2 * DFF, outb);
                                    const double t1 = in2_now();
                                    for (size_t i = 0; i < (size_t) got * DFF; ++i) {
                                        const double a = act[i], b = outb[i], dd = fabs(a - b);
                                        if (dd > md) md = dd;
                                        if (fabs(a) > 1e-6 && dd / fabs(a) > rel) rel = dd / fabs(a);
                                    }
                                    fprintf(stderr, "ACTPROBE il=%d got=%d n=%d rc=%d max|d|=%.3e maxrel=%.3e (%.0f us)\n",
                                            il, got, DFF, rc, md, rel, (t1 - t0) * 1e6);
                                    setenv("IN2_ACT_DONE", "1", 1);
                                    free(gub); free(scb); free(outb);
                                }
                                    ws[k] = in2_expert_slab(ctx, &L->down, eo, 42, DFF, d, scr, &(size_t){0});
                                    if (!ws[k]) okd = 0;
                                }
                                if (okd) {
                                    const int rg = ((int (*)(const long long *, const void *const *, int, unsigned long long,
                                                             const float *, int, float *, int, int, int)) in2_gpu_q2_0_grp)(
                                        ids, ws, got, (unsigned long long) (rb_d * (size_t) d), act, DFF, eo, DFF, d, d);
                                    if (rg == 0) { dn_card = 1; if (getenv("IN2_REACH")) fprintf(stderr, "REACH lane=5 il=%d got=%d\n", il, got); }
                                    else if (getenv("IN2_GPU_TRACE")) fprintf(stderr, "DOWN42 refused rc=%d il=%d\n", rg, il);
                                }
                            }
                        }
                    }
                    if (dn_card) {
                        free((void *) srcs); free(scr); free(gy);
                        for (int k = 0; k < got; ++k) {
                            const int e = idx[k];
                            const float dsc = ds ? ds[e] : 1.0f;
                            const float *ok = eo + (size_t) k * d;
                            for (int i = 0; i < d; ++i) out[(size_t) t * d + i] += w[k] * ok[i] * dsc;
                        }
                        continue;
                    }
                    const int skip_dn = getenv("IN2_SKIP_DN") != NULL;
#ifdef _OPENMP
                    #pragma omp parallel for num_threads(wubu_in2_threads()) schedule(dynamic) reduction(|:bad)
#endif
                    for (int k = 0; k < got; ++k) {
                        const int e = idx[k];
                        const float gsc = gs ? gs[e] : 1.0f;
                        float *gk = g + (size_t) k * 2 * DFF;
                        float *ak = act + (size_t) k * DFF;
                        float *ok = eo + (size_t) k * d;
                        /* No scaled copy: read the group output in place and fold gsc into the activation. The
                         * only reason to materialise gk was the parity probe, which asks for it explicitly. */
                        {
                            const float *gsrc = gy + (size_t) k * 2 * DFF;
                            if (getenv("IN2_GRP_PARITY")) {
                                for (int i = 0; i < 2 * DFF; ++i) gk[i] = gsrc[i] * gsc;
                                in2_expert_act(gk, gk + DFF, DFF, ak);
                            } else if (gsc == 1.0f) {
                                in2_expert_act(gsrc, gsrc + DFF, DFF, ak);
                            } else {
                                in2_expert_act_s(gsrc, gsrc + DFF, DFF, ak, gsc);
                            }
                        }
                        if (il == 0 && getenv("IN2_DOWN_TYPE"))
                            fprintf(stderr, "DOWN ty=%d K=%d n_out=%d rb=%lld\n", L->down.info ? L->down.info->ggml_type : -1,
                                    DFF, d, (long long) gguf_raw_size(L->down.info ? L->down.info->ggml_type : 0, DFF));
                        /* IN2_SKIP_DN: timing probe only. Removing the dot (not the loop, not the memory traffic around
                         * it) prices the down projection in WALL by subtraction -- the accumulators above it are
                         * thread-time sums and have now produced three wrong conclusions in this ledger. Tokens are
                         * meaningless when this is set. */
                        if (skip_dn) { (void) ak; (void) ok; }
                        else if (mv_ready) {
                            memcpy(ok, mv_eo + ((size_t) t * TOPK + k) * d, sizeof(float) * (size_t) d);
                        }
                        else if (in2_matvec_quant(ctx, &L->down, (int64_t) e * d * DFF, ak, d, DFF, ok) != WUBU_INKLING2_OK) bad = 1;
                    }
                    free((void *) srcs); free(scr); free(gy);
                    if (bad) { rc = WUBU_INKLING2_ERR_IO; break; }
                    for (int k = 0; k < got; ++k) {
                        const int e = idx[k];
                        const float dsc = ds ? ds[e] : 1.0f;
                        const float *ok = eo + (size_t) k * d;
                        for (int i = 0; i < d; ++i) out[(size_t) t * d + i] += w[k] * ok[i] * dsc;
                    }
                    continue;
                }
                free((void *) srcs); free(scr); free(gy);
            }
        }
        /* IN2_MOE_SERIAL selects the other arrangement for the same arithmetic: experts one at a time, each with its
         * rows split across the pool (in2_matvec_quant_mt), instead of one expert per thread. tools/moe_bench measures
         * the row-split form at 0.211 ms/expert against 0.84 ms/expert for the per-thread form, so this is the A/B
         * that says whether the engine pays for the arrangement it uses. */
        if (!getenv("IN2_STAGE") && !getenv("IN2_MOE_SERIAL") && got > 1 && wubu_in2_threads() > 1) {
            const double _rg0 = in2_now();
            int bad = 0;
            /* ---- plan step 3: batch the down-projection across the layer's experts ---------------------------
             * Every expert's activation differs, so batching needs an act_stride -- which the multi entry now
             * has. One upload, one launch per expert on one stream, ONE join, instead of a synchronised call
             * inside the parallel loop. Measured cause of the 6% regression: the join sat in the loop, so eight
             * host threads took turns blocking while the GPU idled between launches. */
            const int ty_dn = (L->down.info) ? (int)L->down.info->ggml_type : -1;
            /* MEASURED FAILURE: the batched down projection (one join per layer) produced NaN logits
             * (argmax 0, mean|d| nan) at 1038 ms against 951 for the per-expert CPU loop, so it is disabled here
             * and the library entry stays unused until the NaN is understood. Hypothesis to check first: the
             * Standalone the entry is CORRECT: tools/iq2_gpu_ab.c --multi matches the CPU owner at n=1 (1.688e-07),
             * n=3 (1.207e-06) and n=3 again (2.110e-07), so the batch indexing and the act layout hypothesis are both
             * ruled out. Also ruled out: the shared-staging race (q_ax/q_oy/h_abp are __thread now, still NaN). What
             * is left is specific to how this lane builds its slab list, and it is not worth guessing at: the entry
             * stays unused until the engine-side difference is found by measurement, not by plausibility. */
            /* The NaN this entry produced is now understood at the kernel end: wubu_cuda_resident_q2_multi staged
             * abytes from xs[0] and trusted n contiguous rows. That is satisfied here (xs42[k] = act + k*DFF), so the
             * NaN had a different origin and the entry is enabled again to find out by measurement rather than keep a
             * disabled path with an unresolved story next to it. */
            /* Measured with the kernel's staging bug fixed and the ty42 gate in place: the batch still ends in NaN, and
             * IN2_GPU_MOE_DBG showed its own output rows are FINITE (nan_gpu=0 over 8 experts x 8 rows), so the entry
             * returns good values and the NaN enters where they are consumed. With the gate the speed advantage also
             * disappeared (1640 vs 1652 ms at 8 tokens), so there is nothing to ship until the consumer is understood.
             * Stays off; the diagnosis is in INKLING2-PARITY.md rather than in a guess. */
            /* The hoisted multi-expert down path already existed and was unreachable: q2b was a hardcoded 0, so the branch
             * below never ran and the down projection stayed on the CPU at 42.3 % of expert time. The down tensor here IS
             * type 42 (DOWN2 ty=42 K=1152 n_out=2304), which is exactly what wubu_cuda_resident_q2_multi handles. */
            /* MEASURED, NOT ENABLED. With q2b on (down type 42), the card takes the down projection and the expert block collapses:
             * PARTS share dn 42.3 % -> 20.6 %, expert thread-time 9.190 s -> 3.327 s. But IDS diverges at token 31 against the CPU
             * lane, so the answer is wrong -- consistent with the note above about a NaN entering at the consumer. Speed without
             * parity is not a result, so it stays behind a flag until the divergence is explained. */
            /* CORRECT since the -1 offset fix (IDS matches the CPU lane) but SLOWER: measured 5.4 s vs 3.6 s on a 64-token prefill,
             * because every call stages activations out and results back over pageable PCIe for a 2304x1152 product. Opt-in until the
             * activations stay resident on the device; correctness alone does not earn a default. */
            /* POLICY from the two-sided measurement (docs/INKLING2-BANDWIDTH-LEDGER.md): the card down is +5.2% on
             * mlp_moe for a 330-token prefill (12.301 -> 11.661 s, 2/3 interleaved rounds) and -8% on 128-token decode
             * (8.70 -> 8.00 tok/s, 3/3), because a single token cannot amortise the per-call activation staging. A switch
             * that helps one phase and hurts the other is a per-phase choice, not a global default: take the card for
             * prompt-sized batches, leave decode on the CPU. IN2_DOWN_CARD forces on, IN2_NO_DOWN_CARD forces off,
             * IN2_DOWN_NTOK moves the crossover.
             *
             * The crossover was then measured rather than assumed (interleaved, alternating, total wall time):
             *   40 tok  card 6.6-7.8 s   cpu 5.7-6.0 s   -> CPU 3/3
             *   64 tok  card 7.9-8.2 s   cpu 7.0-7.5 s   -> CPU 3/3
             *  128 tok  card 11.6-11.8   cpu 11.3        -> CPU 2/2
             *  192 tok  card 14.8-15.4   cpu 14.7-15.3   -> tie
             *  330 tok  card 22.6-23.9   cpu 23.6-24.0   -> card 2/3
             * So the default is 200: everything at or below the measured tie stays on the CPU, and only batches that
             * measured a win take the card. */
            /* RE-MEASURED 2026-12-05 with the shader fixes in place, same logits, one pair each: 128 tok cpu 12.487 vs card
             * 13.876; 256 tok cpu 22.105 vs card 22.694; 512 tok cpu 41.480 vs card 44.007. The CPU wins at every size --
             * the 200-token gate was taking a path that is 2.6-6% SLOWER than the one it gated out, so it is disabled by
             * default. IN2_DOWN_NTOK / IN2_DOWN_CARD still force it for measurement. It also routes to
             * wubu_cuda_resident_*, and CUDA is not a backend here. */
            const int dn_card_ntok = getenv("IN2_DOWN_NTOK") ? atoi(getenv("IN2_DOWN_NTOK")) : (1 << 28);
            const int q2b = (ty_dn == 42) &&
                            (getenv("IN2_DOWN_CARD") ||
                             (n_tok >= dn_card_ntok && !getenv("IN2_NO_DOWN_CARD")));
            /* NVFP4 (type 40) down layers: 36 B per 64 values, twice the bytes of the Q2_0 layers, and they had no card path at all
             * until wubu_cuda_resident_nvfp4_multi (proven at rel 7.6e-08 against dequantize_row_nvfp4). Same per-expert shape as
             * the Q2_0 path -- only the symbol and the block size differ, both taken from ty_dn. */
            /* ...but NOT when IN2_DN_VK is in play: that switch turns the Q2_0 layers into a Vulkan kernel worth 0.04 ms a
             * call, and leaving the ty40 layers on the CUDA NVFP4 entry then costs more than the Q2_0 layers gain (its
             * thread mapping runs this shape at 6 GB/s and it synchronises per call -- 12 layers x ~1.1 ms). Measured:
             * with both on, the moe phase is 82.6 ms a token against 69.2 all-CPU; the CUDA half is the regression. */
            /* ty=40 is NVFP4 and its multi-expert path is the CUDA one, so IN2_DOWN_CARD must not turn it on: the
             * flag is documented as the Vulkan down, and on a machine where the dlopen'd CUDA module is the slow/broken
             * one this silently handed every ty=40 layer to it. That is what poisoned the run from layer 5 onward --
             * eo came back as -264860 for a row whose CPU answer is -7.31, and the NaN spread from there. The card path
             * for ty=40 is CUDA's opt-in (IN2_DN_CUDA), not this flag's. */
            /* VULKAN ONLY: this used to require IN2_DN_CUDA, which does not exist any more, so the nvfp4 down projection
             * could never reach a card and stayed on the CPU at 17.6 M single-row calls per 64-token prefill. The Vulkan
             * union launch takes the same arguments the CUDA entry took. IN2_NO_DN_VK restores the CPU loop for an A/B. */
            const int nv4b = (ty_dn == 40) && getenv("IN2_DN_UNION_VK");   /* opt-in: declines at VK_LANE_MAX_POS=4 */
            const double _g0 = in2_now();
            in2_moe_card_n = 0;
            in2_moe_card_open = 0;
            if (getenv("IN2_ROLEORD")) {
                double _h = 0.0;
                for (int _i = 0; _i < d; ++_i) _h += (double) x[(size_t) t * d + _i] * (double) (_i & 15);
                fprintf(stderr, "ROLE il=%d nt_calls=%ld xh=%.6f\n", il, in2_nt_calls, _h);
            }
            if (getenv("IN2_CALLT")) fprintf(stderr, "CALLT il=%d t=%d n_tok=%d\n", il, t, n_tok);
            /* TIMING ONLY (IN2_GOT_CAP): dispatch fewer experts than the layer needs, so the kernel's cost can be
             * separated into fixed overhead and per-expert work. Output is wrong by construction when the cap bites. */
            const int got_cap = getenv("IN2_GOT_CAP") ? atoi(getenv("IN2_GOT_CAP")) : got;
            const int got_eff = (got_cap > 0 && got_cap < got) ? got_cap : got;
            int grp_ok;
            if (up_hoisted && !up_ok && t == 0 && got > 0 && got <= 8) {
                const int stride = got * 2 * DFF;
                const size_t need = sizeof(float) * (size_t) n_tok * (size_t) stride;
                if (up_Gn < need) { free(up_G); up_G = (float *) malloc(need); up_Gn = up_G ? need : 0; }
                if (up_G) {
                    /* sized to the prompt: n_tok*got entries, which is 2640 at 330 tokens */
                    static int *ents = NULL, *epos_u = NULL; static int ent_cap = 0;
                    if (ent_cap < n_tok * got) {
                        int *ne = (int *) realloc(ents, sizeof(int) * (size_t) n_tok * (size_t) got);
                        int *np = (int *) realloc(epos_u, sizeof(int) * (size_t) n_tok * (size_t) got);
                        if (ne && np) { ents = ne; epos_u = np; ent_cap = n_tok * got; }
                    }
                    if (ent_cap < n_tok * got) { /* leave up_ok 0 and fall through */ }
                    for (int tt = 0; tt < n_tok && ent_cap >= n_tok * got; ++tt)
                        for (int k = 0; k < got; ++k) { ents[tt * got + k] = up_idx[(size_t) tt * NE + k]; epos_u[tt * got + k] = tt; }
                    if (ent_cap < n_tok * got) goto union_skip;
                    /* ONE launch per <=VK_MULTI_MAX positions. `n_pos` is the number of rows quant_act_at walks, and the
                     * lane's staging buffers hold exactly VK_MULTI_MAX of them -- handing it a whole prompt is what
                     * overran them at n_pos=15 and produced the prefill cliff. Chunk the visit instead: same entries, same
                     * arithmetic, one submission per chunk of positions. The lane declines anything above its own limit
                     * rather than clamping, so if this constant ever drifts from the lane's the path falls back to the CPU
                     * instead of corrupting. llama.cpp's equivalent is n_ubatch (512 tokens per graph run), sliced and run
                     * serially; ours is bounded by these buffers, which is why the constant is the thing to raise next. */
                    const int vk_multi = 64;   /* mirrors the lane VK_MULTI_MAX; the lane declines above its own limit */
                    up_stride = stride;
                    up_ok = 1;
                    for (int base = 0; base < n_tok && up_ok; base += vk_multi) {
                        const int np = (n_tok - base < vk_multi) ? (n_tok - base) : vk_multi;
                        for (int tt = 0; tt < np; ++tt)
                            for (int k = 0; k < got; ++k) {
                                ents[tt * got + k] = up_idx[(size_t) (base + tt) * NE + k];
                                epos_u[tt * got + k] = tt;
                            }
                        up_ok = in2_moe_gpu_group_u(ctx, &L->gate_up, ents, got, x + (size_t) base * (size_t) d,
                                                    up_G + (size_t) base * (size_t) stride, d, 2 * DFF,
                                                    L->gate_up.info ? L->gate_up.info->ggml_type : -1,
                                                    epos_u, np * got, np);
                    }
                    if (getenv("IN2_FANOUT") && il < 3) {
                        /* Tokens per expert is the number that decides whether a per-expert GEMM can be used at all: the f16
                         * kernel declines below nn=256, so an expert seen by 16 tokens cannot be served by it no matter how
                         * fast it is. Computed from up_idx over ALL tokens, not from `ents`, which the chunk loop rewrites. */
                        static int fcnt[1024];
                        for (int i = 0; i < 1024; ++i) fcnt[i] = 0;
                        for (int tt = 0; tt < n_tok; ++tt)
                            for (int k = 0; k < got; ++k) {
                                const int e = up_idx[(size_t) tt * NE + k];
                                if (e >= 0 && e < 1024) ++fcnt[e];
                            }
                        int dist = 0, mx = 0;
                        for (int i = 0; i < 1024; ++i) if (fcnt[i]) { ++dist; if (fcnt[i] > mx) mx = fcnt[i]; }
                        fprintf(stderr, "FANOUT il=%d entries=%d distinct=%d max_per_expert=%d mean=%.2f\n",
                                il, n_tok * got, dist, mx, dist ? (double) (n_tok * got) / (double) dist : 0.0);
                    }
                    if (getenv("IN2_UNION")) fprintf(stderr, "UNION il=%d entries=%d n_pos=%d ok=%d chunks=%d\n",
                                                     il, n_tok * got, n_tok, up_ok, (n_tok + vk_multi - 1) / vk_multi);
                    /* Real-routing load balance: how many tokens each expert actually serves. This is the factor a grouped
                     * MoE GEMM divides weight traffic by -- NOT the prompt length -- so it decides whether the fix is worth
                     * 10x or 330x. One report per process. */
                    if (getenv("IN2_GROUP_DBG") && !getenv("IN2_GROUP_DBG_DONE")) {
                        static int picks_buf[4096 * 8];
                        static int cnt[1024], off[1025], ord[4096 * 8], pr[4096 * 8];
                        const int npk = n_tok * TOPK;
                        if (npk <= 4096 * 8 && NE <= 1024) {
                            for (int tt = 0; tt < n_tok; ++tt)
                                for (int k = 0; k < TOPK; ++k) picks_buf[tt * TOPK + k] = up_idx[(size_t) tt * NE + k];
                            const int placed = wubu_moe_group_pairs(n_tok, TOPK, picks_buf, NE, cnt, off, ord, pr);
                            int touched = 0, mx = 0; long long placed_ll = 0;
                            for (int e = 0; e < NE; ++e) { if (cnt[e]) ++touched; if (cnt[e] > mx) mx = cnt[e]; placed_ll += cnt[e]; }
                            fprintf(stderr, "GROUP n_tok=%d TOPK=%d NE=%d placed=%d touched=%d max_group=%d avg=%d/%d=%.2f\n",
                                    n_tok, TOPK, NE, placed, touched, mx, (int) placed_ll, touched,
                                    touched ? (double) placed_ll / (double) touched : 0.0);
                            setenv("IN2_GROUP_DBG_DONE", "1", 1);
                        }
                    }
                    union_skip: ;
                }
            }
            if (getenv("IN2_MOE_IDS")) {
                fprintf(stderr, "MOEIDS L%d t%d got=%d", il, t, got);
                for (int q_ = 0; q_ < got; ++q_) fprintf(stderr, " %d", idx[q_]);
                fprintf(stderr, "\n");
            }
            int chain_done = 0;
            if (up_ok && up_G)
                { memcpy(g, up_G + (size_t) t * (size_t) up_stride, sizeof(float) * (size_t) up_stride); grp_ok = 1; }
            else
                {
                if (!getenv("IN2_NO_MOE_CHAIN") && !getenv("IN2_VK_SPLIT") && got > 0 && got <= 8)
                                        chain_done = in2_moe_chain_visit(ctx, L, idx, got, x + (size_t) t * d, gs, eo, d, DFF);
                if (getenv("IN2_MOE_CHAIN"))
                    fprintf(stderr, "CHAIN il=%d t=%d got=%d done=%d\n", il, t, got, chain_done);
                if (chain_done) { grp_ok = 1; in2_moe_card_n = 0; in2_moe_card_open = 0; }
                else grp_ok = in2_moe_gpu_group(ctx, &L->gate_up, idx, got_eff, x + (size_t) t * d, g, d, 2 * DFF,
                                               L->gate_up.info ? L->gate_up.info->ggml_type : -1);
                if (getenv("IN2_GOT_DBG"))
                    fprintf(stderr, "GOTCALL il=%d t=%d got=%d got_eff=%d ty=%d ok=%d\n", il, t, got, got_eff,
                            L->gate_up.info ? L->gate_up.info->ggml_type : -1, grp_ok);
            }
            in2_w_card += in2_now() - _g0;   /* the visit itself, fence wait included */
            /* Two passes over one expert body. The card is already working (begin() left the submission open), so the CPU
             * takes the experts the card did NOT take; then collect, then finish the card's experts with their activation
             * and down projection. Splitting the visit in half is what makes the card's latency invisible instead of eight
             * idle threads -- with IN2_VK_SPLIT unset this is exactly one pass over all `got` experts, as before. */
            /* dn arena (7h): ty42 Q2_0 down slabs resident in the carved arena; resident experts GPU, rest CPU. */
            const int arena_on = !getenv("IN2_NO_ARENA") && L->down.info && L->down.info->ggml_type == 42 &&
                                 got >= 1 && got <= 8 && wubu_vk_q20_arena_init(d, DFF);
            const int dn_defer = !chain_done && !g_mv_on && !q2b && L->down.info && got >= 1 && got <= 64 &&
                                   (L->down.info->ggml_type == 40 || arena_on); /* GPU dn default (cpu-stinky crash order) */
            g_dn_defer = dn_defer;
            const in2_moe_xargs xa = { ctx, L, idx, got, d, DFF, q2b, il, (int64_t) t, x, g, act, eo, gs };
            const int card_n = grp_ok ? in2_moe_card_n : 0;
            if (getenv("IN2_CARDN")) { in2_cardn_card += card_n; in2_cardn_got += got; ++in2_cardn_calls; if (!card_n) ++in2_cardn_zero;
                static long s_card, s_got, s_zero; s_card += card_n; s_got += got; if (!card_n) ++s_zero;
                fprintf(stderr, "CARDN il=%d t=%d got=%d card=%d cpu=%d\n", il, t, got, card_n, got - card_n);
                static int done; if (!done && s_got > 0 && il == 23 && t == 0) { done = 1; } }

#ifdef _OPENMP
            #pragma omp parallel for num_threads(wubu_in2_threads()) schedule(dynamic) reduction(|:bad)
#endif
            /* When the chain answered, every expert is finished: starting this loop at card_n (= 0) would recompute all
             * eight on the CPU and overwrite the card's answers -- measured as a chain whose parity probe read exactly
             * zero because it was comparing the CPU result with itself, and which bought no speed at all. */
            for (int k = chain_done ? got : card_n; k < got; ++k) in2_moe_expert_one(&xa, k, 0, &bad);
            const int kn = card_n < got ? card_n : got;
            if (!chain_done && card_n > 0) {
                /* Split only: the submission is still open, so wait here. In the plain case wubu_vk_iq_group() collected
                 * already and there is nothing owed -- but the experts still need their activation and down projection. */
                { const double _k0 = in2_now();
                  if (in2_moe_card_open && !wubu_vk_iq_group_collect(g)) bad = 1;
                  in2_tk_coll += in2_now() - _k0; ++in2_coll_n; }
#ifdef _OPENMP
                #pragma omp parallel for num_threads(wubu_in2_threads()) schedule(dynamic) reduction(|:bad)
#endif
                for (int k = 0; k < kn; ++k) in2_moe_expert_one(&xa, k, 1, &bad);
            }
            if (dn_defer) {
                /* One grouped down for the whole visit: position k = expert k's activation bank.
                 * Declines fall back to the CPU dot per expert (the pre-batch behaviour). */
                g_dn_defer = 0;
                const unsigned char *vbase = wubu_inkling2_map_ptr(ctx, &L->down);
                const int64_t vrows = (L->down.info->n_dims >= 3) ? (L->down.info->dims[1] * L->down.info->dims[2]) : L->down.info->dims[1];
                int epos[64];
                for (int k = 0; k < got; ++k) epos[k] = k;
                int okb = 0;
                if (in2_exact_lane()) {
                    /* exact lane: f32 grouped down -- dequant each expert slab, f32 dot. The in2_matvec_quant /
                     * wubu_vk_iq_group_union paths below are quantized and ungated by the exact knobs; that was
                     * the residual ~7.9e-4 on the n_tok>1 real model (the grouped down is the default path,
                     * not the opt-in in2_moe_batch). */
                    static _Thread_local float *g_dn_g;
                    static _Thread_local size_t g_dn_g_cap;
                    if (g_dn_g_cap < (size_t)d * (size_t)DFF) {
                        free(g_dn_g);
                        g_dn_g = (float *)malloc((size_t)d * (size_t)DFF * sizeof(float));
                        g_dn_g_cap = g_dn_g ? (size_t)d * (size_t)DFF : 0;
                    }
                    if (g_dn_g) {
                        int badg = 0;
                        for (int k = 0; k < got; ++k) {
                            if (in2_dequant_slice(ctx, &L->down, (int64_t)idx[k] * d * DFF, (int64_t)d * DFF, g_dn_g) != WUBU_INKLING2_OK) { badg = 1; break; }
                            in2_matvec(g_dn_g, act + (size_t)k * DFF, DFF, d, eo + (size_t)k * d);
                        }
                        if (badg) bad = 1; else okb = 1;
                    } else bad = 1;
                } else if (arena_on && vbase) {
                    /* Strata Phase-3 shape: resident slabs dispatch on GPU (one CB, one submit per visit),
                     * misses fill-or-CPU. Fill is thin-pack + staged copy (~0.56ms steady), bounded by arena slots. */
                    static float *s_act, *s_eo;
                    if (!s_act) { s_act = malloc(sizeof(float) * 8 * DFF); s_eo = malloc(sizeof(float) * 8 * d); }
                    const size_t slab_bytes = (size_t) d * (DFF / 64) * 18;
                    int64_t keys2[8]; int resi[8]; int nres = 0;
                    {   /* batched fill (one CB + one wait per visit); decline -> per-expert fill/CPU as before */
                        int64_t mkeys[8]; const void *mraws[8]; int mk[8], nmiss = 0;
                        for (int k = 0; k < got; ++k) {
                            const int64_t key = ((int64_t) L->down.file_offset << 8) | (int64_t) (idx[k] & 0xff);
                            if (wubu_vk_q20_arena_slot(key) >= 0) { keys2[nres] = key; resi[nres] = k; ++nres; }
                            else { mkeys[nmiss] = key; mraws[nmiss] = vbase + (size_t) idx[k] * slab_bytes; mk[nmiss] = k; ++nmiss; }
                        }
                        int mslots[8]; int filled = 0;
                        if (nmiss > 0 && wubu_vk_q20_arena_fill_batch(mkeys, mraws, nmiss, mslots)) filled = 1;
                        for (int i = 0; i < nmiss; ++i) {
                            int sl = filled ? mslots[i] : wubu_vk_q20_arena_fill(mkeys[i], mraws[i]);
                            if (sl >= 0) { keys2[nres] = mkeys[i]; resi[nres] = mk[i]; ++nres; }
                        }
                    }
                    int resmask = 0;
                    if (nres > 0) {
                        for (int i2 = 0; i2 < nres; ++i2) memcpy(s_act + (size_t) i2 * DFF, act + (size_t) resi[i2] * DFF, sizeof(float) * DFF);
                        if (wubu_vk_q20_arena_run(keys2, s_act, s_eo, nres)) {
                            for (int i2 = 0; i2 < nres; ++i2) { memcpy(eo + (size_t) resi[i2] * d, s_eo + (size_t) i2 * d, sizeof(float) * d); resmask |= 1 << resi[i2]; }
                            okb = 1;
                        }
                    }
                    for (int k = 0; k < got; ++k) {
                        if (resmask & (1 << k)) continue;
                        if (in2_matvec_quant(ctx, &L->down, (int64_t) idx[k] * d * DFF, act + (size_t) k * DFF, d, DFF, eo + (size_t) k * d) != WUBU_INKLING2_OK) bad = 1;
                    }
                    (void) okb;
                } else {
                    if (vbase && wubu_vk_iq_group_union(L->down.file_offset, vbase, 40, (int) vrows, DFF, idx, epos, got, got, d, act, eo)) okb = 1;
                    if (!okb) {
                        for (int k = 0; k < got; ++k)
                            if (in2_matvec_quant(ctx, &L->down, (int64_t) idx[k] * d * DFF, act + (size_t) k * DFF, d, DFF, eo + (size_t) k * d) != WUBU_INKLING2_OK) bad = 1;
                    }
                }
            }
            /* Chain parity gate: the CPU path for the same expert/position/weights is the oracle. Walk every expert
             * until the first visit that disagrees, so the report names WHERE the chain stops matching, not just that
             * it eventually does. */
            if (getenv("IN2_CHAIN_ACT") && chain_done && grp_ok) {
                extern int wubu_vk_chain_dump(float *, float *, int, int, int) __attribute__((weak));
                static int seen;
                if (seen < 6 && wubu_vk_chain_dump) {
                    ++seen;
                    float *gb = (float *) malloc(sizeof(float) * (size_t) got * 2 * DFF);
                    float *ab = (float *) malloc(sizeof(float) * (size_t) got * DFF);
                    float *cb = (float *) malloc(sizeof(float) * (size_t) DFF);
                    if (gb && ab && cb && wubu_vk_chain_dump(gb, ab, got, 2 * DFF, DFF)) {
                        for (int k = 0; k < 2; ++k) {
                            in2_expert_act_s(gb + (size_t) k * 2 * DFF, gb + (size_t) k * 2 * DFF + DFF, DFF, cb,
                                             gs ? gs[k] : 1.0f);
                            double mr = 0.0; long w2 = -1;
                            for (int i2 = 0; i2 < DFF; ++i2) {
                                const double a2 = ab[(size_t) k * DFF + i2], b2 = cb[i2];
                                const double den = fabs(b2) > 1e-30 ? fabs(b2) : 1.0;
                                const double r2 = fabs(a2 - b2) / den;
                                if (r2 > mr) { mr = r2; w2 = i2; }
                            }
                            fprintf(stderr, "CHAINACT il=%d t=%d k=%d maxrel=%.3e at=%ld card=%.9g cpu=%.9g g0=%.9g\n",
                                    il, t, k, mr, w2, w2 >= 0 ? ab[(size_t) k * DFF + w2] : 0.0,
                                    w2 >= 0 ? cb[w2] : 0.0, gb[(size_t) k * 2 * DFF]);
                        }
                    }
                    {   /* Which rows did the down kernel actually multiply? The chain's answer against CPU dots over the
                         * rows the expert names (idx*n_out) and over the tensor's first rows. */
                        extern void dot_row_q2_0(const unsigned char *, const float *, long, float *);
                        const int dn_rows_tot = (int) (L->down.info->dims[1] * L->down.info->dims[2]);
                        const int rb = (int) gguf_raw_size(42, DFF);
                        const unsigned char *d0 = wubu_inkling2_map_ptr_n(ctx, &L->down, (size_t) dn_rows_tot * rb);
                        if (d0) {
                            for (int k = 0; k < 2; ++k) {
                                const long rown = (long) idx[k] * d;
                                const unsigned char *er = d0 + (size_t) rown * rb;
                                double mr = 0.0; long wi = -1; int badr = 0;
                                for (int r = 0; r < d; ++r) {
                                    float v = 0;
                                    dot_row_q2_0(er + (size_t) r * rb, ab + (size_t) k * DFF, DFF, &v);
                                    const double a2 = eo[(size_t) k * d + r], b2 = v;
                                    if (!isfinite(a2) || a2 == 0.0f) ++badr;
                                    const double den = fabs(b2) > 1e-30 ? fabs(b2) : 1.0;
                                    const double rr = fabs(a2 - b2) / den;
                                    if (rr > mr) { mr = rr; wi = r; }
                                }
                                fprintf(stderr, "CHAINDNROW il=%d y=%d k=%d idx=%d maxrel=%.3e at=%ld chain=%.9g cpu=%.9g zeros=%d\n",
                                        il, seen, k, idx[k], mr, wi, wi >= 0 ? eo[(size_t) k * d + wi] : 0.0,
                                        wi >= 0 ? ({ float _v = 0; dot_row_q2_0(er + (size_t) wi * rb, ab + (size_t) k * DFF, DFF, &_v); _v; }) : 0.0, badr);
                            }
                        }
                    }
                    free(gb); free(ab); free(cb);
                }
            }
            if (getenv("IN2_CHAIN_PROBE") && chain_done && grp_ok) {
                static int visits, mism;
                if (visits < 400 && mism < 4) {
                    ++visits;
                    float *eo2 = (float *) malloc(sizeof(float) * (size_t) got * (size_t) d);
                    if (eo2) {
                        for (int k = 0; k < got; ++k) {
                            int bad2 = 0;
                            const in2_moe_xargs xa2 = { ctx, L, idx, got, d, DFF, q2b, il, (int64_t) t, x, g, act, eo2, gs };
                            in2_moe_expert_one(&xa2, k, 0, &bad2);
                            double mr = 0.0; long worst = -1;
                            for (long i2 = 0; i2 < (long) d; ++i2) {
                                const double a = eo[(size_t) k * d + i2], b = eo2[(size_t) k * d + i2];
                                const double den = fabs(b) > 1e-30 ? fabs(b) : 1.0;
                                const double r = fabs(a - b) / den;
                                if (r > mr) { mr = r; worst = i2; }
                            }
                            if (mr > 0.0) {
                                ++mism;
                                fprintf(stderr, "CHAINPROBE il=%d t=%d k=%d idx=%d maxrel=%.3e at=%ld chain=%.9g cpu=%.9g\n",
                                        il, t, k, idx[k], mr, worst,
                                        worst >= 0 ? eo[(size_t) k * d + worst] : 0.0,
                                        worst >= 0 ? eo2[(size_t) k * d + worst] : 0.0);
                            }
                        }
                        free(eo2);
                    }
                }
            }
            /* A/B dump: the visit's eight expert outputs, so the chain and the engine's own path can be compared on the
             * same data instead of against the CPU int8 fallback (which is not an oracle for the IQ2 card path). */
            if (getenv("IN2_MOE_DUMP") && t == 0) {
                static FILE *_f; static int opened;
                if (!opened) { opened = 1; _f = fopen(getenv("IN2_MOE_DUMP"), "wb"); }
                if (_f) { fwrite(eo, sizeof(float), (size_t) got * (size_t) d, _f); fflush(_f); }
            }
            in2_tk_region += in2_now() - _rg0;
            /* Parity gate for the on-card activation: the very array the down projection is about to consume (act[])
             * is the oracle, so this compares the shader against the engine's own activation and not against a
             * transcription of the formula. */
            if (getenv("IN2_ACT_PROBE") && !getenv("IN2_ACT_DONE") && g && act) {
                extern int wubu_vk_act(const float *, const float *, int, int, int, float *);
                float *gub = (float *) malloc(sizeof(float) * (size_t) got * 2 * DFF);
                float *scb = (float *) malloc(sizeof(float) * (size_t) got);
                float *outb = (float *) malloc(sizeof(float) * (size_t) got * DFF);
                if (gub && scb && outb) {
                    double md = 0.0, rel = 0.0;
                    for (int k = 0; k < got; ++k) {
                        memcpy(gub + (size_t) k * 2 * DFF, g + (size_t) k * 2 * DFF, sizeof(float) * 2 * DFF);
                        scb[k] = 1.0f;   /* g is pre-scaled in place at line 850; s here would scale twice */
                    }
                    const double t0 = in2_now();
                    const int rc = wubu_vk_act(gub, scb, DFF, got, 2 * DFF, outb);
                    const double t1 = in2_now();
                    double tw = 0.0;
                    for (int wr_ = 0; wr_ < 4; ++wr_) {   /* warm: the first call pays alloc + pipeline creation */
                        const double w0 = in2_now();
                        wubu_vk_act(gub, scb, DFF, got, 2 * DFF, outb);
                        tw += (in2_now() - w0) * 1e6 / 4.0;
                    }
                    fprintf(stderr, "ACTTIME cold %.0f us | warm %.0f us for %d x %d elements\n",
                            (t1 - t0) * 1e6, tw, got, DFF);
                    for (size_t i = 0; i < (size_t) got * DFF; ++i) {
                        const double a = act[i], b = outb[i], dd = fabs(a - b);
                        if (dd > md) md = dd;
                        if (fabs(a) > 1e-6 && dd / fabs(a) > rel) rel = dd / fabs(a);
                    }
                    fprintf(stderr, "ACTPROBE il=%d got=%d n=%d rc=%d max|d|=%.3e maxrel=%.3e (%.0f us)\n",
                            il, got, DFF, rc, md, rel, (t1 - t0) * 1e6);
                    fprintf(stderr, "ACTSAMP s=%.4f in gate %.4f up %.4f | cpu %.6f gpu %.6f | tail gpu %.6f cpu %.6f\n",
                            (double) scb[0], (double) gub[0], (double) gub[DFF], (double) act[0], (double) outb[0],
                            (double) outb[(size_t) got * DFF - 1], (double) act[(size_t) got * DFF - 1]);
                    setenv("IN2_ACT_DONE", "1", 1);
                }
                free(gub); free(scb); free(outb);
            }
            if (q2b || nv4b) {
                if (getenv("IN2_DN_W")) { static int o_; if (o_ < 2) { ++o_; fprintf(stderr, "DNBLOCK enter ty_dn=%d q2b=%d nv4b=%d got=%d\n", ty_dn, q2b, nv4b, got); } }
                const double _st0 = in2_now();
                const int64_t rb_dn = gguf_raw_size(ty_dn, DFF);
                const unsigned long long wb_dn = (unsigned long long)rb_dn * (unsigned long long)d;
                long long ids42[32];
                const void *ws42[32];
                unsigned long long wbs42[32];
                const float *xs42[32];
                float *ys42[32];
                int ok42 = (rb_dn > 0);
                for (int k = 0; k < got && ok42; ++k) {
                    const int e = idx[k];
                    wubu_in2_tensor_t sh = L->down;
                    /* gguf_raw_size(ty, 0) returns -1, so an expert at element offset 0 must add 0 rather than the
                     * result of the call. Without this guard expert 0 is addressed at base-1: one byte early, which
                     * shifts every 18-byte Q2_0 block by one byte and turns the f16 scale fields into random bits.
                     * 2.46% of those random fields have an all-ones exponent (1/32 from five exponent bits), the
                     * device propagates them through __half2float as NaN while the host f16_to_f32 maps exponent 31
                     * to 0 -- so the card read NaN and the CPU read a calm, finite, wrong-by-one-byte number. The
                     * exact same guard already exists in the ty19 branch above; this path was written without it. */
                    const int64_t eoff_dn = (int64_t)e * d * DFF;
                    sh.file_offset = L->down.file_offset + (eoff_dn == 0 ? 0 : gguf_raw_size(ty_dn, eoff_dn));
                    const unsigned char *sp = wubu_inkling2_map_ptr_n(ctx, &sh, (size_t)wb_dn);
                    if (!sp) { ok42 = 0; break; }   /* unmapped slab: the CPU path is the fallback, never a guess */
                    ids42[k] = (long long)sh.file_offset;
                    ws42[k] = sp;
                    wbs42[k] = wb_dn;
                    xs42[k] = act + (size_t)k * DFF;
                    ys42[k] = eo + (size_t)k * d;
                }
                float *xq = NULL;
                if (ok42 && q2b) {
                    /* The host Q2_0 dot takes **int8-quantised** activations (32-element Q8_0 blocks, 18-byte weight blocks at 64
                     * values); the card was handed raw f32 and answered ~1 % away. 1152 / 32 = 36 exactly, so unlike q8_K (4.5
                     * blocks, which dropped a 128-element tail and made the error 374x worse) this quantisation has no remainder:
                     * round each expert's activation the way the host does and hand the card the dequantised values. */
                    xq = (float *) malloc(sizeof(float) * (size_t) got * (size_t) DFF);
                    in2_q8_0_blk *q0 = (in2_q8_0_blk *) malloc(sizeof(in2_q8_0_blk) * (size_t) (DFF / 32));
                    if (!xq || !q0) { free(xq); free(q0); xq = NULL; ok42 = 0; }
                    else {
                        for (int k = 0; k < got; ++k) {
                            in2_q8_0_quantise(act + (size_t) k * DFF, DFF / 32, q0);
                            float *dst = xq + (size_t) k * DFF;
                            for (int b = 0; b < DFF / 32; ++b) {
                                const float sc = in2_f16_to_f32(q0[b].d);
                                for (int i = 0; i < 32; ++i) dst[(size_t) b * 32 + i] = sc * (float) q0[b].qs[i];
                            }
                            /* NOT xs42[k] = dst. The comment above says the host Q2_0 dot wants int8-quantised
                             * activations, but the host oracle this engine actually calls is in2_matvec_quant, and
                             * that one reads the UNROUNDED activation: DNPARITY measured rel=1.0e-2 against it with the
                             * rounded values and the token stream goes to zeros. dot_row_q2_0 is a different function
                             * from the oracle, which is why comparing against it (card and reference both rounded, so
                             * they agreed to 1e-6) hid this for a whole session. Gate on DNPARITY, not on dot_row_q2_0. */
                            (void) dst;
                            xs42[k] = (float *) (act + (size_t) k * DFF);
                        }
                        free(q0);
                    }
                }
                if (getenv("IN2_DN_W") && !getenv("IN2_DN_W_DONE")) {
                    setenv("IN2_DN_W_DONE", "1", 1);
                    fprintf(stderr, "DNW ty=%d q2b=%d nv4b=%d vkgroup=%s cuda=%s\n", ty_dn, q2b, nv4b,
                            wubu_vk_q20_group ? "yes" : "no",
                            "no (VULKAN ONLY)");
                }
                if (getenv("IN2_DN_W")) { in2_dn_stage_s += in2_now() - _st0; ++in2_dn_n; }
                if (ok42) {
                    const double _b0 = (g_ph_on == 1 && omp_get_thread_num() == 0) ? omp_get_wtime() : 0.0;
                    if (getenv("IN2_EONAN")) {
                        int64_t bbad = 0, xbad = 0;
                        for (int k = 0; k < got; ++k) {
                            for (int i = 0; i < d; ++i) if (in2_nonfinite(eo[(size_t)k * d + i])) ++bbad;
                            for (int i = 0; i < DFF; ++i) if (in2_nonfinite(xs42[k][i])) ++xbad;
                        }
                        if (bbad) fprintf(stderr, "EONAN before got=%d eo_bad=%lld of %d xbad=%lld ty=%d rb=%lld\n",
                                          got, (long long)bbad, got * d, (long long)xbad, ty_dn, (long long)rb_dn);
                    }
                    const double _c0 = in2_now();
                    /* IN2_DN_VK routes the same call to the hand-written Q2_0 Vulkan kernel. The CUDA entry is correct
                     * but runs this shape at 6 GB/s (0.97 ms a call), because its thread mapping gives each row too
                     * little work; the Vulkan kernel splits a row across lanes like the IQ lane does. Both take the
                     * same arguments and the same 0-on-success convention, so the call site does not care which. */
                    /* The Vulkan path uploads the WHOLE down tensor once per layer and picks the eight experts out of it
                     * with expo[], so it wants the tensor base and its full row count rather than the per-expert views
                     * the CUDA entry takes. Same 0-on-success convention, so nothing below this line changes. */
                    /* Experts x rows-per-expert, not dims[1]: see the note in in2_moe_chain_visit. With dims[1] the lane's
                     * own guard (idx < n_rows_total / n_out) rejected every expert but 0, so this "default" path was
                     * declining and the CPU was doing the whole down projection. */
                    const int dn_rows = (L->down.info && L->down.info->n_dims >= 3)
                                        ? (int) (L->down.info->dims[1] * L->down.info->dims[2])
                                        : ((L->down.info && L->down.info->n_dims >= 2) ? (int) L->down.info->dims[1] : 0);
                    /* Vulkan is the project's GPU backend, so the down projection defaults to the Vulkan Q2_0 group
                     * kernel; IN2_DN_CUDA=1 restores the CUDA entry. Parity is measured, not assumed: the token IDS is
                     * identical on both, and the phase timing is neutral (ledger: 4.107 vs 4.120 s moe). */
                    /* VULKAN ONLY: this used to fall through to the CUDA multi-expert entry when the Vulkan kernel was
                     * unavailable. With CUDA deleted there is no second card answer, so an unavailable Vulkan kernel is a
                     * decline and the CPU runs -- visible as rcb=-1, never as a silent slower backend. */
                    /* NVFP4 down: ONE union dispatch for all `got` experts. Each expert has its own activation (its own
                     * swiglu output), so the position the lane reads is packed per entry via epos = 0..got-1 and the
                     * activation buffer is the contiguous `act` block. epos must run over the entries, not over tokens. */
                    int epos_k[32];
                    for (int k = 0; k < got && k < 32; ++k) epos_k[k] = k;
                    const int rcb = (nv4b && wubu_vk_iq_group_union && dn_rows > 0)
                        ? wubu_vk_iq_group_union((int64_t) L->down.file_offset,
                                                 wubu_inkling2_map_ptr_n(ctx, &L->down, (size_t) dn_rows * (size_t) rb_dn),
                                                 ty_dn, dn_rows, DFF, idx, epos_k, got, got, d, act, eo)
                        : (wubu_vk_q20_group && dn_rows > 0)
                        ? wubu_vk_q20_group((int64_t) L->down.file_offset,
                                            wubu_inkling2_map_ptr_n(ctx, &L->down, (size_t) dn_rows * (size_t) rb_dn),
                                            dn_rows, DFF, idx, got, d, xs42, ys42)
                        : -1;
                    if (getenv("IN2_Q2_RC")) fprintf(stderr, "Q2RC rcb=%d dn_rows=%d DFF=%d got=%d d=%d rb_dn=%lld rows=%p\n",
                                                      rcb, dn_rows, DFF, got, d, (long long) rb_dn,
                                                      (void *) wubu_inkling2_map_ptr_n(ctx, &L->down, (size_t) dn_rows * (size_t) rb_dn));
                    if (getenv("IN2_DNCNT")) {
                        static double _sum = 0.0; static long _n = 0; static double _mx = 0.0;
                        #pragma omp atomic
                        _sum += in2_now() - _c0;
                        #pragma omp atomic
                        ++_n;
                        const double _dt = in2_now() - _c0;
                        #pragma omp critical
                        if (_dt > _mx) _mx = _dt;
                        if ((_n % 32) == 0) fprintf(stderr, "DNCNT calls=%ld total=%.3f s avg=%.3f ms max=%.3f ms\n",
                                                      _n, _sum, _sum / (double)_n * 1e3, _mx * 1e3);
                    }                    if (getenv("IN2_EONAN")) {
                        int64_t abad = 0; int64_t fk = -1, fi = -1;
                        for (int k = 0; k < got; ++k)
                            for (int i = 0; i < d; ++i)
                                if (in2_nonfinite(eo[(size_t)k * d + i])) { ++abad; if (fk < 0) { fk = k; fi = i; } }
                        if (abad) {
                            /* the SHAPE of the poison names the bug: a contiguous run is a row/n_out coverage error,
                             * a strided pattern is a stride/block-index error. */
                            int64_t runs = 0, pre = 0, last = -1;
                            for (int i = 0; i < d; ++i) {
                                const int bad = in2_nonfinite(eo[(size_t)fk * d + i]);
                                if (bad) { last = i; if (pre == i) ++pre; }
                            }
                            for (int i = 0; i < d; ++i) {
                                const int bad = in2_nonfinite(eo[(size_t)fk * d + i]);
                                const int prev = (i > 0) ? in2_nonfinite(eo[(size_t)fk * d + i - 1]) : 0;
                                if (bad && !prev) ++runs;
                            }
                            if (fk >= 0) {
                                /* the decisive split: recompute the SAME expert with the CPU reference and compare at the
                                 * exact index the card got wrong. If the host agrees with the card it is NaN too, the
                                 * weights themselves are not the tensor; if the host is finite, the card is at fault. */
                                float *tmp = (float *)malloc(sizeof(float) * (size_t)d);
                                if (tmp && in2_matvec_quant(ctx, &L->down, (int64_t)idx[(int)fk] * d * DFF,
                                                            act + (size_t)fk * DFF, d, DFF, tmp) == WUBU_INKLING2_OK) {
                                    fprintf(stderr, "EONANCMP k=%lld i=%lld card=%g cpu=%g cpu_nonfinite=%d act0=%g\n",
                                            (long long)fk, (long long)fi, eo[(size_t)fk * d + fi],
                                            tmp[fi], in2_nonfinite(tmp[fi]), act[(size_t)fk * DFF]);
                                    int cb = 0, pb = 0;
                                    for (int i = 0; i < d; ++i) { if (in2_nonfinite(eo[(size_t)fk*d+i])) ++cb; if (in2_nonfinite(tmp[i])) ++pb; }
                                    fprintf(stderr, "EONANCMP counts card_bad=%d cpu_bad=%d\n", cb, pb);
                                    /* same bytes, fresh buffer, fresh ident: if the NaN disappears the slot/mapping
                                     * identity is at fault; if it persists the bytes themselves drive it. */
                                    unsigned char *cpslab = (unsigned char *)malloc((size_t)wb_dn);
                                    float *cpout = (float *)malloc(sizeof(float) * (size_t)d);
                                    float *cpact = (float *)malloc(sizeof(float) * (size_t)DFF);
                                    if (cpslab && cpout && cpact) {
                                        memcpy(cpslab, ws42[(int)fk], (size_t)wb_dn);
                                        memcpy(cpact, xs42[(int)fk], sizeof(float) * (size_t)DFF);
                                        for (int i = 0; i < d; ++i) cpout[i] = 0.0f;
                                        const void *cpw[1] = { cpslab };
                                        const unsigned long long cpwb[1] = { wb_dn };
                                        const float *cpx[1] = { cpact };
                                        float *cpy[1] = { cpout };
                                        const long long cpid[1] = { ids42[(int)fk] + 1 };
                                        /* VULKAN ONLY: this fresh-slab probe called the CUDA multi entry. Left as a
                                         * non-zero "not run" so the surrounding diagnostic still compiles and can never
                                         * read a CUDA answer as evidence. */
                                        const int cprc = -1; (void) cpid; (void) cpw; (void) cpwb; (void) cpx; (void) cpy;
                                        int cbad = 0;
                                        for (int i = 0; i < d; ++i) if (in2_nonfinite(cpout[i])) ++cbad;
                                        {
                                            const unsigned char *sl = ws42[(int)fk];
                                            int nbad_d = 0, nzero = 0;
                                            int byb[32]; memset(byb, 0, sizeof byb);
                                            int byrow[8]; memset(byrow, 0, sizeof byrow);
                                            /* Bytes per block come from the row size, never from a literal: `* 18` was
                                             * Q2_0's block size written into a loop that also runs for other types. */
                                            const size_t bb_dn = rb_dn > 0 ? (size_t) rb_dn / (size_t) (DFF / 64) : 0;
                                            for (int r = 0; r < d; ++r)
                                                for (int b = 0; b < DFF / 64; ++b) {
                                                    const unsigned char *blk = sl + (size_t)r * (size_t)rb_dn + (size_t)b * bb_dn;
                                                    const unsigned bh = (unsigned)(blk[0] | (blk[1] << 8));
                                                    if ((bh & 0x7c00u) == 0x7c00u) { ++nbad_d; if (b < 32) ++byb[b]; if (r < 8) ++byrow[r]; }
                                                    if ((bh & 0x7fffu) == 0) ++nzero;
                                                }
                                            fprintf(stderr, "EONANBYBLOCK b0=%d b1=%d b2=%d b17=%d | rows0..7=%d,%d,%d,%d,%d,%d,%d,%d\n",
                                                    byb[0], byb[1], byb[2], byb[17], byrow[0], byrow[1], byrow[2], byrow[3],
                                                    byrow[4], byrow[5], byrow[6], byrow[7]);
                                            for (int kk = 0; kk < got && kk < 3; ++kk) {
                                                const unsigned char *sl2 = (const unsigned char *)ws42[kk];
                                                const unsigned bh = (unsigned)(sl2[0] | (sl2[1] << 8));
                                                const float d0 = in2_f16_to_f32((uint16_t)bh);
                                                fprintf(stderr, "EONANHEAD il=%d k=%d base=%lld off=%lld d=0x%04x(%.6g) bytes=%02x%02x%02x%02x %02x%02x%02x%02x\n",
                                                        il, kk, (long long)L->down.file_offset, (long long)ids42[kk], bh, d0, sl2[0], sl2[1], sl2[2], sl2[3],
                                                        sl2[4], sl2[5], sl2[6], sl2[7]);
                                            }
                                            fprintf(stderr, "EONANSCALE slab_d_naninf=%d d_zero=%d of %d blocks\n",
                                                    nbad_d, nzero, d * (DFF / 64));
                                        }
                                        fprintf(stderr, "EONANCOPY rc=%d copy_bad=%d copy0=%g card0=%g same=%d\n",
                                                cprc, cbad, cpout[0], eo[(size_t)fk * d],
                                                cpslab && ws42[(int)fk] ? (memcmp(cpslab, ws42[(int)fk], (size_t)wb_dn) == 0) : -1);
                                    }
                                    free(cpslab); free(cpout); free(cpact);
                                }
                                free(tmp);
                            }
                            fprintf(stderr, "EONAN after rc=%d got=%d eo_bad=%lld first_k=%lld first_i=%lld ty=%d\n"
                                            "  SHAPE k=%lld: prefix_bad=%lld last_bad_i=%lld runs=%lld of %d\n",
                                    rcb, got, (long long)abad, (long long)fk, (long long)fi, ty_dn,
                                    (long long)fk, (long long)pre, (long long)last, (long long)runs, d);
                        }
                    }

                    if (_b0 > 0.0) { g_ph[3] += omp_get_wtime() - _b0; g_ph_qcalls += got; }
                    if (rcb != 0) {
                        ok42 = 0;
                        if (getenv("IN2_Q2_DBG")) fprintf(stderr, "Q2M rc=%d got=%d\n", rcb, got);
                    }
                }
                if (ok42 && getenv("IN2_DN_PARITY")) {
                    /* The down result was never compared, only timed -- so the divergence at token 31 had no localiser.
                     * Same three-way discipline as the gate/up path: the card's expert-0 vector against the host's. */
                    float *rf = (float *) malloc(sizeof(float) * (size_t) d);
                    if (rf) {
                        if (in2_matvec_quant(ctx, &L->down, (int64_t) idx[0] * d * DFF, act, d, DFF, rf) == WUBU_INKLING2_OK) {
                            double mx = 0, sc = 0; int nn = 0;
                            for (int i = 0; i < d; ++i) {
                                double v = (double) eo[i];
                                if (v != v || v > 1e30 || v < -1e30) nn++;
                                double dd = v - (double) rf[i]; if (dd < 0) dd = -dd;
                                if (dd > mx) mx = dd;
                                double rr = (double) rf[i]; if (rr < 0) rr = -rr; if (rr > sc) sc = rr;
                            }
                            fprintf(stderr, "DNPARITY e=%d rel=%.3e max=%.3e refmax=%.3e bad=%d\n",
                                    idx[0], sc > 0 ? mx / sc : 0.0, mx, sc, nn);
                        }
                        free(rf);
                    }
                }
                if (!ok42)   /* fall back to the per-expert CPU projection, exactly as before */
                    for (int k = 0; k < got; ++k) {
                        if (g_mv_on) {   /* the layer-major launch already produced this (t,k) slice */
                            memcpy(eo + (size_t) k * d, g_mv_eo + ((size_t) t * (size_t) got + k) * (size_t) d,
                                   sizeof(float) * (size_t) d);
                            continue;
                        }
                        if (in2_matvec_quant(ctx, &L->down, (int64_t) idx[k] * d * DFF,
                                             act + (size_t) k * DFF, d, DFF, eo + (size_t) k * d) != WUBU_INKLING2_OK) {
                            bad = 1; break;
                        }
                    }
                free(xq);
            }
            if (bad) { rc = WUBU_INKLING2_ERR_IO; break; }
            const double _ac0 = in2_now();
            for (int k = 0; k < got; ++k) {
                const int e = idx[k];
                const float dsc = ds ? ds[e] : 1.0f;
                const float *ok = eo + (size_t)k * d;
                for (int i = 0; i < d; ++i) out[(size_t)t * d + i] += w[k] * ok[i] * dsc;
            }
            in2_tk_acc += in2_now() - _ac0;
            if (getenv("IN2_MOE_OUT"))
                fprintf(stderr, "MOEOUT il=%d q2b=%d out0=%.9g eo0=%.9g | dn_ty=%d dn_d0=%lld dn_d1=%lld dn_d2=%lld DFF=%d d=%d\n", il, q2b,
                        (double) out[0], (double) eo[0], ty_dn, (long long) L->down.info->dims[0],
                        (long long) L->down.info->dims[1],
                        (long long) (L->down.info->n_dims > 2 ? L->down.info->dims[2] : 0), DFF, d);
            continue;
        }
        for (int k = 0; k < got; ++k) {
            const int e = idx[k];
            const float gsc = gs ? gs[e] : 1.0f, dsc = ds ? ds[e] : 1.0f;
            /* fused: dequantise a row, dot it, discard it (IN2_STAGE=1 restores the materialising path) */
            /* Fused everywhere. I predicted staged would win at n_tok > 1 because it dequantises each expert
             * once for all positions, so this was made conditional on n_tok == 1 - and measured the opposite:
             * 5-token forward 47,495 ms staged against 42,774 ms fused. The predicted 5x saving in element work
             * did not materialise because element count was never the binding cost. Kept unconditional, since
             * the measurement beat the reasoning. */
            if (!getenv("IN2_STAGE") && !in2_exact_lane()) {
                const double _kt = in2_now();
in2_moe_path[4]++; if (getenv("IN2_REACH")) fprintf(stderr, "REACH lane=4 il=%d\n", il);
                const int ra = in2_matvec_quant_mt(ctx, &L->gate_up, (int64_t)e * 2 * DFF * d,
                                                   x + (size_t)t * d, 2 * DFF, d, g);
                if (ra != WUBU_INKLING2_OK) {
                    if (getenv("IN2_DEBUG")) fprintf(stderr, "[moe L%d] fused gate_up e%d rc=%d\n", il, e, ra);
                    rc = WUBU_INKLING2_ERR_IO; break;
                }
                in2_tk_gu += in2_now() - _kt; const double _at = in2_now();
                for (int i = 0; i < 2 * DFF; ++i) g[i] *= gsc;
                in2_expert_act(g, g + DFF, DFF, act);
                in2_tk_act += in2_now() - _at; const double _dt = in2_now();
                if (in2_matvec_quant_mt(ctx, &L->down, (int64_t)e * d * DFF, act, d, DFF, eo) != WUBU_INKLING2_OK) {
                    rc = WUBU_INKLING2_ERR_IO; break;
                }
                in2_tk_dn += in2_now() - _dt; const double _st = in2_now();
                for (int i = 0; i < d; ++i) out[(size_t)t * d + i] += w[k] * eo[i] * dsc;
                in2_tk_acc += in2_now() - _st;
                continue;
            }
            if (!gu) {
                gu = (float *)malloc((size_t)2 * DFF * d * sizeof(float));
                dn = (float *)malloc((size_t)d * DFF * sizeof(float));
                if (!gu || !dn) { rc = WUBU_INKLING2_ERR_IO; break; }
            }
in2_moe_path[5]++; if (getenv("IN2_REACH")) fprintf(stderr, "REACH lane=5 il=%d\n", il);
            const int r1 = in2_dequant_slice(ctx, &L->gate_up, (int64_t)e * 2 * DFF * d, (int64_t)2 * DFF * d, gu);
            const int r2 = in2_dequant_slice(ctx, &L->down,    (int64_t)e * d * DFF,    (int64_t)d * DFF,    dn);
            if (r1 != WUBU_INKLING2_OK || r2 != WUBU_INKLING2_OK) {
                if (getenv("IN2_DEBUG")) fprintf(stderr, "[moe L%d] dequant e%d rc %d/%d  types %d/%d\n", il, e, r1, r2,
                        L->gate_up.info ? L->gate_up.info->ggml_type : -1, L->down.info ? L->down.info->ggml_type : -1);
                rc = WUBU_INKLING2_ERR_IO; break;
            }
            in2_matvec(gu, x + (size_t)t * d, d, 2 * DFF, g);
            for (int i = 0; i < 2 * DFF; ++i) g[i] *= gsc;
            in2_expert_act(g, g + DFF, DFF, act);
            in2_matvec(dn, act, DFF, d, eo);
            for (int i = 0; i < d; ++i) out[(size_t)t * d + i] += w[k] * eo[i] * dsc;
        }
    }
    free(cb); free(gs); free(ds); free(gu); free(dn); free(g); free(act); free(eo);
    in2_moe_tail_sec += in2_now() - moe_t0;
    ++in2_moe_calls_all;
    if (getenv("IN2_TIME"))
        fprintf(stderr, "  moe L%-2d %.3fs%s route=%.0f zero=%.0f gu=%.0f act=%.0f dn=%.0f acc=%.0f ms\n",
                il, (in2_now() - moe_t0),
                getenv("IN2_STAGE") ? " [staged]" : " [fused]",
                1000.0 * (in2_tk_route - _tk0_route), 1000.0 * (in2_tk_zero - _tk0_zero),
                1000.0 * (in2_tk_gu - _tk0_gu), 1000.0 * (in2_tk_act - _tk0_act),
                1000.0 * (in2_tk_dn - _tk0_dn), 1000.0 * (in2_tk_acc - _tk0_acc));
    return rc;
}
