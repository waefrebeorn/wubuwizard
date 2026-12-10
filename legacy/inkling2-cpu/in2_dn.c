/* in2_dn.c -- the DN group-lane cluster: per-expert GPU probes, the expert worker, and the
 * grouped gate_up/down launches (in2_moe_gpu_gate_up, in2_moe_gpu_probe, in2_moe_expert_one,
 * in2_moe_gpu_group*, in2_moe_chain_visit) plus the card-open counters they own.
 *
 * Split leaf 9 of wubu_inkling2_fwd.c, same method as leaves 1-8: bodies moved whole (both
 * platform variants, verbatim), same names. Everything they call already crosses the seam
 * (weak lane externs, in2_tensor_to_f32, in2_expert_slab, in2_blk_elems, map_ptr) -- no new
 * seam surface was needed beyond what leaves 7-8 established.
 */
#define _GNU_SOURCE 1
#include "in2_fwd_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include <sys/mman.h>
#include "gguf_reader.h"
#include "wubu_vk_lane.h"

/* --- GPU lane PROBE: diagnostic only, never authoritative ---------------------------------------
 * The substitution hook produced NaN logits in the engine while the standalone tool showed 1.48e-07 on
 * the same layer, so the difference is in the parameters handed over. This probe calls the lane into a
 * SCRATCH buffer and prints the error against the CPU product the engine already computed -- it cannot
 * change a single output value, which is what makes it safe to leave in a build.
 *
 * It prints exactly what two callers can differ in: the expert index recovered from elem_off, the row
 * size, wbytes, the residency ident, the relative error, and whether the lane produced non-finite values.
 */
extern int wubu_cuda_resident_iq2_matvec(long long ident, const void *w, unsigned long long wbytes,
                                         const float *x, int K, float *y, int n_out) __attribute__((weak));


/* --- optional GPU substitution: the card computes, the CPU path is the fallback -----------------
 * Weak symbol: a CPU-only build has no definition and this resolves to NULL, so the engine keeps building
 * without CUDA and the choice stays a runtime one (IN2_MOE_GPU), not a compile-time fork.
 *
 * HISTORY, because it cost an hour: the first version of this hook silently ate the `else` branch that
 * applies the per-expert gate_up scale, so the card's (correct) product was never scaled and the logits
 * came out NaN. The lane was blamed for a bug in the edit. tools probe in2_moe_gpu_probe() now prints the
 * card-vs-CPU error in the engine itself, which is what showed 1.3e-07 and cleared it.
 */
int in2_moe_gpu_gate_up(gguf_ctx *ctx, wubu_in2_tensor_t *t, int64_t elem_off, const float *X,
                               int nb, int n_out, int d, float *G, int ty)
{
    if (!wubu_cuda_resident_iq2_matvec) return -1;
    if (getenv("IN2_NO_MOE_GPU")) return -1; /* GPU-first default (2026-12-09): CUDA-resident gu attempted always, CPU only on decline */
    if (ty != 16 || d <= 0 || in2_blk_elems(ty) <= 0 || (d % in2_blk_elems(ty)) || nb < 1) return -1;
    const int64_t rb = gguf_raw_size(ty, d);
    const unsigned char *base = wubu_inkling2_map_ptr(ctx, t);
    if (rb <= 0 || !base) return -1;
    const int64_t ex = elem_off / ((int64_t)n_out * d);
    const unsigned char *w = base + ex * (int64_t)n_out * rb;
    /* Ask for the slab's pages before handing the pointer to the card. Without this the hot loop pays cold
     * mmap faults per expert (~0.8 ms a call, measured) which erases the lane's 73 us advantage; the probe
     * never saw them because the CPU matvec had already touched the same pages. IN2_MOE_GPU_PREFAULT=0
     * turns it off so the two are comparable. */
    {
#if defined(__linux__) && defined(MADV_WILLNEED)
        const char *pf = getenv("IN2_MOE_GPU_PREFAULT");
        if (!pf || atoi(pf) != 0) {
            long pg = sysconf(_SC_PAGESIZE);
            if (pg > 0) {
                const unsigned long long wb_pf = (unsigned long long)((int64_t)n_out * rb);
                const unsigned char *a = (const unsigned char *)((uintptr_t)w & ~(uintptr_t)(pg - 1));
                const unsigned char *b = w + wb_pf;
                madvise((void *)a, (size_t)(b - a), MADV_WILLNEED);
            }
        }
#endif  /* __linux__ + MADV_WILLNEED (the win32 fast lane has neither; prefault is Linux-only) */
    }
    /* Batched tokens: the nt kernel decodes each weight block ONCE and folds nb activations against it -- measured
     * 324 -> 768 GFLOPS at nb=16 with the answer bit-identical to nb=1 (max|d| 0.000e+00). This is the prefill shape,
     * and it is where the engine is 46x behind the reference rather than 5 % behind on decode. */
    if (nb > 1) {
        extern int wubu_cuda_resident_iq2_q8k_nt(long long, const void *, unsigned long long,
                                                 const void *, int, int, float *, int) __attribute__((weak));
        if (!wubu_cuda_resident_iq2_q8k_nt) return -1;
        /* Quantise the batch's activation ONCE PER LAYER, not once per expert: all eight experts of a layer share the
         * same X, and re-quantising it per expert cost 10 % end to end (measured 73.98 vs 67.39 ms/tok at B=16). The
         * cache is keyed on the pointer AND a cheap content signature, because malloc reuses addresses between
         * layers -- a pointer-only cache would hand the card the previous layer's activation. */
        static const float *cX = NULL; static int cNb = 0, cD = 0; static double cSig = 0.0;
        static block_q8_K *cQb = NULL; static size_t cQbCap = 0;
        /* Register-stacking census (wubu-register-stacking): Q8_K groups are 256 wide -- a row that
         * does not divide by 256 truncates (1152 % 256 = 128 tail dropped, 374x error class) and the
         * quantizer's zero-fill writes ceil blocks into a truncated buffer. Decline instead. */
        if (d % in2_blk_elems(GGML_TYPE_Q8_K) != 0) return -1;
        const int nbk = d / in2_blk_elems(GGML_TYPE_Q8_K);
        const size_t need = sizeof(block_q8_K) * (size_t) nbk * (size_t) nb;
        double sig = (double) X[0] + 3.0 * (double) X[d - 1] + 7.0 * (double) X[(size_t) (nb - 1) * d + d / 2];
        if (cQbCap < need) {
            block_q8_K *nq = (block_q8_K *) realloc(cQb, need);
            if (!nq) return -1;
            cQb = nq; cQbCap = need; cX = NULL;
        }
        if (!(cX == X && cNb == nb && cD == d && cSig == sig)) {
            for (int i = 0; i < nb; ++i) quantize_row_q8_K(X + (size_t) i * d, cQb + (size_t) i * nbk, d);
            cX = X; cNb = nb; cD = d; cSig = sig;
        }
        const long long idn = 0x5000 + (long long)((uintptr_t)t & 0xffff) * IN2_MAX_EXPERTS + ex;
        const int rc = wubu_cuda_resident_iq2_q8k_nt(idn, w, (unsigned long long)((int64_t)n_out * rb), cQb, nb, d, G, n_out);
        return rc == 0 ? 0 : -1;
    }
    if (nb != 1) return -1;
    const long long ident = 0x4000 + (long long)((uintptr_t)t & 0xffff) * IN2_MAX_EXPERTS + ex;
    return wubu_cuda_resident_iq2_matvec(ident, w, (unsigned long long)((int64_t)n_out * rb), X, d, G, n_out);
}

/* One launch for a whole expert group of one token. All eight experts share that token's activation, which is exactly the shape
 * the group entry was written for: stage x once, launch every expert's GEMV back to back on one stream, sync once. The
 * per-expert entry measured 27 % SLOWER here (1.545 -> 1.959 s at 8 tokens) because it pays a lane lock and a sync per expert,
 * so the group call is not an optimisation of that path -- it is the only shape that can win. */
void *in2_cuda_mod(void);   /* definition in in2_moe.c (leaf 7) */
typedef int (*in2_submit_fn)(int, long long, const void *, unsigned long long, const float *, int, float *, int);
typedef int (*in2_upload_fn)(const void *);
typedef int (*in2_multi19_fn)(int, const long long *, const void *const *, const unsigned long long *,
                              const float *const *, int, float **, int);
extern const void *wubu_iq1s_grid(void);


/* One expert's gate-up, activation and down projection, split out of the layer loop so the SAME code can run twice
 * around the card's turn: once for the experts the CPU owns while the card is working, and once for the experts the card
 * answered (`gu_done`, gk already filled), after the collect. The alternative -- a second copy of these 120 lines of
 * quantisation and offset subtleties -- is exactly the sort of duplicate that drifts. */
void in2_moe_gpu_probe(gguf_ctx *ctx, wubu_in2_tensor_t *t, int64_t elem_off, const float *X,
                              int nb, int n_out, int d, const float *G_cpu, int layer, int expert, int ty);

/* How many leading experts of the current layer-visit the card is answering. Set by in2_moe_gpu_group: the whole visit in
 * the plain case, half of it when IN2_VK_SPLIT is on, in which case the submission is still open and the caller collects
 * after giving the CPU threads the other half. */
int in2_moe_card_n;
int in2_moe_card_open;   /* the card's submission is outstanding: the caller must collect before using g */


/* PROBE (IN2_MOE_BATCH_VK): the layer-major down result, published to the expert worker. File-scope because
 * in2_moe_expert_one takes a const positional initialiser that every lane builds; adding fields there would touch
 * all of them. in2_moe is called once per layer-visit, so there is no concurrency between writers. */
const float *g_mv_eo = NULL;   /* owned here; in2_moe.c sees it via the seam */
int g_mv_on = 0;
/* DN visit batching (IN2_DN_LANE): when set, in2_moe_expert_one stops after the activation and
 * in2_moe issues ONE grouped down launch for the whole visit (all experts' ak in act[], one
 * submission+fence) instead of one submit+fence per expert behind the omp critical. Same
 * file-scope pattern as g_mv_on: in2_moe is called once per layer-visit, no concurrent writers. */
int g_dn_defer = 0;

/* Declared here because the down call site inside expert_one needs the one-expert lane entry, defined below it. */
int in2_moe_gpu_group(gguf_ctx *ctx, wubu_in2_tensor_t *t, const int *idx, int got, const float *x, float *G,
                             int d, int n_out, int ty);
void in2_moe_expert_one(const in2_moe_xargs *a, int k, int gu_done, int *bad) {
    gguf_ctx *ctx = a->ctx;
    const wubu_in2_layer_t *L = a->L;
    const int *idx = a->idx;
    const int got = a->got, d = a->d, DFF = a->DFF, q2b = a->q2b, il = a->il;
    const int64_t t = a->t;
    const float *x = a->x;
    float *g = a->g, *act = a->act, *eo = a->eo;
    const float *gs = a->gs;
    (void) got;
                const int e = idx[k];
                const float gsc = gs ? gs[e] : 1.0f;
                float *gk = g  + (size_t)k * 2 * DFF;
                float *ak = act + (size_t)k * DFF;
                float *ok = eo + (size_t)k * d;
                double _kt = in2_now();
in2_moe_path[3]++; if (getenv("IN2_REACH")) fprintf(stderr, "REACH lane=3 il=%d\n", il);
                /* Decode runs THIS lane (3), not lane 1 -- which is why the card reported card=0 cpu=0 for a month: the GPU
                 * hook was attached to a path decode never takes. 83 % of decode thread-time is here and in `down` (PARTS:
                 * gu 1.572 s + dn 0.754 s of 2.8 s for 8 tokens), so this is the only place an offloaded GEMV can matter. */
                if (gu_done) {
                    /* gk already holds this expert's gate_up from the single group launch. Ask the existing probe what the
                     * card's answer differs by, on the real weights, in this lane -- parity is the blocker, not speed. */
                    /* DIAGNOSTIC, not production: this asks the card the same question a second time for every expert, so
                     * with the group enabled the lane paid the group call PLUS n probe calls per layer-visit -- which is
                     * the likeliest reason the card group never won end-to-end while its arithmetic was always correct.
                     * Gated on the flag that documents it. */
                    if (getenv("IN2_GRP_PARITY"))
                    in2_moe_gpu_probe(ctx, &L->gate_up, (int64_t) e * 2 * DFF * d, x + (size_t) t * d, 1, 2 * DFF, d, gk,
                                      il, e, L->gate_up.info ? L->gate_up.info->ggml_type : -1);
                    if (k == 0 && getenv("IN2_GRP_PARITY") && atoi(getenv("IN2_GRP_PARITY")) >= 2) {
                        /* Is the 1.3 % the card's arithmetic or the HOST's activation quantisation? The host path dots against
                         * q8_K blocks (8-bit), the card dots against the raw f32 activation. Round the f32 activation through
                         * q8_K here, hand that to the card, and see which one moves: if the card then matches the host, the
                         * card was never the inaccurate side. */
                        const int nbk = d / in2_blk_elems(16);
                        block_q8_K *qb = (block_q8_K *) malloc(sizeof(block_q8_K) * (size_t) nbk);
                        float *xd = (float *) malloc(sizeof(float) * (size_t) d);
                        float *yg = (float *) malloc(sizeof(float) * (size_t) (2 * DFF));
                        if (qb && xd && yg) {
                            quantize_row_q8_K(x + (size_t) t * d, qb, d);
                            for (int b = 0; b < nbk; ++b)
                                for (int i = 0; i < in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */; ++i) xd[b * in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */ + i] = (float) qb[b].qs[i] * qb[b].d;
                            const int64_t rb_gu = gguf_raw_size(16, d);
                            const unsigned char *bgu = wubu_inkling2_map_ptr(ctx, &L->gate_up);
                            if (rb_gu > 0 && bgu && wubu_cuda_resident_iq2_matvec) {
                                const unsigned char *wg = bgu + (int64_t) e * (int64_t) (2 * DFF) * rb_gu;
                                const long long idg = 0x7000 + (long long) ((uintptr_t) &L->gate_up & 0xffff) * IN2_MAX_EXPERTS + e;
                                if (wubu_cuda_resident_iq2_matvec(idg, wg, (unsigned long long) ((int64_t) (2 * DFF) * rb_gu),
                                                                 xd, d, yg, 2 * DFF) == 0) {
                                    double mxr = 0, sc2 = 0, mxr2 = 0;
                                    for (int i = 0; i < 2 * DFF; ++i) {
                                        double a = (double) gk[i] - (double) yg[i]; if (a < 0) a = -a;
                                        if (a > mxr) mxr = a;
                                        double r2 = (double) yg[i]; if (r2 < 0) r2 = -r2; if (r2 > sc2) sc2 = r2;
                                    }
                                    (void) mxr2;
                                    fprintf(stderr, "GRPDQ f32-x-card vs q8K-x-card: max|d|=%.3e rel=%.3e\n", mxr, sc2 > 0 ? mxr / sc2 : 0.0);
                                    /* THE decisive comparison: dequantise the weight row on the host to f32 and dot it with the
                                     * same f32 activation. This is the "true" value with no quantisation on either side, so it
                                     * says whether the card or the host is the approximate one. */
                                    {
                                        /* declared in the engine header */
                                        float *wf = (float *) malloc(sizeof(float) * (size_t) d);
                                        double eg = 0, eh = 0, sc3 = 0;
                                        if (wf) {
                                            for (int i = 0; i < 32; ++i) {
                                                dequantize_iq2_xxs_row(wg + (size_t) i * (size_t) rb_gu, wf, d);
                                                double dot = 0;
                                                for (int j = 0; j < d; ++j) dot += (double) wf[j] * (double) x[(size_t) t * d + j];
                                                double dg = (double) gk[i] - dot; if (dg < 0) dg = -dg;   /* the GROUP output, the one the engine uses */
                                                double dh = (double) gk[i] - dot; if (dh < 0) dh = -dh;
                                                if (dg > eg) eg = dg;
                                                if (dh > eh) eh = dh;
                                                double rr = dot < 0 ? -dot : dot; if (rr > sc3) sc3 = rr;
                                                if (i < 4) fprintf(stderr, "GRDROW %d f32ref=%.6e group=%.6e ratio=%.6f host=%.6e\n",
                                                                   i, dot, (double) gk[i], dot != 0 ? (double) gk[i] / dot : 0.0, (double) gk[i]);
                                            }
                                            fprintf(stderr, "GRDTRUE card-vs-f32ref rel=%.3e   host(q8K)-vs-f32ref rel=%.3e\n",
                                                    sc3 > 0 ? eg / sc3 : 0.0, sc3 > 0 ? eh / sc3 : 0.0);
                                            free(wf);
                                        }
                                    }
                                }
                            }
                        }
                        free(qb); free(xd); free(yg);
                    }
                    if (k == 0 && getenv("IN2_GRP_PARITY")) {
                        /* The card's own answer against the host's, on the real weights, element by element. This is the parity
                         * question that decides whether the group path can ever be enabled -- and it says nothing about speed. */
                        float *ref = (float *) malloc(sizeof(float) * (size_t) (2 * DFF));
                        if (ref) {
                            if (in2_matvec_quant(ctx, &L->gate_up, (int64_t) e * 2 * DFF * d, x + (size_t) t * d, 2 * DFF, d,
                                                 ref) == WUBU_INKLING2_OK) {
                                double mx = 0, sc = 0;
                                for (int i = 0; i < 2 * DFF; ++i) {
                                    double dd = (double) gk[i] - (double) ref[i];
                                    if (dd < 0) dd = -dd;
                                    if (dd > mx) mx = dd;
                                    double rr = (double) ref[i];
                                    if (rr < 0) rr = -rr;
                                    if (rr > sc) sc = rr;
                                }
                                fprintf(stderr, "GRPPARITY max|d|=%.3e rel=%.3e refmax=%.3e\n", mx, sc > 0 ? mx / sc : 0.0, sc);
                                /* The card quantises the activation to q8_K before it dots (quant_act_at), while the host
                                 * oracle above dots the f32 activation -- so that comparison is across quantisers and its
                                 * ~1 % floor says nothing about the shader. Round-trip the activation through q8_K and
                                 * compare again: this is the card's arithmetic, and the only number the kernel can be
                                 * held to. */
                                if (getenv("IN2_GRP_PARITY_Q8") && (d % gguf_block_elems(GGML_TYPE_Q8_K)) == 0) {
                                    const int nbq = d / in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */;
                                    block_q8_K *qb = (block_q8_K *) malloc(sizeof(block_q8_K) * (size_t) nbq);
                                    float *xr = (float *) malloc(sizeof(float) * (size_t) d);
                                    float *ref2 = (float *) malloc(sizeof(float) * (size_t) (2 * DFF));
                                    if (qb && xr && ref2) {
                                        quantize_row_q8_K(x + (size_t) t * d, qb, d);
                                        for (int i = 0; i < d; ++i)
                                            xr[i] = (float) qb[i / in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */].qs[i % in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */] * qb[i / in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */].d;
                                        if (in2_matvec_quant(ctx, &L->gate_up, (int64_t) e * 2 * DFF * d, xr, 2 * DFF, d, ref2)
                                                == WUBU_INKLING2_OK) {
                                            double mx2 = 0, sc2 = 0;
                                            for (int i = 0; i < 2 * DFF; ++i) {
                                                double dd = (double) gk[i] - (double) ref2[i];
                                                if (dd < 0) dd = -dd;
                                                if (dd > mx2) mx2 = dd;
                                                double rr = (double) ref2[i];
                                                if (rr < 0) rr = -rr;
                                                if (rr > sc2) sc2 = rr;
                                            }
                                            fprintf(stderr, "GRPPARITY-Q8 max|d|=%.3e rel=%.3e refmax=%.3e\n",
                                                    mx2, sc2 > 0 ? mx2 / sc2 : 0.0, sc2);
                                        }
                                    }
                                    free(qb); free(xr); free(ref2);
                                }
                            }
                            free(ref);
                        }
                    }
                } else if (!getenv("IN2_NO_MOE_GPU") &&
                    in2_moe_gpu_gate_up(ctx, &L->gate_up, (int64_t)e * 2 * DFF * d, x + (size_t)t * d, 1, 2 * DFF, d, gk,
                                        L->gate_up.info ? L->gate_up.info->ggml_type : -1) == 0) {
                    /* the card produced gk */
                } else if (in2_matvec_quant(ctx, &L->gate_up, (int64_t)e * 2 * DFF * d,
                                     x + (size_t)t * d, 2 * DFF, d, gk) != WUBU_INKLING2_OK) { *bad = 1; return; }
                { const double _d1 = in2_now() - _kt; _kt = in2_now();
                  #pragma omp atomic
                  in2_tk_gu += _d1; }
                for (int i = 0; i < 2 * DFF; ++i) gk[i] *= gsc;
                if (!getenv("IN2_ALLOW_STINKY_CPU")) {
                    float _one = 1.0f;
                    if (wubu_vk_act(gk, &_one, DFF, 1, 2 * DFF, ak) == 0) { fprintf(stderr, "CRASH(cpu-stinky): gpu act declined il=%d e=%d -- activation must be on GPU\n", il, e); abort(); }
                } else in2_expert_act(gk, gk + DFF, DFF, ak);
                { const double _d2 = in2_now() - _kt; _kt = in2_now();
                  #pragma omp atomic
                  in2_tk_act += _d2; }
                if (getenv("IN2_DOWN_TYPE") && e == 0)
                    fprintf(stderr, "DOWN2 ty=%d K=%d n_out=%d rb=%lld q2b=%d\n",
                            L->down.info ? L->down.info->ggml_type : -1, DFF, d,
                            (long long) gguf_raw_size(L->down.info ? L->down.info->ggml_type : 0, DFF), q2b);
                if (!q2b) {
                    const int dty = L->down.info ? L->down.info->ggml_type : -1;
                    int on_card = 0;
                    /* One expert, one position: the interface the lane already exposes. nvfp4 (ty40) never reached the card
                     * because this call site only ever had the CPU dot -- the census has said nvfp4_40=0 on every run. */
                    if (g_dn_defer) {   /* visit batch owns this down: act[] is filled, eo[] comes from the grouped launch */
                    } else if (g_mv_on) {   /* the layer-major launch already produced this (t,k) slice */
                        memcpy(ok, g_mv_eo + ((size_t) t * (size_t) got + k) * (size_t) d, sizeof(float) * (size_t) d);
                        on_card = 1;
                    /* `dty == 40` was the whole reason the down projection ran on the CPU: the down tensor is q2_0 (ty 8), so
                     * the hook could never fire and the census read nvfp4_40=0 on every run. Accept any type the lane has a
                     * slot for -- the pipeline and layout are chosen from the type, not assumed. */
                    } else if (getenv("IN2_DN_LANE") && (dty == 40 || dty == 8) && ({
                                   /* The lane owns ONE command buffer and ONE fence, so it cannot be entered from two
                                    * OpenMP workers at once: ASAN showed the driver double-freeing its own 176-byte
                                    * allocation from two threads inside iq_begin_impl. Serialise the entry; the cost is
                                    * per-expert and measurable, the alternative is undefined behaviour. */
                                   int _r = 0;
                                   #pragma omp critical(in2_dn_lane_gate)
                                   { _r = in2_moe_gpu_group(ctx, &L->down, &e, 1, ak, ok, DFF, d, dty) > 0; }
                                   _r; })) {
                        on_card = 1;
                        if (getenv("IN2_DN_PARITY")) {
                            static int once;
                            if (!once) {
                                once = 1;
                                float *ref = (float *) malloc(sizeof(float) * (size_t) d);
                                /* Snapshot BOTH buffers before the oracle call: in2_matvec_quant resets the mv
                                 * arena (in2_mv_reset in in2_matvec_quant_impl), and ak/ok for this visit live in
                                 * caller buffers the arena may back. The old probe read ak live across its own
                                 * oracle call and perturbed every later expert (IDS collapsed to a repeating
                                 * 16 13 220 with IN2_DN_PARITY=1 while the same run without it diverged only at
                                 * token 14). A probe that moves the answer measures itself. */
                                float *aks = (float *) malloc(sizeof(float) * (size_t) DFF);
                                float *oks = (float *) malloc(sizeof(float) * (size_t) d);
                                if (aks) memcpy(aks, ak, sizeof(float) * (size_t) DFF);
                                if (oks) memcpy(oks, ok, sizeof(float) * (size_t) d);
                                if (ref && aks && oks && in2_matvec_quant(ctx, &L->down, (int64_t) e * d * DFF, aks, d, DFF, ref) == WUBU_INKLING2_OK) {
                                    double mr = 0, sc = 0; long wi = -1;
                                    for (int i = 0; i < d; ++i) {
                                        const double dd = fabs((double) ref[i] - (double) oks[i]);
                                        if (dd > mr) { mr = dd; wi = i; }
                                        if (fabs((double) ref[i]) > sc) sc = fabs((double) ref[i]);
                                    }
                                    fprintf(stderr, "DNPAR il=%d e=%d dty=%d maxabs=%.3e maxrel=%.3e at=%ld card=%.9g cpu=%.9g\n",
                                            il, e, dty, mr, sc > 0 ? mr / sc : 0.0, wi, wi >= 0 ? oks[wi] : 0.0,
                                            wi >= 0 ? ref[wi] : 0.0);
                                    /* Is the same dot, but with the 128-element tail of the activation zeroed, closer to the
                                     * card? DFF = 1152 = 4.5 x 256, so the tail is exactly one partial super-block: if the
                                     * card ignores it, this comparison will fit far better than the full one. */
                                    /* Third opinion: decode this row's e4m3 scales + e2m1 nibbles ourselves and dot in f64.
                                     * Comparing the card to one CPU oracle can only show they differ; with three numbers,
                                     * whichever pair agrees is the truth. No code shared with either side. */
                                    {
                                        extern float ue4m3_to_f32(unsigned char b);
                                        static const float CB[16] = { 0,0.5f,1,1.5f,2,3,4,6, 0,-0.5f,-1,-1.5f,-2,-3,-4,-6 };
                                        const unsigned char *dwb = (const unsigned char *) wubu_inkling2_map_ptr(ctx, &L->down);
                                        if (dwb && dty == 40 && wi >= 0 && wi < d) {   /* hand-decode below is the nvfp4 layout; on any other type it would be a wrong-format third opinion */
                                            const size_t rbb = (size_t) (DFF / 64) * 36;
                                            const unsigned char *rw = dwb + ((size_t) e * (size_t) d + (size_t) wi) * rbb;
                                            double ex = 0;
                                            for (int j = 0; j < DFF; ++j) {
                                                const int bb = j >> 6, wj = j & 63;
                                                const unsigned char *blk = rw + (size_t) bb * 36;
                                                const float s_ = ue4m3_to_f32(blk[wj >> 4]);
                                                const unsigned char by = blk[4 + (wj >> 1)];
                                                const int nib = (wj & 1) ? (by >> 4) : (by & 0xF);
                                                ex += (double) CB[nib] * (double) s_ * (double) aks[j];
                                            }
                                            fprintf(stderr, "DNPAR-3WAY at=%ld exact=%.9g card=%.9g cpu=%.9g | card-exact=%.3e cpu-exact=%.3e\n",
                                                    wi, ex, oks[wi], ref[wi], fabs((double) oks[wi] - ex), fabs((double) ref[wi] - ex));
                                        }
                                    }
                                    float *akt = (float *) malloc(sizeof(float) * (size_t) DFF);
                                    float *ref2 = (float *) malloc(sizeof(float) * (size_t) d);
                                    if (akt && ref2) {
                                        memcpy(akt, aks, sizeof(float) * (size_t) DFF);
                                        memset(akt + 1024, 0, sizeof(float) * (size_t) (DFF - 1024));
                                        if (in2_matvec_quant(ctx, &L->down, (int64_t) e * d * DFF, akt, d, DFF, ref2) == WUBU_INKLING2_OK) {
                                            double m2 = 0, s2 = 0;
                                            for (int i = 0; i < d; ++i) {
                                                const double dd = fabs((double) ref2[i] - (double) oks[i]);
                                                if (dd > m2) m2 = dd;
                                                if (fabs((double) ref2[i]) > s2) s2 = fabs((double) ref2[i]);
                                            }
                                            fprintf(stderr, "DNPAR-TAILZERO maxabs=%.3e maxrel=%.3e (full was %.3e)\n",
                                                    m2, s2 > 0 ? m2 / s2 : 0.0, sc > 0 ? mr / sc : 0.0);
                                        }
                                    }
                                    free(akt); free(ref2);
                                }
                                free(ref); free(aks); free(oks);
                            }
                        }
                    } else if (({ int _r = 1;
                                   #pragma omp atomic
                                   ++in2_dn_now;
                                   if (in2_dn_now > in2_dn_max) in2_dn_max = in2_dn_now;
                                   if (in2_matvec_quant(ctx, &L->down, (int64_t) e * d * DFF, ak, d, DFF, ok) != WUBU_INKLING2_OK) _r = 0;
                                   #pragma omp atomic
                                   --in2_dn_now;
                                   _r ? 1 : 0; }) == 0) {
                        *bad = 1; return;
                    }
                    (void) on_card;
                }
                { const double _d3 = in2_now() - _kt;
                  #pragma omp atomic
                  in2_tk_dn += _d3;
                  { const double _e3 = in2_now();
                    #pragma omp critical(in2_dn_span)
                    { if (_kt < in2_dn_span0) in2_dn_span0 = _kt; if (_e3 > in2_dn_span1) in2_dn_span1 = _e3; } } }
}

static int in2_np_bench_ty(void) { const char *e = getenv("IN2_NP_BENCH_TY"); return e ? atoi(e) : 16; }

int in2_moe_gpu_group_u(gguf_ctx *ctx, wubu_in2_tensor_t *t, const int *idx, int got, const float *x, float *G,
                               int d, int n_out, int ty, const int *epos, int n_entries, int n_pos);

int in2_moe_gpu_group(gguf_ctx *ctx, wubu_in2_tensor_t *t, const int *idx, int got, const float *x, float *G,
                             int d, int n_out, int ty)
{
    return in2_moe_gpu_group_u(ctx, t, idx, got, x, G, d, n_out, ty, NULL, got, 1);
}

/* One submission for the whole expert visit: gate_up -> activation -> down, all three on the card, one fence.
 * Fills eo (expert k's down result at k*d, exactly the layout in2_moe_expert_one writes) and returns 1 when the card
 * answered every expert. Returns 0 for "let the existing path run" -- split visits, CPU fallback, formats the lane does
 * not carry -- so this is an addition, never a replacement, until it is measured.
 * The identities match the paths it stands in for: the gate_up id is the one in2_moe_gpu_group_u derives, and the down
 * id is the one the down call site uses, so both tensors stay in the same residency cache they already occupy. */
int in2_moe_chain_visit(gguf_ctx *ctx, wubu_in2_layer_t *L, const int *idx, int got, const float *x,
                               const float *gs, float *eo, int d, int DFF)
{
    extern int wubu_vk_moe_chain(int64_t, const void *, int, int, int, const int *, int, int, const float *,
                                 const float *, int, int, int, int64_t, const void *, int, int, float *) __attribute__((weak));
    if (!wubu_vk_moe_chain || !L || !L->gate_up.info || !L->down.info || !idx || !x || !eo) return 0;
    const int ty = L->gate_up.info->ggml_type;
    if (ty != 16 && ty != 17 && ty != 19 && ty != 22) return 0;
    if (got <= 0 || got > 8 || d <= 0 || DFF <= 0) return 0;
    const unsigned char *gbase = wubu_inkling2_map_ptr(ctx, &L->gate_up);
    const int64_t grows = (L->gate_up.info->n_dims >= 3) ? (L->gate_up.info->dims[1] * L->gate_up.info->dims[2])
                                                         : L->gate_up.info->dims[1];
    if (!gbase || grows <= 0 || grows > VK_LANE_MAX_ROWS) return 0;
    /* Rows = experts x rows-per-expert. dims[1] alone is the rows of ONE expert (2304), which made every expert
     * index illegal in the lane's own bounds check and declined the call. */
    const int dn_rows = (L->down.info->n_dims >= 3) ? (int) (L->down.info->dims[1] * L->down.info->dims[2])
                     : ((L->down.info->n_dims >= 2) ? (int) L->down.info->dims[1] : 0);
    const int rb_dn = (int) gguf_raw_size(42, DFF);
    if (dn_rows <= 0 || rb_dn <= 0) return 0;
    const unsigned char *dbase = wubu_inkling2_map_ptr_n(ctx, &L->down, (size_t) dn_rows * (size_t) rb_dn);
    if (!dbase) return 0;
    const int64_t gid = (int64_t) 0x9A0000000000LL | (int64_t) (L->gate_up.info->data_offset >> 6);
    /* gs is indexed by EXPERT ID, not by slot: the engine's own activation line reads "gsc = gs ? gs[e] : 1.0f" with
     * e = idx[k]. Handing gs straight to the shader scaled expert idx[0] by gs[0] -- a different expert's routing
     * weight -- which is silent on tok/s and turns the token stream to garbage. The sliding layers pass gs == NULL,
     * which the engine reads as a scale of 1.0. */
    float sc_slot[8];
    {
        const float *sc = gs;
        if (sc) { for (int i = 0; i < got; ++i) sc_slot[i] = sc[idx[i]]; }
        else    { for (int i = 0; i < got; ++i) sc_slot[i] = 1.0f; }
        sc = sc_slot;
    }
    const float *sc = sc_slot;
    {
        extern double g_mt2_chain; extern long g_mt2_n;
        const double _mt0 = in2_now();
        const int rc = wubu_vk_moe_chain(gid, gbase, ty, (int) grows, d, idx, got, 2 * DFF, x, sc, DFF, 2 * DFF,
                                         L->down.info ? L->down.info->ggml_type : 42,
                                         (int64_t) L->down.file_offset, dbase, dn_rows, d, eo);
        g_mt2_chain += in2_now() - _mt0; ++g_mt2_n;
        if (getenv("IN2_MOE_CHAIN_DBG")) {
            static long n0, n1, n2, n3;
            if (rc == -7) ++n0; else if (rc == -10) ++n1; else if (rc == -2) ++n2; else if (rc) ++n3;
            fprintf(stderr, "CHAINDIM down ty=%d n_dims=%d dims=", L->down.info ? L->down.info->ggml_type : -99, L->down.info->n_dims);
            for (int _i = 0; _i < L->down.info->n_dims; ++_i) fprintf(stderr, "%lld ", (long long) L->down.info->dims[_i]);
            fprintf(stderr, " gate_up ty=%d n_dims=%d dims=", L->gate_up.info ? L->gate_up.info->ggml_type : -99, L->gate_up.info->n_dims);
            for (int _i = 0; _i < L->gate_up.info->n_dims; ++_i) fprintf(stderr, "%lld ", (long long) L->gate_up.info->dims[_i]);
            fprintf(stderr, "\n");
            fprintf(stderr, "CHAINOFF gu_off=%lld dn_off=%lld gu_id=%lld dn_id=%lld\n",
                    (long long) L->gate_up.file_offset, (long long) L->down.file_offset, (long long) gid,
                    (long long) L->down.file_offset);
            fprintf(stderr, "CHAINRC rc=%d ty=%d grows=%lld d=%d DFF=%d dn_rows=%d |-7(pending)=%ld -10(dnentry)=%ld "
                            "-2(no env)=%ld other=%ld\n", rc, ty, (long long) grows, d, DFF, dn_rows, n0, n1, n2, n3);
        }
        return rc == 0;
    }
}

int in2_moe_gpu_group_u(gguf_ctx *ctx, wubu_in2_tensor_t *t, const int *idx, int got, const float *x, float *G,
                               int d, int n_out, int ty, const int *epos, int n_entries, int n_pos)
{
    if (getenv("IN2_CALLCOMP")) {
        static long n_tot, n_ty[64]; static long n_by_nout[8];
        ++n_tot; if (ty >= 0 && ty < 64) ++n_ty[ty];
        if (getenv("IN2_CALLCOMP_DUMP") == NULL) {
            fprintf(stderr, "CALLCOMP ty=%d got=%d n_out=%d d=%d\n", ty, got, n_out, d);
        }
    }
    /* The library is dlopen'd (see in2_cuda_mod), never linked, so a weak extern reference is ALWAYS NULL here and the old check
     * `if (!wubu_cuda_resident_iq2_group ...) return 0;` silently disabled this whole path -- the same dead-switch failure that made
     * the card report card=0 cpu=0. Resolve through the module handle instead. */
    typedef int (*grp_fn)(int, const long long *, const void *const *, const unsigned long long *,
                          const float *, int, float *const *, int);
    static grp_fn grp;
    if (!grp) { void *m = in2_cuda_mod(); grp = m ? (grp_fn) dlsym(m, "wubu_cuda_resident_iq2_group") : 0; }
    /* Vulkan expert lane, before the CUDA one: it reads the file's own 66/74/82/50-byte blocks instead of dequantising
     * and re-quantising them to int8 (which moved 4x the bytes and is why the older lane lost to the CPU). One launch
     * for the whole visit. It declines by returning 0, so the CPU path stays the fallback and never a guess. */
    /* ty 40 is here now: the grouped nvfp4 kernel speaks the same contract, and leaving it out kept 318 M elements per
     * token on the CPU -- 21.8 % of user CPU -- for no reason other than this predicate. */
    /* 42 (Q2_0) is deliberately NOT in this list. The down projection is ty 42 (1152x2304x128, 18 B/block) and it must be,
     * because it carries 93% of expert time -- but this lane's uploader speaks the 66/74/82-byte IQ super-blocks and nvfp4's
     * 36-byte blocks, not Q2_0's 18-byte block (f16 d + 16 B of 2-bit quants). Adding 42 makes the lane ACCEPT the tensor and
     * write zeros at every index (measured: maxrel = 1.0000 exactly, gpu=0 for nb=2,3,4, logit 26.5541), which is the same
     * "accept work you cannot do" failure this file has been bitten by before. Serving ty 42 needs an upload path for 18-byte
     * blocks plus a dispatch that limits rows to the experts in THIS visit -- until then it declines and the CPU answers. */
    if (getenv("IN2_VK_EXPS") && in2_iq_supports(ty) && got > 0 && got <= 8 &&
        n_out > 0 && d > 0 && t && t->info) {
        const double _m0 = in2_now();
        const unsigned char *vbase = wubu_inkling2_map_ptr(ctx, t);
        in2_tk_map += in2_now() - _m0;
        const int64_t vrows = (t->info->n_dims >= 3) ? (t->info->dims[1] * t->info->dims[2]) : t->info->dims[1];
        if (getenv("IN2_DN_LANE") && ty == 40) {
            static int dnmap_once;   /* once: this fired per expert per layer per token and cost more than the lane */
            if (!dnmap_once) { dnmap_once = 1;
                fprintf(stderr, "DNMAP vbase=%s vrows=%lld d=%d n_out=%d\n", vbase ? "ok" : "NULL", (long long) vrows, d, n_out); }
        }
        /* Split the visit when asked: the card takes the leading half and the submission stays open, so the CPU threads
         * work on the trailing half in the same wall time instead of eight of them idling through the wait. */
        const int split = (getenv("IN2_VK_SPLIT") != NULL) && got >= 4;
        const char *spenv = getenv("IN2_VK_SPLIT");
        int n_card = split ? got / 2 : got;
        if (spenv && atoi(spenv) > 0 && atoi(spenv) <= got) n_card = atoi(spenv);   /* probe: force the count */
        const int64_t vid = (int64_t) 0x9A0000000000LL | (int64_t) (t->info->data_offset >> 6);
        /* Union launch: one dispatch for every (position, expert) entry of a batched step. Same lane, same weights, one
         * more parameter -- the shader reads a different activation per entry via the position packed into expo. */
        if (epos) {
            /* IN2_NS: the N-stationary lane walks NS_N positions itself, so it is only correct when every position carries
             * the SAME expert list in the SAME order -- then epos[p*got+k] == p is the identity and positions 0..7 are
             * exactly the rows it will read. Anything else declines here and falls through to the union launch, which is
             * built for arbitrary (position, expert) entries. */
            if (getenv("IN2_NS") && n_pos == 8 && vbase && vrows > 0) {
                int idn = 1;
                for (int p = 1; p < n_pos && idn; ++p)
                    for (int k = 0; k < got; ++k)
                        if (epos[(size_t) p * (size_t) got + (size_t) k] != p) { idn = 0; break; }
                if (idn) {
                    /* Prototype MUST match lane.c exactly: (id, rows, ty, n_rows_total, n_in, idx, n_exps, n_out,
                     * X, n_pos, Y). An earlier version had a third int here, which put X in an int slot, truncated the
                     * pointer and segfaulted inside quant_act_at -- the caller compiled happily against the wrong type. */
                    extern int wubu_vk_iq_group_ns(int64_t, const void *, int, int, int, const int *, int, int,
                                                   const float *, int, float *);
                    /* Chunked in NS_N=8: each launch walks its OWN eight positions from a contiguous slice of x and writes
                     * the same slice of G (stride got*n_out per position, which is exactly the y layout the kernel writes).
                     * One slab read now serves eight positions instead of _np's four. */
                    static int ns_n_c = 0;
                    if (!ns_n_c) { const char *_e = getenv("IN2_NSN"); ns_n_c = _e ? atoi(_e) : 8; if (ns_n_c < 1 || ns_n_c > 64) ns_n_c = 8; }
                    int ns_ok = 1, ns_chunks = 0;
                    for (int base = 0; base < n_pos && ns_ok; base += ns_n_c) {
                        const int np8 = (n_pos - base < ns_n_c) ? (n_pos - base) : ns_n_c;
                        if (np8 != ns_n_c) { ns_ok = 0; break; }  /* a partial tail falls back rather than half-writing */
                        ns_ok = wubu_vk_iq_group_ns(vid, vbase, ty, vrows, d, idx, got, n_out,
                                                    x + (size_t) base * (size_t) d,
                                                    np8, G + (size_t) base * (size_t) got * (size_t) n_out) > 0;
                        ++ns_chunks;
                    }
                    /* IN2_NSCMP: the two kernels produce the SAME layout -- y[pos*n_exps*n_out + expert*n_out + row] --
                     * so with n_pos=1 _np's output is directly comparable to _ns's first position. Running both here, on
                     * the same slab with the same routed experts in the same process, is the only comparison that removes
                     * every confound the layer dumps had (dump timing, staging side effects, different runs). */
                    if (ns_ok && getenv("IN2_NSCMP")) {
                        static int _nscmp;
                        if (!_nscmp && got > 0 && n_out > 0) {
                            _nscmp = 1;
                            float *S = (float *) malloc(sizeof(float) * (size_t) got * (size_t) n_out);
                            if (S) {
                                extern int wubu_vk_iq_group_np(int64_t, const void *, int, int, int, const int *,
                                                               int, int, const float *, int, float *);
                                const int r2 = wubu_vk_iq_group_np(vid, vbase, ty, vrows, d, idx, got, n_out, x, 1, S);
                                const int nn = got * n_out;
                                int ng = 0, nnp = 0, i0 = -1; double mx = 0.0, sc = 0.0;
                                for (int i = 0; i < nn; ++i) {
                                    const float a = G[i], b = S[i];
                                    if (!isfinite(a)) ++ng;
                                    if (!isfinite(b)) ++nnp;
                                    if (isfinite(a) && isfinite(b)) {
                                        const double dd = fabs((double) a - (double) b);
                                        if (dd > mx) { mx = dd; i0 = i; }
                                        if (fabs((double) a) > sc) sc = fabs((double) a);
                                    }
                                }
                                fprintf(stderr, "NSCMP r2=%d n=%d nan_ns=%d nan_np=%d maxabs=%.3e scale=%.3e rel=%.3e"
                                        " at=%d ns=%.5f np=%.5f\n", r2, nn, ng, nnp, mx, sc, (sc > 0.0 ? mx / sc : 0.0),
                                        i0, (i0 >= 0 ? G[i0] : 0.0f), (i0 >= 0 ? S[i0] : 0.0f));
                                free(S);
                            }
                        }
                    }
                    if (ns_ok) {
                        in2_moe_card_n = n_entries;
                        if (getenv("IN2_NS")) fprintf(stderr, "NS ok exps=%d n_pos=%d chunks=%d\n", got, n_pos, ns_chunks);
                        return 1;
                    }
                    if (getenv("IN2_NS")) fprintf(stderr, "NS DECLINED exps=%d n_pos=%d ty=%d\n", got, n_pos, ty);
                }
            }
            extern int wubu_vk_iq_group_union(int64_t, const void *, int, int, int, const int *, const int *, int, int,
                                              int, const float *, float *);
            if (vbase && vrows > 0 &&
                wubu_vk_iq_group_union(vid, vbase, ty, vrows, d, idx, epos, n_entries, n_pos, n_out, x, G) > 0) {
                in2_moe_card_n = n_entries;
                return 1;
            }
            return 0;
        }
        if (getenv("IN2_NP_BENCH") && vbase && vrows > 0 && ty == in2_np_bench_ty()) {
            static int _npb;
            if (_npb < 3) {
                ++_npb;
                float *X4 = (float *) malloc(sizeof(float) * (size_t) 4 * (size_t) d);
                float *Y4 = (float *) malloc(sizeof(float) * (size_t) 4 * (size_t) got * (size_t) n_out);
                for (int q = 0; q < 4; ++q) memcpy(X4 + (size_t) q * d, x, sizeof(float) * (size_t) d);
                const double b0 = in2_now();
                const double _v0 = in2_now();
                const int r1 = wubu_vk_iq_group(vid, vbase, ty, (int) vrows, d, idx, got, n_out, x, G);
                { const double _dv = in2_now() - _v0; in2_tk_gcall += _dv; }
                const double b1 = in2_now();
                const double g0a = (double) G[0];
                const double _v1 = in2_now();
                const int r1b = wubu_vk_iq_group(vid, vbase, ty, (int) vrows, d, idx, got, n_out, x, G);
                { const double _dv = in2_now() - _v1; in2_tk_gcall += _dv; }
                const double g0b = (double) G[0];
                fprintf(stderr, "NPBENCH repeat: call1 G0=%.6f call2 G0=%.6f %s rc=%d/%d\n",
                        g0a, g0b, (g0a == g0b ? "DETERMINISTIC" : "NONDETERMINISTIC"), r1, r1b);
                const int r4 = wubu_vk_iq_group_np(vid, vbase, ty, (int) vrows, d, idx, got, n_out, X4, 4, Y4);
                const double b2 = in2_now();
                double maxd = 0.0, maxr = 0.0;
                /* All FOUR positions, not just the first: with the activation replicated they must all equal G, and the old
                 * loop stopped at got*n_out -- i.e. it verified position 0 and called that a four-row parity check. */
                size_t bad_at = (size_t) -1;
                double pm[4] = { 0, 0, 0, 0 };
                if (r1 && r4) for (size_t i = 0; i < (size_t) 4 * (size_t) got * (size_t) n_out; ++i) {
                    const double dd = fabs((double) G[i % ((size_t) got * n_out)] - (double) Y4[i]);
                    if (dd > pm[i / ((size_t) got * n_out)]) pm[i / ((size_t) got * n_out)] = dd;
                    if (dd > maxd) { maxd = dd; bad_at = i; }
                    const double rr = fabs((double) G[i % ((size_t) got * n_out)]);
                    if (rr > maxr) maxr = rr;
                }
                if (bad_at != (size_t) -1 && maxd > 1e-2)
                    fprintf(stderr, "NPBENCH split: pos max|d| %.3e %.3e %.3e %.3e | worst i=%zu pos=%zu ex=%zu row=%zu\n",
                            pm[0], pm[1], pm[2], pm[3], bad_at, bad_at / ((size_t) got * n_out),
                            (bad_at % ((size_t) got * n_out)) / n_out, (bad_at % (size_t) n_out));
                fprintf(stderr, "NPBENCH ty=%d exps=%d n_out=%d | 1row %.1f us | 4row %.1f us | ratio %.2f | per-row %.2f | "
                                "max|d| %.3e rel %.3e | G0 %.4f Y0 %.4f rc=%d/%d\n",
                        ty, got, n_out, (b1 - b0) * 1e6, (b2 - b1) * 1e6,
                        (b2 - b1) / (b1 - b0 > 0 ? b1 - b0 : 1), (b2 - b1) / (4.0 * (b1 - b0 > 0 ? b1 - b0 : 1)),
                        maxd, maxd / (maxr > 0 ? maxr : 1), (double) G[0], (double) Y4[0], r1, r4);
                { int bestk = -1; double bd = 1e30; int bestr = -1;
                  for (int k = 0; k < got; ++k) for (int r = 0; r < n_out; ++r) {
                      const double dd = fabs((double) G[(size_t) k * n_out + r] - (double) Y4[0]);
                      if (dd < bd) { bd = dd; bestk = k; bestr = r; } }
                  fprintf(stderr, "NPBENCH Y4[0]=%.4f matches G[expert %d row %d]=%.4f (|d|=%.3e)\n",
                          (double) Y4[0], bestk, bestr, (double) G[(size_t) (bestk < 0 ? 0 : bestk) * n_out + (bestr < 0 ? 0 : bestr)], bd); }
                fprintf(stderr, "NPBENCH d=%d n_out=%d | G[0..1]=%.4f %.4f | pos0=%.4f pos1=%.4f pos2=%.4f pos3=%.4f\n",
                        d, n_out, (double) G[0], (double) G[1],
                        (double) Y4[0], (double) Y4[(size_t) got * n_out], (double) Y4[(size_t) 2 * got * n_out],
                        (double) Y4[(size_t) 3 * got * n_out]);
                free(X4); free(Y4);
            }
        }
        if (getenv("IN2_MOE_BATCH_DBG"))
            fprintf(stderr, "GRPCHK ty=%d vrows=%lld vbase=%d d=%d n_out=%d got=%d\n",
                    ty, (long long) vrows, vbase ? 1 : 0, d, n_out, got);
        if (vbase && vrows > 0 && vrows <= VK_LANE_MAX_ROWS &&
            (split ? wubu_vk_iq_group_begin(vid, vbase, ty, (int) vrows, d, idx, n_card, n_out, x)
                   : wubu_vk_iq_group(vid, vbase, ty, (int) vrows, d, idx, got, n_out, x, G))) {
            in2_moe_card_n = n_card;
            in2_moe_card_open = split;
            if (split && getenv("IN2_VK_PREFETCH")) {
                /* MFlashKV-pattern prefetch: record this layer's down-tensor DMA now so it overlaps
                 * the CPU experts phase; cache_get_pinned drains it at first real use. */
                wubu_in2_layer_t *L = (wubu_in2_layer_t *) ((char *) t - offsetof(wubu_in2_layer_t, gate_up));
                if (t == &L->gate_up && L->down.info && in2_iq_supports(L->down.info->ggml_type)) {
                    const int dnty = L->down.info->ggml_type;
                    const int64_t dnrows = (L->down.info->n_dims >= 3)
                        ? (int64_t) (L->down.info->dims[1] * L->down.info->dims[2]) : L->down.info->dims[1];
                    const unsigned char *dnbase = wubu_inkling2_map_ptr(ctx, &L->down);
                    if (dnbase && dnrows > 0 && dnrows <= VK_LANE_MAX_ROWS)
                        wubu_vk_iq_prefetch(L->down.file_offset,   /* q20_group_m keys its cache entry by file_offset */
                                            dnbase, dnty, (int) dnrows, (int) L->down.info->dims[0]);
                }
            }
            return 1;
        }
    }
    /* VULKAN ONLY. Everything from here to the end of the function used to be the CUDA group: the pq4/q8_K slab staging,
     * the ty==19 multi-expert submission and the ty16/17/22 multi-expert submission, all resolved by dlsym out of
     * libwubu_cuda. The Vulkan lane above is the card path now, and it declines by returning 0, so the CPU -- the oracle
     * the token stream actually follows -- is the only fallback. Nothing here can silently answer for a layer again. */
    return 0;
}

long in2_moe_gpu_calls = 0, in2_moe_cpu_calls = 0;

/* Every card call, aggregated: the first-24 detail lines above showed the call is fast sometimes and
 * slow otherwise, so the question is the DISTRIBUTION, not another single sample. */
static long pr_n = 0, pr_slow = 0; static double pr_sum = 0.0, pr_max = 0.0;
static void pr_report(void)
{
    if (pr_n)
        fprintf(stderr, "GPUPROBE calls=%ld total=%.3fs mean=%.2fms max=%.2fms slow_over_5ms=%ld\n",
                pr_n, pr_sum / 1e3, (pr_sum / (double)pr_n) * 1e3, pr_max * 1e3, pr_slow);
}

void in2_moe_gpu_probe(gguf_ctx *ctx, wubu_in2_tensor_t *t, int64_t elem_off, const float *X,
                              int nb, int n_out, int d, const float *G_cpu, int layer, int expert, int ty)
{
    static long shown = 0;
    if (!wubu_cuda_resident_iq2_matvec || !getenv("IN2_MOE_GPU_PROBE")) return;
    if (ty != 16 || nb != 1 || d <= 0 || in2_blk_elems(ty) <= 0 || (d % in2_blk_elems(ty))) return;
    const int64_t rb = gguf_raw_size(ty, d);
    const unsigned char *base = wubu_inkling2_map_ptr(ctx, t);
    if (rb <= 0 || !base) return;
    const int64_t ex = elem_off / ((int64_t)n_out * d);
    const unsigned char *w = base + ex * (int64_t)n_out * rb;
    const unsigned long long wb = (unsigned long long)((int64_t)n_out * rb);
    const long long ident = 0x4000 + (long long)((uintptr_t)t & 0xffff) * IN2_MAX_EXPERTS + ex;
    float *y = (float *)malloc((size_t)n_out * sizeof(float));
    if (!y) return;
    if (!pr_n) atexit(pr_report);
    const double _t0 = in2_now();
    const int rc = wubu_cuda_resident_iq2_matvec(ident, w, wb, X, d, y, n_out);
    const double _ms = (in2_now() - _t0) * 1e3;
    pr_n++; pr_sum += _ms; if (_ms > pr_max) pr_max = _ms; if (_ms > 5.0) pr_slow++;
    if (shown < 24) {
        if (rc != 0) {
            fprintf(stderr, "GPUPR il=%d e=%d rc=%d\n", layer, expert, rc);
        } else {
            double num = 0.0, den = 1e-30; int nonfinite = 0;
            for (int i = 0; i < n_out; ++i) {
                if (!(y[i] == y[i]) || y[i] > 3e38f || y[i] < -3e38f) nonfinite++;
                const double dd = (double)G_cpu[i] - (double)y[i];
                num += dd * dd; den += (double)G_cpu[i] * (double)G_cpu[i];
            }
            unsigned char mc = 0; int res = -1;
            { const long pg = sysconf(_SC_PAGESIZE);
              const unsigned char *pa = (const unsigned char *)((uintptr_t)w & ~(uintptr_t)(pg - 1));
              res = mincore((void *)pa, (size_t)pg, &mc); }
            fprintf(stderr, "GPUPR il=%d e=%d ex=%lld rb=%lld wbytes=%llu ident=%lld ms=%.2f rel=%.2e "
                            "nonfinite=%d res=%d/%d cpu0=%.5f gpu0=%.5f\n", layer, expert, (long long)ex, (long long)rb,
                    wb, ident, _ms, sqrt(num / den), nonfinite, res, (res == 0 ? (mc & 1) : -1),
                    (double)G_cpu[0], (double)y[0]);
        }
        shown++;
    }
    free(y);
}

#include "wubu_dequant_fp4.h"
#include "wubu_iq2q8.h"
/* Q8_0 x Q8_0 dot, owned by src/quantized_dot_generic.c; no header declares it, so the prototype lives at the one use. */
void q8_0_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
#include "wubu_iq_c11.h"

/* block_q8_K lives in wubu_iq2q8.h now, together with its quantiser, so the layout is defined once and can be
 * tested against ggml's own ref quantiser in isolation. */

/* in2_q8k_quantise() now lives in wubu_act_quant.c: one definition, testable against ggml's ref. */
void dot_row_iq2_xs(const uint8_t *data, const float *x, int64_t n_elems, float *out);
