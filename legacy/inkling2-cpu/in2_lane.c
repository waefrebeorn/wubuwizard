/* in2_lane.c -- the quantised matvec dispatch: resident-GPU adapters, in2_matvec_quant_impl,
 * in2_matvec_nt_impl, and the mt/nt public entries.
 *
 * Split leaf 8 of wubu_inkling2_fwd.c, same method as leaves 1-7: bodies moved whole, same names.
 * The helpers/counters these bodies call stay in the forward, de-staticed through in2_fwd_internal.h
 * (in2_try_f16*, in2_rows_parallel, in2_ty_verified, in2_tensor_to_f32, the gpu-resident stubs,
 * in2_stage_note, in2_kernels_enabled, in2_iq_supports; the per-type and per-lane counters).
 * The weak lane externs (wubu_vk_matvec*, iq_group*) are declared in the seam, as before.
 */
#define _GNU_SOURCE 1
#include "in2_fwd_internal.h"
#include <pthread.h>
#include "wubu_vk_lane.h"   /* VK_LANE_MAX_ROWS owner */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <immintrin.h>
#include "wubu_iq2q8.h"
#include "wubu_vk_gemm_i8.h"   /* fp16 coopmat GEMM (prefill weight-pass accumulation) */
#include <time.h>

/* Quantised resident GPU GEMV: the GPU reads the model's OWN bytes (Q8_0 / Q6_K) through kernels verified against
 * the CPU owners by tools/iq2_gpu_ab.c (Q8_0 4.799e-07, Q6_K 1.295e-06). Unlike the f16 lane this cannot perturb the
 * arithmetic, because it never widens a weight. */
static void *g_q_fn[10];
/* ADAPTER for the nt-aware Q6_K slot (g_q_fn[8]). Slot convention: 0 = all handled, 1 = fall back.
 * Counters exist because "did it actually run on the card" is not visible from the outside: the lane's own gate can
 * decline per call, and a silent fallback looks exactly like a slow card. */
static long g_q6nt_hit, g_q6nt_miss;
/* One core for every quantised type the batched lane can take; `ty` is the whole difference between the slots. It used to
 * hardcode 14, which is why slot 9 (Q8_0 -- 54% of prefill in the profile) had no adapter at all and g_q_fn[9] was read
 * but never assigned: the nt-aware Q8_0 path was dead code. */
static int in2_nt_lane_adapt(int ty, long long off, const void *src, unsigned long long nbytes,
                             const float *X, int nn, int n_in, float *Y, int n_out)
{
    (void) nbytes;
    if (nn <= 0 || !X || !Y || !src) return 1;
    /* ONE submission for the whole batch. The per-token loop measured 2.1 ms a dispatch (1680 per 44-token prompt) and
     * landed exactly level with the scalar dot it replaced; the same kernel behind one fence per batch is the point.
     *
     * IN2_TILED selects the BM=64 x BN=64 tiled kernel; IN2_TILED_CHECK runs both card paths on the same batch and
     * prints their worst relative difference, which is the gate a re-tiled kernel has to pass before any timing. */
    const int use_tiled = wubu_vk_matvec_tiled && getenv("IN2_TILED");
    if (use_tiled && getenv("IN2_TILED_CHECK") && wubu_vk_matvec_multi) {
        static int once;
        float *Y2 = (float *) malloc((size_t) nn * (size_t) n_out * sizeof(float));
        int ok2 = 0;
        if (Y2) {
            ok2 = 1;
            for (int i = 0; i < nn; ++i)
                if (!wubu_vk_matvec(off, src, ty, n_out, n_in,
                                    X + (size_t) i * (size_t) n_in, Y2 + (size_t) i * (size_t) n_out)) { ok2 = 0; break; }
        }
        if (Y2 && ok2 && wubu_vk_matvec_tiled(off, src, ty, n_out, n_in, X, nn, Y)) {
            /* Scale by the vector's own magnitude, NOT per element: dividing by a near-zero element turns 7e-8 of
             * float association into a 9e-3 "error" and sends you hunting a bug that is not there. */
            double scale = 0.0;
            for (size_t i = 0; i < (size_t) nn * (size_t) n_out; ++i)
                if (fabs((double) Y2[i]) > scale) scale = fabs((double) Y2[i]);
            if (scale <= 0.0) scale = 1.0;
            double worst = 0.0;
            for (size_t i = 0; i < (size_t) nn * (size_t) n_out; ++i) {
                const double r = fabs((double) Y[i] - (double) Y2[i]) / scale;
                if (r > worst) worst = r;
            }
            size_t wi = 0; double wv = 0.0;
            for (size_t i = 0; i < (size_t) nn * (size_t) n_out; ++i) {
                const double r = fabs((double) Y[i] - (double) Y2[i]) / scale;
                if (r > wv) { wv = r; wi = i; }
            }
            if (!once++) fprintf(stderr, "TILEDCHECK nn=%d rows=%d worst_rel=%.3e at tok=%zu row=%zu tiled=%.6f ref=%.6f\n",
                                 nn, n_out, worst, wi / (size_t) n_out, wi % (size_t) n_out, Y[wi], Y2[wi]);
            free(Y2); g_q6nt_hit += nn; return 0;
        }
        free(Y2);
    }
    if (!(use_tiled ? wubu_vk_matvec_tiled(off, src, ty, n_out, n_in, X, nn, Y)
                    : wubu_vk_matvec_multi(off, src, ty, n_out, n_in, X, nn, Y))) {
        ++g_q6nt_miss; if (getenv("IN2_Q6NT_DBG"))
            fprintf(stderr, "Q6NT miss nn=%d hit=%ld miss=%ld\n", nn, g_q6nt_hit, g_q6nt_miss); return 1;
    }
    g_q6nt_hit += nn;
    if (getenv("IN2_Q6NT_DBG") && ((g_q6nt_hit % 240) == 0))
        fprintf(stderr, "Q6NT ok hit=%ld miss=%ld\n", g_q6nt_hit, g_q6nt_miss);
    return 0;
}


static int in2_q6nt_lane_adapt(long long off, const void *src, unsigned long long nb,
                               const float *X, int nn, int n_in, float *Y, int n_out)
{ return in2_nt_lane_adapt(14, off, src, nb, X, nn, n_in, Y, n_out); }
static int in2_q8nt_lane_adapt(long long off, const void *src, unsigned long long nb,
                               const float *X, int nn, int n_in, float *Y, int n_out)
{ return in2_nt_lane_adapt(8, off, src, nb, X, nn, n_in, Y, n_out); }
static int in2_q4knt_lane_adapt(long long off, const void *src, unsigned long long nb,
                               const float *X, int nn, int n_in, float *Y, int n_out)
{ return in2_nt_lane_adapt(12, off, src, nb, X, nn, n_in, Y, n_out); }
/* The nt (prefill) lane offer, IN2_GPU_NT only. DN_LANE deliberately does NOT imply it (measured 2026-12-06:
 * DN+NT = 49.2 s vs DN-only 5.4 s interleaved median -- the dense nt tensors and the DN union set jointly
 * exceed the one residency budget, so both thrash: 2926 uploads vs 1259. CPU prefill streams dense weights
 * from RAM at ~50 GB/s, faster than PCIe repack+upload for one-shot tensors. Revisit when the lane gets
 * partitioned budgets or a streaming (non-resident) upload path. */
static int in2_gpu_nt_on(void) { return getenv("IN2_NO_GPU_NT") == NULL; } /* default ON (cpu-stinky crash order) */

/* Streaming GPU prefill (nt > 1) for the DN lane: weights are repacked + DMA'd once per tensor into
 * ephemeral device buffers and dispatched weight-stationary over <=8-token tiles -- nothing enters the
 * residency cache, so prefill cannot evict the decode working set (the resident nt path measured 49 s
 * vs 5.4 s under DN_LANE from exactly that thrash). Chunked here; decline = CPU rows. */
static int in2_stream_prefill(int ty, const void *src, int n_out, int n_in, const float *X, int nt, float *Y)
{
    /* nt>=512 only: measured crossover -- at prompt=10 the per-tensor repack+DMA fixed cost loses ~1.4 s,
     * at 512 it washes, at 1024 it wins ~6% (76.6 vs 81.7 s). Long-context token streams may diverge from
     * the CPU oracle at near-tie argmaxes (first diff at generated token ~8 of 527 at prompt=512) -- the
     * same float-association class as the K-quant lane, accepted for batched prefill. */
    if (nt < 512 || !src || !X || !Y || getenv("IN2_NO_STREAM_PREFILL") || !getenv("IN2_DN_LANE")
        || !wubu_vk_matvec_bt_stream) return 0;
    return wubu_vk_matvec_bt_stream(src, ty, n_out, n_in, X, nt, Y);   /* one upload, lane tiles internally */
}

static int   g_q_tried = 0;
static HMODULE g_q_h;
/* Every one of these is defined in build/wubu_cuda_iq2.o and was ALREADY LINKED into the binary, but the only way the
 * engine reached them was GetProcAddress on a Windows "wubu_cuda.dll" -- which does not exist on Linux, so the pointers
 * stayed NULL and every IN2_GPU_* flag silently ran the CPU path. Weak, so a CPU-only build still links. */
extern int wubu_cuda_resident_q8_matvec(long long, const void *, unsigned long long, const float *, int, float *, int) __attribute__((weak));
extern int wubu_cuda_resident_q6k_matvec(long long, const void *, unsigned long long, const float *, int, float *, int) __attribute__((weak));
extern int wubu_cuda_resident_iq2_matvec(long long, const void *, unsigned long long, const float *, int, float *, int) __attribute__((weak));
extern int wubu_cuda_resident_iq4xs_matvec(long long, const void *, unsigned long long, const float *, int, float *, int) __attribute__((weak));
extern int wubu_cuda_resident_q2_matvec(long long, const void *, unsigned long long, const float *, int, float *, int) __attribute__((weak));
extern int wubu_cuda_resident_iq2s_matvec(long long, const void *, unsigned long long, const float *, int, float *, int) __attribute__((weak));
extern int wubu_cuda_resident_q4k_matvec(long long, const void *, unsigned long long, const float *, int, float *, int) __attribute__((weak));
extern int wubu_cuda_resident_q5k_matvec(long long, const void *, unsigned long long, const float *, int, float *, int) __attribute__((weak));

extern int wubu_cuda_iq2_warm(void) __attribute__((weak));

static void *in2_qsym(int ty);

/* Resolve any other entry point from the same lane library (the handle is created once, in in2_qsym). */
static void *in2_qsym_any(const char *sym)
{
    /* VULKAN ONLY: CUDA is not a backend of this engine any more, so no symbol is ever handed out. Returning NULL here
     * switches off every GPU form reached through it at once -- the q2q8 n_t= path, the multi-expert down, the nvfp4
     * entry -- and each of those call sites already treats NULL as "decline" and falls to the CPU. */
    (void) sym; (void) g_q_h; (void) g_q_tried;
    return NULL;
}

static void *in2_qsym(int ty)
{
    /* VULKAN ONLY. This was the other CUDA door: a LoadLibraryA("wubu_cuda.dll") loader kept for the shim. It is shut. */
    (void) ty;
    g_q_tried = 1;
    return NULL;
}


/* ---- the GEMV row driver: why decode was single-threaded ------------------------------------------------
 *
 * Every per-type branch in the quantised dispatchers ended in the same loop:
 *
 *     for (int o = 0; o < n_out; ++o) y[o] = in2_dot_<type>_f32(src + o * rb, x, n_in);
 *
 * with no `#pragma omp` anywhere, so a decode step ran one core no matter what OMP_NUM_THREADS said. Measured:
 * 2.31 tok/s at 8 threads, 1.94 at 16, 2.11 at 24 -- all noise, because the loop was serial all along -- and the
 * Q8_0 attention tensors (0.36 GiB, 4.5% of the model) burned 0.5 s per three tokens at 0.78 GB/s against a measured
 * 29 GB/s read roofline on this box.
 *
 * Each output row reads only X row i and weight row o and writes its own slot of Y, so the partition is EXACT: the
 * result is bit-identical at any thread count (no reduction, no reordering of adds). That is what makes this safe to
 * switch on without moving a parity digit.
 */

static float in2_dot_iq3_xxs_row(const uint8_t *row, const float *x, int n_in)
{
    return (float) in2_dot_iq3_xxs_f32(row, x, (int64_t) n_in);
}

/* in2_gemv_min_macs lives in in2_quant.c; declared in in2_fwd_internal.h. */

/* (The rows_q8_nt ownership note above in2_quant.c covers the panel/multi-token forms.) */
/* One owner of the card GEMM. Returns 1 if the projection ran on the card, 0 if the switch is off or below threshold.
 * Under IN2_GPU_GEMM there is NO CPU fallback: a card failure aborts, because a silent fallback makes every timing CPU-bound
 * by construction and that is how a "GPU" number was published about a path that was 88 % CPU. */
void *in2_cuda_mod(void);   /* definition in in2_moe.c (leaf 7) */   /* sole owner of the CUDA dlopen handle; defined far below */
/* in2_gpu_gemm_try and every CUDA residency form it reached were DELETED here: VULKAN IS THE BACKEND. The whole
 * helper was a dlsym into libwubu_cuda and it aborted the process when the symbol was missing, which is no way to
 * fall back. The CPU path below is the oracle, and the Vulkan lane answers before it when the tensor fits. */


/* The quantised row kernels (rows_q8_nt/rows_q8, matvec_nt3, gemv_rows) and the mv arena
 * live in in2_quant.c; declared in in2_fwd_internal.h. */

/* CPU-stinky gate (user order 2026-12-09): shipping engine must not compute quant dots
 * on the host. GPU lane declines are fatal; IN2_ALLOW_STINKY_CPU=1 is the explicit oracle escape. */
void in2_stinky_die(const char *site, int ty) {   /* shared: fwd norms gate through this too */
    if (getenv("IN2_ALLOW_STINKY_CPU")) return;
    fprintf(stderr, "CRASH(cpu-stinky): %s ty=%d -- GPU or die (set IN2_ALLOW_STINKY_CPU=1 to re-admit the fossil)\n", site, ty);
    abort();
}
int in2_matvec_quant_impl(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t elem_off,
                     const float *x, int n_out, int n_in, float *y)
{
    in2_mv_reset();   /* per-call bump: everything allocated below dies with this call */
    IN2_PH_SCOPE(_ph, 2);
    /* Bind the nt lane adapters at entry, not lazily inside the ty14 block: g_q_fn[9] (Q8_0 nt) was only bound
     * once the ty14 branch had run, so early ty8 nt calls silently took the CPU; g_q_fn[6] (Q4_K nt) was never
     * bound at all and its offer below was dead code since the CUDA quarantine. */
    if (!g_q_fn[6] && wubu_vk_matvec_multi) g_q_fn[6] = (void *) in2_q4knt_lane_adapt;
    if (!g_q_fn[8] && wubu_vk_matvec) g_q_fn[8] = (void *) in2_q6nt_lane_adapt;
    if (!g_q_fn[9] && wubu_vk_matvec_multi) g_q_fn[9] = (void *) in2_q8nt_lane_adapt;
    /* IQ1_S (type 19) -- THE EXPERT GATE_UP. ggml's enum puts IQ1_S at 19 (IQ2_S is 22; this tree's own gguf_reader.h
     * agrees), and this dispatcher had no branch for it, so the largest kernel in the forward dequantised every row to
     * f32 before dotting: tools/moe_bench measured 8 experts x (2304x2304) at 1.661 ms / 5 GB/s / 10.0x the 50 GB/s
     * floor. A fused IQ1_S row dot already existed (gguf_reader.c:889) and was never reached. This lives in the impl,
     * not only in the nt dispatcher, because decode calls with nb = 1 and in2_matvec_quant_nt falls through here for
     * `nt <= 1` -- measured PARITY OK and 1.162 ms once routed. */
        /* IQ4_XS (type 23) -- THE LM HEAD, on the card with residency. wubu_cuda_resident_iq4xs_matvec (bound to g_q_fn[3]
     * by in2_qsym) keys its VRAM slot on the ident it is given and uploads raw IQ4_XS bytes only on a miss, which is the
     * contract every other lane in this engine gets wrong by re-uploading per call. The ident carries the chunk offset so
     * each 8192-row slice keeps its own slot and the offset cannot be silently dropped by a cache hit.
     * 240 MB a token at ~24 GB/s on the CPU is 10 ms of an 82 ms token (IN2_SKIP_HEAD), and the CPU-side fused dot was
     * measured to change nothing, so the only remaining lever is the card. */
    if (t && t->info && t->info->ggml_type == 23 && n_out > 0 && n_in > 0 && in2_blk_elems(23) > 0 && (n_in % in2_blk_elems(23)) == 0
        && getenv("IN2_NO_IQ4_GPU") == NULL && getenv("IN2_NO_GPU") == NULL && getenv("IN2_NO_VK_HEAD") == NULL
        && (getenv("IN2_GPU_Q") || getenv("IN2_VK_HEAD") || getenv("IN2_DN_LANE"))) {
        /* Env-gated (measured 2026-12-07: native head token-identical; @128 tok/s inside noise
         * of the CPU head, @32 loses ~1 s to first-touch upload -- so opt-in, not default). */
        const int64_t rb23g = gguf_raw_size(23, n_in);
        /* Vulkan head (the CUDA resident kernel below is quarantined -- in2_qsym always returns NULL now):
         * native IQ4_XS group lane (slot 9, F32 activation, packed qs streamed resident -- no requantise
         * round-trip, so the arithmetic is the CPU oracle's own). The lane gates itself on IN2_VK_HEAD;
         * a decline falls through to the CPU dot. */
        if (rb23g > 0 && !in2_qsym(23)) {
            wubu_in2_tensor_t sh23 = *t;
            const int64_t bo23 = (elem_off == 0) ? 0 : gguf_raw_size(23, elem_off);
            if (bo23 >= 0) {
                sh23.file_offset = t->file_offset + bo23;
                const unsigned char *m23 = wubu_inkling2_map_ptr(ctx, &sh23);
                if (m23) { const int idx0[1] = {0};
                    if (wubu_vk_iq_group(sh23.file_offset, m23, 23, n_out, n_in, idx0, 1, n_out, x, y)) return WUBU_INKLING2_OK; }
            }
        }
        if (rb23g > 0 && in2_qsym(23) && g_q_fn[3]) {
            wubu_in2_tensor_t sh23 = *t;
            const int64_t bo23 = (elem_off == 0) ? 0 : gguf_raw_size(23, elem_off);
            if (bo23 >= 0) {
                sh23.file_offset = t->file_offset + bo23;
                const unsigned char *m23 = wubu_inkling2_map_ptr(ctx, &sh23);
                if (m23) {
                    typedef int (*iq4xs_gpu_sig)(long long, const void *, unsigned long long, const float *,
                                                 int, float *, int);
                    const int g23 = ((iq4xs_gpu_sig) g_q_fn[3])(
                        (long long) sh23.file_offset, (const void *) m23,
                        (unsigned long long) rb23g * (unsigned long long) n_out,
                        x, (int) n_in, y, (int) n_out);
                    if (getenv("IN2_IQ4_DBG")) { static int _n23 = 0; if (_n23++ < 6)
                        fprintf(stderr, "IQ4GPU rc=%d n_out=%d n_in=%d off=%lld wb=%lld\n", g23, n_out, n_in,
                                (long long) sh23.file_offset, (long long) (rb23g * n_out)); }
                    if (g23 == 0) return WUBU_INKLING2_OK;
                }
            }
        }
    }
if (t && t->info && t->info->ggml_type == 19 && n_out > 0 && n_in > 0
        && getenv("IN2_NO_IQ1S_FUSED") == NULL) {
        const int64_t rb19 = gguf_raw_size(19, n_in);
        if (rb19 > 0) {
            wubu_in2_tensor_t sh = *t;
            const int64_t bo19 = (elem_off == 0) ? 0 : gguf_raw_size(19, elem_off);
            if (bo19 >= 0) {
                sh.file_offset = t->file_offset + bo19;
                const unsigned char *msrc = wubu_inkling2_map_ptr(ctx, &sh);
                if (msrc) {
                    if (getenv("IN2_TY19_TRACE")) { static int _t19n = 0; if (_t19n++ < 8)
                        fprintf(stderr, "TY19 call n_out=%d n_in=%d elem_off=%lld bytes=%lld\n",
                                n_out, n_in, (long long)elem_off, (long long)(rb19 * n_out)); }
                    /* Resident GPU lane for the type that holds most of the file. Pinned, not streamed: measured on
                     * a real slab, tools/gpu_iq1s_parity.c puts this kernel at 121.86 G weights/s (0.0436 ms/call,
                     * rel 1.05e-07 against an independent Python oracle) where the 8-thread CPU does 42.7 G. */
                    /* NOT guarded by !omp_in_parallel(): the MoE expert loop runs inside the parallel region (the
                     * comment at the nt dispatcher says so explicitly -- experts reach here through mt -> quant), so
                     * that guard made this branch unreachable and the first three measurements of it a measurement of
                     * the CPU. Concurrency is safe: the resident entry takes g_lane_mutex and each call carries its
                     * own activation vector. */
                    if (getenv("IN2_GPU_EXPS")) in2_gpu_init();   /* binds the lane and uploads ggml's IQ1_S grid */
                    if (getenv("IN2_ACT_TRACE") ) { static int _an=0; if (_an++ < 2)
                        fprintf(stderr, "ACT_WORK elem_off=%lld n_out=%d n_in=%d x=[%.5f %.5f %.5f %.5f]\n",
                                (long long) elem_off, n_out, n_in, x[0], x[1], x[2], x[3]); }
                    if (getenv("IN2_GPU_EXPS") && in2_gpu_iq1s_fn) {
                        typedef int (*iq1s_gpu_sig)(long long, const void *, unsigned long long, const float *,
                                                    int, float *, int);
                        const int g_rc = ((iq1s_gpu_sig) in2_gpu_iq1s_fn)(
                            (long long) sh.file_offset, (const void *) msrc,
                            (unsigned long long) rb19 * (unsigned long long) n_out,
                            x, (int) n_in, y, (int) n_out);
                        if (g_rc == 0) {
                            if (getenv("IN2_GPU_TRACE")) {
                                static int t19 = 0;
                                if (t19++ == 0) fprintf(stderr, "IQ1S-GPU took ident=%lld n_out=%d n_in=%d (first call)\n",
                                                        (long long) sh.file_offset, n_out, n_in);
                            }
                            return WUBU_INKLING2_OK;
                        }
                        if (getenv("IN2_GPU_TRACE")) {
                            static int w19 = 0;
                            if (!w19++) fprintf(stderr, "IQ1S-GPU refused rc=%d n_out=%d n_in=%d\n", g_rc, n_out, n_in);
                        }
                    }
                    if (!getenv("IN2_NO_IQ1S_Q8") &&
                        in2_rows_q8(19, (const void *) msrc, rb19, (int) n_in, (int) n_out, x, y))
                        return WUBU_INKLING2_OK;
                    in2_stinky_die("in2_lane:iq1s_cpu_gemv", 19); /* GPU-or-die: Q8 lane is default-on */
                    in2_gemv_rows(1, n_in, n_out, rb19, msrc, x, y, in2_dot_iq1s_f32, 19);
                    return WUBU_INKLING2_OK;
                }
            }
        }
    }
    if (getenv("IN2_TYSEEN") && t && t->info) {
        static int seen[IN2_TYPE_SLOTS];
        int ty = (int)t->info->ggml_type;
        if (ty >= 0 && ty < IN2_TYPE_SLOTS && !seen[ty]) {
            seen[ty] = 1;
            fprintf(stderr, "TYSEEN %s ty=%d n_in=%lld n_out=%lld\n", "in2_matvec_quant_impl",
                    ty, (long long)n_in, (long long)n_out);
        }
    }
    in2_ent_calls[1]++;
    if (n_in <= 0 || n_out <= 0) return WUBU_INKLING2_ERR_IO;
    in2_stage_note(t, n_out, n_in);
    if (in2_try_f16(t, elem_off, x, n_out, n_in, y)) return WUBU_INKLING2_OK;
    /* Bounded stack buffer instead of a heap one. The scene: this function has a dozen early-success returns
     * (`if (erc == 0) return OK;` and friends) scattered after this allocation, and every one of them that skipped
     * free(row) leaked it. Measured with a live-bytes-per-call-site interposer: 420 MB in 67 372 blocks over 100
     * tokens, ~4.2 MB/token, 6.2 KB a call -- the shape of this row and nothing else. n_in is the model's hidden
     * width (1152 or 2304 here), so an 8192-float buffer covers it and the heap path stays as a fallback for a
     * larger model. Fixing the twelve returns individually would leave the thirteenth to leak; removing the
     * allocation removes every path at once. */
    float row_stack[8192];
    float *row = (n_in <= 8192) ? row_stack : (float *)mv_alloc((size_t)n_in * sizeof(float));
    if (!row) return WUBU_INKLING2_ERR_IO;
    /* Q2_0 (`down` experts) never becomes floats. dot_row_q2_0 unpacks the 2-bit fields straight into an AVX2
     * multiply-accumulate: measured 12.64x against dequantise-then-dot on a 2304-element row, worst relative
     * error 5.9e-08 over 64 random block sets (tools/dot_test.c). The other expert types still materialise. */
    const int ty_mv = (t && t->info) ? t->info->ggml_type : -1;
    /* Generic kernel path: any type wubu_iq_supported() knows goes through the translated AVX2 row kernels with
     * ONE call for every row and the activation quantised once. Which activation format a type needs is a property
     * of the ggml block layout, not a choice: Q8_0/Q2_0/NVFP4 use 32-element block_q8_0, the K-quants and the
     * IQ2/IQ3/IQ1 families use 256-element block_q8_K. Sending the wrong one gives plausible numbers silently, so
     * it is keyed off the type. */
    if (getenv("IN2_TRACE_TY") && t && t->info)
        fprintf(stderr, "matvec ty=%d n_in=%d n_out=%d supported=%d\n", ty_mv, n_in, n_out, wubu_iq_supported(ty_mv));
    /* Does this function even see the dense projections, and does it see them with a name? The resident tier's gate
     * requires info->name[0] != 0; if the descriptor arrives with an empty name the gate fails silently and the only
     * visible symptom is that the tensor is never resident. Print the name itself, not a verdict about it. */
    if (getenv("IN2_Q_TRACE") && ty_mv >= 0 && ty_mv < IN2_TYPE_SLOTS) {
        static unsigned char seen[IN2_TYPE_SLOTS][2];
        const int has = (t && t->info && t->info->name[0]) ? 1 : 0;
        if (!seen[ty_mv][has]) {
            seen[ty_mv][has] = 1;
            fprintf(stderr, "Q ty=%d n_in=%d n_out=%d name='%s' hasnamed=%d\n", ty_mv, n_in, n_out,
                    (t && t->info) ? t->info->name : "(no info)", has);
        }
    }
    /* Only types whose bit-identical sweep I have personally re-run go through the kernels. wubu_iq_supported()
     * reports what exists in the translation unit, which is not the same thing as what has been proven: a
     * half-finished type returning 1 silently changed the logit from 29.67 to 22.52, and a 7-logit drift with the
     * top token unchanged is exactly the failure a "supported=1" flag cannot catch. */
    /* Q2_0: measured to own ESSENTIALLY ALL of the fast lane's divergence. Forcing ty 42 exact collapses the
     * layer-0 gap from 1.750e-03 to 1.319e-07 while forcing every matvec_nt type exact moves it by 1e-5 -- so this
     * one type is the gap. It was taking the q8_0_act branch, i.e. an int8 activation, even though dot_row_q2_0
     * already multiplies an f32 activation directly. Use the f32 kernel and never quantise the activation. */
    if (t && t->info && t->info->ggml_type == 42 && (n_in % 64) == 0 && n_out > 0 &&
        getenv("IN2_NO_Q2KERN") == NULL) {
        const int64_t rb42 = gguf_raw_size(42, n_in);
        if (rb42 > 0) {
            const int64_t bo42 = (elem_off == 0) ? 0 : gguf_raw_size(42, elem_off);
            /* Allocate ONLY when the mmap cannot serve this expert. The first version malloc'd the 3.32 MB slab
             * unconditionally and then asked map_ptr; it is a 3.32 MB mmap+munmap pair per call (2629 of them
             * for 8 tokens, measured) for a buffer that is never touched -- the mmap answered every time. */
            unsigned char *slab42 = NULL;
            if (bo42 >= 0) {
                wubu_in2_tensor_t sh = *t;
                sh.file_offset = t->file_offset + bo42;
                const unsigned char *msrc = wubu_inkling2_map_ptr(ctx, &sh);
                if (msrc && getenv("IN2_EONAN")) { static int _n42 = 0; if (_n42++ < 6)
                    fprintf(stderr, "CPU42 %s base=%lld elem_off=%lld off=%lld bytes=%02x%02x%02x%02x %02x%02x%02x%02x\n",
                            t->info->name ? t->info->name : "?", (long long)t->file_offset, (long long)elem_off, (long long)sh.file_offset,
                            msrc[0], msrc[1], msrc[2], msrc[3], msrc[4], msrc[5], msrc[6], msrc[7]); }
                if (msrc) {
                    in2_dn42_map++;
                } else {
                    in2_dn42_copy++;
                    slab42 = (unsigned char *)mv_alloc((size_t)rb42 * (size_t)n_out);
                    if (slab42 && wubu_inkling2_read(ctx, &sh, slab42, rb42 * n_out) != WUBU_INKLING2_OK) {
                        mv_release(slab42); slab42 = NULL;
                    }
                }
                if (msrc || slab42) {
                    const unsigned char *src = msrc ? msrc : slab42;
                    /* Q2_0 down-experts on the lane. This is the site that actually runs for ty42 (lane 3, the
                     * expert-major loop), and it uses f32 activations -- so the resident kernel that consumes f32 is
                     * the parity-correct one here, and the Q8_0 variant belongs to the nt lane that is not reached.
                     * The expert loop is already an omp parallel for, so each expert's GEMM is submitted from a
                     * different thread and the CPU orchestrates while the GPU computes. */
                    int gpu42 = 0;
                    if (!getenv("IN2_NO_GPU_Q2X")) {   /* default-on: re-measured 2026-12-08 post mv_ctx/spin/vk8 (13.72s vs 15.17s @128tok, token-identical); the 6% regression below predated those. Opt out IN2_NO_GPU_Q2X. */
                        void *fn42 = in2_qsym(42);
                        if (fn42) {
                            typedef int (*q2_sig)(long long, const void *, unsigned long long,
                                                  const float *, int, float *, int);
                            const double _q0 = (g_ph_on == 1 && omp_get_thread_num() == 0) ? omp_get_wtime() : 0.0;
                            const int rc42 = ((q2_sig)fn42)((long long)sh.file_offset, src,
                                                            (unsigned long long)rb42 * (unsigned long long)n_out,
                                                            x, n_in, y, n_out);
                            if (_q0 > 0.0) {
                                #pragma omp atomic
                                g_ph[3] += omp_get_wtime() - _q0;
                                #pragma omp atomic
                                g_ph_qcalls++;
                            }
                            if (rc42 == 0) gpu42 = 1;
                            else if (getenv("IN2_Q2_DBG")) fprintf(stderr, "Q2 GPU rc=%d n_in=%d n_out=%d rb=%lld\n",
                                                                  rc42, n_in, n_out, (long long)rb42);
                        }
                    }
                    /* The tree already owns an AVX2 q8_0-activation kernel for this exact format
                     * (wubu_iq_c11.c dot1_q2_0). Measured on the real 1152x2304 down-expert shape, single thread:
                     * this kernel 7.49 G weights/s, the f32 row dot 3.56 G weights/s (2.11x slower). It was unreachable from the MoE because this
                     * early fast path returns first, and disabling that path drops to a SCALAR f32 fallback rather
                     * than to this kernel -- measured, 2.92 vs 2.93 tok/s, and slower. This route used to be behind
                     * IN2_EXPERT_Q8, off by default out of respect for the f32 parity choice for Q2_0. Measured again
                     * with the rest of the expert lane fixed: ty40 0.245 -> 0.085 s per 16 tokens (2.9x), ty42 0.231 ->
                     * 0.139 s, 5.41 -> 5.82 tok/s over three interleaved pairs, and the oracle gate 15/15 with it on.
                     * DEFAULT ON, re-gated on this tree after the activation-lane fix: PASS 15/15 twice, and the f32 row dot is now the
                     * opt-out (`IN2_NO_EXPERT_Q8`). This paragraph has now been wrong in both directions and is written from the gate: the Re-measured end to end on the current tree (ty40 branch, three
                     * interleaved pairs at n=8, two at n=128): n=8 no change at all (2.89/2.98/2.99 -> 2.88/2.90/2.87 s), n=128
                     * 1.15-1.16x (11.70/11.55 -> 10.16/9.94 s). The component figures above are for the down alone and do not survive
                     * to end-to-end, which is what a 91.9%-of-expert-time component at 2.9x should look like once the rest of the step
                     * sits in front of it. Logit moves 24.5231 -> 24.4701 at n=8 and 23.0697 -> 22.6624 at n=128, argmax unchanged at
                     * both. Enabling by default needs the oracle gate re-run on THIS tree (the 15/15 cited predated the lane work; it has been re-run since: 15/15 on the default, 15/15 with the fused kernel, 15/15
                     * with it disabled, and 93.0 vs 100.6 ms/tok = 1.08x). Steady state is 10.76 tok/s. */
                    if (!gpu42 && rb42 > 0 && bo42 >= 0) {
                        /* Vulkan Q2_0 group lane: the CUDA resident symbol above (fn42) is quarantined and
                         * always NULL, so without this the serial-visit path (IN2_THREADS=1) falls into the
                         * CPU Q8-act route below and dies at the stinky gate. GPU-or-die: route to the card. */
                        const unsigned char *base42 = wubu_inkling2_map_ptr(ctx, t);
                        const int64_t ne42 = (t->info->n_dims >= 3) ? t->info->dims[2] : 0;
                        const int64_t rt42 = (t->info->n_dims >= 2) ? t->info->dims[1] * (ne42 > 0 ? ne42 : 1) : 0;
                        const int e42 = (n_in > 0 && n_out > 0) ? (int)(elem_off / ((int64_t)n_in * n_out)) : 0;
                        if (base42 && rt42 > 0 && rt42 <= 0x7fffffffLL && e42 >= 0 && (ne42 == 0 || e42 < ne42)) {
                            const int idx42[1] = { e42 };
                            const float *xs42[1] = { x };
                            float *ys42[1] = { y };
                            if (wubu_vk_q20_group((int64_t)t->file_offset, base42, (int)rt42, n_in, idx42, 1, n_out, xs42, ys42) == 0) {
                                mv_release(slab42);
                                return WUBU_INKLING2_OK;
                            }
                        }
                    }
                    if (getenv("IN2_NO_EXPERT_Q8") == NULL) {   /* DEFAULT ON: re-gated on this tree, see the note above */
                        const int nab = (int)(n_in / 32);
                        in2_q8_0_blk *actq = (in2_q8_0_blk *)mv_alloc((size_t)nab * sizeof(in2_q8_0_blk));
                        if (actq) {
                            in2_q8_0_quantise(x, nab, actq);
                            const void *q8acts[1] = { actq };
                            float *q8outs[1] = { y };
                            in2_stinky_die("in2_lane:wubu_iq_rows", (42));
                            wubu_iq_rows(42, src, (size_t)rb42, (int)n_in, q8acts, 1, q8outs, 0, (int)n_out);
                            mv_release(actq);
                            mv_release(slab42);
                            return WUBU_INKLING2_OK;
                        }
                    }
                    if (!gpu42) {
                        #pragma omp parallel for schedule(static) if(!omp_in_parallel() && (long)n_out * (long)n_in >= in2_gemv_min_macs())
                        for (int o = 0; o < n_out; ++o)
                            dot_row_q2_0(src + (size_t)o * (size_t)rb42, x, (long)n_in, &y[o]);
                    }
                    mv_release(slab42);
                    return WUBU_INKLING2_OK;
                }
            }
            mv_release(slab42);
        }
    }
    /* NVFP4 (type 40): 0.319 G elements per token, fused in wubu_dequant_fp4.c next to its own dequantiser so both
     * use the same kvalues_fp4 table. Layout trap: the 8 code bytes of a sub-block carry element j in the LOW nibble
     * and element j+8 in the HIGH nibble. */
    if (t && t->info && t->info->ggml_type == 40 && (n_in % 64) == 0 && n_out > 0 &&
        getenv("IN2_NO_NVKERN") == NULL) {
        const int64_t rb40 = gguf_raw_size(40, n_in);
        const int64_t bo40 = (elem_off == 0) ? 0 : gguf_raw_size(40, elem_off);
        if (rb40 > 0 && bo40 >= 0) {
            unsigned char *slab40 = (unsigned char *)mv_alloc((size_t)rb40 * (size_t)n_out);
            if (slab40) {
                wubu_in2_tensor_t sh = *t;
                sh.file_offset = t->file_offset + bo40;
                const unsigned char *msrc = wubu_inkling2_map_ptr(ctx, &sh);
                if (msrc || wubu_inkling2_read(ctx, &sh, slab40, rb40 * n_out) == WUBU_INKLING2_OK) {
                    const unsigned char *src = msrc ? msrc : slab40;
                    /* GPU attempt (opt-in IN2_GPU_NV4): F32 nvfp4 group slot is parity-correct standalone
                     * (test_nvfp4_f32 ~1e-7) but measured 2026-12-08 at 18.60s vs CPU 13.46s @128tok and
                     * token-divergent at 43 in-engine -- fence latency per dense call exceeds the CPU AVX2
                     * dot at this size. CPU default stands. */
                    if (getenv("IN2_GPU_NV4")) {
                        extern int wubu_vk_iq_group_begin(int64_t, const void *, int, int, int, const int *, int, int, const float *);
                        extern int wubu_vk_iq_group_collect(float *);
                        const int _idx0 = 0;
                        if (wubu_vk_iq_group_begin((int64_t) sh.file_offset, src, 40, (int) n_out, (int) n_in, &_idx0, 1, (int) n_out, x) &&
                            wubu_vk_iq_group_collect(y)) {
                            mv_release(slab40);
                            return WUBU_INKLING2_OK;
                        }
                    }
                    if (getenv("IN2_NVCHECK")) {
                        static int done40;
                        if (!done40) {
                            done40 = 1;
                            float *row = (float *)mv_alloc((size_t)n_in * sizeof(float));
                            float *xx  = (float *)mv_alloc((size_t)n_in * sizeof(float));
                            if (row && xx) {
                                for (int i = 0; i < n_in; ++i) xx[i] = sinf((float)i * 0.01f);
                                double worst = 0.0;
                                for (int o = 0; o < 8 && o < n_out; ++o) {
                                    dequantize_row_nvfp4(src + (size_t)o * (size_t)rb40, row, n_in);
                                    const double ref = in2_dot_f32_avx2(row, xx, n_in);
                                    float got = 0.0f;
                                    dot_row_nvfp4(src + (size_t)o * (size_t)rb40, xx, n_in, &got);
                                    const double rel = fabs((double)got - ref) / (fabs(ref) > 1e-9 ? fabs(ref) : 1.0);
                                    if (rel > worst) worst = rel;
                                }
                                fprintf(stderr, "NVCHECK rows=8 rel_max=%.3e n_out=%d\n", worst, n_out);
                                mv_release(row); mv_release(xx);
                            }
                        }
                    }
                    /* The tree already owns an AVX2 q8_0-activation kernel for this exact format
                     * (wubu_iq_c11.c dot1_nvfp4). Measured on the real 1152x2304 down-expert shape, single thread:
                     * this kernel 7.27 G weights/s, the f32 row dot 1.94 G weights/s (3.75x slower). It was unreachable from the MoE because this
                     * early fast path returns first, and disabling that path drops to a SCALAR f32 fallback rather
                     * than to this kernel -- measured, 2.92 vs 2.93 tok/s, and slower. This route used to be behind
                     * IN2_EXPERT_Q8, off by default out of respect for the f32 parity choice for Q2_0. Measured again
                     * with the rest of the expert lane fixed: ty40 0.245 -> 0.085 s per 16 tokens (2.9x), ty42 0.231 ->
                     * 0.139 s, 5.41 -> 5.82 tok/s over three interleaved pairs, and the oracle gate 15/15 with it on.
                     * DEFAULT ON, re-gated on this tree after the activation-lane fix: PASS 15/15 twice, and the f32 row dot is now the
                     * opt-out (`IN2_NO_EXPERT_Q8`). This paragraph has now been wrong in both directions and is written from the gate: the Re-measured end to end on the current tree (ty40 branch, three
                     * interleaved pairs at n=8, two at n=128): n=8 no change at all (2.89/2.98/2.99 -> 2.88/2.90/2.87 s), n=128
                     * 1.15-1.16x (11.70/11.55 -> 10.16/9.94 s). The component figures above are for the down alone and do not survive
                     * to end-to-end, which is what a 91.9%-of-expert-time component at 2.9x should look like once the rest of the step
                     * sits in front of it. Logit moves 24.5231 -> 24.4701 at n=8 and 23.0697 -> 22.6624 at n=128, argmax unchanged at
                     * both. Enabling by default needs the oracle gate re-run on THIS tree (the 15/15 cited predated the lane work; it has been re-run since: 15/15 on the default, 15/15 with the fused kernel, 15/15
                     * with it disabled, and 93.0 vs 100.6 ms/tok = 1.08x). Steady state is 10.76 tok/s. */
                    if (rb40 > 0 && bo40 >= 0) {
                        /* Vulkan IQ group lane (ty40 NVFP4 supported: dstride 4): same serial-visit fix as
                         * the ty42 block above -- without this, IN2_THREADS=1 dies at the stinky gate below. */
                        const unsigned char *base40 = wubu_inkling2_map_ptr(ctx, t);
                        const int64_t ne40 = (t->info->n_dims >= 3) ? t->info->dims[2] : 0;
                        const int64_t rt40 = (t->info->n_dims >= 2) ? t->info->dims[1] * (ne40 > 0 ? ne40 : 1) : 0;
                        const int e40 = (n_in > 0 && n_out > 0) ? (int)(elem_off / ((int64_t)n_in * n_out)) : 0;
                        if (base40 && rt40 > 0 && rt40 <= 0x7fffffffLL && e40 >= 0 && (ne40 == 0 || e40 < ne40)) {
                            const int idx40[1] = { e40 };
                            if (wubu_vk_iq_group((int64_t)t->file_offset, base40, 40, (int)rt40, n_in, idx40, 1, n_out, x, y)) {   /* bool convention: 1 = computed */
                                mv_release(slab40);
                                return WUBU_INKLING2_OK;
                            }
                        }
                    }
                    if (getenv("IN2_NO_EXPERT_Q8") == NULL) {   /* DEFAULT ON: re-gated on this tree, see the note above */
                        const int nab = (int)(n_in / 32);
                        in2_q8_0_blk *actq = (in2_q8_0_blk *)mv_alloc((size_t)nab * sizeof(in2_q8_0_blk));
                        if (actq) {
                            in2_q8_0_quantise(x, nab, actq);
                            const void *q8acts[1] = { actq };
                            float *q8outs[1] = { y };
                            in2_stinky_die("in2_lane:wubu_iq_rows", (40));
                            wubu_iq_rows(40, src, (size_t)rb40, (int)n_in, q8acts, 1, q8outs, 0, (int)n_out);
                            mv_release(actq);
                            mv_release(slab40);
                            return WUBU_INKLING2_OK;
                        }
                    }
                    #pragma omp parallel for schedule(static) if(!omp_in_parallel() && (long)n_out * (long)n_in >= in2_gemv_min_macs())
                    for (int o = 0; o < n_out; ++o)
                        /* Fast by default: measured on the real down-experts, PHASE_EXPTYPE ty40 0.408 -> 0.188 s
                         * (-54 %) and 3.76 -> 4.04 tok/s, generated ids byte-identical. IN2_NVFP4_SLOW restores the
                         * store-and-scalar-sum form for a parity A/B. */
                        if (getenv("IN2_NVFP4_SLOW")) dot_row_nvfp4(src + (size_t)o * (size_t)rb40, x, n_in, &y[o]);
                        else                          dot_row_nvfp4_fast(src + (size_t)o * (size_t)rb40, x, n_in, &y[o]);
                    mv_release(slab40);
                    return WUBU_INKLING2_OK;
                }
                mv_release(slab40);
            }
        }
    }
    /* IQ2_S (type 22): 25.64% of the forward in gprof, at 129024 calls, and it was DECOMPRESSING to a float row and
     * dotting that row. Fused now, with a self-check against its own dequantiser on real rows. */
    if (t && t->info && t->info->ggml_type == 22 && in2_blk_elems(22) > 0 && (n_in % in2_blk_elems(22)) == 0 && n_out > 0 &&
        getenv("IN2_NO_IQ2S_FUSED") == NULL) {
        const int64_t rb22 = gguf_raw_size(22, n_in);
        const int64_t bo22 = (elem_off == 0) ? 0 : gguf_raw_size(22, elem_off);
        if (rb22 > 0 && bo22 >= 0) {
            unsigned char *slab22 = (unsigned char *)mv_alloc((size_t)rb22 * (size_t)n_out);
            const double _t22a = omp_get_wtime();
            if (slab22) {
                wubu_in2_tensor_t sh = *t;
                sh.file_offset = t->file_offset + bo22;
                const unsigned char *msrc = wubu_inkling2_map_ptr(ctx, &sh);
                if (msrc || wubu_inkling2_read(ctx, &sh, slab22, rb22 * n_out) == WUBU_INKLING2_OK) {
                    const unsigned char *src = msrc ? msrc : slab22;
                    const double _t22b = omp_get_wtime();
                    #pragma omp atomic
                    g_t22_calls++; if (msrc) g_t22_mmap++;
                    #pragma omp atomic
                    g_t22_fetch += _t22b - _t22a;
                    if (getenv("IN2_IQ2SCHECK")) {
                        static int done22;
                        if (!done22) {
                            done22 = 1;
                            float *row = (float *)mv_alloc((size_t)n_in * sizeof(float));
                            float *xx  = (float *)mv_alloc((size_t)n_in * sizeof(float));
                            if (row && xx) {
                                for (int i = 0; i < n_in; ++i) xx[i] = sinf((float)i * 0.01f);
                                double worst = 0.0;
                                for (int o = 0; o < 8 && o < n_out; ++o) {
                                    dequantize_iq2_s_row(src + (size_t)o * (size_t)rb22, row, n_in);
                                    const double ref = in2_dot_f32_avx2(row, xx, n_in);
                                    const double got = in2_dot_iq2s_f32(src + (size_t)o * (size_t)rb22, xx, n_in);
                                    const double rel = fabs(got - ref) / (fabs(ref) > 1e-9 ? fabs(ref) : 1.0);
                                    if (rel > worst) worst = rel;
                                }
                                fprintf(stderr, "IQ2SCHECK rows=8 rel_max=%.3e n_out=%d\n", worst, n_out);
                                mv_release(row); mv_release(xx);
                            }
                        }
                    }
                    /* ty22 gate_up on the lane. gate_up is a MIXED-type tensor across the model -- blk.0 is ty19 and
                     * blk.16/19/20/21/23 are ty22 -- so this covers only the ty22 layers and the IQ1_S kernel has to
                     * cover the rest. The counter move is the same one that caught three silent CPU fallbacks this
                     * session: if the call does not increment, the branch did not run. */
                    if (getenv("IN2_GPU_Q2S")) {
                        void *fn22 = in2_qsym(22);
                        if (fn22) {
                            typedef int (*q2s_sig)(long long, const void *, unsigned long long,
                                                   const float *, int, float *, int);
                            const double _q0 = (g_ph_on == 1 && omp_get_thread_num() == 0) ? omp_get_wtime() : 0.0;
                            const int rc22 = ((q2s_sig)fn22)((long long)sh.file_offset, src,
                                                             (unsigned long long)rb22 * (unsigned long long)n_out,
                                                             x, n_in, y, n_out);
                            if (_q0 > 0.0) {
                                #pragma omp atomic
                                g_ph[3] += omp_get_wtime() - _q0;
                                #pragma omp atomic
                                g_ph_qcalls++;
                            }
                            if (rc22 == 0) { mv_release(slab22); return WUBU_INKLING2_OK; }
                            else if (getenv("IN2_Q2S_DBG")) fprintf(stderr, "Q2S rc=%d n_in=%d n_out=%d\n", rc22, n_in, n_out);
                        } else if (getenv("IN2_Q2S_DBG")) {
                            fprintf(stderr, "Q2S sym missing\n");
                        }
                    }
                    /* Q8_K path for IQ2_S. The tree already owned an AVX2 kernel for this exact format
                     * (wubu_vec_dot_iq2_s_q8_k in wubu_vecdot_iq.c, used by the quantized_matmul dispatch) while this
                     * branch reimplemented the arithmetic scalar-wise and never reached it. Measured before wiring
                     * (tools/bench_dot_iq2s.c, 8192 rows x 20 reps, n=2304):
                     *     scalar in2_dot_iq2s_f32   8.02 GMAC/s  2568 MB/s of weights
                     *     avx2   vec_dot_iq2_s_q8_k 19.84 GMAC/s 6354 MB/s   -> 2.47x
                     * The cost is an activation quantised to Q8_K once per matvec instead of exact f32; the same trade
                     * this file already makes for IQ2_XS (dot_row_iq2_xs_q8) and for every K-quant on the CPU lane.
                     * IN2_Q8IQ2S=1 opts in; the exact scalar path is the default. */
                    /* DEFAULT OFF (opt-in). Measured with AVX2 actually compiled: 3.01 tok/s with this path, 3.00 without --
                     * neutral inside the run-to-run spread, because IQ2_S is 5 of 24 layers. A path that costs activation
                     * precision and buys no measured speed is opt-in, not default. IN2_Q8IQ2S=1 enables it. */
                    if (getenv("IN2_Q8IQ2S") != NULL && (n_in % gguf_block_elems(GGML_TYPE_Q8_K)) == 0) {
                        const int nblk22 = (int) (n_in / in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */);
                        block_q8_K *q822 = (block_q8_K *) mv_alloc(sizeof(block_q8_K) * (size_t) nblk22);
                        if (q822) {
                            quantize_row_q8_K(x, q822, n_in);
                            const long macs22 = (long) n_out * (long) (n_in > 0 ? n_in : 1);
                            const int par22 = !omp_in_parallel() && macs22 >= in2_gemv_min_macs();
                            #pragma omp parallel for schedule(static) if(par22)
                            for (int o = 0; o < n_out; ++o) {
                                float v = 0.0f;
                                wubu_vec_dot_iq2_s_q8_k(n_in, &v, src + (size_t) o * (size_t) rb22, q822);
                                y[o] = v;
                            }
                            #pragma omp atomic
                            g_t22_dot += omp_get_wtime() - _t22b;
                            mv_release(q822);
                            mv_release(slab22);
                            return WUBU_INKLING2_OK;
                        }
                    }
                    if (!getenv("IN2_NO_IQ2_Q8") &&
                        in2_rows_q8(22, (const void *) src, rb22, (int) n_in, (int) n_out, x, y))
                        return WUBU_INKLING2_OK;
                    in2_stinky_die("in2_lane:iq2s_cpu_gemv", 22); /* GPU-or-die: Q8 lane is default-on */
                    in2_gemv_rows(1, n_in, n_out, rb22, src, x, y, in2_dot_iq2s_f32, 22);
                    #pragma omp atomic
                    g_t22_dot += omp_get_wtime() - _t22b;
                    mv_release(slab22);
                    return WUBU_INKLING2_OK;
                }
                mv_release(slab22);
            }
        }
    }
    /* IQ2_XXS: 0.621 G elements per token -- the largest type in the model with no fused kernel, so it was pure
     * scalar dequant. The MoE does NOT reach in2_matvec_quant_nt (it goes quant_mt -> quant -> here), which is why the
     * first wiring of this kernel never ran: IN2_I2CHECK printed nothing at all.
     * IN2_I2CHECK compares against dequantize_iq2_xxs_row on real rows of this tensor. */
    if (t && t->info && t->info->ggml_type == 16 && (n_in % in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */) == 0 && n_out > 0 &&
        getenv("IN2_NO_I2KERN") == NULL) {
        const int64_t rb16 = gguf_raw_size(16, n_in);
        const int64_t bo16 = (elem_off == 0) ? 0 : gguf_raw_size(16, elem_off);
        if (rb16 > 0 && bo16 >= 0) {
            unsigned char *slab16 = (unsigned char *)mv_alloc((size_t)rb16 * (size_t)n_out);
            if (slab16) {
                wubu_in2_tensor_t sh = *t;
                sh.file_offset = t->file_offset + bo16;
                const unsigned char *msrc = wubu_inkling2_map_ptr(ctx, &sh);
                if (msrc || wubu_inkling2_read(ctx, &sh, slab16, rb16 * n_out) == WUBU_INKLING2_OK) {
                    const unsigned char *src = msrc ? msrc : slab16;
                    if (getenv("IN2_I2CHECK")) {
                        static int done16;
                        if (!done16) {
                            done16 = 1;
                            float *row = (float *)mv_alloc((size_t)n_in * sizeof(float));
                            float *xx  = (float *)mv_alloc((size_t)n_in * sizeof(float));
                            if (row && xx) {
                                for (int i = 0; i < n_in; ++i) xx[i] = sinf((float)i * 0.01f);
                                double worst = 0.0;
                                for (int o = 0; o < 8 && o < n_out; ++o) {
                                    dequantize_iq2_xxs_row(src + (size_t)o * (size_t)rb16, row, n_in);
                                    const double ref = in2_dot_f32_avx2(row, xx, n_in);
                                    const double got = in2_dot_iq2_xxs_f32(src + (size_t)o * (size_t)rb16, xx, n_in);
                                    const double rel = fabs(got - ref) / (fabs(ref) > 1e-9 ? fabs(ref) : 1.0);
                                    if (rel > worst) worst = rel;
                                }
                                fprintf(stderr, "I2CHECK rows=8 rel_max=%.3e n_out=%d\n", worst, n_out);
                                mv_release(row); mv_release(xx);
                            }
                        }
                    }
                    if (!getenv("IN2_NO_I2K_Q8") &&
                        in2_rows_q8(16, (const void *) src, rb16, (int) n_in, (int) n_out, x, y))
                        return WUBU_INKLING2_OK;
                    in2_stinky_die("in2_lane:iq2xxs_cpu_gemv", 16);
                    in2_gemv_rows(1, n_in, n_out, rb16, src, x, y, in2_dot_iq2_xxs_f32, 16);
                    mv_release(slab16);
                    return WUBU_INKLING2_OK;
                }
                mv_release(slab16);
            }
        }
    }
    /* IQ1_S: the 6 expert tensors that hold most of the file, and one of the two types measured to own the fast
     * lane's error. Fused f32-activation dot, so the activation is never quantised. */
    if (t && t->info && t->info->ggml_type == 19 && (n_in % in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */) == 0 && n_out > 0 &&
        getenv("IN2_NO_I1KERN") == NULL) {
        const int64_t rb19 = gguf_raw_size(19, n_in);
        if (rb19 > 0) {
            const int64_t bo19 = (elem_off == 0) ? 0 : gguf_raw_size(19, elem_off);
            unsigned char *slab = (unsigned char *)mv_alloc((size_t)rb19 * (size_t)n_out);
            if (slab && bo19 >= 0) {
                wubu_in2_tensor_t sh = *t;
                sh.file_offset = t->file_offset + bo19;
                const unsigned char *msrc = wubu_inkling2_map_ptr(ctx, &sh);
                if (getenv("IN2_MAPCHECK")) {
                    static int seen;
                    if (!seen) { seen = 1; fprintf(stderr, "MAPCHECK iq1_s mapped=%d n_out=%d rb=%lld\n",
                                                   msrc != NULL, n_out, (long long)rb19); }
                }
                if (msrc || wubu_inkling2_read(ctx, &sh, slab, rb19 * n_out) == WUBU_INKLING2_OK) {
                    const unsigned char *src = msrc ? msrc : slab;
                    /* Thread-local, so the number is real: the shared in2_tk_* counters are incremented from parallel
                     * regions without atomics and their sums exceed wall time. Measured in situ: 473-762 ns per row,
                     * which matches the isolated benchmark (465 ns) -- the IQ1_S dot is NOT the bottleneck. */
                    static _Thread_local double tl_ns; static _Thread_local long tl_rows;
                    struct timespec _t0, _t1;
                    if (getenv("IN2_I1TIME")) clock_gettime(CLOCK_MONOTONIC, &_t0);
                    in2_stinky_die("in2_lane:iq1s_cpu_gemv2", 19);
                    in2_gemv_rows(1, n_in, n_out, rb19, src, x, y, in2_dot_iq1s_f32, 19);
                    if (getenv("IN2_I1TIME")) {
                        clock_gettime(CLOCK_MONOTONIC, &_t1);
                        const double ns = 1e9 * ((double)(_t1.tv_sec - _t0.tv_sec) +
                                                 1e-9 * (double)(_t1.tv_nsec - _t0.tv_nsec));
                        tl_ns += ns; tl_rows += n_out;
                        fprintf(stderr, "I1TIME rows=%d call_ns=%.0f ns_per_row=%.0f tot_rows=%ld tot_ms=%.1f\n",
                                n_out, ns, ns / (double)n_out, tl_rows, tl_ns / 1e6);
                    }
                    if (getenv("IN2_I1CHECK")) {
                        float *row = (float *)mv_alloc((size_t)n_in * sizeof(float));
                        if (row) {
                            dequantize_iq1_s_row(src, row, n_in);
                            const double ref = in2_dot_f32_avx2(row, x, n_in);
                            fprintf(stderr, "I1CHECK %-32s n_in=%d n_out=%d off=%lld fused=%g ref=%g d=%g\n",
                                    t->info->name ? t->info->name : "?", n_in, n_out, (long long)elem_off,
                                    (double)y[0], ref, (double)y[0] - ref);
                            if (row != row_stack) mv_release(row);
                        }
                    }
                    mv_release(slab);
                    return WUBU_INKLING2_OK;
                }
            }
            mv_release(slab);
        }
    }
    /* IQ4_XS goes through the fused f32-activation kernel instead of the int8 one.
     *
     * Same packed weights, same 136-byte blocks -- but the activation is multiplied as it stands, so the 0.2-nat
     * int8 error cannot arise, and the 5 MB f32 matrix is never materialised, so the exact lane's slowness cannot
     * arise either. Both problems the measurements named, answered by one kernel. IN2_NO_I4KERN restores the int8
     * path for A/B runs. */
    /* NOTE (measured): ty42 never reaches this block -- it returns at the fast path above (:1085), which is why the
     * counters here read try=0. Kept for ty8/14/16 slabs; do not read try==0 as "the gate is broken". */
    /* EXPERT GEMMs with f32 activations, the parity-clean way.
     *
     * The MoE batch lane is fast (932 vs 993 ms) but lands at 6.3e-02 because it quantises the ACTIVATION to Q8_K. The
     * dense lane already has f32-activation kernels for ty8/14/16, each verified 1:1 against its CPU owner, and an
     * expert slab is just a smaller dense tensor: same block layout, same row stride, offset into the file. So the
     * expert can use exactly the arithmetic the dense lane proved, with no new kernel and no Q8_K anywhere.
     *
     * Gate: IN2_GPU_Q (same switch as the dense lane) and a whole-slab read at the current element offset. */
    /* The divisibility check has to be the KERNEL's, not a blanket 256. An expert row is DFF = 1152 values and
     * 1152 % 256 = 128, so the blanket check excluded every expert by arithmetic alone -- the gate read as "not
     * applicable" and the counters showed try=0, which is why nothing ever appeared in the phase time.
     * Q2_0 works in 64-value blocks (1152 = 18 x 64); Q6_K/Q8_0 need 256. */
    if (getenv("IN2_GPU_Q") && t && t->info && n_in > 0 && n_out > 0 &&
        ((t->info->ggml_type == 42 && (n_in % 64) == 0) ||
         ((t->info->ggml_type == 8 || t->info->ggml_type == 14 || t->info->ggml_type == 16) &&
          (n_in % in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */) == 0))) {
        ++g_eg_try;
        void *efn = in2_qsym((int)t->info->ggml_type);
        const long long erb = gguf_raw_size((int)t->info->ggml_type, n_in);
        if (!efn) ++g_eg_nosym;
        if (erb <= 0) ++g_eg_noraw;
        if (efn && erb > 0) {
            const long long ebo = (elem_off == 0) ? 0 : gguf_raw_size((int)t->info->ggml_type, elem_off);
            wubu_in2_tensor_t esh = *t;
            esh.file_offset = t->file_offset + ebo;
            const unsigned char *esrc = wubu_inkling2_map_ptr(ctx, &esh);
            if (!esrc) ++g_eg_nomap;
            if (esrc) {
                ++g_eg_ok;
                typedef int (*esig_t)(long long, const void *, unsigned long long, const float *, int, float *, int);
                const double _e0 = (g_ph_on == 1 && omp_get_thread_num() == 0) ? omp_get_wtime() : 0.0;
                const int erc = ((esig_t)efn)(esh.file_offset, esrc,
                                              (unsigned long long)erb * (unsigned long long)n_out,
                                              x, n_in, y, n_out);
                if (_e0 > 0.0) {
                    #pragma omp atomic
                    g_ph[3] += omp_get_wtime() - _e0;
                    #pragma omp atomic
                    g_ph_qcalls++;
                }
                if (erc == 0) return WUBU_INKLING2_OK;   /* row may be row_stack: never freed here */
            }
        }
    }

    if (t && t->info && t->info->ggml_type == 23 && (n_in % in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */) == 0 && n_out > 0 &&
        getenv("IN2_NO_I4KERN") == NULL) {
        const int64_t rb23 = gguf_raw_size(23, n_in);
        if (rb23 > 0) {
            const int64_t bo23 = (elem_off == 0) ? 0 : gguf_raw_size(23, elem_off);
            unsigned char *slab = (unsigned char *)mv_alloc((size_t)rb23 * (size_t)n_out);
            if (slab && bo23 >= 0) {
                wubu_in2_tensor_t sh = *t;
                sh.file_offset = t->file_offset + bo23;
                const unsigned char *msrc = wubu_inkling2_map_ptr(ctx, &sh);
                if (msrc || wubu_inkling2_read(ctx, &sh, slab, rb23 * n_out) == WUBU_INKLING2_OK) {
                    const unsigned char *src = msrc ? msrc : slab;
                    /* This is the head: 2304 x 201024 = 463 M MAC per token, and the loop below is one row at a time.
                     * The GPU twin is verified against in2_dot_iq4_xs_f32 at 7.045e-07 on this exact tensor, so the
                     * whole GEMM can go to the lane in one dispatch. */
                    /* IN2_NO_GPU_HEAD keeps the head on the CPU so its contribution can be measured instead of assumed. */
                    /* MEASURED NON-IMPROVEMENT, so it is opt-in, not default. The kernel is correct (7.045e-07 against
                     * in2_dot_iq4_xs_f32 on this exact tensor) but at 7.4 ms/call it is 5 ms SLOWER than the CPU head
                     * loop it replaces: 949 ms without it, 954 ms with it, 3 runs each, warm. It stays behind a flag as
                     * the argument against itself, the same way IN2_FAST_IQ2XXS does. */
                    void *qfn23 = getenv("IN2_GPU_HEAD") ? in2_qsym(23) : NULL;
                    if (qfn23 && elem_off == 0) {
                        typedef int (*qsig_t)(long long, const void *, unsigned long long, const float *, int, float *, int);
                        const double _q0 = (g_ph_on == 1 && omp_get_thread_num() == 0) ? omp_get_wtime() : 0.0;
                        const int qrc = ((qsig_t)qfn23)((long long)t->file_offset, src,
                                                        (unsigned long long)rb23 * (unsigned long long)n_out,
                                                        x, n_in, y, n_out);
                        if (_q0 > 0.0) {
                            #pragma omp atomic
                            g_ph[3] += omp_get_wtime() - _q0;
                            #pragma omp atomic
                            g_ph_qcalls++;
                        }
                        if (qrc == 0) return WUBU_INKLING2_OK;
                    }
                    in2_stinky_die("in2_lane:iq4xs_cpu_gemv", 23);
                    in2_gemv_rows(1, n_in, n_out, rb23, src, x, y, in2_dot_iq4_xs_f32, 23);
                    /* A/B on the engine's own bytes: fused kernel against dequantise-then-dot for the same row. If
                     * these disagree the kernel is not reading the layout the rest of the engine reads. */
                    if (getenv("IN2_I4CHECK")) {
                        static int seen[64];
                        const int slot = (int)(elem_off % 64);
                        if (!seen[slot]) {
                            seen[slot] = 1;
                            float *row = (float *)mv_alloc((size_t)n_in * sizeof(float));
                            if (row) {
                                dequantize_iq4_xs_row(src, row, n_in);
                                const double ref = in2_dot_f32_avx2(row, x, n_in);
                                fprintf(stderr, "I4CHECK %-32s ty=23 n_in=%d n_out=%d off=%lld fused=%g ref=%g d=%g\n",
                                        t->info->name ? t->info->name : "?", n_in, n_out,
                                        (long long)elem_off, (double)y[0], ref, (double)y[0] - ref);
                                mv_release(row);
                            }
                        }
                    }
                    mv_release(slab);
                    return WUBU_INKLING2_OK;
                }
            }
            mv_release(slab);
        }
    }
    /* IN2_EXACT_TY=<type>: force ONE weight type through the exact path in the otherwise-fast lane, so the error each
     * type contributes can be measured instead of guessed. Written because a fused kernel for the wrong type cost a
     * whole build-and-verify cycle and moved the number by nothing. */
    int exact_this_ty = 0;
    { const char *e = getenv("IN2_EXACT_TY");
      if (e && atoi(e) == (int)ty_mv) exact_this_ty = 1; }
    /* Expert kernels stay ON by default. Making them opt-in was tried and MEASURED WORSE: oracle mean|d| 0.0117 with
     * them against 0.0151 without, so the fallback is not the more accurate path here and the change was reverted
     * rather than kept for symmetry with the dense tier. */
    if (in2_kernels_enabled() && !exact_this_ty && t && t->info &&
        wubu_iq_supported(ty_mv) && in2_ty_verified(ty_mv)) {
        const int q8_0_act = (ty_mv == 8 || ty_mv == 40 || ty_mv == 42);
        const int be = q8_0_act ? 32 : in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */;
        const int64_t rb = (n_in % be == 0) ? gguf_raw_size(ty_mv, n_in) : -1;
        if (rb > 0) {
            unsigned char *whole = (unsigned char *)mv_alloc((size_t)rb * (size_t)n_out);
            void *actbuf = q8_0_act
                ? mv_alloc(((size_t)n_in / 32) * sizeof(in2_q8_0_blk))
                : mv_alloc(((size_t)n_in / in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */) * sizeof(in2_q8k_blk));
            const int64_t boff = (elem_off == 0) ? 0 : gguf_raw_size(ty_mv, elem_off);
            if (whole && actbuf && boff >= 0) {
                wubu_in2_tensor_t sh = *t;
                sh.file_offset = t->file_offset + boff;
                /* read straight from the mapping when it exists: this path runs ~1150 times per decode token over
                 * ~1.5 MB expert matrices, so the copy was ~1.7 GB of memcpy per token on immutable mapped data */
                const unsigned char *msrc = wubu_inkling2_map_ptr(ctx, &sh);
                if (msrc || wubu_inkling2_read(ctx, &sh, whole, rb * n_out) == WUBU_INKLING2_OK) {
                    const unsigned char *src = msrc ? msrc : whole;
                    if (q8_0_act) in2_q8_0_quantise(x, n_in / 32, (in2_q8_0_blk *)actbuf);
                    else          in2_q8k_quantise(x, n_in / in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */, (in2_q8k_blk *)actbuf);
                    const void *ap[1] = { actbuf };
                    float *op[1] = { y };
                    int gpu_done = 0;
                    /* Same weights, different address space. Per call the card receives the quantised activation
                     * (2.4 KB at n_in=2304 for q8_0) instead of the matrix (5.6 MB), so the dense tier stops paying
                     * the read that dominates a token. Experts are excluded by name: they are 48x128 distinct slabs,
                     * far more than the resident tier holds, and they are the thing the cache policy is for. */
                    if (getenv("IN2_GPU_DENSE") && t->info && t->info->name[0] &&
                        (getenv("IN2_GPU_MOE") || strstr(t->info->name, "exps") == NULL)) {
                        in2_gpu_init();
                        if (in2_gpu_state == 1) {
                            const int act_bytes = q8_0_act
                                ? (n_in / 32) * (int) sizeof(in2_q8_0_blk)
                                : (n_in / in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */) * (int) sizeof(in2_q8k_blk);
                            const double _g0 = in2_now();
                            const int g_rc = in2_gpu_resident_id(ty_mv, t->file_offset + boff, src,
                                                                 (size_t) rb * (size_t) n_out, actbuf,
                                                                 act_bytes, y, n_in, n_out, (int64_t) rb);
                            /* A refusal must never be silent: the first attempt at this path reported success
                             * while the head returned zeros, and the only visible symptom was id=0 logit=0. */
                            if (g_rc != 0 && getenv("IN2_GPU_TRACE")) {
                                static int warned[IN2_TYPE_SLOTS];
                                if (ty_mv >= 0 && ty_mv < IN2_TYPE_SLOTS && !warned[ty_mv]) {
                                    warned[ty_mv] = 1;
                                    fprintf(stderr, "GPU refused ty=%d rc=%d n_in=%d n_out=%d (%s)\n",
                                            ty_mv, g_rc, n_in, n_out, t->info->name);
                                }
                            }
                            /* IN2_MOE_CHECK: compare the row the device wrote against the same row from the CPU
                             * kernel, at the call site that actually serves expert tensors (src/ty_mv/ap/op are in
                             * scope here; the batched path has a different one and patching that by mistake cost two
                             * segfaults earlier). Prints n_in so a K that is not a whole number of 256-element blocks
                             * is visible in the output rather than inferred. */
                            if (g_rc == 0 && getenv("IN2_MOE_CHECK")) {
                                float *ref = (float *)mv_alloc((size_t) n_out * sizeof(float));
                                if (ref) {
                                    float *opr[1] = { ref };
                                    in2_stinky_die("in2_lane:wubu_iq_rows", (ty_mv));
                                    wubu_iq_rows(ty_mv, src, (size_t) rb, n_in, ap, 1, opr, 0, n_out);
                                    double mx = 0.0, mag = 0.0;
                                    for (int vi = 0; vi < n_out; ++vi) {
                                        const double dd = fabs((double) y[vi] - (double) ref[vi]);
                                        if (dd > mx) mx = dd;
                                        if (fabs((double) ref[vi]) > mag) mag = fabs((double) ref[vi]);
                                    }
                                    fprintf(stderr, "MOECHECK ty=%d n_in=%d n_out=%d blk256=%d src=%p (%s) max_abs=%.3e max|ref|=%.3e rel=%.3e%c",
                                            ty_mv, n_in, n_out, n_in % in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */ == 0, (const void *) src, t->info->name, mx, mag,
                                            mag > 0.0 ? mx / mag : 0.0, 10);
                                    mv_release(ref);
                                }
                            }
                            if (g_rc == 0) {
                                gpu_done = 1;
                                in2_gpu_sec += (in2_now() - _g0);
                                if (in2_gpu_calls == 0)
                                    fprintf(stderr, "GPU tier: resident dense matvec engaged (%s)\n",
                                            t->info->name);
                                in2_gpu_calls += 1;
                            }
                        }
                    }
                    if (!gpu_done) { const double _q0 = in2_now();
                    in2_stinky_die("in2_lane:wubu_iq_rows", (ty_mv));
                    wubu_iq_rows(ty_mv, src, (size_t)rb, n_in, ap, 1, op, 0, n_out);
                    if (ty_mv >= 0 && ty_mv < IN2_TYPE_SLOTS) {
                        in2_ty_macs[ty_mv] += (double)n_out * (double)n_in;
                    } }
                    /* Does the kernel agree with THIS engine's own dequantiser on REAL bytes from THIS file?
                     * A kernel can be bit-identical to ggml on synthetic blocks and still disagree here, which
                     * would mean the file's encoding of that type is not ggml's canonical struct. */
                    if (getenv("IN2_CMP")) {
                        float *r0 = (float *)mv_alloc((size_t)n_in * sizeof(float));
                        if (r0) {
                            if (in2_dequant_slice(ctx, t, elem_off, n_in, r0) == WUBU_INKLING2_OK) {
                                double a0 = 0.0;
                                for (int i = 0; i < n_in; ++i) a0 += (double)r0[i] * (double)x[i];
                                fprintf(stderr, "CMP ty=%d row0 kernel=%.9g dequant=%.9g rel=%.3e\n",
                                        ty_mv, (double)y[0], a0, fabs((double)y[0] - a0) / (fabs(a0) > 1e-30 ? fabs(a0) : 1e-30));
                            }
                            mv_release(r0);
                        }
                    }
                    mv_release(actbuf); mv_release(whole);
                    return WUBU_INKLING2_OK;
                }
            }
            mv_release(actbuf); mv_release(whole);
        }
    }
    /* Translated maya kernels (bit-identical to ggml's AVX2 dot, verified per type) cover the gate/up formats.
     * One call handles every row of the expert, so the activation is quantised once and the row loops stay inside
     * the kernel. */
    int bq_exact = 0;
    { const char *e = getenv("IN2_EXACT_TY"); if (e && atoi(e) == (int)ty_mv) bq_exact = 1; }
    if (in2_kernels_enabled() && !bq_exact && (n_in % in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */) == 0 &&
        (ty_mv == 16 || ty_mv == 17 || ty_mv == 22) && wubu_iq_supported(ty_mv)) {
        const int64_t rb = gguf_raw_size(ty_mv, n_in);
        in2_q8k_blk *act = (in2_q8k_blk *)mv_alloc(((size_t)n_in / in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */) * sizeof(in2_q8k_blk));
        if (act) {
            const int64_t eo   = elem_off;
            const int64_t boff = (eo == 0) ? 0 : gguf_raw_size(ty_mv, eo);
            wubu_in2_tensor_t sh = *t;
            sh.file_offset = t->file_offset + (boff < 0 ? 0 : boff);
            /* MAP FIRST, do not copy. This lane used to malloc rb*n_out bytes and read() the whole slab on EVERY
             * call -- one 1 MB allocation, one 1 MB read and one free per expert matvec, 269 times per token for
             * IQ2_XS. The same tensor is already mmapped by every other branch in this file; the copy was there
             * because this was the first version and it never got revisited. The mapped pointer needs no lifetime
             * management and no copy, and wubu_iq_rows reads it exactly the same way. */
            const unsigned char *msrc = (boff >= 0) ? wubu_inkling2_map_ptr(ctx, &sh) : NULL;
            unsigned char *whole = NULL;
            const unsigned char *srcp = msrc;
            if (!srcp) {
                whole = (unsigned char *)mv_alloc((size_t)rb * (size_t)n_out);
                if (whole && wubu_inkling2_read(ctx, &sh, whole, rb * n_out) == WUBU_INKLING2_OK) srcp = whole;
            }
            if (msrc || srcp) {
                in2_q8k_quantise(x, n_in / in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */, act);   /* groups, not elements: 9 blocks for a 2304 row */
                const void *ap[1] = { (const void *)act };
                float *op[1] = { y };
                in2_stinky_die("in2_lane:wubu_iq_rows", (ty_mv));
                wubu_iq_rows(ty_mv, (const void *)srcp, (size_t)rb, n_in, ap, 1, op, 0, n_out);
                mv_release(act); mv_release(whole);
                return WUBU_INKLING2_OK;
            }
            mv_release(whole);
        }
        mv_release(act);
    }
    /* Types with a fused row kernel: Q2_0 (`down`) and IQ2_XS (gate/up). Everything else still materialises. */
    /* Both types now have a vectorised path (Q2_0 float AVX2, IQ2_XS int8 AVX2 against a once-per-matvec
     * activation). The IQ2_XS SCALAR fused form measured 14% SLOWER
     * than materialise-then-dot (48,014/48,121 ms against 42,230/42,227 ms, twice each, logits identical), because
     * the per-group double accumulator serialises 8 dependent adds while the materialised dot interleaves two.
     * So it stays behind IN2_FAST until an AVX2 IQ2_XS kernel exists - a quantised load path is not a speedup
     * just because it skips the buffer. */
    /* Type 17 (IQ2_XS) still runs its int8-activation row kernel here, and it is the LAST int8 path left on the
     * expert dispatcher now that 19 and 42 have fused f32 kernels. IN2_EXACT_TY must gate this branch too: it only
     * gated the branch above, which is why forcing types there measured nothing while IN2_NOFAST changed everything. */
    int ft_exact = 0;
    { const char *e = getenv("IN2_EXACT_TY"); if (e && atoi(e) == (int)ty_mv) ft_exact = 1; }
    /* ty 17 (IQ2_XS) has a fused FMA kernel that multiplies the f32 activation directly (dot_row_iq2_xs), so it is
     * EXACT enough for the shipping lane -- it is not one of the int8-approximation kernels and does not need
     * IN2_FAST. Only the int8 activation (actq, below) is gated. */
    /* IQ2_XS and IQ2_S through the same owner as 16/19: wubu_iq_rows(17) is dot_rows_nt_17, 32 values per iteration over a
     * q8_K activation, where this lane calls dot_row_iq2_xs_q8_fast once per row. Measured in situ: ty17 was 1866
     * us per expert call (n_out=2304, n_in=2304) against 450 us for ty16 on the wubu_iq_rows path, same shape, same
     * bytes -- the per-row call and its repeated index setup is the difference. The branch below keeps the row lane
     * as the fallback, and IN2_NO_IQ2_Q8 leaves this function exactly as it was. Exact f32 (IN2_EXACT_TY=17) costs
     * 24x: 6.282 s of ty17 per 16 tokens against 0.507 s, and 1.88 tok/s against 4.76. */
    if ((ty_mv == 17 || ty_mv == 22) && (n_in % in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */) == 0 && n_out > 0 && getenv("IN2_IQ2_Q8") != NULL) {
        const int tq = (int) ty_mv;
        const int64_t rbq = gguf_raw_size(tq, n_in);
        const int64_t boq = (elem_off == 0) ? 0 : gguf_raw_size(tq, elem_off);
        wubu_in2_tensor_t sh = *t;
        if (rbq > 0 && boq >= 0) {
            sh.file_offset = t->file_offset + boq;
            const unsigned char *mq = wubu_inkling2_map_ptr(ctx, &sh);
            if (mq && in2_rows_q8(tq, (const void *) mq, rbq, (int) n_in, (int) n_out, x, y))
                return WUBU_INKLING2_OK;
        }
    }
    const int fast_ty = (getenv("IN2_NOFAST") == NULL && !ft_exact && (ty_mv == 42 || ty_mv == 17)) ? ty_mv : -1;
    const int64_t row_bytes = (fast_ty > 0) ? gguf_raw_size(fast_ty, n_in) : -1;
    unsigned char *rawrow = (row_bytes > 0) ? (unsigned char *)mv_alloc((size_t)row_bytes) : NULL;
    /* int8 activation for the IQ2_XS vector path: quantised ONCE here and reused by every row of the expert, which
     * is the amortisation that makes the kernel pay. Only when the type and the ISA both allow it. */
    in2_act_q8 *actq = NULL;
    /* IN2_NO_ACTQ separates the two approximations this kernel makes: the IQ2 weights stay dequantised exactly as
     * before, but the activation is NOT squeezed to int8 per 32-block. That is the one-variable test of whether
     * the parity gap is our own quantisation or a real disagreement with the reference. */
    if (in2_kernels_enabled() && fast_ty == 17 && (n_in % 32) == 0 && __builtin_cpu_supports("avx2") &&
        getenv("IN2_NO_ACTQ") == NULL) {
        actq = (in2_act_q8 *)mv_alloc(((size_t)n_in / 32) * sizeof(in2_act_q8));
        if (actq) in2_act_quantise(x, n_in / 32, actq);
    }
    /* One read for the whole slab this matvec needs (see the per-row comment below). */
    unsigned char *bulk = NULL;
    int64_t bulk_rb = (t && t->info) ? gguf_raw_size(t->info->ggml_type, n_in) : -1;
    if (bulk_rb > 0 && n_out > 0) {
        bulk = (unsigned char *)mv_alloc((size_t)bulk_rb * (size_t)n_out);
        if (bulk) {
            wubu_in2_tensor_t sh = *t;
            const int64_t bo = (elem_off == 0) ? 0 : gguf_raw_size(t->info->ggml_type, elem_off);
            sh.file_offset = t->file_offset + bo;
            if (wubu_inkling2_read(ctx, &sh, bulk, bulk_rb * n_out) != WUBU_INKLING2_OK) { mv_release(bulk); bulk = NULL; }
        }
    }
    for (int o = 0; o < n_out; ++o) {
        /* Take the row from the bulk slab when it lines up with the row stride: this loop used to issue one pread
         * per output row, which is why the fused kernel never paid for itself. */
        const unsigned char *rowp = (rawrow && bulk && bulk_rb == row_bytes) ? (bulk + (size_t)o * (size_t)row_bytes)
                                                                            : NULL;
        if (rowp) {
            {
                {
                    if (fast_ty == 42) {
            /* IN2_DN_NT: route the down row through the batched entry (measured ~53 G MAC/s at nb=8) instead of
             * dot_row_q2_0 (12.6 G MAC/s). The open question this answers is whether that advantage survives at nt=1,
             * which is the shape the default lane presents, so it is gated and checked for identical ids first. */
            if (getenv("IN2_DN_NT") &&
                in2_matvec_quant_nt(ctx, t, elem_off + (int64_t) o * (int64_t) n_in, x, 1, 1, n_in, &y[o]) == WUBU_INKLING2_OK) {
                /* taken */
            } else dot_row_q2_0(rowp, x, n_in, &y[o]);
        }
                    /* 32-wide is the default: bit-identical (bench: worst |d| = 0.000e+00 over 16 rows) and 1.59x
                     * on the kernel standalone, 446 -> 280 ns/row at 2304 elements. End-to-end it is inside this
                     * box's spread (ty17 0.550 -> 0.507 s, a ~17 % share), and the engine sees ~2.66 G weights/s
                     * where the bench sees 5.16, so this path is partly memory-bound in situ. It stays because it is
                     * strictly less work per row and exact -- not because a token number moved.
                     * IN2_IQ2XS_8W restores the 8-value reduction for a parity A/B. */
                    else if (actq)         y[o] = getenv("IN2_IQ2XS_8W") ? dot_row_iq2_xs_q8(rowp, actq, n_in / 32)
                                                                        : dot_row_iq2_xs_q8_fast(rowp, actq, n_in / 32);
                    else                   dot_row_iq2_xs(rowp, x, n_in, &y[o]);
                    /* The row kernels write y[o] unconditionally, so no status contract can catch a bad value: the
                     * only place to catch one is here. Report the row, the offset and whether the ACTIVATION or the
                     * ROW DATA is to blame -- the two are different bugs and the file has been verified clean. */
                    if (!isfinite(y[o]) && getenv("IN2_Q2CHECK")) {
                        long bx = 0; long firstx = -1;
                        for (int i = 0; i < n_in; ++i)
                            if (!isfinite(x[i])) { if (firstx < 0) firstx = i; ++bx; }
                        fprintf(stderr, "Q2CHECK ty=%d o=%d off=%lld n_in=%d y=%g bad_x=%ld first_x=%ld row=[%02x %02x %02x %02x %02x %02x %02x %02x]\n",
                                fast_ty, o, (long long)(elem_off + (int64_t)o * n_in), n_in, (double)y[o],
                                bx, firstx, rowp[0], rowp[1], rowp[2], rowp[3],
                                rowp[4], rowp[5], rowp[6], rowp[7]);
                    }
                    continue;
                }
            }
        }
        /* Bulk read, not one read per row. in2_dequant_slice issues a pread per call, so a materialised matvec was
         * 2304 syscalls for one 5 MB slab -- and the fast lane's single bulk read was the entire speed difference
         * between them (9.4 s against 2.1 s for three tokens). One read, then decode each row out of the buffer. */
        if (bulk) {
            gguf_dequantize(bulk + (size_t)o * (size_t)bulk_rb, t->info->ggml_type, n_in, row);
        } else if (in2_dequant_slice(ctx, t, elem_off + (int64_t)o * n_in, n_in, row) != WUBU_INKLING2_OK) {
            mv_release(actq);
            mv_release(rawrow);
            if (row != row_stack) mv_release(row);
            return WUBU_INKLING2_ERR_IO;
        }
        /* One dot owner. The row is already f32 (the f16 block scales are decoded with integer bit work in
         * wubu_f16_bits.h, so dequantising costs no floating-point conversion), which means the dot does NOT need
         * int8 activation quantisation to be fast: it can multiply the activation as it stands. That removes the
         * 0.2-nat activation error at its source instead of buying accuracy with a slower lane.
         *
         * Accumulated in f32 lanes for speed and reduced into doubles at the end: the product magnitudes here are
         * ~1e-2, 2304 terms, so the f32 partial sums sit near 1e-6 relative -- below the float32 egress the engine
         * records in, which is the only precision the caller can see. */
        y[o] = in2_dot_f32_avx2(row, x, n_in);
    }
    mv_release(bulk);
    mv_release(actq);
    mv_release(rawrow);
    if (row != row_stack) mv_release(row);
    /* Covers EVERY branch. Q2CHECK sits on the row-kernel branch alone, so if the experts reach
     * in2_dequant_slice instead, that check is silent by absence rather than by measurement -- the same trap as
     * GYNAN sitting inside an if (okall) that never ran. This scan runs whichever path produced y. */
    if (getenv("IN2_YNaN")) {
        long b = 0; int first = -1;
        for (int i = 0; i < n_out; ++i) if (!isfinite(y[i])) { if (first < 0) first = i; ++b; }
        /* The row is a dot of a decoded weight row with x. Two operands, so count both: a NaN in x blames the
         * activation, a clean x with a NaN y blames the decoded row. Nothing else can produce the value. */
        long bx = 0; int firstx = -1;
        for (int i = 0; i < n_in; ++i) if (!isfinite(x[i])) { if (firstx < 0) firstx = i; ++bx; }
        if (b) fprintf(stderr, "YNAN t=%s ty=%d off=%lld n_out=%d n_in=%d bad=%ld first=%d y0=%g bad_x=%ld first_x=%d\n",
                       (t && t->info) ? t->info->name : "?", fast_ty, (long long)elem_off, n_out, n_in,
                       b, first, (double)y[first < 0 ? 0 : first], bx, firstx);
        /* The bytes themselves. A clean x with a NaN y and a successful read means the block DECODES to NaN, and the
         * only fields that can do that are the scale (f16: 0x7c00 inf, 0x7e00 NaN) or a garbage exponent. Print the
         * first eight bytes of the offending row so the next step is inspection rather than inference. */
        /* Re-decode the offending row through THIS function's own path and inspect the floats. If the copy is
         * finite, the decoded weights are innocent and the NaN is produced by the dot; if the copy is NaN, the
         * decode is the producer. Guessing between these two has cost several runs already. */
        if (b && t && t->info && first >= 0) {
            float *chk = (float *)mv_alloc((size_t)n_in * sizeof(float));
            if (chk) {
                const int rrc = in2_dequant_slice(ctx, t, elem_off + (int64_t)first * n_in, n_in, chk);
                long cb = 0; int cf = -1;
                for (int i = 0; i < n_in; ++i) if (!isfinite(chk[i])) { if (cf < 0) cf = i; ++cb; }
                const int64_t _ro = elem_off + (int64_t)first * n_in;
                fprintf(stderr, "YNANROW rc=%d bad=%ld first=%d v0=%g v1=%g row_off=%lld byte_off=%lld abs=%lld nbytes=%lld\n",
                        rrc, cb, cf, (double)chk[0], (double)chk[1], (long long)_ro,
                        (long long)gguf_raw_size(t->info->ggml_type, _ro),
                        (long long)(t->file_offset + gguf_raw_size(t->info->ggml_type, _ro)),
                        (long long)gguf_raw_size(t->info->ggml_type, n_in));
                mv_release(chk);
            }
        }
        if (b && t && t->info && first >= 0) {
            const int64_t ro = elem_off + (int64_t)first * n_in;
            const int64_t bo = gguf_raw_size(t->info->ggml_type, ro);
            if (bo >= 0) {
                unsigned char raw[8] = {0};
                wubu_in2_tensor_t sh = *t;
                sh.file_offset = t->file_offset + bo;
                (void)wubu_inkling2_read(ctx, &sh, raw, 8);
                fprintf(stderr, "YNANBYTES ty=%d base=%lld row_off=%lld byte_off=%lld abs=%lld raw=%02x%02x %02x%02x %02x%02x %02x%02x\n",
                        t->info->ggml_type, (long long)t->file_offset, (long long)ro, (long long)bo,
                        (long long)(t->file_offset + bo),
                        raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7]);
            }
        }
    }
    return WUBU_INKLING2_OK;
}

/* Timed wrapper: every return path counted by tensor name (entry 1 = quant). */
/* The threaded entry was 6.2x on a bare wq matvec (39.3x above the memory floor down to 6.3x, see
 * proj_bench) but it was only reachable from in2_matvec_quant_nt, which the dense steps do not call -- so
 * gating it there changed nothing end to end. It is gated HERE, at the wrapper every dense caller actually
 * goes through. mt's own row bodies call in2_matvec_quant_impl directly, so this cannot re-enter itself. */
int in2_matvec_quant_mt(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t elem_off,
                        const float *x, int n_out, int n_in, float *y);

#include <execinfo.h>
/* One-shot backtrace probe: a shape that appears in the counters but in no source line needs its caller
 * named, not guessed. Gated by IN2_BT so it costs nothing in a normal run. */
static int in2_bt_done(void)
{
    if (!getenv("IN2_BT")) return 1;
    static int d = 0;
    if (d) return 1;
    d = 1;
    return 0;
}

/* f16 bit pattern -> float, exactly, so the aligned host reference can dequantise an in2_q8_0_blk without depending on a
 * helper that may drift. Subnormals and the exponent extremes are handled because an activation block can be all-tiny. */
static float in2_half_to_float(uint16_t h)
{
    const uint32_t sg = (uint32_t) (h >> 15) & 1u, e = (uint32_t) (h >> 10) & 0x1Fu, m = (uint32_t) h & 0x3FFu;
    uint32_t f;
    if (e == 0u) {
        if (m == 0u) f = sg << 31;
        else { int ee = -14; uint32_t mm = m; while ((mm & 0x400u) == 0u) { mm <<= 1; --ee; }
               f = (sg << 31) | ((uint32_t) (ee + 127) << 23) | ((mm & 0x3FFu) << 13); }
    } else if (e == 31u) f = (sg << 31) | 0x7F800000u | (m << 13);
    else f = (sg << 31) | ((e - 15u + 127u) << 23) | (m << 13);
    float out; memcpy(&out, &f, sizeof out); return out;
}
/* in2_f32_to_f16: existing RNE converter in wubu_act_quant.c (decl wubu_iq2q8.h). */
int in2_matvec_quant(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t elem_off,
                     const float *x, int n_out, int n_in, float *y)
{
    in2_tot_add(n_in, n_out);
    in2_tot_done();
    if (n_out == 8192 && !in2_bt_done()) {
        void *bt[12];
        const int nb = backtrace(bt, 12);
        backtrace_symbols_fd(bt, nb, 2);
    }
    if (getenv("IN2_MVCNT")) {   /* bucket by shape: the last call printed is not the distribution */
        static long _gu = 0, _dn = 0, _ot = 0;
        if (n_in == 2304 && n_out == 2304) {
            #pragma omp atomic
            ++_gu;
        } else if (n_in == 1152 && n_out == 2304) {
            #pragma omp atomic
            ++_dn;
        } else {
            #pragma omp atomic
            ++_ot;
        }
        if (((_gu + _dn + _ot) % 128) == 0)
            fprintf(stderr, "MVCNT gu(2304->2304)=%ld dn(1152->2304)=%ld other=%ld\n", _gu, _dn, _ot);
    }
    if (getenv("IN2_NT1_MT") && n_out >= 2) return in2_matvec_quant_mt(ctx, t, elem_off, x, n_out, n_in, y);
    IN2_PH_SCOPE(_ph5, 5);
    const double _q0 = in2_now();
    if (getenv("IN2_EXP_OFF") && t && t->info && strstr(t->info->name, "ffn_gate_up"))
        fprintf(stderr, "EXPOFF off=%lld n_out=%d n_in=%d\n", (long long) elem_off, n_out, n_in);
    /* IN2_CPU_Q8: give the HOST the card's activation quantisation. llama.cpp's IQ matvec takes q8_K activations
     * (ggml_vec_dot_iq*_q8_K) and this model's weights are IQ*, so the f32 product this path computes by default is more
     * precise than the format's own reference implementation. Measured: CPU and card disagreed by 1.24e-2 at layer 5 while
     * agreeing to 1.77e-7 once the activation was round-tripped (IN2_GRP_PARITY_Q8). Off by default until the logit shift
     * is measured -- a change to every dot in the engine does not become the default because it is tidier. */
    const float *xa = x;
    float xq8[4096];
    if (getenv("IN2_CPU_Q8") && x && t && t->info && n_in > 0 && n_in <= 4096) {
        const int tyq = t->info->ggml_type;
        if (tyq == 8 || tyq == 40 || tyq == 42) {
            /* ALIGNED REFERENCE. in2_matvec_quant_nt_impl stages exactly these three types as q8_0 (32-value blocks) and
             * everything else as q8_K, so a host reference that always used q8_K was measuring a different quantiser from
             * the one the batched paths use -- which is where the 0.004 residual between q8_K host (24.3042) and the
             * expert-major path's q8_0 (24.3082) came from. Mirroring the choice makes them agree by construction. */
            if ((n_in % 32) == 0 && n_in / 32 <= 128) {
                const int ng = n_in / 32;
                in2_q8_0_blk qb0[128];
                in2_q8_0_quantise(x, ng, qb0);
                for (int i = 0; i < n_in; ++i)
                    xq8[i] = (float) qb0[i / 32].qs[i % 32] * in2_half_to_float(qb0[i / 32].d);
                xa = xq8;
            }
        } else if ((n_in % in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */) == 0) {
            block_q8_K qb[16];
            quantize_row_q8_K(x, qb, n_in);
            for (int i = 0; i < n_in; ++i) xq8[i] = (float) qb[i / in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */].qs[i % in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */] * qb[i / in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */].d;
            xa = xq8;
        }
    }
    const int rc = in2_matvec_quant_impl(ctx, t, elem_off, xa, n_out, n_in, y);
    /* IN2_XNAN: NTMAN only covers the nt dispatcher and the LM head does not go through it, so a NaN shows up as
     * all-NaN logits with no record of its origin. Test BITS, not isfinite(): this build is -ffast-math and
     * isfinite()/isnan() constant-fold to false, which is exactly how the first version of this probe missed 2304
     * non-finite inputs and reported nothing. Check input AND output so the first projection that EMITS a NaN is the
     * one that gets named. */
    if (getenv("IN2_XNAN")) {
        const char *nm = (t && t->info && t->info->name) ? t->info->name : "?";
        int64_t bx = 0, by = 0;
        if (x) for (int64_t i = 0; i < n_in; ++i) if (in2_nonfinite(x[i])) ++bx;
        if (y) for (int64_t i = 0; i < n_out; ++i) if (in2_nonfinite(y[i])) ++by;
        if (bx || by) fprintf(stderr, "XNAN %-36s ty=%d n_in=%d n_out=%d off=%lld badin=%lld badout=%lld x0=%g\n",
                              nm, (t && t->info) ? t->info->ggml_type : -1, n_in, n_out,
                              (long long)elem_off, (long long)bx, (long long)by, x ? x[0] : 0.0f);
    }
    const double _q1 = in2_now();
    if (n_in == 2304 && n_out == 8192) {
        g_head_calls++; g_head_sec += _q1 - _q0;
        /* The head owns a card kernel (g_q_fn[3], IQ4_XS through the f32-activation path) but every GPU gate also
         * requires !omp_in_parallel(). If the head is called from inside a region it silently runs on the CPU at a
         * quarter of the rate, which is exactly what a 9 GB/s head looks like. */
        if (getenv("IN2_HEADDIR"))
            fprintf(stderr, "HEADDIR in_parallel=%d thr=%d gpu_q=%s headcalls=%ld\n",
                    omp_in_parallel(), omp_get_thread_num(), getenv("IN2_GPU_Q") ? getenv("IN2_GPU_Q") : "(unset)",
                    (long) g_head_calls);
        /* IN2_DUMP_LOGITS: this is the path the LM head actually takes (Q8_0 direct from the mapping), so the probe
         * belongs here -- wiring it only at the nt dispatcher produced no output at all, which is how a documented
         * flag can be dead. max@index plus the nonzero count separates "flat because zero" from "flat because the
         * accumulator never ran". */
        /* IN2_LOGIT_DUMP=<path>: append this head chunk's logits as raw f32, in call order, so the file is the whole
         * vocabulary and CPU against card becomes a max|d| and an argmax agreement rather than an inference from token
         * flips. This is the path the head actually takes; the nt dispatcher never sees it. */
        if (rc == WUBU_INKLING2_OK && y) {
            const char *ld = getenv("IN2_LOGIT_DUMP");
            if (ld && ld[0]) {
                /* One file per chunk offset. Appending to a single file from parallel head chunks makes the order racy,
                 * and a racy dump looks exactly like a correctness fault: the first comparison I ran showed 14 of 24
                 * chunks bit-identical and the rest off by 12, which is what misaligned chunks look like. */
                char lfp[512];
                snprintf(lfp, sizeof lfp, "%s.%lld", ld, (long long) elem_off);
                FILE *lf = fopen(lfp, "wb");
                if (lf) { fwrite(y, sizeof(float), (size_t) n_out, lf); fclose(lf); }
            }
        }
        if (getenv("IN2_DUMP_LOGITS") && rc == WUBU_INKLING2_OK && y) {
            int am = 0; float mx = y[0], mn = y[0]; int64_t nz = 0;
            for (int i = 0; i < n_out; ++i) {
                if (y[i] > mx) { mx = y[i]; am = i; }
                if (y[i] < mn) mn = y[i];
                if (y[i] != 0.0f || in2_nonfinite(y[i])) ++nz;
            }
            int64_t nan = 0, inf = 0;
            for (int i = 0; i < n_out; ++i) if (in2_nonfinite(y[i])) ++nan;
            float xmx = 0.0f; int64_t xnf = 0;
            for (int i = 0; x && i < n_in; ++i) { const float a = fabsf(x[i]); if (a > xmx) xmx = a; if (in2_nonfinite(x[i])) ++xnf; }
            fprintf(stderr, "LOGITCHUNK ty=%d %-24s n_out=%d off=%lld nonzero=%lld nan=%lld inf=%lld max=%g@%d first=%g\n",
                    (t && t->info) ? t->info->ggml_type : -1,
                    (t && t->info && t->info->name) ? t->info->name : "?",
                    n_out, (long long)elem_off, (long long)nz, (long long)nan, (long long)inf, mx, am, y[0]);
            fprintf(stderr, "  LOGITIN x0=%g xmax=%g xnonfinite=%lld n_in=%d\n", x ? x[0] : 0.0f, xmx, (long long)xnf, n_in);
        }
    }
    in2_cs_add2(1, t, n_in, n_out, _q1 - _q0);
    return rc;
}


/* Batched dense projection: Y[i] = W . X[i] for i in [0, nt).
 *
 * This replaces "materialise the weight matrix as floats, then dot it once per position". Two costs disappear:
 * the f32 copy (wq is 3072 x 2304 = 28 MB, rebuilt on every layer visit, so ~2 GB of dequantisation per token
 * across 24 layers x 3 passes) and the per-position scalar dot. The kernel decodes each weight row ONCE and
 * applies it to all nt tokens, which is the whole reason batching matters: per-position calls would re-read the
 * matrix and lose the reuse.
 *
 * nt is grouped in eights because the kernels take an array of activation pointers. Falls back to the exact
 * per-position float path, materialising only when the kernels cannot take the type. */
/* per-type cost accounting, filled when IN2_TIMETY is set */
/* in2_ty_sec/in2_ty_calls/in2_ty_macs: definitions stay in the forward (seam externs) -- dup copies removed (leaf 8). */

int in2_matvec_quant_mt(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t elem_off,
                        const float *x, int n_out, int n_in, float *y);

static int g_in2_no_gpu;   /* set only while taking a CPU reference inside the GPU branch */

static int in2_matvec_nt_impl(gguf_ctx *ctx, const wubu_in2_tensor_t *t,
                  const float *X, int nt, int n_in, int n_out, float *Y)
{
    IN2_PH_SCOPE(_ph4, 4);
    /* NOTE: lane-adapter bindings deliberately NOT mirrored here (2026-12-09): binding g_q_fn[8] in this
     * entry made ty14 nt take the GPU adapter during parallel prefill and corrupted output
     * nondeterministically (lane staging is not concurrent-safe; see GAP-REGISTER). HEAD behavior kept:
     * quant_impl binds them when it runs. */
    /* K-PARITY: check the affine repack (src/wubu_k_repack.c) against the engine's own K-quant dot, per type, with no
     * GPU in the loop. rel ~1e-1 means the repack is wrong and nothing may be wired to it; rel ~1e-7 means the existing
     * int8 kernel can serve these shapes (which is the only reason to build the repack at all). */
    if (getenv("IN2_KPARITY") && t && t->info && nt == 1 && n_in > 0 && n_out >= 1 &&
        (n_in % in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */) == 0 && (t->info->ggml_type == 12 || t->info->ggml_type == 13 || t->info->ggml_type == 14)) {
        const int ty = (int) t->info->ggml_type;
        static int seen[IN2_TYPE_SLOTS];
        static int8_t *qbuf; static float *abbuf, *sxbuf; static uint8_t *rowbuf; static long rbsz;
        const size_t nf = (size_t) (n_in / 16);
        const long long rb = gguf_raw_size(ty, n_in);
        if (!qbuf && rb > 0) {
            qbuf = (int8_t *) malloc((size_t) n_in);
            abbuf = (float *) malloc(nf * 2 * sizeof(float));
            sxbuf = (float *) malloc(nf * sizeof(float));
            rowbuf = (uint8_t *) malloc((size_t) rb);
            rbsz = (long) rb;
        }
        if (qbuf && abbuf && sxbuf && rowbuf && !seen[ty & 255]) {
            seen[ty & 255] = 1;
            const unsigned char *mp = wubu_inkling2_map_ptr(ctx, t);
            const uint8_t *rowp = mp ? mp : NULL;
            if (!rowp && wubu_inkling2_read(ctx, t, rowbuf, rbsz) == WUBU_INKLING2_OK) rowp = rowbuf;
            if (rowp && wubu_k_repack(rowp, ty, n_in, qbuf, abbuf)) {
                wubu_k_sumx(X, n_in, sxbuf);
                const float aff = wubu_k_affine_dot(qbuf, abbuf, X, sxbuf, n_in);
                float ref = 0.0f;
                if (in2_matvec_quant_impl(ctx, t, 0, X, 1, n_in, &ref) == WUBU_INKLING2_OK) {
                    const double rel = fabs((double) ref - (double) aff) / (fabs((double) ref) + 1e-9);
                    fprintf(stderr, "KPARITY ty=%d n_in=%d aff=%.9g cpu=%.9g rel=%.3e\n",
                            ty, n_in, (double) aff, (double) ref, rel);
                }
            }
        }
    }
    /* Entry stamp for the ty==14 branch: everything between here and the branch (type trials, GPU lanes, NaN
     * guards) is real cost that the branch timer cannot see, and the q phase's wall time exceeded its kernel's by
     * 2x with no explanation. */
    const double _impl0 = in2_now();
    if (getenv("IN2_TYSEEN") && t && t->info) {
        static int seen[IN2_TYPE_SLOTS];
        int ty = (int)t->info->ggml_type;
        if (ty >= 0 && ty < IN2_TYPE_SLOTS && !seen[ty]) {
            seen[ty] = 1;
            fprintf(stderr, "TYSEEN %s ty=%d n_in=%lld n_out=%lld\n", "in2_matvec_nt_impl",
                    ty, (long long)n_in, (long long)n_out);
        }
    }
    if (n_in > 0 && n_out > 0) in2_stage_note(t, (int64_t)nt * n_out, n_in);
    /* Which dense calls actually make up the 33 ms `nt` block, and how many bytes they move. Distinct shapes are keyed by
     * (n_out, n_in) so a token's 168 calls collapse to a handful of lines. */
    if (getenv("IN2_DENSEMAP") && t && t->info && (int) t->info->ggml_type == 8) {
        static struct { int n_out, n_in; long calls; double bytes; } dm[64];
        static int ndm, ncall;
        const double rb_ = (double) gguf_raw_size(8, n_in);
        int f = -1;
        for (int i = 0; i < ndm; ++i) if (dm[i].n_out == n_out && dm[i].n_in == n_in) { f = i; break; }
        if (f < 0 && ndm < 64) { f = ndm++; dm[f].n_out = n_out; dm[f].n_in = n_in; }
        if (f >= 0) { dm[f].calls++; dm[f].bytes += rb_ * (double) n_out; }
        if ((++ncall % 2048) == 0) {
            double tot = 0.0;
            for (int i = 0; i < ndm; ++i) tot += dm[i].bytes;
            fprintf(stderr, "DENSEMAP calls=%d total=%.1f MB (per token: %.1f MB)\n", ncall, tot / 1e6, tot / 1e6 / 4.0);
            for (int i = 0; i < ndm; ++i)
                fprintf(stderr, "  %5d x %5d  calls=%6ld  %.1f MB  %.1f%%\n", dm[i].n_out, dm[i].n_in,
                        dm[i].calls, dm[i].bytes / 1e6, tot > 0 ? 100.0 * dm[i].bytes / tot : 0.0);
        }
    }

    /* Whole-tensor quantised GPU GEMV, single token, no slice: the same shape the CPU row loop computes. */
    if (getenv("IN2_GPU_Q") && !g_in2_no_gpu && nt == 1 && t && t->info && t->info->name[0] &&
        strstr(t->info->name, "exps") == NULL &&
        /* The head (IQ4_XS, 240 MB a token) is issued from INSIDE the parallel region on all eight threads -- HEADDIR
         * measured in_parallel=1 with gpu_q=1 on every chunk -- so !omp_in_parallel() shut it out of its own kernel and
         * it ran on the CPU at ~9 GB/s, a third of the whole token. The lane is already serialised by g_lane_mutex, so
         * the head is allowed through from inside a region when IN2_HEAD_GPU is set; everything else keeps the rule. */
        (!omp_in_parallel() || (t->info->ggml_type == 23 && getenv("IN2_HEAD_GPU")))) {
        const int qty = t->info->ggml_type;
        /* Bisect the end-to-end divergence by type: the per-kernel parity table (4.8e-07 Q8_0, 1.3e-06 Q6_K) says the
         * kernels are right, so if one type alone lands the token gate and the other does not, the fault is in the
         * wiring of that type and not in the arithmetic. */
        if (getenv("IN2_GPU_Q_TY") && atoi(getenv("IN2_GPU_Q_TY")) != qty) goto gpu_q_skip;
        void *fn = in2_qsym(qty);
        if (fn) {
            const long long rb_q = gguf_raw_size(qty, n_in);
            if (rb_q > 0) {
                wubu_in2_tensor_t sh = *t;
                const unsigned char *msrc = wubu_inkling2_map_ptr(ctx, &sh);
                if (msrc) {
                    typedef int (*qsig_t)(long long, const void *, unsigned long long, const float *, int, float *, int);
                    const double _q0 = (g_ph_on == 1 && omp_get_thread_num() == 0) ? omp_get_wtime() : 0.0;
                    const int qrc = ((qsig_t)fn)((long long)t->file_offset, msrc,
                                                 (unsigned long long)rb_q * (unsigned long long)n_out,
                                                 X, n_in, Y, n_out);
                    if (_q0 > 0.0) {
                        #pragma omp atomic
                        g_ph[3] += omp_get_wtime() - _q0;
                        #pragma omp atomic
                        g_ph_qcalls++;
                    }
                    if (qrc == 0) {
                        /* IN2_GPUQ_DBG: the CPU reference for the same call, printed only when the card is wrong, so the
                         * output names the tensor and shape where Q8_0 loses its 0.13 instead of averaging over 168
                         * calls. g_in2_no_gpu keeps the reference off the GPU without touching the environment. */
                        if (getenv("IN2_GPUQ_DBG")) {
                            float *yref = (float *) malloc(sizeof(float) * (size_t) n_out);
                            if (yref) {
                                g_in2_no_gpu = 1;
                                in2_matvec_nt_impl(ctx, t, X, 1, n_in, n_out, yref);
                                g_in2_no_gpu = 0;
                                float md = 0.0f; int wi = 0;
                                for (int i = 0; i < n_out; ++i) {
                                    const float dv = fabsf(yref[i] - Y[i]);
                                    if (dv > md) { md = dv; wi = i; }
                                }
                                if (md > 1e-4f)
                                    fprintf(stderr, "GPUQDBG %-22s ty=%d n_in=%d n_out=%d off=%lld maxd=%.6f @%d cpu=%.6f gpu=%.6f\n",
                                            t->info->name, qty, n_in, n_out, (long long) t->file_offset, md, wi, yref[wi], Y[wi]);
                                free(yref);
                            }
                        }
                        return WUBU_INKLING2_OK;
                    }
                }
            }
        }
    }
gpu_q_skip:;

    /* f16 dense lane: this is the batched dense path the decode actually uses (wq/wk/wv/wo/wgate/wrel/head...).
     * Do each token's N=1 cuBLAS matvec serially here (single-threaded entry, before this function's own OpenMP),
     * and only if every token succeeds; otherwise fall through to the CPU path untouched. */
    if (getenv("IN2_GPU_F16") && t && t->info && t->info->name[0] && strstr(t->info->name, "exps") == NULL) {
        /* One GEMM at M=nt (prefill passes the whole prompt here) instead of nt serial GEMVs. */
        if (in2_try_f16_m(t, X, nt, n_out, n_in, Y)) return WUBU_INKLING2_OK;
        { int all = 1;
          for (int i = 0; i < nt; ++i)
            if (!in2_try_f16(t, 0, X + (size_t) i * n_in, n_out, n_in, Y + (size_t) i * n_out)) { all = 0; break; }
          if (all) return WUBU_INKLING2_OK; }
    }
    const int ty = (t && t->info) ? t->info->ggml_type : -1;
    /* Fused Q8_0 f32-activation path. THIS is the dispatcher the attention tensors use -- not in2_matvec_quant, whose
     * Q8_0 gate measured exactly zero effect on layer 0, and not quantized_matmul, whose fused branch was never
     * entered even once. Q8_0 is 85 tensors here and its int8 activation is the same order as the 2.8e-3 layer-0
     * divergence this path is meant to remove.
     *
     * It was made opt-in on a 12-token measurement that had it at 2.89 tok/s against 3.49-3.77 without it, with
     * PHASE_TYPE ty8 at 1.528 s against 0.890 s. Re-measured after the expert lane went onto the maddubs kernels,
     * with the dense projections now the largest share of the token, it reverses and by more:
     *   16 tokens, 8 threads, interleaved pairs   QA8            IN2_NO_QA8=1
     *   tok/s                                     7.31/7.38/7.39 5.74/5.74/5.79   (+28 %)
     *   PHASE8 q 0.381 kv 0.130 gate_wo 0.295     vs q 0.473 kv 0.217 gate_wo 0.532
     * Oracle gate: GATE PASS 15/15 with it on. The activation rounding it introduces is q8_0 per 32 values, the same
     * class as the expert routes, and the tokens do not move.
     *   PHASE nt_impl                         2.147 s        1.385 s
     *   generated ids                         identical      identical
     * The basket costs ~24 % of the token rate and removes no divergence this model can see, because it malloc+reads
     * a full weight slab per call unless the mmap succeeds. Same convention as IN2_Q8IQ2S and IN2_EXPERT_Q8: a path
     * that buys no measured speed is opt-in, and the default is the fast one. */
    /* Q8_0, DIRECT FROM THE MAPPING. The default path row-dequantises to f32 and then dots; for the LM head that is
     * 8192 x 2304 x 4 B = 75 MB of f32 written and read per call, against a 48.88 MB dequant cache, so the head can
     * never fit and re-expands on every one of its 25 chunks per token: measured 132.6 ms/call, 143 MMAC/s, 7x slower
     * than a naive scalar dot. in2_dot_q8_0_f32 already exists and the same fused form is what the QA8 branch uses --
     * it just malloc+reads a slab first. The tensor is mmap'd here (CALLSITE CENSUS: read 0.0000 s), so dot on the
     * bytes where they lie. No allocation, no f32 materialisation, same kernel. */
    static int s_q8d = -1; if (s_q8d < 0) s_q8d = getenv("IN2_Q8DIRECT") != NULL;
    if (ty == 8 && (n_in % 32) == 0 && n_out > 0 && s_q8d   /* opt-in: MEASURED 2.30 tok/s vs 3.13 default, so in2_dot_q8_0_f32 is the slow part, not the f32 row */) {
        const int64_t rb8 = gguf_raw_size(8, n_in);
        if (rb8 > 0) {
            wubu_in2_tensor_t sh = *t;
            const unsigned char *src = wubu_inkling2_map_ptr(ctx, &sh);
            if (src) {
                const double _q0 = (g_ph_on == 1 && omp_get_thread_num() == 0) ? omp_get_wtime() : 0.0;
                if (getenv("IN2_Q8MM")) {
                    /* The combination both earlier measurements point at: the madd q8 kernel (32 MAC/instruction)
                     * fed straight from the mapping, activation quantised once per call inside quantized_matmul --
                     * no slab malloc, no f32 row. Reuses the module wubu_moe.c:499 and wubu_mtp.c:250 already use;
                     * linking it required its _vd kernel owners (iq4xs, iq2xs, q3_k, q4_0) and WUBU_DIMS. */
                    for (int i = 0; i < nt; ++i)
                        quantized_matmul(X + (size_t)i * n_in, src, 8, n_in, n_out, rb8,
                                         Y + (size_t)i * n_out);
                } else {
                    for (int i = 0; i < nt; ++i)
                        for (int j = 0; j < n_out; ++j)
                            Y[(size_t)i * (size_t)n_out + (size_t)j] =
                                in2_dot_q8_0_f32(src + (size_t)j * (size_t)rb8, X + (size_t)i * n_in, n_in);
                }
                if (_q0 > 0.0) {
                    #pragma omp atomic
                    g_ph[3] += omp_get_wtime() - _q0;
                    #pragma omp atomic
                    g_ph_qcalls++;
                }
                return WUBU_INKLING2_OK;
            }
        }
    }
    /* K-QUANT PROJECTIONS ON THE CARD. Q4_K/Q5_K/Q6_K have no kernel of their own and used to be 33 ms of CPU work
     * every token. The lane now serves them through the affine int8 repack (src/wubu_k_repack.c), so this is the same
     * kernel and the same submission shape; the only new cost is the one-off repack at upload. */
    if ((ty == 12 || ty == 13 || ty == 14) && nt == 1 && n_out > 0 && n_in > 0 && (n_in % in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */) == 0 &&
        wubu_vk_matvec) {
        static int vk_k = -1;
        /* OPT-IN (IN2_K_GPU=1) until the residency miss below is fixed: as wired it re-repacks every call and runs
         * 0.13 tok/s (61 s for 8 tokens), so it must not be the default. */
        /* DEFAULT ON: measured faster AND parity-checked (IN2_KPARITY on a dispatched row: worst rel 1.09e-6/2.04e-6/
         * 2.05e-5 across 8 rows), at 128 tokens: moe 7.599 s vs 8.858 s = 59.4 vs 69.2 ms/token, nt_impl -47%.
         * The token stream differs from the CPU stream because 96 matvecs x 24 layers at 1e-6 moves a peaked argmax --
         * the same reason the Q8 lane was judged on parity rather than token identity. IN2_K_GPU=0 restores the CPU. */
        if (vk_k < 0) { const char *ev = getenv("IN2_K_GPU"); vk_k = ev ? (atoi(ev) != 0) : 1; }
        if (vk_k) {
            const long long rbK = gguf_raw_size(ty, n_in);
            const unsigned char *mk = wubu_inkling2_map_ptr(ctx, t);
            if (mk && rbK > 0 &&
                wubu_vk_matvec((long long) t->file_offset, mk, ty, (int) n_out, (int) n_in, X, Y))
                return WUBU_INKLING2_OK;
        }
    }
    static int s_noqa8 = -1; if (s_noqa8 < 0) s_noqa8 = getenv("IN2_NO_QA8") == NULL;
    if (ty == 8 && (n_in % 32) == 0 && n_out > 0 && s_noqa8) {
        const int64_t rb8 = gguf_raw_size(8, n_in);
        if (rb8 > 0) {
            wubu_in2_tensor_t sh = *t;
            const unsigned char *msrc = wubu_inkling2_map_ptr(ctx, &sh);
            /* Allocate the fallback ONLY when the map failed. The old order malloc'd and freed a full slab -- ~5.6 MB for
             * a 2304x2304 tensor, 203 times per token -- before discovering the tensor was already mapped, and a failed
             * malloc (or a machine under pressure) skipped the whole fast path. Q8MAP proves all 812 calls in a 4-token
             * run are mapped, so the allocation was pure waste. Nothing is allocated that will not be used. */
            unsigned char *slab8 = msrc ? NULL : (unsigned char *)malloc((size_t)rb8 * (size_t)n_out);
            if (msrc || slab8) {
                /* THE CARD LANE. Q8_0 tensors are packed once and held resident in VRAM, keyed by file offset; a call
                 * costs one dispatch (43 us measured for 2304x2304 at 130 GB/s) instead of reading 5.6 MB through the
                 * CPU. Fully gated: without IN2_VK, or without a mapped tensor, or on a shape the lane refuses, the
                 * CPU path below runs exactly as before. */
                /* A dispatch costs ~140 us of round trip in context (submit + fence + download). A projection whose
                 * whole dot product is smaller than that is a loss on the card no matter how fast the kernel is, so
                 * the lane takes only shapes big enough to amortise the round trip. The threshold is a knob and the
                 * sweep that set it is in docs/INKLING2-BANDWIDTH-LEDGER.md. */
                static long vk_min = -1;
                if (vk_min < 0) { const char *e = getenv("IN2_VK_MIN"); vk_min = e ? atol(e) : 0L; } /* 0: GPU-only (cpu-stinky crash order); IN2_VK_MIN re-admits small shapes to CPU only with IN2_ALLOW_STINKY_CPU */
                /* Opt-in (IN2_VK=1) with a MEASURED parity gate rather than a token gate: the corrected f32-activation
                 * kernel agrees with wubu_q8_f32_dot4 -- the exported CPU dot, the oracle -- to rel 3.6e-6 / 1.2e-7 / 0 /
                 * 9.1e-8 (IN2_Q8PARITY), i.e. float association only. But it is also NOT FASTER with the rounding gone
                 * (8.405 vs 8.333 s moe, median of 3), so the default keeps the CPU stream. */
                static int vk_proj = -1;
                /* DN_LANE implying this was tried and REVERTED on measurement (15-token DN run 49.3 s vs
                 * 5.4 s): the dense ty8 set and the DN union working set jointly exceed the one residency
                 * budget, so both thrash (same failure as nt-under-DN, 209ad678). CPU streams dense weights
                 * from RAM at ~50 GB/s; PCIe repack+upload under thrash is 10x slower. IN2_VK=1 opts in. */
                if (vk_proj < 0) { const char *ev = getenv("IN2_VK"); vk_proj = ev ? (atoi(ev) != 0) : 1; }   /* default ON (remeasured 2026-12-08: 13.88 vs 14.78s @128tok, tokens identical; IN2_VK=0 opts out. DN_LANE still warns: dense+union residency under DN_LANE thrashes -- that env stays off) */
                if (msrc && nt == 1 && vk_proj && wubu_vk_q8_matvec &&
                    (long long) n_out * (long long) n_in >= (long long) vk_min &&
                    wubu_vk_q8_matvec((long long) sh.file_offset, msrc, (int) n_out, (int) n_in, X, Y)) {
                    /* PARITY, MEASURED. The card answers this shape 11 % faster than the CPU, and the token stream moves.
                     * Before calling that infidelity, measure how far off it is: wubu_q8_f32_dot4 is the exported CPU dot
                     * and therefore the oracle. rel ~1e-7 means the card is right and the token flip is chaos in a peaked
                     * distribution (24 layers x 4 projections of headroom); rel ~1e-3 means the kernel is answering a
                     * different question and must not be enabled, whatever it costs. */
                    if (getenv("IN2_Q8PARITY") && msrc && n_out >= 4 && n_in > 0) {
                        static int once;
                        if (!once) {
                            once = 1;
                            float ref[4] = { 0, 0, 0, 0 };
                            wubu_q8_f32_dot4(msrc, (size_t) rb8, X, n_in, ref);
                            for (int i = 0; i < 4; ++i) {
                                const double d = (double) ref[i];
                                const double rel = fabs(d - (double) Y[i]) / (fabs(d) + 1e-12);
                                fprintf(stderr, "Q8PARITY row=%d card=%.9g cpu=%.9g rel=%.3e\n",
                                        i, (double) Y[i], d, rel);
                            }
                        }
                    }
                    free(slab8);
                    return WUBU_INKLING2_OK;
                }
                /* The ty14 path already warns when it reads a tensor every call (Q14MAP). ty8 needed the same probe: the
                 * dense phases move ~134 MB per token in ~76 ms, which is 1.8 GB/s -- neither bandwidth nor arithmetic
                 * -- and a per-call read() of the whole slab is the only mechanism that produces that number. */
                extern long g_q8_map_hit, g_q8_map_miss;
                { long *ctr = msrc ? &g_q8_map_hit : &g_q8_map_miss;
                  #pragma omp atomic
                  (*ctr)++; }
                if (msrc || wubu_inkling2_read(ctx, &sh, slab8, rb8 * n_out) == WUBU_INKLING2_OK) {
                    /* in2_rows_q8_nt existed and was never called ("Not yet called: the call sites need the activation
                     * block handed in as nt contiguous rows, which is exactly how h/xn are laid out" -- its own
                     * comment). Prefill is the shape it was written for: every weight row read once for nt tokens
                     * instead of once per token. This is the first call site; identity is the gate's business. */
                    if (getenv("IN2_R8NT") && nt >= 2 && in2_rows_q8_nt(8, (const void *) (msrc ? msrc : slab8), rb8,
                                                  (int) n_in, (int) n_out, X, nt, Y))
                        return WUBU_INKLING2_OK;
                    const unsigned char *src = msrc ? msrc : slab8;
                    /* GEMM PREFILL (2026-12-09, Strata M=8/16 weight-pass lesson): nt>=256 chunks through the
                     * fp16 cooperative-matrix GEMM -- each weight panel read ONCE per 256-token chunk instead
                     * of once per token. Panel = dequantized Q8_0 in fp16 (host cache, src-keyed); numerics
                     * gated by tools/test_gemm_prefill.c (relRMS 2.8e-4 vs exact f32). Mutex-serialized:
                     * the gemm module has global panel/fence state. Tail (<256) falls to the adapter below.
                     * Escape: IN2_NO_GEMM_PREFILL=1. */
                    int nt_gemm_upto = 0;
                    if (!getenv("IN2_NO_GEMM_PREFILL") && nt >= 256 && n_out >= 64 && (n_in % 32) == 0 && wubu_vk_gemm_f16_ready()) {
                        static pthread_mutex_t _gemm_mtx = PTHREAD_MUTEX_INITIALIZER;
                        static uint16_t *_gpanel = NULL; static size_t _gpanel_sz = 0;
                        static const void *_gkey = NULL; static long _gkr = 0, _gki = 0;
                        pthread_mutex_lock(&_gemm_mtx);
                        const size_t need = (size_t) n_out * (size_t) n_in;
                        if (_gkey != (const void *) src || _gkr != n_out || _gki != n_in || !_gpanel) {
                            if (!_gpanel || _gpanel_sz < need) { free(_gpanel); _gpanel = malloc(need * 2); _gpanel_sz = need; }
                            if (_gpanel) {
                                const in2_q8_0_blk *qb = (const in2_q8_0_blk *) src;
                                const int nb8 = n_in / 32;
                                for (int r = 0; r < n_out; ++r)
                                    for (int b = 0; b < nb8; ++b) {
                                        const float d = in2_half_to_float(qb[(size_t) r * nb8 + b].d);
                                        for (int k = 0; k < 32; ++k)
                                            _gpanel[((size_t) r * n_in) + b * 32 + k] = in2_f32_to_f16((float) qb[(size_t) r * nb8 + b].qs[k] * d);
                                    }
                                _gkey = (const void *) src; _gkr = n_out; _gki = n_in;
                            }
                        }
                        int gok = (_gpanel != NULL);
                        if (gok) {
                            uint16_t *xt = malloc((size_t) 512 * (size_t) n_in * 2);
                            float *oc = malloc((size_t) 512 * (size_t) n_out * 4);
                            if (!xt || !oc) gok = 0;
                            for (int g = 0; gok && nt - g >= 256; ) {
                                const int nn = (nt - g >= 512) ? 256 : (nt - g);
                                for (int t = 0; t < nn; ++t)
                                    for (int k = 0; k < n_in; ++k)
                                        xt[(size_t) k * nn + t] = in2_f32_to_f16(X[((size_t) (g + t)) * n_in + k]);
                                if (!wubu_vk_gemm_f16(_gpanel, xt, n_out, n_in, nn, oc)) { gok = 0; break; }
                                memcpy(Y + (size_t) g * n_out, oc, (size_t) nn * (size_t) n_out * 4);
                                nt_gemm_upto = g + nn;
                                g += nn;
                            }
                            free(xt); free(oc);
                        }
                        pthread_mutex_unlock(&_gemm_mtx);
                        if (!gok) nt_gemm_upto = 0;   /* tail path recomputes everything identically */
                        else if (getenv("IN2_GEMM_DBG")) fprintf(stderr, "GEMM ty8 nt=%d upto=%d n_out=%d n_in=%d\n", nt, nt_gemm_upto, n_out, n_in);
                    }
                    if (nt_gemm_upto == nt && nt > 0) { free(slab8); return WUBU_INKLING2_OK; }
                    if (in2_stream_prefill(8, src, n_out, n_in, X + (size_t) nt_gemm_upto * n_in, nt - nt_gemm_upto, Y + (size_t) nt_gemm_upto * n_out)) { free(slab8); return WUBU_INKLING2_OK; }
                    /* ROWS8: the same owner the experts moved to. wubu_iq_rows(8) is rows_q8_0 -- the integer maddubs
                     * kernel over a q8_0 activation, 32 values per instruction -- where the loop below calls
                     * in2_dot_q8_0_f32 once per row and rebuilds f32 values from the block. Tested opt-in first
                     * because the row loop, once parallelised, is already 7.4 tok/s. */
                    if (getenv("IN2_NO_ROWS8") == NULL && (n_in % 32) == 0 && !in2_gpu_nt_on()) {
                        /* !IN2_GPU_NT is load-bearing: this block returns WUBU_INKLING2_OK at its end, so with the
                         * maddubs path enabled the ty8 nt-aware GPU branch 40 lines below is unreachable — measured
                         * 17.4 s vs 18.0 s for a 255-token prefill with and without the switch, i.e. noise, because
                         * the switch never ran. A GPU switch must be able to override the CPU owner it is competing
                         * with, or its number is a measurement of the CPU. */
                        const int nab = (int) (n_in / 32);
                        /* IN2_R8: where the 60 us that is NOT the kernel goes. At 1 thread this call is 295 us and
                         * at 8 threads 97 us -- 3.0x, not 8x -- so something around the kernel is serial. Time the
                         * allocation, the activation quantise and the parallel region separately. */
                        const double _t0 = getenv("IN2_R8") ? in2_now() : 0.0;
                        in2_q8_0_blk *aq = (in2_q8_0_blk *) malloc((size_t) nab * sizeof(in2_q8_0_blk));
                        if (aq) {
                            const double _t1 = getenv("IN2_R8") ? in2_now() : 0.0;
                            const int nth = omp_in_parallel() ? 1 : wubu_in2_threads();
                            for (int i = 0; i < nt; ++i) {
                                in2_q8_0_quantise(X + (size_t) i * n_in, nab, aq);
                                if (getenv("IN2_R8")) { static double tq; static long nq;
                                    tq += in2_now() - _t1; ++nq;
                                    if (nq % 4000 == 0) fprintf(stderr, "R8quant %ld calls %.1f us/call\n", nq, tq * 1e6 / (double) nq); }
                                const void *ap[1]; float *op[1];
                                ap[0] = aq; op[0] = Y + (size_t) i * n_out;
                                /* wubu_iq_rows has no internal threading -- it fills rows [r0,r1). Called once for
                                 * the whole tensor it is single-threaded, which is why the first version of this
                                 * block measured 4.92 tok/s against 7.34 for the parallel f32 loop. Split the ROW
                                 * RANGE across the pool instead and it gets both: the maddubs kernel and 8 threads. */
                                const double _t2 = getenv("IN2_R8") ? in2_now() : 0.0;
                                /* Chunk count: the bench does this same 1024-row call in 53 us where the engine takes
                                 * 80, and the bench's difference is scheduling. Equal static chunks put every slow
                                 * row on one thread and make the region wait for it. IN2_R8CH splits finer and
                                 * dynamically; both are tested rather than assumed. */
                                const int nch = getenv("IN2_R8CH") ? (nth * atoi(getenv("IN2_R8CH"))) : nth;
                                #pragma omp parallel for schedule(dynamic,1) if(nth > 1)
                                for (int c = 0; c < nch; ++c) {
                                    const int r0 = (int) ((long long) n_out * c / nch);
                                    const int r1 = (int) ((long long) n_out * (c + 1) / nch);
                                    if (r1 > r0) {
                                        in2_stinky_die("in2_lane:wubu_iq_rows", (8));
                                        wubu_iq_rows(8, (const void *) src, (size_t) rb8, (int) n_in, ap, 1, op, r0, r1);
                                    }
                                }
                                if (getenv("IN2_R8")) { const double _t3 = in2_now();
                                    static double tk, tt, tm; static long nk;
                                    tk += _t3 - _t2; tt += _t3 - _t0; tm += _t1 - _t0; ++nk;
                                    if (nk % 4000 == 0)
                                        fprintf(stderr, "R8 n=%ld mall=%.1f quant=%.1f region=%.1f total=%.1f us/call (n_out=%d nth=%d)\n",
                                                nk, tm * 1e6 / nk, 0.0, tk * 1e6 / nk, tt * 1e6 / nk, n_out, nth); }
                            }
                            free(aq); free(slab8);
                            return WUBU_INKLING2_OK;
                        }
                    }
                    /* ty8 nt-aware: 85 tensors, the largest residue in this dispatcher, and the per-token loop was
                     * streaming each weight once per token. Same block, float activations, so no new activation
                     * format is needed. */
                    if (in2_gpu_nt_on() && g_q_fn[9]) {
                        typedef int (*q8nt_sig)(long long, const void *, unsigned long long,
                                                const float *, int, int, float *, int);
                        const double _q0 = (g_ph_on == 1 && omp_get_thread_num() == 0) ? omp_get_wtime() : 0.0;
                        int all = 1;
                        /* Chunk at the lane's weight-stationary tile width. NOTE the original comment here claimed
                         * "~4 ms of round trip" per dispatch and that it "WAS the whole prefill time" -- that figure was
                         * inferred, and a fitted measurement (tools/vk_dispatch_probe.c, when idle) puts the marginal
                         * dispatch at 23.4 us: 4620 dispatches = 0.11 s, not the prefill. Do not size chunks from the old
                         * number; a per-call figure also folds in any upload, which is why an unresident tensor looks
                         * milliseconds while a resident one is tens of microseconds. */
                        for (int g = nt_gemm_upto; g < nt && all; g += 8) {
                            const int nn = (nt - g < 8) ? (nt - g) : 8;
                            const int rc = ((q8nt_sig)g_q_fn[9])((long long)sh.file_offset, src,
                                                                 (unsigned long long)rb8 * (unsigned long long)n_out,
                                                                 X + (size_t)g * n_in, nn, n_in,
                                                                 Y + (size_t)g * n_out, n_out);
                            if (rc != 0) {
                                all = 0;
                                if (getenv("IN2_Q8NT_DBG")) fprintf(stderr, "Q8NT rc=%d nn=%d n_in=%d n_out=%d\n", rc, nn, n_in, n_out);
                            }
                        }
                        if (_q0 > 0.0 && all) {
                            #pragma omp atomic
                            g_ph[3] += omp_get_wtime() - _q0;
                            #pragma omp atomic
                            g_ph_qcalls++;
                        }
                        if (all) { free(slab8); return WUBU_INKLING2_OK; }
                    }
                    /* PARALLEL OVER ROWS, and this is the whole win. The loop had no omp pragma: it was written for
                     * prefill, where the outer `i` over tokens supplied the parallelism, so decode (nt=1) ran every
                     * Q8_0 tensor -- the q, kv and gate_wo phases, ~300 MB of weights per token -- on ONE thread
                     * while seven sat idle. Each j writes only Y[j]; the row split is exact.
                     * MEASURED: removing the pragma takes the engine from 7.37 to 4.08 tok/s. An earlier reading of
                     * "no change" (5.75 vs 5.76) was taken when this block was opt-in and ty8 fell through to a
                     * different branch, so the pragma was not on the path being measured at all. */
                    for (int i = 0; i < nt; ++i) {
                        /* REGISTER BLOCKING over output rows. Four rows share one pass over the activation, and each
                         * row's block scale is applied once per 32-weight block instead of once per 8 elements -- the
                         * same mathematics with 4x fewer activation loads and 8x fewer scale multiplies. Gated so it
                         * is raced against the row-at-a-time form on this same binary (IN2_Q8R4=1). */
                        if (getenv("IN2_Q8R4") && n_out >= 4) {
                            const int n4 = n_out & ~3;   /* OpenMP needs a canonical bound; the 0-3 row tail runs after */
                            #pragma omp parallel for schedule(static) if(!omp_in_parallel() && n_out >= 64)
                            for (int jb = 0; jb < n4; jb += 4)
                                wubu_q8_f32_dot4(src + (size_t)jb * (size_t)rb8, (size_t)rb8,
                                                 X + (size_t)i * n_in, n_in,
                                                 Y + (size_t)i * (size_t)n_out + (size_t)jb);
                            for (int j = n_out & ~3; j < n_out; ++j)
                                Y[(size_t)i * (size_t)n_out + (size_t)j] =
                                    wubu_q8_f32_dot_tail(src + (size_t)j * (size_t)rb8, X + (size_t)i * n_in, n_in);
                        } else {
                        #pragma omp parallel for schedule(static) if(!omp_in_parallel() && n_out >= 64)
                        for (int j = 0; j < n_out; ++j)
                            Y[(size_t)i * (size_t)n_out + (size_t)j] =
                                in2_dot_q8_0_f32(src + (size_t)j * (size_t)rb8, X + (size_t)i * n_in, n_in);
                        }
                    }
                    free(slab8);
                    return WUBU_INKLING2_OK;
                }
                free(slab8);
            }
        }
    }
    /* Q4_K (type 12): 6.82% of the forward, previously decompressed to floats. UNSIGNED nibbles with per-half scale
     * and min (value = d1*q - m1, not q-8); scale follows nibble order, x window follows byte half. */
    if (ty == 12 && (n_in % in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */) == 0 && n_out > 0 && getenv("IN2_NO_Q4K_FUSED") == NULL) {
        const int64_t rb12 = gguf_raw_size(12, n_in);
        if (rb12 > 0) {
            unsigned char *slab12 = (unsigned char *)malloc((size_t)rb12 * (size_t)n_out);
            if (slab12) {
                wubu_in2_tensor_t sh = *t;
                const unsigned char *msrc = wubu_inkling2_map_ptr(ctx, &sh);
                if (msrc || wubu_inkling2_read(ctx, &sh, slab12, rb12 * n_out) == WUBU_INKLING2_OK) {
                    const unsigned char *src = msrc ? msrc : slab12;
                    if (getenv("IN2_Q4KCHECK")) {
                        static int done12;
                        if (!done12) {
                            done12 = 1;
                            float *row = (float *)malloc((size_t)n_in * sizeof(float));
                            float *xx  = (float *)malloc((size_t)n_in * sizeof(float));
                            if (row && xx) {
                                for (int i = 0; i < n_in; ++i) xx[i] = sinf((float)i * 0.01f);
                                double worst = 0.0;
                                for (int o = 0; o < 8 && o < n_out; ++o) {
                                    dequantize_q4_K_row(src + (size_t)o * (size_t)rb12, row, n_in);
                                    const double ref = in2_dot_f32_avx2(row, xx, n_in);
                                    const double got = in2_dot_q4k_f32(src + (size_t)o * (size_t)rb12, xx, n_in);
                                    const double rel = fabs(got - ref) / (fabs(ref) > 1e-9 ? fabs(ref) : 1.0);
                                    if (rel > worst) worst = rel;
                                }
                                fprintf(stderr, "Q4KCHECK rows=8 rel_max=%.3e n_out=%d\n", worst, n_out);
                                free(row); free(xx);
                            }
                        }
                    }
                    /* Q4_K on the lane. ty12 is 14 dense attention tensors -- the biggest type the lane did not serve
                     * (0.065 s of 1.100 s). 156 tensors 1:1 before this went in, and the counter proves the branch
                     * runs rather than silently falling through as the ty22 hook did for two builds. */
                    if (in2_gpu_nt_on() && g_q_fn[6]) {
                        /* Chunked nt form, mirroring the ty14 block below: one batched submission per 8 tokens
                         * instead of one dispatch per token. (The old per-token loop also used a 7-arg signature
                         * that never matched the adapt -- g_q_fn[6] was unbound, so none of this ever ran.) */
                        typedef int (*q4knt_sig)(long long, const void *, unsigned long long,
                                               const float *, int, int, float *, int);
                        int all = 1;
                        const double _q0 = (g_ph_on == 1 && omp_get_thread_num() == 0) ? omp_get_wtime() : 0.0;
                        for (int g = 0; g < nt && all; g += 8) {
                            const int nn = (nt - g < 8) ? (nt - g) : 8;
                            const int rc = ((q4knt_sig)g_q_fn[6])((long long)sh.file_offset, src,
                                                                (unsigned long long)rb12 * (unsigned long long)n_out,
                                                                X + (size_t)g * n_in, nn, n_in,
                                                                Y + (size_t)g * n_out, n_out);
                            if (rc != 0) {
                                all = 0;
                                if (getenv("IN2_Q4K_DBG")) fprintf(stderr, "Q4K rc=%d nn=%d n_in=%d n_out=%d\n", rc, nn, n_in, n_out);
                            }
                        }
                        if (_q0 > 0.0 && all) {
                            #pragma omp atomic
                            g_ph[3] += omp_get_wtime() - _q0;
                            #pragma omp atomic
                            g_ph_qcalls++;
                        }
                        if (all) { free(slab12); return WUBU_INKLING2_OK; }
                    }
                    if (in2_stream_prefill(12, src, n_out, n_in, X, nt, Y)) { free(slab12); return WUBU_INKLING2_OK; }
                    if (nt == 1) in2_stinky_die("in2_lane:q4k_cpu_gemv", 12); /* nt>1 prefill exemption (lane staging race) */
                    in2_gemv_rows(nt, n_in, n_out, rb12, src, X, Y, in2_dot_q4k_f32, 12);
                    free(slab12);
                    return WUBU_INKLING2_OK;
                }
                free(slab12);
            }
        }
    }
    /* Q6_K (type 14): 0.248 G elements per token over 26 ATTENTION tensors, so it belongs on THIS dispatcher (the
     * first wiring went into in2_matvec_quant and the check printed nothing -- the attention types never go there).
     * Vectorises only because is = l/16 is constant across each 16-lane half. */
    /* IQ3_XXS (type 18), 5.68% of gprof over 9216 calls. Wired here because TYSEEN proved type 18 arrives at this
     * dispatcher; two earlier placements printed nothing. The kernel reproduces in2_dot_f32_avx2's two-accumulator
     * partition, which is what the earlier one-accumulator versions could not match. */
    /* Q5_K (type 13): 16 tensors, 0.049 s, and the only dense type with no fused CPU dot at all -- it reached this
     * dispatcher through the generic rows driver, which is why the probe's reference had to be dequantise-then-dot. */
    if (ty == 13 && (n_in % in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */) == 0 && n_out > 0 && getenv("IN2_GPU_Q") && g_q_fn[7]) {
        typedef int (*q5k_sig)(long long, const void *, unsigned long long, const float *, int, float *, int);
        const int64_t rb13 = gguf_raw_size(13, n_in);
        if (rb13 > 0) {
            wubu_in2_tensor_t sh = *t;
            const unsigned char *src13 = wubu_inkling2_map_ptr(ctx, &sh);
            if (src13) {
                int all = 1;
                const double _q0 = (g_ph_on == 1 && omp_get_thread_num() == 0) ? omp_get_wtime() : 0.0;
                for (int i = 0; i < nt && all; ++i) {
                    const int rc = ((q5k_sig)g_q_fn[7])((long long)sh.file_offset, src13,
                                                        (unsigned long long)rb13 * (unsigned long long)n_out,
                                                        X + (size_t)i * n_in, n_in,
                                                        Y + (size_t)i * n_out, n_out);
                    if (rc != 0) {
                        all = 0;
                        if (getenv("IN2_Q5K_DBG")) fprintf(stderr, "Q5K rc=%d n_in=%d n_out=%d\n", rc, n_in, n_out);
                    }
                }
                if (_q0 > 0.0 && all) {
                    #pragma omp atomic
                    g_ph[3] += omp_get_wtime() - _q0;
                    #pragma omp atomic
                    g_ph_qcalls++;
                }
                if (all) return WUBU_INKLING2_OK;
            }
        }
    }
    if (ty == GGML_TYPE_IQ3_XXS && (n_in % in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */) == 0 && n_out > 0 && getenv("IN2_NO_I3KERN") == NULL) {
        const int64_t rb18 = gguf_raw_size(GGML_TYPE_IQ3_XXS, n_in);
        if (rb18 > 0) {
            unsigned char *slab18 = (unsigned char *)malloc((size_t)rb18 * (size_t)n_out);
            if (slab18) {
                wubu_in2_tensor_t sh = *t;
                const unsigned char *msrc = wubu_inkling2_map_ptr(ctx, &sh);
                if (msrc || wubu_inkling2_read(ctx, &sh, slab18, rb18 * n_out) == WUBU_INKLING2_OK) {
                    const unsigned char *src = msrc ? msrc : slab18;
                    if (getenv("IN2_I3CHECK")) {
                        static int done18;
                        if (!done18) {
                            done18 = 1;
                            float *row = (float *)malloc((size_t)n_in * sizeof(float));
                            float *xx  = (float *)malloc((size_t)n_in * sizeof(float));
                            if (row && xx) {
                                for (int i = 0; i < n_in; ++i) xx[i] = sinf((float)i * 0.01f);
                                double worst = 0.0, worst_ulp = 0.0;
                                for (int o = 0; o < 8 && o < n_out; ++o) {
                                    dequantize_iq3_xxs_row(src + (size_t)o * (size_t)rb18, row, n_in);
                                    const double ref = (double)in2_dot_f32_avx2(row, xx, n_in);
                                    const double got = in2_dot_iq3_xxs_f32(src + (size_t)o * (size_t)rb18, xx, n_in);
                                    const double rel = fabs(got - ref) / (fabs(ref) > 1e-9 ? fabs(ref) : 1.0);
                                    if (rel > worst) worst = rel;
                                    if (got != ref) worst_ulp += 1.0;
                                }
                                fprintf(stderr, "I3CHECK rows=8 rel=%.3e exact_rows=%.0f/8 n_out=%d\n", worst, 8.0 - worst_ulp, n_out);
                                free(row); free(xx);
                            }
                        }
                    }
                    /* GPU group lane (slot 8, generated iq3xxs kernel, parity-probed at 1.4e-8 vs this decoder):
                     * decode-position calls only -- prefill keeps the fused CPU dot (0.02 s of wall; per-position
                     * submissions would cost more than the kernel). Decline falls through to the CPU rows. */
                    if (getenv("IN2_NO_I3GPU") == NULL && in2_iq_supports(GGML_TYPE_IQ3_XXS)) {
                        /* nt==1 only (original guard): nt>1 group/union calls corrupt prefill nondeterministically
                         * (2026-12-09: loop, union, and lane-mutex variants all failed; mixed L.act_map/ctx staging
                         * in iq_begin_inner is the suspect). Prefill keeps the CPU dot below -- see GAP-REGISTER. */
                        const int idx0 = 0;
                        int i3ok = (nt == 1) && wubu_vk_iq_group(sh.file_offset, src, GGML_TYPE_IQ3_XXS, n_out, n_in, &idx0, 1, n_out, X, Y);
                        if (i3ok) {
                            free(slab18);
                            return WUBU_INKLING2_OK;
                        }
                    }
                    if (nt == 1) in2_stinky_die("in2_lane:iq3xxs_cpu_gemv", GGML_TYPE_IQ3_XXS); /* nt>1: documented prefill exemption (lane staging race) */
                    in2_gemv_rows(nt, n_in, n_out, rb18, src, X, Y, in2_dot_iq3_xxs_row, GGML_TYPE_IQ3_XXS);
                    free(slab18);
                    return WUBU_INKLING2_OK;
                }
                free(slab18);
            }
        }
    }
    if (ty == 14 && (n_in % in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */) == 0 && n_out > 0 && getenv("IN2_NO_Q6KERN") == NULL) {
        g_q14_pre += in2_now() - _impl0;
        const int64_t rb14 = gguf_raw_size(14, n_in);
        if (rb14 > 0) {
            /* The slab is the read-into fallback for a tensor the ctx cannot mmap. It used to be allocated
             * unconditionally, before anyone asked whether a map existed, and freed again at every exit: 5.8 MB
             * of mmap/munmap churn on every one of the 42 q calls a token, for a buffer src = msrc ? msrc : slab14
             * never reads when the map is present. Allocate it only on the path that reads into it. */
            unsigned char *slab14 = NULL;
            {
                wubu_in2_tensor_t sh = *t;
                const unsigned char *msrc;
                { const double _m0 = in2_now();
                  msrc = wubu_inkling2_map_ptr(ctx, &sh);
                  g_q14_map_sec += in2_now() - _m0; }
                { if (msrc) ++g_q14_hit; else ++g_q14_miss; }
                { ++g_q14_calls; g_q14_ntsum += nt; if (omp_in_parallel()) ++g_q14_nested;
                  g_q14_macs += (double) n_out * (double) n_in * (double) nt; }
                { static int said; if (!said && getenv("IN2_Q14ENV")) { said = 1;
                    fprintf(stderr, "Q14ENV in_par=%d maxthr=%d nthr=%d nt=%d n_in=%d n_out=%d rb=%lld map=%d\n",
                            omp_in_parallel(), omp_get_max_threads(), omp_get_num_threads(), nt,
                            n_in, n_out, (long long)rb14, msrc ? 1 : 0); } }
                if (!msrc) slab14 = (unsigned char *)malloc((size_t)rb14 * (size_t)n_out);
                if (msrc || (slab14 && wubu_inkling2_read(ctx, &sh, slab14, rb14 * n_out) == WUBU_INKLING2_OK)) {
                    const unsigned char *src = msrc ? msrc : slab14;
                    /* Q8_K route for Q6_K. The experts already run at 37.2 GMAC/s through _mm256_maddubs_epi16
                     * while this dense path runs at 8.7 GMAC/s through 128-bit SSE over f32, a 4.2x gap on the
                     * same machine. The AVX2 kernel for exactly this pair (q6_K_vec_dot, integer maddubs over an
                     * activation quantised once) already exists in quantized_dot_generic.c and is what the
                     * quantized_matmul dispatch maps Q6_K to; this branch never reached it. Same shape as the
                     * IQ2_S q8 route above, and the same trade: one activation quantisation per matvec instead of
                     * exact f32. Opt-in until the oracle says the precision is admissible. */
                    if (getenv("IN2_Q6K_Q8") != NULL && nt == 1 && (n_in % gguf_block_elems(GGML_TYPE_Q8_K)) == 0 && n_out > 0) {
                        void q6_K_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx,
                                          const void *vy, size_t by, int nrc);
                        const int nblk = (int) (n_in / in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */);
                        block_q8_K *q8k = (block_q8_K *) malloc(sizeof(block_q8_K) * (size_t) nblk);
                        if (q8k) {
                            ++g_q14_q8;
                            quantize_row_q8_K(X, q8k, n_in);
                            const long macs = (long) n_out * (long) n_in;
                            const int par = !omp_in_parallel() && macs >= in2_gemv_min_macs();
                            #pragma omp parallel for schedule(static) if(par)
                            for (int o = 0; o < n_out; ++o) {
                                float v = 0.0f;
                                q6_K_vec_dot((int) n_in, &v, 0, src + (size_t) o * (size_t) rb14, 0, q8k, 0, 1);
                                Y[o] = v;
                            }
                            free(q8k);
                            if (!msrc) free(slab14);
                            return WUBU_INKLING2_OK;
                        }
                    }
                    if (getenv("IN2_Q6CHECK")) {
                        static int done14;
                        if (!done14) {
                            done14 = 1;
                            float *row = (float *)malloc((size_t)n_in * sizeof(float));
                            float *xx  = (float *)malloc((size_t)n_in * sizeof(float));
                            if (row && xx) {
                                for (int i = 0; i < n_in; ++i) xx[i] = sinf((float)i * 0.01f);
                                double worst = 0.0;
                                for (int o = 0; o < 8 && o < n_out; ++o) {
                                    dequantize_q6_K_row(src + (size_t)o * (size_t)rb14, row, n_in);
                                    const double ref = in2_dot_f32_avx2(row, xx, n_in);
                                    const double got = in2_dot_q6k_f32(src + (size_t)o * (size_t)rb14, xx, n_in);
                                    const double rel = fabs(got - ref) / (fabs(ref) > 1e-9 ? fabs(ref) : 1.0);
                                    if (rel > worst) worst = rel;
                                }
                                fprintf(stderr, "Q6CHECK rows=8 rel_max=%.3e n_out=%d\n", worst, n_out);
                                free(row); free(xx);
                            }
                        }
                    }
                    /* nt-aware lane: the per-token loop streams this tensor's weights once PER TOKEN. Reading them
                     * once for the whole batch is the only change in this session that moves the bytes rather than
                     * their shape, and at nt=5 it is 5x less weight traffic for the same arithmetic. */
                    if (in2_gpu_nt_on() && g_q_fn[8]) {
                        typedef int (*q6nt_sig)(long long, const void *, unsigned long long,
                                                const float *, int, int, float *, int);
                        const double _q0 = (g_ph_on == 1 && omp_get_thread_num() == 0) ? omp_get_wtime() : 0.0;
                        int all = 1;
                        /* Chunk at the lane's weight-stationary tile width. NOTE the original comment here claimed
                         * "~4 ms of round trip" per dispatch and that it "WAS the whole prefill time" -- that figure was
                         * inferred, and a fitted measurement (tools/vk_dispatch_probe.c, when idle) puts the marginal
                         * dispatch at 23.4 us: 4620 dispatches = 0.11 s, not the prefill. Do not size chunks from the old
                         * number; a per-call figure also folds in any upload, which is why an unresident tensor looks
                         * milliseconds while a resident one is tens of microseconds. */
                        for (int g = 0; g < nt && all; g += 8) {
                            const int nn = (nt - g < 8) ? (nt - g) : 8;
                            const int rc = ((q6nt_sig)g_q_fn[8])((long long)sh.file_offset, src,
                                                                 (unsigned long long)rb14 * (unsigned long long)n_out,
                                                                 X + (size_t)g * n_in, nn, n_in,
                                                                 Y + (size_t)g * n_out, n_out);
                            if (rc != 0) {
                                all = 0;
                                if (getenv("IN2_Q6NT_DBG")) fprintf(stderr, "Q6NT rc=%d nn=%d n_in=%d n_out=%d\n", rc, nn, n_in, n_out);
                            }
                        }
                        if (_q0 > 0.0 && all) {
                            #pragma omp atomic
                            g_ph[3] += omp_get_wtime() - _q0;
                            #pragma omp atomic
                            g_ph_qcalls++;
                        }
                        if (all) { free(slab14); return WUBU_INKLING2_OK; }
                    }
                    if (in2_stream_prefill(14, src, n_out, n_in, X, nt, Y)) { free(slab14); return WUBU_INKLING2_OK; }
                    { const double _t14 = in2_now();
                      /* Integer Q6_K path, OPT-IN ONLY: measured 11.01 tok/s against 11.48 for the f32 dot, so Q6_K is not
                       * limited by the float multiply and shipping this as default would be a regression. Kept because the
                       * kernel is correct and exact, and because the next person should not re-derive that it is no faster. */
                      if (!getenv("IN2_Q6K_Q8") || in2_gemv_q6k_q8(nt, n_in, n_out, rb14, src, X, Y) != 0)
                          { if (nt == 1) in2_stinky_die("in2_lane:q6k_cpu_gemv", 14); /* nt>1 prefill: documented exemption (lane staging race, GAP) */
                            in2_gemv_rows(nt, n_in, n_out, rb14, src, X, Y, in2_dot_q6k_f32, 14); }
                      g_q14_sec += in2_now() - _t14; }
                    free(slab14);
                    return WUBU_INKLING2_OK;
                }
                free(slab14);
            }
        }
    }
    /* Exact-by-construction dense path: read the slab once, dequantise each row once, dot with the f32 activation.
     *
     * The measurements made this the honest default. Every int8-activation branch on this dispatcher was measured
     * individually as "no effect" and yet they compound: with Q2_0 on the f32 kernel the layer-0 gap is 4.3e-04, and
     * making the whole function exact takes it to 1.3e-07. Rather than fuse ten types one at a time and hope the sum
     * lands near zero, the dense tier uses the float path that is already correct -- with the one optimisation the
     * exact lane lacked: ONE bulk read for the slab instead of one read per row.
     *
     * IN2_NT_KERNELS restores the int8 kernels for A/B. */
    if (t && t->info && n_out > 0 && nt > 0 && getenv("IN2_NT_KERNELS") == NULL) {
        const int be_nt = (ty == 8 || ty == 40 || ty == 42) ? 32 : in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */;
        const int64_t rb_nt = (ty >= 0 && (n_in % be_nt) == 0) ? gguf_raw_size(ty, n_in) : -1;
        if (rb_nt > 0) {
            unsigned char *slab = (unsigned char *)malloc((size_t)rb_nt * (size_t)n_out);
            if (slab) {
                wubu_in2_tensor_t sh = *t;
                const unsigned char *msrc = wubu_inkling2_map_ptr(ctx, &sh);
                if (msrc || wubu_inkling2_read(ctx, &sh, slab, rb_nt * n_out) == WUBU_INKLING2_OK) {
                    const unsigned char *src = msrc ? msrc : slab;
                    /* Thread-local row buffer: the loop is parallel and a shared buffer is a data race (which is
                     * exactly how the first version of this path produced mean|d| 3.5 instead of 1e-7). */
                    static _Thread_local float *g_ntrow;
                    static _Thread_local size_t g_ntrow_cap;
                    #pragma omp parallel for if(n_out > 64)
                    /* A work-based threshold (nt_work > 1<<20) was tried here and measured as a no-op: nt_impl 0.683 vs
                     * 0.694, wall 1.18 vs 1.20, parity identical. Removed rather than kept -- an unproven qualifier is
                     * dead code. The pragma itself is what the measurements do not yet explain: it exists, yet nt_impl
                     * scales 1.23x while in2_moe scales 4.85x on the same 8 threads. */
                    for (int j = 0; j < n_out; ++j) {
                        if (g_ntrow_cap < (size_t)n_in) {
                            free(g_ntrow);
                            g_ntrow = (float *)malloc((size_t)n_in * sizeof(float));
                            g_ntrow_cap = g_ntrow ? (size_t)n_in : 0;
                        }
                        float *r = g_ntrow;
                        if (!r) continue;
                        gguf_dequantize(src + (size_t)j * (size_t)rb_nt, ty, n_in, r);
                        for (int i = 0; i < nt; ++i)
                            Y[(size_t)i * (size_t)n_out + (size_t)j] =
                                in2_dot_f32_avx2(r, X + (size_t)i * n_in, n_in);
                    }
                    free(slab);
                    return WUBU_INKLING2_OK;
                }
            }
            free(slab);
        }
    }
    const int q8_0_act = (ty == 8 || ty == 40 || ty == 42);
    const int be = q8_0_act ? 32 : in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */;
    const int64_t rb = (ty >= 0 && (n_in % be) == 0) ? gguf_raw_size(ty, n_in) : -1;

    const int rb_ok = (ty >= 0 && (n_in % be) == 0);
    if (getenv("IN2_TRACE_NT"))
        fprintf(stderr, "NT ty=%d n_in=%d n_out=%d raw=%d supported=%d verified=%d -> %s\n",
                ty, n_in, n_out, rb_ok, wubu_iq_supported(ty), in2_ty_verified(ty),
                (in2_kernels_enabled() && rb_ok && wubu_iq_supported(ty) && in2_ty_verified(ty))
                    ? "kernel" : "FLOAT-FALLBACK");
    /* IN2_NT_EXACT_TY=<type>: force one type through the float fallback on THIS dispatcher, so each type's share of
     * the divergence can be measured where the attention tensors actually run. */
    int nt_exact_this = 0;
    { const char *e = getenv("IN2_NT_EXACT_TY");
      if (e && atoi(e) == ty) nt_exact_this = 1;
      if (getenv("IN2_NT_ALL_EXACT")) nt_exact_this = 1; }
    if (in2_kernels_enabled() && !nt_exact_this && rb > 0 && t && t->info &&
        wubu_iq_supported(ty) && in2_ty_verified(ty)) {
        const size_t ablk = q8_0_act ? sizeof(in2_q8_0_blk) : sizeof(in2_q8k_blk);
        const int nab = n_in / be;
        /* Reused across calls. A decode token makes ~1150 of these calls (48 visits x 8 experts x 3 matrices), and
         * each was a fresh malloc+free of ~1.5 MB - the allocation traffic cost more than the arithmetic. Grown
         * once to the largest matrix seen; the buffer is only ever read from the mapping into itself. */
        /* Thread-local: the MoE runs one expert per thread, and eight of them sharing this fallback buffer meant
         * concurrent reads/writes of the same bytes whenever the mapping was unavailable (or still being set up) -
         * which showed up as a greedy token flipping between runs, not as a crash. */
        static _Thread_local unsigned char *g_whole;
        static _Thread_local size_t g_whole_cap;
        const size_t need = (size_t)rb * (size_t)n_out;
        unsigned char *whole = g_whole;
        if (need > g_whole_cap) {
            unsigned char *nb = (unsigned char *)realloc(g_whole, need);
            if (nb) { g_whole = nb; g_whole_cap = need; whole = nb; }
            else whole = NULL;
        }
        void *act = malloc(ablk * (size_t)nab * (size_t)nt);
        if (getenv("IN2_PATH_TRACE")) {
            static unsigned char seen[IN2_TYPE_SLOTS][2];
            const int big = (n_out == 3072) ? 1 : 0;
            if (ty >= 0 && ty < IN2_TYPE_SLOTS && !seen[ty][big]) {
                seen[ty][big] = 1;
                fprintf(stderr, "NT-PATH ty=%d n_in=%d n_out=%d nt=%d -> KERNEL path (this is the branch that runs)\n",
                        ty, n_in, n_out, nt);
            }
        }
        const unsigned char *mapped = wubu_inkling2_map_ptr(ctx, t);
        if (act && (mapped || whole)) {
            const double _r0 = in2_now();
            const int have = mapped ? 1 : (wubu_inkling2_read(ctx, t, whole, rb * n_out) == WUBU_INKLING2_OK);
            in2_nt_read_sec += in2_now() - _r0;
            in2_nt_calls++; if (!mapped) in2_nt_unmapped++;
            if (have) {
                const unsigned char *base = mapped ? mapped : whole;
                const double _a0 = in2_now();
                for (int i = 0; i < nt; ++i) {
                    const float *x = X + (size_t)i * n_in;
                    void *a = (unsigned char *)act + ablk * (size_t)nab * (size_t)i;
                    if (q8_0_act) in2_q8_0_quantise(x, nab, (in2_q8_0_blk *)a);
                    else          in2_q8k_quantise(x, nab, (in2_q8k_blk *)a);
                }
                in2_nt_act_sec += in2_now() - _a0;
                int done = 1;
                for (int g = 0; g < nt && done; g += 8) {
                    const int nn = (nt - g < 8) ? (nt - g) : 8;
                    const void *ap[8];
                    float *op[8];
                    for (int i = 0; i < nn; ++i) {
                        ap[i] = (unsigned char *)act + ablk * (size_t)nab * (size_t)(g + i);
                        op[i] = Y + (size_t)(g + i) * n_out;
                    }
                    const double _k0 = in2_now();
                    /* LP-22: the resident tier gets first refusal. Same weights, different address space - the card
                     * receives the quantised activation (2.4 KB at n_in=2304 for q8_0) instead of the matrix (5.6 MB),
                     * which is where a decode step actually spends its time. Only nn==1 is taken because the resident
                     * entry runs the single-token kernel; a prefill batch falls through to the CPU kernels unchanged.
                     * Experts are excluded by name: 48x128 slabs is far more than the resident tier can hold. */
                    int gpu_took = 0;
                    if (nn == 1 && getenv("IN2_GPU_DENSE") && t && t->info && t->info->name[0] &&
                        (strstr(t->info->name, "exps") == NULL || getenv("IN2_GPU_EXPS"))) {
                        in2_gpu_init();
                        const int g_rc2 = (in2_gpu_state == 1)
                            ? in2_gpu_resident(ty, base, (size_t) rb * (size_t) n_out, ap[0],
                                               (int) (ablk * (size_t) nab), op[0], n_in, n_out, (int64_t) rb)
                            : -99;
                        if (g_rc2 != 0 && getenv("IN2_GPU_TRACE")) {
                            static int w2[IN2_TYPE_SLOTS];
                            if (ty >= 0 && ty < IN2_TYPE_SLOTS && !w2[ty]) {
                                w2[ty] = 1;
                                fprintf(stderr, "NT-GPU refused ty=%d rc=%d actb=%d wb=%zu (%s)\n",
                                        ty, g_rc2, (int) (ablk * (size_t) nab), (size_t) rb * (size_t) n_out,
                                        t->info->name);
                            }
                        }
                        if (g_rc2 == 0 && getenv("IN2_GPU_TRACE")) {
                            static int ok2[IN2_TYPE_SLOTS];
                            if (ty >= 0 && ty < IN2_TYPE_SLOTS && !ok2[ty]) {
                                ok2[ty] = 1;
                                fprintf(stderr, "NT-GPU ok ty=%d (%s)\n", ty, t->info->name);
                            }
                        }
                        if (g_rc2 == 0) {
                            gpu_took = 1;
                            if (in2_gpu_calls++ == 0)
                                fprintf(stderr, "GPU tier: engaged (%s)\n", t->info->name);
                        }
                    }
                    if (!gpu_took) {
                        if (!in2_rows_parallel(ty, base, (size_t)rb, n_in, ap, nn, op, n_out)) {
                            in2_stinky_die("in2_lane:wubu_iq_rows", (ty));
                            wubu_iq_rows(ty, base, (size_t)rb, n_in, ap, nn, op, 0, n_out);
                        }
                    }
                    if (ty >= 0 && ty < IN2_TYPE_SLOTS) {
                        in2_ty_macs[ty] += (double)nn * (double)n_out * (double)n_in;
                    }
                }
                free(act);
                return WUBU_INKLING2_OK;
            }
        }
        free(act);
    }

    /* Exact fallback: materialise once, dot per position. */
    /* Which tensors actually land here? Every one of them costs nt*n_out*n_in floats of CPU dequantisation, and the
     * fused row path directly above (in2_rows_parallel / wubu_iq_rows) exists to avoid exactly that. Name them. */
    if (getenv("IN2_DQTRACE"))
        fprintf(stderr, "DQFALLBACK ty=%d n_in=%d n_out=%d nt=%d bytes=%.1fMB\n",
                ty, n_in, n_out, nt, (double) nt * n_out * n_in * 4.0 / 1048576.0);
    float *W = in2_tensor_to_f32(ctx, t, NULL);
    if (!W) return WUBU_INKLING2_ERR_IO;
    for (int i = 0; i < nt; ++i) {
        in2_matvec(W, X + (size_t)i * n_in, n_in, n_out, Y + (size_t)i * n_out);
        /* The inputs are proven finite (IN2_DQNAN finds nothing) and the tiny model computes correctly, so a NaN
         * here means the CALL is wrong rather than the data: a dimension mismatch reads past the row buffer and
         * returns garbage that is finite in, non-finite out. Name the call that does it. */
        if (getenv("IN2_MVNAN")) {
            int64_t bad = 0, first = -1;
            for (int o = 0; o < n_out; ++o) { const float v = Y[(size_t)i * n_out + o]; if (!isfinite(v)) { if (first < 0) first = o; ++bad; } }
            if (bad) fprintf(stderr, "MVNAN %-40s type=%d n_in=%d n_out=%d tok=%d bad=%lld first=%lld\n",
                             t->info->name ? t->info->name : "?", t->info->ggml_type, n_in, n_out, i,
                             (long long)bad, (long long)first);
        }
    }
    free(W);
    return WUBU_INKLING2_OK;
}

/* Timed wrapper so EVERY return path is measured: the f16-lane early return, the kernel-branch success and the float
 * tail all go through here. in2_ent_sec[0] is therefore the whole nt entry cost, and the read counter inside is a
 * subset of it - the difference is kernel + dispatch + buffer setup. */
/* The card is the default. Measured warm at 128 tokens: 9.02/9.15 tok/s with the dense lane and the expert lane on,
 * against 7.75/7.86 on the CPU, and for Q8_0 the card is also the more faithful side (it matches in2_dot_q8_0_f32 to
 * 4.8e-07, tools/iq2_gpu_ab.c, while the CPU path runs rows_q8_0 on an int8 activation). IN2_NO_GPU=1 is the single
 * opt-out; a machine without the module simply falls through the gates as before. */
static void in2_gpu_defaults(void)
{
    if (getenv("IN2_NO_GPU")) return;
    if (!getenv("IN2_GPU_Q"))   setenv("IN2_GPU_Q", "1", 1);
    if (!getenv("IN2_VK_EXPS")) setenv("IN2_VK_EXPS", "1", 1);
}

/* in2_nt_calls: definition stays in the forward (seam extern) -- dup copy removed (leaf 8). */
int in2_matvec_nt(gguf_ctx *ctx, const wubu_in2_tensor_t *t,
                  const float *X, int nt, int n_in, int n_out, float *Y)
{
    /* K-QUANT PROJECTIONS ON THE CARD. This is the entry the attention projections actually call
     * (fwd.c:5086 L->wq, 5102 L->wq, 5158 L->wk, 5159 L->wv); hooks in in2_matvec_quant_impl, in2_matvec_quant and
     * in2_matvec_nt_impl each counted 0 lane calls, and a type census at the impl saw only ty 23/40/42. The lane serves
     * Q4_K/Q5_K/Q6_K through the affine int8 repack (src/wubu_k_repack.c, parity 4.0e-7/2.0e-6/1.8e-7). */
    if (t && t->info && (t->info->ggml_type == 12 || t->info->ggml_type == 13 || t->info->ggml_type == 14) &&
        nt == 1 && n_out > 0 && n_in > 0 && (n_in % in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */) == 0 && wubu_vk_matvec) {
        static int vk_k = -1;
        if (vk_k < 0) { const char *ev = getenv("IN2_K_GPU"); vk_k = ev ? (atoi(ev) != 0) : 0; }
        if (vk_k) {
            const int tky = (int) t->info->ggml_type;
            const long long rbK = gguf_raw_size(tky, n_in);
            /* NOT mapped (map_ptr returns NULL here -- the engine reads), so read once per tensor id and keep it. The
             * lane uploads once too, so after the first token these are pure dispatches. Same shape as llama.cpp,
             * where weights reach device memory at load and are never re-read. */
            static struct { int64_t id; uint8_t *buf; size_t bytes; } kslab[96];
            static int kslab_n;
            const unsigned char *mk = wubu_inkling2_map_ptr(ctx, t);
            if (!mk && rbK > 0) {
                const size_t want = (size_t) rbK * (size_t) n_out;
                int slot = -1;
                for (int q = 0; q < kslab_n; ++q) if (kslab[q].id == (int64_t) t->file_offset) { slot = q; break; }
                if (slot < 0 && kslab_n < (int) (sizeof(kslab) / sizeof(kslab[0]))) {
                    slot = kslab_n++;
                    kslab[slot].id = (int64_t) t->file_offset;
                    kslab[slot].buf = (uint8_t *) malloc(want);
                    kslab[slot].bytes = kslab[slot].buf ? want : 0;
                    if (kslab[slot].buf &&
                        wubu_inkling2_read(ctx, t, kslab[slot].buf, (long) want) != WUBU_INKLING2_OK) {
                        free(kslab[slot].buf); kslab[slot].buf = NULL; kslab[slot].bytes = 0;
                    }
                }
                if (slot >= 0 && kslab[slot].buf && kslab[slot].bytes == want) mk = kslab[slot].buf;
            }
            if (mk && rbK > 0 && wubu_vk_matvec((long long) t->file_offset, mk, tky, n_out, n_in, X, Y)) {
                /* DISPATCHED-row parity: the repack matches the CPU dot to 1e-7 (IN2_KPARITY), so if the card's own
                 * output does not, the fault is in the kernel/dispatch and not the layout. One shot per type. */
                if (getenv("IN2_KPARITY")) {
                    static int pseen[IN2_TYPE_SLOTS];
                    if (!pseen[tky & 255]) {
                        pseen[tky & 255] = 1;
                        static float ref[8];
                        const int nrow = n_out < 8 ? n_out : 8;
                        if (in2_matvec_quant_impl(ctx, t, 0, X, nrow, n_in, ref) == WUBU_INKLING2_OK) {
                            double worst = 0.0; int worstr = 0;
                            for (int r = 0; r < nrow; ++r) {
                                const double rel = fabs((double) Y[r] - (double) ref[r]) / (fabs((double) ref[r]) + 1e-9);
                                if (rel > worst) { worst = rel; worstr = r; }
                            }
                            fprintf(stderr, "KDISP ty=%d n_in=%d rows=%d worst_rel=%.3e at row %d\n", tky, n_in, nrow, worst, worstr);
                        }
                    }
                }
                return WUBU_INKLING2_OK;
            }
        }
    }
    if (getenv("IN2_NESTCHK")) {
        /* A projection called from OUTSIDE a parallel region pays a team creation; one called INSIDE is nested and
         * libgomp runs it on the encountering thread. The split decides whether the fix is "one team per layer" or
         * nothing at all -- so count it rather than assume it from a comment. */
        static long c_in, c_out, n;
        if (omp_in_parallel()) ++c_in; else { if (c_out < 10) fprintf(stderr, "NESTCHK outside #%ld n_in=%d n_out=%d nt=%d\n", c_out, n_in, n_out, nt); ++c_out; } ++n;
        if ((n % 2000) == 0) fprintf(stderr, "NESTCHK calls=%ld in_parallel=%ld outside=%ld n_out=%d\n", n, c_in, c_out, n_out);
    }
    const double _t0 = in2_now();
    /* Every thread, not thread 0: the expert loop runs in parallel, so a thread-0-only timer reported one eighth of
     * the per-type cost and made a 192-call type look cheap. */
    const double _tw0 = (g_ph_on == 1) ? omp_get_wtime() : 0.0;
    {   static int _gd; if (!_gd) { _gd = 1; in2_gpu_defaults(); } }
    ++in2_nt_calls;
    /* NTLOG: one line per dense projection, with the weight's file offset so a single token's reads can be grouped by
     * tensor. Dividing a byte total by a weight footprint is how I got 2.99x and could not say where it came from. */
    const double _nt0 = in2_now();
    const int rc = in2_matvec_nt_impl(ctx, t, X, nt, n_in, n_out, Y);
    /* IN2_NTLOG_SKIP=N: stay silent for the first N projections. A first-token log is dominated by one-time VRAM uploads
     * (the same table read 187 ms of dense time on a first token where the whole token is 110 ms), which is how a
     * measurement of steady-state call cost turned into a measurement of cudaMemcpy. */
    const char *ntskip = getenv("IN2_NTLOG_SKIP");
    if (getenv("IN2_NTLOG") && (!ntskip || in2_nt_calls > atol(ntskip)))
        fprintf(stderr, "NTLOG off=%lld ty=%d n_in=%d n_out=%d nt=%d us=%.1f\n", (long long) t->file_offset,
                t->info ? (int) t->info->ggml_type : -1, n_in, n_out, nt, (in2_now() - _nt0) * 1e6);
    if (_tw0 > 0.0) {
        const int ty = (t && t->info && t->info->ggml_type >= 0 && t->info->ggml_type < 64) ? (int)t->info->ggml_type : 63;
        #pragma omp atomic
        g_ph_ty[ty] += omp_get_wtime() - _tw0;
        #pragma omp atomic
        g_ph_tyn[ty]++;
    }
    /* IN2_DUMP_LOGITS: the LM head arrives as ~25 row chunks of (n_in=2304, n_out=8192). Until now this flag was
     * documented but existed in NO source line, so the logits vector was unobservable and every statement about the
     * decode failure was unbounded guesswork. Per chunk: max, its index, min and first -- enough to distinguish
     * "flat because every chunk is zero" from "flat because the accumulator never ran". */
    if (getenv("IN2_DUMP_LOGITS") && rc == WUBU_INKLING2_OK && Y && n_in == 2304 && n_out == 8192) {
        for (int64_t r = 0; r < (int64_t)nt; ++r) {
            const float *y = Y + r * n_out;
            int am = 0; float mx = y[0], mn = y[0]; int64_t nz = 0;
            for (int64_t i = 0; i < n_out; ++i) {
                if (y[i] > mx) { mx = y[i]; am = (int)i; }
                if (y[i] < mn) mn = y[i];
                if (y[i] != 0.0f || in2_nonfinite(y[i])) ++nz;
            }
            fprintf(stderr, "LOGITCHUNK row=%lld n_out=%d nonzero=%lld max=%g@%d min=%g first=%g\n",
                    (long long)r, n_out, (long long)nz, mx, am, mn, y[0]);
        }
    }

    /* At the dispatcher, so EVERY lane is covered: borrow, kernel, GPU and float fallback. MVNAN only saw the
     * fallback and DQNAN only saw materialised buffers, which is how a NaN in wrel survived both. */
    if (getenv("IN2_NTMAN") && rc == WUBU_INKLING2_OK && Y) {
        int64_t bad = 0, first = -1;
        for (int64_t i = 0; i < (int64_t)nt * n_out; ++i)
            if (!isfinite(Y[i])) { if (first < 0) first = i; ++bad; }
        if (bad) fprintf(stderr, "NTMAN %-40s type=%d nt=%d n_in=%d n_out=%d bad=%lld first=%lld\n",
                         (t && t->info && t->info->name) ? t->info->name : "?",
                         (t && t->info) ? t->info->ggml_type : -1, nt, n_in, n_out,
                         (long long)bad, (long long)first);
    }
    const double _dt = in2_now() - _t0;
    /* LM head: the vocab matvec arrives in ~25 fixed row chunks per token. Timed here, at the wrapper, so the number
     * covers the whole call rather than one lane inside it. */
    if (n_in == 2304 && n_out == 8192) { g_head_calls++; g_head_sec += _dt; }
    in2_ent_sec[0] += _dt;
    in2_ent_calls[0]++;
    in2_shp_add(n_in, n_out, (t && t->info) ? t->info->ggml_type : -1, _dt);
    in2_cs_add2(0, t, n_in, n_out, _dt);
    return rc;
}

int in2_matvec_quant_mt(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t elem_off,
                        const float *x, int n_out, int n_in, float *y)
{
    IN2_PH_SCOPE(_ph, 0);
    in2_tot_add(n_in, n_out);
    in2_tot_done();
    if (in2_try_f16(t, elem_off, x, n_out, n_in, y)) return WUBU_INKLING2_OK;
    /* THE HEAD ON THE CARD, BEFORE THE THREAD SPLIT. The head is ONE call of 201024 rows that the row-split below
     * cuts into ~25 chunks, one per thread -- 25 syncs and 25 weight walks for work the card does in a single
     * dispatch. Measured on this shape: 2.384 ms at 218.6 GB/s on the card against 9.23 ms on the CPU, and the card
     * only reaches that bandwidth at this size (5.6 MB dispatches stall at 57 GB/s on launch overhead).
     * Restricted to elem_off == 0 so the residency key is the tensor's own file offset, not a sub-range. */
    if (wubu_vk_matvec && elem_off == 0 && getenv("IN2_VK") && getenv("IN2_VK_HEAD") && t && t->info &&
        (n_in % in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */) == 0 && n_out > 0 && n_out <= VK_LANE_MAX_ROWS) {
        const int ty = t->info->ggml_type;
        if (ty == 23 || ty == 8) {
            const unsigned char *msrc = wubu_inkling2_map_ptr(ctx, t);
            if (msrc && wubu_vk_matvec((long long) t->file_offset, msrc, ty, n_out, n_in, x, y))
                return WUBU_INKLING2_OK;
        }
    }
    int nt = 0;
#ifdef _OPENMP
    nt = wubu_in2_threads();
#endif
    if (getenv("IN2_THREADS")) nt = atoi(getenv("IN2_THREADS"));
    if (nt <= 1 || n_out < 2 * nt) return in2_matvec_quant_impl(ctx, t, elem_off, x, n_out, n_in, y);

    int chunk = (n_out + nt - 1) / nt;
    chunk = (chunk + 15) & ~15;              /* keep chunks on 16-row boundaries for the row kernels */
    if (chunk < 16) chunk = 16;
    int bad = 0;
#ifdef _OPENMP
    #pragma omp parallel for num_threads(nt) schedule(static) reduction(|:bad)
#endif
    for (int r = 0; r < n_out; r += chunk) {
        const int n = (r + chunk <= n_out) ? chunk : (n_out - r);
        if (in2_matvec_quant_impl(ctx, t, elem_off + (int64_t)r * n_in, x, n, n_in, y + r) != WUBU_INKLING2_OK) bad = 1;
    }
    return bad ? WUBU_INKLING2_ERR_IO : WUBU_INKLING2_OK;
}

/* Batched quantised matvec with a slice offset: out[t][r] = W[off + r] . a[t].
 *
 * in2_matvec_nt does the batching but has no element offset, and in2_matvec_quant has the offset but computes one
 * position. The MoE needs both: an expert is a slab at e * rows * n_in, applied to a bucket of tokens. The offset is
 * converted to bytes with gguf_raw_size, the same way in2_matvec_quant does, and the read goes straight from the
 * mapping when there is one.
 *
 * Deliberately NOT internally threaded (no in2_rows_parallel, no omp here): the caller parallelises over experts, and
 * two nested regions per expert is the one thing we measured to be strictly worse on mingw libgomp.
 */
static int in2_matvec_quant_nt_impl(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t elem_off,
                                    const float *X, int nt, int n_out, int n_in, float *Y);

int in2_matvec_quant_nt(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t elem_off,
                        const float *X, int nt, int n_out, int n_in, float *Y)
{
    /* The expert tensors come through HERE, not through the two instrumented entries, which is why TYSEEN has never
     * printed a ty19 line and why the MoE ledger could not reconcile 152 ty19 calls against the bench's 8-expert
     * group shape. One print, once, of the shape decode actually issues. */
    if (t && t->info && getenv("IN2_TY19SHAPE")) {
        static int said[IN2_TYPE_SLOTS];
        const int ty0 = (int) t->info->ggml_type;
        if (ty0 >= 0 && ty0 < IN2_TYPE_SLOTS && !said[ty0]) { said[ty0] = 1;
            fprintf(stderr, "TYSHAPE ty=%d name=%s nt=%d n_out=%d n_in=%d elem_off=%lld rowbytes=%lld in_par=%d thr=%d\n",
                    ty0, t->info->name ? t->info->name : "?", nt, n_out, n_in, (long long) elem_off,
                    (long long) gguf_raw_size(ty0, n_in), omp_in_parallel(), omp_get_thread_num()); }
    }
    if (g_ph_on != 1) return in2_matvec_quant_nt_impl(ctx, t, elem_off, X, nt, n_out, n_in, Y);
    const double t0 = omp_get_wtime();
    const int rc = in2_matvec_quant_nt_impl(ctx, t, elem_off, X, nt, n_out, n_in, Y);
    const int ty = (t && t->info && t->info->ggml_type >= 0 && t->info->ggml_type < IN2_TYPE_SLOTS) ? (int)t->info->ggml_type : 255;
    #pragma omp atomic
    g_ph_exty[ty] += omp_get_wtime() - t0;
    #pragma omp atomic
    g_ph_extyn[ty]++;
    return rc;
}

static int in2_matvec_quant_nt_impl(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t elem_off,
                                    const float *X, int nt, int n_out, int n_in, float *Y)
{
    if (n_in <= 0 || n_out <= 0 || nt <= 0) return WUBU_INKLING2_ERR_IO;
    in2_stage_note(t, (int64_t)nt * n_out, n_in);
    /* nt==1 is the decode path: one activation vector, n_out independent rows. That is exactly what the mt entry
     * parallelises, and the sliding layer's gate/wo projections come through here, so a single-token step was running a
     * 2304x3072 matvec on one thread. Gated while it is measured; identity is checked by the oracle gate either way. */
    if (nt == 1 && getenv("IN2_NT1_MT")) return in2_matvec_quant_mt(ctx, t, elem_off, X, n_out, n_in, Y);
    const int ty = (t && t->info) ? t->info->ggml_type : -1;
    const int q8_0_act = (ty == 8 || ty == 40 || ty == 42);
    const int be = q8_0_act ? 32 : in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */;

    /* One line per distinct type, so a tensor that silently takes the float path can be told apart from one whose
     * kernels simply are not verified: both look identical from the outside (same tokens, same silence). */
    if (getenv("IN2_NT_TRACE") && ty >= 0 && ty < IN2_TYPE_SLOTS) {
        static int seen[IN2_TYPE_SLOTS];
        if (!seen[ty]) {
            seen[ty] = 1;
            fprintf(stderr, "NT ty=%d sup=%d ver=%d align=%d n_in=%d n_out=%d nt=%d (%s)\n",
                    ty, wubu_iq_supported(ty), in2_ty_verified(ty), (n_in % be) == 0, n_in, n_out, nt,
                    (t && t->info && t->info->name[0]) ? t->info->name : "?");
        }
    }
    /* IQ2_XXS: 0.621 G elements per token, the largest type with no fused kernel -- pure scalar dequant until now.
     * The check under IN2_I2CHECK compares this kernel against dequantize_iq2_xxs_row on REAL rows of THIS tensor,
     * because the only kernel of this family that was ever wrong was wrong in a way its own probe could not see. */
    /* IQ1_S (type 19) -- THE EXPERT GATE_UP, and NOT IQ2_S. ggml's enum puts IQ1_S at 19 and IQ2_S at 22, and this
     * dispatcher had no branch for 19 at all, so the largest kernel in the forward fell through to the generic path and
     * dequantised every row to f32 before dotting: tools/moe_bench measured 8 experts x (2304x2304) in 1.661 ms, 5 GB/s,
     * 10.0x the 50 GB/s floor. A fused IQ1_S dot already existed (gguf_reader.c:889 -- "it is the 6 expert tensors that
     * hold most of the 8.5 GB file") and was simply never reached. An earlier attempt routed 19 to the IQ2_S kernel,
     * which read IQ1_S bytes as 82-byte blocks and produced -nan: the offsets were right, the TYPE was assumed. */
    if (ty == 19 && n_out > 0 && getenv("IN2_NO_IQ1S_FUSED") == NULL) {
        const int64_t rb19 = gguf_raw_size(19, n_in);
        if (rb19 > 0) {
            wubu_in2_tensor_t sh = *t;
            const int64_t bo19 = (elem_off == 0) ? 0 : gguf_raw_size(19, elem_off);
            if (bo19 >= 0) {
                sh.file_offset = t->file_offset + bo19;
                const unsigned char *msrc = wubu_inkling2_map_ptr(ctx, &sh);
                if (msrc) {
                    in2_stinky_die("in2_lane:wubu_iq_rows", (0));
                    /* The tree already owns the fast IQ1_S form and does not get asked for it here: wubu_iq_rows(19)
                     * is ggml's maddubs kernel (dot1_iq1_s -> 32 values per iteration, four grids packed by
                     * _mm256_set_epi64x, scales folded with madd_epi16, IQ1_DELTA as its own accumulator) over a
                     * q8_K activation, and tools/iq1s_ref_check.c already checks it row for row. The expert path
                     * instead calls the f32 kernel that rebuilds each 8-value group with cvtepi8_epi32 +
                     * cvtepi32_ps: ~5 uops per 8 values where the reference spends ~3 per 32. Same tensor, same
                     * rows, two owners -- the second one slower. Opt-in until the oracle has judged the activation
                     * rounding (q8_K instead of exact f32), which is the same trade IN2_Q6K_Q8 makes. */
                    /* Resident GPU lane for the type that holds most of the file: pinned slab, 121.86 G weights/s
                     * measured on a real expert slab vs 42.7 G for the 8-thread CPU (tools/gpu_iq1s_parity.c).
                     * Decode only (nt==1): a prefill batch is what the CPU row kernel is good at, and the resident
                     * entry runs one activation vector per call. */
                    if (nt == 1 && getenv("IN2_GPU_EXPS") && in2_gpu_iq1s_fn && !omp_in_parallel()) {
                        typedef int (*iq1s_gpu_sig)(long long, const void *, unsigned long long, const float *,
                                                    int, float *, int);
                        const int g_rc = ((iq1s_gpu_sig) in2_gpu_iq1s_fn)(
                            (long long) sh.file_offset, (const void *) msrc,
                            (unsigned long long) rb19 * (unsigned long long) n_out,
                            X, (int) n_in, Y, (int) n_out);
                        if (g_rc == 0) {
                            if (getenv("IN2_GPU_TRACE")) {
                                static int t19 = 0;
                                if (t19++ == 0) fprintf(stderr, "IQ1S-GPU took ident=%lld n_out=%d n_in=%d (first call)\n",
                                                        (long long) sh.file_offset, n_out, n_in);
                            }
                            return WUBU_INKLING2_OK;
                        }
                        if (getenv("IN2_GPU_TRACE")) {
                            static int w19 = 0;
                            if (!w19++) fprintf(stderr, "IQ1S-GPU refused rc=%d n_out=%d n_in=%d\n", g_rc, n_out, n_in);
                        }
                    }
                    /* nt > 1 used to fall straight through to in2_gemv_rows, which is one row job per token. The
                     * nt kernel dot_nt_iq2_xxs_1 hoists the grid decode outside its token loop, and the probe
                     * (tools/iq2nt_probe) measures 2.35-2.39x at exact parity for that shape -- so batching only
                     * helps types with a decode to amortise, which is why the q8_0 probe said it did not. */
                    if (!getenv("IN2_NO_IQ1S_Q8") &&
                        (nt == 1 ? in2_rows_q8(19, (const void *) msrc, rb19, (int) n_in, (int) n_out, X, Y)
                                 : in2_rows_q8_nt(19, (const void *) msrc, rb19, (int) n_in, (int) n_out, X, nt, Y)))
                        return WUBU_INKLING2_OK;
                    if (nt == 1) in2_stinky_die("in2_lane:iq1snt_cpu_gemv", 19); /* nt>1 prefill exemption */
                    in2_gemv_rows(nt, n_in, n_out, rb19, msrc, X, Y, in2_dot_iq1s_f32, 19);
                    return WUBU_INKLING2_OK;
                }
            }
        }
    }
    if (ty == 16 && (n_in % in2_blk_elems(GGML_TYPE_Q8_K)   /* was Q8_0 (32) by the 4452750c sweep: the 256 it replaced was Q8_K elems */) == 0 && n_out > 0 && getenv("IN2_NO_I2KERN") == NULL) {
        const int64_t rb2 = gguf_raw_size(16, n_in);
        if (rb2 > 0) {
            unsigned char *slab2 = (unsigned char *)malloc((size_t)rb2 * (size_t)n_out);
            if (slab2) {
                wubu_in2_tensor_t sh = *t;
                const int64_t bo2 = (elem_off == 0) ? 0 : gguf_raw_size(16, elem_off);
                sh.file_offset = t->file_offset + bo2;
                const unsigned char *msrc = (bo2 >= 0) ? wubu_inkling2_map_ptr(ctx, &sh) : NULL;
                if (bo2 >= 0 && (msrc || wubu_inkling2_read(ctx, &sh, slab2, rb2 * n_out) == WUBU_INKLING2_OK)) {
                    const unsigned char *src = msrc ? msrc : slab2;
                    if (getenv("IN2_I2CHECK")) {
                        static int done;
                        if (!done) {
                            done = 1;
                            float *row = (float *)malloc((size_t)n_in * sizeof(float));
                            float *xx = (float *)malloc((size_t)n_in * sizeof(float));
                            if (row && xx) {
                                for (int i = 0; i < n_in; ++i) xx[i] = sinf((float)i * 0.01f);
                                double worst = 0.0;
                                for (int o = 0; o < 8 && o < n_out; ++o) {
                                    dequantize_iq2_xxs_row(src + (size_t)o * (size_t)rb2, row, n_in);
                                    const double ref = in2_dot_f32_avx2(row, xx, n_in);
                                    const double got = in2_dot_iq2_xxs_f32(src + (size_t)o * (size_t)rb2, xx, n_in);
                                    const double rel = fabs(got - ref) / (fabs(ref) > 1e-9 ? fabs(ref) : 1.0);
                                    if (rel > worst) worst = rel;
                                }
                                fprintf(stderr, "I2CHECK rows=8 rel_max=%.3e\n", worst);
                                free(row); free(xx);
                            }
                        }
                    }
                    /* IQ2_XXS is the second largest expert type (285 calls per 8 tokens at 1295 us/call) and the
                     * only one of the top three still rebuilding its grid in f32: wubu_iq_c11 already has
                     * dot_rows_nt_16 over a q8_K activation, and tools/ has the reference checks. Opt-in, same
                     * trade as IN2_IQ1S_Q8: q8_K activation instead of exact f32, judged by the oracle. */
                    /* The nt == 1 here made my own ternary dead code: the guard required nt == 1 and then tested nt == 1,
                     * so ty16 (the main expert type) never reached the nt kernel even with bucketing enabled. */
                    if (!getenv("IN2_NO_I2K_Q8") &&
                        (nt == 1 ? in2_rows_q8(16, (const void *) src, rb2, (int) n_in, (int) n_out, X, Y)
                                 : in2_rows_q8_nt(16, (const void *) src, rb2, (int) n_in, (int) n_out, X, nt, Y)))
                        return WUBU_INKLING2_OK;
                    if (nt == 1) in2_stinky_die("in2_lane:iq2xxsnt_cpu_gemv", 2); /* nt>1 prefill exemption */
                    in2_gemv_rows(nt, n_in, n_out, rb2, src, X, Y, in2_dot_iq2_xxs_f32, 2);
                    free(slab2);
                    return WUBU_INKLING2_OK;
                }
                free(slab2);
            }
        }
    }
    int moe_exact = 0;
    { const char *e = getenv("IN2_EXACT_TY"); if (e && atoi(e) == (int)ty) moe_exact = 1; }
    if (in2_kernels_enabled() && !moe_exact && t && t->info && wubu_iq_supported(ty) && in2_ty_verified(ty) &&
        (n_in % be) == 0) {
        const int64_t rb = gguf_raw_size(ty, n_in);
        const int64_t boff = (elem_off == 0) ? 0 : gguf_raw_size(ty, elem_off);
        if (rb > 0 && boff >= 0) {
            wubu_in2_tensor_t sh = *t;
            sh.file_offset = t->file_offset + boff;
            const unsigned char *msrc = wubu_inkling2_map_ptr(ctx, &sh);
            unsigned char *whole = msrc ? NULL : (unsigned char *) malloc((size_t) rb * (size_t) n_out);
            const int have = msrc ? 1 : (whole && wubu_inkling2_read(ctx, &sh, whole, rb * n_out) == WUBU_INKLING2_OK);
            if (have) {
                const unsigned char *src = msrc ? msrc : whole;
                /* DENSE GEMM, gated. These are the attention projections (the comment below records that they arrive here
                 * and not through in2_matvec_quant), and they are the one place a stationary-weight GEMM has no waste: every
                 * position reads the SAME weights, so nn = nt positions all do useful work, and each tensor is visited once
                 * per layer per prefill, so the f16 conversion amortises over the whole prefix instead of per token.
                 * Measured on the real gate_up slab: 8 ms GEMM + 3.5 ms parallel dequant against 35 ms of per-token CPU at
                 * nn=256, i.e. ~3x, and it grows with prefix length. The MoE deliberately does NOT come here -- routing is
                 * near-uniform (in2_moe:7316), so an expert slab carries ~1-16 positions and this shape would waste 16-256x. */
                const size_t ablk = q8_0_act ? sizeof(in2_q8_0_blk) : sizeof(in2_q8k_blk);
                const int nab = n_in / be;
                void *act = malloc(ablk * (size_t) nab * (size_t) nt);
                if (act) {
                    for (int i = 0; i < nt; ++i) {
                        void *a = (unsigned char *) act + ablk * (size_t) nab * (size_t) i;
                        if (q8_0_act) in2_q8_0_quantise(X + (size_t) i * n_in, nab, (in2_q8_0_blk *) a);
                        else          in2_q8k_quantise(X + (size_t) i * n_in, nab, (in2_q8k_blk *) a);
                    }
                    const double _q0 = in2_now();
                    for (int g = 0; g < nt; g += 8) {
                        const int nn = (nt - g < 8) ? (nt - g) : 8;
                        const void *ap[8];
                        float *op[8];
                        for (int i = 0; i < nn; ++i) {
                            ap[i] = (unsigned char *) act + ablk * (size_t) nab * (size_t) (g + i);
                            op[i] = Y + (size_t) (g + i) * n_out;
                        }
                        /* The attention projections arrive here, not through in2_matvec_quant, so the resident
                         * tier needs its own hook at this call site too. Only nn==1 (a decode step) is taken:
                         * the resident entry runs the single-token kernel, and a prefill batch would need the
                         * multi-token one. */
                        int gpu_took = 0;
                        if (nn == 1 && getenv("IN2_GPU_DENSE") && t && t->info && t->info->name[0] &&
                            strstr(t->info->name, "exps") == NULL) {
                            in2_gpu_init();
                            if (in2_gpu_state == 1) {
                                const int ab = (int) (ablk * (size_t) nab);
                                if (in2_gpu_resident(ty, src, (size_t) rb * (size_t) n_out, ap[0], ab,
                                                     op[0], n_in, n_out, (int64_t) rb) == 0) {
                                    gpu_took = 1;
                                    if (in2_gpu_calls == 0)
                                        fprintf(stderr, "GPU tier: resident dense matvec engaged (%s)\n",
                                                t->info->name);
                                    in2_gpu_calls += 1;
                                }
                            }
                        }
                        /* ty42 experts are the majority of the model by weight and this is the call that computes
                         * them. The activations here are already Q8_0 blocks -- the same bytes the CPU dot uses --
                         * so the GPU result differs only in the order of the float adds. */
                        if (!gpu_took && getenv("IN2_GPU_Q") && ty == 42 && (n_in % 128) == 0) {
                            void *fn42 = in2_qsym_any("wubu_cuda_resident_q2q8_nt");
                            if (fn42 && ap[0] && op[0]) {
                                typedef int (*q2nt_sig)(long long, const void *, unsigned long long,
                                                        const void *, int, int, int, float *, int);
                                const double _q0 = (g_ph_on == 1 && omp_get_thread_num() == 0) ? omp_get_wtime() : 0.0;
                                const int rc42 = ((q2nt_sig)fn42)(
                                    (long long)t->file_offset, src,
                                    (unsigned long long)rb * (unsigned long long)n_out,
                                    ap[0], (int)(ablk * (size_t)nab), nn, n_in, op[0], n_out);
                                if (_q0 > 0.0) {
                                    #pragma omp atomic
                                    g_ph[3] += omp_get_wtime() - _q0;
                                    #pragma omp atomic
                                    g_ph_qcalls++;
                                }
                                if (rc42 == 0) gpu_took = 1;
                                else if (getenv("IN2_Q2Q8_DBG")) fprintf(stderr, "Q2Q8 nt rc=%d ty=%d n_in=%d\n", rc42, ty, n_in);
                            }
                        }
                        in2_stinky_die("in2_lane:wubu_iq_rows", (ty));
                        if (!gpu_took) wubu_iq_rows(ty, src, (size_t) rb, n_in, ap, nn, op, 0, n_out);
                    }
                    if (ty >= 0 && ty < IN2_TYPE_SLOTS) {
                        in2_ty_macs[ty] += (double) nt * (double) n_out * (double) n_in;
                    }
                    free(act);
                    free(whole);
                    return WUBU_INKLING2_OK;
                }
            }
            free(whole);
        }
    }

    /* Same answer, one position at a time. */
    for (int i = 0; i < nt; ++i)
        if (in2_matvec_quant(ctx, t, elem_off, X + (size_t) i * n_in, n_out, n_in, Y + (size_t) i * n_out)
            != WUBU_INKLING2_OK)
            return WUBU_INKLING2_ERR_IO;
    return WUBU_INKLING2_OK;
}

/* Expert-major MoE for multi-token forwards. See the call site in in2_moe for why this exists. */


/* ---- residency: put a layer's expert weights in the arena the first time that layer runs ----
 * The resident call sites already pass `file_offset` as the ident, and this fill uses the same number, so once the layer is
 * in the arena every submit hits the pool instead of uploading and repacking. Measured with tools/gpu_res_layer: 6144 puts of
 * 7.25 GB cost ~2.7 s once, and the whole MoE then runs at 12.99 ms/token with 24/24 layers matching gguf_dequantize. */
/* One owner for the CUDA handle. This build's in2_gpu_init() is the no-CUDA stub, so every runtime path that needs the
 * library must open it here or it silently does nothing -- which is how IN2_LANE_SUB became the ninth switch that could not
 * reach the code it claims to measure: no handle, so ls_fn stayed NULL and the lane never fired. */
extern const void *wubu_vecdot_iq2_xs_grid(void);
extern const void *wubu_vecdot_iq2_xs_signs(void);
