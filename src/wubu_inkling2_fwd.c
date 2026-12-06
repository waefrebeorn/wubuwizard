#define _GNU_SOURCE 1
/* card weight-cache counters: a hit means the tensor never re-crossed the bus */
static long in2_resid_hits, in2_resid_miss;   /* Dl_info/dli_fname for the dladdr diagnostic */
#include "in2_fwd_internal.h"   /* seams to the leaves: unconditional -- the leaves are not POSIX-only */
#if !defined(_WIN32)
/* POSIX host shims. The f16 lane was written against LoadLibraryA/GetProcAddress; both have exact equivalents,
 * so provide them instead of stubbing the whole lane out. The stub block that used to live here declined every
 * call because "no such DLL exists on this platform" -- it builds today from src/wubu_cuda_f16.cu. */
#include "wubu_inkling2_mem.h"

#include "wubu_gemm_tandem.h"
#include <dlfcn.h>
#include "wubu_wall.h"
#include "wubu_affinity.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <dirent.h>
#include <stddef.h>
#include <stdlib.h>   /* getenv in the shim below: without this the implicit int declaration conflicts with stdlib.h */
/* AVX intrinsics for the f16 dot and the f32 dot below. This include used to sit at its first USE (line ~2415), so
 * compiling with -march=native failed on __m256 at the earlier user: the AVX2/F16C blocks in this file had never been
 * built by the lane script at all. Types are declared before every user now. */
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include "wubu_vecdot_iq.h"   /* the AVX2 IQ2_S kernel this file can use instead of a private scalar copy */
#include "wubu_f16_bits.h"   /* the single owner of f16 conversion; no private copy in this file */
#include "wubu_moe_group.h"   /* wubu_moe_group_pairs: used far above its header's other users */
/* HMODULE + LoadLibraryA/GetProcAddress/GetModuleHandleA wrappers: seam header (leaf 7) */
/* CUDA-STINKY (2026-12-06): the sidecar moved to src/CUDA_STINKY_NOT_VULKAN/ and is no longer
 * linked. These decline-only shims keep every call site's shape: LoadLibrary/GetProcAddress and the
 * f16 dispatch always decline, exactly as they did whenever no IN2_CUDA_DLL library was named. */
void *in2_dlopen_decline(const char *p) { (void) p; return NULL; }   /* was wubu_cuda_mod (sidecar) */
void *in2_dlsym_decline(void *h, const char *n) { (void) h; (void) n; return NULL; }   /* was wubu_cuda_proc */
void *in2_dlopen_handle_decline(const char *n) { (void) n; return NULL; }   /* was wubu_cuda_mod_handle */
static int in2_f16_sidecar_lookup(const char *n, void **b, long long *l) { (void) n; (void) b; (void) l; return -1; }
static int in2_f16_sidecar_dispatch(long long i, const void *w, long long wb, const float *x, int K, float *y, int n_out)
{ (void) i; (void) w; (void) wb; (void) x; (void) K; (void) y; (void) n_out; return -1; }
static int in2_f16_sidecar_dispatch_m(long long i, const void *w, long long wb, const float *x, int M, int K, float *y, int n_out)
{ (void) i; (void) w; (void) wb; (void) x; (void) M; (void) K; (void) y; (void) n_out; return -1; }
#endif

/* wubu_inkling2_fwd.c -- EG-118 step 3: numeric primitives and the embedding path.
 *
 * Deliberately unoptimised: every weight is dequantised to f32 and multiplied with a plain dot product.
 * That is far too slow to generate text with, but it makes the graph checkable, and each primitive here
 * is written to be validated independently before anything is built on top of it.
 *
 * Tensor layout follows ggml: dims[0] is the fastest-varying axis, so a linear weight with
 * dims (n_in, n_out) is row-major as W[o * n_in + i].
 */
#include <stdio.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#include <time.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/resource.h>

#include "wubu_inkling2.h"
#include "wubu_q8_dot.h"
#include "wubu_k_repack.h"
/* The card lane is optional at LINK time as well as at run time: the static build (tools/build_gen_fast.sh) cannot link
 * libvulkan, and it must not fail to build because a device it will never talk to is absent. Declared weak, and the
 * address is tested in the gate, so a build without the lane takes the CPU path and says nothing. */
/* Weak lane externs (wubu_vk_matvec*, iq_group*, q20_group*): seam header (leaf 8) -- one declaration site. */
int in2_iq_supports(int ty)
{
    /* Weak: without the lane this must decline rather than claim support. */
    return wubu_vk_iq_supports ? wubu_vk_iq_supports(ty) : 0;
}

/* Debug dumps (in2_dumpdir/in2_dumpf) live in in2_probe.c; declared in in2_fwd_internal.h. */

/* per-type cost accounting, read out by IN2_TIMETY. Defined at file scope because both matvec paths feed it. */
double in2_gpu_gemm_sec;   /* card time only: what a GPU run is allowed to be quoted on */
long   in2_gpu_gemm_calls;
/* THREE different facts were all written as 256 in this file, so none of them could be audited:
 *   IN2_TYPE_SLOTS  -- the ggml type domain: extent of the per-type counter tables below (indexed by type id);
 *   IN2_MAX_EXPERTS -- CEILING for experts per layer: a compile-time array extent only. The live count is cfg->n_expert;
 *   weights per 256-weight block -- belongs to gguf_block_elems() and is asked, never written. */
#ifndef IN2_TYPE_SLOTS
/* IN2_TYPE_SLOTS: seam header (leaf 7) */
#endif
#ifndef IN2_MAX_EXPERTS
/* IN2_MAX_EXPERTS: seam header (leaf 7) */
#endif
/* in2_blk_elems lives in in2_quant.c; declared in in2_fwd_internal.h. */

double in2_ty_sec[IN2_TYPE_SLOTS];
long   in2_ty_calls[IN2_TYPE_SLOTS];
int    in2_ty_par = 0;
/* moe-phase split (run with IN2_THREADS=1 for exact attribution: the expert loop is OMP-parallel) */
/* THREAD-TIME, not wall clock. These are accumulated inside the `omp parallel for` over experts (fwd.c
 * ~4289) by every thread, so the sum is CPU thread-time: comparing it directly to a wall-clock harness
 * number overstates a phase by the thread count. Measured: dn 0.460 s / 8 tokens / 8 threads = 7.2 ms per
 * token, against down_bench's 7.3 ms of wall clock for the same work. That checks out to a tenth of a
 * millisecond, and it is exactly the "10x engine overhead" that was chased for a whole session before
 * anyone divided. IN2_PARTS now prints the per-token wall estimate beside it. */
double in2_ms_gath, in2_ms_gu, in2_ms_act, in2_ms_dn, in2_ms_scat, in2_ms_acc;
/* Does the ty42 slab come from the mmap, or is it being COPIED into anonymous memory per call? 3.32 MB a
 * call at ~192 calls a token is 637 MB of memcpy, which is the size of the dn phase -- so this counts it
 * instead of assuming. */
long in2_dn42_map = 0, in2_dn42_copy = 0;
double in2_ms_setup, in2_ms_free, in2_ms_route;

/* decode (per-token) expert split */
double in2_tk_gu, in2_tk_act, in2_tk_dn, in2_tk_acc;
/* Wall span of the down calls: first start and last end across the whole run. Thread-time alone cannot tell "slow" from
 * "serialised behind a lock", which is how the down was read as 92 % of the runtime when it may be one thread working while
 * twenty-three wait. thread_time / span IS the concurrency, and that is the number every decision here has needed. */
double in2_dn_span0 = 1e300, in2_dn_span1 = -1e300;
int in2_dn_now, in2_dn_max;   /* live and peak over the whole run, sampled around each down call */
long in2_cardn_card, in2_cardn_got, in2_cardn_zero, in2_cardn_calls;
double in2_dn_stage_s; long in2_dn_n;
double in2_tk_gcall; double in2_tk_map; double in2_tk_coll; long in2_coll_n;   /* the lane call alone, so setup = w_card - gcall */
double in2_w_card, in2_w_tokbody;   /* wall clock: the card visit itself, and the whole per-token body */
double in2_tk_route, in2_tk_region, in2_tk_zero;            /* >0 while a parallel row region is running: leaf timers must not accumulate */
double in2_hires_now(void);
double in2_ty_macs[IN2_TYPE_SLOTS];
/* Bytes of EXPERT WEIGHT actually read, per ggml type. in2_ty_macs * bpv cannot express this: it charges every expert row
 * to every token, so a kernel that decodes one block and multiplies four rows looks identical to four separate reads. This
 * counter is charged per CALL at the row rate times the number of times the weights are actually touched. */
double in2_ph_bytes[IN2_TYPE_SLOTS];
extern long wubu_vk_rows_ty[64];
long in2_cpu_rows_ty[64];
/* Prints from a path that actually runs (tools/inkling_gen.c calls this next to the DQ line). The exit-path
 * IN2_COVERAGE/IN2_VK_COUNT reports never execute in this program, which made two earlier censuses look like
 * "the function is never called" when it was the print that was never called. */
void in2_dump_counters(void);
double in2_cpu_sec[64], in2_cpu_elems[64];
/* Defined in THIS file, but the prototypes sat ~300 lines BELOW their first calls (in2_expert_act at 865, in2_matvec_quant
 * at 839, in2_matvec_quant_rows at 6709). An implicit declaration assumes `int` and default argument promotions -- the
 * exact bug class that once produced a 1e8 error here. Declare them before any use. */
int  in2_matvec_quant(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t elem_off,
                      const float *x, int n_out, int n_in, float *y);
int  in2_matvec_quant_rows(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t elem_off,
                           const float *x, int n_out, int n_in, int n_rows, float *y, int acc);

int in2_matvec_quant_nt(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t elem_off,
                        const float *X, int nt, int n_out, int n_in, float *Y);
double in2_lay_sec, in2_moe_sec;
long in2_lay_n;
double in2_unacc_sec;   /* visit wall not attributed to any of the eight phase slots */   /* how many times the layer macro actually ran -- counted, so a doubled timer shows up as a count */

void wubu_iq_rows(int ggml_type, const void *w, size_t row_bytes, int n,
                  const void *const *act, int nt, float *const *out, int r0, int r1);

/* A row this wide is worth tracing; defined here because the census above reads it. */
#ifndef IN2_BIG_OUT
#define IN2_BIG_OUT 100000
#endif

/* MoE path census: read by the runner, so it must exist on every platform. */
long long in2_moe_path[8];

#if !defined(_WIN32)
/* The tot/shp/cs census lives in in2_probe.c (declared in in2_fwd_internal.h). */

int wubu_in2_threads(void)
{
    static int n = -1;
    if (n < 0) {
        const char *e = getenv("IN2_THREADS");
#ifdef _OPENMP
        /* Parallel by default: a decode step makes ~270 matvec calls, so the split has to be cheap. Spawning a
         * fresh Windows thread per call (what this used to do) costs more than the split saves - measured 1.15x
         * from 1 to 4 threads against ~3.5x for the same kernels under a persistent pool. */
        /* An explicit count must set the POOL too: leaving the runtime at 24 while the regions ask for 8, and the pool
         * is then bound to 8 cores, measures 5.19 tok/s. The default branch caps the pool first and only then reads n,
         * because nth_r becomes num_threads() on every row split and a stale count oversubscribes every region
         * (10.42 tok/s with the stale value against 11.40 with 8). */
        if (e) { n = atoi(e); if (n > 0) omp_set_num_threads(n); }
        else {
            n = omp_get_max_threads();
            if (n > 8) omp_set_num_threads(8);
            n = omp_get_max_threads();
        }
        /* Cap the POOL, not just individual regions. Setting num_threads(8) on some
         * pragmas while the runtime still owns 24 threads does not reproduce what
         * OMP_NUM_THREADS=8 does: measured 2.26 s vs 2.00 s for the same 8-token decode,
         * with moe 1.45 s -> 0.97 s. Capping regions one at a time made it WORSE
         * (moe 1.18 / nt_impl 1.22), because the uncapped regions kept the pool hot.
         * Only when the user has not asked for a specific count. */
#else
        n = e ? atoi(e) : 1;
#endif
        if (n < 1) n = 1;
        /* Cap at the number of PHYSICAL cores, not at a literal 8. The 8 was written when this
         * box was believed to have eight of them; it has sixteen (8 P + HT siblings, 8 E), so the
         * cap was hiding eight cores from every request that asked for more. The default above
         * still chooses 8 because that is what was measured; this only stops an explicit
         * IN2_THREADS from being silently clamped to a stale topology. */
        {
            int cores[64];
            const int phys = wubu_affinity_core_list(cores, (int)(sizeof cores / sizeof cores[0]));
            if (phys > 0 && n > phys) n = phys;
            else if (phys <= 0 && n > 8) n = 8;   /* no topology available: keep the old ceiling */
        }
        /* Eight threads the runtime places freely are not eight performance cores: measured
         * 3.01-3.26 -> 3.62-3.64 tok/s and moe 0.89-0.99 -> 0.69 s from binding them to one CPU
         * per physical core. Done here because this is the first place the count is known, and
         * once because the pool persists. */
        wubu_affinity_bind_pool(n);
    }
    return n;
}
/* Unconditional accounting for the f16 lane. Every decline used to be gated behind IN2_GPU_TRACE && n_out>=IN2_BIG_OUT,
 * which made a lane that never fired indistinguishable from a lane that fired and declined. These counters print at exit
 * whether or not any env var is set, so "zero hits" always comes with its reason. */
static long long g_f16_stat[8];   /* 0 entry, 1 no-env/offset, 2 nameless, 3 exps, 4 in-parallel, 5 lookup, 6 size, 7 miss */
static int g_f16_stat_ready = 0;
static void in2_f16_stat_dump(void)
{
    if (!g_f16_stat_ready) return;
    fprintf(stderr, "F16STAT entry=%lld no_env_or_offset=%lld nameless=%lld exps=%lld in_parallel=%lld "
                    "lookup_fail=%lld size_mismatch=%lld dispatch_declined=%lld\n",
            g_f16_stat[0], g_f16_stat[1], g_f16_stat[2], g_f16_stat[3], g_f16_stat[4],
            g_f16_stat[5], g_f16_stat[6], g_f16_stat[7]);
}

/* CPU f16 dot. The GPU lane only serves whole resident tensors; a sliced view is a contiguous element range, which
 * for an f16 sidecar is simply a byte offset. Widening with F16C costs one instruction per eight weights and skips
 * the block decode the quantised path pays, so this is the path that can actually serve the 2218 declining calls. */
static float in2_dot_f16_cpu(const uint16_t *w, const float *x, int n)
{
#if defined(__F16C__) && defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        if ((i & 63) == 0 && i + in2_blk_elems(GGML_TYPE_Q8_0) < n) __builtin_prefetch(w + i + in2_blk_elems(GGML_TYPE_Q8_0), 0, 3);
        acc = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (w + i))),
                              _mm256_loadu_ps(x + i), acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
    __m128 sm = _mm_add_ps(lo, hi);
    sm = _mm_hadd_ps(sm, sm); sm = _mm_hadd_ps(sm, sm);
    float out = _mm_cvtss_f32(sm);
    for (; i < n; ++i) out += wubu_f16_to_f32(w[i]) * x[i];
    return out;
#else
    float out = 0.0f;
    for (int i = 0; i < n; ++i) out += wubu_f16_to_f32(w[i]) * x[i];
    return out;
#endif
}

int in2_try_f16(const wubu_in2_tensor_t *t, int64_t elem_off, const float *x, int n_out, int n_in, float *y)
{
    const int big = (n_out >= IN2_BIG_OUT) && getenv("IN2_GPU_TRACE");
    if (!g_f16_stat_ready) { g_f16_stat_ready = 1; atexit(in2_f16_stat_dump); }
    g_f16_stat[0]++;
    const int cpu_ok = getenv("IN2_F16_CPU") != NULL;
    const int want_cpu_slice = (elem_off != 0) && cpu_ok;
    if (!getenv("IN2_GPU_F16") || (elem_off != 0 && !want_cpu_slice)) {
        g_f16_stat[1]++;
        if (big) fprintf(stderr, "HEADTRY decline: no-gpu-env-or-offset (env=%d off=%lld n_out=%d)\n",
                         getenv("IN2_GPU_F16") ? 1 : 0, (long long) elem_off, n_out);
        return 0;
    }
    if (!t || !t->info || !t->info->name[0]) {
        g_f16_stat[2]++;
        if (big) fprintf(stderr, "HEADTRY decline: nameless tensor (n_out=%d)\n", n_out);
        return 0;
    }
    if (strstr(t->info->name, "exps") && !want_cpu_slice) {
        g_f16_stat[3]++;
        if (big) fprintf(stderr, "HEADTRY decline: exps name %s\n", t->info->name);
        return 0;
    }
#ifdef _OPENMP
    /* The parallel-region decline exists because the DLL has one shared activation scratch. in2_dot_f16_cpu takes x
     * and y from the caller and owns no state, so it is safe inside a parallel region -- and 750 of 1058 attempts
     * were being refused here, which is what capped the CPU lane at break-even. */
    if (omp_in_parallel() && !cpu_ok) {
        g_f16_stat[4]++;
        if (big) fprintf(stderr, "HEADTRY decline: inside parallel region %s\n", t->info->name);
        return 0;
    }
#endif
    void *fb; long long fby;
    if (in2_f16_sidecar_lookup(t->info->name, &fb, &fby) != 0) {
        g_f16_stat[5]++;
        if (g_f16_stat[5] <= 6) fprintf(stderr, "F16STAT lookup fail #%lld for [%s]\n",
                                        g_f16_stat[5], t->info->name);
        if (big) fprintf(stderr, "HEADTRY decline: lookup failed for %s (no f16 file or read error)\n", t->info->name);
        return 0;
    }
    long long need = (long long) n_in * (long long) n_out * 2;
    if (big) fprintf(stderr, "HEADTRY reach: %s fby=%lld need=%lld n_out=%d\n", t->info->name, fby, need, n_out);
    if (cpu_ok) {
        const int64_t need_slice = elem_off + (int64_t) n_out * (int64_t) n_in;   /* whole tensor when elem_off==0 */
        if (need_slice <= fby / 2) {
            const uint16_t *w = (const uint16_t *) fb + elem_off;
            for (int i = 0; i < n_out; ++i) y[i] = in2_dot_f16_cpu(w + (int64_t) i * n_in, x, n_in);
            if (getenv("IN2_GPU_TRACE")) fprintf(stderr, "F16 CPU slice %s off=%lld n_out=%d\n",
                                                 t->info->name, (long long) elem_off, n_out);
            return 1;
        }
        g_f16_stat[6]++;
        return 0;
    }
    if (fby != need) {
        g_f16_stat[6]++;
        if (getenv("IN2_GPU_TRACE")) fprintf(stderr, "F16 size mismatch %s need=%lld got=%lld\n", t->info->name, need, fby);
        return 0;
    }
    int rc = in2_f16_sidecar_dispatch((long long) t->file_offset, fb, fby, x, n_in, y, n_out);
    { static long long hits = 0;
      if (rc == 0) { hits++; if (hits == 1) fprintf(stderr, "F16 HIT first: %s K=%d n_out=%d\n", t->info->name, n_in, n_out); }
      else { g_f16_stat[7]++; if (getenv("IN2_GPU_TRACE")) fprintf(stderr, "F16 miss %s rc=%d\n", t->info->name, rc); } }
    if (big) fprintf(stderr, "HEADTRY dispatch %s rc=%d (%s)\n", t->info->name, rc, rc == 0 ? "GPU TOOK IT" : "declined, CPU fallback");
    return rc == 0;
}
int in2_try_f16_m(const wubu_in2_tensor_t *t, const float *x, int nt, int n_out, int n_in, float *y)
{
    if (nt < 2 || !getenv("IN2_GPU_F16")) return 0;
    if (!t || !t->info || !t->info->name[0]) return 0;
    if (strstr(t->info->name, "exps")) return 0;
#ifdef _OPENMP
    if (omp_in_parallel()) return 0;
#endif
    void *fb; long long fby;
    if (in2_f16_sidecar_lookup(t->info->name, &fb, &fby) != 0) return 0;
    long long need = (long long) n_in * (long long) n_out * 2;
    if (fby != need) {
        if (getenv("IN2_GPU_TRACE")) fprintf(stderr, "F16M size mismatch %s need=%lld got=%lld\n", t->info->name, need, fby);
        return 0;
    }
    int rc = in2_f16_sidecar_dispatch_m((long long) t->file_offset, fb, fby, x, nt, n_in, y, n_out);
    { static long long mhits = 0;
      if (rc == 0) { mhits++; if (mhits == 1) fprintf(stderr, "F16 GEMM-M first: %s M=%d K=%d n_out=%d\n", t->info->name, nt, n_in, n_out); }
      else if (getenv("IN2_GPU_TRACE")) fprintf(stderr, "F16 GEMM-M miss %s rc=%d\n", t->info->name, rc); }
    return rc == 0;
}
#endif

#ifdef _WIN32
#include <windows.h>
#endif
/* Row-parallel kernel dispatch. PORTABLE (this was inside `#ifdef _WIN32` until 2026-12-01, which meant that on the
 * platform the engine actually runs on, every dense projection through this pool was serial -- the row split existed
 * only for Windows builds and Linux compiled the callers out).
 *
 * Every row of a projection is independent and writes only its own output element, and wubu_iq_rows already takes
 * an r0/r1 range, so the split needs no accumulation changes and no new arithmetic: N threads, N disjoint row
 * ranges, same kernel. The engine is otherwise single-threaded on an 8-core box.
 *
 * Gated by IN2_THREADS (default 1 = off) until it is measured against the harness. */
typedef struct {
    int ty; const void *w; size_t rb; int n;
    const void *const *act; int nt; float *const *out; int r0, r1;
} in2_rows_job;

/* The per-shape table and the call-site census live at the top of the file (one owner); this block only needs the job
 * shape and the worker counters. */
double in2_wj_sec; long in2_wj_rows, in2_wj_n, in2_wj_printed;
static int in2_rows_worker(void *p)
{
    in2_rows_job *j = (in2_rows_job *)p;
    const double _w0 = in2_hires_now();
    wubu_iq_rows(j->ty, j->w, j->rb, j->n, j->act, j->nt, j->out, j->r0, j->r1);
    const double _w1 = in2_hires_now();
    /* Diagnostic: if the SUM of per-job spans is ~NT x the region wall, the workers really are concurrent and each
     * is doing 1/N of the rows. If the sum is ~= the wall, they are serialised. If each span is ~the full-call time
     * regardless of its row count, wubu_iq_rows has a large fixed cost that splitting only multiplies. */
    #pragma omp atomic
    in2_wj_sec += _w1 - _w0;
    #pragma omp atomic
    in2_wj_rows += (j->r1 - j->r0);
    #pragma omp atomic
    in2_wj_n += 1;
    return 0;
}


/* returns 1 if the work was done by threads */
int in2_rows_parallel(int ty, const void *w, size_t rb, int n,
                             const void *const *act, int nt, float *const *out, int n_out)
{
    const int NT = wubu_in2_threads();
    if (getenv("IN2_NO_ROWPOOL")) return 0;   /* kill switch for the A/B */
    if (NT < 2) return 0;
    /* How small a call is worth a fork/join. Every ty8 projection in the q/kv phases is 1024-3072 rows, and an
     * 8-way split of 1024 rows leaves 128 rows = 311 KB per thread, which a fork/join can easily eat. IN2_ROWMIN
     * lets the threshold be measured instead of guessed (default = the old 256). */
    { const char *rm = getenv("IN2_ROWMIN"); const int rmin = rm ? atoi(rm) : IN2_ROWMIN_DEFAULT;
      if (n_out < rmin) return 0; }
    in2_rows_job jobs[8];
    int chunk = (n_out + NT - 1) / NT;
    for (int i = 0; i < NT; ++i) {
        jobs[i].ty = ty; jobs[i].w = w; jobs[i].rb = rb; jobs[i].n = n;
        jobs[i].act = act; jobs[i].nt = nt; jobs[i].out = out;
        jobs[i].r0 = i * chunk;
        jobs[i].r1 = (i + 1) * chunk;
        if (jobs[i].r1 > n_out) jobs[i].r1 = n_out;
    }
    /* Persistent pool, not CreateThread per call: the range work is identical, so the split cannot change results,
     * but 270 calls per decode step x a thread spawn each was pure overhead. */
    /* One span for the whole region, attributed to the type; leaf timers are suppressed while workers run
     * (in2_ty_par) because summing concurrent per-thread spans is what made the per-type total read 4.2 s inside a
     * 3.5 s run. */
    in2_ty_par++;
    const double _p0 = in2_hires_now();
#ifdef _OPENMP
    #pragma omp parallel for num_threads(NT) schedule(static)
    for (int i = 0; i < NT; ++i)
        if (jobs[i].r0 < jobs[i].r1) in2_rows_worker(&jobs[i]);
#else
    for (int i = 0; i < NT; ++i)
        if (jobs[i].r0 < jobs[i].r1) in2_rows_worker(&jobs[i]);
#endif
    in2_ty_par--;
    if (ty >= 0 && ty < IN2_TYPE_SLOTS) { in2_ty_sec[ty] += in2_hires_now() - _p0; in2_ty_calls[ty] += 1; }
    if (getenv("IN2_WJ") && n_out >= 2048 && !in2_wj_printed) {
        in2_wj_printed = 1;
        const double wall = in2_hires_now() - _p0;
        fprintf(stderr, "WJ(n_out=%d) region wall=%.4f s | jobs=%ld rows=%ld | sum(job)=%.4f s -> conc=%.1fx | "
                        "avg job %.1f us for %.0f rows\n",
                n_out, wall, in2_wj_n, in2_wj_rows, in2_wj_sec,
                wall > 0 ? in2_wj_sec / wall : 0.0,
                in2_wj_n ? in2_wj_sec / in2_wj_n * 1e6 : 0.0,
                in2_wj_n ? (double) in2_wj_rows / in2_wj_n : 0.0);
    }
    return 1;
}

/* Cache on by default; IN2_NO_KV forces the full-recompute path. Keeping this in one place matters because the
 * tool and the engine each used to test IN2_KV separately, and a caller asking for an incremental step while the
 * engine declined to attach a cache failed at the second token with rc=-6. */
int in2_kv_enabled(void);
/* On by default: the incremental path is bit-identical to full recompute (max|diff| = 0.0 over the hidden state of
 * every token tested) once in2_kv_conv_row summed its taps in the batch conv's order. IN2_NO_KV forces the O(n^2)
 * full recompute, which is still the honest way to check a cache change. */
int in2_kv_enabled(void) { return getenv("IN2_NO_KV") == NULL; }
int g_force_cache;   /* defined here next to in2_dq_force_begin/end; read by in2_tensor.c via the seam */
int  in2_dq_force_begin(void) { const int s = g_force_cache; g_force_cache = 1; return s; }
void in2_dq_force_end(int s) { g_force_cache = s; }

double in2_arq_sec, in2_mixfn_sec, in2_tail_sec; long in2_arq_calls;
double in2_alloc_sec;
double in2_full_sec, in2_slide_sec;
double in2_phase[8];   /* mix, q, kv, rel/sink, attn, gate/wo, resconv, mlp+moe */
/* The q phase split, because the phase total alone cannot say whether to attack the matvec or the work
 * around it. Three parts: the input norm(s), the projection itself, and the per-head scale+clip. */
double g_q_norm, g_q_mm, g_q_clip;
double g_q_gate, g_q_rms;   /* inside the input-preparation block: the message gate vs the norm */
int g_q_rank;
long g_q_calls;   /* how many matvec calls the q phase actually issues -- counted, not assumed */
clock_t _tk;    /* file scope so the phase macro works in every layer body */

/* in2_now() lives in in2_probe.c (declared in in2_fwd_internal.h); the TKPH macro below uses it. */
double _tkh;    /* high-res companion to _tk */
/* Thread 0 accumulates, because the slots straddle OpenMP regions. Note the FIRST diagnosis of the
 * 9.5 s-in-a-2.2 s-run anomaly was wrong: it was not threads double-counting, it was in2_now()
 * returning CPU time (clock()) summed over every thread. The real fix is below in in2_now(). */
/* TKPH: seam header (leaf 7) */
/* The clock now has one owner: include/wubu_wall.h. These two names stay because the engine and its callers already
 * use them, but they are adapters, not a second implementation. */
double in2_wall_now(void) { return wubu_wall_now(); }
double in2_hires_now(void) { return wubu_wall_now(); }
int    in2_ty_depth = 0;
/* full-attention layer sections: state/mix, q, kv+conv, attention, gate+wo, mlp+moe */
double in2_fph[8];
/* The mlp_moe phase is the largest item in a token (121 ms) and was one opaque interval. Split it: building
 * the MoE input (mix + message gate + rmsnorm, per token) vs the routed-expert call itself. */
double in2_moe_prep_sec, in2_moe_call_sec;
double in2_moe_setup_sec, in2_moe_tail_sec;
long in2_moe_calls_ext, in2_moe_calls_all;
/* Q6_K (ty==14) dense-matvec accounting. The previous step could not say whether the apparent per-call cost of
 * this branch was bytes (a GGUF read on every call), threads, or the kernel itself, because nothing counted the
 * three separately. These do: map hit/miss says whether the tensor was read at all, sec is the gemv wall time
 * alone, macs/ntsum turn that into GMAC/s, and nested counts the calls that land inside an omp region and so run
 * the row loop serially. Filled only in the ty==14 branch; printed with the phase dump. */
long g_q14_hit, g_q14_miss;
long g_q14_calls, g_q14_ntsum;
double g_q14_macs;
double g_q14_sec;
double g_q14_map_sec;
/* wall time between impl entry and the ty==14 branch: what the call costs before its kernel starts */
double g_q14_pre;
long g_head_calls;
double g_head_sec;
long g_q14_nested;
long g_q14_q8;
/* per-call cost bisection for in2_matvec_nt: read vs kernel vs residual */
double in2_nt_read_sec, in2_nt_kern_sec; long in2_nt_calls, in2_nt_unmapped;
/* dense entry-point population: who is actually called, and how often */
long in2_ent_calls[8]; double in2_ent_sec[8]; int in2_ent_on;
double in2_nt_act_sec;
double in2_kvproj_sec, in2_kvconv_sec;
#include "wubu_inkling2_kv.h"
const unsigned char *wubu_inkling2_map_ptr(gguf_ctx *, const wubu_in2_tensor_t *);
const unsigned char *wubu_inkling2_map_ptr_n(gguf_ctx *, const wubu_in2_tensor_t *, size_t);

/* DN group-lane cluster (gate_up/expert_one/group/group_u/chain_visit/probe): in in2_dn.c (leaf 9); declared in in2_fwd_internal.h. */

/* Types proven bit-identical by the local sweep (scratch iq_verify.c): K-quants and the IQ2/IQ3/IQ1_M families.
 * New types are added here only after their sweep passes, never merely because wubu_iq_supported() returns 1. */
int in2_ty_verified(int ty)
{
    const char *only = getenv("IN2_TY_ONLY");   /* isolate one type when a new kernel disagrees end to end */
    if (only) return ty == atoi(only);
    switch (ty) {
        case GGML_TYPE_Q8_0: case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ2_S:
        case 23: case 29: case 40: case 42: return 1;
        default: return 0;
    }
}

/* ---- prototypes (definitions follow in dependency order) ---- */
void quantized_matmul(const float *, const void *, int, int64_t, int64_t, int64_t, float *);
float in2_dot_iq1s_f32(const uint8_t *, const float *, int);
void in2_mix(const float *blocks, int n_blocks, int block_stride, int pos_off,
             const float *partial, const float *queries, int n_q, int d, float eps, float *out);
void in2_shortconv_dynamic(const float *x, int n_tok, int channels, const float *stat,
                           const float *dyn_proj, const float *dyn_input, int hidden,
                           int n_head, int k, float *out);
int  in2_layer_full(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                    int il, float *h, int n_tok, int pos0, const float *blocks, int n_blocks,
                    const float *msgs);
void in2_rmsnorm_unweighted(const float *x, int n, float eps, float *out);
double in2_norm_sec = 0.0;   /* per-layer norms live in the phase report's unattributed 19% until they are timed */

void in2_rmsnorm(const float *x, const float *w, int n, float eps, float *out);
int  in2_matvec_quant(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t elem_off,
                      const float *x, int n_out, int n_in, float *y);
int  in2_moe(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
             int il, const float *x, int n_tok, float *out);
/* KV cache hook. The forward pass still computes every position, so this only exercises the store path: each
 * visit writes its final (post-clip / post-norm) K and V rows plus the raw rows the 4-tap conv will need, then
 * reads them back and compares. Nothing consumes the cache yet, which is why it is gated and why a wrong index
 * cannot affect a single number the engine produces. */
/* KV/stream/state/conv helpers and their globals live in in2_state.c (externs in in2_fwd_internal.h). */

int  in2_layer_sliding(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                       int il, float *h, int n_tok, int pos0, const float *blocks, int n_blocks,
                       const float *msgs, const int *pos);
void in2_messages(const float *srcs, int n_src, int n_tok,
                  const float *qres, const float *qkv, int li, int d, float eps, float *out);
void in2_message_gate(const float *h, const float *message, const float *down, const float *forget,
                      const float *msgp, int d, int rank, float eps, float *out);
float *in2_tensor_to_f32(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t *n_out);
/* Read-only view of the dequant cache's own buffer. Defined below; declared here because the layer paths above use it
 * and an implicit declaration silently truncates the returned pointer to int. */
const float *in2_tensor_borrow(gguf_ctx *ctx, const wubu_in2_tensor_t *t);

/* Unweighted RMS norm: x * rsqrt(mean(x^2) + eps). Used by the loop message gates. */
void in2_rmsnorm_unweighted(const float *x, int n, float eps, float *out)
{
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double)x[i] * x[i];
    const float scale = 1.0f / sqrtf((float)(ss / n) + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * scale;
}

/* Weighted RMS norm, the form used by attn_norm / ffn_norm / the full-layer input norms. */
void in2_rmsnorm(const float *x, const float *w, int n, float eps, float *out)
{
    extern double in2_wall_now(void);
    const double _n0 = getenv("IN2_TIMETY") ? in2_wall_now() : 0.0;
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double)x[i] * x[i];
    const float scale = 1.0f / sqrtf((float)(ss / n) + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * scale * w[i];
    if (getenv("IN2_TIMETY")) in2_norm_sec += in2_wall_now() - _n0;
}

/* y[o] = dot(dequant(tensor row o), x), dequantising ONE ROW AT A TIME into a small buffer that stays in
 * L1 instead of materialising the whole expert as floats.
 *
 * The materialising path was the dominant memory cost of this port: an expert's gate_up is 2*1152*2304
 * floats = 21 MB and its down is 10.6 MB, i.e. 32 MB written and then read back per expert, while the
 * quantised expert itself is only ~1.5 MB (IQ2_XS) + ~0.8 MB (Q2_0). That is a 14x amplification, times 8
 * experts times 20 sliding layers - 5 GB of transient traffic per token that carries no information.
 * Fused, the traffic is the quant bytes plus a 9 KB row that is reused. */
/* ---------------- optional device weight tier (LP-22) ----------------
 *
 * gen_fast.exe must not link the CUDA library: the engine has to run on a box with no card, and a hard import would
 * turn that into a missing-DLL dialog instead of a slower token. So the entry points are resolved once, lazily, and
 * every call site falls back to the CPU kernel whenever they are missing.
 */
static void *in2_gpu_res_fn;
/* Identity-keyed twin of the resident entry. The pointer-keyed one cannot serve expert slices: the engine stages a
 * miss into a per-call buffer that the allocator hands back at the same address for every expert of one size, so two
 * experts collide on the key and the second is served the first one's bytes (measured: 66 of 153 src pointers reused
 * within a single tensor, device rel error 3.7-5.3 on the affected rows). */
static void *in2_gpu_res_id_fn;
void *in2_gpu_batch_fn;
void *in2_gpu_batch_res_fn;
long in2_dn_vk_hits;
void *in2_gpu_q2_0_grp;   /* wubu_cuda_resident_q2_0_group: a layer's Q2_0 down projections in one submission */
void *in2_gpu_iq1s_fn;   /* wubu_cuda_resident_iq1s_matvec: ty19 is 6 expert tensors holding most of the file */  /* same, but gathers device-to-device from resident slots - the H2D gather cost
                                     * 250 MB/token and measured SLOWER than per-expert calls (5804 vs 5120 ms) */   /* batched expert matvec: one launch per layer instead of one per expert */
int   in2_gpu_state;      /* 0 = untried, 1 = ready, -1 = not available */
double in2_gpu_sec;
int64_t in2_gpu_calls;

#if defined(_WIN32) || defined(__linux__)
typedef int (*in2_gpu_res_sig)(int, const void *, size_t, const void *, int, float *, int, int, int64_t);
typedef int (*in2_gpu_up_sig)(const void *, const void *);
extern const void *wubu_iq2xxs_grid_bytes(void);
extern const void *wubu_iq2s_grid_bytes(void);
extern const void *wubu_iq3s_grid_bytes(void);
extern const void *wubu_iq2xxs_ksigns_bytes(void);

/* The resident tier was a black box with a hit rate nobody had measured; the lock fix makes its counters meaningful,
 * so report them at exit instead of guessing whether an expert cache can pay. */
static void in2_gpu_stats_dump(void)
{
    typedef void (*st_sig)(long *, long *, long *, long *, long *);
    void *hh = (void *) (size_t) GetModuleHandleA("wubu_cuda.dll");
    if (!hh) return;
    st_sig f = (st_sig) (void *) (size_t) GetProcAddress((void *) hh, "wubu_cuda_res_stats");
    if (!f) return;
    long h = 0, m = 0, ev = 0, sl = 0, b = 0;
    f(&h, &m, &ev, &sl, &b);
    fprintf(stderr, "RESSTAT hit=%ld miss=%ld evict=%ld slots=%ld budget=%ldMB rate=%.1f%%%c",
            h, m, ev, sl, b, (h + m) ? 100.0 * (double) h / (double) (h + m) : 0.0, 10);
}


/* Batched f16 dense GEMM: the whole prompt in one call. Returns 1 if it computed Y[nt][n_out]. */

void in2_gpu_init(void)
{
    if (in2_gpu_state) return;
    in2_gpu_state = -1;
    const char *nm = getenv("IN2_CUDA_DLL");
    HMODULE h = LoadLibraryA(nm && nm[0] ? nm : "wubu_cuda.dll");
    if (!h) return;
    in2_gpu_res_fn = (void *) (size_t) GetProcAddress(h, "wubu_cuda_resident_matvec");
    in2_gpu_res_id_fn = (void *) (size_t) GetProcAddress(h, "wubu_cuda_resident_matvec_id");
    in2_gpu_batch_fn = (void *) (size_t) GetProcAddress(h, "wubu_cuda_moe_batch");
    in2_gpu_batch_res_fn = (void *) (size_t) GetProcAddress(h, "wubu_cuda_moe_batch_res");
    /* IQ2_S needs its 1024-entry grid on the device; without it the kernel writes zeros and returns success - which is
     * exactly what the expert rows measured (ty=22 rel=1.000 over 56 rows). IQ3_S rides along in the same export. */
    {
        typedef int (*up_tables_sig)(const void *, const void *);
        up_tables_sig ut = (up_tables_sig) (void *) (size_t) GetProcAddress(h, "wubu_cuda_upload_tables");
        if (ut) ut(wubu_iq2s_grid_bytes(), wubu_iq3s_grid_bytes());
    }
    if (!in2_gpu_res_fn) return;
    /* The IQ2_XXS kernel reads a grid and a sign table that the library cannot supply itself without linking this
     * translation unit; the engine has both, so it hands them over once. */
    in2_gpu_up_sig up = (in2_gpu_up_sig) (void *) (size_t) GetProcAddress(h, "wubu_cuda_upload_iq2xxs");
    if (up) up(wubu_iq2xxs_grid_bytes(), wubu_iq2xxs_ksigns_bytes());
    /* IQ4_XS is the output head's format and its kernel reads a 16-entry non-linear table. Without this the head
     * returns zeros while every call still reports success, which is how the first attempt produced id=0 logit=0. */
    {
        typedef int (*iq4nl_sig)(const void *);
        iq4nl_sig t4 = (iq4nl_sig) (void *) (size_t) GetProcAddress(h, "wubu_cuda_upload_table_iq4nl");
        extern const void *wubu_iq4nl_bytes(void);
        if (t4) t4(wubu_iq4nl_bytes());
    }
    {
        typedef int (*iq2xs_sig)(const void *);
        iq2xs_sig t2 = (iq2xs_sig) (void *) (size_t) GetProcAddress(h, "wubu_cuda_upload_tables_iq2xs");
        (void) t2;
    }
    /* IQ1_S: the expert tensors the file is mostly made of. The kernel needs ggml's 2048-entry grid, which this
     * translation unit already owns (gguf_get_iq1s_grid), and without the upload it returns zeros while reporting
     * success -- measured on the standalone probe: NaN and rc=0 before the upload, rel 1.05e-07 after. */
    in2_gpu_iq1s_fn = (void *) (size_t) GetProcAddress(h, "wubu_cuda_resident_iq1s_matvec");
    in2_gpu_q2_0_grp = (void *) (size_t) GetProcAddress(h, "wubu_cuda_resident_q2_0_group");
    {
        typedef int (*upg_sig)(const void *);
        upg_sig upg = (upg_sig) (void *) (size_t) GetProcAddress(h, "wubu_cuda_upload_iq1s");
        extern const uint64_t *gguf_get_iq1s_grid(void);
        if (upg) upg((const void *) gguf_get_iq1s_grid());
    }
    if (getenv("IN2_GPU_STATS")) atexit(in2_gpu_stats_dump);
    in2_gpu_state = 1;
}

int in2_gpu_resident(int type, const void *w, size_t wbytes, const void *act, int act_bytes,
                            float *y, int K, int n_cols, int64_t stride)
{
    return ((in2_gpu_res_sig) in2_gpu_res_fn)(type, w, wbytes, act, act_bytes, y, K, n_cols, stride);
}

/* ident != 0 keys the slab by (tensor file offset + element offset) instead of the host address. */
int in2_gpu_resident_id(int type, int64_t ident, const void *w, size_t wbytes, const void *act,
                               int act_bytes, float *y, int K, int n_cols, int64_t stride)
{
    if (!in2_gpu_res_id_fn) return -1;
    typedef int (*sig_t)(int, int64_t, const void *, size_t, const void *, int, float *, int, int, int64_t);
    return ((sig_t) in2_gpu_res_id_fn)(type, ident, w, wbytes, act, act_bytes, y, K, n_cols, stride);
}
#else
void in2_gpu_init(void) { in2_gpu_state = -1; }
int in2_gpu_resident(int t, const void *w, size_t wb, const void *a, int ab, float *y,
                            int K, int nc, int64_t st)
{ (void) t; (void) w; (void) wb; (void) a; (void) ab; (void) y; (void) K; (void) nc; (void) st; return -1; }
#endif

double in2_gpu_seconds(void) { return in2_gpu_sec; }
long long in2_gpu_call_count(void) { return (long long) in2_gpu_calls; }

/* Where the time goes, measured as ELEMENTS multiplied per category, not as wall-clock inside a function with a dozen
 * early returns. The exact lane's cost is dequant + one f32 multiply-add per element, so elements touched is the
 * share that matters; wall-clock attribution here would be guesswork dressed as measurement. */
static double g_stage_elems[3];
static long   g_stage_calls[3];
static int    g_stage_reg;
static double g_ty_elems[IN2_TYPE_SLOTS];   /* per ggml type: elements multiplied, so the next kernel is chosen by measurement */
static long   g_ty_calls[IN2_TYPE_SLOTS];
static void in2_stage_report(void)
{
    const double g = 1e9;
    fprintf(stderr, "STAGE elems(G) attn=%.3f exps=%.3f other=%.3f  calls=%ld/%ld/%ld\n",
            g_stage_elems[0] / g, g_stage_elems[1] / g, g_stage_elems[2] / g,
            g_stage_calls[0], g_stage_calls[1], g_stage_calls[2]);
    for (int ty = 0; ty < IN2_TYPE_SLOTS; ++ty) {
        if (g_ty_calls[ty] > 0)
            fprintf(stderr, "  TYPE %3d  elems=%.3fG  calls=%ld\n", ty, g_ty_elems[ty] / g, g_ty_calls[ty]);
    }
}
void in2_stage_note(const wubu_in2_tensor_t *t, int64_t n_out, int64_t n_in)
{
    /* NOT IN2_STAGE: that one already exists and forces the MoE onto the staged path, so keying this counter on it
     * silently measured a different code path than the one under study. */
    if (!getenv("IN2_ELEMS")) return;
    if (!g_stage_reg) { g_stage_reg = 1; atexit(in2_stage_report); }
    int k = 2;
    if (t && t->info && t->info->name) {
        const char *nm = t->info->name;
        if (strstr(nm, "attn")) k = 0;
        else if (strstr(nm, "exp")) k = 1;
    }
    g_stage_elems[k] += (double)n_out * (double)n_in;
    ++g_stage_calls[k];
    const int ty = (t && t->info) ? t->info->ggml_type : 255;
    if (ty >= 0 && ty < IN2_TYPE_SLOTS) {
        g_ty_elems[ty] += (double)n_out * (double)n_in;
        ++g_ty_calls[ty];
    }
}

/* The int8 kernels are opt-in. MEASURED: the exact lane is 6.6 s against 2.3 s for three tokens, and it is 4.5e-6
 * from the float64 oracle where the kernel lane is 1.17e-2. 1:1 is the requirement, so exactness is the default and
 * speed is the thing to win back -- not the other way round. IN2_FAST=1 restores the kernels for A/B work. */
int in2_kernels_enabled(void)
{
    /* This function called itself unconditionally, so the first IN2_FAST=1 run died with SIGSEGV on a stack
     * overflow inside getenv() -- found with gdb, frame after frame of in2_kernels_enabled at this line. The
     * second condition is the one the callers document: the kernels stay off when IN2_NOFAST is set, so
     * IN2_FAST=1 IN2_NOFAST=1 is still the exact lane rather than a contradiction. */
    return getenv("IN2_FAST") != NULL && getenv("IN2_NOFAST") == NULL;
}


/* ---- IN2_PHASE: where the wall clock actually goes ------------------------------------------------------------
 * The engine runs at 28% parallel efficiency (2.24x on 8 threads) and CPU time says 0.97 s of the 2.65 s of work is
 * serial. To locate it without a profiler, accumulate wall time per phase with scope-cleanup so nesting cannot
 * double-count (a matvec inside in2_moe is counted once, under moe). IN2_PHASE=1 prints at exit. */
double g_ph[6];
/* IQ2_S branch split: is the time in the dot or in fetching the bytes? 192 calls/token x 1.7 MB of slab would be
 * 326 MB/token of pread if the mmap does not serve these slices, which would swamp a 2.47x faster kernel. Printed by
 * a destructor so it costs one env check per call and nothing per token. */
long   g_t22_calls, g_t22_mmap;
double g_t22_fetch, g_t22_dot;
static void __attribute__((destructor)) in2_ty22_report(void)
{
    if (getenv("IN2_TY22") && g_t22_calls > 0)
        fprintf(stderr, "TY22 calls=%ld mmap=%ld fetch_s=%.3f dot_s=%.3f fetch_share=%.1f%%\n",
                g_t22_calls, g_t22_mmap, g_t22_fetch, g_t22_dot,
                100.0 * g_t22_fetch / (g_t22_fetch + g_t22_dot > 1e-9 ? g_t22_fetch + g_t22_dot : 1.0));
}
double g_ph_ty[64];
long   g_ph_tyn[64];   /* calls per type: without it a type that is called 192 times and one called twice look alike */
/* Per-type cost of the MoE path. g_ph_ty above only sees in2_matvec_nt, which the experts never reach -- they come
 * through here -- so 1.577 s of a 3.772 s token had no attribution at all and every expert-type optimisation was
 * blind. Separate arrays keep the two ledgers from double counting the same matvec. */
double g_ph_exty[IN2_TYPE_SLOTS];
long   g_ph_extyn[IN2_TYPE_SLOTS];


/* Attention-core breakdown. The region total said 71% but not WHICH part, and vectorising the dot (the obvious suspect)
 * changed nothing -- so measure the three pieces the head loop actually has. */
double g_ap[3];          /* 0 = key loop (gather + dot + bias), 1 = softmax, 2 = accumulate */
int    g_ap_on = -1, g_ap_armed;
void in2_ap_report(void)
{
    const double tot = g_ap[0] + g_ap[1] + g_ap[2];
    if (tot <= 0.0) return;
    fprintf(stderr, "ATTNPARTS logits=%.3fs (%.0f%%) softmax=%.3fs (%.0f%%) accum=%.3fs (%.0f%%) total=%.3fs\n",
            g_ap[0], 100.0 * g_ap[0] / tot, g_ap[1], 100.0 * g_ap[1] / tot,
            g_ap[2], 100.0 * g_ap[2] / tot, tot);
}
long long g_ph_qcalls;   /* wall per ggml_type on the master thread, so GPU work targets the right type */
/* ---- per-region profile ---------------------------------------------------------------------------------------
 * The engine already has numbered step checkpoints inside the layer (step1..step8). Rather than invent a second set of
 * boundaries, each tick closes the interval opened by the previous one, so the table is "time spent between checkpoint
 * N-1 and checkpoint N" -- the actual stages of a layer, measured where the code already changes subject. That is what
 * "profile every part" has to mean: one row per stage, summed over all layers and tokens.
 * IN2_REGION=1 prints at exit. */
static void in2_region_dump(void);
static double g_reg[16];
static const char *g_reg_name[16] = { "0-entry", "1-attn-prep", "2-qkv", "3-attn-core", "4-attn-out",
                                      "5-moe-prep", "6-router", "7-moe-conv", "8-moe", "9-tail" };
/* THREAD-LOCAL, because the measured layer function runs from several threads at once. With one global timestamp the
 * intervals of concurrent visitors interleave: the regions summed to 558 ms/token against a 280 ms/token wall, which is
 * arithmetically impossible and made `3-attn-core 71%` meaningless. Each thread now closes its own interval and adds it
 * atomically, so the table is summed THREAD time (comparable to the phase counters, which are summed the same way). */
static _Thread_local double g_reg_last;
static long long g_reg_n;
void in2_region_tick(int id)
{
    static int reg_armed;
    if (!getenv("IN2_REGION") || id < 0 || id > 15) return;
    if (!reg_armed) { reg_armed = 1; atexit(in2_region_dump); }
    const double t = omp_get_wtime();
    if (g_reg_last > 0.0) {
        const double dt = t - g_reg_last;                     /* this thread's previous interval */
#pragma omp atomic
        g_reg[id - 1] += dt;
    }
    g_reg_last = t;
    if (id == 1) {
#pragma omp atomic
        ++g_reg_n;
    }
    if (id == 9) g_reg_last = 0.0;
}
/* Explicit reporter. The atexit registration below never fires in this binary -- the exit path does not run the handler --
 * so IN2_REGION printed nothing at 14 or 16 tokens and read as "no time anywhere", the same blind spot as an untagged
 * guard. Callers now print the table themselves. */
void in2_region_report(void) { in2_region_dump(); }
static void in2_region_dump(void)
{
    if (!getenv("IN2_REGION")) return;
    fprintf(stderr, "REGION over %lld layers (thread-summed; wall time is smaller by the parallelism):\n", g_reg_n);
    double tot = 0.0;
    for (int i = 0; i < 10; ++i) tot += g_reg[i];
    for (int i = 0; i < 10; ++i)
        if (g_reg[i] > 0.0)
            fprintf(stderr, "  %-12s %7.3f s  %5.1f%%\n", g_reg_name[i], g_reg[i], 100.0 * g_reg[i] / (tot > 0 ? tot : 1));
    fprintf(stderr, "  %-12s %7.3f s\n", "TOTAL", tot);
}

long long g_eg_try, g_eg_nosym, g_eg_noraw, g_eg_nomap, g_eg_ok;
int g_ph_on = -1;

/* Per-FORWARD split of the phase counters. The aggregate PHASE line spans every forward in a run -- prefill plus an unknown
 * number of single-token steps -- so no per-token rate can be derived from it (dividing one by the prompt length produced
 * 898 GFLOPS on a 288-GFLOPS chip). This brackets one forward and prints the delta, which is the only form the numbers are
 * meaningful in. */
static double g_ph_base[6];
static double g_fwd_t0;
static int g_fwd_split = -1;

/* The build is -ffast-math, so isnan()/isfinite() are CONSTANT-FOLDED TO FALSE: a probe written with them reports
 * "bad=0" for a buffer full of NaNs, and four earlier probes in this engine (NTMAN, ATTNTRACE, DNPARITY, MVNAN) were
 * written that way. Test the exponent bits instead -- that has no arithmetic for the optimiser to assume away. */
int in2_nonfinite(float v)
{
    uint32_t b; memcpy(&b, &v, sizeof b);
    return (b & 0x7f800000u) == 0x7f800000u;   /* inf or NaN */
}

/* lm_head / logits block timer (phase slot 3, otherwise unused). The head is the biggest piece of the "outside"
 * quarter that no scope covered: it runs once per forward, outside the layer loop, and single-threaded in the
 * fallback path. */
static double g_ph3_t0;
void in2_ph3_begin(void) { g_ph3_t0 = omp_get_wtime(); }
void in2_ph3_end(void) { if (g_ph3_t0 > 0.0) { g_ph[3] += omp_get_wtime() - g_ph3_t0; g_ph3_t0 = 0.0; } }

long g_q8_map_hit, g_q8_map_miss;
static double g_fwd_mark[2];   /* 0 = end of prologue/embedding, 1 = end of the layer loops */
void in2_fwd_mark(int i) { if (i >= 0 && i < 2) { g_fwd_mark[i] = omp_get_wtime() - g_fwd_t0; if (getenv("IN2_MARKDBG")) fprintf(stderr, "MARK %d at %.3f (t0=%.3f)\n", i, g_fwd_mark[i], g_fwd_t0); } }

void in2_fwd_split_begin(void)
{
    if (g_fwd_split < 0) {
        g_fwd_split = getenv("IN2_FWDSPLIT") != NULL;
        if (g_fwd_split && g_ph_on < 0) g_ph_on = 1;   /* the phase counters are only accumulated when the profiler is on */
    }
    if (!g_fwd_split) return;
    for (int i = 0; i < 6; ++i) g_ph_base[i] = g_ph[i];
    g_fwd_t0 = omp_get_wtime();
}

void in2_fwd_split_end(int n_tok)
{
    if (g_fwd_split != 1) return;
    static int n;
    const double moe = g_ph[1] - g_ph_base[1], nt = g_ph[4] - g_ph_base[4];
    const double d = n_tok > 0 ? (double) n_tok : 1.0;
    /* wall - (moe + nt) is the quarter of a forward that no phase covers: lm_head, embedding, sampling and the
     * generator's own loop. It has never had a timer in this file, and it is the single largest unattributed block. */
    const double wall = omp_get_wtime() - g_fwd_t0;
    const double pre = g_fwd_mark[0], layers = g_fwd_mark[1] - g_fwd_mark[0], tail = wall - g_fwd_mark[1];
    const double out = wall - (moe + nt);
    fprintf(stderr, "FWDSPLIT #%d n_tok=%3d  moe=%.3f s (%.3f ms/tok)  nt=%.3f s (%.3f ms/tok)  wall=%.3f s  OUTSIDE=%.3f s (%.0f%%)\n"
            "         prologue=%.3f layers=%0.3f tail=%.3f  (outside splits into prologue + (layers - moe - nt) + tail)\n",
            ++n, n_tok, moe, moe * 1000.0 / d, nt, nt * 1000.0 / d, wall, out, wall > 0.0 ? 100.0 * out / wall : 0.0,
            pre, layers, tail);
    { extern double in2_fph[8];
      static const char *_fn[7] = {"loads","mix+gate","q","kv+conv","attn","gate+wo","mlp+moe"};
      fprintf(stderr, "         FULLSEQ");
      for (int _i = 0; _i < 7; ++_i) fprintf(stderr, " %s=%.3f", _fn[_i], in2_fph[_i]);
      fprintf(stderr, "  (sum %.3f s over the 4 full-attention visits)\n", in2_fph[0]+in2_fph[1]+in2_fph[2]+in2_fph[3]+in2_fph[4]+in2_fph[5]+in2_fph[6]); }
}

static __thread int g_ph_depth;


void in2_ph_finish(in2_ph_scope *s)
{
    if (g_ph_on != 1) return;
    if (s->t0 <= 0.0) { if (g_ph_depth > 0) g_ph_depth--; return; }
    if (--g_ph_depth == 0 && omp_get_thread_num() == 0) {
        /* MASTER THREAD ONLY. The scope state is __thread, so inside an OMP region every worker closed its own copy
         * and added its own elapsed time: a phase could report 8x the wall and the eight slots could sum to more than
         * the run. Thread 0 exits its scope at the region's implicit barrier, so its delta IS the region's wall.
         * Every phase figure printed before this line was inflated by the worker count. */
        #pragma omp atomic
        g_ph[s->idx] += omp_get_wtime() - s->t0;
    }
}



/* ---- per-part profile of the MoE, which is ~37% of a token ------------------------------------------------
 * Every counter below was already being accrued by the engine and never printed, which is why "profile every part" had
 * no answer beyond "moe takes a third". IN2_PARTS=1 prints the split at exit. Run with IN2_THREADS=1 for attribution
 * that adds up: the expert loops are OMP-parallel, so on 8 threads the per-part sums exceed the wall time. */
static void in2_parts_dump(void);
/* The dump was reachable only through atexit(), which does not fire in this binary, so IN2_PARTS printed nothing at all. */
void in2_parts_dump_pub(void) { in2_parts_dump(); }
static void in2_parts_dump(void)
{
    const double tk = in2_tk_gu + in2_tk_act + in2_tk_dn + in2_tk_acc;
    const double ms = in2_ms_setup + in2_ms_gath + in2_ms_gu + in2_ms_act + in2_ms_dn + in2_ms_scat +
                      in2_ms_acc + in2_ms_route;
    const double den = (tk > ms ? tk : ms);
    fprintf(stderr, "PARTS decode: region=%.3f gu=%.3f act=%.3f dn=%.3f acc=%.3f | route=%.3f zero=%.3f\n",
            in2_tk_region, in2_tk_gu, in2_tk_act, in2_tk_dn, in2_tk_acc, in2_tk_route, in2_tk_zero);
    fprintf(stderr, "PARTS moe   : setup=%.3f route=%.3f gath=%.3f gu=%.3f act=%.3f dn=%.3f scat=%.3f acc=%.3f\n",
            in2_ms_setup, in2_ms_route, in2_ms_gath, in2_ms_gu, in2_ms_act, in2_ms_dn, in2_ms_scat, in2_ms_acc);
    {
        /* The per-part sums are thread-time. Print the inflation factor against the region's own wall clock
         * so the next reader cannot do what I did: compare them to a wall-clock harness and conclude the
         * engine has 10x of overhead. It does not -- dn 0.460 s / 8 tokens / 8 threads is 7.2 ms a token,
         * which is down_bench's 7.3 ms. */
        const double thr = in2_ms_setup + in2_ms_gath + in2_ms_gu + in2_ms_act + in2_ms_dn + in2_ms_scat + in2_ms_acc;
        fprintf(stderr, "PARTSWALL moe: thread-time %.3fs / region wall %.3fs -> x%.2f (divide a part by this "
                        "to get its wall share)\n",
                thr, in2_tk_region, thr / (in2_tk_region > 0.0 ? in2_tk_region : 1.0));
    }
    if (getenv("IN2_MOE_GPU"))
        fprintf(stderr, "MOEGPU gate_up: card=%ld cpu=%ld\n", in2_moe_gpu_calls, in2_moe_cpu_calls);
    if (getenv("IN2_PARTS"))
        fprintf(stderr, "DN42 slab source: mmap=%ld copied=%ld\n", in2_dn42_map, in2_dn42_copy);
    if (den > 0.0)
        fprintf(stderr, "PARTS share : gu=%.1f%% act=%.1f%% dn=%.1f%% acc=%.1f%%  (of %.3f s of expert work)\n",
                100.0 * (tk > ms ? in2_tk_gu : in2_ms_gu) / den,
                100.0 * (tk > ms ? in2_tk_act : in2_ms_act) / den,
                100.0 * (tk > ms ? in2_tk_dn : in2_ms_dn) / den,
                100.0 * (tk > ms ? in2_tk_acc : in2_ms_acc) / den, den);
    { const double sp = in2_dn_span1 - in2_dn_span0;
      if (sp > 1e-9)
          fprintf(stderr, "PARTS wall  : down thread=%.3f s over a %.3f s span -> %.2f threads inside it; span is %.1f%% of the %.3f s region\n",
                  in2_tk_dn, sp, in2_tk_dn / sp, in2_tk_region > 0 ? 100.0 * sp / in2_tk_region : 0.0, in2_tk_region);
      fprintf(stderr, "PARTS conc  : peak threads inside one down call = %d (1 means the expert loop never ran them together)\n", in2_dn_max); }
    { double _tb = 0.0;
      for (int q = 0; q < IN2_TYPE_SLOTS; ++q) _tb += in2_ph_bytes[q];
      if (_tb > 0.0) fprintf(stderr, "\n    EXPW: %.1f G weight-elements touched by the grouped lane\n", _tb / 1e9); }
    if (getenv("IN2_COVERAGE")) {
        /* Widened: the expert slabs are 16/17/19/22, and reporting only 8/12/13/14/42 meant every run said "no coverage"
         * for the types that carry the whole MoE. */
        static const int tys[9] = { 8, 12, 13, 14, 16, 17, 19, 22, 42 };
        for (int k = 0; k < 9; ++k) {
            const int y = tys[k];
            const long v = wubu_vk_rows_ty[y], c = in2_cpu_rows_ty[y];
            if (v || c) fprintf(stderr, "\n    COVERAGE ty=%d rows_gpu=%ld rows_cpu=%ld gpu_share=%.1f%% cpu=%.2fs %.2f G elem/s",
                                y, v, c, 100.0 * (double) v / (double) (v + c),
                                in2_cpu_sec[y], in2_cpu_elems[y] / (in2_cpu_sec[y] > 0 ? in2_cpu_sec[y] : 1) / 1e9);
        }
        fprintf(stderr, "\n");
    }
    if (getenv("IN2_CARDN")) {
        extern long in2_cardn_card, in2_cardn_got, in2_cardn_zero, in2_cardn_calls;
        fprintf(stderr, "CARDN total: experts asked %ld, taken by card %ld (%.1f%%), cpu fallback %ld (%.1f%%), visits with none %ld/%ld\n",
                in2_cardn_got, in2_cardn_card, 100.0 * (double) in2_cardn_card / (in2_cardn_got ? (double) in2_cardn_got : 1),
                in2_cardn_got - in2_cardn_card,
                100.0 * (double) (in2_cardn_got - in2_cardn_card) / (in2_cardn_got ? (double) in2_cardn_got : 1),
                in2_cardn_zero, in2_cardn_calls);
    }
    if (getenv("IN2_MOE_W")) {
        const double tail = in2_moe_tail_sec;
        if (in2_dn_n) fprintf(stderr, "DNWSTAGE host staging for the card down: %.3fs over %ld layer-visits (%.0f us each)\n",
                               in2_dn_stage_s, in2_dn_n, 1e6 * in2_dn_stage_s / (double) in2_dn_n);
        const double all = tail + in2_moe_setup_sec;
        fprintf(stderr, "MOEW wall: moe total %.3fs = setup %.3fs (%.0f%%) + tail %.3fs | card visits %.3fs (%.1f%% of total) | "
                        "host-in-tail %.3fs (%.1f%%) | calls %ld | collect %.3fs over %ld (%.0f us each) | visit-minus-collect %.3fs\n",
                all, in2_moe_setup_sec, 100.0 * in2_moe_setup_sec / (all > 0 ? all : 1), tail,
                in2_w_card, 100.0 * in2_w_card / (all > 0 ? all : 1),
                tail - in2_w_card, 100.0 * (tail - in2_w_card) / (all > 0 ? all : 1), in2_moe_calls_all,
                in2_tk_coll, in2_coll_n, in2_coll_n ? 1e6 * in2_tk_coll / (double) in2_coll_n : 0.0,
                in2_w_card - in2_tk_coll);
    }
    fprintf(stderr, "PARTS macs  : ");
    for (int i = 0; i < 64; ++i) if (in2_ty_macs[i] > 0.0) fprintf(stderr, "ty%d=%.2fG ", i, in2_ty_macs[i] / 1e9);
    fprintf(stderr, "\n");
}

/* Public hook: the tool exits with _exit() to dodge the NVIDIA 615 teardown crash, which also skips any atexit
 * reporting. Anything that used to print at process exit must be callable explicitly before that. */
void wubu_inkling2_report(void);

static void in2_ph_dump(void)
{
    if (g_ph_on != 1) return;
    const double tot = g_ph[0] + g_ph[1] + g_ph[2] + g_ph[3] + g_ph[4] + g_ph[5];
    fprintf(stderr, "PHASE moe=%.3f nt_impl=%.3f matvec_impl=%.3f matvec_mt=%.3f quant_wrap=%.3f   (sum %.3f s)\n",
            g_ph[1], g_ph[4], g_ph[2], g_ph[0], g_ph[5], tot);
    fprintf(stderr, "PHASE_HEAD lm_head+logits=%.3f s\n", g_ph[3]);
    fprintf(stderr, "EXPGPU try=%lld nosym=%lld noraw=%lld nomap=%lld ok=%lld\n",
            g_eg_try, g_eg_nosym, g_eg_noraw, g_eg_nomap, g_eg_ok);
    fprintf(stderr, "PHASE_GPUQ calls=%lld time=%.3f\n", g_ph_qcalls, g_ph[3]);
    /* in2_phase[8] is filled by TKPH() at eight points in the layer and was never printed: the
     * instrumentation cost was paid on every token and the result thrown away. Labels follow the
     * array's own declaration (mix, q, kv, rel/sink, attn, gate/wo, resconv, mlp+moe). */
    {
        static const char *nm[8] = {"mix","q","kv","relsink","attn","gate_wo","resconv","mlp_moe"};
        double s8 = 0.0;
        fprintf(stderr, "PHASE_GPUGEMM calls=%ld card=%.3f s resid_hit=%ld resid_miss=%ld\n", in2_gpu_gemm_calls, in2_resid_hits, in2_resid_miss, in2_gpu_gemm_sec);
        fprintf(stderr, "PHASE8");
        for (int i = 0; i < 8; i++) { s8 += in2_phase[i]; fprintf(stderr, " %s=%.3f", nm[i], in2_phase[i]); }
        fprintf(stderr, "   (sum %.3f s)\n", s8);
        if (wubu_vk_stats) {
        long d = 0, h = 0, u = 0; double us = 0.0, ds = 0.0;
        wubu_vk_stats(&d, &h, &u, &us, &ds);
        fprintf(stderr, "VKLANE dispatch=%ld resident_hits=%ld uploads=%ld upload=%.3f s dispatch_time=%.3f s\n", d, h, u, us, ds);
    }
    fprintf(stderr, "Q8MAP map-hit=%ld read-miss=%ld (%s)\n", g_q8_map_hit, g_q8_map_miss,
            g_q8_map_miss > g_q8_map_hit ? "READS THE TENSOR EVERY CALL" : "mapped");
    fprintf(stderr, "Q14MAP map-hit=%ld read-miss=%ld (%s)\n", g_q14_hit, g_q14_miss,
                g_q14_miss > g_q14_hit ? "READS THE TENSOR EVERY CALL" : "mapped");
        fprintf(stderr, "Q14RATE calls=%ld nt/call=%.2f  %.1f GMAC total in %.3f s = %.1f GMAC/s  (kernel-only, ty==14) | map_ptr %.3f s (%.1f us/call)\n",
                g_q14_calls, g_q14_calls ? (double) g_q14_ntsum / (double) g_q14_calls : 0.0,
                g_q14_macs / 1e9, g_q14_sec, g_q14_sec > 0.0 ? g_q14_macs / g_q14_sec / 1e9 : 0.0,
                g_q14_map_sec, g_q14_calls ? g_q14_map_sec / g_q14_calls * 1e6 : 0.0);
        fprintf(stderr, "HEADCHUNK n_in=2304 n_out=8192: %ld calls, %.3f s total, %.2f ms/call, %.1f ms/token (8 gen tokens)\n",
                g_head_calls, g_head_sec, g_head_calls ? g_head_sec / g_head_calls * 1e3 : 0.0, g_head_sec / 8.0 * 1e3);
        fprintf(stderr, "Q14PRE pre-kernel %.3f s (%.1f us/call) -- impl entry to the ty==14 branch\n",
                g_q14_pre, g_q14_calls ? g_q14_pre / g_q14_calls * 1e6 : 0.0);
        fprintf(stderr, "Q14Q8 int8 route taken %ld times\n", g_q14_q8);
        fprintf(stderr, "Q14NEST calls inside an omp region: %ld / %ld (%.1f%%)  -> those run the row loop SERIAL\n",
                g_q14_nested, g_q14_calls, g_q14_calls ? 100.0 * (double) g_q14_nested / (double) g_q14_calls : 0.0);
        fprintf(stderr, "QSPLIT norm=%.3f mm=%.3f clip=%.3f  (gate=%.3f rms=%.3f rank=%d)\n",
                g_q_norm, g_q_mm, g_q_clip, g_q_gate, g_q_rms, g_q_rank);
        fprintf(stderr, "QSPLIT calls=%ld  (%.3f ms/call)\n", g_q_calls,
                g_q_calls ? g_q_mm * 1e3 / (double)g_q_calls : 0.0);
    }
    fprintf(stderr, "PHASE_EXPTYPE");
    for (int i = 0; i < IN2_TYPE_SLOTS; ++i) if (g_ph_exty[i] > 0.005 || g_ph_extyn[i] > 0) fprintf(stderr, " ty%d=%.3f/%ld", i, g_ph_exty[i], g_ph_extyn[i]);
    fprintf(stderr, "\n");
    fprintf(stderr, "PHASE_TYPE");
    for (int i = 0; i < 64; ++i) if (g_ph_ty[i] > 0.005 || g_ph_tyn[i] > 0) fprintf(stderr, " ty%d=%.3f/%ld", i, g_ph_ty[i], g_ph_tyn[i]);
    /* Bytes per value were a hand-written table (34/32, 66/256, 210/256, ...) -- a second statement of every block layout,
     * which is how a wrong entry can survive while the kernel is right. Ask gguf_reader for both halves instead. */
    double bpv[64]; for (int i = 0; i < 64; ++i) { const int e = gguf_block_elems(i);
        const int64_t bb = e > 0 ? gguf_raw_size(i, e) : 0; bpv[i] = (e > 0 && bb > 0) ? (double) bb / (double) e : 0.0; }
    { double tb=0.0;
      fprintf(stderr, "\n    PHASE_BYTES");
      for (int i = 0; i < 64; ++i) if (in2_ty_macs[i] > 0.0) { const double b=in2_ty_macs[i]*(bpv[i]>0?bpv[i]:1.06); tb+=b;
          fprintf(stderr, " ty%d=%.0fMB", i, b/1e6); }
      fprintf(stderr, "  TOTAL=%.1f GB over the run\n", tb/1e9); }
    fprintf(stderr, "\n    PHASE_RATE");
    for (int i = 0; i < 64; ++i)
        if (g_ph_ty[i] > 0.005 && in2_ty_macs[i] > 0.0)
            fprintf(stderr, " ty%d=%.1fG/s", i, in2_ty_macs[i] / g_ph_ty[i] / 1e9);
    fprintf(stderr, "\n");
}

in2_ph_scope in2_ph_enter(int idx)
{
    in2_ph_scope s; s.idx = idx; s.t0 = 0.0;
    if (g_ph_on < 0) {
        g_ph_on = getenv("IN2_PHASE") != NULL;
        if (g_ph_on) atexit(in2_ph_dump);
        if (getenv("IN2_PARTS")) atexit(in2_parts_dump);
    }
    if (g_ph_on != 1) return s;
    /* Master thread only. g_ph is global while the depth counter is __thread, so letting every worker accumulate made
     * the sum (2.082 s) exceed the wall (1.18 s) -- impossible on a critical path. Counting only thread 0 measures the
     * path the token actually takes, including its wait at each barrier. */
    if (omp_get_thread_num() != 0) { g_ph_depth++; return s; }
    if (g_ph_depth == 0) s.t0 = omp_get_wtime();
    g_ph_depth++;
    return s;
}

/* IN2_PH_SCOPE: seam header (leaf 7) */



/* The attention helpers (attn_dot/accum, matvec, shortconv, l2_clip, rel_bias, dequant_slice,
 * softcap, expert_act, router, softmax_sink) live in in2_attn.c; declared in in2_fwd_internal.h. */



/* Depth mix over [block_states; partial]: one learned query per requested output.
 * With n_blocks == 0 and n_q == 1 this is exactly an unweighted RMS norm, which is why layer 0's
 * mlp_input (and every layer's mlp_input before any block has been banked) is a norm in disguise. */
/* blocks holds n_blocks entries, each a SEQUENCE of positions: entry i, position pos_off/d, lives at
 * blocks + i*block_stride + pos_off. For a single token block_stride == d and pos_off == 0, which is the
 * only case the earlier version supported. */
/* mix/message/shortconv + in2_layer_full: in in2_layer.c (leaf 11); in2_mix_t/in2_gate_sec externs in in2_fwd_internal.h. */

/* ---------------------------------------------------------------------------------------------------------------
 * in2_matvec_quant_rows -- one expert (or any tensor slab) against SEVERAL tokens at once.
 *
 * Why this exists: prefill is measured bandwidth-bound at ~2.6-3.7 GB of expert weights per prompt token, because the
 * MoE visits one token at a time and in2_matvec_quant always calls in2_gemv_rows with nt = 1. Routing on a 330-token
 * prompt puts 2640 (token, expert) pairs into 117 experts (avg 22.56, max 191), so reading each expert once and
 * applying it to its whole group cuts weight traffic 22.6x at that length. This is the entry that makes that call
 * possible; in2_gemv_rows already carries the rows-outside/tokens-inside loop, so no new arithmetic is introduced and
 * each (o,t) product keeps the same operand order as the nt = 1 call -- the result is bit-identical.
 *
 * Y is nt rows of n_out floats, token-major (Y[t*n_out + o]), which is the layout in2_gemv_rows writes. A different
 * ystride is rejected rather than silently mis-strided.
 * --------------------------------------------------------------------------------------------------------------- */
/* The grouped kernel never called in2_tot_add, so every MAC routed through it was missing from the only MAC counter the
 * engine had -- and a measurement of "identical work" that cannot see this path is not a measurement of the work. Counted. */
long long in2_rows_calls, in2_rows_macs, in2_rows_nt_sum;
int in2_matvec_quant_rows(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t elem_off,
                          const float *X, int nt, int n_out, int n_in, float *Y, int ystride)
{
    if (!t || !t->info || !X || !Y || nt <= 0 || n_out <= 0 || n_in <= 0) return -1;
    if (ystride != n_out) return -1;
    if (nt == 1) return in2_matvec_quant(ctx, t, elem_off, X, n_out, n_in, Y);

    { const long long m = (long long) nt * n_out * n_in;
      #pragma omp atomic
      ++in2_rows_calls;
      #pragma omp atomic
      in2_rows_macs += m;
      #pragma omp atomic
      in2_rows_nt_sum += nt; }
    const int ty = t->info->ggml_type;
    in2_dot_row_fn dot = NULL;
    switch (ty) {
        case 19: dot = in2_dot_iq1s_f32;   break;   /* the expert gate_up/down format */
        case 22: dot = in2_dot_iq2s_f32;   break;
        case 16: dot = in2_dot_iq2_xxs_f32; break;
        case 23: dot = in2_dot_iq4_xs_f32; break;
        default: return -1;                         /* no multi-token dot for this type yet -- caller falls back */
    }
    const int64_t rb = gguf_raw_size(ty, n_in);
    if (rb <= 0) return -1;
    const int64_t bo = (elem_off == 0) ? 0 : gguf_raw_size(ty, elem_off);
    if (bo < 0) return -1;
    wubu_in2_tensor_t sh = *t;
    sh.file_offset = t->file_offset + bo;
    const unsigned char *src = wubu_inkling2_map_ptr(ctx, &sh);
    if (!src) return -1;
    /* The lane's resident matvec already accepts up to VK_MULTI_MAX (8) tokens per submission (wubu_vk_matvec_multi, the
     * signature the ty==14 tiled path uses). Offering the batch to it is the whole "batching gap": the entry can take 8,
     * the engine sends 1. Opt-in per call site so a declining or inexact lane can never silently replace the CPU path. */
    if (nt > 1 && nt <= 8 && wubu_vk_matvec_multi && getenv("IN2_ROWS_GPU")) {
        const int lane = wubu_vk_matvec_multi((long long) sh.file_offset, src, ty, n_out, n_in, X, nt, Y);
        static int said = 0;
        if (!said) { said = 1; fprintf(stderr, "ROWS GPU lane rc=%d ty=%d nt=%d n_out=%d n_in=%d\n", lane, ty, nt, n_out, n_in); }
        if (lane) return WUBU_INKLING2_OK;
    }
    in2_gemv_rows(nt, n_in, n_out, rb, src, X, Y, dot, ty);
    return WUBU_INKLING2_OK;
}

void wubu_inkling2_report(void) { in2_ph_dump(); }

/* Runs from the DQ report path, which is inside the measured loop and always executes. */
void in2_dump_counters(void)
{
    extern long g_vk_subs, g_vk_waits;
    extern double in2_cpu_sec[64];
    long tot = 0;
    for (int y = 0; y < 64; ++y) tot += in2_cpu_rows_ty[y];
    {
        extern double in2_vk_wait_us(void);
        extern long g_iq_slot[5];
        extern long wubu_vk_rows_ty[64];
        const double w = in2_vk_wait_us();
        {
            extern long g_nvfp4_calls, g_nvfp4_elems;
            fprintf(stderr, "CENSUS nvfp4 calls=%ld elems=%ld avg_len=%.0f\n",
                    g_nvfp4_calls, g_nvfp4_elems, g_nvfp4_calls ? (double) g_nvfp4_elems / (double) g_nvfp4_calls : 0.0);
        }
        fprintf(stderr, "CENSUS iq_slot 16=%ld 17=%ld 19=%ld 22=%ld 42=%ld nvfp4_40=%ld\n",
                g_iq_slot[0], g_iq_slot[1], g_iq_slot[2], g_iq_slot[3], g_iq_slot[4], g_iq_slot[6]);
        for (int y = 0; y < 64; ++y)
            if (wubu_vk_rows_ty[y]) fprintf(stderr, "    CENSUS vk_rows ty=%2d rows=%ld\n", y, wubu_vk_rows_ty[y]);
        fprintf(stderr, "CENSUS cpu_rows_total=%ld vk_subs=%ld vk_waits=%ld wait_wall=%.2fs per_rt=%.0fus\n",
                tot, g_vk_subs, g_vk_waits, w / 1e6, g_vk_waits ? w / (double) g_vk_waits : 0.0);
    }
    for (int y = 0; y < 64; ++y)
        if (in2_cpu_rows_ty[y])
            fprintf(stderr, "    CENSUS ty=%2d rows=%ld cpu=%.2fs\n", y, in2_cpu_rows_ty[y], in2_cpu_sec[y]);
}
