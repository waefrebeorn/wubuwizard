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
static double g_q_norm, g_q_mm, g_q_clip;
static double g_q_gate, g_q_rms;   /* inside the input-preparation block: the message gate vs the norm */
static int g_q_rank;
static long g_q_calls;   /* how many matvec calls the q phase actually issues -- counted, not assumed */
static clock_t _tk;    /* file scope so the phase macro works in every layer body */

/* in2_now() lives in in2_probe.c (declared in in2_fwd_internal.h); the TKPH macro below uses it. */
static double _tkh;    /* high-res companion to _tk */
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
    if (!getenv("IN2_MOE_GPU")) return -1;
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
        const int nbk = d / in2_blk_elems(16);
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
                                for (int i = 0; i < in2_blk_elems(GGML_TYPE_Q8_0); ++i) xd[b * in2_blk_elems(GGML_TYPE_Q8_0) + i] = (float) qb[b].qs[i] * qb[b].d;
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
                                    const int nbq = d / in2_blk_elems(GGML_TYPE_Q8_0);
                                    block_q8_K *qb = (block_q8_K *) malloc(sizeof(block_q8_K) * (size_t) nbq);
                                    float *xr = (float *) malloc(sizeof(float) * (size_t) d);
                                    float *ref2 = (float *) malloc(sizeof(float) * (size_t) (2 * DFF));
                                    if (qb && xr && ref2) {
                                        quantize_row_q8_K(x + (size_t) t * d, qb, d);
                                        for (int i = 0; i < d; ++i)
                                            xr[i] = (float) qb[i / in2_blk_elems(GGML_TYPE_Q8_0)].qs[i % in2_blk_elems(GGML_TYPE_Q8_0)] * qb[i / in2_blk_elems(GGML_TYPE_Q8_0)].d;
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
                } else if (getenv("IN2_MOE_GPU") &&
                    in2_moe_gpu_gate_up(ctx, &L->gate_up, (int64_t)e * 2 * DFF * d, x + (size_t)t * d, 1, 2 * DFF, d, gk,
                                        L->gate_up.info ? L->gate_up.info->ggml_type : -1) == 0) {
                    /* the card produced gk */
                } else if (in2_matvec_quant(ctx, &L->gate_up, (int64_t)e * 2 * DFF * d,
                                     x + (size_t)t * d, 2 * DFF, d, gk) != WUBU_INKLING2_OK) { *bad = 1; return; }
                { const double _d1 = in2_now() - _kt; _kt = in2_now();
                  #pragma omp atomic
                  in2_tk_gu += _d1; }
                for (int i = 0; i < 2 * DFF; ++i) gk[i] *= gsc;
                in2_expert_act(gk, gk + DFF, DFF, ak);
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
    if (!gbase || grows <= 0 || grows > 320 * 1024) return 0;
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
        const int rc = wubu_vk_moe_chain(gid, gbase, ty, (int) grows, d, idx, got, 2 * DFF, x, sc, DFF, 2 * DFF,
                                         L->down.info ? L->down.info->ggml_type : 42,
                                         (int64_t) L->down.file_offset, dbase, dn_rows, d, eo);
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
        if (vbase && vrows > 0 && vrows <= 320 * 1024 &&
            (split ? wubu_vk_iq_group_begin(vid, vbase, ty, (int) vrows, d, idx, n_card, n_out, x)
                   : wubu_vk_iq_group(vid, vbase, ty, (int) vrows, d, idx, got, n_out, x, G))) {
            in2_moe_card_n = n_card;
            in2_moe_card_open = split;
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
static void *in2_gpu_batch_res_fn;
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
static double g_ap[3];          /* 0 = key loop (gather + dot + bias), 1 = softmax, 2 = accumulate */
static int    g_ap_on = -1, g_ap_armed;
static void in2_ap_report(void)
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
static void in2_region_tick(int id)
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

int in2_layer_sliding(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                      int il, float *h, int n_tok, int pos0, const float *blocks, int n_blocks,
                      const float *msgs, const int *pos)
{
    const wubu_in2_layer_t *L = &m->layer[il];
    if (getenv("IN2_LAYERWHY")) {
        static long c;
        if ((c++ % 500) == 0) fprintf(stderr, "LAYERWHY sliding calls=%ld il=%d n_tok=%d\n", c, il, n_tok);
    }
    /* Same contract as the full-attention path: pos == NULL means the contiguous batch (pos0 + t) that every
     * existing caller produces; a non-NULL array is one absolute position per token, for several sequences
     * sharing one cache. The non-cache recompute path indexes the batch buffer as (j - pos0), which only makes
     * sense contiguously, so a disjoint batch is served from the cache. */
    #define POS(t) (pos ? (pos)[(size_t)(t)] : (pos0 + (t)))
    int _maxp = pos0 + (n_tok > 0 ? n_tok - 1 : 0);
    if (pos) { for (int _t = 0; _t < n_tok; ++_t) if (pos[_t] > _maxp) _maxp = pos[_t]; }
    const int d = cfg->d_model, NH = cfg->n_head, NKV = cfg->n_kv_head, HD = cfg->head_dim;
    const float eps = cfg->rms_eps;

    const int DBG = getenv("IN2_DEBUG") != NULL;
    /* Timer origin for the phase split. It MUST be set at function entry: it was previously set further down,
     * after the first TKPH had already fired, so the "mix" phase was timing the PREVIOUS layer's uninstrumented
     * tail and reporting 81% of layer time for code that measured 0.000 s when instrumented directly. */
    _tk = clock(); _tkh = in2_now();
    float *an = in2_tensor_to_f32(ctx, &L->attn_norm, NULL);
    if (!an) { if (DBG) fprintf(stderr, "[L%d] attn_norm failed\n", il); return WUBU_INKLING2_ERR_IO; }
    in2_region_tick(1); if (DBG) fprintf(stderr, "[L%d] step1 ok\n", il);

    /* 0. attention_input: the depth mix that runs on every layer above 0 (blk.0 has no attn_res_query).
     *    The layer was previously norming the raw hidden state and skipping this entirely, which is why
     *    the sliding and full layers disagreed about what they were looking at. */
    const double _al0 = in2_now();
    float *mixh = (float *)calloc((size_t)n_tok * d, sizeof(float));
    in2_alloc_sec += (in2_now() - _al0);
    if (!mixh) { free(an); return WUBU_INKLING2_ERR_IO; }
    const double _a0 = in2_now();
    /* Borrowed rather than copied: in2_mix takes const float*, so the dequant cache's own buffer is usable
     * directly and the pointer must not be freed here. MEASURED SIZE: this tensor is 2304 floats (9 KB), not
     * the 2304x2304 matrix an earlier comment claimed - reading the GGUF header shows dims=[2304] type=0 for
     * blk.N.attn_res_query.weight. The change is therefore neutral in time (~3.00 vs 3.03 tok/s); it is kept
     * only because it removes the per-visit allocation. */
    const float *arq = in2_tensor_borrow(ctx, &L->attn_res_q);
    in2_arq_sec += (in2_now() - _a0); in2_arq_calls++;
    if (arq && il > 0) {
        /* At a boundary the reference banks this layer's input between the two mixes, so the
         * attention_input mix must exclude the entry the caller has already appended, while the
         * mlp_input mix below must include it. */
        const int n_attn = (cfg->attn_res_block > 0 && il % cfg->attn_res_block == 0)
                         ? n_blocks - 1 : n_blocks;
        for (int t = 0; t < n_tok; ++t) {
            const double _m0 = in2_now();
            in2_mix(blocks, n_attn, n_tok * d, t * d, h + (size_t)t * d, arq, 1, d, eps,
                    mixh + (size_t)t * d);
            in2_mixfn_sec += (in2_now() - _m0);
        }
    } else {
        memcpy(mixh, h, sizeof(float) * (size_t)n_tok * d);
    }
    if ((il == 1 || il == 5) && getenv("IN2_DUMP_FULLMIX")) {
        /* blk.5 is the first full layer: its mix takes THREE queries, a path blk.1 never exercises */
        char mp[512]; snprintf(mp, sizeof mp, "%s/L%02d_mix.bin", getenv("IN2_DUMP_FULLMIX"), il);
        FILE *mf = fopen(mp, "wb");
        if (mf) { fwrite(mixh, sizeof(float), (size_t)n_tok * d * 3, mf); fclose(mf); }
    }
    if (il == 1 && getenv("IN2_DUMP_MIX")) {
        FILE *mf = fopen(getenv("IN2_DUMP_MIX"), "wb");
        if (mf) { fwrite(mixh, sizeof(float), (size_t)n_tok * d, mf); fclose(mf); }
    }
    if (il == cfg->loop_core_start && getenv("IN2_DUMP_CTRL")) {
        /* blk.6's four ctrl triples, so the gate formula can be solved against the reference numerically */
        static const char *_nm[4] = { "attn", "k", "v", "mlp" };
        (void)_nm;
        char _p[512];
        for (int s = 0; s < 4; ++s) {
            static const char *part[3] = { "down", "forget", "gain" };
            for (int q = 0; q < 3; ++q) {
                wubu_in2_tensor_t *tt = (q == 0) ? &((wubu_in2_layer_t *)L)->loop_down[s]
                                      : (q == 1) ? &((wubu_in2_layer_t *)L)->loop_forget[s]
                                                 : &((wubu_in2_layer_t *)L)->loop_gain[s];
                int64_t nn = 0;
                float *vv = in2_tensor_to_f32(ctx, tt, &nn);
                if (!vv) continue;
                snprintf(_p, sizeof _p, "%s/ctrl_%d_%s.bin", getenv("IN2_DUMP_CTRL"), s, part[q]);
                FILE *_f = fopen(_p, "wb");
                if (_f) { fwrite(vv, sizeof(float), (size_t)nn, _f); fclose(_f); }
                free(vv);
            }
        }
        /* the k/v short-conv kernels, to test whether the conv state is zeroed per pass */
        {
            float *kc = in2_tensor_to_f32(ctx, &((wubu_in2_layer_t *)L)->k_conv, NULL);
            float *vc = in2_tensor_to_f32(ctx, &((wubu_in2_layer_t *)L)->v_conv, NULL);
            if (kc) { FILE *_f = in2_dumpf("ctrl_kconv.bin");
                      if (_f) { fwrite(kc, sizeof(float), 4u * 1024u, _f); fclose(_f); } free(kc); }
            if (vc) { FILE *_f = in2_dumpf("ctrl_vconv.bin");
                      if (_f) { fwrite(vc, sizeof(float), 4u * 1024u, _f); fclose(_f); } free(vc); }
        }
    }

    if (il == cfg->loop_core_start && getenv("IN2_DUMP_MSG2")) {
        /* the true depth-mix output, before any gate overwrites mixh (slot 3 reuses the buffer) */
        static int _vm = 0;
        char _p[512];
        snprintf(_p, sizeof _p, "%s/mix_v%d.bin", getenv("IN2_DUMP_MSG2"), _vm++);
        FILE *_f = fopen(_p, "wb");
        if (_f) { fwrite(mixh, sizeof(float), (size_t)n_tok * d, _f); fclose(_f); }
    }

    TKPH(0);
    const double _qn0 = in2_now();
    /* 1. attn_norm applied to the mixed state. In passes after the first, q/k/v each get their own
     *    message-gated input and the same norm is applied to all three (the reference uses one
     *    input_layernorm for sliding layers, unlike the full layers' three). */
    float *xn = (float *)calloc((size_t)n_tok * d, sizeof(float));
    float *xkk = (float *)calloc((size_t)n_tok * d, sizeof(float));
    float *xvv = (float *)calloc((size_t)n_tok * d, sizeof(float));
    if (msgs) {
        float *g_k = getenv("IN2_DUMP_MSG2") ? (float *)calloc((size_t)n_tok * d, sizeof(float)) : NULL;
        /* One scratch buffer for the whole block. This used to calloc and free d floats per slot per token --
         * three alloc/free pairs on every visit, in the same loop where the weights above were already made
         * borrowed because copying them was waste. in2_message_gate and the memcpy path both write all of d. */
        g_q_rank = cfg->loop_gate_rank;
        float *gated_scratch = (float *)calloc((size_t)d, sizeof(float));
        if (!gated_scratch) { free(xn); free(xkk); free(xvv); return WUBU_INKLING2_ERR_IO; }
        for (int s = 0; s < 3; ++s) {   /* slot 3 (mlp) is gated later, on the MLP depth mix, not on mixh */
            /* Borrowed: read-only message-gate weights, previously copied and freed per visit. */
            const float *dw = in2_tensor_borrow(ctx, &L->loop_down[s]);
            const float *fw = in2_tensor_borrow(ctx, &L->loop_forget[s]);
            const float *gw = in2_tensor_borrow(ctx, &L->loop_gain[s]);
            if (s == 0 && getenv("IN2_GATE_DUMP")) { static int _sd; if (!_sd) { _sd = 1;
                const wubu_in2_tensor_t *_t[3] = { &L->loop_down[0], &L->loop_forget[0], &L->loop_gain[0] };
                fprintf(stderr, "GATE_TY down=%d forget=%d gain=%d (f32 dequant = 1.12 MB each at rank 64)\n",
                        _t[0]->info ? (int)_t[0]->info->ggml_type : -1,
                        _t[1]->info ? (int)_t[1]->info->ggml_type : -1,
                        _t[2]->info ? (int)_t[2]->info->ggml_type : -1); } }
            float *dst = (s == 0) ? xn : (s == 1 ? xkk : xvv);
            for (int t = 0; t < n_tok; ++t) {
                float *gated = gated_scratch;
                const double _gm0 = in2_now();
                if (dw && fw && gw) in2_message_gate(mixh + (size_t)t * d, msgs + ((size_t)t * 4 + s) * d, dw, fw, gw,
                                                     d, cfg->loop_gate_rank, eps, gated);
                else                memcpy(gated, mixh + (size_t)t * d, sizeof(float) * d);
                if (g_k && s == 1) memcpy(g_k + (size_t)t * d, gated, sizeof(float) * d);
                /* IN2_DUMP_QDIR: the oracle's `loop_q_in` is exactly this -- the control() output for slot 0 BEFORE
                 * the input norm. Passes 2 and 3 are the wrong ones, and this seam exists on both sides only for them,
                 * which is the reference saying where to look. */
                if (s == 0 && getenv("IN2_DUMP_QDIR")) {
                    char pl[600];
                    snprintf(pl, sizeof pl, "%s/blk.%d.v%d.loop_q_in.bin", getenv("IN2_DUMP_QDIR"), il, g_visit);  /* vvis is declared below; g_visit is its source */
                    FILE *lf = fopen(pl, "ab");
                    if (lf) { fwrite(gated, sizeof(float), (size_t)d, lf); fclose(lf); }
                }
                if (omp_get_thread_num() == 0) g_q_gate += in2_now() - _gm0;
                const double _gr0 = in2_now();
                in2_rmsnorm(gated, an, d, eps, dst + (size_t)t * d);
                if (omp_get_thread_num() == 0) g_q_rms += in2_now() - _gr0;
            }
            
        }
        free(gated_scratch);
        if (g_k && il == cfg->loop_core_start) {
            static int _vg = 0;
            char _p[512];
            snprintf(_p, sizeof _p, "%s/gate_k_v%d.bin", getenv("IN2_DUMP_MSG2"), _vg++);
            FILE *_f = fopen(_p, "wb");
            if (_f) { fwrite(g_k, sizeof(float), (size_t)n_tok * d, _f); fclose(_f); }
        }
        free(g_k);
    } else {
        for (int t = 0; t < n_tok; ++t) {
            in2_rmsnorm(mixh + (size_t)t * d, an, d, eps, xn + (size_t)t * d);
            memcpy(xkk + (size_t)t * d, xn + (size_t)t * d, sizeof(float) * d);
            memcpy(xvv + (size_t)t * d, xn + (size_t)t * d, sizeof(float) * d);
        }
    }

    if (omp_get_thread_num() == 0) g_q_norm += in2_now() - _qn0;
    /* 2. q: project, scale+clip per head. */
    const int qdim = NH * HD, kdim = NKV * HD;
    if (il == cfg->loop_core_start && getenv("IN2_DUMP_MSG2")) {
        /* one file per visit of the first core layer: visit 2 is loop pass 2 (the first pass with messages) */
        static int _v6 = 0;
        char _p[512];
        snprintf(_p, sizeof _p, "%s/il6_v%d.bin", getenv("IN2_DUMP_MSG2"), _v6++);
        FILE *_f = fopen(_p, "wb");
        if (_f) {
            fwrite(mixh, sizeof(float), (size_t)n_tok * d, _f);                 /* the 1-query depth mix */
            if (msgs) fwrite(msgs, sizeof(float), (size_t)n_tok * 4 * d, _f);   /* 4 role messages per token */
            fwrite(xn, sizeof(float), (size_t)n_tok * d, _f);                   /* gated+normed q input */
            fwrite(xkk, sizeof(float), (size_t)n_tok * d, _f);                  /* gated+normed k input */
            fwrite(xvv, sizeof(float), (size_t)n_tok * d, _f);                  /* gated+normed v input */
            fclose(_f);
        }
    }
    if (!g_kv && in2_kv_enabled()) {
        /* Real sizing. Sliding layers never look past EXT keys, so the ring holds EXT rows per visit:
         * 72 x 1024 x 1024 x 4 B x 2 = 604 MB, which is the honest cost of a 1024-token window on this model.
         * IN2_KV_POS lowers it for short-context work. */
        static in2_kv_t boot;
        const char *pz = getenv("IN2_KV_POS");
        const int ctx  = pz ? atoi(pz) : 1024;
        /* PER-VISIT CAPACITY. IN2_KV_TRACE puts full attention at visits 5,11,17,23,29,35,41,47 only - every other
         * visit is sliding and can never read past cfg->swa_window (1024 in this model). Allocating `ctx` rows for all
         * 72 visits, as this line used to, is what made a long context unaffordable: 72 x 1M x 1024 x 4 B x 2 = 603 GB
         * for a 1M context. Sized per visit the same context is 8 x 1M x 1024 x 8 B = 68.7 GB in f32, and the 64
         * sliding visits stay at 1024 rows forever (0.5 GB). The layer rule is the same one is_full_attn_layer uses,
         * restated here because the cache is built before the model is loaded. */
        const int swa = cfg->swa_window > 0 ? cfg->swa_window : 1024;
        const int rb  = cfg->attn_res_block > 1 ? cfg->attn_res_block : 6;
        int *rows = (int *)malloc(72 * sizeof(int));
        if (rows) {
            for (int v = 0; v < 72; ++v)
                rows[v] = (v < 48 && (v % rb) == (rb - 1)) ? ctx : (swa < ctx ? swa : ctx);
            if (in2_kv_init_pervisit(&boot, 72, kdim, swa, rows) == 0) {
                g_kv = &boot; g_kv_window = swa;
                g_streams[g_stream_cur].kv  = &boot;
                g_streams[g_stream_cur].base = 0;
                fprintf(stderr, "KV    ctx=%d rows/visit: %d full x %d + %d sliding x %d = %.1f MB\n",
                        ctx, 8, ctx, 64, swa, (double) in2_kv_bytes(&boot) / 1048576.0);
            }
            free(rows);
        }
    }
    if (!g_streams[g_stream_cur].kv2 && in2_kv_enabled()) {   /* per stream, not per process */
        /* The residual and MoE convs only ever need the last three rows, so this record is a 3-row window per
         * visit rather than a position ring: 72 x 3 x 2304 x 4 B x 2 = 4 MB, against 1.36 GB if it were sized
         * like the K/V cache. */
        in2_kv_t *boot2 = &g_boot2[g_stream_cur];
        if (in2_kv_init(boot2, 72, d, 3, 3) == 0) { g_kv2 = boot2; g_streams[g_stream_cur].kv2 = boot2; }
    }
    /* pinned for the whole layer: the store advances g_visit at the end, so attention must not re-read it or it
     * would attend to the next visit's empty rows */
    const int vvis = g_visit;
    if (il == 6 && getenv("IN2_VTRACE")) fprintf(stderr, "VISIT il=6 vvis=%d pos0=%d ntok=%d\n", vvis, pos0, n_tok);
    if (il == 6) in2_pool_stats("visit");   /* per-visit allocator growth: names the phase, not the theory */
    float *qcl = in2_tensor_to_f32(ctx, &L->q_clip, NULL);
    float *q = (float *)calloc((size_t)n_tok * qdim, sizeof(float));
    if (!q) { if (DBG) fprintf(stderr, "[L%d] q alloc failed\n", il);
        free(an); free(xn); free(qcl); free(q); return WUBU_INKLING2_ERR_IO; }
    in2_region_tick(2); if (DBG) fprintf(stderr, "[L%d] step2 ok (qcl=%p)\n", il, (void*)qcl);
    const double _qm0 = in2_now();
    g_q_calls++;
    if (getenv("IN2_Q_DUMP")) { static int said;
        if (!said) { said = 1;
            fprintf(stderr, "Q_WQ ty=%d n_in=%d n_out=%d n_tok=%d il=%d thr=%d in_par=%d maxthr=%d\n",
                    L->wq.info ? (int) L->wq.info->ggml_type : -1,
                    d, qdim, n_tok, il, omp_get_thread_num(), omp_in_parallel(), omp_get_max_threads()); } }
    /* NTBENCH: does one n_tok=3 pass cost less than three n_tok=1 passes on the same weights? The dense path reads
     * every weight 2.99 times a token (2079 MB against 696 MB), so this is the measurement that decides whether batching
     * the three slots is worth a layer-loop refactor. Same tensor, same shapes, same kernel. */
    if (getenv("IN2_NTBENCH")) {
        static int _ntb_done;
        if (!_ntb_done) {
            _ntb_done = 1;
            const int _nt = 3;
            float *_x3 = malloc(sizeof(float) * (size_t) _nt * (size_t) d);
            float *_y1 = malloc(sizeof(float) * (size_t) qdim);
            float *_y3 = malloc(sizeof(float) * (size_t) _nt * (size_t) qdim);
            if (_x3 && _y1 && _y3) {
                for (size_t _i = 0; _i < (size_t) _nt * (size_t) d; ++_i)
                    _x3[_i] = (float) (((_i * 2654435761u) % 1000u) - 500) / 1000.0f;
                const double _a0 = in2_now();
                for (int _r = 0; _r < _nt; ++_r) in2_matvec_nt(ctx, &L->wq, _x3 + (size_t) _r * d, 1, d, qdim, _y1);
                const double _a1 = in2_now();
                in2_matvec_nt(ctx, &L->wq, _x3, _nt, d, qdim, _y3);
                const double _a2 = in2_now();
                double _er = 0.0;
                for (int _j = 0; _j < qdim; ++_j) {
                    const double _dv = fabs((double) _y3[(size_t) (_nt - 1) * qdim + _j] - (double) _y1[_j]);
                    if (_dv > _er) _er = _dv;
                }
                fprintf(stderr, "NTBENCH three nt=1: %.1f us   one nt=3: %.1f us   speedup %.2fx   max|d| last row %.3e\n",
                        (_a1 - _a0) * 1e6, (_a2 - _a1) * 1e6, (_a1 - _a0) / (_a2 - _a1), _er);
            }
            free(_x3); free(_y1); free(_y3);
        }
    }

    if (in2_matvec_nt(ctx, &L->wq, xn, n_tok, d, qdim, q) != WUBU_INKLING2_OK) {
        free(an); free(xn); free(qcl); free(q); return WUBU_INKLING2_ERR_IO;
    }
    if (omp_get_thread_num() == 0) g_q_mm += in2_now() - _qm0;
    /* Before the scale+clip, on request. The reference records its q seam at some point around here and the
     * post-clip dump cannot say WHICH: the two candidate vectors have similar norms (32.61 vs 32.62), so a
     * mismatch of 1.6% looks identical to a mispaired seam. Writing both lets the seam be validated instead of
     * assumed -- if the pre-clip vector is the one that matches, every divergence measured post-clip is suspect. */
    if (il == (getenv("IN2_DUMP_QLAYER") ? atoi(getenv("IN2_DUMP_QLAYER")) : 1) && getenv("IN2_DUMP_Q_PRE")) {
        FILE *pf = fopen(getenv("IN2_DUMP_Q_PRE"), "wb");
        if (pf) { fwrite(q, sizeof(float), (size_t)n_tok * qdim, pf); fclose(pf); }
    }
    const double _qc0 = in2_now();
    for (int t = 0; t < n_tok; ++t)
        in2_l2_clip(q + (size_t)t * qdim, qcl, NH, HD, 22.6274166f);
    if (omp_get_thread_num() == 0) g_q_clip += in2_now() - _qc0;
    /* The layer used to be hardcoded to 1, which made the q seam unmeasurable at the one layer that matters:
     * layer 0 is where the layer-wise comparison says the 1% gap is born. IN2_DUMP_QLAYER picks it; the
     * default stays 1 so every recorded run keeps meaning what it meant. */
    /* IN2_DUMP_QDIR=<dir>: post-clip q per (layer, visit), appended across calls, in the oracle's own vocabulary
     * (`blk.<V>.q`, shape [tokens, heads, head_dim]). IN2_DUMP_Q above overwrites a single file, so it only ever
     * kept the last forward -- unusable for a per-pass, per-token comparison, which is exactly what the layer-6
     * decode question needs. */
    if (getenv("IN2_DUMP_QDIR")) {
        char pq[600];
        snprintf(pq, sizeof pq, "%s/blk.%d.v%d.q.bin", getenv("IN2_DUMP_QDIR"), il, vvis);
        FILE *qf = fopen(pq, "ab");
        if (qf) { fwrite(q, sizeof(float), (size_t)n_tok * qdim, qf); fclose(qf); }
    }
    if (il == (getenv("IN2_DUMP_QLAYER") ? atoi(getenv("IN2_DUMP_QLAYER")) : 1) && getenv("IN2_DUMP_Q")) {
        FILE *qf = fopen(getenv("IN2_DUMP_Q"), "wb");
        if (qf) {
            fwrite(xn, sizeof(float), (size_t)n_tok * d, qf);        /* attn-normed input */
            fwrite(q,  sizeof(float), (size_t)n_tok * qdim, qf);     /* post-clip q */
            fclose(qf);
        }
    }

    TKPH(1);
    /* 3. k, v: project, static short conv, then bare L2 clip (k) / unweighted rms (v). */
    /* Wk/Wv used to be materialised here as full float matrices and then never read - the projections call
     * in2_matvec_nt on the tensors directly. At 1024x2304 that is 9.4 MB x 2 per layer visit, ~750 MB of dead
     * memcpy per decode token (and, since neither was in the free list, a leak of the same size). */
    float *kc = in2_tensor_to_f32(ctx, &L->k_conv, NULL);
    float *vc = in2_tensor_to_f32(ctx, &L->v_conv, NULL);
    float *kraw = (float *)calloc((size_t)n_tok * kdim, sizeof(float));
    float *vraw = (float *)calloc((size_t)n_tok * kdim, sizeof(float));
    float *kt = (float *)calloc((size_t)n_tok * kdim, sizeof(float));
    float *vt = (float *)calloc((size_t)n_tok * kdim, sizeof(float));
    float *k = (float *)calloc((size_t)n_tok * kdim, sizeof(float));
    float *v = (float *)calloc((size_t)n_tok * kdim, sizeof(float));
    int rc = WUBU_INKLING2_OK;
    if (!kc || !vc || !kraw || !vraw || !kt || !vt || !k || !v) rc = WUBU_INKLING2_ERR_IO;
    extern double in2_wall_now(void);
    const double _kp0 = in2_wall_now();
    if (rc == WUBU_INKLING2_OK) {
        if (in2_matvec_nt(ctx, &L->wk, xkk, n_tok, d, kdim, kraw) != WUBU_INKLING2_OK) rc = WUBU_INKLING2_ERR_IO;
        else if (in2_matvec_nt(ctx, &L->wv, xvv, n_tok, d, kdim, vraw) != WUBU_INKLING2_OK) rc = WUBU_INKLING2_ERR_IO;
    }
    in2_kvproj_sec += in2_wall_now() - _kp0;
    const double _kc0 = in2_wall_now();
    if (rc == WUBU_INKLING2_OK) {
        if (g_kv) {
            /* Cache mode: conv each row against the cached raw neighbours and push the raw row immediately, so
             * the next row in this same batch sees it. The batch conv cannot do this - it only knows the rows it
             * was handed, so a single new position would pad the first taps with zeros. */
            for (int t = 0; t < n_tok; ++t) {
                in2_kv_conv_row(in2_kv_hist_k(g_kv, vvis, 3), kraw + (size_t)t * kdim, kdim, kc, 4, kt + (size_t)t * kdim);
                in2_kv_conv_row(in2_kv_hist_v(g_kv, vvis, 3), vraw + (size_t)t * kdim, kdim, vc, 4, vt + (size_t)t * kdim);
                in2_kv_store_raw(g_kv, vvis, kraw + (size_t)t * kdim, vraw + (size_t)t * kdim);
            }
        } else {
            in2_shortconv(kraw, n_tok, kdim, kc, 4, kt);
        }
        if (il == 1 && getenv("IN2_DUMP_KV")) {
            /* kraw then post-conv k, so the conv formula can be checked in isolation from the matvec */
            FILE *kf = fopen(getenv("IN2_DUMP_KV"), "wb");
            if (kf) {
                fwrite(kraw, sizeof(float), (size_t)n_tok * kdim, kf);
                fwrite(kt,   sizeof(float), (size_t)n_tok * kdim, kf);
                fwrite(kc,   sizeof(float), 4 * (size_t)kdim, kf);
                fclose(kf);
            }
        }
        if (!g_kv) in2_shortconv(vraw, n_tok, kdim, vc, 4, vt);
        if (il == 1 && getenv("IN2_DUMP_V")) {
            FILE *vf = fopen(getenv("IN2_DUMP_V"), "wb");
            if (vf) { fwrite(vraw, sizeof(float), (size_t)n_tok*kdim, vf);
                      fwrite(vt,   sizeof(float), (size_t)n_tok*kdim, vf);
                      fwrite(vc,   sizeof(float), 4*(size_t)kdim, vf);
                      fclose(vf); }
        }
        for (int t = 0; t < n_tok; ++t) {
            memcpy(k + (size_t)t * kdim, kt + (size_t)t * kdim, sizeof(float) * kdim);
            in2_l2_clip(k + (size_t)t * kdim, NULL, NKV, HD, 22.6274166f);
            if (g_kv) {
                const int gp = g_kv_pos + t, vis = vvis;
                in2_kv_store_post_k(g_kv, vis, gp, k + (size_t)t * kdim);
            }
            memcpy(v + (size_t)t * kdim, vt + (size_t)t * kdim, sizeof(float) * kdim);
            float *row = v + (size_t)t * kdim;
            for (int hh = 0; hh < NKV; ++hh) in2_rmsnorm_unweighted(row + hh * HD, HD, eps, row + hh * HD);
            if (g_kv) {
                in2_kv_store_post_v(g_kv, vvis, g_kv_pos + t, row);
            }
        }
        /* IN2_DUMP_QDIR also receives k and v (post-clip / post-rms, the oracle's `blk.<V>.k` and `.v`). The point of
         * dumping them: q matched the reference to 2.4e-07 on the very rows where the layer's output is wrong, so the
         * divergence is k, v, attention or ffn -- and k/v are the pair computed by two different code paths depending
         * on whether the cache is on (row-by-row shortconv with a per-visit history vs one whole-block conv). */
        if (getenv("IN2_DUMP_QDIR")) {
            char pk[600];
            snprintf(pk, sizeof pk, "%s/blk.%d.v%d.k.bin", getenv("IN2_DUMP_QDIR"), il, vvis);
            FILE *kf = fopen(pk, "ab");
            if (kf) { fwrite(k, sizeof(float), (size_t)n_tok * kdim, kf); fclose(kf); }
            snprintf(pk, sizeof pk, "%s/blk.%d.v%d.v.bin", getenv("IN2_DUMP_QDIR"), il, vvis);
            FILE *vf = fopen(pk, "ab");
            if (vf) { fwrite(v, sizeof(float), (size_t)n_tok * kdim, vf); fclose(vf); }
        }
        if (g_kv && getenv("IN2_KV_VERIFY")) {
            /* read back what was just stored and compare with the live rows: this is an index test, not a numerics
             * test - the cache is written from these same bytes, so anything nonzero here means the slot mapping
             * or the visit identity is wrong, which is the failure a later read path would silently inherit. */
            float worst = 0.0f;
            for (int t = 0; t < n_tok; ++t) {
                const float *ck = in2_kv_k(g_kv, vvis, g_kv_pos + t);
                const float *cv = in2_kv_v(g_kv, vvis, g_kv_pos + t);
                if (!ck || !cv) { worst = 1e30f; break; }
                for (int e = 0; e < kdim; ++e) {
                    float e1 = fabsf(ck[e] - k[(size_t)t * kdim + e]);
                    float e2 = fabsf(cv[e] - v[(size_t)t * kdim + e]);
                    if (e1 > worst) worst = e1;
                    if (e2 > worst) worst = e2;
                }
            }
            if (worst > 1e-6f) fprintf(stderr, "KV STORE MISMATCH L%d visit=%d worst=%.3e\n", il, vvis, worst);
            else if (il == 0 && n_tok > 0) fprintf(stderr, "KV store ok L%d visit=%d n_tok=%d worst=%.3e\n", il, vvis, n_tok, worst);
        }
        if (g_kv) {
            if (g_kv->n_stored < g_kv_pos + n_tok) g_kv->n_stored = g_kv_pos + n_tok;
            ++g_visit;
        }
    }

    in2_kvconv_sec += in2_wall_now() - _kc0;
    TKPH(2);
    /* 4. relative bias table from the normed input, plus sinks. */
    /* Borrow, do not copy: in2_tensor_to_f32 returns a copy the caller owns, so this pair memcpy'd on every layer
     * visit even on a cache hit. Both callees take const, and the borrow's own comment puts the waste at ~448 MB per
     * decode token when the same mistake was made on the big matrices. */
    const float *rcl = in2_tensor_borrow(ctx, &L->rel_clip);
    const float *P = in2_tensor_borrow(ctx, &L->rel_bias);
    /* The relative-projection width is 3*head_dim (the tensor is stored [d, 3*head_dim]), so DREL is
     * 3*HD/NH. The old constant 16 produced NH*16, which equals 3*head_dim ONLY on the real model
     * (24*16 = 384 = 3*128). The authored model stores 48 against 64, so the call read 1024 floats past the
     * end of a 3072-float buffer: garbage, every hidden value non-finite, then the router crash. Deriving the
     * width keeps both models exact instead of one lucky. */
    const int RELW = 3 * HD;
    const int DREL = (NH > 0 && RELW >= NH) ? RELW / NH : 16;
    const int EXT = cfg->swa_window;
    /* Relative-position vectors are kept for every token instead of being recomputed inside the query loop:
     * the old code called this same projection once in the pre-pass and AGAIN for each query, n_tok times over,
     * on weights that do not depend on the query. */
    if (DREL * NH != RELW)
        fprintf(stderr, "[L%d] relative width %d does not split evenly over %d heads (DREL=%d)\n", il, RELW, NH, DREL);
    float *rs_all = (float *)calloc((size_t)n_tok * NH * DREL, sizeof(float));
    float *bias = (float *)calloc((size_t)NH * EXT, sizeof(float));
    float *sink = (float *)calloc((size_t)n_tok * NH, sizeof(float));
    if (rcl && P && rs_all && bias && sink && rc == WUBU_INKLING2_OK) {
        if (in2_matvec_nt(ctx, &L->wrel, xn, n_tok, d, NH * DREL, rs_all) != WUBU_INKLING2_OK) rc = WUBU_INKLING2_ERR_IO;
        else if (in2_matvec_nt(ctx, &L->sink, xn, n_tok, d, NH, sink) != WUBU_INKLING2_OK) rc = WUBU_INKLING2_ERR_IO;
        for (int t = 0; t < n_tok; ++t) in2_l2_clip(rs_all + (size_t)t * NH * DREL, rcl, NH, DREL, 8.0f);
    } else { rc = WUBU_INKLING2_ERR_IO; if (DBG) fprintf(stderr, "[L%d] rel/sink failed rcl=%p P=%p\n", il, (void*)rcl, (void*)P); }

/* Ordered scan of layer-0's non-matvec intermediates. MVNAN proved the matrix products are finite in and finite
 * out up to blk.1, so the NaN is produced by one of these buffers; the FIRST tag to report bad elements is the
 * operation responsible, in execution order. */
#define IN2_NAST(tag, ptr, n) do {                                                   \
    if (getenv("IN2_NANSTEP") && (ptr)) {                                            \
        int64_t _b = 0, _f = -1;                                                     \
        for (int64_t _i = 0; _i < (int64_t)(n); ++_i)                                \
            if (!isfinite((ptr)[_i])) { if (_f < 0) _f = _i; ++_b; }                 \
        if (_b) fprintf(stderr, "NANSTEP %-10s bad=%lld first=%lld\n", (tag),         \
                        (long long)_b, (long long)_f);                               \
    } } while (0)
    in2_region_tick(4); if (DBG) fprintf(stderr, "[L%d] step4 rc=%d\n", il, rc);
    IN2_NAST("rs_all", rs_all, (int64_t)n_tok * NH * DREL);
    IN2_NAST("sink",   sink,   (int64_t)n_tok * NH);

    TKPH(3);
    /* 5. attention per head. The bias table is token-dependent, so it is recomputed per token; the
     *    loop below therefore walks queries and rebuilds only the distances it needs. */
    float *attn_out = (float *)calloc((size_t)n_tok * qdim, sizeof(float));
    /* sized for the visible window, not the batch: with a cache n_key = min(pos0+t+1, EXT) and a 1-token step at
     * pos0 = 3 writes four entries into a one-element buffer (that is the silent death on step 1). */
    /* One slice per thread: the head loop is parallel now (heads write disjoint attn_out slices), so the logits/alpha
     * workspaces can no longer be shared. Capacity is unchanged -- only multiplied by the thread count. */
    const int nthreads_attn = omp_get_max_threads();
    /* Sized by the WINDOW, not by the position. The key loop reads at most EXT keys (j0 clamps to gp+1-EXT), so
     * allocating n_tok + pos0 + 1 grew this scratch linearly with context and re-touched a bigger block every token.
     * Freed each visit, but glibc keeps the arena: measured 4.5 MB/token of RssAnon growth, dozens of 64 MB arena
     * chunks, heading for OOM a few thousand tokens in. The window is the real bound. */
    const size_t key_cap = ((size_t)(EXT > 0 ? EXT : (_maxp + 1)) + (size_t)n_tok + 1u);
    float *lg_all, *al_all;   /* aliases so the parallel body can shadow 'logits'/'alpha' with its own slice */
    float *alpha = (float *)calloc(key_cap * (size_t)nthreads_attn, sizeof(float));
    float *logits = (float *)calloc(key_cap * (size_t)nthreads_attn, sizeof(float));
    lg_all = logits; al_all = alpha;
    if (attn_out && alpha && logits && rc == WUBU_INKLING2_OK) {
        if (g_ap_on < 0) {
            g_ap_on = getenv("IN2_ATTN_PARTS") ? 1 : 0;
            if (g_ap_on && !g_ap_armed) { g_ap_armed = 1; atexit(in2_ap_report); }
        }
        for (int t = 0; t < n_tok; ++t) {
            const int kvh_stride = NH / NKV;
            /* bias table from the already-clipped per-token relative vector */
            in2_rel_bias_table(rs_all + (size_t)t * NH * DREL, P, NH, DREL, EXT, bias);
            IN2_NAST("bias", bias, (int64_t)NH * EXT);
            /* Heads are independent: each writes attn_out[t][hh], reads only the bias/sink tables and the KV. Parallel
             * over heads therefore changes no arithmetic -- every head computes exactly what it computed serially --
             * which is why the reference ids stay identical rather than merely close. The head loop was the remaining
             * single-threaded region in the forward; at 192 tokens of context the attention core was 20 % of the wall
             * and all of it ran on one core. */
            #pragma omp parallel for schedule(static)
            for (int hh = 0; hh < NH; ++hh) {
                float *logits = lg_all + (size_t)omp_get_thread_num() * key_cap;
                float *alpha  = al_all + (size_t)omp_get_thread_num() * key_cap;
                double _a0 = 0.0, _a1 = 0.0;
                if (g_ap_on) _a0 = omp_get_wtime();
                const int kvh = hh / kvh_stride;
                /* Positions are addressed globally so the same loop serves a full recompute (pos0 = 0, every key
                 * local) and an incremental step (pos0 = already-cached prefix, keys read from the cache). With no
                 * cache attached the lookup is the local array and the arithmetic is bit-identical to before. */
                const int gp = POS(t);
                if (il == 6 && getenv("IN2_KROW") && t == 0 && hh == 0) {
                    const float *sk = g_kv ? in2_kv_k(g_kv, vvis, 0) : k;
                    const float *sv = g_kv ? in2_kv_v(g_kv, vvis, 0) : v;
                    fprintf(stderr, "ATT row0 mode=%s pos0=%d nkey=%d k=[%.8g %.8g] v=[%.8g %.8g]\n",
                            g_kv ? "cache" : "local", pos0, gp + 1,
                            sk ? sk[0] : 0.f, sk ? sk[1] : 0.f, sv ? sv[0] : 0.f, sv ? sv[1] : 0.f);
                }
                /* 1/sqrt(HD) was recomputed per (head, key): 9216 sqrt+div per token at 384 keys. Loop-invariant. */
                const float inv_sqrt_hd = 1.0f / sqrtf((float)HD);
                const int j0 = (gp + 1 > EXT) ? (gp + 1 - EXT) : 0;
                int n_key = 0;
                const int jlo = j0 > in2_stream_base() ? j0 : in2_stream_base();
                for (int j = jlo; j <= gp; ++j) {
                    const int dist = gp - j;
                    const float *qa = q + (size_t)t * qdim + hh * HD;
                    const float *kb;
                    if (g_kv) {
                        kb = in2_kv_k_head(g_kv, vvis, j, kvh * HD, HD);
                        if (!kb) continue;
                    } else {
                        kb = k + (size_t)(j - pos0) * kdim + kvh * HD;
                    }
                    logits[n_key] = in2_attn_dot(qa, kb, HD) * inv_sqrt_hd + bias[hh * EXT + dist];
                    ++n_key;
                }
                if (g_ap_on) { _a1 = omp_get_wtime(); 
                    #pragma omp atomic
                    g_ap[0] += _a1 - _a0; _a0 = _a1; }
                in2_softmax_sink(logits, n_key, sink[(size_t)t * NH + hh], alpha);
                if (g_ap_on) { _a1 = omp_get_wtime(); 
                    #pragma omp atomic
                    g_ap[1] += _a1 - _a0; _a0 = _a1; }
                /* Layer index in the tag this time: a scan that prints only failures cannot say where the first
                 * one is, which is exactly how the previous NANSTEP line got misread as layer 0. */
                if (getenv("IN2_ATTNTRACE")) {
                    long bl = 0, ba = 0; float lmx = -1e30f;
                    for (int j = 0; j < n_key; ++j) { if (!isfinite(logits[j])) ++bl; if (logits[j] > lmx) lmx = logits[j]; }
                    for (int j = 0; j < n_key; ++j) if (!isfinite(alpha[j])) ++ba;
                    if (bl || ba) fprintf(stderr, "ATTNTRACE il=%d t=%d h=%d n_key=%d bad_logits=%ld bad_alpha=%ld maxlogit=%g\n",
                                          il, t, hh, n_key, bl, ba, (double)lmx);
                }
                float *o = attn_out + (size_t)t * qdim + hh * HD;
                for (int j = 0; j < n_key; ++j) {
                    const float a = alpha[j];
                    const float *vb;
                    if (g_kv) {
                        vb = in2_kv_v_head(g_kv, vvis, j0 + j, kvh * HD, HD);
                        if (!vb) continue;
                    } else {
                        vb = v + (size_t)(j0 + j - pos0) * kdim + kvh * HD;
                    }
                    in2_attn_accum(o, vb, a, HD);
                }
                if (g_ap_on) g_ap[2] += omp_get_wtime() - _a0;
            }
        }
        if (getenv("IN2_ATTNTRACE")) {
            long bad = 0;
            for (int64_t i = 0; i < (int64_t)n_tok * qdim; ++i) if (!isfinite(attn_out[i])) ++bad;
            if (bad) fprintf(stderr, "ATTNTRACE il=%d attn_out bad=%ld of %lld\n", il, bad, (long long)n_tok * qdim);
        }
    } else { rc = WUBU_INKLING2_ERR_IO; in2_region_tick(5); if (DBG) fprintf(stderr, "[L%d] step5 failed attn_out=%p alpha=%p logits=%p\n", il, (void*)attn_out, (void*)alpha, (void*)logits); }
    if (DBG) fprintf(stderr, "[L%d] step5 rc=%d\n", il, rc);
    if (il == 1 && getenv("IN2_DUMP_ATTN")) {
        FILE *af = fopen(getenv("IN2_DUMP_ATTN"), "wb");
        if (af) {
            fwrite(sink, sizeof(float), (size_t)n_tok * NH, af);
            for (int hh2 = 0; hh2 < NH; ++hh2) fwrite(&bias[hh2 * EXT], sizeof(float), 1, af);
            fwrite(attn_out, sizeof(float), (size_t)n_tok * qdim, af);
            fclose(af);
        }
    }

    TKPH(4);
    /* 6. gated output projection into its own buffer: h still holds the layer input, which the
     *    residual needs. sigmoid(attn_gate(xn)) * attn_out, then attn_output. */
    float *gate = (float *)calloc((size_t)n_tok * qdim, sizeof(float));
    float *ao = (float *)calloc((size_t)n_tok * d, sizeof(float));
    if (gate && ao && rc == WUBU_INKLING2_OK) {
        /* gated output projection: batch the gate across positions, apply sigmoid*attn_out elementwise, then batch
         * attn_output over the gated buffer. attn_output is (qdim, d), so out[o] = sum_u W[o*qdim+u] * gate[u]. */
        if (in2_matvec_nt(ctx, &L->wgate, xn, n_tok, d, qdim, gate) != WUBU_INKLING2_OK) rc = WUBU_INKLING2_ERR_IO;
        else {
            for (int t = 0; t < n_tok; ++t)
                for (int i = 0; i < qdim; ++i) {
                    const float gv = 1.0f / (1.0f + expf(-gate[(size_t)t * qdim + i]));
                    gate[(size_t)t * qdim + i] = attn_out[(size_t)t * qdim + i] * gv;
                }
            /* IN2_DUMP_QDIR: `gate` is now the oracle's `attn_gated` (raw attention output times sigmoid(gate)),
             * dumped before the output projection so it matches seam for seam. q, k and v were already exact here
             * on the decode rows that fail, which puts the error inside attention itself or in this gate. */
            if (getenv("IN2_DUMP_QDIR")) {
                char pg[600];
                snprintf(pg, sizeof pg, "%s/blk.%d.v%d.attn_gated.bin", getenv("IN2_DUMP_QDIR"), il, vvis);
                FILE *gf = fopen(pg, "ab");
                if (gf) { fwrite(gate, sizeof(float), (size_t)n_tok * qdim, gf); fclose(gf); }
            }
            if (in2_matvec_nt(ctx, &L->wo, gate, n_tok, qdim, d, ao) != WUBU_INKLING2_OK) rc = WUBU_INKLING2_ERR_IO;
        }
    } else { rc = WUBU_INKLING2_ERR_IO; in2_region_tick(6); if (DBG) fprintf(stderr, "[L%d] step6 failed gate=%p ao=%p\n", il, (void*)gate, (void*)ao); }
    if (DBG) fprintf(stderr, "[L%d] step6 rc=%d\n", il, rc);

    if (getenv("IN2_DUMPX")) {
        static int _visits[64];
        const int _visit = (il >= 0 && il < 64) ? _visits[il]++ : 0;
        /* Layer-scoped: this site is inside the per-layer function, so an unscoped fixed path
         * silently keeps the LAST layer's buffers (the instrument lied once already). */
        const char *_dl = getenv("IN2_DUMPX_L");
        const int _want = _dl ? atoi(_dl) : -1;
        if (_want < 0 || _want == il) {
            char p[512];
            #define IN2_DX(NAME, PTR, N) do {                                       \
                snprintf(p, sizeof p, "%s/d_%s_l%d_v%d.bin", in2_dumpdir(), (NAME), il, _visit); \
                FILE *_f = fopen(p, "wb");                                          \
                if (_f) { fwrite((PTR), sizeof(float), (size_t)(N), _f); fclose(_f); } \
            } while (0)
            IN2_DX("xn", xn, n_tok * d);
            IN2_DX("q", q, n_tok * qdim);
            IN2_DX("k", k, n_tok * kdim);
            IN2_DX("v", v, n_tok * kdim);
            IN2_DX("attn", attn_out, n_tok * qdim);
            IN2_DX("ao", ao, n_tok * d);
            IN2_DX("gate", gate, n_tok * qdim);
            IN2_DX("bias", bias, NH * EXT);
            IN2_DX("rs", rs_all, n_tok * NH * DREL);
            IN2_DX("sink", sink, n_tok * NH);
            IN2_DX("alpha", alpha, n_tok + pos0 + 1);
            IN2_DX("logits", logits, n_tok + pos0 + 1);
            IN2_DX("kraw", kraw, n_tok * kdim);
            IN2_DX("kt", kt, n_tok * kdim);
            IN2_DX("vraw", vraw, n_tok * kdim);
            IN2_DX("vt", vt, n_tok * kdim);
            IN2_DX("kc", kc, 4 * kdim);
            IN2_DX("vc", vc, 4 * kdim);
            #undef IN2_DX
            if (_want == 0 && getenv("IN2_DUMP_W")) {
                float *W = in2_tensor_to_f32(ctx, &L->wo, NULL);
                FILE *_f = in2_dumpf("d_wo_l0.bin");
                if (W && _f) {
                    fwrite(W, sizeof(float), (size_t)d * qdim, _f);
                    fprintf(stderr, "dumped wo layer0 %d x %d\n", d, qdim);
                }
                if (_f) fclose(_f);
                free(W);
            }
            fprintf(stderr, "dumped layer %d vectors (xn/q/k/v/attn/ao/gate)\n", il);
        }
    }

    TKPH(5);
    /* 7. post-attention short conv, then the residual rule:
     *    boundary (il % block_size == 0): the attention output becomes the residual and block_residual
     *    is banked into block_states (a no-op here, single block);
     *    otherwise: residual = block_residual + attention output. */
    float *pc = in2_tensor_to_f32(ctx, &L->attn_post_conv, NULL);
    float *res = (float *)calloc((size_t)n_tok * d, sizeof(float));
    if (pc && res && rc == WUBU_INKLING2_OK) {
        /* ao is the attention output after the wo projection; the conv below is the 4-tap stream conv. Dump the two
         * separately: attn_gated (pre-wo) is exact on the decode rows while r (= out - ffn_out) is not, so the fault is
         * in one of these two steps and nothing else. */
        if (getenv("IN2_DUMP_QDIR")) {
            char pw[600];
            snprintf(pw, sizeof pw, "%s/blk.%d.v%d.ao.bin", getenv("IN2_DUMP_QDIR"), il, vvis);
            FILE *wf = fopen(pw, "ab");
            if (wf) { fwrite(ao, sizeof(float), (size_t)n_tok * (size_t)d, wf); fclose(wf); }
        }
        in2_conv_stream(g_kv2, vvis, 0, ao, n_tok, d, pc, 4, res);
        if (getenv("IN2_DUMP_QDIR")) {
            char pa[600];
            snprintf(pa, sizeof pa, "%s/blk.%d.v%d.attn_out.bin", getenv("IN2_DUMP_QDIR"), il, vvis);
            FILE *af = fopen(pa, "ab");
            if (af) { fwrite(res, sizeof(float), (size_t)n_tok * (size_t)d, af); fclose(af); }
        }
        const int boundary = (cfg->attn_res_block > 0) && (il % cfg->attn_res_block == 0);
        for (int t = 0; t < n_tok; ++t)
            for (int i = 0; i < d; ++i) {
                const size_t idx = (size_t)t * d + i;
                if (!boundary) res[idx] = h[idx] + res[idx];
            }
    } else { rc = WUBU_INKLING2_ERR_IO; in2_region_tick(7); if (DBG) fprintf(stderr, "[L%d] step7 failed pc=%p res=%p\n", il, (void*)pc, (void*)res); }
    if (DBG) fprintf(stderr, "[L%d] step7 rc=%d\n", il, rc);
    if (il == 1 && getenv("IN2_DUMP_AO")) {
        FILE *of = fopen(getenv("IN2_DUMP_AO"), "wb");
        if (of) { fwrite(ao,  sizeof(float), (size_t)n_tok * d, of);
                  fwrite(res, sizeof(float), (size_t)n_tok * d, of); fclose(of); }
    }

    TKPH(6);
    /* 8. mlp_input: the same depth mix, one query, over [block_states; residual]. With no banked blocks
     *    it degenerates to an unweighted RMS norm. */
    float *fn = in2_tensor_to_f32(ctx, &L->ffn_norm, NULL);
    float *moein = (float *)calloc((size_t)n_tok * d, sizeof(float));
    float *moeout = (float *)calloc((size_t)n_tok * d, sizeof(float));
    /* IN2_DUMP_QDIR: the FFN input, i.e. the oracle's `loop_ffn_in` (its control() output feeding the mlp/moe). The
     * q/k/v/attn_gated chain is exact on the decode rows, so if this differs the error is in the mlp message path
     * (msgs[3] / loop_ffn control) rather than in attention -- and routing is decided from exactly this tensor. */
    if (getenv("IN2_DUMP_QDIR")) {
        char pn[600];
        snprintf(pn, sizeof pn, "%s/blk.%d.v%d.ffn_in.bin", getenv("IN2_DUMP_QDIR"), il, vvis);
        FILE *nf = fopen(pn, "ab");
        if (nf) { fwrite(moein, sizeof(float), (size_t)n_tok * d, nf); fclose(nf); }
    }
    if (getenv("IN2_WHY_MOE")) { static int _o; if (!_o) { _o = 1;
        fprintf(stderr, "MOEPATH fn=%p moein=%p moeout=%p rc=%d n_tok=%d\n",
                (const void *) fn, (void *) moein, (void *) moeout, rc, n_tok); } }
    if (fn && moein && moeout && rc == WUBU_INKLING2_OK) {
        const double _p0 = in2_now();
        for (int t = 0; t < n_tok; ++t) {
            float *tmp = (float *)calloc((size_t)d, sizeof(float));
            float *g2 = (float *)calloc((size_t)d, sizeof(float));
            float *frq = in2_tensor_to_f32(ctx, &L->ffn_res_q, NULL);
            if (frq) in2_mix(blocks, n_blocks, n_tok * d, t * d, res + (size_t)t * d, frq, 1, d, eps, tmp);
            else      in2_rmsnorm_unweighted(res + (size_t)t * d, d, eps, tmp);
            free(frq);
            /* the mlp slot's message gate acts on THIS mix (the reference's node_3652 = [mlp mix, msg]),
             * and its output is normalised with ffn_norm - not attn_norm. */
            if (msgs && g2) {
                const float *dw = in2_tensor_borrow(ctx, &L->loop_down[3]);
                const float *fw = in2_tensor_borrow(ctx, &L->loop_forget[3]);
                const float *gw = in2_tensor_borrow(ctx, &L->loop_gain[3]);
                if (dw && fw && gw) in2_message_gate(tmp, msgs + ((size_t)t * 4 + 3) * d, dw, fw, gw,
                                                     d, cfg->loop_gate_rank, eps, g2);
                else                memcpy(g2, tmp, sizeof(float) * d);
                
                in2_rmsnorm(g2, fn, d, eps, moein + (size_t)t * d);
            } else {
                in2_rmsnorm(tmp, fn, d, eps, moein + (size_t)t * d);
            }
            free(g2);
            free(tmp);
        }
        { extern double in2_moe_prep_sec; in2_moe_prep_sec += in2_now() - _p0; }
        { const double _p1 = in2_now();
          rc = in2_moe(ctx, m, cfg, il, moein, n_tok, moeout);
          /* Per-layer MoE output dump, the numeric oracle the chain path has never had: run twice (chain on/off) and diff L00..L23.
           * Without it a path can return success and emit zeros, which is exactly what IN2_MOE_CHAIN does today. */
          { const char *dp = getenv("IN2_DUMP_MOE");
            if (dp && *dp && moeout) {
                char _p[600];
                snprintf(_p, sizeof _p, "%s/L%02d.bin", dp, il);
                FILE *_f = fopen(_p, "wb");
                if (_f) { if (fwrite(moeout, sizeof(float), (size_t) d, _f) != (size_t) d) {} fclose(_f); }
            } }
          extern double in2_moe_call_sec; extern long in2_moe_calls_ext;
          in2_moe_call_sec += in2_now() - _p1; ++in2_moe_calls_ext; }
        /* The MoE is the one block in layer 0's post-attention half that no instrument has covered: MVNAN watches the
         * fallback's in2_matvec, while experts go through in2_dequant_slice. Scan its output here, with the layer. */
        if (getenv("IN2_MOENAN")) {
            long bad = 0, badexp = 0;
            for (int64_t i = 0; i < (int64_t)n_tok * d; ++i) {
                if (!isfinite(moeout[i])) ++bad;
                if (!isfinite(moein[i])) ++badexp;
            }
            /* Which lane produced it: the file counts five MoE implementations in in2_moe_path[1..5], and the fused
             * one at :2656 DOES check its dequant return -- so a NaN with rc=0 means a different lane ran. */
            /* Addresses too: a scan of a buffer the engine never wrote is indistinguishable from a clean buffer. */
            if (bad || badexp || getenv("IN2_PTRID"))
                fprintf(stderr, "MOENANPTR il=%d moein=%p moeout=%p\n", il, (void *)moein, (void *)moeout);
            if (bad || badexp) fprintf(stderr, "MOENAN il=%d rc=%d bad_out=%ld bad_in=%ld of %lld paths=%lld/%lld/%lld/%lld/%lld\n",
                                       il, rc, bad, badexp, (long long)n_tok * d,
                                       in2_moe_path[1], in2_moe_path[2], in2_moe_path[3],
                                       in2_moe_path[4], in2_moe_path[5]);
        }
        TKPH(7);
        if (il == cfg->loop_core_start && getenv("IN2_DUMP_MSG2")) {
            static int _vr = 0;
            char _p[512];
            const char *_dn = getenv("IN2_DUMP_MSG2");
            snprintf(_p, sizeof _p, "%s/res_v%d.bin", _dn, _vr);
            FILE *_f = fopen(_p, "wb"); if (_f) { fwrite(res, sizeof(float), (size_t)n_tok * d, _f); fclose(_f); }
            snprintf(_p, sizeof _p, "%s/moein_v%d.bin", _dn, _vr);
            _f = fopen(_p, "wb"); if (_f) { fwrite(moein, sizeof(float), (size_t)n_tok * d, _f); fclose(_f); }
            snprintf(_p, sizeof _p, "%s/moeout_v%d.bin", _dn, _vr);
            _f = fopen(_p, "wb"); if (_f) { fwrite(moeout, sizeof(float), (size_t)n_tok * d, _f); fclose(_f); }
            ++_vr;
        }
    } else {
        /* The old line assigned ERR_IO and then printed that same variable as "(moe rc=%d)", so it reported
         * -6 no matter what had actually failed -- a diagnostic that could only ever name itself. Keep the
         * original cause and say which buffer was missing. */
        const int _mrc = rc;
        if (_mrc == WUBU_INKLING2_OK) rc = WUBU_INKLING2_ERR_IO;
        in2_region_tick(8); if (DBG) fprintf(stderr, "[L%d] step8 failed fn=%p moein=%p moeout=%p real rc=%d\n",
                         il, (void*)fn, (void*)moein, (void*)moeout, _mrc);
    }
    if (DBG) fprintf(stderr, "[L%d] step8 rc=%d\n", il, rc);

    /* IN2_DUMPX_LAYER selects one layer; without it every layer overwrites the same files and only the
     * last survives - which is why the MoE had only ever been checked on blk.22, the one layer with no
     * expert .scale. Layers 0..19 carry one and had never been verified. */
    const char *dl = getenv("IN2_DUMPX_LAYER");
    if (getenv("IN2_DUMPX") && n_tok == 1 && (!dl || atoi(dl) == il)) {
        FILE *r1 = fopen("d_res.bin","wb"); if (r1) { fwrite(res,sizeof(float),(size_t)n_tok*d,r1); fclose(r1); }
        FILE *r2 = fopen("d_moein.bin","wb"); if (r2) { fwrite(moein,sizeof(float),(size_t)n_tok*d,r2); fclose(r2); }
        FILE *r3 = fopen("d_moe.bin","wb"); if (r3) { fwrite(moeout,sizeof(float),(size_t)n_tok*d,r3); fclose(r3); }
    }

    /* 9. post-mlp conv, then residual + h. */
    float *pm = in2_tensor_to_f32(ctx, &L->ffn_post_conv, NULL);
    float *mo = (float *)calloc((size_t)n_tok * d, sizeof(float));
    if (pm && mo && rc == WUBU_INKLING2_OK) {
        const double _tl0 = in2_now();
        in2_conv_stream(g_kv2, vvis, 1, moeout, n_tok, d, pm, 4, mo);
        for (size_t i = 0; i < (size_t)n_tok * d; ++i) h[i] = res[i] + mo[i];
        /* IN2_DUMP_OUT=<dir>: this (sliding) block's output, same vocabulary as the oracle's `blk.<V>.out` and the
         * same dump as in2_layer_full_seq. Only layers 5/11/17/23 go through the full-attention function, so without
         * this the 20 sliding layers had no value seam at all -- which is how layer 6 turned out to be undumpable. */
        if (getenv("IN2_DUMP_QDIR")) {
            char pf[600];
            snprintf(pf, sizeof pf, "%s/blk.%d.v%d.ffn_out.bin", getenv("IN2_DUMP_QDIR"), il, vvis);
            FILE *ff = fopen(pf, "ab");
            if (ff) { fwrite(mo, sizeof(float), (size_t)n_tok * (size_t)d, ff); fclose(ff); }
        }
        /* Per VISIT, not per layer: each forward call runs all three loop passes, so a per-layer file interleaves them
         * and its row 3 is pass 2's first token, not token 3. That cost two wrong conclusions in INKLING2-PARITY.md. */
        if (getenv("IN2_DUMP_OUT")) {
            char po[640];
            snprintf(po, sizeof po, "%s/blk.%d.v%d.out.bin", getenv("IN2_DUMP_OUT"), il, vvis);
            FILE *of = fopen(po, "ab");
            if (of) { fwrite(h, sizeof(float), (size_t)n_tok * (size_t)d, of); fclose(of); }
        }
        in2_tail_sec += (in2_now() - _tl0);
    } else rc = WUBU_INKLING2_ERR_IO;

    free(an); free(xn); free(qcl); free(q);
    free(kc); free(vc); free(kraw); free(vraw); free(kt); free(vt); free(k); free(v);
    /* rcl and P are BORROWED views of the dequant cache now -- freeing them aborts the process (free(): invalid
     * size), which is exactly the contract in2_tensor_borrow documents. Only the buffers this function allocated are
     * freed here. */
    free(rs_all); free(bias); free(sink);
    free(attn_out); free(alpha); free(logits); free(gate); free(ao);
    free(pc); free(res); free(fn); free(moein); free(moeout); free(pm); free(mo); free(mixh);
    free(xkk); free(xvv);
    return rc;
}

/* Parallel row-split of the quant matvec.
 *
 * Splitting the OUTPUT ROWS is race-free by construction (each row of y is written by exactly one chunk) and needs
 * no per-thread scratch beyond what the kernel already allocates locally. Row granularity keeps the weight walk
 * contiguous: chunk r reads elements [off + r*n_in, off + (r+chunk)*n_in), so the split is a partition of the same
 * byte range the serial call would have read.
 *
 * IN2_THREADS overrides the count; 1 restores the serial call exactly (same code path, bit-identical output). */

int in2_gpu_moe_batch_res(int type, const int64_t *ids, const void *const *w, int n_exp, size_t wbytes_each,
                                 const void *act, int act_bytes, float *y, int K, int n_rows)
{
    if (!in2_gpu_batch_res_fn) return -1;
    typedef int (*sig_t)(int, const int64_t *, const void *const *, int, size_t, const void *, int, float *, int, int);
    return ((sig_t) in2_gpu_batch_res_fn)(type, ids, w, n_exp, wbytes_each, act, act_bytes, y, K, n_rows);
}

int in2_gpu_moe_batch(int type, const void *const *w, int n_exp, size_t wbytes_each,
                             const void *act, int act_bytes, float *y, int K, int n_rows)
{
    if (!in2_gpu_batch_fn) return -1;
    /* Time the card's batched MoE call for what it is, so a 6 % loss cannot be argued about: the engine's own phase lines
     * only cover the CPU path. */
    {   typedef int (*in2gpu_fn_t)(int, const void *const *, int, size_t, const void *, int, float *, int, int);
        static long nc = 0; static double sc = 0; const double _t0 = in2_now();
        in2gpu_fn_t _f = (in2gpu_fn_t) in2_gpu_batch_fn;
        const int _r = _f(type, w, n_exp, wbytes_each, act, act_bytes, y, K, n_rows);
        sc += in2_now() - _t0;
        if (++nc % 128 == 0)
            fprintf(stderr, "GPUMOE ty=%d n=%ld avg=%.3f ms (n_exp=%d K=%d rows=%d rc=%d)\n",
                    type, nc, sc * 1e3 / (double) nc, n_exp, K, n_rows, _r);
        return _r;
    }
    typedef int (*sig_t)(int, const void *const *, int, size_t, const void *, int, float *, int, int);
    return ((sig_t) in2_gpu_batch_fn)(type, w, n_exp, wbytes_each, act, act_bytes, y, K, n_rows);
}

/* The slab for one expert: mapped when the file is mapped, else read into the caller's scratch. NULL means "let the
 * caller take the existing per-expert path", never a silent zero. */
const unsigned char *in2_expert_slab(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t elem_off,
                                            int ty, int n_in, int n_out, unsigned char *scratch, size_t *wbytes)
{
    const int64_t rb = gguf_raw_size(ty, n_in);
    const int64_t boff = (elem_off == 0) ? 0 : gguf_raw_size(ty, elem_off);
    if (rb <= 0 || boff < 0) return NULL;
    wubu_in2_tensor_t sh = *t;
    sh.file_offset = t->file_offset + boff;
    const unsigned char *msrc = wubu_inkling2_map_ptr(ctx, &sh);
    *wbytes = (size_t) rb * (size_t) n_out;
    if (msrc) return msrc;
    if (wubu_inkling2_read(ctx, &sh, scratch, (int64_t) *wbytes) != WUBU_INKLING2_OK) return NULL;
    return scratch;
}


/* Depth mix over [block_states; partial]: one learned query per requested output.
 * With n_blocks == 0 and n_q == 1 this is exactly an unweighted RMS norm, which is why layer 0's
 * mlp_input (and every layer's mlp_input before any block has been banked) is a norm in disguise. */
/* blocks holds n_blocks entries, each a SEQUENCE of positions: entry i, position pos_off/d, lives at
 * blocks + i*block_stride + pos_off. For a single token block_stride == d and pos_off == 0, which is the
 * only case the earlier version supported. */
/* Three pieces, timed separately: the bank copy, the per-block RMS norm, and the dots. Two fix attempts (threads,
 * simd) moved the bracket by nothing, so the next step is to find out which of the three owns the 0.5 ms a visit. */
double in2_mix_t[3]; long in2_mix_n, in2_mix_blk;
double in2_gate_sec; long in2_gate_n;

void in2_mix(const float *blocks, int n_blocks, int block_stride, int pos_off,
             const float *partial, const float *queries, int n_q, int d, float eps, float *out)
{
    const int n = n_blocks + 1;
    const double _mt0 = in2_now();
    float *st = (float *)malloc((size_t)n * d * sizeof(float));
    float *nr = (float *)malloc((size_t)n * d * sizeof(float));
    float *al = (float *)malloc((size_t)n * sizeof(float));
    if (!st || !nr || !al) { free(st); free(nr); free(al); return; }
    for (int i = 0; i < n_blocks; ++i)
        memcpy(st + (size_t)i * d, blocks + (size_t)i * block_stride + pos_off, sizeof(float) * d);
    memcpy(st + (size_t)n_blocks * d, partial, sizeof(float) * d);
    for (int i = 0; i < n; ++i) in2_rmsnorm_unweighted(st + (size_t)i * d, d, eps, nr + (size_t)i * d);

    const double _mt1 = in2_now();
    const float inv = 1.0f / sqrtf((float)d);
    for (int qi = 0; qi < n_q; ++qi) {
        const float *q = queries + (size_t)qi * d;
        float mx = -1e30f;
        for (int i = 0; i < n; ++i) {
            double acc = 0.0;
            for (int j = 0; j < d; ++j) acc += (double)q[j] * nr[(size_t)i * d + j];
            al[i] = (float)acc * inv;
            if (al[i] > mx) mx = al[i];
        }
        double sum = 0.0;
        for (int i = 0; i < n; ++i) { al[i] = expf(al[i] - mx); sum += al[i]; }
        for (int i = 0; i < n; ++i) al[i] = (float)(al[i] / sum);
        for (int j = 0; j < d; ++j) {
            double acc = 0.0;
            for (int i = 0; i < n; ++i) acc += (double)al[i] * nr[(size_t)i * d + j];
            out[(size_t)qi * d + j] = (float)acc;
        }
    }
    const double _mt2 = in2_now();
    in2_mix_t[0] += _mt1 - _mt0;   /* malloc + bank memcpy */
    in2_mix_t[1] += _mt2 - _mt1;   /* rmsnorm + dots */
    ++in2_mix_n; in2_mix_blk += n_blocks;
    free(st); free(nr); free(al);
}

/* Dynamic short conv (full-attention k/v only).
 *   taps[c][j] = static[c*k + j] + dyn[h][j]      dynamic per HEAD, static per channel
 *   out = (sum_j taps[c][j] * x[t-j][c] + x[t][c]) / sqrt(2k + 1)
 * The static post-attention/post-mlp convs divide by sqrt(k+1) instead; using the same normaliser for
 * both is a silent 1.34x error. */
void in2_shortconv_dynamic(const float *x, int n_tok, int channels, const float *stat,
                           const float *dyn_proj, const float *dyn_input, int hidden,
                           int n_head, int k, float *out)
{
    const int hd = channels / n_head;
    const float scale = 1.0f / sqrtf((float)(2 * k + 1));
    float *dw = (float *)malloc((size_t)n_tok * n_head * k * sizeof(float));
    if (!dw) return;
    for (int t = 0; t < n_tok; ++t) {
        /* dyn_proj is (n_head*k, hidden): one tap set per head, shared across that head's channels */
        in2_matvec(dyn_proj, dyn_input + (size_t)t * hidden, hidden, n_head * k,
                   dw + (size_t)t * n_head * k);
    }
    for (int t = 0; t < n_tok; ++t) {
        for (int h = 0; h < n_head; ++h) {
            for (int d = 0; d < hd; ++d) {
                const int c = h * hd + d;
                float acc = 0.0f;
                for (int j = 0; j < k; ++j) {
                    /* tap j has age (k-1-j): the current token is the LAST tap, as in the reference graph */
                    const int src = t - (k - 1 - j);
                    if (src < 0) continue;
                    /* The dynamic taps are ordered the OPPOSITE way to the static ones: dyn index 0 multiplies the
                     * current row, static index k-1 does. Proven on the reference (node_961 - node_950 at ch0 =
                     * dyn[0]*x_t = 3.4170 * -0.5006), so pairing them by the same index is wrong. */
                    const float tap = stat[(size_t)c * k + j] + dw[((size_t)t * n_head + h) * k + (k - 1 - j)];
                    acc += tap * x[(size_t)src * channels + c];
                }
                const float res = x[(size_t)t * channels + c];
                out[(size_t)t * channels + c] = (acc + res) * scale;
            }
        }
    }
    free(dw);   /* this buffer was allocated and never released: 768 B per call, two calls per full-seq layer */
}

/* Messages (reference: node_3491/node_3495). Per TOKEN, four role queries attend over the block-end residuals of
 * the previous pass:
 *     msg[t][role] = sum_s softmax_s( q[role] . rms(src_s[t]) / sqrt(d) ) * rms(src_s[t])
 * The sources are exactly two -- the residuals at the end of each attn_res_block chunk of the core (reference
 * node_2321 = rms(l_out-11), node_3488 = rms(l_out-17) for EVERY core layer of pass 2; pass 3 uses l_out-29 and
 * l_out-35). Not "all previous blocks", and not position 0 of the batch: the softmax is per token, so a single
 * global vector cannot represent it. Scale 1/sqrt(d) is proven by matching the reference softmax to 4 decimals.
 *
 * The four role queries are laid out across two globals of [24, 2304] (12 core layers x 2 rows each); the reference
 * concatenates them into one [12, 4, 2304] tensor. Row->role order, verified against the reference softmax weights:
 *     role 0 (q)   = qres[2*li]     role 1 (k)   = qkv[2*li]
 *     role 2 (v)   = qkv[2*li + 1]  role 3 (mlp) = qres[2*li + 1]
 * out is [token][role][d]. srcs is [source][token][d]. */
void in2_messages(const float *srcs, int n_src, int n_tok,
                  const float *qres, const float *qkv, int li, int d, float eps, float *out)
{
    if (!srcs || n_src <= 0 || !qres || !qkv || !out) return;
    const float *q[4];
    q[0] = qres + (size_t)(2 * li) * d;
    q[1] = qkv  + (size_t)(2 * li) * d;
    q[2] = qkv  + (size_t)(2 * li + 1) * d;
    q[3] = qres + (size_t)(2 * li + 1) * d;

    float *nr = (float *)malloc((size_t)n_src * d * sizeof(float));
    float *al = (float *)malloc((size_t)n_src * sizeof(float));
    if (!nr || !al) { free(nr); free(al); return; }
    const float inv = 1.0f / sqrtf((float)d);

    for (int t = 0; t < n_tok; ++t) {
        for (int s = 0; s < n_src; ++s)
            in2_rmsnorm_unweighted(srcs + ((size_t)s * n_tok + t) * d, d, eps, nr + (size_t)s * d);
        for (int r = 0; r < 4; ++r) {
            float mx = -1e30f;
            for (int s = 0; s < n_src; ++s) {
                double acc = 0.0;
                for (int j = 0; j < d; ++j) acc += (double)q[r][j] * nr[(size_t)s * d + j];
                al[s] = (float)acc * inv;
                if (al[s] > mx) mx = al[s];
            }
            double sum = 0.0;
            for (int s = 0; s < n_src; ++s) { al[s] = expf(al[s] - mx); sum += al[s]; }
            for (int s = 0; s < n_src; ++s) al[s] = (float)(al[s] / sum);
            for (int j = 0; j < d; ++j) {
                double acc = 0.0;
                for (int s = 0; s < n_src; ++s) acc += (double)al[s] * nr[(size_t)s * d + j];
                out[((size_t)t * 4 + r) * d + j] = (float)acc;
            }
        }
    }
    free(nr); free(al);
}

/* Message gate: out = (1 - tanh(forget(g))) * h + tanh(msg(g)) * message, g = down(cat(rms(h), rms(m))). */
void in2_message_gate(const float *h, const float *message, const float *down, const float *forget,
                      const float *msgp, int d, int rank, float eps, float *out)
{
    if (getenv("IN2_GATE_DUMP")) { static int _said; if (!_said) { _said = 1;
        fprintf(stderr, "GATE_SHAPE d=%d rank=%d down_bytes=%.2f MB\n", d, rank,
                (double)rank * 2 * d * 4 / 1048576.0); } }
    float *cat = (float *)malloc((size_t)2 * d * sizeof(float));
    float *g = (float *)malloc((size_t)rank * sizeof(float));
    float *rh = (float *)malloc((size_t)d * sizeof(float));
    float *rm = (float *)malloc((size_t)d * sizeof(float));
    if (!cat || !g || !rh || !rm) { free(cat); free(g); free(rh); free(rm); return; }
    const int _gpar = !omp_in_parallel();
    /* Separate unweighted RMS norms of x and m, concatenated as g = [rms(x); rms(m)] - x's columns first.
     * Authority: project-maya src/ik2/ik2_kernels.cuh:194-197, the loop_gates spec:
     *     g = D [rms(x); rms(m)] ;  y = (1 - tanh(F g)) x + tanh(G g) m
     * with the norms taken WITHOUT a weight at eps.
     *
     * An experiment that followed llama.cpp's inkling2.cpp:257-258 instead - one joint rms_norm over the
     * 2d concatenation - was measured and then REVERTED: it moved the single-token top-1 from 14776 to 220
     * (' '), which looked like an improvement, but the reference implementation of this model disagrees
     * with that form. A plausible-looking token is not evidence about which formula the model was trained
     * with. IN2_JOINT_GATE=1 keeps that form reachable for A/B only. */
    if (getenv("IN2_JOINT_GATE")) {
        double ss = 0.0;
        for (int i = 0; i < d; ++i) { ss += (double)h[i] * h[i]; ss += (double)message[i] * message[i]; }
        const float sc = 1.0f / sqrtf((float)(ss / (2.0 * d)) + eps);
        for (int i = 0; i < d; ++i) { cat[i] = h[i] * sc; cat[d + i] = message[i] * sc; }
    } else {
        in2_rmsnorm_unweighted(h, d, eps, rh);
        in2_rmsnorm_unweighted(message, d, eps, rm);
        memcpy(cat, rh, sizeof(float) * d);
        memcpy(cat + d, rm, sizeof(float) * d);
    }
    /* Same kernel, same order per output row: the rank rows are independent, so the range is cut into one slice
     * per thread and each slice calls in2_matvec unchanged. Bit-identical, and it takes the 4608-wide dots off
     * the single thread that was doing them while seven idled. */
    {
        const int _nth = _gpar ? omp_get_max_threads() : 1;
        const int _chunk = (rank + _nth - 1) / _nth;
        #pragma omp parallel for schedule(static) if(_gpar)
        for (int _r0 = 0; _r0 < rank; _r0 += _chunk) {
            const int _r1 = (_r0 + _chunk < rank) ? _r0 + _chunk : rank;
            if (_r1 > _r0) in2_matvec(down + (size_t)_r0 * (size_t)(2 * d), cat, 2 * d, _r1 - _r0, g + _r0);
        }
    }
    /* Two rank-length dot products per output element, and this loop was 84 % of the whole
     * input-preparation block (0.149 s of 0.178 s for eight tokens, 18.6 ms a token) because it accumulated
     * in double and could not be vectorised: 295 K multiply-adds a call at scalar-double speed, twice per
     * layer visit. Float partial sums with an OpenMP reduction let the compiler use SIMD; the values are
     * still passed through tanhf in the same order per element, and the oracle gate decides whether the
     * change is admissible. */
    /* `omp simd` alone left this loop on ONE thread: measured 253.6 us/visit at 8 threads against 242.6 at 4,
     * i.e. the gate block did not scale at all while seven cores idled. Every i is independent (af/am are
     * per-iteration), so distributing i across threads is bit-identical -- the reduction inside each i keeps the
     * same order it always had. */
    #pragma omp parallel for schedule(static) if(_gpar)
    for (int i = 0; i < d; ++i) {
        float af = 0.0f, am = 0.0f;
        const float *fi = forget + (size_t)i * (size_t)rank;
        const float *mi = msgp + (size_t)i * (size_t)rank;
        #pragma omp simd reduction(+:af) reduction(+:am)
        for (int r = 0; r < rank; ++r) { af += fi[r] * g[r]; am += mi[r] * g[r]; }
        out[i] = (1.0f - tanhf(af)) * h[i] + tanhf(am) * message[i];
    }
    free(cat); free(g); free(rh); free(rm);
}

/* Full-attention layer: three depth-mixed states -> three input norms -> tau-scaled q, dynamic k/v
 * convs, attention over every key (the bias still dies outside 0..1023). Tail is identical to the
 * sliding layer: post-attn conv, boundary rule, mlp_input mix, MoE, post-mlp conv. */
int in2_layer_full(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                   int il, float *h, int n_tok, int pos0, const float *blocks, int n_blocks,
                   const float *msgs)
{
    const wubu_in2_layer_t *L = &m->layer[il];
    const int d = cfg->d_model, NH = cfg->n_head, NKV = cfg->n_kv_head, HD = cfg->head_dim;
    const int qdim = NH * HD, kdim = NKV * HD;
    const float eps = cfg->rms_eps;

    /* 1. three depth-mixed states from the 3-query attention_input */
    const float *wq_n = in2_tensor_borrow(ctx, &L->attn_res_q);
    float *state = (float *)calloc((size_t)3 * d, sizeof(float));
    if (!wq_n || !state) { free(state); return WUBU_INKLING2_ERR_IO; }
    /* superseded by in2_layer_full_seq, kept only for single-token reference; block_stride == d here */
    in2_mix(blocks, n_blocks, d, 0, h, wq_n, 3, d, eps, state);   /* rows: q, k, v */

    float *qn = in2_tensor_to_f32(ctx, &L->q_inp_norm, NULL);
    float *kn = in2_tensor_to_f32(ctx, &L->k_inp_norm, NULL);
    float *vn = in2_tensor_to_f32(ctx, &L->v_inp_norm, NULL);
    if (!qn || !kn || !vn) { free(state); free(qn); free(kn); free(vn);
                             return WUBU_INKLING2_ERR_IO; }
    float *xq = (float *)calloc((size_t)d, sizeof(float));
    float *xk = (float *)calloc((size_t)d, sizeof(float));
    float *xv = (float *)calloc((size_t)d, sizeof(float));
    /* blk.11 and blk.17 (full layers inside the loop core) carry all four loop-gate tensors as well as
     * the three input norms, so the messages must gate the three mixed states here too - otherwise those
     * 24 tensors are dead weight, which no converter emits. blk.23 has no gates and passes msgs == NULL. */
    for (int sl = 0; sl < 4 && msgs; ++sl) {
        const float *dw = in2_tensor_borrow(ctx, &L->loop_down[sl]);
        const float *fw = in2_tensor_borrow(ctx, &L->loop_forget[sl]);
        const float *gw = in2_tensor_borrow(ctx, &L->loop_gain[sl]);
        if (dw && fw && gw) {
            float *gated = (float *)calloc((size_t)d, sizeof(float));
            float *dst = (sl == 0) ? state : (sl == 1 ? state + d : (sl == 2 ? state + 2 * d : NULL));
            if (dst) {
                in2_message_gate(dst, msgs + (size_t)sl * d, dw, fw, gw, d, cfg->loop_gate_rank, eps, gated);
                memcpy(dst, gated, sizeof(float) * d);
            } else {
                /* slot 3 gates the mlp input; it is applied after the depth mix, below */
                in2_message_gate(state, msgs + (size_t)sl * d, dw, fw, gw, d, cfg->loop_gate_rank, eps, gated);
                memcpy(h, gated, sizeof(float) * d);
            }
            free(gated);
        }
        
    }
    in2_rmsnorm(state,           qn, d, eps, xq);
    in2_rmsnorm(state + d,       kn, d, eps, xk);
    in2_rmsnorm(state + 2 * d,   vn, d, eps, xv);

    /* 2. q with the scaled clip and the log-position tau (tau == 1 at position 0, so a first-token run
     *    does not exercise it - that has to wait for multi-token runs). */
    float *Wq = in2_tensor_to_f32(ctx, &L->wq, NULL);
    float *qcl = in2_tensor_to_f32(ctx, &L->q_clip, NULL);
    float *q = (float *)calloc((size_t)qdim, sizeof(float));
    if (Wq && q) {
        if (!getenv("IN2_NO_FULL_KERNEL")) in2_matvec_quant(ctx, &L->wq, 0, xq, qdim, d, q);
        else                          in2_matvec(Wq, xq, d, qdim, q);
        in2_l2_clip(q, qcl, NH, HD, 22.6274166f);
        const float tau = 1.0f + 0.1f * logf(fmaxf(((float)pos0 + 1.0f) / 8192.0f, 1.0f));
        for (int i = 0; i < qdim; ++i) q[i] *= tau;
    } else { free(state); free(qn); free(kn); free(vn);
             free(xq); free(xk); free(xv); free(Wq); free(qcl); free(q); return WUBU_INKLING2_ERR_IO; }

    /* 3. k and v with the DYNAMIC short conv (static per channel + per-head projected taps) */
    float *Wk = in2_tensor_to_f32(ctx, &L->wk, NULL);
    float *Wv = in2_tensor_to_f32(ctx, &L->wv, NULL);
    float *kc = in2_tensor_to_f32(ctx, &L->k_conv, NULL);
    float *vc = in2_tensor_to_f32(ctx, &L->v_conv, NULL);
    float *kp = in2_tensor_to_f32(ctx, &L->k_conv_proj, NULL);
    float *vp = in2_tensor_to_f32(ctx, &L->v_conv_proj, NULL);
    float *kraw = (float *)calloc((size_t)kdim, sizeof(float));
    float *vraw = (float *)calloc((size_t)kdim, sizeof(float));
    float *kt = (float *)calloc((size_t)kdim, sizeof(float));
    float *vt = (float *)calloc((size_t)kdim, sizeof(float));
    float *k = (float *)calloc((size_t)kdim, sizeof(float));
    float *v = (float *)calloc((size_t)kdim, sizeof(float));
    int rc = WUBU_INKLING2_OK;
    if (!Wk || !Wv || !kc || !vc || !kp || !vp || !kraw || !vraw || !kt || !vt || !k || !v) rc = WUBU_INKLING2_ERR_IO;
    if (rc == WUBU_INKLING2_OK) {
        if (!getenv("IN2_NO_FULL_KERNEL")) in2_matvec_quant(ctx, &L->wk, 0, xk, kdim, d, kraw);
        else                          in2_matvec(Wk, xk, d, kdim, kraw);
        if (!getenv("IN2_NO_FULL_KERNEL")) in2_matvec_quant(ctx, &L->wv, 0, xv, kdim, d, vraw);
        else                          in2_matvec(Wv, xv, d, kdim, vraw);
        in2_shortconv_dynamic(kraw, 1, kdim, kc, kp, xk, d, NKV, 4, kt);
        in2_shortconv_dynamic(vraw, 1, kdim, vc, vp, xv, d, NKV, 4, vt);
        memcpy(k, kt, sizeof(float) * kdim);
        in2_l2_clip(k, NULL, NKV, HD, 22.6274166f);
        memcpy(v, vt, sizeof(float) * kdim);
        for (int hh = 0; hh < NKV; ++hh) {
            float *row = v + hh * HD;
            in2_rmsnorm_unweighted(row, HD, eps, row);
        }
    }

    /* 4. relative bias + sinks, both conditioned on the q input */
    const float *Wrel = in2_tensor_borrow(ctx, &L->wrel);
    const float *rcl = in2_tensor_borrow(ctx, &L->rel_clip);
    const float *P = in2_tensor_borrow(ctx, &L->rel_bias);
    const float *Wsk = in2_tensor_borrow(ctx, &L->sink);
    /* The relative-projection width is 3*head_dim (the tensor is stored [d, 3*head_dim]), so DREL is
     * 3*HD/NH. The old constant 16 produced NH*16, which equals 3*head_dim ONLY on the real model
     * (24*16 = 384 = 3*128). The authored model stores 48 against 64, so the call read 1024 floats past the
     * end of a 3072-float buffer: garbage, every hidden value non-finite, then the router crash. Deriving the
     * width keeps both models exact instead of one lucky. */
    const int RELW = 3 * HD;
    const int DREL = (NH > 0 && RELW >= NH) ? RELW / NH : 16;
    const int EXT = 1024;
    float *rs = (float *)calloc((size_t)NH * DREL, sizeof(float));
    float *bias = (float *)calloc((size_t)NH * EXT, sizeof(float));
    float *sink = (float *)calloc((size_t)NH, sizeof(float));
    if (Wrel && rcl && P && Wsk && rs && bias && sink) {
        in2_matvec(Wrel, xq, d, NH * DREL, rs);
        in2_l2_clip(rs, rcl, NH, DREL, 8.0f);
        in2_rel_bias_table(rs, P, NH, DREL, EXT, bias);
        in2_matvec(Wsk, xq, d, NH, sink);
    } else rc = WUBU_INKLING2_ERR_IO;

    /* 5. attention over every key (single token here, so one key plus the sink) */
    float *attn_out = (float *)calloc((size_t)qdim, sizeof(float));
    float *logit = (float *)malloc(sizeof(float) * (size_t)n_tok);
    float *alpha = (float *)malloc(sizeof(float) * (size_t)n_tok);
    if (attn_out && logit && alpha && rc == WUBU_INKLING2_OK) {
        for (int hh = 0; hh < NH; ++hh) {
            const int kvh = hh / (NH / NKV);
            int n_key = 0;
            for (int j = 0; j < n_tok; ++j) {
                const int dist = pos0 - (pos0 + j - n_tok + 1);
                (void)dist;
                double acc = 0.0;
                for (int e = 0; e < HD; ++e) acc += (double)q[hh * HD + e] * k[kvh * HD + e];
                logit[n_key] = (float)acc * (1.0f / sqrtf((float)HD)) + bias[hh * EXT + 0];
                ++n_key;
            }
            in2_softmax_sink(logit, n_key, sink[hh], alpha);
            float *o = attn_out + hh * HD;
            for (int j = 0; j < n_key; ++j)
                for (int e = 0; e < HD; ++e) o[e] += alpha[j] * v[kvh * HD + e];
        }
    } else rc = WUBU_INKLING2_ERR_IO;

    /* 6. gated output projection */
    float *Wg = in2_tensor_to_f32(ctx, &L->wgate, NULL);
    float *Wo = in2_tensor_to_f32(ctx, &L->wo, NULL);
    float *gate = (float *)calloc((size_t)qdim, sizeof(float));
    float *ao = (float *)calloc((size_t)d, sizeof(float));
    if (Wg && Wo && gate && ao && rc == WUBU_INKLING2_OK) {
        in2_matvec(Wg, xq, d, qdim, gate);
        for (int i = 0; i < qdim; ++i) gate[i] = attn_out[i] * (1.0f / (1.0f + expf(-gate[i])));
        in2_matvec(Wo, gate, qdim, d, ao);
    } else rc = WUBU_INKLING2_ERR_IO;

    /* 7. same tail as the sliding layer */
    float *pc = in2_tensor_to_f32(ctx, &L->attn_post_conv, NULL);
    float *res = (float *)calloc((size_t)d, sizeof(float));
    if (pc && res && rc == WUBU_INKLING2_OK) {
        in2_shortconv(ao, 1, d, pc, 4, res);
        const int boundary = (cfg->attn_res_block > 0) && (il % cfg->attn_res_block == 0);
        if (!boundary) for (int i = 0; i < d; ++i) res[i] = h[i] + res[i];
    } else rc = WUBU_INKLING2_ERR_IO;

    float *fq = in2_tensor_to_f32(ctx, &L->ffn_res_q, NULL);
    float *mixed = (float *)calloc((size_t)d, sizeof(float));
    float *fn = in2_tensor_to_f32(ctx, &L->ffn_norm, NULL);
    float *moein = (float *)calloc((size_t)d, sizeof(float));
    float *moeout = (float *)calloc((size_t)d, sizeof(float));
    if (fq && mixed && fn && moein && moeout && rc == WUBU_INKLING2_OK) {
        in2_mix(blocks, n_blocks, d, 0, res, fq, 1, d, eps, mixed);
        in2_rmsnorm(mixed, fn, d, eps, moein);
        rc = in2_moe(ctx, m, cfg, il, moein, 1, moeout);
    } else rc = WUBU_INKLING2_ERR_IO;

    float *pm = in2_tensor_to_f32(ctx, &L->ffn_post_conv, NULL);
    float *mo = (float *)calloc((size_t)d, sizeof(float));
    if (pm && mo && rc == WUBU_INKLING2_OK) {
        in2_shortconv(moeout, 1, d, pm, 4, mo);
        for (int i = 0; i < d; ++i) h[i] = res[i] + mo[i];
    } else rc = WUBU_INKLING2_ERR_IO;

    free(state); free(qn); free(kn); free(vn); free(xq); free(xk); free(xv);
    free(Wq); free(qcl); free(q); free(Wk); free(Wv); free(kc); free(vc); free(kp); free(vp);
    free(kraw); free(vraw); free(kt); free(vt); free(k); free(v);
    /* Wrel/Wsk/rcl/P are borrowed views -- not ours to free. */
    free(rs); free(bias); free(sink);
    free(attn_out); free(logit); free(alpha); free(Wg); free(Wo); free(gate); free(ao);
    free(pc); free(res); free(fq); free(mixed); free(fn); free(moein); free(moeout); free(pm); free(mo);
    return rc;
}

/* Whole-tensor dequantise + dq cache + embed live in in2_tensor.c; declared in in2_fwd_internal.h. */


/* Public pass-through so tools/moe_grouped_probe.c can exercise the batched rows primitive exactly as
 * the expert path would call it. One owner for the arithmetic: the probe measures this function, it
 * does not reimplement it. */
int in2_rows_q8_nt_pub(int ty, const void *w, int64_t rb, int n_in, int n_out,
                       const float *X, int nt, float *Y)
{
    return in2_rows_q8_nt(ty, w, rb, n_in, n_out, X, nt, Y);
}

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
