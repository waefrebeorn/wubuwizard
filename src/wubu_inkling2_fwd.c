#define _GNU_SOURCE 1
/* card weight-cache counters: a hit means the tensor never re-crossed the bus */
static long in2_resid_hits, in2_resid_miss;   /* Dl_info/dli_fname for the dladdr diagnostic */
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
typedef void *HMODULE;
/* LoadLibraryA and GetModuleHandleA must name the SAME module. GetModuleHandleA used to return dlopen(NULL),
 * i.e. the main executable, so the scan-time lookup searched the wrong object and every dispatch pointer stayed
 * NULL while the library itself was fine -- "export not found" for a symbol that dlsym finds by hand. */
static HMODULE g_wubu_cuda_mod;
static inline HMODULE LoadLibraryA(const char *p)
{
    if (g_wubu_cuda_mod) return g_wubu_cuda_mod;
    g_wubu_cuda_mod = dlopen((p && p[0]) ? p : "libwubu_cuda.so", RTLD_NOW);
    return g_wubu_cuda_mod;
}
static inline void *GetProcAddress(HMODULE h, const char *n) { return h ? dlsym(h, n) : NULL; }
static inline HMODULE GetModuleHandleA(const char *n)
{
    if (g_wubu_cuda_mod) return g_wubu_cuda_mod;
    const char *e = getenv("IN2_CUDA_DLL");
    return LoadLibraryA(e && e[0] ? e : "libwubu_cuda.so");
}

/* Forward declarations: the removed stub block doubled as these, and the definitions live further down. */
static int in2_f16_lookup(const char *name, void **buf, long long *len);
static int in2_f16_dispatch(long long ident, const void *w, long long wbytes,
                            const float *x, int K, float *y, int n_out);
static int in2_f16_dispatch_m(long long ident, const void *w, long long wbytes,
                              const float *x, int M, int K, float *y, int n_out);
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
extern int wubu_vk_q8_matvec(long long, const void *, int, int, const float *, float *) __attribute__((weak));
extern void wubu_vk_stats(long *, long *, long *, double *, double *) __attribute__((weak));
extern int wubu_vk_ready(void) __attribute__((weak));
extern int wubu_vk_matvec(long long, const void *, int, int, int, const float *, float *) __attribute__((weak));
extern int wubu_vk_matvec_multi(long long, const void *, int, int, int, const float *, int, float *) __attribute__((weak));
extern int wubu_vk_matvec_tiled(long long, const void *, int, int, int, const float *, int, float *) __attribute__((weak));
/* The group/collect/Q2_0 entries had NO declaration here at all, so five call sites were implicit (warnings that C11
 * only tolerates by extension). Declared weak with the header's exact types: same reason as the three above. */
extern int wubu_vk_iq_group_begin(int64_t, const void *, int, int, int, const int *, int, int, const float *) __attribute__((weak));
extern int wubu_vk_iq_supports(int) __attribute__((weak));
static int in2_iq_supports(int ty)
{
    /* Weak: without the lane this must decline rather than claim support. */
    return wubu_vk_iq_supports ? wubu_vk_iq_supports(ty) : 0;
}
extern int wubu_vk_iq_group_np(int64_t, const void *, int, int, int, const int *, int, int, const float *, int, float *);
extern int wubu_vk_iq_group_union(int64_t, const void *, int, int, int, const int *, const int *, int, int, int,
                                  const float *, float *) __attribute__((weak));
extern int wubu_vk_iq_group(int64_t, const void *, int, int, int, const int *, int, int, const float *, float *) __attribute__((weak));
extern int wubu_vk_iq_group_collect(float *) __attribute__((weak));
extern int wubu_vk_q20_group(int64_t, const void *, int, int, const int *, int, int,
                             const float *const *, float **) __attribute__((weak));
extern int wubu_vk_q20_group_m(int64_t, const void *, int, int, const int *, int, int, int, const float *, float *, int);

/* Debug dumps used to be written to "C:/Users/eman5/AppData/Local/Temp/", one Windows user's directory. On this box
 * every one of those fopen calls failed silently, so a dump appeared to run and produced nothing -- and a comparison
 * against the missing file then looked like "no difference". One helper, one place, overridable. IN2_DUMPDIR picks
 * the directory; the default is created on first use. */
#include <sys/stat.h>
static const char *in2_dumpdir(void)
{
    static char d[400];
    if (!d[0]) {
        const char *e = getenv("IN2_DUMPDIR");
        snprintf(d, sizeof d, "%s", e && *e ? e : "/tmp/inkling-dumps");
        mkdir(d, 0777);
    }
    return d;
}
static FILE *in2_dumpf(const char *name)
{
    char p[600];
    snprintf(p, sizeof p, "%s/%s", in2_dumpdir(), name);
    return fopen(p, "wb");
}

/* per-type cost accounting, read out by IN2_TIMETY. Defined at file scope because both matvec paths feed it. */
double in2_gpu_gemm_sec;   /* card time only: what a GPU run is allowed to be quoted on */
long   in2_gpu_gemm_calls;
/* THREE different facts were all written as 256 in this file, so none of them could be audited:
 *   IN2_TYPE_SLOTS  -- the ggml type domain: extent of the per-type counter tables below (indexed by type id);
 *   IN2_MAX_EXPERTS -- CEILING for experts per layer: a compile-time array extent only. The live count is cfg->n_expert;
 *   weights per 256-weight block -- belongs to gguf_block_elems() and is asked, never written. */
#ifndef IN2_TYPE_SLOTS
#define IN2_TYPE_SLOTS 256
#endif
#ifndef IN2_MAX_EXPERTS
#define IN2_MAX_EXPERTS 256
#endif
/* Elements per block for a ggml type, ASKED of the format's owner (gguf_reader.c). A kernel that divides by 256 is right
 * only for the 256-weight formats; anything else needs its own block size and would silently mis-index if it assumed 256. */
static int in2_blk_elems(int ty) { const int e = gguf_block_elems(ty); return e > 0 ? e : 0; }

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
void in2_expert_act(const float *gate, const float *up, int n, float *out);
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
/* The per-shape cost census and the MoE path census are read by the runner on every platform; they sat
 * inside the Windows block by accident of history, which broke the Linux link. */
struct in2_shp_rec { int ni, no, ty; double sec, mn, mx; long n; };
struct in2_shp_rec in2_shp[96]; int in2_shp_n;
struct in2_cs_rec { char name[28]; int entry, ni, no; double sec; long n; };
struct in2_cs_rec in2_cs[512]; int in2_cs_n;

/* True totals, independent of path and thread count: bumped at the top of BOTH public matvec entries, before any
 * dispatch, threading branch or early return. The per-shape table above cannot serve as a total -- it is master-only
 * and it never saw the nt entry's single-token path at all -- so "how much work was done" gets its own storage. */
long long in2_tot_calls, in2_tot_macs;   /* updated with __atomic builtins, so no stdatomic.h dependency here */
static __thread int in2_tot_depth;   /* re-entrancy guard: a counting entry must not be counted twice */

static void in2_tot_add(int ni, int no)
{
    if (in2_tot_depth++ != 0) return;
    __atomic_fetch_add(&in2_tot_calls, 1LL, __ATOMIC_RELAXED);
    __atomic_fetch_add(&in2_tot_macs, (long long) ni * (long long) no, __ATOMIC_RELAXED);
}
static void in2_tot_done(void) { if (in2_tot_depth > 0) in2_tot_depth--; }
static void in2_shp_add(int ni, int no, int ty, double sec)
{
    for (int i = 0; i < in2_shp_n; ++i)
        if (in2_shp[i].ni == ni && in2_shp[i].no == no && in2_shp[i].ty == ty) {
            in2_shp[i].sec += sec; in2_shp[i].n++;
            if (sec < in2_shp[i].mn) in2_shp[i].mn = sec;
            if (sec > in2_shp[i].mx) in2_shp[i].mx = sec;
            return;
        }
    if (in2_shp_n < 96) { in2_shp[in2_shp_n].ni = ni; in2_shp[in2_shp_n].no = no; in2_shp[in2_shp_n].ty = ty;
                          in2_shp[in2_shp_n].sec = sec; in2_shp[in2_shp_n].mn = sec; in2_shp[in2_shp_n].mx = sec;
                          in2_shp[in2_shp_n].n = 1; in2_shp_n++; }
}
static void in2_cs_add2(int entry, const wubu_in2_tensor_t *t, int ni, int no, double sec)
{
    if (!t || !t->info) return;
    /* Master thread only. Every worker reaches this from inside the parallel regions, and letting them all add made the
     * 8-thread census report 11.35x the calls and 10.96x the MACs of the 1-thread census for identical work -- two
     * thread-sums wearing single-thread units, which is how "the parallel path makes 11x more calls" got written down. */
    if (omp_in_parallel()) return;
    for (int i = 0; i < in2_cs_n; ++i)
        if (in2_cs[i].entry == entry && in2_cs[i].ni == ni && in2_cs[i].no == no && strncmp(in2_cs[i].name, t->info->name, 27) == 0) {
            in2_cs[i].sec += sec; in2_cs[i].n++; return;
        }
    if (in2_cs_n < 512) {
        struct in2_cs_rec *r = &in2_cs[in2_cs_n++];
        snprintf(r->name, sizeof r->name, "%s", t->info->name);
        r->entry = entry; r->ni = ni; r->no = no; r->sec = sec; r->n = 1;
    }
}
/* Print the top call sites by total seconds, both entries. The only report that attributes time to a SHAPE, and the
 * shape is what a batching or residency decision is actually about: "dense is 73 %" cannot be acted on, "ffn_gate_up
 * ty16 2304x8192 costs 0.21 s over 3072 calls" can. Lives here because it owns the census struct. */
void in2_cs_report(void)
{
    int idx[512];
    const int m = in2_cs_n < 512 ? in2_cs_n : 512;
    for (int i = 0; i < m; ++i) idx[i] = i;
    for (int i = 1; i < m; ++i) {
        const int v = idx[i]; int j = i - 1;
        while (j >= 0 && in2_cs[idx[j]].sec < in2_cs[v].sec) { idx[j + 1] = idx[j]; --j; }
        idx[j + 1] = v;
    }
    double tot_all = 0.0; long calls_all = 0; double macs_all = 0.0;
    for (int i = 0; i < m; ++i) {
        tot_all += in2_cs[i].sec; calls_all += in2_cs[i].n;
        macs_all += (double) in2_cs[i].ni * (double) in2_cs[i].no * (double) in2_cs[i].n;
    }
    /* MACs come from the census's own (ni, no, n) records, never from tensor names -- estimating them from shapes produced a
     * figure that implied 419 GMAC/s against a 73 GMAC/s DRAM ceiling. A rate with a fabricated denominator is fiction. */
    fprintf(stderr, "CS TOTAL matvec %.3f s over %ld calls, %.2f GMAC (thread-seconds)\n", tot_all, calls_all, macs_all / 1e9);
    fprintf(stderr, "CS MAC RATE %.1f GMAC/s (thread-seconds basis; compare against tools/membw, ~73 GMAC/s DRAM)\n",
            tot_all > 0.0 ? macs_all / tot_all / 1e9 : 0.0);
    fprintf(stderr, "CS %-28s ent     ni x no      calls      sec     us/call\n", "tensor");
    /* Traffic proxy with no privileges: every first touch of an mmap'd weight page is a minor fault, so ru_minflt x 4 KiB
     * bounds the bytes the run actually pulled through the page tables. Without this, "bytes per MAC" is an assumption
     * dressed as a measurement -- and assuming 1 B/MAC is what produced the 52%-of-ceiling figure. */
    { struct rusage _ru; double _pg = 0.0;
      if (getrusage(RUSAGE_SELF, &_ru) == 0) _pg = (double) _ru.ru_minflt * 4096.0;
      fprintf(stderr, "CS TRAFFIC %.2f GB touched (%.0f minor faults x 4 KiB), %.2f B/MAC\n",
              _pg / 1e9, _pg / 4096.0, (double) __atomic_load_n(&in2_tot_macs, __ATOMIC_RELAXED) > 0 ? _pg / (double) __atomic_load_n(&in2_tot_macs, __ATOMIC_RELAXED) : 0.0); }
    fprintf(stderr, "CS TRUE TOTAL %lld calls, %.3f GMAC (path- and thread-independent)\n",
            (long long) __atomic_load_n(&in2_tot_calls, __ATOMIC_RELAXED), (double) __atomic_load_n(&in2_tot_macs, __ATOMIC_RELAXED) / 1e9);
    for (int i = 0; i < m && i < 12; ++i) {
        const struct in2_cs_rec *r = &in2_cs[idx[i]];
        fprintf(stderr, "CS %-28s %3d %5d x %-5d %8ld %8.3f %9.1f\n",
                r->name, r->entry, r->ni, r->no, r->n, r->sec, r->n ? r->sec / r->n * 1e6 : 0.0);
    }
    in2_cs_n = 0;
}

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
#ifdef _WIN32
#define IN2_PATH_SEP "\\"
#else
#define IN2_PATH_SEP "/"
#endif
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
        if ((i & 63) == 0 && i + 256 < n) __builtin_prefetch(w + i + 256, 0, 3);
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

static int in2_try_f16(const wubu_in2_tensor_t *t, int64_t elem_off, const float *x, int n_out, int n_in, float *y)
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
    if (in2_f16_lookup(t->info->name, &fb, &fby) != 0) {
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
    int rc = in2_f16_dispatch((long long) t->file_offset, fb, fby, x, n_in, y, n_out);
    { static long long hits = 0;
      if (rc == 0) { hits++; if (hits == 1) fprintf(stderr, "F16 HIT first: %s K=%d n_out=%d\n", t->info->name, n_in, n_out); }
      else { g_f16_stat[7]++; if (getenv("IN2_GPU_TRACE")) fprintf(stderr, "F16 miss %s rc=%d\n", t->info->name, rc); } }
    if (big) fprintf(stderr, "HEADTRY dispatch %s rc=%d (%s)\n", t->info->name, rc, rc == 0 ? "GPU TOOK IT" : "declined, CPU fallback");
    return rc == 0;
}
static int in2_try_f16_m(const wubu_in2_tensor_t *t, const float *x, int nt, int n_out, int n_in, float *y)
{
    if (nt < 2 || !getenv("IN2_GPU_F16")) return 0;
    if (!t || !t->info || !t->info->name[0]) return 0;
    if (strstr(t->info->name, "exps")) return 0;
#ifdef _OPENMP
    if (omp_in_parallel()) return 0;
#endif
    void *fb; long long fby;
    if (in2_f16_lookup(t->info->name, &fb, &fby) != 0) return 0;
    long long need = (long long) n_in * (long long) n_out * 2;
    if (fby != need) {
        if (getenv("IN2_GPU_TRACE")) fprintf(stderr, "F16M size mismatch %s need=%lld got=%lld\n", t->info->name, need, fby);
        return 0;
    }
    int rc = in2_f16_dispatch_m((long long) t->file_offset, fb, fby, x, nt, n_in, y, n_out);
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
static int in2_rows_parallel(int ty, const void *w, size_t rb, int n,
                             const void *const *act, int nt, float *const *out, int n_out)
{
    const int NT = wubu_in2_threads();
    if (getenv("IN2_NO_ROWPOOL")) return 0;   /* kill switch for the A/B */
    if (NT < 2) return 0;
    /* How small a call is worth a fork/join. Every ty8 projection in the q/kv phases is 1024-3072 rows, and an
     * 8-way split of 1024 rows leaves 128 rows = 311 KB per thread, which a fork/join can easily eat. IN2_ROWMIN
     * lets the threshold be measured instead of guessed (default = the old 256). */
    { const char *rm = getenv("IN2_ROWMIN"); const int rmin = rm ? atoi(rm) : 256;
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
    if (ty >= 0 && ty < 256) { in2_ty_sec[ty] += in2_hires_now() - _p0; in2_ty_calls[ty] += 1; }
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
static int g_force_cache;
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

/* High-resolution clock. clock() on Windows/MSYS resolves at ~15.6 ms, so every region shorter than that reads as
 * exactly 0.000 s - which is why in2_mix, the arq load, the post-mlp conv and the callocs all measured 0.000 while
 * their sum over 40 layer visits is real. That aliasing produced three contradictory answers from the same span. */
static double in2_now(void)
{
#ifdef _WIN32
    static LARGE_INTEGER freq;
    LARGE_INTEGER c;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)freq.QuadPart;
#else
    /* WALL time. This used to be clock()/CLOCKS_PER_SEC, which is CPU time summed over every
     * thread: with 8 workers a section could report 4.3x the wall clock, and the eight phase slots
     * summed to 9.48 s inside a 2.2 s run. Every phase figure produced before this change (the
     * "moe = 86 ms/token" included) is CPU-time, not elapsed time, and is not comparable to a tok/s
     * number. Phase timing must be wall. */
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}
static double _tkh;    /* high-res companion to _tk */
/* Thread 0 accumulates, because the slots straddle OpenMP regions. Note the FIRST diagnosis of the
 * 9.5 s-in-a-2.2 s-run anomaly was wrong: it was not threads double-counting, it was in2_now()
 * returning CPU time (clock()) summed over every thread. The real fix is below in in2_now(). */
#define TKPH(i) do { const double _n = in2_now(); \
    if (omp_get_thread_num() == 0) in2_phase[i] += _n - _tkh; \
    _tkh = _n; } while (0)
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
static int in2_moe_gpu_gate_up(gguf_ctx *ctx, wubu_in2_tensor_t *t, int64_t elem_off, const float *X,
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
        const long long idn = 0x5000 + (long long)((uintptr_t)t & 0xffff) * 256 + ex;
        const int rc = wubu_cuda_resident_iq2_q8k_nt(idn, w, (unsigned long long)((int64_t)n_out * rb), cQb, nb, d, G, n_out);
        return rc == 0 ? 0 : -1;
    }
    if (nb != 1) return -1;
    const long long ident = 0x4000 + (long long)((uintptr_t)t & 0xffff) * 256 + ex;
    return wubu_cuda_resident_iq2_matvec(ident, w, (unsigned long long)((int64_t)n_out * rb), X, d, G, n_out);
}

/* One launch for a whole expert group of one token. All eight experts share that token's activation, which is exactly the shape
 * the group entry was written for: stage x once, launch every expert's GEMV back to back on one stream, sync once. The
 * per-expert entry measured 27 % SLOWER here (1.545 -> 1.959 s at 8 tokens) because it pays a lane lock and a sync per expert,
 * so the group call is not an optimisation of that path -- it is the only shape that can win. */
static void *in2_cuda_mod(void);
typedef int (*in2_submit_fn)(int, long long, const void *, unsigned long long, const float *, int, float *, int);
typedef int (*in2_upload_fn)(const void *);
typedef int (*in2_multi19_fn)(int, const long long *, const void *const *, const unsigned long long *,
                              const float *const *, int, float **, int);
extern const void *wubu_iq1s_grid(void);


/* One expert's gate-up, activation and down projection, split out of the layer loop so the SAME code can run twice
 * around the card's turn: once for the experts the CPU owns while the card is working, and once for the experts the card
 * answered (`gu_done`, gk already filled), after the collect. The alternative -- a second copy of these 120 lines of
 * quantisation and offset subtleties -- is exactly the sort of duplicate that drifts. */
static void in2_moe_gpu_probe(gguf_ctx *ctx, wubu_in2_tensor_t *t, int64_t elem_off, const float *X,
                              int nb, int n_out, int d, const float *G_cpu, int layer, int expert, int ty);

/* How many leading experts of the current layer-visit the card is answering. Set by in2_moe_gpu_group: the whole visit in
 * the plain case, half of it when IN2_VK_SPLIT is on, in which case the submission is still open and the caller collects
 * after giving the CPU threads the other half. */
int in2_moe_card_n;
int in2_moe_card_open;   /* the card's submission is outstanding: the caller must collect before using g */

typedef struct {
    gguf_ctx *ctx;
    const wubu_in2_layer_t *L;
    const int *idx;
    int got, d, DFF, q2b, il;
    int64_t t;
    const float *x;
    float *g, *act, *eo;
    const float *gs;
} in2_moe_xargs;

/* PROBE (IN2_MOE_BATCH_VK): the layer-major down result, published to the expert worker. File-scope because
 * in2_moe_expert_one takes a const positional initialiser that every lane builds; adding fields there would touch
 * all of them. in2_moe is called once per layer-visit, so there is no concurrency between writers. */
static const float *g_mv_eo = NULL;
static int g_mv_on = 0;

/* Declared here because the down call site inside expert_one needs the one-expert lane entry, defined below it. */
static int in2_moe_gpu_group(gguf_ctx *ctx, wubu_in2_tensor_t *t, const int *idx, int got, const float *x, float *G,
                             int d, int n_out, int ty);
static void in2_moe_expert_one(const in2_moe_xargs *a, int k, int gu_done, int *bad) {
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
                                for (int i = 0; i < 256; ++i) xd[b * 256 + i] = (float) qb[b].qs[i] * qb[b].d;
                            const int64_t rb_gu = gguf_raw_size(16, d);
                            const unsigned char *bgu = wubu_inkling2_map_ptr(ctx, &L->gate_up);
                            if (rb_gu > 0 && bgu && wubu_cuda_resident_iq2_matvec) {
                                const unsigned char *wg = bgu + (int64_t) e * (int64_t) (2 * DFF) * rb_gu;
                                const long long idg = 0x7000 + (long long) ((uintptr_t) &L->gate_up & 0xffff) * 256 + e;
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
                                if (getenv("IN2_GRP_PARITY_Q8") && (d % 256) == 0) {
                                    const int nbq = d / 256;
                                    block_q8_K *qb = (block_q8_K *) malloc(sizeof(block_q8_K) * (size_t) nbq);
                                    float *xr = (float *) malloc(sizeof(float) * (size_t) d);
                                    float *ref2 = (float *) malloc(sizeof(float) * (size_t) (2 * DFF));
                                    if (qb && xr && ref2) {
                                        quantize_row_q8_K(x + (size_t) t * d, qb, d);
                                        for (int i = 0; i < d; ++i)
                                            xr[i] = (float) qb[i / 256].qs[i % 256] * qb[i / 256].d;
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
                    if (g_mv_on) {   /* the layer-major launch already produced this (t,k) slice */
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
                                if (ref && in2_matvec_quant(ctx, &L->down, (int64_t) e * d * DFF, ak, d, DFF, ref) == WUBU_INKLING2_OK) {
                                    double mr = 0, sc = 0; long wi = -1;
                                    for (int i = 0; i < d; ++i) {
                                        const double dd = fabs((double) ref[i] - (double) ok[i]);
                                        if (dd > mr) { mr = dd; wi = i; }
                                        if (fabs((double) ref[i]) > sc) sc = fabs((double) ref[i]);
                                    }
                                    fprintf(stderr, "DNPAR il=%d e=%d maxabs=%.3e maxrel=%.3e at=%ld card=%.9g cpu=%.9g\n",
                                            il, e, mr, sc > 0 ? mr / sc : 0.0, wi, wi >= 0 ? ok[wi] : 0.0,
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
                                        if (dwb && wi >= 0 && wi < d) {
                                            const size_t rbb = (size_t) (DFF / 64) * 36;
                                            const unsigned char *rw = dwb + ((size_t) e * (size_t) d + (size_t) wi) * rbb;
                                            double ex = 0;
                                            for (int j = 0; j < DFF; ++j) {
                                                const int bb = j >> 6, wj = j & 63;
                                                const unsigned char *blk = rw + (size_t) bb * 36;
                                                const float s_ = ue4m3_to_f32(blk[wj >> 4]);
                                                const unsigned char by = blk[4 + (wj >> 1)];
                                                const int nib = (wj & 1) ? (by >> 4) : (by & 0xF);
                                                ex += (double) CB[nib] * (double) s_ * (double) ak[j];
                                            }
                                            fprintf(stderr, "DNPAR-3WAY at=%ld exact=%.9g card=%.9g cpu=%.9g | card-exact=%.3e cpu-exact=%.3e\n",
                                                    wi, ex, ok[wi], ref[wi], fabs((double) ok[wi] - ex), fabs((double) ref[wi] - ex));
                                        }
                                    }
                                    float *akt = (float *) malloc(sizeof(float) * (size_t) DFF);
                                    float *ref2 = (float *) malloc(sizeof(float) * (size_t) d);
                                    if (akt && ref2) {
                                        memcpy(akt, ak, sizeof(float) * (size_t) DFF);
                                        memset(akt + 1024, 0, sizeof(float) * (size_t) (DFF - 1024));
                                        if (in2_matvec_quant(ctx, &L->down, (int64_t) e * d * DFF, akt, d, DFF, ref2) == WUBU_INKLING2_OK) {
                                            double m2 = 0, s2 = 0;
                                            for (int i = 0; i < d; ++i) {
                                                const double dd = fabs((double) ref2[i] - (double) ok[i]);
                                                if (dd > m2) m2 = dd;
                                                if (fabs((double) ref2[i]) > s2) s2 = fabs((double) ref2[i]);
                                            }
                                            fprintf(stderr, "DNPAR-TAILZERO maxabs=%.3e maxrel=%.3e (full was %.3e)\n",
                                                    m2, s2 > 0 ? m2 / s2 : 0.0, sc > 0 ? mr / sc : 0.0);
                                        }
                                    }
                                    free(akt); free(ref2);
                                }
                                free(ref);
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

static int in2_moe_gpu_group_u(gguf_ctx *ctx, wubu_in2_tensor_t *t, const int *idx, int got, const float *x, float *G,
                               int d, int n_out, int ty, const int *epos, int n_entries, int n_pos);

static int in2_moe_gpu_group(gguf_ctx *ctx, wubu_in2_tensor_t *t, const int *idx, int got, const float *x, float *G,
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
static int in2_moe_chain_visit(gguf_ctx *ctx, wubu_in2_layer_t *L, const int *idx, int got, const float *x,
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

static int in2_moe_gpu_group_u(gguf_ctx *ctx, wubu_in2_tensor_t *t, const int *idx, int got, const float *x, float *G,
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
        if (getenv("IN2_DN_LANE") && ty == 40)
            fprintf(stderr, "DNMAP vbase=%s vrows=%lld d=%d n_out=%d\n", vbase ? "ok" : "NULL", (long long) vrows, d, n_out);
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

static void in2_moe_gpu_probe(gguf_ctx *ctx, wubu_in2_tensor_t *t, int64_t elem_off, const float *X,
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
    const long long ident = 0x4000 + (long long)((uintptr_t)t & 0xffff) * 256 + ex;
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
static int in2_ty_verified(int ty)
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
void in2_matvec(const float *W, const float *x, int n_in, int n_out, float *y);
void in2_shortconv(const float *x, int n_tok, int channels, const float *w, int k, float *out);
void in2_l2_clip(float *x, const float *scale, int n_head, int dim, float threshold);
void in2_rel_bias_table(const float *rel_states, const float *P, int n_head, int d_rel, int extent, float *bias);
void in2_expert_act(const float *gate, const float *up, int n, float *out);
int  in2_dequant_slice(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t elem_off, int64_t n_elems, float *dst);
int  in2_matvec_quant(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t elem_off,
                      const float *x, int n_out, int n_in, float *y);
int  in2_router(const float *x, const float *W, const float *corr_bias, int n_expert, int d_model,
                int top_k, float scale, int *idx, float *w);
int  in2_moe(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
             int il, const float *x, int n_tok, float *out);
/* KV cache hook. The forward pass still computes every position, so this only exercises the store path: each
 * visit writes its final (post-clip / post-norm) K and V rows plus the raw rows the 4-tap conv will need, then
 * reads them back and compares. Nothing consumes the cache yet, which is why it is gated and why a wrong index
 * cannot affect a single number the engine produces. */
static in2_kv_t *g_kv;
static int g_visit;
static int g_kv_pos;

/* shared with the full-attention layers, which live in another translation unit but must use the same visit
 * numbering or their rows land in a different slot every pass */
in2_kv_t *in2_kv_current(int *visit, int *pos0)
{
    if (visit) *visit = g_visit;
    if (pos0) *pos0 = g_kv_pos;
    return g_kv;
}
void in2_kv_advance(void) { ++g_visit; }

/* Called once per forward: visits always start at zero for a step, and the step's first token sits at pos0.
 * Without this a second step would number its visits 45..90 and every lookup past the allocation would return
 * NULL, which the attention loops skip - a silently truncated context rather than a loud failure. */
void in2_kv_begin(int pos0) { g_visit = 0; g_kv_pos = pos0; }

/* Second history record for the two convs that are not K/V: the residual conv after attention and the MoE conv.
 * They carry three positions of history each, at d_model rather than kdim, so they get their own cache instance
 * with the same visit numbering (kraw = residual stream, vraw = moe stream). Missing these is why a 1-token step
 * produced different tokens from a full recompute: K and V were cached, these two were still pad-with-zeros. */
static in2_kv_t *g_kv2;

/* --- Per-stream state, step 1: N streams, one active ------------------------------------------------
 * A stream is a pair of cache instances (rows + the residual-stream conv, and the conv-only companion) plus the base
 * position it owns. That is all the state this engine keeps per sequence: the 4-tap conv history already lives inside
 * in2_kv_t as kraw/vraw, so nothing needs lifting out of the hot path. With one stream attached the pointers are
 * byte-for-byte what the single-stream code used, which is what makes this inert until a second stream exists. */
#define IN2_MAX_STREAMS 8
typedef struct { in2_kv_t *kv; in2_kv_t *kv2; int base; } in2_stream_t;
static in2_stream_t g_streams[IN2_MAX_STREAMS];
static int          g_stream_cur = 0;
static in2_kv_t     g_boot2[IN2_MAX_STREAMS];   /* one conv-only companion per stream */

int in2_stream_attach(int i, in2_kv_t *kv, in2_kv_t *kv2, int base)
{
    if (i < 0 || i >= IN2_MAX_STREAMS) return -1;
    g_streams[i].kv = kv; g_streams[i].kv2 = kv2; g_streams[i].base = base;
    return 0;
}

int in2_stream_use(int i)
{
    if (i < 0 || i >= IN2_MAX_STREAMS) return -1;
    g_stream_cur = i;
    if (g_streams[i].kv)  g_kv  = g_streams[i].kv;
    if (g_streams[i].kv2) g_kv2 = g_streams[i].kv2;
    g_kv_pos = g_streams[i].base;
    return 0;
}

int in2_stream_current(void) { return g_stream_cur; }

/* Create stream N sharing this cache's K/V rows but owning its conv history, at a base position far from stream 0's.
 * Nothing calls this yet; it exists so a two-stream harness is three calls (new, use, forward) instead of re-deriving the
 * companion cache. Returns the stream id, or -1. */
int in2_stream_new(int base)
{
    const in2_kv_t *ref = g_streams[0].kv2 ? g_streams[0].kv2 : g_kv2;
    if (!ref) return -1;
    const int dim = ref->dim, n_visit = ref->n_visit;
    for (int i = 1; i < IN2_MAX_STREAMS; ++i) {
        if (g_streams[i].kv2) continue;
        if (in2_kv_init(&g_boot2[i], n_visit, dim, 3, 3) != 0) return -1;
        g_streams[i].kv  = g_streams[0].kv;
        g_streams[i].kv2 = &g_boot2[i];
        g_streams[i].base = base;
        return i;
    }
    return -1;
}
/* The first absolute position the active stream owns. A token must never attend a row below it, even when the sliding
 * window would reach there: with one stream the base is 0 and every bound below is unchanged. */
int in2_stream_base(void) { return g_streams[g_stream_cur].base; }

/* Sequence-state rollback for speculative verification. g_kv carries the residual stream's 4-tap conv history, g_kv2 the
 * attention-output and MoE convs (window 3). Save before verifying drafts, restore + rewind when fewer are accepted than
 * were verified, and replay the accepted tokens so both histories are rebuilt at the true prefix. */
int in2_state_save(void)
{
    int rc = -1;
    if (g_kv)  { if (in2_kv_conv_save(g_kv)  == 0) rc = 0; }
    if (g_kv2) { if (in2_kv_conv_save(g_kv2) == 0) rc = 0; }
    return rc;
}

void in2_state_restore(void)
{
    if (g_kv)  in2_kv_conv_restore(g_kv);
    if (g_kv2) in2_kv_conv_restore(g_kv2);
}

void in2_state_rewind(int from_pos)
{
    if (g_kv)  in2_kv_rewind(g_kv,  from_pos);
    if (g_kv2) in2_kv_rewind(g_kv2, from_pos);
}
/* Probe support: copy the stored K row for every visit at one absolute position, so a batched forward and a sequential
 * one can be compared row by row and the first differing visit identified. Stride is caller-supplied and must be >=
 * g_kv->dim (1024 here, NOT d_model). */
int in2_probe_rows(int pos, float *out, int stride, int *out_dim)
{
    if (!g_kv || !out) return -1;
    const int dim = g_kv->dim;
    if (stride < dim) return -1;
    if (out_dim) *out_dim = dim;
    for (int v = 0; v < g_kv->n_visit; ++v) {
        const float *r = in2_kv_k(g_kv, v, pos);
        if (r) memcpy(out + (size_t)v * (size_t)stride, r, sizeof(float) * (size_t)dim);
        else   memset(out + (size_t)v * (size_t)stride, 0, sizeof(float) * (size_t)stride);
    }
    return g_kv->n_visit;
}

int g_kv_window = 0;   /* ring size of the K/V cache, 0 = linear slots */

/* Per-token stream ids for a batch that spans sequences. NULL (every caller today) keeps the batch conv. When it is set,
 * the tokens cannot share one convolution: the 4-tap history is per stream, so the batch is walked token by token on the
 * single-token path, which reads that stream's three rows and appends to it. Correctness first -- the batching win lives
 * in the dense and MoE blocks, which stay batched either way. */
static const int *g_conv_ids;
void in2_conv_set_ids(const int *ids) { g_conv_ids = ids; }

/* One token's conv against that stream's stored three rows. A leaf on purpose: the batch walk below used to recurse into
 * in2_conv_stream itself, which cost the single-token path its inlining and turned a 0.1 s token into a 45 s one
 * (measured: e6cc222a 418 ms vs 5e0ff6d4 >45 s at n_tok=1, identical source apart from the recursive call). */
static void in2_conv_one(in2_kv_t *kvc, int vvis, int which, const float *x, int ch, const float *w, int k, float *out)
{
    const float *hist = which ? in2_kv_hist_v(kvc, vvis, 3) : in2_kv_hist_k(kvc, vvis, 3);
    in2_kv_conv_row(hist, x, ch, w, k, out);
    if (which) in2_kv_store_row_v(kvc, vvis, x);
    else       in2_kv_store_row_k(kvc, vvis, x);
}

static void in2_conv_stream(in2_kv_t *kvc, int vvis, int which, const float *x, int n_tok,
                            int ch, const float *w, int k, float *out)
{
    if (!kvc) { in2_shortconv(x, n_tok, ch, w, k, out); return; }
    if (g_conv_ids && n_tok > 1) {
        const int keep = kvc->conv_stream;
        for (int t = 0; t < n_tok; ++t) {
            /* Clamp to the cache's own stream count. The conv buffers are sized [stream][visit][3][dim] at init from
             * IN2_KV_STREAMS, so an id at or above n_stream would write past kraw/vraw -- a heap overflow reachable the
             * moment a harness passes ids {0,1} while the cache was built with the default of one stream. Clamping turns
             * that into "two streams share the first history", which is wrong but bounded and visible in the output. */
            int sid = g_conv_ids[t];
            if (sid < 0) sid = 0;
            if (sid >= kvc->n_stream) sid = kvc->n_stream - 1;
            kvc->conv_stream = sid;
            in2_conv_one(kvc, vvis, which, x + (size_t)t * ch, ch, w, k, out + (size_t)t * ch);
        }
        kvc->conv_stream = keep;
        return;
    }
    if (n_tok == 1) {
        in2_conv_one(kvc, vvis, which, x, ch, w, k, out);
    } else {
        /* A real batch. The batch conv alone is NOT enough: it convolves inside the batch and pads the first taps with
         * zeros, so at pos0 > 0 the first tokens lose the three history rows that precede them. That made every
         * multi-token call at a non-zero offset wrong (chunked prefill, speculative verification) while pos0 == 0 -
         * full prefill - stayed correct, because there is no history there. Seed the conv with the stored history and
         * keep only the rows belonging to the batch. */
        const float *hist = which ? in2_kv_hist_v(kvc, vvis, 3) : in2_kv_hist_k(kvc, vvis, 3);
        const int seeded = 3 + n_tok;
        float *cat = (float *)malloc(sizeof(float) * (size_t)seeded * (size_t)ch);
        float *tmp = (float *)malloc(sizeof(float) * (size_t)seeded * (size_t)ch);
        if (cat && tmp) {
            if (hist) memcpy(cat, hist, sizeof(float) * 3u * (size_t)ch);
            else      memset(cat, 0, sizeof(float) * 3u * (size_t)ch);
            memcpy(cat + 3u * (size_t)ch, x, sizeof(float) * (size_t)n_tok * (size_t)ch);
            in2_shortconv(cat, seeded, ch, w, k, tmp);
            memcpy(out, tmp + 3u * (size_t)ch, sizeof(float) * (size_t)n_tok * (size_t)ch);
        } else {
            in2_shortconv(x, n_tok, ch, w, k, out);   /* fall back rather than fail */
        }
        free(cat); free(tmp);
        const int from = n_tok > 3 ? n_tok - 3 : 0;
        for (int t = from; t < n_tok; ++t) {
            if (which) in2_kv_store_row_v(kvc, vvis, x + (size_t)t * ch);
            else       in2_kv_store_row_k(kvc, vvis, x + (size_t)t * ch);
        }
    }
}

/* same two streams, reachable from the full-attention translation unit */
void in2_conv_stream_res(int vvis, const float *x, int n_tok, int ch, const float *w, int k, float *out)
{ in2_conv_stream(g_kv2, vvis, 0, x, n_tok, ch, w, k, out); }
void in2_conv_stream_moe(int vvis, const float *x, int n_tok, int ch, const float *w, int k, float *out)
{ in2_conv_stream(g_kv2, vvis, 1, x, n_tok, ch, w, k, out); }

void in2_kv_attach(in2_kv_t *kv, int pos0)
{
    g_kv = kv;
    g_visit = 0;
    g_kv_pos = pos0;
}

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
static void *in2_gpu_batch_fn;
static void *in2_gpu_batch_res_fn;
static long in2_dn_vk_hits;
static void *in2_gpu_q2_0_grp;   /* wubu_cuda_resident_q2_0_group: a layer's Q2_0 down projections in one submission */
static void *in2_gpu_iq1s_fn;   /* wubu_cuda_resident_iq1s_matvec: ty19 is 6 expert tensors holding most of the file */  /* same, but gathers device-to-device from resident slots - the H2D gather cost
                                     * 250 MB/token and measured SLOWER than per-expert calls (5804 vs 5120 ms) */   /* batched expert matvec: one launch per layer instead of one per expert */
static int   in2_gpu_state;      /* 0 = untried, 1 = ready, -1 = not available */
static double in2_gpu_sec;
static int64_t in2_gpu_calls;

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

/* ---- f16 dense lane: host loader + DLL dispatch (IN2_GPU_F16). Loads each tensor's materialized f16 file
 * (dir from IN2_F16_DIR, names like idxNNNN_<tensor>.f16) once and calls wubu_cuda_resident_f16_matvec, which
 * keeps the weights resident on the card. Only whole dense tensors (elem_off==0, no "exps") take this path. */
#define IN2_F16_MAX 2048
#define IN2_F16_NLEN 96
static char  g_f16_name[IN2_F16_MAX][IN2_F16_NLEN];
static char  g_f16_path[IN2_F16_MAX][260];
static void *g_f16_buf[IN2_F16_MAX];
static long long g_f16_len[IN2_F16_MAX];
static int   g_f16_cnt = -1;      /* -1 = not scanned */
static void *g_f16_fn  = NULL;    /* wubu_cuda_resident_f16_matvec */
static void *g_f16_m_fn = NULL;   /* wubu_cuda_resident_f16_gemm (batched, M tokens) */
static int   g_f16_fn_tried = 0;

static void in2_f16_scan(void)
{
    if (g_f16_cnt >= 0) return;
    g_f16_cnt = 0;
    const char *dir = getenv("IN2_F16_DIR");
    if (!dir || !dir[0]) return;
    char pat[600]; snprintf(pat, sizeof pat, "%s\\*.f16", dir);
#ifdef _WIN32
    WIN32_FIND_DATAA fd; HANDLE hd = FindFirstFileA(pat, &fd);
    if (hd == INVALID_HANDLE_VALUE) return;
    do {
        const char *cf = fd.cFileName;
#else
    (void) pat;
    DIR *dp = opendir(dir);
    if (!dp) return;
    struct dirent *de2;
    while ((de2 = readdir(dp))) {
        const char *cf = de2->d_name;
#endif
        if (cf[0] == '.' || strstr(cf, "_ref.f32")) continue;
        /* idxNNNN_<name>.f16 -> <name> */
        const char *us = strchr(cf, '_'); if (!us) continue;
        const char *nm0 = us + 1; size_t nl = strlen(nm0);
        if (nl <= 4 || strcmp(nm0 + nl - 4, ".f16") != 0) continue;
        nl -= 4;
        if (nl >= IN2_F16_NLEN || g_f16_cnt >= IN2_F16_MAX) continue;
        memcpy(g_f16_name[g_f16_cnt], nm0, nl); g_f16_name[g_f16_cnt][nl] = 0;
        snprintf(g_f16_path[g_f16_cnt], sizeof g_f16_path[0], "%s" IN2_PATH_SEP "%s", dir, cf);
        g_f16_buf[g_f16_cnt] = NULL; g_f16_len[g_f16_cnt] = 0;
        g_f16_cnt++;
#ifdef _WIN32
    } while (FindNextFileA(hd, &fd));
    FindClose(hd);
#else
    }
    closedir(dp);
#endif
    fprintf(stderr, "F16: scanned %d tensors from %s\n", g_f16_cnt, dir);
}

/* returns 0 and fills *buf/*len (cached host f16 bytes, header skipped) for a tensor name */
static int in2_f16_lookup(const char *name, void **buf, long long *len)
{
    in2_f16_scan();
    for (int i = 0; i < g_f16_cnt; ++i) {
        if (strcmp(g_f16_name[i], name) != 0) continue;
        if (!g_f16_buf[i]) {
            /* mmap, not malloc+fread. Copying every sidecar into anonymous memory duplicated the whole model in
             * RAM (3 GB) and paid a full file read on first touch of each tensor; mapping lets the page cache
             * hold one copy, faults in only what is used, and lets the kernel evict under pressure. */
            int fd = open(g_f16_path[i], O_RDONLY);
            if (fd < 0) return -1;
            long long d0 = 0, d1 = 0;
            if (pread(fd, &d0, 8, 0) != 8 || pread(fd, &d1, 8, 8) != 8) { close(fd); return -1; }
            long long nb = d0 * d1 * 2;
            /* mmap offsets must be page-aligned, so map from 0 and skip the 16-byte dim header by hand. Passing 16
             * returned EINVAL for EVERY tensor, which made the lane dead while the counters still read plausibly --
             * the run then measured pure baseline and looked like "break-even". */
            void *m = mmap(NULL, (size_t) nb + 16, PROT_READ, MAP_PRIVATE, fd, 0);
            close(fd);
            if (m == MAP_FAILED) return -1;
            void *b = (char *) m + 16;
            g_f16_buf[i] = b; g_f16_len[i] = nb;
        }
        *buf = g_f16_buf[i]; *len = g_f16_len[i];
        return 0;
    }
    return -1;
}

static int in2_f16_dispatch(long long ident, const void *w, long long wbytes,
                            const float *x, int K, float *y, int n_out)
{
    if (!g_f16_fn_tried) {
        g_f16_fn_tried = 1;
        const char *nm = getenv("IN2_CUDA_DLL");
        HMODULE h = LoadLibraryA(nm && nm[0] ? nm : "wubu_cuda.dll");
        /* IN2_GPU_F16X selects the float-activation GEMV (half weights, float activations, float accumulation),
         * which measured 6.840e-07 against the double reference where the cuBLAS lane measured 1.171e-03 -- the
         * difference is the f16 rounding of the ACTIVATION, not of the weights. */
        const char *xsym = getenv("IN2_GPU_F16X") ? "wubu_cuda_resident_f16_matvec_x"
                                                 : "wubu_cuda_resident_f16_matvec";
        if (h) g_f16_fn = (void *) (size_t) GetProcAddress(h, xsym);
        if (!g_f16_fn) fprintf(stderr, "F16: DLL export wubu_cuda_resident_f16_matvec not found\n");
    }
    if (!g_f16_fn) return -1;
    typedef int (*sig_t)(long long, const void *, unsigned long long, const float *, int, float *, int);
    return ((sig_t) g_f16_fn)(ident, w, (unsigned long long) wbytes, x, K, y, n_out);
}

/* Try the whole-tensor f16 GPU matvec. Returns 1 if it computed y (caller returns OK), else 0. Dense tensors
 * only (elem_off==0, no "exps"). Skips inside an OpenMP region: the DLL's shared activation scratch is not
 * thread-safe, so only the single-threaded entry may call it. */
/* BIG-CALL TRACE. The head (n_out = vocab = 201024) is ~25% of decode and never appears in the f16 trace, but the
 * existing HIT print is once-only, so silence proved nothing either way. Every gate below now reports WHY a large
 * call was declined. If NO "HEADTRY" line appears at all, the head never reaches this function and the divergence is
 * upstream in in2_matvec_quant or its caller - which is a definitive answer, not an inference. */
/* Batched sibling of in2_f16_dispatch: one cuBLAS GEMM at M tokens instead of M serial GEMVs. */
static int in2_f16_dispatch_m(long long ident, const void *w, long long wbytes,
                              const float *x, int M, int K, float *y, int n_out)
{
    if (!g_f16_m_fn) {
        const char *nm = getenv("IN2_CUDA_DLL");
        HMODULE h = LoadLibraryA(nm && nm[0] ? nm : "wubu_cuda.dll");
        if (h) g_f16_m_fn = (void *) (size_t) GetProcAddress(h, "wubu_cuda_resident_f16_gemm");
        if (!g_f16_m_fn) return -1;
    }
    typedef int (*sig_t)(long long, const void *, unsigned long long, const float *, int, int, float *, int);
    return ((sig_t) g_f16_m_fn)(ident, w, (unsigned long long) wbytes, x, M, K, y, n_out);
}

/* Batched f16 dense GEMM: the whole prompt in one call. Returns 1 if it computed Y[nt][n_out]. */

/* Vulkan twin of wubu_cuda_moe_batch. The CUDA init below is the only thing that ever set in2_gpu_state = 1, so on a
 * box with no CUDA DLL every `in2_gpu_state == 1` branch stayed dark -- lane 2, the resident expert path and the q2_0
 * group all gated on a backend that is not present here, while the Vulkan lane was up and dispatching. The lane takes a
 * host pointer plus explicit geometry, so it can serve the same contract: one submit per expert, and because the id is
 * the slab's own address each expert lands in the lane's cache under its own key instead of the whole tensor being
 * re-packed every visit. */
static int in2_vk_moe_batch(int type, const void *const *w, int n_exp, size_t wbytes_each,
                            const void *act, int act_bytes, float *y, int K, int n_rows)
{
    (void) wbytes_each;
    if (act_bytes != K * (int) sizeof(float)) return -1;   /* q8-block activations stay on the CPU path */
    const float *x = (const float *) act;
    for (int k = 0; k < n_exp; ++k) {
        const int64_t id = (int64_t) 0xAB0000000000LL | (int64_t) (((uintptr_t) w[k] >> 6) & 0xFFFFFFFFFFFFLL);
        if (wubu_vk_matvec(id, w[k], type, n_rows, K, x, y + (size_t) k * (size_t) n_rows) != 0) return -1;
    }
    return 0;
}

static void in2_gpu_init_vk(void)
{
    if (!wubu_vk_ready()) return;
    in2_gpu_state = 1;
    in2_gpu_batch_fn = (void *) in2_vk_moe_batch;
    if (getenv("IN2_REACH")) fprintf(stderr, "GPUBACKEND vulkan lane ready -> in2_gpu_state=1\n");
}

/* The lane comes up on first matvec, long after this init runs, so readiness has to be sampled at the point of use --
 * at load time wubu_vk_ready() is still 0 and the fallback above would never fire. */
static int in2_gpu_ready(void)
{
    if (in2_gpu_state != 1 && wubu_vk_ready && wubu_vk_ready()) in2_gpu_init_vk();
    return in2_gpu_state == 1;
}

static void in2_gpu_init(void)
{
    if (in2_gpu_state) return;
    in2_gpu_state = -1;
    const char *nm = getenv("IN2_CUDA_DLL");
    HMODULE h = LoadLibraryA(nm && nm[0] ? nm : "wubu_cuda.dll");
    if (!h) { in2_gpu_init_vk(); return; }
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

static int in2_gpu_resident(int type, const void *w, size_t wbytes, const void *act, int act_bytes,
                            float *y, int K, int n_cols, int64_t stride)
{
    return ((in2_gpu_res_sig) in2_gpu_res_fn)(type, w, wbytes, act, act_bytes, y, K, n_cols, stride);
}

/* ident != 0 keys the slab by (tensor file offset + element offset) instead of the host address. */
static int in2_gpu_resident_id(int type, int64_t ident, const void *w, size_t wbytes, const void *act,
                               int act_bytes, float *y, int K, int n_cols, int64_t stride)
{
    if (!in2_gpu_res_id_fn) return -1;
    typedef int (*sig_t)(int, int64_t, const void *, size_t, const void *, int, float *, int, int, int64_t);
    return ((sig_t) in2_gpu_res_id_fn)(type, ident, w, wbytes, act, act_bytes, y, K, n_cols, stride);
}
#else
static void in2_gpu_init(void) { in2_gpu_state = -1; }
static int in2_gpu_resident(int t, const void *w, size_t wb, const void *a, int ab, float *y,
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
    for (int ty = 0; ty < 256; ++ty) {
        if (g_ty_calls[ty] > 0)
            fprintf(stderr, "  TYPE %3d  elems=%.3fG  calls=%ld\n", ty, g_ty_elems[ty] / g, g_ty_calls[ty]);
    }
}
static void in2_stage_note(const wubu_in2_tensor_t *t, int64_t n_out, int64_t n_in)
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
    if (ty >= 0 && ty < 256) {
        g_ty_elems[ty] += (double)n_out * (double)n_in;
        ++g_ty_calls[ty];
    }
}

/* The int8 kernels are opt-in. MEASURED: the exact lane is 6.6 s against 2.3 s for three tokens, and it is 4.5e-6
 * from the float64 oracle where the kernel lane is 1.17e-2. 1:1 is the requirement, so exactness is the default and
 * speed is the thing to win back -- not the other way round. IN2_FAST=1 restores the kernels for A/B work. */
static int in2_kernels_enabled(void)
{
    /* This function called itself unconditionally, so the first IN2_FAST=1 run died with SIGSEGV on a stack
     * overflow inside getenv() -- found with gdb, frame after frame of in2_kernels_enabled at this line. The
     * second condition is the one the callers document: the kernels stay off when IN2_NOFAST is set, so
     * IN2_FAST=1 IN2_NOFAST=1 is still the exact lane rather than a contradiction. */
    return getenv("IN2_FAST") != NULL && getenv("IN2_NOFAST") == NULL;
}

static float in2_dot_f32_avx2(const float *a, const float *b, int n);   /* one owner, defined below */

/* ---- IN2_PHASE: where the wall clock actually goes ------------------------------------------------------------
 * The engine runs at 28% parallel efficiency (2.24x on 8 threads) and CPU time says 0.97 s of the 2.65 s of work is
 * serial. To locate it without a profiler, accumulate wall time per phase with scope-cleanup so nesting cannot
 * double-count (a matvec inside in2_moe is counted once, under moe). IN2_PHASE=1 prints at exit. */
static double g_ph[6];
/* IQ2_S branch split: is the time in the dot or in fetching the bytes? 192 calls/token x 1.7 MB of slab would be
 * 326 MB/token of pread if the mmap does not serve these slices, which would swamp a 2.47x faster kernel. Printed by
 * a destructor so it costs one env check per call and nothing per token. */
static long   g_t22_calls, g_t22_mmap;
static double g_t22_fetch, g_t22_dot;
static void __attribute__((destructor)) in2_ty22_report(void)
{
    if (getenv("IN2_TY22") && g_t22_calls > 0)
        fprintf(stderr, "TY22 calls=%ld mmap=%ld fetch_s=%.3f dot_s=%.3f fetch_share=%.1f%%\n",
                g_t22_calls, g_t22_mmap, g_t22_fetch, g_t22_dot,
                100.0 * g_t22_fetch / (g_t22_fetch + g_t22_dot > 1e-9 ? g_t22_fetch + g_t22_dot : 1.0));
}
static double g_ph_ty[64];
static long   g_ph_tyn[64];   /* calls per type: without it a type that is called 192 times and one called twice look alike */
/* Per-type cost of the MoE path. g_ph_ty above only sees in2_matvec_nt, which the experts never reach -- they come
 * through here -- so 1.577 s of a 3.772 s token had no attribution at all and every expert-type optimisation was
 * blind. Separate arrays keep the two ledgers from double counting the same matvec. */
static double g_ph_exty[IN2_TYPE_SLOTS];
static long   g_ph_extyn[IN2_TYPE_SLOTS];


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
static long long g_ph_qcalls;   /* wall per ggml_type on the master thread, so GPU work targets the right type */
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

static long long g_eg_try, g_eg_nosym, g_eg_noraw, g_eg_nomap, g_eg_ok;
static int g_ph_on = -1;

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
static inline int in2_nonfinite(float v)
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

typedef struct { double t0; int idx; } in2_ph_scope;

static void in2_ph_finish(in2_ph_scope *s)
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
      for (int q = 0; q < 256; ++q) _tb += in2_ph_bytes[q];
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
    for (int i = 0; i < 256; ++i) if (g_ph_exty[i] > 0.005 || g_ph_extyn[i] > 0) fprintf(stderr, " ty%d=%.3f/%ld", i, g_ph_exty[i], g_ph_extyn[i]);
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

static in2_ph_scope in2_ph_enter(int idx)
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

#define IN2_PH_SCOPE(var, idx) in2_ph_scope var __attribute__((cleanup(in2_ph_finish))) = in2_ph_enter(idx)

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
typedef float (*in2_dot_row_fn)(const uint8_t *, const float *, int);

static float in2_dot_iq3_xxs_row(const uint8_t *row, const float *x, int n_in)
{
    return (float) in2_dot_iq3_xxs_f32(row, x, (int64_t) n_in);
}

/* A parallel region is not free: llama.cpp measured ~5700 kernel launches per Inkling 2 token on a GPU (PR #33060) and
 * halved decode cost by fusing them, and a CPU fork/join costs the same order as a small launch. This engine runs the
 * same thousands of tiny ops per token, so a row loop of 24 outputs must NOT fork 8 threads -- the join costs more than
 * the work. Measured: the engine delivers 3.6 GMAC/s aggregated over 8 threads while ONE thread of the same kernel does
 * 7.10 GMAC/s, which is what an unconditional fork per op looks like from outside. Threshold is a revolver, not a
 * constant: IN2_GEMV_MIN (MACs) defaults to 65536 and 0 forces always-parallel. */
static long in2_gemv_min_macs(void)
{
    static long v = -1;
    if (v < 0) {
        const char *e = getenv("IN2_GEMV_MIN");
        v = e ? atol(e) : 65536L;
        if (v < 0) v = 0;
    }
    return v;
}

/* One owner for "route this tensor through ggml's maddubs row kernel on a q8_K activation". The tree already owns
 * those kernels (wubu_iq_c11.c rows_iq1_s / dot_rows_nt_16 / dot_rows_nt_17 ...), they are already reference-checked
 * (tools/iq1s_ref_check.c), and several call sites in this file already use wubu_iq_rows for types 40 and 42. The
 * expert path did not: it rebuilt every 8-value group from the grid in f32 for 16/17/19, which costs ~5 uops per 8
 * values where the integer form spends ~3 per 32. Measured on one expert row block (n_out=2304, n_in=2304):
 * IQ1_S f32 1704 us/call vs q8 397 us/call, 4.3x. Returns 0 when it did not run, so callers fall through to f32. */
/* Multi-token form of the row kernel above. wubu_iq_rows takes ONE POINTER PER TOKEN (const void **act, float **out),
 * and wubu_iq_c11.c documents the multi-token form as bit-identical per token ("several tokens at once ... same order of
 * floating-point operations"). Every dense call site passes nt = 1 today, so a B-token batch reads each weight row B
 * times -- that is the measured 1.36x at B=4 instead of the ~4x the traffic allows. This wrapper quantises each token row
 * and fills the pointer arrays so one call serves all of them. Not yet called: the call sites need the activation block
 * handed in as nt contiguous rows, which is exactly how h/xn are laid out. */
/* One owner of the card GEMM. Returns 1 if the projection ran on the card, 0 if the switch is off or below threshold.
 * Under IN2_GPU_GEMM there is NO CPU fallback: a card failure aborts, because a silent fallback makes every timing CPU-bound
 * by construction and that is how a "GPU" number was published about a path that was 88 % CPU. */
static void *in2_cuda_mod(void);   /* sole owner of the CUDA dlopen handle; defined far below */
/* in2_gpu_gemm_try and every CUDA residency form it reached were DELETED here: VULKAN IS THE BACKEND. The whole
 * helper was a dlsym into libwubu_cuda and it aborted the process when the symbol was missing, which is no way to
 * fall back. The CPU path below is the oracle, and the Vulkan lane answers before it when the tensor fits. */


static int in2_rows_q8_nt(int ty, const void *w, int64_t rb, int n_in, int n_out,
                          const float *X, int nt, float *Y)
{
    /* Reachability: IN2_PANEL was measured neutral on a 330-token prefill and IN2_PANEL_WHY printed nothing, so this
     * function may not be on the prefill path at all. Name the calls before theorising about the guard. */
    if (getenv("IN2_NT_WHY")) {
        static int ntc = 0;
        if (ntc < 10) fprintf(stderr, "NTWHY #%d ty=%d nt=%d n_in=%d n_out=%d\n", ntc, ty, nt, n_in, n_out);
        ++ntc;
    }
    if (in2_blk_elems(16) <= 0 || (n_in % in2_blk_elems(16)) != 0 || n_out <= 0 || !w || nt < 1) return 0;
    /* The card form has no per-token pointer arrays, so it takes the whole batch: the 16-token bound below belongs to the CPU
     * form's fixed arrays, and applying it here refused nt=1024 -- which is exactly the size where the card pays. */
    /* The panel: decode 8 weight rows into int8 ONCE, then dot them against every token. This is the dense prefill
     * shape -- all tokens share the same rows -- and it is where "every weight is decoded once per token" (llama.cpp
     * #27402's description of the same defect) costs us the flat 17.3 tok/s. Integer scales make the accumulation
     * exact: the panel probe measures it bit-exact against float64 where the per-group form carries 8.7e-07. Gated
     * until it is measured in the engine. */
    /* Weak: not every target that compiles this file also links the panel object, and a strong extern there turned two
     * clean builds into undefined-reference failures. Absent the module the condition below is simply false and the
     * per-row paths run -- the switch degrades instead of breaking the link. */
    extern int in2_iq2_panel_gemm8(const unsigned char *, size_t, int, const signed char *, int, int,
                                   float *, int) __attribute__((weak));
    if (getenv("IN2_PANEL") && &in2_iq2_panel_gemm8 && ty == 16 && nt >= 8 && n_out >= 8 &&
        (n_out % 8) == 0 && !getenv("IN2_NO_PANEL")) {
        static int panel_calls = 0;
        if (getenv("IN2_PANEL_WHY") && panel_calls < 6)
            fprintf(stderr, "PANEL #%d ty=%d nt=%d n_out=%d n_in=%d\n", panel_calls, ty, nt, n_out, n_in);
        panel_calls++;
        int8_t *aq = (int8_t *) malloc((size_t) nt * (size_t) n_in);
        if (aq) {
            for (int t = 0; t < nt; ++t) {
                const float *src = X + (size_t) t * (size_t) n_in;
                int8_t *dst = aq + (size_t) t * (size_t) n_in;
                for (int i = 0; i < n_in; ++i) {
                    float v = src[i] * 16.0f;
                    dst[i] = (int8_t) (v > 127.f ? 127.f : (v < -127.f ? -127.f : v));
                }
            }

            memset(Y, 0, (size_t) nt * (size_t) n_out * sizeof(float));
            for (int r = 0; r + 8 <= n_out; r += 8)
                in2_iq2_panel_gemm8((const unsigned char *) w + (size_t) r * (size_t) rb, (size_t) rb, n_in,
                                    aq, n_in, nt, Y + r, n_out);
            free(aq);
            return 1;
        }
    }
    if (nt > 16) return 0;
    /* The activation format is the type's, not this function's: wubu_iq_act_kind says 8 takes block_q8_0 while 19/14
     * take block_q8_K. Quantising q8_0 weights against q8_K activations -- which is what this did on its first call
     * site -- reads the activation as if it had 4x the blocks, and the whole run decodes token 0. */
    if (ty == 8) {
        const int ng = n_in / 32;
        in2_q8_0_blk *qb = (in2_q8_0_blk *) malloc(sizeof(in2_q8_0_blk) * (size_t) ng * (size_t) nt);
        const void **ap0 = (const void **) malloc(sizeof(void *) * (size_t) nt);
        float **op0 = (float **) malloc(sizeof(float *) * (size_t) nt);
        if (!qb || !ap0 || !op0) { free(qb); free(ap0); free(op0); return 0; }
        for (int t = 0; t < nt; ++t) {
            in2_q8_0_quantise(X + (size_t) t * n_in, ng, qb + (size_t) t * ng);
            ap0[t] = qb + (size_t) t * ng;
            op0[t] = Y + (size_t) t * n_out;
        }
        /* Block-outer for q8_0: the generic path loops wubu_iq_rows1 per row, so the slab is streamed once per token
         * (tools/moe_grouped_probe: 1.04x for 16 rows). Here each weight block is decoded once and dotted against all
         * nt activation rows, keeping the int8 SIMD inner loop that made the per-row path fast. */
        if (nt > 1 && getenv("IN2_GEMM_Q8_TOKENS")) {
            extern void q8_0_vec_dot_nrc(int, float *, size_t, const void *, size_t, const void *, size_t, int);
            const size_t rbs = (size_t) ng * sizeof(in2_q8_0_blk);
            float s[64];
            for (int r = 0; r < n_out; ++r) {
                q8_0_vec_dot_nrc(n_in, s, 0, (const unsigned char *) w + (size_t) r * (size_t) rb, (size_t) rb,
                                 qb, rbs, nt > 64 ? 64 : nt);
                for (int t = 0; t < nt; ++t) Y[(size_t) t * (size_t) n_out + (size_t) r] = s[t];
            }
            free(qb); free(ap0); free(op0);
            return 1;
        }
        wubu_iq_rows(ty, w, (size_t) rb, n_in, ap0, nt, op0, 0, n_out);
        free(qb); free(ap0); free(op0);
        return 1;
    }
    const int nblk = n_in / in2_blk_elems(16);
    block_q8_K *qa = (block_q8_K *) malloc(sizeof(block_q8_K) * (size_t) nblk * (size_t) nt);
    const void **ap = (const void **) malloc(sizeof(void *) * (size_t) nt);
    float **op = (float **) malloc(sizeof(float *) * (size_t) nt);
    if (!qa || !ap || !op) { free(qa); free(ap); free(op); return 0; }
    for (int t = 0; t < nt; ++t) {
        quantize_row_q8_K(X + (size_t) t * n_in, qa + (size_t) t * nblk, n_in);
        ap[t] = qa + (size_t) t * nblk;
        op[t] = Y + (size_t) t * n_out;
    }
    wubu_iq_rows(ty, w, (size_t) rb, n_in, ap, nt, op, 0, n_out);
    free(qa); free(ap); free(op);
    return 1;
}

static int in2_rows_q8(int ty, const void *w, int64_t rb, int n_in, int n_out, const float *X, float *Y)
{
    if (in2_blk_elems(16) <= 0 || (n_in % in2_blk_elems(16)) != 0 || n_out <= 0 || !w) return 0;
    /* Hundreds of output rows make a GEMM, not a GEMV: hand it to the card whole. Measured 0.20 ms against 0.86 ms on eight host
     * threads for the expert gate_up shape, and bit-identical (max|d| 0.0), so the parity gate is the referee and IN2_GPU_GEMM
     * only decides whether we use it. */
    if (ty == 8 && n_out >= 256 && getenv("IN2_GPU_GEMM")) {
        const double _g0 = in2_now();
        const int _ok = wubu_gemm_tandem_q8_nt(8, w, (size_t) rb, n_in, n_out, X, 1, Y, 1.0, NULL);
        {   static long ng = 0; static double sg = 0;
            if (_ok) { sg += in2_now() - _g0; ++ng;
                if (ng % 128 == 0) fprintf(stderr, "Q8GEMM n=%ld avg=%.3f ms (n_out=%d n_in=%d)\n", ng, sg * 1e3 / (double) ng, n_out, n_in); } }
        if (_ok) return 1;
    }
    const int nblk = n_in / in2_blk_elems(16);
    block_q8_K *qa = (block_q8_K *) malloc(sizeof(block_q8_K) * (size_t) nblk);
    if (!qa) return 0;
    static long q8_calls[64]; static double q8_sec[64];
    const int k = (ty >= 0 && ty < 64) ? ty : 63;
    const double t0q = in2_now();
    quantize_row_q8_K(X, qa, n_in);
    const void *ap[1]; float *op[1];
    ap[0] = qa; op[0] = Y;
    /* wubu_iq_c11.c contains not one omp pragma: every matvec on this path runs on the calling thread, and the profile
     * shows the cost -- 379.7 us for a 2304x2304 IQ1_S call, 53 ms of a 116 ms token across the four types. The leaf
     * already takes an r0/r1 row range, so the rows split cleanly and need no new kernel. Guarded on
     * !omp_in_parallel() so a caller that already parallelised over experts does not get 8x oversubscription. */
    int nth_r = 0;
    if (n_out >= 128 && !omp_in_parallel()) {
        nth_r = wubu_in2_threads();
        if (nth_r < 2) nth_r = 0;
    }
    if (nth_r) {
        const int per = (n_out + nth_r - 1) / nth_r;
        #pragma omp parallel for num_threads(nth_r) schedule(static)
        for (int c = 0; c < nth_r; ++c) {
            const int r0 = c * per;
            const int r1 = (r0 + per < n_out) ? r0 + per : n_out;
            if (r0 < r1) wubu_iq_rows(ty, w, (size_t) rb, n_in, ap, 1, op, r0, r1);
        }
    } else
        wubu_iq_rows(ty, w, (size_t) rb, n_in, ap, 1, op, 0, n_out);
    q8_sec[k] += in2_now() - t0q;
    if (++q8_calls[k] == 128)
        fprintf(stderr, "ROWSQ8 ty=%d %ld calls %.3f s = %.1f us/call (n_out=%d n_in=%d)\n",
                ty, q8_calls[k], q8_sec[k], q8_sec[k] * 1e6 / 128.0, n_out, n_in);
    free(qa);
    return 1;
}

/* Three projections, one region. Decode issues wq/wk/wv as three separate in2_matvec_nt calls of 1024-3072 rows,
 * i.e. a 300-384 KB burst per thread, and this box delivers 14.7 GB/s on a 313 KB burst against 73 GB/s on a 64 MB
 * one (tools/rows_bench.c, tools/membw.c). The kernel is unchanged -- the same wubu_iq_rows(8,...) runs -- the rows
 * are just cut so each thread gets one long contiguous run. Rows are independent, so the split is exact.
 * Returns 1 when it ran, 0 when any tensor is not type 8 / not mapped (caller then uses the per-tensor loop). */
int in2_matvec_nt3(gguf_ctx *ctx, const wubu_in2_tensor_t *ct0, const float *x0, int n0, float *y0,
                                  const wubu_in2_tensor_t *ct1, const float *x1, int n1, float *y1,
                                  const wubu_in2_tensor_t *ct2, const float *x2, int n2, float *y2,
                                  int n_in)
{
    if (omp_in_parallel()) return 0;
    if (n_in <= 0 || (n_in % 32)) return 0;

    wubu_in2_tensor_t *t[3] = { (wubu_in2_tensor_t *) ct0, (wubu_in2_tensor_t *) ct1, (wubu_in2_tensor_t *) ct2 };
    const float *xs[3] = { x0, x1, x2 };
    float *ys[3] = { y0, y1, y2 };
    const int nr[3] = { n0, n1, n2 };
    const unsigned char *src[3];
    in2_q8_0_blk *aq[3];
    const int nab = n_in / 32;
    const size_t rb = (size_t) nab * 34u;   /* block_q8_0 on the wire: fp16 scale + 32 int8 */

    for (int i = 0; i < 3; ++i) {
        if (!t[i] || !t[i]->info || t[i]->info->ggml_type != 8 || nr[i] <= 0) return 0;
        src[i] = (const unsigned char *) wubu_inkling2_map_ptr(ctx, t[i]);
        if (!src[i]) return 0;
    }
    for (int i = 0; i < 3; ++i) {
        aq[i] = (in2_q8_0_blk *) malloc((size_t) nab * sizeof(in2_q8_0_blk));
        if (!aq[i]) { for (int j = 0; j < i; ++j) free(aq[j]); return 0; }
        in2_q8_0_quantise(xs[i], nab, aq[i]);
    }

    /* Cut the three tensors as one virtual row array into 8 equal runs (3072+1024+1024 = 5120 -> 640 rows each).
     * Proportional per-tensor chunking gave 5/2/2 = 9 pieces and one thread drew two of them, which is a 2x
     * imbalance; cutting the concatenation is exact and needs at most two extra boundary pieces. */
    const long long total = (long long) nr[0] + (long long) nr[1] + (long long) nr[2];
    struct { const unsigned char *w; in2_q8_0_blk *a; float *y; int r0, r1; } jobs[24];
    int nj = 0;
    long long cbase = 0;
    for (int k = 0; k < 8; ++k) {
        const long long a = total * k / 8, b = total * (k + 1) / 8;
        cbase = 0;
        for (int i = 0; i < 3; ++i) {
            const long long s = cbase, e = cbase + nr[i];
            cbase = e;
            const long long lo = a > s ? a : s, hi = b < e ? b : e;
            if (hi <= lo || nj >= 24) continue;
            jobs[nj].w = src[i]; jobs[nj].a = aq[i]; jobs[nj].y = ys[i];
            jobs[nj].r0 = (int) (lo - s); jobs[nj].r1 = (int) (hi - s); ++nj;
        }
    }
    if (nj <= 0) { for (int i = 0; i < 3; ++i) free(aq[i]); return 0; }

    #pragma omp parallel for schedule(static)
    for (int j = 0; j < nj; ++j) {
        const void *ap[1]; float *op[1];
        ap[0] = jobs[j].a; op[0] = jobs[j].y;
        wubu_iq_rows(8, (const void *) jobs[j].w, rb, n_in, ap, 1, op, jobs[j].r0, jobs[j].r1);
    }
    for (int i = 0; i < 3; ++i) free(aq[i]);
    { static int dbg; if (dbg++ == 0 && getenv("IN2_QKV_DBG"))
        fprintf(stderr, "QKV3 ran: rows %d/%d/%d n_in=%d\n", nr[0], nr[1], nr[2], n_in); }
    return 1;
}

static void in2_gemv_rows(int nt, int n_in, int n_out, int64_t rb,
                          const uint8_t *src, const float *X, float *Y, in2_dot_row_fn dot, int ty)
{
    if (ty >= 0 && ty < 64) in2_cpu_rows_ty[ty] += (long) n_out * (long) (nt > 0 ? nt : 1);
    struct timespec _g0; clock_gettime(CLOCK_MONOTONIC, &_g0);
    const long macs = (long) n_out * (long) (n_in > 0 ? n_in : 1);
    const int par = !omp_in_parallel() && macs >= in2_gemv_min_macs();
    /* IN2_GEMVW: wall time of the row loop itself, reports every 4000 calls. The q phase has carried an unexplained
     * ~200 us per call between "the kernel computed this" and "the caller waited this long" for three sessions; this
     * is the instrument that separates the row loop from everything the call does around it. */
    const double _gw0 = getenv("IN2_GEMVW") ? in2_now() : 0.0;
    /* Rows outside, tokens inside: each weight row is loaded ONCE and multiplied against every token in the batch.
     * The previous order (tokens outside) re-streamed the whole tensor per token -- for a 4096-token prompt that is
     * 4096 passes over the same bytes, which is why prefill measured 17 tok/s. Loop order only; each (o,t) product is
     * the same dot with the same operand order, so results are bit-identical to the old nest. */
    if (nt > 1) {
        #pragma omp parallel for schedule(static) if(par)
        for (int o = 0; o < n_out; ++o) {
            const uint8_t *w = src + (size_t) o * (size_t) rb;
            for (int i = 0; i < nt; ++i)
                Y[(size_t) i * (size_t) n_out + (size_t) o] = dot(w, X + (size_t) i * (size_t) n_in, n_in);
        }
    } else {
    for (int i = 0; i < nt; ++i) {
        const float *xi = X + (size_t) i * (size_t) n_in;
        float *yi = Y + (size_t) i * (size_t) n_out;
        #pragma omp parallel for schedule(static) if(par)
        for (int o = 0; o < n_out; ++o)
            yi[o] = dot(src + (size_t) o * (size_t) rb, xi, n_in);
    }
    }
    if (getenv("IN2_GEMVW")) {
        static double acc; static long n;
        acc += in2_now() - _gw0; ++n;
        if (n % 4000 == 0) fprintf(stderr, "GEMVW %ld calls %.3f s = %.1f us/call (n_out=%d n_in=%d par=%d)\n",
                                   n, acc, acc * 1e6 / (double) n, n_out, n_in, par);
    }
    if (ty >= 0 && ty < 64) {
        struct timespec _g1; clock_gettime(CLOCK_MONOTONIC, &_g1);
        in2_cpu_sec[ty] += (_g1.tv_sec - _g0.tv_sec) + 1e-9 * (_g1.tv_nsec - _g0.tv_nsec);
        in2_cpu_elems[ty] += (double) macs * (double) (nt > 0 ? nt : 1);
    }
}

/* Per-call scratch for in2_matvec_quant_impl, and why it exists rather than a dozen frees.
 *
 * That function had 29 mallocs and 48 frees across its branches, and every early success return had to remember its
 * own cleanup. valgrind on a THREE-token run says how well that went: 770,188,800 bytes definitely lost in 539 blocks,
 * the two worst records 461 MB in 337 blocks and 238 MB in 140 blocks, both plotting through this function from the MoE
 * OpenMP loop. That is the 270 MB of address space per prefill token, and it is why a 3840-token prefill died at 824 GB
 * while touching 2.6 GB: not retention, not arenas, not glibc -- memory that was still owned and never released.
 *
 * Bumping from one thread-local region that is reset on entry removes the entire class of mistake: there is nothing to
 * remember, and the "free" calls below are kept as mv_release() so the intent stays legible while making it explicit
 * that the arena owns the bytes. Same argument the row_stack comment above already makes for one buffer, applied to all
 * of them at once. */
static _Thread_local unsigned char *mv_buf;
static _Thread_local size_t mv_cap, mv_used;
static int mv_warned;   /* one shout per process if the per-call reset stops rewinding */

static void *mv_alloc(size_t n)
{
    n = (n + 63u) & ~(size_t) 63u;
    if (mv_used + n > mv_cap) {
        size_t nc = mv_cap ? mv_cap : (1u << 20);
        while (nc < mv_used + n) nc <<= 1;
        unsigned char *nb = (unsigned char *) realloc(mv_buf, nc);
        if (!nb) return NULL;
        mv_buf = nb; mv_cap = nc;
    }
    void *q = mv_buf + mv_used;
    mv_used += n;
    /* Liveness check, because "gates green" does not mean "the arena resets". The first version of this reset landed
     * inside a debug block, so mv_used never rewound: arithmetic stayed bit-exact (15/15 twice) while VmPeak went
     * 303 GB -> 552 GB at 1088 tokens. A single call here needs a few MB; half a gigabyte means the reset is missing
     * or a caller is looping, and it must say so out loud instead of silently eating the address space. */
    if (mv_used > ((size_t) 512 << 20) && !mv_warned) {
        mv_warned = 1;
        fprintf(stderr, "ARENA WARN: mv_used=%zu MB in one call -- per-call reset is not rewinding\n",
                (size_t) (mv_used >> 20));
    }
    return q;
}

/* The arena owns these bytes; the call sites keep their shape so the cleanup lines still read as what they meant. */
static void mv_release(void *q) { (void) q; }


int in2_matvec_quant_impl(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t elem_off,
                     const float *x, int n_out, int n_in, float *y)
{
    mv_used = 0;   /* per-call bump: everything allocated below dies with this call */
    IN2_PH_SCOPE(_ph, 2);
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
        && getenv("IN2_NO_IQ4_GPU") == NULL && getenv("IN2_NO_GPU") == NULL && getenv("IN2_GPU_Q")) {
        const int64_t rb23g = gguf_raw_size(23, n_in);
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
                    if (getenv("IN2_IQ1S_Q8") != NULL &&
                        in2_rows_q8(19, (const void *) msrc, rb19, (int) n_in, (int) n_out, x, y))
                        return WUBU_INKLING2_OK;
                    in2_gemv_rows(1, n_in, n_out, rb19, msrc, x, y, in2_dot_iq1s_f32, 19);
                    return WUBU_INKLING2_OK;
                }
            }
        }
    }
    if (getenv("IN2_TYSEEN") && t && t->info) {
        static int seen[256];
        int ty = (int)t->info->ggml_type;
        if (ty >= 0 && ty < 256 && !seen[ty]) {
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
    if (getenv("IN2_Q_TRACE") && ty_mv >= 0 && ty_mv < 256) {
        static unsigned char seen[256][2];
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
                    if (getenv("IN2_GPU_Q2X")) {   /* opt-in: measured a 6% REGRESSION, see INKLING2-PARITY.md */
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
                    if (getenv("IN2_NO_EXPERT_Q8") == NULL) {   /* DEFAULT ON: re-gated on this tree, see the note above */
                        const int nab = (int)(n_in / 32);
                        in2_q8_0_blk *actq = (in2_q8_0_blk *)mv_alloc((size_t)nab * sizeof(in2_q8_0_blk));
                        if (actq) {
                            in2_q8_0_quantise(x, nab, actq);
                            const void *q8acts[1] = { actq };
                            float *q8outs[1] = { y };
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
                    if (getenv("IN2_NO_EXPERT_Q8") == NULL) {   /* DEFAULT ON: re-gated on this tree, see the note above */
                        const int nab = (int)(n_in / 32);
                        in2_q8_0_blk *actq = (in2_q8_0_blk *)mv_alloc((size_t)nab * sizeof(in2_q8_0_blk));
                        if (actq) {
                            in2_q8_0_quantise(x, nab, actq);
                            const void *q8acts[1] = { actq };
                            float *q8outs[1] = { y };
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
                    if (getenv("IN2_Q8IQ2S") != NULL && (n_in % 256) == 0) {
                        const int nblk22 = (int) (n_in / 256);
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
                    if (getenv("IN2_IQ2_Q8") != NULL &&
                        in2_rows_q8(22, (const void *) src, rb22, (int) n_in, (int) n_out, x, y))
                        return WUBU_INKLING2_OK;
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
    if (t && t->info && t->info->ggml_type == 16 && (n_in % 256) == 0 && n_out > 0 &&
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
                    if (getenv("IN2_I2K_Q8") != NULL &&
                        in2_rows_q8(16, (const void *) src, rb16, (int) n_in, (int) n_out, x, y))
                        return WUBU_INKLING2_OK;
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
    if (t && t->info && t->info->ggml_type == 19 && (n_in % 256) == 0 && n_out > 0 &&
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
          (n_in % 256) == 0))) {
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

    if (t && t->info && t->info->ggml_type == 23 && (n_in % 256) == 0 && n_out > 0 &&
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
        const int be = q8_0_act ? 32 : 256;
        const int64_t rb = (n_in % be == 0) ? gguf_raw_size(ty_mv, n_in) : -1;
        if (rb > 0) {
            unsigned char *whole = (unsigned char *)mv_alloc((size_t)rb * (size_t)n_out);
            void *actbuf = q8_0_act
                ? mv_alloc(((size_t)n_in / 32) * sizeof(in2_q8_0_blk))
                : mv_alloc(((size_t)n_in / 256) * sizeof(in2_q8k_blk));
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
                    else          in2_q8k_quantise(x, n_in / 256, (in2_q8k_blk *)actbuf);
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
                                : (n_in / 256) * (int) sizeof(in2_q8k_blk);
                            const double _g0 = in2_now();
                            const int g_rc = in2_gpu_resident_id(ty_mv, t->file_offset + boff, src,
                                                                 (size_t) rb * (size_t) n_out, actbuf,
                                                                 act_bytes, y, n_in, n_out, (int64_t) rb);
                            /* A refusal must never be silent: the first attempt at this path reported success
                             * while the head returned zeros, and the only visible symptom was id=0 logit=0. */
                            if (g_rc != 0 && getenv("IN2_GPU_TRACE")) {
                                static int warned[256];
                                if (ty_mv >= 0 && ty_mv < 256 && !warned[ty_mv]) {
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
                                    wubu_iq_rows(ty_mv, src, (size_t) rb, n_in, ap, 1, opr, 0, n_out);
                                    double mx = 0.0, mag = 0.0;
                                    for (int vi = 0; vi < n_out; ++vi) {
                                        const double dd = fabs((double) y[vi] - (double) ref[vi]);
                                        if (dd > mx) mx = dd;
                                        if (fabs((double) ref[vi]) > mag) mag = fabs((double) ref[vi]);
                                    }
                                    fprintf(stderr, "MOECHECK ty=%d n_in=%d n_out=%d blk256=%d src=%p (%s) max_abs=%.3e max|ref|=%.3e rel=%.3e%c",
                                            ty_mv, n_in, n_out, n_in % 256 == 0, (const void *) src, t->info->name, mx, mag,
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
                    wubu_iq_rows(ty_mv, src, (size_t)rb, n_in, ap, 1, op, 0, n_out);
                    if (ty_mv >= 0 && ty_mv < 256) {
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
    if (in2_kernels_enabled() && !bq_exact && (n_in % 256) == 0 &&
        (ty_mv == 16 || ty_mv == 17 || ty_mv == 22) && wubu_iq_supported(ty_mv)) {
        const int64_t rb = gguf_raw_size(ty_mv, n_in);
        in2_q8k_blk *act = (in2_q8k_blk *)mv_alloc(((size_t)n_in / 256) * sizeof(in2_q8k_blk));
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
                in2_q8k_quantise(x, n_in / 256, act);   /* groups, not elements: 9 blocks for a 2304 row */
                const void *ap[1] = { (const void *)act };
                float *op[1] = { y };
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
    if ((ty_mv == 17 || ty_mv == 22) && (n_in % 256) == 0 && n_out > 0 && getenv("IN2_IQ2_Q8") != NULL) {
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
        } else if ((n_in % 256) == 0) {
            block_q8_K qb[16];
            quantize_row_q8_K(x, qb, n_in);
            for (int i = 0; i < n_in; ++i) xq8[i] = (float) qb[i / 256].qs[i % 256] * qb[i / 256].d;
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
double in2_ty_sec[IN2_TYPE_SLOTS];
long   in2_ty_calls[IN2_TYPE_SLOTS];
double in2_ty_macs[IN2_TYPE_SLOTS];

int in2_matvec_quant_mt(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t elem_off,
                        const float *x, int n_out, int n_in, float *y);

static int g_in2_no_gpu;   /* set only while taking a CPU reference inside the GPU branch */

static int in2_matvec_nt_impl(gguf_ctx *ctx, const wubu_in2_tensor_t *t,
                  const float *X, int nt, int n_in, int n_out, float *Y)
{
    IN2_PH_SCOPE(_ph4, 4);
    /* K-PARITY: check the affine repack (src/wubu_k_repack.c) against the engine's own K-quant dot, per type, with no
     * GPU in the loop. rel ~1e-1 means the repack is wrong and nothing may be wired to it; rel ~1e-7 means the existing
     * int8 kernel can serve these shapes (which is the only reason to build the repack at all). */
    if (getenv("IN2_KPARITY") && t && t->info && nt == 1 && n_in > 0 && n_out >= 1 &&
        (n_in % 256) == 0 && (t->info->ggml_type == 12 || t->info->ggml_type == 13 || t->info->ggml_type == 14)) {
        const int ty = (int) t->info->ggml_type;
        static int seen[256];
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
        static int seen[256];
        int ty = (int)t->info->ggml_type;
        if (ty >= 0 && ty < 256 && !seen[ty]) {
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
    if ((ty == 12 || ty == 13 || ty == 14) && nt == 1 && n_out > 0 && n_in > 0 && (n_in % 256) == 0 &&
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
                if (vk_min < 0) { const char *e = getenv("IN2_VK_MIN"); vk_min = e ? atol(e) : 1000000L; }
                /* Opt-in (IN2_VK=1) with a MEASURED parity gate rather than a token gate: the corrected f32-activation
                 * kernel agrees with wubu_q8_f32_dot4 -- the exported CPU dot, the oracle -- to rel 3.6e-6 / 1.2e-7 / 0 /
                 * 9.1e-8 (IN2_Q8PARITY), i.e. float association only. But it is also NOT FASTER with the rounding gone
                 * (8.405 vs 8.333 s moe, median of 3), so the default keeps the CPU stream. */
                static int vk_proj = -1;
                if (vk_proj < 0) { const char *ev = getenv("IN2_VK"); vk_proj = ev ? (atoi(ev) != 0) : 0; }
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
                    /* ROWS8: the same owner the experts moved to. wubu_iq_rows(8) is rows_q8_0 -- the integer maddubs
                     * kernel over a q8_0 activation, 32 values per instruction -- where the loop below calls
                     * in2_dot_q8_0_f32 once per row and rebuilds f32 values from the block. Tested opt-in first
                     * because the row loop, once parallelised, is already 7.4 tok/s. */
                    if (getenv("IN2_NO_ROWS8") == NULL && (n_in % 32) == 0 && !getenv("IN2_GPU_NT")) {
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
                                    if (r1 > r0)
                                        wubu_iq_rows(8, (const void *) src, (size_t) rb8, (int) n_in, ap, 1, op, r0, r1);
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
                    if (getenv("IN2_GPU_NT") && g_q_fn[9]) {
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
                        for (int g = 0; g < nt && all; g += 8) {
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
    if (ty == 12 && (n_in % 256) == 0 && n_out > 0 && getenv("IN2_NO_Q4K_FUSED") == NULL) {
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
                    if (getenv("IN2_GPU_Q") && g_q_fn[6]) {
                        typedef int (*q4k_sig)(long long, const void *, unsigned long long,
                                               const float *, int, float *, int);
                        int all = 1;
                        const double _q0 = (g_ph_on == 1 && omp_get_thread_num() == 0) ? omp_get_wtime() : 0.0;
                        for (int i = 0; i < nt && all; ++i) {
                            const int rc = ((q4k_sig)g_q_fn[6])((long long)sh.file_offset, src,
                                                                (unsigned long long)rb12 * (unsigned long long)n_out,
                                                                X + (size_t)i * n_in, n_in,
                                                                Y + (size_t)i * n_out, n_out);
                            if (rc != 0) {
                                all = 0;
                                if (getenv("IN2_Q4K_DBG")) fprintf(stderr, "Q4K rc=%d n_in=%d n_out=%d\n", rc, n_in, n_out);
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
    if (ty == 13 && (n_in % 256) == 0 && n_out > 0 && getenv("IN2_GPU_Q") && g_q_fn[7]) {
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
    if (ty == GGML_TYPE_IQ3_XXS && (n_in % 256) == 0 && n_out > 0 && getenv("IN2_NO_I3KERN") == NULL) {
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
                    in2_gemv_rows(nt, n_in, n_out, rb18, src, X, Y, in2_dot_iq3_xxs_row, GGML_TYPE_IQ3_XXS);
                    free(slab18);
                    return WUBU_INKLING2_OK;
                }
                free(slab18);
            }
        }
    }
    if (ty == 14 && (n_in % 256) == 0 && n_out > 0 && getenv("IN2_NO_Q6KERN") == NULL) {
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
                    if (getenv("IN2_Q6K_Q8") != NULL && nt == 1 && (n_in % 256) == 0 && n_out > 0) {
                        void q6_K_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx,
                                          const void *vy, size_t by, int nrc);
                        const int nblk = (int) (n_in / 256);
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
                    if (!g_q_fn[8] && wubu_vk_matvec) g_q_fn[8] = (void *) in2_q6nt_lane_adapt;
                    if (!g_q_fn[9] && wubu_vk_matvec_multi) g_q_fn[9] = (void *) in2_q8nt_lane_adapt;
                    if (getenv("IN2_GPU_NT") && g_q_fn[8]) {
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
                    { const double _t14 = in2_now();
                      /* Integer Q6_K path, OPT-IN ONLY: measured 11.01 tok/s against 11.48 for the f32 dot, so Q6_K is not
                       * limited by the float multiply and shipping this as default would be a regression. Kept because the
                       * kernel is correct and exact, and because the next person should not re-derive that it is no faster. */
                      if (!getenv("IN2_Q6K_Q8") || in2_gemv_q6k_q8(nt, n_in, n_out, rb14, src, X, Y) != 0)
                          in2_gemv_rows(nt, n_in, n_out, rb14, src, X, Y, in2_dot_q6k_f32, 14);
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
        const int be_nt = (ty == 8 || ty == 40 || ty == 42) ? 32 : 256;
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
    const int be = q8_0_act ? 32 : 256;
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
            static unsigned char seen[256][2];
            const int big = (n_out == 3072) ? 1 : 0;
            if (ty >= 0 && ty < 256 && !seen[ty][big]) {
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
                            static int w2[256];
                            if (ty >= 0 && ty < 256 && !w2[ty]) {
                                w2[ty] = 1;
                                fprintf(stderr, "NT-GPU refused ty=%d rc=%d actb=%d wb=%zu (%s)\n",
                                        ty, g_rc2, (int) (ablk * (size_t) nab), (size_t) rb * (size_t) n_out,
                                        t->info->name);
                            }
                        }
                        if (g_rc2 == 0 && getenv("IN2_GPU_TRACE")) {
                            static int ok2[256];
                            if (ty >= 0 && ty < 256 && !ok2[ty]) {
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
                        if (!in2_rows_parallel(ty, base, (size_t)rb, n_in, ap, nn, op, n_out))
                            wubu_iq_rows(ty, base, (size_t)rb, n_in, ap, nn, op, 0, n_out);
                    }
                    if (ty >= 0 && ty < 256) {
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

long in2_nt_calls;   /* how many dense projections have run in this process: the ordering stamp for role calls */
int in2_matvec_nt(gguf_ctx *ctx, const wubu_in2_tensor_t *t,
                  const float *X, int nt, int n_in, int n_out, float *Y)
{
    /* K-QUANT PROJECTIONS ON THE CARD. This is the entry the attention projections actually call
     * (fwd.c:5086 L->wq, 5102 L->wq, 5158 L->wk, 5159 L->wv); hooks in in2_matvec_quant_impl, in2_matvec_quant and
     * in2_matvec_nt_impl each counted 0 lane calls, and a type census at the impl saw only ty 23/40/42. The lane serves
     * Q4_K/Q5_K/Q6_K through the affine int8 repack (src/wubu_k_repack.c, parity 4.0e-7/2.0e-6/1.8e-7). */
    if (t && t->info && (t->info->ggml_type == 12 || t->info->ggml_type == 13 || t->info->ggml_type == 14) &&
        nt == 1 && n_out > 0 && n_in > 0 && (n_in % 256) == 0 && wubu_vk_matvec) {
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
                    static int pseen[256];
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


#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2,fma")))
static float in2_dot_f32_avx2(const float *a, const float *b, int n)
{
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    for (; i + 8 <= n; i += 8)
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    __m256 s = _mm256_add_ps(s0, s1);
    __m128 lo = _mm256_castps256_ps128(s), hi = _mm256_extractf128_ps(s, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    float r = _mm_cvtss_f32(lo);
    for (; i < n; ++i) r += a[i] * b[i];
    return r;
}
__attribute__((target("avx2,fma")))
static void in2_saxpy_avx2(float *y, const float *x, float a, int n)
{
    const __m256 av = _mm256_set1_ps(a);
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(av, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    for (; i < n; ++i) y[i] += a * x[i];
}
static int in2_avx2(void) { static int c = -1; if (c < 0) c = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"); return c; }
#endif

/* attention core: QK dot and the weighted value sum, both 8-wide when AVX2 is present */
/* Double accumulation is deliberate, not conservatism. QK products here reach ~1e5 before the 1/sqrt(HD) scale,
 * so a 128-term float dot loses ~1 order more than the double sum, and the error is carried through every one of
 * the 48 layer visits. Measured: the same edit in the full-attention layer moved the final logit from 27.1610 to
 * 25.0769. The AVX2 float version was reverted because it bought nothing - 8,021 vs 8,041 ms at a 5-token prefix -
 * and this dot is not where the time goes. */
static float in2_attn_dot(const float *a, const float *b, int n)
{
#if defined(__x86_64__) || defined(_M_X64)
    /* Same DOUBLE accumulation as the scalar loop -- the note above is about a float version, and that is not what
     * this is. What changes is only how many instructions it takes: 8 floats are widened and FMA'd as two __m256d
     * vectors instead of 8 scalar (convert, convert, multiply, add) sequences, then reduced once.
     *
     * The "this dot is not where the time goes" line above was measured at a 5-token prefix, where attention is
     * 0.92 ms/token and invisible. Measured at 384 tokens with IN2_ATTN_PARTS: 24.65 ms/token, 73 % of it in this
     * key loop, growing linearly with context. At the compression trigger this engine is configured for, it is the
     * single largest cost in the forward. A conclusion about where time goes has to name the context length. */
    /* IN2_ATTN_FLOAT opts into float accumulation; double stays the default. The old note forbidding float was measured
     * on a different prompt and length, and this file's version of it claimed float was ~4% faster -- that 4% did NOT
     * survive a proper interleaved A/B (3 pairs at a 330-token prompt: float 27.533/27.732/27.394, double
     * 27.929/27.575/27.332, 0.2% apart = noise). What DID survive: decoded ids are identical for 128 tokens (458-token
     * sequences, zero differences) with the first logit 0.136 higher. With no measured speed gain there is no reason to
     * move the default off the more exact accumulation, so this stays opt-in. */
    static int attn_float = -1;
    if (attn_float < 0) attn_float = getenv("IN2_ATTN_FLOAT") != NULL;
    if (attn_float && in2_avx2() && n >= 8) {
        __m256 f0 = _mm256_setzero_ps(), f1 = _mm256_setzero_ps();
        int i = 0;
        for (; n - i >= 16; i += 16) {
            f0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), f0);
            f1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), f1);
        }
        __m256 fs = _mm256_add_ps(f0, f1);
        const __m128 lo = _mm_add_ps(_mm256_castps256_ps128(fs), _mm256_extractf128_ps(fs, 1));
        const __m128 s2 = _mm_hadd_ps(lo, lo);
        float accf = _mm_cvtss_f32(_mm_hadd_ps(s2, s2));
        for (; i < n; ++i) accf += a[i] * b[i];
        return accf;
    }
    if (in2_avx2() && n >= 8) {
        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
        int i = 0;
        for (; n - i >= 8; i += 8) {
            const __m256 av = _mm256_loadu_ps(a + i);
            const __m256 bv = _mm256_loadu_ps(b + i);
            a0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(av)),
                                 _mm256_cvtps_pd(_mm256_castps256_ps128(bv)), a0);
            a1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(av, 1)),
                                 _mm256_cvtps_pd(_mm256_extractf128_ps(bv, 1)), a1);
        }
        const __m256d s4 = _mm256_add_pd(a0, a1);
        const __m128d s2 = _mm_add_pd(_mm256_castpd256_pd128(s4), _mm256_extractf128_pd(s4, 1));
        double acc = _mm_cvtsd_f64(s2) + _mm_cvtsd_f64(_mm_unpackhi_pd(s2, s2));
        for (; i < n; ++i) acc += (double)a[i] * (double)b[i];
        return (float)acc;
    }
#endif
    double acc = 0.0;
    for (int i = 0; i < n; ++i) acc += (double)a[i] * (double)b[i];
    return (float)acc;
}
static void in2_attn_accum(float *y, const float *x, float a, int n)
{
#if defined(__x86_64__) || defined(_M_X64)
    if (in2_avx2()) { in2_saxpy_avx2(y, x, a, n); return; }
#endif
    for (int i = 0; i < n; ++i) y[i] += a * x[i];
}

/* y[o] = dot(W + o*n_in, x) for o in [0, n_out). */
#if defined(__x86_64__) || defined(_M_X64)
/* Four independent double accumulators, eight floats per iteration. Double, not float: the QK experiment showed
 * float accumulation drifting 2 logits over 48 layer visits, and this function feeds the message gates that every
 * pass is conditioned on. Splitting into 4 partial sums changes the summation order but each partial is still
 * double, so the result differs from the scalar loop only at ~1e-16 relative - unlike a float accumulator. */
__attribute__((target("avx2,fma")))
static void in2_matvec_avx2(const float *W, const float *x, int n_in, int n_out, float *y)
{
    for (int o = 0; o < n_out; ++o) {
        const float *row = W + (size_t)o * n_in;
        __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
        __m256d s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
        int i = 0;
        for (; i + 16 <= n_in; i += 16) {
            s0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(row + i)),      _mm256_cvtps_pd(_mm_loadu_ps(x + i)),      s0);
            s1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(row + i + 4)),  _mm256_cvtps_pd(_mm_loadu_ps(x + i + 4)),  s1);
            s2 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(row + i + 8)),  _mm256_cvtps_pd(_mm_loadu_ps(x + i + 8)),  s2);
            s3 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(row + i + 12)), _mm256_cvtps_pd(_mm_loadu_ps(x + i + 12)), s3);
        }
        for (; i + 4 <= n_in; i += 4)
            s0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(row + i)), _mm256_cvtps_pd(_mm_loadu_ps(x + i)), s0);
        __m256d s = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
        __m128d lo = _mm256_castpd256_pd128(s), hi = _mm256_extractf128_pd(s, 1);
        lo = _mm_add_pd(lo, hi);
        double acc = _mm_cvtsd_f64(lo) + _mm_cvtsd_f64(_mm_unpackhi_pd(lo, lo));
        for (; i < n_in; ++i) acc += (double)row[i] * x[i];
        y[o] = (float)acc;
    }
}
static int in2_have_avx2(void) { static int c = -1; if (c < 0) c = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"); return c; }
#endif

void in2_matvec(const float *W, const float *x, int n_in, int n_out, float *y)
{
    /* Shape trace, because the float path carries no tensor identity and the shapes are unambiguous:
     * 2304->3072 is attn_q, 2304->1024 is attn_k/attn_v, 3072->2304 is attn_output, 2304->201024 is the head.
     * If this fires ~144x per token for q/k/v, then the dense projections never enter a typed kernel at all and the
     * quantised path in every in2_layer_* implementation is dead code for this checkpoint. */
    if (getenv("IN2_MV_TRACE")) {
        static unsigned long long calls;
        static int seen[64];
        int slot = -1;
        for (int i = 0; i < 64; ++i) if (!seen[i]) { slot = i; break; }
        int dup = 0;
        for (int i = 0; i < 64; ++i) {
            if (seen[i] == 1000000 + n_in * 100000 + n_out) { dup = 1; break; }
        }
        if (!dup && slot >= 0) {
            seen[slot] = 1000000 + n_in * 100000 + n_out;
            fprintf(stderr, "MV n_in=%d n_out=%d\n", n_in, n_out);
        }
        if ((calls++ % 500) == 0) fprintf(stderr, "MV call %llu\n", calls);
    }
#if defined(__x86_64__) || defined(_M_X64)
    if (in2_have_avx2()) { in2_matvec_avx2(W, x, n_in, n_out, y); return; }
#endif
    for (int o = 0; o < n_out; ++o) {
        const float *row = W + (size_t)o * n_in;
        double acc = 0.0;
        for (int i = 0; i < n_in; ++i) acc += (double)row[i] * x[i];
        y[o] = (float)acc;
    }
}

/* Static depthwise causal short convolution over a sequence.
 *
 * Reference semantics (Inkling2LoopShortConvolution): nn.Conv1d(kernel=k, groups=channels,
 * padding=k-1, bias=False), i.e. output at step t sees x[t-k+1..t], followed by
 *     out = (conv(x) + x) / sqrt(k + 1)
 * The residual add and the 1/sqrt(k+1) scale are part of the block, not an optimisation detail:
 * dropping them changes the magnitude by ~2.2x.
 *
 * w is ggml (k, channels): ne0 = k is the FASTEST axis, so the weight for channel c, tap j lives at
 * w[c*k + j]. That matches nn.Conv1d's [out_channels, 1, kernel] layout. Indexing it as
 * w[j*channels + c] (tap-major) reads a plausible-looking but wrong filter: the per-tap magnitudes come
 * out flat, which is how the mistake was caught. Tap index == backward distance, so tap 0 is the
 * current token.
 */
void in2_shortconv(const float *x, int n_tok, int channels, const float *w, int k, float *out)
{
    const float scale = 1.0f / sqrtf((float)(k + 1));
    for (int t = 0; t < n_tok; ++t) {
        for (int c = 0; c < channels; ++c) {
            float acc = 0.0f;
            for (int tap = 0; tap < k; ++tap) {
                /* Reference (llama.cpp SSM_CONV) builds in = [3 state rows, x0..xN] and computes
                 * out[t] = sum_i w[i]*in[t+i], so the LAST tap sees the current token and tap 0 is the
                 * oldest. The earlier `t - tap` put the current token on tap 0, which reverses the whole
                 * filter (proven against node_35 of the reference dump). */
                const int src = t - (k - 1 - tap);
                if (src < 0) continue;               /* left padding with zeros */
                acc += w[(size_t)c * k + tap] * x[(size_t)src * channels + c];
            }
            const float res = x[(size_t)t * channels + c];
            out[(size_t)t * channels + c] = (acc + res) * scale;
        }
    }
}

/* L2 clip, optionally preceded by a learned per-(head,dim) scale.
 *
 *   x *= scale;  row = x[h*dim .. h*dim+dim];  x *= min(1, threshold / (|row| + 1e-6))
 *
 * q uses this with a learned scale (attn_q_clip), k uses it bare, and the relative-position states use it
 * with rel_clip. The scale is stored in ggml order (dim, heads), i.e. scale[h*dim + d].
 */
void in2_l2_clip(float *x, const float *scale, int n_head, int dim, float threshold)
{
    /* Finite in, NaN out is impossible for this arithmetic unless the buffers or the bounds are wrong: record what
     * the call actually receives (non-finite count BEFORE any work) and what it produces, so a dirty input names
     * the caller and a dirty output names this walk. */
    const int _trace = getenv("IN2_CLIPTRACE") != NULL;
    long _bin = -1;
    if (_trace) { _bin = 0; for (int i2 = 0; i2 < n_head * dim; ++i2) if (!isfinite(x[i2])) ++_bin; }

    for (int h = 0; h < n_head; ++h) {
        float *row = x + (size_t)h * dim;
        if (scale) for (int d = 0; d < dim; ++d) row[d] *= scale[(size_t)h * dim + d];
        double ss = 0.0;
        for (int d = 0; d < dim; ++d) ss += (double)row[d] * row[d];
        const float norm = sqrtf((float)ss);
        float f = threshold / (norm + 1e-6f);
        if (f > 1.0f) f = 1.0f;
        for (int d = 0; d < dim; ++d) row[d] *= f;
    }
    if (_trace) {
        long _bout = 0;
        for (int i2 = 0; i2 < n_head * dim; ++i2) if (!isfinite(x[i2])) ++_bout;
        fprintf(stderr, "CLIPTRACE nh=%d dim=%d thr=%g bad_in=%ld bad_out=%ld x0=%g s0=%g\n",
                n_head, dim, (double)threshold, _bin, _bout, (double)x[0],
                scale ? (double)scale[0] : 0.0);
    }
}

/* Relative-position bias table: bias[h][dist] = sum_r rel_states[h][r] * P[dist][r].
 *
 * P is attn_rel_bias, stored in ggml order (d_rel, extent) so that r is the fastest axis:
 * P[dist * d_rel + r]. Computing the whole table once and indexing it by distance is what the reference
 * does, and it is cheaper than a gemm per (query,key) pair. Distances outside [0, extent) get 0, which
 * the caller handles by skipping them.
 */
void in2_rel_bias_table(const float *rel_states, const float *P, int n_head, int d_rel, int extent, float *bias)
{
    for (int h = 0; h < n_head; ++h) {
        const float *rs = rel_states + (size_t)h * d_rel;
        float *out = bias + (size_t)h * extent;
        for (int d = 0; d < extent; ++d) {
            const float *pr = P + (size_t)d * d_rel;
            double acc = 0.0;
            for (int r = 0; r < d_rel; ++r) acc += (double)rs[r] * pr[r];
            out[d] = (float)acc;
        }
    }
}

/* Read a block-aligned element range of a tensor and dequantise it. The MoE expert blocks are
 * (2*d_ff, d_model, n_expert) with expert slices contiguous and 256-aligned, so one expert can be read
 * without touching the other 127 (2.7 GB if dequantised whole). */
int in2_dequant_slice(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t elem_off, int64_t n_elems, float *dst)
{
    if (!ctx || !t || !t->info || !dst) return WUBU_INKLING2_ERR_MISSING_TENSOR;
    /* Alignment must be a multiple of the TYPE's block size, not a flat 256: Q2_0's block is 64 elements,
     * so a row stride of DFF = 1152 is legal (18 blocks) even though 1152 % 256 = 128. A flat 256 check
     * rejected every expert's `down` row and made the fused path return ERR_SHAPE for the whole forward.
     * 64 is the finest block in use (Q2_0); Q8_0's 32 divides it, and the 256-block K/IQ types only ever
     * arrive here at offsets that are multiples of d = 2304. */
    if (elem_off % 64 != 0) return WUBU_INKLING2_ERR_SHAPE;
    const int ty = t->info->ggml_type;
    /* wubu_fp4_raw_size returns -1 for n_elems <= 0, so the byte offset of element 0 has to be
     * spelled out rather than asked for. Expert 0 of every tensor hit this. */
    const int64_t byte_off = (elem_off == 0) ? 0 : gguf_raw_size(ty, elem_off);
    const int64_t nbytes   = gguf_raw_size(ty, n_elems);
    if (byte_off < 0 || nbytes <= 0) return WUBU_INKLING2_ERR_UNKNOWN_TYPE;
    unsigned char *raw = (unsigned char *)malloc((size_t)nbytes);
    if (!raw) return WUBU_INKLING2_ERR_IO;
    wubu_in2_tensor_t shifted = *t;
    shifted.file_offset = t->file_offset + byte_off;
    int rc = wubu_inkling2_read(ctx, &shifted, raw, nbytes);
    if (rc == WUBU_INKLING2_OK) gguf_dequantize(raw, ty, n_elems, dst);
    free(raw);
    return rc;
}

/* Softcap: tanh(x / c) * c. Bounds a value into (-c, c) without a hard clip. */
static float in2_softcap(float x, float c) { return tanhf(x / c) * c; }

/* Softcapped SwiGLU: the sigmoid sees the RAW gate; only the linear factor and `up` are softcapped.
 *   act = softcap(gate, 4.0) * sigmoid(gate) * softcap(up, 25.0)
 * Applying the softcap inside the sigmoid as well is a common misreading and changes the gate
 * non-linearly, so it is spelled out here. */
void in2_expert_act(const float *gate, const float *up, int n, float *out)
{
    for (int i = 0; i < n; ++i) {
        const float g = gate[i];
        const float sig = 1.0f / (1.0f + expf(-g));
        out[i] = in2_softcap(g, 4.0f) * sig * in2_softcap(up[i], 25.0f);
    }
}

/* Same arithmetic with the expert's routed scale folded in, so the caller does not have to materialise a
 * scaled copy of gate_up first. That copy was 8 x 2304 floats per layer, done on the master thread between the
 * GPU launch and the parallel-for, where it overlapped with nothing (measured: region 0.329 -> 0.732 s/token
 * when the group path added it). Folding the multiply into the activation removes the pass entirely. */
static void in2_expert_act_s(const float *gate, const float *up, int n, float *out, float s)
{
    for (int i = 0; i < n; ++i) {
        const float g = gate[i] * s;
        const float sig = 1.0f / (1.0f + expf(-g));
        out[i] = in2_softcap(g, 4.0f) * sig * in2_softcap(up[i] * s, 25.0f);
    }
}

/* Router: sigmoid scores, selection by score + correction bias, weights from the UNBIASED scores
 * renormalised to sum 1 and then multiplied by the routed scaling factor (8.0).
 *
 * The distinction matters: the correction bias only changes which experts are picked, never how much
 * they contribute. Returns the number of experts selected. */
int in2_router(const float *x, const float *W, const float *corr_bias, int n_expert, int d_model,
               int top_k, float scale, int *idx, float *w)
{
    float *scores = (float *)malloc((size_t)n_expert * sizeof(float));
    float *adj    = (float *)malloc((size_t)n_expert * sizeof(float));
    if (!scores || !adj) { free(scores); free(adj); return 0; }
    for (int e = 0; e < n_expert; ++e) {
        const float *row = W + (size_t)e * d_model;
        /* Was a scalar double accumulation over d_model: 128 x 2304 per call, measured at 0.42 ms and 2.27% of the
         * forward in gprof for 48 calls. The AVX2 dot is the same sum in the same order of magnitude of error and is
         * already the engine's single owner for f32 dot products. */
        const float acc = in2_dot_f32_avx2(row, x, d_model);
        const float s = 1.0f / (1.0f + expf(-acc));
        scores[e] = s;
        adj[e] = s + (corr_bias ? corr_bias[e] : 0.0f);
    }
    /* partial selection sort for top_k */
    char *taken = (char *)calloc((size_t)n_expert, 1);
    if (!taken) { free(scores); free(adj); return 0; }
    int nsel = 0;
    for (int k = 0; k < top_k; ++k) {
        int best = -1; float bestv = -1e30f;
        for (int e = 0; e < n_expert; ++e) if (!taken[e] && adj[e] > bestv) { bestv = adj[e]; best = e; }
        if (best < 0) break;
        taken[best] = 1; idx[k] = best; ++nsel;
    }
    /* NO SELECTION MEANS NO COMPARISON WAS TRUE, which is what a NaN in adj does: every `adj[e] > bestv`
     * is false, best stays -1, and the loop below then read idx[k] that had never been written -- an
     * uninitialized index into scores[], and the segfault this path showed on 4 of 6 runs. The read is the
     * bug regardless of where the NaN came from, so the remaining slots are filled deterministically here
     * and the fact is reported instead of being a crash. */
    if (nsel < top_k) {
        static int warned = 0;
        if (!warned && getenv("IN2_DEBUG"))
            fprintf(stderr, "router: only %d of %d experts compared true (NaN in adj?); filling the rest "
                            "deterministically\n", nsel, top_k);
        warned = 1;
        for (int k = nsel; k < top_k; ++k) idx[k] = (n_expert > 0) ? (k % n_expert) : 0;
    }
    double sum = 0.0;
    for (int k = 0; k < top_k; ++k) sum += scores[idx[k]];
    const float inv = (float)(1.0 / (sum + 1e-20));
    for (int k = 0; k < top_k; ++k) w[k] = scores[idx[k]] * inv * scale;
    free(scores); free(adj); free(taken);
    return top_k;
}

/* ------------------------------------------------------------------------------------------- */
/* A complete sliding-layer forward over n_tok tokens starting at absolute position pos0.       */
/*                                                                                              */
/* Order is taken from Inkling2LoopSlidingDecoderLayer.forward, which is not the conventional    */
/* pre-norm block:                                                                              */
/*                                                                                              */
/*   block_residual = h                                                                         */
/*   h = attention_input(block_states, h)        # depth mix, layer>0 only; empty -> bare rmsnorm */
/*   h = attn(input_layernorm(h))                                                               */
/*   h = post_attention_conv(h)                  # (conv(x)+x)/sqrt(k+1)                        */
/*   boundary = (il % block_size == 0)                                                          */
/*   if boundary: block_states += block_residual      # residual banked, NOT added               */
/*   else:        residual = h = block_residual + h                                            */
/*   h = mlp_input(block_states, h)             # bare rmsnorm when block_states is empty        */
/*   h = moe(post_attention_layernorm(h))                                                       */
/*   h = post_mlp_conv(h)                                                                       */
/*   return residual + h                                                                        */
/*                                                                                              */
/* For a single token the attention reduces to one key plus the sink, so the output is exactly  */
/*   v * sigmoid(score - sink_logit)                                                            */
/* which is used as the instrument: the sink must dampen the output and the weights must not     */
/* silently renormalise to 1.                                                                   */
/* ------------------------------------------------------------------------------------------- */

void in2_matvec_row_major(const float *W, const float *x, int n_in, int n_out, float *y);

/* softmax weights over keys [0, n_key) plus a sink logit; writes alpha[n_key]. */
static void in2_softmax_sink(const float *logits, int n_key, float sink, float *alpha)
{
    float mx = sink;
    for (int i = 0; i < n_key; ++i) if (logits[i] > mx) mx = logits[i];
    double sum = exp((double)(sink - mx));
    for (int i = 0; i < n_key; ++i) { alpha[i] = expf(logits[i] - mx); sum += alpha[i]; }
    const float inv = (float)(1.0 / sum);
    for (int i = 0; i < n_key; ++i) alpha[i] *= inv;   /* note: sum(alpha) < 1 by the sink share */
}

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
        (n_in % 256) == 0 && n_out > 0 && n_out <= 320 * 1024) {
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
        static int said[256];
        const int ty0 = (int) t->info->ggml_type;
        if (ty0 >= 0 && ty0 < 256 && !said[ty0]) { said[ty0] = 1;
            fprintf(stderr, "TYSHAPE ty=%d name=%s nt=%d n_out=%d n_in=%d elem_off=%lld rowbytes=%lld in_par=%d thr=%d\n",
                    ty0, t->info->name ? t->info->name : "?", nt, n_out, n_in, (long long) elem_off,
                    (long long) gguf_raw_size(ty0, n_in), omp_in_parallel(), omp_get_thread_num()); }
    }
    if (g_ph_on != 1) return in2_matvec_quant_nt_impl(ctx, t, elem_off, X, nt, n_out, n_in, Y);
    const double t0 = omp_get_wtime();
    const int rc = in2_matvec_quant_nt_impl(ctx, t, elem_off, X, nt, n_out, n_in, Y);
    const int ty = (t && t->info && t->info->ggml_type >= 0 && t->info->ggml_type < 256) ? (int)t->info->ggml_type : 255;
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
    const int be = q8_0_act ? 32 : 256;

    /* One line per distinct type, so a tensor that silently takes the float path can be told apart from one whose
     * kernels simply are not verified: both look identical from the outside (same tokens, same silence). */
    if (getenv("IN2_NT_TRACE") && ty >= 0 && ty < 256) {
        static int seen[256];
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
                    if (getenv("IN2_IQ1S_Q8") != NULL &&
                        (nt == 1 ? in2_rows_q8(19, (const void *) msrc, rb19, (int) n_in, (int) n_out, X, Y)
                                 : in2_rows_q8_nt(19, (const void *) msrc, rb19, (int) n_in, (int) n_out, X, nt, Y)))
                        return WUBU_INKLING2_OK;
                    in2_gemv_rows(nt, n_in, n_out, rb19, msrc, X, Y, in2_dot_iq1s_f32, 19);
                    return WUBU_INKLING2_OK;
                }
            }
        }
    }
    if (ty == 16 && (n_in % 256) == 0 && n_out > 0 && getenv("IN2_NO_I2KERN") == NULL) {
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
                    if (getenv("IN2_I2K_Q8") != NULL &&
                        (nt == 1 ? in2_rows_q8(16, (const void *) src, rb2, (int) n_in, (int) n_out, X, Y)
                                 : in2_rows_q8_nt(16, (const void *) src, rb2, (int) n_in, (int) n_out, X, nt, Y)))
                        return WUBU_INKLING2_OK;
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
                        if (!gpu_took) wubu_iq_rows(ty, src, (size_t) rb, n_in, ap, nn, op, 0, n_out);
                    }
                    if (ty >= 0 && ty < 256) {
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

static void *in2_cuda_mod(void)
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
        pinit = (pinit_f) (void *) GetProcAddress(g_wubu_cuda_mod, "wubu_cuda_res_pool_init");
        pput  = (pput_f)  (void *) GetProcAddress(g_wubu_cuda_mod, "wubu_cuda_res_pool_put");
        pstat = (pstat_f) (void *) GetProcAddress(g_wubu_cuda_mod, "wubu_cuda_res_pool_stats");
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

static long in2_dn_grp_calls;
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
        if (getenv("IN2_GU_GROUP") && n_tok <= 8) {
            const size_t ne_g = (size_t) n_tok * (size_t) TOPK;
            int *ents_g = (int *) malloc(sizeof(int) * ne_g);
            int *eps_g  = (int *) malloc(sizeof(int) * ne_g);
            upG = (float *) malloc(sizeof(float) * ne_g * (size_t) (2 * DFF));
            if (ents_g && eps_g && upG) {
                for (int t = 0; t < n_tok; ++t)
                    for (int k = 0; k < TOPK; ++k) {
                        ents_g[(size_t) t * TOPK + k] = idx[(size_t) t * TOPK + k];
                        eps_g[(size_t) t * TOPK + k]  = t;
                    }
                up_ok_g = in2_moe_gpu_group_u(ctx, &L->gate_up, ents_g, TOPK, x + (size_t) t0 * d, upG, d, 2 * DFF,
                                              L->gate_up.info ? L->gate_up.info->ggml_type : -1,
                                              eps_g, (int) ne_g, n_tok);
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
            fprintf(stderr, "DNWHY il=%d gate dn_grp=%d db=%p ty=%d n_dims=%d dims=%d,%d,%d,%d rb=%zu\n",
                    il, dn_grp, (const void *) db_dn_grp, _dnty,
                    L->down.info ? L->down.info->n_dims : -1,
                    L->down.info ? L->down.info->dims[0] : -1, L->down.info ? L->down.info->dims[1] : -1,
                    L->down.info ? L->down.info->dims[2] : -1, L->down.info ? L->down.info->dims[3] : -1,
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
                if (dn_grp && db_dn_grp) {
                    int _e1 = e;
                    /* The lane owns ONE command buffer and ONE fence, so concurrent calls from the omp expert loop
                     * corrupt it -- measured as an immediate core dump right after "cooperative matrix: ENABLED".
                     * Serialised: each call is still ~5x the CPU on this shape, and the expert loop is the only
                     * caller. A future version submits all experts in one recording instead of contending here. */
                    #pragma omp critical(in2_dn_lane)
                    {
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
                if (!_dn_g && in2_matvec_quant_nt(ctx, &L->down, (int64_t) e * d * DFF, Ae, nb, d, DFF, Oe)
                    != WUBU_INKLING2_OK) bad = 1;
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
        free(upG);
        free(Xe); free(Ge); free(Ae); free(Oe);
        }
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
static void moe_hist_dump(void);
/* The lane's __attribute__((destructor)) hooks print reliably (VKDONE, VKCOUNT); this file's histogram was registered with
 * atexit() and printed NOTHING at any prefix length -- 0 MOEHIST lines at n=4 and at n=512, while a print at the top of the
 * same function fired 48 times. Registering both ways costs one duplicate guard and removes the question. */
__attribute__((destructor)) static void moe_hist_at_exit(void) { moe_hist_dump(); }
static void moe_hist_dump(void)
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
static int in2_gpu_moe_batch_res(int type, const int64_t *ids, const void *const *w, int n_exp, size_t wbytes_each,
                                 const void *act, int act_bytes, float *y, int K, int n_rows)
{
    if (!in2_gpu_batch_res_fn) return -1;
    typedef int (*sig_t)(int, const int64_t *, const void *const *, int, size_t, const void *, int, float *, int, int);
    return ((sig_t) in2_gpu_batch_res_fn)(type, ids, w, n_exp, wbytes_each, act, act_bytes, y, K, n_rows);
}

static int in2_gpu_moe_batch(int type, const void *const *w, int n_exp, size_t wbytes_each,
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
static const unsigned char *in2_expert_slab(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t elem_off,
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
      if (getenv("IN2_GEMMF16") && n_tok >= 256 && wubu_vk_gemm_f16_ready()) {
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
    const int up_max = 512;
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
                    const size_t rb_dn = (size_t) (DFF / 64) * 18u;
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
        } else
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
                const int rg_ = wubu_vk_iq_group_union((int64_t) L->gate_up.file_offset,
                        wubu_inkling2_map_ptr_n(ctx, &L->gate_up, (size_t) gu_rows * (size_t) rbg), mv_tygu,
                        gu_rows, d, mv_idx, mv_pos, ne, n_tok, 2 * DFF, x, mv_gy);
                if (getenv("IN2_MOE_BATCH_DBG")) fprintf(stderr, "MVG il=%d ty=%d ne=%d npos=%d rc=%d\n", il, mv_tygu, ne, n_tok, rg_);
                if (rg_ <= 0) mv_ok = 0;
                else if (wubu_vk_iq_group_collect) wubu_vk_iq_group_collect(mv_gy);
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
                const int rc2 = wubu_vk_iq_group_union((int64_t) L->down.file_offset,
                        wubu_inkling2_map_ptr_n(ctx, &L->down, (size_t) dn_rows * (size_t) rb), mv_tyd,
                        dn_rows, DFF, mv_idx, mv_pos, mv_ne, mv_ne, d, mv_act, mv_eo);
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
            if (getenv("IN2_REACH")) { static int _l2d = 0; if (_l2d++ == 0)
                fprintf(stderr, "LANE2GATE il=%d got=%d ty_b=%d ty19_b=%d gpu_state=%d batch_fn=%p lane_sub=%d\n",
                        il, got, ty_b, ty19_b, in2_gpu_state, (void *) in2_gpu_batch_fn,
                        getenv("IN2_LANE_SUB") != NULL); }
            if (getenv("IN2_LANE_SUB") || ((ty_b == 16 || ty_b == 22 || ty19_b) && in2_gpu_ready() && in2_gpu_batch_fn)) {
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
                    void *aq = ty19_b ? NULL : malloc(((size_t) d / 256) * sizeof(in2_q8k_blk));
                    const int ab = ty19_b ? d * (int) sizeof(float) : (d / 256) * (int) sizeof(in2_q8k_blk);
                    const void *act_b = ty19_b ? (const void *) (x + (size_t) t * d) : (const void *) aq;
                    if (aq || ty19_b) {
                        if (aq) in2_q8k_quantise(x + (size_t) t * d, d / 256, (in2_q8k_blk *) aq);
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
            int chain_done = 0;
            if (up_ok && up_G)
                { memcpy(g, up_G + (size_t) t * (size_t) up_stride, sizeof(float) * (size_t) up_stride); grp_ok = 1; }
            else
                {
                if (getenv("IN2_MOE_CHAIN") && !getenv("IN2_VK_SPLIT") && got > 0 && got <= 8)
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
            if (!getenv("IN2_STAGE")) {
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

/* Dequantise a whole tensor into f32. Caller frees. Returns NULL on failure. */
/* Dequantise-once cache for the dense weights.
 *
 * A dense weight never changes, yet in2_tensor_to_f32 re-dequantised it on EVERY layer visit: wq/wo/wgate are
 * 2304x3072 and wk/wv 2304x1024, so a layer pulls ~110 MB of floats through scalar dequantisation, and 24
 * layers x 3 passes = 72 visits do it again every token - roughly 8 GB of redundant dequantisation per token.
 *
 * The cache keeps the float copy and returns a malloc'd DUPLICATE, so every existing caller's free() stays
 * correct and no call site changes. The duplicate costs a memcpy (a few ms at 28 MB) against the
 * dequantisation it replaces (tens of ms), which is the whole trade. Off by default; IN2_DQ_CACHE=1 enables.
 * Memory: the dense set is ~2.6 GB for this file, so it is opt-in rather than always-on. */
typedef struct { const gguf_tensor_info *key; float *buf; int64_t n; } in2_dq_ent;
static in2_dq_ent in2_dq_tab[2048];
#define IN2_DQ_MAX 2048
int in2_dq_n;
size_t in2_dq_bytes;   /* bytes currently held by the dequant cache */
/* One budget for the whole cache, shared by the insert path and the borrow/evict path. It was a function-local static
 * inside the insert path, which meant the eviction code could not see it. */
static size_t dq_budget = 0;
long in2_dq_miss;      /* dequantisations that could not be cached (table full or over budget) */
/* Traffic accounting for the f32 materialisation path. `to_f32` copies on a cache hit and dequantises on a miss;
 * `borrow` hands out the table's own buffer. Without these the cost of turning quantised weights into floats is
 * invisible - the GGUF byte counts say nothing about it. */
unsigned long long in2_dq_produced;   /* f32 bytes dequantised (cache miss) */
unsigned long long in2_dq_copied;     /* f32 bytes memcpy'd out of the cache (hit) */
unsigned long long in2_dq_fast_calls; /* calls into in2_tensor_to_f32 */
unsigned long long in2_dq_borrow_hit; /* borrow hits: no copy, no dequant */
unsigned long long in2_dq_borrow_miss;/* borrow misses: dequantised and installed */

float *in2_tensor_to_f32(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t *n_out)
{
    if (!ctx || !t || !t->info) return NULL;
    int64_t ne = 1;
    for (int d = 0; d < t->info->n_dims; ++d) ne *= t->info->dims[d];

    /* On by default. It was a 0.8%% effect when the big matrices still went through the float path, which is why it
     * was left behind a flag. The per-visit tensors are the hot spot, but not for the reason an earlier comment
     * gave: attn_res_q is a 2304-float vector (9 KB), measured from the GGUF header, not a 2304x2304 matrix.
     * caller's ownership contract is unchanged. IN2_NO_DQ_CACHE disables it. */
    const int cache_on = g_force_cache || getenv("IN2_NO_DQ_CACHE") == NULL;
    ++in2_dq_fast_calls;
    if (cache_on) {
        for (int i = 0; i < in2_dq_n; ++i) {
            if (in2_dq_tab[i].key == t->info) {
                float *cp = (float *)malloc((size_t)in2_dq_tab[i].n * sizeof(float));
                if (!cp) return NULL;
                memcpy(cp, in2_dq_tab[i].buf, (size_t)in2_dq_tab[i].n * sizeof(float));
                in2_dq_copied += (unsigned long long) in2_dq_tab[i].n * sizeof(float);
                if (in2_dq_tab[i].n > 262144)   /* >1 MB of floats: these are the ones worth naming */
                    fprintf(stderr, "DQTRACE copy %-40s %.1f MB\n", t->info->name ? t->info->name : "?",
                            (double) in2_dq_tab[i].n * sizeof(float) / 1048576.0);
                if (n_out) *n_out = in2_dq_tab[i].n;
                return cp;
            }
        }
    }

    float *buf = (float *)malloc((size_t)ne * sizeof(float));
    if (!buf) return NULL;
    if (wubu_inkling2_read_f32(ctx, t, buf, ne) != WUBU_INKLING2_OK) { free(buf); return NULL; }
    /* Name the tensor if the materialised floats contain non-finite values. Under IN2_NOFAST this path is the only
     * one that runs, and a NaN at layer 0 pass 0 means one of these buffers is already bad when it is handed over:
     * the caller cannot tell which, and the file itself has been verified clean through both readers. */
    if (getenv("IN2_DQNAN")) {
        int64_t bad = 0, first = -1;
        for (int64_t i = 0; i < ne; ++i) if (!isfinite(buf[i])) { if (first < 0) first = i; ++bad; }
        if (bad) fprintf(stderr, "DQNAN %-42s type=%d elems=%lld bad=%lld first=%lld\n",
                         t->info->name ? t->info->name : "?", t->info->ggml_type,
                         (long long)ne, (long long)bad, (long long)first);
    }
    in2_dq_produced += (unsigned long long) ne * sizeof(float);

    /* Byte budget, not just an entry count: 512 entries of "whatever was touched" is unbounded in practice, and the
     * model is 8.5 GB on a 16 GB box. Measured peak working set of a 24-token run was 10.1 GB; the cache is a pure
     * speed cache, so capping it changes no arithmetic. IN2_DQ_MB overrides. */
    if (dq_budget == 0) {
        const char *_dqmb = getenv("IN2_DQ_MB");
        /* 1024 MB, not 512: once the router and the loop message gates borrow (4c7e6f5) the borrowed working set is
         * ~558 MB, so a 512 MB budget sits just under it and thrashes - measured 2.41 tok/s with 1880 misses and
         * 4460 MB re-dequantised per 8 tokens, against 3.63 tok/s, 235 misses and 557 MB at 1024. Going higher buys
         * nothing (2048 and 3000 measure the same), which is what a working-set-sized cache looks like. */
        dq_budget = (size_t)(_dqmb ? atoi(_dqmb) : 1024) * 1024u * 1024u;
    }
    if (cache_on && in2_dq_n < IN2_DQ_MAX && in2_dq_bytes + (size_t)ne * sizeof(float) <= dq_budget) {
        float *keep = (float *)malloc((size_t)ne * sizeof(float));
        if (keep) {
            memcpy(keep, buf, (size_t)ne * sizeof(float));
            in2_dq_tab[in2_dq_n].key = t->info;
            in2_dq_tab[in2_dq_n].buf = keep;
            in2_dq_tab[in2_dq_n].n   = ne;
            in2_dq_bytes += (size_t)ne * sizeof(float);
            ++in2_dq_n;
        }
    } else if (cache_on) {
        ++in2_dq_miss;
    }
    if (n_out) *n_out = ne;
    return buf;
}

int in2_dq_force_begin(void);
void in2_dq_force_end(int);

/* Borrowed, table-owned view of a weight matrix.
 *
 * The DQ cache returns a COPY so every caller's free() stays valid - correct, but it means a constant 3072x2304
 * weight matrix gets copied out of the cache on every layer visit, which is 28 MB x 8 full-layer visits per token.
 * This returns the table's buffer instead and never hands back caller-owned memory (it forces the cache on for the
 * call), so a caller that does not free anything cannot leak.
 *
 * Only for read-only weight use. Never free the result. */
const float *in2_tensor_borrow(gguf_ctx *ctx, const wubu_in2_tensor_t *t)
{
    extern int in2_dq_force_begin(void);
    extern void in2_dq_force_end(int);
    if (!ctx || !t || !t->info) return NULL;
    /* Hit path must NOT go through in2_tensor_to_f32: that contract is "return a copy the caller owns", so it
     * memcpy's the whole matrix (28 MB for a 3072x2304 path) and the copy is dropped immediately after. That copy
     * was ~448 MB of pure memcpy per decode token, 11 ms per full-layer visit, and it made the full-attention
     * layers look 10x more expensive than sliding ones doing identical arithmetic. Look the table up directly. */
    for (int i = 0; i < in2_dq_n; ++i)
        if (in2_dq_tab[i].key == t->info) { ++in2_dq_borrow_hit; return in2_dq_tab[i].buf; }
    ++in2_dq_borrow_miss;

    const int saved = in2_dq_force_begin();
    int64_t ne = 0;
    float *v = in2_tensor_to_f32(ctx, t, &ne);
    in2_dq_force_end(saved);
    if (!v) return NULL;
    /* first touch: the cache now owns a copy of its own, so drop ours and hand back the table's pointer */
    for (int i = 0; i < in2_dq_n; ++i)
        if (in2_dq_tab[i].key == t->info) { free(v); return in2_dq_tab[i].buf; }

    /* The table refused it (entry cap or byte budget). Handing `v` back here would be a LEAK, not a fallback: every
     * caller holds the returned pointer as table-owned and never frees it - that is the contract of borrow. It used to
     * do exactly that, and the cost was measured at 200-390 MB of new pages per decode token (WorkingSetSize climbing
     * 3090 -> 3726 MB over four steps, 95k page faults per step with zero disk reads, and peak RSS 7.0 GB at 12 tokens
     * vs 10.3 GB at 24). Bounded memory is worth an occasional re-dequantise; an unbounded leak is not.
     * Slot 0 is the oldest entry because nothing here ever removes or reorders, so index order is insertion order. */
    const size_t want = (size_t) ne * sizeof(float);
    while (in2_dq_n > 0 && (in2_dq_n >= IN2_DQ_MAX || in2_dq_bytes + want > dq_budget)) {
        in2_dq_bytes -= (size_t) in2_dq_tab[0].n * sizeof(float);
        free(in2_dq_tab[0].buf);
        memmove(&in2_dq_tab[0], &in2_dq_tab[1], sizeof in2_dq_tab[0] * (size_t) (in2_dq_n - 1));
        --in2_dq_n;
    }
    in2_dq_tab[in2_dq_n].key = t->info;
    in2_dq_tab[in2_dq_n].buf = v;
    in2_dq_tab[in2_dq_n].n   = ne;
    in2_dq_bytes += want;
    ++in2_dq_n;
    return v;   /* now owned by the table, so a later eviction frees it */
}

/* Token embedding lookup: token_embd is (n_embd, n_vocab) so token t occupies columns t.
 * Rows are the embedding axis, which is dims[0], so the gather is strided over the vocab axis. */
int in2_embed(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
              int token, float *out)
{
    if (!m->tok_embd.info) return WUBU_INKLING2_ERR_MISSING_TENSOR;
    const gguf_tensor_info *ti = m->tok_embd.info;
    if (ti->n_dims != 2 || ti->dims[0] != (int64_t)cfg->d_model) return WUBU_INKLING2_ERR_SHAPE;
    if (token < 0 || token >= cfg->vocab_size) return WUBU_INKLING2_ERR_SHAPE;

    /* One row, not the whole matrix. This used to dequantise all 201024 x 2304 embedding values (1.85 GB, past any
     * cache budget, so it happened again on every single token) to copy out 2304 floats. The row path reads 1.2 MB of
     * quantised bytes when the row is block-aligned and produces exactly the same floats; if it is not aligned (a
     * file-dependent property) fall back to the whole-tensor path rather than reading shifted blocks. */
    const int64_t stride = ti->dims[0];
    if (wubu_inkling2_read_row_f32(ctx, &m->tok_embd, (int64_t)token, out, stride) == WUBU_INKLING2_OK)
        return WUBU_INKLING2_OK;

    int64_t ne = 0;
    float *emb = in2_tensor_to_f32(ctx, &m->tok_embd, &ne);
    if (!emb) return WUBU_INKLING2_ERR_IO;
    for (int64_t i = 0; i < stride; ++i) out[i] = emb[(int64_t)token * stride + i];
    free(emb);
    return WUBU_INKLING2_OK;
}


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
