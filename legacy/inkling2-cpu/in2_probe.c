/* in2_probe.c -- clocks, the matvec census, and the debug-dump helper.
 *
 * Split leaf 2 of wubu_inkling2_fwd.c (9,296 lines after leaf 1), by the same method as
 * in2_cuda_sidecar.c: the bodies and the state they own move here, the forward keeps calling
 * the same names (now declared in in2_fwd_internal.h), and the 15-token id sequence is the gate.
 *
 * What lives here, and why together -- they are the measurement surface of the forward:
 *  - in2_now(): the ONE wall clock (CLOCK_MONOTONIC). It used to be clock(), CPU time summed over
 *    every thread, which is how phases summed to 9.5 s inside a 2.2 s run. The comment that came
 *    with it carries that history; it is load-bearing, do not shorten it away.
 *  - the tot/shp/cs census: true totals (atomic, path- and thread-independent), the per-shape
 *    table, and the per-call-site table in2_cs_report prints. All three globals were used ONLY
 *    inside this cluster, so the state has exactly one owner now.
 *  - in2_dumpdir/in2_dumpf: the IN2_DUMPDIR-overridable dump helper. It used to hardcode one
 *    Windows user's Temp path, so every dump on this box failed silently and looked like parity.
 *
 * The census was inside `#if !defined(_WIN32)` in the forward (with wubu_in2_threads and the f16
 * stat block), so its callers never compiled on WIN32. Here it is unconditional -- the only
 * POSIX-only piece, the getrusage traffic estimate, keeps its own guard and declines to 0.
 */
#define _GNU_SOURCE 1
#include "in2_fwd_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/stat.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifndef _WIN32
#include <sys/resource.h>
#else
#include <windows.h>
#endif

/* Debug dumps used to be written to "C:/Users/eman5/AppData/Local/Temp/", one Windows user's directory. On this box
 * every one of those fopen calls failed silently, so a dump appeared to run and produced nothing -- and a comparison
 * against the missing file then looked like "no difference". One helper, one place, overridable. IN2_DUMPDIR picks
 * the directory; the default is created on first use. */
const char *in2_dumpdir(void)
{
    static char d[400];
    if (!d[0]) {
        const char *e = getenv("IN2_DUMPDIR");
        snprintf(d, sizeof d, "%s", e && *e ? e : "/tmp/inkling-dumps");
        mkdir(d, 0777);
    }
    return d;
}
FILE *in2_dumpf(const char *name)
{
    char p[600];
    snprintf(p, sizeof p, "%s/%s", in2_dumpdir(), name);
    return fopen(p, "wb");
}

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

void in2_tot_add(int ni, int no)
{
    if (in2_tot_depth++ != 0) return;
    __atomic_fetch_add(&in2_tot_calls, 1LL, __ATOMIC_RELAXED);
    __atomic_fetch_add(&in2_tot_macs, (long long) ni * (long long) no, __ATOMIC_RELAXED);
}
void in2_tot_done(void) { if (in2_tot_depth > 0) in2_tot_depth--; }
void in2_shp_add(int ni, int no, int ty, double sec)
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
void in2_cs_add2(int entry, const wubu_in2_tensor_t *t, int ni, int no, double sec)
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
#ifndef _WIN32
    { struct rusage _ru; double _pg = 0.0;
#else
    { double _pg = 0.0;
#endif
#ifndef _WIN32
      if (getrusage(RUSAGE_SELF, &_ru) == 0) _pg = (double) _ru.ru_minflt * 4096.0;
#endif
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

/* High-resolution clock. clock() on Windows/MSYS resolves at ~15.6 ms, so every region shorter than that reads as
 * exactly 0.000 s - which is why in2_mix, the arq load, the post-mlp conv and the callocs all measured 0.000 while
 * their sum over 40 layer visits is real. That aliasing produced three contradictory answers from the same span. */
double in2_now(void)
{
    /* Timer gate (2026-12-09 CPU profile): ~100 sites call in2_now() per visit/token for
     * IN2_PERF accumulators only. When IN2_PERF is unset, return 0 without touching the clock
     * (clock_gettime showed 14% of task-clock in the profile, incl. callers in spin paths).
     * All callers are accumulator-shaped (acc += in2_now()-t0); no functional timeouts. */
    static int in2_timers_on = -1;
    if (in2_timers_on < 0) in2_timers_on = getenv("IN2_PERF") != NULL ? 1 : 0;
    if (!in2_timers_on) return 0.0;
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
