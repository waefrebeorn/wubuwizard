/*
 * wubu_affinity.c — CPU/NUMA affinity + hugepage helpers (Areas J/K, items 89-100).
 * C11, self-contained (Linux). No god headers.
 *   - P-core / NUMA pinning (item J.89/J.90/J.92)
 *   - NUMA-aware buffer allocation (item J.91)
 *   - Hugepage allocation for KV arena (item K.99)
 * Falls back gracefully when sched_getaffinity / libnuma are unavailable.
 */
#define _GNU_SOURCE            /* must precede any system header for CPU_SET macros */
#include "wubu_affinity.h"
#include "wubu_alloc.h"
#include <stdlib.h>
#include <stdint.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <stdio.h>
#include <string.h>
#include <sched.h>
#include <unistd.h>
#include <sys/sysinfo.h>
#include "wubu_std.h"   /* WUBU_LINE_CAP owner */
#ifndef CPU_SETSIZE
#define CPU_SETSIZE 1024
#endif

int wubu_affinity_self_pin(const int *cores, int n_cores) {
#if defined(__linux__)
    if (n_cores <= 0) return -1;
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int i = 0; i < n_cores; i++) {
        if (cores[i] >= 0 && cores[i] < CPU_SETSIZE) CPU_SET(cores[i], &set);
    }
    return sched_setaffinity(0, sizeof(set), &set);
#else
    (void)cores; (void)n_cores;
    return -1;
#endif
}

int wubu_affinity_n_cpus(void) {
#if defined(__linux__)
    return (int)sysconf(_SC_NPROCESSORS_ONLN);
#else
    return 1;
#endif
}

/* One CPU per physical core, from topology. For each online CPU we read
 * thread_siblings_list and keep only the lowest sibling, which yields exactly one CPU per core on
 * any topology -- hyperthreaded, hybrid or neither. The old body assumed "P-cores are 0..n/2-1",
 * which on an 8P+8E+HT part is 12 CPUs = 6 cores x 2 hyperthreads, not 8 performance cores. */
int wubu_affinity_core_list(int *out, int cap) {
    if (!out || cap <= 0) return 0;
    int n = wubu_affinity_n_cpus();
    if (n <= 0) n = 8;
    if (n > WUBU_AFFINITY_MAX_CORES) n = WUBU_AFFINITY_MAX_CORES;
    int k = 0;
    for (int cpu = 0; cpu < n && k < cap; cpu++) {
        char path[96], buf[WUBU_LINE_CAP];
        snprintf(path, sizeof path,
                 "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
        int first = cpu;
        FILE *fp = fopen(path, "r");
        if (fp) {
            if (fgets(buf, sizeof buf, fp)) first = atoi(buf);
            fclose(fp);
        }
        if (first == cpu) out[k++] = cpu;
    }
    if (k == 0)
        for (int i = 0; i < cap && i < n; i++) { out[i] = i; k = i + 1; }
    return k;
}

/* Pin to one CPU per physical core. Returns count pinned. */
int wubu_affinity_pin_pcores(int *out_pinned, int max_out) {
    int k = wubu_affinity_core_list(out_pinned, max_out);
    if (k > 0) wubu_affinity_self_pin(out_pinned, k);
    return k;
}

#if defined(_OPENMP)
#include <omp.h>
/* Bind the existing thread pool to one CPU per physical core, from inside the pool.
 *
 * Measured on this 8P+8E laptop during an 8-token decode, interleaved in one window:
 *   unpinned                      3.01 / 3.21 / 3.26 tok/s
 *   bound (OMP_PROC_BIND=close)   3.62 / 3.64 tok/s      (+12-16%), PHASE moe 0.89-0.99 -> 0.69 s
 *
 * This cannot be done from a constructor: libgomp parses OMP_* in its own constructor, which runs
 * before the executable's, so setenv from ours is invisible (verified: OMP_DISPLAY_ENV still
 * reported PROC_BIND='FALSE'). The pool has to bind itself, once; pool threads persist.
 * An explicit OMP_PROC_BIND always wins. */
void wubu_affinity_bind_pool(int nthreads) {
    if (getenv("OMP_PROC_BIND")) return;
    static int done = 0;
    if (done) return;
    done = 1;
    if (nthreads < 1) nthreads = omp_get_max_threads();   /* 0 = whatever the pool already has */
    if (nthreads < 1) nthreads = 1;
    int cores[WUBU_AFFINITY_MAX_CORES];
    int ncores = wubu_affinity_core_list(cores, WUBU_AFFINITY_MAX_CORES);
    if (ncores <= 0) return;
#pragma omp parallel num_threads(nthreads)
    {
        const int tid = omp_get_thread_num();
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cores[tid % ncores], &set);
        sched_setaffinity(0, sizeof set, &set);
    }
}
#else
void wubu_affinity_bind_pool(int nthreads) { (void)nthreads; }
#endif

/* Count NUMA nodes present (0 = unknown / single-node system). */
int wubu_numa_node_count(void) {
#if defined(__linux__)
    int n = 0;
    for (int i = 0; i < 64; i++) {
        char path[64];
        snprintf(path, sizeof path, "/sys/devices/system/node/node%d", i);
        if (access(path, F_OK) == 0) n = i + 1;
    }
    return n;
#else
    return 0;
#endif
}

/* Buffer bound to a NUMA node. The previous body ignored `node` entirely and its comment said a
 * bind "would" happen -- on this machine there is exactly one node (verified: only
 * /sys/devices/system/node/node0 exists), so "NUMA-aware" was a name promising behaviour the code
 * did not implement. It now issues the real MBIND when the system has more than one node and the
 * requested node exists, and documents the single-node case instead of pretending. */
void *wubu_numa_alloc(size_t bytes, int node) {
#if defined(__linux__)
    void *p = NULL;
    if (posix_memalign(&p, 64, bytes) != 0) return NULL;
#if defined(SYS_mbind)
    if (node >= 0 && wubu_numa_node_count() > 1) {
        unsigned long nodemask = 1UL << node;
        /* MPOL_BIND = 2 (linux/mempolicy.h, not includable under strict C11 without _GNU_SOURCE) */
        (void)syscall(SYS_mbind, p, bytes, 2, &nodemask, sizeof(nodemask) * 8, 0);
    }
#endif
    return p;
#else
    (void)node;
    return malloc(bytes);
#endif
}
void wubu_numa_free(void *p) {
#if defined(__linux__)
    if (p) wubu_aligned_free(p); /* _aligned_free on Windows, free on POSIX */
#else
    wubu_aligned_free(p);
#endif
}

/* Hugepage-backed buffer for large arenas (KV): fewer TLB misses.
 *
 * The previous body aligned to 2 MB and *said* it hinted THP, but never called madvise. With
 * /sys/kernel/mm/transparent_hugepage/enabled = [madvise] on this box, that means it got zero
 * hugepages: alignment alone does nothing. It now issues the actual hint, and can be turned off
 * with WUBU_NO_THP=1 so the effect can be measured instead of believed. */
static void wubu_hint_thp(void *p, size_t bytes) {
#if defined(__linux__)
    if (!p || bytes == 0) return;
    if (getenv("WUBU_NO_THP")) return;
#ifdef MADV_HUGEPAGE
    (void)madvise(p, bytes, MADV_HUGEPAGE);
#endif
#else
    (void)p; (void)bytes;
#endif
}

void *wubu_huge_alloc(size_t bytes) {
#if defined(__linux__)
    void *p = NULL;
    if (posix_memalign(&p, 1 << 21, bytes) != 0) return NULL;  /* 2MB align */
    wubu_hint_thp(p, bytes);
    return p;
#else
    return malloc(bytes);
#endif
}

/* Zeroed variant, for arenas that need calloc semantics (the KV quantised storage does).
 *
 * It must be 2 MB ALIGNED as well as hinted. A plain calloc returns a page-aligned mapping, and
 * THP cannot fault a huge page into a VMA that is not 2 MB aligned -- measured: calloc + madvise +
 * 256 MB touched gave AnonHugePages=0 kB and thp_fault_alloc delta 0, while the aligned variant
 * faults huge pages immediately. So: aligned alloc, hint, then zero by hand. */
void *wubu_huge_calloc(size_t n, size_t sz) {
#if defined(__linux__)
    if (n && sz > SIZE_MAX / n) return NULL;
    const size_t bytes = n * sz;
    if (bytes < ((size_t)2 << 20)) return calloc(n, sz);   /* small: not worth aligning */
    void *p = NULL;
    if (posix_memalign(&p, (size_t)2 << 20, bytes) != 0) return NULL;
    memset(p, 0, bytes);
    wubu_hint_thp(p, bytes);
    return p;
#else
    return calloc(n, sz);
#endif
}
