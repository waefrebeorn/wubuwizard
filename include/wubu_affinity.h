#ifndef WUBU_AFFINITY_H
#define WUBU_AFFINITY_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Pin current thread to given core list. Returns 0 on success, -1 if unavailable. */
int wubu_affinity_self_pin(const int *cores, int n_cores);

/* Number of online CPUs. */
int wubu_affinity_n_cpus(void);

/* Pin to one CPU per physical core (topology-derived). Returns count. */
int wubu_affinity_pin_pcores(int *out_pinned, int max_out);

/* Fill out[] with one CPU per physical core, lowest thread of each core's siblings. */
int wubu_affinity_core_list(int *out, int cap);

/* Bind the OpenMP pool to one CPU per physical core, once, from inside the pool.
 * No-op if OMP_PROC_BIND is set, or when built without OpenMP. */
void wubu_affinity_bind_pool(int nthreads);

/* NUMA-aware allocation (falls back to aligned malloc). */
void *wubu_numa_alloc(size_t bytes, int node);
void wubu_numa_free(void *p);

/* Hugepage-aligned (2MB) allocation for KV arena, with a real MADV_HUGEPAGE hint
 * (WUBU_NO_THP=1 disables the hint so the effect can be measured). */
void *wubu_huge_alloc(size_t bytes);
/* Zeroed variant with the same hint, for arenas needing calloc semantics. */
void *wubu_huge_calloc(size_t n, size_t sz);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_AFFINITY_H */
