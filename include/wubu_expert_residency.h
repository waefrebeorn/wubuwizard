#ifndef WUBU_EXPERT_RESIDENCY_H
#define WUBU_EXPERT_RESIDENCY_H

/*
 * wubu_expert_residency.h -- per-expert weight residency policy for the
 * GPU MoE path (Magnitude-style tiering, C11 policy half).
 *
 * A bounded pool of slots keyed by (layer, expert). route() reserves
 * slots for one layer's top-k experts and reports per-expert state:
 * resident (use directly), pending (async prefetch in flight: wait,
 * then use), or miss (caller uploads now). Eviction is LFU/LRU hybrid
 * scored freq/(age+1), never evicting slots routed in the current
 * call. Prefetch candidates for the next layer are the highest
 * observed-frequency non-resident experts of that layer.
 *
 * This module owns policy only: device allocation and copies live in
 * the .cu caller, which drives slots through route / reserve /
 * slot_ready transitions. No CUDA here.
 */

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Slot occupancy states returned by wubu_expert_residency_slot_state. */
#define WUBU_RESIDENCY_EMPTY    0
#define WUBU_RESIDENCY_RESIDENT 1
#define WUBU_RESIDENCY_PENDING  2

typedef struct {
    int layer, expert;              /* -1 layer = free slot */
    int state;                      /* WUBU_RESIDENCY_* */
    unsigned long long freq;        /* accesses while resident */
    unsigned long long last_tick;   /* recency for eviction scoring */
} wubu_residency_slot_t;

typedef struct {
    wubu_residency_slot_t *slots;
    int n_slots;
    int n_layers, n_experts;
    unsigned long long tick;        /* incremented once per route() */
    unsigned long long *freq;       /* [n_layers * n_experts] counts */
    unsigned long long hits, misses, evictions, prefetches, prefetch_hits;
} wubu_expert_residency_t;

int wubu_expert_residency_init(wubu_expert_residency_t *r, int slots,
                               int n_layers, int n_experts);
void wubu_expert_residency_free(wubu_expert_residency_t *r);

/* Route one layer call (ids[0..k)). out_slot[i] receives the slot to
 * use for ids[i]; out_miss[i] is 0 (resident), 1 (caller uploads now,
 * slot reserved pending until slot_ready), or 2 (prefetch pending:
 * caller waits for the fill, then uses the slot). Prefetch candidates
 * for the next layer are written to out_prefetch (expert ids, highest
 * frequency first, excluding resident/pending), count in *n_prefetch.
 * out_* arrays may be NULL where not needed. Returns 0 or -1. */
int wubu_expert_residency_route(wubu_expert_residency_t *r, int layer,
                                const int *ids, int k,
                                int *out_slot, int *out_miss,
                                int *out_prefetch, int prefetch_max,
                                int *n_prefetch);

/* Reserve a slot for prefetching (layer, expert). Returns the slot
 * index (already-tracked slot if present), or -1 when no slot can be
 * freed without evicting a just-routed slot. Marks new slots pending. */
int wubu_expert_residency_prefetch_reserve(wubu_expert_residency_t *r,
                                           int layer, int expert);

/* Mark a slot's fill complete (pending -> resident). */
void wubu_expert_residency_slot_ready(wubu_expert_residency_t *r, int slot);

/* Abandon a pending reservation (pending -> empty), e.g. when the
 * caller falls back to a non-resident path without uploading. */
void wubu_expert_residency_abandon(wubu_expert_residency_t *r, int slot);

/* Slot index holding (layer, expert) when resident or pending, else -1. */
int wubu_expert_residency_find(const wubu_expert_residency_t *r, int layer, int expert);

/* WUBU_RESIDENCY_EMPTY / RESIDENT / PENDING for a slot, -1 if invalid. */
int wubu_expert_residency_slot_state(const wubu_expert_residency_t *r, int slot);

void wubu_expert_residency_stats(const wubu_expert_residency_t *r,
                                 unsigned long long *hits,
                                 unsigned long long *misses,
                                 unsigned long long *evictions,
                                 unsigned long long *prefetches);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_EXPERT_RESIDENCY_H */
