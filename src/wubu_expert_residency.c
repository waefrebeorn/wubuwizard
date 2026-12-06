/*
 * wubu_expert_residency.c -- per-expert VRAM residency policy.
 * See wubu_expert_residency.h for the contract. Pure C11, no CUDA:
 * the .cu caller owns device buffers and copies.
 */

#include "wubu_expert_residency.h"

#include <stdlib.h>
#include <string.h>

int wubu_expert_residency_init(wubu_expert_residency_t *r, int slots,
                               int n_layers, int n_experts) {
    size_t nf;
    if (!r || slots <= 0 || slots > 65536 || n_layers <= 0 || n_experts <= 0)
        return -1;
    memset(r, 0, sizeof(*r));
    r->slots = (wubu_residency_slot_t *)calloc((size_t)slots, sizeof(*r->slots));
    nf = (size_t)n_layers * (size_t)n_experts;
    r->freq = (unsigned long long *)calloc(nf, sizeof(unsigned long long));
    if (!r->slots || !r->freq) {
        free(r->slots);
        free(r->freq);
        memset(r, 0, sizeof(*r));
        return -1;
    }
    for (int i = 0; i < slots; i++) {
        r->slots[i].layer = -1;
        r->slots[i].expert = -1;
        r->slots[i].state = WUBU_RESIDENCY_EMPTY;
    }
    r->n_slots = slots;
    r->n_layers = n_layers;
    r->n_experts = n_experts;
    return 0;
}

void wubu_expert_residency_free(wubu_expert_residency_t *r) {
    if (!r) return;
    free(r->slots);
    free(r->freq);
    memset(r, 0, sizeof(*r));
}

int wubu_expert_residency_find(const wubu_expert_residency_t *r, int layer, int expert) {
    if (!r || !r->slots) return -1;
    for (int i = 0; i < r->n_slots; i++)
        if (r->slots[i].state != WUBU_RESIDENCY_EMPTY &&
            r->slots[i].layer == layer && r->slots[i].expert == expert)
            return i;
    return -1;
}

int wubu_expert_residency_slot_state(const wubu_expert_residency_t *r, int slot) {
    if (!r || !r->slots || slot < 0 || slot >= r->n_slots) return -1;
    return r->slots[slot].state;
}

static double residency_score(const wubu_expert_residency_t *r,
                              const wubu_residency_slot_t *s) {
    unsigned long long age = r->tick - s->last_tick;
    return (double)(s->freq + 1) / (double)(age + 1);
}

/* Pick a slot to (re)use for a new expert: a free slot if any, else the
 * lowest-score occupied slot not routed in the current call. On eviction
 * the victim's state is cleared (caller overwrites its device buffers
 * only after any in-flight use is fenced by stream ordering). */
static int residency_pick_slot(wubu_expert_residency_t *r) {
    int victim = -1;
    double worst = 0.0;
    for (int i = 0; i < r->n_slots; i++) {
        wubu_residency_slot_t *s = &r->slots[i];
        if (s->state == WUBU_RESIDENCY_EMPTY) return i;
        if (s->last_tick == r->tick) continue; /* routed this call: protected */
        double sc = residency_score(r, s);
        if (victim < 0 || sc < worst) {
            victim = i;
            worst = sc;
        }
    }
    if (victim >= 0) r->evictions++;
    return victim;
}

int wubu_expert_residency_route(wubu_expert_residency_t *r, int layer,
                                const int *ids, int k,
                                int *out_slot, int *out_miss,
                                int *out_prefetch, int prefetch_max,
                                int *n_prefetch) {
    if (!r || !r->slots || !ids || k <= 0 || layer < 0 || layer >= r->n_layers)
        return -1;
    r->tick++;
    for (int i = 0; i < k; i++) {
        int e = ids[i];
        int slot, miss;
        if (e < 0 || e >= r->n_experts) return -1;
        r->freq[(size_t)layer * r->n_experts + e]++;
        slot = wubu_expert_residency_find(r, layer, e);
        if (slot >= 0) {
            wubu_residency_slot_t *s = &r->slots[slot];
            s->freq++;
            s->last_tick = r->tick;
            if (s->state == WUBU_RESIDENCY_RESIDENT) {
                miss = 0;
                r->hits++;
            } else {
                miss = 2; /* prefetch in flight */
                r->prefetch_hits++;
            }
        } else {
            slot = residency_pick_slot(r);
            if (slot < 0) return -1;
            wubu_residency_slot_t *s = &r->slots[slot];
            s->layer = layer;
            s->expert = e;
            s->state = WUBU_RESIDENCY_PENDING;
            s->freq = 1;
            s->last_tick = r->tick;
            miss = 1;
            r->misses++;
        }
        if (out_slot) out_slot[i] = slot;
        if (out_miss) out_miss[i] = miss;
    }
    if (n_prefetch) *n_prefetch = 0;
    if (out_prefetch && prefetch_max > 0) {
        int next = (layer + 1 < r->n_layers) ? layer + 1 : 0;
        int n = 0;
        /* Top-frequency non-resident experts of the next layer
         * (insertion into a small descending list). */
        for (int e = 0; e < r->n_experts; e++) {
            unsigned long long f = r->freq[(size_t)next * r->n_experts + e];
            int pos;
            if (f == 0) continue;
            if (wubu_expert_residency_find(r, next, e) >= 0) continue;
            pos = n;
            while (pos > 0 &&
                   r->freq[(size_t)next * r->n_experts + out_prefetch[pos - 1]] < f)
                pos--;
            if (pos >= prefetch_max) continue;
            if (n < prefetch_max) n++;
            for (int j = n - 1; j > pos; j--) out_prefetch[j] = out_prefetch[j - 1];
            out_prefetch[pos] = e;
        }
        if (n_prefetch) *n_prefetch = n;
    }
    return 0;
}

int wubu_expert_residency_prefetch_reserve(wubu_expert_residency_t *r,
                                           int layer, int expert) {
    int slot;
    if (!r || !r->slots || layer < 0 || layer >= r->n_layers ||
        expert < 0 || expert >= r->n_experts)
        return -1;
    slot = wubu_expert_residency_find(r, layer, expert);
    if (slot >= 0) return slot;
    slot = residency_pick_slot(r);
    if (slot < 0) return -1;
    wubu_residency_slot_t *s = &r->slots[slot];
    s->layer = layer;
    s->expert = expert;
    s->state = WUBU_RESIDENCY_PENDING;
    s->freq = 1;
    s->last_tick = r->tick;
    r->prefetches++;
    return slot;
}

void wubu_expert_residency_slot_ready(wubu_expert_residency_t *r, int slot) {
    if (!r || !r->slots || slot < 0 || slot >= r->n_slots) return;
    if (r->slots[slot].state == WUBU_RESIDENCY_PENDING)
        r->slots[slot].state = WUBU_RESIDENCY_RESIDENT;
}

void wubu_expert_residency_abandon(wubu_expert_residency_t *r, int slot) {
    if (!r || !r->slots || slot < 0 || slot >= r->n_slots) return;
    if (r->slots[slot].state == WUBU_RESIDENCY_PENDING) {
        r->slots[slot].state = WUBU_RESIDENCY_EMPTY;
        r->slots[slot].layer = -1;
        r->slots[slot].expert = -1;
    }
}

void wubu_expert_residency_stats(const wubu_expert_residency_t *r,
                                 unsigned long long *hits,
                                 unsigned long long *misses,
                                 unsigned long long *evictions,
                                 unsigned long long *prefetches) {
    if (!r) return;
    if (hits) *hits = r->hits;
    if (misses) *misses = r->misses;
    if (evictions) *evictions = r->evictions;
    if (prefetches) *prefetches = r->prefetches;
}
