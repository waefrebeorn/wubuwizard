/* wubu_moe_batch.c -- the bookkeeping behind expert-major MoE batching. See wubu_moe_batch.h for why it is separate. */
#include <string.h>
#include "wubu_moe_batch.h"

int wubu_moe_batch_plan(const int *idx, int nt, int topk, int *pairs, int *off)
{
    if (!idx || !pairs || !off || nt <= 0 || topk <= 0 || topk > 64) return -1;

    /* Counting sort on the SLOT POSITION k: the engine's accumulate loop consumes one slot at a time, and every token
     * contributes exactly one entry to each slot, so each slot's list has exactly nt entries. Deterministic ordering
     * (slot-major, then token order) means two runs of the same batch issue identical calls. */
    int fill[64];
    for (int k = 0; k <= topk; ++k) off[k] = 0;
    for (int t = 0; t < nt; ++t)
        for (int k = 0; k < topk; ++k) {
            if (idx[(size_t) t * topk + k] < 0) return -1;   /* negative id would read another expert's slab */
            ++off[k + 1];
        }
    for (int k = 0; k < topk; ++k) off[k + 1] += off[k];
    for (int k = 0; k < topk; ++k) fill[k] = off[k];
    for (int t = 0; t < nt; ++t)
        for (int k = 0; k < topk; ++k) pairs[fill[k]++] = t;
    return 0;
}

int wubu_moe_batch_gather(const float *x, int d, const int *pairs, int first, int count, float *dst)
{
    if (!x || !pairs || !dst || d <= 0 || first < 0 || count < 0) return -1;
    for (int j = 0; j < count; ++j) {
        const int t = pairs[first + j];
        if (t < 0) return -1;
        memcpy(dst + (size_t) j * d, x + (size_t) t * d, sizeof(float) * (size_t) d);
    }
    return count;
}

int wubu_moe_batch_scatter(float *out, int d, const int *pairs, int first, int count,
                           const float *src, const float *w, const float *dsc)
{
    if (!out || !pairs || !src || d <= 0 || first < 0 || count < 0) return -1;
    for (int j = 0; j < count; ++j) {
        const int t = pairs[first + j];
        if (t < 0) return -1;
        const float s = (w ? w[t] : 1.0f) * (dsc ? dsc[t] : 1.0f);
        float *o = out + (size_t) t * d;
        const float *r = src + (size_t) j * d;
        for (int i = 0; i < d; ++i) o[i] += s * r[i];
    }
    return 0;
}

int wubu_moe_batch_plan_by_expert(const int *idx, int nt, int topk, int n_expert, int *pairs, int *off, int *slot_of_pair)
{
    if (!idx || !pairs || !off || nt <= 0 || topk <= 0 || n_expert <= 0) return -1;
    for (int e = 0; e <= n_expert; ++e) off[e] = 0;
    for (int t = 0; t < nt; ++t)
        for (int k = 0; k < topk; ++k) {
            const int e = idx[(size_t) t * topk + k];
            if (e < 0 || e >= n_expert) return -1;      /* out-of-range id would read another expert's slab */
            ++off[e + 1];
        }
    for (int e = 0; e < n_expert; ++e) off[e + 1] += off[e];

    /* Second pass with a temporary cursor: needs n_expert ints, which is caller-owned (512 for this model) so it must
     * not be a stack array here. Use pairs itself for the cursor when it is large enough -- it is nt*topk entries and the
     * buckets can hold at most that many, but n_expert may exceed it, so the caller passes room: we write the cursor
     * into slot_of_pair when given, else we fill with the slow path. */
    if (slot_of_pair) {
        for (int e = 0; e < n_expert; ++e) slot_of_pair[e] = off[e];   /* borrowed as cursor until the fill finishes */
        for (int t = 0; t < nt; ++t)
            for (int k = 0; k < topk; ++k) {
                const int e = idx[(size_t) t * topk + k];
                pairs[slot_of_pair[e]++] = t;
            }
        return 0;
    }
    /* No scratch: place each pair by scanning its bucket's current occupancy (O(nt^2 topk^2) worst case, used by tests). */
    int written[512];
    if (n_expert > 512) return -1;
    for (int e = 0; e < n_expert; ++e) written[e] = off[e];
    for (int t = 0; t < nt; ++t)
        for (int k = 0; k < topk; ++k) {
            const int e = idx[(size_t) t * topk + k];
            pairs[written[e]++] = t;
        }
    return 0;
}
