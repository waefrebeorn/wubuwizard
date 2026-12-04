#ifndef WUBU_TOPK_H
#define WUBU_TOPK_H

#ifdef __cplusplus
extern "C" {
#endif

/* Exact top-k of `scores[0..n)`, descending. Ties resolve to the LOWER index.
 * Returns the number selected (min(k, n)); writes out_idx and, if non-NULL, out_val.
 * O(n log k) time, O(k) memory -- usable at 250k pooled entries per query. */
int wubu_topk(const float *scores, int n, int k, int *out_idx, float *out_val);

/* Brute-force selection with the same comparator; the oracle for the gate. */
int wubu_topk_ref(const float *scores, int n, int k, int *out_idx, float *out_val);

#ifdef __cplusplus
}
#endif
#endif
