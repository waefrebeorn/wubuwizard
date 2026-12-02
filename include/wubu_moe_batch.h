/* wubu_moe_batch.h -- expert-major batching bookkeeping for the MoE lane.
 *
 * Lane 3 runs the MoE block one token at a time, and each token routes to its OWN top-k experts, so there is no shared
 * expert set to batch against: the token->expert mapping has to be inverted first. That inversion (and the gather it
 * feeds) is where a batching bug would live -- a dropped pair silently loses an expert's contribution, a duplicated
 * pair counts it twice, and both still produce finite logits. So it lives here, on its own, with a test that checks the
 * partition exactly rather than approximately.
 */
#ifndef WUBU_MOE_BATCH_H
#define WUBU_MOE_BATCH_H

/* Invert the token->slot routing into per-slot token lists.
 *   idx    [nt][topk]  expert id chosen by token t at slot k (any order, may repeat across slots)
 *   pairs  [nt*topk]   output: for slot k, pairs[off[k] .. off[k]+count[k]-1] are the tokens that chose slot k
 *   off    [topk+1]    output: exclusive prefix sums of count; off[topk] == nt*topk
 * Returns 0 on success, -1 on bad arguments.
 * Every (t, k) pair appears exactly once in the output, in increasing k order and increasing t within a slot.
 */
int wubu_moe_batch_plan(const int *idx, int nt, int topk, int *pairs, int *off);

/* Gather the tokens named by pairs[off[k] .. off[k]+count[k]) from x[nt][d] into dst[count[k]][d].
 * Returns the number of rows written, or -1 on bad arguments. */
int wubu_moe_batch_gather(const float *x, int d, const int *pairs, int first, int count, float *dst);

/* Scatter-accumulate one slot's expert output back onto the tokens that produced it:
 *   out[pairs[j]] += weight[pairs[j]] * src[j][:d] (optionally scaled per token by dsc[pairs[j]]).
 * `w` may be NULL to skip the weighting; `dsc` may be NULL to skip the per-expert scale.
 * Returns 0 on success, -1 on bad arguments. */
int wubu_moe_batch_scatter(float *out, int d, const int *pairs, int first, int count,
                           const float *src, const float *w, const float *dsc);

/* Invert routing by EXPERT ID, which is the unit a batched kernel call can use: slot k of different tokens selects
 * different experts, so a slot-keyed batch would hand one kernel call a mixed set of weights. Tokens are bucketed by
 * idx[t][k] instead, and each bucket is one nt call against one expert's slab.
 *   bucket_of_expert  [n_expert]  output: number of (t,k) pairs that chose each expert
 *   off              [n_expert+1] output: exclusive prefix sums of bucket_of_expert
 *   pairs            [nt*topk]    output: token ids, grouped by expert, token order within a bucket
 *   slot_of_pair     [nt*topk]    optional (may be NULL): which slot k each pair came from
 * Returns 0 on success, -1 on bad arguments. Every (t,k) appears exactly once.
 */
int wubu_moe_batch_plan_by_expert(const int *idx, int nt, int topk, int n_expert, int *pairs, int *off, int *slot_of_pair);

#endif
