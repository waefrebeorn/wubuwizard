/* wubu_moe_group.h -- bucket (token, expert) pairs by expert for a grouped MoE GEMM.
 *
 * WHY. Prefill is measured bandwidth-bound: ~2.6-3.7 GB of active expert weights are read per prompt token because every
 * token visits its experts separately, so the same expert's rows are streamed once per token that happens to route to it.
 * Reading each expert once per prompt and applying it to all of its tokens needs exactly one thing first: the tokens
 * grouped by expert. This module is that grouping and nothing else -- no allocation beyond the caller's arrays, no I/O, no
 * dependence on the model, so it can be gated against a brute-force reference on random routing.
 *
 * Counting sort, stable within an expert, so the token order inside a group follows prompt order. That matters: the
 * accumulate step scatters into y[t] with the router's weight for that (token, expert) pair, and a stable order keeps the
 * summation order per output token identical no matter how many experts are present.
 */
#ifndef WUBU_MOE_GROUP_H
#define WUBU_MOE_GROUP_H

/* Inputs:
 *   picks   [n_tok * topk]  expert ids per token, -1 meaning "no expert" (skipped)
 *   weights [n_tok * topk]  routing weight per pair (may be NULL; not used by the grouping itself, only copied through)
 * Outputs (all caller-allocated):
 *   count   [n_experts]      pairs per expert
 *   offset  [n_experts + 1]  prefix sums; expert e owns slots [offset[e], offset[e+1])
 *   order   [n_tok * topk]   pair indices (t * topk + k), grouped by expert and stable inside a group
 *   pair    [n_tok * topk]   token index of each slot in `order` (for an in-order read of the activations)
 * Returns the number of pairs placed (<= n_tok * topk), or -1 on invalid arguments.
 */
int wubu_moe_group_pairs(int n_tok, int topk, const int *picks, int n_experts,
                         int *count, int *offset, int *order, int *pair);

#endif /* WUBU_MOE_GROUP_H */
