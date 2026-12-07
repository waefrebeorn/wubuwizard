/* wubu_kv_tiers.h -- KKT water-filling KV tier allocator (PHOTON/Lux slerm).
 *
 * Assigns each (layer, block) KV entry a fidelity tier under a VRAM budget:
 *   tier 0 = raw (cost 1), tier 1 = 1/4, tier 2 = 1/16, tier 3 = 1/64.
 * Exact discrete solver (eps -> 0+): every entry starts at tier 3; its three
 * upgrades (3->2, 2->1, 1->0) have marginal utility/cost ratios S*r32, S*r21,
 * S*r10 (strictly decreasing when utilities have diminishing returns).
 * Greedy by descending ratio under the budget is the exact KKT solution;
 * the cutoff ratio is the dual water level lambda*.
 *
 * Slermed from the published Lux equations (arXiv:2512.20687 family);
 * defaults costs {1, 1/4, 1/16, 1/64}, utilities {1, 0.85, 0.50, 0.20}.
 */
#ifndef WUBU_KV_TIERS_H
#define WUBU_KV_TIERS_H

#include <stddef.h>
#include <stdint.h>

/* Solve tier assignment for n entries with salience scores S[i] >= 0.
 * budget is in tier-0-equivalent units (sum of costs). costs/utils are the
 * 4 tier costs/utilities; diminishing returns (r32 > r21 > r10 > 0) required.
 * Outputs (any may be NULL): tiers_out[n] in {0,1,2,3}, and the totals.
 * Returns 0 ok, -1 bad args (incl. non-diminishing ratios), -2 alloc failure. */
int wubu_kv_tiers_solve(const double *scores, int n, double budget,
                        const double costs[4], const double utils[4],
                        int8_t *tiers_out,
                        double *lambda_out, double *cost_out, double *util_out);

/* Sched A semigroup group size G for a KV-source layer: normalized depth
 * d = layer/(L-1) in [0.55, 0.90] (retrieval peak) -> 16, else 32. */
int wubu_kv_sched_a_group(int layer, int num_layers);

#endif /* WUBU_KV_TIERS_H */
