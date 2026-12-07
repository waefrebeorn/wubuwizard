/* wubu_kv_semigroup.h -- semigroup parent composition of dual-slot KV blocks.
 *
 * Slermed from the PHOTON/Lux semigroup equations (arXiv:2512.20687 family):
 * G consecutive cold leaf blocks (each already dual-slot compressed by
 * wubu_kv_dualslot) merge into ONE parent with 2 slots. The merge is exact
 * in mass and convex in keys:
 *
 *   M_s        = sum_c m_{c,s}                      (parent mass, slot s)
 *   P_s(c, i)  = (m_{c,s} / M_s) * p_{c,s}(i)       (parent weights over raw tokens)
 *   K_{P,s}    = sum_c (m_{c,s} / M_s) * K_{c,s}    (parent slot key)
 *
 * Invariants (the semigroup guarantees that survive post-RoPE storage):
 *   - M_1 + M_2 == G * C_b exactly (child mass conservation, summed).
 *   - Parent weights lie on the simplex; parent keys lie in the convex
 *     hull of child slot keys (Zero-Breaker convexity by transitivity).
 *   - Composition is associative: merging parents equals merging leaves.
 *
 * Scope note: Lux additionally carries a RoPE DC-filter decomposition so
 * parent keys can be re-rotated exactly (Delta_DC === 0). Our engine stores
 * post-RoPE keys, where this module's convex merge is the exact part; the
 * DC/re-rotation layer belongs with the engine block table (piece 2b).
 */
#ifndef WUBU_KV_SEMIGROUP_H
#define WUBU_KV_SEMIGROUP_H

#include "wubu_kv_dualslot.h"

/* Compose G children (all with the same cb) into parent slot weights over
 * G*cb raw tokens. parent_p1/parent_p2: caller buffers of G*cb floats.
 * Returns 0 ok, -1 bad args (G<1, mixed cb, NULL), -2 degenerate mass. */
int wubu_kv_semigroup_compose(const wubu_dualslot_t *children, int g,
                              float *parent_p1, float *parent_p2,
                              double *parent_m1, double *parent_m2);

/* Parent slot keys/values from raw block keys/values: K,V are [n_tokens][d]
 * row-major, p1/p2 the parent weights ([n_tokens], each summing to 1).
 * k1/v1/k2/v2 receive the two parent slots ([d] each). Returns 0/-1. */
int wubu_kv_semigroup_apply(const float *p1, const float *p2, int n_tokens,
                            const float *K, const float *V, int d_model,
                            float *k1, float *v1, float *k2, float *v2);

#endif /* WUBU_KV_SEMIGROUP_H */
