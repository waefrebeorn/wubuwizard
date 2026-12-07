/* wubu_kv_dualslot.h -- Min-entropy complementary dual-slot KV block compression.
 *
 * Slermed (ground-up reimplementation) from the PHOTON/Lux equations
 * (Ichikawa et al., arXiv:2512.20687; Altena-Works/Lux v0.4 dual-slot split):
 * a block of C_b tokens collapses to TWO convex slots whose masses sum EXACTLY
 * to C_b, so attention over the slots with the log-mass correction is exact
 * in the needle limit and mass-preserving everywhere:
 *
 *   pi_i   = softmax(logits_i / tau)
 *   m_2    = clip(1 / max_j pi_j, 1, C_b - 1)        (effective support size)
 *   alpha_i= clip(m_2 * pi_i, 0, 1)                  (slot-2 membership)
 *   m2e    = sum(alpha),  m1e = C_b - m2e            (exact, post-clip masses)
 *   P_2(i) = pi_i,        P_1(i) = (1 - alpha_i) / m1e
 *
 * Slot keys/values are the convex combinations K_s = sum_i P_s(i) K_i,
 * V_s = sum_i P_s(i) V_i. The caller adds log(m_s) to slot logits for exact
 * log-sum-exp over the block. Compression: C_b tokens -> 2 slots.
 */
#ifndef WUBU_KV_DUALSLOT_H
#define WUBU_KV_DUALSLOT_H

#include <stddef.h>

typedef struct {
    float *p1;    /* [cb] background convex weights (sum == 1) */
    float *p2;    /* [cb] salience convex weights == pi (sum == 1) */
    float *alpha; /* [cb] slot-2 membership, in [0,1] */
    double m1;    /* exact slot-1 mass, in [1, cb-1] */
    double m2;    /* exact slot-2 mass, m1 + m2 == cb */
    int cb;
} wubu_dualslot_t;

/* Compute the split for one block. logits: [cb] salience scores (any scale).
 * tau > 0 is the softmax temperature. Returns 0 on success, -1 on bad args
 * (cb < 2, tau <= 0, NULL), -2 on allocation failure. Caller frees with
 * wubu_dualslot_free. */
int wubu_dualslot_compute(const float *logits, int cb, double tau, wubu_dualslot_t *out);
void wubu_dualslot_free(wubu_dualslot_t *w);

/* Slot keys/values for one block: K,V are [cb][d_model] row-major.
 * k1/v1 receive slot 1, k2/v2 slot 2 (each [d_model]). Returns 0/-1. */
int wubu_dualslot_apply(const wubu_dualslot_t *w, const float *K, const float *V,
                        int d_model, float *k1, float *v1, float *k2, float *v2);

#endif /* WUBU_KV_DUALSLOT_H */
