/* wubu_kv_semigroup.c -- see wubu_kv_semigroup.h for the equations. */
#include "wubu_kv_semigroup.h"

#include <stdlib.h>
#include <string.h>

int wubu_kv_semigroup_compose(const wubu_dualslot_t *children, int g,
                              float *parent_p1, float *parent_p2,
                              double *parent_m1, double *parent_m2)
{
    if (!children || g < 1 || !parent_p1 || !parent_p2 || !parent_m1 || !parent_m2) return -1;
    const int cb = children[0].cb;
    if (cb < 2) return -1;
    double M1 = 0.0, M2 = 0.0;
    for (int c = 0; c < g; ++c) {
        if (children[c].cb != cb || !children[c].p1 || !children[c].p2) return -1;
        M1 += children[c].m1;
        M2 += children[c].m2;
    }
    if (!(M1 > 0.0) || !(M2 > 0.0)) return -2;
    for (int c = 0; c < g; ++c) {
        const double w1 = children[c].m1 / M1;
        const double w2 = children[c].m2 / M2;
        float *dst1 = parent_p1 + (size_t) c * (size_t) cb;
        float *dst2 = parent_p2 + (size_t) c * (size_t) cb;
        for (int i = 0; i < cb; ++i) {
            dst1[i] = (float) (w1 * (double) children[c].p1[i]);
            dst2[i] = (float) (w2 * (double) children[c].p2[i]);
        }
    }
    *parent_m1 = M1;
    *parent_m2 = M2;
    return 0;
}

int wubu_kv_semigroup_apply(const float *p1, const float *p2, int n_tokens,
                            const float *K, const float *V, int d_model,
                            float *k1, float *v1, float *k2, float *v2)
{
    if (!p1 || !p2 || n_tokens < 1 || !K || !V || !k1 || !v1 || !k2 || !v2 || d_model <= 0) return -1;
    for (int d = 0; d < d_model; ++d) { k1[d] = 0.0f; v1[d] = 0.0f; k2[d] = 0.0f; v2[d] = 0.0f; }
    for (int i = 0; i < n_tokens; ++i) {
        const double a1 = (double) p1[i], a2 = (double) p2[i];
        const float *ki = K + (size_t) i * (size_t) d_model;
        const float *vi = V + (size_t) i * (size_t) d_model;
        for (int d = 0; d < d_model; ++d) {
            k1[d] = (float) ((double) k1[d] + a1 * (double) ki[d]);
            v1[d] = (float) ((double) v1[d] + a1 * (double) vi[d]);
            k2[d] = (float) ((double) k2[d] + a2 * (double) ki[d]);
            v2[d] = (float) ((double) v2[d] + a2 * (double) vi[d]);
        }
    }
    return 0;
}
