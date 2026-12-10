/* wubu_kv_dualslot.c -- see wubu_kv_dualslot.h for the equations.
 * Ground-up C11 implementation of the PHOTON/Lux dual-slot split spec. */
#include "wubu_kv_dualslot.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

int wubu_dualslot_compute(const float *logits, int cb, double tau, wubu_dualslot_t *out)
{
    if (!logits || !out || cb < 2 || !(tau > 0.0)) return -1;
    memset(out, 0, sizeof *out);
    out->cb = cb;
    out->p1 = (float *) malloc(sizeof(float) * (size_t) cb);
    out->p2 = (float *) malloc(sizeof(float) * (size_t) cb);
    out->alpha = (float *) malloc(sizeof(float) * (size_t) cb);
    double *pi = (double *) malloc(sizeof(double) * (size_t) cb);
    if (!out->p1 || !out->p2 || !out->alpha || !pi) {
        free(pi);
        wubu_dualslot_free(out);
        return -2;
    }
    /* stable softmax(logits / tau) in double */
    double mx = -INFINITY;
    for (int i = 0; i < cb; ++i) {
        const double z = (double) logits[i] / tau;
        pi[i] = z;
        if (z > mx) mx = z;
    }
    double sum = 0.0, pmax = 0.0;
    for (int i = 0; i < cb; ++i) {
        pi[i] = exp(pi[i] - mx);
        sum += pi[i];
    }
    for (int i = 0; i < cb; ++i) {
        pi[i] /= sum;
        if (pi[i] > pmax) pmax = pi[i];
    }
    /* effective support size, clamped to [1, cb-1] (never 0 or cb: both slots must exist) */
    double m2 = 1.0 / (pmax > 1e-15 ? pmax : 1e-15);
    if (m2 > (double) (cb - 1)) m2 = (double) (cb - 1);
    if (m2 < 1.0) m2 = 1.0;
    double m2e = 0.0;
    for (int i = 0; i < cb; ++i) {
        double a = m2 * pi[i];
        if (a < 0.0) a = 0.0;
        if (a > 1.0) a = 1.0;
        out->alpha[i] = (float) a;
        out->p2[i] = (float) pi[i];
        m2e += a;
    }
    const double m1e = (double) cb - m2e;   /* exact post-clip masses: m1e + m2e == cb */
    for (int i = 0; i < cb; ++i)
        out->p1[i] = (float) ((1.0 - (double) out->alpha[i]) / m1e);
    out->m1 = m1e;
    out->m2 = m2e;
    free(pi);
    return 0;
}

void wubu_dualslot_free(wubu_dualslot_t *w)
{
    if (!w) return;
    free(w->p1); free(w->p2); free(w->alpha);
    w->p1 = w->p2 = w->alpha = NULL;
    w->m1 = w->m2 = 0.0;
    w->cb = 0;
}

int wubu_dualslot_apply(const wubu_dualslot_t *w, const float *K, const float *V,
                        int d_model, float *k1, float *v1, float *k2, float *v2)
{
    if (!w || !K || !V || !k1 || !v1 || !k2 || !v2 || d_model <= 0 || w->cb < 2) return -1;
    for (int d = 0; d < d_model; ++d) { k1[d] = 0.0f; v1[d] = 0.0f; k2[d] = 0.0f; v2[d] = 0.0f; }
    for (int i = 0; i < w->cb; ++i) {
        const double a1 = (double) w->p1[i], a2 = (double) w->p2[i];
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
