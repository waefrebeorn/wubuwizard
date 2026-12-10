/* wubu_kv_dc.c -- see wubu_kv_dc.h. Double-precision internals. */
#include "wubu_kv_dc.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static int spec_ok(const wubu_rope_spec_t *s)
{
    return s && s->head_dim >= 1 && s->rotary_dim >= 0 && s->rotary_dim <= s->head_dim
        && (s->rotary_dim % 2) == 0 && s->theta > 1.0;
}

int wubu_rope_omega(const wubu_rope_spec_t *spec, double *omega_out)
{
    if (!spec_ok(spec) || (spec->rotary_dim > 0 && !omega_out)) return -1;
    const int np = spec->rotary_dim / 2;
    for (int m = 0; m < np; ++m)
        omega_out[m] = pow(spec->theta, -2.0 * (double) m / (double) spec->rotary_dim);
    return 0;
}

/* rotate the first rotary_dim dims of x (in double) by pos*omega per pair */
static void rotate_partial_d(const wubu_rope_spec_t *spec, const double *omega,
                             const double *x, double pos, double *out)
{
    const int np = spec->rotary_dim / 2;
    for (int m = 0; m < np; ++m) {
        const double a = pos * omega[m];
        const double c = cos(a), s = sin(a);
        const double x1 = x[m], x2 = x[m + np];
        out[m] = x1 * c - x2 * s;
        out[m + np] = x1 * s + x2 * c;
    }
    for (int d = spec->rotary_dim; d < spec->head_dim; ++d) out[d] = x[d];
}

int wubu_rope_apply(const wubu_rope_spec_t *spec, const double *omega,
                    const float *x, double pos, float *out)
{
    if (!spec_ok(spec) || !x || !out || (spec->rotary_dim > 0 && !omega)) return -1;
    double *xd = (double *) malloc(sizeof(double) * (size_t) spec->head_dim);
    double *od = (double *) malloc(sizeof(double) * (size_t) spec->head_dim);
    if (!xd || !od) { free(xd); free(od); return -1; }
    for (int d = 0; d < spec->head_dim; ++d) xd[d] = x[d];
    rotate_partial_d(spec, omega, xd, pos, od);
    for (int d = 0; d < spec->head_dim; ++d) out[d] = (float) od[d];
    free(xd); free(od);
    return 0;
}

double wubu_kv_dc_dirichlet(double w, int cb)
{
    if (cb < 1) return NAN;
    const double sh = sin(0.5 * w);
    if (fabs(sh) < 1e-12) return 1.0;   /* w in 2*pi*Z: average of identity rotations */
    return sin(0.5 * (double) cb * w) / ((double) cb * sh);
}

int wubu_kv_dc_compress(const wubu_rope_spec_t *spec, const double *omega,
                        const float *keys_pre, const double *positions,
                        const float *weights, int cb, const float *mu_k,
                        double p_bar_in, float *k_rel_out,
                        double *psi_cos_out, double *psi_sin_out)
{
    if (!spec_ok(spec) || !keys_pre || !positions || !weights || cb < 1 || !mu_k || !k_rel_out) return -1;
    const int np = spec->rotary_dim / 2;
    if (np > 0 && (!omega || !psi_cos_out || !psi_sin_out)) return -1;
    const int D = spec->head_dim;
    double p_bar = p_bar_in;
    if (p_bar < 0.0) {
        p_bar = 0.0;
        for (int i = 0; i < cb; ++i) p_bar += positions[i];
        p_bar /= (double) cb;
    }
    double *acc = (double *) calloc((size_t) D, sizeof(double));
    if (!acc) return -1;
    if (np > 0) { memset(psi_cos_out, 0, sizeof(double) * (size_t) np); memset(psi_sin_out, 0, sizeof(double) * (size_t) np); }
    double *tmp = (double *) malloc(sizeof(double) * (size_t) D);
    double *cen = (double *) malloc(sizeof(double) * (size_t) D);
    if (!tmp || !cen) { free(acc); free(tmp); free(cen); return -1; }
    for (int i = 0; i < cb; ++i) {
        const float *ki = keys_pre + (size_t) i * (size_t) D;
        for (int d = 0; d < D; ++d) cen[d] = (double) ki[d] - (double) mu_k[d];
        rotate_partial_d(spec, omega, cen, positions[i] - p_bar, tmp);
        const double w = (double) weights[i];
        for (int d = 0; d < D; ++d) acc[d] += w * tmp[d];
        for (int m = 0; m < np; ++m) {
            const double a = (positions[i] - p_bar) * omega[m];
            psi_cos_out[m] += w * cos(a);
            psi_sin_out[m] += w * sin(a);
        }
    }
    for (int d = 0; d < D; ++d) k_rel_out[d] = (float) acc[d];
    free(acc); free(tmp); free(cen);
    return 0;
}

double wubu_kv_dc_dot(const wubu_rope_spec_t *spec, const double *omega,
                      const float *q_pre, double t,
                      const float *k_rel, double p_bar, const float *mu_k,
                      const double *psi_cos, const double *psi_sin)
{
    if (!spec_ok(spec) || !q_pre || !k_rel || !mu_k) return NAN;
    const int np = spec->rotary_dim / 2;
    if (np > 0 && (!omega || !psi_cos || !psi_sin)) return NAN;
    const int D = spec->head_dim;
    double *qr = (double *) malloc(sizeof(double) * (size_t) D);
    double *kr = (double *) malloc(sizeof(double) * (size_t) D);
    double *qr2 = (double *) malloc(sizeof(double) * (size_t) D);
    double *mu = (double *) malloc(sizeof(double) * (size_t) D);
    if (!qr || !kr || !qr2 || !mu) { free(qr); free(kr); free(qr2); free(mu); return NAN; }
    for (int d = 0; d < D; ++d) { qr[d] = q_pre[d]; kr[d] = k_rel[d]; qr2[d] = q_pre[d]; mu[d] = mu_k[d]; }
    /* <R(t)q, R(p_bar) k_rel> */
    double *qt = (double *) malloc(sizeof(double) * (size_t) D);
    double *kp = (double *) malloc(sizeof(double) * (size_t) D);
    if (!qt || !kp) { free(qr); free(kr); free(qr2); free(mu); free(qt); free(kp); return NAN; }
    rotate_partial_d(spec, omega, qr, t, qt);
    rotate_partial_d(spec, omega, kr, p_bar, kp);
    double dot = 0.0;
    for (int d = 0; d < D; ++d) dot += qt[d] * kp[d];
    /* <R(t-p_bar)q, Psi mu>: filter mu per pair (identity on the NoPE tail) */
    double *mf = (double *) malloc(sizeof(double) * (size_t) D);
    if (!mf) { free(qr); free(kr); free(qr2); free(mu); free(qt); free(kp); return NAN; }
    for (int m = 0; m < np; ++m) {
        const double m1 = mu[m], m2 = mu[m + np];
        mf[m] = m1 * psi_cos[m] - m2 * psi_sin[m];
        mf[m + np] = m1 * psi_sin[m] + m2 * psi_cos[m];
    }
    for (int d = spec->rotary_dim; d < D; ++d) mf[d] = mu[d];
    rotate_partial_d(spec, omega, qr2, t - p_bar, qt);   /* reuse qt slot */
    for (int d = 0; d < D; ++d) dot += qt[d] * mf[d];
    free(qr); free(kr); free(qr2); free(mu); free(qt); free(kp); free(mf);
    return dot;
}

int wubu_kv_dc_compose(const wubu_rope_spec_t *spec, const double *omega,
                       const float *child_k_rel, const double *centers,
                       const double *masses, int G,
                       const double *child_psi_cos, const double *child_psi_sin,
                       float *parent_k_rel, double *parent_psi_cos,
                       double *parent_psi_sin, double *parent_center,
                       double *parent_mass)
{
    if (!spec_ok(spec) || !child_k_rel || !centers || !masses || G < 1
        || !parent_k_rel || !parent_center || !parent_mass) return -1;
    const int np = spec->rotary_dim / 2;
    if (np > 0 && (!omega || !child_psi_cos || !child_psi_sin || !parent_psi_cos || !parent_psi_sin)) return -1;
    const int D = spec->head_dim;
    double M = 0.0;
    for (int c = 0; c < G; ++c) {
        if (!(masses[c] > 0.0)) return -1;
        M += masses[c];
    }
    if (!(M > 0.0)) return -1;
    double pc = 0.0;
    for (int c = 0; c < G; ++c) pc += masses[c] * centers[c];
    pc /= M;
    double *acc = (double *) calloc((size_t) D, sizeof(double));
    if (!acc) return -1;
    if (np > 0) {
        memset(parent_psi_cos, 0, sizeof(double) * (size_t) np);
        memset(parent_psi_sin, 0, sizeof(double) * (size_t) np);
    }
    double *tmp = (double *) malloc(sizeof(double) * (size_t) D);
    double *cen = (double *) malloc(sizeof(double) * (size_t) D);
    if (!tmp || !cen) { free(acc); free(tmp); free(cen); return -1; }
    for (int c = 0; c < G; ++c) {
        const double w = masses[c] / M;
        const double dp = centers[c] - pc;
        const float *kc = child_k_rel + (size_t) c * (size_t) D;
        for (int d = 0; d < D; ++d) cen[d] = kc[d];
        rotate_partial_d(spec, omega, cen, dp, tmp);
        for (int d = 0; d < D; ++d) acc[d] += w * tmp[d];
        for (int m = 0; m < np; ++m) {
            const double a = dp * omega[m];
            const double ca = cos(a), sa = sin(a);
            const double pcc = child_psi_cos[(size_t) c * np + m];
            const double pss = child_psi_sin[(size_t) c * np + m];
            parent_psi_cos[m] += w * (ca * pcc - sa * pss);
            parent_psi_sin[m] += w * (sa * pcc + ca * pss);
        }
    }
    for (int d = 0; d < D; ++d) parent_k_rel[d] = (float) acc[d];
    *parent_center = pc;
    *parent_mass = M;
    free(acc); free(tmp); free(cen);
    return 0;
}
