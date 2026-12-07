/* wubu_kv_dc.h -- exact separated-DC RoPE key compression (G16 piece 2b math).
 *
 * Slermed from the PHOTON/Lux DC equations (arXiv:2512.20687 family):
 * a block's keys compress into a relative-phase key plus a per-pair DC
 * rotation filter, such that the attention dot is EXACT (Delta_DC == 0):
 *
 *   k_rel  = sum_i w_i R(p_i - p_bar) (k_i - mu_K)     (centered, pre-RoPE keys)
 *   Psi_b  = sum_i w_i R(p_i - p_bar)                  (per-pair cos/sin averages)
 *   <R(t)q, sum_i w_i R(p_i)k_i>
 *          = <R(t)q, R(p_bar) k_rel> + <R(t-p_bar)q, Psi_b mu_K>
 *
 * RoPE convention: NeoX/HF half-split pairs (x[:M], x[M:2M]) on the first
 * rotary_dim dims; the NoPE tail passes through untouched. Frequencies are
 * the plain geometric ladder theta^(-2m/rotary_dim) (YaRN is engine-side
 * when the block table wires in -- omega[] can be supplied by the caller).
 */
#ifndef WUBU_KV_DC_H
#define WUBU_KV_DC_H

typedef struct {
    int head_dim;
    int rotary_dim;   /* even, 0..head_dim */
    double theta;     /* RoPE base, > 1 */
} wubu_rope_spec_t;

/* omega[m] = theta^(-2m/rotary_dim), m < rotary_dim/2. Returns 0/-1. */
int wubu_rope_omega(const wubu_rope_spec_t *spec, double *omega_out);

/* Apply partial RoPE at scalar position to x[head_dim] -> out (may alias x).
 * omega from wubu_rope_omega (or caller-supplied YaRN ladder). Returns 0/-1. */
int wubu_rope_apply(const wubu_rope_spec_t *spec, const double *omega,
                    const float *x, double pos, float *out);

/* Dirichlet kernel D_C(w) = sin(Cw/2) / (C sin(w/2)), D=1 at w in 2*pi*Z. */
double wubu_kv_dc_dirichlet(double w, int cb);

/* Compress one block: keys_pre is [cb][head_dim] PRE-RoPE keys, positions[cb]
 * their absolute positions, weights[cb] convex (sum 1), mu_K the static
 * centroid [head_dim]. p_bar = mean(positions) if p_bar_in < 0 else given.
 * Outputs k_rel[head_dim], psi_cos/psi_sin [num_pairs]. Returns 0/-1. */
int wubu_kv_dc_compress(const wubu_rope_spec_t *spec, const double *omega,
                        const float *keys_pre, const double *positions,
                        const float *weights, int cb, const float *mu_k,
                        double p_bar_in, float *k_rel_out,
                        double *psi_cos_out, double *psi_sin_out);

/* Exact separated-DC dot: <R(t)q, R(p_bar)k_rel> + <R(t-p_bar)q, Psi mu_K>.
 * Equals sum_i w_i <R(t)q, R(p_i)k_i> to f64 precision. Returns dot or NAN on bad args. */
double wubu_kv_dc_dot(const wubu_rope_spec_t *spec, const double *omega,
                      const float *q_pre, double t,
                      const float *k_rel, double p_bar, const float *mu_k,
                      const double *psi_cos, const double *psi_sin);

/* Semigroup composition of G child relative-phase slots into one parent
 * (per slot channel, Lux _compose_single_slot_channel):
 *   parent_center = sum_c m_c * p_c / M,  M = sum_c m_c
 *   parent_k_rel  = sum_c (m_c/M) * R(p_c - parent_center) k_rel_c
 *   parent_psi    = sum_c (m_c/M) * R2d((p_c - parent_center)*omega) psi_c
 *                   (per-pair 2D rotation of (cos,sin) by the center delta)
 * child_k_rel: [G][head_dim]; child_psi_cos/sin: [G][num_pairs];
 * centers/masses: [G]. Outputs parent_k_rel, parent psi arrays, *parent_center,
 * *parent_mass. Guarantees compose(children) == compress(all raw tokens)
 * to float precision (gated in test_kv_dc_compose). Returns 0/-1. */
int wubu_kv_dc_compose(const wubu_rope_spec_t *spec, const double *omega,
                       const float *child_k_rel, const double *centers,
                       const double *masses, int G,
                       const double *child_psi_cos, const double *child_psi_sin,
                       float *parent_k_rel, double *parent_psi_cos,
                       double *parent_psi_sin, double *parent_center,
                       double *parent_mass);

#endif /* WUBU_KV_DC_H */
