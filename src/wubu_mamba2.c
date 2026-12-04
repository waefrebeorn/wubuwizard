/* wubu_mamba2.c -- Mamba-2 selective scan core.
 *
 * WHY THIS EXISTS: Qwen4-35B-A3B is 3:1 hybrid -- `qwen4exp.attention.recurrent_layers` is True,True,True,False over 40
 * layers, so 30 of its 40 layers are state-space layers and only 10 are attention. Without this kernel the model cannot
 * run at all, whatever the attention path does. The tree's `wubu_nested_ssm` is a different construct (softmax weights
 * over K), so nothing was reusable beyond the arch family hook.
 *
 * PARAMETERISATION, taken from llama.cpp's `src/models/mamba-base.cpp` (`llm_build_mamba_base::build_mamba_layer`) and
 * cross-checked against the Qwen4 GGUF keys:
 *   1. xz = ssm_in @ cur, split into x and z (gate)
 *   2. conv: state of (d_conv-1) columns, concat, depthwise causal conv, +bias, silu
 *   3. dt,B,C projected from the convolved x
 *   4. selective scan with A_log, D, dt_bias
 *   5. output gated by silu(z)
 *
 * This module owns steps 3-5 for one layer: the scan, which is the part that must be numerically exact. Steps 1-2 are
 * dense matvecs and a depthwise conv, already in the tree.
 *
 * QWEN4 GEOMETRY (from the GGUF header, not assumed): ssm.inner_size 4096 = n_head * head_dim with n_head = group_count
 * 16 => head_dim 256; ssm.state_size 128; ssm.time_step_rank 32; ssm.conv_kernel 4.
 *
 * MAMBA-2 DISCRETISATION (one head h, one channel c of head_dim, one state element s):
 *   dt   = softplus(dt_raw + dt_bias)            > 0
 *   A    = -exp(A_log)                           < 0   (so dA < 1: stable)
 *   dA   = exp(dt * A)
 *   h_s <- dA * h_s + dt * B_s * x
 *   y    = sum_s C_s * h_s + D * x
 *   out  = y * silu(z)
 * Note there is no dt-shift form here: Mamba-2 uses the scalar dA/dt product per head, not Mamba-1's per-channel
 * delta/basis matrices -- mixing the two is the classic way to get a model that runs and produces nonsense.
 *
 * GATE: `make mamba2_test` compares this float path against a double-precision scalar reference over random shapes and
 * prints the worst relative error. Nothing here is claimed to work on a real model until a layer-level oracle agrees.
 */
#include "wubu_mamba2.h"

#include <math.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>

#ifndef MAMBA2_OMP_MIN
#define MAMBA2_OMP_MIN 2      /* below this many heads the threads cost more than they save */
#endif

/* softplus with the naive exp overflow avoided: log1p(exp(x)) == x + log1p(exp(-x)) for x > 0. */
static inline double m2_softplus(double v)
{
    if (v > 20.0) return v;                 /* exp(20) already saturates float precision */
    if (v < -20.0) return exp(v);
    return log1p(exp(v));
}

static inline float m2_silu(float v)
{
    return v / (1.0f + expf(-v));
}

int wubu_mamba2_scan(const float *A_log, const float *D, const float *dt_bias,
                     const float *dt_raw, const float *B, const float *C,
                     const float *x, const float *z,
                     float *y, float *state,
                     int T, int n_head, int head_dim, int d_state)
{
    if (!A_log || !D || !dt_bias || !dt_raw || !B || !C || !x || !y || !state) return 0;
    if (T <= 0 || n_head <= 0 || head_dim <= 0 || d_state <= 0) return 0;

    const size_t st_span = (size_t) head_dim * (size_t) d_state;
    for (int h = 0; h < n_head; ++h) {
        const float *al = A_log + (size_t) h * (size_t) d_state;
        const float *dh = D + (size_t) h * (size_t) head_dim;
        float *sh = state + (size_t) h * st_span;
        const float db = dt_bias[h];
        for (int t = 0; t < T; ++t) {
            const float dt = (float) m2_softplus((double) dt_raw[(size_t) t * n_head + h] + (double) db);
            const float *Bt = B + ((size_t) t * n_head + h) * (size_t) d_state;
            const float *Ct = C + ((size_t) t * n_head + h) * (size_t) d_state;
            const float *xt = x + ((size_t) t * n_head + h) * (size_t) head_dim;
            const float *zt = z ? z + ((size_t) t * n_head + h) * (size_t) head_dim : NULL;
            float *yt = y + ((size_t) t * n_head + h) * (size_t) head_dim;

            for (int c = 0; c < head_dim; ++c) {
                float *hrow = sh + (size_t) c * (size_t) d_state;
                const float xc = xt[c];
                float acc = 0.0f;
                for (int s = 0; s < d_state; ++s) {
                    const float A = -expf(al[s]);
                    const float dA = expf(dt * A);
                    hrow[s] = dA * hrow[s] + dt * Bt[s] * xc;
                    acc += Ct[s] * hrow[s];
                }
                acc += dh[c] * xc;
                yt[c] = zt ? acc * m2_silu(zt[c]) : acc;
            }
        }
    }
    return 1;
}

int wubu_mamba2_scan_ref(const float *A_log, const float *D, const float *dt_bias,
                         const float *dt_raw, const float *B, const float *C,
                         const float *x, const float *z,
                         float *y, float *state,
                         int T, int n_head, int head_dim, int d_state)
{
    if (!A_log || !D || !dt_bias || !dt_raw || !B || !C || !x || !y || !state) return 0;
    if (T <= 0 || n_head <= 0 || head_dim <= 0 || d_state <= 0) return 0;

    /* A float state array would carry float rounding through all T steps -- exactly the error being measured -- so the
     * reference keeps its own double buffer and converts only on the way out. */
    const size_t st_span = (size_t) head_dim * (size_t) d_state;
    const size_t n_st = (size_t) n_head * st_span;
    double *dstate = (double *) malloc(n_st * sizeof(double));
    if (!dstate) return 0;
    for (size_t i = 0; i < n_st; ++i) dstate[i] = (double) state[i];

    for (int h = 0; h < n_head; ++h) {
        const float *al = A_log + (size_t) h * (size_t) d_state;
        const float *dh = D + (size_t) h * (size_t) head_dim;
        double *sh = dstate + (size_t) h * st_span;
        const double db = (double) dt_bias[h];
        for (int t = 0; t < T; ++t) {
            const double dt = m2_softplus((double) dt_raw[(size_t) t * n_head + h] + db);
            const float *Bt = B + ((size_t) t * n_head + h) * (size_t) d_state;
            const float *Ct = C + ((size_t) t * n_head + h) * (size_t) d_state;
            const float *xt = x + ((size_t) t * n_head + h) * (size_t) head_dim;
            const float *zt = z ? z + ((size_t) t * n_head + h) * (size_t) head_dim : NULL;
            float *yt = y + ((size_t) t * n_head + h) * (size_t) head_dim;
            for (int c = 0; c < head_dim; ++c) {
                double *hrow = sh + (size_t) c * (size_t) d_state;
                const double xc = (double) xt[c];
                double acc = 0.0;
                for (int s = 0; s < d_state; ++s) {
                    const double A = -exp((double) al[s]);
                    const double dA = exp(dt * A);
                    const double hs = dA * hrow[s] + dt * (double) Bt[s] * xc;
                    hrow[s] = hs;
                    acc += (double) Ct[s] * hs;
                }
                acc += (double) dh[c] * xc;
                yt[c] = (float) (zt ? acc * (double) m2_silu(zt[c]) : acc);
            }
        }
    }
    for (size_t i = 0; i < n_st; ++i) state[i] = (float) dstate[i];
    free(dstate);
    return 1;
}
