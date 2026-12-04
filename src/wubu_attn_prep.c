/* wubu_attn_prep.c -- per-head RMS norm and KV pooling for Qwen4's attention layers.
 *
 * QK NORM: `attn_q_norm [256]` and `attn_k_norm [256]` are ONE gamma of head_dim, shared across heads -- the same shape
 * logic as ssm_norm [128] in the recurrent layers. Per-head RMS normalisation is applied BEFORE rotary, which is the
 * order every Qwen generation uses: normalise, then rotate. Normalising after rotary would re-scale a rotated vector and
 * destroy the position encoding's unit-norm property.
 *
 * KV POOL: `attention.compress_ratios` is [0,0,0,4, 0,0,0,4, ...] -- the 4:1 pool exists only on the ten attention
 * layers, and the indexer scores against the POOLED keys (llama.cpp qwen4exp.cpp builds `pooled_new` and applies rotary
 * to it separately, with its own `new_pool_pos`). The pool is a mean over `ratio` consecutive positions, stride = ratio.
 *
 * GATE: `make attn_prep_test` -- norm vs a double reference with the property that a scaled input normalises to the same
 * output (that is what "RMS" means), pool vs a direct average, and the carry case where a ragged tail is shorter than
 * the ratio.
 */
#include "wubu_attn_prep.h"

#include <math.h>
#include <stddef.h>

int wubu_rmsnorm_heads(float *x, int n_head, int d, const float *gamma, float eps)
{
    if (!x || !gamma || n_head <= 0 || d <= 0) return 0;
    for (int h = 0; h < n_head; ++h) {
        float *xh = x + (size_t) h * d;
        double ss = 0.0;
        for (int i = 0; i < d; ++i) ss += (double) xh[i] * xh[i];
        const float inv = 1.0f / sqrtf((float) (ss / (double) d) + eps);
        for (int i = 0; i < d; ++i) xh[i] = xh[i] * inv * gamma[i];
    }
    return 1;
}

int wubu_rmsnorm_heads_ref(float *x, int n_head, int d, const float *gamma, float eps)
{
    for (int h = 0; h < n_head; ++h) {
        float *xh = x + (size_t) h * d;
        double ss = 0.0;
        for (int i = 0; i < d; ++i) ss += (double) xh[i] * (double) xh[i];
        const double inv = 1.0 / sqrt(ss / (double) d + (double) eps);
        for (int i = 0; i < d; ++i) xh[i] = (float) ((double) xh[i] * inv * (double) gamma[i]);
    }
    return 1;
}

int wubu_kv_pool(const float *k, const float *v, int n_pos, int ratio,
                 float *pk, float *pv, int n_head, int d)
{
    if (!k || !v || !pk || !pv || n_pos <= 0 || ratio <= 0 || n_head <= 0 || d <= 0) return 0;
    const int n_pool = n_pos / ratio;            /* ragged tail dropped, as the reference does */
    const float inv = 1.0f / (float) ratio;
    for (int p = 0; p < n_pool; ++p) {
        for (int h = 0; h < n_head; ++h) {
            float *dk = pk + ((size_t) p * n_head + h) * d;
            float *dv = pv + ((size_t) p * n_head + h) * d;
            for (int i = 0; i < d; ++i) { dk[i] = 0.0f; dv[i] = 0.0f; }
            for (int j = 0; j < ratio; ++j) {
                const size_t src = ((size_t) (p * ratio + j) * n_head + h) * d;
                for (int i = 0; i < d; ++i) { dk[i] += k[src + i]; dv[i] += v[src + i]; }
            }
            for (int i = 0; i < d; ++i) { dk[i] *= inv; dv[i] *= inv; }
        }
    }
    return n_pool;
}
