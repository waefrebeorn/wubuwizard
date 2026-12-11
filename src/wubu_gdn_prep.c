/* wubu_gdn_prep.c -- the preprocessing chain that feeds a Gated DeltaNet step (Qwen4 recurrent layers).
 *
 * FROM THE TENSORS, NOT FROM THE HEADER:
 *   attn_qkv_gate.weight [2048, 12288]   one fused projection: q(2048) k(2048) v(4096) z(4096)
 *   ssm_conv1d.weight    [4, 8192]       depthwise conv over q,k,v ONLY -- 8192 = 2*key_dim + value_dim
 *   NO conv bias tensor exists in this GGUF, unlike llama.cpp's mamba2 which adds ssm_conv1d_b.
 *
 * ORDER (llama.cpp src/models/qwen3next.cpp):
 *   qkvz -> take the qkv slice -> 4-tap causal conv (state of 3 columns) -> silu -> split q,k,v
 *        -> L2-normalise q and k per k-head (with eps) -> z passes through untouched for the output gate
 *
 * The conv deliberately does NOT touch z: z is the output gate and is not convolved, so convolving all 12288 channels
 * would be wrong in a way that still produces plausible numbers.
 *
 * GATE: `make gdn_prep_test` against a double reference, plus conv-state carry, at Qwen4's real sizes
 * (16 k-heads x 128, 32 v-heads x 128, conv 4 over 8192).
 */
#include "wubu_gdn_prep.h"

#include <math.h>
#include <string.h>

static inline float gp_silu(float v) { return v / (1.0f + expf(-v)); }

int wubu_gdn_prep(const float *qkvz, const float *conv_w, float *conv_state,
                  float *q_out, float *k_out, float *v_out, float *z_out,
                  int key_dim, int value_dim, int d_conv, int n_k_head, int d_k, float eps)
{
    if (!qkvz || !conv_w || !conv_state || !q_out || !k_out || !v_out) return 0;
    if (key_dim <= 0 || value_dim <= 0 || d_conv < 1 || n_k_head <= 0 || d_k <= 0) return 0;
    if (key_dim != n_k_head * d_k) return 0;

    const int conv_dim = 2 * key_dim + value_dim;
    const int ns = d_conv - 1;

    /* 1. depthwise causal conv over the qkv slice, then silu. Same window logic as any causal conv: the carried
     *    (d_conv-1) columns are the oldest inputs. */
    for (int c = 0; c < conv_dim; ++c) {
        float acc = 0.0f;
        /* ssm_conv1d is ne0 = d_conv, ne1 = conv_dim (measured: [4, 8192]), so the weight for (channel c, tap t) is at
         * t + d_conv*c -- NOT t*conv_dim + c. The old index read a different channel's tap, which is why v_pre came back
         * 35% off the reference while q/k still had unit norm (L2 normalisation hides a wrong direction). */
        for (int t = 0; t < ns; ++t) acc += conv_w[(size_t) c * d_conv + t] * conv_state[(size_t) t * conv_dim + c];
        acc += conv_w[(size_t) c * d_conv + ns] * qkvz[c];
        const float y = gp_silu(acc);
        if (c < key_dim) q_out[c] = y;
        else if (c < 2 * key_dim) k_out[c - key_dim] = y;
        else v_out[c - 2 * key_dim] = y;
    }
    /* 2. shift the conv state: drop oldest, append this token's qkv */
    for (int t = 0; t + 1 < ns; ++t)
        memcpy(conv_state + (size_t) t * conv_dim, conv_state + (size_t) (t + 1) * conv_dim,
               (size_t) conv_dim * sizeof(float));
    if (ns > 0) memcpy(conv_state + (size_t) (ns - 1) * conv_dim, qkvz, (size_t) conv_dim * sizeof(float));

    /* 3. L2-normalise q and k per k-head. DeltaNet's delta rule is scale-sensitive: an unnormalised q or k makes the
     *    correction term depend on magnitude instead of direction, which is the whole point of the norm. */
    for (int h = 0; h < n_k_head; ++h) {
        float *qh = q_out + (size_t) h * d_k;
        float *kh = k_out + (size_t) h * d_k;
        double nq = 0.0, nk = 0.0;
        for (int i = 0; i < d_k; ++i) { nq += (double) qh[i] * qh[i]; nk += (double) kh[i] * kh[i]; }
        const float iq = 1.0f / sqrtf((float) nq + eps);
        const float ik = 1.0f / sqrtf((float) nk + eps);
        for (int i = 0; i < d_k; ++i) { qh[i] *= iq; kh[i] *= ik; }
    }

    if (z_out) memcpy(z_out, qkvz + conv_dim, (size_t) value_dim * sizeof(float));
    return 1;
}

int wubu_gdn_prep_ref(const float *qkvz, const float *conv_w, float *conv_state,
                      float *q_out, float *k_out, float *v_out, float *z_out,
                      int key_dim, int value_dim, int d_conv, int n_k_head, int d_k, float eps)
{
    if (!qkvz || !conv_w || !conv_state || !q_out || !k_out || !v_out) return 0;
    const int conv_dim = 2 * key_dim + value_dim;
    const int ns = d_conv - 1;
    for (int c = 0; c < conv_dim; ++c) {
        double acc = 0.0;
        for (int t = 0; t < ns; ++t)
            acc += (double) conv_w[(size_t) c * d_conv + t] * (double) conv_state[(size_t) t * conv_dim + c];
        acc += (double) conv_w[(size_t) c * d_conv + ns] * (double) qkvz[c];
        const float y = (float) (acc / (1.0 + exp(-acc)));
        if (c < key_dim) q_out[c] = y;
        else if (c < 2 * key_dim) k_out[c - key_dim] = y;
        else v_out[c - 2 * key_dim] = y;
    }
    for (int t = 0; t + 1 < ns; ++t)
        for (int c = 0; c < conv_dim; ++c)
            conv_state[(size_t) t * conv_dim + c] = conv_state[(size_t) (t + 1) * conv_dim + c];
    if (ns > 0)
        for (int c = 0; c < conv_dim; ++c) conv_state[(size_t) (ns - 1) * conv_dim + c] = qkvz[c];
    for (int h = 0; h < n_k_head; ++h) {
        float *qh = q_out + (size_t) h * d_k;
        float *kh = k_out + (size_t) h * d_k;
        double nq = 0.0, nk = 0.0;
        for (int i = 0; i < d_k; ++i) { nq += (double) qh[i] * qh[i]; nk += (double) kh[i] * kh[i]; }
        const double iq = 1.0 / sqrt(nq + (double) eps), ik = 1.0 / sqrt(nk + (double) eps);
        for (int i = 0; i < d_k; ++i) { qh[i] = (float) ((double) qh[i] * iq); kh[i] = (float) ((double) kh[i] * ik); }
    }
    if (z_out) memcpy(z_out, qkvz + conv_dim, (size_t) value_dim * sizeof(float));
    return 1;
}
