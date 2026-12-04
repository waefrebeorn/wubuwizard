/* wubu_gdn.c -- Gated DeltaNet step (Qwen4's 30 recurrent layers).
 *
 * THE MODEL IS NOT MAMBA. Qwen4's `ssm.*` keys are Gated DeltaNet's, and the tensors prove it:
 *   attn_qkv_gate [2048, 12288]   q,k,v,z fused   (2*2048 + 2*4096)
 *   ssm_beta_alpha [2048, 64]     beta and alpha, 2 * 32 v-heads
 *   ssm_a [32], ssm_dt.bias [32], ssm_norm [128], ssm_out [4096, 2048]
 *   no ssm_in.  16 k-heads x 128, 32 v-heads x 128.
 *
 * PIPELINE, from llama.cpp src/models/qwen3next.cpp (the qwen3next family):
 *   beta  = sigmoid(b)                      b = first half of beta_alpha projection
 *   alpha = a  + ssm_dt.bias                a = second half
 *   g     = ssm_a * softplus(alpha + dt_bias)   ssm_a is stored as -exp(A_log) <= 0, so exp(g) is a decay in (0,1]
 *   conv over 8192 channels (q,k,v) then silu; L2-normalise q and k
 *   output gated by sigmoid(z)              NOT silu -- this is DeltaNet's gate, not Mamba's
 *
 * THE RECURRENCE (delta rule, per v-head, k-head = h / (n_v/n_k)):
 *   S  <- S * exp(g)                         decay the whole state
 *   kv  = S^T k                              (over head_k_dim)
 *   d   = beta * (v - kv)                    the "delta": what v has that S does not
 *   S  <- S + d (x) k                        write the delta in
 *   y   = S^T q
 * The delta term is what makes this DeltaNet and not attention: the state is corrected toward v rather than accumulated.
 *
 * GATE: `make gdn_test` -- float path vs a double-precision reference, plus carry across calls, at Qwen4's real shape
 * (32 v-heads, 16 k-heads, 128 x 128 state).
 */
#include "wubu_gdn.h"

#include <math.h>
#include <stddef.h>

static inline float gd_sigmoid(float v) { return 1.0f / (1.0f + expf(-v)); }
static inline double gd_softplus(double v)
{
    if (v > 20.0) return v;
    if (v < -20.0) return exp(v);
    return log1p(exp(v));
}

int wubu_gdn_step(const float *q, const float *k, const float *v, const float *z,
                  const float *beta_raw, const float *alpha_raw,
                  const float *A_log, const float *dt_bias,
                  float *state, float *y, float *out,
                  int n_v_head, int n_k_head, int d_k, int d_v, float qscale)
{
    if (!q || !k || !v || !beta_raw || !alpha_raw || !A_log || !dt_bias || !state || !y || !out) return 0;
    if (n_v_head <= 0 || n_k_head <= 0 || d_k <= 0 || d_v <= 0) return 0;
    if (n_v_head % n_k_head != 0) return 0;          /* v-heads must divide evenly into k-heads */
    const int ratio = n_v_head / n_k_head;

    for (int h = 0; h < n_v_head; ++h) {
        /* the k-head this v-head reads: h % n_k_head, NOT h / ratio. ggml_compute_forward_gated_delta_net_one_chunk
         * does `ik1 = iv1 % nek1`, so v-heads 0..15 read k-heads 0..15 and 16..31 repeat them; h/ratio would pair
         * v-head 0 and 1 onto k-head 0, which correlated 0.969 and 47% too large against the reference output. */
        const int kh = h % n_k_head;
        const float *qh = q + (size_t) kh * d_k;
        const float *kk = k + (size_t) kh * d_k;
        const float *vh = v + (size_t) h * d_v;
        float *S = state + (size_t) h * d_v * d_k;   /* S[v_dim][k_dim] */

        const float beta = gd_sigmoid(beta_raw[h]);
        /* ssm_a holds -exp(A_log) ALREADY (llama.cpp qwen4exp.cpp: "gate = alpha_softplus * ssm_a  // -A_log.exp() * softplus"),
         * so the decay exponent is ssm_a * softplus(alpha + dt_bias). Exponentiating it again turned -126 into 1e-55, giving a
         * state that never decays. */
        const double g = (double) A_log[h] * gd_softplus((double) alpha_raw[h] + (double) dt_bias[h]);
        const float decay = (float) exp(g);

        /* 1. decay the state: S <- S * exp(g) */
        for (size_t i = 0; i < (size_t) d_v * d_k; ++i) S[i] *= decay;

        /* 2. kv = S^T k, 3. delta = beta * (v - kv), 4. S += delta (x) k */
        float *delta = y + (size_t) h * d_v;         /* reuse this head's y slice as the delta scratch */
        for (int j = 0; j < d_v; ++j) {
            float acc = 0.0f;
            const float *Sr = S + (size_t) j * d_k;
            for (int i = 0; i < d_k; ++i) acc += Sr[i] * kk[i];
            delta[j] = beta * (vh[j] - acc);
        }
        for (int j = 0; j < d_v; ++j) {
            float *Sr = S + (size_t) j * d_k;
            const float dj = delta[j];
            for (int i = 0; i < d_k; ++i) Sr[i] += dj * kk[i];
        }

        /* 5. y = S^T q  (scaled), then the sigmoid(z) output gate */
        for (int j = 0; j < d_v; ++j) {
            const float *Sr = S + (size_t) j * d_k;
            float acc = 0.0f;
            for (int i = 0; i < d_k; ++i) acc += Sr[i] * qh[i];
            y[(size_t) h * d_v + j] = acc * qscale;
            out[(size_t) h * d_v + j] = z ? y[(size_t) h * d_v + j] * gd_sigmoid(z[(size_t) h * d_v + j])
                                          : y[(size_t) h * d_v + j];
        }
    }
    return 1;
}

int wubu_gdn_step_ref(const float *q, const float *k, const float *v, const float *z,
                      const float *beta_raw, const float *alpha_raw,
                      const float *A_log, const float *dt_bias,
                      float *state, float *y, float *out,
                      int n_v_head, int n_k_head, int d_k, int d_v, float qscale)
{
    if (!q || !k || !v || !beta_raw || !alpha_raw || !A_log || !dt_bias || !state || !y || !out) return 0;
    const int ratio = n_v_head / n_k_head;
    for (int h = 0; h < n_v_head; ++h) {
        const int kh = h % n_k_head;
        const float *qh = q + (size_t) kh * d_k;
        const float *kk = k + (size_t) kh * d_k;
        const float *vh = v + (size_t) h * d_v;
        float *S = state + (size_t) h * d_v * d_k;
        const double beta = 1.0 / (1.0 + exp(-(double) beta_raw[h]));
        /* ssm_a holds -exp(A_log) ALREADY (llama.cpp qwen4exp.cpp: "gate = alpha_softplus * ssm_a  // -A_log.exp() * softplus"),
         * so the decay exponent is ssm_a * softplus(alpha + dt_bias). Exponentiating it again turned -126 into 1e-55, giving a
         * state that never decays. */
        const double g = (double) A_log[h] * gd_softplus((double) alpha_raw[h] + (double) dt_bias[h]);
        const double decay = exp(g);
        for (size_t i = 0; i < (size_t) d_v * d_k; ++i) S[i] = (float) ((double) S[i] * decay);
        float *delta = y + (size_t) h * d_v;
        for (int j = 0; j < d_v; ++j) {
            double acc = 0.0;
            const float *Sr = S + (size_t) j * d_k;
            for (int i = 0; i < d_k; ++i) acc += (double) Sr[i] * (double) kk[i];
            delta[j] = (float) (beta * ((double) vh[j] - acc));
        }
        for (int j = 0; j < d_v; ++j) {
            float *Sr = S + (size_t) j * d_k;
            for (int i = 0; i < d_k; ++i) Sr[i] = (float) ((double) Sr[i] + (double) delta[j] * (double) kk[i]);
        }
        for (int j = 0; j < d_v; ++j) {
            const float *Sr = S + (size_t) j * d_k;
            double acc = 0.0;
            for (int i = 0; i < d_k; ++i) acc += (double) Sr[i] * (double) qh[i];
            y[(size_t) h * d_v + j] = (float) (acc * (double) qscale);
            out[(size_t) h * d_v + j] = z ? (float) ((double) y[(size_t) h * d_v + j] /
                                                     (1.0 + exp(-(double) z[(size_t) h * d_v + j])))
                                          : y[(size_t) h * d_v + j];
        }
    }
    return 1;
}
