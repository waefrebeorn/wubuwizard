/* wubu_moe.c -- Qwen4's MoE routing: softmax over 256 experts, top-8, normalised, plus the shared expert's gate.
 *
 * FROM llama.cpp src/models/qwen3next.cpp build_moe_ffn call:
 *     n_expert 256, n_expert_used 8, LLM_FFN_SILU, norm_w = TRUE,
 *     gating = SOFTMAX, and Qwen4 stores ffn_gate_exps / ffn_up_exps separately (no fused gate_up).
 * The shared expert is a plain silu FFN whose output is scaled by sigmoid(dot(ffn_gate_inp_shexp, x)) -- a per-token
 * SCALAR gate, not a per-channel one. Getting that shape wrong (per-channel instead of per-token) still runs.
 *
 * The selection itself is NOT reimplemented here: it calls wubu_topk, already gated against brute force at n=200000 with
 * dense ties. One owner per concern -- a second top-k in this tree would be a copy waiting to diverge.
 *
 * GATE: `make moe_test` -- probabilities and weights vs a double reference, plus the properties that actually matter:
 * weights sum to 1, indices are the true argmax set, ties resolve to the lower index.
 */
#include "wubu_moe.h"
#include "wubu_topk.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

int wubu_moe_route(const float *logits, int n_expert, int n_use, int *out_idx, float *out_w, float *scratch)
{
    if (!logits || !out_idx || !out_w || !scratch) return 0;
    if (n_expert <= 0 || n_use <= 0) return 0;
    if (n_use > n_expert) n_use = n_expert;

    /* softmax over ALL experts first (the gating function is softmax, not top-k-of-logits), numerically stable */
    float mx = logits[0];
    for (int i = 1; i < n_expert; ++i) if (logits[i] > mx) mx = logits[i];
    double sum = 0.0;
    for (int i = 0; i < n_expert; ++i) { scratch[i] = expf(logits[i] - mx); sum += (double) scratch[i]; }
    if (sum <= 0.0) return 0;
    const float inv = (float) (1.0 / sum);
    for (int i = 0; i < n_expert; ++i) scratch[i] *= inv;

    /* top n_use by probability, ties to the lower index -- delegated to the gated top-k */
    const int got = wubu_topk(scratch, n_expert, n_use, out_idx, out_w);
    if (got != n_use) return 0;

    /* norm_w: renormalise the selected weights so they sum to 1 over the chosen experts */
    double ws = 0.0;
    for (int i = 0; i < n_use; ++i) ws += (double) out_w[i];
    if (ws <= 0.0) return 0;
    const float winv = (float) (1.0 / ws);
    for (int i = 0; i < n_use; ++i) out_w[i] *= winv;
    return 1;
}

int wubu_moe_route_ref(const float *logits, int n_expert, int n_use, int *out_idx, float *out_w)
{
    if (!logits || !out_idx || !out_w) return 0;
    if (n_use > n_expert) n_use = n_expert;
    double mx = logits[0];
    for (int i = 1; i < n_expert; ++i) if ((double) logits[i] > mx) mx = logits[i];
    double *p = (double *) malloc((size_t) n_expert * sizeof(double));
    if (!p) return 0;
    double sum = 0.0;
    for (int i = 0; i < n_expert; ++i) { p[i] = exp((double) logits[i] - mx); sum += p[i]; }
    char *used = (char *) calloc((size_t) n_expert, 1);
    if (!used) { free(p); return 0; }
    double ws = 0.0;
    for (int s = 0; s < n_use; ++s) {
        int best = -1;
        for (int i = 0; i < n_expert; ++i) {
            if (used[i]) continue;
            if (best < 0 || p[i] > p[best] || (p[i] == p[best] && i < best)) best = i;
        }
        used[best] = 1;
        out_idx[s] = best;
        ws += p[best];
    }
    for (int s = 0; s < n_use; ++s) out_w[s] = (float) (p[out_idx[s]] / ws);
    free(p); free(used);
    return 1;
}

/* The shared expert's gate: sigmoid(w . x), one scalar for the whole token -- not per channel. */
float wubu_moe_shexp_gate(const float *w, const float *x, int n_embd)
{
    double acc = 0.0;
    for (int i = 0; i < n_embd; ++i) acc += (double) w[i] * (double) x[i];
    return (float) (1.0 / (1.0 + exp(-acc)));
}
