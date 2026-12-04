/* wubu_gqa.c -- grouped-query attention over the indexer-selected spans (Qwen4's 10 attention layers).
 *
 * SHAPES from the real GGUF, not the header's summary:
 *   attn_q.weight        [2048, 8192]   16 heads x 256, PLUS a gate half (2 x 4096) -- like qwen3next's fused q+gate
 *   attn_k / attn_v      [2048, 512]    2 kv heads x 256   (GQA ratio 8)
 *   attn_q_norm / k_norm [256]          RMS per head, shared across heads
 *   attn_output.weight   [4096, 2048]   16 x 256 -> d_model
 *
 * This kernel owns the part that is numerically delicate: softmax over the SELECTED positions, with the GQA head map.
 * Selection is not done here -- wubu_topk + wubu_indexer_scores already pick the spans, and the caller passes the token
 * indices. Keeping selection and attention separate is what makes each testable: a wrong head map and a wrong selection
 * both look like "bad output" from the outside.
 *
 * The span indices are passed explicitly rather than assumed contiguous, because Qwen4's indexer picks POOLED blocks and
 * the tokens inside each selected block are attended in full (compress_ratio 4), so the selected token set is a union of
 * runs, not a range.
 *
 * GATE: `make gqa_test` -- vs a double reference, plus the two properties a softmax layer must satisfy:
 * weights sum to 1, and a single selected position returns that position's value exactly.
 */
#include "wubu_gqa.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>

int wubu_gqa_attend(const float *q, const float *k, const float *v,
                    const int *sel_idx, int n_sel,
                    float *out, float *scratch,
                    int n_head, int n_kv, int d, int dv, int n_kv_pos, float scale)
{
    if (!q || !k || !v || !out) return 0;
    if (n_head <= 0 || n_kv <= 0 || d <= 0 || dv <= 0 || n_kv_pos <= 0) return 0;
    if (n_head % n_kv != 0) return 0;
    const int ratio = n_head / n_kv;
    const int nsel = sel_idx ? n_sel : n_kv_pos;
    if (nsel <= 0) return 0;

    float *logits = scratch;                    /* nsel */
    if (!logits) return 0;

    for (int h = 0; h < n_head; ++h) {
        const int kh = h / ratio;               /* the kv head this query head reads */
        const float *qh = q + (size_t) h * d;

        float mx = -INFINITY;
        for (int s = 0; s < nsel; ++s) {
            const int p = sel_idx ? sel_idx[s] : s;
            if (p < 0 || p >= n_kv_pos) return 0;
            const float *kp = k + ((size_t) p * n_kv + kh) * d;
            float acc = 0.0f;
            for (int i = 0; i < d; ++i) acc += qh[i] * kp[i];
            acc *= scale;
            logits[s] = acc;
            if (acc > mx) mx = acc;
        }
        double sum = 0.0;
        for (int s = 0; s < nsel; ++s) { logits[s] = expf(logits[s] - mx); sum += (double) logits[s]; }
        if (sum <= 0.0) return 0;
        const float inv = (float) (1.0 / sum);
        for (int s = 0; s < nsel; ++s) logits[s] *= inv;

        float *oh = out + (size_t) h * dv;
        for (int j = 0; j < dv; ++j) oh[j] = 0.0f;
        for (int s = 0; s < nsel; ++s) {
            const int p = sel_idx ? sel_idx[s] : s;
            const float w = logits[s];
            const float *vp = v + ((size_t) p * n_kv + kh) * dv;
            for (int j = 0; j < dv; ++j) oh[j] += w * vp[j];
        }
    }
    return 1;
}

int wubu_gqa_attend_ref(const float *q, const float *k, const float *v,
                        const int *sel_idx, int n_sel,
                        float *out, float *scratch,
                        int n_head, int n_kv, int d, int dv, int n_kv_pos, float scale)
{
    const int ratio = n_head / n_kv;
    const int nsel = sel_idx ? n_sel : n_kv_pos;
    double *lg = (double *) malloc((size_t) nsel * sizeof(double));
    if (!lg) return 0;
    for (int h = 0; h < n_head; ++h) {
        const int kh = h / ratio;
        const float *qh = q + (size_t) h * d;
        double mx = -INFINITY;
        for (int s = 0; s < nsel; ++s) {
            const int p = sel_idx ? sel_idx[s] : s;
            const float *kp = k + ((size_t) p * n_kv + kh) * d;
            double acc = 0.0;
            for (int i = 0; i < d; ++i) acc += (double) qh[i] * (double) kp[i];
            acc *= (double) scale;
            lg[s] = acc;
            if (acc > mx) mx = acc;
        }
        double sum = 0.0;
        for (int s = 0; s < nsel; ++s) { lg[s] = exp(lg[s] - mx); sum += lg[s]; }
        float *oh = out + (size_t) h * dv;
        for (int j = 0; j < dv; ++j) oh[j] = 0.0f;
        for (int s = 0; s < nsel; ++s) {
            const int p = sel_idx ? sel_idx[s] : s;
            const double w = lg[s] / sum;
            const float *vp = v + ((size_t) p * n_kv + kh) * dv;
            for (int j = 0; j < dv; ++j) oh[j] = (float) ((double) oh[j] + w * (double) vp[j]);
        }
    }
    free(lg);
    return 1;
}
