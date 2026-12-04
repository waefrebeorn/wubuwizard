/* wubu_indexer.c -- Lightning Indexer scoring and KV pooling (Qwen4 / DeepSeek sparse attention).
 *
 * THE FORMULA, quoted from DeepSeek-V3.2 (arXiv 2512.02556, eq. 1) and not invented here:
 *
 *     I_{t,s} = SUM_{j=1..H^I}  w^I_{t,j} * ReLU( q^I_{t,j} . k^I_s )
 *
 *   H^I  indexer heads            (Qwen4: qwen4exp.attention.indexer.head_count = 4)
 *   d^I  per-head indexer width   (Qwen4: qwen4exp.attention.indexer.key_length = 128)
 *   w    per-query scalar weights derived from the query token
 *   k    derived from the preceding (pooled) token
 * "We choose ReLU as the activation function for throughput consideration" -- so ReLU is not an approximation to be
 * "improved" into softmax here; changing it changes what the model selects.
 *
 * Scores are computed against POOLED keys, not raw tokens: Qwen4 compresses 4:1 on exactly the layers that carry an
 * indexer (`attention.compress_ratios` = 4) and DeepSeek's CSA uses the same default m=4. Pooling is parameterised as
 * (window, stride) so an overlapping pool is expressible instead of hardcoded to non-overlapping.
 *
 * GATE: `make indexer_test` compares both functions against double-precision references over the real Qwen4 shape
 * (4 heads x 128 dims, top_k 2048, pool 4:1) and over tie-heavy inputs.
 */
#include "wubu_indexer.h"

#include <math.h>
#include <stddef.h>
#include <stdlib.h>

int wubu_indexer_scores(const float *q, const float *qw, const float *k, float *out,
                        int T, int H, int D, int N)
{
    if (!q || !qw || !k || !out) return 0;
    if (T <= 0 || H <= 0 || D <= 0 || N <= 0) return 0;

    for (int t = 0; t < T; ++t) {
        const float *qt = q + (size_t) t * H * D;
        const float *wt = qw + (size_t) t * H;
        float *ot = out + (size_t) t * N;
        for (int s = 0; s < N; ++s) {
            const float *ks = k + (size_t) s * H * D;
            float acc = 0.0f;
            for (int h = 0; h < H; ++h) {
                const float *qh = qt + (size_t) h * D;
                const float *kh = ks + (size_t) h * D;
                float d = 0.0f;
                for (int i = 0; i < D; ++i) d += qh[i] * kh[i];
                if (d < 0.0f) d = 0.0f;                 /* ReLU, per head, before the weight */
                acc += wt[h] * d;
            }
            ot[s] = acc;
        }
    }
    return 1;
}

int wubu_indexer_scores_ref(const float *q, const float *qw, const float *k, float *out,
                            int T, int H, int D, int N)
{
    if (!q || !qw || !k || !out) return 0;
    for (int t = 0; t < T; ++t) {
        const float *qt = q + (size_t) t * H * D;
        const float *wt = qw + (size_t) t * H;
        float *ot = out + (size_t) t * N;
        for (int s = 0; s < N; ++s) {
            const float *ks = k + (size_t) s * H * D;
            double acc = 0.0;
            for (int h = 0; h < H; ++h) {
                const float *qh = qt + (size_t) h * D;
                const float *kh = ks + (size_t) h * D;
                double d = 0.0;
                for (int i = 0; i < D; ++i) d += (double) qh[i] * (double) kh[i];
                if (d < 0.0) d = 0.0;
                acc += (double) wt[h] * d;
            }
            ot[s] = (float) acc;
        }
    }
    return 1;
}

/* Pool `n` key vectors of width W into entries of `win` tokens taken every `stride` tokens, averaging each window.
 * stride == win is non-overlapping (Qwen4's 4:1); stride < win is DeepSeek CSA's overlapping pool.
 * Returns the number of pooled entries written (0 on bad arguments). */
int wubu_indexer_pool(const float *keys, int n, int W, int win, int stride, float *pooled)
{
    if (!keys || !pooled || n <= 0 || W <= 0 || win <= 0 || stride <= 0) return 0;
    int m = 0;
    for (int start = 0; start + win <= n; start += stride, ++m) {
        float *dst = pooled + (size_t) m * W;
        for (int i = 0; i < W; ++i) dst[i] = 0.0f;
        for (int j = 0; j < win; ++j) {
            const float *src = keys + (size_t) (start + j) * W;
            for (int i = 0; i < W; ++i) dst[i] += src[i];
        }
        const float inv = 1.0f / (float) win;
        for (int i = 0; i < W; ++i) dst[i] *= inv;
    }
    return m;
}
