#ifndef WUBU_INDEXER_H
#define WUBU_INDEXER_H

#ifdef __cplusplus
extern "C" {
#endif

/* Lightning Indexer scores: I[t][s] = sum_h w[t][h] * ReLU(q[t][h] . k[s][h])   (DeepSeek-V3.2 eq. 1)
 *   q  [T][H][D]   qw [T][H]   k [N][H][D]   out [T][N]
 * ReLU is part of the definition, not an implementation detail. */
int wubu_indexer_scores(const float *q, const float *qw, const float *k, float *out,
                        int T, int H, int D, int N);
int wubu_indexer_scores_ref(const float *q, const float *qw, const float *k, float *out,
                            int T, int H, int D, int N);

/* Average-pool `n` keys of width W into windows of `win` tokens taken every `stride` tokens.
 * stride == win is non-overlapping (Qwen4 4:1); stride < win is overlapping (DeepSeek CSA). Returns entries written. */
int wubu_indexer_pool(const float *keys, int n, int W, int win, int stride, float *pooled);

#ifdef __cplusplus
}
#endif
#endif
