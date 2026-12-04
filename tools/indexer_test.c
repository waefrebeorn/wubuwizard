/* Gate for src/wubu_indexer.c against double-precision references. */
#include "wubu_indexer.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float fr(void) { return (float) ((rand() / (double) RAND_MAX) * 2.0 - 1.0); }

int main(void)
{
    srand(7);
    int fails = 0, total = 0;
    struct { int T, H, D, N; const char *label; } cs[] = {
        {  8, 4, 128, 512, "Qwen4 indexer 4x128 vs 512 pooled" },
        {  1, 4, 128, 2048, "Qwen4 top_k 2048" },
        { 16, 2,  16,  64, "small" },
        {  4, 8,  32,  33, "odd count" },
    };
    for (size_t c = 0; c < sizeof(cs) / sizeof(cs[0]); ++c) {
        const int T = cs[c].T, H = cs[c].H, D = cs[c].D, N = cs[c].N;
        float *q = malloc((size_t) T * H * D * 4), *k = malloc((size_t) N * H * D * 4);
        float *qw = malloc((size_t) T * H * 4), *o1 = malloc((size_t) T * N * 4), *o2 = malloc((size_t) T * N * 4);
        for (size_t i = 0; i < (size_t) T * H * D; ++i) q[i] = fr();
        for (size_t i = 0; i < (size_t) N * H * D; ++i) k[i] = fr();
        for (size_t i = 0; i < (size_t) T * H; ++i) qw[i] = fr();
        wubu_indexer_scores(q, qw, k, o1, T, H, D, N);
        wubu_indexer_scores_ref(q, qw, k, o2, T, H, D, N);
        double scale = 0.0;
        for (size_t i = 0; i < (size_t) T * N; ++i) if (fabs(o2[i]) > scale) scale = fabs(o2[i]);
        if (scale <= 0) scale = 1.0;
        double worst = 0.0;
        int nneg = 0;
        for (size_t i = 0; i < (size_t) T * N; ++i) {
            double d = fabs(o1[i] - o2[i]) / scale;
            if (d > worst) worst = d;
            if (o1[i] < 0.0f) ++nneg;
        }
        /* Negative scores are legitimate: ReLU is applied per head BEFORE the weight, and w[t][h] is a learned scalar
         * that may be negative, so the head-sum can go below zero. Asserting non-negativity here would have been a
         * test bug wearing a correctness badge -- report the count, fail only on the reference difference. */
        const int bad = (worst > 1e-5);
        printf("scores T=%-2d H=%d D=%-3d N=%-4d rel=%.3e neg=%d  %s   %s\n",
               T, H, D, N, worst, nneg, bad ? "FAIL" : "PASS", cs[c].label);
        if (bad) ++fails;
        ++total;
        free(q); free(k); free(qw); free(o1); free(o2);
    }
    /* pooling: non-overlapping and overlapping, checked against a direct average */
    struct { int n, W, win, stride; } ps[] = { {16, 4, 4, 4}, {16, 4, 4, 2}, {10, 3, 4, 4}, {8, 2, 8, 8} };
    for (size_t c = 0; c < sizeof(ps) / sizeof(ps[0]); ++c) {
        const int n = ps[c].n, W = ps[c].W, win = ps[c].win, stride = ps[c].stride;
        float *keys = malloc((size_t) n * W * 4);
        for (size_t i = 0; i < (size_t) n * W; ++i) keys[i] = fr();
        const int mmax = n / stride + 1;
        float *pool = malloc((size_t) mmax * W * 4);
        const int m = wubu_indexer_pool(keys, n, W, win, stride, pool);
        int bad = 0;
        for (int e = 0; e < m && !bad; ++e)
            for (int i = 0; i < W && !bad; ++i) {
                double acc = 0.0;
                for (int j = 0; j < win; ++j) acc += (double) keys[(size_t) (e * stride + j) * W + i];
                acc /= (double) win;
                if (fabs(acc - (double) pool[(size_t) e * W + i]) > 1e-6) bad = 1;
            }
        printf("pool   n=%-3d W=%d win=%d stride=%d -> %d entries  %s\n", n, W, win, stride, m, bad ? "FAIL" : "PASS");
        if (bad) ++fails;
        ++total;
        free(keys); free(pool);
    }
    printf("%s (%d/%d checks)\n", fails ? "INDEXER GATE FAILED" : "INDEXER GATE PASSED", fails, total);
    return fails ? 1 : 0;
}
