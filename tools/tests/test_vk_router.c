/* test_vk_router: GPU router vs in2_router semantics (selection order + weights). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubu_vk_lane.h"
static int ref_router(const float *x, const float *W, const float *bias, int n_expert, int d_model,
                      int top_k, float scale, int *idx, float *w)
{
    float *scores = malloc(sizeof(float) * n_expert), *adj = malloc(sizeof(float) * n_expert);
    for (int e = 0; e < n_expert; ++e) {
        double acc = 0.0;
        const float *row = W + (size_t) e * d_model;
        for (int i = 0; i < d_model; ++i) acc += (double) row[i] * x[i];
        const float s = 1.0f / (1.0f + expf(-(float) acc));
        scores[e] = s; adj[e] = s + (bias ? bias[e] : 0.0f);
    }
    char *taken = calloc(n_expert, 1);
    int nsel = 0;
    for (int k = 0; k < top_k; ++k) {
        int best = -1; float bestv = -1e30f;
        for (int e = 0; e < n_expert; ++e) if (!taken[e] && adj[e] > bestv) { bestv = adj[e]; best = e; }
        if (best < 0) break;
        taken[best] = 1; idx[k] = best; ++nsel;
    }
    for (int k = nsel; k < top_k; ++k) idx[k] = k % n_expert;
    double sum = 0.0;
    for (int k = 0; k < top_k; ++k) sum += scores[idx[k]];
    const float inv = (float) (1.0 / (sum + 1e-20));
    for (int k = 0; k < top_k; ++k) w[k] = scores[idx[k]] * inv * scale;
    free(scores); free(adj); free(taken);
    return top_k;
}
static int run_case(int n_expert, int d_model, int top_k, float scale, int use_bias, unsigned seed)
{
    float *x = malloc(sizeof(float) * d_model), *W = malloc(sizeof(float) * (size_t) n_expert * d_model);
    float *bias = malloc(sizeof(float) * n_expert);
    int *ridx = malloc(sizeof(int) * top_k), *gidx = malloc(sizeof(int) * top_k);
    float *rw = malloc(sizeof(float) * top_k), *gw = malloc(sizeof(float) * top_k);
    srand(seed);
    for (int i = 0; i < d_model; ++i) x[i] = (rand() / (float) RAND_MAX - 0.5f) * 4.0f;
    for (size_t i = 0; i < (size_t) n_expert * d_model; ++i) W[i] = (rand() / (float) RAND_MAX - 0.5f) * 0.1f;
    for (int i = 0; i < n_expert; ++i) bias[i] = (rand() / (float) RAND_MAX - 0.5f) * 0.2f;
    ref_router(x, W, use_bias ? bias : NULL, n_expert, d_model, top_k, scale, ridx, rw);
    const int rc = wubu_vk_router(x, W, use_bias ? bias : NULL, n_expert, d_model, top_k, scale, gidx, gw);
    if (rc != 1) { printf("FAIL ne=%d d=%d k=%d: gpu declined\n", n_expert, d_model, top_k); return 1; }
    int idx_bad = 0;
    for (int k = 0; k < top_k; ++k) if (gidx[k] != ridx[k]) ++idx_bad;
    double se = 0.0, sr = 0.0;
    for (int k = 0; k < top_k; ++k) { double d = (double) gw[k] - rw[k]; se += d * d; sr += (double) rw[k] * rw[k]; }
    const double relrms = sqrt(se / (sr > 0 ? sr : 1.0));
    const int bad = idx_bad != 0 || !(relrms < 1e-4);
    printf("%s ne=%d d=%d k=%d scale=%g bias=%d idx_mismatch=%d relRMS=%.3e\n",
           bad ? "FAIL" : "PASS", n_expert, d_model, top_k, scale, use_bias, idx_bad, relrms);
    free(x); free(W); free(bias); free(ridx); free(gidx); free(rw); free(gw);
    return bad;
}
int main(void)
{
    int fails = 0;
    fails += run_case(256, 2304, 8, 8.0f, 1, 11);
    fails += run_case(256, 2304, 8, 8.0f, 0, 22);
    fails += run_case(128, 2048, 8, 1.0f, 1, 33);
    fails += run_case(256, 512, 4, 8.0f, 1, 44);
    fails += run_case(256, 2304, 16, 8.0f, 1, 55);
    printf(fails ? "RESULT FAIL %d\n" : "RESULT PASS\n", fails);
    return fails != 0;
}
