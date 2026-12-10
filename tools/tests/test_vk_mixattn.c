/* test_vk_mixattn: GPU mix attention (with GPU rmsnorm staging) vs in2_mix core semantics. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubu_vk_lane.h"
static void ref_mix(const float *streams, const float *queries, int n, int nq, int d, float eps, float *out)
{
    float *nr = malloc(sizeof(float) * (size_t) n * d), *al = malloc(sizeof(float) * n);
    for (int i = 0; i < n; ++i) {
        double ss = 0.0;
        for (int j = 0; j < d; ++j) ss += (double) streams[(size_t) i * d + j] * streams[(size_t) i * d + j];
        const float sc = 1.0f / sqrtf((float) (ss / d) + eps);
        for (int j = 0; j < d; ++j) nr[(size_t) i * d + j] = streams[(size_t) i * d + j] * sc;
    }
    const float inv = 1.0f / sqrtf((float) d);
    for (int qi = 0; qi < nq; ++qi) {
        float mx = -1e30f;
        for (int i = 0; i < n; ++i) {
            double acc = 0.0;
            for (int j = 0; j < d; ++j) acc += (double) queries[(size_t) qi * d + j] * nr[(size_t) i * d + j];
            al[i] = (float) acc * inv;
            if (al[i] > mx) mx = al[i];
        }
        double sum = 0.0;
        for (int i = 0; i < n; ++i) { al[i] = expf(al[i] - mx); sum += al[i]; }
        for (int j = 0; j < d; ++j) {
            double acc = 0.0;
            for (int i = 0; i < n; ++i) acc += (double) al[i] * nr[(size_t) i * d + j];
            out[(size_t) qi * d + j] = (float) (acc / sum);
        }
    }
    free(nr); free(al);
}
static int run_case(int n, int nq, int d, float eps, unsigned seed)
{
    float *streams = malloc(sizeof(float) * (size_t) n * d), *queries = malloc(sizeof(float) * (size_t) nq * d);
    float *nr = malloc(sizeof(float) * (size_t) n * d);
    float *ref = malloc(sizeof(float) * (size_t) nq * d), *got = malloc(sizeof(float) * (size_t) nq * d);
    srand(seed);
    for (size_t i = 0; i < (size_t) n * d; ++i) streams[i] = (rand() / (float) RAND_MAX - 0.5f) * 4.0f;
    for (size_t i = 0; i < (size_t) nq * d; ++i) queries[i] = (rand() / (float) RAND_MAX - 0.5f) * 4.0f;
    ref_mix(streams, queries, n, nq, d, eps, ref);
    if (wubu_vk_rmsnorm(streams, NULL, d, eps, nr, n) != 1) { printf("FAIL rmsnorm stage\n"); return 1; }
    const int rc = wubu_vk_mixattn(nr, queries, n, nq, d, got);
    if (rc != 1) { printf("FAIL n=%d nq=%d d=%d: declined\n", n, nq, d); return 1; }
    double se = 0.0, sr = 0.0, mx = 0.0;
    for (size_t i = 0; i < (size_t) nq * d; ++i) {
        double dd = (double) got[i] - ref[i];
        if (!isfinite(got[i])) { printf("FAIL nonfinite\n"); return 1; }
        se += dd * dd; sr += (double) ref[i] * ref[i]; if (fabs(dd) > mx) mx = fabs(dd);
    }
    const double relrms = sqrt(se / (sr > 0 ? sr : 1.0));
    const int bad = !(relrms < 1e-4);
    printf("%s n=%d nq=%d d=%d relRMS=%.3e maxabs=%.3e\n", bad ? "FAIL" : "PASS", n, nq, d, relrms, mx);
    free(streams); free(queries); free(nr); free(ref); free(got);
    return bad;
}
int main(void)
{
    int fails = 0;
    fails += run_case(5, 1, 2304, 1e-5f, 11);
    fails += run_case(2, 4, 2304, 1e-5f, 22);
    fails += run_case(8, 1, 512, 1e-6f, 33);
    fails += run_case(3, 2, 128, 1e-5f, 44);
    printf(fails ? "RESULT FAIL %d\n" : "RESULT PASS\n", fails);
    return fails != 0;
}
