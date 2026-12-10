/* test_vk_shortconv: GPU shortconv vs in2_shortconv semantics. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubu_vk_lane.h"
static void ref_shortconv(const float *x, int n_tok, int channels, const float *w, int k, float *out)
{
    const float scale = 1.0f / sqrtf((float) (k + 1));
    for (int t = 0; t < n_tok; ++t) {
        for (int c = 0; c < channels; ++c) {
            float acc = 0.0f;
            for (int tap = 0; tap < k; ++tap) {
                const int src = t - (k - 1 - tap);
                if (src < 0) continue;
                acc += w[(size_t) c * k + tap] * x[(size_t) src * channels + c];
            }
            const float res = x[(size_t) t * channels + c];
            out[(size_t) t * channels + c] = (acc + res) * scale;
        }
    }
}
static int run_case(int n_tok, int channels, int k, unsigned seed)
{
    float *x = malloc(sizeof(float) * (size_t) n_tok * channels), *w = malloc(sizeof(float) * (size_t) channels * k);
    float *ref = malloc(sizeof(float) * (size_t) n_tok * channels), *got = malloc(sizeof(float) * (size_t) n_tok * channels);
    srand(seed);
    for (size_t i = 0; i < (size_t) n_tok * channels; ++i) x[i] = (rand() / (float) RAND_MAX - 0.5f) * 4.0f;
    for (size_t i = 0; i < (size_t) channels * k; ++i) w[i] = (rand() / (float) RAND_MAX - 0.5f) * 2.0f;
    ref_shortconv(x, n_tok, channels, w, k, ref);
    const int rc = wubu_vk_shortconv(x, n_tok, channels, w, k, got);
    if (rc != 1) { printf("FAIL nt=%d ch=%d k=%d: gpu declined\n", n_tok, channels, k); return 1; }
    double se = 0.0, sr = 0.0, mx = 0.0;
    for (size_t i = 0; i < (size_t) n_tok * channels; ++i) {
        double d = (double) got[i] - ref[i];
        if (!isfinite(got[i])) { printf("FAIL nonfinite at %zu\n", i); return 1; }
        se += d * d; sr += (double) ref[i] * ref[i]; if (fabs(d) > mx) mx = fabs(d);
    }
    const double relrms = sqrt(se / (sr > 0 ? sr : 1.0));
    const int bad = !(relrms < 1e-4);
    printf("%s nt=%d ch=%d k=%d relRMS=%.3e maxabs=%.3e\n", bad ? "FAIL" : "PASS", n_tok, channels, k, relrms, mx);
    free(x); free(w); free(ref); free(got);
    return bad;
}
int main(void)
{
    int fails = 0;
    fails += run_case(1, 2304, 4, 11);
    fails += run_case(8, 2304, 4, 22);
    fails += run_case(64, 1152, 4, 33);
    fails += run_case(3, 256, 4, 44);
    fails += run_case(512, 2048, 4, 55);
    fails += run_case(2, 512, 3, 66);
    printf(fails ? "RESULT FAIL %d\n" : "RESULT PASS\n", fails);
    return fails != 0;
}
