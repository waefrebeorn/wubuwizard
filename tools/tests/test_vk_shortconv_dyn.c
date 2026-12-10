/* test_vk_shortconv_dyn: GPU dynamic shortconv vs in2_shortconv_dynamic semantics. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubu_vk_lane.h"
static void ref_dyn(const float *x, int n_tok, int channels, const float *stat,
                    const float *dyn_proj, const float *dyn_input, int hidden, int n_head, int k, float *out)
{
    const int hd = channels / n_head;
    const float scale = 1.0f / sqrtf((float) (2 * k + 1));
    float *dw = malloc(sizeof(float) * (size_t) n_tok * n_head * k);
    for (int t = 0; t < n_tok; ++t)
        for (int o = 0; o < n_head * k; ++o) {
            double acc = 0.0;
            for (int i = 0; i < hidden; ++i) acc += (double) dyn_proj[(size_t) o * hidden + i] * dyn_input[(size_t) t * hidden + i];
            dw[(size_t) t * n_head * k + o] = (float) acc;
        }
    for (int t = 0; t < n_tok; ++t)
        for (int h = 0; h < n_head; ++h)
            for (int d = 0; d < hd; ++d) {
                const int c = h * hd + d;
                float acc = 0.0f;
                for (int j = 0; j < k; ++j) {
                    const int src = t - (k - 1 - j);
                    if (src < 0) continue;
                    const float tap = stat[(size_t) c * k + j] + dw[((size_t) t * n_head + h) * k + (k - 1 - j)];
                    acc += tap * x[(size_t) src * channels + c];
                }
                const float res = x[(size_t) t * channels + c];
                out[(size_t) t * channels + c] = (acc + res) * scale;
            }
    free(dw);
}
static int run_case(int n_tok, int channels, int hidden, int n_head, int k, unsigned seed)
{
    float *x = malloc(sizeof(float) * (size_t) n_tok * channels), *stat = malloc(sizeof(float) * (size_t) channels * k);
    float *dproj = malloc(sizeof(float) * (size_t) n_head * k * hidden), *din = malloc(sizeof(float) * (size_t) n_tok * hidden);
    float *ref = malloc(sizeof(float) * (size_t) n_tok * channels), *got = malloc(sizeof(float) * (size_t) n_tok * channels);
    srand(seed);
    for (size_t i = 0; i < (size_t) n_tok * channels; ++i) x[i] = (rand() / (float) RAND_MAX - 0.5f) * 4.0f;
    for (size_t i = 0; i < (size_t) channels * k; ++i) stat[i] = (rand() / (float) RAND_MAX - 0.5f) * 2.0f;
    for (size_t i = 0; i < (size_t) n_head * k * hidden; ++i) dproj[i] = (rand() / (float) RAND_MAX - 0.5f) * 0.05f;
    for (size_t i = 0; i < (size_t) n_tok * hidden; ++i) din[i] = (rand() / (float) RAND_MAX - 0.5f) * 4.0f;
    ref_dyn(x, n_tok, channels, stat, dproj, din, hidden, n_head, k, ref);
    const int rc = wubu_vk_shortconv_dyn(x, n_tok, channels, stat, dproj, din, hidden, n_head, k, got);
    if (rc != 1) { printf("FAIL nt=%d ch=%d hid=%d nh=%d k=%d: gpu declined\n", n_tok, channels, hidden, n_head, k); return 1; }
    double se = 0.0, sr = 0.0, mx = 0.0;
    for (size_t i = 0; i < (size_t) n_tok * channels; ++i) {
        double d = (double) got[i] - ref[i];
        if (!isfinite(got[i])) { printf("FAIL nonfinite at %zu\n", i); return 1; }
        se += d * d; sr += (double) ref[i] * ref[i]; if (fabs(d) > mx) mx = fabs(d);
    }
    const double relrms = sqrt(se / (sr > 0 ? sr : 1.0));
    const int bad = !(relrms < 1e-4);
    printf("%s nt=%d ch=%d hid=%d nh=%d k=%d relRMS=%.3e maxabs=%.3e\n", bad ? "FAIL" : "PASS", n_tok, channels, hidden, n_head, k, relrms, mx);
    free(x); free(stat); free(dproj); free(din); free(ref); free(got);
    return bad;
}
int main(void)
{
    int fails = 0;
    fails += run_case(1, 2304, 2304, 16, 4, 11);
    fails += run_case(8, 2304, 2304, 16, 4, 22);
    fails += run_case(4, 1024, 512, 8, 4, 33);
    fails += run_case(32, 512, 256, 4, 3, 44);
    fails += run_case(2, 256, 128, 2, 4, 55);
    printf(fails ? "RESULT FAIL %d\n" : "RESULT PASS\n", fails);
    return fails != 0;
}
