/* test_vk_shortconv_ring: GPU ring shortconv vs in2_shortconv semantics over ring rows. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubu_vk_lane.h"
static int run_case(int cap, int gp, int channels, int k, unsigned seed)
{
    /* ring holds raw rows for positions [gp-cap+1 .. gp] (older slots stale); ref reads taps from there */
    float *ring = malloc(sizeof(float) * (size_t) cap * channels), *w = malloc(sizeof(float) * (size_t) channels * k);
    float *ref = malloc(sizeof(float) * channels), *got = malloc(sizeof(float) * channels);
    srand(seed);
    for (size_t i = 0; i < (size_t) cap * channels; ++i) ring[i] = (rand() / (float) RAND_MAX - 0.5f) * 4.0f;
    for (size_t i = 0; i < (size_t) channels * k; ++i) w[i] = (rand() / (float) RAND_MAX - 0.5f) * 2.0f;
    const float scale = 1.0f / sqrtf((float) (k + 1));
    for (int c = 0; c < channels; ++c) {
        float acc = 0.0f;
        for (int tap = 0; tap < k; ++tap) {
            const int src = gp - (k - 1 - tap);
            if (src < 0) continue;
            acc += w[(size_t) c * k + tap] * ring[(size_t) (src % cap) * channels + c];
        }
        ref[c] = (acc + ring[(size_t) (gp % cap) * channels + c]) * scale;
    }
    const int rc = wubu_vk_shortconv_ring(ring, cap, gp, channels, w, k, got);
    if (rc != 1) { printf("FAIL cap=%d gp=%d ch=%d: declined\n", cap, gp, channels); return 1; }
    double se = 0.0, sr = 0.0, mx = 0.0;
    for (int i = 0; i < channels; ++i) {
        double d = (double) got[i] - ref[i];
        if (!isfinite(got[i])) { printf("FAIL nonfinite\n"); return 1; }
        se += d * d; sr += (double) ref[i] * ref[i]; if (fabs(d) > mx) mx = fabs(d);
    }
    const double relrms = sqrt(se / (sr > 0 ? sr : 1.0));
    const int bad = !(relrms < 1e-4);
    printf("%s cap=%d gp=%d ch=%d k=%d relRMS=%.3e maxabs=%.3e\n", bad ? "FAIL" : "PASS", cap, gp, channels, k, relrms, mx);
    free(ring); free(w); free(ref); free(got);
    return bad;
}
int main(void)
{
    int fails = 0;
    fails += run_case(8, 3, 256, 4, 11);
    fails += run_case(8, 10, 512, 4, 22);
    fails += run_case(1024, 2500, 2048, 4, 33);
    fails += run_case(16, 0, 128, 4, 44);
    fails += run_case(4, 100, 2304, 4, 55);
    printf(fails ? "RESULT FAIL %d\n" : "RESULT PASS\n", fails);
    return fails != 0;
}
