/* test_vk_l2clip: GPU L2 clip vs in2_l2_clip semantics. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubu_vk_lane.h"
static void ref_clip(const float *x, const float *scale, int nh, int hd, float thr, int rows, float *out)
{
    memcpy(out, x, sizeof(float) * (size_t) rows * nh * hd);
    for (int r = 0; r < rows; ++r)
        for (int h = 0; h < nh; ++h) {
            float *row = out + ((size_t) r * nh + h) * hd;
            double ss = 0.0;
            for (int i = 0; i < hd; ++i) { if (scale) row[i] *= scale[h * hd + i]; ss += (double) row[i] * row[i]; }
            const float f = (float) (thr / (sqrt(ss) + 1e-6)) < 1.0f ? (float) (thr / (sqrt(ss) + 1e-6)) : 1.0f;
            for (int i = 0; i < hd; ++i) row[i] *= f;
        }
}
static int run_case(int nh, int hd, float thr, int use_scale, int rows, unsigned seed)
{
    float *x = malloc(sizeof(float) * (size_t) rows * nh * hd), *sc = malloc(sizeof(float) * (size_t) nh * hd);
    float *ref = malloc(sizeof(float) * (size_t) rows * nh * hd), *got = malloc(sizeof(float) * (size_t) rows * nh * hd);
    srand(seed);
    for (size_t i = 0; i < (size_t) rows * nh * hd; ++i) x[i] = (rand() / (float) RAND_MAX - 0.5f) * 6.0f;
    for (size_t i = 0; i < (size_t) nh * hd; ++i) sc[i] = 0.5f + rand() / (float) RAND_MAX;
    ref_clip(x, use_scale ? sc : NULL, nh, hd, thr, rows, ref);
    const int rc = wubu_vk_l2clip(x, use_scale ? sc : NULL, nh, hd, thr, rows, got);
    if (rc != 1) { printf("FAIL nh=%d hd=%d scale=%d: declined\n", nh, hd, use_scale); return 1; }
    double se = 0.0, sr = 0.0, mx = 0.0;
    for (size_t i = 0; i < (size_t) rows * nh * hd; ++i) {
        double d = (double) got[i] - ref[i];
        if (!isfinite(got[i])) { printf("FAIL nonfinite\n"); return 1; }
        se += d * d; sr += (double) ref[i] * ref[i]; if (fabs(d) > mx) mx = fabs(d);
    }
    const double relrms = sqrt(se / (sr > 0 ? sr : 1.0));
    const int bad = !(relrms < 1e-4);
    printf("%s nh=%d hd=%d thr=%g scale=%d rows=%d relRMS=%.3e maxabs=%.3e\n", bad ? "FAIL" : "PASS", nh, hd, thr, use_scale, rows, relrms, mx);
    free(x); free(sc); free(ref); free(got);
    return bad;
}
int main(void)
{
    int fails = 0;
    fails += run_case(24, 256, 22.6274166f, 1, 1, 11);
    fails += run_case(24, 256, 22.6274166f, 0, 1, 22);
    fails += run_case(16, 128, 8.0f, 1, 4, 33);
    fails += run_case(2, 256, 1000.0f, 1, 2, 44);   /* no-clip branch */
    printf(fails ? "RESULT FAIL %d\n" : "RESULT PASS\n", fails);
    return fails != 0;
}
