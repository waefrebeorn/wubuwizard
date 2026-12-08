/* test_rmsnorm: GPU rmsnorm vs CPU double-accumulation reference (in2_rmsnorm semantics). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubu_vk_lane.h"
static void ref_rmsnorm(const float *x, const float *w, int n, float eps, float *out, int rows)
{
    for (int r = 0; r < rows; ++r) {
        const float *xr = x + (size_t) r * n;
        double ss = 0.0;
        for (int i = 0; i < n; ++i) ss += (double) xr[i] * (double) xr[i];
        const float scale = 1.0f / sqrtf((float) (ss / n) + eps);
        for (int i = 0; i < n; ++i) out[(size_t) r * n + i] = xr[i] * scale * (w ? w[i] : 1.0f);
    }
}
static int run_case(int n, int rows, float eps, int weighted, unsigned seed)
{
    float *x = malloc(sizeof(float) * (size_t) n * rows), *w = malloc(sizeof(float) * n);
    float *ref = malloc(sizeof(float) * (size_t) n * rows), *got = malloc(sizeof(float) * (size_t) n * rows);
    srand(seed);
    for (size_t i = 0; i < (size_t) n * rows; ++i) x[i] = (rand() / (float) RAND_MAX - 0.5f) * 8.0f;
    for (int i = 0; i < n; ++i) w[i] = 0.5f + rand() / (float) RAND_MAX;
    ref_rmsnorm(x, weighted ? w : NULL, n, eps, ref, rows);
    const int rc = wubu_vk_rmsnorm(x, weighted ? w : NULL, n, eps, got, rows);
    if (rc != 1) { printf("FAIL n=%d rows=%d eps=%g w=%d: gpu declined rc=%d\n", n, rows, eps, weighted, rc); return 1; }
    double se = 0.0, sr = 0.0, mx = 0.0;
    for (size_t i = 0; i < (size_t) n * rows; ++i) {
        double d = (double) got[i] - ref[i];
        if (!isfinite(got[i])) { printf("FAIL nonfinite at %zu\n", i); return 1; }
        se += d * d; sr += (double) ref[i] * ref[i];
        if (fabs(d) > mx) mx = fabs(d);
    }
    const double relrms = sqrt(se / (sr > 0 ? sr : 1.0));
    const int bad = !(relrms < 1e-4);
    printf("%s n=%d rows=%d eps=%g w=%d relRMS=%.3e maxabs=%.3e\n", bad ? "FAIL" : "PASS", n, rows, eps, weighted, relrms, mx);
    free(x); free(w); free(ref); free(got);
    return bad;
}
int main(void)
{
    int fails = 0;
    fails += run_case(2304, 1, 1e-5f, 1, 11);
    fails += run_case(2304, 4, 1e-5f, 0, 22);
    fails += run_case(2304, 2, 1e-6f, 1, 33);
    fails += run_case(256, 3, 1e-5f, 1, 44);
    fails += run_case(2048, 1, 1e-6f, 0, 55);
    fails += run_case(512, 8, 1e-5f, 1, 66);
    printf(fails ? "RESULT FAIL %d\n" : "RESULT PASS\n", fails);
    return fails != 0;
}
