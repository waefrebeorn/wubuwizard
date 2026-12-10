/* test_vk_msggate: GPU message gate vs in2_message_gate semantics (separate rmsnorms). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubu_vk_lane.h"
static void ref_gate(const float *h, const float *m, const float *down, const float *forget,
                     const float *msgp, int d, int rank, float eps, float *out)
{
    double sh = 0.0, sm = 0.0;
    for (int i = 0; i < d; ++i) { sh += (double) h[i] * h[i]; sm += (double) m[i] * m[i]; }
    const float sch = 1.0f / sqrtf((float) (sh / d) + eps);
    const float scm = 1.0f / sqrtf((float) (sm / d) + eps);
    float *g = malloc(sizeof(float) * rank);
    for (int r = 0; r < rank; ++r) {
        double acc = 0.0;
        for (int i = 0; i < d; ++i) acc += (double) down[(size_t) r * 2 * d + i] * h[i] * sch;
        for (int i = 0; i < d; ++i) acc += (double) down[(size_t) r * 2 * d + d + i] * m[i] * scm;
        g[r] = (float) acc;
    }
    for (int i = 0; i < d; ++i) {
        float af = 0.0f, am = 0.0f;
        for (int r = 0; r < rank; ++r) { af += forget[(size_t) i * rank + r] * g[r]; am += msgp[(size_t) i * rank + r] * g[r]; }
        out[i] = (1.0f - tanhf(af)) * h[i] + tanhf(am) * m[i];
    }
    free(g);
}
static int run_case(int d, int rank, float eps, unsigned seed)
{
    float *h = malloc(sizeof(float) * d), *m = malloc(sizeof(float) * d);
    float *down = malloc(sizeof(float) * (size_t) rank * 2 * d), *forget = malloc(sizeof(float) * (size_t) d * rank), *msgp = malloc(sizeof(float) * (size_t) d * rank);
    float *ref = malloc(sizeof(float) * d), *got = malloc(sizeof(float) * d);
    srand(seed);
    for (int i = 0; i < d; ++i) { h[i] = (rand() / (float) RAND_MAX - 0.5f) * 4.0f; m[i] = (rand() / (float) RAND_MAX - 0.5f) * 4.0f; }
    for (size_t i = 0; i < (size_t) rank * 2 * d; ++i) down[i] = (rand() / (float) RAND_MAX - 0.5f) * 0.05f;
    for (size_t i = 0; i < (size_t) d * rank; ++i) { forget[i] = (rand() / (float) RAND_MAX - 0.5f) * 0.1f; msgp[i] = (rand() / (float) RAND_MAX - 0.5f) * 0.1f; }
    ref_gate(h, m, down, forget, msgp, d, rank, eps, ref);
    const int rc = wubu_vk_msggate(h, m, down, forget, msgp, d, rank, eps, got);
    if (rc != 1) { printf("FAIL d=%d rank=%d: declined\n", d, rank); return 1; }
    double se = 0.0, sr = 0.0, mx = 0.0;
    for (int i = 0; i < d; ++i) {
        double dd = (double) got[i] - ref[i];
        if (!isfinite(got[i])) { printf("FAIL nonfinite\n"); return 1; }
        se += dd * dd; sr += (double) ref[i] * ref[i]; if (fabs(dd) > mx) mx = fabs(dd);
    }
    const double relrms = sqrt(se / (sr > 0 ? sr : 1.0));
    const int bad = !(relrms < 1e-4);
    printf("%s d=%d rank=%d relRMS=%.3e maxabs=%.3e\n", bad ? "FAIL" : "PASS", d, rank, relrms, mx);
    free(h); free(m); free(down); free(forget); free(msgp); free(ref); free(got);
    return bad;
}
int main(void)
{
    int fails = 0;
    fails += run_case(2304, 128, 1e-5f, 11);
    fails += run_case(2304, 64, 1e-6f, 22);
    fails += run_case(512, 256, 1e-5f, 33);
    fails += run_case(128, 512, 1e-5f, 44);
    printf(fails ? "RESULT FAIL %d\n" : "RESULT PASS\n", fails);
    return fails != 0;
}
