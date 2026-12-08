/* test_vk_attn: GPU sliding-window attention vs CPU reference (in2_sliding head math). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubu_vk_lane.h"
static void ref_attn(const float *q, const float *K, const float *V, const float *bias, const float *sink,
                     int nh, int hd, int kdim, int nkey, int kvh_stride, int gp, int jlo, int ext, float *out)
{
    const float inv_sqrt_hd = 1.0f / sqrtf((float) hd);
    float *logits = malloc(sizeof(float) * nkey), *alpha = malloc(sizeof(float) * nkey);
    for (int h = 0; h < nh; ++h) {
        const int kvh = h / kvh_stride;
        for (int jj = 0; jj < nkey; ++jj) {
            const int dist = gp - (jlo + jj);
            const float *kb = K + (size_t) jj * kdim + kvh * hd;
            double acc = 0.0;
            for (int i = 0; i < hd; ++i) acc += (double) q[h * hd + i] * kb[i];
            logits[jj] = (float) acc * inv_sqrt_hd + (dist < ext ? bias[h * ext + dist] : 0.0f);
        }
        float mx = sink[h];
        for (int j = 0; j < nkey; ++j) if (logits[j] > mx) mx = logits[j];
        double sum = exp((double) (sink[h] - mx));
        for (int j = 0; j < nkey; ++j) { alpha[j] = expf(logits[j] - mx); sum += alpha[j]; }
        const float inv = (float) (1.0 / sum);
        float *o = out + h * hd;
        memset(o, 0, sizeof(float) * hd);
        for (int j = 0; j < nkey; ++j) {
            const float a = alpha[j] * inv;
            const float *vb = V + (size_t) j * kdim + kvh * hd;
            for (int i = 0; i < hd; ++i) o[i] += a * vb[i];
        }
    }
    free(logits); free(alpha);
}
static int run_case(int nh, int hd, int kdim, int nkey, int kvh_stride, int gp, int jlo, int ext, unsigned seed)
{
    float *q = malloc(sizeof(float) * (size_t) nh * hd), *K = malloc(sizeof(float) * (size_t) nkey * kdim);
    float *V = malloc(sizeof(float) * (size_t) nkey * kdim), *bias = malloc(sizeof(float) * (size_t) nh * ext);
    float *sink = malloc(sizeof(float) * nh), *ref = malloc(sizeof(float) * (size_t) nh * hd), *got = malloc(sizeof(float) * (size_t) nh * hd);
    srand(seed);
    for (size_t i = 0; i < (size_t) nh * hd; ++i) q[i] = (rand() / (float) RAND_MAX - 0.5f) * 2.0f;
    for (size_t i = 0; i < (size_t) nkey * kdim; ++i) K[i] = (rand() / (float) RAND_MAX - 0.5f) * 2.0f;
    for (size_t i = 0; i < (size_t) nkey * kdim; ++i) V[i] = (rand() / (float) RAND_MAX - 0.5f) * 2.0f;
    for (size_t i = 0; i < (size_t) nh * ext; ++i) bias[i] = (rand() / (float) RAND_MAX - 0.5f) * 0.5f;
    for (int i = 0; i < nh; ++i) sink[i] = (rand() / (float) RAND_MAX - 0.5f) * 4.0f;
    ref_attn(q, K, V, bias, sink, nh, hd, kdim, nkey, kvh_stride, gp, jlo, ext, ref);
    const int rc = wubu_vk_attn_win(q, K, V, bias, sink, nh, hd, kdim, nkey, kvh_stride, gp, jlo, ext, got);
    if (rc != 1) { printf("FAIL nh=%d hd=%d nkey=%d: gpu declined\n", nh, hd, nkey); return 1; }
    double se = 0.0, sr = 0.0, mx = 0.0;
    for (size_t i = 0; i < (size_t) nh * hd; ++i) {
        double d = (double) got[i] - ref[i];
        if (!isfinite(got[i])) { printf("FAIL nonfinite at %zu\n", i); return 1; }
        se += d * d; sr += (double) ref[i] * ref[i]; if (fabs(d) > mx) mx = fabs(d);
    }
    const double relrms = sqrt(se / (sr > 0 ? sr : 1.0));
    const int bad = !(relrms < 1e-4);
    printf("%s nh=%d hd=%d kdim=%d nkey=%d stride=%d relRMS=%.3e maxabs=%.3e\n",
           bad ? "FAIL" : "PASS", nh, hd, kdim, nkey, kvh_stride, relrms, mx);
    free(q); free(K); free(V); free(bias); free(sink); free(ref); free(got);
    return bad;
}
int main(void)
{
    int fails = 0;
    fails += run_case(16, 256, 2048, 300, 2, 299, 0, 1024, 11);
    fails += run_case(16, 256, 2048, 1024, 2, 1500, 477, 1024, 22);
    fails += run_case(8, 128, 1024, 64, 1, 63, 0, 128, 33);
    fails += run_case(16, 256, 2048, 1, 2, 0, 0, 1024, 44);
    fails += run_case(16, 256, 2048, 255, 2, 1000, 746, 1024, 55);
    fails += run_case(16, 256, 2048, 2000, 2, 2500, 501, 1024, 66);   /* full-seq clamp: dist>=EXT */
    fails += run_case(16, 256, 2048, 4096, 2, 5000, 905, 1024, 77);   /* max window */
    printf(fails ? "RESULT FAIL %d\n" : "RESULT PASS\n", fails);
    return fails != 0;
}
