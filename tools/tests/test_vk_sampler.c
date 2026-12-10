/* Parity gate: wubu_vk_sampler weights+sum vs CPU exp/min_p reference. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
int wubu_vk_sampler(const float *x, int n, float mx, float temp, float minp, float *w_out, float *sum_out);
static unsigned long long rs = 88172645463325252ull;
static float fr(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (float)((rs >> 32) & 0xffff) / 65535.0f * 40.0f - 20.0f; }
int main(void) {
    const int sizes[] = { 1, 257, 4096, 201024 };
    const float temps[] = { 0.6f, 1.0f, 2.5f };
    const float minps[] = { 0.0f, 0.05f, 0.3f };
    int bad = 0;
    for (unsigned si = 0; si < 4; ++si) for (unsigned ti = 0; ti < 3; ++ti) for (unsigned mi = 0; mi < 3; ++mi) {
        const int n = sizes[si]; const float T = temps[ti], mp = minps[mi];
        float *x = malloc(sizeof(float)*(size_t)n), *wg = malloc(sizeof(float)*(size_t)n), *wr = malloc(sizeof(float)*(size_t)n);
        float mx = -1e30f; for (int i = 0; i < n; ++i) { x[i] = fr(); if (x[i] > mx) mx = x[i]; }
        double sr = 0; for (int i = 0; i < n; ++i) { double v = exp(((double)x[i]-mx)/T); if (v < mp) v = 0; wr[i] = (float)v; sr += v; }
        float sg = 0; const int ok = wubu_vk_sampler(x, n, mx, T, mp, wg, &sg);
        double num = 0, den = 0; for (int i = 0; i < n; ++i) { double d = (double)wg[i]-wr[i]; num += d*d; den += (double)wr[i]*wr[i]; }
        const double rel = sqrt(num/(den>0?den:1));
        printf("%s n=%d T=%.1f minp=%.2f relRMS=%.3e sum gpu=%.6f cpu=%.6f\n", (ok && rel < 1e-5 && fabs(sg-sr) < 1e-3*(float)sr+1e-6)?"PASS":"FAIL", n, T, mp, rel, sg, sr);
        if (!ok || rel >= 1e-5) bad = 1;
        free(x); free(wg); free(wr);
    }
    printf("RESULT %s\n", bad ? "FAIL" : "PASS");
    return bad;
}
