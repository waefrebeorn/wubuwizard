/* test_vk_l2clip_tau: graph l2clip+logtau vs CPU reference (clip with scale, then x *= tau(gp)). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubu_vk_lane.h"

static int run_case(int nh, int hd, float thr, int use_scale, unsigned gp, float alpha, float floor_)
{
    const size_t n = (size_t) nh * hd;
    float *x = malloc(sizeof(float) * n), *ref = malloc(sizeof(float) * n), *sc = malloc(sizeof(float) * n);
    unsigned long long st = 12345ull + gp * 7919ull + nh;
    for (size_t i = 0; i < n; ++i) { st = st * 6364136223846793005ull + 1442695040888963407ull; x[i] = (float)((st >> 40) & 0xffff) / 16384.0f - 2.0f; }
    for (size_t i = 0; i < n; ++i) sc[i] = 0.5f + (float)(i % 7) * 0.13f;
    memcpy(ref, x, sizeof(float) * n);
    const float tau = 1.0f + alpha * logf(fmaxf(((float) gp + 1.0f) / floor_, 1.0f));
    for (int h = 0; h < nh; ++h) {
        double ss = 0;
        for (int i = 0; i < hd; ++i) { float v = ref[(size_t) h * hd + i] * (use_scale ? sc[(size_t) h * hd + i] : 1.0f); ref[(size_t) h * hd + i] = v; ss += (double) v * v; }
        const float f = fminf(1.0f, thr / ((float) sqrt(ss) + 1e-6f)) * tau;
        for (int i = 0; i < hd; ++i) ref[(size_t) h * hd + i] *= f;
    }
    vk_graph_t *g = wubu_vk_graph_new();
    if (!g) { printf("FAIL tau graph_new\n"); return 1; }
    float *xbp = NULL, *sbp = NULL; uint32_t *gpb = NULL;
    const uint64_t xb = wubu_vk_graph_buf(g, sizeof(float) * n, 1, &xbp);
    const uint64_t sb = wubu_vk_graph_buf(g, sizeof(float) * n, 1, &sbp);
    const uint64_t gb = wubu_vk_graph_buf(g, 8, 1, (float **) &gpb);
    if (!xb || !sb || !gb) { printf("FAIL tau graph_buf\n"); return 1; }
    memcpy(sbp, sc, sizeof(float) * n);
    gpb[0] = gp; gpb[1] = 1024;
    int ok = wubu_vk_graph_begin(g) != 0;
    ok = ok && wubu_vk_graph_rec_l2clip_tau(g, xb, sb, gb, nh, hd, thr, use_scale, alpha, floor_) != 0;
    ok = ok && wubu_vk_graph_end(g) != 0;
    if (ok) wubu_vk_graph_set_io(g, xbp, sizeof(float) * n, xbp, sizeof(float) * n);
    float *got = malloc(sizeof(float) * n);
    const int rc = ok && wubu_vk_graph_submit_io(g, x) && wubu_vk_graph_poll_io(g, got) == 1;
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) { double dd = (double) got[i] - ref[i]; num += dd * dd; den += (double) ref[i] * ref[i]; }
    const double rel = den > 0 ? sqrt(num / den) : 0;
    printf("%s tau nh=%d hd=%d gp=%u scale=%d relRMS=%.3e\n", (rc && rel < 1e-6) ? "PASS" : "FAIL", nh, hd, gp, use_scale, rel);
    free(x); free(ref); free(sc); free(got);
    wubu_vk_graph_free(g);
    return !(rc && rel < 1e-6);
}

int main(void)
{
    int fails = 0;
    fails += run_case(24, 256, 22.6274166f, 1, 10, 0.1f, 8192.0f);    /* below floor: tau=1 */
    fails += run_case(24, 256, 22.6274166f, 1, 20000, 0.1f, 8192.0f); /* tau>1 */
    fails += run_case(16, 128, 8.0f, 0, 50000, 0.25f, 4096.0f);
    fails += run_case(2, 64, 1000.0f, 1, 100000, 0.5f, 8192.0f);       /* no clip engage */
    printf(fails ? "RESULT FAIL %d\n" : "RESULT PASS\n", fails);
    return fails != 0;
}
