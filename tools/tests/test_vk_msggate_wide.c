/* test_vk_msggate_wide: wide 3-dispatch msggate record vs CPU ref_gate at
 * engine dims; ONE recorded CB replayed twice with rewritten h/m (host seam
 * inputs). The wide shape (scales / g-per-rank / gate-per-element) replaces
 * the single-workgroup msggate so passes 2-3 can live in the CB. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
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
static double now_us(void)
{
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}
static int run_case(int d, int rank, float eps, unsigned seed)
{
    int fails = 0;
    vk_graph_t *g = wubu_vk_graph_new();
    if (!g) { printf("FAIL create\n"); return 1; }
    float *hb = NULL, *mb = NULL, *db = NULL, *fb = NULL, *gb = NULL, *ob = NULL;
    uint64_t hhb = wubu_vk_graph_buf(g, (size_t) d * 4, 1, (void **) &hb);
    uint64_t hmb = wubu_vk_graph_buf(g, (size_t) d * 4, 1, (void **) &mb);
    uint64_t hdb = wubu_vk_graph_buf(g, (size_t) rank * 2 * d * 4, 1, (void **) &db);
    uint64_t hfb = wubu_vk_graph_buf(g, (size_t) d * rank * 4, 1, (void **) &fb);
    uint64_t hgb = wubu_vk_graph_buf(g, (size_t) d * rank * 4, 1, (void **) &gb);
    uint64_t hob = wubu_vk_graph_buf(g, (size_t) d * 4, 1, (void **) &ob);
    if (!hhb || !hmb || !hdb || !hfb || !hgb || !hob) { printf("FAIL bufs\n"); return 1; }
    srand(seed);
    for (size_t i = 0; i < (size_t) rank * 2 * d; ++i) db[i] = (rand() / (float) RAND_MAX - 0.5f) * 0.05f;
    for (size_t i = 0; i < (size_t) d * rank; ++i) { fb[i] = (rand() / (float) RAND_MAX - 0.5f) * 0.1f; gb[i] = (rand() / (float) RAND_MAX - 0.5f) * 0.1f; }
    if (!wubu_vk_graph_begin(g)) { printf("FAIL begin\n"); return 1; }
    if (!wubu_vk_graph_rec_msggate_wide(g, hhb, 0, hmb, 0, hdb, 0, hfb, 0, hgb, 0, hob, 0, d, rank, eps)) { printf("FAIL rec wide\n"); return 1; }
    if (!wubu_vk_graph_end(g)) { printf("FAIL end\n"); return 1; }
    wubu_vk_graph_set_io(g, hb, (size_t) d * 4, ob, (size_t) d * 4);
    for (int rep = 0; rep < 2; ++rep) {
        float *h = hb, *m = mb; /* rewrite mapped inputs directly, replay with set_io maps */
        srand(seed + 100 + rep);
        for (int i = 0; i < d; ++i) { h[i] = (rand() / (float) RAND_MAX - 0.5f) * 4.0f; m[i] = (rand() / (float) RAND_MAX - 0.5f) * 4.0f; }
        float *ref = malloc(sizeof(float) * d), *got = ob;
        ref_gate(h, m, db, fb, gb, d, rank, eps, ref);
        float *hin = malloc(sizeof(float) * d), *hout = malloc(sizeof(float) * d);
        memcpy(hin, h, sizeof(float) * d);
        if (wubu_vk_graph_replay_io(g, hin, hout) != 1) { printf("FAIL replay rep=%d\n", rep); fails = 1; free(ref); free(hin); free(hout); break; }
        double se = 0.0, sr = 0.0, mx = 0.0; int bad = 0;
        for (int i = 0; i < d; ++i) {
            double dd = (double) hout[i] - ref[i];
            if (!isfinite(hout[i])) bad = 1;
            se += dd * dd; sr += (double) ref[i] * ref[i]; if (fabs(dd) > mx) mx = fabs(dd);
        }
        const double relrms = sqrt(se / (sr > 0 ? sr : 1.0));
        if (bad || !(relrms < 1e-4) || mx > 2e-3) { printf("FAIL wide d=%d rank=%d rep=%d relRMS=%.3e maxabs=%.3e\n", d, rank, rep, relrms, mx); fails = 1; }
        else printf("PASS wide d=%d rank=%d rep=%d relRMS=%.3e maxabs=%.3e\n", d, rank, rep, relrms, mx);
        free(ref); free(hin); free(hout);
    }
    { double t0 = now_us(); float *hin = hb, *hout = malloc(sizeof(float) * d);
      for (int i = 0; i < 200; i++) if (wubu_vk_graph_replay_io(g, hin, hout) != 1) { fails = 1; break; }
      double dt = (now_us() - t0) / 200.0;
      printf("TIMING graph msggate_wide d=%d rank=%d %.1f us/op\n", d, rank, dt);
      free(hout); }
    wubu_vk_graph_free(g);
    return fails;
}
int main(void)
{
    int fails = 0;
    fails += run_case(2304, 64, 1e-6f, 22);   /* engine-true Mini msggate */
    fails += run_case(512, 256, 1e-5f, 33);
    printf(fails ? "RESULT FAIL %d\n" : "RESULT PASS\n", fails);
    return fails != 0;
}
