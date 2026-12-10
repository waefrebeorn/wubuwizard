/* test_vk_graph: recorded rmsnorm->sumx->bt graph replay vs immediate sequence, twice. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "wubu_vk_lane.h"
static void ref_rmsnorm_row(const float *x, const float *w, int n, float eps, float *out)
{
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double) x[i] * (double) x[i];
    const float scale = 1.0f / sqrtf((float) (ss / n) + eps);
    for (int i = 0; i < n; ++i) out[i] = x[i] * scale * (w ? w[i] : 1.0f);
}
int main(void)
{
    const int NROWS = 512, NIN = 512, TY = 8;   /* Q8_0 */
    const int rb = NIN / 32 * 34;
    uint8_t *rows = malloc((size_t) rb * NROWS);
    float *nw = malloc(sizeof(float) * NIN), *x1 = malloc(sizeof(float) * NIN), *x2 = malloc(sizeof(float) * NIN);
    float *normd = malloc(sizeof(float) * NIN);
    float *y_imm1 = malloc(sizeof(float) * NROWS), *y_imm2 = malloc(sizeof(float) * NROWS);
    float *y_g1 = malloc(sizeof(float) * NROWS), *y_g2 = malloc(sizeof(float) * NROWS);
    srand(4242);
    for (size_t i = 0; i < (size_t) rb * NROWS; ++i) rows[i] = (uint8_t) rand();
    for (int i = 0; i < NIN; ++i) { nw[i] = 0.5f + rand() / (float) RAND_MAX; x1[i] = (rand() / (float) RAND_MAX - 0.5f) * 4.0f; x2[i] = (rand() / (float) RAND_MAX - 0.5f) * 4.0f; }
    const int64_t TID = 987654321LL;
    /* immediate path: GPU rmsnorm + bt */
    if (wubu_vk_rmsnorm(x1, nw, NIN, 1e-5f, normd, 1) != 1) { printf("FAIL imm rmsnorm1 declined\n"); return 1; }
    if (wubu_vk_matvec_bt(TID, rows, TY, NROWS, NIN, normd, 1, y_imm1) != 1) { printf("FAIL imm bt1 declined\n"); return 1; }
    if (wubu_vk_rmsnorm(x2, nw, NIN, 1e-5f, normd, 1) != 1) { printf("FAIL imm rmsnorm2 declined\n"); return 1; }
    if (wubu_vk_matvec_bt(TID, rows, TY, NROWS, NIN, normd, 1, y_imm2) != 1) { printf("FAIL imm bt2 declined\n"); return 1; }
    /* graph path: record once, replay twice */
    vk_graph_t *g = wubu_vk_graph_new();
    if (!g) { printf("FAIL graph_new declined\n"); return 1; }
    if (wubu_vk_graph_record_rmsnorm_bt(g, TID, rows, TY, NROWS, NIN, nw, 1e-5f, 1) != 1) { printf("FAIL graph record declined\n"); return 1; }
    if (wubu_vk_graph_replay(g, x1, y_g1) != 1) { printf("FAIL graph replay1 declined\n"); return 1; }
    if (wubu_vk_graph_replay(g, x2, y_g2) != 1) { printf("FAIL graph replay2 declined\n"); return 1; }
    int fails = 0;
    const int exact1 = memcmp(y_g1, y_imm1, sizeof(float) * NROWS) == 0;
    const int exact2 = memcmp(y_g2, y_imm2, sizeof(float) * NROWS) == 0;
    printf("%s replay1 bit-exact vs immediate: %d\n", exact1 ? "PASS" : "FAIL", exact1);
    printf("%s replay2 bit-exact vs immediate: %d\n", exact2 ? "PASS" : "FAIL", exact2);
    fails += !exact1; fails += !exact2;
    if (!exact1) { double mx = 0; for (int i = 0; i < NROWS; ++i) { double d = fabs((double) y_g1[i] - y_imm1[i]); if (d > mx) mx = d; } printf("  replay1 maxabs=%.3e\n", mx); }
    if (!exact2) { double mx = 0; for (int i = 0; i < NROWS; ++i) { double d = fabs((double) y_g2[i] - y_imm2[i]); if (d > mx) mx = d; } printf("  replay2 maxabs=%.3e\n", mx); }
    {   /* timing: 200 graph replays vs 200 immediate (rmsnorm+bt) pairs */
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int i = 0; i < 200; ++i) { wubu_vk_rmsnorm(x1, nw, NIN, 1e-5f, normd, 1); wubu_vk_matvec_bt(TID, rows, TY, NROWS, NIN, normd, 1, y_imm1); }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double ti = (double) (t1.tv_sec - t0.tv_sec) * 1e6 + (double) (t1.tv_nsec - t0.tv_nsec) / 1e3;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int i = 0; i < 200; ++i) { if (wubu_vk_graph_replay(g, x1, y_g1) != 1) { printf("FAIL timed replay declined\n"); return 1; } }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double tg = (double) (t1.tv_sec - t0.tv_sec) * 1e6 + (double) (t1.tv_nsec - t0.tv_nsec) / 1e3;
        printf("TIMING immediate %.1f us/op | graph replay %.1f us/op (%.2fx)\n", ti / 200.0, tg / 200.0, ti / tg);
    }
    {   /* ping-pong: two graphs recorded identically, alternated -> staging overlaps exec */
        vk_graph_t *g2 = wubu_vk_graph_new();
        if (!g2 || wubu_vk_graph_record_rmsnorm_bt(g2, TID, rows, TY, NROWS, NIN, nw, 1e-5f, 1) != 1) { printf("FAIL pingpong record\n"); return 1; }
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);
        for (int i = 0; i < 200; ++i) { if (wubu_vk_graph_replay(i & 1 ? g2 : g, x1, y_g1) != 1) { printf("FAIL pingpong replay\n"); return 1; } }
        clock_gettime(CLOCK_MONOTONIC, &t1);
        double tp = (double) (t1.tv_sec - t0.tv_sec) * 1e6 + (double) (t1.tv_nsec - t0.tv_nsec) / 1e3;
        const int exactp = memcmp(y_g1, y_imm1, sizeof(float) * NROWS) == 0;
        printf("%s pingpong %.1f us/op bit-exact=%d\n", exactp ? "PASS" : "FAIL", tp / 200.0, exactp);
        if (!exactp) fails++;
        wubu_vk_graph_free(g2);
    }
    wubu_vk_graph_free(g);
    printf(fails ? "RESULT FAIL %d\n" : "RESULT PASS\n", fails);
    return fails != 0;
}
