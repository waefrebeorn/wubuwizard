/* Gate for src/wubu_mamba2.c: float scan vs its double-precision reference, plus state carry across calls.
 *
 * Two checks, because they fail differently:
 *   1. VALUE  -- same inputs, same T, worst |float - ref| / max|ref|. Association and softplus rounding only, expect ~1e-6.
 *   2. CARRY  -- one call of T steps vs two calls of T/2 must agree. A state layout or pointer error shows up here even
 *      when a single call looks plausible, because the second half starts from the state the first half left.
 */
#include "wubu_mamba2.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float frnd(void) { return (float) ((rand() / (double) RAND_MAX) * 2.0 - 1.0); }

int main(void)
{
    srand(1234);
    const int cases[][4] = {
        /* T, n_head, head_dim, d_state -- Qwen4's real shape last, small shapes first for readable failures */
        { 32, 4,  8,  16 },
        {  1, 2,  4,   8 },
        { 17, 3,  5,   7 },
        { 64, 16, 256, 128 },
    };
    int fails = 0, total = 0;
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const int T = cases[ci][0], H = cases[ci][1], HD = cases[ci][2], S = cases[ci][3];
        const size_t nA = (size_t) H * S, nD = (size_t) H * HD, nT = (size_t) T * H;
        const size_t nBC = (size_t) T * H * S, nX = (size_t) T * H * HD, nSt = (size_t) H * HD * S;

        float *A_log = malloc(nA * 4), *D = malloc(nD * 4), *dt_b = malloc(H * 4);
        float *dt_raw = malloc(nT * 4), *B = malloc(nBC * 4), *C = malloc(nBC * 4);
        float *x = malloc(nX * 4), *z = malloc(nX * 4);
        float *y1 = malloc(nX * 4), *y2 = malloc(nX * 4), *yr = malloc(nX * 4);
        float *s1 = malloc(nSt * 4), *s2 = malloc(nSt * 4), *sr = malloc(nSt * 4);

        for (size_t i = 0; i < nA; ++i) A_log[i] = -2.0f + frnd();          /* A = -exp(A_log) stays negative */
        for (size_t i = 0; i < nD; ++i) D[i] = frnd();
        for (int i = 0; i < H; ++i) dt_b[i] = frnd() * 0.5f;
        for (size_t i = 0; i < nT; ++i) dt_raw[i] = frnd() * 2.0f;
        for (size_t i = 0; i < nBC; ++i) { B[i] = frnd(); C[i] = frnd(); }
        for (size_t i = 0; i < nX; ++i) { x[i] = frnd(); z[i] = frnd(); }
        memset(s1, 0, nSt * 4); memset(s2, 0, nSt * 4); memset(sr, 0, nSt * 4);

        wubu_mamba2_scan(A_log, D, dt_b, dt_raw, B, C, x, z, y1, s1, T, H, HD, S);
        wubu_mamba2_scan_ref(A_log, D, dt_b, dt_raw, B, C, x, z, yr, sr, T, H, HD, S);

        double scale = 0.0;
        for (size_t i = 0; i < nX; ++i) if (fabs(yr[i]) > scale) scale = fabs(yr[i]);
        if (scale <= 0) scale = 1.0;
        double worst = 0.0;
        for (size_t i = 0; i < nX; ++i) { double d = fabs(y1[i] - yr[i]) / scale; if (d > worst) worst = d; }

        int carry_bad = 0;
        if (T > 1) {
            const int half = T / 2;
            float *yh = malloc(nX * 4);
            wubu_mamba2_scan(A_log, D, dt_b, dt_raw, B, C, x, z, yh, s2, half, H, HD, S);
            wubu_mamba2_scan(A_log, D, dt_b, dt_raw + (size_t) half * H, B + (size_t) half * H * S,
                             C + (size_t) half * H * S, x + (size_t) half * H * HD,
                             z + (size_t) half * H * HD, yh + (size_t) half * H * HD, s2,
                             T - half, H, HD, S);
            double cw = 0.0;
            for (size_t i = 0; i < nX; ++i) { double d = fabs(yh[i] - y1[i]) / scale; if (d > cw) cw = d; }
            for (size_t i = 0; i < nSt; ++i)
                if (fabs(s2[i] - s1[i]) > 1e-5f * (fabs(s1[i]) + 1.0f)) { carry_bad = 1; break; }
            if (cw > 2e-6) carry_bad = 1;
            printf("T=%-3d H=%-2d HD=%-3d S=%-3d  value_rel=%.3e  carry_rel=%.3e  %s\n",
                   T, H, HD, S, worst, cw, (worst <= 2e-6 && !carry_bad) ? "PASS" : "FAIL");
            free(yh);
        } else {
            printf("T=%-3d H=%-2d HD=%-3d S=%-3d  value_rel=%.3e  carry=n/a       %s\n",
                   T, H, HD, S, worst, (worst <= 2e-6) ? "PASS" : "FAIL");
        }
        if (worst > 2e-6 || carry_bad) ++fails;
        ++total;

        free(A_log); free(D); free(dt_b); free(dt_raw); free(B); free(C);
        free(x); free(z); free(y1); free(y2); free(yr); free(s1); free(s2); free(sr);
    }

    /* ---- conv1d: same two checks. Qwen4 has d_conv = 4, so three carried columns. ---- */
    {
        const int shapes[][3] = { {32, 8, 4}, {1, 5, 4}, {17, 7, 3}, {64, 4096, 4} };
        for (size_t ci = 0; ci < sizeof(shapes) / sizeof(shapes[0]); ++ci) {
            const int T = shapes[ci][0], DI = shapes[ci][1], DC = shapes[ci][2];
            const size_t nW = (size_t) DC * DI, nX = (size_t) T * DI, nSt = (size_t) (DC - 1) * DI;
            float *w = malloc(nW * 4), *b = malloc(DI * 4), *x = malloc(nX * 4);
            float *y1 = malloc(nX * 4), *yr = malloc(nX * 4), *yh = malloc(nX * 4);
            float *s1 = malloc(nSt * 4), *sr = malloc(nSt * 4), *s2 = malloc(nSt * 4);
            for (size_t i = 0; i < nW; ++i) w[i] = frnd();
            for (int i = 0; i < DI; ++i) b[i] = frnd();
            for (size_t i = 0; i < nX; ++i) x[i] = frnd();
            memset(s1, 0, nSt * 4); memset(sr, 0, nSt * 4); memset(s2, 0, nSt * 4);

            wubu_mamba2_conv1d(w, b, x, s1, y1, T, DI, DC);
            wubu_mamba2_conv1d_ref(w, b, x, sr, yr, T, DI, DC);
            double scale = 0.0;
            for (size_t i = 0; i < nX; ++i) if (fabs(yr[i]) > scale) scale = fabs(yr[i]);
            if (scale <= 0) scale = 1.0;
            double worst = 0.0;
            for (size_t i = 0; i < nX; ++i) { double d = fabs(y1[i] - yr[i]) / scale; if (d > worst) worst = d; }

            int carry_bad = 0;
            double cw = 0.0;
            if (T > 1) {
                const int half = T / 2;
                wubu_mamba2_conv1d(w, b, x, s2, yh, half, DI, DC);
                wubu_mamba2_conv1d(w, b, x + (size_t) half * DI, s2, yh + (size_t) half * DI, T - half, DI, DC);
                for (size_t i = 0; i < nX; ++i) { double d = fabs(yh[i] - y1[i]) / scale; if (d > cw) cw = d; }
                if (cw > 2e-6) carry_bad = 1;
            }
            printf("conv T=%-3d DI=%-4d conv=%-2d  value_rel=%.3e  carry_rel=%.3e  %s\n",
                   T, DI, DC, worst, cw, (worst <= 2e-6 && !carry_bad) ? "PASS" : "FAIL");
            if (worst > 2e-6 || carry_bad) ++fails;
            ++total;
            free(w); free(b); free(x); free(y1); free(yr); free(yh); free(s1); free(sr); free(s2);
        }
    }
    printf("%s (%d/%d checks)\n", fails ? "MAMBA2 GATE FAILED" : "MAMBA2 GATE PASSED", fails, total);
    return fails ? 1 : 0;
}
