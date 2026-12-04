/* Gate for src/wubu_gqa.c: vs double reference, plus softmax properties and the GQA head map. */
#include "wubu_gqa.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float fr(void) { return (float) ((rand() / (double) RAND_MAX) * 2.0 - 1.0); }
static int fails = 0, total = 0;
static void chk(const char *what, int ok) { if (!ok) ++fails; ++total; printf("%-50s %s\n", what, ok ? "PASS" : "FAIL"); }

int main(void)
{
    srand(41);
    const int structures[][5] = { {16, 2, 256, 256, 1}, {16, 2, 256, 256, 0}, {4, 1, 8, 8, 1}, {8, 8, 16, 16, 1}, {2, 2, 4, 4, 0} };
    for (size_t c = 0; c < sizeof(structures) / sizeof(structures[0]); ++c) {
        const int NH = structures[c][0], NKV = structures[c][1], D = structures[c][2], DV = structures[c][3];
        const int use_sel = structures[c][4];
        const int NP = 32, NSEL = use_sel ? 11 : NP;
        const float scale = 1.0f / sqrtf((float) D);
        float *q = malloc((size_t) NH * D * 4), *k = malloc((size_t) NP * NKV * D * 4), *v = malloc((size_t) NP * NKV * DV * 4);
        for (size_t i = 0; i < (size_t) NH * D; ++i) q[i] = fr();
        for (size_t i = 0; i < (size_t) NP * NKV * D; ++i) k[i] = fr();
        for (size_t i = 0; i < (size_t) NP * NKV * DV; ++i) v[i] = fr();
        int *sel = NULL;
        if (use_sel) { sel = malloc(NSEL * 4); for (int i = 0; i < NSEL; ++i) sel[i] = (i * 7) % NP; }
        float *o1 = calloc((size_t) NH * DV, 4), *o2 = calloc((size_t) NH * DV, 4), *scr = malloc((size_t) (NSEL + 8) * 4);
        const int r1 = wubu_gqa_attend(q, k, v, sel, NSEL, o1, scr, NH, NKV, D, DV, NP, scale);
        wubu_gqa_attend_ref(q, k, v, sel, NSEL, o2, scr, NH, NKV, D, DV, NP, scale);
        double sc = 1.0, w = 0.0;
        for (int i = 0; i < NH * DV; ++i) if (fabs(o2[i]) > sc) sc = fabs(o2[i]);
        for (int i = 0; i < NH * DV; ++i) { double dd = fabs(o1[i] - o2[i]) / sc; if (dd > w) w = dd; }
        char label[96];
        snprintf(label, sizeof label, "gqa %d/%d heads d=%d dv=%d %s", NH, NKV, D, DV, use_sel ? "selected" : "all");
        chk(label, r1 == 1 && w < 1e-5);

        /* property: selecting exactly one position must return that position's value for the mapped head */
        if (!use_sel) {
            int one[1] = { 5 };
            float *os = calloc((size_t) NH * DV, 4);
            wubu_gqa_attend(q, k, v, one, 1, os, scr, NH, NKV, D, DV, NP, scale);
            int ok = 1;
            for (int h = 0; h < NH; ++h) {
                const int kh = h / (NH / NKV);
                const float *vp = v + ((size_t) 5 * NKV + kh) * DV;
                for (int j = 0; j < DV; ++j) if (fabs(os[(size_t) h * DV + j] - vp[j]) > 1e-6f) ok = 0;
            }
            chk("single selection returns that value exactly", ok);
            free(os);
        }
        free(q); free(k); free(v); free(o1); free(o2); free(scr); free(sel);
    }
    printf("%s (%d/%d checks)\n", fails ? "GQA GATE FAILED" : "GQA GATE PASSED", fails, total);
    return fails ? 1 : 0;
}
