/* Gate for src/wubu_rope.c */
#include "wubu_rope.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float fr(void) { return (float) ((rand() / (double) RAND_MAX) * 2.0 - 1.0); }
static int fails = 0, total = 0;
static void chk(const char *w, int ok) { if (!ok) ++fails; ++total; printf("%-56s %s\n", w, ok ? "PASS" : "FAIL"); }

int main(void)
{
    srand(53);
    const int NH = 16, HD = 256, NR = 64;
    float *base = malloc((size_t) NH * HD * 4);
    for (size_t i = 0; i < (size_t) NH * HD; ++i) base[i] = fr();

    /* 1. reference agreement, both styles, several positions */
    for (int style = 0; style <= 1; ++style) {
        double worst = 0.0;
        for (int pos = 1; pos <= 4; ++pos) {
            float *a = malloc((size_t) NH * HD * 4), *b = malloc((size_t) NH * HD * 4);
            memcpy(a, base, (size_t) NH * HD * 4); memcpy(b, base, (size_t) NH * HD * 4);
            wubu_rope_apply(a, NH, HD, NR, pos, 1e7f, style);
            wubu_rope_apply_ref(b, NH, HD, NR, pos, 1e7f, style);
            for (size_t i = 0; i < (size_t) NH * HD; ++i) {
                double d = fabs((double) a[i] - (double) b[i]);
                if (d > worst) worst = d;
            }
            free(a); free(b);
        }
        char l[96]; snprintf(l, sizeof l, "style=%s matches double reference", style ? "interleaved" : "rotate_half");
        chk(l, worst < 1e-4);
    }

    /* 2. pos 0 is exactly the identity */
    {
        float *a = malloc((size_t) NH * HD * 4);
        memcpy(a, base, (size_t) NH * HD * 4);
        wubu_rope_apply(a, NH, HD, NR, 0, 1e7f, 0);
        chk("pos 0 is exactly the identity", memcmp(a, base, (size_t) NH * HD * 4) == 0);
        free(a);
    }

    /* 3. norm preserved per head (rotary is orthogonal) */
    {
        float *a = malloc((size_t) NH * HD * 4);
        memcpy(a, base, (size_t) NH * HD * 4);
        wubu_rope_apply(a, NH, HD, NR, 37, 1e7f, 0);
        double worst = 0.0;
        for (int h = 0; h < NH; ++h) {
            double n0 = 0.0, n1 = 0.0;
            for (int i = 0; i < HD; ++i) {
                n0 += (double) base[(size_t) h * HD + i] * base[(size_t) h * HD + i];
                n1 += (double) a[(size_t) h * HD + i] * a[(size_t) h * HD + i];
            }
            const double d = fabs(n0 - n1) / (n0 > 0 ? n0 : 1.0);
            if (d > worst) worst = d;
        }
        chk("per-head L2 norm preserved", worst < 1e-5);
        free(a);
    }

    /* 4. dims beyond n_rot untouched */
    {
        float *a = malloc((size_t) NH * HD * 4);
        memcpy(a, base, (size_t) NH * HD * 4);
        wubu_rope_apply(a, NH, HD, NR, 11, 1e7f, 0);
        int ok = 1;
        for (int h = 0; h < NH; ++h)
            for (int i = NR; i < HD; ++i)
                if (a[(size_t) h * HD + i] != base[(size_t) h * HD + i]) ok = 0;
        chk("dims beyond n_rot copied through untouched", ok);
        free(a);
    }

    /* 5. the two styles must DIFFER -- otherwise the style argument is a lie */
    {
        float *a = malloc((size_t) NH * HD * 4), *b = malloc((size_t) NH * HD * 4);
        memcpy(a, base, (size_t) NH * HD * 4); memcpy(b, base, (size_t) NH * HD * 4);
        wubu_rope_apply(a, NH, HD, NR, 5, 1e7f, 0);
        wubu_rope_apply(b, NH, HD, NR, 5, 1e7f, 1);
        chk("rotate_half and interleaved produce different results", memcmp(a, b, (size_t) NH * HD * 4) != 0);
        free(a); free(b);
    }
    printf("%s (%d/%d checks)\n", fails ? "ROPE GATE FAILED" : "ROPE GATE PASSED", fails, total);
    return fails ? 1 : 0;
}
