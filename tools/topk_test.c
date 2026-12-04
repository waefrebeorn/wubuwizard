/* Gate for src/wubu_topk.c: heap selection vs brute force, including dense ties. */
#include "wubu_topk.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void)
{
    srand(99);
    struct { int n, k, vals; } cases[] = {
        { 1000, 33, 0 },      /* continuous values, no ties */
        { 1000, 33, 3 },      /* only 3 distinct values -> ties everywhere */
        { 64,   64, 5 },      /* k == n */
        { 17,    1, 2 },      /* k == 1 */
        { 200000, 2048, 0 },  /* 1M-context pool size, Qwen4's top_k */
        { 5000, 2048, 7 },
    };
    int fails = 0, total = 0;
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {
        const int n = cases[c].n, k = cases[c].k, nv = cases[c].vals;
        float *s = malloc((size_t) n * sizeof(float));
        for (int i = 0; i < n; ++i)
            s[i] = nv > 0 ? (float) (rand() % nv) : (float) ((rand() / (double) RAND_MAX) * 2.0 - 1.0);
        int *i1 = malloc((size_t) k * sizeof(int)), *i2 = malloc((size_t) k * sizeof(int));
        float *v1 = malloc((size_t) k * sizeof(float)), *v2 = malloc((size_t) k * sizeof(float));
        const int r1 = wubu_topk(s, n, k, i1, v1);
        const int r2 = wubu_topk_ref(s, n, k, i2, v2);
        int bad = (r1 != r2);
        for (int i = 0; i < r1 && !bad; ++i)
            if (i1[i] != i2[i] || v1[i] != v2[i]) bad = 1;
        printf("n=%-7d k=%-5d vals=%-2d  %s\n", n, k, nv, bad ? "FAIL" : "PASS");
        if (bad) { ++fails; if (fails == 1) printf("  first diff at slot 0: heap idx %d ref idx %d\n", i1[0], i2[0]); }
        ++total;
        free(s); free(i1); free(i2); free(v1); free(v2);
    }
    printf("%s (%d/%d checks)\n", fails ? "TOPK GATE FAILED" : "TOPK GATE PASSED", fails, total);
    return fails ? 1 : 0;
}
