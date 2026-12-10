/* Parity gate: wubu_vk_topk_sort descending order vs host qsort reference (ties: idx ascending). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
int wubu_vk_topk_sort(const float *w, int n, unsigned *idx_out);
static unsigned long long rs = 88172645463325252ull;
static float fr(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (float)((rs >> 32) & 0xffff) / 65535.0f * 4.0f - 2.0f; }
static const float *g_w;
static int cmpd(const void *a, const void *b) { const unsigned ia = *(const unsigned *)a, ib = *(const unsigned *)b;
    if (g_w[ia] != g_w[ib]) return g_w[ia] < g_w[ib] ? 1 : -1; return ia < ib ? -1 : ia > ib; }
int main(void) {
    const int sizes[] = { 1, 2, 3, 17, 257, 4096, 201024 };
    int bad = 0;
    for (unsigned si = 0; si < 7; ++si) {
        const int n = sizes[si];
        float *w = malloc(sizeof(float)*(size_t)n); unsigned *ig = malloc(sizeof(unsigned)*(size_t)n), *ir = malloc(sizeof(unsigned)*(size_t)n);
        for (int i = 0; i < n; ++i) { w[i] = fr(); ir[i] = (unsigned) i; if ((i & 1023) == 0) w[i] = 1.5f; }  /* ties injected */
        const int ok = wubu_vk_topk_sort(w, n, ig);
        g_w = w; qsort(ir, (size_t)n, sizeof(unsigned), cmpd);
        int mism = 0; for (int i = 0; i < n; ++i) if (ig[i] != ir[i]) { mism++; if (mism < 3) printf("  pos=%d gpu=%u cpu=%u\n", i, ig[i], ir[i]); }
        printf("%s n=%d mismatches=%d\n", (ok && !mism) ? "PASS" : "FAIL", n, mism);
        if (!ok || mism) bad = 1;
        free(w); free(ig); free(ir);
    }
    printf("RESULT %s\n", bad ? "FAIL" : "PASS");
    return bad;
}
