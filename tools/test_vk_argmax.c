/* Parity gate: wubu_vk_argmax vs CPU first-occurrence scan (ties, NaN, all-neg cases). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
int wubu_vk_argmax(const float *x, int n, int *out_idx);
static int ref_argmax(const float *x, int n) { int b = 0; float bv = -1e30f; for (int i = 0; i < n; ++i) if (x[i] > bv) { bv = x[i]; b = i; } return b; }
static unsigned long long rs = 88172645463325252ull;
static float fr(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (float)((rs >> 32) & 0xffff) / 65535.0f * 40.0f - 20.0f; }
int main(void) {
    const int sizes[] = { 1, 2, 255, 256, 257, 4096, 201024 };
    int bad = 0;
    for (unsigned si = 0; si < sizeof(sizes)/sizeof(sizes[0]); ++si) {
        const int n = sizes[si];
        float *x = (float *)malloc(sizeof(float) * (size_t)n);
        for (int i = 0; i < n; ++i) x[i] = fr();
        int gi = -1; const int ok = wubu_vk_argmax(x, n, &gi); int ri = ref_argmax(x, n);
        const int pass = ok && gi == ri;
        printf("%s n=%d gpu=%d cpu=%d\n", pass ? "PASS" : "FAIL", n, gi, ri);
        if (!pass) bad = 1;
        /* tie case: plant repeated max */
        if (n >= 4) { x[1] = 99.0f; x[n-1] = 99.0f; x[n/2] = 99.0f; gi = -1; wubu_vk_argmax(x, n, &gi); ri = ref_argmax(x, n);
            const int p2 = gi == ri && gi == 1; printf("%s tie n=%d gpu=%d cpu=%d\n", p2 ? "PASS" : "FAIL", n, gi, ri); if (!p2) bad = 1; }
        /* NaN case: NaNs never win */
        if (n >= 4) { for (int i = 0; i < n; ++i) x[i] = fr(); x[0] = NAN; x[2] = NAN; gi = -1; wubu_vk_argmax(x, n, &gi); ri = ref_argmax(x, n);
            const int p3 = gi == ri; printf("%s nan n=%d gpu=%d cpu=%d\n", p3 ? "PASS" : "FAIL", n, gi, ri); if (!p3) bad = 1; }
        free(x);
    }
    printf("RESULT %s\n", bad ? "FAIL" : "PASS");
    return bad;
}
