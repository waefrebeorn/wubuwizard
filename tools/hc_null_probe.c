/* hc_null_probe.c -- does wubu_hc_mix agree with wubu_hc_mix_ref when inject_out is NULL?
 *
 * The MTP head is the only caller that passes inject_out = NULL (qwen4exp.cpp:668 calls build_hc_mix with
 * nullptr,nullptr). tools/hc_test.c only ever exercises zero injection, so this path has never been gated -- and the
 * draft head's flat logits make it a prime suspect.
 *
 * Exit 0 agree (rel_max < 1e-5), 1 disagree, 77 if the null path is refused by one implementation only.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "wubu_hc.h"

int main(void)
{
    const int n_embd = 64, hc = 4, hc_lr = 8;      /* small but shape-faithful: hc_lr < n_embd */
    const int ncol = hc * n_embd;
    const int nrows = hc_lr + hc;

    float *x    = malloc((size_t) ncol * sizeof(float));
    float *g    = malloc((size_t) ncol * sizeof(float));
    float *down = malloc((size_t) nrows * ncol * sizeof(float));   /* [n_out][n_in] */
    float *up   = malloc((size_t) ncol * hc_lr * sizeof(float));   /* [n_in][n_out]? see header */
    float *m1   = calloc((size_t) n_embd, sizeof(float));
    float *m2   = calloc((size_t) n_embd, sizeof(float));
    size_t nscr = (size_t) (2 * ncol + 2 * nrows);
    float *s1   = calloc(nscr, sizeof(float));
    float *s2   = calloc(nscr, sizeof(float));
    if (!x || !g || !down || !up || !m1 || !m2 || !s1 || !s2) { fprintf(stderr, "alloc failed\n"); return 2; }

    for (int i = 0; i < ncol; ++i) { x[i] = sinf(0.11f * (float) i) * 0.7f; g[i] = 0.5f + 0.5f * cosf(0.07f * (float) i); }
    for (int i = 0; i < nrows * ncol; ++i) down[i] = 0.05f * sinf(0.013f * (float) i);
    for (int i = 0; i < ncol * hc_lr; ++i) up[i] = 0.05f * cosf(0.017f * (float) i);

    int a = wubu_hc_mix(x, g, down, up, m1, NULL, s1, n_embd, hc, hc_lr, 1e-6f);
    int b = wubu_hc_mix_ref(x, g, down, up, m2, NULL, s2, n_embd, hc, hc_lr, 1e-6f);
    printf("mix=%d ref=%d\n", a, b);
    if (a != b) { printf("RESULT: implementations disagree on whether the null-inject path is legal\n"); return 77; }

    double mx = 0.0, scale = 0.0;
    for (int i = 0; i < n_embd; ++i) {
        double d = fabs((double) m1[i] - (double) m2[i]);
        if (d > mx) mx = d;
        if (fabs((double) m2[i]) > scale) scale = fabs((double) m2[i]);
    }
    printf("mixed: max|mix-ref| = %.6e   scale = %.6e   rel = %.6e\n", mx, scale, mx / (scale + 1e-30));
    printf("RESULT: %s\n", (mx / (scale + 1e-30) < 1e-5) ? "AGREE" : "DISAGREE");
    return (mx / (scale + 1e-30) < 1e-5) ? 0 : 1;
}
