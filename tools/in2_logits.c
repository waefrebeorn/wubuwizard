/* in2_logits — print the engine's own top-k logits at a position, for parity against the spec engine.
 *
 * WHY: comparing token streams says "different" and nothing else. A token that flips because two logits
 * are 1e-4 apart is a precision difference; one that flips with a 2.0 margin is a bug. This prints the
 * top-k and the margin so the two cases are distinguishable.
 *
 *   in2_logits MODEL.gguf KTOK tok0,tok1,...
 *
 * Teacher-forced like ref/inkling2.py: feed every token, report the logits after the LAST one.
 */
#include "wubu_inkling2.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXTOK 512

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "usage: %s MODEL.gguf KTOK tok0,tok1,...\n", argv[0]);
        return 2;
    }
    const int k = atoi(argv[2]);
    int toks[MAXTOK];
    int n = 0;
    for (char *p = strtok(argv[3], ","); p && n < MAXTOK; p = strtok(NULL, ","))
        toks[n++] = atoi(p);
    if (n == 0) { fprintf(stderr, "no tokens\n"); return 2; }

    gguf_ctx *ctx = gguf_open(argv[1]);
    if (!ctx) { fprintf(stderr, "open failed\n"); return 1; }
    wubu_inkling2_cfg_t cfg;
    int rc = wubu_inkling2_probe(ctx, &cfg);
    if (rc != WUBU_INKLING2_OK) { fprintf(stderr, "probe failed rc=%d\n", rc); return 1; }

    wubu_inkling2_model_t *m = calloc(1, sizeof *m);
    if (!m) return 1;
    rc = wubu_inkling2_load(ctx, &cfg, m);
    if (rc != WUBU_INKLING2_OK) { fprintf(stderr, "load failed rc=%d\n", rc); return 1; }

    float *h = calloc((size_t)cfg.d_model, sizeof(float));
    float *logits = calloc((size_t)cfg.vocab_size, sizeof(float));
    if (!h || !logits) { fprintf(stderr, "oom\n"); return 1; }

    /* Feed the whole sequence one token at a time; keep the logits from the final position. */
    for (int i = 0; i < n; ++i) {
        rc = in2_forward_at(ctx, m, &cfg, &toks[i], 1, i, h, logits);
        if (rc != WUBU_INKLING2_OK) { fprintf(stderr, "forward rc=%d at %d\n", rc, i); return 1; }
    }

    /* top-k by insertion into a small array: vocab is 201024, so a full sort is wasteful. */
    int *bi = calloc((size_t)k, sizeof(int));
    float *bv = calloc((size_t)k, sizeof(float));
    if (!bi || !bv) { fprintf(stderr, "oom\n"); return 1; }
    for (int i = 0; i < k; ++i) { bi[i] = -1; bv[i] = -3.4e38f; }
    for (int v = 0; v < cfg.vocab_size; ++v) {
        float x = logits[v];
        if (x <= bv[k - 1]) continue;
        int j = k - 1;
        while (j > 0 && bv[j - 1] < x) { bv[j] = bv[j - 1]; bi[j] = bi[j - 1]; --j; }
        bv[j] = x; bi[j] = v;
    }
    printf("pos %d of %d:\n", n - 1, n);
    for (int i = 0; i < k && bi[i] >= 0; ++i)
        printf("  %2d. token %-7d logit %.6f%s\n", i + 1, bi[i], (double)bv[i],
               i == 1 ? "" : "");
    if (bi[0] >= 0 && bi[1] >= 0)
        printf("margin top1-top2 = %.6f\n", (double)(bv[0] - bv[1]));
    return 0;
}
