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

    extern double in2_wall_now(void);
    const double _lt0 = in2_wall_now();
    gguf_ctx *ctx = gguf_open(argv[1]);
    if (!ctx) { fprintf(stderr, "open failed\n"); return 1; }
    wubu_inkling2_cfg_t cfg;
    extern double in2_wall_now(void);
    const double _pr0 = in2_wall_now();
    int rc = wubu_inkling2_probe(ctx, &cfg);
    const double _pr1 = in2_wall_now();
    if (rc != WUBU_INKLING2_OK) { fprintf(stderr, "probe failed rc=%d\n", rc); return 1; }
    if (getenv("IN2_LOADTIME")) fprintf(stderr, "PROBE %.3f s\n", _pr1 - _pr0);

    wubu_inkling2_model_t *m = calloc(1, sizeof *m);
    if (!m) return 1;
    const double _lt1 = in2_wall_now();
    rc = wubu_inkling2_load(ctx, &cfg, m);
    if (rc != WUBU_INKLING2_OK) { fprintf(stderr, "load failed rc=%d\n", rc); return 1; }
    const double _lt2 = in2_wall_now();
    if (getenv("IN2_LOADTIME"))
        fprintf(stderr, "LOAD open=%.3f s  load=%.3f s\n", _lt1 - _lt0, _lt2 - _lt1);

    float *h = calloc((size_t)cfg.d_model, sizeof(float));
    float *logits = calloc((size_t)cfg.vocab_size, sizeof(float));
    if (!h || !logits) { fprintf(stderr, "oom\n"); return 1; }

    /* Feed the whole sequence one token at a time; the logits at each position are what the next token is
     * predicted from, so report all of them -- a single position says "diverges", the profile says where. */
    float *all = calloc((size_t)n * (size_t)cfg.vocab_size, sizeof(float));
    if (!all) { fprintf(stderr, "oom\n"); return 1; }
    if (getenv("IN2_NO_KV")) {
        /* Full-recompute path (no KV cache): the engine is driven per-token elsewhere, but a per-token
         * recompute reads the prefix K/V out of bounds (kv_pos0==pos0). Batch the whole sequence in one
         * pass so the layer rebuilds K/V in fp32 for every position and attention reads k[j-0] validly.
         * The batched forward writes n*d_model hidden states, so its h buffer must be n*d_model -- the
         * single-token h below is only d_model and overflows (ASAN heap-buffer-overflow in in2_rmsnorm). */
        float *hb = calloc((size_t)n * (size_t)cfg.d_model, sizeof(float));
        if (!hb) { fprintf(stderr, "oom hb\n"); return 1; }
        /* Fill ALL positions' logits, not just pos n_tok-1: the engine writes one position unless
         * in2_set_logits_all() points it at an n_tok*vocab buffer (tools/in2_logits.c batched recompute). */
        in2_set_logits_all(all);
        rc = in2_forward_at(ctx, m, &cfg, toks, n, 0, hb, all);
        free(hb);
        in2_set_logits_all(NULL);
        if (rc != WUBU_INKLING2_OK) { fprintf(stderr, "forward rc=%d (batched recompute)\n", rc); return 1; }
    } else {
        for (int i = 0; i < n; ++i) {
            rc = in2_forward_at(ctx, m, &cfg, &toks[i], 1, i, h, logits);
            if (rc != WUBU_INKLING2_OK) { fprintf(stderr, "forward rc=%d at %d\n", rc, i); return 1; }
            memcpy(all + (size_t)i * (size_t)cfg.vocab_size, logits, (size_t)cfg.vocab_size * sizeof(float));
        }
    }

    /* Full-vector dump for zero-tolerance parity work: top-k printing cannot be compared against an oracle, because
     * a log-softmax needs the whole row. Raw float32, positions contiguous, so the oracle side can do the rest. */
    if (getenv("IN2_DUMP_LOGITS")) {
        const char *dp = getenv("IN2_DUMP_LOGITS");
        FILE *df = fopen(dp, "wb");
        if (df) {
            fwrite(all, sizeof(float), (size_t)n * (size_t)cfg.vocab_size, df);
            fclose(df);
            fprintf(stderr, "dumped %d x %d logits to %s\n", n, cfg.vocab_size, dp);
        } else {
            fprintf(stderr, "could not open %s for logits dump\n", dp);
        }
    }

    for (int p = 0; p < n; ++p) {
        const float *row = all + (size_t)p * (size_t)cfg.vocab_size;
        int *bi = calloc((size_t)k, sizeof(int));
        float *bv = calloc((size_t)k, sizeof(float));
        if (!bi || !bv) { fprintf(stderr, "oom\n"); return 1; }
        for (int i = 0; i < k; ++i) { bi[i] = -1; bv[i] = -3.4e38f; }
        for (int v = 0; v < cfg.vocab_size; ++v) {
            float x = row[v];
            if (x <= bv[k - 1]) continue;
            int j = k - 1;
            while (j > 0 && bv[j - 1] < x) { bv[j] = bv[j - 1]; bi[j] = bi[j - 1]; --j; }
            bv[j] = x; bi[j] = v;
        }
        printf("pos %d:", p);
        for (int i = 0; i < k && bi[i] >= 0; ++i)
            printf(" %d:%.4f", bi[i], (double)bv[i]);
        if (bi[0] >= 0 && bi[1] >= 0)
            printf("   margin=%.4f", (double)(bv[0] - bv[1]));
        printf("\n");
        free(bi); free(bv);
    }
    return 0;
}
