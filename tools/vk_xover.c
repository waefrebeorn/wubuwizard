/* vk_xover.c -- how many activations must a dispatch carry before the RTX 5050 beats the CPU dot kernel?
 *
 * The lane is currently called once per (projection, token): nn = 1. That is the worst possible shape for a GPU -- the
 * dispatch latency (measured 53 us round trip) dwarfs the arithmetic (a 2048-wide Q6_K GEMV is ~2.5 M MACs, ~30 us on
 * one core). The card only wins when ONE dispatch carries many activations, which is exactly what prefill does and what
 * our prefill does not do (it walks tokens one at a time).
 *
 * This probe measures, in C, the same Q6_K tensor at nn = 1, 8, 64, 256, 1024, so the crossover is a number instead of
 * an opinion. Weights are synthetic Q6_K blocks with a fixed tensor id, so the residency cache uploads once and every
 * timing after that is dispatch + execute only.
 *
 * Run: ./vk_xover [rows] [n_in]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

extern int wubu_vk_matvec(long long tensor_id, const void *rows, int ty, int n_rows, int n_in, const float *x, float *y);
extern int wubu_vk_matvec_multi(long long tensor_id, const void *rows, int ty, int n_rows, int n_in,
                                const float *X, int nn, float *Y);
extern float in2_dot_q6k_f32(const unsigned char *row, const float *x, int n_in);
extern int wubu_vk_matvec_bt(long long tensor_id, const void *rows, int ty, int n_rows, int n_in,
                             const float *X, int nn, float *Y);

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + 1e-9 * (double) ts.tv_nsec;
}

int main(int argc, char **argv)
{
    const int n_rows = argc > 1 ? atoi(argv[1]) : 12288;   /* attn_qkv_gate width */
    const int n_in   = argc > 2 ? atoi(argv[2]) : 2048;    /* n_embd */
    const int nblk = n_in / 256, nn_max = 1024;
    if (n_in % 256) { fprintf(stderr, "n_in must be a multiple of 256\n"); return 2; }

    /* synthetic Q6_K: 210 bytes per 256 weights */
    const size_t wbytes = (size_t) n_rows * nblk * 210;
    unsigned char *w = malloc(wbytes);
    if (!w) { fprintf(stderr, "alloc %zu MB failed\n", wbytes >> 20); return 2; }
    srand(9);
    for (size_t i = 0; i < wbytes; ++i) w[i] = (unsigned char) (rand() & 0xff);
    /* scales must be finite: Q6_K keeps fp16 d at the end of each block; set them sanely */
    for (size_t b = 0; b < (size_t) n_rows * nblk; ++b) {
        unsigned short h = 0x2000;                       /* ~0.0156 as fp16 */
        memcpy(w + b * 210 + 208, &h, 2);
        /* scales MUST be non-zero: with all-zero 6-bit scales every weight is zero and any comparison measures nothing.
         * These are the real Q6_K 6-bit signed scales, range -32..31, one per 32 weights. */
        for (int s = 0; s < 16; ++s) {
            int sc = (int) (rand() % 63) - 31;
            if (sc == 0) sc = 17;
            /* Q6_K block = ql[128] + qh[64] + scales[16] + d[2]: scales live at 192..207, d at 208..209.
             * Writing them at 200 (as this generator first did) clobbers d and the next block. */
            w[b * 210 + 192 + s] = (unsigned char) (signed char) sc;
        }
    }

    float *X = calloc((size_t) nn_max * n_in, 4), *Y = calloc((size_t) nn_max * n_rows, 4);
    for (int i = 0; i < nn_max * n_in; ++i) X[i] = (float) ((rand() / (double) RAND_MAX) * 2.0 - 1.0);

    printf("Q6_K %dx%d  weights %.1f MB\n", n_rows, n_in, (double) wbytes / 1048576.0);
    const int nns[] = { 1, 8, 64, 256, 1024 };
    for (size_t k = 0; k < sizeof(nns) / sizeof(nns[0]); ++k) {
        const int nn = nns[k];
        /* warm: first call uploads */
        if (!wubu_vk_matvec_multi(0x5150, w, 14, n_rows, n_in, X, nn, Y)) {
            printf("nn=%4d  lane declined (ty=14 unsupported or no device)\n", nn);
            continue;
        }
        const int reps = nn <= 8 ? 20 : (nn <= 64 ? 8 : 3);
        double best = 1e9;
        for (int r = 0; r < reps; ++r) {
            const double t0 = now_s();
            wubu_vk_matvec_multi(0x5150, w, 14, n_rows, n_in, X, nn, Y);
            const double dt = now_s() - t0;
            if (dt < best) best = dt;
        }
        printf("nn=%4d  %8.3f ms  %7.1f us/activation  %8.1f tok/s equivalent\n",
               nn, best * 1e3, best * 1e6 / nn, nn / best);
    }
    /* single-token entry, for the shape the model actually uses today */
    {
        const int reps = 20; double best = 1e9;
        for (int r = 0; r < reps; ++r) {
            const double t0 = now_s();
            wubu_vk_matvec(0x5151, w, 14, n_rows, n_in, X, Y);
            const double dt = now_s() - t0;
            if (dt < best) best = dt;
        }
        printf("wubu_vk_matvec (nn=1 path) %8.1f us/call  = %8.1f tok/s equivalent\n", best * 1e6, 1.0 / best);
    }
    /* NOTE: a device-side sum(x) variant (q8_gemm_lsx.comp) was built, measured and DELETED. It removed the host's
     * 128-float write but added a shared-memory fill plus a barrier per dispatch: 222.9 us against 165.8 us for the same
     * dispatch, and it did not even reproduce the host result. The host touch it removed was never the cost. */
    /* ---- WEIGHT-STATIONARY TILE: 8 activations, one weight load, against 8 separate dispatches ---- */
    {
        const int nn = 8;
        float *Y1 = calloc((size_t) nn * n_rows, 4), *Y2 = calloc((size_t) nn * n_rows, 4);
        unsetenv("IN2_K_GPU");
        int ok1 = 1;
        for (int t = 0; t < nn; ++t)
            if (!wubu_vk_matvec(0x5160, w, 14, n_rows, n_in, X + (size_t) t * n_in, Y1 + (size_t) t * n_rows)) ok1 = 0;
        const int ok2 = wubu_vk_matvec_bt(0x5161, w, 14, n_rows, n_in, X, nn, Y2);
        if (ok1 && ok2) {
            double worst = 0.0, scale = 0.0;
            for (size_t i = 0; i < (size_t) nn * n_rows; ++i) {
                const double d = fabs((double) Y1[i] - (double) Y2[i]);
                if (d > worst) worst = d;
                if (fabs((double) Y1[i]) > scale) scale = fabs((double) Y1[i]);
            }
            printf("tile parity vs 8 dispatches: max abs %.3e scale %.3e rel %.3e %s\n", worst, scale,
                   scale > 0 ? worst / scale : 0.0, worst == 0.0 ? "(bit-exact)" : "");
        } else printf("tile: declined (sep=%d tiled=%d)\n", ok1, ok2);

        /* INTERLEAVED, because sequential runs drift with card temperature: the SAME binary measured 83.5 us and then
         * 100.9 us on back-to-back runs. Alternating the two shapes inside one loop gives a ratio that survives that. */
        if (ok1 && ok2) {
            double ss[9], st[9];
            for (int r = 0; r < 9; ++r) {
                const double t0 = now_s();
                for (int t = 0; t < nn; ++t)
                    wubu_vk_matvec(0x5162, w, 14, n_rows, n_in, X + (size_t) t * n_in, Y1 + (size_t) t * n_rows);
                ss[r] = now_s() - t0;
                const double t1 = now_s();
                wubu_vk_matvec_bt(0x5162, w, 14, n_rows, n_in, X, nn, Y2);
                st[r] = now_s() - t1;
            }
            int cmp(const void *a, const void *b) { double x = *(const double *) a, y = *(const double *) b; return (x > y) - (x < y); }
            qsort(ss, 9, sizeof(double), cmp); qsort(st, 9, sizeof(double), cmp);
            int wins = 0;
            for (int r = 0; r < 9; ++r) if (st[r] < ss[r]) ++wins;
            printf("8 separate dispatches : med %6.1f us/activation\n", ss[4] * 1e6 / nn);
            printf("one tiled dispatch    : med %6.1f us/activation   (%.2fx, wins %d/9)\n",
                   st[4] * 1e6 / nn, ss[4] / st[4], wins);
        }
        /* ---- AGAINST THE CPU ORACLE, on the same bytes ------------------------------------------------------
         * Until now the probe only compared the card against ITSELF (tile vs eight dispatches), which cannot detect a
         * systematic error. in2_dot_q6k_f32 is the exact function the CPU path calls, so this is a real oracle test --
         * and gguf_reader.c links into the probe, so the oracle is the tree's own code, not a reimplementation. */
        {
            const int prows = n_rows < 512 ? n_rows : 512;
            int exact = 0;
            double worst = 0.0, scale = 0.0, sum_rel = 0.0;
            for (int r = 0; r < prows; ++r) {
                const float ref = in2_dot_q6k_f32(w + (size_t) r * nblk * 210, X, n_in);
                const double d = fabs((double) ref - (double) Y1[r]);
                if (ref == Y1[r]) ++exact;
                if (d > worst) worst = d;
                if (fabs((double) ref) > scale) scale = fabs((double) ref);
                if (ref != 0.0f) sum_rel += d / fabs((double) ref);
            }
            printf("oracle vs card (Q6_K, %d rows): exact %d/%d  max_abs %.3e  scale %.3e  rel %.3e  mean_rel %.3e\n",
                   prows, exact, prows, worst, scale, scale > 0 ? worst / scale : 0.0, sum_rel / prows);
        }
        free(Y1); free(Y2);
    }
    free(w); free(X); free(Y);
    return 0;
}
