/* batch_parity -- prove the loop inversion before it goes near the engine.
 *
 * The measured bug: prefill is token-major, so a 256-token chunk walks the whole weight set 256 times -- 841.4 GB moved where a batched
 * order moves 7.9 GB (107x), which is why 100k tokens estimates at 95 minutes while Maya does 1,349 tok/s. The fix is to put the output-row
 * block outside and the tokens inside, so each weight row is read once and used nt times.
 *
 * This checks the two orders produce the same answers, and measures both. Real shapes: n_out=3072, n_in=2304, nt=64 (a decode-sized chunk).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

int main(void)
{
    const int n_out = 3072, n_in = 2304, nt = 64;
    const size_t nw = (size_t) n_out * n_in, nx = (size_t) nt * n_in, ny = (size_t) nt * n_out;
    float *W = malloc(nw * sizeof(float)), *X = malloc(nx * sizeof(float));
    float *Y1 = malloc(ny * sizeof(float)), *Y2 = malloc(ny * sizeof(float));
    srand(1234);
    for (size_t i = 0; i < nw; ++i) W[i] = (float) ((rand() % 2001) - 1000) / 1000.0f;
    for (size_t i = 0; i < nx; ++i) X[i] = (float) ((rand() % 2001) - 1000) / 1000.0f;

    /* order A: token-major (what the engine does today) */
    double t0 = now();
    for (int i = 0; i < nt; ++i) {
        const float *x = X + (size_t) i * n_in;
        float *y = Y1 + (size_t) i * n_out;
        for (int o = 0; o < n_out; ++o) {
            const float *w = W + (size_t) o * n_in;
            float acc = 0.0f;
            for (int k = 0; k < n_in; ++k) acc += w[k] * x[k];
            y[o] = acc;
        }
    }
    const double ta = now() - t0;

    /* order B: row-block major, tokens inside -- each W row read once, used nt times */
    t0 = now();
    for (int o = 0; o < n_out; ++o) {
        const float *w = W + (size_t) o * n_in;
        for (int i = 0; i < nt; ++i) {
            const float *x = X + (size_t) i * n_in;
            float acc = 0.0f;
            for (int k = 0; k < n_in; ++k) acc += w[k] * x[k];
            Y2[(size_t) i * n_out + o] = acc;
        }
    }
    const double tb = now() - t0;

    double worst = 0.0;
    for (size_t i = 0; i < ny; ++i) { double d = fabs((double) Y1[i] - (double) Y2[i]); if (d > worst) worst = d; }

    const double gb_a = (double) nw * nt * 4.0 / 1e9, gb_b = (double) nw * 4.0 / 1e9;
    printf("token-major : %7.3f s   %.2f GB moved   %.1f GB/s\n", ta, gb_a, gb_a / ta);
    printf("row-batched : %7.3f s   %.2f GB moved   %.1f GB/s\n", tb, gb_b, gb_b / tb);
    printf("max|A-B|    : %.3g   %s\n", worst, worst < 1e-3 ? "IDENTICAL ARITHMETIC" : "MISMATCH");
    printf("traffic cut : %.0fx   speed-up (single thread, cache-resident): %.2fx\n", gb_a / gb_b, ta / tb);
    printf("projected for 256-token prefill: 841.4 GB -> %.1f GB\n", 841.4 / (gb_a / gb_b));
    return worst < 1e-3 ? 0 : 1;
}
