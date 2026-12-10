/* act_quant_bench -- time the activation quantisers on the shapes the engine actually issues at decode.
 *
 * WHY: the IN2_R8 split inside the ty8 fast path reports 17.6 us of every 98 us call inside
 * in2_q8_0_quantise for 2304 floats, which would be 7.6 ns per float -- about 30 cycles each, for two
 * passes of a 32-wide loop. Either the quantiser is pathological or the in-engine timer is lying. This
 * bench answers that with no engine, no model and no threads.
 *
 *   act_quant_bench [ITERS] [N]
 */
#include "wubu_iq2q8.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>

static double now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv)
{
    const int iters = (argc > 1) ? atoi(argv[1]) : 200000;
    const int n     = (argc > 2) ? atoi(argv[2]) : 2304;
    if (n % 32) { fprintf(stderr, "n must be a multiple of 32\n"); return 2; }

    float *x = calloc((size_t)n, sizeof(float));
    in2_q8_0_blk *out = calloc((size_t)n / 32, sizeof(in2_q8_0_blk));
    if (!x || !out) return 1;
    for (int i = 0; i < n; ++i) x[i] = (float)((i % 97) - 48) / 48.0f;

    const int ng = n / 32;
    /* warmup */
    for (int i = 0; i < 1000; ++i) in2_q8_0_quantise(x, ng, out);

    double best = 1e30, sum = 0.0;
    for (int it = 0; it < iters; ++it) {
        const double t0 = now();
        in2_q8_0_quantise(x, ng, out);
        const double dt = now() - t0;
        if (dt < best) best = dt;
        sum += dt;
        /* keep the compiler honest: consume the result */
        if (out[it % ng].qs[0] == 123) { x[0] += 1e-9f; }
    }
    printf("q8_0 n=%d blocks=%d  best %.3f us  mean %.3f us  (%.2f ns/float)\n",
           n, ng, best * 1e6, sum / iters * 1e6, best * 1e9 / (double)n);
    return 0;
}
