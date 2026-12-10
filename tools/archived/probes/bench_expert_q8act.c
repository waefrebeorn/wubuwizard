/* bench_expert_q8act.c -- the engine feeds f32 activations to the down-expert dots; the tree already owns q8_0-activation
 * kernels for exactly these two formats (wubu_iq_c11.c: dot1_q2_0 for type 42, dot1_nvfp4 for type 40). This measures
 * the same rows both ways: engine path (dot_row_*, f32 act) against the tree path (wubu_iq_rows1, q8_0 act), single
 * thread, real down_exps shape 1152 x 2304.
 *
 * Speed is only half of it: the two paths quantise the activation differently, so the outputs may not agree to the last
 * digit. That is reported, not hidden -- the wiring decision needs both numbers.
 *
 * Build: gcc -O3 -std=c11 -march=native -fopenmp -I include -o /tmp/bench_expert tools/bench_expert_q8act.c \
 *          src/wubu_iq_c11.c src/wubu_dequant_fp4.c src/wubu_act_quant.c -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include "wubu_iq_c11.h"
#include "wubu_iq2q8.h"
#include "wubu_dequant_fp4.h"

/* wubu_iq_c11.c references the engine's per-type counters; the bench links the kernels without the engine. */
long in2_ty_calls[256];
int  in2_ty_par = 0;
int  in2_ty_depth = 0;
double in2_ty_sec[256];
double in2_hires_now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double) t.tv_sec + 1e-9 * (double) t.tv_nsec;
}

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double) t.tv_sec + 1e-9 * (double) t.tv_nsec;
}

static uint16_t half_of(float f) { return in2_f32_to_f16(f); }

int main(int argc, char **argv)
{
    const int n = 2304, rows = 1152, reps = argc > 1 ? atoi(argv[1]) : 7;
    unsigned long long seed = 99;

    float *x = malloc((size_t) n * sizeof(float));
    for (int i = 0; i < n; ++i) {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        x[i] = (float) ((double) (seed >> 33) / (double) (1ULL << 31) - 1.0);
    }

    /* 72 q8_0 blocks of 32 for a 2304-wide row */
    in2_q8_0_blk *act = malloc(72 * sizeof(in2_q8_0_blk));
    in2_q8_0_quantise(x, 72, act);
    const void *acts[1] = { act };

    float *y_eng = malloc((size_t) rows * sizeof(float));
    float *y_q8  = malloc((size_t) rows * sizeof(float));

    for (int which = 0; which < 2; ++which) {
        const int ty = which ? 40 : 42;
        const int elems = 64;                        /* one NVFP4 / Q2_0 block covers 64 elements */
        const int rb = which ? 36 : 18;              /* 4 scale bytes + 32 qs | fp16 d + 16 packed q2 bytes */
        const size_t row_bytes = (size_t) (n / elems) * (size_t) rb;
        unsigned char *w = malloc(row_bytes * (size_t) rows);
        unsigned long long s2 = 7;
        for (size_t i = 0; i < row_bytes * (size_t) rows; ++i) {
            s2 = s2 * 6364136223846793005ULL + 1442695040888963407ULL;
            w[i] = (unsigned char) (s2 >> 33);
        }
        /* valid positive scales: fp16 d for Q2_0, four UE4M3 bytes for NVFP4 (0x40 == a normal positive value) */
        for (int r = 0; r < rows; ++r) {
            unsigned char *row = w + (size_t) r * row_bytes;
            for (int b = 0; b < n / elems; ++b) {
                unsigned char *blk = row + (size_t) b * rb;
                if (which == 0) { uint16_t h = half_of(0.01f); memcpy(blk, &h, 2); }
                else { memset(blk, 0x40, 4); }
            }
        }

        double best_e = 1e9, best_q = 1e9;
        for (int rep = 0; rep < reps; ++rep) {
            double t0 = now();
            /* engine path, one row at a time, exactly how the branch calls it */
            for (int r = 0; r < rows; ++r) {
                const unsigned char *src = w + (size_t) r * row_bytes;
                if (which == 0) dot_row_q2_0(src, x, n, &y_eng[r]);
                else            dot_row_nvfp4(src, x, n, &y_eng[r]);
            }
            double dt = now() - t0;
            if (dt < best_e) best_e = dt;

            float *outp[1] = { y_q8 };
            t0 = now();
            /* wubu_iq_rows, not rows1: rows1's chain covers 16/17/18/21/29 only, and silently zeroed 40/42 while
             * reporting 50 TB/s -- the same "fast because it did nothing" reading this tree keeps having to catch. */
            wubu_iq_rows(ty, w, row_bytes, n, acts, 1, outp, 0, rows);
            dt = now() - t0;
            if (dt < best_q) best_q = dt;
        }

        double gw = (double) rows * n;
        double rel = 0.0, den = 0.0;
        for (int r = 0; r < rows; ++r) { rel += fabs((double) y_eng[r] - (double) y_q8[r]); den += fabs((double) y_eng[r]); }
        printf("type %d (%s): rows=%d n=%d row_bytes=%zu\n", ty, which ? "NVFP4" : "Q2_0", rows, n, row_bytes);
        printf("  engine f32-act : %.4f s = %.2f G weights/s\n", best_e, gw / best_e / 1e9);
        printf("  tree   q8_0-act: %.4f s = %.2f G weights/s   -> %.2fx\n",
               best_q, gw / best_q / 1e9, best_e / best_q);
        printf("  output agreement: sum|diff|/sum|f32| = %.3e (activation quantisation, not a kernel difference)\n\n",
               den > 0 ? rel / den : 0.0);
        free(w);
    }
    free(x); free(act); free(y_eng); free(y_q8);
    return 0;
}
