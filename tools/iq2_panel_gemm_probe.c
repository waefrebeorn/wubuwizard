/* iq2_panel_gemm_probe.c -- does the panel actually pay off, and is it the same answer?
 *
 * Two questions, both must pass before this goes near the engine:
 *   1. exact   -- panel GEMM against the tree's own float dequantise-then-dot, on identical (int8) activations
 *   2. faster  -- panel at nt = 1/4/8/16 against the per-token path (dequantise + dot, once per token)
 *
 * The per-token path here mimics what the engine does today: it decodes the block to float for every token. The panel
 * decodes 8 rows once and keeps them as int8. If the panel is not faster at nt >= 8, there is nothing to wire.
 *
 * Build: cc -O2 -mavxvnni -std=c11 -Iinclude -Isrc -Illama -o iq2_panel_gemm_probe \
 *          tools/iq2_panel_gemm_probe.c src/wubu_iq2_panel.c src/dequant_iq2_xxs.c -lm
 */
#define _POSIX_C_SOURCE 199309L
#include "wubu_iq2_panel.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

void dequantize_iq2_xxs_block(const uint8_t *block, float *output);

#define ROWS 8
#define NIN  2304
#define NBLK (NIN / 256)

static double now_s(void)
{
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + 1e-9 * (double) ts.tv_nsec;
}

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;
static uint32_t rnd(void)
{
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17;
    return (uint32_t) (rng_state >> 32);
}

int main(void)
{
    /* 8 rows x 2304 weights of real-shaped IQ2_XXS (66 bytes per 256-weight block, valid zero bytes for d would give 0
     * weights, so set a small fp16 scale per block). */
    const size_t row_bytes = (size_t) NBLK * 66;
    uint8_t *w = (uint8_t *) malloc(row_bytes * ROWS);
    if (!w) { printf("alloc fail\n"); return 1; }
    for (int r = 0; r < ROWS; ++r) {
        for (int b = 0; b < NBLK; ++b) {
            uint8_t *blk = w + (size_t) r * row_bytes + (size_t) b * 66;
            const uint16_t d = (uint16_t) (0x1C00 | (rnd() & 0x3FF));   /* small positive fp16 */
            memcpy(blk, &d, 2);
            for (int i = 2; i < 66; ++i) blk[i] = (uint8_t) rnd();
        }
    }

    const int maxnt = 16;
    float *acts_f = (float *) malloc((size_t) maxnt * NIN * sizeof(float));
    int8_t *acts_q = (int8_t *) malloc((size_t) maxnt * NIN);
    for (int i = 0; i < maxnt * NIN; ++i) {
        const float v = sinf(0.017f * (float) i) * 2.7f + cosf(0.031f * (float) i) * 1.3f;
        float q = v * 16.0f;
        q = q > 127.f ? 127.f : (q < -127.f ? -127.f : q);
        acts_q[i] = (int8_t) q;
        acts_f[i] = ((float) (int8_t) q) / 16.0f;      /* same activations for both paths */
    }

    /* reference: float dequantise then dot, per row per token -- the shape the engine uses today */
    double ref[16][ROWS];
    float tmp[256];
    for (int t = 0; t < maxnt; ++t)
        for (int r = 0; r < ROWS; ++r) {
            double acc = 0;
            for (int b = 0; b < NBLK; ++b) {
                dequantize_iq2_xxs_block(w + (size_t) r * row_bytes + (size_t) b * 66, tmp);
                for (int i = 0; i < 256; ++i) acc += (double) tmp[i] * (double) acts_f[(size_t) t * NIN + (size_t) b * 256 + i];
            }
            ref[t][r] = acc;
        }

    /* panel */
    float got[16][ROWS];
    memset(got, 0, sizeof(got));
    if (in2_iq2_panel_gemm8(w, row_bytes, NIN, acts_q, NIN, maxnt, &got[0][0], ROWS) != 0) {
        printf("panel unavailable (no AVX-VNNI)\n"); return 1;
    }
    double worst = 0, worst_rel = 0;
    for (int t = 0; t < maxnt; ++t)
        for (int r = 0; r < ROWS; ++r) {
            const double d = fabs((double) got[t][r] - ref[t][r]);
            const double rel = d / (fabs(ref[t][r]) > 1e-30 ? fabs(ref[t][r]) : 1.0);
            if (d > worst) worst = d;
            if (rel > worst_rel) worst_rel = rel;
        }
    printf("PARITY panel vs tree float dequant+dot: max|d|=%.3e  worst rel=%.3e\n", worst, worst_rel);

    /* timing: per-token path (dequantise per token) vs panel */
    for (int nt = 1; nt <= 16; nt *= 2) {
        const int reps = 40;
        double t0 = now_s();
        for (int it = 0; it < reps; ++it) {
            double s = 0;
            for (int t = 0; t < nt; ++t)
                for (int r = 0; r < ROWS; ++r)
                    for (int b = 0; b < NBLK; ++b) {
                        dequantize_iq2_xxs_block(w + (size_t) r * row_bytes + (size_t) b * 66, tmp);
                        for (int i = 0; i < 256; ++i) s += (double) tmp[i] * (double) acts_f[(size_t) t * NIN + (size_t) b * 256 + i];
                    }
            if (s == 12345.678) printf(".");
        }
        const double per_tok = (now_s() - t0) / reps;
        t0 = now_s();
        for (int it = 0; it < reps; ++it) {
            float o[16][ROWS]; memset(o, 0, sizeof(o));
            in2_iq2_panel_gemm8(w, row_bytes, NIN, acts_q, NIN, nt, &o[0][0], ROWS);
            if (o[0][0] == 12345.678f) printf(".");
        }
        const double panel = (now_s() - t0) / reps;
        printf("nt=%2d  per-token %.3f ms   panel %.3f ms   %.2fx\n", nt, per_tok * 1e3, panel * 1e3, per_tok / panel);
    }
    return 0;
}
