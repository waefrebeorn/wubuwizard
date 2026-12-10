/* gpu_iq3xxs_parity.c -- IQ3_XXS group kernel (slot 8) against the tree's own decoder.
 *
 * Builds synthetic IQ3_XXS blocks (fixed-seed PRNG: sane f16 scales, random grid indices/sign codes),
 * dots them with a random activation on the card via wubu_vk_iq_group, and compares against
 * dequantize_iq3_xxs_row + a double-precision dot. The kernel was generated (gen_iq2_shader.py --type iq3xxs)
 * from the same gguf_reader.c tables; this tool is the evidence the generated GLSL matches them.
 *
 * Build: gcc -O2 -mavx2 -mfma -fno-fast-math -Iinclude -Isrc -I. -Illama -o /tmp/gpu_iq3xxs_parity \
 *          tools/gpu_iq3xxs_parity.c src/wubu_vk_lane.c src/gguf_reader.c src/wubu_dequant_fp4.c \
 *          src/wubu_wall.c src/wubu_act_quant.c src/wubu_iq_c11.c src/quantized_dot_generic.c \
 *          src/wubu_dequant_nf4.c src/wubu_k_repack.c src/safetensors_reader.c -lm -lpthread
 * Run:   /tmp/gpu_iq3xxs_parity
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "gguf_reader.h"

extern int wubu_vk_iq_group(long long, const void *, int, int, int, const int *, int, int, const float *, float *);

static unsigned rng_state = 12345u;
static unsigned rnd(void) { rng_state = rng_state * 1664525u + 1013904223u; return rng_state >> 8; }

int main(void) {
    const int K = 2304, N = 512;
    const int nb = K / 256;
    const size_t rb = (size_t) nb * IQ3_XXS_BLOCK_SIZE;
    unsigned char *W = malloc(rb * (size_t) N);
    float *x = malloc((size_t) K * sizeof(float));
    float *row = malloc((size_t) K * sizeof(float));
    float *y = calloc((size_t) N, sizeof(float));
    if (!W || !x || !row || !y) { fprintf(stderr, "alloc fail\n"); return 2; }
    for (int i = 0; i < K; ++i) x[i] = ((int)(rnd() % 2000) - 1000) / 250.0f;
    for (size_t i = 0; i < rb * (size_t) N; i += IQ3_XXS_BLOCK_SIZE) {
        unsigned char *b = W + i;
        /* f16 scale bits for a value in ~[0.001, 0.05]: exponent field 0x2C..0x38 */
        uint16_t h = (uint16_t) (0x2C00u + (rnd() % 0xC00u));
        memcpy(b, &h, 2);
        for (int q = 0; q < 64; ++q) b[2 + q] = (unsigned char) (rnd() & 0xFFu);          /* grid indices */
        for (int a = 0; a < 8; ++a) {                                                      /* aux32 words */
            uint32_t aux = (rnd() & 0x0FFFFFFFu) | ((rnd() & 0xFu) << 28);
            memcpy(b + 66 + 4 * a, &aux, 4);
        }
    }
    int idx[1] = { 0 };
    const int rc = wubu_vk_iq_group(424242, W, GGML_TYPE_IQ3_XXS, N, K, idx, 1, N, x, y);
    if (!rc) { fprintf(stderr, "wubu_vk_iq_group declined (rc=0)\n"); return 3; }
    /* absdot-normalized error: per-element relative error explodes on cancellation rows even when the
     * kernel is exact to float accumulation order. */
    double worst = 0.0; int wi = -1;
    for (int o = 0; o < N; ++o) {
        dequantize_iq3_xxs_row(W + (size_t) o * rb, row, K);
        double ref = 0.0, scale = 0.0;
        for (int i = 0; i < K; ++i) { ref += (double) row[i] * (double) x[i]; scale += fabs((double) row[i] * (double) x[i]); }
        double rel = fabs((double) y[o] - ref) / (scale > 1e-9 ? scale : 1.0);
        if (rel > worst) { worst = rel; wi = o; }
    }
    printf("IQ3XXS_PARITY rc=%d worst_absdot_rel=%.3e at row=%d gpu=%.9g\n", rc, worst, wi, wi >= 0 ? y[wi] : 0.0);
    return worst < 1e-4 ? 0 : 1;
}
