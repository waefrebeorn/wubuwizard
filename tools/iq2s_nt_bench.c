/* iq2s_nt_bench.c -- does a multi-token IQ2_S dot pay, and is it bit-exact?
 *
 * The engine calls the expert matvec once per (token, expert), so an 82-byte IQ2_S block's grid decode serves a
 * single dot. This bench measures the same 2304-weight row against 17 activations two ways:
 *   (a) 17 calls of the scalar reference  (what nt=1 dispatch does today)
 *   (b)  1 call of wubu_vec_dot_iq2_s_q8_k_nt  (decode hoisted, tokens folded)
 * and checks max|a[i] - b[i]| == 0, because a numeric win that is not bit-exact cannot cross our oracle gate.
 *
 * Layout is taken from llama/ggml-common.h: block_iq2_s = 2 + 64 + 16 = 82 B, block_q8_K = 4 + 256 + 32 = 292 B.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#define _POSIX_C_SOURCE 200809L

#define QK_K 256
#define NB   9              /* 2304 / 256 */
static const int B_IQ2S = 82, B_Q8K = 292;

int  wubu_vec_dot_iq2_s_q8_k_scalar(int n, float *s, const void *w, const void *q8);
int  wubu_vec_dot_iq2_s_q8_k_nt(int n, float *out, int nt, const void *w, const void *const *q8p);

/* gguf_reader.c owns the production conversion but drags the whole reader's dequant table into the link, so the
 * bench defines the same IEEE-754 half -> float conversion locally. It is a standard identity, not a second copy of
 * project logic: sign/exponent/mantissa with subnormals and infinities. */
float gguf_f16_to_f32(uint16_t h)
{
    const uint32_t s = (uint32_t)(h >> 15) & 1u, e = (uint32_t)(h >> 10) & 0x1fu;
    uint32_t m = (uint32_t) h & 0x3ffu;
    uint32_t f;
    if (e == 0) {
        if (m == 0) f = s << 31;
        else { int sh = 0; while (!(m & 0x400u)) { m <<= 1; ++sh; } m &= 0x3ffu;
               f = (s << 31) | ((uint32_t)(127 - 15 - sh) << 23) | (m << 13); }
    } else if (e == 31) f = (s << 31) | 0x7f800000u | (m << 13);
    else f = (s << 31) | ((e + 127 - 15) << 23) | (m << 13);
    float r; memcpy(&r, &f, 4); return r;
}

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(int argc, char **argv)
{
    const int n_out = argc > 1 ? atoi(argv[1]) : 2304;
    const int nt    = argc > 2 ? atoi(argv[2]) : 17;
    const int iters = argc > 3 ? atoi(argv[3]) : 20;

    const size_t row_bytes = (size_t) NB * B_IQ2S;
    unsigned char *W = malloc(row_bytes * (size_t) n_out);
    unsigned char **A = malloc(sizeof(char *) * (size_t) nt);
    float *ra = calloc((size_t) n_out, sizeof(float)), *rb = calloc((size_t) n_out, sizeof(float));
    float *ptr = malloc(sizeof(float) * (size_t) nt);
    const void **ap = malloc(sizeof(void *) * (size_t) nt);
    if (!W || !A || !ra || !rb || !ptr || !ap) { printf("alloc failed\n"); return 1; }

    srand(12345);
    for (size_t i = 0; i < row_bytes * (size_t) n_out; ++i) W[i] = (unsigned char) (rand() & 0xff);
    /* valid f16 unit scales so the arithmetic is representative */
    for (int r = 0; r < n_out; ++r)
        for (int b = 0; b < NB; ++b) { unsigned char *blk = W + (size_t) r * row_bytes + (size_t) b * B_IQ2S;
                                       blk[0] = 0x00; blk[1] = 0x3C; }   /* f16 1.0 */
    for (int t = 0; t < nt; ++t) {
        unsigned char *y = malloc((size_t) NB * B_Q8K);
        for (size_t i = 0; i < (size_t) NB * B_Q8K; ++i) y[i] = (unsigned char) (rand() & 0xff);
        for (int b = 0; b < NB; ++b) { float d = 1.0f; memcpy(y + (size_t) b * B_Q8K, &d, 4); }
        A[t] = y; ap[t] = y;
    }

    /* (a) scalar, one call per token per row */
    double t0 = now();
    for (int it = 0; it < iters; ++it)
        for (int r = 0; r < n_out; ++r)
            for (int t = 0; t < nt; ++t)
                wubu_vec_dot_iq2_s_q8_k_scalar(n_out ? NB * QK_K : 0, ptr + t, W + (size_t) r * row_bytes, A[t]);
    double ta = now() - t0;
    for (int t = 0; t < nt; ++t) ra[t] = ptr[t];

    /* (b) nt kernel, one call per row */
    t0 = now();
    for (int it = 0; it < iters; ++it)
        for (int r = 0; r < n_out; ++r)
            wubu_vec_dot_iq2_s_q8_k_nt(NB * QK_K, rb, nt, W + (size_t) r * row_bytes, ap);
    double tb = now() - t0;
    (void) ra; (void) rb;

    /* bit-exactness on one row, full nt */
    float *ea = malloc(sizeof(float) * (size_t) nt), *eb = malloc(sizeof(float) * (size_t) nt);
    int bad = 0; float worst = 0.0f;
    for (int t = 0; t < nt; ++t) wubu_vec_dot_iq2_s_q8_k_scalar(NB * QK_K, ea + t, W, A[t]);
    wubu_vec_dot_iq2_s_q8_k_nt(NB * QK_K, eb, nt, W, ap);
    for (int t = 0; t < nt; ++t) { float d = ea[t] - eb[t]; if (d < 0) d = -d; if (d > worst) worst = d; if (d != 0.0f) bad++; }

    const double macs = (double) n_out * 2304.0 * nt * iters;
    printf("IQ2S_NT n_out=%d nt=%d iters=%d\n", n_out, nt, iters);
    printf("  scalar 17x : %.3f s  %.2f GMAC/s\n", ta, macs / ta / 1e9);
    printf("  nt kernel  : %.3f s  %.2f GMAC/s\n", tb, macs / tb / 1e9);
    printf("  speedup    : %.2fx\n", ta / tb);
    printf("  bit-exact  : %s (worst |d| = %.9g, %d of %d differ)\n", bad == 0 ? "YES" : "NO", worst, bad, nt);
    return bad == 0 ? 0 : 2;
}
