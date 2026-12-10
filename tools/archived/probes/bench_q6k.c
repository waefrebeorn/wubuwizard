/* Scratch probe (NOT shipped): is the Q6_K matvec limited by the format or by the MAC?
 * Same element count down both paths:
 *   A) q6_K_vec_dot      -- existing AVX2 int8 (maddubs) kernel over a q8_K activation, real Q6_K bytes
 *   B) dot_f32_avx2      -- plain AVX2 FMA dot over f32 weights, no format overhead at all
 * If A << B, the 15 GMAC/s the engine sees is a FORMAT cost (dequant/bit-unpack), not a MAC cost.
 * Build: gcc -O3 -mavx2 -mfma -I include -o /tmp/bench_q6k /tmp/bench_q6k.c src/quantized_dot_generic.c -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#include "gguf_reader.h"

void q6_K_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx,
                  const void *vy, size_t by, int nrc);
void quantize_row_q8_K(const float *x, block_q8_K *y, int64_t k);

#define N 2304          /* the wq row length: 9 blocks of 256 */
#define NROWS 4096
#define REPS 12

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + 1e-9 * (double) ts.tv_nsec;
}

static float dot_f32_avx2(const float *a, const float *b, int n) {
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i + 8 <= n; i += 8)
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    float lane[8]; _mm256_storeu_ps(lane, acc);
    float s = 0.f;
    for (int i = 0; i < 8; ++i) s += lane[i];
    return s;
}

int main(void) {
    const int nb = N / 256;                    /* 9 */
    const size_t row_bytes = (size_t) nb * 210; /* Q6_K block is 210 bytes */
    unsigned char *w = (unsigned char *) malloc(row_bytes * NROWS);
    float *wf = (float *) malloc(sizeof(float) * (size_t) N * NROWS);
    float *act = (float *) malloc(sizeof(float) * N);
    block_q8_K *q8 = (block_q8_K *) malloc(sizeof(block_q8_K) * (size_t) nb);
    if (!w || !wf || !act || !q8) { printf("alloc failed\n"); return 1; }

    unsigned long long st = 88172645463325252ULL;
    for (size_t i = 0; i < row_bytes * NROWS; ++i) {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        w[i] = (unsigned char) (st & 0xFF);
    }
    for (int r = 0; r < NROWS; ++r) {          /* d = 1.0 in fp16 at the block tail, plausible scales */
        for (int b = 0; b < nb; ++b) {
            unsigned char *blk = w + (size_t) r * row_bytes + (size_t) b * 210;
            blk[208] = 0x00; blk[209] = 0x3C;
            for (int s = 0; s < 16; ++s) blk[192 + s] = (unsigned char) (1 + (s & 7));
        }
    }
    for (int i = 0; i < N; ++i) act[i] = (float) ((i % 17) - 8) * 0.03125f;
    for (size_t i = 0; i < (size_t) N * NROWS; ++i) wf[i] = act[i % N];
    quantize_row_q8_K(act, q8, N);

    double macs = (double) NROWS * (double) N;
    float sink = 0.f;

    /* A: the kernel the engine actually runs */
    double t0 = now_s();
    for (int r = 0; r < REPS; ++r)
        for (int i = 0; i < NROWS; ++i) {
            float v = 0.f;
            q6_K_vec_dot(N, &v, 0, w + (size_t) i * row_bytes, 0, q8, 0, 1);
            sink += v;
        }
    double ta = now_s() - t0;

    /* B: no format, no dequant -- the MAC ceiling on this core */
    t0 = now_s();
    for (int r = 0; r < REPS; ++r)
        for (int i = 0; i < NROWS; ++i)
            sink += dot_f32_avx2(wf + (size_t) i * N, act, N);
    double tb = now_s() - t0;

    printf("sink=%.3f (prevents elision)\n", sink);
    printf("A q6_K_vec_dot  : %8.3f s  %6.2f GMAC/s  %7.3f ms/row\n", ta, macs * REPS / ta / 1e9, ta / (REPS * (double) NROWS) * 1e3);
    printf("B f32 AVX2 dot  : %8.3f s  %6.2f GMAC/s  %7.3f ms/row\n", tb, macs * REPS / tb / 1e9, tb / (REPS * (double) NROWS) * 1e3);
    printf("format overhead : A is %.2fx slower than the MAC ceiling (single thread)\n", ta / tb);
    printf("weights read    : %.2f GB per pass (Q6_K %.1f B/elem vs f32 4 B/elem)\n",
           (double) row_bytes * NROWS / 1e9, (double) row_bytes / N);
    free(w); free(wf); free(act); free(q8);
    return 0;
}

/* Probes only: quantized_dot_generic.c references these from paths this bench never calls. */
int gguf_block_elems(int t) { return t == 14 ? 256 : 1; }
int gguf_block_bytes(int t) { return t == 14 ? 210 : 4; }
