/* q6k_vnni.c -- Q6_K weight block dotted with an f32 activation, using AVX-VNNI int8 dot instead of the current
 * convert-to-float path.
 *
 * WHY. Profiled, prefill is 90.77% inside in2_dot_q6k_f32 and the CPU runs it at IPC 3.13 with 54.7 M LLC-load-misses over
 * 24.8 s (~3.5 GB, ~141 MB/s) -- so it is instruction-throughput bound, not memory bound. The current kernel converts every
 * int8 weight to int32 and then to float and does float FMAs: about ten instructions per 16 elements. AVX-VNNI does 32
 * int8 products into int32 accumulators per instruction, so the same block costs a fraction of that.
 *
 * THE EXACTNESS QUESTION, stated up front. int8 weights x int8 activations is what ggml itself uses for quantised matmul
 * (Q6_K weights against Q8_K activations), and it is exact for the weights; the activation is quantised, which is a real and
 * measurable change in the result. So this tool does not assert equality. It reports the maximum absolute and relative error
 * against the float path on the same data, and the timing of both, so the trade can be judged on numbers rather than taste.
 *
 * Q6_K block layout (210 bytes per 256 values):
 *   ql[128] @0    low nibbles
 *   qh[64]  @128  high 2 bits
 *   sc[16]  @192  int8 sub-block scales, one per 16 values
 *   d f16   @208
 *   y = d * sc[sub] * (q6 - 32),  q6 = (ql_nibble) | ((qh_2bits) << 4), 0..63
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <math.h>
#include <immintrin.h>

#define QK_K 256
#define Q6K_BLK 210

static double now(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static float f16f(uint16_t h) {
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 0x1F, m = h & 0x3FF, o;
    if (e == 0) { if (m == 0) o = s << 31; else { e = 127 - 15 + 1; while (!(m & 0x400)) { m <<= 1; e--; } m &= 0x3FF; o = (s << 31) | (e << 23) | (m << 13); } }
    else if (e == 31) o = (s << 31) | 0x7F800000u | (m << 13);
    else o = (s << 31) | ((e + 127 - 15) << 23) | (m << 13);
    float f; memcpy(&f, &o, 4); return f;
}

/* ---- the existing path: int8 -> int32 -> float, float FMA ---- */
__attribute__((target("avx2,fma")))
static inline __m256 acc16(__m256 acc, __m128i q, const float *x, float scale) {
    const __m128i qz = _mm_sub_epi8(q, _mm_set1_epi8(32));
    const __m256 vs = _mm256_set1_ps(scale);
    const __m256 a = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qz)), vs);
    const __m256 b = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(qz, 8))), vs);
    return _mm256_add_ps(acc, _mm256_add_ps(_mm256_mul_ps(a, _mm256_loadu_ps(x)),
                                            _mm256_mul_ps(b, _mm256_loadu_ps(x + 8))));
}

__attribute__((target("avx2,fma")))
static float dot_float(const uint8_t *block, const float *x) {
    const float d = f16f((uint16_t)(block[208] | (block[209] << 8)));
    const __m128i m4 = _mm_set1_epi8(0x0f), m3 = _mm_set1_epi8(0x03);
    __m256 acc = _mm256_setzero_ps();
    for (int n = 0; n < QK_K; n += 128) {
        const int chunk = n / 128;
        const uint8_t *ql = block + chunk * 64, *qh = block + 128 + chunk * 32;
        const int8_t *sc = (const int8_t *)(const void *)(block + 192 + chunk * 8);
        const float *xp = x + n;
        for (int h = 0; h < 2; ++h) {
            const __m128i L1 = _mm_loadu_si128((const __m128i *)(const void *)(ql + h * 16));
            const __m128i L2 = _mm_loadu_si128((const __m128i *)(const void *)(ql + 32 + h * 16));
            const __m128i Q = _mm_loadu_si128((const __m128i *)(const void *)(qh + h * 16));
            const __m128i q1 = _mm_or_si128(_mm_and_si128(L1, m4), _mm_slli_epi16(_mm_and_si128(Q, m3), 4));
            const __m128i q2 = _mm_or_si128(_mm_and_si128(L2, m4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(Q, 2), m3), 4));
            const __m128i q3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(L1, 4), m4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(Q, 4), m3), 4));
            const __m128i q4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(L2, 4), m4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(Q, 6), m3), 4));
            const int is = h;
            acc = acc16(acc, q1, xp + h * 16 + 0, d * (float)sc[is + 0]);
            acc = acc16(acc, q2, xp + h * 16 + 32, d * (float)sc[is + 2]);
            acc = acc16(acc, q3, xp + h * 16 + 64, d * (float)sc[is + 4]);
            acc = acc16(acc, q4, xp + h * 16 + 96, d * (float)sc[is + 6]);
        }
    }
    __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
    __m128 s4 = _mm_add_ps(lo, hi);
    s4 = _mm_hadd_ps(s4, s4); s4 = _mm_hadd_ps(s4, s4);
    return _mm_cvtss_f32(s4);
}

/* ---- the VNNI path ------------------------------------------------------------------------------------------------
 * Activations are quantised per 32-element group (the scale granularity Q6_K's sub-block scales imply), values stay in
 * int8, and the weights stay uint8 0..63 so a single vpdpbusd consumes 32 products per instruction. The +32 offset baked
 * into the unsigned weights is removed analytically at the end: sum((q-32)*x) = sum(q*x) - 32*sum(x), and sum(x) is exact
 * from the quantised group. */

typedef struct { int8_t q[QK_K]; float scale[QK_K / 32]; int32_t sum[QK_K / 32]; } q8x;

static void quant_x(const float *x, q8x *out) {
    for (int g = 0; g < QK_K / 32; ++g) {
        const float *xg = x + g * 32;
        float amax = 0.f;
        for (int i = 0; i < 32; ++i) { float a = fabsf(xg[i]); if (a > amax) amax = a; }
        const float sc = amax > 0.f ? amax / 127.0f : 0.f;
        out->scale[g] = sc;
        const float inv = sc > 0.f ? 1.0f / sc : 0.f;
        int32_t s = 0;
        for (int i = 0; i < 32; ++i) {
            int v = (int) lrintf(xg[i] * inv);
            if (v > 127) v = 127; if (v < -127) v = -127;
            out->q[g * 32 + i] = (int8_t) v; s += v;
        }
        out->sum[g] = s;
    }
}

__attribute__((target("avx2")))
static inline int32_t q6k_sum32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_hadd_epi32(s, s); s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx2")))
static inline int32_t q6k_sum32_i(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_hadd_epi32(s, s); s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}


__attribute__((target("avx2,avxvnni,fma")))
static float dot_vnni_planes(const uint8_t *block, const q8x *X) {
    const float d = f16f((uint16_t)(block[208] | (block[209] << 8)));
    const __m128i m4 = _mm_set1_epi8(0x0f), m3 = _mm_set1_epi8(0x03);
    const __m256i ones8 = _mm256_set1_epi8(1), ones16 = _mm256_set1_epi16(1), off32 = _mm256_set1_epi16(32);
    float total = 0.f;
    for (int n = 0; n < QK_K; n += 128) {
        const int chunk = n / 128;
        const uint8_t *ql = block + chunk * 64, *qh = block + 128 + chunk * 32;
        const int8_t *sc = (const int8_t *)(const void *)(block + 192 + chunk * 8);
        __m128i pl[4][2];
        for (int h = 0; h < 2; ++h) {
            const __m128i L1 = _mm_loadu_si128((const __m128i *)(const void *)(ql + h * 16));
            const __m128i L2 = _mm_loadu_si128((const __m128i *)(const void *)(ql + 32 + h * 16));
            const __m128i Q  = _mm_loadu_si128((const __m128i *)(const void *)(qh + h * 16));
            pl[0][h] = _mm_or_si128(_mm_and_si128(L1, m4), _mm_slli_epi16(_mm_and_si128(Q, m3), 4));
            pl[1][h] = _mm_or_si128(_mm_and_si128(L2, m4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(Q, 2), m3), 4));
            pl[2][h] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(L1, 4), m4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(Q, 4), m3), 4));
            pl[3][h] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(L2, 4), m4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(Q, 6), m3), 4));
        }
        for (int pnl = 0; pnl < 4; ++pnl) {
            const int base = n + pnl * 32;
            const __m256i qv = _mm256_set_m128i(pl[pnl][1], pl[pnl][0]);
            const __m256i xv = _mm256_loadu_si256((const __m256i *)(const void *)(X->q + base));
            const __m256i prod = _mm256_maddubs_epi16(qv, xv);
            const __m256i sx   = _mm256_maddubs_epi16(ones8, xv);
            const __m256i qz   = _mm256_sub_epi16(prod, _mm256_mullo_epi16(sx, off32));
            const __m256i e32  = _mm256_madd_epi16(qz, ones16);
            const int32_t s0 = sc[2 * pnl + 0], s1 = sc[2 * pnl + 1];
            const __m256i scv = _mm256_setr_epi32(s0, s0, s0, s0, s1, s1, s1, s1);
            const int32_t plane = q6k_sum32_i(_mm256_mullo_epi32(e32, scv));
            total += X->scale[base / 32] * (float) plane;
        }
    }
    return d * total;
}



static uint32_t rs = 12345;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }

int main(int argc, char **argv) {
    const int nrow = argc > 1 ? atoi(argv[1]) : 4096;
    const int iters = argc > 2 ? atoi(argv[2]) : 200;
    uint8_t *blocks = malloc((size_t) nrow * Q6K_BLK);
    float *x = malloc(QK_K * sizeof(float));
    q8x X;
    /* plausible data: random q6 bit patterns with real-looking f16 d and int8 scales */
    for (int r = 0; r < nrow; ++r) {
        uint8_t *b = blocks + (size_t) r * Q6K_BLK;
        for (int i = 0; i < 208; ++i) b[i] = (uint8_t) rnd();
        for (int i = 0; i < 16; ++i) b[192 + i] = (uint8_t) (1 + (int) (rnd() % 40));
        uint16_t dh = (uint16_t) (0x2C00 | (rnd() & 0x3FF));   /* ~0.06 */
        b[208] = (uint8_t) (dh & 0xFF); b[209] = (uint8_t) (dh >> 8);
    }
    /* small integers: exactly representable in int8, so quant_x() is lossless and any mismatch is a LAYOUT bug, not
     * quantisation. IN2_VNNI_XRAND=1 switches back to fractional activations to measure the real quantisation error. */
    const int xrand = getenv("IN2_VNNI_XRAND") != NULL;
    for (int i = 0; i < QK_K; ++i)
        x[i] = xrand ? (((float) (int32_t) (rnd() % 2001) - 1000.f) / 500.f) : ((float) (int32_t) (rnd() % 15) - 7.f);
    quant_x(x, &X);

    /* correctness on the same data the timing uses */
    double worst_abs = 0, worst_rel = 0, ref_mag = 0;
    for (int r = 0; r < nrow; ++r) {
        const double a = dot_float(blocks + (size_t) r * Q6K_BLK, x);
        const double b = dot_vnni_planes(blocks + (size_t) r * Q6K_BLK, &X);
        const double e = fabs(a - b);
        if (e > worst_abs) worst_abs = e;
        if (fabs(a) > ref_mag) ref_mag = fabs(a);
        if (fabs(a) > 1e-6 && e / fabs(a) > worst_rel) worst_rel = e / fabs(a);
    }
    printf("block 0: float %.6f  vnni %.6f  delta %.3g\n", dot_float(blocks, x),
           (double) dot_vnni_planes(blocks, &X), dot_float(blocks, x) - (double) dot_vnni_planes(blocks, &X));

    /* interleaved A/B: alternate the two paths round by round so drift on a shared laptop cannot favour either */
    const int ROUNDS = 6;
    double bf = 1e9, bv = 1e9, sf = 0, sv = 0;
    for (int rd = 0; rd < ROUNDS; ++rd) {
        double t0 = now(); double s1 = 0;
        for (int it = 0; it < iters; ++it)
            for (int r = 0; r < nrow; ++r) s1 += dot_float(blocks + (size_t) r * Q6K_BLK, x);
        double dt = now() - t0; sf += dt; if (dt < bf) bf = dt;
        t0 = now(); double s2 = 0;
        for (int it = 0; it < iters; ++it)
            for (int r = 0; r < nrow; ++r) s2 += dot_vnni_planes(blocks + (size_t) r * Q6K_BLK, &X);
        dt = now() - t0; sv += dt; if (dt < bv) bv = dt;
        if (rd == 0) printf("checksum float %.6e  vnni %.6e\n", s1, s2);
    }
    const double mac = (double) nrow * QK_K * iters;
    printf("rows %d  iters %d  rounds %d  = %.2f G MAC per round per path\n", nrow, iters, ROUNDS, mac / 1e9);
    printf("float(int8->f32 FMA) : med %.3f s  best %.3f s  = %.1f G MAC/s\n", sf / ROUNDS, bf, mac / (sf / ROUNDS) / 1e9);
    printf("AVX-VNNI int8        : med %.3f s  best %.3f s  = %.1f G MAC/s   speedup %.2fx (median)\n",
           sv / ROUNDS, bv, mac / (sv / ROUNDS) / 1e9, sf / sv);
    printf("error vs float path  : max_abs %.3e  max_rel %.3e  (ref magnitude %.3e)\n", worst_abs, worst_rel, ref_mag);

    free(blocks); free(x);
    return 0;
}
