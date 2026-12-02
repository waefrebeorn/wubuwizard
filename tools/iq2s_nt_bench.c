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
#include <immintrin.h>
#define _POSIX_C_SOURCE 200809L

#define QK_K 256
#define NB   9              /* 2304 / 256 */
static const int B_IQ2S = 82, B_Q8K = 292;

int  wubu_vec_dot_iq2_s_q8_k_scalar(int n, float *s, const void *w, const void *q8);
const uint64_t *wubu_iq2s_grid_ptr(void);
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


/* ---- dpbusd prototype: same integers, different order of addition ----
 * Per 32-weight group the scalar does  sumi = SUM(q8[j] * grid[j] * (+/-1))  into int32.
 * dpbusd accumulates groups of four u8*i8 products into int32 lanes, so the 32 products land in 8 lanes of 4.
 * sumi1 (grids g0,g1) is lanes 0..3, sumi2 (grids g2,g3) is lanes 4..7. Integer, so the split is recovered exactly.
 * The +/-1 sign is applied to the ACTIVATION (negating an int8 is exact) rather than to the weight.
 */
static int8_t g_sign[256][8];
static void sign_init(void)
{
    for (int v = 0; v < 256; ++v)
        for (int j = 0; j < 8; ++j) g_sign[v][j] = (int8_t)((v & (1 << j)) ? -1 : 1);
}

static void dot_dpbusd_iq2s(float *out, const void *w, const void *q8, int nb)
{
    const unsigned char *x = (const unsigned char *) w;
    const unsigned char *yq = (const unsigned char *) q8;   /* block_q8_K: float d, int8 qs[256], int16 bsums[16] */
    float sumf = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const unsigned char *blk = x + (size_t) i * B_IQ2S;
        const float dx = gguf_f16_to_f32(*(const uint16_t *)(const void *) blk);
        float dy; memcpy(&dy, yq + (size_t) i * B_Q8K, 4);
        const unsigned char *qs = blk + 2;             /* qs[QK_K/4] = 64 bytes */
        const unsigned char *qh = blk + 2 + 64;        /* qh[QK_K/32] = 8 bytes */
        const unsigned char *sc = blk + 2 + 64 + 8;    /* scales[QK_K/32] = 8 bytes */
        const unsigned char *signs = qs + QK_K / 8;    /* sign bytes live inside qs */
        const int8_t *q8v = (const int8_t *)(yq + (size_t) i * B_Q8K + 4);
        int bsum = 0;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            /* No staging arrays: the four grid rows are 8-byte loads, and the +/-1 sign is one vpsignb on the
             * activation vector. dpbusd(src, u8 = WEIGHT, i8 = ACTIVATION) then sums 4-byte groups into int32 lanes. */
            const uint64_t *G = wubu_iq2s_grid_ptr();
            const __m256i W = _mm256_set_epi64x(
                (long long) G[qs[ib32 * 4 + 3] | ((qh[ib32] << 2) & 0x300)],
                (long long) G[qs[ib32 * 4 + 2] | ((qh[ib32] << 4) & 0x300)],
                (long long) G[qs[ib32 * 4 + 1] | ((qh[ib32] << 6) & 0x300)],
                (long long) G[qs[ib32 * 4 + 0] | ((qh[ib32] << 8) & 0x300)]);
            const __m256i A0 = _mm256_loadu_si256((const __m256i *)(const void *)(q8v + ib32 * 32));
            const __m256i M = _mm256_set_epi64x(
                (long long) *(const uint64_t *)(const void *) g_sign[signs[ib32 * 4 + 3]],
                (long long) *(const uint64_t *)(const void *) g_sign[signs[ib32 * 4 + 2]],
                (long long) *(const uint64_t *)(const void *) g_sign[signs[ib32 * 4 + 1]],
                (long long) *(const uint64_t *)(const void *) g_sign[signs[ib32 * 4 + 0]]);
            const __m256i A = _mm256_sign_epi8(A0, M);          /* negate where the sign bit is set */
            const __m256i P = _mm256_dpbusd_epi32(_mm256_setzero_si256(), W, A);
            int32_t lanes[8]; _mm256_storeu_si256((__m256i *) lanes, P);
            const int sumi1 = lanes[0] + lanes[1] + lanes[2] + lanes[3];
            const int sumi2 = lanes[4] + lanes[5] + lanes[6] + lanes[7];
            const int ls1 = 1 + 2 * (sc[ib32] & 0xf), ls2 = 1 + 2 * (sc[ib32] >> 4);
            bsum += ls1 * sumi1 + ls2 * sumi2;
        }
        sumf += dx * dy * (float) bsum;
    }
    *out = 0.125f * sumf;
}


/* Tiled: the weight side (grid loads + sign mask) is decoded once per (block, group) and then nt tokens are folded
 * through the same registers. This is the structure upstream's panel actually has; the per-token version above
 * decodes W again for every token, which is where its remaining cost sits. */
static void dot_dpbusd_iq2s_nt(float *out, const void *w, const void *const *q8p, int nt, int nb)
{
    for (int t = 0; t < nt; ++t) out[t] = 0.0f;
    const unsigned char *x = (const unsigned char *) w;
    for (int i = 0; i < nb; ++i) {
        const unsigned char *blk = x + (size_t) i * B_IQ2S;
        const float dx = gguf_f16_to_f32(*(const uint16_t *)(const void *) blk);
        const unsigned char *qs = blk + 2, *qh = blk + 2 + 64, *sc = blk + 2 + 72;
        const unsigned char *signs = qs + QK_K / 8;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const uint64_t *G = wubu_iq2s_grid_ptr();
            const __m256i W = _mm256_set_epi64x(
                (long long) G[qs[ib32*4+3] | ((qh[ib32] << 2) & 0x300)],
                (long long) G[qs[ib32*4+2] | ((qh[ib32] << 4) & 0x300)],
                (long long) G[qs[ib32*4+1] | ((qh[ib32] << 6) & 0x300)],
                (long long) G[qs[ib32*4+0] | ((qh[ib32] << 8) & 0x300)]);
            const __m256i M = _mm256_set_epi64x(
                (long long) *(const uint64_t *)(const void *) g_sign[signs[ib32*4+3]],
                (long long) *(const uint64_t *)(const void *) g_sign[signs[ib32*4+2]],
                (long long) *(const uint64_t *)(const void *) g_sign[signs[ib32*4+1]],
                (long long) *(const uint64_t *)(const void *) g_sign[signs[ib32*4+0]]);
            const int ls1 = 1 + 2 * (sc[ib32] & 0xf), ls2 = 1 + 2 * (sc[ib32] >> 4);
            for (int t = 0; t < nt; ++t) {
                const unsigned char *yb = (const unsigned char *) q8p[t] + (size_t) i * B_Q8K;
                float dy; memcpy(&dy, yb, 4);
                const __m256i A0 = _mm256_loadu_si256((const __m256i *)(const void *)(yb + 4 + ib32 * 32));
                const __m256i A = _mm256_sign_epi8(A0, M);
                const __m256i P = _mm256_dpbusd_epi32(_mm256_setzero_si256(), W, A);
                int32_t lanes[8]; _mm256_storeu_si256((__m256i *) lanes, P);
                const int sumi = (ls1 * (lanes[0]+lanes[1]+lanes[2]+lanes[3]))
                               + (ls2 * (lanes[4]+lanes[5]+lanes[6]+lanes[7]));
                out[t] += dx * dy * (float) sumi;
            }
        }
    }
    for (int t = 0; t < nt; ++t) out[t] *= 0.125f;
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
        for (int b = 0; b < NB; ++b) {
            float d = 1.0f; memcpy(y + (size_t) b * B_Q8K, &d, 4);
            /* q8_K values are clamped to [-127,127] by the quantiser: -128 cannot be negated in int8, and the dpbusd
             * path negates the ACTIVATION (the weight is the unsigned operand). Random bytes hit -128 constantly. */
            for (int j = 0; j < QK_K; ++j) { signed char *q = (signed char *)(y + (size_t) b * B_Q8K + 4 + j);
                                             if (*q == -128) *q = -127; }
        }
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

    /* (c) dpbusd, one call per token per row (same shape as the scalar loop it replaces) */
    sign_init();
    t0 = now();
    for (int it = 0; it < iters; ++it)
        for (int r = 0; r < n_out; ++r)
            for (int t = 0; t < nt; ++t)
                dot_dpbusd_iq2s(ptr + t, W + (size_t) r * row_bytes, A[t], NB);
    double tc = now() - t0;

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

    /* (d) tiled: one weight decode per group, nt tokens folded through it */
    float *et = malloc(sizeof(float) * (size_t) nt);
    t0 = now();
    for (int it = 0; it < iters; ++it)
        for (int r = 0; r < n_out; ++r)
            dot_dpbusd_iq2s_nt(et, W + (size_t) r * row_bytes, ap, nt, NB);
    double td = now() - t0;
    int badt = 0; float worstt = 0.0f;
    dot_dpbusd_iq2s_nt(et, W, ap, nt, NB);
    for (int t = 0; t < nt; ++t) { float d = ea[t] - et[t]; if (d < 0) d = -d; if (d > worstt) worstt = d; if (d != 0.0f) badt++; }
    printf("  tiled nt   : %.3f s  %.2f GMAC/s  speedup %.2fx vs scalar, %.2fx vs dpbusd/row\n",
           td, macs / td / 1e9, ta / td, tc / td);
    printf("  tiled exact: %s (worst |d| = %.9g, %d of %d differ)\n", badt == 0 ? "YES" : "NO", worstt, badt, nt);

    float *ec = malloc(sizeof(float) * (size_t) nt);
    int badc = 0; float worstc = 0.0f;
    for (int t = 0; t < nt; ++t) dot_dpbusd_iq2s(ec + t, W, A[t], NB);
    for (int t = 0; t < nt; ++t) { float d = ea[t] - ec[t]; if (d < 0) d = -d; if (d > worstc) worstc = d; if (d != 0.0f) badc++; }
    printf("  dpbusd     : %.3f s  %.2f GMAC/s  speedup %.2fx vs scalar, %.2fx vs nt\n",
           tc, macs / tc / 1e9, ta / tc, tb / tc);
    printf("  dpbusd exact: %s (worst |d| = %.9g, %d of %d differ)\n", badc == 0 ? "YES" : "NO", worstc, badc, nt);
    return bad == 0 ? 0 : 2;
}
