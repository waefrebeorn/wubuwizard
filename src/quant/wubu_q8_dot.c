/* wubu_q8_dot.c -- Q8_0 x f32 register-blocked dot. See include/wubu_q8_dot.h for why this shape.
 *
 * The arithmetic, once: Q8_0 row = blocks of 34 bytes, [f16 d][int8 qs[32]], value_i = d * qs_i. A dot is therefore
 * sum_b d_b * (sum_i q_bi * x_i). This file computes the inner sum in f32 lanes and applies d_b once per (block, row),
 * which is one rounding instead of one per element -- the same value to within float64, and marginally closer to it.
 */
#include "wubu_q8_dot.h"
#include "gguf_reader.h"   /* Q8_0_BLOCK_SIZE owner */
#include "wubu_f16_bits.h"

#include <string.h>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

#define Q8_0_BLOCK_BYTES Q8_0_BLOCK_SIZE   /* literal owned by gguf_reader.h */
#define Q8_0_BLOCK_ELEMS 32

/* The scalar form, used for the tail of a 4-row block and by any build without AVX2. Kept beside the vector form so
 * there is one place that states what the kernel means. */
static float q8_dot_scalar(const uint8_t *row, const float *x, int n_in)
{
    const int nb = n_in / Q8_0_BLOCK_ELEMS;
    double acc = 0.0;
    for (int b = 0; b < nb; ++b) {
        const uint8_t *blk = row + (size_t) b * Q8_0_BLOCK_BYTES;
        const double d = (double) wubu_f16_to_f32(wubu_f16_from_bytes(blk, 0));
        const int8_t *q = (const int8_t *) (const void *) (blk + 2);
        const float *xp = x + (size_t) b * Q8_0_BLOCK_ELEMS;
        double s = 0.0;
        for (int j = 0; j < Q8_0_BLOCK_ELEMS; ++j) s += (double) q[j] * (double) xp[j];
        acc += d * s;
    }
    return (float) acc;
}

#if defined(__AVX2__) && defined(__FMA__)
__attribute__((target("avx2,fma")))

/* One row, vectorised, block scale hoisted: v accumulates q*x over the block's 32 elements, then tot takes one fma
 * with the broadcast scale. */
static float q8_dot_vec(const uint8_t *row, const float *x, int n_in)
{
    const int nb = n_in / Q8_0_BLOCK_ELEMS;
    __m256 tot = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const uint8_t *blk = row + (size_t) b * Q8_0_BLOCK_BYTES;
        const __m256 d = _mm256_set1_ps(wubu_f16_to_f32(wubu_f16_from_bytes(blk, 0)));
        const int8_t *q = (const int8_t *) (const void *) (blk + 2);
        const float *xp = x + (size_t) b * Q8_0_BLOCK_ELEMS;
        __m256 v = _mm256_setzero_ps();
        for (int j = 0; j < Q8_0_BLOCK_ELEMS; j += 8) {
            const __m128i qb = _mm_loadl_epi64((const __m128i *) (const void *) (q + j));
            v = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qb)), _mm256_loadu_ps(xp + j), v);
        }
        tot = _mm256_fmadd_ps(v, d, tot);
    }
    /* horizontal sum in double, the way the scalar form adds up */
    float lane[8];
    _mm256_storeu_ps(lane, tot);
    double t = 0.0;
    for (int k = 0; k < 8; ++k) t += (double) lane[k];
    return (float) t;
}

/* Four rows, one activation pass. Each of the four 8-wide activation loads feeds four fmadds, so the load:arithmetic
 * ratio moves from 1:1 to 1:4 per row. */
__attribute__((target("avx2,fma")))
void wubu_q8_f32_dot4(const uint8_t *W, size_t stride, const float *x, int n_in, float *y)
{
    const int nb = n_in / Q8_0_BLOCK_ELEMS;
    const uint8_t *r0 = W, *r1 = W + stride, *r2 = W + 2 * stride, *r3 = W + 3 * stride;
    __m256 t0 = _mm256_setzero_ps(), t1 = _mm256_setzero_ps();
    __m256 t2 = _mm256_setzero_ps(), t3 = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const size_t o = (size_t) b * Q8_0_BLOCK_BYTES;
        const __m256 d0 = _mm256_set1_ps(wubu_f16_to_f32(wubu_f16_from_bytes(r0 + o, 0)));
        const __m256 d1 = _mm256_set1_ps(wubu_f16_to_f32(wubu_f16_from_bytes(r1 + o, 0)));
        const __m256 d2 = _mm256_set1_ps(wubu_f16_to_f32(wubu_f16_from_bytes(r2 + o, 0)));
        const __m256 d3 = _mm256_set1_ps(wubu_f16_to_f32(wubu_f16_from_bytes(r3 + o, 0)));
        const int8_t *q0 = (const int8_t *) (const void *) (r0 + o + 2);
        const int8_t *q1 = (const int8_t *) (const void *) (r1 + o + 2);
        const int8_t *q2 = (const int8_t *) (const void *) (r2 + o + 2);
        const int8_t *q3 = (const int8_t *) (const void *) (r3 + o + 2);
        const float *xp = x + (size_t) b * Q8_0_BLOCK_ELEMS;
        __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
        __m256 v2 = _mm256_setzero_ps(), v3 = _mm256_setzero_ps();
        for (int j = 0; j < Q8_0_BLOCK_ELEMS; j += 8) {
            const __m256 xv = _mm256_loadu_ps(xp + j);   /* one load, four consumers */
            v0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                     _mm_loadl_epi64((const __m128i *) (const void *) (q0 + j)))), xv, v0);
            v1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                     _mm_loadl_epi64((const __m128i *) (const void *) (q1 + j)))), xv, v1);
            v2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                     _mm_loadl_epi64((const __m128i *) (const void *) (q2 + j)))), xv, v2);
            v3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                     _mm_loadl_epi64((const __m128i *) (const void *) (q3 + j)))), xv, v3);
        }
        t0 = _mm256_fmadd_ps(v0, d0, t0);
        t1 = _mm256_fmadd_ps(v1, d1, t1);
        t2 = _mm256_fmadd_ps(v2, d2, t2);
        t3 = _mm256_fmadd_ps(v3, d3, t3);
    }
    float l0[8], l1[8], l2[8], l3[8];
    _mm256_storeu_ps(l0, t0); _mm256_storeu_ps(l1, t1);
    _mm256_storeu_ps(l2, t2); _mm256_storeu_ps(l3, t3);
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    for (int k = 0; k < 8; ++k) { s0 += l0[k]; s1 += l1[k]; s2 += l2[k]; s3 += l3[k]; }
    y[0] = (float) s0; y[1] = (float) s1; y[2] = (float) s2; y[3] = (float) s3;
}
#endif /* __AVX2__ && __FMA__ */

float wubu_q8_f32_dot(const uint8_t *row, const float *x, int n_in)
{
#if defined(__AVX2__) && defined(__FMA__)
    return q8_dot_vec(row, x, n_in);
#else
    return q8_dot_scalar(row, x, n_in);
#endif
}

float wubu_q8_f32_dot_tail(const uint8_t *row, const float *x, int n_in)
{
    return wubu_q8_f32_dot(row, x, n_in);
}
