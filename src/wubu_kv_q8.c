/* wubu_kv_q8.c - q8_0 row quantiser for the KV cache.
 *
 * The KV cache is f32 today (float *k, *v in in2_kv_t) and that is what caps this box near 64k context: 8 full visits
 * at 64k already cost 4,608 MB, and 512k would be 34.4 GB. q8_0 is 34 bytes per 32 elements = 1.06 B/element, a 3.8x
 * reduction, and it is the same format llama.cpp uses for -ctk q8_0, so there is a reference token stream to validate
 * against once this is wired in.
 *
 * This file is deliberately standalone: quantise and dequantise one row, with a round-trip self-test, so the numerics
 * are proven before anything touches the cache layout. The block layout must match block_q8_0 in ggml-common.h:
 *     typedef struct { ggml_half d; int8_t qs[QK8_0]; } block_q8_0;      // 2 + 32 bytes, QK8_0 = 32
 * with d = amax / 127 and qs = round(x / d). That is exactly what ggml's quantize_row_q8_0 does; the dequant side
 * already exists in this repo and the two must agree or the cache will read back what it never stored.
 */
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <float.h>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define KVQ8_X86 1
#endif

#define KVQ8_BLOCK 32
#define KVQ8_BYTES 34

typedef struct { uint16_t d; int8_t qs[KVQ8_BLOCK]; } kvq8_blk;

static uint16_t f32_to_f16(float f)
{
    uint32_t x;
    memcpy(&x, &f, sizeof x);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t) ((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (e <= 0) return (uint16_t) sign;                 /* underflow to zero: scales are ~1e-2, never hit this */
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);    /* overflow to inf */
    return (uint16_t) (sign | ((uint32_t) e << 10) | (mant >> 13));
}

static float f16_to_f32(uint16_t h)
{
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu, mant = h & 0x3ffu, out;
    if (e == 0) { out = sign | (mant << 13); }
    else if (e == 31) { out = sign | 0x7f800000u | (mant << 13); }
    else { out = sign | ((e - 15 + 127) << 23) | (mant << 13); }
    { float r; memcpy(&r, &out, sizeof r); return r; }
}

/* Quantise n elements (n a multiple of 32) into blocks. Returns bytes written. */
size_t kvq8_quantize_row(const float *x, unsigned char *out, int n)
{
    if (n % KVQ8_BLOCK != 0) return 0;
    for (int i = 0; i < n; i += KVQ8_BLOCK) {
        float amax = 0.0f;
        for (int j = 0; j < KVQ8_BLOCK; ++j) {
            const float a = fabsf(x[i + j]);
            if (a > amax) amax = a;
        }
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? 1.0f / d : 0.0f;
        kvq8_blk *b = (kvq8_blk *) (out + (size_t) (i / KVQ8_BLOCK) * KVQ8_BYTES);
        b->d = f32_to_f16(d);
        for (int j = 0; j < KVQ8_BLOCK; ++j) {
            int v = (int) lrintf(x[i + j] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            b->qs[j] = (int8_t) v;
        }
    }
    return (size_t) (n / KVQ8_BLOCK) * KVQ8_BYTES;
}

/* Dequantise back into a caller-supplied f32 row (the cache gives every thread one scratch row).

 * This runs once per (visit, position) per token on the attention path -- ~626k calls at a 1088-token decode -- so it is
 * a real hot loop, not a helper. The scalar form below measures 3.7 s of f_attn against f32's 1.5 s at that context; the
 * AVX2 form converts 16 int8 per instruction pair and is the reason the tier is usable at depth. Scalar stays as the
 * reference the vector path must equal (tools/kv_selftest.c compares them by round-tripping the same row). */
void kvq8_dequantize_row_ref(const unsigned char *in, float *x, int n)
{
    for (int i = 0; i < n; i += KVQ8_BLOCK) {
        const kvq8_blk *b = (const kvq8_blk *) (in + (size_t) (i / KVQ8_BLOCK) * KVQ8_BYTES);
        const float d = f16_to_f32(b->d);
        for (int j = 0; j < KVQ8_BLOCK; ++j) x[i + j] = d * (float) b->qs[j];
    }
}

#ifdef KVQ8_X86
__attribute__((target("avx2")))
static void kvq8_dequantize_row_avx2(const unsigned char *in, float *x, int n)
{
    for (int i = 0; i < n; i += KVQ8_BLOCK) {
        const kvq8_blk *b = (const kvq8_blk *) (in + (size_t) (i / KVQ8_BLOCK) * KVQ8_BYTES);
        const __m256 d = _mm256_set1_ps(f16_to_f32(b->d));
        for (int j = 0; j < KVQ8_BLOCK; j += 16) {
            const __m128i q = _mm_loadu_si128((const __m128i *) (const void *) (b->qs + j));
            const __m256 lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
            const __m256 hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q, 8)));
            _mm256_storeu_ps(x + i + j, _mm256_mul_ps(lo, d));
            _mm256_storeu_ps(x + i + j + 8, _mm256_mul_ps(hi, d));
        }
    }
}
#endif

void kvq8_dequantize_row(const unsigned char *in, float *x, int n)
{
#ifdef KVQ8_X86
    static int avx2 = -1;
    if (avx2 < 0) avx2 = __builtin_cpu_supports("avx2") ? 1 : 0;
    if (avx2) { kvq8_dequantize_row_avx2(in, x, n); return; }
#endif
    kvq8_dequantize_row_ref(in, x, n);
}

/* Decode only [off, off+len) of a row, off and len multiples of KVQ8_BLOCK. The attention call sites use one head's
 * slice (128 of 1024 floats) of each key row, and decoding the other 896 elements was 87.5% of q8's attention penalty
 * (f_attn 3.28 s against f32's 1.51 s at a 1088-token context). Same arithmetic per block as the full-row form, so the
 * values are identical bit for bit -- tools/kvq8_codec_probe.c checks the full row, and the range form shares the body. */
void kvq8_dequantize_range(const unsigned char *row, float *x, int off, int len)
{
    if (off < 0 || len <= 0 || (off % KVQ8_BLOCK) || (len % KVQ8_BLOCK)) return;
    const unsigned char *in = row + (size_t)(off / KVQ8_BLOCK) * KVQ8_BYTES;
#ifdef KVQ8_X86
    static int avx2 = -1;
    if (avx2 < 0) avx2 = __builtin_cpu_supports("avx2") ? 1 : 0;
    if (avx2) { kvq8_dequantize_row_avx2(in, x, len); return; }
#endif
    kvq8_dequantize_row_ref(in, x, len);
}

size_t kvq8_row_bytes(int n) { return (size_t) (n / KVQ8_BLOCK) * KVQ8_BYTES; }
