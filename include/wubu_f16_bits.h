/* wubu_f16_bits.h -- binary16 <-> binary32 as integer bit work. One owner.
 *
 * WHY ONE HEADER. Three copies of this existed: tools/f16_oracle.c, src/gguf_reader.c and a "local copy so we
 * don't depend on gguf_reader internals" inside src/dequant_iq2_xxs.c. All three implemented the same rules, so
 * they agreed -- but only by maintenance, and one of them normalised subnormals with a loop of up to ten shifts
 * where a single clz does it. Same numbers, slower. The law here is one owner per concern: this file.
 *
 * NO FLOATING POINT IN THE CONVERSION. The value is assembled as a bit pattern from sign / exponent /
 * mantissa and memcpy'd into a float, so a disagreement is diagnosable to the bit instead of hiding inside a
 * cast. The rules, and why each is the rule:
 *
 *   normal    : f32_exp = exp + 112 (exp - 15 + 127)   f32_mant = mant << 13
 *   subnormal : mant * 2^-24, so the highest set bit p gives 1.f * 2^(p-24).
 *               In exponent terms 103 + p; with clz the shift to put bit 10 in place is 10 - p,
 *               and 113 - (10 - p) = 103 + p. Same number, one instruction.
 *   exp 0, mant 0 : signed zero (sign preserved: -0.0 is not 0.0)
 *   exp 31        : inf (mant 0) or NaN (payload carried up, << 13)
 *
 * The reverse direction lives in tools/f16_oracle.c, which proves this class exhaustively: all 65536 patterns,
 * integer path against a floating-point cross-check, plus round trips and directed ties-to-even cases.
 */
#ifndef WUBU_F16_BITS_H
#define WUBU_F16_BITS_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>

/* f16 bits -> f32 bits. Integer only. */
static inline uint32_t wubu_f32_bits_from_f16(uint16_t h)
{
    const uint32_t sign = (uint32_t)(h >> 15) << 31;
    const uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
    const uint32_t mant = (uint32_t)h & 0x3FFu;

    if (exp == 0) {
        if (mant == 0) return sign;                       /* +/- zero */
        const int shift = __builtin_clz(mant) - 21;       /* mant is 10 bits, so shift is 1..10 */
        const uint32_t m = (mant << shift) & 0x3FFu;
        return sign | ((113u - (uint32_t)shift) << 23) | (m << 13);
    }
    if (exp == 31)
        return sign | (0xFFu << 23) | (mant << 13);       /* inf, or NaN payload carried up */
    return sign | ((exp + 112u) << 23) | (mant << 13);
}

/* f16 bits -> float. */
static inline float wubu_f16_to_f32(uint16_t h)
{
    const uint32_t b = wubu_f32_bits_from_f16(h);
    float f;
    memcpy(&f, &b, 4);
    return f;
}

/* A pair of bytes as f16, where HIGH and LOW are named by position and the byte order decides which byte
 * carries the sign bit. This is the form the on-disk readers need. */
static inline uint16_t wubu_f16_from_bytes(const uint8_t *p, int big_endian)
{
    return big_endian ? (uint16_t)(((uint16_t)p[0] << 8) | p[1])
                      : (uint16_t)(((uint16_t)p[1] << 8) | p[0]);
}

/* ---------------------------------------------------------------------------------------------------------
 * THE LADDER: f16 <-> f32 <-> f64 <-> f128, all integer bit work, one owner.
 *
 * The point of a ladder rather than three unrelated converters: every rung is the same algorithm with a wider
 * significand and bias, so a defect found at one width is a defect at all of them, and the tests can prove the
 * whole family rather than three independent hopes.
 *
 *   format   sign  exponent  bias   explicit fract   implicit   shift to f16's 10 frac bits
 *   binary16   1      5      15          10             11                 0
 *   binary32   1      8     127          23             24                13
 *   binary64   1     11    1023          52             53                42
 *   binary128  1     15   16383         112            113               102
 *
 * Note "shift" = (explicit fract bits) - 10. That is the whole of the encoding rule.
 * --------------------------------------------------------------------------------------------------------- */

/* f32 bits -> f16 bits. Round-to-nearest-even, overflow saturates to inf, NaN keeps a non-zero payload. */
static inline uint16_t wubu_f16_bits_from_f32(uint32_t f)
{
    const uint32_t sign = (f >> 16) & 0x8000u;
    const uint32_t mag  = f & 0x7FFFFFFFu;

    if (mag >= 0x7F800000u) {
        if (mag == 0x7F800000u) return (uint16_t)(sign | 0x7C00u);
        uint16_t pay = (uint16_t)((mag >> 13) & 0x3FFu);
        if (!pay) pay = 1u;
        return (uint16_t)(sign | 0x7C00u | pay);
    }

    const int e = (int)((mag >> 23) & 0xFFu);
    const uint32_t m = mag & 0x7FFFFFu;

    if (e == 0) return (uint16_t)sign;               /* f32 subnormal is far below the f16 range */

    const int he = e - 127 + 15;
    if (he >= 31) return (uint16_t)(sign | 0x7C00u);

    if (he <= 0) {                                   /* f16 subnormal: normalise into the 10-bit field */
        const int sh = 13 + (1 - he);
        if (sh >= 25) return (uint16_t)sign;
        const uint32_t mm   = m | 0x800000u;
        const uint32_t q    = mm >> sh;
        const uint32_t rem  = mm & ((1u << sh) - 1u);
        const uint32_t half = 1u << (sh - 1);
        uint32_t r = q;
        if (rem > half || (rem == half && (r & 1u))) r++;
        return (uint16_t)(sign | r);
    }

    const uint32_t q   = m >> 13;
    const uint32_t rem = m & 0x1FFFu;
    uint16_t out = (uint16_t)(sign | ((uint32_t)he << 10) | q);
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) out++;   /* carry may bump the exponent, correctly */
    return out;
}

/* Same contract, same results, less work: rounding by an integer add whose carry propagates out of the 10-bit
 * mantissa field straight into the exponent, so there is no compare and no conditional increment.
 *
 *   r = (m + 0x0FFF + ((m >> 13) & 1)) >> 13      <-- nearest, ties to even
 *   out = sign | (he << 10) + r
 *
 * Adding 0x0FFF + the low mantissa bit is the ties-to-even rule written as arithmetic: it rounds up on a remainder
 * greater than half, and on exactly half it rounds up only when the kept bit is odd. If r overflows into bit 10, the
 * carry bumps the exponent -- which is the correct direction just below a power of two, and lands on infinity when
 * the exponent was already 30.
 *
 * The rare cases (NaN/inf, f32 subnormals, f16 subnormals and overflow) delegate to the careful version above.
 * tests/f16_f32_exhaustive.c proves equality over ALL 2^32 inputs, not a sample. */
static inline uint16_t wubu_f16_bits_from_f32_fast(uint32_t f)
{
    const uint32_t mag = f & 0x7FFFFFFFu;
    const uint32_t he  = (mag >> 23) - 112u;          /* e - 127 + 15 */
    const uint32_t m   = mag & 0x7FFFFFu;
    if (he - 1u < 30u) {                              /* the normal range, he in [1,30] */
        const uint32_t r = (m + 0x0FFFu + ((m >> 13) & 1u)) >> 13;
        return (uint16_t)(((f >> 16) & 0x8000u) | ((he << 10) + r));
    }
    return wubu_f16_bits_from_f32(f);
}

/* f16 bits -> f64 bits. EXACT: every binary16 value is representable in binary64. */
static inline uint64_t wubu_f64_bits_from_f16(uint16_t h)
{
    const uint64_t sign = (uint64_t)(h >> 15) << 63;
    const int exp  = (int)((h >> 10) & 0x1Fu);
    const uint64_t mant = (uint64_t)(h & 0x3FFu);

    if (exp == 0) {
        if (mant == 0) return sign;
        const int p = 31 - __builtin_clz((uint32_t)mant);   /* highest set bit, 0..9 */
        const uint64_t rest = mant - (1u << p);
        return sign | ((uint64_t)(999 + p) << 52) | (rest << (52 - p));   /* 1023 - 24 = 999, binary64 bias */
    }
    if (exp == 31) return sign | (0x7FFull << 52) | (mant << 42);
    return sign | ((uint64_t)(exp - 15 + 1023) << 52) | (mant << 42);
}

/* f64 bits -> f16 bits. Round-to-nearest-even from a 53-bit significand. */
static inline uint16_t wubu_f16_bits_from_f64(uint64_t d)
{
    const uint16_t sign = (uint16_t)((d >> 48) & 0x8000u);
    const uint64_t mag  = d & 0x7FFFFFFFFFFFFFFFull;

    if (mag >= 0x7FF0000000000000ull) {
        if (mag == 0x7FF0000000000000ull) return (uint16_t)(sign | 0x7C00u);
        uint16_t pay = (uint16_t)((mag >> 42) & 0x3FFu);
        if (!pay) pay = 1u;
        return (uint16_t)(sign | 0x7C00u | pay);
    }

    const int e = (int)((mag >> 52) & 0x7FFull);
    const uint64_t m = mag & 0xFFFFFFFFFFFFFull;

    if (e == 0) return sign;                          /* binary64 subnormal: below 1e-308, far under f16 */

    const int he = e - 1023 + 15;
    if (he >= 31) return (uint16_t)(sign | 0x7C00u);

    if (he <= 0) {
        const int sh = 42 + (1 - he);
        if (sh >= 54) return sign;
        const uint64_t mm   = m | (1ull << 52);
        const uint64_t q    = mm >> sh;
        const uint64_t rem  = mm & ((1ull << sh) - 1ull);
        const uint64_t half = 1ull << (sh - 1);
        uint64_t r = q;
        if (rem > half || (rem == half && (r & 1ull))) r++;
        return (uint16_t)(sign | r);
    }

    const uint64_t q   = m >> 42;
    const uint64_t rem = m & ((1ull << 42) - 1ull);
    uint16_t out = (uint16_t)(sign | ((uint32_t)he << 10) | (uint32_t)q);
    if (rem > (1ull << 41) || (rem == (1ull << 41) && (q & 1ull))) out++;
    return out;
}

static inline double wubu_f16_to_f64(uint16_t h)
{
    const uint64_t b = wubu_f64_bits_from_f16(h);
    double d;
    memcpy(&d, &b, 8);
    return d;
}

#if defined(__SIZEOF_INT128__)
/* ---------------------------------------------------------------------------------------------
 * binary128. x86-64 has no binary128 ALU, but the FORMAT is just 113 significand bits and a
 * 15-bit exponent, and a 113-bit integer fits in unsigned __int128. So the conversion is integer
 * bit work like every rung above -- no libquadmath, no softfloat call, no rounding through double.
 * --------------------------------------------------------------------------------------------- */
typedef unsigned __int128 wubu_u128;

#define WUBU_F128_FRAC_MASK ((((wubu_u128)1) << 112) - 1)

/* f16 bits -> binary128 bits. EXACT. */
static inline wubu_u128 wubu_f128_bits_from_f16(uint16_t h)
{
    const wubu_u128 sign = ((wubu_u128)(h >> 15)) << 127;
    const int exp = (int)((h >> 10) & 0x1Fu);
    const uint32_t mant = (uint32_t)(h & 0x3FFu);

    if (exp == 0) {
        if (mant == 0) return sign;
        const int p = 31 - __builtin_clz(mant);
        const uint32_t rest = mant - (1u << p);
        return sign | ((wubu_u128)(16359 + p) << 112) | ((wubu_u128)rest << (112 - p));
    }
    if (exp == 31) return sign | ((wubu_u128)0x7FFF << 112) | ((wubu_u128)mant << 102);
    return sign | ((wubu_u128)(exp - 15 + 16383) << 112) | ((wubu_u128)mant << 102);
}

/* binary128 bits -> f16 bits. Correctly rounded; overflow saturates to inf. */
static inline uint16_t wubu_f16_bits_from_f128(wubu_u128 v)
{
    const uint16_t sign = (uint16_t)(((v >> 127) & 1u) << 15);   /* sign is bit 127, not the exponent low bit */
    const int ex = (int)((v >> 112) & 0x7FFFu);
    const wubu_u128 frac = v & WUBU_F128_FRAC_MASK;

    if (ex == 0x7FFF) {
        if (frac == 0) return (uint16_t)(sign | 0x7C00u);
        uint16_t pay = (uint16_t)((frac >> 102) & 0x3FFu);
        if (!pay) pay = 1u;
        return (uint16_t)(sign | 0x7C00u | pay);
    }
    if (ex == 0) return sign;                          /* binary128 subnormal: below 1e-4900 */

    const int he = ex - 16383 + 15;
    if (he >= 31) return (uint16_t)(sign | 0x7C00u);

    if (he <= 0) {
        const int sh = 102 + (1 - he);
        if (sh >= 114) return sign;
        const wubu_u128 mm   = frac | ((wubu_u128)1 << 112);
        const wubu_u128 q    = mm >> sh;
        const wubu_u128 rem  = mm & ((((wubu_u128)1) << sh) - 1);
        const wubu_u128 half = ((wubu_u128)1) << (sh - 1);
        uint16_t r = (uint16_t)q;
        if (rem > half || (rem == half && (r & 1u))) r++;
        return (uint16_t)(sign | r);
    }

    const wubu_u128 q    = frac >> 102;
    const wubu_u128 rem  = frac & ((((wubu_u128)1) << 102) - 1);
    const wubu_u128 half = ((wubu_u128)1) << 101;
    uint16_t out = (uint16_t)(sign | ((uint16_t)he << 10) | (uint16_t)q);
    if (rem > half || (rem == half && (q & 1u))) out++;
    return out;
}

static inline __float128 wubu_f16_to_f128(uint16_t h)
{
    const wubu_u128 b = wubu_f128_bits_from_f16(h);
    __float128 q;
    memcpy(&q, &b, 16);
    return q;
}

/* ---------------------------------------------------------------------------------------------
 * CONTAINER MODE: the same 16-bit cell used as a transport word rather than a number.
 *
 * This is what makes "everything goes in the f16 hole" literally true. A 16-bit slot is 16 bits of
 * payload; a binary64 needs four of them and a binary128 needs eight, laid out little-endian by
 * significance. Pack and unpack are exact inverses over the whole domain, which is a different
 * guarantee from the numeric conversions above -- those round, these do not.
 * --------------------------------------------------------------------------------------------- */
static inline void wubu_slot_put_u64(uint16_t slot[4], uint64_t v)
{
    slot[0] = (uint16_t)(v & 0xFFFFu);
    slot[1] = (uint16_t)((v >> 16) & 0xFFFFu);
    slot[2] = (uint16_t)((v >> 32) & 0xFFFFu);
    slot[3] = (uint16_t)((v >> 48) & 0xFFFFu);
}

static inline uint64_t wubu_slot_get_u64(const uint16_t slot[4])
{
    return (uint64_t)slot[0] | ((uint64_t)slot[1] << 16) |
           ((uint64_t)slot[2] << 32) | ((uint64_t)slot[3] << 48);
}

static inline void wubu_slot_put_u128(uint16_t slot[8], wubu_u128 v)
{
    for (int i = 0; i < 8; ++i) slot[i] = (uint16_t)((v >> (16 * i)) & 0xFFFFu);
}

static inline wubu_u128 wubu_slot_get_u128(const uint16_t slot[8])
{
    wubu_u128 v = 0;
    for (int i = 0; i < 8; ++i) v |= (wubu_u128)slot[i] << (16 * i);
    return v;
}

/* f16 -> two bytes, the exact inverse of wubu_f16_from_bytes above. HIGH byte first when big_endian. */
static inline void wubu_f16_to_bytes(uint16_t h, uint8_t *p, int big_endian)
{
    if (big_endian) { p[0] = (uint8_t)(h >> 8); p[1] = (uint8_t)(h & 0xFFu); }
    else            { p[0] = (uint8_t)(h & 0xFFu); p[1] = (uint8_t)(h >> 8); }
}

/* Slot packing with the WORD ORDER selected by the caller.
 *
 * A packed binary64 occupies four 16-bit cells. Which end of the value comes first is a separate question from
 * which byte of a cell comes first, and both matter on the wire: wubu_f16_to_bytes() decides the byte order
 * INSIDE a cell, hi_word_first decides whether the most significant word leads. Naming both means a stream can
 * be described completely instead of "little endian" meaning two different things to two readers.
 *
 * Keyed by significance, so hi_word_first = 0 puts cell 0 = bits 0..15 (little endian) and 1 puts cell 0 =
 * bits 48..63 (big endian), regardless of the bytes inside each cell. */
static inline void wubu_slot_put_u64_order(uint16_t slot[4], uint64_t v, int hi_word_first)
{
    if (!hi_word_first) { wubu_slot_put_u64(slot, v); return; }
    slot[0] = (uint16_t)((v >> 48) & 0xFFFFu);
    slot[1] = (uint16_t)((v >> 32) & 0xFFFFu);
    slot[2] = (uint16_t)((v >> 16) & 0xFFFFu);
    slot[3] = (uint16_t)(v & 0xFFFFu);
}

static inline uint64_t wubu_slot_get_u64_order(const uint16_t slot[4], int hi_word_first)
{
    if (!hi_word_first) return wubu_slot_get_u64(slot);
    return ((uint64_t)slot[0] << 48) | ((uint64_t)slot[1] << 32) |
           ((uint64_t)slot[2] << 16) | (uint64_t)slot[3];
}
#endif /* __SIZEOF_INT128__ */

/* ---------------------------------------------------------------------------------------------------------
 * 7. Lane packing: the same 16-bit cell used as a vector lane
 *
 * A 256-bit register holds eight f32 or EIGHT f16 slots -- and sixteen f16 values if you count both halves of each
 * 32-bit lane. That is the "register within a register" claim, and what it is worth depends on the unit:
 *
 *   GPU:  HFMA2 does two fp16 multiply-adds per lane per instruction. Measured 1.93x on the decode matvec
 *         (1152 x 2304, RTX 5050) against the same arithmetic in f32. Packed lanes are real arithmetic.
 *   CPU:  F16C converts, it does not compute. vcvtph2ps widens eight halves in one instruction and vcvtps2ph packs
 *         eight floats; there is no packed fp16 add or multiply before AVX512-FP16, which this part lacks entirely.
 *         So on x86 the slot is a BYTE-WIDTH trick: 1.01x while a tile sits in L3, 1.40-1.50x once the working set
 *         is streamed from DRAM (measured, see README section 20).
 *
 * The two functions below are the CPU half of that, and they keep the contract this header already has: the
 * bit-exact path is the reference, the F16C path must be indistinguishable from it. tests/f16_lanes.c proves that
 * over all 65536 patterns in both directions and builds the same test twice, with and without F16C, so the
 * fallback is exercised rather than assumed.
 *
 * If neither is fast enough, the honest summary from the measurements: widen in blocks of eight (never one value
 * per call), and only expect the win when the weights are too big to cache.
 * ------------------------------------------------------------------------------------------------------ */

#if defined(__F16C__) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define WUBU_F16_HAVE_F16C 1
#else
#define WUBU_F16_HAVE_F16C 0
#endif

/* float -> 16-bit cell, the same rounding the whole header uses (nearest, ties to even) */
static inline uint16_t wubu_f16_from_f32(float f)
{
    uint32_t bits;
    memcpy(&bits, &f, sizeof bits);
    /* the branchless encoder, proved bit-identical over all 2^32 inputs: 4.89x on real weights (in f16's normal
     * range) where the branchy form mispredicts, and 1.10x on adversarial random bit patterns */
    return wubu_f16_bits_from_f32_fast(bits);
}

/* Widely available even where F16C is not: eight values at a time, vectorised by the compiler, which is what
 * actually matters. out[i] = wubu_f16_to_f32(in[i]) for i in [0,8). */
static inline void wubu_f16_widen8(const uint16_t in[8], float out[8])
{
#if WUBU_F16_HAVE_F16C
    _mm256_storeu_ps(out, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (const void *) in)));
#else
    for (int i = 0; i < 8; ++i) out[i] = wubu_f16_to_f32(in[i]);
#endif
}

/* out[i] = wubu_f16_from_f32(in[i]) for i in [0,8), identical on both paths. */
static inline void wubu_f16_pack8(const float in[8], uint16_t out[8])
{
#if WUBU_F16_HAVE_F16C
    _mm_storeu_si128((__m128i *) (void *) out,
                     _mm256_cvtps_ph(_mm256_loadu_ps(in), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#else
    for (int i = 0; i < 8; ++i) out[i] = wubu_f16_from_f32(in[i]);
#endif
}

/* Whole arrays, block of eight plus a scalar tail. These are the calls a loader or a dequantiser should make. */
static inline void wubu_f16_widen_array(const uint16_t *in, float *out, size_t n)
{
    size_t i = 0;
    for (; n - i >= 8; i += 8) wubu_f16_widen8(in + i, out + i);   /* n - i, not i + 8: the latter wraps for huge n */
    for (; i < n; ++i) out[i] = wubu_f16_to_f32(in[i]);
}

static inline void wubu_f16_pack_array(const float *in, uint16_t *out, size_t n)
{
    size_t i = 0;
    for (; n - i >= 8; i += 8) wubu_f16_pack8(in + i, out + i);
    for (; i < n; ++i) out[i] = wubu_f16_from_f32(in[i]);
}


#endif /* WUBU_F16_BITS_H */
