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

/* binary32 bits -> binary16 bits, integer bit work only (no float, no library call).
 *
 * Rounding is round-to-nearest-even, overflow saturates to infinity, and NaN stays NaN with a non-zero payload.
 * Carries out of the mantissa are allowed to bump the exponent, which is exactly the correct rounding direction
 * for the values that sit just below a power of two.
 *
 * The other direction lives above as wubu_f32_bits_from_f16(); this is the same header so there is one owner of
 * f16 encoding, and no other file invents its own converter. */
static inline uint16_t wubu_f16_bits_from_f32(uint32_t f)
{
    const uint32_t sign = (f >> 16) & 0x8000u;
    const uint32_t mag  = f & 0x7fffffffu;

    if (mag >= 0x7f800000u) {                       /* inf or NaN */
        if (mag == 0x7f800000u) return (uint16_t)(sign | 0x7c00u);
        uint16_t pay = (uint16_t)((mag >> 13) & 0x03ffu);
        if (!pay) pay = 1u;                          /* NaN must not become inf */
        return (uint16_t)(sign | 0x7c00u | pay);
    }

    const int e = (int)((mag >> 23) & 0xffu);
    const uint32_t m = mag & 0x7fffffu;

    if (e == 0) return (uint16_t)sign;               /* f32 subnormal: far below f16 range */

    const int he = e - 127 + 15;
    if (he >= 31) return (uint16_t)(sign | 0x7c00u); /* overflow -> inf */

    if (he <= 0) {                                   /* f16 subnormal or zero */
        const int sh = 13 + (1 - he);
        if (sh >= 25) return (uint16_t)sign;
        const uint32_t mm   = m | 0x800000u;         /* implicit leading 1, 24 bits */
        const uint32_t q    = mm >> sh;
        const uint32_t rem  = mm & ((1u << sh) - 1u);
        const uint32_t half = 1u << (sh - 1);
        uint32_t r = q;
        if (rem > half || (rem == half && (r & 1u))) r++;
        return (uint16_t)(sign | r);
    }

    const uint32_t q   = m >> 13;
    const uint32_t rem = m & 0x1fffu;
    uint16_t out = (uint16_t)(sign | ((uint32_t)he << 10) | q);
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) out++;
    return out;
}

#endif /* WUBU_F16_BITS_H */
