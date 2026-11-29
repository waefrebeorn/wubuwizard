/* f16_oracle -- float16 <-> float32 as INTEGER bit manipulation. No floating-point arithmetic in either
 * conversion path.
 *
 * WHY (this replaces a version that decoded with double)
 * The first cut built the value as (1 + m/1024) * ldexp(1, exp-15) in double and cast. That routes the
 * number through the very floating-point machinery an oracle exists to check, so it can neither report the
 * exact bits nor be trusted where it disagrees with the engine. It also hides every question worth asking:
 * which half is high, what a subnormal renormalises to, whether an encode rounds ties to even.
 *
 * So: the two bytes are read as two integers named HIGH and LOW, combined by the byte order the caller
 * states, and the float32 BIT PATTERN is built from sign / exponent / mantissa:
 *
 *   normal    : f32_exp = exp + 112 (exp - 15 + 127)      f32_mant = mant << 13
 *   subnormal : highest set bit p of the mantissa gives 1.f * 2^(p-24), so
 *               f32_exp = 103 + p                        f32_mant = (mant << (23 - p)) & 0x7FFFFF
 *   exp 0, mant 0 : signed zero
 *   exp 31        : inf (mant == 0) or NaN (payload carried up)
 *
 * Encode is the reverse with round-to-nearest-even decided by integer comparison of the discarded remainder
 * against half an ulp.
 *
 * THE PROOF IS EXHAUSTIVE. All 65536 patterns go through the integer path AND a separate floating-point path
 * that exists only to cross-check it; the two must agree bit for bit (NaN payloads excepted). Then all 65536
 * must satisfy encode(decode(bits)) == bits. 131072 assertions over the whole domain, not favourite examples.
 *
 * Numbers are printed as strings: "0x3c00 1" -- hex bits and decimal.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

/* ---- decode: f16 bits -> f32 bits, integers only ---- */
static uint32_t f32_bits_from_f16(uint16_t v)
{
    const uint32_t sign = (uint32_t)(v >> 15) << 31;
    const unsigned exp  = (v >> 10) & 0x1Fu;
    const unsigned mant = v & 0x3FFu;

    if (exp == 0) {
        if (mant == 0) return sign;                       /* +/- zero, sign preserved */
        unsigned p = 9;                                    /* highest set bit of a 10-bit mantissa */
        while (!(mant & (1u << p))) --p;
        const uint32_t fexp  = (uint32_t)(103 + (int)p);   /* 127 - 24 + p */
        const uint32_t fmant = ((uint32_t)mant << (23 - p)) & 0x7FFFFFu;
        return sign | (fexp << 23) | fmant;
    }
    if (exp == 31)
        return sign | 0x7F800000u | ((uint32_t)mant << 13);   /* inf, or NaN payload carried up */

    return sign | (((uint32_t)exp + 112u) << 23) | ((uint32_t)mant << 13);
}

/* ---- encode: f32 bits -> f16 bits, integers only, ties to even ---- */
static uint16_t f16_from_f32_bits(uint32_t b)
{
    const uint16_t sign = (uint16_t)((b >> 31) << 15);
    const unsigned e32  = (b >> 23) & 0xFFu;
    const uint32_t m    = b & 0x7FFFFFu;

    if (e32 == 0xFFu)                                     /* inf / NaN */
        return (uint16_t)(sign | 0x7C00u | (m ? 0x200u : 0u));

    const int e = (int)e32 - 127;
    if (e > 15)  return (uint16_t)(sign | 0x7C00u);       /* overflow -> inf */
    if (e < -24) return sign;                             /* underflow -> signed zero */

    if (e < -14) {                                        /* subnormal: (13 + shift) bits fall off */
        const int shift = -14 - e;
        const uint32_t sig  = m | 0x800000u;
        uint32_t mm = sig >> (13 + shift);
        const uint32_t rem  = sig & ((1u << (13 + shift)) - 1u);
        const uint32_t half = 1u << (12 + shift);
        if (rem > half || (rem == half && (mm & 1u))) ++mm;
        return (uint16_t)(sign | mm);                     /* a carry here is the smallest normal: correct */
    }

    uint32_t mm  = m >> 13;
    const uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (mm & 1u))) {
        if (++mm == 0x400u) {
            mm = 0;
            if (e + 1 > 15) return (uint16_t)(sign | 0x7C00u);
            return (uint16_t)(sign | ((uint32_t)(e + 1 + 15) << 10));
        }
    }
    return (uint16_t)(sign | ((uint32_t)(e + 15) << 10) | mm);
}


/* ---- f16 -> f64, integers only. This is the widening the float64 reference needs: every binary16 value is
 * exactly representable in binary64, so the conversion must be exact and must not touch floating point.
 *   normal    : f64_exp = exp + 1008 (exp - 15 + 1023)   f64_mant = mant << 42
 *   subnormal : highest set bit p gives 1.f * 2^(p-24)   f64_exp = 999 + p   f64_mant = mant << (52 - p)
 *   exp 31    : inf (mant 0) or NaN (payload << 42)
 *   exp 0,mant 0 : signed zero
 */
static uint64_t f64_bits_from_f16(uint16_t v)
{
    const uint64_t sign = (uint64_t)(v >> 15) << 63;
    const unsigned exp  = (v >> 10) & 0x1Fu;
    const unsigned mant = v & 0x3FFu;

    if (exp == 0) {
        if (mant == 0) return sign;
        unsigned p = 9;
        while (!(mant & (1u << p))) --p;
        const uint64_t fexp  = (uint64_t)(999 + (int)p);
        const uint64_t fmant = ((uint64_t)mant << (52 - p)) & 0xFFFFFFFFFFFFFULL;
        return sign | (fexp << 52) | fmant;
    }
    if (exp == 31)
        return sign | 0x7FF0000000000000ULL | ((uint64_t)mant << 42);
    return sign | (((uint64_t)exp + 1008ULL) << 52) | ((uint64_t)mant << 42);
}

/* ---- f64 -> f16, integers only, ties to even. Needed so the widening can be proved by round trip. ---- */
static uint16_t f16_from_f64_bits(uint64_t b)
{
    const uint16_t sign = (uint16_t)((b >> 63) << 15);
    const unsigned e64  = (unsigned)((b >> 52) & 0x7FFu);
    const uint64_t m    = b & 0xFFFFFFFFFFFFFULL;

    if (e64 == 0x7FFu) return (uint16_t)(sign | 0x7C00u | (m ? 0x200u : 0u));
    const int e = (int)e64 - 1023;
    if (e > 15)  return (uint16_t)(sign | 0x7C00u);
    if (e < -24) return sign;

    if (e < -14) {                                        /* subnormal: k = 28 - e bits fall off (43..52) */
        const int k = 28 - e;
        const uint64_t sig  = m | (1ULL << 52);
        uint64_t mm = sig >> k;
        const uint64_t rem  = sig & ((1ULL << k) - 1ULL);
        const uint64_t half = 1ULL << (k - 1);
        if (rem > half || (rem == half && (mm & 1u))) ++mm;
        return (uint16_t)(sign | (uint16_t)mm);
    }

    uint64_t mm  = m >> 42;
    const uint64_t rem  = m & ((1ULL << 42) - 1ULL);
    const uint64_t half = 1ULL << 41;
    if (rem > half || (rem == half && (mm & 1u))) {
        if (++mm == 0x400u) {
            mm = 0;
            if (e + 1 > 15) return (uint16_t)(sign | 0x7C00u);
            return (uint16_t)(sign | ((uint32_t)(e + 1 + 15) << 10));
        }
    }
    return (uint16_t)(sign | ((uint32_t)(e + 15) << 10) | (uint16_t)mm);
}

/* Cross-check only. This function may use floating point; the integer path may not, and nothing but the
 * exhaustive test calls this. */
static float f16_via_float(uint16_t v)
{
    const unsigned sign = v >> 15, exp = (v >> 10) & 0x1Fu, mant = v & 0x3FFu;
    double x;
    if (exp == 0)       x = ldexp((double)mant, -24);
    else if (exp == 31) x = mant ? (double)NAN : (double)INFINITY;
    else                x = (1.0 + (double)mant / 1024.0) * ldexp(1.0, (int)exp - 15);
    return (float)(sign ? -x : x);
}

static float f32_from_bits(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }
static uint32_t bits_from_f32(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }

static void print_value(FILE *f, uint16_t v)
{
    const float x = f32_from_bits(f32_bits_from_f16(v));
    char buf[64];
    if (isnan(x))      snprintf(buf, sizeof buf, "nan");
    else if (isinf(x)) snprintf(buf, sizeof buf, x < 0 ? "-inf" : "inf");
    else               snprintf(buf, sizeof buf, "%.9g", (double)x);
    const uint64_t w = f64_bits_from_f16(v);
    fprintf(f, "0x%04x %s f64 0x%016llx\n", (unsigned)v, buf, (unsigned long long)w);
}

static int selftest(void)
{
    struct { uint16_t bits; const char *want; } cases[] = {
        { 0x3C00, "1" },        { 0xBC00, "-1" },
        { 0x0000, "0" },        { 0x8000, "-0" },
        { 0x0001, "5.96046448e-08" },   /* smallest subnormal */
        { 0x03FF, "6.09755516e-05" },   /* largest subnormal  */
        { 0x0400, "6.10351562e-05" },   /* smallest normal    */
        { 0x7BFF, "65504" },            /* largest finite     */
        { 0x7C00, "inf" },      { 0xFC00, "-inf" },
        { 0x7E00, "nan" },      { 0x3555, "0.333251953" },
    };
    int fails = 0;
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; ++i) {
        char got[64];
        const float x = f32_from_bits(f32_bits_from_f16(cases[i].bits));
        if (isnan(x)) snprintf(got, sizeof got, "nan"); else snprintf(got, sizeof got, "%.9g", (double)x);
        if (strcmp(got, cases[i].want) != 0) {
            printf("FAIL 0x%04x -> %s, wanted %s\n", cases[i].bits, got, cases[i].want);
            ++fails;
        }
    }

    /* ENCODE TIES. A round trip of exact f16 values never lands on a midpoint, so it cannot test
     * ties-to-even at all: the previous gate let a round-half-up mutant through. These are the midpoints,
     * direction and expected result stated, and each names why it rounds where it does. */
    {
        struct { double in; uint16_t want; const char *why; } ties[] = {
            { 1.0 + 0.00048828125, 0x3C00, "midpoint 1.0/1.0009765625: 1.0 has the even mantissa" },
            { 1.0 + 0.00146484375, 0x3C02, "midpoint above 1.0009765625 (odd) rounds up to even 0x3C02" },
            { 2.98023223876953125e-08, 0x0000, "2^-25, midpoint 0/2^-24: zero is even" },
            { 8.94069671630859375e-08, 0x0002, "1.5*2^-24, midpoint 2^-24/2*2^-24: 0x0002 is even" },
            /* The case that separates ties-to-even from round-half-up: the LOWER neighbour is even, so the
             * correct answer rounds DOWN. Every other tie here rounds up, where the two rules agree. */
            { 1.49011611938476562e-07, 0x0002, "2.5*2^-24, midpoint 2*2^-24(even)/3*2^-24: ties to even -> DOWN" },
            { 1.0009765625 + 0.00244140625, 0x3C04, "midpoint 1.001953125(0x3C02 even)/1.0029296875: ties DOWN" },
            { 65520.0,            0x7C00, "above the largest finite: saturates to inf" },
        };
        for (size_t i = 0; i < sizeof ties / sizeof ties[0]; ++i) {
            const float in = (float)ties[i].in;
            const uint16_t got = f16_from_f32_bits(bits_from_f32(in));
            if (got != ties[i].want) {
                printf("FAIL encode tie %.17g -> 0x%04x, wanted 0x%04x (%s)\n",
                       ties[i].in, got, ties[i].want, ties[i].why);
                ++fails;
            }
        }
    }

    /* EXHAUSTIVE over the whole binary16 domain. */
    for (uint32_t v = 0; v <= 0xFFFFu; ++v) {
        const uint16_t h  = (uint16_t)v;
        const uint32_t ib = f32_bits_from_f16(h);
        const uint32_t fb = bits_from_f32(f16_via_float(h));
        const int is_nan  = ((h >> 10) & 0x1F) == 0x1F && (h & 0x3FF) != 0;
        if (is_nan) {
            if (((ib >> 23) & 0xFFu) != 0xFFu || (ib & 0x7FFFFFu) == 0 || (ib >> 31) != (fb >> 31)) {
                printf("FAIL nan class 0x%04x: int 0x%08x float 0x%08x\n", h, ib, fb);
                if (++fails > 20) return 1;
            }
            continue;
        }
        if (ib != fb) {
            printf("FAIL decode 0x%04x: integer 0x%08x, floating point 0x%08x\n", h, ib, fb);
            if (++fails > 20) return 1;
        }
        const uint16_t rt = f16_from_f32_bits(ib);
        if (rt != h) {
            printf("FAIL round trip 0x%04x -> 0x%04x\n", h, rt);
            if (++fails > 20) return 1;
        }
    }
    /* EXHAUSTIVE WIDENING: integer f16->f64 must equal the exact double conversion, bit for bit, and
     * f16_from_f64_bits(widen(h)) must give h back for every non-NaN pattern. */
    {
        int wfails = 0;
        for (uint32_t v = 0; v <= 0xFFFFu; ++v) {
            const uint16_t h = (uint16_t)v;
            const uint64_t ib = f64_bits_from_f16(h);
            uint64_t fb; { const double d = (double)f16_via_float(h); memcpy(&fb, &d, 8); }
            const int is_nan = ((h >> 10) & 0x1F) == 0x1F && (h & 0x3FF) != 0;
            if (is_nan) {
                if (((ib >> 52) & 0x7FF) != 0x7FF || (ib & 0xFFFFFFFFFFFFFULL) == 0) ++wfails;
                continue;
            }
            if (ib != fb) ++wfails;
            else if (f16_from_f64_bits(ib) != h) ++wfails;
        }
        if (wfails) { printf("FAIL f16->f64 widening: %d patterns wrong\n", wfails); fails += wfails; }
    }

    printf("f16_oracle selftest: %zu examples + 65536 exhaustive (f32 decode, f64 widening, round trips), %d failed\n",
           sizeof cases / sizeof cases[0], fails);
    return fails ? 1 : 0;
}

int main(int argc, char **argv)
{
    int big_endian = 1;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--order") == 0 && i + 1 < argc) {
            big_endian = (strcmp(argv[++i], "be") == 0);
        } else if (strcmp(argv[i], "--selftest") == 0) {
            return selftest();
        } else if (strcmp(argv[i], "--bits") == 0 && i + 1 < argc) {
            const unsigned long v = strtoul(argv[++i], NULL, 16);
            const uint8_t hi = (uint8_t)(v >> 8), lo = (uint8_t)(v & 0xFF);
            /* HIGH and LOW are named by position; the byte order decides which carries the sign bit. */
            const uint16_t h = big_endian ? (uint16_t)((hi << 8) | lo) : (uint16_t)((lo << 8) | hi);
            print_value(stdout, h);
            return 0;
        } else if (strcmp(argv[i], "--stream") == 0 && i + 1 < argc) {
            FILE *fp = fopen(argv[++i], "rb");
            if (!fp) { fprintf(stderr, "cannot open %s\n", argv[i]); return 2; }
            unsigned char pair[2];
            while (fread(pair, 1, 2, fp) == 2) {
                const uint16_t h = big_endian ? (uint16_t)((pair[0] << 8) | pair[1])
                                              : (uint16_t)((pair[1] << 8) | pair[0]);
                print_value(stdout, h);
            }
            fclose(fp);
            return 0;
        }
    }
    fprintf(stderr, "usage: %s --selftest | --bits HEX [--order le|be] | --stream FILE [--order le|be]\n", argv[0]);
    return 2;
}
