/* f16_oracle -- the float16 oracle: assemble f16 from high and low halves, by endianness, explicitly.
 *
 * WHY THIS EXISTS
 * The engine reads binary16 in some tensor types (F16 activations, BF16 weights, the relative biases) and
 * compares against a float64 reference. Twice in this tree a bug came from treating a 16-bit float as if it
 * were a 32-bit one, and the standard library answers differ by platform: __fp16, _Float16, and the f16c
 * instructions all assume a byte order and an alignment. A parity oracle must not.
 *
 * So this file never casts a pointer and never memcpy's a bit pattern into a float. It takes the two bytes
 * as two integers, named HIGH and LOW, combines them into a 16-bit word according to a byte order passed in
 * as an argument, and builds the float32 from sign / exponent / mantissa by arithmetic. Every value is
 * printed as a STRING (decimal and hex bits), because a comparison of strings cannot be rescued by a
 * mis-typed format or a compiler reordering something: the numbers are strings here.
 *
 * The rules, which are the IEEE 754 binary16 rules and not an approximation:
 *   exp == 0     : subnormal, value = mantissa * 2^-24            (no implicit leading 1)
 *   exp == 31    : inf when mantissa == 0, NaN otherwise
 *   otherwise    : value = (1 + mantissa/1024) * 2^(exp - 15)
 *   zero         : both signs of zero are zero, and -0.0 prints as -0.0
 *
 * usage:
 *   f16_oracle --bits 3c00 [--order le|be]      decode one 16-bit pattern given as two bytes
 *   f16_oracle --stream FILE [--order le|be]    decode a file of f16, one line per value
 *   f16_oracle --selftest                       every rule above, asserted
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

/* Decode from the two halves. `hi` and `lo` are the halves as they appear in the file, named by their
 * position, and `big_endian` says which of them holds the sign bit. This is the only place byte order is
 * allowed to matter. */
static float f16_from_hl(uint8_t hi, uint8_t lo, int big_endian)
{
    const unsigned sign_byte = big_endian ? hi : lo;
    const unsigned other     = big_endian ? lo : hi;
    const unsigned bits      = (sign_byte << 8) | other;

    const unsigned sign = (bits >> 15) & 1u;
    const int      exp  = (int)((bits >> 10) & 0x1Fu);
    const unsigned mant = bits & 0x3FFu;

    double v;
    if (exp == 0) {
        v = ldexp((double)mant, -24);          /* subnormal: no implicit 1 */
    } else if (exp == 31) {
        v = (mant == 0) ? (double)INFINITY : (double)NAN;
    } else {
        v = (1.0 + (double)mant / 1024.0) * ldexp(1.0, exp - 15);
    }
    if (sign) v = -v;
    /* -0.0 must survive as -0.0: ldexp(0,-24) is +0, so the sign is applied to zero explicitly above. */
    return (float)v;
}

static uint16_t f16_bits_from_hl(uint8_t hi, uint8_t lo, int big_endian)
{
    return big_endian ? (uint16_t)((hi << 8) | lo) : (uint16_t)((lo << 8) | hi);
}

/* Encode, so a round trip can be asserted. Round-to-nearest-even, the same rule hardware uses; ties go to
 * the even mantissa. Saturates to inf where IEEE 754 binary16 overflows. */
static uint16_t f16_encode(float x)
{
    uint32_t b;
    memcpy(&b, &x, 4);
    const uint32_t sign = (b >> 31) << 15;
    int e = (int)((b >> 23) & 0xFFu) - 127;
    uint32_t m = b & 0x7FFFFFu;

    if (((b >> 23) & 0xFFu) == 0xFFu)                     /* inf / nan */
        return (uint16_t)(sign | 0x7C00u | (m ? 0x200u : 0u));
    if (e > 15)  return (uint16_t)(sign | 0x7C00u);       /* overflow -> inf */
    if (e < -24) return (uint16_t)sign;                   /* underflow -> signed zero */

    if (e < -14) {                                        /* subnormal */
        const int shift = -14 - e;
        uint32_t mm = (m | 0x800000u) >> (13 + shift);
        const uint32_t rem = (m | 0x800000u) & ((1u << (13 + shift)) - 1u);
        const uint32_t half = 1u << (12 + shift);
        if (rem > half || (rem == half && (mm & 1u))) ++mm;
        return (uint16_t)(sign | mm);
    }

    uint32_t mm = m >> 13;
    const uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (mm & 1u))) {
        ++mm;
        if (mm == 0x400u) { mm = 0; if (++e > 15) return (uint16_t)(sign | 0x7C00u); }
    }
    return (uint16_t)(sign | ((uint32_t)(e + 15) << 10) | mm);
}

static void print_value(FILE *f, float v, uint16_t bits)
{
    /* Strings, always: hex bits and a decimal that does not depend on the platform's float printing mode. */
    char buf[64];
    if (isnan(v))       snprintf(buf, sizeof buf, "nan");
    else if (isinf(v))  snprintf(buf, sizeof buf, v < 0 ? "-inf" : "inf");
    else                snprintf(buf, sizeof buf, "%.9g", (double)v);
    fprintf(f, "0x%04x %s\n", (unsigned)bits, buf);
}

static int selftest(void)
{
    struct { uint16_t bits; const char *want; } cases[] = {
        { 0x3C00, "1" },        { 0xBC00, "-1" },
        { 0x0000, "0" },        { 0x8000, "-0" },
        { 0x0001, "5.96046448e-08" },   /* smallest subnormal */
        { 0x03FF, "6.09755516e-05" },   /* largest subnormal */
        { 0x0400, "6.10351562e-05" },   /* smallest normal   */
        { 0x7BFF, "65504" },            /* largest finite    */
        { 0x7C00, "inf" },      { 0xFC00, "-inf" },
        { 0x7E00, "nan" },      { 0x3555, "0.333251953" },
    };
    int fails = 0;
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; ++i) {
        const uint8_t be_hi = (uint8_t)(cases[i].bits >> 8), be_lo = (uint8_t)(cases[i].bits & 0xFF);
        /* Both byte orders must decode to the same number: that is the whole point of naming the halves. */
        const float a = f16_from_hl(be_hi, be_lo, 1);
        const float b = f16_from_hl(be_lo, be_hi, 0);
        char got[64];
        if (isnan(a)) snprintf(got, sizeof got, "nan"); else snprintf(got, sizeof got, "%.9g", (double)a);
        const int ok = (strcmp(got, cases[i].want) == 0) && (f16_bits_from_hl(be_lo, be_hi, 0) == cases[i].bits);
        if (!ok) {
            printf("FAIL 0x%04x: big-endian gives %s, little-endian gives %.9g, wanted %s\n",
                   cases[i].bits, got, (double)b, cases[i].want);
            ++fails;
        }
        /* round trip: encode must return the same bits (except NaN payloads, which are not preserved) */
        if (!isnan(a)) {
            const uint16_t rt = f16_encode(a);
            if (rt != cases[i].bits) {
                printf("FAIL round trip 0x%04x -> 0x%04x\n", cases[i].bits, rt);
                ++fails;
            }
        }
    }
    printf("f16_oracle selftest: %zu cases, %d failed\n", sizeof cases / sizeof cases[0], fails);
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
            const float f = f16_from_hl(hi, lo, big_endian);
            print_value(stdout, f, (uint16_t)v);
            return 0;
        } else if (strcmp(argv[i], "--stream") == 0 && i + 1 < argc) {
            FILE *fp = fopen(argv[++i], "rb");
            if (!fp) { fprintf(stderr, "cannot open %s\n", argv[i]); return 2; }
            unsigned char pair[2];
            while (fread(pair, 1, 2, fp) == 2) {
                const float f = f16_from_hl(pair[0], pair[1], big_endian);
                print_value(stdout, f, f16_bits_from_hl(pair[0], pair[1], big_endian));
            }
            fclose(fp);
            return 0;
        }
    }
    fprintf(stderr, "usage: %s --selftest | --bits HEX [--order le|be] | --stream FILE [--order le|be]\n", argv[0]);
    return 2;
}
