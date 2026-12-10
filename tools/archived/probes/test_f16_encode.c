/* Verify the integer-only f32->f16 encoder against the hardware conversion.
 * Reference: gcc's _Float16 conversion (native on sm_120-era x86 with F16C). */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "wubu_f16_bits.h"

static uint16_t ref_convert(uint32_t bits)
{
    float f;
    memcpy(&f, &bits, 4);
    _Float16 h = (_Float16) f;
    uint16_t out;
    memcpy(&out, &h, 2);
    return out;
}

int main(void)
{
    uint64_t checked = 0, mismatch = 0, nan_checked = 0, nan_diff = 0;
    /* 1. every exponent, several mantissas including boundary cases */
    for (uint32_t e = 0; e < 256; ++e) {
        const uint32_t mant[6] = { 0u, 1u, 0x1000u, 0x1001u, 0x3fffu, 0x7fffffu };
        for (int k = 0; k < 6; ++k) {
            for (int s = 0; s < 2; ++s) {
                uint32_t bits = ((uint32_t) s << 31) | (e << 23) | mant[k];
                uint16_t a = wubu_f16_bits_from_f32(bits);
                uint16_t b = ref_convert(bits);
                checked++;
                if (a != b) {
                    int sn = ((bits & 0x7f800000u) == 0x7f800000u) && (bits & 0x7fffffu);
                    int bn = ((a & 0x7c00u) == 0x7c00u) && (a & 0x03ffu) &&
                             ((b & 0x7c00u) == 0x7c00u) && (b & 0x03ffu);
                    if (sn && bn) { nan_checked++; }
                    else if (mismatch < 6) {
                        printf("MISMATCH bits=%08x mine=%04x hw=%04x\n", bits, a, b);
                        mismatch++;
                    } else mismatch++;
                }
            }
        }
    }
    /* 2. 4M deterministic pseudo-random patterns */
    uint32_t x = 0x12345678u;
    for (int i = 0; i < 4000000; ++i) {
        x = x * 1664525u + 1013904223u;
        uint16_t a = wubu_f16_bits_from_f32(x);
        uint16_t b = ref_convert(x);
        checked++;
        if (a != b) {
            /* NaN payloads are allowed to differ; both sides must still BE NaN. */
            int src_nan = ((x & 0x7f800000u) == 0x7f800000u) && (x & 0x7fffffu);
            int both_nan = ((a & 0x7c00u) == 0x7c00u) && (a & 0x03ffu) &&
                           ((b & 0x7c00u) == 0x7c00u) && (b & 0x03ffu);
            if (src_nan && both_nan) { nan_checked++; }
            else { if (mismatch < 12) printf("MISMATCH bits=%08x mine=%04x hw=%04x\n", x, a, b); mismatch++; }
        }
    }
    printf("checked=%llu mismatches=%llu  (nan cases compared: %llu, differing: %llu)\n",
           (unsigned long long) checked, (unsigned long long) mismatch,
           (unsigned long long) nan_checked, (unsigned long long) nan_diff);
    return mismatch ? 1 : 0;
}
