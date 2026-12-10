/* Prove the engine's copied header is 1:1 with the library's, bit for bit, over EVERY binary16 pattern.
 * Two translation units on purpose: both headers define static inline functions with the same names, so they cannot
 * share a TU, and keeping them apart is what makes this a comparison of two implementations rather than of one.
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>

float f_engine(uint16_t h);   /* include/wubu_f16_bits.h   (the copy in the engine) */
float f_library(uint16_t h);  /* wubu-f16-bits/src/...     (the owner) */
uint16_t r_engine(float v);
uint16_t r_library(float v);

int main(void)
{
    int bad_widen = 0, bad_narrow = 0;
    uint16_t first_bad = 0; float fb_e = 0, fb_l = 0;
    for (uint32_t i = 0; i < 65536u; ++i) {
        const uint16_t h = (uint16_t)i;
        const float a = f_engine(h), b = f_library(h);
        if (memcmp(&a, &b, sizeof(float)) != 0) {
            if (!bad_widen) { first_bad = h; fb_e = a; fb_l = b; }
            ++bad_widen;
        }
    }
    /* Narrowing: every f32 that is exactly representable, plus a dense sweep of magnitudes and mantissas. */
    for (uint32_t h = 0; h < 65536u; h += 1) {
        const float v = f_library((uint16_t)h);            /* exact in f16 by construction */
        const uint16_t a = r_engine(v), b = r_library(v);
        if (a != b) ++bad_narrow;
    }
    /* Plus values that are NOT exact, so the rounding rule itself is exercised. */
    for (uint64_t bits = 0; bits < 0x7f800000ull; bits += 4099ull) {
        const uint32_t u = (uint32_t)bits;
        float v; memcpy(&v, &u, 4);
        if (v != v) continue;
        if (r_engine(v) != r_library(v)) ++bad_narrow;
    }
    printf("widen  : %d mismatches out of 65536\n", bad_widen);
    if (bad_widen) printf("  first: h=0x%04x engine=%.9g library=%.9g\n", first_bad, fb_e, fb_l);
    printf("narrow : %d mismatches (all exact halves + 522k inexact patterns)\n", bad_narrow);
    printf("%s\n", (bad_widen == 0 && bad_narrow == 0) ? "1:1 -- the copy and the owner agree bit for bit"
                                                       : "DIVERGED -- the copy is not the owner");
    return (bad_widen || bad_narrow) ? 1 : 0;
}
