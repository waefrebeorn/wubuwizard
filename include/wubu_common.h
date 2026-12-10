/* wubu_common.h - ONE canonical home for the small helpers that were
 * copy-pasted across src/ and tools/ (survey 2026-12-10, REORG.md):
 * wall-clock seconds (26 copies of now_s/now/now_sec), half<->float
 * conversion (12x f16_to_f32, 8x f32_to_f16, 4x h2f), FNV-1a string hash
 * (7x in src alone, under three different bodies sharing one name).
 *
 * Semantics notes (the copies were NOT all identical):
 * - wb_f32_to_f16 is round-to-nearest-even. Every previous src/ copy
 *   truncated (mant >> 13). Converting a call site can change stored
 *   half bits by 1 ulp; that is the bug fix, not a regression.
 * - wb_f16_to_f32 decodes subnormals correctly. wubu_kv_q8.c's copy
 *   encoded subnormal mantissas as fp32 subnormals (off by 2^112);
 *   expert scales as small as 4.5e-05 are subnormal halfs.
 * - FNV: wb_fnv1a64_str uses the true 64-bit offset basis
 *   14695981039346656037. wubu_lmcache.c / wubu_loopguard.c used
 *   1469598103934665603 (one digit short) - deliberately NOT converted;
 *   see REORG.md. wb_fnv1a32_str is the 32-bit string form.
 * - wubu_iq_c11.c keeps its F16C-intrinsic h2f: same semantics, faster
 *   in the quant hot path. Scalar kernels should call wb_f16_to_f32.
 *
 * tools/ probes are standalone by design and keep their local copies;
 * new code includes this header instead of pasting a fifth copy. */
#ifndef WUBU_COMMON_H
#define WUBU_COMMON_H

#include <stdint.h>
#include <string.h>
#include <time.h>

static inline double wb_now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec / 1e9;
}

static inline float wb_f16_to_f32(uint16_t h)
{
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu, m = h & 0x3ffu, out;
    if (e == 0) {
        if (m == 0) {
            out = sign;
        } else { /* subnormal: normalize */
            e = 1;
            while (!(m & 0x400u)) { m <<= 1; e--; }
            out = sign | ((e - 15u + 127u) << 23) | ((m & 0x3ffu) << 13);
        }
    } else if (e == 31u) {
        out = sign | 0x7f800000u | (m ? ((m << 13) | 0x400000u) : 0u); /* NaN: payload<<13, quieted (F16C) */
    } else {
        out = sign | ((e - 15u + 127u) << 23) | (m << 13);
    }
    float r;
    memcpy(&r, &out, sizeof r);
    return r;
}

static inline uint16_t wb_f32_to_f16(float f)
{
    uint32_t x;
    memcpy(&x, &f, sizeof x);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = (int32_t) ((x >> 23) & 0xffu);
    int32_t e = exp - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (exp == 0xff) return (uint16_t) (sign | 0x7c00u | (m ? 0x200u : 0u)); /* inf / nan */
    if (e >= 31) return (uint16_t) (sign | 0x7c00u); /* finite overflow -> inf */
    if (e <= 0) { /* subnormal half, round-to-nearest-even */
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const uint32_t shift = 14u - (uint32_t) e;
        const uint32_t half = (m + ((1u << (shift - 1u)) - 1u) + ((m >> shift) & 1u)) >> shift;
        return (uint16_t) (sign | half);
    }
    uint32_t mant = m + 0xfffu + ((m >> 13) & 1u);
    if (mant >= 0x800000u) { mant &= 0x7fffffu; e++; if (e >= 31) return (uint16_t) (sign | 0x7c00u); }
    return (uint16_t) (sign | ((uint32_t) e << 10) | (mant >> 13));
}

static inline uint64_t wb_fnv1a64_str(const char *s)
{
    uint64_t h = UINT64_C(14695981039346656037);
    while (*s) {
        h ^= (unsigned char) *s++;
        h *= UINT64_C(1099511628211);
    }
    return h;
}

static inline uint32_t wb_fnv1a32_str(const char *s)
{
    uint32_t h = 0x811c9dc5u;
    for (; *s; s++) { h ^= (unsigned char) *s; h *= 0x01000193u; }
    return h;
}

#endif /* WUBU_COMMON_H */
