/* bench_f16_converters.c -- the brain's four f32->f16 converters, compared against the owner header.
 *
 * This is an audit, not a benchmark-forever: the same mathematical operation is implemented four times
 * (act_quant, kv_q8, sd_ops, tensor_store) with three DIFFERENT results, while include/wubu_f16_bits.h
 * -- the owner, proved over all 2^32 inputs -- sits in the same tree. The copy count is the defect the
 * angel-coder covenant names; the differing numerics are the reason it matters.
 *
 * Reported for each copy:
 *   ns/value on scale-like data (what the quantisers actually convert)
 *   how many of all 65536 f16 patterns it disagrees with, versus the owner
 *   the worst ulp distance of those disagreements
 * and, because a "project-wide speedup" claim needs it, the maximum share of a token these conversions
 * could possibly account for.
 *
 * Build: cc -O2 -std=c11 -march=native -I include -o tools/bench_f16_converters tools/bench_f16_converters.c -lm
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include "wubu_f16_bits.h"

/* ---- copy 1: act_quant (wubu_act_quant.c) -- nearest, ties to even, subnormals handled */
static uint16_t conv_act_quant(float f)
{
    uint32_t x; memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t expo = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    if (expo == 0xFFu) return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0u));
    int32_t e = (int32_t)expo - 127 + 15;
    if (e >= 0x1F) return (uint16_t)(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        const uint32_t shift = (uint32_t)(14 - e);
        uint32_t h = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (h & 1u))) h++;
        return (uint16_t)(sign | h);
    }
    /* the tail of the real function rounds ties to even as well */
    const uint32_t h = (uint32_t)e << 10 | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    return (uint16_t)(sign | (rem > 0x1000u || (rem == 0x1000u && (h & 1u)) ? h + 1u : h));
}

/* ---- copy 2: kv_q8 (wubu_kv_q8.c) -- TRUNCATES, flushes subnormals, NaN becomes inf */
static uint16_t conv_kv_q8(float f)
{
    uint32_t x; memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t)((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (e <= 0) return (uint16_t)sign;
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | ((uint32_t)e << 10) | (mant >> 13));
}

/* ---- copy 3: sd_ops (wubu_sd_ops.c) -- round half UP, not ties to even */
static uint16_t conv_sd_ops(float f)
{
    union { float f; uint32_t u; } u; u.f = f;
    uint32_t x = u.u;
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t)((x >> 23) & 0xFF) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        m |= 0x800000u;
        m >>= (14 - e);
        return (uint16_t)(sign | (m >> 13));
    }
    uint32_t half = sign | ((uint32_t)e << 10) | (m >> 13);
    if (m & 0x1000u) half++;
    return (uint16_t)half;
}

/* ---- copy 4: tensor_store (wubu_tensor_store.c) -- subnormals truncated, NaN becomes inf */
static uint16_t conv_tensor_store(float x_)
{
    uint32_t u; memcpy(&u, &x_, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xffu);
    uint32_t mant = u & 0x7fffffu;
    if (exp == 0xff) return (uint16_t)(sign | 0x7c00u);
    int32_t e = exp - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = 14u - (uint32_t)e;
        return (uint16_t)(sign | (mant >> shift));
    }
    uint32_t h = sign | ((uint32_t)e << 10) | (mant >> 13);
    if (mant & 0x1000u) h++;                 /* round half up */
    return (uint16_t)h;
}

static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + 1e-9 * t.tv_nsec; }

struct impl { const char *name; uint16_t (*fn)(float); };
static const struct impl IMPLS[] = {
    { "act_quant",     conv_act_quant },
    { "kv_q8",         conv_kv_q8 },
    { "sd_ops",        conv_sd_ops },
    { "tensor_store",  conv_tensor_store },
    { "OWNER (f16_bits)", wubu_f16_from_f32 },
};

int main(void)
{
    enum { N = 1 << 20 };
    static float v[N];
    unsigned st = 12345;
    /* scale-like data: what the quantisers convert (0.001 .. 1.0, all normal in f16) */
    for (int i = 0; i < N; ++i) {
        st = st * 1664525u + 1013904223u;
        v[i] = 0.001f + (float)(st >> 8) / (float)(1u << 24);
    }

    printf("%-18s %10s %12s %10s %8s\n", "converter", "ns/value", "vs owner", "disagree", "max ulp");
    double owner_ns = 0.0;
    static float g_rand[4096];
    static uint16_t g_ref[4096];
    for (int i = 0; i < 4096; ++i) {
        st = st * 1664525u + 1013904223u;
        const uint32_t bits = (st << 8) | (st >> 24);
        memcpy(&g_rand[i], &bits, 4);
        g_ref[i] = wubu_f16_from_f32(g_rand[i]);
    }
    /* per-pattern disagreement over every f16-representable value's neighbourhood */
    for (size_t k = 0; k < sizeof IMPLS / sizeof IMPLS[0]; ++k) {
        double best = 1e9;
        for (int rep = 0; rep < 3; ++rep) {
            const double t0 = now_s();
            uint32_t acc = 0;
            for (int i = 0; i < N; ++i) acc += IMPLS[k].fn(v[i]);
            const double dt = now_s() - t0;
            if (dt < best) best = dt;
            if (acc == 0xDEADBEEF) printf(" ");   /* keep the loop */
        }
        const double ns = best / N * 1e9;
        if (k == 4) owner_ns = ns;

        /* disagreement sweep: all 65536 f16 values widened back, plus a dense sweep of f32 inputs */
        long disagree = 0; long max_ulp = 0;
        for (uint32_t h = 0; h < 0x10000u; ++h) {
            const float f = wubu_f16_to_f32((uint16_t)h);
            const uint16_t a = IMPLS[k].fn(f), b = wubu_f16_from_f32(f);
            if (a != b) {
                disagree++;
                const long d = labs((long)a - (long)b);
                if (d > max_ulp) max_ulp = d;
            }
        }
        /* the SAME 4096 inputs for every converter: drawing again per converter compared different values and
         * made the owner "disagree with itself" 3273 times */
        for (int i = 0; i < 4096; ++i) {
            const uint16_t a = IMPLS[k].fn(g_rand[i]);
            if (a != g_ref[i]) {
                disagree++;
                const long d = labs((long)a - (long)g_ref[i]);
                if (d > max_ulp) max_ulp = d;
            }
        }
        printf("%-18s %10.3f %11.2fx %10ld %8ld\n", IMPLS[k].name, ns,
               owner_ns > 0 ? ns / owner_ns : 0.0, disagree, max_ulp);
    }

    /* what share of a token could conversions possibly be? */
    {
        /* ~86k block scales per token: 1200 matvecs x ~72 q8_0 blocks (2304/32) */
        const double per_token = 1200.0 * 72.0;
        const double ns_owner = owner_ns;
        const double slowest = 4.0;   /* generous upper bound for any copy */
        printf("\nper-token scale conversions ~%.0f; at the owner's %.3f ns/value that is %.1f us,\n"
               "i.e. %.4f%% of a 333 ms token. Even the slowest copy cannot move the token rate.\n",
               per_token, ns_owner, per_token * ns_owner / 1000.0,
               100.0 * per_token * ns_owner / 1e9 / 0.333);
        printf("at a 4 ns/value upper bound: %.1f us = %.4f%%.\n",
               per_token * slowest / 1000.0, 100.0 * per_token * slowest / 1e9 / 0.333);
    }
    return 0;
}
