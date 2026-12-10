/* q2q8_nt_parity.c -- does the single-expert, MULTI-TOKEN Q2_0 x Q8_0 kernel match a host reference?
 *
 * Why this probe exists
 * ---------------------
 * The down projection costs 0.68 ms per call with f32 activations while the gate/up group costs 0.13 ms for twice the
 * MACs. Both are resident, both are one round trip, both read the same Q2_0-style slabs -- so the difference is the
 * arithmetic: the down path compares f32 activations with a warp-per-row GEMV (measured ~38 GFLOP/s) while the group
 * path feeds Q8_0 activations to a fused kernel (~650 GFLOP/s on the same chip).
 *
 * `wubu_cuda_resident_q2q8_nt` already exists and is single-expert with per-token activation stride, i.e. exactly the
 * shape of the down projection when the batch is the TOKEN axis instead of the expert axis. Before it is wired into the
 * engine it has to prove itself the same way the NVFP4 kernel did: parity against a double-precision reference over the
 * exact bytes handed to the kernel. A kernel that is merely finite is not proven -- a stride or repack bug produces
 * calm, finite, wrong numbers (this file's sibling probe q2_multi_scan was written after exactly that failure mode).
 *
 * The reference is computed from the SAME quantised activation bytes, not from the original floats: Q8_0 is lossy by
 * construction, so comparing against the pre-quantisation values would measure the quantiser, not the kernel.
 *
 * Build: cc -O2 -mavx2 -mfma -o /tmp/q2q8_nt_parity tools/q2q8_nt_parity.c -Iinclude -Llib -lwubu_cuda -ldl -lm
 * Run:   /tmp/q2q8_nt_parity [seed]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <dlfcn.h>

#define K       1152            /* down projection input width            */
#define N_OUT   2304            /* down projection output width           */
#define NT      4               /* tokens batched into one submission     */
#define Q2V     64              /* values per Q2_0 block                  */
#define Q2B     18              /* bytes per Q2_0 block: f16 d + 64 x 2b  */
#define Q8V     32              /* values per Q8_0 block                  */
#define Q8B     34              /* bytes per Q8_0 block: f16 d + 32 x i8  */

static float f16_to_f32(uint16_t h)
{
    const uint32_t s = (uint32_t)(h >> 15) & 1u;
    uint32_t e = (uint32_t)(h >> 10) & 0x1fu;
    uint32_t m = (uint32_t)h & 0x3ffu;
    float r;
    if (e == 0)       r = (float)m * (1.0f / 16777216.0f);
    else if (e == 31) r = 0.0f;          /* host convention: exp 31 -> 0, never NaN */
    else              r = (1.0f + (float)m / 1024.0f) * ldexpf(1.0f, (int)e - 15);
    return s ? -r : r;
}

static uint16_t f32_to_f16(float f)
{
    /* Only ever asked for signed values with a modest exponent here: the quantiser divides by 127, so the input is
     * bounded by the activation magnitude and the result stays well inside f16's normal range. */
    const union { float f; uint32_t u; } v = { f };
    const uint32_t s = (v.u >> 16) & 0x8000u;
    int32_t e = (int32_t)((v.u >> 23) & 0xffu) - 127 + 15;
    uint32_t m = (v.u >> 13) & 0x3ffu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) e = 30;
    return (uint16_t)(s | ((uint32_t)e << 10) | m);
}

typedef int (*nt_fn)(long long, const void *, unsigned long long,
                     const void *, int, int, int, float *, int);

int main(int argc, char **argv)
{
    const unsigned seed = (argc > 1) ? (unsigned)strtoul(argv[1], NULL, 10) : 1u;
    srand(seed);

    void *h = dlopen("lib/libwubu_cuda.so", RTLD_NOW | RTLD_GLOBAL);
    if (!h) { printf("dlopen: %s\n", dlerror()); return 2; }
    nt_fn fn = (nt_fn)dlsym(h, "wubu_cuda_resident_q2q8_nt");
    if (!fn) { printf("no symbol wubu_cuda_resident_q2q8_nt\n"); return 2; }

    const int nb  = K / Q2V;                     /* 18 Q2_0 blocks per row */
    const int nq  = K / Q8V;                     /* 36 Q8_0 blocks per token */
    const size_t rb = (size_t)nb * Q2B;          /* 324 bytes per row */
    const size_t wbytes = rb * N_OUT;            /* one expert */
    const int atb = nq * Q8B;                    /* 1224 bytes per token */

    unsigned char *w = (unsigned char *)malloc(wbytes);
    unsigned char *act = (unsigned char *)malloc((size_t)atb * NT);
    float *ys[NT];
    float *yflat = (float *)malloc(sizeof(float) * N_OUT * NT);
    for (int t = 0; t < NT; ++t) ys[t] = yflat + (size_t)t * N_OUT;

    /* Real Q2_0 slab: signed f16 scales across the whole finite range plus the subnormal band, and all 256 code byte
     * patterns. d=1.0 everywhere would hide exactly the conversion and range bugs this gate is for. */
    for (size_t i = 0; i < wbytes; i += Q2B) {
        const uint16_t d = (uint16_t)(rand() & 0xfbff);
        memcpy(w + i, &d, 2);
        for (int j = 0; j < 16; ++j) w[i + 2 + j] = (unsigned char)(rand() & 0xff);
    }

    /* Q8_0 activations, built to ggml's layout (f16 d, then 32 int8) so the reference and the kernel read identical
     * bytes. d = amax/127 mirrors the canonical quantiser closely enough that q stays inside int8; the exact rounding
     * does not matter to this gate because the reference decodes the bytes, not the floats. */
    for (int t = 0; t < NT; ++t) {
        unsigned char *a = act + (size_t)t * atb;
        for (int b = 0; b < nq; ++b) {
            float xs[Q8V], amax = 0.0f;
            for (int j = 0; j < Q8V; ++j) {
                xs[j] = ((float)(rand() % 2001) - 1000.0f) / 1000.0f;
                if (fabsf(xs[j]) > amax) amax = fabsf(xs[j]);
            }
            const float d = amax / 127.0f;
            const uint16_t dh = f32_to_f16(d);
            memcpy(a + (size_t)b * Q8B, &dh, 2);
            for (int j = 0; j < Q8V; ++j) {
                long q = (d > 0.0f) ? lroundf(xs[j] / d) : 0;
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                a[(size_t)b * Q8B + 2 + j] = (unsigned char)(int8_t)q;
            }
        }
    }

    for (int i = 0; i < N_OUT * NT; ++i) yflat[i] = 12345.0f;   /* sentinel */

    const int rc = fn(0x713070000LL + (long long)seed, w, (unsigned long long)wbytes,
                      act, atb, NT, K, yflat, N_OUT);

    long bad = 0, unwritten = 0;
    for (int i = 0; i < N_OUT * NT; ++i) {
        uint32_t bits; memcpy(&bits, &yflat[i], sizeof bits);
        if ((bits & 0x7f800000u) == 0x7f800000u) ++bad;
        if (yflat[i] == 12345.0f) ++unwritten;
    }

    double worst = 0.0, refmax = 0.0;
    long badrow = 0, firstbad = -1; int firstbad_t = -1;
    for (int t = 0; t < NT; ++t) {
        const unsigned char *a = act + (size_t)t * atb;
        for (int r = 0; r < N_OUT; ++r) {
            const unsigned char *row = w + (size_t)r * rb;
            double ref = 0.0;
            for (int b = 0; b < nb; ++b) {
                const unsigned char *blk = row + (size_t)b * Q2B;
                const float dw = f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
                const int ab = b * 2;                       /* two Q8_0 blocks per Q2_0 block */
                for (int h2 = 0; h2 < 2; ++h2) {
                    const unsigned char *qb = a + (size_t)(ab + h2) * Q8B;
                    const float da = f16_to_f32((uint16_t)(qb[0] | (qb[1] << 8)));
                    for (int j = 0; j < Q8V; ++j) {
                        const int jj = h2 * Q8V + j;
                        const int q2 = (blk[2 + (jj >> 2)] >> ((jj & 3) * 2)) & 3;
                        const int q8 = (int)(int8_t)qb[2 + j];
                        ref += (double)dw * (double)(q2 - 1) * ((double)da * (double)q8);
                    }
                }
            }
            const double err = fabs((double)ys[t][r] - ref);
            const double rel = err / (fabs(ref) > 1e-30 ? fabs(ref) : 1e-30);
            if (rel > worst) worst = rel;
            if (fabs(ref) > refmax) refmax = fabs(ref);
            if (rel > 1e-3) { if (firstbad < 0) { firstbad = r; firstbad_t = t; } ++badrow; }
        }
    }

    printf("Q2Q8PARITY seed=%u rc=%d nt=%d bad=%ld unwritten=%ld worst_rel=%.3e refmax=%.3e badrows=%ld firstbad_t=%d firstbad=%ld\n",
           seed, rc, NT, bad, unwritten, worst, refmax, badrow, firstbad_t, firstbad);
    printf("            y[0][0]=%g y[0][1]=%g y[%d][0]=%g  (sentinel 12345 means never written)\n",
           ys[0][0], ys[0][1], NT - 1, ys[NT - 1][0]);
    return (bad || unwritten || badrow || rc) ? 1 : 0;
}
