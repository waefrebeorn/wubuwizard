/* q2_multi_scan.c -- does the Q2_0 multi-expert kernel produce non-finite output from finite input?
 *
 * The engine's down projection (ty=42, K=1152, n_out=2304) leaves ~832 of 2304 outputs non-finite with a SCATTERED
 * shape (528 runs, first at i=0, last at i=2302) while every host-side probe reports finite activations and clean
 * weights. Every NaN test in that engine was written with isfinite() under -ffast-math, so this test uses BIT tests
 * only: an output is bad if its exponent field is all ones.
 *
 * If this reproduces, the defect is in the kernel or its staging and the engine is innocent. If it does not, the
 * slab mapping is feeding the kernel memory that is not the tensor.
 *
 * Build:  cc -O2 -mavx2 -mfma -o /tmp/q2_multi_scan tools/q2_multi_scan.c -Iinclude -Llib -lwubu_cuda -ldl -lm
 * Run:    /tmp/q2_multi_scan [seed]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <dlfcn.h>

#define K       1152            /* down projection input width  */
#define N_OUT   2304            /* down projection output width */
#define NEXP    8               /* experts per call             */
#define Q2V     64              /* values per Q2_0 block        */
#define Q2B     18              /* bytes per Q2_0 block: f16 d + 64 x 2-bit */

static int nonfinite(float v)
{
    uint32_t b; memcpy(&b, &v, sizeof b);
    return (b & 0x7f800000u) == 0x7f800000u;
}

static float f16_to_f32(uint16_t h)
{
    const uint32_t s = (uint32_t)(h >> 15) & 1u;
    uint32_t e = (uint32_t)(h >> 10) & 0x1fu;
    uint32_t m = (uint32_t)h & 0x3ffu;
    float r;
    if (e == 0)       r = (float)m * (1.0f / 16777216.0f);
    else if (e == 31) r = 0.0f;
    else              r = (1.0f + (float)m / 1024.0f) * ldexpf(1.0f, (int)e - 15);
    return s ? -r : r;
}

typedef int (*multi_fn)(int, const long long *, const void *const *,
                        const unsigned long long *, const float *const *, int, float **, int);

int main(int argc, char **argv)
{
    const unsigned seed = (argc > 1) ? (unsigned)strtoul(argv[1], NULL, 10) : 1u;
    srand(seed);

    void *h = dlopen("lib/libwubu_cuda.so", RTLD_NOW | RTLD_GLOBAL);
    if (!h) { printf("dlopen: %s\n", dlerror()); return 2; }
    multi_fn fn = (multi_fn)dlsym(h, "wubu_cuda_resident_q2_multi");
    if (!fn) { printf("no symbol wubu_cuda_resident_q2_multi\n"); return 2; }

    const int nb = K / Q2V;                       /* 18 blocks per row */
    const size_t rb = (size_t)nb * Q2B;           /* 324 bytes per row */
    const size_t wbytes = rb * N_OUT;             /* per expert        */
    unsigned char *w[NEXP];
    float *x[NEXP], *y[NEXP];
    const void *wp[NEXP]; const long long ids[NEXP]; unsigned long long wb[NEXP];
    const float *xp[NEXP];
    static long long idv[NEXP];

    for (int e = 0; e < NEXP; ++e) {
        w[e] = (unsigned char *)malloc(wbytes);
        x[e] = (float *)malloc(sizeof(float) * K);
        y[e] = (float *)malloc(sizeof(float) * N_OUT);
        for (size_t i = 0; i < wbytes; i += Q2B) {
            /* REAL range, not just 1.0: the engine's failure depends on the CONTENT of the slab (same bytes, CPU finite,
             * card NaN), and every earlier run used d=1.0 exclusively. Draw finite f16 patterns including zero and the
             * subnormal range, which is where a hand-rolled h2f conversion usually breaks. */
            const uint16_t d = (uint16_t)(rand() & 0xfbff);   /* SIGNED: real Q2_0 scales carry the sign bit */
            memcpy(w[e] + i, &d, 2);
            for (int j = 0; j < 16; ++j) w[e][i + 2 + j] = (unsigned char)(rand() & 0xff);
        }
        for (int i = 0; i < K; ++i) x[e][i] = ((rand() % 2001) - 1000) / 1000.0f;
        for (int i = 0; i < N_OUT; ++i) y[e][i] = 12345.0f;   /* sentinel: anything unwritten stays visible */
        wp[e] = w[e]; wb[e] = wbytes; xp[e] = x[e]; idv[e] = 0x5151500 + e;
    }

    const int rc = fn(NEXP, idv, wp, wb, xp, K, y, N_OUT);
    long bad = 0, unwritten = 0, firstbad = -1, runs = 0;
    for (int e = 0; e < NEXP; ++e) {
        for (int i = 0; i < N_OUT; ++i) {
            if (nonfinite(y[e][i])) { ++bad; if (firstbad < 0) firstbad = (long)e * N_OUT + i; }
            if (y[e][i] == 12345.0f) ++unwritten;
            if (i && nonfinite(y[e][i]) && !nonfinite(y[e][i - 1])) ++runs;
        }
    }
    printf("Q2SCAN seed=%u rc=%d bad=%ld unwritten=%ld firstbad=%ld runs=%ld of %d\n",
           seed, rc, bad, unwritten, firstbad, runs, NEXP * N_OUT);

    /* parity, not just finiteness: a stride/repack bug produces FINITE garbage, which a non-finite scan cannot see.
     * Host reference per the Q2_0 layout documented at Q2_BLOCK_SIZE: d f16, then 16 bytes holding four 2-bit codes
     * each, value (q-1)*d. Compares row by row and names the FIRST row that disagrees, because a stride error drifts
     * by whole rows rather than damaging all of them equally. */
    {
        double worst = 0.0, refmax = 0.0;
        long badrow = -1, nbadrow = 0; int badr_i = -1;
        for (int e = 0; e < NEXP; ++e) {
            for (int r = 0; r < N_OUT; ++r) {
                const unsigned char *row = w[e] + (size_t)r * rb;
                double ref = 0.0;
                for (int b = 0; b < nb; ++b) {
                    const unsigned char *blk = row + (size_t)b * Q2B;
                    const float d = f16_to_f32((uint16_t)(blk[0] | (blk[1] << 8)));
                    for (int j = 0; j < Q2V; ++j) {
                        const int q = (blk[2 + (j >> 2)] >> ((j & 3) * 2)) & 3;
                        ref += (double)d * (double)(q - 1) * (double)x[e][b * Q2V + j];
                    }
                }
                const double got = (double)y[e][r];
                const double err = (double)fabs((double)y[e][r] - ref);
                const double rel = err / (fabs(ref) > 1e-30 ? fabs(ref) : 1e-30);
                if (rel > worst) { worst = rel; if (badr_i < 0) badr_i = r; }
                if (fabs(ref) > refmax) refmax = fabs(ref);
                if (rel > 1e-3) { if (badrow < 0) badrow = (long)e * N_OUT + r; ++nbadrow; }
            }
        }
        printf("Q2PARITY worst_rel=%.3e max_abs=%.3e refmax=%.3e badrows=%ld first_bad=%ld first_bad_row=%d\n",
               worst, worst * refmax, refmax, nbadrow, badrow, badr_i);
        if (nbadrow) return 1;
    }
    printf("        y[0][0]=%g y[0][1]=%g y[0][%d]=%g  (sentinel 12345 means never written)\n",
           y[0][0], y[0][1], N_OUT - 1, y[0][N_OUT - 1]);
    return (bad || unwritten) ? 1 : 0;
}
