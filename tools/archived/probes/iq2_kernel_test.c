/* tools/iq2_kernel_test.c -- bit-exact unit test of the CUDA IQ2_XXS matvec against the host dequantiser.
 *
 * A one-hot activation recovers the dequantised weight exactly: y = sum_i w[i]*x[i], so x = e_j gives y = w[j]. Sweep j over the
 * 256 values of one synthetic block and compare element by element with dequantize_iq2_xxs_row(). No model, no engine, no timer --
 * this localises the wrong sub-block, which the whole-engine probe could only narrow to "a few percent, data-dependent".
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "gguf_reader.h"

extern int wubu_cuda_resident_iq2_matvec(long long ident, const void *w, unsigned long long wbytes,
                                         const float *x, int K, float *y, int n_out) __attribute__((weak));

int main(void)
{
    if (!wubu_cuda_resident_iq2_matvec) { fprintf(stderr, "no linked iq2 kernel\n"); return 77; }

    const int NB = 9;                        /* 9 blocks = K 2304, the engine's real d_model */
    const int K = 256 * NB;
    static unsigned char blk[66 * 32];

    /* Deterministic but non-trivial: d = 0.03125 as f16 (0x2400 is not it; 0x2400 = 0.03125? -- set explicitly below),
     * every qs byte gets a different pattern so every grid index and sign mask is exercised. */
    memset(blk, 0, sizeof(blk));
    for (int b = 0; b < NB; ++b) {
        unsigned char *bb = blk + b * 66;
        bb[0] = 0x00; bb[1] = 0x24;           /* f16 scale */
        for (int i = 0; i < 64; ++i) bb[2 + i] = (unsigned char) ((i * 37 + 11 + b * 13) & 0xff);
    }

    static float ref[256 * 32];
    dequantize_iq2_xxs_row(blk, ref, K);

    float *x = (float *) calloc((size_t) K, sizeof(float));
    float y[1] = { 0 };
    int bad = 0, first_bad = -1;
    double worst = 0;

    for (int j = 0; j < K; ++j) {
        memset(x, 0, sizeof(float) * (size_t) K);
        x[j] = 1.0f;
        y[0] = 0;
        const int rc = wubu_cuda_resident_iq2_matvec(0x1, blk, (unsigned long long) (66 * NB), x, K, y, 1);
        if (rc != 0) { fprintf(stderr, "rc=%d at j=%d\n", rc, j); return 3; }
        const double d = (double) y[0] - (double) ref[j];
        const double ad = d < 0 ? -d : d;
        if (ad > 1e-4 * (1.0 + (ref[j] < 0 ? -ref[j] : ref[j]))) {
            ++bad;
            if (first_bad < 0) first_bad = j;
            if (ad > worst) worst = ad;
            if (bad <= 12)
                printf("MISMATCH j=%3d sub=%d lane=%d elem=%d  host=%.6f card=%.6f\n",
                       j, j / 32, (j % 32) / 8, j % 8, (double) ref[j], (double) y[0]);
        }
    }
    printf("RESULT single-entry: %d/%d elements mismatch, first=%d worst=%.6g\n", bad, K, first_bad, worst);

    /* Same test through the GROUP entry, n = 1. The engine uses this one, and the whole-engine probe says it is 2-3 % off while
     * the single entry is exact -- so if this differs, the bug is in the group path's staging, not in the dequantiser. */
    extern int wubu_cuda_resident_iq2_group(int, const long long *, const void *const *, const unsigned long long *,
                                            const float *, int, float *const *, int) __attribute__((weak));
    if (wubu_cuda_resident_iq2_group) {
        long long ids[1] = { 0x2 };
        const void *ws[1] = { blk };
        unsigned long long wbs[1] = { (unsigned long long) (66 * NB) };
        float out[1] = { 0 };
        float *ys[1] = { out };
        int bad2 = 0, first2 = -1;
        double worst2 = 0;
        for (int j = 0; j < K; ++j) {
            memset(x, 0, sizeof(float) * (size_t) K);
            x[j] = 1.0f;
            out[0] = 0;
            const int rc = wubu_cuda_resident_iq2_group(1, ids, ws, wbs, x, K, ys, 1);
            if (rc != 0) { fprintf(stderr, "group rc=%d at j=%d\n", rc, j); return 3; }
            const double d = (double) out[0] - (double) ref[j];
            const double ad = d < 0 ? -d : d;
            if (ad > 1e-4 * (1.0 + (ref[j] < 0 ? -ref[j] : ref[j]))) {
                ++bad2;
                if (first2 < 0) first2 = j;
                if (ad > worst2) worst2 = ad;
                if (bad2 <= 12)
                    printf("GROUP MISMATCH j=%3d sub=%d lane=%d elem=%d  host=%.6f card=%.6f\n",
                           j, j / 32, (j % 32) / 8, j % 8, (double) ref[j], (double) out[0]);
            }
        }
        printf("RESULT group-entry: %d/%d elements mismatch, first=%d worst=%.6g\n", bad2, K, first2, worst2);
        if (bad2) return 1;
    }
    free(x);
    return bad == 0 ? 0 : 1;
}
