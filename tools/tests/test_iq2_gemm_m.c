/* Parity gate for wubu_vk_iq2_group_m (shaders/iq2_gemm_m.spv, slot 10):
 * multi-position IQ2_XXS gate_up vs the tree's own dequantizer in float64.
 * xs is [expert][pos][K], ys is [pos][expert][n_out]. Random bytes are valid
 * IQ2_XXS blocks (any byte string decodes), so no fixture file is needed. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "wubu_vk_lane.h"

void dequantize_iq2_xxs_row(const uint8_t *data, float *output, long long n_elems);

static uint64_t rs = 0x243f6a8885a308d3ULL;
static double rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (double) (rs >> 11) / 9007199254740992.0 * 2.0 - 1.0; }

int main(void)
{
    const int blk = 66;                 /* IQ2_XXS block bytes */
    const int K = 1024, nblk = K / 256;
    const int n_exps = 4, total = 64, n_out = 32;
    const int n_rows_total = total * n_out;
    uint8_t *tensor = (uint8_t *) malloc((size_t) n_rows_total * nblk * blk);
    if (!tensor) return 2;
    for (size_t i = 0; i < (size_t) n_rows_total * nblk * blk; ++i)
        tensor[i] = (uint8_t) (rnd() * 127.0 + 128.0);
    for (int b = 0; b < n_rows_total * nblk; ++b) {   /* sane f16 d = 1.0 (random bits give Inf scales) */
        tensor[(size_t) b * blk + 0] = 0x00;
        tensor[(size_t) b * blk + 1] = 0x3c;
    }
    const int idx[4] = { 3, 17, 42, 63 };
    static const int poss[] = { 1, 3, 8, 9, 17, 64 };
    int fails = 0;
    float *wrow = (float *) malloc(sizeof(float) * K);
    for (size_t pi = 0; pi < sizeof poss / sizeof poss[0]; ++pi) {
        const int n_pos = poss[pi];
        float *xs = (float *) malloc(sizeof(float) * (size_t) n_exps * n_pos * K);
        float *ys = (float *) malloc(sizeof(float) * (size_t) n_pos * n_exps * n_out);
        for (size_t i = 0; i < (size_t) n_exps * n_pos * K; ++i) xs[i] = (float) rnd();
        memset(ys, 0, sizeof(float) * (size_t) n_pos * n_exps * n_out);
        const int rc = wubu_vk_iq2_group_m(0x125eedULL, tensor, n_rows_total, K,
                                            idx, n_exps, n_out, n_pos, xs, ys);
        if (rc != 0) { printf("n_pos=%d rc=%d FAIL\n", n_pos, rc); ++fails; free(xs); free(ys); continue; }
        double se = 0.0, sr = 0.0, mx = 0.0;
        int nonfin = 0;
        for (int e = 0; e < n_exps; ++e) {
            for (int p = 0; p < n_pos; ++p) {
                const float *x = xs + ((size_t) e * n_pos + p) * K;
                for (int r = 0; r < n_out; ++r) {
                    double acc = 0.0;
                    const int trow = idx[e] * n_out + r;
                    for (int b = 0; b < nblk; ++b) {
                        dequantize_iq2_xxs_row(tensor + (size_t) trow * nblk * blk + (size_t) b * blk, wrow, 256);
                        for (int i = 0; i < 256; ++i) acc += (double) wrow[i] * (double) x[b * 256 + i];
                    }
                    const double got = ys[((size_t) p * n_exps + e) * n_out + r];
                    if (!isfinite(got)) ++nonfin;
                    const double d = got - acc;
                    se += d * d; sr += acc * acc;
                    if (fabs(d) > mx) mx = fabs(d);
                }
            }
        }
        const double relrms = sqrt(se) / (sqrt(sr) > 0 ? sqrt(sr) : 1.0);
        const int ok = (nonfin == 0 && relrms < 1e-4);
        printf("n_pos=%-3d relRMS=%.3e maxabs=%.3e nonfin=%d %s\n", n_pos, relrms, mx, nonfin, ok ? "PASS" : "FAIL");
        if (!ok) ++fails;
        free(xs); free(ys);
    }
    free(wrow); free(tensor);
    printf("iq2_gemm_m: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
