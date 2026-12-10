/* Parity gate for the F32-activation NVFP4 group slot (shaders/nvfp4_group_f32.spv via
 * wubu_vk_iq_group_begin/collect with ty=40): random NVFP4 rows vs the tree dequantizer
 * in float64. Random bytes decode (sane scales forced), no fixture needed. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "wubu_vk_lane.h"
#include "gguf_reader.h"

static uint64_t rs = 0x243f6a8885a308d3ULL;
static double rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (double) (rs >> 11) / 9007199254740992.0 * 2.0 - 1.0; }

int main(void)
{
    const int blk = 36, K = 1024, nblk = K / 64;
    const int total = 64, n_out = 64;
    const int n_rows_total = total * n_out;
    uint8_t *tensor = (uint8_t *) malloc((size_t) n_rows_total * nblk * blk);
    if (!tensor) return 2;
    for (size_t i = 0; i < (size_t) n_rows_total * nblk * blk; ++i)
        tensor[i] = (uint8_t) (rnd() * 127.0 + 128.0);
    for (int b = 0; b < n_rows_total * nblk; ++b)
        for (int s = 0; s < 4; ++s)
            tensor[(size_t) b * blk + s] = 0x38;   /* E4M3 0.5: sane scales */
    float *x = (float *) malloc(sizeof(float) * K);
    float *wrow = (float *) malloc(sizeof(float) * K);
    const int idx1[1] = { 42 };
    const int idx4[4] = { 3, 17, 42, 63 };
    int fails = 0;
    for (int trial = 0; trial < 2; ++trial) {
        const int n_exps = trial ? 4 : 1;
        const int *idx = trial ? idx4 : idx1;
        for (size_t i = 0; i < (size_t) K; ++i) x[i] = (float) rnd();
        float *ys = (float *) calloc((size_t) n_exps * n_out, sizeof(float));
        if (!wubu_vk_iq_group_begin(0x9a7c8000ULL + trial, tensor, GGML_TYPE_NVFP4, n_rows_total, K, idx, n_exps, n_out, x) ||
            !wubu_vk_iq_group_collect(ys)) {
            printf("n_exps=%d begin/collect FAIL\n", n_exps); ++fails; free(ys); continue;
        }
        double se = 0.0, sr = 0.0, mx = 0.0; int nonfin = 0;
        for (int e = 0; e < n_exps; ++e) {
            for (int r = 0; r < n_out; ++r) {
                double acc = 0.0;
                const int trow = idx[e] * n_out + r;
                dequantize_row_nvfp4(tensor + (size_t) trow * nblk * blk, wrow, K);
                for (int i = 0; i < K; ++i) acc += (double) wrow[i] * (double) x[i];
                const double got = ys[(size_t) e * n_out + r];
                if (!isfinite(got)) ++nonfin;
                const double d = got - acc;
                se += d * d; sr += acc * acc;
                if (fabs(d) > mx) mx = fabs(d);
            }
        }
        const double relrms = sqrt(se) / (sqrt(sr) > 0 ? sqrt(sr) : 1.0);
        const int ok = (nonfin == 0 && relrms < 1e-4);
        printf("n_exps=%d relRMS=%.3e maxabs=%.3e nonfin=%d %s\n", n_exps, relrms, mx, nonfin, ok ? "PASS" : "FAIL");
        if (!ok) ++fails;
        free(ys);
    }
    free(x); free(wrow); free(tensor);
    printf("nvfp4_group_f32: %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
