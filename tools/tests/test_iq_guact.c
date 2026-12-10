/* Parity gate for wubu_vk_iq_guact (shaders/iq1s_guact.spv): fused IQ1_S gate_up + softcapped-SwiGLU.
 * xs is [pos][K] F32 shared across experts, esc is per-expert scale, ys is [pos][expert][dff].
 * Oracle: tree dequantizer dots in float64, then the act.comp formula in double:
 *   tanh(g/4)*4 * sigmoid(g) * tanh(u/25)*25, g/u pre-scaled by esc[e]. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "wubu_vk_lane.h"
#include "gguf_reader.h"

static uint64_t rs = 0x243f6a8885a308d3ULL;
static double rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (double) (rs >> 11) / 9007199254740992.0 * 2.0 - 1.0; }

static double swiglu_ref(double g_raw, double u_raw, double s) {
    const double g = g_raw * s, u = u_raw * s;
    return tanh(g * 0.25) * 4.0 * (1.0 / (1.0 + exp(-g))) * tanh(u * 0.04) * 25.0;
}

static int run_case(int n_exps, int n_pos, const int *idx, int total, int dff, int K, uint8_t *tensor) {
    const int blk = 50, nblk = K / 256, n_out2 = 2 * dff;
    const int n_rows_total = total * n_out2;
    float *xs = (float *) malloc(sizeof(float) * (size_t) n_pos * K);
    float *esc = (float *) malloc(sizeof(float) * n_exps);
    float *ys = (float *) malloc(sizeof(float) * (size_t) n_pos * n_exps * dff);
    float *wrow = (float *) malloc(sizeof(float) * K);
    for (size_t i = 0; i < (size_t) n_pos * K; ++i) xs[i] = (float) rnd();
    for (int e = 0; e < n_exps; ++e) esc[e] = (float) (0.5 + 0.25 * rnd());
    memset(ys, 0, sizeof(float) * (size_t) n_pos * n_exps * dff);
    const int rc = wubu_vk_iq_guact(0x9a7c7000ULL + n_exps * 977 + n_pos, tensor, n_rows_total, K,
                                    idx, n_exps, dff, xs, n_pos, esc, ys);
    double se = 0.0, sr = 0.0, mx = 0.0;
    int nonfin = 0;
    for (int e = 0; e < n_exps && rc > 0; ++e) {
        for (int p = 0; p < n_pos; ++p) {
            const float *x = xs + (size_t) p * K;
            for (int r = 0; r < dff; ++r) {
                double ag = 0.0, au = 0.0;
                for (int b = 0; b < nblk; ++b) {
                    dequantize_iq1_s_row(tensor + (size_t) (idx[e] * n_out2 + r) * nblk * blk + (size_t) b * blk, wrow, 256);
                    for (int i = 0; i < 256; ++i) ag += (double) wrow[i] * (double) x[b * 256 + i];
                    dequantize_iq1_s_row(tensor + (size_t) (idx[e] * n_out2 + dff + r) * nblk * blk + (size_t) b * blk, wrow, 256);
                    for (int i = 0; i < 256; ++i) au += (double) wrow[i] * (double) x[b * 256 + i];
                }
                const double acc = swiglu_ref(ag, au, esc[e]);
                const double got = ys[((size_t) p * n_exps + e) * dff + r];
                if (!isfinite(got)) ++nonfin;
                const double d = got - acc;
                se += d * d; sr += acc * acc;
                if (fabs(d) > mx) mx = fabs(d);
            }
        }
    }
    const double relrms = sqrt(se) / (sqrt(sr) > 0 ? sqrt(sr) : 1.0);
    const int ok = (rc > 0 && nonfin == 0 && relrms < 1e-4);
    printf("n_exps=%d n_pos=%-3d rc=%d relRMS=%.3e maxabs=%.3e nonfin=%d %s\n",
           n_exps, n_pos, rc, relrms, mx, nonfin, ok ? "PASS" : "FAIL");
    free(xs); free(esc); free(ys); free(wrow);
    return ok ? 0 : 1;
}

int main(void)
{
    const int K = 1024, nblk = K / 256;
    const int total = 64, dff = 32;
    const int n_rows_total = total * 2 * dff;
    const int blk = 50;
    uint8_t *tensor = (uint8_t *) malloc((size_t) n_rows_total * nblk * blk);
    if (!tensor) return 2;
    for (size_t i = 0; i < (size_t) n_rows_total * nblk * blk; ++i)
        tensor[i] = (uint8_t) (rnd() * 127.0 + 128.0);
    for (int b = 0; b < n_rows_total * nblk; ++b) {
        tensor[(size_t) b * blk + 0] = 0x00;
        tensor[(size_t) b * blk + 1] = 0x38;   /* f16 0.5: keep swiglu inputs tame */
    }
    static const int poss[] = { 1, 3, 8, 17, 64 };
    const int idx1[1] = { 42 };
    const int idx4[4] = { 3, 17, 42, 63 };
    int fails = 0;
    for (size_t pi = 0; pi < sizeof poss / sizeof poss[0]; ++pi) {
        fails += run_case(1, poss[pi], idx1, total, dff, K, tensor);
        fails += run_case(4, poss[pi], idx4, total, dff, K, tensor);
    }
    free(tensor);
    printf("iq_guact (fused GU+swiglu): %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
