/* Parity gate for wubu_vk_iq_group_np (IQ1_S multi-position kernel):
 * xs is [pos][K] (shared across experts), ys is [pos][expert][n_out]. Random bytes are valid
 * IQ1_S blocks (any byte string decodes), so no fixture file is needed.
 * Two shapes: n_exps=1 (the in2_moe_batch IQ2M engine call) and n_exps=4. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "wubu_vk_lane.h"
#include "gguf_reader.h"

static uint64_t rs = 0x243f6a8885a308d3ULL;
static double rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (double) (rs >> 11) / 9007199254740992.0 * 2.0 - 1.0; }

static int run_case(int n_exps, int n_pos, const int *idx, int total, int n_out, int K, uint8_t *tensor) {
    const int blk = 50;                 /* IQ1_S block bytes */
    const int nblk = K / 256;
    const int n_rows_total = total * n_out;
    /* X contract (per in2_dn callers): [pos][K] SHARED across experts -- one activation row per position. */
    float *xs = (float *) malloc(sizeof(float) * (size_t) n_pos * K);
    float *ys = (float *) malloc(sizeof(float) * (size_t) n_pos * n_exps * n_out);
    float *wrow = (float *) malloc(sizeof(float) * K);
    for (size_t i = 0; i < (size_t) n_pos * K; ++i) xs[i] = (float) rnd();
    memset(ys, 0, sizeof(float) * (size_t) n_pos * n_exps * n_out);
    const int rc = wubu_vk_iq_group_np(0x125eedULL + n_exps * 977 + n_pos, tensor, GGML_TYPE_IQ1_S,
                                       n_rows_total, K, idx, n_exps, n_out, xs, n_pos, ys);
    double se = 0.0, sr = 0.0, mx = 0.0;
    int nonfin = 0;
    for (int e = 0; e < n_exps && rc > 0; ++e) {
        for (int p = 0; p < n_pos; ++p) {
            const float *x = xs + (size_t) p * K;
            for (int r = 0; r < n_out; ++r) {
                double acc = 0.0;
                const int trow = idx[e] * n_out + r;
                for (int b = 0; b < nblk; ++b) {
                    dequantize_iq1_s_row(tensor + (size_t) trow * nblk * blk + (size_t) b * blk, wrow, 256);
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
    if (getenv("IN2_NP_PERM") && n_exps == 1) {   /* is ys[p] some other position's oracle? */
        for (int pp = 0; pp < n_pos; ++pp) {
            double best = 1e30; int bq = -1;
            for (int qq = 0; qq < n_pos; ++qq) {
                const float *x2 = xs + ((size_t) qq) * K;
                double se2 = 0.0, sr2 = 0.0;
                for (int r2 = 0; r2 < n_out; ++r2) {
                    double acc2 = 0.0;
                    const int tr2 = idx[0] * n_out + r2;
                    for (int b2 = 0; b2 < nblk; ++b2) {
                        dequantize_iq1_s_row(tensor + (size_t) tr2 * nblk * blk + (size_t) b2 * blk, wrow, 256);
                        for (int i2 = 0; i2 < 256; ++i2) acc2 += (double) wrow[i2] * (double) x2[b2 * 256 + i2];
                    }
                    const double d2 = ys[(size_t) pp * n_out + r2] - acc2;
                    se2 += d2 * d2; sr2 += acc2 * acc2;
                }
                const double rr = sqrt(se2) / (sqrt(sr2) > 0 ? sqrt(sr2) : 1.0);
                if (rr < best) { best = rr; bq = qq; }
            }
            printf("  outpos=%d bestmatch oracle-pos=%d relRMS=%.3e\n", pp, bq, best);
        }
    }
    if (getenv("IN2_NP_POSERR")) {   /* per-position relRMS: localises staging vs global faults */
        for (int pp = 0; pp < n_pos; ++pp) {
            double se2 = 0.0, sr2 = 0.0;
            for (int e2 = 0; e2 < n_exps; ++e2) {
                const float *x2 = xs + (size_t) pp * K;
                for (int r2 = 0; r2 < n_out; ++r2) {
                    double acc2 = 0.0;
                    const int tr2 = idx[e2] * n_out + r2;
                    for (int b2 = 0; b2 < nblk; ++b2) {
                        dequantize_iq1_s_row(tensor + (size_t) tr2 * nblk * blk + (size_t) b2 * blk, wrow, 256);
                        for (int i2 = 0; i2 < 256; ++i2) acc2 += (double) wrow[i2] * (double) x2[b2 * 256 + i2];
                    }
                    const double d2 = ys[((size_t) pp * n_exps + e2) * n_out + r2] - acc2;
                    se2 += d2 * d2; sr2 += acc2 * acc2;
                }
            }
            printf("  pos=%d relRMS=%.3e\n", pp, sqrt(se2) / (sqrt(sr2) > 0 ? sqrt(sr2) : 1.0));
        }
    }
    const double relrms = sqrt(se) / (sqrt(sr) > 0 ? sqrt(sr) : 1.0);
    const int ok = (rc > 0 && nonfin == 0 && relrms < 2.5e-2);   /* np quantises activations to q8_K: intrinsic ~1e-2 (vs 1e-7 for the F32 gemm_m) */
    printf("n_exps=%d n_pos=%-3d rc=%d relRMS=%.3e maxabs=%.3e nonfin=%d %s\n",
           n_exps, n_pos, rc, relrms, mx, nonfin, ok ? "PASS" : "FAIL");
    free(xs); free(ys); free(wrow);
    return ok ? 0 : 1;
}

int main(void)
{
    setenv("IN2_GU_NP", "1", 1);   /* the np wrapper declines without IN2_GU_NP/IN2_IQ2M (engine sets IN2_IQ2M) */
    const int K = 1024, nblk = K / 256;
    const int total = 64, n_out = 32;
    const int n_rows_total = total * n_out;
    const int blk = 50;
    uint8_t *tensor = (uint8_t *) malloc((size_t) n_rows_total * nblk * blk);
    if (!tensor) return 2;
    for (size_t i = 0; i < (size_t) n_rows_total * nblk * blk; ++i)
        tensor[i] = (uint8_t) (rnd() * 127.0 + 128.0);
    for (int b = 0; b < n_rows_total * nblk; ++b) {   /* sane f16 d = 1.0 */
        tensor[(size_t) b * blk + 0] = 0x00;
        tensor[(size_t) b * blk + 1] = 0x3c;
    }
    static const int poss[] = { 1, 3, 8, 17, 64 };
    const int idx1[1] = { 42 };
    const int idx4[4] = { 3, 17, 42, 63 };
    int fails = 0;
    const char *only = getenv("IN2_NP_ONLY");
    for (size_t pi = 0; pi < sizeof poss / sizeof poss[0]; ++pi) {
        if (only && atoi(only) != poss[pi]) continue;
        fails += run_case(1, poss[pi], idx1, total, n_out, K, tensor);
        if (!only) fails += run_case(4, poss[pi], idx4, total, n_out, K, tensor);
    }
    free(tensor);
    printf("iq_np (IQ1_S): %s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
