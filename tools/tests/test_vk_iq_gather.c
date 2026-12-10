/* Gate: gathered group (per-expert slabs) vs whole-tensor group vs CPU rows, ty19 IQ1_S.
 * Tensor: 4 experts x 256 rows x 256 n_in (1 block/row, 50 B/block). Entries {3,1}. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubu_vk_lane.h"
#include "wubu_iq_c11.h"

extern void quantize_row_q8_K(const float *src, void *dst, int64_t k);

extern int64_t gguf_raw_size(int ggml_type, int64_t n_elems);
static int run_one(int TY, int tag);
int main(int argc, char **argv) {
    if (argc > 1 && atoi(argv[1]) != 99) return run_one(atoi(argv[1]), 0);
    /* alternating types in one process: the engine interaction reproducer */
    const int tys[5] = { 19, 22, 16, 17, 19 };
    int bad = 0;
    for (int i = 0; i < 5; ++i) bad |= run_one(tys[i], i + 1);
    printf("%s alternating\n", bad ? "FAIL" : "PASS");
    return bad;
}
static int run_one(int TY, int tag) {
    (void) tag;
    const int N_IN = 2304, N_OUT = 2304, NEXP = 128;
    const int RB = (int) gguf_raw_size(TY, N_IN);
    const int ROWS = N_OUT * NEXP;
    unsigned char *rows = malloc((size_t) ROWS * RB);
    uint32_t seed = 12345;
    for (int i = 0; i < ROWS * RB; ++i) { seed = seed * 1664525u + 1013904223u; rows[i] = (unsigned char)(seed >> 24); }
    /* sane scales: d = 1.0 (0x3c00) in each block header */
    { const int BB = RB / 9; for (int r = 0; r < ROWS; ++r) for (int b = 0; b < 9; ++b) { rows[r * RB + b * BB + 0] = 0x00; rows[r * RB + b * BB + 1] = 0x3c; } }
    float *x = malloc(sizeof(float) * N_IN);
    for (int i = 0; i < N_IN; ++i) x[i] = sinf((float) i * 0.37f) * 0.7f + 0.01f * (i & 7);
    const int idx[8] = { 63, 34, 99, 93, 5, 120, 7, 77 };
    float *yg = malloc(sizeof(float) * 8 * N_OUT), *yw = malloc(sizeof(float) * 8 * N_OUT);
    const int64_t ID = 0x5eed0001LL + (int64_t) TY * 1000003LL + (int64_t) tag * 777LL;

    /* gathered path: group_begin (epos NULL) + collect */
    int rc1 = wubu_vk_iq_group_begin(ID, rows, TY, ROWS, N_IN, idx, 8, N_OUT, x);
    int rc2 = rc1 ? wubu_vk_iq_group_collect(yg) : 0;
    /* whole path: group (union internally, whole-tensor entry) -- disable gather for this call via env is not
     * possible per-call; group() goes through union with epos, which never gathers. */
    int rc3 = wubu_vk_iq_group(ID, rows, TY, ROWS, N_IN, idx, 8, N_OUT, x, yw);
    printf("gather begin=%d collect=%d whole=%d\n", rc1, rc2, rc3);
    if (!rc2 || !rc3) { printf("FAIL declined\n"); return 1; }

    /* CPU oracle skipped in gate v1 (act-array format); whole-vs-cpu parity is gated elsewhere.
       Report gather-vs-whole (the new code path) plus magnitudes. */
    double mgw = 0, mgc = 0, mwc = 0;
    for (int i2 = 0; i2 < 8 * N_OUT; ++i2) { double a = fabs((double) yg[i2] - yw[i2]); if (a > mgw) mgw = a; }
    (void) mgc; (void) mwc;
    printf("maxabs gather-vs-whole=%.3e\n", mgw);
    printf("yg[0..3]=%.6f %.6f %.6f %.6f yw[0..3]=%.6f %.6f %.6f %.6f\n",
           yg[0], yg[1], yg[2], yg[3], yw[0], yw[1], yw[2], yw[3]);
    int pass = mgw < 1e-3;
    printf("%s iq_gather maxabs=%.3e\n", pass ? "PASS" : "FAIL", mgw);
    return pass ? 0 : 1;
}
