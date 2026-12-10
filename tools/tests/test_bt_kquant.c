/* test_bt_kquant: does pipe_bt (bt_any / rec_bt kernel) compute ty12 Q4_K and ty13 Q5_K
 * correctly vs CPU dequant dot? Synthetic blocks: fixed d/dmin, random scale+qs bytes. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubu_vk_lane.h"

extern int wubu_vk_matvec_bt_any(int64_t tensor_id, const void *rows, int ty, int n_rows, int n_in,
                                 const float *X, int nn, float *Y);
extern void gguf_dequantize(const uint8_t *data, int ggml_type, int64_t n_elems, float *output);

static double maxdiff(const float *a, const float *b, int n){ double m=0; for(int i=0;i<n;i++){ double d=fabs((double)a[i]-b[i]); if(d>m)m=d; } return m; }

static int NRG = 96, NIG = 512;
static int probe(int ty, int blkbytes, int64_t id) {
    const int NR = NRG, NI = NIG; /* superblocks/row = NI/256 */
    const size_t rb = (size_t)(NI / 256) * (size_t) blkbytes;
    uint8_t *rows = malloc(rb * NR);
    srand(999 + ty);
    for (int r = 0; r < NR; ++r) {
        uint8_t *row = rows + (size_t) r * rb;
        for (size_t i = 0; i < rb; ++i) row[i] = (uint8_t)(rand() & 0xFF);
        for (int b = 0; b < NI / 256; ++b) {
            uint8_t *blk = row + (size_t) b * blkbytes;
            blk[0] = 0x00; blk[1] = 0x38; /* d = 0.5 */
            blk[2] = 0x00; blk[3] = 0x34; /* dmin = 0.25 */
            /* scales bytes: keep values smallish to avoid inf-ish magnitudes */
            for (int i = 0; i < 12; ++i) blk[4 + i] &= 0x1F;
        }
    }
    float *x = malloc(sizeof(float) * NI), *yb = malloc(sizeof(float) * NR),
          *ym = malloc(sizeof(float) * NR), *yc = malloc(sizeof(float) * NR),
          *tmp = malloc(sizeof(float) * NI);
    for (int i = 0; i < NI; ++i) x[i] = (rand() / (float) RAND_MAX - 0.5f) * 2.0f;
    for (int r = 0; r < NR; ++r) {
        gguf_dequantize(rows + (size_t) r * rb, ty, NI, tmp);
        double s = 0; for (int i = 0; i < NI; ++i) s += (double) tmp[i] * (double) x[i];
        yc[r] = (float) s;
    }
    int okb = wubu_vk_matvec_bt_any(id, rows, ty, NR, NI, x, 1, yb);
    int okm = wubu_vk_matvec_multi(id, rows, ty, NR, NI, x, 1, ym);
    printf("ty=%d bt_any rc=%d maxabs=%.4g | matvec_multi rc=%d maxabs=%.4g\n",
           ty, okb, okb ? maxdiff(yb, yc, NR) : -1, okm, okm ? maxdiff(ym, yc, NR) : -1);
    printf("  cpu[:3]=%.5g %.5g %.5g  bt[:3]=%.5g %.5g %.5g  multi[:3]=%.5g %.5g %.5g\n",
           yc[0], yc[1], yc[2], yb[0], yb[1], yb[2], ym[0], ym[1], ym[2]);
    free(rows); free(x); free(yb); free(ym); free(yc); free(tmp);
    return 0;
}

int main(void) {
    probe(12, 144, 888001); /* Q4_K */
    probe(13, 176, 888002); /* Q5_K */
    probe(14, 210, 888003); /* Q6_K (control: il17 proven) */
    NRG = 6144; NIG = 2304; probe(12, 144, 888011); /* il23 Wg shape */
    NRG = 2304; NIG = 6144; probe(13, 176, 888012); /* il23 Wo shape */
    return 0;
}
