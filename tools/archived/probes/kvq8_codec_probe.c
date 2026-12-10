/* kvq8_codec_probe.c - prove the AVX2 q8_0 dequantiser equals the scalar reference bit-for-bit.
 *
 * The KV tier's decode path is the hot loop on attention (one row per visit/position per token), so it was vectorised.
 * A vector path that is 1e-7 off is a silent change of the token stream at a near-tie position, which is exactly the
 * class of defect this engine keeps finding at the gate instead of in the codec. Compare the BITS, not a tolerance.
 *
 *   gcc -O3 -std=c11 -march=native -I include -o /tmp/kvq8probe tools/kvq8_codec_probe.c src/wubu_kv_q8.c -lm
 *   /tmp/kvq8probe
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include "wubu_kv_q8.h"

#define DIM 1024
#define N   64

int main(void)
{
    static float src[N][DIM], a[N][DIM], b[N][DIM];
    static unsigned char q[DIM * 4];
    int bits_differ = 0, val_differ = 0, i, j;
    double worst = 0.0;
    float fin = 0.5f;

    for (i = 0; i < N; ++i) {
        for (j = 0; j < DIM; ++j) {
            /* deterministic, exercised across the row: signs, magnitudes over 4 decades, exact zeros and a tie */
            const float t = (float) ((i * 131 + j * 7) % 1009) / 1009.0f;
            src[i][j] = (t - 0.5f) * powf(10.0f, (float) ((j % 9) - 4));
            if ((j & 31) == 0) src[i][j] = 0.0f;
            if ((j & 31) == 7) { src[i][j] = fin; fin = -fin; }  /* alternating +-0.5: a rounding tie in every block */
        }
        if (kvq8_quantize_row(src[i], q, DIM) != kvq8_row_bytes(DIM)) {
            printf("FAIL: quantise returned the wrong byte count at row %d\n", i);
            return 1;
        }
        kvq8_dequantize_row(q, a[i], DIM);          /* host dispatch: AVX2 here */
        kvq8_dequantize_row_ref(q, b[i], DIM);      /* scalar reference */
        for (j = 0; j < DIM; ++j) {
            uint32_t xa, xb;
            memcpy(&xa, &a[i][j], 4);
            memcpy(&xb, &b[i][j], 4);
            if (xa != xb) ++bits_differ;
            if (a[i][j] != b[i][j]) ++val_differ;
            {
                const double d = fabs((double) a[i][j] - (double) b[i][j]);
                if (d > worst) worst = d;
            }
        }
    }
    printf("N=%d rows x %d elems  avx2-vs-scalar bits differ=%d values differ=%d worst|d|=%g\n",
           N, DIM, bits_differ, val_differ, worst);
    printf(bits_differ == 0 ? "KVQ8 CODEC: PASS (bit-identical)\n" : "KVQ8 CODEC: FAIL\n");
    return bits_differ == 0 ? 0 : 1;
}
