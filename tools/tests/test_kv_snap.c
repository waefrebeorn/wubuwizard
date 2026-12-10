/* Gate for in2_kv_snap_save/restore (speculative-verify rollback on the KV cache):
 * store positions 0..3, snapshot [4,8), store junk at 4..7 (wraps a 6-row ring onto
 * committed slots 0..1), shift conv history, restore, verify committed rows byte-exact,
 * n_stored rewound, conv history restored. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubu_inkling2_kv_snap.h"

static int fails;
#define CHECK(cond, ...) do { if (!(cond)) { printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); ++fails; } } while (0)

int main(void) {
    in2_kv_t kv;
    memset(&kv, 0, sizeof kv);
    const int NV = 3, DIM = 16, WIN = 6, CAP = 64;
    if (in2_kv_init(&kv, NV, DIM, WIN, CAP) != 0) { printf("init FAIL\n"); return 1; }
    float *krow = malloc(DIM * sizeof(float)), *vrow = malloc(DIM * sizeof(float));
    float *expect_k = malloc((size_t)4 * NV * DIM * sizeof(float));
    /* store committed positions 0..3 with visit-varying patterns */
    for (int p = 0; p < 4; ++p) {
        for (int i = 0; i < DIM; ++i) { krow[i] = 100.0f * p + i; vrow[i] = -50.0f * p - i; }
        for (int v = 0; v < NV; ++v) {
            in2_kv_store_post_k(&kv, v, p, krow);
            in2_kv_store_post_v(&kv, v, p, vrow);
            in2_kv_store_raw(&kv, v, krow, vrow);
            memcpy(expect_k + ((size_t) p * NV + v) * DIM, krow, DIM * sizeof(float));
        }
    }
    kv.n_stored = 4;
    in2_kv_snap_t snap;
    const int rc = in2_kv_snap_save(&kv, 4, 4, &snap);
    CHECK(rc == 0, "snap_save rc=%d", rc);
    /* speculative junk at 4..7 (slots 4,5,0,1 of the 6-ring: clobbers committed 0,1) */
    for (int p = 4; p < 8; ++p) {
        for (int i = 0; i < DIM; ++i) { krow[i] = 999.0f + p; vrow[i] = -999.0f; }
        for (int v = 0; v < NV; ++v) {
            in2_kv_store_post_k(&kv, v, p, krow);
            in2_kv_store_post_v(&kv, v, p, vrow);
            in2_kv_store_raw(&kv, v, krow, vrow);
        }
        kv.n_stored = p + 1;
    }
    in2_kv_snap_restore(&kv, &snap);
    CHECK(kv.n_stored == 4, "n_stored=%d want 4", kv.n_stored);
    for (int p = 0; p < 4; ++p) {
        for (int v = 0; v < NV; ++v) {
            const float *got = in2_kv_k(&kv, v, p);
            const float *exp = expect_k + ((size_t) p * NV + v) * DIM;
            CHECK(got && memcmp(got, exp, DIM * sizeof(float)) == 0,
                  "row p=%d v=%d not restored", p, v);
        }
    }
    /* conv history: newest raw row must be the committed p=3 pattern again */
    {
        const float *h = in2_kv_hist_k(&kv, 0, 1);
        CHECK(h && h[0] == 300.0f && h[1] == 301.0f, "conv hist newest=%.1f,%.1f want 300,301", h ? h[0] : -1, h ? h[1] : -1);
    }
    in2_kv_snap_free(&snap);
    in2_kv_free(&kv);
    free(krow); free(vrow); free(expect_k);
    printf("kv_snap: %s (%d fails)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
