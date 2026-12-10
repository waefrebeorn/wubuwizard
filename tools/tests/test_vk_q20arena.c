/* test_vk_q20arena: dn arena (7h) gate -- thin-pack fill + grouped dispatch vs CPU dot_row_q2_0 oracle.
 * Engine dims: slab = 2304 rows x 1152 in (Q2_0, 18 B/block). Two slabs, one arena run of got=2. */
#include "wubu_vk_lane.h"
#include "wubu_dequant_fp4.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <math.h>

static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(void) {
    const int ROWS = 2304, NIN = 1152, NBLK = NIN / 64, GOT = 2;
    const size_t slab_bytes = (size_t) ROWS * NBLK * 18;
    if (!setenv("WUBU_VK_DN_ARENA_MB", "64", 1)) { /* need >=16 slots of ~746KB */ }
    unsigned char *raw[GOT];
    float *act = malloc(sizeof(float) * GOT * NIN);
    float *eo = malloc(sizeof(float) * GOT * ROWS);
    float *ref = malloc(sizeof(float) * GOT * ROWS);
    srand(4242);
    for (int k = 0; k < GOT; ++k) {
        raw[k] = malloc(slab_bytes);
        for (size_t i = 0; i < slab_bytes; ++i) raw[k][i] = (unsigned char) (rand() & 0xff);
        /* keep f16 scales sane: zero most exponent bits in scale position */
        for (int r = 0; r < ROWS; ++r) for (int b = 0; b < NBLK; ++b) {
            unsigned char *bp = raw[k] + ((size_t) r * NBLK + b) * 18;
            bp[1] = (unsigned char) ((bp[1] & 0x03) | 0x38); /* exponent ~ -2..0 */
        }
        for (int i = 0; i < NIN; ++i) act[(size_t) k * NIN + i] = (rand() / (float) RAND_MAX - 0.5f) * 0.2f;
        { const size_t rb = (size_t) NBLK * 18;
          for (int r = 0; r < ROWS; ++r) dot_row_q2_0(raw[k] + (size_t) r * rb, act + (size_t) k * NIN, NIN, &ref[(size_t) k * ROWS + r]); }
    }
    int fails = 0;
    if (!wubu_vk_q20_arena_init(ROWS, NIN)) { printf("FAIL arena init (set WUBU_VK_DN_ARENA_MB)\n"); return 1; }
    static const int64_t keys[2] = { 900001LL, 900002LL };
    const double t0 = now_s();
    double fillk[GOT];
    for (int k = 0; k < GOT; ++k) {
        const double fk = now_s();
        int s = wubu_vk_q20_arena_slot(keys[k]);
        if (s < 0) s = wubu_vk_q20_arena_fill(keys[k], raw[k]);
        fillk[k] = (now_s() - fk) * 1e6;
        if (s < 0) { printf("FAIL fill k=%d\n", k); ++fails; }
    }
    const double tfill = (now_s() - t0) * 1e6 / GOT;
    printf("FILLS %.0fus %.0fus\n", fillk[0], fillk[1]);
    const double t1 = now_s();
    int rc = 0;
    for (int rep = 0; rep < 10; ++rep) rc = wubu_vk_q20_arena_run(keys, act, eo, GOT);
    const double trun = (now_s() - t1) * 1e6 / 10;
    double md = 0.0; long bad = 0;
    for (int i = 0; i < GOT * ROWS; ++i) {
        double d = fabs((double) eo[i] - ref[i]);
        if (!isfinite(eo[i])) ++bad;
        if (d > md) md = d;
    }
printf("%s arena got=%d rc=%d maxabs=%.3e nonfinite=%ld fill=%.0fus/slab run=%.0fus\n",
           (rc == 1 && md < 2e-3 && !bad && !fails) ? "PASS" : "FAIL", GOT, rc, md, bad, tfill, trun);
    long hits = 0, misses = 0, fills = 0; int su = 0, st = 0;
    wubu_vk_q20_arena_stats(&hits, &misses, &fills, &su, &st);
    printf("ARENASTATS hits=%ld misses=%ld fills=%ld slots=%d/%d\n", hits, misses, fills, su, st);
    printf("RESULT %s\n", (rc == 1 && md < 2e-3 && !bad && !fails) ? "PASS" : "FAIL");
    return (rc == 1 && md < 2e-3 && !bad && !fails) ? 0 : 1;
}
