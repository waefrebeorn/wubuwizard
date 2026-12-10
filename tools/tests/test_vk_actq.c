/* test_vk_actq: GPU q8_0 quantise vs in2_q8_0_quantise (bit-exact blocks). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubu_vk_lane.h"
#include "wubu_iq2q8.h"
void in2_q8_0_quantise(const float *x, int64_t n_groups, in2_q8_0_blk *out);
static int run_case(int rows, int n_in, unsigned seed)
{
    const int groups = rows * (n_in / 32);
    float *x = malloc(sizeof(float) * (size_t) rows * n_in);
    in2_q8_0_blk *ref = malloc(sizeof(in2_q8_0_blk) * groups);
    uint8_t *got = malloc((size_t) groups * 34);
    srand(seed);
    for (size_t i = 0; i < (size_t) rows * n_in; ++i) x[i] = (rand() / (float) RAND_MAX - 0.5f) * 8.0f;
    if (rows > 1 && n_in >= 64) x[rows * n_in - 1] = 0.0f;   /* exercise zero block tail */
    in2_q8_0_quantise(x, groups, ref);
    const int rc = wubu_vk_actq(x, rows, n_in, got);
    if (rc != 1) { printf("FAIL rows=%d n=%d: gpu declined\n", rows, n_in); return 1; }
    int bad = 0;
    if (memcmp(got, ref, (size_t) groups * 34) != 0) {
        bad = 1;
        for (int g = 0; g < groups; ++g) {
            const uint8_t *gb = got + (size_t) g * 34;
            const uint8_t *rb = (const uint8_t *) (ref + g);
            if (memcmp(gb, rb, 34) != 0) {
                printf("  group %d differs: got d=%04x qs[0..3]=%d %d %d %d | ref d=%04x qs=%d %d %d %d\n", g,
                       gb[0] | (gb[1] << 8), (int8_t) gb[2], (int8_t) gb[3], (int8_t) gb[4], (int8_t) gb[5],
                       rb[0] | (rb[1] << 8), (int8_t) rb[2], (int8_t) rb[3], (int8_t) rb[4], (int8_t) rb[5]);
                break;
            }
        }
    }
    printf("%s rows=%d n=%d groups=%d bit-exact=%d\n", bad ? "FAIL" : "PASS", rows, n_in, groups, !bad);
    free(x); free(ref); free(got);
    return bad;
}
/* all-zero input: d=0 path (id=0, qs=0) */
static int run_zero(void)
{
    float x[64] = {0};
    in2_q8_0_blk ref[2];
    uint8_t got[68];
    in2_q8_0_quantise(x, 2, ref);
    const int rc = wubu_vk_actq(x, 1, 64, got);
    const int bad = rc != 1 || memcmp(got, ref, 68) != 0;
    printf("%s zero-input bit-exact=%d\n", bad ? "FAIL" : "PASS", !bad);
    return bad;
}
int main(void)
{
    int fails = 0;
    fails += run_case(1, 2304, 11);
    fails += run_case(4, 2304, 22);
    fails += run_case(8, 512, 33);
    fails += run_case(1, 32, 44);
    fails += run_case(33, 1024, 55);
    fails += run_zero();
    printf(fails ? "RESULT FAIL %d\n" : "RESULT PASS\n", fails);
    return fails != 0;
}
