/* tools/test_wubu_wall.c -- behaviour gate for the monotonic clock leaf (src/wubu_wall.c).
 *
 * The point of this module is that everything else can measure time without linking the engine, so the gate has to
 * prove the properties the callers rely on rather than just that the function returns:
 *
 *   1. monotonic     -- a million consecutive reads never go backwards (page cache, NTP steps, scheduler migration)
 *   2. live          -- some of those reads differ, so it is not a frozen constant
 *   3. agreeing      -- its elapsed time matches an independent clock_gettime() over the same interval
 *   4. sane          -- seconds since boot are positive and not absurd
 */
#define _POSIX_C_SOURCE 200809L
#include "wubu_wall.h"

#include <stdio.h>
#include <time.h>

static double raw_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + 1e-9 * (double) ts.tv_nsec;
}

int main(void)
{
    int failures = 0;

    const double t0 = wubu_wall_now();
    if (!(t0 > 0.0)) { printf("FAIL: wubu_wall_now() returned %f, expected > 0\n", t0); ++failures; }
    if (t0 > 1e10) { printf("FAIL: wubu_wall_now() returned %f, not a boot-relative value\n", t0); ++failures; }

    /* 1 + 2: monotonic across many reads, and at least some reads must move. */
    double prev = wubu_wall_now();
    long long regressions = 0, advances = 0;
    for (long i = 0; i < 1000000; ++i) {
        const double t = wubu_wall_now();
        if (t < prev) ++regressions;
        if (t > prev) ++advances;
        prev = t;
    }
    if (regressions != 0) { printf("FAIL: clock went backwards %lld times in 1e6 reads\n", regressions); ++failures; }
    if (advances == 0) { printf("FAIL: clock never advanced in 1e6 reads (frozen)\n"); ++failures; }

    /* 3: the same interval measured two independent ways must agree. */
    const double a_wall = wubu_wall_now();
    const double a_raw = raw_now();
    volatile double sink = 0.0;
    for (long i = 0; i < 5000000; ++i) sink += (double) i;
    const double b_wall = wubu_wall_now();
    const double b_raw = raw_now();
    (void) sink;
    const double d_wall = b_wall - a_wall;
    const double d_raw = b_raw - a_raw;
    const double worst = (d_raw > d_wall) ? d_raw - d_wall : d_wall - d_raw;
    const double scale = (d_raw > 1e-9) ? d_raw : 1e-9;
    if (d_wall < 0.0) { printf("FAIL: negative interval %f\n", d_wall); ++failures; }
    if (worst / scale > 0.05) {
        printf("FAIL: interval disagreement %.3f%% (wall %.6f s, raw %.6f s)\n", 100.0 * worst / scale, d_wall, d_raw);
        ++failures;
    }

    if (failures) { printf("FAIL: test_wubu_wall (%d failure(s))\n", failures); return 1; }
    printf("PASS: test_wubu_wall -- monotonic over 1e6 reads (%lld advances, 0 regressions), "
           "agrees with clock_gettime within 5%% (%.6f s)\n", advances, d_wall);
    return 0;
}
