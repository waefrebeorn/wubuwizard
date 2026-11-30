/* wubu_wall.c -- the monotonic clock, one owner. See include/wubu_wall.h for why it is a leaf and not engine code. */
#define _POSIX_C_SOURCE 200809L
#include "wubu_wall.h"

#include <time.h>

double wubu_wall_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + 1e-9 * (double) ts.tv_nsec;
}
