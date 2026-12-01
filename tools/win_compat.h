#ifndef WUBU_WIN_COMPAT_H
#define WUBU_WIN_COMPAT_H

/*
 * tools/win_compat.h -- the Windows API these gates actually use, available everywhere.
 *
 * Four EG gates (115, 122, 123, 124) included <windows.h> for one reason: QueryPerformanceCounter for timing.
 * On Linux that made them unbuildable, which made them not-gates for every workflow except a mingw one -- and the
 * sweep that found this counted them as "no binary" rather than as gates.
 *
 * On Windows this includes the real header and changes nothing. Elsewhere it provides the two calls in terms of
 * CLOCK_MONOTONIC, so the gate builds and measures on both platforms and the numbers stay comparable (a
 * nanosecond-resolution monotonic clock either way).
 *
 * If a gate ever needs more than a timer from the Windows API, that call belongs behind its own #ifdef in that
 * gate -- do not grow this header into a pretend Windows.
 */

#if defined(_WIN32)
#include <windows.h>
#else

#include <stdint.h>
#include <time.h>

typedef struct { uint64_t QuadPart; } LARGE_INTEGER;

static inline int QueryPerformanceFrequency(LARGE_INTEGER *f)
{
    if (f) f->QuadPart = 1000000000ull;      /* 1 GHz: counter units are nanoseconds */
    return 1;
}

static inline int QueryPerformanceCounter(LARGE_INTEGER *c)
{
    struct timespec t;
    if (!c) return 0;
    clock_gettime(CLOCK_MONOTONIC, &t);
    c->QuadPart = (uint64_t) t.tv_sec * 1000000000ull + (uint64_t) t.tv_nsec;
    return 1;
}

#endif

#endif /* WUBU_WIN_COMPAT_H */
