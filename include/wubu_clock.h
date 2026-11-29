#ifndef WUBU_CLOCK_H
#define WUBU_CLOCK_H

/* Monotonic seconds, and the 64-bit seek spelling, for code that has to build on both the Windows
 * iteration box and the Linux box this repo now lives on.
 *
 * This exists because the measure has to be the same on both: the Inkling numbers in
 * docs/INKLING2-REALITY-CHECK.md were taken with QueryPerformanceCounter, and comparing a Linux run
 * timed with clock() (which counts CPU time across OpenMP threads, not wall time) would silently
 * produce a different quantity with the same name. Wall time, monotonic, per platform, one place. */

#if defined(_WIN32)
#include <windows.h>
static inline double wubu_now_s(void)
{
    static LARGE_INTEGER freq;
    LARGE_INTEGER c;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)freq.QuadPart;
}
#define wubu_fseek64(f, off, whence) _fseeki64((f), (long long)(off), (whence))
#else
#include <time.h>
#include <stdio.h>
#include <sys/types.h>
static inline double wubu_now_s(void)
{
    /* timespec_get is C11 and needs no feature macro, which is the point: the comparison has to be
     * wall time on both boxes (CLOCK_MONOTONIC would need _POSIX_C_SOURCE, i.e. a flag in the build).
     * Trade-off stated plainly: NTP could step this clock mid-run, so it is fit for measuring tok/s
     * over seconds, not for intervals that must survive a clock adjustment. */
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
/* Requires _FILE_OFFSET_BITS=64 so off_t is 64-bit; the model is 8+ GB. */
#define wubu_fseek64(f, off, whence) fseeko((f), (off_t)(off), (whence))
#endif

#endif /* WUBU_CLOCK_H */
