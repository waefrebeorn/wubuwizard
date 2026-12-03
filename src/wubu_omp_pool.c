/* The thread pool has to be born the right size, and libgomp decides that in its own constructor -- before main, before
 * any engine code runs. Setting OMP_NUM_THREADS from wubu_inkling2_load() is too late: measured with
 * strace -c -e trace=clone3 on 4 decode tokens, the setenv version still issued 1,559 clone3 calls (each with a stack
 * mmap + munmap), while OMP_NUM_THREADS=8 in the environment at exec time issues 7.
 *
 * What the churn costs, measured (34 tokens, first 12 dropped, AC, performance governor):
 *
 *     default pool (24)      8.49 tok/s
 *     OMP_NUM_THREADS=8      9.15 tok/s     +7.8%
 *     OMP_NUM_THREADS=16     8.49
 *     OMP_NUM_THREADS=24     8.46
 *
 * So the pool is pinned by re-executing once with the variable set. This is a constructor because it must beat libgomp's;
 * it re-execs the same image via /proc/self/exe with IN2_POOL_SET in the environment so it happens exactly once.
 *
 * Opt out with IN2_THREADS (an engine knob that must reach the pool) or IN2_KEEP_POOL=1.
 */
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>

#define IN2_POOL_MAX 8

__attribute__((constructor)) static void in2_pool_size_guard(void)
{
    if (getenv("OMP_NUM_THREADS") || getenv("IN2_THREADS") || getenv("IN2_KEEP_POOL")) return;
    if (getenv("IN2_POOL_SET")) return;              /* already re-exec'd: never loop */

    char nt[8];
    long np = sysconf(_SC_NPROCESSORS_ONLN);
    int want = (np > IN2_POOL_MAX || np < 1) ? IN2_POOL_MAX : (int) np;
    snprintf(nt, sizeof nt, "%d", want);
    setenv("OMP_NUM_THREADS", nt, 1);
    setenv("IN2_POOL_SET", "1", 1);

    /* argv is not available in a constructor; /proc/self/cmdline is. */
    FILE *f = fopen("/proc/self/cmdline", "rb");
    if (!f) return;
    static char buf[8192];
    size_t n = fread(buf, 1, sizeof buf - 1, f);
    fclose(f);
    if (!n) return;
    buf[n] = 0;

    char *argv[64];
    int argc = 0;
    for (size_t i = 0; i < n && argc < 63; ) {
        argv[argc++] = buf + i;
        i += strlen(buf + i) + 1;
    }
    argv[argc] = NULL;
    execv("/proc/self/exe", argv);
    /* If execv fails the process simply continues with the unset pool: no worse than before. */
}
