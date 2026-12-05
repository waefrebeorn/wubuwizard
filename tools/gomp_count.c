
#define _GNU_SOURCE
#include <stdio.h>
#include <dlfcn.h>
#include <execinfo.h>
#include <stdlib.h>
#include <string.h>
static void (*real_par)(void (*)(void*), void*, unsigned, unsigned);
static long n_teams, n_threads, n_real, n_nested;
static int active_teams;   /* global, not TLS: a worker thread inside a team must also read "nested" */
__attribute__((destructor)) static void report(void){
    fprintf(stderr, "GOMPCOUNT TOTAL entries=%ld real_teams=%ld nested=%ld requested_threads=%ld\n",
            n_teams, n_real, n_nested, n_threads);
}
static void sym(void *addr, char *out, size_t n){
    Dl_info di;
    if (dladdr(addr, &di) && di.dli_sname) snprintf(out, n, "%s", di.dli_sname);
    else snprintf(out, n, "%p", addr);
}
void GOMP_parallel(void (*fn)(void*), void *data, unsigned num_threads, unsigned flags){
    if (!real_par) { real_par = dlsym(RTLD_NEXT, "GOMP_parallel"); atexit(report); }
    if (!getenv("GOMPCOUNT")) { real_par(fn, data, num_threads, flags); return; }
    if (n_teams < 12) {
        void *bt[24]; int n = backtrace(bt, 24); char a[128], b[128], c[128];
        if (n > 2) sym(bt[2], a, sizeof a); else snprintf(a, sizeof a, "?");
        if (n > 3) sym(bt[3], b, sizeof b); else snprintf(b, sizeof b, "?");
        if (n > 4) sym(bt[4], c, sizeof c); else snprintf(c, sizeof c, "?");
        fprintf(stderr, "GOMPTEAM #%ld threads=%u: %s <- %s <- %s\n", n_teams, num_threads, a, b, c);
    }
    ++n_teams; n_threads += num_threads;
    const int is_root = (__atomic_load_n(&active_teams, __ATOMIC_ACQ_REL) == 0);
    if (is_root) { __atomic_store_n(&active_teams, 1, __ATOMIC_RELEASE); ++n_real; } else ++n_nested;
    if ((n_teams % 5000) == 0)
        fprintf(stderr, "GOMPCOUNT so far: entries=%ld real_teams=%ld nested=%ld\n", n_teams, n_real, n_nested);
    real_par(fn, data, num_threads, flags);
    if (is_root) __atomic_store_n(&active_teams, 0, __ATOMIC_RELEASE);
}
