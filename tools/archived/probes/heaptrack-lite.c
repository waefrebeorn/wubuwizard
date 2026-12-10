/* heaptrack-lite.c -- find which call site holds the memory.
 *
 * A live-bytes-per-call-site interposer. Every malloc/calloc/realloc is recorded in a pointer table with the return
 * address of the caller; free subtracts. At exit the top sites by LIVE bytes are printed with their symbol.
 *
 * Why not valgrind: massif could not get through the 7.9 GB model load in 20 minutes on this box.
 *
 *   gcc -O2 -shared -fPIC -o /tmp/leak.so tools/heaptrack-lite.c -ldl
 *   LD_PRELOAD=/tmp/leak.so ./gen_fast 200 ...
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define TBL (1u << 21)

typedef struct { void *p; size_t sz; void *ra; } ent;
static ent tbl[TBL];
static int inited;
static void *(*real_malloc)(size_t);
static void *(*real_calloc)(size_t, size_t);
static void *(*real_realloc)(void *, size_t);
static void  (*real_free)(void *);

static void init(void)
{
    if (inited) return;
    inited = 1;
    real_malloc  = dlsym(RTLD_NEXT, "malloc");
    real_calloc  = dlsym(RTLD_NEXT, "calloc");
    real_realloc = dlsym(RTLD_NEXT, "realloc");
    real_free    = dlsym(RTLD_NEXT, "free");
}

static size_t slot(void *p)
{
    uintptr_t x = (uintptr_t)p;
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33;
    return (size_t)(x & (TBL - 1));
}

static void record(void *p, size_t sz, void *ra)
{
    if (!p) return;
    size_t i = slot(p);
    for (size_t n = 0; n < TBL; ++n, i = (i + 1) & (TBL - 1)) {
        if (tbl[i].p == NULL || tbl[i].p == p) { tbl[i].p = p; tbl[i].sz = sz; tbl[i].ra = ra; return; }
    }
}

static void forget(void *p)
{
    if (!p) return;
    size_t i = slot(p);
    for (size_t n = 0; n < TBL; ++n, i = (i + 1) & (TBL - 1)) {
        if (tbl[i].p == p) { tbl[i].p = NULL; return; }
        if (tbl[i].p == NULL) return;
    }
}

void *malloc(size_t sz)
{
    init();
    void *p = real_malloc(sz);
    record(p, sz, __builtin_return_address(0));
    return p;
}

void *calloc(size_t n, size_t sz)
{
    init();
    void *p = real_calloc(n, sz);
    record(p, n * sz, __builtin_return_address(0));
    return p;
}

void *realloc(void *old, size_t sz)
{
    init();
    forget(old);
    void *p = real_realloc(old, sz);
    record(p, sz, __builtin_return_address(0));
    return p;
}

void free(void *p)
{
    init();
    forget(p);
    real_free(p);
}

__attribute__((destructor)) static void report(void)
{
    /* aggregate live bytes by call site */
    struct { void *ra; size_t bytes; long n; } top[64];
    memset(top, 0, sizeof top);
    for (size_t i = 0; i < TBL; ++i) {
        if (!tbl[i].p) continue;
        void *ra = tbl[i].ra;
        int k = -1;
        for (int j = 0; j < 64; ++j) if (top[j].ra == ra) { k = j; break; }
        if (k < 0) {
            for (int j = 0; j < 64; ++j) if (top[j].ra == NULL) { k = j; break; }
            if (k < 0) continue;
            top[k].ra = ra;
        }
        top[k].bytes += tbl[i].sz;
        top[k].n++;
    }
    /* sort descending by bytes (small array, insertion) */
    for (int i = 1; i < 64; ++i) {
        for (int j = i; j > 0 && top[j].bytes > top[j-1].bytes; --j) {
            __typeof__(top[0]) t = top[j]; top[j] = top[j-1]; top[j-1] = t;
        }
    }
    fprintf(stderr, "\n=== LEAK-LITE: live bytes by call site ===\n");
    for (int j = 0; j < 12 && top[j].ra; ++j) {
        Dl_info info;
        const char *sym = "?";
        unsigned long off = 0;
        if (dladdr(top[j].ra, &info)) {
            if (info.dli_sname) sym = info.dli_sname;
            off = (unsigned long)((char *)top[j].ra - (char *)info.dli_fbase);   /* file offset for addr2line */
        }
        fprintf(stderr, "  %8.2f MB  %8ld blocks  off=0x%lx  %s\n",
                (double)top[j].bytes / 1048576.0, top[j].n, off, sym);
    }
}
