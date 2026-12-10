/* wubu_inkling2_mem.c - the allocator contract for this engine, stated once instead of inherited by accident.
 *
 * WHY THIS FILE EXISTS. A 3840-token prefill was killed at total-vm 824 GB while touching 2.6 GB of anonymous memory,
 * and the reservation grew LINEARLY with prompt length: 43.9 GB at 128 tokens, 147.8 at 512, 286.3 at 1024, 562.2 at
 * 2048 -- about 270 MB of address space per prefill token against ~3 MB actually written. Nothing was holding that
 * memory; the allocator was keeping the address range after free.
 *
 * The mechanism is documented in mallopt(3): glibc uses a DYNAMIC mmap threshold, starting at 128 KiB, and "when blocks
 * larger than the current threshold and <= DEFAULT_MMAP_THRESHOLD_MAX are freed, the threshold is adjusted upward to the
 * size of the freed block", with the trim threshold following at twice that. The forward pass allocates and frees
 * multi-megabyte scratch per visit (fwd.c: the expert `act` buffer and the per-row dequant rows), so the threshold walks
 * up to megabytes, after which those blocks come from the heap instead of an mmap and their address space is never
 * returned. With 24 OpenMP threads glibc adds up to 8 arenas per core, each retaining its own share.
 *
 * The engines that do this well do not rely on the allocator at all: llama.cpp builds each graph inside a bump-allocated
 * ggml_context ("no per-node malloc") and reserves ONE contiguous compute buffer through ggml_gallocr, reusing it for
 * every decode -- megabytes of compute buffer where the naive sum of intermediates would be gigabytes. The arena
 * pattern ("reset after each token", O(1) bulk free) is the same idea without a graph.
 *
 * This file therefore does two things, in order of increasing ambition:
 *   1. PINS the allocator (M_MMAP_THRESHOLD fixed so big blocks go back to the kernel; M_ARENA_MAX bounded; trim
 *      threshold pinned) -- one call, and the reservation curve above cannot happen.
 *   2. Offers a per-thread bump arena (`in2_pool_alloc`/`in2_pool_reset`) for the per-forward scratch that the hot
 *      helpers currently malloc and free per row, so the fix does not depend on allocator behaviour at all.
 *
 * Env: WUBU_POOL_OFF=1 disables the pinning (for measuring what it buys), WUBU_POOL_ARENAS=<n> overrides the arena cap,
 * WUBU_POOL_MMAP_KB=<k> overrides the pinned mmap threshold.
 */
#define _GNU_SOURCE
#include "wubu_inkling2_mem.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <malloc.h>

void in2_pool_boot(void)
{
    static int done = 0;
    if (done) return;
    done = 1;
    if (getenv("WUBU_POOL_OFF")) {
        if (getenv("WUBU_POOL_TRACE")) fprintf(stderr, "POOL boot: DISABLED by WUBU_POOL_OFF\n");
        return;
    }
    /* One arena per thread is plenty when the hot scratch comes from the bump arena below; the default is up to
     * 8 * ncores, and each arena keeps what it was given. */
    const char *as = getenv("WUBU_POOL_ARENAS");
    int arenas = as ? atoi(as) : 2;
    const char *mk = getenv("WUBU_POOL_MMAP_KB");
    int mmap_kb = mk ? atoi(mk) : 128;
    if (mmap_kb < 1) mmap_kb = 1;
    mallopt(M_ARENA_MAX, arenas > 0 ? arenas : 2);
    /* Pinning M_MMAP_THRESHOLD also stops the threshold from wandering, which is what let freed multi-MB scratch stay
     * in the heap. The trim threshold is what returns heap tail bytes to the kernel. */
    mallopt(M_MMAP_THRESHOLD, mmap_kb * 1024);
    mallopt(M_TRIM_THRESHOLD, mmap_kb * 1024);
    mallopt(M_TOP_PAD, 0);
    if (getenv("WUBU_POOL_TRACE"))
        fprintf(stderr, "POOL boot: arena_max=%d mmap_threshold=%d KB trim=%d KB\n",
                arenas, mmap_kb, mmap_kb);
}


void in2_pool_trim(void)
{
    if (getenv("WUBU_POOL_OFF")) return;
    malloc_trim(0);
}

/* ---- per-thread bump arena ------------------------------------------------------------------------------------ */

#define IN2_POOL_CHUNK (16u * 1024u * 1024u)
#define IN2_POOL_ALIGN 64u

typedef struct in2_chunk {
    struct in2_chunk *next;
    size_t cap, used;
    unsigned char *base;
} in2_chunk;

static _Thread_local in2_chunk *tl_cur;   /* chunks are linked; tl_cur is the one being bumped */
static _Thread_local size_t tl_total;

void *in2_pool_alloc(size_t n)
{
    if (!n) return NULL;
    n = (n + IN2_POOL_ALIGN - 1) & ~(size_t)(IN2_POOL_ALIGN - 1);
    for (in2_chunk *c = tl_cur; c; c = c->next) {
        if (c->cap - c->used >= n) {
            void *p = c->base + c->used;
            c->used += n;
            return p;
        }
    }
    size_t cap = n > IN2_POOL_CHUNK ? n : IN2_POOL_CHUNK;
    in2_chunk *c = (in2_chunk *) malloc(sizeof *c);
    if (!c) return NULL;
    c->base = (unsigned char *) aligned_alloc(IN2_POOL_ALIGN, (cap + IN2_POOL_ALIGN - 1) & ~(size_t)(IN2_POOL_ALIGN - 1));
    if (!c->base) { free(c); return NULL; }
    c->cap = cap;
    c->used = n;
    c->next = tl_cur;
    tl_cur = c;
    tl_total += cap;
    return c->base;
}

void in2_pool_reset(void)
{
    for (in2_chunk *c = tl_cur; c; c = c->next) c->used = 0;
    /* Keep the chunks: their pages are already faulted in and reused next token. */
}

size_t in2_pool_bytes(void)
{
    return tl_total;
}

void in2_pool_free_all(void)
{
    in2_chunk *c = tl_cur;
    while (c) { in2_chunk *n = c->next; free(c->base); free(c); c = n; }
    tl_cur = NULL;
    tl_total = 0;
}

/* One line per forward when WUBU_POOL_TRACE is set: mallinfo2 splits LIVE bytes (uordblks) from bytes the allocator
 * holds in mmapped segments (hblkhd). They mean different things -- uordblks growing is a leak of memory in use, hblkhd
 * growing with uordblks flat is address space the allocator is sitting on -- and the fix is different for each. */
void in2_pool_stats(const char *tag)
{
    if (!getenv("WUBU_POOL_TRACE")) return;
    struct mallinfo2 mi = mallinfo2();
    fprintf(stderr, "POOLSTAT %s live=%zu KB mmapped=%zu KB arena=%zu KB keepcost=%zu KB pool_tls=%zu KB\n",
            tag ? tag : "-", mi.uordblks / 1024, mi.hblkhd / 1024, mi.arena / 1024, mi.keepcost / 1024,
            tl_total / 1024);
}
