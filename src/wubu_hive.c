/*
 * wubu_hive.c -- THE HIVE: the AGI's memory structure (WuBu).
 *
 * Linked fixed blocks + skipfield + freelist. Pure C11.
 *
 * The skipfield lives in the block (uint8_t per slot). A slot is
 * "live" when skip[s] == 0. Erase: skip[s] = 1, live--, and push the
 * block/slot onto the hive freelist. Insert: pop the freelist first,
 * else append to the tail block, else allocate a new block.
 *
 * Iteration walks blocks, and within a block uses the skipfield to
 * jump erased slots (memchr-free scan; the skip byte read is one load
 * per slot -- cache-friendly). The freelist makes erase/insert O(1)
 * with stable pointers and no compaction.
 */
#include "wubu_hive.h"
#include <stdlib.h>
#include <string.h>

#define BLOCK_CAP WUBU_HIVE_BLOCK_CAP

static wubu_hive_block_t *block_alloc(void)
{
    wubu_hive_block_t *blk = (wubu_hive_block_t *)calloc(1, sizeof(*blk));
    if (!blk) return NULL;
    blk->slots = (void **)calloc(BLOCK_CAP, sizeof(void *));
    blk->skip = (uint8_t *)calloc(BLOCK_CAP, sizeof(uint8_t));
    if (!blk->slots || !blk->skip) {
        free(blk->slots); free(blk->skip); free(blk);
        return NULL;
    }
    /* a fresh block has NO live slots: the skipfield must be 1 (erased)
     * everywhere, otherwise foreach would visit never-written slots. The
     * DA test caught this: fresh calloc zeroed skip, so a 64-slot block
     * with 5 live reported 64 "live". Insert sets skip[s]=0. */
    memset(blk->skip, 1, BLOCK_CAP);
    blk->cap = BLOCK_CAP;
    blk->live = 0;
    blk->next = NULL;
    return blk;
}

static void block_free(wubu_hive_block_t *blk)
{
    if (!blk) return;
    free(blk->slots);
    free(blk->skip);
    free(blk);
}

static void free_entries_push(wubu_hive_t *h, wubu_hive_block_t *blk, size_t s)
{
    if (h->n_free == h->free_cap) {
        size_t nc = h->free_cap ? h->free_cap * 2 : 16;
        struct wubu_hive_free_entry *nf =
            (struct wubu_hive_free_entry *)realloc(h->free_entries, nc * sizeof(*nf));
        if (!nf) return;
        h->free_entries = nf;
        h->free_cap = nc;
    }
    h->free_entries[h->n_free].block = blk;
    h->free_entries[h->n_free].slot = s;
    h->n_free++;
}

static int free_entries_pop(wubu_hive_t *h, wubu_hive_block_t **blk, size_t *s)
{
    if (h->n_free == 0) return -1;
    h->n_free--;
    *blk = h->free_entries[h->n_free].block;
    *s = h->free_entries[h->n_free].slot;
    return 0;
}


/* ---- pointer -> slot index (O(1) erase) ----------------------------------
 * erase() is given the payload pointer, which says nothing about where the slot
 * lives. The alternative to this table is a linear scan of the whole hive, which
 * is what this file used to do: O(N) per erase, O(N^2) to erase N elements.
 * Open addressing with linear probing; keys are caller pointers, never NULL, so
 * NULL marks an empty bucket and TOMBSTONE marks a deleted one. */
#define HEV_EMPTY NULL
#define HEV_TOMB  ((void *)(uintptr_t)1)

static size_t hev_hash(const void *p)
{
    uint64_t x = (uint64_t)(uintptr_t)p;
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return (size_t)x;
}

static int hev_resize(wubu_hive_t *h, size_t want)
{
    size_t cap = 4096;   /* a 4096-bucket table is 96 KB; starting at 16 meant fifteen
                          * rehashes to reach 100k slots and made insert 14x slower
                          * than the scan it replaced (measured 125.7 vs 8.7 ns/op) */
    while (cap < want) cap <<= 1;
    struct wubu_hive_hev *ni = (struct wubu_hive_hev *)calloc(cap, sizeof(*ni));
    if (!ni) return -1;
    for (size_t i = 0; i < h->index_cap; i++) {
        void *k = h->index[i].key;
        if (k == HEV_EMPTY || k == HEV_TOMB) continue;
        size_t j = hev_hash(k) & (cap - 1);
        while (ni[j].key != HEV_EMPTY) j = (j + 1) & (cap - 1);
        ni[j] = h->index[i];
    }
    free(h->index);
    h->index = ni;
    h->index_cap = cap;
    h->index_tomb = 0;
    return 0;
}

static int hev_put(wubu_hive_t *h, void *key, wubu_hive_block_t *blk, size_t slot)
{
    if (h->index_cap == 0 || (h->index_used + h->index_tomb + 1) * 2 >= h->index_cap) {
        if (hev_resize(h, (h->index_used + 1) * 4) != 0) return -1;
    }
    size_t mask = h->index_cap - 1;
    size_t j = hev_hash(key) & mask;
    size_t first_tomb = (size_t)-1;
    for (;;) {
        void *k = h->index[j].key;
        if (k == key) { h->index[j].blk = blk; h->index[j].slot = slot; return 0; }
        if (k == HEV_TOMB) { if (first_tomb == (size_t)-1) first_tomb = j; }
        else if (k == HEV_EMPTY) {
            size_t dst = (first_tomb != (size_t)-1) ? first_tomb : j;
            if (first_tomb != (size_t)-1) h->index_tomb--;
            h->index[dst].key = key;
            h->index[dst].blk = blk;
            h->index[dst].slot = slot;
            h->index_used++;
            return 0;
        }
        j = (j + 1) & mask;
    }
}

static struct wubu_hive_hev *hev_find(wubu_hive_t *h, void *key)
{
    if (h->index_cap == 0) return NULL;
    size_t mask = h->index_cap - 1;
    size_t j = hev_hash(key) & mask;
    for (;;) {
        void *k = h->index[j].key;
        if (k == HEV_EMPTY) return NULL;
        if (k == key) return &h->index[j];
        j = (j + 1) & mask;
    }
}

static void hev_del(wubu_hive_t *h, struct wubu_hive_hev *e)
{
    e->key = HEV_TOMB;
    e->blk = NULL;
    e->slot = 0;
    h->index_used--;
    h->index_tomb++;
}

int wubu_hive_init(wubu_hive_t *h)
{
    if (!h) return -1;
    memset(h, 0, sizeof(*h));
    return 0;
}

int wubu_hive_insert(wubu_hive_t *h, void *ptr)
{
    if (!h || !ptr) return -1;
    /* 1. reuse a freelist entry (the LIFO pop) */
    wubu_hive_block_t *blk;
    size_t s;
    if (free_entries_pop(h, &blk, &s) == 0) {
        blk->slots[s] = ptr;
        blk->skip[s] = 0;
        blk->live++;
        h->total_live++;
        h->reuses++;
        if (h->index_cap) (void)hev_put(h, ptr, blk, s);
        return 0;
    }
    /* 2. append to the tail block if it has room. In a freelist-less
     * tail, live slots are contiguous at indices [0, live) -- the next
     * free slot is exactly at index `live` (skip is 0 there). */
    if (h->tail && h->tail->live < h->tail->cap) {
        wubu_hive_block_t *t = h->tail;
        size_t s2 = t->live;
        t->slots[s2] = ptr;
        t->skip[s2] = 0;
        t->live++;
        h->total_live++;
        h->allocs++;
        if (h->index_cap) (void)hev_put(h, ptr, t, s2);
        return 0;
    }
    /* 3. new block */
    wubu_hive_block_t *nb = block_alloc();
    if (!nb) return -1;
    nb->slots[0] = ptr;
    nb->skip[0] = 0;
    nb->live = 1;
    if (h->tail) h->tail->next = nb;
    else h->head = nb;
    h->tail = nb;
    h->n_blocks++;
    h->total_live++;
    h->allocs++;
    if (h->index_cap) (void)hev_put(h, ptr, nb, (size_t)0);
    return 0;
}


/* Built on the first erase, not on insert. Insert is the common path and must not pay
 * for an index that may never be needed; building it lazily keeps fill at the same
 * speed as before this change. Sized exactly (one count pass, then one fill pass) so
 * there are no rehashes during the build itself. */
static int hev_build(wubu_hive_t *h)
{
    size_t live = 0;
    for (wubu_hive_block_t *blk = h->head; blk; blk = blk->next) live += blk->live;
    size_t cap = 4096;
    while (cap < (live + 1) * 2) cap <<= 1;
    h->index = (struct wubu_hive_hev *)calloc(cap, sizeof(*h->index));
    if (!h->index) return -1;
    h->index_cap = cap;
    h->index_used = 0;
    h->index_tomb = 0;
    for (wubu_hive_block_t *blk = h->head; blk; blk = blk->next)
        for (size_t s = 0; s < blk->cap; s++)
            if (blk->skip[s] == 0 && blk->slots[s]) (void)hev_put(h, blk->slots[s], blk, s);
    return 0;
}

int wubu_hive_erase(wubu_hive_t *h, void *ptr)
{
    if (!h || !ptr) return -1;
    if (h->index_cap == 0) (void)hev_build(h);
    struct wubu_hive_hev *e = hev_find(h, ptr);
    if (!e) return -1;                       /* not in the hive */
    wubu_hive_block_t *blk = e->blk;
    size_t s = e->slot;
    hev_del(h, e);
    blk->skip[s] = 1;
    blk->slots[s] = NULL;                    /* drop the stale pointer */
    blk->live--;
    h->total_live--;
    free_entries_push(h, blk, s);            /* freelist (LIFO) */
    return 0;
}

size_t wubu_hive_foreach(const wubu_hive_t *h,
                         int (*fn)(void *ptr, void *user), void *user)
{
    if (!h || !fn) return 0;
    size_t visited = 0;
    for (const wubu_hive_block_t *blk = h->head; blk; blk = blk->next) {
        if (blk->live == 0) continue;
        for (size_t s = 0; s < blk->cap; s++) {
            if (blk->skip[s] == 0) {
                visited++;
                if (fn(blk->slots[s], user)) return visited;   /* stop */
            }
        }
    }
    return visited;
}

size_t wubu_hive_live(const wubu_hive_t *h)
{
    return h ? h->total_live : 0;
}

size_t wubu_hive_capacity(const wubu_hive_t *h)
{
    if (!h) return 0;
    return h->n_blocks * BLOCK_CAP;
}

void wubu_hive_clear(wubu_hive_t *h)
{
    if (!h) return;
    wubu_hive_block_t *blk = h->head;
    while (blk) {
        wubu_hive_block_t *nx = blk->next;
        block_free(blk);
        blk = nx;
    }
    free(h->free_entries);
    free(h->index);
    memset(h, 0, sizeof(*h));
}

/* the hive holds USER payloads (opaque pointers); clear cannot free
 * them. clear_with(free_fn) calls free_fn on every live payload first
 * (the owner's destructor), then clears. The ASan-clean teardown for
 * hive-backed modules. */
void wubu_hive_clear_with(wubu_hive_t *h, void (*free_fn)(void *ptr))
{
    if (!h) return;
    if (free_fn) {
        /* Iterate inline instead of casting free_fn to a foreach callback: calling
         * a void(*)(void*) through an int(*)(void*,void*) is UB (the old cast here),
         * even when it happens to work on this ABI. */
        for (wubu_hive_block_t *blk = h->head; blk; blk = blk->next)
            for (size_t s = 0; s < blk->cap; s++)
                if (blk->skip[s] == 0) free_fn(blk->slots[s]);
    }
    wubu_hive_clear(h);
}
