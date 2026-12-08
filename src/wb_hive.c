/*
 * wb_hive.c -- THE HIVE. See wb_hive.h.
 */
#include "wb_hive.h"

#include <stdlib.h>
#include <string.h>

static wb_hive_block *wb_hive_block_new(wb_hive *h) {
    wb_hive_block *b = (wb_hive_block *)calloc(1, sizeof(*b));
    if (!b) return NULL;
    size_t cap = h->block_cap;
    if (h->max_block_cap > cap && h->tail) {
        cap = h->tail->cap * 2;
        if (cap > h->max_block_cap) cap = h->max_block_cap;
        if (cap < h->block_cap) cap = h->block_cap;
    }
    b->elems = (unsigned char *)calloc(cap * h->elem_size, 1);
    b->skip  = (uint8_t *)calloc(cap, 1);
    b->gen   = h->want_gens ? (uint32_t *)calloc(cap, sizeof(uint32_t)) : NULL;
    /* One failure path for all three arrays. This used to be two: a guard for gen, then a guard for
     * elems/skip that freed only elems and skip -- so a failure in elems or skip leaked the gen array
     * it had just successfully allocated. LeakSanitizer found it (12 blocks, 608 bytes) and the OOM gate
     * reproduces it deterministically at k=2. Free everything that was asked for; free(NULL) is a no-op. */
    if (!b->elems || !b->skip || (h->want_gens && !b->gen)) {
        free(b->elems); free(b->skip); free(b->gen); free(b);
        return NULL;
    }
    /* a fresh block has NO live slots: skip must be 1 (erased) everywhere,
     * otherwise foreach would visit never-written slots. */
    memset(b->skip, 1, cap);   /* the grown cap, not block_cap: the tail slots of a
                                * bigger block would otherwise read as live and break
                                * the live-count invariant (validate -1, caught by the
                                * growth bench the first time it ran) */
    b->cap = cap;
    b->live = 0;
    b->next = NULL;
    return b;
}

/* Keep blocks sorted by elems address so a bare-pointer drop can binary search
 * instead of walking the list. New blocks are appended in allocation order,
 * which is usually already sorted, so the insert is a memmove of 0 elements in
 * the common case. */
static int wb_hive_bidx_add(wb_hive *h, wb_hive_block *b) {
    /* Grow both indexes before inserting into either, so a partial insert (one index
     * updated, the other out of memory) cannot leave them disagreeing. */
    if (h->n_bidx == h->cap_bidx) {
        size_t nc = h->cap_bidx ? h->cap_bidx * 2u : (size_t)WB_HIVE_INITIAL_BIDX_CAP;
        wb_hive_block **nv = (wb_hive_block **)realloc(h->bidx, nc * sizeof(*nv));
        if (!nv) return -1;
        h->bidx = nv; h->cap_bidx = nc;
    }
    if (h->n_bidx_ptr == h->cap_bidx_ptr) {
        size_t nc = h->cap_bidx_ptr ? h->cap_bidx_ptr * 2u : (size_t)WB_HIVE_INITIAL_BIDX_CAP;
        wb_hive_block **nv = (wb_hive_block **)realloc(h->bidx_ptr, nc * sizeof(*nv));
        if (!nv) return -1;
        h->bidx_ptr = nv; h->cap_bidx_ptr = nc;
    }
    size_t lo = 0, hi = h->n_bidx;
    while (lo < hi) {                       /* first position with elems > b->elems */
        size_t mid = lo + (hi - lo) / 2;
        if ((uintptr_t)h->bidx[mid]->elems <= (uintptr_t)b->elems) lo = mid + 1; else hi = mid;
    }
    memmove(&h->bidx[lo + 1], &h->bidx[lo], (h->n_bidx - lo) * sizeof(*h->bidx));
    h->bidx[lo] = b;
    h->n_bidx++;
    /* The same block in the address-sorted index that handle_get searches. */
    lo = 0; hi = h->n_bidx_ptr;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if ((uintptr_t)h->bidx_ptr[mid] < (uintptr_t)b) lo = mid + 1; else hi = mid;
    }
    memmove(&h->bidx_ptr[lo + 1], &h->bidx_ptr[lo],
            (h->n_bidx_ptr - lo) * sizeof(*h->bidx_ptr));
    h->bidx_ptr[lo] = b;
    h->n_bidx_ptr++;
    return 0;
}

static void wb_hive_block_free(wb_hive_block *b) {
    if (!b) return;
    free(b->elems); free(b->skip); free(b->gen); free(b);
}

/* Reserve room for one more freelist entry, or report failure WITHOUT changing anything.
 *
 * This used to happen inside free_push, after the slot had already been marked erased -- so an allocation
 * failure left an erased slot that the freelist did not know about. The append path trusts that every free
 * slot is either in the freelist or above `live`; a hole below `live` breaks that, and the next emit hands
 * out a slot that is still live. The pool's job queue runs entirely on this: two jobs in one record made
 * jobs vanish from the linked list, `pending` never reached zero, and wb_pool_wait slept forever.
 *
 * Callers must reserve before they mutate a slot, and refuse the drop if the reservation fails. */
static int wb_hive_free_reserve(wb_hive *h) {
    if (h->n_free < h->free_cap) return 0;
    size_t nc = h->free_cap ? h->free_cap * 2u : (size_t)WB_HIVE_INITIAL_FREE_CAP;
    wb_hive_slot *nf = (wb_hive_slot *)realloc(h->free_entries, nc * sizeof(*nf));
    if (!nf) return -1;
    h->free_entries = nf;
    h->free_cap = nc;
    return 0;
}

static void wb_hive_free_push(wb_hive *h, wb_hive_block *b, size_t s) {
    h->free_entries[h->n_free].block = b;   /* capacity is guaranteed by free_reserve */
    h->free_entries[h->n_free].slot = s;
    h->n_free++;
}

static int wb_hive_free_pop(wb_hive *h, wb_hive_block **b, size_t *s) {
    if (h->n_free == 0) return -1;
    h->n_free--;
    *b = h->free_entries[h->n_free].block;
    *s = h->free_entries[h->n_free].slot;
    return 0;
}

int wb_hive_init(wb_hive *h, size_t elem_size, size_t block_cap) {
    if (!h || elem_size == 0) return -1;
    memset(h, 0, sizeof(*h));
    h->elem_size = elem_size;
    h->block_cap = block_cap ? block_cap : (size_t)WB_HIVE_INITIAL_BLOCK_CAP;
    return 0;
}
int wb_hive_init_growing(wb_hive *h, size_t elem_size, size_t block_cap, size_t max_block_cap) {
    if (wb_hive_init(h, elem_size, block_cap) != 0) return -1;
    h->max_block_cap = (max_block_cap > block_cap) ? max_block_cap : 0;
    return 0;
}

int wb_hive_init_handles(wb_hive *h, size_t elem_size, size_t block_cap, size_t max_block_cap) {
    if (wb_hive_init_growing(h, elem_size, block_cap, max_block_cap) != 0) return -1;
    h->want_gens = 1;
    return 0;
}

/* Find the block that owns a bare pointer, via the same sorted index drop() uses. */
static wb_hive_block *find_block(wb_hive *h, const void *elem, size_t *slot_out) {
    unsigned char *p = (unsigned char *)elem;
    size_t lo = 0, hi = h->n_bidx;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if ((uintptr_t)h->bidx[mid]->elems <= (uintptr_t)p) lo = mid + 1; else hi = mid;
    }
    if (!lo) return NULL;
    wb_hive_block *b = h->bidx[lo - 1];
    if (p < b->elems || p >= b->elems + b->cap * h->elem_size) return NULL;
    size_t s = (size_t)(p - b->elems);
    if (s % h->elem_size) return NULL;                     /* not on a slot boundary */
    if (slot_out) *slot_out = s / h->elem_size;
    return b;
}

wb_hive_handle wb_hive_handle_of(wb_hive *h, void *elem) {
    wb_hive_handle hh = { NULL, 0, 0 };
    if (!h || !elem || !h->want_gens) return hh;
    size_t slot = 0;
    wb_hive_block *b = find_block(h, elem, &slot);
    if (!b || b->skip[slot]) return hh;                    /* unknown or already dead */
    hh.block = b; hh.slot = slot; hh.gen = b->gen[slot];
    return hh;
}

/* Present in the index AND live AND same generation. The index check happens first so
 * a handle to a cleared hive is rejected without touching freed memory. */
static int handle_block_present(wb_hive *h, const wb_hive_block *b) {
    size_t lo = 0, hi = h->n_bidx_ptr;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if ((uintptr_t)h->bidx_ptr[mid] < (uintptr_t)b) lo = mid + 1; else hi = mid;
    }
    return lo < h->n_bidx_ptr && h->bidx_ptr[lo] == b;
}

void *wb_hive_handle_get(wb_hive *h, wb_hive_handle hh) {
    if (!h || !hh.block || !h->want_gens) return NULL;
    if (!handle_block_present(h, hh.block)) return NULL;
    if (hh.slot >= hh.block->cap) return NULL;
    if (hh.block->skip[hh.slot]) return NULL;
    if (!hh.block->gen || hh.block->gen[hh.slot] != hh.gen) return NULL;
    return hh.block->elems + hh.slot * h->elem_size;
}

void *wb_hive_elem_at(const wb_hive *h, const wb_hive_block *b, size_t slot) {
    if (!h || !b || slot >= b->cap) return NULL;
    return (void *)(b->elems + slot * h->elem_size);
}

int wb_hive_handle_drop(wb_hive *h, wb_hive_handle hh) {
    if (!wb_hive_handle_get(h, hh)) return -1;
    wb_hive_drop_at(h, hh.block, hh.slot);
    return 0;
}


void wb_hive_clear(wb_hive *h) {
    if (!h) return;
    wb_hive_block *b = h->head;
    while (b) { wb_hive_block *nx = b->next; wb_hive_block_free(b); b = nx; }
    free(h->free_entries);
    free(h->bidx);
    free(h->bidx_ptr);
    /* preserve the configuration (element size + block capacity): clear is a
     * content reset, not a de-initialisation. */
    size_t es = h->elem_size, bc = h->block_cap, mc = h->max_block_cap;
    memset(h, 0, sizeof(*h));
    h->elem_size = es;
    h->block_cap = bc;
    h->max_block_cap = mc;
}

void wb_hive_clear_with(wb_hive *h, void (*dtor)(void *elem)) {
    if (!h) return;
    if (dtor) {
        for (wb_hive_block *b = h->head; b; b = b->next)
            for (size_t s = 0; s < b->cap; ++s)
                if (!b->skip[s]) dtor(b->elems + s * h->elem_size);
    }
    wb_hive_clear(h);
}

void *wb_hive_emit(wb_hive *h) {
    if (!h) return NULL;
    wb_hive_block *b;
    size_t s;
    /* 1. reuse a freelist slot (LIFO) */
    if (wb_hive_free_pop(h, &b, &s) == 0) {
        b->skip[s] = 0; b->live++; h->total_live++; h->reuses++;
        h->hint = b;
        return b->elems + s * h->elem_size;
    }
    /* 2. append to the tail block. Freelist-less tail slots are contiguous at
     * [0, live), so the next free slot is exactly index `live`. */
    if (h->tail && h->tail->live < h->tail->cap) {
        b = h->tail; s = b->live;
        b->skip[s] = 0; b->live++; h->total_live++; h->allocs++;
        h->hint = b;
        return b->elems + s * h->elem_size;
    }
    /* 3. a new block */
    b = wb_hive_block_new(h);
    if (!b) return NULL;
    b->skip[0] = 0; b->live = 1;
    if (h->tail) h->tail->next = b; else h->head = b;
    h->tail = b;
    h->n_blocks++;
    if (wb_hive_bidx_add(h, b) != 0) {
        /* without an index entry this block's slots could never be found by a
         * pointer drop, so refuse the block rather than hand out a slot that
         * cannot be released. */
        h->tail = NULL;
        for (wb_hive_block *w = h->head; w && w != b; w = w->next) h->tail = w;
        if (h->tail) h->tail->next = NULL; else h->head = NULL;
        h->n_blocks--;
        wb_hive_block_free(b);
        return NULL;
    }
    h->total_live++;
    h->allocs++;
    h->hint = b;
    return b->elems;
}

void wb_hive_drop_at(wb_hive *h, wb_hive_block *b, size_t slot) {
    if (!h || !b || slot >= b->cap || b->skip[slot] != 0) return;
    /* Refuse the drop if the slot could not be recorded for reuse: dropping it would leave a hole the
     * append path cannot see, which corrupts the block by handing the slot out twice. The element simply
     * stays live (and is released by clear/clear_with), which is the only failure that keeps every
     * invariant intact. */
    if (wb_hive_free_reserve(h) != 0) return;
    b->skip[slot] = 1;
    if (b->gen) b->gen[slot]++;          /* stale handles to this slot now fail */
    b->elems[slot * h->elem_size] = 0;   /* clear the first byte; contents are dead */
    b->live--;
    h->total_live--;
    h->hint = b;                         /* drops often reverse the emits */
    wb_hive_free_push(h, b, slot);
}

void wb_hive_drop(wb_hive *h, void *elem) {
    if (!h || !elem) return;
    unsigned char *p = (unsigned char *)elem;
    /* the hint is the block of the most recent emit; drops usually reverse the
     * emits, so this is the common case and costs one range check */
    wb_hive_block *hint = h->hint;
    if (hint && p >= hint->elems && p < hint->elems + hint->cap * h->elem_size) {
        wb_hive_drop_at(h, hint, (size_t)(p - hint->elems) / h->elem_size);
        return;
    }
    /* binary search the sorted block index: the greatest block whose elems
     * start at or below p is the only candidate */
    size_t lo = 0, hi = h->n_bidx;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if ((uintptr_t)h->bidx[mid]->elems <= (uintptr_t)p) lo = mid + 1; else hi = mid;
    }
    if (lo > 0) {
        wb_hive_block *b = h->bidx[lo - 1];
        if (p < b->elems + b->cap * h->elem_size) {
            wb_hive_drop_at(h, b, (size_t)(p - b->elems) / h->elem_size);
            return;
        }
    }
    for (wb_hive_block *b = h->head; b; b = b->next) {   /* defensive: never expected */
        if (p < b->elems || p >= b->elems + b->cap * h->elem_size) continue;
        wb_hive_drop_at(h, b, (size_t)(p - b->elems) / h->elem_size);
        return;
    }
}

size_t wb_hive_foreach(wb_hive *h, int (*fn)(void *elem, void *user), void *user) {
    if (!h || !fn) return 0;
    size_t visited = 0;
    for (wb_hive_block *b = h->head; b; b = b->next) {
        if (b->live == 0) continue;
        /* Word-at-a-time hole skipping. The scalar form branches once per slot,
         * and at 50 % erased that branch mispredicts about half the time:
         * measured 4.65 ns/live element against 2.13 ns when dense. The broadword
         * test below turns "which of these 8 slots are live" into one subtract,
         * one andnot and one mask -- the same technique plf::hive/std::hive uses
         * for bulk range-erase. It changes no state and no semantics: same order,
         * same early-stop contract. */
        size_t s = 0;
        const size_t cap = b->cap;
        for (; s + WB_HIVE_LANES <= cap; s += WB_HIVE_LANES) {
            uint64_t w;
            memcpy(&w, b->skip + s, sizeof w);              /* 1 = erased, 0 = live */
            if (w == 0) {                                   /* all 8 live: no branch per slot */
                for (size_t k = 0; k < WB_HIVE_LANES; k++) {
                    visited++;
                    if (fn(b->elems + (s + k) * h->elem_size, user)) return visited;
                }
                continue;
            }
            if (w == 0x0101010101010101ull) continue;        /* all 8 erased */
            for (size_t k = 0; k < WB_HIVE_LANES; k++) {                /* mixed: scalar, and honest about it */
                if (b->skip[s + k]) continue;
                visited++;
                if (fn(b->elems + (s + k) * h->elem_size, user)) return visited;
            }
        }
        for (; s < cap; s++) {                              /* tail */
            if (b->skip[s]) continue;
            void *e = b->elems + s * h->elem_size;
            visited++;
            if (fn(e, user)) return visited;
        }
    }
    return visited;
}

size_t wb_hive_live(const wb_hive *h) { return h ? h->total_live : 0; }
size_t wb_hive_capacity(const wb_hive *h) {
    if (!h) return 0;
    /* Sum the blocks. Geometric growth means they do not all share block_cap, and
     * n_blocks * block_cap reported 16 slots for a hive holding 40 elements. */
    size_t cap = 0;
    for (const wb_hive_block *b = h->head; b; b = b->next) cap += b->cap;
    return cap;
}
int    wb_hive_empty(const wb_hive *h) { return !h || h->total_live == 0; }

int wb_hive_validate(const wb_hive *h) {
    if (!h) return 0;
    size_t total = 0;
    for (const wb_hive_block *b = h->head; b; b = b->next) {
        size_t live = 0;
        for (size_t s = 0; s < b->cap; s++) if (b->skip[s] == 0) live++;
        if (live != b->live) return WB_HIVE_INVALID_LIVE;
        total += live;
    }
    if (total != h->total_live) return WB_HIVE_INVALID_TOTAL;
    for (size_t i = 0; i < h->n_free; i++) {
        const wb_hive_block *b = h->free_entries[i].block;
        size_t s = h->free_entries[i].slot;
        if (!b || s >= b->cap || b->skip[s] != 1) return WB_HIVE_INVALID_FREELIST;
    }
    /* the append path writes at index `live`; that is only safe when every
     * slot below `live` is live, i.e. when no hole is outstanding. */
    if (h->n_free == 0) {
        for (const wb_hive_block *b = h->head; b; b = b->next) {
            for (size_t s = 0; s < b->live; s++)
                if (b->skip[s] != 0) return WB_HIVE_INVALID_SKIP;
        }
    }
        /* the sorted index is what drop() searches; if it is short or out of order
     * a live block becomes unreachable and its slots leak */
    if (h->n_bidx != h->n_blocks) return WB_HIVE_INVALID_BIDX;
    for (size_t z = 1; z < h->n_bidx; ++z)
        if ((uintptr_t)h->bidx[z - 1]->elems > (uintptr_t)h->bidx[z]->elems) return WB_HIVE_INVALID_BIDX;
    /* handle_get answers "is this block still mine?" from the address-sorted index. If that
     * index is short, unsorted or duplicated, a live handle reads as stale and handle_drop
     * refuses to release a live element. */
    if (h->n_bidx_ptr != h->n_blocks) return WB_HIVE_INVALID_BIDX_PTR;
    for (size_t z = 1; z < h->n_bidx_ptr; ++z)
        if ((uintptr_t)h->bidx_ptr[z - 1] >= (uintptr_t)h->bidx_ptr[z]) return WB_HIVE_INVALID_BIDX_PTR;
    return 0;
}
