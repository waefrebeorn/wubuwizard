/*
 * wb_hive.h -- THE HIVE: linked fixed blocks + skipfield + freelist.
 *
 * Slermed from the wubuwizard/slermes HIVE (wubu_hive.c) and re-cut as the
 * reusable substrate it always was: this replaces FIFO rings and malloc/free
 * chains anywhere a project needs stable slots and high churn.
 *
 *   struct block {
 *       unsigned char *elems;  // inline storage, cap * elem_size
 *       uint8_t *skip;         // skipfield: 1 = erased, 0 = live
 *       size_t live, cap;
 *       struct block *next;
 *   };
 *
 * Why the hive beats a FIFO ring or a linked list:
 *   - cache: each block is a contiguous element array (vector-like locality)
 *   - stable slots: a live element's address never moves; no compaction
 *   - O(1) amortized insert: reuse a freelist slot, else append, else new block
 *   - fast erase: mark the skip byte + push the slot to the freelist
 *   - fast iterate: the skipfield skips holes in one read per slot
 *
 * The element address is stable from emit() until drop(); that is the contract
 * the pool's queue links rely on.
 *
 * C11, no deps.
 */
#ifndef WB_HIVE_H
#define WB_HIVE_H

/* Growth policy. These are the first capacities the arrays are allocated with and the default block size; the code
 * used to spell them as 8 / 16 / 64 at each site, which made "how big does a hive start" unanswerable without reading
 * three functions. */
#define WB_HIVE_INITIAL_BLOCK_CAP 64u   /* slots per block when the caller passes 0 */
#define WB_HIVE_INITIAL_BIDX_CAP  8u    /* block index entries */
#define WB_HIVE_INITIAL_FREE_CAP  16u   /* freelist entries */
#define WB_HIVE_LANES             8u    /* slots visited per inner-loop step in emit/clear */

/* wb_hive_validate's negative codes. They are a public contract (callers print them), so they live here instead of as
 * bare -3 / -4 / -5 literals in the implementation. */
#define WB_HIVE_INVALID_LIVE     (-1)
#define WB_HIVE_INVALID_TOTAL    (-2)
#define WB_HIVE_INVALID_FREELIST (-3)
#define WB_HIVE_INVALID_SKIP     (-4)
#define WB_HIVE_INVALID_BIDX     (-5)
#define WB_HIVE_INVALID_BIDX_PTR (-6)

#include <stddef.h>
#include <stdint.h>

typedef struct wb_hive_block {
    unsigned char       *elems;   /* cap * elem_size, inline */
    uint8_t             *skip;    /* cap bytes: 1 = erased, 0 = live */
    uint32_t            *gen;     /* NULL unless the hive was created with
                                     wb_hive_init_handles; bumped on every drop so a
                                     stale handle can be detected (slot-map style) */
    size_t               live, cap;
    struct wb_hive_block *next;
} wb_hive_block;

typedef struct {
    wb_hive_block *block;
    size_t         slot;
} wb_hive_slot;

/* A validated reference. The block is not a user pointer: it is checked against the
 * hive's block index on every get, so a handle to a cleared hive is rejected rather
 * than dereferenced. gen catches the aliasing case -- same slot, different tenant. */
typedef struct {
    wb_hive_block *block;
    size_t         slot;
    uint32_t       gen;
} wb_hive_handle;

typedef struct {
    size_t       elem_size;
    size_t       block_cap;       /* capacity of the FIRST block (and of every
                                     block when max_block_cap == 0) */
    int          want_gens;       /* 1 when handles are enabled */
    size_t       max_block_cap;   /* 0 = fixed-size blocks. Otherwise each new
                                     block doubles the previous one's capacity up
                                     to this ceiling, which is what std::hive does
                                     (P0447: geometric growth between a min and a
                                     max, default max 8192). At 5M elements and a
                                     fixed 256 the hive needs 19532 blocks; doubling
                                     to 8192 needs ~615, so the block index, the
                                     per-block allocations and drop's binary search
                                     all shrink with it. */
    wb_hive_block *head, *tail;
    size_t       n_blocks, total_live;
    wb_hive_slot *free_entries;   /* LIFO stack of reusable slots */
    size_t       n_free, free_cap;
    size_t       allocs, reuses;
    wb_hive_block *hint;          /* the block of the most recent emit: drops
                                     usually reverse the emits, so this makes the
                                     common drop O(1) instead of a block scan */
    wb_hive_block **bidx;         /* blocks sorted by elems address. The hint
                                     covers drops that reverse emits; every other
                                     drop would walk the whole block list, which
                                     measured 1810 ns/op at 1172 blocks against
                                     6 ns for drop_at. Binary search makes the
                                     unlucky drop O(log blocks) -- ~11 compares
                                     at a thousand blocks, one cache line each. */
    size_t         n_bidx, cap_bidx;
    /* The same blocks sorted by the block struct's own address. This is a *different* key:
     * malloc guarantees nothing about where a block lives relative to its element array, so
     * a block-address lookup cannot be answered by the elems-sorted index -- searching that
     * one by block address reports a live handle as stale whenever the two orders disagree,
     * and handle_drop then refuses to release a live element (a leak that looks like a
     * lifetime bug). handle_get must also be able to reject a block that clear() freed, so
     * this search compares stored pointers and never dereferences the candidate. */
    wb_hive_block **bidx_ptr;
    size_t         n_bidx_ptr, cap_bidx_ptr;
} wb_hive;

/* elem_size must be > 0; block_cap is the fixed slots-per-block. */
int  wb_hive_init(wb_hive *h, size_t elem_size, size_t block_cap);
/* Same, but blocks double in capacity up to max_block_cap (0 = fixed, identical
 * to wb_hive_init). Growth trades up to max_block_cap-1 unused slots of slack for
 * far fewer blocks; nothing about slot stability or erase changes. */
int  wb_hive_init_growing(wb_hive *h, size_t elem_size, size_t block_cap, size_t max_block_cap);
/* Handles: a generation counter per slot (4 bytes/slot) so a stale reference is
 * DETECTED instead of silently reading another tenant's bytes. Off by default
 * because it is a real memory cost; on when lifetime bugs are what you are chasing. */
int  wb_hive_init_handles(wb_hive *h, size_t elem_size, size_t block_cap, size_t max_block_cap);

wb_hive_handle wb_hive_handle_of(wb_hive *h, void *elem);          /* {NULL,0,0} if unknown */
void          *wb_hive_handle_get(wb_hive *h, wb_hive_handle hh);  /* NULL if stale */
int            wb_hive_handle_drop(wb_hive *h, wb_hive_handle hh);

/* Address of slot `slot` in block `b`, as untyped storage. A block's bytes come from calloc, so they carry malloc's
 * alignment; consumers that store a struct in a hive element get a properly typed pointer from here instead of
 * casting `unsigned char *` (which asserts the weaker alignment and is what -Wcast-align rightly rejects). Returns
 * NULL when the slot is out of range for the block. */
void          *wb_hive_elem_at(const wb_hive *h, const wb_hive_block *b, size_t slot); /* 0 dropped, -1 stale */
void wb_hive_clear(wb_hive *h);

/* Acquire a live element slot (contents undefined), or NULL when out of memory.
 * The address is stable until the matching drop. */
void *wb_hive_emit(wb_hive *h);
/* Release an element obtained from emit (by pointer).
 *
 * Under allocation failure the drop may be REFUSED: recording the slot for reuse needs freelist capacity, and
 * dropping it without that record would leave a hole that the append path cannot see (which used to hand the
 * same slot out twice -- it deadlocked the pool's job queue). A refused drop leaves the element live; it is
 * released by clear()/clear_with(). */
void  wb_hive_drop(wb_hive *h, void *elem);
/* O(1) release when the caller already knows the slot. */
void  wb_hive_drop_at(wb_hive *h, wb_hive_block *blk, size_t slot);

/* Clear the hive, first handing every LIVE element to dtor (may be NULL).
 *
 * This is the one-liner for "the elements own memory of their own" -- a hive of
 * structs holding char* / child hives / file handles. Calling wb_hive_clear()
 * directly on such a hive leaks every nested allocation, because clear() only
 * frees the block array.
 *
 * Written to iterate the blocks directly rather than going through foreach():
 * foreach takes an int-returning callback and stops on a nonzero return, so
 * casting a void(*)(void*) destructor to it is undefined behaviour AND silently
 * skips the remaining elements whenever the destructor happens to return
 * nonzero. A destructor must be called exactly once per live element, in any
 * order, with its return value ignored. */
void wb_hive_clear_with(wb_hive *h, void (*dtor)(void *elem));

/* Visit every live element; return nonzero from fn to stop early. */
size_t wb_hive_foreach(wb_hive *h, int (*fn)(void *elem, void *user), void *user);

size_t wb_hive_live(const wb_hive *h);
size_t wb_hive_capacity(const wb_hive *h);
int    wb_hive_empty(const wb_hive *h);

/* Validate every hive invariant. Returns 0 when consistent, or a negative code:
 *   -1 a block's live count disagrees with its skipfield
 *   -2 total_live disagrees with the sum of the block lives
 *   -3 a freelist entry is out of range or points at a live slot
 *   -4 a block's live slots are not contiguous at [0, live) while the
 *      freelist is empty (the append path's precondition)
 *   -5 the block index is not sorted, or has a different block count than the
 *      list (drop's binary search would then miss a live block)
 *   -6 the block-address index disagrees with the block list, is unsorted, or
 *      holds a duplicate (handle_get's staleness verdict would then be a lie)
 */
int wb_hive_validate(const wb_hive *h);

#endif /* WB_HIVE_H */
