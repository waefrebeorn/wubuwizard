/* wubu_kv_table.h -- KV block table: logical->physical metadata for the
 * hierarchical KV hierarchy (G16 piece 2b, host side).
 *
 * Pattern after PagedAttention block tables (logical blocks filled left to
 * right, physical blocks allocated on demand, per-entry filled counts),
 * extended with the Lux hierarchy state machine:
 *
 *   RAW       tokens stored verbatim (tier 0)
 *   LEAF      dual-slot compressed leaf, active on its own (tier 2)
 *   PARENTED  leaf covered by a semigroup parent (parent slots serve it)
 *   MASKED    parent invalidated by a leaf promotion (O(1) mask; the
 *             promoted leaf goes RAW, its siblings fall back to LEAF)
 *
 * This module owns METADATA only -- no K/V bytes (the engine owns data;
 * G17's block store and the lane own movement). Tier assignment is the
 * water-filling solver's (wubu_kv_tiers); this table stores its output.
 */
#ifndef WUBU_KV_TABLE_H
#define WUBU_KV_TABLE_H

#include <stddef.h>
#include <stdint.h>

enum {
    WUBU_KV_RAW = 0,       /* verbatim tokens */
    WUBU_KV_LEAF = 1,      /* dual-slot compressed, active itself */
    WUBU_KV_PARENTED = 2,  /* covered by a parent entry */
    WUBU_KV_MASKED = 3     /* parent invalidated by promotion */
};

typedef struct {
    int layer;
    int block_idx;   /* logical block index within the layer (-1 for parents) */
    int tier;        /* solver tier 0..3 */
    int state;       /* WUBU_KV_* */
    int parent;      /* entry index of covering parent, or -1 */
    int phys;        /* physical slot id (engine-assigned), or -1 */
    int filled;      /* tokens filled, 0..cb */
    double score;    /* salience S fed to the tier solver */
    int child_start; /* parents: first covered block_idx; leaves: -1 */
} wubu_kv_entry_t;

typedef struct {
    wubu_kv_entry_t *e;
    int n, cap;
    int cb;          /* tokens per logical block */
} wubu_kv_table_t;

/* Init with tokens-per-block cb (>=1). Returns 0/-1. */
int wubu_kv_table_init(wubu_kv_table_t *t, int cb);
void wubu_kv_table_free(wubu_kv_table_t *t);

/* Append a leaf entry (state RAW, phys -1, parent -1). Returns index or -1. */
int wubu_kv_table_add(wubu_kv_table_t *t, int layer, int block_idx, double score);

/* Run the water-filling solver over entry scores; writes tiers.
 * costs/utils: the solver's 4-tier arrays. Returns 0/-1/-2 (solver fail). */
int wubu_kv_table_solve(wubu_kv_table_t *t, double budget,
                        const double costs[4], const double utils[4]);

/* Mark children[] (leaf entries of one layer) as covered by parent_entry:
 * children -> PARENTED with parent link; parent.state stays as-is (caller
 * added it as its own entry). Returns 0/-1. */
int wubu_kv_table_parent(wubu_kv_table_t *t, int parent_entry,
                         const int *children, int g);

/* Promote one PARENTED leaf to RAW: the covering parent becomes MASKED
 * (O(1) mask, no sibling data touched), remaining siblings fall back to
 * LEAF. Returns 0, -1 bad args, -2 leaf is not PARENTED. */
int wubu_kv_table_promote(wubu_kv_table_t *t, int leaf_entry);

/* Find entry by (layer, block_idx); parents (block_idx -1) are skipped.
 * Returns index or -1. */
int wubu_kv_table_find(const wubu_kv_table_t *t, int layer, int block_idx);

#endif /* WUBU_KV_TABLE_H */
