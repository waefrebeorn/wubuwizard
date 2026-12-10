/* wubu_kv_table.c -- see wubu_kv_table.h. Metadata-only block table. */
#include "wubu_kv_table.h"
#include "wubu_kv_tiers.h"

#include <stdlib.h>
#include <string.h>

int wubu_kv_table_init(wubu_kv_table_t *t, int cb)
{
    if (!t || cb < 1) return -1;
    memset(t, 0, sizeof *t);
    t->cb = cb;
    t->cap = 1024;
    t->e = (wubu_kv_entry_t *) malloc(sizeof(wubu_kv_entry_t) * (size_t) t->cap);
    if (!t->e) { t->cap = 0; return -1; }
    return 0;
}

void wubu_kv_table_free(wubu_kv_table_t *t)
{
    if (!t) return;
    free(t->e);
    t->e = NULL;
    t->n = t->cap = 0;
}

int wubu_kv_table_add(wubu_kv_table_t *t, int layer, int block_idx, double score)
{
    if (!t || !t->e || layer < 0) return -1;
    if (t->n >= t->cap) {
        const int ncap = t->cap * 2;
        wubu_kv_entry_t *ne = (wubu_kv_entry_t *) realloc(t->e, sizeof(wubu_kv_entry_t) * (size_t) ncap);
        if (!ne) return -1;
        t->e = ne;
        t->cap = ncap;
    }
    wubu_kv_entry_t *en = &t->e[t->n];
    memset(en, 0, sizeof *en);
    en->layer = layer;
    en->block_idx = block_idx;
    en->tier = 3;
    en->state = WUBU_KV_RAW;
    en->parent = -1;
    en->phys = -1;
    en->filled = 0;
    en->score = score > 0.0 ? score : 0.0;
    en->child_start = -1;
    return t->n++;
}

int wubu_kv_table_solve(wubu_kv_table_t *t, double budget,
                        const double costs[4], const double utils[4])
{
    if (!t || !t->e || t->n < 0) return -1;
    if (t->n == 0) return 0;
    double *scores = (double *) malloc(sizeof(double) * (size_t) t->n);
    int8_t *tiers = (int8_t *) malloc((size_t) t->n);
    if (!scores || !tiers) { free(scores); free(tiers); return -2; }
    for (int i = 0; i < t->n; ++i) scores[i] = t->e[i].score;
    const int rc = wubu_kv_tiers_solve(scores, t->n, budget, costs, utils,
                                       tiers, NULL, NULL, NULL);
    if (rc == 0)
        for (int i = 0; i < t->n; ++i) t->e[i].tier = tiers[i];
    free(scores);
    free(tiers);
    return rc == 0 ? 0 : (rc == -1 ? -1 : -2);
}

int wubu_kv_table_parent(wubu_kv_table_t *t, int parent_entry,
                         const int *children, int g)
{
    if (!t || !t->e || parent_entry < 0 || parent_entry >= t->n || !children || g < 1) return -1;
    const int layer = t->e[parent_entry].layer;
    for (int i = 0; i < g; ++i) {
        const int c = children[i];
        if (c < 0 || c >= t->n || t->e[c].layer != layer) return -1;
    }
    t->e[parent_entry].child_start = t->e[children[0]].block_idx;
    for (int i = 0; i < g; ++i) {
        t->e[children[i]].state = WUBU_KV_PARENTED;
        t->e[children[i]].parent = parent_entry;
    }
    return 0;
}

int wubu_kv_table_promote(wubu_kv_table_t *t, int leaf_entry)
{
    if (!t || !t->e || leaf_entry < 0 || leaf_entry >= t->n) return -1;
    wubu_kv_entry_t *leaf = &t->e[leaf_entry];
    if (leaf->state != WUBU_KV_PARENTED) return -2;
    const int parent = leaf->parent;
    leaf->state = WUBU_KV_RAW;
    leaf->tier = 0;
    leaf->parent = -1;
    if (parent >= 0 && parent < t->n) {
        t->e[parent].state = WUBU_KV_MASKED;      /* O(1) mask: no sibling touched yet */
        for (int i = 0; i < t->n; ++i)
            if (t->e[i].state == WUBU_KV_PARENTED && t->e[i].parent == parent) {
                t->e[i].state = WUBU_KV_LEAF;     /* cold siblings serve themselves again */
                t->e[i].parent = -1;
            }
    }
    return 0;
}

int wubu_kv_table_find(const wubu_kv_table_t *t, int layer, int block_idx)
{
    if (!t || !t->e) return -1;
    for (int i = 0; i < t->n; ++i)
        if (t->e[i].layer == layer && t->e[i].block_idx == block_idx && block_idx >= 0)
            return i;
    return -1;
}
