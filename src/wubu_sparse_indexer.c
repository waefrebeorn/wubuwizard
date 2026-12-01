/*
 * wubu_sparse_indexer.c -- EG-44 indexer policy. Pure C11, no dependencies beyond libm/libc.
 *
 * The three pieces EG-44 deferred, all here now:
 *
 *   trained projection   set_proj(), so rank < dim is an approximation whose recall is measured
 *   correct selection    a descending top-k with no duplicates and a deterministic tie rule
 *   tiled selection      a bounded-scratch tile path with identical output
 *
 * The selection bug this fixes, because it is the kind that hides: the previous version seeded
 * out[] with 0..k-1 and then inserted into it as if it were already sorted by score, so the
 * first k keys were never ordered and never competed with the rest. On the gate's own fixture
 * (keys with dominant low-rank structure, so the true top-k is usually 0..k-1) it passed. Any
 * fixture where a late key outranks an early one exposes it, which is why the gate now asserts
 * descending order and duplicate-freedom explicitly, not just overlap with the exact selector.
 */
#include "wubu_sparse_indexer.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

int wubu_sparse_indexer_init(wubu_sparse_indexer_t *ix, int dim, int rank,
                             unsigned seed) {
    if (!ix || dim <= 0 || rank <= 0 || rank > dim ||
        dim > WUBU_INDEXER_MAX_DIM || rank > WUBU_INDEXER_MAX_RANK) return -1;
    ix->dim = dim;
    ix->rank = rank;
    ix->has_bias = 0;
    memset(ix->proj, 0, sizeof ix->proj);
    memset(ix->bias, 0, sizeof ix->bias);
    for (int r = 0; r < rank; r++) ix->proj[r * dim + r] = 1.0f;
    (void)seed;   /* kept for ABI: the identity default is deterministic by construction */
    return 0;
}

/* An uninitialised struct must be refused, not indexed: rank/dim are caller-visible fields and a zeroed
 * object used to walk proj[] out of range and segfault instead of returning -1. */
static int ix_ok(const wubu_sparse_indexer_t *ix) {
    return ix && ix->rank > 0 && ix->rank <= WUBU_INDEXER_MAX_RANK &&
           ix->dim > 0 && ix->dim <= WUBU_INDEXER_MAX_DIM && ix->rank <= ix->dim;
}

int wubu_sparse_indexer_set_proj(wubu_sparse_indexer_t *ix, const float *proj) {
    if (!ix_ok(ix) || !proj) return -1;
    memcpy(ix->proj, proj, (size_t)ix->rank * (size_t)ix->dim * sizeof(float));
    return 0;
}

int wubu_sparse_indexer_set_bias(wubu_sparse_indexer_t *ix, const float *bias) {
    if (!ix) return -1;
    if (!bias) { ix->has_bias = 0; memset(ix->bias, 0, sizeof ix->bias); return 0; }
    memcpy(ix->bias, bias, (size_t)ix->rank * sizeof(float));
    ix->has_bias = 1;
    return 0;
}

/*
 * Insert (idx, s) into a descending top-k held in (out, val) with `m` valid entries.
 * A tie never displaces an earlier index, which makes the result deterministic and matches
 * the exact selector's behaviour, so the two can be compared index for index.
 */
static void insert_top(int k, int *out, float *val, int *m, int idx, float s) {
    int j;
    if (*m == k && s <= val[k - 1]) return;
    j = (*m < k) ? *m : k - 1;
    while (j > 0 && val[j - 1] < s) { val[j] = val[j - 1]; out[j] = out[j - 1]; j--; }
    val[j] = s;
    out[j] = idx;
    if (*m < k) (*m)++;
}

/* Query-side projection: qp[r] = proj row r . q. Shared by both selectors. */
static void project_query(const wubu_sparse_indexer_t *ix, const float *q,
                          float *qp) {
    for (int r = 0; r < ix->rank; r++) {
        const float *row = ix->proj + (size_t)r * (size_t)ix->dim;
        float s = 0.0f;
        for (int j = 0; j < ix->dim; j++) s += row[j] * q[j];
        qp[r] = s;
    }
}

/* Score one key: sum_r qp[r] * (proj row r . key). */
static float score_key(const wubu_sparse_indexer_t *ix, const float *qp,
                       const float *key) {
    float s = 0.0f;
    for (int r = 0; r < ix->rank; r++) {
        const float *row = ix->proj + (size_t)r * (size_t)ix->dim;
        float kp = 0.0f;
        for (int j = 0; j < ix->dim; j++) kp += row[j] * key[j];
        /* A per-rank bias is constant across keys for a fixed query, so it shifts every score
         * equally and cannot change the ordering. It is applied for API completeness and the
         * gate asserts the invariance rather than trusting the comment. */
        if (ix->has_bias) kp += ix->bias[r];
        s += qp[r] * kp;
    }
    return s;
}

int wubu_sparse_indexer_select(const wubu_sparse_indexer_t *ix,
                               const float *q, const float *keys, int n,
                               int k, int *out) {
    float qp[WUBU_INDEXER_MAX_RANK], val[WUBU_INDEXER_MAX_RANK];
    int m = 0;
    if (!ix_ok(ix) || !q || !keys || !out || n <= 0 || k <= 0 || k > n ||
        k > WUBU_INDEXER_MAX_RANK) return -1;
    project_query(ix, q, qp);
    for (int i = 0; i < n; i++)
        insert_top(k, out, val, &m, i, score_key(ix, qp, keys + (size_t)i * (size_t)ix->dim));
    return 0;
}

int wubu_sparse_indexer_select_tiled(const wubu_sparse_indexer_t *ix,
                                     const float *q, const float *keys, int n,
                                     int k, int tile, int *out) {
    float qp[WUBU_INDEXER_MAX_RANK], val[WUBU_INDEXER_MAX_RANK];
    float tscore[WUBU_INDEXER_DEFAULT_TILE > 512 ? WUBU_INDEXER_DEFAULT_TILE : 512];
    int m = 0;
    if (!ix || !q || !keys || !out || n <= 0 || k <= 0 || k > n ||
        k > WUBU_INDEXER_MAX_RANK) return -1;
    if (tile <= 0) tile = WUBU_INDEXER_DEFAULT_TILE;
    if (tile > (int)(sizeof tscore / sizeof tscore[0])) tile = (int)(sizeof tscore / sizeof tscore[0]);
    project_query(ix, q, qp);
    /* Tiles only bound the scratch buffer; indices still arrive in ascending order, so the
     * insertion sequence -- and therefore the result -- is identical to the untiled path. */
    for (int base = 0; base < n; base += tile) {
        const int cnt = (n - base < tile) ? (n - base) : tile;
        for (int t = 0; t < cnt; t++)
            tscore[t] = score_key(ix, qp, keys + (size_t)(base + t) * (size_t)ix->dim);
        for (int t = 0; t < cnt; t++)
            insert_top(k, out, val, &m, base + t, tscore[t]);
    }
    return 0;
}

int wubu_sparse_indexer_exact(const float *q, const float *keys, int n,
                              int dim, int k, int *out) {
    float val[WUBU_INDEXER_MAX_RANK];
    int m = 0;
    if (!q || !keys || !out || n <= 0 || dim <= 0 || k <= 0 || k > n ||
        k > WUBU_INDEXER_MAX_RANK) return -1;
    for (int i = 0; i < n; i++) {
        const float *key = keys + (size_t)i * (size_t)dim;
        float s = 0.0f;
        for (int j = 0; j < dim; j++) s += q[j] * key[j];
        insert_top(k, out, val, &m, i, s);
    }
    return 0;
}
