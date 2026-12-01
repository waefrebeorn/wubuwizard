#ifndef WUBU_SPARSE_INDEXER_H
#define WUBU_SPARSE_INDEXER_H

/*
 * wubu_sparse_indexer.h -- EG-44: trained-sparse-attention indexer policy
 * (NVIDIA sparse-attention lineage). A low-rank projection scores keys before
 * exact attention; the gate measures top-k recall against the exact selector
 * so no speed claim is made without an accuracy check. Pure C11.
 *
 * EG-44 asked for three things and this header owns all three:
 *
 *   the projection  wubu_sparse_indexer_set_proj(): a *trained* rank x dim
 *                   matrix (plus optional bias) instead of the identity
 *                   default, so rank < dim is a real approximation whose
 *                   recall has to be measured rather than assumed.
 *   the selection   wubu_sparse_indexer_select(): exact top-k, descending,
 *                   no duplicate indices, ties broken toward the lower index
 *                   so the result is deterministic across runs and builds.
 *   the tile        wubu_sparse_indexer_select_tiled(): score and select in
 *                   tiles of ~200 keys with a bounded scratch buffer, which
 *                   is the shape the hardware indexer uses. It returns the
 *                   same indices as the untiled path -- the gate checks
 *                   equality, not just overlap.
 */

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_INDEXER_MAX_RANK 64
#define WUBU_INDEXER_MAX_DIM 256   /* head dim 128/256 in EG-44; rank and dim are separate bounds */
#define WUBU_INDEXER_DEFAULT_TILE 200

typedef struct {
    int rank;
    int dim;
    float proj[WUBU_INDEXER_MAX_RANK * WUBU_INDEXER_MAX_DIM];
    float bias[WUBU_INDEXER_MAX_RANK];
    int has_bias;
} wubu_sparse_indexer_t;

/* Deterministic projection over the first `rank` channels (identity), bias 0.
 * rank <= dim <= WUBU_INDEXER_MAX_DIM, rank <= WUBU_INDEXER_MAX_RANK. The two bounds are
 * separate: EG-44 scores a 128- or 256-wide head with far fewer rank channels. */
int wubu_sparse_indexer_init(wubu_sparse_indexer_t *ix, int dim, int rank,
                             unsigned seed);

/* Install a trained projection: rank*dim floats, row-major, row r scoring
 * channel set r. Replaces the identity default, which is what makes the
 * indexer an approximation of the exact selector rather than a truncation. */
int wubu_sparse_indexer_set_proj(wubu_sparse_indexer_t *ix, const float *proj);

/* Optional per-rank bias (rank floats), or NULL to clear it. */
int wubu_sparse_indexer_set_bias(wubu_sparse_indexer_t *ix, const float *bias);

/* Select k key indices by projected dot product. `out` receives k indices in
 * descending score order, no repeats. Returns 0 or -1. */
int wubu_sparse_indexer_select(const wubu_sparse_indexer_t *ix,
                               const float *q, const float *keys, int n,
                               int k, int *out);

/* Same contract, computed in tiles of `tile` keys (<= 0 means
 * WUBU_INDEXER_DEFAULT_TILE) with a bounded scratch buffer. Identical output
 * to wubu_sparse_indexer_select. */
int wubu_sparse_indexer_select_tiled(const wubu_sparse_indexer_t *ix,
                                     const float *q, const float *keys, int n,
                                     int k, int tile, int *out);

/* Exact top-k selector used by the accuracy gate. */
int wubu_sparse_indexer_exact(const float *q, const float *keys, int n,
                              int dim, int k, int *out);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_SPARSE_INDEXER_H */
