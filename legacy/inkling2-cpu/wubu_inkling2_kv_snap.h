/* wubu_inkling2_kv_snap.h -- speculative-verify snapshot over in2_kv_t (split from
 * wubu_inkling2_kv.h: only wubu_inkling2_kv.c and tools/test_kv_snap.c use it). */
#ifndef WUBU_INKLING2_KV_SNAP_H
#define WUBU_INKLING2_KV_SNAP_H

#include "wubu_inkling2_kv.h"

/* Snapshot over positions [pos0, pos0+T): row bytes (active tier) + tags + norms +
 * conv history, restored with rewind(pos0). One outstanding snapshot per kv. */
typedef struct in2_kv_snap {
    void *rows; size_t rows_bytes;
    int pos0, T, n_stored, n_pos_hi;
    size_t row_bytes;   /* per-tier row size */
    int has_tags, has_norms;
} in2_kv_snap_t;
int  in2_kv_snap_save(in2_kv_t *kv, int pos0, int T, in2_kv_snap_t *out);
void in2_kv_snap_restore(in2_kv_t *kv, in2_kv_snap_t *s);
void in2_kv_snap_free(in2_kv_snap_t *s);

#endif /* WUBU_INKLING2_KV_SNAP_H */
