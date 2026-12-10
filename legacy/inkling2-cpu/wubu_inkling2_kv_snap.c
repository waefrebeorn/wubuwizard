/*
 * wubu_inkling2_kv_snap.c -- speculative-verify snapshot over in2_kv_t + conv-history
 * save/restore. Split from src/wubu_inkling2_kv.c along the snap seam (the conv history
 * rides the ksnap/vsnap scratch here; restore = row bytes back, conv_restore, rewind).
 * Public contract: include/wubu_inkling2_kv_snap.h. Gate: tools/test_kv_snap.c.
 *
 * C11 only, no allocation on the read path, no global state.
 */
#include "wubu_inkling2_kv.h"
#include "wubu_inkling2_kv_snap.h"
#include "wubu_inkling2_kv_internal.h"

#include <stdlib.h>
#include <string.h>

/* A sliding ring slot is only valid while it still holds the position asked for; once the window has moved
 * past it the slot belongs to a newer key. Callers use this to fall back instead of attending to stale rows. */
int in2_kv_conv_save(in2_kv_t *kv)
{
    if (!kv || !kv->ksnap || !kv->vsnap || !kv->kraw || !kv->vraw) return -1;
    /* Every stream's history, not just stream 0's: a snapshot that covered one stream would restore a second stream's
     * conv rows from the first stream's past. */
    const size_t n = (size_t)kv->n_stream * (size_t)kv->n_visit * 3u * (size_t)kv->dim;
    memcpy(kv->ksnap, kv->kraw, n * sizeof(float));
    memcpy(kv->vsnap, kv->vraw, n * sizeof(float));
    return 0;
}

void in2_kv_conv_restore(in2_kv_t *kv)
{
    if (!kv || !kv->ksnap || !kv->vsnap || !kv->kraw || !kv->vraw) return;
    const size_t n = (size_t)kv->n_stream * (size_t)kv->n_visit * 3u * (size_t)kv->dim;
    memcpy(kv->kraw, kv->ksnap, n * sizeof(float));
    memcpy(kv->vraw, kv->vsnap, n * sizeof(float));
}

/* --- Speculative-verify snapshot: rows touched by positions [pos0, pos0+T) + conv history + scalars.
 * One outstanding snapshot per kv (conv history rides the existing ksnap/vsnap scratch). Restore =
 * row bytes back, conv_restore, then rewind(pos0) (tags/scalars/kitag), in that order. Slot-based:
 * copies are by ring slot, so a speculative position that wrapped onto a committed slot restores the
 * committed row bytes exactly; rewind then only invalidates tags matching rewound positions. */
/* struct in2_kv_snap lives in wubu_inkling2_kv_snap.h (callers allocate it) */

static size_t in2_kv_snap_rowbytes(const in2_kv_t *kv) {
    if (kv->q8) return (size_t) kv->rowq;
    if (kv->f16) return (size_t) kv->dim * sizeof(unsigned short);
    return (size_t) kv->dim * sizeof(float);
}

int in2_kv_snap_save(in2_kv_t *kv, int pos0, int T, in2_kv_snap_t *out) {
    if (!kv || !out || pos0 < 0 || T <= 0) return -1;
    memset(out, 0, sizeof *out);
    out->pos0 = pos0; out->T = T;
    out->n_stored = kv->n_stored; out->n_pos_hi = kv->n_pos_hi;
    out->row_bytes = in2_kv_snap_rowbytes(kv);
    out->has_tags = (kv->kpostag != NULL);
    out->has_norms = (kv->kn != NULL);
    const size_t rec = 2 * out->row_bytes + (out->has_tags ? 2 * sizeof(int) : 0)
                     + (out->has_norms ? 2 * sizeof(float) : 0);
    out->rows_bytes = (size_t) kv->n_visit * (size_t) T * rec;
    out->rows = malloc(out->rows_bytes ? out->rows_bytes : 1);
    if (!out->rows) return -1;
    if (in2_kv_conv_save(kv) != 0) { free(out->rows); out->rows = NULL; return -1; }
    unsigned char *dst = (unsigned char *) out->rows;
    for (int v = 0; v < kv->n_visit; ++v) {
        for (int t = 0; t < T; ++t) {
            const size_t el = in2_kv_off(kv, v) + (size_t) in2_kv_row_slot(kv, v, pos0 + t);
            if (el >= kv->n_row_total) { dst += rec; continue; }
            unsigned char *r = dst; dst += rec;
            if (kv->q8) {
                memcpy(r, kv->kq + el * kv->rowq, kv->rowq);
                memcpy(r + kv->rowq, kv->vq + el * kv->rowq, kv->rowq);
                r += 2 * kv->rowq;
            } else if (kv->f16) {
                memcpy(r, kv->k16 + el * (size_t) kv->dim, out->row_bytes);
                memcpy(r + out->row_bytes, kv->v16 + el * (size_t) kv->dim, out->row_bytes);
                r += 2 * out->row_bytes;
            } else {
                memcpy(r, kv->k + el * (size_t) kv->dim, out->row_bytes);
                memcpy(r + out->row_bytes, kv->v + el * (size_t) kv->dim, out->row_bytes);
                r += 2 * out->row_bytes;
            }
            if (out->has_tags) {
                const int kt = kv->kpostag ? kv->kpostag[el] : 0;
                const int vt = kv->vpostag ? kv->vpostag[el] : 0;
                memcpy(r, &kt, sizeof(int)); memcpy(r + sizeof(int), &vt, sizeof(int));
                r += 2 * sizeof(int);
            }
            if (out->has_norms) {
                const float kn = kv->kn[el], vn = kv->vn[el];
                memcpy(r, &kn, sizeof(float)); memcpy(r + sizeof(float), &vn, sizeof(float));
                r += 2 * sizeof(float);
            }
        }
    }
    return 0;
}

void in2_kv_snap_restore(in2_kv_t *kv, in2_kv_snap_t *s) {
    if (!kv || !s || !s->rows) return;
    const unsigned char *src = (const unsigned char *) s->rows;
    const size_t rec = 2 * s->row_bytes + (s->has_tags ? 2 * sizeof(int) : 0)
                     + (s->has_norms ? 2 * sizeof(float) : 0);
    for (int v = 0; v < kv->n_visit; ++v) {
        for (int t = 0; t < s->T; ++t) {
            const size_t el = in2_kv_off(kv, v) + (size_t) in2_kv_row_slot(kv, v, s->pos0 + t);
            const unsigned char *r = src; src += rec;
            if (el >= kv->n_row_total) continue;
            if (kv->q8) {
                memcpy(kv->kq + el * kv->rowq, r, kv->rowq);
                memcpy(kv->vq + el * kv->rowq, r + kv->rowq, kv->rowq);
                r += 2 * kv->rowq;
            } else if (kv->f16) {
                memcpy(kv->k16 + el * (size_t) kv->dim, r, s->row_bytes);
                memcpy(kv->v16 + el * (size_t) kv->dim, r + s->row_bytes, s->row_bytes);
                r += 2 * s->row_bytes;
            } else {
                memcpy(kv->k + el * (size_t) kv->dim, r, s->row_bytes);
                memcpy(kv->v + el * (size_t) kv->dim, r + s->row_bytes, s->row_bytes);
                r += 2 * s->row_bytes;
            }
            if (s->has_tags) {
                int kt, vt;
                memcpy(&kt, r, sizeof(int)); memcpy(&vt, r + sizeof(int), sizeof(int));
                if (kv->kpostag) kv->kpostag[el] = kt;
                if (kv->vpostag) kv->vpostag[el] = vt;
                r += 2 * sizeof(int);
            }
            if (s->has_norms) {
                float kn, vn;
                memcpy(&kn, r, sizeof(float)); memcpy(&vn, r + sizeof(float), sizeof(float));
                kv->kn[el] = kn; kv->vn[el] = vn;
                r += 2 * sizeof(float);
            }
        }
    }
    in2_kv_conv_restore(kv);
    in2_kv_rewind(kv, s->pos0);
}

void in2_kv_snap_free(in2_kv_snap_t *s) {
    if (!s) return;
    free(s->rows);
    s->rows = NULL;
}
