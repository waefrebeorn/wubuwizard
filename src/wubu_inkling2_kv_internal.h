/* wubu_inkling2_kv_internal.h -- helpers shared between wubu_inkling2_kv.c and the
 * snap leaf (wubu_inkling2_kv_snap.c). Definitions stay in wubu_inkling2_kv.c. */
#ifndef WUBU_INKLING2_KV_INTERNAL_H
#define WUBU_INKLING2_KV_INTERNAL_H

#include "wubu_inkling2_kv.h"

size_t in2_kv_off(const in2_kv_t *kv, int visit);
int in2_kv_row_slot(const in2_kv_t *kv, int visit, int pos);

#endif /* WUBU_INKLING2_KV_INTERNAL_H */
