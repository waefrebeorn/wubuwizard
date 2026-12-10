/* wubu_inkling2_kv_hier.h -- G16 shadow wiring over in2_kv_t (definitions in
 * src/in2_kv_hier_shadow.c). Replaces the inline extern decls that were
 * copy-pasted at each call site (in2_sliding, wubu_inkling2_fullseq, model). */
#ifndef WUBU_INKLING2_KV_HIER_H
#define WUBU_INKLING2_KV_HIER_H

#include "wubu_inkling2_kv.h"   /* in2_kv_t (set_query's caller-side context) */

/* Hand the shadow this visit's last-token query (per-token buffer, copied inside). */
void in2_kv_hier_set_query(const float *q, int qdim, int hd, int nh, int visit);
/* Run the read-only tier solve; env-gated inside (no-op unless enabled). */
void in2_kv_hier_shadow(void);

#endif /* WUBU_INKLING2_KV_HIER_H */
