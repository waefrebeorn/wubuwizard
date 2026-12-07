/* in2_kv_hier_shadow.c -- G16 shadow wiring: compute KV block tiers live
 * (read-only) so the hierarchy metadata path runs in the real engine
 * without changing attention. Env IN2_KV_HIER=1 enables; solve runs once
 * per process at the first successful forward end. Scores are per-(visit,
 * block) key energy. Budget (tier-0 units) from IN2_KV_HIER_BUDGET,
 * default entries/4. Prints tier histogram; touches no engine state. */
#include "wubu_inkling2_kv.h"
#include "wubu_kv_table.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

void in2_kv_hier_shadow(void)
{
    if (!getenv("IN2_KV_HIER")) return;
    static int done = 0;
    if (done) return;
    done = 1;
    int visit = -1, pos0 = 0;
    in2_kv_t *kv = in2_kv_current(&visit, &pos0);
    if (!kv || !kv->k || kv->q8 || kv->f16) {
        fprintf(stderr, "KVHIER shadow: cache not f32 (q8=%d f16=%d k=%p) -- skipped\n",
                kv ? kv->q8 : -1, kv ? kv->f16 : -1, kv ? (void *) kv->k : NULL);
        return;
    }
    enum { CB = 32 };
    wubu_kv_table_t t;
    if (wubu_kv_table_init(&t, CB) != 0) { fprintf(stderr, "KVHIER shadow: table init failed\n"); return; }
    for (int v = 0; v < kv->n_visit; ++v) {
        const int rows_cap = kv->cap ? kv->cap[v] : kv->n_pos_cap;
        const int filled = kv->n_stored < rows_cap ? kv->n_stored : rows_cap;
        for (int b0 = 0; b0 < filled; b0 += CB) {
            const int bn = filled - b0 < CB ? filled - b0 : CB;
            double e = 0.0;
            for (int p = b0; p < b0 + bn; ++p) {
                const float *row = in2_kv_k(kv, v, p);
                if (!row) continue;
                double s = 0.0;
                for (int d = 0; d < kv->dim; ++d) s += (double) row[d] * row[d];
                e += s;
            }
            wubu_kv_table_add(&t, v, b0 / CB, bn ? e / bn : 0.0);
        }
    }
    double budget = 0.25 * (double) t.n;
    { const char *b = getenv("IN2_KV_HIER_BUDGET"); if (b) budget = atof(b); }
    static const double costs[4] = { 1.0, 0.25, 1.0 / 16.0, 1.0 / 64.0 };
    static const double utils[4] = { 1.0, 0.85, 0.50, 0.20 };
    const int rc = wubu_kv_table_solve(&t, budget, costs, utils);
    if (rc != 0) {
        fprintf(stderr, "KVHIER shadow: solve failed rc=%d (entries=%d)\n", rc, t.n);
    } else {
        int hist[4] = { 0, 0, 0, 0 };
        for (int i = 0; i < t.n; ++i) hist[t.e[i].tier]++;
        fprintf(stderr, "KVHIER shadow: entries=%d budget=%.1f tiers raw=%d q=%d s16=%d s64=%d pos0=%d n_stored=%d\n",
                t.n, budget, hist[0], hist[1], hist[2], hist[3], pos0, kv->n_stored);
    }
    wubu_kv_table_free(&t);
}
