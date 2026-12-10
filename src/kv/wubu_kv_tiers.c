/* wubu_kv_tiers.c -- exact discrete KKT water-filling; see header. */
#include "wubu_kv_tiers.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    double ratio;
    double dcost;
    int idx;
    int new_tier;
    int seq;   /* concatenation order (3->2 upgrades, then 2->1, then 1->0): tie-break */
} upgrade_t;

static int upgrade_cmp(const void *a, const void *b)
{
    const upgrade_t *x = (const upgrade_t *) a, *y = (const upgrade_t *) b;
    if (x->ratio != y->ratio) return x->ratio > y->ratio ? -1 : 1;   /* descending */
    return x->seq - y->seq;                                          /* stable order */
}

int wubu_kv_sched_a_group(int layer, int num_layers)
{
    if (num_layers <= 1 || layer < 0) return 32;
    const double d = (double) layer / (double) (num_layers - 1);
    return (d >= 0.55 && d <= 0.90) ? 16 : 32;
}

int wubu_kv_tiers_solve(const double *scores, int n, double budget,
                        const double costs[4], const double utils[4],
                        int8_t *tiers_out,
                        double *lambda_out, double *cost_out, double *util_out)
{
    if (!scores || !costs || !utils || n < 0) return -1;
    for (int t = 0; t < 3; ++t)
        if (!(costs[t] > costs[t + 1])) return -1;              /* costs strictly decrease */
    for (int t = 0; t < 3; ++t)
        if (!(utils[t] > utils[t + 1])) return -1;              /* utilities strictly decrease */
    const double r32 = (utils[2] - utils[3]) / (costs[2] - costs[3]);
    const double r21 = (utils[1] - utils[2]) / (costs[1] - costs[2]);
    const double r10 = (utils[0] - utils[1]) / (costs[0] - costs[1]);
    if (!(r32 > r21 && r21 > r10 && r10 > 0.0)) return -1;      /* diminishing returns */

    if (lambda_out) *lambda_out = 0.0;
    if (cost_out) *cost_out = 0.0;
    if (util_out) *util_out = 0.0;
    if (n == 0) return 0;

    const double min_cost = (double) n * costs[3];
    const double max_cost = (double) n * costs[0];
    if (budget <= min_cost + 1e-12) {
        double u = 0.0;
        for (int i = 0; i < n; ++i) { if (tiers_out) tiers_out[i] = 3; u += (scores[i] > 0 ? scores[i] : 0.0) * utils[3]; }
        if (lambda_out) *lambda_out = INFINITY;
        if (cost_out) *cost_out = min_cost;
        if (util_out) *util_out = u;
        return 0;
    }
    if (budget >= max_cost - 1e-12) {
        double u = 0.0;
        for (int i = 0; i < n; ++i) { if (tiers_out) tiers_out[i] = 0; u += (scores[i] > 0 ? scores[i] : 0.0) * utils[0]; }
        if (cost_out) *cost_out = max_cost;
        if (util_out) *util_out = u;
        return 0;
    }

    upgrade_t *up = (upgrade_t *) malloc(sizeof(upgrade_t) * (size_t) 3 * (size_t) n);
    int8_t *tiers = (int8_t *) malloc((size_t) n);
    if (!up || !tiers) { free(up); free(tiers); return -2; }
    const double r_step[3] = { r32, r21, r10 };
    const double dc_step[3] = { costs[2] - costs[3], costs[1] - costs[2], costs[0] - costs[1] };
    int seq = 0;
    for (int k = 0; k < 3; ++k)
        for (int i = 0; i < n; ++i) {
            const double s = scores[i] > 0.0 ? scores[i] : 0.0;
            up[seq] = (upgrade_t) { s * r_step[k], dc_step[k], i, 2 - k, seq };
            ++seq;
        }
    qsort(up, (size_t) 3 * (size_t) n, sizeof(upgrade_t), upgrade_cmp);

    for (int i = 0; i < n; ++i) tiers[i] = 3;
    double rem = budget - min_cost;
    double lam = 0.0;
    for (int j = 0; j < 3 * n; ++j) {
        if (up[j].dcost <= rem + 1e-12) {
            tiers[up[j].idx] = (int8_t) up[j].new_tier;
            rem -= up[j].dcost;
            lam = up[j].ratio;              /* last accepted upgrade sets the water level */
        } else if (lam == 0.0) {
            lam = up[j].ratio;              /* first rejection bounds lambda* from below */
        }
    }
    double cost = 0.0, util = 0.0;
    for (int i = 0; i < n; ++i) {
        const double s = scores[i] > 0.0 ? scores[i] : 0.0;
        cost += costs[tiers[i]];
        util += s * utils[tiers[i]];
        if (tiers_out) tiers_out[i] = tiers[i];
    }
    if (lambda_out) *lambda_out = lam;
    if (cost_out) *cost_out = cost;
    if (util_out) *util_out = util;
    free(up);
    free(tiers);
    return 0;
}
