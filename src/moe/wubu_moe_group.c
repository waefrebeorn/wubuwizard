#include "wubu_moe_group.h"

int wubu_moe_group_pairs(int n_tok, int topk, const int *picks, int n_experts,
                         int *count, int *offset, int *order, int *pair)
{
    if (n_tok <= 0 || topk <= 0 || n_experts <= 0) return -1;
    if (!picks || !count || !offset || !order || !pair) return -1;

    for (int e = 0; e < n_experts; ++e) count[e] = 0;

    /* count, skipping the -1 "no expert" slots the router can produce */
    for (int i = 0; i < n_tok * topk; ++i) {
        const int e = picks[i];
        if (e < 0) continue;
        if (e >= n_experts) return -1;         /* an expert id outside the layer is a caller bug, not a clamp */
        ++count[e];
    }

    /* exclusive prefix sum: expert e owns [offset[e], offset[e+1]) */
    int run = 0;
    for (int e = 0; e < n_experts; ++e) { offset[e] = run; run += count[e]; }
    offset[n_experts] = run;

    /* stable placement: walk the pairs in prompt order and take the next slot of each expert's bucket */
    int *cursor = count;                        /* reuse count as the per-expert write cursor, restored below */
    for (int e = 0; e < n_experts; ++e) cursor[e] = offset[e];
    for (int i = 0; i < n_tok * topk; ++i) {
        const int e = picks[i];
        if (e < 0) continue;
        const int slot = cursor[e]++;
        order[slot] = i;
        pair[slot] = i / topk;
    }
    /* cursor[e] now equals offset[e+1]; restore the counts the caller was promised */
    for (int e = 0; e < n_experts; ++e) count[e] = offset[e + 1] - offset[e];
    return run;
}
