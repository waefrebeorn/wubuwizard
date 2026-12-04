/* wubu_topk.c -- exact top-k over scores, with a defined answer for ties.
 *
 * WHY: Qwen4-35B-A3B's 10 full-attention layers select `indexer.top_k = 2048` entries out of a pool compressed 4:1
 * (`attention.compress_ratios` = 4 on exactly those layers), and DeepSeek-V4 documents the same construction (CSA,
 * `compress_rate_csa` default 4, Lightning Indexer gathering the top `index_topk` blocks). At 1M context the pool is
 * 250k entries, so this runs per query, per layer, every token -- the selection has to be exact AND predictable.
 *
 * TIES: equal scores are broken by LOWER index. Without a stated rule, two runs with the same input can select
 * different blocks, which makes parity testing impossible and turns a numerical difference into an unreproducible one.
 *
 * ALGORITHM: a min-heap of size k, so O(n log k) time and O(k) memory regardless of context length. A full sort would be
 * O(n log n) and needs an n-element index array -- at 250k entries per query that is the difference between fitting in
 * cache and not.
 *
 * GATE: `make topk_test` compares this against a brute-force selection under the same comparator, including inputs built
 * from a tiny value set so ties are dense and a wrong tie-break cannot hide.
 */
#include "wubu_topk.h"

#include <stdlib.h>
#include <string.h>

/* "better" is defined once, so the heap and the brute force cannot disagree about it. */
static int tk_better(float va, int ia, float vb, int ib)
{
    if (va > vb) return 1;
    if (va < vb) return 0;
    return ia < ib;
}

static void tk_heap_up(int *hi, float *hv, int i, const float *sc)
{
    while (i > 0) {
        const int p = (i - 1) / 2;
        /* the heap is a MIN-heap by "better": the root is the WORST of the kept k */
        if (tk_better(hv[p], hi[p], hv[i], hi[i])) {
            float tv = hv[p]; hv[p] = hv[i]; hv[i] = tv;
            int ti = hi[p]; hi[p] = hi[i]; hi[i] = ti;
            i = p;
        } else break;
    }
    (void) sc;
}

static void tk_heap_down(int *hi, float *hv, int n, int i)
{
    for (;;) {
        const int l = 2 * i + 1, r = l + 1;
        int worst = i;
        if (l < n && tk_better(hv[worst], hi[worst], hv[l], hi[l])) worst = l;
        if (r < n && tk_better(hv[worst], hi[worst], hv[r], hi[r])) worst = r;
        if (worst == i) return;
        float tv = hv[worst]; hv[worst] = hv[i]; hv[i] = tv;
        int ti = hi[worst]; hi[worst] = hi[i]; hi[i] = ti;
        i = worst;
    }
}

int wubu_topk(const float *scores, int n, int k, int *out_idx, float *out_val)
{
    if (!scores || !out_idx || n <= 0 || k <= 0) return 0;
    if (k > n) k = n;

    int *hi = (int *) malloc((size_t) k * sizeof(int));
    float *hv = (float *) malloc((size_t) k * sizeof(float));
    if (!hi || !hv) { free(hi); free(hv); return 0; }

    int filled = 0;
    for (int i = 0; i < n; ++i) {
        const float v = scores[i];
        if (filled < k) {
            hi[filled] = i; hv[filled] = v; ++filled;
            tk_heap_up(hi, hv, filled - 1, scores);
        } else if (tk_better(v, i, hv[0], hi[0])) {
            hi[0] = i; hv[0] = v;
            tk_heap_down(hi, hv, k, 0);
        }
    }

    /* drain the heap into descending order */
    for (int end = filled - 1; end > 0; --end) {
        float tv = hv[0]; hv[0] = hv[end]; hv[end] = tv;
        int ti = hi[0]; hi[0] = hi[end]; hi[end] = ti;
        tk_heap_down(hi, hv, end, 0);
    }
    for (int i = 0; i < filled; ++i) { out_idx[i] = hi[i]; if (out_val) out_val[i] = hv[i]; }
    free(hi); free(hv);
    return filled;
}

/* brute force: same comparator, plainly written. This is the oracle. */
int wubu_topk_ref(const float *scores, int n, int k, int *out_idx, float *out_val)
{
    if (!scores || !out_idx || n <= 0 || k <= 0) return 0;
    if (k > n) k = n;
    char *used = (char *) calloc((size_t) n, 1);
    if (!used) return 0;
    for (int slot = 0; slot < k; ++slot) {
        int best = -1;
        for (int i = 0; i < n; ++i) {
            if (used[i]) continue;
            if (best < 0 || tk_better(scores[i], i, scores[best], best)) best = i;
        }
        used[best] = 1;
        out_idx[slot] = best;
        if (out_val) out_val[slot] = scores[best];
    }
    free(used);
    return k;
}
