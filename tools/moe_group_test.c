/* Gate for wubu_moe_group_pairs: brute-force the grouping by expert on random routing and compare exactly. */
#include <stdio.h>
#include <stdlib.h>
#include "wubu_moe_group.h"

static unsigned rs = 987654321u;
static unsigned rnd(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }

int main(void)
{
    int fails = 0, cases = 0;
    for (int trial = 0; trial < 200; ++trial) {
        const int n_tok = 1 + (int) (rnd() % 40);
        const int topk  = 1 + (int) (rnd() % 8);
        const int ne    = 1 + (int) (rnd() % 64);
        int *picks = malloc(sizeof(int) * (size_t) n_tok * (size_t) topk);
        for (int i = 0; i < n_tok * topk; ++i)
            picks[i] = (rnd() % 23 == 0) ? -1 : (int) (rnd() % (unsigned) ne);
        int *count = calloc((size_t) ne, sizeof(int));
        int *offset = calloc((size_t) ne + 1, sizeof(int));
        int *order = calloc((size_t) n_tok * (size_t) topk, sizeof(int));
        int *pair = calloc((size_t) n_tok * (size_t) topk, sizeof(int));
        const int got = wubu_moe_group_pairs(n_tok, topk, picks, ne, count, offset, order, pair);
        ++cases;
        if (got < 0) { printf("FAIL trial %d: returned %d\n", trial, got); ++fails; goto next; }
        /* brute force: expert e must own exactly its picks, in prompt order */
        int expect_total = 0;
        for (int e = 0; e < ne; ++e) {
            int n = 0;
            for (int i = 0; i < n_tok * topk; ++i) if (picks[i] == e) ++n;
            expect_total += n;
            if (count[e] != n) { printf("FAIL trial %d expert %d count %d != %d\n", trial, e, count[e], n); ++fails; goto next; }
            /* and the slots must be exactly those pairs, in ascending order (stable) */
            int k = 0;
            for (int i = 0; i < n_tok * topk; ++i) if (picks[i] == e) {
                const int slot = offset[e] + k;
                if (order[slot] != i || pair[slot] != i / topk) {
                    printf("FAIL trial %d expert %d slot %d order %d/%d pair %d/%d\n", trial, e, slot, order[slot], i, pair[slot], i / topk);
                    ++fails; goto next;
                }
                ++k;
            }
        }
        if (got != expect_total) { printf("FAIL trial %d total %d != %d\n", trial, got, expect_total); ++fails; }
        if (offset[ne] != expect_total) { printf("FAIL trial %d offset[ne] %d != %d\n", trial, offset[ne], expect_total); ++fails; }
    next:
        free(picks); free(count); free(offset); free(order); free(pair);
    }
    printf("MOE GROUP GATE %s (%d/%d)\n", fails ? "FAILED" : "PASSED", fails, cases);
    return fails ? 1 : 0;
}
