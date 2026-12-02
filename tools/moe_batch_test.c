/* tools/moe_batch_test.c -- exact-partition test for the expert-major batching bookkeeping.
 *
 * A batching bug here does not crash: a dropped pair loses one expert's contribution, a duplicated pair counts it twice,
 * and both still produce finite logits that look almost right. So the test checks the PARTITION exactly -- every
 * (token, slot) pair present exactly once, in the right slot's list, in token order -- and then checks that
 * gather+scatter through the plan reproduces the same output as a straight per-token loop.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "wubu_moe_batch.h"

static unsigned rng = 12345u;
static int rnd(int n) { rng = rng * 1103515245u + 12345u; return (int) ((rng >> 16) % (unsigned) n); }

int main(void)
{
    int fails = 0;
    const int D = 96;

    for (int trial = 0; trial < 200; ++trial) {
        const int nt = 1 + rnd(16), topk = 1 + rnd(8);
        const int *idx = (const int *) malloc(sizeof(int) * (size_t) nt * (size_t) topk);
        int *idxm = (int *) idx;
        for (int t = 0; t < nt; ++t)
            for (int k = 0; k < topk; ++k) idxm[t * topk + k] = rnd(256);

        int *pairs = (int *) malloc(sizeof(int) * (size_t) nt * (size_t) topk);
        int off[65];
        if (wubu_moe_batch_plan(idx, nt, topk, pairs, off) != 0) { printf("FAIL plan rc trial=%d\n", trial); ++fails; free((void *) idx); free(pairs); continue; }

        /* 1. exact partition: every slot holds exactly nt tokens, and every (t,k) is present once in slot k, in order. */
        int ok = 1;
        for (int k = 0; k < topk; ++k) {
            if (off[k + 1] - off[k] != nt) { ok = 0; break; }
            for (int j = 0; j < nt; ++j)
                if (pairs[off[k] + j] != j) { ok = 0; break; }   /* slot-major, token order */
            if (!ok) break;
        }
        if (off[0] != 0 || off[topk] != nt * topk) ok = 0;
        if (!ok) { printf("FAIL partition nt=%d topk=%d trial=%d\n", nt, topk, trial); ++fails; }

        /* 2. gather+scatter through the plan must equal a straight per-token accumulation. */
        float *x = (float *) malloc(sizeof(float) * (size_t) nt * (size_t) D);
        float *w = (float *) malloc(sizeof(float) * (size_t) nt);
        float *dsc = (float *) malloc(sizeof(float) * (size_t) nt);
        float *expert = (float *) malloc(sizeof(float) * (size_t) nt * (size_t) D * (size_t) topk);
        for (int i = 0; i < nt * D; ++i) x[i] = (float) (rnd(1000) - 500) / 97.0f;
        for (int t = 0; t < nt; ++t) { w[t] = 0.5f + 0.01f * (float) rnd(100); dsc[t] = 0.9f + 0.002f * (float) rnd(50); }
        /* expert[t][k][:] is what the batched kernel would return for (token t, slot k) */
        for (int i = 0; i < nt * D * topk; ++i) expert[i] = (float) (rnd(2000) - 1000) / 61.0f;

        float *want = (float *) calloc((size_t) nt * (size_t) D, sizeof(float));
        float *got = (float *) calloc((size_t) nt * (size_t) D, sizeof(float));

        for (int k = 0; k < topk; ++k) {
            for (int t = 0; t < nt; ++t) {
                const float s = w[t] * dsc[t];
                for (int i = 0; i < D; ++i) want[(size_t) t * D + i] += s * expert[((size_t) t * topk + k) * D + i];
            }
        }

        float *gath = (float *) malloc(sizeof(float) * (size_t) nt * (size_t) D);
        float *res = (float *) malloc(sizeof(float) * (size_t) nt * (size_t) D);
        for (int k = 0; k < topk; ++k) {
            const int cnt = off[k + 1] - off[k];
            if (wubu_moe_batch_gather(x, D, pairs, off[k], cnt, gath) != cnt) { ok = 0; break; }
            /* stand in for the kernel: result row j belongs to token pairs[off[k]+j] */
            for (int j = 0; j < cnt; ++j) {
                const int t = pairs[off[k] + j];
                memcpy(res + (size_t) j * D, expert + ((size_t) t * topk + k) * D, sizeof(float) * (size_t) D);
            }
            if (wubu_moe_batch_scatter(got, D, pairs, off[k], cnt, res, w, dsc) != 0) { ok = 0; break; }
        }
        double worst = 0;
        for (int i = 0; i < nt * D; ++i) {
            const double dd = fabs((double) want[i] - (double) got[i]);
            if (dd > worst) worst = dd;
        }
        if (worst > 1e-4) { printf("FAIL equivalence nt=%d topk=%d worst=%.3e\n", nt, topk, worst); ++fails; }

        free((void *) idx); free(pairs); free(x); free(w); free(dsc); free(expert);
        free(want); free(got); free(gath); free(res);
    }

    /* Expert-keyed plan: the unit a batched kernel call can actually use. Every (t,k) must land in the bucket of its OWN
     * expert, exactly once, and a bucket's tokens must all have selected that expert at some slot. */
    for (int trial = 0; trial < 200; ++trial) {
        const int nt = 1 + rnd(16), topk = 1 + rnd(8), ne = 1 + rnd(64);
        int *idx = (int *) malloc(sizeof(int) * (size_t) nt * (size_t) topk);
        for (int t = 0; t < nt; ++t)
            for (int k = 0; k < topk; ++k) idx[t * topk + k] = rnd(ne);
        int *pairs = (int *) malloc(sizeof(int) * (size_t) nt * (size_t) topk);
        int *cursor = (int *) malloc(sizeof(int) * (size_t) ne);
        int *off = (int *) calloc((size_t) ne + 1, sizeof(int));
        int ok = 1;
        if (wubu_moe_batch_plan_by_expert(idx, nt, topk, ne, pairs, off, cursor) != 0) ok = 0;
        if (ok) {
            if (off[ne] != nt * topk) ok = 0;
            for (int e = 0; e < ne && ok; ++e) {
                for (int j = off[e]; j < off[e + 1]; ++j) {
                    const int t = pairs[j];
                    int found = 0;
                    for (int k = 0; k < topk; ++k) if (idx[t * topk + k] == e) found = 1;
                    if (!found) { ok = 0; break; }              /* token in a bucket it never chose */
                }
            }
            /* exact multiplicity: for every (token, expert), the number of times it appears in that expert's bucket must
             * equal the number of slots that chose it. A total-count check alone would pass on a dropped pair plus a
             * duplicated pair -- the precise failure mode this module exists to catch. */
            for (int t = 0; t < nt && ok; ++t) {
                for (int e = 0; e < ne && ok; ++e) {
                    int want = 0;
                    for (int k = 0; k < topk; ++k) if (idx[t * topk + k] == e) ++want;
                    int got = 0;
                    for (int j = off[e]; j < off[e + 1]; ++j) if (pairs[j] == t) ++got;
                    if (got != want) { ok = 0; printf("FAIL multiplicity t=%d e=%d want=%d got=%d\n", t, e, want, got); }
                }
            }
        }
        if (!ok) { printf("FAIL expert plan nt=%d topk=%d ne=%d\n", nt, topk, ne); ++fails; }
        free(idx); free(pairs); free(cursor); free(off);
    }

    printf(fails ? "MOE_BATCH FAIL (%d)\n" : "MOE_BATCH OK (200 trials each: slot partition, expert bucketing, gather/scatter equivalence)\n", fails);
    return fails ? 1 : 0;
}
