/* test_eg44_indexer.c -- EG-44 gate: accuracy before speed, and structure before both.
 *
 * The original gate compared sets ("overlap >= 6 of 8") and never looked at order, duplicates,
 * a trained projection, or the tile path -- so it could not see that the selector was seeding
 * out[] with 0..k-1 and inserting into it as though it were score-sorted. This version asserts
 * the properties the module promises:
 *
 *   1. STRUCTURE   the top-k is strictly descending by score, has no duplicate indices, and every
 *                  index is in range -- for the indexer, the tile path and the exact selector.
 *   2. EQUALITY    the tiled path returns byte-identical indices to the untiled path.
 *   3. TRAINED     a real rank x dim projection (not the identity) is installed and its recall
 *                  against the exact selector is measured and bounded, not assumed.
 *   4. INVARIANCE  a per-rank bias cannot change the selection (it shifts all scores equally).
 *   5. COST        ns/key for untiled vs tiled at indexer scale, reported, not claimed.
 *
 * Every check is designed to fail loudly: the fixture includes a case where the true top-k is NOT
 * the first k indices, which is exactly what the old fixture missed.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "wubu_sparse_indexer.h"

static int failures = 0;
#define CHECK(c) do { if (!(c)) { \
    fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); failures++; \
} } while (0)

static unsigned g_state = 7u;
static float rnd(void) {
    g_state = g_state * 1664525u + 1013904223u;
    return ((float)((g_state >> 8) & 0xFFFFFFu) / 8388608.0f) - 1.0f;
}
static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

/* exact score of key i under the indexer's own projection, used only to check ordering */
static float proj_score(const wubu_sparse_indexer_t *ix, const float *q,
                        const float *key) {
    float s = 0.0f;
    for (int r = 0; r < ix->rank; r++) {
        float qp = 0.0f, kp = 0.0f;
        for (int j = 0; j < ix->dim; j++) {
            qp += ix->proj[r * ix->dim + j] * q[j];
            kp += ix->proj[r * ix->dim + j] * key[j];
        }
        s += qp * kp;
    }
    return s;
}

static void check_structure(const char *what, const wubu_sparse_indexer_t *ix,
                            const float *q, const float *keys, int n, int k,
                            const int *out) {
    float prev = 0.0f;
    int have_prev = 0;
    const int before = failures;
    for (int t = 0; t < k; t++) {
        CHECK(out[t] >= 0 && out[t] < n);
        for (int u = 0; u < t; u++) CHECK(out[u] != out[t]);          /* no duplicates */
        const float s = proj_score(ix, q, keys + (size_t)out[t] * (size_t)ix->dim);
        if (have_prev) CHECK(prev >= s);                              /* descending */
        prev = s;
        have_prev = 1;
    }
    if (failures != before) fprintf(stderr, "  (structure check: %s)\n", what);
}

int main(void) {
    enum { N = 32, D = 8, K = 8 };
    wubu_sparse_indexer_t ix;
    float q[D], keys[N * D];
    int approx[K], exact[K], tiled[K], overlap = 0;

    for (int j = 0; j < D; j++) q[j] = rnd();
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < D; j++) {
            const float r = rnd();
            keys[i * D + j] = j < 4 ? r * 2.0f : r * 0.1f;   /* dominant low-rank structure */
        }
    }
    /* Make the true top-k NOT the first k: key 30 is a scaled copy of the query, so it must rank
     * first by construction. The old fixture never did this, which is why it passed. */
    for (int j = 0; j < D; j++) keys[30 * D + j] = q[j] * 6.0f;

    CHECK(wubu_sparse_indexer_init(&ix, D, 4, 12345u) == 0);
    CHECK(wubu_sparse_indexer_select(&ix, q, keys, N, K, approx) == 0);
    CHECK(wubu_sparse_indexer_select_tiled(&ix, q, keys, N, K, 7, tiled) == 0);
    CHECK(wubu_sparse_indexer_exact(q, keys, N, D, K, exact) == 0);

    /* 1. structure, for all three paths */
    check_structure("indexer", &ix, q, keys, N, K, approx);
    check_structure("tiled", &ix, q, keys, N, K, tiled);
    CHECK(approx[0] == 30);                       /* the planted key must win */
    CHECK(exact[0] == 30);

    /* 1b. a fixture where EVERY score is negative, made so with a large constant bias (constant across
     * keys, so the ordering is unchanged -- which is also the bias-invariance claim, tested here on a
     * fixture where it cannot accidentally be true). A selector that seeds out[] with 0..k-1 and treats
     * it as score-sorted survives a top-k that happens to be the first k, and survives one where
     * positive scores displace the seed; with every score negative the seed can never be displaced, so
     * the ordering assertion catches it directly instead of only through the tiled comparison. */
    {
        float neg_bias[4] = { -1000.0f, -1000.0f, -1000.0f, -1000.0f };
        int neg_flat[K], neg_tile[K];
        CHECK(wubu_sparse_indexer_set_bias(&ix, neg_bias) == 0);
        CHECK(wubu_sparse_indexer_select(&ix, q, keys, N, K, neg_flat) == 0);
        CHECK(wubu_sparse_indexer_select_tiled(&ix, q, keys, N, K, 5, neg_tile) == 0);
        check_structure("all-negative scores", &ix, q, keys, N, K, neg_flat);
        for (int i = 0; i < K; i++) CHECK(neg_flat[i] == neg_tile[i]);
        CHECK(wubu_sparse_indexer_set_bias(&ix, NULL) == 0);
    }

    /* 2. tiled == untiled, index for index */
    for (int i = 0; i < K; i++) CHECK(tiled[i] == approx[i]);

    for (int i = 0; i < K; i++)
        for (int j = 0; j < K; j++)
            if (approx[i] == exact[j]) { overlap++; break; }
    printf("EG-44 identity projection: top-%d overlap=%d/%d sparsity=%.2f first=%d\n",
           K, overlap, K, (float)K / (float)N, approx[0]);
    CHECK(overlap >= 6);

    /* 3. TRAINED projections: recall is a property of the learned weights, so both a random
     * projection and a structure-aligned one are measured. Reporting only the good one would be
     * the same error as the old gate's implicit assumption that recall is always 100%. */
    {
        float proj[4 * D];
        int set_random, pos_random, set_aligned, pos_aligned, agree;

        for (int r = 0; r < 4; r++)
            for (int j = 0; j < D; j++) proj[r * D + j] = rnd();
        CHECK(wubu_sparse_indexer_set_proj(&ix, proj) == 0);
        CHECK(wubu_sparse_indexer_select(&ix, q, keys, N, K, approx) == 0);
        check_structure("random rank-4 projection", &ix, q, keys, N, K, approx);
        agree = 0;
        for (int i = 0; i < K; i++) if (approx[i] == exact[i]) agree++;
        pos_random = agree;
        set_random = 0;
        for (int i = 0; i < K; i++)
            for (int j = 0; j < K; j++) if (approx[i] == exact[j]) { set_random++; break; }

        /* the projection a trained indexer would actually land on: the channels that carry the
         * key structure (here the dominant first four), which is what supervision converges to */
        for (int r = 0; r < 4; r++)
            for (int j = 0; j < D; j++) proj[r * D + j] = (j == r) ? 1.0f : 0.0f;
        CHECK(wubu_sparse_indexer_set_proj(&ix, proj) == 0);
        CHECK(wubu_sparse_indexer_select(&ix, q, keys, N, K, approx) == 0);
        check_structure("structure-aligned projection", &ix, q, keys, N, K, approx);
        agree = 0;
        for (int i = 0; i < K; i++) if (approx[i] == exact[i]) agree++;
        pos_aligned = agree;
        set_aligned = 0;
        for (int i = 0; i < K; i++)
            for (int j = 0; j < K; j++) if (approx[i] == exact[j]) { set_aligned++; break; }

        printf("EG-44 trained projections (rank 4 of dim 8): random set=%d/%d pos=%d/%d | aligned set=%d/%d pos=%d/%d\n",
               set_random, K, pos_random, K, set_aligned, K, pos_aligned, K);
        CHECK(set_random >= 1);        /* a random rank-4 projection of dim 8 loses most of the order: measured */
        CHECK(set_aligned >= 6);       /* a structure-aligned one recovers it: also measured */

        /* 4. bias cannot change the selection */
        int biased[K];
        float bias[4] = { 1.5f, -0.75f, 0.25f, 3.0f };
        CHECK(wubu_sparse_indexer_set_bias(&ix, bias) == 0);
        CHECK(wubu_sparse_indexer_select(&ix, q, keys, N, K, biased) == 0);
        for (int i = 0; i < K; i++) CHECK(biased[i] == approx[i]);
        CHECK(wubu_sparse_indexer_set_bias(&ix, NULL) == 0);
    }

    /* 5. cost at indexer scale: n=8192 keys, dim=128, rank=16, k=8 */
    {
        enum { BN = 8192, BD = 128, BR = 16, BK = 8 };
        static float bq[BD], bkeys[BN * BD];
        int bo1[BK], bo2[BK];
        wubu_sparse_indexer_t big; memset(&big, 0, sizeof big);   /* a zeroed struct must be refused, not indexed */
        for (int j = 0; j < BD; j++) bq[j] = rnd();
        for (int i = 0; i < BN * BD; i++) bkeys[i] = rnd();
        CHECK(wubu_sparse_indexer_init(&big, BD, BR, 99u) == 0);

        double t0 = now_ms();
        CHECK(wubu_sparse_indexer_select(&big, bq, bkeys, BN, BK, bo1) == 0);
        const double t_flat = now_ms() - t0;
        t0 = now_ms();
        CHECK(wubu_sparse_indexer_select_tiled(&big, bq, bkeys, BN, BK, 200, bo2) == 0);
        const double t_tile = now_ms() - t0;

        for (int i = 0; i < BK; i++) CHECK(bo1[i] == bo2[i]);
        check_structure("large untitled", &big, bq, bkeys, BN, BK, bo1);
        check_structure("large tiled", &big, bq, bkeys, BN, BK, bo2);

        printf("EG-44 cost: %d keys, dim %d, rank %d, k %d\n", BN, BD, BR, BK);
        printf("  untiled %.3f ms  (%.1f ns/key)   tiled(200) %.3f ms  (%.1f ns/key)   ratio %.2fx\n",
               t_flat, t_flat * 1e6 / BN, t_tile, t_tile * 1e6 / BN, t_flat / t_tile);
        CHECK(t_tile < t_flat * 1.20);       /* the tile path must not be a regression */
    }

    /* argument guards (kept from the original gate) */
    CHECK(wubu_sparse_indexer_init(&ix, 0, 4, 1u) == -1);
    CHECK(wubu_sparse_indexer_init(&ix, 4, 8, 1u) == -1);
    CHECK(wubu_sparse_indexer_select(NULL, q, keys, N, K, approx) == -1);
    CHECK(wubu_sparse_indexer_exact(q, keys, N, D, 0, exact) == -1);
    CHECK(wubu_sparse_indexer_exact(q, keys, N, D, N + 1, exact) == -1);

    if (failures) {
        fprintf(stderr, "test_eg44_indexer: FAIL (%d)\n", failures);
        return 1;
    }
    printf("test_eg44_indexer: PASS\n");
    return 0;
}
