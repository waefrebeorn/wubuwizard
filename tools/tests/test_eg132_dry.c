/*
 * test_eg132_dry.c -- EG-132 gate: DRY (Don't Repeat Yourself) suffix-
 * continuation logit penalty.
 *
 * Reference: P. E. Weidmann et al., "Don't Repeat Yourself: Stopping
 * Verbatim Loops at Sampling Time", arXiv:2608.22761, Eq. (1) and
 * Appendix A (2026).  For candidate v, n_t(v) is the longest context
 * suffix that matches an earlier span followed by v, halting at a
 * mismatch, the context boundary, or a breaker; the logit is reduced by
 * lambda * beta^(n-L) when n >= L and v is not a breaker, else untouched.
 *
 * What this gate asserts:
 *   - exact match length and exact penalty for a planted 5- and 8-token
 *     continuation (the paper's exponential growth, beta^(n-L));
 *   - a token that restarts the phrase is NOT penalized: the definition
 *     requires the earlier span to be followed by v, so restarting is not
 *     a suffix continuation (this is the distinction the paper draws
 *     against token-level repetition penalties);
 *   - a breaker inside the matched suffix halts the match, and a breaker
 *     as the candidate exempts it; a control without breakers shows the
 *     full match the same context would otherwise get;
 *   - the L boundary (n == L penalized, n == L-1 not) and the K cap;
 *   - novel and below-threshold tokens are bit-identical after apply;
 *   - lambda == 0 is a true no-op; invalid tuples, ids and buffers fail
 *     closed (-1), including NaN/Inf via bit-pattern checks under
 *     -ffast-math;
 *   - 30/30 randomized contexts match an independent naive implementation
 *     of Appendix A exactly (match lengths and penalties);
 *   - chain integration: DRY after temperature changes the penalized
 *     token's logit by exactly the penalty and leaves a novel token and
 *     the mask untouched; DRY before temperature scales the offset by
 *     1/temperature (order is observable, EG-12's contract); a strong
 *     penalty changes the greedy pick away from the loop token.
 *
 * No model, no sampling order and no trained weights are involved: this
 * is a transform gate.  It does not claim a measured acceptance-rate or
 * wall-clock speedup (the paper's 47% SER@4 reduction is the authors',
 * not a local measurement).
 */
#include <stdio.h>
#include <string.h>
#include <math.h>

#include "wubu_dry.h"
#include "wubu_sampler_chain.h"

#define N_VOCAB 64

static int failures = 0;
static long checks = 0;
static long stress_cases = 0;
static long penalized_updates = 0;

#define CHECK(cond) do { \
    checks++; \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        failures++; \
    } \
} while (0)

/* Context 1: phrase [20 21 22 23 24] at 4..8 followed by 30, then the
 * same phrase again at 13..17, so the context ends on the phrase and the
 * earlier occurrence was followed by 30. */
static const int kCtx1[] = {
    10, 11, 12, 13,
    20, 21, 22, 23, 24,
    30, 31, 32, 33,
    20, 21, 22, 23, 24
};
#define NCTX1 ((int)(sizeof(kCtx1) / sizeof(kCtx1[0])))

/* Context 2: [1..8] followed by 9, then [1..8] again; candidate 9 has an
 * 8-token continuation. */
static const int kCtx2[] = {
    1, 2, 3, 4, 5, 6, 7, 8, 9,
    1, 2, 3, 4, 5, 6, 7, 8
};
#define NCTX2 ((int)(sizeof(kCtx2) / sizeof(kCtx2[0])))

/* Context 3: [7 8 63 10 11] followed by 20, then [7 8 63 10 11] again.
 * With breaker 63 the match must halt before 63 (n=2); without it, n=5. */
static const int kCtx3[] = {
    7, 8, 63, 10, 11,
    20, 21,
    7, 8, 63, 10, 11
};
#define NCTX3 ((int)(sizeof(kCtx3) / sizeof(kCtx3[0])))

static void dry_pen(const int *prev, int n_prev, const wubu_dry_params_t *p,
                int *match, double *pen_out) {
    if (wubu_dry_penalties(p, prev, n_prev, N_VOCAB, match, pen_out) != 0) {
        printf("FAIL internal wubu_dry_penalties call\n");
        failures++;
    }
}

static int is_breaker(const wubu_dry_params_t *p, int t) {
    int b;
    for (b = 0; b < p->n_breakers; b++)
        if (p->breakers[b] == t) return 1;
    return 0;
}

/* Independent literal transcription of Appendix A: for every i with
 * prev[i+1] == v, walk the longest common suffix with the context,
 * halting on a breaker in the context suffix. */
static void ref_penalties(const wubu_dry_params_t *p, const int *prev, int n_prev,
                          int n_vocab, int *match, double *pen) {
    int v, i, ell, limit;

    for (v = 0; v < n_vocab; v++) { match[v] = 0; pen[v] = 0.0; }
    if (n_prev <= 0) return;

    for (v = 0; v < n_vocab; v++) {
        if (is_breaker(p, v)) continue;
        for (i = 0; i + 1 < n_prev; i++) {
            if (prev[i + 1] != v) continue;
            limit = p->max_ngram;
            if (limit > i + 1) limit = i + 1;
            if (limit > n_prev) limit = n_prev;
            ell = 0;
            while (ell < limit) {
                int pos = n_prev - 1 - ell;
                if (is_breaker(p, prev[pos])) break;
                if (prev[i - ell] != prev[pos]) break;
                ell++;
            }
            if (ell > match[v]) match[v] = ell;
        }
        if (match[v] >= p->allowed_length)
            pen[v] = p->multiplier *
                     pow(p->base, (double)(match[v] - p->allowed_length));
    }
}

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;

static uint64_t xr(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return rng_state;
}

static void test_planted_matches(void) {
    int match[N_VOCAB];
    double pen[N_VOCAB];
    wubu_dry_params_t p = { 0.8, 1.75, 4, 8, NULL, 0 };

    dry_pen(kCtx1, NCTX1, &p, match, pen);
    printf("fixture1 n(30)=%d pen=%.6f (want 5 / 1.400000)\n",
           match[30], pen[30]);
    CHECK(match[30] == 5);
    CHECK(fabs(pen[30] - 1.4) < 1e-12);
    /* Restarting the phrase is not a suffix continuation: the earlier
     * [20..24] is followed by 30, not by 20. */
    CHECK(match[20] == 0 && pen[20] == 0.0);
    /* Novel token: no match, no penalty. */
    CHECK(match[60] == 0 && pen[60] == 0.0);

    dry_pen(kCtx2, NCTX2, &p, match, pen);
    printf("fixture2 n(9)=%d pen=%.6f (want 8 / 7.503125)\n",
           match[9], pen[9]);
    CHECK(match[9] == 8);
    CHECK(fabs(pen[9] - 7.503125) < 1e-12);

    /* K cap: with K=4 the 8-token match is truncated to 4. */
    {
        wubu_dry_params_t pk = { 0.8, 1.75, 4, 4, NULL, 0 };
        dry_pen(kCtx2, NCTX2, &pk, match, pen);
        printf("K=4 n(9)=%d pen=%.6f (want 4 / 0.800000)\n",
               match[9], pen[9]);
        CHECK(match[9] == 4);
        CHECK(fabs(pen[9] - 0.8) < 1e-12);
    }

    /* L boundary: n == L is penalized (beta^0), n == L-1 is not. */
    {
        wubu_dry_params_t pl = { 0.8, 1.75, 5, 8, NULL, 0 };
        wubu_dry_params_t pz = { 0.8, 1.75, 6, 8, NULL, 0 };
        double pen_l5, pen_l6;
        dry_pen(kCtx1, NCTX1, &pl, match, pen);
        pen_l5 = pen[30];
        dry_pen(kCtx1, NCTX1, &pz, match, pen);
        pen_l6 = pen[30];
        printf("L=5 pen(30)=%.6f (want 0.800000), L=6 pen=%.6f (want 0.000000)\n",
               pen_l5, pen_l6);
        CHECK(fabs(pen_l5 - 0.8) < 1e-12);
        CHECK(pen_l6 == 0.0);
    }

    /* lambda == 0 is a no-op. */
    {
        wubu_dry_params_t pd = { 0.0, 1.75, 4, 8, NULL, 0 };
        float logits[N_VOCAB], after[N_VOCAB];
        int v;
        for (v = 0; v < N_VOCAB; v++) logits[v] = (float)(v * 0.25 - 3.0);
        memcpy(after, logits, sizeof(logits));
        CHECK(wubu_dry_apply(&pd, kCtx1, NCTX1, logits, N_VOCAB) == 0);
        CHECK(memcmp(logits, after, sizeof(logits)) == 0);
        dry_pen(kCtx1, NCTX1, &pd, match, pen);
        for (v = 0; v < N_VOCAB; v++)
            CHECK(pen[v] == 0.0);
        /* The match is still measured; lambda only zeroes the penalty. */
        CHECK(match[30] == 5 && pen[30] == 0.0);
        printf("disabled lambda=0: all-zero penalties, logits bit-identical\n");
    }
}

static void test_breakers(void) {
    int match[N_VOCAB];
    double pen[N_VOCAB];
    static const int breakers[] = { 63 };
    wubu_dry_params_t pb = { 0.8, 1.75, 4, 8, breakers, 1 };
    wubu_dry_params_t pn = { 0.8, 1.75, 4, 8, NULL, 0 };
    wubu_dry_params_t pb2 = { 0.8, 1.75, 2, 8, breakers, 1 };

    dry_pen(kCtx3, NCTX3, &pb, match, pen);
    printf("breaker 63 in suffix: n(20)=%d pen=%.6f (want 2 / 0.000000)\n",
           match[20], pen[20]);
    CHECK(match[20] == 2);
    CHECK(pen[20] == 0.0);

    dry_pen(kCtx3, NCTX3, &pn, match, pen);
    printf("no breakers, same context: n(20)=%d pen=%.6f (want 5 / 1.400000)\n",
           match[20], pen[20]);
    CHECK(match[20] == 5);
    CHECK(fabs(pen[20] - 1.4) < 1e-12);

    dry_pen(kCtx3, NCTX3, &pb2, match, pen);
    printf("breaker with L=2: n(20)=%d pen=%.6f (want 2 / 0.800000)\n",
           match[20], pen[20]);
    CHECK(match[20] == 2);
    CHECK(fabs(pen[20] - 0.8) < 1e-12);

    /* Candidate 30 is itself a breaker: exempt even with n=5. */
    {
        static const int cand_breakers[] = { 30 };
        wubu_dry_params_t pc = { 0.8, 1.75, 4, 8, cand_breakers, 1 };
        dry_pen(kCtx1, NCTX1, &pc, match, pen);
        printf("candidate 30 is a breaker: n=%d pen=%.6f (want 5 / 0.000000)\n",
               match[30], pen[30]);
        CHECK(match[30] == 5);
        CHECK(pen[30] == 0.0);
    }
}

static void test_apply_bits(void) {
    float orig[N_VOCAB], after[N_VOCAB];
    wubu_dry_params_t p = { 0.8, 1.75, 4, 8, NULL, 0 };
    int v;

    for (v = 0; v < N_VOCAB; v++) orig[v] = (float)(v * 0.125 - 2.0);
    memcpy(after, orig, sizeof(orig));
    CHECK(wubu_dry_apply(&p, kCtx1, NCTX1, after, N_VOCAB) == 0);

    CHECK(after[30] == (float)((double)orig[30] - 1.4)
          || fabs((double)after[30] - (double)orig[30] + 1.4) < 1e-6);
    for (v = 0; v < N_VOCAB; v++) {
        if (v == 30) continue;
        CHECK(memcmp(&orig[v], &after[v], sizeof(float)) == 0);
    }
    printf("apply: token 30 shifted by exactly 1.4; all other %d tokens bit-identical\n",
           N_VOCAB - 1);
}

static void test_fail_closed(void) {
    static const int breakers[] = { 0, 70 }; /* 70 out of range */
    wubu_dry_params_t p;
    int match[N_VOCAB];
    double pen[N_VOCAB];
    float logits[N_VOCAB];
    int cases = 0;

    p = (wubu_dry_params_t){ 0.8, 1.75, 4, 8, NULL, 0 };
    CHECK(wubu_dry_penalties(NULL, kCtx1, NCTX1, N_VOCAB, match, pen) == -1);
    cases++;

    p = (wubu_dry_params_t){ 0.8, 1.75, 0, 8, NULL, 0 };
    CHECK(wubu_dry_penalties(&p, kCtx1, NCTX1, N_VOCAB, match, pen) == -1);
    cases++;

    p = (wubu_dry_params_t){ 0.8, 1.75, 4, 3, NULL, 0 };
    CHECK(wubu_dry_penalties(&p, kCtx1, NCTX1, N_VOCAB, match, pen) == -1);
    cases++;

    p = (wubu_dry_params_t){ 0.8, 1.75, 4, 1025, NULL, 0 };
    CHECK(wubu_dry_penalties(&p, kCtx1, NCTX1, N_VOCAB, match, pen) == -1);
    cases++;

    p = (wubu_dry_params_t){ 0.8, 0.5, 4, 8, NULL, 0 };
    CHECK(wubu_dry_penalties(&p, kCtx1, NCTX1, N_VOCAB, match, pen) == -1);
    cases++;

    p = (wubu_dry_params_t){ 0.8, NAN, 4, 8, NULL, 0 };
    CHECK(wubu_dry_penalties(&p, kCtx1, NCTX1, N_VOCAB, match, pen) == -1);
    cases++;

    p = (wubu_dry_params_t){ 0.8, INFINITY, 4, 8, NULL, 0 };
    CHECK(wubu_dry_penalties(&p, kCtx1, NCTX1, N_VOCAB, match, pen) == -1);
    cases++;

    p = (wubu_dry_params_t){ -0.5, 1.75, 4, 8, NULL, 0 };
    CHECK(wubu_dry_penalties(&p, kCtx1, NCTX1, N_VOCAB, match, pen) == -1);
    cases++;

    p = (wubu_dry_params_t){ NAN, 1.75, 4, 8, NULL, 0 };
    CHECK(wubu_dry_penalties(&p, kCtx1, NCTX1, N_VOCAB, match, pen) == -1);
    cases++;

    p = (wubu_dry_params_t){ 0.8, 1.75, 4, 8, NULL, 0 };
    CHECK(wubu_dry_penalties(&p, kCtx1, NCTX1, 0, match, pen) == -1);
    cases++;

    CHECK(wubu_dry_penalties(&p, kCtx1, NCTX1, N_VOCAB, NULL, pen) == -1);
    cases++;
    CHECK(wubu_dry_penalties(&p, kCtx1, NCTX1, N_VOCAB, match, NULL) == -1);
    cases++;

    CHECK(wubu_dry_penalties(&p, kCtx1, -1, N_VOCAB, match, pen) == -1);
    cases++;

    CHECK(wubu_dry_penalties(&p, NULL, 5, N_VOCAB, match, pen) == -1);
    cases++;

    {
        int bad_prev[2] = { 3, 999 };
        CHECK(wubu_dry_penalties(&p, bad_prev, 2, N_VOCAB, match, pen) == -1);
        cases++;
    }

    p = (wubu_dry_params_t){ 0.8, 1.75, 4, 8, breakers, 2 };
    CHECK(wubu_dry_penalties(&p, kCtx1, NCTX1, N_VOCAB, match, pen) == -1);
    cases++;

    p = (wubu_dry_params_t){ 0.8, 1.75, 4, 8, NULL, 2 };
    CHECK(wubu_dry_penalties(&p, kCtx1, NCTX1, N_VOCAB, match, pen) == -1);
    cases++;

    CHECK(wubu_dry_apply(NULL, kCtx1, NCTX1, logits, N_VOCAB) == -1);
    cases++;
    CHECK(wubu_dry_apply(&p, kCtx1, NCTX1, NULL, N_VOCAB) == -1);
    cases++;

    /* The chain's DRY configuration is validated by the same tuple rules. */
    {
        wubu_sampler_chain_t *c = wubu_sampler_chain_create(4);
        CHECK(c != NULL);
        CHECK(wubu_sampler_chain_set_dry(c, 0, 8, 1.75) == -1);
        CHECK(wubu_sampler_chain_set_dry(c, 8, 4, 1.75) == -1);
        CHECK(wubu_sampler_chain_set_dry(c, 4, 1025, 1.75) == -1);
        CHECK(wubu_sampler_chain_set_dry(c, 4, 8, 0.5) == -1);
        CHECK(wubu_sampler_chain_set_dry(NULL, 4, 8, 1.75) == -1);
        CHECK(wubu_sampler_chain_set_dry(c, 4, 8, 1.75) == 0);
        CHECK(wubu_sampler_chain_add(c, WUBU_SAMPLE_DRY, 0.5) == 0);
        CHECK(wubu_sampler_chain_add(c, WUBU_SAMPLE_DRY, 0.0) == -1);
        wubu_sampler_chain_free(c);
    }

    printf("fail-closed: %d invalid-argument cases rejected\n", cases);
}

static void test_stress(void) {
    int im[N_VOCAB], rm[N_VOCAB];
    double ip[N_VOCAB], rp[N_VOCAB];
    int iter;

    for (iter = 0; iter < 30; iter++) {
        wubu_dry_params_t p;
        int prev[64];
        int n_prev, n_vocab, nb, b, i, v, k;
        double lambda, beta;

        n_vocab = 32 + (int)(xr() % 17);
        n_prev = 10 + (int)(xr() % 31);
        for (i = 0; i < n_prev; i++) prev[i] = (int)(xr() % n_vocab);

        nb = (int)(xr() % 4);
        static int breakers[4];
        for (b = 0; b < nb; b++) breakers[b] = (int)(xr() % n_vocab);

        k = (int)(xr() % 12) + 1;              /* 1..12 */
        {
            int maxk = n_prev < 12 ? n_prev : 12;
            if (k > maxk) k = maxk;
        }
        {
            int minL = 1;
            int maxL = n_prev < 5 ? n_prev : 5;
            int L = 1 + (int)(xr() % (maxL - minL + 1));
            if (L > k) L = k;
            p.allowed_length = L;
        }
        p.max_ngram = k;
        lambda = (xr() % 10 == 0) ? 0.0 : 0.2 + (double)(xr() % 1300) / 1000.0;
        beta = 1.0 + (double)(xr() % 1000) / 1000.0;
        p.multiplier = lambda;
        p.base = beta;
        p.breakers = nb > 0 ? breakers : NULL;
        p.n_breakers = nb;

        if (wubu_dry_penalties(&p, prev, n_prev, n_vocab, im, ip) != 0) {
            printf("FAIL stress %d: implementation rejected a valid tuple\n", iter);
            failures++;
            continue;
        }
        ref_penalties(&p, prev, n_prev, n_vocab, rm, rp);

        for (v = 0; v < n_vocab; v++) {
            if (im[v] != rm[v]) {
                printf("FAIL stress %d: token %d match %d != reference %d\n",
                       iter, v, im[v], rm[v]);
                failures++;
            }
            if (fabs(ip[v] - rp[v]) > 1e-12 * (1.0 + fabs(rp[v]))) {
                printf("FAIL stress %d: token %d penalty %.17g != %.17g\n",
                       iter, v, ip[v], rp[v]);
                failures++;
            }
            if (ip[v] != 0.0) penalized_updates++;
        }
        stress_cases++;
    }
    printf("differential stress: %ld/%ld contexts match the Appendix A reference, %ld penalized token-updates\n",
           stress_cases, 30L, penalized_updates);
}

static void test_chain(void) {
    float base[N_VOCAB], with_dry[N_VOCAB], without[N_VOCAB];
    unsigned char m_with[N_VOCAB], m_without[N_VOCAB];
    wubu_sampler_chain_t *c1, *c2;
    int v, n1, n2;
    wubu_dry_params_t mp = { 0.5, 1.75, 4, 8, NULL, 0 };
    int match[N_VOCAB];
    double pen[N_VOCAB];

    for (v = 0; v < N_VOCAB; v++) base[v] = 0.0f;
    base[30] = 3.0f;   /* the loop continuation */
    base[60] = 0.5f;   /* novel token */

    c1 = wubu_sampler_chain_create(8);
    c2 = wubu_sampler_chain_create(8);
    CHECK(c1 && c2);
    CHECK(wubu_sampler_chain_set_dry(c1, 4, 8, 1.75) == 0);
    CHECK(wubu_sampler_chain_add(c1, WUBU_SAMPLE_TEMPERATURE, 0.8) == 0);
    CHECK(wubu_sampler_chain_add(c1, WUBU_SAMPLE_DRY, 0.5) == 0);
    CHECK(wubu_sampler_chain_add(c2, WUBU_SAMPLE_TEMPERATURE, 0.8) == 0);

    memcpy(with_dry, base, sizeof(base));
    memcpy(without, base, sizeof(base));
    n1 = wubu_sampler_chain_apply(c1, with_dry, N_VOCAB, kCtx1, NCTX1, m_with);
    n2 = wubu_sampler_chain_apply(c2, without, N_VOCAB, kCtx1, NCTX1, m_without);
    CHECK(n1 == N_VOCAB && n2 == N_VOCAB);
    CHECK(memcmp(m_with, m_without, N_VOCAB) == 0);

    dry_pen(kCtx1, NCTX1, &mp, match, pen);
    printf("chain delta(30)=%.6f (module penalty %.6f), novel bit-identical, mask equal\n",
           (double)without[30] - (double)with_dry[30], pen[30]);
    CHECK(fabs((double)without[30] - (double)with_dry[30] - pen[30]) < 1e-6);
    CHECK(memcmp(&with_dry[60], &without[60], sizeof(float)) == 0);

    /* Order: DRY before temperature scales the logit offset by 1/temp. */
    {
        wubu_sampler_chain_t *c3 = wubu_sampler_chain_create(8);
        wubu_sampler_chain_t *c2b = wubu_sampler_chain_create(4);
        float dry_first[N_VOCAB], temp_only[N_VOCAB];
        CHECK(c3 && c2b);
        CHECK(wubu_sampler_chain_set_dry(c3, 4, 8, 1.75) == 0);
        CHECK(wubu_sampler_chain_add(c3, WUBU_SAMPLE_DRY, 0.5) == 0);
        CHECK(wubu_sampler_chain_add(c3, WUBU_SAMPLE_TEMPERATURE, 0.8) == 0);
        CHECK(wubu_sampler_chain_add(c2b, WUBU_SAMPLE_TEMPERATURE, 0.8) == 0);
        memcpy(dry_first, base, sizeof(base));
        memcpy(temp_only, base, sizeof(base));
        CHECK(wubu_sampler_chain_apply(c3, dry_first, N_VOCAB, kCtx1, NCTX1,
                                      m_with) == N_VOCAB);
        CHECK(wubu_sampler_chain_apply(c2b, temp_only, N_VOCAB, kCtx1, NCTX1,
                                      m_without) == N_VOCAB);
        CHECK(fabs((double)temp_only[30] - (double)dry_first[30]
                   - pen[30] / 0.8) < 1e-6);
        printf("chain order (DRY then temp): delta=%.6f (penalty/0.8=%.6f)\n",
               (double)temp_only[30] - (double)dry_first[30], pen[30] / 0.8);
        wubu_sampler_chain_free(c3);
        wubu_sampler_chain_free(c2b);
    }

    /* A strong penalty must change the greedy pick away from the loop token. */
    {
        float strong[N_VOCAB];
        wubu_sampler_chain_t *c4 = wubu_sampler_chain_create(8);
        for (v = 0; v < N_VOCAB; v++) strong[v] = 0.0f;
        strong[30] = 3.0f;
        CHECK(c4 != NULL);
        CHECK(wubu_sampler_chain_set_dry(c4, 4, 8, 1.75) == 0);
        CHECK(wubu_sampler_chain_add(c4, WUBU_SAMPLE_DRY, 5.0) == 0);
        CHECK(wubu_sampler_chain_apply(c4, strong, N_VOCAB, kCtx1, NCTX1,
                                      m_with) == N_VOCAB);
        CHECK(wubu_sampler_chain_pick(c4, strong, m_with, N_VOCAB, 0) != 30);
        printf("strong penalty: greedy pick != loop token 30 (pick=%d)\n",
               wubu_sampler_chain_pick(c4, strong, m_with, N_VOCAB, 0));
        wubu_sampler_chain_free(c4);
    }

    /* No context: DRY is a no-op and the chain stays valid. */
    {
        float no_ctx[N_VOCAB], no_before[N_VOCAB];
        int allowed_no;
        wubu_sampler_chain_t *c5 = wubu_sampler_chain_create(4);
        for (v = 0; v < N_VOCAB; v++) no_ctx[v] = (float)v;
        memcpy(no_before, no_ctx, sizeof(no_ctx));
        CHECK(c5 != NULL);
        CHECK(wubu_sampler_chain_set_dry(c5, 4, 8, 1.75) == 0);
        CHECK(wubu_sampler_chain_add(c5, WUBU_SAMPLE_DRY, 0.5) == 0);
        allowed_no = wubu_sampler_chain_apply(c5, no_ctx, N_VOCAB, NULL, 0, m_with);
        CHECK(allowed_no == N_VOCAB);
        CHECK(memcmp(no_ctx, no_before, sizeof(no_ctx)) == 0);
        printf("chain with n_prev=0: DRY no-op, allowed=%d\n", allowed_no);
        wubu_sampler_chain_free(c5);
    }

    wubu_sampler_chain_free(c1);
    wubu_sampler_chain_free(c2);
}

int main(void) {
    printf("EG-132 DRY (arXiv:2608.22761 Eq. 1 / Appendix A)\n");
    test_planted_matches();
    test_breakers();
    test_apply_bits();
    test_fail_closed();
    test_stress();
    test_chain();

    printf("\nchecks=%ld failures=%d\n", checks, failures);
    printf("test_eg132_dry: %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}