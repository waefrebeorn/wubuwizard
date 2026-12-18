/*
 * wubu_dry.c -- EG-132: DRY (Don't Repeat Yourself) suffix-continuation
 * penalty.  Pure C11, project-owned; reimplemented from the formal
 * definition in arXiv:2608.22761 Eq. (1) / Appendix A.
 *
 * For each candidate v, n_t(v) is the longest suffix of the current context
 * that equals an earlier span ending at i where prev[i+1] == v, halting at
 * a mismatch, the context boundary, or a sequence breaker in the matched
 * suffix.  The penalty is lambda * beta^(n-L) when n >= L and v is not a
 * breaker; otherwise it is zero and the logit is untouched.
 *
 * Complexity per call: O(n_prev * K) to find matches plus O(n_vocab) to
 * zero the outputs, because only tokens occurring in the context can be
 * penalized.  No allocation beyond the occurrence lists.
 *
 * The finite checks inspect IEEE-754 bit patterns rather than using ordered
 * comparisons: the project builds with -ffast-math, which may elide
 * NaN/Inf comparisons.  (Same trap EG-97 recorded for reclaim margins.)
 *
 * SPDX-License-Identifier: WaefreBeorn-UMV3
 */

#include "wubu_dry.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define WUBU_DRY_MAX_NGRAM 1024

/* True when x is +0 or a positive finite number (rejects -0, negatives,
 * NaN and Inf by bit pattern). */
static int dry_is_nonnegative(double x) {
    uint64_t b;
    memcpy(&b, &x, sizeof b);
    if ((b & 0x8000000000000000ULL) != 0) return 0;              /* negative/-0 */
    if ((b & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) return 0; /* NaN/Inf */
    return 1;
}

/* True when x is >= 1.0 and finite, by bit pattern (positive doubles are
 * monotone in their unsigned representation). */
static int dry_is_at_least_one(double x) {
    uint64_t b;
    memcpy(&b, &x, sizeof b);
    if ((b & 0x8000000000000000ULL) != 0) return 0;
    if ((b & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) return 0;
    return b >= 0x3ff0000000000000ULL; /* 1.0 */
}

int wubu_dry_params_valid(const wubu_dry_params_t *p) {
    if (!p) return 0;
    if (!dry_is_nonnegative(p->multiplier)) return 0;
    if (!dry_is_at_least_one(p->base)) return 0;
    if (p->allowed_length < 1) return 0;
    if (p->max_ngram < p->allowed_length) return 0;
    if (p->max_ngram > WUBU_DRY_MAX_NGRAM) return 0;
    if (p->n_breakers < 0) return 0;
    if (p->n_breakers > 0 && !p->breakers) return 0;
    return 1;
}

int wubu_dry_penalties(const wubu_dry_params_t *p,
                       const int *prev_tokens, int n_prev,
                       int n_vocab,
                       int *match_len, double *penalty) {
    int *head = NULL, *next = NULL;
    unsigned char *breaker = NULL;
    int maxk, v, j;

    if (!wubu_dry_params_valid(p) || n_vocab <= 0 || !match_len || !penalty)
        return -1;
    if (n_prev < 0) return -1;
    if (n_prev > 0 && !prev_tokens) return -1;

    for (v = 0; v < n_vocab; v++) {
        match_len[v] = 0;
        penalty[v] = 0.0;
    }
    if (n_prev == 0) return 0;

    if (p->n_breakers > 0) {
        breaker = (unsigned char *)calloc((size_t)n_vocab, 1);
        if (!breaker) return -1;
        for (j = 0; j < p->n_breakers; j++) {
            int t = p->breakers[j];
            if (t < 0 || t >= n_vocab) { free(breaker); return -1; }
            breaker[t] = 1;
        }
    }

    head = (int *)malloc((size_t)n_vocab * sizeof(int));
    next = (int *)malloc((size_t)n_prev * sizeof(int));
    if (!head || !next) {
        free(head); free(next); free(breaker);
        return -1;
    }
    for (v = 0; v < n_vocab; v++) head[v] = -1;
    for (j = 0; j < n_prev; j++) {
        int t = prev_tokens[j];
        if (t < 0 || t >= n_vocab) { free(head); free(next); free(breaker); return -1; }
        next[j] = head[t];
        head[t] = j;
    }

    maxk = p->max_ngram < n_prev ? p->max_ngram : n_prev;

    for (v = 0; v < n_vocab; v++) {
        int best = 0;
        for (j = head[v]; j >= 0; j = next[j]) {
            int limit = maxk < j ? maxk : j; /* tokens before v in the prior span */
            int ell = 0;
            while (ell < limit) {
                int pos = n_prev - 1 - ell;
                if (breaker && breaker[prev_tokens[pos]]) break; /* breaker halts */
                if (prev_tokens[j - 1 - ell] != prev_tokens[pos]) break;
                ell++;
            }
            if (ell > best) best = ell;
            if (best == maxk) break; /* cannot get longer */
        }
        /* match_len is the raw n_t(v) from Appendix A: 0 only when no valid
         * suffix match exists.  The L threshold and the breaker exemption
         * affect the penalty, not the reported match length. */
        match_len[v] = best;
        if (best >= p->allowed_length && !(breaker && breaker[v]))
            penalty[v] = p->multiplier *
                         pow(p->base, (double)(best - p->allowed_length));
    }

    free(head);
    free(next);
    free(breaker);
    return 0;
}

int wubu_dry_apply(const wubu_dry_params_t *p,
                   const int *prev_tokens, int n_prev,
                   float *logits, int n_vocab) {
    int *match = NULL;
    double *penalty = NULL;
    int rc, v;

    if (!logits || n_vocab <= 0) return -1;
    match = (int *)malloc((size_t)n_vocab * sizeof(int));
    penalty = (double *)malloc((size_t)n_vocab * sizeof(double));
    if (!match || !penalty) { free(match); free(penalty); return -1; }

    rc = wubu_dry_penalties(p, prev_tokens, n_prev, n_vocab, match, penalty);
    if (rc == 0) {
        for (v = 0; v < n_vocab; v++)
            if (penalty[v] != 0.0)
                logits[v] = (float)((double)logits[v] - penalty[v]);
    }
    free(match);
    free(penalty);
    return rc;
}