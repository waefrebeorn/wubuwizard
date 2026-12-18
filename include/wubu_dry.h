#ifndef WUBU_DRY_H
#define WUBU_DRY_H

/*
 * wubu_dry.h -- EG-132: DRY (Don't Repeat Yourself) suffix-continuation
 * penalty, reimplemented in C11 from the formal definition in
 *
 *   P. E. Weidmann, A. G. Roush, J. Goldfeder, S. Basu, R. Shwartz-Ziv,
 *   "Don't Repeat Yourself: Stopping Verbatim Loops at Sampling Time",
 *   arXiv:2608.22761, Eq. (1) and Appendix A (2026).
 *
 * For a candidate token v at step t+1, let n_t(v) be the longest suffix of
 * the current context that matches an earlier span which was followed by v,
 * halting at the context boundary, a mismatch, or a sequence breaker.  DRY
 * subtracts  lambda * beta^(n_t(v) - L)  from v's logit when n_t(v) >= L
 * and v is not a breaker; otherwise the logit is untouched.  Only tokens
 * that would extend a previously seen continuation are modified, so the
 * transform is selective by construction.
 *
 * The module is pure logit math: no model, no sampling order, no state.
 * All sizes are caller-provided and every invalid argument fails closed
 * with -1.  Nothing here is vendored; this is project-owned C11.
 */

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double multiplier;   /* lambda >= 0; 0 disables the stage */
    double base;         /* beta >= 1; penalty grows as beta^(n-L) */
    int allowed_length;  /* L >= 1; matches shorter than this are ignored */
    int max_ngram;       /* K >= L and <= 1024; longest suffix considered */
    const int *breakers; /* optional breaker ids, may be NULL when n_breakers==0 */
    int n_breakers;
} wubu_dry_params_t;

/* 1 when the tuple is usable (finite lambda >= 0, finite beta >= 1,
 * 1 <= L <= K <= 1024, breaker array present when n_breakers > 0). */
int wubu_dry_params_valid(const wubu_dry_params_t *p);

/* Fill match_len[v] with the raw n_t(v) from Appendix A (0 when no
 * valid suffix match exists) and penalty[v] (0 when n < L, when v is a
 * breaker, or otherwise).  Does not modify logits.
 * Returns 0 on success, -1 on bad arguments (including a token or breaker
 * id outside [0, n_vocab)). */
int wubu_dry_penalties(const wubu_dry_params_t *p,
                       const int *prev_tokens, int n_prev,
                       int n_vocab,
                       int *match_len, double *penalty);

/* Subtract the penalties from logits[n_vocab] in place.  Returns 0 on
 * success, -1 on bad arguments.  Tokens with no match keep their exact
 * previous bits. */
int wubu_dry_apply(const wubu_dry_params_t *p,
                   const int *prev_tokens, int n_prev,
                   float *logits, int n_vocab);

#ifdef __cplusplus
}
#endif

#endif /* WUBU_DRY_H */