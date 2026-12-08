/* Burst speculative editing proposer (C11).
 *
 * Slermed from DankAttn's burst_edit.h (MIT, github.com/Dankpaws/DankAttn):
 * flat zero-allocation 3-gram index + forward-cursor tracking + AIMD burst
 * controller for code rewrites and multi-hunk edits. Every proposed token
 * still goes through exact target verification by the caller; a stale or
 * wrong proposal costs verify rows, never output correctness.
 *
 * Two token sources are supported: an explicit prediction buffer (the file
 * being edited) and conversation history. The proposer tracks a forward
 * cursor per source so consecutive proposals resume where the last match
 * ended, and sizes bursts by per-length-bucket acceptance rates.
 */
#ifndef WUBU_EDIT_BURST_H
#define WUBU_EDIT_BURST_H

#include <stddef.h>
#include <stdint.h>

#define WUBU_BURST_NGRAM 3
#define WUBU_BURST_NONE 0xFFFFFFFFu
#define WUBU_BURST_SENTINEL 0xFFFFFFFFu
#define WUBU_BURST_HBITS 19
#define WUBU_BURST_HSIZE (1u << WUBU_BURST_HBITS)
#define WUBU_BURST_HMASK (WUBU_BURST_HSIZE - 1u)

enum wubu_burst_src { WUBU_BURST_SRC_NONE = 0, WUBU_BURST_SRC_PRED = 1, WUBU_BURST_SRC_HIST = 2 };

typedef struct {
    uint32_t *head; /* WUBU_BURST_HSIZE buckets, lazily allocated */
    uint32_t *prev; /* intrusive chain per token position */
    uint32_t *tok;  /* indexed tokens */
    size_t    len;
    size_t    cap;
} wubu_burst_index;

typedef struct {
    /* two indexes: [0] = prediction buffer, [1] = history (slot by src-1) */
    wubu_burst_index idx[2];
    int      pred_apply;
    uint32_t hist_smin;      /* min match streak before bursting from history */
    uint32_t pred_smin;      /* min match streak before bursting from prediction */
    uint32_t fwd_win;        /* forward-cursor re-lock window (tokens) */
    uint32_t max_cursor_age; /* keep cursor warm across edits up to this many tokens */
    double   pred_rate[4];   /* acceptance EMA per length bucket */
    double   hist_rate[4];
    int      cursor_src;     /* enum wubu_burst_src */
    uint32_t cursor_pos;
    uint32_t cursor_age;
    uint32_t burst_bet;      /* AIMD burst length budget */
    uint32_t cooldown;
    uint32_t good;
    uint32_t bursts_seen;
    uint32_t clean_bursts;
} wubu_edit_burst;

typedef struct {
    int      src;      /* enum wubu_burst_src */
    uint32_t pos;      /* start position in source buffer */
    uint32_t len;      /* matched continuation length */
    int      fwd_hit;  /* matched via forward cursor */
} wubu_burst_match;

/* lifecycle */
void wubu_edit_burst_init(wubu_edit_burst *b);
void wubu_edit_burst_free(wubu_edit_burst *b);
void wubu_edit_burst_reset_request(wubu_edit_burst *b);
void wubu_edit_burst_clear_all(wubu_edit_burst *b);

/* feed sources (copies tokens; builds the n-gram index) */
int wubu_edit_burst_set_prediction(wubu_edit_burst *b, const uint32_t *tok, size_t n, int apply_mode);
int wubu_edit_burst_sync_history(wubu_edit_burst *b, const uint32_t *tok, size_t n);
void wubu_edit_burst_truncate_history(wubu_edit_burst *b, size_t newsize);
void wubu_edit_burst_note_generated(wubu_edit_burst *b, uint32_t token);

/* query: tail = last up-to-NGRAM generated tokens (oldest first).
 * Returns match (src NONE when nothing found). On a hit, *out_span points
 * into the source buffer at the continuation (tokens AFTER the matched
 * tail) and *out_span_len is its length (capped by caller burst budget). */
wubu_burst_match wubu_edit_burst_find(const wubu_edit_burst *b, const uint32_t *tail, size_t tail_n,
                                      const uint32_t **out_span, uint32_t *out_span_len);

/* learning: report whether a burst of `len` from `src` was fully accepted */
void wubu_edit_burst_update_rate(wubu_edit_burst *b, int src, uint32_t len, int accepted);
double wubu_edit_burst_rate(const wubu_edit_burst *b, int src, uint32_t len);

/* cursor bookkeeping after accepting `accepted` tokens from a match */
void wubu_edit_burst_on_accept(wubu_edit_burst *b, const wubu_burst_match *m, uint32_t accepted);

static inline uint32_t wubu_burst_bucket(uint32_t len) {
    return len <= 4 ? 0 : len <= 8 ? 1 : len <= 16 ? 2 : 3;
}

#endif /* WUBU_EDIT_BURST_H */
