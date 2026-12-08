/* Burst speculative editing proposer (C11). See wubu_edit_burst.h.
 * Slermed from DankAttn burst_edit.h (MIT). Pure logic, no model deps. */
#include "wubu_edit_burst.h"

#include <stdlib.h>
#include <string.h>

#define WUBU_BURST_CAND 64
#define WUBU_BURST_MAXLEN 64

static uint64_t burst_hash(const uint32_t *t) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < WUBU_BURST_NGRAM; i++) {
        h ^= t[i];
        h *= 1099598103934665603ull ^ 0x9e3779b97f4a7c15ull;
    }
    return h;
}

static uint32_t burst_bucket(const uint32_t *t) {
    uint64_t h = burst_hash(t);
    return (uint32_t)((h ^ (h >> 32)) & WUBU_BURST_HMASK);
}

static int burst_has_sentinel(const uint32_t *t) {
    for (int i = 0; i < WUBU_BURST_NGRAM; i++)
        if (t[i] == WUBU_BURST_SENTINEL) return 1;
    return 0;
}

static void idx_free(wubu_burst_index *ix) {
    free(ix->head); free(ix->prev); free(ix->tok);
    ix->head = NULL; ix->prev = NULL; ix->tok = NULL;
    ix->len = ix->cap = 0;
}

static void idx_clear(wubu_burst_index *ix) {
    if (ix->head) {
        for (uint32_t i = 0; i < WUBU_BURST_HSIZE; i++) ix->head[i] = WUBU_BURST_NONE;
    }
    ix->len = 0;
}

static void idx_truncate(wubu_burst_index *ix, size_t c) {
    if (c >= ix->len) return;
    if (ix->head) {
        size_t lo = c > (size_t)WUBU_BURST_NGRAM ? c : (size_t)WUBU_BURST_NGRAM;
        for (size_t p = ix->len; p-- > lo;) {
            if (burst_has_sentinel(&ix->tok[p - WUBU_BURST_NGRAM])) continue;
            uint32_t b = burst_bucket(&ix->tok[p - WUBU_BURST_NGRAM]);
            if (ix->head[b] == (uint32_t)p) ix->head[b] = ix->prev[p];
        }
    }
    ix->len = c;
}

static int idx_reserve(wubu_burst_index *ix, size_t n) {
    if (n <= ix->cap) return 0;
    size_t nc = ix->cap ? ix->cap * 2 : 1024;
    while (nc < n) nc *= 2;
    uint32_t *nt = (uint32_t *)realloc(ix->tok, nc * sizeof(uint32_t));
    if (!nt) return -1;
    uint32_t *np = (uint32_t *)realloc(ix->prev, nc * sizeof(uint32_t));
    if (!np) { free(nt); return -1; }
    ix->tok = nt; ix->prev = np; ix->cap = nc;
    return 0;
}

static int idx_sync(wubu_burst_index *ix, const uint32_t *src, size_t n, int check_prefix) {
    size_t c = ix->len < n ? ix->len : n;
    if (check_prefix) {
        size_t k = 0;
        while (k < c && ix->tok[k] == src[k]) k++;
        c = k;
    }
    if (c < ix->len) idx_truncate(ix, c);
    if (n > ix->len) {
        if (!ix->head) {
            ix->head = (uint32_t *)malloc((size_t)WUBU_BURST_HSIZE * sizeof(uint32_t));
            if (!ix->head) return -1;
            for (uint32_t i = 0; i < WUBU_BURST_HSIZE; i++) ix->head[i] = WUBU_BURST_NONE;
        }
        if (idx_reserve(ix, n) != 0) return -1;
        const size_t old_sz = ix->len;
        memcpy(&ix->tok[old_sz], &src[old_sz], (n - old_sz) * sizeof(uint32_t));
        for (size_t p = old_sz; p < n; p++) ix->prev[p] = WUBU_BURST_NONE;
        ix->len = n;
        for (size_t p = old_sz < (size_t)WUBU_BURST_NGRAM ? (size_t)WUBU_BURST_NGRAM : old_sz; p < n; p++) {
            if (burst_has_sentinel(&ix->tok[p - WUBU_BURST_NGRAM])) continue;
            uint32_t b = burst_bucket(&ix->tok[p - WUBU_BURST_NGRAM]);
            ix->prev[p] = ix->head[b];
            ix->head[b] = (uint32_t)p;
        }
    }
    return 0;
}

/* longest backward match of tail ending just before position p (p = match end) */
static uint32_t burst_match_len(const wubu_burst_index *ix, const uint32_t *tail, size_t tail_n, uint32_t p) {
    uint32_t m = 0;
    while (m < WUBU_BURST_MAXLEN && m < p && m < tail_n &&
           ix->tok[p - 1 - m] != WUBU_BURST_SENTINEL &&
           ix->tok[p - 1 - m] == tail[tail_n - 1 - m]) {
        m++;
    }
    return m;
}

static uint32_t idx_find(const wubu_burst_index *ix, const uint32_t *tail, size_t tail_n,
                         uint32_t cursor, uint32_t fwd_win, uint32_t *out_len, int *out_fwd) {
    *out_len = 0;
    if (out_fwd) *out_fwd = 0;
    if (tail_n < WUBU_BURST_NGRAM || !ix->head || ix->len == 0) return WUBU_BURST_NONE;
    if (burst_has_sentinel(&tail[tail_n - WUBU_BURST_NGRAM])) return WUBU_BURST_NONE;

    /* O(1) fast path: exact cursor continuation */
    if (cursor != WUBU_BURST_NONE && cursor >= WUBU_BURST_NGRAM && cursor < ix->len &&
        ix->tok[cursor] != WUBU_BURST_SENTINEL) {
        uint32_t m = burst_match_len(ix, tail, tail_n, cursor);
        if (m >= WUBU_BURST_NGRAM) {
            *out_len = m;
            if (out_fwd) *out_fwd = 1;
            return cursor;
        }
    }

    const uint32_t b = burst_bucket(&tail[tail_n - WUBU_BURST_NGRAM]);
    uint32_t best = WUBU_BURST_NONE, best_len = 0, best_score = 0, best_dist = WUBU_BURST_NONE;
    int best_fwd = 0;
    uint32_t seen = 0;
    for (uint32_t p = ix->head[b]; p != WUBU_BURST_NONE && seen < WUBU_BURST_CAND; p = ix->prev[p], seen++) {
        if (p >= ix->len || ix->tok[p] == WUBU_BURST_SENTINEL) continue;
        uint32_t m = burst_match_len(ix, tail, tail_n, p);
        if (m < WUBU_BURST_NGRAM) continue;
        const int in_fwd = (cursor != WUBU_BURST_NONE && p >= cursor && p <= cursor + fwd_win);
        const uint32_t dist = in_fwd ? (p - cursor) : WUBU_BURST_NONE;
        const uint32_t score = m + (in_fwd ? 16u : 0u);
        int better = 0;
        if (score > best_score) better = 1;
        else if (score == best_score) {
            if (in_fwd && best_fwd) better = dist < best_dist;
            else if (m > best_len) better = 1;
        }
        if (better) {
            best = p; best_len = m; best_score = score; best_dist = dist; best_fwd = in_fwd;
        }
    }
    if (best == WUBU_BURST_NONE) return WUBU_BURST_NONE;
    *out_len = best_len;
    if (out_fwd) *out_fwd = best_fwd;
    return best;
}

/* ---------------- public API ---------------- */

void wubu_edit_burst_init(wubu_edit_burst *b) {
    memset(b, 0, sizeof(*b));
    b->pred_apply = 1;
    b->hist_smin = 16;
    b->pred_smin = 4;
    b->fwd_win = 512;
    b->max_cursor_age = 512;
    wubu_edit_burst_reset_request(b);
}

void wubu_edit_burst_free(wubu_edit_burst *b) {
    idx_free(&b->idx[0]);
    idx_free(&b->idx[1]);
}

void wubu_edit_burst_reset_request(wubu_edit_burst *b) {
    idx_clear(&b->idx[0]);
    b->pred_apply = 1;
    b->pred_rate[0] = 0.75; b->pred_rate[1] = 0.85; b->pred_rate[2] = 0.92; b->pred_rate[3] = 0.96;
    b->hist_rate[0] = 0.30; b->hist_rate[1] = 0.50; b->hist_rate[2] = 0.70; b->hist_rate[3] = 0.85;
    b->cursor_src = WUBU_BURST_SRC_NONE;
    b->cursor_pos = WUBU_BURST_NONE;
    b->cursor_age = 0;
    b->burst_bet = 32;
    b->cooldown = 0;
    b->good = 0;
    b->bursts_seen = 0;
    b->clean_bursts = 0;
}

void wubu_edit_burst_clear_all(wubu_edit_burst *b) {
    idx_clear(&b->idx[1]);
    wubu_edit_burst_reset_request(b);
}

int wubu_edit_burst_set_prediction(wubu_edit_burst *b, const uint32_t *tok, size_t n, int apply_mode) {
    wubu_edit_burst_reset_request(b);
    b->pred_apply = apply_mode;
    if (n == 0) return 0;
    if (idx_sync(&b->idx[0], tok, n, 0) != 0) return -1;
    if (apply_mode) {
        b->cursor_src = WUBU_BURST_SRC_PRED;
        b->cursor_pos = 0;
    }
    b->cursor_age = 0;
    b->burst_bet = 32;
    return 0;
}

int wubu_edit_burst_sync_history(wubu_edit_burst *b, const uint32_t *tok, size_t n) {
    return idx_sync(&b->idx[1], tok, n, 1);
}

void wubu_edit_burst_truncate_history(wubu_edit_burst *b, size_t newsize) {
    idx_truncate(&b->idx[1], newsize);
    if (b->cursor_src == WUBU_BURST_SRC_HIST && b->cursor_pos != WUBU_BURST_NONE &&
        b->cursor_pos >= newsize) {
        b->cursor_src = WUBU_BURST_SRC_NONE;
        b->cursor_pos = WUBU_BURST_NONE;
    }
}

void wubu_edit_burst_note_generated(wubu_edit_burst *b, uint32_t token) {
    (void)token;
    b->cursor_age++;
}

wubu_burst_match wubu_edit_burst_find(const wubu_edit_burst *b, const uint32_t *tail, size_t tail_n,
                                      const uint32_t **out_span, uint32_t *out_span_len) {
    wubu_burst_match pm = { WUBU_BURST_SRC_NONE, WUBU_BURST_NONE, 0, 0 };
    wubu_burst_match hm = { WUBU_BURST_SRC_NONE, WUBU_BURST_NONE, 0, 0 };
    if (out_span) *out_span = NULL;
    if (out_span_len) *out_span_len = 0;
    if (tail_n < WUBU_BURST_NGRAM) return pm;

    const int cursor_warm = (b->cursor_pos != WUBU_BURST_NONE && b->cursor_age <= b->max_cursor_age);

    if (b->idx[0].len > 0) {
        const uint32_t c = (cursor_warm && b->cursor_src == WUBU_BURST_SRC_PRED) ? b->cursor_pos : WUBU_BURST_NONE;
        pm.pos = idx_find(&b->idx[0], tail, tail_n, c, b->fwd_win, &pm.len, &pm.fwd_hit);
        if (pm.pos != WUBU_BURST_NONE) pm.src = WUBU_BURST_SRC_PRED;
    }
    if (b->idx[1].len > 0) {
        const uint32_t c = (cursor_warm && b->cursor_src == WUBU_BURST_SRC_HIST) ? b->cursor_pos : WUBU_BURST_NONE;
        hm.pos = idx_find(&b->idx[1], tail, tail_n, c, b->fwd_win, &hm.len, &hm.fwd_hit);
        if (hm.pos != WUBU_BURST_NONE) hm.src = WUBU_BURST_SRC_HIST;
    }

    wubu_burst_match best = pm;
    const wubu_burst_index *bix = &b->idx[0];
    if (pm.src == WUBU_BURST_SRC_NONE) {
        best = hm; bix = &b->idx[1];
    } else if (hm.src != WUBU_BURST_SRC_NONE && !b->pred_apply) {
        /* working-set mode: longer match wins */
        if (hm.len > pm.len) { best = hm; bix = &b->idx[1]; }
    } else if (hm.src != WUBU_BURST_SRC_NONE && b->pred_apply && !pm.fwd_hit) {
        /* apply mode: prediction wins unless history match is much longer */
        if (hm.len > pm.len + 16) { best = hm; bix = &b->idx[1]; }
    }

    if (best.src == WUBU_BURST_SRC_NONE || best.pos == WUBU_BURST_NONE) {
        wubu_burst_match none = { WUBU_BURST_SRC_NONE, WUBU_BURST_NONE, 0, 0 };
        return none;
    }
    if (out_span) *out_span = &bix->tok[best.pos];
    if (out_span_len) {
        uint32_t avail = (uint32_t)(bix->len - best.pos);
        *out_span_len = avail < b->burst_bet ? avail : b->burst_bet;
    }
    return best;
}

void wubu_edit_burst_update_rate(wubu_edit_burst *b, int src, uint32_t len, int accepted) {
    if (src == WUBU_BURST_SRC_NONE) return;
    double *r = (src == WUBU_BURST_SRC_PRED ? b->pred_rate : b->hist_rate) + wubu_burst_bucket(len);
    *r = 0.9 * (*r) + 0.1 * (accepted ? 1.0 : 0.0);
}

double wubu_edit_burst_rate(const wubu_edit_burst *b, int src, uint32_t len) {
    if (src == WUBU_BURST_SRC_NONE) return 0.0;
    return (src == WUBU_BURST_SRC_PRED ? b->pred_rate : b->hist_rate)[wubu_burst_bucket(len)];
}

void wubu_edit_burst_on_accept(wubu_edit_burst *b, const wubu_burst_match *m, uint32_t accepted) {
    if (accepted > 0) {
        b->cursor_src = m->src;
        b->cursor_pos = m->pos + accepted;
        b->cursor_age = 0;
        b->good += accepted;
    } else {
        b->cursor_age++;
    }
    /* AIMD burst sizing */
    const uint32_t proposed = m->len > 0 ? m->len : b->burst_bet;
    if (accepted >= proposed && accepted > 0) {
        b->bursts_seen++;
        b->clean_bursts++;
        uint32_t cap = b->clean_bursts >= 2 ? 256u : 64u;
        b->burst_bet *= 2;
        if (b->burst_bet > cap) b->burst_bet = cap;
        if (b->burst_bet < 16) b->burst_bet = 16;
        b->cooldown = 0;
    } else if (accepted == 0) {
        b->clean_bursts = 0;
        b->burst_bet /= 2;
        if (b->burst_bet < 16) b->burst_bet = 16;
        b->cooldown = 2;
    } else {
        b->clean_bursts = 0;
    }
}
