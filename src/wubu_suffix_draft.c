/* wubu_suffix_draft.c -- EG-73b: corpus suffix drafter with frequency proposal
 * and per-slot acceptance. Strict C11, no third-party code.
 *
 * The EG-73 lookup module (wubu_suffix_spec.c) answers "what follows this
 * suffix?" by copying a matched sequence. A drafter needs two more things:
 * the most likely continuation per slot (frequency, not "the first match we
 * saw") and an online acceptance rate per slot, which is what a verify step
 * uses to decide whether the corpus drafter is worth its cost on this class.
 *
 * Bounds are hard: WUBU_SD_MAX_SEQS ingested sequences, suffixes up to
 * WUBU_SD_MAX_LEN tokens, WUBU_SD_MAX_ENTRIES distinct suffix slots (least
 * used replaced on overflow), WUBU_SD_MAX_NEXT continuations per slot (rarest
 * dropped). An empty corpus proposes nothing; a full corpus still proposes
 * deterministically.
 */
#include "wubu_suffix_draft.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct wubu_suffix_draft {
    int max_seq, max_len, n;
    int seq[WUBU_SD_MAX_SEQ][WUBU_SD_MAX_LEN];
    unsigned char len[WUBU_SD_MAX_SEQ];

    int cap;                        /* power of two */
    int used;
    uint64_t *hash;                 /* 0 = empty slot */
    int *len_slot;
    int (*tok)[WUBU_SD_MAX_LEN];    /* suffix tokens, slot-major */
    int (*next)[WUBU_SD_MAX_NEXT];
    int (*cnt)[WUBU_SD_MAX_NEXT];
};

static uint64_t sd_mix(uint64_t h)
{
    h ^= h >> 33; h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

static uint64_t sd_suffix_hash(const int *tok, int len)
{
    uint64_t h = 1469598103934665603ULL;
    for (int i = 0; i < len; ++i) {
        uint64_t v = (uint64_t)(unsigned)tok[i];
        h ^= v; h *= 1099511628211ULL;
        h ^= v >> 32; h *= 1099511628211ULL;
    }
    return sd_mix(h);
}

static int slot_find(wubu_suffix_draft_t *p, uint64_t h, int len, const int *tok, int create)
{
    size_t mask = (size_t)p->cap - 1;
    size_t i = (size_t)(h & mask);
    for (int probe = 0; probe < p->cap; ++probe, i = (i + 1) & mask) {
        if (p->hash[i] == 0) {
            if (!create) return -1;
            p->hash[i] = h;
            p->len_slot[i] = len;
            if (tok) memcpy(p->tok[i], tok, (size_t)len * sizeof(int));
            p->used++;
            return (int)i;
        }
        if (p->hash[i] == h && p->len_slot[i] == len &&
            memcmp(p->tok[i], tok, (size_t)len * sizeof(int)) == 0)
            return (int)i;
    }
    return -1;
}

static int slot_grow(wubu_suffix_draft_t *p)
{
    if (p->cap >= WUBU_SD_MAX_ENTRIES) return -1;   /* full: evict instead */
    int old_cap = p->cap;
    uint64_t *oh = p->hash;
    int *ol = p->len_slot;
    int (*ot)[WUBU_SD_MAX_LEN] = p->tok;
    int (*on)[WUBU_SD_MAX_NEXT] = p->next;
    int (*oc)[WUBU_SD_MAX_NEXT] = p->cnt;

    int ncap = old_cap ? old_cap * 2 : 64;
    if (ncap > WUBU_SD_MAX_ENTRIES) ncap = WUBU_SD_MAX_ENTRIES;
    uint64_t *nh = calloc((size_t)ncap, sizeof(*nh));
    int *nl = calloc((size_t)ncap, sizeof(*nl));
    int (*nt)[WUBU_SD_MAX_LEN] = calloc((size_t)ncap, sizeof(*nt));
    int (*nn)[WUBU_SD_MAX_NEXT] = calloc((size_t)ncap, sizeof(*nn));
    int (*nc)[WUBU_SD_MAX_NEXT] = calloc((size_t)ncap, sizeof(*nc));
    if (!nh || !nl || !nt || !nn || !nc) {
        free(nh); free(nl); free(nt); free(nn); free(nc);
        return -1;
    }
    for (int i = 0; i < old_cap; ++i) {
        if (oh[i] == 0) continue;
        size_t mask = (size_t)ncap - 1;
        size_t j = (size_t)(oh[i] & mask);
        while (nh[j] != 0) j = (j + 1) & mask;
        nh[j] = oh[i];
        nl[j] = ol[i];
        memcpy(nt[j], ot[i], (size_t)ol[i] * sizeof(int));
        memcpy(nn[j], on[i], sizeof(*on));
        memcpy(nc[j], oc[i], sizeof(*oc));
    }
    free(p->hash); free(p->len_slot); free(p->tok); free(p->next); free(p->cnt);
    p->hash = nh; p->len_slot = nl; p->tok = nt; p->next = nn; p->cnt = nc;
    p->cap = ncap;
    return 0;
}

/* Replace the least-used slot (lowest total count) with a brand-new suffix. */
static int slot_evict_and_insert(wubu_suffix_draft_t *p, uint64_t h, int len,
                                const int *tok, int nxt)
{
    int worst = 0, worst_sum = -1;
    for (int i = 0; i < p->cap; ++i) {
        if (p->hash[i] == 0) { worst = i; worst_sum = -1; break; }
        int sum = 0;
        for (int k = 0; k < WUBU_SD_MAX_NEXT; ++k) sum += p->cnt[i][k];
        if (worst_sum < 0 || sum < worst_sum) { worst_sum = sum; worst = i; }
    }
    if (worst_sum > 0) {   /* full: overwrite the least-used slot */
        p->hash[worst] = h;
        p->len_slot[worst] = len;
        memcpy(p->tok[worst], tok, (size_t)len * sizeof(int));
        for (int k = 0; k < WUBU_SD_MAX_NEXT; ++k) { p->next[worst][k] = 0; p->cnt[worst][k] = 0; }
        p->next[worst][0] = nxt;
        p->cnt[worst][0] = 1;
        return 0;
    }
    /* not full: grow and insert */
    if (p->cap == 0) {
        if (slot_grow(p) != 0) return -1;
    } else if (p->used * 10 >= p->cap * 7) {
        if (slot_grow(p) != 0) return -1;
    }
    int slot = slot_find(p, h, len, tok, 1);
    if (slot < 0) return -1;
    p->next[slot][0] = nxt;
    p->cnt[slot][0] = 1;
    return 0;
}

wubu_suffix_draft_t *wubu_sd_create(int max_seq, int max_len)
{
    wubu_suffix_draft_t *p;
    if (max_seq < 1 || max_seq > WUBU_SD_MAX_SEQ ||
        max_len < 2 || max_len > WUBU_SD_MAX_LEN) return NULL;
    p = (wubu_suffix_draft_t *)calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->max_seq = max_seq;
    p->max_len = max_len;
    p->tok = calloc(WUBU_SD_MAX_ENTRIES, sizeof(*p->tok));
    p->next = calloc(WUBU_SD_MAX_ENTRIES, sizeof(*p->next));
    p->cnt = calloc(WUBU_SD_MAX_ENTRIES, sizeof(*p->cnt));
    if (!p->tok || !p->next || !p->cnt) { wubu_sd_free(p); return NULL; }
    return p;
}

void wubu_sd_free(wubu_suffix_draft_t *p)
{
    if (!p) return;
    free(p->tok); free(p->next); free(p->cnt);
    free(p->hash); free(p->len_slot);
    free(p);
}

int wubu_sd_ingest(wubu_suffix_draft_t *p, const int *tokens, int n)
{
    if (!p || !tokens || n < 2) return -1;
    /* Ring of sequences: overwrite the oldest slot instead of memmoving rows.
     * (The old row-shift read past the fixed sequence array once the ring
     * wrapped -- ASAN heap-buffer-overflow in the EG-73b gate.) */
    int keep = n < p->max_len ? n : p->max_len;
    int slot = p->n % p->max_seq;
    memcpy(p->seq[slot], tokens + (n - keep), (size_t)keep * sizeof(int));
    p->len[slot] = (unsigned char)keep;
    if (p->n < p->max_seq) p->n++;
    int base = slot;

    /* every (suffix, next) pair where the next token exists inside the sequence */
    for (int i = 1; i < keep; ++i) {
        int maxL = i < p->max_len ? i : p->max_len;
        for (int L = 2; L <= maxL; ++L) {
        const int *suf = p->seq[base] + (i - L);
        int nxt = p->seq[base][i];
        uint64_t h = sd_suffix_hash(suf, L);
        int slot_idx = slot_find(p, h, L, suf, 0);
        if (slot_idx < 0) {
            if (p->used >= WUBU_SD_MAX_ENTRIES) {
                if (slot_evict_and_insert(p, h, L, suf, nxt) != 0) return -1;
                continue;
            }
            if (p->cap < WUBU_SD_MAX_ENTRIES &&
                (p->cap == 0 || p->used * 10 >= p->cap * 7)) {
                if (slot_grow(p) != 0) return -1;
            }
            /* insert into an existing empty slot when the table is at its
             * entry cap but not full; never grow past the cap */
            slot_idx = slot_find(p, h, L, suf, 1);
            if (slot_idx < 0) return -1;
        }
        int k;
        for (k = 0; k < WUBU_SD_MAX_NEXT; ++k)
            if (p->next[slot_idx][k] == nxt) break;
        if (k == WUBU_SD_MAX_NEXT) {            /* full: drop the rarest */
            int worst = 0;
            for (int j = 1; j < WUBU_SD_MAX_NEXT; ++j)
                if (p->cnt[slot_idx][j] < p->cnt[slot_idx][worst]) worst = j;
            p->next[slot_idx][worst] = nxt;
            p->cnt[slot_idx][worst] = 1;
        } else {
            p->cnt[slot_idx][k]++;
        }
        }
    }
    return 0;
}

int wubu_sd_corpus_count(const wubu_suffix_draft_t *p)
{
    return p ? p->n : -1;
}

int wubu_sd_slots(const wubu_suffix_draft_t *p)
{
    return p ? p->used : -1;
}

int wubu_sd_propose(const wubu_suffix_draft_t *p, const int *ctx, int n_ctx,
                   int *out, int max_out)
{
    if (!p || !ctx || !out || max_out < 1 || max_out > WUBU_SD_MAX_OUT) return -1;
    if (n_ctx < 2 || p->cap == 0) return 0;

    int W = p->max_len + max_out;
    int win[WUBU_SD_MAX_LEN + WUBU_SD_MAX_OUT];
    int n0 = n_ctx < W ? n_ctx : W;
    memcpy(win, ctx + (n_ctx - n0), (size_t)n0 * sizeof(int));

    int cur = n0, produced = 0;
    while (produced < max_out && cur >= 2) {
        int Lmax = cur < p->max_len ? cur : p->max_len;
        int slot = -1;
        /* longest matching suffix wins; keep scanning down on a miss */
        for (int L = Lmax; L >= 2; --L) {
            const int *suf = win + (cur - L);
            uint64_t h = sd_suffix_hash(suf, L);
            size_t mask = (size_t)p->cap - 1;
            size_t i = (size_t)(h & mask);
            for (int probe = 0; probe < p->cap; ++probe, i = (i + 1) & mask) {
                if (p->hash[i] == 0) break;
                if (p->hash[i] == h && p->len_slot[i] == L &&
                    memcmp(p->tok[i], suf, (size_t)L * sizeof(int)) == 0) { slot = (int)i; break; }
            }
            if (slot >= 0) break;
        }
        if (slot < 0) break;
        int best = -1, bestc = -1;
        for (int k = 0; k < WUBU_SD_MAX_NEXT; ++k) {
            if (p->cnt[slot][k] > bestc ||
                (p->cnt[slot][k] == bestc && p->next[slot][k] < best)) {
                bestc = p->cnt[slot][k];
                best = p->next[slot][k];
            }
        }
        if (best < 0) break;
        win[cur++] = best;
        out[produced++] = best;
    }
    return produced;
}

unsigned long long wubu_sd_bytes(const wubu_suffix_draft_t *p)
{
    if (!p) return 0;
    return (unsigned long long)p->used * (sizeof(uint64_t) + sizeof(int) * 2 +
            (size_t)WUBU_SD_MAX_LEN * sizeof(int) +
            (size_t)WUBU_SD_MAX_NEXT * sizeof(int) * 2) +
           (unsigned long long)p->n * (size_t)WUBU_SD_MAX_LEN * sizeof(int);
}

void wubu_acc_init(wubu_suffix_acc_t *a)
{
    if (!a) return;
    memset(a, 0, sizeof(*a));
}

void wubu_acc_note(wubu_suffix_acc_t *a, int slot, int accepted)
{
    if (!a || slot < 0 || slot >= WUBU_SD_MAX_OUT) return;
    a->proposed[slot]++;
    if (accepted) a->accepted[slot]++;
    if (!a->have[slot]) {
        a->ema[slot] = accepted ? 1.0f : 0.0f;
        a->have[slot] = 1;
    } else {
        const float alpha = 0.25f;
        float rate = a->proposed[slot] ? (float)a->accepted[slot] / (float)a->proposed[slot] : 0.0f;
        a->ema[slot] = (1.0f - alpha) * a->ema[slot] + alpha * rate;
    }
}

float wubu_acc_rate(const wubu_suffix_acc_t *a, int slot)
{
    if (!a || slot < 0 || slot >= WUBU_SD_MAX_OUT || !a->have[slot]) return -1.0f;
    return a->ema[slot];
}

double wubu_acc_overall(const wubu_suffix_acc_t *a)
{
    if (!a) return -1.0;
    long long p = 0, ac = 0;
    for (int i = 0; i < WUBU_SD_MAX_OUT; ++i) { p += a->proposed[i]; ac += a->accepted[i]; }
    return p > 0 ? (double)ac / (double)p : -1.0;
}