#ifndef WUBU_SUFFIX_DRAFT_H
#define WUBU_SUFFIX_DRAFT_H

/* EG-73b: corpus suffix drafter -- frequency proposal + per-slot acceptance.
 *
 * wubu_suffix_spec.c answers "what follows this suffix?" by copying a matched
 * sequence. A drafter needs two more things: the most likely continuation per
 * slot (frequency, not "the first match we saw") and an online acceptance rate
 * per slot, which is what a verify step uses to decide whether the corpus
 * drafter is worth its cost on this sequence class.
 *
 * Bounds are hard and documented: WUBU_SD_MAX_SEQS ingested sequences, each
 * suffix at most WUBU_SD_MAX_LEN tokens, at most WUBU_SD_MAX_ENTRIES distinct
 * suffix slots (oldest replaced on overflow), up to WUBU_SD_MAX_NEXT distinct
 * continuations per slot (rarest dropped). An empty corpus proposes nothing;
 * a full corpus still proposes deterministically.
 */

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WUBU_SD_MAX_SEQ      128
#define WUBU_SD_MAX_LEN      64
#define WUBU_SD_MAX_NEXT     4
#define WUBU_SD_MAX_ENTRIES  2048
#define WUBU_SD_MAX_OUT      8

typedef struct wubu_suffix_draft wubu_suffix_draft_t;

wubu_suffix_draft_t *wubu_sd_create(int max_seq, int max_len);
void wubu_sd_free(wubu_suffix_draft_t *p);

/* Add a finished/request sequence. Returns 0, or -1 on bad args / OOM.
 * Oldest sequences are evicted first (FIFO). */
int wubu_sd_ingest(wubu_suffix_draft_t *p, const int *tokens, int n);

int wubu_sd_corpus_count(const wubu_suffix_draft_t *p);
int wubu_sd_slots(const wubu_suffix_draft_t *p);

/* Emit up to max_out proposals for the context ctx[0..n_ctx), one token per
 * slot, using the longest matching corpus suffix at each step and its most
 * frequent continuation. Stops at the first position with no corpus match.
 * Returns the number of proposals (0 when nothing matches). Deterministic:
 * ties go to the smaller token id. */
int wubu_sd_propose(const wubu_suffix_draft_t *p, const int *ctx, int n_ctx,
                   int *out, int max_out);

/* Rough live size of the corpus index in bytes (slots + suffix + counters). */
unsigned long long wubu_sd_bytes(const wubu_suffix_draft_t *p);

/* Per-slot acceptance, updated by the verify loop. Slot = position in the
 * proposed block (0-based), not a corpus slot. */
typedef struct {
    long long proposed[WUBU_SD_MAX_OUT];
    long long accepted[WUBU_SD_MAX_OUT];
    float ema[WUBU_SD_MAX_OUT];
    int have[WUBU_SD_MAX_OUT];
} wubu_suffix_acc_t;

void wubu_acc_init(wubu_suffix_acc_t *a);
void wubu_acc_note(wubu_suffix_acc_t *a, int slot, int accepted);
/* EMA acceptance rate for a slot, or -1.0 when it has no proposal yet. */
float wubu_acc_rate(const wubu_suffix_acc_t *a, int slot);
/* Overall accepted/proposed over all slots, or -1.0 when nothing proposed. */
double wubu_acc_overall(const wubu_suffix_acc_t *a);

#ifdef __cplusplus
}
#endif
#endif /* WUBU_SUFFIX_DRAFT_H */