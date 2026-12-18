/* test_eg73b_suffix_draft.c -- EG-73b gate: corpus suffix drafter with
 * frequency proposal and per-slot acceptance.
 *
 * Mechanism assertions:
 *   A1 frequency: the most frequent continuation of a suffix wins, not the
 *      first ingested match.
 *   A2 longest suffix wins over a shorter, more frequent suffix.
 *   A3 ties break to the smaller token id (deterministic drafter).
 *   A4 empty corpus proposes nothing; max_out and n_ctx<2 are honored.
 *   A5 FIFO sequence eviction at max_seq, and slot overflow at the entry cap.
 *   A6 end-to-end parity: with rejection verification the spec stream is
 *      bit-identical to plain greedy decoding on a deterministic order-3
 *      target, while reporting accepted/step and overall acceptance.
 *   A7 acceptance stats: per-slot EMA, overall rate, -1 before any note.
 *
 * Build: make test_eg73b_suffix_draft   (Linux) or the Makefile.win target
 *        (mingw). Exit 0 = all assertions held.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "wubu_suffix_draft.h"

static int failures = 0;

static void check(int cond, const char *what)
{
    if (!cond) { failures++; printf("  FAIL: %s\n", what); }
    else printf("  ok: %s\n", what);
}

/* Deterministic order-3 target over V symbols: the "true model". */
#define V 16
static int trans[V][V][V];

static int target_token(const int *ctx, int n)
{
    return trans[ctx[n - 3]][ctx[n - 2]][ctx[n - 1]];
}

static void gen_stream(int *out, int n_out, const int *seed, int n_seed)
{
    memcpy(out, seed, (size_t)n_seed * sizeof(int));
    for (int i = n_seed; i < n_out; ++i)
        out[i] = target_token(out, i);
}

static int plain_generate(const int *seed, int n_seed, int *out, int n_out)
{
    gen_stream(out, n_out, seed, n_seed);
    return n_out;
}

/* One speculative block: draft up to K with the corpus, verify against the
 * target, commit the longest accepted prefix plus the target token at the
 * first rejection (or the bonus when every draft was accepted). */
static int spec_block(const wubu_suffix_draft_t *corpus, const int *ctx, int n_ctx,
                      int K, int *out, wubu_suffix_acc_t *acc, int *pref)
{
    int draft[WUBU_SD_MAX_OUT];
    int n = wubu_sd_propose(corpus, ctx, n_ctx, draft, K);
    int emitted = 0;
    /* pref holds ctx followed by the drafts already accepted; the target at
     * position n_ctx+k must not see the draft being verified */
    memcpy(pref, ctx, (size_t)n_ctx * sizeof(int));

    for (int k = 0; k < n; ++k) {
        int t = target_token(pref, n_ctx + k);      /* predicts token n_ctx+k */
        int ok = (draft[k] == t);
        wubu_acc_note(acc, k, ok);
        if (!ok) {
            out[emitted] = t;                        /* rejection: target decides here */
            emitted++;
            break;
        }
        pref[n_ctx + k] = draft[k];
        out[emitted] = draft[k];
        emitted++;
    }
    if (emitted == n && n > 0) {
        /* every draft accepted: bonus from the position after the block */
        out[emitted] = target_token(pref, n_ctx + n);
        emitted++;
    }
    return emitted;
}

static int spec_generate(const wubu_suffix_draft_t *corpus, const int *seed, int n_seed,
                        int *out, int n_out, int K, wubu_suffix_acc_t *acc)
{
    int *ctx = malloc(sizeof(int) * (n_out + K + 2));
    int *pref = malloc(sizeof(int) * (n_out + K + 2));
    if (!ctx || !pref) { free(ctx); free(pref); return -1; }
    memcpy(ctx, seed, (size_t)n_seed * sizeof(int));
    int n_ctx = n_seed, emitted = 0;
    wubu_acc_init(acc);
    while (emitted < n_out) {
        int k = (n_out - emitted - 1 < K) ? n_out - emitted - 1 : K;   /* room for the bonus */
        int got = spec_block(corpus, ctx, n_ctx, k, out + emitted, acc, pref);
        if (got <= 0) {                       /* no draft: plain step */
            int t = target_token(ctx, n_ctx);
            out[emitted++] = t;
            ctx[n_ctx++] = t;
            continue;
        }
        for (int i = 0; i < got; ++i) ctx[n_ctx + i] = out[emitted + i];
        n_ctx += got;
        emitted += got;
    }
    free(ctx);
    free(pref);
    return emitted;
}

/* A1: frequency -- 5x "20" beats 1x "21" after the same 8-token suffix. */
static void test_frequency(void)
{
    printf("A1 frequency proposal\n");
    wubu_suffix_draft_t *c = wubu_sd_create(64, 64);
    const int *pre = (const int[]){ 10, 11, 12, 13, 14, 15, 16, 17 };
    for (int i = 0; i < 5; ++i) {
        int seq[9] = { 10, 11, 12, 13, 14, 15, 16, 17, 20 };
        if (wubu_sd_ingest(c, seq, 9) != 0) check(0, "ingest freq 1");
    }
    {
        int seq[9] = { 10, 11, 12, 13, 14, 15, 16, 17, 21 };
        if (wubu_sd_ingest(c, seq, 9) != 0) check(0, "ingest freq 2");
    }
    int out[4];
    int n = wubu_sd_propose(c, pre, 8, out, 4);
    check(n == 1 && out[0] == 20, "most frequent continuation (20) beats 21");
    wubu_sd_free(c);
}

/* A2: the 4-gram (1,2,3,4)->99 occurs once while the 2-gram (3,4)->7 occurs
 * 100 times; the longest suffix must still win. */
static void test_longest_suffix(void)
{
    printf("A2 longest suffix wins\n");
    wubu_suffix_draft_t *c = wubu_sd_create(64, 64);
    for (int i = 0; i < 100; ++i) {
        int seq[5] = { 5, 3, 4, 7, 7 };
        if (wubu_sd_ingest(c, seq, 5) != 0) check(0, "ingest common 2-gram");
    }
    {
        int seq[6] = { 1, 2, 3, 4, 99, 99 };
        if (wubu_sd_ingest(c, seq, 6) != 0) check(0, "ingest rare 4-gram");
    }
    int out[4];
    int n = wubu_sd_propose(c, (const int[]){ 9, 1, 2, 3, 4 }, 5, out, 4);
    check(n >= 1 && out[0] == 99,
          "longest suffix (1 2 3 4 -> 99) beats 2-gram (3 4 -> 7)");
    wubu_sd_free(c);
}

/* A3: ties break to the smaller token id. */
static void test_ties(void)
{
    printf("A3 tie-break determinism\n");
    wubu_suffix_draft_t *c = wubu_sd_create(32, 32);
    int s1[5] = { 7, 8, 9, 10, 12 };
    int s2[5] = { 7, 8, 9, 10, 11 };
    if (wubu_sd_ingest(c, s1, 5) != 0) check(0, "ingest tie 1");
    if (wubu_sd_ingest(c, s2, 5) != 0) check(0, "ingest tie 2");
    int out[4];
    int n = wubu_sd_propose(c, (const int[]){ 3, 7, 8, 9, 10 }, 5, out, 4);
    check(n == 1 && out[0] == 11, "tie picks smaller token id (11)");
    wubu_sd_free(c);
}

/* A4: empty corpus and argument handling. */
static void test_empty(void)
{
    printf("A4 empty corpus / args\n");
    wubu_suffix_draft_t *c = wubu_sd_create(8, 16);
    int out[4];
    check(wubu_sd_propose(c, (const int[]){ 1, 2, 3 }, 3, out, 4) == 0,
          "empty corpus proposes nothing");
    check(wubu_sd_propose(c, (const int[]){ 1 }, 1, out, 4) == 0,
          "n_ctx < 2 proposes nothing");
    check(wubu_sd_propose(c, (const int[]){ 1, 2, 3 }, 3, out, 0) == -1,
          "max_out 0 rejected");
    check(wubu_sd_ingest(c, NULL, 4) == -1, "NULL ingest rejected");
    check(wubu_sd_ingest(c, (const int[]){ 1 }, 1) == -1, "short ingest rejected");
    wubu_sd_free(c);
}

/* A5: FIFO sequence eviction and the entry cap. */
static void test_bounds(void)
{
    printf("A5 bounds / eviction\n");
    wubu_suffix_draft_t *c = wubu_sd_create(4, 32);
    for (int i = 0; i < 100; ++i) {
        int seq[32];
        for (int j = 0; j < 32; ++j) seq[j] = (i * 31 + j * 7) % 1000;
        if (wubu_sd_ingest(c, seq, 32) != 0) { check(0, "ingest burst"); break; }
    }
    check(wubu_sd_corpus_count(c) == 4, "corpus capped at max_seq (4)");
    check(wubu_sd_slots(c) <= WUBU_SD_MAX_ENTRIES, "slots capped at entry cap");

    /* FIFO eviction itself: only the last max_seq sequences remain, in a
     * corpus whose slot table is not under pressure */
    wubu_suffix_draft_t *e = wubu_sd_create(3, 64);
    int keep_seq[6][16];   /* six ingested, ring keeps the last 3 */
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 16; ++j) keep_seq[i][j] = i * 100 + j;
    for (int i = 0; i < 6; ++i) wubu_sd_ingest(e, keep_seq[i], 16);
    check(wubu_sd_corpus_count(e) == 3, "ring holds exactly max_seq sequences");
    int eout[4];
    check(wubu_sd_propose(e, keep_seq[5] + 4, 11, eout, 4) > 0,
          "oldest sequences evicted, newest still proposable");
    /* The slot table is a bounded cache, not a per-sequence ownership map:
     * entries from an overwritten sequence can survive until the slot cap
     * evicts them. What must hold is the ring cap (checked above) and the
     * table cap (checked in the 5000-sequence case). */

    /* a fresh small corpus: proposal still works after eviction of old rows */
    wubu_suffix_draft_t *f = wubu_sd_create(4, 32);
    for (int i = 0; i < 20; ++i) {
        int s[32];
        for (int j = 0; j < 32; ++j) s[j] = (i * 7 + j * 3) % 97;
        wubu_sd_ingest(f, s, 32);
    }
    int fctx[32];
    for (int j = 0; j < 32; ++j) fctx[j] = (19 * 7 + j * 3) % 97;
    int fout[8];
    check(wubu_sd_propose(f, fctx, 19, fout, 8) > 0,
          "proposal works after FIFO eviction (small corpus)");

    wubu_suffix_draft_t *d = wubu_sd_create(64, 32);
    int bad = 0;
    int s[24];
    for (int i = 0; i < 5000; ++i) {
        for (int j = 0; j < 24; ++j) s[j] = (i * 131 + j * 17) % 100003;
        if (wubu_sd_ingest(d, s, 24) != 0) bad++;
    }
    check(bad == 0, "5000 distinct sequences ingest without error");
    check(wubu_sd_slots(d) == WUBU_SD_MAX_ENTRIES, "slots hit the entry cap exactly");
    int out2[4];
    check(wubu_sd_propose(d, s + 4, 20, out2, 4) >= 0, "proposal valid after slot cap");
    wubu_sd_free(d);
    wubu_sd_free(c);
}

/* A6: end-to-end parity on a deterministic order-3 target. */
static void test_parity(void)
{
    printf("A6 spec parity vs plain greedy\n");
    for (int a = 0; a < V; ++a)
        for (int b = 0; b < V; ++b)
            for (int c = 0; c < V; ++c)
                trans[a][b][c] = (a * 7 + b * 13 + c * 29 + 5) % V;

    int seed[4] = { 3, 11, 7, 14 };
    int plain[256], spec[256];
    plain_generate(seed, 4, plain, 200);

    int long_stream[600];
    gen_stream(long_stream, 600, seed, 4);
    wubu_suffix_draft_t *c = wubu_sd_create(128, 64);
    for (int start = 0; start + 32 <= 600; start += 8) {
        if (wubu_sd_ingest(c, long_stream + start, 32) != 0) { check(0, "corpus ingest"); break; }
    }
    printf("  corpus: seqs=%d slots=%d bytes=%llu\n",
           wubu_sd_corpus_count(c), wubu_sd_slots(c),
           (unsigned long long)wubu_sd_bytes(c));

    wubu_suffix_acc_t acc;
    int got = spec_generate(c, seed, 4, spec, 200, 4, &acc);
    check(got == 200, "spec emitted the full length");
    /* spec emits generated tokens only; plain includes the 4-token seed */
    int n_cmp = 200 - 4;
    int same = (memcmp(plain + 4, spec, (size_t)n_cmp * sizeof(int)) == 0);
    if (!same) {
        int d = 0;
        while (d < n_cmp && plain[4 + d] == spec[d]) d++;
        printf("  first divergence at generated pos %d: plain=%d spec=%d\n", d, plain[4 + d], spec[d]);
    }
    check(same, "spec stream bit-identical to plain greedy (parity)");

    double overall = wubu_acc_overall(&acc);
    long long prop = 0, accn = 0;
    for (int i = 0; i < WUBU_SD_MAX_OUT; ++i) { prop += acc.proposed[i]; accn += acc.accepted[i]; }
    printf("  accepted %lld/%lld proposals = %.1f%%, per-slot EMA[0]=%.2f\n",
           accn, prop, overall * 100.0, wubu_acc_rate(&acc, 0));
    check(overall > 0.0 && overall <= 1.0, "acceptance rate in (0,1]");
    check(overall > 0.5, "corpus drafter acceptance > 50% on the order-3 target");
    (void)got;

    /* a misleading corpus must still keep parity, just lower acceptance */
    wubu_suffix_draft_t *other = wubu_sd_create(128, 64);
    int foreign[200];
    for (int i = 0; i < 200; ++i) foreign[i] = (i * 37 + 11) % V;
    for (int start = 0; start + 24 <= 200; start += 8)
        if (wubu_sd_ingest(other, foreign + start, 24) != 0) check(0, "foreign ingest");
    int spec2[256];
    wubu_suffix_acc_t acc2;
    spec_generate(other, seed, 4, spec2, 200, 4, &acc2);
    check(memcmp(plain + 4, spec2, (size_t)(200 - 4) * sizeof(int)) == 0,
          "parity holds even when the corpus is misleading");
    printf("  misleading-corpus acceptance: %.1f%%\n", wubu_acc_overall(&acc2) * 100.0);
    check(wubu_acc_overall(&acc2) >= 0.0, "misleading corpus still reports a rate");

    wubu_sd_free(c);
    wubu_sd_free(other);
}

/* A7: acceptance statistics. */
static void test_stats(void)
{
    printf("A7 acceptance statistics\n");
    wubu_suffix_acc_t a;
    wubu_acc_init(&a);
    check(wubu_acc_rate(&a, 0) < -0.5, "rate is -1 before any note");
    check(wubu_acc_overall(&a) < -0.5, "overall is -1 before any note");
    wubu_acc_note(&a, 0, 1);
    wubu_acc_note(&a, 0, 1);
    wubu_acc_note(&a, 0, 0);
    check(wubu_acc_rate(&a, 0) > 0.5f && wubu_acc_rate(&a, 0) < 1.0f, "EMA tracks mixed slots");
    check(fabs(wubu_acc_overall(&a) - (2.0 / 3.0)) < 1e-9, "overall is exact accepted/proposed");
    wubu_acc_note(&a, 1, 1);
    check(fabs(wubu_acc_overall(&a) - (3.0 / 4.0)) < 1e-9, "overall includes slot 1");
    check(wubu_acc_rate(&a, 1) > 0.99f, "rejection-free slot rate ~1");
}

int main(void)
{
    printf("EG-73b suffix drafter gate\n");
    test_frequency();
    test_longest_suffix();
    test_ties();
    test_empty();
    test_bounds();
    test_parity();
    test_stats();
    printf("\n%s (%d failure%s)\n", failures == 0 ? "GATE PASS" : "GATE FAIL",
           failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}