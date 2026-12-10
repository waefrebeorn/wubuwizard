/* Gate for wubu_edit_burst: n-gram find, cursor continuation, AIMD sizing.
 * Slermed test of the DankAttn burst proposer semantics. */
#include <stdio.h>
#include <string.h>
#include "wubu_edit_burst.h"

static int fails = 0, total = 0;
#define CHECK(cond, msg) do { total++; if (!(cond)) { fails++; printf("FAIL: %s\n", msg); } } while (0)

int main(void) {
    /* file tokens: "alpha beta gamma delta epsilon zeta eta theta" as ids */
    static const uint32_t file[] = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21};
    wubu_edit_burst b;
    wubu_edit_burst_init(&b);

    /* empty proposer finds nothing */
    const uint32_t *span = NULL; uint32_t span_len = 0;
    wubu_burst_match m = wubu_edit_burst_find(&b, file, 3, &span, &span_len);
    CHECK(m.src == WUBU_BURST_SRC_NONE, "empty: no match");

    /* set prediction (apply mode), then query with a tail from the file */
    CHECK(wubu_edit_burst_set_prediction(&b, file, 12, 1) == 0, "set_prediction ok");
    const uint32_t tail1[3] = {11, 12, 13};      /* beta gamma delta -> continuation epsilon... */
    m = wubu_edit_burst_find(&b, tail1, 3, &span, &span_len);
    CHECK(m.src == WUBU_BURST_SRC_PRED, "pred match src");
    CHECK(m.pos == 4, "pred match pos == 4 (after delta)");
    CHECK(span && span[0] == 14 && span[1] == 15, "span continues epsilon zeta");
    CHECK(span_len >= 2, "span_len >= 2");

    /* accept 2 tokens -> cursor advances to pos 6; next find uses cursor */
    wubu_edit_burst_on_accept(&b, &m, 2);
    CHECK(b.cursor_pos == 6, "cursor advanced to 6");
    const uint32_t tail2[3] = {14, 15, 16};
    m = wubu_edit_burst_find(&b, tail2, 3, &span, &span_len);
    CHECK(m.src == WUBU_BURST_SRC_PRED && m.pos == 7, "cursor continuation pos 7");
    CHECK(m.fwd_hit, "cursor fast path fwd_hit");

    /* unknown tail -> no match */
    const uint32_t tail3[3] = {99, 98, 97};
    m = wubu_edit_burst_find(&b, tail3, 3, &span, &span_len);
    CHECK(m.src == WUBU_BURST_SRC_NONE, "unknown tail: none");

    /* short tail (< N) -> no match */
    m = wubu_edit_burst_find(&b, tail1, 2, &span, &span_len);
    CHECK(m.src == WUBU_BURST_SRC_NONE, "short tail: none");

    /* AIMD: clean accept grows burst_bet; reject shrinks + cooldown */
    b.burst_bet = 32; b.clean_bursts = 0;
    wubu_burst_match mm = { WUBU_BURST_SRC_PRED, 4, 8, 0 };
    wubu_edit_burst_on_accept(&b, &mm, 8);
    CHECK(b.burst_bet == 64, "AIMD clean: 32 -> 64");
    wubu_edit_burst_on_accept(&b, &mm, 8);
    CHECK(b.burst_bet == 128, "AIMD second clean (clean>=2 cap 256): 64 -> 128");
    wubu_edit_burst_on_accept(&b, &mm, 0);
    CHECK(b.burst_bet == 64 && b.cooldown == 2, "AIMD reject: halve + cooldown");

    /* rates: pred bucket(>16) starts 0.96, accept EMA toward 1 */
    double r0 = wubu_edit_burst_rate(&b, WUBU_BURST_SRC_PRED, 20);
    CHECK(r0 > 0.95 && r0 <= 1.0, "pred rate sane");
    wubu_edit_burst_update_rate(&b, WUBU_BURST_SRC_PRED, 20, 1);
    double r1 = wubu_edit_burst_rate(&b, WUBU_BURST_SRC_PRED, 20);
    CHECK(r1 > r0, "rate EMA rises on accept");

    /* history sync + truncate */
    static const uint32_t hist[] = {30, 31, 32, 33, 34};
    CHECK(wubu_edit_burst_sync_history(&b, hist, 5) == 0, "sync history ok");
    wubu_edit_burst_truncate_history(&b, 3);
    CHECK(b.idx[1].len == 3, "history truncated to 3");

    /* prediction preferred in apply mode over a shorter history match */
    wubu_edit_burst_clear_all(&b);
    CHECK(wubu_edit_burst_set_prediction(&b, file, 12, 1) == 0, "re-set pred");
    static const uint32_t hist2[] = {11, 12, 13, 77, 78};
    (void)wubu_edit_burst_sync_history(&b, hist2, 5);
    m = wubu_edit_burst_find(&b, tail1, 3, &span, &span_len);
    CHECK(m.src == WUBU_BURST_SRC_PRED, "apply mode prefers prediction buffer");

    wubu_edit_burst_free(&b);
    printf("%s: %d/%d checks passed\n", fails ? "FAIL" : "PASS", total - fails, total);
    return fails ? 1 : 0;
}
