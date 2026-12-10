/* test_kv_spans.c -- gates for span grouping + boundary snapping:
 * bridge/cap merge rules, dedupe+sort, snap to \n and sentence ends
 * (incl. U+3002), halo clamping, fallthrough to limits. */
#include "wubu_kv_spans.h"

#include <stdio.h>
#include <string.h>

static int g_pass, g_fail;
#define CHECK(cond, ...) do { \
    if (cond) { ++g_pass; } else { ++g_fail; \
        fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } \
} while (0)

static void check_group(const char *tag, const int *ids, int n, int bridge, int maxspan,
                        const wubu_span_t *want, int want_n)
{
    wubu_span_t out[16];
    const int got = wubu_kv_group_spans(ids, n, bridge, maxspan, out, 16);
    CHECK(got == want_n, "%s: count %d want %d", tag, got, want_n);
    if (got == want_n)
        for (int i = 0; i < want_n; ++i)
            CHECK(out[i].t0 == want[i].t0 && out[i].t1 == want[i].t1,
                  "%s: span%d (%d,%d) want (%d,%d)", tag, i, out[i].t0, out[i].t1, want[i].t0, want[i].t1);
}

int main(void)
{
    /* grouping: contiguous merges always; gaps merge iff <= bridge AND span <= cap */
    {
        const int ids[] = { 0, 1, 2, 5, 6, 20 };
        const wubu_span_t want[] = { {0, 7}, {20, 21} };
        check_group("bridge2", ids, 6, 2, 12, want, 2);   /* gap of 2 (3,4) bridged; 20 split */
        const wubu_span_t want1[] = { {0, 3}, {5, 7}, {20, 21} };
        check_group("bridge1", ids, 6, 1, 12, want1, 3);  /* gap of 2 > bridge 1 -> split */
        /* unsorted + duplicates behave identically */
        const int ids2[] = { 20, 5, 1, 5, 0, 2, 6, 1 };
        check_group("unsorted-dup", ids2, 8, 2, 12, want, 2);
        /* contiguous run merges regardless of cap (cap gates only bridged gaps) */
        const int ids3[] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13 };
        const wubu_span_t want3[] = { {0, 14} };
        check_group("contiguous-cap", ids3, 14, 10, 8, want3, 1);
        /* cap splits bridged merges: {0,2,4,6,8,10} bridge1 cap5 -> (0,5),(6,11) */
        const int ids4[] = { 0, 2, 4, 6, 8, 10 };
        const wubu_span_t want4[] = { {0, 5}, {6, 11} };
        check_group("cap-split", ids4, 6, 1, 5, want4, 2);
        /* empty + bad args */
        wubu_span_t out[4];
        CHECK(wubu_kv_group_spans(ids, 0, 5, 12, out, 4) == 0, "empty -> 0 spans");
        CHECK(wubu_kv_group_spans(NULL, 3, 5, 12, out, 4) == -1, "NULL ids declines");
        CHECK(wubu_kv_group_spans(ids, 6, -1, 12, out, 4) == -1, "negative bridge declines");
    }

    /* snapping: text laid out as fixed 3-byte tokens for exact offsets */
    {
        /* tokens: "ab\n" "cd." "ef " "gh\n" "ij " "kl." "mn " "op " */
        const char *text = "ab\ncd.ef gh\nij kl.mn op ";
        const int beg[] = { 0, 3, 6, 9, 12, 15, 18, 21, 24 };
        const int n = 8;
        int t0, t1;
        /* backward from 4: token3 "gh\n" is boundary -> start at 4 stays 4;
           forward from 6: token6 "mn " no, token7 "op " no -> hi_lim */
        CHECK(wubu_kv_snap_span(text, beg, n, 4, 6, 0, 8, 36, &t0, &t1) == 0, "snap1 rc");
        CHECK(t0 == 4 && t1 == 8, "snap1 (%d,%d) want (4,8)", t0, t1);
        /* backward from 6: token5 "kl." boundary -> start 6 */
        CHECK(wubu_kv_snap_span(text, beg, n, 6, 7, 0, 8, 36, &t0, &t1) == 0, "snap2 rc");
        CHECK(t0 == 6 && t1 == 8, "snap2 (%d,%d) want (6,8)", t0, t1);
        /* backward from 5: token4 "ij " no ... token3 "gh\n" yes -> start 4 */
        CHECK(wubu_kv_snap_span(text, beg, n, 5, 6, 0, 8, 36, &t0, &t1) == 0, "snap3 rc");
        CHECK(t0 == 4, "snap3 t0=%d want 4", t0);
        /* halo=1: backward from 5 checks token4 only (no) -> lo_lim=4; fwd from 6 checks token6 -> hi=7 */
        CHECK(wubu_kv_snap_span(text, beg, n, 5, 6, 0, 8, 1, &t0, &t1) == 0, "snap-halo rc");
        CHECK(t0 == 4 && t1 == 7, "snap-halo (%d,%d) want (4,7)", t0, t1);
        /* halo=0: identity */
        CHECK(wubu_kv_snap_span(text, beg, n, 5, 6, 0, 8, 0, &t0, &t1) == 0 && t0 == 5 && t1 == 6, "halo0 identity");
        /* min_t clamp: backward from 5 with min_t=5 cannot cross */
        CHECK(wubu_kv_snap_span(text, beg, n, 5, 6, 5, 8, 36, &t0, &t1) == 0 && t0 == 5, "min_t clamp t0=%d", t0);
        /* bad args */
        CHECK(wubu_kv_snap_span(text, beg, n, 6, 5, 0, 8, 36, &t0, &t1) == -1, "t1<t0 declines");
        CHECK(wubu_kv_snap_span(NULL, beg, n, 5, 6, 0, 8, 36, &t0, &t1) == -1, "NULL text declines");
    }

    /* U+3002 (。) sentence end: token bytes end E3 80 82 */
    {
        const unsigned char tb[] = { 'a', 'b', 0xE3, 0x80, 0x82, 'c', 'd', 'e' };
        const char *text = (const char *) tb;
        const int beg[] = { 0, 5, 8 };
        int t0, t1;
        CHECK(wubu_kv_snap_span(text, beg, 2, 1, 2, 0, 2, 36, &t0, &t1) == 0, "u3002 rc");
        CHECK(t0 == 1 && t1 == 2, "u3002 (%d,%d) want (1,2): backward sees token0 boundary -> start 1", t0, t1);
    }

    printf("test_kv_spans: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail != 0;
}
