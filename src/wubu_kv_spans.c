/* wubu_kv_spans.c -- see wubu_kv_spans.h. */
#include "wubu_kv_spans.h"

#include <stdlib.h>
#include <string.h>

static int cmp_int(const void *a, const void *b)
{
    const int x = *(const int *) a, y = *(const int *) b;
    return (x > y) - (x < y);
}

int wubu_kv_group_spans(const int *block_ids, int n, int bridge_gap,
                        int max_span_blocks, wubu_span_t *out, int cap)
{
    if (!out || cap < 0 || n < 0 || (n > 0 && !block_ids)) return -1;
    if (n == 0) return 0;
    if (bridge_gap < 0 || max_span_blocks < 1) return -1;
    int *ids = (int *) malloc(sizeof(int) * (size_t) n);
    if (!ids) return -1;
    memcpy(ids, block_ids, sizeof(int) * (size_t) n);
    qsort(ids, (size_t) n, sizeof(int), cmp_int);
    int count = 0;
    int s0 = ids[0], prev = ids[0];
    for (int i = 1; i < n; ++i) {
        const int b = ids[i];
        if (b == prev) continue;   /* dedupe */
        const int gap = b - prev - 1;
        if (gap == 0 || (gap <= bridge_gap && (b + 1 - s0) <= max_span_blocks)) {
            prev = b;
            continue;
        }
        if (count >= cap) { free(ids); return -1; }
        out[count].t0 = s0;
        out[count].t1 = prev + 1;
        ++count;
        s0 = b;
        prev = b;
    }
    free(ids);
    if (count >= cap) return -1;
    out[count].t0 = s0;
    out[count].t1 = prev + 1;
    return count + 1;
}

/* 1 when token i's bytes are a boundary token: contains '\n' or ends with
 * '.', '?', '!', U+3002 (E3 80 82) or U+FF0E (EF BC 8E). */
static int is_boundary_tok(const char *text, int b0, int b1)
{
    if (b1 <= b0) return 0;
    for (int i = b0; i < b1; ++i)
        if (text[i] == '\n') return 1;
    const unsigned char *p = (const unsigned char *) text;
    const unsigned char last = p[b1 - 1];
    if (last == '.' || last == '?' || last == '!') return 1;
    if (b1 - b0 >= 3) {
        const unsigned char *t = p + b1 - 3;
        if (t[0] == 0xE3 && t[1] == 0x80 && t[2] == 0x82) return 1;   /* 。 */
        if (t[0] == 0xEF && t[1] == 0xBC && t[2] == 0x8E) return 1;   /* ． */
    }
    return 0;
}

int wubu_kv_snap_span(const char *text, const int *tok_beg, int n_toks,
                      int t0, int t1, int min_t, int max_t, int halo,
                      int *out_t0, int *out_t1)
{
    if (!text || !tok_beg || n_toks < 0 || !out_t0 || !out_t1) return -1;
    if (min_t < 0 || max_t < min_t || max_t > n_toks || t0 < min_t || t1 > max_t || t1 < t0) return -1;
    if (halo <= 0) { *out_t0 = t0; *out_t1 = t1; return 0; }
    const int lo_lim = t0 - halo > min_t ? t0 - halo : min_t;
    const int hi_lim = t1 + halo < max_t ? t1 + halo : max_t;
    int nt0 = lo_lim;
    for (int pos = t0; pos > lo_lim; --pos) {
        if (is_boundary_tok(text, tok_beg[pos - 1], tok_beg[pos])) { nt0 = pos; break; }
    }
    int nt1 = hi_lim;
    for (int pos = t1; pos < hi_lim; ++pos) {
        if (is_boundary_tok(text, tok_beg[pos], tok_beg[pos + 1])) { nt1 = pos + 1; break; }
    }
    *out_t0 = nt0;
    *out_t1 = nt1;
    return 0;
}
