/* wubu_kv_spans.h -- evidence-span grouping + boundary snapping (G16 piece 4 host logic).
 *
 * Slermed from the Lux evidence-refresh span logic: promoted KV blocks are
 * grouped into spans (bridging short intra-passage gaps), then each span is
 * snapped outward to sentence/paragraph boundaries so headings, dates and
 * entity clauses are never sliced in half by the block grid.
 *
 * Byte-text form: the caller supplies the prompt bytes plus tok_beg[]
 * (n_toks+1 offsets, tok_beg[n_toks] = total length). A token is a boundary
 * token when its bytes contain '\n' or end with '.', '?', '!', or the UTF-8
 * forms of 。(U+3002) / ．(U+FF0E) -- the tokenizer-free equivalent of the
 * reference's per-token decode check.
 */
#ifndef WUBU_KV_SPANS_H
#define WUBU_KV_SPANS_H

typedef struct {
    int t0, t1;   /* half-open token span */
} wubu_span_t;

/* Group sorted/unsorted block ids into half-open block spans [(s,e),...):
 * duplicates removed; a gap of <= bridge_gap missing blocks merges when the
 * merged span stays <= max_span_blocks. out has room for cap spans.
 * Returns span count, or -1 on bad args / cap exceeded. */
int wubu_kv_group_spans(const int *block_ids, int n, int bridge_gap,
                        int max_span_blocks, wubu_span_t *out, int cap);

/* Snap [t0,t1) outward to boundaries within halo tokens each side, clamped
 * to [min_t, max_t]. Backward: nearest boundary token before t0 sets the
 * start AFTER it; forward: nearest boundary token at/after t1 sets the end
 * AFTER it. No boundary within halo -> clamped to t0-halo / t1+halo limits
 * (matching the reference's lo_lim/hi_lim fallthrough). Returns 0/-1. */
int wubu_kv_snap_span(const char *text, const int *tok_beg, int n_toks,
                      int t0, int t1, int min_t, int max_t, int halo,
                      int *out_t0, int *out_t1);

#endif /* WUBU_KV_SPANS_H */
