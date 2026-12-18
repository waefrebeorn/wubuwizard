#ifndef WUBU_PLE_H
#define WUBU_PLE_H

/* PLE -- Qwen4's per-layer embedding, applied to layer 1 only (`qwen4exp.ple.layers = [1]`).
 *
 * Two things here are not ordinary arithmetic and are the reason this is a module rather than a few lines in the layer:
 *
 *  1. The input is a *host-side n-gram hash*, not the token embedding. For each token the graph is handed `n_heads` row indices
 *     (8 per n-gram length, lengths 2..ngram), each into its own vocabulary slice of one shared table, and gathers those rows.
 *     The window's predecessors come from the sequence cache; a missing predecessor reads as EOS and an EOS cuts the window.
 *  2. The conv is causal and *dilated by the n-gram size*, so it needs the last (kern-1)*dilation normalised vectors, which is
 *     state carried across tokens -- not something a per-token function can recover on its own.
 *
 * Verified bit-exact against llama.cpp's ple_embd for all 16 heads, and 1e-5 on the four gate scalars.
 */

#include <stddef.h>
#include <stdint.h>

#define PLE_EOS_UNSET (-1)   /* no predecessor available */

typedef struct {
    int n_embd, hc, head_dim, n_heads, per_gram, ngram, kern, dilation;
    const float   *w_key, *w_value;            /* [n_embd, hc*n_embd] and [n_embd, n_embd] */
    const float   *w_norm_key, *w_norm_query, *w_norm_conv;   /* [n_embd, hc] each */
    const float   *w_conv1d;                   /* [kern, hc*n_embd], tap-major: w[t + kern*c] */
    const uint8_t *table;                      /* packed rows (IQ4_NL or Q8_0), head_dim elements each */
    size_t         row_bytes;                 /* gguf_raw_size(table_type, head_dim): 18/32 B for IQ4_NL, 34/32 B for Q8_0 */
    int            table_type;                /* GGML_TYPE_IQ4_NL (20) or GGML_TYPE_Q8_0 (8) */
    int64_t        n_rows;
    int32_t        eos_id;
    const uint64_t *mult;                      /* [ngram] */
    const int64_t  *vocab, *offset;            /* [n_heads] */
} wubu_ple_t;

typedef struct {
    float   *conv_hist;      /* n_taps * hc*n_embd, oldest first */
    int      n_taps;
    int      filled;         /* how many taps are valid (== n_taps once warm) */
    int64_t *rows;           /* n_heads, scratch */
    float   *emb, *key, *value, *kn, *qn, *gated, *nrm, *co;   /* scratch */
} wubu_ple_state_t;

int  wubu_ple_state_init(const wubu_ple_t *p, wubu_ple_state_t *st);
void wubu_ple_state_free(wubu_ple_state_t *st);

/* `prev` is the sequence's preceding token ids, oldest first (NULL/n_prev 0 at the sequence start). */
int wubu_ple_hash_rows(const wubu_ple_t *p, const int32_t *prev, int n_prev, int32_t tok, int64_t *rows);

/* out = hidden + gated(value, gate) + silu(conv(norm(gated))) */
int wubu_ple_step(const wubu_ple_t *p, wubu_ple_state_t *st,
                  const int32_t *prev, int n_prev, int32_t tok,
                  const float *hidden, float *out);

/* Plain functions the module owns so the tools can exercise the same code. */
void wubu_ple_group_norm(const float *x, const float *w, int n_embd, int hc, float eps, float *out);
int  wubu_ple_gate(const wubu_ple_t *p, const float *key, const float *query, float *gate_out);

#endif
