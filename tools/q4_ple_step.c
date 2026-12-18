// q4_ple_step.c -- run the production PLE module (wubu_ple.c) at one token and compare every stage to the reference.
//
// The earlier tools proved the arithmetic; this proves the shipped module does the same thing, including its state object.
//
// Build: make q4_ple_step
// Usage: ./q4_ple_step <shard1.gguf> <shard2.gguf> <refdir> <token>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "gguf_reader.h"
#include "wubu_ple.h"

#define NE 2048
#define HC 4
#define HCDIM (NE * HC)

static const uint64_t MULT[3] = { 23703573157769ULL, 20109073645365ULL, 8052911324071ULL };
static const int64_t OFF[16] = { 0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
                                 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747 };
static const int64_t VOC[16] = { 10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                                 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339 };

static float bf16(uint16_t h) { uint32_t b = (uint32_t) h << 16; float f; memcpy(&f, &b, sizeof f); return f; }

static float *ld_bf16(gguf_ctx *c, const char *n, int64_t *nn)
{
    gguf_tensor_info *t = gguf_find_tensor(c, n);
    if (!t) { fprintf(stderr, "missing %s\n", n); return NULL; }
    int64_t k = 1; for (int i = 0; i < t->n_dims; ++i) k *= t->dims[i];
    const uint8_t *src = (const uint8_t *) c->data_blob + t->data_offset;
    float *o = malloc((size_t) k * sizeof(float));
    for (int64_t i = 0; i < k; ++i) { uint16_t h; memcpy(&h, src + (size_t) i * 2, 2); o[i] = bf16(h); }
    *nn = k; return o;
}

static float *ld_f32(gguf_ctx *c, const char *n, int64_t *nn)
{
    gguf_tensor_info *t = gguf_find_tensor(c, n);
    if (!t) { fprintf(stderr, "missing %s\n", n); return NULL; }
    int64_t k = 1; for (int i = 0; i < t->n_dims; ++i) k *= t->dims[i];
    float *o = malloc((size_t) k * sizeof(float));
    if (!gguf_read_tensor_f32(c, t, o, k)) { fprintf(stderr, "dequant %s failed\n", n); return NULL; }
    *nn = k; return o;
}

static float *ld_ref(const char *d, const char *n, int64_t *nn)
{
    char p[512]; snprintf(p, sizeof p, "%s/%s.f32", d, n);
    FILE *f = fopen(p, "rb"); if (!f) { fprintf(stderr, "missing %s\n", p); return NULL; }
    fseek(f, 0, SEEK_END); long z = ftell(f); fseek(f, 0, SEEK_SET);
    float *o = malloc((size_t) z);
    if (fread(o, 1, (size_t) z, f) != (size_t) z) { fclose(f); free(o); return NULL; }
    fclose(f); *nn = z / 4; return o;
}

static void cmp(const char *w, const float *a, const float *b, int64_t n)
{
    if (!a || !b) { printf("%-18s (missing)\n", w); return; }
    double sa = 0, sb = 0, sab = 0; float mx = 0;
    for (int64_t i = 0; i < n; ++i) {
        sa += (double) a[i] * a[i]; sb += (double) b[i] * b[i]; sab += (double) a[i] * b[i];
        if (fabsf(a[i] - b[i]) > mx) mx = fabsf(a[i] - b[i]);
    }
    printf("%-18s our_rms=%9.6f ref_rms=%9.6f max|d|=%9.6f cos=%9.6f\n", w,
           sqrt(sa / n), sqrt(sb / n), (double) mx, sab / sqrt(sa * sb + 1e-30));
}

int main(int argc, char **argv)
{
    if (argc < 5) { fprintf(stderr, "usage: %s <shard1> <shard2> <refdir> <token>\n", argv[0]); return 2; }
    gguf_ctx *c1 = gguf_open(argv[1]);
    gguf_ctx *c2 = gguf_open(argv[2]);
    if (!c1 || !c2 || !gguf_buffer_data(c1) || !gguf_buffer_data(c2)) { fprintf(stderr, "gguf open failed\n"); return 2; }

    wubu_ple_t p; memset(&p, 0, sizeof p);
    p.n_embd = NE; p.hc = HC; p.head_dim = 128; p.n_heads = 16; p.per_gram = 8; p.ngram = 3; p.kern = 4; p.dilation = 3;
    p.eos_id = 248044;
    p.mult = MULT; p.vocab = VOC; p.offset = OFF;
    int64_t a = 0, b = 0;
    p.w_key = ld_bf16(c1, "blk.1.ple_key.weight", &a);
    p.w_value = ld_bf16(c1, "blk.1.ple_value.weight", &b);
    if (!p.w_key || !p.w_value || a != HCDIM * (int64_t)(p.head_dim * p.n_heads) || b != (int64_t) NE * (p.head_dim * p.n_heads)) {
        fprintf(stderr, "projection shapes unexpected (%lld, %lld)\n", (long long) a, (long long) b); return 2;
    }
    int64_t x = 0;
    p.w_norm_key = ld_f32(c1, "blk.1.ple_norm_key.weight", &x);
    p.w_norm_query = ld_f32(c1, "blk.1.ple_norm_query.weight", &x);
    p.w_norm_conv = ld_f32(c1, "blk.1.ple_norm_conv.weight", &x);
    p.w_conv1d = ld_f32(c1, "blk.1.ple_conv1d.weight", &x);
    if (!p.w_norm_key || !p.w_norm_query || !p.w_norm_conv || !p.w_conv1d) return 2;

    gguf_tensor_info *tt = gguf_find_tensor(c2, "per_layer_token_embd.weight");
    if (!tt) { fprintf(stderr, "no PLE table\n"); return 2; }
    p.table = (const uint8_t *) c2->data_blob + tt->data_offset;
    p.table_type = tt->ggml_type;
    p.n_rows = tt->dims[1];
    p.row_bytes = gguf_raw_size(tt->ggml_type, tt->dims[0]);

    int64_t nh = 0;
    float *hidden = ld_ref(argv[3], "l_last0", &nh);
    if (!hidden || nh < HCDIM) { fprintf(stderr, "hidden missing/short (n=%lld)\n", (long long) nh); return 2; }
    /* a multi-position dump puts position 0 first; the single-token run has exactly one block */

    /* IN2_PLE_SEQ=<tok2>: a two-token prompt. Position 1's numbers come from the second half of each reference tensor, and
     * reaching them requires the history this module carries -- the n-gram window gets a real predecessor and the dilated
     * conv gets a real tap, neither of which the single-token run can exercise. */
    const char *tok2s = getenv("IN2_PLE_SEQ");

    wubu_ple_state_t st;
    if (!wubu_ple_state_init(&p, &st)) { fprintf(stderr, "state init failed\n"); return 1; }
    float *out = calloc(HCDIM, sizeof(float));
    if (!wubu_ple_step(&p, &st, NULL, 0, (int32_t) strtol(argv[4], NULL, 10), hidden, out)) {
        fprintf(stderr, "ple step failed\n"); return 1;
    }

    if (tok2s) {
        /* a comma-separated continuation: IN2_PLE_SEQ=1001,1002,1003 walks the prompt, one step per token, and compares the
         * LAST position. Only at position >= dilation does the conv read a real history tap (t - (K-1-k)*dil >= 0), so a
         * shorter prompt would pass while the history read was still wrong. */
        int32_t toks[33]; int nt = 0;
        { const char *q = tok2s; while (q && *q && nt < 32) { toks[nt++] = (int32_t) strtol(q, (char **) &q, 10); if (*q == ',') ++q; } }
        int32_t prev[33]; int nprev = 0;
        prev[nprev++] = (int32_t) strtol(argv[4], NULL, 10);
        float *h = ld_ref(argv[3], "l_last0", &nh);
        float *o = calloc(HCDIM, sizeof(float));
        int pos = 1;
        for (int i = 0; i < nt; ++i, ++pos) {
            if ((int64_t) (pos + 1) * HCDIM > nh) { fprintf(stderr, "l_last too short for %d positions\n", pos + 1); return 2; }
            if (!wubu_ple_step(&p, &st, prev, nprev, toks[i], h + (size_t) pos * HCDIM, o)) return 1;
            if (i < nt - 1) prev[nprev++] = toks[i];
        }
        const int last = pos - 1;
        int64_t m1 = 0, m2 = 0, m3 = 0;
        float *e2 = ld_ref(argv[3], "ple_embd0", &m1);
        float *g2 = ld_ref(argv[3], "ple_gated_value0", &m2);
        float *c2 = ld_ref(argv[3], "ple_conv_out0", &m3);
        printf("--- position %d of a %d-token prompt (%d history taps live) ---\n", last, last + 1, (last / p.dilation));
        const int64_t ne1 = (int64_t) p.head_dim * p.n_heads;
        if (e2 && m1 >= (int64_t) (last + 1) * ne1) cmp("ple_embd", st.emb, e2 + (int64_t) last * ne1, ne1);
        if (g2 && m2 >= (int64_t) (last + 1) * HCDIM) cmp("ple_gated", st.gated, g2 + (int64_t) last * HCDIM, HCDIM);
        if (c2 && m3 >= (int64_t) (last + 1) * HCDIM) cmp("ple_conv", st.co, c2 + (int64_t) last * HCDIM, HCDIM);
        return 0;
    }

    int64_t n1 = 0, n2 = 0, n3 = 0;
    cmp("ple_embd",        st.emb,   ld_ref(argv[3], "ple_embd0", &n1), (int64_t) p.head_dim * p.n_heads);   /* 16 heads x 128 */
    cmp("ple_gated_value", st.gated, ld_ref(argv[3], "ple_gated_value0", &n2), HCDIM);
    cmp("ple_conv_out",    st.co,    ld_ref(argv[3], "ple_conv_out0", &n3), HCDIM);
    double ss = 0, sm = 0;
    for (int i = 0; i < HCDIM; ++i) { ss += (double) out[i] * out[i]; sm += (double) (out[i] - hidden[i]); }
    printf("ple_out  rms=%.6f  mean(out-hidden)=%.6f  (hidden + gated + conv)\n", sqrt(ss / HCDIM), sm / HCDIM);
    wubu_ple_state_free(&st);
    return 0;
}
