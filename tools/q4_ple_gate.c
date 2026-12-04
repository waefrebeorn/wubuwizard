// q4_ple_gate.c -- PLE's projections, grouped norms and signed-sqrt sigmoid gate, against llama.cpp's own ple_gate.
//
// PLE's gate is four scalars per token (one per hyper-connection stream), each produced by a 2048-element dot product through two
// grouped norms and a signed square root. That makes it the sharpest single check on this path: a transposed gamma, a norm over the
// wrong axis or a missing scale changes it visibly, while the surrounding 8192-wide tensors would only blur.
//
//   key   = Wkey @ emb                 (8192 = n_embd * hc)
//   query = hidden                     (the residual entering this layer)
//   key   = rms_norm(key, per stream) * w_key[s*n_embd + i]
//   query = rms_norm(query, per stream) * w_query[s*n_embd + i]
//   s     = sum_i key*query / sqrt(n_embd)
//   gate  = sigmoid(sgn(s) * sqrt(max(|s|, 1e-6)))
//   gated[s*n_embd + i] = value[i] * gate[s]
//
// Build: make q4_ple_gate
// Usage: ./q4_ple_gate <shard1.gguf> <refdir>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "gguf_reader.h"

#define NE 2048
#define HC 4
#define HCDIM (NE * HC)
#define EPS 1e-6f

static float bf16_to_f32(uint16_t h) { uint32_t b = (uint32_t) h << 16; float f; memcpy(&f, &b, sizeof f); return f; }

static float *load_bf16(gguf_ctx *ctx, const char *name, int64_t *n_out)
{
    gguf_tensor_info *t = gguf_find_tensor(ctx, name);
    if (!t) { fprintf(stderr, "missing %s\n", name); return NULL; }
    int64_t n = 1;
    for (int i = 0; i < t->n_dims; ++i) n *= t->dims[i];
    const uint8_t *src = (const uint8_t *) ctx->data_blob + t->data_offset;
    float *out = malloc((size_t) n * sizeof(float));
    for (int64_t i = 0; i < n; ++i) {
        uint16_t h;
        memcpy(&h, src + (size_t) i * 2, sizeof h);
        out[i] = bf16_to_f32(h);
    }
    if (t->ggml_type != 30) printf("WARNING: %s is type %d, not BF16 -- reading as BF16 anyway\n", name, t->ggml_type);
    *n_out = n;
    return out;
}

static float *load_f32(gguf_ctx *ctx, const char *name, int64_t *n_out)
{
    gguf_tensor_info *t = gguf_find_tensor(ctx, name);
    if (!t) { fprintf(stderr, "missing %s\n", name); return NULL; }
    int64_t n = 1;
    for (int i = 0; i < t->n_dims; ++i) n *= t->dims[i];
    float *out = malloc((size_t) n * sizeof(float));
    if (!gguf_read_tensor_f32(ctx, t, out, n)) { fprintf(stderr, "dequant %s failed\n", name); return NULL; }
    *n_out = n;
    return out;
}

static float *load_ref(const char *dir, const char *name, int64_t *n_out)
{
    char path[512];
    snprintf(path, sizeof path, "%s/%s.f32", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "missing %s\n", path); return NULL; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    float *p = malloc((size_t) sz);
    if (fread(p, 1, (size_t) sz, f) != (size_t) sz) { fclose(f); free(p); return NULL; }
    fclose(f);
    *n_out = (int64_t) (sz / sizeof(float));
    return p;
}

/* rms over NE per stream, then gamma at s*NE + i */
static void group_norm(const float *x, const float *w, float *out)
{
    for (int s = 0; s < HC; ++s) {
        const float *xs = x + (size_t) s * NE;
        double ss = 0;
        for (int i = 0; i < NE; ++i) ss += (double) xs[i] * xs[i];
        const float inv = 1.0f / sqrtf((float) (ss / NE) + EPS);
        for (int i = 0; i < NE; ++i) out[(size_t) s * NE + i] = xs[i] * inv * w[(size_t) s * NE + i];
    }
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: %s <shard1.gguf> <refdir>\n", argv[0]); return 2; }
    gguf_ctx *ctx = gguf_open(argv[1]);
    if (!ctx || !gguf_buffer_data(ctx)) { fprintf(stderr, "gguf open failed\n"); return 2; }

    int64_t nk = 0, nv = 0, nnk = 0, nnq = 0;
    float *Wk = load_bf16(ctx, "blk.1.ple_key.weight",   &nk);
    float *Wv = load_bf16(ctx, "blk.1.ple_value.weight", &nv);
    float *wkey = load_f32(ctx, "blk.1.ple_norm_key.weight",   &nnk);
    float *wquery = load_f32(ctx, "blk.1.ple_norm_query.weight", &nnq);
    if (!Wk || !Wv || !wkey || !wquery) return 2;
    printf("ple_key %lld (out %lld x in %lld), ple_value %lld, norm_key %lld, norm_query %lld\n",
           (long long) nk, (long long) (nk / NE), (long long) NE, (long long) nv, (long long) nnk, (long long) nnq);

    int64_t ne = 0, nh = 0;
    float *emb = load_ref(argv[2], "ple_embd0", &ne);
    float *hidden = load_ref(argv[2], "l_last0", &nh);
    if (!emb || !hidden) return 2;
    if (ne != NE || nh != HCDIM) { fprintf(stderr, "unexpected sizes emb=%lld hidden=%lld\n", (long long) ne, (long long) nh); return 2; }

    float *key = calloc(HCDIM, sizeof(float));
    for (int r = 0; r < HCDIM; ++r) {
        const float *Wr = Wk + (size_t) r * NE;
        float acc = 0;
        for (int c = 0; c < NE; ++c) acc += Wr[c] * emb[c];
        key[r] = acc;
    }
    float *value = calloc(NE, sizeof(float));
    for (int r = 0; r < NE; ++r) {
        const float *Wr = Wv + (size_t) r * NE;
        float acc = 0;
        for (int c = 0; c < NE; ++c) acc += Wr[c] * emb[c];
        value[r] = acc;
    }

    float *kn = calloc(HCDIM, sizeof(float)), *qn = calloc(HCDIM, sizeof(float));
    group_norm(key, wkey, kn);
    group_norm(hidden, wquery, qn);

    float gate[HC];
    for (int s = 0; s < HC; ++s) {
        double d = 0;
        for (int i = 0; i < NE; ++i) d += (double) kn[(size_t) s * NE + i] * qn[(size_t) s * NE + i];
        const float sc = (float) d / sqrtf((float) NE);
        float a = fabsf(sc); if (a < 1e-6f) a = 1e-6f;
        const float mag = sqrtf(a);
        const float sg = (sc > 0) - (sc < 0);
        gate[s] = 1.0f / (1.0f + expf(-sg * mag));
    }
    int64_t nrg = 0;
    float *refg = load_ref(argv[2], "ple_gate0", &nrg);
    printf("ple_gate  ours:");
    for (int s = 0; s < HC; ++s) printf(" %.6f", (double) gate[s]);
    printf("\n          ref:");
    if (refg && nrg >= HC) for (int s = 0; s < HC; ++s) printf(" %.6f", (double) refg[s]);
    printf("\n");

    float *gated = calloc(HCDIM, sizeof(float));
    for (int s = 0; s < HC; ++s) for (int i = 0; i < NE; ++i) gated[(size_t) s * NE + i] = value[i] * gate[s];

    int64_t ngv = 0;
    float *refv = load_ref(argv[2], "ple_gated_value0", &ngv);
    if (refv && ngv == HCDIM) {
        double sa = 0, sb = 0, sab = 0; float mx = 0;
        for (int i = 0; i < HCDIM; ++i) {
            sa += (double) gated[i] * gated[i]; sb += (double) refv[i] * refv[i]; sab += (double) gated[i] * refv[i];
            if (fabsf(gated[i] - refv[i]) > mx) mx = fabsf(gated[i] - refv[i]);
        }
        printf("ple_gated_value  our_rms=%.6f ref_rms=%.6f max|d|=%.6f cos=%.6f\n",
               sqrt(sa / HCDIM), sqrt(sb / HCDIM), (double) mx, sab / sqrt(sa * sb + 1e-30));
    }
    /* conv: normalise the gated value again, then a depthwise causal conv dilated by the n-gram size.
     * For a single token at position 0 only the newest tap exists: out[c] = w[(K-1) + K*c] * x[c]. */
    int64_t nw = 0;
    float *wconv = load_f32(ctx, "blk.1.ple_norm_conv.weight", &nw);
    int64_t ncw = 0;
    float *cw = load_f32(ctx, "blk.1.ple_conv1d.weight", &ncw);
    if (wconv && cw && nw == HCDIM) {
        const int K = 4;
        float *nrm = calloc(HCDIM, sizeof(float));
        group_norm(gated, wconv, nrm);
        float *co = calloc(HCDIM, sizeof(float));
        for (int c = 0; c < HCDIM; ++c) {
            const float x = nrm[c] * cw[(size_t) (K - 1) + (size_t) K * c];   /* newest tap only */
            co[c] = x / (1.0f + expf(-x));                                    /* silu */
        }
        int64_t nrc = 0;
        float *refc = load_ref(argv[2], "ple_conv_out0", &nrc);
        if (refc && nrc == HCDIM) {
            double sa = 0, sb = 0, sab = 0; float mx = 0;
            for (int i = 0; i < HCDIM; ++i) {
                sa += (double) co[i] * co[i]; sb += (double) refc[i] * refc[i]; sab += (double) co[i] * refc[i];
                if (fabsf(co[i] - refc[i]) > mx) mx = fabsf(co[i] - refc[i]);
            }
            printf("ple_conv_out     our_rms=%.6f ref_rms=%.6f max|d|=%.6f cos=%.6f\n",
                   sqrt(sa / HCDIM), sqrt(sb / HCDIM), (double) mx, sab / sqrt(sa * sb + 1e-30));
        } else printf("ple_conv_out: no reference\n");
    }
    return 0;
}
