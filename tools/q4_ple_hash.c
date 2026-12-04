// q4_ple_hash.c -- the PLE n-gram hash and row gather, checked against llama.cpp's own ple_embd.
//
// PLE (per-layer embedding) is the one part of Qwen4 that is computed on the host rather than in the graph: the graph receives
// 16 row indices per token and gathers them from an 11.5 GB IQ4_NL table. The hash is therefore exactly where a parity bug hides
// (offsets, per-head vocabularies, EOS padding), and it can be checked on its own -- no other PLE component is needed.
//
//   ctx[0] = token, ctx[s] = token s positions back, or EOS if the window is cut
//   for n = 2..n_gram:  mixed = ctx[0]*mult[0] ^ ctx[1]*mult[1] ^ ... ^ ctx[n-1]*mult[n-1]
//                       heads (n-2)*per_gram .. +per_gram-1 take  mixed % vocab[h] + offset[h]
//
// Build: make q4_ple_hash
// Usage: ./q4_ple_hash <shard2.gguf> <token_id> [refdir]

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "gguf_reader.h"
#include "wubu_dequant_iq4nl.h"

#define N_GRAM    3
#define PER_GRAM  8
#define N_HEADS   (PER_GRAM * (N_GRAM - 1))
#define HEAD_DIM  128
#define EOS_ID    248044

static const uint64_t MULT[N_GRAM] = { 23703573157769ULL, 20109073645365ULL, 8052911324071ULL };
static const int64_t  OFF[N_HEADS] = { 0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
                                      80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747 };
static const int64_t  VOC[N_HEADS] = { 10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                                      10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339 };

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: %s <shard2.gguf> <token_id> [refdir]\n", argv[0]); return 2; }
    const int32_t tok = (int32_t) strtol(argv[2], NULL, 10);
    const char *refdir = argc > 3 ? argv[3] : NULL;

    gguf_ctx *ctx = gguf_open(argv[1]);
    if (!ctx) { fprintf(stderr, "gguf open failed\n"); return 2; }
    gguf_tensor_info *t = gguf_find_tensor(ctx, "per_layer_token_embd.weight");
    if (!t) { fprintf(stderr, "no per_layer_token_embd.weight in %s\n", argv[1]); return 2; }
    const int64_t n_rows = t->dims[1], row_elems = t->dims[0];
    printf("table: %lld rows x %lld elems, type %d\n", (long long) n_rows, (long long) row_elems, t->ggml_type);
    if (row_elems != HEAD_DIM) { fprintf(stderr, "head_dim %lld != %d\n", (long long) row_elems, HEAD_DIM); return 2; }
    if (!gguf_buffer_data(ctx)) { fprintf(stderr, "buffer_data failed\n"); return 2; }

    /* position 0 of a fresh sequence: the window's predecessors are missing, which the reference reads as EOS */
    int32_t ctxs[N_GRAM];
    ctxs[0] = tok;
    for (int s = 1; s < N_GRAM; ++s) ctxs[s] = EOS_ID;   /* missing predecessor => EOS, and EOS cuts the window */

    int64_t idx[N_HEADS];
    for (int n = 2; n <= N_GRAM; ++n) {
        uint64_t mixed = (uint64_t) (int64_t) ctxs[0] * MULT[0];
        for (int j = 1; j < n; ++j) mixed ^= (uint64_t) (int64_t) ctxs[j] * MULT[j];
        const int base = (n - 2) * PER_GRAM;
        for (int g = 0; g < PER_GRAM; ++g) {
            const int h = base + g;
            idx[h] = (int64_t) (mixed % (uint64_t) VOC[h]) + OFF[h];
        }
    }
    printf("rows:");
    for (int h = 0; h < N_HEADS; ++h) printf(" %lld", (long long) idx[h]);
    printf("\n");
    for (int h = 0; h < N_HEADS; ++h) {
        if (idx[h] < 0 || idx[h] >= n_rows) { fprintf(stderr, "head %d row %lld out of range\n", h, (long long) idx[h]); return 1; }
    }

    const size_t row_bytes = (size_t) (row_elems / WUBU_IQ4NL_BLOCK_ELEMS) * WUBU_IQ4NL_BLOCK_BYTES;
    const uint8_t *base = (const uint8_t *) ctx->data_blob + t->data_offset;
    float *emb = malloc((size_t) N_HEADS * HEAD_DIM * sizeof(float));
    for (int h = 0; h < N_HEADS; ++h)
        wubu_dequant_iq4nl_row(base + (size_t) idx[h] * row_bytes, emb + (size_t) h * HEAD_DIM, HEAD_DIM);

    double ss = 0; float mx = 0;
    for (int i = 0; i < N_HEADS * HEAD_DIM; ++i) { ss += (double) emb[i] * emb[i]; if (fabsf(emb[i]) > mx) mx = fabsf(emb[i]); }
    printf("ple_embd  n=%d rms=%.6f max=%.6f first=%.6f\n", N_HEADS * HEAD_DIM,
           sqrt(ss / (N_HEADS * HEAD_DIM)), (double) mx, (double) emb[0]);

    if (refdir) {
        char path[512];
        snprintf(path, sizeof path, "%s/ple_embd0.f32", refdir);
        FILE *f = fopen(path, "rb");
        if (!f) { fprintf(stderr, "no reference %s\n", path); return 0; }
        float *ref = malloc((size_t) N_HEADS * HEAD_DIM * sizeof(float));
        const size_t got = fread(ref, sizeof(float), (size_t) N_HEADS * HEAD_DIM, f);
        fclose(f);
        if (got != (size_t) N_HEADS * HEAD_DIM) { fprintf(stderr, "short reference (%zu)\n", got); return 0; }
        float mxd = 0; double sa = 0, sb = 0, sab = 0;
        for (int i = 0; i < N_HEADS * HEAD_DIM; ++i) {
            if (fabsf(emb[i] - ref[i]) > mxd) mxd = fabsf(emb[i] - ref[i]);
            sa += (double) emb[i] * emb[i]; sb += (double) ref[i] * ref[i]; sab += (double) emb[i] * ref[i];
        }
        printf("vs reference: ref_rms=%.6f our_rms=%.6f max|d|=%.8f cos=%.8f\n",
               sqrt(sb / (N_HEADS * HEAD_DIM)), sqrt(sa / (N_HEADS * HEAD_DIM)), (double) mxd,
               sab / sqrt(sa * sb + 1e-30));
        /* per head, so a wrong offset shows as one bad head rather than a general blur */
        for (int h = 0; h < N_HEADS; ++h) {
            float hm = 0;
            for (int i = 0; i < HEAD_DIM; ++i) {
                const float d = fabsf(emb[h * HEAD_DIM + i] - ref[h * HEAD_DIM + i]);
                if (d > hm) hm = d;
            }
            printf("  head %2d row %-11lld max|d|=%.8f\n", h, (long long) idx[h], (double) hm);
        }
    }
    return 0;
}
