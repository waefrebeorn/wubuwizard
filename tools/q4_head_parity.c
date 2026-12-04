// q4_head_parity.c -- the output head: hc_mix over the final residual, then output.weight, compared against real logits.
//
// Qwen4 has no separate output norm: the final mixer IS the norm. `h_nextn` (the hc-wide residual, 8192) goes through
// build_hc_mix with the model-level hc_head_norm/down/up and no inject, collapsing to 2048, and that vector is projected by
// output.weight to the 248320-wide vocabulary. Two things are checked: the collapsed vector against `result_norm`, and the logits
// against `result_output` -- including the argmax, because a low cosine with the right argmax is still a different model.
//
// This calls the production wubu_hc_mix rather than a local copy, so passing here means the shipped mixer is right at the head too,
// not just at layer 0.
//
// Build: make q4_head_parity
// Usage: ./q4_head_parity <shard1.gguf> <refdir>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "gguf_reader.h"
#include "wubu_hc.h"

#define NE 2048
#define HC 4
#define HC_LR 256
#define EPS 1e-6f

static float *ldref(const char *d, const char *n, int64_t *nn)
{
    char p[512]; snprintf(p, sizeof p, "%s/%s.f32", d, n);
    FILE *f = fopen(p, "rb"); if (!f) { fprintf(stderr, "missing %s\n", p); return NULL; }
    fseek(f, 0, SEEK_END); long z = ftell(f); fseek(f, 0, SEEK_SET);
    float *o = malloc((size_t) z);
    if (fread(o, 1, (size_t) z, f) != (size_t) z) { fclose(f); free(o); return NULL; }
    fclose(f); *nn = z / 4; return o;
}

static float *ldg(gguf_ctx *c, const char *n, int64_t *nn)
{
    gguf_tensor_info *t = gguf_find_tensor(c, n);
    if (!t) { fprintf(stderr, "missing %s\n", n); return NULL; }
    int64_t k = 1; for (int i = 0; i < t->n_dims; ++i) k *= t->dims[i];
    float *o = malloc((size_t) k * sizeof(float));
    if (!gguf_read_tensor_f32(c, t, o, k)) { fprintf(stderr, "dequant %s failed\n", n); return NULL; }
    *nn = k; return o;
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: %s <shard1.gguf> <refdir>\n", argv[0]); return 2; }
    gguf_ctx *c = gguf_open(argv[1]);
    if (!c || !gguf_buffer_data(c)) { fprintf(stderr, "gguf open failed\n"); return 2; }

    int64_t nh = 0, ng = 0, nd = 0, nu = 0;
    float *x     = ldref(argv[2], "h_nextn_Lg_0", &nh);
    float *gamma = ldg(c, "output_hc_norm.weight", &ng);
    float *down  = ldg(c, "output_hc_down.weight", &nd);   /* [8192, 256]: out=256, in=8192 */
    float *up    = ldg(c, "output_hc_up.weight",   &nu);   /* [256, 8192]: in=256, out=8192 */
    if (!x || !gamma || !down || !up) return 2;
    if (nh != NE * HC || ng != NE * HC || nd != HC_LR * NE * HC || nu != HC_LR * NE * HC) {
        fprintf(stderr, "unexpected head shapes x=%lld gamma=%lld down=%lld up=%lld\n",
                (long long) nh, (long long) ng, (long long) nd, (long long) nu);
        return 2;
    }

    /* the head has no inject rows; wubu_hc_mix reads hc_lr of them for the low-rank part and the rest only for inject_out */
    const int rows = HC_LR + HC;
    float *dinj = calloc((size_t) rows * NE * HC, sizeof(float));
    memcpy(dinj, down, (size_t) nd * sizeof(float));

    const int hc_dim = HC * NE;
    float *scratch = malloc((size_t) (hc_dim + rows + HC_LR + hc_dim + 8) * sizeof(float));
    float *mixed = calloc((size_t) NE, sizeof(float));
    float *inj = calloc((size_t) HC, sizeof(float));
    if (!wubu_hc_mix(x, gamma, dinj, up, mixed, inj, scratch, NE, HC, HC_LR, EPS)) {
        fprintf(stderr, "wubu_hc_mix failed\n"); return 1;
    }

    int64_t nr = 0;
    float *refnorm = ldref(argv[2], "result_norm_Lg_0", &nr);
    if (refnorm && nr == NE) {
        double sa = 0, sb = 0, sab = 0; float mx = 0;
        for (int i = 0; i < NE; ++i) {
            sa += (double) mixed[i] * mixed[i]; sb += (double) refnorm[i] * refnorm[i]; sab += (double) mixed[i] * refnorm[i];
            if (fabsf(mixed[i] - refnorm[i]) > mx) mx = fabsf(mixed[i] - refnorm[i]);
        }
        printf("result_norm (head hc_mix)  our_rms=%9.6f ref_rms=%9.6f max|d|=%9.6f cos=%9.6f\n",
               sqrt(sa / NE), sqrt(sb / NE), (double) mx, sab / sqrt(sa * sb + 1e-30));
    }

    /* logits: streamed a row at a time, so the 248320 x 2048 projection never has to be materialised in f32 */
    gguf_tensor_info *tw = gguf_find_tensor(c, "output.weight");
    if (!tw) { fprintf(stderr, "no output.weight\n"); return 2; }
    const int64_t n_out = tw->dims[1], n_in = tw->dims[0];
    if (n_in != NE) { fprintf(stderr, "output.weight in = %lld\n", (long long) n_in); return 2; }
    if (tw->ggml_type != 13) { fprintf(stderr, "output.weight type %d is not Q5_K; row size unknown\n", tw->ggml_type); return 2; }
    const size_t row_bytes = (size_t) (n_in / 256) * 176;   /* Q5_K: 176 bytes per 256 weights */
    const uint8_t *wbase = (const uint8_t *) c->data_blob + tw->data_offset;

    int64_t nlog = 0;
    float *ref = ldref(argv[2], "result_output_Lg_0", &nlog);
    float *buf = malloc((size_t) n_in * sizeof(float));
    int amax = -1; float amaxv = -INFINITY;
    double sa = 0, sab = 0; float mx = 0;
    int argmax_ref = -1; float argmax_ref_v = -INFINITY;
    for (int64_t o = 0; o < n_out; ++o) {
        gguf_dequantize(wbase + (size_t) o * row_bytes, tw->ggml_type, n_in, buf);
        double acc = 0;
        for (int64_t i = 0; i < n_in; ++i) acc += (double) buf[i] * mixed[i];
        const float y = (float) acc;
        if (y > amaxv) { amaxv = y; amax = (int) o; }
        if (ref && o < nlog) {
            const float r = ref[o];
            if (r > argmax_ref_v) { argmax_ref_v = r; argmax_ref = (int) o; }
            sa += (double) y * y; sab += (double) y * r;
            if (fabsf(y - r) > mx) mx = fabsf(y - r);
        }
    }
    printf("logits: our argmax %d (%.6f)\n", amax, (double) amaxv);
    if (ref) {
        printf("        ref argmax %d (%.6f)   %s\n", argmax_ref, (double) argmax_ref_v,
               amax == argmax_ref ? "MATCH" : "MISMATCH");
        double sb = 0;
        for (int64_t i = 0; i < n_out; ++i) sb += (double) ref[i] * ref[i];
        printf("        our_rms=%9.6f ref_rms=%9.6f max|d|=%9.6f cos=%9.6f\n",
               sqrt(sa / n_out), sqrt(sb / n_out), (double) mx, sab / sqrt(sa * sb + 1e-30));
    }
    return 0;
}
