// q4_gdn_parity.c -- run OUR delta-rule step on the reference's own inputs.
//
// The layer-level diff cannot say whether the remaining gap is the conv, the projection or the recurrence, because an
// error anywhere upstream lands in the same place. This feeds wubu_gdn_step exactly the tensors llama.cpp produced
// (q/k/v after conv and L2 norm, beta_alpha, a_softplus, z) and compares the output against llama.cpp's final_output.
//
// Build: make q4_gdn_parity
// Usage: ./q4_gdn_parity /tmp/q4ref <shard1.gguf>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "wubu_gdn.h"
#include "wubu_qwen4_layer.h"
#include "gguf_reader.h"

#define NK 16          /* k heads   */
#define NV 32          /* v heads   */
#define DK 128
#define DV 128

static float *rd(const char *dir, const char *name, size_t *n)
{
    char path[512];
    snprintf(path, sizeof path, "%s/%s.f32", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "missing %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    float *p = malloc((size_t) sz);
    if (fread(p, 1, (size_t) sz, f) != (size_t) sz) { fprintf(stderr, "short %s\n", name); exit(2); }
    fclose(f);
    *n = (size_t) sz / sizeof(float);
    return p;
}

static void report(const char *what, const float *a, const float *b, size_t n)
{
    double sa = 0, sb = 0, sab = 0; float mx = 0;
    for (size_t i = 0; i < n; ++i) {
        sa += (double) a[i] * a[i]; sb += (double) b[i] * b[i];
        sab += (double) a[i] * b[i];
        if (fabsf(a[i] - b[i]) > mx) mx = fabsf(a[i] - b[i]);
    }
    const double corr = sab / sqrt(sa * sb + 1e-30);
    printf("%-14s our_rms=%9.6f ref_rms=%9.6f max|d|=%9.6f cos=%7.5f\n",
           what, sqrt(sa / n), sqrt(sb / n), mx, corr);
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: %s <refdir> <shard1.gguf>\n", argv[0]); return 2; }
    const char *dir = argv[1];
    size_t nq, nk, nv, nz, nba, nas, nfo;
    float *q = rd(dir, "q_conv_predelta0", &nq);
    float *k = rd(dir, "k_conv_predelta0", &nk);
    float *v = rd(dir, "v_conv_predelta0", &nv);
    float *z = rd(dir, "z0", &nz);
    float *ba = rd(dir, "beta_alpha0", &nba);
    float *as = rd(dir, "a_softplus0", &nas);
    float *fo = rd(dir, "final_output0", &nfo);
    printf("q=%zu k=%zu v=%zu z=%zu beta_alpha=%zu a_softplus=%zu final=%zu\n", nq, nk, nv, nz, nba, nas, nfo);
    if (nq != NK * DK || nv != NV * DV || nba != 2 * NV) { fprintf(stderr, "unexpected shapes\n"); return 2; }

    gguf_ctx *ctx = gguf_open(argv[2]);
    if (!ctx) { fprintf(stderr, "gguf open failed\n"); return 2; }
    int64_t na = 0, nd = 0, nn = 0;
    gguf_tensor_info *ta = gguf_find_tensor(ctx, "blk.0.ssm_a");
    gguf_tensor_info *td = gguf_find_tensor(ctx, "blk.0.ssm_dt.bias");
    gguf_tensor_info *tn = gguf_find_tensor(ctx, "blk.0.ssm_norm.weight");
    if (!ta || !td || !tn) { fprintf(stderr, "missing ssm params\n"); return 2; }
    for (int i = 0; i < (int) ta->n_dims; ++i) na = na ? na * ta->dims[i] : ta->dims[i];
    for (int i = 0; i < (int) td->n_dims; ++i) nd = nd ? nd * td->dims[i] : td->dims[i];
    for (int i = 0; i < (int) tn->n_dims; ++i) nn = nn ? nn * tn->dims[i] : tn->dims[i];
    float *A = malloc((size_t) na * sizeof(float));
    float *dtb = malloc((size_t) nd * sizeof(float));
    float *nrm = malloc((size_t) nn * sizeof(float));
    gguf_read_tensor_f32(ctx, ta, A, na);
    gguf_read_tensor_f32(ctx, td, dtb, nd);
    gguf_read_tensor_f32(ctx, tn, nrm, nn);
    printf("ssm_a n=%lld ssm_dt.bias n=%lld ssm_norm n=%lld\n", (long long) na, (long long) nd, (long long) nn);

    float *beta = ba;                 /* wubu_gdn_step sigmoids beta_raw itself */
    float *alpha = ba + NV;
    float state[NV * DV * DK];
    memset(state, 0, sizeof state);
    float *y = malloc((size_t) NV * DV * sizeof(float));
    float *out = malloc((size_t) NV * DV * sizeof(float));

    if (!wubu_gdn_step(q, k, v, z, beta, alpha, A, dtb, state, y, out, NV, NK, DK, DV, 1.0f / sqrtf((float) DV))) {
        fprintf(stderr, "step failed\n"); return 2;
    }
    report("raw y", y, fo, (size_t) NV * DV);

    /* the reference order: RMSNorm per head, then multiply by sigmoid(z) */
    for (int h = 0; h < NV; ++h) {
        float *yh = y + (size_t) h * DV;
        double ss = 0;
        for (int i = 0; i < DV; ++i) ss += (double) yh[i] * yh[i];
        const float inv = 1.0f / sqrtf((float) (ss / DV) + 1e-6f);
        for (int i = 0; i < DV; ++i) yh[i] = yh[i] * inv * nrm[i];
        const float *zg = z + (size_t) h * DV;
        for (int i = 0; i < DV; ++i) yh[i] *= 1.0f / (1.0f + expf(-zg[i]));
    }
    report("norm+gate", y, fo, (size_t) NV * DV);

    /* a_softplus is softplus(alpha+dt_bias); the decay exponent is that times ssm_a */
    printf("check: a_softplus[0..3] = %.6f %.6f %.6f %.6f  ssm_a[0..3] = %.6f %.6f %.6f %.6f\n",
           (double) as[0], (double) as[1], (double) as[2], (double) as[3],
           (double) A[0], (double) A[1], (double) A[2], (double) A[3]);
    return 0;
}
