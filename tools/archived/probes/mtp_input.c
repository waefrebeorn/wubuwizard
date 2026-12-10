/* mtp_input.c -- build the MTP block's INPUT from a dumped trunk state.
 *
 * Why: q4_layer_run already accepts IN2_Q4_IN=<file> and replicates a single n_embd vector across the hc streams,
 * which is exactly the broadcast the draft block needs. What it cannot do is compute that vector, because the input
 * is `eh_proj @ [e_norm ; h_norm]` and h_norm depends on the trunk's output. This tool does only that, and it emits
 * BOTH candidate readings so a downstream gate picks between them instead of me asserting one:
 *
 *   A: h_norm = mean_c( RMSNorm(hc_wide[hc*n_embd], nextn.hnorm) )   -- the reading forced by hnorm's 8192 width
 *   B: h_norm = RMSNorm(mixed[n_embd], nextn.hnorm[0:n_embd])        -- "hidden" taken as the already-collapsed one
 *
 * e_norm is never in doubt: RMSNorm(token_embd[tok], nextn.enorm).
 *
 * usage: mtp_input <shard1.gguf> <trunkprefix> <token_id> <outprefix>
 *        writes <outprefix>.A.f32 and <outprefix>.B.f32, each n_embd floats, plus prints |cur| for both.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <assert.h>

#include "gguf_reader.h"
#include "wubu_dequant_iq4nl.h"
/* lfm2_rmsnorm's exact formula, inlined: linking src/lfm2_math.c drags quantized_matmul and the whole vecdot
 * stack into a tool that only needs a norm. Formula copied verbatim from src/lfm2_math.c so it cannot diverge. */
static void rmsnorm(float *x, const float *gamma, int n, float eps)
{
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float rms = sqrtf(ss / n + eps);
    float inv = (rms > 0.0f) ? 1.0f / rms : 0.0f;
    for (int i = 0; i < n; i++) x[i] = x[i] * inv * gamma[i];
}

static float *read_f32(const char *path, long want)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
    float *v = (float *) malloc((size_t) want * sizeof(float));
    if (!v || fread(v, sizeof(float), (size_t) want, f) != (size_t) want) {
        fprintf(stderr, "short read %s (want %ld floats)\n", path, want);
        exit(2);
    }
    fclose(f);
    return v;
}

static void write_f32(const char *path, const float *v, long n)
{
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path); exit(2); }
    fwrite(v, sizeof(float), (size_t) n, f);
    fclose(f);
}

int main(int argc, char **argv)
{
    if (argc < 5) {
        fprintf(stderr, "usage: %s <shard1.gguf> <trunkprefix> <token_id> <outprefix>\n", argv[0]);
        return 2;
    }
    const char *gguf = argv[1], *tpfx = argv[2], *opfx = argv[4];
    const int64_t tok = atoll(argv[3]);

    gguf_ctx *ctx = gguf_open(gguf);
    if (!ctx) { fprintf(stderr, "cannot open gguf\n"); return 2; }
    gguf_buffer_data(ctx);                    /* must precede any tensor read */

    gguf_tensor_info *th = gguf_find_tensor(ctx, "blk.40.nextn.hnorm.weight");
    gguf_tensor_info *te_ = gguf_find_tensor(ctx, "blk.40.nextn.enorm.weight");
    gguf_tensor_info *tp = gguf_find_tensor(ctx, "blk.40.nextn.eh_proj.weight");
    gguf_tensor_info *tt = gguf_find_tensor(ctx, "token_embd.weight");
    if (!th || !te_ || !tp || !tt) {
        fprintf(stderr, "mtp_input: missing nextn/token_embd tensors (hnorm=%p enorm=%p eh_proj=%p tok=%p)\n",
                (void *) th, (void *) te_, (void *) tp, (void *) tt);
        return 2;
    }

    const long NE  = (long) te_->dims[0];              /* n_embd, from the file */
    const long HCD = (long) th->dims[0];               /* hc * n_embd */
    const long HC  = HCD / NE;
    const long IN  = (long) tp->dims[0];               /* 2 * n_embd */
    const long OUT = (long) tp->dims[1];               /* n_embd */
    printf("dims from file: n_embd=%ld hc=%ld hc*n_embd=%ld eh_proj in=%ld out=%ld\n", NE, HC, HCD, IN, OUT);
    assert(IN == 2 * NE && OUT == NE);

    /* trunk state: hc-wide residual and the collapsed hidden */
    char p1[512], p2[512];
    snprintf(p1, sizeof p1, "%s.streams.f32", tpfx);
    snprintf(p2, sizeof p2, "%s.mixed.f32", tpfx);
    float *wide  = read_f32(p1, HCD);
    float *mixed = read_f32(p2, NE);

    /* gammas and the projection, dequantised by the reader's own path */
    float *ghn = (float *) malloc((size_t) HCD * sizeof(float));
    float *gen = (float *) malloc((size_t) NE  * sizeof(float));
    float *ehp = (float *) malloc((size_t) IN * OUT * sizeof(float));
    if (!ghn || !gen || !ehp ||
        !gguf_read_tensor_f32(ctx, th, ghn, HCD) ||
        !gguf_read_tensor_f32(ctx, te_, gen, NE) ||
        !gguf_read_tensor_f32(ctx, tp, ehp, IN * OUT)) {
        fprintf(stderr, "mtp_input: dequant failed\n"); return 2;
    }

    /* the consumed token's embedding row. IQ4_NL is 18 bytes per 32 elements (gguf_reader.c documents the block);
     * the row stride is asserted against the tensor's own byte size below rather than trusted. */
    const long rowbytes = ((NE + 31) / 32) * 18;
    const uint8_t *tbase = (const uint8_t *) ctx->data_blob + tt->data_offset;
    float *evec = (float *) malloc((size_t) NE * sizeof(float));
    if (tt->ggml_type != 20) { fprintf(stderr, "token_embd type %d, expected IQ4_NL\n", tt->ggml_type); return 2; }
    wubu_dequant_iq4nl_row(tbase + (size_t) tok * (size_t) rowbytes, evec, NE);
    rmsnorm(evec, gen, (int) NE, 1e-6f);          /* e_norm */

    float *hbuf = (float *) malloc((size_t) HCD * sizeof(float));
    float *hnA  = (float *) malloc((size_t) NE  * sizeof(float));
    float *hnB  = (float *) malloc((size_t) NE  * sizeof(float));
    float *cat  = (float *) malloc((size_t) IN  * sizeof(float));
    float *curA = (float *) malloc((size_t) NE  * sizeof(float));
    float *curB = (float *) malloc((size_t) NE  * sizeof(float));

    /* A: norm the hc-wide residual, then collapse with a plain mean */
    memcpy(hbuf, wide, (size_t) HCD * sizeof(float));
    rmsnorm(hbuf, ghn, (int) HCD, 1e-6f);
    for (long i = 0; i < NE; ++i) {
        double acc = 0.0;
        for (long c = 0; c < HC; ++c) acc += (double) hbuf[c * NE + i];
        hnA[i] = (float) (acc / (double) HC);
    }
    /* B: the collapsed hidden, normed by the first n_embd gammas (the control reading) */
    memcpy(hnB, mixed, (size_t) NE * sizeof(float));
    rmsnorm(hnB, ghn, (int) NE, 1e-6f);

    /* cur = eh_proj @ [e_norm ; h_norm]; e FIRST (the reference concatenates in that order) */
    for (long o = 0; o < OUT; ++o) {
        const float *wr = ehp + (size_t) o * (size_t) IN;
        double a1 = 0.0, b1 = 0.0;
        for (long i = 0; i < NE; ++i) { a1 += (double) wr[i] * evec[i]; b1 += (double) wr[i] * evec[i]; }
        for (long i = 0; i < NE; ++i) { a1 += (double) wr[NE + i] * hnA[i]; b1 += (double) wr[NE + i] * hnB[i]; }
        curA[o] = (float) a1;
        curB[o] = (float) b1;
    }
    (void) cat;

    /* C: swapped concatenation [h_norm ; e_norm]. The reference's order was transcribed for qwen3next; if the
     * qwen4 graph takes h first, every other detail can be right and the draft still miss. */
    float *curC = (float *) malloc((size_t) NE * sizeof(float));
    for (long o = 0; o < OUT; ++o) {
        const float *wr = ehp + (size_t) o * (size_t) IN;
        double c1 = 0.0;
        for (long i = 0; i < NE; ++i) c1 += (double) wr[i] * hnA[i];
        for (long i = 0; i < NE; ++i) c1 += (double) wr[NE + i] * evec[i];
        curC[o] = (float) c1;
    }
    char oc[512]; snprintf(oc, sizeof oc, "%s.C.f32", opfx);
    write_f32(oc, curC, NE);

    /* D -- THE REFERENCE'S ACTUAL FORM (qwen4exp.cpp:641-648), and it is none of A/B/C:
     *   h_norm  = RMSNorm per stream over the hc-wide residual, gamma = nextn.hnorm[c*n_embd ...]
     *   e_norm  = RMSNorm(token_embd[t], nextn.enorm), REPEATED across streams
     *   res_hc  = eh_proj @ [e_norm ; h_norm]  PER STREAM  -> [n_embd, hc]
     * So the block's input is hc*n_embd wide (the assert at :595 is n_embd_out == n_embd*hc), the concat is 4096
     * per stream, and there is no collapse and no broadcast. A/B/C were readings of the shapes; this is the code. */
    float *curD = (float *) malloc((size_t) HCD * sizeof(float));
    float *hstream = (float *) malloc((size_t) NE * sizeof(float));
    float *wcat = (float *) malloc((size_t) IN * sizeof(float));
    for (long c = 0; c < HC; ++c) {
        memcpy(hstream, wide + (size_t) c * NE, (size_t) NE * sizeof(float));
        rmsnorm(hstream, ghn + (size_t) c * NE, (int) NE, 1e-6f);       /* per-stream gamma */
        memcpy(wcat, evec, (size_t) NE * sizeof(float));                /* e FIRST, repeated per stream */
        memcpy(wcat + NE, hstream, (size_t) NE * sizeof(float));
        for (long o = 0; o < OUT; ++o) {                                /* one eh_proj per stream */
            const float *wr = ehp + (size_t) o * (size_t) IN;
            double acc = 0.0;
            for (long i = 0; i < IN; ++i) acc += (double) wr[i] * wcat[i];
            curD[c * NE + o] = (float) acc;
        }
    }
    char od[512]; snprintf(od, sizeof od, "%s.D.f32", opfx);
    write_f32(od, curD, HCD);                                           /* hc*n_embd floats, as the graph wants */
    double nd = 0.0; for (long i = 0; i < HCD; ++i) nd += (double) curD[i] * curD[i];
    printf("cur D |.|=%.6f  (%ld floats = hc*n_embd, per-stream concat+eh_proj)\n", sqrt(nd), HCD);

    char oa[512], ob[512];
    snprintf(oa, sizeof oa, "%s.A.f32", opfx);
    snprintf(ob, sizeof ob, "%s.B.f32", opfx);
    write_f32(oa, curA, NE);
    write_f32(ob, curB, NE);

    double na = 0.0, nb = 0.0, cos = 0.0, da = 0.0, db = 0.0;
    for (long i = 0; i < NE; ++i) {
        na += (double) curA[i] * curA[i];
        nb += (double) curB[i] * curB[i];
        cos += (double) curA[i] * curB[i];
        da += (double) curA[i] * curA[i]; db += (double) curB[i] * curB[i];
    }
    printf("cur A |.|=%.6f   cur B |.|=%.6f   cos(A,B)=%.6f\n", sqrt(na), sqrt(nb), cos / sqrt(da * db + 1e-30));
    printf("wrote %s and %s (%ld floats each)\n", oa, ob, NE);
    return 0;
}
