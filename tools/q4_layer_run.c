/* q4_layer_run.c -- run ONE real Qwen4-35B-A3B recurrent layer (blk.0) on the published weights.
 *
 * q4_bind proves the names and shapes; this proves the arithmetic path: it dequantises blk.0's 21 tensors to f32 and calls
 * wubu_qwen4_layer_moe on a deterministic input, twice, and reports finiteness and bit-identical determinism.
 *
 * This is not yet a parity gate -- there is no reference to compare against. It establishes that the engine can execute
 * the layer at all and that the result is stable, which is the precondition for comparing against an oracle.
 *
 * Usage: ./q4_layer_run <shard1.gguf> [layer]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "gguf_reader.h"
#include "wubu_qwen4_layer.h"
#include "wubu_q4_attn.h"
#include "wubu_hc.h"        /* wubu_hc_mix: the draft head is the same mixer with nextn.hc_head_* weights */   /* wubu_q4_attn_cache_t: the attention path needs a KV cache slot */

static float *load(gguf_ctx *ctx, int il, const char *fam, int64_t *n_out)
{
    char name[160];
    snprintf(name, sizeof name, "blk.%d.%s", il, fam);
    gguf_tensor_info *t = gguf_find_tensor(ctx, name);
    if (!t) { fprintf(stderr, "missing %s\n", name); return NULL; }
    int64_t n = 1;
    for (int d = 0; d < (int)t->n_dims; ++d) n *= t->dims[d];
    float *buf = malloc((size_t)n * sizeof(float));
    if (!buf) { fprintf(stderr, "alloc %s (%.1f MB) failed\n", name, (double)n * 4 / 1e6); return NULL; }
    if (!gguf_read_tensor_f32(ctx, t, buf, n)) { fprintf(stderr, "dequant %s failed\n", name); free(buf); return NULL; }
    *n_out = n;
    return buf;
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: %s <shard1.gguf> [layer]\n", argv[0]); return 2; }
    const int il = (argc > 2) ? atoi(argv[2]) : 0;

    gguf_ctx *ctx = gguf_open(argv[1]);
    if (!ctx) { fprintf(stderr, "open failed\n"); return 1; }

    wubu_q4_dims_t d = { 0 };
    d.n_embd = 2048; d.hc = 4; d.hc_lr = 256;
    d.n_k_head = 16; d.d_k = 128; d.n_v_head = 32; d.d_v = 128;
    d.key_dim = 2048; d.conv_dim = 8192; d.dt_rank = 32; d.d_conv = 4;
    d.n_expert = 256; d.n_expert_use = 8; d.n_ff_exp = 512; d.n_ff_shexp = 512;
    d.rms_eps = 1e-6f; d.qscale = 1.0f;

    wubu_q4_layer_t L;
    memset(&L, 0, sizeof L);
    int64_t n = 0;
    /* Every one of these is required for a recurrent layer; a NULL here would be a NULL deref inside the module. */
    L.hc_attn_norm        = load(ctx, il, "hc_attn_norm.weight", &n);
    L.hc_attn_down_inject = load(ctx, il, "hc_attn_down_inject.weight", &n);
    L.hc_attn_up          = load(ctx, il, "hc_attn_up.weight", &n);
    L.hc_ffn_norm         = load(ctx, il, "hc_ffn_norm.weight", &n);
    L.hc_ffn_down_inject  = load(ctx, il, "hc_ffn_down_inject.weight", &n);
    L.hc_ffn_up           = load(ctx, il, "hc_ffn_up.weight", &n);
    L.attn_qkv_gate       = load(ctx, il, "attn_qkv_gate.weight", &n);
    L.ssm_conv1d          = load(ctx, il, "ssm_conv1d.weight", &n);
    L.ssm_beta_alpha      = load(ctx, il, "ssm_beta_alpha.weight", &n);
    L.ssm_a               = load(ctx, il, "ssm_a", &n);
    L.ssm_dt_bias         = load(ctx, il, "ssm_dt.bias", &n);
    L.ssm_norm            = load(ctx, il, "ssm_norm.weight", &n);
    L.ssm_out             = load(ctx, il, "ssm_out.weight", &n);
    L.ffn_gate_inp        = load(ctx, il, "ffn_gate_inp.weight", &n);
    L.ffn_gate_exps       = load(ctx, il, "ffn_gate_exps.weight", &n);
    L.ffn_up_exps         = load(ctx, il, "ffn_up_exps.weight", &n);
    L.ffn_down_exps       = load(ctx, il, "ffn_down_exps.weight", &n);
    L.ffn_gate_inp_shexp  = load(ctx, il, "ffn_gate_inp_shexp.weight", &n);
    L.ffn_gate_shexp      = load(ctx, il, "ffn_gate_shexp.weight", &n);
    L.ffn_up_shexp        = load(ctx, il, "ffn_up_shexp.weight", &n);
    L.ffn_down_shexp      = load(ctx, il, "ffn_down_shexp.weight", &n);

    /* Layer type is decided by what the file contains, not by a build-time assumption: a full-attention block
     * (blk.40, the MTP block, and the trunk's attention layers) has attn_q/k/v/attn_output and no ssm_* set. */
    {
        char nm[128];
        snprintf(nm, sizeof nm, "blk.%d.attn_q.weight", il);
        if (gguf_find_tensor(ctx, nm)) {
            L.is_attn        = 1;
            L.attn_q         = load(ctx, il, "attn_q.weight", &n);
            L.attn_k         = load(ctx, il, "attn_k.weight", &n);
            L.attn_v         = load(ctx, il, "attn_v.weight", &n);
            L.attn_o         = load(ctx, il, "attn_output.weight", &n);
            L.attn_q_norm    = load(ctx, il, "attn_q_norm.weight", &n);
            L.attn_k_norm    = load(ctx, il, "attn_k_norm.weight", &n);
            /* dims from the file: hd = width of attn_q_norm; heads from attn_output rows / hd; kv from attn_k rows / hd */
            gguf_tensor_info *tqn = gguf_find_tensor(ctx, "blk.0.attn_q_norm.weight");
            char qn[128]; snprintf(qn, sizeof qn, "blk.%d.attn_q_norm.weight", il);
            tqn = gguf_find_tensor(ctx, qn);
            char ko[128]; snprintf(ko, sizeof ko, "blk.%d.attn_output.weight", il);
            gguf_tensor_info *to = gguf_find_tensor(ctx, ko);
            char kk[128]; snprintf(kk, sizeof kk, "blk.%d.attn_k.weight", il);
            gguf_tensor_info *tk = gguf_find_tensor(ctx, kk);
            if (tqn && to && tk) {
                d.attn_hd = (int) tqn->dims[0];
                d.n_head_attn = (int) (to->dims[0] / d.attn_hd);
                d.n_kv_attn   = (int) (tk->dims[1] / d.attn_hd);
            }
            d.rope_dim = (int) gguf_read_kv_i64(ctx, "qwen4exp.rope.dimension_count", d.attn_hd);
            /* rope_base MUST be set: it is zero-initialised above, and rope_head computes powf(base, ...) -> inf -> NaN
             * in every rotated dimension. Take the model's own theta from the KV, else the 10k default. */
            {
                float fb = 0.0f;
                if (!gguf_kv_get_f32(ctx, "qwen4exp.rope.freq_base", &fb) || fb <= 0.0f)
                    fb = (float) gguf_read_kv_i64(ctx, "qwen4exp.rope.freq_base", 10000);
                d.rope_base = (fb > 0.0f) ? fb : 10000.0f;
                printf("layer %d: rope_base=%.1f\n", il, d.rope_base);
            }
            printf("layer %d: FULL ATTENTION  hd=%d n_head=%d n_kv=%d rope_dim=%d\n",
                   il, d.attn_hd, d.n_head_attn, d.n_kv_attn, d.rope_dim);
            if (!L.attn_q || !L.attn_k || !L.attn_v || !L.attn_o || !L.attn_q_norm || !L.attn_k_norm) {
                fprintf(stderr, "attention tensor missing -- cannot run\n");
                return 1;
            }
        }
    }

    if (!L.hc_attn_norm || !L.ffn_gate_inp || !L.ffn_gate_exps || !L.ffn_up_exps || !L.ffn_down_exps ||
        !L.hc_attn_down_inject || !L.hc_attn_up || !L.hc_ffn_norm || !L.hc_ffn_down_inject || !L.hc_ffn_up ||
        (!L.is_attn && (!L.ssm_conv1d || !L.ssm_a || !L.ssm_dt_bias || !L.ssm_norm || !L.ssm_out || !L.attn_qkv_gate))) {
        fprintf(stderr, "required tensor missing -- cannot run\n");
        return 1;
    }

    const size_t nstream = (size_t)d.hc * d.n_embd;
    const size_t nstate = wubu_qwen4_state_floats(&d);
    const size_t nscr = wubu_qwen4_scratch_floats(&d);
    /* IN2_Q4_DUMPT=<out.f32>[.<name>]: dump one dequantised tensor so the dequantiser can be diffed against an
     * independent implementation (gguf-py) instead of being trusted. */
    if (getenv("IN2_Q4_DUMPT")) {
        const char * spec = getenv("IN2_Q4_DUMPT");
        char path[512], nm[128];
        const char * dot = strchr(spec, ':');
        snprintf(path, sizeof path, "%.*s", dot ? (int)(dot - spec) : (int) strlen(spec), spec);
        snprintf(nm, sizeof nm, "%s", dot ? dot + 1 : "blk.0.attn_qkv_gate.weight");
        gguf_tensor_info * ti = gguf_find_tensor(ctx, nm);
        if (!ti) { fprintf(stderr, "DUMPT: no tensor %s\n", nm); return 2; }
        int64_t n = 1; for (int dd = 0; dd < (int)ti->n_dims; ++dd) n *= ti->dims[dd];
        size_t nn = (size_t) n; (void) nn;
        float * t = malloc((size_t) n * sizeof(float));
        if (!gguf_read_tensor_f32(ctx, ti, t, n)) { fprintf(stderr, "DUMPT: dequant failed\n"); return 2; }
        FILE * o = fopen(path, "wb"); fwrite(t, sizeof(float), n, o); fclose(o);
        printf("DUMPT %s n=%zu -> %s\n", nm, n, path);
        free(t);
    }
    printf("dims: embd=%d hc=%d lr=%d experts=%d/%d ff=%d  streams=%zu state=%zu scratch=%zu (%.1f MB)\n",
           d.n_embd, d.hc, d.hc_lr, d.n_expert_use, d.n_expert, d.n_ff_exp, nstream, nstate, nscr,
           (double)nscr * 4 / 1e6);

    float *a = calloc(nstream, sizeof(float));
    float *b = calloc(nstream, sizeof(float));
    float *st1 = calloc(nstate, sizeof(float));
    float *st2 = calloc(nstate, sizeof(float));
    float *sc = malloc(nscr * sizeof(float));
    if (!a || !b || !st1 || !st2 || !sc) { fprintf(stderr, "alloc failed\n"); return 1; }
    /* Deterministic, non-trivial input: identical for both runs so a difference can only come from the layer. */
    for (size_t i = 0; i < nstream; ++i) { a[i] = b[i] = sinf((float)i * 0.017f) * 0.5f; }
    /* IN2_Q4_IN=<file>: one f32 vector of n_embd floats -- layer 0's real input embedding, replicated across the hc
     * streams. Parity against llama.cpp is only meaningful on the same input, so the synthetic vector has to be
     * replaceable with the reference's own. */
    const char * inf = getenv("IN2_Q4_IN");
    if (inf) {
        FILE * fi = fopen(inf, "rb");
        if (!fi) { fprintf(stderr, "cannot open %s\n", inf); return 2; }
        /* either one n_embd vector (replicated across the hc streams, as hc_init does) or an already hc-wide one */
        fseek(fi, 0, SEEK_END); const long fsz = ftell(fi); fseek(fi, 0, SEEK_SET);
        const int wide = (fsz == (long) (nstream * sizeof(float)));
        float * emb = malloc((size_t) (wide ? nstream : d.n_embd) * sizeof(float));
        const size_t want = wide ? nstream : (size_t) d.n_embd;
        if (fread(emb, sizeof(float), want, fi) != want) { fprintf(stderr, "short read %s\n", inf); return 2; }
        fclose(fi);
        if (wide) { memcpy(a, emb, nstream * sizeof(float)); memcpy(b, emb, nstream * sizeof(float)); }
        else for (int s = 0; s < d.hc; ++s)
            for (int i = 0; i < d.n_embd; ++i) { a[(size_t) s * d.n_embd + i] = emb[i]; b[(size_t) s * d.n_embd + i] = emb[i]; }
        double ss = 0; float mx = 0;
        for (int i = 0; i < d.n_embd; ++i) { ss += (double) emb[i] * emb[i]; if (fabsf(emb[i]) > mx) mx = fabsf(emb[i]); }
        printf("input: %s n=%zu wide=%d rms=%.6f max=%.6f first=%.6f\n", inf, want, wide, sqrt(ss / d.n_embd), mx, (double) emb[0]);
        free(emb);
    }

    memset(sc, 0, nscr * sizeof(float));
    /* A full-attention layer needs a position and a KV cache, so it goes through layer_step; the linear-attention
     * path keeps using layer_moe (which is layer_step with pos 0 and no cache). Cache: one slot, k and v each
     * [n_kv*hd] (wubu_q4_attn_cache_t in include/wubu_q4_attn.h). */
    wubu_q4_attn_cache_t cache1 = { 0 }, cache2 = { 0 };
    if (L.is_attn) {
        size_t kvn = (size_t) d.n_kv_attn * d.attn_hd;
        cache1.k = calloc(kvn, sizeof(float)); cache1.v = calloc(kvn, sizeof(float)); cache1.cap = 1;
        cache2.k = calloc(kvn, sizeof(float)); cache2.v = calloc(kvn, sizeof(float)); cache2.cap = 1;
    }
    /* IN2_Q4_SKIP_BLOCK=1: do NOT run blk.40 -- the head sees the input streams unchanged. This is the bisection
     * between the block and the head: the nextn head applied to the TRUNK's own final streams is out of distribution,
     * but a working LM head still returns a PEAKED distribution. If this comes back flat at ~6.2 like the draft path
     * does, the head's weights/dequant are at fault; if it is peaked, the block's output is. */
    const int skipblk = getenv("IN2_Q4_SKIP_BLOCK") != NULL;
    const int ok1 = skipblk ? 1 : (L.is_attn ? wubu_qwen4_layer_step(&L, &d, a, 0, &cache1, st1, sc)
                                             : wubu_qwen4_layer_moe(&L, &d, a, st1, sc));
    memset(sc, 0, nscr * sizeof(float));
    const int ok2 = skipblk ? 1 : (L.is_attn ? wubu_qwen4_layer_step(&L, &d, b, 0, &cache2, st2, sc)
                                             : wubu_qwen4_layer_moe(&L, &d, b, st2, sc));
    printf("layer_moe: run1=%s run2=%s\n", ok1 ? "ok" : "FAIL", ok2 ? "ok" : "FAIL");

    /* IN2_Q4_MTP_HEAD=1: run the draft head over the block's output and project to logits.
     * Layout is settled (docs/QWEN4EXP-ARCH.md): streams are [hc][n_embd], which IS upstream's [n_embd, hc].
     * The head's matrix has NO inject, so it is zero-padded to the mixer's (hc_lr + hc) rows rather than
     * handing the mixer a short buffer -- see the hc_head_down note in the doc. */
    if (getenv("IN2_Q4_MTP_HEAD") && L.is_attn) {
        int64_t nhn = 0, nd = 0, nu = 0;
        /* IN2_Q4_HEAD=trunk switches to the trunk's own head weights (output_hc_*). Applying the TRUNK's head to the
         * dumped streams must reproduce the trunk's own argmax; if it does not, the dump is not the tensor q4_model
         * feeds its head and every conclusion drawn from cur.D inherits that error. */
        const int trunkhead = getenv("IN2_Q4_HEAD") && strcmp(getenv("IN2_Q4_HEAD"), "trunk") == 0;
        const float *hn = load(ctx, il, trunkhead ? "output_hc_norm.weight" : "nextn.hc_head_norm.weight", &nhn);
        const float *hd = load(ctx, il, trunkhead ? "output_hc_down.weight" : "nextn.hc_head_down.weight", &nd);
        const float *hu = load(ctx, il, trunkhead ? "output_hc_up.weight"   : "nextn.hc_head_up.weight",   &nu);
        /* The model is NOT tied: output.weight is its own Q5_K [2048 x 248320] matrix (tools/q4_model.c:306 uses
         * exactly this tensor for the head that reproduces the reference argmax 381). I had earlier concluded "no
         * output.weight, tied to token_embd" and projected the draft through the embedding table -- through the WRONG
         * matrix, which is why the draft's logits were noise (top ~6.2, rank of the right token ~86,000). */
        gguf_tensor_info *te = gguf_find_tensor(ctx, "output.weight");
        if (!te) te = gguf_find_tensor(ctx, "token_embd.weight");
        if (!hn || !hd || !hu || !te) { printf("MTP head: missing tensors\n"); return 1; }

        const size_t ncol   = (size_t) d.hc * d.n_embd;         /* 8192 */
        const size_t nrows  = (size_t) d.hc_lr + d.hc;          /* 260  */
        float *down_pad = (float *) calloc(nrows * ncol, sizeof(float));
        memcpy(down_pad, hd, (size_t) d.hc_lr * ncol * sizeof(float));   /* rows 256..259 stay zero */
        float *mixed = (float *) calloc((size_t) d.n_embd, sizeof(float));
        /* include/wubu_hc.h: scratch >= hc*n_embd + (hc_lr+hc) + hc_lr + hc*n_embd --
         * a single (hc_lr+hc) short by 260 floats corrupted the heap ("malloc(): corrupted top size"). */
        float *sc2   = (float *) calloc(2 * ncol + 2 * ((size_t) d.hc_lr + d.hc), sizeof(float));
        int okm = wubu_hc_mix(a, hn, down_pad, hu, mixed, NULL, sc2, d.n_embd, d.hc, d.hc_lr, d.rms_eps);

        /* Tied projection: logits = token_embd @ mixed. The row stride is taken from the file (distance to the
         * next tensor's offset), because a guessed stride turns a correct matmul into a plausible wrong one. */
        /* NOT quantized_matmul: it has no case for IQ4_NL (type 20) and silently returns zeros (measured:
         * "logits sum=0.0000 argmax=0"). gguf_read_tensor_f32's dequantiser DOES support IQ4_NL
         * (gguf_reader.c:2021), so the tied projection uses the verified dequant and a plain dot. */
        int64_t ncols_v = te->dims[0], nrows_v = te->dims[1];
        size_t ne_v = (size_t) nrows_v * (size_t) ncols_v;
        float *Wf = (float *) malloc(ne_v * sizeof(float));
        if (!Wf || !gguf_read_tensor_f32(ctx, te, Wf, (int64_t) ne_v)) {
            printf("MTP head: token_embd dequant failed\n"); return 1;
        }
        double mnorm = 0.0; for (int i = 0; i < d.n_embd; ++i) mnorm += (double) mixed[i] * mixed[i];
        printf("MTP head: |mixed|=%.6f\n", sqrt(mnorm));
        float *logits = (float *) calloc((size_t) nrows_v, sizeof(float));
        for (int64_t r = 0; r < nrows_v; ++r) {
            const float *wr = Wf + (size_t) r * (size_t) ncols_v;
            double acc = 0.0;
            for (int64_t c = 0; c < ncols_v; ++c) acc += (double) wr[c] * mixed[c];
            logits[r] = (float) acc;
        }
        free(Wf);

        int64_t am = 0; double best = -1e30; int finite = 1; double sum = 0.0;
        for (int64_t i = 0; i < nrows_v; ++i) {
            if (!isfinite(logits[i])) { finite = 0; break; }
            sum += logits[i];
            if (logits[i] > best) { best = logits[i]; am = i; }
        }
        printf("MTP head: mix_ok=%d finite=%d logits sum=%.4f argmax=%lld logit=%.6f (vocab %lld)\n",
               okm, finite, sum, (long long) am, best, (long long) nrows_v);
        /* Top-5 plus the rank of a nominated token (IN2_MTP_WANT). Acceptance at small n is a coin flip; the RANK of
         * the trunk's own token in the draft's distribution is a graded signal that says whether the wiring is right
         * and merely approximate (rank 2-5) or wrong (rank in the hundreds). */
        if (finite) {
            int64_t top[5] = { -1, -1, -1, -1, -1 };
            for (int64_t i = 0; i < nrows_v; ++i) {
                for (int s = 0; s < 5; ++s) {
                    if (top[s] < 0 || logits[i] > logits[top[s]]) {
                        for (int t = 4; t > s; --t) top[t] = top[t - 1];
                        top[s] = i; break;
                    }
                }
            }
            printf("MTP top5:");
            for (int s = 0; s < 5; ++s) printf(" %lld(%.3f)", (long long) top[s], (double) logits[top[s]]);
            printf("\n");
            const char *want = getenv("IN2_MTP_WANT");
            if (want) {
                int64_t w = atoll(want), rank = 0;
                for (int64_t i = 0; i < nrows_v; ++i) if (logits[i] > logits[w]) rank++;
                printf("MTP want %lld: logit %.4f rank %lld of %lld\n", (long long) w, (double) logits[w],
                       (long long) rank + 1, (long long) nrows_v);
            }
        }
        for (int64_t i = 1; i < ctx->n_tensors; ++i) { (void) i; break; }
        free(down_pad); free(mixed); free(sc2); free(logits);
    }

    if (!ok1 || !ok2) return 1;

    int finite = 1, same = 1;
    double sa = 0, sb = 0; float maxa = 0, maxb = 0;
    for (size_t i = 0; i < nstream; ++i) {
        if (!isfinite(a[i]) || !isfinite(b[i])) finite = 0;
        if (memcmp(&a[i], &b[i], sizeof(float)) != 0) same = 0;
        sa += (double)a[i]; sb += (double)b[i];
        if (fabsf(a[i]) > maxa) maxa = fabsf(a[i]);
        if (fabsf(b[i]) > maxb) maxb = fabsf(b[i]);
    }
    int stsame = memcmp(st1, st2, nstate * sizeof(float)) == 0;
    printf("out: finite=%s bit-identical=%s  sum1=%.6f sum2=%.6f  max|y|=%.6f  state_identical=%s\n",
           finite ? "yes" : "NO", same ? "yes" : "NO", sa, sb, maxa, stsame ? "yes" : "NO");

    /* A layer that maps its input to itself would pass everything above; report the change magnitude too. */
    double diff = 0;
    for (size_t i = 0; i < nstream; ++i) {
        double orig = sin((double)i * 0.017) * 0.5;
        diff += fabs((double)a[i] - orig);
    }
    printf("mean |out - in| = %.6f\n", diff / (double)nstream);

    /* Magnitude and change are part of the gate. Without them a layer that produced 1e8 of garbage passed, which is
     * exactly what happened on the first run against the real weights: finite and deterministic are necessary, not
     * sufficient. The bounds are deliberately loose -- this is a sanity gate, not a parity gate. */
    const int bounded = (maxa < 1e3f) && (maxa > 0.0f);
    const int changed = (diff / (double)nstream) > 1e-6;
    printf("gate: finite=%d deterministic=%d bounded(max|y|<1e3)=%d changed=%d\n", finite, same, bounded, changed);
    const int pass = finite && same && stsame && bounded && changed;
    printf("%s\n", pass ? "Q4 LAYER RUN OK" : "Q4 LAYER RUN FAILED");
    return pass ? 0 : 1;
}
