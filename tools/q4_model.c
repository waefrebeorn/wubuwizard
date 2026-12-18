// q4_model.c -- run the model from a token id: embedding -> layers 0..N-1 -> (optionally) head.
//
// This is the prefix form of the driver: it starts from `token_embd` rather than from a reference tensor, so it measures the path a
// real forward pass takes (embedding broadcast to hc streams, then the layer function), and it stops after N layers so each layer can
// be validated against the reference before the next is trusted.
//
// Two things it refuses to fake:
//   - PLE. Layer 1 needs the 160M-row per-layer table from shard 2; until that is wired the run stops when it reaches a PLE layer
//     instead of silently skipping the addition.
//   - the indexer. It is implemented for the score (verified) but not yet wired into attention, and it is only inert while no pool is
//     complete (positions < 4*kpool = 16). Runs at or beyond that length are refused rather than reported as parity.
//
// Build: make q4_model
// Usage: ./q4_model <shard1.gguf> <refdir> <token_id> <n_layers> [n_pos]

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "gguf_reader.h"
#include "wubu_qwen4_layer.h"
#include "wubu_q4_attn.h"
#include "wubu_dequant_iq4nl.h"
#include "wubu_ple.h"
#include "wubu_hc.h"

#define NE 2048
#define HC 4

static float *ldg(gguf_ctx *c, const char *n, int64_t *nn, int required)
{
    gguf_tensor_info *t = gguf_find_tensor(c, n);
    if (!t) { if (required) fprintf(stderr, "missing %s\n", n); return NULL; }
    int64_t k = 1; for (int i = 0; i < t->n_dims; ++i) k *= t->dims[i];
    float *o = malloc((size_t) k * sizeof(float));
    if (!gguf_read_tensor_f32(c, t, o, k)) { fprintf(stderr, "dequant %s failed\n", n); return NULL; }
    *nn = k; return o;
}

static float *ldref(const char *d, const char *n, int64_t *nn)
{
    char p[512]; snprintf(p, sizeof p, "%s/%s.f32", d, n);
    FILE *f = fopen(p, "rb"); if (!f) return NULL;
    fseek(f, 0, SEEK_END); long z = ftell(f); fseek(f, 0, SEEK_SET);
    float *o = malloc((size_t) z);
    if (fread(o, 1, (size_t) z, f) != (size_t) z) { fclose(f); free(o); return NULL; }
    fclose(f); *nn = z / 4; return o;
}

static void cmp(const char *w, const float *a, const float *b, int64_t n)
{
    if (!b) { printf("  %-22s (no reference dumped)\n", w); return; }
    double sa = 0, sb = 0, sab = 0; float mx = 0;
    for (int64_t i = 0; i < n; ++i) {
        sa += (double) a[i] * a[i]; sb += (double) b[i] * b[i]; sab += (double) a[i] * b[i];
        if (fabsf(a[i] - b[i]) > mx) mx = fabsf(a[i] - b[i]);
    }
    printf("  %-22s our_rms=%9.6f ref_rms=%9.6f max|d|=%9.6f cos=%9.6f\n", w,
           sqrt(sa / n), sqrt(sb / n), (double) mx, sab / sqrt(sa * sb + 1e-30));
}

/* layer schedule, straight from the metadata: 1 = linear attention, 0 = full attention */
static int is_recr(int il) { return (il % 4) != 3; }
static int is_ple_layer(int il) { return il == 1; }

int main(int argc, char **argv)
{
    if (argc < 6) { fprintf(stderr, "usage: %s <shard1> <refdir> <token_id> <n_layers> <n_pos> [shard2]\n", argv[0]); return 2; }
    const int tok = atoi(argv[3]), nlay = atoi(argv[4]);
    const int npos = atoi(argv[5]);
    if (npos < 1) { fprintf(stderr, "n_pos must be >= 1\n"); return 2; }
    if (npos > 15) { fprintf(stderr, "refusing: %d positions; the indexer stops being inert at 4*kpool=16 and is not wired yet\n", npos); return 2; }

    gguf_ctx *c = gguf_open(argv[1]);
    if (!c || !gguf_buffer_data(c)) { fprintf(stderr, "gguf open failed\n"); return 2; }

    wubu_q4_dims_t d; memset(&d, 0, sizeof d);
    d.n_embd = NE; d.hc = HC; d.hc_lr = 256;
    d.n_k_head = 16; d.d_k = 128; d.n_v_head = 32; d.d_v = 128;
    d.key_dim = 2048; d.conv_dim = 8192; d.dt_rank = 32; d.d_conv = 4;
    d.n_expert = 256; d.n_expert_use = 8; d.n_ff_exp = 512; d.n_ff_shexp = 512;
    d.n_head_attn = 16; d.n_kv_attn = 2; d.attn_hd = 256; d.rope_dim = 64; d.rope_base = 10000000.0f;
    d.rms_eps = 1e-6f; d.qscale = 1.0f;

    /* ---- PLE (layer 1 only): weights in shard 1, the 160M-row table in shard 2 ---- */
    wubu_ple_t ple; wubu_ple_state_t plest; memset(&ple, 0, sizeof ple); memset(&plest, 0, sizeof plest);
    int ple_ready = 0;
    gguf_ctx *c2 = NULL;
    if (nlay > 1) {
        static const uint64_t mult_src[3] = { 23703573157769ULL, 20109073645365ULL, 8052911324071ULL };
        static const int64_t off_src[16] = { 0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
                                             80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747 };
        static const int64_t voc_src[16] = { 10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                                             10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339 };
        ple.n_embd = NE; ple.hc = HC; ple.head_dim = 128; ple.n_heads = 16; ple.per_gram = 8;
        ple.ngram = 3; ple.kern = 4; ple.dilation = 3; ple.eos_id = 248044;
        ple.mult = mult_src; ple.vocab = voc_src; ple.offset = off_src;
        int64_t z1 = 0;
        #define PLEW(field, nm, must) do { ple.field = ldg(c, nm, &z1, must); if (must && !ple.field) { fprintf(stderr, "PLE weight %s missing\n", nm); return 2; } } while (0)
        PLEW(w_key, "blk.1.ple_key.weight", 1);
        PLEW(w_value, "blk.1.ple_value.weight", 1);
        PLEW(w_norm_key, "blk.1.ple_norm_key.weight", 1);
        PLEW(w_norm_query, "blk.1.ple_norm_query.weight", 1);
        PLEW(w_norm_conv, "blk.1.ple_norm_conv.weight", 1);
        PLEW(w_conv1d, "blk.1.ple_conv1d.weight", 1);
        if (argc < 7) { fprintf(stderr, "layers > 1 need the shard-2 path as the last argument (the PLE table)\n"); return 2; }
        c2 = gguf_open(argv[6]);
        if (!c2 || !gguf_buffer_data(c2)) { fprintf(stderr, "shard 2 open failed\n"); return 2; }
        gguf_tensor_info *tt = gguf_find_tensor(c2, "per_layer_token_embd.weight");
        if (!tt) { fprintf(stderr, "per_layer_token_embd.weight not in shard 2\n"); return 2; }
        if (tt->ggml_type != 20 && tt->ggml_type != GGML_TYPE_Q8_0) {
            fprintf(stderr, "PLE table type %d, expected IQ4_NL (20) or Q8_0 (8)\n", tt->ggml_type); return 2;
        }
        ple.table = (const uint8_t *) c2->data_blob + tt->data_offset;
        ple.table_type = tt->ggml_type;
        ple.row_bytes = gguf_raw_size(tt->ggml_type, tt->dims[0]);
        ple.n_rows = tt->dims[1];
        if (!wubu_ple_state_init(&ple, &plest)) { fprintf(stderr, "PLE state init failed\n"); return 2; }
        printf("PLE: table %lld rows x %zu B (%.1f GB), 16 rows/token\n",
               (long long) ple.n_rows, ple.row_bytes, (double) ple.n_rows * ple.row_bytes / 1e9);
        ple_ready = 1;
    }

    /* embedding row: IQ4_NL, 2048 values per row = 64 blocks of 18 bytes */
    gguf_tensor_info *te = gguf_find_tensor(c, "token_embd.weight");
    if (!te) { fprintf(stderr, "no token_embd\n"); return 2; }
    if (te->ggml_type != 20) { fprintf(stderr, "token_embd is type %d, expected IQ4_NL (20)\n", te->ggml_type); return 2; }
    const size_t emb_row = (size_t) (te->dims[0] / 32) * 18;
    const uint8_t *ebase = (const uint8_t *) c->data_blob + te->data_offset;

    const size_t hcdim = (size_t) NE * HC;
    const size_t nscr = wubu_qwen4_scratch_floats(&d);
    const size_t nstate = wubu_qwen4_state_floats(&d);
    printf("model: %d layers, scratch %.1f KB/layer, state %.1f KB/layer, embedding row %zu B\n",
           nlay, (double) nscr * 4 / 1024, (double) nstate * 4 / 1024, emb_row);

    float *scratch = malloc(nscr * sizeof(float));
    /* Recurrent state is PER LAYER. Sharing one buffer across layers is silently catastrophic: each layer's conv history
     * and delta matrix are then polluted by the previous layer's, which reads as "the delta block is wrong at layer 2"
     * when the block is fine. The reference keeps n_layer separate states and so must we. */
    float *states = calloc((size_t) nlay * nstate, sizeof(float));
    if (!states) { fprintf(stderr, "state alloc failed\n"); return 2; }
    /* Likewise one KV cache per attention layer. */
    wubu_q4_attn_cache_t *kvs = calloc((size_t) nlay, sizeof(*kvs));
    for (int i = 0; i < nlay; ++i) {
        kvs[i].cap = npos; kvs[i].len = 0;
        kvs[i].k = calloc((size_t) npos * d.n_kv_attn * d.attn_hd, sizeof(float));
        kvs[i].v = calloc((size_t) npos * d.n_kv_attn * d.attn_hd, sizeof(float));
        if (!kvs[i].k || !kvs[i].v) { fprintf(stderr, "kv alloc failed\n"); return 2; }
    }
    float *streams = malloc(hcdim * sizeof(float));
    const char *dumppfx = getenv("IN2_DUMP_H");   /* per-position capture, for the acceptance harness */
    float *emb = malloc(NE * sizeof(float));

    /* IN2_IDS=<file>: int32 token ids, one per position. Without it every position repeats the single token --
     * degenerate but NOT refused, which is what this comment used to claim. A real text prefix is required for any
     * acceptance measurement, because acceptance is a rate over positions. */
    int32_t *ids = NULL; int nids = 0;
    { const char *idsf = getenv("IN2_IDS");
      if (idsf) {
          FILE *fi = fopen(idsf, "rb");
          if (!fi) { fprintf(stderr, "cannot open %s\n", idsf); return 2; }
          fseek(fi, 0, SEEK_END); long nb = ftell(fi); fseek(fi, 0, SEEK_SET);
          nids = (int) (nb / (long) sizeof(int32_t));
          ids = (int32_t *) malloc((size_t) nids * sizeof(int32_t));
          if (!ids || fread(ids, sizeof(int32_t), (size_t) nids, fi) != (size_t) nids) {
              fprintf(stderr, "short read %s\n", idsf); return 2; }
          fclose(fi);
          printf("ids: %d from %s (first %d, last %d)\n", nids, idsf, ids[0], ids[nids - 1]);
      } }

    int ok = 1;
    for (int p = 0; p < npos && ok; ++p) {
        const int t = (ids && p < nids) ? ids[p] : tok;
        wubu_dequant_iq4nl_row(ebase + (size_t) t * emb_row, emb, NE);
        for (int s = 0; s < HC; ++s) memcpy(streams + (size_t) s * NE, emb, NE * sizeof(float));
        {   int64_t ni = 0; char f2[128]; snprintf(f2, sizeof f2, "hc_init_Lg_0");
            float *ri = ldref(argv[2], f2, &ni);
            if (ri && ni == (int64_t) hcdim) cmp("hc_init (embedding)", streams, ri, hcdim);
        }

        for (int il = 0; il < nlay; ++il) {
            if (is_ple_layer(il)) {
                if (!ple_ready) { printf("STOP: layer %d needs PLE and it was not initialised\n", il); ok = 0; break; }
                /* predecessors of this token inside the sequence, oldest first; the table is read row by row */
                if (!wubu_ple_step(&ple, &plest, NULL, 0, tok, streams, streams)) {
                    fprintf(stderr, "PLE step failed at layer %d\n", il); ok = 0; break;
                }
                /* the reference's ple_conv_out is the conv term alone, not the sum, so it is not comparable to `streams`;
                 * comparing them produced a confidently wrong number once. */
                printf("layer %d PLE applied\n", il);
                { const char *dp = getenv("IN2_DUMP_PLE");
                  if (dp) { FILE *f2 = fopen(dp, "wb");
                      if (f2) { fwrite(streams, sizeof(float), (size_t) hcdim, f2); fclose(f2); }
                      char b2[640];
                      snprintf(b2, sizeof b2, "%s.emb", dp); f2 = fopen(b2, "wb");
                      if (f2) { fwrite(plest.emb, sizeof(float), 2048, f2); fclose(f2); }
                      snprintf(b2, sizeof b2, "%s.key", dp); f2 = fopen(b2, "wb");
                      if (f2) { fwrite(plest.key, sizeof(float), (size_t) hcdim, f2); fclose(f2); }
                      snprintf(b2, sizeof b2, "%s.val", dp); f2 = fopen(b2, "wb");
                      if (f2) { fwrite(plest.value, sizeof(float), 2048, f2); fclose(f2); }
                      snprintf(b2, sizeof b2, "%s.co", dp); f2 = fopen(b2, "wb");
                      if (f2) { fwrite(plest.co, sizeof(float), (size_t) hcdim, f2); fclose(f2); } } }
            }

            wubu_q4_layer_t L; memset(&L, 0, sizeof L);
            char nm[160]; int64_t z = 0;
            #define REQ(field, fam) do { snprintf(nm, sizeof nm, "blk.%d." fam, il); L.field = ldg(c, nm, &z, 1); \
                if (!L.field) { ok = 0; break; } } while (0)
            REQ(hc_attn_norm, "hc_attn_norm.weight");
            REQ(hc_attn_down_inject, "hc_attn_down_inject.weight");
            REQ(hc_attn_up, "hc_attn_up.weight");
            REQ(hc_ffn_norm, "hc_ffn_norm.weight");
            REQ(hc_ffn_down_inject, "hc_ffn_down_inject.weight");
            REQ(hc_ffn_up, "hc_ffn_up.weight");
            REQ(ffn_gate_inp, "ffn_gate_inp.weight");
            REQ(ffn_gate_exps, "ffn_gate_exps.weight");
            REQ(ffn_up_exps, "ffn_up_exps.weight");
            REQ(ffn_down_exps, "ffn_down_exps.weight");
            REQ(ffn_gate_shexp, "ffn_gate_shexp.weight");
            REQ(ffn_up_shexp, "ffn_up_shexp.weight");
            REQ(ffn_down_shexp, "ffn_down_shexp.weight");
            snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp_shexp.weight", il);
            L.ffn_gate_inp_shexp = ldg(c, nm, &z, 0);
            if (!ok) break;

            if (is_recr(il)) {
                L.is_attn = 0;
                REQ(attn_qkv_gate, "attn_qkv_gate.weight");
                REQ(ssm_conv1d, "ssm_conv1d.weight");
                REQ(ssm_beta_alpha, "ssm_beta_alpha.weight");
                REQ(ssm_a, "ssm_a");
                REQ(ssm_dt_bias, "ssm_dt.bias");
                REQ(ssm_norm, "ssm_norm.weight");
                REQ(ssm_out, "ssm_out.weight");
            } else {
                L.is_attn = 1;
                REQ(attn_q, "attn_q.weight");
                REQ(attn_k, "attn_k.weight");
                REQ(attn_v, "attn_v.weight");
                REQ(attn_o, "attn_output.weight");
                REQ(attn_q_norm, "attn_q_norm.weight");
                REQ(attn_k_norm, "attn_k_norm.weight");
            }
            if (!ok) break;

            /* IN2_Q4_PER_LAYER_REF=1: start each layer from the reference's own input streams instead of our drifted
             * ones. That separates "this layer's arithmetic is wrong" from "the previous layers' error propagated",
             * which are indistinguishable in a chain but have opposite fixes. */
            if (getenv("IN2_Q4_PER_LAYER_REF") && il > 0) {
                char fi[128]; int64_t ni = 0;
                snprintf(fi, sizeof fi, "l_last_L%d_0", il - 1);
                float *ri = ldref(argv[2], fi, &ni);
                if (ri && ni >= (int64_t) (p + 1) * hcdim) memcpy(streams, ri + (size_t) p * hcdim, hcdim * sizeof(float));
            }
            if (!wubu_qwen4_layer_step(&L, &d, streams, p, L.is_attn ? &kvs[il] : NULL, states + (size_t) il * nstate, scratch)) {
                fprintf(stderr, "layer %d step failed\n", il); ok = 0;
            }
            { const char *dp = getenv("IN2_DUMP_STREAMS");
              if (dp && ok) { char fn2[512]; snprintf(fn2, sizeof fn2, "%s_L%d.f32", dp, il);
                  FILE *f2 = fopen(fn2, "wb");
                  if (f2) { fwrite(streams, sizeof(float), (size_t)(p + 1) * hcdim, f2); fclose(f2); } } }

            char fn[128]; int64_t nl = 0;
            snprintf(fn, sizeof fn, "l_last_L%d_0", il);
            float *rl = ldref(argv[2], fn, &nl);
            printf("layer %d (%s):\n", il, L.is_attn ? "full attention" : "linear attention");
            if (rl && nl >= (int64_t) (p + 1) * hcdim) cmp("l_last", streams, rl + (size_t) p * hcdim, hcdim);

            #define FREE(field) free((void *) L.field)
            FREE(hc_attn_norm); FREE(hc_attn_down_inject); FREE(hc_attn_up);
            FREE(hc_ffn_norm); FREE(hc_ffn_down_inject); FREE(hc_ffn_up);
            FREE(ffn_gate_inp); FREE(ffn_gate_exps); FREE(ffn_up_exps); FREE(ffn_down_exps);
            FREE(ffn_gate_shexp); FREE(ffn_up_shexp); FREE(ffn_down_shexp);
            if (L.ffn_gate_inp_shexp) FREE(ffn_gate_inp_shexp);
            if (L.is_attn) { FREE(attn_q); FREE(attn_k); FREE(attn_v); FREE(attn_o); FREE(attn_q_norm); FREE(attn_k_norm); }
            else { FREE(attn_qkv_gate); FREE(ssm_conv1d); FREE(ssm_beta_alpha); FREE(ssm_a); FREE(ssm_dt_bias); FREE(ssm_norm); FREE(ssm_out); }
        }
    }
    /* ---- head: the final mixer IS the norm, then output.weight ---- */
    if (ok && nlay == 40) {
        int64_t ng = 0, nd = 0, nu = 0;
        float *gamma = ldg(c, "output_hc_norm.weight", &ng, 1);
        float *down  = ldg(c, "output_hc_down.weight", &nd, 1);
        float *up    = ldg(c, "output_hc_up.weight", &nu, 1);
        if (!gamma || !down || !up) return 1;
        if (ng != (int64_t) hcdim || nd != (int64_t) 256 * hcdim || nu != (int64_t) 256 * hcdim) {
            fprintf(stderr, "head shapes: gamma %lld down %lld up %lld\n",
                    (long long) ng, (long long) nd, (long long) nu);
            return 1;
        }
        /* the head has no inject rows: pad the merged down buffer with hc zero rows, which are only read for inject_out */
        float *dinj = calloc((size_t) (256 + HC) * hcdim, sizeof(float));
        memcpy(dinj, down, (size_t) nd * sizeof(float));
        /* include/wubu_hc.h: scratch >= hc*n_embd + (hc_lr+hc) + hc_lr + hc*n_embd. The old size was
         * hcdim + 260 + HC + 256 + 2*NE + 16 = 12824 floats, i.e. one whole hcdim (8192) short of the 16900 needed:
         * an out-of-bounds WRITE inside hc_matvec (ASAN: wubu_hc.c:37 via wubu_hc_mix wubu_hc.c:84). It stayed
         * invisible for as long as the heap layout happened to absorb it, and surfaced as "malloc(): corrupted top
         * size" the moment a 16-byte allocation was added before it. */
        float *hscr = malloc((size_t) (2 * hcdim + 2 * (256 + HC)) * sizeof(float));
        float *mixed = calloc(NE, sizeof(float)), *inj = calloc(HC, sizeof(float));
        if (!wubu_hc_mix(streams, gamma, dinj, up, mixed, inj, hscr, NE, HC, 256, d.rms_eps)) {
            fprintf(stderr, "head mix failed\n"); return 1;
        }
        /* IN2_DUMP_H=<prefix>: dump the two trunk states the MTP draft path needs -- the hc-wide residual
         * (hc*n_embd, gamma of nextn.hnorm) and the collapsed hidden (n_embd, what eh_proj concatenates). */
        { const char *dp = getenv("IN2_DUMP_H");
          if (dp) {
              char p1[512], p2[512];
              snprintf(p1, sizeof p1, "%s.streams.f32", dp);
              snprintf(p2, sizeof p2, "%s.mixed.f32", dp);
              FILE *f1 = fopen(p1, "wb"), *f2 = fopen(p2, "wb");
              if (f1) { fwrite(streams, sizeof(float), (size_t) NE * HC, f1); fclose(f1); }
              if (f2) { fwrite(mixed,   sizeof(float), (size_t) NE,      f2); fclose(f2); }
              printf("dumped %s.streams.f32 (%d floats) and .mixed.f32 (%d floats)\n", dp, NE * HC, NE);
          } }
        char fh[128]; int64_t nr = 0;
        snprintf(fh, sizeof fh, "result_norm_Lg_0");
        float *rn = ldref(argv[2], fh, &nr);
        printf("head:\n");
        if (rn && nr == NE) cmp("result_norm", mixed, rn, NE);

        gguf_tensor_info *tw = gguf_find_tensor(c, "output.weight");
        if (!tw || tw->ggml_type != 13) { fprintf(stderr, "output.weight missing or not Q5_K\n"); return 1; }
        const int64_t n_out = tw->dims[1], n_in = tw->dims[0];
        const size_t rowb = (size_t) (n_in / 256) * 176;
        const uint8_t *wb = (const uint8_t *) c->data_blob + tw->data_offset;
        float *buf = malloc((size_t) n_in * sizeof(float));
        float *logits = malloc((size_t) n_out * sizeof(float));
        float *ref = NULL; int64_t nlog = 0;
        snprintf(fh, sizeof fh, "result_output_Lg_0");
        ref = ldref(argv[2], fh, &nlog);
        int amax = -1; float amaxv = -INFINITY, refv = -INFINITY; int ramax = -1;
        double sa = 0, sb = 0, sab = 0; float mx = 0;
        for (int64_t o = 0; o < n_out; ++o) {
            gguf_dequantize(wb + (size_t) o * rowb, tw->ggml_type, n_in, buf);
            double acc = 0;
            for (int64_t i = 0; i < n_in; ++i) acc += (double) buf[i] * mixed[i];
            const float y = (float) acc;
            logits[o] = y;
            if (y > amaxv) { amaxv = y; amax = (int) o; }
            if (ref && o < nlog) {
                if (ref[o] > refv) { refv = ref[o]; ramax = (int) o; }
                sa += (double) y * y; sb += (double) ref[o] * ref[o]; sab += (double) y * ref[o];
                if (fabsf(y - ref[o]) > mx) mx = fabsf(y - ref[o]);
            }
        }
        /* dump full logits keyed to the table path so Q8_0 vs IQ4_NL can be diffed */
        {
            char base[256], tbl[256];
            snprintf(tbl, sizeof tbl, "%s", argv[6] ? argv[6] : "table");
            const char *b = strrchr(tbl, '/');
            snprintf(base, sizeof base, "%s.logits.f32", b ? b + 1 : tbl);
            FILE *lf = fopen(base, "wb");
            if (lf) { fwrite(logits, sizeof(float), (size_t) n_out, lf); fclose(lf);
                      printf("  dumped full logits -> %s (%ld floats)\n", base, (long) n_out); }
            else printf("  (could not open %s for logits dump)\n", base);
        }
        printf("  logits: our argmax %d (%.6f)\n", amax, (double) amaxv);
        if (ref) {
            printf("          ref argmax %d (%.6f)   %s\n", ramax, (double) refv, amax == ramax ? "MATCH" : "MISMATCH");
            printf("          logits cos=%9.6f max|d|=%9.6f\n", sab / sqrt(sa * sb + 1e-30), (double) mx);
        }
    }
    printf("%s\n", ok ? "MODEL PREFIX OK" : "MODEL PREFIX STOPPED");
    return ok ? 0 : 1;
}
