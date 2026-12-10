/**
 * gen_text_mtp.c — MTP speculative decode with verification.
 * DRAFT_N=2 (blog: 83% acceptance at 2, 50% at 4). Max 2 recommended.
 *
 * LOADS TWO MODEL FILES:
 *   Main: main GGUF (regular model, layers 0-39)
 *   MTP:  MTP GGUF (blk.40 head only — streams from file, no blob)
 *
 * These are DIFFERENT quantizations — base weights are only in the regular file.
 *
 * Flow per iteration:
 *   1. Emit main model's prediction (argmax of last_logits)
 *   2. Generate 2 draft tokens via MTP head (blk.40 from MTP model)
 *   3. Checkpoint model state
 *   4. Forward main_token through main -> verify_logits
 *   5. Check draft[1] against main's prediction:
 *      - MATCH: emit draft[1] (2 tokens for 1 main forward)
 *      - MISMATCH: rollback, emit main's real prediction instead
 *   6. Update h_39 + last_logits for next iteration
 *
 * Build: make gen_text_mtp
 * Usage: MTP=1 OMP_NUM_THREADS=16 ./gen_text_mtp "Hello" 64
 * Without MTP: behaves like gen_text (1 token per step)
 * With MTP: 2-draft speculative decode with accept/reject
 */
#include "wubu_model.h"
#include "wubu_ssm.h"
#include "wubu_moe.h"
#include "wubu_tokenizer.h"
#include "wubu_edit_burst.h"

/* EDIT_FILE probe state (teacher-forced burst-coincidence measurement) */
static uint32_t *g_edit_ftoks = NULL;
static int g_edit_ntok = 0;
static int g_edit_prime = 0;
#include "gguf_reader.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <signal.h>
#include "wubu_core_dumps.h"

#define DRAFT_N 2

static volatile int g_stop = 0;
static void handle_sigint(int sig) { (void)sig; g_stop = 1; }
static double wall_clock(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int argmax(float *logits, int vs) {
    int mi = 0; float mv = logits[0];
    for (int i = 1; i < vs; i++) if (logits[i] > mv) { mv = logits[i]; mi = i; }
    return mi;
}

static void get_embd(wubu_model_t *mdl, int token, float *out, FILE *emb_file) {
    int D = D_MODEL;
    if (mdl->use_embedding_file && emb_file) {
        fseek(emb_file, (long long)token * D * sizeof(float), SEEK_SET);
        size_t n = fread(out, sizeof(float), D, emb_file);
        if (n != (size_t)D) memset(out, 0, D * sizeof(float));
        return;
    }
    /* Quantized-lazy GGUF embeddings (IQ2_XXS token_embd): the old code only
     * handled an eager f32 buffer, so quantized models silently got ZEROS
     * (the '!!!!' degeneration). The model API owns the quantized row read. */
    if (!wubu_model_embed_token(mdl, token, out))
        memset(out, 0, D * sizeof(float));
}

/* llama.cpp draft-mtp process(): run blk.40 over one processed token so the
 * draft KV cache holds every position (h = target streams at the PREVIOUS
 * position, e = token embedding; the first token pairs with a zero h row).
 * Draft steps then attend over the full processed prefix, not just themselves.
 * Logits are discarded; the res chain is reseeded by the next draft call. */
static void mtp_process_entry(wubu_model_t *mdl, const float *h_prev,
                              const float *embd_tok, float *scratch_logits) {
    if (!mdl->mtp.loaded) return;
    wubu_mtp_draft_forward(mdl, h_prev, embd_tok, 1, scratch_logits);
}

int main(int argc, char **argv) {
    const char *main_model = "/home/wubu2/models/qwen3.6-35b-a3b-UD-IQ2_M.gguf";
    const char *mtp_model  = "/home/wubu2/models/qwen3.6-35b-a3b-MTP-UD-IQ2_M.gguf";
    const char *env_mm = getenv("MODEL");
    const char *env_mtp = getenv("MTP_MODEL");
    if (env_mm) main_model = env_mm;
    if (env_mtp) mtp_model = env_mtp;
    const char *prompt = "The meaning of life is";
    int max_tokens = 32;
    /* NOTE: D_MODEL reads WUBU_DIMS, zero until wubu_model_init sets it from the
     * file. Reading it here (pre-init) made every D-sized buffer 0 bytes. */
    int use_mtp = getenv("MTP") != NULL;
    int verbose = getenv("VERBOSE") != NULL;

    if (argc > 1) prompt = argv[1];
    if (argc > 2) max_tokens = atoi(argv[2]);

    signal(SIGINT, handle_sigint);

    // ====== Load MAIN model (regular GGUF, layers 0-39) ======
    wubu_model_t mdl;
    if (!wubu_model_init(&mdl, main_model)) return 1;
    mdl.enable_moe = true;
    const int D = D_MODEL;   /* dims are live only after init */

    // ====== Load MTP head in-file (blk.40 lives in the main GGUF set) ======
    if (use_mtp) {
        if (!wubu_mtp_load(&mdl.mtp, NULL, mdl.gguf_ctx, NULL)) {
            fprintf(stderr, "MTP head not available in main model file\n");
            use_mtp = 0;
        } else {
            fprintf(stderr, "MTP head loaded (%d draft tokens, in-file mode)\n", DRAFT_N);
        }
    }

    wubu_tokenizer_t tok;
    if (!wubu_tokenizer_init(&tok, main_model)) { wubu_model_free(&mdl); return 1; }

    int vs = mdl.vocab_size;
    int prompt_tokens[1024];
    int n_prompt = wubu_tokenizer_encode(&tok, prompt, prompt_tokens, 1024);
    if (n_prompt <= 0) { prompt_tokens[0] = tok.bos_id >= 0 ? tok.bos_id : 248044; n_prompt = 1; }

    /* EDIT_FILE: prime with the file's first EDIT_PRIME tokens instead of argv prompt */
    if (getenv("EDIT_FILE")) {
        const char *ef = getenv("EDIT_FILE");
        FILE *f = fopen(ef, "rb");
        if (!f) { fprintf(stderr, "EDIT_FILE: cannot open %s\n", ef); return 1; }
        fseek(f, 0, SEEK_END); long fsz = ftell(f); fseek(f, 0, SEEK_SET);
        char *ftext = (char *)malloc((size_t)fsz + 1);
        if (!ftext || fread(ftext, 1, (size_t)fsz, f) != (size_t)fsz) { fclose(f); return 1; }
        ftext[fsz] = 0; fclose(f);
        const int tok_cap = (int)fsz + 1024;
        int *toks = (int *)malloc((size_t)tok_cap * sizeof(int));
        g_edit_ntok = wubu_tokenizer_encode(&tok, ftext, toks, tok_cap);
        free(ftext);
        if (g_edit_ntok <= 0) { free(toks); fprintf(stderr, "EDIT_FILE: tokenize failed\n"); return 1; }
        g_edit_ftoks = (uint32_t *)toks;
        g_edit_prime = getenv("EDIT_PRIME") ? atoi(getenv("EDIT_PRIME")) : 256;
        if (g_edit_prime > 1000) g_edit_prime = 1000;
        if (g_edit_prime > g_edit_ntok) g_edit_prime = g_edit_ntok;
        n_prompt = g_edit_prime;
        for (int i = 0; i < n_prompt; i++) prompt_tokens[i] = toks[i];
        fprintf(stderr, "EDIT_FILE: %d tokens, priming with first %d\n", g_edit_ntok, n_prompt);
    }
    fprintf(stderr, "Prompt: %d tokens\n", n_prompt);

    // Embeddings for prompt
    float *embd = (float *)malloc(n_prompt * D * sizeof(float));
    FILE *emb_file = NULL;
    if (mdl.use_embedding_file) {
        emb_file = fopen("data/qwen36_embeddings_c.bin.raw", "rb");
        if (!emb_file) { free(embd); wubu_model_free(&mdl); return 1; }
    }
    for (int i = 0; i < n_prompt; i++)
        get_embd(&mdl, prompt_tokens[i], embd + i * D, emb_file);

    // Prefill: get logits + h_39 via save_last_hidden
    float *logits_buf = (float *)malloc(n_prompt * vs * sizeof(float));
    /* HC models save [d*hc] streams here; the old stack float[D] overflowed. */
    float *h_39 = (float *)malloc((size_t)D * (mdl.hc_count > 1 ? (size_t)mdl.hc_count : 1) * sizeof(float));
    const int dhc_all = D * (mdl.hc_count > 1 ? mdl.hc_count : 1);
    float *xs_all = (float *)malloc((size_t)n_prompt * dhc_all * sizeof(float));
    float *h_prev_save = (float *)malloc((size_t)dhc_all * sizeof(float));
    double t0 = wall_clock();
    mdl.save_last_hidden = h_39;
    mdl.save_all_hidden = xs_all;
    mdl.ple_tokens = prompt_tokens;   /* PLE n-gram input: embd path does not set it */
    wubu_model_forward_from_embd(&mdl, embd, 1, n_prompt, logits_buf);
    mdl.save_last_hidden = NULL;
    mdl.save_all_hidden = NULL;
    double t_prefill = wall_clock() - t0;
    fprintf(stderr, "Prefill: %.2fs (%.1f tok/s)\n", t_prefill, n_prompt / t_prefill);

    // Print prompt
    { char buf[2048]; int nc = wubu_tokenizer_decode(&tok, prompt_tokens, n_prompt, buf, 2048);
      if (nc > 0) fprintf(stderr, "Input: %s\n", buf); }

    // Stack-allocate the working buffers (D_MODEL=2048, vs=248320 — logits are too big for stack)
    float *logits_out = (float *)malloc(vs * sizeof(float));
    float *cur = (float *)malloc(D * sizeof(float));
    float *mtp_logits = (float *)malloc(vs * sizeof(float));
    float logit_correction[256] = {0};  // EMA correction for first 256 logits
    int correction_n = 0;  // count of EMA updates, for adaptive decay
    float prev_cur[D];
    int total_gen = 0;
    int total_accepted = 0;
    int total_attempted = 0;

    // After prefill: last_logits predicts first generated token
    // prev_cur = embedding of the LAST PROMPT token (for MTP's first draft)
    float *last_logits = logits_buf + (n_prompt - 1) * vs;
    get_embd(&mdl, prompt_tokens[n_prompt - 1], prev_cur, emb_file);
    memcpy(cur, prev_cur, D * sizeof(float));

    /* EDIT_PROBE: teacher-forced burst-coincidence measurement over the file
     * continuation. State follows the file exactly (no rollback needed);
     * reports what fraction of positions the trunk argmax would reproduce
     * verbatim and how much of that a burst proposer span covers. */
    if (g_edit_ftoks && !getenv("EDIT_VERIFY") && !getenv("EDIT_BATCHTEST")) {
        const int plen = getenv("EDIT_LEN") ? atoi(getenv("EDIT_LEN")) : 512;
        wubu_edit_burst eb;
        wubu_edit_burst_init(&eb);
        wubu_edit_burst_set_prediction(&eb, g_edit_ftoks, (size_t)g_edit_ntok, 1);
        uint32_t tail3[3] = {0, 0, 0};
        if (n_prompt >= 3) {
            tail3[0] = (uint32_t)prompt_tokens[n_prompt - 3];
            tail3[1] = (uint32_t)prompt_tokens[n_prompt - 2];
            tail3[2] = (uint32_t)prompt_tokens[n_prompt - 1];
        }
        int endpos = g_edit_prime + plen;
        if (endpos > g_edit_ntok) endpos = g_edit_ntok;
        int coinc = 0, span_cov = 0, span_hit = 0, npos = 0;
        const float *cl = last_logits;
        for (int pos = g_edit_prime; pos < endpos; pos++) {
            const int ftok = (int)g_edit_ftoks[pos];
            const int am = argmax((float *)cl, vs);
            if (am == ftok) coinc++;
            const uint32_t *span = NULL; uint32_t slen = 0;
            wubu_burst_match m = wubu_edit_burst_find(&eb, tail3, 3, &span, &slen);
            const int in_span = (m.src == WUBU_BURST_SRC_PRED && span && slen > 0 && (int)span[0] == ftok);
            if (m.src == WUBU_BURST_SRC_PRED && slen > 0) span_cov++;
            if (in_span && am == ftok) span_hit++;
            wubu_edit_burst_note_generated(&eb, (uint32_t)ftok);
            if (m.src != WUBU_BURST_SRC_NONE) wubu_edit_burst_on_accept(&eb, &m, in_span ? 1u : 0u);
            get_embd(&mdl, ftok, cur, emb_file);
            mdl.ple_tokens = &ftok;
            wubu_model_forward_from_embd(&mdl, cur, 1, 1, logits_out);
            cl = logits_out;
            tail3[0] = tail3[1]; tail3[1] = tail3[2]; tail3[2] = (uint32_t)ftok;
            npos++;
        }
        fprintf(stderr, "EDIT_PROBE: positions=%d coincidence=%.1f%% span_coverage=%.1f%% span_hit_of_cov=%.1f%%\n",
                npos, npos ? 100.0 * coinc / npos : 0.0, npos ? 100.0 * span_cov / npos : 0.0,
                span_cov ? 100.0 * span_hit / span_cov : 0.0);
        wubu_edit_burst_free(&eb);
        free(g_edit_ftoks); g_edit_ftoks = NULL;
        wubu_tokenizer_free(&tok);
        wubu_model_free(&mdl);
        return 0;
    }

    /* EDIT_VERIFY: true burst speculative editing. Proposer spans from the
     * file are verified with ONE batched trunk forward; on mismatch the
     * model rolls back (checkpoint) and commits only the accepted prefix.
     * Output must be greedy-identical to EDIT_NOBURST=1 (same loop). */
    if (g_edit_ftoks && getenv("EDIT_VERIFY")) {
        const int elen = getenv("EDIT_LEN") ? atoi(getenv("EDIT_LEN")) : 512;
        const int no_burst = getenv("EDIT_NOBURST") != NULL;
        wubu_edit_burst eb;
        wubu_edit_burst_init(&eb);
        wubu_edit_burst_set_prediction(&eb, g_edit_ftoks, (size_t)g_edit_ntok, 1);
        uint32_t tail3[3] = {0, 0, 0};
        if (n_prompt >= 3) {
            tail3[0] = (uint32_t)prompt_tokens[n_prompt - 3];
            tail3[1] = (uint32_t)prompt_tokens[n_prompt - 2];
            tail3[2] = (uint32_t)prompt_tokens[n_prompt - 1];
        }
        const int VMAX = 64;
        float *embdB = (float *)malloc((size_t)(VMAX + 1) * D * sizeof(float));
        float *logitsB = (float *)malloc((size_t)(VMAX + 1) * vs * sizeof(float));
        int *batch_toks = (int *)malloc((VMAX + 1) * sizeof(int));
        int *emit_ids = (int *)malloc(((size_t)elen + VMAX + 2) * sizeof(int));
        int n_emit = 0, n_bursts = 0, n_burst_tok = 0, n_mismatch = 0;
        const double tv0 = wall_clock();
        float *cur_logits = last_logits;
        int done = 0;
        while (n_emit < elen && !done) {
            int main_token = argmax(cur_logits, vs);
            emit_ids[n_emit++] = main_token;
            tail3[0] = tail3[1]; tail3[1] = tail3[2]; tail3[2] = (uint32_t)main_token;
            if (n_emit >= elen) break;
            const uint32_t *span = NULL; uint32_t slen = 0;
            wubu_burst_match m = { WUBU_BURST_SRC_NONE, WUBU_BURST_NONE, 0, 0 };
            int burst_ok = 0;
            if (!no_burst && eb.cooldown == 0) {
                m = wubu_edit_burst_find(&eb, tail3, 3, &span, &slen);
                if (m.src == WUBU_BURST_SRC_PRED && span && slen >= eb.pred_smin) burst_ok = 1;
            }
            if (burst_ok) {
                int v = (int)slen; if (v > VMAX) v = VMAX;
                if (n_emit + v > elen) v = elen - n_emit;
                if (v < 1) v = 1;
                /* verify batch: [main_token, span0..span_{v-2}] (v tokens) */
                batch_toks[0] = main_token;
                get_embd(&mdl, main_token, embdB, emb_file);
                for (int i = 0; i < v - 1; i++) {
                    batch_toks[1 + i] = (int)span[i];
                    get_embd(&mdl, (int)span[i], embdB + (size_t)(1 + i) * D, emb_file);
                }
                if (!wubu_model_checkpoint(&mdl)) { fprintf(stderr, "checkpoint failed\n"); return 1; }
                int acc = 0;
                if (!getenv("EDIT_BATCHVERIFY")) {   /* sequential default: batched decode forwards diverge from T=1 greedy (measured) */
                    /* sequential T=1 verify+commit (discriminator: batched-path divergence?) */
                    for (int i = 0; i < v; i++) {
                        mdl.ple_tokens = &batch_toks[i];
                        wubu_model_forward_from_embd(&mdl, embdB + (size_t)i * D, 1, 1, logitsB);
                        int pred = argmax(logitsB, vs);
                        if (pred == (int)span[i]) acc++; else break;
                    }
                    wubu_model_rollback(&mdl);
                    for (int i = 0; i <= acc; i++) {
                        mdl.ple_tokens = &batch_toks[i];
                        wubu_model_forward_from_embd(&mdl, embdB + (size_t)i * D, 1, 1, logits_out);
                    }
                    cur_logits = logits_out;
                } else {
                    mdl.ple_tokens = batch_toks;
                    wubu_model_forward_from_embd(&mdl, embdB, 1, v, logitsB);
                    for (int i = 0; i < v; i++) {
                        int pred = argmax(logitsB + (size_t)i * vs, vs);
                        if (pred == (int)span[i]) acc++; else break;
                    }
                    wubu_model_rollback(&mdl);
                    /* commit [main_token, span0..span_{acc-1}] (acc+1 tokens) */
                    mdl.ple_tokens = batch_toks;
                    wubu_model_forward_from_embd(&mdl, embdB, 1, acc + 1, logitsB);
                    memcpy(logits_out, logitsB + (size_t)acc * vs, (size_t)vs * sizeof(float));
                    cur_logits = logits_out;
                }
                n_bursts++;
                n_burst_tok += acc;
                if (acc < v) n_mismatch++;
                wubu_edit_burst_on_accept(&eb, &m, (uint32_t)acc);
                for (int i = 0; i < acc && n_emit < elen; i++) {
                    emit_ids[n_emit++] = (int)span[i];
                    tail3[0] = tail3[1]; tail3[1] = tail3[2]; tail3[2] = span[i];
                    wubu_edit_burst_note_generated(&eb, span[i]);
                }
                if (eb.cooldown > 0) eb.cooldown--;
            } else {
                if (eb.cooldown > 0) eb.cooldown--;
                wubu_edit_burst_note_generated(&eb, (uint32_t)main_token);
                get_embd(&mdl, main_token, cur, emb_file);
                mdl.ple_tokens = &main_token;
                wubu_model_forward_from_embd(&mdl, cur, 1, 1, logits_out);
                cur_logits = logits_out;
            }
            (void)done;
        }
        const double tv1 = wall_clock();
        fprintf(stderr, "EDIT_VERIFY%s: emitted=%d bursts=%d burst_tokens=%d mismatches=%d wall=%.2fs rate=%.1f tok/s\n",
                no_burst ? "[plain]" : "", n_emit, n_bursts, n_burst_tok, n_mismatch,
                tv1 - tv0, n_emit / (tv1 - tv0 > 0 ? tv1 - tv0 : 1.0));
        fprintf(stderr, "EDIT_IDS:");
        for (int i = 0; i < n_emit; i++) fprintf(stderr, "%d%s", emit_ids[i], i + 1 < n_emit ? "," : "\n");
        free(embdB); free(logitsB); free(batch_toks); free(emit_ids);
        wubu_edit_burst_free(&eb);
        free(g_edit_ftoks); g_edit_ftoks = NULL;
        wubu_tokenizer_free(&tok);
        wubu_model_free(&mdl);
        return 0;
    }

    /* EDIT_BATCHTEST: bisect batched-vs-sequential forward divergence.
     * From one checkpointed state, feed the next K file tokens (a) T=1
     * sequentially and (b) batched T=K; compare per-row argmax + max logit
     * delta. Then (c) batched in T=2 chunks. */
    if (g_edit_ftoks && getenv("EDIT_BATCHTEST")) {
        const int K = getenv("EDIT_BATCHTEST") ? atoi(getenv("EDIT_BATCHTEST")) : 8;
        const int kk = K < 32 ? K : 32;
        float *embdK = (float *)malloc((size_t)kk * D * sizeof(float));
        float *logA = (float *)malloc((size_t)kk * vs * sizeof(float));
        float *logB = (float *)malloc((size_t)kk * vs * sizeof(float));
        int *toksK = (int *)malloc((size_t)kk * sizeof(int));
        for (int i = 0; i < kk; i++) {
            toksK[i] = (int)g_edit_ftoks[g_edit_prime + i];
            get_embd(&mdl, toksK[i], embdK + (size_t)i * D, emb_file);
        }
        /* (a) sequential */
        wubu_model_checkpoint(&mdl);
        for (int i = 0; i < kk; i++) {
            mdl.ple_tokens = &toksK[i];
            wubu_model_forward_from_embd(&mdl, embdK + (size_t)i * D, 1, 1, logA + (size_t)i * vs);
        }
        wubu_model_rollback(&mdl);
        /* (b) batched T=K */
        mdl.ple_tokens = toksK;
        wubu_model_forward_from_embd(&mdl, embdK, 1, kk, logB);
        wubu_model_rollback(&mdl);
        /* (c) batched T=2 chunks into logC; logB keeps (b) T=K */
        float *logC = (float *)malloc((size_t)kk * vs * sizeof(float));
        wubu_model_rollback(&mdl);
        for (int base = 0; base < kk; base += 2) {
            int tn = kk - base < 2 ? kk - base : 2;
            mdl.ple_tokens = toksK + base;
            float *tmp = (float *)malloc((size_t)tn * vs * sizeof(float));
            wubu_model_forward_from_embd(&mdl, embdK + (size_t)base * D, 1, tn, tmp);
            memcpy(logC + (size_t)base * vs, tmp, (size_t)tn * vs * sizeof(float));
            free(tmp);
        }
        for (int i = 0; i < kk; i++) {
            int ab = argmax(logB + (size_t)i * vs, vs);
            int ac = argmax(logC + (size_t)i * vs, vs);
            double md = 0;
            for (int v = 0; v < vs; v++) {
                double d = fabs((double)logB[(size_t)i * vs + v] - (double)logC[(size_t)i * vs + v]);
                if (d > md) md = d;
            }
            fprintf(stderr, "BATCHTEST row %d TK=%d T2=%d %s maxlogitdiff=%.6f\n", i, ab, ac, ab == ac ? "SAME" : "DIFF", md);
        }
        free(logC);
        for (int i = 0; i < kk; i++) {
            int aa = argmax(logA + (size_t)i * vs, vs);
            int bb = argmax(logB + (size_t)i * vs, vs);
            double md = 0;
            for (int v = 0; v < vs; v++) {
                double d = fabs((double)logA[(size_t)i * vs + v] - (double)logB[(size_t)i * vs + v]);
                if (d > md) md = d;
            }
            fprintf(stderr, "BATCHTEST row %d seq=%d T2=%d %s maxlogitdiff=%.6f\n", i, aa, bb, aa == bb ? "SAME" : "DIFF", md);
        }
        free(embdK); free(logA); free(logB); free(toksK);
        free(g_edit_ftoks); g_edit_ftoks = NULL;
        wubu_tokenizer_free(&tok);
        wubu_model_free(&mdl);
        return 0;
    }

    // Draft-KV process-fill over the prompt (llama.cpp process() semantics):
    // entry p pairs target streams at p-1 (zeros for p=0) with embd(tok p).
    if (use_mtp && mdl.mtp.loaded && !getenv("MTP_NO_PROMPT_FILL")) {
        float *e_tmp = (float *)malloc(D * sizeof(float));
        float *h_zero = (float *)calloc(dhc_all, sizeof(float));
        for (int p = 0; p < n_prompt; p++) {
            get_embd(&mdl, prompt_tokens[p], e_tmp, emb_file);
            mtp_process_entry(&mdl, p == 0 ? h_zero : xs_all + (size_t)(p - 1) * dhc_all, e_tmp, mtp_logits);
        }
        free(e_tmp); free(h_zero);
    }

    // Bootstrap MTP EMA correction using prefill data
    if (use_mtp && mdl.mtp.loaded && n_prompt > 1) {
        fprintf(stderr, "Bootstrapping MTP EMA correction...\n");
        float *prefill_logits = logits_buf + (n_prompt - 1) * vs;
        if (mdl.mtp.cache_len > 0) wubu_mtp_rewind(&mdl.mtp, mdl.mtp.cache_len - 1);   /* draft step overwrites last entry */
        wubu_mtp_draft_forward(&mdl, h_39, prev_cur, 1, mtp_logits);
        if (getenv("MTP_DUMP_MIXED")) { FILE *fp11 = fopen("/tmp/blk40_logits0.bin", "wb"); if (fp11) { fwrite(mtp_logits, sizeof(float), vs, fp11); fclose(fp11); } }
        int matched = 0;
        for (int v = 0; v < 256 && v < vs; v++) {
            float diff = prefill_logits[v] - mtp_logits[v];
            logit_correction[v] = 0.8f * diff;  // Full initial correction (decayed 0.8)
            if (fabsf(diff) > 0.1f) matched++;
        }
        // Check if draft[0] matches argmax after correction
        if (getenv("MTP_CORR")) for (int v = 0; v < vs; v++) mtp_logits[v] += logit_correction[v % 256];
        int bootstrap_draft = 0; float bv = mtp_logits[0];
        for (int v = 1; v < vs; v++) if (mtp_logits[v] > bv) { bv = mtp_logits[v]; bootstrap_draft = v; }
        int main_arg = 0; float mv = prefill_logits[0];
        for (int v = 1; v < vs; v++) if (prefill_logits[v] > mv) { mv = prefill_logits[v]; main_arg = v; }
        fprintf(stderr, "  Bootstrap: correction_top100_mag=%.2f, draft_match=%s\n",
               sqrtf(matched > 1 ? 0.01f * matched : 0.0f),
               bootstrap_draft == main_arg ? "YES" : "NO");
        if (getenv("MTP_DBG")) {
            {   double sx = 0; int dhc2 = D * (mdl.hc_count > 1 ? mdl.hc_count : 1);
                for (int i2 = 0; i2 < dhc2; i2++) sx += (double)h_39[i2]*h_39[i2];
                double se2 = 0; for (int i2 = 0; i2 < D; i2++) se2 += (double)prev_cur[i2]*prev_cur[i2];
                fprintf(stderr, "  MTP_DBG x_rms=%.3f embd_rms=%.3f hc=%d\n", sqrt(sx/dhc2), sqrt(se2/D), mdl.hc_count);
            }
            int rank = 0; for (int v = 0; v < vs; v++) if (mtp_logits[v] > mtp_logits[main_arg]) rank++;
            double dot = 0, na = 0, nb = 0;
            for (int v = 0; v < vs; v++) { dot += (double)prefill_logits[v]*mtp_logits[v]; na += (double)prefill_logits[v]*prefill_logits[v]; nb += (double)mtp_logits[v]*mtp_logits[v]; }
            fprintf(stderr, "  MTP_DBG rank(main)=%d cos=%.4f main_logit=%.3f draft_logit_at_main=%.3f draft_max=%.3f\n",
                    rank, dot/sqrt(na*nb+1e-30), prefill_logits[main_arg], mtp_logits[main_arg], bv);
            {   /* top-5 draft candidates (softmax probs) for oracle comparison */
                int topi[5] = {0,0,0,0,0}; float topv[5] = {-1e30f,-1e30f,-1e30f,-1e30f,-1e30f};
                double zsum = 0; float mx = mtp_logits[0];
                for (int v = 1; v < vs; v++) if (mtp_logits[v] > mx) mx = mtp_logits[v];
                for (int v = 0; v < vs; v++) zsum += exp((double)mtp_logits[v] - mx);
                for (int v = 0; v < vs; v++) {
                    for (int k = 0; k < 5; k++) if (mtp_logits[v] > topv[k]) {
                        for (int j = 4; j > k; j--) { topv[j] = topv[j-1]; topi[j] = topi[j-1]; }
                        topv[k] = mtp_logits[v]; topi[k] = v; break;
                    }
                }
                for (int k = 0; k < 5; k++)
                    fprintf(stderr, "  MTP_DBG top%d id=%d p=%.3f logit=%.3f\n", k, topi[k], exp((double)topv[k]-mx)/zsum, topv[k]);
            }
        }
        // Draft KV retains the prompt entries; decode draft steps overwrite the last.
    }

    // ============================================================
    // Main decode loop
    // ============================================================
    while (total_gen < max_tokens && !g_stop) {
        // ====== Emit main model's prediction ======
        int main_token = argmax(last_logits, vs);
        {
            char piece[256];
            int nc = wubu_tokenizer_decode(&tok, &main_token, 1, piece, 256);
            if (nc > 0) fwrite(piece, 1, nc, stdout); else printf("<%d>", main_token);
            fflush(stdout);
        }
        total_gen++;
        if (main_token == tok.eos_id || main_token == tok.bos_id) break;
        if (total_gen >= max_tokens || g_stop) break;

        // ====== Attempt speculative decode ======
        int accepted_drafts = 0;
        (void)accepted_drafts;
        if (use_mtp && mdl.mtp.loaded) {
            total_attempted++;

            // Generate draft[0] using prev_cur (token before the one we just predicted);
            // it overwrites the last processed entry (llama draft(): same position re-added)
            if (mdl.mtp.loaded && mdl.mtp.cache_len > 0) wubu_mtp_rewind(&mdl.mtp, mdl.mtp.cache_len - 1);
            const int mtp_len0 = mdl.mtp.cache_len;
            wubu_mtp_draft_forward(&mdl, h_39, prev_cur, 1, mtp_logits);

            // Save raw MTP logits before correction (for EMA update)
            float mtp_raw[256];
            int mtp_raw_n = (vs < 256) ? vs : 256;
            for (int v = 0; v < mtp_raw_n; v++) mtp_raw[v] = mtp_logits[v];

            // Apply online logit correction to compensate for quantization bias
            if (getenv("MTP_CORR")) for (int v = 0; v < vs; v++) mtp_logits[v] += logit_correction[v % 256];

            int draft0 = argmax(mtp_logits, vs);

            if (draft0 == main_token) {
                // draft[0] matches! Update EMA correction.
                // Use adaptive alpha: fast convergence early, stable after.
                float alpha = correction_n < 10 ? 0.2f : 0.05f;
                if (mtp_raw_n > 0) {
                    for (int v = 0; v < mtp_raw_n; v++) {
                        float diff = last_logits[v] - mtp_raw[v];
                        logit_correction[v] = (1.0f - alpha) * logit_correction[v] + alpha * diff;
                    }
                    correction_n++;
                }
                // Generate draft[1]
                float mid_cur[D];
                get_embd(&mdl, main_token, mid_cur, emb_file);

                wubu_mtp_draft_forward(&mdl, getenv("MTP_CHAIN_X") ? h_39 : NULL, mid_cur, 1, mtp_logits);   /* continue chained res_hc (or diagnostic reseed) */

                float mtp_raw1[256];
                int mtp_raw1_n = (vs < 256) ? vs : 256;
                for (int v = 0; v < mtp_raw1_n; v++) mtp_raw1[v] = mtp_logits[v];

                if (getenv("MTP_CORR")) for (int v = 0; v < vs; v++) mtp_logits[v] += logit_correction[v % 256];

                int draft1 = argmax(mtp_logits, vs);
                static float *dbg_d1 = NULL;
                if (getenv("MTP_DBG")) { if (!dbg_d1) dbg_d1 = (float *)malloc(vs * sizeof(float)); memcpy(dbg_d1, mtp_logits, vs * sizeof(float)); }

                // Checkpoint before verifying draft[1]
                if (!wubu_model_checkpoint(&mdl)) {
                    if (verbose) fprintf(stderr, "\n[MTP] Checkpoint failed\n");
                    goto normal_advance;
                }

                // Forward main_token through main model (process its draft entry first)
                memcpy(h_prev_save, h_39, (size_t)dhc_all * sizeof(float));
                mtp_process_entry(&mdl, h_39, mid_cur, mtp_logits);
                mdl.save_last_hidden = h_39;
                mdl.ple_tokens = &main_token;
                wubu_model_forward_from_embd(&mdl, mid_cur, 1, 1, logits_out);
                mdl.save_last_hidden = NULL;
                int main_next = argmax(logits_out, vs);

                // Update EMA from draft[1] verification
                float alpha1 = correction_n < 10 ? 0.2f : 0.05f;
                if (mtp_raw1_n > 0) {
                    for (int v = 0; v < mtp_raw1_n; v++) {
                        float diff = logits_out[v] - mtp_raw1[v];
                        logit_correction[v] = (1.0f - alpha1) * logit_correction[v] + alpha1 * diff;
                    }
                }

                if (main_next == draft1) {
                    // BOTH drafts accepted
                    total_accepted++;
                    {
                        char piece[256];
                        int nc = wubu_tokenizer_decode(&tok, &draft1, 1, piece, 256);
                        if (nc > 0) fwrite(piece, 1, nc, stdout); else printf("<%d>", draft1);
                        fflush(stdout);
                    }
                    total_gen++;
                    if (verbose) fprintf(stderr, "\n[MTP] 2/2 accepted\n");

                    get_embd(&mdl, draft1, cur, emb_file);
                    memcpy(prev_cur, cur, D * sizeof(float));   /* next draft0 needs embd(draft1): its forward produced main_token */
                    (void)mid_cur;

                    if (total_gen < max_tokens && !g_stop &&
                        draft1 != tok.eos_id && draft1 != tok.bos_id) {
                        mtp_process_entry(&mdl, h_39, cur, mtp_logits);
                        mdl.save_last_hidden = h_39;
                        mdl.ple_tokens = &draft1;
                        wubu_model_forward_from_embd(&mdl, cur, 1, 1, logits_out);
                        mdl.save_last_hidden = NULL;
                    }
                    last_logits = logits_out;
                } else {
                    // draft[1] REJECTED — rollback (keep draft[0]'s cache entry, drop draft[1]'s)
                    if (getenv("MTP_DBG") && dbg_d1) {
                        int r1 = 0; for (int v = 0; v < vs; v++) if (dbg_d1[v] > dbg_d1[main_next]) r1++;
                        float mx1 = dbg_d1[0]; for (int v = 1; v < vs; v++) if (dbg_d1[v] > mx1) mx1 = dbg_d1[v];
                        fprintf(stderr, "  MTP_DBG draft1 rank(main)=%d logit_at_main=%.3f draft_max=%.3f cache_len=%d\n",
                                r1, dbg_d1[main_next], mx1, mdl.mtp.cache_len);
                    }
                    wubu_mtp_rewind(&mdl.mtp, mtp_len0 + 1);
                    wubu_model_rollback(&mdl);
                    mtp_process_entry(&mdl, h_prev_save, mid_cur, mtp_logits);
                    mdl.save_last_hidden = h_39;
                    mdl.ple_tokens = &main_token;
                    wubu_model_forward_from_embd(&mdl, mid_cur, 1, 1, logits_out);
                    mdl.save_last_hidden = NULL;

                    int real_next = argmax(logits_out, vs);
                    {
                        char piece[256];
                        int nc = wubu_tokenizer_decode(&tok, &real_next, 1, piece, 256);
                        if (nc > 0) fwrite(piece, 1, nc, stdout); else printf("<%d>", real_next);
                        fflush(stdout);
                    }
                    total_gen++;
                    if (verbose) fprintf(stderr, "\n[MTP] 1/2 accepted (draft[1] rejected: main=%d draft=%d)\n",
                                         main_next, draft1);

                    get_embd(&mdl, real_next, cur, emb_file);
                    memcpy(prev_cur, mid_cur, D * sizeof(float));
                    last_logits = logits_out;
                }
            } else {
                // draft[0] doesn't match main model
                if (mtp_raw_n > 0) {
                    for (int v = 0; v < mtp_raw_n; v++) {
                        float diff = last_logits[v] - mtp_raw[v];
                        logit_correction[v] = logit_correction[v] + 0.5f * diff;
                    }
                }
                if (verbose) fprintf(stderr, "\n[MTP] draft[0] mismatch: main=%d draft=%d\n", main_token, draft0);
                wubu_mtp_rewind(&mdl.mtp, mtp_len0);
                goto normal_advance;
            }
        } else {
            normal_advance:
            // Normal single-token advance
            get_embd(&mdl, main_token, cur, emb_file);
            memcpy(prev_cur, cur, D * sizeof(float));

            mtp_process_entry(&mdl, h_39, cur, mtp_logits);
            mdl.save_last_hidden = h_39;
            mdl.ple_tokens = &main_token;
            wubu_model_forward_from_embd(&mdl, cur, 1, 1, logits_out);
            mdl.save_last_hidden = NULL;
            last_logits = logits_out;
        }

        if (main_token == tok.eos_id || main_token == tok.bos_id) break;
    }

    printf("\n");

    double t_total = wall_clock() - t0;
    fprintf(stderr, "\n--- Stats ---\n");
    fprintf(stderr, "Total: %d tok in %.2fs (%.1f tok/s)\n", total_gen + n_prompt, t_total,
           (total_gen + n_prompt) / t_total);
    fprintf(stderr, "Decode: %d tok in %.2fs (%.1f tok/s)\n", total_gen, t_total - t_prefill,
           total_gen / (t_total - t_prefill));
    if (total_attempted > 0) {
        fprintf(stderr, "MTP: %d attempts, %d accepted (%.0f%%), draft=%d\n",
               total_attempted, total_accepted,
               100.0 * total_accepted / total_attempted, DRAFT_N);
    }

    free(embd); free(logits_buf); free(logits_out); free(cur); free(mtp_logits);
    if (emb_file) fclose(emb_file);
    wubu_tokenizer_free(&tok);
    wubu_model_free(&mdl);
    return 0;
}
