/* inkling_gen -- greedy generation.
 *
 * Incremental (KV-cached) decode by default, ~6x faster than recomputing the prefix. It is bit-identical to the full
 * recompute path on every prompt tested (max|diff| = 0.0), which is what promoted it; IN2_NO_KV=1 forces the
 * full-recompute path for A/B checking of any cache change.
 *
 * usage: inkling_gen <n_gen> <token> [token ...]
 */
#include <stdio.h>
#include <unistd.h>
#include <time.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include "gguf_reader.h"
#include "wubu_inkling2.h"
#include "wubu_gguf_tokenizer.h"
#include "wubu_tokenizer.h"
#include "wubu_clock.h"

#if !defined(_WIN32)
/* No page-fault counter through this path on POSIX; the engine's own read accounting is the number. */
static unsigned long in2_faults(void) { return 0; }
#endif

static double g_fwd_meas;   /* wall time inside in2_forward_at, to reconcile against in2_lay_sec */
void in2_set_logits_all(float *);
void in2_conv_set_ids(const int *);
int  in2_state_save(void);
void in2_state_restore(void);
void in2_state_rewind(int);
int  in2_probe_rows(int pos, float *out, int stride, int *out_dim);
#define IN2_PROBE_MAXV 128

/* SentencePiece marks a leading space with U+2581, byte-level BPE with U+0120; a byte-fallback token is <0xNN>.
 * Same rules as tools/detok.c so the text a run prints is the text detok would print for the same ids. */
static void emit_piece(const char *s)
{
    if (!s) return;
    if (s[0] == '<' && s[1] == '0' && s[2] == 'x') {
        char *end = NULL;
        const long b = strtol(s + 3, &end, 16);
        if (end && *end == '>' && b >= 0 && b < 256) { putchar((int)b); return; }
    }
    const unsigned char *p = (const unsigned char *)s;
    while (*p) {
        if (p[0] == 0xE2 && p[1] == 0x96 && p[2] == 0x81) { putchar(' '); p += 3; }   /* U+2581 SentencePiece */
        else if (p[0] == 0xC4 && p[1] == 0xA0) { putchar(' '); p += 2; }                /* U+0120 byte-level BPE */
        else if (p[0] == 0xC4 && p[1] == 0x8A) { putchar('\n'); p += 2; }      /* U+010A byte-level newline */
        else if (p[0] == 0xC4 && p[1] == 0x89) { putchar('\t'); p += 2; }      /* U+0109 byte-level tab */
        else { putchar(*p++); }
    }
}

/* clock() is CPU time and sums across threads, so under a 4-thread build it reports ~2.6x the wall time and its
 * per-step rows cannot be summed against an external `date +%s%N`. Use a monotonic wall clock for everything the
 * user reads. */
/* Page-fault and real-I/O deltas: the two numbers that say whether a decode step is faulting through an mmap or
 * actually reading from disk. A 7.9 GB model on a 16 GB box cannot keep everything resident, so "compute-bound" and
 * "fault-bound" look identical on a wall clock - this separates them. */
/* Working set, measured by the platform's own accounting where it exists. */
static unsigned long long g_ws = 0;

#ifdef _WIN32
#include <psapi.h>

/* Real disk traffic for this process. A hard fault on a mapped file is served by a read that the kernel attributes to the
 * process, so ReadTransferCount separates HARD (disk) faults from SOFT (working-set) ones - which PageFaultCount cannot,
 * since it sums both. This is the measurement that decides whether the cold/warm tok/s delta is really paging. */
#if defined(_WIN32)
typedef struct { unsigned long long rd_ops, wr_ops, oth_ops, rd_bytes, wr_bytes, oth_bytes; } in2_io_t;
static int in2_io(in2_io_t *o)
{
    typedef int (__stdcall *in2_gpio_t)(void *, in2_io_t *);
    static in2_gpio_t s_fn; static int s_tried;
    if (!s_tried) {
        HMODULE k = GetModuleHandleA("kernel32.dll");
        s_fn = k ? (in2_gpio_t) (void *) GetProcAddress(k, "GetProcessIoCounters") : 0;
        s_tried = 1;
    }
    if (!s_fn) return 0;
    return s_fn((void *) -1, o) ? 1 : 0;
}
#else
typedef struct { unsigned long long rd_ops, wr_ops, oth_ops, rd_bytes, wr_bytes, oth_bytes; } in2_io_t;
static int in2_io(in2_io_t *o) { (void) o; return 0; }
#endif


/* Page-fault counter. tok/s conflates cache state with everything else, and on Windows the cache cannot be dropped on
 * demand, so the only honest way to test a read-ahead change is to count faults instead of seconds. Declared against
 * kernel32 directly (no windows.h, no psapi link) so this stays a zero-dependency diagnostic. */
#if defined(_WIN32)
static unsigned long in2_faults(void)
{
    typedef struct { unsigned long cb, PageFaultCount; size_t a, b, c, d, e, f, g, h; } in2_pmc_t;
    typedef int (__stdcall *in2_gpmi_t)(void *, in2_pmc_t *, unsigned long);
    static in2_gpmi_t s_fn; static int s_tried;
    if (!s_tried) {
        HMODULE k = GetModuleHandleA("kernel32.dll");
        s_fn = k ? (in2_gpmi_t) (void *) GetProcAddress(k, "K32GetProcessMemoryInfo") : 0;
        s_tried = 1;
    }
    if (!s_fn) return 0;
    in2_pmc_t m; m.cb = (unsigned long) sizeof m;
    if (!s_fn((void *) -1, &m, sizeof m)) return 0;
    return m.PageFaultCount;
}
#endif


static void fault_now(unsigned long long *flt, unsigned long long *rd_bytes, unsigned long long *rd_ops)
{
    PROCESS_MEMORY_COUNTERS pmc;
    IO_COUNTERS io;
    *flt = 0; *rd_bytes = 0; *rd_ops = 0;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc)) {
        *flt = (unsigned long long) pmc.PageFaultCount;
        g_ws = (unsigned long long) pmc.WorkingSetSize;
    }
    if (GetProcessIoCounters(GetCurrentProcess(), &io)) {
        *rd_bytes = (unsigned long long) io.ReadTransferCount;
        *rd_ops = (unsigned long long) io.ReadOperationCount;
    }
}
#else
static void fault_now(unsigned long long *flt, unsigned long long *rd_bytes, unsigned long long *rd_ops)
{
    *flt = 0; *rd_bytes = 0; *rd_ops = 0;
}
#endif

/* The clock lives in wubu_clock.h so the runner and the library cannot disagree about what a second
 * is; this name stays because the call sites read better with it. */
static double wall_now(void) { return wubu_now_s(); }
static double g_t0 = 0.0;   /* IN2_SECONDS budget starts at first use */

/* Token selection. Greedy by default (unchanged); IN2_TEMP > 0 turns on sampling with optional top-k. The generator
 * could only ever emit the argmax, which makes a repetition loop indistinguishable from a numerical fault: a small
 * model asked "the capital of Kazakhstan is" answers "Astana" once and then repeats it forever under greedy decoding,
 * and that is the model, not the engine. Sampling is also the only way to judge coherence at all -- greedy output on a
 * weak model is a loop by construction, so a parity gate against a greedy reference cannot see quality. */
static const double *g_pick_w;
static int pick_cmp_desc(const void *a, const void *b) {
    const double wa = g_pick_w[*(const int *)a], wb = g_pick_w[*(const int *)b];
    return (wa < wb) - (wa > wb);
}
int wubu_vk_argmax(const float *x, int n, int *out_idx);
int wubu_vk_sampler(const float *x, int n, float mx, float temp, float minp, float *w_out, float *sum_out);
int wubu_vk_topk_sort(const float *w, int n, unsigned *idx_out);
void in2_stinky_die(const char *site, int ty);
static unsigned long long g_rng = 0;
static int pick_token(const float *logits, int V)
{
    const char *te = getenv("IN2_TEMP");
    const double T = te ? atof(te) : 0.0;
    if (!(T > 0.0)) {                       /* greedy: GPU argmax kernel (test_vk_argmax PASS incl ties/NaN) */
        if (!getenv("IN2_NO_GPU_ARGMAX")) {
            int best = 0;
            if (wubu_vk_argmax(logits, V, &best)) return best;
            in2_stinky_die("gen:argmax", -1);
        }
        int best = 0; float bv = -1e30f;
        for (int i = 0; i < V; ++i) if (logits[i] > bv) { bv = logits[i]; best = i; }
        return best;
    }
    /* Temperature sampling on GPU (wubu_vk_sampler: exp weights + min_p mask + sum in one submit;
     * gate test_vk_sampler PASS). top_p/top_k still die loud (no GPU sort/prefix kernel yet;
     * oracle escape IN2_ALLOW_STINKY_CPU=1 keeps the host stack below). RNG walk stays host-side
     * (selection consumes the GPU weights; index-order walk -- seeded picks differ from the old
     * sorted-walk CPU sampler by construction, distribution identical). */
    {
        const char *ke2 = getenv("IN2_TOP_K");  const int K2 = ke2 ? atoi(ke2) : 0;
        const char *pe2 = getenv("IN2_TOP_P");  const double tp2 = pe2 ? atof(pe2) : 1.0;
        const char *me2 = getenv("IN2_MIN_P");  const double mp2 = me2 ? atof(me2) : 0.0;
        const int use_sort = (K2 > 0 || (tp2 > 0.0 && tp2 < 1.0));   /* GPU bitonic sort path (test_vk_topk PASS); else index-order walk */
        if (!g_rng) { const char *se2 = getenv("IN2_SEED"); g_rng = se2 ? strtoull(se2, NULL, 10) : 0x9E3779B97F4A7C15ULL; }
        int bi = 0;
        if (!wubu_vk_argmax(logits, V, &bi)) in2_stinky_die("gen:temp_sampler(argmax)", -1);
        float *w = (float *)malloc(sizeof(float) * (size_t) V);
        float sum = 0.0f;
        if (!w || !wubu_vk_sampler(logits, V, logits[bi], (float) T, (float) mp2, w, &sum) || !(sum > 0.0f)) { free(w); in2_stinky_die("gen:temp_sampler(weights)", -1); }
        g_rng ^= g_rng >> 12; g_rng ^= g_rng << 25; g_rng ^= g_rng >> 27;
        double u = (double)((g_rng * 2685821657736338717ULL) >> 11) / 9007199254740992.0;
        u *= (double) sum;
        if (use_sort) {
            unsigned *sidx = (unsigned *)malloc(sizeof(unsigned) * (size_t) V);
            if (!sidx || !wubu_vk_topk_sort(w, V, sidx)) { free(sidx); free(w); in2_stinky_die("gen:temp_sampler(topk_sort)", -1); }
            int m = V;
            if (tp2 > 0.0 && tp2 < 1.0) { const double budget = tp2 * (double) sum; double acc = 0.0; int j = 0;
                while (j < V) { acc += (double) w[sidx[j]]; ++j; if (acc >= budget) break; } m = j; }
            if (K2 > 0 && K2 < m) m = K2;
            while (m > 0 && w[sidx[m - 1]] <= 0.0f) --m;   /* zero-weight tail (min_p mask) never sampled */
            if (m == 0) { free(sidx); free(w); return bi; }
            double fsum = 0.0; for (int j = 0; j < m; ++j) fsum += (double) w[sidx[j]];
            double u2 = u / (double) sum * fsum;   /* u was scaled by full sum; rescale to kept mass */
            double c = 0.0; int ret = (int) sidx[m - 1];
            for (int j = 0; j < m; ++j) { c += (double) w[sidx[j]]; if (u2 <= c) { ret = (int) sidx[j]; break; } }
            free(sidx); free(w);
            return ret;
        }
        double c = 0.0; int ret = bi;
        for (int i = 0; i < V; ++i) { c += (double) w[i]; if (u <= c) { ret = i; break; } }
        free(w);
        return ret;
    }
    if (!g_rng) { const char *se = getenv("IN2_SEED"); g_rng = se ? strtoull(se, NULL, 10) : 0x9E3779B97F4A7C15ULL; }
    /* Sampling stack (AestherML Qwen4 guidance: temp 0.6-1.0, top_p 0.95, top_k 20,
     * min_p 0.05-0.15, min_p never 0): temperature probs -> min_p relative filter
     * (p >= min_p * p_max) -> desc sort -> top_p nucleus truncation -> top_k cap.
     * IN2_TOP_P / IN2_MIN_P default off (0/1.0); greedy path above is untouched. */
    const char *ke = getenv("IN2_TOP_K");  int K = ke ? atoi(ke) : 0;
    const char *pe = getenv("IN2_TOP_P");  const double top_p = pe ? atof(pe) : 1.0;
    const char *me = getenv("IN2_MIN_P");  const double min_p = me ? atof(me) : 0.0;
    float mx = -1e30f;
    for (int i = 0; i < V; ++i) if (logits[i] > mx) mx = logits[i];
    double *w = (double *)malloc((size_t)V * sizeof(double));   /* heap: old fixed 512-entry top-K buffer overflowed for K>512 */
    double sum = 0.0, wmax = 0.0;
    for (int i = 0; i < V; ++i) { w[i] = exp(((double)logits[i] - (double)mx) / T); sum += w[i]; if (w[i] > wmax) wmax = w[i]; }
    const double thresh = (min_p > 0.0) ? min_p * wmax : 0.0;   /* relative filter on unnormalized weights == probs */
    int *idx = (int *)malloc((size_t)V * sizeof(int));
    int n = 0;
    for (int i = 0; i < V; ++i) if (w[i] >= thresh) idx[n++] = i;
    if (!idx || !w || n == 0) { free(w); free(idx); int best = 0; float bv = -1e30f; for (int i = 0; i < V; ++i) if (logits[i] > bv) { bv = logits[i]; best = i; } return best; }
    g_pick_w = w;
    qsort(idx, (size_t)n, sizeof(int), pick_cmp_desc);
    if (top_p > 0.0 && top_p < 1.0) {   /* nucleus: keep the smallest prefix covering top_p of the filtered mass */
        const double budget = top_p * sum;
        double acc = 0.0; int m = 0;
        while (m < n) { acc += w[idx[m]]; ++m; if (acc >= budget) break; }
        n = m;
    }
    if (K > 0 && K < n) n = K;
    double fsum = 0.0;
    for (int j = 0; j < n; ++j) fsum += w[idx[j]];
    g_rng ^= g_rng >> 12; g_rng ^= g_rng << 25; g_rng ^= g_rng >> 27;
    double u = (double)((g_rng * 2685821657736338717ULL) >> 11) / 9007199254740992.0;
    u *= fsum;
    double c = 0.0;
    int ret = idx[n - 1];
    for (int j = 0; j < n; ++j) { c += w[idx[j]]; if (u <= c) { ret = idx[j]; break; } }
    free(w); free(idx);
    return ret;
}

/* Optional: pay CUDA context + PTX JIT here, outside every timer, when the GPU lane is enabled. */
extern int wubu_cuda_iq2_warm(void) __attribute__((weak));

/* The decode loop enters ~72 parallel regions a token, and libgomp parks the workers when a region ends,
 * so every one of them pays a wake-up: measured 3.59 tok/s parked versus 3.87 with the workers spinning,
 * the same binary and the same arithmetic (see docs/GPU-MOE-FEASIBILITY.md). libgomp reads OMP_WAIT_POLICY
 * once, at its own library init, which is before main -- so setting it here has to be done by starting a
 * fresh process with it in the environment. The marker stops it recursing, and a caller that has already
 * chosen a value (including "passive") keeps it. */
static void in2_keep_workers_spinning(char **argv)
{
    static const char *kMark = "IN2_REEXEC_WAIT";
    if (getenv(kMark)) return;                     /* already re-executed: never loop */
    /* INVERTED. This defaulted to active after it measured +8 % (3.59 -> 3.87 tok/s, three runs, pinned).
     * It then measured 0.30 tok/s -- twelve times SLOWER -- on the same binary path, three runs,
     * reproducible: active 0.30 / passive 3.68 / no re-exec 3.66. Until that is understood the safe
     * state is the one that was measured thousands of times, so the spin is now opt-in. */
    if (!getenv("IN2_WAIT_ACTIVE")) return;
    if (getenv("OMP_WAIT_POLICY")) return;         /* the caller chose, including passive */
    if (getenv("IN2_NO_REEXEC")) return;           /* escape hatch for debuggers and profilers */
    setenv(kMark, "1", 1);
    setenv("OMP_WAIT_POLICY", "active", 1);
    execv("/proc/self/exe", argv);
    /* exec failed: carry on parked rather than not at all */
}

int main(int argc, char **argv)
{
    in2_keep_workers_spinning(argv);
    const double t_proc = wall_now();
    /* The old default was a Windows path (C:/Users/eman5/...), so every Linux run died in gguf_open and the oracle
     * gate reported "produced no IDS line" as if the engine were broken. One default, expressed as a real path on the
     * box this runs on; IN2_MODEL still overrides it. A missing model says so and exits 77 (SKIP), never a silent 1. */
    const char *path = getenv("IN2_MODEL") ? getenv("IN2_MODEL")
        : "/home/wubu/models/inkling-2-mini/Inkling-2-Mini-UD-IQ2_XXS.gguf";
    FILE *probe = fopen(path, "rb");
    if (!probe) { printf("PREREQ MISSING: %s\n", path); return 77; }
    fclose(probe);
    const double quant_budget = getenv("IN2_SECONDS") ? atof(getenv("IN2_SECONDS")) : 0.0;
    if (argc < 3) { fprintf(stderr, "usage: %s <n_gen> <token> [token ...]\n", argv[0]); return 2; }
    const int n_gen = atoi(argv[1]);

    gguf_ctx *ctx = gguf_open(path);
    if (!ctx) { fprintf(stderr, "open failed\n"); return 1; }
    wubu_inkling2_cfg_t cfg;
    if (wubu_inkling2_probe(ctx, &cfg) != WUBU_INKLING2_OK) { fprintf(stderr, "probe failed\n"); return 2; }
    if (getenv("IN2_CFG"))
        fprintf(stderr, "CFG d=%d layers=%d core=[%d,%d) loops=%d n_expert=%d used=%d d_ff=%d d_ff_expert=%d vocab=%d\n",
                cfg.d_model, cfg.n_layer, cfg.loop_core_start, cfg.loop_core_end, cfg.n_loops,
                cfg.n_expert, cfg.n_expert_used, cfg.d_ff, cfg.d_ff_expert, cfg.vocab_size);
    static wubu_inkling2_model_t m;
    if (wubu_inkling2_load(ctx, &cfg, &m) != WUBU_INKLING2_OK) { fprintf(stderr, "load failed\n"); return 3; }
    /* Pay CUDA context creation + PTX JIT HERE, before any timer starts: when it landed inside the first
     * forward pass it cost 1511 ms and read as the lane being 2.5x slower than the CPU. */
    if (getenv("IN2_MOE_GPU") && wubu_cuda_iq2_warm) {
        const int w_rc = wubu_cuda_iq2_warm();
        fprintf(stderr, "WARM lane=%s\n", w_rc ? "failed" : "ok");
    }

    /* Two ways in: a list of token ids, or --text and a prompt encoded with the .gguf's own tokenizer. The ids a text
     * prompt produces are the ones llama.cpp's /tokenize returns, so the tokenizer is testable against the oracle
     * instead of assumed. */
    const int text_mode = (argc >= 4 && strcmp(argv[2], "--text") == 0);
    int n_prompt = text_mode ? 0 : argc - 2;
    int *toks = NULL;
    wubu_tokenizer_t tok_text;
    memset(&tok_text, 0, sizeof tok_text);
    if (text_mode) {
        if (!wubu_tokenizer_init_from_gguf(&tok_text, path)) { fprintf(stderr, "tokenizer init failed\n"); return 5; }
        /* IN2_TEXT_FILE reads the prompt from a file, because a long-context prompt cannot fit in argv on Windows.
         * One token per byte is a safe cap for byte-level BPE over ASCII. */
        char *fbuf = NULL;
        int cap0 = 4096;
        const char *src = argv[3];
        const char *fpath = getenv("IN2_TEXT_FILE");
        if (fpath) {
            FILE *fp = fopen(fpath, "rb");
            if (!fp) { fprintf(stderr, "cannot open IN2_TEXT_FILE %s\n", fpath); return 8; }
            fseek(fp, 0, SEEK_END); long sz = ftell(fp); fseek(fp, 0, SEEK_SET);
            fbuf = (char *)malloc((size_t) sz + 1);
            if (!fbuf) { fclose(fp); return 9; }
            if (fread(fbuf, 1, (size_t) sz, fp) != (size_t) sz) { fclose(fp); return 10; }
            fclose(fp);
            fbuf[sz] = 0;
            src = fbuf;
            cap0 = (int) sz + 8;
            fprintf(stderr, "TEXT_FILE %ld bytes cap %d\n", sz, cap0);
        }
        toks = (int *)calloc((size_t)cap0 + (size_t)n_gen, sizeof(int));
        if (!toks) return 6;
        n_prompt = wubu_tokenizer_encode(&tok_text, src, toks, cap0);
        free(fbuf);
        if (n_prompt <= 0) { fprintf(stderr, "prompt encode failed (%d)\n", n_prompt); return 7; }
        if (n_prompt <= 64) for (int i = 0; i < n_prompt; ++i) printf("tok[%d]=%d\n", i, toks[i]);
    }
    const int cap = n_prompt + n_gen;
    if (!text_mode) {
        toks = (int *)calloc((size_t)cap, sizeof(int));
        for (int i = 0; i < n_prompt; ++i) toks[i] = atoi(argv[2 + i]);
    }
    if (n_prompt <= 64) for (int i = 0; i < n_prompt; ++i) printf("prompt[%d]=%d\n", i, toks[i]);

    /* strata-vk engine (wubuwizard remake slice 1, 2026-12-10): IN2_ENGINE=strata-vk
       delegates generation to the strata-vk runner binary (STRATA_INKLING_BIN) using this
       CLI's tokenizer (prompt ids above) and detok (GEN_TEXT below). Seam = corpus ids
       file in / gen-out ids file + --gen-out; slice 2 replaces with in-process linking.
       Any failure dies loud -- no silent fallback to the legacy engine. */
    if (getenv("IN2_ENGINE") && strcmp(getenv("IN2_ENGINE"), "strata-vk") == 0) {
        const char *bin = getenv("STRATA_INKLING_BIN");
        if (!bin) { fprintf(stderr, "IN2_ENGINE=strata-vk needs STRATA_INKLING_BIN\n"); return 21; }
        if (!getenv("INK_VK_SHADER_DIR")) { fprintf(stderr, "IN2_ENGINE=strata-vk needs INK_VK_SHADER_DIR\n"); return 21; }
        char cpath[256], opath[256];
        snprintf(cpath, sizeof cpath, "/tmp/wubu_svk_corpus_%ld.txt", (long)getpid());
        snprintf(opath, sizeof opath, "/tmp/wubu_svk_genout_%ld.txt", (long)getpid());
        FILE *cf = fopen(cpath, "w");
        if (!cf) { fprintf(stderr, "strata-vk: cannot write corpus %s\n", cpath); return 22; }
        for (int i = 0; i < n_prompt; ++i) fprintf(cf, "%d ", toks[i]);
        fclose(cf);
        setenv("STRATA_INK_BENCH_CORPUS", cpath, 1);
        pid_t pid = fork();
        if (pid == 0) {
            char *args[16];
            int ai = 0;
            args[ai++] = (char *)bin;
            args[ai++] = "--bench"; args[ai++] = "--native";
            args[ai++] = (char *)path;
            args[ai++] = "--prompt-len"; char pb[16]; snprintf(pb, sizeof pb, "%d", n_prompt); args[ai++] = pb;
            args[ai++] = "--gen"; char gb[16]; snprintf(gb, sizeof gb, "%d", n_gen); args[ai++] = gb;
            args[ai++] = "--gen-out"; args[ai++] = opath;
            args[ai] = NULL;
            execvp(bin, args);
            _exit(127);
        }
        if (pid < 0) { fprintf(stderr, "strata-vk: fork failed\n"); return 22; }
        int wst = 0;
        if (waitpid(pid, &wst, 0) < 0 || !WIFEXITED(wst) || WEXITSTATUS(wst) != 0) {
            fprintf(stderr, "strata-vk: runner failed (status 0x%x)\n", wst);
            unlink(cpath); return 23;
        }
        FILE *of = fopen(opath, "r");
        if (!of) { fprintf(stderr, "strata-vk: gen-out %s missing\n", opath); unlink(cpath); return 24; }
        int got = 0, v = 0;
        while (got < n_gen && fscanf(of, "%d", &v) == 1) toks[n_prompt + got++] = v;
        fclose(of);
        unlink(cpath); unlink(opath);
        if (got != n_gen) { fprintf(stderr, "strata-vk: gen-out has %d ids, want %d\n", got, n_gen); return 25; }
        {
            wubu_gguf_tokenizer_data_t tk;
            memset(&tk, 0, sizeof tk);
            if (wubu_gguf_tokenizer_extract(path, &tk)) {
                printf("GEN_TEXT: ");
                for (int i = n_prompt; i < n_prompt + got; ++i)
                    if (toks[i] >= 0 && toks[i] < tk.n_tokens) emit_piece(tk.tokens[toks[i]]);
                printf("\n");
                wubu_gguf_tokenizer_free(&tk);
            } else {
                fprintf(stderr, "strata-vk: tokenizer extract failed; only ids available\n");
            }
        }
        printf("IDS:");
        for (int i = 0; i < n_prompt + got; ++i) printf(" %d", toks[i]);
        printf("\n");
        fflush(NULL);
        _exit(0);
    }

    double t_step = wall_now(); double t_total = 0.0; int used_cache = 0;
    fprintf(stderr, "LOAD wall: %.2f s (open+probe+load, before first token)\n", t_step - t_proc);
    /* IN2_PREFETCH_ALL=1 batch-faults the whole mapping before timing starts. This is the experiment that separates
     * "the step is doing arithmetic" from "the step is re-faulting a trimmed mapping": it changes no maths at all. */
    if (getenv("IN2_PREFETCH_ALL")) {
        const double tp0 = wall_now();
        const int64_t got = wubu_inkling2_prefetch_all(ctx);
        fprintf(stderr, "PREFETCH_ALL %.1f MB in %.2f s\n", (double) got / 1048576.0, wall_now() - tp0);
    }
    /* The hidden buffer must cover the largest batch the probes ask for, not just the CLI token count. IN2_BATCH_B=8 with a
     * 4-token buffer was an out-of-bounds write into h (ASan: in2_rmsnorm, inkling_gen.c:339) -- the instrument corrupting
     * itself, which read as "the engine cannot batch above 4". */
    /* cap is const (the CLI token count); the probes can ask for a bigger batch than the prompt has tokens, and a hidden
     * buffer sized for 4 while the probe batches 8 was an out-of-bounds write (ASan: in2_rmsnorm, inkling_gen.c:339). */
    const int bb_env = getenv("IN2_BATCH_B") ? atoi(getenv("IN2_BATCH_B")) : 0;
    const int cap_alloc = bb_env > cap ? bb_env : cap;
    float *h = (float *)calloc((size_t)cap_alloc * cfg.d_model, sizeof(float));
    float *logits = (float *)calloc(cfg.vocab_size, sizeof(float));
    if (getenv("IN2_BATCH_PROBE")) {
        /* Batched (n_tok>1) vs sequential (n x 1-token) forward, in the configuration where speculation actually runs:
         * AFTER a prefill, with a populated cache, 72 visits and sliding masks. A fresh-cache probe agrees bitwise and
         * proves nothing about this case. Two tokens (prompt tokens 0 and 1) are pushed at positions n_prompt and
         * n_prompt+1; row 0 is the logits at n_prompt, row 1 at n_prompt+1. */
        const int batched = atoi(getenv("IN2_BATCH_PROBE")) != 0;
        const char *out = getenv("IN2_PROBE_OUT");
        if (!out) { fprintf(stderr, "IN2_PROBE_OUT not set\n"); return 2; }
        float *row0 = (float *)calloc(cfg.vocab_size, sizeof(float));
        float *row1 = (float *)calloc(cfg.vocab_size, sizeof(float));
        if (!row0 || !row1) { fprintf(stderr, "probe oom\n"); return 2; }
        if (n_prompt > 0) {
            const int rcp = in2_forward_at(ctx, &m, &cfg, toks, n_prompt, 0, h, logits);
            if (rcp != WUBU_INKLING2_OK) { fprintf(stderr, "probe prefill rc=%d\n", rcp); return rcp; }
        }
        const int p0 = n_prompt;
        int tt[2]; tt[0] = toks[0]; tt[1] = toks[1 % n_prompt];
        /* warmup: populate cache with `warm` sequential 1-token forwards so the batched-vs-sequential A/B runs at a
         * later absolute position (the suspect for the token-13 divergence), not right after prefill. */
        int warm = getenv("IN2_PROBE_WARM") ? atoi(getenv("IN2_PROBE_WARM")) : 0;
        int cur_p = p0;
        {
            int wbuf = 0;
            for (int w = 0; w < warm; ++w) {
            const double _fa = wubu_now_s();
                const int rc = in2_forward_at(ctx, &m, &cfg, &tt[w % 2], 1, cur_p, h, logits);
            g_fwd_meas += wubu_now_s() - _fa;
                if (rc != WUBU_INKLING2_OK) { fprintf(stderr, "probe warm rc=%d\n", rc); return rc; }
                int am = 0; for (int v = 1; v < cfg.vocab_size; ++v) if (logits[v] > logits[am]) am = v;
                wbuf = am; (void)wbuf;   /* next fed token: use the argmax just computed, like real generation */
                tt[w % 2] = am;
                ++cur_p;
            }
        }
        in2_state_save();
        if (getenv("IN2_BATCH_SPEED")) {
            /* Does a multi-token forward amortise the expert read? The profile says 72% of MoE is
             * gate_up at ~1.7 GB/s per thread, which is the kernel's bandwidth limit -- so the only
             * way left to read less per token is to read each expert slab ONCE for several tokens.
             * Batched runs first so both arms start from the same cache position, and the sequential
             * arm overwrites those positions. Logits are not needed for a timing. */
            const int B = getenv("IN2_BATCH_B") ? atoi(getenv("IN2_BATCH_B")) : 4;
            int tb[64];
            for (int i = 0; i < B; i++) tb[i] = toks[i % n_prompt];
            extern double in2_phase[8];
            const double _b0 = wubu_now_s();
            const double _bm0 = in2_phase[7];
            int rc = in2_forward_at(ctx, &m, &cfg, tb, B, p0, h, logits);
            const double bat_moe = (in2_phase[7] - _bm0) * 1e3 / B;
            const double bat_ms = (wubu_now_s() - _b0) * 1e3 / B;
            if (rc != WUBU_INKLING2_OK) { fprintf(stderr, "batchspeed rc=%d\n", rc); return rc; }
            const double _s0 = wubu_now_s();
            const double _sm0 = in2_phase[7];
            for (int i = 0; i < B; i++) {
                rc = in2_forward_at(ctx, &m, &cfg, &tb[i], 1, p0 + i, h, logits);
                if (rc != WUBU_INKLING2_OK) { fprintf(stderr, "seqspeed rc=%d\n", rc); return rc; }
            }
            const double seq_ms = (wubu_now_s() - _s0) * 1e3 / B;
            const double seq_moe = (in2_phase[7] - _sm0) * 1e3 / B;
            fprintf(stderr, "BATCHSPEED B=%d batched=%.2f ms/tok seq=%.2f ms/tok ratio=%.2fx | "
                            "moe batched=%.1f seq=%.1f ms/tok (%.2fx)\n",
                    B, bat_ms, seq_ms, seq_ms / bat_ms, bat_moe, seq_moe, seq_moe / (bat_moe > 1e-9 ? bat_moe : 1e-9));
            return 0;
        }
        if (getenv("IN2_VERIFY_BITS")) {
            /* The gate for speculative verify: does a k-token forward return the SAME logits as k one-token forwards?
             * Accept-on-match speculation stays bit-identical to the plain loop only if it does.
             *
             * Both arms start from the SAME saved state, and a seq-vs-seq control runs first: if two identical
             * sequential arms disagree, the engine (or the state restore) is non-deterministic and no batched
             * comparison means anything. This is the "one pair is not a measurement" rule made executable. */
            const int K = getenv("IN2_VERIFY_K") ? atoi(getenv("IN2_VERIFY_K")) : 4;
            const size_t V = (size_t) cfg.vocab_size;
            float *bat = (float *) malloc(V * (size_t) K * sizeof(float));
            float *seqA = (float *) malloc(V * (size_t) K * sizeof(float));
            float *seqB = (float *) malloc(V * (size_t) K * sizeof(float));
            int vt[64];
            if (!bat || !seqA || !seqB) { fprintf(stderr, "verify-bits oom\n"); return 2; }
            for (int i = 0; i < K && i < 64; i++) vt[i] = toks[i % n_prompt];

            /* returns 0 on success; fills rows into dst via the one-token path */
            #define VB_SEQ(dst) do { \
                for (int _i = 0; _i < K; _i++) { \
                    int _rc = in2_forward_at(ctx, &m, &cfg, &vt[_i], 1, p0 + _i, h, logits); \
                    if (_rc != WUBU_INKLING2_OK) { fprintf(stderr, "verify-bits seq rc=%d\n", _rc); return _rc; } \
                    memcpy((dst) + (size_t) _i * V, logits, V * sizeof(float)); \
                } } while (0)

            /* save + REWIND before every arm: in2_state_save snapshots only the conv history, and the position bound
             * lives in the cache, so without the rewind arm B attends arm A's rows. The control caught this in my own
             * probe before it could be blamed on the engine. */
            /* Save ONCE at p0, then RESTORE + rewind before every arm. Calling save() again between arms overwrites the
             * good snapshot with the state the previous arm left behind -- which is exactly what my first two attempts
             * did, and why the control kept disagreeing with itself. */
            in2_state_save();
            in2_state_restore(); in2_state_rewind(p0);  VB_SEQ(seqA);
            /* KV rows for every visit, dumped IMMEDIATELY: the next restore/rewind invalidates them. */
            enum { VSTR = 1024, VMAXV = 8 };
            static float rowsA[64][VMAXV][VSTR], rowsC[64][VMAXV][VSTR];
            int vdim = 0, vnv = 0, kv_ok = 1;
            for (int _i = 0; _i < K && _i < 64; _i++) {
                int _n = in2_probe_rows(p0 + _i, &rowsA[_i][0][0], VSTR, &vdim);
                if (_n < 0) { kv_ok = 0; break; }
                if (_i == 0) vnv = _n;
            }
            in2_state_restore(); in2_state_rewind(p0);  VB_SEQ(seqB);
            in2_state_restore(); in2_state_rewind(p0);
            in2_set_logits_all(bat);
            int vrc = in2_forward_at(ctx, &m, &cfg, vt, K, p0, h, logits);
            in2_set_logits_all(NULL);
            if (kv_ok)
                for (int _i = 0; _i < K && _i < 64; _i++)
                    if (in2_probe_rows(p0 + _i, &rowsC[_i][0][0], VSTR, &vdim) < 0) { kv_ok = 0; break; }
            if (vrc != WUBU_INKLING2_OK) { fprintf(stderr, "verify-bits batched rc=%d\n", vrc); return vrc; }

            /* cmp(A,B) = determinism control; cmp(A,C) = the question */
            for (int arm = 0; arm < 2; arm++) {
                const float *lhs = seqA;
                const float *rhs = arm ? bat : seqB;
                size_t bad = 0, ulp1 = 0, ncmp = 0; double mx = 0.0; int first = -1;
                for (int i = 0; i < K; i++) {
                    for (size_t v = 0; v < V; v++, ncmp++) {
                        float a = lhs[(size_t) i * V + v], b = rhs[(size_t) i * V + v];
                        /* Skip rows the SEQUENTIAL path never wrote: the buffer is cfg.vocab_size wide (201024) but the
                         * model's head has 200058 rows, and the 966-slot difference carries uninitialised memory. Those
                         * slots are the whole of the 1e30 sentinel seen above -- they are not a batched-vs-seq result. */
                        if (!(fabsf(a) <= 31.0f)) { ncmp--; ncmp++; continue; }
                        if (memcmp(&a, &b, sizeof(float)) != 0) {
                            unsigned ua = 0, ub = 0;
                            memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
                            if (ua > ub) { unsigned t2 = ua; ua = ub; ub = t2; }
                            if (ub - ua <= 1) ulp1++;
                            else { bad++; if (first < 0) first = i; }
                            double dd = fabs((double) a - (double) b); if (dd > mx) mx = dd;
                        }
                    }
                }
                for (int i = 0; i < K; i++) {
                    size_t bad_i = 0; double mxi = 0.0;
                    for (size_t v = 0; v < V; v++) {
                        float a = lhs[(size_t) i * V + v], b = rhs[(size_t) i * V + v];
                        if (memcmp(&a, &b, sizeof(float)) != 0) bad_i++;
                        double dd = fabs((double) a - (double) b); if (dd > mxi) mxi = dd;
                    }
                    printf("  VB pos %d: %zu/%zu differ (max|d|=%.3e)\n", i, bad_i, V, mxi);
                }
                printf("VERIFYBITS %s K=%d compared=%zu mismatched>1ulp=%zu (first pos %d) 1ulp=%zu max|d|=%.3e -> %s\n",
                       arm ? "seq-vs-BATCHED" : "seq-vs-seq CONTROL", K, ncmp, bad, first, ulp1, mx,
                       bad ? "DIFFERENT" : (ulp1 ? "same up to 1 ulp" : "BIT-IDENTICAL"));
            }
            if (kv_ok && vnv > 0 && vdim > 0) {
                printf("KVROWS vdim=%d visits=%d\n", vdim, vnv);
                int firstpos = -1, firstvis = -1;
                for (int i = 0; i < K; i++) {
                    for (int v = 0; v < vnv; v++) {
                        size_t bad = 0; double mx = 0.0;
                        for (int e = 0; e < vdim; e++) {
                            float a = rowsA[i][v][e], c = rowsC[i][v][e];
                            if (memcmp(&a, &c, 4) != 0) bad++;
                            double dd = fabs((double) a - (double) c); if (dd > mx) mx = dd;
                        }
                        if (bad) {
                            printf("KVROWS pos %d visit %d: %zu/%d rows differ (max|d|=%.3e)\n", i, v, bad, vdim, mx);
                            if (firstpos < 0) { firstpos = i; firstvis = v; }
                        }
                    }
                }
                if (firstpos < 0) printf("KVROWS all visits identical -> divergence is downstream of the K cache\n");
                else printf("KVROWS first divergence: pos %d visit %d\n", firstpos, firstvis);
            }
            /* Cause test: the SAME batch, but with per-token conv stream ids -- the path this file's own comment calls
             * "correctness first", where the batch is walked token by token so each token appends to the stream's real
             * 4-tap history instead of sharing one. If this matches sequential bitwise, the shared batch conv is the
             * whole difference and the fix is known rather than guessed. */
            float *bat2 = (float *) malloc(V * (size_t) K * sizeof(float));
            int vb_rc2 = -1;
            if (bat2) {
                static const int ids0[64] = { 0 };
                in2_state_restore(); in2_state_rewind(p0);
                in2_conv_set_ids(ids0);
                in2_set_logits_all(bat2);
                vb_rc2 = in2_forward_at(ctx, &m, &cfg, vt, K, p0, h, logits);
                in2_set_logits_all(NULL);
                in2_conv_set_ids(NULL);
            }
            /* Which side is garbage? The soft-cap bounds every real logit to +-30, so any |x| > 1e3 is unwritten memory
             * (or a NaN). Counting per row on both buffers says exactly which rows the engine actually produced. */
            for (int i = 0; i < K; i++) {
                size_t ov_b = 0, ov_s = 0, nan_b = 0;
                for (size_t v = 0; v < V; v++) {
                    float x = bat[(size_t) i * V + v];
                    if (!isfinite(x)) nan_b++; else if (fabsf(x) > 1e3f) ov_b++;
                    if (fabsf(seqA[(size_t) i * V + v]) > 1e3f) ov_s++;
                }
                printf("  VB range pos %d: bat |x|>1e3=%zu nonfinite=%zu | seqA |x|>1e3=%zu\n", i, ov_b, nan_b, ov_s);
            }
            if (bat2 && vb_rc2 == WUBU_INKLING2_OK) {
                size_t bad = 0, ulp1 = 0, ncmp = 0; double mx = 0.0; int first = -1;
                for (int i = 0; i < K; i++) {
                    for (size_t v = 0; v < V; v++, ncmp++) {
                        float a = seqA[(size_t) i * V + v], b = bat2[(size_t) i * V + v];
                        if (memcmp(&a, &b, sizeof(float)) != 0) {
                            unsigned ua = 0, ub = 0;
                            memcpy(&ua, &a, 4); memcpy(&ub, &b, 4);
                            if (ua > ub) { unsigned t2 = ua; ua = ub; ub = t2; }
                            if (ub - ua <= 1) ulp1++;
                            else { bad++; if (first < 0) first = i; }
                            double dd = fabs((double) a - (double) b); if (dd > mx) mx = dd;
                        }
                    }
                }
                printf("VERIFYBITS seq-vs-BATCHED+CONVIDS K=%d compared=%zu mismatched>1ulp=%zu (first pos %d) 1ulp=%zu max|d|=%.3e -> %s\n",
                       K, ncmp, bad, first, ulp1, mx,
                       bad ? "DIFFERENT" : (ulp1 ? "same up to 1 ulp" : "BIT-IDENTICAL"));
            }
            free(bat); free(bat2); free(seqA); free(seqB);
            return 0;
        }
        if (getenv("IN2_DISJOINT_PROBE")) {
            extern void in2_set_pos(const int *);
            const int gap = getenv("IN2_DISJOINT_GAP") ? atoi(getenv("IN2_DISJOINT_GAP")) : 64;
            int pos2[2] = { p0, p0 + gap };
            float *la = (float *)calloc((size_t)2 * cfg.vocab_size, sizeof(float));
            if (!la) return 2;
            /* The arms must start from IDENTICAL state: the 4-tap conv histories advance per token, so a
             * single-token run after a batched one begins from the batched run's conv, not the prefill's. Save,
             * run, restore + rewind for every arm. */
            extern int in2_state_save(void);
            extern void in2_state_restore(void);
            extern void in2_state_rewind(int);
            float *s0 = (float *)calloc((size_t)cfg.vocab_size, sizeof(float));
            float *s1 = (float *)calloc((size_t)cfg.vocab_size, sizeof(float));
            if (!s0 || !s1) return 2;
            in2_state_save();
            if (in2_forward_at(ctx, &m, &cfg, &tt[0], 1, pos2[0], h, s0) != WUBU_INKLING2_OK) return 3;
            in2_state_restore(); in2_state_rewind(pos2[0]);
            if (in2_forward_at(ctx, &m, &cfg, &tt[1], 1, pos2[1], h, s1) != WUBU_INKLING2_OK) return 3;
            in2_state_restore(); in2_state_rewind(pos2[0]);
            in2_set_logits_all(la);
            in2_set_pos(pos2);
            int rc = in2_forward_at(ctx, &m, &cfg, tt, 2, p0, h, logits);
            in2_set_pos(NULL);
            in2_set_logits_all(NULL);
            if (rc != WUBU_INKLING2_OK) { fprintf(stderr, "disjoint batched rc=%d\n", rc); return rc; }
            double d0 = 0, d1 = 0; int nz0 = 0, nz1 = 0;
            for (int v = 0; v < cfg.vocab_size; ++v) {
                const double a0 = fabs((double)la[v] - (double)s0[v]);
                const double a1 = fabs((double)la[cfg.vocab_size + v] - (double)s1[v]);
                if (a0 > d0) d0 = a0; if (a1 > d1) d1 = a1;
                if (a0 != 0.0) ++nz0; if (a1 != 0.0) ++nz1;
            }
            int am0 = 0, am1 = 0; for (int v = 1; v < cfg.vocab_size; ++v) { if (la[v] > la[am0]) am0 = v; if (s0[v] > s0[am0]) am1 = v; }
            fprintf(stderr, "DISJOINT pos=%d,%d | row0 max|d|=%.3e (%d/%d) | row1 max|d|=%.3e (%d/%d) | argmax bat=%d seq=%d | la0=%.4g s0=%.4g\n",
                    pos2[0], pos2[1], d0, nz0, cfg.vocab_size, d1, nz1, cfg.vocab_size, am0, am1, (double)la[0], (double)s0[0]);
            return (d0 == 0.0 && d1 == 0.0) ? 0 : 4;
        }
        if (getenv("IN2_TWO_STREAM_PROBE")) {
            /* Two sequences, one shared row cache, two conv histories. Stream 1 lives at a base far above stream 0's
             * positions; the ring plus kpostag makes the gap unservable and jlo = max(window, base) keeps attention
             * inside each stream. The comparison is stream 1's row: solo step first, rewind, then a batched step whose
             * second token is the same token at the same position from the same conv state. */
            extern int  in2_stream_new(int);
            extern int  in2_stream_use(int);
            extern void in2_conv_set_ids(const int *);
            extern void in2_set_pos(const int *);
            extern void in2_set_logits_all(float *);
            extern void in2_state_rewind(int);
            const int B = getenv("IN2_TWO_STREAM_BASE") ? atoi(getenv("IN2_TWO_STREAM_BASE")) : 20000;
            fprintf(stderr, "TWO_STREAM entry base=%d p0=%d\n", B, p0);
            const int s1 = in2_stream_new(B);
            if (s1 < 0) { fprintf(stderr, "TWO_STREAM stream_new failed\n"); return 2; }
            fprintf(stderr, "TWO_STREAM stream=%d created\n", s1);
            int pre[2] = { tt[0], tt[1] };
            in2_stream_use(s1);
            if (in2_forward_at(ctx, &m, &cfg, pre, 2, B, h, logits) != 0) { fprintf(stderr, "TWO_STREAM prefill failed\n"); return 3; }
            fprintf(stderr, "TWO_STREAM prefilled at %d\n", B);
            float *solo = (float *)calloc((size_t)cfg.vocab_size, sizeof(float));
            if (!solo) return 2;
            if (in2_forward_at(ctx, &m, &cfg, &tt[1], 1, B + 2, h, solo) != 0) { fprintf(stderr, "TWO_STREAM solo failed\n"); return 3; }
            fprintf(stderr, "TWO_STREAM solo done\n");
            in2_state_rewind(B + 2);          /* stream 1's rows and conv go back to just after the prefill */
            in2_stream_use(0);
            float *both = (float *)calloc((size_t)2 * cfg.vocab_size, sizeof(float));
            if (!both) return 2;
            int pos2[2] = { p0, B + 2 };
            int ids[2]  = { 0, s1 };
            in2_set_logits_all(both); in2_set_pos(pos2); in2_conv_set_ids(ids);
            const int rc = in2_forward_at(ctx, &m, &cfg, tt, 2, p0, h, logits);
            in2_conv_set_ids(NULL); in2_set_pos(NULL); in2_set_logits_all(NULL);
            if (rc != 0) { fprintf(stderr, "TWO_STREAM batched rc=%d\n", rc); return rc; }
            double d = 0; int nz = 0;
            for (int v = 0; v < cfg.vocab_size; ++v) {
                const double a = fabs((double)both[cfg.vocab_size + v] - (double)solo[v]);
                if (a > d) d = a; if (a != 0.0) ++nz;
            }
            fprintf(stderr, "TWO_STREAM base=%d | stream1 row max|d|=%.3e (%d/%d differ)\n", B, d, nz, cfg.vocab_size);
            return d == 0.0 ? 0 : 4;
        }
        if (batched) {
            float *la = (float *)calloc((size_t)2 * cfg.vocab_size, sizeof(float));
            if (!la) { fprintf(stderr, "probe oom\n"); return 2; }
            in2_set_logits_all(la);
        const double _da = wubu_now_s();
            const int rc = in2_forward_at(ctx, &m, &cfg, tt, 2, p0, h, logits);
        g_fwd_meas += wubu_now_s() - _da;
            in2_set_logits_all(NULL);
            if (rc != WUBU_INKLING2_OK) { fprintf(stderr, "probe batched rc=%d\n", rc); return rc; }
            memcpy(row0, la, sizeof(float) * cfg.vocab_size);
            memcpy(row1, la + cfg.vocab_size, sizeof(float) * cfg.vocab_size);
        } else {
            int rc = in2_forward_at(ctx, &m, &cfg, &tt[0], 1, p0, h, row0);
            if (rc != WUBU_INKLING2_OK) { fprintf(stderr, "probe seq0 rc=%d\n", rc); return rc; }
            rc = in2_forward_at(ctx, &m, &cfg, &tt[1], 1, p0 + 1, h, row1);
            if (rc != WUBU_INKLING2_OK) { fprintf(stderr, "probe seq1 rc=%d\n", rc); return rc; }
        }
        FILE *fp = fopen(out, "wb");
        if (!fp) { fprintf(stderr, "probe cannot write %s\n", out); return 2; }
        fwrite(row0, sizeof(float), cfg.vocab_size, fp);
        fwrite(row1, sizeof(float), cfg.vocab_size, fp);
        fclose(fp);
        fprintf(stderr, "PROBE prefill=%d batched=%d -> %s\n", p0, batched, out);
        if (getenv("IN2_PROBE_K")) {
            const int stride = 2048;
            float *rows = (float *)calloc((size_t)IN2_PROBE_MAXV * (size_t)stride, sizeof(float));
            FILE *kf = rows ? fopen(getenv("IN2_PROBE_K"), "wb") : NULL;
            if (kf) {
                for (int which = 0; which < 2; ++which) {
                    int dim = 0;
                    const int nv = in2_probe_rows(p0 + which, rows, stride, &dim);
                    int hdr[2]; hdr[0] = nv; hdr[1] = dim;
                    fwrite(hdr, sizeof(int), 2, kf);
                    if (nv > 0 && dim > 0) {
                        for (int v = 0; v < nv; ++v)
                            fwrite(rows + (size_t)v * stride, sizeof(float), (size_t)dim, kf);
                    }
                }
                fclose(kf);
                fprintf(stderr, "PROBE K rows -> %s%c", getenv("IN2_PROBE_K"), 10);
            }
            free(rows);
        }
        return 0;
    }


    const double t_start_lookup = wall_now();
    g_t0 = wall_now();   /* the timed run starts when generation starts, not when the model loads */
    if (getenv("IN2_LOOKUP") && atoi(getenv("IN2_LOOKUP")) != 0) {
        /* Prompt-lookup speculative decoding. Parity is by construction: the drafter only PROPOSES, and a draft is accepted
         * only when the target's own greedy argmax at that position equals it, so every emitted token is one the plain
         * loop would have emitted from the same logits. */
        /* K is the "gear": a longer draft means more tokens per weight read, which is the only lever a bandwidth wall
         * leaves. IN2_LOOKUP_RAMP spools it like a turbo -- start at 2, add 2 for every fully-accepted draft, drop straight
         * back to 2 on the first rejection -- instead of paying the flat-gear cost of a long draft that keeps missing. */
        const int Kcap = getenv("IN2_LOOKUP_K") ? atoi(getenv("IN2_LOOKUP_K")) : 4;
        const int ramp = getenv("IN2_LOOKUP_RAMP") ? atoi(getenv("IN2_LOOKUP_RAMP")) : 0;
        int K = ramp ? 2 : Kcap;
        if (K > 64) K = 64;                       /* draft[64] / feed[65] bound the gear */
        if (Kcap > 64) fprintf(stderr, "LOOKUP: K capped at 64 (draft array bound)\n");
        if (K > 0) fprintf(stderr, "LOOKUP: spec loop enabled. NOTE: a batched n_tok>1 verify is NOT bit-identical to sequential -- measured max|d|=0.757 logits over the real vocab, 679765/804096 elements beyond 1 ULP, whose source is a 1.2e-06 K-row reassociation amplified across 24 layers (IN2_VERIFY_BITS / KVROWS). The accept rule below compares greedy argmax against the BATCHED rows, so under greedy a draft the sequential path would have taken can still be rejected, and vice versa. Accept stats below.\n");
        /* Sized to the CAP, not to the current gear: with the ramp the gear grows after this point, and a buffer sized for
         * the first gear lets a later verification write (K+1) rows into 3 -- silent corruption, and the first ramp run did
         * exactly that: exit 0, no generation, no error. */
        float *la = (float *)malloc(sizeof(float) * (size_t)(Kcap + 2) * (size_t)cfg.vocab_size);
        if (!la) { fprintf(stderr, "IN2_LOOKUP: oom for %d x %d logits\n", K + 1, cfg.vocab_size); return 2; }
        long long n_drafted = 0, n_accepted = 0, n_forward = 0, n_replay = 0;
        int produced = 0, n = n_prompt;
        /* The plain loop's step 0 is the prompt prefill, not a single-token prime: without it the first step has no
         * context at all and the run diverges five tokens in. */
        {
            const int rc0 = in2_forward_at(ctx, &m, &cfg, toks, n_prompt, 0, h, logits);
            ++n_forward;
            if (rc0 != WUBU_INKLING2_OK) { free(la); return rc0; }
            used_cache = 1;
            int b0 = 0; float v0 = -1e30f;
            for (int i = 0; i < cfg.vocab_size; ++i) if (logits[i] > v0) { v0 = logits[i]; b0 = i; }
            toks[n] = b0; ++n; ++produced;
        }
        while (produced < n_gen && (!quant_budget || wall_now() - g_t0 < quant_budget)) {
            /* prime: one ordinary step. Processes position n-1 and yields the token for position n. */
        const double _ga = wubu_now_s();
            int rc = in2_forward_at(ctx, &m, &cfg, &toks[n - 1], 1, n - 1, h, logits);
        g_fwd_meas += wubu_now_s() - _ga;
            { static int _dbg = 0; if (_dbg++ == 0) fprintf(stderr, "BRACKET first=%.4f n_forward=%d\n", g_fwd_meas, n_forward); }
            ++n_forward;
            if (rc != WUBU_INKLING2_OK) { free(la); return rc; }
            used_cache = 1;
            toks[n] = pick_token(logits, cfg.vocab_size); ++n; ++produced;
            /* draft: longest suffix of the history seen earlier, take up to K tokens that followed it */
            int nd = 0, draft[64];
            if (produced < n_gen) {
                for (int len = 8; len >= 1 && nd == 0; --len) {
                    if (n - len - 1 < len) continue;
                    for (int j = n - 1 - len; j >= len; --j) {
                        if (memcmp(toks + (j - len), toks + (n - len), sizeof(int) * (size_t)len) == 0) {
                            int avail = n - j; if (avail > K) avail = K;
                            for (int q = 0; q < avail; ++q) draft[q] = toks[j + q];
                            nd = avail; break;
                        }
                    }
                }
            }
            if (nd <= 0) { fflush(stdout); continue; }
            /* verify: feed position n-1 (the token just emitted, not yet processed) plus the drafts. Row q is the
             * prediction for the token at position n+q, which is draft q. */
            int feed[65];
            feed[0] = toks[n - 1];
            for (int q = 0; q < nd; ++q) feed[q + 1] = draft[q];
            in2_state_save();
            in2_set_logits_all(la);
            rc = in2_forward_at(ctx, &m, &cfg, feed, nd + 1, n - 1, h, logits);
            in2_set_logits_all(NULL);
            ++n_forward;
            if (rc != WUBU_INKLING2_OK) { free(la); return rc; }
            int acc = 0;
            for (int q = 0; q < nd; ++q) {
                const float *row = la + (size_t)q * (size_t)cfg.vocab_size;
                int a = 0; float av = -1e30f;
                for (int i = 0; i < cfg.vocab_size; ++i) if (row[i] > av) { av = row[i]; a = i; }
                if (a != draft[q]) break;
                acc = q + 1;
            }
            n_drafted += nd; n_accepted += acc;
            if (ramp) {
                if (nd > 0 && acc == nd) { K += 2; if (K > 64) K = 64; if (K > Kcap) K = Kcap; }
                else if (nd > 0) K = 2;                     /* missed: back to first gear, the long draft was wasted work */
                if (K < 2) K = 2;
            }
            if (acc < nd) {
                /* Roll back. Histories return to the pre-verification snapshot, K/V rows at or beyond n are invalidated,
                 * then the accepted drafts are replayed so both conv histories sit at the true prefix. Without this the
                 * record is correct for ~5 tokens and then wrong, which is exactly how the first attempt failed. */
                in2_state_restore();
                in2_state_rewind(n);
                if (acc > 0) {
                    rc = in2_forward_at(ctx, &m, &cfg, draft, acc, n, h, logits);
                    ++n_forward; ++n_replay;
                    if (rc != WUBU_INKLING2_OK) { free(la); return rc; }
                }
            }
            for (int q = 0; q < acc && produced < n_gen; ++q) { toks[n] = draft[q]; ++n; ++produced; }
            if (produced < n_gen) {
                /* the correction: the target's own argmax at the first position the drafter got wrong */
                const float *row = la + (size_t)acc * (size_t)cfg.vocab_size;
                int a = 0; float av = -1e30f;
                for (int i = 0; i < cfg.vocab_size; ++i) if (row[i] > av) { av = row[i]; a = i; }
                toks[n] = a; ++n; ++produced;
            }
            if (!getenv("IN2_NO_060")) {
                static int _s60 = 0;
                if (!_s60 && produced >= 60) { _s60 = 1; fprintf(stderr, "0-60: %.2f s (gear K=%d)\n", wall_now() - t_start_lookup, K); }
            }
            fflush(stdout);
        }
        free(la);
        fprintf(stderr, "LOOKUP: %lld forwards for %d tokens (%.2f fwd/token), drafted %lld, accepted %lld = %.1f%%, replays %lld\n",
                n_forward, produced, produced ? (double)n_forward / (double)produced : 0.0,
                n_drafted, n_accepted, n_drafted ? 100.0 * (double)n_accepted / (double)n_drafted : 0.0, n_replay);
        fprintf(stderr, "RACE: %d tokens in %.2f s = %.2f tok/s, context depth %d\n",
                produced, wall_now() - t_start_lookup, produced / (wall_now() - t_start_lookup), n);
        /* The lookup path never printed its tokens, so its output could not be compared with the plain path at all --
         * a spec mode whose text is uninspectable is a spec mode nobody can trust. One machine-readable line. */
        printf("LOOKUPTOKS:");
        for (int _i = n_prompt; _i < n; ++_i) printf(" %d", toks[_i]);
        printf("\n");
        t_total = wall_now() - t_start_lookup;
    } else {
    /* Both sides of the FWDMEAS reconciliation must start at the same instant. g_fwd_meas lives here and starts
     * at zero, but the layer-visit timers live in the engine and had already accumulated every forward this
     * process ran before this loop -- which is why the line could report layer-visits at 189.8% of forward. */
    g_fwd_meas = 0.0;
    { extern double in2_lay_sec, in2_slide_sec, in2_full_sec;
      in2_lay_sec = in2_slide_sec = in2_full_sec = 0.0; }
    if (g_t0 <= 0.0) g_t0 = wall_now();
    for (int step = 0; step < n_gen && (!quant_budget || wall_now() - g_t0 < quant_budget); ++step) {
        const clock_t t_step0 = clock(); (void)t_step0;
        const int n = n_prompt + step;
        /* With a cache the prompt is prefilled once and each step pushes a single token at its real position;
         * without one the whole prefix is recomputed, which is the O(n^2) behaviour this is meant to replace.
         * Cache on by default now: the full-recompute path was the safe default while the cache could hide a bug, but
         * 34/34 oracle tokens match with it enabled, and the two paths produce bit-identical hidden states. IN2_NO_KV
         * forces the full recompute for debugging. */
        const int incremental = getenv("IN2_NO_KV") == NULL && step > 0;
        unsigned long long f0, r0, o0, f1, r1, o1;
        fault_now(&f0, &r0, &o0);   /* before the timer, so the delta covers the forward exactly */
        const double t_f0 = wall_now();
        int rc = WUBU_INKLING2_OK;
        if (!incremental && step == 0 && !getenv("IN2_NO_PREFILL_SEQ")) {
            /* Token-by-token prefill through the decode path (default on, 2026-12-09: measured
             * faster than batched at 90 words -- 33.9s vs 38.8s -- GPU-pure with ZERO cpu_rows,
             * where batched nt>1 lanes fall to CPU-dot exemptions ty12/14/16/18/19. Short-prompt
             * text unchanged. IN2_NO_PREFILL_SEQ=1 restores batched prefill. */
            rc = WUBU_INKLING2_OK;
            for (int pi = 0; pi < n && rc == WUBU_INKLING2_OK; ++pi) {
                if (pi + 1 < n) setenv("IN2_SKIP_HEAD", "1", 1); else unsetenv("IN2_SKIP_HEAD");
                rc = in2_forward_at(ctx, &m, &cfg, &toks[pi], 1, pi, h, logits);
            }
            unsetenv("IN2_SKIP_HEAD");
        } else {
            rc = incremental
                ? in2_forward_at(ctx, &m, &cfg, &toks[n - 1], 1, n - 1, h, logits)
                : in2_forward_at(ctx, &m, &cfg, toks, n, 0, h, logits);
        }
        const double t_f1 = wall_now();
        /* The reconciliation FWDMEAS prints compares g_fwd_meas against the layer-visit timers, but this loop --
         * the one generation actually takes -- never added to it, so the line printed forward=0.000 and
         * outside-layers=0.000 and reported "-100.0% vs wall". Accumulate it here. */
        g_fwd_meas += t_f1 - t_f0;
        fault_now(&f1, &r1, &o1);
        if (rc != WUBU_INKLING2_OK) { fprintf(stderr, "step %d rc=%d\n", step, rc); return rc; }
        used_cache |= incremental;
        /* The oracle calls this seam `logprobs` (project-maya ref/inkling2.py dumps log_softmax per position). The
         * engine had no full-vector dump at all, only IN2_TOPK's five values, so no logit-vector gate against the
         * oracle was possible. Dump the raw logits for every position; seam_cmp converts both sides to log-softmax. */
        if (getenv("IN2_DUMP_LOGITS")) {
            static FILE *lf = NULL;
            if (!lf) lf = fopen(getenv("IN2_DUMP_LOGITS"), "wb");
            if (lf) { fwrite(logits, sizeof(float), (size_t)cfg.vocab_size, lf); fflush(lf); }
        }
        /* This is the loop that actually emits tokens; the pick must go through the sampler or IN2_TEMP is ignored
         * here and every seed produces the greedy string (measured: three seeds, identical output). */
        int best = pick_token(logits, cfg.vocab_size); float bv = logits[best];
        toks[n] = best;
        const double t_after = wall_now();
        const double dt = t_after - t_step;
        t_step = t_after;
        t_total += dt;
        { extern void in2_region_report(void); if (getenv("IN2_REGION")) in2_region_report(); }
        { extern long long in2_rows_calls, in2_rows_macs, in2_rows_nt_sum;
          if (getenv("IN2_REGION"))
              fprintf(stderr, "ROWSCALL calls=%lld macs=%lld nt_sum=%lld\n", in2_rows_calls, in2_rows_macs, in2_rows_nt_sum); }
        { extern long long in2_tot_calls, in2_tot_macs; extern long in2_moe_gpu_calls, in2_moe_cpu_calls;
          extern long in2_dq_n, in2_dq_miss; extern long in2_nt_calls, in2_nt_unmapped;
          if (getenv("IN2_REGION"))
              fprintf(stderr, "COUNTS matvec=%lld macs=%lld moe_gpu=%ld moe_cpu=%ld dq_entries=%ld dq_miss=%ld nt_calls=%ld nt_unmapped=%ld\n",
                      in2_tot_calls, in2_tot_macs, in2_moe_gpu_calls, in2_moe_cpu_calls, in2_dq_n, in2_dq_miss,
                      in2_nt_calls, in2_nt_unmapped); }
        { extern double in2_moe_call_sec; extern long in2_moe_calls_ext;
          if (getenv("IN2_REGION"))
              fprintf(stderr, "MOECALL total=%.3f s calls=%ld avg=%.4f s\n", in2_moe_call_sec, in2_moe_calls_ext,
                      in2_moe_calls_ext ? in2_moe_call_sec / (double) in2_moe_calls_ext : 0.0); }
        if (getenv("IN2_PARTS")) { extern void in2_parts_dump_pub(void); in2_parts_dump_pub(); }
        printf("gen[%d] id=%d logit=%.4f  %.3fs wall (fwd %.3fs + %.3fs other)  (%.2f tok/s at prefix %d)"
               "  faults %llu  disk %.1f MB / %llu reads\n",
               step, best, bv, dt, t_f1 - t_f0, dt - (t_f1 - t_f0), dt > 0 ? 1.0 / dt : 0.0, n,
               f1 - f0, (double) (r1 - r0) / 1048576.0, o1 - o0);
        printf("      ws %.0f MB  faults/MB-touched %.0f\n",
               (double) g_ws / 1048576.0, (f1 - f0) ? 1535.0 / ((double) (f1 - f0) * 4096.0 / 1048576.0) : 0.0);
        if (getenv("IN2_TOPK")) {
            /* Top-k of the same distribution, so a near-tie can be judged against llama-server's
             * completion_probabilities instead of only by the argmax. */
            const int K = atoi(getenv("IN2_TOPK"));
            static int used[64];
            for (int r = 0; r < K && r < 64; ++r) {
                int bi = -1; float bvv = -1e30f;
                for (int i = 0; i < cfg.vocab_size; ++i) {
                    int skip = 0;
                    for (int q = 0; q < r; ++q) if (used[q] == i) { skip = 1; break; }
                    if (!skip && logits[i] > bvv) { bvv = logits[i]; bi = i; }
                }
                used[r] = bi;
                fprintf(stderr, "TOPK %d %d %.4f\n", r, bi, bvv);
            }
        }
        fflush(stdout);
    }
    }
    if (n_gen > 0 && t_total > 0)
        fprintf(stderr, "TIMING: %d tokens in %.1fs = %.2f tok/s (%s)\n",
                n_gen, t_total, (double)n_gen / t_total, used_cache ? "KV cache" : "full recompute");
    /* The phase timers inside the forward add up to ~5.6 s of a 7.8 s run, so a quarter of every token is spent
     * somewhere that is neither a layer visit nor a phase. This line names the two halves: time inside
     * in2_forward_at (head, embed, final norm, sampling) and time outside it (the harness). */
    if (n_gen > 0 && t_total > 0 && getenv("IN2_PERF")) {
        extern double in2_lay_sec; extern long in2_lay_n;
        fprintf(stderr, "FWDWALL forward=%.3f s (%.2f ms/tok) wall=%.3f s (%.2f ms/tok) outside-forward=%.3f s (%.2f ms/tok)\n",
                g_fwd_meas, 1e3 * g_fwd_meas / n_gen, t_total, 1e3 * t_total / n_gen,
                t_total - g_fwd_meas, 1e3 * (t_total - g_fwd_meas) / n_gen);
        /* visits vs the forward that contains them: the difference is what the forward does between layer visits
         * (embed, head, coda) plus whatever the visit timer does not cover. */
        fprintf(stderr, "VISITS n=%ld inner=%.3f s (%.2f ms/tok, %.2f ms/visit) outside-visits=%.3f s (%.2f ms/tok)\n",
                in2_lay_n, in2_lay_sec, 1e3 * in2_lay_sec / n_gen,
                in2_lay_n ? 1e3 * in2_lay_sec / (double) in2_lay_n : 0.0,
                g_fwd_meas - in2_lay_sec, 1e3 * (g_fwd_meas - in2_lay_sec) / n_gen);
        /* the sliding path's own accumulators, which until now were only printed from a dead branch in model.c */
        { extern double in2_arq_sec, in2_mixfn_sec, in2_alloc_sec, in2_tail_sec;
          extern long in2_arq_calls;
          fprintf(stderr, "SLIDE arq=%.3f s (%ld) mix=%.3f s alloc=%.3f s tail=%.3f s | per token: arq %.2f ms mix %.2f ms alloc %.2f ms tail %.2f ms\n",
                  in2_arq_sec, in2_arq_calls, in2_mixfn_sec, in2_alloc_sec, in2_tail_sec,
                  1e3 * in2_arq_sec / n_gen, 1e3 * in2_mixfn_sec / n_gen,
                  1e3 * in2_alloc_sec / n_gen, 1e3 * in2_tail_sec / n_gen); }
        /* Two phase arrays, two owners: in2_phase[] is bumped by TKPH() in the sliding path, in2_fph[] by FP2() in
         * the full path. PHASE8 prints the second one only, which is why the 40 sliding visits per token looked like
         * they had no phases at all. Print both, side by side, in ms/token. */
        { extern double in2_phase[8], in2_fph[8];
          fprintf(stderr, "PHASEBOTH ms/tok  i:  slide(TKPH)  full(FP2)\n");
          for (int _i = 0; _i < 8; ++_i)
              fprintf(stderr, "  [%d] %8.2f  %8.2f\n", _i, 1e3 * in2_phase[_i] / n_gen, 1e3 * in2_fph[_i] / n_gen); }
        { extern double in2_mix_t[3]; extern long in2_mix_n, in2_mix_blk;
          fprintf(stderr, "MIXW %ld calls, %.1f blocks/call | copy %.2f ms/tok  norm+dots %.2f ms/tok  (%.1f us/call)\n",
                  in2_mix_n, in2_mix_n ? (double)in2_mix_blk / (double)in2_mix_n : 0.0,
                  1e3 * in2_mix_t[0] / n_gen, 1e3 * in2_mix_t[1] / n_gen,
                  in2_mix_n ? 1e6 * (in2_mix_t[0] + in2_mix_t[1]) / (double)in2_mix_n : 0.0); }
        { extern double in2_gate_sec; extern long in2_gate_n;
          fprintf(stderr, "GATEW %ld visits | %.2f ms/tok | %.1f us/visit\n",
                  in2_gate_n, 1e3 * in2_gate_sec / n_gen,
                  in2_gate_n ? 1e6 * in2_gate_sec / (double)in2_gate_n : 0.0); }
        { extern double in2_tk_gu, in2_tk_act, in2_tk_dn, in2_tk_acc, in2_tk_route, in2_tk_region;
          fprintf(stderr, "TOKW ms/tok  gu=%.2f act=%.2f dn=%.2f acc=%.2f | route=%.2f region=%.2f\n",
                  1e3 * in2_tk_gu / n_gen, 1e3 * in2_tk_act / n_gen, 1e3 * in2_tk_dn / n_gen,
                  1e3 * in2_tk_acc / n_gen, 1e3 * in2_tk_route / n_gen, 1e3 * in2_tk_region / n_gen); }
    }
    if (getenv("IN2_PERF")) {
        extern double in2_fph[8], in2_kvproj_sec, in2_kvconv_sec;
        if (getenv("IN2_MOE_SPLIT")) {
            extern double in2_ms_gath, in2_ms_gu, in2_ms_act, in2_ms_dn, in2_ms_scat, in2_ms_acc;
            extern double in2_ms_setup, in2_ms_free, in2_ms_route;
            extern double in2_tk_gu, in2_tk_act, in2_tk_dn, in2_tk_acc;
            extern double in2_tk_route, in2_tk_region, in2_tk_zero;
            double tot = in2_ms_gath + in2_ms_gu + in2_ms_act + in2_ms_dn + in2_ms_scat + in2_ms_setup + in2_ms_free + in2_ms_route;
            fprintf(stderr, "MOESPLIT setup=%.3f gather=%.3f gu=%.3f act=%.3f down=%.3f scatter=%.3f free=%.3f route=%.3f | accum=%.3f  sum=%.3f (%.1f%% gu, %.1f%% down, %.1f%% act, %.1f%% gather, %.1f%% scatter)\n",
                    in2_ms_setup, in2_ms_gath, in2_ms_gu, in2_ms_act, in2_ms_dn, in2_ms_scat, in2_ms_free, in2_ms_route, in2_ms_acc, tot,
                    tot > 0 ? 100.0 * in2_ms_gu / tot : 0, tot > 0 ? 100.0 * in2_ms_dn / tot : 0,
                    tot > 0 ? 100.0 * in2_ms_act / tot : 0, tot > 0 ? 100.0 * in2_ms_gath / tot : 0,
                    tot > 0 ? 100.0 * in2_ms_scat / tot : 0);
            double kt = in2_tk_gu + in2_tk_act + in2_tk_dn + in2_tk_acc;
            fprintf(stderr, "TOKENWALL route=%.3f zero=%.3f region=%.3f accum=%.3f | (cpu-spans: gu=%.3f act=%.3f down=%.3f)\n",
                    in2_tk_route, in2_tk_zero, in2_tk_region, in2_tk_acc, in2_tk_gu, in2_tk_act, in2_tk_dn);
            { extern double in2_lay_sec, in2_slide_sec, in2_full_sec;
              extern long in2_lay_n;
              extern double in2_unacc_sec;
              /* in2_lay_sec is the TOTAL of every visit; in2_full_sec / in2_slide_sec are SUBSETS of it, added
               * by the same macro from the same _dt. Summing all three counted every visit twice -- which is why
               * this line reported layer-visits at 189% of the forward it sits inside. */
              const double lay = in2_lay_sec;
              fprintf(stderr, "FWDMEAS visits=%ld  forward=%.3f s | layer-visits=%.3f s (%.1f%%) | outside-layers=%.3f s (%.1f%%) | vs-wall=%+.1f%%\n", in2_lay_n,
                      g_fwd_meas, lay, g_fwd_meas > 0 ? 100.0 * lay / g_fwd_meas : 0.0,
                      g_fwd_meas - lay, g_fwd_meas > 0 ? 100.0 * (g_fwd_meas - lay) / g_fwd_meas : 0.0,
                      t_total > 0 ? 100.0 * (g_fwd_meas - t_total) / t_total : 0.0);
              { extern double in2_fph[8];
                fprintf(stderr, "FULLSEQ loads=%.3f mix=%.3f q=%.3f kvconv=%.3f attn=%.3f gate_after=%.3f moe=%.3f | sum=%.3f s\n",
                        in2_fph[0], in2_fph[1], in2_fph[2], in2_fph[3], in2_fph[4], in2_fph[5], in2_fph[6],
                        in2_fph[0]+in2_fph[1]+in2_fph[2]+in2_fph[3]+in2_fph[4]+in2_fph[5]+in2_fph[6]); }
              { extern double in2_moe_prep_sec, in2_moe_call_sec;
                extern long long in2_moe_path[8];
                extern double in2_moe_setup_sec, in2_moe_tail_sec;
                extern long in2_moe_calls_ext, in2_moe_calls_all;
                fprintf(stderr, "MOECALLS sliding-site=%ld all-sites=%ld\n", in2_moe_calls_ext, in2_moe_calls_all);
                fprintf(stderr, "MOEBODY setup=%.3f s (%.1f ms/token) | after-setup=%.3f s (%.1f ms/token)\n",
                        in2_moe_setup_sec, in2_moe_setup_sec*1e3/8.0,
                        in2_moe_tail_sec, in2_moe_tail_sec*1e3/8.0);
                fprintf(stderr, "MOEPHASE prep=%.3f s (%.1f ms/token) | moe-call=%.3f s (%.1f ms/token) | "
                        "lanes=%lld/%lld/%lld/%lld/%lld\n",
                        in2_moe_prep_sec, n_gen > 0 ? in2_moe_prep_sec*1e3/n_gen : 0.0,
                        in2_moe_call_sec, n_gen > 0 ? in2_moe_call_sec*1e3/n_gen : 0.0,
                        in2_moe_path[1], in2_moe_path[2], in2_moe_path[3], in2_moe_path[4], in2_moe_path[5]); }
              fprintf(stderr, "VISITSPLIT full-seq=%.3f s | sliding=%.3f s | full-seq visits=%ld (every %dth)\n",
                      in2_full_sec, in2_slide_sec, in2_lay_n / 6, 6);
              fprintf(stderr, "VISITGAP unattributed=%.3f s (%.1f%% of layer-visits, %.3f ms/token)\n",
                      in2_unacc_sec, lay > 0 ? 100.0 * in2_unacc_sec / lay : 0.0,
                      n_gen > 0 ? in2_unacc_sec * 1e3 / n_gen : 0.0); }
            fprintf(stderr, "TOKENSPLIT gu=%.3f act=%.3f down=%.3f accum=%.3f | sum=%.3f (%.1f%% gu, %.1f%% down, %.1f%% act, %.1f%% accum)\n",
                    in2_tk_gu, in2_tk_act, in2_tk_dn, in2_tk_acc, kt,
                    kt > 0 ? 100.0 * in2_tk_gu / kt : 0, kt > 0 ? 100.0 * in2_tk_dn / kt : 0,
                    kt > 0 ? 100.0 * in2_tk_act / kt : 0, kt > 0 ? 100.0 * in2_tk_acc / kt : 0);
        }
        /* Slot order MUST match the FP2(i) call sites in wubu_inkling2_fullseq.c:
         * FP2(0) loads, FP2(1) mix+gates, FP2(2) q, FP2(3) kv+conv, FP2(4) attention, FP2(5) gate+after,
         * FP2(6) mlp+moe+postconv. The previous array was shifted by one and had no name for slot 6, which
         * made slot 6 - the largest span - print as "?" and made every other row name the slot before it. */
        { extern double in2_nt_read_sec; extern long in2_nt_calls, in2_nt_unmapped;
          fprintf(stderr, "NTREAD %.4f s read over %ld in2_matvec_nt calls (%.1f us/call), unmapped=%ld\n",
                  in2_nt_read_sec, in2_nt_calls,
                  in2_nt_calls ? in2_nt_read_sec / in2_nt_calls * 1e6 : 0.0, in2_nt_unmapped);
          in2_nt_read_sec = 0; in2_nt_calls = 0; in2_nt_unmapped = 0; }
        { extern long in2_ent_calls[8]; extern double in2_ent_sec[8];
          extern double in2_nt_read_sec; extern long in2_nt_calls, in2_nt_unmapped;
          fprintf(stderr, "ENTRY nt=%ld quant=%ld float=%ld other=%ld\n",
                  in2_ent_calls[0], in2_ent_calls[1], in2_ent_calls[2], in2_ent_calls[3]);
          if (in2_ent_calls[0] > 0) {
              const double tot = in2_ent_sec[0], rd = in2_nt_read_sec;
              extern double in2_nt_act_sec;
              fprintf(stderr, "ENTRYTIME nt total %.4f s / %ld calls = %.1f us/call | read %.4f (%.1f us) | "
                              "act-quant %.4f (%.1f us) | kernel %.4f (%.1f us) | unmapped=%ld\n",
                      tot, in2_ent_calls[0], tot / in2_ent_calls[0] * 1e6,
                      rd, rd / in2_ent_calls[0] * 1e6,
                      in2_nt_act_sec, in2_nt_act_sec / in2_ent_calls[0] * 1e6,
                      tot - rd - in2_nt_act_sec, (tot - rd - in2_nt_act_sec) / in2_ent_calls[0] * 1e6,
                      in2_nt_unmapped);
              in2_nt_act_sec = 0;
          }
          for (int _e = 0; _e < 8; ++_e) { in2_ent_calls[_e] = 0; in2_ent_sec[_e] = 0; }
          in2_nt_read_sec = 0; in2_nt_calls = 0; in2_nt_unmapped = 0; }
        { extern void in2_cs_report(void); in2_cs_report(); }
        { extern struct in2_shp_rec { int ni, no, ty; double sec, mn, mx; long n; } in2_shp[96];
          extern int in2_shp_n;
          if (in2_shp_n > 0) {
              double tot = 0; for (int i = 0; i < in2_shp_n; ++i) tot += in2_shp[i].sec;
              fprintf(stderr, "SHAPE TABLE (run-wide, %d shapes, %.4f s total)\n", in2_shp_n, tot);
              /* Bytes actually demanded from the weights by every instrumented matvec. If the token is bound by
                 memory this number times token rate is the machine's read bandwidth, and no kernel change can beat
                 it; if it is far below the machine's streaming rate, the wall is elsewhere. */
              { double bytes = 0.0;
                for (int i2 = 0; i2 < in2_shp_n; ++i2) {
                    const int64_t rb = gguf_raw_size(in2_shp[i2].ty, in2_shp[i2].ni);
                    if (rb > 0) bytes += (double) rb * (double) in2_shp[i2].no * (double) in2_shp[i2].n;
                }
                if (n_gen > 0) {
                    const double tps = (t_total > 0) ? (double) n_gen / t_total : 0.0;
                    fprintf(stderr, "WEIGHTBYTES %.1f MB per token (%.2f GB over %d tokens); at %.2f tok/s that is %.1f GB/s of weight reads\n",
                            bytes / (double) n_gen / 1e6, bytes / 1e9, n_gen, tps,
                            (bytes / (double) n_gen) * tps / 1e9);
                }
              }
              unsigned char used[512] = {0};
              for (int k = 0; k < 12 && k < in2_shp_n; ++k) {
                  int best = -1;
                  for (int i2 = 0; i2 < in2_shp_n; ++i2)
                      if (!used[i2] && (best < 0 || in2_shp[i2].sec > in2_shp[best].sec)) best = i2;
                  if (best < 0) break;
                  used[best] = 1;
                  fprintf(stderr, "  ty=%-3d %5d -> %6d : %8.4f s %5ld calls mean %8.1f us [min %7.1f max %8.1f] %5.1f%%\n",
                          in2_shp[best].ty, in2_shp[best].ni, in2_shp[best].no, in2_shp[best].sec, in2_shp[best].n,
                          in2_shp[best].sec / (double) in2_shp[best].n * 1e6,
                          in2_shp[best].mn * 1e6, in2_shp[best].mx * 1e6,
                          tot > 0 ? in2_shp[best].sec / tot * 100 : 0.0);
              }
          }
          in2_shp_n = 0; }
        fprintf(stderr, "PAGEFAULT total=%lu (per token: %.0f)\n", in2_faults(),
                n_gen > 0 ? (double) in2_faults() / (double) n_gen : 0.0);
#if defined(_WIN32)   /* IO counters come from GetProcessIoCounters; not this path on POSIX */
        { in2_io_t io;
          if (in2_io(&io))
              fprintf(stderr, "READIO ops=%llu bytes=%llu (%.1f MB) | writes=%llu (%.1f MB)\n",
                      io.rd_ops, io.rd_bytes, (double) io.rd_bytes / 1048576.0,
                      io.wr_bytes, (double) io.wr_bytes / 1048576.0); }
#endif
        { extern long long in2_moe_path[8];
          const char *nm[6] = {0,"nt_batched_slab","gpu_batch","quant_single","quant_mt_fused","dequant_materialise"};
          fprintf(stderr, "MOEPATH");
          for (int i = 1; i <= 5; ++i) if (in2_moe_path[i]) fprintf(stderr, "  %s=%lld", nm[i], in2_moe_path[i]);
          fprintf(stderr, "\n"); }
        { extern struct in2_cs_rec { char name[28]; int entry, ni, no; double sec; long n; } in2_cs[512];
          extern int in2_cs_n;
          if (in2_cs_n > 0) {
              double tot = 0; for (int i = 0; i < in2_cs_n; ++i) tot += in2_cs[i].sec;
              fprintf(stderr, "CALLSITE CENSUS (%d sites, %.4f s)\n", in2_cs_n, tot);
              static unsigned char used[512];
              memset(used, 0, sizeof(used));
              const int cs_all = getenv("IN2_CS_ALL") != NULL;   /* print every site, not just the top 14 */
              for (int k = 0; k < (cs_all ? in2_cs_n : 14) && k < in2_cs_n; ++k) {
                  int best = -1;
                  for (int i = 0; i < in2_cs_n; ++i)
                      if (!used[i] && (best < 0 || in2_cs[i].sec > in2_cs[best].sec)) best = i;
                  if (best < 0) break;
                  used[best] = 1;
                  fprintf(stderr, "  %-26s %s %5d>%-6d %5ld calls %8.4f s %5.1f%% %8.1f us\n",
                          in2_cs[best].name, in2_cs[best].entry ? "quant" : "nt   ",
                          in2_cs[best].ni, in2_cs[best].no,
                          in2_cs[best].n, in2_cs[best].sec,
                          tot > 0 ? in2_cs[best].sec / tot * 100 : 0.0,
                          in2_cs[best].sec / (double) in2_cs[best].n * 1e6);
              }
          }
          in2_cs_n = 0; }
        const char *pn[8] = {"f_loads","f_mix+gate","f_q","f_kv+conv","f_attn","f_gate+wo","f_mlp+moe","unused"};
        for (int i = 0; i < 8; ++i)
            fprintf(stderr, "PHASE[%d] %-10s %.3f s (%d tokens)\n", i, pn[i], in2_fph[i], n_gen);
        fprintf(stderr, "PHASE kvproj %.3f kvconv %.3f\n", in2_kvproj_sec, in2_kvconv_sec);
    }
#if defined(_WIN32)   /* CUDA DLL stats via LoadLibraryA/GetProcAddress: Windows ABI */
    if (getenv("IN2_F16_STATS")) {
        typedef int (*st_t)(long long*,long long*,long long*,long long*,int*);
        typedef int (*fr_t)(void);
        const char *nm = getenv("IN2_CUDA_DLL");
        HANDLE h = LoadLibraryA(nm && nm[0] ? nm : "wubu_cuda.dll");
        if (h) {
            st_t st = (st_t)(void*)GetProcAddress(h, "wubu_cuda_f16_stats");
            fr_t fr = (fr_t)(void*)GetProcAddress(h, "wubu_cuda_vram_free_mb");
            if (st) { long long ups=0,reuse=0,evict=0,usedmb=0; int slabs=0;
                st(&ups,&reuse,&evict,&usedmb,&slabs);
                fprintf(stderr, "F16STAT ups=%lld reuse=%lld evict=%lld used=%lldMB slabs=%d vram_free=%dMB\n",
                        ups, reuse, evict, usedmb, slabs, fr?fr():-1); }
        }
    }
#endif
    if (getenv("IN2_TIMETY")) {
        extern double in2_ty_sec[256]; extern long in2_ty_calls[256]; extern double in2_ty_macs[256];
        double cp[256]; for (int i = 0; i < 256; ++i) cp[i] = in2_ty_sec[i];
        fprintf(stderr, "TIMETY (last forward), by CPU seconds:\n");
        for (int pass = 0; pass < 10; ++pass) {
            int best = -1; double bs = 0.0005;
            for (int t = 0; t < 256; ++t) if (cp[t] > bs) { bs = cp[t]; best = t; }
            if (best < 0) break;
            fprintf(stderr, "  ty=%-3d %8.3f s  calls=%-8ld macs=%9.1f M\n", best, cp[best], in2_ty_calls[best], in2_ty_macs[best] / 1e6);
            cp[best] = 0;
        }
    }
    /* What the f32 materialisation path actually moved. `to_f32` copies on a cache hit and dequantises on a miss;
     * `borrow` hands out the table's own pointer. Bytes/token from the GGUF say nothing about this traffic, so it has
     * to be counted where it happens (counters live in wubu_inkling2_fwd.c). */
    {
        extern void in2_dump_counters(void);
        in2_dump_counters();
        extern unsigned long long in2_dq_produced, in2_dq_copied, in2_dq_fast_calls, in2_dq_borrow_hit, in2_dq_borrow_miss;
        fprintf(stderr, "DQ    f32 produced %.1f MB, copied %.1f MB, borrow miss %llu hit %llu, to_f32 calls %llu\n",
                (double) in2_dq_produced / 1048576.0, (double) in2_dq_copied / 1048576.0,
                in2_dq_borrow_miss, in2_dq_borrow_hit, in2_dq_fast_calls);
    }
    /* The ids alone do not say whether the output is coherent, which is the whole question a generation run is
     * asking. Decode with the vocab inside the same .gguf, in detok's rules, so a human can judge the result here. */
    {
        wubu_gguf_tokenizer_data_t tk;
        memset(&tk, 0, sizeof tk);
        if (wubu_gguf_tokenizer_extract(path, &tk)) {
            printf("GEN_TEXT: ");
            for (int i = n_prompt; i < n_prompt + n_gen; ++i)
                if (toks[i] >= 0 && toks[i] < tk.n_tokens) emit_piece(tk.tokens[toks[i]]);
            printf("\n");
            printf("FULL_TEXT: ");
            for (int i = 0; i < n_prompt + n_gen; ++i)
                if (toks[i] >= 0 && toks[i] < tk.n_tokens) emit_piece(tk.tokens[toks[i]]);
            printf("\n");
            wubu_gguf_tokenizer_free(&tk);
        } else {
            fprintf(stderr, "tokenizer extract failed; only ids available\n");
        }
    }
    printf("IDS:");
    for (int i = 0; i < n_prompt + n_gen; ++i) printf(" %d", toks[i]);
    printf("\n");
    free(h); free(logits); free(toks); gguf_close(ctx);
    /* Exit WITHOUT running the driver's teardown. NVIDIA 615.71.09/615.78.08 have a documented regression that crashes
     * (SIGSEGV in libnvidia-gpucomp, "NVVM compilation failed") or deadlocks on the [vkbgc] compilation thread while the
     * driver tears itself down at process exit -- measured here at 2/12 SIGSEGV and 3/12 hangs after TIMING had already
     * printed. The work is finished and the OS reclaims everything, so skipping atexit is the honest workaround until the
     * driver is 620.70.06+, where the same forum reports it fixed. Keep the flush: stdout is a pipe here. */
    { extern long g_mv_esc[6]; fprintf(stderr, "[MVESC] relb_span=%ld sink_span=%ld wq=%ld wkv=%ld wrel_disc=%ld sink_disc=%ld\n", g_mv_esc[0], g_mv_esc[1], g_mv_esc[2], g_mv_esc[3], g_mv_esc[4], g_mv_esc[5]); }
    { extern long g_mv_full[6]; fprintf(stderr, "[MVFULL] span_sink=%ld qkv_disc=%ld wrel_disc=%ld sink_disc=%ld gate=%ld wo=%ld\n", g_mv_full[0], g_mv_full[1], g_mv_full[2], g_mv_full[3], g_mv_full[4], g_mv_full[5]); }
    {   /* restore the phase report the _exit() above would otherwise suppress */
        extern void wubu_inkling2_report(void) __attribute__((weak));
        if (wubu_inkling2_report) wubu_inkling2_report();
    }
    fflush(NULL);
    _exit(0);
}
