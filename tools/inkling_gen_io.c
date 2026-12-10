/* inkling_gen_io.c -- inkling_gen's platform measurement + detok + sampling
 * helpers, extracted from tools/inkling_gen.c (2026-12-10 split; main file
 * keeps engine fwd decls + generation loop). POSIX/WIN32 twin paths preserved
 * verbatim. */
#include <stdio.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "inkling_gen_io.h"
#include "wubu_clock.h"

#if !defined(_WIN32)
/* No page-fault counter through this path on POSIX; the engine's own read accounting is the number. */
unsigned long in2_faults(void) { return 0; }
#endif

/* SentencePiece marks a leading space with U+2581, byte-level BPE with U+0120; a byte-fallback token is <0xNN>.
 * Same rules as tools/detok.c so the text a run prints is the text detok would print for the same ids. */
void emit_piece(const char *s)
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
unsigned long long g_ws = 0;   /* extern: inkling_gen_io.h */

#ifdef _WIN32
#include <psapi.h>

/* Real disk traffic for this process. A hard fault on a mapped file is served by a read that the kernel attributes to the
 * process, so ReadTransferCount separates HARD (disk) faults from SOFT (working-set) ones - which PageFaultCount cannot,
 * since it sums both. This is the measurement that decides whether the cold/warm tok/s delta is really paging. */
#if defined(_WIN32)
/* in2_io_t: inkling_gen_io.h */
int in2_io(in2_io_t *o)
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
/* in2_io_t: inkling_gen_io.h */
int in2_io(in2_io_t *o) { (void) o; return 0; }
#endif


/* Page-fault counter. tok/s conflates cache state with everything else, and on Windows the cache cannot be dropped on
 * demand, so the only honest way to test a read-ahead change is to count faults instead of seconds. Declared against
 * kernel32 directly (no windows.h, no psapi link) so this stays a zero-dependency diagnostic. */
#if defined(_WIN32)
unsigned long in2_faults(void)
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


void fault_now(unsigned long long *flt, unsigned long long *rd_bytes, unsigned long long *rd_ops)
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
void fault_now(unsigned long long *flt, unsigned long long *rd_bytes, unsigned long long *rd_ops)
{
    *flt = 0; *rd_bytes = 0; *rd_ops = 0;
}
#endif

/* The clock lives in wubu_clock.h so the runner and the library cannot disagree about what a second
 * is; this name stays because the call sites read better with it. */
double wall_now(void) { return wubu_now_s(); }
double g_t0 = 0.0;   /* extern: inkling_gen_io.h */   /* IN2_SECONDS budget starts at first use */

/* Token selection. Greedy by default (unchanged); IN2_TEMP > 0 turns on sampling with optional top-k. The generator
 * could only ever emit the argmax, which makes a repetition loop indistinguishable from a numerical fault: a small
 * model asked "the capital of Kazakhstan is" answers "Astana" once and then repeats it forever under greedy decoding,
 * and that is the model, not the engine. Sampling is also the only way to judge coherence at all -- greedy output on a
 * weak model is a loop by construction, so a parity gate against a greedy reference cannot see quality. */
static const double *g_pick_w;
int pick_cmp_desc(const void *a, const void *b) {
    const double wa = g_pick_w[*(const int *)a], wb = g_pick_w[*(const int *)b];
    return (wa < wb) - (wa > wb);
}
int wubu_vk_argmax(const float *x, int n, int *out_idx);
int wubu_vk_sampler(const float *x, int n, float mx, float temp, float minp, float *w_out, float *sum_out);
int wubu_vk_topk_sort(const float *w, int n, unsigned *idx_out);
void in2_stinky_die(const char *site, int ty);
static unsigned long long g_rng = 0;
int pick_token(const float *logits, int V)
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
void in2_keep_workers_spinning(char **argv)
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

