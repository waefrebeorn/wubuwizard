/* in2_quant.c -- the quantised row kernels' front half, and the per-call arena they bump from.
 *
 * Split leaf 4 of wubu_inkling2_fwd.c, same method as leaves 1-3: bodies move, names stay
 * (declared in in2_fwd_internal.h), 15-token IDS is the gate.
 *
 * What lives here: in2_blk_elems (the one-line "ask gguf_block_elems" wrapper 47 call sites in
 * the forward use -- geometry belongs to gguf_reader.c, this only forwards the answer),
 * in2_rows_q8_nt / in2_rows_q8 (the q8-activation row kernels and their Infinity-panel form),
 * in2_matvec_nt3, in2_gemv_rows, and mv_alloc/mv_release + their thread-local arena.
 *
 * The arena is the one piece of state with a foot in both files: in2_matvec_quant_impl (still
 * in the forward) resets it per call. It now calls in2_mv_reset() instead of writing mv_used
 * directly, so the arena has exactly one owner and the forward never names its counters.
 * mv_alloc/mv_release are called from ~40 sites in the forward; they keep their names.
 *
 * IN2_GPU_MIN_ROWS and the in2_dot_row_fn typedef moved to in2_fwd_internal.h with this leaf:
 * both are part of this cluster's interface, and a duplicated constant is how two files drift.
 */
#define _GNU_SOURCE 1
#include "in2_fwd_internal.h"
#include "wubu_quant_geom.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "wubu_iq_c11.h"          /* wubu_iq_rows / wubu_iq_act_kind */
#include "wubu_iq2q8.h"           /* in2_q8_0_blk */
#include "wubu_gemm_tandem.h"     /* wubu_gemm_tandem_q8_nt */

/* Elements per block for a ggml type, ASKED of the format's owner (gguf_reader.c). A kernel that divides by 256 is right
 * only for the 256-weight formats; anything else needs its own block size and would silently mis-index if it assumed 256. */
int in2_blk_elems(int ty) { const int e = gguf_block_elems(ty); return e > 0 ? e : 0; }

/* A parallel region is not free: llama.cpp measured ~5700 kernel launches per Inkling 2 token on a GPU (PR #33060) and
 * halved decode cost by fusing them, and a CPU fork/join costs the same order as a small launch. This engine runs the
 * same thousands of tiny ops per token, so a row loop of 24 outputs must NOT fork 8 threads -- the join costs more than
 * the work. Measured: the engine delivers 3.6 GMAC/s aggregated over 8 threads while ONE thread of the same kernel does
 * 7.10 GMAC/s, which is what an unconditional fork per op looks like from outside. Threshold is a revolver, not a
 * constant: IN2_GEMV_MIN (MACs) defaults to 65536 and 0 forces always-parallel. */
long in2_gemv_min_macs(void)
{
    static long v = -1;
    if (v < 0) {
        const char *e = getenv("IN2_GEMV_MIN");
        v = e ? atol(e) : 65536L;
        if (v < 0) v = 0;
    }
    return v;
}

/* One owner for "route this tensor through ggml's maddubs row kernel on a q8_K activation". The tree already owns
 * those kernels (wubu_iq_c11.c rows_iq1_s / dot_rows_nt_16 / dot_rows_nt_17 ...), they are already reference-checked
 * (tools/iq1s_ref_check.c), and several call sites in this file already use wubu_iq_rows for types 40 and 42. The
 * expert path did not: it rebuilt every 8-value group from the grid in f32 for 16/17/19, which costs ~5 uops per 8
 * values where the integer form spends ~3 per 32. Measured on one expert row block (n_out=2304, n_in=2304):
 * IQ1_S f32 1704 us/call vs q8 397 us/call, 4.3x. Returns 0 when it did not run, so callers fall through to f32. */
/* Multi-token form of the row kernel above. wubu_iq_rows takes ONE POINTER PER TOKEN (const void **act, float **out),
 * and wubu_iq_c11.c documents the multi-token form as bit-identical per token ("several tokens at once ... same order of
 * floating-point operations"). Every dense call site passes nt = 1 today, so a B-token batch reads each weight row B
 * times -- that is the measured 1.36x at B=4 instead of the ~4x the traffic allows. This wrapper quantises each token row
 * and fills the pointer arrays so one call serves all of them. Not yet called: the call sites need the activation block
 * handed in as nt contiguous rows, which is exactly how h/xn are laid out. */

int in2_rows_q8_nt(int ty, const void *w, int64_t rb, int n_in, int n_out,
                          const float *X, int nt, float *Y)
{
    /* Reachability: IN2_PANEL was measured neutral on a 330-token prefill and IN2_PANEL_WHY printed nothing, so this
     * function may not be on the prefill path at all. Name the calls before theorising about the guard. */
    if (getenv("IN2_NT_WHY")) {
        static int ntc = 0;
        if (ntc < 10) fprintf(stderr, "NTWHY #%d ty=%d nt=%d n_in=%d n_out=%d\n", ntc, ty, nt, n_in, n_out);
        ++ntc;
    }
    if (in2_blk_elems(16) <= 0 || (n_in % in2_blk_elems(16)) != 0 || n_out <= 0 || !w || nt < 1) return 0;
    /* The card form has no per-token pointer arrays, so it takes the whole batch: the 16-token bound below belongs to the CPU
     * form's fixed arrays, and applying it here refused nt=1024 -- which is exactly the size where the card pays. */
    /* The panel: decode 8 weight rows into int8 ONCE, then dot them against every token. This is the dense prefill
     * shape -- all tokens share the same rows -- and it is where "every weight is decoded once per token" (llama.cpp
     * #27402's description of the same defect) costs us the flat 17.3 tok/s. Integer scales make the accumulation
     * exact: the panel probe measures it bit-exact against float64 where the per-group form carries 8.7e-07. Gated
     * until it is measured in the engine. */
    /* Weak: not every target that compiles this file also links the panel object, and a strong extern there turned two
     * clean builds into undefined-reference failures. Absent the module the condition below is simply false and the
     * per-row paths run -- the switch degrades instead of breaking the link. */
    extern int in2_iq2_panel_gemm8(const unsigned char *, size_t, int, const signed char *, int, int,
                                   float *, int) __attribute__((weak));
    if (getenv("IN2_PANEL") && &in2_iq2_panel_gemm8 && ty == 16 && nt >= 8 && n_out >= 8 &&
        (n_out % 8) == 0 && !getenv("IN2_NO_PANEL")) {
        static int panel_calls = 0;
        if (getenv("IN2_PANEL_WHY") && panel_calls < 6)
            fprintf(stderr, "PANEL #%d ty=%d nt=%d n_out=%d n_in=%d\n", panel_calls, ty, nt, n_out, n_in);
        panel_calls++;
        int8_t *aq = (int8_t *) malloc((size_t) nt * (size_t) n_in);
        if (aq) {
            for (int t = 0; t < nt; ++t) {
                const float *src = X + (size_t) t * (size_t) n_in;
                int8_t *dst = aq + (size_t) t * (size_t) n_in;
                for (int i = 0; i < n_in; ++i) {
                    float v = src[i] * 16.0f;
                    dst[i] = (int8_t) (v > 127.f ? 127.f : (v < -127.f ? -127.f : v));
                }
            }

            memset(Y, 0, (size_t) nt * (size_t) n_out * sizeof(float));
            for (int r = 0; r + 8 <= n_out; r += 8)
                in2_iq2_panel_gemm8((const unsigned char *) w + (size_t) r * (size_t) rb, (size_t) rb, n_in,
                                    aq, n_in, nt, Y + r, n_out);
            free(aq);
            return 1;
        }
    }
    if (nt > 16) return 0;
    /* The activation format is the type's, not this function's: wubu_iq_act_kind says 8 takes block_q8_0 while 19/14
     * take block_q8_K. Quantising q8_0 weights against q8_K activations -- which is what this did on its first call
     * site -- reads the activation as if it had 4x the blocks, and the whole run decodes token 0. */
    if (ty == 8) {
        const int ng = n_in / 32;
        in2_q8_0_blk *qb = (in2_q8_0_blk *) malloc(sizeof(in2_q8_0_blk) * (size_t) ng * (size_t) nt);
        const void **ap0 = (const void **) malloc(sizeof(void *) * (size_t) nt);
        float **op0 = (float **) malloc(sizeof(float *) * (size_t) nt);
        if (!qb || !ap0 || !op0) { free(qb); free(ap0); free(op0); return 0; }
        for (int t = 0; t < nt; ++t) {
            in2_q8_0_quantise(X + (size_t) t * n_in, ng, qb + (size_t) t * ng);
            ap0[t] = qb + (size_t) t * ng;
            op0[t] = Y + (size_t) t * n_out;
        }
        /* Block-outer for q8_0: the generic path loops wubu_iq_rows1 per row, so the slab is streamed once per token
         * (tools/moe_grouped_probe: 1.04x for 16 rows). Here each weight block is decoded once and dotted against all
         * nt activation rows, keeping the int8 SIMD inner loop that made the per-row path fast. */
        if (nt > 1 && getenv("IN2_GEMM_Q8_TOKENS")) {
            extern void q8_0_vec_dot_nrc(int, float *, size_t, const void *, size_t, const void *, size_t, int);
            const size_t rbs = (size_t) ng * sizeof(in2_q8_0_blk);
            float s[64];
            for (int r = 0; r < n_out; ++r) {
                q8_0_vec_dot_nrc(n_in, s, 0, (const unsigned char *) w + (size_t) r * (size_t) rb, (size_t) rb,
                                 qb, rbs, nt > 64 ? 64 : nt);
                for (int t = 0; t < nt; ++t) Y[(size_t) t * (size_t) n_out + (size_t) r] = s[t];
            }
            free(qb); free(ap0); free(op0);
            return 1;
        }
        wubu_iq_rows(ty, w, (size_t) rb, n_in, ap0, nt, op0, 0, n_out);
        free(qb); free(ap0); free(op0);
        return 1;
    }
    const int nblk = n_in / in2_blk_elems(16);
    block_q8_K *qa = (block_q8_K *) malloc(sizeof(block_q8_K) * (size_t) nblk * (size_t) nt);
    const void **ap = (const void **) malloc(sizeof(void *) * (size_t) nt);
    float **op = (float **) malloc(sizeof(float *) * (size_t) nt);
    if (!qa || !ap || !op) { free(qa); free(ap); free(op); return 0; }
    for (int t = 0; t < nt; ++t) {
        quantize_row_q8_K(X + (size_t) t * n_in, qa + (size_t) t * nblk, n_in);
        ap[t] = qa + (size_t) t * nblk;
        op[t] = Y + (size_t) t * n_out;
    }
    wubu_iq_rows(ty, w, (size_t) rb, n_in, ap, nt, op, 0, n_out);
    free(qa); free(ap); free(op);
    return 1;
}

int in2_rows_q8(int ty, const void *w, int64_t rb, int n_in, int n_out, const float *X, float *Y)
{
    if (in2_blk_elems(16) <= 0 || (n_in % in2_blk_elems(16)) != 0 || n_out <= 0 || !w) return 0;
    /* Hundreds of output rows make a GEMM, not a GEMV: hand it to the card whole. Measured 0.20 ms against 0.86 ms on eight host
     * threads for the expert gate_up shape, and bit-identical (max|d| 0.0), so the parity gate is the referee and IN2_GPU_GEMM
     * only decides whether we use it. */
    if (ty == 8 && n_out >= IN2_GPU_MIN_ROWS && getenv("IN2_GPU_GEMM")) {
        const double _g0 = in2_now();
        const int _ok = wubu_gemm_tandem_q8_nt(8, w, (size_t) rb, n_in, n_out, X, 1, Y, 1.0, NULL);
        {   static long ng = 0; static double sg = 0;
            if (_ok) { sg += in2_now() - _g0; ++ng;
                if (ng % 128 == 0) fprintf(stderr, "Q8GEMM n=%ld avg=%.3f ms (n_out=%d n_in=%d)\n", ng, sg * 1e3 / (double) ng, n_out, n_in); } }
        if (_ok) return 1;
    }
    const int nblk = n_in / in2_blk_elems(16);
    block_q8_K *qa = (block_q8_K *) malloc(sizeof(block_q8_K) * (size_t) nblk);
    if (!qa) return 0;
    static long q8_calls[64]; static double q8_sec[64];
    const int k = (ty >= 0 && ty < 64) ? ty : 63;
    const double t0q = in2_now();
    quantize_row_q8_K(X, qa, n_in);
    const void *ap[1]; float *op[1];
    ap[0] = qa; op[0] = Y;
    /* wubu_iq_c11.c contains not one omp pragma: every matvec on this path runs on the calling thread, and the profile
     * shows the cost -- 379.7 us for a 2304x2304 IQ1_S call, 53 ms of a 116 ms token across the four types. The leaf
     * already takes an r0/r1 row range, so the rows split cleanly and need no new kernel. Guarded on
     * !omp_in_parallel() so a caller that already parallelised over experts does not get 8x oversubscription. */
    int nth_r = 0;
    if (n_out >= 128 && !omp_in_parallel()) {
        nth_r = wubu_in2_threads();
        if (nth_r < 2) nth_r = 0;
    }
    if (nth_r) {
        const int per = (n_out + nth_r - 1) / nth_r;
        #pragma omp parallel for num_threads(nth_r) schedule(static)
        for (int c = 0; c < nth_r; ++c) {
            const int r0 = c * per;
            const int r1 = (r0 + per < n_out) ? r0 + per : n_out;
            if (r0 < r1) wubu_iq_rows(ty, w, (size_t) rb, n_in, ap, 1, op, r0, r1);
        }
    } else
        wubu_iq_rows(ty, w, (size_t) rb, n_in, ap, 1, op, 0, n_out);
    q8_sec[k] += in2_now() - t0q;
    if (++q8_calls[k] == 128)
        fprintf(stderr, "ROWSQ8 ty=%d %ld calls %.3f s = %.1f us/call (n_out=%d n_in=%d)\n",
                ty, q8_calls[k], q8_sec[k], q8_sec[k] * 1e6 / 128.0, n_out, n_in);
    free(qa);
    return 1;
}

/* Three projections, one region. Decode issues wq/wk/wv as three separate in2_matvec_nt calls of 1024-3072 rows,
 * i.e. a 300-384 KB burst per thread, and this box delivers 14.7 GB/s on a 313 KB burst against 73 GB/s on a 64 MB
 * one (tools/rows_bench.c, tools/membw.c). The kernel is unchanged -- the same wubu_iq_rows(8,...) runs -- the rows
 * are just cut so each thread gets one long contiguous run. Rows are independent, so the split is exact.
 * Returns 1 when it ran, 0 when any tensor is not type 8 / not mapped (caller then uses the per-tensor loop). */
int in2_matvec_nt3(gguf_ctx *ctx, const wubu_in2_tensor_t *ct0, const float *x0, int n0, float *y0,
                                  const wubu_in2_tensor_t *ct1, const float *x1, int n1, float *y1,
                                  const wubu_in2_tensor_t *ct2, const float *x2, int n2, float *y2,
                                  int n_in)
{
    if (omp_in_parallel()) return 0;
    if (n_in <= 0 || (n_in % 32)) return 0;

    wubu_in2_tensor_t *t[3] = { (wubu_in2_tensor_t *) ct0, (wubu_in2_tensor_t *) ct1, (wubu_in2_tensor_t *) ct2 };
    const float *xs[3] = { x0, x1, x2 };
    float *ys[3] = { y0, y1, y2 };
    const int nr[3] = { n0, n1, n2 };
    const unsigned char *src[3];
    in2_q8_0_blk *aq[3];
    const int nab = n_in / 32;
    const size_t rb = (size_t) nab * Q8_0_BLOCK_SIZE;   /* block_q8_0 on the wire: fp16 scale + 32 int8 */

    for (int i = 0; i < 3; ++i) {
        if (!t[i] || !t[i]->info || t[i]->info->ggml_type != 8 || nr[i] <= 0) return 0;
        src[i] = (const unsigned char *) wubu_inkling2_map_ptr(ctx, t[i]);
        if (!src[i]) return 0;
    }
    for (int i = 0; i < 3; ++i) {
        aq[i] = (in2_q8_0_blk *) malloc((size_t) nab * sizeof(in2_q8_0_blk));
        if (!aq[i]) { for (int j = 0; j < i; ++j) free(aq[j]); return 0; }
        in2_q8_0_quantise(xs[i], nab, aq[i]);
    }

    /* Cut the three tensors as one virtual row array into 8 equal runs (3072+1024+1024 = 5120 -> 640 rows each).
     * Proportional per-tensor chunking gave 5/2/2 = 9 pieces and one thread drew two of them, which is a 2x
     * imbalance; cutting the concatenation is exact and needs at most two extra boundary pieces. */
    const long long total = (long long) nr[0] + (long long) nr[1] + (long long) nr[2];
    struct { const unsigned char *w; in2_q8_0_blk *a; float *y; int r0, r1; } jobs[24];
    int nj = 0;
    long long cbase = 0;
    for (int k = 0; k < 8; ++k) {
        const long long a = total * k / 8, b = total * (k + 1) / 8;
        cbase = 0;
        for (int i = 0; i < 3; ++i) {
            const long long s = cbase, e = cbase + nr[i];
            cbase = e;
            const long long lo = a > s ? a : s, hi = b < e ? b : e;
            if (hi <= lo || nj >= 24) continue;
            jobs[nj].w = src[i]; jobs[nj].a = aq[i]; jobs[nj].y = ys[i];
            jobs[nj].r0 = (int) (lo - s); jobs[nj].r1 = (int) (hi - s); ++nj;
        }
    }
    if (nj <= 0) { for (int i = 0; i < 3; ++i) free(aq[i]); return 0; }

    #pragma omp parallel for schedule(static)
    for (int j = 0; j < nj; ++j) {
        const void *ap[1]; float *op[1];
        ap[0] = jobs[j].a; op[0] = jobs[j].y;
        wubu_iq_rows(8, (const void *) jobs[j].w, rb, n_in, ap, 1, op, jobs[j].r0, jobs[j].r1);
    }
    for (int i = 0; i < 3; ++i) free(aq[i]);
    { static int dbg; if (dbg++ == 0 && getenv("IN2_QKV_DBG"))
        fprintf(stderr, "QKV3 ran: rows %d/%d/%d n_in=%d\n", nr[0], nr[1], nr[2], n_in); }
    return 1;
}

void in2_gemv_rows(int nt, int n_in, int n_out, int64_t rb,
                          const uint8_t *src, const float *X, float *Y, in2_dot_row_fn dot, int ty)
{
    if (ty >= 0 && ty < 64) in2_cpu_rows_ty[ty] += (long) n_out * (long) (nt > 0 ? nt : 1);
    struct timespec _g0; clock_gettime(CLOCK_MONOTONIC, &_g0);
    const long macs = (long) n_out * (long) (n_in > 0 ? n_in : 1);
    const int par = !omp_in_parallel() && macs >= in2_gemv_min_macs();
    /* IN2_GEMVW: wall time of the row loop itself, reports every 4000 calls. The q phase has carried an unexplained
     * ~200 us per call between "the kernel computed this" and "the caller waited this long" for three sessions; this
     * is the instrument that separates the row loop from everything the call does around it. */
    const double _gw0 = getenv("IN2_GEMVW") ? in2_now() : 0.0;
    /* Rows outside, tokens inside: each weight row is loaded ONCE and multiplied against every token in the batch.
     * The previous order (tokens outside) re-streamed the whole tensor per token -- for a 4096-token prompt that is
     * 4096 passes over the same bytes, which is why prefill measured 17 tok/s. Loop order only; each (o,t) product is
     * the same dot with the same operand order, so results are bit-identical to the old nest. */
    if (nt > 1) {
        #pragma omp parallel for schedule(static) if(par)
        for (int o = 0; o < n_out; ++o) {
            const uint8_t *w = src + (size_t) o * (size_t) rb;
            for (int i = 0; i < nt; ++i)
                Y[(size_t) i * (size_t) n_out + (size_t) o] = dot(w, X + (size_t) i * (size_t) n_in, n_in);
        }
    } else {
    for (int i = 0; i < nt; ++i) {
        const float *xi = X + (size_t) i * (size_t) n_in;
        float *yi = Y + (size_t) i * (size_t) n_out;
        #pragma omp parallel for schedule(static) if(par)
        for (int o = 0; o < n_out; ++o)
            yi[o] = dot(src + (size_t) o * (size_t) rb, xi, n_in);
    }
    }
    if (getenv("IN2_GEMVW")) {
        static double acc; static long n;
        acc += in2_now() - _gw0; ++n;
        if (n % 4000 == 0) fprintf(stderr, "GEMVW %ld calls %.3f s = %.1f us/call (n_out=%d n_in=%d par=%d)\n",
                                   n, acc, acc * 1e6 / (double) n, n_out, n_in, par);
    }
    if (ty >= 0 && ty < 64) {
        struct timespec _g1; clock_gettime(CLOCK_MONOTONIC, &_g1);
        in2_cpu_sec[ty] += (_g1.tv_sec - _g0.tv_sec) + 1e-9 * (_g1.tv_nsec - _g0.tv_nsec);
        in2_cpu_elems[ty] += (double) macs * (double) (nt > 0 ? nt : 1);
    }
}

/* Per-call scratch for in2_matvec_quant_impl, and why it exists rather than a dozen frees.
 *
 * That function had 29 mallocs and 48 frees across its branches, and every early success return had to remember its
 * own cleanup. valgrind on a THREE-token run says how well that went: 770,188,800 bytes definitely lost in 539 blocks,
 * the two worst records 461 MB in 337 blocks and 238 MB in 140 blocks, both plotting through this function from the MoE
 * OpenMP loop. That is the 270 MB of address space per prefill token, and it is why a 3840-token prefill died at 824 GB
 * while touching 2.6 GB: not retention, not arenas, not glibc -- memory that was still owned and never released.
 *
 * Bumping from one thread-local region that is reset on entry removes the entire class of mistake: there is nothing to
 * remember, and the "free" calls below are kept as mv_release() so the intent stays legible while making it explicit
 * that the arena owns the bytes. Same argument the row_stack comment above already makes for one buffer, applied to all
 * of them at once. */
static _Thread_local unsigned char *mv_buf;
static _Thread_local size_t mv_cap, mv_used;
static int mv_warned;   /* one shout per process if the per-call reset stops rewinding */

void *mv_alloc(size_t n)
{
    n = (n + 63u) & ~(size_t) 63u;
    if (mv_used + n > mv_cap) {
        size_t nc = mv_cap ? mv_cap : (1u << 20);
        while (nc < mv_used + n) nc <<= 1;
        unsigned char *nb = (unsigned char *) realloc(mv_buf, nc);
        if (!nb) return NULL;
        mv_buf = nb; mv_cap = nc;
    }
    void *q = mv_buf + mv_used;
    mv_used += n;
    /* Liveness check, because "gates green" does not mean "the arena resets". The first version of this reset landed
     * inside a debug block, so mv_used never rewound: arithmetic stayed bit-exact (15/15 twice) while VmPeak went
     * 303 GB -> 552 GB at 1088 tokens. A single call here needs a few MB; half a gigabyte means the reset is missing
     * or a caller is looping, and it must say so out loud instead of silently eating the address space. */
    if (mv_used > ((size_t) 512 << 20) && !mv_warned) {
        mv_warned = 1;
        fprintf(stderr, "ARENA WARN: mv_used=%zu MB in one call -- per-call reset is not rewinding\n",
                (size_t) (mv_used >> 20));
    }
    return q;
}

/* The arena owns these bytes; the call sites keep their shape so the cleanup lines still read as what they meant. */
void mv_release(void *q) { (void) q; }

void in2_mv_reset(void) { mv_used = 0; }   /* per-call bump reset, called by in2_matvec_quant_impl in the forward */
