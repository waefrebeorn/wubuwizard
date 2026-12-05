/* wubu_hc.c -- Qwen4 hyper-connection pre-mix and combine (4 parallel residual streams).
 *
 * Qwen4's trunk is NOT a single residual stream. `qwen4exp.hyper_connection.count = 4`,
 * `low_rank = 256`, so the residual state is [n_embd][4] and every block reads a mixed view of it and writes back with
 * per-stream weights. The GGUF stores down [8192,256] and inject [8192,4] MERGED as [8192,260] -- 256+4 = 260.
 *
 * PRE-MIX (llama.cpp qwen4exp.cpp build_hc_mix):
 *   xn     = rmsnorm(x over one stream) * gamma[n_embd][hc]      (converter folded gamma to 1+w)
 *   lo|inj = (w_down_inject @ xn) / hc                          first 256 rows lo, last hc rows inject
 *   lo     = silu(lo)
 *   gate   = w_up @ lo                                          [hc_dim][T]
 *   mixed  = mean over hc of ( xn * sigmoid(gate) )              -> the [n_embd] view the block consumes
 *
 * COMBINE (build_hc_combine):
 *   w[s]      = 2 * sigmoid(inject[s])                           centred on 1
 *   out[s]    = residual[s] + block_out * w[s]
 * The 2*sigmoid centring is what makes a zero injection a plain residual add -- if this were sigmoid(inject) the model
 * would halve its residual at every layer and still produce plausible numbers.
 *
 * GATE: `make hc_test` -- pre-mix vs a double reference at Qwen4's real sizes, plus the two properties of the combine
 * that a wrong implementation breaks silently (zero injection == identity add; per-stream scaling).
 */
#include "wubu_hc.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* y = W @ x for a [rows][cols] weight (row-major, cols contiguous) */
static void hc_matvec(const float *W, const float *x, int rows, int cols, float *y)
{
    for (int r = 0; r < rows; ++r) {
        const float *Wr = W + (size_t) r * cols;
        float acc = 0.0f;
        for (int c = 0; c < cols; ++c) acc += Wr[c] * x[c];
        y[r] = acc;
    }
}

int wubu_hc_mix(const float *x, const float *gamma, const float *w_down_inject, const float *w_up,
                float *mixed, float *inject_out, float *scratch,
                int n_embd, int hc, int hc_lr, float eps)
{
    if (!x || !gamma || !w_down_inject || !w_up || !mixed || !scratch) return 0;
    if (n_embd <= 0 || hc <= 0 || hc_lr <= 0) return 0;

    /* 1. per-stream RMS norm, then the [n_embd][hc] gamma. x is [hc][n_embd]; stream s is contiguous. */
    float *xn = scratch;                                  /* hc * n_embd */
    for (int s = 0; s < hc; ++s) {
        const float *xs = x + (size_t) s * n_embd;
        double ss = 0.0;
        for (int i = 0; i < n_embd; ++i) ss += (double) xs[i] * xs[i];
        const float inv = 1.0f / sqrtf((float) (ss / (double) n_embd) + eps);
        for (int i = 0; i < n_embd; ++i) xn[(size_t) s * n_embd + i] = xs[i] * inv * gamma[(size_t) s * n_embd + i];
    }

    /* 2. the merged down+inject matvec, scaled by 1/hc */
    float *lo_inj = scratch + (size_t) hc * n_embd;       /* hc_lr + hc */
    hc_matvec(w_down_inject, xn, hc_lr + hc, hc * n_embd, lo_inj);
    const float invhc = 1.0f / (float) hc;
    for (int r = 0; r < hc_lr + hc; ++r) lo_inj[r] *= invhc;

    /* IN2_HC_DEBUG: locate a non-finite value by stage. A NaN in `mixed` with clean inputs means one intermediate
     * overflowed, and the two candidates (the low-rank projection and the silu) are otherwise indistinguishable. */
    if (getenv("IN2_HC_DEBUG")) {
        int nf = 0; float lo_min = 0, lo_max = 0;
        for (int r = 0; r < hc_lr + hc; ++r) {
            if (!isfinite(lo_inj[r])) nf++;
            if (lo_inj[r] < lo_min) lo_min = lo_inj[r];
            if (lo_inj[r] > lo_max) lo_max = lo_inj[r];
        }
        fprintf(stderr, "[hc] lo_inj nonfinite=%d min=%.3f max=%.3f\n", nf, (double) lo_min, (double) lo_max);
    }

    /* 3. silu on the low-rank part, then the up projection to hc_dim */
    float *lo = scratch + (size_t) hc * n_embd + hc_lr + hc;
    for (int r = 0; r < hc_lr; ++r) {
        const float v = lo_inj[r];
        lo[r] = v / (1.0f + expf(-v));
    }
    const int hc_dim = hc * n_embd;
    float *gate = scratch + (size_t) hc * n_embd + hc_lr + hc + hc_lr;   /* hc_dim */
    hc_matvec(w_up, lo, hc_dim, hc_lr, gate);
    if (getenv("IN2_HC_DEBUG")) {
        int nf = 0; float g_min = 0, g_max = 0;
        for (int i = 0; i < hc_dim; ++i) {
            if (!isfinite(gate[i])) nf++;
            if (gate[i] < g_min) g_min = gate[i];
            if (gate[i] > g_max) g_max = gate[i];
        }
        fprintf(stderr, "[hc] gate nonfinite=%d min=%.3f max=%.3f\n", nf, (double) g_min, (double) g_max);
    }

    /* 4. gate each stream, then collapse by the mean */
    for (int i = 0; i < n_embd; ++i) mixed[i] = 0.0f;
    for (int s = 0; s < hc; ++s) {
        for (int i = 0; i < n_embd; ++i) {
            const float g = 1.0f / (1.0f + expf(-gate[(size_t) s * n_embd + i]));
            mixed[i] += xn[(size_t) s * n_embd + i] * g;
        }
    }
    for (int i = 0; i < n_embd; ++i) mixed[i] *= invhc;

    /* 5. the injection weights, unscaled by the gate */
    if (inject_out) memcpy(inject_out, lo_inj + hc_lr, (size_t) hc * sizeof(float));
    return 1;
}

int wubu_hc_mix_ref(const float *x, const float *gamma, const float *w_down_inject, const float *w_up,
                    float *mixed, float *inject_out, float *scratch,
                    int n_embd, int hc, int hc_lr, float eps)
{
    const int hc_dim = hc * n_embd;
    /* The ref keeps DOUBLE intermediates. Casting the caller's scratch (documented in FLOATS) to double* asks for
     * twice the bytes and silently writes past the end -- ASAN: heap-buffer-overflow, WRITE of size 8, wubu_hc.c:131.
     * Every caller that sized by the header contract (q4_model, tools/hc_null_probe.c) was corrupting memory. The
     * oracle now owns its own buffer, so the documented contract is true for both implementations. */
    const size_t ndbl = (size_t) 2 * hc_dim + 2 * hc_lr + hc;
    double *own = (double *) malloc(ndbl * sizeof(double));
    if (!own) return 0;
    double *xn = own;
    for (int s = 0; s < hc; ++s) {
        const float *xs = x + (size_t) s * n_embd;
        double ss = 0.0;
        for (int i = 0; i < n_embd; ++i) ss += (double) xs[i] * (double) xs[i];
        const double inv = 1.0 / sqrt(ss / (double) n_embd + (double) eps);
        /* gamma is [hc][n_embd], NOT [n_embd][hc]: a GGUF {n_embd, hc} tensor has ne0 = n_embd contiguous, i.e.
         * one stream's gammas are contiguous. The old gamma[i*hc+s] read the interleaved layout the header's
         * "[n_embd][hc]" notation implied, which disagreed with wubu_hc_mix (:55) by 62% relative -- and mix is the
         * implementation the trunk actually runs (it produces the logits of record), so the REFERENCE was wrong. */
        for (int i = 0; i < n_embd; ++i) xn[(size_t) s * n_embd + i] = (double) xs[i] * inv * (double) gamma[(size_t) s * n_embd + i];
    }
    double *lo_inj = own + (size_t) hc * n_embd;
    for (int r = 0; r < hc_lr + hc; ++r) {
        const float *Wr = w_down_inject + (size_t) r * hc * n_embd;
        double acc = 0.0;
        for (int c = 0; c < hc * n_embd; ++c) acc += (double) Wr[c] * xn[c];
        lo_inj[r] = acc / (double) hc;
    }
    double *lo = own + (size_t) hc * n_embd + hc_lr + hc;
    for (int r = 0; r < hc_lr; ++r) lo[r] = lo_inj[r] / (1.0 + exp(-lo_inj[r]));
    double *gate = own + (size_t) hc * n_embd + hc_lr + hc + hc_lr;
    for (int r = 0; r < hc_dim; ++r) {
        const float *Wr = w_up + (size_t) r * hc_lr;
        double acc = 0.0;
        for (int c = 0; c < hc_lr; ++c) acc += (double) Wr[c] * lo[c];
        gate[r] = acc;
    }
    for (int i = 0; i < n_embd; ++i) {
        double acc = 0.0;
        for (int s = 0; s < hc; ++s) {
            const double g = 1.0 / (1.0 + exp(-gate[(size_t) s * n_embd + i]));
            acc += xn[(size_t) s * n_embd + i] * g;
        }
        mixed[i] = (float) (acc / (double) hc);
    }
    if (inject_out) for (int s = 0; s < hc; ++s) inject_out[s] = (float) lo_inj[hc_lr + s];
    free(own);
    return 1;
}

/* COMBINE: out[s] = residual[s] + block_out * (2 * sigmoid(inject[s])) */
int wubu_hc_combine(const float *residual, const float *block_out, const float *inject, float *out,
                    int n_embd, int hc)
{
    if (!residual || !block_out || !inject || !out) return 0;
    for (int s = 0; s < hc; ++s) {
        const float w = 2.0f / (1.0f + expf(-inject[s]));
        for (int i = 0; i < n_embd; ++i)
            out[(size_t) s * n_embd + i] = residual[(size_t) s * n_embd + i] + block_out[i] * w;
    }
    return 1;
}
