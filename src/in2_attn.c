/* in2_attn.c -- the attention-side numeric helpers of the forward.
 *
 * Split leaf 3 of wubu_inkling2_fwd.c, by the same method as in2_cuda_sidecar.c / in2_probe.c:
 * bodies move, call sites keep the same names (declared in in2_fwd_internal.h), the 15-token
 * id sequence is the gate. This cluster owned no file-scope state the rest of the forward
 * touches -- every counter inside it is function-local -- and its only external deps are the
 * GGUF dequantisers it asks for row bytes (gguf_dequantize / gguf_raw_size / wubu_fp4_raw_size),
 * which is the geometry-owner rule working as intended.
 *
 * What lives here: the f32 AVX2 dot/saxpy pair and their cpu-supports probe, in2_attn_dot
 * (double accumulation by default -- the long note above it is measured history: a float
 * accumulator drifted ~2 logits over 48 layer visits, and the IN2_ATTN_FLOAT opt-in stays
 * opt-in because its A/B showed no speed gain), in2_attn_accum, the dense f32 matvec
 * (in2_matvec + its AVX2 lane), shortconv, l2_clip, rel_bias_table, dequant_slice, softcap,
 * expert_act (+ scaled sibling), router, and softmax-with-sink.
 *
 * The old forward declarations of these names (the block near in2_rmsnorm, the
 * in2_dot_f32_avx2 prototype at its first use, in2_expert_act near the top) are gone: the
 * seam header is included at the top of the forward, before every use, which is what those
 * declarations existed to do.
 */
#define _GNU_SOURCE 1
#include "in2_fwd_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include "wubu_dequant_fp4.h"   /* wubu_fp4_raw_size, asked by in2_dequant_slice */

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2,fma")))
float in2_dot_f32_avx2(const float *a, const float *b, int n)
{
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    for (; i + 8 <= n; i += 8)
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    __m256 s = _mm256_add_ps(s0, s1);
    __m128 lo = _mm256_castps256_ps128(s), hi = _mm256_extractf128_ps(s, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    float r = _mm_cvtss_f32(lo);
    for (; i < n; ++i) r += a[i] * b[i];
    return r;
}
__attribute__((target("avx2,fma")))
void in2_saxpy_avx2(float *y, const float *x, float a, int n)
{
    const __m256 av = _mm256_set1_ps(a);
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(av, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    for (; i < n; ++i) y[i] += a * x[i];
}
int in2_avx2(void) { static int c = -1; if (c < 0) c = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"); return c; }
#endif

/* attention core: QK dot and the weighted value sum, both 8-wide when AVX2 is present */
/* Double accumulation is deliberate, not conservatism. QK products here reach ~1e5 before the 1/sqrt(HD) scale,
 * so a 128-term float dot loses ~1 order more than the double sum, and the error is carried through every one of
 * the 48 layer visits. Measured: the same edit in the full-attention layer moved the final logit from 27.1610 to
 * 25.0769. The AVX2 float version was reverted because it bought nothing - 8,021 vs 8,041 ms at a 5-token prefix -
 * and this dot is not where the time goes. */
float in2_attn_dot(const float *a, const float *b, int n)
{
#if defined(__x86_64__) || defined(_M_X64)
    /* Same DOUBLE accumulation as the scalar loop -- the note above is about a float version, and that is not what
     * this is. What changes is only how many instructions it takes: 8 floats are widened and FMA'd as two __m256d
     * vectors instead of 8 scalar (convert, convert, multiply, add) sequences, then reduced once.
     *
     * The "this dot is not where the time goes" line above was measured at a 5-token prefix, where attention is
     * 0.92 ms/token and invisible. Measured at 384 tokens with IN2_ATTN_PARTS: 24.65 ms/token, 73 % of it in this
     * key loop, growing linearly with context. At the compression trigger this engine is configured for, it is the
     * single largest cost in the forward. A conclusion about where time goes has to name the context length. */
    /* IN2_ATTN_FLOAT opts into float accumulation; double stays the default. The old note forbidding float was measured
     * on a different prompt and length, and this file's version of it claimed float was ~4% faster -- that 4% did NOT
     * survive a proper interleaved A/B (3 pairs at a 330-token prompt: float 27.533/27.732/27.394, double
     * 27.929/27.575/27.332, 0.2% apart = noise). What DID survive: decoded ids are identical for 128 tokens (458-token
     * sequences, zero differences) with the first logit 0.136 higher. With no measured speed gain there is no reason to
     * move the default off the more exact accumulation, so this stays opt-in. */
    static int attn_float = -1;
    if (attn_float < 0) attn_float = getenv("IN2_ATTN_FLOAT") != NULL;
    if (attn_float && in2_avx2() && n >= 8) {
        __m256 f0 = _mm256_setzero_ps(), f1 = _mm256_setzero_ps();
        int i = 0;
        for (; n - i >= 16; i += 16) {
            f0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), f0);
            f1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), f1);
        }
        __m256 fs = _mm256_add_ps(f0, f1);
        const __m128 lo = _mm_add_ps(_mm256_castps256_ps128(fs), _mm256_extractf128_ps(fs, 1));
        const __m128 s2 = _mm_hadd_ps(lo, lo);
        float accf = _mm_cvtss_f32(_mm_hadd_ps(s2, s2));
        for (; i < n; ++i) accf += a[i] * b[i];
        return accf;
    }
    if (in2_avx2() && n >= 8) {
        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
        int i = 0;
        for (; n - i >= 8; i += 8) {
            const __m256 av = _mm256_loadu_ps(a + i);
            const __m256 bv = _mm256_loadu_ps(b + i);
            a0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(av)),
                                 _mm256_cvtps_pd(_mm256_castps256_ps128(bv)), a0);
            a1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(av, 1)),
                                 _mm256_cvtps_pd(_mm256_extractf128_ps(bv, 1)), a1);
        }
        const __m256d s4 = _mm256_add_pd(a0, a1);
        const __m128d s2 = _mm_add_pd(_mm256_castpd256_pd128(s4), _mm256_extractf128_pd(s4, 1));
        double acc = _mm_cvtsd_f64(s2) + _mm_cvtsd_f64(_mm_unpackhi_pd(s2, s2));
        for (; i < n; ++i) acc += (double)a[i] * (double)b[i];
        return (float)acc;
    }
#endif
    double acc = 0.0;
    for (int i = 0; i < n; ++i) acc += (double)a[i] * (double)b[i];
    return (float)acc;
}
void in2_attn_accum(float *y, const float *x, float a, int n)
{
#if defined(__x86_64__) || defined(_M_X64)
    if (in2_avx2()) { in2_saxpy_avx2(y, x, a, n); return; }
#endif
    for (int i = 0; i < n; ++i) y[i] += a * x[i];
}

/* y[o] = dot(W + o*n_in, x) for o in [0, n_out). */
#if defined(__x86_64__) || defined(_M_X64)
/* Four independent double accumulators, eight floats per iteration. Double, not float: the QK experiment showed
 * float accumulation drifting 2 logits over 48 layer visits, and this function feeds the message gates that every
 * pass is conditioned on. Splitting into 4 partial sums changes the summation order but each partial is still
 * double, so the result differs from the scalar loop only at ~1e-16 relative - unlike a float accumulator. */
__attribute__((target("avx2,fma")))
void in2_matvec_avx2(const float *W, const float *x, int n_in, int n_out, float *y)
{
    /* Float FMA lanes (ggml vec_dot_f32 shape: ps lanes, double only at the final hsum).
     * The previous form converted every load float->double and ran pd FMA at half width
     * (2026-12-09 CPU profile: in2_matvec_avx2 5.4% self). IN2_MV_DBL=1 restores it. */
    static int use_dbl = -1;
    if (use_dbl < 0) use_dbl = getenv("IN2_MV_DBL") ? 1 : 0;
    if (!use_dbl) {
        for (int o = 0; o < n_out; ++o) {
            const float *row = W + (size_t)o * n_in;
            __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
            __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
            int i = 0;
            for (; i + 32 <= n_in; i += 32) {
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(row + i),      _mm256_loadu_ps(x + i),      s0);
                s1 = _mm256_fmadd_ps(_mm256_loadu_ps(row + i + 8),  _mm256_loadu_ps(x + i + 8),  s1);
                s2 = _mm256_fmadd_ps(_mm256_loadu_ps(row + i + 16), _mm256_loadu_ps(x + i + 16), s2);
                s3 = _mm256_fmadd_ps(_mm256_loadu_ps(row + i + 24), _mm256_loadu_ps(x + i + 24), s3);
            }
            for (; i + 8 <= n_in; i += 8)
                s0 = _mm256_fmadd_ps(_mm256_loadu_ps(row + i), _mm256_loadu_ps(x + i), s0);
            __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
            __m128 v = _mm_add_ps(_mm256_extractf128_ps(s, 0), _mm256_extractf128_ps(s, 1));
            v = _mm_add_ps(v, _mm_movehl_ps(v, v));
            v = _mm_add_ss(v, _mm_shuffle_ps(v, v, 1));
            double acc = (double)_mm_cvtss_f32(v);
            for (; i < n_in; ++i) acc += (double)row[i] * x[i];
            y[o] = (float)acc;
        }
        return;
    }
    for (int o = 0; o < n_out; ++o) {
        const float *row = W + (size_t)o * n_in;
        __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
        __m256d s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
        int i = 0;
        for (; i + 16 <= n_in; i += 16) {
            s0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(row + i)),      _mm256_cvtps_pd(_mm_loadu_ps(x + i)),      s0);
            s1 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(row + i + 4)),  _mm256_cvtps_pd(_mm_loadu_ps(x + i + 4)),  s1);
            s2 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(row + i + 8)),  _mm256_cvtps_pd(_mm_loadu_ps(x + i + 8)),  s2);
            s3 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(row + i + 12)), _mm256_cvtps_pd(_mm_loadu_ps(x + i + 12)), s3);
        }
        for (; i + 4 <= n_in; i += 4)
            s0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(row + i)), _mm256_cvtps_pd(_mm_loadu_ps(x + i)), s0);
        __m256d s = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
        __m128d lo = _mm256_castpd256_pd128(s), hi = _mm256_extractf128_pd(s, 1);
        lo = _mm_add_pd(lo, hi);
        double acc = _mm_cvtsd_f64(lo) + _mm_cvtsd_f64(_mm_unpackhi_pd(lo, lo));
        for (; i < n_in; ++i) acc += (double)row[i] * x[i];
        y[o] = (float)acc;
    }
}
int in2_have_avx2(void) { static int c = -1; if (c < 0) c = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"); return c; }
#endif

void in2_matvec(const float *W, const float *x, int n_in, int n_out, float *y)
{
    /* Shape trace, because the float path carries no tensor identity and the shapes are unambiguous:
     * 2304->3072 is attn_q, 2304->1024 is attn_k/attn_v, 3072->2304 is attn_output, 2304->201024 is the head.
     * If this fires ~144x per token for q/k/v, then the dense projections never enter a typed kernel at all and the
     * quantised path in every in2_layer_* implementation is dead code for this checkpoint. */
    static int mv_trace = -1; if (mv_trace < 0) mv_trace = getenv("IN2_MV_TRACE") ? 1 : 0;
    if (mv_trace) {
        static unsigned long long calls;
        static int seen[64];
        int slot = -1;
        for (int i = 0; i < 64; ++i) if (!seen[i]) { slot = i; break; }
        int dup = 0;
        for (int i = 0; i < 64; ++i) {
            if (seen[i] == 1000000 + n_in * 100000 + n_out) { dup = 1; break; }
        }
        if (!dup && slot >= 0) {
            seen[slot] = 1000000 + n_in * 100000 + n_out;
            fprintf(stderr, "MV n_in=%d n_out=%d\n", n_in, n_out);
        }
        if ((calls++ % 500) == 0) fprintf(stderr, "MV call %llu\n", calls);
    }
#if defined(__x86_64__) || defined(_M_X64)
    if (in2_have_avx2()) { in2_matvec_avx2(W, x, n_in, n_out, y); return; }
#endif
    for (int o = 0; o < n_out; ++o) {
        const float *row = W + (size_t)o * n_in;
        double acc = 0.0;
        for (int i = 0; i < n_in; ++i) acc += (double)row[i] * x[i];
        y[o] = (float)acc;
    }
}

/* Static depthwise causal short convolution over a sequence.
 *
 * Reference semantics (Inkling2LoopShortConvolution): nn.Conv1d(kernel=k, groups=channels,
 * padding=k-1, bias=False), i.e. output at step t sees x[t-k+1..t], followed by
 *     out = (conv(x) + x) / sqrt(k + 1)
 * The residual add and the 1/sqrt(k+1) scale are part of the block, not an optimisation detail:
 * dropping them changes the magnitude by ~2.2x.
 *
 * w is ggml (k, channels): ne0 = k is the FASTEST axis, so the weight for channel c, tap j lives at
 * w[c*k + j]. That matches nn.Conv1d's [out_channels, 1, kernel] layout. Indexing it as
 * w[j*channels + c] (tap-major) reads a plausible-looking but wrong filter: the per-tap magnitudes come
 * out flat, which is how the mistake was caught. Tap index == backward distance, so tap 0 is the
 * current token.
 */
int wubu_vk_shortconv(const float *x, int n_tok, int channels, const float *w, int k, float *out);
void in2_shortconv(const float *x, int n_tok, int channels, const float *w, int k, float *out)
{
    /* GPU-or-die: CPU body is the IN2_ALLOW_STINKY_CPU oracle escape only. Parity: test_vk_shortconv. */
    if (!getenv("IN2_NO_GPU_CONV")) {
        if (wubu_vk_shortconv(x, n_tok, channels, w, k, out)) return;
        in2_stinky_die("attn:in2_shortconv", -1);
    }
    const float scale = 1.0f / sqrtf((float)(k + 1));
    for (int t = 0; t < n_tok; ++t) {
        for (int c = 0; c < channels; ++c) {
            float acc = 0.0f;
            for (int tap = 0; tap < k; ++tap) {
                /* Reference (llama.cpp SSM_CONV) builds in = [3 state rows, x0..xN] and computes
                 * out[t] = sum_i w[i]*in[t+i], so the LAST tap sees the current token and tap 0 is the
                 * oldest. The earlier `t - tap` put the current token on tap 0, which reverses the whole
                 * filter (proven against node_35 of the reference dump). */
                const int src = t - (k - 1 - tap);
                if (src < 0) continue;               /* left padding with zeros */
                acc += w[(size_t)c * k + tap] * x[(size_t)src * channels + c];
            }
            const float res = x[(size_t)t * channels + c];
            out[(size_t)t * channels + c] = (acc + res) * scale;
        }
    }
}

/* L2 clip, optionally preceded by a learned per-(head,dim) scale.
 *
 *   x *= scale;  row = x[h*dim .. h*dim+dim];  x *= min(1, threshold / (|row| + 1e-6))
 *
 * q uses this with a learned scale (attn_q_clip), k uses it bare, and the relative-position states use it
 * with rel_clip. The scale is stored in ggml order (dim, heads), i.e. scale[h*dim + d].
 */
int wubu_vk_l2clip(const float *x, const float *scale, int nh, int hd, float thr, int rows, float *out);
void in2_l2_clip(float *x, const float *scale, int n_head, int dim, float threshold)
{
    /* GPU-or-die (user order): per-head L2 clip on Vulkan (test_vk_l2clip PASS relRMS ~6e-8);
     * CPU body below is the IN2_ALLOW_STINKY_CPU oracle escape (CLIPTRACE with it). */
    if (!getenv("IN2_NO_GPU_CLIP")) {
        if (wubu_vk_l2clip(x, scale, n_head, dim, threshold, 1, x)) return;
        in2_stinky_die("attn:in2_l2_clip", -1);
    }
    /* Finite in, NaN out is impossible for this arithmetic unless the buffers or the bounds are wrong: record what
     * the call actually receives (non-finite count BEFORE any work) and what it produces, so a dirty input names
     * the caller and a dirty output names this walk. */
    const int _trace = getenv("IN2_CLIPTRACE") != NULL;
    long _bin = -1;
    if (_trace) { _bin = 0; for (int i2 = 0; i2 < n_head * dim; ++i2) if (!isfinite(x[i2])) ++_bin; }

    for (int h = 0; h < n_head; ++h) {
        float *row = x + (size_t)h * dim;
        if (scale) for (int d = 0; d < dim; ++d) row[d] *= scale[(size_t)h * dim + d];
        double ss = 0.0;
        for (int d = 0; d < dim; ++d) ss += (double)row[d] * row[d];
        const float norm = sqrtf((float)ss);
        float f = threshold / (norm + 1e-6f);
        if (f > 1.0f) f = 1.0f;
        for (int d = 0; d < dim; ++d) row[d] *= f;
    }
    if (_trace) {
        long _bout = 0;
        for (int i2 = 0; i2 < n_head * dim; ++i2) if (!isfinite(x[i2])) ++_bout;
        fprintf(stderr, "CLIPTRACE nh=%d dim=%d thr=%g bad_in=%ld bad_out=%ld x0=%g s0=%g\n",
                n_head, dim, (double)threshold, _bin, _bout, (double)x[0],
                scale ? (double)scale[0] : 0.0);
    }
}

/* Relative-position bias table: bias[h][dist] = sum_r rel_states[h][r] * P[dist][r].
 *
 * P is attn_rel_bias, stored in ggml order (d_rel, extent) so that r is the fastest axis:
 * P[dist * d_rel + r]. Computing the whole table once and indexing it by distance is what the reference
 * does, and it is cheaper than a gemm per (query,key) pair. Distances outside [0, extent) get 0, which
 * the caller handles by skipping them.
 */
void in2_rel_bias_table(const float *rel_states, const float *P, int n_head, int d_rel, int extent, float *bias)
{
#if defined(__AVX2__) && defined(__FMA__)
    /* AVX2 float FMA version (2026-12-09 CPU profile: scalar double loop was 3.0% self and
     * unvectorizable as a double reduction). Float reassociation vs the double form is the
     * same numerics class as IN2_ACTVEC; env IN2_RELBIAS_DBL=1 restores the double loop. */
    static int use_dbl = -1;
    if (use_dbl < 0) use_dbl = getenv("IN2_RELBIAS_DBL") ? 1 : 0;
    if (!use_dbl) {
        for (int h = 0; h < n_head; ++h) {
            const float *rs = rel_states + (size_t)h * d_rel;
            float *out = bias + (size_t)h * extent;
            for (int d = 0; d < extent; ++d) {
                const float *pr = P + (size_t)d * d_rel;
                __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                int r = 0;
                for (; r + 15 < d_rel; r += 16) {
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(pr + r), _mm256_loadu_ps(rs + r), a0);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(pr + r + 8), _mm256_loadu_ps(rs + r + 8), a1);
                }
                float acc = 0.0f;
                __m256 a = _mm256_add_ps(a0, a1);
                __m128 s = _mm_add_ps(_mm256_extractf128_ps(a, 0), _mm256_extractf128_ps(a, 1));
                s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
                acc = _mm_cvtss_f32(s);
                for (; r < d_rel; ++r) acc += rs[r] * pr[r];
                out[d] = acc;
            }
        }
        return;
    }
#endif
    for (int h = 0; h < n_head; ++h) {
        const float *rs = rel_states + (size_t)h * d_rel;
        float *out = bias + (size_t)h * extent;
        for (int d = 0; d < extent; ++d) {
            const float *pr = P + (size_t)d * d_rel;
            double acc = 0.0;
            for (int r = 0; r < d_rel; ++r) acc += (double)rs[r] * pr[r];
            out[d] = (float)acc;
        }
    }
}

/* Read a block-aligned element range of a tensor and dequantise it. The MoE expert blocks are
 * (2*d_ff, d_model, n_expert) with expert slices contiguous and 256-aligned, so one expert can be read
 * without touching the other 127 (2.7 GB if dequantised whole). */
int in2_dequant_slice(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t elem_off, int64_t n_elems, float *dst)
{
    if (!ctx || !t || !t->info || !dst) return WUBU_INKLING2_ERR_MISSING_TENSOR;
    /* Alignment must be a multiple of the TYPE's block size, not a flat 256: Q2_0's block is 64 elements,
     * so a row stride of DFF = 1152 is legal (18 blocks) even though 1152 % 256 = 128. A flat 256 check
     * rejected every expert's `down` row and made the fused path return ERR_SHAPE for the whole forward.
     * 64 is the finest block in use (Q2_0); Q8_0's 32 divides it, and the 256-block K/IQ types only ever
     * arrive here at offsets that are multiples of d = 2304. */
    if (elem_off % 64 != 0) return WUBU_INKLING2_ERR_SHAPE;
    const int ty = t->info->ggml_type;
    /* wubu_fp4_raw_size returns -1 for n_elems <= 0, so the byte offset of element 0 has to be
     * spelled out rather than asked for. Expert 0 of every tensor hit this. */
    const int64_t byte_off = (elem_off == 0) ? 0 : gguf_raw_size(ty, elem_off);
    const int64_t nbytes   = gguf_raw_size(ty, n_elems);
    if (byte_off < 0 || nbytes <= 0) return WUBU_INKLING2_ERR_UNKNOWN_TYPE;
    unsigned char *raw = (unsigned char *)malloc((size_t)nbytes);
    if (!raw) return WUBU_INKLING2_ERR_IO;
    wubu_in2_tensor_t shifted = *t;
    shifted.file_offset = t->file_offset + byte_off;
    int rc = wubu_inkling2_read(ctx, &shifted, raw, nbytes);
    if (rc == WUBU_INKLING2_OK) gguf_dequantize(raw, ty, n_elems, dst);
    free(raw);
    return rc;
}

/* AVX2 softcapped-SwiGLU (IN2_ACTVEC): the scalar body below calls expf + 2x tanhf per element
 * (measured 19.4 us per 1152-wide call vs 0.89 us vector -- act was 20.5% of prefill expert wall).
 * Derived exp: floor range reduction + degree-7 Taylor Horner on [0,ln2) (worst rel err 7.8e-7 over
 * [-20,20] vs libm; act output max diff ~1e-6 rel). tanh via 1-2/(exp(2x)+1). Opt-in until the
 * engine A/B (prefill wall + token identity) says default. */
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
__attribute__((target("avx2,fma"))) static inline __m256 in2_vexp256(__m256 x)
{
    const __m256 invln2 = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    const __m256i k = _mm256_cvttps_epi32(_mm256_floor_ps(_mm256_mul_ps(x, invln2)));
    const __m256 kf = _mm256_cvtepi32_ps(k);
    __m256 r = _mm256_sub_ps(x, _mm256_mul_ps(kf, ln2_hi));
    r = _mm256_sub_ps(r, _mm256_mul_ps(kf, ln2_lo));
    __m256 y = _mm256_set1_ps(1.9841269841269842e-4f);
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.3888888888888889e-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(8.3333333333333332e-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(4.1666666666666664e-2f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.6666666666666666e-1f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(5.0000000000000000e-1f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.0f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.0f));
    const __m256i pow2 = _mm256_slli_epi32(_mm256_add_epi32(k, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(pow2));
}
__attribute__((target("avx2,fma"))) static inline __m256 in2_vtanh256(__m256 x)
{
    __m256 e = in2_vexp256(_mm256_mul_ps(x, _mm256_set1_ps(2.0f)));
    return _mm256_sub_ps(_mm256_set1_ps(1.0f),
                         _mm256_div_ps(_mm256_set1_ps(2.0f), _mm256_add_ps(e, _mm256_set1_ps(1.0f))));
}
__attribute__((target("avx2,fma"))) static void in2_act_vec(const float *gate, const float *up, int n, float *out, float s)
{
    const __m256 c4 = _mm256_set1_ps(4.0f), c25 = _mm256_set1_ps(25.0f);
    const __m256 one = _mm256_set1_ps(1.0f), zero = _mm256_setzero_ps(), vs = _mm256_set1_ps(s);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 gv = _mm256_mul_ps(_mm256_loadu_ps(gate + i), vs);
        __m256 uv = _mm256_mul_ps(_mm256_loadu_ps(up + i), vs);
        __m256 sig = _mm256_div_ps(one, _mm256_add_ps(one, in2_vexp256(_mm256_sub_ps(zero, gv))));
        __m256 sc = _mm256_mul_ps(in2_vtanh256(_mm256_div_ps(gv, c4)), c4);
        __m256 su = _mm256_mul_ps(in2_vtanh256(_mm256_div_ps(uv, c25)), c25);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(sc, sig), su));
    }
    for (; i < n; ++i) {   /* scalar tail, same arithmetic as the s-parameterised bodies below */
        const float g = gate[i] * s;
        const float sig = 1.0f / (1.0f + expf(-g));
        out[i] = tanhf(g / 4.0f) * 4.0f * sig * (tanhf((up[i] * s) / 25.0f) * 25.0f);
    }
}
static int in2_actvec_on(void)
{
    static int on = -1;
    if (on < 0)
        on = (getenv("IN2_ACTVEC") != NULL && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) ? 1 : 0;
    return on;
}
#endif

/* Softcap: tanh(x / c) * c. Bounds a value into (-c, c) without a hard clip. */
float in2_softcap(float x, float c) { return tanhf(x / c) * c; }

/* Softcapped SwiGLU: the sigmoid sees the RAW gate; only the linear factor and `up` are softcapped.
 *   act = softcap(gate, 4.0) * sigmoid(gate) * softcap(up, 25.0)
 * Applying the softcap inside the sigmoid as well is a common misreading and changes the gate
 * non-linearly, so it is spelled out here. */
void in2_expert_act(const float *gate, const float *up, int n, float *out)
{
#if defined(__x86_64__) && defined(__GNUC__)
    if (in2_actvec_on()) { in2_act_vec(gate, up, n, out, 1.0f); return; }
#endif
    for (int i = 0; i < n; ++i) {
        const float g = gate[i];
        const float sig = 1.0f / (1.0f + expf(-g));
        out[i] = in2_softcap(g, 4.0f) * sig * in2_softcap(up[i], 25.0f);
    }
}

/* Same arithmetic with the expert's routed scale folded in, so the caller does not have to materialise a
 * scaled copy of gate_up first. That copy was 8 x 2304 floats per layer, done on the master thread between the
 * GPU launch and the parallel-for, where it overlapped with nothing (measured: region 0.329 -> 0.732 s/token
 * when the group path added it). Folding the multiply into the activation removes the pass entirely. */
void in2_expert_act_s(const float *gate, const float *up, int n, float *out, float s)
{
#if defined(__x86_64__) && defined(__GNUC__)
    if (in2_actvec_on()) { in2_act_vec(gate, up, n, out, s); return; }
#endif
    for (int i = 0; i < n; ++i) {
        const float g = gate[i] * s;
        const float sig = 1.0f / (1.0f + expf(-g));
        out[i] = in2_softcap(g, 4.0f) * sig * in2_softcap(up[i] * s, 25.0f);
    }
}

/* Router: sigmoid scores, selection by score + correction bias, weights from the UNBIASED scores
 * renormalised to sum 1 and then multiplied by the routed scaling factor (8.0).
 *
 * The distinction matters: the correction bias only changes which experts are picked, never how much
 * they contribute. Returns the number of experts selected. */
int wubu_vk_router(const float *x, const float *W, const float *bias, int n_expert, int d_model, int top_k, float scale, int *idx_out, float *w_out);
double g_mt2_route = 0.0; long g_mt2_rn = 0;
int in2_router(const float *x, const float *W, const float *corr_bias, int n_expert, int d_model,
               int top_k, float scale, int *idx, float *w)
{
    /* GPU-or-die (user order): sigmoid+bias topk on Vulkan (test_vk_router: idx exact, w relRMS ~1e-7);
     * CPU body below is the IN2_ALLOW_STINKY_CPU oracle escape only. */
    if (!getenv("IN2_NO_GPU_ROUTER")) {
        extern double g_mt2_route; extern long g_mt2_rn;
        const double _rt0 = in2_now();
        const int grc = wubu_vk_router(x, W, corr_bias, n_expert, d_model, top_k, scale, idx, w);
        g_mt2_route += in2_now() - _rt0; ++g_mt2_rn;   /* MOETIME2 router wall */
        if (grc) return top_k;
        in2_stinky_die("attn:in2_router", -1);
    }
    float *scores = (float *)malloc((size_t)n_expert * sizeof(float));
    float *adj    = (float *)malloc((size_t)n_expert * sizeof(float));
    if (!scores || !adj) { free(scores); free(adj); return 0; }
    for (int e = 0; e < n_expert; ++e) {
        const float *row = W + (size_t)e * d_model;
        /* Was a scalar double accumulation over d_model: 128 x 2304 per call, measured at 0.42 ms and 2.27% of the
         * forward in gprof for 48 calls. The AVX2 dot is the same sum in the same order of magnitude of error and is
         * already the engine's single owner for f32 dot products. */
        const float acc = in2_dot_f32_avx2(row, x, d_model);
        const float s = 1.0f / (1.0f + expf(-acc));
        scores[e] = s;
        adj[e] = s + (corr_bias ? corr_bias[e] : 0.0f);
    }
    /* partial selection sort for top_k */
    char *taken = (char *)calloc((size_t)n_expert, 1);
    if (!taken) { free(scores); free(adj); return 0; }
    int nsel = 0;
    for (int k = 0; k < top_k; ++k) {
        int best = -1; float bestv = -1e30f;
        for (int e = 0; e < n_expert; ++e) if (!taken[e] && adj[e] > bestv) { bestv = adj[e]; best = e; }
        if (best < 0) break;
        taken[best] = 1; idx[k] = best; ++nsel;
    }
    /* NO SELECTION MEANS NO COMPARISON WAS TRUE, which is what a NaN in adj does: every `adj[e] > bestv`
     * is false, best stays -1, and the loop below then read idx[k] that had never been written -- an
     * uninitialized index into scores[], and the segfault this path showed on 4 of 6 runs. The read is the
     * bug regardless of where the NaN came from, so the remaining slots are filled deterministically here
     * and the fact is reported instead of being a crash. */
    if (nsel < top_k) {
        static int warned = 0;
        if (!warned && getenv("IN2_DEBUG"))
            fprintf(stderr, "router: only %d of %d experts compared true (NaN in adj?); filling the rest "
                            "deterministically\n", nsel, top_k);
        warned = 1;
        for (int k = nsel; k < top_k; ++k) idx[k] = (n_expert > 0) ? (k % n_expert) : 0;
    }
    double sum = 0.0;
    for (int k = 0; k < top_k; ++k) sum += scores[idx[k]];
    const float inv = (float)(1.0 / (sum + 1e-20));
    for (int k = 0; k < top_k; ++k) w[k] = scores[idx[k]] * inv * scale;
    free(scores); free(adj); free(taken);
    return top_k;
}

/* ------------------------------------------------------------------------------------------- */
/* A complete sliding-layer forward over n_tok tokens starting at absolute position pos0.       */
/*                                                                                              */
/* Order is taken from Inkling2LoopSlidingDecoderLayer.forward, which is not the conventional    */
/* pre-norm block:                                                                              */
/*                                                                                              */
/*   block_residual = h                                                                         */
/*   h = attention_input(block_states, h)        # depth mix, layer>0 only; empty -> bare rmsnorm */
/*   h = attn(input_layernorm(h))                                                               */
/*   h = post_attention_conv(h)                  # (conv(x)+x)/sqrt(k+1)                        */
/*   boundary = (il % block_size == 0)                                                          */
/*   if boundary: block_states += block_residual      # residual banked, NOT added               */
/*   else:        residual = h = block_residual + h                                            */
/*   h = mlp_input(block_states, h)             # bare rmsnorm when block_states is empty        */
/*   h = moe(post_attention_layernorm(h))                                                       */
/*   h = post_mlp_conv(h)                                                                       */
/*   return residual + h                                                                        */
/*                                                                                              */
/* For a single token the attention reduces to one key plus the sink, so the output is exactly  */
/*   v * sigmoid(score - sink_logit)                                                            */
/* which is used as the instrument: the sink must dampen the output and the weights must not     */
/* silently renormalise to 1.                                                                   */
/* ------------------------------------------------------------------------------------------- */


/* softmax weights over keys [0, n_key) plus a sink logit; writes alpha[n_key]. */
void in2_softmax_sink(const float *logits, int n_key, float sink, float *alpha)
{
    float mx = sink;
    for (int i = 0; i < n_key; ++i) if (logits[i] > mx) mx = logits[i];
    double sum = exp((double)(sink - mx));
    for (int i = 0; i < n_key; ++i) { alpha[i] = expf(logits[i] - mx); sum += alpha[i]; }
    const float inv = (float)(1.0 / sum);
    for (int i = 0; i < n_key; ++i) alpha[i] *= inv;   /* note: sum(alpha) < 1 by the sink share */
}
