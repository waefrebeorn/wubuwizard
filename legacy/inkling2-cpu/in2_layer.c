/* in2_layer.c -- the SSM-side helpers (mix, shortconv_dynamic, messages, message_gate) and the
 * full layer body (in2_layer_full).
 *
 * Split leaf 11 of wubu_inkling2_fwd.c, same method as leaves 1-10: bodies moved whole, same names,
 * no statics inside to de-static. in2_mix_t/in2_mix_n/in2_mix_blk/in2_gate_sec/in2_gate_n moved with
 * the bodies (in2_dump_counters in the forward reads them through the seam). in2_rows_* counters stay
 * with in2_matvec_quant_rows in the forward.
 */
#define _GNU_SOURCE 1
#include "in2_fwd_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include "wubu_wall.h"
#include "wubu_vk_lane.h"
int wubu_vk_rmsnorm(const float *x, const float *w, int n, float eps, float *out, int rows);

/* Three pieces, timed separately: the bank copy, the per-block RMS norm, and the dots. Two fix attempts (threads,
 * simd) moved the bracket by nothing, so the next step is to find out which of the three owns the 0.5 ms a visit. */
double in2_mix_t[3]; long in2_mix_n, in2_mix_blk;
double in2_gate_sec; long in2_gate_n;

void in2_mix(const float *blocks, int n_blocks, int block_stride, int pos_off,
             const float *partial, const float *queries, int n_q, int d, float eps, float *out)
{
    { extern int g_gap_on; if (g_gap_on > 0) { extern void *g_rn_hist_p[16]; extern long g_rn_hist_n[16]; void *ra = __builtin_return_address(0); int i; for (i = 0; i < 16; ++i) { if (g_rn_hist_p[i] == ra) break; if (!g_rn_hist_p[i]) { g_rn_hist_p[i] = ra; break; } } if (i < 16) g_rn_hist_n[i]++; } }
    const int n = n_blocks + 1;
    const double _mt0 = in2_now();
    float *st = (float *)malloc((size_t)n * d * sizeof(float));
    float *nr = (float *)malloc((size_t)n * d * sizeof(float));
    float *al = (float *)malloc((size_t)n * sizeof(float));
    if (!st || !nr || !al) { free(st); free(nr); free(al); return; }
    for (int i = 0; i < n_blocks; ++i)
        memcpy(st + (size_t)i * d, blocks + (size_t)i * block_stride + pos_off, sizeof(float) * d);
    memcpy(st + (size_t)n_blocks * d, partial, sizeof(float) * d);
    if (!getenv("IN2_NO_GPU_NORM")) { if (!wubu_vk_rmsnorm(st, NULL, d, eps, nr, n)) in2_stinky_die("layer:stream_norms", -1); }
    else for (int i = 0; i < n; ++i) in2_rmsnorm_unweighted(st + (size_t)i * d, d, eps, nr + (size_t)i * d);

    const double _mt1 = in2_now();
    const float inv = 1.0f / sqrtf((float)d);
    for (int qi = 0; qi < n_q; ++qi) {
        const float *q = queries + (size_t)qi * d;
        float mx = -1e30f;
        for (int i = 0; i < n; ++i) {
            double acc = 0.0;
            for (int j = 0; j < d; ++j) acc += (double)q[j] * nr[(size_t)i * d + j];
            al[i] = (float)acc * inv;
            if (al[i] > mx) mx = al[i];
        }
        double sum = 0.0;
        for (int i = 0; i < n; ++i) { al[i] = expf(al[i] - mx); sum += al[i]; }
        for (int i = 0; i < n; ++i) al[i] = (float)(al[i] / sum);
        for (int j = 0; j < d; ++j) {
            double acc = 0.0;
            for (int i = 0; i < n; ++i) acc += (double)al[i] * nr[(size_t)i * d + j];
            out[(size_t)qi * d + j] = (float)acc;
        }
    }
    const double _mt2 = in2_now();
    in2_mix_t[0] += _mt1 - _mt0;   /* malloc + bank memcpy */
    in2_mix_t[1] += _mt2 - _mt1;   /* rmsnorm + dots */
    ++in2_mix_n; in2_mix_blk += n_blocks;
    free(st); free(nr); free(al);
}

/* Dynamic short conv (full-attention k/v only).
 *   taps[c][j] = static[c*k + j] + dyn[h][j]      dynamic per HEAD, static per channel
 *   out = (sum_j taps[c][j] * x[t-j][c] + x[t][c]) / sqrt(2k + 1)
 * The static post-attention/post-mlp convs divide by sqrt(k+1) instead; using the same normaliser for
 * both is a silent 1.34x error. */
int wubu_vk_rmsnorm(const float *x, const float *w, int n, float eps, float *out, int rows);
int wubu_vk_msggate(const float *h, const float *message, const float *down, const float *forget, const float *msgp, int d, int rank, float eps, float *out);
int wubu_vk_mixattn(const float *streams_nr, const float *queries, int n, int nq, int d, float *out);
int wubu_vk_shortconv_dyn(const float *x, int n_tok, int channels, const float *stat, const float *dyn_proj, const float *dyn_input, int hidden, int n_head, int k, float *out);
void in2_shortconv_dynamic(const float *x, int n_tok, int channels, const float *stat,
                           const float *dyn_proj, const float *dyn_input, int hidden,
                           int n_head, int k, float *out)
{
    /* GPU-or-die: CPU body is the IN2_ALLOW_STINKY_CPU oracle escape only. Parity: test_vk_shortconv_dyn. */
    if (!getenv("IN2_NO_GPU_CONV")) {
        if (wubu_vk_shortconv_dyn(x, n_tok, channels, stat, dyn_proj, dyn_input, hidden, n_head, k, out)) return;
        in2_stinky_die("layer:in2_shortconv_dynamic", -1);
    }
    const int hd = channels / n_head;
    const float scale = 1.0f / sqrtf((float)(2 * k + 1));
    float *dw = (float *)malloc((size_t)n_tok * n_head * k * sizeof(float));
    if (!dw) return;
    for (int t = 0; t < n_tok; ++t) {
        /* dyn_proj is (n_head*k, hidden): one tap set per head, shared across that head's channels */
        in2_matvec(dyn_proj, dyn_input + (size_t)t * hidden, hidden, n_head * k,
                   dw + (size_t)t * n_head * k);
    }
    for (int t = 0; t < n_tok; ++t) {
        for (int h = 0; h < n_head; ++h) {
            for (int d = 0; d < hd; ++d) {
                const int c = h * hd + d;
                float acc = 0.0f;
                for (int j = 0; j < k; ++j) {
                    /* tap j has age (k-1-j): the current token is the LAST tap, as in the reference graph */
                    const int src = t - (k - 1 - j);
                    if (src < 0) continue;
                    /* The dynamic taps are ordered the OPPOSITE way to the static ones: dyn index 0 multiplies the
                     * current row, static index k-1 does. Proven on the reference (node_961 - node_950 at ch0 =
                     * dyn[0]*x_t = 3.4170 * -0.5006), so pairing them by the same index is wrong. */
                    const float tap = stat[(size_t)c * k + j] + dw[((size_t)t * n_head + h) * k + (k - 1 - j)];
                    acc += tap * x[(size_t)src * channels + c];
                }
                const float res = x[(size_t)t * channels + c];
                out[(size_t)t * channels + c] = (acc + res) * scale;
            }
        }
    }
    free(dw);   /* this buffer was allocated and never released: 768 B per call, two calls per full-seq layer */
}

/* Messages (reference: node_3491/node_3495). Per TOKEN, four role queries attend over the block-end residuals of
 * the previous pass:
 *     msg[t][role] = sum_s softmax_s( q[role] . rms(src_s[t]) / sqrt(d) ) * rms(src_s[t])
 * The sources are exactly two -- the residuals at the end of each attn_res_block chunk of the core (reference
 * node_2321 = rms(l_out-11), node_3488 = rms(l_out-17) for EVERY core layer of pass 2; pass 3 uses l_out-29 and
 * l_out-35). Not "all previous blocks", and not position 0 of the batch: the softmax is per token, so a single
 * global vector cannot represent it. Scale 1/sqrt(d) is proven by matching the reference softmax to 4 decimals.
 *
 * The four role queries are laid out across two globals of [24, 2304] (12 core layers x 2 rows each); the reference
 * concatenates them into one [12, 4, 2304] tensor. Row->role order, verified against the reference softmax weights:
 *     role 0 (q)   = qres[2*li]     role 1 (k)   = qkv[2*li]
 *     role 2 (v)   = qkv[2*li + 1]  role 3 (mlp) = qres[2*li + 1]
 * out is [token][role][d]. srcs is [source][token][d]. */

/* in2_messages span (IN2_MSG_CB, default on): per-visit stream norms + 4-query mixattn in ONE graph
 * submit (was 2 submits/layer-visit). io_in=[streams(n_src*d)|queries(4*d)], io_out=msgs(4*d).
 * Keyed by (li,n_src); n_tok==1 only (srcs rows then contiguous). Decline -> direct GPU path. */
typedef struct { vk_graph_t *g; int state; int n_src; float *io_in_map, *io_out_map; } msg_span_t;
static msg_span_t g_msg_span[128];

static int in2_msg_span_record(const float *eps_p, int li, int n_src, int d, float eps)
{
    (void) eps_p;
    msg_span_t *S = &g_msg_span[li];
    vk_graph_t *g = wubu_vk_graph_new();
    if (!g) return 0;
    const uint64_t hin = wubu_vk_graph_buf(g, sizeof(float) * (size_t) (n_src + 4) * (size_t) d, 1, &S->io_in_map);
    const uint64_t hnr = wubu_vk_graph_buf(g, sizeof(float) * (size_t) n_src * (size_t) d, 0, NULL);
    const uint64_t hq = wubu_vk_graph_buf(g, sizeof(float) * 4 * (size_t) d, 0, NULL);
    const uint64_t hout = wubu_vk_graph_buf(g, sizeof(float) * 4 * (size_t) d, 1, &S->io_out_map);
    int ok = hin && hnr && hq && hout && S->io_in_map && S->io_out_map;
    if (ok) {
        ok = wubu_vk_graph_begin(g) != 0
          && wubu_vk_graph_rec_copy(g, hin, sizeof(float) * (size_t) n_src * (size_t) d, hq, 0, sizeof(float) * 4u * (size_t) d) != 0
          && (wubu_vk_graph_rec_barrier(g), 1)
          && wubu_vk_graph_rec_rmsnorm(g, hin, 0, 0, 0, hnr, 0, d, n_src, eps, 0) != 0
          && (wubu_vk_graph_rec_barrier(g), 1)
          && wubu_vk_graph_rec_mixattn(g, hnr, 0, hq, 0, hout, 0, n_src, 4, d) != 0
          && wubu_vk_graph_end(g) != 0;
        if (ok) wubu_vk_graph_set_io(g, S->io_in_map, sizeof(float) * (size_t) (n_src + 4) * (size_t) d,
                                     S->io_out_map, sizeof(float) * 4u * (size_t) d);
    }
    if (!ok) { wubu_vk_graph_free(g); S->g = NULL; S->io_in_map = NULL; S->io_out_map = NULL; return 0; }
    S->g = g; S->n_src = n_src;
    return 1;
}

static int in2_msg_span_run(int li, int n_src, int d, float eps, const float *src_row0,
                            const float *q0, const float *q1, const float *q2, const float *q3, float *out)
{
    msg_span_t *S = &g_msg_span[li];
    if (S->state == 0 || (S->state == 1 && S->n_src != n_src)) {
        if (S->g) { wubu_vk_graph_free(S->g); S->g = NULL; }
        S->state = in2_msg_span_record(NULL, li, n_src, d, eps) ? 1 : 2;
    }
    if (S->state != 1 || !S->g || S->n_src != n_src) return 0;
    memcpy(S->io_in_map, src_row0, sizeof(float) * (size_t) n_src * (size_t) d);
    float *qp = S->io_in_map + (size_t) n_src * (size_t) d;
    memcpy(qp, q0, sizeof(float) * (size_t) d);
    memcpy(qp + d, q1, sizeof(float) * (size_t) d);
    memcpy(qp + 2 * (size_t) d, q2, sizeof(float) * (size_t) d);
    memcpy(qp + 3 * (size_t) d, q3, sizeof(float) * (size_t) d);
    if (!wubu_vk_graph_submit_io(S->g, S->io_in_map)) return 0;
    return wubu_vk_graph_poll_io(S->g, out) == 1;
}

void in2_messages(const float *srcs, int n_src, int n_tok,
                  const float *qres, const float *qkv, int li, int d, float eps, float *out)
{
    if (!srcs || n_src <= 0 || !qres || !qkv || !out) return;
    const float *q[4];
    q[0] = qres + (size_t)(2 * li) * d;
    q[1] = qkv  + (size_t)(2 * li) * d;
    q[2] = qkv  + (size_t)(2 * li + 1) * d;
    q[3] = qres + (size_t)(2 * li + 1) * d;

    float *nr = (float *)malloc((size_t)n_src * d * sizeof(float));
    float *al = (float *)malloc((size_t)n_src * sizeof(float));
    if (!nr || !al) { free(nr); free(al); return; }
    /* GPU-or-die (user order): dots+softmax+mix over the normed streams on Vulkan (test_vk_mixattn PASS).
     * Norms above/below are already GPU-or-die. CPU loops below = oracle escape. */
    if (!getenv("IN2_NO_GPU_MSG")) {
        if (!getenv("IN2_NO_MSG_CB") && n_tok == 1 && li >= 0 && li < 128 &&
            in2_msg_span_run(li, n_src, d, eps, srcs, q[0], q[1], q[2], q[3], out))
            { free(nr); free(al); return; }
        float *qb = (float *)malloc(sizeof(float) * 4u * (size_t) d);
        if (!qb) { free(nr); free(al); in2_stinky_die("layer:in2_messages", li); }
        for (int t = 0; t < n_tok; ++t) {
            /* Batched norms: gather this token's source rows, ONE rmsnorm submit for all n_src rows
             * (was n_src submits/token/layer -- the single biggest submit block: ~500/token). */
            for (int sr = 0; sr < n_src; ++sr)
                memcpy(nr + (size_t)sr * d, srcs + ((size_t)sr * n_tok + t) * d, sizeof(float) * (size_t) d);
            if (!wubu_vk_rmsnorm(nr, NULL, d, eps, nr, n_src)) { free(qb); free(nr); free(al); in2_stinky_die("layer:in2_messages(norms)", li); }
            for (int r = 0; r < 4; ++r) memcpy(qb + (size_t)r * d, q[r], sizeof(float) * (size_t) d);
            if (!wubu_vk_mixattn(nr, qb, n_src, 4, d, out + (size_t)t * 4 * d)) { free(qb); free(nr); free(al); in2_stinky_die("layer:in2_messages", li); }
        }
        free(qb); free(nr); free(al);
        return;
    }
    const float inv = 1.0f / sqrtf((float)d);

    for (int t = 0; t < n_tok; ++t) {
        for (int s = 0; s < n_src; ++s)
            in2_rmsnorm_unweighted(srcs + ((size_t)s * n_tok + t) * d, d, eps, nr + (size_t)s * d);
        for (int r = 0; r < 4; ++r) {
            float mx = -1e30f;
            for (int s = 0; s < n_src; ++s) {
                double acc = 0.0;
                for (int j = 0; j < d; ++j) acc += (double)q[r][j] * nr[(size_t)s * d + j];
                al[s] = (float)acc * inv;
                if (al[s] > mx) mx = al[s];
            }
            double sum = 0.0;
            for (int s = 0; s < n_src; ++s) { al[s] = expf(al[s] - mx); sum += al[s]; }
            for (int s = 0; s < n_src; ++s) al[s] = (float)(al[s] / sum);
            for (int j = 0; j < d; ++j) {
                double acc = 0.0;
                for (int s = 0; s < n_src; ++s) acc += (double)al[s] * nr[(size_t)s * d + j];
                out[((size_t)t * 4 + r) * d + j] = (float)acc;
            }
        }
    }
    free(nr); free(al);
}

/* Message gate: out = (1 - tanh(forget(g))) * h + tanh(msg(g)) * message, g = down(cat(rms(h), rms(m))). */
void in2_message_gate(const float *h, const float *message, const float *down, const float *forget,
                      const float *msgp, int d, int rank, float eps, float *out)
{
    if (getenv("IN2_GATE_DUMP")) { static int _said; if (!_said) { _said = 1;
        fprintf(stderr, "GATE_SHAPE d=%d rank=%d down_bytes=%.2f MB\n", d, rank,
                (double)rank * 2 * d * 4 / 1048576.0); } }
    /* GPU-or-die (user order): whole gate (norms+down+tanh mix) via wubu_vk_msggate (test_vk_msggate PASS).
     * The IN2_JOINT_GATE A/B form has no GPU kernel -> dies here too (oracle escape runs CPU body). */
    if (!getenv("IN2_NO_GPU_MSG")) {
        if (getenv("IN2_JOINT_GATE")) in2_stinky_die("layer:in2_message_gate(joint)", -1);
        if (wubu_vk_msggate(h, message, down, forget, msgp, d, rank, eps, out)) return;
        in2_stinky_die("layer:in2_message_gate", -1);
    }
    float *cat = (float *)malloc((size_t)2 * d * sizeof(float));
    float *g = (float *)malloc((size_t)rank * sizeof(float));
    float *rh = (float *)malloc((size_t)d * sizeof(float));
    float *rm = (float *)malloc((size_t)d * sizeof(float));
    if (!cat || !g || !rh || !rm) { free(cat); free(g); free(rh); free(rm); return; }
    const int _gpar = !omp_in_parallel();
    /* Separate unweighted RMS norms of x and m, concatenated as g = [rms(x); rms(m)] - x's columns first.
     * Authority: project-maya src/ik2/ik2_kernels.cuh:194-197, the loop_gates spec:
     *     g = D [rms(x); rms(m)] ;  y = (1 - tanh(F g)) x + tanh(G g) m
     * with the norms taken WITHOUT a weight at eps.
     *
     * An experiment that followed llama.cpp's inkling2.cpp:257-258 instead - one joint rms_norm over the
     * 2d concatenation - was measured and then REVERTED: it moved the single-token top-1 from 14776 to 220
     * (' '), which looked like an improvement, but the reference implementation of this model disagrees
     * with that form. A plausible-looking token is not evidence about which formula the model was trained
     * with. IN2_JOINT_GATE=1 keeps that form reachable for A/B only. */
    if (getenv("IN2_JOINT_GATE")) {
        double ss = 0.0;
        for (int i = 0; i < d; ++i) { ss += (double)h[i] * h[i]; ss += (double)message[i] * message[i]; }
        const float sc = 1.0f / sqrtf((float)(ss / (2.0 * d)) + eps);
        for (int i = 0; i < d; ++i) { cat[i] = h[i] * sc; cat[d + i] = message[i] * sc; }
    } else {
        in2_rmsnorm_unweighted(h, d, eps, rh);
        in2_rmsnorm_unweighted(message, d, eps, rm);
        memcpy(cat, rh, sizeof(float) * d);
        memcpy(cat + d, rm, sizeof(float) * d);
    }
    /* Same kernel, same order per output row: the rank rows are independent, so the range is cut into one slice
     * per thread and each slice calls in2_matvec unchanged. Bit-identical, and it takes the 4608-wide dots off
     * the single thread that was doing them while seven idled. */
    {
        const int _nth = _gpar ? omp_get_max_threads() : 1;
        const int _chunk = (rank + _nth - 1) / _nth;
        #pragma omp parallel for schedule(static) if(_gpar)
        for (int _r0 = 0; _r0 < rank; _r0 += _chunk) {
            const int _r1 = (_r0 + _chunk < rank) ? _r0 + _chunk : rank;
            if (_r1 > _r0) in2_matvec(down + (size_t)_r0 * (size_t)(2 * d), cat, 2 * d, _r1 - _r0, g + _r0);
        }
    }
    /* Two rank-length dot products per output element, and this loop was 84 % of the whole
     * input-preparation block (0.149 s of 0.178 s for eight tokens, 18.6 ms a token) because it accumulated
     * in double and could not be vectorised: 295 K multiply-adds a call at scalar-double speed, twice per
     * layer visit. Float partial sums with an OpenMP reduction let the compiler use SIMD; the values are
     * still passed through tanhf in the same order per element, and the oracle gate decides whether the
     * change is admissible. */
    /* `omp simd` alone left this loop on ONE thread: measured 253.6 us/visit at 8 threads against 242.6 at 4,
     * i.e. the gate block did not scale at all while seven cores idled. Every i is independent (af/am are
     * per-iteration), so distributing i across threads is bit-identical -- the reduction inside each i keeps the
     * same order it always had. */
    #pragma omp parallel for schedule(static) if(_gpar)
    for (int i = 0; i < d; ++i) {
        float af = 0.0f, am = 0.0f;
        const float *fi = forget + (size_t)i * (size_t)rank;
        const float *mi = msgp + (size_t)i * (size_t)rank;
        #pragma omp simd reduction(+:af) reduction(+:am)
        for (int r = 0; r < rank; ++r) { af += fi[r] * g[r]; am += mi[r] * g[r]; }
        out[i] = (1.0f - tanhf(af)) * h[i] + tanhf(am) * message[i];
    }
    free(cat); free(g); free(rh); free(rm);
}

/* Full-attention layer: three depth-mixed states -> three input norms -> tau-scaled q, dynamic k/v
 * convs, attention over every key (the bias still dies outside 0..1023). Tail is identical to the
 * sliding layer: post-attn conv, boundary rule, mlp_input mix, MoE, post-mlp conv. */
int in2_layer_full(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg,
                   int il, float *h, int n_tok, int pos0, const float *blocks, int n_blocks,
                   const float *msgs)
{
    /* Legacy full-layer path: NO production callers (fwd.c declares, model.c dispatches in2_layer_full_seq).
     * Crash unless oracle escape so it can never silently compute on CPU again (same treatment as row_dyn). */
    in2_stinky_die("layer:in2_layer_full(legacy-dead)", il);
    const wubu_in2_layer_t *L = &m->layer[il];
    const int d = cfg->d_model, NH = cfg->n_head, NKV = cfg->n_kv_head, HD = cfg->head_dim;
    const int qdim = NH * HD, kdim = NKV * HD;
    const float eps = cfg->rms_eps;

    /* 1. three depth-mixed states from the 3-query attention_input */
    const float *wq_n = in2_tensor_borrow(ctx, &L->attn_res_q);
    float *state = (float *)calloc((size_t)3 * d, sizeof(float));
    if (!wq_n || !state) { free(state); return WUBU_INKLING2_ERR_IO; }
    /* superseded by in2_layer_full_seq, kept only for single-token reference; block_stride == d here */
    in2_mix(blocks, n_blocks, d, 0, h, wq_n, 3, d, eps, state);   /* rows: q, k, v */

    float *qn = in2_tensor_to_f32(ctx, &L->q_inp_norm, NULL);
    float *kn = in2_tensor_to_f32(ctx, &L->k_inp_norm, NULL);
    float *vn = in2_tensor_to_f32(ctx, &L->v_inp_norm, NULL);
    if (!qn || !kn || !vn) { free(state); free(qn); free(kn); free(vn);
                             return WUBU_INKLING2_ERR_IO; }
    float *xq = (float *)calloc((size_t)d, sizeof(float));
    float *xk = (float *)calloc((size_t)d, sizeof(float));
    float *xv = (float *)calloc((size_t)d, sizeof(float));
    /* blk.11 and blk.17 (full layers inside the loop core) carry all four loop-gate tensors as well as
     * the three input norms, so the messages must gate the three mixed states here too - otherwise those
     * 24 tensors are dead weight, which no converter emits. blk.23 has no gates and passes msgs == NULL. */
    for (int sl = 0; sl < 4 && msgs; ++sl) {
        const float *dw = in2_tensor_borrow(ctx, &L->loop_down[sl]);
        const float *fw = in2_tensor_borrow(ctx, &L->loop_forget[sl]);
        const float *gw = in2_tensor_borrow(ctx, &L->loop_gain[sl]);
        if (dw && fw && gw) {
            float *gated = (float *)calloc((size_t)d, sizeof(float));
            float *dst = (sl == 0) ? state : (sl == 1 ? state + d : (sl == 2 ? state + 2 * d : NULL));
            if (dst) {
                in2_message_gate(dst, msgs + (size_t)sl * d, dw, fw, gw, d, cfg->loop_gate_rank, eps, gated);
                memcpy(dst, gated, sizeof(float) * d);
            } else {
                /* slot 3 gates the mlp input; it is applied after the depth mix, below */
                in2_message_gate(state, msgs + (size_t)sl * d, dw, fw, gw, d, cfg->loop_gate_rank, eps, gated);
                memcpy(h, gated, sizeof(float) * d);
            }
            free(gated);
        }
        
    }
    in2_rmsnorm(state,           qn, d, eps, xq);
    in2_rmsnorm(state + d,       kn, d, eps, xk);
    in2_rmsnorm(state + 2 * d,   vn, d, eps, xv);

    /* 2. q with the scaled clip and the log-position tau (tau == 1 at position 0, so a first-token run
     *    does not exercise it - that has to wait for multi-token runs). */
    float *Wq = in2_tensor_to_f32(ctx, &L->wq, NULL);
    float *qcl = in2_tensor_to_f32(ctx, &L->q_clip, NULL);
    float *q = (float *)calloc((size_t)qdim, sizeof(float));
    if (Wq && q) {
        const int _dzq = (!getenv("IN2_NO_FULL_KERNEL")) ? wubu_vk_bt_defer_begin() : 0;   /* one submission for wq (full-attn layers) */
        if (!getenv("IN2_NO_FULL_KERNEL")) in2_matvec_quant(ctx, &L->wq, 0, xq, qdim, d, q);
        else                          in2_matvec(Wq, xq, d, qdim, q);
        if (_dzq) wubu_vk_bt_defer_collect();
        in2_l2_clip(q, qcl, NH, HD, 22.6274166f);
        const float tau = 1.0f + 0.1f * logf(fmaxf(((float)pos0 + 1.0f) / 8192.0f, 1.0f));
        for (int i = 0; i < qdim; ++i) q[i] *= tau;
    } else { free(state); free(qn); free(kn); free(vn);
             free(xq); free(xk); free(xv); free(Wq); free(qcl); free(q); return WUBU_INKLING2_ERR_IO; }

    /* 3. k and v with the DYNAMIC short conv (static per channel + per-head projected taps) */
    float *Wk = in2_tensor_to_f32(ctx, &L->wk, NULL);
    float *Wv = in2_tensor_to_f32(ctx, &L->wv, NULL);
    float *kc = in2_tensor_to_f32(ctx, &L->k_conv, NULL);
    float *vc = in2_tensor_to_f32(ctx, &L->v_conv, NULL);
    float *kp = in2_tensor_to_f32(ctx, &L->k_conv_proj, NULL);
    float *vp = in2_tensor_to_f32(ctx, &L->v_conv_proj, NULL);
    float *kraw = (float *)calloc((size_t)kdim, sizeof(float));
    float *vraw = (float *)calloc((size_t)kdim, sizeof(float));
    float *kt = (float *)calloc((size_t)kdim, sizeof(float));
    float *vt = (float *)calloc((size_t)kdim, sizeof(float));
    float *k = (float *)calloc((size_t)kdim, sizeof(float));
    float *v = (float *)calloc((size_t)kdim, sizeof(float));
    int rc = WUBU_INKLING2_OK;
    if (!Wk || !Wv || !kc || !vc || !kp || !vp || !kraw || !vraw || !kt || !vt || !k || !v) rc = WUBU_INKLING2_ERR_IO;
    if (rc == WUBU_INKLING2_OK) {
        { const int _dz = (!getenv("IN2_NO_FULL_KERNEL")) ? wubu_vk_bt_defer_begin() : 0;   /* one submission for the wk+wv pair */
          if (!getenv("IN2_NO_FULL_KERNEL")) in2_matvec_quant(ctx, &L->wk, 0, xk, kdim, d, kraw);
        else                          in2_matvec(Wk, xk, d, kdim, kraw);
        if (!getenv("IN2_NO_FULL_KERNEL")) in2_matvec_quant(ctx, &L->wv, 0, xv, kdim, d, vraw);
        else                          in2_matvec(Wv, xv, d, kdim, vraw);
          if (_dz) wubu_vk_bt_defer_collect(); }
        in2_shortconv_dynamic(kraw, 1, kdim, kc, kp, xk, d, NKV, 4, kt);
        in2_shortconv_dynamic(vraw, 1, kdim, vc, vp, xv, d, NKV, 4, vt);
        memcpy(k, kt, sizeof(float) * kdim);
        in2_l2_clip(k, NULL, NKV, HD, 22.6274166f);
        memcpy(v, vt, sizeof(float) * kdim);
        for (int hh = 0; hh < NKV; ++hh) {
            float *row = v + hh * HD;
            in2_rmsnorm_unweighted(row, HD, eps, row);
        }
    }

    /* 4. relative bias + sinks, both conditioned on the q input */
    const float *Wrel = in2_tensor_borrow(ctx, &L->wrel);
    const float *rcl = in2_tensor_borrow(ctx, &L->rel_clip);
    const float *P = in2_tensor_borrow(ctx, &L->rel_bias);
    const float *Wsk = in2_tensor_borrow(ctx, &L->sink);
    /* The relative-projection width is 3*head_dim (the tensor is stored [d, 3*head_dim]), so DREL is
     * 3*HD/NH. The old constant 16 produced NH*16, which equals 3*head_dim ONLY on the real model
     * (24*16 = 384 = 3*128). The authored model stores 48 against 64, so the call read 1024 floats past the
     * end of a 3072-float buffer: garbage, every hidden value non-finite, then the router crash. Deriving the
     * width keeps both models exact instead of one lucky. */
    const int RELW = 3 * HD;
    const int DREL = (NH > 0 && RELW >= NH) ? RELW / NH : 16;
    const int EXT = 1024;
    float *rs = (float *)calloc((size_t)NH * DREL, sizeof(float));
    float *bias = (float *)calloc((size_t)NH * EXT, sizeof(float));
    float *sink = (float *)calloc((size_t)NH, sizeof(float));
    if (Wrel && rcl && P && Wsk && rs && bias && sink) {
        in2_matvec(Wrel, xq, d, NH * DREL, rs);
        in2_l2_clip(rs, rcl, NH, DREL, 8.0f);
        in2_rel_bias_table(rs, P, NH, DREL, EXT, bias);
        in2_matvec(Wsk, xq, d, NH, sink);
    } else rc = WUBU_INKLING2_ERR_IO;

    /* 5. attention over every key (single token here, so one key plus the sink) */
    float *attn_out = (float *)calloc((size_t)qdim, sizeof(float));
    float *logit = (float *)malloc(sizeof(float) * (size_t)n_tok);
    float *alpha = (float *)malloc(sizeof(float) * (size_t)n_tok);
    if (attn_out && logit && alpha && rc == WUBU_INKLING2_OK) {
        for (int hh = 0; hh < NH; ++hh) {
            const int kvh = hh / (NH / NKV);
            int n_key = 0;
            for (int j = 0; j < n_tok; ++j) {
                const int dist = pos0 - (pos0 + j - n_tok + 1);
                (void)dist;
                double acc = 0.0;
                for (int e = 0; e < HD; ++e) acc += (double)q[hh * HD + e] * k[kvh * HD + e];
                logit[n_key] = (float)acc * (1.0f / sqrtf((float)HD)) + bias[hh * EXT + 0];
                ++n_key;
            }
            in2_softmax_sink(logit, n_key, sink[hh], alpha);
            float *o = attn_out + hh * HD;
            for (int j = 0; j < n_key; ++j)
                for (int e = 0; e < HD; ++e) o[e] += alpha[j] * v[kvh * HD + e];
        }
    } else rc = WUBU_INKLING2_ERR_IO;

    /* 6. gated output projection */
    float *Wg = in2_tensor_to_f32(ctx, &L->wgate, NULL);
    float *Wo = in2_tensor_to_f32(ctx, &L->wo, NULL);
    float *gate = (float *)calloc((size_t)qdim, sizeof(float));
    float *ao = (float *)calloc((size_t)d, sizeof(float));
    if (Wg && Wo && gate && ao && rc == WUBU_INKLING2_OK) {
        in2_matvec(Wg, xq, d, qdim, gate);
        for (int i = 0; i < qdim; ++i) gate[i] = attn_out[i] * (1.0f / (1.0f + expf(-gate[i])));
        in2_matvec(Wo, gate, qdim, d, ao);
    } else rc = WUBU_INKLING2_ERR_IO;

    /* 7. same tail as the sliding layer */
    float *pc = in2_tensor_to_f32(ctx, &L->attn_post_conv, NULL);
    float *res = (float *)calloc((size_t)d, sizeof(float));
    if (pc && res && rc == WUBU_INKLING2_OK) {
        in2_shortconv(ao, 1, d, pc, 4, res);
        const int boundary = (cfg->attn_res_block > 0) && (il % cfg->attn_res_block == 0);
        if (!boundary) for (int i = 0; i < d; ++i) res[i] = h[i] + res[i];
    } else rc = WUBU_INKLING2_ERR_IO;

    float *fq = in2_tensor_to_f32(ctx, &L->ffn_res_q, NULL);
    float *mixed = (float *)calloc((size_t)d, sizeof(float));
    float *fn = in2_tensor_to_f32(ctx, &L->ffn_norm, NULL);
    float *moein = (float *)calloc((size_t)d, sizeof(float));
    float *moeout = (float *)calloc((size_t)d, sizeof(float));
    if (fq && mixed && fn && moein && moeout && rc == WUBU_INKLING2_OK) {
        in2_mix(blocks, n_blocks, d, 0, res, fq, 1, d, eps, mixed);
        in2_rmsnorm(mixed, fn, d, eps, moein);
        rc = in2_moe(ctx, m, cfg, il, moein, 1, moeout);
    } else rc = WUBU_INKLING2_ERR_IO;

    float *pm = in2_tensor_to_f32(ctx, &L->ffn_post_conv, NULL);
    float *mo = (float *)calloc((size_t)d, sizeof(float));
    if (pm && mo && rc == WUBU_INKLING2_OK) {
        in2_shortconv(moeout, 1, d, pm, 4, mo);
        for (int i = 0; i < d; ++i) h[i] = res[i] + mo[i];
    } else rc = WUBU_INKLING2_ERR_IO;

    free(state); free(qn); free(kn); free(vn); free(xq); free(xk); free(xv);
    free(Wq); free(qcl); free(q); free(Wk); free(Wv); free(kc); free(vc); free(kp); free(vp);
    free(kraw); free(vraw); free(kt); free(vt); free(k); free(v);
    /* Wrel/Wsk/rcl/P are borrowed views -- not ours to free. */
    free(rs); free(bias); free(sink);
    free(attn_out); free(logit); free(alpha); free(Wg); free(Wo); free(gate); free(ao);
    free(pc); free(res); free(fq); free(mixed); free(fn); free(moein); free(moeout); free(pm); free(mo);
    return rc;
}

/* Whole-tensor dequantise + dq cache + embed live in in2_tensor.c; declared in in2_fwd_internal.h. */


/* Public pass-through so tools/moe_grouped_probe.c can exercise the batched rows primitive exactly as
 * the expert path would call it. One owner for the arithmetic: the probe measures this function, it
 * does not reimplement it. */
int in2_rows_q8_nt_pub(int ty, const void *w, int64_t rb, int n_in, int n_out,
                       const float *X, int nt, float *Y)
{
    return in2_rows_q8_nt(ty, w, rb, n_in, n_out, X, nt, Y);
}
