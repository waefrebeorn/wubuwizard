/* wubu_qwen4_layer.c -- one Qwen4 recurrent layer, composed from the gated kernels.
 *
 * This is composition, not new mathematics. Every numeric step is already gated:
 *   wubu_hc_mix / wubu_hc_combine   hyper-connections          (4/4, 1.7e-07, property-tested)
 *   wubu_gdn_prep                   qkvz split, conv, silu, L2 (4/4, 1.5e-07)
 *   wubu_gdn_step                   delta rule                 (4/4, 1.6e-07 at real shape)
 *   wubu_moe_route                  softmax -> top-8 -> renorm (6/6, weights sum to 1)
 *
 * What this file adds is ORDER and PLUMBING, which is where a composition actually fails: a layer can call every kernel
 * correctly and still be wrong because it normalized after projecting instead of before, or combined the streams in
 * the wrong place. So the gate here is structural, not numeric:
 *
 *   1. IDENTITY -- zero every block weight and the layer output must equal the input streams EXACTLY. This exercises
 *      hc_mix -> combine -> residual plumbing end to end; if streams are added in the wrong place or the injection is
 *      mis-centred, identity breaks.
 *   2. DETERMINISM -- two runs on the same input must be bit-identical. A composition that reads stale scratch passes
 *      a single run and fails this.
 *   3. CANARY -- the caller's buffer is sized by wubu_qwen4_scratch_floats(); canaries on both sides must survive.
 *
 * LAYER ORDER for a recurrent layer (Qwen4 blocks 0,1,2 then 3 is attention, repeating):
 *   streams --hc_mix(attn)--> mixed --attn_qkv_gate--> qkvz
 *           --prep--> q,k,v,z --gdn_step--> y --grouped RMSNorm--> y' --ssm_out--> block_out
 *           --hc_combine(attn inject)--> streams'
 *           --hc_mix(ffn)--> mixed --router+experts--> ffn_out --hc_combine(ffn inject)--> streams''
 *
 * The grouped norm sits AFTER the delta step and BEFORE ssm_out, with ONE gamma of head_v_dim shared across heads --
 * that is what ssm_norm [128] is, not a per-head table.
 */
#include "wubu_qwen4_layer.h"
/* These four were missing: every call below was an implicit declaration, and for the float-returning
 * wubu_moe_shexp_gate that meant the return value was read as an int and converted to float -- the shared
 * expert's sigmoid came back as 1.8e9 on real weights and blew the layer output to 1e8. C11 has no implicit
 * declarations; the tree was compiling with the warning ignored. */
#include "wubu_moe.h"
#include "wubu_q4_ffn.h"
#include "wubu_hc.h"
#include "wubu_gdn.h"
#include "wubu_gdn_prep.h"
#include "wubu_q4_attn.h"

#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>

/* IN2_Q4_DUMP=<dir>: write the stage tensors as f32 so they can be diffed against llama.cpp's dump of the same names.
 * Comparing summary statistics by eye is how a 9% error looks like agreement; an elementwise diff is not ambiguous. */
static void q4_dump(const char *name, const float *v, size_t n)
{
    const char *dir = getenv("IN2_Q4_DUMP");
    if (!dir) return;
    char path[512];
    snprintf(path, sizeof path, "%s/our_%s.f32", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite(v, sizeof(float), n, f);
    fclose(f);
}

/* IN2_Q4_REF_MIX=<dir>: replace the hyper-connection mix output with the reference's own hc_mixed for this layer, so the
 * block downstream can be measured without the mix's error in the way. Debug hook; unset in normal runs. */
static void q4_ref_mix(const char *name, float *v, size_t n, int il)
{
    const char *dir = getenv("IN2_Q4_REF_MIX");
    if (!dir) return;
    const char *ils = getenv("IN2_Q4_REF_IL");
    if (ils) il = atoi(ils);
    char path[512];
    snprintf(path, sizeof path, "%s/%s_L%d_0.f32", dir, name, il);
    FILE *f = fopen(path, "rb");
    if (!f) return;
    size_t got = fread(v, sizeof(float), n, f);
    fclose(f);
    if (got != n) fprintf(stderr, "q4_ref_mix: %s short\n", path);
}

/* IN2_Q4_STAGE: per-stage magnitudes. A layer that is finite and deterministic can still be numerically meaningless, which is
 * exactly what blk.0 produced on the real weights (max|y| 1.4e8). These prints say WHICH stage leaves the sane range. */
static void q4_stage(const char *what, const float *v, size_t n)
{
    if (!getenv("IN2_Q4_STAGE")) return;
    double ss = 0.0; float mx = 0.0f; int nf = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(v[i])) nf++;
        ss += (double)v[i] * v[i];
        if (fabsf(v[i]) > mx) mx = fabsf(v[i]);
    }
    fprintf(stderr, "  stage %-12s n=%-7zu rms=%-12.5f max=%-12.5f nonfinite=%d\n",
            what, n, sqrt(ss / (double)n), mx, nf);
}

/* y = W @ x, W row-major [out][in] -- matches GGUF ne0 = in, ne1 = out */
/* q4_mv is wubu_q4_mv in wubu_q4_ffn.c -- one owner, shared with the parity tool. */
#define q4_mv wubu_q4_mv

static size_t q4_mv_scratch(const wubu_q4_dims_t *d)
{
    const size_t hc_dim = (size_t) d->hc * d->n_embd;
    size_t n = 0;
    n += (size_t) d->n_embd;                                   /* mixed                        */
    n += (size_t) d->hc;                                       /* inject                       */
    n += hc_dim * 2 + (size_t) (d->hc_lr + d->hc) + (size_t) d->hc_lr + hc_dim;  /* hc_mix scratch */
    n += (size_t) d->conv_dim + (size_t) d->n_v_head * d->d_v;  /* qkvz                        */
    n += (size_t) d->key_dim * 2 + (size_t) d->n_v_head * d->d_v * 2;  /* q,k,v,z             */
    n += (size_t) d->n_v_head * 2;                             /* beta, alpha                 */
    n += (size_t) d->n_v_head * d->d_v * 2;                    /* y, yout                     */
    n += (size_t) d->n_embd;                                   /* block_out                   */
    n += (size_t) d->n_embd * 2 + 1;                            /* moe_tmp, shexp_tmp, gate    */
    n += wubu_q4_ffn_scratch(d);                               /* routed + shared FFN         */
    if (d->n_head_attn > 0) {                                  /* attention block, same pool  */
        wubu_q4_attn_t a; memset(&a, 0, sizeof a);
        a.n_embd = d->n_embd; a.n_head = d->n_head_attn; a.n_kv = d->n_kv_attn; a.hd = d->attn_hd;
        n += wubu_q4_attn_scratch(&a);
    }
    n += 64;                                                   /* canary padding              */
    return n;
}

size_t wubu_qwen4_scratch_floats(const wubu_q4_dims_t *d) { return q4_mv_scratch(d); }

size_t wubu_qwen4_state_floats(const wubu_q4_dims_t *d)
{
    /* conv state + delta state, carried across tokens */
    return (size_t) (d->d_conv - 1) * d->conv_dim + (size_t) d->n_v_head * d->d_v * d->d_k;
}

int wubu_qwen4_layer_step(const wubu_q4_layer_t *L, const wubu_q4_dims_t *d, float *streams,
                          int pos, void *kv_cache, float *state, float *scratch)
{
    if (!L || !d || !streams || !state || !scratch) return 0;
    const int NE = d->n_embd, HC = d->hc, HC_LR = d->hc_lr;
    const int hc_dim = HC * NE;

    float *p = scratch;
    float *mixed = p;                       p += NE;
    float *inject = p;                      p += HC;
    float *hcscratch = p;                   p += (size_t) HC * NE * 2 + (HC_LR + HC) + HC_LR + hc_dim;
    float *qkvz = p;                        p += (size_t) d->conv_dim + (size_t) d->n_v_head * d->d_v;
    float *q = p;                           p += d->key_dim;
    float *k = p;                           p += d->key_dim;
    float *v = p;                           p += d->n_v_head * d->d_v;
    float *z = p;                           p += d->n_v_head * d->d_v;
    float *ba_out = p;                      p += 2 * d->n_v_head;   /* beta then alpha, contiguous */
    float *beta = ba_out;
    float *alpha = ba_out + d->n_v_head;
    float *y = p;                           p += d->n_v_head * d->d_v;
    float *yout = p;                        p += d->n_v_head * d->d_v;
    float *block = p;                       p += NE;
    float *moe_tmp = p;                     p += NE;      /* kept for the parity dump */
    float *shexp_tmp = p;                   p += NE;
    float *gate_tmp = p;                    p += 1;
    float *ffnscr = p;                      p += wubu_q4_ffn_scratch(d);

    float *conv_state = state;
    float *delta_state = state + (size_t) (d->d_conv - 1) * d->conv_dim;

    /* ---- attention half: hyper-connection mix -> qkvz -> prep -> delta -> norm -> out ---- */
    if (!wubu_hc_mix(streams, L->hc_attn_norm, L->hc_attn_down_inject, L->hc_attn_up, mixed, inject, hcscratch,
                     NE, HC, HC_LR, d->rms_eps)) return 0;

    q4_stage("hc_mix", mixed, (size_t) NE);
    q4_dump("hc_mixed", mixed, (size_t) NE);
    q4_ref_mix("hc_mixed", mixed, (size_t) NE, 0);   /* layer index is not available here; hook is layer-agnostic */
    /* scratch holds xn first and gate at hc*NE + 2*(hc_lr+hc); dumped so the norm and the gate can be diffed
     * separately instead of only their product. */
    q4_dump("hc_norm", hcscratch, (size_t) HC * NE);
    q4_dump("hc_gate", hcscratch + (size_t) HC * NE + 2 * (size_t) (HC_LR + HC), (size_t) HC * NE);
    if (L->is_attn) {
        /* ---- full attention: same mix above, same combine below, different block in between ---- */
        if (!kv_cache) return 0;
        wubu_q4_attn_t a;
        a.wq = L->attn_q; a.wk = L->attn_k; a.wv = L->attn_v; a.wo = L->attn_o;
        a.gq = L->attn_q_norm; a.gk = L->attn_k_norm;
        a.n_embd = NE; a.n_head = d->n_head_attn; a.n_kv = d->n_kv_attn;
        a.hd = d->attn_hd; a.rope_dim = d->rope_dim; a.rope_base = d->rope_base;
        if (!wubu_q4_attn_forward(&a, mixed, pos, (wubu_q4_attn_cache_t *) kv_cache, block,
                                  p, NULL, NULL, NULL)) return 0;
        q4_stage("attn_out", block, (size_t) NE);
        q4_dump("attn_output", block, (size_t) NE);
        if (!wubu_hc_combine(streams, block, inject, streams, NE, HC)) return 0;
        q4_dump("hc_combine_attn", streams, (size_t) HC * NE);
    } else {
    q4_mv(L->attn_qkv_gate, mixed, d->conv_dim + d->n_v_head * d->d_v, NE, qkvz);
    q4_stage("qkvz", qkvz, (size_t) d->conv_dim + (size_t) d->n_v_head * d->d_v);

    if (!wubu_gdn_prep(qkvz, L->ssm_conv1d, conv_state, q, k, v, z,
                       d->key_dim, d->n_v_head * d->d_v, d->d_conv, d->n_k_head, d->d_k, d->rms_eps)) return 0;

    /* beta/alpha are projected from the MIXED input, not from the convolved qkv -- they come from ssm_beta_alpha,
     * which reads the block input like the router does. */
    q4_stage("q/k/v", v, (size_t) d->n_v_head * d->d_v);
    q4_mv(L->ssm_beta_alpha, mixed, 2 * d->n_v_head, NE, ba_out);
    q4_stage("beta/alpha", ba_out, (size_t) 2 * d->n_v_head);
    q4_dump("qkvz", qkvz, (size_t) d->conv_dim + (size_t) d->n_v_head * d->d_v);
    q4_dump("z", z, (size_t) d->n_v_head * d->d_v);
    q4_dump("beta_alpha", ba_out, (size_t) 2 * d->n_v_head);
    q4_dump("q_pre", q, (size_t) d->key_dim);
    q4_dump("k_pre", k, (size_t) d->key_dim);
    q4_dump("v_pre", v, (size_t) d->n_v_head * d->d_v);

    q4_stage("state_in", delta_state, (size_t) d->n_v_head * d->d_v * d->d_k);
    if (!wubu_gdn_step(q, k, v, z, beta, alpha, L->ssm_a, L->ssm_dt_bias, delta_state, y, yout,
                       d->n_v_head, d->n_k_head, d->d_k, d->d_v,
                       d->qscale * 1.0f / sqrtf((float) d->d_k))) return 0;   /* ggml's gated_delta_net applies 1/sqrt(S_v) */

    q4_dump("y_raw", y, (size_t) d->n_v_head * d->d_v);   /* raw delta output, before the gated norm */
    /* grouped RMS norm over head_v_dim, ONE gamma shared across heads, then ssm_out */
    /* Order matters: llama.cpp's build_norm_gated does RMSNorm(y, ssm_norm) and THEN multiplies by sigmoid(z)
     * ("the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu"). Gating first changes the
     * norm, because rms(y*s) != rms(y). Raw y is what gets normalised; yout is left unused on purpose. */
    for (int h = 0; h < d->n_v_head; ++h) {
        float *yh = y + (size_t) h * d->d_v;
        double ss = 0.0;
        for (int i = 0; i < d->d_v; ++i) ss += (double) yh[i] * yh[i];
        const float inv = 1.0f / sqrtf((float) (ss / (double) d->d_v) + d->rms_eps);
        for (int i = 0; i < d->d_v; ++i) yh[i] = yh[i] * inv * L->ssm_norm[i];
        const float *zg = z + (size_t) h * d->d_v;
        for (int i = 0; i < d->d_v; ++i) yh[i] *= 1.0f / (1.0f + expf(-zg[i]));
    }

    q4_stage("gdn_y", y, (size_t) d->n_v_head * d->d_v);
    q4_dump("final_output", y, (size_t) d->n_v_head * d->d_v);
    q4_mv(L->ssm_out, y, NE, d->n_v_head * d->d_v, block);
    q4_stage("ssm_out", block, (size_t) NE);

    if (!wubu_hc_combine(streams, block, inject, streams, NE, HC)) return 0;
    q4_dump("hc_combine_attn", streams, (size_t) HC * NE);   /* ref calls this the first hc_combine */
    }   /* end linear-attention path */

    /* ---- feed-forward half: mix -> router -> experts (+ shared expert) -> combine ---- */
    if (!wubu_hc_mix(streams, L->hc_ffn_norm, L->hc_ffn_down_inject, L->hc_ffn_up, mixed, inject, hcscratch,
                     NE, HC, HC_LR, d->rms_eps)) return 0;

    q4_stage("attn_comb", streams, (size_t) HC * NE);
    /* ---- routed experts + shared expert: one call into wubu_q4_ffn.c ---- */
    if (!wubu_q4_ffn(d, L, mixed, block, ffnscr, moe_tmp, shexp_tmp, gate_tmp)) return 0;
    q4_dump("ffn_moe_out", moe_tmp, (size_t) NE);
    q4_dump("ffn_shexp_gated", shexp_tmp, (size_t) NE);
    q4_dump("shared_expert_gate_sigmoid", gate_tmp, 1);

    q4_stage("block_all", block, (size_t) NE);
    q4_dump("ffn_out", block, (size_t) NE);
    q4_stage("inject", inject, (size_t) HC_LR);
    if (!wubu_hc_combine(streams, block, inject, streams, NE, HC)) return 0;
    q4_dump("hc_combine", streams, (size_t) HC * NE);   /* the block's output residual */
    q4_stage("final_streams", streams, (size_t) HC * NE);
    return 1;
}

/* The linear-attention entry point: the same layer with no position and no cache. */
int wubu_qwen4_layer_moe(const wubu_q4_layer_t *L, const wubu_q4_dims_t *d,
                         float *streams, float *state, float *scratch)
{
    return wubu_qwen4_layer_step(L, d, streams, 0, NULL, state, scratch);
}
