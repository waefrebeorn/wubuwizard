/* Structural gate for the composed Qwen4 recurrent layer.
 *
 * The individual kernels are already numerically gated. What this checks is COMPOSITION:
 *   1. IDENTITY  -- zero every block weight: the layer must return the input streams EXACTLY. Exercises the
 *                   hc_mix -> combine -> residual path, which is where a wrong order or a mis-centred injection shows up.
 *   2. DETERMINISM -- two runs from the same state must be bit-identical.
 *   3. CANARY    -- sentinel floats around the scratch buffer must survive (catches overruns in the pointer layout).
 */
#include "wubu_qwen4_layer.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float fr(void) { return (float) ((rand() / (double) RAND_MAX) * 2.0 - 1.0); }
static int fails = 0, total = 0;
static void chk(const char *what, int ok, const char *why)
{
    if (!ok) ++fails;
    ++total;
    printf("%-46s %s%s\n", what, ok ? "PASS" : "FAIL", ok ? "" : why);
}

int main(void)
{
    srand(23);
    wubu_q4_dims_t d = { .n_embd = 8, .hc = 2, .hc_lr = 4,
                         .n_k_head = 2, .d_k = 4, .n_v_head = 4, .d_v = 4,
                         .dt_rank = 4, .d_conv = 3,
                         .n_expert = 8, .n_expert_use = 2, .n_ff_exp = 8, .n_ff_shexp = 8,
                         .rms_eps = 1e-6f, .qscale = 0.5f };
    d.key_dim = d.n_k_head * d.d_k;
    d.conv_dim = 2 * d.key_dim + d.n_v_head * d.d_v;
    const int NE = d.n_embd, HC = d.hc, HC_LR = d.hc_lr, hc_dim = HC * NE;
    const int VD = d.n_v_head * d.d_v, xo = d.conv_dim + VD;

    /* buffers, allocated generously then zeroed */
    float *hcn = calloc(hc_dim, 4), *hcd = calloc((HC_LR + HC) * hc_dim, 4), *hcu = calloc(hc_dim * HC_LR, 4);
    float *fcn = calloc(hc_dim, 4), *fcd = calloc((HC_LR + HC) * hc_dim, 4), *fcu = calloc(hc_dim * HC_LR, 4);
    float *qkv = calloc((size_t) xo * NE, 4), *conv = calloc((size_t) d.d_conv * d.conv_dim, 4);
    float *ba = calloc((size_t) 2 * d.n_v_head * NE, 4), *a = calloc(d.n_v_head, 4), *dtb = calloc(d.n_v_head, 4);
    float *snorm = calloc(d.d_v, 4), *sout = calloc((size_t) NE * VD, 4);
    float *ginp = calloc((size_t) d.n_expert * NE, 4);
    float *ge = calloc((size_t) d.n_expert * d.n_ff_exp * NE, 4), *ue = calloc((size_t) d.n_expert * d.n_ff_exp * NE, 4);
    float *de = calloc((size_t) d.n_expert * NE * d.n_ff_exp, 4);
    float *sgi = calloc(NE, 4), *sg = calloc((size_t) d.n_ff_shexp * NE, 4), *su = calloc((size_t) d.n_ff_shexp * NE, 4);
    float *sd = calloc((size_t) NE * d.n_ff_shexp, 4);
    for (int i = 0; i < hc_dim; ++i) { hcn[i] = 1.0f; fcn[i] = 1.0f; }            /* norms stay identity gamma */
    for (int i = 0; i < d.d_v; ++i) snorm[i] = 1.0f;

    wubu_q4_layer_t L = { .hc_attn_norm = hcn, .hc_attn_down_inject = hcd, .hc_attn_up = hcu,
                          .hc_ffn_norm = fcn, .hc_ffn_down_inject = fcd, .hc_ffn_up = fcu,
                          .attn_qkv_gate = qkv, .ssm_conv1d = conv, .ssm_beta_alpha = ba, .ssm_a = a,
                          .ssm_dt_bias = dtb, .ssm_norm = snorm, .ssm_out = sout,
                          .ffn_gate_inp = ginp, .ffn_gate_exps = ge, .ffn_up_exps = ue, .ffn_down_exps = de,
                          .ffn_gate_inp_shexp = sgi, .ffn_gate_shexp = sg, .ffn_up_shexp = su, .ffn_down_shexp = sd };

    const size_t nsc = wubu_qwen4_scratch_floats(&d), nst = wubu_qwen4_state_floats(&d);
    float *scr = calloc(nsc + 32, 4), *state = calloc(nst, 4);
    for (int c = 0; c < 16; ++c) { scr[nsc + c] = 12345.0f; }

    float *in0 = calloc((size_t) HC * NE, 4), *out = calloc((size_t) HC * NE, 4);
    for (int i = 0; i < HC * NE; ++i) in0[i] = fr();
    memcpy(out, in0, (size_t) HC * NE * 4);

    /* 1. IDENTITY with all block weights zero */
    const int ok1 = wubu_qwen4_layer_moe(&L, &d, out, state, scr);
    int ident = (ok1 == 1);
    for (int i = 0; i < HC * NE && ident; ++i) if (out[i] != in0[i]) ident = 0;
    chk("identity: zero weights => streams unchanged", ident, " (residual plumbing broken)");

    /* 2. CANARY */
    int can = 1;
    for (int c = 0; c < 16; ++c) if (scr[nsc + c] != 12345.0f) can = 0;
    chk("scratch canaries intact", can, " (buffer overrun)");

    /* 3. DETERMINISM with real weights */
    for (size_t i = 0; i < (size_t) xo * NE; ++i) qkv[i] = fr() * 0.1f;
    for (size_t i = 0; i < (size_t) 2 * d.n_v_head * NE; ++i) ba[i] = fr() * 0.1f;
    for (int i = 0; i < d.n_v_head; ++i) { a[i] = -1.0f + 0.2f * fr(); dtb[i] = 0.05f * fr(); }
    for (size_t i = 0; i < (size_t) NE * VD; ++i) sout[i] = fr() * 0.1f;
    for (size_t i = 0; i < (size_t) d.n_expert * NE; ++i) ginp[i] = fr() * 0.1f;
    for (size_t i = 0; i < (size_t) d.n_expert * d.n_ff_exp * NE; ++i) { ge[i] = fr() * 0.1f; ue[i] = fr() * 0.1f; }
    for (size_t i = 0; i < (size_t) d.n_expert * NE * d.n_ff_exp; ++i) de[i] = fr() * 0.1f;
    for (int i = 0; i < NE; ++i) sgi[i] = fr() * 0.1f;
    for (size_t i = 0; i < (size_t) d.n_ff_shexp * NE; ++i) { sg[i] = fr() * 0.1f; su[i] = fr() * 0.1f; }
    for (size_t i = 0; i < (size_t) NE * d.n_ff_shexp; ++i) sd[i] = fr() * 0.1f;
    for (size_t i = 0; i < (size_t) d.d_conv * d.conv_dim; ++i) conv[i] = fr() * 0.1f;
    for (size_t i = 0; i < (size_t) hc_dim; ++i) { hcn[i] = 0.5f + fr() * 0.1f; fcn[i] = 0.5f + fr() * 0.1f; }
    for (size_t i = 0; i < (size_t) (HC_LR + HC) * hc_dim; ++i) { hcd[i] = fr() * 0.05f; fcd[i] = fr() * 0.05f; }
    for (size_t i = 0; i < (size_t) hc_dim * HC_LR; ++i) { hcu[i] = fr() * 0.05f; fcu[i] = fr() * 0.05f; }

    float *o1 = calloc((size_t) HC * NE, 4), *o2 = calloc((size_t) HC * NE, 4);
    float *st1 = calloc(nst, 4), *st2 = calloc(nst, 4);
    memcpy(o1, in0, (size_t) HC * NE * 4); memcpy(o2, in0, (size_t) HC * NE * 4);
    const int ok3 = wubu_qwen4_layer_moe(&L, &d, o1, st1, scr);
    const int ok4 = wubu_qwen4_layer_moe(&L, &d, o2, st2, scr);
    int det = (ok3 == 1 && ok4 == 1 && memcmp(o1, o2, (size_t) HC * NE * 4) == 0 &&
               memcmp(st1, st2, nst * 4) == 0);
    chk("determinism: two runs bit-identical", det, " (stale scratch or uninitialised state)");

    int fin = 1;
    for (int i = 0; i < HC * NE; ++i) if (!isfinite(o1[i])) fin = 0;
    chk("outputs finite", fin, " (nan/inf in the composition)");

    printf("%s (%d/%d checks)\n", fails ? "Q4 LAYER GATE FAILED" : "Q4 LAYER GATE PASSED", fails, total);
    return fails ? 1 : 0;
}
