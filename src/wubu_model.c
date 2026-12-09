#include "wubu_gguf_names.h"
#include "wubu_model.h"
#include "wubu_alloc.h"
#include "gguf_reader.h"
#include "wubu_model_arch.h"
#include "wubu_dense_ffn.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <ctype.h>
#include "wubu_portable_simd.h"  // _mm_prefetch for expert prefetch
#include "wubu_hc.h"
#include "wubu_kv_nvfp4.h"             // hyper-connection mix/combine (qwen4exp)

/* Load one HC tensor (gguf role) as an F32 flat buffer of exactly
 * expect_elems elements. Returns 0 on success, -1 on any mismatch. */
static int wubu_model_load_hc_role(gguf_ctx *ctx, int layer_idx, int role,
                                   float **dst, int64_t expect_elems,
                                   const char *what) {
    gguf_tensor_info *t = wubu_gguf_find(ctx, layer_idx, role);
    if (!t) {
        fprintf(stderr, "HC load: missing %s at layer %d\n", what, layer_idx);
        return -1;
    }
    int64_t n = 1;
    for (int d = 0; d < t->n_dims; d++) n *= t->dims[d];
    if (n != expect_elems) {
        fprintf(stderr, "HC load: %s layer %d has %lld elems, want %lld\n",
                what, layer_idx, (long long)n, (long long)expect_elems);
        return -1;
    }
    *dst = (float *)malloc((size_t)expect_elems * sizeof(float));
    if (!*dst) return -1;
    if (!gguf_read_tensor_f32(ctx, t, *dst, expect_elems)) {
        free(*dst);
        *dst = NULL;
        return -1;
    }
    return 0;
}

// Global tensor naming convention (set during model init)
extern int g_tensor_naming;  // defined in wubu_ssm.c, 0=blk.Qwen 1=model.layers.Gemma 2=pure-GQA

// ========== GGUF Tensor Names ==========

static const char *tensor_name_attn_norm(int layer) {
    static char buf[64];
    snprintf(buf, sizeof(buf), "blk.%d.attn_norm.weight", layer);
    return buf;
}

static const char *tensor_name_post_attn_norm(int layer) {
    static char buf[64];
    snprintf(buf, sizeof(buf), "blk.%d.post_attention_norm.weight", layer);
    return buf;
}

// ========== Init ==========

bool wubu_model_init(wubu_model_t *model, const char *gguf_path) {
    memset(model, 0, sizeof(*model));
    model->tied_output = false;

    // Open GGUF
    gguf_ctx *ctx = gguf_open(gguf_path);
    if (!ctx) { fprintf(stderr, "Failed to open %s\n", gguf_path); return false; }
    
    /* Architecture registry first (WuBuOS manifest pattern): the GGUF's
     * general.architecture key selects the kernel family and tensor layout.
     * Tensor-name probing remains only a fallback for sparse metadata. */
    wubu_arch_spec_t arch;
    wubu_arch_probe(ctx, &arch);
    fprintf(stderr, "[wubu] model: %s family=%s layout=%s supported=%s\n",
            arch.arch_name, wubu_family_name(arch.family),
            wubu_layout_name(arch.layout), arch.supported ? "yes" : "generic");

    int max_layer = 0;
    for (int i = 0; i < (int)ctx->n_tensors; i++) {
        const char *name = ctx->tensors[i].name;
        if (strncmp(name, "blk.", 4) == 0) {
            int layer = atoi(name + 4);
            if (layer > max_layer) max_layer = layer;
        }
    }
    if (arch.n_layers > 0) model->n_layers = arch.n_layers;
    else if (max_layer > 0) model->n_layers = max_layer + 1;
    else model->n_layers = 1;

    /* tensor_naming: 0 = blk.N hybrid SSM, 1 = model.layers.N,
     * 2 = blk.N pure transformer/GQA. */
    int has_ssm = gguf_find_tensor(ctx, "blk.0.ssm_beta.weight") ||
                  gguf_find_tensor(ctx, "model.layers.0.ssm_beta.weight");
    if (arch.layout == WUBU_LAYOUT_MODEL_LAYERS) model->tensor_naming = 1;
    else if (arch.family == WUBU_FAMILY_HYBRID_SSM || has_ssm) model->tensor_naming = 0;
    else model->tensor_naming = 2;
    g_tensor_naming = model->tensor_naming;

    model->layers = (wubu_layer_t *)calloc(model->n_layers, sizeof(wubu_layer_t));
    if (!model->layers) { gguf_close(ctx); return false; }
    printf("Allocating %d layers...\n", model->n_layers);

    // Extract dynamic dimensions from GGUF tensor shapes
    int d_model = 0;
    {
        const char *norm_name = (model->tensor_naming == 1) ? "model.layers.0.attn_norm.weight" : "blk.0.attn_norm.weight";
        gguf_tensor_info *nt = gguf_find_tensor(ctx, norm_name);
        if (nt && nt->n_dims >= 1) d_model = (int)nt->dims[0];
    }
    if (d_model == 0) d_model = arch.d_model > 0 ? arch.d_model : D_MODEL;
    model->d_model = d_model;

    // Extract GQA dimensions from GGUF tensor shapes
    int gqa_head_dim = arch.head_dim > 0 ? arch.head_dim : GQA_HEAD_DIM;
    {
        const char *q_norm_name = (model->tensor_naming == 1) ? "model.layers.0.attn_q_norm.weight" : "blk.0.attn_q_norm.weight";
        gguf_tensor_info *qn = gguf_find_tensor(ctx, q_norm_name);
        if (qn && qn->n_dims >= 1) gqa_head_dim = (int)qn->dims[0];
    }

    /* Publish runtime dims for the GGUF path: WUBU_DIMS starts zeroed and
     * only the safetensors bridge used to seed it, so every D_MODEL/GQA_*
     * alias read 0 here -> zero-size buffers -> heap corruption in the
     * forward. Seed defaults, then override with GGUF-extracted geometry
     * (layer-0 heads; per-layer loading still derives its own dims). */
    {
        wubu_dims_default();
        wubu_dims_t wd = WUBU_DIMS;
        wd.d_model = d_model;
        wd.gqa_head_dim = gqa_head_dim;
        const char *qname = (model->tensor_naming == 1) ? "model.layers.0.attn_q.weight" : "blk.0.attn_q.weight";
        const char *kname = (model->tensor_naming == 1) ? "model.layers.0.attn_k.weight" : "blk.0.attn_k.weight";
        gguf_tensor_info *qt = gguf_find_tensor(ctx, qname);
        gguf_tensor_info *kt = gguf_find_tensor(ctx, kname);
        /* attn_q is the FUSED Q+gate projection: dims[1] = 2 * q_dim */
        if (qt && qt->n_dims >= 2 && gqa_head_dim > 0)
            wd.gqa_q_heads = (int)(qt->dims[1] / (2 * gqa_head_dim));
        if (kt && kt->n_dims >= 2 && gqa_head_dim > 0)
            wd.gqa_kv_heads = (int)(kt->dims[1] / gqa_head_dim);
        if (arch.n_heads > 0) wd.gqa_q_heads = arch.n_heads;
        if (arch.n_kv_heads > 0) wd.gqa_kv_heads = arch.n_kv_heads;
        wubu_dims_set(&wd);
    }

    // Set all dynamic dimensions (use GGUF-extracted or fallback to macros)
    model->d_inner = SSM_D_STATE * SSM_V_HEADS;  // VALUE_DIM
    model->key_dim = SSM_D_STATE * SSM_K_HEADS;
    model->conv_dim = 2 * model->key_dim + model->d_inner;
    model->conv_kernel = CONV_KERNEL;
    model->dt_rank = DT_RANK;
    model->ssm_k_heads = SSM_K_HEADS;
    model->ssm_v_heads = SSM_V_HEADS;
    model->ssm_d_state = SSM_D_STATE;
    model->gqa_q_heads = arch.n_heads > 0 ? arch.n_heads : GQA_Q_HEADS;
    model->gqa_kv_heads = arch.n_kv_heads > 0 ? arch.n_kv_heads : GQA_KV_HEADS;
    model->gqa_head_dim = gqa_head_dim;
    model->rotary_dim = arch.rotary_dim > 0 ? arch.rotary_dim
                        : (int)(gqa_head_dim * PARTIAL_ROTARY_FACTOR);
    model->d_ff = arch.d_ff > 0 ? arch.d_ff : D_FF;
    model->n_experts = N_EXPERTS;
    model->n_active_experts = N_ACTIVE_EXPTS;
    model->hc_count = (int)gguf_read_kv_i64(ctx, "qwen4exp.hyper_connection.count", 1);
    model->hc_low_rank = (int)gguf_read_kv_i64(ctx, "qwen4exp.hyper_connection.low_rank", 0);
    if (model->hc_count < 1) model->hc_count = 1;
    if (model->hc_count > 1)
        printf("  Hyper-connections: %d streams, low_rank=%d\n",
               model->hc_count, model->hc_low_rank);

    printf("  Model dims: d_model=%d, head_dim=%d\n", d_model, gqa_head_dim);
    printf("  Architecture: %s (%s, %s)\n", arch.arch_name,
           wubu_arch_id_name(arch.id), wubu_family_name(arch.family));
    printf("  Naming: %s\n", model->tensor_naming == 1 ? "Gemma (model.layers.N.*)" : (model->tensor_naming == 2 ? "Pure-GQA (blk.N.*)" : "Qwen (blk.N.*)"));

    // Load layer norms and attention weights
    for (int l = 0; l < model->n_layers; l++) {
        wubu_layer_t *layer = &model->layers[l];
        layer->layer_idx = l;
        layer->is_ssm = wubu_is_ssm_layer(l);
        
        gguf_tensor_info *t;
        
        // attn_norm.weight (pre-attention RMSNorm), or HC tensors when the
        // file carries hyper-connections instead (norm folded into hc mix).
        t = wubu_gguf_find(ctx, l, WUBU_T_ATTN_NORM);
        if (!t && model->hc_count > 1) {
            const int64_t hd = (int64_t)model->hc_count * model->d_model;
            const int64_t di = (int64_t)(model->hc_low_rank + model->hc_count) * hd;
            const int64_t up = hd * model->hc_low_rank;
            if (wubu_model_load_hc_role(ctx, l, WUBU_T_HC_ATTN_NORM,
                                        &layer->hc_attn_norm, hd, "hc_attn_norm") != 0 ||
                wubu_model_load_hc_role(ctx, l, WUBU_T_HC_ATTN_DOWN_INJECT,
                                        &layer->hc_attn_down_inject, di, "hc_attn_down_inject") != 0 ||
                wubu_model_load_hc_role(ctx, l, WUBU_T_HC_ATTN_UP,
                                        &layer->hc_attn_up, up, "hc_attn_up") != 0 ||
                wubu_model_load_hc_role(ctx, l, WUBU_T_HC_FFN_NORM,
                                        &layer->hc_ffn_norm, hd, "hc_ffn_norm") != 0 ||
                wubu_model_load_hc_role(ctx, l, WUBU_T_HC_FFN_DOWN_INJECT,
                                        &layer->hc_ffn_down_inject, di, "hc_ffn_down_inject") != 0 ||
                wubu_model_load_hc_role(ctx, l, WUBU_T_HC_FFN_UP,
                                        &layer->hc_ffn_up, up, "hc_ffn_up") != 0) {
                fprintf(stderr, "Failed to load HC tensors at layer %d\n", l);
                goto fail;
            }
        } else if (!t) {
            /* Fail closed, and say why. The old code left the pointer NULL and the forward dereferenced it inside
             * wubu_rms_norm: a segfault (exit 139) dressed as a warning. */
            fprintf(stderr, "Missing role ATTN_NORM at layer %d\n", l);
            goto fail;
        } else {
            layer->attn_norm_weight = (float *)malloc(model->d_model * sizeof(float));
            if (!gguf_read_tensor_f32(ctx, t, layer->attn_norm_weight, model->d_model))
                { fprintf(stderr, "Failed to load attn_norm[%d]\n", l); goto fail; }
        }
        
        // post_attention_norm.weight
        t = gguf_find_tensor(ctx, tensor_name_post_attn_norm(l));
        if (t) {
            layer->post_attn_norm_weight = (float *)malloc(model->d_model * sizeof(float));
            if (!gguf_read_tensor_f32(ctx, t, layer->post_attn_norm_weight, model->d_model))
                { fprintf(stderr, "Failed to load post_attn_norm[%d]\n", l); goto fail; }
        }
        
        if (layer->is_ssm) {
            // Load SSM weights — QUANTIZED-ONLY PATH for large weight matrices.
            // attn_qkv, attn_gate, ssm_out use quantized blob pointers (set later).
            // Small tensors (norms, a, dt, conv1d) loaded as F32.
            char name[WUBU_GGUF_NAME_MAX];
            int ok = 1;
            
            // LARGE: attn_qkv_weight — quantized-only (blob pointer)
            layer->ssm.attn_qkv_weight = NULL;
            /* By ROLE, not by name. wubu_gguf_names.c resolves every weight across naming conventions -- it exists
             * precisely because this file hardcoded Qwen names in 31 places -- and this is the first site adopted. The
             * failure now names the role and the layer, because the concrete name depends on the file. */
            t = wubu_gguf_find(ctx, l, WUBU_T_ATTN_QKV);
            if (!t) { fprintf(stderr, "Missing role ATTN_QKV at layer %d (no candidate name matched)\n", l); goto fail; }
            
            // LARGE: attn_gate_weight — quantized-only (blob pointer)
            layer->ssm.attn_gate_weight = NULL;
            /* Optional, and that is a property of the architecture rather than of this file: qwen4exp fuses the gate
             * into attn_qkv_gate and ships no separate tensor, and a model with no gate at all is legal. Absence means
             * "no gate", not "corrupt file" -- the gate branch already tests the pointer. */
            t = wubu_gguf_find(ctx, l, WUBU_T_ATTN_GATE);
            if (!t && getenv("WUBU_TRACE_MISSING"))
                fprintf(stderr, "note: no ATTN_GATE at layer %d (optional)\n", l);
            
            /* beta and alpha, either as two tensors or as the FUSED one. qwen4exp ships ssm_beta_alpha.weight
             * [2048, 64] = 32 beta rows then 32 alpha rows (llama.cpp #31028 concatenates the parts' rows on
             * convert), so the split happens HERE, once, at the binding: the two roles never point at the fused
             * tensor at full width, which would hand each of them double the shape it declares. */
            layer->ssm.ssm_beta_weight  = (float *)malloc((size_t) D_MODEL * DT_RANK * sizeof(float));
            layer->ssm.ssm_alpha_weight = (float *)malloc((size_t) D_MODEL * DT_RANK * sizeof(float));
            if (!layer->ssm.ssm_beta_weight || !layer->ssm.ssm_alpha_weight) goto fail;
            t = wubu_gguf_find(ctx, l, WUBU_T_SSM_BETA);
            if (t) {
                ok = ok && (gguf_read_tensor_f32(ctx, t, layer->ssm.ssm_beta_weight, D_MODEL * DT_RANK) > 0);
                t = wubu_gguf_find(ctx, l, WUBU_T_SSM_ALPHA);
                if (!t) { fprintf(stderr, "Missing role SSM_ALPHA at layer %d\n", l); goto fail; }
                ok = ok && (gguf_read_tensor_f32(ctx, t, layer->ssm.ssm_alpha_weight, D_MODEL * DT_RANK) > 0);
            } else if ((t = wubu_gguf_find(ctx, l, WUBU_T_SSM_BETA_ALPHA)) != NULL) {
                const int64_t nb = (int64_t) D_MODEL * DT_RANK;
                float *both = (float *)malloc((size_t) nb * 2 * sizeof(float));
                if (!both) goto fail;
                const int rc2 = gguf_read_tensor_f32(ctx, t, both, nb * 2);
                if (rc2 > 0) {
                    memcpy(layer->ssm.ssm_beta_weight,  both,        (size_t) nb * sizeof(float));
                    memcpy(layer->ssm.ssm_alpha_weight, both + nb,   (size_t) nb * sizeof(float));
                } else ok = 0;
                free(both);
            } else {
                fprintf(stderr, "Missing role SSM_BETA (or fused SSM_BETA_ALPHA) at layer %d\n", l);
                goto fail;
            }
            
            // Small: ssm_dt.bias [32] F32
            snprintf(name, sizeof(name), "blk.%d.ssm_dt.bias", l);
            t = gguf_find_tensor(ctx, name);
            if (!t) { fprintf(stderr, "Missing %s\n", name); goto fail; }
            layer->ssm.ssm_dt_bias = (float *)malloc(DT_RANK * sizeof(float));
            ok = ok && (gguf_read_tensor_f32(ctx, t, layer->ssm.ssm_dt_bias, DT_RANK) > 0);
            
            // Small: ssm_a [32] F32
            snprintf(name, sizeof(name), "blk.%d.ssm_a", l);
            t = gguf_find_tensor(ctx, name);
            if (!t) { fprintf(stderr, "Missing %s\n", name); goto fail; }
            layer->ssm.ssm_a = (float *)malloc(DT_RANK * sizeof(float));
            ok = ok && (gguf_read_tensor_f32(ctx, t, layer->ssm.ssm_a, DT_RANK) > 0);
            
            // Small: ssm_conv1d.weight [4, 8192] = 128KB F32
            snprintf(name, sizeof(name), "blk.%d.ssm_conv1d.weight", l);
            t = gguf_find_tensor(ctx, name);
            if (!t) { fprintf(stderr, "Missing %s\n", name); goto fail; }
            layer->ssm.ssm_conv1d_weight = (float *)malloc(CONV_KERNEL * CONV_DIM * sizeof(float));
            ok = ok && (gguf_read_tensor_f32(ctx, t, layer->ssm.ssm_conv1d_weight, CONV_KERNEL * CONV_DIM) > 0);
            
            // Small: ssm_norm.weight [128] F32
            snprintf(name, sizeof(name), "blk.%d.ssm_norm.weight", l);
            t = gguf_find_tensor(ctx, name);
            if (!t) { fprintf(stderr, "Missing %s\n", name); goto fail; }
            layer->ssm.ssm_norm_weight = (float *)malloc(SSM_D_STATE * sizeof(float));
            ok = ok && (gguf_read_tensor_f32(ctx, t, layer->ssm.ssm_norm_weight, SSM_D_STATE) > 0);
            layer->ssm.gate_sigmoid = (model->hc_count > 1); // qwen4exp: sigmoid(z); qwen3.5: silu(z)
            
            // LARGE: ssm_out.weight — quantized-only (blob pointer)
            layer->ssm.ssm_out_weight = NULL;
            
            if (!ok) { fprintf(stderr, "Failed to load SSM weights for layer %d\n", l); goto fail; }
            printf("  Layer %d: SSM loaded (quantized attn_qkv/gate/out)\n", l);
            
        } else {
            // Load GQA weights — QUANTIZED-ONLY PATH for large weight matrices.
            // attn_q, attn_k, attn_v, attn_output use quantized blob pointers (set later).
            char name[WUBU_GGUF_NAME_MAX];
            int ok = 1;
            
            // LARGE: attn_q.weight — quantized-only (blob pointer)
            layer->gqa.attn_q_weight = NULL;
            
            // LARGE: attn_k.weight — quantized-only (blob pointer)
            layer->gqa.attn_k_weight = NULL;
            
            // LARGE: attn_v.weight — quantized-only (blob pointer)
            layer->gqa.attn_v_weight = NULL;
            
            // LARGE: attn_output.weight — quantized-only (blob pointer)
            layer->gqa.attn_output_weight = NULL;
            
            // Small: attn_q_norm.weight [head_dim] F32
            snprintf(name, sizeof(name), "blk.%d.attn_q_norm.weight", l);
            t = gguf_find_tensor(ctx, name);
            if (!t) { fprintf(stderr, "Missing %s\n", name); goto fail; }
            int layer_head_dim = (t->n_dims >= 1) ? (int)t->dims[0] : GQA_HEAD_DIM;
            layer->gqa.head_dim = layer_head_dim;
            layer->gqa.attn_q_norm_weight = (float *)malloc(layer_head_dim * sizeof(float));
            ok = ok && (gguf_read_tensor_f32(ctx, t, layer->gqa.attn_q_norm_weight, layer_head_dim) > 0);
            
            // Small: attn_k_norm.weight [head_dim] F32
            snprintf(name, sizeof(name), "blk.%d.attn_k_norm.weight", l);
            t = gguf_find_tensor(ctx, name);
            if (!t) { fprintf(stderr, "Missing %s\n", name); goto fail; }
            layer->gqa.attn_k_norm_weight = (float *)malloc(layer_head_dim * sizeof(float));
            ok = ok && (gguf_read_tensor_f32(ctx, t, layer->gqa.attn_k_norm_weight, layer_head_dim) > 0);

            // Extract per-layer dimensions from GGUF tensor shapes
            // K weight: [d_model, kv_heads * head_dim] => kv_heads from dims
            snprintf(name, sizeof(name), "blk.%d.attn_k.weight", l);
            t = gguf_find_tensor(ctx, name);
            if (t && t->n_dims >= 2) {
                int kv_dim = (int)t->dims[1];  // kv_heads * head_dim
                layer->gqa.kv_heads = kv_dim / layer_head_dim;
            } else {
                layer->gqa.kv_heads = GQA_KV_HEADS;
            }
            // Q weight: [d_model, q_heads * head_dim * 2] (fused Q+gate) => q_heads from dims
            snprintf(name, sizeof(name), "blk.%d.attn_q.weight", l);
            t = gguf_find_tensor(ctx, name);
            if (t && t->n_dims >= 2) {
                int q_dim_fused = (int)t->dims[1];  // q_heads * head_dim * 2
                layer->gqa.q_heads = q_dim_fused / (layer_head_dim * 2);
            } else {
                layer->gqa.q_heads = GQA_Q_HEADS;
            }
            layer->gqa.kv_dim = layer->gqa.kv_heads * layer_head_dim;
            layer->gqa.q_dim = layer->gqa.q_heads * layer_head_dim;
            layer->gqa.is_large = (layer_head_dim == 512) ? 1 : 0;

            // Extract output projection dim from attn_output.weight tensor
            // For standard models (Qwen): out_dim = q_dim
            // For DGemma: out_dim = q_dim * 2 (Q+gate fused into output proj)
            layer->gqa.out_dim = layer->gqa.q_dim;  // default
            snprintf(name, sizeof(name), "blk.%d.attn_output.weight", l);
            t = gguf_find_tensor(ctx, name);
            if (t && t->n_dims >= 2) {
                int out_rows = (int)t->dims[0];  // first dim = input features to output proj
                if (out_rows != layer->gqa.q_dim) {
                    layer->gqa.out_dim = out_rows;  // e.g., q_dim*2 for DGemma
                }
            }

            printf("  Layer %d: GQA loaded, head_dim=%d q_heads=%d kv_heads=%d out_dim=%d%s\n",
                   l, layer_head_dim, layer->gqa.q_heads, layer->gqa.kv_heads,
                   layer->gqa.out_dim, layer->gqa.is_large ? " LARGE" : "");
        }
        
        // Load MoE (FFN) weights — NOT loaded by default (memory: 3.2 GB/layer)
        // Use test_moe.c for standalone MoE testing
        layer->moe.loaded = false;
    }
    
    // Load final norm
    gguf_tensor_info *t = gguf_find_tensor(ctx, "output_norm.weight");
    if (t) {
        model->norm_weight = (float *)malloc(model->d_model * sizeof(float));
        gguf_read_tensor_f32(ctx, t, model->norm_weight, model->d_model);
        printf("  Final norm loaded\n");
    } else {
        printf("  WARNING: output_norm.weight not found\n");
    }
    if (model->hc_count > 1) {
        // Final HC mixer (llama: "there is no output_norm: the final
        // hyper-connection mixer carries it"). output_hc_down on disk is
        // [low_rank][hc*d]; merge into [(hc_lr+hc)][hc*d] with zero inject
        // rows because the head never combines (inject unused).
        const int64_t hd = (int64_t)model->hc_count * model->d_model;
        const int64_t di = (int64_t)(model->hc_low_rank + model->hc_count) * hd;
        const int64_t up = hd * model->hc_low_rank;
        gguf_tensor_info *tn = gguf_find_tensor(ctx, "output_hc_norm.weight");
        gguf_tensor_info *td = gguf_find_tensor(ctx, "output_hc_down.weight");
        gguf_tensor_info *tu = gguf_find_tensor(ctx, "output_hc_up.weight");
        int64_t nn = 1, nd = 1, nu = 1;
        if (tn) for (int d = 0; d < tn->n_dims; d++) nn *= tn->dims[d];
        if (td) for (int d = 0; d < td->n_dims; d++) nd *= td->dims[d];
        if (tu) for (int d = 0; d < tu->n_dims; d++) nu *= tu->dims[d];
        if (!tn || !td || !tu || nn != hd || nd != (int64_t)model->hc_low_rank * hd || nu != up) {
            fprintf(stderr, "HC head tensors missing/shape mismatch (norm=%lld down=%lld up=%lld)\n",
                    (long long)nn, (long long)nd, (long long)nu);
            goto fail;
        }
        model->hc_head_norm = (float *)calloc((size_t)hd, sizeof(float));
        model->hc_head_down = (float *)calloc((size_t)di, sizeof(float));
        model->hc_head_up = (float *)calloc((size_t)up, sizeof(float));
        if (!model->hc_head_norm || !model->hc_head_down || !model->hc_head_up ||
            !gguf_read_tensor_f32(ctx, tn, model->hc_head_norm, hd) ||
            !gguf_read_tensor_f32(ctx, td, model->hc_head_down, (int64_t)model->hc_low_rank * hd) ||
            !gguf_read_tensor_f32(ctx, tu, model->hc_head_up, up)) {
            fprintf(stderr, "Failed to load HC head tensors\n");
            goto fail;
        }
        printf("  HC head mixer loaded\n");
    }
    /* PLE (qwen4exp.ple.*): per-layer n-gram embedding injection. The
     * shared table (per_layer_token_embd) may live alone in a sibling
     * shard of a split file — open shards until it is found. */
    {
        int64_t ple_layers64[16];
        int npl = gguf_kv_get_i64_arr(ctx, "qwen4exp.ple.layers", ple_layers64, 16);
        if (npl > 0) {
            model->n_ple_layers = npl < 16 ? npl : 16;
            for (int i = 0; i < model->n_ple_layers; i++)
                model->ple_layers[i] = (int)ple_layers64[i];
            model->ple_ngram = (int)gguf_read_kv_i64(ctx, "qwen4exp.ple.ngram_size", 3);
            model->ple_heads_per_gram = (int)gguf_read_kv_i64(ctx, "qwen4exp.ple.heads_per_ngram", 8);
            model->ple_conv_kernel = (int)gguf_read_kv_i64(ctx, "qwen4exp.ple.conv_kernel", 4);
            model->ple_eos = gguf_read_kv_i64(ctx, "qwen4exp.ple.eos_token_id", 248044);
            model->ple_n_heads = (model->ple_ngram - 1) * model->ple_heads_per_gram;
            int64_t mult[4] = {0, 0, 0, 0};
            gguf_kv_get_i64_arr(ctx, "qwen4exp.ple.layer_multipliers", mult, 4);
            for (int i = 0; i < 4; i++) model->ple_mult[i] = (uint64_t)mult[i];
            gguf_kv_get_i64_arr(ctx, "qwen4exp.ple.head_offsets", model->ple_head_offsets, 64);
            gguf_kv_get_i64_arr(ctx, "qwen4exp.ple.head_vocab_sizes", model->ple_head_vocab, 64);
            gguf_ctx *tctx = ctx;
            gguf_tensor_info *tt = gguf_find_tensor(tctx, "per_layer_token_embd.weight");
            if (!tt) {
                int64_t nshard = gguf_read_kv_i64(ctx, "split.count", 1);
                const char *ofpos = strstr(gguf_path, "-of-");
                if (ofpos) {
                    const char *p = ofpos;
                    int ndig = 0;
                    while (p > gguf_path && isdigit((unsigned char)p[-1])) { p--; ndig++; }
                    for (int64_t s = 1; s <= nshard && !tt; s++) {
                        char sib[1024];
                        snprintf(sib, sizeof(sib), "%.*s%0*lld%s",
                                 (int)(p - gguf_path), gguf_path, ndig, (long long)s, ofpos);
                        gguf_ctx *c2 = gguf_open(sib);
                        if (!c2) continue;
                        gguf_tensor_info *t2 = gguf_find_tensor(c2, "per_layer_token_embd.weight");
                        if (t2) { tt = t2; tctx = c2; } else gguf_close(c2);
                    }
                }
            }
            if (!tt) { fprintf(stderr, "PLE table per_layer_token_embd.weight not found\n"); goto fail; }
            if (!gguf_buffer_data(tctx)) { fprintf(stderr, "PLE table buffer failed\n"); goto fail; }
            model->ple_ctx = (tctx == ctx) ? NULL : tctx;
            model->ple_table = (const uint8_t *)tctx->data_blob + tt->data_offset;
            model->ple_table_type = tt->ggml_type;
            model->ple_head_dim = tt->n_dims >= 1 ? (int)tt->dims[0] : 0;
            model->ple_table_stride = gguf_raw_size(tt->ggml_type, model->ple_head_dim);
            const int64_t hd = (int64_t)model->hc_count * model->d_model;
            for (int pi = 0; pi < model->n_ple_layers; pi++) {
                int l = model->ple_layers[pi];
                if (l < 0 || l >= model->n_layers) continue;
                wubu_layer_t *layer = &model->layers[l];
                char nm[WUBU_GGUF_NAME_MAX];
                struct { const char *suf; float **dst; int64_t n; } loads[6] = {
                    {"ple_key.weight", &layer->ple_key, (int64_t)model->d_model * hd},
                    {"ple_value.weight", &layer->ple_value, (int64_t)model->d_model * model->d_model},
                    {"ple_norm_key.weight", &layer->ple_norm_key, hd},
                    {"ple_norm_query.weight", &layer->ple_norm_query, hd},
                    {"ple_norm_conv.weight", &layer->ple_norm_conv, hd},
                    {"ple_conv1d.weight", &layer->ple_conv1d, (int64_t)model->ple_conv_kernel * hd},
                };
                for (int j = 0; j < 6; j++) {
                    snprintf(nm, sizeof(nm), "blk.%d.%s", l, loads[j].suf);
                    gguf_tensor_info *t = gguf_find_tensor(ctx, nm);
                    int64_t n = 1;
                    if (t) for (int d = 0; d < t->n_dims; d++) n *= t->dims[d];
                    if (!t || n != loads[j].n) {
                        fprintf(stderr, "PLE tensor %s missing/shape mismatch (want %lld)\n", nm, (long long)loads[j].n);
                        goto fail;
                    }
                    *loads[j].dst = (float *)malloc((size_t)n * sizeof(float));
                    if (!*loads[j].dst || !gguf_read_tensor_f32(ctx, t, *loads[j].dst, n)) {
                        fprintf(stderr, "PLE load failed: %s\n", nm);
                        goto fail;
                    }
                }
            }
            const int hist = (model->ple_conv_kernel - 1) * model->ple_ngram;
            model->ple_conv_state = (float *)calloc((size_t)hist * hd, sizeof(float));
            model->ple_prev[0] = model->ple_prev[1] = model->ple_eos;
            if (!model->ple_conv_state) goto fail;
            printf("  PLE loaded: %d layer(s), ngram=%d heads=%d head_dim=%d table_rows_stride=%lld\n",
                   model->n_ple_layers, model->ple_ngram, model->ple_n_heads,
                   model->ple_head_dim, (long long)model->ple_table_stride);
        }
    }
    
    // Embeddings: auto-extract from GGUF if not available, else load from file
    model->use_embedding_file = true;
    model->vocab_size = 0;
    // Get actual vocab size from GGUF embedding tensor
    {
        gguf_tensor_info *t_emb = gguf_find_tensor(ctx, "token_embd.weight");
        if (t_emb && t_emb->n_dims >= 2) {
            int64_t n_emb = 1;
            for (int d = 0; d < t_emb->n_dims; d++) n_emb *= t_emb->dims[d];
            int64_t vocab_from_emb = n_emb / model->d_model;
            if (vocab_from_emb > 0 && vocab_from_emb < 1000000) {
                model->vocab_size = (int)vocab_from_emb;
            }
        }
        if (model->vocab_size == 0) model->vocab_size = 248320; // fallback
    }
    // For large-vocab models (Gemma, vocab > 131072), skip F32 embedding load.
    // Use the mmap'd GGUF blob directly for per-token dequant embedding lookup.
    // For small-vocab models (Qwen), the F32 path is fine.
    bool large_vocab = (model->vocab_size > 131072);
    model->use_embedding_file = false;
    model->token_embd = NULL;

    if (!large_vocab) {
        // Small vocab: try loading F32 embeddings (original path)
        const char *emb_path = "data/qwen36_embeddings_c.bin.raw";
        FILE *emb_f = fopen(emb_path, "rb");
        if (emb_f) {
            fseek(emb_f, 0, SEEK_END);
            long emb_size = ftell(emb_f);
            int file_vocab = (int)(emb_size / (model->d_model * sizeof(float)));
            if (file_vocab == model->vocab_size) {
                printf("  Embeddings: %d tokens from file (%ld MB)\n", model->vocab_size, emb_size / (1024*1024));
                fclose(emb_f);
                model->use_embedding_file = true;
            } else {
                fclose(emb_f);
                large_vocab = true;
            }
        } else {
            large_vocab = true;
        }
    }

    if (large_vocab) {
        // Large vocab: use mmap'd GGUF blob for per-token dequant
        printf("  Large vocab (%d tokens): using mmap'd GGUF blob for embedding\n", model->vocab_size);
        model->use_embedding_file = false;
        model->token_embd = NULL;
        // Get quantized token_embd pointer from blob (will be set after gguf_buffer_data)
        gguf_tensor_info *t_emb = gguf_find_tensor(ctx, "token_embd.weight");
        if (t_emb) {
            model->token_embd_type = t_emb->ggml_type;
            // n_elems computed from dims
            int64_t n_elems = 1;
            for (int d = 0; d < t_emb->n_dims; d++) n_elems *= t_emb->dims[d];
            printf("  token_embd: quantized type=%d, %ld elements\n", t_emb->ggml_type, (long)n_elems);
        }
    }
    
    if (model->use_embedding_file) {
        // Verify vocab_size was set from file
        if (model->vocab_size == 0) model->vocab_size = 248320;
    }
    
    // Load output weight for logit projection — QUANTIZED-ONLY (Q4_K blob pointer)
    model->output_weight = NULL;
    gguf_tensor_info *t_out = gguf_find_tensor(ctx, "output.weight");
    if (!t_out) {
        // Tied output: use token_embd.weight (common for Gemma, LLaMA, etc.)
        gguf_tensor_info *t_embd = gguf_find_tensor(ctx, "token_embd.weight");
        if (t_embd) {
            model->output_weight_q = NULL;  // will get blob pointer after gguf_buffer_data
            model->output_weight_type = t_embd->ggml_type;
            model->tied_output = true;
            fprintf(stderr, "  Output weight: TIED to token_embd.weight\n");
        } else {
            fprintf(stderr, "  ERROR: neither output.weight nor token_embd.weight found\n");
        }
    } else {
        model->tied_output = false;
    }
    
    // Output weight quantized pointer will be set after gguf_buffer_data() below
    printf("  Output weight: will use quantized path (Q4_K via blob pointer)\n");
    
    // Allocate state buffers
    int max_s = model->n_layers;
    int ssm_state_size = max_s * SSM_V_HEADS * SSM_D_STATE * SSM_D_STATE;
    int conv_state_size = max_s * (CONV_KERNEL - 1) * CONV_DIM;
    model->ssm_states = (float *)calloc(ssm_state_size + conv_state_size, sizeof(float));
    model->conv_states = model->ssm_states + ssm_state_size;
    
    model->gguf_ctx = ctx;  // Keep ctx open for per-layer MoE loading
    model->enable_moe = false;  // MoE disabled by default (memory: 3.2 GB/layer)
    model->moe_max_layers = 0;  // 0 = all layers
    
    // Read SSM L2 norm epsilon from GGUF config (qwen35moe.attention.layer_norm_rms_epsilon = 1e-6)
    g_ssm_l2_eps = 1e-6f;
    printf("  SSM L2 eps: %e\n", g_ssm_l2_eps);
    
    // Buffer GGUF data and save quantized weight pointers
    gguf_buffer_data(ctx);
    {
        const uint8_t *blob = (const uint8_t *)ctx->data_blob;
        for (int l = 0; l < model->n_layers; l++) {
            wubu_layer_t *layer = &model->layers[l];
            gguf_tensor_info *t;
            char name[WUBU_GGUF_NAME_MAX];
            if (layer->is_ssm) {
                /* By role, like the load check above: qwen4exp ships the
                 * fused attn_qkv_gate, so the hardcoded blk.N.attn_qkv.weight
                 * name found nothing and left W=NULL (matmul segfault). */
                t = wubu_gguf_find(ctx, l, WUBU_T_ATTN_QKV);
                if (t && blob) {
                    layer->ssm.attn_qkv_weight_q = blob + t->data_offset;
                    layer->ssm.attn_qkv_weight_type = t->ggml_type;
                    gguf_tensor_info *tg = wubu_gguf_find(ctx, l, WUBU_T_ATTN_GATE);
                    if (!tg && t->n_dims >= 2 &&
                        t->dims[1] == (int64_t)CONV_DIM + VALUE_DIM) {
                        /* Fused: rows [0,CONV_DIM) qkv, [CONV_DIM,...) gate. */
                        int64_t row_bytes = gguf_raw_size(t->ggml_type, t->dims[0]);
                        layer->ssm.attn_gate_weight_q =
                            layer->ssm.attn_qkv_weight_q + (int64_t)CONV_DIM * row_bytes;
                        layer->ssm.attn_gate_weight_type = t->ggml_type;
                    }
                }
                if (!layer->ssm.attn_gate_weight_q) {
                    t = wubu_gguf_find(ctx, l, WUBU_T_ATTN_GATE);
                    if (t && blob) { layer->ssm.attn_gate_weight_q = blob + t->data_offset; layer->ssm.attn_gate_weight_type = t->ggml_type; }
                }
                snprintf(name, sizeof(name), "blk.%d.ssm_out.weight", l);
                t = gguf_find_tensor(ctx, name);
                if (t && blob) { layer->ssm.ssm_out_weight_q = blob + t->data_offset; layer->ssm.ssm_out_weight_type = t->ggml_type; }
            } else {
                snprintf(name, sizeof(name), "blk.%d.attn_q.weight", l);
                t = gguf_find_tensor(ctx, name);
                if (t && blob) { layer->gqa.attn_q_weight_q = blob + t->data_offset; layer->gqa.attn_q_weight_type = t->ggml_type; if (t->ggml_type == GGML_TYPE_F32) layer->gqa.attn_q_weight = (float *)(blob + t->data_offset); }
                snprintf(name, sizeof(name), "blk.%d.attn_k.weight", l);
                t = gguf_find_tensor(ctx, name);
                if (t && blob) { layer->gqa.attn_k_weight_q = blob + t->data_offset; layer->gqa.attn_k_weight_type = t->ggml_type; if (t->ggml_type == GGML_TYPE_F32) layer->gqa.attn_k_weight = (float *)(blob + t->data_offset); }
                snprintf(name, sizeof(name), "blk.%d.attn_v.weight", l);
                t = gguf_find_tensor(ctx, name);
                if (t && blob) {
                    layer->gqa.attn_v_weight_q = blob + t->data_offset;
                    layer->gqa.attn_v_weight_type = t->ggml_type;
                    if (t->ggml_type == GGML_TYPE_F32) layer->gqa.attn_v_weight = (float *)(blob + t->data_offset);
                } else {
                    /* LARGE layers: V weight not present, share K weight (V=K) */
                    layer->gqa.attn_v_weight_q = layer->gqa.attn_k_weight_q;
                    layer->gqa.attn_v_weight_type = layer->gqa.attn_k_weight_type;
                }
                snprintf(name, sizeof(name), "blk.%d.attn_output.weight", l);
                t = gguf_find_tensor(ctx, name);
                if (t && blob) { layer->gqa.attn_output_weight_q = blob + t->data_offset; layer->gqa.attn_output_weight_type = t->ggml_type; if (t->ggml_type == GGML_TYPE_F32) layer->gqa.attn_output_weight = (float *)(blob + t->data_offset); }
            }

            /* Dense SwiGLU FFN (llama/qwen/mistral/phi): optional, zero-copy
             * from the GGUF blob. Only create when all three tensors exist. */
            gguf_tensor_info *gate = NULL, *up = NULL, *down = NULL;
            snprintf(name, sizeof(name), "blk.%d.ffn_gate.weight", l); gate = gguf_find_tensor(ctx, name);
            snprintf(name, sizeof(name), "blk.%d.ffn_up.weight", l);   up = gguf_find_tensor(ctx, name);
            snprintf(name, sizeof(name), "blk.%d.ffn_down.weight", l); down = gguf_find_tensor(ctx, name);
            if (gate && blob) { layer->ffn_gate_q = blob + gate->data_offset; layer->ffn_gate_type = gate->ggml_type; }
            if (up && blob) {
                layer->ffn_up_q = blob + up->data_offset; layer->ffn_up_type = up->ggml_type;
                layer->ffn_d_ff = up->n_dims >= 2 ? (int)up->dims[1] : model->d_ff;
            }
            if (down && blob) { layer->ffn_down_q = blob + down->data_offset; layer->ffn_down_type = down->ggml_type; }
            if (layer->ffn_gate_q && layer->ffn_up_q && layer->ffn_down_q) {
                layer->dense_ffn = wubu_dense_ffn_create(
                    (const uint8_t *)layer->ffn_gate_q, layer->ffn_gate_type,
                    (const uint8_t *)layer->ffn_up_q, layer->ffn_up_type,
                    (const uint8_t *)layer->ffn_down_q, layer->ffn_down_type,
                    model->d_model, layer->ffn_d_ff > 0 ? layer->ffn_d_ff : model->d_ff);
            }
        }
        // Set token_embd quantized pointer
        gguf_tensor_info *t_emb = gguf_find_tensor(ctx, "token_embd.weight");
        if (t_emb && blob) {
            model->token_embd_q = blob + t_emb->data_offset;
        }
        gguf_tensor_info *t_out = gguf_find_tensor(ctx, "output.weight");
        if (t_out && blob) {
            model->output_weight_q = blob + t_out->data_offset;
            model->output_weight_type = t_out->ggml_type;
            model->tied_output = false;
        } else if (model->tied_output) {
            // Tied: output_weight_q was set to token_embd tensor info earlier,
            // but we need the actual blob pointer
            gguf_tensor_info *t_embd = gguf_find_tensor(ctx, "token_embd.weight");
            if (t_embd && blob) {
                model->output_weight_q = blob + t_embd->data_offset;
            }
        }

        // Save MoE quantized pointers for each layer (routed + shared experts)
        for (int l = 0; l < model->n_layers; l++) {
            wubu_layer_t *layer = &model->layers[l];
            gguf_tensor_info *t;
            char name[WUBU_GGUF_NAME_MAX];
            moe_weights_t *moe = &layer->moe;

            // Router is F32 — direct pointer from blob
            snprintf(name, sizeof(name), "blk.%d.ffn_gate_inp.weight", l);
            t = gguf_find_tensor(ctx, name);
            if (t && blob) { moe->ffn_gate_inp = (float *)(blob + t->data_offset); }

            // Shared expert gate weight (F32)
            snprintf(name, sizeof(name), "blk.%d.ffn_gate_inp_shexp.weight", l);
            t = gguf_find_tensor(ctx, name);
            if (t && blob) { moe->ffn_gate_inp_shexp = (float *)(blob + t->data_offset); }

            snprintf(name, sizeof(name), "blk.%d.ffn_gate_exps.weight", l);
            t = gguf_find_tensor(ctx, name);
            if (t && blob) { moe->ffn_gate_exps_q = blob + t->data_offset; moe->ffn_gate_exps_q_type = t->ggml_type; }

            snprintf(name, sizeof(name), "blk.%d.ffn_up_exps.weight", l);
            t = gguf_find_tensor(ctx, name);
            if (t && blob) { moe->ffn_up_exps_q = blob + t->data_offset; moe->ffn_up_exps_q_type = t->ggml_type; }

            snprintf(name, sizeof(name), "blk.%d.ffn_down_exps.weight", l);
            t = gguf_find_tensor(ctx, name);
            if (t && blob) { moe->ffn_down_exps_q = blob + t->data_offset; moe->ffn_down_exps_q_type = t->ggml_type; }

            snprintf(name, sizeof(name), "blk.%d.ffn_gate_shexp.weight", l);
            t = gguf_find_tensor(ctx, name);
            if (t && blob) { moe->ffn_gate_shexp_q = blob + t->data_offset; moe->ffn_gate_shexp_q_type = t->ggml_type; }

            snprintf(name, sizeof(name), "blk.%d.ffn_up_shexp.weight", l);
            t = gguf_find_tensor(ctx, name);
            if (t && blob) { moe->ffn_up_shexp_q = blob + t->data_offset; moe->ffn_up_shexp_q_type = t->ggml_type; }

            snprintf(name, sizeof(name), "blk.%d.ffn_down_shexp.weight", l);
            t = gguf_find_tensor(ctx, name);
            if (t && blob) { moe->ffn_down_shexp_q = blob + t->data_offset; moe->ffn_down_shexp_q_type = t->ggml_type; }

            // Mark MoE as loaded for quantized path
            if (moe->ffn_gate_exps_q && moe->ffn_up_exps_q && moe->ffn_down_exps_q) {
                moe->loaded = true;
                moe->load_from_blob = true;
            }
        }
    }
    
    // Count actual SSM and GQA layers
    int n_ssm_count = 0, n_gqa_count = 0;
    for (int l = 0; l < model->n_layers; l++) {
        if (model->layers[l].is_ssm) n_ssm_count++;
        else n_gqa_count++;
    }
    model->n_gqa_layers = n_gqa_count;
    printf("Model initialized: %d layers (%d SSM, %d GQA), %d vocab\n",
           model->n_layers, n_ssm_count, n_gqa_count, model->vocab_size);

    // Allocate GQA KV cache: sum over all GQA layers of (max_ctx * layer_kv_dim)
    // Allow MAX_CTX env var to override GQA_MAX_CTX for memory-constrained systems
    int max_ctx = GQA_MAX_CTX;
    const char *env_max_ctx = getenv("MAX_CTX");
    if (env_max_ctx) {
        int parsed = atoi(env_max_ctx);
        if (parsed > 0 && parsed <= GQA_MAX_CTX) {
            max_ctx = parsed;
        }
    }
    model->gqa_max_ctx = max_ctx;  /* generate/bounds paths read this back */
    int64_t total_cache_elems = 0;
    for (int l = 0; l < model->n_layers; l++) {
        if (!model->layers[l].is_ssm) {
            int kv_dim = model->layers[l].gqa.kv_dim;
            total_cache_elems += (int64_t)max_ctx * kv_dim;
        }
    }
    model->trunk_cache_nvfp4 = 0;
    {
        const char *tc = getenv("WUBU_TRUNK_CACHE");
        if (tc && strcmp(tc, "nvfp4") == 0) model->trunk_cache_nvfp4 = 1;
    }
    int64_t k_cache_bytes;
    if (model->trunk_cache_nvfp4) {
        int64_t nb = 0;
        for (int l = 0; l < model->n_layers; l++) {
            if (!model->layers[l].is_ssm) {
                model->layers[l].gqa.cache_nvfp4 = 1;
                model->layers[l].gqa.cache_f32 = 0;
                nb += kv_cache_off_bytes_nv((int64_t)max_ctx * model->layers[l].gqa.kv_dim,
                                             model->layers[l].gqa.head_dim);
            }
        }
        k_cache_bytes = nb;
        fprintf(stderr, "Trunk KV cache: NVFP4 (trained-for format, %lld MB)\n",
                (long long)(k_cache_bytes / (1024 * 1024)));
    } else {
        k_cache_bytes = kv_cache_alloc_size(total_cache_elems);
    }
    /* posix_memalign: the bridge path uses it too, and wubu_model_free
     * releases with wubu_aligned_free -- one allocator, one paired free. */
    if (posix_memalign(&model->gqa_k_cache, 64, k_cache_bytes ? (size_t)k_cache_bytes : 16) != 0)
        model->gqa_k_cache = NULL;
    if (posix_memalign(&model->gqa_v_cache, 64, k_cache_bytes ? (size_t)k_cache_bytes : 16) != 0)
        model->gqa_v_cache = NULL;
    if (!model->gqa_k_cache || !model->gqa_v_cache) {
        fprintf(stderr, "Failed to allocate GQA KV cache (%ld MB)\n", (long)(k_cache_bytes / (1024*1024)));
        goto fail;
    }
    memset(model->gqa_k_cache, 0, k_cache_bytes);
    memset(model->gqa_v_cache, 0, k_cache_bytes);
    model->gqa_cache_len = 0;
    
    return true;
    
fail:
    /* wubu_model_free() owns the gguf_ctx (and its data blob) cleanup. */
    wubu_model_free(model);
    return false;
}

void wubu_model_free(wubu_model_t *model) {
    if (!model) return;
    // Free GPU resources first
#ifdef GPU_SUPPORT
    wubu_model_gpu_free(model);
#endif
    const uint8_t *blob = model->gguf_ctx ? (const uint8_t *)model->gguf_ctx->data_blob : NULL;
    const uint8_t *blob_end = blob && model->gguf_ctx
        ? blob + model->gguf_ctx->data_blob_size : NULL;
#define WUBU_BLOB_OWNED(p) ((p) && blob && (const uint8_t *)(p) >= blob && \
                            (const uint8_t *)(p) < blob_end)
    for (int l = 0; l < model->n_layers; l++) {
        wubu_layer_t *layer = &model->layers[l];
        free(layer->attn_norm_weight);
        free(layer->post_attn_norm_weight);
        free(layer->hc_attn_norm);
        free(layer->hc_attn_down_inject);
        free(layer->hc_attn_up);
        free(layer->hc_ffn_norm);
        free(layer->hc_ffn_down_inject);
        free(layer->hc_ffn_up);
        free(layer->ple_key);
        free(layer->ple_value);
        free(layer->ple_norm_key);
        free(layer->ple_norm_query);
        free(layer->ple_norm_conv);
        free(layer->ple_conv1d);
        wubu_dense_ffn_free(layer->dense_ffn);
        // Free MoE weights (skip if blob-backed)
        if (!layer->moe.load_from_blob) {
            free(layer->moe.ffn_gate_inp);
            free(layer->moe.ffn_gate_exps);
            free(layer->moe.ffn_up_exps);
            free(layer->moe.ffn_down_exps);
            free(layer->moe.ffn_gate_shexp);
            free(layer->moe.ffn_up_shexp);
            free(layer->moe.ffn_down_shexp);
            free(layer->moe.ffn_gate_inp_shexp);
        }
        if (layer->is_ssm) {
            free(layer->ssm.attn_qkv_weight);
            free(layer->ssm.attn_gate_weight);
            free(layer->ssm.ssm_beta_weight);
            free(layer->ssm.ssm_alpha_weight);
            free(layer->ssm.ssm_dt_bias);
            free(layer->ssm.ssm_a);
            free(layer->ssm.ssm_conv1d_weight);
            free(layer->ssm.ssm_norm_weight);
            free(layer->ssm.ssm_out_weight);
        } else {
            /* F32 weights may point directly into the GGUF blob (zero-copy). */
            if (!WUBU_BLOB_OWNED(layer->gqa.attn_q_weight)) free(layer->gqa.attn_q_weight);
            if (!WUBU_BLOB_OWNED(layer->gqa.attn_k_weight)) free(layer->gqa.attn_k_weight);
            if (!WUBU_BLOB_OWNED(layer->gqa.attn_v_weight)) free(layer->gqa.attn_v_weight);
            if (!WUBU_BLOB_OWNED(layer->gqa.attn_output_weight)) free(layer->gqa.attn_output_weight);
            free(layer->gqa.attn_q_norm_weight);
            free(layer->gqa.attn_k_norm_weight);
        }
    }
    free(model->layers);
    free(model->norm_weight);
    free(model->hc_head_norm);
    free(model->hc_head_down);
    free(model->hc_head_up);
    free(model->ple_conv_state);
    if (model->ple_ctx) gguf_close(model->ple_ctx);
    free(model->token_embd);
    free(model->output_weight);
    free(model->ssm_states);
    free(model->ssm_states_saved);  // frees both ssm_states_saved and conv_states_saved (same alloc)
    wubu_aligned_free(model->gqa_k_cache);
    wubu_aligned_free(model->gqa_v_cache);
    wubu_mtp_free(&model->mtp);
    if (model->gguf_ctx) {
        gguf_close(model->gguf_ctx);
        model->gguf_ctx = NULL;
    }
    memset(model, 0, sizeof(*model));
}

static double wall_time(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

// ========== Forward Pass ==========

/* One-token embedding lookup for tools that drive forward_from_embd
 * themselves (gen_text). Handles the eager-f32 and quantized-lazy paths;
 * the raw embedding-file path stays with the caller (it owns the FILE*).
 * Returns 1 on success, 0 if no embedding source is available. */
int wubu_model_embed_token(const wubu_model_t *model, int token_id, float *out)
{
    const int D = model->d_model;
    if (token_id < 0 || token_id >= model->vocab_size) token_id = 0;
    if (model->token_embd) {
        memcpy(out, model->token_embd + (int64_t)token_id * D, (size_t)D * sizeof(float));
        return 1;
    }
    if (model->token_embd_q && model->gguf_ctx) {
        gguf_tensor_info *t = gguf_find_tensor(model->gguf_ctx, "token_embd.weight");
        if (t) {
            int64_t stride = gguf_raw_size(t->ggml_type, D);
            gguf_dequantize(model->token_embd_q + (size_t)token_id * stride,
                            model->token_embd_type, D, out);
            return 1;
        }
    }
    return 0;
}

/* PLE (per-layer n-gram embedding): adds gated+conv n-gram embedding into
 * the HC streams at ple layers, mirroring llama qwen4exp build_ple:
 * emb = gathered table rows (ngram-hashed); gate per stream from
 * key·query signed-sqrt sigmoid; value broadcast; grouped norm; dilated
 * depthwise conv over time with persistent history. Token ids come from
 * model->ple_tokens (set by wubu_model_forward / generation loops). */
static void wubu_grouped_norm_hc(const float *x, const float *gamma, float *out,
                                 int n_embd, int hc) {
    for (int s = 0; s < hc; s++) {
        const float *xs_ = x + (size_t)s * n_embd;
        double ss = 0.0;
        for (int i = 0; i < n_embd; i++) ss += (double)xs_[i] * xs_[i];
        const float inv = 1.0f / sqrtf((float)(ss / (double)n_embd) + 1e-6f);
        for (int i = 0; i < n_embd; i++)
            out[(size_t)s * n_embd + i] = xs_[i] * inv * gamma[(size_t)s * n_embd + i];
    }
}

static void wubu_model_apply_ple(wubu_model_t *model, wubu_layer_t *layer,
                                 float *xs, int N) {
    if (!model->ple_tokens || !model->ple_table || !model->ple_conv_state) return;
    const int D = model->d_model, HC = model->hc_count, HD = HC * D;
    const int NG = model->ple_ngram, NH = model->ple_n_heads, PG = model->ple_heads_per_gram;
    const int KERN = model->ple_conv_kernel, HIST = (KERN - 1) * NG;
    const int ED = NH * model->ple_head_dim;
    float *emb = (float *)malloc((size_t)ED * sizeof(float));
    float *key = (float *)malloc((size_t)HD * sizeof(float));
    float *keyn = (float *)malloc((size_t)HD * sizeof(float));
    float *query = (float *)malloc((size_t)HD * sizeof(float));
    float *value = (float *)malloc((size_t)D * sizeof(float));
    float *gated = (float *)malloc((size_t)HD * sizeof(float));
    float *normed = (float *)malloc((size_t)HD * sizeof(float));
    float *histbuf = (float *)malloc((size_t)(HIST + N) * HD * sizeof(float));
    if (!emb || !key || !keyn || !query || !value || !gated || !normed || !histbuf) {
        free(emb); free(key); free(keyn); free(query); free(value);
        free(gated); free(normed); free(histbuf);
        fprintf(stderr, "PLE forward: allocation failed\n");
        return;
    }
    memcpy(histbuf, model->ple_conv_state, (size_t)HIST * HD * sizeof(float));
    for (int n = 0; n < N; n++) {
        int64_t ctx_tok[4] = {0, 0, 0, 0};
        ctx_tok[0] = model->ple_tokens[n];
        int cut = 0;
        for (int s = 1; s < NG && s < 4; s++) {
            int64_t t;
            if (n - s >= 0) t = model->ple_tokens[n - s];
            else if (2 + (n - s) >= 0 && 2 + (n - s) < 2) t = model->ple_prev[2 + (n - s)];
            else t = model->ple_eos;
            cut = cut || t < 0 || t == model->ple_eos;
            ctx_tok[s] = cut ? model->ple_eos : t;
        }
        for (int nn = 2; nn <= NG; nn++) {
            uint64_t mixed = (uint64_t)ctx_tok[0] * model->ple_mult[0];
            for (int j = 1; j < nn; j++)
                mixed ^= (uint64_t)ctx_tok[j] * model->ple_mult[j];
            const int base = (nn - 2) * PG;
            for (int g = 0; g < PG; g++) {
                const int h = base + g;
                if (h < 0 || h >= NH || model->ple_head_vocab[h] <= 0) continue;
                int64_t row = (int64_t)(mixed % (uint64_t)model->ple_head_vocab[h]) +
                              model->ple_head_offsets[h];
                gguf_dequantize(model->ple_table + (size_t)row * model->ple_table_stride,
                                model->ple_table_type, model->ple_head_dim,
                                emb + (size_t)h * model->ple_head_dim);
            }
        }
        for (int c = 0; c < HD; c++) {
            const float *wrow = layer->ple_key + (size_t)c * D;
            float acc = 0.0f;
            for (int j = 0; j < ED; j++) acc += wrow[j] * emb[j];
            key[c] = acc;
        }
        wubu_grouped_norm_hc(key, layer->ple_norm_key, keyn, D, HC);
        wubu_grouped_norm_hc(xs + (size_t)n * HD, layer->ple_norm_query, query, D, HC);
        for (int v = 0; v < D; v++) {
            const float *wrow = layer->ple_value + (size_t)v * D;
            float acc = 0.0f;
            for (int j = 0; j < ED; j++) acc += wrow[j] * emb[j];
            value[v] = acc;
        }
        const float inv_sqrt_d = 1.0f / sqrtf((float)D);
        for (int s = 0; s < HC; s++) {
            float dot = 0.0f;
            for (int i = 0; i < D; i++)
                dot += keyn[(size_t)s * D + i] * query[(size_t)s * D + i];
            float sv = dot * inv_sqrt_d;
            float mag = sqrtf(fabsf(sv) < 1e-6f ? 1e-6f : fabsf(sv));
            float gate = 1.0f / (1.0f + expf(-(sv < 0 ? -mag : mag)));
            for (int i = 0; i < D; i++)
                gated[(size_t)s * D + i] = value[i] * gate;
        }
        wubu_grouped_norm_hc(gated, layer->ple_norm_conv, normed, D, HC);
        memcpy(histbuf + (size_t)(HIST + n) * HD, normed, (size_t)HD * sizeof(float));
        float *xst = xs + (size_t)n * HD;
        for (int c = 0; c < HD; c++) {
            float acc = 0.0f;
            for (int k = 0; k < KERN; k++) {
                int src = (HIST + n) - (KERN - 1 - k) * NG;
                acc += layer->ple_conv1d[(size_t)c * KERN + k] * histbuf[(size_t)src * HD + c];
            }
            float silu_v = acc / (1.0f + expf(-acc));
            xst[c] += gated[c] + silu_v;
        }
    }
    memcpy(model->ple_conv_state, histbuf + (size_t)N * HD, (size_t)HIST * HD * sizeof(float));
    if (N >= 2) {
        model->ple_prev[0] = model->ple_tokens[N - 2];
        model->ple_prev[1] = model->ple_tokens[N - 1];
    } else if (N == 1) {
        model->ple_prev[0] = model->ple_prev[1];
        model->ple_prev[1] = model->ple_tokens[0];
    }
    free(emb); free(key); free(keyn); free(query); free(value);
    free(gated); free(normed); free(histbuf);
}

void wubu_model_forward_from_embd(wubu_model_t *model,
                                  const float *embeddings, int B, int T,
                                  float *logits) {
    const int N = B * T;
    
    // Allocate residual stream + reusable buffers (avoids 160 mallocs per forward)
    float *x = (float *)malloc(N * model->d_model * sizeof(float));
    memcpy(x, embeddings, N * model->d_model * sizeof(float));
    float *normed = (float *)malloc(N * model->d_model * sizeof(float));
    float *attn_out = (float *)malloc(N * model->d_model * sizeof(float));
    float *normed2 = (float *)malloc(N * model->d_model * sizeof(float));
    float *ffn_out = (float *)malloc(N * model->d_model * sizeof(float));
    int *prev_experts = (int *)malloc(N * N_ACTIVE_EXPTS * sizeof(int));
    int have_prev_experts = 0;

    /* Hyper-connections (qwen4exp): residual state is [N][hc][d_model],
     * initialized as hc identical copies of the embedding (llama
     * repeat_4d). Sublayer input = hc_mix(streams), output folded back
     * by hc_combine. PLE injection at ple layers via wubu_model_apply_ple. */
    int use_hc = model->hc_count > 1;
    const int HCn = model->hc_count;
    const int HClr = model->hc_low_rank;
    float *xs = NULL, *hc_scratch = NULL, *inject_attn = NULL, *inject_ffn = NULL;
    if (use_hc) {
        xs = (float *)malloc((size_t)N * HCn * model->d_model * sizeof(float));
        inject_attn = (float *)malloc((size_t)N * HCn * sizeof(float));
        inject_ffn = (float *)malloc((size_t)N * HCn * sizeof(float));
        hc_scratch = (float *)malloc((size_t)(2 * HCn * model->d_model + 2 * HClr + HCn) * sizeof(float));
        if (!xs || !inject_attn || !inject_ffn || !hc_scratch) {
            fprintf(stderr, "HC forward: allocation failed\n");
            free(xs); free(inject_attn); free(inject_ffn); free(hc_scratch);
            free(x); free(normed); free(attn_out); free(normed2); free(ffn_out);
            free(prev_experts);
            return;
        }
        for (int n = 0; n < N; n++)
            for (int s = 0; s < HCn; s++)
                memcpy(xs + ((size_t)n * HCn + s) * model->d_model,
                       embeddings + (size_t)n * model->d_model,
                       model->d_model * sizeof(float));
        if (getenv("DUMP_HC_DIR")) {
            char fname[512];
            snprintf(fname, sizeof(fname), "%s/hc_init.bin", getenv("DUMP_HC_DIR"));
            FILE *df = fopen(fname, "wb");
            if (df) { fwrite(xs, sizeof(float), (size_t)N * HCn * model->d_model, df); fclose(df); }
        }
    }
    
    // Per-layer GQA debug counter (env var filters which GQA layer to dump)
    int gqa_debug_layer = -1;
    const char *gqa_debug_env = getenv("DUMP_GQA_LAYER");
    if (gqa_debug_env) gqa_debug_layer = atoi(gqa_debug_env);
    int gqa_layer_idx = 0;  // which GQA layer across the model (0,1,2,...)
    
    // Layer loop
    for (int l = 0; l < model->n_layers; l++) {
        wubu_layer_t *layer = &model->layers[l];
        
        // DEBUG: dump hidden after each layer
        static int dump_layer = -1;
        const char *dl_env = getenv("DUMP_LAYER");
        if (dl_env) dump_layer = atoi(dl_env);
        if (l == dump_layer) {
            FILE *f = fopen("/tmp/debug_hidden_before_l.bin", "wb");
            if (f) { fwrite(x, sizeof(float), N * model->d_model, f); fclose(f); }
        }
        
        // Pre-attention norm (or HC pre-mix in hyper-connection mode)
        if (use_hc) {
            /* PLE injection at ple layers, before the attn pre-mix (llama:
             * res_hc = build_ple(...); then build_hc_mix). */
            for (int pi = 0; pi < model->n_ple_layers; pi++) {
                if (model->ple_layers[pi] == l) {
                    wubu_model_apply_ple(model, layer, xs, N);
                    break;
                }
            }
            for (int n = 0; n < N; n++) {
                if (!wubu_hc_mix(xs + (size_t)n * HCn * model->d_model,
                                 layer->hc_attn_norm, layer->hc_attn_down_inject,
                                 layer->hc_attn_up,
                                 normed + (size_t)n * model->d_model,
                                 inject_attn + (size_t)n * HCn, hc_scratch,
                                 model->d_model, HCn, HClr, 1e-6f)) {
                    fprintf(stderr, "HC attn mix failed at layer %d\n", l);
                    free(xs); free(hc_scratch); free(inject_attn); free(inject_ffn);
                    free(x); free(normed); free(attn_out); free(normed2); free(ffn_out);
                    free(prev_experts);
                    return;
                }
            }
        } else {
            wubu_rms_norm(B, T, model->d_model, x, layer->attn_norm_weight, 1e-6f, normed);
        }
        if (use_hc && getenv("DUMP_HC_DIR")) {
            char fname[512];
            snprintf(fname, sizeof(fname), "%s/mixed_attn_%d.bin", getenv("DUMP_HC_DIR"), l);
            FILE *df = fopen(fname, "wb");
            if (df) { fwrite(normed, sizeof(float), N * model->d_model, df); fclose(df); }
        }
        
        // Expert prefetch: if previous layer had MoE, prefetch this layer's expert weights
        // Uses the previous layer's selected expert indices (experts tend to persist across layers)
        // Strides through full weight data to L3 cache, not just first 256 bytes to L1
        if (have_prev_experts && l > 0 && layer->moe.loaded && layer->moe.ffn_gate_exps_q) {
            wubu_layer_t *prev = &model->layers[l-1];
            if (prev->moe.loaded) {
                int64_t gate_bytes = gguf_raw_size(layer->moe.ffn_gate_exps_q_type, (int64_t)model->d_model * D_FF);
                int64_t up_bytes   = gguf_raw_size(layer->moe.ffn_up_exps_q_type,   (int64_t)model->d_model * D_FF);
                int64_t down_bytes = gguf_raw_size(layer->moe.ffn_down_exps_q_type, (int64_t)D_FF * model->d_model);
                const int64_t P_STRIDE = WUBU_MODEL_PREFETCH_STRIDE;  /* 4 cache lines per prefetch */
                for (int k = 0; k < N_ACTIVE_EXPTS; k++) {
                    int e = prev_experts[k];
                    if (e < 0 || e >= N_EXPERTS) continue;
                    const uint8_t *g = layer->moe.ffn_gate_exps_q + (int64_t)e * gate_bytes;
                    const uint8_t *u = layer->moe.ffn_up_exps_q   + (int64_t)e * up_bytes;
                    const uint8_t *d = layer->moe.ffn_down_exps_q + (int64_t)e * down_bytes;
                    // Stride through full weight: ~264KB per gate/up, ~392KB per down
                    // Total ~920KB per expert, 7.4MB for 8 experts → L3
                    for (int64_t off = 0; off < gate_bytes; off += P_STRIDE) {
                        WUBU_PREFETCH(g + off, 1);
                    }
                    for (int64_t off = 0; off < up_bytes; off += P_STRIDE) {
                        WUBU_PREFETCH(u + off, 3);
                    }
                    for (int64_t off = 0; off < down_bytes; off += P_STRIDE) {
                        WUBU_PREFETCH(d + off, 3);
                    }
                }
            }
        }
        
        double t0 = wall_time();
        
        if (layer->is_ssm) {
            float *ssm_state = model->ssm_states + l * SSM_V_HEADS * SSM_D_STATE * SSM_D_STATE;
            float *conv_state = model->conv_states + l * (CONV_KERNEL - 1) * CONV_DIM;
#ifdef GPU_SUPPORT
            if (model->gpu_ctx && N > 1) {
                // Full GPU SSM forward for prefill (N>1): avoids per-token H2D/D2H
                int gpu_ok = wubu_model_gpu_ssm_forward_full(model, l, normed, N, attn_out);
                if (!gpu_ok) {
                    // Fallback: GPU projections + CPU conv/norm/recurrence
                    float *gpu_qkv = (float*)malloc(sizeof(float) * N * CONV_DIM);
                    float *gpu_z = (float*)malloc(sizeof(float) * N * VALUE_DIM);
                    int alloc_ok = (gpu_qkv && gpu_z);
                    if (alloc_ok) {
                        // Batched SSM projection in chunk_sz sub-batches
                        // (device scratch is one chunk; see ssm_project).
                        // On failure fall back to full CPU projections —
                        // never feed zero/garbage qkv/z to the recurrence.
                        int proj_ok = wubu_model_gpu_ssm_project(model, l,
                            normed, N,
                            gpu_qkv, gpu_z, NULL);
                        if (proj_ok) {
                            // Set GPU recurrence pointers so wubu_ssm_forward uses GPU
                            wubu_gpu_set_ssm_hybrid(model->gpu_ctx, l, &layer->ssm);
                            wubu_ssm_forward(normed, B, T, &layer->ssm,
                                ssm_state, conv_state, attn_out, gpu_qkv, gpu_z, NULL);
                            // Clear GPU pointers to avoid stale state
                            layer->ssm.gpu_ssm_state = NULL;
                            layer->ssm.gpu_stream    = NULL;
                        } else {
                            wubu_ssm_forward(normed, B, T, &layer->ssm,
                                ssm_state, conv_state, attn_out, NULL, NULL, NULL);
                        }
                    } else {
                        // Allocation failed, fall back to CPU
                        wubu_ssm_forward(normed, B, T, &layer->ssm,
                            ssm_state, conv_state, attn_out, NULL, NULL, NULL);
                    }
                    free(gpu_qkv);
                    free(gpu_z);
                }
                // Sync CPU→GPU state after hybrid prefill, so forward_full
                // decode uses correct accumulated state for subsequent tokens
                if (gpu_ok) {
                    // forward_full succeeded — GPU state already correct, no sync needed
                } else {
                    wubu_gpu_sync_ssm_state_to_gpu(model->gpu_ctx, l,
                        ssm_state, conv_state);
                }
            } else if (model->gpu_ctx) {
                // N==1 decode: hybrid only. forward_full's C==1 path faults
                // on d_x upload (illegal memory access, poisons context) —
                // registered in GAP-REGISTER.md G6 remainder.
                wubu_gpu_sync_ssm_state_to_gpu(model->gpu_ctx, l,
                    ssm_state, conv_state);
                wubu_gpu_set_ssm_hybrid(model->gpu_ctx, l, &layer->ssm);
                wubu_ssm_forward(normed, B, T, &layer->ssm,
                    ssm_state, conv_state, attn_out, NULL, NULL, NULL);
                if (!getenv("FORCE_CPU_SSM")) {
                    /* GPU recurrence updated GPU state only; mirror it back
                     * or next token's CPU->GPU sync rewinds the state. */
                    wubu_gpu_sync_ssm_only_to_cpu(model->gpu_ctx, l, ssm_state);
                }
                layer->ssm.gpu_ssm_state = NULL;
                layer->ssm.gpu_stream    = NULL;
            } else
#endif
            {
                wubu_ssm_forward(normed, B, T, &layer->ssm,
                    ssm_state, conv_state, attn_out, NULL, NULL, NULL);
            }
        } else {
#ifdef GPU_SUPPORT
            if (model->gpu_ctx) {
                // Use cached GQA layer index to check if GPU attention is beneficial
                int gqa_use_gpu = 0;
                /* GPU for ALL N incl. decode: prefill writes KV to the GPU
                 * cache; CPU GQA decode would attend over its own empty
                 * CPU cache (proven 2026-12-06: decode repeated token 561). */
                gqa_use_gpu = 1;
                if (gqa_use_gpu) {
                    // Batched GQA: process all tokens at once (avoids N*H2D/D2H overhead)
                    int chunk_sz = wubu_model_gpu_chunk_sz(model);
                    if (N <= chunk_sz) {
                        wubu_model_gpu_gqa_forward(model, l, normed, N, attn_out);
                    } else {
                        // N exceeds GPU scratch chunk size — process in sub-batches
                        int remaining = N, offset = 0;
                        while (remaining > 0) {
                            int c = remaining < chunk_sz ? remaining : chunk_sz;
                            wubu_model_gpu_gqa_forward(model, l,
                                normed + offset * model->d_model, c,
                                attn_out + offset * model->d_model);
                            offset += c;
                            remaining -= c;
                        }
                    }
                    goto gqa_done;
                }
            }
#endif
            {  // CPU GQA forward with KV cache
            int l_gqa = 0;  // GQA layer index among GQA layers
            // Count GQA layers up to current to index into cache
            for (int li = 0; li < l; li++) {
                if (!model->layers[li].is_ssm) l_gqa++;
            }
            // Set DUMP_GQA_PREFIX for targeted layer debugging
            const char *gqa_debug_layer_str = getenv("DUMP_GQA_LAYER");
            int gqa_debug_target = gqa_debug_layer_str ? atoi(gqa_debug_layer_str) : -1;
            char prefix_buf[64];
            int is_debug_layer = (gqa_debug_target >= 0 && l == gqa_debug_target);
            if (is_debug_layer) {
                snprintf(prefix_buf, sizeof(prefix_buf), "L%d_gqa%d_N%d", l, l_gqa, T);
                setenv("DUMP_GQA_PREFIX", prefix_buf, 1);
            } else {
                setenv("DUMP_GQA_PREFIX", "", 1);
            }
            // Compute per-layer KV cache offset using actual kv_dim for each GQA layer
            int64_t layer_cache_elems = 0;
            int gqa_idx2 = 0;
            for (int li = 0; li < l; li++) {
                if (!model->layers[li].is_ssm) {
                    if (gqa_idx2 == l_gqa) break;
                    layer_cache_elems += (int64_t)model->gqa_max_ctx * model->layers[li].gqa.kv_dim;
                    gqa_idx2++;
                }
            }
            int kv_dim = layer->gqa.kv_dim;
            int64_t layer_cache_off = layer_cache_elems;
            const int64_t lay_off_b = model->trunk_cache_nvfp4
                ? kv_cache_off_bytes_nv(layer_cache_off, layer->gqa.head_dim)
                : kv_cache_alloc_size(layer_cache_off);
            const int64_t pos_off_b = model->trunk_cache_nvfp4
                ? kv_cache_off_bytes_nv((int64_t)model->gqa_cache_len * kv_dim, layer->gqa.head_dim)
                : kv_cache_alloc_size((int64_t)model->gqa_cache_len * kv_dim);
            void *k_cache = (uint8_t *)model->gqa_k_cache + lay_off_b;
            void *v_cache = (uint8_t *)model->gqa_v_cache + lay_off_b;
            void *k_out = (model->gqa_cache_len > 0) ?
                ((uint8_t *)k_cache + pos_off_b) : NULL;
            void *v_out = (model->gqa_cache_len > 0) ?
                ((uint8_t *)v_cache + pos_off_b) : NULL;
            const void *k_in = (model->gqa_cache_len > 0) ? k_cache : NULL;
            const void *v_in = (model->gqa_cache_len > 0) ? v_cache : NULL;
            // For prefill (first call, any T): store to cache position 0.
            // (T==1 first call previously left k_out NULL and never wrote
            // position 0 -- found via EDIT_BATCHTEST prime=1 divergence.)
            if (model->gqa_cache_len == 0) {
                k_out = k_cache;
                v_out = v_cache;
                k_in = NULL; v_in = NULL;
            }
            wubu_gqa_forward(normed, B, T, &layer->gqa, model->d_model, attn_out,
                             k_in, v_in, model->gqa_cache_len,
                             k_out, v_out,
                             layer->gqa.head_dim, layer->gqa.q_heads, layer->gqa.kv_heads);
            gqa_layer_idx++;
            }  // close CPU GQA block
        gqa_done:
        }  // close else block (non-SSM)
        
        double t1 = wall_time();
        if (getenv("PROFILE") && l < 3) {
            fprintf(stderr, "  L%d %s attn: %.3fms\n", l, layer->is_ssm ? "SSM" : "GQA", (t1 - t0) * 1000.0);
        }
        
        // NaN check: find exact index of first NaN
        int nan_idx = -1;
        for (int i = 0; i < N * model->d_model; i++) {
            if (isnan(attn_out[i])) { nan_idx = i; break; }
        }
        if (nan_idx >= 0) {
            int t = nan_idx / model->d_model;
            int d = nan_idx % model->d_model;
            printf("  L%d (%s) *** NaN at [t=%d,d=%d] val=%+.4e prev=%+.4e next=%+.4e\n",
                   l, layer->is_ssm ? "SSM" : "GQA",
                   t, d, attn_out[nan_idx],
                   nan_idx > 0 ? (double)attn_out[nan_idx-1] : 0.0,
                   nan_idx+1 < N*model->d_model ? (double)attn_out[nan_idx+1] : 0.0);
        }
        
        // Residual: x = x + attn_out (or HC combine into the streams)
        if (use_hc) {
            for (int n = 0; n < N; n++)
                wubu_hc_combine(xs + (size_t)n * HCn * model->d_model,
                                attn_out + (size_t)n * model->d_model,
                                inject_attn + (size_t)n * HCn,
                                xs + (size_t)n * HCn * model->d_model,
                                model->d_model, HCn);
        } else {
            #pragma omp parallel for if(N * model->d_model > 500000)
            for (int i = 0; i < N * model->d_model; i++) x[i] += attn_out[i];
        }
        
        // Post-attention RMSNorm (or HC FFN pre-mix)
        if (use_hc) {
            for (int n = 0; n < N; n++) {
                if (!wubu_hc_mix(xs + (size_t)n * HCn * model->d_model,
                                 layer->hc_ffn_norm, layer->hc_ffn_down_inject,
                                 layer->hc_ffn_up,
                                 normed2 + (size_t)n * model->d_model,
                                 inject_ffn + (size_t)n * HCn, hc_scratch,
                                 model->d_model, HCn, HClr, 1e-6f)) {
                    fprintf(stderr, "HC ffn mix failed at layer %d\n", l);
                    free(xs); free(hc_scratch); free(inject_attn); free(inject_ffn);
                    free(x); free(normed); free(attn_out); free(normed2); free(ffn_out);
                    free(prev_experts);
                    return;
                }
            }
        } else {
            wubu_rms_norm(B, T, model->d_model, x, layer->post_attn_norm_weight, 1e-6f, normed2);
        }
        if (use_hc && getenv("DUMP_HC_DIR")) {
            char fname[512];
            snprintf(fname, sizeof(fname), "%s/mixed_ffn_%d.bin", getenv("DUMP_HC_DIR"), l);
            FILE *df = fopen(fname, "wb");
            if (df) { fwrite(normed2, sizeof(float), N * model->d_model, df); fclose(df); }
        }
        
        // MoE (FFN) forward — use quantized path when available
        double t_moe0 = wall_time();
        if (layer->moe.loaded && model->enable_moe &&
            (model->moe_max_layers == 0 || l < model->moe_max_layers)) {
            // Quantized path: also save selected expert indices for next-layer prefetch
            // GPU MoE (disabled by FORCE_CPU_MOE env var for debug)
#ifdef GPU_SUPPORT
            if (model->gpu_ctx && !getenv("FORCE_CPU_MOE")) {
                layer->moe.gpu_ctx = (void *)model;
            }
#endif
            wubu_moe_forward(normed2, B, T, &layer->moe, ffn_out, have_prev_experts ? prev_experts : NULL,
                             model->n_active_experts, model->n_experts, model->d_model, model->d_ff);
            have_prev_experts = 1;
#ifdef GPU_SUPPORT
            layer->moe.gpu_ctx = NULL;  // reset after use
#endif
        } else if (model->enable_moe && model->gguf_ctx &&
                   (model->moe_max_layers == 0 || l < model->moe_max_layers)) {
            // Fallback: F32 dequant path
            if (wubu_moe_load_layer(model->gguf_ctx, l, &layer->moe, model->d_model, model->d_ff, model->n_experts)) {
                wubu_moe_forward(normed2, B, T, &layer->moe, ffn_out, NULL,
                                 model->n_active_experts, model->n_experts, model->d_model, model->d_ff);
                wubu_moe_free_layer(&layer->moe);
            } else {
                memcpy(ffn_out, normed2, N * model->d_model * sizeof(float));
            }
        } else if (layer->dense_ffn && wubu_dense_ffn_ready(layer->dense_ffn)) {
            /* Dense SwiGLU FFN for llama/qwen/mistral/phi blocks. */
            for (int i = 0; i < N; i++) {
                wubu_dense_ffn_forward(layer->dense_ffn,
                    normed2 + (size_t)i * model->d_model,
                    ffn_out + (size_t)i * model->d_model);
            }
        } else {
            // Pass-through when neither MoE nor dense FFN is available
            memcpy(ffn_out, normed2, N * model->d_model * sizeof(float));
        }
        
        double t_moe1 = wall_time();
        if (getenv("DUMP_HC_DIR")) {
            char fname[512];
            snprintf(fname, sizeof(fname), "%s/ffnout_%d.bin", getenv("DUMP_HC_DIR"), l);
            FILE *df = fopen(fname, "wb");
            if (df) { fwrite(ffn_out, sizeof(float), N * model->d_model, df); fclose(df); }
        }
        if (getenv("PROFILE") && l < 3) {
            fprintf(stderr, "  L%d MoE: %.3fms\n", l, (t_moe1 - t_moe0) * 1000.0);
        }
        
        // Residual: x = x + ffn_out (or HC combine into the streams)
        if (use_hc) {
            for (int n = 0; n < N; n++)
                wubu_hc_combine(xs + (size_t)n * HCn * model->d_model,
                                ffn_out + (size_t)n * model->d_model,
                                inject_ffn + (size_t)n * HCn,
                                xs + (size_t)n * HCn * model->d_model,
                                model->d_model, HCn);
        } else {
            #pragma omp parallel for if(N * model->d_model > 500000)
            for (int i = 0; i < N * model->d_model; i++) x[i] += ffn_out[i];
        }
        
        // Dump per-layer hidden state (post-MoE residual = next layer's input)
        const char *dump_dir = getenv("DUMP_LAYER_DIR");
        if (dump_dir) {
            char fname[512];
            snprintf(fname, sizeof(fname), "%s/our_layer_%d.bin", dump_dir, l);
            FILE *df = fopen(fname, "wb");
            if (df) {
                if (use_hc)
                    fwrite(xs, sizeof(float), (size_t)N * HCn * model->d_model, df);
                else
                    fwrite(x, sizeof(float), N * model->d_model, df);
                fclose(df);
            }
        }
    }
    
    // Update KV cache length after processing all layers
    model->gqa_cache_len += T;

    // Save last hidden state for MTP speculative decode (if requested)
    // Captures BEFORE final RMSNorm — MTP head receives raw layer 39 output
    if (model->save_all_hidden && N > 0 && use_hc) {
        memcpy(model->save_all_hidden, xs, (size_t)N * HCn * model->d_model * sizeof(float));
    }
    float *save_h = model->save_last_hidden;
    if (save_h && N > 0) {
        if (use_hc) /* caller buffers [d_model*hc] in HC mode (gen_text_mtp sizes by hc_count) */
            memcpy(save_h, xs + (size_t)(N - 1) * HCn * model->d_model, (size_t)HCn * model->d_model * sizeof(float));
        else
            memcpy(save_h, x + (N - 1) * model->d_model, model->d_model * sizeof(float));
    }

    // Final norm (HC head mixer replaces output_norm in HC mode)
    if (use_hc) {
        float *final_normed = (float *)malloc(N * model->d_model * sizeof(float));
        for (int n = 0; n < N; n++) {
            if (!wubu_hc_mix(xs + (size_t)n * HCn * model->d_model,
                             model->hc_head_norm, model->hc_head_down,
                             model->hc_head_up,
                             final_normed + (size_t)n * model->d_model,
                             inject_attn + (size_t)n * HCn, hc_scratch,
                             model->d_model, HCn, HClr, 1e-6f)) {
                fprintf(stderr, "HC head mix failed\n");
                free(final_normed);
                free(xs); free(hc_scratch); free(inject_attn); free(inject_ffn);
                free(x); free(normed); free(attn_out); free(normed2); free(ffn_out);
                free(prev_experts);
                return;
            }
        }
        memcpy(x, final_normed, N * model->d_model * sizeof(float));
        free(final_normed);
    } else if (model->norm_weight) {
        float *final_normed = (float *)malloc(N * model->d_model * sizeof(float));
        wubu_rms_norm(B, T, model->d_model, x, model->norm_weight, 1e-6f, final_normed);
        memcpy(x, final_normed, N * model->d_model * sizeof(float));
        free(final_normed);
    }
    
    // Output projection
    // logits[t, v] = sum_k h[t,k] * output_weight[k, v]
    double t_out0 = wall_time();
    if (model->skip_output_proj) {
        // Copy final hidden states to logits buffer (caller does GPU output proj)
        for (int i = 0; i < N; i++) {
            memcpy(logits + i * model->vocab_size, x + i * model->d_model,
                   model->d_model * sizeof(float));
        }
    } else if (model->output_weight_q && model->output_weight_type != GGML_TYPE_F32) {
        // Q4_K quantized matmul path
        // For decode (N=1), quantized_matmul internal parallelizes across 248320 cols.
        // For prefill (N>1), parallelize across tokens (outer loop).
        // Nested OMP: outer parallel for uses threads for tokens, inner quantized_matmul
        // uses 1 thread per token when nested=off (default) — correct behavior.
        #pragma omp parallel for if(N > 1)
        for (int i = 0; i < N; i++) {
            quantized_matmul(x + i * model->d_model,
                             model->output_weight_q,
                             model->output_weight_type,
                             model->d_model, model->vocab_size, 0,
                             logits + i * model->vocab_size);
        }
        // Compare against F32 SGEMM when output_weight is also loaded
        if (model->output_weight && getenv("VERBOSE_OUTPUT_PROJ")) {
            float *f32_logits = (float *)malloc(N * model->vocab_size * sizeof(float));
            #pragma omp parallel for collapse(2) if(N * model->vocab_size > 100000)
            for (int i = 0; i < N; i++) {
                for (int j = 0; j < model->vocab_size; j++) {
                    const float *h_i = x + i * model->d_model;
                    float *log_i = f32_logits + i * model->vocab_size;
                    double sum = 0.0;
                    for (int k = 0; k < model->d_model; k++)
                        sum += (double)h_i[k] * (double)model->output_weight[j * model->d_model + k];
                    log_i[j] = (float)sum;
                }
            }
            double dot=0, n1=0, n2=0, max_e=0;
            for (int i = 0; i < N * model->vocab_size; i++) {
                dot += (double)logits[i] * (double)f32_logits[i];
                n1  += (double)logits[i] * (double)logits[i];
                n2  += (double)f32_logits[i] * (double)f32_logits[i];
                double e = fabs((double)logits[i] - (double)f32_logits[i]);
                if (e > max_e) max_e = e;
            }
            fprintf(stderr, "  [output proj] cos-sim Q4K vs F32 = %.10f, max_err=%.6f\n",
                    dot / (sqrt(n1) * sqrt(n2)), max_e);
            free(f32_logits);
        }
        double t_out1 = wall_time();
        if (getenv("PROFILE")) {
            fprintf(stderr, "  Output proj: %.3fms\n", (t_out1 - t_out0) * 1000.0);
        }
    } else {
        // Fallback: copy hidden states only (no output weight loaded)
        memcpy(logits, x, N * model->d_model * sizeof(float));
    }
    
    free(x);
    free(normed);
    free(attn_out);
    free(normed2);
    free(ffn_out);
    free(prev_experts);
    free(xs);
    free(hc_scratch);
    free(inject_attn);
    free(inject_ffn);
}

// ========== Forward Pass from Token IDs ==========
void wubu_model_forward(wubu_model_t *model,
                        const int *token_ids, int B, int T,
                        float *logits) {
    const int N = B * T;
    // Simple embedding lookup: use token_embd if available, otherwise use file
    float *embd = (float *)malloc(N * model->d_model * sizeof(float));
    if (!embd) { fprintf(stderr, "wubu_model_forward: alloc failed\n"); return; }

    if (model->token_embd) {
        // In-memory embeddings
        for (int i = 0; i < N; i++) {
            int tok = token_ids[i];
            if (tok < 0 || tok >= model->vocab_size) tok = 0;
            memcpy(embd + i * model->d_model, model->token_embd + tok * model->d_model,
                   model->d_model * sizeof(float));
        }
    } else if (model->use_embedding_file) {
        // Read from embedding file
        const char *emb_path = "data/qwen36_embeddings_c.bin.raw";
        FILE *emb_f = fopen(emb_path, "rb");
        if (emb_f) {
            for (int i = 0; i < N; i++) {
                int tok = token_ids[i];
                if (tok < 0 || tok >= model->vocab_size) tok = 0;
                fseek(emb_f, (long)tok * model->d_model * sizeof(float), SEEK_SET);
                fread(embd + i * model->d_model, sizeof(float), model->d_model, emb_f);
            }
            fclose(emb_f);
        } else {
            fprintf(stderr, "wubu_model_forward: cannot open embedding file\n");
            memset(embd, 0, N * model->d_model * sizeof(float));
        }
    } else if (model->token_embd_q) {
        // Large vocab: dequantize per-token from mmap'd GGUF blob.
        // Row stride = quantized bytes of ONE d_model row (gguf_raw_size);
        // the old raw/n_elems*dims[1] integer-divided to 0 (raw < n_elems
        // for sub-byte quants), so every token read row 0.
        gguf_tensor_info *t_emb = gguf_find_tensor(model->gguf_ctx, "token_embd.weight");
        int bytes_per_token = (int)(model->d_model * sizeof(float));  // default: F32
        if (t_emb) {
            bytes_per_token = (int)gguf_raw_size(t_emb->ggml_type, model->d_model);
        }
        for (int i = 0; i < N; i++) {
            int tok = token_ids[i];
            if (tok < 0 || tok >= model->vocab_size) tok = 0;
            size_t offset = (size_t)tok * bytes_per_token;
            gguf_dequantize(model->token_embd_q + offset,
                             model->token_embd_type, model->d_model, embd + i * model->d_model);
        }
    } else {
        memset(embd, 0, N * model->d_model * sizeof(float));
    }

    model->ple_tokens = token_ids;
    wubu_model_forward_from_embd(model, embd, B, T, logits);
    free(embd);
}

// ========== MTP Head ==========

/* Owned copy of one quantized tensor. Split GGUFs have no mapped blob to
 * point into (pread path), so blk.40's quantized tensors are copied read-side
 * and owned (freed in wubu_mtp_free); single-file models copy too, for one
 * uniform ownership rule. */
static void *mtp_copy_q(gguf_ctx *ctx, gguf_tensor_info *t) {
    int64_t ne = 1;
    for (int d = 0; d < t->n_dims; ++d) ne *= t->dims[d];
    const int64_t nb = gguf_raw_size(t->ggml_type, ne);
    if (nb <= 0) return NULL;
    void *buf = malloc((size_t)nb);
    if (!buf) return NULL;
    if (!gguf_read_raw_tensor(ctx, t, buf)) { free(buf); return NULL; }
    return buf;
}

bool wubu_mtp_load(mtp_head_t *mtp, const char *mtp_gguf_path,
                   gguf_ctx *main_ctx, const uint8_t *main_blob) {
    memset(mtp, 0, sizeof(*mtp));
    (void)main_blob; (void)mtp_gguf_path;

    // Use the already-open main context (same model; blob only when mapped)
    gguf_ctx *ctx = main_ctx;
    if (!ctx) {
        fprintf(stderr, "MTP: no context available\n");
        return false;
    }
    
    // Verify this is an MTP model
    gguf_tensor_info *t = gguf_find_tensor(ctx, "blk.40.nextn.hnorm.weight");
    if (!t) {
        fprintf(stderr, "MTP: no nextn tensors in model (not an MTP model?)\n");
        return false;
    }
    /* nextn.hnorm: flat [D_MODEL] on qwen3next, but [n_embd, hc] on qwen4exp -- ONE gamma per hc stream. The count
     * comes from the tensor: reading D_MODEL floats there would keep stream 0 and silently drop the other three. */
    {
        /* MEASURED from our own GGUF (tools/gguf_nextn_shapes.c): nextn.hnorm is stored FLAT as dims=[8192]
         * with n_dims == 1, not as a 2-D [2048,4]. Upstream declares {n_embd, hc}, so the hc count must be
         * derived from the ELEMENT COUNT, not from a second dimension -- reading dims[1] here yields 1 and
         * would silently keep stream 0 while refusing the hc head later. */
        int64_t elems = (t->n_dims >= 2) ? (int64_t) t->dims[0] * (int64_t) t->dims[1] : (int64_t) t->dims[0];
        int64_t nhc   = (elems % (int64_t) D_MODEL == 0 && elems / (int64_t) D_MODEL > 0)
                        ? elems / (int64_t) D_MODEL : 1;
        int64_t cnt = (int64_t) D_MODEL * nhc;
        mtp->nextn_hnorm = (float *)malloc((size_t) cnt * sizeof(float));
        if (!mtp->nextn_hnorm) goto fail;
        gguf_read_tensor_f32(ctx, t, mtp->nextn_hnorm, cnt);
        mtp->nextn_hc = (int) nhc;
        if (nhc > 1) fprintf(stderr, "MTP: nextn.hnorm is per-stream (hc=%d)\n", (int) nhc);
    }

    t = gguf_find_tensor(ctx, "blk.40.nextn.enorm.weight");
    if (!t) { fprintf(stderr, "MTP: missing enorm\n"); goto fail; }
    mtp->nextn_enorm = (float *)malloc(D_MODEL * sizeof(float));
    gguf_read_tensor_f32(ctx, t, mtp->nextn_enorm, D_MODEL);

    /* Draft output head. qwen3next: flat shared_head_norm. qwen4exp: an hc MIXER (norm/down/up, null injects).
     * Exactly one of the two exists, so neither may be required unconditionally. */
    t = gguf_find_tensor(ctx, "blk.40.nextn.shared_head_norm.weight");
    if (t) {
        mtp->nextn_shared_head_norm = (float *)malloc(D_MODEL * sizeof(float));
        gguf_read_tensor_f32(ctx, t, mtp->nextn_shared_head_norm, D_MODEL);
    } else {
        gguf_tensor_info *tn = gguf_find_tensor(ctx, "blk.40.nextn.hc_head_norm.weight");
        gguf_tensor_info *td = gguf_find_tensor(ctx, "blk.40.nextn.hc_head_down.weight");
        gguf_tensor_info *tu = gguf_find_tensor(ctx, "blk.40.nextn.hc_head_up.weight");
        if (!tn || !td || !tu) {
            fprintf(stderr, "MTP: neither shared_head_norm nor hc_head_{norm,down,up} present\n");
            goto fail;
        }
        /* same flat-storage caveat: hc_head_norm is dims=[8192] with n_dims == 1 */
        int64_t tn_elems = (tn->n_dims >= 2) ? (int64_t) tn->dims[0] * (int64_t) tn->dims[1] : (int64_t) tn->dims[0];
        int64_t hc     = (tn_elems % (int64_t) D_MODEL == 0 && tn_elems / (int64_t) D_MODEL > 0)
                         ? tn_elems / (int64_t) D_MODEL : mtp->nextn_hc;
        int64_t hc_dim = td->dims[0];   /* hc_head_down {hc_dim, hc_lr} */
        int64_t hc_lr  = td->dims[1];
        if (hc <= 1 || hc != mtp->nextn_hc || hc_dim != (int64_t) D_MODEL * hc ||
            tu->dims[0] != hc_lr || tu->dims[1] != hc_dim) {
            fprintf(stderr, "MTP: hc head shape mismatch (hc=%lld/%d hc_dim=%lld hc_lr=%lld up=[%lld,%lld])\n",
                    (long long) hc, mtp->nextn_hc, (long long) hc_dim, (long long) hc_lr,
                    (long long) tu->dims[0], (long long) tu->dims[1]);
            goto fail;
        }
        mtp->nextn_hc_lr        = hc_lr;
        mtp->nextn_hc_head_norm = (float *)malloc((size_t) (D_MODEL * hc) * sizeof(float));
        mtp->nextn_hc_head_down = (float *)malloc((size_t) (hc_dim * hc_lr) * sizeof(float));
        mtp->nextn_hc_head_up   = (float *)malloc((size_t) (hc_dim * hc_lr) * sizeof(float));
        if (!mtp->nextn_hc_head_norm || !mtp->nextn_hc_head_down || !mtp->nextn_hc_head_up) goto fail;
        /* wubu_hc_mix wants the COMBINED [hc_lr+hc][hc_dim] down (inject rows
         * appended); the file stores hc_lr rows only. Build combined here. */
        float *down_plain = (float *)malloc((size_t)(hc_dim * hc_lr) * sizeof(float));
        float *down_comb  = (float *)calloc((size_t)(hc_dim * (hc_lr + hc)), sizeof(float));
        if (!down_plain || !down_comb) { free(down_plain); free(down_comb); goto fail; }
        gguf_read_tensor_f32(ctx, tn, mtp->nextn_hc_head_norm, D_MODEL * hc);
        gguf_read_tensor_f32(ctx, td, down_plain, hc_dim * hc_lr);
        gguf_read_tensor_f32(ctx, tu, mtp->nextn_hc_head_up,   hc_dim * hc_lr);
        memcpy(down_comb, down_plain, (size_t)(hc_dim * hc_lr) * sizeof(float));
        free(down_plain);
        free(mtp->nextn_hc_head_down);
        mtp->nextn_hc_head_down = down_comb;
        fprintf(stderr, "MTP: qwen4exp hyper-connection head loaded (hc=%d hc_lr=%lld)\n",
                (int) hc, (long long) hc_lr);
    }

    /* Head-only probe hook: the remainder of this function binds blk.40's full layer weight set, which needs the
     * whole model path. tools/mtp_q4_probe sets this to assert the HEAD binding without pretending to test the block.
     * Unset in every shipping path, so behaviour there is unchanged. */
    if (getenv("IN2_MTP_HEAD_ONLY")) return true;
    
    // eh_proj weight — dequant Q8_0 to F32 during init for fast SGEMM
    t = gguf_find_tensor(ctx, "blk.40.nextn.eh_proj.weight");
    if (!t) { fprintf(stderr, "MTP: missing eh_proj\n"); goto fail; }
    mtp->nextn_eh_proj_dim = (int64_t)t->dims[0];  // 4096
    int64_t eh_elems = (int64_t)t->dims[0] * (int64_t)t->dims[1];
    mtp->nextn_eh_proj_f32 = (float *)malloc(eh_elems * sizeof(float));
    if (!gguf_read_tensor_f32(ctx, t, mtp->nextn_eh_proj_f32, eh_elems)) {
        fprintf(stderr, "MTP: failed to read eh_proj\n"); goto fail;
    }
    printf("MTP: eh_proj dequantized (%lld x %lld = %lld elems)\n",
           (long long)t->dims[0], (long long)t->dims[1], (long long)eh_elems);
    
    printf("MTP: nextn loaded (hnorm+enorm+eh_proj[%lldx%lld]+shared_head_norm)\n",
           (long long)t->dims[0], (long long)t->dims[1]);
    
    // Load blk.40 layer — use the MTP model's GGAUF for tensor offsets
    // We store pointers into the MTP model's data_blob for MoE and attn weights
    wubu_layer_t *blk40 = &mtp->blk40;
    memset(blk40, 0, sizeof(*blk40));
    blk40->layer_idx = 40;
    blk40->is_ssm = false;  // blk.40 is GQA (every 4th layer)
    
    // Load norms from MTP context (F32)
    // (blob already set above)
    
    /* qwen4exp blk.40 wraps attn/ffn in HC mixes (hc_attn and hc_ffn families);
     * qwen3next blk.40 uses flat attn_norm/post_attention_norm. Load whichever. */
    {
        gguf_tensor_info *tn2 = gguf_find_tensor(ctx, "blk.40.hc_attn_norm.weight");
        if (tn2) {
            gguf_tensor_info *tda = gguf_find_tensor(ctx, "blk.40.hc_attn_down_inject.weight");
            gguf_tensor_info *tua = gguf_find_tensor(ctx, "blk.40.hc_attn_up.weight");
            gguf_tensor_info *tnf = gguf_find_tensor(ctx, "blk.40.hc_ffn_norm.weight");
            gguf_tensor_info *tdf = gguf_find_tensor(ctx, "blk.40.hc_ffn_down_inject.weight");
            gguf_tensor_info *tuf = gguf_find_tensor(ctx, "blk.40.hc_ffn_up.weight");
            if (!tda || !tua || !tnf || !tdf || !tuf) { fprintf(stderr, "MTP: hc mix tensors incomplete\n"); goto fail; }
            const int64_t hcd = (int64_t)D_MODEL * mtp->nextn_hc;
            mtp->hc_attn_lr = tda->dims[1] - mtp->nextn_hc;
            mtp->hc_ffn_lr  = tdf->dims[1] - mtp->nextn_hc;
            mtp->hc_attn_norm = (float *)malloc((size_t)hcd * sizeof(float));
            mtp->hc_ffn_norm  = (float *)malloc((size_t)hcd * sizeof(float));
            mtp->hc_attn_up   = (float *)malloc((size_t)(tda->dims[0] * mtp->hc_attn_lr) * sizeof(float));
            mtp->hc_ffn_up    = (float *)malloc((size_t)(tdf->dims[0] * mtp->hc_ffn_lr) * sizeof(float));
            mtp->hc_attn_down_inject = (float *)malloc((size_t)(tda->dims[0] * tda->dims[1]) * sizeof(float));
            mtp->hc_ffn_down_inject  = (float *)malloc((size_t)(tdf->dims[0] * tdf->dims[1]) * sizeof(float));
            if (!mtp->hc_attn_norm || !mtp->hc_ffn_norm || !mtp->hc_attn_up || !mtp->hc_ffn_up ||
                !mtp->hc_attn_down_inject || !mtp->hc_ffn_down_inject) goto fail;
            gguf_read_tensor_f32(ctx, tn2, mtp->hc_attn_norm, hcd);
            gguf_read_tensor_f32(ctx, tnf, mtp->hc_ffn_norm, hcd);
            gguf_read_tensor_f32(ctx, tua, mtp->hc_attn_up, tda->dims[0] * mtp->hc_attn_lr);
            gguf_read_tensor_f32(ctx, tuf, mtp->hc_ffn_up, tdf->dims[0] * mtp->hc_ffn_lr);
            gguf_read_tensor_f32(ctx, tda, mtp->hc_attn_down_inject, tda->dims[0] * tda->dims[1]);
            gguf_read_tensor_f32(ctx, tdf, mtp->hc_ffn_down_inject, tdf->dims[0] * tdf->dims[1]);
            fprintf(stderr, "MTP: qwen4exp blk.40 HC mixes loaded (attn_lr=%lld ffn_lr=%lld)\n",
                    (long long)mtp->hc_attn_lr, (long long)mtp->hc_ffn_lr);
        } else {
            t = gguf_find_tensor(ctx, "blk.40.attn_norm.weight");
            if (!t) { fprintf(stderr, "MTP: missing attn_norm\n"); goto fail; }
            blk40->attn_norm_weight = (float *)malloc(D_MODEL * sizeof(float));
            gguf_read_tensor_f32(ctx, t, blk40->attn_norm_weight, D_MODEL);
            t = gguf_find_tensor(ctx, "blk.40.post_attention_norm.weight");
            if (!t) { fprintf(stderr, "MTP: missing post_attn_norm\n"); goto fail; }
            blk40->post_attn_norm_weight = (float *)malloc(D_MODEL * sizeof(float));
            gguf_read_tensor_f32(ctx, t, blk40->post_attn_norm_weight, D_MODEL);
        }
    }
    
    // Load GQA weights (all Q5_K — type 13)
    // attn_q.weight [2048, 8192] — Q + gate fused
    t = gguf_find_tensor(ctx, "blk.40.attn_q.weight");
    if (!t) { fprintf(stderr, "MTP: missing attn_q\n"); goto fail; }
    blk40->gqa.attn_q_weight_q = mtp_copy_q(ctx, t); if (!blk40->gqa.attn_q_weight_q) goto fail;
    blk40->gqa.attn_q_weight_type = t->ggml_type;
    
    t = gguf_find_tensor(ctx, "blk.40.attn_k.weight");
    if (!t) { fprintf(stderr, "MTP: missing attn_k\n"); goto fail; }
    blk40->gqa.attn_k_weight_q = mtp_copy_q(ctx, t); if (!blk40->gqa.attn_k_weight_q) goto fail;
    blk40->gqa.attn_k_weight_type = t->ggml_type;
    
    t = gguf_find_tensor(ctx, "blk.40.attn_v.weight");
    if (!t) { fprintf(stderr, "MTP: missing attn_v\n"); goto fail; }
    blk40->gqa.attn_v_weight_q = mtp_copy_q(ctx, t); if (!blk40->gqa.attn_v_weight_q) goto fail;
    blk40->gqa.attn_v_weight_type = t->ggml_type;
    
    t = gguf_find_tensor(ctx, "blk.40.attn_output.weight");
    if (!t) { fprintf(stderr, "MTP: missing attn_output\n"); goto fail; }
    blk40->gqa.attn_output_weight_q = mtp_copy_q(ctx, t); if (!blk40->gqa.attn_output_weight_q) goto fail;
    blk40->gqa.attn_output_weight_type = t->ggml_type;

    /* blk.40 gate is a SEPARATE tensor (attn_q = Q only, 4096 rows); the fused
     * trunk layout does not apply (see wubu_gqa_forward sep_gate branch). */
    t = gguf_find_tensor(ctx, "blk.40.attn_gate.weight");
    if (t) {
        blk40->gqa.attn_gate_weight_q = mtp_copy_q(ctx, t);
        blk40->gqa.attn_gate_weight_type = t->ggml_type;
    }
    blk40->gqa.attn_gate_blocked = getenv("MTP_GATE_BLOCKED") != NULL;   /* default interleaved (llama layout, gate stats trunk-like); env forces blocked */
    blk40->gqa.attn_gate_swapped = getenv("MTP_GATE_SWAP") != NULL;   /* diagnostic: [gate|Q] */
    blk40->gqa.attn_gate_off = getenv("MTP_NOGATE") != NULL;          /* diagnostic: no gate */
    
    // Q/K norms (F32) — size from GGUF tensor shape
    t = gguf_find_tensor(ctx, "blk.40.attn_q_norm.weight");
    if (!t) { fprintf(stderr, "MTP: missing attn_q_norm\n"); goto fail; }
    int mtp_head_dim = (t->n_dims >= 1) ? (int)t->dims[0] : GQA_HEAD_DIM;
    blk40->gqa.head_dim = mtp_head_dim;
    blk40->gqa.attn_q_norm_weight = (float *)malloc(mtp_head_dim * sizeof(float));
    gguf_read_tensor_f32(ctx, t, blk40->gqa.attn_q_norm_weight, mtp_head_dim);
    
    t = gguf_find_tensor(ctx, "blk.40.attn_k_norm.weight");
    if (!t) { fprintf(stderr, "MTP: missing attn_k_norm\n"); goto fail; }
    blk40->gqa.attn_k_norm_weight = (float *)malloc(mtp_head_dim * sizeof(float));
    gguf_read_tensor_f32(ctx, t, blk40->gqa.attn_k_norm_weight, mtp_head_dim);
    blk40->gqa.q_heads = GQA_Q_HEADS;
    blk40->gqa.kv_heads = GQA_KV_HEADS;
    blk40->gqa.q_dim = GQA_Q_HEADS * mtp_head_dim;
    blk40->gqa.kv_dim = GQA_KV_HEADS * mtp_head_dim;
    
    // Load MoE weights (quantized pointers into blob)
    moe_weights_t *moe = &blk40->moe;
    
    t = gguf_find_tensor(ctx, "blk.40.ffn_gate_inp.weight");
    if (t) {
        // BF16 router — dequant to F32 during init
        int64_t n_router = (int64_t)t->dims[0] * t->dims[1];
        moe->ffn_gate_inp = (float *)malloc(n_router * sizeof(float));
        gguf_read_tensor_f32(ctx, t, moe->ffn_gate_inp, n_router);
    }
    
    t = gguf_find_tensor(ctx, "blk.40.ffn_gate_inp_shexp.weight");
    if (t) {
        moe->ffn_gate_inp_shexp = (float *)malloc(D_MODEL * sizeof(float));
        gguf_read_tensor_f32(ctx, t, moe->ffn_gate_inp_shexp, D_MODEL);
    }
    
    // Routed experts: Q2_K (gate, up), Q3_K (down)
    t = gguf_find_tensor(ctx, "blk.40.ffn_gate_exps.weight");
    if (t) { moe->ffn_gate_exps_q = mtp_copy_q(ctx, t); moe->ffn_gate_exps_q_type = t->ggml_type; }
    t = gguf_find_tensor(ctx, "blk.40.ffn_up_exps.weight");
    if (t) { moe->ffn_up_exps_q = mtp_copy_q(ctx, t); moe->ffn_up_exps_q_type = t->ggml_type; }
    t = gguf_find_tensor(ctx, "blk.40.ffn_down_exps.weight");
    if (t) { moe->ffn_down_exps_q = mtp_copy_q(ctx, t); moe->ffn_down_exps_q_type = t->ggml_type; }
    
    // Shared expert: Q5_K (gate, up), Q6_K (down)
    t = gguf_find_tensor(ctx, "blk.40.ffn_gate_shexp.weight");
    if (t) { moe->ffn_gate_shexp_q = mtp_copy_q(ctx, t); moe->ffn_gate_shexp_q_type = t->ggml_type; }
    t = gguf_find_tensor(ctx, "blk.40.ffn_up_shexp.weight");
    if (t) { moe->ffn_up_shexp_q = mtp_copy_q(ctx, t); moe->ffn_up_shexp_q_type = t->ggml_type; }
    t = gguf_find_tensor(ctx, "blk.40.ffn_down_shexp.weight");
    if (t) { moe->ffn_down_shexp_q = mtp_copy_q(ctx, t); moe->ffn_down_shexp_q_type = t->ggml_type; }
    
    // Mark MoE as loaded
    if (moe->ffn_gate_exps_q && moe->ffn_up_exps_q && moe->ffn_down_exps_q) {
        moe->loaded = true;
        moe->load_from_blob = true;
    }
    
    printf("MTP: blk.40 loaded (GQA+MoE: Q5_K/Q2_K/Q3_K/Q6_K)\n");
    
    // Allocate KV cache for blk.40 (per-layer kv_dim)
    int mtp_kv_dim = blk40->gqa.kv_heads * blk40->gqa.head_dim;
    mtp->kv_dim = mtp_kv_dim;
    /* Draft KV cache format: shared Q4_0 quantization measurably poisoned
     * draft attention (ranks exploded with cache_len). Default raw F32
     * (llama draft KV is f16-class); MTP_CACHE=nvfp4 selects NVFP4, the
     * format Qwen4 KV was trained for (vLLM day-0). */
    {
        const char *cf = getenv("MTP_CACHE");
        const int use_nv = !(cf && strcmp(cf, "f32") == 0);   /* NVFP4 default (trained-for); MTP_CACHE=f32 overrides */
        blk40->gqa.cache_nvfp4 = use_nv;
        blk40->gqa.cache_f32 = !use_nv;
        if (use_nv) {
            const size_t rb = wubu_kv_nvfp4_row_bytes(blk40->gqa.head_dim) + 4;
            const size_t pos_bytes = (size_t)(mtp_kv_dim / blk40->gqa.head_dim) * rb;
            mtp->k_cache = (float *)calloc(1, (size_t)GQA_MAX_CTX * pos_bytes);
            mtp->v_cache = (float *)calloc(1, (size_t)GQA_MAX_CTX * pos_bytes);
        } else {
            mtp->k_cache = (float *)calloc((size_t)GQA_MAX_CTX * mtp_kv_dim, sizeof(float));
            mtp->v_cache = (float *)calloc((size_t)GQA_MAX_CTX * mtp_kv_dim, sizeof(float));
        }
    }
    mtp->cache_len = 0;
    
    mtp->loaded = true;
    return true;
    
fail:
    wubu_mtp_free(mtp);
    return false;
}

void wubu_mtp_rewind(mtp_head_t *mtp, int len) {
    if (!mtp) return;
    if (len < 0) len = 0;
    mtp->cache_len = len;
    mtp->res_valid = 0;
}

/* Draft forward. HC path (qwen4exp, llama.cpp graph_mtp): x = trunk streams
 * [d*hc] seeds the chained residual (res_hc); x == NULL continues the chain.
 * Each step: per-stream hnorm, enorm broadcast, eh_proj per stream, hc_mix ->
 * blk40 GQA -> hc_combine, hc_mix -> blk40 MoE -> hc_combine, hc head mix ->
 * output projection. Legacy flat path below for qwen3next heads. */
int wubu_mtp_draft_forward(wubu_model_t *model,
                           const float *x,
                           const float *token_embd, int B,
                           float *logits_out) {
    if (!model->mtp.loaded) return 0;

    mtp_head_t *mtp = &model->mtp;
    wubu_layer_t *blk40 = &mtp->blk40;
    const int vs = model->vocab_size;
    const int d = model->d_model;

    if (mtp->hc_attn_norm) {
        const int hc = mtp->nextn_hc;
        const int dhc = d * hc;
        if (!mtp->res_hc) {
            mtp->res_hc = (float *)malloc((size_t)dhc * sizeof(float));
            if (!mtp->res_hc) return 0;
        }
        if (x) { memcpy(mtp->res_hc, x, (size_t)dhc * sizeof(float)); mtp->res_valid = 1; }
        else if (getenv("MTP_DBG")) {
            double sr0 = 0; for (int i2 = 0; i2 < dhc; i2++) sr0 += (double)mtp->res_hc[i2]*mtp->res_hc[i2];
            double s00 = 0; for (int i2 = 0; i2 < d; i2++) s00 += (double)mtp->res_hc[i2]*mtp->res_hc[i2];
            fprintf(stderr, "MTPDBG chained-entry res_rms=%.3f s0_rms=%.3f first=%.4f\n", sqrt(sr0/dhc), sqrt(s00/d), mtp->res_hc[0]);
        }
        if (!mtp->res_valid) return 0;
        float *res = mtp->res_hc;
        const int lr_max = (int)(mtp->hc_attn_lr > mtp->hc_ffn_lr ? mtp->hc_attn_lr
                               : (mtp->hc_ffn_lr > mtp->nextn_hc_lr ? mtp->hc_ffn_lr : mtp->nextn_hc_lr));
        const size_t scratch_n = (size_t)dhc + (size_t)lr_max + (size_t)hc + (size_t)lr_max + (size_t)dhc;
        float *hn = (float *)malloc((size_t)dhc * sizeof(float));
        float *e_norm = (float *)malloc((size_t)d * sizeof(float));
        float *concat = (float *)malloc((size_t)2 * d * sizeof(float));
        float *mixed = (float *)malloc((size_t)d * sizeof(float));
        float *attn_out = (float *)malloc((size_t)d * sizeof(float));
        float *ffn_out = (float *)malloc((size_t)d * sizeof(float));
        float *normed = (float *)malloc((size_t)d * sizeof(float));
        float *res2 = (float *)malloc((size_t)dhc * sizeof(float));
        float *inject = (float *)malloc((size_t)hc * sizeof(float));
        float *scratch = (float *)malloc(scratch_n * sizeof(float));
        if (!hn || !e_norm || !concat || !mixed || !attn_out || !ffn_out || !normed || !res2 || !inject || !scratch) {
            free(hn); free(e_norm); free(concat); free(mixed); free(attn_out);
            free(ffn_out); free(normed); free(res2); free(inject); free(scratch);
            return 0;
        }
        int bad = 0;
        const int mtp_dbg = getenv("MTP_DBG") != NULL;
        /* MTP_SKIP bitmask (diagnostic): 1=attn 2=moe 4=eh 8=headmix */
        static int mtp_skip = -1;
        if (mtp_skip < 0) { const char *es = getenv("MTP_SKIP"); mtp_skip = es ? atoi(es) : 0; }
        for (int b = 0; b < B && !bad; b++) {
            const float *embd_b = token_embd + (size_t)b * d;
            if (getenv("MTP_DUMP_MIXED") && b == 0 && !x && mtp->cache_len == 1) {
                FILE *fp6 = fopen("/tmp/blk40_embd1.bin", "wb");
                if (fp6) { fwrite(embd_b, sizeof(float), d, fp6); fclose(fp6); }
            }
            float *logits_b = logits_out + (size_t)b * vs;
            static int mtp_hnt = -1, mtp_eht = -1;
            if (mtp_hnt < 0) { mtp_hnt = getenv("MTP_HNT") != NULL; mtp_eht = getenv("MTP_EHT") != NULL; }
            for (int s2 = 0; s2 < hc; ++s2) {
                if (!mtp_hnt) {
                    wubu_rms_norm(1, 1, d, res + (size_t)s2 * d, mtp->nextn_hnorm + (size_t)s2 * d, 1e-6f, hn + (size_t)s2 * d);
                } else {
                    /* interleaved gamma hypothesis: gamma[i*hc+s] */
                    float *gs = hn + (size_t)s2 * d; (void)gs;
                    double ss2 = 0; const float *xs2 = res + (size_t)s2 * d;
                    for (int i2 = 0; i2 < d; i2++) ss2 += (double)xs2[i2]*xs2[i2];
                    const double inv = 1.0 / sqrt(ss2 / d + 1e-6);
                    for (int i2 = 0; i2 < d; i2++) hn[(size_t)s2*d+i2] = (float)(xs2[i2] * inv * mtp->nextn_hnorm[(size_t)i2*hc+s2]);
                }
            }
            wubu_rms_norm(1, 1, d, embd_b, mtp->nextn_enorm, 1e-6f, e_norm);
            if (getenv("MTP_DUMP_MIXED") && b == 0 && x && mtp->cache_len == 0) {
                FILE *fp9 = fopen("/tmp/blk40_resin0.bin", "wb");
                if (fp9) { fwrite(res, sizeof(float), dhc, fp9); fclose(fp9); }
                fp9 = fopen("/tmp/blk40_embd0.bin", "wb");
                if (fp9) { fwrite(embd_b, sizeof(float), d, fp9); fclose(fp9); }
            }
            if (getenv("MTP_DUMP_MIXED") && b == 0 && !x && mtp->cache_len == 1) {
                FILE *fp8 = fopen("/tmp/blk40_hn1.bin", "wb");
                if (fp8) { fwrite(hn, sizeof(float), dhc, fp8); fclose(fp8); }
                fp8 = fopen("/tmp/blk40_resin1.bin", "wb");
                if (fp8) { fwrite(res, sizeof(float), dhc, fp8); fclose(fp8); }
                fp8 = fopen("/tmp/blk40_enorm1.bin", "wb");
                if (fp8) { fwrite(e_norm, sizeof(float), d, fp8); fclose(fp8); }
            }
            const int64_t edim = mtp->nextn_eh_proj_dim;
            if (getenv("MTP_DUMP_MIXED") && b == 0 && !x && mtp->cache_len == 1) {
                double s1 = 0, s2 = 0; const int64_t ne_ = (int64_t)d * edim;
                for (int64_t i2 = 0; i2 < ne_; i2++) { s1 += mtp->nextn_eh_proj_f32[i2]; s2 += (double)mtp->nextn_eh_proj_f32[i2]*mtp->nextn_eh_proj_f32[i2]; }
                fprintf(stderr, "MTPDBG ehbuf edim=%lld sum=%.6f sumsq=%.6f row0=%.6f\n", (long long)edim, s1, s2, mtp->nextn_eh_proj_f32[0]);
            }
            for (int s2 = 0; s2 < hc; ++s2) {
                if (mtp_skip & 16) continue;   /* keep seeded trunk streams (skip eh entirely) */
                if (mtp_skip & 4) { memcpy(res + (size_t)s2 * d, hn + (size_t)s2 * d, (size_t)d * sizeof(float)); continue; }
                memcpy(concat, e_norm, (size_t)d * sizeof(float));
                memcpy(concat + d, hn + (size_t)s2 * d, (size_t)d * sizeof(float));
                for (int j = 0; j < d; ++j) {
                    double sum = 0.0;
                    if (!mtp_eht) {
                        const float *wr = mtp->nextn_eh_proj_f32 + (size_t)j * edim;
                        for (int64_t k = 0; k < edim; ++k) sum += (double)concat[k] * (double)wr[k];
                    } else {
                        for (int64_t k = 0; k < edim; ++k) sum += (double)concat[k] * (double)mtp->nextn_eh_proj_f32[(size_t)k * d + j];
                    }
                    res[(size_t)s2 * d + j] = (float)sum;
                }
            }
            if ((mtp_skip & 4) == 0) { /* eh leg (above) */ }
            /* diagnostic chain-stage saves: hn holds post-eh res (dead after eh);
             * stage1 additionally saves post-attn-combine res into res2-alt below */
            if (getenv("MTP_CHAIN_EHONLY")) memcpy(hn, res, (size_t)dhc * sizeof(float));
            if (mtp_dbg && b == 0) {
                double ss = 0; for (int i2 = 0; i2 < dhc; i2++) ss += (double)res[i2]*res[i2];
                double se = 0; for (int i2 = 0; i2 < d; i2++) se += (double)e_norm[i2]*e_norm[i2];
                double s0 = 0; for (int i2 = 0; i2 < d; i2++) s0 += (double)res[i2]*res[i2];
                fprintf(stderr, "MTPDBG pre-eh res_rms=%.3f s0_rms=%.3f enorm_rms=%.3f\n",
                        sqrt(ss/dhc), sqrt(s0/d), sqrt(se/d));
            }
            if (!wubu_hc_mix(res, mtp->hc_attn_norm, mtp->hc_attn_down_inject, mtp->hc_attn_up,
                             mixed, inject, scratch, d, hc, (int)mtp->hc_attn_lr, 1e-6f)) bad = 101;
            if (getenv("MTP_DUMP_MIXED") && b == 0 && !x && mtp->cache_len == 1) {
                FILE *fp7 = fopen("/tmp/blk40_res_eh1.bin", "wb");
                if (fp7) { fwrite(res, sizeof(float), dhc, fp7); fclose(fp7); }
            }
            if (getenv("MTP_DUMP_MIXED") && b == 0 && mtp->cache_len == 0) {
                FILE *fp = fopen("/tmp/blk40_mixed.bin", "wb");
                if (fp) { fwrite(mixed, sizeof(float), d, fp); fclose(fp); }
                fp = fopen("/tmp/blk40_res_eh.bin", "wb");
                if (fp) { fwrite(res, sizeof(float), dhc, fp); fclose(fp); }
            }
            if (!bad) {
                const int cl_arg = getenv("MTP_NOCACHE") ? 0 : mtp->cache_len + b;   /* diagnostic: self-only attention */
                float *k_out, *v_out;
                if (blk40->gqa.cache_nvfp4) {
                    const size_t pb = (size_t)(mtp->kv_dim / blk40->gqa.head_dim) * (wubu_kv_nvfp4_row_bytes(blk40->gqa.head_dim) + 4);
                    k_out = (float *)((uint8_t *)mtp->k_cache + (size_t)cl_arg * pb);
                    v_out = (float *)((uint8_t *)mtp->v_cache + (size_t)cl_arg * pb);
                } else {
                    k_out = mtp->k_cache + (size_t)cl_arg * mtp->kv_dim;   /* F32 cache: element offsets */
                    v_out = mtp->v_cache + (size_t)cl_arg * mtp->kv_dim;
                }
                if (mtp_skip & 1) memset(attn_out, 0, (size_t)d * sizeof(float));
                else wubu_gqa_forward(mixed, 1, 1, &blk40->gqa, d, attn_out,
                                 mtp->k_cache, mtp->v_cache, cl_arg,
                                 k_out, v_out,
                                 blk40->gqa.head_dim, blk40->gqa.q_heads, blk40->gqa.kv_heads);
                if (!wubu_hc_combine(res, attn_out, inject, res2, d, hc)) bad = 102;
                else {
                    memcpy(res, res2, (size_t)dhc * sizeof(float));
                    if (getenv("MTP_CHAIN_STAGE1")) memcpy(hn, res, (size_t)dhc * sizeof(float));   /* diagnostic: chain := post-attn res */
                    if (mtp_dbg && b == 0) {
                        double sa = 0; for (int i2 = 0; i2 < d; i2++) sa += (double)attn_out[i2]*attn_out[i2];
                        double sm = 0; for (int i2 = 0; i2 < d; i2++) sm += (double)mixed[i2]*mixed[i2];
                        fprintf(stderr, "MTPDBG attn_out_rms=%.3f mixed_attn_rms=%.3f\n", sqrt(sa/d), sqrt(sm/d));
                    }
                    if (getenv("MTP_DUMP_MIXED") && b == 0 && mtp->cache_len == 0) {
                        FILE *fp4 = fopen("/tmp/blk40_inject_attn.bin", "wb");
                        if (fp4) { fwrite(inject, sizeof(float), hc, fp4); fclose(fp4); }
                    }
                    if (!wubu_hc_mix(res, mtp->hc_ffn_norm, mtp->hc_ffn_down_inject, mtp->hc_ffn_up,
                                     mixed, inject, scratch, d, hc, (int)mtp->hc_ffn_lr, 1e-6f)) bad = 103;
                    else {
                        if (mtp_skip & 2) memset(ffn_out, 0, (size_t)d * sizeof(float));
                        else if (blk40->moe.loaded) {
                            wubu_moe_forward(mixed, 1, 1, &blk40->moe, ffn_out, NULL,
                                             model->n_active_experts, model->n_experts, d, model->d_ff);
                        } else {
                            memcpy(ffn_out, mixed, (size_t)d * sizeof(float));
                        }
                        if (!wubu_hc_combine(res, ffn_out, inject, res2, d, hc)) bad = 104;
                        else {
                            memcpy(res, res2, (size_t)dhc * sizeof(float));
                            if (getenv("MTP_DUMP_MIXED") && b == 0 && mtp->cache_len == 0) {
                                FILE *fp3 = fopen("/tmp/blk40_ffn_mixed.bin", "wb");
                                if (fp3) { fwrite(mixed, sizeof(float), d, fp3); fclose(fp3); }
                                fp3 = fopen("/tmp/blk40_ffn_out.bin", "wb");
                                if (fp3) { fwrite(ffn_out, sizeof(float), d, fp3); fclose(fp3); }
                            }
                            if (getenv("MTP_DUMP_MIXED") && b == 0 && mtp->cache_len == 0) {
                                FILE *fp5 = fopen("/tmp/blk40_inject_ffn.bin", "wb");
                                if (fp5) { fwrite(inject, sizeof(float), hc, fp5); fclose(fp5); }
                                fp5 = fopen("/tmp/blk40_res_final.bin", "wb");
                                if (fp5) { fwrite(res, sizeof(float), dhc, fp5); fclose(fp5); }
                            }
                            if (mtp_dbg && b == 0) {
                                double sf = 0; for (int i2 = 0; i2 < d; i2++) sf += (double)ffn_out[i2]*ffn_out[i2];
                                double sr = 0; for (int i2 = 0; i2 < dhc; i2++) sr += (double)res[i2]*res[i2];
                                fprintf(stderr, "MTPDBG ffn_out_rms=%.3f res_final_rms=%.3f\n", sqrt(sf/d), sqrt(sr/dhc));
                            }
                            if (mtp_skip & 32) {
                                /* head-mix bypass: per-stream RMS with head gamma, mean over streams */
                                memset(normed, 0, (size_t)d * sizeof(float));
                                for (int s2 = 0; s2 < hc; ++s2) {
                                    double ss3 = 0; const float *rs = res + (size_t)s2 * d;
                                    for (int i2 = 0; i2 < d; i2++) ss3 += (double)rs[i2]*rs[i2];
                                    const double inv3 = 1.0 / sqrt(ss3 / d + 1e-6);
                                    for (int i2 = 0; i2 < d; i2++) normed[i2] += (float)(rs[i2] * inv3 * mtp->nextn_hc_head_norm[(size_t)s2*d+i2]);
                                }
                                for (int i2 = 0; i2 < d; i2++) normed[i2] /= (float)hc;
                            }
                            else if (!wubu_hc_mix(res, mtp->nextn_hc_head_norm, mtp->nextn_hc_head_down, mtp->nextn_hc_head_up,
                                             normed, NULL, scratch, d, hc, (int)mtp->nextn_hc_lr, 1e-6f)) bad = 105;
                            if (getenv("MTP_DUMP_MIXED") && b == 0 && mtp->cache_len == 0) {
                                FILE *fp10 = fopen("/tmp/blk40_normed0.bin", "wb");
                                if (fp10) { fwrite(normed, sizeof(float), d, fp10); fclose(fp10); }
                            }
                            if (model->output_weight_q) {
                                quantized_matmul(normed, model->output_weight_q, model->output_weight_type,
                                                 d, vs, 0, logits_b);
                            } else {
                                memset(logits_b, 0, (size_t)vs * sizeof(float));
                            }
                        }
                    }
                }
            }
        }
        free(hn); free(e_norm); free(concat); free(mixed); free(attn_out);
        free(ffn_out); free(normed); free(res2); free(inject); free(scratch);
        if (bad) { if (getenv("MTP_DBG")) fprintf(stderr, "MTPDBG draft_forward BAD stage=%d cache_len=%d\n", bad, mtp->cache_len); return 0; }
        if (getenv("MTP_CHAIN_EHONLY") || getenv("MTP_CHAIN_STAGE1")) memcpy(mtp->res_hc, hn, (size_t)dhc * sizeof(float));
        mtp->cache_len += B;
        return B;
    }

    if (!model->mtp.loaded) return 0;
    
    /* (mtp/blk40/vs declared above) */
    
    // Per-draft buffers (reuse across B to avoid mallocs)
    float *h_norm = (float *)malloc(model->d_model * sizeof(float));
    float *e_norm = (float *)malloc(model->d_model * sizeof(float));
    float *concat = (float *)malloc(2 * model->d_model * sizeof(float));
    float *cur = (float *)malloc(model->d_model * sizeof(float));
    float *temp_attn = (float *)malloc(model->d_model * sizeof(float));
    float *temp_ffn = (float *)malloc(model->d_model * sizeof(float));
    float *temp_norm = (float *)malloc(model->d_model * sizeof(float));
    
    if (!h_norm || !e_norm || !concat || !cur || !temp_attn || !temp_ffn || !temp_norm) {
        fprintf(stderr, "MTP draft: alloc failed\n");
        free(h_norm); free(e_norm); free(concat); free(cur);
        free(temp_attn); free(temp_ffn); free(temp_norm);
        return 0;
    }
    
    // Step 1: h_norm = rms_norm(x, hnorm)
    wubu_rms_norm(1, 1, model->d_model, x, mtp->nextn_hnorm, 1e-6f, h_norm);
    
    // Process each draft token
    for (int b = 0; b < B; b++) {
        const float *embd_b = token_embd + b * model->d_model;
        float *logits_b = logits_out + b * vs;
        
        // Step 2: e_norm = rms_norm(token_embd[b], enorm)
        wubu_rms_norm(1, 1, model->d_model, embd_b, mtp->nextn_enorm, 1e-6f, e_norm);
        
        // Step 3: concat = [e_norm | h_norm] (llama.cpp order: ggml_concat(e_norm, h_norm, 0))
        memcpy(concat, e_norm, model->d_model * sizeof(float));
        memcpy(concat + model->d_model, h_norm, model->d_model * sizeof(float));
        
        // Step 4: cur = eh_proj @ concat (F32 SGEMM)
        for (int j = 0; j < model->d_model; j++) {
            double sum = 0.0;
            for (int k = 0; k < mtp->nextn_eh_proj_dim; k++)
                sum += (double)concat[k] * (double)mtp->nextn_eh_proj_f32[j * mtp->nextn_eh_proj_dim + k];
            cur[j] = (float)sum;
        }
        
        // Step 5: Forward through blk.40 (GQA+MoE)
        // Pre-attention RMSNorm
        wubu_rms_norm(1, 1, model->d_model, cur, blk40->attn_norm_weight, 1e-6f, temp_norm);
        
        // GQA forward with KV cache
        float *k_out, *v_out;
        if (blk40->gqa.cache_nvfp4) {
            const size_t pb = (size_t)(mtp->kv_dim / blk40->gqa.head_dim) * (wubu_kv_nvfp4_row_bytes(blk40->gqa.head_dim) + 4);
            k_out = (float *)((uint8_t *)mtp->k_cache + (size_t)(mtp->cache_len + b) * pb);
            v_out = (float *)((uint8_t *)mtp->v_cache + (size_t)(mtp->cache_len + b) * pb);
        } else {
            k_out = mtp->k_cache + (size_t)(mtp->cache_len + b) * mtp->kv_dim;   /* F32 cache offsets */
            v_out = mtp->v_cache + (size_t)(mtp->cache_len + b) * mtp->kv_dim;
        }
        wubu_gqa_forward(temp_norm, 1, 1, &blk40->gqa, model->d_model, temp_attn,
                         mtp->k_cache, mtp->v_cache, mtp->cache_len + b,
                         k_out, v_out,
                         blk40->gqa.head_dim, blk40->gqa.q_heads, blk40->gqa.kv_heads);
        
        // Residual
        for (int i = 0; i < model->d_model; i++) cur[i] += temp_attn[i];
        
        // Post-attention RMSNorm
        wubu_rms_norm(1, 1, model->d_model, cur, blk40->post_attn_norm_weight, 1e-6f, temp_norm);
        
        // MoE forward
        if (blk40->moe.loaded) {
            wubu_moe_forward(temp_norm, 1, 1, &blk40->moe, temp_ffn, NULL,
                             model->n_active_experts, model->n_experts, model->d_model, model->d_ff);
        } else {
            memcpy(temp_ffn, temp_norm, model->d_model * sizeof(float));
        }
        
        // Residual
        for (int i = 0; i < model->d_model; i++) cur[i] += temp_ffn[i];
        
        // Step 6: shared_head_norm
        wubu_rms_norm(1, 1, model->d_model, cur, mtp->nextn_shared_head_norm, 1e-6f, temp_norm);
        
        // Step 7: output projection (via main model's output.weight)
        if (model->output_weight_q) {
            quantized_matmul(temp_norm, model->output_weight_q, model->output_weight_type,
                            model->d_model, vs, 0, logits_b);
        } else {
            memset(logits_b, 0, vs * sizeof(float));
        }
    }
    
    // Update cache length
    mtp->cache_len += B;
    
    free(h_norm); free(e_norm); free(concat); free(cur);
    free(temp_attn); free(temp_ffn); free(temp_norm);
    
    return B;
}

void wubu_mtp_free(mtp_head_t *mtp) {
    if (!mtp) return;   /* partial loads land here via goto fail: free(NULL) is safe, leaks are not */
    free(mtp->nextn_hnorm);
    free(mtp->nextn_enorm);
    free(mtp->nextn_shared_head_norm);
    free(mtp->nextn_eh_proj_f32);
    // blk.40 GQA norms
    free(mtp->blk40.attn_norm_weight);
    free(mtp->blk40.post_attn_norm_weight);
    free(mtp->blk40.gqa.attn_q_norm_weight);
    free(mtp->blk40.gqa.attn_k_norm_weight);
    // blk.40 MoE: F32 router copies + owned quantized copies (mtp_copy_q)
    free(mtp->blk40.moe.ffn_gate_inp);
    free(mtp->blk40.moe.ffn_gate_inp_shexp);
    free((void *)mtp->blk40.gqa.attn_q_weight_q);
    free((void *)mtp->blk40.gqa.attn_k_weight_q);
    free((void *)mtp->blk40.gqa.attn_v_weight_q);
    free((void *)mtp->blk40.gqa.attn_output_weight_q);
    free((void *)mtp->blk40.gqa.attn_gate_weight_q);
    free((void *)mtp->blk40.moe.ffn_gate_exps_q);
    free((void *)mtp->blk40.moe.ffn_up_exps_q);
    free((void *)mtp->blk40.moe.ffn_down_exps_q);
    free((void *)mtp->blk40.moe.ffn_gate_shexp_q);
    free((void *)mtp->blk40.moe.ffn_up_shexp_q);
    free((void *)mtp->blk40.moe.ffn_down_shexp_q);
    free(mtp->nextn_hc_head_norm);
    free(mtp->nextn_hc_head_down);
    free(mtp->nextn_hc_head_up);
    free(mtp->hc_attn_norm); free(mtp->hc_attn_down_inject); free(mtp->hc_attn_up);
    free(mtp->hc_ffn_norm); free(mtp->hc_ffn_down_inject); free(mtp->hc_ffn_up);
    free(mtp->res_hc);
    free(mtp->k_cache);
    free(mtp->v_cache);
    memset(mtp, 0, sizeof(*mtp));
}

// ========== State Save/Restore for Speculative Decode ==========



// ========== Backward Pass ==========

void wubu_model_backward_from_embd(
    const wubu_model_t *model,
    const float *embeddings,
    const float *logits, const float *d_logits,
    const float *saved_normed,     // [n_layers * N * model->d_model]
    const float *saved_attn_out,   // [n_layers * N * model->d_model]
    const float *saved_normed2,    // [n_layers * N * model->d_model]
    const float *saved_ffn_out,    // [n_layers * N * model->d_model]
    float *d_embeddings,
    int B, int T)
{
    const int N = B * T;
    const int n_layers = model->n_layers;
    const int layer_sz = N * model->d_model;
    
    float *d_x = (float *)malloc(N * model->d_model * sizeof(float));
    memcpy(d_x, d_logits, N * model->d_model * sizeof(float));
    
    // Per-layer temp state buffers (reused via ssm_states/conv_states in model)
    // For exact backward, we need to re-run the forward with save
    
    // Process layers in reverse
    for (int l = n_layers - 1; l >= 0; l--) {
        const wubu_layer_t *layer = &model->layers[l];
        const float *normed = saved_normed + l * layer_sz;
        const float *attn_out = saved_attn_out + l * layer_sz;
        const float *normed2 = saved_normed2 + l * layer_sz;
        
        float *d_ffn_out = (float *)malloc(N * model->d_model * sizeof(float));
        float *d_x_after_attn = (float *)malloc(N * model->d_model * sizeof(float));
        float *d_attn_out = (float *)malloc(N * model->d_model * sizeof(float));
        memcpy(d_ffn_out, d_x, layer_sz);
        memcpy(d_x_after_attn, d_x, layer_sz);
        
        // Post-attention RMSNorm backward
        wubu_rms_norm_backward(B, T, model->d_model, normed2, layer->post_attn_norm_weight,
                               1e-6f, d_ffn_out, d_x_after_attn);
        memcpy(d_attn_out, d_x_after_attn, layer_sz);
        
        // Layer backward — exact with saved intermediates
        float *d_normed = (float *)calloc(N * model->d_model, sizeof(float));
        
        if (layer->is_ssm) {
            // Re-run SSM forward WITH save to capture intermediates for backward
            ssm_fwd_save_t save;
            memset(&save, 0, sizeof(save));
            
            // Allocate save buffers for one layer
            float *ssm_state_tmp = model->ssm_states + l * SSM_V_HEADS * SSM_D_STATE * SSM_D_STATE;
            float *conv_state_tmp = model->conv_states + l * (CONV_KERNEL - 1) * CONV_DIM;
            
            int state_sz = SSM_V_HEADS * SSM_D_STATE * SSM_D_STATE;
            
            // We need a separate states_t buffer (not the in-place one)
            float *states_t = (float *)malloc((T+1) * state_sz * sizeof(float));
            float *qkv_all_b = (float *)malloc(N * CONV_DIM * sizeof(float));
            float *z_all_b = (float *)malloc(N * VALUE_DIM * sizeof(float));
            float *beta_raw_b = (float *)malloc(N * DT_RANK * sizeof(float));
            float *alpha_raw_b = (float *)malloc(N * DT_RANK * sizeof(float));
            float *conv_out_b = (float *)malloc(N * CONV_DIM * sizeof(float));
            float *q_conv_b = (float *)malloc(N * KEY_DIM * sizeof(float));
            float *k_conv_b = (float *)malloc(N * KEY_DIM * sizeof(float));
            float *v_conv_b = (float *)malloc(N * VALUE_DIM * sizeof(float));
            float *q_norm_b = (float *)malloc(N * KEY_DIM * sizeof(float));
            float *k_norm_b = (float *)malloc(N * KEY_DIM * sizeof(float));
            float *delta_out_b = (float *)malloc(N * VALUE_DIM * sizeof(float));
            float *z_silu_b = (float *)malloc(N * VALUE_DIM * sizeof(float));
            float *beta_flat_b = (float *)malloc(N * DT_RANK * sizeof(float));
            float *gate_flat_b = (float *)malloc(N * DT_RANK * sizeof(float));
            float *conv_state_copy = (float *)malloc((CONV_KERNEL-1) * CONV_DIM * sizeof(float));
            
            if (!states_t || !qkv_all_b || !z_all_b || !beta_raw_b || !alpha_raw_b ||
                !conv_out_b || !q_conv_b || !k_conv_b || !v_conv_b ||
                !q_norm_b || !k_norm_b || !delta_out_b || !z_silu_b ||
                !beta_flat_b || !gate_flat_b || !conv_state_copy) {
                fprintf(stderr, "model backward SSM save alloc failed\n");
                free(states_t); free(qkv_all_b); free(z_all_b);
                free(beta_raw_b); free(alpha_raw_b);
                free(conv_out_b); free(q_conv_b); free(k_conv_b); free(v_conv_b);
                free(q_norm_b); free(k_norm_b); free(delta_out_b); free(z_silu_b);
                free(beta_flat_b); free(gate_flat_b); free(conv_state_copy);
                free(d_ffn_out); free(d_x_after_attn); free(d_attn_out); free(d_normed);
                free(d_x); return;
            }
            
            save.states_t = states_t;
            save.qkv_all = qkv_all_b;
            save.z_all = z_all_b;
            save.beta_raw = beta_raw_b;
            save.alpha_raw = alpha_raw_b;
            save.conv_post_silu = conv_out_b;
            save.q_conv = q_conv_b;
            save.k_conv = k_conv_b;
            save.v_conv = v_conv_b;
            save.q_norm = q_norm_b;
            save.k_norm = k_norm_b;
            save.delta_out = delta_out_b;
            save.z_silu = z_silu_b;
            save.beta_flat = beta_flat_b;
            save.gate_flat = gate_flat_b;
            save.conv_state_copy = conv_state_copy;
            
            // Save current SSM state, run save-forward, then restore
            float *saved_ssm_state = (float *)malloc(state_sz * sizeof(float));
            memcpy(saved_ssm_state, ssm_state_tmp, state_sz * sizeof(float));
            
            // Run forward with save — attn_out goes to a dummy buffer
            float *fwd_out = (float *)malloc(N * model->d_model * sizeof(float));
            wubu_ssm_forward_save(normed, B, T, &layer->ssm,
                                   ssm_state_tmp, conv_state_tmp,
                                   fwd_out, &save);
            
            // Run exact backward
            wubu_ssm_backward(B, T, normed, attn_out, d_attn_out,
                              save.qkv_all, save.z_all,
                              save.beta_raw, save.alpha_raw,
                              save.conv_post_silu,
                              save.q_conv, save.k_conv, save.v_conv,
                              save.q_norm, save.k_norm,
                              save.delta_out, save.z_silu,
                              save.states_t,
                              save.beta_flat, save.gate_flat,
                              save.conv_state_copy,
                              &layer->ssm,
                              d_normed, NULL, NULL, NULL, NULL,
                              NULL, NULL, NULL, NULL);
            
            // Restore SSM state
            memcpy(ssm_state_tmp, saved_ssm_state, state_sz * sizeof(float));
            
            free(saved_ssm_state);
            free(fwd_out);
            free(states_t); free(qkv_all_b); free(z_all_b);
            free(beta_raw_b); free(alpha_raw_b);
            free(conv_out_b); free(q_conv_b); free(k_conv_b); free(v_conv_b);
            free(q_norm_b); free(k_norm_b); free(delta_out_b); free(z_silu_b);
            free(beta_flat_b); free(gate_flat_b); free(conv_state_copy);
            
        } else {
            // GQA backward with saved intermediates
            gqa_fwd_save_t save;
            memset(&save, 0, sizeof(save));
            
            int q_dim = GQA_Q_HEADS * GQA_HEAD_DIM;
            int kv_dim = GQA_KV_HEADS * GQA_HEAD_DIM;
            
            float *Q_norm_b = (float *)malloc(N * q_dim * sizeof(float));
            float *Q_raw_b = (float *)malloc(N * q_dim * sizeof(float));
            float *K_norm_b = (float *)malloc(N * kv_dim * sizeof(float));
            float *K_raw_b = (float *)malloc(N * kv_dim * sizeof(float));
            float *V_b = (float *)malloc(N * kv_dim * sizeof(float));
            float *gate_b = (float *)malloc(N * q_dim * sizeof(float));
            float *gate_sig_b = (float *)malloc(N * q_dim * sizeof(float));
            float *attn_pre_gate_b = (float *)malloc(N * q_dim * sizeof(float));
            
            if (!Q_norm_b || !Q_raw_b || !K_norm_b || !K_raw_b || !V_b ||
                !gate_b || !gate_sig_b || !attn_pre_gate_b) {
                fprintf(stderr, "model backward GQA save alloc failed\n");
                free(Q_norm_b); free(Q_raw_b); free(K_norm_b); free(K_raw_b);
                free(V_b); free(gate_b); free(gate_sig_b); free(attn_pre_gate_b);
                free(d_ffn_out); free(d_x_after_attn); free(d_attn_out); free(d_normed);
                free(d_x); return;
            }
            
            save.Q_norm = Q_norm_b;
            save.Q_raw = Q_raw_b;
            save.K_norm = K_norm_b;
            save.K_raw = K_raw_b;
            save.V = V_b;
            save.gate = gate_b;
            save.gate_sig = gate_sig_b;
            save.attn_out_pre_gate = attn_pre_gate_b;
            
            // Run forward with save
            float *fwd_out = (float *)malloc(N * model->d_model * sizeof(float));
            wubu_gqa_forward_save(normed, B, T, &layer->gqa, model->d_model, fwd_out, &save,
                                   layer->gqa.head_dim, layer->gqa.q_heads, layer->gqa.kv_heads);
            
            // Run exact backward
            wubu_gqa_backward(B, T, model->d_model, normed,
                              save.Q_norm, save.Q_raw,
                              save.K_norm, save.K_raw,
                              save.V,
                              save.gate, save.gate_sig,
                              save.attn_out_pre_gate, attn_out,
                              d_attn_out,
                              &layer->gqa,
                              d_normed,
                              NULL, NULL, NULL, NULL, NULL, NULL);
            
            free(fwd_out);
            free(Q_norm_b); free(Q_raw_b); free(K_norm_b); free(K_raw_b);
            free(V_b); free(gate_b); free(gate_sig_b); free(attn_pre_gate_b);
        }
        
        // Pre-attention RMSNorm backward
        float *d_x_pre_attn = (float *)malloc(N * model->d_model * sizeof(float));
        memset(d_x_pre_attn, 0, layer_sz);
        wubu_rms_norm_backward(B, T, model->d_model, normed, layer->attn_norm_weight,
                               1e-6f, d_normed, d_x_pre_attn);
        
        // Residual: x_pre_attn also feeds x_after_attn = x_pre_attn + attn_out
        for (int i = 0; i < N * model->d_model; i++)
            d_x_pre_attn[i] += d_x_after_attn[i];
        
        memcpy(d_x, d_x_pre_attn, layer_sz);
        
        free(d_ffn_out);
        free(d_x_after_attn);
        free(d_attn_out);
        free(d_normed);
        free(d_x_pre_attn);
    }
    
    memcpy(d_embeddings, d_x, N * model->d_model * sizeof(float));
    free(d_x);
}

