/**
 * wubu_model_gpu.cu — GPU-accelerated forward path for wubu_model_t.
 *
 * Provides weight upload, GQA forward, and cleanup — callable from C via
 * extern "C" functions. Compiled with nvcc, linked into gen_text_gpu.
 *
 * Two weight modes:
 *   F32 mode (default): dequant→F32→cuBLAS  (~1GB VRAM for 10 GQA layers)
 *   Quantized mode (future): keep Q5_K on GPU, dequant-on-fly kernel
 */
#include "wubu_model.h"
#include <pthread.h>
#include "wubu_vram_plan.h"
#include "wubu_backend.h"
#include "wubu_dims.h"
#include "cuda_kernels.h"
#include "bench.h"
#include "gguf_reader.h"
#include "gpu_quant_matmul.h"
#include "gpu_moe_kernel.h"
#include "gpu_ssm_recurrence.h"
#include "wubu_moe.h"
#include "wubu_expert_residency.h"
#include "wubu_gguf_names.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
// FP16 conversion kernels (defined in cuda_kernels.cu)
__global__ void f32_to_f16_kernel(const float *in, __half *out, int n);
__global__ void f16_to_f32_kernel(const __half *in, float *out, int n);
// Q4_0 KV cache kernels (defined in cuda_kernels.cu)
__global__ void dequant_q4_0_cache_kernel(int n_blocks, const uint8_t *blocks, __half *out);
__global__ void quant_q4_0_cache_kernel(int n, const __half *in, uint8_t *blocks);
// Fused Q4_0 decode attention (C=1)
void wubu_cuda_attn_q4_0_decode(cublasHandle_t handle, cudaStream_t stream,
    const float *d_Q_chunk, const void *d_K_q4, const void *d_V_q4,
    const float *d_gate_full, const float *d_output_w,
    float *d_out, float *d_scratch, void *d_hp_scratch,
    int T_cache, int attn_window);
// Q4_0 KV cache kernels (defined in cuda_kernels.cu)
__global__ void dequant_q4_0_cache_kernel(int n_blocks, const uint8_t *blocks, __half *out);
__global__ void quant_q4_0_cache_kernel(int n, const __half *in, uint8_t *blocks);
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

// ================================================================
// Per-layer GPU GQA weights (F32 dequantized for cuBLAS)
// ================================================================
typedef struct {
    float *d_attn_q;       // [D_MODEL, q_dim*2] — fused Q+gate
    float *d_attn_k;       // [D_MODEL, kv_dim]
    float *d_attn_v;       // [D_MODEL, kv_dim]
    float *d_attn_out_w;   // [q_dim, D_MODEL]
    float *d_q_norm_w;     // [HEAD_DIM]
    float *d_k_norm_w;     // [HEAD_DIM]
} gpu_gqa_layer_t;

// ================================================================
// GPU context — stored as opaque pointer in wubu_model_t
typedef struct {
    // CUDA handles
    cublasHandle_t handle;
    cudaStream_t   stream;
    bool initialized;

    // Dynamic model dimensions (from model)
    int d_model;
    int d_inner;       // VALUE_DIM
    int key_dim;       // KEY_DIM
    int conv_dim;      // CONV_DIM
    int conv_kernel;   // CONV_KERNEL
    int dt_rank;       // DT_RANK
    int ssm_k_heads;   // SSM_K_HEADS
    int ssm_v_heads;   // SSM_V_HEADS
    int ssm_d_state;   // SSM_D_STATE
    int gqa_q_heads;   // GQA_Q_HEADS
    int gqa_kv_heads;  // GQA_KV_HEADS
    int gqa_head_dim;  // GQA_HEAD_DIM
    int rotary_dim;
    int vocab_size;
    int mrope_sec0_pairs;
    int mrope_sec1_pairs;
    int mrope_sec2_pairs;

    // Weights — per-layer GQA (only 10 layers, not all 40)
    gpu_gqa_layer_t *gqa_weights;  // [n_layers], NULL for SSM layers
    int n_layers;
    int n_gqa_layers;
    int max_ctx;
    int chunk_sz;
    int attn_window;    // sliding window for GQA (0=full, 16384=1 tile)

    // Persistent GPU KV cache (one per GQA layer, growable, Q4_0/FP16)
    void **d_k_cache;  // [n_gqa_layers][cache_capacity, kv_dim] __half
    void **d_v_cache;
    int *cache_len;     // current fill length per layer
    int *cache_cap;     // current allocated capacity per layer

    // RoPE sin/cos table
    float *d_sincos;    // [max_ctx, ROTARY_DIM]

    // Scratch buffers (reusable, sized for one chunk)
    float *d_x;         // [chunk_sz, D_MODEL] input
    float *d_scr;       // [chunk_sz, q_dim*2] fused Q+gate
    float *d_gate_scr;  // [chunk_sz, q_dim] extracted gate (must not alias d_scr)
    float *d_ktmp;      // [chunk_sz, kv_dim] K projection
    float *d_vtmp;      // [chunk_sz, kv_dim] V projection
    float *d_gout;      // [chunk_sz, D_MODEL] GQA output
    float *h_kv_stage;        // host staging for Q4_0 quantize (chunk_sz*kv_dim F32)
    uint8_t *h_q4_stage;      // host staging for Q4_0 blocks
    float *d_score_scr; // chunked attn score scratch
    float *d_qtmp;      // [chunk_sz, q_dim] Q-contiguous buffer

    // SSM quantized weights (kept on GPU in native Q5_K/Q6_K format)
    // Per-layer quantized weight data on GPU (dynamic allocation)
    uint8_t **d_attn_qkv_q;   // [n_layers] Q5_K attn_qkv
    uint8_t **d_attn_gate_q;  // [n_layers] Q5_K attn_gate
    uint8_t **d_ssm_out_q;    // [n_layers] Q6_K ssm_out
    int *ssm_qkv_type;
    int *ssm_gate_type;
    int *ssm_out_type;
    int64_t *ssm_qkv_col_stride;   // bytes per column
    int64_t *ssm_gate_col_stride;
    int64_t *ssm_out_col_stride;
    // Small F32 weights
    float **d_ssm_beta;      // [D_MODEL, DT_RANK]
    float **d_ssm_alpha;
    float **d_ssm_dt_bias;   // [DT_RANK]
    float **d_ssm_a;         // [DT_RANK]
    float **d_ssm_conv1d;    // [CONV_KERNEL, CONV_DIM]
    float **d_ssm_norm;      // [SSM_D_STATE]
    // F32 dequantized SSM weights for cuBLAS matmul (correct row-major layout)
    float **d_qkv_f32;       // [D_MODEL, CONV_DIM] F32 dequant from Q5_K
    float **d_gate_f32;      // [D_MODEL, VALUE_DIM] F32 dequant from Q5_K
    float **d_out_f32;       // [VALUE_DIM, D_MODEL] F32 dequant from Q6_K
    // Pre-allocated SSM output buffers (avoid per-call alloc/free)
    float *d_ssm_qkv_out;       // [chunk_sz, CONV_DIM]
    float *d_ssm_z_out;         // [chunk_sz, VALUE_DIM]
    // Pre-allocated MoE buffers (avoid per-call alloc/free for expert weights)
    uint8_t *d_moe_gate;        // [8][gate_bytes_per_expert]
    uint8_t *d_moe_up;          // [8][up_bytes_per_expert]
    uint8_t *d_moe_down;        // [8][down_bytes_per_expert]
    float   *d_moe_x;           // [D_MODEL] pre-allocated MoE input buffer
    float   *d_moe_out;         // [8][D_MODEL]
    float   *d_moe_weights;     // [8]
    // SSM recurrence persistent state (per layer, updated in-place)
    float **d_ssm_state;        // [n_layers][V_HEADS][D_STATE][D_STATE]
    // SSM conv state on GPU (per layer, updated in-place)
    float **d_conv_state;       // [n_layers][CONV_KERNEL-1][CONV_DIM]
    // Per-expert VRAM residency pool (Magnitude-style tiering): bounded
    // slots keyed by (layer, expert), device buffers allocated lazily
    // per slot. Policy lives in wubu_expert_residency.
    wubu_expert_residency_t *moe_residency;
    uint8_t **resid_gate;   // [slots] one expert's weights each
    uint8_t **resid_up;
    uint8_t **resid_down;
    uint8_t *pin_gate[8], *pin_up[8], *pin_down[8];           // pinned bounce, main-stream uploads
    uint8_t *pin_gate_pf[8], *pin_up_pf[8], *pin_down_pf[8];  // pinned bounce, prefetch uploads
    int resid_slots;
    int64_t resid_gate_bytes, resid_up_bytes, resid_down_bytes; // uniform sizes, 0 = unset
    cudaStream_t prefetch_stream;
    cudaEvent_t moe_kernel_event;  /* recorded after each MoE kernel; prefetch waits it */
    // SSM recurrence temp buffers
    float *d_ssm_q_all;         // [V_HEADS][D_STATE]
    float *d_ssm_k_all;         // [V_HEADS][D_STATE]
    float *d_ssm_v_all;         // [V_HEADS][D_STATE]
    float *d_ssm_beta_arr;      // [V_HEADS]
    float *d_ssm_gate_arr;      // [V_HEADS]
        float *d_ssm_delta_out;     // [V_HEADS][D_STATE]
        // SSM full forward scratch buffer
        float *d_ssm_scratch;       // reusable scratch for conv1d/SiLU/split/L2norm/recurrence/gated_norm
        size_t  d_ssm_scratch_sz;   // allocation size in bytes
        // FP16 scratch for chunked attention (Q + score tile)
        __half *d_hp_scratch;       // [n_q * hd + ATTEN_TILE * C]

        // Q4_0 KV cache mode flag
        bool use_q4_0_kv_cache;
    } gpu_ctx_t;

// ================================================================
// Helpers
// ================================================================
static int count_gqa_layers(const wubu_model_t *model) {
    int n = 0;
    for (int i = 0; i < model->n_layers; i++)
        if (!model->layers[i].is_ssm) n++;
    return n;
}

static int gqa_layer_idx(const wubu_model_t *model, int l) {
    int idx = 0;
    for (int i = 0; i < l; i++)
        if (!model->layers[i].is_ssm) idx++;
    return idx;
}

// ================================================================
// RoPE precomputation (on device, matches infer_text_gpu pattern)
// ================================================================
static void precompute_rotary_host(float *h_sc, int maxT) {
    for (int p = 0; p < maxT; p++) {
        for (int i = 0; i < ROTARY_DIM / 2; i++) {
            /* Standard RoPE frequencies (pair index i): freq = base^{-2i/N}.
             * The CPU oracle (wubu_ssm.c IMRoPE block) uses exactly this and
             * matches llama.cpp qwen4exp dumps (G2, layer cos >= 0.991); the
             * previous MRoPE section-restart frequencies here diverged for
             * pairs >= 11, growing with position (proven by dump bisect:
             * token0 cos 0.987 decaying to 0.33 by token ~30 at C=61). */
            double freq = pow(ROPE_THETA, -2.0 * i / ROTARY_DIM);
            double angle = (double)p * freq;
            h_sc[p * ROTARY_DIM + i * 2]     = (float)sin(angle);
            h_sc[p * ROTARY_DIM + i * 2 + 1] = (float)cos(angle);
        }
    }
}

extern "C" int g_use_gpu_backend;

// ================================================================
// Init: upload GQA weights, create KV cache, allocate scratch
// ================================================================
extern "C"
int wubu_model_gpu_init(wubu_model_t *model, int max_ctx, int chunk_sz) {
    if (model->gpu_ctx) {
        fprintf(stderr, "GPU: already initialized\n");
        return 1;
    }

    gpu_ctx_t *gpu = (gpu_ctx_t *)calloc(1, sizeof(gpu_ctx_t));
    if (!gpu) return 0;

    // Copy model dimensions to GPU context. Host code in a .cu TU must
    // read the HOST dims (the WUBU_DIMS macro expands to the __constant__
    // mirror here, which is zeros on host).
    wubu_dims_t hd = wubu_dims_get_host();
    gpu->d_model = hd.d_model;
    gpu->d_inner = hd.value_dim;
    gpu->key_dim = hd.key_dim;
    gpu->conv_dim = hd.conv_dim;
    gpu->conv_kernel = hd.conv_kernel;
    gpu->dt_rank = hd.dt_rank;
    gpu->ssm_k_heads = hd.ssm_k_heads;
    gpu->ssm_v_heads = hd.ssm_v_heads;
    gpu->ssm_d_state = hd.ssm_d_state;
    gpu->gqa_q_heads = hd.gqa_q_heads;
    gpu->gqa_kv_heads = hd.gqa_kv_heads;
    gpu->gqa_head_dim = hd.gqa_head_dim;
    gpu->rotary_dim = hd.rope_head_dim;
    gpu->vocab_size = model->vocab_size;

    // CUDA context
    cudaError_t ce = cudaSetDevice(0);
    if (ce != cudaSuccess) { free(gpu); return 0; }
    cublasCreate(&gpu->handle);
    cudaStreamCreate(&gpu->stream);
    cublasSetStream(gpu->handle, gpu->stream);
    // Enable TF32
    cublasSetMathMode(gpu->handle, CUBLAS_TF32_TENSOR_OP_MATH);

    // Upload IQ1_S grid table to GPU constant memory (needed for IQ1_M dequant)
    const uint64_t *grid = gguf_get_iq1s_grid();
    if (grid) wubu_cuda_quant_matmul_set_iq1s_grid(grid);

    gpu->n_layers = model->n_layers;
    gpu->n_gqa_layers = count_gqa_layers(model);
    gpu->max_ctx = max_ctx;
    gpu->chunk_sz = chunk_sz;
    gpu->attn_window = 0;  // 0 = full attention (no sliding window by default), set via env GQA_WINDOW

    // Q4_0 KV cache mode: 4:1 compression. Toggle via GPU_Q4_0_KV=0 for FP16.
    int use_q4_0 = 1;
    const char *q4_0_env = getenv("GPU_Q4_0_KV");
    if (q4_0_env && atoi(q4_0_env) == 0) use_q4_0 = 0;
    gpu->use_q4_0_kv_cache = (use_q4_0 != 0);
    printf("GPU: KV cache mode: %s (4:1 compression vs FP16)\n",
           gpu->use_q4_0_kv_cache ? "Q4_0" : "FP16");

    /* VRAM gate (G12): plan from MEASURED free VRAM before any upload.
     * Weights that must reside = SSM quantized uploads + GQA F32 uploads
     * + 512 MiB slack (scratch/residency). REFUSE declines GPU honestly
     * (caller falls back to CPU); SHRINK clamps max_ctx. The planner's
     * leftover budget also sizes the residency pool (G3): slots are
     * bought from measured-free VRAM, not a flat constant. */
    int resid_slots_from_plan = -1;  /* -1 = no plan (default), 0 = disable */
    {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0) {
            const int64_t kv_dim = (int64_t)gpu->gqa_kv_heads * gpu->gqa_head_dim;
            const int64_t q_dim = (int64_t)gpu->gqa_q_heads * gpu->gqa_head_dim;
            uint64_t weight_bytes = 512ull << 20;  /* slack: scratch + residency slots */
            uint64_t weight_core = 0;
            for (int l = 0; l < model->n_layers; l++) {
                if (model->layers[l].is_ssm) {
                    int ty = model->layers[l].ssm.attn_qkv_weight_type;
                    uint64_t s = (uint64_t)gguf_raw_size(ty, (int64_t)gpu->conv_dim * gpu->d_model)
                               + (uint64_t)gguf_raw_size(ty, (int64_t)gpu->d_inner * gpu->d_model)
                               + (uint64_t)gguf_raw_size(ty, (int64_t)gpu->d_model * gpu->d_inner);
                    weight_bytes += s; weight_core += s;
                } else {
                    uint64_t s = (uint64_t)(gpu->d_model * (2 * q_dim + 2 * kv_dim) + q_dim * gpu->d_model) * sizeof(float);
                    weight_bytes += s; weight_core += s;
                }
            }
            const uint64_t BPE_NUM = gpu->use_q4_0_kv_cache ? 18 : 64;  /* per 32 elems: Q4_0 18B, FP16 64B */
            const uint64_t kv_per_token = (uint64_t)gpu->n_gqa_layers * (uint64_t)kv_dim * 2 * BPE_NUM / 32;
            wubu_vram_plan_t plan;
            if (wubu_vram_plan_make(total_b, free_b, weight_bytes, kv_per_token,
                                    max_ctx, 0, &plan) == 0) {
                printf("GPU: VRAM plan %s (free %.2f GiB, weights %.2f GiB, kv %.1f KiB/tok, ctx %d)\n",
                       wubu_vram_plan_name(plan.decision),
                       plan.measured_free_bytes / 1073741824.0,
                       plan.weight_bytes / 1073741824.0,
                       plan.kv_bytes_per_token / 1024.0, plan.allowed_ctx);
                if (plan.wait_ms > 0)
                    printf("GPU: VRAM nearly full — planner recommends waiting %d ms for recovery\n", plan.wait_ms);
                if (plan.decision == WUBU_VRAM_PLAN_REFUSE) {
                    fprintf(stderr, "GPU: VRAM plan REFUSE — declining GPU init (CPU path)\n");
                    cublasDestroy(gpu->handle);
                    cudaStreamDestroy(gpu->stream);
                    free(gpu);
                    return 0;
                }
                if (plan.decision == WUBU_VRAM_PLAN_SHRINK && plan.allowed_ctx > 0 && plan.allowed_ctx < max_ctx) {
                    printf("GPU: VRAM plan SHRINK ctx %d -> %d\n", max_ctx, plan.allowed_ctx);
                    max_ctx = plan.allowed_ctx;
                    gpu->max_ctx = max_ctx;
                }
                /* Slot budget from planner leftover (256 MiB scratch reserve). */
                {
                    uint64_t slot_bytes = 0;
                    for (int l = 0; l < model->n_layers && slot_bytes == 0; l++) {
                        const moe_weights_t *mw = &model->layers[l].moe;
                        if (mw->ffn_gate_exps_q_type > 0) {
                            /* D_MODEL/D_FF macros read host dims on host pass */
                            slot_bytes = (uint64_t)gguf_raw_size(mw->ffn_gate_exps_q_type, (int64_t)D_MODEL * D_FF)
                                       + (uint64_t)gguf_raw_size(mw->ffn_up_exps_q_type, (int64_t)D_MODEL * D_FF)
                                       + (uint64_t)gguf_raw_size(mw->ffn_down_exps_q_type, (int64_t)D_FF * D_MODEL);
                        }
                    }
                    uint64_t kv_total = kv_per_token * (uint64_t)plan.allowed_ctx;
                    int64_t budget = (int64_t)plan.usable_bytes - (int64_t)weight_core
                                   - (int64_t)kv_total - (256ll << 20);
                    if (slot_bytes > 0 && budget >= 64 * (int64_t)slot_bytes) {
                        int64_t ns = budget / (int64_t)slot_bytes;
                        if (ns > 8192) ns = 8192;
                        resid_slots_from_plan = (int)ns;
                    } else {
                        resid_slots_from_plan = 0;
                    }
                    printf("GPU: VRAM plan residency slots=%d (budget %.0f MiB, slot %.0f KiB)\n",
                           resid_slots_from_plan, budget / 1048576.0, slot_bytes / 1024.0);
                }
            }
        }
    }

    printf("GPU: model dims: D_MODEL=%d D_INNER=%d KEY_DIM=%d CONV_DIM=%d CONV_KERNEL=%d DT_RANK=%d\n",
           gpu->d_model, gpu->d_inner, gpu->key_dim, gpu->conv_dim, gpu->conv_kernel, gpu->dt_rank);
    printf("GPU: SSM: K_HEADS=%d V_HEADS=%d D_STATE=%d\n",
           gpu->ssm_k_heads, gpu->ssm_v_heads, gpu->ssm_d_state);
    printf("GPU: GQA: Q_HEADS=%d KV_HEADS=%d HEAD_DIM=%d ROTARY_DIM=%d\n",
           gpu->gqa_q_heads, gpu->gqa_kv_heads, gpu->gqa_head_dim, gpu->rotary_dim);

    // Allocate dynamic arrays for per-layer weights
    gpu->gqa_weights = (gpu_gqa_layer_t *)calloc(model->n_layers, sizeof(gpu_gqa_layer_t));
    gpu->d_attn_qkv_q = (uint8_t**)calloc(model->n_layers, sizeof(uint8_t*));
    gpu->d_attn_gate_q = (uint8_t**)calloc(model->n_layers, sizeof(uint8_t*));
    gpu->d_ssm_out_q = (uint8_t**)calloc(model->n_layers, sizeof(uint8_t*));
    gpu->ssm_qkv_type = (int*)calloc(model->n_layers, sizeof(int));
    gpu->ssm_gate_type = (int*)calloc(model->n_layers, sizeof(int));
    gpu->ssm_out_type = (int*)calloc(model->n_layers, sizeof(int));
    gpu->ssm_qkv_col_stride = (int64_t*)calloc(model->n_layers, sizeof(int64_t));
    gpu->ssm_gate_col_stride = (int64_t*)calloc(model->n_layers, sizeof(int64_t));
    gpu->ssm_out_col_stride = (int64_t*)calloc(model->n_layers, sizeof(int64_t));
    gpu->d_ssm_beta = (float**)calloc(model->n_layers, sizeof(float*));
    gpu->d_ssm_alpha = (float**)calloc(model->n_layers, sizeof(float*));
    gpu->d_ssm_dt_bias = (float**)calloc(model->n_layers, sizeof(float*));
    gpu->d_ssm_a = (float**)calloc(model->n_layers, sizeof(float*));
    gpu->d_ssm_conv1d = (float**)calloc(model->n_layers, sizeof(float*));
    gpu->d_ssm_norm = (float**)calloc(model->n_layers, sizeof(float*));
    gpu->d_qkv_f32 = (float**)calloc(model->n_layers, sizeof(float*));
    gpu->d_gate_f32 = (float**)calloc(model->n_layers, sizeof(float*));
    gpu->d_out_f32 = (float**)calloc(model->n_layers, sizeof(float*));

        if (!gpu->gqa_weights || !gpu->d_attn_qkv_q || !gpu->d_attn_gate_q || !gpu->d_ssm_out_q ||
            !gpu->ssm_qkv_type || !gpu->ssm_gate_type || !gpu->ssm_out_type ||
            !gpu->ssm_qkv_col_stride || !gpu->ssm_gate_col_stride || !gpu->ssm_out_col_stride ||
            !gpu->d_ssm_beta || !gpu->d_ssm_alpha || !gpu->d_ssm_dt_bias || !gpu->d_ssm_a ||
            !gpu->d_ssm_conv1d || !gpu->d_ssm_norm || !gpu->d_qkv_f32 || !gpu->d_gate_f32 || !gpu->d_out_f32) {
            fprintf(stderr, "GPU: allocation failed for dynamic arrays\n");
            wubu_model_gpu_free(model);
            return 0;
        }

        // Find GGUF context with buffered data
        gguf_ctx *ctx = model->gguf_ctx;
        if (!ctx || !ctx->data_blob) {
            fprintf(stderr, "GPU: no GGUF context with buffered data\n");
            wubu_model_gpu_free(model);
            return 0;
        }

        printf("GPU: uploading %d GQA layer weights...\n", gpu->n_gqa_layers);

        const int q_dim = gpu->gqa_q_heads * gpu->gqa_head_dim;
        const int q_dim_x2 = q_dim * 2;
        const int kv_dim = gpu->gqa_kv_heads * gpu->gqa_head_dim;

        for (int l = 0; l < model->n_layers; l++) {
            if (model->layers[l].is_ssm) {
                gpu->gqa_weights[l].d_attn_q = NULL;
                continue;
            }

            gpu_gqa_layer_t *gw = &gpu->gqa_weights[l];
            float *h_buf;
            gguf_tensor_info *t;
            char name[256];

            // Allocate device memory using dynamic dimensions
            gw->d_attn_q     = wubu_cuda_alloc((size_t)gpu->d_model * q_dim_x2 * sizeof(float));
            gw->d_attn_k     = wubu_cuda_alloc((size_t)gpu->d_model * kv_dim * sizeof(float));
            gw->d_attn_v     = wubu_cuda_alloc((size_t)gpu->d_model * kv_dim * sizeof(float));
            gw->d_attn_out_w = wubu_cuda_alloc((size_t)q_dim * gpu->d_model * sizeof(float));
            gw->d_q_norm_w   = wubu_cuda_alloc((size_t)gpu->gqa_head_dim * sizeof(float));
            gw->d_k_norm_w   = wubu_cuda_alloc((size_t)gpu->gqa_head_dim * sizeof(float));

            if (!gw->d_attn_q || !gw->d_attn_k || !gw->d_attn_v ||
                !gw->d_attn_out_w || !gw->d_q_norm_w || !gw->d_k_norm_w) {
                fprintf(stderr, "GPU: allocation failed for layer %d\n", l);
                wubu_model_gpu_free(model);
                return 0;
            }

            // attn_q.weight — fused Q+gate
            snprintf(name, sizeof(name), "blk.%d.attn_q.weight", l);
            t = gguf_find_tensor(ctx, name);
            if (!t) { fprintf(stderr, "Missing %s\n", name); wubu_model_gpu_free(model); return 0; }
            h_buf = (float *)malloc((size_t)gpu->d_model * q_dim_x2 * sizeof(float));
            gguf_read_tensor_f32(ctx, t, h_buf, gpu->d_model * q_dim_x2);
            wubu_cuda_to_device(h_buf, gw->d_attn_q, (size_t)gpu->d_model * q_dim_x2 * sizeof(float), gpu->stream);
            free(h_buf);

            // attn_k.weight
            snprintf(name, sizeof(name), "blk.%d.attn_k.weight", l);
            t = gguf_find_tensor(ctx, name);
            if (!t) { fprintf(stderr, "Missing %s\n", name); wubu_model_gpu_free(model); return 0; }
            h_buf = (float *)malloc((size_t)gpu->d_model * kv_dim * sizeof(float));
            gguf_read_tensor_f32(ctx, t, h_buf, gpu->d_model * kv_dim);
            wubu_cuda_to_device(h_buf, gw->d_attn_k, (size_t)gpu->d_model * kv_dim * sizeof(float), gpu->stream);
            free(h_buf);

            // attn_v.weight
            snprintf(name, sizeof(name), "blk.%d.attn_v.weight", l);
            t = gguf_find_tensor(ctx, name);
            if (!t) { fprintf(stderr, "Missing %s\n", name); wubu_model_gpu_free(model); return 0; }
            h_buf = (float *)malloc((size_t)gpu->d_model * kv_dim * sizeof(float));
            gguf_read_tensor_f32(ctx, t, h_buf, gpu->d_model * kv_dim);
            wubu_cuda_to_device(h_buf, gw->d_attn_v, (size_t)gpu->d_model * kv_dim * sizeof(float), gpu->stream);
            free(h_buf);

            // attn_output.weight
            snprintf(name, sizeof(name), "blk.%d.attn_output.weight", l);
            t = gguf_find_tensor(ctx, name);
            if (!t) { fprintf(stderr, "Missing %s\n", name); wubu_model_gpu_free(model); return 0; }
            h_buf = (float *)malloc((size_t)q_dim * gpu->d_model * sizeof(float));
            gguf_read_tensor_f32(ctx, t, h_buf, q_dim * gpu->d_model);
            wubu_cuda_to_device(h_buf, gw->d_attn_out_w, (size_t)q_dim * gpu->d_model * sizeof(float), gpu->stream);
            free(h_buf);

            // attn_q_norm.weight
            snprintf(name, sizeof(name), "blk.%d.attn_q_norm.weight", l);
            t = gguf_find_tensor(ctx, name);
            if (!t) { fprintf(stderr, "Missing %s\n", name); wubu_model_gpu_free(model); return 0; }
            h_buf = (float *)malloc((size_t)gpu->gqa_head_dim * sizeof(float));
            gguf_read_tensor_f32(ctx, t, h_buf, gpu->gqa_head_dim);
            wubu_cuda_to_device(h_buf, gw->d_q_norm_w, (size_t)gpu->gqa_head_dim * sizeof(float), gpu->stream);
            free(h_buf);

            // attn_k_norm.weight
            snprintf(name, sizeof(name), "blk.%d.attn_k_norm.weight", l);
            t = gguf_find_tensor(ctx, name);
            if (!t) { fprintf(stderr, "Missing %s\n", name); wubu_model_gpu_free(model); return 0; }
            h_buf = (float *)malloc((size_t)gpu->gqa_head_dim * sizeof(float));
            gguf_read_tensor_f32(ctx, t, h_buf, gpu->gqa_head_dim);
            wubu_cuda_to_device(h_buf, gw->d_k_norm_w, (size_t)gpu->gqa_head_dim * sizeof(float), gpu->stream);
            free(h_buf);
        }
        cudaStreamSynchronize(gpu->stream);
        printf("GPU: GQA weights uploaded\n");

    // Persistent GPU KV cache (one per GQA layer, growable, Q4_0)
    // Each layer: grows from KV_CACHE_INIT up to max_ctx.
    // Q4_0 format: 18 bytes per 32 elements = 0.5625 bytes/elem
    // vs FP16: 2 bytes/elem. 4:1 compression.
    const int kv_cache_init = 4096;
    gpu->d_k_cache = (void**)calloc(model->n_layers, sizeof(void*));
    gpu->d_v_cache = (void**)calloc(model->n_layers, sizeof(void*));
    gpu->cache_len = (int *)calloc(model->n_layers, sizeof(int));
    gpu->cache_cap = (int *)calloc(model->n_layers, sizeof(int));
    if (!gpu->d_k_cache || !gpu->d_v_cache || !gpu->cache_len || !gpu->cache_cap) {
        wubu_model_gpu_free(model); return 0;
    }
    for (int l = 0; l < model->n_layers; l++) {
        if (model->layers[l].is_ssm) continue;
        int initial = (max_ctx < kv_cache_init) ? max_ctx : kv_cache_init;
        gpu->cache_cap[l] = initial;
        size_t cb;
        if (gpu->use_q4_0_kv_cache) {
            int64_t n_blocks = ((int64_t)initial * kv_dim + QK4_CACHE - 1) / QK4_CACHE;
            cb = (size_t)n_blocks * sizeof(block_q4_0_cache);
        } else {
            cb = (size_t)initial * kv_dim * sizeof(__half);
        }
        gpu->d_k_cache[l] = wubu_cuda_alloc(cb);
        gpu->d_v_cache[l] = wubu_cuda_alloc(cb);
        cudaMemset(gpu->d_k_cache[l], 0, cb);
        cudaMemset(gpu->d_v_cache[l], 0, cb);
        gpu->cache_len[l] = 0;
    }
    int64_t fp16_full_bytes = (int64_t)max_ctx * kv_dim * sizeof(__half) * 2 * gpu->n_gqa_layers;
    int64_t q4_0_full_bytes = ((int64_t)max_ctx * kv_dim + QK4_CACHE - 1) / QK4_CACHE * sizeof(block_q4_0_cache) * 2 * gpu->n_gqa_layers;
    printf("GPU: KV cache allocated (%d layers x %d init, max %d ctx, %s: %.0f MB used vs %.0f MB %s full)\n",
           gpu->n_gqa_layers, kv_cache_init, max_ctx,
           gpu->use_q4_0_kv_cache ? "Q4_0" : "FP16",
           (double)(gpu->use_q4_0_kv_cache ? q4_0_full_bytes : fp16_full_bytes) / (1024*1024),
           (double)fp16_full_bytes / (1024*1024),
           gpu->use_q4_0_kv_cache ? "FP16" : "FP16");

    // RoPE sin/cos table (host computed, device stored)
    float *h_sc = (float *)malloc((size_t)max_ctx * gpu->rotary_dim * sizeof(float));
    precompute_rotary_host(h_sc, max_ctx);
    gpu->d_sincos = wubu_cuda_alloc((size_t)max_ctx * gpu->rotary_dim * sizeof(float));
    wubu_cuda_to_device(h_sc, gpu->d_sincos, (size_t)max_ctx * gpu->rotary_dim * sizeof(float), gpu->stream);
    free(h_sc);

    // Scratch buffers
    gpu->d_x = wubu_cuda_alloc((size_t)chunk_sz * gpu->d_model * sizeof(float));
    gpu->d_scr = wubu_cuda_alloc((size_t)chunk_sz * q_dim_x2 * sizeof(float));
    gpu->d_gate_scr = wubu_cuda_alloc((size_t)chunk_sz * q_dim_x2 / 2 * sizeof(float));
    gpu->d_ktmp = wubu_cuda_alloc((size_t)chunk_sz * kv_dim * sizeof(float));
    gpu->d_vtmp = wubu_cuda_alloc((size_t)chunk_sz * kv_dim * sizeof(float));
    gpu->d_gout = wubu_cuda_alloc((size_t)chunk_sz * gpu->d_model * sizeof(float));

    // Score scratch for chunked attention
    size_t score_bytes = wubu_cuda_chunked_attn_query_scratch(chunk_sz, max_ctx);
    gpu->d_score_scr = wubu_cuda_alloc(score_bytes);
    {
        const int64_t kvd = (int64_t)gpu->gqa_kv_heads * gpu->gqa_head_dim;
        gpu->h_kv_stage = (float *)malloc((size_t)chunk_sz * kvd * sizeof(float));
        gpu->h_q4_stage = (uint8_t *)malloc((size_t)(chunk_sz * kvd / QK4_CACHE + 1) * 18);
    }

    // FP16 scratch for chunked attention (Q + score tile)
    // Q4_0 mode needs extra space: 2 * ATTEN_TILE * kv_dim for dequantized K/V tiles
    // FP16 mode only needs: n_q * hd + ATTEN_TILE * C
    int hp_total;
    if (gpu->use_q4_0_kv_cache) {
        hp_total = gpu->gqa_q_heads * gpu->gqa_head_dim + 2 * 16384 * kv_dim + 16384 * chunk_sz;
    } else {
        hp_total = gpu->gqa_q_heads * gpu->gqa_head_dim + 16384 * chunk_sz;
    }
    gpu->d_hp_scratch = (__half*)wubu_cuda_alloc((size_t)hp_total * sizeof(__half));

    // Q-contiguous buffer: [chunk_sz, q_dim] floats
    gpu->d_qtmp = wubu_cuda_alloc((size_t)chunk_sz * q_dim * sizeof(float));

    // ============================================================
    // Upload SSM quantized weights to GPU (kept in native Q5_K/Q6_K format)
    // ============================================================
    printf("GPU: uploading SSM quantized weights (%d SSM layers)...\n", model->n_layers - gpu->n_gqa_layers);
    {
        int n_ssm_uploaded = 0;
        double total_mb = 0;
        for (int l = 0; l < model->n_layers; l++) {
            if (!model->layers[l].is_ssm) continue;
            wubu_layer_t *layer = &model->layers[l];
            gguf_tensor_info *t;
            char name[256];

            // Initialize to NULL for safe cleanup
            gpu->d_attn_qkv_q[l] = NULL;
            gpu->d_attn_gate_q[l] = NULL;
            gpu->d_ssm_out_q[l] = NULL;
            gpu->d_qkv_f32[l] = NULL;
            gpu->d_gate_f32[l] = NULL;
            gpu->d_out_f32[l] = NULL;

            // attn_qkv: by role (qwen4exp ships fused attn_qkv_gate; the
            // hardcoded blk.N.attn_qkv.weight name found nothing on GPU).
            t = wubu_gguf_find(ctx, l, WUBU_T_ATTN_QKV);
            if (!t) { fprintf(stderr, "SSM GPU: missing attn_qkv role at layer %d\n", l); continue; }
            gguf_tensor_info *tg = wubu_gguf_find(ctx, l, WUBU_T_ATTN_GATE);
            const int fused = (!tg && t->n_dims >= 2 &&
                               t->dims[1] == (int64_t)hd.conv_dim + hd.value_dim);
            const int64_t row_bytes = gguf_raw_size(t->ggml_type, t->dims[0]);
            const int64_t qkv_rows = fused ? (int64_t)hd.conv_dim
                                           : t->dims[0] * (t->n_dims > 1 ? t->dims[1] : 1) / t->dims[0];
            const int64_t qkv_n_elems = fused ? (int64_t)hd.conv_dim * t->dims[0]
                                              : t->dims[0] * (t->n_dims > 1 ? t->dims[1] : 1);
            const int64_t qkv_raw = fused ? (int64_t)hd.conv_dim * row_bytes
                                          : gguf_raw_size(t->ggml_type, qkv_n_elems);
            gpu->ssm_qkv_type[l] = t->ggml_type;
            gpu->ssm_qkv_col_stride[l] = gguf_raw_size(t->ggml_type, fused ? (int64_t)hd.conv_dim : t->dims[1]);
            gpu->d_attn_qkv_q[l] = (uint8_t*)wubu_cuda_alloc((size_t)qkv_raw);
            cudaMemcpyAsync(gpu->d_attn_qkv_q[l], (const uint8_t*)ctx->data_blob + t->data_offset,
                           (size_t)qkv_raw, cudaMemcpyHostToDevice, gpu->stream);
            total_mb += qkv_raw / (1024.0 * 1024.0);
            // F32 dequant disabled (dead code — forward_full() uses quantized row_major kernel)
            // Saves ~2.2 GB VRAM. Struct fields d_qkv_f32[] preserved for init/free compatibility.
#if 0
            {
                float *h_f32 = (float*)malloc((size_t)qkv_n_elems * sizeof(float));
                int n_read = gguf_read_tensor_f32(ctx, t, h_f32, qkv_n_elems);
                if (h_f32 && n_read > 0) {
                    gpu->d_qkv_f32[l] = wubu_cuda_alloc((size_t)qkv_n_elems * sizeof(float));
                    wubu_cuda_to_device(h_f32, gpu->d_qkv_f32[l], (size_t)qkv_n_elems * sizeof(float), gpu->stream);
                    total_mb += (double)qkv_n_elems * sizeof(float) / (1024.0 * 1024.0);
                }
                free(h_f32);
            }
#endif

            // attn_gate: separate tensor, or the fused tensor's tail rows.
            if (fused) {
                const int64_t gate_raw = (int64_t)hd.value_dim * row_bytes;
                gpu->ssm_gate_type[l] = gpu->ssm_qkv_type[l];
                gpu->ssm_gate_col_stride[l] = gguf_raw_size(gpu->ssm_qkv_type[l], (int64_t)hd.value_dim);
                gpu->d_attn_gate_q[l] = (uint8_t*)wubu_cuda_alloc((size_t)gate_raw);
                cudaMemcpyAsync(gpu->d_attn_gate_q[l],
                                (const uint8_t*)ctx->data_blob + t->data_offset + (int64_t)hd.conv_dim * row_bytes,
                                (size_t)gate_raw, cudaMemcpyHostToDevice, gpu->stream);
                total_mb += gate_raw / (1024.0 * 1024.0);
            } else {
            snprintf(name, sizeof(name), "blk.%d.attn_gate.weight", l);
            t = gguf_find_tensor(ctx, name);
            if (!t) { fprintf(stderr, "SSM GPU: missing %s\n", name); continue; }
            int64_t gate_n_elems = t->dims[0] * (t->n_dims > 1 ? t->dims[1] : 1);
            int64_t gate_raw = gguf_raw_size(t->ggml_type, gate_n_elems);
            gpu->ssm_gate_type[l] = t->ggml_type;
            gpu->ssm_gate_col_stride[l] = gguf_raw_size(t->ggml_type, t->dims[1] > 0 ? t->dims[1] : t->dims[0]);
            gpu->d_attn_gate_q[l] = (uint8_t*)wubu_cuda_alloc((size_t)gate_raw);
            cudaMemcpyAsync(gpu->d_attn_gate_q[l], (const uint8_t*)ctx->data_blob + t->data_offset,
                           (size_t)gate_raw, cudaMemcpyHostToDevice, gpu->stream);
            total_mb += gate_raw / (1024.0 * 1024.0);
            // F32 dequant disabled (dead code)
#if 0
            {
                float *hf = (float*)malloc((size_t)gate_n_elems * sizeof(float));
                if (hf && gguf_read_tensor_f32(ctx, t, hf, gate_n_elems) > 0) {
                    gpu->d_gate_f32[l] = wubu_cuda_alloc((size_t)gate_n_elems * sizeof(float));
                    wubu_cuda_to_device(hf, gpu->d_gate_f32[l], (size_t)gate_n_elems * sizeof(float), gpu->stream);
                    total_mb += (double)gate_n_elems * sizeof(float) / (1024.0 * 1024.0);
                }
                free(hf);
            }
#endif
            }  // else (separate attn_gate tensor)

            // ssm_out.weight (Q6_K)
            snprintf(name, sizeof(name), "blk.%d.ssm_out.weight", l);
            t = gguf_find_tensor(ctx, name);
            if (!t) { fprintf(stderr, "SSM GPU: missing %s\n", name); continue; }
            int64_t out_n_elems = t->dims[0] * (t->n_dims > 1 ? t->dims[1] : 1);
            int64_t out_raw = gguf_raw_size(t->ggml_type, out_n_elems);
            gpu->ssm_out_type[l] = t->ggml_type;
            gpu->ssm_out_col_stride[l] = gguf_raw_size(t->ggml_type, t->dims[1] > 0 ? t->dims[1] : t->dims[0]);
            gpu->d_ssm_out_q[l] = (uint8_t*)wubu_cuda_alloc((size_t)out_raw);
            cudaMemcpyAsync(gpu->d_ssm_out_q[l], (const uint8_t*)ctx->data_blob + t->data_offset,
                           (size_t)out_raw, cudaMemcpyHostToDevice, gpu->stream);
            total_mb += out_raw / (1024.0 * 1024.0);
            // F32 dequant disabled (dead code)
#if 0
            {
                float *hf = (float*)malloc((size_t)out_n_elems * sizeof(float));
                if (hf && gguf_read_tensor_f32(ctx, t, hf, out_n_elems) > 0) {
                    gpu->d_out_f32[l] = wubu_cuda_alloc((size_t)out_n_elems * sizeof(float));
                    wubu_cuda_to_device(hf, gpu->d_out_f32[l], (size_t)out_n_elems * sizeof(float), gpu->stream);
                    total_mb += (double)out_n_elems * sizeof(float) / (1024.0 * 1024.0);
                }
                free(hf);
            }
#endif

            // Upload SSM small F32 weights
            {
                // ssm_beta.weight [d_model, dt_rank]
                snprintf(name, sizeof(name), "blk.%d.ssm_beta.weight", l);
                t = gguf_find_tensor(ctx, name);
                if (t) {
                    float *h_buf = (float*)malloc(gpu->d_model * gpu->dt_rank * sizeof(float));
                    if (h_buf && gguf_read_tensor_f32(ctx, t, h_buf, gpu->d_model * gpu->dt_rank) > 0) {
                        gpu->d_ssm_beta[l] = wubu_cuda_alloc(gpu->d_model * gpu->dt_rank * sizeof(float));
                        wubu_cuda_to_device(h_buf, gpu->d_ssm_beta[l], gpu->d_model * gpu->dt_rank * sizeof(float), gpu->stream);
                    }
                    free(h_buf);
                }

                // ssm_alpha.weight [d_model, dt_rank]
                snprintf(name, sizeof(name), "blk.%d.ssm_alpha.weight", l);
                t = gguf_find_tensor(ctx, name);
                if (t) {
                    float *h_buf = (float*)malloc(gpu->d_model * gpu->dt_rank * sizeof(float));
                    if (h_buf && gguf_read_tensor_f32(ctx, t, h_buf, gpu->d_model * gpu->dt_rank) > 0) {
                        gpu->d_ssm_alpha[l] = wubu_cuda_alloc(gpu->d_model * gpu->dt_rank * sizeof(float));
                        wubu_cuda_to_device(h_buf, gpu->d_ssm_alpha[l], gpu->d_model * gpu->dt_rank * sizeof(float), gpu->stream);
                    }
                    free(h_buf);
                }

                // ssm_dt.bias [dt_rank]
                snprintf(name, sizeof(name), "blk.%d.ssm_dt.bias", l);
                t = gguf_find_tensor(ctx, name);
                if (t) {
                    float *h_buf = (float*)malloc(gpu->dt_rank * sizeof(float));
                    if (h_buf && gguf_read_tensor_f32(ctx, t, h_buf, gpu->dt_rank) > 0) {
                        gpu->d_ssm_dt_bias[l] = wubu_cuda_alloc(gpu->dt_rank * sizeof(float));
                        wubu_cuda_to_device(h_buf, gpu->d_ssm_dt_bias[l], gpu->dt_rank * sizeof(float), gpu->stream);
                    }
                    free(h_buf);
                }

                // ssm_a [dt_rank]
                snprintf(name, sizeof(name), "blk.%d.ssm_a", l);
                t = gguf_find_tensor(ctx, name);
                if (t) {
                    float *h_buf = (float*)malloc(gpu->dt_rank * sizeof(float));
                    if (h_buf && gguf_read_tensor_f32(ctx, t, h_buf, gpu->dt_rank) > 0) {
                        gpu->d_ssm_a[l] = wubu_cuda_alloc(gpu->dt_rank * sizeof(float));
                        wubu_cuda_to_device(h_buf, gpu->d_ssm_a[l], gpu->dt_rank * sizeof(float), gpu->stream);
                    }
                    free(h_buf);
                }

                // ssm_conv1d.weight [conv_kernel, conv_dim]
                snprintf(name, sizeof(name), "blk.%d.ssm_conv1d.weight", l);
                t = gguf_find_tensor(ctx, name);
                if (t) {
                    float *h_buf = (float*)malloc(gpu->conv_kernel * gpu->conv_dim * sizeof(float));
                    if (h_buf && gguf_read_tensor_f32(ctx, t, h_buf, gpu->conv_kernel * gpu->conv_dim) > 0) {
                        gpu->d_ssm_conv1d[l] = wubu_cuda_alloc(gpu->conv_kernel * gpu->conv_dim * sizeof(float));
                        wubu_cuda_to_device(h_buf, gpu->d_ssm_conv1d[l], gpu->conv_kernel * gpu->conv_dim * sizeof(float), gpu->stream);
                    }
                    free(h_buf);
                }

                // ssm_norm.weight [ssm_d_state]
                snprintf(name, sizeof(name), "blk.%d.ssm_norm.weight", l);
                t = gguf_find_tensor(ctx, name);
                if (t) {
                    float *h_buf = (float*)malloc(gpu->ssm_d_state * sizeof(float));
                    if (h_buf && gguf_read_tensor_f32(ctx, t, h_buf, gpu->ssm_d_state) > 0) {
                        gpu->d_ssm_norm[l] = wubu_cuda_alloc(gpu->ssm_d_state * sizeof(float));
                        wubu_cuda_to_device(h_buf, gpu->d_ssm_norm[l], gpu->ssm_d_state * sizeof(float), gpu->stream);
                    }
                    free(h_buf);
                }
            }

            n_ssm_uploaded++;
        }
        cudaStreamSynchronize(gpu->stream);
        printf("GPU: SSM quantized weights uploaded: %d layers, %.0f MB\n", n_ssm_uploaded, total_mb);
    cudaStreamSynchronize(gpu->stream);  // ensure all async uploads complete
    }

    cudaStreamSynchronize(gpu->stream);
    gpu->initialized = true;
    model->gpu_ctx = (void *)gpu;
    model->backend = wubu_backend_cuda_get();

    // Allocate SSM output buffers (reused per-layer, sized for max chunk)
    gpu->d_ssm_qkv_out = wubu_cuda_alloc((size_t)gpu->chunk_sz * gpu->conv_dim * sizeof(float));
    gpu->d_ssm_z_out   = wubu_cuda_alloc((size_t)gpu->chunk_sz * gpu->d_inner * sizeof(float));
    printf("GPU: SSM output buffers: %d x %dx%d floats\n", gpu->chunk_sz, gpu->conv_dim, gpu->d_inner);

    // Allocate SSM full forward scratch buffer
    // The wubu_cuda_ssm_forward uses a large scratch; compute needed size
    size_t ssm_scratch_needed = (size_t)wubu_cuda_ssm_forward_query_scratch(gpu->chunk_sz, 1,
        gpu->conv_dim, gpu->d_inner, gpu->dt_rank, gpu->conv_kernel);
    // Also need room for conv_input which depends on conv_kernel-1 overhead
    size_t ssm_scratch_extra = (size_t)gpu->chunk_sz * (gpu->conv_dim * 4 + gpu->d_inner * 4 + gpu->dt_rank * 8);
    gpu->d_ssm_scratch_sz = (ssm_scratch_needed > ssm_scratch_extra) ? ssm_scratch_needed : ssm_scratch_extra;
    gpu->d_ssm_scratch = wubu_cuda_alloc(gpu->d_ssm_scratch_sz);
    printf("GPU: SSM scratch buffer: %zu MB\n", gpu->d_ssm_scratch_sz / (1024*1024));

    // Initialize GPU MoE lookup tables (IQ2_XXS grid in constant memory)
    wubu_gpu_moe_init();
    printf("GPU: MoE lookup tables initialized\n");

    // Per-expert VRAM residency pool (policy in wubu_expert_residency;
    // device buffers allocated lazily per slot on first use).
    {
        int n_experts = DEF_N_EXPERTS;
        for (int l = 0; l < model->n_layers; l++) {
            if (model->layers[l].moe.n_experts_loaded > 0) {
                n_experts = model->layers[l].moe.n_experts_loaded;
                break;
            }
        }
        int resid_slots = 1024;
        if (const char *env = getenv("WUBU_RESIDENCY_SLOTS")) {
            int v = atoi(env);
            if (v > 0) resid_slots = v;
        } else if (resid_slots_from_plan == 0) {
            resid_slots = 0;  /* planner budget too small: naive path */
        } else if (resid_slots_from_plan > 0) {
            resid_slots = resid_slots_from_plan;
        }
        gpu->moe_residency = (resid_slots > 0)
            ? (wubu_expert_residency_t *)calloc(1, sizeof(wubu_expert_residency_t)) : NULL;
        if (resid_slots == 0) {
            printf("GPU: MoE residency disabled by VRAM plan (host-upload path)\n");
        } else if (gpu->moe_residency &&
            wubu_expert_residency_init(gpu->moe_residency, resid_slots,
                                       model->n_layers, n_experts) == 0) {
            gpu->resid_slots = resid_slots;
            gpu->resid_gate = (uint8_t **)calloc((size_t)resid_slots, sizeof(uint8_t *));
            gpu->resid_up = (uint8_t **)calloc((size_t)resid_slots, sizeof(uint8_t *));
            gpu->resid_down = (uint8_t **)calloc((size_t)resid_slots, sizeof(uint8_t *));
            cudaStreamCreateWithFlags(&gpu->prefetch_stream, cudaStreamNonBlocking);
            cudaEventCreateWithFlags(&gpu->moe_kernel_event, cudaEventDisableTiming);
            cudaEventRecord(gpu->moe_kernel_event, gpu->stream);
            printf("GPU: MoE expert residency: %d slots, %d layers x %d experts\n",
                   resid_slots, model->n_layers, n_experts);
        } else {
            free(gpu->moe_residency);
            gpu->moe_residency = NULL;
            fprintf(stderr, "GPU: MoE residency init failed; host-upload path\n");
        }
    }

    // Allocate MoE persistent buffers (for 8 active experts)
    // 557056 = max per-expert raw size (IQ4_XS at 136 bytes/block × 4096 blocks)
    const int64_t moe_bytes = 557056;
    gpu->d_moe_gate    = (uint8_t*)wubu_cuda_alloc((size_t)(8 * moe_bytes));
    gpu->d_moe_up      = (uint8_t*)wubu_cuda_alloc((size_t)(8 * moe_bytes));
    gpu->d_moe_down    = (uint8_t*)wubu_cuda_alloc((size_t)(8 * moe_bytes));
    gpu->d_moe_x       = wubu_cuda_alloc((size_t)gpu->d_model * sizeof(float));
    gpu->d_moe_out     = wubu_cuda_alloc((size_t)(8 * gpu->d_model * sizeof(float)));
    gpu->d_moe_weights = wubu_cuda_alloc((size_t)(8 * sizeof(float)));
    printf("GPU: MoE buffers allocated (3x%dKB + %dKB)\n",
           (int)(8 * moe_bytes / 1024), (int)(8 * gpu->d_model * 4 / 1024));

    // Allocate SSM recurrence state: one [ssm_v_heads][ssm_d_state][ssm_d_state] per SSM layer
    gpu->d_ssm_state = (float**)calloc(gpu->n_layers, sizeof(float*));
    gpu->d_conv_state = (float**)calloc(gpu->n_layers, sizeof(float*));  // may be NULL for GQA layers
    for (int l = 0; l < gpu->n_layers; l++) {
        if (model->layers[l].is_ssm) {
            gpu->d_ssm_state[l] = wubu_cuda_alloc(
                (size_t)gpu->ssm_v_heads * gpu->ssm_d_state * gpu->ssm_d_state * sizeof(float));
            cudaMemsetAsync(gpu->d_ssm_state[l], 0,
                (size_t)gpu->ssm_v_heads * gpu->ssm_d_state * gpu->ssm_d_state * sizeof(float),
                gpu->stream);
            // Also allocate GPU conv state
            gpu->d_conv_state[l] = wubu_cuda_alloc(
                (size_t)(gpu->conv_kernel - 1) * gpu->conv_dim * sizeof(float));
            cudaMemsetAsync(gpu->d_conv_state[l], 0,
                (size_t)(gpu->conv_kernel - 1) * gpu->conv_dim * sizeof(float),
                gpu->stream);
        } else {
            gpu->d_ssm_state[l] = NULL;
            gpu->d_conv_state[l] = NULL;
        }
    }
    cudaStreamSynchronize(gpu->stream);
    printf("GPU: SSM state allocated: %d SSM layers × %d V_HEADS × %d D_STATE²\n",
           gpu->n_gqa_layers, gpu->ssm_v_heads, gpu->ssm_d_state);

    // Pre-allocate SSM recurrence temp buffers
    gpu->d_ssm_q_all = wubu_cuda_alloc((size_t)gpu->ssm_v_heads * gpu->ssm_d_state * sizeof(float));
    gpu->d_ssm_k_all = wubu_cuda_alloc((size_t)gpu->ssm_v_heads * gpu->ssm_d_state * sizeof(float));
    gpu->d_ssm_v_all = wubu_cuda_alloc((size_t)gpu->ssm_v_heads * gpu->ssm_d_state * sizeof(float));
    gpu->d_ssm_beta_arr = wubu_cuda_alloc((size_t)gpu->ssm_v_heads * sizeof(float));
    gpu->d_ssm_gate_arr = wubu_cuda_alloc((size_t)gpu->ssm_v_heads * sizeof(float));
    gpu->d_ssm_delta_out = wubu_cuda_alloc((size_t)gpu->ssm_v_heads * gpu->ssm_d_state * sizeof(float));
    printf("GPU: SSM temp buffers allocated\n");

    printf("GPU: SSM recurrence buffers allocated (%d heads × %d state)\n",
           gpu->ssm_v_heads, gpu->ssm_d_state);

    printf("GPU: init complete (1040.0 MB GQA weights)\n");
    const char *gqa_win = getenv("GQA_WINDOW");
    if (gqa_win) {
        gpu->attn_window = atoi(gqa_win);
        printf("GPU: sliding window attention active (window=%d tokens)\n", gpu->attn_window);
    }
    g_use_gpu_backend = 1;  /* signal wubu_ssm.c proj_matmul to use GPU quantized matmul */
    printf("GPU: GQA acceleration active (max_ctx=%d, chunk=%d)\n", max_ctx, chunk_sz);
    return 1;
}

/* Host-side Q4_0 quantize for KV cache blocks (32 elems/block: f16 scale
 * amax/7 + 4-bit codes offset by 8). The GPU quantize kernel never
 * launched reliably across modules ("invalid device symbol", proven
 * 2026-12-06: cache stayed zeroed while tokens still matched — the
 * prefill attention was running on a zero K tile). Host cost per chunk
 * is microseconds; correctness first. */
static void quant_q4_0_host(const float *in, int64_t n_elems, uint8_t *blocks) {
    const int64_t nb = (n_elems + QK4_CACHE - 1) / QK4_CACHE;
    for (int64_t b = 0; b < nb; b++) {
        const float *xb = in + b * QK4_CACHE;
        float amax = 0.0f;
        for (int i = 0; i < QK4_CACHE; i++) { float a = fabsf(xb[i]); if (a > amax) amax = a; }
        uint16_t *ds = (uint16_t *)(blocks + b * 18);
        uint8_t *qs = blocks + b * 18 + 2;
        memset(qs, 0, 16);
        if (amax == 0.0f) { *ds = 0; continue; }
        float d = amax / 7.0f, id = 1.0f / d;
        { __half hd = __float2half(d); memcpy(ds, &hd, 2); }
        for (int i = 0; i < QK4_CACHE; i++) {
            /* Round-to-nearest (llama.cpp Q4_0 semantics). Truncation here
             * gave one-sided error (mean -d/2 per block): attention output
             * cos stuck at 0.958 vs CPU for any C — proven 2026-12-06 by
             * exact float32 replication of quantize+dequantize. */
            int q = (int)lrintf(xb[i] * id) + 8;
            if (q < 0) q = 0; if (q > 15) q = 15;
            qs[i / 2] |= (uint8_t)(q << (4 * (i % 2)));
        }
    }
}

// ================================================================
// GPU GQA Forward: process one GQA layer on GPU
// Input:  h_norm [C, D_MODEL] — already RMSNorm'd on CPU
// Output: h_attn [C, D_MODEL] — attention output (will be resid-added on CPU)
// Also appends K,V to persistent GPU KV cache.
// ================================================================
extern "C"
int wubu_model_gpu_chunk_sz(wubu_model_t *model) {
    gpu_ctx_t *gpu = (gpu_ctx_t *)model->gpu_ctx;
    return gpu ? gpu->chunk_sz : 0;
}

extern "C"
int wubu_model_gpu_gqa_forward(wubu_model_t *model, int layer_idx,
                                const float *h_norm, int C, float *h_attn) {
    gpu_ctx_t *gpu = (gpu_ctx_t *)model->gpu_ctx;
    if (!gpu || !gpu->initialized) return 0;
    if (model->layers[layer_idx].is_ssm) return 0;

    gpu_gqa_layer_t *gw = &gpu->gqa_weights[layer_idx];
    if (!gw->d_attn_q) return 0;

    cublasHandle_t ch = gpu->handle;
    cudaStream_t st = gpu->stream;
    const int q_dim = gpu->gqa_q_heads * gpu->gqa_head_dim;
    const int q_dim_x2 = q_dim * 2;
    const int kv_dim = gpu->gqa_kv_heads * gpu->gqa_head_dim;

    // Upload normed input to GPU
    cudaMemcpyAsync(gpu->d_x, h_norm, (size_t)C * gpu->d_model * sizeof(float),
                    cudaMemcpyHostToDevice, st);

    // === Q (fused Q+gate), K, V projections via cuBLAS ===
    wubu_cuda_matmul(ch, gpu->d_x, C, gpu->d_model, gw->d_attn_q, q_dim_x2, gpu->d_scr, 1.0f, 0.0f);
    wubu_cuda_matmul(ch, gpu->d_x, C, gpu->d_model, gw->d_attn_k, kv_dim, gpu->d_ktmp, 1.0f, 0.0f);
    wubu_cuda_matmul(ch, gpu->d_x, C, gpu->d_model, gw->d_attn_v, kv_dim, gpu->d_vtmp, 1.0f, 0.0f);

    // === Extract Q and gate from fused ===
    wubu_cuda_copy_q_from_fused(gpu->d_qtmp, gpu->d_scr, C, q_dim, gpu->gqa_head_dim, st);
    /* Gate extraction MUST NOT be in-place: dst[i] reads src[i+delta] with
     * delta>0 — parallel threads clobber unread gate halves (proven by
     * dump divergence at C>=61; argmax luck had hidden it at C=5). */
    wubu_cuda_copy_gate_from_fused(gpu->d_gate_scr, gpu->d_scr, C, q_dim, gpu->gqa_head_dim, st);

    // === RMSNorm Q and K ===
    wubu_cuda_rms_norm_heads(C * gpu->gqa_q_heads, gpu->gqa_head_dim,
        gpu->d_qtmp, gw->d_q_norm_w, 1e-6f, gpu->d_qtmp, st);
    wubu_cuda_rms_norm_heads(C * gpu->gqa_kv_heads, gpu->gqa_head_dim,
        gpu->d_ktmp, gw->d_k_norm_w, 1e-6f, gpu->d_ktmp, st);

    // === Apply RoPE to Q and K ===
    int cache_start = gpu->cache_len[layer_idx];
    wubu_cuda_apply_rotary_to_qk(gpu->d_qtmp, gpu->d_ktmp,
        /* B=1, T=C: passing (C,C) made the kernel enumerate C*C token
         * slots and write C^2*q_dim floats into chunk-sized buffers —
         * illegal memory access at C=256 (proven 2026-12-06). */
        1, C, gpu->gqa_q_heads, gpu->gqa_kv_heads, gpu->gqa_head_dim,
        gpu->rotary_dim,
        gpu->d_sincos + (size_t)cache_start * gpu->rotary_dim, st);

    // === Append K, V to persistent cache (F32→Q4_0 or F32→FP16) ===
    int total_needed = cache_start + C;
    if (total_needed > gpu->cache_cap[layer_idx]) {
        // Grow cache: double capacity up to max_ctx
        int new_cap = gpu->cache_cap[layer_idx] * 2;
        if (new_cap > gpu->max_ctx) new_cap = gpu->max_ctx;
        if (new_cap < total_needed) new_cap = total_needed;
        size_t new_bytes, old_bytes;
        if (gpu->use_q4_0_kv_cache) {
            int64_t n_blocks_new = ((int64_t)new_cap * kv_dim + QK4_CACHE - 1) / QK4_CACHE;
            int64_t n_blocks_old = ((int64_t)gpu->cache_cap[layer_idx] * kv_dim + QK4_CACHE - 1) / QK4_CACHE;
            new_bytes = (size_t)n_blocks_new * sizeof(block_q4_0_cache);
            old_bytes = (size_t)n_blocks_old * sizeof(block_q4_0_cache);
        } else {
            new_bytes = (size_t)new_cap * kv_dim * sizeof(__half);
            old_bytes = (size_t)gpu->cache_cap[layer_idx] * kv_dim * sizeof(__half);
        }

        void *new_k = wubu_cuda_alloc(new_bytes);
        void *new_v = wubu_cuda_alloc(new_bytes);
        if (!new_k || !new_v) {
            fprintf(stderr, "GPU: KV cache grow failed for layer %d (%d->%d)\n",
                    layer_idx, gpu->cache_cap[layer_idx], new_cap);
            wubu_cuda_free((float*)new_k);
            wubu_cuda_free((float*)new_v);
            return 0;
        }
        cudaMemcpyAsync(new_k, gpu->d_k_cache[layer_idx], old_bytes,
                        cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(new_v, gpu->d_v_cache[layer_idx], old_bytes,
                        cudaMemcpyDeviceToDevice, st);
        wubu_cuda_free((float*)gpu->d_k_cache[layer_idx]);
        wubu_cuda_free((float*)gpu->d_v_cache[layer_idx]);
        gpu->d_k_cache[layer_idx] = new_k;
        gpu->d_v_cache[layer_idx] = new_v;
        gpu->cache_cap[layer_idx] = new_cap;
        fprintf(stderr, "GPU: KV cache layer %d grew to %d\n", layer_idx, new_cap);
    }

    int n_elems_k = C * kv_dim;
    int block = 256;

    if (gpu->use_q4_0_kv_cache) {
        // Q4_0 path: host-quantize F32 K/V (download, quantize, upload).
        const int n_q4_blocks = (n_elems_k + QK4_CACHE - 1) / QK4_CACHE;
        const size_t q4_bytes = (size_t)n_q4_blocks * 18;
        const size_t cache_off = (size_t)cache_start * kv_dim / QK4_CACHE * 18;

        cudaMemcpyAsync(gpu->h_kv_stage, gpu->d_ktmp, (size_t)n_elems_k * sizeof(float),
                        cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        quant_q4_0_host(gpu->h_kv_stage, n_elems_k, gpu->h_q4_stage);
        /* Sync upload: h_q4_stage is reused for V next — async would race
         * (K cache blocks overwritten by V quantize output). */
        cudaMemcpy((uint8_t*)gpu->d_k_cache[layer_idx] + cache_off, gpu->h_q4_stage,
                        q4_bytes, cudaMemcpyHostToDevice);

        cudaMemcpyAsync(gpu->h_kv_stage, gpu->d_vtmp, (size_t)n_elems_k * sizeof(float),
                        cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        quant_q4_0_host(gpu->h_kv_stage, n_elems_k, gpu->h_q4_stage);
        cudaMemcpy((uint8_t*)gpu->d_v_cache[layer_idx] + cache_off, gpu->h_q4_stage,
                        q4_bytes, cudaMemcpyHostToDevice);

        // Update cache length
        gpu->cache_len[layer_idx] = cache_start + C;

        // === Chunked attention (Q4_0 KV cache) ===
        /* C==1 also goes through the chunked path: the fused decode
         * wrapper's kernels live in the same TU region whose launches
         * fail ("invalid device symbol" — proven 2026-12-06). */
        wubu_cuda_chunked_attn_q4_0(ch, st, C, cache_start + C,
            gpu->d_qtmp, gpu->d_k_cache[layer_idx], gpu->d_v_cache[layer_idx],
            gpu->d_gate_scr, gw->d_attn_out_w, gpu->d_gout, gpu->d_score_scr,
            gpu->d_hp_scratch, gpu->attn_window);
    } else {
        // FP16 path: convert F32 K→FP16, write to cache
        int grid = (n_elems_k + block - 1) / block;
        f32_to_f16_kernel<<<grid, block, 0, st>>>(gpu->d_ktmp,
            (__half*)gpu->d_score_scr, n_elems_k);
        cudaMemcpyAsync((__half*)gpu->d_k_cache[layer_idx] + (size_t)cache_start * kv_dim,
                        gpu->d_score_scr, (size_t)n_elems_k * sizeof(__half),
                        cudaMemcpyDeviceToDevice, st);

        // Convert F32 V→FP16, write to cache
        f32_to_f16_kernel<<<grid, block, 0, st>>>(gpu->d_vtmp,
            (__half*)gpu->d_score_scr, n_elems_k);
        cudaMemcpyAsync((__half*)gpu->d_v_cache[layer_idx] + (size_t)cache_start * kv_dim,
                        gpu->d_score_scr, (size_t)n_elems_k * sizeof(__half),
                        cudaMemcpyDeviceToDevice, st);

        // Update cache length
        gpu->cache_len[layer_idx] = cache_start + C;

        // === Chunked attention (FP16 KV cache) with optional sliding window ===
        wubu_cuda_chunked_attn_fp16(ch, st, C, cache_start + C,
            gpu->d_qtmp, gpu->d_k_cache[layer_idx], gpu->d_v_cache[layer_idx],
            gpu->d_gate_scr, gw->d_attn_out_w, gpu->d_gout, gpu->d_score_scr,
            gpu->d_hp_scratch, gpu->attn_window);
    }

    // Download output back to CPU
    cudaMemcpyAsync(h_attn, gpu->d_gout, (size_t)C * D_MODEL * sizeof(float),
                    cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);

    return 1;
}

// ================================================================
// GPU SSM hybrid forward: 3 quantized matmuls on GPU, rest on CPU.
// Uploads x, runs Q5_K/Q6_K matmuls, downloads results.
// Uses pre-allocated d_ssm_qkv_out/d_ssm_z_out buffers.
// ================================================================
extern "C"
int wubu_model_gpu_ssm_project(wubu_model_t *model, int layer_idx,
                                const float *h_norm, int C,
                                float *qkv_out, float *z_out,
                                float *ssm_out_out) {
    gpu_ctx_t *gpu = (gpu_ctx_t *)model->gpu_ctx;
    if (!gpu || !gpu->initialized) return 0;
    if (!model->layers[layer_idx].is_ssm) return 0;
    if (model->layers[layer_idx].ssm.attn_qkv_weight_q == NULL) return 0;
    if (!gpu->d_attn_qkv_q[layer_idx] || !gpu->d_attn_gate_q[layer_idx]) return 0;

    cudaStream_t st = gpu->stream;
    const int chunk = gpu->chunk_sz > 0 ? gpu->chunk_sz : 256;

    /* Device scratch (d_x, d_ssm_qkv_out, d_ssm_z_out) is sized for ONE
     * chunk, but the caller passes all N prefill tokens at once. Process
     * in chunk_sz sub-batches: a single C-token upload exceeded the
     * allocations and cudaMemcpy failed "invalid argument" (transfer
     * size > allocation), silently leaving zero projections (proven
     * 2026-12-06 at C=351 with chunk=256). */
    for (int off = 0; off < C; off += chunk) {
        int cc = C - off < chunk ? C - off : chunk;
        if (cudaMemcpyAsync(gpu->d_x, h_norm + (size_t)off * D_MODEL,
                            (size_t)cc * D_MODEL * sizeof(float),
                            cudaMemcpyHostToDevice, st) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
        if (!wubu_cuda_quant_matmul_batched(gpu->d_x, cc,
                gpu->d_attn_qkv_q[layer_idx], gpu->ssm_qkv_type[layer_idx],
                D_MODEL, CONV_DIM, gpu->d_ssm_qkv_out, st)) return 0;
        if (!wubu_cuda_quant_matmul_batched(gpu->d_x, cc,
                gpu->d_attn_gate_q[layer_idx], gpu->ssm_gate_type[layer_idx],
                D_MODEL, VALUE_DIM, gpu->d_ssm_z_out, st)) return 0;
        if (cudaMemcpyAsync(qkv_out + (size_t)off * CONV_DIM, gpu->d_ssm_qkv_out,
                            (size_t)cc * CONV_DIM * sizeof(float),
                            cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
        if (cudaMemcpyAsync(z_out + (size_t)off * VALUE_DIM, gpu->d_ssm_z_out,
                            (size_t)cc * VALUE_DIM * sizeof(float),
                            cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
    }
    cudaStreamSynchronize(st);
    if (cudaGetLastError() != cudaSuccess) return 0;
    /* ssm_out projection is CPU-handled (ssm_out_out unused), as before. */
    (void)ssm_out_out;
    return 1;
}

// GPU MoE expert forward: replaces 8 expert matmuls with GPU quantized kernel
// Input: x_s [D_MODEL], top-8 expert indices + weights
// Uses per-layer expert cache: on cache hit, reads weights directly from GPU
// (no H2D transfer). On cache miss, uploads and updates cache.
// Shared expert and router remain on CPU.
extern "C"
static int gpu_residency_disabled(void) {
    static int disabled = -1;
    if (disabled < 0) disabled = getenv("WUBU_NO_RESIDENCY") ? 1 : 0;
    return disabled;
}

static int gpu_residency_ensure_slot(gpu_ctx_t *gpu, int slot) {
    if (gpu->resid_gate[slot]) return 0;
    cudaError_t e1 = cudaMalloc(&gpu->resid_gate[slot], (size_t)gpu->resid_gate_bytes);
    if (e1 != cudaSuccess) {
        if (getenv("WUBU_RESIDENCY_TRACE"))
            fprintf(stderr, "ENSURE FAIL slot=%d gate err=%s\n", slot, cudaGetErrorString(e1));
        return -1;
    }
    cudaError_t e2 = cudaMalloc(&gpu->resid_up[slot], (size_t)gpu->resid_up_bytes);
    if (e2 != cudaSuccess) {
        if (getenv("WUBU_RESIDENCY_TRACE"))
            fprintf(stderr, "ENSURE FAIL slot=%d up err=%s (gate ptr now set!)\n", slot, cudaGetErrorString(e2));
        return -1;
    }
    cudaError_t e3 = cudaMalloc(&gpu->resid_down[slot], (size_t)gpu->resid_down_bytes);
    if (e3 != cudaSuccess) {
        if (getenv("WUBU_RESIDENCY_TRACE"))
            fprintf(stderr, "ENSURE FAIL slot=%d down err=%s\n", slot, cudaGetErrorString(e3));
        return -1;
    }
    return 0;
}

static int gpu_residency_ensure_slots(gpu_ctx_t *gpu, const int *slots, int n) {
    for (int i = 0; i < n; i++)
        if (gpu_residency_ensure_slot(gpu, slots[i]) != 0) return -1;
    return 0;
}

/* Upload one expert tensor: via pinned bounce when available (host
 * memcpy is fast, pinned H2D runs at PCIe rate), else direct pageable. */
static inline cudaError_t resid_upload(uint8_t *dst, uint8_t *pin, const uint8_t *src,
                                       size_t n, cudaStream_t st) {
    if (pin) {
        memcpy(pin, src, n);
        return cudaMemcpyAsync(dst, pin, n, cudaMemcpyHostToDevice, st);
    }
    return cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, st);
}

static int wubu_model_gpu_moe_experts_locked(
    const moe_weights_t *w,
    const float *x_s,
    const int *indices_s,        // [8] expert indices
    const float *weights_s,      // [8] routing weights
    float *expert_contribs,
    void *model_ptr);            // wubu_model_t* for CUDA stream access

int wubu_model_gpu_moe_experts(
    const moe_weights_t *w,
    const float *x_s,
    const int *indices_s,
    const float *weights_s,
    float *expert_contribs,
    void *model_ptr)
{
    /* SERIALIZE: prefill calls this concurrently from OpenMP token
     * threads. The residency policy, slot buffers and MoE scratch all
     * assume one caller; concurrent route() calls pick the same EMPTY
     * slot for different experts (proven by tid tracing 2026-12-06).
     * Kernel launches serialize on gpu->stream anyway, so the lock
     * costs ~nothing. */
    static pthread_mutex_t moe_lock = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&moe_lock);
    int r = wubu_model_gpu_moe_experts_locked(w, x_s, indices_s, weights_s,
                                              expert_contribs, model_ptr);
    pthread_mutex_unlock(&moe_lock);
    return r;
}

static int wubu_model_gpu_moe_experts_locked(
    const moe_weights_t *w,
    const float *x_s,
    const int *indices_s,        // [8] expert indices
    const float *weights_s,      // [8] routing weights
    float *expert_contribs,
    void *model_ptr)             // wubu_model_t* for CUDA stream access
{
    if (!w->ffn_gate_exps_q) return 0;
    struct timespec _ts0, _ts1;
    const int _prof = getenv("WUBU_MOE_PROFILE") != NULL;
    if (_prof) clock_gettime(CLOCK_MONOTONIC, &_ts0);
    // Get CUDA stream from model's GPU context
    wubu_model_t *model = (wubu_model_t *)model_ptr;
    gpu_ctx_t *gpu = (gpu_ctx_t *)model->gpu_ctx;
    if (!gpu || !gpu->initialized) return 0;
    cudaStream_t stream = gpu->stream;

    /* Refuse the shape this kernel build was not made for. Without this, the byte counts computed
     * below (from the model's dims) are handed to a kernel built for other dims, which reads a
     * different amount per expert and returns plausible-looking garbage. */
    static int shape_ok = -1;
    if (shape_ok < 0) {
        shape_ok = wubu_gpu_moe_supports(D_MODEL, D_FF);
        if (!shape_ok)
            fprintf(stderr, "GPU MoE SKIPPED: kernel build does not support d_model=%d d_ff=%d "
                            "(CPU path stays authoritative)\n", D_MODEL, D_FF);
    }
    if (!shape_ok) return 0;
    /* Decline (caller falls back to CPU) on expert types dot_q8 cannot
     * compute — returning zeros here silently produced garbage. */
    {
        int gt = w->ffn_gate_exps_q_type, ut = w->ffn_up_exps_q_type, dt = w->ffn_down_exps_q_type;
        int ok_gt = (gt == GGML_TYPE_IQ2_XXS || gt == GGML_TYPE_IQ2_XS || gt == GGML_TYPE_IQ3_XXS);
        int ok_ut = (ut == GGML_TYPE_IQ2_XXS || ut == GGML_TYPE_IQ2_XS || ut == GGML_TYPE_IQ3_XXS);
        int ok_dt = (dt == GGML_TYPE_IQ2_XXS || dt == GGML_TYPE_IQ2_XS || dt == GGML_TYPE_IQ3_XXS);
        if (!ok_gt || !ok_ut || !ok_dt) {
            static int type_skip_once = 0;
            if (!type_skip_once++)
                fprintf(stderr, "GPU MoE DECLINED: unsupported expert types gate=%d up=%d down=%d (CPU path)\n", gt, ut, dt);
            return 0;
        }
    }

    static int printed_types = 0;
    if (!printed_types) { printed_types = 1;
        fprintf(stderr, "GPU MoE types: gate=%d up=%d down=%d\n",
                w->ffn_gate_exps_q_type, w->ffn_up_exps_q_type, w->ffn_down_exps_q_type);
    }
 
     // Compute per-expert byte sizes
    int64_t gate_bytes = gguf_raw_size(w->ffn_gate_exps_q_type, (int64_t)D_MODEL * D_FF);
    int64_t up_bytes   = gguf_raw_size(w->ffn_up_exps_q_type,   (int64_t)D_MODEL * D_FF);
    int64_t down_bytes = gguf_raw_size(w->ffn_down_exps_q_type, (int64_t)D_FF * D_MODEL);

    // Determine current layer index (for cache lookup)
    // Walk through model->layers to find which layer owns these MoE weights
    int layer_idx = -1;
    for (int l = 0; l < model->n_layers; l++) {
        if (&model->layers[l].moe == w) { layer_idx = l; break; }
    }

    // Collect active experts (zero-weight/invalid slots zeroed, as before).
    const uint8_t *gate_q_ptrs[8], *up_q_ptrs[8], *down_q_ptrs[8];
    float wgts[8];
    int act_ids[8];
    int n_active = 0;
    bool use_gpu_ptrs = false;

    for (int k = 0; k < 8; k++) {
        int e = indices_s[k];
        if (e < 0 || weights_s[k] < 1e-30f) {
            memset(expert_contribs + (size_t)k * D_MODEL, 0, D_MODEL * sizeof(float));
            continue;
        }
        act_ids[n_active] = e;
        wgts[n_active] = weights_s[k];
        n_active++;
    }
    if (n_active == 0) return 1;

    // Per-expert VRAM residency: any subset may hit. Misses upload into
    // their reserved slots on this stream (ordered before the kernel);
    // pending prefetches are fenced by one prefetch-stream sync.
    int prefetch_ids[16], n_prefetch = 0;
    bool resident_ok = false;
    if (layer_idx >= 0 && gpu->moe_residency && !gpu_residency_disabled()) {
        if (gpu->resid_gate_bytes == 0) {
            gpu->resid_gate_bytes = gate_bytes;
            gpu->resid_up_bytes = up_bytes;
            gpu->resid_down_bytes = down_bytes;
            /* Pinned bounce buffers: pageable async H2D from the mmap'd
             * blob stages through the driver at ~6 GB/s and dominated
             * every miss; pinned staging runs at host-memcpy + PCIe. */
            for (int i = 0; i < 8; i++) {
                cudaHostAlloc(&gpu->pin_gate[i], (size_t)gate_bytes, cudaHostAllocDefault);
                cudaHostAlloc(&gpu->pin_up[i], (size_t)up_bytes, cudaHostAllocDefault);
                cudaHostAlloc(&gpu->pin_down[i], (size_t)down_bytes, cudaHostAllocDefault);
                cudaHostAlloc(&gpu->pin_gate_pf[i], (size_t)gate_bytes, cudaHostAllocDefault);
                cudaHostAlloc(&gpu->pin_up_pf[i], (size_t)up_bytes, cudaHostAllocDefault);
                cudaHostAlloc(&gpu->pin_down_pf[i], (size_t)down_bytes, cudaHostAllocDefault);
            }
        }
        if (gate_bytes == gpu->resid_gate_bytes &&
            up_bytes == gpu->resid_up_bytes &&
            down_bytes == gpu->resid_down_bytes) {
            int rslots[8], rmiss[8];
            bool routed = wubu_expert_residency_route(
                              gpu->moe_residency, layer_idx, act_ids, n_active,
                              rslots, rmiss, prefetch_ids, 16, &n_prefetch) == 0;
            if (routed && gpu_residency_ensure_slots(gpu, rslots, n_active) == 0) {
                bool waited = false;
                resident_ok = true;
                for (int i = 0; i < n_active; i++) {
                    int slot = rslots[i];
                    int e = act_ids[i];
                    if ((rmiss[i] == 2 || rmiss[i] == 3) && !waited) {
                        /* 2: prefetch landing in THIS slot; 3: evicted an
                         * in-flight prefetch — fence before overwriting. */
                        cudaStreamSynchronize(gpu->prefetch_stream);
                        waited = true;
                    }
                    if (rmiss[i] == 1 || rmiss[i] == 3) {
                        cudaError_t uperr = resid_upload(gpu->resid_gate[slot], gpu->pin_gate[i],
                                        w->ffn_gate_exps_q + (int64_t)e * gate_bytes,
                                        (size_t)gate_bytes, stream);
                        if (getenv("WUBU_RESIDENCY_TRACE") && uperr != cudaSuccess)
                            fprintf(stderr, "RESID UPLOAD-FAIL L%d e=%d slot=%d dst=%p err=%s\n",
                                    layer_idx, e, slot, (void*)gpu->resid_gate[slot], cudaGetErrorString(uperr));
                        if (getenv("WUBU_RESIDENCY_TRACE")) {
                            static int tr_count = 0;
                            if (tr_count < 4000) {
                                tr_count++;
                                /* decisive experiment: synchronous copy of the SAME
                                 * src->dst, then readback. If this matches, the
                                 * async pageable staging path is the culprit. */
                                cudaError_t cerr = cudaMemcpy(gpu->resid_gate[slot],
                                    w->ffn_gate_exps_q + (int64_t)e * gate_bytes,
                                    (size_t)gate_bytes, cudaMemcpyHostToDevice);
                                if (cerr != cudaSuccess)
                                    fprintf(stderr, "RESID SYNCCOPY-FAIL L%d e=%d slot=%d dst=%p src=%p err=%s\n",
                                            layer_idx, e, slot, (void*)gpu->resid_gate[slot],
                                            (const void*)(w->ffn_gate_exps_q + (int64_t)e * gate_bytes),
                                            cudaGetErrorString(cerr));
                                cudaError_t serr = cudaStreamSynchronize(stream);
                                uint8_t *back = (uint8_t *)malloc((size_t)gate_bytes);
                                cudaMemcpy(back, gpu->resid_gate[slot], (size_t)gate_bytes, cudaMemcpyDeviceToHost);
                                int bad = memcmp(back, w->ffn_gate_exps_q + (int64_t)e * gate_bytes, (size_t)gate_bytes) != 0;
                                if (bad) {
                                    const uint8_t *src = w->ffn_gate_exps_q + (int64_t)e * gate_bytes;
                                    int64_t fo = -1;
                                    for (int64_t o = 0; o < gate_bytes; o++) if (back[o] != src[o]) { fo = o; break; }
                                    int nb_match = -1;
                                    for (int de = -2; de <= 2; de++) {
                                        if (de == 0 || e + de < 0) continue;
                                        if (memcmp(back, w->ffn_gate_exps_q + (int64_t)(e + de) * gate_bytes, (size_t)gate_bytes) == 0) nb_match = e + de;
                                    }
                                    fprintf(stderr, "RESID MISMATCH L%d e=%d slot=%d miss=%d (call #%d) syncerr=%s firstdiff=%lld host=%02x dev=%02x neighbor_match=%d dev16=%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x host16=%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x\n",
                                            layer_idx, e, slot, rmiss[i], tr_count, cudaGetErrorString(serr), (long long)fo,
                                            fo >= 0 ? src[fo] : 0, fo >= 0 ? back[fo] : 0, nb_match,
                                            back[0],back[1],back[2],back[3],back[4],back[5],back[6],back[7],back[8],back[9],back[10],back[11],back[12],back[13],back[14],back[15],
                                            src[0],src[1],src[2],src[3],src[4],src[5],src[6],src[7],src[8],src[9],src[10],src[11],src[12],src[13],src[14],src[15]);
                                    free(back);
                                    // keep going: first mismatch is the story
                                    static int reported = 0;
                                    if (++reported >= 3) { /* continue silently */ }
                                } else {
                                    free(back);
                                }
                            }
                        }
                        resid_upload(gpu->resid_up[slot], gpu->pin_up[i],
                                        w->ffn_up_exps_q + (int64_t)e * up_bytes,
                                        (size_t)up_bytes, stream);
                        resid_upload(gpu->resid_down[slot], gpu->pin_down[i],
                                        w->ffn_down_exps_q + (int64_t)e * down_bytes,
                                        (size_t)down_bytes, stream);
                    }
                    if (rmiss[i] == 0 && getenv("WUBU_RESIDENCY_TRACE")) {
                        static int hit_count = 0;
                        if (hit_count < 4000) {
                            hit_count++;
                            cudaStreamSynchronize(stream);
                            uint8_t *back = (uint8_t *)malloc((size_t)gate_bytes);
                            cudaMemcpy(back, gpu->resid_gate[slot], (size_t)gate_bytes, cudaMemcpyDeviceToHost);
                            if (memcmp(back, w->ffn_gate_exps_q + (int64_t)e * gate_bytes, (size_t)gate_bytes) != 0)
                                fprintf(stderr, "RESID HIT-MISMATCH L%d e=%d slot=%d (hit #%d)\n",
                                        layer_idx, e, slot, hit_count);
                            free(back);
                        }
                    }
                    if (rmiss[i] != 0)
                        wubu_expert_residency_slot_ready(gpu->moe_residency, slot);
                    gate_q_ptrs[i] = gpu->resid_gate[slot];
                    up_q_ptrs[i] = gpu->resid_up[slot];
                    down_q_ptrs[i] = gpu->resid_down[slot];
                }
                use_gpu_ptrs = true;
                // Prefetch next layer's likely experts (async side stream).
                // Fence: prefetch may evict a slot the PREVIOUS kernel is
                // still reading on the main stream — wait for that kernel.
                if (n_prefetch > 0 && !getenv("WUBU_NO_PREFETCH"))
                    cudaStreamWaitEvent(gpu->prefetch_stream, gpu->moe_kernel_event, 0);
                int next = (layer_idx + 1 < model->n_layers) ? layer_idx + 1 : 0;
                moe_weights_t *nw = &model->layers[next].moe;
                if (nw->ffn_gate_exps_q && n_prefetch > 0 && !getenv("WUBU_NO_PREFETCH")) {
                    int64_t ng = gguf_raw_size(nw->ffn_gate_exps_q_type,
                                               (int64_t)D_MODEL * D_FF);
                    int64_t nu = gguf_raw_size(nw->ffn_up_exps_q_type,
                                               (int64_t)D_MODEL * D_FF);
                    int64_t nd = gguf_raw_size(nw->ffn_down_exps_q_type,
                                               (int64_t)D_FF * D_MODEL);
                    if (ng == gate_bytes && nu == up_bytes && nd == down_bytes) {
                        for (int p = 0; p < n_prefetch; p++) {
                            int pe = prefetch_ids[p];
                            int slot = wubu_expert_residency_prefetch_reserve(
                                           gpu->moe_residency, next, pe);
                            if (slot < 0) break;
                            if (wubu_expert_residency_slot_state(
                                    gpu->moe_residency, slot) != WUBU_RESIDENCY_PENDING)
                                continue;
                            if (gpu_residency_ensure_slot(gpu, slot) == 0) {
                                resid_upload(gpu->resid_gate[slot], gpu->pin_gate_pf[p & 7],
                                                nw->ffn_gate_exps_q + (int64_t)pe * gate_bytes,
                                                (size_t)gate_bytes, gpu->prefetch_stream);
                                resid_upload(gpu->resid_up[slot], gpu->pin_up_pf[p & 7],
                                                nw->ffn_up_exps_q + (int64_t)pe * up_bytes,
                                                (size_t)up_bytes, gpu->prefetch_stream);
                                resid_upload(gpu->resid_down[slot], gpu->pin_down_pf[p & 7],
                                                nw->ffn_down_exps_q + (int64_t)pe * down_bytes,
                                                (size_t)down_bytes, gpu->prefetch_stream);
                            } else {
                                wubu_expert_residency_abandon(gpu->moe_residency, slot);
                            }
                        }
                    }
                }
            } else if (routed) {
                for (int i = 0; i < n_active; i++)
                    if (rmiss[i] == 1)
                        wubu_expert_residency_abandon(gpu->moe_residency, rslots[i]);
            }
        }
    }
    if (!resident_ok) {
        for (int i = 0; i < n_active; i++) {
            int e = act_ids[i];
            gate_q_ptrs[i] = w->ffn_gate_exps_q + (int64_t)e * gate_bytes;
            up_q_ptrs[i] = w->ffn_up_exps_q + (int64_t)e * up_bytes;
            down_q_ptrs[i] = w->ffn_down_exps_q + (int64_t)e * down_bytes;
        }
        use_gpu_ptrs = false;
    }

    if (n_active == 0) return 1;

    // Allocate temp output buffer on host (8 experts × D_MODEL)
    float *gpu_out = (float*)calloc(8 * D_MODEL, sizeof(float));
    if (!gpu_out) return 0;

    if (_prof) clock_gettime(CLOCK_MONOTONIC, &_ts1);
    // Run GPU MoE — either with cached GPU pointers or uploaded host pointers
    wubu_gpu_moe_forward_experts(
        x_s,
        (const uint8_t**)gate_q_ptrs, gate_bytes,
        (const uint8_t**)up_q_ptrs, up_bytes,
        (const uint8_t**)down_q_ptrs, down_bytes,
        w->ffn_gate_exps_q_type, w->ffn_up_exps_q_type, w->ffn_down_exps_q_type,
        wgts, gpu_out, stream,
        gpu->d_moe_gate, gpu->d_moe_up, gpu->d_moe_down,
        gpu->d_moe_x, gpu->d_moe_out, gpu->d_moe_weights,
        use_gpu_ptrs);  // TRUE = pointers are GPU, skip H2D
    if (gpu->moe_kernel_event) cudaEventRecord(gpu->moe_kernel_event, stream);
    if (_prof) {
        struct timespec _ts2; clock_gettime(CLOCK_MONOTONIC, &_ts2);
        static double acc_pre = 0, acc_kern = 0; static long ncall = 0;
        acc_pre += (_ts1.tv_sec - _ts0.tv_sec) + 1e-9 * (_ts1.tv_nsec - _ts0.tv_nsec);
        acc_kern += (_ts2.tv_sec - _ts1.tv_sec) + 1e-9 * (_ts2.tv_nsec - _ts1.tv_nsec);
        if (++ncall % 200 == 0)
            fprintf(stderr, "MOEPROF calls=%ld pre=%.1fus/call kern=%.1fus/call\n",
                    ncall, acc_pre / ncall * 1e6, acc_kern / ncall * 1e6);
    }

    // Distribute output across per-expert contribution buffers
    int active_idx = 0;
    for (int k = 0; k < 8; k++) {
        int e = indices_s[k];
        if (e < 0 || weights_s[k] < 1e-30f) continue;
        memcpy(expert_contribs + (size_t)k * D_MODEL, gpu_out + active_idx * D_MODEL,
               D_MODEL * sizeof(float));
        active_idx++;
    }

    free(gpu_out);
    return 1;
}
// ================================================================
// GPU SSM full forward: ALL steps on GPU, only final output downloaded.
// Keeps qkv/gate/z on GPU after quantized matmuls, runs conv1d/SiLU/split/
// L2 norm/recurrence/gated norm/ssm_out projection entirely on device.
// For N=1 decode: H2D transfers for q/k/v/beta/gate (small, 8KB each).
// For C>1 prefill: token-by-token loop (each token is independent).
// ================================================================
extern "C"
int wubu_model_gpu_ssm_forward_full(wubu_model_t *model, int layer_idx,
                                     const float *h_norm, int C,
                                     float *h_attn_out) {
    gpu_ctx_t *gpu = (gpu_ctx_t *)model->gpu_ctx;
    if (getenv("GPU_TRACE")) {
        static int fwd_trace_once = 0;
        if (!fwd_trace_once++)
            fprintf(stderr, "[fwd_full] gpu=%p init=%d is_ssm=%d qkvq=%p type=%d C=%d\n",
                    (void*)gpu, gpu ? (int)gpu->initialized : -1,
                    (int)model->layers[layer_idx].is_ssm,
                    model->layers[layer_idx].ssm.attn_qkv_weight_q,
                    model->layers[layer_idx].ssm.attn_qkv_weight_type, C);
    }
    if (!gpu || !gpu->initialized) return 0;
    if (!model->layers[layer_idx].is_ssm) return 0;
    if (model->layers[layer_idx].ssm.attn_qkv_weight_q == NULL) return 0;
    /* C>1: declared inaccurate (caller falls back to hybrid) — and the
     * attempt faults (illegal access surfacing at d_x upload), poisoning
     * the context for everything after. Decline WITHOUT launching.
     * C==1: same fault class observed; opt in with WUBU_GPU_SSM=1. */
    if (C > 1) return 0;
    if (!getenv("WUBU_GPU_SSM")) return 0;

    cudaStream_t st = gpu->stream;
    cublasHandle_t ch = gpu->handle;
    const int Cdim = gpu->conv_dim;
    const int kdim = gpu->key_dim;
    const int vdim = gpu->d_inner;
    const int dr = gpu->dt_rank;

    // Upload input to GPU (forward_full)
    cudaError_t ce = cudaMemcpyAsync(gpu->d_x, h_norm, (size_t)C * gpu->d_model * sizeof(float),
                    cudaMemcpyHostToDevice, st);
    if (ce != cudaSuccess) { fprintf(stderr, "GPU SSM fwd_full: d_x upload: %s\\n", cudaGetErrorString(ce)); return 0; }

    // === Step 1+2: Quantized matmuls — batched (all C tokens at once) ===
    // === Step 1+2: Quantized matmuls — batched (all C tokens at once) ===
    // x [C, D_MODEL] @ W_qkv [D_MODEL, CONV_DIM] → qkv [C, CONV_DIM]
    // x [C, D_MODEL] @ W_gate [D_MODEL, VALUE_DIM] → z [C, VALUE_DIM]
    if (!gpu->d_attn_qkv_q[layer_idx]) { fprintf(stderr, "GPU SSM: qkv weights NULL!\n"); return 0; }
    if (!gpu->d_attn_gate_q[layer_idx]) { fprintf(stderr, "GPU SSM: gate weights NULL!\n"); return 0; }

    int r1 = wubu_cuda_quant_matmul_batched(gpu->d_x, C,
        gpu->d_attn_qkv_q[layer_idx], gpu->ssm_qkv_type[layer_idx],
        gpu->d_model, gpu->conv_dim, gpu->d_ssm_qkv_out, st);
    int r2 = wubu_cuda_quant_matmul_batched(gpu->d_x, C,
        gpu->d_attn_gate_q[layer_idx], gpu->ssm_gate_type[layer_idx],
        gpu->d_model, gpu->d_inner, gpu->d_ssm_z_out, st);
    if (!r1 || !r2) {
        fprintf(stderr, "GPU SSM: batched quant_matmul failed (types %d, %d)\n",
            gpu->ssm_qkv_type[layer_idx], gpu->ssm_gate_type[layer_idx]);
        return 0;
    }
    cudaStreamSynchronize(st);

    // === Step 3+4: Beta/Alpha + sigmoid/softplus/gate ===
    // For C==1 decode: use fused kernel (no cuBLAS, no separate element-wise launches)
    // For C>1 prefill: use cuBLAS + individual kernels
    size_t off = 0;
    float *d_beta_sig  = gpu->d_ssm_scratch + off; off += (size_t)C * dr;
    float *d_gate_final = gpu->d_ssm_scratch + off; off += (size_t)C * dr;

    if (C == 1) {
        if (!gpu->d_ssm_beta[layer_idx] || !gpu->d_ssm_alpha[layer_idx] || !gpu->d_ssm_dt_bias[layer_idx] || !gpu->d_ssm_a[layer_idx]) {
            fprintf(stderr, "GPU SSM: ssm_beta/alpha/dt_bias/a NULL for layer %d\n", layer_idx);
            return 0;
        }
        ssm_beta_alpha_fused_decode_wrapper(st,
            gpu->d_x, gpu->d_ssm_beta[layer_idx], gpu->d_ssm_alpha[layer_idx],
            gpu->d_ssm_dt_bias[layer_idx], gpu->d_ssm_a[layer_idx],
            d_beta_sig, d_gate_final, dr);
        cudaStreamSynchronize(st);
        cudaError_t cem = cudaGetLastError();
        if (cem != cudaSuccess) { fprintf(stderr, "GPU SSM: beta/alpha kernel error: %s\n", cudaGetErrorString(cem)); return 0; }
    } else {
        // C>1 prefill: forward_full has inherent precision issues vs hybrid.
        // Fall back so the hybrid (CPU SSM + GPU quant matmuls) path handles it.
        // Batched quant matmul infrastructure exists (wubu_cuda_quant_matmul_batched)
        // but forward_full C>1 needs verification against CPU reference first.
        fprintf(stderr, "GPU SSM C>1: forward_full has accuracy issues, falling back to hybrid\n");
        return 0;
    }

    // === Step 5-10: For C==1, use fused conv1d+SiLU+split kernel ===
    // For C>1, use original separate steps
    float *d_q_conv, *d_k_conv, *d_v_conv, *d_q_norm, *d_k_norm;
    if (C == 1) {
        // Fused: no intermediate conv_input/conv_output scratch needed
        d_q_conv = gpu->d_ssm_scratch + off; off += (size_t)C * kdim;
        d_k_conv = gpu->d_ssm_scratch + off; off += (size_t)C * kdim;
        d_v_conv = gpu->d_ssm_scratch + off; off += (size_t)C * vdim;
        ssm_conv_silu_split_decode_wrapper(st,
            gpu->d_conv_state[layer_idx], gpu->d_ssm_qkv_out,
            gpu->d_ssm_conv1d[layer_idx],
            d_q_conv, d_k_conv, d_v_conv,
            gpu->d_conv_state[layer_idx]);  // in-place update
        cudaStreamSynchronize(st);
        cudaError_t cem2 = cudaGetLastError();
        if (cem2 != cudaSuccess) { fprintf(stderr, "GPU SSM: conv kernel error: %s\\n", cudaGetErrorString(cem2)); return 0; }
    } else {
        // Original multistep path for prefill (C>1)
        int k_1 = gpu->conv_kernel - 1;
        float *d_conv_input = gpu->d_ssm_scratch + off;
        off += (size_t)(k_1 + C) * Cdim;
        cudaMemcpyAsync(d_conv_input, gpu->d_conv_state[layer_idx],
                        (size_t)k_1 * Cdim * sizeof(float),
                        cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(d_conv_input + (size_t)k_1 * Cdim, gpu->d_ssm_qkv_out,
                        (size_t)C * Cdim * sizeof(float),
                        cudaMemcpyDeviceToDevice, st);
        // Conv1d + SiLU
        float *d_conv_output = gpu->d_ssm_scratch + off; off += (size_t)C * Cdim;
        wubu_cuda_conv1d(1, C, Cdim, gpu->conv_kernel, d_conv_input,
                         gpu->d_ssm_conv1d[layer_idx], d_conv_output, st);
        wubu_cuda_silu(C * Cdim, d_conv_output, d_conv_output, st);
        // Update conv_state
        float *last = d_conv_input + (size_t)C * Cdim;
        cudaMemcpyAsync(gpu->d_conv_state[layer_idx], last,
                        (size_t)k_1 * Cdim * sizeof(float),
                        cudaMemcpyDeviceToDevice, st);
        // Split QKV
        d_q_conv = gpu->d_ssm_scratch + off; off += (size_t)C * kdim;
        d_k_conv = gpu->d_ssm_scratch + off; off += (size_t)C * kdim;
        d_v_conv = gpu->d_ssm_scratch + off; off += (size_t)C * vdim;
        wubu_cuda_split_qkv(C, kdim, vdim, d_conv_output,
                            d_q_conv, d_k_conv, d_v_conv, st);
    }

    // L2 norm (needed for both paths)
    d_q_norm = gpu->d_ssm_scratch + off; off += (size_t)C * kdim;
    d_k_norm = gpu->d_ssm_scratch + off; off += (size_t)C * kdim;
    wubu_cuda_l2_norm(1, C, gpu->ssm_k_heads, gpu->ssm_d_state, d_q_conv, 1e-12f, d_q_norm, st);
    cudaStreamSynchronize(st);
    wubu_cuda_l2_norm(1, C, gpu->ssm_k_heads, gpu->ssm_d_state, d_k_conv, 1e-12f, d_k_norm, st);
    cudaStreamSynchronize(st);

        // === Step 11: Recurrence — parallel scan for C>1, token-by-token for C==1 ===
        float *d_delta_out = gpu->d_ssm_scratch + off; off += (size_t)C * vdim;

        if (C > 1) {
            // Batched prefill: process all C tokens in one parallel scan call
            wubu_cuda_ssm_parallel_scan(1, C,
                d_q_norm,    // [N, 16, 128]
                d_k_norm,    // [N, 16, 128]
                d_v_conv,    // [N, 32, 128]
                d_gate_final,// [N, 32]
                d_beta_sig,  // [N, 32]
                gpu->d_ssm_state[layer_idx],  // [1, 32, 128, 128]
                d_delta_out, // [N, 32, 128]
                st,
                gpu->ssm_k_heads, gpu->ssm_d_state, gpu->ssm_v_heads);
        } else {
            // Single-token decode: repeat K heads 16→32 on GPU, run recurrence kernel
            for (int t = 0; t < C; t++) {
                float *state = gpu->d_ssm_state[layer_idx];
                float *d_q_t = d_q_norm + (size_t)t * kdim;
                float *d_k_t = d_k_norm + (size_t)t * kdim;
                float *d_v_t = d_v_conv + (size_t)t * vdim;
                float *db = d_beta_sig + (size_t)t * dr;
                float *dg = d_gate_final + (size_t)t * dr;

                wubu_gpu_repeat_kheads(d_q_t, d_k_t, d_v_t, db, dg,
                    gpu->d_ssm_q_all, gpu->d_ssm_k_all, gpu->d_ssm_v_all,
                    gpu->d_ssm_beta_arr, gpu->d_ssm_gate_arr, st);
                wubu_gpu_ssm_recurrence(state,
                    gpu->d_ssm_q_all, gpu->d_ssm_k_all, gpu->d_ssm_v_all,
                    gpu->d_ssm_beta_arr, gpu->d_ssm_gate_arr,
                    gpu->d_ssm_delta_out, st);

                cudaMemcpyAsync(d_delta_out + (size_t)t * vdim, gpu->d_ssm_delta_out,
                    (size_t)gpu->ssm_v_heads * gpu->ssm_d_state * sizeof(float),
                    cudaMemcpyDeviceToDevice, st);
                cudaStreamSynchronize(st);
                cudaError_t cem4 = cudaGetLastError();
            }
        }
        cudaStreamSynchronize(st);
        cudaError_t cem5 = cudaGetLastError();

    // === Step 12-13: z = SiLU(z_all) + Gated norm ===
    float *d_z_silu = gpu->d_ssm_scratch + off; off += (size_t)C * vdim;
    // Ensure we have enough scratch
    if ((size_t)off * sizeof(float) > gpu->d_ssm_scratch_sz) {
        fprintf(stderr, "GPU SSM: scratch overflow (need %zu bytes, have %zu)\n",
                (size_t)off * sizeof(float), gpu->d_ssm_scratch_sz);
        return 0;
    }

    wubu_cuda_silu(C * vdim, gpu->d_ssm_z_out, d_z_silu, st);
    cudaStreamSynchronize(st);

    wubu_cuda_gated_norm(1, C, gpu->ssm_v_heads, gpu->ssm_d_state,
                         d_delta_out, gpu->d_ssm_norm[layer_idx], d_z_silu, st);
    cudaStreamSynchronize(st);

        // === Step 14: SSM output projection via quantized matmul (column-major Q6_K) ===
        // d_delta_out [C, vdim] @ ssm_out [vdim, D_MODEL] → gout [C, D_MODEL]
        for (int t = 0; t < C; t++) {
            float *d_delta_t = d_delta_out + (size_t)t * vdim;
            float *d_gout_t = gpu->d_gout + (size_t)t * D_MODEL;
            int r3 = wubu_cuda_quant_matmul(d_delta_t, gpu->d_ssm_out_q[layer_idx],
                gpu->ssm_out_type[layer_idx], vdim, D_MODEL, d_gout_t, NULL, 0, st);
            if (!r3) { fprintf(stderr, "GPU SSM: ssm_out matmul failed\n"); return 0; }
        }

    // === Step 15: Download final output ===
    cudaStreamSynchronize(st);
    cudaMemcpyAsync(h_attn_out, gpu->d_gout,
                    (size_t)C * D_MODEL * sizeof(float),
                    cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);

    // DEBUG: dump intermediate stages for first few calls (only for C==1 to avoid overflow)
    {
        static int call_cnt = 0;
        if (call_cnt++ < 1 && C == 1) {
            float *h = (float*)malloc((size_t)Cdim * sizeof(float));

            // qkv output
            cudaMemcpy(h, gpu->d_ssm_qkv_out, (size_t)C * Cdim * sizeof(float), cudaMemcpyDeviceToHost);
            float mx=0; for(int i=0;i<Cdim;i++){float f=fabsf(h[i]);if(f>mx)mx=f;}
            printf("DBG qkv: max=%.6f [0..3]=%.6f %.6f %.6f %.6f\n", mx, h[0],h[1],h[2],h[3]);

            // z output
            cudaMemcpy(h, gpu->d_ssm_z_out, (size_t)C * vdim * sizeof(float), cudaMemcpyDeviceToHost);
            mx=0; for(int i=0;i<vdim;i++){float f=fabsf(h[i]);if(f>mx)mx=f;}
            printf("DBG z: max=%.6f [0..3]=%.6f %.6f %.6f %.6f\n", mx, h[0],h[1],h[2],h[3]);

            // beta/alpha: scratch[0..31]=beta_sig, scratch[32..63]=gate
            cudaMemcpy(h, gpu->d_ssm_scratch, (size_t)2 * dr * sizeof(float), cudaMemcpyDeviceToHost);
            printf("DBG beta_sig[0..4]: %.6f %.6f %.6f %.6f %.6f\n", h[0],h[1],h[2],h[3],h[4]);
            printf("DBG gate[0..4]: %.6f %.6f %.6f %.6f %.6f\n", h[32],h[33],h[34],h[35],h[36]);

            // conv/silu/split outputs at scratch[64], scratch[64+2048], scratch[64+4096]
            // d_q_conv at scratch[64..2111], d_k_conv at scratch[2112..4159], d_v_conv at scratch[4160..8255]
            size_t kv_off = (size_t)(2 * C * dr);
            cudaMemcpy(h, gpu->d_ssm_scratch + kv_off, (size_t)C * kdim * sizeof(float), cudaMemcpyDeviceToHost);
            mx=0; for(int i=0;i<kdim;i++){float f=fabsf(h[i]);if(f>mx)mx=f;}
            printf("DBG q_conv: max=%.6f [0..3]=%.6f %.6f %.6f %.6f\n", mx, h[0],h[1],h[2],h[3]);

            // L2 normed Q at scratch[64+8192..10303]
            size_t l2_off = kv_off + (size_t)(2 * C * kdim);
            cudaMemcpy(h, gpu->d_ssm_scratch + l2_off, (size_t)C * kdim * sizeof(float), cudaMemcpyDeviceToHost);
            mx=0; for(int i=0;i<kdim;i++){float f=fabsf(h[i]);if(f>mx)mx=f;}
            printf("DBG q_norm: max=%.6f [0..3]=%.6f %.6f %.6f %.6f\n", mx, h[0],h[1],h[2],h[3]);

            // delta_out at scratch[64+12288..16447]
            size_t delta_off = l2_off + (size_t)(C * kdim);
            cudaMemcpy(h, gpu->d_ssm_scratch + delta_off, (size_t)C * vdim * sizeof(float), cudaMemcpyDeviceToHost);
            mx=0; for(int i=0;i<vdim;i++){float f=fabsf(h[i]);if(f>mx)mx=f;}
            printf("DBG delta_out: max=%.6f [0..3]=%.6f %.6f %.6f %.6f\n", mx, h[0],h[1],h[2],h[3]);

            // z_silu at scratch[64+16448..20543]
            size_t zs_off = delta_off + (size_t)(C * vdim);
            cudaMemcpy(h, gpu->d_ssm_scratch + zs_off, (size_t)C * vdim * sizeof(float), cudaMemcpyDeviceToHost);
            mx=0; for(int i=0;i<vdim;i++){float f=fabsf(h[i]);if(f>mx)mx=f;}
            printf("DBG z_silu: max=%.6f [0..3]=%.6f %.6f %.6f %.6f\n", mx, h[0],h[1],h[2],h[3]);

            // Final output
            cudaMemcpy(h, gpu->d_gout, (size_t)C * gpu->d_model * sizeof(float), cudaMemcpyDeviceToHost);
            mx=0; for(int i=0;i<gpu->d_model;i++){float f=fabsf(h[i]);if(f>mx)mx=f;}
            printf("DBG gout: max=%.6f [0..3]=%.6f %.6f %.6f %.6f\n", mx, h[0],h[1],h[2],h[3]);
            
            free(h);
        }
    }

    return 1;
}
extern "C"
int wubu_model_gpu_quant_matmul(const float *x, int n_rows, int n_cols,
                                 const uint8_t *d_W_q, int quant_type,
                                 float *y, cudaStream_t stream) {
    float *d_x, *d_y;
    cudaMalloc(&d_x, (size_t)n_rows * sizeof(float));
    cudaMalloc(&d_y, (size_t)n_cols * sizeof(float));
    cudaMemcpyAsync(d_x, x, (size_t)n_rows * sizeof(float), cudaMemcpyHostToDevice, stream);
    int ret = wubu_cuda_quant_matmul(d_x, d_W_q, quant_type, n_rows, n_cols, d_y, NULL, 0, stream);
    cudaStreamSynchronize(stream);
    cudaMemcpyAsync(y, d_y, (size_t)n_cols * sizeof(float), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    cudaFree(d_x);
    cudaFree(d_y);
    return ret;
}

// ================================================================
// Set SSM layer GPU pointers for hybrid (CPU SSM + GPU recurrence) mode
// ================================================================
extern "C"
void wubu_gpu_set_ssm_hybrid(void *gpu_ctx_ptr, int layer_idx, ssm_layer_weights *ssm) {
    gpu_ctx_t *gpu = (gpu_ctx_t *)gpu_ctx_ptr;
    ssm->gpu_ssm_state = (void*)gpu->d_ssm_state[layer_idx];
    ssm->gpu_q_buf     = (void*)gpu->d_ssm_q_all;
    ssm->gpu_k_buf     = (void*)gpu->d_ssm_k_all;
    ssm->gpu_v_buf     = (void*)gpu->d_ssm_v_all;
    ssm->gpu_beta_buf  = (void*)gpu->d_ssm_beta_arr;
    ssm->gpu_gate_buf  = (void*)gpu->d_ssm_gate_arr;
    ssm->gpu_delta_buf = (void*)gpu->d_ssm_delta_out;
    ssm->gpu_stream    = (void*)gpu->stream;
}

// ================================================================
// Sync CPU SSM state + conv state to GPU (after hybrid prefill)
// ================================================================
extern "C"
void wubu_gpu_sync_ssm_state_to_gpu(void *gpu_ctx_ptr, int layer_idx,
                                     const float *cpu_ssm_state,
                                     const float *cpu_conv_state) {
    gpu_ctx_t *gpu = (gpu_ctx_t *)gpu_ctx_ptr;
    if (!gpu || !gpu->initialized) return;
    cudaStream_t st = gpu->stream;
    // Copy ssm_state: [V_HEADS, D_STATE, D_STATE] floats
    cudaMemcpyAsync(gpu->d_ssm_state[layer_idx], cpu_ssm_state,
        (size_t)gpu->ssm_v_heads * gpu->ssm_d_state * gpu->ssm_d_state * sizeof(float),
        cudaMemcpyHostToDevice, st);
    // Copy conv_state: [CONV_KERNEL-1, CONV_DIM] floats
    cudaMemcpyAsync(gpu->d_conv_state[layer_idx], cpu_conv_state,
        (size_t)(gpu->conv_kernel - 1) * gpu->conv_dim * sizeof(float),
        cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);
}

// ================================================================
// Sync ONLY the SSM recurrence state GPU->CPU (conv state stays CPU-owned:
// the hybrid path updates conv on CPU every token, so copying the GPU's
// synced conv copy back would rewind it by one token).
// ================================================================
extern "C"
void wubu_gpu_sync_ssm_only_to_cpu(void *gpu_ctx_ptr, int layer_idx,
                                     float *cpu_ssm_state) {
    gpu_ctx_t *gpu = (gpu_ctx_t *)gpu_ctx_ptr;
    if (!gpu || !gpu->initialized) return;
    cudaStream_t st = gpu->stream;
    cudaMemcpyAsync(cpu_ssm_state, gpu->d_ssm_state[layer_idx],
        (size_t)gpu->ssm_v_heads * gpu->ssm_d_state * gpu->ssm_d_state * sizeof(float),
        cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
}

// ================================================================
// Sync GPU SSM state + conv state back to CPU (after forward_full decode)
// ================================================================
extern "C"
void wubu_gpu_sync_ssm_state_to_cpu(void *gpu_ctx_ptr, int layer_idx,
                                     float *cpu_ssm_state,
                                     float *cpu_conv_state) {
    gpu_ctx_t *gpu = (gpu_ctx_t *)gpu_ctx_ptr;
    if (!gpu || !gpu->initialized) return;
    cudaStream_t st = gpu->stream;
    cudaMemcpyAsync(cpu_ssm_state, gpu->d_ssm_state[layer_idx],
        (size_t)SSM_V_HEADS * SSM_D_STATE * SSM_D_STATE * sizeof(float),
        cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(cpu_conv_state, gpu->d_conv_state[layer_idx],
        (size_t)(CONV_KERNEL - 1) * CONV_DIM * sizeof(float),
        cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
}

// ================================================================
// Free GPU resources
// ================================================================
extern "C"
void wubu_model_gpu_free(wubu_model_t *model) {
    gpu_ctx_t *gpu = (gpu_ctx_t *)model->gpu_ctx;
    if (!gpu) return;

    // Free SSM quantized weights + F32 dequant copies
    if (gpu->d_attn_qkv_q) {
        for (int i = 0; i < gpu->n_layers; i++) {
            wubu_cuda_free((float*)gpu->d_attn_qkv_q[i]);
            wubu_cuda_free((float*)gpu->d_attn_gate_q[i]);
            wubu_cuda_free((float*)gpu->d_ssm_out_q[i]);
            wubu_cuda_free(gpu->d_qkv_f32[i]);
            wubu_cuda_free(gpu->d_gate_f32[i]);
            wubu_cuda_free(gpu->d_out_f32[i]);
        }
    }

    // Free GQA weights
    if (gpu->gqa_weights) {
        for (int l = 0; l < gpu->n_layers; l++) {
            gpu_gqa_layer_t *gw = &gpu->gqa_weights[l];
            wubu_cuda_free(gw->d_attn_q);
            wubu_cuda_free(gw->d_attn_k);
            wubu_cuda_free(gw->d_attn_v);
            wubu_cuda_free(gw->d_attn_out_w);
            wubu_cuda_free(gw->d_q_norm_w);
            wubu_cuda_free(gw->d_k_norm_w);
        }
        free(gpu->gqa_weights);
    }

    // Free KV cache
    if (gpu->d_k_cache) {
        for (int l = 0; l < gpu->n_layers; l++)
            wubu_cuda_free((float*)gpu->d_k_cache[l]);
        free(gpu->d_k_cache);
    }
    if (gpu->d_v_cache) {
        for (int l = 0; l < gpu->n_layers; l++)
            wubu_cuda_free((float*)gpu->d_v_cache[l]);
        free(gpu->d_v_cache);
    }
    free(gpu->cache_len);
    free(gpu->cache_cap);

    // Free RoPE table
    wubu_cuda_free(gpu->d_sincos);

    // Free scratch
    wubu_cuda_free(gpu->d_x);
    wubu_cuda_free((float*)gpu->d_scr);
    wubu_cuda_free((float*)gpu->d_ktmp);
    wubu_cuda_free((float*)gpu->d_vtmp);
    wubu_cuda_free(gpu->d_gout);
    wubu_cuda_free(gpu->d_score_scr);
    wubu_cuda_free((float*)gpu->d_hp_scratch);
    wubu_cuda_free(gpu->d_qtmp);

    // Free SSM output buffers
    wubu_cuda_free(gpu->d_ssm_qkv_out);
    wubu_cuda_free(gpu->d_ssm_z_out);

    // Free MoE buffers
    wubu_cuda_free((float*)gpu->d_moe_gate);
    wubu_cuda_free((float*)gpu->d_moe_up);
    wubu_cuda_free((float*)gpu->d_moe_down);
    wubu_cuda_free(gpu->d_moe_x);
    wubu_cuda_free(gpu->d_moe_out);
    wubu_cuda_free(gpu->d_moe_weights);

    // Free MoE residency pool
    if (gpu->moe_residency) {
        if (gpu->prefetch_stream) cudaStreamDestroy(gpu->prefetch_stream);
        for (int i = 0; i < gpu->resid_slots; i++) {
            wubu_cuda_free((float*)gpu->resid_gate[i]);
            wubu_cuda_free((float*)gpu->resid_up[i]);
            wubu_cuda_free((float*)gpu->resid_down[i]);
        }
        free(gpu->resid_gate);
        free(gpu->resid_up);
        free(gpu->resid_down);
        wubu_expert_residency_free(gpu->moe_residency);
        free(gpu->moe_residency);
    }

    // Free SSM recurrence state and temp buffers
    if (gpu->d_ssm_state) {
        for (int l = 0; l < gpu->n_layers; l++)
            wubu_cuda_free(gpu->d_ssm_state[l]);
        free(gpu->d_ssm_state);
    }
    if (gpu->d_conv_state) {
        for (int l = 0; l < gpu->n_layers; l++)
            wubu_cuda_free(gpu->d_conv_state[l]);
        free(gpu->d_conv_state);
    }
    wubu_cuda_free(gpu->d_ssm_q_all);
    wubu_cuda_free(gpu->d_ssm_k_all);
    wubu_cuda_free(gpu->d_ssm_v_all);
    wubu_cuda_free(gpu->d_ssm_beta_arr);
    wubu_cuda_free(gpu->d_ssm_gate_arr);
    wubu_cuda_free(gpu->d_ssm_delta_out);

    // Free SSM full forward scratch
    wubu_cuda_free(gpu->d_ssm_scratch);

    // Free SSM small F32 weights
    for (int i = 0; i < 40 && i < gpu->n_layers; i++) {
        wubu_cuda_free(gpu->d_ssm_beta[i]);
        wubu_cuda_free(gpu->d_ssm_alpha[i]);
        wubu_cuda_free(gpu->d_ssm_dt_bias[i]);
        wubu_cuda_free(gpu->d_ssm_a[i]);
        wubu_cuda_free(gpu->d_ssm_conv1d[i]);
        wubu_cuda_free(gpu->d_ssm_norm[i]);
    }

    // Destroy CUDA context
    if (gpu->handle) cublasDestroy(gpu->handle);
    if (gpu->stream) cudaStreamDestroy(gpu->stream);

    memset(gpu, 0, sizeof(*gpu));
    free(gpu);
    model->gpu_ctx = NULL;
    model->backend = wubu_backend_cpu_get();
}
