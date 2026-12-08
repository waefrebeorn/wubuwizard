/**
 * quantized_matmul.c — Generic Q8_K-based quantized matrix multiplication.
 *
 * Self-contained: all vec_dot implementations in src/quantized_dot_generic.c.
 * For each output column, quantizes the F32 input to Q8_K then calls
 * the appropriate ggml_vec_dot_{type}_q8_K function.
 *
 * Supports: F32, IQ2_XXS, IQ3_XXS, IQ4_XS, Q5_K, Q6_K
 * Falls back to SGEMM for F32/F16 types.
 */

#include <stdint.h>
#include "wubu_f16_bits.h"
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <assert.h>
#if defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>  // _mm_prefetch
#endif
#include <omp.h>

#include "gguf_reader.h"
#include "wubu_ssm.h"
#include "wubu_vecdot_iq.h"
#include "wubu_vecdot_q4_0.h"
#include "wubu_vecdot_q3_k.h"
#include "wubu_vecdot_iq2xs.h"
#include "wubu_vecdot_iq4xs.h"

// ========================================================================
// Block sizes (from ggml-common.h)
// ========================================================================
#define QK8K_ELEMS gguf_block_elems(GGML_TYPE_Q8_K)   /* asked of the owner per use; pure fn, arithmetic sites only */
// block_q8_K: float d (4) + int8_t qs[256] (256) + int16_t bsums[16] (32) = 292
#define Q8K_BLOCK_SIZE gguf_block_bytes(GGML_TYPE_Q8_K)   /* same */

// ========================================================================
// Raw size per type (elements → bytes)
// ========================================================================
/* raw_size_for_type() lived here: a second copy of the whole type->bytes table, and nothing called it. Deleted
 * rather than corrected -- the owner is gguf_raw_size(), and a dead duplicate is still a duplicate to keep in
 * sync. block_size_for_type() below is the one that had callers. */

// ========================================================================
// Block size per type (elements per block → byte offset per column)
// ========================================================================
static int64_t block_size_for_type(int ggml_type) {
    /* Flat types are bytes per ELEMENT, everything else is bytes per 256 elements -- the stride unit this file uses.
     * gguf_raw_size(type, 256) is exactly that for every block layout, so the per-type literals are gone. The old
     * Q4_0 entry was named Q4_0_BLOCK_SIZE_256 and held 144: correct by coincidence (18 bytes x 8 blocks), because 144
     * is also Q4_K's block size, which is how a wrong name survived. */
    if (ggml_type == GGML_TYPE_F32) return 4;
    if (ggml_type == GGML_TYPE_F16 || ggml_type == GGML_TYPE_BF16) return 2;
    const int64_t n = gguf_raw_size(ggml_type, gguf_block_elems(GGML_TYPE_Q8_K));   /* bytes per K-superblock: this file's stride unit */
    return (n > 0) ? n : 0;
}

// ========================================================================
// Core quantized matmul: y = x @ W
//
// x:  [n_rows] F32 input (will be quantized to Q8_K internally)
// W:  quantized weight data (column-major: each column has n_rows elements)
// type: GGML type of W (IQ2_XXS, Q5_K, etc.)
// n_rows: number of rows (elements per column)
// n_cols: number of columns (output dimension)
// col_stride_bytes: byte stride between columns in W (0 = packed)
// y:  [n_cols] F32 output
//
// Thread-safe: uses OpenMP for column parallelism
// ========================================================================
void quantized_matmul(const float *x,
                      const void *W, int weight_type,
                      int64_t n_rows, int64_t n_cols,
                      int64_t col_stride_bytes,
                      float *y) {
    if (n_rows <= 0 || n_cols <= 0) return;

    /* Vulkan lane (weak-linked, optional): resident Q8_0/IQ4_XS matvec.
     * Declines cleanly (no device/shader/type) -> CPU path below. */
    if (!getenv("WUBU_NO_VK") && col_stride_bytes == 0 &&
        (weight_type == GGML_TYPE_Q8_0 || weight_type == GGML_TYPE_IQ4_XS)) {
        extern int wubu_vk_ready(void) __attribute__((weak));
        extern int wubu_vk_matvec(int64_t, const void *, int, int64_t, int64_t,
                                  const float *, float *) __attribute__((weak));
        if (wubu_vk_matvec && wubu_vk_ready && wubu_vk_ready() &&
            wubu_vk_matvec((int64_t)(uintptr_t)W, W, weight_type, n_cols, n_rows, x, y))
            return;
    }

    // Handle F32 directly (no quantization needed)
    if (weight_type == GGML_TYPE_F32) {
        const float *w = (const float *)W;
        int64_t stride = (col_stride_bytes > 0) ? (col_stride_bytes / 4) : n_rows;
        #pragma omp parallel for if(n_cols > 16)
        for (int64_t j = 0; j < n_cols; j++) {
            float sum = 0.0f;
            for (int64_t k = 0; k < n_rows; k++) {
                sum += x[k] * w[k + j * stride];
            }
            y[j] = sum;
        }
        return;
    }
    
    // Handle F16: dequantize to F32, then SGEMM
    if (weight_type == GGML_TYPE_F16) {
        const uint16_t *w = (const uint16_t *)W;
        int64_t stride_elems = (col_stride_bytes > 0) ? (col_stride_bytes / 2) : n_rows;
        #pragma omp parallel for if(n_cols > 16)
        for (int64_t j = 0; j < n_cols; j++) {
            float sum = 0.0f;
            for (int64_t k = 0; k < n_rows; k++) {
                /* One owner: include/wubu_f16_bits.h (the inline version here mis-handled subnormal F16 weights). */
                const float val = wubu_f16_to_f32(w[k + j * stride_elems]);
                sum += x[k] * val;
            }
            y[j] = sum;
        }
        return;
    }
    
    // Handle BF16: dequantize to F32, then SGEMM
    // Also handles type 30 (older BF16 enum value from newer GGUF files)
    if (weight_type == GGML_TYPE_BF16 || weight_type == 30) {
        const uint16_t *w = (const uint16_t *)W;
        int64_t stride_elems = (col_stride_bytes > 0) ? (col_stride_bytes / 2) : n_rows;
        #pragma omp parallel for if(n_cols > 16)
        for (int64_t j = 0; j < n_cols; j++) {
            float sum = 0.0f;
            for (int64_t k = 0; k < n_rows; k++) {
                uint32_t bits = (uint32_t)w[k + j * stride_elems] << 16;  // BF16 = high 16 bits of F32
                float val;
                memcpy(&val, &bits, 4);
                sum += x[k] * val;
            }
            y[j] = sum;
        }
        return;
    }
    
    // Handle Q8_0: dequant on-the-fly, SGEMM
    // Block size 32: d(half) [2] + qs[32] = 34 bytes per 32 elements
    if (weight_type == GGML_TYPE_Q8_0) {
        const int64_t BLK = gguf_block_elems(GGML_TYPE_Q8_0), BLK_BYTES = gguf_block_bytes(GGML_TYPE_Q8_0);
        int64_t n_blocks_per_col = (n_rows + BLK - 1) / BLK;
        int64_t stride = (col_stride_bytes > 0) ? col_stride_bytes : n_blocks_per_col * BLK_BYTES;
        #pragma omp parallel for if(n_cols > 8)
        for (int64_t j = 0; j < n_cols; j++) {
            const uint8_t *wj = (const uint8_t *)W + j * stride;
            float sum = 0.0f;
            for (int64_t b = 0; b < n_blocks_per_col; b++) {
                const uint8_t *blk = wj + b * BLK_BYTES;
                /* One owner: include/wubu_f16_bits.h. This block used to carry its own copy of the integer rules and
                 * mishandled every subnormal scale (it wrote mant<<13 with an implicit leading 1 but never normalised,
                 * so anything below 2^-14 came out wrong); the slot read now states the endianness rather than assuming
                 * the host's. */
                const float d = wubu_f16_to_f32(wubu_f16_from_bytes(blk, 0));
                const int8_t *qs = (const int8_t *)(blk + 2);
                int64_t remaining = n_rows - b * BLK;
                if (remaining > BLK) remaining = BLK;
                for (int64_t l = 0; l < remaining; l++) {
                    sum += x[b * BLK + l] * (d * (float)qs[l]);
                }
            }
            y[j] = sum;
        }
        return;
    }
    
    // Handle IQ1_M/IQ1_S/Q2_K (no vec_dot): dequant entire weight to F32 then SGEMM.
    // IQ2_S/IQ2_XS/IQ3_S/Q3_K have vec_dot kernels below (wubu_vecdot_*.c) and were
    // previously shadowed by this fallback — perf-proven dequant sink (2026-12-07).
    if (weight_type == GGML_TYPE_IQ1_S || weight_type == GGML_TYPE_IQ1_M ||
        weight_type == GGML_TYPE_Q2_K) {
        // These are rare types — dequant entire weight to F32 then SGEMM
        int64_t total_elems = n_rows * n_cols;
        float *f32_w = (float *)malloc(total_elems * sizeof(float));
        if (!f32_w) { fprintf(stderr, "quantized_matmul: alloc %lld failed\n", (long long)total_elems); return; }
        gguf_dequantize((const uint8_t *)W, weight_type, total_elems, f32_w);
        // Now do SGEMM
        #pragma omp parallel for if(n_cols > 8)
        for (int64_t j = 0; j < n_cols; j++) {
            float sum = 0.0f;
            for (int64_t k = 0; k < n_rows; k++) {
                sum += x[k] * f32_w[k + j * n_rows];
            }
            y[j] = sum;
        }
        free(f32_w);
        return;
    }
    
    /* Q8_0 through the fused f32-activation kernel. Q8_0 is 85 tensors in this model and its int8 activation carries
     * ~1/127 relative error, the same order as the 2.8e-3 layer-0 divergence measured between the fast and exact
     * lanes. The activation is multiplied as it stands here, so that error cannot arise; the weights are still read in
     * their packed 34-byte blocks, so no f32 matrix is built either. */
    if (weight_type == GGML_TYPE_Q8_0) {
        const uint8_t *w8 = (const uint8_t *)W;
        const int64_t Q8BE = gguf_block_elems(GGML_TYPE_Q8_0), Q8BB = gguf_block_bytes(GGML_TYPE_Q8_0);
        const int64_t stride8 = (col_stride_bytes > 0) ? col_stride_bytes : (((int64_t)n_rows + Q8BE - 1) / Q8BE) * Q8BB;
        if (getenv("IN2_Q80TRACE")) {
            static int hits;
            if (hits < 6) { ++hits; fprintf(stderr, "Q80TRACE rows=%lld cols=%lld stride=%lld\n",
                                            (long long)n_rows, (long long)n_cols, (long long)stride8); }
        }
        #pragma omp parallel for if(n_cols > 8)
        for (int64_t j = 0; j < n_cols; j++)
            y[j] = in2_dot_q8_0_f32(w8 + (size_t)j * (size_t)stride8, x, (int)n_rows);
        return;
    }

    // Quantized types: use Q8_K activation quantization + ggml_vec_dot
    int64_t n_q8_blocks = (n_rows + QK8K_ELEMS - 1) / QK8K_ELEMS;
    int64_t q8_size = n_q8_blocks * Q8K_BLOCK_SIZE;
    
    // Stack-allocate Q8_K buffer for small sizes, heap for large
    void *q8_buf = NULL;
    uint8_t stack_buf[4096]; // up to ~14 Q8_K blocks
    if (q8_size <= (int64_t)sizeof(stack_buf)) {
        q8_buf = stack_buf;
    } else {
        q8_buf = malloc(q8_size);
        if (!q8_buf) {
            fprintf(stderr, "quantized_matmul: allocation failed (%ld bytes)\n", (long)q8_size);
            return;
        }
    }
    
    // Quantize input to Q8_K
    quantize_row_q8_K(x, q8_buf, n_rows);
    int64_t blk_sz = block_size_for_type(weight_type);
    int64_t n_blocks_per_col = (n_rows + QK8K_ELEMS - 1) / QK8K_ELEMS;
    int64_t col_stride = (col_stride_bytes > 0) ? col_stride_bytes : (n_blocks_per_col * blk_sz);
    
    // Select the right vec_dot function
    typedef void (*vec_dot_fn)(int, float *, size_t, const void *, size_t, const void *, size_t, int);
    vec_dot_fn dot_fn = NULL;
    
    // Self-contained generic vec_dot (no libggml-cpu.so dependency)
    // Full signature matching ggml_vec_dot_*_q8_K: (n, s, bs, vx, bx, vy, by, nrc)
    void q4_K_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void q5_K_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void q6_K_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void q8_0_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void iq2_xxs_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void iq3_xxs_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void iq4_xs_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void ggml_vec_dot_q4_K_q8_K_generic(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void ggml_vec_dot_q4_K_q8_K_avx2(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void q4_K_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    
    switch (weight_type) {
        case GGML_TYPE_IQ2_XXS: dot_fn = (vec_dot_fn)iq2_xxs_vec_dot; break;
        case GGML_TYPE_IQ3_XXS: dot_fn = (vec_dot_fn)iq3_xxs_vec_dot; break;
        case GGML_TYPE_Q4_0:    dot_fn = (vec_dot_fn)wubu_vec_dot_q4_0_q8_k_vd; break;
        case GGML_TYPE_Q3_K:    dot_fn = (vec_dot_fn)wubu_vec_dot_q3_k_q8_k_vd; break;
        case GGML_TYPE_IQ2_XS:  dot_fn = (vec_dot_fn)wubu_vec_dot_iq2_xs_q8_k_vd; break;
        case GGML_TYPE_IQ2_S:   dot_fn = (vec_dot_fn)wubu_vec_dot_iq2_s_q8_k_vd; break;
        case GGML_TYPE_IQ3_S:   dot_fn = (vec_dot_fn)wubu_vec_dot_iq3_s_q8_k_vd; break;
        case GGML_TYPE_IQ4_XS:  dot_fn = (vec_dot_fn)wubu_vec_dot_iq4_xs_q8_k_vd; break;
        case GGML_TYPE_Q5_K:    dot_fn = (vec_dot_fn)q5_K_vec_dot;    break;
#if defined(__AVX2__)
        case GGML_TYPE_Q4_K:    dot_fn = (vec_dot_fn)ggml_vec_dot_q4_K_q8_K_avx2; break;
#elif defined(__aarch64__)
        case GGML_TYPE_Q4_K:    dot_fn = (vec_dot_fn)q4_K_vec_dot; break;   /* NEON */
#else
        case GGML_TYPE_Q4_K:    dot_fn = (vec_dot_fn)ggml_vec_dot_q4_K_q8_K_generic; break;
#endif
        case GGML_TYPE_Q6_K:    dot_fn = (vec_dot_fn)q6_K_vec_dot;    break;
        case GGML_TYPE_Q8_0:    dot_fn = (vec_dot_fn)q8_0_vec_dot;    break;
        default:
            fprintf(stderr, "quantized_matmul: unsupported quant type %d\n", weight_type);
            if (q8_buf != stack_buf) free(q8_buf);
            return;
    }
    
    // Compute each column using the vec_dot function
    // Prefetch next column's weight data to L1 while computing current column
    #pragma omp parallel for if(n_cols > 8)
    for (int64_t j = 0; j < n_cols; j++) {
        const void *w_col = (const uint8_t *)W + j * col_stride;
        // Prefetch next column into L1 cache
        if (j + 1 < n_cols) {
#if defined(__AVX2__) || defined(__SSE2__)
            _mm_prefetch((const char *)W + (j + 1) * col_stride, _MM_HINT_T0);
#endif
        }
        dot_fn((int)n_rows, &y[j], 0, w_col, 0, q8_buf, 0, 1);
    }
    
    // Debug: for Q4_K output projection, check first few results
    if (n_cols > 100000 && weight_type == GGML_TYPE_Q4_K && getenv("QUANTIZED_MATMUL_DEBUG")) {
        int nonz = 0;
        for (int j = 0; j < 1000; j++) if (fabsf(y[j]) > 1e-10f) nonz++;
        printf("  [quantized_matmul Q4_K] n_rows=%ld n_cols=%ld first5: %.6f %.6f %.6f %.6f %.6f nonz_1000=%d\\n",
               (long)n_rows, (long)n_cols, (double)y[0], (double)y[1], (double)y[2], (double)y[3], (double)y[4], nonz);
    }
    
    if (q8_buf != stack_buf) free(q8_buf);
}

// ========================================================================
// Quantized matmul for MoE expert: single expert's gate/up/down
// Matches ggml_mul_mat_id for one expert exactly
//
// x: [D_MODEL] F32 input
// gate_q: IQ2_XXS weight [D_MODEL, D_FF]
// up_q:   IQ2_XXS weight [D_MODEL, D_FF]
// down_q: IQ3_XXS weight [D_FF, D_MODEL]
// temp: [D_FF * 3] scratch
// output: [D_MODEL]
// ========================================================================
void moe_expert_forward_lib(const float *x,
                            const void *gate_q, int gate_type,
                            const void *up_q,   int up_type,
                            const void *down_q, int down_type,
                            int64_t n_ff,
                            float *temp, float *output) {
    // temp layout: [gate_out(n_ff) | up_out(n_ff) | act(n_ff)]
    float *gate_out = temp;
    float *up_out   = temp + n_ff;
    float *act      = temp + 2 * n_ff;
    
    // gate = x @ gate_q  [D_MODEL] @ [D_MODEL, n_ff] -> [n_ff]
    quantized_matmul(x, gate_q, gate_type,
                     D_MODEL, n_ff, 0, gate_out);
    
    // up = x @ up_q  [D_MODEL] @ [D_MODEL, n_ff] -> [n_ff]
    quantized_matmul(x, up_q, up_type,
                     D_MODEL, n_ff, 0, up_out);
    
    // act = silu(gate) * up
    for (int64_t j = 0; j < n_ff; j++) {
        float g = gate_out[j];
        float silu_g;
        if (g < -80.0f) silu_g = 0.0f;
        else silu_g = g / (1.0f + expf(-g));
        act[j] = silu_g * up_out[j];
    }
    
    // output = act @ down_q  [n_ff] @ [n_ff, D_MODEL] -> [D_MODEL]
    quantized_matmul(act, down_q, down_type,
                     n_ff, D_MODEL, 0, output);
}

// ========================================================================
// Quantized matmul with pre-quantized Q8_K activation
//
// Like quantized_matmul() but caller provides a pre-quantized Q8_K buffer.
// This allows multiple matmuls sharing the same input to quantize once.
//
// q8_x: pre-quantized Q8_K buffer (from quantize_row_q8_K, must be [n_rows])
// W: quantized weight
// weight_type: GGML_TYPE for W
// n_rows, n_cols: dimensions
// col_stride_bytes: byte stride between columns (0 = packed)
// y: [n_cols] F32 output
// ========================================================================
void quantized_matmul_from_q8(const void *q8_x,
                              const void *W, int weight_type,
                              int64_t n_rows, int64_t n_cols,
                              int64_t col_stride_bytes,
                              float *y) {
    // Handle F32 (type 0) - direct F32 dot product
    if (weight_type == GGML_TYPE_F32) {
        #pragma omp parallel for if(n_cols > 8)
        for (int64_t j = 0; j < n_cols; j++) {
            const float *w_col = (const float *)W + j * n_rows;
            const block_q8_K *q8 = (const block_q8_K *)q8_x;
            float sum = 0.0f;
            for (int64_t qb = 0; qb < (n_rows + QK8K_ELEMS - 1) / QK8K_ELEMS; qb++) {
                float dq = q8[qb].d;
                for (int l = 0; l < QK8K_ELEMS && qb * QK8K_ELEMS + l < n_rows; l++) {
                    sum += dq * (float)q8[qb].qs[l] * w_col[qb * QK8K_ELEMS + l];
                }
            }
            y[j] = sum;
        }
        return;
    }

    // Handle IQ1_M/IQ1_S/Q2_K (no vec_dot): dequant then SGEMM.
    // IQ2_S/IQ2_XS/IQ3_S/Q3_K route to vec_dot below (were shadowed here).
    // Q8_0 also goes here: q8_0_vec_dot expects Q8_0-format activations
    // (34-byte blocks), but callers pass a Q8_K buffer (292-byte blocks) —
    // feeding it to q8_0_vec_dot reads garbage scales. Dequant-SGEMM is
    // correct for any weight type against the Q8_K-dequantized activation.
    if (weight_type == GGML_TYPE_IQ1_M || weight_type == GGML_TYPE_IQ1_S ||
        weight_type == GGML_TYPE_Q2_K ||
        weight_type == GGML_TYPE_Q8_0) {
        int64_t total_elems = n_rows * n_cols;
        float *f32_w = (float *)malloc(total_elems * sizeof(float));
        if (!f32_w) { fprintf(stderr, "quantized_matmul_from_q8: alloc %lld failed\n", (long long)total_elems); return; }
        gguf_dequantize((const uint8_t *)W, weight_type, total_elems, f32_w);
        #pragma omp parallel for if(n_cols > 8)
        for (int64_t j = 0; j < n_cols; j++) {
            const block_q8_K *q8 = (const block_q8_K *)q8_x;
            float sum = 0.0f;
            for (int64_t qb = 0; qb < (n_rows + QK8K_ELEMS - 1) / QK8K_ELEMS; qb++) {
                float dq = q8[qb].d;
                for (int l = 0; l < QK8K_ELEMS && qb * QK8K_ELEMS + l < n_rows; l++) {
                    sum += dq * (float)q8[qb].qs[l] * f32_w[qb * QK8K_ELEMS + l + j * n_rows];
                }
            }
            y[j] = sum;
        }
        free(f32_w);
        return;
    }

    typedef void (*vec_dot_fn)(int, float *, size_t, const void *, size_t, const void *, size_t, int);
    vec_dot_fn dot_fn = NULL;

    void q4_K_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void q5_K_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void q6_K_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void q8_0_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void iq2_xxs_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void iq3_xxs_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void iq4_xs_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void ggml_vec_dot_q4_K_q8_K_generic(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void ggml_vec_dot_q4_K_q8_K_avx2(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void q4_K_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);

    switch (weight_type) {
        case GGML_TYPE_IQ2_XXS: dot_fn = (vec_dot_fn)iq2_xxs_vec_dot; break;
        case GGML_TYPE_IQ3_XXS: dot_fn = (vec_dot_fn)iq3_xxs_vec_dot; break;
        case GGML_TYPE_Q4_0:    dot_fn = (vec_dot_fn)wubu_vec_dot_q4_0_q8_k_vd; break;
        case GGML_TYPE_Q3_K:    dot_fn = (vec_dot_fn)wubu_vec_dot_q3_k_q8_k_vd; break;
        case GGML_TYPE_IQ2_XS:  dot_fn = (vec_dot_fn)wubu_vec_dot_iq2_xs_q8_k_vd; break;
        case GGML_TYPE_IQ2_S:   dot_fn = (vec_dot_fn)wubu_vec_dot_iq2_s_q8_k_vd; break;
        case GGML_TYPE_IQ3_S:   dot_fn = (vec_dot_fn)wubu_vec_dot_iq3_s_q8_k_vd; break;
        case GGML_TYPE_IQ4_XS:  dot_fn = (vec_dot_fn)wubu_vec_dot_iq4_xs_q8_k_vd; break;
        case GGML_TYPE_Q5_K:    dot_fn = (vec_dot_fn)q5_K_vec_dot;    break;
#if defined(__AVX2__)
        case GGML_TYPE_Q4_K:    dot_fn = (vec_dot_fn)ggml_vec_dot_q4_K_q8_K_avx2; break;
#elif defined(__aarch64__)
        case GGML_TYPE_Q4_K:    dot_fn = (vec_dot_fn)q4_K_vec_dot; break;   /* NEON */
#else
        case GGML_TYPE_Q4_K:    dot_fn = (vec_dot_fn)ggml_vec_dot_q4_K_q8_K_generic; break;
#endif
        case GGML_TYPE_Q6_K:    dot_fn = (vec_dot_fn)q6_K_vec_dot;    break;
        default:
            fprintf(stderr, "quantized_matmul_from_q8: unsupported quant type %d\n", weight_type);
            return;
    }

    int64_t blk_sz = block_size_for_type(weight_type);
    int64_t n_blocks_per_col = (n_rows + QK8K_ELEMS - 1) / QK8K_ELEMS;
    int64_t col_stride = (col_stride_bytes > 0) ? col_stride_bytes : (n_blocks_per_col * blk_sz);

    #pragma omp parallel for if(n_cols > 8)
    for (int64_t j = 0; j < n_cols; j++) {
        const void *w_col = (const uint8_t *)W + j * col_stride;
        if (j + 1 < n_cols) {
#if defined(__AVX2__) || defined(__SSE2__)
            _mm_prefetch((const char *)W + (j + 1) * col_stride, _MM_HINT_T0);
#endif
        }
        dot_fn((int)n_rows, &y[j], 0, w_col, 0, q8_x, 0, 1);
    }
}


// ========================================================================
// Batched quantized matmul: N input vectors through the same weight.
// x:  [N, D_MODEL] F32 input
// W:  quantized weight [D_MODEL, n_cols]
// Key: weight data read ONCE from RAM, shared across all N tokens.
// Supports: F32, IQ2_XXS, IQ3_XXS, IQ4_XS, Q5_K, Q6_K, Q4_K
// ========================================================================
void quantized_matmul_batched(const float *x,
                              const void *W, int weight_type,
                              int64_t n_rows, int64_t n_cols,
                              int64_t col_stride_bytes,
                              int N,
                              float *y) {
    if (n_rows <= 0 || n_cols <= 0 || N <= 0) return;

    if (weight_type == GGML_TYPE_F32) {
        const float *w = (const float *)W;
        int64_t stride = (col_stride_bytes > 0) ? (col_stride_bytes / 4) : n_rows;
        #pragma omp parallel for collapse(2) if(N * n_cols > 64)
        for (int i = 0; i < N; i++)
            for (int64_t j = 0; j < n_cols; j++) {
                float sum = 0.0f;
                for (int64_t k = 0; k < n_rows; k++)
                    sum += x[i * n_rows + k] * w[k + j * stride];
                y[i * n_cols + j] = sum;
            }
        return;
    }

    /* IQ2_S / IQ3_S are fused below: the Q8_K vec_dot reads the packed blocks
     * directly, so no F32 weight buffer is materialised (EG-111). */

    if (weight_type == GGML_TYPE_F16 || weight_type == GGML_TYPE_BF16 || weight_type == 30 ||
        weight_type == GGML_TYPE_IQ1_M || weight_type == GGML_TYPE_IQ1_S ||
        weight_type == GGML_TYPE_Q2_K ||
        weight_type == GGML_TYPE_Q8_0) {
        for (int i = 0; i < N; i++)
            quantized_matmul(x + i * n_rows, W, weight_type, n_rows, n_cols, col_stride_bytes, y + i * n_cols);
        return;
    }

    int64_t n_q8_blocks = (n_rows + QK8K_ELEMS - 1) / QK8K_ELEMS;
    int64_t q8_tok_bytes = n_q8_blocks * Q8K_BLOCK_SIZE;
    int64_t q8_total = N * q8_tok_bytes;

    void *q8_all = NULL;
    uint8_t stack_buf[16384];
    if (q8_total <= (int64_t)sizeof(stack_buf))
        q8_all = stack_buf;
    else {
        q8_all = malloc(q8_total);
        if (!q8_all) return;
    }

    for (int i = 0; i < N; i++)
        quantize_row_q8_K(x + i * n_rows, (block_q8_K *)((uint8_t *)q8_all + i * q8_tok_bytes), n_rows);

    typedef void (*vec_dot_fn)(int, float *, size_t, const void *, size_t, const void *, size_t, int);
    vec_dot_fn dot_fn = NULL;
    void q4_K_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void q5_K_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void q6_K_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void q8_0_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void iq2_xxs_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void iq3_xxs_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void iq4_xs_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void ggml_vec_dot_q4_K_q8_K_generic(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void ggml_vec_dot_q4_K_q8_K_avx2(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void q4_K_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);

    switch (weight_type) {
        case GGML_TYPE_IQ2_XXS: dot_fn = (vec_dot_fn)iq2_xxs_vec_dot; break;
        case GGML_TYPE_IQ3_XXS: dot_fn = (vec_dot_fn)iq3_xxs_vec_dot; break;
        case GGML_TYPE_Q4_0:    dot_fn = (vec_dot_fn)wubu_vec_dot_q4_0_q8_k_vd; break;
        case GGML_TYPE_Q3_K:    dot_fn = (vec_dot_fn)wubu_vec_dot_q3_k_q8_k_vd; break;
        case GGML_TYPE_IQ2_XS:  dot_fn = (vec_dot_fn)wubu_vec_dot_iq2_xs_q8_k_vd; break;
        case GGML_TYPE_IQ2_S:   dot_fn = (vec_dot_fn)wubu_vec_dot_iq2_s_q8_k_vd; break;
        case GGML_TYPE_IQ3_S:   dot_fn = (vec_dot_fn)wubu_vec_dot_iq3_s_q8_k_vd; break;
        case GGML_TYPE_IQ4_XS:  dot_fn = (vec_dot_fn)wubu_vec_dot_iq4_xs_q8_k_vd; break;
        case GGML_TYPE_Q5_K:    dot_fn = (vec_dot_fn)q5_K_vec_dot;    break;
#if defined(__AVX2__)
        case GGML_TYPE_Q4_K:    dot_fn = (vec_dot_fn)ggml_vec_dot_q4_K_q8_K_avx2; break;
#elif defined(__aarch64__)
        case GGML_TYPE_Q4_K:    dot_fn = (vec_dot_fn)q4_K_vec_dot; break;   /* NEON */
#else
        case GGML_TYPE_Q4_K:    dot_fn = (vec_dot_fn)ggml_vec_dot_q4_K_q8_K_generic; break;
#endif
        case GGML_TYPE_Q6_K:    dot_fn = (vec_dot_fn)q6_K_vec_dot;    break;
        case GGML_TYPE_Q8_0:    dot_fn = (vec_dot_fn)q8_0_vec_dot;    break;
        default:
            fprintf(stderr, "quantized_matmul_batched: unsupported type %d\n", weight_type);
            if (q8_all != stack_buf) free(q8_all);
            return;
    }

    int64_t blk_sz = block_size_for_type(weight_type);
    int64_t n_blocks_per_col = (n_rows + QK8K_ELEMS - 1) / QK8K_ELEMS;
    int64_t col_stride = (col_stride_bytes > 0) ? col_stride_bytes : (n_blocks_per_col * blk_sz);

    /* Hybrid P/E cores: equal static slices end every dispatch on an E-core
     * (qe measured 32.5ms of an 89ms step waiting). WUBU_DYN_ROWS switches to
     * dynamic chunk dispatch (~WUBU_DYN_KB KiB of weights per chunk, default
     * 64) so fast cores take more rows; results are byte-identical. */
    if (!getenv("WUBU_NO_DYN_ROWS")) {   /* default on (qe-style cursor dispatch) */
        int64_t dyn_kb = 64;
        const char *ek = getenv("WUBU_DYN_KB");
        if (ek) dyn_kb = atol(ek);
        int64_t chunk = (dyn_kb * 1024) / (col_stride > 0 ? col_stride : 1);
        if (chunk < 1) chunk = 1;
        #pragma omp parallel for schedule(dynamic, chunk) if(n_cols > 32)
        for (int64_t j = 0; j < n_cols; j++) {
            const void *w_col = (const uint8_t *)W + j * col_stride;
#if defined(__AVX2__) || defined(__SSE2__)
            _mm_prefetch((const char *)W + ((j + 1) < n_cols ? (j + 1) : j) * col_stride, _MM_HINT_T0);
#endif
            for (int i = 0; i < N; i++) {
                const void *q8_i = (const uint8_t *)q8_all + i * q8_tok_bytes;
                dot_fn((int)n_rows, &y[i * n_cols + j], 0, w_col, 0, q8_i, 0, 1);
            }
        }
        if (q8_all != stack_buf) free(q8_all);
        return;
    }
    #pragma omp parallel for if(n_cols > 32)
    for (int64_t j = 0; j < n_cols; j++) {
        const void *w_col = (const uint8_t *)W + j * col_stride;
#if defined(__AVX2__) || defined(__SSE2__)
        _mm_prefetch((const char *)W + ((j + 1) < n_cols ? (j + 1) : j) * col_stride, _MM_HINT_T0);
#endif
        for (int i = 0; i < N; i++) {
            const void *q8_i = (const uint8_t *)q8_all + i * q8_tok_bytes;
            dot_fn((int)n_rows, &y[i * n_cols + j], 0, w_col, 0, q8_i, 0, 1);
        }
    }

    if (q8_all != stack_buf) free(q8_all);
}

// Subset matmul: compute only specified columns (for output proj logit cache)
// Supports Q5_K, Q4_K, Q6_K (types with vec_dot). Other types fall back to dequant+SGEMM.
void quantized_matmul_subset(const float *x,
                              const void *W, int weight_type,
                              int64_t n_rows,
                              const int *col_indices, int n_cols,
                              int64_t col_stride_bytes,
                              float *y) {
    if (n_cols <= 0) return;
    
    // Handle non-vec_dot types via dequant
    if (weight_type == GGML_TYPE_IQ1_M || weight_type == GGML_TYPE_IQ1_S ||
        weight_type == GGML_TYPE_IQ2_XS ||
        weight_type == GGML_TYPE_Q2_K || weight_type == GGML_TYPE_Q3_K) {
        // For these types, just compute each column individually
        int64_t blk_sz = block_size_for_type(weight_type);
        int64_t n_blocks = (n_rows + QK8K_ELEMS - 1) / QK8K_ELEMS;
        int64_t stride = (col_stride_bytes > 0) ? col_stride_bytes : (n_blocks * blk_sz);
        #pragma omp parallel for if(n_cols > 4)
        for (int i = 0; i < n_cols; i++) {
            int64_t j = col_indices[i];
            const uint8_t *wj = (const uint8_t *)W + j * stride;
            float *f32_buf = (float *)malloc(n_rows * sizeof(float));
            gguf_dequantize(wj, weight_type, n_rows, f32_buf);
            double sum = 0.0;
            for (int64_t k = 0; k < n_rows; k++)
                sum += (double)x[k] * f32_buf[k];
            y[i] = (float)sum;
            free(f32_buf);
        }
        return;
    }
    
    // Vec_dot types: quantize x to Q8_K, then dot per selected column
    block_q8_K q8_buf[32];  // max 8192/256 = 32 blocks — enough for D_MODEL up to 8192
    
    quantize_row_q8_K(x, q8_buf, n_rows);
    
    // Declare vec_dot functions (same as quantized_matmul_batched)
    typedef void (*vec_dot_fn)(int, float *, size_t, const void *, size_t, const void *, size_t, int);
    vec_dot_fn dot_fn = NULL;
    
    void q4_K_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void q5_K_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void q6_K_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    void q8_0_vec_dot(int n, float *s, size_t bs, const void *vx, size_t bx, const void *vy, size_t by, int nrc);
    
    switch (weight_type) {
        case GGML_TYPE_Q4_K: dot_fn = (vec_dot_fn)q4_K_vec_dot; break;
        case GGML_TYPE_Q5_K: dot_fn = (vec_dot_fn)q5_K_vec_dot; break;
        case GGML_TYPE_Q6_K: dot_fn = (vec_dot_fn)q6_K_vec_dot; break;
        case GGML_TYPE_IQ2_S: dot_fn = (vec_dot_fn)wubu_vec_dot_iq2_s_q8_k_vd; break;
        case GGML_TYPE_IQ3_S: dot_fn = (vec_dot_fn)wubu_vec_dot_iq3_s_q8_k_vd; break;
        default:
            fprintf(stderr, "quantized_matmul_subset: unsupported type %d\n", weight_type);
            return;
    }
    
    int64_t blk_sz = block_size_for_type(weight_type);
    int64_t n_blocks = (n_rows + QK8K_ELEMS - 1) / QK8K_ELEMS;
    int64_t stride = (col_stride_bytes > 0) ? col_stride_bytes : (n_blocks * blk_sz);
    
    #pragma omp parallel for if(n_cols > 8)
    for (int i = 0; i < n_cols; i++) {
        int64_t j = col_indices[i];
        const void *wj = (const uint8_t *)W + j * stride;
        dot_fn((int)n_rows, &y[i], 0, wj, 0, q8_buf, 0, 1);
    }
}
