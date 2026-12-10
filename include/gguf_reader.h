#ifndef GGUF_READER_H
#define GGUF_READER_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

#include "wubu_quant_geom.h"   /* GGML_TYPE_* enum + block sizes: moved here 2026-12-06 so ggml-common.h consumers (wubu_iq_c11.c) can ask without pulling this header's block types */


// GGUF tensor info
typedef struct {
    char name[256];
    int n_dims;
    int64_t dims[4];
    int ggml_type;        // enum ggml_type
    uint64_t data_offset; // offset from data blob start
} gguf_tensor_info;

// GGUF context
typedef struct {
    // File info
    uint32_t version;
    int64_t n_tensors;
    int64_t n_kv;
    uint32_t alignment;

    // Tensor info array
    gguf_tensor_info *tensors;

    // Data blob location in file
    uint64_t data_blob_offset;
    
    // Tensor info location in file (start of first tensor info entry)
    uint64_t tensors_offset;
    
    // File handle
    FILE *file;

    // Optional: buffered data blob (mmap or malloc'd copy)
    void *data_blob;
    size_t data_blob_size;
    int data_blob_is_mmap;   /* munmap (not free) on close */
    void *data_blob_mmap_base;   /* page-aligned mapping start (munmap target) */
    size_t data_blob_mmap_len;
} gguf_ctx;

// Open GGUF file and parse headers
gguf_ctx* gguf_open(const char *path);

// Buffer entire data blob in RAM for fast tensor reads
// Call after gguf_open, before any gguf_read_tensor_f32 calls
int gguf_buffer_data(gguf_ctx *ctx);
int64_t gguf_tokenizer_token_count(gguf_ctx *ctx);  /* vocab size from the GGUF KV */

/* Numeric KV value by key (i32/f32/u64/i64/f64), default if absent. The
 * reader normally skips KV values; this re-walks the KV section like
 * gguf_tokenizer_token_count. Used by the loader to read the model's
 * runtime dims (embedding_length, head_count, rope.*, ...). */
int64_t gguf_read_kv_i64(gguf_ctx *ctx, const char *want, int64_t def);

/* lfm2_load.c API (the LFM2.5 loader uses these) — thin wrappers over
 * the KV walker. Return 1 on found, 0 on absent. */
int gguf_kv_get_i32(gguf_ctx *ctx, const char *key, int *out);
int gguf_kv_get_f32(gguf_ctx *ctx, const char *key, float *out);
int gguf_kv_get_i32_arr(gguf_ctx *ctx, const char *key, int *out, int max);
int gguf_kv_get_i64_arr(gguf_ctx *ctx, const char *key, int64_t *out, int max);
/* String KV by key. Copies at most out_cap-1 bytes; returns 1 on found. */
int gguf_kv_get_str(gguf_ctx *ctx, const char *key, char *out, size_t out_cap);

// Calculate raw (quantized) byte size for a tensor type/element count
int64_t gguf_raw_size(int ggml_type, int64_t n_elems);
int gguf_block_elems(int ggml_type);   /* elements per block, 1 for flat types */
int gguf_block_bytes(int ggml_type);   /* bytes per block, from gguf_raw_size itself */

// Dequantize raw quantized bytes to f32
void gguf_dequantize(const uint8_t *data, int ggml_type, int64_t n_elems, float *output);

/* Fused IQ4_XS row dot against an f32 activation (no activation quantisation); see gguf_reader.c. */
float in2_dot_iq4_xs_f32(const uint8_t *row, const float *x, int n_in);

/* Fused IQ1_S row dot against an f32 activation; see gguf_reader.c. */
float in2_dot_iq1s_f32(const uint8_t *row, const float *x, int n_in);

/* Fused Q8_0 row dot against an f32 activation; see gguf_reader.c. */
float in2_dot_q8_0_f32(const uint8_t *row, const float *x, int n_in);

// Find a tensor by name
gguf_tensor_info* gguf_find_tensor(gguf_ctx *ctx, const char *name);

// Read tensor data (dequantized to float32)
// Returns number of floats written, or 0 on error
int gguf_read_tensor_f32(gguf_ctx *ctx, gguf_tensor_info *tensor, float *output, int64_t max_elems);

// Close GGUF file and free context
void gguf_close(gguf_ctx *ctx);

// IQ1_S / Q6_K dequantization (called internally by gguf_read_tensor_f32)
void dequantize_q6_K_row(const uint8_t *data, float *output, int64_t n_elems);
void dequantize_q4_0_row(const uint8_t *data, float *output, int64_t n_elems);
void dequantize_q8_0_row(const uint8_t *data, float *output, int64_t n_elems);
void dequantize_q4_K_row(const uint8_t *data, float *output, int64_t n_elems);
void dequantize_iq1_s_row(const uint8_t *data, float *output, int64_t n_elems);
void dequantize_iq2_xxs_row(const uint8_t *data, float *output, int64_t n_elems);
float in2_dot_q6k_f32(const uint8_t *row, const float *x, int n_in);
float in2_dot_iq2s_f32(const uint8_t *row, const float *x, int n_in);
double in2_dot_iq3_xxs_f32(const uint8_t *row, const float *x, int64_t n_in);
float in2_dot_q4k_f32(const uint8_t *row, const float *x, int n_in);
float in2_dot_iq2_xxs_f32(const uint8_t *row, const float *x, int n_in);
void dequantize_iq2_xs_row(const uint8_t *data, float *output, int64_t n_elems);
void dequantize_iq2_s_row(const uint8_t *data, float *output, int64_t n_elems);
/* These two were called from wubu_inkling2_fwd.c without a declaration, so the compiler assumed an int return
 * and could not check the arguments. They return void, so nothing was computed wrongly -- but an implicit
 * declaration is undefined behaviour that compiles green, and the next signature change would have been silent.
 * They belong here, with their siblings, because gguf_reader.c is their only definition. */
void dequantize_iq4_xs_row(const uint8_t *data, float *output, int64_t n_elems);
void dequantize_iq3_xxs_row(const uint8_t *data, float *output, int64_t n_elems);

// IQ2_XXS block-level operations (for on-the-fly dequant dot product)
void dequantize_iq2_xxs_block(const uint8_t *block, float *output);
float iq2_xxs_dot_block(const uint8_t *block, const float *x);
float iq2_xxs_dot_row(const uint8_t *qdata, int n_elems, const float *x);

// Embedding ops
void wubu_exp_map(const float *input, int dim, float R, float *output);
void wubu_log_map(const float *input, int dim, float R, float *output);
float wubu_norm(const float *v, int dim);
float wubu_dot(const float *a, const float *b, int dim);

/* Block sizes in bytes live in wubu_quant_geom.h (included above). */
extern const uint64_t iq2xxs_grid[WUBU_GRID_ENTRIES];   /* the one IQ2_XXS codebook (gguf_reader.c) */
#define WUBU_GGUF_NAME_MAX 256    /* tensor/key name buffers in gguf_reader.c */
#define WUBU_GGUF_PREFETCH_WINDOW (256u << 20)   /* read-ahead window (256 MiB) */

// Block struct for Q8_K (256 elements)
typedef struct {
    float   d;               // delta (scale)
    int8_t  qs[256];         // quants (256 int8 values)
    int16_t bsums[16];       // sum of quants in groups of 16
} block_q8_K;

// Quantize F32 values to Q8_K blocks (k must be multiple of 256)
void quantize_row_q8_K(const float *x, block_q8_K *y, int64_t k);
int in2_gemv_q6k_q8(int nt, int n_in, int n_out, int64_t rb, const unsigned char *src, const float *X, float *Y);

// Generic Q8_K-based quantized matmul
void quantized_matmul(const float *x,
                      const void *W, int weight_type,
                      int64_t n_rows, int64_t n_cols,
                      int64_t col_stride_bytes,
                      float *y);

// Quantized matmul with pre-quantized Q8_K input (reuses activation quant)
void quantized_matmul_from_q8(const void *q8_x,
                              const void *W, int weight_type,
                              int64_t n_rows, int64_t n_cols,
                              int64_t col_stride_bytes,
                              float *y);

// Batched quantized matmul: N input vectors through same weight
// Weight data read ONCE from RAM, shared across all N tokens
void quantized_matmul_batched(const float *x,
                              const void *W, int weight_type,
                              int64_t n_rows, int64_t n_cols,
                              int64_t col_stride_bytes,
                              int N,
                              float *y);

// Subset quantized matmul: compute only specified columns
// col_indices: array of n_cols column indices to compute
// y: output array [n_cols], one logit per specified column
void quantized_matmul_subset(const float *x,
                              const void *W, int weight_type,
                              int64_t n_rows,
                              const int *col_indices, int n_cols,
                              int64_t col_stride_bytes,
                              float *y);

// IQ1_S grid table (2048 × uint64) for GPU constant memory upload
const uint64_t *gguf_get_iq1s_grid(void);

// Read raw quantized bytes from a tensor (no dequantization)
// Works with or without buffered data_blob. If data_blob is NULL, reads from file.
// Allocates internal buffer and copies data into 'output' (which must be at least raw_size bytes).
// Returns the number of bytes read, or 0 on error.
int gguf_read_raw_tensor(gguf_ctx *ctx, gguf_tensor_info *tensor, void *output);

// Float16 → Float32 (exported for wubu_weight.c and dequant paths)
float gguf_f16_to_f32(uint16_t h);

#ifdef __cplusplus
}
#endif

#endif // GGUF_READER_H
