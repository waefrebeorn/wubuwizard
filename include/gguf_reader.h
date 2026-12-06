#ifndef GGUF_READER_H
#define GGUF_READER_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

// GGML type enum (relevant subset)
enum ggml_type {
    GGML_TYPE_F32    = 0,
    GGML_TYPE_F16    = 1,
    GGML_TYPE_Q4_0   = 2,
    GGML_TYPE_Q4_1   = 3,
    GGML_TYPE_Q5_0   = 6,
    GGML_TYPE_Q5_1   = 7,
    GGML_TYPE_Q8_0   = 8,
    GGML_TYPE_Q8_1   = 9,
    GGML_TYPE_Q2_K   = 10,
    GGML_TYPE_Q3_K   = 11,
    GGML_TYPE_Q4_K   = 12,
    GGML_TYPE_Q5_K   = 13,
    GGML_TYPE_Q6_K   = 14,
    GGML_TYPE_Q8_K   = 15,
    GGML_TYPE_IQ2_XXS = 16,
    GGML_TYPE_IQ2_XS  = 17,
    GGML_TYPE_IQ3_XXS = 18,
    GGML_TYPE_IQ1_S   = 19,
    GGML_TYPE_IQ4_NL  = 20,
    GGML_TYPE_IQ3_S   = 21,
    GGML_TYPE_IQ2_S   = 22,
    GGML_TYPE_IQ4_XS  = 23,
    GGML_TYPE_IQ1_M   = 29,
    GGML_TYPE_BF16    = 30,  // bfloat16 (IEEE)
    /* WuBu extensions: these two exist in this tree's model and nowhere upstream. They were written as bare 40 and 42
     * at every site that touches them -- the lane's slot table, the down-type guards, the block-geometry switches --
     * so nothing could tell a type id from a block size from an expert count. */
    GGML_TYPE_NVFP4   = 40,  // 36 B per 64 weights (d[4] UE4M3 + qs[32])
    GGML_TYPE_Q2_0    = 42,  // 18 B per 64 weights
};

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

// Block sizes in bytes, one owner (ggml layouts; TQ = type ids in the enum above).
#define IQ2_XXS_BLOCK_SIZE 66     // d(2) + qs[32]*u16(64)
#define IQ2_XS_BLOCK_SIZE  74     // d(2) + qs[32]*u16(64) + scales[8]
#define IQ3_XXS_BLOCK_SIZE 98
#define IQ4_XS_BLOCK_SIZE  136
#define Q4_K_BLOCK_SIZE    144    // d(2) + dmin(2) + scales[12] + qs[128] (modern, no qh)
#define Q5_K_BLOCK_SIZE    176    // d(2) + dmin(2) + scales[12] + qh[32] + qs[128]
#define NGRID_IQ1S         2048   // IQ1_S grid entries (from ggml-common.h)
#define IQ1S_DELTA         0.125f
#define IQ2_S_BLOCK_SIZE   82     // d(2) + qs[64] + qh[8] + scales[8]
#define IQ3_S_BLOCK_SIZE   110    // d(2) + qs[64] + qh[8] + signs[32] + scales[4]
#define IQ1_M_BLOCK_SIZE   56     // qs[32] + qh[16] + scales[8]
#define Q6_K_BLOCK_SIZE    210    // sizeof(block_q6_K): 128+64+16+2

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
