/* wubu_quant_geom.h -- compile-time quant-format facts with exactly one owner.
 *
 * Runtime geometry (elements/bytes per block for a given ggml type) belongs to gguf_reader.c:
 * gguf_block_elems() / gguf_block_bytes() / gguf_raw_size(). Ask there whenever the value can be
 * a runtime expression.
 *
 * What lives HERE is only what must be a compile-time constant: array sizes in struct
 * definitions and lookup-table cardinalities. The literals appear once, in this header, instead
 * of being re-typed at every consumer -- which is how quantized_matmul.c ended up with a
 * Q4_0 stride named for Q4_K (docs/quant-literal-budget.json counts the copies).
 */
#ifndef WUBU_QUANT_GEOM_H
#define WUBU_QUANT_GEOM_H

enum {
    WUBU_QK_K = 256,         /* elements in a K-superblock: gguf_block_elems(any QK_K type) */
    WUBU_GRID_ENTRIES = 256, /* iq2xxs/iq3xxs grid tables: one entry per byte value */
    WUBU_K_SCALE_SIZE = 12,  /* scale bytes in a K-superblock (block_q4_K/q5_K scales[]) */
    WUBU_TYPE_DOMAIN = 256,  /* ggml type ids fit in a byte: per-type counter-table extent */
};


/* GGML type ids + per-block byte sizes, moved from gguf_reader.h (2026-12-06):
 * wubu_iq_c11.c includes ggml-common.h, whose block_q8_K collides with
 * gguf_reader.h's, so the format facts both files ask for live here instead. */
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
#define IQ1_S_BLOCK_SIZE   50     // d[2] + qs[32] + qh[16]
#define Q2_K_BLOCK_SIZE    84     // scales[16] + qs[64] + d[2] + dmin[2]
#define Q3_K_BLOCK_SIZE    110    // hmask[32] + qs[64] + scales[12] + d[2]
#define Q8_0_BLOCK_SIZE    34     // d[2] + qs[32]
#define Q4_0_BLOCK_SIZE    18     // d[2] + qs[16] nibbles
#define IQ4_NL_BLOCK_SIZE  18     // d[2] + qs[16], block=32 (same shape as Q4_0)

#endif
