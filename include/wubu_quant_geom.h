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
};

#endif
