# GGUF addressing and quant-decoder reference (for independent Python checks)

Numbers to verify an engine stage against, without re-deriving them from `ggml-quants.c` each time. Source of
truth is always the extracted C; this table is the checklist of what to extract and the traps in each layout.

## Addressing

- Tensor info section ends at some offset; the data section starts at the next **32-byte aligned** boundary
  (`(pos + 31) // 32 * 32`). Absolute tensor offset = that base + the tensor's `data_offset` from the header.
  Using the base alone shifts every row and yields finite, plausible, wrong numbers.
- Row `r` of a tensor with dims `[ne0, ne1, ...]` is at `base + off + r * row_bytes`, where `row_bytes` is
  `ne0 / block_elems * block_bytes`. `ne0` is the row LENGTH; `ne1` counts rows. For an embedding or output
  matrix the row index IS the token id.
- Values are little-endian; `f16` decodes with `np.frombuffer(x, dtype=np.float16)`.
- **Alignment belongs to the type's block size, not to a round number.** A row-read helper that rejects any
element offset not a multiple of 256 refuses legal rows: a Q2_0 tensor's block is 64 elements, so a `down` row
stride of 1152 is 18 whole blocks and valid while `1152 % 256 = 128`. The symptom is not wrong values — the
whole forward fails with a shape error on a path that reads rows rather than whole tensors, which reads like a
model-format problem. Guard on the type's own block size (K/IQ types keep their 256) and confirm the row
strides you pass are multiples of it.

## Decoder layouts

| type id | name | block elems | block bytes | layout traps |
|---|---|---|---|---|
| 8 | Q8_0 | 32 | 34 | `d` f16 + 32 int8 |
| 14 | Q6_K | 256 | 210 | `ql[128] qh[64] scales[16] d[2]`; walked in two 128 halves, each advancing `ql += 64, qh += 32, sc += 8` |
| 17 | IQ2_XS | 256 | 74 | `d[2] qs[32]×u16 scales[8]`; `grid = iq2xs_grid[q & 511]`, `signs = ksigns[q >> 9]`. The SIGN INDEX WIDTH is a property of the file, not of canonical ggml — see below |
| 19 | IQ1_S | 256 | **50** | `qh` is `uint16_t qh[8]` = 16 bytes, so 2+32+16. A size table saying 42 under-allocates and corrupts the heap while values still decode correctly |
| 23 | IQ4_XS | 256 | 136 | `d[2] scales_h[2] scales_l[4] qs[128]`; 8 sub-blocks of 32, each consuming **16 qs bytes**: `q = qs[ib*16 + j]` |
| 30 | BF16 | 32 | 64 | `uint16 << 16` reinterpreted as float32 |
| 40 | NVFP4 | — | — | already implemented in the fp4 helper; check `n_elems <= 0` returns are handled |
| 42 | Q2_0 | 32 | 18 | see `dequantize_row_q2_0` |

Two bug patterns recur and both decode to plausible magnitudes:

- **Per-sub-block pointer advance missed.** Indexing `qs[j]` for every sub-block instead of `qs[ib*16 + j]`
  reuses the first 16 bytes eight times. Every value is in range.
- **Lookup tables from memory.** `kvalues_iq4nl` is `GGML_TABLE_BEGIN(int8_t, kvalues_iq4nl, 16)` with the
  values on the following line (no braces), and `iq1s_grid` is 2048 `uint64_t` entries. Read them out of
  `ggml-common.h`; a remembered table produces wrong-but-bounded values.

## Solving an unfamiliar packing from a test vector

Source reading alone cannot settle a packing question, and neither can a cross-check that reuses the engine's
own index expression. When a decoder disagrees — or when the bytes carry more entropy than the canonical
layout can hold — take a test vector and solve.

1. Write a throwaway probe that reads the head of the tensor directly and calls the ENGINE's own
   `gguf_dequantize` for 256 elements (one block), printing those values beside the 74/136/whatever raw bytes.
   The engine's decoder is known to produce usable output, so this vector is ground truth for the packing.
2. Solve for the unknowns. Divide each output by the block scale `d` (first two bytes, f16). Under
   `db = d * (0.5 + ls) * 0.25` each value is `db * grid[k]`, and `ls` is CONSTANT across a 32-element
   sub-block while `grid` is confined to a known range. Enumerate `(ls, grid)` per element, then intersect the
   sets across the elements of one sub-block — the intersection is usually a single pair.
3. Accept only a bit-exact match (max|diff| `0.0`, not 1e-06) before wiring the decoder into a check.
4. Confirm the block stride independently of the decoder: read the f16 exponent of the presumed scale over
   ~200 consecutive blocks. The correct stride gives a near-constant exponent (std < 1, all scales the same
   order of magnitude); wrong strides give std ~9 because the "scale" bytes are then arbitrary payload. This
   retires offset, data base and stride in one measurement.

**Sign-index width is provenance, not a constant.** Canonical ggml IQ2_XS is a 9-bit grid index plus a 3-bit
sign index — 12 of 16 bits, so the high nibble of every `qs` word is zero. A file whose `qs` words carry full
16-bit entropy and whose `q >> 9` reaches 127 is using a 7-bit sign index against a 128-entry `ksigns_iq2xs`
table. Check the engine's own table size before declaring a decode bug: a 12-bit reading of a 16-bit variant
fails on the first block and looks exactly like a broken decoder. Consequence for claims: quant correctness
must be stated against the file's variant, never against canonical ggml, when the two differ.

## MoE expert scales (applied AFTER the dot product)

A quantised expert set may carry `ffn_gate_up_exps.scale` and `ffn_down_exps.scale` — F32, one value per
expert, present on some layer ranges and absent on others (a file can ship them for the first 20 layers and
none for the last 4). They are load-bearing, not cosmetic: measured on one file the values spanned `0..2e-4`
and applying both was the difference between correlation `1.0000000` and `0.48` — i.e. unrelated output.

- Order matters: multiply gate and up AFTER their product and BEFORE the activation; multiply down AFTER its
  product. Folding a scale into the weights instead, or applying it to the activation, changes the result.
- An absent `.scale` is 1.0. Its presence is a property of the layer range, not of the quant type.
- Verify on a layer that HAS the scale. A MoE check run only over the range without one proves nothing about
  this path — and a per-layer dump that overwrites a fixed filename will hand you exactly that wrong layer.

## Post-processing that must be inverted in a check

- **Logit softcap** `tanh(x/cap)*cap` (cap 30 for some models). To compare against a raw dot product, invert:
  `cap * atanh(clip(y/cap))`.
- **Padded vocabulary.** An output matrix may have more rows than real tokens (e.g. 201024 rows vs 200058
  tokens). Rows past the real vocab are meaningless; the reference drops them before sampling. Without that
  mask generation can select a padding row and emit an empty token — mask them to `-1e30` in the engine, and
  note the unpadded count is often a separate KV/metadata field from the matrix dim.

## Reading ids back as text

The engine may expose only a token count, no detokeniser. Walk the KV section for `tokenizer.ggml.tokens`
(array type 9: `uint32 elem_type` then `uint64 count`, recursing per element) and expand the space marker.
Gemma-family vocabularies use `\u0120` (rendered `Ġ`) plus `<0xNN>` byte escapes; SentencePiece uses `▁`
(U+2581). A wrong escape map shows up as mojibake that looks like a broken model rather than a broken
renderer.

## Order to verify a ported architecture

1. Metadata: arch, block count, expert count/top-k, loop count, vocab padded vs unpadded, tensor census.
2. Embedding gather + its norm (compare a single token's row RMS).
3. Layer 0 end to end — it is the one layer with no block-residual history, so it is the cheapest reference.
4. Per-stage dumps of layer 1: the first place block states, per-layer queries and any depth mix actually run.
5. Final norm + LM head (bisects the graph in half).
6. Router and one expert slice to six decimals, then the MoE composition through a whole layer.
7. The special layers last (full/dynamic-conv/loop variants) — everything unique to them is unexercised until a
   sequence long enough to reach their operating point exists.
