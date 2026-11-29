# GGUF facts that shape this engine's loaders and gates

## Quant type ids: name them by number

This engine's `ggml_type` enum stops at BF16 (30); files produced by current llama.cpp carry ids the
enum does not name, so type switches need the numbers:

| id | type | block | bytes/block |
|---|---|---|---|
| 39 | MXFP4 | 32 elements | 17 (E8M0 scale + 16 B) |
| 40 | NVFP4 | 64 elements | 36 (4 x UE4M3 per 16 elements + 32 B) |
| 42 | **Q2_0** (not MXFP4) | 64 elements | 18 (fp16 d + 16 B of 2-bit codes) |

Ids that ARE in the enum but that this engine's device dispatch may not implement — check before
assuming a model is two types, because one 12B file here is 22/21 in 43 layers and **18/23 in five**:

| id | type | block | bytes/block | layout |
|---|---|---|---|---|
| 18 | IQ3_XXS | 256 | **98** | fp16 `d`, `qs[64]` grid indices, `scales_and_signs[8]` u32 |
| 21 | IQ3_S | 256 | 110 | fp16 `d`, `qs[64]`, `qh[8]`, `signs[32]`, `scales[4]` |
| 22 | IQ2_S | 256 | 82 | fp16 `d`, `qs[32]`, `qh[8]`, `scales[8]` |
| 23 | IQ4_XS | 256 | **136** | fp16 `d`, u16 `scales_h`, `scales_l[4]`, `qs[128]` |

Decode math (ggml-faithful, `src/wubu_dequant_fp4.c` and `src/wubu_cuda_quant.cu`):

- E2M1 codes are a **16-entry table** (`0,1,2,3,4,6,8,12` then the negatives), not four magnitudes;
  a four-entry table reads out of bounds for any code >= 4.
- E2M1 nibble order is low nibble first (`j -> element j`, high nibble -> `j + block/2`), not
  interleaved even/odd.
- UE4M3 scale is a **4-bit** exponent (bias 7) with a 3-bit mantissa, times **0.5**.
- MXFP4's E8M0 byte decodes as `2^(e-128)`. Q2_0 is symmetric with a **signed** fp16 `d`, so a
  lattice check must compare against `|d|` and allow both code signs.
- **IQ3_XXS**: per 32-element group, `aux32 = scales_and_signs[g]`; `db = d*(0.5 + (aux32>>28))*0.5`;
  the four sub-entries `l` use `signs = ksigns_iq2xs[(aux32 >> 7*l) & 127]` and grid indices
  `qs[8*g + 2*l]`, `qs[8*g + 2*l + 1]`, each grid entry contributing **four** codes (a `uint32`). Low
  four sign bits negate the first grid's codes, the high nibble the second's.
- **IQ4_XS**: per 32-element group, `ls = ((scales_l[g/2] >> 4*(g%2)) & 0xf) | (((scales_h >> 2*g) & 3) << 4)`,
  `dl = d*(ls - 32)`. Elements `0..15` are the low nibbles of the group's 16 bytes, elements `16..31`
  the high nibbles — **the two nibble halves of one sub-block share its scale**, so do not look for a
  second scale for the high half.

Fail closed on an unknown id and report which tensor and id blocked the load; never guess a layout.

## Validate a block-format decode with a one-block harness, not with an argument

A decode can be inspected to death and still be wrong; 150 lines of CUDA were argued correct for a
whole session on the strength of reading the reference, and only a numeric harness settled it. The
recipe, ~40 lines of `.cu` plus 30 of Python, and it ran in seconds:

1. Build **one** synthetic block in Python with valid fields (fp16 scale, random grid indices, random
   scale/sign words), and step the RNG per byte — a filler that does not advance writes the same block
   everywhere and makes every comparison trivially pass.
2. Write a kernel with **four threads** (`entry = threadIdx.x`) that decodes one block and writes the
   256 signed codes plus the 8 group scales to global memory. Four threads, not a warp: it exercises
   the decode without any fragment layout.
3. Dequantise the same bytes in Python from the reference formula and compare element by element, and
   the scales separately. Report the count of mismatches, not the worst error — "0 of 256 codes, scales
   exact" is the result that retires the question.
4. Only then run the dot. A warp-wide `mma` assembled with **all lanes holding the same column**
   computes a cross-product and returns values ~1e6 too large; that is a broken harness, not a broken
   kernel — give each lane its own column, or test with dp4a first.

Two facts this settled: the IQ3_XXS and IQ4_XS decodes were exactly right, and the tables really had
reached the device (`[TBL] iq3xxs 04040404 04040414 ... | iq4nl -127 -104 -83 -65`, matching ggml's
first entries). A missing table upload produces the same symptom as a wrong decode — all-zero dots
with a successful launch — so prove the table first, then the arithmetic.

## Metadata getter polarity

`gguf_kv_get_str` / `gguf_kv_get_i32` / `gguf_kv_get_f32` return **1 on success, 0 when absent** —
the inverse of the file-level `gguf_read_*` helpers. A probe written as
`if (gguf_kv_get_str(...) != 0) return ERR_ARCH;` rejects every valid file. Wrap them in one-line
helpers so the polarity is stated in one place.

## Logical vs physical layers

`<arch>.block_count` can be the **logical** depth. One MoE model declares 48 with only 24 blocks of
tensors: its 12-layer core (6..17) is stored once and executed `num_loops = 3` times, so
`logical 0..5 -> 0..5`, `6..41 -> 6..17`, `42..47 -> 18..23`. Derive the stored count as
`n_layer - (n_loops - 1) * (core_end - core_start)` and keep one mapping function; a loader that
iterates `block_count` reports hundreds of missing tensors for no reason.

Head counts are not derivable from `d_model` either (q is 3072 wide for a 2304-wide model) — read
`attention.head_count` / `head_count_kv` when published, else take them from the `blk.0.attn_q` /
`blk.0.attn_k` dims.

## Validate a raw-size calculation against the file, not against your own arithmetic

`gguf_raw_size()` is easy to get wrong per type, and a wrong size corrupts every offset after it.
Cheap structural proof: for consecutive tensors, the difference between `data_offset` values must
equal `raw_size(type, n_elems)`. Check it over every tensor of the type just added — one mismatch
means the block layout is wrong. Pair it with a lattice check for float formats (every dequantized
value must be `code * scale` for a code in the format's table).

A tensor's implied column count is the same trick from the other end: `raw_bytes / (K/256 * bytes_per_block)`
must equal the expected output width. Doing that for the five odd-typed layers here confirmed 15,360
columns and 22,579,200 bytes, which retired "the dims are wrong" as a hypothesis in one line.

## Never gate a codec against itself

A dequantiser gated only by a test written from the same table passes while being wrong. Gate
against an independent implementation (`gguf_dequantize()`, itself written against llama.cpp) or
against structure in the file (offset strides, lattice membership). A whole fp4 module sat in the
repository, gated and linked, with a wrong 4-entry table and zero call sites — an audit that counts
call sites, not tests, is what exposes that.

This extends to the device side: a new M-row kernel A/B'd against the engine's existing per-row
kernel only proves the two agree, and both can be wrong together. The reference for a numeric claim is
the path that produces the model's correct text (here, the host f32 matmul), not another GPU kernel
that happens to share its assumptions.

## Read a tensor past 2 GB with a 64-bit seek

`fseek(f, (long)(data_blob_offset + t->data_offset), SEEK_SET)` truncates on Windows once the offset
exceeds 2 GB: the read lands elsewhere in the file and the dequantiser receives plausible-looking
garbage. In an 8.5 GB file this reported Q4_K at `+1.5e6 .. +7.4e6` where the block header was
perfectly sane (`d = 1.24e-4`, `dmin = 1.11e-3`), which reads exactly like a broken dequantiser and is
not. Use `_fseeki64`, and when a magnitude complaint appears, decode one block header (fp16 `d`,
fp16 `dmin`) straight from a known offset first — sane scales mean the complaint is about your probe.

## An IQ-quant MoE file carries per-expert `.scale` companions

Expert tensors in a quantised MoE decode to `+-hundreds` while every dense tensor in the same file
decodes to `+-0.05`. That is the file's convention, not a misread: each expert tensor has a sibling
`<...>_exps.scale` (F32, one value per expert, ~4e-5..2e-4) that the runtime multiplies in, and the
product lands in the same range as everything else. Before filing "the dequant is 4 orders off", look
for the `.scale` tensors and multiply one expert's weights by its scalar.

Sampling one tensor per type is the cheap coverage check: a modern MoE file uses 15 types (F32, Q8_0,
Q4_K, Q5_K, Q6_K, IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ4_XS, BF16, NVFP4, Q2_0) and all of them
decode through the shipped readers. `BF16` is id **30 and already in this engine's enum** — adding a
`case 30` to a dequant switch that already has one is a self-inflicted duplicate-case error.

## Whole-tensor dequant: the reader does not do it — use the engine's own per-type decode

`gguf_read_tensor_f32` is not a general dequantiser: on a real MoE file it fails on **every**
non-expert type present (measured 0/8 types OK). Route through the engine's own decode instead. The
reader exports `dequantize_q4_K_row` / `dequantize_q6_K_row` (llama-reference, exact) for types 12/14;
for types the engine only decodes inside its dot kernels, transcribe from the authoritative source
(IQ4_XS from `src/wubu_vecdot_iq4xs.c`, IQ3_XXS from upstream `dequantize_row_iq3_xxs`) and read raw
bytes straight from `c->data_blob + t->data_offset`. The reader's raw-size gate also blocks unknown
ids, so compute `rawsz = ((ne + 255)/256) * bytes_per_block` yourself and skip `gguf_read_raw_tensor`.
Cast f16 scales through the reader's proven `gguf_f16_to_f32` — a hand-rolled half→float had a
subnormal bug that only a magnitude/sanity pass caught.

## Extracting the engine's static quant tables, and verifying a transcribed decode

The grid/sign tables live in `src/quantized_dot_generic.c` delimited by
`GGML_TABLE_BEGIN(type, name, size) {` ... `GGML_TABLE_END()`. Two parser traps: the terminator is the
**macro** `GGML_TABLE_END()` — there is no literal `}` line, so stop on a line starting
`GGML_TABLE_END` or the scan swallows the following function and over-collects; and **hex tables must
tokenize with `0x[0-9a-fA-F]+`, not `-?\d+`**, because the latter splits `0x04040404` into `0` +
`04040404` and over-collects ~3.4x. `assert len(vals) == size` after parsing and emit the grid as
`0x%08x` so a wrong count is obvious.

Verify a transcribed decode **1:1 against the engine's own generic vec-dot** (not another shadow):
`quantize_row_q8_K` a random activation, reconstruct `xr[i] = q8[i/256].d * q8[i/256].qs[i%256]`, and
compare `Σ f[i]*xr[i]` to `ggml_vec_dot_<type>_q8_K_generic` on the identical raw bytes. Run it over
~50 random activations and report the WORST relative diff — a near-cancelling dot inflates the ratio,
so treat >1e-6 (up to ~1e-4 on a near-zero dot) as fp32 summation order, not a transcription bug; the
matches that matter are the well-conditioned ones sitting at ~1e-7.
