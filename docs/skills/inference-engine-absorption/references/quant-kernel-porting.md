# Porting quantized dot products (CPU and GPU)

How to take a block-quantized type that has no fused dot product and make it fast
without breaking exactness, in this engine family.

## Order of work

1. **Measure per type first.** Wrap the matmul dispatch with per-type counters (calls,
   cumulative ms) and add a forward-vs-sample split in the CLI driver, behind one env var
   (`WUBU_GPU_STATS=1`). One short decode then names the real cost centres. A type with no
   fused dot shows multi-millisecond per call because the whole tensor is dequantised per
   call; fused types sit near 0.2-0.3 ms per call. Do not port by guessing which type is hot.
2. **Port the scalar kernel first** and gate it against the repo's own dequantiser
   (`gguf_dequantize` -> F32) instead of against the upstream C source. Reference dot =
   dequantised weights against the dequantised Q8_K row (`d * qs[j]`). A missing constant
   factor or a wrong index mapping then shows up as a constant ratio or a structural error,
   not as an ambiguous tolerance question.
3. **Then port the vector kernel** and have the gate assert three things: vector == scalar,
   vector == F32 reference, and fail-closed on NULL/short input.
4. **Wire it at the leaf dispatcher** (`quantized_matmul.c` switch), not inside a widely
   linked helper object (see the link-surface pitfall in SKILL.md).

## Format traps that cost iterations

| Type | Trap |
|---|---|
| Q3_K | `block_q3_K` stores the fp16 scale **last** (`hmask[32] + qs[64] + scales[12] + d`), unlike Q4_K/Q5_K where it is first. Reading `d` from offset 0 gives plausible garbage. |
| IQ2_S / IQ2_XS | Dequant carries the IQ2-family factor `0.125 * (1 + 2*scale)` on the integer accumulation (equivalently `d*(0.5+ls)*0.25` per value). Dropping it costs an exact factor of 8. |
| IQ2_S | `qs[64]` is 32 quant bytes followed by 32 sign bytes; `qh[8]` holds 2 more index bits per entry. Grid index = `qs[l] \| ((qh[ib32] << (8-2*l)) & 0x300)`. |
| IQ2_XS | Four grid entries per 32-element group (not one): `qs[4*g + l]`, 9-bit index + 7-bit sign pattern. `scales[g]` low nibble covers entries 0-1, high nibble covers 2-3. |
| IQ4_XS | 6-bit scale = `scales_l[ib/2]` nibble combined with 2 bits of `scales_h`, minus 32; values are 4-bit codes into the 16-entry `kvalues_iq4nl` table. One 16-byte chunk of `qs` is ONE sub-block: low nibbles are elements 0..15, high nibbles elements 16..31, and **both halves share that sub-block's scale** — the two scales packed in `scales_l[pair]` belong to the even and odd sub-blocks of the pair, not to the nibble halves. Activations must be `q8 + sub_block*32 + quarter*4`; dropping `sub_block*32` makes every sub-block read the first 32 activations. Both mistakes give plausible timings and wrong tokens. |
| Q4_0 | 18-byte blocks of **32** elements (8 per Q8_K 256-block); element order is the 16 low nibbles then the 16 high nibbles of `qs[0..15]`, value `nibble - 8`. |
| MXFP4 (id 39) | 17 bytes / 32 elements: one E8M0 exponent byte (`scale = 2^(e-128)`, ggml `GGML_E8M0_TO_FP32_HALF`), then low nibble -> element j and high nibble -> element j+16. |
| NVFP4 (id 40) | 36 bytes / 64 elements: 4 x UE4M3 scales (one per 16-element sub-block) + 32 data bytes. UE4M3 = 4-bit exponent bias 7, 3-bit mantissa, then multiply by 0.5 (`(1+m/8) * 2^(e-7) * 0.5`). Per sub-block 8 bytes: low -> j, high -> j+8. |
| Q2_0 (id 42) | 18 bytes / 64 elements: fp16 `d` + 16 bytes of 2-bit codes, 4 per byte low bits first, value `((q & 3) - 1) * d`. The scale may be negative — do not reject a non-positive `d`. |
| E2M1 codes | The code table is the **16-entry** set (0,1,2,3,4,6,8,12 and the negatives) for every 4-bit-float type. A four-entry magnitude table is the FP4 2-bit code set and reads out of bounds on any nibble >= 4. |

## Device kernel mapping that measured fastest

- One lane per grid entry (`lane = group*4 + entry`, 8 values per lane) covers a 256-element
  block exactly and keeps adjacent lanes reading adjacent bytes.
- For the formats whose block is 8 sub-blocks of 32 elements (IQ3_XXS, IQ4_XS), map
  `lane -> (sub_block = lane>>2, quarter = lane&3)`: each lane owns 4 low-nibble and 4
  high-nibble elements of its sub-block, so 32 lanes cover the 256-element block with one
  index computation and one warp reduction per column.
- Fold the sign bits into the grid bytes, then use `__dp4a` for the 4-wide int8 multiply-add.
- **One warp per output column, looping blocks in registers with a single write** beat one
  warp per (column, block) with `atomicAdd`: 0.25 ms vs 0.35 ms for a 15360x3840 IQ2_S matvec
  on a 6 GB laptop GPU. Atomics per block also force a `cudaMemsetAsync` of the output per call.
- Keep lookup grids in `__device__` memory, never `__constant__`: each lane indexes a
  different entry, and constant memory serialises divergent addresses (2.6x -> 5.5x when moved).
- Compute achieved bandwidth before optimising further, but do **not** assume the remaining gap
  is the read pattern. 18.9 MB in 0.25 ms is ~75 GB/s against ~192-204 GB/s peak, and on that
  evidence every memory-shaped rewrite measured neutral-or-worse: warps per block 2/4/8/16 are
  flat, two columns per warp gains 6 % then falls behind, split-K is neutral, and a coalesced
  3x32-byte block read with shuffles is *slower* (77.5 GB/s) although it fetches 96 B instead of
  160 B per 82-byte block. What closed the gap was instruction count: the hand-written fp16
  decoder (branch plus normalise loop for subnormals) called once per lane per block cost 28 %,
  and `__half2float` took the same kernel from 78 to 100 GB/s. Count per-lane ALU work before
  writing a tiled or tiled-GEMM kernel.
- Time stages separately and with production launch shapes: upload, quantise, kernel, download.
  A stage timed with a different grid than the engine uses misreports by an order of magnitude
  (a single-block q8_K launch read 38 us/call against a fraction of that in production), and the
  per-call breakdown (`~0.01 ms upload + ~0.04 ms quantise + kernel + ~0.035 ms download` for a
  60 KB output) sets the floor under every narrow matvec.
- Mirror the host Q8_K quantizer exactly on device: signed element with the largest magnitude,
  `iscale = -127/max_val`, stored `d = -max_val/127`, round half away from zero. A sign or
  reciprocal error produces plausible-but-inverted logits (garbage tokens); a rounding
  difference diverges greedy output after a handful of steps.

## Measure on buffers the card cannot cache

- Rotate 2-3 weight buffers between iterations. Re-reading one 19 MB buffer reports ~240 GB/s
  from L2 hits; the engine's true streaming rate on the same kernel is 76-100 GB/s. Any
  benchmark that reuses one buffer inflates the result and hides regressions.
- Keep a launch-shape sweep in the harness (2/4/8/16 warps per block). It is three lines and it
  converts "occupancy is probably the limit" into a measurement in one run.

## Accept a device kernel with a numeric gate, not with tokens

Before wiring a device kernel into the decode path, add a gate that compares it against the
CPU port **per column**: random legal blocks (every bit pattern is a valid block for nibble
formats), 64-96 columns, relative tolerance. Order matters — a wrong device mapping still
produces a plausible tok/s number, so speed cannot reveal it. The first broken IQ4_XS
mapping ran at 10.0 tok/s and merely changed every greedy token, which reads as
"quantisation differs" rather than as a bug.

- Errors this gate localised that token comparison could not: scale applied to the wrong
  nibble half, and a missing `+ sub_block*32` on the activation pointer.
- Decode-path token equality is the *regression* check after the numeric gate passes, not
  the acceptance test. Compare CPU and GPU greedy prefixes explicitly, not just tok/s.
- A DLL export that takes device pointers cannot be gated from host fixtures. Call the host
  wrapper that uploads, dispatches by type and downloads (in wubuwizard:
  `wubu_cuda_quant_matvec_host`, extended to dispatch every type-specific kernel). Handing
  host buffers to the device-pointer export returns success and all-zero output.
- Give the host wrapper the same type dispatch as the engine's `wubu_gpu_matvec()`, or the
  gate cannot exercise a newly added kernel at all.

## Gate shape for a ported kernel

- Deterministic xorshift fixtures; 64 random blocks per type; fp16 scales kept in a normal
  range so the dot is meaningful.
- Relative tolerance against the F32 reference: ~1e-7 when the integer accumulation order is
  identical, 1e-3..1e-5 when a vector kernel reorders the sum.
- A two-block case so cross-block accumulation is exercised, not just block 0.
- Fail-closed assertions: NULL pointers, and a length that is not a multiple of the block size.
- If a kernel variant is wrong and has no callers, delete it and say so in the evidence line;
  do not keep it behind a comment hoping a later session finishes it.

## Fuse the dequantise into the dot — but only when the replacement is vectorised

- **A fused scalar row dot can be SLOWER than materialise-then-dot.** Removing the float buffer only pays if
  the replacement is vectorised. A fused scalar IQ2_XS kernel measured 48,014 / 48,121 ms against
  42,230 / 42,227 ms for the materialised path (twice each, identical logits) because it serialised eight
  dependent `double` adds per 32-element group while the materialised dot interleaved two accumulators over a
  contiguous row. Keep the losing variant behind an env switch WITH its numbers, and promote a fused path only
  once it also has a vector kernel.
- **A per-row read is a syscall per row.** `malloc` + `_fseeki64` + `fread` + `free` inside the slice helper
  meant ~2.2M seek/read pairs per token (8 experts x 4608 rows x 20 layers x 3 loop passes). Mapping the GGUF
  once and serving reads from the mapping moved a 5-token forward 61,346 -> 42,774 ms (1.43x) with identical
  logits. Check the read path before attributing cost to arithmetic — but note the read was only 30% of the
  total, so this is a check to run, not a fix to assume.

- **Materialising a quantised tensor as float32 is an amplification, not a convenience.** One expert's
  gate/up is ~1.5 MB of IQ2_XS and its down ~0.8 MB of Q2_0, but `malloc(2*DFF*d*4)` + `malloc(d*DFF*4)`
  is 32 MB written and read back per expert — a 14x amplification, about 5 GB of transient traffic a token
  over 8 experts and 20 layers. Allocate ONE ROW (a few thousand floats, L1-resident), dequantise into it,
  dot it, discard it.
- **Keep the materialising path behind an env switch and gate the fused path on identical output** — same
  top-1 id and logit, to every printed digit. The fused path is a pure memory-traffic change, so anything
  but bit-identical output means the row offset or the scale order moved.
- **A per-row dequant slice must validate alignment against the TYPE's block size, never a flat 256.**
  `Q2_0` blocks are 64 elements, so a row stride of `DFF = 1152` is a legal 18 blocks even though
  `1152 % 256 = 128`. A flat-256 guard in the slice helper rejected every expert's `down` row; the whole
  forward returned `ERR_SHAPE` and the binary printed no top-1 at all — which reads like a broken port
  rather than a guard that was one constant too strict. 64 also divides Q8_0's 32-block and every
  256-block K/IQ type reaches the helper only at strides that are multiples of the model width.
- **Record the negative results with their numbers so the next session does not retry them.** Caching the
  dequantised DENSE weights (dequantise once, hand each caller a copy) measured 60.75 s against 61.35 s
  without it — inside noise — so dense dequantisation is not the hot spot of a scalar CPU path, and paying
  ~2.6 GB of RAM for it would have been a loss dressed as an optimisation. When MoE staging and dense
  caching are both ruled out by measurement, add per-stage timing inside a single layer (norm+qkv,
  attention, o-proj, ffn, head) instead of inventing a third memory hypothesis.

## CPU AVX2 kernels in C11

- **C11 only, and 1:1 when translating.** Intrinsics live in `.c` files. A C++ AVX kernel from another engine
  is a source of algorithms; port the algorithm, or when the user asks for a translation, port the file 1:1
  (same constants, same order of floating-point operations, same integer lanes) — never link the C++
  translation unit. Mechanical C++-isms to strip: namespaces, `std::atomic` -> `<stdatomic.h>` `_Atomic`,
  `std::memcpy/exp/fma/max/atoi/getenv` -> C equivalents, `noexcept`, `constexpr` tables, and `template <int TY>`
  format specialisations -> `switch` or `static const` tables carrying the SAME constants.
- **Compile-time target attribute plus a runtime guard, never a global `-mavx2`:**
  `__attribute__((target("avx2,fma")))` on the kernel and `__builtin_cpu_supports("avx2")` in the entry point,
  falling back to the scalar reference. **`fma` must appear in the target string** or `_mm256_fmadd_ps` fails at
  the `always_inline` boundary with "target specific option mismatch".
- **Q2_0 (18 B / 64 elements) is the cheapest vector win.** Eight contiguous elements live in two quant bytes,
  so broadcast that 16-bit word, shift each lane by `2j` with `_mm256_srlv_epi32`, mask with 3, subtract 1,
  convert and `fmadd` — no gather, no scratch buffer. Measured 12.64x on a 2304-element row (0.028 s vs 0.354 s
  over 120k dots), worst relative error 5.9e-08.
- **IQ2_XS (74 B / 256 elements) needs no rebuild at all:** the grid already holds eight int8 magnitudes and the
  sign word holds eight sign bits, so one 8-element contribution is
  `_mm_maddubs_epi16(mag_u8, _mm_sign_epi8(act_i8, sign8))` -> `_mm_madd_epi16` -> `hadd`.
- **Quantise the activation ONCE per matvec, not per row.** Build a 32-element int8 block plus its scale in the
  caller and reuse it across all 2,304 rows of the expert; quantising inside the row kernel throws away the
  amortisation that makes the vector path pay at all.
- **int8 activations change the numbers — say so.** Top-1 stayed identical while the logit moved 29.6508 ->
  29.6436 (2.4e-4 relative). Present that as the expected quantisation effect, not as a bit-exact match.
- **`ggml-common.h` only declares its block structs under a decl macro** (`GGML_COMMON_DECL_C` from C,
  `GGML_COMMON_DECL_CPP` from C++). Define it before the include or every `block_*` type is undeclared.
- **`ggml-quants.c` compiles standalone as C** for reference dequantisers and `quantize_row_q8_K_ref`, but
  needs stubs for `ggml_abort` and `ggml_row_size` at link time — cheap, and it gives a reference path written
  by the format's own authority rather than by you.
- **`clock()` on Windows has millisecond resolution.** A 2304-element dot needs ~100k iterations before a
  timing means anything; below that both variants measure 0.001 s and the harness reports a confident 1.00x.
- **Synthetic block fixtures need sanitised fp16 scales:** write the exponent field to 1..30 and the mantissa
  from the PRNG, otherwise random 16-bit `d` values produce inf/NaN blocks and the comparison is meaningless.

## Batching, and where the dense path hid its cost

- **The reuse unit is the decoded weight row, not the function call.** Every row kernel in this family
  (`wubu_iq_rows`, maya's `iq256_rows`, ggml's multi-token paths) takes an array of activation pointers for
  exactly this reason. A per-position call decodes the matrix again for each token, which makes a working
  kernel look barely better than the scalar path it replaced.
- Measured on a 5-token prefill, same prompt, kernels already wired for every type: dense projections batched
  across the window 12,655 -> 8,021 / 8,234 ms, with the logit moving 22.52 -> 29.25 as the dense path stopped
  using fp32 activations. Cumulative 42,774 -> 8,021 ms over the whole stretch.
- **Audit per-token loops for projections that do not depend on the token.** One relative-position projection
  was computed in a pre-pass and then again inside every query iteration, `n_tok` times, on weights and an
  input that never changed. Keep the per-token results in an `n_tok * width` buffer and index into it.
- **Chunk the LM head; do not hand the kernel 201,024 rows in one call.** The kernel path allocates its row
  block up front, so a single call over the full vocabulary wants ~492 MB. Chunk by rows (8192 was fine) and
  pass `elem_off = row * width` — as long as the width is a multiple of both the weight block and the
  activation block, every chunk offset is legal. That change alone also removed a 1.85 GB float copy of the
  head from the image.
- **Check the tensor handle's own type before assuming the dense path is quantised.** Bucketing the GGUF by
  tensor role showed the attention and head matrices are a MIX (Q8_0, Q4_K, Q5_K, Q6_K, IQ3_XXS, and BF16 for
  small ones like the sink), so enabling "the kernel family" for MoE does nothing for dense until each of those
  types is in the verified allowlist.

## Absorbing a whole kernel family 1:1

The pattern for taking a reference engine's entire AVX2 kernel set into the C11 tree, as opposed to one type.

1. **Enumerate the formats the checkpoint actually uses before translating anything.** Parse the GGUF
tensor-info block and bucket `gate_up`/`down` (or the equivalent per-role tensors) by type. On one model the
answer was gate/up = 16(7 layers)/17(6)/22(5)/19(6) and down = 42(17)/40(7): two formats carried 25% and 29% of
the MoE work and neither had a kernel, while the intuitively "hot" types were already covered.
2. **Confirm a 1:1 source exists per format before writing one.** `nm` the authority's compiled AVX2 object and
read the exported `vec_dot_*` symbols, or grep the arch source. ggml ships `iq1_s_q8_K`, `nvfp4_q8_0`,
`q2_0_q8_0`, `q6_K_q8_K` and `q8_0_q8_0` in `ggml-cpu/arch/x86/quants.c` even where a third-party engine covers
only the IQ2/IQ3 families; every uncovered format had an upstream function to translate.
3. **Delegate a whole-file 1:1 translation, but give the child the gate, not just the goal.** The brief needs:
exact source path and output path, the hard C11 rule, the required public C entry points with full signatures
(`n` = elements per row, not blocks), the verbatim `gcc` command that must exit 0, and an instruction to
**print** verification numbers — bit-identical counts against the authority's own function per type plus a
double-precision reference — rather than assert success. Ask it to re-run the existing sweep afterwards so the
already-covered types cannot regress.
4. **Re-verify the child's numbers yourself.** Compile the unit, count lines, grep that no C++ construct
survived (comments mentioning `std::` are fine), and re-run its harness. A summarised "144/144 bit-identical"
is a self-report; the second run is what makes it evidence. In this case the independent run reproduced it
exactly, which is the point of doing it.
5. **A child writes into the repo while it runs.** Do not measure against the tree mid-flight: a half-written
translation unit reported every new type as supported and produced a 7-logit drift that looked like a wiring
bug. Also avoid `git add -A` while a child is active — it captures its in-progress file; stage the specific
paths you changed.

### Activation formats are keyed off the block layout, not a preference

| activation | block | types |
|---|---|---|
| `block_q8_K` | 256 elements, float `d`, 16 per-16 sums | K-quants and IQ1/IQ2/IQ3 (`12,13,14,16,17,18,19,21,22,23,29`) |
| `block_q8_0` | 32 elements, fp16 `d` | `8` Q8_0, `40` NVFP4, `42` Q2_0 |

Feeding the wrong one yields plausible numbers rather than a crash, so key it off the type and expose a helper
(`act_kind`, `block_elems`) so callers cannot get it wrong silently.

### Two instruments that answer questions a logit cannot

- **Per-type isolation.** An env var that restricts the kernel path to ONE type (`IN2_TY_ONLY=19`) turns a
  combined drift into a per-type drift: three types each contributed -0.23 to -0.65 logits alone but -7 together,
  which is compounding through layers and not one broken kernel.
- **Kernel vs the engine's own dequantiser on REAL bytes from THIS file.** Comparing each kernel row against
  `in2_dequant_slice` + a scalar dot separates "the file's encoding is not the authority's struct" from
  "int8 activation noise". Every type disagreed by 0.25-12% per row, *including the one already trusted*, which
  proved it was quantisation of the activation and not a layout error. A kernel can be bit-identical to the
  authority on synthetic blocks and still disagree on real rows, and only this comparison distinguishes the two.

### State the numerics honestly

An int8-activation path computes what the production engines compute; an fp32-activation path is **more
accurate** than they are. So "the fast path matches the slow path" is the wrong acceptance test for this class
of change — the right one is a reference output re-derived from a known-good run, plus a report that names the
divergence rather than hiding it behind an unchanged top-1.
