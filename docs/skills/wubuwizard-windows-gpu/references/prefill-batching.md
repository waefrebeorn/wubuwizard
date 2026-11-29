# Batched prefill on a small card

Prefill is the metric a user feels (time to first token), and it is a different problem from
decode: decode is one row against every weight, prefill is M rows against the same weights.
Measure TTFT on a >=1000-token prompt, never on a 20-token prompt, because the per-token path
degrades with prompt length and the short case flatters it.

## Structure decision table

Measured on a 12B IQ2 quant, RTX 4050 (6 GB), 87-token prompt:

| structure | tok/s | why |
|---|---|---|
| batched forward, CPU matmul | 7.3 | the CPU must stream the whole weight set per row; the GPU already holds it |
| `M` rows through the `M == 1` device kernel | 3.4 | M synchronised H2D/D2H round trips per tensor per layer, weight read never amortised |
| per-token loop, device FFN + fused attention | 14.1 | today's default; each token pays the full weight pass once |
| batched forward, `M`-row kernel, IQ2_S only | 14.3 | same weight pass serves MT rows; ties the loop with less total work |
| **batched forward, `M`-row kernel for IQ2_S + IQ3_S** | **17.2** | beats the per-token loop (13.9) by 24 %; IQ3_S is the rest of the volume |
| + batched device attention (`G4_ATTN_GPU_BATCH`) | **17.4** | attention was the quadratic term; 1717 tokens 196 s -> 111 s |
| + fused Q/K/V over the prompt (one staging, one Q8_K pass) | **17.6-17.8** | prefill had no fused path at all, so it staged and quantised the same rows three times per layer |
| + `IQ2S_MT 16` (interleaved A/B on an idle card) | **18.5** | the last MT that still keeps occupancy full; 1717 tokens 111 s -> 109 s |
| + IQ2_S and IQ3_S through `mma.sync` int8, one weight pass | **23.5** | decode unchanged, destination moved to a padded shared tile; 1717 tokens 109 s -> 80 s |

Two conclusions that generalise:

- **Batching on the CPU cannot win** when the weights already sit in VRAM. Do not spend time
  improving a CPU batched matmul for that reason; the comparison is bandwidth, not code quality.
- **What an `M`-row kernel amortises is the weight DECODE, not the dot.** For a low-bit format the
  grid lookup, sign application, scale nibble and block scale are identical for every row; that is
  the repeated work to eliminate. The dp4a itself simply multiplies by M and is unavoidable.

## Kernel shape that worked

One warp per output column, unchanged from the decode kernel. Per column:

1. Loop the column's 256-element blocks.
2. Decode the block **once** into registers: magnitude words, sign bytes, block scale, per-entry
   scale nibble, and the combined `wd = 0.125f * d * ls`.
3. Loop a tile of MT rows, doing `__dp4a` against each row's q8 bytes and accumulating `acc[t]`.
   **MT=16 is the measured optimum** (`IQ2S_MT 16` in the source). Tune it by interleaved pipeline
   A/B only, one define at a time, on an idle card. Two verdicts were published wrong before that: the
   first "MT=8 loses on occupancy" came from a build that changed `IQ2S_MT` and `IQ3S_MT` together,
   and the second "MT=16 loses, cause unexplained" was measured with a test suite running. Clean,
   alternating builds:

   | MT | s (87 tok) | tok/s | registers | warps/SM |
   |---|---|---|---|---|
   | 4 | 4.85 / 4.88 | 17.9 / 17.8 | 35 | 48 |
   | **16** | **4.69 / 4.69** | **18.5 / 18.5** | 56 | 48 (full) |
   | 32 | 5.03 / 5.01 | 17.3 / 17.4 | 128 | 16 |
   | 64 | — | — | 254 | 8 |
   | 96 | — | — | 384 B stack frame (accumulators in local memory) | — |

   `acc[MT]` costs one register per row, so rows-per-weight-pass and occupancy trade almost exactly
   and the optimum is the last MT that still keeps occupancy full. Read the register count for the
   kernel by name with `nvcc "-Xptxas=-v" -c src/wubu_cuda_quant.cu` and grep `Used N registers`
   rather than assuming; a cluster of entry functions is printed per file, so match on the mangled
   name.
4. After the block loop, reduce each `acc[t]` across the 32 lanes and have lane 0 write
   `y[(m0 + t) * n_cols + col]`.

Keep the M=1 arithmetic path identical to the per-row kernel (same block order, same lane sum,
same shuffle) so the two can be compared bit for bit. Rows are quantised to q8_K once per
matmul (one launch per row into a persistent device buffer), not per block.

## Gate

- Per-column, at real model shapes (`K` a multiple of 256, the model's actual `n_cols`), on random
  legal blocks — every bit pattern is a valid block for these formats, so random data is a legal
  fixture and needs no model.
- `M = 1` must equal the existing gated per-row kernel exactly; that proves the refactor is
  transparent before `M > 1` is trusted at all.
- Reference for `M > 1` is a dequantise-and-dot in the test tool, not another device kernel. A
  second device implementation agrees with the first for shared bugs.
- End-to-end bar is unchanged: the greedy continuation from a batched prefill must match the
  per-token loop's, and 24 tokens on several prompts is the practical gate. Expect **not** to pass on
  every prompt: batched causal attention sums in a different order than the incremental KV path, so
  a sub-ulp difference is inherent and a near-tie can flip. Measured 6 of 7 prompts identical, the
  seventh parting at token 22. That is a policy decision, not a defect — keep the batched path opt-in
  behind its flag and quote the count, rather than either claiming exactness or discarding a 24 % gain.
- **Prefill attribution exists: route both shapes to separate accumulators.** Every phase timer was
  gated `if (N == 1)`, so prefill had no breakdown at all. Fix: one `g4p_acc(slot, N, ms)` helper that
  sends `N == 1` to the decode table and `N > 1` to a prefill table behind `G4_PROF_PREFILL=1`, and
  print the prefill table at `atexit` even when no decode token ran (the dump's early-return guard
  keys on decode tokens, so a pure-prefill run prints nothing until that is fixed too). Result on 87
  tokens, 4973 ms: **ffn proj 58.0 %, norm+qkv 23.1 %, o-proj 13.1 %, qk norm+rope 3.3 %,
  attention 1.1 %, gelu 1.2 %, head 0.2 %.** The three projections are 94 % of prefill. Prefill is a
  matmul problem and nothing else; the earlier guesses (tied head ~6 %, projection-type coverage 24 %)
  were both wrong and this is the measurement that retires the question.
- **Account for prefill as bytes x passes / achieved rate before hunting a slow path.** 4 GB of
  weights x 22 passes (M=87 at MT=4) / 21.5 GB/s = 4.1 s against 4.9 s measured, and each projection
  lands on the same ~21.5-22.5 GB/s. If that arithmetic closes, there is no hidden slow path — the
  only levers are fewer passes and a better rate, and both were measured dead below.
- **An isolated harness shows which stage costs what; only an interleaved pipeline A/B decides a
  change.** Standalone the kernel runs 15.0 ms at MT=4, 10.5 at MT=16 and 9.97 at MT=32 — yet MT=32
  loses in the pipeline, because the harness holds one 19 MB tensor while the engine streams 4 GB.
  Trust the pipeline; use the harness only to attribute cost, and give it the shipped kernel's exact
  memory-space qualifiers (see the `__constant__` trap in SKILL.md).

## Harness flags worth having

- `G4_PREFILL_BATCH=1` — run the batched forward instead of the loop, so the comparison is one
  command rather than a rebuild.
- `G4_PREFILL_CPU=1` — force the CPU matmul inside the batched forward, so the device path can be
  A/B'd within the same structure.
- a debug print of `dev`/`M`/`type` per matmul under an env gate — this is what proves the new path
  ran at all.

## Batching buys a percentage, not a multiple, and it shrinks with prompt length

Same change, two prompt lengths, per-token loop to M-row batch:

| prompt | per-token | batch (M-row) | delta | TTFT |
|---|---|---|---|---|
| 87 tokens | 13.9 tok/s | **17.2 tok/s** | +24 % | — |
| 1717 tokens | 7.3 tok/s | **8.8 tok/s** | +21 % | 235 s -> 196 s |

The percentage holds while the absolute rate halves, which is the shape of a quadratic term taking
over. Amortising the projections does not rescue a long prompt; whatever is quadratic (attention over
M x M positions, still a CPU pass while the projections sit on the card) has to be fixed separately.
Do not quote the 87-token number as the prefill figure — it is the flattering end of the curve.

## Traps that produced fake results

- **Preserve a block format's pointer advance exactly when templating its decoder across rows.**
  `iq3s_block_dot` advances `qs`/`signs` once per **half**-block; an M-row copy that advanced them
  once per `ib32` pair produced pure noise on every prompt — two generations of garbage tokens is
  what a silent block-stride slip looks like. The token gate caught it, inspection did not: template
  kernel bodies by copying the reference's loop structure, then gate before timing anything.

- **`B` and `T` are multiplied, not alternatives.** A forward entry point that takes both and uses
  `N = B * T` turns an 87-token prompt into 7569 rows when the prompt length is passed for both.
  It allocates, then dies — which reads exactly like the engine's batched path being broken.
- **A device pointer is NULL unless the GPU path was requested.** Comparing a new device kernel
  against "the CPU path" without the GPU flag compares CPU to CPU and reports a perfect tie. Print
  the flag's effect, not just the timing.
- **Prefill only needs the last row's logits.** Only the final prompt position is sampled; computing
  the tied head for every row is M times the largest matmul for nothing. Guard it and keep an
  escape hatch for callers that need all rows.
- **The head is a small share of prefill.** Skipping the useless rows is correct and nearly free
  (~6 % here). If prefill is slow, the projections are the cost; do not stop at the head.

## Measured dead ends — do not re-test these

Each was a plausible in-kernel theory, built, measured against the pipeline, and reverted. The
numbers are here so a later session does not spend the round again.

| change | result | verdict |
|---|---|---|
| decode two weight blocks per iteration (unroll x2) | 17.3 vs 17.3 tok/s | neutral — memory latency is not the limit |
| branchless sign mask (`__vsub4` on a nibble-derived byte mask) | 5.01/5.04/4.97 s vs 5.07/5.04/5.02 s | inside +-0.7 % noise; kept only as fewer instructions, not as a win |
| stage the 8 KiB codebook in shared memory per block | 15.6 vs 17.4 tok/s | worse — blocks are short-lived, the 8 KiB copy is paid per block |
| one 2D quantise launch instead of M per-row launches | 16.2 vs 17.4 tok/s | worse — launch overhead was never the cost |
| split K over two warps per column | 15.7 vs 17.4 tok/s | worse; the per-warp chain is not the limit either |
| split K only where the grid is one wave (cols < 2048) | 17.7 vs 17.7 tok/s | neutral |
| MT=16, interleaved on an idle card | 4.69 s vs 4.85-4.88 s | **better, +3.6 %, kept** — the earlier "worse" readings were background load |
| MT=32 | 5.01-5.03 s vs 4.69 s | worse — 128 registers cut occupancy to 16 warps/SM |
| shared-memory accumulators (one weight block feeds all 87 rows) | 23.7 ms vs 11.1 ms isolated | worse, **0.47x** — shared RMW is 3 instructions where a register add is 1, and 45 KB/block caps 4 warps |
| IQ3_S lane remap (sub-block-per-lane instead of lane-per-block) | 19.0/19.0 and 18.9/18.8 tok/s | neutral — memory and ALU trade exactly, so a memory-bound kernel gains nothing from fixing its ALU |
| codebook staged once per long-lived grid-strided block | 17.6 vs 17.6 tok/s | neutral — shared is no faster than the L1 the gathers were already hitting |
| batched causal attention on the device | 1717 tok 196 s -> 111 s (−43 %), 87 tok +2 % | **kept** (`G4_ATTN_GPU_BATCH`) |

Six structural theories measured and falsified in one stretch — LM head, MT register pressure, wire
latency, sign-mask instruction count, shared-memory codebook staging, split-K latency — while the
only two changes that moved the number were removing a whole repeated stage (attention off the CPU,
three staging passes collapsed to one). The generalisation: on this kernel, prefer **removing work**
to **re-scheduling the same work**; every re-scheduling attempt has been neutral or negative.

## Fused Q/K/V for prefill: two traps

- **A fused entry point that exists only for `M == 1` leaves prefill paying the full per-tensor
  cost.** `wubu_gpu_qkv3` was decode-only, so prefill uploaded `normed` and ran Q8_K on it three
  times per layer. Adding an `M`-row export that stages and quantises once, then runs three M-row
  kernels against the same q8 rows, is worth ~2 % and is the correct structure regardless.
- **`kv_eq` layers have no V projection** (v is a copy of k), so an eligibility test that requires
  `attn_v.dev` silently falls back on all of them. Pass **k's weights as the V projection** — the
  result is bit-identical to copying k — which took device coverage from 33/48 to 38/48 layers.
  Print the coverage (`device=N fallback=M`, broken out by `kv_eq` / `share_kv`) rather than assuming
  the fused path engaged; the tell for a partial path is a per-tensor upload count that is a multiple
  of the layer count.

## Cost is per token here, not per weight pass — measure that before building a drafter

Prefill rate against prompt length: 31 tokens 18.1, 45 tokens 18.4, 76 tokens 18.2, 87 tokens
18.3 tok/s. **Flat**, i.e. ~55 ms per prompt token regardless of batch size, so batching amortises
almost nothing in this engine. Two consequences worth carrying:

- **Speculative decoding by prompt lookup would gain ~1.3x here, not the 2-3x the drafting literature
  reports** — verifying k draft tokens costs k rows at the same per-token price, so the win is capped
  by the prefill/decode rate ratio of the moment. Do not build a drafter to fix prefill on this
  engine until the per-token cost falls; re-run this length sweep after any change that should make
  batching pay and check the flatness is gone first.
- A cost that is linear in rows *and* insensitive to passes means the per-row work (activation
  staging, q8 quantisation, per-row dot volume) dominates the weight stream. That is the opposite of
  the usual GEMV intuition and it is why several weight-traffic optimisations came back neutral.

## Per-shape accounting beats "the kernel is slow"

`G4_MV_STATS=1` times every M-row bridge call and prints type, columns, K, M, call count, ms/call and
the rate computed from bytes actually moved. Corrected numbers at 87 tokens:

| type | shape | calls | ms/call | GB/s |
|---|---|---|---|---|
| 21 | 3840x4096 (o-proj) | 40 | 12.13 | 11.4 |
| 22 | 15360x3840 (ffn gate/up) | 86 | 10.28 | 10.8 |
| 21 | 3840x15360 (ffn down) | 7 | 45.43 | 11.4 |
| 21 | 3840x8192 (attn_q) | 8 | 21.13 | 13.1 |
| 22 | 4096x3840 | 5 | 3.80 | 7.8 |

Uniform. There is no pathological tensor, and no per-type kernel deserves attention ahead of the
others.

- **Verify a derived rate's arithmetic before believing it, and write the formula next to the
  number.** The first version of this print assumed one pass over the tensor and a flat 0.42 bytes per
  weight. It reproduced neither the tile count (`ceil(M/MT)`) nor the real bits per weight, and it
  reported IQ3_S at 3 GB/s against IQ2_S at 14.4 — a phantom 4.8x that sent a whole round at the
  wrong kernel before the formula was checked. Recompute from bytes actually moved (tensor bytes x
tiles) and confirm the types agree before drawing a conclusion from the difference.

## The reference on this box

Same machine, same GGUF, same session:

| engine | backend | pp87 | tg32 |
|---|---|---|---|
| llama.cpp (CUDA build) | CPU — it ships no `ggml-cuda.dll` | 7.28 | 4.60 |
| llama.cpp (Vulkan build) | Vulkan, RTX 4050 | **477.36** | **24.31** |
| this engine, dp4a | CUDA | 18.3 | 13.6 |
| this engine, mma.sync | CUDA | **23.5** | 13.6 |

So decode is within 1.8x and prefill started 26x behind, and the gap decomposes exactly: one weight
pass at ~22 GB/s against six at ~11 GB/s. Everything cheap has been measured and reverted — MT
4/8/16/32, split-K, unroll, lane remap, codebook staging, one-launch QKV, shared accumulators.

## Tensor cores: what they actually bought, and what upstream actually does

Moving IQ2_S and IQ3_S to `mma.sync.aligned.m16n8k32.s8.s8.s32` (16 rows x 8 columns x 32 k in one
instruction, decode unchanged, only its destination moved to shared int8) measured, interleaved on an
idle card with `G4_NO_MMA=1` as the switch:

| prompt | dp4a | mma | gain |
|---|---|---|---|
| 87 tokens | 18.4 / 18.3 tok/s | **23.5 / 23.6** | +28 % |
| 1717 tokens | 16.3 tok/s (105.21 s) | **21.5 tok/s (79.81 s)** | +32 % |

Token identity: 7 of 7 natural prompts identical over 12 tokens each against the dp4a path; the
87-token harness prompt parts at token 9, the same rounding-tie class as every other path here.

**Then reading upstream corrected the conclusion.** llama.cpp's `mmq.cuh` dispatches **IQ2_S and
IQ3_S to `ggml_cuda_mmq_vec_dot_q8_0_q8_1_dp4a`** — dp4a — and still reaches 477 tok/s. The `_mma`
variants are for Q4_0/Q8_0/Q2_K/FP4, and `MMQ_DP4A_MAX_BATCH_SIZE 64` makes dp4a the preferred path
for these types. So the instruction is one lever worth ~30 %, not the whole 26x; the rest is the tile
staging below. Verify which vec_dot a type dispatches to before claiming the instruction is the answer.

### Upstream's tile scheme (adopt this, it is the remaining gap)

From `ggml_cuda_mmq_load_tiles_iq2_s`:

    threads_per_row = (MMQ_ITER_K / (4*QR2_S)) / 2   // 256 K / 16 / 2 = 8 threads
    nrows           = warp_size / threads_per_row   // one warp covers 4 rows
    x_qs[i*(2*MMQ_TILE_NE_K + 1) + 8*kqsx + 2*l]    // +1 int per row: bank-conflict padding
    x_df[...] = ((ls & 0x0F)*d + d/2)/4             // scales as floats in the same tile
    __vsub4(grid ^ signs, signs)                    // signs as 0/0xFF masks, __vcmpne4 to build

A warp decodes a whole 256-value block for four rows at once into a conflict-free padded tile, then
runs many dot products from it. Activations are pre-transposed at quantisation time into
`block_q8_1_mmq` (4 x q8_1 blocks of 128 values, padded 16 bytes) so a tile copies contiguously to
shared. The difference from this engine is not the instruction but the staging: stage a K-slab for a
row-tile once, padded, and consume it many times, rather than re-staging per column with a barrier
around every block.

### Two bugs that ran at full speed while producing nonsense

- **A fragment index must include the block header and the per-block stride.** `c_q8_k` is
  `{ float d; int16 bsums[16]; int8 qs[256]; }`, so block b's activations start at
  `b*sizeof(c_q8_k) + 36` and sub-block g occupies `qs[g*32 .. g*32+31]`. Omitting both still measured
  2x faster than dp4a while writing unrelated bytes into the output.
- **A 32-k chunk of IQ2_S straddles two scale nibbles.** The chunk covers four grid entries; entries
  0,1 take the low nibble and 2,3 the high, so a single scale per chunk is inexpressible and showed as
a 1600-count error on a 3415 maximum. The b-fragment splits exactly on that boundary — `b[0]` is the
  first 16 k, `b[1]` the second — so **two mma per chunk, each scaled by its own nibble**, is exact.
  IQ3_S does not need this: a 32-value chunk there is exactly one half-block with one scale nibble.

- **A uniform-data test is not evidence of correctness.** With every magnitude 1, signs 0 and scales
  0 the kernel matched the reference to 1.6e-07 *while the scaling was still wrong*, because the test
  cannot see a permutation or a missing factor. Gate with both: uniform (proves the fragment layout
  and k ordering) and random legal blocks (proves the scaling). Random data is a legal fixture for
these formats, so the second test needs no model.
- **Pad the shared tile to an odd word stride.** With a 256-byte row stride every column's tile starts
  at the same bank offset and the b-fragment reads collide; 260 bytes (65 words) staggers them. This is
  what upstream's `+1 int per row` is for — copy the padding, not just the tile size.

## Stage accounting inside a fused block: use events, not arithmetic

A phase timer says "ffn 1693 ms"; it cannot say whether that is the matvec or the copy around it. Six
CUDA events inside the M-row FFN, enabled by an env flag, accumulated into per-stage totals and
printed once per 43-call layer sweep, cost one build and answered the question that three rounds of
transfer arithmetic had answered wrongly:

    [FFN-STAGE] per layer call, ms: upload 0.16  q8(x) 0.04  gate+up 8.07
                                    gelu 0.05  q8(gu) 0.03  down 3.92  download 0.00 | total 12.27

**Transfer is 1.3 %. The two matvecs are 11.99 of 12.27 ms.** The 87-row Q8_K passes together cost
0.07 ms. Two consequences:

- The theory that the FFN was transfer-bound — and every optimisation designed from it — was chasing
  something that is not there. The confirming experiment: folding the o-projection and the residual
  add into the attention block removes a 1.3 MB download and a 1.3 MB re-upload per layer, and
  measured **31.4 vs 31.5 tok/s**, i.e. nothing.
- Per-call rate computed from *packed* bytes is the honest one. Each FFN matrix is 15360x3840 at 2.7
  bits ≈ 19.9 MB, so gate+up at 8.07 ms is ~4.9 GB/s — not the 11-13 GB/s a stats print computes from
  expanded bytes. Recompute from tensor bytes x passes before concluding a kernel is at its floor.

Keep the stage flag off during A/B: the end of the instrumented call synchronises the events, which
costs a few percent and will show up as a loss for whatever change is under test.

## Per-layer and per-tensor dumps: how a 43 % target was found

A coverage counter (`fused=43/48`) looked healthy for many sessions while the cost sat in the five
layers not covered. Adding two diagnostics found it in one run:

    [FFNL] <layer> <ms> fused=<0|1>          per-layer wall time of the whole FFN section
    [FFNT] <layer> g=<type> u=<type> d=<type> dev=<0|1>   per-tensor quant types

    layer  0 15.4   1 205.1   2 14.6   3 14.6   4 14.6   5 233.8 ... 8 230.5 ... 11 230.6 ... 47 252.6
    the five slow layers:  g=18 u=18 d=21|23      everything else:  g=22 u=22 d=22|21

- **A per-row kernel in a batched path re-reads the whole weight matrix per row.** Type 18 (IQ3_XXS)
  and 23 (IQ4_XS) had correct single-row kernels, and the prefill fallback called them once per row,
  so M=87 rows x 19.9 MB is what 230 ms per layer is. Writing the M-row version — same block shape and
  same mma tail as IQ2_S, only the decode differing — took all 48 layers to `fused=48 fallback=0`,
  those five layers from 205-253 ms to ~15 ms, and prefill **2.70 s -> 1.39 s (32.2 -> 62.5 tok/s)**.
- **Judge a new decode against a CPU dequantiser transcribed from upstream before touching the dot.**
  Two synthetic blocks (one per type), decoded by the kernel's own code and compared element-wise with
  the ggml reference formulas: **0 of 256 codes wrong, scales exact** for both. That retired the decode
  as a suspect and pointed at the mma consumption instead — inspection alone had already "verified" the
  same decode twice without finding anything.
- **First rule the tables out, then the decode, then the dot.** A missing codebook upload produces
  all-zero dots with a successful launch, which reads exactly like the wrong-text symptom. One export
  that memcpys the first entries back to the host settled it: `[TBL] iq3xxs 04040404 04040414 04040424
  04040c0c | iq4nl -127 -104 -83 -65` matched upstream's first entries.
- **A warp-wide mma harness that gives every lane the same column measures a cross-product, not the
  kernel.** With all 32 lanes reading one shared tile the warp computes nonsense (values ~1e8 where the
  reference was ~1e2), and that garbage says nothing about the real kernel — it is the harness that is
  invalid. A faithful test needs 32 distinct columns staged in shared memory, matching the shipped
  kernel's column-to-warp mapping and its `sW` / `sLo` / `sHi` layout. Do not publish a verdict from a
  single-column harness, in either direction.
- Once a fused path is measurably 2x but numerically wrong, **gate it behind an env flag and keep the
  tree on the correct path.** The commit, the flag's comment and the doc should all say what is
  verified (tables present, decode exact) and what is not (the mma consumption), so the next session
  resumes at the harness rather than re-deriving the setup.

## Row-group count must cover the prompt in one y-block

`IQ2S_MMA_RH` (16-row halves per block) decides how many blocks tile the prompt rows, and every
y-block re-reads the full weight matrix. Interleaved, 87 tokens:

| RH | rows/block | y-blocks at M=87 | tok/s |
|---|---|---|---|
| 2 | 32 | 3 | 31.3 / 31.3 |
| 4 | 64 | 2 | 31.4 |
| **6** | **96** | **1** | **32.2 / 32.1** |
| 8 | 128 | 1 | 31.2 |

The gain is small (~3 %) because the re-read mostly hits L2, but it is free and reproducible. Sweep it
against the prompt length that matters — at a shorter prompt the split never happens and every value
measures the same.

## Moving the whole attention block to the device

The block that exists for decode already did projections, head norms, V norm, RoPE, KV append and
attention on device pointers. Prefill had no equivalent, so per layer it downloaded `q` (2.8 MB),
re-uploaded q/k/v for attention (5.6 MB) and uploaded the attention output (2.8 MB) — 11 MB of PCIe for
a block doing ~5 MB of arithmetic — and ran the head norms and RoPE on the CPU.

Measured when the chain moved together: **87 tokens 27.8 -> 31.0 tok/s, 1717 tokens 68.4 -> 61.4 s**,
token-identical on 7 of 7 prompts.

What it needs:

- an M-row RoPE with per-row positions (grid dimension 0 = row, `pos = positions[blockIdx.x]`, same
  construction as the single-row kernel including the `freqs[j] > 1e20` skip);
- an M-row KV append that writes each row at its absolute position;
- a device KV slab sized for the prompt, which means **positions must start at 0** — return non-zero
  for anything else and let the caller keep its host path;
- the same per-layer device upload discipline for the norm vectors and rope frequencies the decode
  bridge already uses;
- a skip for `share_kv` / `kv_eq` layers, which have no V projection.

Returning a null/updated `x` in place needs a separate output pointer: making the `const float *x`
input double as the copy destination fails to compile, and passing the same buffer for both is the
caller's business.
