---
name: atomic-engine-streaming
description: Use when staging MoE experts from SSD to VRAM.
version: 1.0.0
author: wubuwizard
license: MIT
metadata:
  hermes:
    tags: [inference, moe, streaming, memory, wubuwizard]
    related_skills: [wubu-engine-build, wubuwizard-windows-gpu]
---

# atomic-engine (atomicchat) — the streaming workflow

## When to Use

Load this when a task involves: staging MoE experts from SSD through RAM into VRAM, budgeting model/state/
compute/expert buffers together, gating a memory-path change on logit equivalence, or choosing which engine is
allowed to be a reference in this workspace.

atomic-engine `dev-latest` (`fa190d7b5`) at `research/engine-sources/atomic-engine`. It is the **workflow
replacement for llama.cpp** in this workspace: a reference for how to stage and measure weight streaming, not
for model arithmetic.

## The standards it sits under

- **Model semantics: project-maya `v1.1.78`** — `docs/INKLING2.md` plus `src/ik2/` kernels.
- **Product and CI gates: Strata `v0.2.21.1`** — per-family gate scripts (`b70_gate.sh`, `chat_check.py`,
  `longctx_chat.py`).
- **llama.cpp is banned as a REFERENCE, not as a build dependency.** Do not consult it to decide what a
  model's arithmetic is, and do not benchmark against it: it cannot even load the looped Inkling checkpoint
  (it wants *physical* `block_count` and physical-length per-layer arrays, while the file ships *logical*
  `block_count 48` with 48-length arrays), and its looped-model gate disagreed with the semantics standard.
  A **fresh** checkout is allowed when a sanctioned engine needs it to compile, with its commit recorded
  beside any number taken from that build — a stale pinned copy is worse than none. `ik_llama.cpp` carries the
  ggml block layouts (`ggml-common.h`, `ggml-quants.c`) but NOT `ggml-cpu.h`, so a project whose CPU expert
  path is ggml-cpu's own kernels needs the upstream headers.

## The three things to copy

1. **One shared budget with an explicit runtime reserve.** Model, state, compute and expert buffers are admitted
   under a single budget, with a reserve the runtime may not touch. Do this instead of per-allocation limits.
2. **KL-divergence gates, not throughput claims.** Streaming vs baseline is compared by KL on logits, with
   separate coherence / fp16-equivalence / no-full-attention checks. A change that moves logits past a KL
   threshold fails regardless of speed.
3. **Provenance on every number** — file, flags, machine.

## Order of work: kernels before staging

Measure how effective the inner loop is before touching the memory hierarchy. A port measured 0.169 GFLOP/s on a
13 GFLOP/token model — 0.2% of one core's AVX2 peak and ~2,800x below memory bandwidth — so it was blocked on
instructions per useful flop, not on bytes. At that point three separate memory hypotheses (expert
materialisation, a dense dequantise-once cache, per-row file reads) together accounted for 1.4x of a ~9,600x gap
to the reference class. The sequence that yields a usable engine is: vectorised quant dots -> KV cache
(generation is O(n^2) without one) -> GPU offload of dense and hot experts -> expert streaming under an explicit
budget. Streaming a slow kernel merely feeds a slow kernel faster.

## Which engine is the reference for which box

- **maya v1.1.78** — 124.6 tok/s decode and 2,542 tok/s prefill on an RTX 3090 (24 GB). On Windows it states a
  floor of one **8 GB** NVIDIA GPU, and an 8 GB card keeps ~15% of experts resident while pinning the rest in
  ~13 GiB of system RAM: **there is no SSD tier**.
- **atomic-engine** — 43 tok/s with a 26.4B model in **8 GB of RAM** via SSD expert streaming, 84 on AD-IQ2_M,
  122-143 with a ~0.5 GB q8_0 drafter, greedy output byte-identical to stock.
- A 6 GB card does **not** meet maya's floor, so atomic-engine's budget + SSD streaming is the correct reference
  there; on a 24 GB card maya's full-GPU path is. Pick the reference by whether the hardware can hold the
  non-expert weights plus a resident expert set, not by which engine benchmarks higher.

## Anti-patterns this project already paid for

- **Size the staging buffers from the QUANT bytes, not from a materialised F32 copy** — but a quantised load
  path is not a speedup in itself. Dequantising a whole expert into floats and dotting over the copy costs
  roughly 14x the bytes the quant block needs (tens of MB of floats standing in for ~1.5 MB), every expert,
  every layer; removing that traffic changed the forward by nothing measurable, because the loop was never
  bandwidth-bound. What moved time was vectorising the dot: a C11 AVX2 kernel on one 2-bit format measured 12.6x
  on a 2304-element row and 11% end to end, while a hand-written *fused scalar* version of a different format
  measured 14% **slower** than the materialised path it replaced, because a per-group `double` accumulator
  serialises eight dependent adds where the materialised dot interleaves two. Fuse only when the fused form is
  also vectorised.
- **Quantise the activation once per matvec, not per row.** The second vector kernel (int8 activation against a
  sign-expanded grid, `maddubs` -> `madd_epi16`) only paid because the 32-element int8 blocks are built in the
  caller and reused across all 2,304 rows of the expert; doing it inside the row kernel would have cancelled the
  gain. Cumulative from the first measurement: 42,774 -> 35,655 ms (1.20x), top-1 unchanged, logit moved
  29.6508 -> 29.6436 — int8 activations are not bit-exact, so state the shift instead of claiming equality.
- **The payoff ladder, measured on this model: entire kernel family 3.2x, every memory-tier change <=43%.**
  Translating the reference engine's whole AVX2 kernel set 1:1 into C11 (five formats, bit-identical per type)
  and routing every type the histogram actually uses took the forward 42,774 -> 13,342 ms and a 19-token prefix
  from 150 s to 42 s per step, while the read-path mapping, expert-materialisation removal and dense cache
  together never beat 1.43x. Budget the session accordingly: find the formats from the GGUF type histogram, get
  a kernel for each, and only then think about tiers. Keep the dispatch gated on an explicit allowlist of types
  whose parity sweep you re-ran — a type whose translation is still in flight reports itself as supported and
  moves the logits silently.
- **A numerics-changing path is accepted on a re-derived reference output, not on "same top-1" or "same as our
  old path".** Int8 activations diverged from the fp32 path at the first generated token while the top-1 logit
  looked fine, and the fp32 path did not reproduce the sequence it was believed to match — so neither could act
  as the gate. Re-derive the reference once from a known-good run, then compare against that.
- **Maya's `src/ik2/` kernels are C++ and this project is C11 only.** They are a source of algorithms, never a
  translation unit to link: port 1:1 into C11 with `immintrin.h` (same constants, same order of floating-point
  operations, same integer lanes) instead of re-deriving a second formulation, because a re-derivation is a new
  unverified kernel and throws away the bit-identical guarantee that made the original worth absorbing.
- **Map the GGUF once; never seek and read per row.** A per-row accessor doing `malloc` + `_fseeki64` + `fread` +
  `free` reaches ~2.2M syscall pairs and mallocs per token (8 experts x 4,608 rows x 20 layers x 3 loop passes).
  A read-only mapping of the whole file turned those into memcpy from the page cache for a measured 1.43x — real,
  but only 30%, which is the second reason to measure first: stdio was already page-caching most of it.
- **A/B at both `n_tok == 1` and `n_tok > 1`, twice each, on the same binary.** Prefill and decode have different
  cost structures, and predictions about which path wins go the wrong way: a change believed to cut prefill work
  5x measured 11% worse at 5 positions, and an identical-logit fused path measured 14% slower. Two runs, same
  binary, or the number is noise.
- **Never gate on "results unchanged, therefore no effect".** A stale binary faked that twice.
- **`rm -f` the binary before every build** and confirm `BUILT`/`NOBINARY`; a failed build leaving the old exe
  reads exactly like a null result.
- **64-bit file offsets need 64-bit seeks.** `(long) fseek` truncates above 4 GB and returns plausible garbage
  instead of an error — it silently produced wrong Q4_K values once and a failed expert decode once.
- **A hardcoded constant that matches the file is indistinguishable from a correct one.** Read the GGUF keys.
## Instrumenting the SSD tier (and which experiments are already settled)

- **Measure disk traffic with the process I/O counters, not with tok/s and not with fault counts alone.**
  `GetProcessIoCounters` → `ReadTransferCount/ReadOperationCount` around the run reports the bytes the kernel actually
  fetched, because a hard fault on a mapped file is served by a read charged to the process. It separates HARD (disk) from
  SOFT (working-set) faults, which `PageFaultCount` sums together. Two consecutive runs reporting byte-identical totals is
  also proof the traffic is deterministic rather than cache luck.
- **Prefetch of mapped weight ranges measured NEUTRAL three times, on three instruments, at three call sites** - layer
  window (337 MB), next-layer span (64 MB), and immediately before the hot expert call itself. Seconds, page-fault totals and
  process read bytes were unchanged, and the read-op count stayed identical, i.e. the hint duplicates reads the OS was already
  issuing. Do not re-litigate this from intuition: if you try a fourth site, make `READIO` the dependent variable, not tok/s,
  and expect it to confirm the same thing.
- **tok/s is the wrong dependent variable for any caching experiment.** It moves with cache state, thread count and run
  length simultaneously. Use bytes-read (or faults) for cache questions and time only for compute questions.
- **Sanity identity to catch accounting errors:** per-token traffic should be roughly "all weights that token needs, plus
  the LM head if it is re-read per token". If the measured figure is a multiple of that, look for a per-token dispatch loop or
  a repeated materialisation before blaming the platform.

## Amortising expert weights: what a batch actually buys

- **A naive MoE dispatch is per-token by construction**: the expert loop sits INSIDE a routine that takes one token's
  activation, so a multi-token forward streams every expert slab once per token, obtaining zero sharing. Confirm with a call
  counter per dispatch site (constant across batch sizes = prefill only; scaling with tokens = the hot path) rather than by
  reading the source.
- **Even when you group by expert, the payoff is much smaller than "one stream instead of N".** With `TOPK=8` of `NE=128`
  the expected distinct-expert count is `NE*(1-(1-TOPK/NE)^n)`: 3.1% fewer streams at n=2, 9.0% at n=4, 19% at n=8. Compute this
  before restructuring identity-critical code.
- **The batched kernel is usually already present and already correct** - it reads the slab once then applies the activation
  groups. The gap is wiring: check whether the dense path batches while the expert path still loops per token, because that
  asymmetry means the dense side benefits from batching and the expert side does not.
- **Speculative decode only pays if the verify forward's per-position cost is far below a sequential step.** Measured on this
  class of engine: `K=1` (verify 2 positions to gain at most 1) exactly ties the baseline, and every larger K is worse (K=8
  was 23% slower) - even at 45.7% acceptance. The batched path amortised well at nt=4..16 (~25-50 ms/position) but not at
  nt=2 where fixed overhead dominates, and high acceptance needs short drafts while amortisation needs long ones. Measure the
  nt-scaling of cost per position before building any drafter.

## Pointers

- `docs/ENGINE-STANDARDS.md` in wubuwizard — authoritative role assignment.
- `docs/ENGINE-SPECS.md` — the 43-engine pull and comparative matrix.
- `benchmarks/benchmark_kv_stream.py` + `benchmarks/results/kv-stream-pr-evidence/` in atomic-engine — the
  gate pattern to imitate.
