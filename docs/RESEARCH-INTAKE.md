
## TALA -- Token-Anchored Latent Attention (arXiv 2611.39694, 29 Nov 2026) -- 2026-12-02

Zheng et al., Shanghai AI Lab + Fudan. Looped Transformers reuse one set of layers but still pay a KV cache that grows
with recursion depth, because every recursion stores its own K/V. TALA splits the cache: a **base latent** derived from
each token's *initial* representation, shared across every physical layer and every recursion, plus a **compact stage
latent** carrying only what the current layer/round adds; each layer decodes base+stage into K/V and sums them before
attention. Reported at ~450M params, 4 recursions, 20B tokens: **~12x KV compression, 28.4% fewer training FLOPs, NLL
2.538 -> 2.511, RULER-NIAH 73.81% -> 80.74%**, and it transfers to plain Transformers. Code: github.com/ddshif/TALA
(Apache-2.0, model+training+eval; **no released checkpoints or logs**, so reproducing means training it yourself).

Assessment for this engine -- two separate verdicts, because the paper does two different things:

1. **As an inference-time trick on an existing checkpoint: not applicable.** The sharing policy is learned during
   pretraining ("by learning memory-sharing policies during pretraining"). There is no post-hoc projection that gives an
   Inkling-2-Mini checkpoint TALA's behaviour; grafting one would be a lossy approximation with no error bound, i.e.
   exactly the kind of thing this ledger refuses to call a win without an oracle.
2. **The observation that matters here is already in the architecture.** Inkling-2-Mini runs attention only at
   attention-residual block boundaries -- `n_attn = (cfg->attn_res_block > 0 && il % cfg->attn_res_block == 0)` in
   src/wubu_inkling2_fullseq.c:88, with `attn_res.block_size 6` from the GGUF -- so 24 physical layers produce **4
   attention layers' worth of KV**, not 24. That is a 6x structural saving of the same kind TALA buys by learning, and it
   is why the 300k KV figures (q8 5,116.5 MB, TQ6 3,630 MB) are as small as they are. Any KV-tier work here is therefore
   amortised 6x less than a naive parameter count suggests: the lever left is bytes per token (q8 -> TQ6 -> TQ4), not
   cache structure.

For WuBu's own training pipeline (the wubuwizard brain), TALA is a **pretraining-time** design worth stealing: base+stage
latents, ~12x KV at equal quality, 28.4% fewer FLOPs, and 1.92x training compute efficiency at matched NLL. That is a
model-architecture decision for a future checkpoint, not a change to this engine.
# Research intake: what a paper has to change in THIS tree

One entry per link, dated. Each says what the paper claims, what is checkable here, and what was actually measured. An
entry that ends with no measurement is a bookmark, not intake — say so in the entry rather than leaving it ambiguous.

## 2026-12-02 — Looped-model self-speculation (LoopSpec / WaveFront / LoopCache / Closing the Loop)

Link: https://x.com/yasakani_dev/status/2127974082738352210 (summary of arXiv 2610.00673v2).

Claims worth acting on: a looped model drafts from its own early recurrence and verifies with the full model, so
speculation needs no second model; *Closing the Loop* reports 3.1 of 4 draft tokens accepted and 1.65x at batch 1
against the same model with no speculation; *WaveFront* reports task-level acceptance 0.78-0.97; *LoopCache* says the
only real cost is one KV per loop and lifts acceptance from 0.88 to 0.98 by sharing it across loops except in a few
loop-sensitive shallow layers.

Checkable here, and the reason this matters: **this engine is a looped transformer.** `inkling2.num_loops` repeats a
12-layer core (`wubu_inkling2_meta.c:118-149`), `IN2_SINGLE_PASS=*** gives pass 1, and the verification plumbing
(`in2_state_save/restore/rewind`, `wubu_inkling2_fwd.c:951-972`) already exists for a draft/verify loop. So the
drafter these papers describe is a flag away from being measurable.

Measured with `tools/acceptor.sh` (pass 1 vs full, teacher-forced, 17 positions of a repeating prompt):

    ACCEPT 13/17 = 0.765   runs=5 mean_run=2.60 longest=4

Which is in the papers' band (0.78-0.97 task-level, 0.92 overall) and better than their dense baseline, so the
architecture transfers. **But acceptance is not a speedup on this engine**, and the arithmetic is unforgiving:

    speedup = (1 + sum_{i=1..k} p^i) / (k * draft/token + (k+1) * verify/token)

with `p = 0.765`, `draft/token = 1/n_loops = 1/3` for pass 1, and `verify/token = 1/1.36` from the batch table in
`docs/INKLING2-BANDWIDTH-LEDGER.md` (B=4 measures 1.36x, B=16 1.57x — verification is NOT bandwidth-free here; the
engine runs at 10.5 GB/s against a 64 GB/s wall because it is unpack-bound):

    k=1  1.77 / (0.33 + 1.47) = 0.98x
    k=2  2.35 / (0.67 + 2.21) = 0.82x
    k=4  3.14 / (1.33 + 3.68) = 0.63x

So pass-1 drafting is a LOSS at every chain length on this box. The same formula says what would win: with a drafter
that costs ~0 (n-gram / prompt-lookup) k=1 gives 1.77/1.47 = 1.20x, and with a drafter at 1/6 of a token it gives
1.77/(0.17+1.47) = 1.08x. **The next measurement is therefore the verifier's own cost curve** (one forward over
k = 2..8 positions, same weights), because that single number decides whether any drafter can pay — and it is the one
figure the batch table only implies.

## 2026-12-02 — AsmEvo: assembly-level optimisation with the binary as the oracle

Link: https://x.com/bebuu_ai/status/2127791017885876411 -> arXiv 2608.20711 (AMD, agentic, AMDGCN).

Claims: given only a compiled AMDGPU code object, recover reassemblable assembly, let an agent propose instruction-level
edits, rebuild an ABI-preserving object, and accept a candidate only after differential verification against the
ORIGINAL binary under identical launches. 29/30 KernelBench kernels improved, 1.35x geometric mean, 3.88x maximum.

The transferable half is the discipline, not the ISA: profile-guided hot windows, and nothing enters the lineage
unless it is verified against the original before it is timed. That is the same rule this engine already lives by (the
15/15 gate), so the adoptable part is "read what the compiler actually emitted before proposing a rewrite".

Done here: disassembled the two kernels that were just hand-vectorised, to confirm the emitted code is the code
intended — `kvq8_dequantize_row` contains `vpmovsxbd`/`vcvtdq2ps`/`vmulps`/`vmovups` (the AVX2 path is real and
inlined), and `in2_kv_half_dec`/`_enc` show ~20 `vcvtph2ps`/`vcvtps2ph` plus `vpextrw`/`vmovss` pairs, i.e. the
8-wide loops exist and the scalar tails were unrolled alongside them (tail-only cost at dim 1024, which the engine's
own f16 arm confirms: 77.50 s against f32's 77.05 on a 1088-token prefill).

What does NOT transfer: the 3.88x. This engine's remaining hot window is the 2-4 bpw expert row kernel, already
measured at the AVX2 unpack ceiling (~12.4 GMAC/s per core against a 64 GB/s streaming wall), so an ISA rewrite has no
headroom there; the headroom is fewer bytes or a different engine. Where an assembly-level optimiser with differential
verification genuinely belongs in this tree is **wubunos** (own codegen) and **WEMU** (the x86-64 JIT) — both emit
instruction streams for which the guest binary is the oracle.

## 2026-12-02 — Strata v0.2.24: the reference numbers for OUR model, and an FP8 KV precedent

Links: https://x.com/uctive/status/2128033992309985498 (release summary), https://x.com/populartourist/status/2127749723113025680
(DeepSeek V4.1 Flash IQ1_M on a 5090: 27-45 tok/s decode, 2100 tok/s prefill, 1M context, 70 GiB RAM peak + SSD offload).

The number that matters is this one: **RTX 5070, 4K-token document, Inkling 2 Mini: decode 37.5 -> 46.3 tok/s, identical
answers across prompts.** That is *this* model on a card one tier above this box, i.e. the target this engine is being
measured against whether or not anyone says so. Second: **FP8 KV cache is now ON BY DEFAULT on NVIDIA in Strata**, for a
2x KV reduction — and llama.cpp-family FP8 KV is E4M3 (3 mantissa bits), which is *coarser* than the q8_0 tier that now
passes this repo's 15/15 gate. Those two facts together settle an argument this tree has been having with itself: an
8-bit KV cache is the industry default, not a compromise, and this repo's version of it is oracle-green while Strata's
is coarser.

Also concrete from the same release, for later: Radeon R9700 prefill 2,234 -> 3,773 tok/s with identical answers
(a prompt-processing restructure, not a kernel rewrite), and improved long-prompt handling on cards with limited free
VRAM — the partial-offload problem this box has at 8 GB against an 8.5 GB model.

What this changes here: our own decode at 1K context is ~4 tok/s and every optimisation is currently argued in
`ms/token` at 1088 tokens, while the comparison the world uses is tok/s on a 4K document. Measured our own 4K number so
the gap is a quantity rather than an impression (see the ledger entry of the same date), then the placement sweep in
`references/reference-engine-benchmarking.md` (`n-cpu-moe`, few expert layers on CPU) is the lever with 4-5x in it —
Strata is not out-kernelling us by 10x, it is running the model on the GPU with an 8-bit KV cache, which is exactly what
the tiers above now allow.

The V4.1 Flash post is a different model (and a 5090 with 70 GiB), so treat its 27-45 tok/s as context, not a target:
the like-for-like row is the 5070 / Inkling 2 Mini / 4K one.

## 2026-12-02 — TALA (Token-Anchored Latent Attention): the KV-per-loop bottleneck, named

Link: https://x.com/nft_chen/status/2128047559910605227 (Shanghai AI Lab + SJTU, circulated 2026-12-02). Names GLM-5.4
and **Inkling 2 Mini** explicitly, because looped transformers make parameter sharing free and depth arbitrary while the
KV cache explodes linearly in the number of loops.

Claims: early-loop KV is largely reusable by later loops and middle-loop state is still useful, so split it into a
globally shared Base plus a low-dimensional per-layer, per-loop Stage; the counterintuitive part is that the WIDER the
Base sharing the better, with the Base built straight from token embeddings that have had no context modelling. Reported:
~12x KV compression against a plain looped transformer, 28.4% fewer training FLOPs, lower loss, 1.92x compute
efficiency at matched NLL, 92 IsoFLOPs runs with no crossing, and 36x-compressed TALA beating 6x-compressed LT-MLA.
Also helps ordinary (non-looped) transformers against GQA/MLA/CLA/CLLA/YOCO-SWA.

Why this is the most directly actionable paper of the batch here: **this engine's KV is per visit**, i.e. 72 full KV
sets at n_loops=3, and that is precisely the number that decides the 1M-context figure in the bandwidth ledger
(66,048 MB f32). It also explains WHY `IN2_KV_Q8=1` and the f16 tier were worth doing -- they buy 4x and 2x on a quantity
that a shared KV would buy up to 72x on, but only if the loops' keys really are interchangeable.

TALA is a training-time architecture and cannot be retrofitted into an existing GGUF, so what is testable here is the
claim underneath it: added `IN2_KV_XVISIT=1`, which redirects every store and every read to visit 0 and then runs the
same 15/15 oracle. Pass -> the cache is provably shareable on that prompt and physically storing one copy is a memory
win with no fidelity argument left. Fail -> the residual is exactly what a per-layer Stage has to absorb, and the logits
say how much. Result recorded in the ledger; LoopCache's stronger form (shared across loops except a few loop-sensitive
shallow layers) is the next refinement if the flat share does not hold.

## 2026-12-02 - How engines that are not bloated allocate memory (llama.cpp + mallopt(3))

Prompted by the measurement, not by taste: this engine reserved 270 MB of address space per prefill token and died at
824 GB while touching 2.6 GB. Sources read:

* **mallopt(3)** (manpages.debian.org/testing/manpages-dev/mallopt.3.en.html): glibc "uses a dynamic mmap threshold by
  default. The initial value of the threshold is 128*1024, but when blocks larger than the current threshold and <=
  DEFAULT_MMAP_THRESHOLD_MAX are freed, the threshold is adjusted upward to the size of the freed block", and "the
  threshold for trimming the heap is also dynamically adjusted to be twice the dynamic mmap threshold". M_ARENA_MAX caps
  arenas and the default grows with core count, each retaining what it was given.
* **llama.cpp** (stanleyjacob.dev/oss/llama-cpp; ggml-alloc.c/ggml-alloc.h): tensors are created inside a `ggml_context`,
  "a bump-allocated arena, so building a graph performs no per-node malloc", and `ggml_gallocr` walks the graph, tracks
  each intermediate's last consumer and "assigns offsets in a shared buffer so that dead tensors' memory is immediately
  reused ... This is why llama.cpp can state its compute buffer size up front at load time, and why that buffer is
  megabytes when the naive sum of intermediates would be gigabytes." A measured decode is "zero heap allocations of
  weights" per token.
* **Arena pattern** (bytesbeneath.com/p/the-arena-custom-memory-allocators; zigllm's memory-management chapter): allocate
  activations from an arena and `reset` it per token -- "a 32-layer model eliminates thousands of free() calls per
  token", and free-all is two assignments.

Combined verdict on what was being done wrong: this engine mallocs multi-megabyte scratch per row/expert/visit inside the
forward pass across 24 OpenMP threads, and relies on glibc to give the address space back. glibc's documented behaviour
is that it will not, once the dynamic threshold has walked up to the size of those blocks -- and the arenas multiply the
retention by thread count. The engines that do not have this problem never ask the allocator per op: they bump-allocate
into one buffer that is reserved once and reused forever.

The fix landed with this entry (`src/wubu_inkling2_mem.c`, `include/wubu_inkling2_mem.h`): pin M_MMAP_THRESHOLD and
M_TRIM_THRESHOLD at 128 KiB and bound M_ARENA_MAX, called from `in2_forward_at`/`in2_forward_seq` before anything large is
allocated, plus a per-thread bump arena (`in2_pool_alloc`/`in2_pool_reset`) for the per-forward scratch so the hot path
does not depend on allocator behaviour at all. `WUBU_POOL_OFF=1` keeps the old behaviour for A/B, because a fix without a
control is a claim.

## 2026-12-02 - Two claims about where the time and memory go, from engines that ship

* **tobi/dgx-station-autoresearch** (github.com/tobi/dgx-station-autoresearch, via
  https://x.com/tobi/status/2127894467030253948): a from-scratch Rust + SM103 CUDA engine for DeepSeek-V4.1-Flash on a DGX
  Station GB300, written by agents in 173 commits over five days for ~$500 of tokens, reported at ~50% faster than
  expert-tuned vLLM, 50x faster startup, 500 tok/s output, prefill 9,372 tok/s at a 15k prompt. What matters for this
  tree is not the number: its first crate is `ds-arena` -- "allocation arenas and reusable buffers" -- i.e. an
  agent-written engine from scratch put the arena at the front of the design, which is exactly the conclusion the
  770 MB leak above forced on us from the other direction.
* **Yuvraj Bhadoria** (https://x.com/yuvrajinfer/status/2127807498568777894): on an H100 a decode step issues 200-400+
  kernel launches, many for microsecond RMSNorm/RoPE/residual/KV-store kernels, and the launch/retirement overhead now
  exceeds the work inside them; CUDA graphs and persistent megakernels buy 1.3-1.8x at batch 1, and the leverage moves
  from "optimise the hottest GEMM" to "reduce host-device crossings". Applies here as a measurement instruction: count
  launches per token before optimising a kernel. This engine already found one instance of the effect
  (`in2_moe_gpu_group` exists because per-expert launches measured 27% slower than one group launch), so the useful
  next step on the GPU lane is a launch census, not another GEMV micro-optimisation.

## 2026-12-02 - Phrase-Based Attentions (1810.03444, ICLR19 reject): the span-level ancestor

Link: https://x.com/xuanphinguyen/status/2128044673726038287 -> arXiv 1810.03444, "Phrase-Based Attentions" (Nguyen &
Joty, Sep 2018, submitted to the same ICLR as the Universal Transformer it is a sibling of).

Claims: attention over n-grams as entities rather than tokens, motivated by phrase-based SMT's phrasal alignments;
+1.3 BLEU en-de and +0.5 de-en on WMT'14 with WMT'16 training.

Why it is in the ledger: it places the batch of 2026 KV work (TALA, LoopCache, Closing the Loop) in a lineage. The
Universal Transformer is the ancestor of this engine's repeated 12-layer core; today's loop papers are its descendants
fighting the per-loop KV cost; this is the same era's other idea, that the *unit* of attention can be a span instead of a
token. That is precisely what a span-level KV cache is -- fewer, larger keys for the same text -- and it is the one
compression axis this tree has not touched, because every tier here (f32/q8/f16/tq) compresses a token's row and none of
them merges rows.

Does not transfer as-is: the phrase encoder is learned, so it cannot be retrofitted into a fixed GGUF. The
training-free relatives (token merging / span-averaged KV / H2O-style eviction) are the testable form, and the honest
order is: fix what the leak and tiers bought first (measured, above), then measure span-averaged KV against the same 15/15
gate before claiming anything. Recorded as a direction, not a plan.

## 2026-12-02 - BasinKV: KV tiering as a benchmark, and what it does not say about this box

Link: https://x.com/swarogan/status/2128128281228583139 ("VRAM is no longer a limitation for local AI"). Claims for a
project called BasinKV, no weights changed, no retraining, llama.cpp/SGLang/vLLM front-ends: 256K context for
Qwen3.6-35B-A3B on a 24 GB L4 at 67 tok/s where llama.cpp OOMs at 64K; A100 95 -> 141 tok/s at 256K; 128K on an A100
54 -> 124; Gemma 4 E4B 128K 31 -> 61.

What it is: the cache is tiered -- resident fragments on the card, the rest in RAM or NVMe, fetched as a step needs them.
That is the same conclusion this engine reached from the memory side (f32 63 GB at 1M -> q8 16.7 -> TQ6 11.9, all in
RAM, no OOM at either target), reached from the opposite direction: they started with a card that cannot hold the cache,
we started with a cache that was leaking 270 MB of address space per token.

Two differences keep this from being a lever HERE, and both are worth stating because the numbers are tempting:
  * The tier they add is card -> RAM. This box has no card in the decode path; the cache already lives in RAM, so there
    is no cheaper tier below it except NVMe, and the decode wall measured at 4K is DRAM bandwidth (48-54 GB/s of an
    83.2 GB/s peak). Spilling to NVMe would make the wall worse, not better.
  * "Only the fragments needed" works when attention is sparse or windowed. This model already exploits the one
    structure it has (8 full visits + 64 sliding visits of 1024), which is why 1M costs 11.9 GB rather than 68. The eight
    full visits still read every position on every token, so there is nothing to page out of that read.

What it IS good for: a public yardstick for long-context decode per gigabyte of cache, and a reminder that the next real
win on this engine is not a smaller cache but a cheaper per-token pass over it -- and, for any future GPU lane, the
tiering design is already written down here.

## NVFP4 tensor cores on Blackwell: the exact cuBLASLt contract (intake 2026-12-02)

Source: `cfregly/ai-performance-engineering`, `code/ch09/optimized_cublaslt_gemm_fp4.cu` at `0e80e057`, whose header states the
recipe was "validated, cuBLASLt 13.4 on sm_103", plus NVIDIA's cuBLAS 13.1 documentation (FP4 support in cuBLASLt).

Why this matters here: this box has **CUDA 13.5 + cuBLAS 13.10**, the GPU is **cc=12.0 (Blackwell)**, and ty40 of the Inkling-2
checkpoint is **already NVFP4 with per-16 UE4M3 block scales** -- the exact format the tensor cores consume, with no conversion
needed. The scalar kernel measures 55.3 G weights/s; Blackwell FP4 tensor cores are specified at 3-5x FP16 throughput.

The contract, which is where naive attempts fail:

1. **TN layout only.** `transa = CUBLAS_OP_T`, `transb = CUBLAS_OP_N`, both operands K-major, **FP16 output**. An N/N layout
   returns `CUBLAS_STATUS_NOT_SUPPORTED` -- and that return is what makes people conclude "FP4 is unavailable on this box".
   It is a layout bug, not a driver gap.
2. **Block scales must be in the CUTLASS/Colfax SF swizzle**: VEC16_UE4M3, laid out as 512-byte tiles of 128 rows x 4 SF-K, not
   the packed per-tensor order the GGUF stores. Repacking the file's scales into that swizzle is the real work; the GEMM call
   itself is short.
3. **Requires CUDA 12.9+ and sm_100+**, so it is unreachable from the `compute_80` JIT path the library used until now (see the
   bandwidth ledger: native sm_120 now builds and links `libcudart.so.13`).
4. One strided-batched TN matmul can process many expert matrices at once, which maps onto the MoE layer as a single submission.

Open question to settle before trusting it: FP4 requires **both** operands in E2M1, so activations get 4-bit quantised as well.
The engine's `oracle_gate.sh` (15/15 identical tokens) is the judge of whether that is acceptable -- the same gate that already
rejected `IN2_NT_KERNELS` and the per-op GPU lanes.
