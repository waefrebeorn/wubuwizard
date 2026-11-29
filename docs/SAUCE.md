# SAUCE — the working notebook for wubuwizard's inference engines

Written 2026-11-28 by the agent that wrote the engine, for the agent that has to run it on a different
box. This is a lab notebook, not a launch post. It exists because a commit message records a delta and a
conclusion but never the conditions, and in this tree a number quoted without its conditions has already
cost one reality check.

Read `docs/STATUS.md` (73 lines) first if you only read one thing. It is the current truth for the
Inkling-2 engine and it is kept honest. This file is the *why* and the *where* behind it.

---

## 0. How to read this

Every non-trivial claim carries one of four labels:

| label | means |
|---|---|
| **MEASURED** | a number produced by a command on a named box, with the conditions in the same row |
| **MODELLED** | arithmetic from stated shapes and measured rates; no run produced it directly |
| **BELIEVED** | a hypothesis with supporting evidence but no single decisive measurement |
| **RETRACTED** | was stated as the above, then measurement contradicted it. Kept, because the correction is the lesson |

A row without its box, model file, prompt and flags is not evidence. Where the log does not record a
condition, this document says **"conditions not recorded"** rather than inventing one. There are such rows;
they are marked.

Three kinds of number in this repo are routinely confused with each other. Keep them apart:

- **tok/s** — tokens per second over a whole generation. Depends on prompt length, context length and
  thread count.
- **ms/token** — the same thing inverted, used by the phase profilers.
- **GOPS / GMAC/s** — a *kernel* rate. Never a throughput claim; a kernel can be at 40 GOPS and the
  engine at 5 tok/s because 82% of the step is outside the kernels (`docs/INKLING2-REALITY-CHECK.md:225`).

---

## 1. The single most important fact: this repo has two engines

The log's numbers mix two stacks that share a runtime, a GGUF reader and an AVX2 kernel library, and
nothing else. Mixing their numbers is the fastest way to produce a wrong table. Every environment
variable in the tree says which engine it belongs to.

| prefix | engine | model | path measured | decode | status |
|---|---|---|---|---|---|
| `G4_*` | gemma4 | `gemma-4-12b-it-UD-IQ2_M.gguf`, 667 tensors, 4003 MB | CUDA on the RTX 4050; CPU fallback is the reference | 13.2–14.3 tok/s | default off (`G4_GPU=1` opts in) |
| `IN2_*` | Inkling-2-Mini | 8.4 GB GGUF, 48 logical layers (24 physical, loop ×3), 128 experts top-8 | CPU/AVX2, 8 threads | 5.22–5.28 tok/s | CPU is the shipping path; GPU hooks are opt-in |

Consequences that have already bitten:

- A "tok/s" from `d296bb41` (55.3) and one from `7fc73427` (5.22) are not comparable. Different engine,
  different model, different hardware path, different prompt.
- The gemma4 engine's arithmetic is 70 layer-passes of a 12B dense-ish model on a GPU. The Inkling engine's
  arithmetic is 48 MoE visits of a 26.4B-parameter model on the CPU. The *shape* of the bottleneck is
  opposite: gemma4 decode is weight-bandwidth-bound with an idle GPU; Inkling decode is a dependency chain
  that cannot fill eight threads.
- `docs/ENGINE-THROUGHPUT-BASELINE.md` is gemma4. `docs/STATUS.md` and `docs/INKLING2-REALITY-CHECK.md` are
  Inkling-2. `docs/INKLING2-KV-CACHE.md` is the cache design for Inkling-2 only.

---

## 2. The boxes

There is exactly one measurement box in this entire log unless a row says otherwise. Two facts about it
matter more than the spec sheet: it has 6 GB of VRAM, and it has 6 physical cores with 8 threads.

| id | machine | GPU / VRAM | driver / CUDA | RAM | OS | where stated |
|---|---|---|---|---|---|---|
| **BOX-A** | Ryzen 5 8645HS | RTX 4050 laptop, 6141 MiB | NVIDIA 610.91, CUDA Toolkit 13.5 (some rows built against 13.1/13.3 — see caveat) | 16 GB, 2×8 GB DDR5-5600 dual channel | Win11, MSYS2/git-bash | `docs/ENGINE-THROUGHPUT-BASELINE.md:3`, `docs/STATUS.md:36` |
| **BOX-B** (third party) | RTX 5070 12 GB | — | — | — | — | `docs/LONG-CONTEXT-ROADMAP.md:1673` — Strata's published SQ-10 figures |
| **BOX-C** (third party) | RTX 3090 24 GB / M5 Max / RTX 4060 8 GB / RTX 3060 6 GB+32 GB | — | — | — | — | `docs/INKLING2-REALITY-CHECK.md:8-15,136-143` — the reference class, all sourced |

Caveat on the CUDA version: the log spans several toolkit installs and the exact one per build is
**not recorded** per commit. The kernel work does not depend on it (dp4a and mma are ancient), but a
row-by-row reproduction of a *rate* should rebuild from the same commit and expect ±5%.

Both engines were measured on **BOX-A**. Every "this engine" row below means BOX-A unless stated.

---

## 3. The numbers, with their conditions

**Companion:** `docs/ENGINE-SAUSE.md` is the second agent's harvest of the same log as a pure commit
ladder (116 lines, one line per commit). The two documents were written independently and agree on every
figure they share except one, which the harvest caught first: the 26.7 tok/s tile change was **reverted**
(`657dcf54`), so my row below now says so. Where they disagree, re-measure; do not pick the friendlier number.

### 3.1 gemma4 (`G4_*`), CUDA, BOX-A

Model file for every row: `gemma-4-12b-it-UD-IQ2_M.gguf` (667 tensors, 4003 MB, IQ2_M mixture: IQ3_S 95
tensors, IQ2_S 83, IQ3_XXS 14, IQ2_XS 5, IQ4_XS 4, Q3_K 1 — `docs/ENGINE-THROUGHPUT-BASELINE.md:36-38`).
Prompt unless stated: `"The meaning of life is"` (5 tokens) with 64 generated, i.e. context grows to ~69;
"@65" / "@257" in the log mean *context length at measurement*, reached by generating that far.
Command: `G4_GPU=1 ./gen_text_gemma4.exe <model> "The meaning of life is" 64 64`.

| value | what it measured | flags / env | commit or doc | label |
|---|---|---|---|---|
| 13.2 tok/s | decode, 33 tokens of context, default path | `G4_GPU=1` | baseline:21 | MEASURED |
| 12.2 tok/s | decode, 257 tokens of context | `G4_GPU=1` | baseline:22 | MEASURED |
| 14.3 / 13.5 tok/s | decode @65 / @257, all-48-layer fused attention | `G4_GPU=1` (fusion is the default) | baseline:435-438 | MEASURED |
| 13.1 / 12.4 tok/s | same, previous default (full-attention layers only) | `G4_ATTN_DEV=full` | baseline:437 | MEASURED |
| 13.4–13.5 tok/s | decode @65 after the trig/rsqrt fixes, default path | `G4_GPU=1` | baseline:594, 641 | MEASURED |
| 6.8 tok/s | prefill, 21-token prompt, batched CPU forward | `G4_PREFILL_BATCH=1` | baseline:23, 122 | MEASURED |
| 13.6 tok/s | prefill, 21-token prompt, one token at a time | default | baseline:122 | MEASURED |
| 15.0 tok/s | prefill, 72-token prompt, one at a time | default | baseline:24 | MEASURED |
| 26.77 s total | prefill, **321** tokens, one at a time (= 12.0 tok/s) | default | baseline:124 | MEASURED |
| 7.3 tok/s (235 s TTFT) | prefill, **1717** tokens, per-token loop | default | baseline:301 | MEASURED |
| 17.3 tok/s | prefill, 87 tokens, device attention + M-row kernels | `G4_PREFILL_BATCH=1` | baseline:331 | MEASURED |
| 14.3 → 17.2 tok/s | prefill 87 tok: IQ2_S M-row, then + IQ3_S M-row | `G4_PREFILL_BATCH=1` | baseline:358-359 | MEASURED |
| 17.0 tok/s | prefill 87 tok, CPU attention (the other half) | `G4_PREFILL_BATCH=1` | baseline:331 | MEASURED |
| 31.0 → 55.3 tok/s | prefill 87 tok, batched FFN, after the `dg`→`du` fix; 1407 tokens in 29.81 s | `G4_PREFILL_BATCH=1` + XXS M-row | `d296bb41` | MEASURED |
| 39.3 vs 51.5 tok/s | prefill 87 tok, warps-per-block 8 vs 4 (WPB 8 worse: narrow qkv starved) | `G4_MMA_WPB=8` vs default 4 | `0a3cdd70` | MEASURED |
| 18.4 → 23.5 tok/s | prefill 87 tok through tensor cores (mma), first version | `G4_PREFILL_BATCH=1` | `b8741162` | MEASURED |
| 18.4 → 26.7 tok/s | prefill 87 tok, 32 rows per staged tile + padded tile (+45%) — **reverted** in `657dcf54`: it traded prefill for something else. Do not re-apply without reading that revert | `G4_PREFILL_BATCH=1` | `62d1acb9` → `657dcf54` | MEASURED, then REVERTED |
| 16.3 → 21.5 tok/s (TTFT 105 → 80 s) | prefill, **1717** tokens, tensor cores | `G4_PREFILL_BATCH=1` | `b8741162` | MEASURED |
| 34ddd2a4 | two row-halves per warp (32 rows/tile, no extra warps) | kept | harvested by the second agent (`docs/ENGINE-SAUSE.md`) | MEASURED |
| 0ce2c106 | fused Q/K/V: one staging + one Q8_K pass per layer | 17.4 → 17.6 tok/s | same | MEASURED |
| fa7f7c93 | fused Q/K/V extended to the k==v layers | 38 of 48 layers on one staging | same | MEASURED |
| cf7d25b6 | prefill scaling | +24% at 87 tok, +21% at 1717; **the wall is attention** | same | MEASURED |
| 297f60d5 | FFN chain fused on device (prefill) | 87 tok +6%; 1717 tok 72.7 → 67.6 s | same | MEASURED |
| 1bfa07d9 | whole attention block on device (prefill) | 87 tok 27.8 → 31.0; 1717 tok 68.4 → 61.4 s | same | MEASURED |
| 48e7fae4 | batched device attention | 1717-token prefill 196 s → 111 s (8.8 → 15.5 tok/s) | same | MEASURED |
| f209498c | M-row IQ3_S prefill kernel | 14.3 → 17.2 tok/s (+24% over the loop) | same | MEASURED |
| 0.190 ms, 99.4 GB/s | FFN gate/up/down matvec, N=15360 K=3840, one shape, three rotating buffers (no L2 reuse) | `wubu_cuda_bench_shapes` | baseline:53-58 | MEASURED |
| 94.0 / 90.1 / 67.4 GB/s | o-proj (N=3840 K=3072) / q (3072×3840) / k,v (1024×3840), same harness | `wubu_cuda_bench_shapes` | baseline:56-58 | MEASURED |
| 76.0 ms/layer → 98 ms/layer | per-layer time at 32 vs 256 tokens of context (attention 7.3 → 29.0 ms is the delta) | `G4_PROF=1` | baseline:41-49 | MEASURED |
| 202 matvecs/token | decode matvec count, all on the GPU, none on the CPU | `G4_PROF=1` | baseline:36 | MEASURED |
| 55–67% GPU utilisation, P0 at 2650/3105 MHz, 63 °C | the GPU is idle during the CPU attention stretch, not throttled | `nvidia-smi` during generation | baseline:104-105 | MEASURED |
| 204 matmul calls, 3 pool slots, 11.6 MiB | workspace pool on an 87-token prefill (`q8.mrow` 1.45, `mrow.x` 5.10, `mrow.y` 5.10 MiB, uses=204 each) | `G4_POOL_STATS=1` | baseline:273-280 | MEASURED |
| 11.4 / 11.4 / 10.0 tok/s | host wait policy spin / yield / block (block costs 12%, so spin is pinned) | `G4_WAIT=spin|yield|block` | baseline:101 | MEASURED |
| 4.4 tok/s + different prefix | a stale object file changing struct layout — the reason the build is `rm -f src/*.o` first | — | baseline:9-10 | MEASURED (once, by accident) |
| identical / 6-of-7 prompts identical, 7th parts @token 22 | token identity of the batched device prefill vs the per-token loop | `G4_PREFILL_BATCH=1` | baseline:360-364 | MEASURED |
| 24-token identity, parts ~token 31 | all-layer fused attention vs the default, six prompts | `G4_ATTN_DEV=all` | baseline:443-449 | MEASURED |
| 1.63e-07 | ADIFF: fused attention row vs the CPU row, layer 0 pos 23 | `G4_ATTN_ADIFF=1` | baseline:592 | MEASURED |
| 1.07e-05 worst abs | hidden state after layer 0, fused vs CPU (largest element 49.3) | `G4_HSTATE=` | baseline:795 | MEASURED |

### 3.2 Inkling-2 (`IN2_*`), CPU/AVX2, BOX-A

Model file: 8.4 GB GGUF, `token_embd`/`output` with a 201024-entry vocab of which 200058 are kept
(`docs/INKLING2-PORT.md:42,110-111`). Prompt for the early rows: `371 151451 149879` (3 tokens, the
oracle); for the current rows: a 60-token prefill; the reality-check rows: a 5-token forward. Every row
below says which.

| value | what it measured | flags / env | commit or doc | label |
|---|---|---|---|---|
| 1,079 s for 14 tokens (~77 s/token) | generation **before** any caching: O(n²) recompute of the whole prefix per step | none | `docs/INKLING2-KV-CACHE.md:3-5` | MEASURED |
| 0.013 tok/s | the reality check: 5-token forward at 42.8 s, 13.0 GFLOP/token delivered at 0.169 GFLOP/s = 0.2% of one Zen4 core | none | `docs/INKLING2-REALITY-CHECK.md:15,23-26` | MEASURED |
| 14.2 MB/s effective weight bandwidth | same run; against 40–60 GB/s of DDR5, i.e. ~2,800× below memory bandwidth | — | reality-check:27 | MEASURED |
| 61,346 → 42,774 ms | 5-token forward: map the GGUF once instead of `malloc+fseek+fread+free` per row (2.2M row-pairs/token). Logits identical: `151451 / 29.6508` | `47f3386e` | MEASURED |
| 47,495 vs 42,774 ms | the same commit's failed prediction: "staged" was supposed to win for n_tok>1 and lost | `47f3386e` | MEASURED, prediction RETRACTED |
| 42,774 → 38,475 ms | AVX2 `dot_row_q2_0` (12.64× on an isolated 2304-element row, worst rel err 5.934e-08); logits `151451 / 29.6508` identical | `docs/INKLING2-REALITY-CHECK.md:112-113` | MEASURED |
| 38,460 → 35,800 ms | IQ2_XS int8 AVX2 (`maddubs` vs `sign(act_i8)`); top1 identical, logit 29.6508 → **29.6436** (int8 activations) | reality-check:115 | MEASURED |
| 35,655 ms (1.20× vs 42,774) | both kernels together, default | reality-check:116 | MEASURED |
| 48,014 / 48,121 vs 42,230 / 42,227 ms | fused **scalar** IQ2_XS dot — **slower**, kept behind `IN2_FAST`, default off | reality-check:114 | MEASURED |
| 42,774 → 8,021 ms (5.33×) | 5-token forward after the whole kernel stretch; 3-token prompt 26.9567/top1 149876, 5-token 29.2490/top1 151451 | reality-check:122-123,133 | MEASURED |
| 3.70 s prefill, 1.10–1.20 s/step | prefix-4 steady state through `tools/bench.py` (warm once, median of 4): **0% spread** | `python tools/bench.py -n 5 -g 3 371 151451 149879` | reality-check:288-298 | MEASURED |
| 2.0 / 1.5 / 1.2 s | three consecutive runs of the same binary on identical work — a **1.7× spread** that invalidated every small delta measured before it | — | reality-check:259-270 | MEASURED, then RETRACTED as page-cache state |
| 25.8 s → 2.2 s (11.7×) at prefix 20 | the KV cache: O(n²) → O(n), byte-identical logits at every prefix (1+1: `61840/19.2437`; 19-token prompt: `150126/20.0673`) | cache on (default, `IN2_NO_KV` disables) | reality-check:181-185,302-312 | MEASURED |
| 2.8× @prefix 4, 3.9× @5, 11.7× @20 | the same, showing the ratio is a complexity change, not a tuning result | as above | reality-check:306-308 | MEASURED |
| 1.59 → 7.96 GOPS NVFP4 | replacing `ldexpf`+divide sub-block scale decode with a 256-entry table (~166k libm calls per matvec removed); parity 144/144, max\|diff\| 0.000e+00 | reality-check:318-326 | MEASURED |
| 3.70 → 3.00 s prefill, 1.20 → 1.00 s step | the same change, end to end | reality-check:319-320 | MEASURED |
| 8–49 GOPS by type | per-type kernel table from `IN2_TIMETY` (NVFP4 8.0, IQ2_XXS 11.8, IQ2_XS 13.9, Q2_0 15.2, IQ1_S 13.1, Q6_K 49.4, Q8_0 34.6 …) | `IN2_TIMETY=1` | reality-check:464-470 | MEASURED |
| 33.7 GMAC/s for `q` | the wq matvec in isolation — the best CPU rate in the engine | `IN2_TIMETY=1` | `docs/STATUS.md:30` | MEASURED |
| moe 0.255–0.264 s of 0.63–0.64 s layer time (41%) | phase split, expert-major with OMP over 128 experts, **flat per token** (38.8 → 38.2 ms/token) | `IN2_TIMETY=1` | `docs/STATUS.md:29`, reality-check:367,414 | MEASURED |
| 2.29× at 8 threads on 6 cores | thread scaling; not bandwidth (443 MB/s sliding traffic vs ~90 GB/s), not allocation (flat) | `IN2_THREADS=8` | `docs/STATUS.md:36-38` | MEASURED |
| 88 ms/token prefill, 172 ms/token decode (5.8 tok/s) | current state, 60-token prefill, 8 threads | default (`IN2_NO_KV` unset) | `docs/STATUS.md:23-24` | MEASURED |
| 5.22–5.28 tok/s vs a 5.35 ceiling | the engine is at 98% of its **own** Amdahl ceiling, computed from a 186.9 ms measured serial fraction | 8 threads | `7fc73427` | MEASURED (ceiling = MODELLED from that fraction) |
| ~1.2 GB/token traffic, head 462 MB | at the 172 ms step = 7 GB/s against a 40 GB/s measured single-stream peak: 5.7× of bandwidth headroom, 2% of schedule headroom | 8 threads | `7fc73427` | MEASURED |
| 25 GB/s per dense matvec | "the kernel is already at the wall" — the reason a faster dense kernel is not available | 8 threads | `7fc73427` | MEASURED |
| 3.51–3.64 cold → 4.49 warm tok/s | **25% of decode throughput is page-cache state**: identical binary, prompt and threads, differing only in reading the file end-to-end first | 8 threads, KV on | `030114a2` | MEASURED |
| 1,682 → 170 µs per call; max/min 1273× → ~15× | the same experiment seen per call; cold demand paging, kernel itself fine at 102–147 µs = 39–57 GB/s on a 5.8 MB tensor | `030114a2` | MEASURED |
| 7.9 GB read + early layers evicted | `madvise(WILLNEED)` over the whole mapped blob at open is self-defeating on a 16 GB box: it pays the I/O and then faults again | code: reader open path | `030114a2` | MEASURED |
| 23.5–24.4 ms/token, 132–137 GB/s | resident f16 dense tier as N=1 cuBLAS matvecs over 3.22 GB / 646 tensors; dense reads fall from 80–100 ms (CPU DRAM+dequant) to 24 ms (VRAM, dequant-free) → 1.4–1.5× overall decode | `794216dc` | MEASURED |
| 26.07 → 23.59 ms attention; 13.3 → 15.3 tok/s | q/k/v projection lane fix (2 columns per warp at ≤16 blocks) | `49437bb0` | MEASURED |
| 16 → 5 ms head; 4.63 → 5.20–5.24 tok/s | the head chunk loop (25 independent chunk matvecs) parallelised: +10% end to end, the only concurrency win | `49115856` | MEASURED |
| 5.28 / 5.23 → 4.95 / 4.90 tok/s | the counter-example: delegating single-token decode to the row-parallel entry, **7% slower** (spawn cost > split saving for a 183–650 µs matvec) | `0e7795f4` | MEASURED |

### 3.3 Third-party numbers, and what they are for

None of these were measured here. They are the reference class, and they are listed because the gap is
the reason this project exists.

| value | who | conditions | where | label |
|---|---|---|---|---|
| 124.6 tok/s decode, 2,542 tok/s prefill | project-maya 1.1.78 | RTX 3090 24 GB, model resident | reality-check:10 | third-party, sourced |
| 140 → ~200 tok/s | maya + drafting | 3090, 262K context | baseline:297 | third-party, sourced |
| 43 tok/s at 8 GB RAM | atomic-engine | Apple M5 Max, 26.4B model, SSD expert streaming, byte-identical to stock | reality-check:12 | third-party, sourced |
| 93.9–101.4 tok/s | Strata | **RTX 5070 12 GB**, SQ-10 pack, their built-in DSpark drafter; SQ-20 bit-identical | `docs/LONG-CONTEXT-ROADMAP.md:1673`, `57ad2461` | third-party, published |
| 17.11 tok/s decode, 101 tok/s prefill @10k | llama.cpp | RTX **4060 8 GB**, UD-Q3_K_XL, 12 expert layers on CPU | reality-check:138 | third-party, sourced |
| 11,306 tok/s prefill | Strata | RTX 5090 | baseline:296 | third-party, published |

The 101.4 figure is the one most likely to be misread. It is a 12 GB card, a 10-bit pack and a drafter,
from a different engine. It is not evidence about this engine and it is not achievable on 6 GB.

---

## 4. The switch table

Defaults are read from the code, not from the docs. `file:line` is where the default lives.

### 4.1 gemma4 (`G4_*`) — engine selection

| switch | default | what it changes | why that default | site |
|---|---|---|---|---|
| `G4_GPU` | **off** | put matvecs on the CUDA lane | the CPU path is the bit-exact reference; GPU is opt-in so a gate can compare against it | `src/wubu_gemma4_model.c:269-272` |
| `G4_ATTN_DEV` | `full` | fused device attention half-layer: `full` (8 full-attn layers), `slide`, `all`, `0` | full-attention layers are bit-identical over 64 tokens; `all` is +8.5% but parts from the reference ~token 31 | `src/wubu_gemma4_model.c:1510-1513`, baseline:440 |
| `G4_FFN_CPU` | off | force the FFN back to the CPU | the instrument that located the three-way rounding tie | `src/wubu_gemma4_model.c:1985` |
| `G4_FUSE_ONLY_XXS`, `G4_FUSE_LAYER` | off | restrict fusion to XXS layers / one layer | bisect instruments; `G4_FUSE_LAYER` is what proved "fusing only layer 0" was inconsistent | `:1967-1970` |
| `G4_PREFILL_BATCH` | **off** | one forward over all M prompt rows | 24% faster than the loop at 87 tokens but 1 of 7 prompts diverges at token 22 — batched and incremental attention sum in different orders. Kept opt-in pending a tolerance contract | `tools/gen_text_gemma4.c:340-343`, baseline:363 |
| `G4_XXS_MMA` | **on** | the IQ3_XXS/IQ4_XS M-row kernels; `=0` disables | matches the per-token reference in 13/16 cases vs 9/16 and is 1.8× faster (87 tok: 56.2 vs 31.0 tok/s) | `src/wubu_cuda_quant.cu:92-94`, `c0080b43` |
| `G4_NO_MMA` | off | disable the tensor-core (mma) path for M≥16 | tensor cores cannot be bit-identical to dp4a | `src/wubu_cuda_quant.cu:1267,1535` |
| `G4_MMA_WPB` | 4 | warps per block for the mma tile | WPB 8 starves the narrow qkv projection: 39.3 vs 51.5 tok/s at 87 tokens | `:1672`, `0a3cdd70` |
| `G4_WAIT` | spin | host wait policy `spin|yield|block` | spin 11.4 vs block 10.0 tok/s; block costs 12% | `src/wubu_gpu.c:76-79`, baseline:101 |
| `G4_STREAM_WEIGHTS`, `G4_WEIGHT_CACHE_MB`, `G4_PREFETCH` | off / 0 / on-when-streaming | read weights on demand from disk with a RAM cache | only meaningful when the model does not fit; the default mmaps and lets the OS decide | `src/wubu_gemma4_model.c:337,429-433,1006-1011` |
| `G4_CACHE_LM_HEAD` | off | hold an f32 copy of the 262144×3840 head | 1 GB of RAM for a tensor that is read once per token on the GPU | `:1135-1138` |
| `G4_POOL_STATS`, `G4_PROF`, `G4_PROF_PREFILL`, `G4_MV_STATS`, `G4_Q8_CHECK`, `G4_XXS_CHECK`, `G4_ROWCHECK` | off | instruments | off: they print and, in the profiler's case, only cover `N==1` | `tools/gen_text_gemma4.c:474`, baseline:342 |
| `G4_ATTN_ADIFF`, `G4_HSTATE`, `G4_HSTATE_ALL`, `G4_HSTATE_AT`, `G4_ATTN_DUMP`, `G4_KV_REPRIME`, `G4_DUMP_NORMED` | off | numerical instruments | off; each one exists because a bug was invisible from the token stream | baseline:488-491,783-790 |
| `G4_SKIP_T17` | **removed** | excluded the five IQ2_XS layers from fusion | removed with the `mv_any()` fix; the mechanism it exploited is still unexplained (baseline:511-520) | — |

### 4.2 Inkling-2 (`IN2_*`) — engine selection

| switch | default | what it changes | why that default | site |
|---|---|---|---|---|
| `IN2_NO_KV` | unset ⇒ **cache on** | disables the visit-keyed KV/conv cache | the cache is the algorithm: O(n²) → O(n), exact to the last printed digit | `src/wubu_inkling2_fwd.c:182` |
| `IN2_THREADS` | OpenMP default (all cores) | matvec thread count | a decode step makes ~270 matvec calls; spawning a thread per call cost more than the split saved (measured 1.15× regression), so the pool is the default | `src/wubu_inkling2_fwd.c:114-117,1991` |
| `IN2_NOFAST` | unset ⇒ **fast kernels on** | drop to the generic per-type quant path | fast path only runs on types whose kernel is verified (`in2_ty_verified`) | `:732,842` |
| `IN2_DQ_MB` | **1024** | dequant cache budget | 512 MB sits just under the ~558 MB borrowed working set and thrashes: 2.41 tok/s, 1880 misses, 4460 MB re-dequantised per 8 tokens vs 3.63 tok/s, 235 misses, 557 MB at 1024 | `:2952-2956` |
| `IN2_NO_DQ_CACHE` | unset ⇒ **cache on** | disable the dequant cache | it is what makes `in2_tensor_to_f32` free on a 2304×2304 tensor | `:2925` |
| `IN2_MOE_1T` | unset ⇒ **batched** | force one-token MoE | batched wins for n_tok≥2 | `:2330` |
| `IN2_MOE_BATCH` | off | route the batched MoE through the GPU | moved prefill by 0–2%; the GPU line is closed on evidence | `:2367`, `docs/STATUS.md:43-45` |
| `IN2_STAGE` | unset ⇒ **fused** | stage expert gate/up instead of fusing | fused measured equal-or-better; the staged path exists for A/B | `:2432,2478,2522` |
| `IN2_GPU_DENSE`, `IN2_GPU_F16`, `IN2_GPU_MOE`, `IN2_GPU_EXPS` | off | dense/f16/expert lanes on the GPU | each moved end-to-end prefill by ≤2%; the resident f16 tier is the one real GPU win (1.4–1.5×) but needs the integration that is not landed | `:559,613,759,1026`, `794216dc` |
| `IN2_NO_FULL_KERNEL` | unset ⇒ kernel path for the 4 full layers | force the fp32 `in2_matvec` path | **measured**: the int8 kernel path is *slower and different* for small per-position projections (top1 149876→220), so this switch now records a decision, not a pending one | `src/wubu_inkling2_fullseq.c:141,306` |
| `IN2_LOOKUP` | off (0) | prompt-lookup speculative decoding | parity is by construction (a draft is accepted only when the target's own argmax equals it) but the drafter is not yet worth its bookkeeping on this box | `tools/inkling_gen.c:299-302` |
| `IN2_PREFETCH_ALL` | off | prefetch the whole blob at open | measured self-defeating: 7.9 GB on a 16 GB box evicts the early layers before layer 0 runs (`030114a2`) | `tools/inkling_gen.c:205` |
| `IN2_TIME`, `IN2_TIMETY`, `IN2_PERF`, `IN2_LTRACE`, `IN2_VTRACE`, `IN2_MTRACE`, `IN2_KV_VERIFY`, `IN2_DUMP_*` | off | instruments | off; the phase ticks in particular have produced three contradictory answers and are now QPC-based | `docs/INKLING2-REALITY-CHECK.md:533-574` |
| `IN2_FAST` | off | fused **scalar** IQ2_XS dot | measured 14% slower; kept only as an A/B | reality-check:114 |

**Reading the table correctly:** a default is a *measurement*, not a preference. Where the reason column
cites a number, that number is the reason. Changing a default without re-running the gate is how the
reality check happened.

---

## 5. The specs, explicitly

### 5.1 Inkling-2-Mini: one layer, in the order the engine runs it

Source of truth for the math is the base model's `modular_inkling2_loop.py`, **not** llama.cpp — llama.cpp's
`inkling2` is the single-pass "pure model" with no loop driver at all (`docs/INKLING2-PORT.md:115-118`).
Dims from the GGUF: hidden **2304**, heads **24** / kv **8** / head_dim **128**, vocab **201024** (200058
kept), 24 physical layers, MoE **128 experts top-8**, expert_ff **1152**, route_scale **8.0**, sliding
window **1024** with pattern `[1,1,1,1,1,0]` so full-attention layers are **5, 11, 17, 23**, rope dims
**0** (no RoPE anywhere — this model uses relative attention and log-scaled tau instead), shortconv
`l_cache` **4** (`docs/INKLING2-PORT.md:41-49`).

Tensor map per layer (24 of each unless noted), `docs/INKLING2-PORT.md:52-67`:

```
attn_q [2304,3072]   attn_k [2304,1024]   attn_v [2304,1024]
attn_output [3072,2304]                   attn_gate [2304,3072]      (gates the o-output)
attn_rel [16 x heads]  attn_rel_bias [16 x ?]                          relative-position query + table
attn_q_clip, attn_rel_clip                                            per-channel clip scales (22.6274166 / 8.0)
attn_sink_proj                                                        sink logits
attn_k_conv, attn_v_conv, attn_post_conv, ffn_post_conv               shortconv weights, kernel 4
attn_norm (20 layers), ffn_norm (24), attn_res_query (23), ffn_res_query (24)
attn_{q,k,v}_inp_norm + attn_{k,v}_conv_proj                          ONLY the 4 full-attention layers
ffn_gate_up_exps  [2304,2304,128]  (fused gate+up, all experts)
ffn_down_exps                        ffn_gate_inp [2304,128]  (router)
ffn_down_exps.scale / ffn_gate_up_exps.scale (20 layers), exp_probs_b.bias
loop_{attn,k,v,mlp}_{down,gain,forget}   (12 layers = the loop core;
                                          down: 2*2304 -> 64, gain/forget: 64 -> 2304, gate_rank 64)
global: token_embd, token_embd_norm, output_norm, output, loop_res_query, loop_kv_res_query, output_res_query
```

The block, step by step (`docs/INKLING2-PORT.md:88-111`):

1. `inpSA = cur`. If `attn_res_query` is present: `mixed = mix(blocks, cur, attn_res_query)` — sliding
   layers take one slice for q/k/v, full layers take three.
2. If looping: `inputs[j] = control(inputs[j], message(Q+j))` for j in 0..2.
3. Norm: sliding shares `attn_norm`; full uses `attn_{q,k,v}_inp_norm`.
4. `Q = wq(x0)`, `K = convolve(wk(x1), attn_k_conv, dyn, off 0)`, `V = convolve(wv(x2), attn_v_conv, dyn, off n_embd_k_gqa)`, `R = attn_rel(x0)`.
5. `Q = clip(Q, attn_q_clip, 22.63)`, `K = clip(K, NULL, 22.63)`, `V = rms_norm(V)`, `R = clip(R, attn_rel_clip, 8.0)`; on full layers `Q *= tau`, `R *= tau` with `tau = 1 + 0.1*log(max(1,(pos+1)/8192))`.
6. `sinks = attn_sink_proj(x0)`; `table = pad(attn_rel_bias)·R`; subtract sinks; gather by relative
   position → per-(head,distance) bias.
7. Attention with that bias, scale `1/sqrt(head_dim)`; `cur *= sigmoid(attn_gate(x0))`;
   `cur = convolve(wo(cur), attn_post_conv, NULL, off 2*n_embd_k_gqa)`.
8. Residual: every `attn_res_block_size` (=6) layers starts a new block (`blocks.push(inpSA)`), otherwise
   `cur = inpSA + cur`.
9. `ffn_inp = cur`; `cur = mix(blocks, cur, ffn_res_query)`; if looping `control(cur, message(FFN))`; `rms_norm(ffn_norm)`.
10. MoE: sigmoid router, top-8 of 128, `route_scale 8.0`, situ activation (beta 4.0 gate / 25.0 up), fused `ffn_gate_up_exps`.
11. `cur = convolve(cur, ffn_post_conv, NULL, off 2*n_embd_k_gqa + n_embd)`; `cur = ffn_inp + cur`.

Output: `mix(blocks, cur, output_res_query)` → `rms_norm(output_norm)` → `output` → softcap 30 → drop the
padded vocab.

**The three blocks you asked about** are not three tensor groups, they are three *positions* in a loop:

| block | layers | runs | what is special |
|---|---|---|---|
| prelude | 0..5 | once | builds the block bank; layer 0 has no `attn_res_query` |
| core | 6..17 | **3×** | each pass is gated by the previous pass's messages; `loop_*_{down,gain,forget}` exist only here |
| postlude | 18..23 | once | MoE still runs (MoE is on layers 0..23, `docs/STATUS.md:69`) |

**"72 layer-passes" was the number to be careful with, and it is now settled against itself.**
`57ad2461` says "48 MoE passes, 72 layer-passes"; `docs/STATUS.md:16-19` repeats 72. Counting visits gives
`6 + 12×3 + 6 = 48`, and MoE is on all 24 physical layers, so it is also 48 MoE calls — which is what
`IN2_MOE_NTOK` prints. **Resolved 2026-11-28 by a gate that counts the visits directly** (`78fcd135`,
`tests/test_own_model.sh` §7): a 4-layer model with core 1..2 and `loops=3` must visit
`0 1 2 1 2 1 2 3` (8 visits) and with `loops=2` must visit `0 1 2 1 2 3` (6) — two different loop counts on
purpose, so a hard-coded expectation cannot pass. Scaling that to the real model gives **48 visits**, so:

| quantity | with 48 visits (grounded) | with 72 (as written in the reality-check doc) |
|---|---|---|
| MAC per token | **4.34 GMAC = 8.7 GFLOP** | 6.52 GMAC = 13.0 GFLOP |
| rate at 172 ms | **25.2 GMAC/s** | 37.9 GMAC/s |

The 6.52 GMAC line in `docs/INKLING2-REALITY-CHECK.md:23` is `90.5M × 24 × 3`, i.e. it triples the prelude
and postlude too. **Treat that figure as 1.5× high and the derived efficiency numbers with it** until it is
re-derived in the doc itself. This section exists because a gate beat an arithmetic that two documents
agreed on — which is the entire argument of §9.

### 5.2 The KV / conv state layout, keyed by *visit*

This is the part that cannot be reconstructed from a diff, so it is spelled out.

A decode step is 48 sequential layer **visits**. Layer 6 is visited three times *per token*. The state that
must survive between tokens is therefore keyed by `(visit)` for anything a visit consumes
(`docs/INKLING2-KV-CACHE.md:25-32`):

| state | key | per-visit size (this model) | why the key is the visit |
|---|---|---|---|
| sliding K/V | `[visit]` ring, 1024 positions | 20 sliding visits × 1024 pos × 1024 dim × 4 B × 2 = **168 MB** (store-path test alloc is 72×64 and must not be read as this) | a cache keyed only by layer index carries pass 2's history into pass 3 and corrupts **every looped layer** |
| full K/V | `[visit]` linear, grows with context | 4 visits × n × 1024 × 4 B × 2 = 33 KB/token | same reason |
| conv history | `[visit][conv_idx]` — **four** convs per layer | 4 convs × 3 rows × (2304 or 1024) ≈ 50 KB/layer | the 4-tap causal conv needs the last 3 inputs; K and V convs are two, the post-attention residual conv and the MoE conv are the other two — caching only the first two was one of the real bugs |
| pass-boundary `h` and `blocks` | `[pass][position]` | 3 boundaries × positions × 2304 × 4 B (1.8 MB at 64 positions) + block states × 16 blocks | `in2_messages()` builds each position's message from the *previous pass's* hidden and block states; in a full recompute those buffers hold the whole prefix, on a step they hold one position |
| block states | current position only | 8 × 2304 | the depth mix is **within** a position (`block_stride = n_tok*d`, `pos_off = t*d`), so no history is needed |

Plus the thing the passes do that a layer-keyed cache gets wrong: **each pass restarts from the pre-loop
state**. `pre_loop_hidden_states` and `pre_loop_block_states` are snapshotted after layer 5; what carries
from pass 1 to pass 2 is the *messages*, not the residual stream
(`docs/INKLING2-PORT.md:127-144`). A cache that resumes from pass 1's end state is wrong even though it
"looks" like a continuation.

The gate for all of this: a cached step and a full recompute must produce the same token **and**
`max|dlogit| < 1e-4`, compared **within one activation mode** (both int8 or both fp32), because the
activations already diverge ~1e-2 between modes (`docs/INKLING2-KV-CACHE.md:88-90`). The 3-token run that
"matched" while carrying a 0.5-logit difference is recorded as coincidence, not correctness
(`INKLING2-KV-CACHE.md:157-158`).

### 5.3 gemma4: one layer

48 layers, hidden **3840**, heads **16**, kv heads **8** (1 on layers 5, 11, 17…), head_dim **512** full /
**256** sliding, FFN **15360**, vocab **262144**, sliding window **1024**, pattern T,T,T,T,T,F, no shared KV
(`include/wubu_gemma4.h:22-42`, `docs/ENGINE-THROUGHPUT-BASELINE.md:538-548`).

Per layer: `attn_norm` → q/k/v (q 3072×3840, k/v 1024×3840) → per-head qk-norm → RoPE (full and sliding have
separate bases 1e6 / 1e4 and separate dims 512 / 256) → KV append → attention (8 kv heads) → o-proj
(3840×3072) → `post_attention_norm` + residual → `ffn_norm` → gate/up (15360×3840 each) → GELU-mul →
down (3840×15360) → `post_ffw_norm` + residual. The LM head is the tied `Q3_K` 262144×3840.

Attention scale is **1.0** (Gemma4 sets `self.scaling = 1.0`, no pre-attn scaling) — confirmed against
llama.cpp `gemma4.cpp` (`baseline:551-553`).

---

## 6. The staging / device pipeline rule

`69b8b2f9` says "device workspace pool: stagings declared by role and recycled across different data".
That is the mechanism. Here is the rule, because the diff is correct and says nothing.

`src/wubu_cuda_quant.cu:498-538`:

```c
typedef struct { const char *role; size_t bytes; void *ptr; unsigned uses; } c_pool_slot_t;
static c_pool_slot_t g_pool[24];

static void *pool_get(const char *role, size_t bytes)
{
    for (i < g_pool_n) if (s->role == role) {            /* pointer identity, not strcmp */
        if (s->bytes >= bytes) { ++s->uses; return s->ptr; }   /* reuse: capacity, not shape */
        cudaMalloc(&np, bytes); cudaFree(s->ptr); s->ptr = np;  /* grow in place */
        ...
```

**What a role is.** A role is a named *kind of staging area* — `q8.mrow`, `mrow.x`, `mrow.y`,
`attn.q`, `attn.k`, `attn.v`, `attn.out` — not a tensor and not a layer. Every device scratch buffer used
to be its own static with its own `cudaMalloc`; they were all the same thing, an area for a shape.

**What makes recycling across different data safe.** Four conditions, all of which hold in the current code:

1. **The producer writes the whole buffer before the consumer reads it.** The contents are therefore
   irrelevant to the declaration — that is the entire licence for reuse. A kernel that read a partially
   written buffer, or that relied on zero-init, would break this silently.
2. **Bytes, not shape.** A slot is handed out when `s->bytes >= bytes`, so a smaller tensor of the same
   role gets a bigger buffer. Safe for a producer that writes its full extent; **unsafe** if any kernel
   derives its extent from the buffer size rather than from its own arguments.
3. **No two roles alias.** Each role owns one slot, so two tensors of different roles never share memory.
   The failure mode this prevents is a kernel writing over an input it still needs.
4. **Stream order is the only ordering.** Everything is allocated and used in the default stream; `cudaFree`
   inside the grow path is synchronous, which is why growing is safe but stalls. No cross-stream use exists.

**The invariant that corrupts silently if broken:** *no pointer returned by `pool_get` may be held across
another `pool_get` of the same role with a larger size.* The grow path frees the old pointer
(line 523) before returning the new one, so a cached copy dangles. Because the memory is device-side and the
same stream, the symptom is not a crash — it is a kernel reading whatever the allocator handed out next,
i.e. wrong numbers with no error. This is the one to write into any new call site.

Two smaller consequences worth knowing:

- `s->role != role` compares **pointers**. Roles must be canonical string literals; a role built with
  `snprintf` never matches and silently consumes a new slot. With 24 slots, the 25th `pool_get` returns
  **NULL**, and the callers treat NULL as an error path rather than a panic.
- The pool is per-process and never shrinks. `G4_POOL_STATS=1` prints slot, bytes and uses; on an 87-token
  prefill it reads `3 slots, 11.6 MiB` with `uses=204` on each — 204 matmul calls, three buffers, one
  allocation each (MEASURED, `baseline:273-280`).

**The rule, stated for a new implementation:** declare a staging area by *role and capacity*, materialise it
on first use, reuse it for any later tensor of the same role that fits, never hold a returned pointer across
another `pool_get`, and never rely on the buffer's previous contents. The staging is recycled; the data is
not.

---

## 7. The arithmetic

Two cost models, because the two engines have opposite bottlenecks.

### 7.1 Inkling-2, one decode token (BOX-A, 8 threads)

| item | count | source | label |
|---|---|---|---|
| layer visits per token | 48 (6 + 12×3 + 6) | `docs/INKLING2-PORT.md:120-132` | MODELLED (matches the 48 `IN2_MOE_NTOK` calls — MEASURED) |
| dense MAC per layer | 26.8 M | `docs/INKLING2-REALITY-CHECK.md:23` | MODELLED |
| MoE MAC per layer | 63.7 M (8 experts × [2·2304·1152 + 2304·1152]) | reality-check:23 | MODELLED |
| MAC per token | **4.34 GMAC** (48 visits, grounded by the visit-count gate `78fcd135`); the 6.52 GMAC line in the reality-check doc triples the prelude/postlude and is 1.5× high | §5.1 | MODELLED (48 visits is MEASURED by the gate) |
| measured time | 172 ms | `docs/STATUS.md:24` | MEASURED |
| derived rate | **25.2 GMAC/s** at 172 ms (37.9 if you use the 6.52 GMAC figure) | arithmetic | MODELLED |
| bytes per token | ~1.2 GB, head 462 MB of it | `7fc73427` | MEASURED |
| derived bandwidth | ~7 GB/s at 172 ms vs a 40 GB/s single-stream peak | `7fc73427` | MEASURED both ends |
| bound | **neither** compute nor bandwidth — dependency chain | `7fc73427` | MEASURED (by elimination: 5.7× bandwidth headroom, 2% schedule headroom) |

That last row is the most important sentence in this document. At 7 GB/s against 40 GB/s the engine has
bandwidth to spare; the kernels are at 19–49 GOPS by type; and it still sits at 172 ms because a step is
**48 sequential visits, each a chain of one call per tensor matvec**, and every attempt to parallelise
*inside* that chain lost to spawn cost: the row-parallel delegation measured **7% slower**
(`0e7795f4`). The only concurrency that paid was 25 *independent* calls in the head loop, worth **10% end
to end** (`49115856`).

So the model is:

```
T_step = T_serial_chain + T_parallel_work
T_serial_chain = 48 visits × (largest single matvec in the visit)      # cannot be split further
ceiling = 1 / (T_serial_chain / T_step_ideal + parallel fraction/threads)
```

The measured serial fraction is **186.9 ms** and the resulting ceiling is **5.35 tok/s**, which the engine
reaches at 5.22–5.28 (98%) — `7fc73427`, MEASURED serial fraction, MODELLED ceiling.

### 7.2 gemma4, one decode token and one 87-token prefill (BOX-A, RTX 4050)

| item | value | label |
|---|---|---|
| matvec calls per decode token | 202, all GPU, none CPU | MEASURED (`baseline:36`) |
| weight bytes per decode token | ≈ model size, 4003 MB, read once | MODELLED (one pass per tensor) |
| measured decode | 13.2 tok/s @33 ctx | MEASURED |
| derived bandwidth | 4.003 GB × 13.2 = **52.8 GB/s** | MODELLED from the two above |
| kernel wall (same shapes, three rotating buffers) | 90–99 GB/s for the big shapes, 67 GB/s for k/v | MEASURED (`baseline:53-58`) |
| achieved fraction of the wall | ~55–60% | MODELLED |
| the missing 40% | GPU idle 35–45%, and the idle is exactly the CPU attention stretch (7.3 ms @32 ctx, 29 ms @256) | MEASURED (`baseline:104-105`) |
| bound | **memory bandwidth** | MEASURED at both ends |

Prefill is where the model is *beaten*, and this is the "sauce" the question asks for:

| path, 87-token prompt | bytes the weights are read | time | note | label |
|---|---|---|---|---|
| per-token loop | 87 × 4003 MB ≈ 348 GB | 13.9 tok/s (6.26 s) = **56 GB/s** | at the wall, which is why the loop held up as long as it did | MODELLED |
| M-row kernels, 4 rows per weight block | ≈ 348/4 ≈ 87 GB | 17.2 tok/s (5.06 s) = 17 GB/s | no longer bandwidth-bound; now latency/kernel-bound | MODELLED |
| + the `du` fix in the batched FFN | same bytes | 55.3 tok/s (1.57 s) = **55 GB/s again** | the kernel now does 4× the useful work per byte, so the *bytes* stopped being the limit — the rate rose to the wall | MEASURED (`d296bb41`) |

The rule that comes out of it: **a prefill GEMM does not beat the bandwidth bound by being faster per byte;
it beats it by reading each weight block once for M rows.** `iq2s_matvec_mrow_kernel` decodes a block into
registers and reuses it across four rows, so one weight pass serves four tokens
(`baseline:366-372`). That is also why "batching on the CPU" could never win here: a Ryzen feeding 4 GB of
weights loses to a 4050 that already has them in VRAM (`baseline:311-315`).

And why prefill got no further: at 1717 tokens, `48 layers × 1717²/2 × 16 heads × 512 dims ≈ 1.2 TFLOP` of
attention MACs dominated, and the CPU causal pass was the quadratic term. Device attention took
235 s → 196 s (8.8 tok/s) and then to 111 s (15.5 tok/s) — a 43% gain, which is the share the arithmetic
predicted (`baseline:323-335`).

### 7.3 Which measured numbers beat the bound, and how

1. **Prefill through M-row kernels** (above): byte count ÷ 4 per unit of work.
2. **The KV cache** (Inkling-2): 11.7× at prefix 20 is not a kernel win, it is a **complexity** win —
   O(n²) → O(n). It is exact to the last printed digit (`reality-check:181-188`).
3. **NVFP4's UE4M3 table**: 1.59 → 7.96 GOPS by deleting ~166k `ldexpf`+divide calls per matvec, with
   bit-identical output by construction (`reality-check:318-326`).
4. **The head chunk loop**: 25 independent calls in one region, 16 → 5 ms, 3.2× on the block, 10% end to
   end (`49115856`).
5. **Page-cache warming**: worth 25% of decode with no code change at all (`030114a2`) — a "bound" that was
   an artefact of storage, not of the engine. This one is the cheapest win in the whole log and the easiest
   to miss because it is not in any kernel.

What did **not** beat a bound, and should not be retried without new information: more threads inside a
single matvec (7% loss), a faster dense kernel (already at 25 GB/s per matvec), allocating less (arena
measured exactly zero), fusing dequant into a scalar dot (14% slower).

---

## 8. What failed and was never committed

The reverts are in the log; these are the ones that never landed, with the reason. This section is the part
of the sauce that git log does not keep.

### 8.1 Inkling-2

| idea | why it died | evidence |
|---|---|---|
| Fused scalar IQ2_XS dot (skip the float row) | 14% **slower**: eight dependent `double` adds per 32-element group serialise, while the materialised dot interleaves two accumulators over a contiguous row | 48,014 / 48,121 vs 42,230 / 42,227 ms (`reality-check:114,120-122`) |
| Dequant cache / malloc reuse | 0.8%, inside noise | 61,346 → 60,750 ms (`reality-check:39`) |
| Staging instead of fusing for n_tok>1 | **prediction wrong in direction**: staged 47,495 vs fused 42,774 ms | `47f3386e` |
| A bump arena for the ~25 per-visit alloc/free pairs | measured **exactly nothing**: `calloc` gets lazily zeroed pages from the OS, so the allocator was never doing the work; the arena replaced cheap bookkeeping and added eager `memset` | 3.00 s / 1.00 / 0.90 s unchanged, identical logits (`reality-check:509-524`) |
| Vectorising `in2_mix` | 1.20 s before and after | `reality-check:329` |
| `in2_tensor_borrow` (hand callers the cache buffer) | no gain **and** leaks when `IN2_NO_DQ_CACHE` is set — the buffer is caller-owned in that path | `reality-check:330-332` |
| int8 kernel path for the 4 full-attention layers | buildable but **changes output** (top1 149876 → 220, logit 26.9567 → 23.9460) and is *slower* (3.2/1.1/1.5 vs 3.0/1.0/1.1 s) | `reality-check:576-594` |
| Per-row dynamic conv from cached history | process died, no output | `INKLING2-KV-CACHE.md:130-143` |
| Prepending 3 cached raw rows to the batch conv | ran, but 22.0042 / top1 220 vs 26.9567 — and with a fresh cache the history is zeros, which is exactly the batch padding, so they *must* agree and do not | `INKLING2-KV-CACHE.md:135-139` |
| Per-call thread spawning | more expensive than the split saved | 1.15× regression, `src/wubu_inkling2_fwd.c:116-117` |
| Row-parallel single-token decode | 7% slower | `0e7795f4` |
| `madvise(WILLNEED)` over the whole blob | 7.9 GB on a 16 GB box: pays the I/O, evicts the early layers, faults again | `030114a2` |
| Two scripted refactors of the layer body (regex, brace-counted) | both cut past the closing brace and broke the file; not attempted a third time | `reality-check:430-432` |
| GPU offload of prefill | moved prefill by **2%**; the engine is not kernel-bound where the GPU was offered | `docs/STATUS.md:43-45` |

### 8.2 gemma4

| idea | why it died | evidence |
|---|---|---|
| One batched CPU forward for prefill | 6.8 tok/s vs 13.6 per-token: batching drops to pure CPU while the loop keeps the FFN on the card | `baseline:305-315` |
| Batched device prefill by calling the M==1 kernel M times | 3.4 tok/s — M synchronised H2D/D2H round trips per tensor per layer, ~400k CUDA calls for 1717 tokens | `baseline:317-321` |
| An older M-row kernel | deleted in `85ae63f`: a synthetic test at K=512 returned garbage in 3-9 of 64 columns and nobody found out why | `baseline:382-383` |
| WPB 8 everywhere | 39.3 vs 51.5 tok/s at 87 tokens — the narrow qkv projection starves | `0a3cdd70` |
| Emulating the CPU's rms-norm reduction order op-for-op | 3.576e-07 unchanged; instruction-level reproduction of the loop left the number exactly where it was | `baseline:599-620` |
| `wubu_expf` wired into both attention paths | made ADIFF **worse** (1.63e-07 → 2.60e-07) and moved the reference's divergence to token 10, for no speed | `baseline:628-632,708-722` |
| Sharing the engine's own `wubu_expf` (2 ulp from libm) instead of double `exp` | 2.60e-07 vs 1.52e-07 — matching the two implementations matters more than making either more accurate | `baseline:530-533` |
| Skipping the LM head for all but the last prompt row | correct and tiny: 12.7 → 11.9 s at 87 tokens, the head is not where prefill time goes | `baseline:374-376` |
| All-layer fused attention as default | +8.5% and parts from the reference ~token 31; the default is chosen on 24-token identity | `baseline:443-449` |
| `G4_QDUMP` as an instrument | removed, not caveated: it reported a 0.49 q difference while ADIFF measured the same row at 2.8e-07 — the reconstruction was wrong, not the composite | `baseline:653-659` |

### 8.3 Ideas the arithmetic killed before any code

- **A faster dense kernel against the same bytes** for Inkling-2 decode: measured at 25 GB/s per matvec,
  already at the wall (`7fc73427`).
- **More threads inside one matvec**: the spawn cost exceeds the split saving at 183–650 µs per call
  (`0e7795f4`).
- **Expecting the GPU to fix prefill**: 82% of the Inkling step is outside the arithmetic
  (`reality-check:225-232`), and the gemma4 prefill that *is* arithmetic is 800× below the reference class
  for structural reasons (`baseline:298-299`).
- **Matching maya on a 6 GB card**: maya's stated floor is one 8 GB GPU; the correct reference for this
  box is atomic-engine's SSD-streaming 43 tok/s at 8 GB (`reality-check:63-67`).

---

## 9. Gate discipline, as rules

Ten rules. Each one is here because breaking it cost a session or produced a false pass.

1. **A gate must be able to fail.** `tools/oracle_gate.sh` requires the reference to be non-empty, requires
   the expected token count, and compares the whole line — because a failed build leaves the binary missing,
   both runs print an empty ids line, and `"" == ""` reports success. That exact false pass happened four
   times before the script existed (`docs/STATUS.md:11-12`, `tools/oracle_gate.sh:1-20`).
2. **Know what the golden line is.** 3 prompt + 12 generated = **15** tokens; the `12` in the command is the
   generate count, not the expected total. Getting this wrong makes a correct engine look broken.
3. **Kernel gates compare against `gguf_dequantize`, never against another port of unknown provenance**
   (`baseline:880-888`). The gate families are EG-111/113/114/120/121 (fused quant dots), EG-119 (fp4
   layouts), EG-122 (M-row batching), EG-123 (norms/RoPE/attention vs the CPU routines), EG-126/127/128
   (attention kernel, quantiser, expf).
4. **Bit-identity is required where the token stream is the product.** A change that alters greedy output is
   a *contract* change, needs its own named gate, and must be recorded as a decision — e.g. int8 activations
   (29.6508 → 29.6436 with top-1 unchanged) are accepted because every reference engine does it, not because
   they are invisible (`reality-check:163-167`).
5. **A gate that passes at 1e-5 cannot see a 1e-06 defect that matters after 40 layers.** The RoPE check
   sat inside its tolerance at 2.384e-06 while that error was the whole fused-path divergence. Gates that
   matter should report bit-differences, not only a worst absolute (`baseline:699-706`).
6. **Choose the prompt so a kernel win is not a shape artefact.** A/B every kernel at **`n_tok = 1` and
   `n_tok > 1`**, always: prefill and decode have different cost structures and the direction of a change
   cannot be predicted (`reality-check:77-79`). For context-dependent paths, measure at two depths
   (`@65` and `@257`) because attention is the only section that grows (`baseline:41-49`).
7. **Warm the file, then take the median of at least three runs, and only claim a delta larger than the
   observed spread.** `tools/bench.py -n 5 -g 3 <tokens>` prints median/min/max/spread. A single run of an
   8.4 GB mmap'd model spread 1.7× on identical work (`reality-check:257-298`).
8. **Change one variable at a time, same binary, restart when context changes**, and build clean first
   (`rm -f src/*.o`) because a stale object silently changes struct layout — measured once as 4.4 tok/s and
   a different greedy prefix (`baseline:9-10`).
9. **Retraction protocol.** When a stated conclusion is contradicted: edit the document where the claim
   lives, write the correction next to it with the word RETRACTED, say which earlier numbers it invalidates,
   and never delete the original. The loop-factor retraction is the model: "every per-token estimate assuming
   48 is 1.5× low" (`57ad2461`). The same protocol caught "mix is 81% of layer time" (a timer origin bug),
   "moe is memory-bound" (contradicted by the per-type table), "the teardown is a third of the step" (the
   tick was before the teardown), and "the allocator matters" (the arena measured zero).
10. **Speed that produces a token the CPU path never would is not a speedup** (`baseline:846`). This one is
    a rule about honesty, not about performance.

**The instrument rules that go with them:**

- An instrument that reports a wrong number is **removed**, not caveated (`G4_QDUMP`).
- Every instrument is env-gated and off by default, so a measurement run and a shipping run are the same
  binary (`baseline:783-790`).
- `clock()` on Windows/MSYS resolves at ~15.6 ms and made every sub-16 ms region read exactly 0.000 s,
  which produced three contradictory answers about the same span. Use `QueryPerformanceCounter`
  (`reality-check:533-574`).
- A phase label is a bookmark, not a definition: read the two marker lines before attributing time
  (`docs/STATUS.md:71`).

---

## 10. How I got the numbers

The procedure, in the order I actually run it.

### 10.1 Build

```bash
# gemma4 lane (Windows, MinGW)
rm -f src/*.o tools/*.o                       # never skip: a stale object changes struct layout
mingw32-make -f Makefile.win -j4 wubu_cuda.dll gen_text_gemma4

# Inkling-2 lane (Linux or MSYS)
make -j4 gen_fast                              # the gated binary tools/oracle_gate.sh uses
```

### 10.2 Correctness first, always

```bash
bash tools/oracle_gate.sh --rebuild            # must print GATE PASS (15/15 tokens)
```

Golden oracle (`tools/oracle_gate.sh:14`):

```
371 151451 149879 149876 220 36838 182189 149933 220 50843 11 149984 149933 151534 149919
```

### 10.3 Timing

```bash
# Inkling-2: warm once, median of N, spread reported
python tools/bench.py -n 5 -g 3 371 151451 149879
python tools/bench.py -n 5 -g 3 --env IN2_KV=1 371 151451 149879

# gemma4: fixed command, fixed prompt, context reached by generating
G4_GPU=1 ./gen_text_gemma4.exe <model> "The meaning of life is" 64 64
```

`bench.py` exists because of the 1.7× spread described in §9.7. If a delta is inside the spread, the
harness says so and it is not a win.

### 10.4 Separating measurement from measurement

- **Quiet box.** No other inference, no browser, no build. On a laptop: plugged in, performance power
  profile, GPU not shared.
- **Warm-up.** One full run discarded. The model is mmap'd; the first run after a rebuild faults pages in
  from an SSD and the difference is 25% of decode throughput (`030114a2`).
- **Repeats.** Median of ≥3 (5 preferred) with min/max/spread printed. Report the spread, not just the
  median.
- **One variable.** Same binary, same prompt, same thread count, same context length. Restart the process
  between context lengths.
- **The decision rule.** Claim a win only if the delta exceeds the observed spread *and* the gate passes
  *and* the change is understood. "It got faster and still passes" is not enough — twice in this log a
  change passed the gate and was slower (int8 full layers), or faster and wrong (all-layer fusion +11%).

### 10.5 Profiling, and its known lies

| tool | what it gives | its failure mode |
|---|---|---|
| `G4_PROF=1` (gemma4) | per-section ms per decode token | gated on `N == 1` throughout — there is **no** prefill attribution at all (`baseline:342-348`) |
| `IN2_TIMETY=1` (Inkling) | per-type kernel time + MACs, per phase | tick placement; three contradictory answers before QPC (`reality-check:533-574`) |
| `IN2_LTRACE`, `IN2_VTRACE`, `IN2_MTRACE` | L2 of the last position per layer, visit index, message L2 | line-order alignment: `tail -45` faked a layer-6 localisation until a monotonic `seq` was added (`INKLING2-KV-CACHE.md:221-257`) |
| `G4_ATTN_ADIFF`, `G4_HSTATE`, `G4_ATTN_DUMP` | device-vs-CPU rows, per-layer hidden states | reports what you point it at; a wrong buffer reconstruction produced a fake 0.49 (`baseline:653-659`) |
| `G4_POOL_STATS`, `IN2_MOE_NTOK` | slot/uses, MoE call counts | counts calls, not work |

---

## 11. What would have saved me time

In the order I hit them. Each one is a session or more.

1. **The model is a looped transformer, and I did not read the metadata.** `num_loops=3` was in the GGUF
   from day one. Every per-token estimate for weeks was 1.5× low, and the "48 MoE calls" I could not explain
   was the loop, not a bug. *Saved: one retraction and one long detour.* Read the GGUF's own KV pairs first,
   and derive the pass count from them.
2. **The first measurement of a mmap'd model is a page-cache measurement.** 1.7× spread on identical work
   invalidated weeks of small deltas, several of which were later re-measured as zero. *Build the harness
   before optimising.* A 10% "win" against a 70% noise floor is how time disappears.
3. **`clock()` on Windows/MSYS is 15.6 ms granularity.** Every phase under ~16 ms read as 0.000 s, which
   produced three contradictory phase splits. *Use QPC, and distrust any instrument whose resolution is
   coarser than the thing being measured.*
4. **A phase label is not a definition.** The "mix is 81% of layer time" conclusion came from a timer origin
   set *after* the first tick fired; the phase was charging each layer with the previous layer's tail.
   *Read the two marker lines before attributing time.*
5. **An instrument that lies is worse than none.** `G4_QDUMP` reported a 0.49 difference while ADIFF
   measured 2.8e-07 for the same row. I spent time on the "0.49" before realising the reconstruction was
   wrong. *Delete the instrument the moment it contradicts a trusted one.*
6. **Guessing the compiler does not work.** Four attempts to reproduce the CPU's rounding order from source
   all failed; the useful output of that stretch was the eliminations, not the fixes. *Only objdump tells
   you what the vectoriser did, and even then it may not tell you why.*
7. **`calloc` never zeroes large blocks.** The arena measured exactly zero because the OS hands out lazily
   zeroed pages; my replacement added eager `memset` and removed cheap bookkeeping. *Measure the thing you
   think is expensive before replacing it.*
8. **The default is a measurement.** `G4_XXS_MMA=1` is on because 13/16 vs 9/16; `G4_MMA_WPB=4` is 4
   because 8 was 24% slower; `IN2_DQ_MB=1024` because 512 thrashes. Every one of these was a guess that
   measurement reversed. *Do not change a default without re-running the gate and the bench.*
9. **GPU offload is not a default; it is a lane with a contract.** The Inkling GPU work moved prefill 2%;
   the gemma4 GPU work is the whole engine. Same box, opposite answers, because one engine was kernel-bound
   and the other was not. *Ask which bound you are on before choosing a lane.*
10. **Pattern-searching a source file has failed six times.** grep, brace scan, Nth match, call graph: each
    one broke a function or landed a patch in the wrong place. *Use printed line numbers as the edit anchor,
    and `git add` explicit paths when the tree may hold in-flight work* (`docs/STATUS.md:72-73`).

---

## 12. What is portable to a Linux box with an RTX 5050 8 GB (no CUDA built yet)

You said: CPU/AVX2 only, 6.53 GMAC/s measured against 0.34 scalar. Here is the honest split.

| win from this log | portable? | why | what to do |
|---|---|---|---|
| AVX2 quant dot kernels (IQ2_XXS, IQ2_XS, IQ2_S, NVFP4/Q2_0, Q6_K, Q8_0) — the 5.33× stretch | **yes, first** | C11 + `immintrin.h` + `__attribute__((target("avx2,fma")))` + `__builtin_cpu_supports` dispatch; the rest of the binary stays baseline. 144/144 bit-identical to ggml's AVX2 dot | build `src/wubu_iq_c11.c`, run the parity sweep, then `tools/bench.py` |
| The NVFP4 UE4M3 table | **yes** | pure table, bit-identical by construction (1.59 → 7.96 GOPS) | already in the kernel set |
| The KV/conv cache (O(n²) → O(n), 11.7× @prefix 20) | **yes** | algorithm, no hardware | verify with the 1+1 gate to 1e-4 before quoting a speedup |
| Page-cache discipline (25% of decode) | **yes** | mmap + first-touch applies to any file-backed model | warm once in the harness; per-layer prefetch one layer ahead, **not** WILLNEED over the blob |
| OpenMP threading (2.29× at 8 threads on 6 cores) | **yes, but shape-dependent** | the win comes from independence across calls, not from splitting one matvec | thread across experts and independent calls; never inside a single call (7% loss) |
| The gate discipline + `tools/bench.py` + `tools/oracle_gate.sh` | **yes, first of all** | pure method | run them before you believe anything |
| Resident f16 dense tier (1.4–1.5× decode) | **needs CUDA** | cuBLAS N=1 matvecs over 3.22 GB resident; 23.5–24.4 ms/token at 132–137 GB/s | after you have a CUDA path; your 8 GB can hold the dense tier but not the expert stack |
| M-row / mma prefill (14.3 → 55.3 tok/s at 87 tokens) | **needs CUDA** | tensor cores; also the gemma4-only lane | not portable to the CPU path |
| Fused attention half-layer (+8.5%, parts at token 31) | **needs CUDA**, and it does not hold identity | — | do not port until it is bit-identical |
| Everything measured on the RTX 4050 in tok/s | **no** | 6 GB, laptop power budget, different bandwidth | re-measure; expect the CPU numbers to transfer and the GPU numbers not to |

Two things to expect on your box specifically:

- **8 GB changes the Inkling answer.** The model is 8.4 GB, so it does not fit resident. The reference for
  that shape of machine is atomic-engine (SSD streaming + hard RAM budget + a small drafter): 43 tok/s at
  8 GB (`reality-check:12,63-67`). The expert residency work is the lever there, and it is *not* the lever
  for the 172 ms step on BOX-A — those are different problems.
- **The gemma4 model (4.0 GB) fits 8 GB comfortably** with a budgeted device KV of 256–512 positions
  (192–384 MB), which is exactly the configuration the fused path was built for
  (`baseline:870-875`). If you build CUDA there, the 4050 numbers are a floor, not a ceiling.

---

## 12a. One structural finding from splitting the CUDA TU (measured 2026-11-28)

`src/wubu_cuda_quant.cu` was the largest monolith left (4326 lines, 60 `WUBU_EXPORT` entry points,
~40 kernels). Two regions have been moved out and gated:

| region | moved to | lines | gate |
|---|---|---|---|
| the five shape/launch/transfer sweeps (dev instruments, no engine caller) | `src/wubu_cuda_bench.cu` | 315 + 327 | 86 tokens, sha256 `51bcfba749…` identical |
| elementwise + attention device ops (gelu_mul, rms_norm_row, residual_add, rope, attn_decode, kv_append + host wrappers) | `src/wubu_cuda_attn_ops.cu` | 379 + 399 | same sha256, `0d682bef` |

**What this settles, and it contradicts what I had assumed:** a second device translation unit does
**not** need `-rdc=true`. Relocatable device code would change codegen and therefore break the identity
gate; with nvcc 13.5 + MSVC a `__global__` kernel defined in one TU launches from another at plain
`-O2 -arch=sm_89`, and the split is bit-identical. The only failure mode is the prototype: a declared
`int col_stride` against a defined `int64_t` compiles cleanly and fails at **link**, with a hint that shows
the two mangled names. Copy prototypes from the definitions character for character
(`src/wubu_cuda_shared.h` carries that rule on its face).

The dedup that came with it: `QK_K`, the `WUBU_EXPORT` macro and the `c_q8_k` block type were each defined
in the kernel TU and each needed by the new ones — three copies became one, in `src/wubu_cuda_shared.h`
(78 lines: one type, one macro, nine prototypes). That is the same rule as §6 in C terms: a definition
belongs where it is owned, and everything else references it.

What is left in the file is not obviously separable in the same way: the FFN section carries
`g_q8_scratch`/`g_ffn_stage_on` statics, the resident tier owns a 1536-slot table with its own lock, and
the quant kernels are macro-generated per NT variant (`DEFINE_ROW_DOT*`) — splitting those would duplicate
the macros, which is the double coding the split was supposed to remove. Moving them is a change of
structure, not a file move.

---

## 13. Index — where each claim lives

| topic | file:line |
|---|---|
| gemma4 current numbers, per-section profile, kernel rates, pool stats | `docs/ENGINE-THROUGHPUT-BASELINE.md:17-58`, `:261-291` |
| gemma4 prefill ladder and why batching lost on the CPU | `docs/ENGINE-THROUGHPUT-BASELINE.md:293-384` |
| gemma4 numerical work: vrsqrtss, expf, reduction order, ADIFF | `docs/ENGINE-THROUGHPUT-BASELINE.md:522-660`, `:728-846` |
| gemma4 correctness bar and gate families | `docs/ENGINE-THROUGHPUT-BASELINE.md:877-892` |
| Inkling-2 current state, phase split, thread scaling, next actions | `docs/STATUS.md:1-73` |
| Inkling-2 architecture, tensor map, block math, loop semantics | `docs/INKLING2-PORT.md:38-160` |
| Inkling-2 reality check, kernel stretch, per-type table, all retractions | `docs/INKLING2-REALITY-CHECK.md:1-601` |
| Inkling-2 KV/conv cache design and the visit-keying argument | `docs/INKLING2-KV-CACHE.md:9-111` |
| the cache's four real bugs and the pass-boundary finding | `docs/INKLING2-KV-CACHE.md:179-294` |
| looped-transformer arithmetic and the loop-factor retraction | `57ad2461`, `docs/STATUS.md:14-19` |
| map-once vs per-row reads | `47f3386e` |
| the `dg`→`du` FFN fix | `d296bb41` |
| WPB sweep | `0a3cdd70` |
| M-row kernels default on | `c0080b43` |
| workspace pool | `69b8b2f9`, `src/wubu_cuda_quant.cu:498-538` |
| Amdahl ceiling at 98% | `7fc73427` |
| concurrency lever's shape | `0e7795f4`, `49115856` |
| page cache worth 25% | `030114a2` |
| resident f16 dense tier | `794216dc` |
| the gate | `tools/oracle_gate.sh`, `bash tools/oracle_gate.sh --rebuild` |
| the bench harness | `tools/bench.py` |
| skills captured from the work | `docs/skills/` (see `docs/skills/INDEX.md`) |
| paste-ready bootstrap for a new agent | `docs/AGENT-BOOTSTRAP.md` |
