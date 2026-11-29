# Profiling and fusing a quantized decode path

Numbers are from the 12B IQ2 Gemma file on the RTX 4050 host, but the shape of the work is what is
portable. Decode = one token, 48 layers, `M == 1`.

## Instrument before optimising

Three things already exist in the engine:

- `G4_PROF=1` — per-section ms per decode token from inside the CPU forward: `layer total`,
  `norm+qkv`, `qk norm+rope`, `attention`, `attn out+resid`, `ffn all` with `ffn proj` /
  `ffn gelu+mul` / `ffn norm+resid` sub-sections, `head`, plus per-ggml-type decode matvec counts
  (`total / on GPU / on CPU`).
- `WUBU_GPU_STATS=1` — per-type GPU calls + ms + bytes touched, CPU-path calls/ms, and the
  forward-vs-sample split.
- `tools/bench_gpu_stages.c` — calls `wubu_cuda_bench_stages` (upload / q8k / kernel / download
  for one shape), `wubu_cuda_bench_wpb` (launch-shape sweep), `wubu_cuda_bench_shapes` (kernel
  alone at each model shape, rotating buffers) and `wubu_cuda_bench_xfer` (pageable vs pinned
  host staging) out of `wubu_cuda.dll`.

Read them in that order: section table -> per-type GPU/CPU split -> isolated stage timing. Two
wrong conclusions came from skipping step one ("the rest must be norms and routing" — it was
starved matvec work; "attention must be cheap" — it was serialised by a pragma).

## What the sections said (before -> after)

| section | before | after | what fixed it |
|---|---|---|---|
| ffn all | 52.5 ms | 37.6 ms | fused gate/up/gelu/down on device, GELU as a kernel |
| ffn gelu+mul | 7.5 ms | 1.8 ms | tanh GELU moved off one CPU core |
| attention | 8.4 ms | 5.2 ms | parallel over `(token, head)` instead of `token` |
| qk norm+rope | 3.5 ms | 3.5 ms | left serial on purpose |
| head | 11.0 ms | 11.0 ms | 262k-vocab Q3_K, already ~91 GB/s |

## OpenMP rules for an `N == 1` forward

- `#pragma omp parallel for if(N > 1)` is a single-thread loop during decode. Flatten to the real
  work item: `for (int th = 0; th < N * n_heads; th++) { t = th / n_heads; hq = th % n_heads; }`
  and index per-item buffers by `th`. Each `(t, hq)` must write a disjoint slice — attention
  scores and the attention output already do.
- Size the block before parallelising: a 16x128-element norm per layer is not worth a fork/join.
  Two regions per layer x 48 layers is ~96 joins/token at ~60 us each, i.e. ~6 ms of overhead
  (measured 3.5 -> 9.5 ms for the Q/K head norms).
- Never nest parallel regions. A `parallel for` inside an outer `parallel for` took a 3.5 ms block
  to 33 ms.
- Vectorise the reduction loops that remain, keeping the per-element accumulation order: the score
  dot becomes 8-lane FMA with a tree reduce, and the weighted value sum becomes `kp` ascending with
  `out[d] += w*v[d]` (8 lanes over `d`, no cross-lane sum, so it is bit-exact). Measured attention
  7.4 -> 4.6 ms at 32 tokens and 29.1 -> 9.0 ms at 256, layer total 98.3 -> 77.8 ms.
- Use mul+add rather than FMA in a value accumulate: `_mm256_fmadd_ps` is one rounding where the
  scalar loop had two, and the difference flipped a greedy token. If a restructure changes the
  token sequence, keep the scalar body and say why in a comment — the few non-sliding layers are
  not worth the bar.

## Fusing an FFN into one round trip

The shape that worked (`wubu_cuda_ffn_dev` in `src/wubu_cuda_quant.cu`, wrapped by
`wubu_gpu_ffn` in `src/wubu_gpu.c`):

1. One upload of the `hidden`-float activation.
2. Per weight matrix: quantise to Q8_K on device, run the type's matvec into device scratch.
3. GELU x up as a device kernel using the *same* expression as the CPU routine — and read that
   routine's body, not its name. `g4_gelu_tanh` in this engine implements the **erf** form
   `0.5x(1+erf(x/sqrt(2)))` (llama.cpp's `LLM_FFN_GELU` is `ggml_gelu`); a kernel written with the
   tanh approximation `0.5x(1+tanh(sqrt(2/pi)(x+0.044715x^3)))` is off by ~1e-3 per element, which
   keeps greedy tokens and still leaves the CPU and device paths disagreeing on every activation.
4. Down projection into a device output buffer, one download of `hidden` floats.

Return non-zero on any precondition failure so the caller falls back to the per-tensor path, and
check the whole precondition *first* (all tensors device-resident, one shared ggml type,
`K % 256 == 0`). A half-attempt followed by the fallback runs the projections twice and measures
worse than not fusing at all (qkv 22.4 -> 28.4 ms).

Sharing one staged activation across q/k/v (`wubu_gpu_stage_input` + `wubu_gpu_matvec_cached`) is
worth only ~4 %, because upload + q8_K quantise is a small part of a narrow call — do it for the
round-trip count, not for the win.

## Prefill (`M > 1`): one token at a time is 2x, and the batch forward is simply slow

Decode dispatches per tensor at `M == 1`; a batched forward falls through to the CPU matmul unless
an `M`-row device routine exists. Running the prompt one token at a time through the `M == 1` path
is **twice as fast at every length**, on identical greedy tokens:

| prompt | batch prefill (`N = n_prompt`) | one token at a time through the `M == 1` path |
|---|---|---|
| 21 tokens | 3.11 s (6.8 tok/s) | **1.54 s (13.6 tok/s)** |
| 54 tokens | 7.96 s (6.8 tok/s) | **4.10 s (13.2 tok/s)** |
| 321 tokens | 49.46 s (6.5 tok/s) | **26.77 s (12.0 tok/s)** |

Per-token cost in the loop starts at 81 ms and settles at 70-77 ms, i.e. decode's rate, so there is
no separate prefill penalty to hunt — the batched forward (M-row activation quantisation plus CPU
matmuls) is the slow part, and the call was deleted rather than left behind a flag.

Correction worth keeping: this experiment first measured **neutral** (3.09 vs 3.12 s) because the
new branch sat inside `#ifdef GPU_SUPPORT`, which this tool is built without, so both runs executed
the old batch path; the tell was `strings <exe>` finding none of the new instrumentation after a
rebuild that reported success. See the stale-build and dead-ifdef items in SKILL.md — a measurement
is only a measurement if the binary contains the code.

An `M`-row device path (one upload/download for the batch, per-row q8_K + kernel) measured prefill
**6.8 -> 15.4 tok/s with identical greedy tokens** and was then removed: its synthetic gate
returned values near 1e38 for 3 of 64 columns at `K = 512`. Changing the matvec kernel, or
switching the dispatch to the generic kernel, changed *which* columns failed (3 -> 9), while the
single-row path over the same buffers matched the CPU reference exactly — so the fault sits in the
batched q8_K staging, not in the dot. Rule for the next attempt: build the batched path with its
per-column gate first and treat one wrong column as a stop condition.

## Isolated kernel rate vs in-engine rate

`wubu_cuda_bench_shapes` and `wubu_cuda_bench_xfer` exist to separate "the kernel is slow" from "the
engine makes it slow":

```
ffn gate/up/down  N=15360 K=3840  0.190 ms   99.4 GB/s
attn out (o proj) N= 3840 K=3072  0.040 ms   94.0 GB/s
attn q            N= 3072 K=3840  0.042 ms   90.1 GB/s
attn k/v          N= 1024 K=3840  0.019 ms   67.4 GB/s
xfer 12 KB up + 15 KB down: 0.034 ms pageable, 0.016 ms pinned
```

The o-projection shows 18 GB/s in the engine and 94 GB/s isolated, and the difference is not the
copies: fusing q/k/v into one submission (one upload, one quantise, one download of `q|k|v`)
changed the qkv section by 0.2 ms/token, and pinning bought nothing end to end.

## Where the waiting actually is

Per-section attribution (`wubu_gpu_tag`: ms *and* call count per section, printed by
`wubu_gpu_stage_report` with `G4_PROF=1`) versus the isolated bench, 33 tokens x 202 matvecs:

| section | calls | ms/call in situ | isolated |
|---|---|---|---|
| qkv | 3960 | 0.119 | 0.042-0.045 |
| o-proj | 1584 | 0.259 | 0.041 |
| ffn (non-fused fallback) | 1089 | 0.339 | 0.190 |
| head | 33 | 10.46 | ~12 |

Global split for the same run: upload 0.011 ms/call, Q8_K quantise 0.014, launch+download 0.217 —
total **48.7 ms/token**, which matches the weight traffic (2.7 GB FFN + 1.2 GB head + 0.5 GB
attention projections at ~95 GB/s = ~45 ms). The matvec lane is at its floor; the gap in the narrow
shapes is scheduling.

Eliminated, each by measurement rather than argument:

| suspect | test | result |
|---|---|---|
| host wait policy | `G4_WAIT=spin` / `yield` / `block` | 11.4 / 11.4 / **10.0** tok/s — spin is right, block costs 12 % |
| three syncs per call | one-shot `upload+q8k+launch+download+1 sync` | 0.265 vs 0.259 ms/call, 11.3 vs 11.3 — neutral, removed |
| allocation fragmentation | bench rebuilt with 48 separate 3.1 MB allocations vs contiguous | identical 0.041 ms |
| clock throttling | 63 C, no SW/HW slow-down flags, `nvidia-smi` during generation | P0 ~2650 of 3105 MHz, **55-67 % utilisation** |
| driver persistence | `nvidia-smi -pm 1` | `persistence_mode [N/A]` on this GeForce part |

The conclusion is the scheduling one: the device idles while the CPU runs the sections that have no
device implementation, and each submission after such a gap pays to resume. `cudaSetDeviceFlags`
with `cudaDeviceScheduleSpin` must be set **before the context exists** (first CUDA call in the
process); it is worth pinning explicitly so the behaviour does not depend on
`cudaDeviceScheduleAuto`'s autodetection, even when that autodetection happens to pick spin.

## Context scaling is the honest throughput table

Decode on this engine used to degrade with context because attention was scalar and CPU-side
(7.3 ms at 32 tokens, 29.0 ms at 256). Report the curve, not one number, and re-report it after any
change to the attention path.

Before the vectorised value loop and the per-type fusions:

| context | CPU attention (default) | device half-layer (`G4_ATTN_DEV=1`) |
|---|---|---|
| 65 tokens | 11.4 tok/s | 13.5 tok/s |
| 129 tokens | 10.6 tok/s | — |
| 200 tokens | 9.8 tok/s | 13.0 tok/s |
| 257 tokens | 9.1 tok/s | — |

After (attention 4.6 / 9.0 ms, qkv and FFN fused per type):

| context | default | device half-layer (`G4_ATTN_DEV=1`) |
|---|---|---|
| 33 tokens | 13.2-13.3 tok/s | — |
| 65 tokens | 12.8-12.9 tok/s | 14.1-14.3 tok/s |
| 257 tokens | 12.0 tok/s | 13.5 tok/s |

The device half-layer is the faster path and stays opt-in: over 40 tokens its continuation collapses
into a loop of control tokens (`237542, 236779, 236756`) that decodes to `_`, where the CPU path
reaches "This is a classic philosophical question". Same weights, same prompt, all numeric gates
passing. Quality, not token identity, is the reason it is not the default.

Two fusions, each token-identical, took decode from 12.1 to 13.2 tok/s without touching a kernel:
`wubu_cuda_qkv_dev3` (type per projection, norm+qkv 16.3 -> 12.6 ms) and `wubu_cuda_ffn_dev3`
(type per FFN tensor, restoring the fused FFN for the layers a single-type check had excluded).
The per-token call count fell from 202 to **49** across both.

## Device-resident layer: what to gate, and the KV budget

Prerequisites, each mirrored from the CPU body it replaces and gated element-wise against a
transcript of that function (worst_abs measured: rms_norm 3.6e-07 weighted and 2.4e-07 weightless
for Gemma 4's V normalisation, residual add 6.0e-08, RoPE 2.1e-06 at 16 heads x 256, decode
attention 5.96e-07 at 8 Q / 4 KV heads). Attention for this model needs no kq scale, GQA
`kv_h = hq / (n_heads / n_kv_heads)`, and scores in dynamic shared memory (the 48 KB ceiling caps
`kv_len` near 12k, fine for a 1024-token SWA window).

The KV cache decides whether a device layer is possible at all: `kvd floats x positions x 2 x
layers`. Here `kvd` is 2048 floats (8 KB), so 4096 positions across 48 layers needs 3.2 GB beside
4 GB of resident weights on a 6 GB card, while 256 positions costs ~192 MB. Budget the device KV,
fall back to CPU attention when `pos` exceeds the budget, and state the fallback in the commit
rather than letting a long context fail or evict weights.

## Acceptance bar

Greedy token equality against the pre-change build for every engine change, plus a kernel-level
gate (device vs CPU per column, CPU vs an independent dequantiser). Token equality alone hides
column-level bugs in a matvec; the numeric gate alone hides end-to-end fallout.
