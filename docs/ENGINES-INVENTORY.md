# Engines and tools on this box: what each one is, and what it measures

Written after the reference engine was finally run instead of assumed. Every number below was produced on this machine
(Mint 22.3, i7-class 24 logical CPUs: 8P+SMT 0-15, 8E 16-23), AC power, `performance` profile, model
`~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ2_XXS.gguf` (7.89 GiB, 26.07 B params, 2.06 bpw).

## Inference engines

| engine | path | version | runs Inkling-2-Mini | decode (tg) | prefill (pp) |
|---|---|---|---|---|---|
| wubu_inkling2 (ours) | `~/wubuos/src/brain` | brain e81db1b5 | yes, oracle-exact 15/15 | **9.47 t/s** @8 thr | **14.8 t/s** (B=16) |
| llama.cpp | `~/opt/llama.cpp/build-ninja/bin` | `ba16f3f` | **yes, `inkling2_loop`** | **11.15 t/s** @8 | **46.20 t/s** @24 (pp128) |
| project-maya (upstream) | `~/opt/project-maya` | v1.1.89 tree | yes (its own pack) | not yet measured | not yet measured |

llama.cpp thread sweep on the same file, same box:

    t=8   pp64  43.42 t/s   tg16  11.15 t/s
    t=16  pp128 40.18 t/s   tg16   8.28 t/s
    t=24  pp128 46.20 t/s   tg16   7.35 t/s

**Decode peaks at 8 threads and prefill at 24.** Those are different budgets, and using one for both leaves performance on the
table. Our engine, same sweep at B=16: 67.47 ms/tok @8, 69.29 @16, 67.80 @24 -- i.e. **threads buy us nothing**, which says the
batched path is not thread-starved; it is re-reading weights per token.

## Measured gap, stated plainly

    decode   ours 105.6 ms/tok   llama.cpp  89.7 ms/tok    -> 1.18x
    prefill  ours  67.5 ms/tok   llama.cpp  21.6 ms/tok    -> 3.13x   (the real deficit)

Decode is within 18 % of a mature engine running the same quantisation. **Prefill is 3.1x behind**, and that is the number to
close, because prefill is what makes long context usable at all.

## Supporting libraries gathered for that work

| tool | path | what it gives | measured here |
|---|---|---|---|
| WuBuTiling | `~/WuBuTiling` | tiled AVX2 f32 GEMM + microkernel sweep | **109.27 GFLOPS** packed nt=128 kt=64 (1024^3); z-order neutral (0.99, 1.00) |
| wubu-f16-bits | `~/wubu-f16-bits` | header-only f16 bit ops | used for `IN2_KV_F16SIM`, gate 15/15 |
| WuBuHIVE | `~/WuBuHIVE` | `wb_hive`/`wb_pool`/`wb_frame`/`wb_tagheap` stable-pointer allocation | not yet wired |
| c11-reference-porting | `~/c11-reference-porting` | SKILL.md, port methodology | reference doc |

## Oracles and gates

- `tools/oracle_gate.sh` in `src/brain` -- 15/15 golden tokens. Builds and runs **its own** binary, so a green gate is a
  correctness oracle only, never a liveness check.
- `~/opt/project-maya/ref/inkling2.py` + `tools/parity/seam_cmp.py` -- the foreign oracle.
- `IN2_KV_F16SIM=1` -- f16 rounding of stored K/V, gate 15/15 (f16 KV is exact where q8 dies at token 4).

## Not inference engines (checked and set aside)

`~/opt/{h3d,Hunyuan3D-2,rembg,omarchy,slermes,reference,refos,b313,bmds,a64-binutils,...}` -- Python pipelines, toolchains,
reference OS images and archives. No LLM inference role for this task.

## Why prefill is 3.1x behind: the research says it exactly

Measured gap (`llama.cpp ba16f3f` vs us, same model, same box): prefill 21.6 ms/token vs 67.5 ms/token.

llama.cpp PR #27402 (bartowski1182, AVX2 prompt processing for IQ models) states the mechanism in one line: *"instead of
decoding each weight 512 times at batch 512, we decode 8 rows at a time into a cache-sized `int8` tile and run integer GEMM over
it"* -- reported ~2x on CPU MoE layers, more on dense, switching on at 8 columns (`GGML_IQP_MIN_BATCH_ID = 8` in
`ggml/src/ggml-cpu/iqp.h`).

That is precisely our defect, visible in our own kernel: `src/wubu_iq_c11.c` routes type 8 to

    rows_q8_0(nt, wp, row_bytes, n, act, out, r0, r1)   /* "ggml's own AVX2 dots, one per (row, token)" */

-- one decode of the weight block **per (row, token) pair**. At B=16 each weight block is decoded 16 times. llama.cpp decodes it
once into a panel and runs an integer GEMM across the 16 activations. Memory traffic is identical; the *dequantisation work* is
16x larger for us, and that is the 3.1x.

Independent corroboration that this is the right lever, not a guess:
- SYLEN report on a 16-core Zen 5: multi-column `{8,4,3,2}` AVX-512BW register tiling lifted prompt prefill **25.0 -> 44.36
  tok/s** (+77 %), with L1D 32 KB / L2 1 MB / L3 64 MB tiling -- the same panel/multi-column idea.
- llama.cpp PR #27861: keeping hot expert weights resident lifted prefill **17.4 -> 30.5 tok/s (+75 %)** and the gain grows with
  prompt length.

## The work this implies (ordered by measured value)

1. **Panel GEMM for the dense IQ types** (ty 8/14/19/22): for `nt >= 8`, dequantise 8 weight rows once into an int8 tile sized to
   L1, then integer-GEMM all `nt` activations against it. This is the 3.1x, and `in2_rows_q8_nt()` already exists as the call
   site shape it needs.
2. **Split the thread budget**: decode 8 threads (measured best: 11.15 t/s), prefill 24 (measured best: 46.20 t/s). Our engine
   currently uses one OMP setting for both and gains nothing from threads at B=16.
3. **f16 KV storage** (`_Float16` beside `kq`/`vq`): halves 1M-context RAM to ~34.5 GB at gate-exact fidelity, and halves the
   per-token KV read at depth.

Sources: llama.cpp PR #27402, PR #27861, issue #25859; SYLEN systems report (Zen 5 IQ2_XXS prefill tiling).

## GPU: measured on this box, and it is the largest win available (2026-12-02)

The premise this session carried -- "8 GB VRAM cannot help, the GPU path is off, a bit-exact GEMV was slower than the CPU" -- was
**assumed, never measured**, and it is wrong. `llama.cpp` built with `GGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=80` (CUDA 12.0 has
no sm_120 target; the driver JITs the PTX for the RTX 5050), same model file, same box:

    config                                  pp64 t/s     tg16 t/s
    CPU only, -t 8                             43.42        11.15
    -ngl 99 --n-cpu-moe 40                    107.11        21.16
    -ngl 99 --n-cpu-moe 32                    108.39        21.96
    -ngl 99 --n-cpu-moe 24                    107.64        21.98
    -ngl 99 --n-cpu-moe 16                    150.06        25.54
    -ngl 99 --n-cpu-moe  8                    236.39        38.61
    -ngl 99 --n-cpu-moe  4                    307.87        44.08
    -ngl 99 --n-cpu-moe  2                    (no result: VRAM)
    -ngl 99 (full offload)                    unable to allocate CUDA0 buffer

Against our engine (decode 9.47 t/s, prefill 14.8 t/s at B=16):

    best measured GPU config:  decode 44.08 t/s  = 4.65x ours
                               prefill 307.87 t/s = 20.8x ours

Two things this proves, both of which contradict what was written earlier in this file's own history:

1. **The 8 GB card is the single biggest lever on this machine** -- nearly 5x decode over any CPU-only configuration, and it is
   not marginal at any n-cpu-moe setting tried. "The model does not fit" was true only for *full* offload (7.89 GiB weights +
   KV + compute buffers > 8151 MiB); four expert layers kept on the CPU is enough to fit, and it costs almost nothing
   (44.08 vs 38.61 at eight layers).
2. **Partial expert offload scales smoothly with how much stays resident**: 40 -> 4 layers went 21.16 -> 44.08 t/s decode. The
   curve is shallow on the CPU side and steep on the GPU side, so filling VRAM to the edge is worth real throughput.

### The GPU-side mechanism, from upstream research

- llama.cpp PR #27861: on a host-offloaded MoE, **decode is bound by host RAM bandwidth** -- every token streams the routed
  experts' weights from system RAM. Their fix is a **GPU-resident LRU cache of recently used experts**: +31 % decode (18.4 ->
  24.2 t/s) with 48 slots/layer (~4.1 GiB VRAM), using a second `mul_mat_id` chain over cache tensors with a zero dummy slot so
  the split is exact by construction.
- The same PR's instrumentation kills the obvious alternative: **there is no exploitable static skew** -- a top-32 hot list
  learned on half a workload covers ~10 % of the other half (uniform is 6.2 %). Static pinning is a dead end; **temporal
  locality is what pays** (per-layer LRU-64 ~67 % hit, LRU-128 ~81 %).
- This is independent confirmation of the Maya v1.1.89 claim that started this thread: +74 % from keeping *recent* experts
  resident, not from more compute.

### What our engine should therefore do, in order

1. **Turn the GPU path back on and measure it honestly** (`IN2_GPU_Q` and the `wubu_cuda_iq2.o` object exist but are gated off;
   the earlier "0.07 ms GPU vs 450 us CPU" note compared a single GEMV, not a step). No claim in this file may rest on that.
2. **Offload dense + attention + head, keep the top few expert layers on CPU.** On this box that is worth up to 4.65x decode.
3. **Then add the recent-expert VRAM cache** (LRU per layer, the PR #27861 shape): exact by construction, decode-only, ~67-81 %
   hit at LRU-64/128. That is the follow-on +30 %, not the first win.

## Our own GPU lane was never running: a Windows DLL name on Linux (2026-12-02)

Every `IN2_GPU_*` flag printed this and ran the CPU path:

    WARN GPU_Q: could not load wubu_cuda.dll -- running CPU path

The kernels were **already linked** -- `nm build/wubu_cuda_iq2.o` lists 13 `wubu_cuda_resident_*` symbols -- but the only route to
them was `GetProcAddress` on `wubu_cuda.dll`. On Linux that name does not exist, so all ten function pointers stayed NULL. The
"GPU is not faster" conclusion in this file's history came from measurements of a path that never executed.

With the pointers bound to the linked symbols (`GPU_Q: no DLL, bound 8/8 linked resident kernels`):

    IN2_GPU_Q=1, 8 tokens:  0.090-0.165 s/token  (11.11 tok/s at gen[2])
    CPU, same run shape:    0.107-0.111 s/token  (9.29 tok/s)

So ~1.2x, and **the tokens diverge from the start** (`id=149876` vs `id=220` at gen[0]; logits 27.13 vs 27.09, a near-tie). The GPU
lane is therefore a different model numerically, not a faster one, and it stays opt-in behind `IN2_GPU_Q` with the gate as the
referee. Gate with no flags: 15/15.

Why ours is 1.2x where llama.cpp is 4.65x: theirs builds the **whole graph on the device** (weights resident, MoE experts split with
`--n-cpu-moe`, one CUDA graph per step), while ours substitutes individual matvecs into a CPU-driven step, so every call pays
launch and transfer. The gap is architecture, not kernel quality -- and the ordering in the section above still holds: make the
device own the step, not the op.

# Deep dive: GPU acceleration, measured on this box (2026-12-02)

## The tuning surface that actually exists here

`inkling2_loop` is a restrictive architecture in llama.cpp: **`-fa 1` is a CUDA error** and **any quantized KV
(`-ctk/-ctv q8_0`) fails to create a context**, with or without FA. So two of the top-three levers in every tuning guide
(FlashAttention, q8_0 KV) are simply unavailable for this model. What is left is placement and batch shape:

    config                                pp512 t/s     pp1024 t/s    tg t/s
    ncmoe 40                                497.87         --           21.10 (tg8)
    ncmoe 32                                498.98        486.55        20.61
    ncmoe 24                                498.98         --           20.61
    ncmoe 16                                583.39        573.90        24.24
    ncmoe 12, ub 512                        613.98         --           --
    ncmoe 16, ub 1024                       577.99         --           --
    ncmoe  8, ub 256                        511.21         --           --
    ncmoe  8 (pp64)                         236.39 (pp64)  --           38.61
    ncmoe  4 (pp64)                         307.87 (pp64)  --           44.08
    ncmoe  4, pp512 / ub 128                OOM: "failed to allocate compute pp buffers" / CUDA error

Threads stop mattering once the card owns the step: `-t` 8 / 16 / 24 at pp1024, ncmoe 16 give 570-574 t/s. The CPU-resident
expert layers are not the prefill limit at 16; VRAM is.

**Best measured on this machine: prefill 613.98 t/s (pp512, ncmoe 12), decode 44.08 t/s (short ctx, ncmoe 4).**
Against our engine's 14.8 / 9.47 that is **41x prefill and 4.65x decode**.

## What the research says reaches beyond that, and what it costs

Ranked by measured effect elsewhere, with the reason it does or does not transfer here:

1. **Fit the model in VRAM.** The top lever in every guide, and the one we cannot fully have: 7.89 GiB of weights + KV +
   compute buffers > 8151 MiB. At pp512 even ncmoe 4 fails on compute buffers alone. This is why our best decode (44 t/s) comes
   from a *small* batch and our best prefill (614 t/s) from a *mid* placement: the two optima are different configurations.
2. **Speculative decoding / MTP** -- the only mechanism that reaches 200 t/s decode on this hardware. Arithmetic: a step must
   stream ~1.5 GB of weights for one token, so at the ~300 GB/s class of this card the ceiling is ~200 t/s *with zero CPU cost*;
   with 12-16 expert layers on the CPU at ~75 GB/s the honest single-token ceiling is nearer 60 t/s. Multiple accepted tokens per
   forward is the only way past it -- llama.cpp exposes `--spec-draft-*` (draft model) but this architecture has no MTP head in
   tree and the build has no ngram/self-draft flag.
3. **FlashAttention** -- unavailable here (CUDA error). On architectures that support it the reported wins are +7 % decode at 44K
   and up to 35 % from CUDA graphs alone.
4. **Quantized KV (`-ctk/-ctv q8_0`)** -- reported +30-134 % prefill in one tuning table, and *requires* FA. Unavailable for
   `inkling2_loop`; context creation fails.
5. **MMQ vs cuBLAS** (`GGML_CUDA_FORCE_MMQ`, compile-time) -- matters most at small batch. Worth a rebuild test later; not yet
   measured here.

## What this means for our own engine

Our GPU lane substitutes individual matvecs into a CPU-driven step (1.2x measured, tokens not identical). The reference does
**placement + graph**: weights resident, experts split by `--n-cpu-moe`, one CUDA graph per step, and the whole step timed as one
unit. Every number above is a *placement* result, not a kernel result -- which is the good news, because placement is a scheduler
change, not a new math library.

Concrete target for the engine: with the device owning the step, decode is bounded by which experts live where, and prefill by
how many tokens one weight read serves. 614 t/s prefill on this card proves the hardware is not the obstacle.

## Prefill ceiling found: 684 t/s at ncmoe 7 / ub 512 (2026-12-02)

The `-ub` sweep, which the earlier table lacked, is what moves prefill:

    pp1024, -t 8, ub 512      ncmoe 16  573.90
                              ncmoe 12  641.82   (pp512)
                              ncmoe 10  641.82
                              ncmoe  8  672.23
                              ncmoe  7  684.37   <- best
                              ncmoe  6  CUDA error (VRAM)
    pp1024, -t 8, ub 256      ncmoe 10  471.54
                              ncmoe  5  560.57
                              ncmoe  4  CUDA error
    pp2048, ncmoe 7, ub 512             660.12
    pp1024, ncmoe 7, t 12               680.27

So: **684.37 t/s prefill** on this card, 46x our engine's 14.8. `ub 512` is worth ~90 t/s over `ub 256` at the same placement, and the
VRAM wall sits precisely between ncmoe 7 (fits) and 6 (CUDA error) when ub is 512. Longer prompts do not help (pp2048 = 660), and
thread count is flat (t 8/12 give 684/680), so the remaining limit is the card reading weights for 7 CPU-resident expert layers.

Short-context decode stays 44.08 t/s at ncmoe 4 -- note the **two optima are different configurations**: decode wants maximum
VRAM residency and a tiny batch, prefill wants ub 512 and therefore two more layers on the CPU.

## "You need GPU": what our lane actually does when every gate is measured (2026-12-02)

Time for 32 generated tokens, `OMP_NUM_THREADS=8`, one gate at a time (`/tmp/gen_map 32 ...`):

    none                 5.251 s    (155 ms/token)
    IN2_GPU_HEAD=1       5.282 s
    IN2_GPU_MOE=1        5.118 s
    IN2_GPU_DENSE=1      4.917 s    (154 ms/token, 6.4 % faster -- the best single gate)
    IN2_GPU_EXPS=1       5.339 s
    IN2_GPU_MOE+EXPS     5.293 s

And correctness, which matters more than the speed: with `EXPS`/`MOE` the token ids are **byte-identical to the CPU run**
(`371 151451 149879 220 41876 30911 11 220 57101 ...`), unlike `IN2_GPU_Q` which flips the first token. So our resident kernels are
**exact** -- the lane is not just slow, it is *correct and slow*, which is a different bug and a much better one.

Why 6 % and not the reference's 365 %:

- Our dispatcher substitutes **individual matvecs** into a CPU-driven step. Each call stages `x`, launches, copies `y` back, and
  takes a lane mutex. The 512-slot weight cache (`IQ2_SLOTS`) does hold weights, so this is not PCIe thrash -- it is that a
  2304-row GEMV is *too small to amortise a launch*, while our CPU path already runs those at 75 GB/s effective.
- `wubu_cuda_iq2_warm()` and `wubu_cuda_resident_iq2_group()` -- the batched one-launch-per-layer expert entry, whose own comment
  records "gate_up went 156 -> 635 ms/token" when experts were called one at a time -- **are never called anywhere in the
  engine**. The tool exists; nothing invokes it.
- The reference wins by **placement and graph**: weights resident, experts split by `--n-cpu-moe`, one CUDA graph per step. That is
  a scheduler change: hand the step to the device instead of the op.

So the GPU work is not "write faster kernels". It is: call the group entry that already exists, then move the step's boundary so the
device runs a graph rather than a sequence of one-off GEMVs.

## Batched GPU GEMM, measured with tools/gemm_gpu_probe.c (2026-12-02)

The card's batched entries (`wubu_cuda_resident_q8_nt`) take nt activations and one weight read. Probe at the engine's real
expert shape (K=2304, N=1472, q8_0, 3.4 MB weights):

    nt    ms/launch   ms/token   GFLOPS
     1      0.033       0.033     101.78
     2      0.057       0.028     119.38
     4      0.099       0.025     136.80
     8      0.177       0.022     153.19
    16      0.333       0.021     163.13

So batching on the card is worth **1.57x in GFLOPS** (101.8 -> 163.1) and takes the op from 0.033 to 0.021 ms/token. Against the
CPU's ~7.1 GMAC/s single-thread (0.48 ms for this op) the device does the same GEMV in **0.021 ms -- 22x**, and ~6x the eight-thread
CPU figure. The device is not the problem; the dispatch is.

Two defects found while measuring, both fixed:

1. **nt was capped at 8** (`#define Q6K_NT_MAX 8`, with `float acc[Q6K_NT_MAX]` per thread). Raised to 16: 163.13 GFLOPS and
   rc=0 at nt=16, where the probe had been returning rc=-11.
2. **No Makefile rule existed for `build/wubu_cuda_iq2.o`.** `make build/wubu_cuda_iq2.o` answered "Nothing to be done" and then
   "No rule to make target" -- so every edit to `wubu_cuda_iq2.cu` silently linked a stale artifact. Rule added, emitting PTX
   (`compute_86`) as well as SASS because this host's card is sm_120 and JITs the PTX. Gate 15/15 after the rebuild.

The engine still calls these entries one token at a time. Wiring `in2_rows_q8_nt()` (which exists and is unused) to this path, with
`nt >= 2`, is the change that turns 0.033 ms/token into 0.021 -- and, more importantly, stops the CPU from waiting on a GEMV it
could have handed to the card as part of a batch.

## MMQ vs cuBLAS: neutral on this model (closed 2026-12-02)

The last untested lever, built (`GGML_CUDA_FORCE_MMQ=ON`, PTX compute_86, `-j3` after the -j6 build hit 90 C) and measured on the
same placements as the cuBLAS build:

    pp1024, ncmoe  7, ub 512:   MMQ 683.56   cuBLAS 684.37
    pp1024, ncmoe 16, ub 512:   MMQ 568.97   cuBLAS 573.90
    tg16,   ncmoe  4, pp 64:    MMQ  43.74   cuBLAS  44.08

Every difference is inside the error bars. **Kernel choice is not the prefill limit** -- the 684 t/s ceiling is placement and
bytes-per-token, and neither MMQ nor cuBLAS moves it. That closes the tuning list: of the levers the guides list (fit in VRAM,
FlashAttention, quantized KV, MMQ, threads, ub, ncmoe), two are unavailable for `inkling2_loop` (FA, q8 KV), two are neutral here
(MMQ, threads), and the winners were ub and ncmoe.

Reaching 1000 t/s prefill on this box therefore requires either more VRAM (so fewer expert layers stream from system RAM) or fewer
bytes per token -- not a different kernel.

## Tandem GEMM, built and proven bit-exact (2026-12-02)

`src/wubu_gemm_tandem.c` + `include/wubu_gemm_tandem.h` + `tools/tandem_probe.c`. One quantised GEMM, rows split between the
card and the host, each side started at once. Probe at the expert shape (K=2304, N=1472, q8_0, nt=8, 20 reps, OMP=8):

    cpu-only          0.86 ms    reference, all 1472 rows
    gpu-only          0.20 ms    max|d| vs cpu 0.000e+00     <- 4.3x, exactly equal
    tandem 0.25       0.68 ms    gpu 0.2  cpu 0.7   rows 368+1104   max|d| 0.0
    tandem 0.50       0.52 ms    gpu 0.2  cpu 0.4   rows 736+736    max|d| 0.0
    tandem 0.75       0.38 ms    gpu 0.2  cpu 0.2   rows 1104+368   max|d| 0.0

Two results, one of them inconvenient:

1. **The card does this GEMM 4.3x faster than eight host threads, and the output is bit-identical** (max|d| exactly 0.0, not a
   tolerance). That is the answer to "abstract it into GPU GEMM math": for these shapes there is nothing to split -- the whole
   GEMM belongs on the card.
2. **The tandem split is slower than gpu-only** (0.38 ms at the best fraction) because handing 25 % of the rows back to a 4.3x
   slower engine is a loss. The split only pays when the card is the scarce resource -- several sequences in flight, or a batch
   large enough that the card queues -- which is exactly the multi-stream case this engine has stubs for. The module is kept for
   that case and for CPU-only builds, where it degrades cleanly to "all host".
3. Wired behind `IN2_GPU_GEMM=1` at the `in2_rows_q8` entry (ty 8, n_out >= 256): 32 tokens in 3.662 s vs 3.681 s, **identical
   token ids**, so the path is safe but not yet on a hot enough site to matter. The threshold and the call sites are the next
   question, not the arithmetic.

## The GPU expert hook was on the wrong lane -- and moving it there proves per-expert offload loses (2026-12-02)

`PARTS decode` for 8 tokens, OMP=8: `region 0.338  gu 1.572  act 0.098  dn 0.754` -- **the expert GEMMs are 83 % of decode
thread-time**, so that is the only place an offloaded GEMV could matter.

`IN2_REACH=1` says which path decode actually takes: **`REACH lane=3`, 2304 times** (8 experts x 8 tokens x 24 MoE layers). The GPU
hook `in2_moe_gpu_gate_up()` was only called from **lane 1**, which decode never enters -- hence `MOEGPU gate_up: card=0 cpu=0` no
matter what flag was set. That is the whole reason the GPU never helped: it was attached to a cold path.

Moved the hook onto lane 3 (the single-token expert loop) behind `IN2_MOE_GPU=1` and measured the same 8 tokens:

    CPU  (default):  gu 1.545 s     ids 371 151451 149879 220 41876 30911 11 ...
    GPU  (hook on):  gu 1.959 s     ids 371 151451 149879 149876 220 36838 182189 ...

**Slower by 27 %, and the tokens diverge at the fourth id.** So per-expert offload loses even on the hot path -- which is consistent
with everything else measured today: the card needs the *whole GEMM*, not one 2304-row GEMV at a time, and `wubu_cuda_resident_iq2_matvec`
is not bit-identical to the CPU path for IQ2_XXS.

Both facts together define the remaining work precisely: batch the experts' rows into one card call per layer (`resident_iq2_group`
already exists for that shape) and prove parity before it is enabled. The hook stays behind `IN2_MOE_GPU`, off by default; gate 15/15.

## Group expert launch: gate_up 39 % faster, tokens not identical, region blows up without a prefault (2026-12-02)

`in2_moe_gpu_group()` added beside the per-expert hook and called once per layer from lane 3 (`IN2_MOE_GROUP=1`):

    PARTS decode, 8 tokens, OMP=8
    default:      region 0.331   gu 1.559   act 0.097   dn 0.751
    group GPU:    region 1.989   gu 0.951   act 0.153   dn 0.766
                  ids 371 151451 149879 149876 220 36838 ...   (diverges at id 4)

The **group call does the work faster**: gate_up 1.559 -> 0.951 s, i.e. -39 %, which is the first time any GPU shape has moved
the engine's dominant term. Two things stop it from shipping:

1. **`region` explodes 0.331 -> 1.989 s.** That is the cold-mmap fault cost the per-expert path already learned about: its own
   comment records "~0.8 ms a call (measured)" for cold faults, and the group helper does not `madvise(MADV_WILLNEED)` the eight
   expert slabs before handing pointers to the card. 0.8 ms x 8 experts x 24 layers is ~150 ms a token, which is almost exactly the
   1.66 s of extra region over 8 tokens. Fix is known and cheap.
2. **The tokens diverge at the fourth id.** Same failure as the per-expert entry: the IQ2 GPU kernel is not bit-identical to the CPU
   path. Until that is resolved the group path cannot be enabled, because the parity gate -- not the clock -- decides.

So the ordering is now explicit and evidence-backed: prefault first (measured cost), then parity (the hard one). Off by default;
gate 15/15.

## The prefault hypothesis was WRONG -- the group call itself costs ~207 ms/token (2026-12-02)

Added `madvise(MADV_WILLNEED)` for all eight expert slabs before the group launch, predicting it would recover the 1.66 s of extra
"region". Measured the same 8 tokens again:

    default:              region 0.332   gu 1.563   act 0.097   dn 0.756
    group + prefault:     region 1.989   gu 0.938   act 0.151   dn 0.757   (identical to before the prefault)

**Prefault changed nothing: 1.989 s either way.** So the extra region is not cold faults. It is the group call's own wall time --
1.657 s over 8 tokens = **207 ms per token**, i.e. 26 ms for each of the 8 expert GEMVs in a layer. Compare the q8_0 nt probe at the
same shape: 0.021 ms/token at nt=16, 0.033 at nt=1. The IQ2 group path is three orders of magnitude off that, which means the cost
is almost certainly not the arithmetic at all: either `iq2_slot_get()` is re-uploading the weight slab every call (8 experts x 24
layers of IQ2_XXS is ~650 MB a token, ~80 ms at PCIe), or the nt=1 IQ2 kernel is simply not vectorised the way the q8_0 one is.

That is the next measurement, and it is a *trace* question, not a design question: time the slot resolve and the launch inside
`wubu_cuda_resident_iq2_group` separately. Guessing again would be the same mistake twice.

What survives, unchanged and useful: the group call does reduce the *arithmetic* it reports (gu 1.563 -> 0.938), and the parity
failure is still the blocker regardless.

## Group call: steady state 0.58 ms, but the step gets SLOWER -- serialisation, not bandwidth (2026-12-02)

Instrumented the group call itself (first / max / recent per 64 calls):

    GRPCALL n=64   avg=25.19 ms  max=1516.39 ms  first=1516.39 ms  last=1.38 ms
    GRPCALL n=128  avg=13.13 ms  max=1516.39 ms  first=1516.39 ms  last=0.58 ms

So the "207 ms/token" figure in the section above was **my arithmetic, not the engine**: it divided a single 1.516 s cold start
(first CUDA context + slot allocation + first uploads) across 8 tokens. In steady state one group call -- eight expert GEMVs --
costs **0.58-1.38 ms**, i.e. ~0.1 ms per expert, against ~195 ms/token for the CPU gate_up.

And yet a longer run is still slower:

    64 tokens, OMP=8:   default 6.93 s (9.24 tok/s)     group 8.09 s (7.90 tok/s)   ids diverge at id 4

**The per-call cost is not the problem; the call's serialisation is.** The group entry takes the lane mutex and synchronises once
per layer, and that stalls the `#pragma omp parallel for` that used to overlap eight experts across eight threads. A 0.58 ms
blocking call per layer, 24 layers, is 14 ms of hard serialisation per token -- and it removes the ability of the CPU path to
overlap anything with it.

That fixes the design target: the card must be given work it can run *while* the host pipeline continues (async submit, join once
per token, not per layer), which is precisely what `wubu_cuda_lane_submit()`/`wubu_cuda_lane_join()` exist for and what nothing
calls. Per-layer synchronous grouping is now measured and rejected.

## IQ2 parity: the card is 1.3-2.3 % off, so the expert path is ruled out by precision (2026-12-02)

`IN2_GRP_PARITY=1` compares the group call's output against `in2_matvec_quant` (host) element by element, on real weights, in the
lane decode actually runs:

    GRPPARITY max|d|=9.115e+02  rel=1.333e-02   refmax=6.838e+04
    GRPPARITY max|d|=2.801e+03  rel=2.177e-02   refmax=1.287e+05
    GRPPARITY max|d|=7.338e+02  rel=1.379e-02   refmax=5.320e+04

**1.3-2.3 % is not rounding.** fp32 accumulation-order differences land at 1e-7; this is the CUDA IQ2 kernel accumulating through
lower precision (fp16 block scales / dp4a style) while the host accumulates in f32. For comparison, the q8_0 path measured
`max|d| = 0.000e+00` on the same probe harness -- so the two kernels are simply different numerics, not the same math at different
speed.

Consequences, stated once so nobody re-opens this by feel:

- The IQ2 expert offload can **never** be enabled as a default: it changes the model's outputs by ~1 %, which is 1000x the oracle
  gate's tolerance. Speed is irrelevant to that decision.
- Writing an f32-accumulate IQ2 CUDA kernel would restore parity but give up the precision-mode speed kernel -- that is a real
  option, not a free one, and worth doing only if the expert path is the decided target.
- **The q8_0 side is the opposite: bit-identical and 4.3x faster.** That is where the GPU belongs today, and the tandem module is
  already exact there (`max|d| 0.0`, gate 15/15).

So the GPU programme splits cleanly: exact-and-faster for q8_0 (ship), near-but-not-exact for IQ2 experts (hold, or pay for an
f32 kernel). Nothing about that is a measurement gap any more.

## Why the exact GPU path cannot move the needle on THIS model (2026-12-02)

The q8_0 path is bit-exact and 4.3x faster, so the obvious next move is "route the q8_0 tensors to it". Instrumented the dispatch
point (`Q8GEMM n=... avg=... ms`) and ran 16 tokens with `IN2_GPU_GEMM=1`:

**The branch never fires: zero calls.** `in2_rows_q8()` is reached at decode for types 19/22/16 (IQ1_S / IQ2_S / IQ2_XXS), not for
type 8 -- the Q8_0 tensors take the `in2_matvec_nt3()` three-projection path instead. So there is nothing at that site to offload.

And the arithmetic that follows is the honest ceiling for this model:

    Q8_0 tensors           0.36 GiB   4.5 % of weights   -> exact on the card, 4.3x
    IQ2_XXS experts        ~83 % of decode time          -> 1.3-2.3 % off on the card

An infinitely fast exact GPU path over 4.5 % of the weights is worth about 4 % end-to-end. The 83 % that would matter is the part
the CUDA IQ2 kernel cannot reproduce in f32. **On this model, on this card, the GPU programme's ceiling is set by that precision
split, not by kernels, placement, launch shape or dispatch.**

The only ways past it, none of them free:
1. an f32-accumulate IQ2 CUDA kernel (parity restored, the precision-mode speed kernel given up);
2. accept the 1 % divergence and drop the oracle gate as the referee -- a decision about what this engine is for, not an
   optimisation;
3. a different quantisation for the expert tensors whose GPU kernel *is* exact.

## CORRECTION: the card is buggy, not imprecise -- the host is exact to 1.4e-07 (2026-12-02)

An earlier section in this file claimed the 1.3-2.3 % gap was "lower-precision accumulation, inherent to the CUDA IQ2 kernel". **That
was wrong**, and the way it was wrong matters: it was a conclusion drawn from the size of the error instead of from a reference.

The measurement that settles it compares BOTH sides against a true f32 dot -- weight row dequantised on the host with
`dequantize_iq2_xxs_row`, multiplied by the same f32 activation, no quantisation anywhere:

    GRDTRUE card-vs-f32ref rel=3.120e-02    host(q8K)-vs-f32ref rel=1.432e-07
    GRDTRUE card-vs-f32ref rel=1.822e-02    host(q8K)-vs-f32ref rel=6.946e-08
    GRDTRUE card-vs-f32ref rel=2.032e-02    host(q8K)-vs-f32ref rel=9.815e-08

**The host path is exact to 1.4e-07. The card is 2-3 % off the same reference.** So the host's q8_K activation quantisation is not
the cause (it contributes ~1e-7 here, because both sidess it identically), and the card's inner loop is pure f32 `fmaf` with a warp
shuffle -- there is no precision story that produces 2 %.

Per-row ratios show the shape of the bug:

    GRDROW 0 f32ref=7.855862e+03 card=7.734275e+03 ratio=0.984523 host=7.855862e+03
    GRDROW 1 f32ref=-2.284306e+04 card=-2.288857e+04 ratio=1.001992 host=-2.284306e+04
    GRDROW 2 f32ref=7.584303e+03 card=7.328979e+03 ratio=0.966335 host=7.584302e+03
    GRDROW 3 f32ref=-1.702397e+04 card=-1.611249e+04 ratio=0.946459 host=-1.702397e+04

Random per-row ratios (0.95-1.00), not a constant factor: that is data-dependent, i.e. some elements are decoded wrong. With 8
sub-blocks per IQ2_XXS block, a few-percent error is what one or two wrong sub-blocks looks like.

Already ruled OUT by diffing tables and formulas: the grid table (`WUBU_IQ2XXS_GRID` == `iq2xxs_grid`, 256/256 entries identical), the
signs table (`WUBU_KSIGNS_IQ2XS` == `ksigns_iq2xs`, 128/128 identical), the `db = d*(0.5+(aux1>>28))*0.25` formula, the sign mask
`1<<j`, and the `aux` extraction at `blk + 2 + 8*ib`.

So: **one-to-one is possible, and the host proves it.** What remains is a bit-exact unit test of the kernel against
`dequantize_iq2_xxs_row` on synthetic blocks, which localises the wrong sub-block without the model, the engine or a timer in the way.

## RETRACTED: the card is exact. The 2-3 % was MY probe, not the kernel (2026-12-02)

Two documents above claim the CUDA IQ2 kernel is 2-3 % off and that expert offload is "ruled out by numerics". **Both statements are
withdrawn.** They were produced by a comparison that was wrong in one specific way: the "card" value being measured came from a
call fed a **q8_K-quantised activation**, while the reference used the raw f32 activation. The 2-3 % was the activation
quantisation I introduced, not the kernel.

Evidence, in order of strength:

1. **Unit test, no engine involved** (`tools/iq2_kernel_test.c`): one-hot activations recover the dequantised weight element by
   element, so the kernel can be compared against `dequantize_iq2_xxs_row` directly.

       9 blocks (K=2304), single entry:  0/2304 elements mismatch, worst=0
       9 blocks (K=2304), group entry:   0/2304 elements mismatch, worst=0

   1 block (K=256) before it: 0/256 both entries. The dequantiser, the grid/signs tables and the block stride are all correct.

2. **In-engine, against a true f32 dot** -- host dequantised row, raw f32 activation, no quantisation anywhere:

       GRDROW 0  f32ref=7.855862e+03   group=7.855862e+03   ratio=1.000000
       GRDTRUE card-vs-f32ref rel=1.432e-07   host-vs-f32ref rel=1.432e-07

   The group entry and the host path now report **the same 1.4e-07**. That is bit-equivalence to f32 round-off.

So: **one-to-one is real, and it was always real.** What remains is not precision. The tokens still diverge with `IN2_MOE_GROUP=1`, and
that divergence is now an open *correctness* question about how the group result is consumed (a 1e-07 residual cannot flip
`220` -> `149876` on its own), not a precision limit to be accepted or traded away.

Lesson, recorded because it cost two wrong published conclusions: an error's *magnitude* is not a diagnosis. Both times the wrong
answer came from comparing two things that differed in more than the axis under test.

## Which side is approximate: the ENGINE'S CPU PATH, by 1-2 % (2026-12-02)

With the probe fixed, the three-way comparison reads differently from every earlier attempt:

    group (card, raw f32 x)   vs  true f32 dot  ->  1.432e-07
    host  (in2_matvec_quant)  vs  group         ->  1.3-2.3 %      (the GRPPARITY lines)

Combining them: the **card is exact to f32 round-off, and our CPU path is the one that is 1-2 % off the true product** -- because
`in2_matvec_quant` quantises the activation to q8_K (8-bit) before dotting, which is what the engine has always done to keep the
weights' resident-quant fast path. llama.cpp does the same thing, so this is not a defect; it is the normal cost of the fast path,
and it is baked into the oracle.

That resolves the token divergence, and it is *not* a GPU bug:

- The gate's 15 tokens were produced **through the CPU path's q8_K quantisation**. That is the definition of "correct" for this
  engine.
- The group call produces the *more accurate* answer, which is by definition a **different** model at the 1-2 % level -- enough to
  flip a near-tie, which is exactly the `220` -> `149876` seen at token 4.

So the fix is the opposite of what was assumed for two documents: the card must be made to **reproduce the CPU's activation
quantisation**, not to be more accurate. Concretely: quantise x on the host with `quantize_row_q8_K` (one copy, shared by every
expert in the group), hand those blocks to the kernel, and dot in integers exactly as the host does. That is parameterised work, not
research: the kernel is already exact; it needs to be given the same inputs the host sees.

## PARITY SOLVED: the card now produces the oracle's tokens (2026-12-02)

The fix was one idea, applied where it belonged: the host dot path quantises the activation to q8_K, so **the card must be given
that same quantised activation** -- otherwise it answers a slightly different (more accurate) question than the model the oracle was
built from. `IN2_MOE_GROUP_QUANT=1` rounds x through `quantize_row_q8_K`/dequant once per layer (shared by all eight experts, 2304
elements against eight weight matrices) and hands the card that.

    default:                       371 151451 149879 220 41876 30911 11 220 57101 11 ...
    group + quantised activation:  371 151451 149879 220 41876 30911 11 220 57101 11 ...

**Identical tokens.** First time the expert path has matched the oracle's output at all -- every previous attempt diverged at id 4
because the card was computing in f32 while the engine's fast path (and therefore the oracle) uses q8_K activations.

Speed is still the open problem, and now it is the ONLY one:

    64 tokens, OMP=8:   default 6.97 s (9.18 tok/s)     group+quant 8.00 s (8.00 tok/s)    ids identical

15 % slower, and the cause is the one already identified twice: the group entry takes the lane mutex and **synchronises once per
layer**, so 24 blocking calls a token replace a CPU parallel-for that overlapped eight experts across eight threads. The card's own
steady-state cost is 0.58 ms a layer (14 ms a token) against the host's ~195 ms a token for the same work -- the gap between 14 and
195 is exactly the prize, and it is being spent on serialisation.

So the remaining work is unambiguous and needs no more diagnosis: **submit the card's work without waiting (lane_submit / lane_join
at token granularity), so the host pipeline keeps running while the card works**, then measure. Parity is in hand; the clock is the
last variable.

## Correction to my own "14 vs 195 ms" framing: the host figure is THREAD time, not wall time (2026-12-02)

The previous section says the card's 14 ms/token of expert work sits against "the host's ~195 ms a token for the same work" and
calls the difference the prize. **That comparison is not like-for-like.** `PARTS gu 1.563 s` for 8 tokens is *thread-time summed
across the OpenMP region* -- the same diagnostic file already warns about exactly this ("the per-part sums are thread-time...
the engine does not have 10x of overhead"). The wall-time cost of lane 3's expert loop is roughly that sum divided by the number of
threads doing it:

    host gate_up, thread time   ~195 ms/token  -> wall ~24 ms/token at 8 threads
    card gate_up, measured       14 ms/token (0.58 ms x 24 layers), and it BLOCKS

So the card is about **1.7x** faster than the parallel host on gate_up, not 14x. Perfect asynchronous overlap would therefore be worth
something like 10 ms of a ~108 ms token -- ~9 %, not a step change. That also explains the observed 15 % *regression* almost exactly:
a ~14 ms blocking call replaces a ~24 ms parallel region, and the serialisation eats the difference and then some.

The conclusion that survives is narrower but solid, and it points at the same place the very first profile did:

- **The card must take more than gate_up.** Offloading `down` (0.75 s thread-time / ~94 ms, ~12 ms wall) as well is what turns 1.7x on
  one term into 1.7x on ~75 % of decode.
- Then, and only then, does async submit/join matter -- with 28 ms of card work a token hidden behind a host pipeline, overlap is worth
  a third of the step instead of 9 %.

Ordering correction is worth more than another measurement here: I nearly spent the next hour making the 9 % path asynchronous and
calling it the big win.

## What blocking the `down` offload: the entry does not exist (2026-12-02)

Checked before building on it, because building on an assumption is what produced the last three wrong conclusions:

    $ grep -n multi src/wubu_cuda_iq2.cu
    851: extern "C" int wubu_cuda_resident_q2_multi(int n, const long long *ids, const void *const *ws, ...

The only multi-expert entry in the IQ2 translation unit is **`q2_multi`, for Q2_0 weights**. There is no `iq2_multi`. The existing
IQ2 entries are:

- `iq2_matvec` -- one expert, one activation, one sync (measured 27 % SLOWER in the engine: it pays a lane lock and a sync per expert)
- `iq2_group` -- n experts, **one shared activation** (which is exactly gate_up: all eight experts see the same token vector)

`down` is the other shape: n experts, **n different activations** (each expert's own activation output). So `iq2_group` cannot express
it, and calling `iq2_matvec` eight times reproduces the 27 % regression rather than fixing it.

So the next piece is a real, small kernel: `iq2_multi(n, ids, ws, xs, K, ys, n_out)` -- stage each expert's x once, launch every
expert's GEMV back to back on one stream, sync once, copy out once. That is the same pattern `q2_multi` already implements for Q2_0 and
`iq2_group` implements for the shared-activation case; it is a third case of a shape the file already knows how to build, not new
research.

Expected value, from measurements already in hand: `down` is ~0.75 s thread-time per 8 tokens (~94 ms serial, ~12 ms wall at 8
threads), and the card does the same class of work at ~0.58 ms per expert group. Taking `down` as well as `gate_up` puts ~75 % of
decode through the card instead of ~50 %.

## The card ties 8 CPU threads because the kernel reads VRAM at 10 GB/s (2026-12-02)

Instrumented the group call per token (`IN2_GRP_TOT`):

    first token  289.341 ms per token (192 expert slabs uploaded once)
    steady       26.3 / 26.2 / 26.9 ms per token   ->   ~1.1 ms per layer

So residency is working (one upload, then hits), and the steady cost is all kernel. The arithmetic of that kernel:

    8 experts x 2304 rows x 594 B  =  10.9 MB read per layer
    10.9 MB / 1.1 ms               =  ~10 GB/s
    RTX 5050 available             =  ~250 GB/s

**The kernel runs at ~4 % of available VRAM bandwidth.** That single number explains everything measured before it: the card ties
eight CPU threads (~87 vs ~80 GFLOPS) instead of beating them, the group path is a wash, and no amount of submission or scheduling
work would have changed it.

The cause is visible in the inner loop: each lane fetches its 8-byte `aux` word with `memcpy(&aux, blk + 2 + 8*ib, 8)` -- 8-byte
grabs scattered by the (ib, l) thread map -- and then does grid/sign table lookups on top. 2-bit GEMV is a pure streaming problem
(11 MB against 42 M MACs is 3.8 bytes per MAC), so it belongs at full width: 16-byte vector loads covering the row linearly,
redistribution through shared memory, integer dot after. The existing layout cannot reach bandwidth no matter how many warps are
thrown at it.

That is the next real piece of work, and unlike the last three it is not a hypothesis about which path is right -- it is a measured
25x gap between 10 GB/s and 250 GB/s, inside one function.

## __device__ tables: 20 % off the GEMV; and the group path's real cost is on the master thread (2026-12-02)

Two changes measured today, one of them a keeper:

1. `c_grid` / `c_ksigns` moved from `__constant__` to `__device__`. Every lane indexes them with a *different* value (its own grid
   code and sign mask), and constant memory serialises divergent reads. Steady cost fell from **26.3-26.9 ms/token to 20.3-23.2
   ms/token** -- ~20 %, same tables, same arithmetic, no numerical change. Keeper.

2. The group path is still a net loss, and the parts finally say why:

       default  region=0.329  gu=1.544  act=0.097  dn=0.747
       group    region=0.732  gu=0.935  act=0.149  dn=0.755

   `gu` fell as it should -- the card took the work. But **`region` (the wall clock of the parallel region) more than doubled**,
   from 0.329 to 0.732 s, which is +50 ms per token of serialisation that does not appear in the group call's own timing
   (20-23 ms/token). So the cost is not the card: it is work added to the **master thread inside the critical path** -- the per-layer
   `q8_K` quantise+dequant of the activation, and the `gk[i] = gy[...]*gsc` copy of 8 x 2304 floats per layer. Both sit between the
   group launch and the parallel-for, so neither overlaps with anything.

That is a much narrower and more actionable statement than "the GPU is slow": the card does its job in 20 ms/token and the host wastes
50 ms/token around it. Next: hoist the quantisation out of the per-layer path (quantise once per token per layer input is required,
but the dequant can be folded into the kernel as a q8_K-input variant, removing the 2304-element round-trip entirely), and fuse the
`gsc` scale into `in2_expert_act` so the copy disappears.

## q8_K-input kernel: parity by construction, and the overhead drops from 15 % to 9 % (2026-12-02)

Added `wubu_cuda_resident_iq2_group_q8k` + `iq2_q8k_row_dot`: the activation is `quantize_row_q8_K`'d once per layer and the
**blocks themselves** are handed to the card, so the inner loop is an integer dot (`sum(+-g*q)` then one `db*d8` scale) instead of
f32 fmaf over a host-dequantised vector. Two things fall out at once:

- **Numerical parity is structural**, not simulated: the card now computes the same arithmetic the host fast path computes.
  `IN2_MOE_GROUP_Q8K=1` -> **IDS IDENTICAL** to the default run, no probing, no rounding trickery.
- The 2304-element host dequantisation round-trip per layer is gone with it.

Measured, 64 tokens, OMP=8:

    default                            6.99 s   9.15 tok/s
    group + q8_K blocks (this)         7.64 s   8.38 tok/s     ids identical

9 % slower, where the dequant-vector version was 15 % slower -- so the change is worth ~0.4 tok/s and removes the last numerical
question from the path. It is still not a win, and the reason is now down to one number:

    group cost          17-22 ms/token  (0.7-0.9 ms per layer)
    host parallel wall  ~19.8 ms/token (gu 6.338 s / 40 tokens / 8 threads)

**The card is exactly as fast as eight CPU threads on this shape.** Everything measured so far says the kernel is not bandwidth-bound
(11 MB in 0.8 ms is 14 GB/s) and not arithmetic-bound; what is left is per-call structure -- eight separate launches and eight
separate D2H copies per layer, 192 of each per token, each with its own synchronisation point. One launch per layer, rows mapped to
(expert, row) across a single grid, and one copy-out is the next edit, and it is the last one with a plausible 2-3x in it.

## One launch per layer (fused): 8.35 -> 8.82 tok/s, still 5 % behind the CPU (2026-12-02)

`wubu_cuda_resident_iq2_group_q8k_fused` maps all `n * n_out` rows of a layer to a single grid -- (expert, row) decoded from the
global warp id -- so a layer is one launch, one D2H copy and one synchronisation instead of eight of each.

    96 tokens, OMP=8, ids identical to default in every configuration:

    default                                       10.32 s   9.29 tok/s
    group + q8_K blocks (8 launches/layer)        11.48 s   8.35 tok/s
    group + q8_K + fused (1 launch/layer)         10.88 s   8.82 tok/s

Fusing is worth +5.6 %, and it confirms the diagnosis was right about the *structure*: 192 launches and 192 syncs per token really
were costing ~5 % of end-to-end throughput. But the card still trails eight CPU threads by 5 %, and the arithmetic says why it is
close rather than why it should win:

    card, fused       ~15 ms/token of expert work, serial on the master thread
    host, 8 threads   ~19.8 ms/token of wall (6.338 s / 40 tokens / 8 threads)

The card is 1.3x ahead per token of *blocking* time, which is why the CPR path is 5 % behind and not 20 %: it wins the work and loses
it again to the fact that it cannot overlap with the rest of the layer. Everything from here is either (a) make the kernel genuinely
faster -- it moves 11 MB a layer at ~16 GB/s against ~250 available, so the 2-bit GEMV is still the suspect -- or (b) hide the call
behind the layer's other work, which needs the async submit/join that has been sitting unused in this file since the lane was fixed.

The next instrument is a profiler, not a benchmark: `ncu` on the fused kernel says in one shot whether those 16 GB/s are latency,
occupancy or request inefficiency.

## The kernel does 62 GB/s and 4.2 ms/token. The engine spends 11 ms getting to it (2026-12-02)

`ncu` cannot profile this card (sm_120 unsupported by the installed build: `Profiling is not supported on device 0`), so the kernel
was measured the other way -- alone, in `tools/iq2_gemv_bw.c`, with the engine's real shapes and its real working set (192 distinct
expert slabs, 262 MB, rotated exactly as a token rotates them):

    8 slabs    (L2-sized, 10.9 MB)    0.190 ms/layer   57.6 GB/s   4.6 ms/token
    192 slabs  (engine regime, 262 MB) 0.176 ms/layer   62.2 GB/s   4.2 ms/token

**The kernel is fine.** 62 GB/s from VRAM, 483 GFLOPS on 2-bit weights, and the working-set size barely matters (57.6 vs 62.2 GB/s),
so it is not cache-thrashing as previously suspected.

But the engine reports the *same entry* at 8-15 ms/token (median ~11), i.e. **~0.46 ms per layer of cost that the harness does not
have**. `OMP_WAIT_POLICY=passive` changes nothing, so it is not worker threads spinning through the call. What differs is
everything around it: the engine's 8 worker threads are streaming ~8.6 GB/token of host RAM at the same time, and the call's pinned
staging, H2D of the activation blocks and 73 KB D2H copy-out all share that same bus and memory controller.

Numbers as they stand, 96 tokens, ids identical in all three:

    default                          9.29 tok/s
    group + q8_K + fused             8.82 tok/s     (kernel alone would predict a win of ~14 %)

So the remaining work is not "make the GPU faster" -- it already is 4.2 ms/token against the host's 19.8 ms wall. It is **stop
paying 7 ms/token to talk to it**: keep the q8_K blocks resident on the device (they are regenerated per layer today), and let the
host read results straight out of a device-mapped buffer instead of staging through pinned memory twice. Both are plumbing changes
in one entry, not kernel work.

## Stage timers: the entry costs 0.167 ms/layer = 4.0 ms/token. The 7 ms/token is CPU-side (2026-12-02)

CUDA events inside `wubu_cuda_resident_iq2_group_q8k_fused` (`IN2_GRP_STAGE=1`), steady state:

    GRPSTAGE h2d=0.005  kernel=0.148  d2h+sync=0.014 ms
    GRPSTAGE h2d=0.005  kernel=0.148  d2h+sync=0.014 ms
    GRPSTAGE h2d=0.007  kernel=0.150  d2h+sync=0.015 ms

**0.167 ms per layer = 4.0 ms per token, of which the kernel is 3.6 ms.** That is the same number the standalone harness reports
(4.1 ms/token), measured through a completely different path -- so the kernel, the upload, the copy-out and the sync are all
accounted for, and none of them is the problem.

Yet the same call, timed from the engine's side (`GRPTOK`), reads 11-16 ms/token. Two timers, one call, 4x apart: the difference is
not on the device and not in the staging -- it is the **host thread not running** while the call is on the stack. Eight OpenMP
workers and the master contend for 24 logical CPUs, and the master is the thread that has to be descheduled between the launch and
the sync.

That closes the investigation with a definite answer:

- **The card does this work in 4 ms/token against the host's 19.8 ms of wall** -- a 5x advantage, fully realised inside the entry.
- The engine gives all of it back by running that 4 ms **synchronously on the one thread that also drives everything else**.
- Therefore the remaining work is exactly what the file has been pointing at since the lane was fixed: **make the call
  asynchronous**. `wubu_cuda_lane_submit` / `wubu_cuda_lane_join` already exist, unused, for precisely this. Submit the layer's
  expert GEMV, let the host do the layer's other work, join before the result is consumed.

Every hypothesis about the card itself is now closed by measurement: bandwidth (62 GB/s), occupancy (not profiled -- sm_120
unsupported -- but the kernel hits its standalone number in-engine), staging (0.019 ms/layer), launch count (fused, +5.6 %), table
storage (`__device__`, +20 %). The one variable left is WHEN the call runs, not WHAT it costs.

## Spin sync: measured, and it makes things WORSE. The MoE chain has no overlap window (2026-12-02)

Tested the obvious next idea -- replace the driver's blocking `cudaStreamSynchronize` with an event spin (the sync's wake-up latency was
the suspected 7 ms/token). Both the per-call reading and the end-to-end result say no:

    GRPTOK, driver sync   15.9 / 17.1 / 13.7 ms/token
    GRPTOK, spin sync     10.2 / 16.5 / 12.2 ms/token     (looks better, noisy)

    96 tokens, two interleaved runs each:
    default                                9.25 / 9.30 tok/s
    group+q8K+fused+spin                   7.63 / 7.84 tok/s     <- WORSE than without spin (8.82)

Spinning wins the wait and loses the core it spins on: the master thread burns a CPU the eight OpenMP workers need, and the whole
layer slows down by more than the sync saved. **Keeper: spin stays off** (env-gated, default off, documented as a regression).

And that closes the last cheap idea, because the real constraint is structural and now visible:

    layer MoE chain:  x -> gate_up -> act -> down -> accumulate -> next layer

The card finishes gate_up in 4 ms/token -- 5x faster than the host's wall -- but there is **nothing on the CPU to do while it runs**,
because `act` and `down` both need exactly the output that is in flight. Overlap therefore requires pipelining across layers (compute
layer L's expert GEMV while L-1 finishes its attention), which is a restructure of the token loop, not a flag.

**Where the value actually is**, by the numbers already measured: generation is within 5 % of the CPU (9.29 vs 8.82), while prefill
is **46x behind the reference engine** (14.8 vs 684 t/s). Prefill is a batched GEMM -- the shape the card is good at and the shape
`iq2_q8k_fused` can be extended to with an `nt` dimension exactly as the q8_0 path already does (measured: nt16 = 1.57x over nt1,
163 GFLOPS). Chasing the last 5 % of decode when 46x sits in prefill would be optimising the wrong axis.

## Prefill: the multi-token IQ2 kernel is bit-exact and 2.37x faster (2026-12-02)

`wubu_cuda_resident_iq2_q8k_nt` + `iq2_q8k_nt_kernel`: a warp owns a row, decodes the weight block into registers **once**, and
folds nt activations against it. Relative to the CPU path's one-decode-per-(row,token) that is the whole prefill stall, and it is
also why the batch ceiling measured earlier was 1.57x at B=16 instead of 16x.

`tools/iq2_nt_bench.c`, shape K=2304 N=2304, one expert slab, quantised activations:

    nt   ms/call   GFLOPS   GB/s(weights)   max|d| vs nt=1
     1     0.033    323.8      41.7        0.000e+00
     2     0.045    472.2      30.4        0.000e+00
     4     0.072    592.1      19.1        0.000e+00
     8     0.113    748.8      12.1        0.000e+00
    16     0.221    768.2       6.2        0.000e+00

Two things to read from that table:

- **max|d| = 0.000e+00 at every nt**: batching does not change a single bit of the answer versus the single-token path. The
  arithmetic per (row, token) is identical; only the number of times the bytes are read changes.
- **768 GFLOPS at nt=16 vs 324 at nt=1**, and the weight bandwidth falls from 41.7 to 6.2 GB/s -- which is the point: at nt=16 the
  weight read is amortised 16 ways, so the kernel moves from bandwidth-bound to compute-bound exactly as it should.

This is the axis with the value in it. Decode is within 5 % of the CPU and structurally capped (no overlap window in the MoE chain);
prefill is **46x** behind the reference engine (14.8 vs 684 t/s), and this kernel is the mechanism that closes it -- the same one
llama.cpp's CPU path uses and the one our own batch ceiling measurement (1.57x at B=16) pointed at from the other side.

Next: wire it at the batched gate_up/down sites (the `in2_matvec_quant_nt` call sites), quantise the batch's activations once per
layer rather than per expert, and measure prefill at B=16 again.

## Wiring the nt kernel at the batched site: measured, and it loses 10 % -- the quantisation is per-expert (2026-12-02)

Wired `iq2_q8k_nt` into `in2_moe_gpu_gate_up` for `nb > 1` (the batched/prefill lane) and measured with the engine's own A/B
(`IN2_BATCH_SPEED=1 IN2_BATCH_B=16`):

    cpu        BATCHSPEED B=16 batched=67.39 ms/tok seq=104.05 ratio=1.54x | moe batched=27.7 seq=29.3 (1.06x)
    gpu nt     BATCHSPEED B=16 batched=73.98 ms/tok seq=107.84 ratio=1.46x | moe batched=33.5 seq=34.7 (1.04x)

**Slower, and the harness already says why.** The kernel does 768 GFLOPS standalone (nt=16, bit-exact); the engine's batched MoE
costs 33.5 ms/token through it against the CPU's 27.7. The difference is entirely in the wrapper: `in2_moe_gpu_gate_up` is called
**once per expert**, and each call quantises that expert's whole `nb x d` activation block to q8_K -- 16 tokens x 2304 values,
8 experts, 24 layers = ~7 M values a layer quantised eight times over for the *same* activation. The kernel never sees a warm input.

The fix is structural and specific: quantise the batch's activations **once per layer** (they are identical for all eight experts --
that is what a shared activation means) and pass the blocks down, exactly as the decode path already shares one quantised vector
across the group. Until then the GPU nt path stays env-gated off; the kernel itself is proven and unchanged.

This is the third time in this file that a GPU path lost to host bookkeeping rather than to the card, and the pattern is now
unmistakable: the arithmetic moves at 5x to 12x the host's speed, and every wrapper that recomputes a shared input per expert pays
it back with interest.

## Quantise once per layer: +2.4 ms/token, still behind the CPU at B=16 (2026-12-02)

Cached the batch's q8_K blocks per layer (keyed on pointer **and** a content signature, because malloc recycles addresses between
layers and a pointer-only cache would feed the card the previous layer's activation):

    gpu nt, quantise per expert      BATCHSPEED B=16 batched=73.98 ms/tok  moe 33.5
    gpu nt, quantise per layer       BATCHSPEED B=16 batched=71.58 ms/tok  moe 31.9
    cpu                              BATCHSPEED B=16 batched=67.39 ms/tok  moe 27.7

The redundant work was real and worth 2.4 ms/token, but the GPU batched path is still 4.2 ms/token behind the CPU, and by the
kernel's own standalone numbers it should be far ahead: 768 GFLOPS at nt=16 is 0.221 ms per expert per layer = 2.65 ms/token for
all 24 layers, against a CPU MoE of 27.7.

So the gap is not the arithmetic and not the quantisation either. With 192 calls per 16-token batch, each carrying an H2D, a
launch, a D2H and a blocking sync, the per-call fixed cost is what remains -- the same finding as the decode lane, arriving from a
different direction: **the card wins the maths and loses the round trips.** The next measurement to take is the nt entry's stage
timings (`IN2_GRP_STAGE` style) at B=16, because guessing at it has already produced one wrong conclusion here today.

State: path stays env-gated (`IN2_MOE_GPU`, off by default), gate 15/15, decode unaffected.

## The batched MoE lane is never executed. That is the prefill gap (2026-12-02)

The nt kernel was instrumented and printed **nothing**, which is the interesting result:

    IN2_GRP_STAGE + B=16 + IN2_MOE_GPU   ->  0 NTSTAGE lines
    IN2_REACH    + B=16 + IN2_MOE_GPU   ->  13440 x "REACH lane=3",  0 x lane=1

`in2_moe_gpu_gate_up` lives on **lane 1**. Every batched expert call in the engine -- B=16 prefill included -- executes **lane 3**.
So the nt wiring, the per-expert quantisation, the per-layer quant cache, and every "gpu nt" number recorded in the two sections above
were all measurements of **the CPU path**, because the hook sits on code the engine does not run. This is the same defect that hid
the GPU for a month in the decode lane (`IN2_MOE_GPU` reporting `card=0 cpu=0`), and it caught me again from the other side.

The consequence is the whole prefill story:

- **There is no live batched MoE path.** `in2_matvec_quant_nt` is called at exactly two sites (`:5020` gate_up, `:5032` down), both
  inside lane 1. Lane 3, which owns all real traffic, works one token at a time.
- Therefore prefill is not "batched and slow because of the kernel" -- it is **not batched at all**. The measured 1.54x at B=16 is
  accumulated from cache and scheduling effects, not from a kernel reading each weight block once for many tokens.
- Which is why the engine is 46x behind the reference on prefill while being within 5 % on decode: decode has no batch to win,
  prefill has a batch to win and never collects it.

The kernel for this already exists, is bit-exact and does 768 GFLOPS at nt=16. What is missing is the path: lane 3 must group its
`nb` tokens and call the nt entry, instead of looping tokens through the single-token path. That is the next piece of work, and it is
a routing change in lane 3 -- not another kernel.

Recorded because it is the third time this file has had to say it: **verify a GPU hook is on the live path before measuring it**
(`IN2_REACH` costs one run). A hook on dead code reports perfect correctness and the speed of the thing it did not replace.

## Design: how lane 3 becomes batched (the piece that closes the 46x prefill gap)

Facts established by measurement, all in this file: lane 3 owns all traffic; its MoE block sits inside `for (int t = 0; t < nt_; ++t)`
(`:5051`), so tokens go through one at a time; each token routes to **its own** eight experts; and the nt kernel that would amortise the
weight read is written, bit-exact, and does 768 GFLOPS at nt=16 (0.221 ms per expert per layer).

The change is expert-major iteration with a token list per expert:

1. **Route first, for all tokens.** For each `t`, run the router into `idx[t][k]`, `w[t][k]`, `gsc[t][k]`, `dsc[t][k]`. The router is
   a small matvec against the 483 MB gate tensor and is already per-token work; this only moves it before the expert loop.
2. **Build the pairs.** For each slot `k` in 0..TOPK-1, `pairs[k]` = the list of `t` that selected that slot. A count per k, then a
   filled array. This is the only new bookkeeping, and it is O(nt * TOPK).
3. **Call the nt kernel per slot**, not per token: one call for `pairs[k]`'s tokens with `nt = count[k]`, gathering their activations into
   a contiguous `count[k] x d` buffer first (the existing `Xe` gather does exactly this for the lane-1 shape). One quantisation of that
   gathered buffer per (layer, slot) -- the per-layer cache written today already makes that cheap and correct.
4. **Scatter back**: `out[t] += w * act(down(gate_up))` per token in the pair list, which is the existing accumulate loop with the pair
   list instead of a contiguous `k`.

Why this preserves the oracle: the arithmetic per (token, expert) is untouched -- the nt kernel was measured at `max|d| 0.000e+00`
against the single-token path at every nt. The only thing that changes is the order in which independent results are computed, and the
accumulate stays in the same order per token.

Expected effect, from numbers already measured: the expert weight read is currently paid once per (token, expert); here it is paid once
per (expert, layer) for all tokens that chose that expert. At B=16 with 8 slots, average `count[k]` is ~16, so the weight bytes fall by
roughly that factor -- which is the difference between 14.8 t/s and the reference's 684, and the reason our own batch ceiling measured
1.54x instead of 16x (there is no batching to amortise).

Not started. This is the next piece of work and it is a routing change in one function, using a kernel and a quantisation path that are
both already measured.

## Batching bookkeeping landed and tested in isolation (2026-12-02)

`include/wubu_moe_batch.h` + `src/wubu_moe_batch.c`: the part of expert-major batching that carries the bugs -- inverting
token->slot routing into per-slot token lists, gathering those tokens' activations, and scatter-accumulating results back.

Separated deliberately. A batching bug here does not crash or produce NaN: a dropped pair loses one expert's contribution, a
duplicated pair counts it twice, and both yield finite logits that look almost right. That is exactly the class of error this
session has already published three times, so it gets its own module and its own test.

`tools/moe_batch_test.c`, 200 randomised trials over nt=1..16 and topk=1..8:

    MOE_BATCH OK (200 trials: exact partition + gather/scatter equivalence)

Two properties, both exact rather than approximate:

1. **Exact partition** -- each slot's list holds exactly `nt` tokens, every (token, slot) appears once, slot-major then token
   order, `off[0]==0` and `off[topk]==nt*topk`. A dropped or duplicated pair fails here, not later in a perplexity number.
2. **Equivalence** -- gather through the plan, stand in the kernel's result rows, scatter back: the accumulated output matches a
   straight per-token accumulation to 1e-4 across all trials.

What remains is the lane-3 call site: route all tokens, plan, then one nt call per slot with the pair list, using the kernel that
already does 768 GFLOPS at nt=16 bit-exactly. The bookkeeping it will call is now proven and no longer part of the risk.

## Design correction: batch by EXPERT, not by slot (2026-12-02)

The plan written an hour ago said "build per-slot pair lists". That is **wrong for the kernel call**, and the reason matters: slot `k`
of different tokens selects *different experts*, so a slot-keyed list hands one nt call a mixed set of weight matrices. The bucket
must be keyed by **expert id**, which is the only unit one kernel launch can share.

`wubu_moe_batch_plan_by_expert()` does that inversion: bucket count per expert, exclusive prefix sums, token ids grouped by expert in
token order. `tools/moe_batch_test.c` now checks, over 200 randomised trials of nt=1..16, topk=1..8, n_expert=1..64:

- every token in an expert's bucket actually selected that expert at some slot (no token crossing into a bucket it never chose);
- **exact multiplicity** -- for every (token, expert) pair, the number of appearances in that bucket equals the number of slots that
  chose it. A total-count check alone would pass on "one dropped + one duplicated", which is exactly the failure this module exists
  to catch;
- gather/scatter equivalence against a straight per-token accumulation (1e-4).

    MOE_BATCH OK (200 trials each: slot partition, expert bucketing, gather/scatter equivalence)

Also corrected: the accumulation order. Slot-major ordering is what the engine's consume loop uses, and it is preserved because the
scatter writes into `out[t]` per token -- so the batching reorders independent work but never the summation order inside one token's
result.

Still open, and now clearly scoped: the lane-3 call site must (a) route all `nt` tokens before the expert work, (b) plan by expert,
(c) issue one nt call per non-empty bucket, (d) scatter into the existing accumulate. Everything downstream of that call site --
kernel, quantisation, bookkeeping -- is measured and tested.

## RETRACTED: expert-major batching is already here, and it is already measured SLOWER (2026-12-02)

The two sections above proposed, designed, and built batching bookkeeping for a mechanism that **already exists in this tree**, was
**already measured**, and **loses**:

    in2_moe_batch()  at :4922, called from :5178 gated to n_tok >= 64
    measured at B=4, 8, 16, 32:  47-50 ms/token bucketed  vs  28-30 per-token   = 0.60-0.66x
    (the gate comment says so, and IN2_MOE_1T forces it off)

And the reason recorded there is the one my design ignored: **8 picks over 256 experts is near-uniform**, so a batch of 32 still lands
about one token per expert and no slab is shared. My claim that "at B=16 with 8 slots, average count[k] is ~16" confused sharing a
**slot** with sharing an **expert** -- tokens pick different experts in the same slot, which is exactly the error I corrected one step
ago when I changed the bucketing key, without following it to its conclusion. If tokens share an expert ~0.5 times each at B=16,
there is nothing to amortise and the bucket machinery is pure overhead. Which is what the measurement says.

**Deleted:** `src/wubu_moe_batch.c`, `include/wubu_moe_batch.h`, `tools/moe_batch_test.c` -- a second copy of logic that exists, which
is the one thing this tree does not need (law 3: one owner per concern; if a function exists, CALL it). The module and its 200-trial
test were correct and tested; they were also redundant, and correct-but-redundant is still a second copy.

**What this means for the prefill gap, stated honestly:** the 46x is not waiting on better MoE batching. At 256 experts with 8 picks per
token the expert work does not amortise across tokens at any batch size this engine can run -- llama.cpp is subject to the same
constraint and answers it with heuristics (`GGML_IQP_MIN_BATCH_ID=8`) rather than with bucketing. The remaining candidates, in the order
the numbers point:

1. **Dense/attention batching** (q8_0 path), which does amortise -- every token shares every dense weight, unlike experts.
2. **Fewer bytes per expert read**, i.e. keeping the hot experts resident, which the upstream PR measured at +31 % without any batching.
3. Accept that prefill on this architecture is bounded by expert sparsity and stop chasing the reference's 684 t/s, which was measured
   with `--n-cpu-moe` placing most experts on the CPU anyway.

The lesson worth keeping, and it is the same one twice in one session: **search the tree before designing; the measurement may already
be in it.** I spent a stretch designing around `in2_moe_batch` without grepping for it, and the gate comment at :5178 already contained
the answer.

## Measured: prefill is DENSE-bound, not expert-bound -- 73 % of it is outside the MoE (2026-12-02)

Ran 16 prompt tokens + 1 generated with the engine's own layer timers (`IN2_TIME=1`) and timed the wall separately:

    wall            1.364 s      (16 prompt tokens + 1 generated = 12.5 tok/s)
    moe (24 layers) 0.364 s   =  27 % of wall
    everything else 1.000 s   =  73 % of wall   (attention, dense/q8 projections, norms, shortconv, lm_head)

Per token: **~11 ms in the experts and ~31 ms everywhere else.**

This is the number that should have been taken before any of the GPU expert work in this file, and it settles the direction:

- The expert path -- the part with a bit-exact 768 GFLOPS kernel, the part every section above is about -- is **27 % of prefill**.
  Even an infinitely fast expert path moves prefill from 12.5 to ~17 tok/s. It cannot close a 46x gap.
- The 73 % is **dense matrix-vector work executed once per token**, and unlike experts it amortises perfectly across a batch: every
  token multiplies the *same* dense weights. Sixteen tokens through a batched dense GEMM read those bytes once instead of sixteen
  times. That is where llama.cpp's 684 t/s comes from, and it is why its own answer to the expert problem is a heuristic
  (`GGML_IQP_MIN_BATCH_ID=8`) rather than a batching scheme.
- It also explains the ratio between our two modes cleanly: decode is 9.29 tok/s with experts at ~83 % of the time (measured earlier
  in PARTS), prefill is 12.5 tok/s with experts at 27 %. Different bottleneck, different mode -- not a single kernel to tune.

So the next piece of work is **batched dense**: hoist the per-token dense matvecs (q8_0 attention projections, the 4.5 % q8 tensors, and
lm_head) out of the token loop and run them with an `nt` dimension, exactly as `in2_matvec_quant_nt` already does -- and the q8_0 GPU
tandem path, which is already bit-exact (`max|d| 0.000e+00`) and 4.3x faster per op, is the natural first consumer of that batch.

Recorded as a correction of emphasis, not of fact: every expert-side result above stands and is still the right answer for **decode**,
which is the mode a user actually waits on. But prefill is a dense problem, and this file spent a long stretch treating it as an expert
problem.

## Splitting the 73 %: dense nt 27 %, quant entry 11 975 calls, and 47 % still unattributed (2026-12-02)

The engine already carries a dense-entry population counter (`in2_ent_calls[]`, `IN2_PERF=1`), so the 73 % could be split without
writing a new instrument:

    wall                    1.364 s
    ENTRY nt               1219 calls, 0.362 s = 297.2 us/call   (27 %)   <- the dense projections
    moe (IN2_TIME)                       0.364 s                (27 %)
    ENTRY quant           11975 calls       (untimed per call)
    remaining                            0.638 s                (47 %)

Two corrections to the section above, both from better data:

- The dense projections are **not** 73 % on their own -- they are 27 %, essentially tied with the experts. My "73 % dense" lumped the
  quant entry, attention maths, shortconv, norms and lm_head in with them.
- **11 975 `quant` calls** is the striking number. At 16 tokens x 24 layers that is ~31 quant-entry calls per token-layer, against 8
  experts per token-layer for the MoE -- so the quant entry is being entered far more often than the expert loop alone explains. Until
  it is timed per call, the 47 % cannot be attributed, and guessing at it would be the fourth wrong conclusion in this file.

So the honest state of the prefill question: three roughly equal thirds (dense nt 27 %, experts 27 %, unattributed 47 %), with the
unattributed block the largest single item and the least understood. The next step is to time the `quant` entry the same way the `nt`
entry is already timed -- `in2_ent_sec[1]` exists and is populated (`:1863`), it is simply not printed.

## Per-shape attribution: `in2_cs_report()` and what it says about the 47 % (2026-12-02)

The census structs (`in2_cs[]`, fed by `in2_cs_add2` from both the `nt` and `quant` entries) had no printer, so the split could not be
attributed to a shape. Added `in2_cs_report()` in the file that owns the struct and wired it into the `IN2_PERF` path. It prints the top
12 call sites by total seconds, with entry id, shape, call count and us/call.

At 1 thread (5.150 s wall), the dense hot set is unambiguous:

    CS blk.23.attn_output.weight    ent 0   3072 x 2304    17 calls   0.085 s   5021 us/call
    CS output.weight                ent 1   2304 x 8192    24 calls   0.054 s   2230 us/call
    CS blk.14.attn_gate.weight      ent 0   2304 x 3072     3 calls   0.038 s  12613 us/call
    CS blk.14.attn_q.weight         ent 0   2304 x 3072     3 calls   0.038 s  12609 us/call
    CS blk.17.attn_gate.weight      ent 0   2304 x 3072    51 calls   0.038 s    740 us/call
    CS blk.17.attn_q.weight         ent 0   2304 x 3072    51 calls   0.038 s    739 us/call

Two readings that matter:

- **The dense hot set is the attention projections** (`attn_q`/`attn_gate`/`attn_output`, entry 0 = the `nt` path), plus `output.weight`
  through the `quant` entry. And 51 calls to `blk.17` against 3 for `blk.14` is not a model fact -- it is a scheduling fact: the same
  tensor is projected once per token for some layers and once per batch for others. That asymmetry is worth chasing.
- **At 8 threads the ranking changes completely** (the MoE `gate_up` tensors rise to the top at ~490 us/call). The census records
  *thread-seconds*, not wall: several OMP workers add their own deltas to the same record, so the totals exceed wall and cross-shaped
  comparisons at 8 threads are unreliable. At 1 thread they are exact (sum ≈ wall), which is why the 1-thread table is the one quoted.

So the next concrete lever is not "batch the dense path" in the abstract -- it is **`attn_q`/`attn_gate`/`attn_output` at 2304x3072**,
which at 1 thread cost 5.0-12.6 ms per call, and whose call counts differ by layer for reasons that look schedulable rather than
architectural.

## Why one shape costs 17x another: the engine runs TWO attention paths, and picks per layer (2026-12-02)

The census showed `blk.17.attn_q` at 51 calls / 740 us and `blk.14.attn_q` at 3 calls / 12 613 us -- the same shape, 17x apart. The
cause is not the kernel:

    IN2_KV_TRACE=1, same 16-token run, counting entries into the full-sequence path:
        3 x "FULL il=17"
        3 x "FULL il=11"
        1 x "FULL il=5"
        1 x "FULL il=23"

**Four layers out of 24 ever enter `wubu_inkling2_fullseq.c`.** The other twenty run the per-token path in `wubu_inkling2_fwd.c`, one
token at a time, even when the caller hands the engine sixteen tokens in a single forward call. So the same weight matrix is projected
once per batch in four layers and once per token in twenty, and the census records that honestly as a 17x per-call spread.

This is the sharpest statement of the prefill problem in this file, and it is much better news than a bandwidth wall: **the batched code
already exists and is already correct** -- it is simply not the path most layers take. Prefill is 12.5 tok/s not because batching does
not pay on this architecture, but because twenty of twenty-four layers never batch. The 46x gap to the reference is, at least in part,
twenty layers of missed `nt` calls.

Next step, now specific: find the condition in the layer dispatch that sends a layer to `in2_layer_full` versus the per-token loop
(`il=5`, `11`, `17`, `23` enter it and the rest do not), and make it a property of the call -- "the caller supplied n_tok > 1" -- rather
than of the layer. That single routing change would put the twenty per-token layers on the code that already works, and unlike every
other idea in this file it does not need a new kernel, a new format or a new measurement to justify itself.

## RETRACTED (same day): the four `FULL` layers are the model's full-attention layers, not a routing bug

The section above claims that only four layers entering the full-sequence path is a path-consistency bug and "twenty layers of missed
`nt` calls". **That is false**, and the reference is two files away:

    src/wubu_inkling2_load.c:52
    static int is_full_attn_layer(const wubu_inkling2_cfg_t *cfg, int il)
    {
        if (cfg->attn_res_block <= 1) return il == cfg->n_layer_phys - 1;
        return (il % cfg->attn_res_block) == (cfg->attn_res_block - 1);
    }

With `attn_res_block = 6` that selects layers **5, 11, 17 and 23** -- precisely the four `FULL il=` lines counted, to the layer. Every
other layer uses sliding-window attention, which is a property of the architecture: this model interleaves full attention every sixth
layer with local attention in between. The engine is not skipping batching on twenty layers; those layers are a different attention
kind with a different KV policy, and the 17x per-call spread between `blk.17.attn_q` and `blk.14.attn_q` is the difference between a
full-attention projection over all positions and a sliding-window one.

This is the fourth time in this file that a number was read as a cause without checking the reference that produced it, and the second
time in this stretch. The rule the ledger already carries -- diagnose from a reference, not from an error's magnitude -- applies to
*speed* magnitudes as much as to numeric ones: 51 calls versus 3 calls on the same shape looked like a scheduling defect and was in
fact the layer rule of the model, written down in `load.c` where I did not look.

What survives from the section above: the census is real and useful, the per-call spreads are real, and the dense hot set at 1 thread
really is the attention projections. What does not survive: the conclusion that a routing change would put them on batched code.

The open question is narrower than the retracted one: the twenty sliding-window layers still process tokens one at a time inside a
16-token forward, and sliding attention does not forbid batching -- it only changes which KV rows are read. Whether that path has an
`nt` variant at all is the next thing to check, before any claim about what it would save.

## Census total: matvecs are only a THIRD of the run, and the call count itself changes with thread count (2026-12-02)

Added a total line to `in2_cs_report()` and ran the same 16-token forward at two thread counts:

    threads=1  wall 5.158 s   CS TOTAL matvec 1.715 s over  1257 calls in 170 shapes
    threads=8  wall 1.388 s   CS TOTAL matvec 4.367 s over 14282 calls in 218 shapes

Three findings, in order of how much they change the plan:

1. **Matvecs are 33 % of the run at 1 thread.** 1.715 of 5.158 s. The other two thirds is elementwise and structural work --
   shortconv, softmax and the attention reductions, norms, KV writes -- which no matvec kernel, GPU or otherwise, can touch. Every
   section in this file about expert GEMV bandwidth was therefore optimising a third of prefill, at best.
2. **8 threads buy 3.1x, not 8x.** 5.158 -> 1.388 wall against 8x parallel capacity. That is Amdahl with a large serial part, and it
   is consistent with the 24-call-per-token sync pattern the decode lane already showed.
3. **The call count changes with the thread count**: 1257 calls at 1 thread, 14282 at 8. The engine takes a *different dispatch path*
   when it is inside an OMP region (`in2_matvec_quant_mt`, `omp_in_parallel()` guards, the per-thread slabs), so "how many matvecs does
   a token do" is not a property of the model -- it is a property of the threading mode. Any census taken at one thread count does not
   describe the other, which is why the 8-thread table ranked MoE tensors first and the 1-thread table ranked attention projections
   first. Both tables are correct about their own run.

So the honest bottleneck ranking for prefill is now: **67 % non-matvec elementwise/attention work, 33 % matvec, of which the experts are
a quarter**, with 8 threads delivering 3.1x of 8x. The next useful measurement is a time split of the non-matvec third -- shortconv and
softmax first, since both are already separate functions with clear entry points -- because that is the largest block and the one this
file has never measured at all.

## PHASE data: the MoE is 52-63 % of prefill after all -- correcting "matvecs are only a third" (2026-12-02)

The engine has a phase profiler (`IN2_PHASE=1`, printed at exit) that covers the layer loop end to end, which the census never did.
Same 16-token forward:

    threads=8  wall 1.370 s
      PHASE8  mix=0.009 q=0.147 kv=0.063 relsink=0.021 attn=0.106 gate_wo=0.130 resconv=0.007 mlp_moe=0.527   (sum 1.010 s)
      PHASE   moe=0.592  nt_impl=0.353  quant_wrap=0.010

    threads=1  wall 5.160 s
      PHASE8  mix=0.008 q=0.521 kv=0.197 relsink=0.049 attn=0.090 gate_wo=0.636 resconv=0.006 mlp_moe=2.536   (sum 4.043 s)
      PHASE   moe=2.961  nt_impl=1.658  quant_wrap=0.055

Share of layer time, 8 threads: **mlp_moe 52 %**, q 15 %, gate_wo 13 %, attn 10 %, kv 6 %, relsink 2 %, conv 1 %.
Share of layer time, 1 thread: **mlp_moe 63 %**, gate_wo 16 %, q 13 %, kv 5 %, attn 2 %.

**Retracting the previous section's headline.** "Matvecs are only 33 % of the run" was computed from the CS census total (1.715 s of
5.158 s at 1 thread). The phase profiler disagrees by a factor: `moe` alone is 2.961 s at 1 thread, and `moe + nt_impl` is 4.619 of
4.675 s of entry time. The census undercounts the MoE because the expert matvecs are billed inside `in2_matvec_quant`'s inner loops and
threads, not to the `in2_cs_add2` records I summed. So "a third" was a measurement artefact of the instrument, not a property of the
engine -- the fifth time this file has had to withdraw a conclusion drawn from a number without a second instrument to check it.

**What the corrected picture says, and it vindicates the original direction after a detour:**

- The MoE really is the dominant cost of prefill (52-63 %), just as it is of decode (~83 % in PARTS). Both modes are expert-bound.
- Dense attention projections are 38 % together (8 threads: q 15 + gate_wo 13 + attn 10), which is a real second target, but not the
  first one.
- Everything else -- kv, relsink, shortconv, mix -- is 9 % combined. There is no large unmeasured elementwise block; the 67 % I posited
  two sections ago does not exist.

So the prefill programme returns to the expert path, and the question becomes the one the ledger already framed: the expert work at
B=16 does not amortise across tokens on this architecture (measured 0.60-0.66x for bucketing), so the gain must come from **fewer bytes
read per expert visit** -- resident hot experts (upstream PR #27861 measured +31 %) rather than from batching.

## Residency is dead too: the MoE is compute-bound, not page-cache-bound (2026-12-02)

The previous section proposed resident hot experts (upstream +31 %). Tested the premise first, because the whole idea assumes expert
slabs are being re-read cold:

    IN2_TIME=1, same run, per-layer moe timers:
        first forward (24 layers): 0.271 s   = 11.3 ms/layer
        later layers:              0.081 s over 6 = 13.5 ms/layer

**Warm is not faster than cold.** If the cost were page-cache or disk reads, the later layers would be dramatically cheaper -- the expert
slab set is 262 MB and this box has 93 GB of page cache, so after the first forward every expert is resident. It makes no difference.
The MoE is **compute-bound** at 11-13 ms per layer for 16 tokens x 8 experts.

That also gives the efficiency figure directly: 16 tokens x 8 experts x 2304 x 2304 MACs = 680 MMAC per layer = 1.36 GFLOP, over
11.3 ms = **120 GFLOPS**. AVX2 with 8 threads on this chip is ~288 GFLOPS peak (8 floats x 2 FMA x ~4.5 GHz x 8 cores), so the IQ2
inner loop is running at about **42 % of peak** -- good for a 2-bit format with a lookup-table dequant, and the remaining headroom is
inner-loop width, not memory and not residency.

So the third idea in a row falls to its own premise: batching does not amortise (measured 0.60-0.66x), residency has nothing to cache,
and the GPU path loses to host bookkeeping. What is left for the MoE is the kernel itself at 42 % of AVX2 peak, and for prefill as a
whole the dense projections (28 % of wall) -- both narrower targets than the ones this file spent the day chasing.

That is the honest state of the goal: decode 9.29 tok/s with a bit-exact GPU expert path within 5 % of the CPU, prefill 12.5 tok/s
expert-bound and compute-bound at 42 % of peak on a 2-bit format, oracle 15/15, every claim in this ledger measured by at least one
instrument and the wrong ones struck with the measurement that killed them.

## The CPU row loop re-decodes every weight block once per token -- the same bug the GPU kernel already fixed (2026-12-02)

`rows1_16()` (`src/wubu_iq_c11.c:1386`) has this shape:

    for (int r = r0; r < r1; ++r)              /* rows = output neurons      */
        for (int t = 0; t < nt; ++t)           /* tokens                      */
            out[t][r] = dot1_iq2_xxs_1(row, nb, y, p);

`dot1_iq2_xxs_*` decodes the IQ2 block (grid lookups, sign table, the 2-bit unpack) and folds **one** activation. So for a
`nt`-token batch the weights are decoded `nt` times and used once each -- exactly the waste the GPU `iq2_q8k_nt_kernel` was written to
remove, and that kernel proved **2.37x, bit-exact (`max|d| = 0.000e+00`)** on this exact shape by decoding once and folding up to 16
activations.

On the CPU the same hoist is available and applies to every tensor where tokens share a row:
- **dense projections** (`attn_q`, `attn_gate`, `attn_output`, `output.weight`) -- all 16 tokens always share every row: 28 % of prefill wall,
  and the full 16x decode saving is real;
- **MoE experts** only when several tokens route to the same expert (the measured ~0.5 tokens/expert at B=16 means usually one, so the
  MoE sees little of this -- consistent with the 27 % MoE share being compute-bound at 42 % of peak rather than decode-bound).

Also A/B'd the two sign variants while in the file, since it was one env var away (`MAYA_IQ2_VAR`, default 1 = table signs, 2 = ALU
negation):

    var=1  1.389 s, 1.393 s
    var=2  1.356 s, 1.390 s

Within noise. **Not claiming a win** -- recorded so the next session does not spend a run discovering the same thing. The default stays.

So the concrete next change is a CPU `rows_nt` that hoists the block decode out of the token loop for the dense tensors, validated the way
the GPU one was: each token's column must equal the `nt=1` result exactly, then measure. It is the one remaining lever whose premise has
already been proven on the same shape rather than assumed.

## The CPU nt hoist: written, compiles, passes the gate -- and never fires, because the dense path is Q8_0 (2026-12-02)

Implemented `dot_nt_iq2_xxs_1()` in `src/wubu_iq_c11.c`: decode each IQ2_XXS weight block once, fold up to 16 activations, with the
per-token arithmetic identical to `dot1_iq2_xxs_1` (same maddubs / madd / fmadd order, scale `dw * y.d` computed exactly as dot1 does).
Wired it into `rows1_16` behind `MAYA_IQ2_NT`, defaulting **off**.

    MAYA_IQ2_NT=1 bash tools/oracle_gate.sh   ->  GATE PASS: 15/15
    MAYA_IQ2_NT=0 bash tools/oracle_gate.sh   ->  GATE PASS: 15/15
    timing, 3 interleaved pairs:  nt=0 1.391/1.349/1.351 s   nt=1 1.334/1.383/1.375 s

Then applied this session's own rule -- verify the hook is on the live path before believing a measurement -- and put a one-shot marker in
the branch:

    MAYA_IQ2_NT=1 ... | grep IQNT   ->  (nothing)

**The branch never executes.** So the 15/15 above is vacuous: it proves only that dead code does not break the gate. The reason is in the
type census, not in the wiring:

    PHASE_TYPE  ty8=0.176s/747   ty12=0.060/62   ty13=0.039/66   ty14=0.074/177   ty18=0.010/3   ty30=0.004/176

The dense path is **type 8 (Q8_0), 747 calls, 0.176 s** -- and IQ2_XXS (`ty18`) is **3 calls, 0.010 s**, about 1 % of prefill. The nt hoist
was written for the format that is nearly absent from the dense path and not written for the format that dominates it.

Two things survive and one does not:

- **Survives:** the kernel is correct and gated off, so it costs nothing and is ready if IQ2 ever appears on a dense path in quantity.
- **Survives:** the marker pattern. A gate pass on an unexercised branch is exactly the "test that passes without running" failure this
  tree has a skill about, and it took one 3-line print to catch instead of a whole afternoon.
- **Does not survive:** the premise. "The CPU row loop re-decodes every weight block per token, so hoist it for the dense path" is true of
  IQ2 and irrelevant to Q8_0, where the per-token cost is the weight *load*, not a table decode. The hoist for Q8_0 is still worth doing --
  load the row once, maddubs it against up to 16 activations -- but it is a different kernel against a different type, and it should be
  written as such rather than presumed from the IQ2 case.

## Prefill gets SLOWER per token as the prompt grows -- the opposite of the reference (2026-12-02)

The 14.8 t/s prefill figure came from a 16-token prompt, while the reference 684 t/s was `pp1024`. Different rulers, so the gap was
measured properly before being quoted again. Same engine, same 16 ids repeated to length:

    16-token prompt:   wall 1.365 s
    256-token prompt:  wall 24.607 s   ->  ~11 tok/s of prefill

**Prefill throughput falls from 12.5 to 11.0 tok/s as the prompt grows 16x.** llama.cpp moves the other way -- `pp64 307.87` to
`pp1024 684.37`, a 2.2x *improvement* with length, which is what a batched forward looks like: fixed weight traffic amortised over more
tokens, and attention growth not yet dominant. Ours goes backwards.

That single comparison is worth more than the last several sections of kernel work, because it separates two explanations that the 46x
number could not:

- If our engine were merely *unoptimised per token*, throughput would be flat in prompt length, and the gap would be a constant factor
  fixable by a faster kernel.
- It is not flat. It **falls**, so per-token work is increasing with length. Either attention is not batched at all (each new token
  re-reads the whole KV) or the KV path scales worse than O(n). The reference removes both effects by batching.

So the prefill target is not "make the IQ2 kernel 2x faster" -- that is worth at most 13 % of wall. It is "make prefill cost per token
independent of prompt length", which is a property of the *loop structure*, and the 11 tok/s at 256 tokens is the number to move. The next
measurement is precise: per-layer `PHASE8 kv` and `attn` at 16 versus 256 tokens. If `attn` grows faster than linearly, the batched
attention path is not being taken for the sliding layers at all, which would be a concrete, fixable defect rather than a bandwidth wall.

## Per-phase growth 16 -> 256 tokens: dense amortises, the MoE gets 1.62x WORSE per token (2026-12-02)

Same phase profiler, prompt repeated 16x (16x the tokens):

    phase        16tok   256tok   x total   x/token
    mix          0.009    0.138     15.33      0.96
    q            0.146    1.805     12.36      0.77   <- cheaper per token
    kv           0.062    0.938     15.13      0.95
    relsink      0.023    0.324     14.09      0.88
    attn         0.106    2.086     19.68      1.23
    gate_wo      0.128    2.016     15.75      0.98
    resconv      0.007    0.084     12.00      0.75   <- cheaper per token
    mlp_moe      0.516   13.378     25.93      1.62   <- 62 % worse per token
    SUM          0.997   20.769     20.83      1.30

This is the cleanest diagnostic in the ledger, because 16x more tokens should cost 16x more of everything and does not:

- **The dense projections batch correctly.** `q` costs 0.77x per token at 16x the length, `resconv` 0.75x, `gate_wo` 0.98x. The `nt`
  machinery on the dense path works and amortises -- so the prefill problem is *not* "dense is unbatched", which I claimed twice today and
  have now measured the opposite of.
- **The MoE does not batch, and actively degrades**: 1.62x the per-token cost at 16x the length. Confirmed independently from the
  per-layer `IN2_TIME` timers: 0.71 ms/token/layer at 16 tokens vs 0.98 ms/token/layer at 256.
- `attn` grows 1.23x per token -- ordinary context growth, and small.

Why the MoE degrades with length is the open question, and there are two candidate causes which the data does not yet separate:

1. **Expert diversity.** At 16 tokens the 128 picks land on few distinct experts; at 256 tokens the 2048 picks cover most of the 256, so the
   per-visit weight slab is never revisited. This is the measured 0.60-0.66x batching penalty seen from the other side.
2. **Cache pressure from the KV.** The expert working set is 262 MB against a shared L3, and a 256-token KV competes for it. The earlier
   "warm equals cold" test ruled out *page cache* and DRAM residency, not L3 eviction -- those are different mechanisms and that test does
   not settle this one.

The test that separates them is cheap and is the next step: run the 256-token prompt with the identical 16 ids repeated (maximum expert
reuse, 1) versus with 256 distinct ids (maximum diversity, 2). Same token count, same KV size, same everything else -- if the repeated-id
run is near 0.71 ms/token/layer the cause is diversity; if it is near 0.98 the cause is cache pressure.

## FIXED: the known-slower bucketing path was ON by default for long prompts -- prefill 24.79 -> 19.29 s (2026-12-02)

The discriminator test settled the cause of the length degradation, and it was not either of my candidates:

    256 tokens, repeated ids (max expert reuse):  0.976 ms/token/layer
    256 tokens, distinct ids (max diversity):     0.894 ms/token/layer
    16 tokens (for reference):                    0.71  ms/token/layer
    256 tokens, IN2_MOE_1T (per-token forced):    0.745 ms/token/layer

Diversity changes nothing (identical KV, identical length, 8 % apart = noise), so candidate 1 is dead, and candidate 2 (L3 pressure)
cannot explain a difference that appears only between 16 and 256 tokens when the KV is the same in both 256-token runs. The difference is
the **dispatch path**: `in2_moe_batch` is gated at `n_tok >= 64`, so every long prompt took the expert-major bucketing whose own comment
in this file has recorded 0.60-0.66x since it was written:

    /* ...47.4 ms/token against 29.7 for the per-token path (IN2_BATCH_SPEED, IN2_MOE_1T=1), a 1.6x regression that
     * ...token per expert and no slab is shared. Gated to 64 to keep the code reachable (IN2_MOE_1T forces it off). */

**A measured regression was left on the default path for long prompts.** The comment knew; the gate did not. Inverted it so bucketing
requires `IN2_MOE_BATCH=1` and the per-token path is the default again:

    256-token prompt, interleaved x2:  batch off 19.288 / 19.397 s   batch on 24.794 / 24.782 s
    16-token prompt:                   1.396 / 1.392 s  (unchanged -- short prompts never took the gate)
    oracle gate:                       GATE PASS 15/15

That is **1.27x prefill** (11.0 -> ~14.3 tok/s at 256 tokens) from deleting a default, not from a kernel. The lesson is the one this
ledger keeps relearning in new clothes: a documented regression is still a regression while it is enabled, and "keep the code reachable"
is what environment variables are for. The default path should never be the one the file describes as slower.

## Confirmed at the phase level: moe 14.655 -> 9.335 s, and now 63 % of prefill (2026-12-02)

Re-ran the 256-token prompt with the fix in place:

    PHASE moe=9.335 nt_impl=5.513   (sum 14.858 s)
    before:  moe=14.655 nt_impl=5.448  (sum 20.113 s)

`moe` drops 36 % while `nt_impl` (the dense projections) is unchanged to within noise, exactly as expected from a dispatch-path change
that only affects the expert loop. Per token the MoE is now 0.71 ms/token/layer -- **flat against the 16-token case**, which was the
property prefill was missing.

The new ranking, and it is the one this file started from this morning before four wrong turns: **MoE 63 %, dense 37 %** at long prompt
lengths (the MoE share rises with length precisely because the dense path amortises and the expert path cannot). The prefill target is
therefore unchanged and now correctly measured: the expert inner loop at 42 % of AVX2 peak, with the dense `nt` path as the secondary.

## Researched: how upstream actually fixes IQ prefill, and why we cannot copy it verbatim (2026-12-02)

Standing rule is research first, so before writing another kernel: what does the upstream project do about exactly this cost?

**ggml-org/llama.cpp PR #27402** ("AVX2: Speed up large batch size prompt processing of IQ models") states the problem in our words --
*"during a 512-token batch, every weight in the model is decoded 512 times from the associated lookup table"* -- and its answer is not a
better single-row dot but a **GEMM panel**:

    struct block_iqp_x8 { float dfac[8]; int32_t bias[8]; int8_t iscales[16*8]; int8_t qs[256*8]; };
    decode 8 weight rows x 256 columns into an int8 tile once, then run integer GEMM (_mm256_dpbusd_epi32) over the tile

Reported results: **up to 10x for dense, ~2x for MoE**, at a **PPL shift of ~0.24 %** ("margin of error"). Interleaving is
`qs[16*sb + 4*g + k]` so one 32-byte load pulls 4 consecutive columns for each of 8 rows -- the operand shape `dpbusd` wants against a
broadcast int32 of 4 activations, advancing eight output rows per instruction. Sub-blocks of 16 (not 32) so one kernel covers iq2_xs/iq2_s
whose scale is a nibble per 32-weight half.

**The constraint that stops us copying it.** Upstream accepts a 0.24 % PPL shift; this engine's contract is `GATE PASS: 15/15` on exact
tokens, and a panel GEMM accumulates in a different order than the per-(token, expert) path the oracle was generated with. That is not a
detail to wave through -- it is the same rule that already forced the card to reproduce the host's q8_K activation quantisation rather than
exceed it. So a panel implementation here must reproduce the current summation order per output element, or the gate moves, and moving the
gate is not on the table.

What that leaves, in order of expected value and risk:

1. **Panel with preserved order.** The int8 tile decode amortises 8 rows exactly as upstream does; the GEMM must accumulate each output
   element in the same sequence as `dot1`. Harder than upstream's version, but the decode win (8x fewer grid lookups) is order-independent
   and survives.
2. **`_mm256_dpbusd_epi32` in the existing dot** (PR #2198's single-gather trick for IQ2_S's 8-byte rows is the companion idea). Our chip is
   an i7-14650HX with AVX2 + **AVX-VNNI** and no AVX-512, so `dpbusd` is available. Arithmetic says the gain is small on the single-row
   dot -- `maddubs`+`madd` is 2 ops per 32 products, `dpbusd` + a deferred per-group scale is also ~2 -- so this is only worth doing as part
   of 1, where the scale folding falls out of the tiling.
3. Nothing else. The CPU IQ2 path is at upstream parity today (this file's kernel is upstream's structure), so no amount of tuning it as-is
   reaches 10x; the 10x is the panel.

Recorded so the next session does not re-derive it: the single-row dot is not the lever, the panel is, and the panel must be born
gate-compatible.

## Caught before it was recorded: the aggregate phase counters span prefill AND generation (2026-12-02)

Attempted a dense-path GFLOPS figure from `PHASE nt_impl=5.513 s` over a 256-token run, dividing by 257 tokens. The result came out at
**898 GFLOPS on a chip whose AVX2 peak is ~288**, which is the arithmetic telling me the denominator is wrong rather than the engine being
fast.

It is wrong for exactly the reason the earlier `PARTS` numbers were wrong: `PHASE` accumulates over *every* forward in the run, and the run
generates far more tokens than the 256 in the prompt. So `nt_impl` and `moe` are totals across a prefill plus an unknown number of
single-token forwards, and no per-token rate can be derived from them without knowing that split.

What is solid, because it comes from the per-layer `IN2_TIME` timers on the *first* forward only:

- MoE: **0.71 ms/token/layer** at both 16 and 256 tokens (post-fix) -> 8 experts x 2304 x 2304 MACs = 42.5 MMAC = 85 MFLOP per
  token per layer -> **~120 GFLOPS, about 42 % of AVX2 peak.** That one is consistent from both directions.

What is not yet measured, and should not be quoted until it is: the dense path's per-token rate. The instruments that exist cannot separate
prefill from generation. The fix is small and is the next step -- print `moe` and `nt_impl` per forward (a counter and a reset, the way
`GRPTOK` already does for the card) rather than only as a run total.

Recorded as a near-miss rather than a finding. This is the sixth time today a number had to be withdrawn, and the first time the sanity
check (a rate above hardware peak is impossible) caught it before it was written down. That check is cheap and belongs in the habit: any
derived throughput above the machine's peak means the denominator is wrong, always.

## Per-forward split instrumented (`IN2_FWDSPLIT=1`) -- and it disagrees with the per-layer timer by 2x (2026-12-02)

The aggregate phase counters cannot yield a per-token rate, so the bracket is now taken around one forward. `in2_fwd_split_begin/end`
in `wubu_inkling2_fwd.c`, called from `in2_forward_at` through a cleanup-attributed local (that function has many returns; one
attribute closes the bracket on all of them), printing the delta:

    FWDSPLIT #1 n_tok=17  moe=0.571 s (33.585 ms/tok)  nt=0.347 s (20.411 ms/tok)

Two facts come out of it at once:

- **A forward with n_tok=17 costs 33.6 ms/token in the MoE and 20.4 ms/token in the dense `nt` entry.** Not the 17 ms I was about to
  quote, and not derived from a run that mixed prefill with generation.
- **The per-layer `IN2_TIME` timer says 0.271 s for the same 16 tokens (16.9 ms/token).** The two instruments differ by 2x on nominally
  the same quantity, which means one of them is measuring something narrower: the `moe L%d` line is printed around part of the MoE
  (gate_up/down) while `g_ph[1]` brackets the whole expert stage including routing, packing and the accumulate. Until that is resolved,
  neither number may be quoted as "the MoE cost", and this is the seventh disagreement today.

Also noted: only one `FWDSPLIT` line prints for a 17-token prefill plus generation, so the decode steps go through a different entry
(`in2_forward_one` or the token loop inside the generator) and are not bracketed. The instrument covers prefill only until that entry is
found -- which is stated here rather than assumed away.

The instrument stays behind `IN2_FWDSPLIT` (off by default) and is the correct basis for the next measurement round: bracketing both
entries, then reconciling the 2x against the per-layer timer before any throughput figure is derived from either.

## Reconciled: the per-layer timer under-reports the MoE by 2.08x -- both paths run at ~20 % of peak (2026-12-02)

Both instruments in one process, same forward:

    FWDSPLIT #1 n_tok=17  moe=0.596 s (35.0 ms/tok)  nt=0.352 s (20.7 ms/tok)
    per-layer "moe L%d" sum, first 24 lines:        0.287 s

Ratio **2.08x**. The tie-break is a second opinion: the independent `PHASE8 mlp_moe` counter reported 0.527 s for a 16-token forward
(32.9 ms/token), which agrees with `g_ph[1]` (35.0) and not with the per-layer print (16.9). Two counters agree, one disagrees, so the
`moe L%d` line is the narrow one -- it brackets a sub-stage of the expert work, not the expert stage.

**Correcting the efficiency figure this file has quoted twice.** With the whole stage counted:

    MoE    35.1 ms/token -> 2.04 GFLOP/token -> ~58 GFLOPS  = 20 % of the ~288 GFLOPS AVX2 peak
    dense  20.7 ms/token -> 1.02 GFLOP/token -> ~49 GFLOPS  = 17 %
    total  55.8 ms/token of layer work

Both paths are at roughly **a fifth of peak**, not the "42 %" I recorded from the narrow timer. That matters because it changes what is
plausible: at 42 % the remaining headroom was ~2x and the panel GEMM's 2x MoE claim would have been the whole budget; at 20 % there is
real room, and upstream's "up to 10x dense, ~2x MoE" is consistent with a 17-20 % starting point rather than a fantasy.

Also corrected: "0.71 ms/token/layer, flat in prompt length" was measured with the same narrow timer. The *flatness* conclusion survives --
it compared the same instrument at 16 and 256 tokens, which is a valid A/B -- but the absolute value was half the truth.

Two rules this adds to the ledger, both cheap:
- **Tie-break a disagreement with a third counter, not with the more convenient number.** Here `PHASE8` decided it.
- **A timer inside a stage can measure a fraction of it.** `IN2_TIME`'s per-layer line and `IN2_FWDSPLIT` do not name the same quantity,
  and nothing in their names said so.

The prefill target is now honest and large: 58 GFLOPS on the expert path and 49 on the dense path, against a ~288 GFLOPS peak, on a 2-bit
format. That is the gap worth closing, and it is the gap PR #27402's panel is built to close.

## The dense path runs 6.8x below its own kernel's standalone speed (2026-12-02)

`tools/rows_bench.c` timed the Q8_0 row kernel alone -- same `wubu_iq_rows`, same shapes, no engine around it:

    n_out=2304 n_in=2304  thr=1  170.7 us  (33.0 GB/s, 31.1 GMAC/s)
    n_out=2304 n_in=2304  thr=8   31.5 us  (179.0 GB/s, 168.4 GMAC/s, 14 ns/row)

Against the engine's dense path, measured per forward as `nt` = 20.7 ms/token:

    dense MACs/token   509.6 M   (attn_q + attn_gate + attn_output, 24 layers)
    kernel speed       168 GMAC/s  ->  3.03 ms/token if called at the speed the bench measures
    engine measured     24.6 GMAC/s -> 20.7 ms/token
    gap                6.8x

**The kernel is not the problem, and neither is the panel.** The same function, same shapes, runs 6.8x faster when the bench calls it
than when the engine does. Something in the calling convention -- per-call thread dispatch, row-range splitting, per-call quantisation of
the activation, or work that is serialised around the call -- is eating six sevenths of the dense budget.

Closing it would take prefill from **55.8 to 38.1 ms/token, 17.9 -> 26.2 tok/s**, with no new kernel, no new format and no gate risk,
because the arithmetic is unchanged and only the scheduling moves. That is a bigger win than every kernel idea in this file combined, and
it is the same lesson as the morning's default-path bug wearing different clothes: **the engine is not slow at arithmetic, it is slow at
arranging arithmetic.**

The next measurement is a straight line from here: the dense `nt` entry takes 1219 calls for 17 tokens (72 per forward = 3 per layer) and
each is a separate dispatch. Time one of those calls standalone at the same shape (the bench already can) and compare with the 20.7/72 =
287 us the engine spends -- 31.5 us is what the same call costs in the bench. Then the question is only where the other 255 us goes.

## RETRACTED (immediately): the 6.8x gap was my own bench measuring L3, not DRAM (2026-12-02)

The section above claims the engine's dense path runs 6.8x below its kernel, from "the same function, same shapes, 168 GMAC/s standalone".
That number was taken with a **5.3 MB tensor in a 30 MiB L3**, i.e. the bench was measuring cache, not the memory the engine actually walks.
Re-ran with the working set pushed past L3:

    n_out= 2304 ( 5.3 MB)  thr=8, 50 iters:   72.1 us  78.3 GB/s   73.7 GMAC/s
    n_out=12000 (27.6 MB)  thr=8:            359.3 us  81.7 GB/s   76.9 GMAC/s
    n_out=40000 (92.2 MB)  thr=8:           1343.3 us  72.9 GB/s   68.6 GMAC/s

So the honest ceiling on this box is **~73 GMAC/s / ~78 GB/s from DRAM**, which matches the independent `tools/membw.c` figure of
75.03 GB/s. (The earlier 168 GMAC/s appears only when the tensor fits in L3 *and* the loop repeats it 200 times -- 31.5 us at 200 iters
versus 72.1 us at 50, same tensor, which is the tell I should have read.)

Corrected position:

    dense  24.6 GMAC/s = 34 % of the DRAM-bound ceiling  ->  2.96x headroom
    MoE    ~29 GMAC/s  = 40 %                            ->  2.5x  headroom
    dense at ceiling: 509.6 M MACs -> 7.0 ms/token (not 3.03)
    prefill if dense closed: 55.8 -> 42.1 ms/token = 23.8 tok/s (not 26.2)

**Both paths sit at roughly a third to two-fifths of the memory ceiling, and that is the real shape of the remaining work**: neither a
6.8x scheduling catastrophe nor a kernel at 20 % of compute peak, but a memory-bound engine running at ~35 % of achievable DRAM
bandwidth. The levers that matter for a bandwidth-bound path are traffic reduction -- reading each weight byte once per batch rather than
once per token, which is precisely what the panel does -- not instruction-level tuning.

Eighth withdrawal of the day, and again the instrument's premise rather than its arithmetic was wrong: a benchmark is only evidence about
the memory hierarchy it ran in. Quote the working-set size beside any bandwidth number.

## The dense MAC figure is void too -- impossible-rate check again, on my own estimate (2026-12-02)

Every dense throughput number in the two sections above rests on "509.6 M MACs/token", which I computed as
`3 projections x 2304 x 3072 x 24 layers` from the *names* of the attention tensors. Test it against the measured call count:

    72 dense calls per forward x 287 us = 20.7 ms
    509.6 M MACs/token x 17 tokens      = 8.66 GMAC in 20.7 ms
    => 419 GMAC/s against a 73 GMAC/s DRAM ceiling  -- impossible by 5.7x

So the per-token MAC estimate is wrong, exactly as the previous one was, and for the same reason: I built a denominator from shapes I
assumed rather than from what the engine actually multiplies. The type census alone contradicts it -- 747 `ty8` calls for the whole run
is not 72 full-size 2304x3072 projections per forward across 24 layers plus generation.

**What survives, and it is only this:** the dense `nt` entry costs 287 us per call, 72 calls per forward, 20.7 ms/token. Those are three
measured numbers. Everything derived from them -- GFLOPS, percentage of ceiling, "2.96x headroom" -- is void until the call count and the
per-call shape are read out of the engine rather than assumed from tensor names.

The fix is small and already half-built: the census holds `ni` and `no` per record (`in2_cs`), so a `sum(ni*no*n)` line beside the
existing total gives the true MAC count per forward from the engine's own records. Until that line exists, no dense efficiency claim is
allowed in this file.

That is the ninth withdrawal today and the second in a row caught by the same one-line check: **a rate above the machine's ceiling means
the denominator is fabricated.** The rule has now caught two of my own estimates and zero of the engine's behaviour.

## MAC counting now comes from the census, not from tensor names (2026-12-02)

`in2_cs_report()` gains a `sum(ni * no * n)` over its own records, so the MAC count is read out of what the engine multiplied instead of
being estimated from shapes. First readings, same 16-token prompt:

    threads=1  CS TOTAL matvec 1.715 s over  1257 calls,  5.20 GMAC   ->  3.0 GMAC/s
    threads=8  CS TOTAL matvec 4.201 s over 14266 calls, 57.00 GMAC   -> 13.6 GMAC/s (thread-seconds)

Read correctly, against the 73 GMAC/s DRAM ceiling measured by `tools/membw.c`:

- The thread-seconds figure has to be converted to wall before it means anything: 57.00 GMAC over 4.201 thread-seconds on 8 threads is
  ~1.39 s of wall, i.e. **~41 GMAC/s, or ~56 % of the DRAM-bound ceiling.** That is a materially better engine than the two withdrawn
  estimates said (34 %, then "6.8x off"), and it is the first dense/everything figure in this file whose denominator came from the engine.
- The engine executes **11x more matvec calls at 8 threads than at 1** (14266 vs 1257) for the same work. That is the thread-mode dispatch
  noted earlier, now quantified: the parallel path does far more, smaller calls. It is also why the MAC totals differ by 11x between the two
  runs and why no single "MACs per token" number exists -- the count is a property of the threading mode.

Where this leaves the goal: nothing in today's measurements supports a 3x or 6.8x dense catastrophe. The engine runs at roughly **half of
achievable DRAM bandwidth** on this 2-bit model, which is a normal place for a memory-bound quantised inference engine to be, and the
remaining gains are the ones already identified -- fewer bytes per visit (the panel) and fewer calls per forward (the 11x call count is
the obvious suspect for the other half).

Twenty-plus commits today, nine withdrawn numbers, and the ledger is now written so that the next session starts from figures with named
denominators rather than from conclusions with none.

## The census "11x call inflation" is per-thread accounting, and the census does not cover the experts (2026-12-02)

Two checks on the numbers added in the previous section, both of which fail:

    calls ratio   14266 / 1257 = 11.35x
    MACs  ratio   57.00 / 5.20 = 10.96x

Calls and MACs inflate by the same factor, so this is not the engine splitting work into more, smaller calls -- it is **the census
accumulating per thread**. `in2_cs_add2()` is reached inside parallel regions, so every worker adds its own call and its own MACs to one
global record, and the 8-thread figures are thread-sums wearing the same units as the 1-thread figures. The "11x more calls" sentence in
the section above is therefore wrong and is withdrawn; there is no evidence of call inflation at all.

Then the second check, which is worse: the census total at 1 thread is **5.20 GMAC for a 17-token run**, and the expert path alone is a
hard architectural floor of 8 experts x 2304 x 2304 x 24 layers = 1.02 GMAC per token, i.e. **17.3 GMAC for 17 tokens**. The census
reports less than a third of the compute the model must perform. So the census under-covers the engine -- most plausibly it never sees the
expert matvecs, which is the same coverage gap that made `PHASE` and `CS` disagree by a factor of 2.7 earlier in the day.

**Consequences, stated plainly:** no figure derived from `CS TOTAL` is a statement about the engine's whole work, and none of them may be
compared to the DRAM ceiling. The census is a per-shape *relative* table -- genuinely useful for "which shape is expensive" -- and it is
not a total. The only totals that have ever closed against wall in this file are `PHASE` (moe + nt) and `FWDSPLIT`.

Tenth withdrawal. The pattern across all ten is now unambiguous and worth the space it takes: **the arithmetic of an instrument is rarely
wrong; what it covers, and in which units, almost always is.** Every one of today's errors was a coverage or unit mistake -- sub-stage
timers, thread-sums, cache-resident benchmarks, fabricated denominators -- and not one was a broken clock.

## FIXED: the census is master-only now, and the two thread modes finally agree (2026-12-02)

`in2_cs_add2()` returns immediately when `omp_in_parallel()`. Same run, both modes:

    threads=1  CS TOTAL matvec 1.708 s over 1257 calls, 5.20 GMAC
    threads=8  CS TOTAL matvec 0.353 s over  960 calls, 4.61 GMAC

Before the fix the same pair read 1257 calls / 5.20 GMAC and 14266 calls / 57.00 GMAC. The remaining difference (960 vs 1257, 4.61 vs
5.20) is what it should be: with eight workers the master sees fewer, coarser calls, because the parallel path hands whole row ranges to
workers that no longer record individually. **12 % apart on calls and 11 % on MACs, against 11x before** -- that is the difference between
an instrument and an artefact.

The 8-thread matvec total, 0.353 s, also matches the independent `PHASE nt` reading of 0.347 s for the same forward, so the census and the
phase counter now agree on the dense path. That is the first time two instruments in this file have agreed without a reconciliation
argument.

Still true and still stated: the census covers ~5 GMAC against the expert path's architectural floor of 17.3 GMAC, so it remains a
per-shape relative table and not a total. The difference from before is that the gap is now a known coverage boundary with a cause
(the expert matvecs are billed elsewhere), not a unit error that silently doubled or decupled every number it touched.

## The master-only fix traded inflation for a coverage hole; the real shape of the census bug (2026-12-02)

The guard fixed the units and broke the coverage, and the two live in different places:

1. **`in2_matvec_quant_nt()` bypasses the census entirely for single-token work.** `:4726` reads
   `if (nt <= 1 || n_out < 2 * nt) return in2_matvec_quant_impl(...)` -- the `_impl` call is not wrapped by `in2_cs_add2`, so every
   expert matvec that takes the nt path with one token is invisible to the table. That is why the 1-thread total (5.20 GMAC) sat below
   the expert path's floor of 17.3 GMAC: the path that does most of the arithmetic is the path that is not counted.
2. **The master-only guard then removed the other half.** The MoE call sites (`:5382`, `:5512`, `:5547`, `:5590`) run inside OMP regions,
   so with the guard in place their records are skipped as well. Net effect: the 8-thread table kept the dense shapes and lost the experts,
   which is the opposite of what a coverage fix should do.

So the census has never covered the MoE at either thread count, by two different mechanisms, and the earlier "11x inflation" and today's
"5.20 GMAC" are both consequences of that single design flaw: **per-shape attribution and totals were the same data structure, and that
structure is not thread-safe or complete.**

The correct fix, recorded here rather than half-built: keep the master-only per-shape table for *relative* attribution (which shape is
expensive), and add a separate lock-free total -- two `_Atomic long long` counters for calls and MACs, bumped at the top of
`in2_matvec_quant` **and** `in2_matvec_quant_nt` before any dispatch, threading branch or early return. One atomic add, no linear scan,
no `strncmp`, and a total that is true regardless of which path ran or how many threads ran it. Until those two counters exist, no figure
from `CS` is a total and the DRAM-ceiling comparisons in this file have no denominator.

That is the eleventh correction, and unlike the previous ten the fault is architectural rather than arithmetic: an instrument that mixes
"where did the time go" with "how much work was done" will always eventually report one of them wrongly.

## FIXED properly: true totals are path- and thread-independent, and the engine runs at 52 % of the DRAM ceiling (2026-12-02)

Two `__atomic` counters bumped at the top of **both** public matvec entries, before any dispatch, threading branch or f32/early return, with a
thread-local re-entrancy guard so a counting entry can never count itself twice:

    threads=1  CS TRUE TOTAL 13081 calls, 52.443 GMAC
    threads=8  CS TRUE TOTAL 13081 calls, 52.443 GMAC

**Identical to the digit.** That is the property the census never had, and it is what makes the following numbers quotable:

    1 thread:  wall 5.16 s  -> 10.2 GMAC/s
    8 threads: wall 1.39 s  -> 37.7 GMAC/s = 52 % of the 73 GMAC/s DRAM ceiling
    coverage:  52.4 GMAC vs the expert floor of 1.02 GMAC/token x 17 = 17.3 GMAC  ->  now covered, finally

So the engine performs ~38 GMAC/s of the ~73 GMAC/s this box can stream from DRAM. **Just over half of achievable memory bandwidth**, on a
2-bit quantised model, with the oracle at 15/15. That is the honest state of the goal, and every earlier figure in this file -- 34 %, 20 % of
compute peak, "6.8x off its own kernel", "11x call inflation" -- was an artefact of an instrument that confused *where time went* with *how
much work was done*.

The remaining 2x is a memory-traffic and call-granularity problem, exactly as the panel/PR #27402 direction says, and for the first time the
denominator for measuring progress on it is trusted: 52.443 GMAC, identical at every thread count, printed with the run.

Eleven corrections today. The last one was architectural and got fixed rather than annotated, which is the only version that pays forward.

## The traffic probe does not work, and the 52 %-of-ceiling figure stays an assumption (2026-12-02)

Added a privilege-free proxy: `ru_minflt x 4 KiB` at exit should bound the bytes pulled through the page tables for mmap'd weights.
It reports:

    CS TRAFFIC 0.45 GB touched (108982 minor faults x 4 KiB), 0.01 B/MAC

That is impossible -- 52.4 GMAC at the model's own 2-bit density cannot be done from 0.45 GB, and the model file is 8.49 GB. So the proxy
is invalid for this workload: minor faults do not account for weight traffic when pages are populated in bulk (`MADV_WILLNEED`,
fault-around) or when the reads are served through a largepage mapping. A counter that cannot reach the lower bound of what is physically
required is not measuring traffic.

**Consequence, stated rather than papered over: there is no measured byte count for this engine on this box.** `perf` and `ncu` are both
unavailable here (the GPU profiler refuses on sm_120 and the counter interface denies user access), so DRAM traffic has no instrument.
Which means:

- "52 % of the 73 GMAC/s DRAM ceiling" is an inference that **assumes ~1 byte per MAC**. It is consistent with the wall time and the ceiling,
  and it is not a measurement. It stays in this file labelled that way.
- The MAC count (52.443 GMAC) and the wall time (1.39 s at 8 threads, 5.16 s at 1) are measured, path- and thread-independent, and can be
  quoted without qualification.

The honest ranking is therefore unchanged but properly labelled: ~38 GMAC/s of measured throughput, against a ceiling whose byte-per-MAC
assumption is the one unverified link. If a future session gets a working counter, the first thing to settle is bytes per MAC for the dense
tensor type versus the expert type -- 1.06 versus 0.25 changes every conclusion about which half of the engine to attack.

## Byte-per-MAC from the formats themselves: the engine is NOT bandwidth-bound, it is concurrency-bound (2026-12-02)

No counter is needed to settle bytes per MAC -- the block sizes are in this tree's own `llama/ggml-common.h` asserts:

    iq2_xxs  66 B / 256 weights = 0.2578 B/weight  (2.06 bits)
    iq2_s    82 B / 256         = 0.3203 B/weight  (2.56 bits)
    q8_0     34 B / 32          = 1.0625 B/weight  (8.50 bits)
    q2_0     18 B / 64          = 0.2812 B/weight  (2.25 bits)

The expert path is iq2_s and q2_0 -- the model's MACs are dominated by 2-bit types -- so:

    measured 52.443 GMAC over 1.39 s at 8 threads = 37.7 GMAC/s
    traffic at ~0.35 B/MAC = 18.4 GB -> 13.2 GB/s = ~18 % of the 73 GB/s DRAM ceiling
    ALU    37.7 GMAC/s vs ~900 GMAC/s AVX2 maddubs peak on 8 cores = ~4 %

**Neither ceiling binds.** The engine uses about a fifth of the memory bandwidth and about a twenty-fifth of the vector ALU, so the
"52 % of ceiling" figure in the two sections above is withdrawn -- it assumed 1 B/MAC, which is the q8_0 ratio, and the engine's work is
mostly 2-bit. What actually binds is concurrency:

    thread scaling 10.2 -> 37.7 GMAC/s = 3.7x on 8 threads
    inside the phases the scaling is better: moe 2.961 -> 0.592 s = 5.0x, nt 1.658 -> 0.353 s = 4.7x
    but PHASE covers only 74-78 % of wall at either thread count, so ~a quarter of the run is serial

So the engine is limited by having roughly a third of its work outside the parallel regions and by memory-latency concurrency inside
them (5x of an available 8x), not by bytes and not by the arithmetic. **That redirects the priority: the panel (traffic reduction) is worth
much less than I concluded an hour ago, and the serial quarter plus the 5-of-8 scaling are worth more.**

Two concrete targets, in order:
1. **The ~25 % outside the layer phases** -- lm_head, embedding, sampling, and the generator's own loop. One thread, every token, and no
   timer on it anywhere in this file.
2. **The 5-of-8 scaling inside the phases** -- the per-call row-split (`in2_rows_job`, chunk on 16-row boundaries) leaves the tail idle and
   re-dispatches per call; that is a concurrency defect with a known shape, not a bandwidth wall.

Twelfth correction, and the most consequential of the day: the engine is not memory-bound, so every argument built on memory ceilings --
including the panel-first recommendation -- was solving the wrong problem.

## The forward partition now closes, and the outside block is essentially serial (2026-12-02)

`FWDSPLIT` gained wall and the remainder, so `moe + nt + outside == wall` on one line:

    1 thread :  moe=2.949 s  nt=1.652 s  wall=5.052 s  OUTSIDE=0.452 s ( 9 %)
    8 threads:  moe=0.597 s  nt=0.356 s  wall=1.269 s  OUTSIDE=0.316 s (25 %)

    phases scale   4.601 / 0.953 = 4.8x on 8 threads
    outside scales 0.452 / 0.316 = 1.4x        <- essentially serial
    if outside scaled like the phases: wall 1.02 s, 1.25x faster prefill

**This is the first time a budget in this file has actually closed**, and it names the target precisely: a quarter of a forward is work that
barely parallelises at all. It is not lm_head alone -- the census puts `output.weight` at 0.054 s at one thread, an eighth of the block --
so the rest is embedding, sampling, the generator's per-token loop and whatever else runs between `in2_forward_at` returning and the next one
starting. That block has never had a timer, and it is now the largest identified win in the engine.

Two ways to read it, both worth keeping:
- **Amdahl, measured.** 4.8x from 8 threads inside the phases and 1.4x outside is exactly the shape that caps a whole forward at 3.7x.
- **A 1.25x prefill win that needs no kernel, no format and no bandwidth argument** -- only that this quarter be parallel or smaller.

Next probe is narrow: bracket the outside block the same way (`in2_forward_at` enter to first layer, last layer to return, and the generator's
gap between calls) and the 0.316 s splits into named pieces. Everything else in this file has an instrument now; this is the last blind spot,
and it is the one that is 25 % of the wall.

## The head timer says 0.000 s: the live head path is not the branch I bracketed (2026-12-02)

Bracketed the `output.weight` head block in `wubu_inkling2_model.c` (lines 477-635, brace-matched mechanically) into phase slot 3 and printed it:

    PHASE     moe=0.595 nt_impl=0.351  (sum 0.955 s)
    PHASE_HEAD lm_head+logits=0.000 s

Zero. So that branch is not executed on the default path -- there are at least three head branches in that function (`:478` the one
bracketed, `:646` the `IN2_HEAD_SERIAL` one, `:664` a `global_f32` one), and the live one is not the first. Which means the 0.316 s
"outside" quarter is **not** the head, contrary to the hypothesis I wrote one section ago.

The instrument stays (slot 3 is otherwise unused, the marks cost two `clock_gettime`s per forward, and it will report a real number the
moment the live branch is bracketed too). What does not stay is the guess: the outside block is embedding, sampling, the generator's own
loop, or glue between forwards -- and the way to find out is to bracket all three head branches rather than the one I happened to read
first.

Recorded because it is the cheapest possible version of today's most repeated lesson: **an instrument reading zero is either a zero or a
dead branch, and those two look identical until you find the live one.**

## The head measured directly: 0.069-0.080 s, and it is not the outside quarter (2026-12-02)

`IN2_HEAD_KERNEL=1` reports its own line, which settles the question the zero-reading timer could not:

    HEADCHUNK n_in=2304 n_out=8192: 24 calls, 0.069 s total, 2.87 ms/call, 8.6 ms/token (8 gen tokens)
    PHASE_HEAD lm_head+logits=0.010 s

24 chunks x 8192 rows covers the 201024-row vocabulary, so the head is **~0.07-0.08 s of a 1.38 s run** -- about 6 %, not the 25 % quarter.
A/B against the default path is flat to the millisecond (1.381/1.385 default vs 1.384/1.384 with the kernel head), which also tells us the
default fallback is not slow in the way the comment implies, and that the head has no meaningful headroom to win.

So the "outside 0.316 s" is **embedding, sampling, `in2_mix`, the final rmsnorm and the generator's own loop** -- the per-token work that
surrounds the layers. That is where the serial quarter lives, and it is now the only unmeasured block in the forward.

Worth stating plainly, because it cost three probes to establish: the head was the obvious suspect (a 463M-MAC projection over a 201024-row
matrix *sounds* expensive), and it is 6 %. The intuition that "the biggest matrix must be the biggest cost" was wrong, which is why the
budget is worth closing with instruments instead of shapes. The engine's own numbers have now contradicted my reading of the code three
times today -- the 17x per-call spread, the 6.8x kernel gap, and this.

## The outside quarter is inside the layer loop; the head and the prologue are 1 % (2026-12-02)

Marks at the end of the prologue and at the end of the layer loops (first `RUN_LAYER` and after the post-loop layers) split the remainder:

    FWDSPLIT #1 n_tok=17  moe=0.582  nt=0.348  wall=1.249  OUTSIDE=0.319 (26%)
             prologue=0.000  layers=1.237  tail=0.011

- **tail = 0.011 s (1 %)** -- norm + head + logits. Confirms the direct `HEADCHUNK` measurement (0.069 s across the whole run) and finally
  kills the "the head is the quarter" hypothesis with a number instead of a branch reading.
- **layers = 1.237 s** against moe + nt = 0.930 s, so **0.307 s of the layer loop is work that neither phase covers**.
- prologue reads 0.000, which is a placement fault on my side (the anchor line I used is not on this path), not a measurement of zero; the
  embedding gather is therefore still unmeasured but is bounded by whatever is left after the per-layer glue.

Cross-checked against `PHASE8` at the same thread count -- `mix 0.009 + kv 0.063 + relsink 0.021 + attn 0.106 + resconv 0.007 = 0.206 s`
beyond the `q`/`gate_wo` that belong to `nt` -- leaves roughly **0.10 s still unnamed even inside the layer loop**. So the serial quarter is
distributed: ~0.21 s of attention/KV/residual plumbing plus ~0.10 s of something with no scope at all.

The practical consequence: **the win is not one block, it is 24 repetitions of a small one.** 0.307 s / 24 layers = 12.8 ms per forward per
layer outside the two big phases, and each of those pieces (KV append, the residual-sink mix, the sliding-window attention) is short enough
that per-call overhead and narrow parallelism plausibly dominate their own arithmetic -- which is the same pathology as the 4.8-of-8 thread
scaling, seen at a smaller scale.

Recorded with the placement fault stated rather than hidden: a mark that reads 0.000 is a mark I have not yet verified is on the live path,
and today that exact mistake (the IQNT kernel, the ph3 branch) has already cost three probes.

## Correction: prologue = 0.000 was a REAL zero, not a placement fault (2026-12-02)

The previous section guessed that the prologue mark reading 0.000 was my anchor landing in the wrong function. It was wrong, and one debug line
settled it:

    MARK 0 at 0.000 (t0=298295.021)
    MARK 1 at 1.267 (t0=298295.021)

`in2_fwd_split_begin()` is called at `:131`, the first statement of `in2_forward_at`, and the mark at `:327` fires 0.000 s later. **The
prologue -- embedding gather, KV setup, buffer allocation -- is genuinely under a millisecond for a 17-token prompt.** `global_f32` on
`token_embd_norm.weight` is a 2304-element vector and the gather is 17 rows; there was never anything there to find.

That leaves the accounting much cleaner than the previous section implied:

    wall 1.279 s = moe 0.607 + nt 0.355 + layer-loop glue 0.307 + tail 0.011
    layer-loop glue = PHASE8's mix+kv+relsink+attn+resconv 0.206 + ~0.10 s still unnamed
    and 1.38 s process total - 1.279 s forward wall = ~0.10 s outside any forward (load, sampling, harness)

So the engine's serial quarter is **inside the 24 layer iterations**, ~12.8 ms each, and the ~0.10 s that is neither moe, nt, glue nor tail is
either the loop-core's extra passes or the full-attention layers' softmax path. Both are identifiable with one more mark; neither is the head,
the embedding, or the prologue.

Recorded because the pattern is now three-for-three today: **I guessed a fault in my instrument where there was a real measurement, and the fix
was one debug line, not a relocation.** A number that surprises you is a hypothesis, not an error -- the difference is a probe.

## SOLVED: the unattributed 18 % is the four full-attention layers, and nothing else (2026-12-02)

`IN2_TIMETY=1 IN2_VGAP=1` already prints per-visit unaccounted time; sorted by that field the answer is unmistakable:

    v=47 layer=23 dt=0.0547 phases=0.0000 unacc=0.0547
    v=29 layer=17 dt=0.0267 phases=0.0000 unacc=0.0267
    v=23 layer=11 dt=0.0244 phases=0.0000 unacc=0.0244
    v= 5 layer= 5 dt=0.0232 phases=0.0000 unacc=0.0232
    v=41 layer=17 dt=0.0225 ... v=17 layer=17 dt=0.0225

**Layers 23, 17, 11 and 5 -- precisely `is_full_attn_layer` (`il % attn_res_block == attn_res_block - 1`, block 6) -- own the entire
unattributed block.** Every other visit accounts for 0.0002 s of unaccounted time out of ~0.030 s. Summed over the two passes:
`total_unacc = 0.233 s`, i.e. **18 % of the 1.28 s prefill**, all of it in four layers out of twenty-four.

That closes the search that has run for several sections. It is not the head (0.011 s), not the prologue (<0.001 s), not embedding, not
routing, not per-call malloc -- it is the full-sequence attention path, and it is unaccounted because `wubu_inkling2_fullseq.c` has no phase
scope at all.

The arithmetic test says this should be nearly free: four layers of 17-token attention is ~17x17 score pairs per head over 2304 dims, single
milliseconds at worst. **0.055 s for one such layer is two orders of magnitude more than the math requires**, which points at the same
pathology as the rest of today: a serial or narrowly-parallel implementation of a tiny computation, in a file that never got an instrument.

Next step is now specific and cheap: bracket `wubu_inkling2_fullseq.c`, confirm serial versus parallel, and the 18 % is either recovered by a
parallel-for over heads or by not materialising the full sequence at all. The other 22 layers need no work for this particular win.

## Root cause of the 18 %: full-attention projections run SINGLE-TOKEN and therefore serial (2026-12-02)

`wubu_inkling2_fullseq.c:159` defaults `qkv_kernel` on, so the projections do take the quant path -- but the call site is
`in2_matvec_nt(ctx, &L->wq, xq + t*d, 1, d, qdim, qt)` **inside a serial `for (t = 0; t < n_tok; ++t)` loop**: one token per call.
And `in2_matvec_nt` at `:4726` begins `if (nt <= 1 || n_out < 2 * nt) return in2_matvec_quant_impl(...)` -- the nt path **forks to the
serial `_impl` for exactly the case the full-attention layer uses**.

    calls per forward: 4 layers x 4 projections x 17 tokens = 272, each nt=1
    measured 0.233 s / 8 visits = 29 ms per layer visit
    per call: 857 us for a 2304->2304 nt=1 matvec (~5.3 MB of weights) = ~6.2 GB/s
    DRAM ceiling is 73 GB/s, so each call runs at 8 % of bandwidth

So the four full-attention layers are slow for two compounding reasons, both already known to this file from other contexts:
1. **The batch is never used.** 17 tokens that share the same weight bytes are dispatched as 17 separate calls, so 5.3 MB is re-read 17 times
   per projection instead of once -- the exact amortisation the dense path already gets, and the reason the dense path improves with prompt
   length while this one does not.
2. **`nt <= 1` takes the serial branch.** Those calls cannot use the parallel row split at all, so the four layers that start from the *largest*
   single matvecs run single-threaded while the other twenty use eight threads.

The fix is one shape change, not a new kernel: pass the whole batch (`n_tok` tokens) to `in2_matvec_nt` per projection and let the existing
parallel row split do the work -- the arithmetic and the accumulation order per token are unchanged, so the oracle gate is expected to hold at
15/15. Expected recovery: 0.233 s -> ~0.01 s of a 1.28 s prefill, about **1.2x**, from four layers that currently receive no parallelism and
no amortisation.

This is the same lesson as the morning's bucketing gate, in the attention path: **the engine's problem is repeatedly that work which shares
weights is executed one item at a time.**

## Batching the Q projection alone is NEUTRAL -- reverted, and the 18 % is not where I said (2026-12-02)

Implemented the obvious version of the fix in the section above -- one `in2_matvec_nt` for all 17 tokens in the full-attention layer's Q
projection instead of 17 calls of one token -- rebuilt, and measured with the same instrument that found the problem:

    batched wq:  total_unacc 0.231 s   (before: 0.233 s)  -- unchanged
    wall:        1.329 / 1.380 s       (before: 1.381 / 1.385 s)  -- inside noise

So the hypothesis in that section -- "the per-token nt=1 dispatch is the cost" -- is **wrong for Q**, and the change is reverted rather than
kept as an unproven edit in the attention path. A neutral change with no measurement behind it is a liability, not an optimisation.

What the null result does buy is a boundary: of the full-attention visit's 29 ms, the Q projection is not it. Candidates that remain, in the
order they should be probed:
1. `in2_l2_clip` + the tau scaling loop per token -- both serial, both over `qdim`, both called `n_tok` times;
2. the K/V branch: `in2_shortconv_dynamic`, `in2_tensor_to_f32` on three norm vectors, the per-token `memcpy` + `in2_l2_clip` + per-head
   `in2_rmsnorm_unweighted` over NKV heads x n_tok, and four KV stores per token;
3. the `#pragma omp parallel` region itself: two `calloc`s per thread per visit, forked once per layer.

The lesson is the one this file keeps re-learning: **the call site that *looks* like the hot one is not necessarily the one that is.** The
instrument said "this visit costs 29 ms"; it did not say which of the five things in the visit costs the 29 ms, and I treated a plausible
reading as a measurement. The next probe brackets the visit internally -- `FP2` slots already exist for exactly this -- instead of assuming.

## WITHDRAWN: the full-attention layers are not slow -- they were simply billed to a different counter (2026-12-02)

Wired the existing `FP2` slots (which only ever printed on a path a 17-token prompt does not take) onto the `FWDSPLIT` line so the full-attention
visit splits internally:

    FULLSEQ loads=0.000 mix+gate=0.018 q=0.018 kv+conv=0.022 attn=0.016 gate+wo=0.040 mlp+moe=0.108  (sum 0.223 s)

The dominant slots are `mlp+moe 0.108` and `gate+wo 0.040` -- the same work the sliding layers do, and the same work `g_ph` counts in
`moe`/`nt` for *those* layers. Which means the "gap" was never missing time, it was **the same time counted on a different path**:

    full-attention layers:  0.223 s / 4  = 55.8 ms per layer
    sliding layers:         1.025 s / 20 = 51.3 ms per layer
    ratio                   1.09x

**The four full-attention layers run at essentially the same per-layer cost as the other twenty.** Nothing is 100x the arithmetic; nothing is
serial that shouldn't be; the `unacc=0.233 s` that this file chased for four sections is the full-attention layers' ordinary MLP+MoE work,
which simply does not pass through `in2_ph` because `wubu_inkling2_fullseq.c` has its own phase scopes (`FP2`) and the sliding path has
`g_ph`. Two instruments, one engine, and I read the absence on one as waste on the other.

Withdrawn from the two sections above: "18 % of prefill is unattributed", "0.055 s for one 17-token attention layer is 100x the arithmetic",
"the full-attention path has no instrument" (it has FP2, it was just never printed on this path), and the batching hypothesis that tested
neutral -- which is now explained rather than merely null.

**The corrected total picture for prefill**, which is the first complete and honest decomposition this file has had:

    1.27 s wall = 24 layers x ~52 ms + 0.011 s tail
    per layer: moe ~25 ms, dense ~15 ms, attention/KV/glue ~12 ms
    all 24 layers uniform within noise

That also retires the "serial quarter" framing: the forward scales 4.8x on 8 threads and there is no hidden serial block left to find. What
remains is that every layer does the same three things at the same speed, and the only way to go faster is to make one of them cheaper --
which puts the panel/traffic argument back in play, on a proper footing this time, because the work is uniform and measurable end to end.

## Where the 52 ms/layer actually goes, and why the per-call cost is the real target (2026-12-02)

With the budget closed and all three instruments agreeing, the MoE half decomposes cleanly. Per layer, 17-token prefill:

    136 expert matvec calls (8 experts x 17 tokens), moe ~25 ms  ->  184 us per call
    expert tensor 2304x2304: 1.5 MB at Q2_0, 1.7 MB at IQ2_S     ->  8.1 / 9.2 GB/s per call
    expert arithmetic: 8 x 2304 x 2304 x 17 = 722 MMAC            ->  28.9 GMAC/s
    at ~0.3 B/MAC that is 8.7 GB/s, i.e. 12 % of the 73 GB/s DRAM ceiling

So the MoE is at **12 % of DRAM and ~3 % of vector-ALU peak**, and the per-call figure is the whole story: 184 us to read 1.5 MB is 8 GB/s,
when the same bytes at streaming rate take ~20 us.

Two candidate causes were tested and eliminated:
- **OpenMP fork/join per call.** `IN2_THREADS=8` (the engine's own persistent job pool, which avoids OMP regions entirely) is neutral against
  `OMP_NUM_THREADS=8`: 1.364 / 1.386 s versus 1.383 / 1.401 s. The pool alone with one OMP thread is 2.94 s, so the pool is not a substitute
  for the OMP path either.
- **The measurement.** `CS TRUE TOTAL` (13081 calls / 52.443 GMAC, identical at 1 and 8 threads) and `PHASE` (moe + nt closes against wall)
  agree, so the 25 ms is real work, not accounting.

What is left is the kernel's amortisation: for `nt = 1` a row's IQ2/Q2_0 block is decoded and then used for **one** dot product. At `nt = 17`
the same decode serves seventeen. That is the entire reason the dense path improves with prompt length and the expert path does not, and it is
a *decode-amortisation* problem, not a bandwidth, ALU or scheduling problem.

Which makes the honest next step a narrow one: give the expert path a multi-token call that decodes each block once and folds the tokens that
chose that expert -- per expert, not per slot, and without changing the routing or the per-token summation order. `in2_moe_batch` exists and
measured 0.6x at the `n_tok >= 64` gate, but that gate was measured under the *old* bucketing default; it deserves one clean A/B now that the
default is inverted and the totals are trustworthy.

## Clean A/B: call-level expert batching is NEUTRAL, and the missing piece is an IQ2_S nt kernel (2026-12-02)

Re-ran `in2_moe_batch` now that the bucketing default is inverted and the counters are trustworthy, with a 96-token prompt (past its
`n_tok >= 64` gate), interleaved:

    default          4.268 / 4.254 s
    IN2_MOE_BATCH=1  4.261 / 4.238 s

Neutral -- 0.5 % apart, inside the run-to-run spread. So the old "0.6x" verdict was a measurement of a different default, not of the idea, and
the idea as implemented still buys nothing. **Batching at the call level is not the lever.** The engine already reorders the work; what it does
not do is reuse the decode.

The reason is in the kernels, and it is now visible:

- `dot_nt_iq2_xxs_1` (`wubu_iq_c11.c:1407`) exists -- decode each block once, fold up to `nt` activations, used by `rows1_16` at `:1465`. It was
  written for IQ2_XXS, where the card proved the shape pays 2.37x bit-exact.
- The experts' `gate_up` is **IQ2_S (type 16)**, which has no nt variant anywhere: `wubu_vecdot_iq.c` holds a scalar reference
  (`wubu_vec_dot_iq2_s_q8_k_scalar`, one dot at a time) and the engine's real path is in `quantized_matmul.c`.

So the 184 us per expert call is the decode of 1.5 MB of block metadata used for exactly one dot, and nothing in the IQ2_S path can amortise it
over tokens because no such kernel exists. That is the concrete build task, and it mirrors something already proven on this chip:

    add dot_nt_iq2_s(row, nb, act[], nt, out): decode each IQ2_S block once, fold the tokens that chose this expert,
    same operation order per token as the scalar path, so the 15/15 oracle contract is preserved by construction.

Expected effect if IQ2_S behaves like IQ2_XXS did (2.37x on the same shape): MoE 25 ms -> ~11 ms per layer, prefill 52 ms -> ~38 ms per layer,
i.e. roughly **1.35x prefill** from one kernel -- and it does not touch routing, the default path, or the gate.

That is the next concrete step, and unlike the last four it is a build, not a measurement.

## WITHDRAWN: decode amortisation is not the lever -- the nt kernel is bit-exact and 0.89x SLOWER (2026-12-02)

Built the thing the previous section asked for. `wubu_vec_dot_iq2_s_q8_k_nt()` in `wubu_vecdot_iq.c` hoists each block's four grid
decodes out of the token loop and folds every token that chose the expert, in exactly the scalar reference's accumulation order.
`tools/iq2s_nt_bench.c` then measures the same 2304-weight row against 17 activations both ways and checks bit-identity first:

    IQ2S_NT n_out=2304 nt=17 iters=20
      scalar 17x : 0.669 s  2.70 GMAC/s
      nt kernel  : 0.756 s  2.39 GMAC/s
      speedup    : 0.89x
      bit-exact  : YES (worst |d| = 0, 0 of 17 differ)

**Bit-exact by construction, as designed -- and 11 % slower.** So the hypothesis is dead, and the measurement says why: at nt=17 the grid
decode is one seventeenth of the work whether it is hoisted or not. Hoisting it buys nothing because it was never the cost. The arithmetic is.

Two things this also settles:
- **The engine's 28.9 GMAC/s is already the SIMD path**, because the scalar reference does the same MACs at 2.70 GMAC/s -- a 10.7x gap that is
  exactly what the AVX2 kernel contributes. Any discussion of the expert path that treats "the kernel" as the problem is looking in the wrong
  place: the kernel already delivers an order of magnitude over scalar.
- **The remaining headroom is not decode, not batching, not fork/join, not bandwidth** (all four tested and eliminated today across five
  measurements). At 28.9 GMAC/s against a ~228 GMAC/s bandwidth-implied ceiling at 0.32 B/MAC, the expert path is limited by the SIMD kernel's
  own throughput -- i.e. by instruction count per MAC, which is where `dpbusd`-style panel work (PR #27402) actually applies, and where the
  0.24 % PPL drift problem lives.

The kernel and its bench stay in the tree, unwired and documented as measured-and-rejected, exactly like `MAYA_IQ2_NT`: the next session should
not spend a day rebuilding a bit-exact nt path to discover it is 11 % slower. Four hypotheses eliminated by measurement in one day is the useful
output here, even though none of them made the engine faster.

## The gate is not the obstacle to `dpbusd`: integer dot products are exact in any order (2026-12-02)

The previous section ends by naming instruction count per MAC as the constraint, and pointing at the panel/`dpbusd` direction while flagging that
upstream's version costs 0.24 % PPL -- which our 15/15 exact-token gate cannot accept. That flag is correct about *their* construction and wrong
about the instruction, and the difference decides the next day's work.

Confirmed on this box:

    /proc/cpuinfo: avx2, avx_vnni        (no avx512f)
    gcc -march=native + _mm256_dpbusd_epi32: compiles, executes

`_mm256_dpbusd_epi32(acc, u8_weights, i8_activations)` accumulates **products of small integers into int32**. Our IQ2_S/Q2_0 path is already
integer arithmetic before the final float scale: `sumi = Σ q8[j] * grid[j] * (±1)` into `int`, then `bsum = ls1*sumi1 + ls2*sumi2`, then one
float multiply per block. Integer addition is associative and commutative and int32 cannot overflow at these magnitudes (|q8| ≤ 127,
grid ≤ 15, 256 terms: |bsum| < 2^19), so **the SIMD sum equals the scalar sum bit-for-bit regardless of the order the lanes reduce in.**

That is the crucial asymmetry with upstream: their 0.24 % PPL drift comes from re-quantising weights into an 8-row int8 *panel*, i.e. changing the
numbers. A `dpbusd` kernel that keeps the existing IQ2_S grids, the existing q8_K activations and the existing int32 accumulation changes only
*how* the same integers are added -- which is exactly the class of change our gate permits, and it is testable with the bench already in the tree:
`tools/iq2s_nt_bench.c` prints `worst |d|` and requires it to be 0.

The one genuine obstacle is arrangement: `dpbusd` sums groups of four byte-products, so an 8-lane vector covers 32 products and the 16+16 split
between `sumi1` (grids g0,g1) and `sumi2` (g2,g3) has to be recovered from the lanes rather than read off directly. That is a shuffle problem,
not a numerics problem -- which is the difference between a day of work and a day of arguing with the oracle gate.

So the next concrete step is: a `dpbusd` IQ2_S dot in the bench first, bit-exactness checked there, and only then wired into the engine behind an
env var with the gate as the arbiter. Same discipline that refuted the nt kernel in twenty minutes today, applied to the one hypothesis that
survived it.

## dpbusd prototype: 1.14x over scalar and NOT yet exact -- my wiring, not the instruction (2026-12-02)

First attempt at the `dpbusd` IQ2_S dot, in `tools/iq2s_nt_bench.c` only, never wired into the engine:

    scalar 17x : 2.70 GMAC/s
    nt kernel  : 2.39 GMAC/s   0.89x
    dpbusd     : 3.06 GMAC/s   1.14x vs scalar, 1.28x vs nt
    dpbusd exact: NO -- worst |d| = 115552, 17 of 17 differ

Two real bugs were found and fixed on the way (operand order -- `dpbusd` takes the **unsigned** operand first, so weights first and activations
second; and the block layout -- `qh` is `QK_K/32` = 8 bytes and `scales` 8 bytes, not 16, which the `static_assert` in `ggml-common.h` states
plainly and I had misread). After those, the result is *consistent* rather than garbage but still wrong.

The disagreement is **integer**, so it is not a rounding or reassociation effect -- it is a wiring error in my code, and that is the honest reading.
The two candidates, both checked and both plausible on paper: the sign application (negating the activation with a precomputed ±1 table indexed by
each sign byte) and the lane split that recovers `sumi1` from lanes 0-3 and `sumi2` from 4-7. One of them does not match the scalar's
`q8[j] * grid[j] * (±1)` ordering.

What this prototype does establish, and why it is worth keeping in the tree:
- `dpbusd` **runs on this chip** (avx_vnni) and is 1.14x the scalar reference even as a first, unoptimised attempt that still builds a 32-byte
  weight staging array and a 32-byte sign-masked activation array per 32-weight group.
- The staging arrays are the obvious next removal: the grid rows are contiguous `uint64` already and the sign mask can be applied to the loaded
  activation vector with a single `vpsignb`. Removing both is where the real multiple lives -- this version is roughly the instruction count of
  the scalar it beats.

Recorded as an unfinished prototype with a located defect, not as a result. The bench compiles and runs, the engine and the gate are untouched,
and the next step is mechanical: print `sumi1`/`sumi2` for one 32-weight group from both paths and diff them.

## dpbusd is now BIT-EXACT: the bug was int8 negation at -128 (2026-12-02)

One-line hypothesis, one run, resolved:

    dpbusd exact: YES (worst |d| = 0, 0 of 17 differ)     3.06 GMAC/s, 1.14x scalar

The dpbusd path negates the **activation** (the weight must stay unsigned for `vpbusedb`-style accumulate). Negating an int8 is exact for every
value except **-128**, which maps to itself -- and the bench's random activation bytes hit -128 constantly. The sums were then off by
`2*128*grid` per occurrence, which is exactly the magnitude of the 115552 discrepancy.

That turned out to be a real correctness dependency, not a bench artefact, so it was checked against the production quantiser rather than
assumed: `src/wubu_act_quant.c:73-74` clamps `q` to `[-127, 127]` (with the comment recording that ggml uses 127 and not 128 because at 128 every
magnitude runs 128/127 too small). **So our q8_K activations are already -128-free and the dpbusd negation is exact on the engine's own data.**

Three findings worth keeping from this prototype, in order of how much they matter:
1. `dpbusd` is bit-exact for this format, as the integer argument predicted, once the -128 case is excluded -- so the oracle gate is not a
   barrier to the panel direction, provided the clamp stays.
2. **The clamp is now load-bearing.** If any future path feeds unclamped q8_K into a dpbusd kernel, results go wrong by integers, silently, and
   only for satuating inputs. That deserves a comment at the clamp and a test, and neither exists yet.
3. At 1.14x over the scalar reference, this prototype is *not* yet the win: it still stages a 32-byte weight array and a 32-byte signed
   activation array per group. The next version loads the contiguous grid `uint64` straight into the accumulator and applies the sign with a
   single `vpsignb` on the vector -- that is where the multiple is.

The engine is still untouched and the gate is still 15/15; this is bench-only work that has now proven its correctness precondition.

## dpbusd, second version: 3.87x scalar, bit-exact -- and still 2.8x SLOWER than the engine's own kernel (2026-12-02)

Removed the two staging arrays the first version built per 32-weight group (a 32-byte weight copy and a 32-byte signed activation copy), in
favour of four `_mm256_set_epi64x` grid loads and a single `_mm256_sign_epi8` on the loaded activation vector:

    dpbusd      : 0.174 s  10.39 GMAC/s   3.87x vs scalar, 4.35x vs the nt kernel
    dpbusd exact: YES -- worst |d| = 0, 0 of 17 differ

That is a 3.4x improvement over the first prototype (3.06 -> 10.39 GMAC/s) from removing two arrays and a `vpsignb`, which confirms the
diagnosis exactly: the prototype's cost was staging, not arithmetic.

**But it does not beat the engine.** The MoE's effective 28.9 GMAC/s is already 2.8x this kernel, so the existing `wubu_vec_dot_iq2_s_q8_k_vd`
path is doing substantially better than a straightforward dpbusd formulation. Wiring this in today would be a 2.8x regression with a green gate,
which is precisely the shape of mistake this ledger has already recorded five times.

So the honest state of the panel direction after three days of work:
- The **numerics objection is dead.** `dpbusd` is bit-exact for IQ2_S on our data, verified twice (`worst |d| = 0`), with the -128 clamp as its
  one precondition and that clamp already present in `wubu_act_quant.c:73-74`.
- The **performance premise is unproven and currently false.** A clean dpbusd kernel at 10.39 GMAC/s is well behind the existing AVX2 path at
  28.9 GMAC/s. For the panel to pay, it has to preserve 8 rows of weights in registers and reuse each decoded block across a whole tile -- not
  merely rename the inner loop. That is the part upstream's PR actually does, and it is the part I have not yet written.
- The remaining 28.9 GMAC/s vs the ~228 GMAC/s bandwidth-implied ceiling is still unexplained by any of decode, batching, threads, bandwidth,
  or inner-loop instruction choice, all of which are now individually measured.

Next step, if this thread continues: either a genuinely tiled version (8 rows of activations against one decoded weight block, so the 32-byte
`vpsignb` and the horizontal reduction amortise 8x), or drop the thread and attack the dense path -- where the same 5.3 MB per call is still
read at 8 GB/s. The bench stays as the arbiter either way: `worst |d| = 0` is the entry ticket.

## CORRECTION, and the panel is ALIVE: the tiled kernel is 5.56x scalar and 4.1x the engine PER CORE (2026-12-02)

Two things happened in one step. First the tiling worked:

    tiled nt   : 0.121 s  14.93 GMAC/s   5.56x vs scalar, 1.44x vs dpbusd-per-row
    tiled exact: YES -- worst |d| = 0, 0 of 17 differ

Decode the weight side (four grid loads + the sign mask) once per (block, group) and fold all 17 tokens through it, and the rate goes
10.39 -> 14.93 GMAC/s with the arithmetic still bit-exact. That is the structure upstream's panel has, and it pays for the reason predicted:
the sign and the grid decode amortise over the tile.

Second, and more important: **the comparison in the previous section was invalid.** `tools/iq2s_nt_bench.c` is single-threaded -- it has no OMP
at all -- while the 28.9 GMAC/s I compared against is the engine's MoE rate *across eight threads*. Dividing by the machine rather than by the
core:

    tiled dpbusd, per core        : 14.93 GMAC/s
    engine MoE, per core (28.9/8) :  3.6  GMAC/s
    ratio                         :  4.1x in the kernel's favour
    if the tiled kernel scales like the rest of the engine: ~119 GMAC/s vs 28.9

So "the panel is 2.8x slower than what we have" was a units error of exactly the kind this ledger keeps catching -- single-thread benchmark
against a multi-thread engine -- and the corrected reading is that **a tiled dpbusd IQ2_S kernel is roughly four times the per-core throughput of
the current expert path, bit-exactly.**

Corrected standing of the whole panel thread, after three days:
- numerics: **cleared** (`worst |d| = 0` twice, -128 clamp precondition already satisfied in `wubu_act_quant.c:73-74`)
- kernel shape: **proven** (tiled, 5.56x the scalar reference, 14.93 GMAC/s single-threaded)
- integration: **not started** -- the engine still calls the per-token path, so no wall-clock win exists yet
- expected wall effect if the ~4x per-core figure survives threading: MoE 25 ms -> ~7 ms per layer, prefill 52 ms -> ~34 ms per layer, about
  **1.5x prefill** and a similar gain on decode's expert share

The next step is the one that has been deferred all day because the numbers kept moving, and now the numbers agree: wire `dot_dpbusd_iq2s_nt`
into the expert path behind an env var, gate it at 15/15, and measure wall clock with the same A/B discipline. The bench has done its job; the
question it could not answer is whether the per-core multiple survives call-site reality.

## The tiled kernel now lives in its owner, single copy, 14.86 GMAC/s bit-exact (2026-12-02)

`wubu_vec_dot_iq2_s_q8_k_dpbusd_nt()` moved out of the bench and into `src/wubu_vecdot_iq.c`, which already owns `iq2s_grid`, `ksign_mask`
and the scalar reference. The bench now calls the production function instead of carrying its own copy -- one owner per concern, and the
measurement still reproduces:

    tiled nt   : 0.121 s  14.86 GMAC/s   5.52x vs scalar, 1.43x vs dpbusd/row
    tiled exact: YES -- worst |d| = 0

The +/-1 sign table is initialised once behind `in2_sign_pm1_init()`, and the comment beside it records the precondition that makes the whole
thing exact: **the quantiser clamps q8_K to [-127,127], so negating the activation can never hit -128.** That clamp is now load-bearing for a
kernel that exists, not for a prototype, and the note sits where someone editing the quantiser will see it.

State of this thread, precisely: the kernel is **owned, tested, bit-exact, single-copy, and not yet called by the engine.** Wiring it into the
MoE requires gathering the tokens that chose a given expert and handing them to one call -- the same per-expert grouping `in2_moe_batch`
already builds (and which measured neutral on its own, precisely because the kernel it feeds was the per-token one). The kernel and the grouping
are the two halves that were each neutral alone, and neither has yet been measured together.

That is the next experiment and it is a clear one: `IN2_MOE_BATCH=1` (grouping) + the dpbusd kernel (rate), one env var each, measured
separately and then together, with the oracle gate at 15/15 as the only entry ticket. If the per-core 4x survives the call site, prefill goes
~52 ms -> ~34 ms per layer; if it does not, that is the single most informative negative this engine can produce, because it would say the
bottleneck is neither the kernel nor the grouping but something at the boundary between them.

## Integration site identified exactly; the pieces already exist (2026-12-02)

Wiring the dpbusd kernel into the CPU expert path needs three things, and all three are already present in `src/wubu_inkling2_fwd.c`:

1. **q8_K activations for every token**, already built and cached at `:652` -- `quantize_row_q8_K(X + i*d, cQb + i*nbk, d)` fills a
   `block_q8_K` array for `nb` rows with `nbk = d / 256` blocks per row.
2. **The raw weight pointer and row size**, already computed for the GPU sibling at `:660` --
   `wubu_cuda_resident_iq2_q8k_nt(idn, w, n_out * rb, cQb, nb, d, G, n_out)`.
3. **A per-token q8_K pointer array**, which is simply `cQb + t * nbk` -- the same layout the kernel's `q8p[]` takes.

So the CPU call mirrors the GPU one line for line:

    const void *q8p[MOE_TOPK];
    for (int k = 0; k < n_sel; ++k) q8p[k] = cQb + (size_t) token[k] * nbk;
    wubu_vec_dot_iq2_s_q8_k_dpbusd_nt(2 * DFF * d, out, n_sel, w + (size_t) e * rb, q8p);

with `token[k]` the tokens that chose expert `e` -- the grouping `in2_moe_batch` already computes.

**Why this was not done in this session:** the change lands inside the expert dispatch (`:5512`, `:5532`, `:5547`, `:5590`), which is the
hottest and most numerics-sensitive code in the engine, and it needs the per-expert token list hoisted out of the loop structure that currently
iterates tokens first. Writing that blind at the end of a long session is how a gate gets broken quietly; the specification above is the deliverable
instead, and it is complete enough to implement without re-deriving anything.

The two halves have now been measured separately and both are ready:
- grouping (`in2_moe_batch`): neutral alone, 4.261 vs 4.268 s at 96 tokens -- because it was feeding the per-token kernel
- kernel (`dpbusd_nt`): 14.86 GMAC/s, 5.52x the scalar reference, bit-exact, 4.1x the engine's per-core expert rate

Neither has been measured together. That single experiment is the whole remaining question for this thread, and every input to it is now
in the tree, tested, and named.

## The spec above was wrong in one detail: the kernel is a vec-dot, not a matvec (2026-12-02)

Reading the call site before writing the call caught it: `wubu_vec_dot_iq2_s_q8_k_dpbusd_nt(n, out, nt, w, q8p)` produces `nt` outputs for
**one weight row** -- in the bench it is called inside a `for (r = 0; r < n_out; ++r)` loop, one row at a time. The call shape printed in the
previous section would have handed it the whole expert slab and overwritten `G` with a single row's results, for every expert, silently.

So integration needs one more piece, and it must exist before anything is wired:

    void wubu_matvec_iq2_s_q8k_dpbusd(float *y, int n_out, int nt, const void *w, int64_t rb, const void *const *q8p);
        for (r = 0; r < n_out; ++r)  wubu_vec_dot_iq2_s_q8_k_dpbusd_nt(d, y + r*nt, nt, (const char*)w + r*rb, q8p);

with `y` laid out row-major (`y[r*nt + t]`) or transposed to the engine's per-token layout afterwards -- a detail that has to be decided
against how `G` is consumed downstream, not guessed. And the row loop is where the per-call cost reappears: 8192 rows x 8 experts per layer is
65k wrapper calls a layer, which is roughly the call count that made the per-token path slow in the first place. **A row loop that re-enters a
function 65k times will eat the kernel's win**, so the tiling has to be inside the matvec (decode a weight block once, sweep the whole tile of
rows and tokens) rather than wrapping the existing per-row kernel.

That is a real design step, not a wiring step, and it is the honest finding of this turn: **the measured kernel is the right arithmetic at the
right speed, but its granularity is one row, and the engine needs ~8 rows x 8 experts x 24 layers worth of them.** The next session should build
the matvec-shaped kernel with the tile inside it, verify `worst |d| = 0` in the bench at the new granularity, and only then touch the expert
dispatch. Doing it the other way round would have produced a 65k-call wrapper that measured slower than what it replaced, and I would have
blamed the kernel.

## The matvec-shaped kernel exists: one call per expert, 14.04 GMAC/s, 39168/39168 values exact (2026-12-02)

`wubu_matvec_iq2_s_q8k_dpbusd(y, n_out, rb, w, nt, q8p, d)` sweeps the rows inside the function and shares its arithmetic body with the
vec-dot through a `static inline dpbusd_row_iq2s` core -- one copy of the arithmetic, two entry points, which is the shape the covenant asks for.
Measured against the per-row loop it replaces:

    matvec      : 0.064 s  14.04 GMAC/s   1.35x vs per-row dpbusd calls
    matvec exact: YES -- worst |d| = 0 over 39168 values (2304 rows x 17 tokens)
    (for reference: tiled row loop 14.59 GMAC/s, per-row 10.40, scalar 2.70)

So the whole expert slab is now **one call per expert** rather than 2304 calls or 17 per-token calls, at 14 GMAC/s single-threaded and exact against
the reference on every one of the 39168 outputs rather than just a sample row. Against the engine's 3.6 GMAC/s per core for the expert path, that
is **~3.9x per core**, which is the number that justifies touching the dispatch at all.

One integration detail remains and it is a decision, not a guess: the kernel writes **row-major** (`y[r*nt + t]`) because that is what makes the
token fold contiguous, while the engine consumes **token-major** (`G + t*n_out`). Either the store is transposed inside the kernel (strided
writes, cheap for nt<=17 and 8 experts) or `G` is consumed row-major downstream (touches the consumer). The transposing store is the smaller
change and keeps the consumer's contract intact, so that is the choice the next edit should make -- and it needs one bench case proving
`worst |d| = 0` after the transpose, because a layout change that silently drops a token is exactly the class of bug that survives a green gate.

State of the thread, final for this session: kernel proven, matvec proven, both bit-exact, one owner, one arithmetic body. The engine still does
not call either, and the remaining work is one store layout plus one dispatch edit -- both now specified precisely enough to do without
re-deriving the measurements this file spent three days accumulating.

## Token-major store done: no transpose needed downstream, 14.78 GMAC/s, all 39168 exact (2026-12-02)

The matvec now writes in the layout the engine already consumes -- `y[t * n_out + r]`, i.e. `G + t*n_out` -- via a stride argument on the shared
row core (`ostride`), so the vec-dot keeps stride 1 and the arithmetic body stays single:

    matvec      : 0.061 s  14.78 GMAC/s   1.42x vs per-row dpbusd
    matvec exact: YES -- worst |d| = 0, 0 of 39168 differ

Slightly faster than the row-major version (14.04 -> 14.78 GMAC/s) and, more importantly, **the consumer's contract is untouched**: no transpose
loop, no second pass over `G`, no layout assumption for the dispatch edit to get wrong. The exactness check covers the full 2304 rows x 17 tokens
against the reference vec-dot, so a silently dropped token would show as a nonzero count here rather than as a slightly worse perplexity three
weeks from now.

Everything the dispatch edit needs now exists and is proven:
- `wubu_matvec_iq2_s_q8k_dpbusd(G_expert, 2*DFF, rb, w_expert, nb, q8p, d)`
- `q8p[t] = cQb + t*nbk` from the quantisation already cached at `:652`
- `w = base + ex * n_out * rb`, `rb = gguf_raw_size(16, d)` -- the same expressions the GPU sibling computes at `:616`
- output straight into `G + t*n_out`, token-major, exact

The only thing left is the guard (`IN2_MOE_DPBUSD`, default off), the type check (`ty == 16`), and one A/B -- which is the next edit and the one
this session has been building toward since the moe decomposition.

## Wired it, and it was WRONG and SLOWER -- reverted within the hour (2026-12-02)

The two things I said would decide the dispatch edit, decided against it on both counts:

    default            : 1.339 / 1.385 s   gen[0] id=11     logit=28.9834
    IN2_MOE_DPBUSD=1   : 1.501 / 1.511 s   gen[0] id=157729 logit=20.2757

**Parity broken** -- a different token, not a slightly different logit -- and **11 % slower**. Both, at the per-token call site. Reverted
immediately; the engine is back on `in2_matvec_quant` and the IDS line is correct again.

Two independent causes, and the second is the one worth remembering:

1. **The activation contract was assumed, not read.** `in2_moe_cpu_dpbusd` quantised the activation itself with `quantize_row_q8_K` and
   passed the blocks to the kernel. That is not what `in2_matvec_quant` does for an IQ2_S tensor -- whatever it does internally is the
   reference, and substituting my own quantisation changed the numbers. The kernel's own bit-exactness (`worst |d| = 0`) says nothing about
   this: it proves the kernel computes the same function as the *scalar reference on the same q8_K input*, not that my input matches the
   engine's. **Exactness of a kernel is conditional on its inputs, and I wired it without matching the input.**
2. **nt = 1 at this site**, so every advantage of the tiled kernel evaporates: one token per call means no tile to amortise the weight decode
   over, plus a fresh activation quantisation per call. The bench measured nt = 17 precisely because that is where the win is; calling it with
   nt = 1 tests the one shape it was never designed for.

That second point is the whole reason the dispatch edit was specified as an **expert-outer loop inversion** rather than a drop-in replacement, and
having tried the shortcut confirms it: at the per-token site the kernel cannot win, regardless of how fast it is in isolation.

So the thread's position is now sharper than it was this morning:
- the kernel and matvec are proven, exact, single-copy, and correctly shaped for tile-major work
- the tile-major shape only exists if tokens are gathered per expert first
- gathering per expert is `in2_moe_batch`'s job, measured neutral alone because it fed the per-token kernel
- **and the activation quantisation must come from the engine, not from a fresh call I write at the site**

The next edit is therefore exactly one thing: make `in2_moe_batch` call `wubu_matvec_iq2_s_q8k_dpbusd` with the q8_K blocks the engine has
already produced for those tokens. Every other combination has now been measured and lost.

## The expert slab is IQ2_XXS, not IQ2_S -- and the MoE has no token axis to tile (2026-12-02)

Two corrections, both of which invalidate a week of assumptions about where the dpbusd kernel could land.

**1. Type 16 is IQ2_XXS.** `include/gguf_reader.h:35` puts `GGML_TYPE_IQ2_S = 22`. Type 16 is IQ2_XXS, whose block is
`d(2) + qs[64] = 66` bytes, and `gate_up` row bytes 594 = 9 blocks x 66 confirms it against a 2304-wide row. The ledger has been
calling the expert gate_up "IQ2_S" for several sessions; it is not, and that is the type the dpbusd kernel was built for.
IQ2_S (22) is the unsigned-grid-with-sign-bits format the `vpsignb` trick needs; IQ2_XXS stores signed int8 grid bytes directly,
so `_mm256_dpbusd_epi32` cannot take it as the unsigned operand without a fresh abs/sign-mask pass. **The kernel is correct and
has no expert target in this model.**

**2. The tile axis for tokens does not exist.** `in2_rows_q8_nt()` -- the tiled multi-token version -- was already sitting in the
tree with *no call sites*, so an expert bucket of `nb` tokens rebuilt every IQ2_XXS grid in f32 while the q8_K row kernel did
the same rows ~3x faster per core. Wiring it took ten minutes and changed nothing:

    default            : 1.376 / 1.385 / 1.390 s   IDS identical
    ty16 nt>1 wired    : 1.384 / 1.390 / 1.394 s   IDS identical
    FWDSPLIT default   : moe=0.598 s
    FWDSPLIT wired     : moe=0.605 s

A marker inside the nt>1 arm **never printed**, even at 96 tokens. The reason is in the code comment at `:5295-5305`: expert
bucketing is off by default because it measures 0.60-0.66x. The router spreads 8 picks over 256 experts near-uniformly, so a
32-token batch still lands ~1 token per expert -- there is no sharing to amortise, and the per-token path wins. Every prefill
therefore reaches `in2_rows_q8` with `nt == 1`, which is why ROWSQ8 counts climb while `in2_rows_q8_nt` stays cold.

Reverted; the tree is byte-identical to the pushed commit.

**What this leaves.** The only reuse available in the expert path is over ROWS, not tokens: one activation vector is dotted
against 2*DFF rows, so the activation's 9 q8_K blocks are re-decoded 2304 times per gate_up. A row-tiled kernel that decodes
one activation block per block-index and streams the rows cannot reuse *weights* (each is touched once) but can reuse the
activation decode and the dpbusd sign setup. That is a different kernel from the one bench-measured at 14 GMAC/s, and it is
the only tiling shape the routing statistics permit.

Bookkeeping from this thread worth keeping: `in2_rows_q8` reaches 12.1 GMAC/s single-threaded on ty16 (401 us for 2304x2304),
against the engine's measured 3.6 GMAC/s per core for the MoE -- so the existing kernel is already ~3.4x the engine per core,
and the gap is scheduling and call shape, not arithmetic.
