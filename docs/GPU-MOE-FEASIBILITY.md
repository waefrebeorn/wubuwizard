# GPU MoE offload: feasibility, measured

Question: `wubu_backend_cuda.c` is unreachable (docs/MODULE-STATUS.md). Is wiring it worth it on an
8 GB laptop GPU, or is it a trap that looks like 25x and delivers a PCIe stall?

## The numbers that decide it

Read from the GGUF metadata (`inkling2_loop.*`) and the tensor table of
`Inkling-2-Mini-UD-IQ2_XXS.gguf`:

| quantity | value |
|---|---|
| layers / experts / used per token | 24 / 128 / 8 |
| hidden / expert-ff | 2304 / 1152 |
| model total | 7.892 GiB |
| expert weights (`ffn_gate_up_exps` 3.995 + `ffn_down_exps` 2.759) | **6.753 GiB (85.6 %)** |
| dense remainder | 1.139 GiB |
| **active per token** (8 of 128 experts) | **0.422 GiB** |
| VRAM | 8151 MiB = 7.96 GiB |

So: **the whole model cannot fit** (7.892 GiB of 7.96 GiB leaves nothing for KV or activations),
but **the expert set alone can** — 6.753 GiB leaves ~1.2 GiB, which covers the 576 MB KV at
ctx 1024 plus activations, tightly.

## What the CPU currently spends

`IN2_PHASE=1`, 8-token decode, bound pool: `PHASE moe = 0.691 s` → **86 ms/token** in the MoE path,
out of ~275 ms/token total (3.6 tok/s). MoE is ~64 % of forward, matching the earlier thread study.

## What the GPU would have to beat, and by how much

| scenario | bytes moved per token | at realistic bandwidth | time |
|---|---|---|---|
| experts resident in VRAM | 0.422 GiB | ~250 GB/s HBM/GDDR | **~1.8 ms** |
| experts streamed over PCIe (no cache) | 0.422 GiB | ~16 GB/s PCIe4 x8 | ~27 ms |
| one-time upload of all experts | 6.753 GiB | ~16 GB/s | ~0.45 s |

Both scenarios beat 86 ms — even the pessimistic "stream every expert over PCIe on every token"
case is ~3x faster than the CPU, and residency is ~45x the raw bandwidth. Compute is not the
constraint either. IQ2_XXS is ~2.06 bits/weight, so 0.422 GiB of experts is ~1.76 G parameters
active per token, i.e. ~3.5 GFLOP — about a millisecond at 4 TFLOPS, against a 1.8 ms bandwidth
floor. (An earlier draft of this line divided the byte count as if the weights were fp16 and got
0.84 GFLOP; the byte-vs-bit distinction matters at 2 bpw.)

**Conclusion: this is not a trap.** The MoE phase is exactly the shape GPU offload likes — a large
resident weight set, a small active slice per token, and a bandwidth-bound access pattern.

## What already exists

- `src/wubu_model_gpu.cu` (1559 lines) implements all 10 symbols `wubu_backend_cuda.c` needs,
  including `wubu_model_gpu_moe_experts`; `src/gpu_moe_kernel.cu` has the IQ2_XXS kernels.
- The backend vtable is complete and correct: `capabilities` claims CUDA GEMV / SSM / MoE / ATT.
- It compiles on this box: `nvcc -arch=compute_80 -code=compute_80` builds in 0.8 s. CUDA 12.0 has
  no sm_120 target, so this is forward-compatible PTX that the driver JITs — which is the working
  configuration for the RTX 5050 here, not a workaround to be replaced later.

## The bigger blocker: the experts are six different formats

The GGUF is mixed-quant per layer, not one type. Expert weight tensors only:

| format | tensors | GiB | GPU kernel support |
|---|---|---|---|
| Q2_0 | 17 | 1.513 | **none** |
| NVFP4 | 7 | 1.246 | **none** |
| IQ2_XXS | 7 | 1.142 | yes |
| IQ2_XS | 6 | 1.098 | **none** |
| IQ2_S | 5 | 1.013 | **none** |
| IQ1_S | 6 | 0.742 | **none** |
| **total** | **48** | **6.753** | **1.142 GiB = 17 %** |

Per layer (gate_up / down) it is genuinely mixed, e.g. `blk.0` IQ1_S/Q2_0, `blk.5` IQ2_XXS/NVFP4,
`blk.9` IQ2_XS/NVFP4, `blk.16` IQ2_S/Q2_0. So GPU MoE offload as currently written can cover at most
**17 % of the expert bytes**, and "one fused kernel" is the wrong shape for the problem: the work is
five additional dequantising dot kernels (Q2_0, IQ1_S, NVFP4, IQ2_XS, IQ2_S), each needing its own
parity gate against the CPU path before a single token is timed.

That is the real project, and it is worth stating plainly: the GPU lane is not "finish wiring", it is
"five kernels plus a dispatcher". The payoff arithmetic above (86 ms/token -> 2-27 ms) still holds
*if* coverage reaches most of the 6.75 GiB, because a partially covered MoE layer still pays the CPU
cost for the formats it cannot run.

Note the CPU side already has these paths (the engine dispatches ty16/ty17/ty19 and friends), so
each GPU kernel has a reference implementation to gate against rather than a specification to guess.

## The lane is also dimensionally wrong for this model — do not wire it as-is

Reading `wubu_model_gpu.cu::wubu_model_gpu_moe_experts` against `gpu_moe_kernel.cu`:

| quantity | kernel assumes | this model |
|---|---|---|
| expert intermediate width | `#define D_FF 512` (`DEF_D_FF` in wubu_moe.h) | **1152** |
| d_model | `#define D_MODEL 2048` in the kernel TU | **2304** |
| threads per block | `<<<1, D_FF>>>` = 512 | would be **1152 > the 1024 limit** |

The caller computes per-expert byte counts as `gguf_raw_size(type, D_MODEL * D_FF)` using its own
macros while the kernel consumes them with its own. For this model the caller would ask the kernel
to process 512-wide experts that are really 1152-wide, so the kernel reads ~44 % of each matrix and
the result is silent garbage — no error, no NaN necessarily, just wrong numbers. And at the real
width the launch would exceed 1024 threads per block and fail outright.

This is the same failure class as the 6x16 kernel that looked 15 % faster while writing columns
8-15 nowhere, one order of magnitude worse: there, a gate caught it before a timing was believed.
Here there is no gate at all, and the module is labelled "unreachable" rather than "wrong", which is
exactly how it would get wired by someone reading the vtable and believing it.

An interim guard now prevents the silent-wrong outcome: `wubu_gpu_moe_supports(d_model, d_ff)`
reports the shape the kernel was BUILT for, and `wubu_model_gpu_moe_experts` returns early with a
one-time message when the model's shape differs instead of handing the kernel byte counts computed
from other dims. Verified by running: `supports(2048,512)=1`, `supports(2304,1152)=0` for this
model, i.e. the GPU path declines and the CPU path stays authoritative.

So the sequence changes: **parameterise before measuring.**

1. Make `moe_expert_kernel` take `d_ff`/`d_model` as arguments (or template them), and tile the
   reduction across blocks instead of one block on one SM — a single block cannot use 8 GB of
   bandwidth no matter how wide the model.
2. Then measure GPU MoE alone against the CPU's 86 ms/token with the real 0.422 GiB active slice.
3. Then a logits parity gate against the CPU path, then backend selection behind a switch.

## What is actually missing

1. **The build lane never compiles the `.cu` files** for the CPU runner (`gen_fast` links only the
   C11 sources), so `wubu_backend_cuda_get()` has no implementation in that binary.
2. **Nothing selects the backend.** No env var, no dispatch: `wubu_backend_cuda_get()` has no caller
   anywhere in the tree.
3. **No harness with the real tensors.** `tools/vault/test_moe_gpu_direct.cu` hardcodes
   `D_MODEL 2048 / D_FF 512` and opens a Qwen3.6 35B file — it cannot measure this model.

## The order this must be done in

1. Build lane: add the `.cu` objects to a `gen_fast_gpu` target (keep `gen_fast` CPU-only so the
   parity oracle stays honest).
2. Harness: measure GPU MoE alone against the CPU's 86 ms/token, with the real 0.422 GiB active
   slice, **before** changing any decode path.
3. Only then: backend selection behind an explicit switch, and a parity gate comparing GPU and CPU
   logits on the same prompt — the 15-token oracle is the standard here.

Do not reorder these. Step 2 is the one that can still kill the idea, and it costs a harness
instead of a rewrite.

## Measured: a naive port loses to the CPU

`tools/spike_q2_0_gpu.cu` implements the biggest missing format (Q2_0) and gates it against
`dot_row_q2_0`. Parity holds on all four shapes tested, including a trailing partial block:

```
rows=64  n_in=2304 nb=36 worst_abs=7.451e-09 rel=1.656e-07 OK
rows=128 n_in=1152 nb=18 worst_abs=4.191e-09 rel=1.088e-07 OK
rows=1   n_in=64   nb=1  worst_abs=5.821e-10 rel=8.332e-07 OK
rows=33  n_in=2368 nb=37 worst_abs=4.657e-09 rel=1.388e-07 OK
```

Then the throughput, 128 rows x 2304 in, 200 reps:

| | time | rate |
|---|---|---|
| CPU `dot_row_q2_0` (AVX2) | 0.027 ms | 3.10 GB/s |
| GPU naive kernel | 0.183 ms | 0.45 GB/s (**0.15x**) |

Then the same thing with a warp per output row, lane-per-block (lanes take blocks of the SAME row,
which are contiguous, so 32 x 18 B per iteration coalesces; 64-element dots reduce by shuffle, and
activations sit in shared memory):

| shape | CPU AVX2 | GPU warp-per-row | ratio | parity |
|---|---|---|---|---|
| 2304 x 1152 | 0.235 ms (3.17 GB/s) | 0.016 ms (46.1 GB/s) | **14.5x** | rel 2.1e-07 |
| 1152 x 2304 | 0.240 ms (3.10 GB/s) | 0.019 ms (40.0 GB/s) | **12.9x** | rel 2.6e-07 |
| **per layer: 8 experts x 2304x1152 (6.0 MB)** | **1.906 ms (3.13 GB/s)** | **0.114 ms (52.3 GB/s)** | **16.7x** | rel 2.2e-07 |

Projected to a 24-layer token's Q2_0 experts: **45.8 ms on CPU vs 2.7 ms on GPU**. Q2_0 is 22 % of
expert bytes, so this alone is roughly a fifth of the 86 ms/token MoE cost.

Two honest caveats on that ratio. The CPU side is our own `dot_row_q2_0` at ~3.1 GB/s, which is
unpack-bound rather than bandwidth-bound — a better CPU kernel would narrow the gap, so 16.7x is
"versus the path we would replace", not "versus the best possible CPU". And the weights are resident
in VRAM in this benchmark: there is no per-token PCIe traffic, which is only true if residency
works. That is the risk list below.

The naive kernel is **6.6x slower** than the CPU. It launches one thread per output row — 128
threads, four warps, no vectorised unpack, no shared activations — while the CPU path does eight
floats per AVX2 instruction on ~89 KB that stays in L2. This is the useful result of the spike: it
shows the format is implementable and gateable in an afternoon, and that the GPU does not win by
existing. A winning kernel needs Q8_K activations, a tiled reduction and many blocks, i.e. the same
design work the IQ2 kernels got.

The micro-test is also ~3500x smaller than a real token's MoE work (192 expert matrices per token
vs 128 rows here), so it does not measure the real regime — it only sets the floor that a real
kernel must clear.

## Second format: IQ2_XS (1.098 GiB, 6 tensors), and the constant-memory trap

`tools/spike_iq2_xs_gpu.cu` does the same for IQ2_XS: 74-byte blocks (f16 d, 32 code words, 8 packed
4-bit scales) covering 256 elements in 8 groups of 32, with the warp-per-row shape turned into
lane-per-32-element-group. Gated against `dot_row_iq2_xs`: **4/4 shapes, rel 1.6e-07 … 2.4e-07**.

Two things were learned the hard way, both worth more than the kernel:

1. **`__constant__` memory is the wrong place for a lookup table indexed divergently.** Every lane
   reads a different grid entry, and constant memory only broadcasts when all lanes read the same
   word — otherwise it serialises. Moving the 4 KB grid from `__constant__` to `__device__` (L1/L2
   resident) took the kernel from **3.46 GB/s to 27.8 GB/s**, i.e. from 2.14x to **17.50x** versus
   the CPU, with parity unchanged. One qualifier, 8x of throughput.
2. **Test only shapes the format allows.** `n_in` must be a multiple of 256 for IQ2_XS. My first
   attempt used `n_in=1152` (4.5 blocks) and "failed" — because the CPU oracle reads a full block
   past the end of the input, so the two sides disagreed about garbage. That is a bad test, not a
   bad kernel. Tensor shapes confirm it: `ffn_down_exps` is `[1152, 2304, 128]`, i.e. 1152 output
   rows by **2304** dot-dimension, which is 9 x 256.

| format | per-layer (8 experts) CPU, production path | GPU | ratio | parity |
|---|---|---|---|---|
| Q2_0 | 1.936 ms (3.08 GB/s) | 0.116 ms (51.4 GB/s) | **16.7x** | 2.6e-07 |
| IQ2_XS | 3.868 ms (1.59 GB/s) | 0.221 ms (27.8 GB/s) | **17.5x** | 1.6e-07 |
| IQ2_S | 1.199 ms (5.67 GB/s, AVX2) | 0.074 ms (92.1 GB/s) | **16.2x** | 1.9e-07 |
| NVFP4 | 8.012 ms (1.49 GB/s) | 0.190 ms (62.7 GB/s) | **42.1x** (31.6x vs `_fast`) | 1.3e-07 |
| IQ1_S | 4.584 ms (0.90 GB/s) | 0.239 ms (17.4 GB/s) | **19.2x** | 3.1e-07 |

IQ2_S (`tools/spike_iq2_s_gpu.cu`) is the third format: 82-byte blocks, `qh` supplying the grid
high bits, two scale nibbles splitting the group into halves, x0.125 at the end -- and its reference
takes Q8_K activations, so the kernel works on int8 activations like the engine's own IQ2 paths.

Its first speed number was 153x, which was **wrong to quote**: I had timed the scalar reference,
while production uses the AVX2 path. Against AVX2 it is 16.2x (136x only against the scalar oracle).
The lesson is the one from docs/METHOD.md: compare against the path that would be replaced.

NVFP4 (`tools/spike_nvfp4_gpu.cu`) is not a ggml integer quant at all: a 36-byte block holds four
ue4m3 scales and 32 bytes of E2M1 codes, so the kernel decodes a LUT value times a per-16-element
scale. Lane-per-16-element-sub-block, 256 contiguous bytes per warp step, LUT in `__device__`.
Parity 4/4, rel 1.0e-07 .. 1.3e-07. The engine's `dot_row_nvfp4` runs at 1.49 GB/s, `dot_row_nvfp4_fast`
at 1.99 GB/s, so the honest ratios are 42.1x and 31.6x respectively -- the second is the one to quote.

IQ1_S (`tools/spike_iq1_s_gpu.cu`) closes the set: 50-byte blocks, 1-bit grid with a per-group delta
sign bit, gated against the engine's own `in2_dot_iq1s_f32`. Parity 4/4, rel 1.6e-07 .. 3.1e-07.

**Coverage is now 100 %**: Q2_0 1.513 + IQ2_XS 1.098 + IQ2_S 1.013 + NVFP4 1.246 + IQ2_XXS 1.142 +
IQ1_S 0.742 = **6.75 GiB of 6.75 GiB**, every format with a kernel that passes parity against a CPU
implementation in this tree.

## Five rules, each bought with a debugging cycle

1. **One warp per output row; lanes stride a contiguous run of THAT row.** One thread per row
   coalesces nothing and was 6.6x SLOWER than the CPU, not faster.
2. **Divergent lookup tables go in `__device__`, never `__constant__`.** Constant memory broadcasts
   only when every lane reads the same word. Moving a 4 KB grid cost one qualifier and bought 8x in
   the IQ2_XS spike and 6.5x in the production MoE kernel.
3. **Only test shapes the format allows.** IQ2_S/IQ1_S/XXS need `n_in % 256 == 0`; a "failure" at
   n_in=1152 was the CPU oracle reading past the end of the input, not a kernel bug. Real tensors
   confirm it: 1152 rows by 2304 dot-dimension.
4. **Grid values can be SIGNED.** IQ1_S stores int8 in a uint64; reading it as `uint8_t` turned
   -100 into +156 and produced results 500x off while looking plausible. The engine casts through
   `_mm256_cvtepi8_epi32` -- signed. Check the cast, not just the index.
5. **Compare against the path that would be replaced.** Timing IQ2_S against the scalar reference
   gave 153x; against the AVX2 path production uses it is 16.2x. Same for NVFP4: 42.1x against
   `dot_row_nvfp4`, 31.6x against `dot_row_nvfp4_fast`.

Ten of these hypotheses were wrong at least once, and every one was caught by gating before timing.

Projected to a 24-layer token, these two formats alone: **Q2_0 46.5 -> 2.8 ms, IQ2_XS 92.8 -> 5.3 ms**.

## The constant-memory tax was real in the production kernel too

Prediction: `gpu_moe_kernel.cu` keeps its IQ2_XXS grid and sign tables in `__constant__` with the
same divergent-lookup pattern, so it should pay the same tax. A/B'd on that kernel itself
(`tools/spike_moe_xxs_ab.cu` drives `wubu_gpu_moe_forward_experts` at its native 2048x512), same
values, only the memory space changing:

| table space | ms per 8-expert call | GB/s | checksum |
|---|---|---|---|
| `__constant__` | 12.574 | 0.5 | 2.412229e+02 |
| `__device__` | 1.947 | 3.3 | 2.412229e+02 |

**6.5x, identical checksum.** `__device__` is now the default and `WUBU_MOE_GRID_CONSTANT` restores
the old placement for future A/Bs (re-measured after the flip: 1.930 vs 12.273 ms, same checksum).

Note the absolute rate is still only 3.3 GB/s, against 51 GB/s for the tuned Q2_0 kernel — this
kernel is one block per expert (one SM) and also pays a 270 KB x 3 PCIe upload per expert per call in
this harness. The table fix removes a tax; it does not make the kernel good.

## Residency, measured against the real card

`tools/probe_vram.cu` allocates and then COMMITS (memset + sync, so the driver must back the whole
range) while the desktop is running:

| quantity | value |
|---|---|
| VRAM total as the driver reports it | **7.616 GiB** (not the 7.96 GiB on the box) |
| free with this process holding nothing | 7.512 GiB |
| expert set allocated (6.753 GiB) | **succeeded on the first attempt** |
| held after committing | 6.858 GiB |
| left free | **0.758 GiB** |
| pageable host-to-device upload | **15.41 GB/s** |
| cost to fill the expert set once | **~0.4 s** |

So expert residency is real, and the one-time fill is four tenths of a second. But the arithmetic
changed in a way that matters: only 0.758 GiB remains, and the KV quantised store is 576 MB at
context 1024 -- so **experts and KV cannot both live in VRAM for any context worth having**, and this
model advertises a 1M-token context. The design consequence: experts resident, attention and KV
host-side. Attention reads KV, MoE reads weights; only the MoE side needs the card.

## Correction: the "1.13x parallel efficiency" was not a measurement

An earlier revision of this document said the MoE section ran at 1.13x parallel efficiency with eight
threads, on the strength of 106 ms of CPU time against 94 ms of wall time. That comparison was
between two differently-scoped WALL timers (PHASE moe and PHASE8 mlp_moe), not CPU against wall, and
the number meant nothing. Measured properly, by running the same decode at different thread counts:

| threads | MoE wall, 8 tokens | token rate |
|---|---|---|
| 1 | 3.698 s | 0.84 tok/s |
| 2 | 2.059 s | 1.44 tok/s |
| 4 | 1.194 s | 2.35 tok/s |
| **8** | **0.867 s** | **2.95 tok/s** |

That is **4.27x on eight threads** -- the path is parallel, not serial. Total expert work accumulates
4.079 s of CPU time inside 0.852 s of wall, about 4.8x.

What the same exercise did find: the thread ceiling was a literal `if (n > 8) n = 8`, written when
this box was believed to have eight physical cores. It has sixteen (8 P + HT siblings, 8 E), so an
explicit request for more was silently clamped. The ceiling is now the physical core count from the
affinity layer -- and using those extra cores is a measured negative: 8 threads 3.60/3.63/3.67 tok/s,
12 threads 3.59/3.60/3.57, 16 threads 3.50/3.51/3.55. The E-cores add contention, not bandwidth.

Inside the MoE path, `PARTS moe` splits the expert work: **gate_up 72.4 %** (1.248 s), **down 25.9 %**
(0.452 s), gather/setup/route/scatter all under 0.01 s between them. Per thread that is 1.67 GB/s for
gate_up and 2.3 GB/s for down, which is inside the range the CPU spikes measured for these formats
(Q2_0 3.08, IQ2_XS 1.59, IQ2_S 5.67, IQ1_S 0.90 GB/s) -- so the path is near its kernel's limit and
more threads will not help it.

The obvious remaining idea was batching: read each expert slab ONCE for several tokens instead of
once per token. `IN2_BATCH_SPEED=1` measures it (4 tokens in one forward against four 1-token
forwards, batched arm first so both start from the same cache position):

    BATCHSPEED B=4 batched=194.02 ms/tok seq=216.16 ms/tok ratio=1.11x
                   moe batched=81.5 seq=69.4 ms/tok (0.85x)

**Batching makes MoE 17 % worse per token.** It saves 11-14 % end to end only because the non-MoE
phases amortise; the expert work gets more expensive. What that proves, without needing a new bench: each token still issues the same MACs (eight experts,
same dimensions) while the bytes it causes to be read fall to a quarter, and yet it takes 17 % longer.
A bandwidth-bound kernel cannot behave that way. **The path is not bandwidth-bound.** The likely
mechanism -- dequant unpack cost, or register/cache pressure from four activation rows through one
slab -- is a hypothesis, not measured here; what is measured is that reducing bytes does not help.

Which is the strongest argument yet for the GPU lane, and it is a different argument than the one
this document opened with: the card wins 16-42x on these kernels not because it has more bandwidth
but because its ALUs do the unpack in parallel. Anything that reduces BYTES helps a bandwidth-bound
kernel; the CPU MoE path is not that kernel.

## What that implies for a token

Per token the router selects 8 of 128 experts, i.e. **0.422 GiB of expert bytes**. At the measured
GPU rates (17.4 GB/s for IQ1_S up to 62.7 GB/s for NVFP4, so ~25-30 GB/s for the real mix) that is
**~15-18 ms**, against 86 ms today. End to end, with 189 ms of non-MoE work unchanged: ~275 ms ->
~204 ms, i.e. **~3.6 -> ~4.9 tok/s (+36 %)**.

That is a much smaller end-to-end number than the per-kernel ratios suggest, and it is the one that
decides whether this ships. A 16x kernel on a phase that is 31 % of the forward pass is a 1.4x token.

## Risks that remain unmeasured

- VRAM headroom: ~1.2 GiB must hold KV + activations **and** the display's own allocation
  (15 MiB now, but a browser can take hundreds). Tight enough to need a fallback path.
- Expert residency assumption: 8-of-128 per token means most experts are cold at any moment; a
  residency policy that uploads lazily will stall on the first token that hits a cold expert.
- No measurement yet of GPU vs CPU numerics for IQ2_XXS dequant — the CPU path has its own
  quantisation error budget, and parity must be gated, not assumed.

## The CPU baseline the GPU has to beat, and why the two MoE paths are not the same one

`moe_bench` times the 8-expert gate_up group exactly as decode calls it (nb=1, n_out = 2*d_ff rows of
d_model). Layer 12, type 16 (IQ2_XXS), 2304 x 2304 per expert:

    best 1.985 ms   21.40 GMAC/s   10.9 MB/group   floor@50GB/s 0.22 ms -> 9.1x

**9.1x above the memory floor.** The CPU expert GEMV is not waiting on DRAM, it is waiting on the
dequant unpack -- which is what the batching experiment showed from the other direction (four tokens
through one slab: the same MACs per token, a quarter of the bytes, 17 % longer).

That sets the prize in measured units rather than a percentage: gate_up is 1.985 ms per layer visit
and the layer is visited 24 times per token, so about 47.6 ms of the 94 ms MoE wall is this one
group. At the 16x the IQ2_XXS GPU kernel measured against the AVX2 path, that group becomes ~3 ms and
a 275 ms token becomes ~205 ms (+34 %).

Which brings up the structural fact that decides how to get it: **there are two MoE implementations in
this tree, and the one that runs this model's token has no GPU path at all.**

| path | who calls it | GPU? |
|---|---|---|
| `src/wubu_moe.c` -> `wubu_model_gpu_moe_experts` | `wubu_backend_cuda.c` (other model families) | yes, but `src/gpu_moe_kernel.cu` fixes `D_FF 512 / D_MODEL 2048` inside the .cu |
| the expert loop in `src/wubu_inkling2_fwd.c` | the inkling2 token — the thing this document is about | **no** |

The guard at `src/wubu_model_gpu.cu:995` does pass the runtime `WUBU_DIMS` (not a literal copy of the
kernel's constants), so for this model it correctly answers "not supported" and the GPU path declines.
The reason no `GPU MoE SKIPPED` line appears during a decode is simpler and worse: the inkling2
forward never calls that function at all.

So the integration is not "flip a flag". What is already built and unused is the useful part:
`src/wubu_cuda_iq2.cu` exposes a dimension-generic, identity-resident stack
(`wubu_cuda_resident_iq2_matvec`, `_q2_`, `_q6k_`, `_iq2s_`, `_q2_multi`, `_q2q8_nt`) that takes
arbitrary `K`/`rows`/`row_bytes` and keeps the slab in VRAM by id — exactly the shape this expert loop
needs, with no caller in the engine. The remaining work is to call it from `wubu_inkling2_fwd.c`
behind a flag and gate each expert's result against the CPU path before it is allowed to contribute.

## The wiring, measured: 3.6x alone, slower inside the engine, and why

`tools/slab_gpu_gate.c` loads one layer's real gate_up slab and calls both paths on identical
activations. Parity holds on all eight experts:

    layer 12  type 16  d_model 2304  d_ff 1152  experts 8  row 594 bytes
    worst rel 1.48e-07 across 8 experts
    one expert: 1.37 MB -> cpu 0.113-0.193 ms   gpu 0.068 ms
    group of 8 back-to-back on the card: 0.553 ms (19.8 GB/s)
    vs the engine's own group (moe_bench, 8 experts one-per-thread): 1.985 ms -> 3.59x

Then the same lane was called from the expert loop behind `IN2_MOE_GPU` (weak symbol, so a CPU-only
build still links and the CPU path stays the default). It made the token **slower**: gate_up went
from 156 ms/token to 635 ms/token, with 49 calls landing on the card and 409 on the CPU.

Two independent causes, both visible in that counter:

1. **The lane is not safe to call eight ways.** `wubu_cuda_resident_iq2_matvec` takes a global
   `g_lane_mutex` and synchronises a stream per call. Eight OpenMP threads therefore queue on one
   another and each pays a full host round trip; a 68 us kernel becomes a serialised ping-pong. The
   lane is a one-thread-at-a-time lane. The fix is one batched call per layer (all eight experts, one
   launch, one sync), not more callers -- and at 19.8 GB/s a group, the per-call round trip, not the
   kernel, is what dominates.
2. **One format is a third of the work.** Across the 24 expert layers: gate_up is type 16 (IQ2_XXS)
   in 7, type 17 in 6, 19 in 6, 22 in 5; down is type 40 in 7 and 42 in 17. A lane that speaks
   IQ2_XXS can only ever address a third of gate_up, and none of down.

The obvious fix for cause 1 was a batched entry point, so I wrote one
(`wubu_cuda_resident_iq2_group`: stage the activation once, launch all eight experts on one stream,
one sync) and measured it against eight single calls:

    group entry (one call, 8 experts): 0.526 ms  worst rel vs cpu 1.48e-07
      vs 8 single calls 0.552 ms -> 1.05x
      vs engine group   1.985 ms -> 3.77x

**1.05x. The round trips were never the cost**, so the stated reason for the 8-way slowdown was wrong.
What the arithmetic says instead: 1.37 MB in 68 us is ~20 GB/s, and the CPU path is ~5.7 GB/s per
thread. This lane is ~3.5x the CPU because its kernel runs at 20 GB/s -- the kernel is the limit, not
the call structure. (The engine's 156 -> 635 ms is therefore still unexplained by anything measured
here: in the tool a call costs 68 us, in the engine the 49 card calls cost ~10 ms each. That gap is
the next thing to measure -- slot re-uploads, contention across the eight threads, or both.)

So the honest position: the per-expert lane is proven correct and 3.5x, its kernel is at 20 GB/s, and
the engine integration needs lanes for five more formats (and a faster kernel) before it can beat the
CPU where the CPU is actually spending its time.

## In the engine: correct, and still slower -- with the real cause found

The `IN2_MOE_GPU` hook is back in the expert loop, and the NaN it produced the first time was **my bug,
not the lane's**. The first version replaced the CPU call together with the `else` branch that applies the
per-expert `gate_up` scale, so the card's correct product was never scaled. A diagnostic probe
(`IN2_MOE_GPU_PROBE`, which calls the lane into a scratch buffer and cannot change an output) printed the
in-engine truth:

    GPUPR il=5 e=6  ex=6  rb=594 wbytes=1368576 rel=1.28e-07 nonfinite=0 cpu0=16664.22070 gpu0=16664.22266
    GPUPR il=5 e=89 ex=89 rb=594 wbytes=1368576 rel=1.31e-07 nonfinite=0 cpu0= 4856.74854 gpu0= 4856.74902

Correct to 1.3e-07 inside the engine, for every expert including e=89. The lane was never wrong; the edit
was. That is the second time in this file that a plausible story about the card was really a bug in my own
code (the first was the operand swap in the GEMV mode).

### Where the time goes, measured in the engine

| measurement | value |
|---|---|
| warm lane call, in-engine, 1 thread | 0.44 ms |
| warm lane call, in-engine, 8 threads | ~0.44 ms |
| first call in a fresh process | 1511 ms (CUDA context + PTX JIT for a 1000 us kernel) |
| first call with the JIT cache warm | ~210 ms |
| `gu` per token, 8 tokens, 8 threads | card 2.56-3.27 s vs cpu 1.25-1.28 s |
| decode rate | card 3.28-3.36 tok/s vs cpu 3.63-3.64 tok/s |

**Correction, and it reverses the verdict above.** Those numbers were the distribution's tail, not its
body. Aggregating every card call in a run:

    GPUPROBE calls=190 total=0.014s mean=72.79us max=96.46us slow_over_5ms=0
    IQSTAT    slots=121 uploads=121 hits=259

190 expert calls cost **14 ms in total**, mean 73 us, and not one call exceeds 5 ms. (The print labels
microseconds as "ms" -- a bug in my own instrument, and it made the lane look 1000x slower than it is
until the total was read against the call count.)

So the 1.3 s gap between card `gu` (2.56-3.27 s) and CPU `gu` (1.25-1.28 s) is **one-time CUDA context
creation plus PTX JIT, charged to the first call inside the phase timer** -- the 1511 ms sample. The lane
in steady state is 73 us a call and the card phase is doing ~14 ms of work where the CPU needs ~1.3 s for
the same experts.

What that means: the lane is not slow, the measurement was contaminated by a one-off init in the timed
region. A warm-up at load time (outside every timer) should remove the entire apparent regression, and
the honest steady-state comparison has to be re-measured after that warm-up exists. It does not change the
sizing verdict -- 7.25 GB of experts against 7.6 GiB of VRAM, and one format covering 7 of 24 expert
layers -- but it does change "correct and slower" to "correct, and 90x faster per call than the CPU for
the experts it covers".

### The size reality that decides the design

    n_layer=48  n_expert=128  used=8  d_model=2304  d_ff=1152
    expert layers=24   gate_up bank=4289 MB   down bank=2962 MB   TOTAL=7.25 GB

Against 7.6 GiB of VRAM, of which the display takes a share. **The whole expert bank does not fit**, so
"keep the experts resident" is not available on this model at this size; only a selective cache is, and the
cold cost of bringing an expert in is what this file measured (0.35 ms of upload+repack in the tool,
~1.5 s on first touch from disk).

### Verdict

MoE offload is correct and is not, on this model, a win: it covers 7 of 24 expert layers (type 16 only;
17/19/22 and the 40/42 `down` are unimplemented in the lane), the bank is larger than VRAM, and the
per-call path costs two orders of magnitude more than the kernel it wraps. What would change that, in
order of leverage: one batched group call from the engine (the entry point exists and is verified), a
non-per-thread staging path, and lanes for the remaining formats. None of them is a wiring task, and the
flag stays off by default until one of them lands.

### What is NOT the cause (so the next fix is not wasted)

`gu` per token on the card vs the CPU, single-threaded, where there is no mutex contention and no
duplication of staging buffers:

    T=1  card 0.603 s/token   cpu 0.243 s/token
    T=8  card 0.797 s/token   cpu 0.318 s/token

The ratio is the same (~2.5x) at both thread counts, so the `__thread` staging duplication I named above
is **not** the explanation, and neither is the mutex. With one thread, ~24 card calls per token must
account for most of the card phase, which makes the per-call cost in-engine 10-20 ms against 0.068 ms for
the same call with the same parameters in `tools/slab_gpu_gate.c`. That gap -- identical call, identical
slab, two callers, 200x apart -- is the open question, and the probe that answers it is already built:
`IN2_MOE_GPU_PROBE` prints the lane's own milliseconds.

The next probe should time every card call (not the first 24), and print alongside it whether the slab's
pages were already resident (`mincore`) and how many slots the lane holds at that moment. The two live
candidates are page-fault traffic on the mmap'd slab and slot-table growth; the awkward part is that the
warm-up test moved the first call from 1511 ms to 210 ms without moving the rest, which fits neither story
cleanly.

### Steady state, measured with the init out of the timer: neutral

`wubu_cuda_iq2_warm()` is called after a successful load in `tools/inkling_gen.c`, outside every timer
(`WARM lane=ok`). Three runs against two:

    gpu  3.56 / 3.58 / 3.58 tok/s   gu 1.378 / 1.411 / 1.431 s   (card 190 calls, cpu 633)
    cpu  3.63 / 3.60       tok/s   gu 1.265 / 1.240       s

The GPU path is now **within 1-2 % of the CPU path -- neutral, not a win**, instead of the 2.5x "slower"
that the contaminated measurement reported. The arithmetic that predicts a win does not survive contact:
the lane takes 190 of 823 gate_up calls, and at 73 us a call that is 14 ms of card time replacing ~285 ms
of CPU time, which should have moved `gu` by 20 %. It moved by -150 ms instead, so the calls in the hot
loop cost ~0.8 ms each rather than 73 us.

That difference is the one thing left unexplained, and it is bounded and named: in the probe the slot is
already warm (the hook touched it first), while in the hot loop most calls are a first touch of an mmap'd
1.37 MB slab -- upload + repack measured at 0.35 ms in the tool, plus page-fault traffic on top. The next
step is not more wiring; it is to make the card path not depend on cold mmap reads (pre-fault the routed
experts, or touch them during the CPU's routing step which already reads the router weights).

**Final verdict for this model, as measured:** correct to 1.3e-07, 90x per warm call, and neutral
end-to-end. Not worth carrying for the three formats it does not speak, and its ceiling is a third of
`gate_up` because only 7 of 24 expert layers are IQ2_XXS. What would change the maths: all formats, the
batched group call from the engine, and pre-faulted slabs -- in that order.

### The pre-fault test: null, so the line is closed

`MADV_WILLNEED` on the exact slab range before each card call (switchable with `IN2_MOE_GPU_PREFAULT=0`):

    prefault on   3.08 / 3.54 / 3.56 tok/s   gu 1.374 / 1.419 / 1.405
    prefault off  3.55 / 3.51       tok/s   gu 1.402 / 1.424

No effect. Page faults were the last of the four hypotheses (call structure, staging duplication, timer
boundary, page-in) and it is also null. The residual ~150 ms over 190 calls -- roughly 0.8 ms a call
against 73 us measured in isolation -- stays unexplained, and it is 5-12 % of the token: small enough that
finding it would not change the verdict.

**Closed.** The lane is correct (1.3e-07), 90x per warm call, and neutral end to end on this model, with
a ceiling of a third of gate_up and no possibility of residency (7.25 GB of experts, 7.6 GiB of VRAM). It
stays in the tree off by default, with its gate tool and its four ruled-out hypotheses recorded. Reopening
it needs a reason bigger than 5 %: all six formats, or a model whose expert bank fits.

## The DOWN projection: 2.5x above the floor, so it is the wrong target

`tools/down_bench.c` measures `down` the way `moe_bench` measured `gate_up`, with row bytes from
`gguf_raw_size` rather than a hand-written block size (the two-copies bug from the tiling work started
exactly there):

    layer 12  down  type 40  2304x1152  row 1440 B  per expert 3.32 MB  experts 8
    best expert: 0.038 ms  70.2 GMAC/s  19.7 GB/s   floor@50GB/s 0.015 ms  -> 2.5x above floor
    group of 8 sequential: 0.303 ms per layer per token

Compare `gate_up`: **9.1x above the floor**. So `down` has 2.5x of headroom, not 9x -- it is much closer
to memory-bound, and compute work on it has far less to win than the same work on `gate_up` would have
had. That is a reason NOT to aim the next optimisation at `dn`, which is the opposite of what the phase
timers suggest (dn looks big because it is 56 ms/token, not because it is inefficient).

And the size of the gap between harness and engine is now the standing anomaly: `down_bench` says 0.038 ms
a call with eight threads in-expert and the group is 0.303 ms a layer, i.e. ~7 ms a token over 24 layers,
while the engine reports `dn` = 0.45 s per 8 tokens = 56 ms a token. Same kernel, same shape, one order of
magnitude apart. This is the third phase where the in-engine cost is ~10x the harness cost (gate_up, the
lane, now down), which makes it a property of the ENGINE, not of any one kernel -- the expert loop's
thread-per-expert mapping, the per-call setup around each matvec, or the phase timers themselves.

**That is the next investigation and it is worth more than any kernel work**: if the engine's own overhead
is 10x a phase's real cost, the fastest available win is not a faster matvec.

### Four lanes, four nulls: the engine's own cost is the thing

`IN2_GPU_Q` already routes type-42 `down` through `wubu_cuda_resident_q2q8_nt`. Measured against the same
run without it:

    gpuq  3.57 / 3.59 tok/s   dn 0.459 / 0.456
    base  3.63 / 3.61 tok/s   dn 0.447 / 0.450

Null, exactly like the IQ2 lane. So the scoreboard for GPU work in this engine is 0 for 4 -- IQ2 gate_up
neutral, the batched group entry 1.05x, prefault null, Q2Q8 down null -- while the standalone harnesses say
these same kernels do the same work in ~7 ms/token where the engine reports 56 ms.

The consistent story is not that the card is slow. It is that **the engine's expert loop costs ~10x what
the arithmetic of its kernels accounts for**, and no amount of moving work to the card changes that,
because the card is competing with the same overhead. Until that overhead is found and removed, any GPU
kernel here is optimising a fraction of a phase that is dominated by something else.

The next probe is therefore not about the card at all: instrument the `dn` iteration the way the MoE probe
instruments gate_up -- per call, with the lane's own milliseconds beside the phase timer's -- to see where
56 ms/token goes when the matvec accounts for ~7. The candidates are the per-iteration allocations around
the call (Xe/Ge/Ae/Oe), the scatter into the combined tensor, and the phase timer itself measuring a
broader scope than the matvec.

## The "10x engine overhead" was a missing division -- and the file said so

All three phases (gate_up, the IQ2 lane, down) looked ~10x more expensive inside the engine than in a
harness. There is no such overhead. The per-part counters are accumulated **inside** the
`#pragma omp parallel for` over experts (fwd.c ~4289) by every thread, so they are thread-time, not wall
clock. `in2_parts_dump()` even says so in the comment directly above the counters -- "on 8 threads the
per-part sums exceed the wall time" -- which I read past for a whole session.

The engine now prints the correction factor itself:

    PARTS moe   : setup=0.001 route=0.003 gath=0.001 gu=1.249 act=0.028 dn=0.452 ...
    PARTSWALL moe: thread-time 1.733s / region wall 0.541s -> x3.20

3.20, not 8, because the dynamic schedule does not keep eight threads busy on this shape. With it:

| phase | thread-time | wall | harness | agreement |
|---|---|---|---|---|
| gate_up | 1.249 s / 8 tokens | 48.8 ms/token | moe_bench 47.6 ms/token | 2.5 % |
| down | 0.452 s / 8 tokens | 17.7 ms/token | down_bench 7.3 ms/token (8 threads in-expert) | different mapping, see below |
| MoE region | -- | 67.6 ms/token | -- | -- |

`gate_up` agreeing to 2.5 % with an independently written tool is the check that the correction is right,
not just plausible.

Consequences, all of which dissolve rather than get fixed:

- the "engine has 10x of overhead, bigger than any kernel win" conclusion was wrong.
- the four GPU nulls are unremarkable: the phases are already within 2.5 % of their measured floor cost, so
  a lane has nothing to win by being 90x faster on a call that is already 1/3 of a well-used parallel loop.
- `dn`'s 17.7 ms wall against `down_bench`'s 7.3 ms is a real difference, but it is a **mapping** question:
  the engine gives each expert one thread (8 experts in parallel), while down_bench gave each expert eight
  threads. Both are 8-thread work; they are not the same schedule.

The lesson worth carrying: a counter's units are part of its value. This is the fifth time on this line that
an instrument, not the hardware, produced the finding -- swallowed branch, us printed as ms, timer boundary,
first-call sampling, and now thread-time read as wall.

## dn's thread mapping: already optimal, and cheaply proven so

Per-expert `down` time by threads-per-expert (`down_bench`, pinned to the 8 P-cores):

    T=1  0.203 ms  13.6x above floor     T=4  0.059 ms  4.0x
    T=2  0.109 ms   7.3x                 T=8  0.038 ms  2.5x

Three possible schedules for a layer's eight experts:

| schedule | wall per layer | per token (24 layers) |
|---|---|---|
| one thread per expert, all eight at once (**what the engine does**) | 0.203 ms | 4.9 ms |
| two experts at a time, four threads each | 0.236 ms | 5.7 ms |
| experts one after another, eight threads each | 0.303 ms | 7.3 ms |

The engine's mapping is the best of the three, and by a margin. Published GEMV work says the same thing
from the other direction: memory-bound GEMV saturates at one thread per core, so adding threads per core
does not help (ICL/UTK, *On the Design, Development, and Analysis of Optimized GEMV*: "the gemv routine is
memory bound and one thread per core is enough to saturate the bandwidth, thus increasing the number of
threads does not affect the performance"). Both the measurement and the literature say the same thing, so
this is closed rather than merely untested.

`dn` therefore has no scheduling win available; its measured per-call cost inside the engine (0.294 ms of
thread-time) is 1.45x the harness's 0.203 ms, which is per-call overhead in the loop, not a mapping error.

**Which leaves `gate_up` as the only large phase with a gap that is not explained.** `moe_bench` measures
its group at 1.985 ms sequential for eight experts (0.248 ms each); under the engine's own mapping that
would be 0.248 ms a layer, i.e. 6 ms a token, while `gu` reports 19.5-48.8 ms a token depending on the
divisor. That is a 3-8x gap on the largest phase, and unlike `dn` it has not been explained. The probe that
settles it is the same one used here: per-call thread-time against the achieved parallelism, computed
separately for the gate_up site rather than for the whole region.

## gate_up has no gap either -- and the number I compared against was 8-threaded, like the engine

`moe_bench` on one layer of each quant format, pinned, **one thread**:

    ty19 (layer 0)   7.264 ms/group   43.8x floor
    ty16 (layer 5)   5.617 ms/group   25.7x floor     <- the format every earlier measurement used
    ty17 (layer 9)   7.165 ms/group   29.2x floor
    ty22 (layer 16)  6.032 ms/group   22.2x floor

Two things fall out. First, the formats are within 30 % of each other, so the mixed-type model is not
paying a penalty on the layers the IQ2 lane cannot serve -- that hypothesis is dead. Second, and this is
the correction: the "1.985 ms per group" figure quoted throughout this file was measured with the default
OMP thread count, i.e. **eight threads**, while I then compared it to single-threaded numbers. At one
thread the same layer is 5.617 ms, a factor of 2.8 that is exactly the 3.2x sublinear scaling the region
shows.

So the accounting is consistent and there is nothing left to find in the MoE:

| phase | 8-thread cost | engine (wall) | verdict |
|---|---|---|---|
| gate_up | 24 x 1.985 = 47.6 ms/token | 48.8 ms/token | 2.5 % -- same number |
| down | 24 x 0.303 = 7.3 ms/token | ~17.7 ms/token | scheduling difference, mapping already optimal |
| whole MoE region | -- | 67.8 ms of a 275 ms token | 25 % of the token |

**MoE front closed.** Not by making it faster, but by establishing that it is already running at the cost
its own measured kernels account for, with the best of the three thread mappings, and with no format
penalty. Every GPU path is neutral, all four hypotheses for the phantom slowdown were null, and the one
real defect found on the way (the swallowed `else` scale branch that produced NaN) was mine and is fixed.

What is left of the token is not MoE: at 275 ms/token with ~68 ms in MoE, the remaining ~207 ms sits in
attention, KV and the dense projections -- which is where the next front is, and where none of this file's
findings apply.

## The dense projections: a 6.2x kernel win that the engine does not use

`tools/proj_bench.c` measures the dense matvecs against their own floor, on the same activation and timer
as every other bench in this file. Pinned, eight threads, layer 5:

    wq    type 14 (Q6_K)  3072x2304   5.81 MB   4.56 ms   1.6 GMAC/s   1.3 GB/s   39.3x floor
    wq    same, IN2_NT1_MT=1                     0.73 ms   9.7 GMAC/s   8.0 GB/s    6.3x floor
    wk    type  8 (Q8_0)  1024x2304   2.51 MB   0.86 ms   2.7 GMAC/s   2.9 GB/s   17.2x floor
    wo    type  8         2304x3072   7.52 MB   2.63 ms   2.7 GMAC/s   2.9 GB/s   17.5x floor
    wgate type  8         3072x2304   7.52 MB   2.62 ms   2.7 GMAC/s   2.9 GB/s   17.4x floor
    LM head type 23       201024x2304 246 MB    9.07 ms  51.1 GMAC/s  27.1 GB/s    1.8x floor

Three things, in order of usefulness:

1. **There is already a multi-threaded entry for the decode path and it is 6.2x faster** --
   `in2_matvec_quant_mt`, reached by `if (nt == 1 && getenv("IN2_NT1_MT"))` at fwd.c:4051, with the comment
   "Gated while it is measured". For `wq` it takes 39.3x above floor down to 6.3x. That is the single
   largest measured win sitting unused in this engine.
2. **The engine's `q` and `gate_wo` phases do not change when it is enabled** (0.348/0.321 s versus
   0.349/0.325 s for eight tokens), so those phases are NOT calling `in2_matvec_quant_nt` at `nt == 1`.
   Something else serves them. Finding which function they use is the next step, and it is a grep, not a
   rewrite.
3. The LM head is already good -- 27.1 GB/s, 1.8x above floor, and unaffected by the flag, so it is already
   on the threaded path. That is what a well-served matvec looks like in this engine, and it is the model
   the other three should match.

The wall breakdown for eight tokens (`IN2_PHASE=1`), which is where the remaining work is:

    q 0.349  gate_wo 0.321  mlp_moe 0.748  kv 0.138  attn 0.080  relsink 0.039  mix 0.007  (sum 1.687 s)

`q` + `gate_wo` are 30 % of the token and are 6-40x above their floor; the MoE is 25 % and is already at its
measured cost.

## RETRACTED: "PHASE8's labels do not match its writers"

I wrote that section after checking which functions *contain* `IN2_PH_SCOPE`, found `in2_moe` writing slot 1
(labelled `q`), and concluded the labels were fiction. **That was wrong, and the error was mine.** This file
has two independent phase mechanisms and I read the writers of one against the printout of the other:

* `TKPH(i)` accumulates into `in2_phase[i]` and is called at **eight sequential points in the layer body**
  (lines 3329, 3475, 3582, 3626, 3744, 3820, 3858, 3917) -- mix, q, kv, relsink, attn, gate_wo, resconv,
  mlp_moe in order. That is the array PHASE8 prints, and its labels are correct.
* `IN2_PH_SCOPE(var, idx)` accumulates into `g_ph[idx]`, a **different** array, used by the `PARTS` line.

So PHASE8's breakdown stands as published, including `q` at 43.6 ms/token and `gate_wo` at 40.1 ms/token
being real wall time in those two named phases, ~30 % of the token between them. `q` divided by the eight
full-attention visits is 5.45 ms/visit against `proj_bench`'s 4.56 ms for the `wq` matvec alone, which is
what the label claims and what the numbers support.

The lesson is the same one as the rest of this file, applied to myself: when two instruments disagree, first
establish that they are measuring the same channel. I compared a writer list with a printout without checking
that they shared an array -- and would have thrown away a correct breakdown on the strength of it.

What this leaves open is a different and more interesting question: `IN2_NT1_MT` makes the `wq` matvec 6.2x
faster in `proj_bench`, and if `q` really is ~5.45 ms/visit of which 4.56 ms is that matvec, gating it should
have shown up in the `q` phase. It did not, so the engine's `q` call site is not going through the wrapper I
gated. That is the next thing to look at, and it is a call-site grep.

### The threaded dense path: bit-identical, 6.2x on the matvec, ~1 % on the token

`IN2_NT1_MT` was only reachable from `in2_matvec_quant_nt`, which the dense steps do not call, so gating it
there changed nothing. It now gates `in2_matvec_quant` -- the wrapper every dense caller goes through -- with
`mt`'s own row bodies pointed at `in2_matvec_quant_impl` so it cannot re-enter itself.

Measured, three runs against two, eight tokens:

    IN2_NT1_MT=1   3.68 / 3.61 / 3.65 tok/s
    default        3.58 / 3.63       tok/s

**~1.2 %, which is noise.** And the oracle gate is 15/15 **identical** with the flag on, because the matvec is
row-parallel: every output row's dot product is unchanged and only the rows move between threads. So it is
safe, it is 6.2x on a bare `wq` matvec (39.3x above floor to 6.3x), and it is worth ~nothing end to end.

That is the third time the same lesson has been paid for on this line: a kernel can be 6x faster while the
token does not move, because the kernel is not where the time is. `proj_bench` measures a matvec; a token
is 72 layer visits plus everything between them.

It stays opt-in for a second, independent reason: `in2_matvec_quant` is also called from inside the MoE's
`omp parallel for` over experts, so enabling it globally spawns `wubu_in2_threads()` threads per expert from
inside a region that is already eight-way -- nested parallelism, which would oversubscribe the box. Wiring it
as a default needs the call to know whether it is already inside a parallel region, and that is a real change
rather than a flag flip.

### Where the `q` phase goes: not the matvec

`q` is 43.6 ms/token over eight full-attention visits, 5.45 ms each. The matvec inside it is called as
`in2_matvec_nt(ctx, &L->wq, xn, n_tok, d, qdim, q)` -- a **third** implementation, `in2_matvec_nt` ->
`in2_matvec_nt_impl`, which neither of the two gates I had tried can reach. That explains why gating
`in2_matvec_quant_nt` and then `in2_matvec_quant` left the phase unmoved.

Diverting the decode path to the threading wrapper made it **worse**, not better:

    base          q 0.348  kv 0.136  gate_wo 0.321   (sum 1.687 s)
    nt_impl -> mt q 0.461  kv 0.159  gate_wo 0.405   (sum 1.924 s)   +14 % on the token

So `in2_matvec_nt_impl` already owns the faster route for these shapes, and forcing it through a row-parallel
wrapper that is 6.2x faster on a bare `wq` matvec costs 14 %. Both things are true at once, which means the
matvec is **not** what the `q` phase is spending its time on: if it were, replacing it with something 6x faster
could not have made the phase 32 % slower. The remaining 5 ms a visit is the work around the matvec -- rope,
the q/k norms, and the layout conversions -- and that is where `q` and `gate_wo` would actually be attacked.

Consequence for `proj_bench`: its `wq` numbers (4.56 ms, 39.3x above floor, 0.73 ms with the thread wrapper)
describe `in2_matvec_quant_nt`, which the engine does not use for the decoder's projections. They are a real
measurement of a real function, and they are the wrong function. A bench that does not name the entry point it
times is measuring the tree, not the engine -- the same defect as the sweep that could not enumerate the
shipping modes, and the sixth time on this line that the number was right and the reference was wrong.

Reverted; oracle 15/15, 3.59 tok/s. The next step is to instrument *inside* the `q` phase rather than around
it: split TKPH(0)->TKPH(1) into matvec, rope, norm and layout, because that split is what would say whether
either phase is worth touching at all.

### The q phase, split: half matvec, half input preparation

Instrumented inside the phase, between TKPH(0) and TKPH(1) -- the input norm block, the projection, and the
per-head clip -- printed as `QSPLIT`:

    q = 0.346 s      QSPLIT norm=0.167   mm=0.178   clip=0.001

The parts sum to the phase total exactly, so the split is complete and there is no fourth thing hiding in it.
Per token: **22.3 ms in the matvec and 20.9 ms in the input-preparation block**, of whose `in2_rmsnorm` over
2304 floats is a microsecond, and the rest is the message-gated input construction (passes 2 and 3 give q/k/v
their own gated input and re-norm each).

This also corrects the previous section, which said "the q phase is not the matvec". It is half the matvec --
I had inferred the opposite from the fact that forcing the matvec through a 6x-faster wrapper made the phase
worse, which proves that *the wrapper's overhead exceeded its saving*, not that the matvec was cheap. The
matvec is 51 % of the phase and runs at 2.78 ms per visit (2.5 GMAC/s) through `in2_matvec_nt_impl`, against
`proj_bench`'s 4.56 ms for the same shape through `in2_matvec_quant_nt` and 0.73 ms through the threading
wrapper. So `nt_impl` is 1.6x faster than `quant_nt` and still 3.8x slower than the wrapper, which leaves the
wrapper's per-call fork/join -- paid 72 times a token -- as the thing that ate the win.

Two facts to carry forward, both measured rather than inferred: the matvec has 3.8x of headroom if its cost
can be had without per-call thread creation, and the input-preparation block is an equal-sized target that
nobody has looked at.

## A free 8 %: the OpenMP workers were parking between calls

The `q` split said the matvec is 51 % of the phase and 3.8x slower than the threading wrapper, which pointed at
per-call fork/join. The cheapest test of that is to stop the workers parking, and it is decisive. Eight tokens,
three runs each, pinned:

    base                          3.53 / 3.65 / 3.59 tok/s   mm 0.180    ->  3.59
    OMP_WAIT_POLICY=active        3.88 / 3.87 / 3.87        mm 0.149    ->  3.87   (+7.9 %)
    active + IN2_NT1_MT=1         3.92 / 3.88 / 3.91        mm 0.148    ->  3.90   (+8.7 %)

**The win is the wait policy, not the gate.** `IN2_NT1_MT` adds ~1 % on top and both are within noise of each
other, while the q matvec itself drops 17 % (0.180 -> 0.149 s for eight tokens) purely because the workers are
still spinning when the next region starts instead of being parked and woken 72 times a token.

Two things follow. First, the fork/join diagnosis was right, and the ceiling on fixing it well is ~8 % -- worth
having, not worth a rewrite. Second, the durable fix is the `thread_pool_global()` that already exists in this
tree (`include/thread_pool.h`, `src/thread_pool.c`): persistent workers, no OpenMP runtime involvement, and it
also removes the nested-parallelism hazard that kept `IN2_NT1_MT` opt-in. That is the change to make, and it has
a measured target to beat: 3.59 -> 3.87 tok/s.

Measured while idling at 53 C, so the spin does not cost thermal headroom on this box today; on a hot run it
would need re-checking, since spinning keeps the P-cores busy between regions.

### The 8 % is now the default, not an env var

libgomp reads OMP_WAIT_POLICY once, at its own library init, before main -- so setting it in the program is
not enough by itself. The decode entry re-executes itself once with the variable set (marker prevents
recursion, a caller's existing choice is respected, IN2_NO_REEXEC escapes):

    no environment at all   3.88 / 3.87 / 3.89 tok/s   mm 0.149
    IN2_NO_REEXEC=1         3.60 tok/s

So the parked behaviour is now the opt-out rather than the default, and the oracle gate is unchanged at 15/15
because the arithmetic does not change -- only when the workers sleep.

The build output also exposed three implicit declarations, now fixed at their single owner rather than
papered over: `dequantize_iq4_xs_row` and `dequantize_iq3_xxs_row` were called from wubu_inkling2_fwd.c with no
declaration (they return void, so nothing was computed wrongly, but an implicit declaration assumes `int` and
cannot check arguments -- undefined behaviour that compiles green), and `in2_forward_at` was declared by hand
in one tool and not at all in another. All three now live in the headers that own their types, the private copy
was removed, and the build is at zero warnings of that class.

### The input-preparation half of q is the message gate, and it was scalar double

Split inside the block (QSPLIT now prints both):

    norm=0.178   gate=0.149   rms=0.001   rank=64

So 84 % of the "norm" half is `in2_message_gate`: 295 K multiply-adds a call, twice per layer visit, 18.6 ms a
token. Its inner loop accumulated two rank-64 dot products **in double**, one output element at a time, which
no compiler will vectorise -- and then called `tanhf` twice per element. Hoisting the per-slot calloc out of the
loop (three alloc/free pairs a visit) changed nothing (0.180 -> 0.180), which is worth recording: the
allocation looked like the obvious waste and was not the cost.

Float partial sums with an OpenMP reduction over the rank dimension:

    gate 0.149 -> 0.089   norm 0.178 -> 0.118   token 3.88 -> 4.05 tok/s

and the oracle gate is **15/15 identical**, so the reassociation is admissible against the reference, not merely
within tolerance.

**Instrument defect seven, caught before it shipped:** I first ran the gate after rebuilding only
`build/gen_fast_gpu`, but `tools/oracle_gate.sh` runs `./gen_fast`. The 15/15 I reported would have described a
stale binary. Rebuilt the right one (timestamp checked against the clock), re-ran, and it is genuinely 15/15 on
the changed code: 4.08 tok/s on gen_fast. The lesson is the same one this file keeps relearning -- a verification
step is only evidence if you confirm *what* it ran.

## WITHDRAWN: the "free 8 %" from OMP_WAIT_POLICY=active -- it is a 12x regression here

The section above claimed +8 % from making the OpenMP workers spin, and I made it the default with a one-time
re-exec. Later the same binary measured **0.30 tok/s**. Isolated, reproduced, three ways:

    default (no re-exec)                3.66 tok/s
    OMP_WAIT_POLICY=passive             3.68 tok/s
    OMP_WAIT_POLICY=active              0.31 tok/s      <- 12x slower
    IN2_WAIT_ACTIVE=1 (new opt-in)      0.31 tok/s

**The gain does not reproduce and the flag is withdrawn as a default.** It is now opt-in (`IN2_WAIT_ACTIVE=1`)
so the harmful path stays reachable for anyone who wants to probe it, and the default is the state that has
been measured thousands of times.

The cause is documented, not guessed. `libgomp`'s own manual: with `OMP_WAIT_POLICY=ACTIVE` the spin count
defaults to **30 billion** iterations, while unset it is 300 000 and with PASSIVE it is zero
(https://gcc.gnu.org/onlinedocs/libgomp/OMP_005fWAIT_005fPOLICY.html, and the `GOMP_SPINCOUNT` entry which
states those defaults). And the BOLT paper (Iwasaki et al., ANL, PACT 2019) states the consequence directly:
the active policy "imposes immense overheads when oversubscription happens (e.g., parallelism is nested)".

This engine nests: `in2_matvec_quant` is called from inside the MoE's `omp parallel for` over experts. Eight
workers each spinning through a 30-billion-iteration budget while a nested region wants the same cores is
exactly the oversubscription case that paper names. The earlier +8 % came from runs where that nesting was not
being exercised; the number was real in that state and false as a general claim, and I generalised it without
testing the nested case. That is the same error as the rest of this file, one level up: not a broken
instrument, but an unstated precondition.

Two things stand. The message-gate vectorisation is still good and still 15/15 identical: `gate` 0.149 -> 0.085
under the *default* policy, i.e. a 43 % cut of that component measured on the safe path. And the end-to-end
number for this line is now honest and modest: ~3.65-3.77 tok/s, with `mm` (0.182) the largest remaining part of
the q phase, not `gate`.

## mm, the q projection: threading scales 2.4x, and the kernel is SSE with a double accumulator

`mm` is now the largest part of the q phase (0.181 s for eight tokens, 22.6 ms/token). Three knobs, measured:

    default (threaded)                     mm 0.181   3.66 tok/s
    IN2_GEMV_MIN=999999999 (serial)        mm 0.442   2.45 tok/s     -> 2.44x on 8 threads
    IN2_NO_Q6KERN=1 (fallback)                        3.50 tok/s     -> the Q6_K kernel is the better path
    IN2_THREADS=1                                     1.47 tok/s     -> the whole engine scales 2.5x
    IN2_THREADS=16                                    1.78 tok/s     -> 16 is WORSE than 8, as measured before

So the q matvec goes through `in2_gemv_rows(..., in2_dot_q6k_f32)`, which already threads over output rows
above 65 536 MACs, and that threading is worth 2.44x of a possible 8. The reason is not scheduling. I first wrote that serial throughput was 0.13 GMAC/s -- that figure was
*derived* from an assumed number of q matvecs a token, which I never counted, so it is withdrawn; only the
phase totals above are measured. What is a fact, read from the source, is that the block kernel behind it
(`in2_dot_q6k_blk`, gguf_reader.c:1065) contains **no AVX2 at all**: it is 128-bit SSE with a `double total`
accumulator, while the same repository already ships AVX2 int8 kernels for the IQ2 family. Threading a slow
kernel multiplies a slow number, and 2.44x from 8 threads is what that looks like.

A correction to the attempt that produced this: I first parallelised the row loop inside
`quantized_matmul_batched` for the few-token case. It measured **exactly unchanged** (`mm` 0.182 -> 0.183),
because the attention tensors do not go through that function at all -- the source says so at fwd.c:2336 and I
had read that line earlier in the same session. Reverted rather than left in as unproven code.

Next step, and it is a kernel job rather than a threading job: measure `in2_dot_q6k_f32` against the
`q6_K_vec_dot` that `wubu_vecdot_dispatch.c` already maps for the same type, and if the dispatch version wins,
route the attention tensors to it. Q6_K owns 0.248 G elements a token across 26 tensors, so this is the
largest single kernel on the critical path.

### The withdrawn figure, replaced with a counted one -- and what it says

The engine already counts calls per quant type, so the assumption I withdrew can simply be measured:

    PHASE_TYPE ty14 = 0.162 s / 415 calls over 8 tokens   ->  52 Q6_K matvec calls per token, 0.39 ms each
    (for comparison, ty8 = 0.515 s / 1692 calls, 212 per token)

That reframes `mm` completely. The q projection is not one 7.1 M-MAC matvec that threads badly; it is **52
small Q6_K calls a token**, each around 0.39 ms, each entering `in2_gemv_rows` and forking a team. Two
consequences follow directly from the numbers already in this file:

* Threading still pays -- forcing serial (`IN2_GEMV_MIN=999999999`) costs 3.66 -> 2.45 tok/s -- so the calls
  are worth parallelising, they are just too small to scale 8x. That is the 2.44x.
* The lever is therefore **call granularity**, not thread count: the same total MACs issued as fewer, larger
  matvecs would amortise both the fork/join and the per-call setup, and would still be row-safe.

Next step is now specific and testable: find what splits the 52 calls (per head, per tensor, or per loop pass)
and issue them as one batched matvec per layer, or hoist the team creation with `thread_pool_global()` so small
calls stop paying for it. Both are measurable against 0.162 s and 3.66 tok/s.

### Counted: the q projection is 40 matvec calls a token, 0.582 ms each

The phase now counts its own calls instead of me assuming them:

    QSPLIT norm=0.113 mm=0.186 clip=0.001 (gate=0.086 rms=0.001 rank=64)
    QSPLIT calls=320 (0.582 ms/call)                     -> 40 calls per token

So 23 ms of a token goes to forty Q6_K matvecs of about 0.58 ms each, and `PHASE_TYPE ty14 = 0.168 s / 415`
shows the q calls are the large majority of all Q6_K traffic.

**The count is not a split -- it is the model.** The config says it plainly:

    layers 48  phys 24  n_loops=3  core=6..18  d_model=2304  n_head=24  hd=128

Forty-eight logical layers are produced from twenty-four physical blocks by looping the 12-layer core three
times, so a token passes through roughly forty attention visits and each one issues its own q projection with
its own weights. I had written that "forty calls where the layer needs one projection means the caller is
issuing per head, or per group, or per pass" -- that was wrong, and the config above is what corrects it: there
is nothing to batch, because the forty calls are forty different layers, not forty slices of one.

Which leaves one lever, and it is the kernel. Per call the q projection moves 7.1 M multiply-accumulates in
0.58 ms, i.e. **12.2 GMAC/s across eight threads, about 1.5 GMAC/s per thread**, from a block kernel that uses
128-bit SSE and accumulates in double. An AVX2 form of that block is the only thing that can move every one of
the 415 ty14 calls, and the threading story is already understood: 2.44x of a possible 8, limited by per-call
size, not by scheduling.

## The Q6_K block dot: keep the sum in the vector lanes

`in2_q6k_dot16` stored each 16-element partial product to a stack array and added its eight lanes **in double,
one at a time**, and the block called it eight times per 256-element block. So a single row paid 72 stores and
576 scalar double additions that existed only to reduce a vector.

The fix is not exotic: accumulate into `__m256` lanes with a helper and reduce once per block (`_mm_hadd_ps`
twice at the end). Same terms, different summation order -- which is exactly why the old path stays reachable as
`IN2_Q6K_REF=1` and the oracle gate was the arbiter rather than my judgement of what "close enough" means.

Three runs each, `gen_fast`, eight tokens:

    fast (lanes)     3.88 / 3.86 / 3.86 tok/s    mm 0.155-0.158
    ref  (double)    3.61 / 3.69 / 3.71 tok/s    mm 0.179-0.187

**+5.4 % on the token, 13 % off `mm`**, and the oracle gate is **15/15 identical**, so the reassociation is
invisible to the reference.

What this does *not* do is make the kernel AVX2. The bit-unpacking of the 6-bit weights is still 128-bit
(`_mm_*`) and still produces 16 values at a time; only the accumulation moved to 256-bit. A 32-element unpack
that halves the unpack count is the next step on the same function, and it is now a contained job against a
measured baseline (mm 0.156, token 3.87).

And a null worth recording, because it says which way to go next: splitting the single accumulator into two
independent chains (one per `h`, combined at the end) measured **3.83 / 3.85 / 3.86 tok/s with mm unchanged at
0.156** -- identical to one chain. So the kernel is throughput-bound, not latency-bound, and no amount of
instruction-level parallelism will help; the win has to come from doing fewer operations per element, i.e. the
32-element AVX2 unpack. Reverted rather than kept as complexity that buys nothing.

## The 63 ms that was "unaccounted": it was never outside the forward

Three instrument faults, found in one chain, and the answer at the end of it.

**1. FWDMEAS printed zeros.** `g_fwd_meas` was accumulated in three branches, none of which is the loop
generation actually takes, and `in2_lay_sec` is only written when `IN2_TIMETY` is set -- a different flag from
the `IN2_PERF`/`IN2_MOE_SPLIT` pair that prints the line. The reconciliation instrument was dead on the only
path that runs.

**2. It then printed layer-visits at 189% of the forward containing them.** Not a timing fault and not
overlap: `in2_lay_sec` is the TOTAL of every visit, and `in2_full_sec` / `in2_slide_sec` are SUBSETS of it,
added by the same macro from the same `_dt`. The line summed all three and counted every visit twice. Verifying
that took a visit counter (`visits=384` for 8 tokens = exactly 48 per token) and a raw timestamp dump, which
showed `start[n+1] == start[n] + dt[n]` -- contiguous, non-overlapping, so a second writer was the only
remaining explanation.

**3. The visit timer started after the visit began.** `_L0` was taken at the layer call, but the visit opens with
`malloc(ND)` + `memcpy` and closes with `free`. Moved to the top of the macro.

With all three fixed the forward reconciles to the wall:

    FWDMEAS visits=384 forward=2.124 s | layer-visits=2.018 s (95.0%) | outside-layers=0.105 s (5.0%) | vs-wall=-0.1%

So **layer visits are 95% of the forward and there is no hidden 63 ms outside it.** The 5% outside is 14.7
ms/token -- embedding, final norm and the LM head, which was measured separately at 9 ms.

What is left is inside the visits, and it is measurable the same way -- subtract the eight phase deltas from
the visit wall:

    VISITGAP unattributed=0.408 s (20.2% of layer-visits, 51.002 ms/token)

Per visit the attribution is almost complete (`unacc=0.0001 s` is typical), with the whole of it concentrated in
**8 of every 48 visits -- v=5, 11, 17, 23, 29, 35, 41, 47, every sixth visit**. Those visits execute **no phase
slot at all** (`phases=0.0000`): they are the block-gather / mix visits. So `PHASE8`'s eight columns are not a
partition of layer time, and 51 ms of every token lives in visits it never instruments.

That reframes the remaining work: not "close a gap in the forward" but "instrument the mix visit", which is a
sixth of the schedule and costs a fifth of the layer time. Both numbers are now printed on every `IN2_PERF` run
rather than inferred.

### Closed: the full token budget, every millisecond attributed

The "unattributed" figure and the full-seq total are the same number, which is the proof:

    VISITSPLIT full-seq=0.401 s | sliding=1.583 s | full-seq visits=64 (every 6th)
    VISITGAP   unattributed=0.409 s (20.6% of layer-visits, 51.082 ms/token)
    layer-visits 1.985 s = 0.401 + 1.583

And the correction to what I wrote one commit earlier: those eight visits per token are **not** block-gather or
mix layers. The dispatch at `wubu_inkling2_model.c:248` sends every sixth visit -- `(IL) % attn_res_block ==
attn_res_block - 1` -- to `in2_layer_full_seq`, and every other one to `in2_layer_sliding`. The full-attention
layers time their sections into `in2_fph[]` (the FP2 slots in `wubu_inkling2_fullseq.c`), the sliding layers time
into `in2_phase[]`, and `PHASE8` reads only the second array. So a sixth of the schedule was invisible to the
phase table, not missing from the work.

Per token, at 8 tokens and 384 visits:

| component | per token | share |
|---|---|---|
| sliding layers (40 visits @ 4.9 ms) | 198 ms | 76% |
| full-attention layers (8 visits @ 6.3 ms) | 50 ms | 19% |
| outside layer visits (embed, final norm, LM head) | 13.5 ms | 5% |
| **total** | **262 ms** | 3.82 tok/s |

The sliding 198 ms decomposes exactly into the eight phase columns (mix 0.006, q 0.270, kv 0.126, relsink 0.033,
attn 0.075, gate_wo 0.274, resconv 0.005, mlp_moe 0.779 = 1.568 s / 8 = 196 ms). So the budget is closed: every
millisecond of a token now has a name, and the previous "~65 ms unaccounted" was entirely instrument scope.

What remains is inside the full-attention layer: 6.3 ms per visit, 28% more than a sliding layer, and only
`f_loads` and `f_kv+conv` of its FP2 slots report anything (`0.000 s` and `0.038 s` over 8 tokens). Instrumenting
those slots is the next step, and it is the one path in the model whose internals have never been measured.

### The full-attention layer, measured: 100% attributed, and the MoE share was understated

Printing the FP2 array the full-attention layer fills (`in2_fph`) closes the last path:

    FULLSEQ loads=0.000 mix=0.025 q=0.029 kvconv=0.038 attn=0.043 gate_after=0.068 moe=0.191 | sum=0.397 s
    VISITSPLIT full-seq=0.397 s                                   <- identical, so the slots partition the layer

Per token that is 49.6 ms, and **the MoE is 23.9 ms of it (48%)**, with gate_after 8.5, attn 5.4, kvconv 4.75,
q 3.6, mix 3.1, loads 0.0.

Which forces a correction to an earlier conclusion in this file. The MoE was recorded as "67.8 ms of a 275 ms
token (25%)". Measured now, the `mlp_moe` phase is **97.4 ms/token on sliding layers plus 23.9 on full-attention
layers = 121 ms, i.e. 46% of the token** -- the largest single item by a wide margin. The routed-expert region
alone is 72.5 ms (`TOKENWALL region=0.580 s`), so roughly 48 ms of the phase is the dense/shared path and
post-conv, which no instrument currently splits out. The "25%" was scope, not arithmetic: it counted only the
routed experts and only the sliding layers.

Complete budget per token (262 ms, 3.82 tok/s):

| component | per token |
|---|---|
| sliding layers (40 visits) | 198 ms |
| -- mlp_moe | 97.4 |
| -- gate_wo | 34.3 |
| -- q | 33.8 |
| -- kv | 15.8 |
| -- attn | 9.4 |
| -- relsink / mix / resconv | 5.5 |
| full-attention layers (8 visits) | 49.6 ms |
| -- moe | 23.9 |
| -- gate_after / attn / kvconv / q / mix | 25.7 |
| outside visits (embed, final norm, LM head) | 13.5 ms |

Every row is measured. Nothing in a token is now unattributed, and the three biggest items are all MoE: 121 ms of
mlp_moe, of which 72.5 ms is the expert region and ~48 ms is dense-path work that the next instrument must split.

### mlp_moe split: 5.5 ms building the input, 93.4 ms in the call, 72 ms of the call is the expert region

The largest phase, opened up with two wall accumulators around the two things that live in its interval:

    MOEPHASE prep=0.044 s (5.5 ms/token) | moe-call=0.747 s (93.4 ms/token)
    TOKENWALL region=0.576 s (72.0 ms/token)

Per token, inside `mlp_moe` (121 ms):

* **5.5 ms** building the MoE input -- `in2_mix` / `in2_rmsnorm_unweighted`, `in2_message_gate`, `in2_rmsnorm`,
  per token, at fwd.c:3906-3929. Note this is a *second* call to `in2_message_gate` per token, distinct from the
  one in the q path that was vectorised earlier.
* **93.4 ms** in `in2_moe` itself, of which **72.0 ms** is the routed-expert region measured by TOKENWALL.
* **~22 ms** in the interval that neither bracket covers.

So `in2_moe` carries **21.4 ms/token of work outside its own expert region** -- routing, activation gather,
output combine -- and that is now the largest unmeasured block in the engine. It is also the one place where the
existing `MOESPLIT` counters cannot help: they report thread-time (gu 1.626 s, down 0.530 s over 8 tokens, i.e.
274 ms/token of thread-time against 72 ms of wall), so they say nothing about where the wall goes. The next step
is wall brackets around route / gather / gate_up / act / down / combine inside `in2_moe`, in the same style as the
pair above.

### Inside in2_moe: 73.3 ms of expert region, 2.3 ms routing, and a discrepancy I can name

Wall brackets inside `in2_moe` (fwd.c:4473) plus call counters:

    TOKENWALL route=0.017 zero=0.000 region=0.574 accum=0.001
    MOECALLS sliding-site=320 all-sites=336
    MOEBODY setup=0.010 s (1.3 ms/token) | after-setup=0.592 s (74.0 ms/token)
    MOEPHASE prep=0.044 s (5.5 ms/token) | moe-call=0.746 s (93.2 ms/token) | lanes=783/0/2622/0/0

So the interior of the call is: setup 1.3 ms, routed-expert region 71.8 ms, routing 2.1 ms, remainder ~1 ms. The
expert region is the cost, and it is the number `moe_bench` already predicted -- the earlier "MoE front is closed"
conclusion survives, arrived at this time by wall clock instead of thread-time.

Two things this measurement corrects, both mine:

* I wrote that `in2_moe` carries "21.4 ms/token outside its own expert region". That was a **denominator
  mismatch**: the external bracket wraps only the sliding-layer call site (320 calls), while the internal
  accumulators see 336. Comparing 0.746/320 against 0.602/336 manufactures a gap that is not there.
* `in2_moe` is called **42 times per token, not 48** (`all-sites=336` over 8 tokens), and only 320 of those come
  from the sliding site -- so the full-attention layers do not each make a plain MoE call, despite each having a
  `moe` slot of 23.9 ms. That deserves its own look.
* The residual 0.144 s between the external and internal totals is consistent with the single `n_tok >= 2`
  prefill call, which returns through the batch branch at fwd.c:4522 before the epilogue where the internal
  bracket sits. I have shown that by arithmetic only, not by measurement.

The lane counters also settle which implementation runs: lane 1 (per-expert, expert-major, four mallocs per
expert) 783 calls, lane 3 (fused region) 2622, lanes 2/4/5 unused. So "five MoE implementations" in this file
means five code paths of which exactly two are live.

## The decisive comparison: the dense projections run 4.2x less efficiently than the experts

Every component is now measured, so the question stops being "where does the time go" and becomes "which
component is not doing its job well". Per MAC, at decode:

    MoE routed experts : 2.68 GMAC/token over 72.0 ms -> 37.2 GMAC/s
    dense q projection : 0.297 GMAC/token over 34.0 ms ->  8.7 GMAC/s
    ratio              : 4.2x

(The MoE figure is 8 experts x (2*1152*2304 + 2304*1152) MAC x 42 calls; q is 3072*2304 x 42 calls.)

That is not a small gap and it is not noise: the same machine, the same 8 threads, the same token. And the cause
is visible in the code rather than inferred:

* **Experts** go through `_mm256_maddubs_epi16` (gguf_reader.c:2755) -- AVX2 int8 multiply-accumulate over
  activations quantised once, which is the classic GEMV formulation and is why they reach 37 GMAC/s.
* **Dense projections** go through `in2_dot_q6k_f32` -- 128-bit SSE, f32 activations, a double accumulator, no
  256-bit anywhere. `IN2_QA8` (the int8-activation route) is wired for ty==8 only; **ty==14 (Q6_K) has no int8
  route at all**, so the largest dense tensors in the model cannot use the fast formulation that the expert
  weights already use.

q (34.3 ms) + gate_wo (34.3 ms) are 68 ms of a 262 ms token, and both run at 8.7 GMAC/s. Bringing them to even
20 GMAC/s is ~30 ms off the token -- 3.86 -> ~4.4 tok/s -- without touching the MoE, whose expert region is
already at its measured kernel cost.

The work is therefore specific: quantise x once per call and give ty==14 a `q6_K_vec_dot` route (the AVX2
maddubs kernel already in `quantized_dot_generic.c` and already mapped by the dispatch table), gated so the
oracle decides whether the activation quantisation is admissible. `IN2_QA8`'s earlier "24% slower" verdict was
for ty==8 through a different formulation and is not evidence about this one.

### Tested and refuted: the 4.2x gap is not the multiply-accumulate instruction

I implemented the obvious fix for the section above -- a Q8_K activation route for ty==14 through
`q6_K_vec_dot`, the AVX2 integer-maddubs kernel the experts effectively use (opt-in, `IN2_Q6K_Q8=1`):

    default        3.81 tok/s   mm=0.158   calls=320 (0.494 ms/call)
    IN2_Q6K_Q8=1   3.75 tok/s   mm=0.160   calls=320 (0.500 ms/call)

**Neutral.** The kernel swap changes nothing, which refutes the hypothesis I stated one section above: the dense
path is not limited by the MAC instruction, so giving it an integer MAC buys nothing. The gap I measured is real
but I attributed it to the wrong cause, and the arithmetic error was mine: 37.2 GMAC/s for the experts is not
comparable to "34 ms of q phase". The q phase (34.3 ms) contains norm, clip, gate and rmsnorm; the matvec inside
it is `mm` = **19.8 ms/token**, which is **15.1 GMAC/s** -- a 2.5x gap to the experts, not 4.2x. And a 2.5x gap
that cannot be closed by changing the MAC means it is not a MAC gap at all.

What that leaves, stated as the next hypothesis rather than a conclusion: **Q6_K dequantisation**. Each 256-element
block is a 6-bit unpack (210 bytes in, 256 values out) before any MAC happens, and both kernels pay it -- the
int8 route only changed what the unpacked values are multiplied against. If dequant dominates, the fix is a
32-elements-at-a-time AVX2 unpack inside the block dot, not a different dot formulation. That is testable in
isolation with a micro-benchmark before it is wired anywhere, which is the order this should have been done in
the first time.

The opt-in route is kept: it is correct, it is gated, and it documents the refutation in place.

### Also neutral, also kept: the 5.8 MB slab that was allocated for nothing

`ty == 14` allocated `slab14` (the full tensor, 5.8 MB for wq) before asking whether the ctx could map it, then
freed it at every exit -- 42 mmap/munmap pairs per token for a buffer that `src = msrc ? msrc : slab14` never
reads when the map exists. Allocating only on the read path measures **3.75/3.81/3.83 tok/s against a 3.81/3.86
baseline: neutral**, because munmapping untouched pages is cheap. Kept anyway -- it is strictly less work at
identical behaviour, and the comment now says why the buffer exists at all.

### The micro-benchmark, done before wiring this time: the format is not the bottleneck

`tools/bench_q6k.c` (scratch probe, promoted to the tree so the number is reproducible):

    gcc -O3 -mavx2 -mfma -I include -o /tmp/bench_q6k tools/bench_q6k.c src/quantized_dot_generic.c -lm
    taskset -c 0 /tmp/bench_q6k

    4096 rows x 2304 elements x 12 reps, single thread, pinned:
    A q6_K_vec_dot (real Q6_K bytes, q8 activation) : 9.35 GMAC/s
    B f32 AVX2 FMA dot (no format overhead)         : 6.82 GMAC/s
    -> Q6_K is 1.37x FASTER per MAC than unpacked f32

Which kills the dequantisation hypothesis outright: unpacking 6-bit blocks and multiplying against int8 costs
*less* per MAC than touching f32 weights directly. The format is doing its job.

That reframes the engine number. `mm` runs at 15.1 GMAC/s across 8 threads, and single-thread Q6_K is 9.35 -- so
the matvec scales **1.6x on 8 threads**, not 8x. A kernel that is memory-bound at ~12 GB/s of weights
(5.8 MB per call / 0.494 ms) looks exactly like this, and no amount of MAC or unpack work changes it, which is
precisely what the two neutral experiments above showed.

So the three hypotheses in a row were: MAC-bound (refuted, int8 route neutral), dequant-bound (refuted by this
bench: Q6_K beats f32 per MAC), and byte-bound (consistent with every measurement so far). The lever, if there is
one, is bytes read or access pattern -- a lower-bit format for the dense tensors, or the weights made resident --
not a better inner loop. That is a different and much larger change, and it should start with a bandwidth probe
of the actual mmap'd bank rather than with another kernel rewrite.
