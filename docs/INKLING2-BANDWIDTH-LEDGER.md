# Where Inkling-2's time goes, and why no packing fixes it

Measured on this box (i7-14650HX: 8 P-cores + 8 E-cores, 93 GB; RTX 5050 Laptop 8 GB). This document exists to stop
the next kernel optimisation before it is written, because the arithmetic says which ones can win.

## 1. The engine is at 87% of the machine's bandwidth roofline

| quantity | value | how |
|---|---|---|
| model | 7.892 GiB = **8.47 GB**, 26.07 G params, 2.60 bits/weight | file + tensor sizes |
| throughput | **4.0-4.1 tok/s** default after 2026-11-27 (was 2.9-3.0), quiet box ~4.08 | `gen_fast 12 ...` |
| effective read | **25.4 GB/s** | 8.47 GB / 0.333 s |
| roofline, 8 threads | **29.1 GB/s** | `tools/bw_probe.c`, 1.5 GiB stream |
| efficiency | **68-87%** depending on machine load | 21-25 / 29.1 |

Decode reads the whole model once per token and does 26.07 GMAC with it. At 3 tok/s that is 78 GMAC/s — trivial for
this CPU (kernels measured at 8-20 G weights/s per core). **The kernel is not the limit; the bytes are.** Any change
that adds bytes loses, whatever it does to the arithmetic.

The exact percentage is load-dependent and must be quoted with the box's state: the same binary measured 3.0-3.4 tok/s
on an idle machine and 2.1-2.4 with other work in flight, and the roofline was measured on an idle one. The conclusion
does not depend on the digit -- every packing alternative below misses by 3x or more, far outside that spread.

## 2. Representation ledger: what each packing would give

Traffic-limited ceiling at 8 threads (29.1 GB/s), for the same 26.07 G weights:

| representation | size | tok/s ceiling | verdict |
|---|---|---|---|
| native quantised (2.60 bits/weight) | 7.9 GiB | **3.4** | what runs now |

**Correction (2026-11-27): 3.4 tok/s is not a hard ceiling — the default now runs at 3.73.** The roofline above
assumes every weight byte is streamed from DRAM once per token. Both halves of that assumption are softer than the
table implies: the mmap'd weights are re-read across 24 layers with enough L3 residency to beat pure DRAM streaming,
and the 8.47 GB/token figure counted a Q8_0 dispatch path that has now been made opt-in. Measured, 12 tokens, 8
threads, three runs: 3.55 / 3.73 / 3.75 tok/s, ids identical to the reference, oracle gate 15/15. The ceiling column
stays as the *streaming* bound, which is what it actually computes; it is not the bound on this engine.
| int8 | 24.3 GiB | 1.12 | 3x worse, despite DP4A being 3.30x faster per kernel |
| f16 | 48.6 GiB | 0.56 | 6x worse (the engine measured 5.03x slower on a real run) |
| f32 | 97.1 GiB | 0.28 | 12x worse |

## 2026-11-27: three kernel decisions, each measured on its own type

The per-type ledgers (`PHASE_TYPE` for the dense path, `PHASE_EXPTYPE` for the experts -- the second one did not exist
before this date, which is why half a token had no attribution) put the work in order. Every row below is a warm run on
the same binary with the reference ids checked:

| change | type | measured | ids | tok/s |
|---|---|---|---|---|
| fused Q8_0 dispatch made **opt-in** (`IN2_QA8`) | ty8 | 1.528 s -> 0.890 s, nt_impl 2.147 -> 1.385 s | identical | 3.01 -> 3.73 |
| AVX2 IQ2_XXS block dot made the **default** (`IN2_SLOW_IQ2XXS` reverts) | ty16 | 0.592 s -> 0.380 s (-36 %) | identical | 3.73 -> 3.89 |
| NVFP4 reduced **once** instead of per subgroup (`IN2_NVFP4_SLOW` reverts) | ty40 | 0.408 s -> 0.188 s (-54 %) | identical | 3.89 -> 4.08 |

Two lessons worth keeping:

- **A switch set the wrong way is the cheapest optimisation there is.** `IN2_FAST_IQ2XXS` existed and nothing set it;
  running it alone bought 36 % on that type. The scalar default was not the exact path, it was the slower exact path.
- **"Vectorised" must cover the reduction.** `dot_row_nvfp4` used AVX2 for dequant and multiply, then stored 8 lanes and
  summed them with scalar double adds -- 1152 scalar adds per expert row -- and was the slowest kernel in the file
  (1.74 G weights/s against Q2_0's 6.3 G). Counting scalar ops per row predicted the win better than the intrinsics did.

Remaining per-type cost after all three (12 tokens, thread-summed): ty17 IQ2_XS **0.490** (the largest now, 2.0 ms per
expert call at 2.66 G weights/s), ty16 0.371, ty19 0.250, ty42 0.237, ty22 0.177, ty40 0.188. IQ2_XS is the next
kernel target; its int8-activation path was probed and is not the difference (0.519 vs 0.503 s, ids identical).


This is the quantitative form of the rule the engine already learned the hard way: **a faster kernel on a wider
representation is a slower engine.** The f16 lane work, the fused dequantise-and-pack, the branchless encoder — all of
it is correct and all of it is irrelevant to decode throughput on this box, because none of it removes bytes.

What *would* move the number, in order of leverage:

1. **Fewer bytes per token** — better quantisation, or routing that touches fewer experts per token. Nothing in the
   kernel space competes with this.
2. **More effective bandwidth** — the gap from 25.4 to 29.1 GB/s is the entire remaining kernel-side headroom (13%).
3. **Prefetch that turns latency into throughput** — only if the stream is currently stalling, which the 87% says it
   mostly is not.

## 3. Thread placement: what reproduces, and what does not

Two separate measurement rounds, quoted because the second did not confirm the first:

| threads | placement | round 1 (quiet-ish) | round 2 (box loaded) |
|---|---|---|---|
| 8 | anywhere | 3.42 | 2.13 / 2.25 |
| 8 | P-cores only (`taskset -c 0-15`) | 3.46 | **2.39 / 2.43** |
| 16 | anywhere | 2.33 | 2.32 |
| 16 | P-cores only | 3.19 | 2.24 |

**What reproduces:** 8 threads pinned to the P-cores is the best configuration in both rounds, and going to 16 threads
never beats it (round 1: 3.19 vs 3.46; round 2: 2.24-2.32 vs 2.39-2.43). The path is bandwidth-bound, so extra threads
add contention rather than throughput.

**What does NOT reproduce:** round 1 suggested a large 16-thread collapse caused by E-cores (2.33 unpinned vs 3.19
pinned). Under load that gap vanished (2.32 vs 2.24), so the first reading was measuring the machine's state as much as
its topology. The E-core explanation is plausible -- a static row partition does hand a half-rate core the same work --
but it is not established by this data, and is recorded as a hypothesis, not a finding.

Recommended invocation, on the strength of the part that repeats:
`OMP_NUM_THREADS=8 OMP_PROC_BIND=close taskset -c 0-15 ./gen_fast ...`

Also worth recording: the aggregate figure includes a slower first token, so it sits below the steady-state median by
about 10%. Quote the aggregate when comparing against anything measured the same way.

## 4. GPU: fine as GEMMs, wrong home for decode

| path | N=16 | N=64 | N=256 |
|---|---|---|---|
| f16 tensor cores (wmma f16/f32) | 4.44 TFLOP/s | 5.84 | 6.07 |
| int8 tensor cores (wmma s8/s32) | — | **10.72** | **11.93** |
| int8 DP4A lanes as a naive GEMM | — | 0.67 | 0.70 |
| DP4A lanes as a GEMV (decode) | **3.30x vs f32** | — | — |

- int8 tensor cores are exactly **2x** the f16 tensor path — the hardware promise, measured.
- **DP4A is a GEMV instruction, not a GEMM one**: the packing that wins the single-token decode by 3.30x scores 0.70
  TFLOP/s batched (17x below IMMA) because one thread per output element re-reads B with no reuse. Packing does not
  transfer across regimes.
- Device bandwidth: **156 GB/s per direction**, 5.4x the CPU's 29.1 GB/s — but the card has 8 GB and the model is
  7.9 GiB, so decode cannot be resident with KV and activations, and streaming over PCIe (~8 GB/s) would be about
  1 tok/s. Decode stays on the CPU; batched work belongs on the tensor cores.

## 5. What this rules out

- Any f16 or int8 widening of the weights for CPU decode: measured or calculated to be 3x-6x slower.
- Kernel micro-optimisation of the quantised dots: the path is at 87% of roofline; even a perfect kernel buys 13%.
- DP4A GEMM kernels for prefill: 17x below the tensor-core path.
- Thread counts above 8: no gain when pinned, a 30% loss when not.

## 6. What it leaves

1. **Bytes.** That is the whole game for decode; the packing work only pays where weights are reused (prefill/batched).
2. **The last 13%** of bandwidth headroom, if something in the stream is stalling — worth one instrumented look, not a
   rewrite.
3. **Batched prefill on the GPU with int8 tensor cores**, which needs the quantised weights dequantised on the fly into
   shared memory (the Marlin shape), not widened in advance: widening in VRAM would not fit.
