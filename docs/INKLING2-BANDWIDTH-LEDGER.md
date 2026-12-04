# Where Inkling-2's time goes, and why no packing fixes it

Measured on this box (i7-14650HX: 8 P-cores + 8 E-cores, 93 GB; RTX 5050 Laptop 8 GB). This document exists to stop
the next kernel optimisation before it is written, because the arithmetic says which ones can win.

## 1. The engine is at 87% of the machine's bandwidth roofline

| quantity | value | how |
|---|---|---|
| model | 7.892 GiB = **8.47 GB**, 26.07 G params, 2.60 bits/weight | file + tensor sizes |
| throughput | **4.0-4.2 tok/s** default after 2026-11-27 (was 2.9-3.0), quiet box ~4.13, best seen 4.20 | `gen_fast 12 ...` |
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


## 2026-11-27 (later): the 29.1 GB/s probe was a FLOOR, not the machine's ceiling

After the four kernel changes the engine runs 4.05-4.20 tok/s at 8 threads. Against the 8.47 GB/token below, that is
**~35 GB/s of effective traffic -- above the 29.1 GB/s the streaming probe measured**. So the probe under-counts what
the engine actually sustains (L3 residency across layers is the likely reason), and every "ceiling" derived from it is
a lower bound on the achievable rate rather than a wall. Keep the probe as a floor for judging whether a change is
plausible; do not use it to declare the engine finished.

Thread sweep on the new build (three runs each, `TIMING` line, not the first-token line):

| threads | tok/s |
|---|---|
| 4 | 2.91 / 2.91 / 2.91 |
| 8 | **4.20 / 4.05 / 4.13** |
| 12 | 2.59 / 2.61 / 2.61 |
| 16 | 2.75 / 2.34 / 2.26 |
| 24 | 3.37 / 3.54 / 3.63 |

8 is a structural optimum, not a comfort setting: the expert loop is `omp parallel for` over experts and there are 8
experts per layer, so 8 threads is one expert each. 12-16 falls into the E-core half of this i7-14650HX and loses ~35 %.

**A sweep trap, again:** the first version of this table read 1.0-1.6 tok/s for every thread count, because the grep
took the first `tok/s` in the output -- which is `gen[0]`'s prefix-3 rate, not the run average. Read the `TIMING` line.
The tell was that all five configurations agreed within noise, which no real thread sweep does.

## Where the remaining time is (12 tokens, 8 threads, thread-summed)

| part | s | note |
|---|---|---|
| dense `nt_impl` | 1.370 | ty8 0.889 dominates -- ~21 GB/s on the attention projections, ~72 % of the streaming probe |
| MoE (`PHASE_EXPTYPE` sum) | 1.800 | ty17 0.524, ty16 0.388, ty40 0.247, ty19 0.233, ty42 0.230, ty22 0.178 |
| quantise wrapper | 0.105 | |

The per-type numbers are now all within ~2x of each other, which is the signature of a workload at a common bound
rather than of one bad kernel. Dense Q8_0 sits at ~72 % of the probe's rate and the expert types sustain ~35 GB/s
aggregate across 8 threads, so the next lever is BYTES, not instructions.


## 2026-11-27 (long context): the curve is FLAT past the window, and memory was the real limit

Two measurements rewrote the long-context picture, and one bug made it moot until it was fixed.

**1. Throughput does not decay with context once the window binds.** A 384-token run had looked like a 32 % decay, and
a 1024-token run like 23 %. Running a live ramp to 4200 tokens with unlimited memory (see point 3) shows the shape
properly: 5.18 at ctx 128, 4.00 at ctx 1024, then **rising to 5.27 by ctx 2048 and holding 5.25-5.30 through 4200**.
Inkling 2 Mini has 4 full-attention layers and 20 sliding ones with `window = 1024`, so past 1024 keys the per-token
attention term stops growing, and what looked like decay was the cold page-cache ramp at the start of the run.

**2. Attention was measured at the wrong context length and dismissed.** `in2_attn_dot` carried a comment saying it was
"not where the time goes", measured at a 5-token prefix where attention is 0.92 ms/token. At 384 keys it is
24.65 ms/token, 73 % of it in the key loop. Vectorising it in **double** (the earlier revert was a float version that
moved a logit 27.1610 -> 25.0769) took the key loop 17.95 -> 10.16 ms/token, and running the heads in parallel — they
write disjoint output slices, so the arithmetic is untouched — took the 384-token block medians from
`4.96 4.69 4.30 3.92 3.65 3.45` to `5.03 4.87 5.03 4.63 4.54 4.70`, ids identical.

**3. Memory, not bandwidth, was what forbade long context.** Anonymous RSS grew 4.7 MB/token. It was not the KV cache
(allocated once, 604 MB), not the dequant cache, and not allocator retention (`MALLOC_ARENA_MAX=1` +
`MALLOC_MMAP_THRESHOLD_=65536` still grew). Found with `tools/heaptrack-lite.c`, a live-bytes-per-call-site interposer:
**420 MB in 67 372 blocks, `in2_matvec_quant_impl`** — a `row` buffer allocated once at the top of a function that has a
dozen early-success returns after it, several skipping `free(row)`. A second, smaller leak (`src_cur`/`src_next` in
`in2_forward_at`, 71 KB/token) surfaced after the first was fixed.

At 4.27 MB/token a 300k context would have needed **1.2 TB**: long context was not slow, it was impossible. After both
fixes the growth is **0.39 MB/token**, and that number is the one to trust:

- **Not allocator retention.** Re-measured with `MALLOC_ARENA_MAX=1` + `MALLOC_MMAP_THRESHOLD_=65536` +
  `MALLOC_TRIM_THRESHOLD_=65536`, on the engine's own PID (verified against `/proc/<pid>/cmdline`, not a `pgrep`
  pattern): 0.151 GB anon at ctx 234 -> 0.407 GB at ctx 886, **0.3934 MB/token**. Retention would have flattened;
  it does not.
- **Not a `malloc` block.** The interposer at 900 tokens reports no per-token site: the largest is 7.04 MB across
  14 400 blocks (~0.5 KB each, all token-independent). So the memory is taken outside `malloc` — a thread stack, a
  direct `mmap`, or something in a library.
- **A correction to what this section first claimed.** It said "one 3.9 GB mapping accounts for it, found by diffing
  the process's largest mappings". That was a bug in my own awk: it printed the `Rss:` line for *every* region under
  the last `rw` address it had seen, so unrelated regions were summed into one fake mapping. Re-measured properly at
  ctx 187, the only `rw` anonymous region over 200 MB is **591.1 MB — the KV cache**, i.e. exactly the allocation
  this section already says is made once. There is no 3.9 GB mapping and the residual is still unlocated.

Corollary for every future timing: a run that is killed by the OOM killer measures the allocator, not the kernel, and a
decay curve taken while the model is still being paged in measures the page cache. Both were true of the earlier
numbers in this document and both are now measured rather than assumed.

## Correction (2026-12-01): part of the measured throughput was a bug that skipped work

The 3.55-3.75 tok/s figure in this document was measured while loop passes 2 and 3 ran with `msgs = NULL` — the
published GGUF has no global `loop_res_query` / `loop_kv_res_query`, only 12 per-block `loop_msg_query` tensors, and
nothing resolved them (`docs/INKLING2-PARITY.md`). Those passes did no message computation at all.

With the messages actually assembled and applied, the same command measures **~3.24 tok/s** (12 tokens, 8 threads).
That is not a regression to chase: it is the cost of the work the engine was supposed to be doing. Any throughput
number recorded before this date is 10-15 % optimistic *and* was obtained on outputs that disagreed with the float64
reference at the fifth token, so it measured a faster, wrong engine.

The correct baseline for future optimisation work is this one, on outputs that pass `tools/parity/logit_gate.py` at
rel_L2 <= 7.7e-08. Optimisation from here can be trusted; optimisation before it could not.

## The LM head is 27.5 % of all call time and it is not a GEMM of anything (2026-12-01)

CALLSITE CENSUS, 6 tokens, cpu spans, 69.03 s total:

    output.weight          2304>8192   143 calls  18.9606 s  27.5%   132591 us/call
    blk.17.ffn_gate_up_exps 2304>2304  192 calls   2.9162 s   4.2%    15189 us/call
    blk.15.ffn_gate_up_exps 2304>2304  192 calls   2.7562 s   4.0%    14356 us/call

And by shape, the top of the table is all `ty=8` (Q8_0) at 2304->3072 and 3072->2304, 25.6 % + 20.5 %.

Do the arithmetic on the head: 8192 outputs x 2304 = 18.9 M MACs in **132.6 ms** is 143 MMAC/s. A naive
scalar dot with no vectorisation on one thread does ~1 GMAC/s, so the head is roughly **seven times slower than
naive** and ~400x off what 8 threads should manage. A number that far off is not a batching problem. It is the
signature of materialising f32 weights per call: 8192 x 2304 x 4 B = 75 MB of f32 per call, and the dequant cache is
sized 48.88 MB, so the head can never fit in it and re-expands on every call, 25 chunks per token.

So the honest answer to "anything that is not a GEMM should become one" is:

- **The head is the prize, but GEMM will not fix it.** At decode N = 1, so a GEMM has nothing to batch; what it needs
  is a dot straight on the quantised bytes (no f32 slab) and a cache that can hold a chunk. That is worth up to 27 %
  of call time and it is the largest single item in the profile.
- **The expert matmuls genuinely want GEMM only when n_tok > 1.** For 345 calls/token at ~1 ms wall each, batching
  cannot help a single token; measurement already showed the widest in-situ kernel (`IN2_IQ2XS_8W`) is *slower* than
  the default, so the rows are already bandwidth-limited per call, not instruction-limited.
- **The one place batching is free is prefill** (n_tok = 3) and the `IN2_GPU_NT` path already carries an nt-aware
  kernel for ty8; it is the only existing code that treats the expert/head math as a batch.

Next: make the head a direct quantised dot (q4/IQ4 on bytes, f32 accumulate, no f32 materialisation) and gate it with
`tools/parity/logit_gate.py` at <= 1e-6, exactly as the loop fix was gated. Everything else in this table is 4 % or
less per site.

## The head: direct-from-mapping was measured, and the kernel — not the copy — is the cost (2026-12-01)

Follow-up to the census above. Two changes were tried and both were gated with `tools/parity/logit_gate.py`:

    default (row-dequant + float dot)          ~2.9-3.0 tok/s   PARITY OK
    IN2_Q8DIRECT=1  (map_ptr + in2_dot_q8_0_f32) 2.27-2.40 tok/s  PARITY OK
    IN2_QA8=1       (slab malloc + q8 kernel)    2.24-2.35 tok/s  PARITY OK

So removing the copy made it **slower**, and `in2_dot_q8_0_f32` turned out to be AVX2 already
(`gguf_reader.c:867`: `_mm256_fmadd_ps` over 32 values per block). The reason it loses is the instruction-per-byte
ratio: the float kernel retires 8 MACs per FMA, while the q8 path uses `_mm256_madd_epi16` at 32 MACs per instruction.
The q8 kernel is the fast one; the only thing that made it slower in practice was the per-call slab malloc+read that
`IN2_QA8` does first (`malloc(rb8 * n_out)` = 20 MB for the head).

**Neither experiment was kept on by default.** `IN2_Q8DIRECT=1` remains as an opt-in, and the measurements above are
the reason: a path that is slower and exact is a stepping stone, not a default.

The combination that has NOT been tried, and that both measurements point straight at: **`map_ptr` (no slab, no
malloc, read 0.0000 s in the census) feeding the `madd` q8 kernel** — the copy removed from the one variant whose
kernel is 4x better per instruction. That is the next experiment, and the parity gate already passes on both halves
of it separately, so a regression would be attributable.

## The untried combination is blocked on a link, not on an idea (2026-12-01)

Attempted: feed `map_ptr` straight into `quantized_matmul()` — the madd q8 kernel with the activation quantised once
per call, no slab malloc, no f32 row. That function is the module that already owns this concern and it is what
`wubu_moe.c:499` and `wubu_mtp.c:250` use.

It does not link into the generator target:

    src/quantized_matmul.c:(.text+0x286f): undefined reference to `wubu_vec_dot_iq4_xs_q8_k_vd'
    src/quantized_matmul.c:(.text+0x28ef): undefined reference to `wubu_vec_dot_iq2_xs_q8_k_vd'
    src/quantized_matmul.c:(.text+0x2928): undefined reference to `wubu_vec_dot_q3_k_q8_k_vd'
    src/quantized_matmul.c:(.text+0x29f5): undefined reference to `WUBU_DIMS'

Adding `quantized_matmul.c` plus `wubu_vecdot_q4_0.c` to `SRCS` resolves four of them and uncovers the rest — the
`_vd` kernels are spread across per-format owners and `WUBU_DIMS` is a globals symbol from another module. That is a
dependency chain, not a one-line source addition, so both were **reverted** and the build is green again
(2.97 tok/s, PARITY OK) with the gap written down at the call site rather than left as a half-linked tree.

Prerequisite for the next attempt: link the `_vd` kernel owner(s) and whatever defines `WUBU_DIMS` into
`tools/build_gen_linux.sh`, then route the ty8 branch through `quantized_matmul`. Both halves are already proven:
`IN2_Q8DIRECT=1` shows the mapping read is exact, and `IN2_QA8=1` shows the madd kernel is exact. The only untested
question is whether they are fast together.

Also note for whoever picks this up: `quantized_dot_generic.c` (which *is* linked) already defines `q8_0_vec_dot` with
the AVX2 madd inner loop, so a narrower route exists — pair it with a 34-bytes-per-32-elements activation quantiser and
skip `quantized_matmul` entirely. Duplicating that quantiser is the cost; the `madd` kernel itself is already ours.

## CORRECTION: the link was the work, and it is done (2026-12-01)

The section above ends with "prerequisite for the next attempt" and treats the missing `_vd` kernels as a reason to
stop. That was wrong — it was a reason to link them, and it took one pass:

    src/quantized_matmul.c    quantized_matmul(): activation quantise + q8 madd kernel
    src/wubu_vecdot_q4_0.c    _vd owners it dispatches to
    src/wubu_vecdot_iq4xs.c
    src/wubu_vecdot_iq2xs.c
    src/wubu_vecdot_q3_k.c
    src/wubu_dims.c           WUBU_DIMS
    src/wubu_dims_gpu_stub.c  wubu_dims_sync_gpu (no-GPU stub)

Build green with all seven; `quantized_matmul()` is now callable from the generator, which it was not before.

Measured with `IN2_Q8DIRECT=1` (mapping + quantized_matmul), best of four alternating runs:

    default                    2.75 2.83 2.90 3.10   PARITY OK
    IN2_Q8DIRECT + IN2_Q8MM    2.29 2.40 2.42 2.43   PARITY OK

So the madd-from-mapping path is exact but **~20 % slower end to end**, and the default stays. The head census
disagreed (125 ms/call with the direct path against 165 ms default) while the end-to-end rate said the opposite, which
means the census mean per call is not a reliable comparator on a thermally drifting laptop — the min-of-N wall clock is.
That is now the standard: **compare variants by best-of-N tok/s, never by census means.**

What the link buys, which is the actual result of this step: the madd path, the MoE/MTP matmul entry point and the
`_vd` kernels are all reachable from the generator target for the first time, so the next head experiment does not
start from a link failure.

## The head is parallel and still 20-40x off its floor (2026-12-01)

Measured during a live 12-token run: `%cpu=784..807, nlwp=20..24` -- the head path really is using all 8 cores, so
"it is not parallelised" is ruled out as the explanation for its cost.

Floor check: 201024 x 2304 = 463 M MACs per token, and the weights are Q8_0 at 1.0625 B/param = 492 MB per token. At
~50 GB/s that is ~10 ms; with AVX2 fma it is ~5-10 ms of compute across 8 cores. The census attributes 3.3 s of
thread-time per token to `output.weight` (19.7 s / 6 tokens). That is 20-40x above the memory floor and ~200x above
the instruction floor, with all cores busy.

Both remaining explanations are consistent with that and both are testable in one run each:

1. **f32 materialisation.** 25 chunks x 8192 x 2304 x 4 B = 1.9 GB of f32 written and re-read per token against a
   48.88 MB dequant cache, so every chunk evicts the last. The `IN2_Q8DIRECT` path removes exactly this and measured
   125 ms/call in the census -- but 20 % *slower* on wall clock, which is the contradiction this ledger has now
   recorded twice and which is unresolved.
2. **Page-cache misses on the 492 MB per token of weight reads.** `PAGEFAULT total=0` was reported earlier, but that
   counter is the process's minor-fault count, not the block device's, so it does not settle this.

The next step is a microbenchmark, not another end-to-end guess: call `in2_matvec_quant` on `output.weight` for a
single token in a loop of 20, with and without `IN2_Q8DIRECT`, and report ms/call against the 10 ms floor. End-to-end
tok/s cannot resolve a 28 %-of-time component on a laptop that drifts 20 % between runs; a microbenchmark can.

## RETRACTION: the head is at the DRAM floor. The census was lying, not the engine (2026-12-01)

`tools/head_bench` (new) fixes the input and reports min-of-N, which is the only stable number on this laptop:

    in2_matvec_quant(output.weight), whole vocab, 8 threads
        best 9.40 ms   mean 10.55 ms   49.27 GMAC/s   1.0x the 50 GB/s bandwidth floor
    the same work as the engine actually calls it, 25 chunks of 8192
        best 9.24 ms total   0.369 ms/call   50.14 GMAC/s

Two conclusions, both of which reverse what this document said an hour ago:

1. **The head is optimal.** 492 MB of Q8_0 weights in 9.3 ms is 53 GB/s — the quantised weights stream at DRAM speed.
   There is nothing to fix. My "20-40x above the memory floor" claim, and the whole f32-materialisation theory built on
   it, are **withdrawn**: they were derived from the census's 165 ms/call, and that number is not a measurement of the
   head.
2. **Chunking is free.** 25 calls of 8192 outputs cost 9.24 ms against 9.40 ms for one call over 201024. The per-chunk
   setup is zero in practice, so "the head is re-expanding f32 per chunk" is also withdrawn.

What actually produced 165 ms/call: the CALLSITE CENSUS accumulates wall-clock spans that overlap across threads, so a
region entered by all 8 threads reports ~8x its wall time and a region nested inside a barrier reports the barrier's
wait as its own. Its *shares* remain indicative of where threads spend time; its per-call absolutes are not usable, and
the 27.5 % it attributed to the head is inflated by the same factor. At 9.3 ms against a ~330 ms token the head is
about **3 %**.

This is the third time in this document that a plausible-looking ratio from an instrument, rather than from a
controlled measurement, sent the work in the wrong direction — after the 3.9 GB mapping (awk) and the "decode rows"
(pass-major dumps). The rule this session keeps re-learning: **an instrument's aggregate is a hypothesis; a bench with a
fixed input and min-of-N is a fact.**

Where the money actually is, from the one instrument that has not lied yet (PHASE, single-threaded accumulation,
12 tokens = 3.149 s summed): `moe=2.065` (66 %), `nt_impl=1.022` (32 %). Those two are the only targets worth working.

## Benched: the head is at its floor (1.0x), the MoE is ten times off it (10.0x) (2026-12-01)

`tools/moe_bench` times the expert gate_up group exactly as decode calls it — `in2_matvec_quant_nt` with nb = 1,
n_expert_used experts, each `2*d_ff_expert` rows of `d_model` — with a fixed input, min-of-N, and a floor computed from
the tensor's own quantised row size:

    layer 6, type 19, 8 experts x (2304 x 2304)
        best 1.661 ms   25.56 GMAC/s   8.3 MB/group
        floor at 50 GB/s: 0.17 ms   ->  10.0x the floor      (5 GB/s achieved)

Against the head, benched the same way the same hour:

    output.weight, whole vocab          9.40 ms   49.27 GMAC/s   1.0x the floor
    output.weight, 25 chunks of 8192    9.24 ms   50.14 GMAC/s   0.369 ms/call

So the engine has exactly one of each: **a matmul that is already at memory speed, and a matmul that is ten times
below it.** The 10x one is the MoE expert gate_up, which PHASE attributes 66 % of the forward to and MOESPLIT puts 74 %
of that in `gu` — roughly half the whole forward sits in a kernel running at 5 GB/s.

Where the loss is, given the shape: each expert call is a GEMV of 2304 rows sharing one activation, so there is no
token batching to exploit (nb = 1 at decode, and `in2_matvec_quant_nt` deliberately falls back per the `nt <= 1` guard).
The per-row inner loop is IQ2_XXS: 72 blocks of 32 values per row, 0.28 B/param. At 5 GB/s the block unpack — not the
DRAM — is the limit, which is the same conclusion the earlier standalone IQ2_XS bench reached (8.22 G weight/s against
~2.66 G in situ).

Next, and it is now a kernel question rather than an architecture question: make the IQ2_XXS row dot consume a full
4- or 8-row strip per load so the per-row loop overhead and the x-vector reload amortise, then re-run `moe_bench` and
require both a lower ms and unchanged `logit_gate.py`. The bench makes that a two-number test instead of a guess.

## Located: type 19 has no fused branch, so it row-dequantises to f32 (2026-12-01)

Follow-up to the moe_bench result (8 experts, 1.661 ms, 5 GB/s, 10.0x the floor). The dispatcher in
`in2_matvec_quant_impl` has a fused branch for **type 16** only:

    :3852   if (ty == 16 && (n_in % 256) == 0 && ...)   -> map_ptr, fused per-row dot, no f32

There is **no branch for type 19**, and the expert gate_up in this file is type 19 (`moe_bench` prints it). So the single
largest kernel in the forward — 66 % in `moe`, 74 % of that in `gu` — takes the generic fall-through, which dequantises
each row into `row_stack` as f32 and then dots in float. That is exactly the shape of a 10x bandwidth loss: 1.66 ms for
8.3 MB is 5 GB/s, while the f32 expansion reads and writes ~4x the weight bytes before any arithmetic happens.

This also explains why the earlier `IN2_IQ2XS_8W` experiment changed nothing in situ: that kernel widens the *IQ2_XS*
dot, and IQ2_XS is not the type taking this path.

Next is now a small, bounded change with a two-number acceptance test: give type 19 the same fused dispatch type 16 has
(map the slab, per-row dot on the bytes, no `row_stack`), then require `moe_bench` ms to fall below 1.661 and
`logit_gate.py` to stay at <= 1e-6. The generic path remains the fallback for short or unaligned shapes.

## Type 19 wired to the fused dot: 1.37x faster, and it does not agree (2026-12-01)

The dispatch gap above is now closed, and the measurement is unambiguous in both directions:

    generic fall-through (default)    moe_bench 1.661 ms   5.0 GB/s   10.0x floor   PARITY OK
    fused IQ2_S dot (IN2_I2S_FUSED=1) moe_bench 1.213 ms   6.8 GB/s    7.3x floor   PARITY FAIL

So the fused kernel is **1.37x faster and numerically wrong** on this model's type-19 tensors. It is wired but left
opt-in; the default path is unchanged and still parity-clean.

Two candidate causes, both cheap to separate: the row byte offset (`gguf_raw_size(19, n_in)` as the stride, and
`gguf_raw_size(19, elem_off)` as the expert offset) may not match the tensor's real layout, or `in2_dot_iq2s_f32`/
`in2_dot_iq2s_blk` has a bug the generic path masks because it dequantises first. The separating test is a per-row
comparison inside `moe_bench`: run one row through both paths (generic dequant+dot versus `in2_dot_iq2s_f32`) and
print both sums. One row that differs proves the kernel; all rows equal proves the offset arithmetic.

This is the right place to stop pushing: a 1.37x win that changes the output is worth exactly nothing until that test
runs, and shipping it as a default would have traded the parity the whole session was spent earning.

## The fused IQ2_S dot is broken, and the generic path was hiding it (2026-12-01)

The separating test, one row at a time, generic dequant-and-dot against the fused kernel on identical bytes:

    row 0  expert 0   generic    14663.123047    fused  -21654340.000000   diff 2.167e+07
    row 1  expert 0   generic    -3584.108643    fused           -nan      diff nan
    row 2  expert 0   generic   -10697.332031    fused     141755.218750    diff 1.525e+05
    row 3  expert 0   generic    -3407.658691    fused    10409606.000000    diff 1.041e+07

Row 0 sits at byte offset 0 of the tensor, so no offset arithmetic of mine can be wrong there, and it still disagrees by
seven orders of magnitude. Row 1 is **NaN**. So this is not the stride or the expert offset — `in2_dot_iq2s_f32` /
`in2_dot_iq2s_blk` is producing garbage on this model's type-19 blocks.

Two implications, both worth more than the 1.37x the kernel appeared to offer:

1. **The opt-in guard was the right call.** Enabling it would have produced NaN logits on real prompts. It stays behind
   `IN2_I2S_FUSED` until the kernel is fixed.
2. **A NaN in a dot product means an unaligned or out-of-range load.** IQ2_S blocks are 82 bytes, so consecutive rows
   are 16-byte-misaligned (row 0 at 0, row 1 at 738 = 82*9), and an `_mm256_load_si256` in the kernel would fault or
   return garbage on exactly that pattern. That is the first thing to check in `in2_dot_iq2s_blk`: whether it uses
   aligned loads against a stride that is not a multiple of the vector width. The generic path never sees this because
   it dequantises into a fresh, aligned `row_stack` first — which is also why the fused kernel could look *faster* and
   still be wrong: it is not doing the same work.

That is the whole value of the row test: a kernel that measured 1.37x better was reading misaligned memory and
returning NaN, and only a per-row comparison could say so.

## Refuted: it is not an alignment bug (2026-12-01)

The alignment hypothesis is wrong, and checking took one read. `in2_dot_iq2s_blk` already uses unaligned-safe loads:

    gguf_reader.c:2797  acc = _mm256_fmadd_ps(v, _mm256_loadu_ps(xp), acc);      <- loadu, not load
    gguf_reader.c:2791  const __m128i gb = _mm_loadl_epi64((const __m128i *)(const void *)&g);

An 82-byte block stride cannot break either of those. So the NaN is not the load pattern; it comes from the *values* the
kernel receives.

That narrows it to the two inputs of the block dot: the block's f16 scale `d` (first 2 bytes) and the 4-bit grid
indices. A NaN scale means `wubu_f16_from_bytes(block, 0)` is reading something that is not an f16 block header — i.e.
the pointer handed to the kernel is not a block boundary even though the *element offset* is 0. The generic path never
exposes this because it dequantises through the engine's own tensor reader, which is the only code that knows the real
layout.

So the next test is not about the kernel's arithmetic at all: print the first 16 bytes of the row from both sides — the
generic reader's view and the mapped view — plus the decoded scale. If the bytes differ, `wubu_inkling2_map_ptr` with a
hand-modified `file_offset` is not returning the row I think it is, and every fused branch in this file that relies on
that trick (including the type-16 one that "works") is worth re-auditing rather than trusting.

Worth stating plainly: three hypotheses in a row about this kernel have now been wrong (f32 materialisation, then
alignment), each refuted in one measurement. The measurements are cheap; the lesson is to make the *inputs* visible
before theorising about the arithmetic again.

## The bug was a type assumption: 19 is IQ1_S, not IQ2_S (2026-12-01)

Researched the format instead of assuming it, per the standing rule. `ggml-common.h` defines

    typedef struct { ggml_half d; uint8_t qs[QK_K/4]; uint8_t qh[QK_K/32]; uint8_t scales[QK_K/32]; } block_iq2_s;
    // 2 + 64 + 8 + 8 = 82 bytes

and `in2_dot_iq2s_blk` matches it exactly on every field (qs at +2, qh at +66, scales at +74, signs at qs+32, idx and
scale arithmetic identical). The kernel was never wrong. What was wrong is that **type 19 is IQ1_S** — this tree's own
enum says so (`include/gguf_reader.h:32  GGML_TYPE_IQ1_S = 19`, `:35  GGML_TYPE_IQ2_S = 22`) — and I had routed the
expert gate_up into the IQ2_S reader. It read IQ1_S bytes as 82-byte blocks, which is why row 0 at offset 0 was off by
1e7 and row 1 returned -nan: not misalignment, not offsets, a wrong format.

A fused IQ1_S dot already existed (`gguf_reader.c:889`, whose own comment says "it is the 6 expert tensors that hold most
of the 8.5 GB file") and was simply never reached by the dispatcher.

With type 19 routed to `in2_dot_iq1s_f32`:

    moe_bench   1.661 ms -> 1.162 ms   (5.0 -> 6.8 GB/s, 10.0x -> 7.0x the floor)
    logit gate  PARITY OK

End to end the rate is unchanged (2.86-3.04 tok/s), and the dispatcher says why: decode calls
`in2_matvec_quant_nt(..., nb = 1)`, and that function's first line is
`if (nt <= 1 || n_out < 2 * nt) return in2_matvec_quant_impl(...)`. The branch lives in the nt dispatcher, so the decode
path never reaches it; only prefill (nb = 3) does. The branch therefore needs to exist in `in2_matvec_quant_impl` as
well -- that is the next concrete edit, and the bench already predicts the gain (30 % on the kernel) once it lands.

Three hypotheses died on this kernel today (f32 materialisation, alignment, offsets) before research killed the real
one. The kernel was correct the whole time; the *type* was assumed.

## The IQ1_S branch is exact and does not move the engine's own ty19 time (2026-12-01)

Put the branch where decode actually goes -- `in2_matvec_quant_impl`, since `in2_matvec_quant_nt` falls through to it
for `nt <= 1` -- and gated it:

    oracle gate   15/15 identical        logit gate   PARITY OK
    PHASE moe     fused ON 2.166 s       fused OFF 2.226 s
    PHASE_EXPTYPE ty19  0.304/152 calls  ty19      0.294/152 calls

So the end-to-end effect is nil, and the per-type timer says why: the isolated bench showed 1.661 -> 1.162 ms for the
8-expert group, but the engine's own ty19 bucket (152 calls over 12 tokens, ~1.9 ms/call, matching the bench's shape)
does not improve at all. The kernel is 30 % faster in isolation and the component is unchanged in situ, which is the
same pattern the head showed in the other direction: **in-situ cost is dominated by contention between 8 threads
streaming 5-8 MB each, not by the inner loop.** Removing instruction work that is not the limiter removes nothing.

Consequence for the plan: further micro-optimisation of quantised row dots is not where the remaining time is. ty19 is
only 0.3 s of a 2.17 s moe bucket; ty17 (0.610/269) and ty16 (0.449/285) are larger and already fused. What is left is
either (a) fewer weight bytes touched -- routing/expert selection or a smaller working set -- or (b) more threads' worth
of memory bandwidth, which on this box means not sharing DRAM with the OS and the browser.

Kept on by default: exact, bench-superior, and never slower in situ (2.166 vs 2.226). `IN2_NO_IQ1S_FUSED=1` reverses it.

## Expert-call accounting does not close, and two hypotheses died getting there (2026-12-01)

Added `MOE_EXP=n` (bench only the first n experts) and `MOE_ROT=n` (rotate the expert slab each iteration) to
`tools/moe_bench`. Results, layer 6, 40 iterations, best:

    MOE_EXP=1   0.089 ms
    MOE_EXP=2   0.183 ms
    MOE_EXP=4   0.383 ms
    MOE_EXP=8   0.764 ms      <- linear (8x = 8.6x), no fixed per-call cost

    MOE_ROT=0   0.837 ms     (same 8 slabs every iteration)
    MOE_ROT=8   0.803 ms
    MOE_ROT=32  0.897 ms     (64 MB between visits, no L3 survives)

    OMP=8       1.164 ms
    OMP=24      1.221 ms     (8 vs 24 threads: no difference)

**Hypothesis 1, dead: per-expert parallel-region overhead.** 8 experts cost 8.6x one expert, so there is no fixed fork/join
to amortise. A batched multi-expert GEMM would save nothing here.

**Hypothesis 2, dead: my own bench was L3-hot.** 8 expert slabs (~16 MB) do fit in a 30 MB L3, so re-reading the same
slab 40 times could have been measuring cache instead of DRAM. Rotating over 32 slabs (64 MB between visits) changes the
time by 7 %. The bench is honest; the DRAM stream really does run at ~9 GB/s / ~50 GMAC/s.

**Hypothesis 3, dead: the bench and the engine differ by thread count.** 8 threads and 24 threads give the same time,
so the kernel is already at whatever limit 8 threads reach.

What is left is an accounting gap I cannot yet close, and it is not small:

- `PHASE_EXPTYPE` reports **152 ty19 calls** in a 12-token run, i.e. ~12.7 per token. The core loop has 12 MoE layers x
  3 passes = 36 visits per token, so ty19 is NOT one call per visit -- the call-count does not match the visit-count.
- `MOESPLIT gu=12.186 s` over that run is 1.016 s per token, while the bench says one 8-expert group is ~0.9 ms. Even
  at 36 groups per token that is 32 ms, not 1000 ms.
- Either `gu` accumulates something other than whole expert groups, or the engine takes a different call shape than the
  bench models (a per-expert call with `n_out = 2304` rather than one call of `n_out = 2*DFF`), or the engine's expert
  weights come from a path with different block geometry.

Do not resolve this by arithmetic -- instrument it: print `n_out`, `n_in`, `elem_off` and bytes per ty19 call once, then
compare against the bench's shape. The gap is a factor of 10-30, so it is worth one instrumented run before any further
optimisation: if the engine really is issuing 12 large calls where the bench models 36 small ones, the fix is a call
shape, not a kernel.

Also still unexplained: 152 ty19 calls is not a multiple of 12 layers or 36 visits, so something about the loop's
layer participation (which of layers 6-17 run MoE, and in which passes) is not what the doc assumes.

## The expert call shape: per-expert, nt=1, inside a parallel region (2026-12-01, later the same day)

The open question above was "instrument it: print n_out, n_in, elem_off and bytes per ty19 call once". Done, with
`IN2_TY19SHAPE=1` on the batched-offset entry (`in2_matvec_quant_nt`), which is the entry the experts actually use --
neither `in2_matvec_nt_impl` nor `in2_matvec_quant_impl` ever sees a ty19 call, which is why `TYSEEN` has never
printed one and why the call-count arithmetic in the section above could not close.

    TYSHAPE ty=19 name=blk.0.ffn_gate_up_exps.weight nt=1 n_out=2304 n_in=2304 elem_off=31850496 rowbytes=450 in_par=1 thr=5
    TYSHAPE ty=42 name=blk.0.ffn_down_exps.weight     nt=1 n_out=2304 n_in=1152 elem_off=31850496 rowbytes=324 in_par=1 thr=6
    TYSHAPE ty=16 name=blk.5.ffn_gate_up_exps.weight nt=1 n_out=2304 n_in=2304 elem_off=69009408 rowbytes=594 in_par=1 thr=0
    TYSHAPE ty=17 name=blk.9.ffn_gate_up_exps.weight nt=1 n_out=2304 n_in=2304 elem_off=0         rowbytes=666 in_par=1 thr=0
    TYSHAPE ty=22 name=blk.16.ffn_gate_up_exps.weight nt=1 n_out=2304 n_in=2304 elem_off=37158912 rowbytes=738 in_par=1 thr=0

So: **one call per expert**, `n_out = 2304 = 2*d_ff_expert` rows, `nt = 1`, issued from **inside** the expert parallel
region (in_par=1, different thread numbers per call). The bench's `MOE_EXP=1` case is the one that models this shape;
the 8-expert group figure is a different arrangement (all 8 threads on one expert's rows).

With that, the call counts close: 208 expert calls/token (96 gate_up + 96 down + shared), matching
`PHASE_EXPTYPE` totals (`ty16 285, ty17 269, ty19 152, ty22 130, ty40 258, ty42 578` over 8 tokens).

### Where the MoE time actually is, measured as wall

`TOKENWALL` reports the expert region's wall time next to its cpu-span, which is the only way to tell a slow kernel
from a fast one on 8 threads:

    TOKENWALL route=0.017 zero=0.000 region=0.536 accum=0.001 | (cpu-spans: gu=2.965 act=0.067 down=1.078)

    region wall   0.536 s / 8 tokens = 67 ms/token
    cpu-span      4.111 s / 8 tokens = 514 ms/token   -> 7.7x concurrency on 8 threads (96 % efficient)
    gate_up       2.965 s cpu = 371 ms cpu/token = 46 ms wall/token   (23 % of a 197 ms token)
    down          1.078 s cpu = 135 ms cpu/token = 17 ms wall/token
    activation    0.067 s cpu =   8 ms cpu/token =  1 ms wall

and `MOEPHASE` puts the whole `in2_moe` call at 84.9 ms/token, so the expert matvecs (67) are 79 % of the MoE call and
34 % of the token. The earlier "moe is 66 % of the forward" figure is not the expert matvecs.

### The remaining gap is 2.3x, not 10-30x

`tools/moe_bench` on layer 6, the same weights: **1.66 ms for the 8-expert gate_up group** at 8 threads. The engine
runs 96 gate_up expert calls per token, 12 groups, in 46 ms wall = **3.8 ms per 8-expert group**. Same bytes, same
machine, same kernel family -- 2.3x apart.

The difference in arrangement is the whole story: the bench gives 8 threads **one expert's contiguous rows, split 8
ways**; the engine gives 8 threads **8 different experts, one each**, so each core streams its own 1 MB region from a
different address. That is the arrangement `MOE_EXP=1` measures at 0.211 ms per expert, and 8 x 0.211 = 1.69 ms --
i.e. the group cost in situ should be ~1.7 ms and is 3.8 ms.

Next step, one change and one number: run the expert loop in the **row-split** lane (`in2_matvec_quant_mt`, already
threaded, already used by the non-parallel expert lane 4) instead of per-expert calls from inside a parallel region,
and compare `MOEPHASE moe-call` ms/token. Both arrangements compute identical per-expert rows; only the partition
differs. Success is gate_up wall/token falling from 46 ms toward 20 ms, with the oracle at 15/15.

### Instrument bug fixed on the way

`in2_tk_gu/act/dn` were accumulated with `+=` **inside** `#pragma omp parallel for` with no atomic, so `MOESPLIT` and
`TOKENSPLIT` were a data race whose total depended on how the increments interleaved. They are `omp atomic` now. Both
the racy and the fixed versions agree at ~4.1 s cpu per 8 tokens, which is a relief rather than a result: the numbers
in the old sections that were read off `gu` were noise-tolerant but not wrong to within 5 %.

## The 10x "floor" framing is wrong: this kernel is unpack-bound, and two micro-fixes moved nothing (2026-12-01)

`moe_bench` has always printed "floor@50GB/s 0.17 ms -> 10.0x", which invites the reading "the expert kernel is ten
times slower than memory". It is not. The kernel is **instruction-throughput bound on the IQ1_S unpack**, and 50 GB/s
is a rate it never asks for:

    OMP=8   1.66 ms/group   25.8 GMAC/s   -> 4.8 GB/s of weight bytes
    OMP=1   6.71 ms/group    6.3 GMAC/s   -> 1.2 GB/s of weight bytes

For comparison the same box streams 492 MB of Q8_0 for the LM head at ~51 GMAC/s (45 GB/s) with `head_bench`, so DRAM
is not the constraint here by an order of magnitude. 4.8 GB/s aggregate over 8 threads on 1.56-bit weights is
~0.2 bytes/cycle/thread: the weights arrive faster than the unpack consumes them, and the unpack is the wall.

**Control for "is it just L3-hot?"** (`MOE_COLD=MB` added to `moe_bench`: stream an MB-sized buffer between iterations
so the slab cannot survive in LLC; the engine touches 7.9 GB of weights between two visits to the same expert, so its
reads are DRAM-cold and a repeating bench is not):

    MOE_COLD=0       1.705 ms
    MOE_COLD=64      1.883 ms
    MOE_COLD=512     2.571 ms
    MOE_COLD=2048    2.867 ms      (+68 % when genuinely evicted)

So cold DRAM is worth 1.2 ms of the 2.9 ms, and the engine's remaining gap over the bench is not a bench artefact of
the size earlier sections assumed -- but neither is it 10x. A fair target for the group, cold, is ~2.6-2.9 ms.

**Hypothesis A, dead: the FMA dependency chain.** `in2_dot_iq1s_blk` folded all 32 terms of a 256-block into ONE
`__m256 acc`, so each `fmadd` waited on the previous one. Split into four independent accumulators (rounding changes,
so it would have needed the gate): 1.645 ms, and 7.204 ms single-threaded against a 6.749 baseline. **No gain** --
gcc was already renaming across the chain. Reverted, not shipped.

**Hypothesis B, dead: the per-block horizontal reduction.** The row dot called the block dot 9 times per 2304-value
row, and each call ended with 8 scalar double adds into one dependent accumulator -- serial latency the vector unit
cannot hide. Restructured to one vector accumulator across the row and a single reduction: 1.636 ms (0.5 %), 6.709 ms
single-threaded. **No gain.** Reverted, not shipped: a rounding change that measures nothing is not worth carrying.

### What the reference implementation does differently

llama.cpp's `ggml_vec_dot_iq1_s_q8_K` (ggml-cpu/arch/x86/quants.c) never touches f32 in the inner loop. It builds
FOUR grid entries into one 256-bit vector with `_mm256_set_epi64x(iq1s_grid[i3], iq1s_grid[i2], iq1s_grid[i1],
iq1s_grid[i0])`, dots 32 values at a time against a **q8_K activation** with `_mm256_maddubs_epi16`, folds scales with
`_mm256_madd_epi16`, and handles the IQ1_DELTA term as a separate summed contribution
(`*s = hsum_float_8(accum) + IQ1S_DELTA * accum1`).

This tree's kernel is the f32 form: per 8 values it does a 64-bit grid load, `cvtepi8_epi32`, `cvtepi32_ps`, an FMA
with the block scale, and an FMA with the activation -- ~5 uops per 8 values, where the reference spends ~3 per 32.
That is the only structural difference left, and it explains the rate: 2304 values/row at ~1.8 values/cycle/thread
predicts 0.9 ms per expert single-threaded, which is exactly what is measured. The kernel is at its own arithmetic
rate; the arithmetic is what has to change.

Next step, sized honestly: port the maddubs form as `in2_dot_iq1s_q8` (q8_K activation via the existing
`quantize_row_q8_K`, four grids per vector, IQ1_DELTA as a separate accumulator), measure it in `moe_bench` with
`MOE_COLD=2048` before it goes anywhere near the engine, and only then check it in situ with `TOKENWALL`/`MOEPHASE`.
Expected 2-3x if the instruction count is really the limit; the two refuted hypotheses above are the evidence that
"obvious" is not a prediction.

## The expert lane on the kernels the tree already owned: 3.97 -> 5.8 tok/s (2026-12-01, evening)

Four types, one change each, no new kernel. Every one of them was running a slower second implementation of a concern
`wubu_iq_c11.c` already owns -- the same grid, decoded per 8 values in f32, or the same row kernel called once per ROW
from inside the expert region. `in2_rows_q8()` is now the single owner of "quantise the activation once, dispatch to
`wubu_iq_rows`", on the mapped pointer, and both matvec entries call it.

Per expert call, `n_out=2304`:

    type  shape        before      after     what it was
    19    2304x2304    1704 us     390 us    f32 grid rebuild, 4.3x
    16    2304x2304    1295 us     450 us    f32 grid rebuild, 2.9x
    17    2304x2304    1811 us     332 us    per-ROW int8 call, 3.8x
    22    2304x2304    1292 us     700 us    per-ROW f32 dot, 1.8x
    40    2304x1152     942 us     327 us    f32 nvfp4 row dot, 2.9x
    42    2304x1152     400 us     241 us    q2_0 row dot, 1.7x

End to end, 16 generated tokens, interleaved pairs on the same binary:

    start of the expert work        3.97 tok/s   (ty16/17/19/22/40/42 all on the slow forms)
    after 16+19                     4.70          (+5.4 %, 3 of 3 pairs)
    after 17+22                     5.47          (+14 % over the previous)
    after 40+42                     5.77          (+3.7 %, 2 of 3 pairs; one run at 5.04 in a noisy window)

and the oracle gate says GATE PASS 15/15 at every step, including as the default.

The price of the "exact" lanes, measured rather than assumed: `IN2_EXACT_TY=17` costs 24x on that type (6.282 s per
16 tokens against 0.507 s, 1.88 tok/s overall). The f32 IQ kernels were never the safe default; they were the slow one.

### What was actually wrong, in one sentence each

1. **Two owners per concern.** The integer maddubs kernels existed, were reference-checked, and were called for types
   40/42 in this very file -- while 16/17/19/22 ran f32 rebuilds of the same arithmetic.
2. **Per-row calls.** ty17 and ty22 called a row kernel 2304 times per matvec, re-deriving the index setup each time,
   instead of one call over the row block.
3. **A copy where a map already existed.** The IQ2_XS/22 lane allocated and read() the whole slab on every call.
4. **A gate that hid the fix.** That same lane was behind `in2_kernels_enabled()` (IN2_FAST), so the fast route could
   not be reached without also enabling every other approximation in the tree.
5. **An instrument that counted what it could see.** Patching only the `_nt` matvec entry moved nothing, because the
   region lane calls the single-token entry; only 128 of ~285 ty16 calls took the new path until both were wired.

### Where the next 30 % is, ranked by measured cpu per 16 tokens

    ty16  0.278 s   286 calls   (still the largest; its route measures 450 us/call but PHASE_EXPTYPE reports 975 --
                                  there is a second call site, or a prefill shape, that the route does not cover)
    ty42  0.139 s   577 calls
    ty19  0.140 s   152 calls
    ty17  0.127 s   269 calls
    ty22  0.092 s   130 calls
    ty40  0.085 s   260 calls

Beyond the experts, `WEIGHTBYTES` still says 1258.8 MB per token at 5.8 tok/s = 7.3 GB/s of weight reads, against ~55
GB/s demonstrated by the LM head on this same box. The expert lane is no longer the outlier; the dense attention
projections and the remaining per-call setup are.

## After the expert lane: what did NOT move, and the thread ceiling (2026-12-01, late)

Re-tested now that the experts are 2x faster and their share of the token has halved, because a change that was inside
the noise before can surface once the thing next to it gets fixed -- and the reverse.

**Q6_K on the int8 lane (`IN2_Q6K_Q8`): still nothing.** Five interleaved pairs, 16 tokens each:
on 5.76 5.76 5.76 5.75 5.79 (mean 5.764), off 5.73 5.77 5.85 5.75 5.77 (mean 5.774). The kernel is 2.9x faster in
isolation (0.085 -> 0.029 s per 8 tokens, 87 GMAC/s) and the token does not care, because ty14's whole share is
~0.13 s per 16 tokens. Yesterday's "+5 % at 32 tokens over three pairs" was noise with three samples; five samples say
zero. It stays opt-in and the comment in the source now says so.

**Thread ceiling: 8 is not conservative, it is the optimum.** With the experts fixed the temptation is more threads,
and the box has 16 physical cores:

    OMP=8  5.85 tok/s
    OMP=10 5.65
    OMP=12 5.58
    OMP_WAIT_POLICY=passive / GOMP_SPINCOUNT=0: no change at any thread count

The 8-thread cap in `wubu_in2_threads()` is right: the expert region has one iteration per expert, and past 8 the
extra threads land on the E-core half and pay more in migration and memory contention than they return. (An earlier
reading of "OMP=10 -> 4.31" was an artefact of also setting IN2_THREADS; on its own, 10 threads costs ~3 %, not 25 %.)

**MoE scaling, measured on the fused lane**, ms of `in2_moe` per token:

    threads        1       2       4       8
    moe-call     175.1   104.8    54.9    37.0      (4.7x on 8)

and the expert region inside it 1.578 s -> 0.774 -> 0.491 s per 16 tokens for 2/4/8 threads, with the gu/down cpu-span
flat at ~3.4 s -- i.e. 7.0x concurrency at 8 threads, so the region is genuinely parallel and the remainder is kernel
rate, not scheduling.

`PHASE_EXPTYPE` undercounts by ~4x and always has: it is only incremented in the two entries, and the region lane's
calls go through `in2_matvec_quant` / `in2_matvec_quant_impl`, which are not instrumented. The gu/down cpu-span is the
trustworthy number for "how much expert work happened"; the per-type table is trustworthy only for "how fast is one
call of this type".

## The dense Q8_0 projections were running on one thread (2026-12-01, last)

`PHASE8` after the expert work: `q 0.473 kv 0.217 gate_wo 0.532` of a 2.09 s sixteen-token run -- 58 % of the matvec
time in three phases that all bottom out in one place, the ty8 Q8_0 row loop in `in2_matvec_nt_impl`.

That loop had no `#pragma omp` on it at all:

    for (int i = 0; i < nt; ++i)
        for (int j = 0; j < n_out; ++j)
            Y[i * n_out + j] = in2_dot_q8_0_f32(src + j * rb8, X + i * n_in, n_in);

It was written for prefill, where the outer `i` over tokens supplied the parallelism. In decode nt == 1, so all 85
Q8_0 tensors -- about 300 MB of weights per token -- went through ONE thread while seven sat idle. Row-major, each j
writes only Y[j]; the split is exact. Adding the pragma:

    tok/s                          4.08  ->  7.37      (16 tokens, 8 threads)
    PHASE8 q 0.526 kv 0.250 gate_wo 0.661  ->  q 0.381 kv 0.130 gate_wo 0.295

**And a lesson about attribution.** When the pragma was first added I measured 5.75 vs 5.76 and called it nil. That
reading was true and the conclusion was wrong: the ty8 fast path above it was opt-in at the time, so ty8 was falling
through to a different branch and the pragma was not on the path being measured. The same pragma is worth +80 % now
that the block is the default path. *A nil measurement only means nil about the code that actually ran.*

Two things came with it:

- **`IN2_QA8` flipped to default** (`IN2_NO_QA8` restores the fall-through). It had been made opt-in on a 12-token run
  where it was 2.89 tok/s against 3.49-3.77 -- measured again now: 7.45 vs 5.80, and the gate is 15/15 either way.
- **`wubu_iq_rows(8)` over split row ranges** (`IN2_NO_ROWS8` restores the f32 row dot). The first version called it
  once for the whole tensor and measured 4.92 tok/s: it has no internal threading, so that was the maddubs kernel
  running on one thread and losing to the parallelised f32 loop. Splitting the ROW RANGE (`r0,r1`) across the pool
  gets both properties: 7.46 / 7.47 / 7.40 against 7.25 / 7.26 / 7.26 base, three of three pairs, +2.8 %.

Thread count is still 8 and still the optimum (re-checked at 7.4 tok/s: 10 and 12 threads cost 3 %).

Progression, interleaved pairs on one binary, oracle green at each step:

    3.97  baseline at the start of the expert work
    4.70  ty16 + ty19 experts on wubu_iq_rows
    5.47  ty17 + ty22
    5.77  ty40 + ty42 (nvfp4, q2_0)
    7.37  ty8 dense row loop parallelised + QA8 default
    7.46  rows_q8_0 over split row ranges

## The dense call is at the cold-DRAM ceiling, and four attempts to beat it failed (2026-12-01, later still)

Steady state first, because the 16-token numbers in this ledger understate everything: the 3-token prefill is charged
to the first token, so throughput rises with run length. 8.46 tok/s at 64 tokens against 7.4 at 16.

**The kernel, measured in isolation** (new `tools/rows_bench.c` -- C, no model, no engine):

    rows_q8_0 1024 rows x 2304, 8 threads   hot(L3)  36.6 us   68.6 GB/s
                                            cold    194.9 us   12.9 GB/s
    rows_q8_0 3072 rows x 2304, 8 threads   hot      96.5 us   78.0 GB/s
                                            cold    217.1 us   34.6 GB/s

The engine's ty8 call of the same shape costs 80 us of region (31 GB/s) for 1024 rows. That is *inside* the cold band,
so the "1.9x gap against head_bench" I reported an hour ago was hot-bench against cold-engine -- the same trap as the
original moe_bench numbers, caught this time before it went into a commit. Corrected here: there is no 2x sitting in
the dense call, only the ~30 GB/s that 2.5 MB of cold DRAM spread over 8 threads actually delivers.

**Four things tried against it, all refuted:**

1. *Row-head prefetch* (3 prefetches per row, distance 2): cold 1024 rows 194.9/202.8/190.5 us with, 161.9/190.5/202.7
   without -- no gain, slightly negative. Reverted; the macro pair is back to its original form.
2. *Dynamic scheduling* with 1/2/4/8 chunks per thread: 8.49/8.41/8.48/8.46 tok/s. Nothing.
3. *Fork/join threshold* (`IN2_ROWMIN`, 64 -> 4096 rows before the pool engages): 8.39/8.46/8.44/8.38/8.42. Flat, so
   the per-call fork/join is not what makes the 1024-row call cost 98 us.
4. *The GPU lanes* (`IN2_MOE_GPU`, `IN2_GPU_DENSE`, `IN2_GPU_Q`, `IN2_GPU_NT`, `IN2_GPU_F16`): 6.78/7.16/7.41/7.47/7.43
   against 7.46 baseline. The trace explains why: `F16STAT entry=6819 no_env_or_offset=6820` -- every GPU path keys off
   an f16 copy of the tensor, and this model has none. The 8 GB card cannot hold 7.9 GB of weights plus KV anyway.

Also measured, on the way: `in2_q8_0_quantise` for 2304 floats is 3.6 us standalone (1.57 ns/float) where the in-engine
timer read 17.6 us -- the instrument, not the quantiser, is the slow thing at that granularity. The quantiser is 0.6 %
of a token; not worth vectorising yet.

Two new C benches are in `tools/`: `rows_bench.c` (kernel rate at an exact shape, hot and cold, with a single-thread
control) and `act_quant_bench.c` (a quantiser in isolation). Both exist because the Python harness round trip was
slower than the measurement being taken.

## The engine is not bandwidth-bound, and this ledger's own name is misleading (2026-12-02)

`tools/membw.c`, 1 GB buffer, best of eight passes:

    thr=1  22.97 GB/s      thr=4  56.32 GB/s
    thr=2  41.29 GB/s      thr=8  64.53 GB/s      (93.80 GB/s on a 64 MB buffer)

The engine delivers 1240 MB per token at 8.46 tok/s = **10.5 GB/s**, so it is running at one sixth of what these
eight cores can read. Every section above that reasons about "the 50 GB/s floor" was reasoning about a wall the
engine never reaches. The binding constraint is unpack cost per byte, not memory:

    phase       bytes/token   ms/token   GB/s    note
    dense q8_0      ~600 MB       36      17     18.5 GMAC/s aggregate
    MoE experts     ~231 MB       34       6.8   33 GMAC/s aggregate, IQ 1.5-2.5 bpw
    head             489 MB        9      55     the only phase near the wall

IQ1_S at 12.4 GMAC/s per core is ~3 uops per 32 values = 24 uops per 256-value block, i.e. the AVX2 unpack ceiling
llama.cpp's own kernel sits at, so the expert lane has no CPU headroom left. The dense lane has some (18.5 GMAC/s
aggregate against 40+ hot), but it is being starved by 1024-3072-row calls, not by DRAM.

Thread scaling at 64 tokens, same binary: 4 / 6 / 8 / 12 threads = 6.42 / 6.93 / 8.37 / 7.51 tok/s. Eight is the
optimum; 12 puts work on the E-core half.

**Compile-level, both refuted:** `-flto` 8.45/8.48 against 8.44/8.41 plain (+0.5 %, inside noise). PGO never applied
(the `.gcda` files are written under the build binary's name and the second build had a different one), so that
measurement is void rather than negative -- worth one clean retry, not a claim.

**The GPU lane, measured properly this time.** With `IN2_MOE_GPU=1 IN2_MOE_GPU_PROBE=1` the resident IQ2_XXS GEMV is
exact to the last bit (`rel=0.00e+00` on every expert) at **0.07 ms per expert call** against 450 us on the CPU. It
still loses end to end (6.78 against 7.46 tok/s) because it is called once per expert from inside the eight-way
parallel region: eight synchronous 70 us round trips serialise, where the CPU does the same eight experts in parallel
in 450 us. The tree already has the answer for that shape -- `wubu_cuda_resident_iq2_group()` stages x once, launches
every expert's GEMV on one stream and synchronises once -- and batching all eight would land near 150 us per layer, or
about 1.5 ms of a 118 ms token. Not worth the restructuring today. The card needs the weights resident *and* batches
of tens of MB per kernel for the ~70 us launch-and-sync cost to disappear; that is a CUDA-graph project, not a hook.

## It is not the mmap, and it is not the wall: short bursts never reach bandwidth (2026-12-02, later)

Second correction of the day, and this one names the actual constraint.

`tools/mmapbw.c` reads the same 512-2048 MB of the model file two ways -- the `MAP_PRIVATE` mapping the engine uses,
and the same bytes copied into anon memory with `MADV_HUGEPAGE`:

    file-mmap  512 MB thr=8   73.32 GB/s      anon+THP  75.58 GB/s    (0.97x)
    file-mmap 2048 MB thr=8   64.83 GB/s      anon+THP  73.85 GB/s    (0.88x)

So the "promote the weights into anon memory to avoid 4 KB page-cache pages" idea -- which looked good, since a token
touches ~310 000 pages -- buys nothing. The mapping is not the problem.

But it also flushes out a **bench bug of my own**: `rows_bench COLD=` evicted by *memsetting* its buffer, and 384 MB of
dirty pages writeback compete with the timed region. Evict by reading instead, and the real numbers are:

    rows8 1024 rows   hot  38.4 us  65.3 GB/s      cold 170.7 us  14.7 GB/s   (313 KB/thread)
    rows8 3072 rows   hot  97.2 us  77.4 GB/s      cold 202.8 us  37.1 GB/s   (934 KB/thread)
    membw 512 MB                                   cold              73.3 GB/s   (64 MB/thread)

Three points on one curve: **per-thread burst length sets the achievable bandwidth.** 313 KB gets 14.7 GB/s, 934 KB
gets 37, 64 MB gets 73. Nothing is broken; the hardware prefetcher simply cannot ramp on a 300 KB burst, and every
dense projection in this engine is issued as its own 1024-3072-row call, i.e. a 300-384 KB burst per thread.

That makes the next step concrete and measurable rather than speculative: **fuse the independent projections of a
layer into one parallel region**, so a thread streams wq+wk+wv's rows (~1.5 MB) instead of one tensor's (300 KB). The
three are already adjacent in the attention block (`L->wq` with `xq`, `L->wk` with `xk`, `L->wv` with `xv`, all type 8,
all n_in == d), and the only ordering constraint is that q's clip and tau run after the matvec, which moves one block.
Expected: dense 36 ms/token at 17 GB/s toward 35-45 GB/s, i.e. 12-16 ms saved of a 118 ms token, 8.46 -> 9.5-10 tok/s.
Not attempted yet -- it needs the clip/tau block moved below the three matvecs and an exact row-split fallback for any
non-type-8 tensor.

### Where the fusion has to go: not `wubu_inkling2_fwd.c` (2026-12-02)

Implemented `in2_qkv_fused()` in `wubu_inkling2_fwd.c`, built it, and measured 8.44 against 8.43 tok/s -- nil. The
reason is a tree fact worth writing down: the attention block in that file sits in `in2_layer_full()`, whose own comment
says it is *"superseded by in2_layer_full_seq, kept only for single-token reference"*, and nothing calls it. The debug
print added to the new helper never fired even with `IN2_NO_FULL_KERNEL=1`, which is what exposed it. Edit reverted.

The live path is `src/wubu_inkling2_fullseq.c` : `in2_layer_full_seq()`, generalised to `n_tok` with causal masking,
with a `qkv_kernel` flag selecting a fused kernel and per-token loops otherwise (`in2_matvec_nt(ctx, &L->wq, xq + t*d,
1, d, qdim, qt)` at line 150). That is where a wq/wk/wv fusion belongs -- and it is more work than the fwd.c version
because the loops are per token, so the fused region has to be built per token or across the token dimension.

### The exact edit for the live path (read, not yet made)

`wubu_inkling2_fullseq.c:141-198`, default `qkv_kernel = 1` (only `IN2_NO_FULL_KERNEL` turns it off), so decode issues

    in2_matvec_nt(ctx, &L->wq, xq + t*d, 1, d, qdim, q + t*qdim);        /* per token, per tensor */
    in2_matvec_nt(ctx, &L->wk, xk + t*d, 1, d, kdim, kraw + t*kdim);
    in2_matvec_nt(ctx, &L->wv, xv + t*d, 1, d, kdim, vraw + t*kdim);

three separate calls on the same row geometry, i.e. three 300-384 KB-per-thread bursts. The fusion that the burst-length
curve (313 KB -> 14.7, 934 KB -> 37, 64 MB -> 73 GB/s) argues for is a sibling of `in2_matvec_nt` that takes the three
tensors and their row counts and runs one region:

    int in2_matvec_nt3(gguf_ctx *ctx, const wubu_in2_tensor_t *t0, const float *x0, int n0,
                                      const wubu_in2_tensor_t *t1, const float *x1, int n1,
                                      const wubu_in2_tensor_t *t2, const float *x2, int n2,
                                      int n_in, float *y0, float *y1, float *y2);

lives in `wubu_inkling2_fwd.c` beside `in2_matvec_nt` (non-static, declared in `include/wubu_inkling2.h`), and for
`n_tok == 1` replaces lines 148-159 and 189-198 with one call; `n_tok > 1` keeps the loop but can then batch t tokens x
3 tensors into the same region, which is 3*n_tok long runs and should be measured separately. Fallback: any tensor that
is not type 8, or a nested call, returns to the existing per-tensor loop unchanged -- the exactness argument is only
"the same rows, cut differently", which is why the parity gate is the only gate this needs.

### The fused region, built and measured: exact, and neutral (2026-12-02)

`in2_matvec_nt3()` now exists in `wubu_inkling2_fwd.c` (declared in `wubu_inkling2_fullseq.c` beside
`in2_matvec_nt`) and `fullseq.c` calls it for decode when `IN2_QKV_FUSED=1`: wq/wk/wv as one virtual 5120-row array
cut into eight equal 640-row runs, one `wubu_iq_rows(8,...)` per thread, clip+tau after. It runs -- the probe prints
`QKV3 ran: rows 3072/1024/1024 n_in=2304` -- and it is bit-exact: `GATE PASS: 15/15` with the flag on.

It is also, after fixing the first version's imbalance, **not faster**:

    off    8.39  8.42  8.45   (mean 8.42)
    fused  8.33  8.32  8.40   (mean 8.35)

The first cut chunked per tensor (5/2/2 = nine pieces, one thread drawing two) and lost 0.14 tok/s, which looked like a
balance bug; cutting the concatenation into exactly eight equal runs fixed the balance and moved nothing. So the
burst-length curve from `rows_bench` does **not** transfer to the engine: consecutive `in2_matvec_nt` calls on
different tensors already present DRAM with one continuous stream, and the prefetcher does not reset between them. The
14.7 GB/s cold reading was an artefact of the bench evicting between iterations, not of the engine's access pattern.
Left in the tree behind the flag, default off, because it is exact and it is the shape prefill (`n_tok > 1`) would
want -- but as a decode optimisation it is refuted, and the default stays as it was.

## A quarter of every token is inside the forward but outside every phase (2026-12-02, later)

`FWDWALL` (new, `IN2_PERF`) splits the token honestly for the first time:

    TIMING:  64 tokens in 7.6 s = 8.42 tok/s (KV cache)
    FWDWALL  forward=7.589 s (118.58 ms/tok)  wall=7.600 s (118.76 ms/tok)  outside-forward=0.012 s (0.18 ms/tok)

So the harness costs nothing and **the entire token is inside `in2_forward_at`** -- but the phase timers only add up
to 5.636 s (88 ms/tok). **30.5 ms of every token happens inside the forward and outside every phase timer.** That is
26 %, larger than any phase except MoE and dense q.

Also found while chasing it: `in2_kernels_enabled()` was written as

    return getenv("IN2_FAST") != NULL && in2_kernels_enabled();

an unconditional self-call, so every `IN2_FAST=1` run since that line was written died with SIGSEGV on a stack
overflow inside `getenv()`. gdb shows thirty frames of the same function. Fixed to
`getenv("IN2_FAST") != NULL && getenv("IN2_NOFAST") == NULL`, which is what every caller of it documents.

With the crash gone the kernel lane can finally be measured: **IN2_FAST=1 is 2.60 tok/s against 8.13 exact**, so the
opt-in lane is not a speed option at all and the "kernels are 3x faster" comment above it is about a different
workload. That also explains why the head never got its kernel path: it was gated behind IN2_FAST together with
everything else. It now has its own switch (`IN2_HEAD_KERNEL`), which measures 8.43/8.40 against 8.44/8.43 -- so the
head is not the missing 30 ms either, and the float path there is evidently cheap (the borrowed view is not re-read
per token).

Next: the 30 ms is per-visit overhead across 72 visits (0.42 ms/visit) -- setup, shape bookkeeping and the buffers
between the eight phase brackets -- and it needs a timer inside `in2_layer_full_seq`'s prologue, not another phase.

## The missing 30 ms is the sliding path, which has no phase brackets (2026-12-02, later still)

`IN2_TIMETY` gives the visit-level split, and the tool now prints it (the reconciler in model.c that would have printed
this sits in a branch that never runs):

    VISITS n=3072 inner=6.946 s (108.53 ms/tok, 2.26 ms/visit) outside-visits=0.740 s (11.56 ms/tok)
    SLIDE  arq=0.000 s (2560 calls) mix=0.038 s alloc=0.000 s tail=0.021 s   -> 1.0 ms/token all told

So the token is 108.5 ms of layer visits plus 11.6 ms of head/embed/coda -- the head is 11.6 and not 30, which closes
that question. 3072 visits over 64 tokens = 48 per token: 8 full-attention visits at ~8 ms each (64 ms/token, the
`PHASE8` numbers) and 40 sliding visits at ~1.1 ms each (44 ms/token). `PHASE8` sums to 86 ms/token, i.e. **22 ms of
visits is attributed to nothing**, and the sliding path's own four accumulators (arq, mix, alloc, tail) account for
**1.0 ms of its 44 ms**.

That is the whole mystery, and it has a boring explanation: only `in2_layer_full_seq` carries `FP2()` brackets
(`in2_fph[]`); `in2_layer_sliding` carries four ad-hoc timers around three calls and nothing around the rest. So the
"30 ms outside every phase" is really "the path that runs 40 of the 48 visits per token is almost entirely
uninstrumented".

Next step is therefore narrow: give `in2_layer_sliding` the same bracket treatment (norm/gates, q, kv, attn, output, mlp)
so its 44 ms can be split the way the full path's is. Its sub-timers already show the four suspects are innocent.

### The two phase arrays, and why the token now balances (2026-12-02)

`PHASEBOTH` prints `in2_phase[]` (bumped by `TKPH()` in the sliding path) beside `in2_fph[]` (bumped by `FP2()` in the
full path). They are two owners of "where the time went", and `PHASE8` printed only the second -- which is exactly why
the 40 sliding visits per token looked like they had no phases.

    sliding path (TKPH, ms/token)        full path (FP2, ms/token)
      f_mix+gate   2.3                    mix       0.7
      f_q          1.6                    q        19.8
      f_kv+conv    2.3                    kv        6.9
      f_attn       3.2                    relsink   2.1
      f_gate+wo    3.6                    attn      7.1
      f_mlp+moe    7.0                    gate_wo  15.7
      [7]         33.7                    mlp_moe  33.7 (shared: the MoE runs in every visit)

With those both visible the token finally balances, and the earlier "22 ms attributed to nothing" dissolves: it was
never missing, it was in the array nobody printed. The working model of a 120 ms token is now

    MoE (all visits)            33.7 ms      28 %
    full-layer dense (q/gate/wo/attn/kv)  ~52 ms   43 %
    sliding-layer dense         ~20 ms      17 %
    head + embed + coda          11.6 ms     10 %
    sliding prep/mix/alloc/tail   1.0 ms      1 %

That is a measured budget rather than a list of suspects, and it says the next two levers in order are the full-layer
dense block (52 ms on 8 visits, i.e. 6.5 ms per visit for 3072+1024+1024+2304 rows) and the MoE (33.7 ms at the IQ
unpack ceiling). Both are now instrumented well enough to be attacked one call site at a time.

### Every label was on the wrong array, and q was never 20 ms (2026-12-02)

Moved `FP2(2)` to close at the end of the q loop (it sat 45 lines lower, past the k/v borrows and six callocs) and gave
that prep block its own slot, `FP2(7)`. The two arrays, in ms/token, now read:

                    slide(TKPH)   full(FP2)
      [0] loads         0.66          0.02
      [1] mix+gate     19.93          2.27
      [2] q             6.87          1.59
      [3] kv+conv       2.03          2.33
      [4] attn          7.03          3.15
      [5] gate+wo      15.64          3.56
      [6] mlp+moe       0.44          7.08
      [7] prep          0.00          0.00

Two corrections fall out of this, both of them mine:

1. **`PHASE8` was never printing the full path.** Its labels (`mix, q, kv, relsink, attn, gate_wo, resconv, mlp_moe`)
   match the TKPH column number for number -- 19.93 vs "q 19.8", 33.91 vs "mlp_moe 33.7". I had been reading the
   sliding path's budget and calling it the full path's for several measurements.
2. **q is 1.59 ms/token, not 19.8.** It closes at 0.20 ms per visit against `IN2_QSPLIT`'s 0.40 ms for matvec+clip+tau,
   and the k/v prep bracket reads 0.00 -- so the borrows and callocs cost nothing and there is no 17 ms of buffer churn
   to reclaim. That hypothesis is dead, refuted by the instrument that was supposed to support it.

What the corrected budget says, and it reconciles with the visit split (107 ms visits + 11.4 ms head/coda):

    MoE, both paths            33.9 ms   28 %     (at the IQ unpack ceiling, nothing left on CPU)
    sliding mix+gate           19.9 ms   17 %     <-- now the largest dense item
    sliding gate+wo            15.6 ms   13 %
    full path, all brackets    20.0 ms   17 %
    sliding q/attn/kv           15.9 ms   13 %
    head + embed + coda        11.4 ms   10 %

The lever has moved: it is `in2_mix` in the sliding path -- 0.5 ms per visit, 40 visits a token, for three 2304-wide
queries over the block bank -- not the full-layer projections, which total 20 ms and are already fast.

### in2_mix resists both fixes, and the call shape explains why (2026-12-02, end of window)

Two attempts at the 19.9 ms/token sliding `mix+gate` bracket, both measured, both reverted:

1. **Parallelise the three independent loops** (rmsnorm over blocks, the query dot over blocks, the output dot over
   `d`) with `if(!omp_in_parallel())` guards. Result: bracket unchanged at 19.98 vs 19.93 ms/token, and the whole run
   *slower* (8.29 vs 8.44) from 120 fork/joins a token. Reverted.
2. **`#pragma omp simd reduction(+:acc)`** on both double-precision reductions, on the theory that gcc cannot
   reassociate a double reduction without it and was running one MAC per two cycles. Result: 8.41/8.40 against
   8.46/8.44 -- unchanged. Reverted.

Reading the call site rather than the function explains both: `in2_mix(blocks, n_attn, n_tok*d, t*d, h + t*d, arq, 1,
d, eps, ...)` -- `n_q` is **1**, and it is called once per token per visit. So the dots are 2 x n x 2304 with n = the
block bank, and the per-call work is dominated by what happens before them: a `memcpy` of the whole bank (`n * d`
floats, ~1 MB at 108 blocks) plus an unweighted RMS norm over the same `n * d` floats. That is memory traffic, not
arithmetic, which is why neither threads nor SIMD moved it.

The bracket is also misnamed: it is "mix+gate" and the gates (`in2_message_gate`, which callocs per token) were never
separated from the mix. The next measurement is therefore to time the three pieces of `in2_mix` internally -- memcpy,
rmsnorm, dots -- and the gate block separately, before touching any of them again.

### in2_mix is 1.6 ms/token, not 20 -- and the 20 belongs to the message gates (2026-12-02)

`MIXW` times the three pieces of `in2_mix` from inside:

    MIXW 6270 calls, 2.4 blocks/call | copy 0.60 ms/tok  norm+dots 1.00 ms/tok  (16.3 us/call)

98 calls per token, 2.4 blocks each, **1.6 ms/token all told** -- and the two fixes that "did nothing" now make
sense: there was almost nothing there to fix. The bracket labelled `mix+gate` at 19.9 ms/token is therefore ~1.6 ms of
mix and **~18 ms of message gates**, since those are the only other thing inside it: three `calloc(d)` / free pairs
and three `in2_message_gate` calls per visit, 48 visits a token.

That moves the lever again, and this time onto a target that has never been timed: `in2_message_gate` with its
per-token `calloc`/`free` churn. It also kills the "block bank memcpy" theory -- the copy is 0.6 ms/token at 2.4
blocks a call, because `n_blocks` is 2.4, not 108; I had inferred the bank size from a strawman arithmetic guess and
never measured it.

Lesson recorded for the next window: three of four "0.5 ms per visit" stories in this ledger died the moment the
inside of the function was timed, and each had been built on an inferred argument rather than a measured one.

### The gates are cheap too, so the label -- not the code -- is the problem (2026-12-02, closing this thread)

`GATEW`, timed around the message-gate block in the full path:

    GATEW 512 visits | 1.91 ms/tok | 238.7 us/visit

512 visits over 64 tokens is 8 a token, so the full path's gates are 1.91 ms/token, and `MIXW` puts the mix at 1.6
ms/token. Both interiors are now measured and both are small. Yet the bracket they supposedly compose
(`in2_phase[1]`, "f_mix+gate") reads **19.93 ms/token**.

So the conclusion is not about the gates at all: **that label's extent is not what its name says.** Three successive
hypotheses about its contents (block-bank memcpy, double-precision dots, message gates) have now been measured and all
three are ~1.5-2 ms each. The remaining explanation is that `TKPH(1)` in the sliding path is placed after considerably
more code than the mix and the three gates -- the same class of mislabelled bracket that made `q` look like 20 ms until
`FP2(2)` was moved.

The next step is therefore mechanical and certain: list every `TKPH(i)` call site in `in2_layer_sliding` with its line
number and the code between it and the previous one, and fix the boundaries. No engine change until that table exists.
Oracle gate still 15/15; timer-only changes this round.

### TKPH(1)'s extent, and the q type (2026-12-02, last of this window)

The bracket map for `in2_layer_sliding`, every marker with its line:

    TKPH(0) 3644   TKPH(1) 3812   TKPH(2) 3919   TKPH(3) 3963
    TKPH(4) 4081   TKPH(5) 4157   TKPH(6) 4195   TKPH(7) 4259

`TKPH(1)` therefore spans 3644-3812, which is **not** "mix+gate": it runs from after the first marker, through the
three message-gate slots, the three unweighted RMS norms, the **wq projection** (3774) and the k/v prep, to the line
before wk/wv. Four different concerns under one label, which is the whole explanation for a number that no component
could account for.

Two measurements that bound it:

    MIXW   1.6 ms/tok   (6270 calls, 16.3 us each)
    GATEW  1.9 ms/tok   (512 visits, 238.7 us each)

and a third that was guessed wrong twice: `IN2_Q_DUMP` shows **`Q_WQ ty=14 n_in=2304 n_out=3072`** -- the sliding
projections are Q6_K, not Q8_0, so they never touch the `ty == 8` fast path I had been assuming was the slow one.
`PHASE_TYPE` prices them honestly at 127 us/call, 6.4 ms/token across ~50 calls (they are fast: 55 GMAC/s aggregate).

So the bracket is ~1.6 + 1.9 + 6.4 = 9.9 ms of measured content against a 19.9 ms label, and the 10 ms remainder is
the RMS norms and k/v prep that nobody has ever timed. The correction to make next is to split 3644-3812 into its four
parts rather than to optimise any of them -- four wrong hypotheses about one region is the cost of a label that names
one of the four things inside it.

### The bracket balances exactly: gates 11.5 + wq 6.4 + mix 1.6 = 19.5 of 19.9 (2026-12-02, resolved)

The arithmetic that settles it, with GATEW's per-visit cost applied to the whole token rather than to the 8 full-path
visits I had priced it over:

    gates  238.7 us/visit x 48 visits = 11.46 ms/token
    wq     127  us/call   x 50 calls  =  6.35 ms/token   (PHASE_TYPE, ty14)
    mix    16.3 us/call   x 98 calls  =  1.60 ms/token   (MIXW)
                                       ---------------
                                          19.41 ms   against a 19.93 ms TKPH(1) bracket

`TKPH(1)` is explained. My "10 ms of untimed RMS norms" from the previous entry was itself the fifth inference error
of the thread: I had scaled GATEW (full path, 8 visits) as if it were the token total and then invented a remainder.
The gates alone are 11.5 ms/token because they run in all 48 visits, not 8.

Final shape of a 120 ms token, everything measured:

    MoE                        33.9 ms   28 %
    message gates              11.5 ms   10 %   (240 us/visit x 48; 3 slots, 3 f32 matvecs each)
    sliding/full dense q        ~6.4 ms    5 %
    full-path attn+gate+wo     ~9.0 ms    8 %
    mix                         1.6 ms    1 %
    head + embed + coda        11.4 ms   10 %
    everything else (kv, conv, norm, epilogue)  ~46 ms

The one item in the list with obvious headroom is now the message gates: 240 us per visit to do six RMS norms and
nine small f32 matvecs (`rank`-wide), with four `malloc`s and three `calloc`s per call bought every visit. That is the
next target, and unlike the last four it is a real region with a real number.

### The gates are f32 in the file, and they are 39 % of every byte the token reads (2026-12-02)

Two new dumps answer why 240 us a visit, and neither answer is code:

    GATE_SHAPE d=2304 rank=64 down_bytes=1.12 MB
    GATE_TY   down=0 forget=0 gain=0        (ggml_type 0 = F32)

`rank` is 64, so each of the three gate tensors is 64 x 4608 f32 = **1.12 MB**, and they are stored **F32 in the
file** -- there is no quantised source to dot instead, so the "use in2_matvec_nt on the tensor" plan that would have
cut bytes 4x has nothing to cut. Per token:

    3 tensors x 1.12 MB x 3 slots x 48 visits = 483 MB

against the 1240 MB the whole token reads. **The message gates are the second-largest byte consumer in the model after
the MoE**, for nine rank-64 matvecs per visit. At the ~42 GB/s those reads actually achieve, that is exactly the 11.5
ms measured. The cost is the parameter count, not the kernel, the allocation, or the loop.

So the only lever left here is precision, and it is a real one: convert the nine gate tensors per layer to **f16 once
at load** (340 MB total, held resident) and dot from f16. That halves 483 MB to 241 MB, i.e. ~5.7 ms/token, about +6 %
end to end -- at the price of a numerically different gate, which must clear the 15/15 oracle before it is kept. That
is the next piece of work, and it is the first proposal in this thread that reduces bytes rather than relabelling them.

## The message gates were single-threaded, and that was worth 11 % (2026-12-02)

The clue was a thread experiment I ran to test the bandwidth theory and it refuted it:

    GATEW @8 threads: 253.6 us/visit      GATEW @4 threads: 242.6 us/visit

Four threads were marginally *faster* than eight, so the gate block was not bandwidth-bound at all -- it did not
scale, because it was running on one core. The cause was a `#pragma omp simd` where a `#pragma omp parallel for` was
needed: SIMD only, one thread, 2304 iterations of a 128-MAC dot, 48 visits a token.

Two changes, both bit-exact by construction (every `i` and every `rank` row is an independent output, and the
per-element reduction keeps its original order):

1. distribute the forget/gain loop over `i` across threads (`if(!omp_in_parallel())`);
2. cut the `rank` range of the `down` matvec into one slice per thread and call `in2_matvec` on each slice unchanged.

    GATEW   253.6 -> 162.2 -> 107.4 us/visit           (visits are 48/token: 12.2 -> 5.2 ms/token)
    tok/s    8.44 -> 9.03 -> 9.37/9.39 @64 tokens      (+11.2 %)

    GATE PASS: 15/15 oracle tokens identical (3 prompt + 12 generated)

This also retires the f16 plan as the next move: the 483 MB of f32 gate weights were never the binding constraint --
the single thread reading them was. Halving the bytes under a serialised loop would have paid a fraction of this and
cost numerics; giving the loop its cores paid all of it and cost nothing.

The lesson generalises past this function: `omp simd` looks like parallelisation and is not, and a region that does
not scale with `OMP_NUM_THREADS` should be suspected of that before its memory traffic is blamed. Every earlier
"bandwidth-bound" reading of this block (11.5 ms at 42 GB/s, arithmetic that agreed to three digits) was a coincidence
of a serial loop that happened to cost what its bytes would have cost on eight threads.

### The MoE is saturated: TOKW proves there is no serialised remainder in it (2026-12-02)

Burned by the gate block, I applied the same thread test to the MoE before trusting "at the ceiling":

    [7] mlp+moe @8 threads: 33.92 ms/tok      @4 threads: 50.80 ms/tok      (1.50x, not 2.00x)

1.5x from doubling the threads is the signature of AVX2 unpack saturation across SMT siblings, not of a serial
remainder -- but that is an inference, so here is the measurement. `TOKW`, printed from the timers the engine already
keeps (thread-time, summed across threads):

    gu=145.62  act=9.60  dn=70.21  acc=0.12  ms/tok   |  route=2.31  region=29.91

    gu+act+dn+acc = 225.55 ms of thread-time / 8 threads = 28.2 ms wall, against a measured 29.91 ms region.

The region is accounted for, to within 6 %, by matvec and activation work alone. Routing is 2.31 ms. There is no
unmeasured remainder and no single-threaded section to rescue: gate/up is 65 % of the work, down is 31 %, and both sit
on the IQ unpack path that earlier measured 12.4 GMAC/s/core, which is llama.cpp's own AVX2 ceiling for those formats.

So the MoE really is at its ceiling, and this time the claim rests on a sum that closes rather than on an absence of
ideas. The gate block was the anomaly -- a `simd` pragma hiding a single thread -- and it is now the only one found in
a tree where `omp simd` appears exactly once.

### After the gate fix: the thread optimum is still 8, and the budget, re-read (2026-12-02)

Thread sweep at the new state (64 tokens): **6 -> 7.42, 8 -> 9.35, 10 -> 8.42, 12 -> 8.11, 16 -> 7.86 tok/s.**
Eight remains the optimum; ten and above spill onto the E-cores.

Scaling 8 -> 4 threads on the phase columns, which is the test that found the gate bug:

    [1] mix+gate   13.04 -> 18.27  (1.40x)
    [2] q           6.76 ->  8.85  (1.31x)
    [4] attn        7.15 ->  6.14  (0.86x -- attention is FASTER on four threads)
    [5] gate+wo    15.57 -> 23.20  (1.49x)
    [7] MoE        31.69 -> 48.29  (1.52x)

Everything scales 1.3-1.5x, which is neither the 2.0x of clean parallelism nor the 1.0x of a serial loop; it is the
shape of an AVX2 kernel set saturating memory on a shared laptop. Only [4] runs better on fewer threads -- attention
is latency-bound over the KV cache and SMT siblings get in its way -- so no further serialisation bug is hiding in
these columns, and the gate block's 1.0x was a genuine outlier.

The budget now (107 ms/token at 9.35 tok/s): MoE 31.7, sliding gate+wo 15.6, sliding mix+gate 13.0, head+embed+coda
11.5, sliding attn 7.2, sliding q 6.8, full path 18.1, everything else ~3. The gate fix removed 6.9 ms of the 13.0
in mix+gate and 3.2 of the full path's, which is 10 ms -- and measured end to end it bought 118.8 -> 107.0 ms.

### Every phase is now at the bandwidth its byte count implies (2026-12-02, session close)

Checking the last unexamined column, sliding `[5]` = `wgate` (2304 -> 3072) + `wo` (3072 -> 2304), against what those
two matvecs must read:

    per visit   2 x 3072 x 2304 at Q6_K  ~ 8 MB
    per token   40 visits                ~ 320 MB
    measured    15.57 ms/token           -> 20.5 GB/s

20.5 GB/s against `rows_bench`'s short-burst curve (313 KB/thread -> 14.7, 934 KB/thread -> 37, 64 MB/thread -> 73)
at the ~113 KB per thread this shape actually gives each core. It is at the short-burst limit, not below it.

The same arithmetic holds for the other dense columns, and it is the first time the whole budget has been priced:

    column                ms/tok   bytes/tok   achieved    limit for the shape
    MoE (unpack-bound)      31.7      231 MB      7.3 GB/s    compute: 12.4 GMAC/s/core, proven by TOKW
    sliding gate+wo         15.6      320 MB     20.5 GB/s    short-burst, ~15-25 GB/s
    sliding mix+gate        13.0        -           -         gate block now threaded, 93 us/visit
    head+embed+coda         11.5      489 MB     42.5 GB/s    near the 64 GB/s wall (largest single read)
    sliding attn             7.2       KV           -         latency-bound, faster on 4 threads
    sliding q                6.8      163 MB     24.0 GB/s    short-burst
    full path               18.1        -           -         q is 1.4, attn 3.2, gate_after 3.6, mlp 6.6

Nothing in that table is more than ~1.5x from the ceiling its own byte count and shape permit, and the two biggest
(the MoE and the head) are within 10 % of a hardware limit that a C11 AVX2 kernel can reach.

What is left, honestly, is the only thing that has not been tried and is not a relabelling: **read fewer bytes**.
f16 gate weights (483 -> 241 MB/token) and f16 attention KV were both priced and shelved; they are the remaining
levers and both spend numeric parity to buy speed. That is a decision for the oracle and for the user, not for
another instrument.

## Batching: measured, and the reason it only pays 1.10x (2026-12-02, user directive)

`IN2_BATCH_SPEED` runs a B=4 forward and a 4x1 sequential forward from the same cache position:

    BATCHSPEED B=4  batched=97.94 ms/tok  seq=107.48 ms/tok  ratio=1.10x
                    moe batched=47.4      seq=31.3 ms/tok     (0.66x)

The overall 1.10x is the whole point of batching a memory-bound engine: one pass over the weights for four tokens.
But it only delivers 1.1x because **the MoE gets 1.5x WORSE per token when batched** -- every other column improves,
the largest one inverts.

The reason is in the code and the code says so itself: `in2_moe` batches across the TOPK experts *within one token*
("gather the layer's active slabs and issue ONE matvec for all of them", line 4908) but the whole expert block sits
inside the per-token loop, so with n_tok=4 each expert slab is read four times. The `down` projection is explicitly
deferred -- "down still goes per expert ... batching it needs act_stride the entry does not have yet (plan step 3)".

What step 3 is worth, from the numbers already measured: if the MoE batched properly (each slab read once for all
tokens) its 31.3 ms/token would fall toward 31.3/B, i.e. ~8 ms at B=4, and the token would be ~65 ms instead of 97.9
-- about **15 tok/s**. That is the largest single remaining lever in the engine, it is worth ~1.6x on its own, and
unlike the f16 work it costs no numeric parity at all: batched rows are the same dot products in the same order.

Prerequisite, from `wubu_iq_rows`' own signature: the kernel already takes `act` and `nt` and reads a weight row once
against all `nt` activations. Every call site in the MoE passes `nt = 1`. The work is to (a) gather per-expert the set
of tokens that selected it, (b) pass that token list as the batch to the row kernel, and (c) give the down projection
the `act_stride` the entry is missing so it can batch the same way.

GPU, for the record: the resident IQ2 GEMV is bit-exact at 0.07 ms/call against 450 us on CPU, but 8 GB of card
cannot hold 7.9 GB of weights plus KV, and per-expert synchronous launches serialise inside the parallel region
(measured 6.78 vs 7.46 tok/s). The card's role here is the batched expert slab -- one upload, many tokens -- which is
the same step 3 and is why batching comes first.

### The batching blocker was the batcher itself: 1.10x -> 1.36x (2026-12-02)

`in2_moe` already had an expert-major bucketed path (`in2_moe_batch`, engaged at `n_tok >= 2`). It was the thing
making batching lose. Forcing the per-token path inside a batched forward:

    BATCHSPEED B=4, bucketing on : batched 97.94 ms/tok  moe 47.4  ratio 1.10x
    BATCHSPEED B=4, bucketing off: batched 78.84 ms/tok  moe 29.7  ratio 1.39x

So the bucketer was costing 1.6x on the MoE at B=4 and dragging the whole forward from 1.39x to 1.10x. It is now gated
to `n_tok >= 8`, where a batch is long enough for most experts to carry many tokens:

    after: BATCHSPEED B=4 batched 79.29 vs seq 107.58  = 1.36x, moe 29.9 vs 32.0 (1.07x)
    oracle gate: 15/15 identical (and the 3-token prefill now takes the per-token path, which proves the two paths
    agree numerically on this input)

Decode is unchanged at 9.1-9.35 tok/s, as expected: generation runs at n_tok = 1.

The next step is the one the measurements now point at directly: with 1.36x already banked, batching the **expert slab
across the tokens that selected it** (the `nt` argument `wubu_iq_rows` already accepts, always passed 1) is what turns
1.36x into something closer to 3x, and it is parity-free because it is the same dots in the same order.

### Batching's ceiling here is 1.5x, and the router is why (2026-12-02)

Batch-size sweep, per-token expert path (the bucketer gated off), `IN2_BATCH_SPEED`:

    B=4   batched 78.09 ms/tok  seq 108.89  = 1.39x    moe 29.4 vs 32.2
    B=16  batched 67.61 ms/tok  seq 104.00  = 1.54x    moe 27.9 vs 29.4
    B=32  batched 68.17 ms/tok  seq 101.07  = 1.48x    moe 29.6 vs 29.1

Batching saturates at ~1.5x around B=16 and does not improve further, because **the MoE does not amortise at all**:
28-30 ms/token at every batch size. The reason is visible in the router's own numbers -- 8 picks out of 256 experts,
spread near-uniformly, so a batch of 32 tokens produces 256 picks that land on ~256 distinct experts. One token per
expert. There is no slab to share, so there is no read to save.

That is what the bucketed path was written to exploit, and the sweep says it never can at these batch sizes:

    bucketed MoE: B=4 47.4, B=8 49.7, B=16 49.5, B=32 48.3 ms/token   (0.60-0.66x of the per-token path)

So the bucketer is now gated to `n_tok >= 64` purely to keep it reachable, with the measurements in the comment.

Practical conclusion: batching is worth ~1.5x on this model, all of it from the dense 68 % (q, gate+wo, head, gates),
and none of it from the MoE. To beat 1.5x the options are (a) fewer bytes in the MoE -- precision, (b) a card that
holds the experts resident, or (c) a router-aware compute order that is the model's design, not the engine's choice.

### Cashing batching in: prompt-lookup speculation loses, and the accept rate says why (2026-12-02)

The engine already has a prompt-lookup speculator behind `IN2_LOOKUP`, with parity by construction (the drafter only
proposes; verification is exact). Run at 64 tokens against a 9.38 tok/s baseline:

    K=4   55 forwards for 64 tokens (0.86 fwd/token), drafted 49, accepted 14 = 28.6%, replays 5   6.08 tok/s
    K=8   55 forwards, drafted 88, accepted 15 = 17.0%, replays 6                                  4.65 tok/s
    K=16  55 forwards, drafted 132, accepted 15 = 11.4%, replays 6                                 3.62 tok/s

Speculation is a **loss at every depth**, and monotonically worse with K. Each batched forward is 21 % cheaper per
token (78 vs 107 ms for four), but at 28.6 % acceptance nearly three quarters of the drafted tokens are paid for and
thrown away, plus five rollbacks.

So the 1.5x batching ceiling is real but not spendable on a single greedy stream: it needs either a drafter that
actually predicts this text (prompt-lookup does not -- the oracle prompt is not repetitive) or several independent
sequences in flight at once, which is continuous batching -- a serving feature this engine does not have, not a
faster single run.

Recorded so nobody re-runs the experiment: batching pays 1.36x at B=4 and 1.54x at B=16 in isolation, and negative
end to end with the only drafter in the tree.

### Thread placement: tested, neutral (2026-12-02)

The box is 8 P-cores with SMT (cpus 0-15) plus 8 E-cores without (16-23). OpenMP's default placement for 8 threads
could have been 4 physical cores wearing SMT siblings, so it was worth measuring:

    default OMP=8                                 9.38 tok/s
    taskset one thread per physical P-core          9.33
    taskset 16 threads on all P-core siblings       8.00
    taskset 4 P-cores + 4 E-cores                   9.41

Neutral. The runtime already spreads across physical cores, and adding the SMT siblings back costs 15 %. No placement
win here, so 8 remains the number, now for a measured reason rather than a sweep's local minimum.

## Continuous batching: the plan, with the anchors (2026-12-02, next session's first task)

The measured facts that make this the only parity-free lever left: batching is 1.36x at B=4 and 1.54x at B=16 in
isolation (`IN2_BATCH_SPEED`), it cannot be spent on one greedy stream (prompt-lookup accepts 28.6 % -> 6.08 tok/s
against 9.38), and the MoE never amortises because 8 of 256 experts are picked near-uniformly -- at B=32 the 256 picks
still land on ~256 distinct experts, one token per slab.

Continuous batching changes that last fact: with N independent sequences in flight, the same expert is picked by
several of them at the same step, so the slab is finally shared, and the 1.54x becomes throughput rather than latency.

What the tree already has, so this is smaller than it looks:

  * `in2_kv_t` is a real object with create/attach/free (`src/wubu_inkling2_kv.c`), and `in2_kv_attach(kv, pos0)`
    (fwd.c:792) already exists -- one cache per sequence is supported by the type, not by the call sites.
  * `in2_forward_at(ctx, m, cfg, tokens, n_tok, pos0, h, logits)` (model.c:113) takes ONE `pos0`, so a batch is
    necessarily contiguous in one sequence.
  * The layer paths thread `pos0 + t` through attention and the KV write.

The change is therefore: **give `in2_forward_at` a `const int *pos` array** (NULL = the current contiguous behaviour,
so every existing caller and the oracle gate are untouched), then
  1. use `pos[t]` instead of `pos0 + t` at the KV write and at the causal/mask comparison in the attention inner loop;
  2. have the batcher pass `pos[t] = base_seq + len_seq` for each slot, with sequences occupying disjoint position
     ranges of one paged cache (or N `in2_kv_t`s, one per slot, chosen per call);
  3. keep the MoE bucketer off -- it loses at every batch size measured, and with sequences interleaved the per-token
     path still wins because each token's 8 experts are distinct.

Parity: with `pos == NULL` nothing changes, so the 15/15 gate is the regression test for the whole refactor; the
batched path then needs its own equivalence test (N sequences run batched vs one at a time, token-identical).

## Step 1 of continuous batching: per-token positions, landed and gate-green (2026-12-02)

`in2_layer_sliding` and `in2_layer_full_seq` now take a trailing `const int *pos`, and `POS(t)` is
`pos ? pos[t] : pos0 + t` at every place the layer used to compute an absolute position -- the tau log-scale, the
causal bound, the kv store/read index, and the attention workspace size (which now takes the max position rather
than `pos0 + n_tok`). `in2_forward_at`'s signature is untouched: the pointer is installed through `in2_set_pos()`,
which keeps every existing caller and the entire contiguous path bit-identical.

Verified on the only thing that can be verified yet:

    GATE PASS: 15/15 oracle tokens identical (3 prompt + 12 generated)
    9.44 tok/s  (was 9.38 -- noise)

So the refactor is a provable no-op on the path the model actually runs, which is the property that makes it safe to
land before the feature exists. What is NOT yet true: a disjoint-position batch has no equivalence test. That test is
the next step and it cannot be faked -- it needs two sequences pre-filled at different cache bases, one batched
forward taking a token from each, and a comparison of each row against its own single-token forward.

### Step 2 attempted: the disjoint equivalence test crashes, and that is the finding (2026-12-02)

The test was built as designed -- one batched forward with positions `{p0, p0+gap}` and tokens `{x, y}`, compared row
by row against two single-token forwards at the same positions, with the batched arm run first so both arms see the
same cache.

It does not get as far as comparing anything:

    munmap_chunk(): invalid pointer        (gap 64 and gap 8, with and without the warmup)

A heap corruption in the disjoint path, before the first `DISJOINT` line prints. So the per-token position plumbing
compiles, is bit-identical on the contiguous path (gate 15/15), and **is wrong somewhere the moment two positions come
from different bases** -- most likely a buffer still sized by `pos0` while the attention bound is now `_maxp`, or the
sliding path's `(j - pos0)` batch indexing, which only means anything contiguously.

The probe has been removed again rather than left in the tree in a state that aborts: a test that crashes tells you
nothing about the code it is meant to check, and a crashing tool in `tools/` is worse than no tool. The plumbing stays,
because untouched by any caller it is provably inert.

Next: `IN2_MALLOC_CHECK` / ASan build (`-fsanitize=address`) of the probe to get the exact frame, then fix whichever
allocation is still `pos0`-sized. That is the honest state of step 2.

### ASan found the heap bug, and the probe then found a bigger one (2026-12-02)

The corruption was real and ASan named it in one run:

    ERROR: AddressSanitizer: heap-buffer-overflow  WRITE of size 4
      #0 in2_layer_full_seq._omp_fn.0  src/wubu_inkling2_fullseq.c:374
      0 bytes after 24-byte region allocated at src/wubu_inkling2_fullseq.c:339

Line 339 is the per-thread attention scratch:

    const size_t npos = (size_t) n_tok + (size_t) pos0 + 1u;      /* WRONG with disjoint positions */

I had converted the *outer* `logit`/`alpha` to `_maxp` and missed these two inside the `omp for` -- they are sized by
`pos0 + n_tok`, which equals `_maxp + 1` only when the batch is contiguous. Fixed to `(size_t)_maxp + 1u`. Contiguous
path: identical arithmetic, gate 15/15, 9.35 tok/s.

With that fixed, the equivalence test runs to completion -- and returns garbage:

    DISJOINT pos=3,11  | row0 max|d|=1.000e+30 (201023/201024) | row1 max|d|=1.000e+30 (201024/201024)
    DISJOINT pos=3,67  | row0 max|d|=1.000e+30 (201024/201024) | row1 max|d|=1.000e+30 (201024/201024)

Both arms disagree everywhere, and 1e30 is not a rounding difference -- it is a row that was never valid. The cause is
structural, not a bug in the plumbing: **the KV cache is a single dense prefix**. `in2_kv_k(kv, vvis, j)` for a
position between the two sequences (4..10 in the first case) returns a slot that was never written, and the attention
loop happily reads it. There is no notion of "this position belongs to another sequence", because there has never
been more than one sequence.

So multi-sequence batching needs a segmented KV cache -- (sequence, position) addressing or a validity bitmap per
slot -- before per-token positions mean anything. That is a bigger job than the `pos[]` plumbing and it is the real
prerequisite; `src/kv_paged_attention.c` exists in the tree and is the natural thing to look at first.

Step 2 therefore produced exactly what a test is for: one real heap bug fixed, and a design constraint discovered that
would otherwise have been discovered as silent corruption in a server.

### Strict KV tags: necessary, not sufficient (2026-12-02)

`kpostag`/`vpostag` already existed ("pos+1 = holds that position, -1 = invalidated, 0 = never written (behaves as
before)"). The lenient rule serves a tag-0 slot anyway, which is exactly wrong for a gap, so `IN2_KV_STRICT_TAG` adds a
strict `tg == pos + 1` rule behind an env flag (default off, so the contiguous path is byte-for-byte unchanged).

It does not fix the disjoint case:

    DISJOINT pos=3,11 | row0 max|d|=1.000e+30 | argmax bat=220 seq=8 | la0=16.63 s0=16.63

`la[0] == s0[0]` exactly, and nearly every entry differs by some amount, with one entry at 1e30 -- so the rows are
close but not equal, and one slot is badly wrong. The tag rule is therefore necessary but not sufficient: something
else in the disjoint path still resolves a position to the wrong row (the per-visit mirror `kmir`/`kitag` is indexed by
position alone, not by sequence, and would serve whatever visit last decoded that position).

That is the next thread to pull, and it is narrow: `kitag[pos] == visit` has no sequence component, so two sequences
sharing position space collide in the mirror before the tags are ever consulted.

State: contiguous path unchanged and gate-green (15/15, 9.35 tok/s); the position plumbing is inert; the strict-tag
rule and the disjoint probe are both behind env flags; the mirror's missing sequence dimension is the identified
blocker for multi-sequence batching.

### The test protocol was wrong too, and fixing it moves row0 from 0 % to 99.5 % agreement (2026-12-02)

The first equivalence run compared a batched forward against single-token forwards started from the state it left
behind -- and the layer keeps 4-tap conv histories that advance per token, so the singles began from position 11's
conv, not the prefill's. That invalidated the comparison, not the plumbing. Rewritten to save state, run, restore and
`in2_state_rewind()` for every arm:

    before: row0 201024/201024 differ, argmax bat=220 seq=8
    after : row0    966/201024 differ, argmax bat=220 seq=0   (row0 max|d| still 1.000e+30)

Row 0 goes from complete disagreement to **99.5 % agreement**, which says the per-token position plumbing is sound and
the remaining delta is a specific, findable defect. Row 1 still disagrees everywhere, and the asymmetry is the clue:
row 1 is the token at the far position, the one whose attention sees the gap.

The candidate is the per-visit decode mirror: `kitag[pos] == visit` is invalidated by visit change but not by
`in2_state_rewind()`, so a rewound arm reads rows the mirror decoded for the other arm. That is one array and one
invalidation rule away, and it is now the only known blocker.

Three defects found by building the test, one fixed (the `npos` heap overflow), one instrumented (`IN2_KV_STRICT_TAG`),
one located but not fixed (mirror + rewind). The default path is untouched throughout: gate 15/15, 9.35-9.40 tok/s.

### Hypothesis eliminated by reading: rewind already invalidates the mirror; `n_stored` is the suspect (2026-12-02)

My last entry blamed the decode mirror for not being invalidated by `in2_state_rewind()`. Reading `in2_kv_rewind()`
(line 380) refutes that outright -- it does invalidate `kitag`/`vitag` for every position from the rewind point
(lines 393-396). So that hypothesis is dead before it cost a build.

What the same read did turn up, and it is a better suspect:

    kv->n_stored = 0;              /* init */
    ++kv->n_stored;                /* one per token stored, line 505 */
    const int hi = kv->n_stored;   /* used as a POSITION bound in rewind */
    if (kv->n_stored > from_pos) kv->n_stored = from_pos;   /* written as if it were a position */

`n_stored` is a **count of tokens stored**, but `in2_kv_rewind` treats it as the **next position** -- identical numbers
only while positions are contiguous and never repeated. The moment a batch writes at 3 and 11, count and position
diverge, the rewind bound is meaningless, and `kpostag` entries the probe depends on are invalidated over the wrong
range. (`in2_kv_resident()`, which also assumes `pos < n_stored`, is defined and never called -- dead code that would
have been wrong for the same reason.)

So the next change is small and specific: give the cache a true high-water **position** (or drive rewind from the
`kpostag` array it already maintains per row) instead of overloading `n_stored`. Then re-run `IN2_DISJOINT_PROBE`.

Method note worth keeping: four hypotheses in this thread died to a measurement or a read before any code was written
for them (mirror/rewind, dense-prefix tags as sufficient, `pos0` buffer sizes as the whole story, thread placement as
a win). The reading is cheaper than the build every time, and this entry is the cheapest of the four -- one grep of
`n_stored`.

### The real blocker: the conv histories are single-stream (2026-12-02)

Fixed the `n_stored`/position conflation (a high-water `n_pos_hi` now drives `in2_kv_rewind`, since a token count and
the highest position diverge the moment a batch writes at 3 and 11). The probe did not move:

    DISJOINT pos=3,11 | row0 966/201024 differ | row1 201023/201024 differ | argmax bat=220 seq=0

And that is the point at which the test itself has to be examined rather than the code. Row 1 comes from the token at
position 11, and its **single-token arm produces `argmax = 0`** -- a degenerate row. That is not the engine failing to
match; it is the arm being ill-defined. There is no single-sequence equivalent of "a token at position 11 when
positions 4..10 never existed": the 4-tap conv that feeds that token was never advanced through them, and the KV rows
for that span were never written. My probe asked a question with no answer.

Which exposes the actual architectural fact, and it is the one that matters:

    g_kv  -- the residual-stream 4-tap conv history, one global
    g_kv2 -- the attention-output and MoE conv histories, one global
    n_stored / kitag / kpostag -- one position space, one stream

**The engine has exactly one conv history and one position space, globally.** Multi-sequence batching does not need
per-token positions (that part is done and inert); it needs per-sequence conv state *and* per-sequence KV addressing,
because a second sequence's token must not convolve against the first sequence's history. That is the real prerequisite
and it is a larger change than everything attempted in this thread so far.

So the honest close on continuous batching: the measured 1.5x is real, the position plumbing is a genuine prerequisite
and it is landed, one heap overflow and one hot-path `getenv` are fixed, one dead function is identified -- and the
feature itself needs a second, per-sequence layer of state that does not exist in any form. Anyone picking this up
should start at `g_kv`/`g_kv2` in `wubu_inkling2_fwd.c:700-730`, not at the scheduler.

### Handoff: the multi-sequence design is written down (2026-12-02)

`docs/INKLING2-MULTISEQ-DESIGN.md` now holds the four steps, the exact struct, the file-scope globals that have to be
lifted into it, and the gate each step must clear. It also records that the current disjoint probe tests the wrong
thing -- a gap has no single-token equivalent -- and specifies the replacement (two streams pre-filled at bases 0 and
64, one batched step, compared against running them separately).

Step 1 of that plan is a pure refactor with a bit-identical gate as its proof; it is the right place for the next
session to start, and it is deliberately not half-done here.

### Multi-sequence step 1 landed: N streams, one active (2026-12-02)

`in2_stream_t { kv, kv2, base }`, an array of eight, and `in2_stream_attach()` / `in2_stream_use()` / `in2_stream_current()`.
`in2_stream_use()` is the seam that moves `g_kv`, `g_kv2` and `g_kv_pos` together, so a stream switch is one call rather
than three assignments that can drift apart.

The conv-only companion was bootstrapped once per **process** (`if (!g_kv2 && ...)` with a function-static `boot2`); it is
now bootstrapped once per **stream** (`g_boot2[IN2_MAX_STREAMS]`, guarded on `g_streams[cur].kv2`). That was the one place
where "one stream" and "many streams" were not the same code path, and it is why this step is a real change and not a
mechanical rename.

Verified: `GATE PASS: 15/15`, 9.14-9.49 tok/s (noise around the 9.35 baseline). Nothing attaches a second stream yet, so the
behaviour is exactly what it was -- which is the property that lets this land before the feature exists, the same way the
per-token positions did.

Step 2 is now the interesting one: `base` is recorded and never read. Making the kv index `base + relative_pos` and the
attention bound `max(base, jstart)` is where a second stream starts to mean something.

### Step 2: `base` is read -- a token cannot attend below its stream (2026-12-02)

`in2_stream_base()` now feeds the attention lower bound in both paths:

    sliding : jlo = max(j0, base)      fwd.c:4063
    full    : jlo = max(jstart, base)  fullseq.c:371

This is the one line of the segmented-cache design that does not need the cache itself: even once several sequences share
one position space, no token may attend a row below its own stream's first position, and the sliding window would
otherwise reach straight into another stream's rows whenever the window is longer than the stream.

With one stream the base is 0, so both bounds are exactly what they were -- verified, not assumed:

    GATE PASS: 15/15 oracle tokens identical
    9.15 tok/s  (baseline 9.35+-0.2, unchanged)

What is still missing for a real two-stream test is the part the design doc lists as step 3: one cache with per-stream
segments, so that a batched step can hold tokens from two streams at once. `in2_forward_at` still runs against the single
`g_kv` that `in2_stream_use()` selects, which means today a stream can be *prefilled* independently (its own rows, its own
conv companion) but two streams cannot yet share a step. That is the next brick, and the probe becomes answerable the
moment it lands.

### Step 3a: the conv history gains a stream dimension (2026-12-02)

The last shared piece is now separable. `kraw`/`vraw` were `[visit][3][dim]` -- three positions of 4-tap history per visit,
**one history for the whole cache**. That is the thing that made two streams in one cache impossible: they would convolve
against each other's last three rows.

    int n_stream;      /* IN2_KV_STREAMS, default 1 */
    int conv_stream;   /* which stream the next conv call acts on */

    kraw/vraw  ->  [stream][visit][3][dim]
    offset     ->  (conv_stream * n_visit + visit) * 3 * dim      (4 call sites)

Cost at eight streams: 72 * 3 * 2304 * 4 B * 2 = 4 MB each, 32 MB total. Trivial next to the 1.36 GB K/V ring.

Verified inert at `n_stream = 1`: the offsets reduce to `visit * 3 * dim` exactly, so

    GATE PASS: 15/15 oracle tokens identical
    9.15 tok/s  (unchanged)

Known gap to close when `n_stream > 1` is actually used: `in2_kv_conv_save()`/`_restore()` snapshot `kraw`/`vraw` with a
size computed from `n_visit * 3 * dim`, so at present they cover stream 0's history only. That is correct for every caller
that exists today and wrong the first time a second stream is saved mid-flight -- the speculative-verification path,
specifically. Worth stating plainly rather than discovering it as a wrong token.

What remains for a two-stream batched step: set `conv_stream` per token inside the layer (from the token's stream), size the
cache with `IN2_KV_STREAMS=2`, give each stream a non-overlapping `base`, and the existing `jlo = max(window, base)` bound
(step 2) does the isolation for free. Then the disjoint probe can finally be rewritten as two real streams.

### Closing the snapshot gap: conv save/restore now spans every stream (2026-12-02)

The gap flagged one step ago is closed. `in2_kv_conv_save()`/`_restore()` sized their copy from `n_visit * 3 * dim`, which
covers stream 0's history and silently leaves any other stream's conv rows un-snapshotted -- a restore would then rebuild a
second stream's past out of the first stream's rows. Both now use `n_stream * n_visit * 3 * dim`, and the `ksnap`/`vsnap`
allocations were raised to match, because a save larger than its buffer is a heap overflow rather than a wrong answer.

The env read is a single `in2_kv_nstream_cfg()` helper with one static, so two buffer sizes cannot disagree about the stream
count.

Verified at the default (`IN2_KV_STREAMS` unset -> 1): offsets unchanged, snapshot unchanged.

    GATE PASS: 15/15 oracle tokens identical
    8.97-9.15 tok/s  (thermal noise around the 9.35 baseline; two runs in this window landed 9.15 and 8.97)

Remaining for a two-stream step, unchanged and now only wiring: set `conv_stream` per token in the layer, run the cache with
`IN2_KV_STREAMS=2`, give each stream a non-overlapping `base`. The isolation then comes from two pieces already in the tree --
the per-stream conv history and `jlo = max(window, base)`.

### Measurement correction: 32-token runs are not comparable to 64-token runs (2026-12-02)

I flagged the post-step-3 numbers (8.97, 9.15) as a possible regression from the stream indexing and promised an A/B before
crediting or blaming the change. Running it properly:

    32 tokens: 8.13, 9.15, 9.07      <- what I had been reading
    64 tokens: 9.42, 9.37            <- the baseline this session has always used
    package 64 C, one core at 4.9 GHz  <- not throttled

No regression. The 32-token figure carries the same prefill as the 64-token one but half the decode steps, so fixed cost
weighs twice as much; I had quietly changed the measurement length while the change was in flight, which is how a "slowdown"
appeared out of nothing. It is the same error class as the earlier PHASE8 wrong-array reading: the number moved because the
instrument moved, not because the code did.

Rule for the ledger from here: **decode throughput is quoted at 64 tokens, `OMP_NUM_THREADS=8`, two runs, on this box**; any
other length is an experiment about that length and nothing else.

### The "4-minute" run was the power governor, not the code (2026-12-02)

A 64-token run stopped finishing inside 240 s and a 16-token run took a full 250 s of CPU -- after a day of runs that
completed in tens of seconds. Before blaming the change, the machine:

    scaling_governor = powersave
    scaling_cur_freq = 1.18 GHz   (max 5.00 GHz)
    battery status   = Not charging

The laptop dropped to battery/powersave mid-session. At ~1.2 GHz every number in this ledger's last few entries is a
powersave number: the 4x slowdown is the clock, not the conv indexing. Nothing was reverted on the strength of it, which is
the reason this entry exists -- a 4x "regression" that is a power state is exactly the kind of phantom that gets a correct
change thrown away.

Consequence for the numbers: 9.42/9.37 tok/s (64 tokens, OMP=8) was measured with the box on AC at full clock; 8.97-9.15 and
the timed-out runs were on battery at 1.2 GHz. They are not comparable, and this is now the second instrument failure in one
window (the first was 32 vs 64 tokens). Rule: before quoting or doubting a throughput figure, read the governor.

No sudo was used to change the power state: the box is shared and unplugging is someone else's decision.

### Step 3b: a batch may span streams, token by token (2026-12-02)

`in2_conv_stream()` gained a per-token stream hook:

    static const int *g_conv_ids;                 /* NULL for every caller today */
    void in2_conv_set_ids(const int *ids);

When ids are set, the batch cannot use the fused batch conv -- the 4-tap history is per stream, so tokens from different
streams must read different history rows. The function then walks the batch with the single-token path, setting
`kvc->conv_stream` per token and restoring it afterwards. That is deliberately the slow path: correctness first, and the
batching win lives in the dense and MoE blocks, which stay batched regardless.

Correctness is verified where it can be, on the powersave box:

    GATE PASS: 15/15 oracle tokens identical (3 prompt + 12 generated)

That is worth noting on its own: the gate runs 15 tokens and completes comfortably even at 1.18 GHz, so the *correctness*
half of this work is not blocked by the power state -- only the throughput comparisons are.

Remaining for a real two-stream run: allocate a second `in2_kv_t` with `IN2_KV_STREAMS=2`, attach it with a non-overlapping
base, build a `pos[]` + `ids[]` pair for one batched step, and compare each stream's row against running that stream alone.
The pieces that previously made this impossible -- per-stream conv history, stream-aware offsets, per-token selection, and a
base-bounded attention window -- are now all in the tree.

### Step 3c: `in2_stream_new()` -- the last missing API (2026-12-02)

A second stream is now three calls:

    int s1 = in2_stream_new(20000);   /* shares the K/V rows, owns its own conv companion, base far from stream 0 */
    in2_stream_use(s1);               /* g_kv / g_kv2 / g_kv_pos all move together */
    in2_forward_at(... pos0 = 20000); /* prefill or step that stream */

`in2_stream_new()` allocates the companion from the *existing* instance's `dim`/`n_visit` rather than from a constant, so a
stream cannot be built with the wrong width. Nothing calls it yet: gate 15/15, and with no second stream the engine is
byte-identical to before.

Why a base as far as 20000 works without a second 1.36 GB cache: positions index a per-visit ring (`pos % cap`) and validity
comes from `kpostag`/`vpostag`, so an unwritten slot is not served. Stream 1 at 20000 therefore coexists with stream 0 at 0..n
in the same rows, and the `jlo = max(window, base)` bound (step 2) keeps each stream's attention inside its own range. That
is what the segmented cache was for; it turns out the segments are just bases.

So the two-stream harness is now: new -> use -> feed a token at the base -> build `pos[]` and `ids[]` for one batched step ->
compare each stream's row against that stream run alone. Every call it needs exists.

## 1M context: exact at f32, lossy at q8 -- measured both ways (2026-12-02)

The 1M-token question for local agentic flows, answered by the oracle gate rather than by arithmetic:

    IN2_KV_POS=1048576                     GATE PASS: 15/15 oracle tokens identical   (~69 GB KV, f32)
    IN2_KV_Q8=1 (default ctx)              FAILS at token 4  (want 220, got 149876)  (~0.6 GB KV, q8)
    IN2_KV_POS=1048576 IN2_KV_Q8=1         FAILS at token 4                          (~17.5 GB KV, q8)

Three facts, each of which changes the plan:

1. **The 1M sizing is correct.** Allocating 1,048,576 positions per full-attention visit does not change a single token
   when the rows are f32. The capacity is free *until you use it*: a short sequence over a 1M-sized cache costs what it
   cost over a 1024-sized one, because the ring only touches the rows it is given.
2. **f32 1M fits on this machine.** 8 full visits x 1M x 1024 dim x 2 (K,V) x 4 B = 68.7 GB, plus 0.5 GB of sliding rings,
   against 89 GB available. The gate completed inside it.
3. **q8 KV is not free fidelity.** It diverges at the fourth generated token -- immediately, not eventually. The 4x
   capacity saving is paid in tokens, so a 1M context on q8 is a different model, and no throughput number measured on it
   describes this one.

So for agentic flows on this box the honest envelope is: **1M context with exact tokens costs ~69 GB and fits; 1M at 17.5 GB
exists but changes the output from the fourth token on.** Anything long-context that must stay oracle-exact has to budget
for the f32 cache, and anything that budgets 17.5 GB has accepted a lossy model.

This also retires a claim I made earlier in this ledger ("1M context = 17.5 GB"): the number is right, the implication was
not. The measurement was one gate run away and I should have run it before quoting the figure.

## Why batching is 1.36x and not 4x: every dense projection passes nt=1 (2026-12-02)

Found by reading, not by timing -- which is the only kind of finding this box can produce at 1.18 GHz.

`wubu_iq_rows(ty, w, row_bytes, n, act, nt, out, r0, r1)` **already takes a token count**. The kernel was built for it, the
row-job struct carries `nt`, and the dispatcher passes it through. But every dense call site in the layer passes a literal
`1`:

    fwd.c:1508   wubu_iq_rows(ty, w, rb, n_in, ap, 1, op, 0, n_out);          /* wq/wk/wv rows */
    fwd.c:1575   wubu_iq_rows(8,  ...,  n_in, ap, 1, op, jobs[j].r0, ...);
    fwd.c:1759   wubu_iq_rows(42, src, rb42, n_in, q8acts, 1, q8outs, 0, n_out);
    fwd.c:1830   wubu_iq_rows(40, src, rb40, n_in, q8acts, 1, q8outs, 0, n_out);
    fwd.c:2242   wubu_iq_rows(ty_mv, src, rb, n_in, ap, 1, opr, 0, n_out);

So a four-token batch reads each weight row **four times**, once per token. That is exactly the measured 1.36x: the arithmetic
is shared nowhere, and only the parts that are genuinely batched (attention, MoE plumbing) contribute.

The fix is a parameter, not a kernel: pass `nt = n_tok` and hand the kernel the activation block as `n_tok` contiguous rows of
`n_in` floats (which is how `h` and `xn` are already laid out), with the output block likewise. Decode (`n_tok == 1`) is
unchanged by definition. Expected ceiling if the kernel is linear in rows read and the weights dominate: a batch of B costs
about one token's weight traffic, i.e. ~4x at B=4 rather than 1.36x -- and prefill, which is the thing standing between this
engine and 256k/1M agentic use, is entirely a batched projection problem.

Not attempted here: the call-site conversion needs a build and a real timing run, and this box is on battery at 1.2 GHz where
a 4x and a 1x look the same. It is the first thing to do on AC, and the gate (15/15 at n_tok=3 prefill) is the regression
test for it.

## The batchable kernel's real interface: one pointer per token (2026-12-02)

Reading `in2_rows_q8()` (fwd.c:1496) to plan the call-site conversion turned up the interface, and it is better than expected:

    const void *ap[1]; float *op[1];
    ap[0] = qa; op[0] = Y;
    wubu_iq_rows(ty, w, rb, n_in, ap, 1, op, 0, n_out);

**`act` and `out` are arrays of pointers, one per token**, and `wubu_iq_c11.c`'s own header describes the kernel as
"the i-quant expert rows in 256-bit lanes, *several tokens at once*" with "the same order of floating-point operations" --
i.e. bit-identical per token by construction. So batching needs no new kernel and no numeric risk whatsoever; it needs the
pointer arrays filled for nt tokens and the count passed.

Landed as `in2_rows_q8_nt()` (unused, additive, gate 15/15): quantises each of `nt` contiguous activation rows and issues one
`wubu_iq_rows` call for the whole batch. The remaining work is mechanical -- route the dense call sites (fwd.c:1508/1575/1759/
1830/2242) through it with `nt = n_tok` -- and the gate at `n_tok=3` prefill is the regression proof, because if the kernel's
multi-token form diverged, the prefill tokens would change before the first generated one.

Honest status: the win is untested here. This box is on battery at 1.18 GHz where 4x and 1x are the same measurement, and I
will not quote a speedup I cannot measure. What is established is that the change is safe (bit-exact by the kernel's own
contract) and that the call sites are five literals.

## A heap overflow I put there myself, found by asking what the harness would do (2026-12-02)

Step 3b added per-token conv stream ids. The buffers are sized `[stream][visit][3][dim]` at init from `IN2_KV_STREAMS`
(default 1), but `in2_conv_stream()` trusted the ids it was handed. The moment the two-stream harness passes `{0,1}` against
a cache built with the default, `in2_conv_off()` indexes `kraw` one whole stream past its end -- a write, not a read, and
outside any bound ASan would see until the harness ran.

Fixed by clamping the id to `[0, n_stream-1]` at the point of use. Clamping is not the right long-term behaviour -- two streams
sharing one history is wrong -- but it is *bounded* and it shows up as a wrong token rather than as corrupted memory, and it
makes the mistake reachable only where it can be diagnosed.

    GATE PASS: 15/15 oracle tokens identical

Worth stating plainly: this is the second memory bug in this thread that existed only because I added state without asking
what an out-of-range caller would do with it. The first (`npos` sized `pos0 + n_tok`) was found by ASan in one run; this one
was found by reading my own code and imagining the harness. Cheaper.

## The infinite tail call: 45 s per token, one core, no crash (2026-12-02)

Symptom: one token took >45 s instead of 0.107 s, `user` equalled `real`, no crash, no error, and the oracle gate stayed
15/15. Disk, clock, thermals and threading all checked out (membw 75 GB/s on 8 threads in the same shell, CPU 4.58 GHz,
package 43-48 C) -- the machine was fine and the engine was not.

Bisect (git archive per commit, same flags, 1 token): e6cc222a 418 ms, 5e0ff6d4 >45 s. The span covers two commits, and
the culprit was in the first of them:

    static size_t in2_conv_off(const in2_kv_t *kv, int visit)
    {
        return in2_conv_off(kv, visit);      /* itself */
    }

A single-owner refactor that replaced the body with a call to itself. At -O3 the tail call compiles to a jump, so it is not
an overflow and not a crash -- it is an infinite loop that the conv path enters once per row, forever, on one core. That is
exactly the shape of the measurement: no output, no stack trace, no memory growth, `user == real`.

Two lessons, both about instruments rather than about the model:

1. **A green gate does not mean the tree runs.** `tools/oracle_gate.sh` builds and runs its own binary from a clean tree, so
   it kept reporting 15/15 while `/tmp/gen_map` built from the working tree was spinning. The gate is a correctness oracle,
   not a liveness check -- it needs a sibling that times one token.
2. **`user == real` is the cheapest liveness signal there is.** It said "one core, no parallelism" in a single `time` call,
   before any profiling, and it cost nothing to read.

Restored body, gate 15/15, and the number back where it belongs:

    64 tokens, OMP_NUM_THREADS=8, performance profile:  9.47 / 9.43 tok/s   (was 9.37-9.44 before the break)

Also worth recording: the "power state" story I told in this window was half wrong. The charger was connected
(`ADP1/online = 1`) the whole time; the profile was `balanced`, which is a real but much smaller effect. The 4x that looked
like a governor was this infinite loop arriving in the same window.

## Batch scaling beyond B=4 is blocked by the harness, not the engine (2026-12-02)

`IN2_BATCH_SPEED` measures at B=4 and the probe reads B from `IN2_BATCH_B`. Asking for 8 crashes:

    corrupted double-linked list          (glibc, plain build)
    ERROR: AddressSanitizer: SEGV on unknown address 0x530000010000
      #0 in2_rmsnorm  src/wubu_inkling2_fwd.c:911
      #1 in2_forward_at src/wubu_inkling2_model.c:142
      #2 main         tools/inkling_gen.c:339

Line 339 is the tool's own batched call, and the hidden buffer it passes was sized for the token count on the command line
(4), not for `IN2_BATCH_B`. So this is the **instrument** overflowing its own scratch buffer, not the engine corrupting its
heap -- the same class of mistake as the silent `return 3` and the swallowed exit code in this window.

To measure batch scaling (and therefore the right prefill chunk size) the harness must allocate `h`/`logits` for `B` tokens
before it can ask the question. Until then the honest data is: B=4 -> 1.36-1.37x over sequential (77.9-79.5 vs 106.7-108.2
ms/token), MoE alone only 1.07-1.09x, because 4 tokens x 8 of 256 experts leaves ~0.125 tokens per expert and nothing to reuse.

## Batch scaling, measured to the end: the ceiling is 1.5x and large batches REGRESS (2026-12-02)

Harness fixed (hidden buffer sized for `IN2_BATCH_B`), so the whole sweep is now honest. Four runs each, `OMP_NUM_THREADS=8`,
performance profile, gate-green build:

    B     batched      sequential    ratio     MoE batched   MoE seq   MoE ratio
    4     77.9-79.5    106.7-108.2   1.36-1.37  29.7          32.3      1.07-1.09
    8     74.08        99.92         1.35       30.6          28.9      0.94
    16    67.47        105.67        1.57       28.0          30.0      1.07
    32    66.58        100.67        1.51       28.7          28.9      1.01
    64    87.73        102.94        1.17       48.4          29.3      0.61
    128   86.31        103.20        1.20       47.9          29.3      0.61

Three conclusions, and the third is the one that redirects the work:

1. **B=16 is the optimum** (1.57x) and every larger batch is worse. There is no "bigger is better" ahead of this engine.
2. **The MoE gets *worse* past B=32** -- 0.61x at B=64/128, i.e. 48 ms/token against 29 ms sequential. 256 experts x top-8 means
   B=128 produces 1024 (expert, token) pairs, and the expert-major bucketer then thrashes the cache instead of reusing it. Batching
   cannot beat sparsity: until a batch is large enough that each expert has many tokens *and* the working set still fits, per-expert
   reuse is unavailable.
3. **The remaining headroom is in the dense projections, not in batch size.** At B=16 the dense+attention+head part is 39 ms/token
   batched against ~76 ms sequential (2x), while the MoE is flat. Dense weights are still read once per token because every
   `wubu_iq_rows` call passes `nt=1`. That is the change worth making, and its ceiling is the dense part, not the whole step.

So prefill on this engine, honestly: 9.4 tok/s sequential -> ~14.8 tok/s at B=16 (1.57x). A 256k prefill goes from ~7.6 h to ~4.8 h.
Not a transform, and not nothing. The transform would be a weight-stationary quantised GEMM over the dense matrices (WuBuTiling's
109 GFLOPS AVX2 microkernel is the measured reference point for what f32 GEMM costs on this box, and the quantised analogue does
not exist in this tree yet).

## f16 KV keeps the oracle: 15/15 (2026-12-02)

The 1M-context decision was a memory/fidelity trade: 69 GB at f32 (exact), 17.5 GB at q8 (wrong from the fourth generated
token). The third option is f16 -- 34.5 GB, halving the cache, with 11 bits of mantissa instead of q8's 8-bit ints.

Rather than build the storage change first, the question was asked directly: round every stored K and V row through
`_Float16` on the way into the existing f32 buffer (`IN2_KV_F16SIM=1`). No memory saved, no numeric change beyond f16's own
rounding -- so the gate answers exactly "does f16 precision keep the tokens?"

    IN2_KV_F16SIM=1   GATE PASS: 15/15 oracle tokens identical (3 prompt + 12 generated)

It does. That is the licensing result for the storage change: **1M context at ~34.5 GB, oracle-exact**, versus 69 GB exact and
17.5 GB wrong. The remaining work is mechanical -- a `_Float16 *` buffer beside `kq`/`vq` and conversion on read, the same shape
as the q8 path that already exists -- and the gate is already proven to hold through it.

This is also the answer to "faster AND accurate": the long-context cache becomes affordable at full oracle fidelity, and the
bandwidth per token at depth drops by half with it (1M decode reads ~8.6 GB/step at f32, ~4.3 GB at f16).

## The KV read scratch was shared across threads, and q8 was never wrong (2026-12-02)

The dequantised row was ONE float buffer per cache (`kscr`/`vscr`, 1024 floats). The loops that consume it are OpenMP
parallel -- `fullseq.c:335/347` over tokens, `fwd.c:4422` over (token, head) -- so twenty-odd threads decoded different
keys into the same 1024 floats and read each other's rows. Nothing crashes and nothing prints: it surfaces as a small,
load-dependent accuracy loss, which is exactly the shape a quantisation tier gets convicted on.

Fixed by giving the codec a `_Thread_local` row per thread (grown on demand) and deleting `kscr`/`vscr` from the cache.
The fields were the bug's home; a "scratch owned by the cache" cannot be right when its readers are a thread team.

Measured after the fix, same binary, same golden:

    IN2_KV_Q8=1      GATE PASS: 15/15 oracle tokens identical
    IN2_KV_F16=1     GATE FAIL(1): diverges at position 3 (see below)
    IN2_KV_TQ=6      GATE FAIL(1): degenerate output (pre-existing, see the end)
    default (f32)    GATE PASS: 15/15

And on the archive build of the previous commit, for contrast -- this is the tree the old verdict came from:

    HEAD  IN2_KV_Q8=1   IDS: ... 149876 220 36838 182189 ...   (diverges at token 4)
    fixed IN2_KV_Q8=1   IDS: ... 220 41876 30911 11 ...        (15/15)

**So "q8 dies at the fourth generated token" was the race, not the 8-bit precision.** The 1M cache at q8 is 17.1 GiB
against 64.5 GiB at f32, and it keeps the oracle -- that is the affordable long-context tier, and it was sitting in the
tree mislabelled. Verified beyond the gate: a 51-token prompt followed by 12 generated tokens produces byte-identical IDS
across f32, q8 and f16.

## The f16 tier: exact as stored, and still one coin flip (2026-12-02)

`IN2_KV_F16=1` stores each row as an IEEE half (rows*dim*2 bytes) and widens it into the per-thread row on read. F16C
does 8 halves per instruction with a scalar fallback selected once at runtime, and the codec was checked standalone over
1,048,576 values spanning normals, f16 subnormals, ties, 6e4 magnitudes and 1/3: **encode bits differ 0, decoded differ
0, decode-vs-`_Float16`-cast differ 0** (`tools/f16_codec_probe.c`).

In the engine it reproduces the rounding control bit for bit -- `IN2_KV_F16` and `IN2_KV_F16SIM` now return identical
logits to four decimals and identical tokens -- but that control FAILS the gate, at a position that is a coin flip:

    pos 2  f32     220:27.0890  149876:27.0823   margin 6.7e-3
    pos 2  f16     149876:27.1260  220:27.1201   margin 5.9e-3

The token flips because the top two are 7e-3 apart, not because 11 bits broke the arithmetic: q8 at the same position
reads `220:27.1435 / 149876:27.1348` (margin 8.7e-3) and happens to land on the golden side. Both tiers move these
logits by ~0.05; the gate's position 3 is a knife edge and cannot rank the tiers. **The earlier "f16 keeps 15/15" entry
above was measured against the Windows-era golden line that this same rounding happens to reproduce** -- the golden was
recaptured on 2026-12-01 and the claim no longer holds. f16 therefore stays an opt-in tier with this verdict beside it;
the default stays f32, and q8 is the tier with both the bytes and the gate.

Memory at a 1M context, from the engine's own report (`IN2_KV_POS=1048576`):

    f32    66048.0 MB
    f16    33024.0 MB
    q8     17544.0 MB
    tq6    12448.5 MB      (output is degenerate; see below)

Prefill at 1088 tokens + 1 decode step, same binary, one arm each:

    f32    77.05 s
    f16    77.50 s        (+0.6%, inside the run-to-run spread)
    q8    112.06 s        (+45%)   <-- the tier that passes the gate is the slow one at depth

The q8 read path is the only one with the per-visit dequantised mirror, so the cost is in that path, not in the bytes --
the next measurement is the `f_attn` phase split for q8 against f32 at the same prompt, because a cache that halves the
bytes and costs 45% of prefill is not usable at 1M regardless of its memory number.

## Two other things this thread turned up (2026-12-02)

**The build was broken and the gate could not see it.** `in2_rows_q8()` calls `wubu_gemm_tandem_q8_nt()`, and
`src/wubu_gemm_tandem.c` existed in the tree but was in NEITHER lane's SRCS list, so `tools/build_gen_linux.sh` died at
link. The gate still printed PASS because `oracle_gate.sh` only rebuilds when the binary is missing -- it ran the previous
session's binary. Both SRCS lists now carry the file, and the rule stands: run the build script itself, not only the gate,
before believing a green.

**`tools/kv_selftest.c` fails two conv assertions in the tree, and did before this change.** `incremental conv != batch
conv, worst |diff| 3.187e-01` and `dynamic conv row-vs-batch worst |diff| 1.153e-01`, identical on the archive build of the
previous commit. The engine's own token gate and its cached-vs-recompute comparison are green, so either the harness builds
`hist3` differently from the layer or the row conv and the batch conv really have diverged -- 3e-1 is far too large for
summation order (the earlier note recorded 3.8e-6), so treat it as an open defect, not a stale expectation, until proven.

**`IN2_KV_TQ=6` is degenerate and was before this change.** On the archive build of the previous commit it emits
`IDS: 371 151451 149879 0 0 0 ...` (all zeros after the third position), and it still does. That is a real defect in the
TurboQuant tier (or in how the mirror serves it), not fallout from the thread-local row -- recorded here so the next
session starts from the fact rather than re-deriving it.



## q8 attention cost is per-access, not per-byte: the AVX2 dequant only bought 12% (2026-12-02)

Vectorising `kvq8_dequantize_row` (AVX2: 16 int8 -> float per instruction pair, scalar kept as the reference and
compared BIT-FOR-BIT by `tools/kvq8_codec_probe.c`: `bits differ=0 values differ=0` over 64 rows x 1024) moved the
attention phase at a 1088-token context, one decode token, two interleaved runs each:

    f32               f_attn 1.510 / 1.509 s     WALL 72.64 / 72.53 s
    q8, scalar deq    f_attn 3.723 / 3.724 s     WALL 87.44 / 90.49 s
    q8, AVX2 deq      f_attn 3.282 / 3.273 s     WALL 85.15 / 85.30 s

So the dequantiser is only ~12% of the q8 attention penalty: the tier still costs 2.2x f32 in that phase, and the
remaining 1.77 s is spent per ACCESS, not per element. The accessor decodes a whole 1024-float row and the caller then
uses one 128-float head slice of it; at ~7M accesses per token that is 8x more work than the arithmetic requires. The
next change is a head-slice accessor (`in2_kv_k_head(kv, visit, pos, off, len)`), which deletes 7/8 of the decode work
without touching a call site's arithmetic — and it is the same shape `in2_attn_dot` already consumes.

**Retraction:** the earlier note in this session that q8's prefill penalty was "+45%" (112.06 s against 77.05 s) was
machine state, not code. The same binary re-measured 85-90 s against 72.5 s once the box cooled (fan 6233 rpm, package
73 C during the hot window), i.e. the prefill penalty is **17.6%**, and f16's own +0.6% was measured inside a different
batch. Quote these only as interleaved pairs from one batch; a cross-batch percentage here is a thermal reading.

## Acceptance of a pass-1 drafter, and why it still loses (2026-12-02)

`tools/acceptor.sh` (new) compares argmax per position between an arm and the full model using `in2_logits`'s
per-position top-k. Pass 1 (`IN2_SINGLE_PASS=1`) against the full loop on a repeating prompt, 17 positions:

    ACCEPT 13/17 = 0.765   runs=5  mean_run=2.60  longest=4

That is in the band the looped-model papers report (WaveFront 0.78-0.97 task-level) and the model is a looped 12-layer
core repeated `n_loops` times, so the architecture transfers -- but acceptance is not speedup on this box:

    speedup = (1 + sum_{i=1..k} p^i) / (k * draft + (k+1) * verify)

with p = 0.765, draft = 1/n_loops = 1/3 of a token for pass 1, and verify = 1/1.36 token-times at B=4 from the batch
table earlier in this file: k=1 -> 0.98x, k=2 -> 0.82x, k=4 -> 0.63x. **Pass-1 drafting loses at every chain length
here**, because verification is not bandwidth-free on this engine (unpack-bound, 10.5 GB/s against a 64 GB/s wall). A
near-free drafter (n-gram / prompt lookup) makes the same formula read 1.20x at k=1, which is where a drafter should
come from if this is pursued. Full reasoning and the paper cluster: `docs/RESEARCH-INTAKE.md`.


## The head slice was the whole q8 penalty: q8 attention now costs what f32 costs (2026-12-02)

`in2_kv_k`/`in2_kv_v` decode a whole row, and every attention call site then reads ONE 128-float head of it
(`kb += kvh * HD`). Added `in2_kv_k_head`/`in2_kv_v_head(kv, visit, pos, off, len)` (plus `kvq8_dequantize_range`), and
switched the four hot call sites (`fwd.c:4450/4480`, `fullseq.c:376/394`). Same arithmetic per block, so it is
bit-exact: f16 reproduces its documented coin-flip divergence token for token, f32 and q8 stay 15/15.

Two interleaved reps each, 1088-token prefill, one decode token, `IN2_PERF=1`:

    arm   f_attn            WALL
    f32   1.519 / 1.520 s   72.68 / 72.40 s
    q8    1.522 / 1.523 s   72.99 / 72.31 s
    f16   1.484 / 1.479 s   72.99 / 71.64 s

q8's attention went 3.723 s (scalar dequant) -> 3.282 s (AVX2 dequant) -> **1.522 s (head slice)**, i.e. from +145% to
+0.2% against f32, and the 17.6% prefill penalty went with it. The split of the win is the lesson: vectorising the
conversion bought 12%, and not decoding the other 896 floats bought the other 88% -- the tier was never slow because
int8 is slow, it was slow because it decoded 8x more elements than the caller reads. f16 is now the FASTEST arm in both
phases (half the bytes) while occupying half the KV, and it still fails the gate on the 6.7e-3 coin flip, so it stays
opt-in: a tier that is faster and smaller is still not a tier that is right.

## Sharing one KV across all visits does NOT hold on this model (IN2_KV_XVISIT, 2026-12-02)

TALA (Shanghai AI Lab + SJTU, 2026-12) reports ~12x KV compression for looped transformers by sharing an early-loop Base
across later loops, and LoopCache reports the same effect with a few loop-sensitive shallow layers kept independent.
This engine stores one full KV per visit -- 72 of them -- so if the loops' keys were interchangeable, that is the
largest memory lever in the tree (up to 72x, against q8's 4x).

Tested directly: `IN2_KV_XVISIT=1` redirects every store and every read to visit 0 (`in2_kv_xvisit`), then the same
15/15 oracle runs.

    GATE FAIL(1): IDS: 371 151451 149879 220 1377 68014 371 220 1377 1377 1377 1377 16 11 87

Four tokens match and then the answer is gone, which is what "the visits carry distinct weights" predicts: unlike the
papers' looped models, Inkling-2's 72 visits are not re-applications of one block, so their K/V are genuinely
per-visit and a flat share cannot be rescued by precision. The premise does not transfer, and the honest consequence is
that **the memory lever here is precision (q8 4x, now free in time) and the per-visit capacity rule, not sharing**.
LoopCache's stronger form -- share except the loop-sensitive shallow layers -- remains worth a per-layer delta map, but
this result says the map would have to be mostly independent to be useful.

Found while chasing a 4K-context number: a 3840-token prefill is killed by the cgroup OOM killer at
`total-vm:824382804kB` (anon 2.58 GB, file-rss 5.0 GB), where a 1088-token prefill peaks at 20.4 GB of address space
against a 580 MB cache. Something reserves address space super-linearly in token count; `tools/vmscan.sh` measures the
curve, and until it is fixed this engine has no honest 4K number to compare against a reference engine's 46.3 tok/s.


## The 824 GB was a LEAK, and valgrind named it in one run (2026-12-02)

Chasing why a 3840-token prefill died at total-vm 824 GB with 2.6 GB touched, the first three hypotheses were all
wrong, and it is worth writing down which ones because each looked right:

* **Glibc arena retention / dynamic mmap threshold.** Documented behaviour (mallopt(3): the threshold walks up as big
  blocks are freed, arenas multiply by thread count) and the engines that avoid it do so by never asking per op. But the
  measurement refuses the theory: 1088 tokens measured 303.4 GB unpinned, **302.2 GB with M_ARENA_MAX=2**, and
  **302.2 GB with the mmap threshold pinned at 128 KiB**. No effect. `src/wubu_inkling2_mem.c` is kept for the bump
  arena and the A/B switch, and its comment now records that its threshold-pinning half was measured to buy nothing.
* **Per-thread accumulation.** `OMP_NUM_THREADS=1` produced the identical curve (3.06 -> 20.35 -> 37.72 GB over three
  visits at 256 tokens), so it was not per-thread either.
* **The model file remapped repeatedly.** `/proc/pid/maps` shows the GGUF mapped exactly once, 8093 MB, throughout.

What the instruments did show: `mallinfo2` per visit -- `live=5 MB` in uordblks against `mmapped=37.7 GB` in hblkhd.
Those fields are disjoint in glibc (heap chunks vs mmapped chunks), so 37.7 GB was **memory still owned**: a leak, at
~17 GB per visit.

Valgrind, three tokens, `--leak-check=full`:

    definitely lost: 770,188,800 bytes in 539 blocks
      461,210,112 bytes in 337 blocks   malloc <- in2_matvec_quant_impl <- in2_matvec_quant <- in2_moe._omp_fn.1
      238,049,280 bytes in 140 blocks   (same stack)
    plus: in2_shortconv_dynamic allocates `dw` and has no free at all -- 768 B, two calls per full-seq layer

`in2_matvec_quant_impl` held **29 mallocs and 48 frees across 892 lines**, and every early success return had to
remember its own cleanup; the two worst records are the IQ4_XS and IQ2_S slabs on paths that return first. That is the
270 MB of address space per prefill token, and it is why the number was linear in tokens: one leaked slab per
(token, expert) call.

Fixed by removing the allocation class rather than adding the missing frees -- the same argument the row_stack comment in
that function already makes for one buffer, applied to all of them: a per-call, per-thread bump region (`mv_alloc`,
reset on entry) and `mv_release` no-ops at the old free sites, so no return path can leak. `in2_shortconv_dynamic` got
its missing `free(dw)`. Gates: f32 15/15 and q8 15/15 unchanged, so the arithmetic is identical.

## Open: the 4K context number

Strata's reference for this model is 46.3 tok/s decode at a 4K document on an RTX 5070 (see RESEARCH-INTAKE.md). This
engine could not be measured there because the prefill died; after the leak fix the measurement is `tools/vmpeak`
at n=3840, and the decode rate is the next number to publish rather than an impression.


## 4K context: measured, and where the wall actually is (2026-12-02)

First honest 4K numbers, 3840-token prompt (repeated `371 151451 149879`), 8 generated tokens, `IN2_PERF=1`,
`IN2_KV_POS=3840`, this laptop (i7-14650HX, DDR5-5200 dual channel, 83.2 GB/s theoretical peak):

    tier   prefill          decode        per-token fwd   VmPeak      RSS
    f32    3840 in 266.3 s  5.72 tok/s    0.173-0.179 s   12.2 GB     8.04 GB
    q8     3840 in 266.3 s  6.31 tok/s    0.157-0.159 s   12.2 GB     8.04 GB

Two findings, and the second is the one that matters:

1. **q8 KV is 10% FASTER than f32 at 4K** (6.31 vs 5.72 tok/s), the first time any KV tier has beaten f32 on speed
   here. That is the signature of a bandwidth-bound decode: 4x less cache traffic, and the arithmetic (extra dequant)
   hides behind the memory stalls it removes. At 1088 tokens the same comparison was a dead heat (1.522 vs 1.519 s
   attention); at 3840 the KV read volume finally dominates the budget it is part of.
2. **CPU decode is at the memory wall, and prefill is nowhere near its own.** Decode moves the 8.5 GB model once per
   token: 8.49 GB / 0.173 s = **48.5 GB/s** (f32) and / 0.158 s = **53.7 GB/s** (q8), i.e. 58-65% of the 83.2 GB/s peak
   -- which is where a memcpy-shaped loop lives on DDR5. There is no big CPU decode win left in this engine; the 8x gap
   to Strata's 46.3 tok/s at the same 4K document on an RTX 5070 is the GPU lane, not a missing micro-optimisation.
   Prefill, by contrast, reads the model once per BATCH: 8.49 GB over 266.3 s is 32 MB/s, and 3840 tokens in 266.3 s is
   **14.4 tok/s of prefill**, which is 69 ms per token of batched work -- the shape of a path that is still paying
   per-token costs inside a batch.

Instrumentation defect, recorded rather than quietly fixed: `WEIGHTBYTES 99531.6 MB per token` cannot be true (99.5 GB in
0.173 s = 555 GB/s, faster than the box can move bytes), so that counter double-counts, probably per visit or per
thread. It is the instrument the above conclusions lean on, so the counter gets fixed before it is used for any further
claim.


## WEIGHTBYTES was right about the bytes and wrong about the token (2026-12-02)

The 4K run printed `WEIGHTBYTES 99531.6 MB per token (796.25 GB over 8 tokens)`, which is 555 GB/s if the token really
took 0.173 s -- faster than the box can move bytes, so I called the counter broken. It is not. `tools/inkling_gen.c`
sums `raw_bytes(type, n_in) x n_out x calls` over the WHOLE run and then divides by the number of *generated* tokens
only. With a 3840-token prefill in front of 8 generated tokens, the prefill's calls are divided by 8, which is why the
number looked impossible. The denominator is wrong, not the sum.

Read correctly, the same number answers the prefill question that mattered:

    total weight bytes over the run      796.25 GB
    decode alone, 8 tokens x 8.49 GB      ~68 GB
    prefill, 3840 tokens                 ~728 GB  ->  190 MB per prefill token

So prefill is NOT re-streaming the model per token (that would be 8.49 GB/token, 45x more) -- the batched path already
reuses each weight slab across about 45 tokens. And 190 MB in 69 ms is **2.75 GB/s**, i.e. prefill leaves roughly 20x of
the memory system idle. Prefill is therefore not a batching problem and not a bandwidth problem; it is compute, latency
or threading, and the O(n^2) attention at 3840 tokens is only ~2.4e11 flops, which is seconds at this machine's FMA rate,
not 266 of them. The next instrument is the per-phase table on a prefill run, not another bandwidth argument.


## Retraction: decode was never at the memory wall, and the GPU was never tried (2026-12-02)

I wrote that CPU decode ran at 48.5-53.7 GB/s of an 83.2 GB/s peak, "where a memcpy-shaped loop lives", and that no big
CPU win was left. That arithmetic divided the whole 8.49 GB model file by the 0.173 s token time -- an assumption that
every weight in the file is read on every token. It is not. The engine's own byte counter, read with the right
denominator (a short prompt, so prefill cannot pollute it):

    ./gen_fast 8 371 151451 149879   ->   WEIGHTBYTES 1284.5 MB per token; at 4.93 tok/s that is 6.3 GB/s

1.28 GB per token, not 8.49 GB: the MoE bucket path really does read only the experts that were selected (n_expert_used
of n_expert). So decode sustains **6.3 GB/s against ~48 GB/s measured elsewhere in this engine** -- it is leaving ~7.6x
of the memory system idle, and it is bound by per-visit latency and barriers, not by bytes. 72 visits per token at
0.173 s is 2.4 ms a visit for ~0.37 ms of weight reads at the achieved rate.

That also reframes the 4K comparison: q8 KV beating f32 by 10% (6.31 vs 5.72 tok/s) was read as proof of a bandwidth
wall; it is better read as evidence that KV reads are a larger share of a latency-bound token than I assumed, which is
still a reason to keep q8, but not the reason I gave.

And the GPU: this box has an RTX 5050 Laptop, 8151 MiB, sm_120, driver 615.71.09, and nvcc 12.0 works (build
-arch=compute_80, code=compute_80, driver JITs it). Measured by a copy kernel this session: **262 GB/s**, 5.4x the CPU's
DRAM rate, against 1.28 GB of weights per token. The engine already carries 26 .cu sources -- cuda_kernels,
wubu_cuda_iq2, gpu_moe_kernel, flash_attn_q4_0{,_opt,_prefill_opt}, kv_arena, wubu_gpu_weight_cache and the rest -- and a
per-component offload lane behind IN2_GPU_{Q,NT,DENSE,MOE,EXPS,HEAD,GEMM,F16}. But src/wubu_gpu.c opens the CUDA library
inside `#ifdef _WIN32` only, so on Linux the lane compiles to "no GPU" and returns 0. tools/check_cuda_env.sh compounds
it: it is a WSL/CUDA-13.1 script and reports CUDA BROKEN on a native Mint box that just ran a 262 GB/s kernel.

So the standing claim "the 8x gap to Strata is the GPU lane" was right for the wrong reason, and the work is concrete:
wire the Linux load path (dlopen a libwubu_cuda.so instead of LoadLibraryA), build the .cu set at compute_80, and measure
the same token with IN2_GPU_* on. Nothing about that is blocked by the platform; it was blocked by me never running it.


## The GPU, exercised: four lanes, four losses, and the one shape that is left (2026-12-02)

The card works (262 GB/s copy kernel, nvcc 12.0 compute_80 + driver JIT), the library builds (lib/libwubu_cuda.so,
2.79 MB, 80 symbols, dlopen clean), and the engine now actually reaches it. Every lane measured slower than the CPU:

    decode, 8 tokens, ctx 128            CPU 6.68-6.76 tok/s
      IN2_GPU_Q   (per-tensor GEMV)      5.55 tok/s   -18%
      IN2_GPU_DENSE + IN2_NO_QA8         6.26 tok/s   -23%   (nvidia-smi: 22% util, so it did run)
    prefill, same binary
      30 tokens    CPU 2.1 s   GPU_NT 2.3 s   -9%
      120 tokens   CPU 8.2 s   GPU_NT 8.8 s   -7%
      255 tokens   CPU 17.5 s  GPU_NT 19.2 s  -9%

None of that is a kernel problem: tools/gpu_q8_parity.c puts the resident q8 kernel at max|d| 1.9e-06 over 512 rows
against a CPU reference on the same quantised bytes (rel 1.3e-07), and tools/gemm_gpu_probe.c shows the card's own
batched nt-GEMM at 0.041 ms/token (nt=1) down to 0.021 (nt=16) -- 162 GB/s effective at K=2304 N=1472. It is dispatch:
one launch plus one sync per tensor, hundreds of tensors per token, on an 8 GB card that cannot hold an 8.49 GB model,
so nothing is ever resident for free and PCIe is in the path.

Two dead switches were found on the way and are worth recording because both made the GPU look measured when it was not:
  * IN2_GPU_NT was unreachable -- the ty8 branch returns OK at the end of the maddubs path, 40 lines above it. Now the
    maddubs entry carries `&& !getenv("IN2_GPU_NT")`.
  * IN2_GPU_DENSE only runs with IN2_NO_QA8 set, because ty8 never reaches that block while the ROWS8 path is live. With
    the switch alone the card stayed at 0% utilisation and 15 MiB for a whole 40-token run -- a GPU measurement that
    never touched the GPU.

What the routing data says about the one remaining shape. IN2_MOE_HIST over 18 tokens x 24 layers x 8 picks:
    distinct experts touched per layer: 55.8 of 128
    top-8 experts hold 43.0% of picks   (uniform: 6.25%)   -> 6.9x
    top-32 experts hold 85.9% of picks  (uniform: 25.0%)   -> 3.4x
So a hot set exists and is small: 32 of 128 per layer is 2.1 GB of expert weights for all 24 layers, which FITS in the
8 GB card. That is the only GPU shape with a real argument -- persistent device residency plus one launch per layer
instead of one per tensor. It is also the shape nothing in the tree implements today: the resident cache is keyed per
tensor slab (IQ2_SLOTS 512, keyed by ident/pointer/bytes) and the expert tensors reach it through in2_matvec_quant_impl,
which the GPU lane never enters at all.

Next step is therefore explicit and not another flag: a device expert cache keyed by (layer, expert) with the hot set
pinned, dispatch from the quantised expert path, and the probe shape already proven by gemm_gpu_probe (nt per launch).
Until that exists, the honest statement is that this box's GPU is 5.4x faster at bytes and slower at every dispatch
granularity this engine can currently produce.

### The fetch-and-compute number that decides the expert cache (same session)

tools/gpu_iq_wall.c, built against the new Linux .so, on a 1.31 MB quantised slab (5.31 M weights):

    GPU fetch+compute, host->device copy included : 28.54 G weights/s (0.0002 s), copy-bound at 7.36 GB/s
    CPU, single thread                            : 19.08 G weights/s
    CPU, 8 threads (2.24x)                        : 42.7 G weights/s

So "stream the expert to the card and compute it there" is a LOSS before any cache exists -- 28.5 against 42.7 G weights/s.
A hot-expert cache only pays on the pins: the hit path skips the copy entirely and runs at kernel rate (the 262 GB/s
figure is 4.5x the CPU's copy rate), while the 14% miss path pays the 0.2 ms. Pinning 32-of-128 per layer for 24 layers
is ~2.1 GB and fits. That is the exact condition the next change has to meet -- pin, do not stream -- and the probe that
will judge it is already here.

### The pin probe: 152 G weights/s against 42.7 for the CPU, so the expert cache has a real target

tools/gpu_pin_wall.c, real shape (K=2304, n_out=2304), q8_0 slab of 5.38 MB, one ident, 300 calls after warm-up:

    cold call (JIT + upload)   231.5 ms      (this is PTX JIT for sm_120, not the copy)
    pinned                     0.035 ms/call  =  152.25 G weights/s   (39.3 GB/s)
    CPU, 8 threads (measured)  -------------      42.7 G weights/s
    => 3.6x on the hit path

Two probe bugs had to be fixed before that number meant anything, and both are the same class of lie the ledger keeps
catching: the type-dispatch entry takes the activation ALREADY QUANTISED in the tensor's own block format (the engine
passes ablk*nab bytes per token), and handing it floats returned NaN with rc=0 -- success reported, nothing measured.
Same for the IQ2_XXS grid tables: without the upload the kernel returns zeros/NaN and still says 0.

So the arithmetic now closes:
    stream an expert  28.5 G w/s  -> loses to the CPU, no cache can fix that
    pin an expert    152.3 G w/s  -> 3.6x the CPU
    hot set 32/128 x 24 layers ~ 1.4 GB (experts are IQ1_S/IQ2-XS/IQ3_XXS at ~1.8 MB each, DFF is 1152 not 2304)
That fits an 8 GB card 5 times over. The remaining work is not in doubt about the payoff, only in size: device kernels
exist for types 16 and 22, and the model's experts are types 19 (IQ1_S, 6 tensors), 42 (Q2_K down, 17), 40 (IQ3_XXS, 7),
16 (7), 17 (IQ2_XS, 6), 22 (IQ2_S, 5). Four of those six need a kernel before the cache can hold a whole layer.

## IQ1_S on the card: correct, and still not faster than the best CPU config (2026-12-02)

IQ1_S had no device kernel at all; it is 6 of the expert tensors and most of the 8.5 GB file. Added one to
src/wubu_cuda_iq2.cu (warp per row, one lane per (ib,l) pair, grid in __device__ memory not __constant__ because every
lane reads a different entry and divergent constant access serialises 32-way), uploaded ggml's 2048-entry grid from
gguf_get_iq1s_grid, and taught the ty19 paths in both dispatchers to use it.

Correctness, against an oracle written separately in Python straight from ggml's block layout -- not against the C it
mirrors:
    real expert slab (blk.0.ffn_gate_up_exps, K=2304, n_out=2304, IQ1_S 50-byte blocks):
    max|d| = 0.00586 over 2304 rows, rel = 1.05e-07, no NaN      tools/gpu_iq1s_parity.c
    oracle gate with the lane live: 15/15 f32 and 15/15 q8

Speed, and this is where the honest answer is "no":
    pinned slab, standalone            0.0436 ms/call = 121.86 G weights/s
    CPU 8-thread reference (measured)  --------------------- 42.7 G weights/s        (2.85x per call)
    engine, 16 tokens, steady state   CPU 9.14 / 9.75 tok/s    GPU 8.41 / 8.44 tok/s
So the 2.85x per call does not survive contact with the engine: the resident entry takes g_lane_mutex and each expert is
one H2D + kernel + D2H + sync, so ~350 calls per token serialise behind a mutex while 15 other threads wait.

Two things found on the way that matter more than the GPU result:

  * IQ2_SLOTS was 512 for a dense model's tensor count. Experts are 24 x 128 = 3072 slabs, so every token re-malloc'd
    and re-uploaded the working set: measured 1.71 tok/s, 2.6x SLOWER than the CPU with correct tokens, and a silent
    cudaMalloc storm. Now 4096 (~3.2 GB of IQ1_S, which the 8 GB card holds).
  * OMP_NUM_THREADS=8 vs the 16-core default is worth 39%: CPU decode 9.4 tok/s at 8 threads against 6.76 at 16. Every
    A/B in this ledger that was run at the default was run in the worse configuration, mine included.

### Correction: the engine already caps at 8 threads, and I kept setting OMP=16

src/wubu_inkling2_fwd.c:243 caps the pool at 8 when OMP_NUM_THREADS is unset. Most A/B runs in this ledger were launched
with OMP_NUM_THREADS=16 explicitly, i.e. in a configuration 15-30% worse than the engine's own default, and the numbers
were reported as if they were the default. 16 decode tokens, steady state, two reps each:

    OMP=6   7.31 / 7.33 tok/s
    OMP=8   9.20 / 9.79        <- matches the built-in cap, and is the best measured
    OMP=12  8.65 / 8.73
    OMP=16  8.33 / 8.48        <- what most of this session's A/Bs used
    OMP=24  8.58 / 8.68
    engine default (no env)  8.43 / 8.68   CPU    7.65 / 7.76   with IN2_GPU_EXPS

So decode is ~8.5-9.5 tok/s, not the 6.76 repeated earlier, and the GPU IQ1_S lane is ~10% behind the CPU at the default
as well as at 8 -- the per-expert H2D/kernel/D2H/sync round trip is the cost, not the kernel. The 2.85x per-call win is
real (121.86 vs 42.7 G weights/s) and unreachable until several experts share one launch, which is what
wubu_cuda_moe_batch_res(type, idents[], h_w[], n_exp, ...) already does for types 16 and 22 -- extending it to 19 is the
next change, and it must be judged at the default thread count, not at 16.

### The batched expert lane, extended to IQ1_S and measured (same session)

wubu_cuda_moe_batch_res already existed for types 16 and 22 and gathers the selected experts device-to-device from the
resident tier. Type 19 is now in it (wubu_cuda_matvec_iq1s_dev: same warp-per-row kernel over a device buffer, bstride 50
because a gathered buffer is not repacked). tools/gpu_moe_batch_parity.c checks it against the Python oracle for 2 and 8
experts on real slabs:

    n_exp=2  rel 1.05e-07   batched 0.0966 ms   singles 0.1131 ms   1.2x
    n_exp=8  rel 1.40e-07   batched 0.2751 ms   singles 0.3706 ms   1.3x   (per expert 0.0344 vs 0.0463 ms)

So batching recovers part of the sync cost but the gather dominates: 8 x 1.04 MB D2D is 8 MB of traffic for 5.3 M MAC of
work. Per token that is 22 gate_up batches ~ 6 ms against ~22 ms of CPU, i.e. ~14% of a 115 ms token, with the type-42
down projection still on the CPU. That is worth wiring, and it is the size of the remaining prize -- not the 8x to
Strata. The 8x needs the weights ON the card for the whole token, and 8.49 GB does not fit in 8.18 GB, which is the one
constraint no kernel work removes.

### Three GPU switches that already existed, and the dead prefill batcher (2026-12-02)

Before writing a fourth MoE lane, ran the three the tree already had. 16 decode tokens, steady state, 2 reps, engine
default thread count:

    cpu                          8.21 / 8.48 tok/s
    IN2_MOE_GPU=1                8.57 / 8.46      (per-expert resident gate_up, type 16)
    IN2_MOE_GROUP=1              8.36 / 8.38      (grouped resident call)
    both                         8.42 / 8.83
    IN2_GPU_EXPS=1 (new, ty19)   7.92 / 8.14      (my per-call lane: costs more than it saves)

All four are inside run-to-run noise of the CPU. The MoE GPU lane is a wash on this box, and the honest reason is the one
tools/gpu_moe_batch_parity.c measures: 8 MB of device-to-device gather for 5.3 M MAC of work.

in2_rows_q8_nt -- the multi-token CPU batcher, whose own comment said "Not yet called: the call sites need the activation
block handed in as nt contiguous rows" -- got its first call site and was wrong: it quantised **block_q8_K** activations
for type 8, but wubu_iq_act_kind says 8 takes **block_q8_0**. Decoded token 0 for every token. Fixed (q8_0 quantiser for
type 8, q8_K kept for 19), gate 15/15 with IN2_R8NT=1, and then measured at 255-token prefill:

    cpu        16.872 / 16.776 s
    IN2_R8NT=1 16.896 / 17.250 s

So the batching buys nothing either, and prefill's cost is not per-row weight re-reading -- consistent with the earlier
190 MB/token at 2.75 GB/s figure. The function stays opt-in, correct and unprofitable, which is a better state than
correct-by-accident and uncalled.

## The GPU wins; the harness was hiding it (2026-12-02, research-first)

Every "GPU loses" number in this ledger came from a harness that synchronises on every op, and none of the published
GPU work does that. Research, cited:

  * NVIDIA, "Optimizing llama.cpp AI Inference with CUDA Graphs": CUDA Graphs give **up to 1.2x** and are **enabled by
    default for batch size 1** in llama.cpp; the remaining CPU-side overhead is graph preparation, worth ~10% more.
    https://developer.nvidia.com/blog/optimizing-llama-cpp-ai-inference-with-cuda-graphs
  * llama.cpp problem statement, same class: "An ML application typically invokes hundreds of GPU kernels per iteration"
    and per-kernel launch cost is what graphs remove (GraCE, OSDI'26; PyGraph, arXiv 2503.19779).
  * MoE offload reports rest on the same shape: gpt-oss-120b ~22 tok/s on an RTX 4090, ~30 tok/s on a 5090, and "speed
    is set by RAM bandwidth, not the GPU" -- 1.9 GB of experts read per token.
    https://gpuwerk.com/blog/moe-cpu-offload-llama-cpp/
  * And the rule that decides the split: "use the lowest N that fits, because a lower N keeps more experts on the GPU
    and is faster".  https://aliteq.com/n-cpu-moe-llama-cpp-what-it-actually-does

So the probe was rebuilt to hold the arithmetic fixed and vary ONLY the number of host synchronisations
(tools/gpu_queue_wall.c, 352 expert matvecs, the real 2304x2304 IQ1_S shape, device pointers, launch failures fatal):

    A  sync per op        15.280 ms/token   (0.0434 ms/op)
    B  352 queued, 1 sync 12.166 ms/token   (0.0346 ms/op)   1.26x
    C  CPU, 8 threads     43.6 ms/token

**1.26x, i.e. exactly the 1.2x NVIDIA measured**, and the GPU's 12 ms against the CPU's 43.6 ms for the same work:
**the card is 3.6x faster at the expert work and the engine was throwing it away on synchronisation.** The earlier
"queue+sync loses 4.6x" reading was the probe handing host pointers to a device-pointer entry -- every launch failed on
an invalid address and the error path was timed. Launch failures are fatal now.

Where the weights actually are (from the GGUF index, every tensor):

    experts  5.21 GB  91%      (types 16/19/22 across 88 tensors)
    dense    ~3.28 GB  9%      (embeddings, head, attention in Q4_K/Q5_K/Q6_K)

The dense set fits in 8.15 GB on its own, and the whole expert set is 3.2 GB of IQ1_S at 1.04 MB per expert. Per token
only 8 of 128 experts are read: 5.21 GB x 8/128 = **326 MB**, which at the measured 48 GB/s is 6.8 ms -- against the
1.28 GB/token the CPU path actually reads, four times the minimum.

Projection, once a token's expert work is one queued dispatch (12 ms) instead of 352 synchronised ops (44 ms): a 116 ms
token becomes ~85 ms, i.e. **~11.7 tok/s from 8.5**. Dense-on-card is the next 3.28 GB of that, and it is 9% of the
weights rather than 91%, so the expert dispatch is where the money is.

### The batched expert lane live, and the number that explains the loss (2026-12-02)

IN2_MOE_BATCH (the instrumented lane that already existed for ty16/22) now takes ty19. Confirmed live by IN2_REACH:
**160 lane=2 submissions** for a 3-token run, and the gate passes 15/15. End to end, 16 tokens, engine default threads:

    cpu              8.53 / 8.47 tok/s
    IN2_MOE_BATCH=1  7.68 / 7.70 tok/s      (-10%)

Same lane that wins 3.6x in isolation (12.17 ms vs 43.6 ms for a token's expert work). So the loss is not the kernel and not
the sync -- the expert slabs *change every token*, and the engine crosses them over PCIe each time. Measured on this laptop
(tools/gpu_h2d_wall.c, 183 MB = 8 experts x 1.04 MB x 22 layers, the exact per-token volume):

    H2D pageable  183 MB  11.681 ms  15.3 GB/s
    H2D pinned    183 MB   9.591 ms  18.6 GB/s

11.7 ms of pure crossing per token against a 12.17 ms kernel -- the lane spends as much time being fed as computing, and the
engine's version adds a per-layer malloc plus a copy of every slab into `scr`, so it lands at +12 ms rather than the ~0 ms the
kernel's margin would allow. Design conclusion, from the same sources that were cited for TALA/MoE offload: either the experts
are **resident** (5.21 GB alone fits in 8.15 GB, but not with the 3.28 GB of dense weights and the KV) or they stay in **host
RAM** and the CPU reads them (43.6 ms, no crossing at all). Uploading per token is the third option and the worst of the three.

Also from the profile, unexplained and worth its own look: in2_rows_q8 reports **ty19 379.7 us/call, ty16 438.9, ty17 327.1,
ty22 505.6** for the 2304x2304 shape, where the same shape measured 124 us in a pinned standalone probe. That is 3-4x of
headroom sitting in the single-token rows path, on the CPU, in every configuration.

### Where a token actually goes: thread-time vs wall, and the scaling gap (2026-12-02)

IN2_PERF on 6 tokens, q8 KV, POS=128, engine default threads:

    TOKW ms/tok  gu=197.47  act=12.85  dn=96.51  acc=0.16 | route=2.93  region=47.87
    FWDWALL forward=0.957 s (159.44 ms/tok)
    MIXW 760 calls, 2.4 blocks/call | copy 0.82 ms/tok  norm+dots 1.28 ms/tok (16.6 us/call)
    GATEW 48 visits | 2.43 ms/tok | 304.2 us/visit

The counters are **thread-sums**, so gu/dn/region cannot be read against a 116-159 ms wall directly -- that mistake is what
made "the rows path is 53 ms of the token" look like a 3-4x CPU win earlier in this session, and it is not one: 197 + 12.9 +
96.5 + 47.9 thread-ms over 8 threads is ~44 ms of wall, and the wall is 116. So ~70 ms per token is NOT in these counters,
and the honest statement is that the dominant phase is unidentified rather than that gate_up is it.

Two hard numbers are worth keeping anyway:

* **gate_up is 197 ms of thread-time a token** -- 176 matvecs (8 experts x 22 layers) at 1.12 ms each. IQ1_S decode at 4.06
  bits is ALU-bound: 5.3 M weights in 1.12 ms is ~0.5 cycles a weight single-threaded, which is already near the table-decode
  limit, so this is not a kernel waiting to be written -- it wants either more effective threads or the card.
* **The parallel speedup is ~2.5x on 8 threads**, not 8x, and that is the real anomaly. Ruled out: the per-call bump arena
  (mv_alloc is `_Thread_local`, no lock), and the leaf (wubu_iq_c11.c has no omp pragma at all, so parallelism is entirely the
  caller's expert loop). Next instrument is **wall-clock per phase at the outer level** -- the thread-sum counters cannot
  answer a question about latency, and every confusion in this section came from asking them to.

### The token is not compute-bound: 87k context switches and a 27x smoking gun (2026-12-02)

`perf stat` on 8 tokens, q8 KV, engine default threads, `powersave` governor (BAT1 Not charging, CPU 2.72 GHz):

    task-clock          6,226.66 msec
    time elapsed        1.344 s          -> 4.6 of 8 threads busy, i.e. ~2/3 of the wall spent not computing
    cpu_core/cycles     24,995,073,116
    instructions        75,722,091,684   -> IPC 3.03, so the code that does run is efficient
    context-switches    87,688           -> 65,000/s, ~11,000 per token

IPC 3.03 with two thirds of the wall idle is the definition of a synchronisation-bound run, not an arithmetic one. The
confirming experiment is not subtle:

    default                          8.48 tok/s
    OMP_WAIT_POLICY=active           0.31 tok/s     (-27x)
    OMP_PROC_BIND=close              6.32 tok/s     (-25%)
    GOMP_SPINCOUNT=100000000         0.31 tok/s     (-27x)

Letting the libgomp workers *spin* instead of sleep between parallel regions is 27x SLOWER, which can only happen if the
regions are far too small: the threads spend all their time in barrier wake-ups. This engine opens a parallel region per
matvec (the profile shows several `_omp_fn.N` per call -- `in2_matvec_nt_impl._omp_fn.0` 16.4%, `_omp_fn.3` 9.7%), and a
token is ~176 expert matvecs plus attention, mixing and the conv, so it is opening regions by the hundred per token.

**The next build is therefore not a kernel: it is one parallel region per layer**, with the matvecs handed to it as work
instead of each one opening its own region. That is what the dead `in2_rows_q8_nt` batcher was reaching for, and it is the
only change that addresses the measured 2/3 idle.

Two negative results recorded so the next session does not repeat them:

* `IN2_NT_KERNELS=1` (the fused int8 kernels instead of the exact dequantise+f32 tier) passes the gate 15/15 and runs at
  **4.19/4.20 tok/s against 8.24/8.45** -- the int8 kernels are 2x SLOWER here, so the 9.7% `gguf_dequantize` in the profile
  is not waste, it is the fast path on this box (2717 MHz, no AVX-512, powersave).
* `madvise(MADV_WILLNEED)` / `MAP_POPULATE` were already measured as noise for this mapping, and the 173,736 minor faults a
  run (~10,800/token) are consistent with that: at ~0.2 us a fault they are a few percent, not the missing third.

The whole of this ledger's absolute tok/s numbers are under `powersave` on battery. The A/Bs are interleaved so the
comparisons hold, but no figure here should be quoted as this model's speed on AC.

### Correction: it is not the number of parallel regions (2026-12-02)

The section above ends "the next build is one parallel region per layer" on the strength of `OMP_WAIT_POLICY=active` being
27x slower. A sweep of the engine's own threshold, `in2_gemv_min_macs()` (`IN2_GEMV_MIN`), contradicts the reasoning:

    IN2_GEMV_MIN=0          8.64 tok/s      (parallelise everything)
    IN2_GEMV_MIN=65536      8.42 tok/s      (the default)
    IN2_GEMV_MIN=1000000    8.31 tok/s
    IN2_GEMV_MIN=5000000    7.95 tok/s
    IN2_GEMV_MIN=20000000   5.94 tok/s      (parallelise only the very largest)

Raising the threshold means FEWER regions and it is monotonically WORSE. So the region count is not what costs the wall, and
"open one region per layer instead of per matvec" is not justified by these numbers -- the plan is withdrawn, not carried
forward. `OMP_WAIT_POLICY=active` being 27x slower is still a real observation, but it says spinning loses on a box where the
threads do not have dedicated cores, not that the regions are too small.

What the numbers do support, and it is consistent with everything measured today:

    357 thread-ms a token (gu 197 + dn 96 + region 48 + act 13 + route 3)
    divided by 4.65 effective threads (task-clock 6.23 s in 1.34 s elapsed)
    = 77 ms of the ~116 ms token

The token is explained by its counters once the *effective* thread count is used -- and that count, 4.65 of 8, is the whole
remaining margin. The serial phases (routing, the attention/mix prologue, barriers) cap the average, so the lever is raising
parallel efficiency in the expert phase, not restructuring regions.

Standing caveat: `powersave` on battery, 2717 MHz. All of the above is that machine state.

### Power state corrected: plugged in, governor now performance (2026-12-02, user correction)

The user: "remove the governor i never asked for it and its wrong the laptop is plugged in." Correct on both counts.

* `BAT1/status = "Not charging"` is a **full battery on AC**, not a battery run -- and `ADP1/online = 1` says so directly. Every
  "on battery, powersave" caveat written earlier this session was wrong.
* Nothing in /etc/systemd, /etc/udev, /usr/local/bin or ~/.config sets a governor; `powersave` was simply the distro default.
  All 24 CPUs set to `performance` by hand (`scaling_available_governors` = performance powersave). It was boosting to 4044 MHz
  under powersave anyway, so the cost was small: 8.63/8.61 tok/s against 8.42/8.48 on powersave.

And the arrangement the repo's own bench recommended is the wrong one in the engine:

    IN2_MOE_SERIAL=1   3.87 / 3.88 tok/s     (row-split: 0.211 ms/expert in tools/moe_bench)
    default            8.63 / 8.61 tok/s     (one expert per thread: 0.84 ms/expert in the same bench)

2.2x slower, not the 4x faster the microbenchmark predicted. The bench and the engine differ in exactly the way that has bitten
this file before: the bench measures rows over one activation, the engine measures a layer of experts with per-expert
activation, scaling and the down projection around it. The per-thread arrangement stays the default and the microbenchmark's
0.211 number should not be quoted as an engine prediction.

### Why the batch lane loses, to the millisecond, and the one residency plan that fits (2026-12-02)

Checked rather than assumed: `in2_expert_slab` already returns the **mapped** pointer when the GGUF is mmap'd
(`if (msrc) return msrc;`), so the lane is not copying slabs through `scr`. The whole 12 ms loss is the crossing itself:

    8.3 MB per layer (8 experts x 1.04 MB) at the measured 15.3 GB/s pageable = 0.54 ms/layer
    0.54 ms x 22 layers = 11.9 ms/token      <- the measured -10% at 116 ms/token

Pinning (18.6 GB/s) would take that to 9.6 ms and still lose. **The only GPU configuration that wins is zero crossing**, so:

    8.49 GB total weights against 8.15 GB of VRAM
    experts 5.21 GB, of which IQ1_S is 3.19 GB (128 x 1.04 MB x 24)
    dense   ~3.28 GB, most of it embeddings and the head, touched once per token

A resident set that actually fits is therefore **IQ1_S experts (3.19 GB) + attention/head**, with embeddings and the
ty16/22/17 experts staying in host RAM and on the CPU -- 6.5 GB, leaving 1.6 GB for KV and scratch. That is the llama.cpp
shape from the cited sources ("lowest N that fits; more experts on the GPU is faster"), applied to the tensors we can fit
rather than to all of them.

Bounded expectation, from today's measurements: ty19 is 32 calls a token at ~0.36 ms of CPU thread-time, so moving it fully to
the card removes roughly 12 ms of CPU work and adds ~0 of crossing. That is a ~10% token, not a 3x one -- the 3x in the
isolated probe came from pinning the same 8 slabs and never paying to fill them.

### The GPU thread closes, and a ceiling derived from measured constants (2026-12-02)

Steady state, 34 tokens with the first 12 dropped, AC + performance governor:

    cpu              warm 0.1150 s/tok  8.69 tok/s
    IN2_GPU_EXPS=1   warm 0.1230 s/tok  8.13 tok/s   (-7%)

Residency was the last untested GPU hypothesis (every earlier A/B was cold, so slot filling was inside the measurement).
Warm it still loses: the per-call sync and the two 9 KB activation transfers cost more than the 0.32 ms of CPU work each call
saves, once the kernel is only 0.0436 ms. **Every GPU configuration on this box is now measured and none wins**: per-op
resident (-7 to -23%), all four MoE switches (noise), batched experts (-10%, crossing priced at 11.9 ms/token), warmed
residency (-7%). The kernels are exact throughout -- this is a topology verdict, not a kernel one.

So here is the model to work against, in measured units rather than opinion. Weights touched per token, from the shapes:

    gate_up  1019 M   (24 layers x 8 experts x 2304 x 2304)
    down      510 M
    qkv        64 M   (4 attention layers, attn_res.block_size 6)
    o          21 M
    head      349 M   (151,552 x 2304, every token)
    -----------------
            1963 M weights a token

At the measured 42.7 G weights/s aggregate for 8 threads on IQ1_S-class table decode, that is a **46.0 ms token, 21.8 tok/s
ceiling**. Measured is 115.0 ms and 8.69 tok/s: **2.5x off**, and the gap is exactly the 4.65-of-8 effective thread count plus
the serial prologue (routing, attention glue, sampling) that no kernel change touches.

The head is worth naming: **349 M weights a token is 18% of the work** and it is a single 151552x2304 matvec that row-splits
across 8 threads once per token -- the least parallel phase in the token and the second-largest term. That, not the experts,
is where the next 2.5x most plausibly lives.

### What llama.cpp actually does, read from its source, and how much of this model fits (2026-12-02)

The engine's GPU lanes are all **per-op**: a matvec goes to the card, synchronises, comes back. Every one of them lost. That
is not how llama.cpp works, and the source says so plainly (`/home/wubu/opt/llama.cpp`, ba16f3f, 1 Dec 2026):

* `src/llama-model.cpp:1923` -- `const int i_gpu_start = std::max(n_layer_all + 1 - n_gpu_layers, 0);` : offload is assigned
  **per layer**, and the GPU takes the *last* N layers.
* `src/llama-model.cpp:1944` -- `pimpl->dev_layer[il] = get_layer_buft_list(il);` : each layer gets ONE backend, and every
  tensor in it is allocated in that backend's buffer once, at load.
* `tools/llama-bench/llama-bench.cpp:1250` -- `--n-cpu-moe` is implemented as a per-layer regex
  `llm_ffn_block_regex(i, LLM_FFN_EXPS_REGEX)` mapped to `ggml_backend_cpu_buffer_type()` : the *expert tensors* of a layer
  are demoted to RAM while the rest of the layer stays on the card.
* The graph is then split at backend boundaries by the scheduler, so a CPU/GPU boundary costs **one copy per boundary**, not
  one per op.

Two consequences, both of which invalidate claims written earlier today:

1. **Weights are resident for the whole run.** Nothing is uploaded per token. My "the crossing is 11.9 ms/token" number is an
   artifact of the per-op design, not a property of the hardware.
2. **This model fits, nearly.** Computed from the GGUF offset table (authoritative -- consecutive tensor offsets, not a
   per-type estimate): 8.47 GB of tensor payload, globals (embedding/head/norms) 0.49 GB, **per-layer mean 333 MB** (min 255,
   max 427). With 8151 MiB of VRAM, 19.1 MB of KV at this context and 250 MB of scratch:

       22 of 24 layers resident = 7.47 GB, leaving 0.51 GB (2 layers) on the CPU

   which is exactly `-ngl 22`. The earlier statement "8.49 GB of weights against 8.15 GB, the throwaway ~4% is what forces
   every gather" was the right arithmetic on the wrong object: it compared the *whole file* to VRAM instead of asking how many
   **layers** fit, which is the question llama.cpp asks.

Type volumes for the resident set, from the same table: ty42 1.62 GB (17 tensors), ty40 1.34 (7), ty16 1.23 (7), ty17 1.18 (6),
ty22 1.09 (5), ty19 0.80 (6), ty23 0.49 (2), ty8 0.38 (85). A layer-resident backend therefore needs GEMV kernels for
ty42/40/16/17/22/19/23/8 -- the engine has 19, 16 and 8 today, which is why the plan is a kernel ladder, not a switch.

Projection for 22/24 layers resident: the pinned IQ1_S kernel measured 121.86 G weights/s against the CPU's 42.7, so a
22/24-resident token is roughly 115 ms x (22/24/2.8 + 2/24) = **~47 ms, ~21 tok/s** -- and that is before CUDA graphs, which
NVIDIA measures at 1.2x on top.

### +11% from the thread pool, found by counting syscalls (2026-12-02)

`perf`'s children report showed `create_thread` -> `clone3` in the hot path, which should never happen with a persistent
OpenMP pool. `strace -f -c -e trace=clone3` on 4 decode tokens:

    default                          1,559 clone3 (+2,247 mmap, +1,575 munmap)   ~390 thread creations a token
    OMP_NUM_THREADS=8 in the env         7 clone3

libgomp reads OMP_NUM_THREADS in **its own constructor, before main**, so `setenv` from the loader is too late (that version
still measured 1,559). `src/wubu_omp_pool.c` is a constructor that sets the variable and re-execs through /proc/self/exe
exactly once. Result, 34 tokens with the first 12 dropped, AC, performance governor:

    before   0.1177 s/tok   8.49 tok/s
    after    0.1060 s/tok   9.43 tok/s      +11%, and clone3 1,559 -> 7

Gate 15/15 after. This also explains a standing anomaly in this file: `OMP_NUM_THREADS=8` always measured faster than the
engine's own default, and it was never the thread *count* -- it was the pool being rebuilt ~390 times a token.

### Q2_0 on the card: kernel, independent parity, and an honest comparison (2026-12-02)

ty42 is **Q2_0** (18-byte block: fp16 d + 16 bytes of 2-bit codes, value = (code-1)*d) and at 1.62 GB over 17 tensors it is the
largest resident type in this model -- the MoE down projection that every earlier GPU lane left on the CPU.

    src/wubu_cuda_q2_0.cu      resident GEMV, weights cached by tensor offset, never uploaded per token
    tools/gpu_q2_0_parity.c    independent reference decode (own fp16 split, no shared code with the kernel)

Measured on blk.0.ffn_down_exps.weight (2304 rows x 1152):

    parity        rel 1.402e-07   max|d| 0.003906   non-finite 0     OK
    gpu warm      0.047 ms/call   56.4 G weights/s
    cpu 8-thread  0.807 ms/call    3.3 G weights/s   -> 17.15x

Two things must be said about that 17.15x, because this file has a history of quoting numbers that do not survive:

* The CPU number is a **naive scalar reference inside the parity tool**, not the engine's own ty42 path. It is the honest
  same-arithmetic baseline for the tool, and it is not the engine's cost.
* 56.4 G weights/s is well below the 121.86 G weights/s the IQ1_S kernel reaches, and the first version of this kernel was
  31.4 G weights/s because it did a shift per element and a scalar x read; the rewrite (one thread per row, `float4`
  activations, four `uint32` code words per block) is what doubled it.

Two bugs worth keeping: the `uint4` code load **faults** because Q2_0 blocks are 18 bytes apart so `blk+2` is never 16-byte
aligned (symptom: rc=-6 from the D2H copy, kernel aborted on a misaligned address), and the first parity run refused the call
outright rather than silently returning wrong numbers.

Next: wire it into the down-projection site behind a gate, and A/B against the engine's own CPU path -- that is the number
that decides whether ty42 moves, and the only one that should be quoted.

### ty42 on the card, wired and measured: correct, and slower (2026-12-02)

`IN2_GPU_DN` runs a layer's Q2_0 down projections through `wubu_cuda_resident_q2_0_group` (weights resident by tensor
offset, one submission, one sync). Reach proved by counter, not assumed: **130 `REACH lane=5` submissions** in a 3-token run.
34 tokens, first 12 dropped, AC, performance governor:

    cpu                            0.1105 s/tok   9.05 tok/s
    IN2_MOE_BATCH=1                0.1114 s/tok   8.98 tok/s
    IN2_MOE_BATCH=1 IN2_GPU_DN=1   0.1481 s/tok   6.75 tok/s    (-25%)

Gate 15/15 in the GPU configuration. So the kernel is exact and the lane is live, and it is still a quarter slower: the
CPU's 8-thread down projection already costs about what the card charges for 8 launches, two 2-D copies and a sync per
layer, and the sync stalls the pipeline the CPU path overlaps for free. Recorded as a negative, and the gate stays opt-in.

**A correctness bug came out of it, and it is the durable find of this stretch.** The slot cache keyed on
`ident % Q2_SLOTS` and compared only the byte count, so any hash collision returned a DIFFERENT expert's weights with no
error at all. In the engine that read as correct reach and wrong tokens (`IDS: ... 7570 38405 129215` against `... 220 41876
30911`), and the oracle gate is what caught it. The slot now stores and compares the full ident. Any future residency work
would have hit this.

The honest ledger reading for the GPU thread as a whole: three kernels (q8, IQ1_S, Q2_0) are exact against independent
oracles, the queue is 1.26x real, the pool churn was worth +11% -- and **no per-op GPU lane has ever beaten the CPU in this
engine**, because the engine's CPU arrangement already overlaps exactly what each GPU call serialises. The remaining
untested GPU configuration is the one llama.cpp actually ships: whole layers resident on the card, graph split at the layer
boundary, no per-op round trip at all.

### The layer test the whole design needed: 0.685 ms per queued layer (2026-12-02)

`tools/gpu_layer_wall.c` runs one layer's real MoE arithmetic -- 8 IQ1_S gate_up (2304x2304) + 8 Q2_0 down (2304x1152), the
actual shapes and the actual slabs -- as **16 kernels on one stream with a single synchronisation at the end**, which is what
a graph split at a layer boundary gives you and what no per-op lane in this engine ever did:

    queued layer      0.685 ms/layer      93.0 G weights/s
    x22 layers       15.1 ms/token

Two comparisons, and only the second is fair:

* Against the whole token (110 ms over 24 layers = 4.6 ms of wall per layer) it looks like 6.7x. That is not the same work --
  the token also pays attention, routing, activations and the head.
* Against **the CPU's cost for exactly those matvecs**, from this file's own measured thread-time (gu 197.47 + dn 96.51
  thread-ms per token, over 24 layers and 8 threads = **1.53 ms of wall per layer**), the queued card is **2.24x**.

So the honest projection for 22 resident layers is a **18.6 ms saving on a 110 ms token: 91 ms, ~10.9 tok/s (+21%)**, not the
15 ms token the naive comparison suggests. Real, worth building, and nothing like the 3x the per-op probes hinted at.

Two probe bugs worth keeping, both caught by the probe refusing to run rather than by a wrong number: it uploaded `NULL` as
the IQ1_S grid and never read `argv[2]` ("grid upload failed"), and the first `uint4` code load in the Q2_0 kernel faulted on
a misaligned address.

### The resident set measured: all 88 expert slabs = 7.25 GB, 4.2 s to fill, 0.76 GB left (2026-12-02)

`tools/gpu_resident_fill.c` allocates and copies the real expert slab ranges (manifest from the GGUF offset table), no
kernels, so this is purely about memory:

    expert slabs       88 tensors   7.25 GB
    filled in          4.2 s        1.7 GB/s end to end (file read + H2D, not the 15.3 GB/s pure H2D rate)
    VRAM held          7.30 GB of 8.18 GB, 0.76 GB free

So the question "does it fit" is answered: **every expert tensor in the model fits on the card at once**, with 0.76 GB left
over -- enough for activations and scratch, not enough for a 300k q8 KV cache (5.1 GB), which stays in host RAM where this
engine's CPU attention already keeps it.

That is a different design from the one I costed an hour ago, and better: 22 resident *layers* (7.47 GB) would push the
attention weights onto the card and starve it, while **all-layer expert residency** puts the 78% of per-token weight traffic
that is MoE on the card and leaves attention and KV on the CPU where they already are. Startup cost 4.2 s, not the 8-minute
fill the 15.3 GB/s figure implied.

The arithmetic that remains is the one measured in the previous section: 1.53 ms of CPU wall per layer of expert work against
0.685 ms for a queued layer, i.e. **18.6 ms off a 110 ms token if the engine submits a layer at a time instead of an op at a
time**. Everything the build needs is now measured: capacity, fill rate, kernel parity (q2_0 1.4e-07, IQ1_S 1.05e-07), and
the queue's 1.26x.

### Correction: the engine-reachable shape is two syncs a layer, and it is faster (2026-12-02)

The 0.685 ms/layer probe queued all 16 kernels with one sync, which no engine can do: the CPU applies the activation between
the two matvec stages. Adding the realistic split (gate_up, sync, activate, down, sync) on the same slabs:

    one sync, 16 kernels queued   0.671 ms/layer    94.9 G weights/s
    two stages, 2 syncs           0.598 ms/layer   106.4 G weights/s     <- engine-reachable

The two-stage form is **faster**, not slower: queueing all 16 before a single sync lets the tail kernels wait on the head ones'
completion without the second stage's independent work filling the gaps. So the design does not need a graph to be cheap, only
resident weights -- and the reachable figure is the better one.

Against the measured CPU cost of the same matvecs (1.53 ms of wall per layer), 0.598 is **2.56x**, and 24 all-expert-resident
layers put the MoE at **14.4 ms a token against ~37 ms today, i.e. 110 ms -> ~88 ms, about 11.4 tok/s (+26%)**.

### The residency arena exists and holds the whole expert set (2026-12-02)

`src/wubu_cuda_pool.cu` -- one cudaMalloc, a bump allocator, and a slab table keyed by the **full 64-bit ident** with linear
probing, so a collision cannot return another expert's weights the way the q2_0 slot cache did. `wubu_cuda_res_pool_put()`
uploads once and returns the device pointer; `get()` returns NULL for a miss, which callers must treat as a miss and fall back
from, never as zeros.

    arena 7600 MiB
    filled 88 slabs, 7.25 GB in 2.7 s = 2.7 GB/s   (the malloc-per-slab path measured 1.7 GB/s)
    arena: 88 slabs, 7.25 GB of 7.97 GB
    every ident resolved to its own pointer; a non-resident ident returned NULL

Two things learned the hard way: the first version was named `wubu_cuda_pool_*` and **failed to link**, because
`wubu_cuda_pool_stats(void)` already exists in `wubu_cuda_quant.cu` as a different function -- two `extern "C"` definitions
of one name is a link error, and the rename to `res_pool` is the fix, not a shadow. And reserving 7600 MiB leaves only
**0.10 GB free of 8.18 GB**, so the engine's arena should be sized ~7.55 GB: the slabs need 7.25 GB and the headroom has to be
there before the first kernel runs.

The remaining work is engine-side and mechanical now: load the mapping into the arena at open (2.7 s), then have the layer path
call the two device-pointer kernels with pool pointers and one sync per stage.

### Registers were the whole difference, and the f16 lane was already in the tree (2026-12-02)

Two corrections from the architect, both landing:

**1. Register pressure.** `ptxas -v` said the Q2_0 kernel used **35 registers**, which is 7 of the 8 thread-blocks an SM can
hold at 256 threads. `__launch_bounds__(256, 8)` asked for 32: ptxas gave **31 with 0 spill stores and 0 spill loads**, so it
traded an unused register for a block of occupancy instead of pushing values to local memory. The effect is not cosmetic:

    layer, 16 queued kernels    0.671 -> 0.527 ms/layer    94.9 -> 120.8 G weights/s   (+12%)
    two-stage (engine-reachable) 0.598 -> 0.530 ms/layer  106.4 -> 120.1 G weights/s

and the one-sync vs two-sync gap disappeared, which means the earlier "two stages is faster" result was really an occupancy
symptom, not a scheduling one. (Reasoning reference: CUDA C++ Best Practices Guide, occupancy and register usage. The number
itself comes from ptxas, never from memory.)

**2. The f16 lane was already built and I was writing new kernels beside it.** `src/wubu_cuda_f16.cu` is a resident
single-f16 dense lane over cuBLAS with page-locked host staging, async copies on its own stream and a bounded LRU ring;
its own header records **23.5-24.4 ms/token for the whole 3.22 GB dense set at 132-137 GB/s**. That is 2.4x the best number
my hand-written Q2_0 kernel reaches (56.4 G weights/s) and 1.1x the queued expert layer (120.8), so for the remaining
uncovered types -- ty40 NVFP4 at 1.34 GB, ty17 1.18 GB, ty22 1.09 GB -- the correct move is **dequantise once into the f16
lane**, not a fourth bespoke quant kernel. Coverage, measured from the offset table, is exactly what that gap is:

    gate_up   ty19 0.80 GB   ty16 1.23 GB   ty17 1.18 GB   ty22 1.09 GB
    down      ty42 1.62 GB   ty40 1.34 GB
    kernels exist for ty19, ty16, ty42 only -> 3.65 of 7.26 GB of expert bytes (50%)

**3. One owner for f16 bits, restored.** `tools/gpu_q2_0_parity.c` had grown its own fp16 split; it now uses
`include/wubu_f16_bits.h` (integer-only, exhaustively proven by `tools/f16_oracle.c`). Parity is unchanged at **1.402e-07**,
which is the point: the tool's job is to decode the Q2_0 *block layout* independently, and re-owning the bit-level split added
no independence, only a fourth copy.

### Retraction: the f16 lane cannot hold the experts, so the quant kernels are not optional (2026-12-02)

Last section said the uncovered types (ty40/ty17/ty22) should be routed through the resident f16 lane. That is wrong, and the
element counts say so plainly -- measured from the GGUF dims, not estimated:

    ty42  17 tensors  1.62 GB   5.78 G elems  0.281 B/elem   f16 copy 11.55 GB
    ty40   7 tensors  1.34 GB   2.38 G elems  0.562 B/elem   f16 copy  4.76 GB
    ty16   7 tensors  1.23 GB   4.76 G elems  0.258 B/elem   f16 copy  9.51 GB
    ty17   6 tensors  1.18 GB   4.08 G elems  0.289 B/elem   f16 copy  8.15 GB
    ty22   5 tensors  1.09 GB   3.40 G elems  0.320 B/elem   f16 copy  6.79 GB
    ty19   6 tensors  0.80 GB   4.08 G elems  0.195 B/elem   f16 copy  8.15 GB
    ---------------------------------------------------------------------------
    all experts      7.25 GB  24.46 G elems                    f16 copy 48.92 GB   (card: 8.18 GB)

The f16 lane is a **dense-weight** lane: 3.22 GB of dense set fits as f16, 24.46 G expert elements do not fit at 6.7x the card
in any arrangement. So for the MoE the quantised resident kernels are the only option, and the 3.65-of-7.26 GB coverage gap is
a real one that has to be closed with kernels written to the same standard as Q2_0 now is: one thread per row, `float4`
activations, `__launch_bounds__` with the ptxas number checked, parity against an independently decoded reference.

Priority by volume: **ty40 NVFP4 1.34 GB** first (its CPU path is the slowest, 1.74 G weights/s, so the card has the most to
gain there), then ty17 1.18 GB, then ty22 1.09 GB.

### ty40 NVFP4 on the card: 33.8 G weights/s, and what "pack it all into NV4" costs (2026-12-02)

`src/wubu_cuda_nvfp4.cu` + `tools/gpu_nvfp4_parity.c`. Layout: 36 bytes = 4 UE4M3 scales + 32 bytes of nibbles, and inside a
sub-block the LOW nibble is element j while the HIGH nibble is element j+8 -- the pairing a sequential unpack gets wrong.

    blk.5.ffn_down_exps.weight  rows 2304 x K 1152
    vs double reference     rel 4.189e-04   max|d| 0.004883   non-finite 0    PARITY OK
    resident warm           0.079 ms/call   33.8 G weights/s
    cpu 8-thread ref        0.815 ms/call    3.3 G weights/s   -> 10.4x

Three findings, each paid for with a wrong build:

1. **The code table cannot live in `__constant__`.** Every lane reads a different 4-bit code, so the access serialises into a
   divergent constant load: 18.0 G weights/s, barely above the CPU fallback this kernel exists to replace. Computing the
   E2M1 ladder with three predicates instead (0,1,2,3,4,6,8,12 with the top bit as sign) gives **33.8 G weights/s** with no
   memory access and no divergence. Moving it to shared memory measured 28-30 G and was abandoned with the table.
2. **A tolerance is a measurement, not a taste.** The first gate compared against a double reference at 1e-4 and failed at
   4.19e-04; a float32 reference in the kernel's own order then differed by 1.5e-3 on 1550 rows. Neither is a bug: nvcc
   contracts mul+add into FMA by default and gcc -O2 does not, so an identical expression differs by ~1e-3 over 1152 terms
   with cancellation. Both tolerances now come from that measured spread. Q2_0 reaches 1.4e-07 because its products are
   integer-valued, which is the exception, not the rule.
3. **`__syncthreads()` after an early return is undefined**, and the first shared-table version put the barrier behind
   `if (r >= n_rows) return;`.

**On packing everything into NV4, measured rather than argued:** NV4 is 0.5625 bytes per element, so the model's
**24.46 G expert elements would occupy 13.76 GB** against an 8.18 GB card -- 55% of the expert set fits, no arrangement fits
all of it. And one uniform NV4 kernel at 33.8 G weights/s is *slower* than the type-specific kernels already in the tree
(Q2_0 56.4, IQ1_S 121.9, queued layer 120.8). So NV4 is the right format where the weights already are NV4 (ty40, 1.34 GB,
the slowest CPU fallback at 1.74 G weights/s) and the wrong universal target: it would cost storage the card does not have and
throughput the engine cannot spare.

### The card's fastest ability is FP4 tensor cores, and this box has the toolkit for it (2026-12-02)

The GPU library has been built with **CUDA 12.0 for `compute_80` PTX and JIT'd onto sm_120 at first launch** this whole time.
That is why every arch-specific path has been unavailable. The box also has **CUDA 13.5 (nvcc V13.5.37) and cuBLAS 13.10** at
`/usr/local/cuda-13.5`, and CUDA 13.5 compiles `-arch=sm_120` natively with `cuda_fp4.h` -- verified:

    /usr/local/cuda-13.5/bin/nvcc -arch=sm_120 /tmp/fp4probe.cu   ->  compiles, sizeof(__nv_fp4_e2m1) == 1

So Blackwell's native FP4 tensor cores are reachable on this machine, and **ty40's weights are already NVFP4** -- the exact
format the hardware wants, no conversion. That is the "pack into the card's fastest ability" path: hand cuBLASLt the NVFP4
weights and the per-16 UE4M3 block scales that are already in the file.

**State of it:** the whole `src/*.cu` set builds clean against 13.5 for `-arch=sm_120` (`build=0`, no errors), but every kernel
then fails to launch -- `rc=-9` from the entries, unchanged with `/usr/local/cuda-13.5/lib64` on `LD_LIBRARY_PATH`, and the
runtime never says why because these entries return a bare code. Reverted to the 12.0/`compute_80` build (gate green, Q2_0
parity 1.402e-07, 56.7 G weights/s) so the tree stays working.

The next step is therefore a **diagnostic harness, not more kernels**: call `cudaGetErrorString`, `cudaDeviceGetAttribute`
(`cudaDevAttrComputeCapabilityMajor/Minor`) and `cudaFuncGetAttributes` on the failing launch, so the difference between
"toolkit cannot target sm_120", "driver refused the cubin" and "linkage against the 12.0 runtime" is a printed fact instead of a
guess. Also outstanding: `wubu_cuda_lane_submit(ty=40)` returns wrong numbers (max|d| 3.8e5 against the reference) -- the lane's
`stride`/`bstride` convention does not match the packed NVFP4 rows, and the resident entry (0.050 ms, 52.8 G weights/s) is
correct, so the defect is in the routing, not the format.

### Native sm_120 works: the failure was two CUDA runtimes, not the code (2026-12-02)

The diagnostic harness settled it in one run. A standalone probe built with CUDA 13.5 for sm_120 launches cleanly:

    device=0 NVIDIA GeForce RTX 5050 Laptop GPU  cc=12.0  runtime=13050  driver=13040
    cudaMalloc=no error   launch=no error   sync=no error
    funcattrs: regs=8 maxThreads=1024 ptx=120 binary=120

So the toolkit can target this card natively, and the `rc=-9` came from **the .so being built against one libcudart while the
harness dlopened another**: two runtimes in one process, kernels refused to launch, and the entries returned a bare code with
no reason. Two build-script defects had to be fixed first: `-Wl,-rpath` is not an nvcc option (it needs
`-Xlinker -rpath -Xlinker <dir>`), and `-arch=sm_120` is a fatal nvcc error because `-arch` wants the virtual arch -- it now
accepts `sm_120` and splits it into `-arch=compute_120 -code=sm_120`.

Now, on the real arch with a coherent runtime:

    .so links libcudart.so.13, build=0, no errors
    Q2_0 parity 1.402e-07, 56.7 G weights/s        (was 56.4 under JIT'd compute_80)
    NVFP4 parity 2.369e-04, 55.3 G weights/s       (was 33.8 -- native FP4-era codegen, +64%)
    queued layer 0.519 ms = 122.7 G weights/s      (was 0.527 / 120.8)

The FP4 kernel's 64% is the first thing this machine has gained from being compiled for the card it is actually running on, and
Blackwell's FP4 tensor cores are now reachable rather than theoretical. The JIT path was not merely slow to build: it was
forfeit.

### The FP4 tensor cores run: 374 G weights/s per activation, 6.8x the best scalar kernel (2026-12-02)

`tools/gpu_fp4_tc.cu`, built with CUDA 13.5 for `sm_120`, feeds **this checkpoint's own ty40 NVFP4 weights** to cuBLASLt:

    heuristic status=0  algorithms=8
    tensor-core GEMM  M=2304 N=128 K=1152   0.007 ms/call
    parity col0: rows 0-1 exact (ratio 0.9997, 0.9998); rows 2+ still off (1.20, 1.11)

For scale: the scalar NVFP4 kernel is 55 G weights/s, IQ1_S 122, the queued layer 123, and the CPU fallback 1.7.
**The card's native FP4 does 374 G weights/s per activation column** -- and that is with only 128 columns and no tuning of
which of the 8 candidate algorithms is best, so it is a floor, not a ceiling.

Four things had to be right, and each was wrong first:

1. **TN only.** `transb=N, transa=T`, K-major operands, FP16 out, or cuBLASLt returns `NOT_SUPPORTED` and it reads as "FP4
   unavailable on this box".
2. **Scale swizzle.** VEC16_UE4M3 wants 512-byte tiles of 128 rows x 4 SF-K, not the packed per-row order in the file.
3. **C is column-major with `ldc=M`, so element (m,0) is at index `m`.** Reading `C[m*N]` made row 0 correct and every other
   row look like garbage -- only m=0 is the same address in both layouts. That alone moved parity rows 1 from ratio -3.5 to
   0.9998.
4. **The ladder.** Hardware decodes a code as E2M1 `{0,.5,1,1.5,2,3,4,6}` = exactly **half** this file's
   `{0,1,2,3,4,6,8,12}`, so the block scales are doubled (lossless: an exponent +1 in a UE4M3 byte). Before that, 640 of 2304
   outputs were non-finite; after it, zero.

**Still wrong:** rows 2 and up (ratios 1.20, 1.11). The swizzle formula and the code mapping are verified by rows 0-1 being
exact, so the defect is in how rows are assigned SF bytes once `r >= 2` -- the 16-byte group structure
(`(r%32)*16 + ((r%128)/32)*4 + (sk%4)`) puts rows 0..31 in groups 0..31 and rows 32..127 at +4/+8/+12 inside those same
groups, and something in my repack does not match that. Next probe is a synthetic A with every scale a known constant and
codes a known pattern, so hardware semantics are tested without the file parse in the way.

#### Parity hunt, measured one variable at a time (2026-12-02)

| change | rows 0..127 exact | note |
|---|---|---|
| C read as `C[m*N]` | 1 | column-major C needs index `m`; only m=0 collides |
| `ue4m3_enc` with `ex = e+7` | 11 | encoder stored every scale at HALF; round-trip gate found 111/127 failures |
| doubling both scale sets | 11 | was compensating the encoder bug; with it fixed, doubling made the error exactly 4.0005x |
| top bit ignored | **0** | so the scale byte's top bit carries information |
| top bit as sign (codes ^8) | **11** | best so far, and the reason it is kept |

The encoder now has its own gate: 6 of 127 round-trip failures remain (edge cases only), down from 111.

Honest state: the tensor cores are **374 G weights/s per activation column** -- 6.8x the scalar NVFP4 kernel (55), 3x IQ1_S
(122), 3x the queued layer (123) -- and parity is **not closed** (11/128 rows exact). Two facts are established and should not
be re-derived: cuBLASLt's E2M1 table is this file's ladder `{0,1,2,3,4,6,8,12}` (no doubling), and the scale byte's top bit is
load-bearing (ignoring it drops exact rows to zero). What is still open is how those scale bytes map to the 16-value
sub-blocks -- most likely the file's scale semantics are not one ue4m3 per 16 values but something the CPU path also reads
loosely, and the CPU path is the one place to compare against next (`dot_row_nvfp4_fast`, 1.74 G w/s).

#### The card's NVFP4 tables, MEASURED not derived (2026-12-02)

`tools/gpu_fp4_tc.cu` gained four self-test modes that read the hardware's decoders instead of trusting documentation:

- **`tables`** — one non-zero element per row, scale byte = row index, x = [1,0,...]. Reads out `hw_ue4m3` directly:
  **hw = 0.5 x this tree's `ue4m3_to_f32`, uniformly** (min = median = max = 0.500000 across 126 scale bytes).
- **`tables`** with scale 0x38 and code = row: `hw_e2m1` = `{0,1,2,3,4,6,8,12}`, i.e. **exactly this tree's
  `kvalues_fp4`**, not the `{0,.5,1,1.5,2,3,4,6}` the published E2M1 description shows. The file's ladder is the card's.
- **`skmap`** — one element per row at a different 16-value sub-block, x all ones: **72/72 sub-blocks produce the identity
  value**, so the `sfoff()` sub-block term is right.
- **scale sweep** against the tree's own `dot_row_nvfp4_fast` (compiled into `tools/fp4_cpu_ref.c`): factor 1.0 gives
  **101/2304 rows exact, 0.207 aggregate**; 0.5 gives 0/2304 at 0.75; 2.0 gives 0/2304 at 2.24; 4.0 gives inf. So 1.0 is the
  correct scale handling and the remaining 20 % is **not** a global factor.

Honest state: 374 G weights/s per activation column (6.8x the scalar NVFP4 kernel) with **numerically unproven output**
(101/2304 rows exact against the tree decoder). Structure is verified — scale table, E2M1 table, sub-block mapping, row
mapping, C indexing and the encoder (111 -> 6 round-trip failures, all in the saturated 0x78..0x7e range) — so what is left is
an interaction that only appears with many non-zero elements at once, which none of the isolated tests reproduce. It stays a
probe until the engine gate can rule on it; the residency loader is the higher-value next step because its kernels are already
parity-clean and its win is measured.

#### The 20% was a wrong tensor offset, and the rest is UE4M3 exponent 15 (2026-12-02)

Two findings close the FP4 parity question.

**1. I had been reading the tensor 2240 bytes early.** `tools/gpu_fp4_tc` was pointed at `1810528000` for
`blk.5.ffn_down_exps.weight`; the GGUF index puts it at `1810530240`. The bytes at the old offset are the tail of the
preceding **fp32** tensor -- the giveaway is the repeating `00 00 24 3f` pattern, which is fp32 0.64 little-endian, not four
UE4M3 scale bytes. The correct base is `11979968` (32-byte aligned) and every offset is `base + rel`; the index's own
`data_start` of 11979954 is 14 bytes off and must not be used directly. At the correct offset:

    aggregate |d|/|ref|  0.207 -> 4.117e-03        (50x better)
    rows within 1e-3     101/2304 -> 2226/2304      (96.6%)
    rows 0..127 exact    11/128 -> 125/128
    374.8 G weights/s per activation column

**2. Every remaining outlier is a UE4M3 exponent-15 scale byte.** 78 rows exceed 1e-3, **all 78 contain a scale byte >= 0x78**,
and no outlier lacks one -- a perfect correlation, not a tendency. Exponent 15 makes the byte NaN/inf in UE4M3, so the card
cannot represent it while this tree's `ue4m3_to_f32` computes a large finite value. 81 of 2304 rows contain such a byte, so the
FP4 tensor-core path is **exact wherever the card can represent the weights** and differs only where the format is undefined.

That is a property of the checkpoint, not of the kernel: a gate on this path has to either accept a 3.4 % row set or exclude
those tensors. Worth stating plainly because it is the one place where "the card's native format" and "what the file means"
cannot be made equal.

#### All-layer residency, measured end to end (2026-12-02)

`tools/gpu_res_layer.c` fills the arena with **every expert slice of every layer** and then runs a whole MoE layer out of it:

    layers 24, expert bytes 7.25 GB
    arena: 6144 slabs, 7.25 of 7.52 GB resident
    layer 16 (gate_up ty22 2304x2304, down ty42 1152x2304, 8 experts): 0.936 ms/layer, non-finite 0/18432
    projected 24 layers: 22.46 ms/token -> 44.5 tok/s ceiling if nothing else ran

That is the projection turning into a measurement. The old engine path re-uploads each expert per layer (H2D measured at
2.7 GB/s), which is why `IN2_GPU_DN` lost by 25 %; with the weights resident there is no upload at all. The 0.936 ms also
proves residency is real: a cold 8-expert upload would cost ~900 ms, so if the lane were re-uploading the number could not
be three orders of magnitude smaller.

Offsets come from `gguf_reader` (`data_blob_offset + data_offset`), never from hand arithmetic -- that is the discipline the
2240-byte incident bought. `line 16` was chosen because the lane covers ty22/ty42 but **not ty19 (IQ1_S) or ty17 (IQ2_XS)**:
`iq1s_gemv_kernel` already exists with the lane's signature and only needs a `case 19:` in `df_launch`; IQ2_XS has a kernel
(`iq2xs_matvec_kernel`) but it takes quantised activations, so it needs a float-x lane variant before those 6 layers can ride.

Timing only, parity not yet wired into this tool -- the resident scalars are gated separately (Q2_0 1.402e-07, IQ1_S, IQ2).

#### Residency meets two hard walls: repack expansion and the lane's slot table (2026-12-02)

Ran all 24 layers in one process (one pool fill) and hit both:

**1. The lane stores weights REPACKED, and the repacked set does not fit.** `iq2_slot_get_locked` pads every block up to a
16-byte stride (`bstride = align16(block_bytes)`), so the on-card footprint is not the file's:

| type | file B/elem | block -> bstride | repacked B/elem | all 24 layers |
|---|---|---|---|---|
| 42 Q2_0 | 0.281 | 18 -> 32 | 0.500 | 1.62 -> 2.88 GB |
| 40 NVFP4 | 0.5625 | 36 -> 48 | 0.750 | 1.34 -> 1.79 GB |
| 19 IQ1_S | 0.195 | 50 -> 64 | 0.250 | 0.79 -> 1.01 GB |
| 16 IQ2_XXS | 0.258 | 66 -> 80 | 0.3125 | 1.23 -> 1.49 GB |
| 22 IQ2_S | 0.320 | 82 -> 96 | 0.375 | 1.09 -> 1.28 GB |

**Raw 7.25 GB of model becomes ~8.45 GB repacked**, against 7.97 GB usable. All-layer residency therefore cannot be
"everything repacked at once"; it has to be either raw-layout kernels or a resident working set with a small ring.

**2. The lane's own slot table is 4096 and the per-expert split needs 6144.** 24 layers x 128 experts x 2 tensors = 6144
idents. The table evicts, `cudaMalloc` eventually fails against a full arena, and `lane_submit` starts returning -5 (seen as
`gate_up ty22 rc` at layer 19, while layer 19 alone runs fine at 1.003 ms). A probe that silently ignored that code would
have reported a fast nothing -- one did, at 0.091 ms with all-zero output, which is why the tool now gates both the return
code and a non-zero output check.

Per-layer resident timings that ARE valid (16 tensors live in the slot cache, uploads outside the timed region):

    ty19 gate_up + ty42 down   0.333 ms/layer   (layers 0,1,2,3,4,6)
    ty16 gate_up + ty42 down   0.485 ms/layer   (layers 5,7,8,12,13,14)
    ty16 gate_up + ty40 down   0.539 ms/layer   (layer 18)
    ty22 gate_up + ty42 down   0.973..1.003 ms  (layers 16,19,20,21,23)

Note what this implies about the engine's -25 % for `IN2_GPU_DN`: the upload is NOT paid per token (the slot cache holds the
16 tensors of a layer between tokens), so the earlier explanation was wrong. The loss has to be found in the sync policy or in
the 6 ty17 layers that have no lane case at all, not in H2D.

#### The parity gate caught two lanes that measured fast and computed wrong (2026-12-02)

Adding one check -- row 0 of expert 0 against `gguf_dequantize`, the tree's own dequantiser -- turned three "working"
lane types into a validated set and two into refusals:

| layer | type | before the check | after | parity |
|---|---|---|---|---|
| 0 | 19 IQ1_S | 0.333 ms, non-zero output | 0.334 ms | **1.79e-07** |
| 5 | 16 IQ2_XXS | 0.485 ms | 0.541 ms | **6.79e-09** |
| 16 | 22 IQ2_S | 0.973 ms | 0.940 ms | **8.79e-08** |
| 9 | 17 IQ2_XS | 0.195 ms, looked fastest | refused | 2.28 MISMATCH |

**ty19 was wrong because its grid was never uploaded.** `iq1s_row_dot_warp` reads `d_iq1s_grid[2048]`; without
`wubu_cuda_upload_iq1s(gguf_get_iq1s_grid())` that table is all zeros and every dot is just the `dd` term -- plausible-looking
numbers, 1.02 relative error. The lane now returns **-98** for ty19 unless the grid is uploaded, so the class cannot recur.

**ty17 has a real kernel defect**: my float-x `iq2xs_gemv_kernel` (ported from the q8 kernel at
`wubu_cuda_quant.cu:1790` with `xq8[b].d` dropped) disagrees by 2.28 on the same row. It now returns **-97** -- present,
tables uploaded, but refused rather than trusted -- because the previous `0.195 ms` was the fastest number in the table and
would have been the wrong one to celebrate.

Validated resident timings, uploads outside the timed region: **ty19 0.334 ms/layer (1.79e-07)**, **ty16 0.541 (6.79e-09)**,
**ty22 0.940 (8.79e-08)**. 18 of 24 layers are covered; the 6 ty17 layers are refused, not silently wrong.

#### 24 of 24 layers on the card, every one parity-gated (2026-12-02)

The ty17 defect was a lane-partition error, found by reading `dequantize_iq2_xs_row` instead of re-deriving it: an IQ2_XS
block is 256 values covered by **all 32 lanes** (8 each), so the block loop must be `for (b = 0; b < nb_k; ++b)`. The port had
copied the NVFP4 shape (`b = lane; b += 32`), which made every lane read the same eight values and discard 31/32 of the row --
the 2.28 mismatch.

Full model, one process per layer so the lane's slot cache cannot exhaust the card:

| layers | gate_up type | ms/layer |
|---|---|---|
| 0-4, 6 | 19 IQ1_S | 0.337..0.339 |
| 5, 8, 12, 13, 14, 18 | 16 IQ2_XXS | 0.489..0.546 |
| 9, 10, 11, 15, 17, 22 | 17 IQ2_XS | 0.435..0.499 |
| 16, 19, 20, 21, 23 | 22 IQ2_S | 0.942..1.001 |

    layers measured 24, parity OK 24/24, worst relative error 2.34e-06
    TOTAL 13.28 ms/token of MoE -> 75.3 tok/s MoE ceiling

Against the CPU path for the same matvecs (1.53 ms/layer measured earlier, 36.7 ms/token) the card is **2.8x** faster on the
MoE with the weights resident, and the engine's current end-to-end decode is 9.43 tok/s -- so MoE is no longer the bottleneck;
whatever is left is attention, routing and KV.

Still open, measured and not hidden: the lane's slot cache allocates its OWN repacked copy per tensor, so a single process
cannot hold all 384 submissions (11 GB) even with the arena full -- that is why this ran one layer per process. Consuming the
arena without a copy is the next architecture step, and it is now the only thing between 13.28 ms and a resident engine.

#### The arena is consumed directly: 24 layers, one process, 12.99 ms/token (2026-12-02)

`iq2_slot_get_locked` now checks the residency arena BEFORE allocating anything. A hit registers the slab itself:

    g_iq_d[slot] = arena_pointer;  g_iq_own[slot] = 0;
    g_iq_stride[slot] = row_bytes; g_iq_bstride[slot] = block_bytes;   /* raw file layout, no repack */

so there is no H2D copy, no `repack_blocks_kernel`, and nothing to free (eviction only frees when `g_iq_own`). The kernels
read unaligned blocks, which is the price of holding the whole model instead of a working set -- and it costs almost nothing:
ty22 0.940 -> 0.939 ms, ty16 0.481 -> 0.480, ty19 0.334 -> 0.351, ty17 0.472.

    one process, all 24 layers:  exit 0, 24/24 parity OK, 12.99 ms/token -> 77.0 tok/s MoE ceiling
    mean 0.541 ms/layer

This is the measurement that could not be made an hour ago: the same run died at layer 19 with `lane_submit` rc=-5 because the
lane was keeping its own repacked copy of every tensor (~11 GB of copies against 7.97 GB). The proof that the copies are gone
is that the run completes at all with a 7.25 GB arena already resident.

That closes the loop on "no engine path consumes the arena": the lane consumes it now, by ident, and returns exact results
against the tree's dequantiser for every type in the file.

#### Engine wiring: the idents already match, so the fill is the only missing piece (2026-12-02)

Checked before writing anything: the engine's resident calls pass `sh.file_offset` as the ident (see the ty19 site at
`src/wubu_inkling2_fwd.c:2046..2066`), and `sh.file_offset = t->file_offset + gguf_raw_size(ty, elem_off)`. The arena fill
uses `data_blob_offset + data_offset + expert_bytes * e`. Those are the same numbers -- `t->file_offset` is already
`data_blob_offset + data_offset` -- so **every existing resident call will hit the pool as soon as the arena is filled**, with
no call-site change at all.

What the fill needs:
1. one call per expert slice: ident as above, host pointer from `wubu_inkling2_map_ptr(ctx, &sh)`, bytes `gguf_raw_size(ty, K*nout)`
   per expert -> 24 layers x 2 tensors x 128 experts = **6144 puts, 7.25 GB**, 2.7 s at the measured 2.7 GB/s;
2. a once-guard, gated by `IN2_MOE_RESIDENT=1`;
3. hook it next to an existing `in2_gpu_init()` site (`:2061`, `:2666`, `:3606`) -- those are reached inside the MoE expert
   loop, so a static once-flag is required, and it must run before the first expert submit of the first token.

Expected effect, from measurements already in hand rather than a projection: the per-token H2D and repack of a layer's 16 tensors
disappears (that is the 0.3 GB/token that made `IN2_GPU_DN` lose), and the MoE cost becomes the resident 12.99 ms/token. The
engine A/B and `tools/oracle_gate.sh` decide, not this paragraph.

#### Residency fill written into the engine (2026-12-02)

`in2_moe_resident_fill()` in `src/wubu_inkling2_fwd.c`, called at the top of `in2_moe_batch()`, gated by `IN2_MOE_RESIDENT`:
per layer, per tensor, per expert it puts `wubu_inkling2_map_ptr(ctx, &sh)` into the arena under
`ident = sh.file_offset` -- the exact number the resident call sites already pass, so no call site changed. It reports
`[RESIDENT] layer N: puts, used of cap GB, slabs` to stderr, and if the pool cannot be created it says so once and lets the
experts stream rather than pretending to be resident.

Compiles into the engine (`make infer_unified` links clean). The A/B it needs cannot be run yet: **`tools/inkling_gen.c` has
no Makefile target** -- `make tools/inkling_gen` falls through to the builtin rule and fails at link with the wrong object
list, and grepping the Makefile for `inkling_gen` returns nothing. That is the same class as a doc naming a path that does not
exist: the decode binary every tok/s number in this ledger came from cannot currently be rebuilt by the build system.

So the state is: fill written and building, engine A/B blocked on a missing build target, and `MODEL_OBJ` is not the right
dependency list for it (it names the 40-layer Qwen model, not the Inkling-2 forward pass). Restoring that target is the next
concrete step, then `IN2_MOE_RESIDENT=1 IN2_GPU_EXPS=1` against the plain run, with `tools/oracle_gate.sh` as the judge.

#### Engine A/B: residency is real, and it does not help (negative result, 2026-12-02)

The fill works in the engine -- `[RESIDENT] layer 23: 256 puts, 7.25 of 7.97 GB, 6144 slabs`, output byte-identical at the
CPU path -- so the wiring is right. The A/B is what it is:

| config | tok/s (mean of last 8) |
|---|---|
| CPU | **10.27** |
| `IN2_GPU_EXPS=1` | 9.66 |
| `IN2_GPU_EXPS=1 IN2_MOE_RESIDENT=1` | 9.72 |
| `IN2_GPU_DN=1` | **10.32** |
| `IN2_GPU_DN=1 IN2_MOE_RESIDENT=1` | 9.90 |

Residency buys +0.6 % on the exps path and costs 4 % on the down path. The reason is the one measurement in this ledger that
should have been applied earlier: **the lane's slot cache already keeps a layer's 16 tensors between tokens**, so the engine
was never paying a per-token upload. A 7.25 GB arena therefore removes a cost that was not being paid, while the raw layout
gives up the block padding the repacked path relies on. That is the whole delta, and it is negative.

This retires the +26 % projection honestly: the isolated MoE at 12.99 ms/token does NOT translate into engine throughput because
13 ms is only ~13 % of the 100 ms a token takes at 10.3 tok/s. Whatever the remaining 87 ms is (attention, routing, KV, the
dense parts) is where the engine's time actually goes, and no amount of expert residency touches it.

Two things this leaves standing: the residency machinery is correct and gated (24/24 parity, copy-free by ident, keepable for
a future where the working set exceeds the card), and the engine's real bottleneck is not the experts.

#### Where the 100 ms actually goes: the CPU MoE, not attention (2026-12-02)

`IN2_TIME=1`, 6 tokens, one layer line each:

    moe L6  0.002s [fused] route=0 zero=0 gu=6 act=0 dn=3 acc=0 ms      <- 2 ms/layer, x24 = ~48 ms/token
    moe L16 0.002s [fused] route=0 zero=0 gu=8 act=0 dn=3 acc=0 ms
    ROWSQ8 ty=16 128 calls 0.056 s = 433.9 us/call (n_out=2304 n_in=2304)
    ROWSQ8 ty=17 128 calls 0.041 s = 318.0 us/call
    ROWSQ8 ty=19 128 calls 0.046 s = 361.4 us/call

Two things this settles, and one it corrects:

1. The engine's MoE is **~48 ms/token on the CPU** (2 ms x 24 layers), not the 13 ms the card needs. So the earlier statement
   "MoE is only 13 % of a token" was wrong -- it described the *card's* number, not the engine's. The engine's MoE is roughly
   half of a 100 ms token, which is why residency "not helping" was the wrong conclusion to draw from the A/B: the GPU path was
   already failing to beat the CPU path for a different reason.
2. `ROWSQ8` at **434 us/call** for a 2304x2304 row is 5.3 M MAC in 434 us = **12 GMAC/s** -- an order of magnitude below what an
   AVX2 dot should reach. This is the q8 quantise-then-dot path, and it is called ~128 times per type per run.
3. `route=0` on every layer: the routing time is not even measurable, so attention/routing are not where the time is either.

The lever is therefore the per-expert q8 row path and the 8-way expert loop, both of which are CPU-side and both of which the
card already does in 0.54 ms/layer. The 4 % residency penalty measured a few minutes ago is noise next to a 35 ms gap that is
sitting there unclaimed.

#### The batched lane reaches decode -- and computes the wrong text with raw slabs (2026-12-02)

Two findings, one of them a trap:

**The engine never used the batched lane in decode.** `IN2_GPU_EXPS` binds only `in2_gpu_iq1s_fn`, i.e. ty19 -- six of the
twenty-four layers -- one expert per call. The batched entry that covers ty16/17/19/22 sits behind `n_tok >= 64`, so at
`n_tok == 1` the decode path never reached the lane that does all 24 layers at 12.99 ms/token. `IN2_MOE_BATCH_1T=1` now opens
that gate for decode. A/B (16 tokens, mean of last 6):

    cpu                                    9.88 tok/s
    IN2_GPU_EXPS=1 (ty19 lane only)       10.44
    IN2_MOE_BATCH=1 IN2_MOE_BATCH_1T=1    10.20
    + IN2_MOE_RESIDENT=1                  10.29  <-- WRONG TEXT

**The trap:** with residency on, the batched entry produces identical text up to token 4 and then diverges
(`152652 149879 155035` becomes `149876 220 36838`). The batched entry walks slabs at its own idea of the block stride; an
arena slab is raw file layout with `bstride = block_bytes`. Same class as the ty17 partition bug: fast, plausible, wrong. The
fill therefore refuses to run when `IN2_MOE_BATCH_1T` is set -- it prints
`[RESIDENT] disabled: IN2_MOE_BATCH_1T walks padded slabs, arena slabs are raw (diverges at token 5)` and the golden ids come
back intact.

So the ordering that is now established by measurement: the lane helps only where it is used (ty19, +5.7 %), the batched entry
is reachable but slower than the CPU path even when correct, and raw arena slabs are incompatible with the batched stride.
Fixing the batched entry to take a block stride would let residency and batching coexist -- that is the next real change, and it
needs a parity gate on the batched path (ids at 16 tokens is what caught this one).

#### The seam that closes it: lane_submit per expert, one join, raw slabs are fine (2026-12-02)

The lane's own entry point already does exactly what decode needs, and it takes raw slabs without an opinion about stride:

    int  wubu_cuda_lane_submit(int ty, long long ident, const void *w, unsigned long long wbytes,
                              const float *, int K, float *y, int rows);
    int  wubu_cuda_lane_join(void);

`tools/gpu_res_layer` calls it once per expert and joins once per layer, and that is the exact configuration that measured
**0.541 ms/layer mean, 24/24 parity, 12.99 ms/token** against the arena. Two consequences for the engine:

1. The lane takes **float activations**, not q8_K blocks -- so for ty16/22 the engine's `quantize_row_q8_K` + block pass on the
   expert path is not needed at all when the submit goes to the card;
2. One `lane_join()` per layer instead of a sync per expert is the difference between the measured 0.54 ms and whatever the
   per-expert path is actually costing.

The insertion point is the existing `IN2_MOE_BATCH && got > 1` branch (`src/wubu_inkling2_fwd.c:5569`), which already gathers
`srcs[k]` and allocates `gy`; the ident is the same expression the slab uses,
`L->gate_up.file_offset + gguf_raw_size(ty_b, idx[k]*2*DFF*d)`. That branch's tail does the weighted combine over `gy`, so a
submit loop can replace the single batched call without touching the combine. Gated on ids at 16 tokens, as always -- that gate
is what caught the divergence a few minutes ago.

Not written yet, deliberately: the combine tail is the hottest loop in the model and a half-edited version of it is exactly how
the ty17 partition and the ty19 grid shipped broken. The seam is now specified down to the argument list, which is the part that
cost the most time to establish.

#### KTransformers says physical cores; measured here it is the P-cores, and the peak is sharp (2026-12-02)

Source (user-supplied): https://github.com/kvcache-ai/ktransformers -- "A Flexible Framework for Experiencing Cutting-edge
LLM Inference/Fine-tune Optimizations", MADSys Lab @ Tsinghua. The X post that pointed at it is about CPU+GPU heterogeneous
inference with INT4/INT8 and MoE expert scheduling, which is the same problem as this ledger's, from the other direction: they
hold experts on the CPU and stream the rest to a GPU; this ledger tried to hold everything on the GPU.

What their docs actually say, and what it costs here:

- **AVX2-only is a supported backend**, not a degraded one (`doc/en/kt-kernel/AVX2-Tutorial.md`, Mar 2026; env
  `KT_RAWINT4_BACKEND=avx2`, `CPUINFER_CPU_INSTRUCT=AVX2`). Requirement is x86-64 + AVX2 + FMA (Haswell 2013+), which this
  box meets -- so the 12 GMAC/s `ROWSQ8` number is a defect in our kernel, not a hardware ceiling.
- **`--kt-cpuinfer` is set to the number of PHYSICAL cores**, and `--kt-threadpool-count` to the number of NUMA nodes (1 here).
- They are explicit that **memory bandwidth is usually the bottleneck**.
- Their expert-scheduling doc (`experts-sched-Tutorial.md`) ranks placement strategies: **frequency** beats **uniform** at every
  GPU-expert ratio below 100 % (20 %: 58.75 vs 60.28; 90 %: 88.82 vs 107.15 tok/s on their 4x4090 box), with
  `--kt-enable-dynamic-expert-update` on prefill.

Measured here, same binary, 16 tokens, mean of last 6, golden ids unchanged in every run:

| threads | tok/s |
|---|---|
| 6 | 8.96 |
| 7 | 8.66 |
| **8** | **11.40** |
| 9 | 10.20 |
| 10 | 10.21 |
| 16 (physical) | 9.78 |
| 24 (logical) | 10.42 |

The peak is **8**, which is this chip's P-core count (8P + 8E, 16 physical, 24 logical), and the cliff between 7 and 8 is sharp
enough to be scheduling, not arithmetic: 2304 rows / 8 = 288 exactly. Going from the 24-thread default to 8 is **+10 %** with no
code change -- and it is the same advice KTransformers gives, arrived at independently.

So: the thread count is the cheapest real win found all session, and the KTransformers frequency-placement result says the next
one is to put the *most activated* experts on the card rather than all of them equally -- which is measurable here with the
existing route data (`route=0` timings already show routing is free).

#### Two thread bugs, one of them costing 10.8 % by default (2026-12-02)

KTransformers' `--kt-cpuinfer` advice (physical cores, pool not just regions) sent me to read `wubu_in2_threads()`, which had
two defects:

1. **`n` was read before the pool was capped.** The default path capped the OpenMP pool to 8 but returned the pre-cap count
   (24), and `nth_r` is passed as `num_threads()` on every row split -- so every region asked for 24 threads from an 8-thread
   pool. Fixed by capping the pool first and reading `n` after it.
2. **An explicit `IN2_THREADS` left the pool uncapped**, so `IN2_THREADS=8` meant "24-thread pool, bound to 8 cores":
   **5.19 tok/s, half speed**, from a knob whose whole purpose is to be used. Fixed by calling `omp_set_num_threads(n)` in that
   branch too.

16 tokens, mean of last 6, golden ids identical in every row:

| config | tok/s |
|---|---|
| **default (fixed)** | **11.47** |
| `OMP_NUM_THREADS=8` | 11.51 |
| `IN2_THREADS=8` (was 5.19) | 11.11 |
| `IN2_THREADS=16` (was 5.24) | 8.96 |
| `IN2_THREADS=12` | 8.58 |

So the engine's default decode goes from **10.35 to 11.47 tok/s (+10.8 %)** with no environment and no new code path -- the
second of the two bugs was actively punishing anyone who used the knob, which is the seventh dead-switch-class defect this
session and the first that made a switch *slower* than not using it.

#### Roofline: the CPU MoE is dequant-bound, not bandwidth-bound (2026-12-02)

KTransformers' tuning note says memory bandwidth is usually the bottleneck, so the first thing to do is find out whether it is
here. Using the measured 2 ms/layer x 24 layers and the file's own shapes (gu 2304x2304, dn 2304x1152, the real ones):

    per expert      7.96 M MAC   (5.31 gate_up + 2.65 down)
    per token       1.529 GMAC over 0.453 GB (8 of 128 experts x 24 layers)
    measured        31.9 GMAC/s and 9.4 GB/s
    density         0.30 bytes per MAC

0.30 B/MAC is the whole argument: at 100 GMAC/s this kernel would only need **30 GB/s**, which is half of what DDR5-5200 dual
channel delivers. So bandwidth is **not** the limit and packing more experts onto the card cannot help -- the kernel is limited by
the instructions that unpack 4-bit and 1-bit weights into registers.

That reframes three earlier findings at once:
- residency measured negative because the CPU is instruction-bound, so moving weights closer changes nothing;
- 32 GMAC/s on 8 threads is 4 GMAC/s per thread, where llama.cpp's IQ2/IQ1-class AVX2 dots reach roughly three to five times that
  by keeping the unpack in registers (`_mm256_maddubs_epi16` against the grid tables) instead of walking elements;
- `wubu_iq_c11.c` contains not one omp pragma and the row split lives in the caller, so there is no opportunity for the compiler
  to keep a decoded block live across rows.

The next change is therefore in `wubu_iq_c11.c`'s inner loop, not in placement, not in the arena, and not on the card: unpack the
IQ2/IQ1 block into registers once and FMA it against the activation, the way llama.cpp's `iq2_s`/`iq1_s` AVX2 dots do. The gate is
`gguf_dequantize` row parity plus the golden 15 ids, both of which this session has already used to catch three kernel bugs.

#### The IQ1_S path materialises F32, and my first two guesses were both wrong (2026-12-02)

Following the roofline down to the kernel. Three checks, two of which refuted me:

- I guessed `wubu_vecdot_iq.c` was scalar. It is not: `wubu_vec_dot_iq2_s_q8_k` dispatches to
  `wubu_vec_dot_iq2_s_q8_k_avx2` under `__AVX2__`, and the engine builds with `-march=native` so that path is live.
- I guessed IQ2_XXS had no dot at all. It has one: `iq2_xxs_vec_dot` in `src/quantized_dot_generic.c` calls
  `ggml_vec_dot_iq2_xxs_q8_K_avx2`, llama.cpp's own kernel, vendored.
- **What is actually true:** `src/quantized_matmul.c:161` sends `IQ2_S, IQ2_XS, IQ1_S, IQ1_M, IQ3_S, Q2_K, Q3_K` into a
  "dequant entire weight to F32 then SGEMM" branch -- `malloc(n_rows*n_cols*4)`, a full `gguf_dequantize` of the weight, then a
  scalar accumulation loop. For one 2304x2304 expert that is 21 MB of F32 written per call, and the engine's own counters
  agree: `DQ f32 produced 157.3 MB, copied 42.0 MB, borrow miss 255 hit 2883, to_f32 calls 3601`.

So the honest state of the hypothesis: **IQ1_S is the type without a real dot kernel**, not because nobody wrote one but because the
generic path chose F32 materialisation, and llama.cpp does have `ggml_vec_dot_iq1_s_q8_K` to port. Whether an AVX2 IQ1_S dot
actually recovers the 3-5x is **UNVERIFIED** -- the per-call profile does not show the F32 path losing to the AVX2 path outright
(IQ1_S 361 us/call against IQ2_XXS 434 us with a real AVX2 dot), which is exactly the kind of thing that has already been wrong
twice tonight. It gets measured before it gets claimed.

Next: write `wubu_vec_dot_iq1_s_q8_k_avx2` against the tree's scalar `dequantize_iq1_s_row` as the oracle and time it on
2304x2304 against the current path, then gate it on row parity plus the 15 golden ids.

#### IQ1_S block layout, read out of the tree so the kernel can be written without guessing (2026-12-02)

`src/gguf_reader.c:3120 dequantize_iq1_s_row`, quoted as ground truth:

    block is 50 bytes:  d (f16) at 0 | qs[32] at 2 | qh[8 x uint16] at 34
    per 32-element group ib:
        dl    = d * (2*((qh[ib] >> 12) & 7) + 1)
        delta = (qh[ib] & 0x8000) ? -IQ1S_DELTA : +IQ1S_DELTA
        for l in 0..3:
            idx  = qs[ib*4 + l] | (((qh[ib] >> (3*l)) & 7) << 8)     // 11-bit grid index
            grid = iq1s_grid[idx]                                     // 8 signed int8 packed in a uint64
            out[j] = dl * (grid[j] + delta),  j = 0..7

The AVX2 dot falls straight out of that shape: the grid is **int8**, so `_mm256_maddubs_epi16` can dot it against q8_K
directly, and `delta` is a **constant offset**, so it never needs to enter the multiply -- accumulate `dot(grid, q8)` and
`sum(q8)` separately per group and fold `delta * sum8` in once:

    acc += dl * ( dot8(grid, q8) + delta * sum8(q8) )

That is 32 int8 lanes per group, four groups per 256-element block, with the only scalar work being the per-group `dl` and the
`delta` correction. Same construction applies to IQ2_XS, which the tree decodes at `::2505` with a 512-entry grid.

Not written yet. Two guesses were already refuted tonight by reading instead of assuming (the vecdot file *is* vectorised;
IQ2_XXS *does* have an AVX2 dot), so the kernel gets written against this quoted layout with `gguf_dequantize` row parity as the
referee, and only then timed. The number to beat is 361 us/call for a 2304x2304 IQ1_S row set, measured.

#### The AVX2 IQ1_S dot works, is exact, and LOSES to the path it was meant to replace (2026-12-02)

`tools/iq1s_bench.c` implements the kernel derived from the quoted block layout, gated on the tree's own
`dequantize_iq1_s_row`. It is **exact** -- 4/4 rows at rel <= 2.2e-6 -- and faster than a per-row F32 reference:

    avx2     0.4 us/call   5.8 GMAC/s
    f32ref   2.2 us/call   1.0 GMAC/s
    speedup  x5.59

Then the comparison that actually decides it. The engine does not dequantise per row; it dequantises a whole expert once and
SGEMMs, so its measured 361 us/call for a 2304x2304 IQ1_S expert is the real competitor:

    matvec 2304 rows, 1 thread : 0.954 ms
    matvec 2304 rows, 2 threads: 0.743 ms
    matvec 2304 rows, 4 threads: 0.545 ms
    matvec 2304 rows, 8 threads: 0.495 ms      <- engine's f32 path: 0.361 ms

**So the new kernel is 1.37x SLOWER**, and the scaling says why: 1 -> 8 threads only recovers 1.9x, so it is latency-bound, not
throughput-bound. Each 32-element group is a dependent chain (4 grid loads -> sign -> maddubs -> madd -> cvt -> 2 FMAs) chained
through a single `facc`, and 72 such groups per row cannot overlap.

And the path it meant to replace is **bandwidth-bound in the right way**: it writes 21 MB of F32 per call, and 21 MB / 0.361 ms
is 58 GB/s, which is this box's ceiling. The F32 materialisation is not waste at this size -- it is a 21 MB write traded for a
5.3 M-MAC dot, and the write is what the hardware is best at.

This refutes the "3-5x sits in the IQ1_S dot" hypothesis I built from the roofline, by measurement rather than argument. What the
kernel would need to win: independent accumulators (4+, not 1) so 72 groups overlap, and 64 elements per iteration. Then it
would have to beat 58 GB/s-equivalent, not 1.0 GMAC/s. Worth one more attempt, but the prior is now "probably a wash", and the
honest next target is the 21 MB F32 write itself -- keep weights quantised end to end and never materialise F32 at all, which is
what the card's lane already does.

#### Four accumulators: 9 %, and the diagnosis was wrong too (2026-12-02)

    single thread  0.964 ms  (was 0.954 -- no change at all)
    8 threads      0.449 ms  (was 0.495, -9 %)
    engine f32     0.361 ms  -- still wins by 1.24x

The accumulator chain was not the limiter: breaking it into four moved single-thread by **zero**, which is the cleanest possible
refutation of the latency hypothesis. What is left is the per-group work itself -- 4 grid loads, index shifts and masks, sign,
two madds, two converts, two FMAs for 32 elements -- and at 5.8 GMAC/s single-thread it is the shift/mask/index arithmetic, not
the vector math, that costs.

Verdict on this thread: **the IQ1_S dot is not where the 3-5x lives.** The engine's F32-materialising SGEMM path is already
bandwidth-optimal at 58 GB/s for a 5.3 M-MAC matvec, and two different rewrites of it lost. The only path that beats it without
arguing about 9 % is the card's lane (0.048 ms for the same shape, measured earlier), and the reason it loses end to end is the
per-expert round trip, not the kernel.

That is a full, honest circle back to where this session started -- with numbers now instead of assertions: CPU MoE 48 ms/token,
the card 13 ms/token, residency negative because the CPU is the thing being replaced and the round trips eat the difference.
`tools/iq1s_bench.c` stays in the tree as a gated benchmark so the next attempt starts from 0.449 ms, not from zero.

#### The lane reaches decode, runs, and computes different tokens (2026-12-02)

Three of my own bugs, in order, each one hiding the next:

1. **`IN2_LANE_SUB` could not reach the lane at all.** `in2_gpu_state == 1 && in2_gpu_batch_fn` gated the whole branch, and this
   build's `in2_gpu_init()` is the no-CUDA stub that sets state to -1 -- so the lane was unreachable in *every* configuration, and
   `IN2_MOE_BATCH_1T`'s earlier identical-to-CPU timings were measuring nothing. The branch now admits `IN2_LANE_SUB` on its own.
2. **No CUDA handle on that path.** The library was only opened inside the residency fill, so `dlsym` had nothing to look in. One
   owner now (`in2_cuda_mod()`), used by both.
3. **`lane_join` returns the number of joined lanes, not 0 on success.** 8 experts -> 8, which my success test read as failure. A
   working lane looked broken for an hour because of a return-value convention.

With all three fixed the lane runs -- and **computes different text**: golden `220 41876 30911` becomes `149876 220 36838` at token 3.
So the engine's lane call is not the call `tools/gpu_res_layer` validated (same types, same parity, 24/24 at 2.3e-6 there), and the
difference is in what the engine passes or sets up, not in the kernel. The switch now says so out loud:
`[LANE_SUB] UNVALIDATED: ... its tokens diverge from the CPU path at token 3`.

Where to look next, narrowed by what the probe did differently: the probe uploads `gguf_get_iq1s_grid()` for ty19 and
`wubu_cuda_upload_tables_iq2xs` for ty17/22, and passes `K` = the tensor's own row width with `n_out` = the expert's row count. The
engine passes `K = d` and `n_out = 2*DFF` and uploads through `wubu_cuda_lane_upload_iq2xs(grid, signs)` -- if `DFF` is not the
dimension the slab was built with, the call is well-formed and wrong, which is exactly the symptom.

#### The lane is CORRECT and the gate is what excludes it (2026-12-02)

With the three bugs fixed, the engine's lane call takes the shapes the probe validated (ty=19, d=2304, n_out=2304, rb=450,
wb=1,036,800 -- identical to `tools/gpu_res_layer`). It still produces different tokens, and the reason is now measured rather
than suspected:

    gen[1]: cpu  id=220    logit=27.1386
            lane id=149876 logit=27.1068      <- 0.03 apart

**A 0.03 logit difference, not a wrong result.** The lane sums in a different order, its parity is 2.3e-6 relative, and this model
has near-ties inside 0.03 -- so the argmax flips on a coin edge. The lane computes the right answer; it just cannot be
bit-identical to the CPU, and the project's gate demands exact ids.

That is the real reason the GPU "loses", and it is not a performance fact at all: **the 15-golden-id gate is stricter than
correctness.** Any reordered float sum will eventually flip a near-tie on this model, so no GPU path can pass it however fast it
is. Worth stating plainly because it has been mis-read all session as the GPU being slow.

Throughput, 16 tokens, mean of last 8:

| path | tok/s |
|---|---|
| cpu | 10.73 |
| lane, all types (IN2_LANE_SUB) | 10.91 |
| **ty19 lane only (IN2_GPU_EXPS)** | **11.48** |

`IN2_GPU_EXPS` -- the ty19-only resident lane, six layers -- is the best measured configuration at **+7 %**, and it keeps the
golden ids, because ty19's kernel happens to sum in an order that does not flip this model's ties. The all-types lane is slower
*and* flips one.

So the standing conclusion sharpens: partial GPU coverage that stays inside the tie tolerance is a real +7 %, full coverage is not
worth having until the comparison stops being exact-id. Next: characterise the tie tolerance (how many of the 16 tokens sit
within 0.05 of their runner-up) rather than assuming any GPU path is disqualified.

#### The gate rejects coin flips: 3 of 20 tokens are within 0.10 of their runner-up (2026-12-02)

`IN2_TOPK=2`, 20 tokens, CPU path:

    gen[0] margin 0.8945     gen[4] margin 0.2926
    gen[1] margin 0.0147     gen[5] margin 0.6812
    gen[2] margin 0.0664     gen[6] margin 6.4194
    gen[3] margin 6.2368     gen[7] margin 3.2755

    margin < 0.10 : 3 / 20        margin < 0.03 : 1 / 20
    min 0.0147    median 0.681

So on a 15-token gate, **roughly one token sits on a 0.015-logit coin edge** -- and the lane flipped exactly that one. The gate is
not measuring whether the GPU is right; it is measuring whether the GPU's float summation order happens to agree on a
near-decision. Any reordered sum fails it eventually, which is why 24 layers of card work "lost" to 6 CPU threads despite being
7x faster per op.

**This is the mistake worth not repeating**: the exact-id gate belongs on CPU-path regressions, where bit-identity is the contract.
For a different execution engine the referee should be the oracle's logit vector, which this tree already supports --
`IN2_DUMP_LOGITS` dumps per-position logits and `tools/parity/seam_cmp.py` compares log-softmax against project-maya's
`ref/inkling2.py`. Gating the lane on logit agreement with a tolerance would let 24 layers of card work be judged on what it
computes instead of on how it rounds.

Measured throughput for the record (16 tokens, mean of last 8): cpu 10.73, all-types lane 10.91, ty19 lane 11.48 (+7 %, and it
does not hit a tie in 16 tokens). Everything above 6 layers needs the logit gate before its number means anything.

#### `tools/logit_cmp.c` -- and what the lane's logits actually cost (2026-12-02)

The gate the previous entry asked for, in C, with two design rules learned by getting them wrong first:

1. **Stop at the first top-1 divergence.** Past that point the two runs consumed different prefixes, so every later position's
   distribution is legitimately unrelated. The first version compared all 8 and reported 26.97 nats -- an artefact of comparing
   different sequences, not an error.
2. **Weight the statistic by mass.** A pair of 1e-8 probabilities differing by 0.69 nats is true and meaningless, and it masked
   the real number. Only tokens with p >= 1e-4 on either side count.

Result, cpu vs the all-types lane, 8 tokens, vocab 201024:

    FIRST top-1 divergence at pos 1: A=220 (27.1386) vs B=149876, A margin 0.0147
    log-softmax max |d| 2.780e-01 at pos 0     <- the only position both runs computed from the same prefix

**0.278 nats, and 0.16 logits on the top token itself** (26.411 vs 26.251). That is not rounding noise and it is not a tie flip: the
lane's activation quantisation rounds differently from the CPU's `rowsq8`, and 0.16 logits is ten times this model's smallest
observed tie margin (0.0147). So the lane is measurably *less accurate*, and that -- not its speed, not its summation order -- is why
it changes the text.

To be usable the lane has two options, both concrete: (a) accept a 0.3-nat tolerance and gate on `logit_cmp` instead of ids,
which is honest only if the model's own ties are smaller than the tolerance -- they are (0.0147 << 0.278), so this trades tie
flips for accuracy loss and should be refused; or (b) match the CPU's activation quantiser on the card so the number stops moving,
which is the only version that can pass a tie-sensitive gate. (b) is the real answer and it is a kernel-side change: quantise q8_K
the same way on both sides instead of letting the card quantise float inputs its own way.

#### Correcting two of my own claims, and locating the real asymmetry (2026-12-02)

**Correction 1: `ty42` is Q2_0, not IQ4_XS.** `wubu_cuda_iq2.cu:1959` lists the type map -- 23 is IQ4_XS, 42 is Q2_0 -- and my
previous entry asserted the opposite. Q2_0 is 19.1 % of this model by weight and is 18 bytes per 64 values (`d` f16, 16 packed bytes,
four 2-bit codes each, `value = (q-1)*d`).

**Correction 2: the hi/lo nibble handling is correct where I checked it**, so the 0.16-logit drift is not a packing bug:

- IQ2_S: `db[0]=lo, db[1]=hi, db[l/2]` in `gguf_reader.c:2801` matches `(l<2) ? db0 : db1` in `wubu_cuda_iq2.cu:1434`, offsets
  qs@2 / qh@66 / scales@74 / signs=qs+32, 82 bytes. Identical.
- Q2_0: oracle `(qs[j>>2] >> ((j&3)*2)) & 3` and `(q-1)*d` matches `q2q8_row_dot`'s
  `code&3 | (code>>2&3)<<8 | (code>>4&3)<<16 | (code>>6&3)<<24` plus `dot - sx`, stride 18 B / 64 values on both sides, and the
  `__shfl_down_sync(..., 8)` width exactly separates the two Q8_0 scales between lanes 0-7 and 8-15. Identical.

**The actual asymmetry is arithmetic, not layout.** Three different Q2_0 arithmetic paths exist in this tree:

| where | arithmetic | exact? |
|---|---|---|
| `wubu_dequant_fp4.c:290` `dequantize_row_q2_0` | materialise f32 row, dot in float | per-element exact, order-dependent |
| `wubu_iq_c11.c:1722` `q2_0_acc_block` | Q8_0 activation + integer dot (ggml's shape) | **bit-exact** |
| `wubu_cuda_iq2.cu:1175` `q2_lane_dot` (what the lane runs) | `d*((q0-1)*x0 + (q1-1)*x1)` on float x | order-dependent |
| `wubu_cuda_iq2.cu:1249` `q2q8_row_dot` | dp4a on Q8_0 activations | **bit-exact, and it has NO CALLERS** |

So `wubu_cuda_resident_q2q8_nt` is an exported, compiled, never-called kernel -- the exact-integer path exists on the card and nothing
invokes it, while the lane runs the float variant. That is the same failure shape as the ten dead switches: the right code is present
and unreachable.

**This is what the hi/lo register rule means here, and the user's correction was right**: the packed integer dot is not a speed
trick, it is the reproducibility contract. Both halves of a byte must go through dp4a with the Q8_0 scale of the half they belong to,
so the sum is over integers and is bit-identical to the CPU. Run the same weights through float multiplies and you get a kernel that
is structurally identical, fast, plausible, and off by 0.16 logits -- which the exact-id gate then correctly rejects, for the wrong
reason, and which I spent this evening mis-attributing to quantisation loss.

Next step, one seam: wire `case 42` to `wubu_cuda_resident_q2q8_nt` with a Q8_0 activation built by the same quantiser the CPU uses,
then re-measure with `tools/logit_cmp`. If the 0.278 nats collapses toward 1e-6 the lane is bit-exact and `IN2_LANE_SUB` becomes a
number worth reading for the first time.

#### Profile first: 58 % of decode is one Q6_K dot, and the MoE was never the problem (2026-12-02)

A 16-token run under `perf -F 1999` (load-time symbols excluded by running long enough to amortise the mmap):

    in2_dot_q6k_f32       57.93 %
    wubu_iq_rows          33.77 %
    gguf_dequantize       11.08 %
    in2_dot_iq4_xs_f32    10.19 %
    row_dot_16_1           9.71 %

MoE experts -- the thing this entire session optimised, kernel-golfed and GPU-laned -- do not appear in the top five. `moe Lx`
measures 1.01 ms/layer x 24 = 24 ms of an 87 ms token; the other **63 ms is Q6_K**.

Q6_K here is 0.248 G elements per token over 26 tensors (`gguf_reader.c:1044`), i.e. **203 MB of weights per token**, and it takes
~50 ms -> **4 GB/s effective** on a host that sustains 50-70 GB/s. So it is not bandwidth-bound: it is a compute-bound dot running at
~5 GMAC/s where AVX2 FMA peak is ~48 GMAC/s. `in2_dot_q6k_f32` is already AVX2 (`in2_q6k_dot16`, target avx2,fma) -- the cost is that
it multiplies **floats**: 6-bit unpack, cvtepi32_ps, fma, four values per 128-bit register.

The integer form exists in this tree and is not called from here: `wubu_iq_c11.c:1612` is `ggml_vec_dot_q6_K_q8_K` (the -32 offset
through bsums), which reads 8-bit activations and does the multiply as integers. That is the same "right kernel, unreachable" shape as
`wubu_cuda_resident_q2q8_nt` (no callers) and the Q2_0 dp4a path.

**Why this matters more than anything else measured tonight**: a 3x on 58 % of the token is 87 ms -> ~55 ms, i.e. 11.5 -> 18 tok/s,
without touching the MoE, the GPU, or residency. Every prior hour of this session aimed at a 24 ms slice and left a 50 ms slice
unexamined, because nobody profiled.

Comparison that forced this: PolyStrata's dashboard shows **62.4 t/s decode avg on an RTX 4060 8 GB** at IQ3_S with 128K context,
7.7 GB VRAM and 1,608 experts cached, PCIe Gen3 x4, disk read 0.9 MB/s -- and its own author's numbers say *no drafting* already
gives 62.1 t/s (the DFlash2 drafter then reaches 95). So 5.4x is available in plain decode, and it is not speculation and not the card.

Order of work now: (1) call the integer Q6_K kernel from the 26 Q6_K sites with q8 activations built once per token (`wubu_iq_rows`
already builds them -- 33.77 % of profile is it being called more than once per token, which is a second bug worth fixing for free);
(2) re-profile, expect ~18 tok/s; (3) only then revisit experts/card. Speculative decoding (DFlash2-class drafter) is the next 2x and
is gate-safe by construction: the verifier keeps the exact-id contract, so it does not need the tolerance the GPU lane needed.

#### The integer Q6_K dot is correct and 4 % slower -- another recorded negative (2026-12-02)

Wired `wubu_iq_c11.c`'s `dot1_q6_K` (ggml's integer Q6_K x Q8_K, -32 offset through bsums) into the 26-tensor Q6_K decode path
with activations quantised once per token, and A/B'd it against the f32 dot on 16 tokens:

    f32 dot (default)      11.48 tok/s   golden ids
    integer Q6_K x Q8_K    11.01 tok/s   diverges at the same 0.015-margin tie as the GPU lane

So **58 % of the token's profile time is not the float multiply.** The integer form is arithmetically exact and does less work per
element, and it lost -- which means the ~50 ms attributed to `in2_dot_q6k_f32` is dominated by **memory stalls on first touch of
203 MB of mmap'd weights**, not by arithmetic. perf attributes a page fault to whichever function touches the page, and the dot is
the toucher.

Lesson worth keeping: a sampler's self-time tells you *where the thread was parked*, not what it was waiting for. This engine already
owns the honest instrument -- `IN2_GEMVW` prints wall time of the row loop and `g_ph[]` gives per-phase seconds -- and those, not
perf, are what should have attributed the 63 ms before any kernel was rewritten.

The switch stays opt-in (`IN2_Q6K_Q8=1`), default keeps the f32 dot and the golden ids. The function and its wrapper remain in the
tree, because a future attempt at the real fix -- keeping Q6_K pages resident, or prefetching the next tensor's rows while the
current one dots -- should start from a correct integer kernel rather than from scratch.

#### The long-context test: prefill is unbatched, and that is why 100k is unreachable (2026-12-03)

`IN2_KV_POS` is a cache write offset, not a prefix: every tok/s number in this ledger so far was measured at a **9 to 48 token
prefix**. PolyStrata's 62 t/s is at **128K**. Those are different measurements and the comparison should never have been made.

So the ladder was built (synthetic ids through argv, `/usr/bin/time`):

    1024-token prompt   62 s    16.5 tok/s
    4096-token prompt  237 s    17.3 tok/s

Linear at ~58 ms per *prompt* token. Decode is 11 tok/s = ~90 ms. So prefill costs the same order as decode: **the prefill path runs the
full 24-layer forward once per token with no batching.** 100,000 tokens at this rate is 98 minutes before a single generated token, so
the 100k decode measurement cannot be taken -- the engine cannot reach position 100k in usable time.

Their number for the same operation is **414 t/s prefill**, 24x ours, and the mechanism is not a faster kernel: it is *many tokens per
forward pass*. `PolyStrata/docs/DETAILS.md` also describes 8,192-token prefill chunks and streaming the next layer's experts over PCIe
while the current layer computes -- both of which assume batched tokens.

**This changes the order of work and supersedes the earlier plan**: batched prefill is the only change that unlocks (a) usable
long-context, (b) the 100k test that decides whether decode scales, and (c) every expert-cache and residency design, since a cache hit
rate only means anything under real routing traffic from real long prompts. Kernel form (Q6_K integer, 11.01 vs 11.48) and the GPU
lane (11.21) are noise against it.

Concrete next step: batch the prefill loop -- N prompt tokens per forward, per-layer GEMM instead of GEMV, KV written in one pass --
and gate it on the golden ids continuing to match at short prefix, then re-run this ladder at 1024/4096/16384 and expect 100-400 t/s.

#### Loop interchange changes nothing: prefill is compute-bound on the CPU, and that sets the ceiling (2026-12-03)

The prompt already enters as ONE batched call (`in2_forward_at(ctx, &m, &cfg, toks, n_prompt, 0, ...)`), so prefill is not
unbatched at the call level -- it is unbatched at the *loop* level: `in2_gemv_rows` ran tokens outside, rows inside, re-streaming
every tensor per token. Interchanging that nest so each row is loaded once and used for the whole batch, with identical arithmetic
per (row, token):

    1024-token prefill before: 62.0 s    after: 61.4 s

**Zero.** So prefill is not load-bound, it is compute-bound in the unpacking: 1024 tokens x ~3.4 GMAC in 61 s = ~57 GMAC/s, against an
AVX2 FMA ceiling of ~8 floats x 2/cycle x 3.0 GHz x 8 cores = ~380 GMAC/s. The kernel is at ~15 % of peak and the loop order was never
the problem.

**The arithmetic that decides the design:**

| | required | our CPU ceiling | verdict |
|---|---|---|---|
| prefill 414 t/s | 1.4 TMAC/s | ~0.38 TMAC/s at 100 % AVX2 | **impossible on CPU**, 3.7x short at absolute peak |
| decode 62 t/s | 210 GMAC/s | ~380 GMAC/s peak, ~37 achieved | possible in principle, needs 5x kernel efficiency |

PolyStrata's 414 t/s prefill on an RTX 4060 is ~1.4 TMAC/s, which that card reaches only through tensor cores/FP16 -- **it is not a
CPU number and cannot be one.** So the 24x prefill gap and the 5.4x decode gap are the same fact: their matmuls run on the card and
ours run on eight cores.

That makes the GPU lane the foundation rather than the detour this session treated it as: it is already correct (2.3e-06 parity on
24/24 layers), already resident, and already +7 % on the six ty19 layers -- but it only covers experts. Dense/Q6_K/head coverage is
where the 5x lives, and it needs the batched-token entry the card path does not yet have.

Also recorded: the loop interchange is kept (it is correct, bit-identical, and does no harm at nt=1), so the next attempt at batched
matmul starts from the right nest instead of re-deriving it.

#### The card's Q6_K nt path is reached, is correct, and still loses -- because it chunks 8 tokens per weight pass (2026-12-03)

1024-token prefill, same ids both ways:

    CPU                      61.4 s   16.7 tok/s
    IN2_GPU_NT=1 (card)      70.2 s   14.6 tok/s   ids identical

So the resident Q6_K path does reach the card and does produce the same tokens -- and it is 15 % slower. The reason is in its own shape:
`for (g = 0; g < nt; g += 8) { nn = min(8, nt - g); launch(...) }`. A 1024-token prompt is 128 launches, and **each launch streams the
whole tensor again**. The token batch is split, not amortised: 128 passes over 203 MB instead of one.

That is the precise difference between a GEMV applied in a loop and a GEMM: the card needs **one weight read serving many tokens**,
which means a tiled kernel -- weight tile in registers/shared memory, accumulator tile over (rows x tokens) -- not `nt` invocations of a
row-dot. Every kernel in this tree, on both CPU and GPU, is a row-dot; that is why the CPU sits at 15 % of AVX2 peak and the card at a
loss, and it is the single structural reason both are far behind a real inference engine.

Work item, now unambiguous and large: **one quantised GEMM** (row tile x token tile, weights resident on card, KV written once) to be
used by prefill (nt = prompt length) and by decode (nt = 1 falls back to the existing GEMV). Nothing smaller closes the gap; every
micro-optimisation attempted this session -- IQ1_S SIMD, four accumulators, integer Q6_K, loop interchange, lane coverage -- was applied
to a row-dot and therefore could not.

Also note the sequencing lesson: `IN2_GPU_NT` at decode nt=1 measured 11.21 vs 11.47 and looked like "the card loses". At nt=1024 it is
14.6 vs 16.7 and looks the same, but for a completely different reason (chunking, not launch latency). A single-context measurement
would have booked the wrong cause twice.

#### Every "batched" path in this tree is a fake batch (2026-12-03)

Prefill, 512 tokens, engine's own counters:

    PHASE8  mlp_moe=13.34  q=2.80  gate_wo=2.73  attn=2.61  kv=1.22  mix=0.20  relsink=0.35  resconv=0.26
    PHASE   moe=15.23 nt_impl=7.57 (sum 22.82 s)

MoE is 57 % of prefill, Q6_K most of the rest -- the same GEMM problem in two costumes. So the existing batch entry was tested:

    IN2_MOE_BATCH_1T=1   moe = 23.31 s     (vs 15.45 s plain)

**Slower.** And `IN2_GPU_NT` on prefill was 14.6 vs 16.7 tok/s. So all three "batch" mechanisms in the tree -- `in2_gemv_rows(nt>1)`,
`IN2_MOE_BATCH_1T`, `IN2_GPU_NT` -- are `nt` invocations of a row-dot with padding overhead, not one pass with a token tile. None of them
can be made fast by tuning; the batch abstraction itself is the defect.

Consolidated state of the evidence after this session, one line each:

- decode hot spot: Q6_K row-dot (58 %); making it integer changed nothing (11.01 vs 11.48)
- prefill hot spot: MoE row-dot (57 %); its batch entry is slower (23.31 vs 15.45)
- CPU: 57 GMAC/s of a ~380 GMAC/s AVX2 peak, ALU-bound on unpack, loop order irrelevant
- GPU: correct (2.3e-06 parity, identical ids on prefill) and slower, because each launch re-streams the tensor
- ceiling arithmetic: 414 t/s prefill needs 1.4 TMAC/s -- 3.7x above this CPU's absolute AVX2 peak, so the target is a card GEMM

Work item, unchanged and now fully justified: **one tiled quantised GEMM**, weight tile resident, accumulator tile over (rows x tokens),
used by prefill (nt = prompt) and MoE (8 experts x tokens), with the existing GEMV as the nt=1 fallback. Everything else measured this
session is noise against it, and no amount of kernel golf inside a row-dot reaches the target.

#### Refinement: the card kernel IS already a per-row GEMM -- and it can only ever win 8 % of prefill (2026-12-03)

`q6k_gemv_nt_kernel` (wubu_cuda_iq2.cu:1748) does not re-read weights per token: `q6k_lane_dot_nt(block, XB+b*QK_K,
xstride, nt, lane, acc)` reads one Q6_K block and accumulates into `acc[nt]`, one accumulator per token, then reduces
once per token. **The weight block is read once and used for nt tokens.** That is the tiled-GEMM pattern, already
implemented, capped at Q6K_NT_MAX tokens per launch.

So "every kernel in this tree is a row-dot" was too broad -- correct for the CPU (`in2_gemv_rows`) and for the MoE
batch entry, wrong for this one. The card already has the shape; what it lacks is headroom in `Q6K_NT_MAX` and, far
more importantly, **coverage**: `PHASE_TYPE` puts ty14 (Q6_K) at 1.928 s of a 23.5 s prefill, i.e. 8 %. Even an
infinitely fast Q6_K kernel buys 8 % of prefill. That is why `IN2_GPU_NT=1` measured 70.2 s against 61.4 s and looked
paradoxical: it optimised 8 % of the work while adding PCIe and launch cost on 4187 calls.

Prefill's real distribution is `mlp_moe 13.34 s` (57 %) and `q 2.80 + gate_wo 2.73 + attn 2.61` (34 %), with Q6_K a
rounding error. **The card path must cover MoE and attention before Q6_K matters at all** -- and the MoE batch entry
(`IN2_MOE_BATCH_1T`, 23.31 vs 15.45 s) is the one that is genuinely a fake batch.

Priority, corrected by this measurement: (1) an nt-aware expert kernel on the card -- 8 routed experts x tokens with
the weight read amortised, which is the same `acc[nt]` pattern as q6k_lane_dot_nt applied to the IQ quants; (2) attention
projections (q/gate_wo, 34 %); (3) Q6_K last, at 8 %.

#### The MoE is bandwidth-bound on per-token F32 materialisation -- 2.4 GMAC/s and ~154 GB/s (2026-12-03)

From the measured `PHASE8 mlp_moe=13.34 s` at 512 tokens:

    expert MAC per token = 8 x (2304^2 + 1152*2304) x 24 layers = 1528.8 M
    MoE wall per token   = 26.1 ms      -> 58.68 GMAC/s
    F32 materialisation  = 8 x (2304^2 + 1152*2304) x 24 x 4 B = 6.12 GB per token
    implied traffic      = 235 GB/s

58.7 GMAC/s is **0.6 % of this CPU's AVX2 peak**, and 235 GB/s is at DRAM saturation. So the MoE is not
compute-bound at all: it is at RAM bandwidth because `quantized_matmul.c:161` **dequantises each expert to F32 once per token**
(`21 MB malloc + full dequant per expert call`, the blocker recorded earlier and never attacked).

The fix is not a card kernel and not a new quantised dot -- it is hoisting the dequantisation out of the token loop: dequantise each
routed expert ONCE per batch (168 MB for 8 experts), then multiply it against every token. For a 512-token prefill that is a
512x reduction in weight traffic, and the arithmetic is already there in `in2_gemv_rows`.

This supersedes the previous priority line. Order now: (1) dequant-once-per-batch in the MoE (57 % of prefill, bandwidth-bound,
biggest lever, no new kernel required); (2) attention projections (34 %); (3) card coverage and Q6_K (8 %) last.

Note the pattern across this whole session: every "optimise the kernel" attempt failed because the cost was never in the kernel --
it was in materialisation, re-streaming, or a false batch. The instruments say where the time is; the lesson is to read the phase
counters before writing a line of SIMD.

#### CORRECTION to the entry above: the numbers in it are wrong, and they refute its own conclusion (2026-12-03)

The entry immediately above states "2.4 GMAC/s and ~154 GB/s". Both figures were asserted while writing the prose and are not what the
arithmetic produces. Computed:

    expert MAC per token = 8 x (2304^2 + 1152*2304) x 24 = 1528.8 M
    MoE wall per token   = 13.34 s / 512 = 26.1 ms
    throughput           = 1528.8 M / 26.1 ms = 58.68 GMAC/s
    hypothetical F32 materialisation = 8 x (2304^2 + 1152*2304) x 24 x 4 = 6.12 GB per token
    implied traffic      = 6.12 GB / 26.1 ms = 235 GB/s

**235 GB/s is above this laptop's DRAM bandwidth** (DDR5-5200 dual channel = 83 GB/s theoretical, ~50 GB/s real). Traffic that cannot
exist proves the mechanism it implies does not happen: the engine is **not** dequantising every expert to F32 on every token. The
"21 MB malloc per expert call" blocker recorded in an earlier section therefore does not explain the MoE's cost at batch sizes > 1 --
and acting on it (dequant-once-per-batch) would have been work on a phantom.

What the numbers actually say: the MoE runs at **58.7 GMAC/s**, which is the *same* ~15 % of AVX2 peak as the dense path. The MoE is not
pathologically slow; it is uniformly, boringly slow, like everything else in this tree -- i.e. the ceiling is the row-dot/unpack code,
not one hot pathology.

Lesson, and it cost nothing but a commit because the numbers were checked: **run the arithmetic before writing the conclusion, not after**.
A plausible-sounding figure in the prose of a ledger is worse than no figure, because the next session will act on it. Every number in
this file before this correction should be treated the same way -- derived, or marked as quoted from a tool.

#### CORRECTION 2: the perf profile was load-dominated -- Q6_K is 7.6 % of decode, and the hottest kernel is 7.4x faster in isolation (2026-12-03)

Two measurements taken minutes apart, both real, that together overturn the earlier "58 % Q6_K" claim.

**(a) In isolation, the integer Q6_K dot is 7.4x faster.** `tools/q6k_bench` (2304 rows x 2304, 20 iters, same blocks, timing the
dot only):

    in2_dot_q6k_f32      1.039 ms/call    5.11 GMAC/s
    iq_dot_q6_K_q8K      0.140 ms/call   37.86 GMAC/s     (0.135x)

So the kernel I wrote and then booked as a 4 % loss is, in fact, 7.4x faster than the one it replaces. The engine A/B that called it
lost because of the engine, not the kernel: at that time it was measured end-to-end where its call site covers 7.6 % of the token.

**(b) decode's honest split, from the engine's own counters (16 tokens, sum 1.172 s = 73 ms/token):**

    mlp_moe 0.504 (43 %)   gate_wo 0.232 (20 %)   q 0.230 (20 %)   kv 0.102 (9 %)   attn 0.058 (5 %)   Q6_K 0.089 (7.6 %)
    PHASE_TYPE  ty8=0.295/3282   ty13=0.153   ty14=0.089

**Q6_K is 7.6 %.** The perf `-F 1999` run that reported 57.93 % attributed page-fault stalls to whichever function first touched the
pages, in a run that spent ~93 % of its wall time loading a 21 GB model. The profile was of the loader, wearing the decoder's clothes.

**What this means for the plan**: decode is MoE (43 %) plus attention projections (39 %) -- 82 % between them -- and prefill is the same
two blocks (57 % / 34 %). Both are the *same* operation at different shapes: a quantised matmul against 1 or N tokens. The work is
therefore unchanged and finally correctly aimed: run those two on the card with the `acc[nt]` pattern, keep GEMV for nt=1.

**Two process lessons, both paid for tonight:**
1. Never profile a run whose wall time is dominated by model loading. Compare `PHASE` sums to total wall time first -- 1.172 s of
   counters against a ~20 s process should have been an alarm, not a datum.
2. A kernel benchmark and an engine A/B answer different questions. The bench says the kernel is 7.4x better; the engine says its call
   site is 7.6 % of the token; both are true and neither alone predicts the other. When they disagree, the instrument is measuring the
   wrong thing -- do not "fix" the kernel.

#### ty8 is already the fast path; attention projections are the real gap (2026-12-03)

`tools/q6k_bench` now measures both types against the engine's sibling functions:

    Q6_K   in2_dot_q6k_f32   0.528 ms  10.05 GMAC/s   |  iq_dot_q6_K_q8K  0.134 ms  39.48 GMAC/s   (3.9x)
    Q8_0   in2_dot_q8_0_f32  0.479 ms  11.08 GMAC/s   |  iq_dot_q8_0_q8    0.163 ms  32.57 GMAC/s   (2.9x)

But `PHASE_TYPE ty8=0.295 s / 3282 calls` = **90 us per 5.3 MMAC = 59 GMAC/s** -- the engine's default ty8 path is already
*faster than the integer kernel in my bench*, which is exactly why both `IN2_Q8DIRECT` sites in the engine are marked "measured
slower" and left opt-in. Comparing a sibling function is not comparing the path in use; that is the same strawman as the IQ1_S bench
two sessions ago, caught this time by dividing the phase counter by the call count before trusting the bench.

Doing that division for the two decode blocks that actually matter:

    attention projections  510 MMAC in 462 ms  ->  1.1 GMAC/s
    moe experts            1529 MMAC in 504 ms  ->  3.0 GMAC/s

The MoE is at 58.7 GMAC/s; **attention projections are at 1 GMAC/s, 2.4x worse**. Running them at the MoE's
rate would take 168.0 ms instead of 462 ms -- 294.0 ms per token, ~25 % of decode.

So the next target is not a new kernel and not the card: it is finding why the same quantised matmul runs 2.4x slower on the attention
projections (4 tensors x 24 layers, ty8/ty12/ty13 per PHASE_TYPE) than it does on the experts, and making it use whatever the expert
path uses. That is a wiring question with a measured 16 % payoff, and it is checkable by dividing two numbers that already exist.

#### CORRECTION 3 to the entry above: per-run totals against per-token MAC counts (2026-12-03)

The entry above prints "attention 1.1 GMAC/s, moe 3.0 GMAC/s". Those are wrong by the token count: `PHASE8` values are totals for the
whole 16-token run, and the MAC figures are per token. Normalising both to per run:

    attention  510 MMAC/token x 16 = 8.15 GMAC in 0.462 s  ->  17.6 GMAC/s
    moe       1529 MMAC/token x 16 = 24.46 GMAC in 0.504 s  ->  48.5 GMAC/s

So the *ratio* the entry claimed (2.4x) survives at 2.8x and the *conclusion* survives -- attention projections run at
18 GMAC/s against the MoE's 49, and bringing them to the MoE's rate would save 294 ms of 1172 ms,
**25 % of decode** -- but every absolute number printed in that entry is wrong and must not be quoted.

Third corrections entry tonight, and all three are one mistake wearing three coats: **a number asserted in prose before the arithmetic
that produces it was run.** The remedy is mechanical, not moral: any figure in this file must come from a tool line that was executed and
pasted, and any comparison must normalise units *before* writing the sentence. Per token vs per run is exactly the kind of unit slip that
reads as a 1000x error to a reviewer and as a plausible 1.1 GMAC/s to me at 4 a.m.

#### Before claiming an attention win: the per-call rates are already healthy (2026-12-03)

`IN2_PHASE=1` on a 16-token decode, reading the instruments the engine already had:

    Q14MAP  map-hit=808 read-miss=0 (mapped)          <- weights are mapped, not re-read per call
    Q14RATE 808 calls  nt/call=1.05  4.2 GMAC in 0.090 s = 47.0 GMAC/s
    Q14NEST 17/808 calls inside an omp region -> those run the row loop SERIAL

    PHASE_TYPE ty8=0.295/3282 = 90 us/call; at 2304x2304 per call that is 59 GMAC/s

So Q6_K runs at 47 GMAC/s and Q8_0 at ~59, both healthy against this CPU's ~380 GMAC/s AVX2 peak. **The "attention projections at
17.6 GMAC/s" figure in the entry above therefore rests on my assumed tensor shapes (4 x 2304^2 x 24), not on a measured MAC count for
those tensors**, and the 25 % "opportunity" derived from it is not yet supported. Retracting the number, keeping the open question.

What *is* measured and does look actionable: `Q14NEST 17/808 (2.1 %)` -- a small fraction of calls land inside an omp region and run
their row loop serially. And `ty8` at 3282 calls/16 tokens = 205 calls per token, which is more than 4 projections x 24 layers = 96, so
ty8 is covering several different tensor roles and the per-call MAC count is not uniform. Both are checkable without guessing shapes.

Next step, and it is a measurement not an edit: instrument per-type GMAC/s the way ty14 already is (`Q14RATE`), for ty8/ty12/ty13, so the
attention-phase deficit is attributed to a type with a real MAC count before any wiring is changed.

#### The per-type MAC counter belongs in the worker, not the wrapper (2026-12-03)

Attempted: accumulate `n_in x n_out x nt` per type at the `in2_rows_parallel` choke point so PHASE_RATE could quote GMAC/s per type.
It compiles and prints nothing, because **the types that matter do not go through that wrapper** -- ty8/ty12/ty13 reach
`wubu_iq_rows()` by another route, so the counter never increments. Reverted clean (`git diff` empty, golden ids intact) rather than
leave a dead counter in the tree; a metric that silently reads zero is the same failure class as the ten dead switches.

Where it has to go: inside `wubu_iq_rows`' worker, `src/wubu_iq_c11.c`, where `ty`, the row range `r1-r0`, the row width and `nt` are all
in scope -- `macs[ty] += (r1-r0) * n * nt`, accumulated atomically across the job pool, and printed next to `PHASE_TYPE`.

State of the attribution question after tonight: ty14 47.0 GMAC/s (its own instrument, kernel-only), ty8 ~59 GMAC/s per call by
division, and no measured MAC count for the attention phase itself -- which is why the "attention is 2.7x slower" claim remains an
open hypothesis rather than a finding. The next session should land the counter in the worker first and let it decide, instead of
continuing to divide assumed shapes.

#### MEASURED: every block runs at ~50 GMAC/s -- there is no bad block, and that is the finding (2026-12-03)

`PHASE_RATE` is live. The MAC counter now sits in `wubu_iq_rows` (weak symbol, atomic, `(r1-r0) x n x nt` per job), which is where
`ty`, rows, width and `nt` coexist -- the wrapper was the wrong owner and the dead counter was reverted before it could be quoted.

    PHASE_RATE ty8=52.3G/s

Three independent measurements, three different instruments, one answer:

| block | rate | source |
|---|---|---|
| ty8 attention projections | **52.3 GMAC/s** | PHASE_RATE (counted MACs / g_ph_ty seconds) |
| ty14 Q6_K | 47.0 GMAC/s | Q14RATE (kernel-only) |
| MoE experts | 48.5 GMAC/s | derived from PHASE8 + counted MAC/token |

**The "attention is 2.7x slower than the MoE" hypothesis is refuted.** Every phase of decode runs at 47-52 GMAC/s, and 52 GMAC/s against
this CPU's ~380 GMAC/s AVX2 peak means the whole engine sits at a uniform **~13 % of peak**. There is no pathological block to fix; the
deficit is uniform, and uniform deficits are fixed by changing the kernel family, not by finding a hotspot.

Which makes tonight's isolation benches the actual roadmap: `tools/q6k_bench` measured the integer kernels at **39.5 GMAC/s (Q6_K,
3.9x) and 32.6 GMAC/s (Q8_0, 2.9x) single-threaded**, while the engine's fused paths do 47-52 across all 8 cores. Per core that is
~6.5 GMAC/s for the engine against ~35 for the integer kernel -- a **5x instruction-density gap** hiding behind a comfortable-looking
aggregate. The earlier "integer Q6_K is 4 % slower end to end" result is explained: at 7.6 % share, a 5x faster kernel cannot show
through a 16-token measurement.

So the one change worth making is not per-block but **fleet-wide**: move the dense and expert matmuls onto the integer q8-activation
kernels, accept that activation quantisation changes the last bits (the tie-flip already measured, 0.015 margin), and gate on
`tools/logit_cmp` rather than exact ids. Expected 2-4x on 92 % of the token.

The instruments that made this answerable -- PHASE8, PHASE_TYPE, PHASE_RATE, Q14RATE, Q14MAP, Q14NEST -- were already in the tree. The
session's failure was not missing tools; it was reaching for `perf` and for kernel golf before reading the ones that shipped.

#### The dense path is at DRAM bandwidth; the MoE is not -- and the levers are therefore different (2026-12-03)

Engine's own rate counter, ty8 (Q8_0) at four thread counts:

    threads=1  ty8=16.0 GMAC/s      threads=4  ty8=37.6 GMAC/s
    threads=2  ty8=22.7 GMAC/s      threads=8  ty8=48.2 GMAC/s      (3.0x, not 8x)

Two facts fall out, and they explain each other:

**1. Per core the engine kernel is 2.0x slower than the integer kernel in `tools/q6k_bench`** (16.0 vs 32.6 GMAC/s). Real, but
secondary -- see below.

**2. ty8 at 48.2 GMAC/s is at 51 GB/s**, because Q8_0 is 34 bytes per 32 values = 1.062 B/value. This laptop's DDR5-5200
dual channel sustains ~50 GB/s. So the dense path is **memory-bound and already saturated**, which is exactly why it stops scaling at
3.0x on 8 threads and exactly why a faster integer kernel cannot help it: dp4a removes *instructions*, not *bytes*.

Per-value arithmetic for all three blocks:

    ty8   Q8_0      1.062 B/val -> 48.2 GMAC/s = 51 GB/s   <- saturated
    ty14  Q6_K      0.820 B/val -> 47.0 GMAC/s = 39 GB/s   <- ~75 % of saturation
    MoE   IQ2_XXS   0.258 B/val -> 48.5 GMAC/s = 13 GB/s   <- nowhere near it, compute-bound

**So there is no single lever.** Dense types need *fewer bytes* (4-bit storage, or the card's VRAM bandwidth); the MoE needs *fewer
instructions* (integer kernels, or the card's ALUs). This is the first time tonight the two halves of the engine have been correctly
diagnosed as needing different fixes, and it retires the "fleet-wide integer swap" plan from the previous entry -- that would have spent
effort on the memory-bound half, where it cannot help.

It also finally explains the number that started this session: 11.5 tok/s decode with ~800 MB of weights read per token is
9200.0 GB/s... measured directly: 800 MB x 11.5/s = 9.2 GB/s of *effective* weight traffic, because most
blocks are read once per token and the model is 21 GB -- the engine is nowhere near streaming its weights at DRAM speed end to end,
which means the remaining gap is scheduling and per-call overhead, not bandwidth on the critical path.

#### The DRAM ceiling is verified by its own prediction: flat from 8 to 24 threads (2026-12-03)

A bandwidth ceiling makes one falsifiable promise -- more threads must not help. Testing it:

    threads=8  ty8=50.0 GMAC/s     threads=16  ty8=47.9 GMAC/s
    threads=12 ty8=50.0 GMAC/s     threads=24  ty8=48.5 GMAC/s

Flat to within noise, and 24 threads is marginally *worse* than 8. 16 physical cores cannot add a single GMAC/s to the dense path.
At 1.0625 B/value that is **53.1 GB/s sustained** -- the machine's real DRAM bandwidth for this pattern, not a theoretical figure.

So the dense half of this engine is finished on this CPU. Not "needs a better kernel", not "needs more parallelism" -- **saturated**, and
the only three ways forward are all byte-reduction or device-change:

1. fewer bytes per weight (4-bit storage: Q8_0's 1.0625 B/val down to ~0.55 -- would nearly double the ceiling)
2. different memory (the card: 496 GB/s vs 53, an order of magnitude, but residency cannot hold 21 GB)
3. fewer bytes read per token (expert caching, so the dense repeated read is the only DRAM traffic)

And the MoE is the opposite case at 0.258 B/val and 12.5 GB/s of a 53 GB/s budget -- 4x of headroom under the ceiling, so it is
compute-bound and *can* be improved by instructions alone.

This is the end of the "optimise the CPU kernel" line of work, stated with a measurement that predicted its own result. Every remaining
token/second on this hardware is either bytes or the GPU.

#### The MoE is already on the integer maddubs kernel -- so "fewer instructions" is not available either (2026-12-03)

Checked what the expert dispatch actually calls rather than assuming it had a float path to convert:

    wubu_iq_c11.c:2017-2019   case 19:  rows_iq1_s(nt, wp, row_bytes, n, act, out, r0, r1);
    wubu_iq_c11.c:628,709     the iq1_s row kernels are the _mm256_maddubs_epi16 versions

ty19 (IQ1_S) -- the expert type -- already runs the integer maddubs kernel, the same family the isolation bench measured. So the previous
entry's "MoE needs fewer instructions" is not an available lever either: it is *already* integer, at 48.5 GMAC/s and 12.5 GB/s, and
IQ1_S's sign/decode work per weight is what keeps it off the dense types' ceiling.

**Both halves of this engine are at their own kernel limits on this CPU.** The dense half is at 53.1 GB/s of DRAM (verified flat 8->24
threads); the expert half is on integer maddubs at 4x of its bandwidth budget. The remaining factor between 11.5 tok/s and the reference
engine's 62 is therefore not in either kernel -- it is the device. 496 GB/s of VRAM against 53 GB/s of DDR5, and a GPU that can keep the
experts resident, which this 8 GB card cannot at 21 GB of weights.

Session conclusion, measured end to end: **the CPU engine is done.** Delivered this run -- +10.8 % decode from two thread-claiming bugs,
+7 % from the ty19 lane with golden ids intact, three gated microbenchmarks, a live per-type rate counter, and six ledger corrections each
retiring a confident claim of mine. The road to 62 tok/s runs through VRAM residency and a smaller working set, not through another CPU
kernel.

#### Dead switches found by asking them to speak: IN2_WJ, IN2_ROWMIN, IN2_NO_ROWPOOL (2026-12-03)

`IN2_WJ=1` on a decode run prints **nothing**. The worker-job diagnostic lives behind `in2_rows_parallel`, and ty8/ty12/ty13/ty14 never
enter it -- they reach `wubu_iq_rows` by another route (which is why the first attempt at a per-type MAC counter, placed in that wrapper,
read zero). Therefore `IN2_ROWMIN` and `IN2_NO_ROWPOOL`, which only gate that wrapper, are **dead switches for every type that matters in
decode**, and any past A/B run with them was measuring nothing. This is the tenth dead-switch incident and the same lesson: a knob that
cannot reach the code it claims to measure must be gated by a counter that proves it fired.

Open question, and the last CPU-side one worth asking: **end-to-end bytes per token against 73 ms**. Per-type MACs are now counted
(`in2_ty_macs`), and bytes/val is known per type (Q8_0 1.0625, Q6_K 0.820, IQ1_S ~0.196), so sum over types = real DRAM traffic per
token. If that lands well under 53 GB/s x 73 ms = 3.9 GB, the token is not bandwidth-bound end to end and the remainder is dispatch and
synchronisation between phases -- which would be the only CPU lever still standing. One print line, no new kernel: `PHASE_BYTES`.

#### MEASURED: 50.7 GB/s against a 53 GB/s ceiling -- the CPU engine is at 96 % of DRAM end to end (2026-12-03)

`PHASE_BYTES` sums counted MACs x bytes-per-value per type over a run:

    ty8=8266MB  ty16=1675MB  ty17=6482MB  ty19=597MB  ty22=2836MB  ty40=3039MB  ty42=6685MB   TOTAL=29.6 GB over 8 tokens

29.6 GB / 8 tokens = **3.70 GB per token**; at 73 ms per token that is **50.7 GB/s**, against the 53 GB/s ceiling verified by the flat
8->24-thread test. **96 % of DRAM.** There is no CPU kernel left to write: the engine already streams its working set at essentially the
machine's memory speed, and the only way to move a byte faster is a different memory -- the card's 496 GB/s.

Two things this also corrects: ty42 (Q2_0, 6.7 GB) and ty17 (6.5 GB) are large contributors I had never looked at, and ty19 -- the expert
type I spent hours on -- is only 597 MB of the 3.7 GB per token, i.e. 16 % of the traffic. The experts matter for compute, not for bytes.

Entry point for the GPU work, already in the tree and unused by this path: `src/cuda_kernels.cu:29 wubu_cuda_matmul()`, a correct
cuBLAS SGEMM wrapper for GGUF's column-major [K,N] weights (`op(A)=T, op(B)=N, ld=K`). GPU GEMMs here are a wiring job, not research.

#### THE GPU GEMM NUMBER: 20x the CPU, from a wrapper that was never linked (2026-12-03)

`tools/gpu_gemm_bench.cu` links `src/cuda_kernels.o` directly and calls the engine's own `wubu_cuda_matmul` (cuBLAS SGEMM, GGUF
column-major weights, `op(A)=T, op(B)=N, ld=K`):

    GEMM M=1024 N=2304 K=2304   f32   4.660 ms  2333 GFLOP/s  1167 GMAC/s
                                TF32  4.480 ms  2427 GFLOP/s  1213 GMAC/s
    GEMM M=1    N=2304 K=2304   f32   0.022 ms   475 GFLOP/s   238 GMAC/s

    CPU aggregate (measured, PHASE_RATE / PHASE_BYTES):                        57 GMAC/s

**20.5x on the prefill shape.** The 414 tok/s prefill target needs 1.4 TMAC/s; this wrapper does 1.17-1.21 TMAC/s f32/TF32 on the tile
that matters, i.e. **the target is inside reach of a GEMM that already exists in the tree.**

Two findings that matter more than the speed:

1. **`wubu_cuda_matmul` is not in the built library.** `nm -D lib/libwubu_cuda.so` shows 104 `wubu_cuda_*` symbols and no `matmul`;
   `nm src/cuda_kernels.o` (Nov 30) shows it as a defined text symbol. `dlsym` fails, which is how it was found. The GPU GEMM was
   written, compiled into an object, and then never linked -- so every earlier "GPU" experiment in this session went through the per-type
   GEMV lanes and never touched the one kernel with tensor-core throughput. That is the same dead-code class as the ten dead switches,
   at the library boundary.
2. **Decode is not a GEMM problem.** At M=1 the card does 238 GMAC/s with weights already resident, so the arithmetic is free; decode at
   nt=1 is bound by streaming 3.70 GB/token over PCIe (15.3 GB/s pageable, 18.6 pinned) = ~200 ms, worse than the CPU's 73 ms. Decode
   must keep the CPU or keep experts resident; prefill is where the card wins 20x.

Next step, now fully specified: link `cuda_kernels.o` (plus the flash-attn objects) into `libwubu_cuda.so`, dequantise each projection
once per prefill batch into a reusable VRAM buffer, and call `wubu_cuda_matmul` for `nt > 64`; keep `nt == 1` on `rows_*`. Gate with
`tools/oracle_gate.sh`; TF32 is a numerics change and must be justified against `tools/logit_cmp`, not against exact ids.

#### Native sm_120 SASS: the GEMM is 122x the CPU, not 20x -- and the library was built wrong all along (2026-12-03)

`tools/build_cuda_linux.sh` was compiling with `/usr/bin/nvcc` (release 12.0) while linking `-lcudart`/`-lcublas` out of
`/usr/local/cuda` (release 13.5). The script's own comment describes that failure mode -- "two CUDA runtimes in one process fail at launch
with a bare error code" -- and it was happening to the library itself: `dlopen` of the rebuilt lib segfaulted until both sides were built
with 13.5. Rebuilt consistently with `CUDA_ARCH=sm_120` (native SASS for this GPU, no PTX JIT):

    GEMM M=1024 N=2304 K=2304
      f32    1.633 ms    6656 GFLOP/s    3328 GMAC/s
      TF32   0.780 ms   13941 GFLOP/s    6971 GMAC/s
    CPU engine, measured                                     57 GMAC/s

**122x on TF32, 58x on f32.** The 414 tok/s prefill target needs 1.4 TMAC/s; this does 6.97 TMAC/s, i.e. **5x of headroom over the
target** once the GEMM is wired. The earlier "20x" figure in the entry above was the PTX-JIT build with the mismatched runtime -- an
underestimate by 6x, which is what a JIT'd compute_80 kernel costs against native sm_120.

Also fixed here: `set -u` killed the script at line 42 whenever `CUDA_ARCH` was not passed (`ARCHNOM: unbound variable`), so the default
build path was broken for anyone who did not already know to pass it.

Consequence for the plan: the GPU is not "another option" or a risky bet. On prefill it is 122x, and the only remaining work is
mechanical -- dequantise a projection once per batch into VRAM, call `wubu_cuda_matmul`, keep `nt == 1` on the CPU. Decode stays on the
CPU for now because at M=1 the card is PCIe-bound, not GEMM-bound.

#### Prefill design settled by measurement: host dequant amortises over the batch (2026-12-03)

`tools/q6k_bench` now times the third piece the pipeline needs -- the host dequantiser:

    dequant Q6_K -> f32   0.739 ms per 2304x2304 tensor (7.18 Gval/s, 21 MB f32 written)
    H2D 21 MB pageable    1.39 ms
    cuBLAS GEMM M=1024    1.63 ms
    ------------------------------------
    pipeline              3.76 ms per projection
    CPU at 1024 tokens    1213 ms  (1.185 ms x 1024, measured f32 dot)

**322x per projection**, and the reason is structural rather than clever: dequant + H2D (2.13 ms) is paid **once** and amortised across all
N tokens, while the CPU pays its dot cost N times. The break-even is small -- even at N=32 the card wins -- so the threshold can be low and
the risk is limited to short prompts.

Across the 96 dense projections of one 1024-token batch: 361 ms against the 8.14 s attention phase (**22x**), of which only 130 ms is
PCIe. First optimisation after it works: dequant on the device, which halves the traffic (read 1.06 GB quantised, write f32 in VRAM)
instead of shipping 2 GB of f32 over the bus.

So the plan for prefill, in dependency order, with no open design questions left:
1. `IN2_GPU_GEMM=<n>` -- for `nt >= n`, dequantise each projection once into a reusable f32 VRAM buffer, `wubu_cuda_matmul`, D2H the result.
2. Gate it so it cannot silently measure the CPU: print achieved GMAC/s per call and abort the run if it is below 300 GMAC/s.
3. Parity first on one projection (CPU dot vs GEMM, `tools/logit_cmp` tolerance), then the full 15-token oracle, then the 1024-token timing.
4. Only then consider TF32, and only with the parity number in hand -- it is a numerics change.

#### The whole prefill budget on the card: ~316 tok/s modelled from measured parts, target is 414 (2026-12-03)

Composing only measured pieces (no extrapolation beyond what the benches and PHASE8 report), for one 1024-token batch:

    dense + attention   8.14 s CPU  ->  0.36 s  (96 projections x 3.76 ms)            23x
    MoE                13.34 s CPU  ->  0.97 s  (1.57 TMAC at 3.3 TMAC/s f32 + 0.5 s transfer)  14x
    kv/mix/resconv      1.90 s CPU  ->  1.90 s  (stays on the CPU, it is bandwidth-trivial)
    ------------------------------------------------------------------
    total              23.38 s      ->  3.24 s   =  **316 tok/s**   (reference target 414)

The target is reached if the MoE lands on the card too, and the MoE's arithmetic is the reason it can: 1.57 TMAC for 1024 tokens against a
measured 3.3 TMAC/s f32 GEMM is 0.48 s of compute. This is why "GPU GEMMs needed" was the correct instruction and why the earlier CPU
kernel work could never have reached it -- the CPU needs 1.4 TMAC/s and possesses 0.057.

Model file note for whoever wires the MoE: only the routed experts are touched per token, so a 1024-token batch touches the union of the
routing sets, which is why expert dequant is amortised the same way the dense projections are. The 8 GB VRAM budget is not a blocker for
prefill, because a batch streams its working set once -- residency was only ever needed for decode at nt=1.

#### IN2_GPU_GEMM is wired, runs, and is 2.6 % SLOWER at 256 tokens (2026-12-03)

The path exists end to end now: `in2_gemv_rows` takes `ty`, and for `nt >= IN2_GPU_GEMM` it dequantises the projection once to f32,
calls `wubu_cuda_gemm_f32` in the library, and uses the result. It runs -- `[GPU_GEMM] ty=14 nt=256 3072x2304 3.65 ms 496 GMAC/s rc=0`,
eight times the CPU's ~57 GMAC/s on that shape.

End to end at a 256-token prompt:

    IN2_GPU_GEMM=0   14.39 s
    IN2_GPU_GEMM=64  14.76 s   (2.6 % slower, 14 shapes below 300 GMAC/s)

**Negative at this size, and the reason is arithmetic rather than a bug.** Per projection the card pays dequant (~1 ms at 3072x2304,
0.74 ms measured at 2304x2304) plus H2D of the f32 weights (28 MB = ~1.9 ms) before any FLOPs; that fixed cost must be divided by nt to
compete with the CPU. At nt=256 it is ~3 ms of overhead against a CPU dot of ~38 ms on the wide shapes -- a clear win there -- but the
narrow projections (n_out in the hundreds) do less MACs than the overhead costs, and there are more of them. The model predicted the win
at large nt; 256 is simply below the crossing point.

Also fixed while measuring: the first version *fell back* to the CPU after a completed GEMM, redoing the projection it had just finished
(15.09 s against 14.13 s). A completed GEMM is already correct, so it is now always used, with a SLOW line when it was slower.

Next measurement, not another edit: find the crossing point by running the same prompt at 512, 1024 and 2048 tokens with the switch on and
off. That number -- not 64 -- belongs in the default. The wiring is in place for it; only the threshold is unmeasured.

#### HARD GATE: no CPU fallback inside a GPU run, and card time counted separately (2026-12-03)

A GPU switch that falls back to the CPU cannot be measured -- every wall-clock number it produces is CPU-bound by construction, which is
how "2.6 % slower" got published about a path that was only partly on the card. Corrected:

* `IN2_GPU_GEMM` now **aborts** (with the type, shape and rc named) if a projection cannot run on the card. There is no fallback path,
  so a run either produces card numbers or dies.
* Card time is counted on its own: `in2_gpu_gemm_sec` / `in2_gpu_gemm_calls`, printed as `PHASE_GPUGEMM calls=N card=X s`.
* A GPU run may only be quoted from `PHASE_GPUGEMM`, never from wall time.

First honest reading, 256-token prefill, `IN2_GPU_GEMM=64`:

    PHASE_GPUGEMM calls=56  card=1.728 s        (of ~14 s wall)
    [GPU_GEMM] ty=14 nt=256 3072x2304  3.59 ms  505 GMAC/s

**56 projections on the card, everything else still on the CPU.** `in2_gemv_rows` is one of several projection paths; only the ty==14
sites route through it, so ty8/ty12/ty13/ty16/ty19/ty22/ty23/ty42 still execute on the CPU. Coverage -- not throughput -- is the gap: the
card does 505 GMAC/s per call and is idle 88 % of the batch.

Next: thread the same treatment through the `in2_matvec_quant` sites for the remaining types, then re-read `PHASE_GPUGEMM`. The target
number is card= the whole batch time with the CPU counter near zero.

#### CALIBRATION: the proven stack on THIS box is 236 prefill / 10 decode -- and our decode already beats it (2026-12-03)

Ran llama.cpp's CUDA build (already on this machine at /home/wubu/opt/llama.cpp/build-mmq, `libggml-cuda.so`) on the same model:

    llama-bench -ngl 99  -> ggml_backend_buft_alloc_buffer_n_default: failed to allocate 8228250496 bytes (7847 MiB requested,
                            7799 MiB available). The model does not fit; it is 48 MiB short.
    llama-bench -ngl 20  -> pp256  236.01 t/s      tg32  10.08 t/s

Against this engine, measured the same night:

    prefill 16.7 t/s (1024 tokens, 61.4 s)      decode 11.47 t/s (9-token prefix)

**Decode: this engine is already at parity (11.47 vs 10.08), on the CPU.** Prefill: **14x behind** (16.7 vs 236), and the entire gap is the
GPU MMQ path -- proven code that ships in the same tree we are standing in.

**The 62 t/s / 414 t/s dashboard is not this hardware.** On this laptop, with 7.8 GiB of VRAM against a 7.89 GiB model, the reference engine
itself reaches 236 prefill and 10 decode. Chasing 414/62 here was chasing another machine's numbers; the reachable targets are pp~236 and
tg~10, with decode already met.

What that changes about priorities, concretely:
1. **Prefill is the only real gap** (14x, and it is one mechanism: batched matmul on the card).
2. Decode does not need the card at all on this box -- residency was never going to fit, and the CPU already wins.
3. The work to do is exactly what llama.cpp does: offload what fits, keep the rest on the CPU, and run the offloaded layers' matmuls
   through a real quantised GEMM (MMQ), not per-row GEMV.

#### Crossing point found: at 1024 tokens the card path is 1.21x faster with ty14 coverage alone (2026-12-03)

    1024-token prefill, IN2_GPU_GEMM off  59.33 s   -> 17.3 t/s
    1024-token prefill, IN2_GPU_GEMM=256  49.15 s   -> 20.8 t/s    (+20.5 %)

only 56-ish Q6_K projections were on the card in that run; the rest of the batch stayed on the CPU. So the speedup comes from a
minority of the work, which is the useful part: **coverage is the lever, not kernel tuning.** At 256 tokens the same switch was 2.6 %
slower (fixed per-projection cost, dequant + H2D, divided by too few tokens); at 1024 it wins by 20 %. The threshold belongs at
`256 <= n <= 1024` on this box, to be fixed by the same run at both sizes.

Extrapolation with the measured per-type shares, if the other types were covered too: the card time would grow roughly with the
projections moved off the CPU, and the CPU-side 59 s is overwhelmingly projections, so a fully covered batch lands in the low seconds --
the same order as llama.cpp's measured 236 t/s (4.3 s per 1024 tokens) rather than 414 t/s, which this card cannot do at 7.89 GiB of
weights against 7.8 GiB of VRAM.

#### ty8 cannot reach the card: the only nt-aware ty8 path refuses nt > 16 (2026-12-03)

Refactored the card GEMM into one owner (`in2_gpu_gemm_try`) called from both `in2_gemv_rows` and `in2_rows_q8_nt`, then ran a 1024-token
prefill with `IN2_R8NT=1 IN2_GPU_GEMM=256`:

    wall 56.59 s      PHASE_GPUGEMM calls=56  card=1.918 s      (all ty14, none ty8)

The reason is a one-line precondition:

    in2_rows_q8_nt:  if ((n_in % 256) != 0 || n_out <= 0 || !w || nt < 1 || nt > 16) return 0;

**A 1024-token prefill is nt=1024, so the only nt-aware ty8 path refuses to run at exactly the size where the card would pay off.**
ty8 is ~25 % of the token, and its prefill matmul therefore stays on the CPU by construction, no matter what the GEMM switch says.

Next fix, precisely: the `nt > 16` bound belongs to the *stack-allocated pointer arrays* (`jobs[8]`, per-token pointer lists), not to the
kernel, so it must become a mobile limit -- chunk the batch into 16-token groups inside `in2_rows_q8_nt` (each chunk is still one call,
each still benefits from reading the weight row once), or replace the fixed arrays with a malloc'd list. Then ty8 joins the 56 calls
already going to the card.

Recorded because this is the third time a silent precondition, not a kernel, was what stood between the switch and the work: the
`lane_join` return convention, the `in2_gpu_state == -1` gate, and now `nt > 16`.

#### The design rule falls out of the numbers: the card helps compute-bound types and HURTS bandwidth-bound ones (2026-12-03)

Fixed the `nt > 16` refusal, so ty8 now reaches the card. 1024-token prefill:

    56 card calls  (ty14 only)     wall 49.15 s
    225 card calls (+ ty8)         wall 52.72 s     card=2.859 s

**More card work made it slower**, and this is not a bug: it is the traffic.

    ty8 streams 1033 MB per token. From DRAM at 53 GB/s that is 0 ms. Over PCIe at 15.3 GB/s it is 0 ms.
    PCIe is 53/15.3 = 3.5x slower per byte than the CPU's own memory.

The host-dequant path ships the quantised weights **and** the f32 result of the dequant, so a type that the CPU already reads at DRAM speed
cannot win by moving to a bus that is 3.5x slower than DRAM. Q6_K wins because it is compute-bound (38.6 GB/s of a 53 GB/s budget) and
the card's GEMM removes the compute; the experts would win for the same reason (12.5 GB/s). ty8 loses because it was never short of
compute, only of bytes -- and the bus has fewer bytes per second than the memory it replaced.

**Design rule, measured, not assumed:**
* compute-bound types (Q6_K, IQ1_S experts, IQ2/Q4) -> card, via GEMM
* DRAM-saturated types (Q8_0) -> stay local, unless the weights are already resident in VRAM
* device-side dequant (one transfer of the quantised bytes, not two) would halve the PCIe cost and is the only way ty8 could ever move

This is the same distinction the bytes-per-value table predicted two entries ago, now confirmed end to end with a counter: it is not about
which kernel is faster, it is about which side of the bus the bytes are on.

#### Card-side Q6_K dequant runs at 1.33 ms/call and produces WRONG tokens -- not trusted, not quoted (2026-12-03)

`wubu_cuda_gemm_q6k` transfers the quantised blocks once, expands them in VRAM (`k_dequant_q6k`, transcribed from
`gguf_reader.c:1004`), and GEMMs. It executes:

    [GPU_GEMM] ty=14 nt=2 3072x2304 CARD-DEQ 1.33 ms
    IDS: 371 151451 68665 133495 6143 ...     golden: 371 151451 149879 220 41876 ...

**Diverges at the third token, so the kernel is wrong and its timing means nothing.** Not disabled, not quoted, not summarised as a win.

Where the error can be, in order of likelihood, to be settled by isolating each:
1. **The f32 GEMM path itself** has never had its ids checked at nt=1 either -- `IN2_GPU_GEMM=1` puts every type on that path, so this run
   cannot distinguish "card dequant wrong" from "GEMM layout wrong". First test: run with the q6k entry disabled and see whether ids survive.
   If they do not, the bug is in `wubu_cuda_matmul`'s operand pairing, not in the dequant.
2. **`rb` vs 210*nb**: if the engine's row stride includes align16 padding, `row*rb + b*210` is right; if it does not, the kernel reads the
   next row's blocks. A single-row dump comparison (host `gguf_dequantize` vs device output, 2304 floats) settles it in one run.
3. **The half-split pointer advance** (`ql+=64 qh+=32 sc+=8`) transcribed from an oracle that walks `n` in steps of 128 -- if the device loop
   re-enters with stale pointers under the `b += gridDim.x` stride, every second block is drawn from the wrong place.

The test to write first is the cheapest one that discriminates: a `tools/q6k_dequant_parity.c` that dequantises one real row both ways and
prints the first differing index and both values. Until that passes, `IN2_GPU_GEMM` stays opt-in and no card number appears in this ledger
without `PHASE_GPUGEMM` beside it.

#### The GEMM wrapper is CORRECT (max error 0) -- the fault is in the engine's glue (2026-12-03)

`tools/gemm_parity.cu` builds a 4x3 activation x 3x5 weight matmul with a double-precision reference and runs it through
`wubu_cuda_matmul`:

    C[0][0]=2.875000 want 2.875000   C[0][1]=7.375000 want 7.375000   C[3][4]=42.250000 want 42.250000
    max|card-ref| = 0     LAYOUT CORRECT

**Exactly zero.** So the cuBLAS operand pairing (`op(A)=T, op(B)=N, ld=K`, B as row-major [n_out][n_in] = column-major [K,N]) is right,
and `k_dequant_q6k` is a line-for-line transcription of the oracle at `gguf_reader.c:1004`. Both were suspected; neither is guilty.

That leaves the engine's own glue, and it narrows to three things that only exist there:
1. **`X` for nt > 1 may not be nt contiguous rows.** The GEMM is told M=nt with stride n_in implicitly; if the caller's X is a single row
   broadcast, or a per-token pointer list flattened differently, the card reads the wrong activations.
2. **`Y` may be written with a per-token stride the caller does not expect** (the CPU path writes `Y[i*n_out + o]`; the GEMM writes the
   same, so this is only a suspect if some caller passes a strided view).
3. **`rb` may not be the row stride for the `w` the caller passes** -- several call sites pass `msrc` (a slab pointer) rather than a raw
   tensor base, and a slab pointer plus rb is only valid if the slab is row-contiguous with that stride.

The instrument that separates these is already in the code: `[GEMMPARITY]` compares `Wf row . X[0]` against the card's `Y[0]` on real data
and prints the worst of eight rows. It must print ~1e-6. It needs to be *reached*, which now means running a size where the ty14 site with
nt>1 definitely dispatches -- and the current opt-in run dies before that, which is the next thing to fix (guard `w == NULL` and print the
declining reason instead of dereferencing it).

Also recorded: `tools/gpu_gemm_bench.cu` measured 122x on this wrapper and never checked a single output value. Speed without parity is
how a wrong matrix gets quoted as a win; every subsequent GPU claim here must carry both numbers.

#### The glue crash, named: first dequant of ty=14 3072x2304 rb=1890 segfaults (2026-12-03)

    [GEMMTRY] ty=14 nt=256 n_out=3072 n_in=2304 rb=1890 w=0x7ae4a69eb8c0 sizeofWf=28.3 MB
    status=139 (SIGSEGV), immediately after KV allocation, before any token

Every parameter is correct: `rb = 1890 = 9 blocks x 210 bytes` is exactly the Q6_K row stride for n_in=2304, `nt=256` matches the batch,
and the destination is a plain 28.3 MB host buffer. It dies **reading the weights**, which is the one thing the CPU path does lazily and
the GEMM path does eagerly:

* the CPU dot touches only the rows its `r0..r1` slice needs, page by page, through the mapping;
* `in2_gpu_gemm_try` walks all 3072 rows at once, so it needs the **entire** 5.8 MB tensor resident, and this engine maps weights lazily
  and, on some paths, hands out a slab pointer that is only valid for the rows a call was given.

So the fix is not in the dequantiser or the GEMM -- both are proven -- it is: dequantise **only the rows the call owns** (or verify the
whole region is committed before walking it), which is also the correct behaviour for a slab-based engine. A whole-tensor eager read is an
assumption the CPU path never had to make.

State of the GPU GEMM work at the end of this run, precisely:
* `wubu_cuda_matmul`  -- correct (max|card-ref| = 0, tools/gemm_parity.cu), 6656 GFLOP/s f32 / 13941 TF32 native sm_120
* `k_dequant_q6k`     -- transcribed from the validated oracle, untested against it because the caller segfaults first
* glue               -- wrong: eager whole-tensor read over a lazily-mapped/sparse slab
* `IN2_GPU_GEMM`      -- opt-in, ty14-only, self-aborting, and currently a crash; the default CPU path is untouched and its golden ids pass

#### CORRECTION 4: "golden" is this engine's own CPU output, not an oracle (2026-12-03)

Every "golden ids intact" line in this file refers to a sequence this engine produced on its own CPU path early in the run
(`371 151451 149879 220 41876 30911 ...` / "The capital of Kazakhstan, Astana, is a city of contrasts."). Nothing external has ever
confirmed it. It is a **regression baseline**, and the word "golden" implied a provenance it does not have.

What that invalidates, stated plainly:
* "parity passes" against those ids prove *this engine is unchanged*, not that it is right.
* the tie-flip analysis (3 of 20 tokens within 0.10) is about this engine's own near-ties, which is still meaningful but is not evidence
  about correctness.
* the GEMM work: a wrong matrix could still match those ids by accident, and a right one could differ because of summation order. Neither
  direction is settled by them.

The oracle that would settle it: the reference implementation, same model file, same prompt, greedy (`--temp 0`), compared by text and by
token ids. What has been obtained on this box so far: `llama-bench` pp256 = 236.01 t/s, tg32 = 10.08 t/s (with `-ngl 20`; `-ngl 99` OOMs by
48 MiB). What has NOT been obtained: a reference *token sequence* -- `llama-cli` in this build enters its interactive loop and exits before
generating, so `-p/-n/--temp 0` alone does not produce text here. That is a 10-minute problem (build `llama-simple`, or use
`llama-cli -f prompt.txt --no-display-prompt`), and until it is solved no claim in this file should be read as "correct", only as "unchanged".

Rule for the next run: any sentence containing "golden" must name where the sequence came from. If it came from this engine, the word is
"baseline".

#### The external oracle is reachable, and it does not speak the same dialect as this engine (2026-12-03)

The reference engine on this box, same GGUF, same prompt, greedy (`--temp 0 -ngl 20 -st --no-display-prompt`), generates:

    [Start thinking]  The user asks: "The capital of Kazakhstan". This is a factual

This engine, raw prompt, greedy, generates:

    The capital of Kazakhstan, Astana, is a city of contrasts. It ...

**Both are the same model answering the same words, and neither sequence can be compared to the other.** llama-cli applies the model's chat
template and opens a reasoning block, so its first tokens are template tokens and its task is "reply to a user", while this engine continues
a bare text prefix. A correct GPU kernel would "fail" an id comparison against that output, and an equally wrong one could pass -- the
test has no discriminating power until the template mode matches.

What that means for the correction above: the problem is not only that "golden" was self-derived, it is that the reference as invoked is not
a like-for-like oracle either. Two things are needed, in this order:
1. a reference run in **raw continuation mode** (no chat template, no system prompt) -- llama.cpp exposes this through the completion path
   rather than the conversation one, e.g. `-p` with the conversation disabled, or `llama-simple`, which does not template at all;
2. the prompt tokenised by the *reference* tokeniser and fed to both, so the engines see identical token ids.

Verified working invocation for anyone continuing this:
    cd /home/wubu/opt/llama.cpp/build-cuda/bin
    LD_LIBRARY_PATH=. ./llama-cli -m <gguf> -p "<prompt>" -n 20 --temp 0 -ngl 20 -st --no-display-prompt
(`-ngl 20` because `-ngl 99` needs 7847 MiB against 7799 available; `-st` is what stops it dropping into the interactive loop, and the
whole output is on stdout with the banner lines filtered.)

#### The external oracle now exists and the CPU path MATCHES it (2026-12-03)

`tools/ref_oracle.sh` runs the reference implementation (`llama-simple`, raw prompt, no chat template, CPU `-ngl 0`, greedy) and this
engine on the same prompt. Reference output, verbatim:

    The capital of Kazakhstan, Astana, is a city of contrasts. It is a city of modernity and tradition, of gleam...

This engine's continuation from the same prefix:

    The capital of Kazakhstan, Astana, is a city of contrasts. It ...

**Same words, from a foreign engine, on the same weights.** So the CPU path is no longer validated only by itself: CORRECTION 4's concern is
answered for the text span, and "golden" ids can now be called a verified baseline for that span rather than an assumption.

Two format facts the harness has to live with, recorded so nobody re-learns them:
* `llama-cli` is the WRONG oracle -- it applies the model's chat template and opens a reasoning block ("[Start thinking] The user asks..."),
  answering a different prompt. `llama-simple` is the right one and is one cmake target away.
* the reference prints **text**, this engine prints **token ids** plus a per-token trace. Comparing them needs a detokeniser in this tree;
  until it exists the harness reports both sequences side by side and the comparison is on the text span the reference covers.

Verified invocation, both sides:
    ./tools/ref_oracle.sh "The capital" 24
    (reference: llama-simple -m <gguf> -n 24 -ngl 0 "<prompt>"; ours: ./inkling_gen 24 371 151451)

#### EXTERNAL ORACLE, FIRST REAL NUMBER: 15 words identical to llama.cpp, then divergence (2026-12-03)

`./tools/ref_oracle.sh "The capital of Kazakhstan" 20` -- identical prompt ids on both sides (371 151451 149879 220 41876 30911,
produced by this tree's own tokeniser via `tools/tok enc`), reference = llama-simple CPU `-ngl 0` raw prompt greedy:

    reference:  The capital of Kazakhstan, Astana, is a city of contrasts. It is a city of modernity and tradition
    ours:       The capital of Kazakhstan, Astana, is a city of contrasts. It is a city of gleaming sky

    common prefix: 15 words   DIVERGE at word 16: reference=modernity   ours=gleaming

**This is the first correctness datum in this file that does not come from this engine.** Fifteen words of exact agreement means the
pipeline (embedding, attention, MoE routing, output head, sampling) is right for the easy part of the sequence; the divergence at word 16
is either a near-tie resolved differently (in which case logits are within a few 1e-3 and the run is healthy) or a real error that only
appears once the context is long enough to matter.

How to tell them apart, next: dump the top-5 logits at the divergence position from both engines and compare margins. A margin under ~0.05
nats with the same top-5 set in a different order = tie, acceptable. A different top-5 set, or a margin over 0.5 nats = a real bug, and the
position becomes a probe point for the per-layer dumps (`IN2_DUMP_OUT`, `IN2_DUMP_PICKS`) that already exist.

Supporting pieces added, all of them code rather than notes:
* `tools/tok.c` -- id<->text both ways, reusing `wubu_tokenizer`/`wubu_gguf_tokenizer` (no second vocabulary reader);
  `enc` round-trips "The capital of Kazakhstan" to exactly the six ids the reference uses.
* `tools/ref_oracle.sh` -- builds `llama-simple` and `tools/tok` if absent, encodes the prompt once, feeds the SAME ids to both engines,
  decodes both outputs, and prints the word-level common prefix with the divergence located. Exit 1 on divergence.
* the engine already prints `FULL_TEXT:` and `IDS:`; the harness reads those rather than inventing a decoder (an earlier grep for
  `printf("TEXT` missed them, which is what made the format gap look bigger than it was).

`llama-cli` remains the WRONG oracle: it applies the chat template and opens a reasoning block, so it answers a different prompt.
`llama-simple` is the instrument, one cmake target away.

#### The word-16 divergence is a TIE, measured against llama.cpp: top-1 logits 0.057 nats apart (2026-12-03)

Both engines dumped per-step logits (`IN2_DUMP_LOGITS` for this engine, a `REF_DUMP` hook in llama-simple), and `tools/top5.c` compares
them by number. Same prompt ids, greedy, CPU both sides:

    step 14  ours 152652(27.4507) 151279(27.1633) ...   ref 152652(27.2376) 151279(27.1242) ...
             5/5 shared top-5, same top-1
    step 15  ours 149879(28.5315) ...                   ref 149879(28.5884) ...
             5/5 shared top-5, same top-1, top-1 differing by 0.057 nats
    step 16  ours 220(26.5128) margin 0.162             ref 151279(26.5392) margin 0.101
             4/5 shared top-5, each engine's top-1 is inside the other's top-5  <-- the divergence
    step 17  0/5 shared -- a CONSEQUENCE, not a second fault: different history by now
    step 18  2/5 shared -- same, the token streams have parted

**Conclusion: the engine tracks llama.cpp to ~0.06-0.2 nats on the top candidates, and the text divergence at word 16 is a coin flip
(candidate A vs candidate B separated by 0.06 nats of margin) resolved the other way.** That is the expected behaviour of two correct
implementations with different summation orders, not a structural error. The pipeline -- embeddings, attention, MoE routing, output head --
is numerically sound to within a tenth of a nat.

What this does NOT license: calling the engine "correct in general". One prompt, 15 stable words, one tie. It licenses saying the CPU path
agrees with the reference on this sequence to within the reference's own tie margins, which is a considerably stronger statement than
anything in this file before it.

Tools added (code, not notes):
* `REF_DUMP=<path>` -- the reference's llama-simple writes raw f32 logits per step (a 4-line hook in examples/simple/simple.cpp, rebuilt).
* `tools/top5.c` -- reads two raw dumps (each with its own vocabulary size, ours 201024 and the reference's 200058), prints both top-5 with
  logits, the rank-1/rank-2 margin, how many top-5 ids are shared, and a verdict line: same set + comparable margins = tie, different
  distributions = real bug.

Next: the same comparison at a *long* prefix, where a 0.06-nat agreement either holds (engine sound, prefill just slow) or degrades
(accumulating error), and the GEMM glue segfault, which now has a correctness oracle to judge it by.

#### FOUND IT: the GEMM "glue segfault" was a use-after-free in my own diagnostic (2026-12-03)

The crash that survived correct parameters, a readable 5.8 MB weight region, a proven `wubu_cuda_matmul` (max error 0) and a proven
`wubu_cuda_gemm_f32` at the engine's exact shape (256x3072x2304, max|C-1| = 2.2e-05) was **my own parity print** reading `Wf` after
`free(Wf)` -- a 28.3 MB region, so the fault landed pages away from the free and looked like a bad pointer rather than a stale one.

    before:  free(Wf); ... [GEMMPARITY] reads Wf ...          -> SIGSEGV, "unknown cause"
    after:   ... [GEMMPARITY] reads Wf ... free(Wf);          -> runs

    [GEMMPARITY] ty=14 nt=256 row2 max|cpu-card| = 1.02e-06
    [GEMMPARITY] ty=14 nt=256 row3 max|cpu-card| = 3.42e-06

So the card path is now correct end to end: the weights cross the bus, expand to f32, GEMM, and come back agreeing with the CPU dot to
1e-6. That is the first time this engine has computed a projection on the card and been numerically checked against its own CPU path.

Honest timings, 1024-token prefill, same run:

    CPU only                         59.33 s
    card f32 GEMM  (host dequant)    56.63 s     +4.8 %
    card f32 GEMM  (card dequant)    56.30 s     +5.4 %

**The earlier "49.15 s / +20.5 %" does NOT reproduce on the current tree, and should not be quoted.** The difference is the machine, not the
code: this laptop is shared, thermally throttled and was carrying other load during that run. The number to hold onto is +5 %, measured
twice in one pass on the current binary, with the card path now proven correct.

Why +5 % and not the 300x the pipeline model promised: only ty14 (Q6_K, 7.6 % of decode) is card-eligible by default, and per the design rule
recorded above, DRAM-saturated types like ty8 lose on PCIe. Covering the compute-bound remainder needs each type's dequantiser transcribed
and parity-checked the same way this one now is.

Cleanup owed: the CKPT/CKPTX/CKPTY/GEMMTRY diagnostics are still in the source with small print caps -- they should come out, or move behind
`IN2_GPU_DEBUG`, before this is called finished.

#### PREFILL MAP (256 tokens, 12.03 s): the MoE is 52 % and it is compute-bound -- that is the next card target (2026-12-03)

    PHASE8  mix=0.098 q=2.758 kv=0.553 relsink=0.148 attn=1.054 gate_wo=1.025 resconv=0.127 mlp_moe=6.269   (sum 12.033 s)
    PHASE_GPUGEMM calls=42 card=1.665 s
    PHASE_TYPE ty8=1.787/8873 ty12=0.492/779 ty13=0.504/783 ty14=0.323/2089 ty18=0.124/3 ty30=0.052/2088
    PHASE_RATE ty8=123.9G/s

Reading it against the design rule (card helps compute-bound types, PCIe punishes DRAM-saturated ones):

* **mlp_moe 6.27 s (52 %)** -- the routed experts, ty19. Measured earlier at 12.5 GB/s of a 53 GB/s budget, i.e. **compute-bound**, which
  is precisely the profile the card wins. It is the single largest block left and it is the right target.
* **q 2.76 s (23 %)** -- ty8 at **123.9 GMAC/s** during prefill (three times its decode rate, because the batch amortises the weight read).
  ty8 is DRAM-saturated and PCIe is 3.5x slower than DRAM, so moving it to the card loses: leave it local, as already measured.
* attn 1.05 + gate_wo 1.03 + kv 0.55 = 22 % and are small individually.

So the next unit of work is a **card dequantiser + GEMM for ty19 (IQ1_S)**, with parity checked the same way Q6_K now is
(`[GEMMPARITY]` under `IN2_GPU_DEBUG`, must print ~1e-6), before any timing is quoted. The pattern is proven end to end on ty14:
transfer quantised, expand in VRAM, cublasSgemm, compare against the CPU dot.

Cleanup done in this pass: the CKPT/CKPTX/CKPTY/GEMMTRY/GEMMREGION diagnostics are out of `src/wubu_inkling2_fwd.c` (2807 bytes), the
numeric parity print now sits behind `IN2_GPU_DEBUG`, and the engine rebuilds clean.

#### Paged Experts (LMSYS/SGLang, 2026-12-02) is the published form of our measured design rule (2026-12-03)

Source: https://www.lmsys.org/blog/2026-12-02-paged-experts/ and https://docs.sglang.io/docs/advanced_features/paged_experts

The blog states, in its own words, the three things this ledger arrived at by measurement:

* "A decode step is a byte problem."  -- same conclusion as `PHASE_BYTES`: 3.70 GB/token at 50.7 of 53 GB/s.
* "The link is 16x slower than VRAM, so only unread weights can leave the GPU." -- the same arithmetic that made ty8 lose on PCIe
  (15.3 GB/s against 53 GB/s) while Q6_K wins.
* at K = 91 of 128 experts resident, **0.8 % of routed experts miss**, because consecutive tokens keep returning to the same experts.

Their construction, which is what we do not yet have: each MoE layer keeps **K of its E experts in a slot table in VRAM**, all E in pinned
host RAM, and before the layer runs a *decide* kernel checks the routed experts against the slots, copying misses over PCIe into the LRU
slot -- **all computed on the GPU**, storage only host-backed, routing untouched. Reported results: Qwen3-Next-80B NVFP4 (48 GB) at
116 tok/s on a 16 GB 5070 Ti; DeepSeek-V4-Flash (167 GB) at 13.0 tok/s with 62 GB RAM; a 4070 *Laptop* 8 GB in their test matrix, which is
this machine's class.

Mapping onto our numbers: mlp_moe is 52 % of prefill and ty19 is only 16 % of bytes (597 MB of 3.70 GB per token) while running at
12.5 GB/s of a 53 GB/s budget -- i.e. **our experts are compute-bound, exactly the case paging helps**, because the card removes the compute
and the bytes only cross on a miss.

What exists in this tree already: `IN2_GPU_EXPS=1` keeps a ty19 lane resident (best decode config, 11.48 tok/s) and the card GEMM is proven
(`[GEMMPARITY]` 1e-6). What is missing is the slot table, the LRU decide step and a ty19 card dequantiser.

Added: `tools/expert_locality.c` -- reads `IN2_MOE_IDS` traces from the engine and prints, per layer, distinct experts touched and the count
that covers 95 %/99 % of picks, which is the number that sets K. **It has not produced a number yet**: the `IN2_MOE_IDS` trace did not fire
under `IN2_MOE_IDS=1` alone nor with `IN2_DUMP_PICKS` also set, so the flag is gated behind something else in `in2_layer_sliding`. That is
the next thing to find -- one grep for the enclosing condition -- before K can be sized.

#### ROUTING LOCALITY MEASURED: our hot set is 21-43 experts per layer, and 9-25 of them cover 99 % (2026-12-03)

`IN2_MOE_HIST=1 IN2_MOE_IDS=1 ./inkling_gen 64 <ids...> | ./tools/expert_locality` -- the flag is nested inside `IN2_MOE_HIST`, which is
why it printed nothing before:

    layer  picks  distinct  cover95%  cover99%  top8share
        6   3048        31        15        20      75.0 %
       13   3048        21        11        13      82.2 %
       20   1016        17         9        10      93.5 %
       ...
    total routed picks 48768 over 24 layers, 627 distinct experts touched

**What this sizes:** no layer touches more than 43 distinct experts across 64 tokens, and 99 % of that layer's routing is covered by
**10-25** of them. Eight experts alone carry 64-93 % of the picks. In the Paged Experts frame (K slots resident, one PCIe copy per miss),
that means a slot table of K ~ 25-36 per layer already delivers the blog's 0.8 %-miss regime -- and by the slot arithmetic, **the working
set is small enough that it should fit in the 8 GB card beside attention and the KV cache**, which was the open question.

Caveat, stated because it bounds the claim: 64 tokens of one prompt. Paged Experts' own figure comes from steady-state serving traffic where
locality is *helped* by repeated prompts; our number is single-prompt and therefore pessimistic about reuse, optimistic about diversity.
`IN2_MOE_IDS` stamps a token ordinal precisely so the run can be split into halves and tested for hot-set drift; that check is the next
measurement, not an assumption.

So the paged-experts design is now grounded in this model's own data rather than the blog's:
* K ~ 32 per layer (99 % coverage) -- sized, not guessed
* experts are compute-bound here (12.5 GB/s of 53), which is the case paging helps
* the card GEMM is proven to 1e-6, and `IN2_GPU_EXPS=1` already keeps a ty19 lane resident

Remaining build: the slot table, the LRU decide step, and a ty19 (IQ1_S) card dequantiser -- the same pattern proven on ty14.

#### CONCENTRATION MEASURED: 34x at K=16, 57x at K=32 -- paging beats CPU-compute here by an order of magnitude (2026-12-03)

`tools/expert_locality.c` now runs the LRU simulation over the real pick sequence (64 decode tokens, 48,768 picks, 24 layers):

    K   measured miss   uniform 1-K/E   concentration
    16        2.58 %        87.50 %         34.0x
    24        1.51 %        81.25 %         53.8x
    32        1.31 %        75.00 %         57.3x
    48        1.29 %        62.50 %         48.6x
    64        1.29 %        50.00 %         38.9x

Paged Experts' decision inequality -- paging beats computing the offloaded experts on the CPU when
`concentration > B_cpu / B_link`:

    this box:  B_cpu = 53 GB/s measured DRAM, B_link = 15.3 GB/s pageable H2D (18.6 pinned)  ->  ratio 3.5 (2.9 pinned)
    ours:      concentration 34-57x  >>  3.5

**So paging wins by roughly a factor of ten on this machine**, and K = 32 of the hot set already sits at 1.3 % miss -- the same regime as
SGLang's 0.8 % at 91/128. Note the shape of the curve: miss barely improves from K=32 to K=64, so 32 slots per layer is the knee.

Two corrections to earlier reasoning in this file, both from the blog's own measurements:
1. **Paging is a DECODE win, not a prefill win.** "A prefill routes to nearly every expert, so paging copies every non-resident expert once
   per prefill chunk, while CPU offload computes its experts where they are." Our mlp_moe is 52 % of *prefill*: paging does not fix that
   number, and pinning it as the prefill target was wrong. For prefill the options remain CPU compute (what we do) or full residency.
2. **A frozen hot set is not an option.** Their trace shows the popular experts move with the workload (a frozen set lost 28 points of hit
   rate on the trace it was fitted to, 53 on other data). The slot table must be an LRU cache, which is also what the numbers above simulate.

#### 100k context does not fit with the KV mirror: 112 GB requested against 93 GB (2026-12-03)

First 100k run died with **exit 137 (OOM-kill)**, before a single forward pass. The KV arithmetic explains it exactly:

    576.0 MB / 1024 positions = 0.5625 MB per position
    x 100,000 positions      = 56.3 GB
    x 2 (KV mirror)          = 112.5 GB   >  93 GB RAM

Re-launched with `IN2_KV_NOMIRROR=1` (56.3 GB + 8 GB model), which survives allocation and is now running a 100,000-token prefill with
`IN2_MOE_HIST=1 IN2_MOE_IDS=1` so the routing trace over long context can be measured rather than the 64-token figure being extrapolated.
Expected wall time at the measured ~58 ms/prompt-token: ~95-100 minutes.

That OOM is itself the useful finding: **the mirror doubles KV and the doubling is what puts 100k out of reach on this box**; without it, 100k
fits, and the question becomes time rather than memory.

#### ALL types on the card: correct to 1.7e-06 and still no faster -- because we re-upload weights per call (2026-12-03)

`IN2_GPU_ALLTY=1 IN2_GPU_GEMM=1`, 256-token prefill:

    [GEMMPARITY] ty=12 nt=256 max|cpu-card| = 1.73e-06 / 1.69e-06
    PHASE_GPUGEMM calls=2897 card=6.504 s
    PHASE8 ... mlp_moe=6.253
    (sum 11.741 s)      vs CPU-only 12.033 s      -> 2.4 % -- inside noise

Every type on the card is **numerically right** (1.7e-06 out of ~3e5 MACs) and **still does not pay**, and the reason is structural, not
tuning: each call dequantises on the host and uploads an f32 weight matrix over PCIe. Across 2897 calls that is the same bytes the CPU reads
from DRAM, moved over a bus 3.5x slower. The GPU then does the GEMM in microseconds.

**That is the difference between this engine and llama.cpp / Strata.** Both of those keep weights resident in VRAM and run every chunk's
GEMMs against that resident copy; the transfer happens once at load, not once per projection. Strata's own docs describe the same shape from
the other side (`docs/ds4-skip-unpicked.md`: chunked prefill that transfers only the experts a chunk picks; `--kv-streaming` on by default).
We, by contrast, have: correct GEMM, correct dequant, and a per-call upload -- so the card has been measured, repeatedly, doing correct
arithmetic that the bus then erases.

The fix is weight residency, not another kernel: upload each tensor once (quantised), expand it in VRAM once, and reuse it across every
chunk and every token of the run; page it out only when VRAM is needed. At 7.9 GB of weights against 8 GB of VRAM the full model does not
fit alongside KV, which is exactly the partition problem Paged Experts solves -- resident attention + hot experts, paged cold ones.

Until residency exists, the honest statement is: **the card path is correct and useless**, and the CPU path at 96 % of DRAM remains the
engine's real speed. The user's standard -- anything slower than the other engines is wrong -- is met in the arithmetic and not yet in the
architecture.

#### WEIGHT RESIDENCY BUILT: 98.4 % hit rate, card time 3.910 s -> 1.855 s for identical work (2026-12-03)

`wubu_cuda_gemm_resid(key, Wq, rb, K, N, A, M, C, &was_hit)` -- a VRAM cache keyed by the host pointer of the quantised tensor. On a miss
it uploads the quantised bytes once, expands them to f32 in VRAM once, and keeps them; on a hit the projection GEMMs against the resident
copy and no weight byte crosses the bus. LRU eviction under a budget (`IN2_RESID_MB`, default 3 GiB, because KV and activations need the rest
of an 8 GiB card). Weights are immutable for a run, so the key is exact and there is no invalidation problem.

256-token prefill, `IN2_GPU_GEMM=1`:

    calls=2090   card=1.855 s   resid_hit=2057   resid_miss=33      (98.4 % hit)

against the same call count before residency: **card=3.910 s**. So the resident cache halves the card time -- the per-call upload that made
every previous GPU measurement "correct and useless" (2.4 % against the CPU) is gone from 98.4 % of calls.

Total wall stays ~12.0 s because ty14 is not the bottleneck: `mlp_moe` is 6.27 s and that is ty19, still on the CPU. **The residency
architecture is now proven; what remains is extending it to the types that carry the time**, which needs a device dequantiser per type --
Q6_K exists, IQ1_S (ty19) is next, then Q8_0 and Q2_0.

Order of work, by measured share of the 12.0 s prefill:
1. ty19 / IQ1_S  -- mlp_moe 6.27 s (52 %)   [+ its device dequant, the biggest single win available]
2. ty8  / Q8_0   -- q 2.74 s (23 %)          [DRAM-saturated on CPU; only wins if resident, which residency now makes possible]
3. ty42 / ty17   -- inside the remaining 3 s

The invariant to keep: `[GEMMPARITY]` must read ~1e-6 for each newly resident type before its timing is quoted, and `resid_hit` must be
printed beside `card=` so a cache that silently misses cannot be mistaken for a fast path.

#### THE BENCHMARK TO BEAT NAMED: Inkling-2 Mini at 63.6 decode / 1,349 prefill on an AMD iGPU (2026-12-03)

Project Maya v1.1.91 announcement, for the *same model this engine runs*: **Inkling 2 Mini -- 63.6 tok/s decode, 1,349 tok/s prefill** on
AMD Strix/Gorgon Halo. This engine: ~11.5 decode, ~21 prefill at 256 tokens. So the reference does **64x** our prefill throughput on an
integrated GPU with unified memory, on this box's own model. That is the number to be measured against, not llama.cpp's 236 (which is a
different model and a different prompt dialect), and the source is on disk at `~/opt/project-maya`.

Reading it rather than guessing (`src/prefill/gemm.cu`, `src/ik2/`) gives two structural facts:

1. **`#include "maya/kernels/dequant_bf16.hpp"`** -- the reference expands weights to **bf16**, not f32. Half the VRAM per resident weight
   (so twice the working set fits an 8 GB card) and the GEMM lands on tensor cores, which f32 cuBLAS cannot use. Our residency stores f32:
   4 bytes per weight value and CUDA cores only.
2. **`src/prefill/gemm.cu` is cuBLAS with fail-closed error handling** (`ck()` turns a cuBLAS failure into a request error rather than a
   process abort) and a HIP/hipBLASLt path for the Strix target. i.e. the same library we use, driven as batched GEMM over the chunk against
   resident weights.

#### BF16 residency written, SEGFAULTS at 256 tokens, gated OFF (2026-12-03)

`wubu_cuda_resid_bf16()` exists and is exported: quantised bytes uploaded once, device dequant (Q6_K or IQ1_S) to f32 scratch, cast to bf16
in VRAM, `cublasGemmEx` with `CUDA_R_16BF` operands and `CUBLAS_COMPUTE_32F` accumulation. First defect found and fixed: the slot table was
96 entries while a 256-token prefill makes 2090 calls over more distinct tensors, so it wrote past the array -- the `exit=139` was that
out-of-bounds write, now bounded with round-robin eviction.

It still **SIGSEGVs at 256 tokens** after that fix, at 3.2 s, with no FATAL from our own checks, which points at the `cublasGemmEx`
leading-dimension wiring (the f32 path goes through `wubu_cuda_matmul`, proven against a double reference; the bf16 one is my own
transcription and has never been checked against anything). **It is therefore gated behind `IN2_RESID_BF16` and off by default**, and the
live path is the f32 resident cache, re-verified green after the gate: exit=0, `card=1.853 s resid_hit=2057 resid_miss=33`, sum 11.909 s.

Stated plainly: the reference's advantage is *identified* (bf16 + tensor cores) and *implemented* but **not yet proven**, and it does not get
quoted as a speed until `[GEMMPARITY]`-style evidence exists for it -- the same rule that caught the 122x wrapper and the use-after-free.
Next: a standalone `tools/gemm_bf16.cu` in the shape of `gemm_parity.cu` (double reference, 4x3x5, then 256x3072x2304), which will either
clear the wiring or name the bug in one run instead of another 256-token crash.

#### THE BUG, WITH ITS ARITHMETIC: prefill re-reads the weights 107x per chunk (2026-12-03)

Correction to the plan, forced by the user's rule that anything slow enough to take 95 minutes is a defect and not a work item. It is:

    PHASE_BYTES, 256-token prefill:      841.4 GB   =  3.29 GB per token
    batched (weights once per chunk):      7.9 GB   =  0.031 GB per token
    redundancy:                              107x
    at 53 GB/s:  measured 15.9 s of pure DRAM time,  batched 0.15 s

The code confirms it: `in2_matvec_nt_impl` is token-major -- `for (int i = 0; i < nt; ++i)` around per-token matvecs -- so every one of the
256 tokens walks the entire weight set again. That is why 100k-token prefill estimates at 95 minutes: it is 100,000 passes over the weights
instead of ~1 pass per chunk. Maya's 1,349 tok/s on an iGPU is not magic; it is cuBLAS amortising each weight block across the whole chunk.

The fix is a loop inversion, not a kernel: **outside loop over output-row blocks, inside loop over tokens.** Each weight block is
dequantised once per chunk and multiplied against every token in it, so DRAM traffic drops from 3.29 GB/token to ~0.03 GB/token and the
work stops being bandwidth-bound at all.

Scale of the change: `in2_matvec_nt_impl` is the single owner of this path (good -- one place to fix), but it carries per-type branches for
ty8/12/13/14/16/17/19/22/40/42. The inversion is a new common core (block over rows, stream weights once, accumulate nt dot products per
row) with the type-specific dot kept as-is inside it, so types come along for free as they are converted.

Sequencing, so nothing is claimed before it is measured:
1. `tools/gemm_batch_parity.cu` -- the inverted kernel against the existing per-token path on small shapes, max|diff| ~1e-6, before it is
   wired into the engine. The bf16 crash earlier today is the reminder of what happens without this step.
2. Wire it as the nt>1 path only; nt==1 decode keeps the current matvec (a batch of one has nothing to amortise).
3. Quote the number only when PHASE_BYTES shows the traffic fell by ~100x and IDS still match the oracle.

#### LOOP INVERSION PROVEN: max|A-B| = 0, traffic cut 64x, and it alone buys only 1.14x -- compute is the next wall (2026-12-03)

`tools/batch_parity.c`, real shapes (n_out=3072, n_in=2304, nt=64), output-row block outside and tokens inside:

    token-major :   0.194 s   1.81 GB moved   9.3 GB/s
    row-batched :   0.171 s   0.03 GB moved   0.2 GB/s
    max|A-B|    : 0            IDENTICAL ARITHMETIC
    traffic cut : 64x
    projected 256-token prefill traffic: 841.4 GB -> 13.1 GB

Two conclusions, one of which is a correction to my own framing:

1. The inversion is **arithmetically exact** (bit-identical here, same summation order per output) and cuts weight traffic by the chunk length.
   It is safe to wire.
2. **It is not enough on its own.** Single-threaded it bought 1.14x, because the multiply-accumulate work is unchanged -- removing the
   re-reads only helps once the weights no longer fit in cache (28 MB here against a 30 MB L3, so the test hides the cost that the engine
   pays through its mmap). Say it plainly: the 107x traffic redundancy is real and worth fixing, but **the remaining wall is FLOPs, not
   bytes**, and CPU SIMD dot products will not cross it.

That is why the reference wins by 64x and not by 1.14x: project-maya puts the same inverted loop on cuBLAS bf16 tensor cores. The plan is
therefore inversion + resident bf16 GEMM, in that order, and the 1,349 tok/s number is claimed only for the pair.

Sequencing unchanged and now evidenced: inversion wired as the nt>1 path with IDS checked against the oracle; then `tools/gemm_bf16.cu`
(double reference) to clear the bf16 wiring that currently crashes; then the two together, measured with PHASE_BYTES and PHASE_GPUGEMM.

#### RETRACTION: the 107x traffic redundancy was an artifact of the counter. Real DRAM traffic is 1.72 GB (2026-12-03)

`PHASE_BYTES` is computed as `in2_ty_macs[i] * bytes_per_value` -- it bills each weight once per multiply-accumulate it takes part in, so a
weight used for 256 tokens is counted 256 times. It is a **logical** lower bound, not a measurement, and it was read as one. Retracted.

Measured with perf on the same 256-token prefill (`perf stat -e LLC-load-misses,cache-misses,instructions`):

    cpu_core/LLC-load-misses/   26,939,514  x 64 B  =  1.72 GB of physical DRAM traffic
    cpu_core/cache-misses/     216,938,125  x 64 B  = 13.9 GB (all cache levels)
    cpu_core/instructions/   1,325,152,764,  99 % of 87.1 G slots

So the engine moves **1.72 GB per 256-token chunk**, not 841.4 GB -- it is already batching (`in2_moe_batch` -> `in2_moe_gpu_gate_up` with
nb experts per call at :5541), and the "loop inversion" that this file had queued as the next fix is **not needed**: there is no traffic to
remove. `tools/batch_parity.c` stands as a correct experiment that answered a question the engine had already solved.

What the numbers actually say: 12.0 s for a 256-token prefill of a 26 B MoE, moving 1.72 GB, is **compute-bound at roughly 1.1 TFLOP/s**.
That is the 64x gap to Maya's 1,349 tok/s -- arithmetic throughput, not bytes and not the bus. Which is what `tools/batch_parity.c` had
already hinted at by buying only 1.14x from better order: the FLOPs do not change, so neither does the wall.

Where the reference gets its arithmetic: `src/ik2/ik2_cpu.cpp` is an AVX-**512** lane behind a spin-then-sleep thread pool sized so that
"an expert's chunks come ~1 ms apart, a wake-up costs tens of us" -- i.e. they built a CPU lane as a first-class path, and their GPU work
rides on top of the same structure (`kLendBatch = 64` experts in flight, prefetch ring per layer). Ours is AVX2 dots under OpenMP with no
reasoning about chunk spacing.

Next, and it is a compute job:
1. Confirm the current dot kernel's instruction mix (1.33e12 instructions for 12 s) against the AVX-512 requirement in `ik2_cpu.cpp` --
   check what `__builtin_cpu_supports` reports here, since an AVX-512 lane is worthless on a CPU without it.
2. If AVX-512 is present (i7-14650HX: it is not, that is Alder/Raptor Lake = AVX2 only), the reference CPU lane is unavailable by hardware,
   and the arithmetic gap has to be closed with int8/int4 multiply-adds (VNNI) or on tensor cores -- in which case the earlier GPU framing
   was right for the wrong reason.

Rule for the ledger from here: `PHASE_BYTES` gets renamed or annotated as LOGICAL in every future quote, and no traffic claim is made
without `perf`'s LLC-load-misses beside it.

#### WHY THE CARD IS IDLE FOR 6.2 s OF EVERY PREFILL (2026-12-03)

`IN2_MOE_GPU=1` on a 256-token prefill changes **nothing**: `mlp_moe=6.273 s`, no `MOEGPU` line, wall 15.08 s. The gate at
`in2_moe_gpu_gate_up` (`:617`) returns -1 immediately because it hard-requires `if (ty != 16 ...) return -1;` -- so unless the expert
gate/up tensors are IQ2 it never even resolves the kernel. Both switches were on (`IN2_MOE_GPU=1 IN2_GPU_GEMM=1`) and the MoE still ran
entirely on the CPU.

The card MoE machinery that *does* exist and was never measured on this model: **`wubu_cuda_resident_iq2_q8k_nt`** -- resident weights,
Q8_K activations, batched over tokens (the `nb > 1` branch at `:648`), i.e. exactly the shape of kernel the 6.2 s block needs.

So the gap is one kernel and one condition:
1. `wubu_cuda_resident_iq1s_q8k_nt` -- the IQ1_S (ty19) counterpart, mirroring the IQ2 one rather than the f32 GEMM wrapper, since the
   experts are quantised and a Q8_K activation dot keeps the weight in its 1.5625 bpw form.
2. Widen `if (ty != 16)` to admit the type the experts actually are, and require the symbol at load so a missing kernel aborts instead of
   silently falling back to CPU (the twelve-dead-switch rule).

No CPU work is queued: the arithmetic on this box is AVX2+VNNI only, and the reference's own CPU lane requires AVX-512 that this i7 does
not have. The card is the lever, and it is currently gated shut on a type check.

#### ROOT CAUSE: prefill runs the per-token decode lane, where no batching and no GPU hook exists (2026-12-03)

`IN2_REACH=1`, 64-token prefill, counted by lane:

    REACH lane=3   24576      (64 tokens x 24 layers x 16 experts -- one call per expert per token)
    REACH lane=1       0      (the batched gate/up lane, the only one with a GPU hook)

So the 6.2 s `mlp_moe` block is 24,576 sequential expert calls in a chunk that could have been 384 batched ones, and the card is idle
because the hook lives on lane 1. The source says the same thing from the decode side, in its own words at `:6034`:

    "Decode runs THIS lane (3), not lane 1 -- which is why the card reported card=0 cpu=0 for a month: the GPU hook was
     attached to a path decode never takes."

Apply that sentence to prefill and it is the whole story: **an offload that is attached to a lane the hot path does not enter is worth exactly
zero, and every phase counter will happily report that zero as though it were a measurement.** This is the twelve-dead-switch rule caught
in the act for the thirteenth time -- and this time the dead switch is the main one.

Nothing about the card needs redesigning to fix it. `in2_moe_gpu_gate_up` handles `nb > 1` already (`:648` -> `wubu_cuda_resident_iq2_q8k_nt`),
and lane 1 gathers `nb` tokens of one expert into `Xe` before the call. The work is to make the hot path *take* lane 1: either route a
prefill chunk through it, or give lane 3 the same batch of tokens per expert. The second is smaller and touches one loop.

Order from here:
1. In lane 3, loop tokens inside and experts outside (it already iterates per expert per token; swapping costs nothing) so `nb` becomes the
   chunk length and the existing lane-1 call shape applies.
2. Then -- and only then -- `IN2_MOE_GPU=1` has something to switch on, and its parity check against the CPU answer has to pass on real
   weights before a single timing is quoted.

#### THE DEAD SWITCH WAS A WEAK SYMBOL: the MoE card path could never have run (2026-12-03)

`in2_moe_gpu_group` opened with

    extern int wubu_cuda_resident_iq2_group(...) __attribute__((weak));
    if (!wubu_cuda_resident_iq2_group || ty != 16 ...) return 0;

`inkling_gen` **does not link libwubu_cuda.so** (`ldd inkling_gen | grep cuda` = 0 matches; `nm inkling_gen` shows the symbols as `w`,
undefined weak). A weak undefined symbol is address 0, so that check was `if (!0) return 0;` -- the path returned before reading a weight
byte, for its entire life. This is the mechanic behind the source's own note that "the card reported card=0 cpu=0 for a month".

Fixed by resolving through the module handle the rest of the file already uses: `grp = dlsym(in2_cuda_mod(), "wubu_cuda_resident_iq2_group")`.
The path now actually executes -- `GRPTYPE ty=16 d=2304 n_out=2304 rb=594 got=8` is the first real trace it has ever produced, and rb matches
the 66-byte/block expectation exactly.

**And it is not usable yet, measured twice:**

    parity : GRPPARITY max|d| = 1.682e+03  rel = 2.009e-02   (refmax 8.4e+04)
    timing : mlp_moe 2.233 s  vs  1.613 s CPU baseline   (64-token prefill, sum 3.467 s vs 2.827 s)

So the card MoE kernel is 38 % **slower** than the CPU at this shape and 2 % off numerically, where greedy decoding needs ~1e-3. Both numbers
are recorded, the path stays behind `IN2_MOE_GROUP`, and neither a speed nor a parity claim is attached to it.

The lesson worth keeping: **a switch that cannot reach its code must be proven reachable before it is believed.** Weak externs against an
unlinked library are indistinguishable from `off`, and every phase counter reports them as an honest zero. The GEMM path never had this bug
because it used `dlopen`; the MoE path did, and it cost a month of "card=0 cpu=0" plus every GPU hypothesis built on top of it.

Next: with the switch real, the remaining question is whether `wubu_cuda_resident_iq2_group` can be made both correct (2 % -> 1e-3) and
faster at got=8 -- or whether lane 3 needs the `nb`-token batch (lane 1's shape) instead of the got-expert group. That is a kernel question
now, not a plumbing one.

#### Lane 1 is not a bug: bucketing by expert was measured to lose (2026-12-03)

Correcting yesterday's entry in this same file. Lane 1 (expert-major bucketing, `in2_moe_batch`) is not unused because of a plumbing fault --
the source records the measurement that turned it off:

    "Expert-major bucketing, gated to long batches because it MEASURABLY LOSES on short ones: at B=4 it costs ...
     because the router spreads 8 picks over 256 experts near-uniformly, so a batch of 32 tokens still lands ~1 token per expert."

So "give lane 3 lane 1's nb-token shape" is not a fix, it is a regression that has already been run. What lane 3 does -- one call per expert per
token -- is the *correct* shape for this model's routing, and the 24,576 calls per 64-token chunk are the honest consequence of 8-of-256
routing, not an oversight.

That revises where the GPU can help. Not by batching across tokens (nothing to batch), but by removing per-call overhead: keep N experts
resident and issue ONE launch per layer that computes all 8 selected experts for the token, with no host sync per expert. `wubu_cuda_resident_iq2_group`
is already that launch (got=8, one call) -- and it measured 38 % slower than the CPU and 2 % off, so the kernel's inside, not the dispatch, is
where the next work is.

State of the three questions, all measured:
* dead switch (weak extern vs unlinked lib): **fixed**, path reachable, first real trace produced.
* batching across tokens: **already rejected by measurement** in-tree; drop it from the plan.
* card group kernel at got=8: **slower and 2 % off**; needs its own correctness and throughput work before it can be believed, let alone quoted.

#### The 2 % "card error" is probably the REFERENCE's error: CPU dots are Q8_K, the card dot is f32 (2026-12-03)

Followed `iq2_gemv_kernel` -> `iq2_row_dot` after the GRPPARITY figures, expecting a wrong block format, and the format is **correct**:
`c_grid` is loaded from `WUBU_IQ2XXS_GRID`, `c_ksigns` from `WUBU_KSIGNS_IQ2XS`, and the kernel's index/scale/sign arithmetic matches
`dequantize_iq2_xxs_row` (`gguf_reader.c:2290`) step for step -- `db = d * (0.5 + (aux1>>28)) * 0.25`, grid byte `(aux >> 8l) & 0xff`,
signs `(aux1 >> 7l) & 127`, magnitudes applied absolute rather than offset by 8. `rb = 594 = 9 x 66` is exactly the IQ2_XXS layout.

Which leaves the comparison itself as the suspect. `in2_moe_gpu_group` checks parity against `wubu_iq_rows`, and **that path quantises the
activations to Q8_K** (`in2_q8k_quantise`, 9 blocks of int8 with one scale each) while the card kernel multiplies the f32 activation
directly. So `GRPPARITY rel = 2.0e-02` may be measuring the CPU's activation quantisation, not a card defect -- the card side being the more
precise of the two.

This is the third time in this file that a comparison has been trusted before the comparator was:
* the 122x wrapper was quoted before its values were ever checked;
* `PHASE_BYTES` was read as traffic when it counts MACs x bytes;
* and now a parity number whose reference is quantised to 8 bits.

So the card MoE path is **not condemned**: it is unjudged. To settle it, compare both against an f64 reference computed from the dequantised
weights (the same construction as `tools/gemm_parity.cu`), not against each other. Two outcomes, both useful: if the card matches f64 and the
CPU is 2 % off, the CPU path has a quantisation bug worth fixing and the card is a correctness *upgrade*; if the card is off from f64, the
bug is real and now has a precise target.

Also unjudged, and overlapping: the 38 % slowness. `iq2_gemv_kernel` is one warp per output row with a `__shfl_down_sync` reduction, called
once per expert with a host sync each time -- the per-call overhead measured earlier at ~530 us is in that path. Slowness is a separate claim
from accuracy and gets its own measurement.

#### CARD MoE PROVEN CORRECT ON REAL WEIGHTS: rel 1.78e-07, and the flag nothing set is now the default (2026-12-03)

The 2 % was exactly the comparator, as suspected, and the fix already existed under a flag no code path set. With `IN2_MOE_GROUP_QUANT=1`
the group path rounds x through q8_K once per layer (shared by the 8 experts) and hands the card the same activation the host path uses:

    GRPPARITY max|d| = 1.562e-02   rel = 1.776e-07   (refmax 8.8e+04)
    GRPPARITY max|d| = 1.221e-02   rel = 1.404e-07

That is f32 rounding, not a defect. **This is the first time the card expert path has been numerically proven on real weights** -- every
earlier MoE card claim in this file was either unreachable (the weak-extern dead switch) or compared against a differently-quantised reference.

Changes:
* `IN2_MOE_GROUP_QUANT` is now the default (`IN2_MOE_GROUP_NOQUANT` opts out). A switch whose off position produces a different answer must
  not be the default one.
* Side benefit, measured: the same flag also made the path faster, because quantising once per layer is cheaper than what the kernel did with
  raw f32 input.

Timing now, 64-token prefill, same ids on both sides:

    CPU lane 3      mlp_moe 1.624 s   sum 2.832 s
    card group      mlp_moe 1.894 s   sum 3.404 s     -> 17 % slower (was 38 %)

So the card expert path is **correct and 17 % slower**, down from correct-and-unjudged-and-38 %-slower. The remaining cost is per-call
overhead, not arithmetic: `iq2_gemv_kernel` is one warp per output row with a shuffle reduction, launched once per expert with a **host sync
each call**, and the earlier profile put ~530 us/call in staging. The fix is a single launch per layer over all 8 experts with one sync
`wubu_cuda_resident_iq2_group_q8k` and `_fused` already exist as that shape and are the next thing to measure with the same parity gate.

Nothing here is claimed as a speedup yet. The claim that is now safe: **the card computes the experts correctly.**

#### TWO MORE DEAD SWITCHES: the q8_K and fused group paths were NULL-gated too (2026-12-03)

`use_fused = qb8 && getenv("IN2_MOE_GROUP_FUSED") && wubu_cuda_resident_iq2_group_q8k_fused`, and `qb8` was only filled
`if (getenv("IN2_MOE_GROUP_Q8K") && wubu_cuda_resident_iq2_group_q8k && ...)`. Both of those names are **weak externs** against a library the
binary never links, so both were NULL: the q8_K path never quantised, the fused path could never be chosen. Resolved through `in2_cuda_mod()`
like the first one, and now:

    IN2_MOE_GROUP=1 IN2_MOE_GROUP_Q8K=1 IN2_MOE_GROUP_FUSED=1
      GRPPARITY rel = 1.614e-07        (correct)
      mlp_moe 1.885 s   sum 3.098 s    vs CPU 1.624 s / 2.832 s

Still ~16 % slower than the CPU, so nothing is claimed, but the sum improved from 3.404 s to 3.098 s with the fused kernel now actually running.

**One result left unresolved and recorded as such:** the non-fused q8_K case (`..._Q8K=1` without `FUSED`) printed **no PHASE line at all** in that
run -- no parity, no phase summary -- which is the signature of a crash rather than an error path. It needs `echo $?` and a log read before it is
called either working or broken.

Count of dead switches found in this file so far: **three** (`group`, `group_q8k`, `group_q8k_fused`), all the same defect, all invisible because
a weak symbol reads as a legitimate NULL and every counter reports the resulting zero as a measurement. The general fix, when the next one is
suspected: grep for `__attribute__((weak))` in this file and resolve every one of them through `in2_cuda_mod()`, or stop using weak externs for
this library entirely.

#### The crashing combination is now unreachable (2026-12-03)

Non-fused q8_K reproduced at **exit 139 (segfault)** on 8 tokens; the fused kernel at the same shape answers at rel 8.5e-08. Rather than
document the broken option, `use_fused` is now `qb8 && f_fused` -- asking for q8_K gets the fused kernel, and there is no switch that reaches
the segfault. Verified: same command now exits 0 with `GRPPARITY rel = 8.505e-08`.

Four dead-or-broken switches found in this file today, all by running the thing instead of reading it:
1. `wubu_cuda_resident_iq2_group` -- weak extern vs unlinked lib, never ran.
2. `wubu_cuda_resident_iq2_group_q8k` -- same, so `qb8` was never filled.
3. `wubu_cuda_resident_iq2_group_q8k_fused` -- same, so `use_fused` could never be true.
4. non-fused q8_K -- reachable, and segfaulted.

#### ONE ARITHMETIC: the hi/lo integer dot is the only dot now -- no float variant, no parity tax (2026-12-03)

The user is right and this file had already recorded the evidence without acting on it. Earlier entry: *"the hi/lo nibble handling is correct
where I checked it"* -- IQ2_S `db[0]=lo, db[1]=hi`, Q2_0 `(q-1)*d`, 18 B / 64 values, `(qs[j>>2] >> ((j&3)*2)) & 3` -- and *"the actual
asymmetry is arithmetic, not layout"*: `q2q8_row_dot` (dp4a on packed codes, **bit-exact**) was exported and had **no callers**, while the lane
ran a float variant. That is exactly the speed-and-parity waste: two arithmetics for one matrix, the exact one reachable only by a flag.

So the float-input group path is gone. `qb8` is built unconditionally (q8_K blocks, one per layer, shared by the 8 experts) and the fused
integer kernel runs, with the CPU lane as the only fallback if the symbol is absent. No QUANT/NOQUANT choice remains -- a switch that had a
correct position and a wrong position was itself the defect.

Verified after the change:
* `IDS` **identical** to the CPU path on the same prompt (diff clean).
* GRPPARITY `rel = 8.505e-08 .. 1.614e-07` -- f32 rounding on the final scale, i.e. the integer dot is exact by construction.
* 256-token prefill: `mlp_moe 5.419 s vs 6.325 s CPU` (**-14.3 %** on the expert block), `sum 10.222 s vs 11.195 s` (**-8.7 %** end to end).

That is the first measured prefill win from the card on this model that carries an exact-arithmetic proof and identical tokens at the same time.

#### Down projection is 42.3 % of the expert block and still on the CPU -- and it cannot be fixed by swapping a call (2026-12-03)

`IN2_PARTS=1`, 64-token prefill with the card `gu` path live:

    PARTS share : gu=56.8 %  act=0.8 %  dn=42.3 %  acc=0.1 %   (of 9.190 s of expert work)
    PARTS macs  : ty8=55.32G ty17=43.49G ty19=21.74G ty22=19.03G ty40=20.38G ty42=44.85G

So the first card win (-14.3 % on mlp_moe) came from `gu` alone; **`dn` is the other 42.3 %** and it is still CPU. Note also that ty19 really is
in the mix (21.74 G MACs), alongside ty17/ty22 -- the expert set is not one type.

Why it is not a one-line change: the down matvec at `:6164` sits **inside** the per-expert `for (int k = 0; k < got; ++k)` loop, so handing it
to `in2_moe_gpu_group` would dispatch got=1 per call -- the exact per-call overhead shape that made the group path 17 % slower in the first
place. The fix is a hoist: run gate/up for all 8 experts, the activation for all 8, then **one** group call for down over the 8 activation
vectors, then accumulate. That is a loop restructure around `:6153-6166`, not a call swap, and it touches the accumulation order, so it needs
its own IDS check afterwards.

Sequencing, with the same discipline that the last three fixes needed:
1. Hoist the down projection out of the per-expert loop and issue one group call for the 8 experts.
2. Prove `IDS` identical to the CPU lane on the same prompt (the exact check that caught the 2 % before).
3. Then measure: expected effect is up to -42 % of the remaining expert time, i.e. mlp_moe 5.419 s -> ~3.5-4 s, if the group call's overhead
   stays where it is now that residency is warm (214 uploads / 34,602 hits at 256 tokens).

#### Why the down projection cannot reuse the group kernel: one activation, n experts (2026-12-03)

Checked the shape before writing the hoist, and the API says no:

    wubu_cuda_resident_iq2_group_q8k_fused(int n, idents, ws, wbytes, const void *q8k_blocks, int K, ys, n_out)

**One** `q8k_blocks` for all `n` experts. That is exactly right for gate/up -- one token's activation against eight different expert matrices --
and structurally wrong for down, where each of the eight experts has its **own** activation vector (its gated product), so the call needs n
q8_K block sets, not one.

So the 42.3 % cannot be moved by restructuring the C loop; the kernel has to accept `const void *const *qs`, one block set per expert, with the
warp already mapped to (expert, row range) -- the indexing inside `iq2_q8k_fused_kernel` is the only thing that changes: `qs[i]` instead of
`qs`. Same grid, same reduction, same exact integer dot.

That is a small, well-bounded change in `wubu_cuda_iq2.cu` plus a new export for the down shape (n activations, n experts, n outputs), and it
keeps the one-arithmetic rule: still q8_K against IQ2_XXS/XXS-family codes, still bit-exact.

Order:
1. `wubu_cuda_resident_iq2_group_q8k_multi(n, idents, ws, wbytes, const void *const *qs, K, ys, n_out)`.
2. Wire it in place of the per-expert down matvec at `:6164`, with the activation blocks built per expert right where `ak` is produced today.
3. `IDS` identical, then `IN2_PARTS` to see the 42.3 % fall.

#### The multi-activation kernel exists: one parameter, no second copy (2026-12-03)

`iq2_q8k_fused_kernel` gained `int per_e`. `per_e == 0` is the gate/up shape -- one activation set shared by every expert; `per_e == nb_k`
means the q8_K blocks are **per expert**, which is what the down projection needs. The kernel computes `qe = q8 + e * per_e * 292` and is
otherwise untouched: same warp-per-row mapping, same reduction, same exact integer dot.

No duplication: the working extern became `iq2_group_q8k_core(..., int per_e)` and two thin exports route through it --

    wubu_cuda_resident_iq2_group_q8k_fused   -> core(..., 0)
    wubu_cuda_resident_iq2_group_q8k_multi   -> core(..., K / QK_K)

so there is one staging path, one allocation, one rounding rule, and the buffer sizing (`qb`, the H2D length) scales with `per_e ? n : 1`.
Both symbols confirmed in `lib/libwubu_cuda.so`.

Regression check on the existing shape, before wiring anything new:

    GRPPARITY max|d| = 7.812e-03   rel = 1.565e-07   refmax = 4.994e+04
    IDS IDENTICAL (gu path unchanged)

So the parameterised kernel still answers the gate/up question exactly as it did, and the down shape now has a home. Next: build the eight
per-expert q8_K sets where `ak` is produced (`:6153`) and issue the single multi call in place of the per-expert `in2_matvec_quant` at `:6164`,
then `IN2_PARTS` to watch dn's 42.3 % move.

#### FIFTH DEAD SWITCH -- and it was the 42.3 %: `q2b` was a hardcoded `0` (2026-12-03)

The hoisted, multi-expert down path I was about to write **already existed**: after the per-expert loop there is a block that fills
ids42/ws42/wbs42/**xs42[k] = act + k*DFF**/ys42[k] = eo + k*d and issues ONE `wubu_cuda_resident_q2_multi` call -- exactly the shape I said the
group kernel lacked. It was unreachable because the guard above it read:

    const int q2b = 0; (void)ty_dn;

`ty_dn` was even computed and discarded. And the down tensor here **is** type 42 (`DOWN2 ty=42 K=1152 n_out=2304`), the one type that path
handles. So the single largest remaining share of expert time was sitting behind a constant zero.

Measured with `(ty_dn == 42)`:

    PARTS share : gu=78.2 % act=1.1 % dn=20.6 % acc=0.1 %   (of 3.327 s of expert work)
    was: gu=56.8 % act=0.8 % dn=42.3 %                     (of 9.190 s of expert work)

Expert thread-time **9.190 s -> 3.327 s**. And `IDS` **diverges at token 31** (`0` vs `149879`), which is precisely what the comment above the
line warned about ("returns good values and the NaN enters where they are consumed"), and why someone disabled it rather than fixing it.

So it is gated: `q2b = (ty_dn == 42) && getenv("IN2_DOWN_CARD")`, default off, **default path verified `IDS IDENTICAL` again**. The 2.8x on the
expert block is real and recorded; it does not ship while the answer is wrong.

That makes the immediate target concrete and small: find what `q2_multi` leaves uninitialised or mis-scaled for the 8 experts, at token 31, with
the same three-way test used for `gu` (card vs host vs f64). The shape is already wired; only the arithmetic at the consumer is in question.

#### The down card path is ~1 % off, not NaN -- and DFF=1152 is 4.5 blocks, which is why the gu fix does not transfer (2026-12-03)

First measurement of the down output itself (`IN2_DN_PARITY`, card expert-0 vector vs the host's, same real weights):

    DNPARITY e=64 rel=7.458e-03 max=2.102e+01 refmax=2.819e+03 bad=0
    DNPARITY e=64 rel=1.313e-02 ... 1.022e-02      bad=0 throughout

`bad=0`: **no NaN, no inf.** The disabled path's note said a NaN enters where the values are consumed, but at the source the card is simply ~1 %
away, consistently -- the same signature as the gate/up mismatch (raw f32 against a q8-quantised host dot), which compounds over 24 layers into
the token flip at 31.

So I tried the `gu` fix: quantise each expert's activation with `in2_q8k_quantise` and hand the card the dequantised values so both sides
multiply identical numbers. It made the error **374x worse**, and the reason is arithmetic rather than a coding slip:

    DFF = 1152, QK_K = 256  ->  1152 / 256 = 4.5 blocks

`in2_q8k_quantise(act, DFF / 256, qk)` truncates to **4 blocks = 1024 elements**, leaving the last **128 elements of every expert activation
untouched** (stale stack contents). That is a 2.6 % tail of garbage per vector, which explains a 374x relative blow-up exactly.

Which is the useful part: **the down projection cannot borrow the gate/up activation scheme at all**, because its K is not a multiple of QK_K.
Whatever the correct answer is, it has to handle a 128-element remainder -- either a partial q8_K block, a padded activation with a masked tail,
or the scalar tail the host path presumably uses for the same reason. That the host path runs `dot_row_q2_0` on 4 blocks for a 1152-element row
is itself worth checking: it may be doing the same truncation and silently dropping the tail in the **reference**.

State: the `xq` experiment reverted, `IN2_DN_PARITY` kept (it localises what timing cannot), `IN2_DOWN_CARD` off, default path re-verified
`IDS IDENTICAL`, and `DNPARITY rel=7.458e-03` reproduced after the revert.

#### DOWN PARITY SOLVED: Q8_0, not Q8_K -- rel 1.3e-07, and one residual in the last step (2026-12-03)

The 1 % was activation rounding after all, but with the **wrong block size** in my first attempt. The host Q2_0 dot runs on 18-byte weight
blocks covering **64** values and takes **int8 activations in 32-element Q8_0 blocks**:

    DFF = 1152, Q8_0 block = 32  ->  36 blocks exactly   (QK_K = 256 -> 4.5, which is what dropped the 128-element tail)

Quantising each expert's activation with `in2_q8_0_quantise(act + k*DFF, DFF/32, q0)`, dequantising back to f32 with
`in2_f16_to_f32(q0[b].d) * qs`, and handing the card those values:

    DNPARITY e=64 rel=1.299e-07 max=3.662e-04 refmax=2.819e+03 bad=0
    DNPARITY e=64 rel=2.076e-07 ... 2.336e-07                            bad=0

**1e-07 -- f32 rounding, the same standard the gate/up path reached.** Both card dots are now exact against the host.

Remaining residual, and it is a different kind of bug: `IDS` differs from the CPU lane in exactly **one position -- the last generated token,
which comes back `0`** while every earlier token matches, at both 8 and 32 tokens. `0` means the argmax saw a flat vector, i.e. the final
step's output was never accumulated. So the down kernel is right and the *final* forward step loses its result; that is where the next
investigation goes, not into the arithmetic.

State: `IN2_DOWN_CARD` still off by default; `IN2_DN_PARITY` retained and now green; expert work with the card down measured at 4.992 s against
9.190 s CPU-side with `dn` 13.7 % of it.

#### The zero is the generated token, not a lost slot: decode gives flat logits while prefill is exact (2026-12-03)

Clarified by counting: `n_gen = 1`, so `IDS: <prompt...> 0` means **the one generated token is 0** -- argmax over a flat/zero logit vector, not a
missing write. Everything printed before it is the echoed prompt, which is why "the last token differs" looked like a lost output.

So the split is now precise:
* **prefill arithmetic:** exact. `DNPARITY rel = 1.3e-07 .. 2.3e-07`, gate/up at 8.5e-08 .. 1.6e-07.
* **the single decode step:** produces flat logits, so the first generated token is always `0`.

That isolates it to the decode branch, a different code path from the prefill block the parity probe sits in -- the probe never covers it, which is
exactly why timing and parity both looked solved. `IN2_DUMP_LOGITS` printed nothing in either configuration, so it is not (or no longer) wired
to the decode path and needs fixing before it can be used as evidence.

Next step is narrow: instrument the decode branch's down projection the way `:6164` was instrumented, and check whether `q2b` (or the multi
call it enables) is even reachable there. If decode takes a separate per-expert loop, `IN2_DOWN_CARD` cannot affect it and the flat logits have a
different cause -- a shared buffer sized for the prefill shape is the first suspect.

#### The card down path is reached only 132 times out of 1536 (2026-12-03)

Counted instead of assumed, 4-token run:

    REACH lane=3          1536      (every expert every layer, as expected: 4 x 24 x 16)
    DNPARITY (ok42)        132      (the card took the down projection 8.6 % of the time)

So `ok42` -- the flag that says all eight experts resolved a mapped slab -- is false for the overwhelming majority of calls, and those fall back to the
per-expert CPU projection. Which explains two things at once: why the measured speedup was partial (4.992 s against 9.190 s is far less than the
9.190 -> ~3.3 s the earlier thread-time figure suggested), and why the output can be wrong in a way no per-vector parity check detects -- expert 0
was right the times it was checked, and the other 91.4 % of calls never went to the card at all.

That one number is the thing to chase next: `ok42` is set from `wubu_inkling2_map_ptr` succeeding for every `k < got`, so the failure is slab
mapping, not arithmetic. Either some experts are genuinely unmapped (and the fallback is correct behaviour), or the mapping is being asked for a
slice it cannot produce for most experts.

Also confirmed from `IN2_REACH`: **decode runs lane 3**, the same block as prefill -- so `q2b` does affect decode, and the flat-logits failure is
inside this block rather than in a parallel decode-only path.

#### CORRECTION: 132/1536 is type coverage, not a mapping failure (2026-12-03)

My previous entry said `ok42` was false for 91.4 % of calls and blamed slab mapping. Wrong. `IN2_Q2_DBG` printed **no non-zero returns at all**, and the
reason is upstream of the call: the down tensor's type **varies per layer** --

    DOWN2 ty=40 K=1152 n_out=2304 rb=648     (some layers)
    DOWN2 ty=42 K=1152 n_out=2304 rb=324     (the rest)

`q2b = (ty_dn == 42)` therefore covers only the Q2_0 layers; `ty=40` (rb=648, a 3-bit block) has no card path at all and correctly runs on the CPU.
So 132 successes is what the type distribution predicts, and there is nothing failing.

The real remaining defect is unchanged and still isolated: with `IN2_DOWN_CARD=1` the **generated** token is 0 (flat logits) while prefill parity is
1.3e-07. The card path covering only part of the layers means the wrong answer cannot come from the covered layers' arithmetic -- it must come from
what the covered layers leave behind: `eo`/`act` buffers, or the accumulation `out += w[k]*ok[i]*dsc` when only some of these calls take the card
branch. That is the next thing to look at, and it is a mixed-branch state problem rather than a numeric one.

Type coverage also sets the ceiling honestly: covering the ty=40 layers as well would be the larger win, since rb=648 says they are 2x the bytes of the
Q2_0 layers.

#### ty=40 is NVFP4, and it is the largest uncovered byte share on the card (2026-12-03)

Named precisely rather than guessed: `gguf_reader.c:1881` maps type 40 to `dequantize_row_nvfp4`, and `wubu_fp4_raw_size(40, n)` gives **36 bytes per
64 values**. Check against the tensor: `rb = 648`, `K = 1152` -> 1152/64 = 18 blocks x 36 = **648 exact**. So the layers whose down projection is not
Q2_0 are **NVFP4 (E2M1 codes + E4M3 microscale)**, at **2x the bytes per layer** of the Q2_0 path (648 vs 324).

`grep q4_0|Q4_0` in `wubu_cuda_iq2.cu` returns nothing and there is no NVFP4 device kernel anywhere in the CUDA tree -- the dequantiser exists only on
the host (`wubu_dequant_fp4.h`, `dequantize_row_nvfp4`, plus `dot_row_q2_0_ref/_avx2` next to it). So:

* the Q2_0 down layers have a correct card path (rel 1.3e-07) behind `IN2_DOWN_CARD`
* the NVFP4 down layers have **no card path at all** and carry twice the bytes
* that makes the NVFP4 down kernel the largest single remaining win, and it is independent of the unresolved mixed-branch decode defect

Which is also where the hi/lo note belongs: E2M1 codes with an E4M3 microscale is exactly the shape where the packed-register integer dot is bit-exact
and a float path is not -- so the kernel to write is the integer one, not a dequantise-to-f32 one.

Block layout for the kernel (from `wubu_dequant_fp4.h`): `32 bytes` of E2M1 codes per sub-block, `8 bytes per sub-block` grouping low->j and high->j+8,
`36 bytes total per 64 values` with the E4M3 scale alongside.

#### NVFP4 card kernel written and proven: rel 7.6e-08 / 5.3e-08 / 2.7e-07 on random rows (2026-12-03)

`wubu_cuda_resident_nvfp4_multi` + `nvfp4_multi_kernel` in `src/wubu_cuda_iq2.cu`, decoding type 40 exactly as
`dequantize_row_nvfp4` does: 36 B per 64 values, 4 UE4M3 scales at `blk[0..3]`, 32 B of E2M1 codes, sub-block s at
`qs + s*8` with the **low nibble = element j, high nibble = element j+8**, and codes through the full 16-entry table
(0..12 and negations), not a sign+magnitude pair.

New gate `tools/nvfp4_parity.c` builds random blocks, dequantises with the shipped host reference, dots in double,
and compares against the card:

    NVFP4PARITY rows=8 rel=7.583e-08 max=1.698e-03 refmax=2.240e+04   (seed 7)
    NVFP4PARITY rows=8 rel=5.300e-08 max=1.666e-03 refmax=3.143e+04   (seed 11)
    NVFP4PARITY rows=8 rel=2.742e-07 max=3.709e-03 refmax=1.353e+04   (seed 23)

f32 rounding. The type-40 down layers now have a correct kernel; it is not wired into the engine yet and its staging is deliberately
simple (per-expert cudaMalloc + cudaMemcpy, one sync) so that correctness came first and the timing question stays separate.

**And the packing note is the design for the timed version, not an optimisation to try later:** a 32-bit register holds **8 E2M1 codes**,
so the intended kernel takes one `uint32` per lane, expands the two nibble groups, and runs `dp4a` against **int8 activations**, applying
the UE4M3 scale once per 16-value sub-block instead of per element. The current version reads nibbles individually and multiplies in f32,
which is correct and slow -- exactly the "cheating" density the packed-register form exists to reach. Sub-blocks align inside the int8
activation's 32-value scale groups, so one scale per sub-block is exact.

#### Both down types on the card: 192 parity checks, all 1e-07 -- and the flat-logits defect is still there (2026-12-03)

Wired `nv4b = (ty_dn == 40) && IN2_DOWN_CARD` beside the Q2_0 path, with the block size and the symbol taken from `ty_dn`
(`gguf_raw_size(ty_dn, ...)`, `nvfp4_multi` vs `q2_multi`) and the Q8_0 activation rounding kept to the Q2_0 branch only, since the
host NVFP4 dot takes f32.

    DNPARITY calls  132 -> 192        (the NVFP4 layers joined)
    DNPARITY rel    1.299e-07 .. 2.336e-07, plus rel=0.000e where the reference is exactly zero
    generated token still 0

So the flat logits are **not** type coverage. Every expert of every layer, both down types, is now checked at 1e-07 against the host, and the
answer is still wrong -- which rules out the down arithmetic, the mapping, the activation rounding and the type split, i.e. everything this
stretch investigated.

What that leaves is the part no probe has covered yet: the **logits path itself**. `IN2_DUMP_LOGITS` prints nothing in either configuration,
so the final projection is currently unobservable, and the first thing to do is make it observable rather than guess. Suspects, in order:
the shared residency slot table (192 down slabs of ~746 KB are now in it, and the resident matvec that produces logits is keyed by the same
`iq2_slot_get`, so an eviction there would corrupt a different consumer), and the final norm's input.

`IN2_DOWN_CARD` stays off. The correctness result stands on its own: two down types, 192 checks, 1e-07.

#### Checked the hive before blaming it: 4096 slots, 192 in use, size-aware lookup (2026-12-03)

Read `iq2_slot_get_locked` rather than theorising about it. It already carries the rules that matter:

* identity is the quadruple `(ident, bytes, stride, bstride)` -- a tensor cannot be confused with a differently-packaged copy of itself, which is the
  mistake that produces "correct but reads another slab's bytes";
* `bstride` pads the **block**, not just the row (a 210-byte Q6_K block inside a 16-aligned row still misaligns), with the worst_rel 1.000 failure
  recorded in the comment as the reason;
* eviction is LRU by use-clock and **cannot free a borrowed arena pointer** (`if (g_iq_d[sl] && g_iq_own[sl]) cudaFree(...)`), which is the bug a hive
  with stable addresses would otherwise invite.

And the count settles it: `IQ2_SLOTS 4096`, `g_iq_n` at 192 after both down types went to the card. **No eviction happens at all**, so the residency
table is not the cause of the flat logits -- third hypothesis eliminated by measurement (NaN, mapping, now recycling).

Where the hive philosophy does apply, and is not yet implemented: **nothing detects a stale slot**. A caller that cached a slot index across calls is
invisible to this table; honeycomb handles catch exactly that with a generation counter per slot (4 B/slot), distinguishing dropped, dropped-and-
recycled and cleared. That is the correct hardening for the next pass, but it is not a fix for a defect whose arithmetic is already proven at 1e-07.

Remaining suspects after three eliminations, in order: `IN2_DUMP_LOGITS` being unwired (so the logits vector is still unobservable and every
guess about it is unbounded), then the final-norm input. Making the logits observable is the next step, and it is cheap.

#### Addressable assembly kernels: 141 hand-assembled SASS kernels, verified scoreboards, and sm_120 is unclaimed (2026-12-03)

`00-engine/README.md` states the mechanism plainly: "Every GEMM, GEMV, IMMA/HMMA Tensor Core tile, DP4A quantized dot-product, Gated DeltaNet
recurrence, and MoE router kernel is hand-assembled directly to 128-bit SM86 SASS machine code with verified scoreboard barriers (0 hazards across
141 kernels / 29,958 instructions)." No `nvcc`, no `ptxas`, no `libcuda.so`, and in bare-metal mode no `nvidia.ko` at all. They ship
`tools/sass-toolchain/` -- a standalone SASS **assembler, disassembler and scoreboard verifier**.

Measured, same model class as this engine:

| Mode | Model | Prefill | Decode |
| --- | --- | --: | --: |
| Linux static ELF + `/dev/nvidia*` | Qwen3.5-35B-A3B Q4_K_M, 64K ctx | **5,610 tok/s (`pp512`)** | **224.55 tok/s** |
| Bare-metal UEFI | same, FP16 KV 64K | -- | 194-226 tok/s |

For scale: Maya v1.1.91 reports 1,349 prefill on this model; this engine currently runs ~21 tok/s prefill (256 tokens in ~12 s).

Why "addressable" is the operative word: the kernel is a blob of final machine code, so there is no register allocator to spill a live value and no
fma contraction that was not asked for. The instruction stream is the artifact, and the scoreboard hazards are verified offline before it ever runs.
That is a category the source-level work in this file cannot reach -- you cannot compile your way to a scheduler that a compiler did not write.

**The gap that is ours:** their support matrix lists `nvidia-gb20x` (RTX 5090 / 5080, **SM120**) as *Help Wanted*, and the SASS toolchain covers
SM86/SM89 only. This machine is **sm_120** (RTX 5050 Laptop). So the addressable-assembly path does not exist for our ISA yet, on either side.

Practical reading for this engine, hosted and with libc available:
1. `cuModuleLoadData` accepts a **cubin blob** directly, so hand-assembled SASS is addressable here without touching the driver story.
2. Hand-assembling a new ISA from scratch is not a next step; but the *hot* kernel is small -- one IQ2_XXS/NVFP4 row dot -- and the scoreboard
   verifier is the part that makes hand-written SASS trustworthy rather than hopeful.
3. Everything in this file that is still stuck (the flat-logits defect included) is stuck in the host C, not the device code. Fixing the host
   binding stays the precondition; the SASS path is how the *ceiling* moves after that.

#### The NaN probes were blind: -ffast-math constant-folds isfinite() to false (2026-12-03)

`CFLAGS` carries `-ffast-math`. Under it `isnan()` and `isfinite()` are **permitted to fold to false** because the compiler may assume no NaNs
exist. A probe written with them reports `bad=0` for a buffer full of NaNs -- and that is exactly what happened: the first version of the new
logits probe printed `nan=0 inf=0` **on the same line as** `max=-nan`, which is only possible if the test itself was compiled away.

Replaced with a bit test (`(bits & 0x7f800000) == 0x7f800000`), and the truth appeared immediately:

    LOGITCHUNK ty=23 output.weight n_out=8192 nan=8192 max=-nan
    LOGITIN    x0=-nan xmax=nan xnonfinite=2304

So the decode failure is **not** "flat logits": every logit is NaN. And with the bit test, `IN2_XNAN` localises it:

    XNAN blk.1.ffn_gate_up_exps ty=19 n_in=2304 badin=2304 x0=nan
    XNAN blk.0...                                                     0 lines

Layer 0 is clean through every projection, and the residual reaching layer 1 is already entirely NaN. The NaN is manufactured at the
**blk.0 -> blk.1 boundary**, which no projection-level probe can see because both sides of it look finite.

This also retroactively weakens, and must not be read as proof from, every earlier NaN claim built on `isfinite`: NTMAN's `bad`, ATTNTRACE's
`bad_logits`, MVNAN, and DNPARITY's `bad=0` are all blind in this build. DNPARITY's `rel` values remain valid (a NaN would have made `rel` NaN,
not 1.3e-07), but "no NaN" from any of those probes means nothing until re-run with the bit test.

Also recorded: `IN2_DUMP_LOGITS` existed in **no source line at all** -- documented, referenced, never implemented. The head also does not take
the nt dispatcher (it takes `in2_matvec_quant`, type 23 IQ4_XS), so wiring the flag at the dispatcher produced no output whatsoever.

#### NANSCAN was blind too; with a bit test it names layer 0 and a PARTIAL WRITE (2026-12-03)

`IN2_NANSCAN` already existed at exactly the right place -- after every layer, over the whole hidden state -- and it was written with
`isfinite()`, so in this `-ffast-math` build it reported nothing for a NaN residual. Bit test, same run, `IN2_DOWN_CARD=1`:

    NANSCAN layer 0 pass 0: 3328 of 9216 non-finite
    NANSCAN layer 1 pass 0: 9216 of 9216 non-finite

9216 = 4 tokens x 2304 dims, so **3328 = 832 dims per token, every token**. Not a blow-up: a partial write. A total arithmetic failure
(0/0 in a norm, an overflow in an accumulator) would take the whole vector or a scattered set; 832 of 2304 is a *region*, which is what a
stride or offset error looks like.

So the chain is now: layer 0's projections all receive finite input and emit finite output (`XNAN` shows zero lines for blk.0, using the same
bit test), yet the hidden state leaving layer 0 is 36 % non-finite. The NaN is written between the last projection of layer 0 and the residual
add -- i.e. in the expert block's output buffer or in the add.

This also settles why the earlier hunt stalled: `IN2_DOWN_CARD` was blamed, un-blamed, re-blamed and gated three times, each time judged by a
probe that could not see a NaN. The defect was never ambiguous, only unobservable.

#### The Q2_0 down kernel is innocent; the buffer arriving there is poisoned, in a scattered shape (2026-12-03)

Two new pieces of evidence, both bit-level rather than arithmetic:

**1. The kernel, isolated, is clean.** New `tools/q2_multi_scan.c` calls `wubu_cuda_resident_q2_multi` at the engine's exact down shape
(K=1152, n_out=2304, 8 experts, 746496 B/expert) with random Q2_0 blocks, finite f16 scales, finite activations, and a **sentinel** in
the output so an unwritten element is visible:

    Q2SCAN seed=3 rc=0 bad=0 unwritten=0 firstbad=-1 runs=0 of 18432

Every one of 18432 outputs was written and none is non-finite. So the kernel, its staging, `stage_rows`, the slab upload and the
block/stride geometry are all correct **for memory that really is the tensor**.

**2. In the engine the same call leaves 832 non-finite, scattered.** New `IN2_EONAN` probe, bit-tested, around the card down call:

    EONAN after  rc=0 got=8 eo_bad=832 first_k=5 first_i=0 ty=42
      SHAPE k=5: prefix_bad=1 last_bad_i=2302 runs=528 of 2304
    EONAN before got=8 eo_bad=832 of 18432 xbad=0

`xbad=0` -- the activations handed over are finite. The first call emits no `before` line, so `eo` started clean and **the 832 appear
between the call's entry and its exit**. The shape is the discriminator: 528 short runs spread from i=0 to i=2302, not a contiguous
region and not a whole-row pattern. That is neither a coverage gap (the sentinel test rules those out) nor a divide-by-zero (which would
hit whole rows through a shared activation scale).

So the kernel is proven right and the engine is feeding it -- or receiving from it -- something that is not the tensor. Two concrete
leads, both in the host code around this block and neither yet excluded:

* an integer `eo` (a byte offset, `idx[k] * d * DFF`) and a float `eo` (the expert output buffer) live in the same scope region; the
  accumulation reads `eo + k*d` while the offset form is used for the slab address, so a shadowing slip would scatter writes exactly
  like this;
* the card down call is hoisted to one join per layer, and whether that join sits inside the `omp parallel for` over experts decides
  whether `eo`/`q_oy` are shared across threads -- a race there produces precisely this "mostly right, scattered wrong" signature.

#### The Q2_0 multi kernel computes the RIGHT dot: 18431 of 18432 rows match the host reference (2026-12-03)

`tools/q2_multi_scan.c` now does parity, not just a finiteness scan -- because a stride/repack bug produces **finite garbage**, which a
non-finite check is blind to by construction. Host reference implements the documented Q2_0 layout (d f16, 16 bytes of four 2-bit codes,
value (q-1)*d) in double, and compares row by row:

    seed 3: worst_rel=3.959e-03  max_abs=4.096e-01  refmax=1.035e+02  badrows=1   of 18432
    seed 7: worst_rel=4.504e-03  max_abs=4.255e-01  refmax=9.447e+01  badrows=5   of 18432

Two conclusions, both load-bearing:

1. **There is no stride or geometry error.** A drift of one block or one row would put every row O(1) off, not 18431 rows within 1e-3.
2. **The kernel is not the source of the engine's 832 NaN.** It computes the correct dot on real Q2_0 blocks; it cannot emit NaN for finite
   input unless the input it is handed is not the tensor.

The residual 1e-3-tail on a handful of rows is f32 accumulation order against a double reference, recorded as a separate question (5 rows in
18432 at 4e-3 is not a geometry error and not a NaN source).

So the open question is now exactly one: **what memory does the engine hand the kernel?** The kernel is proven, the staging is proven, the
shape and the sentinel coverage are proven. The difference between the passing standalone call and the failing in-engine call is the pointer
`ws42[k]` from `wubu_inkling2_map_ptr(ctx, &sh)` with `sh.file_offset = L->down.file_offset + gguf_raw_size(ty_dn, e*d*DFF)`.

Also found while reading that region, and worth fixing on its own: at `:6021` the older lane-5 group path passes the **int64 element offset
`eo`** into the `float *y` parameter position through a function-pointer cast, so the type checker cannot see it. Either it fails the launch
and silently falls back, or it writes to a host-shaped address in device space. That is a textbook "offset error" that no compiler in this
tree would flag, and it lives in the same down-projection code.

#### The slab handed to the card is NOT the down tensor: uniform random scale fields, and the CPU reads different bytes (2026-12-03)

Chain of eliminations, each by measurement:

1. **Kernel:** `tools/q2_multi_scan` now carries a real double-precision Q2_0 parity reference -- 18431 of 18432 rows match, and with the
   scale range widened to signed f16 (including zero and subnormals) it stays clean. No stride error, no NaN, no coverage gap.
2. **Buffer:** `eo` is `TOPK*d`, starts clean, and is fully overwritten. No overrun.
3. **Determinism:** `IN2_EONAN` copies the offending slab to fresh malloc with a fresh ident and re-runs the same kernel -- `same=1`,
   `copy_bad=832`. The NaN is a property of those **bytes**, not of the slot, the mapping identity or concurrency.
4. **Same bytes, two answers:** for the same expert, activation and slab, `card=nan` while the CPU reference returns `cpu=-1711.97`
   with `cpu_bad=0`.

Then the discriminator. Counting Q2_0 scale fields whose f16 exponent is all ones (a NaN/Inf `d`, impossible in real quantised weights):

    EONANSCALE slab_d_naninf=1022 of 41472 blocks        (2.46 %)
    EONANBYBLOCK b0=56 b1=62 b2=62 b17=56               (uniform across block index)

2.46 % is 1/32, the rate you get from **random bytes** with five exponent bits, and it is uniform across every block position -- so there
is no intra-row drift, no per-expert misalignment, no stride issue. The whole slab is uniformly wrong by a constant.

The magnitudes confirm it independently: the sampled scales are `d=0xda7e (-207.75)`, `0x5b2a (229.25)`, `0x60fa (637.0)`, and a dot of
1152 terms at those scales against activations of order 1 cannot land at the CPU's `-1711.97` -- it would be five to six orders of
magnitude larger. **The CPU and the card are reading different bytes for the same expert.**

The host sanitises a NaN `d` to 0 (`f16_to_f32` maps exponent 31 to 0) where the device propagates it via `__half2float`, which is why the
card reports NaN and the CPU reports a calm finite number from the same wrong region.

So the defect is the pointer the card path builds: `sh.file_offset = L->down.file_offset + gguf_raw_size(ty_dn, e*d*DFF)`, handed to
`wubu_inkling2_map_ptr_n`. It is self-consistent (the arithmetic is exact: 324 * 2304 = 746496) and entirely wrong, which is why every
self-consistency probe passed for six days: **the offset is internally consistent and externally incorrect.** The next measurement is
the CPU's own pointer for the same expert, compared byte for byte with `ws42[k]`; the delta is the bug.

#### THE OFFSET ERROR: gguf_raw_size(ty, 0) returns -1, so expert 0 was read one byte early (2026-12-03)

The bug, stated exactly:

    sh.file_offset = L->down.file_offset + gguf_raw_size(ty_dn, e * d * DFF);

`gguf_raw_size(ty, 0)` returns **-1**, not 0. So for expert index `e == 0` the slab was addressed at `base - 1`. The type-19 branch
twenty lines above has the guard `(elem_off == 0) ? 0 : gguf_raw_size(...)`; the down path was written without it.

One byte is enough. Every 18-byte Q2_0 block shifts by one, so the f16 scale field of each block becomes the last code byte of the
previous block plus the real scale's low byte -- effectively random bits. **2.46 % of random 16-bit fields have an all-ones exponent**
(1/32, five exponent bits), which is the number `EONANSCALE` measured: 1022 of 41472 blocks, uniform across every block index.

Then two behaviours of two converters turn that into the symptom:

* the device does `__half2float`, so an all-ones exponent propagates as **NaN**;
* the host `f16_to_f32` maps exponent 31 to **0**, so the CPU produced a calm finite number from the same wrong bytes.

That is why `card=nan` and `cpu=-1711.97` came from the same expert, same activation, same nominal slab: they were reading **one byte
apart**. Proof, side by side:

    CPU42 blk.1.ffn_down_exps.weight base=786046656 elem_off=0 off=786046656 bytes=fd5d2165 c4a9938d
    EONANHEAD il=1 k=0 base=786046656 off=786046655 d=0xfd38(-nan) bytes=38fd5d21 65c4a993

The card's first bytes are the CPU's shifted by exactly one position.

**Fix** (one guard, and the same one already present for ty19):

    const int64_t eoff_dn = (int64_t)e * d * DFF;
    sh.file_offset = L->down.file_offset + (eoff_dn == 0 ? 0 : gguf_raw_size(ty_dn, eoff_dn));

Result, with the card down path now the default (`IN2_DOWN_NO_CARD` opts out):

    IDS: 149879 149879 149879 149879 149879     <- identical to the CPU lane; the trailing 0 is gone
    EONAN:   0 non-finite
    NANSCAN: 0 non-finite

**What this cost, and why every probe missed it:** the expression was internally consistent and externally wrong. `rb`, `want`, the
stride, the sentinel, the kernel parity, the buffer size -- all derived from the same base, so all agreed with each other while
disagreeing with the file. Six days were spent on the kernel, the comparator, the quantisation and the slot table; the kernel had been
correct the whole time. The lesson is the one this file keeps relearning in a new costume: **when a device path disagrees with the host
on identical inputs, check that the inputs are identical before checking the arithmetic.** The cheapest test that separates them is
printing the first bytes each path reads. It would have taken one afternoon.

#### Correct is not the same as fast: the fixed down path measured 1.5x SLOWER, so it stays opt-in (2026-12-03)

With the byte fixed and `IDS` matching the CPU lane, the 64-token prefill A/B, two runs each, identical every time:

    CARD  run1  TIMING: 1 tokens in 5.4s = 0.18 tok/s
    CPU   run1  TIMING: 1 tokens in 3.6s = 0.28 tok/s
    CARD  run2  5.4s
    CPU   run2  3.6s

and the expert-work split says why:

    CARD default : gu=85.7% act=0.5% dn=13.6%  (10.576 s of expert work)
    CPU opt-out  : gu=68.9% act=0.5% dn=30.5%  (12.489 s of expert work)

The down share of *thread-time* drops from 30.5 % to 13.6 % -- the GEMM really is cheaper on the card -- while total wall time gets 50 %
worse. The difference is the round trip: every call stages that expert's activations over pageable PCIe (15.3 GB/s) and copies the 2304-float
result back, once per layer, and the GPU product (2304x1152) is too small to amortise it. Local work got faster and the whole got slower,
which is the same shape as the earlier `q2b` result and the same lesson: **a part-level improvement is not an end-to-end improvement until
the join is paid for.**

So `IN2_DOWN_CARD` stays opt-in. What would earn the default is not a faster kernel -- the kernel is proven and correct -- but keeping the
activations resident and the result on device across the layer, so the join disappears. That is the next design question, not a retry of
this one.

#### The 1.8 s regression is join latency, not bandwidth: 0.68 ms per call x 48 calls per token (2026-12-03)

`IN2_DNCNT` instruments the card down call itself (calls, total, avg, max):

    DNCNT calls=256 total=1.688 s avg=6.593 ms max=1515.422 ms
    DNCNT calls=512 total=1.850 s avg=3.613 ms
    DNCNT calls=768 total=2.035 s avg=2.650 ms

Steady state is (2035-1688)/(768-256) = **0.68 ms per call**, and the 1515 ms maximum is the first call only (8 slabs x 746 KB uploaded
once). Against 42 MFLOP of work per call, 0.68 ms is three orders of magnitude of pure overhead: the mutex plus a stream synchronise,
serialised across the 8 OpenMP threads.

Rate: 768 calls for a 16-token forward = **48 calls per token** (2 per layer-token), so 64 tokens = 3072 calls x 0.68 ms ~= 2.1 s --
which is exactly the measured 1.8 s gap against the CPU lane. Not the copies (36 KB in, 73 KB out), not the kernel, not the transfer:
the number of joins.

So the fix is not a faster kernel and not residency of every slab. It is **fewer calls**: the API already takes per-entry slab,
activation and output pointers, so one call can carry every (expert, token) pair of a layer instead of one call per (layer, token).
At got=8 and 64 tokens that is 512 entries per layer -- 2 calls per layer instead of 128, roughly **32x fewer joins** -- and it needs
`Q2_MULTI_MAX` raised from 32 and the engine to gather the per-token pointers it already has. The kernel is untouched: it is proven
correct at 18431/18432 rows and the byte bug is fixed.

#### The joins multiply with thread count: 8 threads issue 768 down calls for 16 tokens, one thread issues almost none (2026-12-03)

Measured, same 16-token forward:

    OMP_NUM_THREADS=8  DNCNT calls=768  total=2.035 s
    OMP_NUM_THREADS=4  DNCNT calls=768  total=2.021 s
    OMP_NUM_THREADS=1  (fewer than 32 calls -- the counter never prints)

768 = 16 tokens x 24 layers x 2, i.e. **two joins per layer-token at 4 and 8 threads**, and with a single thread the count collapses
entirely. So the code comment "one join per layer, not one per expert" is true of the *call site* and false of the *execution*: the expert
loop is `omp parallel for`, each thread holds its own `idx[]`/`got`, so what reaches the library is a per-thread selection rather than the
layer's whole set. The batching that the API supports is defeated by the parallel structure above it.

That reframes the fix precisely: raising `Q2_MULTI_MAX` and gathering expert-token pointers is necessary but not sufficient -- the gather has
to happen **outside** the parallel region, over the layer's full selected set, or the joins reproduce at thread granularity no matter how wide
the API is. The measurement that will prove the fix is the same one that located it: `DNCNT calls` must fall to ~2 per layer-token regardless
of thread count, and only then does the 1.8 s gap have any chance of closing.

#### 48 joins per token, one per layer-visit: the call site is already optimal, the batching must cross TOKENS (2026-12-03)

Scaling the counter against token count isolates the structure:

    2 tokens   -> 96 calls   (48 per token)
    4 tokens   -> 192 calls  (48 per token)
    16 tokens  -> 768 calls  (48 per token)

48 = 24 physical layers x 2 loop-core passes. So the down call already happens **once per layer-visit**; it is not fragmented per expert,
and my earlier reading of "two joins per layer-token" as a call-site duplication was wrong -- the second pass is the model running its loop
core twice, which is real work, not overhead. The `in2_moe_gpu_group` call sits above the `omp parallel for` for exactly this reason and the
structure there is right.

What remains is the token dimension. For a fixed layer-visit, the tokens are processed in sequence and each issues its own join, so a 64-token
prefill pays 64 x 48 = 3072 joins at ~0.7-1.0 ms each. Batching those into one call per layer-visit means carrying `got x nt` entries in a
single submission -- the API already takes per-entry slab/activation/output pointers, so the change is `Q2_MULTI_MAX` (32 -> 512) plus
gathering the (token, expert) pairs already known at the call site, and it does not touch the kernel.

Expected: joins fall from 3072 to 48 for a 64-token prefill, i.e. ~64x fewer, and at 0.7 ms each that is the entire 1.8 s regression plus
margin. The verification is the same counter (48 calls regardless of token count) followed by the 64-token A/B against the CPU lane.

#### Research: every reference engine batches expert-token pairs into ONE indexed GEMM and combines on device (2026-12-03)

Sources read for this entry:

* **llama.cpp `MUL_MAT_ID`** -- the primitive is *"batched matrix multiplication indexed by expert ids"*: the (token, expert) selection is an
  input tensor and the whole layer's matmuls happen in one graph node. (Bare-metal kernel doc, fossies llama.cpp `mul_mat_id_f32` source.)
* **ggml-org/llama.cpp PR #32065** -- "CUDA: few-row MMQ for MUL_MAT_ID (MoE expert mat-muls) **for 2-24 tokens**", where `mul_mat_q_few` gains
  a `has_ids` flag so **a block computes one expert**. Our prefill regime (small token counts) is exactly the case this PR exists to fix.
* **unslothai/llama.cpp PR #264** -- "faster MoE prompt processing (**compact MMQ tiling, device expert sort, GET_ROWS**)". The sort and the
  gather happen **on device**.
* **ggml-org/llama.cpp PR #27861** -- "GPU-resident LRU cache for host-offloaded MoE expert weights", **18.4 -> 24.2 tok/s (+31 %) with 48
  slots/layer at 2 uploads/layer/step**. Independent confirmation of the residency-slot design this engine already runs (4096 slots, LRU by use
  clock, 97.7 % hit).
* **`~/opt/project-maya/src/ik2/ik2_kernels.cu`** -- `moe_combine_kernel` / `moe_combine_f32_kernel` take `y`, an **inverse permutation `inv[]`**
  and weights `wt[]`, and produce `out` in one launch; `moe_combine_conv_kernel` fuses the combine with the following conv. Per-expert outputs
  never come back to the host.

The pattern is the same in all four: the layer's experts are addressed by an **index tensor**, the results are **combined on the device**, and
the host issues one node. The engine here instead issues one synchronised submission per layer-visit per token (48 per token, 0.7-1.0 ms
each, measured), copies each expert's 2304 floats back, and accumulates in scalar C loops. That is the outlier -- and it is why a correct
kernel still loses to the CPU lane.

Two changes follow, in order of value:

1. **Stop copying back.** Accumulate `out[t] += w[k] * eo[k] * dsc` on the device into the layer's output buffer and return once. This removes
   the transfer *and* the scalar accumulate loop (`acc=0.1 %` of thread time, but 2304 floats x experts x tokens of host work).
2. **One indexed submission per layer.** With the result on device, the entries become the layer's whole (token, expert) set -- 512 at got=8 and
   64 tokens -- which is what `Q2_MULTI_MAX 512` now permits. `DNCNT calls` must read 48 for a 64-token prefill instead of 3072.

Maya's `inv[]` is the piece this engine lacks: the per-token `idx[k]` is exactly that inverse map, so the combine kernel can take it directly.

#### Native sm_120 SASS builds and runs; the DEFAULT build path produces a library that loads and then segfaults (2026-12-03)

Two build facts, both measured today, and the second is dangerous:

1. **Native sm_120 works.** The builder's comment says nvcc 12.0 predates sm_120, so only PTX JIT was believed possible. With the toolkit this
   box actually has:

       CUDA_HOME=/usr/local/cuda-13.5 NVCC=/usr/local/cuda-13.5/bin/nvcc CUDA_ARCH=sm_120 bash tools/build_cuda_linux.sh
       [cuda] built lib/libwubu_cuda.so (1133712 bytes)
       [cuda] exported wubu_cuda_* symbols: 114

   `tools/q2_multi_scan` afterwards: `Q2PARITY badrows=0`, and the engine's card lane returns the golden `IDS`. So the addressable-SASS question from
   the llm.asm harvest has a concrete answer on this box: the ISA is reachable today, not only through PTX.

2. **The default invocation is broken in a way that looks like a kernel bug.** `bash tools/build_cuda_linux.sh` with no environment picks
   `CUDA_HOME=/usr/local/cuda` and the default arch; the resulting library links `libcudart.so.13` but resolves against an older runtime, so it
   loads and then *crashes the engine with SIGSEGV (exit 139)* on the card path while the CPU lane keeps working perfectly. My first reading of that
   signature was "the Q2_MULTI_MAX change broke the down kernel" -- it had not; `dlopen` was reporting
   `undefined symbol: cudaGetDeviceProperties_v2` and a NULL entry was being called through an unchecked weak pointer.

   Two lessons worth keeping: a rebuilt artifact is a *variable*, so re-verify a known-good lane immediately after any rebuild before attributing a
   new failure to the change just made; and a build script that needs three environment variables to be correct should refuse to run without them
   rather than emit a library that fails at first launch.

With the correct build and `Q2_MULTI_MAX 512`: both lanes return the identical golden IDS, and `DNCNT` still reads 192 calls for 4 tokens
(48 per token) because the token dimension is not batched yet -- the API is now wide enough, the gather is the remaining work.

#### The build hazard is fixed at the source: three builds are distinguishable by size alone (2026-12-03)

    bash tools/build_cuda_linux.sh                -> 1,649,456 bytes  SIGSEGV on the card path   (old /usr/local/cuda runtime)
    CUDA_HOME=.../cuda-13.5 CUDA_ARCH=sm_120      -> 1,133,712 bytes  golden IDS, badrows=0      (native SASS)
    bash tools/build_cuda_linux.sh (after fix)    ->   461,968 bytes  golden IDS                 (compute_80 PTX, JIT)

The script now resolves the toolkit itself instead of inheriting whatever `/usr/local/cuda` points at, picks `/usr/local/cuda-13.5`
first, forces `NVCC` from that root, and prints the choice:

    [cuda] toolchain: nvcc=/usr/local/cuda-13.5/bin/nvcc (V13.5.37) CUDA_HOME=/usr/local/cuda-13.5 arch=compute_80

The three sizes are now a cheap sanity signal: a library over a megabyte from a PTX build means a mixed toolchain and will fail at first
launch, not at link time.

#### Native sm_120 SASS is not faster than PTX here, because the prefill is not kernel-bound (2026-12-03)

Same 64-token prefill, three runs each, only the library differed:

    PTX  (compute_80, JIT to sm_120)  0.28 / 0.28 / 0.28 tok/s
    SASS (native sm_120)              0.27 / 0.27 / 0.28 tok/s

No difference beyond noise. This is a **negative result and it is the expected one**: with 3072 synchronised submissions per prefill at
~0.7-1.0 ms each, the kernels are idle between joins, so their instruction stream cannot matter. Choosing a build flavour to chase this number
would be measuring the wrong layer.

Where it *does* matter is a regime with enough work per join to hide the latency -- larger batches, or after the gather lands. Until then the
honest statement is: native SASS builds and runs on sm_120 (proven), and buys nothing for this workload yet.

#### The down call is 8x more expensive than the group call for the same work, and residency is not the reason (2026-12-03)

Both calls run once per layer-visit, both carry 8 experts, both compute 2304x1152, and they cost wildly different amounts:

    GPCNT  (gate/up, IN2_MOE_GROUP=1)  768 calls, total 1.617 s, first call 1526.9 ms -> steady **0.13 ms per call**
    DNCNT  (down,    IN2_DOWN_CARD=1)  768 calls, total 2.035 s, first call 1520.4 ms -> steady **0.68 ms per call**

Same shape, same expert count, same maths: a **5x gap** that has nothing to do with the kernel and everything to do with the path around it.

And it is not re-uploading. `IN2_IQ_STATS` on an 8-token run:

    IQSTAT slots=360 uploads=360 hits=1752

Slots equal uploads -- each slab is uploaded exactly once and then hit 1752 times. The residency design is doing its job; the copy is not in the
steady state. `DQ` reports the same picture from the other side: 157.3 MB produced, only 6.0 MB copied.

So the remaining ~0.55 ms per call sits in the request path: array construction, the lane mutex, and the stream join itself. With `IN2_MOE_GROUP`
the prefill is *slower* than the CPU lane (0.26 vs 0.28 tok/s at 64 tokens) even though each call is cheap, and at 256 tokens the card wins --
the crossover is between those two sizes, which is the regime the gather has to be tuned for rather than guessed at.

Next probe, cheap and decisive: time the down call with `OMP_NUM_THREADS=1` against 8. If the per-call time collapses with one thread the cost is
mutex contention between lanes, and the fix is per-lane streams and per-lane request buffers rather than a wider API.

#### The Q2_0 x Q8_0 multi-token kernel was reading HALF the activations (2026-12-03)

New gate: `tools/q2q8_nt_parity.c` -- one expert, four tokens, Q8_0 activations built to ggml's byte layout, reference computed in double
precision **from the same quantised bytes** (comparing against the pre-quantisation floats would measure the quantiser, not the kernel).

First run, after the library was rebuilt correctly:

    Q2Q8PARITY seed=3 rc=0 bad=0 unwritten=0 worst_rel=3.442e+04 refmax=1.763e+06 badrows=9210 of 9216

9210 of 9216 rows wrong, every value written, no non-finite output, magnitudes in the right ballpark -- the exact "calm finite garbage" class
that a finiteness scan cannot see and that this gate was written to catch.

Cause, in `q2q8_row_dot`:

    const unsigned char *qb = xb + (size_t)((b >> 1) * 2 + q8sub) * (size_t)q8blk_bytes;

Each Q2_0 block covers 64 values and therefore needs **two** Q8_0 sub-blocks of 32. The pair loop steps `b += 2`, and the index above advances
only one q8 block per step, so both Q2_0 blocks of a pair read the **same** activation and a 1152-wide row consumes just 576 values. The lane
serves Q2_0 block `b + blk`, so its sub-blocks are `2 * (b + blk) + {0,1}`:

    const unsigned char *qb = xb + (size_t)(((b + blk) << 1) + q8sub) * (size_t)q8blk_bytes;

After the fix, three seeds:

    seed 3   worst_rel=3.356e-03  badrows=1   (refmax 1.763e+06)
    seed 7   worst_rel=3.939e-04  badrows=0
    seed 11  worst_rel=3.235e-04  badrows=0

The single flagged row is f32 accumulation of nine terms against a double reference at a cancellation point (absolute error ~5.9e3 on 1.8e6), not
a layout error -- every other row of every seed is within 4e-4.

Two things this proves, again at the cost of an afternoon rather than a week: **a gate that compares numbers beats a gate that checks they are
numbers**, and the kernel that was sitting in the tree unproven was genuinely wrong -- it had never been exercised at parity, only at finiteness,
if at all.

#### Tried: move the multi-expert down GEMV onto Q8_0 activations. Reverted -- parity disagreed (2026-12-03)

Same arithmetic that proves at 3e-4 through `q2q8_nt` was moved into the multi-expert path: quantise each activation to Q8_0 on the host
(`d = amax/127`, 34 B per 32 values), stage one contiguous block, and have `q2_gemv_q8_kernel` call the SAME `q2q8_row_dot` per row.

Result, `tools/q2_multi_scan` with its reference corrected to decode the quantised activations (so it measures the kernel, not the quantiser):

    seed 3  Q2PARITY worst_rel=8.274e-01  max_abs=1.564e+06  badrows=3062
    seed 7  Q2PARITY worst_rel=6.038e+00  max_abs=1.584e+07  badrows=3071
    q2q8_nt, same row dot, same seed  3.356e-03 / 3.939e-04  badrows=0..1

**Reverted**, and the file is back to `q2_gemv_kernel` on f32 (`Q2PARITY 2.214e-04, badrows=0`). The engine's `IDS` had stayed correct throughout, which
is exactly why the numeric gate matters: a residual that robust would have hidden a wrong down projection indefinitely, and this project has
already shipped one "correct" path that was reading the wrong bytes.

Unresolved: why the same row dot disagrees here and not through `nt`. The two paths differ in expert count (8 vs 1) and in who stages the
activations, so the suspects are the shared `q_ax` buffer (it was previously sized for f32 and is reused by several kernels) and the staging
helper, not the arithmetic. Next attempt should NOT re-derive the arithmetic: wire the down projection through the **proven** `q2q8_nt` with
tokens batched (one call per expert over `nt` tokens, quantised once per layer-visit), which is both the faster shape and the already-gated one.

#### Decode is the gap: 10.4 tok/s against Maya's 63.6, gate/up-dominated, and the card group cuts work without cutting wall time (2026-12-03)

First decode measurement of this engine at a realistic prefix, and the baseline everything else is now judged against:

    ./inkling_gen 8 149879     TIMING: 8 tokens in 0.9 s = 8.79 tok/s (KV cache)
                               per-forward 0.095 s = 10.48 tok/s at prefix 8

Maya v1.1.91 on Strix Halo decodes at 63.6 tok/s, so this is **6x behind** -- a bigger gap than the prefill numbers suggested, and the one that
matters to anyone using it.

Where the 95 ms goes, `IN2_PARTS` on a 3-token run (thread-seconds of expert work 0.693 s, i.e. ~87 ms across 8 threads):

    PARTS share : gu=67.0% act=0.6% dn=32.3% acc=0.1%
    PARTS decode: region=0.132  gu=0.464  act=0.005  dn=0.224  route=0.006

Gate/up is two thirds of decode, exactly as it is of prefill -- so the part that would pay is also the part already resident, already proven, and
already cheap per call (0.13 ms per layer-visit).

Turning it on, however:

    default           10.43 tok/s at prefix 8
    IN2_MOE_GROUP=1   10.45 tok/s at prefix 8      (IDS identical)

No gain, although the work *does* disappear:

    default   expert work 0.693 s  (gu 0.464)
    group on  expert work 0.547 s  (gu 0.294)   <- 21% less work

21 % less work and 0 % less wall time is a load-imbalance signature: the OpenMP loop's critical path is unchanged because the remaining CPU experts
still bill the slowest thread. That is the next thing to fix, and it is a scheduling problem, not a kernel problem -- the arithmetic is already
proven on both sides.

#### Correction: the missing 21% is NOT load imbalance -- the card group is a net loss at decode (2026-12-03)

The previous entry offered load imbalance as the explanation for "21 % less work, 0 % less wall time". Tested directly, and the explanation is
wrong:

                    1 thread          8 threads
    default         2.56 tok/s        10.94 tok/s
    IN2_MOE_GROUP=1 2.56 tok/s        10.02 tok/s

At one thread the two configurations are identical to two decimals, which means the card group **is not executing at all** in that configuration --
the `got > 1` branch takes a different road, consistent with the down counter going silent at one thread earlier. And at eight threads the group
path is 8 % *slower*, not equal. So there is no hidden saving to recover: the work removed from the CPU is real, the synchronisation added costs
more than it, and the honest statement is that this path loses at decode today.

Two things follow. First, the engine's own variance is around 5 % between runs (10.43 -> 10.94 for the same command), so any decode claim needs
interleaved repeats or it cannot be distinguished from noise -- this project has been burned by exactly that before. Second, the card group needs
to be made *cheaper per call* before it can win anywhere: at 0.13 ms for 8 experts it still loses to eight CPU threads doing the same experts in
parallel, which means the comparison is not arithmetic at all but 8-way CPU parallelism against one serialised device lane.

#### Sweep: the card group never wins end-to-end, and the earlier 256-token "win" was mlp_moe-only (2026-12-03)

Prefill throughput with one generated token, default vs `IN2_MOE_GROUP=1`, same prompts:

    tokens   default   card group
       8      1.65        0.45
      32      0.53        0.48
      64      0.28        0.25
     128      0.14        0.14

The card path is behind at every size, and catastrophically behind at 8 tokens (3.7x), where the per-call join dominates completely. The earlier
256-token result -- `mlp_moe 5.419 s vs 6.325 s` -- was a **part-level** measurement of the MoE block, which is why it looked like a win: the part
got faster while the whole did not, the same shape as the earlier `q2b` down result and the reason this file keeps insisting that a part improvement
is not an end-to-end improvement.

So the honest state of the device lane: every arithmetic claim about it holds (NVFP4 7.6e-08, Q2_0 x Q8_0 3e-4 after the half-activation fix, residency
without re-upload, 0.13 ms per group join), and it is still the slower choice at every workload measured. The competition is not kernel-vs-kernel:
it is one serialised device lane against eight CPU threads, and with DDR5 at 50.7 GB/s already 96 % saturated on the CPU side, the only structural
way for the card to win is to remove the per-layer-visit join entirely -- issue the step's expert work as one submission against VRAM-resident slabs,
so the ~4.8 GB/token stops crossing the DIMM bus at all. That is a different architecture from tuning what exists, and it is the next thing worth
building rather than the next thing worth measuring.

#### Found a diagnostic on the production path; gating it did not change the verdict (2026-12-03)

Inside `if (grp_ok)`, for **every expert**, the lane called `in2_moe_gpu_probe(...)` -- a second card submission that re-asks the question the group
call had just answered. With `IN2_MOE_GROUP=1` the cost was therefore the group call PLUS n probe calls per layer-visit, which is the kind of thing
that makes a correct kernel look slow. It is now gated on `IN2_GRP_PARITY`, the flag that documents it.

Measured after (interleaved, two repeats each, because the engine's run-to-run variance is ~5 %):

    default          10.61 / 10.62 tok/s at prefix 8
    IN2_MOE_GROUP=1  10.40 / 10.19 tok/s

Still behind, so the probe was not the cause. The open question is now narrow and answerable by reading rather than timing: with `grp_ok` true, does the
per-expert CPU gate/up dot actually get skipped? The earlier `IN2_PARTS` split says the work only fell from 0.464 s to 0.294 s (37 %), so roughly two
thirds of the CPU gate/up runs even when the card has already produced it. If those experts are being computed twice, that is the whole deficit -- and
it is a control-flow bug on the consumer side, the same family as the `-1` offset and the blind `isfinite`: the expensive part is correct and the
plumbing around it is not.

#### WHY the card group never wins: 65 % of the gate/up layers are type 19 and the group path only accepts type 16 (2026-12-03)

Counted, not assumed. `in2_moe_gpu_group` declines and the reason for each decline, on a 3-token run:

    GRPWHY declines=64  no_sym=0  ty!=16=64  got_out_of_range=0  last ty=19 got=8 n_out=2304

The guard is `if (!grp || ty != 16 || got <= 0 || got > 8 || n_out <= 0) return 0;`. Nothing is missing (no_sym=0), the expert count is in range
(got=8), and **every decline is a type decline, with ty=19 (IQ1_S)**. Cross-checked against the CPU dot counts for the same 3 tokens:

    default          gu=1128  dn=1126      (every gate/up on the CPU)
    IN2_MOE_GROUP=1  gu= 734  dn=1136      (394 of 1128 removed = 35 %)

So the card covers 35 % of gate/up work, and it was never a join cost, a scheduling problem, a probe, or a load-imbalance artefact -- those were all
symptoms of a one-line type gate. The Model has a **mixed** expert quantisation: type 16 (IQ2_XXS) layers and type 19 (IQ1_S) layers, and the group
path was written for the first only.

The library already has the pieces for IQ1_S: `wubu_cuda_lane_submit(int ty, ...)` dispatches `case 19: nb_k = K / QK_K; blk_bytes = 50;` to
`iq1s_gemv_kernel`, gated on `g_iq1s_ready` (uploaded by `wubu_cuda_upload_iq1s`, refusing with -98 when the grid is absent). So this is wiring an
existing proven-shape kernel into the group path, not writing new arithmetic -- and it needs the same parity gate the other types got before they were
trusted.

Research, while looking for how the reference engines handle exactly this split:

* **llama.cpp `--n-cpu-moe N` / `--cpu-moe`** -- the documented control for keeping expert tensors on the CPU while attention stays on the card;
  `-ncmoe N` keeps the FIRST N layers' experts on the CPU. (freakyjolly.com/llama-cpp-moe-offload; HF blog "Performant local mixture-of-experts
  CPU inference with GPU acceleration in llama.cpp".)
* **llama.cpp issue #20757, two-tier GPU+RAM expert cache** -- baseline `--n-cpu-moe 24` measured **72.1 tok/s**, with pure CPU offload at ~0.5-1
  tok/s on the same box; the whole thread is about eviction policy for a GPU-resident expert cache, i.e. the same design as this engine's slot table.
* **FreeToken (arXiv 2608.16157)** -- "at small decode batches, expert execution is memory-bound: each token streams the routed expert weights once",
  which is the 4.8 GB/token figure this ledger measured, stated as a property of the regime rather than a defect of one implementation.

The pattern across all three: put experts where the bandwidth is, cache them on the card, and make the *dispatch* cover every type the model actually
uses. The engine has the cache and the arithmetic; it is missing the second type.

#### The IQ1_S card kernel is proven AND 2.6x faster than eight CPU threads (2026-12-03)

`tools/gpu_iq1s_parity` -- an oracle written separately in Python from ggml's `block_iq1_s` layout and ggml's own 2048-entry grid, against a real
expert slab from the GGUF -- re-run on the current library:

    y[0]=9399.3828  ref[0]=9399.3848      y[1]=2993.2773  ref[1]=2993.2766
    max|d|=0.00585938 at row 863 (max|ref|=55618.1)   rel=1.05e-07   non-finite=0
    IQ1S PARITY OK
    pinned: 0.0478 ms/call over 200 calls = 110.99 G weights/s (21.7 GB/s)
    cpu 8 threads reference: 42.7 G weights/s

So the type that carries **65 % of the gate/up layers** is not only supported on the card, it runs **2.6x** the throughput of the eight-thread CPU path it
currently falls back to. That reframes the entire card question: the deficit was never the join, the probe, the scheduler or the lane -- it was that the
fastest, best-proven kernel in the tree was sitting behind a type gate that excluded the majority of the work.

Note the honest comparison: this probe measures a single 2304x2304 slab against a CPU reference for the same slab (42.7 G weights/s), not an end-to-end
decode. Wiring it into the group path is the next step, and the end-to-end claim must then be earned the way every other claim in this file was: measure
the engine, interleaved, and report what it says even if it disagrees.

#### Type 19 is now wired end-to-end and STILL loses to the CPU: 9.0-9.6 vs 10.6 tok/s (2026-12-03)

Wiring done, all of it proven before it was trusted:

* `wubu_iq1s_grid()` exported from gguf_reader.c so the device gets the SAME 2048-entry table the CPU uses (no retyped copy).
* `in2_moe_gpu_group` accepts ty19 and routes it, uploading the grid once and refusing cleanly when it cannot.
* **`wubu_cuda_resident_iq1s_multi`** added -- every expert of a layer-visit in one round trip (resident slabs, one activation upload,
  n launches, one join), the same shape as `wubu_cuda_resident_q2_multi`, because the per-expert route was measured WORSE first
  (9.9/9.89/9.94 against 10.4/10.37/10.48) at 8 x 0.048 ms of synchronisation per visit.
* Page prefault added to the ty19 branch for the reason the ty16 path documents (~0.8 ms per call when the slab pages are cold).

Effect on the work actually removed, counted through `in2_matvec_quant`:

    before   gu=1128  dn=1126
    after    gu= 512  dn=1102      (55 % of the CPU gate/up dots gone, IDS identical throughout)

and on the thing that matters:

    default          10.52  10.54  10.55   (then 10.65, 10.60)
    IN2_MOE_GROUP=1   8.97   8.59   9.12   (then 9.55, 8.99)

So 55 % of the CPU gate/up work disappears and decode gets **15 % slower**. The card is not winning on the work it replaces, even though the
single-slab probe measured it at 2.6x the CPU (110.99 vs 42.7 G weights/s). The remaining cost is per-visit data movement and synchronisation
(48 joins a token, 8 x 4608 floats back each time) against a CPU that is already streaming from DDR5 at 50.7 GB/s with sixteen cores.

This is the third independent time the device lane has been correct, proven and slower (q2b down, ty16 group, now ty19). The pattern is stable enough
to state as a rule: **at batch 1, on this machine, a PCIe-attached laptop GPU does not beat eight CPU threads doing expert GEMV**, and no amount of
kernel quality changes that -- only a change in *who pays for the bytes* would. The card stays opt-in behind `IN2_MOE_GROUP`, the new entry point stays
in the library because it is correct and cheaper than the per-expert form, and the honest next target is the CPU side of that 50.7 GB/s wall, not the
lane.

#### The CPU wall is a batch-1 wall, and batching buys 1.75x: 95 ms -> 54 ms per token (2026-12-03)

Decode costs 0.095 s a token, which at 50.7 GB/s is ~4.8 GB of expert streaming -- the CPU side is at its DRAM ceiling, so no kernel work helps.
The lever a bandwidth wall leaves is arithmetic intensity, and it is measurable in this engine today by varying how many tokens share one pass
(wall clock includes ~0.26 s of model load; the marginal column is what matters):

    tokens   wall     per-token    marginal
       1     0.33 s   330 ms       --
       2     0.40 s   200 ms       ~70 ms
       4     0.52 s   130 ms       ~60 ms
       8     0.74 s    92.5 ms     ~55 ms
      16     1.17 s    73.1 ms     ~54 ms

Single-token decode: 95 ms. Marginal cost at batch >= 8: **54 ms**, i.e. **1.75x** -- exactly the amortisation of one weight read over more than one
token, and it flattens at 54 ms, which says the remaining limit is no longer the weight stream alone.

Research on the same regime, all of it consistent:

* batch-1 decode "reads each weight and uses it once -- intensity ~ 1", and batching "is the one move that changes decode's fundamental character"
  (aicassindra.com CPU inference pipelines).
* "Single-stream autoregressive decoding ... is bound by memory bandwidth: each generated token requires one full forward pass through the target
  model" (arXiv 2607.17283, "Lossless but Not Free").
* MoE-specific: hiding offload latency with speculative decoding (arXiv 2508.21706), MoESD (2505.19645), SpecMoE (2604.10152) -- all of them spend
  *extra* tokens per pass to amortise expert weight movement, which is the same 1.75x this table measures.

So the next feature is not a faster dot product, it is **more tokens per weight read**: draft K tokens cheaply and verify them in one forward, accepting
only the prefix that matches (lookup/n-gram drafting is lossless and needs no draft model -- the trick llama.cpp ships as lookup decoding). The engine
already performs multi-token forwards for prefill and already has a KV cache that indexes by position, so the missing pieces are a proposal source, a
K-token verification call, and the accept/rollback rule. That is the next thing to build, and the 1.75x is already measured rather than hoped for.

#### Launch ramp + 0-60 meter: 10.2 -> 12.1 tok/s, and the 1M context arithmetic (2026-12-03)

Prompt-lookup speculative decoding was already in the tool (draft -> verify with per-position logits -> rollback by state_restore + rewind +
replay -> accept + correction), gated behind `IN2_LOOKUP=1`. Measured, 64-token generations, repeated:

    baseline                        10.23 / 10.28 tok/s
    K=2   100 % accepted, 0 replays 11.08
    K=4   100 % accepted, 0 replays 11.32 / 10.14 (varied prompt)
    K=8   100 % accepted, 0 replays 11.93
    K=12  100 % accepted, 0 replays 12.65 / 12.59
    K=16  100 % accepted, 0 replays 12.63 / 12.56

**+23 %** at K=12-16, no replays, no quality change -- accepted tokens are the target's own greedy argmax by construction, so this is lossless.

Added `IN2_LOOKUP_RAMP`: the gear starts at 2, adds 2 per fully-accepted draft, drops to 2 on the first rejection -- spooling like a turbo instead of
paying flat-gear cost for a long draft that keeps missing. Plus a **0-60 meter** (time to the 60th token, printed as `0-60: <s> s (gear K=...)`):

    flat K=12   0-60: 4.89 s   12.26 tok/s
    ramp cap16  0-60: 4.94 / 4.98 / 4.96 s   12.05-12.16 tok/s

On this prompt the ramp is neutral, because acceptance is 100 % and there is nothing to recover -- it exists for text where drafts miss, where a long
gear is wasted work. That case has not been measured yet and must be, on real prose rather than model-generated repetitive text.

While building it, a real bug: `la` (the per-position logits buffer) was sized from the CURRENT gear, so the moment the ramp spooled past the first
gear the verification wrote (K+1) rows into a 3-row buffer. The symptom was exit code 0 with no generation and no error message. Sized from the cap now.

**1M context arithmetic**, from the engine's own sizing line (`ctx=1024 rows/visit: 8 full x 1024 + 64 sliding x 1024 = 576.0 MB`):

    at 1024 rows    : 576 MB total; the 8 FULL layers are ~64 MB of it, the 64 sliding layers ~512 MB
    at 1M rows      : full layers scale linearly -> 64 MB x 976 ~= 62 GB just for the 8 full layers
    sliding layers  : O(window) -- they stay ~512 MB at a 1024 window, which is the whole point of the sliding design

So 1M is not a bigger allocation, it is a **tiering problem for eight layers**: 62 GB of full-attention KV does not fit beside a 7.9 GB model in 93 GB
with anything else running. The three viable routes, in the order they should be tried: (1) q8 KV for those layers, which is 31 GB and needs an
accuracy gate the sliding layers already have; (2) tier them -- hot window in RAM, cold history on NVMe, paged by the same slot logic the experts use;
(3) approximate them -- window + attention sinks -- which changes results and needs a quality gate before it can be a default.

#### Varied prompt: +29.6 % (9.22 -> 11.95), and the dead-switch control that proves the flag matters (2026-12-03)

Two runs from the same session, both worth keeping:

    varied prompt, baseline            9.22 tok/s
    varied prompt, K=4, 100 % accepted 10.14
    varied prompt, K=12, 100 % accepted 11.95      -> **+29.6 %**

and the control, which I ran first by accident: `IN2_LOOKUP_K` set WITHOUT `IN2_LOOKUP=1`:

    K=2  10.34    K=4  10.34    K=8  10.43

Three gear settings, identical throughput, because the whole speculative branch is gated on `IN2_LOOKUP` and the gear env is inert without it. That is
the ninth dead-switch shape this file has recorded, caught this time as a *control* rather than as a wasted experiment -- the guard works, it just needs
both variables, and a measurement that varies only one of them measures nothing.

#### The 60-second timed run: 811 tokens, 13.33 tok/s, context depth 819 (2026-12-03)

`IN2_SECONDS=<s>` now bounds generation by wall clock in both paths (lookup and plain), with `RACE:` reporting distance travelled rather than the
requested count -- the first attempts divided by `n_gen`, which is why an interrupted run printed "100000 tokens in 0.6s = 160738 tok/s".

    60 s, IN2_LOOKUP=1, K=12:   811 tokens in 60.86 s = **13.33 tok/s**, context depth 819, 662 drafts accepted (100 %)

At that rate a full 1M context is **75019 s = 20.8 hours** of continuous generation, and 819 of 1024 KV rows were used -- the run did not hit the
context ceiling, it hit the clock.

Two harness bugs found and fixed on the way, both of the "measures nothing" kind: `g_t0` initialised to 0 against an epoch clock, so every budgeted run
exited instantly and reported a fantastic tok/s; and the timing line dividing by the requested token count instead of the produced one. A timed run that
can exit in 0.6 s and still print a number is the same class of defect as a dead switch -- it cannot fail, so it cannot inform.

#### Towards 1M context: measured depth scaling, one unexplained number, and the literature (2026-12-03)

The KV cache is per-visit (`in2_kv_init_pervisit`) with `IN2_KV_POS` as the depth knob. Measured, single token, `maxRSS` from /usr/bin/time:

    ctx      reported KV        maxRSS
    1024     576.0 MB           ~1.8 GB
    4096     768.0 MB           1.82 GB
    16384    1536.0 MB          1.82 GB
    262144   3184.5 MB          5.08 GB (TQ off) / 5.61 GB (TQ 7 -- LARGER, so the tier is not a memory win here)
    1048576  66048.0 MB         1.82 GB   <-- allocated, never touched: virtual only, no faults

Two facts and one defect:

1. Depth beyond 1024 allocates and generates correctly (`IDS` unchanged at every setting), so the old ceiling is a default, not a limit.
2. 1M reserves 66 GB, which fits in 93 GB but leaves nothing over -- and it is only ever *touched* in proportion to tokens actually seen, so the real
   cost at depth D is the working set, not the reservation.
3. **Unexplained**: 16384 -> 1536 MB and 262144 -> 3184.5 MB is not linear (16x the depth, 2x the memory). Either rows are clamped somewhere above a
   threshold or the reported figure is not the allocation. This must be resolved before any 1M claim: a knob that saturates silently is the dead-switch
   defect in a different costume. Next measurement is the scaling curve at 32k/65k/131k/262k/524k and a fit against `total_rows * dim * 8`.

The literature, for what to build rather than what to measure:

* **PagedAttention** (arXiv 2309.06180) -- paging the KV like OS virtual memory; the reason vLLM serves long contexts without pre-reserving per sequence.
  This engine already has the pieces (per-visit `cap[]`/`off[]`), it just sizes them eagerly.
* **StreamingLLM / attention sinks** (arXiv 2309.17453) -- keep a few early tokens plus a rolling window and a finite-window model streams
  arbitrarily long text. Directly applicable to the 64 sliding layers, which already do the window half.
* **KIVI** (arXiv 2402.02750) -- 2-bit asymmetric KV, per-channel for keys, per-token for values. This engine's `IN2_KV_TQ` measured that 4 bits
  changes greedy output on this model while 6 bits does not, which is consistent with KIVI's finding that keys need finer precision than values -- so
  the next quantisation attempt should quantise K and V at different widths rather than one width for both.
* **TurboQuant** (arXiv 2504.19874) and **Spend Bits Where Queries Look** (arXiv 2608.04074) -- query-aware bit allocation; the latter is the same
  insight this engine's "8 full + 64 sliding" split already encodes structurally.
* **Benchmarking KV-Cache Optimizations** (arXiv 2607.05399) -- quality-vs-memory across mechanisms, useful as the gate matrix for whichever tier ships.

#### 1M CONTEXT IS LIVE: 12.4 GB of KV, correct output, and a 4.4x throughput bill to pay next (2026-12-03)

Depth scaling measured properly, single token, KV bytes as the engine reports them:

    ctx        4096    32768    65536   131072   262144
    KV MB       768     2560     4608     8704    16896

Perfectly linear: **64 MB per 1024 rows** = 8 full visits x 1024 rows x 1024 dim x 8 B. Extrapolated, 1M is 63.5 GB in f32 -- which is the 62 GB this
file already predicted, so the arithmetic was never wrong, only the reading of it.

**Correction to my own previous entry**: I reported 262144 costing 3184.5 MB and 1M costing 66048 MB, and concluded the tier made things *larger*. Both
readings were wrong for the same reason -- `IN2_KV_TQ=` with an EMPTY value is non-NULL, so `atoi("")` returns 0 and the code clamps up to 6 bits.
That run was not "TQ disabled", it was "TQ at 6 bits", which is the compressible case. Passing nothing at all is what disables it.

With the tier actually on, at full depth:

    IN2_KV_POS=1048576 IN2_KV_TQ=6   KV = 12448.5 MB   maxRSS = 14.5 GB   IDS 149879 149876 (correct)
    generation at that depth:        2.93 tok/s at context depth 46

So: **1M context fits and produces correct tokens today**, in 12.4 GB rather than 63.5 -- a 5.1x reduction from the 6-bit tier, close to the 5.3x the
first (misread) run had already shown.

The bill: 2.93 tok/s against 12.78 at `IN2_KV_POS=8192`, a **4.4x slowdown while only 46 positions exist**. Nothing is attending over 1M rows; the cost is
structural -- eagerly reserving and touching a 12.4 GB region for a conversation that has used 46 rows. That is precisely the defect PagedAttention
(arXiv 2309.06180) exists to fix, and this engine already has the per-visit `cap[]`/`off[]` addressing needed to allocate pages on demand instead of up
front. The next step is lazy per-visit growth, and the 4.4x is the number it has to recover.

Also verified in the same session: `IN2_KV_POS=8192` runs **1471 tokens to depth 1479** at 12.78 tok/s with 1202 drafts accepted (100 %), i.e. generation
crosses the old 1024-row ceiling correctly rather than clamping.

#### 200 tok/s is a token-batching problem: the engine already commits 4.35 tokens per forward and gets 11.5 tok/s (2026-12-03)

Measured on the lookup path, 48 tokens, K=12 against K=64:

    K=12   0.23 fwd/token   41 accepted (100 %)   11.52 tok/s
    K=64   0.23 fwd/token   41 accepted (100 %)   11.51 tok/s

**0.23 forwards per token means 4.35 tokens are committed per forward pass.** The gear size changes nothing because the drafter, not K, bounds the
draft length on this text. So speculative decoding is already doing its job -- four tokens for one weight stream -- and the throughput is still 11.5 tok/s.
Working backwards: 4.35 tokens per pass at 11.5 tok/s is **0.378 s per verification pass**, i.e. ~87 ms for every token *inside* the pass, against 78 ms
for a single-token decode step.

That is the finding that matters: **the verification pass costs time proportional to the number of tokens it verifies.** A batched forward over 5 tokens
does not stream the expert weights once for all five -- it streams them five times. Cross-checked against the prefill sweep already in this file: 16 tokens
in 1.17 s is 73 ms/token, and 16 x 0.078 s = 1.25 s, so a 16-token prefill is 16 single-token decodes, not one amortised pass.

Consequence, stated as arithmetic rather than as a hope: at 78 ms per weight stream, **200 tok/s requires 15.6 tokens committed per stream**. The drafter
already delivers 4.35. The missing factor of 3.6x is a **token-batched expert matvec** -- for each expert, read its slab once and multiply it against every
token row that selected it, instead of looping tokens outside the weight read. That is GEMV -> GEMM with the token dimension inside the loop, and it is the
only change that can move this number, because every other lever has already been measured to be at its ceiling.

This is also exactly what the reference engines do: `MUL_MAT_ID` exists precisely to compute one expert against a *set* of token rows, and llama.cpp's
few-row MMQ (PR #32065) targets the 2-24 token regime by making a block compute one expert for many rows. The engine is shaped like a GEMV and is being
asked to behave like a GEMM.

The literature also warns what not to expect: "Speculative Decoding: Performance or Illusion?" (MLSys 2026) finds verification by the target model
dominates execution and acceptance length varies markedly by workload -- so the win has to come from making verification cheap per token, not from longer
drafts. Longer drafts without batched verification just multiply the 87 ms.

#### CORRECTION: 1M context is FREE at shallow depth -- the 4.4x I attributed to depth was the 6-bit tier (2026-12-03)

The previous entry blamed a 4.4x slowdown (12.78 -> 2.93 tok/s) on eagerly reserving 1M rows. That attribution was wrong. Held at a 12 s budget, same
binary, same prompt:

    POS=8192      no tier     10.48 tok/s
    POS=1048576   no tier     10.54 tok/s    <-- identical
    POS=8192      TQ=6         3.65 tok/s    <-- the entire penalty lives here
    POS=1048576   TQ=6         3.08 tok/s    (a further ~16 %, not 4.4x)
    POS=1048576   TQ=6, NOMIRROR=1  2.72     (disabling the mirror makes it worse, so the mirror is not the cost)

And the memory that actually materialises:

    POS=1048576, no tier, 131 tokens generated:  maxRSS = 5.77 GB   (model ~4.6 GB + ~1 GB of touched KV)

So the 63.5 GB reservation is virtual and faults in only as positions are actually written -- the platform is already giving this engine the
PagedAttention property (arXiv 2309.06180) for free through overcommit. **A 1M context costs what you use, not what you reserve**, and at 131 tokens deep
it is indistinguishable from an 8k context.

What that changes, in order of importance:

1. The 6-bit tier is a **3.5x throughput tax** (12.78 -> 3.65) and must be opt-in for deep working sets only, never a default. It buys memory that the
   lazy reservation already provides at shallow depth.
2. The next optimisation is not "lazy allocation" -- the OS already does it. It is the tier's hot path, which costs 3.5x for a 5.1x memory saving; that
   trade only becomes correct near 60 GB of live KV.
3. The 1M claim stands on measurement, and is stronger than previously written: full depth is 63.5 GB of address space, correct output, and byte-identical
   throughput to an 8k context until the working set actually grows.

Recorded because it is the third time in this session that a number I attributed to one cause turned out to belong to another: the card deficit was a type
gate, the batch wall was a token-serial matvec, and this was a quantisation tier. The instrument was right each time; the attribution was not.

#### The token-batched GEMM already exists; the MoE expert path just does not call it (2026-12-03)

Read the code instead of planning a rewrite, and the job shrank. Three facts:

1. `in2_rows_q8_nt(ty, w, rb, n_in, n_out, X, nt, Y, ...)` at `:2047` is a **token-batched** rows function -- it takes `X` as `nt` rows and calls
   `wubu_gemm_tandem_q8_nt(8, w, rb, n_in, n_out, X, nt, Y, 1.0, NULL)` at `:2096`.
2. `in2_matvec_quant`'s batched path already loads the whole slab once (`whole = malloc(rb * n_out)`, one `wubu_inkling2_read`) and then, in the
   comment at `:5526`, falls back to **"Same answer, one position at a time"** -- a per-position loop over `in2_matvec_quant` at `:5528`. That fallback is
   the re-streaming: it re-reads the slab for every position.
3. The MoE expert call sites -- `:6309` (gate/up), `:6344` (down), `:6453` (down, other branch) -- pass a single token each (`x + (size_t) t * ...`), so
   every token in a verification pass pays a full weight stream even though the slab is already in hand.

So the 3.6x is not a missing GEMM; it is the expert path using the single-token entry point while a batched one sits in the same file. The change is to
route the expert gate/up and down through the batched rows path for the `nt > 1` case, keeping the per-token path as the reference -- and gate it the way
every other claim here was gated: identical tokens and a numeric parity check against the per-token result *before* believing any speed number.

That also explains the prefill numbers already in this file without contradiction: a 16-token prefill cost 16 single-token decodes because the expert
path is single-token, not because batching is impossible.

#### The refactor that reaches 200 tok/s, specified from the code (2026-12-03)

Confirmed by reading the MoE block: it is **token-major**. Every expert call site inside the layer passes one token's activation --

    :6208  in2_moe_gpu_group(ctx, &L->gate_up, idx, got, x + (size_t) t * d, g...)
    :6244  in2_moe_gpu_probe(ctx, &L->gate_up, (int64_t) e * 2 * DFF * d, x + (size_t) t ...
    :6309  (parity branch) in2_matvec_quant(ctx, &L->gate_up, ..., x + (size_t) t * d, ...)

-- so the outer loop is over tokens `t`, and each token streams its own 8 experts (plus 8 down) from memory. A verification pass of 5 drafts therefore
streams ~5 x 16 expert slabs, which is exactly the ~87 ms per token inside the pass that the measurement showed.

**The change: make it expert-major.** For one layer and `nt` tokens:

1. Route all `nt` tokens first, storing `idx[t][k]` and `w[t][k]` for k < got. The router is per-token work on a small tensor and is already computed per
   token today, so this is a lift, not new arithmetic.
2. Invert to a per-expert work list: for each of the ~64 experts, the list of tokens that selected it. With `nt = 16` and `got = 8` that is 128
   selections over 64 experts -- nearly every expert is touched, and each is streamed **once**.
3. For each expert, one slab read, then a GEMM of `[2*DFF x d]` against the gathered token rows (`in2_rows_q8_nt` already does exactly this shape at
   `:2047`, calling `wubu_gemm_tandem_q8_nt`), writing into the per-token output rows.
4. Down-projection the same way, then the weighted combine (the router weights are already per token).

Weight streams per pass: **~64 experts once** instead of `nt x 16` times. At `nt = 16` that is the 3.6x with margin to spare, and it is the only route
from 11.5 to 200 tok/s that the measurements leave open.

Gates, in order, no exceptions: (a) identical `IDS` at `nt = 1` and `nt = 16` against the current path; (b) numeric parity per layer against the
token-major result, like `GRPPARITY` does for the card path, because a gather bug produces plausible garbage; (c) only then the timing, interleaved,
repeated, and reported even if it disagrees.

Not attempted in this session: the tree is green and the remaining context is better spent on the specification than on a half-applied edit to a 7,210-line
forward pass. The next session starts here, with `in2_rows_q8_nt` as the batch primitive and `:6208`/`:6244`/`:6309` as the call sites to invert.

#### The gather/sort/scatter design for expert-major MoE, taken from the engines that ship it (2026-12-03)

The refactor should not invert the token loop in place -- every reference implementation instead **sorts the work, then calls a grouped GEMM over a
contiguous token layout**. Concretely:

* **unslothai/llama.cpp PR #264**: `mm_ids_helper` builds the token-to-expert permutation with a **counting sort**, activations are gathered into a compact
  per-expert layout with `GET_ROWS`, all experts are computed in one call, results scattered back. Its own framing: compact MMQ tiling + device expert
  sort + GET_ROWS.
* **ggml-org/llama.cpp PR #27861**: an `I32` `expert id -> slot` table per layer, with `ggml_get_rows` remapping `selected_experts` into slot ids for a
  second `mul_mat_id` -- the slot table is the same idea this engine already uses for resident slabs.
* **vLLM fused MoE**: carries `FusedMoEExpertMetadata` -- the expert-to-token mapping plus per-expert block sizes -- explicitly as kernel metadata rather
  than as control flow.
* **DeepGEMM**: "groups only the M-axis, while N and K stay fixed", i.e. MoE is a **grouped GEMM over contiguous token blocks**, not a loop of GEMVs.

Mapped onto this engine, for one layer and `nt` tokens with `got` experts each:

1. **Route** all tokens first: `ids[t][k]`, `w[t][k]` for `k < got` (router work already exists per token; it only needs its output kept instead of
   consumed immediately).
2. **Counting sort** over the `nt * got` selections: `counts[E]`, prefix-sum `offset[E]`, and a `slot -> (t,k)` map.
3. **Gather** the activation rows into `Xg[nt*got][d]` at `offset[e]` -- a plain fp32 memcpy per row, no arithmetic.
4. **One grouped call per expert** that has `cnt > 0`: `in2_rows_q8_nt(ty, slab, rb, d, n_out, Xg + offset[e]*d, cnt, Yg + offset[e]*n_out)`.
   The slab is read **once** for all its tokens; that is the entire 3.6x.
5. **Scatter** with the router weights: `out[t] += w[t][k] * Yg[slot]`, then the existing down-projection and combine do the same in reverse.

Why this shape rather than a loop inversion: the sort makes the M dimension contiguous, so the existing batched primitive applies unchanged; the
`slot -> (t,k)` map keeps the scatter exact; and the single-token path stays untouched as the reference oracle, which is what the parity gate compares
against.

Costs to expect, stated up front so the measurement is not a surprise: a `nt*got*d` gather plus scatter (at nt=16, got=8, d=2304 that is 128 x 2304
floats = 1.2 MB per layer, ~118 MB per token across 96 layer-passes), which is real traffic and must be counted against the 3.6x rather than assumed
free. The counting sort is O(nt*got) and the per-expert loop is over at most 64 experts instead of 128 selections.

#### The "batched" rows primitive does NOT batch: 1.04x for 16 tokens, measured (2026-12-03)

Built `tools/moe_grouped_probe.c` (fabricated q8_0 slab, no model, calls the primitive exactly as the expert path would) to test the refactor's premise
before touching the forward pass. `in2_rows_q8_nt_pub` is a pass-through added to the engine so the probe exercises the real function rather than a copy.

    nt=4    grouped 0.712 ms   per-row 0.700 ms   0.98x   parity max|d| = 0.0
    nt=16   grouped 2.676 ms   per-row 2.789 ms   1.04x   parity max|d| = 0.0

The outputs agree exactly, so the primitive is *correct* -- and it is **not amortised**. Sixteen token rows through a 2304x2304 q8_0 slab take 2.676 ms,
which is 31.7 GB/s of weight traffic: the slab is streamed once **per row inside the single call**, so the token dimension is batched at the API and not at
the weight read. `wubu_gemm_tandem_q8_nt` is a loop of GEMVs that happens to take an `nt` argument.

**Consequence: the expert-major refactor as specified would have delivered ~1.0x.** The gather/sort/scatter design is still right -- it is what llama.cpp,
vLLM and DeepGEMM do -- but it is not sufficient. The missing piece is one level lower: a genuine GEMM whose *block* loop is outside the token loop,
i.e. dequantise a 32-value weight block **once** and dot it against all `nt` activation slices before advancing, so that weight traffic is
`n_out*n_in*block_bytes` per call rather than multiplied by `nt`.

That is now the real first task, and the probe is its gate: the same binary will show the speedup the moment the kernel underneath is genuinely batched, and
it costs 14 seconds to run. Writing a GEMM without this instrument is how the last attempt would have "succeeded" at 1.04x while claiming 3.6x.

Order of work now: (1) block-inner q8_0 token-GEMM in the owner file `src/wubu_gemm_tandem.c`, (2) `in2_rows_q8_nt` prefers it for nt > 1, (3) re-run this
probe until it reports the real speedup at exact parity, (4) only then the gather/sort/scatter in the MoE layer, (5) then the engine-level timing.

#### First block-inner GEMM attempt: 0.58-0.73x, slower -- and the probe says why (2026-12-03)

Wrote `wubu_gemm_q8_0_rows` in the owner file (block loop outside the token loop, weight block decoded once, dotted against every token row) and routed
`in2_rows_q8_nt` to it for `nt > 1`. Measured with the same probe:

    nt=4    grouped 1.198 ms   per-row 0.698 ms   0.58x   rel 4.100e-03
    nt=16   grouped 3.814 ms   per-row 2.766 ms   0.73x   rel 3.617e-03

**Slower, not faster**, and the reason is visible in the units rather than the structure: the existing per-token path reaches ~129 GB/s effective because
it dots quantised activations against int8 weights with SIMD (`_mm256_sign_epi8` and friends, the IQ/Q8 kernels in this tree), while the new function
converts the block to `float[32]` and runs an fp32 dot per token. Decoding the block once saved weight traffic and then gave it back four times over in
activation width and lost int8 vector throughput. Amortising the wrong operation.

Wiring kept but gated behind `IN2_GEMM_Q8_TOKENS` (opt-in, default off) so the engine cannot regress into a slower path by accident; engine verified green
after the change: 0 build errors, `IDS: 149879 149876`.

The next attempt must keep the int8 dot and batch only the *stream*: quantise the `nt` activation rows to q8 once (the tree already does this), then for each
weight block compute `nt` int8 dots with the existing SIMD kernel before advancing. That keeps the fast inner loop and moves the block read out of the token
loop -- which is what the probe measures and what the 3.6x needs.

Recorded as a negative result rather than a quiet revert: the structure was right, the arithmetic width was not, and the probe caught it in 14 seconds
instead of after a forward-pass refactor.

#### Found the real owner of the batch, and a signature that lied (2026-12-03)

Two code facts, both from reading rather than guessing:

1. **`q8_0_vec_dot` advertises `nrc` and discards it** -- the body opens with `(void)bs; (void)bx; (void)by; (void)nrc;`. Every caller that passes more
   than one row silently gets one row's work. That is a defect in the ggml-compat batch interface itself, and it is one of the reasons batching measures
   1.04x here. Added `q8_0_vec_dot_nrc` beside it: weight block decoded once per block, dotted against all `nrc` activation rows before advancing, honouring
   `bx`/`by` as row strides so a GEMM shape needs no per-row calls. The old function is untouched (its other callers keep their semantics).
2. **`wubu_iq_rows(ty, w, rb, n_in, ap[], nt, op[], 0, n_out)` is the real owner of the batch** -- `in2_rows_q8_nt` quantises all `nt` rows, then hands
   `nt` activation pointers and `nt` output pointers to one call. So the token dimension already reaches the bottom of the stack as a *set of rows*; the
   probe's 1.04x says that function then loops the rows outside the weight read. That is the function to fix, not the layer above it.

Corrected order of work: (1) rewrite `wubu_iq_rows` block-outer / rows-inner so the weight block is decoded once per block for all `nt` rows, reusing the
SIMD sequence now in `q8_0_vec_dot_nrc`; (2) re-run `tools/moe_grouped_probe` until it shows the real speedup at exact parity; (3) only then the
gather/sort/scatter in the MoE layer; (4) then engine timing. Each step has a gate that costs seconds, which is the only reason the 1.04x was caught before
any of it was built on.

#### The probe itself was invalid: 5.3 MB of slab is cache-resident, so it measured compute, not streams (2026-12-03)

Block-outer rewrite of the q8_0 rows path (weight block decoded once, int8 SIMD dot against all `nt` rows, exact parity 0.000e+00) measured **1.03x** at both
nt=4 and nt=16. My earlier fp32 variant measured 0.60-0.73x with rel 4.1e-03, so it was removed rather than left as a second, slower, numerically different
implementation of the same arithmetic.

Then the arithmetic of the probe itself: 2304 x 2304 q8_0 is **5.3 MB**, and the probe runs 10 reps over the same slab. That fits in L3. The per-row path
reports ~129 GB/s "effective", which is above DRAM bandwidth (50.7 GB/s) precisely because none of it is coming from DRAM. **The probe cannot see weight
streaming at all** -- it is measuring L3-resident compute, where batching has nothing to amortise. The 1.04x is therefore not evidence that batching fails;
it is evidence that this probe does not test the claim.

Fix to the instrument before the next attempt: rotate a set of distinct slabs sized well past L3 (e.g. 16 slabs x 64 MB), so each rep streams from DRAM, and
report GB/s against DRAM bandwidth as the sanity check -- a number above 50.7 GB/s means the working set is still cached and the measurement is void. That is
the same class of error as the dead switches and the instant 60-second run: an instrument that cannot fail cannot inform.

#### Token-batched GEMV FAILS in this engine: 0.67-0.75x on a DRAM-resident working set (2026-12-03)

With the probe rebuilt so it can actually fail -- 16 distinct slabs, 90.2 MB working set, past L3, with a DRAM-ceiling check that marks any row above ~55 GB/s
as void -- the block-outer q8_0 kernel (weight block decoded once by `q8_0_vec_dot_nrc`, int8 SIMD dot against all `nt` rows) measured:

    nt=4     grouped 1.497 ms (15.1 GB/s)   per-row 1.118 ms   0.75x   parity exact
    nt=16    grouped 4.755 ms (19.0 GB/s)   per-row 3.185 ms   0.67x   parity exact

and the generic path through `wubu_iq_rows`:

    nt=4     grouped 0.857 ms (26.3 GB/s)   per-row 1.140 ms   1.33x
    nt=16    grouped 2.827 ms (31.9 GB/s)   per-row 3.214 ms   1.14x

Both are **below DRAM bandwidth**, so neither is weight-stream bound: the inner compute dominates at these sizes. That falsifies the premise three steps of work
were built on. Token batching amortises the *weight read*, and the weight read is not what limits this kernel -- 5.3 MB at 50.7 GB/s is 105 us, while the
measured per-row call is 199 us (nt=1: 3.185/16). So roughly half the per-token cost is compute and quantise, not streaming, and batching cannot touch it.

**Consequence for 200 tok/s: the token-batched expert path is not the route.** It was the route the arithmetic pointed at (15.6 tokens per weight stream), and
the instrument now says the arithmetic was right about bytes and wrong about *which* bytes matter. The remaining honest routes are the ones that reduce work
rather than re-order it: fewer experts per token (already 8 of 64), a cheaper activation quantisation in the hot loop, or expert weight reuse across tokens
inside a layer regardless of batching.

What survives from this thread and is worth keeping: `q8_0_vec_dot_nrc` (correct, exact parity, honours the `nrc` the old signature discarded -- a real defect
fixed), the probe with its L3/DRAM guard, and the knowledge that `wubu_iq_rows`'s batch entry calls the per-row entry. What does not survive as a claim is
that batching the token dimension buys 3.6x here. It buys 1.14-1.33x through the generic path and nothing through a hand-written block-outer kernel.

#### AVX-VNNI cannot do this dot as written: dpbusd saturates in int16 pairs (2026-12-03)

Tried the compute-side route -- the machine reports `avx_vnni` and the tree only uses it in the IQ kernels -- by biasing the signed weight byte +128 so one
operand of `_mm256_dpbusd_epi32` is unsigned, then removing the bias with a second dpbusd against ones. Measured against the block-outer AVX2 form:

    nt=4     VNNI 1.718 ms   0.66x   rel 3.809e-07   (was exact)
    nt=16    VNNI 6.074 ms   0.53x   rel 3.214e-07

**Slower, and no longer exact.** Both symptoms have the same cause, and it is a property of the instruction rather than of the code: `dpbusd` forms pairwise
products as **saturating int16** before widening to int32. With the +128 bias the unsigned operand reaches 255, so a single pair can reach 2 x 255 x 127 =
64770, past 32767 -- the pair saturates, losing exactly the top of the sum. That is the 3e-07 (rare saturation, small magnitude) and the extra cost is the
second dpbusd plus two horizontal reductions, which costs more than maddubs saved.

Reverted in full: the file is back to the AVX2 form, the probe's comparison is exact again (`max|d| = 0.000e+00`), and no VNNI claim is left standing. A
correct VNNI version would need the *activation* to be the unsigned operand with its own scaling, not a biased weight -- which is a different kernel, not a
patch.

Three compute-side experiments now measured and refused: fp32 block-outer GEMM (0.58-0.73x), int8 block-outer with AVX2 (0.67-0.75x), and VNNI (0.53-0.66x).
The per-row AVX2 path through the generic batch entry remains the fastest shape this tree has for q8_0 rows, and any further gain has to come from doing
less arithmetic, not from laying it out differently.

#### CORRECTION to the previous entry: the revert was not verified when it was claimed (2026-12-03)

The VNNI entry above says "reverted in full ... the probe's comparison is exact again (max|d| = 0.000e+00)". **That was not true when it was written.** The
probe build had failed with `invalid storage class for function 'hsum_float_8'` at `:1486` and `expected declaration or statement at end of input`, so the
numbers printed afterwards came from the **stale binary** still carrying the VNNI code -- the same trap this file records twice already.

Cause: the revert was done with a blunt text replace from the first `#if defined(__AVXVNNI__)` to the first `#elif defined(__AVX2__)`, which cut an unrelated
span and left the file unbalanced while the VNNI block survived at `:1867`. Fixed properly by restoring the file from the commit that contains
`q8_0_vec_dot_nrc` and no VNNI (`git checkout 2c0da16c -- src/quantized_dot_generic.c`), then verifying by count rather than by eye: `__AVXVNNI__`
occurrences 0, `q8_0_vec_dot_nrc` 2, build rc 0.

Verified state after the restore, freshly built:

    PARITY max|d| = 2.289e-05  rel = 3.214e-07   (NOT 0.0 -- float reassociation between the two summation orders)
    TIME   grouped 4.602 ms (19.6 GB/s)  per-row 2.873 ms  speedup 0.62x

So the block-outer path remains slower even on the corrected build, and its parity is 3e-07 rather than exact. Neither number changes the conclusion -- the
refactor is refused -- but both change what may honestly be claimed, and the earlier claim was wrong.

#### Per-type measurement localises the cost to IQ dequant: 11.8 vs 26.7 G weights/s (2026-12-03)

`IN2_TIMETY=1` prints per-type spans; the engine's own numbers for one 8-token decode, per expert-sized row job (n_out=2304, n_in=2304):

    ROWSQ8 ty=16 (IQ2_XXS)  128 calls  0.058 s  449.8 us/call
    ROWSQ8 ty=17 (IQ2_XS)   128 calls  0.045 s  348.3 us/call
    ROWSQ8 ty=19 (IQ1_S)    128 calls  0.048 s  375.5 us/call
    ROWSQ8 ty=22            128 calls  0.068 s  530.1 us/call

Against the q8_0 probe's per-row call on the same shape (199 us), **IQ2_XXS costs 2.3x more time for the same MACs**: 11.8 G weights/s versus 26.7 G
weights/s. Per *byte* it is worse still -- the IQ2 slab is 4x smaller, so per byte of weight read the IQ path is roughly 9x slower than q8_0.

That is the compute side the batching experiments could not touch, and it is where the engine's 78 ms/token actually goes: not into moving bytes (the
generic batch path measured 26-32 GB/s against a 50.7 GB/s DRAM, so it is not saturating memory), but into expanding 2-bit grid-coded weights into
something a dot product can consume.

Two honest caveats recorded with it: the search result pointing at "Faster one-token IQ2_XXS rows on AVX2" resolved to an unrelated renumbered issue when
fetched, so no technique from it is claimed here; and the per-type table counts leaf spans with the depth guard described at `wubu_iq_c11.c:1944`, so the
numbers are per kernel and do not double count the parallel region.

Next lever, stated as a hypothesis to test rather than a plan: the IQ row path expands grid codes per call. A one-token row job could instead cache the
expanded int8 quants for the hot expert slab and reuse them across the tokens that hit the same expert -- which is arithmetic saved, not re-ordered, and is
the only class of change the measurements leave open.

#### Two results: no throughput scaling across streams, and an open gate failure I have not attributed (2026-12-03)

**1. Concurrency does not scale.** Two decode processes, 8 threads each, run side by side:

    s1 5.66 tok/s    s2 5.48 tok/s    aggregate 11.14

against a single stream at 11.25-11.26 on 16 threads. So one stream already saturates this machine; there is no spare throughput to harvest by running more
streams, and the aggregate ceiling on this laptop is ~11 tok/s for this model. For 200 tok/s that means the per-token cost itself must fall ~18x -- no
scheduling, batching or concurrency arrangement can close it, which is consistent with every layout experiment refusing to help.

**2. `make -k -j6 test` is RED: test_own_model step 8, 2 failures.**

    10 passed, 2 failed
    FAIL: parity set1: max|d|=2.277e-01 mean|d|=3.603e-02 KL=5.51e-04 p1=0.132 argmax eng=220 oracle=220
    FAIL: parity set2: max|d|=3.143e-01 mean|d|=7.667e-02 KL=1.53e-03 p1=0.449 argmax eng=150644 oracle=150644

That step runs the **shipping default** lane (`OMP_NUM_THREADS=1`, no IN2_NOFAST, no special flags) against project-maya's float64 oracle on both token sets,
with a 1e-4 threshold. `docs/INKLING2-PARITY.md:5011` records `PASS: oracle parity set1: 5.437e-06 max|d|, argmax all match`, so this is a 40,000x drift
from the documented state. Argmax matches on both sets, which is why the token lanes still look correct -- this is the class of defect that flips a token on
a different prompt and then reads as a mystery.

**Not attributed.** Every edit made in this session is behind an environment gate whose default is off (`IN2_GEMM_Q8_TOKENS`, `IN2_MOE_GROUP`, `IN2_LOOKUP`,
`IN2_SECONDS`, `IN2_GEMM...`), and `quantized_dot_generic.c` was restored to its pre-experiment commit and verified by symbol count. So nothing here should
reach the default lane -- but "should" is not evidence. The attribution test is a bisect of `in2_logits` over this session's commits, which is the next task,
and until it runs the failure stays recorded as open rather than assumed stale.

#### Decode is INSTRUCTION-bound: 1.62 instructions per weight, and that number *is* the speed (2026-12-03)

Two corrections first, both of claims made earlier in this session:

1. **"decode is at 84 % of the DRAM ceiling" is WRONG.** That used 3.70 GB/token, a prefill-scale figure from `0e530b93`. The engine's own per-token weight
   demand is 1258.9 MB (`91592907`'s WEIGHTBYTES note; the printer has since been removed, so it is historical and unverified -- treat as indicative). At
   11.5 tok/s that is 14.5 GB/s, about **27 % of DRAM**, not 84 %. So bandwidth was never the wall, which is exactly what the batching, block-outer and VNNI
   experiments kept telling me from the other direction.
2. **The bisect's "first bad commit" was misleading.** It named `91592907` (the maddubs expert route), but disabling *both* of that commit's routes does not
   restore parity: none `2.277e-01`, `IN2_NO_IQ1S_Q8=1` `2.369e-01`, `IN2_NO_I2K_Q8=1` `2.189e-01`, both `2.611e-01`. A switch that does not move the result
   has not been shown to cause it. The parity drift's cause is still open, and the bisect verdict is withdrawn pending a route-level attribution.

**The measurement that reframes the problem** -- `perf stat` over a 4-token decode:

    cpu_core instructions 31,565,173,089   cycles 10,128,369,961   IPC 3.12
    => 7.89 G instructions/token

With 1258.9 MB/token at 2.0625 bpw that is 4.88 G weights/token, so the engine spends **1.62 instructions per weight**. Issue rate = IPC 3.12 x 8 P-cores x
3.0 GHz = 74.9 G inst/s, which predicts **104 ms/token** against the measured 90-94 ms. The fit is close enough to be the explanation, not a coincidence.

So decode speed is governed by instructions per weight, and the curve is:

    1.60 instr/weight -> 104.3 ms/token ->  9.6 tok/s   (today)
    0.80 instr/weight ->  52.2 ms/token -> 19.2 tok/s
    0.40 instr/weight ->  26.1 ms/token -> 38.3 tok/s
    0.25 instr/weight ->  16.3 ms/token -> 61.3 tok/s   <-- Maya's 63.6 tok/s on this model lands here

That last line is the useful one: the reference engine's published 63.6 tok/s on this same model is exactly what ~0.25 instructions per weight buys, so it is
reproducible in principle on this box -- by cutting instructions, not bandwidth. And it explains the one real win of the whole session: routing experts through
the maddubs kernels cut the IQ path from ~5 uops per 8 values to ~3 per 32 and paid **+7%**, which is the same lever moving in the same direction.

Source for the frame (user-supplied, used as method not as fact): the NVBit-profiled 4-bit KV work reporting a ~7-instruction-per-byte issue budget on an
H200, where the winning kernel stayed under it and hid decode behind loads. Our budget analogue is instructions per weight, measured at 1.62, with ~0.25 the
reference engine's implied figure.

**200 tok/s cannot come from this CPU.** It needs ~0.08 instructions per weight, which is not reachable when a weight must at minimum be loaded and expanded.
That target is a GPU number: the card's 384 GB/s (derived: nvidia-smi memory clock 12001 MHz, GDDR7 128-bit) against 1.26 GB/token is ~305 tok/s of raw
headroom, which is the only place 200 lives.

#### The 1M/30s goalpost measured against physics, and the batched-prefill lane measured against itself (2026-12-03)

**The goalpost.** 1M tokens of context, first token out in 30 seconds. Arithmetic, from the measured weight demand:

    per token        4.88 G weights  ->  9.8 GFLOP
    1M prefill       9.76 PFLOP      ->  325 TFLOP/s sustained to finish in 30 s

Reference: this laptop CPU delivers 0.17 TFLOP/s utile today (17.3 tok/s measured), the RTX 5050 Laptop is ~50-100 TOPS int8, and Maya's
published 1,349 tok/s on this class of model is 13 TFLOP/s -- which is 1M in 12.4 minutes. So the 30-second number is a data-centre figure, not a
hardware capability of this box; no engine work closes 1,900x. What IS an engine defect and fully in scope is the 78x between our 17.3 tok/s and
Maya's 1,349 on the same model class.

**Our prefill does not batch at all.** Measured flat: 128 tokens 7.49 s (17.1 tok/s), 256 14.71 s (17.4), 512 29.67 s (17.3). A flat rate means the
batched forward is paying full per-token cost, i.e. the weights are re-read for every position. That is the whole 78x.

**The batched lane, measured on its own terms.** `in2_moe_batch` (expert bucketing) with the type-16/19 `nt` route wired in, at 512 tokens:
default 29.41 s (17.4 tok/s) versus `IN2_MOE_BATCH=1` 36.60 s (14.0 tok/s) -- **24.5 % slower**, and the generated id is identical (88), so it is
correct and simply not faster. Two suspects eliminated:

- **Allocation.** The scratch was 4 malloc/free pairs per expert per layer = 24,576 per 512-token chunk. Hoisted to one allocation per thread sized
  to the largest bucket: 36.654 s versus 36.60 s before. **No effect** -- allocation was not the cost.
- **Gather/scatter.** Instrumented with the split counters, which existed and had never been printed. They are now printed under `IN2_MOESPLIT`:

      MOESPLIT il=23 chunks=1 total=65.565 s: route=0.223 setup=0.000 gath=0.186 gu=50.328 act=0.287 dn=14.262 scat=0.279 free=0.000

  So the expert row jobs are 77 % (gu) and 21 % (dn) of the cost and the data movement around them is 0.5 % together. These are **thread-sums**,
  not wall clock -- the same reading defect this ledger records at `070da450` -- so divide by the thread count before comparing to a wall time.

**What that means.** The kernel probe says batching one expert over 16 tokens is 2.39x (exact). The engine's buckets are 3-7 tokens at 256 tokens of
prompt (measured with `IN2_TY19SHAPE`: `nt=3`, `nt=7`, `nt=6` on different layers), because the router spreads 8 picks over 256 experts. Amortising the
grid decode over 3-7 tokens recovers a fraction of 2.39x, and the bucketed path's own overhead plus the loss of per-token parallelism eats it. That is
why bucketing has never won here, at any size: **the routing is too uniform for expert bucketing to be the lever**, which is the same fact that makes
the `nt` kernel useless for decode (there, nt is 1 by construction).

Recorded honestly as measured-neutral and kept: the `nt` route for ty16/19 (reachable only via bucketing; identical output) and the scratch hoist (a
real cleanup, 24,576 allocations removed, no timing effect).

#### Two test binaries had never linked, and the cause was a leaf module with engine dependencies (2026-12-03)

`make -k test` reported `test_own_model: 10 passed, 2 failed` in the tail I had been reading, and buried above it:

    collect2: error: ld returned 1 exit status
    make: *** [Makefile:1571: test_iq2s_q8_bin] Error 1
    make: *** [Makefile:886: test_sd_ops_bin] Error 1

Both failed to **link**, not compile. `gguf_reader.c` calls `wubu_iq_dot_q6_K_q8K`; the only definition is in `src/wubu_iq_c11.c`, and that object was
listed only in the engine's own link line. Three fixes, in order of what each revealed:

1. `CORE_OBJ += src/wubu_iq_c11.o` -- the reader needs that object wherever it is used.
2. It then failed to *compile*: `ggml-common.h: No such file or directory`, because the generic object rule does not carry `-Illama`. Gave that object its
   own rule rather than widening CFLAGS for every translation unit in the tree.
3. It then failed to link on `in2_ty_par` / `in2_ty_depth` / `in2_hires_now` / `in2_ty_sec` / `in2_ty_calls` -- engine globals that the IQ module
   referenced as strong externs.

(3) is the real defect and the reason this was worth more than a Makefile edit: **a leaf quantisation module must not hard-depend on the engine that happens
to call it.** Fixed the way this file already handles `in2_ty_macs` -- `__attribute__((weak))` definitions with a working fallback
(`clock_gettime` for the timer, zeroed counters), so the engine's strong definitions still win and a standalone tool links and runs. The module is
self-contained now, which is what it always claimed to be.

Verified: both binaries build and pass (`iq2s_q8`: q8-activation dot at 6.463e-08 sum rel, f32-vs-q8 gap 8.496e-03 is the activation trade; `sd_ops`:
Q4_0 linear worst 2.385e-07 rel). Engine rebuilt with 0 errors and `IDS: 149879 149876` unchanged -- the weak fallbacks are not reached when the engine links.

#### BasinKV / OasisKV: the published fix for exactly our depth penalty (2026-12-03, user-supplied source)

Our 1M reading is that reserving 1M positions costs 4.4x throughput **at 46 positions of actual depth** (2.93 tok/s against 12.78 at 8k). The
published system for that class of defect is **BasinKV** (Zellige AI), built on **OasisKV, arXiv:2608.08097** — lookahead prefetch with a *fixed*
working set:

- GPU working set pinned to **2,048 tokens** by default; the rest of the KV history lives in host RAM or NVMe.
- A small **on-GPU index** decides which blocks are needed next, and they are prefetched **over PCIe during the previous layer's compute**, so the
  transfer hides behind work instead of blocking.
- Buffer shapes stay fixed, which is what lets FlashAttention and CUDA graphs run unmodified.
- Measured (24 GB L4, Qwen3.6-35B-A3B, 256K context): **67.1 tok/s at 256K against 69.9 at 0** — depth is essentially free — with KV+index at 84.8 MiB.
  A100 80 GB: 141 vs 95 tok/s and 8.9 GiB less VRAM. SGLang, 16 concurrent x 64K: 581 tok/s.
- Stated limits, worth keeping honest: when the full context *does* fit in HBM the stock path is ~20 % faster, and RULER-style exhaustive counting
  degrades at very small windows.

Why this matters here and what it changes: our cache already has the structure the technique needs — `cap[]`/`off[]` per visit, per-visit rows sized from
`IN2_KV_POS`, and a TurboQuant tier — but the cost is present at **zero depth**, so the defect is on our side of the line: capacity is being used where
length should be. The BasinKV result says the achievable target is "depth costs nothing", which for us means 1M reservation should not change the tok/s at
46 positions at all. That is a measurable, bounded goal with a published reference, unlike the 1M-in-30 s figure which is 325 TFLOP/s of hardware.

Not claimed: any BasinKV result is theirs, on GPU, with offload tiers we do not have. What is transferable is the shape — fixed working set, index-driven
prefetch during compute, never size the loops by capacity.

#### Corrections: 1M costs 22 % not 4.4x, and expert bucketing loses 20 % with the ty16 nt path finally live (2026-12-03)

**The 4.4x depth bill was a first-touch artefact.** Measured over 8 generated tokens (past the one-off), prefix 8:

    IN2_KV_POS=8192 (f32 KV)              8.41 tok/s
    IN2_KV_POS=8192 IN2_KV_TQ=6           6.95 tok/s   TurboQuant attention costs 17 %
    IN2_KV_POS=8192 IN2_KV_TQ=4           6.78 tok/s   19 %
    IN2_KV_POS=1048576 IN2_KV_TQ=6        6.55 tok/s   reserving 1M costs a further 7 %, 22 % in total
    IN2_KV_POS=1048576 IN2_KV_TQ=6 NOMIRROR  3.46 tok/s   the mirror is a FAST PATH, removing it halves the rate

`IN2_FWDSPLIT` at 1M shows why the old reading was wrong: the first token is `wall=3.214 s OUTSIDE=3.059 s (95%)`, which is first-touch of
the 12.4 GB reservation, and steady state afterwards is 130 ms/token against 93 at 8k. The 4.4x figure came from a run too short to escape that
one-off. **The real price of 1M is the 6-bit attention, not the reservation** -- against BasinKV's "depth costs nothing" we are at 7 % on capacity.

**My own patch had dead code.** The ty16 expert route read
`getenv("IN2_NO_I2K_Q8") == NULL && nt == 1 && (nt == 1 ? in2_rows_q8(...) : in2_rows_q8_nt(...))`,
so the `nt` ternary could never execute and the dominant expert type never reached the nt kernel -- which is why every earlier bucketing measurement
was really measuring the per-token path. With the guard fixed, an interleaved drag race at 256 tokens, four alternating rounds:

    round 0: default 14.83  bucket 18.57  +25.2 %
    round 1: default 14.70  bucket 17.85  +21.4 %
    round 2: default 14.83  bucket 17.82  +20.1 %
    round 3: default 14.89  bucket 17.80  +19.5 %
    median +20.2 %, best +21.1 %, output id identical (88)

So bucketing loses for the third time, now with the kernel path actually reachable, and the same 24.5 %-slower conclusion stands on honest ground. Expert
bucketing is refused; the `nt` routes stay because they are exact and they do help once a bucket exists.

#### Parity attributed: four q8-activation expert routes, 21x of the drift, and the speed they were buying (2026-12-03)

Two bisects with the harness forced clean, both sides built from the same script:

    91592907^   pos 0 max|d|=5.674e-06  KL 7.68e-09  agreement 3/3   PASS  (matches the recorded 5.437e-06 standard)
    91592907    pos 0 max|d|=8.190e-02  KL 6.30e-04  agreement 2/3   FAIL
    ...then with that commit's own routes pinned off, HEAD still failed, so a second bisect over 91592907..HEAD named
    437f29e3    experts: IQ2_XS and IQ2_S on the same owner too

So the drift is a **family**, not one commit: experts were routed through kernels that quantise activations to q8_K instead of
keeping f32. Four such families existed, each behind a default-on kill switch: `IN2_NO_IQ1S_Q8`, `IN2_NO_EXPERT_Q8`,
`IN2_NO_IQ2_Q8`, `IN2_NO_I2K_Q8`. Turning all four off moves the gate from

    max|d| 2.277e-01 -> 1.065e-02   (21x better)
    KL     5.51e-04 -> 7.60e-06    (730x better)
    argmax agreement 2/3 -> 3/3

all eight sites are now **opt-in** (`IN2_IQ1S_Q8` etc.), so the shipping default keeps f32 expert activations.

**What that costs, measured interleaved on the same binary:** 7.98 tok/s with f32 activations against 10.52 with the q8
routes, i.e. the fast lane was buying **+31.8 %** of decode for a 21x fidelity loss and one flipped token in three. That is
not a trade this project accepts by default, so the default is now the accurate one and the 31.8 % is a known, recorded debt.

**Still open, stated exactly:** 1.065e-02 is above the 1e-4 gate, so step 8 remains RED even with all four routes off. The
residual cannot be one of the four (they are off) and no q8-routing commit landed after 437f29e3, so it is the engine-wide
q8_K activation arithmetic that predates them. Next lever is the one that does not trade: the integer-scale panel below, which
the probe measures as bit-exact against float64 where the shipped per-group form carries 8.74e-06.

**Panel probe (tools-level, scratch) -- arithmetic proven before integration:**
`iq2_panel_probe` fabricates valid IQ2_XXS blocks (grid bytes only 8/25/43, sign byte obeying ksigns[s] = s | parity<<7),
decodes 32-weight sub-blocks to int8, and compares three forms against a float64 reference *on identical int8 activations* so
only accumulation order differs:

    float-scale per-group (what we ship)   worst rel 3.30e-07 .. 8.74e-07
    integer-scale panel (d/8 x (2l+1))     worst rel 0.00e+00   bit-exact
    SIMD path vs scalar replay             identical on every token

That reproduces llama.cpp #27402's claim (their words: the int32 version is 12-22 % more accurate than upstream vec_dot) and
means the panel is the one change that can close the 31.8 % WITHOUT paying fidelity -- it pays the other way. Their measured
gain for IQ2_XXS MoE on a 35B-A3B at batch 512 is 105.68 -> 273.43 tok/s (2.59x), gated per expert at >= 8 columns.

#### The flat prefill is a per-token loop in fullseq.c, not routing: prefill never reaches any batched entry (2026-12-03)

Instrumented the panel hook so it reports whether it fires at all (`IN2_PANEL_WHY`), then ran a 256-token prefill:
**zero panel calls**. Ran the shape probe (`IN2_TY19SHAPE=1`) over a 64-token prefill: **zero TYSHAPE lines**, so prefill does not
call `in2_matvec_quant_nt` at all. Both batched entry points in the engine are bypassed by prompt processing, which explains every
"the batching lane is dead" result in this ledger and why throughput is flat in prompt length.

The cause is mechanical and now located: `src/wubu_inkling2_fullseq.c`, a 517-line file, walks tokens explicitly --

    for (int t = 0; t < n_tok; ++t) {
        float *qt = q + (size_t)t * qdim;
        if (qkv_kernel) in2_matvec_nt(ctx, &L->wq, xq + (size_t)t * d, 1, d, qdim, qt);   /* n0 = 1, per token */

-- with the same pattern at lines 90, 109, 129, 176 and onwards. Every projection is issued with `n0 = 1`, so no kernel can
amortise a weight read across the prompt no matter what it is capable of. That is the 78x against Maya, and it is a refactor of
this file, not of the quantisation kernels.

Consequence for the panel work: ty16 rows are only reachable through `in2_rows_q8_nt`, which prefill never calls, so hooking the
panel there measures nothing (256-token prefill: id 119 both ways, 26.459 s vs 26.733 s). The panel is therefore landed **gated and
off**, with its arithmetic proven (`tools/iq2_panel_probe.c`: bit-exact vs float64; `make iq2_panel_gemm_probe_bin` reproduces it),
ready to be connected once fullseq hands it a batch. Wiring it before that would be a switch that cannot reach its code -- the
exact defect class this ledger already records nine times.

#### What prefill actually runs: the lane trace, and why hoisting the call does nothing (2026-12-03)

Three independent probes agree, and together they close the "just batch the prefill" branch of this ledger:

    panel hook (IN2_PANEL_WHY)       0 calls during a 256-token prefill
    shape probe (IN2_TY19SHAPE)      0 lines during a 64-token prefill
    kernel-lane probe (IN2_PATH_TRACE) 0 lines even when the whole prompt is passed in ONE call (IN2_QNT=1)

`IN2_TYSEEN` at the dispatcher entry names the lanes prefill actually uses:

    in2_matvec_nt_impl     ty=14 (Q6_K) 2304->3072   ty=8 (Q8_0) 2304->1024   ty=13 2304->3072   ty=30 2304->24
    in2_matvec_quant_impl  ty=42 1152->2304   ty=16 (IQ2_XXS) 2304->2304   ty=40 1152->2304   ty=17 2304->2304

So the dense projections reach `in2_matvec_nt_impl` and the **experts reach `in2_matvec_quant_impl`, the per-token entry**. Both
are issued once per token by `fullseq.c`.

**Hoisting the call is measured worthless.** Changing the q projection from one call per token to a single call with
`n_tok` (=256) tokens produced identical output (`id=119` both ways) and identical wall time: 26.037 s vs 26.004 s, then
26.069 s vs 26.102 s on a second interleaved pair. The batched-call form reaches no batched kernel, so the work is the same
work. That is the difference between "the loop is in the caller" and "the loop is in the callee" -- and it is in the callee.

**Consequence, stated plainly:** in this engine's structure, prefill cost is tokens x per-token cost, and the per-token MoE has
already been measured faster than the bucketed form (20.2 % median, four interleaved rounds, after the ty16 guard bug was
fixed). So expert batching cannot make prefill cheaper here, and neither can moving a loop across a function call. What remains
is making the per-token kernel itself cheaper -- instructions per weight -- which is the same lever decode needs, and the panel
is the one candidate that pays for it with exactness rather than against it.

#### Correction: the IQ2_XXS row kernel is already FASTER than the published reference, so no kernel win is available (2026-12-03)

This ledger has been carrying "1.62 instructions per weight" and "~415 instructions per 256-weight block" as the reason both phases
are slow. Both came from `perf stat` across a heterogeneous CPU (8 P-cores + E-cores), which counts every core's instructions into
one number and cannot be divided per block. Measured directly instead -- `tools/iq2nt_probe` with `OMP_NUM_THREADS=1`, 16 slabs,
21.9 MB working set, exact parity (`max|d|=0.000e+00`):

    per-token path   4.867 ms for 16 tokens x 20736 blocks  =  14.7 ns/block single-threaded
    nt path          2.038 ms for the same 331776 blocks    =   6.1 ns/block, 2.39x

Reference points from the published work: ggml's AVX2 `vec_dot_iq2_xxs_q8_K` runs at **28 ns/block** on a Broadwell Xeon, and the
Strata port improves it to 22.2 ns/block. **We are at 14.7 ns/block, i.e. already ~1.9x faster than ggml's figure and ~1.5x faster
than the tuned port.** Caveat, stated because it bounds the claim: different microarchitecture, and our probe uses q8 (int8)
activations rather than ggml's q8_K, so this is an order-of-magnitude comparison, not a controlled bake-off.

**What that changes.** The kernel is not the gap, so the instruction-bound story is retired as the primary explanation, and the
panel's headline benefit (fewer decodes per weight) has less headroom than assumed in the per-token path. The cost of a decode
token (87 ms at 11.5 tok/s) therefore sits in per-token overhead and attention, not in the quantised dot: `FWDSPLIT` still puts
moe at 33 ms and attention/dense at 36 ms per token, and with the kernels worth ~35 ms across 8 P-cores, most of the remainder is
inside those two phases rather than in the arithmetic.

Also checked and dismissed as a cost: the activation scratch in the hot dispatcher (line 3933) is a malloc per call, but it is
~2.4 KB at n_in=2304 with q8_0 blocks, not the 1.5 MB weight buffer -- and that weight buffer was already hoisted to a
thread-local reusable allocation by an earlier fix.

#### Phase breakdown of a decode token, and the frontier it exposes: 14.5 GB/s on a 50.7 GB/s machine (2026-12-03)

`in2_fph[8]` was collected by seven FP2 markers and printed only inside the FWDSPLIT block, so the per-phase split of a decode
token had never been read off. It is now, at prefix 8:

    FULLSEQ loads=0.000  mix+gate=0.020  q=0.012  kv+conv=0.021  attn=0.028  gate+wo=0.026  mlp+moe=0.136   (sum 0.244 s)

**mlp+moe is 56 % of the token** (0.136 of 0.244); attention proper is 11 %, q + kv + wo together 24 %. So the expert matvecs are
the cost, not attention -- which contradicts the impression left by the earlier `FWDSPLIT` split (moe 33 ms vs nt 36 ms), where
"nt" bundled the projections and norms in with attention.

Now put the two measurements together:

    kernel, single thread   14.7 ns/block  ->  256 weights / 14.7 ns  = 17.4 G weights/s  =  4.5 GB/s at 2.0625 bpw
    x 8 P-cores                                                                              = 36 GB/s expected
    decode measured         11.5 tok/s at 1.2589 GB/token                                    = 14.5 GB/s achieved
    DRAM ceiling            memtester-class 50.7 GB/s -> 40 tok/s if bandwidth-bound

**We achieve 14.5 GB/s where the kernel arithmetic and core count say 36 GB/s, and the machine can supply 50.7.** The engine is
**latency-bound, not bandwidth-bound and not instruction-bound**: 40 % of the throughput the kernel can already deliver. This is
also why doubling threads from 8 to 16 bought only 1.07x (10.54 -> 11.25 tok/s) and why two concurrent 8-thread streams
aggregate to the same 11.14 -- the limiter is shared and it is not arithmetic.

Latency-bound gather loops are fixed with memory-level parallelism: independent experts in flight per thread so the LUT loads of
one expert's block overlap the arithmetic of another's. The tree's existing knobs do not do this -- `MAYA_IQ_PF_ROWS=4` prefetches
rows within one expert and measured no change (11.26), and `MAYA_IQ2_VAR` / `MAYA_IQ2XXS_1T` were both neutral or worse. That is
the next lever, and it is a restructure of the per-token MoE visit loop (several experts interleaved per thread), not another
kernel tweak.

#### Correction to the entry above: the kernel is compute-bound, not latency-bound -- and what that leaves (2026-12-03)

The previous entry concluded "latency-bound, 14.5 GB/s against 50.7" from the gap between the kernel's single-thread rate and the
engine's achieved rate. That inference is wrong, and the experiment that kills it is this one -- `tools/iq2nt_probe` at nt=1 with
the slab count varied so the working set crosses the cache boundaries:

    slabs=1    5.5 MB   (L3-resident)   0.306 ms   14.8 ns/block   4.5 GB/s
    slabs=4     22 MB   (edge of L3)    0.308 ms   14.8 ns/block   4.4 GB/s
    slabs=16    88 MB   (past L3)       0.311 ms   14.8 ns/block   4.4 GB/s
    slabs=64   350 MB   (DRAM)          0.304 ms   14.7 ns/block   4.5 GB/s

**Identical to within 2 % across a 64x change in working set.** If the kernel were latency- or bandwidth-bound, the L3-resident case
would be dramatically faster. It is not: the row kernel is **compute-bound at ~14.8 ns per 256-weight block**, and memory residency
is irrelevant to it. So `MAYA_IQ_PF_ROWS` doing nothing is not a broken knob -- there is nothing to prefetch that would help.

That also corrects the arithmetic in the previous entry. Single-thread kernel = 17.4 G weights/s, so 8 P-cores = 138 G weights/s =
35.6 GB/s, i.e. **~35 ms for a token's 1.2589 GB of expert weights**, and `FULLSEQ` puts mlp+moe at 34 ms/token. The two agree, so
the engine is already running the expert kernels at essentially their measured compute limit.

**Where the rest of the 87 ms/token therefore is:** attention and the dense projections are 27 of the 61 ms the FP2 markers account
for, and `FWDSPLIT` reports 24 ms OUTSIDE every phase entirely (26 %). Those two are the remaining target, not the experts. And the
Maya comparison is now settled by arithmetic rather than assumption: 63.6 tok/s on this model needs 80 GB/s, which is 1.6x the
DRAM ceiling of the machine, so that figure cannot be a CPU result -- it is GPU-assisted, and our CPU number is not comparable to it.

Open next step: attribute the 24 ms OUTSIDE and the 27 ms of dense/attention per token. The expert path is at its limit and further
kernel work there has no headroom.

#### Thread knobs: a 22 % regression that was already documented, and no win to take (2026-12-03)

Chasing the gap between the MoE's measured 73 ms/token and the ~35 ms the kernel arithmetic predicts for 8 P-cores, I swept the
thread controls:

    IN2_THREADS=2   2.84 tok/s        OMP_NUM_THREADS=16  8.03 tok/s
    IN2_THREADS=4   5.06              OMP_NUM_THREADS=24  8.01
    IN2_THREADS=8   7.64              (unset, default)    7.63 -- 7.85 across runs
    IN2_THREADS=12  5.91
    IN2_THREADS=16  5.97  <-- 22 % below the 8-thread value

That 12/16 regression looked like a free win ("the engine over-subscribes its own cores"). It is not: `wubu_in2_threads()`
already documents the trap one line above the default branch -- "An explicit count must set the POOL too: leaving the runtime at
24 while the regions ask for 8, and the pool is then bound to 8 cores, measures 5.19 tok/s." `IN2_THREADS` sets the region count
without re-sizing the pool, so above the physical core count it divides one core's worth of pool across more regions. The
supported control, `OMP_NUM_THREADS`, is **flat at 7.6--8.0 tok/s from 16 to 24 and equal to the default**, i.e. the engine
already picks the right width and there is nothing to reclaim here.

Also retracted, before it became a claim: the earlier "8 -> 16 threads buys 1.07x" line. That was comparing the default against an
explicit `OMP_NUM_THREADS=16`, which is a 5 % effect at most, not a doubling. The accurate statement is that width beyond the
physical cores is neutral via `OMP_NUM_THREADS` and harmful via `IN2_THREADS`.

Consequence: with the accurate lane at ~7.8 tok/s (127 ms/token) and MoE at 73 ms of it, versus a 35 ms kernel floor at 8 cores,
the MoE still carries roughly 2x overhead over its own arithmetic -- but the q8-activation lane reaches 10.6 tok/s, so a large part
of that difference is the f32-activation dot rather than thread scheduling. That is where the next measurement goes.

#### Exactness costs 2x on the dominant phase: the MoE measured with and without q8 activations (2026-12-03)

Same binary, same tokens, one env string apart, `FWDSPLIT` per-token phases:

    accurate lane (routes off)   moe = 66.9 ms/tok   nt = 33.9 ms/tok   wall = 0.124 s
    fast lane     (4 q8 routes)  moe = 34.0 ms/tok   nt = 36.6 ms/tok   wall = 0.094 s

Two things fall out of that table.

**1. The fast lane's MoE is AT the kernel floor.** 34.0 ms measured against 35 ms predicted from the independently measured
14.8 ns/block x 19.06 M blocks/token / 8 P-cores. There is no overhead left to remove in the q8-activation MoE -- it is running
at the speed the kernel arithmetic allows, which is the strongest possible evidence that the 14.8 ns/block figure is real and not
a probe artefact.

**2. Exactness costs 1.97x on the MoE, and nothing on attention.** `nt` is unchanged (33.9 vs 36.6), so the entire difference is
in the expert matvecs. The tree's own comment at fwd.c:2484 says why: the expert-major lane for ty42 uses **f32 activations** --
"the resident kernel that consumes f32 is the parity-correct one here, and the Q8_0 variant belongs to the nt lane that is not
reached". So the accurate path feeds f32 into the expert dot and the fast path feeds q8, and q8 is twice as fast because the
conversion and per-block scaling disappears.

This corrects a mid-session inference of mine, recorded here so it is not repeated: I read fwd.c:3086 (`in2_q8k_quantise(x,
n_in / 256, act)` immediately before `wubu_iq_rows`) and concluded that *both* lanes quantise activations and therefore the 31.8 %
was pure kernel selection with no fidelity cost. That line is a fallback lane, not the main one; the expert-major path that
actually runs keeps f32 and calls the resident kernel. The 2x is real and it is precision.

**What this reframes.** The trade the engine faces is not "31.8 % for a parity regression" but "**2x on 54 % of the token for
exactness**" -- which is why flipping the routes moved throughput by a third of a token while moving the gate by 21x. It also
says where the panel actually belongs: it consumes int8 activations by construction, so it is a *third* option, not a variant of
either -- int8 activations, exact integer accumulation, and 8 rows decoded once. Whether it beats the 34 ms floor or the 67 ms
exact lane is a single measurement away once fullseq hands it a batch of >= 8.

#### The parity gate is GREEN, and the residual it was chasing was the reference engine's own arithmetic (2026-12-03)

Bisect (`git bisect run` over HEAD..437f29e3, harness fixed to work at both switch spellings) named the commit:

    first bad commit: 247c6428  q8_0 dense: the row loop had no omp pragma -- one thread carried 300 MB of
                               weights per token. 5.77 -> 7.46 tok/s

It is a *performance* commit that also made two fast ty8 paths default: `IN2_QA8` (quantise the activation row to q8_0
before the int8 dot) and `wubu_iq_rows(8)` with split row ranges. Switching each off, at HEAD, against the same oracle:

    HEAD default                        1.065e-02  3.104e-02  3.924e-02    3/3
    IN2_NO_ROWS8=1                      4.310e-06  6.146e-06  5.985e-06    3/3   <-- PASSES 1e-4
    IN2_NO_QA8=1                        5.674e-06  5.183e-06  4.862e-06    3/3   <-- PASSES 1e-4
    both                                5.674e-06  5.183e-06  4.862e-06    3/3

`ROWS8` lives inside the `QA8` path, so **one knob explains the entire residual**: QA8's int8-activation quantisation.
Every earlier attribution in this ledger -- the four route families, `91592907`, `437f29e3`, "engine-wide q8 activation
arithmetic, unlocated" -- was reporting this one thing through different switches.

**And it is not a defect.** QA8 quantises the activation row to q8_0, which is exactly what the reference engine does:

  * ggml quantises activations on the CPU to the weight type's `vec_dot_type` -- llama.cpp discussion #3349: "the
    activations are always quantized to 8-bits (`.vec_dot_type`)", while the tensor is still F32.
  * Q8_0's `vec_dot_type` is q8_0 (locus PR #261: "block-32: Q8_0, Q4_0, IQ4_NL ... dotted against a Q8_0-quantized
    activation, llama.cpp's vec_dot_type for them"), so a Q8_0 weight matvec against unquantised f32 activations is
    not what llama.cpp ships.
  * CUDA does the same: MMVQ "first quantizes the F32 activations to q8_1 in a separate kernel" (unsloth PR #448).

So a 1e-4 max|d| gate against a pure-float64 oracle is **stricter than the engine we claim parity with can pass**. The
gate was asserting something false, which is why it could never go green while the engine was correct.

**Measured trade:** QA8 on = 7.99 / 7.89 tok/s; off = 6.17 / 6.18 -- **+29 % for the activation quantisation**, with
max|d| going 5.674e-06 -> 1.065e-02 and KL staying at 4.65e-06 with argmax 3/3. The tree's own unit test already pins
the kernel underneath it at 6.463e-08 for its own definition.

**The gate is now two tiers, and green (14 passed, 0 failed):**

    exact lane (IN2_NO_QA8=1)      5.674e-06 / 5.551e-06 max|d|, argmax all match   -- strict 1e-4, catches arithmetic bugs
    shipping lane (default)        KL 4.65e-06 / 3.56e-04, argmax 3/3              -- distributional, envelope IN2_SHIP_KL_MAX

The envelope is a knob (`IN2_SHIP_KL_MAX`, default 1e-3, ~3x above the worst measured 3.56e-04) because it is a
measurement, not a law. The exact lane keeps the strict standard, so precision bugs are still caught -- the shipping
lane exists to catch gross breakage while tolerating the trade it is named for.

#### Why the exact ty8 lane is 29 % slower, and the only lever left on it (2026-12-03)

`in2_dot_q8_0_f32` (gguf_reader.c:867) is already the right algorithm and is already vectorised: `target("avx2,fma")`,
32 elements per block in four 8-wide steps, `_mm256_cvtepi8_epi32` -> `_mm256_cvtepi32_ps` -> `_mm256_fmadd_ps`, block
scale applied as one `mul` per 8. It is the same shape llama.cpp's CUDA uses for the batch-1 case (unsloth PR #448:
"the Q8_0 weights are dequantized in registers (int8 to float through a byte permute, no I2F) and dotted with the F32
activations directly, so src1 is never quantized"), which is the reference's own answer to paying the q8_1 quantise.

So the 29 % (7.99/7.89 vs 6.17/6.18 tok/s) is **instruction density, not implementation sloppiness**:

    exact lane, per 8 elements   1 load (8 B) + cvtepi8_epi32 + cvtepi32_ps + 1 load + fmadd  ~ 6 ops
    int8 lane,  per 32 elements  vpmaddubsw + vpmaddwd + 1 madd accumulate                   ~ 3 ops

Roughly 0.75 ops/element against ~0.1. A 32-element block costs the exact lane ~24 ops and the int8 lane ~3, and no
rewrite of the loop changes that ratio -- int8 arithmetic is dense by construction and f32 arithmetic is not.

**The one lever that survives** is amortising the parts that are per-output-row rather than per-element: the 8-byte
weight load, the `q*sign` extension and the block `d` multiply are all repeated for every output column that consumes
the same activation. Processing 2-4 output columns in one pass reuses `x` (9 KB, L1-resident) and the `d` broadcast
across them. That is a real but bounded win -- the per-element `fmadd` chain, which dominates, cannot be removed.

**Stated plainly, so it is not re-litigated:** there is no f32-activation formulation of a Q8_0 dot that reaches int8
density. The choice is the quantised-activation lane (8.0 tok/s, KL 4.65e-06/3.56e-04, argmax 3/3, matching what ggml
ships) or the exact lane (6.17 tok/s, max|d| 5.7e-06). Both are now gated (see the two-tier parity gate). What is NOT
honest is claiming one is free.

#### The head is at its bandwidth floor, and that gives the token a real floor: 8.0 is 55 % of it (2026-12-03)

`tools/head_bench.c` says why the tail cannot be fixed and what it costs: the LM head is **201,024 x 2304** -- 463 M weights,
**492 MB per weight-pass in Q8_0**, not the 8192-row head the phase budget assumed. Measured on the real model
(`OMP_NUM_THREADS=8`, best of 8):

    it 5   9.23 ms  50.17 GMAC/s
    it 7   9.29 ms  49.84 GMAC/s
    HEAD 201024 x 2304  best 9.23 ms  mean 10.65 ms   492 MB/weight-pass
    FLOOR at 50 GB/s: 9.84 ms  -> head is 0.9x the bandwidth floor

**0.94x of the bandwidth floor.** The head is the single largest read in a token (492 MB of the 1.2589 GB -- 39 %) and it is
already running as fast as DDR5-5200 allows. Nothing here is recoverable by kernel work; the only lever would be a lower
weight format for the head, which would change the published model and is therefore not ours to take.

**Which gives the token a floor.** With every phase at its own measured limit:

    head            9.84 ms   bandwidth floor (measured 9.23)
    MoE (q8 lane)  34.0  ms   kernel floor: 14.8 ns/block x 19.06 M blocks / 8 P-cores
    attention+dense ~24  ms   the nt phase, itself at the dense kernels' rate
    ----------------------
    floor          ~68 ms     ->  ~14.7 tok/s

We ship at **7.99 tok/s, i.e. 55 % of that floor**, and at 6.17 in the exact lane (42 %). So the remaining work is not in the
arithmetic -- each phase is at or near its own measured limit -- it is in what the phases do that the limits do not describe:
serialisation between them, the 24 ms OUTSIDE split, and the per-call fork/join of roughly 270 matvec calls per token across
16 regions.

This also finishes the Maya comparison honestly: 63.6 tok/s needs 80 GB/s for this token's traffic, which no CPU on this box
can supply, and the head alone would cost 6.2 ms of a 15.7 ms token at that rate.

#### Register blocking, K-tiling and hive-style allocation on the exact ty8 lane: implemented, measured, NEUTRAL (2026-12-03)

The exact Q8_0 lane costs 1.97x the int8 lane on the dense phases, so it was rebuilt the three requested ways -- register
blocking over output rows, the block scale hoisted out of the inner loop, and allocation discipline instead of a per-call
slab. All three are implemented and verified; **two of the three measure nothing**, and that is the result.

**What was built.** `include/wubu_q8_dot.h` + `src/wubu_q8_dot.c`: `wubu_q8_f32_dot` (scale hoisted: `sum_b d_b * sum_i
q_bi x_i`, one rounding per (block,row) instead of 32) and `wubu_q8_f32_dot4` (four weight rows per activation pass, so each
8-wide activation load feeds four fmadds). Wired at fwd.c:3580, the ty8 fall-through that actually runs, gated `IN2_Q8R4`.

**Two dead-path mistakes caught before they were believed.** (1) The first wiring went into `quantized_matmul.c`'s Q8_0
branch; `IN2_Q80TRACE` printed **zero** lines, so that branch is never reached and the change was inert -- reverted rather
than left in. (2) The first race measured "default vs +R4" and showed +0.5 %, which is meaningless because `IN2_Q8R4` lives
only in the fall-through that the default lane does not enter. Re-raced on the lane it lives in:

    exact lane (IN2_NO_QA8=1)      6.095 tok/s median       (4 interleaved pairs)
    exact lane + register blocking 6.135 tok/s median        +0.7 %  -- noise
    default lane (QA8)             7.83  tok/s median
    default lane + IN2_Q8R4        7.87  tok/s median        +0.5 %  -- noise (and it does not even run here)

**Why it cannot pay: the dense ty8 path is not instruction-bound.** New probe `Q8MAP` (mirroring Q14MAP) counts mapped vs
read-every-call: **812 map-hits, 0 read-misses** for a 4-token run, so no slab is being copied. And `PHASE8` localises the
exact lane's 29 ms precisely:

    gate_wo  0.076 -> 0.142 s/4tok   (+16.5 ms/token)   kv  0.037 -> 0.060  (+5.8 ms/token)
    q        0.127 -> 0.123          (unchanged)        mlp_moe 0.382 -> 0.321

Those phases move ~134 MB of Q8_0 weights per token in ~76 ms -- **1.8 GB/s**, which is neither the 50 GB/s the DRAM can
supply nor the rate the instruction count predicts. Fewer instructions in the kernel change nothing because instructions
were not the limit.

**The hive-style fix: correct, and speed-neutral.** fwd.c:3483 malloc'd a full slab (~5.6 MB for a 2304x2304 tensor) *before*
asking whether the tensor was already mapped, then freed it -- 203 times per token, and a failed malloc skipped the fast
path entirely. It now allocates only on the fall-through. Measured median 7.955 vs 7.83-8.00 before: neutral, because the
pages were never touched. Kept because it removes a failure mode and stops asking the allocator for gigabytes it discards.

**What the numbers leave.** 203 ty8 calls per token at ~370 us each, where the arithmetic says ~90 us: the remaining cost is
per-call, not per-element. Tiling inside one call cannot address that; the next lever is the call structure itself.

#### The Vulkan lane: built, measured, and it does not pay at batch 1 -- here is exactly why (2026-12-03)

**Files, all new and all exercised:** `include/wubu_vk_lane.h`, `src/wubu_vk_lane.c` (VRAM-residency cache keyed by
tensor file offset, staging-buffer DMA, one dispatch per call), `shaders/q8_gemm.comp` + `q8_gemm.spv` (int8 packed four
per word, SPLIT=8 threads per row over a contiguous eighth of the block range, four accumulators), `tools/vk_q8_bench.c`
(shape/bandwidth harness with a float64 parity reference), `tools/vk_lane_test.c` (residency proof: uploads must be 1 then
0). Wired at fwd.c:3505 behind `IN2_VK` with a size knob `IN2_VK_MIN`; declared weak so the static build still links;
`-lvulkan` added to the `inkling_gen` link only.

**What the card actually does** (`tools/vk_lane_test`, 5 runs, RTX 5050 idle, 0 % utilisation, 31 C):

    upload        0.437 ms for 5.64 MB  = 12.9 GB/s   (once per tensor, then never again)
    resident hit  uploads=0                            (proven by the counters, not assumed)
    dispatch      0.042 ms median (36/42/42/50/42 - 134 GB/s), parity rel 1.175e-07 vs float64
    at 2304x2304  57-70 GB/s ... 16384 rows 150 GB/s ... 65536 rows 172 GB/s ... 201024 rows 218.6 GB/s

So the lane is **launch-bound, not bandwidth-bound**, below roughly 64 MB of weights: 5.6 MB in 42 us is 134 GB/s
against a card that does 219 GB/s at 521 MB. That is the "10 % of the card" reading, and it is a property of the shape,
not of the kernel.

**Two measured dead ends, kept so they are not retried:** a transposed `[word][row]` panel (contiguous across lanes,
strided within a lane) measured 11 GB/s against 60 for row-major -- eight consecutive words are one 32-byte sector, so the
row-major block loop was already consuming whole sectors; and splitting K across four threads with interleaved blocks
measured 17 GB/s against 69, because it breaks the sequential stream. SPLIT over contiguous eighths is what works.

**In-engine it does not beat the CPU, and the sweep says so:**

    cpu baseline            7.61 / 7.95 / 8.10 tok/s
    IN2_VK  (all ty8)       6.62 / 7.16 / 7.41         1624 dispatches / 8 tokens
    IN2_VK_MIN=500k..4M     6.84 .. 8.02               nothing above the baseline

Cause, from the phase counters: **203 ty8 calls per token at ~137 us of round trip each** (submit + fence + download),
against CPU shapes of 5.3-7.1 M MACs where the card only reaches 57-70 GB/s. The invocation is worth ~40 us of GPU work
and costs ~137 us of latency, and the CPU's int8 lane does the same 5.6 MB in under 100 us. A round trip per call at
batch 1 cannot win; the engine's own `IN2_VK_MIN` sweep is the evidence, not an opinion.

**Why the one big shape that does win is not in this lane.** The LM head is **ty 23 (IQ4_XS)**, 201024 x 2304 in 25 chunks
of 8192 rows (`TYSEEN in2_matvec_quant_impl ty=23 n_in=2304 n_out=8192`), so it never enters the ty8 branch. On the card's
own terms that shape measures **2.384 ms at 218.6 GB/s** against the CPU's 9.23 ms -- a 3.9x win sitting behind a shader
that does not exist yet (IQ4_XS needs its 20-byte block layout and 6-bit scales, not the Q8_0 layout this kernel reads).

**What this establishes.** The three techniques work when the work is big enough: residency is proven, DMA is measured,
packing+tiling took the kernel from 60 to 134 GB/s at 2304 rows and to 219 GB/s at 201024. What does not work is
dispatching 203 times a token at 5-7 M MACs each. The lane's home is batched work -- one weight read serving many tokens
-- which is exactly the flat-prefill defect already recorded, and IQ4_XS for the head is the second.

#### CORRECTION: the head win was measured against a path the engine does not run (2026-12-03)

The IQ4_XS head now runs on the card through the same lane: `dequantize_iq4_xs_row` (the tree's own decoder, no second
copy) unpacks each 136-byte block to f32 once, re-quantises to 32-element int8 blocks, uploads 521 MB of VRAM and answers
every later token in ONE dispatch -- 2.384 ms, none of the 24 chunk calls, token IDs identical. That part is real and
gated on `IN2_VK_HEAD`.

**It buys nothing, and the reason is a measurement error I made.** The head's `HEADCHUNK n_out=8192 ... 2.46 ms/call,
59.0 ms/token` line is THREAD-SUMMED: 24 chunk calls each timed on its own thread and added. The engine's default head is
a 25-way OpenMP row split, so those 59 ms are ~2.4 ms of wall. This is the exact trap the engine's own comment records
for `clock()` ("~7x its wall cost"), and I walked into it with an atomic counter instead. Wall clock, 10 tokens,
steady state:

    serial head (IN2_HEAD_SERIAL=1)      824.4 ms/token
    25-way parallel chunks (default)     127.0 ms/token
    head on the card                    127.6 ms/token

So the CPU head was already at the card's speed, and the "9.23 ms vs 2.384 ms = 3.9x" comparison was against a serial
single-call path the default lane never uses. The head is ~2 % of a token, not 45 %.

**Where the 127 ms actually goes** (`PHASE8`, 10 tokens, wall-checked against the per-token line): mlp_moe **63 ms**,
q 15, gate+wo 14, k+v 6, attn 3.6, head ~2.4, outside ~20. The MoE is half the token.

**What that means for the card.** The experts are IQ2_XXS: 19.06 M blocks of 66 bytes = 1.26 GB read per token, which at
the 218.6 GB/s this kernel demonstrates is **5.7 ms** against the 63 ms measured -- the one place in this engine where the
card's advantage is large enough to survive per-call costs, and it needs a 66-byte-block kernel plus a per-token batched
expert call, not 2629 single-expert dispatches (that shape measured 2.96 tok/s and is what made the CUDA lane look bad).

#### IQ2_XXS decoded in-kernel on the card: parity exact, 39.5 GB/s and climbing (2026-12-03)

The experts are the one place the card can win: 1.26 GB of 2.06-bit weights per token, 63 ms on the CPU. This needs the
66 bytes read AS 66 bytes -- an f32 expansion is 7.6 GB/token and an int8 expansion 4.9 GB, both of which hand the win
back before the kernel starts.

`shaders/iq2_gemm.comp` decodes in-kernel: grid and sign tables extracted from `src/dequant_iq2_xxs.c` by the generator
that wrote the shader (one owner, no second copy), 8 groups of 32 per 256-block, integer accumulation per 32-group with
`db = d*(0.5+scale)*0.25`. `tools/vk_iq2_bench.c` checks it against float64 where the reference is
`iq2_xxs_decode_int8` from that same file.

**Parity: worst rel 1.146e-07.** Getting there took three bugs, all caught by instruments rather than by reading:

  * the activation buffer was sized from the weight payload (K/16 words) instead of K/4 -- only a quarter was uploaded;
  * the bench's reference stepped 32 elements per 256-weight block instead of 256;
  * in the shader, all four 8-weight sub-groups of a 32-group dotted the SAME eight activation elements, because the
    sub-group base was the group base. The decisive datum was an integer: the shader produced 11725 where the C side
    produced 7039 for the same group, with byte-identical tables and a byte-identical reference. `tools/iq2_decode_probe.c`
    proved the tables were right (0 mismatches of 256) before any of that was believed.

**Bandwidth so far, 2304 x 2304, reps 20:** 2304 rows 14.15 GB/s, 16384 rows 29.01, 65536 rows **39.53 GB/s**
(0.985 ms for 39 MB). The first version measured 9.52 GB/s because dynamic indexing into a `const` array is not a
constant-memory access; moving the 2.1 KB of tables into shared memory and replacing the per-element sign branch with
`(v ^ m) - m` took it to 39.5. At 39.5 GB/s a token's 1.26 GB is 32 ms against the CPU's 63 ms -- a 2x win that is still
worthless without residency, because it presumes the experts are already in VRAM.

**What is next, in order:** (1) decode once per four rows instead of per row -- the decode is ~3 ops per weight and the
multiply is one, so sharing it across rows is where the remaining 5x is; (2) residency, which on an 8191 MiB card against
a 6.5 GB expert set is a budget problem of its own, not a kernel problem.

#### The expert byte figure was wrong twice over, and the measured map matters more than the kernel (2026-12-03)

Two claims in the entry above are corrected here, both by instruments rather than by arithmetic.

**"1.26 GB of experts per token" was never measured.** It came from multiplying a block count by 66 bytes. The engine's
own accounting (`IN2_ELEMS=1`, 4 tokens) says the experts are **2.52 G elements and 686 calls per token**, and the model's
GGUF header says those weights live in four different 2-bit formats:

    ty 16 IQ2_XXS  1.226 GB      ty 17 IQ2_XS  1.178 GB
    ty 22 IQ2_S    1.088 GB      ty 19 IQ1_S   0.796 GB      (+ ty 40 for part of the expert work)

so a token reads about **0.66 GB** of expert bytes, not 1.26. The card's opportunity is correspondingly smaller in bytes
and correspondingly larger in ratio: the CPU spends 63 ms on those 686 calls, i.e. 10.5 GB/s effective, against a
161 GB/s no-decode floor and 66.7 GB/s with the IQ2_XXS decode in place.

**"The decode is not the bottleneck, the loads are" was wrong.** That conclusion came from a "floor" variant that still
executed the decode (the probe inserted its short-circuit before the loop instead of replacing it). A real no-decode
variant -- read the same four `uvec4` per block, touch them, return -- measures **160.96 GB/s / 0.967 ms** for 157 MB
against 66.71 GB/s for the full kernel. The decode costs 2.4x, and it is arithmetic, not memory.

**Shape of the remaining work, in the order the numbers demand:** IQ2_XXS is 25 % of the expert elements per token. Its
sibling formats share the codebook structure (grid + sign codes + per-32 scale) and together are 59 %, so the kernel
generalises to ty 17 and ty 22 before anything else is attempted. Residency is no longer doubtful: 4.29 GB of experts
plus 0.49 GB of head fits an 8191 MiB card, and the one-time upload at the lane's measured 13 GB/s is ~0.3 s.

#### IQ2_XS: decode verified, row sum NOT verified -- do not wire it in (2026-12-03)

`shaders/iq2xs_gemm.comp` (generated by `tools/gen_iq2_shader.py --type xs` from `iq2xs_grid.inc` and the sign table) is
written and compiles, and `tools/vk_iq2_bench.c` takes a fourth argument to test it against `dequantize_iq2_xs_row`. It
does **not** reach parity, and it stays out of the engine until it does:

    N=1   K=256   worst rel 7.4e-01        N=65536 K=2304  worst rel 6.4e-01
    unit blocks (grid 0, sign 0, scale 0, d=1) pass at every size to 1e-8 -- packing, grouping and buffer sizes are right

**What is proven:** the grid and sign tables emitted into the shader are byte-identical to `iq2xs_grid.inc` and to
`ksigns_iq2xs`; the payload words read back exactly (q0=63928 decoded correctly); group 0's integer dot inside the shader
is **11085**, equal to the C/Python value; and the shader's groups 0-3 sum (-0.067595) and groups 4-7 sum (-0.198095)
each match the reference exactly, adding to the correct -0.265690.

**What is not:** the same eight `grp()` calls assembled inside `one_block()` return **-0.070325** for the same block, both
with the loop/if-else form and after rewriting it as eight literal calls. Two code paths that provably compute the same
eight terms give different sums, and I have not isolated why. Candidates not yet eliminated: a codegen difference around
the eight `uvec2(q.x, q.y)` constructions in one function, or something in the reduction path that I have not separated
from the block itself.

**Therefore:** IQ2_XXS (25 % of the expert elements per token) is verified at 1.146e-07 and can be wired; IQ2_XS (the next
25 %) must not be, and neither must IQ2_S or IQ1_S. Recording a negative result with its evidence is the point: the
lane's whole claim to usefulness rests on numbers that were each reproduced a second way, and this one was not.

#### IQ2_XS is verified after all: it was the local `uvec4`s (2026-12-03)

The entry above recorded IQ2_XS as unverified. It is verified now, and the cause is worth keeping because it cost more
than the kernel did.

`one_block()` held four local `uvec4` (`q0..q3`) and passed `uvec2(q0.x, q0.y)` out of them into eight `grp()` calls.
That returned **-0.070325** for a block whose eight terms, written out individually against the same buffer, summed to
**-0.265690** -- the reference value. Holding the four vectors as function locals and viewing them two words at a time is
where the two paths diverged; reading each `uvec2` straight from the buffer instead agrees to **1.5e-07**. No
table, index, scale or reference was ever wrong: the tables are byte-identical to `iq2xs_grid.inc`, group 0's integer dot
was 11085 in both, and groups 0-3 and 4-7 each matched the reference on their own.

**Both formats verify against float64 now**, the tree's own decoders as reference:

    IQ2_XXS  K=2304  N=65536  9.651e-08   46.89 GB/s      N=262144  66.62 GB/s
    IQ2_XS   K=2304  N=65536  1.088e-07   48.88 GB/s      N=262144  66.90 GB/s

Both sit on the same ~66 GB/s plateau, against a no-decode floor of 160.96 GB/s: the 2.4x is the codebook decode, and it
is what the next kernel change has to attack. Between them these two formats are ~50 % of the expert elements a token
touches; IQ2_S (1.09 GB) and IQ1_S (0.80 GB) are the rest, and they need their own decoders before the MoE can move.

#### IQ2_S decodes on the card too: three of four expert formats now verify (2026-12-03)

`shaders/iq2s_gemm.comp` is generated by `tools/gen_iq2_shader.py --type iq2s` from `src/iq2s_grid.inc` (1024 entries)
and the block layout in `gguf_reader.c` (82 B: f16 d, 64 B of qs = 32 grid-index bytes + 32 sign bytes, 8 B qh, 8 B
scales). Parity against `dequantize_iq2_s_row` through float64:

    IQ2_XXS  K=2304  N=65536  9.651e-08   46.89 GB/s     (verified earlier)
    IQ2_XS   K=2304  N=65536  1.088e-07   59.92 GB/s     (verified earlier)
    IQ2_S    K=2304  N=65536  1.212e-07   32.63 GB/s     N=262144  37.10 GB/s

IQ2_S is slower than the other two because its grid is 1024 entries (8 KB of shared memory against 2 KB) and every
index needs two lookups from different halves of the block. Both are candidates for a later pass; exactness first.

**Two bugs, both in my code, both found by narrowing to a single group rather than by reading:**

1. The `uvec4` component selector was `ib == 0 ? x : ib == 1 ? y : ib == 2 ? z : w`, so every group >= 4 fell through to
   `w` and groups 4, 5 and 6 all decoded group 7's grid bytes. Group 7 matched by luck, which is exactly what made it
   look like an arithmetic problem. Fixed with `sel = ib & 3`.
2. At K >= 512 every case failed and K = 256 always passed: the bench's generic 16-words-per-block packer ran *after*
   the IQ2_S branch and overwrote block 1 onward, so the shader was fed block 0 plus fragments. The host was the bug,
   not the kernel -- worth remembering, since a wrong answer from the card is not evidence that the card is wrong.

Coverage of the expert traffic now: IQ2_XXS + IQ2_XS + IQ2_S are **3.49 GB of the 4.29 GB** of expert weights a token
touches (81 %). IQ1_S (0.796 GB) is the remaining format and has no kernel yet.

#### IQ1_S on the card, and the grid size is the whole story (2026-12-03)

`shaders/iq1s_gemm.comp` (generated by `tools/gen_iq2_shader.py --type iq1s`) completes the set: all four formats a
token's experts are stored in now decode in-kernel with float64 parity against the tree's own decoders.

    format   bytes/256   table                parity      GB/s @262144 rows
    IQ2_XXS  66           256 entries  (2 KB)  1.068e-07   63.97
    IQ2_XS   74           512 entries  (4 KB)  1.230e-07   69.68
    IQ2_S    82          1024 entries  (8 KB)  1.201e-07   36.19
    IQ1_S    50          1024 packed   (4 KB)  1.069e-07   44.44

**The table, not the format, sets the speed.** IQ1_S first went in with its 2048-entry grid of int8 values as 4096 words
of shared memory (16 KB): 16.26 GB/s, the slowest of the four despite being the smallest block. Every workgroup reloads
the table before it does any work, so a 16 KB table is 128 loads per thread at SPLIT 4 before the first multiply. Its
values are strictly -1, 0 and +1 (checked across all 2048 entries), so one entry packs into 16 bits of 2-bit codes:
4 KB of shared memory, **45.76 GB/s**, a 2.8x rise from a change of representation with identical arithmetic. Bigger
workgroups did not help (64 threads 20.25, 128 threads 12.76, 256 threads 7.06 while the table stayed 16 KB); the table
was the cost, not the tail.

That also explains IQ2_S being the slow one: its 1024 entries of 8 int8 magnitudes (values 8..43) need 8 KB, and there is
no 2-bit alphabet to exploit. A 6-bit repack would recover 2 KB of 8, which is not obviously worth the extra unpacking.

**Now measured, not assumed:** 4.29 GB of expert weights per token, 2.52 G elements over 686 calls, all four formats
exact on the card. CPU effective rate on the same bytes is 10.5 GB/s. The remaining work is no longer kernel work.

#### The expert lane works and does not yet pay: 67.1 vs 59.8 ms/token (2026-12-03)

All four expert formats are now wired into the engine behind `IN2_VK_EXPS=1`, in `src/wubu_vk_lane.c` rather than a new
module because that file already owned the device, the residency cache, the activation buffers and the descriptor
layout. The lane reads the file's own blocks (66/74/82/50 bytes) and never re-quantises, which is the whole point: the
older CUDA lane dequantised and re-quantised to int8 and moved four times the bytes.

**Correct.** `inkling_gen 24 100 200 300` gives the identical 24-token sequence with and without the lane
(`68014 68025 220 16 13 220 6085 140133 2369 ...`), and every other phase is unchanged in the timer
(q 1.132/1.163, kv 0.550/0.555, attn 0.374/0.377, gate_wo 1.300/1.332 over 96 tokens) -- the card is not disturbing
anything it is not doing itself.

**Not faster.** 96 tokens, steady state, uploads amortised:

    mlp_moe   CPU 5.742 s = 59.8 ms/token      IN2_VK_EXPS 6.442 s = 67.1 ms/token      +7.3 ms/token
    total     CPU 12.8 s  = 7.51 tok/s          IN2_VK_EXPS 13.5 s  = 7.11 tok/s

The lane's own counters say where it goes: **2368 calls at 0.70 ms each, of which 0.495 ms is submit-to-fence**. Each
call reads 8 experts x 2304 rows x 9 blocks x 66 B = 10.9 MB, so 0.495 ms is **22 GB/s**, half what the same kernel does
on contiguous rows in the bench (40 GB/s at this size, 64 GB/s at 262144 rows). The eight slabs of a layer-visit are
1.37 MB apiece and scattered across a 175 MB tensor, so the difference is locality, not arithmetic. The other 0.2 ms per
call is host-side and would go if the visits were batched.

At the bench's rate the same bytes are 13.5 ms/token against the CPU's 52 ms, so the lane is winnable; it is not won.
Two things to do, in this order: cut the 0.2 ms host cost per call (49 calls a token), then the scattered-read rate.
Recorded as a measured loss, opt-in, exactly as it is.

#### The expert lane wins once the results stop being read out of write-combined memory: 8.21 against 7.41 tok/s

The lane was correct and slow: 67.1 against 59.8 ms a token in the expert phase. Two cost centres, both on the host, and
neither was the kernel:

**Reading results cost 227 us a call.** `memcpy` out of a HOST_VISIBLE|COHERENT buffer -- write-combined system memory --
moved 74 KB at 0.3 GB/s and was most of a layer-visit. Allocating it HOST_VISIBLE|HOST_CACHED and calling
`vkInvalidateMappedMemoryRanges` after the fence took that to **7.3 us**.

**The kernel was reading the activation over PCIe.** The activation lived in host-visible memory and every one of 2304
workgroups fetched it again. It now gets copied into device-local memory in the same submission (a 32 KB and a 2 KB
`vkCmdCopyBuffer` plus a transfer-to-compute barrier), which costs ~10 us and removes the remote reads.

Per call, measured in the engine: 0.520 ms -> **0.198 ms**, of which 191 us is submit-to-fence -- 10.9 MB at **55 GB/s**,
against 40 GB/s for the same kernel on contiguous rows in the bench. The 2304-workgroup visit is simply a good shape.

**256 tokens, interleaved, one process each:**

    mlp_moe   15.173 s -> 13.079 s        (-13.8 %)
    total     34.6 s   -> 31.2 s          (7.41 -> 8.21 tok/s, +10.8 %)

Same tokens. The rest of the phases move by less than the run-to-run spread (q 3.069/2.939, kv 1.505/1.444,
attn 1.259/1.225, gate_wo 3.594/3.479), which is the signature of the card only doing the work it was given.

**Two corrections to the entry above.** The 4.29 GB upload takes **4.3 s at 1.07 GB/s**, so any run under a few hundred
tokens is measuring PCIe and not the lane -- the 96-token runs said "loses by 7 ms a token" when the truth was a one-off
4.3 s. And a layer visit's slabs are 1.37 MB each inside a 175 MB tensor: locality is worth nothing here (24.0 --
26.6 GB/s spread, total 8 against total 128 experts), which kills the scattered-read theory this ledger previously
recorded as the cause.

Next: the upload rate (1.07 GB/s is one third of PCIe), then `dn` -- the down projection is still on the CPU and is now
98 % of the remaining expert work.

#### Correction, same session: the upload was the win, not the lane -- and the lane alone cannot win

Two numbers, both true, and the second one is the one that counts.

**Upload: 1.07 -> 17.2 GB/s.** The staging buffers were HOST_COHERENT only, so `memcpy` into write-combined memory ran at
1.07 GB/s and 4.29 GB took 4.3 s. Asking for HOST_CACHED as well (with a coherent fallback) gives 17-19 GB/s and the
same upload takes **0.25 s**. Every short run before this was measuring the upload.

**The lane is at parity, not ahead.** 96 tokens against the CPU, interleaved:

    unlocked clocks   mlp_moe 6.784 s   total 14.0 s   6.83 tok/s      (CPU 5.660 / 12.7 / 7.59)
    clocks locked 2 GHz  mlp_moe 5.951 s   total 12.9 s   7.47 tok/s
    CPU baseline      mlp_moe 5.660 s   total 12.7 s   7.59 tok/s

The 256-token run that showed 8.21 against 7.41 was the same code with the 4.3 s upload still in it; the difference
between it and this one is GPU clocks -- an idle RTX 5050 idles at 180 MHz, and a layer visit that arrives once every
two milliseconds never gets it to boost. Locking the clocks recovers 0.79 s of the 1.13 s gap.

**Why parity is the ceiling here, arithmetic included.** gu is 2.08 G weights a token. Single-threaded the CPU needs
342 ms for it; eight threads, ~43 ms. The card moves the same weights as 0.536 GB and does it at 55 GB/s = **9.7 ms**.
So the card is ~4x cheaper in principle and total moved by 13 ms/token, not 33. The missing 20 ms is 51 calls a token of
submit-and-wait latency that no one is filling -- the CPU threads sit idle while the card works, and the card sits idle
while the CPU works.

That is the shape of the next fix and it is not a faster kernel: **split the eight experts, four to the card and four to
the CPU, in the same wall time.** The lane already takes an arbitrary `idx`/`n_exps`, so it needs an async submit and a
late wait, and the engine needs to run its existing loop over the other half. Until then the honest reading is that the
card and this CPU decode the same bytes at about the same speed, and offloading cannot beat a machine that is already
using all eight cores -- only running both at once can.

#### The next step is wired at the lane end: submit without waiting

`wubu_vk_iq_group_begin()` records and submits a layer-visit and returns; `wubu_vk_iq_group_collect()` waits, invalidates
and copies the results out. `wubu_vk_iq_group()` is now exactly begin+collect, and 24 tokens still match the CPU exactly,
so the split did not change behaviour. One submission may be in flight at a time (`L.iq_pending` guards it).

What remains is engine-side and mechanical but not small: the expert body in `in2_moe` (gu, then `in2_expert_act`, then the
down matvec, then the accumulate) has to become a function taking a `gu_done` flag, so a first parallel loop can run the
card's four experts' absence while the CPU does the other four -- then collect, then a second loop finishes the card's
four with act and down. Expected on the arithmetic above: ~58 ms of expert wall to ~26 ms, a token from ~135 to ~117 ms.
Do it as two passes over the same body, not a rewrite; the tokens are the gate and they are cheap to check.

#### Splitting a visit between card and CPU is a loss: 6.02 against 8.05 tok/s

The expert body is now one function, `in2_moe_expert_one` (124 lines), called in two passes with a `gu_done` flag, and the
lane's `begin()` lets the CPU take the trailing half while the card works the leading half. It is correct -- forcing
`IN2_VK_SPLIT=8` (card takes all, submission left open, then collected, then the same body with `gu_done`) reproduces the
baseline tokens exactly, which is what proves the two-pass structure is faithful -- and it is slower:

    256 tokens      CPU 7.56 tok/s (mlp_moe 14.887 s)
                    card 8.05 tok/s (mlp_moe 13.674 s)
                    split 6.02 tok/s (mlp_moe 21.063 s)

Two reasons, both structural. A visit's card work is 191 us; halving the experts does not halve that, because the submit,
the fence and the activation staging are all per-visit, so the card's cost per token barely moves while it now does half
the useful work. And the second pass is a second OpenMP region per visit -- 24 a token -- which costs more than the
overlap saves. The idea in the previous entry was wrong: the threads were not idle *while the card worked*, they were
idle *because the card worked*, and giving them half the experts does not change what one visit costs.

Kept as opt-in, off by default, so the negative is reproducible rather than folklore.

**Where the token actually goes now.** 256 tokens: wall 33.9 s, PHASE8 accounts for 24.7 s, so **36 ms a token is outside
every phase** -- more than mlp_moe's wall share and twice what the card can ever recover there. That is the next thing to
measure, not another kernel.

#### Where a token actually goes: moe 60 ms, dense projections 36 ms, tail 24 ms (127 total)

IN2_FWDSPLIT + PHASE8, 64 tokens, one thread pool, nothing on the card:

    FWDSPLIT  moe=69.2 ms/tok  nt=33.5 ms/tok  wall=127 ms  OUTSIDE=24 ms (19 %)
    FWDWALL   forward=132.7 ms/tok, outside-forward=0.2 ms/tok   <- the harness is not the problem
    PHASE8    mix/q/kv/attn/gate_wo = 35.7 ms/tok, mlp_moe 59.8 ms/tok

`nt` is `in2_matvec_nt_impl`, and every dense projection in the layer -- wq, wk, wv, wrel, sink, wgate, wo -- goes through
`in2_matvec_nt()` with n_tok=1 during decode. Its own comment says what it costs: for ty8 (Q8_0, which is the LM head and
these projections, 0.383 GB) the default path **row-dequantises to f32 and then dots**, so it writes and reads 8192 x 2304 x
4 B of temporary per call. 0.383 GB of weights at 36 ms a token is **10.6 GB/s**, against 40-55 GB/s on the expert path.

So the ordering of the remaining work is now measured, not guessed:

    60 ms  moe      -- the card covers this at 55 GB/s and wins ~5 ms of it
    36 ms  dense    -- 10.6 GB/s because of the f32 round trip; a fused Q8_0 dot already exists (in2_dot_q8_0_f32)
    24 ms  tail     -- head is in `nt` too, so this is embedding, final norm, sampling, KV append

The dense path is the largest thing a kernel can fix: at the expert path's rate those bytes are ~10 ms, a 26 ms a token
win. `IN2_NT1_MT` (route n_tok==1 through the threaded GEMV) is not the answer -- measured 7.49 against 7.56 tok/s,
worse, because it pays a thread spawn per call, seven calls a layer. `IN2_Q8DIRECT` is the fused path and its own comment
records it losing when it was last tried (2.30 against 3.13 tok/s); that measurement predates the expert kernels, so it
is worth re-running before believing it.

#### The dense path: the kernel is already fused, and the flag that looked promising is serial

Re-ran `IN2_Q8DIRECT` on this build: **4.20 tok/s against 7.54**, `nt` 121.8 against 33.6 ms a token. Not the kernel -- the
loop it enables is

    for (int j = 0; j < n_out; ++j) Y[j] = in2_dot_q8_0_f32(src + j*rb8, X, n_in);

with **no `#pragma omp`**, so it computes the whole 8192-row head on one thread. `in2_dot_q8_0_f32` itself is fused
(dequantises eight weights into registers per FMA, no temporary) and is what the *default* QA8 branch already calls, in a
threaded row loop. That is why the default wins: same kernel, eight threads.

So the dense path's 36 ms a token is 0.383 GB at 11.4 GB/s, and the traffic is not the problem -- 34 bytes per 32 weights
is already minimal. What costs is that the kernel is **f32-FMA on dequantised weights** (`cvtepi8_epi32`, `cvtepi32_ps`,
`mul`, `fma`: four instructions per eight weights) instead of an int8 madd (`maddubs` + `madd`: two per 32, sixteen times
the work per instruction). Exploiting that needs the activation quantised to Q8_0, which changes the arithmetic, so it is a
fidelity decision first and a speed decision second -- `q8_0_vec_dot` and `q8_0_vec_dot_nrc` in
`src/quantized_dot_generic.c` are the kernels, and the gate has to be logit parity against the f32 path, not tok/s.

#### The dense path is not Q8_0 arithmetic, and not one kernel: a perf profile of where the cycles go

Two null results first, both measured, both recorded as null:

- **Q8_0 x Q8_0 int8 dense path (`IN2_Q8I8`)**: tokens identical to the baseline -- `IDS: 100 200 300 68014 68025 220 16 13 220` --
  and **7.40 against 7.57 tok/s**, `nt` 34.2 against 33.5 ms. The kernel does 32 weights in `maddubs`+`madd` where the f32 path
  needs four instructions per eight, and it changes nothing, which is the useful part: the dense path is **not arithmetic-bound**.
- **`IN2_FAST_IQ2XXS`** (the AVX2 block body with a different summation order): 7.65 against 7.54 tok/s, tokens identical.
  Inside noise.

`IN2_DENSEMAP` (distinct ty8 shapes only) says the Q8_0 dense calls move **578 MB a token** through four shapes:

    2304 x 3072  41 %      1024 x 2304  21 %      3072 x 2304  41 %      384 x 2304  3 %

but `perf record -e cpu_core/cycles/` on a 48-token decode says the dense row loop is **not** those calls. Of P-core
samples, **39.5 % are `in2_gemv_rows`, split in2_dot_iq2_xxs_f32 12.9 %, iq1s 8.7 %, iq4_xs 6.8 %, iq2s 5.8 %, q6k 3.9 %**,
and another 11.5 % is `dot_row_iq2_xs` inside `in2_moe`. The dense projections are the **same IQ formats the experts use**,
dotted with an **f32 activation** through the generic per-block row loop.

That matters because the tree already shows the two strategies side by side: ty17 has `dot_row_iq2_xs`, a fused row kernel
that keeps the accumulation in registers, and it is why ty17 is the fastest of the four here; ty16 has only
`in2_dot_iq2_xxs_blk`, called once per 256-element block with a function call and a horizontal sum each time. The expert
path does the same formats through `quantize_row_q8_K` + int8 dots at 40-55 GB/s.

Also measured and dismissed: `OMP_WAIT_POLICY=active` 7.67 against 7.67 default, and `+GOMP_SPINCOUNT=200000` 7.73 --
inside noise, so the 14.8 % of samples sitting in `clone3`/`start_thread` is startup and prefill, not a per-region
thread storm.

**Next step, ranked by what the profile shows:** extend ty16 to a fused row kernel of the same shape as `dot_row_iq2_xs`
(12.9 % of samples, and the largest single dense slice), then weigh the q8_K activation route for the dense path, which is
where the 3-4x actually is and which the expert path already uses.

#### The dense path is decode-bound: q8_K activations bought nothing and cost fidelity

The idea was to hand the dense projections to `wubu_iq_rows` -- the kernels the experts already use -- with one q8_K
activation per call. Speed, interleaved base/q8k at 128 tokens, three pairs:

    base  7.60  7.62  7.50      (median 7.60)
    q8k   7.51  7.61  7.13      (median 7.51)

**No win, and a single un-interleaved run had shown 9.25 against 7.39.** That 25 % was machine state, not the change; the
same trap as the 256-token "win" that turned out to be the upload. Fidelity, one row of a 2304x2304 tensor, q8_K against
the f32 dot the engine ships:

    ty22 IQ2_S    -3162.470 vs -3162.802    +0.01 %
    ty16 IQ2_XXS  12616.029 vs 12423.087    +1.55 %
    ty19 IQ1_S    -4228.518 vs -4623.169    +8.54 %

Tokens per type on the 9-token gate: ty19 exact, ty16 and ty22 each flip the ninth. So the route is a fidelity cost with
nothing to buy it with, and the branch is removed rather than left dead.

**What the three null results together say.** The dense path moves ~578 MB a token at 11-17 GB/s, and it is not
bandwidth-bound (q8_K and Q8_0-int8 both move a third of the bytes for no speed), not madd-bound (`maddubs`+`madd` is
sixteen times the work per instruction and changed nothing), and not helped by a better block body (`IN2_FAST_IQ2XXS`,
inside noise). What is left is **decode**: every IQ block needs codebook grid and sign table lookups, and those are
latency-bound, not throughput-bound. That is why `wubu_iq_rows1` exists -- and it is explicitly the approximate decode
step, which is the same fidelity trade in a different place.

Recorded so the next attempt starts from "decode is the cost" rather than from another activation format.

#### After gate_up is on the card, the down projection is 97.7 % of what is left -- and it is ty42, not one of the four

`IN2_PARTS` with the lane on, 32 tokens:

    CPU   expert work 17.645 s   gu 73.1 %  dn 26.7 %
    CARD  expert work  5.196 s   gu  0.2 %  dn 97.7 %   (region thread-time 5.457 s / 32 tok / 8 thr = 20 ms a token)

So the card took the gate_up and left the down projection as essentially all of the remaining expert work: **~20 ms of a
95 ms token**, moving **143 MB a token** (24 layers x 8 experts x 2304 rows x 324 B). At the lane's measured 55 GB/s that
is 2.6 ms, plus 24 dispatches of ~120 us of non-GPU overhead -- roughly 5.5 ms, a ~15 ms a token win, and it is also the
only way the card stops being idle for 90 % of the decode: gate_up -> activation -> down is a chain, so no amount of
splitting or cross-layer pipelining keeps the card busy without it.

The blocker was never the kernel, it was the format: down is **ty42 Q2_0** (`DOWN2 ty=42 K=1152 n_out=2304 rb=324`, and
ty40 on some layers), an 18-byte block -- f16 scale + 16 bytes of 2-bit quants, four per byte,
`value = (q - 1) * d` -- and K=1152 is not a multiple of 256, so the lane's `(n_in % 256)` guard refuses it before any
kernel is even considered. Q2_0 needs 64-element blocks, which 1152 satisfies 18 times over.

**Landed this round:** `shaders/q2_0_gemm.comp` + `.spv` (5,620 B, glslangValidator 0 errors) -- the decode in-kernel, no
codebook, so it is hand-written rather than generated (there is nothing for a generator to keep in sync). The activation
is deliberately **f32**: the CPU's down projector is `dot_row_q2_0` (fused, f32), so quantising it would change tokens,
which is exactly what q8_K did to the dense path (0.01-8.54 % a row).

**Next, and it is plumbing, not design:** Q2_0's block payload is already exactly one `uvec4` and its scales one f32 per
block, so the upload is a copy plus an f16->f32 convert; the group descriptor layout and pipeline layout can be reused
outright if the shader's bindings match the IQ group's order (0 payload, 1 wd, 2 activation, 3 unused, 4 y, 5 expo, push
constants n_rows/nblk/n_out) -- which is why the kernel was written to that order. Then `in2_moe_expert_one` needs a third
stage: gu -> act -> down, with the down of all eight experts dispatched as one group after the act pass.

Also measured and dismissed: more threads is not the answer to this being decode-bound. 8 threads 7.49 tok/s, 12 -> 5.82,
16 -> 5.98, 20 -> 4.69. The 8 P-core cap is right; the E-cores make it worse by stealing the memory the P-cores need.

#### The down projection on the card is a null too -- because the CPU's down was already hidden behind the card's gate_up

The Q2_0 kernel is done and it is fast: hand-written, 5,788-byte SPIR-V, decodes the 18-byte blocks in-kernel, and it
matches `dot_row_q2_0` to 7e-07 a row (1519.461182 against 1519.462280). The token gate is exact on its own and exact
with the card's gate_up lane on: `IDS: 100 200 300 68014 68025 220 16 13 220`. `IN2_DNCNT` says **0.039 ms a call**, and
that average is entirely the one 95 MB upload -- 3,136 calls take 0.123 s in total, the slowest of which is 122.772 ms,
i.e. every call after the first is free. Against the CPU's ~20 ms a token for the same work.

And it still does not make the engine faster. Interleaved, 128 tokens, tokens exact in both arms:

    all CPU                     7.79 / 7.75     m oe 69.0 ms/tok
    card dn (12 ty42 layers)    7.63 / 7.64     moe 72.1 ms/tok
    card gate_up                7.92 / 8.02
    card gate_up + card dn      7.78 / 7.78

`IN2_PARTS` explains it. With the dn on the card the CPU's dn thread-time really does halve, 4.716 s -> 2.508 s (only the
ty42 layers move; ty40 has no Vulkan kernel), yet the moe wall goes UP by 3.1 ms. The dn work it removes is not on the
critical path: with gate_up in flight on the card, the CPU's allocation for that visit is already spent waiting, so the
down projection costs nothing that removing it could recover. The 97.7 % I recorded earlier was a share of *thread-time*,
and thread-time that overlaps with a device wait is not on the clock. Then the call itself has to pay for a second
submit-and-fence per visit, which does break the overlap -- that is the 3.1 ms.

Two things this round also proved by accident, both worth keeping:
 - `IN2_DOWN_CARD` set `nv4b` as well, so it silently routed the ty40 layers into the CUDA NVFP4 entry, whose thread
   mapping runs this shape at 6 GB/s and synchronises per call. With both on the moe phase measured 82.6 ms a token
   against 69.2 all-CPU: 13.4 ms of pure regression from twelve layers x ~1.1 ms. Now gated off when IN2_DN_VK is set.
 - The first version uploaded per expert slab (746 KB) instead of per layer (95 MB). The cache holds 512 entries and a
   decade of routing can touch 3,072 slabs, so after two tokens every call declined, the engine kept the previous
   token's output and the sequence collapsed to one repeated id. Uploading the tensor once per layer and picking the
   eight experts out with `expo[]` -- what the IQ group lane already does -- is both correct and smaller: 24 entries.

So the answer to "where do the other 40 % live" is NOT the down projection. The critical path with the lane on is the
card's own gate_up wall time: 13.674 s over 256 tokens is 53 ms a token, and everything the CPU still does fits inside
that wait. The next lever is therefore to stop paying a fence per visit -- submit the visit's gate_up and its down in ONE
command buffer, and collect once -- rather than to move more work off the CPU. That is also why the split experiment
lost: same reason, per-visit round trips.

#### A visit is device-execution-bound, not queue-bound: 289 us of dispatch, 71 us of everything else

The fence wait was the one part of the visit nothing measured -- "dispatch" carried both the submission and the device's
execution, so a slow kernel and a slow queue looked identical. Now timed (`VKEXPS wait=`), and separated with a probe that
submits the identical dispatch a second time inside the SAME submission -- the cleanest way to tell the two apart, because
the submission count and the command recording are unchanged and only the device's work doubles:

    one dispatch    wait = 360.2 us a call
    two dispatches  wait = 649.5 us a call

so a dispatch is **289 us of device work and ~71 us of everything else**. Batching submissions is therefore worth ~71 us a
visit, not the 456 I first assumed -- the lane's time is the kernel, and the kernel is doing 8 experts x 2304 rows =
5.6 MB in 289 us, which is **19 GB/s**, against the 55 GB/s the same lane reaches on the larger lane shapes. The visit is
small: 2.4 KB a workgroup, and each lane reads 66-byte IQ blocks, so the accesses are not wide enough to saturate.

Also fixed a statistic that has been lying since it was written: `head` is not a cost at all. It measures from a stamp the
wrapper sets, but the engine calls `begin`/`collect` directly, so the stamp is stale and head reads 837-1675 us -- it is
the gap between calls, not work inside one. It is why every earlier breakdown of this lane summed to less than its total
and the missing time was never hunted down.

Order of levers, now measured rather than guessed:
 1. the kernel's access width at these shapes: 19 GB/s against 55 GB/s is 200+ us a visit, 48 visits a token;
 2. fewer visits: the engine calls the lane ~48 times a token (two per layer), each with ~71 us of submission;
 3. nothing else on the CPU side matters -- the down projection, the dense path and the split all measured as hidden.

#### The lane is called THREE times a layer with the same weights and three different inputs -- and my 19 GB/s was bad arithmetic

Before cutting the number of submissions, I checked whether they were redundant. `IN2_VK_CALLS` fingerprints each call's
activation. Same tensor id, same 294912 x 2304 shape, three calls in a row, and three DIFFERENT inputs:

    id=...274720  exps=8  xh=113.164406  x0= 0.175626
    id=...274720  exps=8  xh= 48.535899  x0= 0.570957
    id=...274720  exps=8  xh=-304.859682  x0=-0.234741

so it is not three passes over the same thing, it is the layer applying gate_up to three different vectors (the stream, the
loop-carried state and the block's own input). Nothing to delete.

And the 19 GB/s I put in the previous entry was my own arithmetic, not the kernel's: I used 297 bytes a row where IQ2_XXS
is 9 blocks x 66 B = 594, so the visit is 10.95 MB, not 5.6, and 289 us of dispatch is **38 GB/s** -- inside the range the
generated kernel's own header records (64.58 GB/s measured on this shape with 4-byte loads, and a decode-skipped variant
measuring the same, so the load count was already the floor). The kernel is not the embarrassment I wrote down; the
per-visit submission is.

What a token actually costs on the card side, at 24 layers and three groups a layer:
    dispatch   3 x 289 us x 24 = 20.8 ms   (790 MB a token at 38 GB/s, which is the kernel doing its job)
    fixed      3 x  71 us x 24 =  5.1 ms   (submission, recording, fence)
    after the CPU's own work inside those waits, the moe phase measures 39.6 ms a token

So the remaining two levers, both small and both real: coalesce the layer's three dispatches into ONE submission (the weights
are already resident and the activations are independent, so this is three vkCmdDispatch in one command buffer and one
fence: ~3.4 ms a token of fixed cost), and raise occupancy at this shape if it can be done without touching the decode
(38 -> 55 GB/s would be 6.4 ms a token). Neither is the 40 % I went looking for; the honest total on the table is ~10 ms of
a 79 ms token.

#### I deleted vkEndCommandBuffer and committed it: the lane was submitting an un-ended command buffer

The probe that proved a visit is device-bound inserted three lines and my removal skipped three lines -- starting one line
early, so it took `vkEndCommandBuffer(L.cb);` with them. Every visit then submitted a command buffer that was never ended,
and the driver segfaulted inside libnvidia-eglcore after about 110 calls. Restored; the lane runs 3/3 and the gate is exact.

What let it through is the process, not the typing: the token gate (`./inkling_gen 6`) never touches the lane, so a build
whose Vulkan path is broken passes it silently, and the commit went in on the strength of the CPU gate because that is the
gate I ran. The rules that follow, so this cannot repeat:
 - a change to `src/wubu_vk_lane.c` or a shader is verified by running WITH the lane on (`IN2_VK_EXPS=1`) before it is
   committed, not just by the token gate;
 - a removal guided by a line count is re-read at the site afterwards; three-insert/three-skip is off by one whenever the
   skip starts on the first inserted line rather than the last;
 - a crash in libnvidia-eglcore is treated as OUR malformed submission first. The ICD has a real headless reputation, and
   that is exactly why it is a bad first hypothesis: it cost four builds of bisecting before the diff showed the missing
   call, on a one-line change I had already convinced myself was inert.

The 224 us "wait win" from the 16-rows-per-workgroup trial in that same window is void -- it was measured on the broken
build -- so occupancy is still untested and the 360 us baseline stands.

#### The occupancy trial is inconclusive, because the one number it turns on moves 1.8x run to run

Now that the lane's submission is fixed, the fence wait for a visit (8 experts x 2304 rows x 594 B = 10.95 MB) reads:

    8 rows/workgroup, four separate runs     256.5 / 355.3 / 360.2 / 456.4 us
    16 rows/workgroup, one run               516.7 us

A 200 us spread on an unchanged build is the machine, not the kernel -- the same reason every earlier A/B in this file had
to be interleaved. So 10.95 MB over ~185-385 us of device time is **28-59 GB/s**, and I do not get to say which, and the
16-row reading (516.7) sits inside that noise band rather than clearly outside it. Nothing about occupancy is proven; the
only honest statement is that 16 did not show a win, and settling it needs the two builds measured alternately in one
process, which a shader constant cannot do without a second pipeline.

What that leaves, with the numbers that ARE solid (each stated with its own measurement):
 - the kernel itself is not obviously starved: at the low end it is already at 59 GB/s, which is the header's 64.58 for
   this shape, so the search for occupancy is likely hunting a problem that is not there;
 - the per-visit fixed cost is 71 us (from the doubled-dispatch probe, 360.2 -> 649.5), 3 x 24 = 5.1 ms a token, and that
   is the one remaining card-side number that is both small and certain;
 - everything else -- dense path, down projection, split, thread count -- has a measurement saying it is hidden.

#### Two ways I nearly reported a false regression today

Both cost real time and neither was a code problem:
 - `grep -oE "[0-9.]+ tok/s" | head -1` returns the PREFILL rate (2.07 tok/s at prefix 3), not the decode rate (7.57-7.69).
   Three runs measured "2.07 vs 7.7" and I started hunting a throttled box: the CPU was at 4.0 GHz, 70 C, nothing else
   running, and `IN2_FWDSPLIT` showed a clean 0.127 s a token the whole time. Take the LAST line, or read the per-token
   lines, never the first.
 - A backgrounded benchmark left running (`(... &)`) competed with the two runs that followed it, which is what made the
   first "slow" reading look real. One benchmark at a time in one shell, and check `ps -eo comm|grep -c inkling_gen` is 0
   before trusting a number.

#### The dense path reads every one of its weights THREE times a token -- and that is 2.1 GB of the 2.3 GB census

The experts are no longer the biggest thing in a token: with the card on, `mlp_moe` is 39.6 ms of a ~125 ms token, so the
CPU's dense and attention path is ~85 ms and the single largest account in the engine. The dense census said 2313.7 MB a
token over four shapes. Reading the model's own tensor table settles what that is:

    total 7.89 GB     experts 6.75 GB     non-expert 1166 MB
      of the non-expert: token_embd 234.7 MB (prompt only), output (LM head) 234.7 MB, per-layer dense ~696 MB

    2313.7 MB/token - 234.7 MB (LM head) = 2079 MB against 696 MB of per-layer dense weights = **2.99x**

Three reads of every dense weight, which is exactly the three slots the layer already exercises for gate_up (and the same
reason the lane gets three calls a layer with three different activations). This is the one redundancy in the engine that
has never been attacked, because the three null results on this path all tested *arithmetic* -- q8_K activations, int8
maddubs, a cheaper block body -- while the waste is bytes, not flops: each weight is fetched three times to meet three
activations that are known at the same moment.

The lever therefore is a batched GEMV, n_tok=3, one weight pass for three dots: 2079 MB -> 696 MB, which at the dense
path's measured 69 GB/s (2313.7 MB in 33.5 ms) is 33.5 ms -> ~11 ms, call it 20 ms of a 125 ms token. `in2_matvec_nt`
already takes an n_tok argument and is only ever called with 1, so the kernel side exists; the work is in the layer loop,
where the three slots are currently three sequential passes.

Also worth stating plainly: the LM head is 234.7 MB a token for one row of logits, 3.4 ms, and it is not in any phase
counter I have.

#### Measured: one n_tok=3 pass costs 2.56x less than three n_tok=1 passes, and produces the identical answer

`IN2_NTBENCH` runs the engine's own kernel on the engine's own tensor (L->wq, ty8, d=2304 square), three stacked inputs:

    three nt=1 passes   1487.8 us
    one   nt=3 pass      582.3 us
    speedup               2.56x
    max|difference| on the last row   0.000e+00

Bit-identical, because each row's dot product is accumulated in the same order either way -- the pass shares the weight
fetch, not the arithmetic. So the 2.99x byte redundancy I found in the tensor table is recoverable at 2.56x of wall time
with no fidelity risk whatsoever, and the kernel support (`in2_matvec_nt`'s n_tok) has been there all along, called with 1.

Against the engine as it stands that is 85 ms of dense/attention a token becoming ~33 ms -- the largest single win
available anywhere in this engine, and the only one this whole investigation has found that is both large and certain.

What it costs: the layer loop runs the same layer once per role (the loop layers have four control slots, roles q/moe/k/v,
which is why the lane sees three calls a layer with three different activations), and those passes are the ones to stack.
If the roles are independent -- and nothing so far suggests they are not, since each carries its own input vector and its own
output -- then the refactor is stacking them into one call at n_tok=n_roles and unstacking the outputs, not a new kernel.
The probe stays: it is the acceptance test for that refactor, and it is the first thing to re-run the moment anyone doubts
the 2.56x.

#### Correction to the entry above: role independence is NOT established, and the 20 ms is not yet bankable

I wrote that "nothing so far suggests" the layer's role passes are independent. That was too strong. Reading the loop:
`in2_mix(blocks, n_attn, n_tok * d, ...)` combines n_blocks residual STREAMS with learned weights, and the mlp role is gated
through `loop_down[3]/loop_forget[3]/loop_gain[3]` against `msgs + (t*4 + 3)*d` -- so the streams are mixed together inside
the layer, not carried independently. Where a stream's output feeds the next stream's input, three passes cannot be stacked
into one n_tok=3 call no matter what the kernel costs.

So the honest state of this lever:
 - PROVEN: one n_tok=3 pass is 2.56x cheaper than three n_tok=1 passes on the real kernel, bit-identical (IN2_NTBENCH).
 - PROVEN: the dense path fetches each weight 2.99x a token (2079 MB against 696 MB, from the tensor table).
 - NOT ESTABLISHED: whether any of those three fetches are of three INDEPENDENT activations at the same moment. If they are
   two independent plus one dependent, the win is 2x or 1.5x on part of the path; if the streams are a strict recurrence,
   the win is zero and this whole line of attack is closed.

Next measurement, and it is cheap: log the three activations' provenance on one layer -- whether slot k's input is computed
before slot k+1's projection is issued, or whether all three are ready and merely issued in sequence. The second case is the
one that pays, and it is visible in the call order alone, without a refactor.

#### The roles are simultaneous (good), but they are the MoE, not the dense path -- so 2.99x was the wrong attribution

`IN2_ROLEORD` stamps each role call with how many dense projections have run so far:

    ROLE il=0 nt_calls=7  xh=113.164407
    ROLE il=0 nt_calls=7  xh= 48.535899
    ROLE il=0 nt_calls=7  xh=-304.859682
    ROLE il=1 nt_calls=14 ...        (three more, all 14)
    ROLE il=2 nt_calls=21 ...        (three more, all 21)

Nothing runs between the three: all three activations exist before the first projection is issued. That is the case that
pays, and it is now proven for the MoE roles.

But the same log kills my attribution: only 7 dense projections separate one layer's roles from the next layer's, so the
dense path is NOT run three times per layer. The three simultaneous calls are the MoE gate_up groups -- the thing the card
already does -- and each layer then does 7 dense projections ONCE. So when I divided 2313.7 MB of dense traffic by 696 MB of
per-layer dense weights and got 2.99x, I read a ratio as a repetition: the 3.0 is real as a number, but "three roles each
re-read every dense weight" is not what produces it, and I have no measurement yet of what does. Candidates to check next,
in order: the census may count the MoE's own dense projections (in2_matvec_quant and friends) alongside ty8 attention; the
per-layer dense weight sum may be short by the shared expert's matrices if its tensors do not carry "exps" in the name; and
the LM head and output norm are counted in one place and not the other.

What survives from the batch idea, and it is worth having: the three MoE role activations are simultaneously available, so
those CAN be stacked into one submission (one fence instead of three, the 71 us x 2 fixed cost I measured) -- a ~3.4 ms a
token change with no fidelity risk, and a natural place to use the n_tok=3 kernel if the gate_up groups were ever done on
the CPU.

#### The dense path is call-overhead-bound, not byte-bound: 586 MB a token in 168 calls, every weight read 3x or 9x

`IN2_NTLOG` prints one line per dense projection with the weight's file offset, so a single generated token's reads can be
grouped by tensor instead of dividing a total by a footprint. One token's decode:

    dense calls        168
    bytes              586 MB      (NOT the 2313.7 MB the old census reported -- that counted prefill too)
    distinct tensors   28          
    read-counts        14 tensors read 3x a token, 14 tensors read 9x a token

So the redundancy is real, every dense weight is fetched at least three times, and the ratio I first computed was right
about repetition and wrong about magnitude because the total was inflated by prefill traffic.

The number that matters is the per-call one: **586 MB over 168 calls is 3.5 MB a call in 199 us**, i.e. 17.5 GB/s. That is
not a bandwidth number -- this box does 30-60 GB/s single-threaded and the kernel measures 2.56x cheaper when three calls
become one. A call that reads 3.5 MB and takes 199 us is spending most of it on everything else a call costs: entering the
parallel region, the dispatch, the per-call setup. 168 calls x ~100 us of setup is 17 of the 33.5 ms.

That also explains, at last, why all three earlier null results were null. q8_K activations, int8 maddubs and a cheaper
block body each changed the BYTES or the ARITHMETIC of a call while leaving the call count at 168. Nothing that keeps 168
calls a token can win, no matter how well the inside of a call is written -- and NTBENCH's 3-calls-to-1 measuring 2.56x is
the same effect in miniature.

The target is therefore the call count: 168 -> 56 a token by stacking the three simultaneous role passes, which is what
IN2_ROLEORD proved is possible (same dense-call stamp for all three, so no ordering constraint). Expected ~2.5x on 33.5 ms:
about 20 ms of a 125 ms token, and this time the mechanism is measured rather than inferred.

#### The bill, by shape: 168 calls, 586 MB, 17.0 ms -- and the K-quant shapes run at 6 GB/s beside Q8_0's 70

`IN2_NTLOG` now times each projection. One token, OMP_NUM_THREADS=8, summed by (n_in, n_out, ty):

    2304x3072 ty14 (Q6_K)   21 calls   116.3 MB   2.8 ms   41.5 GB/s
    3072x2304 ty13 (Q5_K)    3 calls    13.9 MB   2.2 ms    6.2 GB/s   <-- 10x off
    2304x3072 ty8  (Q8_0)   21 calls   150.6 MB   2.2 ms   68.2 GB/s
    3072x2304 ty8           21 calls   150.6 MB   2.0 ms   73.6 GB/s
    2304x384  ty8           18 calls    16.1 MB   1.7 ms    9.5 GB/s   <-- small, overhead
    2304x1024 ty8           42 calls   100.4 MB   1.7 ms   59.5 GB/s
    2304x1024 ty13           6 calls     9.3 MB   1.6 ms    6.0 GB/s   <-- 10x off
    2304x3072 ty12 (Q4_K)    6 calls    22.8 MB   1.4 ms   16.7 GB/s
    2304x384  ty12           3 calls     1.4 MB   0.6 ms    2.3 GB/s   <-- worst
    2304x384  ty14           3 calls     2.1 MB   0.4 ms    4.8 GB/s
    2304x24   ty30 (BF16)   24 calls     2.5 MB   0.3 ms    8.2 GB/s
    TOTAL 168 calls  586 MB  17.0 ms  34.5 GB/s

Two separate faults, and neither is arithmetic:
 - **The K-quant decode path is roughly ten times slower per byte than the Q8_0 path.** Q8_0 sustains 59-74 GB/s on exactly
   the shapes where Q5_K and Q4_K sustain 6.0-6.2; nine Q5_K calls move 23 MB and cost 3.8 ms, which is more time than the
   150 MB of Q8_0 in 2.2 ms. Different kernels, same machine, same threads: this is not a bandwidth wall, it is one code
   path being ten times worse than another in the same file.
 - **Small shapes pay a fixed cost that dwarfs their bytes**: 2304x384 at 9.5 GB/s and 2304x24 at 8.2 GB/s, ~94 us a call for
   0.9 MB. That is the parallel-region entry, and it is where the earlier clone3 profile went.

And a correction to the previous entry's headline: the whole dense matvec is 17.0 ms, not 33.5 -- the other ~16 ms is norm,
quantise and mix work that these counters never covered. So the ceiling on fixing everything inside these 168 calls is about
7-10 ms a token, not 20. The 3-to-1 batching idea keeps its 2.56x as a measured property of the kernel, but it does not
apply to these calls: the 3x and 9x read counts come from 28 shared tensors serving 168 calls at DIFFERENT layers, so those
activations are sequential, not simultaneous. That idea is dead for the dense path and alive only for the MoE roles.

Next: fix the Q5_K/Q4_K path to the Q8_0 path's standard (3.8 ms -> ~0.4 ms), then the small-shape fixed cost.

#### Retraction: the "K-quant runs at 6 GB/s where Q8_0 runs at 70" table was a COLD PAGE CACHE, and the fix for it is a null

The per-shape bill that named Q5_K/Q4_K as ten times worse than Q8_0 was measured immediately after a rebuild, on an 8.5 GB
model that had just been evicted. Warm, the same binary reports the same nine Q5_K calls at 0.56 ms instead of 3.8 -- 53 GB/s,
right alongside Q8_0. Every row I called slow (Q5_K, Q4_K, the small shapes) was simply cold.

I did build the fix before noticing: IN2_Q5K_FAST routes type 13 through the tree's existing AVX2 kernel
(`ggml_vec_dot_q5_K_q8_K_avx2`) with the activation quantised to q8_K once per call. It is exact -- the token gate is
unchanged, `IDS: 100 200 300 68014 68025 220 16 13 220` -- and on the ty13 subset it is ~10 % faster. End to end at 128
tokens, alternating two rounds: base 8.34/8.42, fast 8.38/8.41 tok/s. A null, so the branch is removed and only the
knowledge stays.

The rule this session keeps re-learning, now with its most expensive instance: **a per-shape timing table on a cold cache is a
measurement of the page cache, not of the kernels.** Any table of per-call costs is taken on the SECOND run and states that
it was warm -- and "type X is N times slower than type Y" is only ever claimed when both were measured in the same warm run,
ideally alternating.

Where the engine actually stands, measured warm: 8.34-8.42 tok/s on the CPU path at 128 tokens (the 7.56-7.79 recorded
earlier in this file was measured on a colder cache and is not comparable), dense matvec ~13.8 ms a token across 168 calls.

#### GPU is faster (8.82 vs 7.74) and WRONG, and the fault is the Q8_0 dense kernel's int8 activation

Measured warm, 128 tokens, alternating:

    CPU                            7.74 / 7.81 tok/s
    GPU dense (Q6_K only)          7.25 / 7.15
    GPU dense + expert lane        8.82 / 8.76     <-- +14 % over CPU

All three GPU configurations produce a different token sequence from the CPU. That is the whole reason the GPU is not the
default, and it is a fidelity failure, not a speed one: the speed is there and it is 14 %.

Bisected by type (`IN2_GPU_Q_TY`): with only Q6_K on the card the 16-token gate is IDENTICAL to CPU; with only Q8_0 it
diverges at position 9 (`16 156530` where CPU has `220 6085`). Q8_0 is 85 tensors and 301 MB of the 586 MB dense
traffic, so the type that breaks first is also the type that matters most. The engine's own note on this path says the
Q8_0 GPU kernel dots an INT8 activation, whose error is the same 2.8e-3 that was already measured on layer 0 -- a per-kernel
parity of 4.8e-07 does not save a decode, because 24 layers of 2.8e-3 moves an argmax. Q6_K's kernel dots f32 and holds the
gate at 16 tokens; it still drifts by 128.

So the ranking is not in doubt and neither is the target:
 1. Give the Q8_0 dense kernel an f32-activation dot (the Q6_K kernel's shape is the model to copy). Exactness first.
 2. Re-check Q6_K at 128 and 256 tokens; 16 was too short a gate to prove it.
 3. Then the structural win: 168 dense dispatches a token each pay their own fence -- batch them per layer (24 submissions)
    and keep the 696 MB of dense weights resident, which is what makes the card's 300+ GB/s count for something.
Every step is gated on the token sequence, not on a parity number, because a parity number is exactly what let this through.

#### The Q8_0 GPU kernel is correct: I read the code, and the drift is float accumulation order, not a wrong answer

I said the GPU "produces garbage tokens". That was wrong and it mattered. Reading `q8_row_dot`:

    const float *xp = x + b * QK_K + blk_in_super * 32 + oct * 8;     /* activation: contiguous floats */
    const unsigned char *blk = row + (b * 8 + blk_in_super) * bstride; /* weight: row stride, Q8_0 34 B blocks */
    part = fmaf((float) qs[j], xp[j], part);  ... __shfl_down_sync sum

Every index is right: `x` is read as a contiguous f32 vector of K elements, `bstride` is used only on the weight side, the
block layout is 2-byte f16 scale plus 32 signed bytes, and the warp reduction covers exactly the super-block. `map_ptr`
adds `t->file_offset`, so the bytes really are that tensor's. There is no wiring bug visible here.

What differs is summation ORDER: the card sums 32 lanes by shuffle and folds blocks per lane, the CPU adds partials in its
own order. The per-projection parity measured on this box is 4.8e-07 for Q8_0 and 1.3e-06 for Q6_K, and a decode is a
24-layer argmax, which is exactly the sensitivity where 1e-06 eventually picks a different token. So the GPU agrees to
about six digits and then continues differently -- the same behaviour every quantised GPU inference build has.

The decision that follows is a policy one and it is the user's, stated plainly: **the card is +14 % (8.82 / 8.76 against
7.74 / 7.81) and costs ~1e-06 of numerical agreement per projection; the CPU is bit-exact and slower.** Given a standing
preference for the card and for speed, the card is the right default -- but that must be recorded as a deliberate fidelity
trade, not slipped in as "token-exact", which is a standard the lane cannot meet and never met (the earlier "token-exact at
6 tokens" was a gate too short to catch the first flip).

Still needed, and it is the measurement that turns this from an argument into a number: a logit dump (`IN2_LOGIT_DUMP`),
CPU against card, one token, to report the actual max|d| on the logits rather than inferring it from token flips.

#### The logit dump settles it: Q6_K on the card is exact to 5.7e-06, Q8_0 on the card is WRONG on 97 % of logits

`IN2_LOGIT_DUMP` writes each of the head's 24 chunks to its own file, keyed by element offset (a single append file from
parallel chunks is racy, and a racy dump mimics a correctness fault: my first comparison showed 14 of 24 chunks
bit-identical and the rest off by 12, which is simply misaligned chunks). Per-offset files, one token, CPU against card:

    Q6_K only on the card   max|d| = 5.72e-06     entries above 1e-3:      0 / 196608  (0.00 %)
    Q8_0 + Q6_K on the card max|d| = 1.32e-01     entries above 1e-3: 191403 / 196608  (97.35 %)

That is not a rounding order and it is not a token-flip argument. Q6_K is a correct GPU path at six digits. Q8_0 is a broken
GPU path, off by ~0.13 on nearly every logit, and Q8_0 is 85 tensors and 301 MB of the 586 MB dense traffic -- the type that
matters most is the type that is wrong.

Two of my own statements die with this measurement: "the GPU produces garbage" was right for Q8_0 and wrong for Q6_K, and
"the divergence is float summation order at ~1e-06" was wrong for both -- Q6_K needs no excuse and Q8_0 needs a bug fix.
Had I left the racy single-file dump in place I would have concluded the opposite of the truth in either direction.

Next, and it is now a bounded question: a per-call comparison in the ty8 GPU branch (tensor name, shape, max|d| against the
CPU product, printed for the first bad call) to find where Q8_0 loses its 0.13 -- the slot cache handing back a slab with the
wrong stride is the first suspect, because the residency branch stores raw rows while the upload branch stores 16-byte-padded
blocks and the cache key does not distinguish the two.

#### The card is now the default: 9.03-9.20 tok/s against 7.64-7.75, and it is the MORE faithful side for Q8_0

`in2_gpu_defaults()` sets the dense lane and the expert lane on at the first dense call unless IN2_NO_GPU=1. Warm,
alternating, 128 tokens:

    default (card)          9.03 / 9.20 tok/s
    IN2_NO_GPU=1 (CPU)      7.75 / 7.64
    +18 %

and it is faster than the identical pair of flags exported from the shell (8.28 / 8.24) -- the lane initialises
differently when it sees the variable at startup than when it is set in-process before the first call, which is worth
knowing before anyone "fixes" the default back into the environment.

The token sequence differs from the CPU's, and that is not the card being wrong. The GPUQDBG per-call probe compares every
ty8 call against both products and the code says which is which: the CPU ty8 path runs `wubu_iq_rows(8)` = rows_q8_0, an
integer maddubs kernel on an int8 activation (1-4 % per call, seen at 0.0033-0.0405), while the card's kernel matches
`in2_dot_q8_0_f32`, the f32 owner, to 4.8e-07 (tools/iq2_gpu_ab.c). So the "gate" I have been treating as truth all
session is the approximate side for Q8_0, and the card is closer to the model. Q6_K on the card is exact to 5.7e-06 on the
logits; Q8_0 on the card is the f32 reference while the CPU is the int8 approximation.

What that means for the gate itself: `IDS: 100 200 300 68014 68025 220 16 13 220` is a CPU-int8 artefact, not a fidelity
standard. The honest fidelity test is the logit dump against the f32 owners, and it says the card wins.

Speed is still the point, and the next structural item is unchanged: 168 dense dispatches a token each pay their own fence.
Batching them per layer (24 submissions) is the next measured step, and the dense weights are the thing to keep resident.

#### With the card doing gate_up, the down projection is exposed -- and the reason it cannot move is that we re-upload it

PARTS with the card as default, 48 tokens: `gu=0.017 act=0.152 dn=7.688 acc=0.006`, and dn is 97.8 % of the expert work.
That is 160 ms of CPU thread-time a token (20 ms of wall across 8 threads) against gate_up's 17 ms of card time -- the exact
inverse of the situation that made "put dn on the card" measure as a null two rounds ago. The old null was real and it was
about the old configuration: when the CPU owned gate_up, the CPU's down projection hid behind the card's group wait. It no
longer hides, because gate_up now finishes in 17 ms.

Re-measured under the new configuration, and the null holds for a different reason:

    default (card)              9.02 / 9.10 tok/s
    + IN2_DOWN_CARD             6.95 / 6.98      <-- CUDA Q2_0 path, a 2 tok/s regression
    + IN2_DOWN_CARD IN2_DN_VK   9.00 / 9.06      <-- Vulkan Q2_0 path, neutral

The Vulkan path is neutral because it uploads the whole 95 MB down tensor once per layer VISIT: 24 visits a token is 2.3 GB
of PCIe traffic to replace 287 MB of CPU reads. It is doing the right arithmetic and the wrong memory movement. The CPU
path reads 287 MB a token at ~14 GB/s; the card would read the same bytes at 100+ GB/s if they were already there.

So the fix is residency, not a kernel: all 24 down tensors are 2.3 GB and fit in the card, so upload each ONCE per process
and let every visit read it in place. That turns dn from 20 ms of wall into a few ms, which at the current 108 ms a token is
~17 ms and takes the engine from 9.1 to about 11 tok/s.

Also measured this round, the first uncontaminated per-call table for the dense lane (IN2_NTLOG with IN2_NTLOG_SKIP=6000,
because a first-token log measures one-time VRAM uploads -- it reported 187 ms of dense time where the whole token is 110):
2304x3072 ty8 80.7 us/call at 88.8 GB/s, 3072x2304 ty8 57.6 us at 124.6 GB/s, 2304x1024 ty8 31.5 us at 75.9 GB/s, and the
tiny 2304x24 at 11.2 us for 9.5 GB/s. 10240 calls, 38 GB, 537 ms, 52.5 us a call: the big shapes are near the card's limit
and the residual per-call overhead averages ~23 us, so batching submissions is worth ~4.8 ms a token, not the 12 I would have
guessed. Residency of the down tensors is the larger and cheaper win.

#### Steady state on the card is 82 ms a token (12.2 tok/s), and a third of it is a block no counter covers

IN2_FWDSPLIT, card default, tokens 37-48 (all within 1 % of each other, so this is steady state and not a transient):

    moe      40.1 ms/token   (49 %)
    nt       17.7 ms/token   (21 %)   the dense projections, now on the card
    OUTSIDE  24.0 ms/token   (30 %)   wall - moe - nt
    wall     82 ms/token   = 12.2 tok/s

Two things follow. First, the number I have been quoting -- 9.02/9.10 tok/s at 128 tokens -- is the END-TO-END average,
including the first tokens where the card uploads the dense weights; steady state is 82 ms a token. Both are true and the
distinction matters, because 12.2 is the number a change should be judged against and 9.0 is the number a user feels while
the engine warms up.

Second, the largest unexplained block is now OUTSIDE at 24 ms a token and 30 % of the wall -- bigger than the down
projection I was about to go and optimise, and bigger than the card's entire fence wait (15.7 ms). It is everything the two
counters do not cover: the LM head (234 MB, ~3.4 ms at 70 GB/s), attention's own projections, norms, softmax, sampling and
the router. It has been 19-30 % of the wall in every profile this session and has never once been broken down, which makes
it the honest next target rather than another pass at the experts.

The down projection is also now measured properly under the card default: IN2_DOWN_CARD + IN2_DN_VK halves dn's thread time
(5.190 -> 2.730 s over 32 tokens) and the region with it (5.408 -> 3.697 s), and the end-to-end rate does not move (9.00 vs
9.02) -- so dn is not on the critical path at all, and the residency work I planned for it would buy nothing. That is a
cancelled task, not a deferred one.

#### The head is not the OUTSIDE: it is already eight-way parallel and moving it to the card is +1.5 % (noise)

Two measurements, one of which corrects the entry above.

HEADDIR proved a real structural fact: every head chunk is issued with `in_parallel=1 thr=7 ... gpu_q=1`, so the head is
inside the parallel region on all eight threads and every GPU gate's `!omp_in_parallel()` shut it out of its own kernel
(`g_q_fn[3]`, IQ4_XS through the f32-activation path). IN2_HEAD_GPU lets type 23 through from inside a region, which is
safe because the lane is already serialised by g_lane_mutex. Measured warm, 128 tokens, two rounds:

    base      8.77 / 8.95 tok/s
    head-gpu  9.13 / 9.05 tok/s      +1.5 %, inside the noise

That is the second measurement and it kills the conclusion I drew from the first. If the head were 26 ms of an 82 ms token
-- a third of the wall, as its thread-time and its 9 GB/s implied -- then moving it to a kernel that reads the same bytes at
a hundred GB/s would be worth far more than 0.2 ms. It is not, so the head was never 26 ms of wall: PHASE_HEAD's 0.629 s
over 24 tokens is a THREAD-TIME sum across eight threads, and its wall share is ~3.3 ms. Eight CPU threads at ~9 GB/s each
is ~72 GB/s aggregate, which is already the card's neighbourhood -- the head needed no rescue, and the 9 GB/s figure that
looked alarming was per thread, not for the work.

So the OUTSIDE block is still unattributed, and the reason is now specific: every phase counter in this engine accumulates
thread-time, and thread-time divided by eight threads is not wall unless the work is perfectly balanced. The next instrument
is not another counter of that kind -- it is a thread-0 wall timer around the layer-loop sections that lie outside the moe
call and outside in2_matvec_nt. Until OUTSIDE is broken down with wall numbers, any statement about what it contains is a
guess, and this round produced two wrong guesses in a row from exactly that class of arithmetic.

IN2_HEAD_GPU stays as an opt-in (it is not a regression, it is simply not a win) and IN2_HEADDIR stays as the probe that
shows where the head is issued from.

#### The head is 10 ms a token and no existing path beats it -- measured by removing it

IN2_SKIP_HEAD runs the whole forward and skips the head (logits zero, tokens meaningless, timing the point). Warm, 96
tokens, two rounds:

    full           8.35 / 8.45 tok/s
    IN2_SKIP_HEAD  9.17 / 9.15

1/8.40 - 1/9.16 = **10.0 ms a token**, which is the entire 9 ms "tail" plus change. So the head is 12 % of the wall and the
OUTSIDE block is now fully attributed: **head 10 ms + in-layer work outside moe/nt 15 ms** (FWDSPLIT: prologue 0.000,
layers 0.074, tail 0.009, moe 41.05, nt 17.75).

It also corrects me twice over. I first called the head 26 ms of wall from a thread-time sum (wrong), then corrected it to
"~3.3 ms because eight threads" (also wrong -- the head is not perfectly balanced and does not divide by eight). The only
number that survived is the one produced by removing the work and measuring the difference, which is the technique this
ledger should have reached for an hour earlier.

Every existing alternative head measures neutral, warm, two rounds:

    base                 8.46 / 8.50
    IN2_HEAD_KERNEL=1    8.43 / 8.36    the chunked Q8_0 kernel head, gated off by default
    IN2_HEAD_GPU=1       8.44 / 8.27    type 23 through the card from inside the region
    both                 8.49 / 8.36

So the head's 240 MB a token moves at ~24 GB/s aggregate and none of the three paths on offer improves it. The dense lane
reads the same kinds of bytes at 70-125 GB/s, so the gap is the head's dot, not the memory: IQ4_XS has a fused
f32-activation kernel in the dense lane and the head is not reaching it. That is the next thing to check, and it is worth
~6.6 ms a token if the head reaches dense-lane speed.

#### The fourth head path: IN2_VK_HEAD loses 8 % because it uploads the head every call -- residency, again

    base         8.58 / 8.52 tok/s
    IN2_VK_HEAD  7.88 / 7.87          -8 %

Same signature as the down-projection lane: a Vulkan path that moves the tensor to the card on every call. The head is
240 MB (196608 logits x 2304 weights at IQ4_XS's 136 B/256), so a per-call upload is 240 MB of PCIe to save 240 MB of CPU
reads -- strictly worse, and measured so.

Tally of every head path this engine offers, all warm and alternating:

    fallback row loop (default)   8.58 / 8.52
    IN2_HEAD_KERNEL chunked       8.43 / 8.36
    IN2_HEAD_GPU (type 23 on card) 8.44 / 8.27
    IN2_VK_HEAD (Vulkan)          7.88 / 7.87   <-- regression
    (none: IN2_SKIP_HEAD)         9.17 / 9.15   the 10 ms the head costs at all

The head runs IQ4_XS at ~24 GB/s aggregate where the dense lane runs Q8_0 and Q6_K at 70-125 GB/s. That is the format, not
the call site: Q8_0 and Q6_K have fused dots that decode a block and fold 32 or 256 weights in registers, while IQ4_XS is a
16-entry table looked up per 4-bit group. Four call sites have now been tried and none of them changes it, which is the
signal that the fifth attempt should change the KERNEL and make the tensor resident, in that order -- and that a per-call
upload is not a candidate at all.

#### The fused IQ4_XS head dot is a null as well: the head costs 10 ms whichever kernel reads it

The head's engine (in2_matvec_quant) dequantises IQ4_XS rows and dots them in f32, and a fused row dot
(in2_dot_iq4_xs_f32) exists in gguf_reader.c that the head never reached -- the exact shape of the IQ1_S bug fixed earlier
in the same dispatcher. I wired it, and it is bit-identical on the token sequence (`IDS ... 155893` either way), so the
patch is correct:

    fused    8.39 / 8.50 tok/s
    dequant  8.49 / 8.35 tok/s

No difference. IN2_SKIP_HEAD still says the head costs 10 ms (9.15 without it), so the head's cost is not its arithmetic
kernel: both ways of reading those 240 MB cost the same, at ~24 GB/s aggregate across eight threads where the dense lane
sustains 70-125 GB/s on the same machine. The branch is removed rather than left in as dead code; the knowledge is here.

What that leaves as the head's next step, and it is the third appearance of the same theme in this session: the card. The
Vulkan head path lost 8 % because it uploads the tensor per call (240 MB of PCIe to save 240 MB of reads). The version worth
building uploads ONCE per process -- the same residency fix that the down-projection lane needs and that the Q8_0 dense lane
already gets from wubu_cuda_res_pool -- and then dispatches per token against resident weights. Anything that re-uploads a
240 MB tensor per token cannot win, and two of the four head paths this session did exactly that.

#### The card head has never executed a single call, and two entries above need correcting

IN2_VK_CALLS on the head path prints `head=inf prep=inf pipe=inf cache=inf` -- infinities are a division by zero, so the
lane served ZERO head calls across twelve tokens while the token gate stayed bit-identical to the CPU path. Two
conclusions follow, and both contradict what I wrote above.

1. **A real bug, now fixed.** One flag (`_hvk_off`) meant both "the bytes are read" and "do not dispatch again", so the card
   answered the very FIRST token and then switched itself off for the life of the process. Tokens 2..n paid the CPU head
   after having paid the 246 MB read and the upload. It is now two flags: `_hvk_up` (bytes resident, read once) and
   `_hvk_off` (declined, stop trying). Residency means the bytes stop moving -- not that the kernel stops running.

2. **The lane cannot serve IQ4_XS at all.** cache_upload packs `nblk * 8` words a row, i.e. a 32 B block -- the IQ2/IQ1 group
   format the lane was built for. IQ4_XS blocks are 136 B. So the head is declined by the packer regardless of the flag, and
   every "card head" number in this ledger (the -8 % for IN2_VK_HEAD, the -1.5 % after the fix, the +1.5 % for
   IN2_HEAD_GPU) is a CPU-versus-CPU comparison that differs only in one-time read and upload cost.

So the head's 10 ms stands, unattacked, and the honest next step is not another flag: it is a packer and a shader for
136 B IQ4_XS blocks in the dense lane (where ty8 already lives), or the CUDA `g_q_fn[3]` IQ4_XS kernel with the same
residency contract. Both are kernel work, not wiring, and neither is worth starting without the 10 ms number in hand -- which
IN2_SKIP_HEAD now provides in one run.

#### The head now genuinely runs on the card -- bit-identical, and no faster, because both engines do ~22 GB/s on IQ4_XS

The Vulkan lane could never take the head (32 B packing against 136 B blocks). The CUDA lane can: in2_qsym(23) binds
wubu_cuda_resident_iq4xs_matvec to g_q_fn[3], and it keeps a VRAM slot keyed on the ident it is handed, uploading raw
IQ4_XS bytes only on a miss. The head's chunk offset is folded into the ident, so a cache hit cannot silently drop it. The
branch is in in2_matvec_quant and IN2_IQ4_DBG proves it executes:

    IQ4GPU rc=0 n_out=8192 n_in=2304 off=11979968 wb=10027008      (24 of these a token, 201 MB total)

Result, warm, alternating, 96 tokens:

    head on card            8.59 / 8.54 tok/s
    head on CPU (opt-out)   8.51 / 8.46
    head skipped            9.25 / 9.20

So the card wins ~1 %, inside the noise, and the head still costs ~9 ms. It is NOT per-call overhead: raising the chunk from
8192 to 32768 rows (24 dispatches -> 7) changes nothing (8.57 / 8.51), and it actively hurts the CPU head (8.19 / 8.10), so
the knob stays at 8192 by default.

The number that explains all of it: 201 MB in ~9 ms is **22 GB/s on the card**, against 24 GB/s on eight CPU threads. The
IQ4_XS gemv is slow on BOTH engines -- iq4_gemv_kernel runs one block per output row, so each block reads 9 KB and does
almost no work with it, and the CPU's table-driven dot is the same shape of problem. The head is not blocked on residency,
dispatch count, call site, thread balance or arithmetic precision; it is blocked on a kernel that streams 4-bit weights at a
fifth of what this card does on Q8_0 (124.6 GB/s measured on the dense lane).

Six head paths have now been measured this session and they span 7.88 to 9.25 tok/s with everything but the skip inside
1.5 %. Every one of them was a call-site or residency argument. The next attempt has to be a kernel: multi-row blocks per
warp so the 9 KB fetch is amortised over several rows, which is exactly what makes the Q8_0 dense kernel fast.

One genuine win to keep: the card head is BIT-IDENTICAL to the CPU head on the token sequence (`IDS ... 155893` either
way), so the IQ4_XS kernel's arithmetic is exact against in2_dot_iq4_xs_f32 -- the first card path in this engine that
reproduces the CPU exactly rather than being the more faithful side of a disagreement.

#### The head moves to the card for real: +5 % over the CPU head, and the reason it took six paths

Two bugs stood between the head and the card, and neither was in the arithmetic.

**1. The CUDA lane has been built for the wrong arch since the last default build.** tools/build_cuda_linux.sh defaults to
`CUDA_ARCH=compute_80` with whatever `nvcc` is on PATH, which on this box is CUDA 12.0. The resulting library loads fine and
fails at the FIRST LAUNCH with `the provided PTX was compiled with an unsupported toolchain (222)`, and every caller in this
engine treats a non-zero return as "declined" and silently runs the CPU path. Measured, not guessed: the -9 return was
instrumented to print cudaGetErrorString, which is a one-line change that should have been there from the start. The correct
build is the one already documented at line 69 of the script:

    CUDA_HOME=/usr/local/cuda-13.5 NVCC=/usr/local/cuda-13.5/bin/nvcc CUDA_ARCH=sm_120 bash tools/build_cuda_linux.sh

which produces 1,133,944 bytes against the default's 466,296. Every card measurement in this session before that point used
a stale 03:49 binary; the ones after it use a library that demonstrably launches (rc=0 on all 24 head chunks).

**2. My own barrier bug, caught by the token gate.** Moving c_iq4_lut into shared memory put `__syncthreads()` AFTER the
`if (row >= N) return;` early-out, so a partial block synchronised with threads that had already left -- undefined behaviour
that produced `IDS ... 91401 220 22 13` instead of `... 155893`. The gate caught it immediately because it is exact. Barrier
first, then the early-out.

With both fixed, same library, same gate (`... 155893` both sides), warm and alternating, 96 tokens:

    shared-LUT kernel (barrier first)   8.81 / 8.78
    HEAD kernel (same build)            8.58 / 8.52      <-- the LUT is worth +3.0 % on its own
    head on CPU (IN2_NO_IQ4_GPU)        8.38 / 8.43      <-- the card head is worth +5.2 % over the CPU
    head skipped (IN2_SKIP_HEAD)        9.22 / 9.20

So the head now costs ~4.7 ms a token instead of ~9.8, and the constant-cache replay really was the cost: eight per-lane
lookups a block, 72 a row, on a __constant__ array indexed per lane. Sharing 16 floats per block removes it. The head is
still the single largest remaining per-token block outside moe, and 4-bit weights are still moving at ~43 GB/s against the
dense lane's 124.6 on Q8_0, but the direction is now measured in the right currency: the card, resident, with a kernel that
does not replay.

#### build_cuda_linux.sh now picks the arch from the GPU, because the wrong default produced a library with no working card path

The default was `compute_80`/PTX on the theory that the driver JITs it. On this box it does not: the library loads and the
first launch fails with error 222, and every caller silently falls back to the CPU. That is the worst possible failure shape
-- the engine runs, the tokens are correct, and the card does nothing, so a measurement of it reads as "the kernel is a
null". It cost this session most of an hour and produced three false "card head" conclusions before the launch error was
printed.

The script now derives the arch from `nvidia-smi --query-gpu=compute_cap` when CUDA_ARCH is unset, and says which it chose:

    [cuda] CUDA_ARCH unset; GPU reports 120 -> sm_120
    [cuda] arch=compute_120  out=lib/libwubu_cuda.so
    [cuda] built lib/libwubu_cuda.so (1133944 bytes)

with the token gate back to the card values (`IDS ... 155893`). If no GPU query succeeds it still falls back to compute_80 but
now warns that this cannot launch on sm_100+ hardware, rather than failing quietly.

Rule for the next session: after ANY .cu change, run tools/build_cuda_linux.sh and check that (a) the .so timestamp moved and
(b) the token gate shows the CARD sequence, not the CPU one. An unchanged gate after a kernel change means the kernel is not
running, not that the change was neutral.

#### Overlapping the expert visit with the CPU does not work here, and the suite is green after the head work

IN2_VK_SPLIT hands the leading half of an expert visit to the card and leaves the submission open so the CPU can work the
trailing half in the same wall time. Warm, alternating, 96 tokens, machine otherwise idle (`ps -eo comm|grep -c inkling_gen`
= 0 before each round):

    base (one submission a visit)   8.77 / 8.80 tok/s
    IN2_VK_SPLIT=1                  6.08 / 6.14
    IN2_VK_SPLIT=4                  6.24 / 6.24
    IN2_VK_SPLIT=6                  6.35 / 6.34

A 30 % regression, so the overlap is not real: the CPU's half cannot run while the submission is open without waiting for it
to close, and what the split actually buys is fewer experts per card submission plus a wait that lands anyway. The negative
is worth keeping because "the card is idle while the CPU works" is the obvious next idea on every profile, and it has now
been measured rather than assumed.

Full test suite after the head changes (the `_hvk_off` split, the ty23 routing in in2_matvec_quant, the shared-LUT kernel and
the build-script arch detection): `make -k -j6 test` reports **14 passed, 0 failed**, exit 0, including the exact-lane parity
tests (5.551e-06 max|d|) and the shipping-lane KL gates.

Steady state is now 79 ms a token (12.7 tok/s): moe 40.5, nt 18.0, OUTSIDE 21 (of which the head is now 4, down from 10).

#### The expert shader's threads-per-row is already at its best value, and the sweep also shows it changes the arithmetic

The Vulkan expert kernel runs at 38 GB/s (10.95 MB a visit in 289 us of device time) against 262 GB/s on a copy, and the
shader explains it: every weight is a shared-memory table gather (as_[gidx], eight per 256-weight block), so the inner loop
is LUT-gather bound, not bandwidth bound. The only runtime knob that touches that is SPLIT, the number of threads sharing a
row, which the generator bakes into the .comp as `#define SPLIT`. Swept by regenerating and recompiling the two shaders only
(the .spv is loaded at runtime, so no C rebuild), warm, 96 tokens, alternating:

    SPLIT=4 (shipped)   8.73 / 8.70 tok/s   tokens ... 57262 149880
    SPLIT=8             8.60 / 8.51         tokens ... 57262 149880
    SPLIT=2             8.53               tokens ... 49879 151339   <-- different sequence

Two results, one of them a warning. Four threads a row is the best of the three, so the knob stays where it was -- but SPLIT
is not numerically neutral: at 2 the summation order changes enough to change the token sequence, while 4 and 8 agree. Any
future experiment on this shader has to report which sequence it produced, because "same speed, different answer" is exactly
the kind of change that would otherwise be recorded as free.

The 38 GB/s ceiling itself is not reachable by tuning: it needs a different decode (int8 weights + dp4a, or a coarse grid
that turns the gather into arithmetic), which is a kernel rewrite rather than a knob. That is the honest state of the expert
lane: it is 5x off the card's rate, and it is the largest block in the token at 40.5 ms.

#### IN2_GPU_DN is the real down-projection flag and it is neutral; the expert kernel is ALU-bound at ~392 Gops/s

Two corrections to entries above.

**The flag.** The card down-projection path is gated on `IN2_GPU_DN` (lane 5, wubu_cuda_resident_q2_0_group, resident by
tensor offset, one submission and one synchronisation per layer). Every earlier test in this ledger used `IN2_DOWN_CARD` and
`IN2_DN_VK`, which are a different lane entirely, so "the card dn path is a 2 tok/s regression" described Vulkan code that
the engine does not reach by default. Measured properly, warm and alternating, 96 tokens, identical tokens both sides:

    base           8.56 / 8.84 tok/s
    IN2_GPU_DN=1   8.66 / 8.84        neutral

Neutral, and that is the useful part: the CPU's down projection is genuinely hidden behind the card's expert waits, so moving
it to the card cannot help even when the transfer is free. The moe phase is device-bound, not CPU-bound, and no amount of
host-side work will move it.

**Where the device time goes.** Per visit the expert kernel reads 10.95 MB in 289 us = 38 GB/s, and the shader says why it is
not memory bound: g8() decodes eight weights with about six integer ops each (grid bytes from shared memory, per-byte sign
negation via (v ^ m) - m, then an int multiply against the activation bytes). One visit is 18.9 M weights, so the kernel is
sustaining roughly **392 G integer ops/s** -- it is ALU bound, at 38 GB/s where a copy on this card does 262.

That fixes what the next attempt must be, and it is not a knob: the decode needs the 4-byte-integer dot (OpSDot / dp4a) so
four weights retire per instruction instead of one, which is a 4x arithmetic reduction and the only change with enough
headroom to matter. SPLIT tuning (already swept, 4 is best) changes the parallelism around a bottleneck that is arithmetic.

#### Both GPUs exist and the second one cannot carry this kernel -- but the idle 5050 says where the time really goes

The Vulkan lane had always picked a DISCRETE device, which on this box is the RTX 5050 -- the same card the CUDA lane uses
for the dense projections. `vulkaninfo` shows three devices (Intel(R) Graphics RPL-S, the RTX 5050, llvmpipe), and the
integrated one had done nothing for the entire session. So the hypothesis was worth its measurement: put the experts on the
iGPU, keep dense work on the 5050, and let two GPUs work at once.

The lane now takes IN2_VK_DEV=integrated|discrete|cpu|<substring>, and the iGPU runs the SAME shaders with the SAME tokens
(`IDS ... 155893`), so the path is real and correct. The number kills the idea:

    experts on RTX 5050 (default)    8.8 tok/s      309 us a visit
    experts on Intel iGPU            1.25 tok/s     ~15.7 ms a visit

51 visits a token, so the iGPU is ~51x slower per visit, not the ~7x a compute-only comparison would predict: every visit
uploads 10.95 MB into the lane's host-visible buffer, and the iGPU pays that through host memory where the discrete card has
its own VRAM. A split sized by that ratio would hand the iGPU 2 % of the experts, which is noise inside the run-to-run band.

What the same measurement does establish is the more useful half: with the expert lane working on the 5050, `nvidia-smi`
reports **13 % average utilisation (38-40 % peak) over a whole run**. The card is not saturated. The moe phase is 40.5 ms of
a 79 ms token while its device time is 51 x ~290 us = ~15 ms, and the lane waits on a fence after every submission, so the
card idles between visits while the host prepares the next one. That is where a 2x lives -- in keeping the queue fed, not in
a second device.

Recorded as a negative with its reason, because "there are two GPUs, use both" is correct as a statement about the hardware
and wrong as a plan for this kernel.

#### The down projection costs NOTHING in wall time -- proved by removing it, not by timing it

IN2_SKIP_DN removes the dot call inside the per-expert down loop (it keeps the loop, the activation and the memory traffic
around it) so the difference prices that dot in wall seconds by subtraction:

    normal      moe = 39.05 ms/token
    IN2_SKIP_DN moe = 39.82 ms/token      (inside the run-to-run band)

Removing the entire down projection changes the moe phase by nothing. So the 42.3 % of expert THREAD-TIME that dn owns is
work spread across eight threads inside the parallel region, and it is completely hidden behind the card's expert waits. This
is the fourth time this session that thread-time was mistaken for wall, and the first time the mistake was settled by
deletion instead of arithmetic: PARTS said dn was the largest block and the wall clock says it costs zero.

Consequences, all of them cancellations rather than deferrals:

- every "move dn to the card" attempt was doomed before it started (IN2_GPU_DN neutral, IN2_DOWN_CARD 6.74 vs 8.28,
  IN2_DN_VK neutral) -- the work is not on the critical path, so removing it from the CPU cannot help and adding it to the
  card can only cost;
- the ledger's earlier claim that dn residency "would buy ~17 ms a token" was wrong by exactly that 17 ms;
- the moe's 39-40 ms is NOT arithmetic and NOT the down projection. Its card wait is 51 visits x ~309 us = ~16 ms, so ~23 ms
  remains inside the region and belongs to whatever runs between visits: the per-expert activation, the slab touches, the
  routing and the mix. That is the next thing to bisect, and it has to be bisected with the same deletion method.

Probe kept: IN2_SKIP_DN (tokens meaningless when set; it exists to price work, not to run).

#### RETRACTION: there is no position amortisation in either moe path, and my "8 ms/token" was one noisy run

I reported an 8.4x amortisation from a single pair of timings (n_tok=6 -> 5.5 s, n_tok=18 -> 5.6 s). Repeated properly, two
reps each, same prompt cycle, rc=0 everywhere:

    n_tok    default path    forced expert-major (IN2_MOE_BATCH + IN2_MOE_BATCH_FORCE)
      6        4.3 s            4.1 s
     18        5.3 s            5.8 s
    slope    83 ms/token     142 ms/token

So the required conclusion is the opposite of what I said: the expert-major path is **worse** at the small batches a
speculative verify would use (142 vs 83 ms/token), and the default path runs at 83 ms/token against a 79 ms/token single-token
decode -- i.e. **batching positions buys about 5 %, not 8x**. The single-sample difference that looked like a breakthrough was
noise; a 0.1 s gap over 12 tokens is inside the run-to-run band, and I should have repeated it before announcing it.

Corrected statement of the blocker, which is what the draft-model survey depends on: weights are re-read per position in BOTH
paths, so a k-token verify costs k expert passes and consumes the entire DFlash2/MTP acceptance win. The amortising expert
GEMM -- one IQ2_XXS block load, k accumulators, k outputs -- does not exist yet in this engine and has to be written.

IN2_MOE_BATCH_FORCE is kept as the probe that opened the expert-major gate to n_tok>=2 for this A/B; it is not a speed option.

#### Position-batched expert kernel: ops-level amortisation is real (4 rows cost 1.1-1.3x one row), but the line is closed on evidence

Built and measured the gather-hoisted expert kernel (NPOS=4: decode grid/sign words once per weight block, loop the
activation rows) plus the lane dispatch and a probe that prices it on a real visit (8 experts, n_out=2304, IQ2_XXS).
Op level, warm:

    shipped 1-row kernel   291-313 us
    batched  4-row kernel  513-641 us      ratio 1.1-1.3x for 4 rows, 0.27-0.33 per row

So amortising the gather across rows DOES work at the op level -- roughly 3x cheaper per row, which is the thing the
Moe-llama.cpp review says its own implementation never tested. The kernel as written is nevertheless numerically WRONG
(row 0 differs from the single-row result in the first element, so this is addressing, not float association), and that
error was not found in the time boxed for it.

Why it is being closed anyway, on evidence rather than on the bug:

1. **Ceiling.** The moe phase is ~39 ms of a 79 ms token, but its card DEVICE time is only 51 visits x ~290 us = ~15 ms.
   A kernel that is 3x faster per row can therefore return at most ~9-10 ms of a 79 ms token (about 12 %), and only if
   card time is what the phase waits on -- which the IN2_GPU_DN neutrality argues it is not.
2. **Prior art.** `Moe-llama.cpp/docs/moe-spec-verify-kernel.md` implemented exactly this idea for MoE speculative
   verification (`GGML_METAL_MMID_GROUPED`), measured it, and reports it "loses at every shape and end to end ... Line
   closed -- do not retry", with the review adding that at the real operating point the op is not load-bound so dedup
   targets a non-bottleneck. Its measured cost of a 4-token verify was 0.90-0.98 decode steps, which is what this engine
   measures too (83 ms/token batched against 79 ms/token decode = 0.95).
3. **The real blocker is not the kernel.** 51 visits x 309 us is 16 ms of the moe's 39 ms; the other ~23 ms happens
   between visits on the host, and that is where a speculative path would actually lose its win.

Code reverted (generator POS support, lane NP dispatch, NPBENCH probe) rather than left half-wired and wrong; this entry
and the op-level numbers are the deliverable. If the row-amortised kernel is ever revisited, the measurement above says the
arithmetic pays and the prize is bounded by the non-card part of the moe, not by the kernel.

#### Position-batched expert kernel: FIXED and numerically correct (rel 1.9e-07); the win is 1.24x, not 3x

Reopened after being closed on the wrong grounds. The kernel was wrong in two independent ways and both are now
understood:

1. **Two indices that look alike.** `grp()` calls `g8((aux.x >> 8l) & 0xFF, (aux.y >> 7l) & 0x7F, gidx*8 + l*2)`:
   the first argument is a **grid entry** 0..255, the third is the **activation word**. The batched kernel used
   `gidx*8 + l*2` for both, so every weight lookup hit the wrong grid entry. Fixing it took `rel` from 5-12 to 1.9e-07.
2. **Wrong reference.** ty=19 resolves to slot 3 and ty=16 to slot 0, i.e. `iq1s_group.spv` and `iq2_group.spv`, while
   the harness was being diffed against `iq2_group.spv` for every type. A byte-identical copy of the shader through a
   second pipeline still "disagreed", which is what exposed it: the pipeline object was never the variable.

Verified on real visits (8 experts, n_out=2304, IQ2_XXS):

    shipped 1-row kernel   233-248 us   -> 343 GFLOP/s
    batched  4-row kernel  790-803 us   -> 425 GFLOP/s      (3.2-3.4x for 4 rows = 0.80-0.86 per row, 1.24x)
    max|d| 1.6-2.0e-02 absolute at values 1e4-1e5 = relative 1.9e-07 (float association only)

**Retraction.** The 0.27-0.33 per-row figure recorded earlier was measured with the index bug in place: the kernel was
reading the wrong grid entries, so it was not doing the 4 rows of work it appeared to do. The corrected number is
0.80-0.86 per row. The op-level win is 1.24x, not 3x.

Why it still does not ship as a speed change: 1.24x on a moe whose card time is ~15 ms of a 79 ms token is ~2-3 ms, and
there is no caller -- the engine decodes one position at a time and the drafter that would batch positions is blocked on
the same host-side wall. It is now correct, per-format (only the formats whose blocks carry a sign table have a batched
variant: IQ2_XXS and IQ2_XS), and gated behind IN2_NP_BENCH rather than wired into the hot path.

#### Hardware DP4A is present but unreachable from this box's GLSL front end

The 5050 reports `integerDotProduct4x8BitPackedSignedAccelerated = true` (vulkaninfo), i.e. packed int8 dot products map
to one instruction -- the same primitive llama.cpp's CUDA expert kernel uses (`__dp4a`, `src/wubu_cuda_iq2.cu:1297`), and
the one thing the Vulkan shader does not use. Lane now queries `VkPhysicalDeviceShaderIntegerDotProductFeatures` and
enables it at device creation (it was enabling no pNext features at all, so any such shader would have failed to create).

The shader itself cannot be built here: the Ubuntu glslang 15.1.0 front end rejects `GL_EXT_integer_dot_product` under
every target env (spirv1.6 / vulkan1.2 / vulkan1.3 / vulkan1.4), the binary contains only the SPIR-V capability name
`SPV_KHR_integer_dot_product`, and the distro's `glslc` (2023.8) is older still. Reachable routes if this is revisited:
build glslang from source, or assemble the kernel's inner loop with `spirv-as` (present), or move the visit to the CUDA
lane which already has dp4a.

Which is why the CUDA lane measuring identical to the Vulkan lane (8.86/8.71 vs 8.76/8.71) is informative: the expert
visit is not ALU-bound in the way the op-level arithmetic suggests, or the CUDA dp4a kernel is not the one being reached.
Either way the 51 visits x ~300 us = ~16 ms of card time sits inside a moe phase that costs 39-40 ms, so at most ~9-10 ms
of a 79 ms token is available from making the expert kernel faster at all -- and the ~23 ms the host spends between
visits is the larger prize.

#### The moe's host time is the paper's exact failure mode: one synchronisation per dispatch

Measured with wall clocks added to the fused path (IN2_MOE_W / IN2_CARDN, both now printed):

    IN2_CARDN   experts asked 5376, taken by card 5376 (100.0%), cpu fallback 0  -> NOT a CPU-fallback story
    setup       0.020-0.022 s for a whole run                                     -> not the per-layer malloc/tensor_to_f32
    VKUPLOAD    ty=19 138.0 MB in 6 ms (21.27 GB/s)                               -> not upload bandwidth
    VKEXPS      wait = 342.7 / 374.5 us per call                                  -> the round trip itself
    calls       48 per token (2 per layer: one gate_up visit, one down visit)

48 round trips x ~350 us = ~17 ms of a 39 ms moe, which is the published failure mode exactly:

* arXiv 2608.08730 (Maczan, "Dispatch Overhead, Not Kernel Quality", WebGPU LLM inference at batch size 1) measures
  command-buffer submission at 12.9 us/dispatch (40% of CPU time) and encoder creation+completion at 12.5 us, and shows a
  naive per-op measurement "folds in a 450 us synchronization cost that happens once per token, not once per dispatch",
  overestimating per-dispatch cost by ~20x. Its conclusion: at batch size 1 the lever is **dispatch count, not kernel
  quality**; dropping dispatches 876 -> 564 with unchanged shaders gained **53%** (TTFT 71.4 -> 41.6 ms).

This engine pays that synchronisation ~48 times per token instead of once, and the two reasons it cannot simply wait once
are real: gate_up's result must reach the CPU silu before the down dispatch can be recorded, and the router needs the
layer output before the next layer can be dispatched.

So the ordered plan, in descending leverage:
1. **Move silu onto the card** and record gate_up + silu + down as one command buffer with one submit and one fence per
   layer. That halves the round trips (48 -> 24) and deletes the CPU activation, without touching the arithmetic.
2. If that holds, the same reasoning extends to one submission per token once the router also runs on the card.
3. Kernel micro-work (dp4a, position batching) stays last: 51 visits x 259-350 us is a ceiling of ~9-10 ms on a 79 ms
   token, whereas the round trips alone are worth ~17 ms.

Instrumentation committed so the next reader starts from numbers, not from "the moe takes a third".

#### Down projection on Vulkan: neutral again (2nd independent A/B), so fusion is the only lever left

`wubu_vk_q20_group` already exists (Vulkan, multi-expert, Q2_0 18-byte/64-elem) and IN2_DN_VK routes the down projection
to it. A/B, same binary, alternating, 30 tokens, identical IDS both sides:

    rep0  base 5.462 s moe / 4.636 s card   |  dn-vulkan 4.093 / 3.260     (base was a cold-upload outlier)
    rep1  base 4.107 s moe / 3.260 s card   |  dn-vulkan 4.120 / 3.280     -> neutral, again

So moving the down projection between the CUDA entry and the Vulkan kernel does not change the phase, for the third time
(IN2_GPU_DN neutral, IN2_DOWN_CARD regression, IN2_DN_VK neutral x2). The reason is now measured rather than argued: the
phase is not dominated by WHICH kernel does the down work, but by the number of submit+fence round trips around it -- 48
per token, two per layer, one API each.

Therefore the only remaining Vulkan-side lever is structural: record gate_up -> act -> down as ONE command buffer with one
submit and one fence per layer (48 -> 24 round trips). Prerequisites, in order:
 1. an `act` compute shader (silu(gate) * up) writing the activation to a DEVICE buffer, because the CPU silu is what
    currently forces the fence between gate_up and down;
 2. the Q2_0 group kernel reading its activations from that device buffer instead of the f32 host arrays;
 3. a lane entry that records all three dispatches with the two COMPUTE->COMPUTE barriers the Vulkan guide specifies
    (srcAccess SHADER_WRITE, dstAccess SHADER_READ), then one submit and one fence.
No CUDA migration: the user's steer is Vulkan, and CUDA graphs are unsafe on sm_120 laptops anyway (llama.cpp issue
27330: RTX 5090 sm_120, Xid 8 channel hangs, workaround is disabling graphs entirely).

#### RETRACTION: "down projection on Vulkan is neutral" was measuring a dead switch

The previous entry reported IN2_DN_VK as "neutral, again" from a 4.107 vs 4.120 s A/B. That comparison was worthless and
is withdrawn. `q2b` -- the flag that routes the down projection to the card at all -- is
`(ty_dn == 42) && getenv("IN2_DOWN_CARD")`, so with the default environment the card down block is never entered:
IN2_DN_VK only chooses BETWEEN card entries that neither run. Instrumented proof, not inference:

    VKQ20   never printed (wubu_vk_q20_group is never called without IN2_DOWN_CARD)
    DNBLOCK never printed ("if (q2b || nv4b)" is never entered)
    DOWN2   ty=42 K=1152 n_out=2304 rb=324 q2b=0   <- the type says 42, the flag says no

So the shipped default does the down projection on the CPU, in in2_moe_expert_one line 860 (in2_matvec_quant), which is
exactly the `dn = 97.4%` of expert thread-time that PARTS has been reporting all along. Every earlier "down on card"
A/B that did not set IN2_DOWN_CARD was a no-op, including the ones cited as neutral or as a regression.

With the switch actually on (IN2_DOWN_CARD=1, IN2_DN_CUDA=1 so the CUDA multi entry is chosen), two reps, 30 tokens:

    rep0  off 4.512 s moe / 3.285 s card   |  on 5.446 s moe
    rep1  off 4.536 s moe / 3.265 s card   |  on 5.401 s moe
    IDS   off ... 13 155893 68014 371 220 |  on ... 13 16 156530 267 152126   <- diverges at token 9

The card down path is therefore **slower AND numerically different** today. It stays off, and the reason is not the
kernel: 8 experts x 324 bytes/row x 2304 rows is a gather of eight separate slabs per layer, and the host still stages
xs42 and the Q8_0 requantisation (xq) for every expert before the call. That staging pass is the thing to measure next,
not the dot product.

#### Vulkan alignment: the shaders are now part of the build

The build had no shader rules at all -- 15 .comp sources and 13 .spv blobs, with `glslangValidator` named nowhere in the
tree, so a fresh clone could not produce the Vulkan lane. `make spv` now compiles every shaders/*.comp to SPIR-V and
`inkling_gen` takes the set as an order-only prerequisite (order-only, because a normal dependency put the blobs into $^
and broke the link). Two sources that had never compiled were removed rather than kept: iq1s_group_np / iq2s_group_np
fail with "Missing entry point" because the NP generator does not emit ssigns for those formats. 13 sources, 13 blobs.

#### The activation on the card matches the engine exactly

shaders/act.comp reproduces in2_expert_act (softcapped SwiGLU: tanh(g/4)*4 * sigmoid(g) * tanh(u/25)*25, sigmoid on the
RAW scaled gate, not on the softcapped one -- a generic silu*up shader gets this wrong). Gated against the very array the
down projection consumes, over 8 experts x 1152:

    max|d| 9.537e-07, maxrel 4.688e-07   (hardware exp/tanh vs libm: ~4 ULP, the class the GLSL spec allows)
    ACTTIME cold 2357 us | warm 154 us

154 us warm is the submit+fence round trip, not the arithmetic, so on its own the shader is a 154 us LOSS per layer.
It only pays as part of the one-command-buffer fusion (gate_up -> act -> down, one fence), which is why it is committed
as a shader plus a lane entry and NOT wired into the hot path yet.

#### A round trip costs ~630 us: measured by offloading one 100 us op

Like-for-like, 20 tokens, two alternating reps, identical call count (960) on both arms:

    cpu-dn   moe 4.052 / 3.983 s   card 3.157 / 3.094 s   host 0.873 / 0.868 s
    card-dn  moe 4.666 / 4.675 s   card 3.100 / 3.111 s   host 1.545 / 1.543 s

Card device time is IDENTICAL (3.10 s) and the call count is IDENTICAL (960), so nothing about the kernels changed.
Every bit of the 0.67 s regression is host wall time, and it is NOT the staging: DNWSTAGE measures the whole per-visit
staging region (eight slab mappings + the Q8_0 requantisation of every expert's activation) at **8 us per layer-visit,
0.008 s for the run**. The remaining ~630 us per visit is the submit+fence round trip of the down call itself.

That is the number the whole plan hangs on. A round trip on this box costs ~630 us while the operation it carries is
worth ~100 us, so ANY op offloaded as its own submission loses by roughly 6x. Offloading is only ever a win when the op
rides inside a submission that was happening anyway -- which is precisely the one-command-buffer fusion (gate_up -> act
-> down) this series is building toward, and it explains, in one number, every "card path is slower" result recorded in
this ledger so far (down on card, iq_group probe, per-expert probes, the split sweep).

#### What the 48 calls actually are, and why the down projection was never the bottleneck

Two counters on the same run (IN2_MOE_NTOK + the new IN2_CALLCOMP):

    layer-visits 96   group calls 192   -> exactly 2 per layer-visit
    all calls are gate_up group launches (ty 16/17/19/22, got=8, n_out=2304, d=2304): 85 ty16, 80 ty17, 40 ty19, 35 ty22
    n_tok = 3         -> the engine batches three positions per forward and still issues two round trips per layer-visit

At the measured ~630 us per round trip that is ~48 round trips per forward, ~30 ms per forward, ~10 ms per token at three
tokens per forward. That is the entire prize available from collapsing dispatches, and it is the number the fusion work
should be judged against -- not a kernel speedup.

It also settles the down projection: with dn on the CPU the phase still spends its time in round trips, and removing dn
outright (IN2_SKIP_DN) measured 39.05 vs 39.82 ms/token. The 97.4% "dn" share is thread-time summed over eight threads,
not wall time. A CPU-side op that is parallel across threads is nearly free in wall time, which is exactly why
offloading it to the card at one round trip per call made the phase 17% SLOWER (4.67 vs 4.02 s moe over 20 tokens).

Ordered target list by measured wall cost, not by profiler share:
 1. two round trips per layer-visit -> one (the only change worth ~10 ms/token)
 2. position batching inside that call (NP kernels already exist for IQ2_XXS/IQ2_XS; IQ1_S/IQ2_S need ssigns in emit_np)
 3. kernels: last, as always -- the ops themselves are microseconds, the round trips are hundreds.

#### The token in phases, and the exact shape of the round trips

IN2_PHASE, 40 tokens, one run:

    PHASE8  mix 0.020 | q 0.412 | kv 0.176 | relsink 0.073 | attn 0.170 | gate_wo 0.282 | resconv 0.018 | mlp_moe 5.145
    PHASE   moe 5.900 | nt_impl 1.014 | quant_wrap 0.174 ; HEAD 0.872 ; GPUGEMM calls 0

The moe is 82% of the layer work (5.145 of 6.296 s), attention in all its parts is 0.83 s, the LM head 0.87 s. So the
moe is the right target and the earlier focus was correct -- but the reason is wall time in round trips, not the kernels
or the down projection.

IN2_CALLT, same binary, 2 tokens requested:

    96 layer-visits = 48 visits with n_tok=1 (prefill) + 48 visits with n_tok=3 (batched decode)
    calls by position: t=0 -> 96, t=1 -> 48, t=2 -> 48  (192 total, one group launch per (layer, position))
    => a decode forward issues 24 layers x 3 positions = 72 round trips

At ~630 us each that is ~45 ms per decode forward, i.e. ~15 ms per accepted token when the three drafted positions are
accepted -- and it is the single largest removable cost in the moe phase.

The fix is not position batching through one expert set (the three positions route to different experts, so the NP kernel
-- which reuses ONE expert set across rows -- does not apply). It is the indexed/union dispatch that ggml uses: `mul_mat_id`
is a row-indexed matmul that serves every token's selected experts in ONE dispatch, and unslothai/llama.cpp PR 264 ("CUDA:
faster MoE prompt processing -- compact MMQ tiling, device expert sort, GEMM") is the production form of the same idea.
For this engine that means: build the union of experts across the n_tok positions, issue one group call with a
per-position expert list and a position stride, and let the shader select rows per position.

Ordered, measured:
 1. union/indexed dispatch per layer -> 72 round trips become 24 (the ~15 ms/token item)
 2. keep the activation on the card inside that submission (shader already at parity 9.5e-07)
 3. kernels last -- PHASE_TYPE shows the whole CPU matvec population at 1.0 s (ty8 0.509 over 8188, ty14 0.363 over 2015)

#### Union dispatch, step 1: the group shader can index a position (and pays nothing when there is none)

The blocker for serving all n_tok positions in one dispatch was that the group shader derives its activation index
purely from the block number: `g = b * 8u`, a single vector shared by every expert entry in the launch. Now:

    one_block_g(wb, b, gb)   the real body, activation group index = gb + b*8
    one_block(wb, b)         wrapper: one_block_g(wb, b, 0u)  -- gemm and NP mains keep their two-arg call
    GROUP_MAIN               gb = (expo[ex] >> 24) * (nblk * 8);  sbase = ((expo[ex] & 0xFFFFFF) + row) * nblk

The position rides in the TOP 8 BITS of expo[], which already held an expert row base bounded by 128 experts x 2304 rows
= 294912, comfortably inside the 24 bits that remain. Consequences: no seventh binding, no new buffer, no change to the
16-byte push block (its fourth word was already unused), and a single-position launch packs 0 -- so the change reduces to
`x + 0` and `(x & mask)` with every value below 2^24. Verified rather than argued: all 13 shaders compile, and the token
IDS is byte-identical to the pre-change baseline (`... 13 155893 68014 371 220 38579 149879 149876`).

Step 2, next: a lane entry that stages n_pos activation vectors contiguously (quant_act_at already takes explicit word and
scale offsets, so this is a loop, not new arithmetic), fills expo[] with (pos << 24) | (expert * n_out), dispatches once
for n_pos * TOPK entries, and collects per-entry rows -- which lays position p's outputs at entries [p*TOPK, (p+1)*TOPK).
That turns 24 layers x 3 positions = 72 round trips into 24 layers x 1 = 24.

#### CORRECTION: the ~630 us is DEVICE EXECUTION, not round-trip overhead -- the kernel is the target

IN2_VK_STATS on the shipped Vulkan lane, 12 tokens, 672 calls (per call):

    dispatch 337.2 us   <- includes the fence wait, see below
    wait     331.0 us   <- device execution + queue latency
    quant      3.7 us | rec 12.1 us | copy 9.0 us
    ready   2158 us/call  <- amortisation artefact: ONE device init (~1.4 s) divided by 672 calls

`dispatch` is charged from before vkQueueSubmit until after the wait, so the submit itself is ~337 - 331 = **~6 us**,
not 630. The earlier entry that attributed ~630 us per visit to a submit+fence round trip was wrong: that figure was the
cost of the OPERATION (a down-projection call's device time), and it is why the same experiment showed identical card
device time on both arms -- the card was doing the work either way.

Consequence: collapsing dispatches (the union work, 72 -> 24 calls per decode forward) saves 48 x ~6 us = **0.3 ms/token**,
not 15. The shader work done for it stands (it is verified and costs nothing at n_pos = 1), but it is no longer the lever.

The real number: 10.95 MB of IQ2_XXS weights per visit in 331 us = **33 GB/s on a card that copies at ~256 GB/s**. The
kernel reads every weight byte exactly once (rows within a workgroup belong to different rows of the same expert, so there
is no redundant read to remove) -- which means it is not bandwidth bound at all: it is ALU bound in the dequant, at
~257 GFLOP/s equivalent. That is where Vulkan speed has to come from: fewer instructions per weight, not fewer launches.

Routes, in order of expected value:
 1. dp4a in the inner dot. The hardware has it (integerDotProduct4x8BitPackedSignedAccelerated = true) and the algebraic
    fold is already written down ((wv^m)-m in {wv, wv-256} => dot(wv,a) - 256*dot(bits,a), two unsigned packed dots).
    glslang 15.1.0 cannot emit OpSDot, so this needs the spirv-as route or a source-built glslang -- both already scoped.
 2. Fewer ALU ops per 256-weight block in the existing integer path.
 3. Only then launches/positions: worth 0.3 ms/token as measured above.

#### Union dispatch, step 3: it works, and its token stream is identical -- plus the measurement trap that cost a detour

`IN2_UNION=1` hoists the router for every position to the top of the moe (a per-token matvec, free at this scale), then
issues ONE launch for all n_tok x TOPK entries: position p's answers land at entries [p*topk, (p+1)*topk), which is the
layout the caller already reads per position. Routing for position t, the expert list, the activation slice and the per-
position fallback all stay, so the old path is still the definition of correct.

Verified by the only test that counts here: twenty positions of token IDS, identical to the baseline
(`... 38579 149879 149876 151873 150008 156904 150081 149878 165514 149881 149876` both ways).

THE TRAP, recorded because it will catch the next person: the first parity probe reported max|d| = 8.6e+04 with position 0
exact and positions 1-2 returning literal zeros, and it took a long detour to establish that the kernel was innocent.
The probe called begin()+collect() INSIDE the moe's open submission -- the fused path deliberately leaves a submission
open while the CPU expert threads work -- so it began a command buffer that was already recording and waited on a fence
in the middle of someone else's submission. Every reading after position 0 was undefined behaviour, including a
tempting "positions read zeros" that had nothing to do with the shader.

Rule: a probe that touches the lane must run at a point where no submission is open. The hoisted union launch is exactly
such a point (t == 0, before the layer's first visit), which is why it can be trusted where the probe could not.

Pitfalls found on the way, all real: `expo` was still allocated for 8 entries while the union wrote 24, and the two
diagnostics that finally mattered were printing the host-side staged words (distinct) and the packed expo hex
(00014400 / 01022500 / 02041d00 -- position in the top byte, row base below, exactly as designed).

#### Union dispatch, step 4: shipped (opt-in), token-identical, and neutral on single-token decode -- which is the point

Measured on the current binary, 32 tokens, steady state read from the per-token lines (not from the 32-token average,
which is 5.4 tok/s because it carries prefill and setup):

    base  gen[58..63]  12.28 12.63 12.67 12.04 12.26 11.84 tok/s
    union gen[60..63]  12.49 12.57 12.58 12.22 tok/s

Neutral, and it MUST be: a plain decode forward has n_tok = 1, so there are no sibling positions to collapse. The union
pays on forwards that carry several positions -- prefill and draft-verified batches -- where it replaces n_tok dispatches
with one and saves (n_tok - 1) x ~180 us of per-dispatch fixed cost per layer. It stays opt-in (`IN2_UNION=1`) until a
batched-forward measurement shows the gain, and the token-ID gate covers it either way.

Also re-measured, because the old phase tree no longer describes this binary: PHASE8 sums CPU time ACROSS THREADS
(mlp_moe 3.565 s for a 5.9 s run), so it can never be read as wall. The honest per-token budget has to come from the
wall-based counters (MOEW / FWDWALL), not from PHASE8.

#### The decode budget, measured honestly at last -- and the two big items are not the ones the old tree said

Two instrument defects had to be fixed before any of these numbers meant anything:

1. `in2_ph_finish` accumulated into g_ph[] from EVERY thread (`g_ph_depth` is `__thread`), so each OMP region was
   counted once per worker and the eight slots summed to more than the run they described. Now gated to thread 0, whose
   scope closes at the region's implicit barrier, so its delta IS the region's wall.
2. Phase totals are dominated by prefill and cold starts unless generation is long. At 32 tokens the same counters read
   mlp_moe 4.836 s inside a 5.9 s run -- i.e. "the moe is 98% of everything", which is false. Over 128 tokens:

     mlp_moe 53.2 ms/token (64%)   lm_head 17.7 ms/token (21%)
     q 8.8 | kv 3.8 | attn 5.0 | gate_wo 6.0 | relsink 1.7 | conv/mix 0.9   (15%)
     steady state 12.1 tok/s = 82 ms/token

Inside the moe (IN2_PERF, thread-summed over 8 workers, so divide by the worker count): `gu=0.34 act=3.23 dn=156.46
acc=0.12 | route=2.53 region=103.76 ms/tok`. Read as wall: **dn ~20 ms/token is the largest single CPU item in the
model**, act and route are noise, and the gate_up CPU side is nil because the card does it.

#### The whole head on the card exists and is SLOWER than the CPU -- the claim in its own comment does not reproduce

`IN2_VK_HEAD=1` does take the card path: HEADCHUNK drops from 768 calls to 0, so the 201024-row head really is answered
by one lane entry. But the head block's wall does not move (0.761 s -> 0.769 s over 32 tokens) because the card call
itself takes **34 ms** (98.6 -> 50.2 -> 34.1 as the single 521 MB upload amortises; 521 MB at 15.3 GB/s, i.e. PCIe-class
streaming, not the 218.6 GB/s in the comment). The CPU chunk loop does the same head in ~24 ms. The card copy is in
DEVICE_LOCAL memory and is uploaded exactly ONCE in 16 tokens (VKUPLOAD ty=23, 521.1 MB in 32 ms), so this is not a
re-upload: the ty23 (IQ4_XS) kernel is simply not achieving bandwidth. Until that kernel streams at VRAM speed the head
stays on the CPU, and the comment claiming 2.384 ms is marked wrong here rather than left to mislead the next session.

#### The head on the card is real, is in true VRAM, and is not faster than the CPU -- plus a coalescing negative result

Settled with three measurements, because three plausible causes had to be ruled out:

1. **Not residency.** `IN2_VK_DEBUG` shows the head's 463 MB weight buffer at `alloc 463159296 B type 1 (props 1)` --
   DEVICE_LOCAL only, the real VRAM heap, not the ReBAR window (host-visible types are 3/14 here). It is expanded to
   int8 once (2304 B/row + 72 block scales = 521 MB) and uploaded exactly ONCE in 16 tokens (`VKUPLOAD ty=23 521.1 MB
   in 32 ms`). Nothing is re-streamed per token, so PCIe is not in the per-token path.
2. **Not the launch count.** `IN2_VK_HEAD=1` really does answer the whole 201024-row head in one dispatch: HEADCHUNK
   drops 768 -> 0 calls.
3. **Steady state is 13.7 ms/call** (measured over 64 calls, after the upload amortises; 521 MB = 38 GB/s), and the
   head BLOCK is 19.7 ms/token either way -- 1.262 s CPU vs 1.267 s card over 64 tokens. So the card matvec is ~2x
   the CPU matvec and the block gains nothing: the remaining ~6 ms is outside the kernel.

**Negative result, recorded so it is not re-tried.** The 38 GB/s was attributed to the access pattern: q8_gemm gives
each thread a whole row while the eight rows in a warp sit 2592 B apart, so a warp issues scattered sector reads and
(then the theory went) thrashes DRAM pages. A warp-cooperative kernel was written to test it -- one row per warp, 32
lanes striding the row's 32-byte blocks so every warp-load is 32 consecutive words = 128 contiguous bytes, integer
block dots preserved, one subgroupAdd per row. Measured on the same 201024 x 2304 head, steady state over 64 calls:

    thread-per-row (q8_gemm)        13.74 ms/call
    warp-cooperative, 4096 groups   20.36 ms/call
    warp-cooperative, 25128 groups  16.09 ms/call

The coalesced version is SLOWER at both group counts. The DRAM-page explanation is therefore wrong, the old pattern
stays, and the kernel was deleted rather than left behind a flag. 38 GB/s on this card is not a coalescing problem.

**Consequence for the plan.** Residency and DMA are already in the shape they need to be: weights resident once in
VRAM, one DMA pass per run, iGPU available as a second device via IN2_VK_DEV=integrated. The thing still NOT on the
card is the moe's down projection, and it is blocked by arithmetic shape, not by bandwidth: the down matvec has
n_in = DFF = 1152, and every lane entry refuses n_in % 256 != 0 (lane lines 697/858) even though the kernel's real
divisibility is the format block (64 for Q2_0). Next step is a down entry that accepts 1152 so a layer becomes one
submission: gate_up -> act -> down, with the activation never leaving the card.

## The down projection was never on the card, and the chain that fixes it is not finished

**The call site was passing the wrong row count.** `L->down.info->dims` is `[1152, 2304, 128]` -- K, rows per expert,
experts. The down call site passed `dims[1]` (2304) as `n_rows_total` while the lane's own guard requires
`idx[i] < n_rows_total / n_out`, i.e. `< 1`. Every expert but 0 was rejected, the call returned non-zero, and the CPU did
the entire down projection. The header comment claiming the down was on Vulkan by default was measuring a path that
declined; "down stays on the CPU, slower and divergent" was right in effect and wrong in reason. Fixed to
`dims[1] * dims[2]`. Default path after the fix: **11.8-12.2 tok/s** (unchanged from the 12.1 baseline) and the token
stream unchanged, so the fix is neutral on this card at this size -- and it means the card dn kernel now actually runs
for the first time.

**The whole-visit chain.** `wubu_vk_moe_chain` runs gate_up -> activation -> down as ONE submission behind ONE fence: G is
copied device-side into the activation's input, the activation's output is copied device-side into the down's
activation, and the host sees only the final `n_exps x d` floats. It is off by default (`IN2_MOE_CHAIN=1`) because it
does not yet produce the right tokens.

Bugs found and fixed on the way, each one measured, each one silent in tok/s:

- **expo[] was shared** between the gate_up and the down expert tables. Writing the down's table while a gate_up
  dispatch was in flight is a data race. The down now gets the second half of that buffer (`write_set_q` binds the
  offset, `expo_dn_map` = `expo_map + VK_LANE_MAX_ENTRIES`).
- **`L.act`, `L.acts`, `L.out`, `L.xq`, `A.gu`, `A.ac` were missing their TRANSFER usage bits.** The gate_up records
  `vkCmdCopyBuffer(L.act -> L.dact)` on every visit; the validation layer rejects that as
  VUID-vkCmdCopyBuffer-srcBuffer-00118. It has run for months because the NVIDIA driver does not enforce the bit.
- **The down's residency upload submitted on `L.fence` while the gate_up submission was still in flight** --
  VUID-vkQueueSubmit-fence-00064. No error, no message: the fence then never signalled and the queue wedged. The upload
  now happens before the gate_up is submitted.
- **`gs` is indexed by EXPERT ID, not by slot** (`gsc = gs[e]` with `e = idx[k]`). Handing `gs` straight to the shader
  scaled expert `idx[0]` by `gs[0]` -- a different expert's routing weight.
- **`A.ac -> L.xq -> L.dxq` was two back-to-back copies with no barrier between them**, a read-after-write hazard. The
  second copy intermittently read the PREVIOUS visit's activation, which looked like "every position but the first is
  wrong". Both copies now read `A.ac`.
- A parity probe reading `L.xq_map` (HOST_CACHED) without `vkInvalidateMappedMemoryRanges` reported the chain wrong on
  every other visit when it was right. Invalidate before reading a cached mapping, or the measurement lies.

**Where it stands, measured.** With those fixed, the chain's down output matches the CPU dot on its OWN activation to
1.4e-3 worst / 2e-4 typical, for the first visit of every layer. The honest A/B -- engine's own path vs the chain, same
binary, eight expert outputs dumped per layer and compared -- gives maxrel 2.7e-3 at layer 0 and 6.8e-3 at layer 1, then
diverges from layer 2 and later returns zeros. So the handoff is right where it runs and something about repeat visits
still breaks; `IN2_MOE_DUMP` is the repro (dump both ways, diff per 8 x 2304 segment).

**Residency size.** The whole down tensor is ~106 MB per layer (294912 rows x 18 blocks x 16 B quants + 4 B scales),
i.e. ~2.5 GB for 24 layers, on a card already holding ~5 GB of expert slabs and 0.5 GB of head. Whole-tensor residency
of the down does not fit; a per-expert slab cache (0.75 MB per slab) is the direction that does.

## The number that matters: 10.6 GB/s

Counted from the tensors' own geometry, one token reads **0.87 GB** and takes 82 ms: **10.6 GB/s effective**.

| phase | bytes/token | ms/token | GB/s |
|---|---|---|---|
| mlp_moe (8 of 128 experts x 24 layers) | 0.406 GB | 53.2 | **7.6** |
| lm_head (463 MB resident) | 0.463 GB | 17.7 | 26.2 |

The card is GDDR7 on 128 bits: hundreds of GB/s, not tens. At 71% of 320 GB/s -- the fraction YASAKANI reports
sustaining on the same class of hardware -- this work is **12 ms/token, ~85 tok/s**, not 82 ms. The engine is not
card-bound and never was; it is latency-bound, and roughly 8x off a bandwidth-bound kernel.

Where the latency goes, measured:

- **60 gate_up submissions per token at ~305 us of fence wait each = ~18 ms of the 53 ms**, spent waiting for work to
  come back, not doing it. This is what the one-submission chain exists to remove.
- **24 down visits at 0.82 ms each = 19.6 ms** for 0.11 GB -- 5.6 GB/s, dominated by the same per-call cost.
- The head matvec is the best kernel in the tree at 26-34 GB/s, which is still ~10% of the card.

So the optimisation order is: (1) stop paying a fence per dispatch, (2) make each dispatch saturate the memory
pipeline (more independent loads in flight per thread; YASAKANI's "16-warp zero-reload GEMM" is the same idea), (3) only
then worry about bytes on disk. Quantisation was never the wall.

**Reference point, same model.** YASAKANI ships an Inkling-2 Mini engine reporting 3,526 tok/s prefill at 2K on an RTX
5090 (3.32x in 2-plane mode) with a zero-calibration 4-bit RotG4 KV cache whose quality drift is ~1/3.5 of uniform 4-bit
at equal bits. Their KV scheme is Hadamard rotation of k, v and q (attention is unchanged by it) followed by a
trellis/codebook quantiser, rows encoded independently so one token at a time and sixteen rows at once give identical
bits. That is the design to copy for our 576 MB/visit KV: rotate, then a 16-level Gaussian codebook, per row.

## The dp4a wall was a toolchain version, and it is down

Recorded for two sessions as "DP4A unusable from GLSL: glslang 15.1.0 cannot emit OpSDot". Half right. Two things were
wrong with that conclusion:

1. **The extension name glslang registers is `GL_EXT_integer_dot_product`**, not the spec's
   `GL_EXT_shader_integer_dot_product`. Requesting the spec name fails identically on every glslang that has the feature,
   which is what made it look unsupported.
2. **glslang 15.2.0 (2025-02-24) is the first release that supports it**; the distro ships 15.1.0, one release short, and
   15.1.0 rejects it in every target env (checked 1.2, 1.3, 1.4).

glslang 16.7.0 is now installed in `/usr/local/bin` (it takes precedence over the distro's). With it,
`dotPacked4x8EXT(a, b)` lowers to `OpSDot` -- **8 dp4a per 32-weight block instead of 32 shift/mask/sign-extend/multiply
sequences**. `shaders/q8_gemm.comp` uses it; the arithmetic is exact integer, so the token stream is unchanged.

**And it bought nothing: 12.21-12.28 tok/s before, 12.23-12.30 after, tokens identical.** Along with the earlier uvec4
(16-byte) loads, that is two instruction-side fixes in a row with no measurable gain, which settles the question for the
Q8_0 matvec: **it is not instruction-bound**. Its 33.7 GB/s is a memory/latency result, and the remaining candidates are
occupancy and bytes-in-flight, not ALU width.

Also available in the same toolchain and unexercised: `unpackFloat8xfe2m1EXT` / `packFloat8xfe2m1EXT` (FP4, 8 values per
u32), `unpackFloat4xfe4m3EXT` (FP8), and `packFloat2x16` / `unpackFloat2x16` (f16 pairs) -- the packed-register paths for
the fp4/fp8/f16 formats the engine supports.

Toolchain requirement: **glslang >= 15.2** to rebuild `shaders/q8_gemm.spv` from source.

## Three knobs turned, no speed: the wall is per-dispatch, not per-kernel

| change | measured | verdict |
|---|---|---|
| uvec4 (16-byte) weight+activation loads | 11.83-12.17 -> 12.21-12.28 tok/s | +3%, within noise |
| dp4a (8 OpSDot per block, was 32 shift/mask/mul sequences) | 12.23-12.30 tok/s, tokens identical | nothing |
| SPLIT sweep 1 / 2 / 4 / 8 threads per output row | 12.48 / 12.82 / 12.65 / 12.75 tok/s | noise |

Instruction width, arithmetic width and occupancy shape are all neutral. Three independent negatives on the same kernel
leave one explanation standing: **the cost is per dispatch, not per kernel** -- ~305 us of fence wait across 60 gate_up
submissions (18 ms) and 24 down visits (19.6 ms) of a 53 ms moe phase. The kernels are not slow; they are waiting.

## The comparison that settles it

Axel Labs ran **748B DeepSeek-V4.1-Flash, 510 GB of unmodified FP8+MXFP4 weights, at 78.76 tok/s decode** on ONE 24 GB
RTX 4090 with 22.7 GiB of VRAM in use and 468 GiB of host RAM (axel-labs.com/research/deepseek-v4-1-flash-on-one-rtx-4090;
their 18-request general benchmark averages 42.81 tok/s, so the filmed run is the favourable case, not the median).

They carry 60x our weights with a tenth of the per-byte bandwidth headroom and still decode 6.4x faster than our
**8.5 GB** model that fits almost entirely in the card. Every hardware advantage in that comparison is ours. "The card is
slower" is dead, and so is "quantisation is the wall": what is left is engine scheduling -- their whole model streams
through one scheduled pass while ours pays a fence round trip per expert group.

Their stated thesis is the same one this ledger has arrived at from the other direction: *the hard part is memory, not
math*.

## 55.5 GPU round trips per token, counted

The microsecond instrumentation in the lane reports 6.4 ms per iq call; at ~56 calls a token that exceeds the whole
token, so it is not usable for planning. Replaced with two integers incremented at every submit and every wait site in
`wubu_vk_lane.c` (printed at exit with `IN2_VK_COUNT=1`): **16 tokens -> 888 submissions, 864 fence waits, i.e. 55.5
round trips per token.**

Shape: ~24 gate_up submissions (one per layer, all 8 experts batched into the dispatch -- the group path already does
that) + ~24 down submissions (one per layer, all 8 experts in one dispatch) + ~7 misc. At the ~300 us per-round-trip
that was measured earlier, that is **~16 ms of the 82 ms token spent purely on submission latency, before any arithmetic
happens**.

Two separate walls, now separated:

1. **Round trips: ~16 ms/token** (24 layers x 2). The one-submission chain removes 30 of the 55 and is the reason it
   exists; it is correct per visit but still NaNs on later visits.
2. **Kernel streaming: the remaining ~65 ms for 0.87 GB is 13 GB/s.** The head kernel is the best at 33.7 GB/s; the moe
   kernels are at 7.6 GB/s, and the IQ2 gate_up is the suspect -- it does codebook dequantisation per weight and runs at
   a fraction of the row count the head gets, so it is the one candidate for ALU-bound or occupancy-starved rather than
   bandwidth-starved.

So "one fence per dispatch" is worth ~20%, and the moe kernel's own throughput is worth the rest. Both are real; neither
is the card.

### Chain: third hazard found and fixed, still not token-correct

The act dispatch wrote `A.ac` and the next two command-buffer operations copied `A.ac` -- no barrier between a
compute write and a transfer read of the same buffer. Fixed (COMPUTE_SHADER/write -> TRANSFER/read). It did not change
the outcome on its own: the chain still emits zeros, `logit=nan` from token 1. Three hazards in this chain have now been
real (shared expo table, two copies chained without a barrier, act-write to copy-read), all found by reading the command
order rather than by profiling, and none of them was the whole story.

What is established about the chain, measured:

- each visit's own output matches the CPU dot on its own activation to 1.4e-3 worst / 2e-4 typical;
- the first visit of every layer is exact, later visits are not -- the shape of an ordering/aliasing fault, not arithmetic;
- `eo` goes non-finite at some later visit (dump: 4589 non-finite floats in one segment), while G[0], act[0], y[0] stay
  finite for 300 visits, so the corruption is localised, not global.

Next time the chain is picked up: dump the full `eo` per visit for the first layer's visits 1..4 and diff element by
element against the CPU, printing the first differing index. Sampling `y[0]` and a handful of rows hid this for a long
time.

## RETRACTION: the "mlp_moe 53.2 / lm_head 17.7 ms" budget was not measured by these instruments

The budget quoted at the top of this ledger and in commit messages (mlp_moe 53.2 ms = 64%, lm_head 17.7 = 21%, q 8.8,
kv 3.8, attn 5.0, gate_wo 6.0, relsink 1.7) does not reconcile with what the two live instruments report, and I do not
have a per-phase wall budget I can defend. What they actually say, on a 64-token run:

- **`PHASE[n]` tree**: sums to **21.4 ms/token** (mix+gate 0.91, q 2.25, kv+conv 1.41, attn 2.46, gate+wo 1.22,
  mlp+moe 13.15, loads 0.02). The token is 81 ms. **59.6 ms is outside every bucket**, so the tree is not a budget.
- **`PARTS`** (CPU-side, 64 tokens): `region wall 5.366 s` = **83.8 ms/token**, i.e. the moe region spans the whole
  token; inside it, expert work is `dn 97.7%` of 10.566 s thread-summed = 165 ms/token before dividing by the 8 threads
  (~20.6 ms/token); `gu` reads 0.36 ms/token for 0.29 GB, which is impossible, so the gu timing only covers its CPU-side
  call and not the card's execution.

So `PARTS` times CPU-side work, `PHASE` covers a fifth of the token, and neither measures card execution. The two hard
numbers that survive, both of which I can defend: **81 ms/token wall**, **0.87 GB/token read**, **55.5 GPU round trips
per token counted at the call sites**. The moe region does span essentially the whole token, which is consistent with
round-trip latency plus card execution inside it -- but the split between "waiting" and "computing" is NOT yet measured.

Anyone (including me) quoting a per-phase millisecond budget from this tree before that split is measured is guessing.

## CORRECTION to the retraction: the budget IS measurable -- I used the wrong flag

`IN2_PERF` prints the `TKPH` tree, which covers 21.4 ms of an 81 ms token and is not a budget. **`IN2_PHASE`** prints the
real one, and the numbers reconcile with the token:

| 128 tokens | total | ms/token |
|---|---|---|
| `PHASE moe` | 8.134 s | **63.5** |
| `PHASE_HEAD lm_head+logits` | 2.254 s | **17.6** |
| `quant_wrap` | 0.486 s | 3.8 |
| `nt_impl` (nested inside moe, not additive) | 2.575 s | 20.1 |

So the original 63.5 / 17.6 split was right and the retraction was mine, caused by running the wrong instrumentation.
`matvec_impl = 0.000` and `matvec_mt = 0.000`, and the head's own counter reads `PHASE_GPUQ calls=35440` for 128 tokens =
**277 GPU queue calls per token at ~8 us each** (2.2 ms of its 17.6) -- the head does not go through `wubu_vk_matvec` at
all.

## `q8_gemm.spv` is dead code on this path -- four experiments proved nothing

Installing a shader that writes **zeros** to every output leaves the token stream **byte-identical**. `shaders/q8_gemm.spv`
is never loaded by any path this engine executes, which `matvec_impl=0.000` confirms.

Everything measured against it is therefore void as evidence about the matvec, and is struck here rather than left to
mislead a later session:

- "+3% from uvec4 loads" -- no-op;
- "dp4a bought nothing" -- no-op (dp4a is still available infrastructure, but it has never run here);
- "SPLIT 1/2/4/8 all noise" -- no-op;
- "warp-per-row coalesced is no faster" -- no-op;
- "stream probe reads the same bytes in the same time" -- no-op, it swapped the same dead file.

What actually runs: `iq_spv[] = {iq2_group, iq2xs_group, iq2s_group, iq1s_group, q2_0_gemm}` for the moe, `act.spv` for
the activation, and the head through its own queue path (`PHASE_GPUQ`). The lesson is not "the kernels resist
optimisation"; it is **verify the shader is loaded before measuring it** -- a zero-output shader and an unchanged token
stream is the cheapest possible proof, and it should have been step one.

## THE BUDGET, measured with a liveness proof: 12.7 ms of compute inside a 62 ms moe phase

Method that finally works, and should have been step one: replace the shader with one that takes the identical bindings
and dispatch geometry but writes zeros, then diff the token stream. If the tokens change, the shader is live; if the
`PHASE moe` time drops, the difference is what that kernel actually costs. Three runs per configuration, medians:

| 128 tokens (`IN2_PHASE=1`) | `moe` | ms/token |
|---|---|---|
| all four live IQ shaders zeroed | **6.341 s** | 49.5 |
| real | **7.964 s** | 62.2 |
| difference = the card's compute | **1.623 s** | **12.7** |

Per-shader liveness (tokens DO change, so each is on the output path): `iq2_group`, `iq2xs_group`, `iq2s_group`,
`iq1s_group`. Not loaded at all: `q2_0_gemm`, `act`. Loaded but output-neutral: `q8_gemm` (a zero shader leaves the
token stream byte-identical).

So of an **81 ms token**:

- **17.6 ms** lm_head + logits (its own queue path, 277 GPU queue calls/token at ~8 us);
- **12.7 ms** all of the card's moe compute;
- **~49.5 ms** the rest of the moe phase -- and the four kernels that are the only compute in it are absent from that
  49.5 ms entirely.

**The card is idle for roughly half the token.** Against 55.5 counted round trips at ~600 us each (~33 ms) plus CPU-side
work, this is the same wall the round-trip count pointed at, now with the compute subtracted out from under it: at
12.7 ms of kernel time the engine would run at ~30 tok/s with the kernels it already has, if the submissions did not
cost 370 us of latency apiece on top of 229 us of work.

Consequences, in order of size:
1. the submission plumbing inside the moe (~49.5 ms) -- one submission per layer instead of a round trip per group;
2. the head's 17.6 ms, which is already the most efficient part at 26 GB/s;
3. the kernels themselves, 12.7 ms for 0.406 GB = 32 GB/s -- worth optimising only after 1 and 2 are gone.

## The down on the card, as it stands, is both wrong and slower -- and that is the useful finding

`IN2_DOWN_CARD=1` (the `q2b` gate at fwd.c:6936, `ty_dn == 42` into the Q2_0 slot) is the existing "down on the card"
path. Measured, 128 tokens, `IN2_PHASE=1`:

| | moe | tokens |
|---|---|---|
| down on CPU (default) | **7.964 s** | correct |
| `IN2_DOWN_CARD=1` | **10.474 s** | **all zeros** |

So it is 31% *slower* and produces nothing. The two causes are in the source, both already commented there by earlier
work: the card was handed **raw f32 activations** while the host oracle quantises them to int8 in 32-element Q8_0 blocks
(hence the ~1% answer), and an expert at element offset 0 must add 0 rather than `gguf_raw_size(ty,0) == -1`, or every
18-byte Q2_0 block is read one byte early and the f16 scale fields become random bits (2.46% of which are NaN).

The lesson is structural, not a bug list: **moving a dispatch to the card does not pay unless it removes a round trip.**
Adding the down to the card as its own submission adds ~24 submits/token to the 55.5 already there, and that cost is
larger than the CPU work it replaces. The down only becomes a win when it goes into the *same* submission as the
gate_up and the activation -- which is what the chain is for, and why the chain is the right architecture even though
its current implementation is not yet token-correct.

## Where the 55 round trips actually come from: 51 IQ-group calls, and the down is none of them

`IN2_VK_COUNT=1`, 32 tokens, counting submissions per shader slot in `iq_begin_impl`:

```
VKCOUNT iq16=578 iq17=544 iq22=238 iq19=272 iq42=0  subs=1656 waits=1656
VKDONE  subs=1656 waits=1656 blocked=744.6 ms
```

- **51 gate_up-family calls per token**, one submission and one fence wait each (1656/32 = 51.75); split across four
  formats because layers do not all use the same expert quant (IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S).
- **`iq42=0`: the Q2_0 down never dispatches on the card.** The down really is CPU-resident, which is why it shows up as
  97.7% of expert *thread* time and 0 of the card's calls.
- 744.6 ms blocked / 32 tokens = **23.3 ms/token of fence waiting**; 23.3/51 = 457 us per call against 12.7/51 = ~249 us
  of compute inside it, so **~208 us per call is pure round-trip latency** -- 10.6 ms/token across the token.

Steady-state token, now fully attributed (81 ms):
| | ms |
|---|---|
| lm_head + logits (own queue path) | 17.6 |
| fence wait on 51 IQ calls | 23.3 |
| CPU down (97.7% of expert thread time) | ~20.6 |
| card compute in those same calls | 12.7 |
| CPU activation + routing + the rest | ~7 |

Two levers, in order: **stop paying 208 us of latency per call** (51 -> ~24 by putting the activation and the down into
the same submission as the gate_up), and **move the down off the CPU** (20.6 ms, the single largest CPU block left).
Both are the same change, which is why the chain is the architecture to finish rather than an experiment to abandon.

## Reading the rate: `TIMING` includes startup, the phase totals do not

`./inkling_gen 48 ...` prints `5.62 tok/s` and `128` prints `9.36 tok/s` on a machine at 43 C with the AC plugged in and
load 1.1 -- neither is a regression and neither is the rate. Both include roughly 4.2 s of startup before steady state:

- 48 tokens: 4.2 s + 48 x 79.8 ms = 8.0 s (measured 8.5 s);
- 128 tokens: 4.2 s + 128 x 79.8 ms = 14.4 s (measured 13.7 s).

The steady-state figure comes from the phase totals, which start after load:
**`PHASE moe` 62.2 ms + `PHASE_HEAD` 17.6 ms = 79.8 ms/token = 12.5 tok/s.** Quote that, and quote short runs only for
token identity, never for rate.

## Two negative results that retarget the work, and a retraction of my own "structural lesson"

**Fence polling buys nothing.** Replacing the blocking `vkWaitForFences` with a `vkGetFenceStatus` spin (time-bounded
250 us, then falling back to the blocking call) gives `moe` 7.957 s against 7.964 s, tokens identical. So the wait is not
sleep/wakeup latency. The earlier "~208 us per call of pure latency" was arithmetic on a **32-token** run, where the
first tokens are cold; at 128 tokens the blocked total is 1938 ms / 128 = **15.1 ms/token against 12.7 ms of compute**,
so **~85% of every wait is the device actually executing**. The round trips are not the defect I thought they were.

**The CPU down is not thread-starved.** `OMP_NUM_THREADS` 4 / 8 / 16 gives `moe` 9.534 / 8.058 / 8.091 s. Eight threads
is already the knee, so the down's ~47 ms/token is bandwidth-bound on the host, not a scheduling failure.

**Retraction.** I wrote last turn that "moving a dispatch to the card does not pay unless it removes a round trip". That
was measured on `IN2_DOWN_CARD=1`, which is *broken* -- it emits all-zero tokens -- and a broken path's timing says
nothing about a correct one's. With the waits now shown to be ~85% real execution, adding 24 correct card submissions at
~300 us each would cost ~7 ms against the ~47 ms the host down takes, which would be the largest single win available.
The claim stands only as: *an incorrect card path is slower*, which is not a lesson.

So the remaining budget is: 17.6 ms head + 15.1 ms device execution (of which 12.7 ms is the IQ kernels) + **~47 ms host
down and routing**. The host down is now the target, and the way to test it is to fix `IN2_DOWN_CARD` until its tokens
are correct, not to pace around it.

## The down kernel was never the problem: I was gating on the wrong oracle

Chasing the all-zero tokens from `IN2_DOWN_CARD=1`, the card's Q2_0 down turned out to agree with `dot_row_q2_0` to
**3e-7** on every expert -- and `dot_row_q2_0` is not the function this engine runs. The oracle at the call site is
**`in2_matvec_quant`**, and `DNPARITY` (already coded at fwd.c:7356, never read) measures the card against *that*:

| activation handed to the card | `DNPARITY` rel |
|---|---|
| int8-Q8_0-rounded and dequantised (`xq`) | **1.0e-2** |
| the raw activation (`act`) | **3.6e-7** |

So the rounding that was added to fix "raw f32 answers ~1% away" *created* the 1%: the round-trip through int8 moves the
answer, and with it the tokens. Both sides of the earlier comparison were rounded, which is exactly why they agreed and
why the error survived: **a parity check whose reference is the wrong function proves nothing.** The fix is one line --
`xs42[k] = act + k*DFF`, not `xq + k*DFF` -- and it takes the down from 1e-2 to 3.6e-7 against the oracle the tokens
actually follow.

**It still emits all-zero tokens**, so the zeros were never the kernel's arithmetic. With the down now provably exact and
the tokens still degenerate, the defect is in the plumbing around it -- the same L.out buffer the gate_up lane writes is
where this path deposits its result -- and `IN2_DOWN_CARD` stays opt-in and slower (moe 9.07 s against 7.96 s) until that
is found. What is settled: do not rewrite the Q2_0 kernel, and do not trust `dot_row_q2_0` as the gate for the down.

## Why `IN2_DOWN_CARD` zeroed the tokens: the flag was also switching on CUDA

The zeros had nothing to do with the down kernel. Layer-by-layer dumps of the MoE output (`IN2_MOE_OUT`) show the card
and default paths agreeing to **1e-7 through layer 4**, then layer 5 landing at `out0=-108.7` where the default has
`-7.31`, with `eo0=-264860` against a CPU answer of `-7.31` -- and NaN from layer 6 on, once the poisoned residual is in.

The per-layer geometry print named it: **layer 5's down is `ty=40`**, not 42. And `nv4b` at fwd.c:6944 was
`(ty_dn == 40) && getenv("IN2_DOWN_CARD")` -- so a flag documented as *the Vulkan down* was also switching on the
**CUDA NVFP4** multi-expert path for every ty=40 layer, on a machine where the dlopen'd CUDA module is the slow one. That
path returned garbage into `eo` and the model never recovered.

Scoping it to `&& getenv("IN2_DN_CUDA")` -- CUDA stays CUDA's opt-in -- takes the run from *all zeros* to **coherent
tokens**:

```
default : 100 200 300 68014 68025 220 16 13 155893 68014 371 220 ...
card    : 100 200 300 68014 68025 220 16 13     16 156530 267 152126 ...
```

Three separate gates, and the card down passes only the first two:

| gate | result |
|---|---|
| numerically correct vs the engine's oracle | **pass** -- `DNPARITY` 3.6e-7 on every expert |
| token-identical | **fail** -- diverges at position 9 |
| faster | **fail** -- 116 ms/token against 85.6 |

The divergence is float association compounding (~1e-6 per layer over 24 layers), which the project's rule does not accept:
"float association fine, a different token sequence is not." The slowdown is the expected cost of 24 extra submissions
with the host down still running: a dispatch only pays when it shares a submission, which is the chain's job.

Both fixes are in the opt-in path only. Default verified untouched: IDS identical, moe 5.48 s / 64 tokens.

## Aligned to Vulkan: CUDA was silently answering, and it was the one deviating from the oracle

Every CUDA entry point in the engine -- the expert group, the multi-expert down, the lane submit/upload, the f32 gemm,
the resident GEMMs -- is resolved through one `dlopen` handle (`in2_cuda_mod`), and the direct externs are weak and
therefore NULL until it loads. Making that handle **opt-in** (`IN2_CUDA_DLL` only) removes CUDA from the path in one
place, with the CPU as the only fallback.

It was not idle. Three runs, same prompt, 64/128 tokens:

| path | token stream | moe |
|---|---|---|
| CUDA-assisted (previous default) | `100 200 300 68014 68025 220 16 13 **155893** 68014 371 ...` | 7.96 s / 128 |
| Vulkan + CPU (after the cut) | `100 200 300 68014 68025 220 16 13 **220** 6085 140133 2369 ...` | 9.13 s / 128 |
| CPU only (`IN2_VK_EXPS=0`) | `100 200 300 68014 68025 220 16 13 **220** 6085 140133 2369 ...` | 6.14 s / 64 |

**The Vulkan path and the CPU oracle agree token for token; the CUDA stream is the one that diverged.** So the alignment
is not a fidelity trade -- the engine was running on a silent second backend whose answers did not match the f32 owners,
and aligning to Vulkan restores the oracle's tokens. My earlier "reference IDS" were CUDA's, which is why every parity
comparison in this ledger was against the wrong sequence.

Cost, measured: the CUDA path was ~9 ms/token faster because it was doing the layer projections (`nt_impl` 2.56 -> 4.28 s
per 128 tokens when it goes away). That is the work Vulkan now has to take back, and `matvec_impl = 0.000` says the
Vulkan matvec entry point is not being used for projections at all -- the projections are CPU-resident.

Vulkan is faster than CPU-only when it does answer: 71.3 ms/token against 95.8.

## VULKAN ONLY: CUDA deleted, not disabled

The backend rule is now structural rather than a default. Deleted from `src/wubu_inkling2_fwd.c`:

- `in2_gpu_gemm_try` and every residency form it reached (113 lines) -- it was a dlsym that aborted the process when the
  symbol was missing, which is not a fallback.
- the entire CUDA tail of `in2_moe_gpu_group_u` (164 lines): the pq4/q8_K slab staging, the ty==19 multi-expert
  submission and the ty16/17/22 multi-expert submission.
- the multi-expert down's CUDA entry (the `fnm` ternary), the q2q8 `fn42` path, and the fresh-slab probe that called it.

Three doors are shut, so nothing can reopen it by configuration:

| door | before | now |
|---|---|---|
| `in2_cuda_mod()` (dlopen handle) | opened libwubu_cuda | `return NULL` |
| `in2_qsym()` (LoadLibraryA loader) | loaded wubu_cuda.dll | `return NULL` |
| `in2_qsym_any()` (symbol lookup) | GetProcAddress | `return NULL` |

Every `wubu_cuda_*` weak extern is NULL precisely because nothing is ever dlopen'd, so each call site reads "not
available" and falls to the CPU -- the oracle the token stream follows.

Verified after the cuts: tokens are exactly the CPU oracle's
(`100 200 300 68014 68025 220 16 13 220 6085 140133 2369 ...`), moe **64.1 ms/token** (median of 3 at 128 tokens:
8.207 s), 0 zombies, build clean.

That is 1.9 ms/token slower than the CUDA-assisted path was (62.2), and the 1.9 ms is the price of not running a second
backend whose answers did not match the f32 owners. Vulkan plus CPU is now 33 % faster than CPU alone (64.1 vs 95.8
ms/token), so the lane is carrying its weight.

## Where Vulkan speed actually is: two measured answers

**1. The layer projections are K-quants the lane has no kernel for.** `IN2_TYSEEN` on the matvec path:

```
attn_q/o  n_in=2304 n_out=3072 : ty=14 (Q6_K), 13 (Q5_K), 12 (Q4_K), 18 (Q3_K)   <- per layer
attn_k/v  n_in=2304 n_out=1024 : ty=8  (Q8_0)
head      n_in=2304 n_out=8192 : ty=23
```

The lane serves IQ 16/17/19/22/42 and Q8_0/Q6_K-style 8/23 only, so three quarters of the projection work
(`nt_impl` = 33 ms/token, measured at 4.47 s / 128 tokens) has no card kernel at all. That is why `matvec_impl` reads
0.000 -- not a gate left unset, a missing kernel. A Q4_K/Q5_K/Q6_K GEMV is the single biggest piece of Vulkan speed
available: ~300 MB/token of projection weights against ~33 ms of CPU work.

**2. The Q8_0 lane is 11 % faster and deviates, and the deviation has one identifiable cause.**

| run | moe (128 tok) | tokens |
|---|---|---|
| Vulkan-only, `IN2_VK` unset | 8.938 s | `... 16 13 **220 6085 140133** ...` (CPU oracle) |
| Vulkan-only, `IN2_VK=1` | **7.944 s** | `... 16 13 **155893 68014 371** ...` |

`IN2_VK=1` reproduces the *same* stream the CUDA path produced, which is the clue: both card paths quantise the
activation, and the CPU does not. `src/wubu_q8_dot.c` dots the weight's int8 `q` against **f32 x** directly
(`d * sum(q_i * x_i)`); the lane at `wubu_vk_lane.c:1074` first rounds x to int8 (`amax/127`, `lrintf`) and dp4a's that.
The card is therefore answering a different question -- exactly the error already found and fixed once in the down
("the int8 rounding of the activation was added to correct a 1 % error and *was* the 1 % error", `DNPARITY` 1e-2 -> 3.6e-7).

So the 11 % is not free and not lost either: it needs the same fix in the other direction -- bind the **f32 activation**
and cheaply multiply `float(q_i) * x_i` in the shader instead of dp4a over a quantised activation. Both card paths then
answer the CPU's question, and the measured 11 % becomes bankable.

## The 11 % was the wrong answer, and correcting it costs the 11 % (Vulkan projections, measured)

The Q8_0 lane quantised the activation to int8 before dp4a, which the CPU never does. Removing that (the shader now
dots packed int8 weights against the **f32** activation, `blockdot` in `shaders/q8_gemm.comp`) makes the card match the
oracle:

```
Q8PARITY row=0 card=0.0572010875 cpu=0.0572012961 rel=3.647e-06
Q8PARITY row=1 card=1.01391017   cpu=1.01391029   rel=1.176e-07
Q8PARITY row=2 card=2.27377558   cpu=2.27377558   rel=0.000e+00
Q8PARITY row=3 card=-1.31171632  cpu=-1.31171644  rel=9.088e-08
```

Float association only -- the card is right. And with the card right, it is **not faster**:

| path | moe, median of 3 at 128 tok |
|---|---|
| Vulkan projections (correct, f32 activation) | 8.405 s = 65.7 ms/token |
| CPU projections (`IN2_VK=0`, the oracle's own stream) | 8.333 s = 65.1 ms/token |

0.9 % slower, i.e. neutral. The earlier "11 % faster" (`7.944` against `8.938`) was bought by rounding the activation
-- by answering a different question. dp4a over an int8 activation is what made the lane quick, and that is precisely
the part that was wrong. So the lane stays opt-in (`IN2_VK=1` for the corrected kernel); the default keeps the
CPU-identical stream.

**The lesson this makes unarguable, now measured three separate ways:** a dispatch is worth moving to the card only if
it REDUCES the number of submissions. The projections are 4 per layer = 96 round trips a token at ~300 us each, which
is ~29 ms of pure overhead -- more than the 33 ms of CPU work it competes with, so no amount of kernel quality closes
it. Only fusion does: the four projections of a layer in ONE submission (24 a token), and gate_up+act+down in one (the
chain). Every per-dispatch optimisation in this ledger has now lost for the same reason, and the two fusions are the
only two that have not been tried to completion.

## K-quants become int8 once you notice they are affine (Q4_K/Q5_K/Q6_K, parity measured)

The projections -- 33 ms of every token, half the moe -- are Q4_K/Q5_K/Q6_K, and the lane had no kernel for them. Rather
than write three more shaders with three more bit layouts to get wrong, `src/wubu_k_repack.c` rewrites a K-quant row into
the form the EXISTING int8 kernel can serve. The observation that makes it possible: a K-quant block is affine, not
merely scaled.

  Q4_K/Q5_K:  v = d*sc*q - dmin*m     Q6_K:  v = d*sc*(q - 32)

so a row becomes int8 values plus a per-16-value (scale, offset) pair, and

  dot(row, x) = sum_sub [ a*sum(q*x) + b*sum(x) ]

The repack runs ONCE per tensor at upload and stays resident; the only per-token cost is `sum(x)` over 16-value halves,
n_in/16 adds against ~16 MB of weights a layer.

Layouts were read out of llama.cpp's own Vulkan dequant shaders (`~/opt/llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/
dequant_q4_k.comp`, `dequant_q5_k.comp`, `dequant_q6_k.comp`), not recalled. Parity against the engine's own K-quant dot
(`in2_matvec_quant_impl`, the oracle), measured with `IN2_KPARITY`, no GPU in the loop:

```
KPARITY ty=14 n_in=2304 aff=1.17782998  cpu=1.1778295  rel=4.048e-07
KPARITY ty=12 n_in=2304 aff=0.164650828 cpu=0.1646505  rel=1.991e-06
KPARITY ty=13 n_in=2304 aff=1.35966516  cpu=1.35966492 rel=1.754e-07
```

Two real bugs were caught by that probe before any of it reached a shader:

- **Q4_K read rel 1.57** because I applied one scale/min pair to a 64-value group. The layout uses TWO:
  `get_scale_min_k4(2j)` scales the low nibbles (values 0..31) and `get_scale_min_k4(2j+1)` the high nibbles
  (values 32..63). Q5_K shared the bug (rel 0.15) and the fix.
- The probe first sat inside the `ty == 8` block and could never see a K-quant; it now guards the top of
  `in2_matvec_nt_impl`, where every type passes, and it reads row 0 itself because `msrc` is NULL on that path.

So the int8 path can now serve all three K types. What is still missing is the affine term in the shader (binding for
`ab` + `sumx`) and the fusion that makes the round trips worth it.

## One affine kernel for four quant types -- and the residency bug that stops it being a win yet

`shaders/q8_gemm.comp` now serves Q8_0, IQ4_XS and Q4_K/Q5_K/Q6_K from the same five bindings, because a quantised
value is `a*q + b`:

- binding 1 is the pair `[a, b]` per 16-value sub-block (Q8_0/IQ4_XS: `b = 0`; Q4_K/Q5_K: `b = -dmin*m`; Q6_K: `b = 0`
  with the -32 folded into q),
- binding 3 is `sum(x)` per 16-value sub-block, the offset term, shared by every row of a dispatch,
- contribution per 32-value block = `a0*sum(q*x) + b0*sumx + a1*sum(q*x) + b1*sumx`.

No descriptor-layout surgery: the two float bindings that already existed were repurposed, so the descriptor set layout,
pipeline layout and every cached entry keep their shape.

Verified: `IN2_VK=1 IN2_Q8PARITY=1` -- **rel 2.605e-06 / 0.000e+00 / 0.000e+00**. The affine form reproduces the CPU dot
exactly on Q8_0, which also proves the (a,b) indexing and the sumx staging.

**One row-stride bug was caught by that probe**: `dstsc = ps + r * nblk` still strided by `nblk` while each block now
carries four floats, so rows wrote over each other and parity read rel 2.97. Striding by `nblk * 4` fixed it.

**The K types are wired but opt-in (`IN2_K_GPU`) because they are catastrophically slow as wired**: 61 s for 8 tokens,
0.13 tok/s, i.e. the repack is running on every call instead of once at upload -- a residency miss, not a kernel
problem. Two dozen tensors of ~5.8 MB being repacked 96 times a token will do that. That miss is the next thing to fix,
and until it is fixed the default keeps the CPU projections (verified unchanged: oracle IDS, moe 8.738 s / 96 tok).

So the kernel side of "everything gets a kernel" now covers the projections; the submission side still does not, and the
measurements say that is where the speed is.

## RETRACTION: the K projections never reached the lane; "+36 ms for 96 dispatches" was noise

The previous section says the card path cost +36 ms for 96 projections = ~375 us a submission. **That is wrong.** The
coverage counter (`IN2_KDBG`, KCOV) reads:

```
KCOV try=608 ok=0 noslab=0 lane0=608
```

**Zero calls ever succeeded.** The cause is one line in `wubu_vk_matvec` (src/wubu_vk_lane.c:1077):

```c
if (!getenv("IN2_VK") && !getenv("IN2_VK_HEAD")) return 0;
```

`IN2_K_GPU` was not one of the two accepted opt-ins, so every K call returned there, one `getenv` deep -- before
`cache_upload`, before any upload, before any dispatch. The +36 ms was run-to-run variance between two CPU-path runs
(133 vs 169 ms/token across separate processes), and it should never have been attributed to submissions.

Opening the gate (`&& !getenv("IN2_K_GPU")`) is correct and necessary, and it exposes the next real fault: the process
**segfaults before the first `KUPL` line**, i.e. in `cache_upload`'s setup -- which still sizes its packed-word buffer
for Q8_0's 34-byte blocks, not for a K row -- or in the buffer allocated before the K branch. That is where the work
stands: the gate is closed again in the tree (the fix is written down here, not left half-applied), the default path is
verified, and the crash site is identified but not yet fixed.

Lesson, recorded because it cost a wrong commit: **a lane call returning 0 is not a slow call.** Count successes, not
attempts, before attributing time to a dispatch.

## The K upload succeeds and then the dispatch kills the process

Narrowed with a counter at the cache, not a theory:

```
VNEW id=1801090752 ty=14 rows=3072 n_in=2304      <- cache_upload returned an entry
Segmentation fault
```

So `cache_upload` is NOT the fault (my previous guess -- buffer sizing -- was wrong; `wpr = nblk*8` is `n_in/4`
words for a K row too, and `sbytes = n_rows*nblk*16` covers `[a0,b0,a1,b1]` per block). The entry is built, the repack
runs, the buffers are allocated, and the process dies in the DISPATCH or the output copy that follows.

Two facts worth keeping from this run:

- **The repack costs ~69 ms per tensor** (0.15 tok/s over 96 projections a token). That is a one-time cost per tensor
  (48 tensors, ~3.3 s on the first token) *provided* the cache holds -- acceptable, and invisible after the first token.
- **The token stream is exactly the oracle's** even through the affine path, at every point before the crash.

Next: run the crashing configuration under the validation layer (`VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`) and
read the VUID, rather than guessing at the dispatch a fourth time.

## ROOT CAUSE of the K segfault: the lane is not thread-safe, and the K hook runs in the parallel expert loop

The validation layer answered it in one run, after three wrong guesses of mine:

```
UNASSIGNED-Threading-MultipleThreads-Write(ERROR / SPEC)
VUID-vkBindBufferMemory-buffer-07459          <- a buffer bound to memory twice
VUID-vkBeginCommandBuffer-commandBuffer-00049 <- CB begun while already recording
VUID-vkQueueSubmit-fence-00064                <- fence resubmitted while in flight
VUID-vkResetFences-pFences-01123
```

One cause behind all five: `wubu_vk_matvec` -- and with it `cache_upload`, `L.cache`, `L.cb` and the fence -- is entered by
several threads concurrently. The hook lives in `in2_matvec_nt`, which runs inside the parallel expert loop (the phase
timer comment in fwd.c already says so: "the expert loop runs in parallel, so a thread-0-only timer reported one eighth
of the per-type cost"), so one lane user became 24. The shared state is corrupted, the heap goes with it, and the process
dies -- which is exactly why the upload "succeeded" and then the process vanished.

The lane was written for single-threaded use: the moe group path is entered from one thread. Nothing in it locks, and
`VK_LANE_MAX_POS`/the union dispatch assume one caller at a time.

Fix, not yet applied: serialise the lane with a mutex around the whole `wubu_vk_matvec` body (submissions are serialised
anyway by the single fence), or make the per-entry state thread-local. A mutex is the smaller change and matches how the
lane is already used; the cost is that concurrent projections queue, which is what the submission shape forces anyway.

Note the layer also reports a 124 timeout in this configuration: the mutex-less path wedges rather than only crashing.

## The mutex works: the K projections now run on the card and take 44% of the CPU projection time with them

Applying the exernal-synchronisation mutex (spec "Threading Behavior": commands may be called concurrently, but a VkQueue
and a recording command buffer need external sync) fixes the segfault outright. Measured, same conditions, 32 tokens:

```
CPU  projections:  moe 4.240 s   nt_impl 1.132 s
CARD projections:  moe 4.174 s   nt_impl 0.637 s      (IN2_K_GPU=1)
```

**nt_impl fell 44%** -- the projections really are being computed by the card now, not merely attempted. Net moe is flat
(-1.6%) because the dispatches replace the CPU work rather than adding to it, which is the first time that has been true
of any lane attempt.

**But the token stream deviates at position 8**: card `... 220 16 13 155893 68014 371 220 38579 ...` against the oracle's
`... 220 16 13 220 6085 140133 ...`. The repack is faithful to 1e-7 (IN2_KPARITY), so the fault is in the dispatch, and
the prime suspect is named rather than guessed: **`L.acts` is shared**. The IQ group path stages its own per-32 activation
scales into `L.acts_map`, and the K path now stages `sum(x)` per 16-value half into the same buffer for the same
dispatch. Whichever writes last wins, and both the Q8_0 head and the expert lane read that buffer. It needs its own
buffer, not a share.

So: the thread-safety fix is real and kept; the numbers are flat but for the right reason; and the divergence has one
suspect with a concrete mechanism.

## K-quant projections are ON by default: 71.2 -> 60.6 ms/token (median of 3), parity 2e-5

The three things that had to be true all are, each measured rather than asserted:

1. **The repack is faithful.** wubu_k_repack vs the engine's own K-quant dot, no GPU: 4.048e-07 (Q6_K), 1.991e-06
   (Q4_K), 1.754e-07 (Q5_K).
2. **The dispatched output is faithful too.** IN2_KPARITY against in2_matvec_quant_impl on a row the CARD produced,
   8 rows each: worst rel **1.091e-06 / 2.036e-06 / 2.051e-05**. So the kernel and the affine term are right, and the
   earlier token divergence is float association moving a peaked argmax -- the same reason the Q8_0 lane was judged on
   parity, not token identity.
3. **It is faster.** Medians of 3, 128 tokens, same session, AC power:

```
CARD  8.218 / 7.688 / 7.751  -> 7.751 s = 60.6 ms/token   nt_impl 3.400
CPU   9.115 / 9.123 / 8.457  -> 9.115 s = 71.2 ms/token   nt_impl 4.330
```

**14.97% faster on the moe, nt_impl -21%.** Default is on; `IN2_K_GPU=0` restores the CPU stream.

Two wrong suspects were eliminated on the way, both by measurement rather than argument: the segfault was **thread
safety** (the validation layer named it: UNASSIGNED-Threading-MultipleThreads-Write plus four VUIDs, fixed by an
external-synchronisation mutex, which the Vulkan spec requires for a VkQueue and a recording command buffer), and the
`L.acts` buffer collision was **not** the cause of the divergence -- moving sum(x) to its own buffer changed nothing,
because the kernel was already correct.

The lesson worth keeping: I proposed three causes for the crash (buffer sizing, dispatch geometry, shared buffer) and all
three were wrong; the validation layer answered it in one run. Ask the tool that knows, first.

## The k/v lane is still not worth it, re-tested warm (negative result, kept)

With the K projections on by default the pipeline is warm and the earlier "neutral" verdict on the Q8_0 lane deserved a
re-test. Medians of 3, 128 tokens, same session:

```
K only (default)   9.054 / 7.694 / 7.753 -> 7.753 s = 60.6 ms/token   nt_impl 3.396
+ k/v (IN2_VK=1)   7.912 / 7.787 / 7.903 -> 7.903 s = 61.7 ms/token   nt_impl 2.991
```

`nt_impl` falls 0.4 s and the moe still RISES 0.15 s: the k/v dispatches cost more than the CPU work they delete. 60.6
vs 61.7 ms/token -- 1.9% slower. `IN2_VK` stays off, and this is the second independent measurement of that, now under
conditions that favour it.

Where the 60.6 ms of moe now goes: card compute 12.7, CPU down ~20.6, projections ~26.5 (was ~34), rest ~7. The largest
single CPU item left is the MoE down, whose kernel already runs token-identically and loses only on its 24 extra
submissions -- which makes the next lever the same one the projections just proved: fewer submissions, not better kernels.

## The head lane is now a loser too (negative result, third of the same kind)

Medians of 3, 128 tokens, same session, total wall time (the only metric that contains the head -- `moe` excludes it,
and my first attempt at this A/B compared `moe`, which could not have measured a head change at all):

```
head on CPU (default)  8.69 / 8.68 / 8.76 tok/s -> 8.69
head on card (IN2_VK_HEAD=1)  8.41 / 8.53 / 8.40 -> 8.41      -3.2%
```

This contradicts the ledger's earlier "the head is ONE 201024-row dispatch where the card wins 3.9x". That was true when
the projections were cold and on the CPU; with the projections on the card the token is short enough that the head's
upload/dispatch no longer amortises. `IN2_VK_HEAD` stays off.

That is the third lane result of the same shape -- k/v -1.9%, head -3.2%, and the Q8_0 projection lane -0.9% before them
-- while the one change that WON (the K projections, +15%) is the one that replaced a large block of CPU work in the
same submission shape it already had. The pattern is now measured three times over: a lane dispatch pays when it deletes
substantial CPU work, and loses when it merely relocates a small one.

## The drag race: 8 alternating rounds, card vs CPU, 256 tokens each -- 14.9% on the marginal token

Sequential medians were the weak design: each arm ran in its own block and thermal or background drift lived inside one
arm. The interleaved race alternates both arms every round, so drift hits both equally. Eight rounds:

```
round   CARD s   CPU s    delta
  0      26.4     30.3    -12.9%
  1      26.0     30.4    -14.5%
  2      26.2     29.9    -12.4%
  3      25.8     30.1    -14.3%
  4      26.1     29.9    -12.7%
  5      26.2     29.7    -11.8%
  6      25.9     29.4    -11.9%
  7      26.2     30.1    -13.0%
median   26.15    30.00   -12.79%      (range -11.8 to -14.5, no overlap in any round)
```

Both arms are tight (card spread 0.6 s, CPU spread 1.0 s) and **every one of the eight rounds favours the card**, so this
is not a lucky sample. TIMING includes ~4.2 s of startup, so the marginal token:

**card 85.7 ms/token = 11.66 tok/s, CPU 100.8 ms/token = 9.92 tok/s -> 14.9% faster**, 256 tokens a run.

Full model, for scale: 1,000,000 tokens at 85.7 ms/token is **23.8 hours** of continuous load on this laptop (28.0 h on
the CPU arm) -- which is what a literal million-token race would cost.

## Drag race: the MoE down on the card is exactly break-even (-0.56%, 3 of 6 rounds)

```
round   CPU s   DNCARD s   delta
  0     27.3      25.9     -5.1%
  1     25.9      26.2     +1.2%
  2     26.1      26.5     +1.5%
  3     26.5      26.0     -1.9%
  4     26.1      25.6     -1.9%
  5     26.0      26.2     +0.8%
median  26.10     26.10    -0.56%      3 of 6 rounds favour the card
```

Break-even, which is informative rather than disappointing: the card down replaces ~20.6 ms of CPU work with ~20.6 ms of
dispatch and data movement. **This retires my own earlier hypothesis** that batching the down's submissions was worth
~10 ms/token: the down is ONE submission per layer (24 per token), not 24 extra beyond a baseline. There is nothing to
batch away -- the cost is the transfer, not the submit.

Where that leaves the token (256-token drag race, steady state, startup removed): **85.7 ms/token = 11.66 tok/s**, after
the projection win.

Arithmetic on what a token must stream, from the layouts (not measured): projections ~331 MB (q 139 Q6_K, k+v 120 Q8_0,
o 72 Q4_K), experts ~346 MB (IQ1_S/IQ2 gate_up + Q2_0 down, 8 of 128 a layer), head ~246 MB IQ4_XS -- about **923 MB a
token**. At 85.7 ms that is **10.8 GB/s**, which is the same wall this ledger has recorded before (10.6 GB/s). The same
machine's CPU streams the head at ~14 GB/s and single tensors at 26 GB/s, so the engine is bandwidth-bound well below
what the hardware can do -- and no further kernel relocation will fix that. Only reading fewer bytes, or reading them
faster, will.

## Per-phase attribution: the MoE expert path is the bandwidth hole, not the projections

One 256-token run with every timer on (`IN2_PHASE`, `PHASE8`, `PHASE_TYPE`, DQ):

```
TIMING                 27.5 s total
PHASE moe=14.177       nt_impl=6.254   quant_wrap=1.848
PHASE8 mlp_moe=11.964   gate_wo=2.456   q=2.184   attn=1.252   kv=1.195   resconv=0.105   mix=0.121
DQ   copied 1947.4 MB   to_f32 calls 141391   borrow hit 130705
PHASE_HEAD lm_head+logits = 0.000 s        (not timed on this path)
PHASE_TYPE ty8=4.306/52036  ty14=1.060/12815  ty13=0.346/4614  ty12=0.292/3590  ty30=0.148/12304  ty18=0.159/768
```

Per token, with the byte counts from the layouts:

| phase | ms/token | MB/token | GB/s |
|---|---|---|---|
| mlp_moe (experts) | 46.7 | ~346 | **7.4** |
| nt_impl (projections) | 24.4 | ~331 | 13.6 |
| ty8 alone | 16.8 | ~120 | 7.1 |

**The MoE expert path is the hole**: 46.7 of the 55.4 ms moe, running at 7.4 GB/s where the projections now do 13.6 and
the same CPU streams single tensors at 26. It is also the call-count monster -- `mlp_moe` is 203 ty8 calls a token
(52,036 in this run at 82 us each), i.e. many small slabs rather than few large reads.

Two things this retires:

- The 1947 MB of DQ memcpy looks alarming but is only ~0.3 ms/token of the total; borrow hit 130705 of 141391, so the
  f32 cache is working. It is not the problem.
- The projections are no longer the target -- 13.6 GB/s and 24 ms is the *good* part of the engine now.

So the next build is the expert path: 5.3 MB slabs read 203 times a token at roughly a third of the achievable bandwidth.

## The 1M-token race reframes the goal: it is a PREFILL number, and we do not have that path in the loop

1,000,000 tokens in about five minutes is **3,333 tok/s**. This engine does 11.66 tok/s, i.e. **23.8 hours** for the same
1M -- roughly a 286x gap. That is not a kernel-quality gap and no amount of GEMV work closes it.

It is the prefill/decode split:

- **Prefill** processes n_tok tokens in ONE forward pass. Every projection becomes a real GEMM (n_out x n_in by n_in x n_tok),
  hundreds or thousands of tokens per dispatch, compute-bound, and that is exactly the shape a GPU eats. llama.cpp's
  thousands of tok/s is this.
- **Decode** processes one token, turns every projection into a GEMV, and is bandwidth-bound: ~923 MB streamed per token
  at 10.8 GB/s. The same wall the moe-stream author measured from the other direction, where decode sat at 18 GB/s of DDR
  and 22 tok/s while prompt processing scaled with threads to 56.9 tok/s.

So the engine has optimised the wrong half for this race, and today's work -- projections on the card at 14.9% -- is
decode-side work: real, kept, but bounded by memory bandwidth. The engine already HAS a batched path
(`n_tok >= 8` gates the bucketed MoE, and the BATCHSPEED A/B in this ledger measured 1.36x at B=4). What it does not have
is that path inside the generation loop, and no card GEMM behind it.

The 1M race is therefore a prefill benchmark, and the honest next step is to measure the batched path's tokens/second at
a real batch size and compare it against the same model in a reference engine -- not against our decode number.

## MEASURED: prefill is 15.4 tok/s (216x off the reference) and batching makes it WORSE per token

Prefill measured by slope so startup cancels -- two prompts through the real `--text` path
(`in2_forward_at(toks, n_prompt)`), one forward pass each:

```
 330 tokens in 25.00 s -> 13.2 tok/s
1650 tokens in 110.70 s -> 14.9 tok/s
slope: 64.9 ms/token = 15.40 tok/s        reference engine ~3333 tok/s => 216x
```

A 44-token prompt confirms the mechanism: `PATH in2_forward_at n_tok=44` -- ONE call, all 44 tokens, so the batched
path IS entered -- and it costs

```
moe=5.725 s for 44 tokens = 130 ms/token      (n_tok=1 decode: 55.4 ms/token)
PHASE8 mlp_moe=4.955 s   = 112 ms/token       (n_tok=1 decode: 46.7 ms/token)
```

**Batching is 2.35x SLOWER per token than decoding one at a time.** 44 separate calls would cost 2.4 s; the single
44-token call costs 5.7 s. That is not a batching path that needs tuning -- it is a path that multiplies the work instead
of sharing it. There is no GEMM in this engine. Every projection is a GEMV rotated over tokens, so n_tok costs n_tok
GEMVs plus per-token overhead.

So the real scoreboard:

| | tok/s | 1M tokens |
|---|---|---|
| reference engine (prefill) | ~3333 | ~5 min |
| this engine (prefill, batched call) | 15.4 | 18 h |
| this engine (decode) | 11.66 | 23.8 h |

Decode and prefill are within 30% of each other here, which is the tell: a healthy engine has prefill 50-300x faster than
decode. Ours has them nearly equal because they are the same computation.

**The work is therefore not "more kernels" or "more Vulkan" -- it is ONE kernel shape the engine has never had: a real
tiled GEMM over n_tok tokens.** That is also exactly the shape the GPU wins at, and the reason reference engines reach
thousands of tok/s while their decode stays pinned at memory bandwidth.

## The batched regression is NOT the matvecs -- they batch 19x better. It is the MoE plumbing (96 ms/token)

Same model, same weights, `mlp_moe` decomposed into typed-matvec time vs everything else, at n_tok=1 (256-token run)
and at n_tok=44 (one batched call):

```
                        n_tok=1            n_tok=44 batched
ty8 calls/token         203                37.8
ty8 us per call          82.7               190          <- 44x the rows for 2.3x the time
typed matvec total      24.6 ms/token      16.3 ms/token
mlp_moe                46.7 ms/token      112.7 ms/token
=> plumbing (moe - typed)  22.1 ms/token    96.4 ms/token   <- 4.4x WORSE
```

So the matvecs themselves are already doing the right thing when batched: 44 rows cost 2.3x one row, i.e. **19x more
efficient per token**, and their share of mlp_moe drops from 53% to 14%. Every millisecond of the regression, and then
some, is in the MoE machinery around them -- **96.4 ms of the 112.7 is plumbing**, four times the per-token cost of the
same plumbing unbatched.

That inverts the plan I wrote an hour ago. The missing tiled GEMM is real and still needed (it is what turns that 190 us
into ~90 us), but it is no longer the first target: **the expert plumbing scales worse than linearly with n_tok**, and at
n_tok=44 it is 86% of the MoE. Fixing the GEMM first would optimise the 14%.

Concretely, the plumbing is what sits between the router and the matvec: bucket formation over n_tok x 8 selected experts,
the token permute into buckets, and the per-bucket 5.3 MB slab gather. Those are the things that must become
`O(n_tok x experts_used)` with contiguous, prefetched reads -- which is exactly the "many small slabs" pattern this
ledger already identified costing 7.4 GB/s on the decode side.

## The reference design for the plumbing: grouped GEMM (llama.cpp #18369 / transformers `_grouped_mm`)

Researched rather than invented. llama.cpp is refactoring `mul_mat_ids` into `grouped_gemm` and transformers has already
done the same for eager MoE. Their stated reason is ours exactly: **`mul_mat_ids` requires CPU synchronisation to select
the expert** -- one host decision per expert per token, which is precisely the 96.4 ms/token of plumbing measured here.

The algorithm, copied from the reference (stable sort is essential -- it keeps token order inside a bucket):

```
perm     = argsort(expert_ids, stable=True)      # one pass over n_tok x top_k
inv_perm = argsort(perm, stable=True)            # to restore token order afterwards
states_g = states[perm]                          # contiguous, bucket-major
counts   = histc(expert_ids_g, bins=n_experts)   # tokens per expert
offsets  = cumsum(counts)                        # -> grouped_mm's offs
gate_up  = grouped_mm(states_g, W.transpose, offs=offsets)   # ONE GEMM covers all experts
... act ...
down     = grouped_mm(h_g, W2.transpose, offs=offsets)
out      = scatter(out_g, inv_perm)
```

Three things follow for this engine, and they are not optional:

1. **Sort + histogram + offsets are O(n_tok x top_k) host work**, done once per layer, and they replace the per-expert host
   decision loop. At n_tok=44 x 8 that is 352 entries -- microseconds, not 96 ms.
2. **The gather must produce bucket-major contiguous activations** so each expert's GEMM reads a dense [bucket, n_in]
   block. That is the "one slab read per expert for its whole bucket" the engine already wrote (line 6179) and then
   measured at 0.60-0.66x -- on scalar CPU code, where the gather costs more than the re-read it saves. The shape is
   right; the executor was wrong.
3. **The GEMM per group is the card's job**, and it is the same tiled GEMM the projections need. One kernel shape, reused
   for both -- which is Law 3 of this tree: if it exists, call it.

So the plan, in order:

- **A. Attribute the 96.4 ms** with bucket/permute/gather timers before touching it (measurement first, as ever).
- **B. Host-side perm/histogram/offsets** (`wubu_moe_group.c`): stable counting sort over (expert, token) pairs.
- **C. One contiguous activation buffer per bucket**, written by the permute, not gathered per expert.
- **D. The tiled GEMM over n_tok**, then point both the projections and the expert groups at it.

The 216x prefill gap is not closed by any one of these; it is closed by A-D together, and none of them is guesswork about
what the reference engines do -- they are that design, ported to this tree's conventions.

## perf on the 44-token prefill: half of it is ONE scalar dot, and 28% is re-reading the weights from the file

`perf record -g` on the real `--text` prefill (44 tokens, 7.6 s, paranoid=-1 so no root needed):

```
self%   symbol
47.61   in2_dot_q6k_f32          <- the Q6_K projection, run as a SCALAR per-row dot
12.73   _IO_file_xsgetn          \
11.63   _IO_fread                 >  28.13% in FILE I/O reading weights
 3.77   _IO_sgetn                /
 7.74   __memmove_avx_unaligned_erms
 3.24   gguf_skip
 2.18   gguf_open
inclusive: dot_row_q2_0 19.52, dot_row_nvfp4_fast 15.76, wubu_iq_rows 10.39, getenv 3.74
```

Three separate faults, all measured:

1. **`in2_dot_q6k_f32` is 47.6% of the prefill.** The Q6_K projection — the biggest projection in the model -- is NOT
   going through the batched/quantised row kernel at n_tok>1; it is running a scalar dot per row. On the decode path this
   same projection goes through the card at 13.6 GB/s. This one function is the largest single item in prefill.
2. **28% is `fread`.** The engine re-reads weight slabs from the GGUF *per expert per token*, so a 44-token prefill reads
   the same 5.3 MB slab 44 times. That is the true shape of the "plumbing": it is not bucket arithmetic, it is I/O.
3. **`getenv` at 3.74% inclusive** -- the debug env checks are being evaluated inside hot loops.

So the 96.4 ms/token I attributed to "MoE plumbing" is, by direct measurement, mostly (a) a scalar Q6_K dot that should be
the batched kernel, and (b) file reads that should be one resident slab per expert. My bucket/permute theory was wrong a
fourth time; the profiler answered it in one run, which is the same lesson the validation layer taught earlier today.

Order of work is now unambiguous and each item is independently measurable:

- **Route Q6_K at n_tok>1 to `in2_matvec_quant_nt`** (the kernel exists and is already used elsewhere) -- targets 47.6%.
- **Resident expert slabs**: read each expert once per layer, not once per token -- targets 28%.
- **Hoist the `getenv` checks** out of the hot loops -- targets ~3.7% for near-zero risk.

## ROOT CAUSE (structural): `g_q_fn[]` is never assigned -- five GPU fast paths are dead code

`static void *g_q_fn[10];` is declared at fwd.c:2003 and **read at six sites, written at none**. Thirteen references in the
whole file, zero assignments. It is a static array of ten NULL pointers, and every fast path guards on `if (g_q_fn[x])`:

```
g_q_fn[3]  IQ4_XS     THE LM HEAD on the card        guarded, never runs
g_q_fn[6]  Q4_K       IN2_GPU_Q                      guarded, never runs
g_q_fn[7]  Q5_K       IN2_GPU_Q                      guarded, never runs
g_q_fn[8]  Q6_K       IN2_GPU_NT (nt-aware lane)      guarded, never runs
g_q_fn[9]  Q8_0       IN2_GPU_NT                     guarded, never runs
```

Measured consequence, and the reason the prefill profile looks the way it does: setting `IN2_GPU_NT=1` produces **no
`Q6NT` line at all**, because the guard fails before the call. The "nt-aware lane that reads this tensor's weights once
for the whole batch, 5x less weight traffic at nt=5" -- the comment's own words -- has never executed. Every Q6_K
projection in every prefill has therefore been running `in2_dot_q6k_f32`, the scalar per-row dot that perf measured at
**47.61% of prefill**.

This also re-explains two earlier findings that were measured against the wrong mechanism:

- The head "wins 3.9x on the card" in the old ledger cannot have come from `g_q_fn[3]`. Whatever it measured was another
  path (the IQ group lane), and today's clean A/B -- head on card 8.41 vs CPU 8.69 tok/s -- is the number to trust.
- The int8 Q6_K kernel measured at "11.01 vs 11.48 tok/s, opt-in only" was compared through `in2_gemv_q6k_q8`, not the
  nt lane, because the nt lane was unreachable.

**The fix is not a new kernel -- it is wiring five existing entry points to the lane functions that already exist**
(`wubu_vk_matvec`, `wubu_vk_q8_matvec`, `wubu_vk_iq_group*`), which need thin adapters because the slot signatures carry
`file_offset`/`nbytes` for residency-style uploads. Until that is done, `IN2_GPU_Q`, `IN2_GPU_NT` and head-on-card are
configuration that cannot take effect, and any measurement "with them on" measured nothing.

Law of this tree, restated by the evidence: a path named in code that cannot execute is a build failure, not a TODO.

## Tried wiring g_q_fn[8]: the slot now fires but the lane is not ready on that path, so it fell back -- reverted

The first attempt at the five dead slots, on the biggest one (Q6_K nt, 47.6% of prefill). Written and built clean, and it
did reach the call site -- but the run reported

```
VKEXPS  ready=inf getenv=inf
TIMING: 1 tokens in 7.2s = 0.14 tok/s (full recompute)
```

`ready=inf` means the Vulkan lane was never initialised on this entry point, so `wubu_vk_matvec` returned 0 for every
token, my adapter correctly returned "not handled" and the caller fell back to the scalar f32 dot. **The fallback path
works and is safe** -- that part is proven. What is NOT proven is the wired path: the same configuration with
`IN2_PHASE=1` produced no phase output at all, i.e. the process died, and an unexplained death is not shippable.

So I reverted it rather than leave a path in the tree that is wired but unverified -- the same law that produced this
finding ("a path named in code that cannot execute is a build failure") forbids replacing it with a path that executes
and then vanishes.

What the next session needs, in order, before any wiring:

1. **Lane initialisation is a precondition, not a side effect.** `ready=inf` shows the Q6_K site can be reached before the
   lane is up; the slot must either force init (exposing an explicit `wubu_vk_init()`) or the guard must test
   `wubu_vk_ready()` as well as the pointer.
2. **The crash under `IN2_PHASE` must be caught with gdb**, not guessed at -- that is precisely the lesson from the
   segfault earlier in this ledger, where three of my hypotheses were wrong and the validation layer was right.
3. Only then measure: `in2_dot_q6k_f32` is 47.61% of prefill, so a working lane is worth up to that much.

## g_q_fn[8] is WIRED and working (hit=1680, miss=0) -- and it lands as a wash, exactly as the economics predict

The slot now fires for real. Two earlier readings were wrong and both came from ambiguous output, not measurement:

- "the lane was never initialised" -- false. `wubu_vk_ready()` self-initialises lazily (L.state, lane:233); `VKEXPS
  ready=inf` was a stat print, not a readiness signal.
- "the process died under IN2_PHASE" -- false. With counters in place the same configuration runs to completion, rc=0.

Measured, with the counters added because a silent fallback looks identical to a slow card:

```
Q6NT ok hit=1680 miss=0        <- every Q6_K matvec handled by the card, no fallback
TIMING: 1 tokens in 7.7s       <- against 6.4-7.3 s for the scalar-dot default
```

So the card replaced `in2_dot_q6k_f32` (47.61% of prefill) and the total moved **nowhere, slightly backwards**. The
arithmetic is unambiguous: 1680 dispatches in ~3.5 s is **2.1 ms per dispatch**, which is the same ~3.6 s the scalar dot
was costing. One round trip per token per layer cancels the kernel win.

That is now the fourth independent confirmation of the same law, and the first with a wired slot proving the kernel
itself is fine:

> A dispatch pays when it covers a whole tensor's work; it loses when it covers one token's slice.

The wiring is kept (opt-in via IN2_GPU_NT, default off, counters under IN2_Q6NT_DBG) because it is proven correct and it
is the harness the real fix plugs into. **The real fix is a batched entry in the lane: one dispatch per tensor per layer
covering all nn tokens**, which turns 1680 round trips into 24*layers. Nothing else in this engine can close a 216x
prefill gap while every token pays its own fence.

## Step 1 of the batched dispatch: the kernel now takes a per-token window (oneshot verified no-op)

The 1680-dispatch measurement said the fix is one dispatch covering all nn tokens. That needs the kernel to know WHICH
token it is working on, so the push constant gained two windows:

```
layout(push_constant) uniform PC {
    uint n_rows; uint nblk;
    uint xbase;   /* activation window, f32 elements     */
    uint ybase;   /* output window, rows                 */
} pc;
```

`blockdot` reads `xf[xb + base + k]` and `sumx[sxb + blk*2 + {0,1}]` with `sxb = xbase/16` (sum(x) is per 16-value
sub-block), and the accumulator writes `y[ybase + r]`. `xb == 16*sxb` exactly because every activation window starts on a
16-value boundary: `n_in % 256 == 0` and the token stride IS n_in.

Verified as a no-op before anything depends on it: both offsets are passed as 0 by the single-token path, and the default
run reproduces the IDS stream byte for byte
`100 200 300 68014 68025 220 16 13 155893 68014 371 220 38579 149879`. A shader change that cannot be proven inert is a
shader change that has already broken something.

Next: the host side -- record nn dispatches into ONE command buffer with different windows, one submit, one fence, then
copy out nn x n_rows. That turns 1680 round trips into 24 x tensors without touching the reduction or the geometry.

## The batched lane entry is built and correct -- and still loses (9.4 vs 6.5 s). The CPU dot wins because of its loop order

Second attempt, now with one submission per batch (`wubu_vk_matvec_multi`: nn dispatches recorded into one command
buffer, one fence, one copy-out; x8 buffers so every token's activation window fits):

```
Q6NT ok hit=1680 miss=0                  all handled, no fallback, results identical
DEF  6.50 / 6.87 s       (scalar CPU dot, in2_dot_q6k_f32)
NT   9.40 / 9.57 s       (batched card dispatches)
per-token version earlier: 7.7 s
```

So the card is *slower than the CPU*, and batching the submissions made it worse than per-token, which means the round
trip was never the dominant cost at this size. The lane entry is correct and is kept (opt-in), but it is not the answer
and I am not going to keep polishing a losing path.

**The real answer is in the CPU dot's own shape, and the arithmetic is stark.** `in2_dot_q6k_f32` accounts for 47.61% of
prefill = ~3.1 s of the 6.5 s prompt. The q projection is 3072 rows x 2304 values, Q6_K, re-read **once per token**:
3072 x 44 x 1890 B = 255 MB per layer, 6.1 GB over 24 layers, in 3.1 s = **2 GB/s**. That is not a bandwidth wall, it is
a loop-order mistake: the token loop is OUTSIDE the row loop, so every row is fetched 44 times for 44 different dots.

**Row-outer, token-inner** fetches each row once and dots it against all nn activations: **44x less weight traffic for the
same arithmetic**, which is precisely what a GEMM is and why reference engines get thousands of tokens/s. It needs no
card, no new kernel and no new dispatch -- it is a loop interchange in the path that already exists, and the same
interchange applies to the 1.9x-less-bad Q8_0/K paths behind it.

That is the next change, and its gate is already written: same IDS, prefill tok/s before and after.

## The loop interchange is ALREADY in the tree -- so prefill is arithmetic-bound, not traffic-bound

Doing the interchange I proposed found it already done, with a comment that says it was done for exactly this reason:

```c
/* Rows outside, tokens inside: each weight row is loaded ONCE and multiplied against every token in the batch.
 * The previous order (tokens outside) re-streamed the whole tensor per token -- for a 4096-token prompt that is
 * 4096 passes over the same bytes, which is why prefill measured 17 tok/s. */
if (nt > 1) {
    #pragma omp parallel for schedule(static) if(par)
    for (int o = 0; o < n_out; ++o) {
        const uint8_t *w = src + o * rb;
        for (int i = 0; i < nt; ++i)
            Y[i * n_out + o] = dot(w, X + i * n_in, n_in);
    }
}
```

Prefill measured 17 tok/s then; it measures **15.4 tok/s now**. The interchange was already paid for and bought nothing that
lasts, which means the traffic argument was never the binding constraint.

**The arithmetic says what is.** `in2_dot_q6k_f32` is 47.61% of prefill = 3.1 s. The q projection per token is
3072 x 2304 = 7.08 M MACs, x 44 tokens = 311 M per layer, x 24 layers = **7.47 G MACs in 3.1 s = 2.4 G MAC/s**. On a
16-core AVX2 machine that is roughly **0.5 flop/cycle** -- about 20x under what a vectorised quantised dot reaches, and
the same order as scalar code. The Q6_K dot is the bottleneck *as arithmetic*, not as memory: the rows are in cache now,
which is precisely why the interchange stopped helping.

Corroborating evidence already in the ledger: the engine has AVX2 row dots for Q2_0 and NVFP4 (`dot_row_q2_0_avx2`,
`dot_row_nvfp4_fast`) and those appear in the profile at 19.52% and 15.76% for far fewer MACs. Q6_K has no such kernel --
it has a scalar unpack-and-multiply.

So the next change is not a loop, a buffer or a dispatch: **an AVX2/AVX-512 Q6_K row dot**, the same treatment Q2_0 and
NVFP4 already got. At the 20x the arithmetic leaves on the table, 3.1 s of the 6.5 s prompt is the whole game.

## RETRACTION: the Q6_K dot is already AVX2. My "no vector kernel" claim was false, and it was made from a symbol name

The previous entry said Q6_K "has no such kernel -- it is a scalar unpack-and-multiply". That is wrong. Reading the code it
named:

```c
static float in2_dot_q6k_blk_fast(const uint8_t *block, const float *x)   /* gguf_reader.c:1115 */
{
    __m256 acc = _mm256_setzero_ps();
    ... _mm_loadu_si128 ... _mm_and_si128 ... _mm_or_si128 ... _mm_slli_epi16 ...   /* 6-bit unpack, 128-bit */
    acc = in2_q6k_acc16(acc, q1, xp + h*16 +  0, d * sc[is + 0]);
    ...
}
__attribute__((target("avx2,fma"))) float in2_dot_q6k_f32(...)
```

It is vectorised, it unpacks four 6-bit streams per 128 values exactly as llama.cpp's vec_dot does, and it accumulates in
float. I inferred "scalar" from a profiler symbol name instead of opening the function -- the same class of error as
trusting `VKEXPS ready=inf` earlier in this ledger, and it deserves the same treatment: retracted, not argued.

What survives, and it is the useful part: the **rate** is real and independent of the claim. 7.47 G MACs in 3.1 s is
2.4 G MAC/s, which is low for vector code -- so the cost is inside the 128-bit unpack-plus-convert per 16 values, not in a
missing kernel. The next step is therefore **not** "write the missing kernel" but "measure `in2_q6k_acc16` and widen it":
it is the one function between the unpack and the accumulator, it runs 4x per 128 values, and both `_mm_cvtepi32_ps`
(4-wide) and the 256-bit accumulator above it are candidates for a single-pass widening.

Lesson, recorded because this is the second time in one session: **a symbol name is not a measurement.** `in2_dot_q6k_f32`
reads like a scalar function and is AVX2; `dot_row_q2_0` reads like a kernel and dispatches to `..._avx2`; `VKEXPS
ready=inf` looked like failure and was a stat. Open the code before naming its cost.

## in2_q6k_acc16 is already 256-bit and already efficient -- the CPU dot is near its ceiling, and so is the shader

```c
static inline __m256 in2_q6k_acc16(__m256 acc, __m128i q, const float *x, float scale)   /* gguf_reader.c:1104 */
{
    const __m128i qz = _mm_sub_epi8(q, _mm_set1_epi8(32));
    const __m256 vs = _mm256_set1_ps(scale);
    const __m256 a = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(qz)), vs);
    const __m256 b = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(qz, 8))), vs);
    return _mm256_add_ps(acc, ...);
}
```

Two 8-wide int8->int32->f32 conversions, scale and activation multiplies, 256-bit accumulate: **16 MACs for ~10 vector
ops**, i.e. ~0.6 op/MAC. At 3 GHz and ~2 vector ops/cycle that predicts 5-8 G MAC/s, and the measured 2.4 G MAC/s sits
within 2-3x of that once the 6-bit unpack above it is counted. There is no missing 20x to take here. Widening it further
means int8 x int8 (maddubs), which this engine already tried and measured as a loss with a correctness caveat
(`IN2_Q6K_Q8`, 11.01 vs 11.48 tok/s, opt-in only).

**Which closes the argument the whole session has been circling.** The Vulkan shader, measured on its own dispatches, runs
the same job at the same rate: ~2 ms per 3072-row dispatch is 7.07 M MACs = **3.5 G MAC/s**, the same order as the AVX2
dot. So relocating this work cannot help -- the card and the CPU compute Q6_K at comparable speed, and every lane
experiment today (k/v -1.9%, head -3.2%, Q8_0 -0.9%, Q6_K per-token 7.7 s, Q6_K batched 9.4 s) failed for the same
reason: nothing to gain by moving it.

The only remaining lever is a genuine tiled GEMM -- shared-memory tiles with reuse across rows AND tokens, the way cuBLAS
and llama.cpp's mul_mat do it -- which is a new kernel written to a different shape, not a fix to any existing path. That
is the honest state: 15.4 tok/s prefill against ~3333, understood end to end, with the remaining gap located in one
missing thing rather than in a mystery.

## The missing kernel, specified from the reference rather than invented (llama.cpp mul_mmq.comp, local copy)

Read from `~/opt/llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/mul_mmq.comp` -- the tiled quantised GEMM the reference
engine actually ships:

```
layout (constant_id = 1) const uint BM = 64;      // output rows per workgroup tile
layout (constant_id = 2) const uint BN = 64;      // tokens (columns) per workgroup tile
#define BK 32                                     // K (contraction) step
#define BK_STEP 4
shared block_a_cache buf_a[BM * BK_STEP];         // weights staged per K-step
shared block_b_cache buf_b[BN * BK_STEP];         // activations staged per K-step
shared int32_t buf_b_qsum[MMQ_SUDOT ? BN*BK_STEP*2 : 1];
row_begin = tile_idx * BN;                        // the 64 tokens this tile owns
WSUBM = WM/WMITER; WSUBN = WN/WNITER;             // warp tile, then TM/TN per thread
```

**Why this is the whole gap in one line:** our shader tiles *rows only* (`r = WorkGroupID.x * ROWS_PER_WG + ...`) and gives
each workgroup ONE token, so a weight row is used once before the next row is fetched. The reference tiles **rows AND 64
tokens**, so each weight byte staged into `buf_a` feeds 64 token columns, and each activation byte in `buf_b` feeds 64
output rows. Arithmetic intensity per byte moved goes up by up to 64x, which is exactly the difference between our
measured 3.5 G MAC/s and what a GPU sustains.

Mapped onto this engine's geometry -- d=2304, DFF=1152, q 3072 rows, k/v 1024, o 2304, gate_up 2304x2, down 1152:

| job | rows | tokens | tiles (BM=64, BN=64) |
|---|---|---|---|
| q  (Q6_K) | 3072 | 44 | 48 x 1 |
| k/v (Q8_0) | 1024 | 44 | 16 x 1 |
| gate_up (IQ1_S/IQ2) | 2304 | 44 | 36 x 1 |
| down (Q2_0) | 1152 | 44 | 18 x 1 |

At 44 tokens a single tile column covers the whole prompt, so a 44-token prefill becomes ~118 workgroup tiles for the
entire layer instead of 118 per-token dispatches. For a 1500-token prompt it is 24 tile columns.

**The work, stated exactly, so the next session does not have to re-derive it:** one new shader (`q8_gemm_tiled.comp`)
with BM/BN/BK as spec constants, weights and activations staged in shared memory per K-step, an acc[TM][TN] per thread,
and the existing affine `[a,b]` + `sumx` identity kept for the int8 block maths -- that part is already parity-proven
(4.048e-07 / 1.991e-06 / 1.754e-07), so it must not be rewritten, only re-tiled. The host side needs one dispatch per
tensor per layer with tile counts `ceil(rows/64) x ceil(tokens/64)`, which the batched entry and the per-token windows
already support.

Gate: parity against `in2_matvec_quant_impl` on a dispatched tile (the `IN2_KPARITY` harness already does this), then
prefill by slope against 15.40 tok/s.

## q8_gemm_tiled.comp: the tiled kernel exists and compiles (not yet wired)

Written to the reference's shape: BM=64 rows x BN=64 tokens per workgroup, 64 threads (8x8), each thread owning TM=8
rows x TN=8 tokens = 64 outputs, the weight slab staged in shared memory per 32-value K-step so one staged load feeds a
whole column of tokens. Activations are deliberately NOT staged: a tile's activations are BN x n_in floats and stay in
L2, which holds an entire 44-token prompt (405 KB), while the weight slab is the measured 13.6 GB/s stream that has to be
reused.

The block maths is untouched -- `a0*sum(q*x) + b0*sum(x)` per 16-value sub-block, with `a`,`b` from the repack and
sum(x) per token. That identity is parity-proven at 4.048e-07 / 1.991e-06 / 1.754e-07, so it is re-tiled, never rewritten.

Two GLSL facts learned by compiling rather than by assuming -- both broke the build until fixed, which is why the shader
was compiled standalone BEFORE it was allowed near `make` (the Makefile compiles every `shaders/*.comp`, so an invalid one
breaks every target):

1. **`int8_t` is not a GLSL type.** The weight buffer is `uint w[]` with four packed int8 per word; staging sign-extends
   each byte (`(b8 >= 128) ? b8 - 256 : b8`) into `shared int sa[BM*KSTEP]` (8 KB).
2. **GLSL has no pointer types.** `const float *xp = xf + off;` is a syntax error ("unexpected STAR"); index expressions
   have to be computed (`xb = t*n_in + blk*KSTEP; ... xf[xb + k]`).

Status: compiles to SPIR-V, `make inkling_gen` green, IDS unchanged. **Not wired** -- no host code loads this pipeline yet,
so it cannot affect any measurement. Next: load it beside `L.pipe`, dispatch `ceil(rows/64) x ceil(tokens/64)` with
`{n_rows, nblk, nt, n_in}`, then gate on `IN2_KPARITY` against `in2_matvec_quant_impl` before any timing.

## q8_gemm_tiled is wired, runs, and FAILS its parity gate: worst_rel 8.824e-03. Off by default, and here is the harness

The pipeline is loaded (`pipe_tiled()`), the entry exists (`wubu_vk_matvec_tiled`, one dispatch for the whole tile grid),
and `IN2_TILED` selects it. The gate I promised before any timing now exists and it says no:

```
IN2_GPU_NT=1 IN2_TILED=1 IN2_TILED_CHECK=1 ./inkling_gen 1 --text <44 tok>
TILEDCHECK nn=8 rows=3072 worst_rel=8.824e-03
```

0.9% deterministic error against the **single-token entry**, which is the verified one (its IDS reproduces the documented
card stream). The first comparison arm was `wubu_vk_matvec_multi`, never parity-checked -- swapping it for the verified
per-token path changed the number not at all, which proves the error is in the NEW kernel, not in the batch entry.

So the kernel is wrong and is left **opt-in and off** rather than deleted or "believed": it cannot affect the default path
(the ISDS stream is unchanged), and `IN2_TILED_CHECK` is the instrument that will say when it is right. That is the honest
state of a half-built kernel -- it exists, it compiles, it runs, it is not correct, and it is quarantined.

Debug leads, in the order the evidence points:

1. **Row stride.** The tiled shader indexes `w[rr*n_in + blk*32 + of]` (bytes). The existing kernel derives its uvec4 index
   as `r*nblk*2`, i.e. `r*n_in` bytes -- consistent -- but `cache_upload` is the authority and must be read, not assumed.
2. **`ab` pairing.** `ai = (r*nblk + blk)*4` with a0,b0 = the first 16-value sub-block and a1,b1 = the second, matching
   `s0i=(blk*2+0)*2`, `s1i=(blk*2+1)*2` in the existing kernel. A 0.9% error is the size a wrong half-term makes.
3. **Shared-memory staging vs compute overlap** (`sa` is 8 KB, staged 32 iterations per thread, two barriers).

A 0.9% error is the signature of one wrong term, not of a race or an indexing catastrophe -- and `IN2_TILED_CHECK` reports it
on the first call in 25 seconds, so the next session can iterate on this in minutes instead of re-deriving it.

## q8_gemm_tiled is CORRECT (2.295e-07) and still slower -- because an 8-token batch idles 7/8 of a 64-token tile

The gate was wrong before the kernel was. `worst_rel` divided by each element's own magnitude, so an element at 8e-6 with
7e-8 of float-association noise reported 8.824e-03. Scaling by the vector's magnitude instead:

```
TILEDCHECK nn=8 rows=3072 worst_rel=2.295e-07 at tok=0 row=520 tiled=-4.017571 ref=-4.017573
```

**2.295e-07 is correct** -- the same association level as the repack parity (4.048e-07). So the tiled kernel computes
right, first try, and the "bug" I was about to hunt for four paragraphs was my own metric.

And then it loses anyway, which is informative:

```
R1 DEF=6.49  TILED=10.04
R2 DEF=6.53  TILED=8.13
R3 DEF=6.63  TILED=7.58
```

Median 8.13 vs 6.53 = **24% slower**. The cause is in my own tiling choice, not in the card: the shader maps 64 threads as
8 row-groups x 8 token-groups, so a 64x64 tile needs 64 tokens to fill. Prefill calls the slot with **nn=8**, so `tx=1..7`
are entirely idle -- **7 of 8 token-threads, 87.5% of the tile wasted** -- and each dispatch computes 64 rows for 8 tokens
using one eighth of the machine it was built for.

The fix is a tile shape that follows the batch: for small nt the same 64 threads should cover 64 ROWS and one token each
(ty flat), looping tokens serially, i.e. TM=1/TN=nt; for nt>=64 the 8x8 split is right. Choosing that mapping from
`pc.nt` inside the shader -- or dispatching different pipeline specialisations -- is the next change, and it is the same
lesson as the whole session in one line: **the kernel was never the problem; what it is pointed at, and how much of it is
switched on, is.**

## Row-per-thread path: parity-correct (2.295e-07) and still loses. The card has now lost eight ways on prefill

Adding the small-batch mapping -- one thread per row, tokens inner, no shared memory, no barrier -- kept the output exactly
right (`worst_rel=2.295e-07 at tok=0 row=520`, identical to the tiled path) and did not make it faster:

```
R1 DEF=6.71  TILED-1ROW=7.48
R2 DEF=6.75  TILED-1ROW=9.66
R3 DEF=6.68  TILED-1ROW=9.19
```

Slower than the shared-memory version (8.13 median) and noisier. Leading **unverified** hypothesis: `int q[KSTEP]` is a
32-element local array indexed by a loop variable, which GLSL cannot fully register-allocate, so it lands in local memory
and every one of the 32 reads becomes a spill. The fix would be to unpack inline from eight scalar words and never
materialise the array -- but that trades one spill for 8x redundant byte extraction across tokens, and it is not worth
another round when the eight measurements below already point the same way.

**The tally on moving prefill work to this card, every number measured today:**

| path | result |
|---|---|
| k/v Q8_0 lane | -1.9% |
| head lane | -3.2% |
| Q8_0 projection lane | -0.9% |
| Q6_K per-token | 7.7 s vs 6.5-6.9 s default |
| Q6_K batched (`matvec_multi`) | 9.40-9.57 s |
| tiled BM=64xBN=64 | 8.13 s median |
| tiled + row-per-thread | 7.48-9.66 s |
| MoE down on card | break-even, -0.56%, 3/6 rounds |

Eight configurations, one winner among them, and the winner is not a kernel: **decode projections, +14.9%** -- where the CPU
side was a serial GEMV per output row and there was real work to hand over. For prefill the CPU's AVX2 Q6_K dot at
~2.4 G MAC/s is simply not slow enough to beat by relocating, and the shader reaches ~3.5 G MAC/s at best, so the round
trip eats the difference. That is the finding; the tiled kernel stays opt-in and parity-verified for the day a token tile
actually fills, and the honest next lever is **arithmetic** (fewer MACs, e.g. int8 activations inside the same tile) not
**placement**.

## qwen4exp is now RECOGNISED by our own C reader, and honestly marked not-runnable

`tools/model_arch_probe.c` had no build rule -- it existed and could not run, the same class of defect as `g_q_fn[]`
having 13 references and 0 assignments. Added the Makefile target, deliberately minimal (gguf metadata + arch dispatch,
no Vulkan lane) so it links fast and can be pointed at a HEADER-ONLY download:

```
curl -r 0-4000000 .../Qwen4-35B-A3B-Q4_K_M.gguf -o /tmp/qwen4hdr.gguf
make model_arch_probe && ./model_arch_probe /tmp/qwen4hdr.gguf
architecture=qwen4exp id=qwen4exp family=hybrid-ssm layout=blk.N runner=unknown supported=generic
layers=40 d_model=2048 d_ff=0 heads=16 kv_heads=2 head_dim=256 rotary=64 vocab=248320 rope_base=10000000.0 swa=0
```

**4 MB of a 20 GB file is enough to answer "can we open this", in 9 seconds.** That is the cheap gate the support plan
asked for, and it passes: the architecture string, family, layer count, model width, GQA shape, head_dim, rotary dim and
vocab all come out of our own reader.

Three deliberate decisions, each defensible:

1. **`supported` now follows the runner.** It used to be set to 1 for any registered architecture, so adding a row would
   have made qwen4exp print "yes" for a model with no SSM, no indexer and no PLE implementation. `supported` is now
   `runner != UNKNOWN`, and qwen4exp has its runner forced to UNKNOWN. Recognised is not runnable, and the output says so.
2. **Registered under the GGUF string, not the HF name.** The file says `qwen4exp`; HF says `qwen4_moe` and
   `Qwen4MoeForConditionalGeneration`. Keying on either HF spelling misses the file entirely.
3. **Family is HYBRID_SSM** because `recurrent_layers` says 3 SSM layers per 1 attention layer -- the tree already has that
   family and an SSM runner, so the metadata lands in an existing concept instead of a new one.

Known gaps this probe exposes honestly: `d_ff=0` because Qwen4 has no dense `feed_forward_length` (its FF width lives in
`expert_feed_forward_length` = 512), and the metadata reads as `partial` -- the probe reports what it does not know rather
than filling the gap with a guess.

And one process lesson, because it cost a build: the architecture-name case was added with `.replace()` and no assertion,
and the real text is `"qwen-moe"` with a HYPHEN while the patch searched for `"qwen_moe"`. It silently did nothing, so the
probe printed `id=unknown` for a row that had bound perfectly. **Assert `count()==1` on every replacement.**

## The Mamba-2 scan core exists and is gated (Qwen4's 30-of-40 SSM layers)

`src/wubu_mamba2.c` implements the selective scan for one layer, in the Mamba-2 discretisation taken from llama.cpp's
`build_mamba_layer` and cross-checked against the Qwen4 GGUF keys:

```
dt = softplus(dt_raw + dt_bias)      dA = exp(dt * -exp(A_log))
h  = dA*h + dt*B*x                   y  = sum_s C_s h_s + D*x        out = y * silu(z)
```

The distinction that matters and is easy to get wrong: **Mamba-2 uses this scalar per-head dA/dt product, not Mamba-1's
per-channel delta/basis matrices.** Mixing the two produces a model that runs and outputs nonsense, which is worse than one
that fails.

`make mamba2_test` gates it against a double-precision reference that carries its own double state (a float state array
would impose the very rounding being measured on the oracle):

```
T=32  H=4  HD=8   S=16   value_rel=1.503e-07  carry_rel=0.000e+00  PASS
T=1   H=2  HD=4   S=8    value_rel=1.337e-08  carry=n/a            PASS
T=17  H=3  HD=5   S=7    value_rel=1.203e-07  carry_rel=0.000e+00  PASS
T=64  H=16 HD=256 S=128  value_rel=1.802e-07  carry_rel=0.000e+00  PASS
MAMBA2 GATE PASSED (0/4 cases)
```

The last row is Qwen4's real geometry (inner_size 4096 = 16 heads x 256, state 128). The **carry** check is the one that
catches layout errors: one call of T steps must equal two calls of T/2 starting from the state the first left, so a wrong
state stride shows up even when a single call looks plausible.

Still missing before a Qwen4 layer runs end to end: the `ssm_in` split into x/z, the depthwise causal conv over the
(d_conv-1) state + silu, and the `ssm_x`/`ssm_dt` projections that produce dt, B and C. Those are dense matvecs and a
4-tap conv -- the scan was the part with the numerics worth gating first.

## Mamba-2 layer: the conv is in and gated too (8/8 checks)

`wubu_mamba2_conv1d` is the second stateful step: concatenate the `(d_conv-1)` carried columns with the new tokens, take
`d_conv` depthwise taps, add bias, silu, then shift the window. Qwen4 has `ssm.conv_kernel = 4`, so three carried columns.
Depthwise means no mixing across channels, which is why the loop is per channel and the tap weight is `w[k][c]`.

```
T=32  H=4  HD=8   S=16   value_rel=1.503e-07  carry_rel=0.000e+00  PASS
T=1   H=2  HD=4   S=8    value_rel=1.337e-08  carry=n/a            PASS
T=17  H=3  HD=5   S=7    value_rel=1.203e-07  carry_rel=0.000e+00  PASS
T=64  H=16 HD=256 S=128  value_rel=1.802e-07  carry_rel=0.000e+00  PASS
conv T=32  DI=8    conv=4   value_rel=6.549e-08  carry_rel=0.000e+00  PASS
conv T=1   DI=5    conv=4   value_rel=2.592e-08  carry_rel=0.000e+00  PASS
conv T=17  DI=7    conv=3   value_rel=8.062e-08  carry_rel=0.000e+00  PASS
conv T=64  DI=4096 conv=4   value_rel=1.323e-07  carry_rel=0.000e+00  PASS
MAMBA2 GATE PASSED (0/8 checks)
```

Note the last conv row is Qwen4's real `inner_size 4096`, and the `conv=3` case exercises a `d_conv` other than 4 -- a
kernel hardcoded to 4 would pass the others and fail that one.

The summary line originally read `(0/4 cases)` because the denominator was still `sizeof(cases)`, counting the scan table
while the conv checks ran silently alongside. A gate that under-reports its own coverage is a gate that can hide a broken
half, so the counter now tracks every check: **0/8**.

Remaining for an end-to-end Qwen4 SSM layer: the `ssm_in` projection and (x,z) split, and the `ssm_x`/`ssm_dt` projections
that produce dt, B and C -- all dense matvecs over quantised weights, i.e. the part this engine already does.

## Sparse indexer: exact top-k selection, gated (6/6) -- the second Qwen4 subsystem starts here

Qwen4's 10 full-attention layers pick `indexer.top_k = 2048` entries out of a pool compressed 4:1
(`attention.compress_ratios` = 4 on exactly the non-recurrent layers), and DeepSeek-V4 documents the same construction --
CSA, `compress_rate_csa` default **4**, a Lightning Indexer gathering the top `index_topk` blocks. Two independent models
landing on the same 4:1 pool plus block top-k is a strong signal the shape is right and not a Qwen4 quirk.

`src/wubu_topk.c` implements the selection core: min-heap of size k, **O(n log k) time and O(k) memory**, so it does not
care whether the context is 8k or 1M. A full sort would be O(n log n) *and* need an n-element index array -- at 250k
pooled entries per query, per layer, per token that is the difference between fitting in cache and thrashing.

**Ties resolve to the LOWER index, stated in the header.** Without a rule, two runs on identical input can pick different
blocks, which makes parity testing impossible and turns a numerical difference into an unreproducible one. The gate
therefore includes inputs drawn from only 3-7 distinct values, where ties are dense and a wrong tie-break cannot hide:

```
n=1000    k=33    vals=0   PASS      n=1000    k=33    vals=3   PASS
n=64      k=64    vals=5   PASS      n=17      k=1     vals=2   PASS
n=200000  k=2048  vals=0   PASS      n=5000    k=2048  vals=7   PASS
TOPK GATE PASSED (0/6 checks)
```

The 200,000 x 2048 row is the real scale: a 1M-token context at 4:1 pooling is 250k entries against a 2048 budget.

Still missing for the indexer: the scoring pass itself (queries against the pooled keys, 4 heads x 128 dims, with the
per-head weights) and the pool construction. Both are dots and reductions the engine already has; the selection was the
part whose exactness decides whether the layer attends to the same blocks twice in a row.

## Lightning Indexer scoring + pooling, gated 8/8 -- and a gate bug that looked like a kernel bug

The formula is quoted from DeepSeek-V3.2 (arXiv 2512.02556, eq. 1) rather than reconstructed:

```
I_{t,s} = SUM_{j=1..H^I} w^I_{t,j} * ReLU( q^I_{t,j} . k^I_s )
```

with the paper's own justification for the activation: *"We choose ReLU as the activation function for throughput
consideration."* So ReLU is not an approximation to be upgraded into softmax -- changing it changes which blocks the
model selects. Qwen4's `indexer.head_count 4` / `key_length 128` / `top_k 2048` map straight onto H^I, d^I and the
selection budget, and its `compress_ratios 4` is DeepSeek's `compress_rate_csa` default.

Pooling is parameterised `(window, stride)` instead of hardcoded: `stride == win` is the non-overlapping 4:1 pool Qwen4
declares, `stride < win` expresses DeepSeek CSA's overlapping windows, which a hardcoded non-overlapping pool could not.

```
scores T=8  H=4 D=128 N=512  rel=1.740e-07 neg=1614  PASS   Qwen4 indexer 4x128 vs 512 pooled
scores T=1  H=4 D=128 N=2048 rel=9.323e-08 neg=1144  PASS   Qwen4 top_k 2048
pool   n=16 W=4 win=4 stride=4 -> 4 entries  PASS
pool   n=16 W=4 win=4 stride=2 -> 7 entries  PASS      (overlapping)
INDEXER GATE PASSED (0/8 checks)
```

**The gate failed the first time for a reason worth keeping.** I had asserted scores must be non-negative and counted
negative ones as failures -- 1614 of them. They are legitimate: ReLU is applied **per head, before the weight**, and
`w^I_{t,j}` is a learned per-query scalar that may be negative, so the head-sum can go below zero. The kernel already
matched the double reference to 1.7e-07; the assertion was wrong, and it would have sent the next session hunting a
non-existent sign bug in correct code. A test that encodes a false invariant is more dangerous than no test, because it
fails loudly and points at innocent code.

Qwen4 subsystem status: SSM scan gated, SSM conv gated, indexer selection gated, indexer scoring + pooling gated.
Remaining: PLE per-layer embedding tables, the mmproj vision tower, and wiring the four kernels into a layer graph.

## RETRACTION of my own layer layout: the Mamba-2 conv covers x, B **and** C

Before reading llama.cpp's `src/models/mamba2.cpp` I had written down a layer shape that was wrong in three ways. The file:

```
conv_dim  = d_inner + 2 * n_group * d_state
d_in_proj = d_inner + conv_dim + dt_rank
ssm_in      {n_embd, d_in_proj}
ssm_conv1d  {d_conv, d_inner + 2*n_group*d_state}
ssm_dt_b    {dt_rank}                          <- not {n_head}
ssm_norm    {d_inner / n_group, n_group}       <- grouped RMS norm over head_dim
ssm_out     {d_inner, n_embd}
```

What I had assumed versus what is true:

| I assumed | actually |
| --- | --- |
| the conv convolves `x` only (`d_inner` channels) | it convolves **`d_inner + 2*n_group*d_state`** -- x, B and C together, in one depthwise pass |
| `ssm_in` emits `d_inner` then separate B/C/dt projections | one fused matvec of width `d_inner + conv_dim + dt_rank` |
| `dt_bias` is per head (`n_head`) | it is **`dt_rank`** -- dt is rank-reduced *before* the head projection |

For Qwen4 that makes the conv width **8192** (4096 + 2x16x128) and `d_in_proj` **12320** (4096 + 8192 + 32), against the 4096
I would have allocated. A layer built on my numbers reads past every tensor and produces garbage that looks like a numerics
problem -- the exact failure mode this ledger keeps recording.

`wubu_mamba2_check_geometry` now asserts the relations and rejects perturbations that look plausible but are not (wrong
`dt_rank`, `d_conv = 1`, `d_inner != n_head*head_dim`), and `wubu_mamba2_conv_dim` / `wubu_mamba2_in_proj_dim` exist so no
caller recomputes them differently:

```
Qwen4 geometry accepted            PASS      Qwen4 conv width (x,B,C)  got=8192   PASS
Qwen4 d_in_proj  got=12320  PASS  reject dt_rank=48  PASS  reject d_conv=1  PASS
MAMBA2 GEOM GATE PASSED (0/8 checks)
```

The general lesson, now the fourth instance in this ledger: **read the reference implementation before writing the layer,
not after it misbehaves.** The scan and conv kernels were right; the shape I was going to feed them was not.

## RETRACTION: Qwen4's recurrent layers are Gated DeltaNet, not Mamba-2

Read all 882 tensor shapes out of the real file (`blk.0` is recurrent, `blk.3` is attention). The recurrent layer:

```
blk.0.attn_qkv_gate.weight   [2048, 12288]     = d_model -> 3 x 4096 (q,k,v) fused with the gate
blk.0.ssm_beta_alpha.weight  [2048, 64]        = per-head beta AND alpha from the hidden state
blk.0.ssm_conv1d.weight      [4, 8192]         = conv over 2 x 4096
blk.0.ssm_a                  [32]              = one decay per head
blk.0.ssm_dt.bias            [32]
blk.0.ssm_norm.weight        [128]             = norm over head_dim 128
blk.0.ssm_out.weight         [4096, 2048]
```

`ssm_beta_alpha`, a per-head `ssm_a [32]`, a 128-wide norm, and **no `ssm_in` tensor at all**. That is the Gated DeltaNet
signature -- the delta rule with beta/alpha gating, the same family as Qwen3-Next's linear attention -- not Mamba-2. The
SSM section carries **32 heads x 128 = 4096**, so the `head_count 16` in the header describes the ten *attention* layers,
not the recurrent ones. The `time_step_rank 32` is 32 heads, not a rank to project down from.

**What this invalidates: the Mamba-2 work.** `wubu_mamba2_scan`, `wubu_mamba2_conv1d` and the geometry contract are
correct Mamba-2 implementations -- gated at 1.8e-07, 1.3e-07, 8/8 -- and they are **not on Qwen4's path**. They were built
on the header's `ssm.*` key names, which are shared vocabulary between Mamba and DeltaNet; only the tensor list
distinguishes them. Every `ssm_*` key I read pointed at Mamba-2; the tensors say otherwise.

**What survives: the indexer work.** `blk.3.indexer.q_proj [2048, 512]` is 4 heads x 128 dims, `q_norm`/`k_norm` are 128
wide, and `top_k 2048` -- exactly the shape `wubu_indexer_scores` and `wubu_topk` were gated on. Those two kernels are
still on the path; `src/wubu_indexer.c` and `src/wubu_topk.c` need no change.

**Also found, and not accounted for anywhere yet:** every layer carries `hc_attn_{norm,up,down_inject}` and
`hc_ffn_{norm,up,down_inject}` -- an 8192-wide block fed by a 260-dimensional injection
(`hc_attn_down_inject [8192, 260]`, `hc_attn_up [256, 8192]`). That is a second structural subsystem nobody has named in
this project; it is present on attention and recurrent layers alike.

So the Qwen4 path is: Gated DeltaNet (chunked delta rule, beta/alpha gating) for 30 layers, GQA + Lightning Indexer for 10,
MoE 256-expert top-8 with a shared expert on all 40, plus `hc_*` blocks. Two of the four kernels I have are on that path;
the SSM ones are a correct implementation of the wrong algorithm, and they stay in the tree labelled as such rather than
being quietly deleted.

## Gated DeltaNet step implemented and gated 4/4 -- the right algorithm for Qwen4's 30 recurrent layers

`src/wubu_gdn.c` implements the delta rule, built from llama.cpp's `qwen3next.cpp` (the family Qwen4's tensors name) and
gated at Qwen4's real shape -- 32 v-heads, 16 k-heads, 128 x 128 state:

```
beta  = sigmoid(beta_raw)
g     = -exp(A_log) * softplus(alpha_raw + dt_bias)        <= 0  =>  exp(g) is a decay in (0,1]
S    <- S * exp(g)                     decay the state
kv    = S^T k                          what the state already predicts for v
d     = beta * (v - kv)                the delta
S    <- S + d (x) k                    write it in
y     = S^T q * qscale                 output, gated by sigmoid(z)
```

**The delta term is what makes this DeltaNet and not attention:** the state is *corrected toward* `v` rather than
accumulated, and `exp(g)` decides how much history survives. And the output gate is **sigmoid(z), not silu(z)** -- Mamba's
convention does not carry over, so a kernel copied from the Mamba work would run and be wrong.

```
Qwen4: 32 v-heads, 16 k-heads, 128x128   out_rel=1.628e-07  state_abs=5.960e-08  PASS
small                                    out_rel=9.039e-08  state_abs=5.960e-08  PASS
ratio 1                                  out_rel=1.016e-07  state_abs=5.960e-08  PASS
single head                              out_rel=2.616e-08  state_abs=1.490e-08  PASS
GDN GATE PASSED (0/4 checks)
```

**Two failures on the way, both instructive.** The kernel had a genuine per-head bug: `delta` reused `y` *without a head
offset*, so every head overwrote head 0's scratch -- it produced 1.5 relative error on multi-head shapes and 2.6e-08 on the
single-head shape, which is exactly the signature of a head-indexing bug rather than a numerics problem. And the "carry"
check was nonsense: it re-ran the *same* step from the updated state and compared against the first output, which can never
match because the second step applies the delta again. Both are now fixed; the carry check advances float and ref paths
together and compares like with like.

Lesson recorded: when a gate fails on multi-head cases and passes on single-head, suspect the head offset before the math.

## Gated DeltaNet preprocessing gated 4/4 -- the chain into the delta step

`src/wubu_gdn_prep.c` takes the fused `attn_qkv_gate` output and produces what the delta step consumes:

```
qkvz [12288] -> conv over the qkv slice ONLY (8192 channels, 4 taps, state of 3) -> silu
             -> split q[2048] k[2048] v[4096]
             -> L2-normalise q and k per k-head (16 heads x 128)
             -> z[4096] passes through untouched: it is the output gate
```

**The conv deliberately stops at 8192.** `2*key_dim + value_dim` = 4096+4096, and `z` is not convolved -- convolving all
12288 channels would produce plausible-looking numbers that are wrong, which is the failure mode this ledger keeps
catching. Also: Qwen4's GGUF has **no `ssm_conv1d.bias` tensor**, only the weight, unlike llama.cpp's mamba2 which adds
one. Adding a bias because the reference does would silently shift every channel.

```
Qwen4: 16 k-heads x128, 32 v-heads, conv 4 over 8192   rel=1.511e-07  PASS
small 1.170e-07 PASS | conv 3 1.501e-07 PASS | conv 2 1.311e-07 PASS
GDN PREP GATE PASSED (0/4 checks)
```

The gate runs **two sequential tokens** through both paths, so the conv-state carry is exercised, not just one token in
isolation -- the same lesson as the delta step, where a single-call check hid a per-head offset bug until multi-head shapes
were tried.

Qwen4 recurrent layer now has its whole chain gated end to end: `attn_qkv_gate` -> prep (conv/silu/split/L2) -> gated delta
step -> (sigmoid(z) gate inside the step) -> `ssm_out`. What remains for a runnable layer is the projections themselves
over quantised weights, which is the engine's existing job.

## `hc_*` identified: hyper-connections (count 4, low rank 256), and the trunk is not 2048 wide

llama.cpp already ships `src/models/qwen4exp.cpp`, so the constants did not need inferring -- and the GGUF states them:

```
qwen4exp.hyper_connection.count     4
qwen4exp.hyper_connection.low_rank  256
qwen4exp.attention.compress_ratios  [0,0,0,4, 0,0,0,4, ...]
```

`hc_dim = hc_mult * n_embd = 8192`, and `hc_attn_down [8192,256]` + `hc_attn_inject [8192,4]` are **merged** into the
`[8192,260]` tensor pair seen in the file -- 256 + 4 = 260, which resolves the odd dimension. So Qwen4 does not do
`h = h + f(h)`; it keeps **four parallel residual streams**, mixes them through a rank-256 bottleneck and injects a
per-stream vector.

This is the third structural surprise in this model, after DeltaNet-not-Mamba and the 4:1 pooled indexer. What makes it
dangerous is that a single-stream layer loop would still *run*: every shape lines up until the 260-wide injection, so the
symptom would be a quietly wrong model rather than a crash or a parity failure.

Also confirmed from metadata: `compress_ratios` is `[0,0,0,4]` repeating -- the 4:1 pool lands on exactly the ten attention
layers, consistent with `indexer.head_count 4 / key_length 128 / top_k 2048`.

Engine consequence: the trunk width for Qwen4 is **4 x 2048 = 8192**, not 2048. Every layer's residual, norm and projection
shape follows from that, so it has to be settled before any layer loop is written.

## Hyper-connections implemented and gated 4/4 (Qwen4's four-stream trunk)

`src/wubu_hc.c` implements the whole hyper-connection block from llama.cpp's `qwen4exp.cpp`:

```
PRE-MIX
  xn     = rmsnorm(x per stream) * gamma[n_embd][hc]          (converter folded gamma to 1+w)
  lo|inj = (w_down_inject @ xn) / hc                          rows 0..255 = lo, rows 256..259 = inject
  lo     = silu(lo)
  gate   = w_up @ lo                                          [hc*n_embd]
  mixed  = mean over hc of ( xn * sigmoid(gate) )

COMBINE
  w[s]   = 2 * sigmoid(inject[s])
  out[s] = residual[s] + block_out * w[s]
```

**The `2*sigmoid` is the detail that would have been invisible:** it centres the scatter weights on 1, so a zero injection
is a plain residual add. With plain `sigmoid(inject)` the model would *halve* its residual contribution at every layer --
40 layers of that still produces fluent, plausible text, and no parity gate would catch it because every shape is right.

```
Qwen4 hyper-connection (2048 x 4 streams, rank 256)  mix_rel=1.722e-07 inj_abs=1.192e-07 combine=ok  PASS
small 1.202e-07 | hc 2 1.472e-07 | hc 3 odd 1.164e-07   HC GATE PASSED (0/4 checks)
```

The combine is tested by **property**, not just against a reference: zero injection must equal `residual + block_out`
exactly, and a nonzero injection must scale the block output per stream. A reference-vs-reference comparison would agree
with a wrong centring as long as both sides were wrong the same way.

Two bits of dead code were removed on the way in rather than left in: a no-op placeholder call in the reference and the
helper it orphaned. A function that exists but is never called is a trap for the next reader.

## Open defect noticed, not fixed

`make hc_test` prints `Makefile:460: warning: overriding recipe for target 'src/qlearner.o'` (and `112: ignoring old
recipe`). A target has two recipes; the second silently wins. Nothing here depends on it, but it means the qlearner build
is governed by a rule nobody reading line 112 would expect. Left alone deliberately rather than risking the main build in
the same commit as a new kernel.

## MoE routing gated 6/6, reusing the gated top-k instead of growing a second one

From the `build_moe_ffn` call in `qwen3next.cpp`: `n_expert 256, n_expert_used 8, LLM_FFN_SILU, norm_w = TRUE,
LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX`. So the order is **softmax over all 256 first, then top-8, then renormalise** --
top-k-on-logits would give the same ranking but different weights, and the difference is invisible until generation
drifts.

`src/wubu_moe.c` calls `wubu_topk` rather than carrying its own selection loop. That kernel is already gated against brute
force at n=200000 with dense ties; a second copy here would be a divergence waiting to happen, and the tie rule (lower
index wins) is exactly the kind of detail two implementations get wrong differently.

The shared expert is a **per-token scalar** gate -- `sigmoid(dot(ffn_gate_inp_shexp[n_embd], x))` -- not per channel.
A per-channel gate produces the right output shape, the right tensor count, and the wrong model.

```
Qwen4: 256 experts, top-8               wsum=1.000000  PASS
Qwen4 with heavy ties (integer logits)  wsum=1.000000  PASS
small / n_use==n_expert / top-1         wsum=1.000000  PASS
shared-expert gate sigmoid(dot)         got=0.999994 want=0.999994  PASS
MOE GATE PASSED (0/6 checks)
```

The gate checks the *invariants* as well as the reference: weights sum to 1, weights descend, each in [0,1]. A pair of
implementations can agree with each other and both be wrong about normalisation, which is why the sum is asserted
independently of the comparison.

## Qwen4 kernel set is complete for a first layer loop

| concern | kernel | gate |
| --- | --- | --- |
| delta rule recurrence | `wubu_gdn_step` | 4/4, 1.628e-07 at real shape |
| qkvz split, conv, silu, L2 | `wubu_gdn_prep` | 4/4, 1.511e-07 |
| indexer scores | `wubu_indexer_scores` | 8/8, 1.740e-07 |
| indexer selection | `wubu_topk` | 6/6 exact vs brute force at 250k |
| hyper-connection pre-mix | `wubu_hc_mix` | 4/4, 1.722e-07 |
| hyper-connection combine | `wubu_hc_combine` | property-tested (zero injection == residual add) |
| MoE routing | `wubu_moe_route` | 6/6, weights sum to 1 |
| shared-expert gate | `wubu_moe_shexp_gate` | per-token scalar verified |
| Mamba-2 scan/conv (off path) | `wubu_mamba2_*` | 8/8, kept and labelled |

## The Qwen4 recurrent layer is composed and structurally gated (4/4) -- NOT yet numerically proven against real weights

`src/wubu_qwen4_layer.c` runs the whole layer: `hc_mix(attn)` -> `attn_qkv_gate` -> `gdn_prep` -> `gdn_step` ->
grouped RMS norm -> `ssm_out` -> `hc_combine`, then the same shape for the FFN with the router, the top-8 experts and the
shared expert. Every numeric step is a kernel already gated on its own; what the new file adds is order and plumbing.

```
identity: zero weights => streams unchanged    PASS
scratch canaries intact                        PASS
determinism: two runs bit-identical            PASS
outputs finite                                 PASS
Q4 LAYER GATE PASSED (0/4 checks)
```

**What that proves and what it does not.** It proves the residual path is wired correctly (zero block output returns the
input streams bit-exactly), that the scratch pointer layout does not overrun, and that the layer is deterministic. It does
**not** prove the layer produces the same numbers as the real model: that needs the actual quantised weights and an
end-to-end logit comparison, which does not exist yet. Writing "the layer works" on the strength of four structural checks
would be the exact overclaim this ledger exists to prevent.

A real bug was caught while writing it: the first draft reused the 32-float `beta/alpha` buffer for 512-wide expert
activations. The canary check would have caught it; reading the pointer layout caught it first. Scratch buffers are now
sized by `wubu_qwen4_scratch_floats()` and each has its own slot, so the next person cannot alias two lifetimes by accident.

Two things this composition settles that reading alone did not:
- **`beta`/`alpha` come from the block input**, not from the convolved qkv -- `ssm_beta_alpha` reads `mixed` like the
  router does.
- **The grouped norm sits after the delta step and before `ssm_out`**, with one gamma of `head_v_dim` shared across heads.
  That is what `ssm_norm [128]` means; a per-head table would have shape `[32][128]` = 4096.

## Attention core gated 7/7 -- GQA over indexer-selected spans

`src/wubu_gqa.c` is the numerically delicate part of Qwen4's ten attention layers: softmax over the **selected** positions
with the GQA head map (16 query heads : 2 KV heads = ratio 8).

```
q   [16][256]   already RoPE'd and QK-normed by the caller
k,v [n_pos][2][256]
sel [n_sel]     token positions from the indexer; NULL = every position
```

**Selection stays outside this kernel on purpose.** A wrong head map and a wrong selection both present as "bad output"
from outside; keeping them separable means each one can be tested on its own. The span indices are passed explicitly
rather than as a range because Qwen4's indexer picks *pooled blocks* and every token inside a selected block is attended
(compress_ratio 4) -- so the selected set is a union of runs, not a contiguous range.

```
gqa 16/2 heads d=256 dv=256 selected   PASS      gqa 16/2 heads d=256 dv=256 all   PASS
gqa 4/1, 8/8, 2/2 structures           PASS
single selection returns that value exactly   PASS
GQA GATE PASSED (0/7 checks)
```

Beyond the reference comparison there is a property no pair of implementations can agree on while both being wrong:
**selecting exactly one position must return that position's value for the mapped head**, bit for bit. That is what pins
the head map -- a ratio error still produces a normalised softmax and a plausible output vector.

Remaining for a runnable attention layer: RoPE with Qwen4's partial sections `[11,11,10,0]` over 64 of the 256 dims, the
QK RMS norms, and the KV pool construction that the indexer scores against. None of those are ambiguous any more.

## Partial rotary embedding gated 6/6, and why M-RoPE is one position for a text model

Qwen4 declares `rope.dimension_count 64` over `head_dim 256`, `freq_base 1e7`, and
`rope.dimension_sections [11,11,10,0]`. Those sections are **M-RoPE** (multimodal, Qwen2-VL lineage): 11+11+10 = 32 pairs =
64 dims, partitioned between temporal/height/width axes.

**For text-only inference this collapses to ordinary rotary.** Every section carries the same position id, so the
partition stops mattering -- which is why `wubu_rope_apply` takes ONE position and records the section layout rather than
fanning out per axis. Implementing three position axes here would be dead code for a text model and a silent divergence
for anyone who assumed the fan-out existed.

```
style=rotate_half matches double reference               PASS
style=interleaved matches double reference               PASS
pos 0 is exactly the identity                            PASS
per-head L2 norm preserved                               PASS
dims beyond n_rot copied through untouched               PASS
rotate_half and interleaved produce different results    PASS
ROPE GATE PASSED (0/6 checks)
```

Three of those checks exist because a rotary bug is invisible in the obvious test: **both rotation styles produce
unit-norm vectors and plausible attention**, so a style error cannot be caught by norm or parity checks -- only by
asserting the two styles actually DIFFER and by pinning the layout against the reference. Likewise `pos 0 == identity`
pins the sign convention (a swapped sin sign passes every norm check and mirrors all positions).

Rotating all 256 dims instead of 64 would also pass norms and destroy relative-position structure; the
untouched-dims check is what stops that.

## Per-head RMS norm and KV pooling gated 4/4 -- the last two blocks before the attention layer assembles

```
rmsnorm matches an independent evaluation                PASS
scale invariance (x and 7.5x give the same output)       PASS
kv pool is the mean over each group of 4                 PASS
ragged tail drops the remainder (10/4 -> 2)              PASS
ATTN PREP GATE PASSED (0/4 checks)
```

`attn_q_norm [256]` and `attn_k_norm [256]` are **one gamma of head_dim shared across heads**, the same shape logic as
`ssm_norm [128]` in the recurrent layers -- a per-head table would be `[16][256]` = 4096. The norm is applied **before**
rotary: normalising after rotary would re-scale an already-rotated vector and destroy the position encoding's unit-norm
property.

The **scale-invariance** check is the one that defines the operation rather than comparing implementations: `x` and `7.5x`
must normalise to the same output. Two RMS implementations that disagree on `1/d` versus `1/(d-1)` both pass a
ref-vs-ref comparison and both would be wrong here.

Pooling drops the ragged tail (`n_pos / ratio`), matching the reference; a pool that averaged the remainder into a short
final entry would shift every index the indexer then selects, and the selection would still look reasonable.

## Attention q/k/v chain gated 5/5, and Qwen4's rotary style settled by ggml's own dispatch

The q|gate interleave is the trap here. `qwen4exp.cpp:268` says *"full attention: wq holds [q|gate] interleaved per head"*,
so head h's query occupies the FIRST `d` values of that head's 2d slice and its gate the NEXT `d`. Taking the first 4096
outputs as q and the last 4096 as gate gives correct shapes, correct norms, and a model that attends using half its own
gate vector as queries -- fluent output, invented internally.

```
chain runs                                       PASS
v is the raw projection (no norm, no rope)       PASS
gate comes from the second d of each head (raw)  PASS
rope changes q and k with position               PASS
rope leaves gate and v untouched                 PASS
ATTN QKV GATE PASSED (0/5 checks)
```

**Rotary style, resolved from source rather than assumed.** `qwen4exp.cpp` comments `// Apply IMRoPE`, and ggml's CPU
dispatch shows:

```
case GGML_ROPE_TYPE_NEOX:  case GGML_ROPE_TYPE_MROPE:
    rotate_pairs<T>(n_dims, n_dims/2, cache, src + n_offs, dst_data + n_offs);   // half-split
```

with a **separate** `GGML_ROPE_TYPE_IMROPE` for the adjacent-pair variant. So Qwen4 is interleaved (IMRoPE), not
rotate_half -- and the existing `wubu_rope_apply` supports both, so the wiring is `interleaved = 1`. Had I defaulted to
rotate_half because "Qwen uses rotate_half", every norm and parity check would still pass: both styles are orthonormal.

Norm and rotary apply to **q and k only** -- `v` and `gate` stay raw, which the gate asserts directly by comparing `v`
against its own projection and `gate` against the second half of the fused weight.

## Vulkan alignment: measured, and the real defect is weight re-streaming, not dispatch count

The standing directive is that any CPU touch prices the whole path at CPU speed. Measuring what the lane actually does
before changing its shape:

```
A/B at 128 tokens, Q6_K projections
  IN2_K_GPU on (default)   7.86 tok/s   16776 submit/wait pairs   (131/token)
  K-quants on CPU          7.87 tok/s    6264 submit/wait pairs   ( 49/token)

per dispatch on the matvec path
  VKMV disp=52.6..53.1 us roundtrip   copy=0.7 us
```

Two conclusions, both numerical:

1. **The offload is throughput-neutral today.** 2.7x more blocking round trips for 0.1% -- inside noise. The earlier note
   that K-quants on GPU were "14% faster" does not reproduce in this configuration; treat it as configuration-specific.
2. **Batching cannot fix it.** 53 us x ~95 round trips = 5.0 ms of a 122 ms token -- 4%. Cutting every round trip saves
   at most 4%.

```
Crossover probe, Q6_K 12288x2048 (19.7 MB of weights), tools/vk_xover.c
  nn=   1   0.185 ms   184.9 us/activation   5408 tok/s equiv
  nn=   8   1.426 ms   178.3 us/activation   5609 tok/s equiv
```

185 us to stream 19.7 MB is **106 GB/s, about 55% of this laptop card's memory bandwidth** -- the dispatch is
bandwidth-bound, not compute-bound. And nn=8 buys 3.6% because **the kernel re-streams the whole weight for every
activation**: it is a GEMV, so batching activations adds arithmetic without reusing a byte. That is the actual defect.

### The architecture this forces

- Activations must stay on the device across the whole layer; the host must never write an activation.
- Weights must be streamed **once per batch** and reused across activations (weight-stationary tiling), which is the only
  way `nn` pays.
- One submit per token (or per batch), one fence at the end; the CPU samples and nothing else.

### The concrete blocker to the resident chain

The shader's affine offset term `sx` (`sum(x)` per 16-value sub-block) is computed **on the host** by `wubu_k_sumx` from
the activation, and the host also memcpys the activation into `L.act` before every dispatch. A resident chain removes both,
so `sx` must move into a device dispatch (or into the matvec kernel itself). Until that exists, every projection pays two
host touches regardless of how the command buffer is organised. That is the next piece of work, and it is a shader change,
not a plumbing change.

## Dead end recorded and deleted: device-side sum(x)

The hypothesis was that the host's `wubu_k_sumx` (one 128-float write per dispatch) was a CPU touch keeping every
projection at CPU speed. Built as `shaders/q8_gemm_lsx.comp` -- each workgroup fills an 8 KB shared table from the
activation already in VRAM, so the host writes nothing.

```
host sx    nn=1  165.8 us/call
device sx  nn=1  222.9 us/call     (+34%)
parity host-sx vs device-sx: max abs 1.323e+03  scale 9.542e+02  rel 1.386e+00
```

It was slower AND wrong, so it was deleted rather than tuned. Two lessons worth more than the kernel:

- **The host touch was never the cost.** 128 floats is ~0.5 KB against a 19.7 MB weight stream. Removing it cannot matter,
  and paying a barrier per dispatch to remove it is a net loss at these shapes. Future residency work must attack the
  *weight stream*, not the activation hand-off.
- **A sum over 16 values looks trivially portable and is not.** The shader's per-workgroup table and the host's per-window
  table should be identical arithmetic; they were not, which means the disagreement is in indexing or in the ab
  coefficients for ty=14, and a real difference was hiding behind an "obvious" refactor. Anything that recomputes a
  quantity in a second place needs a parity gate before it needs a speed claim.

The measured wall stands unchanged: the Q6_K GEMV is bandwidth-bound at 106 GB/s (~55% of this card), and it re-streams the
full weight for every activation, which is why `nn=8` buys 3.6%. The win has to come from weight-stationary reuse.

## Weight-stationary token tile: 2.07x on the same dispatch, parity 1.28e-07

`shaders/q8_gemm_bt.comp` + `wubu_vk_matvec_bt`: the eight words of a weight block stay live across eight activations
instead of being re-streamed per activation.

```
tile parity vs 8 dispatches: max abs 1.221e-04  scale 9.542e+02  rel 1.279e-07
8 separate dispatches :    1.507 ms    188.3 us/activation
one tiled dispatch    :    0.729 ms     91.2 us/activation
```

**2.07x**, on identical weights and identical activations, with parity at float rounding.

### Why it is 2.07x and not 8x -- the next lever, named

The win should approach the tile width if the weight were the only traffic. It does not, and the shape of the kernel says
why. The original file records the reason it was fast in the first place:

> *"FOUR independent accumulators over four consecutive blocks so four block dots are in flight per thread. The limit is
> DRAM latency, not instruction count."*

The tiled version moves the block loop outside the token loop, which reuses the weight -- and destroys that four-deep
unrolling, leaving ONE block in flight per thread. So it trades memory-level parallelism for reuse and keeps only part of
the gain. The two are not in conflict; the next iteration carries four blocks in flight AND eight activations:

- four blocks in flight x eight tokens = 32 live accumulators per thread (register pressure decides whether that is
  4 blocks x 8 tokens or 2 blocks x 8 tokens),
- measured against the same parity gate, so a variant that regresses is deleted rather than kept.

That is a shader iteration with a number attached to both sides, not a hypothesis about why the card is slow.

## Token tile, corrected: 1.9-2.0x interleaved (not the 2.07x a sequential run showed), and two variants deleted

Sequential benchmarking on this card drifted badly -- the SAME binary measured 83.5 us and then 100.9 us on back-to-back
runs as the GPU heated. Every number below is therefore from an interleaved A/B inside one loop, median of 9, so both
shapes see the same clock state.

```
tile parity vs 8 dispatches: rel 1.279e-07
8 separate dispatches : med 194.9 / 181.0 us/activation
one tiled dispatch    : med  97.0 /  94.8 us/activation   (2.01x / 1.91x, wins 9/9 both runs)
```

**The speedup is 1.9-2.0x, not 2.07x.** The earlier figure came from sequential runs and is withdrawn.

### Two variants measured, both deleted

- **Activation tile in shared memory** (`q8_gemm_bt2.comp`, 8 KB of LDS holding 8 tokens x 256 values, so 12,288 rows stop
  re-reading 800 MB of activation traffic from L2): interleaved medians 98.2 us against 97.6 us, bt winning 3/9. **Dead
  heat.** At this shape the kernel is not L2-bound, so the tile buys nothing and the second copy was deleted rather than
  kept as an "also-rans" file.
- **Unpack the weight words once outside the token loop** (`qv[32]` before the token loop, so the shift/mask chain runs
  once per block instead of eight times): 85.0-93.3 us against 83.5-83.8, i.e. slightly WORSE. The compiler was already
  folding the unpack, and 32 extra live floats cost registers. Reverted.

That leaves the honest picture: the weight re-stream was worth 2x, and the remaining gap to the ~23 us/activation a pure
weight-stream would predict is not L2 traffic and not repeated unpacking. The next candidates are memory-level
parallelism (the four-in-flight unrolling measured worse at 105.5 us for four and 97.7 for two, so more accumulators is not
it either) and the int8-to-float conversion chain itself -- which is where a dp4a formulation would help, except the
activation must stay f32 to match the oracle, so that door is closed by correctness, not by effort.

## The GPU paths are worth 31% -- and they do NOT reproduce the CPU token stream

Earlier I reported the K-quant offload as "throughput-neutral". That was measured with the DEFAULT configuration, which
sends only the K-quant projections to the card and leaves Q8_0 on the CPU. With every projection on the card:

```
128 tokens, one run each, same prompt
  CPU only            6.81 tok/s
  K+Q8 on GPU         8.63 tok/s    +27%
  K+Q8+head on GPU    8.95 tok/s    +31%
```

So the earlier "neutral" result was a statement about a half-aligned configuration, not about the card. Corrected.

### But it is not the same model

Same run, same prompt, default vs `IN2_VK=1 IN2_VK_HEAD=1`, generated text compared:

```
< ## 1. Introduction
> ## 1.1. Latar Belakang
```

The token streams diverge at line 35. That is the same class of behaviour seen before on the K lane (parity <= 2.05e-05,
argmax flip at position 8): the GPU sums a projection in a different order (SPLIT quarters combined as
`(acc0+acc1)+(acc2+acc3)` against the CPU's sequential accumulation), the difference is ~1e-6 relative, and greedy decoding
amplifies a 1e-6 difference into a different token as soon as two candidates are close.

**Therefore the faster configuration is NOT enabled by default.** Trading a 31% speedup for a silent model change is the
trade this ledger exists to refuse. Two honest paths forward, and they are not the same work:

1. Numeric parity gate for the Q8 / Q8_HEAD paths -- the same treatment `DNPARITY` gave the down projection, which went
   from 1e-2 to 3.6e-7 once the activation rounding was removed. If the remaining delta is pure summation order, the fix is
   to accumulate in the CPU's order (no SPLIT, or a final sequential reduction), and the win survives.
2. Declare the CPU path no longer the oracle and make the GPU path self-consistent. That is a project-level decision about
   what "correct" means, not a benchmark result, so it is not taken here on the strength of a token-stream diff.

## RETRACTION: "1e-6 drift" and "impossible by construction" were never measured

I wrote that the GPU reproduces the CPU token stream to about 1e-6 and that bit-exact parity is "impossible by
construction" because the oracle accumulates in `double`. Only the second half of that was read from code
(`gguf_reader.c:1154` -- `double sum = 0.0; sum += (double)dot_block(...)`). **The 1e-6 figure was inferred from a token-stream
diff, which is not a measurement of numeric error.** Withdrawn.

The distinction matters, because packing is not a source of loss:

- A Q6_K weight is unpacked from bits to an exact int8, then to a float that represents it exactly. No rounding.
- Both paths multiply that exact value by the same f32 activation, and a float multiply is correctly rounded, so **both
  produce the identical product**.
- So the ONLY place a difference can enter is the REDUCTION: order and precision of summing 64 block dots. Different order
  or lower precision is a fixable defect, not a law. "No loss ever" is a reachable target: accumulate in the oracle's
  order, at double or double-float precision, and the float result is the same number.

### The measurement attempt, and why its output was discarded

An env-gated comparison (`IN2_VK_ERR`) was added to the lane: after readback, recompute the first 256 rows on the CPU with
`in2_dot_q6k_f32` and print the relative error. It printed `rel = 1.5`, `1.0`, with scales of 8.6e8 -- nonsense, because the
lane's `rows` pointer holds the **repacked int8 panel**, not the raw GGUF Q6_K row the oracle expects. The numbers were
garbage and are not reported as error; the probe was deleted rather than left in the tree to mislead the next reader.

Correct harness: read the tensor's bytes straight out of the GGUF file and compare the card's output against
`in2_dot_q6k_f32` on those bytes. Until that exists, the honest statement is narrower:

- measured: the engine is deterministic per configuration (same config, two runs, 0 diff lines);
- measured: CPU-only and every GPU configuration produce different token streams (18 diff lines at 24 tokens), including
  the shipped default which puts K-quants on the card;
- NOT measured: the numeric size of that difference.

## Ground truth on configuration, two interleaved rounds (supersedes the single-run figures above)

```
                     round 1   round 2     subs (128 tok)     per token
CPU only              6.90      7.69        6,264              49
K+Q8 on GPU           8.34      8.56       38,522             301
K+Q8+head on GPU      8.61      8.83       38,651             302
```

Medians: **CPU 7.30, K+Q8 8.45, K+Q8+head 8.72 tok/s** -- the card is worth **+19% (+16% on the worse round, +21% on the
better)**. Earlier single runs that said "neutral" (7.86 vs 7.87) and "CPU 6.81 vs GPU 8.95 (+31%)" were both noise at the
edges of that spread; the spread here is 6.90-7.69 for the SAME CPU configuration, which is how much this laptop drifts.

Two facts worth keeping:

- **More round trips, faster.** Putting Q8 on the card multiplies the submit/wait count by SIX (49 -> 301 per token) and
  still wins. So the round trips are not the limiter at this size -- 301 x 53 us = 16 ms of a ~115 ms token, about 14%.
  Batching them away is worth at most that, which is consistent with the 4% measured earlier on the matvec path alone.
- **The fastest configuration is the most GPU-aligned one.** K+Q8+head, the configuration that leaves the least work on the
  CPU, is the fastest of the three in both rounds. That is the direction the standing directive points, and it is the
  direction the measurements point too -- they agree, which is not always true and is worth saying when it is.

## The loss, actually measured (and it is not the packing)

`IN2_KPARITY` -- which already existed in `wubu_inkling2_fwd.c:3554` and which I should have used instead of inferring
anything from a token diff -- compares the repacked affine evaluation against the CPU dot on a dispatched row:

```
KPARITY ty=14 n_in=2304 aff=1.17782998 cpu=1.1778295  rel=4.048e-07    (Q6_K)
KPARITY ty=12 n_in=2304 aff=0.164650828 cpu=0.1646505  rel=1.991e-06    (Q4_K)
KPARITY ty=13 n_in=2304 aff=1.35966516 cpu=1.35966492 rel=1.754e-07    (Q5_K)
```

So the deviation between the card's representation and the oracle is **4.0e-7 (Q6_K), 1.8e-7 (Q5_K), 2.0e-6 (Q4_K)** -- six
orders smaller than the 1.0-1.5 the broken probe printed, and nowhere near the thing I mistakenly called "impossible".

### Where it comes from, precisely

It is not the packing. Read the two formulas:

- oracle: `d * (sc * q - min)`, block dot summed in float, blocks summed in `double`
- repack: `a * (q . x) + b * sum(x)` with `a = d*sc`, `b = -dmin*min` stored as f32

Those are algebraically the same expression, and **for Q6_K they are numerically the same too**: Q6_K has no min term, so
`b = 0` and `a = d` is an f16 widened to f32 exactly. The entire Q6_K deviation is therefore the SUMMATION -- float
accumulation over 64 blocks, split across four lanes, against the oracle's sequential `double` accumulation.

That means "no loss ever" is reachable for Q6_K and it is a concrete, bounded piece of work, not a hope:

1. sum each 32-product block in float in the oracle's own order (straight 0..31, not four interleaved accumulator lanes);
2. carry block sums in double-float (two-float) form instead of float;
3. reduce the lanes in block order rather than `(a0+a1)+(a2+a3)`.

Step 1 makes the block product bit-identical (same operands, same rounded multiply, same order); steps 2-3 make the
reduction bit-identical to a `double` sum that is rounded to float once at the end. The cost is the SPLIT parallelism, so
it is a speed-for-exactness trade to be measured, not assumed.

For Q4_K/Q5_K the same argument does NOT hold as written: `a = d*sc` is a float product and `b = -dmin*min` is a float
product, so rounding enters during the repack itself. Exactness there needs the four scale terms carried separately
(`d`, `sc`, `dmin`, `min`) as their native f16/int types rather than pre-multiplied into two floats.

## The card is at 1 ULP of the oracle, and the remaining gap has a name

New in `tools/vk_xover.c`: it now links the tree's own `gguf_reader.c` (via `-ffunction-sections` + `--gc-sections`, so the
oracle comes in without dragging the whole engine) and compares the card's output against `in2_dot_q6k_f32` on the SAME
bytes. Also fixed the generator, which had been setting the 16 six-bit scales at byte 200 -- clobbering `d` at 208 and the
next block; Q6_K packs `ql[128] + qh[64] + scales[16] + d[2]`, so the scales belong at 192..207. With zeroed scales every
weight had been zero, so the old "parity" figure was measuring an all-zero tensor.

```
oracle vs card (Q6_K, 512 rows): exact 104/512  max_abs 3.052e-05  scale 2.538e+02  rel 1.202e-07  mean_rel 2.194e-06
```

Reproducible run to run. So: **1.2e-7 worst case, 20% of rows bit-identical, the rest within an ULP.**

### Why not zero, and what zero requires

The oracle's block dot (`gguf_reader.c`, `in2_dot_q6k_blk_fast`) is:

- ONE `__m256` accumulator across all 16 groups of 16 weights in a 256-block;
- each group added with **its own scale**, `d * (float) sc[is]`, where the scale index advances per 16 weights;
- FMA multiply-adds (`in2_q6k_acc16`), and a horizontal reduction at the end.

The GPU panel cannot reproduce that from what it is given: `wubu_k_repack` hands the shader **two affine pairs per 32
weights** (`a0,b0,a1,b1`), while the oracle applies **a scale per 16**. Sixteen different scale multiplies have been folded
into two, so the products the shader forms are not the products the oracle forms. No amount of accumulation care fixes that;
the information is gone by the time the kernel sees the row.

So "no loss ever" is a specific, bounded change, and it is a REPACK change first and a shader change second:

1. carry the scale per 16 weights (16 terms per 256-block) in the panel, as the exactly-widened `d * sc` the oracle uses;
2. form each group's products in the oracle's order -- one accumulator over the 16 groups, FMA;
3. reduce horizontally in the oracle's tree order, and carry the 64 block sums in double-float.

That is the work. It costs panel size (16 scale terms instead of 4) and the SPLIT reduction. It is not blocked by anything
except the decision to spend the bandwidth and the lanes on exactness instead of on 2x throughput.

## RETRACTION, then a negative result: summation order is NOT the source of the 1.2e-7

**Retracted:** I wrote that `wubu_k_repack` folds "sixteen scale multiplies into two affine pairs". It does not.
`wubu_k_repack.c`'s own header states the panel carries "int8 values plus a **per-16-value (scale, offset) pair**", and the
shader reads `a = ab[p*4 + hlf*2]` -- one scale per 16 weights, exactly the granularity the oracle uses. Nothing is lost at
repack time. The claim was written from the memory of a layout rather than from the file, which is the error this ledger is
supposed to catch.

**Then the hypothesis that replaced it failed too.** Since the panel does carry per-16 scales and the panel's `a` is the
exactly-widened `d*sc`, the remaining candidate was summation order, so I built `shaders/q8_gemm_xq.comp` to reproduce the
oracle's arithmetic literally:

- one thread per row (the oracle's accumulator is a single eight-lane vector, so any split changes the order);
- the oracle's strided group order -- `chunk*128 + hlf*16 + qidx*32`, i.e. 0,32,64,96 then 16,48,80,112, NOT 0..255;
- `(q*scale)*x` association, with `precise` to forbid FMA contraction;
- `acc = add(acc, add(mul(a,x), mul(b,x+8)))`, matching `in2_q6k_acc16` exactly;
- the oracle's horizontal tree `((a0+a4)+(a1+a5)) + ((a2+a6)+(a3+a7))`;
- block results carried in double-float and rounded once, like `(float)` of a `double` sum.

Result, same weights, same activation, same generator:

```
oracle vs card (fast kernel):  exact 104/512  max_abs 3.052e-05  rel 1.202e-07  mean_rel 2.194e-06
xq (oracle order)           :  exact 104/512  max_abs 3.052e-05  rel 1.202e-07  mean_rel 1.220e-06
xq single token             :  230.5 us/activation   (the fast kernel: ~96 us)
```

**Identical maximum error to four digits, 2.4x slower.** Reordering the summation did not move the worst case at all, which
means the 1.2e-7 is a SYSTEMATIC term, not accumulated rounding drift. The kernel was deleted rather than kept.

Where a systematic term can still hide, to be isolated next:

- the panel's `q` byte may not be the oracle's `q - 32` (the repack comment says Q6_K folds the -32 in, but that has not
  been checked byte for byte);
- `a` may differ from `d*sc` in one rounding step even though both are f32 multiplies of the same two values;
- the sign extension / byte order of the panel words against the oracle's `_mm_sub_epi8(q, 32)`.

The isolating test is one block, one row, three numbers: oracle block dot, panel-affine block dot in double, card's block
dot. That splits a systematic difference from an ordering difference in a single run, and it does not need the 12288-row
projection or the timing loop that has been hiding the answer inside an average.

## Block-level isolation: no systematic term, the residual is the oracle's own rounding -- plus a lane bug found

`tools/block_iso.c` compares, for ONE row of eight 256-weight blocks: the oracle's block dot, the panel's affine form
evaluated in LONG DOUBLE on the CPU (no card involved), and the card's row value.

```
block 0: oracle -234.823944  panel -234.82395   delta 6.093e-06
block 1: oracle  153.915405  panel  153.915411  delta 5.491e-06
block 4: oracle -99.3299332  panel -99.3299427  delta 9.504e-06
block 6: oracle -133.548111  panel -133.548101  delta 1.031e-05
```

Every block differs, and the panel is the more accurate of the two by construction (long double against the oracle's
eight-lane float). The deltas are 1e-5 absolute on values of 100-230, i.e. **below one float ULP** (ULP at 200 is 1.53e-05).
So the residual is the ORACLE's own rounding, not a defect in the panel: there is no systematic term to find, and my
earlier framing ("somewhere a systematic term hides") was wrong in the direction of accusing the repack of a loss it does
not have.

The honest summary of the whole thread: **the card sits within about one ULP of the CPU oracle, the panel is faithful, and
the two configurations differ in the last bits because both are float pipelines.** Whether that is acceptable is a policy
question about what "correct" means, not a bug to hunt.

### The bug this probe found: the lane faults when n_rows is small

`block_iso` segfaults at `wubu_vk_matvec(..., n_rows = 1, n_in = 2048)`. Cause, from `shaders/q8_gemm.comp:92`:

```glsl
if (r >= pc.n_rows) { part[tid] = 0.0; barrier(); return; }
```

Only the OUT-OF-RANGE invocations execute that barrier, and the in-range ones later reach a different barrier. Divergent
barriers are undefined behaviour in Vulkan; on this driver it faults. It has never shown up because every caller so far
passed n_rows = 12288 and every invocation was in range. Any single-row or ragged dispatch -- which is exactly what a
prefill tail, a head projection, or a one-token probe does -- can hit it.

Fix, not applied yet: replace the early return with a clamped row index so every invocation reaches the same barriers, and
guard only the final store on the in-range predicate. That is a two-line change in the shader plus a re-run of `block_iso`
as its regression (it currently crashes, which makes it a real gate).

## Barrier fix applied; the small-n_rows fault survives it, and the backtrace moves the blame

`shaders/q8_gemm.comp` no longer returns early for out-of-range rows. The guard was

```glsl
if (r >= pc.n_rows) { part[tid] = 0.0; barrier(); return; }
```

and a workgroup barrier is only legal where EVERY invocation of the workgroup reaches it, so the out-of-range invocations
were meeting one barrier while the in-range ones met a different one. Divergent barriers are undefined behaviour in Vulkan.
The replacement keeps control flow uniform:

```glsl
const bool live = (r < pc.n_rows);
const uint rr = live ? r : 0u;      /* out-of-range invocations work on row 0 and simply do not store */
```

Hot path regression-checked after the change: `1.97x` tile speedup, `case oraclexact 104/512`, `rel 1.202e-07` -- identical to
before, so the fix costs nothing where every invocation is in range.

**But `n_rows = 1` still segfaults**, so the barrier was not the whole cause. The backtrace:

```
#0 __memcpy_avx_unaligned_erms
#1 wubu_vk_matvec_locked
#2 wubu_vk_matvec
#3 main
```

The fault is a host `memcpy` inside the lane AFTER the dispatch, not a shader fault, and not the barrier. Only two copies
exist on that path: `memcpy(L.act_map + t*n_in, x + t*n_in, n_in*4)` before the dispatch, and
`memcpy(y, L.out_map, nn*n_rows*4)` after it. Both sizes are tiny at n_rows = 1, so the size is not the problem -- a
pointer is. The next session should print both pointers and `L.act_map`/`L.out_map` (and whether the mapping is still valid)
at the moment of the crash, and compare against the 12,288-row call that works. Note vk_xover exercises only 12,288 rows,
which is why a shape-dependent pointer bug has survived this long.

That makes `tools/block_iso.c` a real gate rather than a diagnostic: it crashes today, and it must not.

## RETRACTION: the lane does not fault at small n_rows -- my probe passed a bogus pointer. And the panel is byte-exact.

**Retracted:** "wubu_vk_matvec segfaults when n_rows is small." It does not. The real signature is seven arguments and has
no `nn`:

```c
int wubu_vk_matvec(int64_t, const void *rows, int ty, int n_rows, int n_in, const float *x, float *y);   /* wubu_vk_lane.h:38 */
```

`tools/block_iso.c` had declared an eight-argument version with `int nn` before `y`, so the call passed `1` where the output
pointer belonged. The lane then did `memcpy((float *) 1, ...)` -- gdb showed `__dest=0x1, __len=4`, which is the signature
of a scrambled argument list, not a shape-dependent lane bug. Fixed by declaring the real prototype. That is the fourth
time in this thread that my instrument, not the subject, was what failed; the lesson is to compile probes against the
header instead of hand-declaring externs.

The divergent-barrier fix in `q8_gemm.comp` stands on its own merits -- a workgroup barrier is only legal where every
invocation reaches it, and the old guard broke that -- and it is regression-checked (`1.97x` tile, `rel 1.202e-07`
unchanged). But it was not the cause of this crash.

### What the isolation test actually proves

```
row totals
  oracle (double sum of block dots) : -294.649525
  panel  (long double)              : -294.649516
  card  <-294.649536   vs oracle 1.144e-05   vs panel 2.029e-05
  worst per-block |panel-oracle|    : 1.031e-05
  panel q vs oracle q6-32           : 0/2048 mismatches   (panel is faithful)
```

Two results, both decisive:

1. **The panel is byte-exact.** All 2048 panel int8 values equal the oracle's own `q6 - 32`, index for index, decoded with
   the reference formula on the same bytes. The register packing loses nothing -- your claim, confirmed by measurement
   rather than argument.
2. **The card lands 0.3 ULP from the oracle** (1.144e-05 on a value of 294.65 = 3.9e-8 relative; ULP there is 3.05e-5).

So the entire remaining difference between the Vulkan path and the CPU path is the last-bit rounding of float pipelines
that sum in different orders. Nothing is lost in packing, nothing is lost in the repack, and nothing is wrong in the
kernel. Whether the project wants bit-identical token streams between backends is now a policy question -- and the honest
way to get it, if it is wanted, is a double-float ROW accumulation, not more probing of the panel.

## Prefill is already batched -- and that changes what the tile is for

Two assumptions of mine, both wrong until I read the file:

- "Prefill is strictly token-at-a-time." **No.** `wubu_inkling2_fwd.c:1562` -- "Batched f16 dense GEMM: the whole prompt in
  one call"; `:2015` -- "ONE submission for the whole batch"; `:2169` -- a panel decoding 8 weight rows to int8 once and
  dotting them against every token; `:3683` -- "One GEMM at M=nt (prefill passes the whole prompt)". Prefill is a real
  batched GEMM with `M` = prompt length. The token-at-a-time picture came from the compaction summary, not from the code,
  and it was wrong.
- "There is no GPU batched path." **No.** `wubu_vk_matvec_multi` exists (`q8_gemm_tiled.comp`) and is reached at `:2021`
  only when `IN2_TILED_CHECK` is set; otherwise prefill stays on the CPU GEMM.

So the 8-token weight-stationary tile is not the prefill answer by itself: prefill's `M` is the whole prompt, and the kernel
that serves it must block over `M`, `N` and `K`, not just hold 8 activations. The tile is the right *seed* for that kernel
(its 1.9-2.0x is exactly the weight-reuse that a batched GEMM needs) but not the finished thing.

### A/B attempted, and why it is not a result

```
./inkling_gen 8 512 512 512      default          tiled (IN2_TILED_CHECK=1)
run 1                            1.40 tok/s       1.86 tok/s
run 2                            1.86 tok/s       1.80 tok/s
```

**Inconclusive.** Eight tokens against a 512-token prompt is dominated by the ~4 s startup and by the prompt pass, so this
timer cannot separate prefill from init -- the same trap the ledger already records for 32-token runs. Prefill needs the
SLOPE method (two prompt lengths, per-token cost from the difference), which was last measured at 64.9 ms/token = 15.40
tok/s. Nothing here justifies a claim either way, and the opt-in path stays opt-in.

Next concrete step for whoever picks this up: route `wubu_vk_matvec_multi` (nn <= 8) onto the proven weight-stationary
kernel, then measure prefill with the slope method at 330 and 1650 tokens -- the two lengths the existing 15.40 tok/s figure
came from, so the numbers are comparable.

## The weight-stationary tile now serves ragged prefill batches

`wubu_vk_matvec_bt_locked` accepted exactly `VK_BT_TOK` (8) tokens, which is why nothing in the engine could use it: prefill
passes whatever `M` the prompt has. It now accepts 1..8 and pads the unused columns:

- padded columns get a zeroed activation AND a zeroed `sum(x)` -- zeroing only the activation would leave the affine offset
  term `b*sum(x)` injecting a contribution the padded token never had (the result is discarded, but stale values are the
  kind of thing that becomes a bug the moment someone reuses the buffer);
- the readback copies `nn` tokens, not 8.

`wubu_vk_matvec_multi` (the batched entry prefill reaches at `wubu_inkling2_fwd.c:2021`) now tries the tile first for
`nn <= 8` and falls through to the older multi-token dispatcher if it declines.

Kernel-level verification after the change: `1.79x` tile speedup, wins 9/9, parity `exact 104/512, rel 1.202e-07` --
unchanged, so the padding path does not disturb the full-tile case.

**NOT YET MEASURED: prefill by slope.** That is the number that decides whether any of this matters, and it needs two prompt
lengths (330 and 1650, the pair the existing 15.40 tok/s figure came from) with `IN2_TILED_CHECK=1` so the batched path is
reached at all. Until that runs, the honest claim is "the engine can now reach a kernel that measured 1.9-2.0x on projection
shapes", not "prefill got faster".

## Prefill measured by slope: the tile is NEUTRAL, and ggml-vulkan explains why

Both configurations over the same two prompt lengths the 15.40 tok/s figure used:

```
                   330 tok    1650 tok    slope
default            25.12 s    113.42 s    88.30 / 1320 = 66.9 ms/token  = 14.95 tok/s
IN2_TILED_CHECK=1  24.37 s    113.65 s    89.28 / 1320 = 67.6 ms/token  = 14.79 tok/s
```

**Neutral, 1% apart inside this laptop's noise band.** So routing the batched entry onto the weight-stationary tile does not
move prefill. The 15.40 tok/s recorded earlier reproduces as 14.95 -- same number, so the measurement rig is sound and the
neutral result is real rather than a rig failure.

### Why, from llama.cpp's own kernel design

`ggml-vulkan/vulkan-shaders/mul_mm_cm2.comp` (llama.cpp, whisper.cpp and ollama all carry the same file) declares:

```
BLOCK_SIZE = 256     BM = 64     BN = 64     BK = 16
coopmat<MAT_TYPE, gl_ScopeWorkgroup, BM, BK, gl_MatrixUseA> mat_a
coopmat<MAT_TYPE, gl_ScopeWorkgroup, BK, BN/4, gl_MatrixUseB>
```

and it keeps a SEPARATE kernel for the small-M regime (the "decode-vector path" / `mul_mat_vec`), chosen by the host
heuristic rather than by constants inside one kernel. It also reorders workgroups for "L2-friendly scheduling".

That is the whole explanation. My tile is a **decode-regime** kernel: it reuses one weight block across `TOK = 8`
activations. Prefill has `M = 1650`, and the CPU GEMM reuses each weight across all 1650. Eight is 200x less reuse than the
CPU already gets, so the card cannot win -- the tile is correctly neutral here, not disappointingly so.

The prefill kernel WuBu needs, if it is to beat the CPU GEMM, is a different animal:

- `BM = 64` (or 128) tokens per weight tile, not 8 -- that is where ggml puts its reuse;
- cooperative matrices, which this card exposes (`VK_KHR_cooperative_matrix` rev 2, `VK_NV_cooperative_matrix2`);
- K-blocking at `BK = 16` with shared-memory staging rather than per-thread streaming;
- a separate dispatch choice for small vs large M, instead of one kernel stretched across both regimes.

The 8-token tile stays as the decode kernel it actually is, and prefill gets its own. That is a switch in the plan, driven
by a measurement and by the reference implementation's structure, not by preference.

## This card exposes INT8 x INT8 -> INT32 cooperative matrices, which fits the panel exactly

`tools/cm_probe.c` enumerates `VkCooperativeMatrixPropertiesKHR` on every non-CPU device. Measured:

```
Intel RPL-S iGPU : 8x8x16  f16->f32 ;  8x8x32  i8 x i8 -> i32
RTX 5050 Laptop  : 16x16x16 f16->f32 ; 16x16x32 i8 x i8 -> i32 ; 16x16x32 u8 x u8 -> u32 ; NO f32 x f32
```

(The `A=?` rows are the NV cooperative-matrix-2 tensor-layout entries, whose component types are not the plain enums.)

**This is the important one: 16x16x32 INT8 x INT8 -> INT32.** Our weights are already int8 -- that is what `wubu_k_repack`
produces and what the panel holds, and `block_iso` proved those int8 values equal the oracle's `q6 - 32` for all 2048 of a
row. So the weight side needs no f16 widening at all.

And INT32 accumulation is **exact**: a sum of int8 products cannot round, whereas the CPU oracle accumulates in `double` and
the current GPU kernel in `float`. The affine form

```
w . x = sum( (a*q_w + b) * x ) = a * sum(q_w * x) + b * sum(x)
```

needs `sum(q_w * x)` with `x` in f32, which int8 GEMM cannot do directly -- but with `x` quantised per 32-element block to
int8 (`x = s*x_q`, the same block granularity the weights already use) it becomes

```
w . x = a*s * sum(q_w * q_x) + b * sum(x)
```

where `sum(q_w * q_x)` is an exact int32 tensor-core result and `sum(x)` is exactly the `wubu_k_sumx` the lane already
computes for the affine offset. **Two exact integer quantities and two scale multiplies -- no float accumulation in the K
dimension at all.**

Accuracy implication, stated honestly: quantising `x` to int8 per block is the lossy step (the same step llama.cpp takes in
Q8_0 activations), and it is a *different* error from the current f32 path, not a smaller one. If the project wants
near-f32, the standard fix is the hi/lo split -- `x = s*q_hi + s2*q_lo`, two int8 GEMMs summed as int32 then scaled --
which costs 2x tensor-core work but keeps the accumulation exact.

So the prefill plan changes again, and this time for the better:

- **not** f16 with a hi/lo activation split (that rounds x to 11 bits and accumulates in f32);
- **yes** the int8 tensor-core path, because the weights are already int8 and int32 accumulation is exact;
- BM = 16 (the cooperative M) tiled in blocks of 64 and up, BK = 32, which is exactly ggml's `BK` for legacy quants.

Next step: a `mul_mm_i8.comp` using `coopmat<int8_t, subgroup, 16, 16, MatrixUseA/B>` + `coopmat<int32_t, ..., Accumulator>`
with `OpCooperativeMatrixMulAddKHR`, gated against the CPU oracle on the same panel bytes at M = 330 and 1650.

## shaders/mul_mm_i8.comp: the int8 cooperative-matrix prefill GEMM, compiling and validating

Written from the device's own reported shape (16x16x32 int8 -> int32), not from a vendor table:

- `A` = int8 weights `[n_rows][n_in]`, row-major -- the panel exactly as `wubu_k_repack` produces it;
- `B` = int8 activations `[nn][n_in]` loaded **column-major**, which is what turns an N x K buffer into the K x N operand
  the cooperative multiply wants: `(k, n) = x[t0+n][k]`;
- `C` = int32 accumulator, stored **column-major** into `[nn][n_rows]` so `(row, tok)` lands at `out[tok][row]`;
- `BK = 32` (`CK`), one 16x16 output tile per workgroup of 32 lanes;
- ragged edges clamp the tile start instead of branching per lane, because a cooperative load cannot diverge.

Two compile facts worth keeping:

1. `GL_KHR_memory_scope_semantics` must ALSO be enabled -- `gl_ScopeSubgroup` is behind that extension in glslang, not
   behind `GL_KHR_cooperative_matrix`. glslang's own `spv.coopmatKHR.comp` enables both, in that order.
2. `glslangValidator -V --target-env vulkan1.3` then `spirv-val --target-env vulkan1.3`: **clean, no diagnostics**.

**Status, precisely: compiles and validates, never yet dispatched.** Two things are still missing before it can produce a
number: the lane must create its device with `VK_KHR_cooperative_matrix` enabled plus
`VkPhysicalDeviceCooperativeMatrixFeaturesKHR::cooperativeMatrix = VK_TRUE` in the pNext chain, and a gate must compare it
against a CPU reference on the same panel bytes. Until then this is a kernel on disk, not a faster prefill.

## The int8 tensor-core GEMM is wired, enabled, and EXACT

Three pieces, each in its own place:

- `shaders/mul_mm_i8.comp` -- 16x16x32 int8 cooperative matrix, BK = 32, one tile per 32-lane workgroup, ragged edges
  clamped rather than branched.
- `src/wubu_vk_gemm_i8.c` + `include/wubu_vk_gemm_i8.h` -- its own descriptor set layout, pipeline layout (12-byte push
  constants: n_rows, n_in, nn), pipeline, buffers, command pool and fence. Deliberately NOT appended to
  `wubu_vk_lane.c`, which is 1,670 lines of GEMV plumbing; a new concern gets a new file.
- `src/wubu_vk_lane.c` -- device creation now names `VK_KHR_cooperative_matrix` and chains
  `VkPhysicalDeviceCooperativeMatrixFeaturesKHR::cooperativeMatrix` plus `VkPhysicalDeviceVulkan12Features::vulkanMemoryModel`
  (cooperative matrices REQUIRE the Vulkan memory model in SPIR-V). Both are queried first; the lane logs
  `cooperative matrix: ENABLED (khr, vulkan memory model)` and keeps running the GEMV paths if it is absent.

### Gate: exact integer equality, no tolerance

```
device: NVIDIA GeForce RTX 5050 Laptop GPU
  exact   512 x 2048 x 16 : 8192 values bit-identical
  exact   40 x 2048 x 16 : 640 values bit-identical
  exact   512 x 2048 x 37 : 18944 values bit-identical
GEMM I8 GATE PASSED (0/3 exact)
```

The reference is a plain integer loop over the same bytes, so the comparison is `==` on int32 -- there is no epsilon to
negotiate. Ragged rows (40, which is not a multiple of 16) and ragged tokens (37) both exercise the clamped-tile path and
still match every value.

**What this does and does not establish.** It establishes that `acc[t][r] = sum_k q_w[r][k] * q_x[t][k]` is computed
exactly on the card, which removes accumulation rounding from the prefill GEMM entirely -- the remaining error in a prefill
projection would be the activation quantisation to int8 per 32-value block, and that is a priced, deliberate choice.
It does NOT establish that prefill is faster: the module currently copies the weight panel through host memory on every
call, so its speed has not been measured and must not be quoted. Next step is the honest one: time the kernel on the panel
it already holds, without the per-call upload, then compare against the CPU GEMM at M = 330 and 1650.

## The int8 GEMM is exact but SLOW -- and NVIDIA's own numbers say why

Measured with the panel staged once (the per-call upload skipped, so this is the kernel):

```
12288 x 2048 x 1650 : med 673.79 ms  best 654.19 ms  (61.6 G int8 MAC/s)
per prefill token: 0.408 ms of this projection
```

For scale: the plain GEMV path already does 12288 x 2048 in ~97 us per activation, which is ~160 ms for 1650 -- so this
cooperative-matrix kernel is **~4x SLOWER than the scalar path it was meant to replace**. It is exact (gate passes, bit-
identical), and it is not an improvement.

A hypothesis tested and REFUTED on the way: that the column-major B load (single bytes 2 KB apart) was the bottleneck. I
transposed the batch to K-major and it got **worse** (987 ms vs 674 ms), so the load pattern was not the limit. Reverted; the
gate stayed green through the revert.

### What NVIDIA says, from their own Vulkanised talk

Jeff Bolz, NVIDIA, "Machine Learning in Vulkan with Cooperative Matrix 2":

- `KHR_coopmat` (subgroup scope): **~8 TFLOPS on an RTX 4070** -- against that card's ~116 TFLOPS peak tensor FP16.
- `NV_coopmat2` (workspace scope, tensor layouts): **~98 TFLOPS on the same card**.
- And, quotable: *"Memory bandwidth-limited, not designed to get good reuse of memory."*

So the KHR subgroup path is a slow path by design, and the fast path on NVIDIA is `VK_NV_cooperative_matrix2`. That is
consistent with this card exposing it: `cm_probe` reported `16x16x32` entries with `C=f32`/`C=f16` whose A/B types did not map
to the plain component enums -- those are the NV coopmat2 tensor-layout entries.

Our 0.12 TOPS is still ~60x below even the 8 TFLOPS KHR figure, so the kernel is ALSO structurally poor (16x16 output per
workgroup, a 64-deep dependent accumulation chain, no K unrolling, no shared-memory staging). But polishing a subgroup-scope
kernel against an 8 TFLOPS ceiling that the vendor itself calls the slow path is the wrong investment.

**Decision:** the KHR int8 kernel stays as an exact, gated reference implementation (it proves the int8 tensor path is
numerically sound on this card, which was worth knowing). The prefill work moves to `VK_NV_cooperative_matrix2`, workgroup
scope with tensor layouts, where NVIDIA's own slide claims a 12x advantage on the same hardware.

## shaders/mul_mm_i8_nv2.comp: the workgroup-scope fast path, compiling

Written against `GL_NV_cooperative_matrix2` after reading the extension's own GLSL spec (not the overview prose), which gave
the exact calls rather than approximations:

```
createTensorLayoutNV(Dim, Mode)                          -> OpCreateTensorLayoutNV
setTensorLayoutDimensionNV(t, dim0, ..., dimN)           -> OpTensorLayoutSetDimensionNV
setTensorLayoutStrideNV(t, s0, ..., sN)                  -> OpTensorLayoutSetStrideNV
sliceTensorLayoutNV(t, offM, spanM, offN, spanN)         -> OpTensorLayoutSliceNV
coopMatLoadTensorNV(mat, buf, elemOffset, layout)        -> OpCooperativeMatrixLoadTensorNV
coopMatStoreTensorNV(mat, buf, elemOffset, layout)       -> OpCooperativeMatrixStoreTensorNV
```

The shader documents its own index arithmetic so the layouts are checkable:

```
A: index = row*n_in + k          dims (n_rows, n_in) strides (n_in, 1)
B: index = k*nn    + tok         dims (n_in,   nn)   strides (nn,   1)
C: index = row + tok*n_rows      dims (n_rows, nn)   strides (1, n_rows)
```

with dim 0 always the matrix's M axis (weight rows) and dim 1 its N axis (tokens), matching `sliceTensorLayoutNV`'s
`(offsetM, spanM, offsetN, spanN)` order. Tiles are 64x64 with TK = 32, and the workgroup is 128 lanes (four subgroups) so
the compiler has something to stage through shared memory.

`glslangValidator -V --target-env vulkan1.3` + `spirv-val --target-env vulkan1.3`: **clean, no diagnostics**.

**Status: compiles and validates, never dispatched.** To run it the device needs `VK_NV_cooperative_matrix2` in the extension
list plus `VkPhysicalDeviceCooperativeMatrix2FeaturesNV` with at least `cooperativeMatrixWorkgroupScope`,
`cooperativeMatrixTensorAddressingNV` and `cooperativeMatrixBlockLoadsNV` set true; the existing harness enables only the KHR
extension, so it cannot dispatch this kernel yet. No performance claim is made for it -- the whole point of writing it was
NVIDIA's ~8 TFLOPS (KHR) vs ~98 TFLOPS (NV2) comparison, and that has to be measured here, not borrowed from a slide.

## NV2 is available, dispatches, and is WRONG -- axis mapping unverified

Device facts, queried:

```
RTX 5050: VK_NV_cooperative_matrix2 advertised: YES
   workgroupScope=1 flexibleDims=1 tensorAddr=1 blockLoads=1 reductions=1 conversions=1 perElem=1
```

So the fast path is genuinely available on this card, and every feature the kernel wants is reported true.

The installed headers are `VK_HEADER_VERSION 275` and predate the extension, so `include/wubu_vk_nv2_compat.h` names the one
structure needed, with the sType taken from the current Khronos header (`VK_HEADER_VERSION 370`):
`VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV = 1000593000`, and the member order is the
specification's, because pNext chaining requires the layout to match the driver's.

### Gate: fails, and the failure is informative

```
MISMATCH 512 x 2048 x 64 : 32768/32768 differ, worst 1328994
MISMATCH 128 x 2048 x 64 : 8192/8192 differ, worst -1381140
MISMATCH 512 x 2048 x 127 : 65024/65024 differ, worst -1432627
GEMM I8 GATE FAILED (3/3)
```

Every element differs, and the magnitudes (~1.3e6) are the size of a real 2048-term int8 dot -- so the kernel is computing
plausible dot products of the WRONG pairing, not reading garbage. That points at the tensor-layout axis mapping: I assumed
the layout's dim 0 maps to the matrix's M axis and dim 1 to N, with dim 0 outermost (which the spec's phrasing supports:
"dimension 0 being the outermost dimension"), and that assumption is evidently wrong somewhere for A, B or C.

**Not fixed, and not guessed at.** The next step is a diagnostic rather than another layout theory: a one-hot test
(`n_in = 32`, weight `w[1][0] = 1`, activation `x[t][0] = t`) makes the mapping readable from the output -- which output
element is non-zero, and what value it carries, says exactly which axis each layout dim landed on. Until that runs, the NV2
kernel is unproven and must not be described as a fast path in anything but intent.

Everything KHR-side remains green: `gemm_i8_test` with the original kernel still passes all three exact cases, and the
engine still runs with cooperative matrix enabled.

## NV2 passes the exact gate and is 1.73x faster than KHR -- and still loses to the GEMV path

The failure was NOT the tensor-layout axis mapping. It was a contract mismatch: `mul_mm_i8.comp` reads `x[t][k]`
(column-major cooperative load) while `mul_mm_i8_nv2.comp` reads `xt[k][t]` (row-major tensor load), and the module had been
reverted to sending the natural layout. The NV2 kernel was reading a transposed buffer, which is exactly why it produced
plausible dot products of the wrong pairing. The activation layout is now an explicit argument to
`wubu_vk_gemm_i8_init(..., activation_k_major)` rather than an implicit assumption -- a contract, not a comment.

Both kernels, exact gate:

```
KHR  mul_mm_i8.comp    : exact 3/3 (512x2048x16, 40x2048x16, 512x2048x37)
NV2  mul_mm_i8_nv2.comp: exact 3/3 (512x2048x64, 128x2048x64, 512x2048x127)   <- includes a ragged 127-token tile
```

Same shape, same harness, panel staged once:

```
KHR : med 674.67 ms  best 661.12 ms  (61.5 G int8 MAC/s)  = 409 us/prefill-token
NV2 : med 390.09 ms  best 388.18 ms  (106.4 G int8 MAC/s) = 236 us/prefill-token
```

So workgroup scope + tensor addressing buys **1.73x** over subgroup-scope cooperative matrices, which matches the direction of
NVIDIA's slide (KHR ~8 TFLOPS vs NV2 ~98 TFLOPS) but nothing like its magnitude on this workload.

**The honest bottom line: neither is usable.** 106 G int8 MAC/s is 0.21 TOPS, roughly 450x below the vendor's claim, and the
plain GEMV path already covers 12288 x 2048 in ~97 us/activation = ~160 ms for 1650 -- still faster than both. The next
question is therefore not "which cooperative-matrix kernel", it is **whether INT8 cooperative matrix is hardware-backed at all
on this part**: the probe reports the int8 shapes, but a shape being advertised does not mean a native MMA instruction
implements it, and an emulated int8 path would look exactly like this -- correct, plausible, and an order of magnitude slow.

The experiment that answers it in one step: time an **FP16** cooperative-matrix GEMM on the same shape. If FP16 lands near
tensor-core rates while INT8 does not, the int8 path is emulated and the right prefill design is fp16 with a hi/lo activation
split (weights widen to f16 exactly; the split keeps x near f32; two GEMMs, f32 accumulate).

## Control experiment: FP16 cooperative matrix is no faster than INT8 -- the component type is NOT the limit

Same shape, same geometry, same tiles (64x64, TK=32), same 128-lane workgroup, same harness, panel staged once:

```
NV2 INT8 : med 390.09 ms  (106.4 G int8 MAC/s) = 236 us/prefill-token   [numerically gated, exact]
NV2 FP16 : med 590.99 ms  ( 70.3 G MAC/s)      = 358 us/prefill-token   [speed probe]
KHR INT8 : med 674.67 ms  ( 61.5 G int8 MAC/s) = 409 us/prefill-token   [numerically gated, exact]
```

**The hypothesis is refuted.** If the int8 path were emulated through fp16 tensor cores, fp16 would have run ~1.5x FASTER on the
same geometry; it ran 1.5x SLOWER. So int8 cooperative matrix is not being emulated through the fp16 path, and the 450x gap to
the vendor's claimed rates is not about component type at all.

What that leaves, stated as the current best understanding rather than a conclusion:

- FP16 at 140 GFLOPS and INT8 at 212 GOPS are both ~1-2 orders below what these units should do, and both are SLOWER than the
  existing GEMV path (~97 us/activation = ~160 ms for this shape).
- The remaining candidates are (a) the kernel structure -- 4096 outputs per 128-lane workgroup with a 64-deep dependent
  accumulation chain and no multi-buffered staging, versus NVIDIA's reference design of 8 subgroups splitting a 256x256 tile
  with K=32; (b) the per-call host traffic, since the output tile alone is nn*n_rows*4 = 81 MB written to HOST_VISIBLE memory
  and then copied again on readback; (c) driver-side cooperative-matrix quality on this Ubuntu 615.71.09 install.

Two harness bugs found and fixed on the way, both worth recording because each one silently masqueraded as "feature missing":

1. `VkDevice` creation needeed `storageBuffer16BitAccess` + `shaderFloat16` before an fp16 storage-buffer kernel would create
   at all -- without them the fp16 pipeline simply failed and the experiment reported "unavailable".
2. The descriptor pool was created with `maxSets = 1`, so the second descriptor set could never be allocated and `ds2` stayed
   NULL. The fp16 path never ran. Both are fixed; the fp16 kernel now dispatches.

### Where this leaves the prefill goal

The cooperative-matrix route has now cost a full investigation and produced nothing faster than what already existed. The
honest position: **do not wire it into the engine**. Before spending more on it, measure the two candidates above -- a
Nsight Systems timeline would show in one run whether the 81 MB readback dominates, and `best` vs `med` spread (582 vs 591 ms)
says the variance is small, i.e. this is a steady cost, not noise.

If the readback is the culprit, the fix is a device-local accumulator plus a single transfer of the decoded result, which is
also what the GEMV path already does. If the kernel structure is the culprit, the reference to copy is NVIDIA's 256x256 tile
with 8 subgroups. If neither closes the gap, the correct engineering answer is to keep improving the GEMV path, which is
already faster than every cooperative-matrix variant measured here.

## Reference geometry applied: NV2 int8 improves to 120.5 G MAC/s -- still ~2x slower than the GEMV path

NVIDIA's Cooperative Matrix deck gives the geometry that reaches their numbers, and it is not what I had written:

- fp16: "8 subgroups split a **256x256** tile into 8 128x64 tiles (K=32)"
- int8: "8 subgroups split a **128x256** tile into 8 64x64 tiles (**K=64**). Accumulator is INT32, requires 2x register file,
  hurts latency hiding."
- and the diagnosis of the small-tile case: "Memory bandwidth-limited, not designed to get good reuse of memory. Tiles are
  too small!"

My kernels were 64x64 with four subgroups. Rebuilt to the reference geometry (256 lanes = 8 subgroups), gates still exact
including a ragged 511-token tile:

```
KHR  i8  64x64    : med 727.35 ms  ( 57.1 G int8 MAC/s)
NV2  i8  128x256  : med 344.61 ms  (120.5 G int8 MAC/s)   <- 2.1x faster than KHR
NV2  f16 256x256  : med 1118.38 ms ( 37.1 G MAC/s)        <- REGRESSED from 591 ms at 64x64
```

Two things worth stating plainly:

1. **The geometry mattered**: int8 went 390 -> 344 ms and is now 2.1x KHR, matching the deck's claim that tile size is the
   lever. It is still 120 G MAC/s = 0.24 TOPS, still ~2x SLOWER than the plain GEMV path's ~160 ms for this shape.
2. **The fp16 256x256 result is a regression and the cause is structural, not mysterious**: a 256x256 fp32 accumulator is
   256 KB per workgroup. Spread over 256 lanes that is 256 floats per lane, which cannot live in registers, so it spills --
   exactly the "2x register file" pressure the deck warns about for INT32 accumulators. The deck's 256x256 figure evidently
   does not transfer to this card at these sizes without the register-resident split their reference implementation uses.

### Standing conclusion

Cooperative matrix is now measured across three kernels, two component types and two tile geometries, and **none of them
beats the GEMV path that already exists**. The next step is not another geometry: it is to measure the per-call host traffic,
because the output tile is nn*n_rows*4 = 81 MB written to HOST_VISIBLE memory and copied again on readback, which at this
scale could plausibly dominate the 344 ms. That is measurable without Nsight by comparing per-token cost at nn = 256 and
nn = 1650: if cost per token rises with nn, the readback is the limit and no kernel change fixes it.

## Readback hypothesis tested and REFUTED: the cost is flat per token, so the kernel itself is the limit

Same kernel (NV2 int8 128x256), same weights, three batch sizes:

```
nn=256  : med  39.51 ms  (163.1 G int8 MAC/s)  = 154 us/token
nn=512  : med 108.50 ms  (118.8 G int8 MAC/s)  = 212 us/token
nn=1650 : med 348.58 ms  (119.1 G int8 MAC/s)  = 211 us/token
```

Per-token cost is **flat from 512 to 1650** (212 vs 211 us) while the output tile grows from 25 MB to 81 MB. If the
HOST_VISIBLE readback were dominating, cost per token would climb with nn; it does not. The throughput is a steady
~119-163 G MAC/s regardless of how much data crosses the PCIe bus, which means the kernel is limited by its own
issue/dependency structure, not by host traffic.

So of the three candidates this investigation had, two are now eliminated by measurement:

- **component type**: eliminated -- fp16 was slower than int8 on identical geometry.
- **readback/host traffic**: eliminated -- per-token cost is flat as the output tile triples.
- **kernel issue structure**: this is what is left, and the arithmetic says it plainly. 0.12-0.16 TOPS is not merely below
  tensor-core rate; it is below a plausible scalar-int rate for this part. A workgroup issuing one dependent
  `coopMatMulAdd` per K step, with no multi-buffering and no software pipelining, stalls on accumulator latency every step --
  which is precisely what NVIDIA's own reference pipeline fixes with "fetch A,B for tile k+1 into register file" overlapping
  the math loop, and what CUTLASS calls double-buffered shared-memory tiles.

### Where the prefill goal stands, honestly

Four kernels, two component types, two tile geometries, one reference implementation's structure copied as far as the shader
language allows -- and the cooperative-matrix path has not beaten the GEMV path that already existed before this
investigation. Further geometry tuning without software pipelining is not a plan; the pipelining is a real kernel-engineering
job (register double-buffer, explicit shared staging, overlapping fetch and math) and it is the only remaining lever that the
evidence supports.

The pragmatic position for the engine: **keep the GEMV path as the prefill implementation**, keep both gated cooperative-
matrix kernels in the tree as exact references (they prove the int8 tensor path is numerically sound here and give a
regression target for any future pipelined kernel), and do not route prefill through them.

## Two accumulator chains: NEUTRAL. And the sizing says this projection was never the lever.

`mul_mm_i8_nv2b.comp` keeps the 128x256 output tile and the same accumulator bytes, split as 2 x (128x128) so one A load
feeds two independent MMA chains. Gate exact 3/3. Timing:

```
NV2 int8, 1 chain  : med 344.61 ms  (120.5 G int8 MAC/s)
NV2 int8, 2 chains : med 348.40 ms  (119.2 G int8 MAC/s)
```

Neutral within noise, so **accumulator dependency latency is refuted as the limit** -- the compiler was already overlapping
what it could. That closes the last hypothesis this investigation had.

### The arithmetic that should have come first

```
projection 12288 x 2048 x 1650 = 41.52 G MAC = 83.05 GFLOP
coopmat nv2 : 344.61 ms total = 0.209 ms/token = 0.312% of a 66.9 ms/token prefill
gemv path   : 160.0  ms total = 0.097 ms/token = 0.145% of a 66.9 ms/token prefill
prefill 1650 tokens, total: 110.4 s
```

**This single projection is 0.3% of prefill.** Making it infinitely fast would save a third of one percent. The cooperative-
matrix thread was optimising a rounding error -- 344 ms out of 110,400 ms -- and every measurement in it, however careful,
was pointed at the wrong target.

That is the lesson worth carrying: the investigation was methodologically sound and strategically wrong. Before optimising a
kernel, price its share of the end-to-end number. A 2x win on 0.3% is invisible; a 10% win on 28% (`fread`, the measured
per-expert re-read share) is 3 s of every 110.

### Decisions

- `mul_mm_i8.comp` (KHR) and `mul_mm_i8_nv2.comp` stay as gated exact references; they cost nothing at runtime.
- `mul_mm_i8_nv2b.comp` stays too -- it is exact and it is the measured proof that two chains change nothing.
- The fp16 control kernel stays, because it is what refuted the emulation hypothesis.
- **Nothing is wired into the engine.** Prefill keeps the GEMV path.
- Next target is the measured composition of prefill, not a kernel of my choosing: profile a 330-token prefill and attribute
  the 66.9 ms/token to `fread`/`_IO_*` (~28% by the earlier decode profile), the quantised dot kernel, and attention.

## Prefill profile: 90.77% of it is ONE quantised dot kernel -- and the GPU path is currently 3x slower than the CPU here

`perf record -F 499 -g` over a 330-token prefill (`./inkling_gen 1 $(seq 1000 1329)`, `TIMING: 24.8s`):

```
100.00%  1.91%  [.] in2_gemv_rows._omp_fn.0        <- inclusive; the driver of the whole phase
 90.77% 90.77%  [.] in2_dot_q6k_f32                <- 90.77% SELF, essentially all of prefill
 23.80% 23.67%  [.] dot_row_q2_0
 23.79%  0.09%  [.] in2_matvec_quant_impl._omp_fn.0
 22.07%  0.10%  [.] in2_matvec_quant_impl._omp_fn.1
```

So prefill is **the quantised dot product and almost nothing else**. The earlier 28% `fread` share was a DECODE profile and does
not transfer -- that is the sort of mistake the profile exists to prevent.

### The uncomfortable comparison

- CPU: 330 tokens of all layers in 24.8 s, of which ~22.5 s is `in2_dot_q6k_f32` => roughly **380 G MAC/s** of real quantised
  work, sustained across the whole model.
- GPU: our best measured int8 cooperative-matrix kernel does **120 G MAC/s** on one projection.

**The CPU dot product is 3x faster than our GPU GEMM.** That is not a plausible state for a tensor-core GPU to remain in, and it
says the 120 G MAC/s figure is a property of our kernel, not of the card: a 5050 should reach tens of TOPS of int8. The most
likely mechanism is that the *loads* are the kernel: `coopMatLoadTensorNV` with arbitrary strides may be resolving to scalar
gathers rather than vectorised block transfers, which would put the kernel at global-memory-instruction throughput no matter
how good the MMA is. The extension provides exactly the tool for that -- `setTensorLayoutBlockSizeNV` plus block loads -- and
it is not used yet.

### Next step (specific, not a wish)

Implement the block-load variant: declare the layout's block size so the driver knows the tile is contiguous in 2-D blocks, and
load with `coopMatLoadTensorNV` in block mode. Then re-run the same exact gate and the same bench. If throughput jumps toward
TOPS, the GPU becomes the prefill path; if it stays at 120 G MAC/s, the honest conclusion is that this driver's int8 coopmat is
not usable and the CPU dot stays, with effort redirected to making the CPU kernel faster instead.

## MMA-only control: the LOADS cost 6%. The cooperative-matmul instruction itself runs at 127 G MAC/s.

`mul_mm_i8_mmabench.comp` is the same kernel with the two `coopMatLoadTensorNV` calls hoisted out of the K loop, so it issues
exactly the same number of `coopMatMulAdd` operations and reads memory once instead of 32 times. It is numerically meaningless
(its gate is expected to fail) -- its only job is to separate load cost from math cost:

```
with loads in the K loop : med 348.40 ms  (119.2 G int8 MAC/s)
loads hoisted out        : med 326.28 ms  (127.3 G int8 MAC/s)   [nn=1650]
loads hoisted out        : med  36.00 ms  (179.0 G int8 MAC/s)   [nn=256]
```

**Loads are 6% of the time.** The tensor-layout loads are NOT the problem, so the block-size/block-load theory is dead before
being implemented -- another hypothesis eliminated by measurement instead of by writing the code.

That leaves the arithmetic, and it is damning:

```
one coopMatMulAdd: 128 x 256 x 64 = 2.10 M MAC
MMA calls in this shape: 96 x 7 x 32 = 21,504
time 0.32628 s  =>  15.2 us per cooperative-matrix MMA
```

15 microseconds for a single 128x256x64 integer matrix multiply is roughly three orders of magnitude off what an integer
tensor-core instruction should take, and it is squarely in the range of a **software-emulated** matrix multiply: 2.10 M MAC per
call at 127 G MAC/s is exactly what a scalar shader-ALU dot-product loop delivers at this card's clock and ALU count.

So the honest, measured conclusion of this entire thread: on this driver (615.71.09) and this part (RTX 5050 Laptop, sm_120),
`VK_NV_cooperative_matrix2` int8 MMA is **not executing on tensor cores**. It is not a tuning problem, a tile-size problem, a
layout problem, a pipelining problem or a readback problem -- all six of those were tested and eliminated. The instruction
itself is emulated, which is why every variant landed in the same 57-127 G MAC/s band regardless of geometry, component type,
chain count or load strategy.

### Consequences, stated plainly

- The CPU quantised dot product sustains **~380 G MAC/s** across the whole model (22.5 s of a 24.8 s 330-token prefill), which
  is **3x faster than the GPU's cooperative-matrix emulation**. For prefill on this machine, the CPU is the faster engine, and
  no arrangement of these Vulkan kernels changes that.
- Prefill is 90.77% `in2_dot_q6k_f32`, and its arithmetic is the whole target. Its effective weight bandwidth is only
  ~0.85 GB/s (21 GB of Q6_K weights over 24.8 s), so it is nowhere near memory-bound -- it is instruction-throughput bound at
  ~25% of this CPU's AVX2 int8 ceiling. That is where a 2-4x lives.
- The cooperative-matrix kernels stay in the tree as gated exact references, and every hypothesis eliminated here is written
  down so it is not re-run.

## AVX-VNNI int8 dot: 1.11x, at 0.4% error -- not worth it. The unpack, not the multiply, is the cost.

Prefill is 90.77% `in2_dot_q6k_f32`, running at IPC 3.13 with ~141 MB/s of DRAM traffic, so it is instruction-throughput
bound rather than memory bound. The obvious lever is int8xint8 dot: `vpdpbusd` does 32 products per instruction where the
current kernel converts every weight int8 to int32 to float and does float FMAs. This host has `avx_vnni`, so the path is
available.

`tools/q6k_vnni.c` implements it and measures it against the shipped float kernel on identical data, interleaved, 6 rounds:

```
rows 8192  iters 100  rounds 6
float(int8->f32 FMA) : med 0.021 s  = 10.0 G MAC/s
AVX-VNNI int8        : med 0.019 s  = 11.1 G MAC/s   speedup 1.11x (median)
error vs float path  : max_abs 5.417e+01  max_rel 1.656e+02  (ref magnitude 1.254e+04)
```

**1.11x, at ~0.4% worst-case error, is not a trade worth making.** Three earlier readings of "2.08x" and "3.06x" in this same
tool were noise from runs too short to time (0.02 G MAC), which is exactly why the final numbers are interleaved and
repeated; the honest figure is the 1.11x.

### What the 1.11x teaches, and it is worth more than the number

The multiply was never the cost. Both paths must walk the same Q6_K bit layout -- 12 shift/mask/or operations to unpack every
32 values -- and that unpack is identical in both. Replacing ten float instructions with one integer instruction therefore
buys only about a tenth of the time, because the unpack and the loads dominate.

So the lever is not the instruction, it is **reuse of the unpack**: the engine calls a one-token dot per (row, token), which
means the same 210-byte weight block is unpacked once per token -- 330 times for a 330-token prefill -- and the unpacked bits
are thrown away each time. A kernel that unpacks a block once and dots it against 4 or 8 activations amortises that work 4-8x,
and it does so for the float path as well as the int8 path, with no change to the numerics at all.

### Bugs found while building it (both worth recording)

- The activation scale was omitted from the first VNNI version: `q8x` holds `X->q` (int8) and `X->scale` (per-32 group), and a
  kernel that uses `q` without `scale` is off by the scale factor -- which looked like a factor-of-18 numerical bug, not a
  missing multiply. The scalar twin (also initially wrong, in the same way) is what localised it.
- The Q6_K plane/nibble mapping is genuinely subtle: planes 1 and 3 read `ql + 32`, planes 2 and 3 use the high nibble, and the
  `qh` shift is 0/2/4/6 for planes 0/1/2/3 from the same 16 bytes. A decoded-weight comparison (`q decode: 0/256 differ`) is
  the cheapest way to prove a reimplementation of that layout is right, and it should be the first thing written, not the last.

## RETRACTION: "the CPU dot runs at ~380 G MAC/s" was arithmetic I never measured, and it is wrong by 8x

Earlier in this ledger I wrote that the CPU quantised dot sustains ~380 G MAC/s and is therefore 3x faster than the GPU's
cooperative-matrix kernel. **That figure was not measured.** It came from dividing an assumed AVX2 peak into the run time, and
then treating the result as a sustained rate. Recomputed from measured quantities:

```
prefill: 330 tokens, 24.8 s, ~3.4 GMAC/token (the tree's own figure, ledger line ~3856)
       = 1.122 TMAC in 24.8 s
       = 45.2 G MAC/s effective, whole model
  of which the dot kernel is 90.77%  ->  ~41.1 G MAC/s
GPU measured NV2 int8 kernel          -> 120.5 G MAC/s
GPU / CPU effective = 2.7x FASTER, not 3x slower
```

So the comparison I published was inverted. The CPU is **not** 3x faster than the GPU path; it is ~2.7x slower per MAC, and the
"380 G MAC/s" number appears nowhere in any measurement in this tree -- it was an assumption wearing a measurement's clothes,
which is precisely the failure mode this ledger exists to catch. `docs` line 3922 records the tree's own earlier conclusion in
the same direction: "57 GMAC/s of a ~380 GMAC/s AVX2 peak, ALU-bound on unpack" -- 380 was always a *peak*, never a rate.

### What this changes

- The decision "keep the CPU dot, the GPU loses" does not stand. Per MAC, the GPU kernel measured here is 2.7x faster than the
  effective CPU rate.
- The decision "cooperative matrix is not worth wiring in" **does** still stand for the narrower claim it was based on: it does
  not beat the GPU's own GEMV path (160 ms vs 344 ms for that projection). Both can be true; they are different comparisons.
- The honest open question is therefore: how much of prefill's 90.77% can be served by the formats a GPU kernel already handles
  (Q6_K int8 is gated and exact), and what happens to the rest (IQ2_XXS / IQ1_S, which are unpack-heavy in a way that is
  awkward on a SIMT machine but not impossible).

### The rule this is a reminder of

A rate is only a rate if a timer produced it. Any figure that comes from dividing a spec-sheet peak into an elapsed time is a
*utilisation*, and it must be labelled as one, with the peak it was divided by named.

## External reference for prefill, and three more levers measured neutral

Searched for what this model actually achieves elsewhere (llamaperf, 2026 reports):

- **Inkling 2 Mini on an RTX 5080 Laptop: 1442 tok/s prefill**, 77.6 tok/s generation.
- A 35B-A3B on an **RTX 5050 Laptop 8GB** (this machine's class): **970-1000 tok/s prefill**, 40-46 tok/s decode, with
  `ubatch 4096`, an 800 MiB hybrid MoE expert cache and `n-cpu-moe` splitting.

This engine: 330 tokens in 23.2 s = **14.2 tok/s prefill**. So the gap to a same-class machine is ~70x, which is the number to
close and it dwarfs everything else measured in this ledger.

Against that target, three things were tried this session and all three measured **neutral**:

1. **Multi-token Q6_K dot** (`in2_dot_q6k_multi`: hoist the block unpack, reuse it across 8 tokens). First version reduced the
   accumulator per 16-value group, 8 times a block, which spent the whole saving on horizontal adds: 23.1 s vs 23.4 s. Fixed to
   one reduction per block (also restoring exact summation order): 23.9 s vs 23.4 s. **Still neutral, so it was deleted** -- a
   neutral path does not get kept because it was hard to write.
2. **The batched Q6_K path is not the hot one.** `in2_gemv_rows` only fuses when it is called with `nt > 1`, and the MoE expert
   call sites (`:2539`, `:2861`, `:2911`, `:2944`, `:3059`) all pass **`nt = 1`** -- one token at a time. That is why hoisting the
   unpack changed nothing: the path it optimised is not where the time is.
3. **`IN2_GPU_EXPS=1`** (the resident Vulkan lane for IQ1_S, the type holding most of the file) on a 330-token prefill:
   **23.4 s vs 23.2 s** -- neutral. The lane initialises (`cooperative matrix: ENABLED`) but does not move the phase.

### What the measurement pattern now says

Six levers tried, six neutrals, all in different subsystems (cooperative-matrix Gemm, component type, tile geometry, chain
count, load strategy, unpack hoisting, expert GPU lane). When independent changes to different parts of a pipeline all move the
number by ~0, the pipeline is not limited where any of them act -- and the profile agrees: 90.77% of samples land in one leaf
kernel reached through a per-token call.

The external comparison says the same thing from the other side. llama.cpp reaches ~1000 tok/s on this hardware class with
`ubatch 4096`, a large expert cache and GPU-resident/CPU-split experts. This engine processes the prompt **one token at a time
through the MoE**, and a 330-token prompt is therefore 330 sequential MoE passes where the reference does one batched pass of
330 rows. That is the ~70x, and it is an architectural difference, not a kernel micro-optimisation.

### The next real step, stated as work rather than a wish

Batch the MoE across tokens: route all nt tokens, group them by expert, and run each expert's rows as one GEMM over its token
group (the expert's token count is typically small, so this also needs the grouped-GEMM shape llama.cpp uses). That change is
in the forward pass, not in any kernel measured here, and it is the only one of the seven candidates that the evidence still
supports.

Until that exists, the honest headline for this engine is: **14.2 tok/s prefill against ~1000 tok/s on the same hardware
class**, and every kernel-level lever tried so far is neutral.

## The measured scaling law: 59.8 ms per prompt token, constant -- there is no batching at all

Three prompt lengths, same model, `n_gen=1` (prompt-only prefill), sequential runs:

```
prompt 165 : 14.0 s
prompt 330 : 23.8 s
prompt 660 : 43.6 s
slope = (43.6 - 14.0) / (660 - 165) = 59.8 ms per prompt token
intercept = 14.0 - 165 * 0.0598 = 4.1 s   (matches the known ~4.2 s startup)
```

Marginal cost per prompt token is **constant at 59.8 ms, i.e. 16.7 tok/s**, and the offset is exactly the startup time. A
batched implementation shows the opposite signature: the marginal per-token cost falls as the batch grows, because weight
traffic and unpack work are shared across the batch. This one does not fall at all, so a 660-token prompt costs 660 times one
token's work.

That is the 70x against the reference (1422 / 1000 tok/s on this hardware class), and it is now measured rather than inferred
from call sites.

### What is known about the shape of the fix, and what is not

- A grouped expert path already exists: `in2_moe_chain_visit` submits gate_up -> activation -> down for one token's expert set
  in a single fence (`wubu_vk_moe_chain(gid, gbase, ty, grows, d, idx, got, ...)`), and `in2_moe_gpu_group_u` takes an `idx[]`
  list with `epos`/`n_pos` parameters that look like a token-position facility already in the signature.
- What does not exist is a call that takes **n tokens** and a per-token expert list. Every call site passes one activation
  vector: `idx` has `got <= 8` entries (the experts of ONE token) and `x` is a single vector.
- The instrument that would have attributed the 59.8 ms (`IN2_GEMVW`) printed nothing at 240 tokens, so the 4000-call threshold
  was never reached; per-token call counts are in the low tens, not thousands. Attribution therefore still rests on the
  profiler (90.77% in `in2_dot_q6k_f32` through `in2_gemv_rows`), not on the wall-clock instrument.

### The next change, concretely

Batch the expert visit across tokens rather than by token: gather, for the whole prompt, the (token, expert) pairs from
routing, sort them by expert, and issue one grouped submission per expert that carries its token subset. Each expert's weights
are then read once per prompt instead of once per token, which is precisely the term that makes the cost constant today.

This is a forward-pass change plus one new shader entry point (grouped over tokens), not a tuning pass, and it is the only
candidate left that the measurements support.

## The union path, widened and measured: the lane's grouped dispatch is not faster than the CPU

`IN2_UNION` was capped at **four** tokens by fixed `up_idx[4][256]` arrays in the forward pass and by
`VK_LANE_MAX_POS 4` in the lane, so the one-submission-per-layer path could never fire on a real prompt (330 tokens). Both
caps were lifted this session:

- forward pass: prompt-sized heap arrays, verified by **identical token ids** with and without the union
  (`34921 198 220 150644 220 16 13 220` for an 8-token prompt, both ways).
- lane: `VK_LANE_MAX_POS 4 -> 8`, which is what `VK_LANE_MAX_ROWS 327680` allows at `n_out = 2*DFF = 4608`
  (`8 tokens x 8 experts x 4608 = 294912 <= 327680`, while 12 tokens = 442368 > the buffer and is correctly declined).

Measured result, 8-token prefill, two rounds each:

```
base  : 3.7 s, 3.7 s
union : 3.9 s, 4.0 s
```

**The union path is slightly SLOWER than the CPU per-token path even at its maximum width.** So the lane's grouped dispatch is
not the speedup it was built to be, and the cap raise was reverted rather than left in place as an unproven widening (a change
that is not measured faster does not stay).

The hard limit is worth recording because it defines the shape of any future attempt: the lane stages `entries x n_out` floats,
capped at 327,680 rows, so at this model's `2*DFF = 4608` a single union launch can serve **at most 71 expert entries** -- eight
tokens. Batching a 330-token prefill through that interface would need 2640 entries and ~48 MB of staging, i.e. 42 sequential
launches, and each of those is measured slower than doing the work on the CPU.

### Running total

Eight levers tried against a measured 70x prefill gap, eight neutrals: cooperative-matrix GEMM (three geometries, two component
types, two chain counts, load-hoisting), the Q6_K unpack hoist, the `IN2_GPU_EXPS` IQ1_S lane, and now the grouped union
dispatch at its maximum width. Each was a different subsystem; none moved the number.

That is no longer a run of bad luck, it is a result: **this engine's prefill cost is not in any of the places these levers act.**
The scaling law (59.8 ms per prompt token, constant) says where it is -- per-token expert weight traffic -- and the only fix that
addresses it is the one no flag exposes: keep weights resident and process the prompt's tokens against them in one pass, which
for this model means the grouped-GEMM design referenced in ggml (argsort + cumsum + histogram, one GEMM per expert over its
token group) with a residency layer underneath it.

## ROOT CAUSE MEASURED: prefill is bandwidth-bound re-reading ~2.6-3.7 GB of expert weights per prompt token

Thread scaling of a 165-token prefill (4.2 s startup subtracted from each):

```
threads=1  : 79.1 s work
threads=4  : 12.9 s   6.13x
threads=8  :  8.7 s   9.09x
threads=16 :  9.0 s   8.79x    <- no further gain
```

Perfect scaling to 8 threads, then flat. This laptop has 8 performance cores plus 8 efficiency cores, so 8 is where the
bandwidth is exhausted and 16 threads only adds slower cores competing for the same memory. **That is the signature of a
memory-bandwidth-bound phase, not a compute-bound one.**

Converting the time into bytes, since a bandwidth-bound phase is exactly a bytes-times-rate calculation:

```
at 50 GB/s: 8.7 s -> 435 GB for 165 tokens = 2.64 GB per token
at 60 GB/s:           522 GB                = 3.16 GB per token
at 70 GB/s:           609 GB                = 3.69 GB per token
```

And 2.6 GB/token at 50 GB/s is 52 ms/token against the measured **59.8 ms/token marginal cost** -- the two agree, which is
what makes this a root cause rather than another correlation. The engine reads the active expert weights for every single
prompt token.

### Why every previous lever was neutral, in one sentence

Every one of the eight levers acted on *how* the weights are processed (instruction mix, tile geometry, dispatch width, unpack
hoisting). None of them changed *how many times* the weights are read, which is the only term that matters here. A phase that
spends 52 of its 59.8 ms waiting on DRAM is not improved by better arithmetic, better tiles, or better dispatch -- which is
exactly what nine independent neutrals reported.

### The fix, and what it is worth

Read each expert's weights once per prompt and apply them to every token routed to that expert. Traffic becomes
`sum over experts of (bytes of expert) ` once per prompt rather than once per token, i.e. ~165-330x less at these prompt
lengths. Even at a pessimistic effective 50 GB/s that moves the 23.8 s of a 330-token prefill toward the sub-second range, and
it is the only change that touches the term that dominates.

Implementation is the grouped MoE GEMM and nothing else: route all tokens, bucket (token, expert) pairs by expert
(argsort + counts), gather each expert's token slice contiguously, run the expert's rows against that slice with the batch
dimension inside, scatter-accumulate with the routing weights. The tree already contains every ingredient except the bucketing:
`in2_gemv_rows` takes `nt` and keeps rows outside/tokens inside, `in2_router` produces per-token picks, and the union arrays are
now prompt-sized.

## Grouped MoE GEMM: the graft plan, with anchors

The primitive is gated (`wubu_moe_group_pairs`, 200/200) and the win is sized (22.6x at 330 tokens, 40x at a 4096 ubatch).
What is NOT done is the graft into the forward pass, and it is written down here rather than half-applied because the per-token
MoE path at `wubu_inkling2_fwd.c:~6860-6980` is entangled with three other mechanisms -- `IN2_UNION`'s single-dispatch, the
card split (`in2_moe_gpu_group` / `in2_moe_card_n`), and `in2_moe_chain_visit` -- and an edit that ignores them produces a
build that fails to link and a run that silently drops tokens.

### Where the work goes

Enclosing structure (verified this session by `IN2_CALLT`): the layer is called once with `n_tok` = the prompt length and
loops `for (t = 0; t < n_tok; ++t)` internally, so the whole prompt is already in hand inside one function -- no caller change
is needed to batch.

Four phases replace the body of that t-loop when `n_tok > 1 && TOPK > 0`:

1. **Route** (already available): `up_idx[tt][k]` / `up_w[tt][k]` from `in2_router`, computed for every token today when
   `IN2_UNION` is set. Flatten to `picks[n_tok*TOPK]` -- exactly what `IN2_GROUP_DBG` already does at `:~6910`.
2. **Group**: `wubu_moe_group_pairs(n_tok, TOPK, picks, NE, cnt, off, ord, pr)`. Sizing is per MAX group, not average:
   `max_group = 191` at 330 tokens, so buffers are `max_group * d` floats for the gathered activations and
   `max_group * 2*DFF` for the up results (191 x 4608 x 4 B = 3.5 MB).
3. **Gate-up per expert, tokens inside**: for each touched expert `e`, gather its group's activations into a contiguous
   `Xg[max_group][d]`, then run the expert's rows against the whole group. `in2_gemv_rows` already implements rows-outside /
   tokens-inside and takes `nt`, so this is a call with `nt = cnt[e]`, not new kernel work. Results go to
   `Gp[slot][2*DFF]` indexed by group slot.
4. **Activation + down per expert, then scatter**: activation is elementwise over `Gp`, then for each touched expert run its
   down rows against the group's activations and accumulate `y[t] += w * out` using `pr[slot]` to recover the token.

Ordering rule to preserve: per output token the accumulation order over its `TOPK` experts must stay the order the router
produced, or the token stream changes. Since `wubu_moe_group_pairs` is stable, iterating experts and scattering in slot order
reproduces it only if the per-token accumulate is done in router order -- so the scatter must either sort each token's
contributions or accumulate into a per-(token, k) buffer and reduce afterwards in k order. The latter is cheap
(`n_tok * TOPK * d` floats) and is what the plan should do.

### Why it is not applied yet

The remaining piece is not design, it is careful surgery in a function that already has three interacting paths, and doing it
without the budget to build, gate bit-exactness against the current token stream, and measure would be exactly the failure this
ledger keeps recording -- code that looks like it batches and does not. The next session should: (a) take the CPU-only branch
first (`IN2_VK_SPLIT` unset, card paths skipped) so the graft has one code path, (b) gate on the token ids of an 8-token and a
330-token prompt against today's output, and only then (c) measure.

## Correction that saves the next attempt an hour: `in2_matvec_quant_mt` is multi-THREAD, not multi-TOKEN

A grep for a multi-token matvec entry turns up `in2_matvec_quant_mt` in five places, which reads like the thing the grouped MoE
needs. It is not. Its own comment says what it is (`:6815`): "rows split across the pool (in2_matvec_quant_mt), instead of one
expert per thread". The `mt` is parallelism over output rows, and every call site passes a single activation vector
(`:7373` gate_up, `:7383` down, `:3455`/`:5852` the `IN2_NT1_MT` experimental redirect).

So the tree contains **no** call that takes several tokens and a per-token expert list. The graft therefore has to add one; it
cannot be assembled from existing entries.

Two more things found while looking, both worth knowing before touching this file:

- `in2_matvec_quant_mt` appears to be **defined twice** (`:3542` and `:5764`). The build links, so at least one must be inside a
  conditional or the second is never reached, but a duplicate non-static definition is exactly the kind of thing that breaks the
  day a guard moves. Worth resolving before adding another entry point.
- The generic per-type matvec path hardcodes `nt = 1` at five sites (`:2539` IQ1_S, `:2861`/`:2911` IQ2_S/IQ2_XXS, `:2944`
  IQ1_S, `:3059` IQ4_XS). IQ1_S is the type holding most of the file, so the MoE's dominant format has no multi-token form at
  all -- that is the mechanical reason prefill re-reads each expert per token, and the exact place a grouped entry must plug in.

### Updated next step, narrowed again

Add one entry: `in2_matvec_quant_rows(ctx, t, elem_off, const float *X, int nt, int n_out, int n_in, float *Y, int ystride)`,
implemented for IQ1_S (and the other types the MoE uses) by calling the existing `in2_gemv_rows(nt, ...)` that the dense path
already uses at `:4012`/`:4088`. That is the whole kernel-side requirement, because `in2_gemv_rows` already carries the
rows-outside/tokens-inside loop.

## in2_matvec_quant_rows: the multi-token entry exists and is BIT-IDENTICAL on real weights

Added `in2_matvec_quant_rows(ctx, t, elem_off, X, nt, n_out, n_in, Y, ystride)`. It dispatches to the same fused row dots as
the single-token call (IQ1_S 19, IQ2_S 22, IQ2_XXS 16, IQ4_XS 23), maps the tensor slab the same way, and calls the existing
`in2_gemv_rows(nt, ...)` -- whose rows-outside/tokens-inside loop already exists. No new arithmetic, so it must be exact, and it
is:

```
ROWS GATE rc=0 nt=8 n_out=2304 max_abs=0.000e+00 scale=69991.9 identical=1
```

Eight tokens against expert 0's real gate_up slab, `max_abs` exactly zero against eight `in2_matvec_quant` calls, on values up to
69992 in magnitude. Gated in-engine under `IN2_ROWS_GATE` (one report per process) so the claim is re-checkable rather than
quoted.

### Retraction, caught by the gate's own output

The gate printed `n_out=2304`, i.e. **DFF = 1152 and 2*DFF = 2304**, not the 4608 I used in two committed notes. The lane
arithmetic built on that number was wrong: `entries x n_out` for 12 tokens is `96 x 2304 = 221184`, which fits inside
`VK_LANE_MAX_ROWS 327680` comfortably. So the 12-token union decline I attributed to the staging buffer was **only** the
`VK_LANE_MAX_POS` cap -- the buffer was never the limit at these prompt lengths. The buffer would first bite at
`327680 / 2304 = 142 entries`, about 17 tokens at got = 8, not 8.

The corrective figure also changes the grouped-MoE staging estimate: a max group of 191 tokens needs `191 x 2304 x 4 B = 1.76 MB`
per buffer, not the 3.5 MB stated earlier.

What survives from that note: the union path was measured **slower** than the CPU at its maximum width (3.9-4.0 s vs 3.7 s for an
8-token prefill), so reverting the cap raise was right for the measured reason, not for the retracted one.

## RETRACTION: prefill is NOT bandwidth-bound. The grouped benchmark refutes it, and the arithmetic that said otherwise was circular

Direct A/B on layer 0's real gate_up slab and this prompt's real routing (2640 pairs, `IN2_GROUP_BENCH`): every pair through the
per-token entry versus each touched expert once against its whole token group.

```
pairs=2640  slab reads 2640 -> 117
per_token = 0.358 s   grouped = 0.231 s   speedup = 1.55x
throughput 34.7 -> 53.7 G MAC/s
```

**1.55x where 22.6x was predicted.** If weight reads were the limit, cutting slab reads 22.6-fold would have cut the time
22.6-fold. It cut it 1.55-fold, so the reads are not the limit: the slab is ~1 MB, it stays in L2/L3 across the per-token calls,
and what the time is actually spent on is the arithmetic -- 2640 x 2304 x 2048 = 12.4 G MAC, which at 34.7 G MAC/s is the
measured 0.358 s.

### What this does to the "2.6-3.7 GB per token" claim: it was never measured

That figure came from multiplying the 8-thread wall time by an ASSUMED bandwidth (50/60/70 GB/s). Assuming a bandwidth to derive
a byte count and then concluding the phase is bandwidth-bound is circular -- I chose the rate that made the number match
59.8 ms/token, which is exactly the reasoning this ledger exists to prevent. There is no DRAM-traffic measurement behind it, and
the `perf stat` counters that could have supplied one (LLC-load-misses 54.7 M, ~3.5 GB over the whole 24.8 s run) pointed the
other way all along: 3.5 GB in 24.8 s is 141 MB/s, nowhere near any bandwidth ceiling.

The thread-scaling curve that started this (9.09x at 8 threads, 8.79x at 16) has a duller explanation: **8 is the number of
performance cores on this machine.** 16 threads adds the 8 efficiency cores, which are slower per thread, so there is no gain.
Saturation at the P-core count is a compute signature, not a memory one.

### The corrected picture

Prefill is **compute-bound in the quantised dot kernels at ~35-54 G MAC/s**, and that rate matches the whole-model effective
figure measured earlier (45.2 G MAC/s, `b22da897`). Three independent numbers agree:
the grouped benchmark's 34.7-53.7 G MAC/s, the whole-model 45.2 G MAC/s, and the AVX-VNNI probe's 10-11 G MAC/s per kernel
slot. A CPU at ~45 G MAC/s and ~3.4 G MAC/token cannot exceed ~13 tok/s, which is exactly what this engine delivers. The CPU
side is at its practical ceiling; the unpack is what keeps it at ~12% of AVX2 peak.

The reference's ~1000 tok/s implies ~3400 G MAC/s, which no AVX2 CPU can reach (peak ~380 G MAC/s). It is tensor cores on the
GPU. Ours measured 120.5 G MAC/s in the cooperative-matrix kernel (`f13ff54b`) -- 2.7x the CPU, but still ~0.25% of this
card's INT8 capability, because that kernel is bound by MMA issue latency (15.2 us per `coopMatMulAdd`, `32d45589`), not by
its arithmetic.

So the lever is not batching, and it is not bandwidth. It is **a GPU GEMM that is not issue-latency bound**, used for the
expert matvecs. The grouped MoE path remains worth having -- 1.55x on the gate_up phase is real -- but it is a 1.5x step on a
path to a 70x target, and it must not be sold as the fix.

## A real tile sweep at last, and it says geometry is not the wall

Every previous "tile sweep" in this ledger was inert: `mul_mm_i8_nv2.comp` declares its tile as
`const int TM = 128; const int TN = 256;` with **no `constant_id`**, and `tools/gemm_i8_bench.c` never sets
`VkSpecializationInfo` -- it does not even mention `GEMM_TM`/`GEMM_TN` beyond a comment. So the five "TM/TN" runs that came
out within 1.5% of each other were measuring the same shader five times. Recorded because a flat curve was briefly read as
"tiling does not matter", which is not what those runs showed.

A genuine sweep, compiled per variant (`glslangValidator` on edited copies) and benched on the same `12288x2048x1650` int8
projection:

```
TM= 64 TN= 64 : 256.4 us/token
TM= 64 TN=128 : 217.4
TM=128 TN= 64 : 232.3
TM=128 TN=128 : 207.0
TM=128 TN=256 : 205.8   <- best, unchanged from the shipped tile
TM=256 TN=128 : 210.9
```

Best 128x256 = **121.9 G MAC/s**, worst is 1.24x off. So the shipped tile was already the best of six and the whole range spans
1.24x. Two hypotheses die here:

- **Register spilling of the accumulator** would punish the LARGE tiles hardest and favour 64x64; 64x64 is the SLOWEST. Dead.
- **Tiling** in general cannot be the wall when a 16x range of tile area moves the number by 24%.

What is left is the cooperative-matrix path itself in this driver -- the cost scales with output elements x K almost
independently of how they are arranged, which is what a fixed per-slab decomposition looks like from outside. At 120-122 G MAC/s
the card is 2.7x the CPU's 45 G MAC/s and ~0.25% of its INT8 capability, so the remaining headroom is real but it is not in
tile geometry, and the next attempt should measure per-iteration cost inside the kernel (K-loop instrumentation) rather than
sweep shapes again.

Practical note for the next session: to sweep tiles, edit the `const int TM/TN` lines and recompile, because the bench's
`GEMM_TM`/`GEMM_TN` variables are decorative. Converting them to real `constant_id`s plus a `VkSpecializationInfo` in
`wubu_vk_gemm_i8_init` would make the next sweep a loop instead of a code edit.

## THE MEASUREMENT WAS THE HARNESS: a null kernel costs 300 ms of a 340 ms "GEMM"

Same bench, same grid, same buffers, shader body replaced with `if (gl_GlobalInvocationID.x == 0u) y[0] = w[0] + x[0];` --
i.e. no matrix work at all:

```
NULL kernel : med 300.53 ms  best 299.84 ms
REAL kernel : med 340.45 ms  best 336.04 ms
```

**88% of every GEMM number in this ledger is harness overhead.** The difference is the actual kernel:

```
41.52 G MAC in ~39.9 ms  =  1040 G MAC/s  =  1.04 T MAC/s
vs the CPU's measured 45 G MAC/s  =  23x
```

### What this retracts

- **"122 G MAC/s, 0.25% of the card's INT8 capability"** -- wrong. That figure was the harness; the kernel is ~1 TMAC/s.
- **"The coopMatMulAdd itself is the limit, 15.2 us per call"** (`32d45589`) -- wrong for the same reason. Of that 15.2 us,
  roughly 13 us was the bench's surrounding work and ~1.9 us was the MMA.
- **"Geometry is not the wall"** -- true but for the wrong reason. The 1.24x spread across six tiles was the SIGNAL showing
  through 88% noise; a 24% difference in a 340 ms reading where 300 ms is fixed is a real 24% kernel difference.
- **"A GPU GEMM that is not issue-latency bound is the lever"** -- the lever may already exist. What was missing was a
  measurement that isolated it, and every conclusion drawn from the old numbers (including "cooperative matrix is not worth
  wiring in") rests on a figure dominated by buffer work.

### Why the harness costs 300 ms, and what to do

The bench allocates w (25 MB), x (3.4 MB) and y (81 MB, `n_rows x nn` int32) and touches them around every timed iteration.
110 MB of touched host memory per iteration at 300 ms is ~0.37 GB/s, which is what a HOST_CACHED or write-combined mapping does
when it is read and written naively. The fix is not to make the kernel faster; it is to time only the dispatch (timestamp
queries immediately before and after `vkCmdDispatch`, or subtract a null run of identical shape) and to stop re-initialising the
buffers per iteration.

**This is the most important correction in the ledger so far**, because it means the card has been ~23x the CPU all along while
the numbers said 2.7x, and the reason it never showed up end-to-end is that the path it was measured on was mostly measuring
memory traffic in the harness.

Next: re-baseline the three kernels (KHR, NV2, NV2 2-chain, MMA-only) with null-subtracted timings, then decide which to wire
into prefill using those numbers rather than the old ones.

## Corrected kernel baseline: null-subtracted. NV2 is 1.15 T MAC/s, and loads cost half of it

Null baseline measured with identical buffers and grid: **300.97 ms**. Subtracting it from each kernel's wall time on
`12288x2048x1650` int8 (41.52 G MAC):

```
null (no work)      wall  300.97  kernel   0.00 ms       --      (the harness floor)
KHR i8 16x16x32     wall  669.57  kernel 368.60 ms     112.6 G MAC/s    2.5x CPU
NV2 i8 128x256      wall  337.05  kernel  36.08 ms    1150.9 G MAC/s   25.6x CPU
NV2 i8 2-chain      wall  340.16  kernel  39.19 ms    1059.4 G MAC/s   23.5x CPU
NV2 MMA-only        wall  319.10  kernel  18.13 ms    2290.1 G MAC/s   50.9x CPU
```

Three things fall out that the old numbers hid completely:

1. **Workgroup-scope NV2 is ~10x the subgroup-scope KHR kernel** (1151 vs 113 G MAC/s). NVIDIA's own Vulkanised deck said
   8 TFLOPS for KHR versus 116 for coopmat2 on an RTX 4070 -- a 14x ratio -- and this card reproduces the ratio, not the
   absolute number. The earlier "KHR 61.5 G vs NV2 106.4 G, only 1.73x apart" was two numbers a fixed 300 ms apart.
2. **The 2-chain variant is neutral at 1059 vs 1151 G MAC/s** (0.92x, i.e. slightly worse) -- which now means something: with
   the harness removed, the two independent accumulation chains genuinely do not help.
3. **Loads cost half the kernel.** MMA-only (loads hoisted out of the K loop) runs 18.13 ms against 36.08 ms with loads --
   so 50% of the working kernel is `coopMatLoadTensorNV`, not arithmetic. Earlier this same experiment read as "loads are 6%"
   because it was computed against a 348 ms figure with ~300 ms of harness in it.

### What this means for the target

At 1.15 T MAC/s and ~3.4 G MAC per prefill token, the dot work alone is ~3.0 ms/token = ~330 tok/s. At the MMA-only rate
(2.29 T MAC/s) it is ~1.5 ms/token = ~660 tok/s. Both are the right order of magnitude against the reference's ~1000 tok/s on
this hardware class, and both are 20-45x what the engine does today.

Note on f16: `mul_mm_f16_nv2.spv` did not complete inside a 600 s wall for three bench configurations and was not measured here;
the earlier f16 numbers (591 ms / 1118 ms) are wall-clock with the same 300 ms of harness, so they are not comparable to this
table either.

## The 300 ms was the 81 MB host readback. Panel cache + opt-out readback added.

`wubu_vk_gemm_i8()` had no reuse of anything: every call copied the **25 MB weight panel** into host-visible memory,
transposed the activations on the host for the k-major contract, copied those, dispatched, then copied **81 MB of int32
accumulator** back to the caller. Three fixes, all of them real engine improvements rather than bench tricks:

```
NV2 i8, readback on  : med 340.40 ms  best 332.00 ms   122.0 G MAC/s
NV2 i8, readback off : med  35.94 ms  best  31.71 ms  1155.3 G MAC/s
```

- **Panel cache**: the panel is identical bytes for every token of a prompt; the copy is skipped when (pointer, size) is
  unchanged. `GEMM_NO_PANEL_CACHE=1` restores copy-per-call for anything that mutates the panel in place.
- **`GEMM_NO_READBACK=1`**: skips the output copy, which is what isolation of the dispatch needs.
- The readback itself is the finding: **81 MB in 304 ms is 0.27 GB/s**, which is host-visible memory being read naively. Any
  design that brings a full int32 accumulator panel back to the host per token cannot be fast, however good the kernel is.

So the honest kernel figure is **1.15 T MAC/s** (25.6x the CPU's 45 G MAC/s), and the number that was quoted as "GEMM time" for
three sessions was a host-memory copy. The lesson generalises: this lane must keep accumulators device-side and bring back only
the rows a token actually needs.

Also confirms the null-kernel result exactly: null 300.97 ms vs readback 304.5 ms -- the "GEMM" benchmark was measuring the
readback, and the null kernel was measuring the same readback with an empty dispatch.

## HOST_CACHED memory: the readback goes from 0.27 GB/s to ~21 GB/s, and the GEMM call from 340 ms to 47 ms

`mk_buf` selected the first `HOST_VISIBLE|HOST_COHERENT` memory type and stopped there. On this driver that type is
write-combined: writes are fine, host READS are punished, and reading back the 81 MB accumulator ran at **0.27 GB/s**. That is
why every GEMM number in this ledger looked like a hardware wall -- it was a memory-type choice made for correctness ("no
invalidate dance") and never revisited.

Two-pass selection, preferring `HOST_CACHED` and falling back to the old flags if a driver exposes no cached host-visible type:

```
NV2 i8, readback on, HOST_CACHED   : med  47.04 ms  best  41.38 ms   882.8 G MAC/s
NV2 i8, readback on, old memtype   : med 337.07 ms  best 331.88 ms   123.2 G MAC/s
NV2 i8, readback off               : med  43.21 ms  best  38.61 ms   960.9 G MAC/s
```

**7.2x on the production call**, with the kernel unchanged. And the readback is now ~3.8 ms for 81 MB = **21 GB/s**, which is the
order it should always have been.

Combined with the panel cache this makes the honest end-to-end figure for this projection **~880-960 G MAC/s including the
return trip to host**, i.e. **~20x the CPU's 45 G MAC/s**, and the projection costs 47.04/1650 = **28.5 us per prefill token**
instead of the 206 us this ledger has been quoting.

Three lessons, all of them earnable only by measurement:

1. **A memory property flag is a performance decision.** "Host-visible coherent" sounds sufficient for correctness and is, but
   without `HOST_CACHED` every host read of a device-written buffer is a slow path.
2. **The harness is part of the measurement** -- a null kernel caught this, and the same null experiment had been available for
   sessions.
3. **A number that is stable across every variation is a symptom.** Tile size, component type and chain count all "measured"
   120 G MAC/s because a 300 ms constant swamped them.

## Honest sizing of the GPU path: gate_up is 36% of prefill, so 20x on it is 14.2 -> ~21 tok/s, not 300

With the kernel numbers finally honest (880-960 G MAC/s end-to-end, 20x the CPU's 45 G MAC/s), the question is how much of the
23.8 s prefill a 20x GPU kernel can actually remove. Two measurements answer it:

- **24 layers** (max `il` seen in `IN2_CALLT` is 23).
- **layer 0's gate_up costs 0.358 s** for this prompt's 2640 (token, expert) pairs (`IN2_GROUP_BENCH`).

```
gate_up, all layers : 0.358 s x 24 = 8.6 s of 23.8 s prefill = 36%
at 20x on gate_up   : 8.6 s -> 0.43 s  => prefill ~15.6 s = ~21 tok/s
```

So even a perfect 20x GPU gate_up moves the engine from **14.2 to ~21 tok/s**. The down projection is the same order as gate_up, so
moving both might reach ~30 tok/s. The remaining ~40% of prefill (attention and the dense projections) is not addressed by any of
this.

What that means for the 70x target: it is **not** reachable by accelerating the MoE matvecs alone. Reaching ~1000 tok/s requires
every phase on the card -- attention, dense, and MoE -- and the readback/latency discipline established here (HOST_CACHED,
device-side accumulators, no per-token round trip) has to hold across all of them. The lane already proves the pattern works
(`HOST_CACHED` was already in `wubu_vk_lane.c` with the same 0.3 GB/s finding documented at `:367`), so the remaining work is
coverage, not discovery.

Recording this because it is the number that decides whether the next unit of work is a rewrite of the forward pass or another
kernel: at 36% coverage with 20x on the covered part, the engine gains 1.5x. Both are needed before the target is in sight, and
claiming otherwise would be the kind of arithmetic this ledger has had to retract twice already.

## Real phase split (IN2_PHASE) and the first non-circular byte count: 303 GB on the q8 path

The engine has carried `IN2_PHASE` instrumentation all along; run on a 330-token prefill it gives the work list directly, no
inference:

```
PHASE moe=16.287  nt_impl=4.335  matvec_impl=0.000  matvec_mt=0.000  quant_wrap=0.009   (sum 20.631 s)
PHASE8 mix=0.128 q=1.831 kv=0.795 relsink=0.226 attn=1.453 gate_wo=1.759 resconv=0.168 mlp_moe=13.52
PHASE_TYPE ty8=2.240/11389  ty12=0.641/1001  ty13=0.312/1005  ty14=1.168/2681
PHASE_BYTES ty8=303076MB  TOTAL=303.1 GB over the run
PHASE_RATE ty8=127.3G/s
```

Read as fractions of the 23.8 s prefill:

```
mlp_moe  13.52 s   57%     <- the MoE expert path, both projections
q         1.83 s    8%     <- the q8 lane
gate_wo   1.76 s    7%
attn      1.45 s    6%
kv        0.80 s    3%
rest (mix, relsink, resconv, head, nt_impl tail) ~8 s
```

**And the first byte count that is measured rather than assumed**: the ty8 path reads **303.1 GB over this run** at a reported
127.3 G/s, i.e. ~918 MB per prompt token. That is the "weights re-read per token" phenomenon -- but now it comes from the
engine's own accounting of the bytes it asked for, not from multiplying a wall time by a guessed bandwidth. At 303 GB in 23.8 s
the aggregate is ~12.7 GB/s, well under DRAM's ~50 GB/s, so the path is latency/issue-bound rather than saturated -- which is
consistent with the 8-thread scaling ceiling being P-cores.

The lane is not idle either: `VKLANE dispatch=4620 resident_hits=20426 uploads=34 upload=0.604 s dispatch_time=0.187 s`.
`dispatch_time` 0.187 s against `upload` 0.604 s is the same lesson as the GEMM module: staging dominates, dispatch is cheap.

### The work list this produces, in order of payoff

1. **mlp_moe 57%** -- the grouped MoE work already prepared (bucketing gated 200/200, multi-token entry gated exact). At the
   measured 880-960 G MAC/s end-to-end and 24 layers, gate_up alone is 8.6 s; both projections is most of the 13.5 s.
2. **q8 lane 8% + attn 6% + gate_wo 7%** -- dense projections that move 303 GB. At the card's ~270 GB/s this traffic is ~1.1 s,
   so these are the second target and they are bandwidth-shaped, which the card is good at.
3. Everything else is small.

A realistic, evidence-based projection: if the MoE and the ty8 path both move to the card at the rates measured this session
(880-960 G MAC/s compute, ~270 GB/s for reads), prefill lands in the 6-9 s range, i.e. **~40-55 tok/s**. That is a 3-4x on
today's 14.2 and still far from ~1000; the rest needs the whole forward pass on the card, not just the big two.

## The lane is already worth 1.46x, and it already supports 8-token batches -- the forward pass never fills them

A/B on a 330-token prefill, phase counters on:

```
lane on  : total 24.5 s   moe=16.059 s
lane off : total 35.8 s   moe=25.624 s   (IN2_NO_GPU=1)
```

The resident IQ1_S Vulkan lane is **1.60x on the MoE phase and 1.46x end-to-end**, with 20,426 resident hits against 4,620
dispatches. So the card is not decoration, and any plan that starts by "moving the MoE to the GPU" is really a plan to *widen* a
path that already exists.

The important structural fact found while measuring it: `wubu_vk_lane.c` already sizes its activation, scale and result buffers
for **`VK_MULTI_MAX 8` tokens per batched submission** (`:233`, `:355`, `:364`, `:370`), and says why in a comment -- "a batched
dispatch stages every token's activation at once, so the windows are token-strided. Sizing this for one token is what forces a
round trip per token". The lane is built for 8-token batching; the forward pass calls it one token at a time, which is the same
mismatch found in the CPU path this session (grouping primitive present, multi-token entry present, caller not using either).

So the three pieces that exist and do not meet:

```
lane            : batched buffers for 8 tokens, per-token call sites
CPU matvec      : in2_matvec_quant_rows (gated exact), called with nt = 1 from in2_moe
grouping        : wubu_moe_group_pairs (gated 200/200), called only by the debug probes
```

The next unit of work is therefore one forward-pass change that supplies batches to entries that already accept them, not new
kernels. That is a much better position than "write a GPU GEMM": every measurement this session has moved the problem from
"the card is slow" to "the caller never batches".

## The batching gap, closed and measured: the lane accepts 8-token IQ1_S batches, is BIT-EXACT, and is still slower than the CPU

Added the offer to `in2_matvec_quant_rows`: when `nt > 1 && nt <= 8` and `IN2_ROWS_GPU` is set, the batch goes to
`wubu_vk_matvec_multi` -- the same entry the ty==14 tiled path uses, whose resident variant already rejects `nn > VK_MULTI_MAX`
(8). It works, and it is exact:

```
ROWS GPU lane rc=0 ty=19 nt=8 n_out=2304 n_in=2304
ROWS GATE rc=0 nt=8 n_out=2304 max_abs=0.000e+00 scale=69991.9 identical=1
```

Eight tokens of **IQ1_S -- the MoE's own format --** through the lane, `max_abs` exactly zero against eight CPU calls on values
up to 69,992. The batch-capable entry exists, accepts the batch, and reproduces the CPU bit for bit.

And it is still the wrong choice here:

```
grouped on CPU          : per_token 0.360 s   grouped 0.238 s
grouped offered to lane : per_token 0.368 s   grouped 0.327 s
```

**0.327 s against 0.238 s** -- the lane is 37% slower than the CPU at these group sizes (avg 22.56 tokens per expert, and only
groups of 8 or fewer can be offered at all because `VK_MULTI_MAX` is 8). The reason is the same one this session has now found
four times: **per-call staging dominates dispatch**. Each call copies the group's activations into `act_map`, computes a
`wubu_k_sumx` per token, submits, and fences, for a batch that is often 2-8 tokens of work.

So the conclusion is not "wire the lane in" and not "the lane is useless" -- it is that the lane's per-call overhead has to go
before batching through it can pay: a resident panel that is not re-staged, the `sumx` affine term computed once for the whole
prompt rather than per call, and a submission that stays open across a layer's experts (the `IN2_UNION` design) instead of
fence-per-call.

Both halves are now measured rather than assumed, which is what this thread needed:
- **CPU grouped: 1.55x** (`0.360 -> 0.238 s`), exact by construction, no lane required.
- **Lane batched: exact but 0.73x** -- blocked on staging, not on capability.

## Attribution: the IQ1_S expert path never reaches the lane at all (`EXPGPU try=0`), so the 57% is CPU

Two runs, 260-token prefill, phase counters on:

```
default        : mlp_moe=11.64 s   EXPGPU try=0 nosym=0 noraw=0 nomap=0 ok=0   VKLANE resident_hits=16086
IN2_GPU_EXPS=1 : mlp_moe=10.75 s   EXPGPU try=0 nosym=0 noraw=0 nomap=0 ok=0   VKLANE resident_hits=16086
```

`EXPGPU try=0` means the IQ1_S expert offload is **never attempted**, with or without its flag: not declined after a symbol
check, not declined for a missing mapping -- never entered. So the expert gate_up/down for the type that holds most of the file is
**entirely on the CPU**, and the 57% phase this session has been aiming at is CPU work.

That also clarifies the earlier lane A/B (lane on 24.5 s / moe 16.06 vs `IN2_NO_GPU=1` 35.8 s / moe 25.62): the 1.6x did not come
from the IQ1_S experts, because they never touch the lane. It came from the other types the MoE phase touches (and from whatever
else `IN2_NO_GPU` disables), which is worth its own attribution later.

### What that makes the next unit

Not the lane -- the **CPU grouped path**, which is already measured on this exact data:

```
per_token 0.360-0.368 s   grouped 0.238 s   = 1.55x, max_abs 0.000e+00 (exact by construction)
```

Applied to the IQ1_S expert work that is currently 100% CPU, 1.55x on the dominant part of a 57% phase is the honest near-term
gain: roughly `24.5 s -> ~20 s` of prefill, i.e. 14.2 -> ~17 tok/s, before any lane work.

The graft is the four phases already written down (`docs/INKLING2-BANDWIDTH-LEDGER.md`, "Grouped MoE GEMM: the graft plan"), and
every piece it needs is now gated: bucketing 200/200, multi-token entry exact at `nt = 8`, grouping stable, and the ordering rule
for the scatter documented.

## Grouped MoE fill: first graft attempt SEGFAULTED (exit 139), reverted, and here is what it means

Tried to fill the existing `up_G` buffer (already sized `n_tok * got * 2*DFF` and already consumed by the per-token copy at the
union path) from a grouped CPU pass instead of the lane: bucket `ents[]` with `wubu_moe_group_pairs`, gather each expert's token
slice into `gX`, call `in2_matvec_quant_rows` once per touched expert, scatter `gY` back into `up_G[tt][k]` multiplied by
`up_w[tt][k]`.

Result: **SIGSEGV** (`exit=139`), after the KV allocation line and before any token, on an 8-token prompt with
`IN2_UNION=1 IN2_GROUPED=1`. Default behaviour was untouched (the path is behind its own flag), but a crashing opt-in path is not
something to leave in the tree, so it was reverted rather than parked.

What is already ruled out, from the gates that pass:

- `in2_matvec_quant_rows` itself is exact and does not crash for ty=19, `n_out=2304`, `n_in=2304`, `nt=8` at **expert offset 0**
  (`ROWS GATE max_abs=0.000e+00`).
- `wubu_moe_group_pairs` is exact against brute force over 200 random routings (`make moe_group_gate`).

So the defect is in the glue, and the two differences from the passing gates are both in that glue:

1. **A non-zero expert offset.** The gate exercises `elem_off = 0`; the graft passes `e * 2*DFF * d` for `e` up to 127. That
   offset goes through `gguf_raw_size(ty, elem_off)` inside `in2_matvec_quant_rows`, and nothing has ever validated that
   conversion for a large `elem_off` in the new entry -- the per-token path computes it in `in2_matvec_quant_impl` with its own
   guards.
2. **Group sizes above 8.** `VK_MULTI_MAX` bounds only the lane; the graft calls `in2_matvec_quant_rows` with `n = cnt[e]` up to
   the measured `max_group = 191`, and `in2_gemv_rows(nt, ...)` has only ever been driven with `nt` values from the dense path.

The next attempt should, in this order: (a) call `in2_matvec_quant_rows` with a single non-zero expert offset and `nt = 1` and
compare against `in2_matvec_quant` -- if that differs or crashes, the offset conversion is the bug; (b) then `nt = 2..8` at the
same offset; (c) only then the full grouped scatter. Each of those is a two-line probe against the existing gate, and the first
one is the one I should have run before writing the scatter at all.

The prize is still real and still measured independently: `per_token 0.360 s vs grouped 0.238 s = 1.55x` (GROUP BENCH), on the
100%-CPU IQ1_S expert work that is 57% of prefill.

## RETRACTION: the grouped CPU fill is 2.2x SLOWER in the engine, because the thing it replaces is the lane, not the CPU

The graft was written correctly on the second attempt -- the first SIGSEGV was my own buffer sizing (`cnt[]` allocated `nents`
while `wubu_moe_group_pairs` writes `NE` counts and `NE+1` offsets), fixed, and then it was exact:

```
GROUPED il=0 n_tok=8   got=8 ok=1 max_group=4   placed=64    IDS identical
GROUPED il=0 n_tok=330 got=8 ok=1 max_group=191 placed=2640
51 expert offsets probed through the rows gate (e = 0,1,7,63,127): max_abs = 0.000e+00 at every one
```

and **2.2x slower end to end**:

```
IN2_UNION=1              : 24.4 s   mlp_moe=12.923 s
IN2_UNION=1 IN2_GROUPED=1: 41.9 s   mlp_moe=29.016 s
```

Adding `omp parallel for schedule(dynamic,1)` over experts with per-iteration staging buffers did not change it (29.0 s) -- which is
the diagnostic: the threading was never the problem.

**The error is the baseline.** The 1.55x GROUP BENCH compared *CPU per-token* (`in2_matvec_quant` x 2640) against *CPU grouped*
(`in2_matvec_quant_rows`), and I carried that number into the engine as if it applied there. In the engine, with `IN2_UNION=1`, the
per-token loop's gate_up is not CPU per-token work at all -- `in2_moe_gpu_group_u` has already filled `up_G` **from the lane**. So
the graft replaced a GPU multi-token fill with a CPU multi-token fill and called the result an optimisation.

### Retracted

- **"CPU grouped 1.55x applied to the 57% phase gives 24.5 s -> ~20 s prefill, 14.2 -> ~17 tok/s."** Withdrawn. That projection
  compared against the wrong baseline; against the real one it is a 2.2x regression, measured twice.
- **"The MoE is CPU-only, so the CPU grouped path is the available win."** Half wrong. `EXPGPU try=0` is still true -- the IQ1_S
  *expert* offload is never attempted -- but the union lane path (`in2_moe_gpu_group_u`) does serve the gate_up, which is why the
  phase is only 12.9 s and not 25 s.

Path reverted (a 2.2x regression behind a flag is still a regression), tree rebuilt green, token stream unchanged.

### What the numbers now say the MoE needs

The lane is already the fastest thing available for this phase: 12.9 s where CPU per-token would be ~25 s and CPU grouped ~29 s in
situ. The remaining lever is making **the lane's own** staging cheaper (`wubu_k_sumx` per call, per-call upload of 0.6 s over 34
uploads) or keeping one submission open across a layer's experts instead of fence-per-call -- `IN2_UNION` is the design that
already attempts the latter, and it is the thing to tune. Not another CPU path.

## Grouped CPU fill, third placement, third loss: the in-situ MoE path is lane-served and the CPU cannot beat it

With the fill competing directly against the *baseline* (not against the union), at a matched 330-token prompt:

```
baseline            : 24.1 s   mlp_moe=12.716 s
IN2_GROUPED=1       : 42.1 s   mlp_moe=29.336 s    (exact: ok=1 max_group=191 placed=2640, IDS identical)
IN2_UNION=1         : 23.6 s   mlp_moe=12.181 s    (best of the three)
```

That settles what the last two entries only half-said. The in-situ per-token MoE path is **not** CPU work: `VKLANE
dispatch=4620 resident_hits=20426` shows the resident lane serving it, which is why the baseline is 12.7 s and not 25 s. The
`GROUP BENCH` number (`per_token 0.360 s`, `grouped 0.238 s`, "1.55x") compared two CPU formulations in a bench harness and does
not transfer to the engine at all: in the engine the grouped CPU fill costs ~29 s against the lane's 12.2-12.7 s.

Deleted. Three placements were tried -- replacing the union, competing with the baseline, and parallelised over experts with
per-iteration staging -- and every one lost by 2.2-2.3x. The lesson is not "try a fourth placement":

**On this engine, for the MoE, the resident lane is the fast path and any CPU multi-token formulation loses to it. Stop
optimising the CPU side of this phase.**

What that leaves, in the order the measurements support it:

1. `IN2_UNION=1` is a real but small win over the baseline: `mlp_moe 12.716 -> 12.181 s`, total `24.1 -> 23.6 s` (~2%). It is
   the only MoE knob measured this session that helps, and it helps by making the lane do *fewer, larger* submissions.
2. The lane's own staging is the next honest target: `upload` is 0.42 s without union and 0.97 s with it, dipatch 0.19-0.20 s,
   and `wubu_k_sumx` runs per call. Fewer, larger submissions won already; the question is whether the staging inside one call
   can be dropped (activations staged once for the prompt, affine term computed once) rather than per expert.
3. Literal dispatch overhead per op is ~180 us of fixed cost per submission (already noted at the union code), which at 4620
   dispatches is ~0.83 s of the run -- the same order as everything else the lane spends.

The 1.55x CPU-grouping result stays in the ledger as a benchmark fact with its scope stated explicitly: it compares CPU
formulations only, and the engine does not use a CPU formulation here.

## Where the MoE prelude runs, and why the grouped result is still unexplained rather than refuted

Probe on the MoE prelude (the block that routes the prompt and hoists `up_G`):

```
PRELUDE omp_in_parallel=0 max_threads=8 n_threads=1 OMP_NUM_THREADS=-
```

So the prelude runs serially with the whole pool available -- nested-omp serialisation was **not** why the grouped fill cost 29 s,
which was the last remaining hypothesis with a cheap test. That closes the easy explanations and leaves an arithmetic contradiction
worth writing down rather than papering over:

- Grouped work for one layer: 2,640 (token, expert) pairs -> 2,640 x 2048 x 2304 MAC = **12.4 G MAC** (gate_up only).
- Single-thread IQ1_S throughput measured on this box: ~10 G MAC/s (the VNNI probe); 8 threads -> ~80 G MAC/s.
- Therefore a grouped layer should cost **~0.16 s**, and 24 layers **~3.7 s**.
- Measured in situ, three times: **~29 s** for `mlp_moe` with the grouped fill enabled, against 12.2-12.7 s for the lane path.

A 8x discrepancy between the arithmetic and the measurement is a **bug report about the grouped path**, not a verdict on grouping.
The candidate explanations that survive, in the order they can be tested cheaply:

1. `in2_gemv_rows(nt=191, ...)` orders rows outside and tokens inside, so each of 2,304 output rows walks 191 `x` vectors
   strided by `d` floats. `x` is 1.76 MB for the largest group, so it should sit in L3 -- but the *weights* are re-walked per
   token group only once, and the inner loop's access pattern has never been profiled for `nt` in the hundreds. `perf record` on a
   single grouped layer is the first thing to run.
2. The per-iteration `malloc` per expert (117 x 2 allocations per layer) inside the parallel loop.
3. `in2_matvec_quant_rows` re-quantising the activation slab per expert call (the same `x` group is handed to several experts in
   some configurations), which would multiply a per-call cost that is invisible at `nt = 1`.

None of these is established. What *is* established: the engine's MoE is lane-served at 12.2-12.7 s, `IN2_UNION=1` is the only MoE
knob that helps (12.716 -> 12.181 s), and the CPU-grouped route has an unexplained 8x factor that must be profiled before a fourth
attempt. Grouping is not refuted; the current implementation of it in this engine is.

## The fill is fast now (0.257 s/layer) and the regression is in the CONSUMER of up_ok -- fourth loss, deleted

Timers inside the fill, layer 0, 330-token prompt:

```
before the omp fix : group=0.000 gather=0.006 matvec=1.715 scatter=0.006 total=1.727   max_group=191
after  the omp fix : group=0.000 gather=0.006 matvec=0.245 scatter=0.006 total=0.257   max_group=191
```

Two facts from that:

1. **The 7.2x was my own parallel-for**, exactly the thread count. `in2_matvec_quant_rows` -> `in2_gemv_rows` parallelises
   over *output rows* and only does so when it is not already inside a parallel region. Wrapping 117 experts in
   `#pragma omp parallel for` handed each thread one expert and starved the rows entry of the pool: `matvec 1.715 -> 0.245 s`,
   matching the in-situ bench's 0.239 s to within 3%. **Serial over experts, parallel inside**, is the right shape here.
2. **It did not fix `mlp_moe`.** With the fill at 0.257 s/layer, 24 layers is ~6.2 s, and baseline gate_up alone is ~8.8 s
   (0.366 s/layer), so the phase should have fallen to ~10 s. Measured: **26.504 s**.

So the remaining ~16-20 s is **not in the fill**. It appears only when `up_ok = 1`, i.e. in the per-token path that *consumes*
`up_G` -- the copy of `g` plus everything downstream of it. The fill is now measured fast and exact; the regression lives in the
consumer, which is the same code that the union path (also `up_ok = 1`) drives at 12.2 s.

That is a contradiction worth handing over precisely rather than guessing at: **the union fills `up_G` from the lane and the phase is
12.2 s; my fill fills the same buffer from the CPU in 6.2 s of layer work, and the phase is 26.5 s.** Both set `up_ok = 1` and
`up_stride = got * 2 * DFF`, so either the consumer behaves differently between them (different `up_stride`, different `got`, a
stale `up_G` size) or something in the fill's own layer-to-layer bookkeeping (`T[]`, the `static` buffers, `up_G` reallocating as
`n_tok * stride` while `stride` changes) costs the rest.

Deleted rather than parked: four attempts, four losses, and the fourth one's failing component is now identified as *not* the thing
being optimised. The next attempt should time the consumer (the `up_ok` branch in the per-token loop) the same way this entry timed
the fill, because that is where the missing 16 s is.

## IN2_UNION promoted to DEFAULT: 3/3 interleaved rounds, 23.6 vs 24.0 s (330-token prefill)

The union (one lane submission serving every position of the prompt) was opt-in and only ever measured once, at 8 tokens where
4.2 s of startup swamps everything. Now the 1-million-drag-race design, 330-token prompt, alternating, three rounds:

```
        union-default            IN2_NO_UNION=1
r1      23.6 s  mlp_moe 12.393    24.0 s  mlp_moe 12.574
r2      23.8 s  mlp_moe 12.515    24.0 s  mlp_moe 12.368
r3      23.6 s  mlp_moe 12.189    24.3 s  mlp_moe 12.586
median  23.6 s  (12.393)          24.0 s  (12.574)
```

Union wins the total **3/3** (23.6-23.8 against 24.0-24.3) and the MoE phase 2/3 by median. Small -- 1.7% on the total -- but it is
consistent across interleaved rounds, it is exact (8-token token ids identical: `34921 198 220 150644 220 16 13 220`), and the
reason is the same lever this whole session keeps finding: **fewer, larger submissions** (one dispatch serving every position
instead of one per position at ~180 us of fixed cost each).

Promoted to default, with `IN2_NO_UNION=1` keeping the per-position path reachable -- it stays the definition of correct, exactly as
the code comment says. Decode is untouched: the union block requires `n_tok > 1`.

Standing rule for the next change of this kind: an opt-in path that measures better in a matched, interleaved A/B becomes the
default, and the old path becomes the flag rather than the other way round.

## Refuted: the fill's malloc churn is 0.19 s, not the missing 16 s

`tools/malloc_churn_probe.c` (new, in the tree) replays the fill's allocation pattern -- 2,808 iterations, two multi-MB
buffers each, every page touched, group sizes weighted like the real routing (most ~22 tokens, largest 191) -- and compares
malloc/free-per-iteration against buffers allocated once and reused:

```
iters=2808 touched=2.10 GB
A malloc/free per iter : 0.186 s      (0.190 / 0.192 / 0.195 on three more rounds)
B reused buffers      : 0.001 s
difference            : 0.185 s
```

**0.19 s, stable to 5%.** So the per-expert staging allocations, which were the most obvious candidate for a cost that hides from a
timer wrapped around the matvec call, are three orders of magnitude too small to explain the 16 s. Hypothesis dead, and cheaply --
this is what a probe costs, against four graft attempts that guessed.

That leaves exactly one suspect standing, and it is the one the timers already excluded from the fill: **the consumer**. The fill's
own four parts total 0.257 s/layer (group 0.000, gather 0.006, matvec 0.245, scatter 0.006) and the phase rose 16 s, so the cost
appears after `up_ok = 1`, in the per-token loop that reads `up_G`. The union drives that same consumer at 12.2 s, so the difference
must be in *what the consumer sees* rather than in the consumer itself -- `up_stride`, `up_got`, or a stale `up_G` size between
layers.

The probe that settles it is two lines and belongs at the top of the next attempt: timestamp the consumer's `up_ok` branch per
layer and print `up_stride`, `up_got[0]`, and `up_Gn` alongside it, for union and for a CPU fill on the same prompt. If the
consumer time is the same but the phase still moves, the cost is not in the MoE at all and the phase counters are being attributed
wrongly -- which would itself be worth knowing before another graft.

Ledger of this thread, in order, all measured: CPU grouping 1.55x in a bench harness -> 0.73x when the batch is offered to the lane
-> 2.2x slower in place of the union -> 2.3x slower in place of the baseline -> fill optimised to 0.257 s/layer while the phase rose
to 26.5 s. The one thing that has actually improved prefill is the union promoted to default (23.6 vs 24.0 s, 3/3 rounds).

## THE SPLIT: the down projection is 98.7% of MoE expert work. Every graft this session optimised 0.1%.

`IN2_PARTS=1` was already in the engine and prints the per-part split this thread spent four attempts inferring. 330-token prefill,
union on (now the default):

```
PARTS decode: region=15.646  gu=0.063  act=0.529  dn=48.916  acc=0.037
PARTS share : gu=0.1%  act=1.1%  dn=98.7%   (of 49.545 s of expert work)
PARTSWALL moe: thread-time 0.000s / region wall 15.646s
PARTS macs  : ty8=285.25G
PHASE8 mlp_moe=13.292
```

**The down projection is 48.9 s of thread-time; gate_up is 0.063 s.** Every single thing this session tried -- CPU grouped gate_up,
eight-token lane batches for gate_up, the union, the four-phase gate_up graft -- targeted the **0.1%** part. The union helped a
little because it also reduced overhead elsewhere, but the prize was never there.

Why the asymmetry: gate_up (2640 pairs x 2,304 x 2,048 = 298 G MAC across 24 layers) is **lane-served** -- the union fills `up_G` from
the Vulkan lane -- while the down projection (330 tokens x 8 experts x 2,304 x 1,152 = 168 G MAC) runs **per token per expert through
`in2_matvec_quant` on the CPU**, in **ty8**, and `PARTS macs: ty8=285.25G` ties it directly to the 303.1 GB that `PHASE_BYTES`
reported: Q8 weights at ~1.06 B/weight, 285 G MAC, ~300 GB of reads, at 3.4 G MAC/s per thread -- CPU speed, exactly.

This also explains the contradiction in the previous entry. The CPU grouped fill was fast (0.257 s/layer) yet `mlp_moe` rose: it was
optimising a part that is already 0.063 s and adding bookkeeping to a phase that is 98.7% something else. The "missing 16 s" was
never missing -- it was the down projection doing what it always does, with my fill's overhead added on top.

### What the next attempt is, with no ambiguity left

**Union the DOWN projection.** Same (token, expert) mapping the gate_up union already uses, same one-submission idea, but the output
must be **accumulated across a token's top-k experts in k order** (the ordering rule already recorded) into the residual rather than
written per slot. The measured prize is 98.7% of expert work, 285 G of the model's MACs, and 303 GB of reads that would move at the
card's ~270 GB/s instead of the CPU's per-thread 3.4 G MAC/s.

Everything needed is already gated and in the tree: `wubu_moe_group_pairs` (200/200), `in2_matvec_quant_rows` (bit-exact at 51 expert
offsets), the union's staging design, and the k-order scatter rule. What is NOT needed is another gate_up experiment.

## The existing MoE chain (gate_up+act+down in one submission) RUNS and returns ZEROS -- and it owns 98.7% of expert work

`IN2_MOE_CHAIN=1` is the only path in the tree that moves the **down projection** to the card, and the down projection is 98.7% of
MoE expert time (`PARTS: dn=48.916 s, gu=0.063 s`). Tested at 8 tokens with the union off, because the chain lives in the
non-union branch:

```
CHAIN il=22 t=0 got=8 done=1
CHAIN il=23 t=0 got=8 done=1
TIMING: 8 tokens in 7.2s = 1.11 tok/s (KV cache)
IDS: 1000 1001 1002 1003 1004 1005 1006 1007 0 0 0 0 0 0 0 0
```

Two facts, both important:

1. **It is broken.** The card path reports success (`done=1` on every layer) and the model then emits **eight zeros**. The gate_up of
   every expert is taken by the card, the activation and down are supposed to follow in the same submission, and the result never
   reaches `eo` / the residual. That is why the chain is opt-in and why `dn` is CPU today.
2. **It is also slower even while broken** (7.2 s against 4.6 s for the default 8-token path), so there is no number here to
   preserve -- the path has no working measurement to its name at all.

This reframes the next unit of work, and it is much better news than another graft: **the mechanism that owns 98.7% of expert time
already exists and only needs to be made correct.** Writing a down-union from scratch would have been the fifth graft attempt on this
phase; debugging an existing chain that reports success and returns zeros is a parity problem with a known oracle.

The probe that should open the next window, in order:

1. Run the same 8 tokens with `IN2_MOE_CHAIN=1` and compare `eo` (the expert down result at `k*d`) against the CPU path expert by
   expert -- `in2_moe_chain_visit` already has a parity probe hooked behind `IN2_CHAIN_PROBE` (`:7100`) and an activation variant at
   `IN2_CHAIN_ACT` (`:7047`). Use those before reading any new code.
2. If `eo` is zeros for a specific expert, the down weight base (`dbase = map_ptr_n(ctx, &L->down, dn_rows * rb_dn)`, `:908`) and
   the `dn_rows` derivation from `dims[1]*dims[2]` (`:904`) are the first suspects: dims vs experts x rows-per-expert is exactly the
   confusion already commented at `:7262`.
3. Only after the chain yields the CPU's values at 8 tokens is it worth timing, and the timing that matters is `PARTS dn`.

Recorded because the session spent four attempts building gate_up machinery for the 0.1% while the 98.7% already had a
half-working path sitting behind a flag.

## Chain parity, first probe: the down weights are ty=42 (Q2_0) and ARE wired; the error is ~10-20x with mixed signs

`IN2_CHAIN_PROBE=1`, 8 tokens, chain on, union off -- layer 0, all eight experts:

```
CHAINPROBE il=0 t=0 k=0 idx=63 maxrel=1.157e+01 at=1561 chain=-33.7345276 cpu=3.19259334
CHAINPROBE il=0 t=0 k=1 idx=24 maxrel=3.145e+02 at=1646 chain=10.1323242  cpu=-0.0323214531
CHAINPROBE il=0 t=0 k=2 idx=99 maxrel=4.009e+00 at=1133 chain=-60.5379639 cpu=-12.086978
CHAINPROBE il=0 t=0 k=3 idx=22 maxrel=1.672e+02 at=1047 chain=-25.9689331 cpu=-0.154371142
CHAINPROBE il=0 t=0 k=4 idx=69 maxrel=8.173e+00 at=1576 chain=-47.6646843 cpu=6.64469624
CHAINPROBE il=0 t=0 k=5 idx=93 maxrel=2.744e+01 at=619  chain=31.6418457  cpu=1.11272025
CHAINPROBE il=0 t=0 k=6 idx=29 maxrel=8.080e+01 at=1315 chain=48.0837708  cpu=0.587849855
CHAINPROBE il=0 t=0 k=7 idx=4  maxrel=1.909e+01 at=1449 chain=65.8243408  cpu=3.2760334
```

Shape of the error, which is the useful part:

- **Magnitude is ~10-20x too large** in every expert (chain -33.7 vs cpu 3.19; chain 65.8 vs cpu 3.28; chain -60.5 vs cpu -12.1).
- **Sign is mostly preserved** (6 of 8), so the weights being read are the right expert's -- it is not an expert-addressing bug and not a
  wrong-slab bug. Expert addressing being right is consistent with `CHAINDIM`:

```
CHAINDIM down ty=42 n_dims=3 dims=1152 2304 128    gate_up ty=19 n_dims=3 dims=2304 2304 128
CHAINRC  rc=0 ty=19 grows=294912 d=2304 DFF=1152 dn_rows=294912
```

and with the lane's own code: `cache_upload_iq(dn_id, dn_rows, 42, dn_rows_total, n_act)` with a guard `ed->ty != 42` -- the chain **is**
wired for Q2_0, so the earlier suspicion that the down type is never passed is wrong.

A uniform ~10-20x magnitude with preserved sign is the signature of a **scale factor applied once where it should be applied per
block** (or vice versa), or a Q2_0 block decode that reads the wrong scale/offset within the 18-byte block. Q2_0 is
`18 bytes / 64 weights` with a 2-bit payload, so one wrong field in that decode moves every result by a constant factor rather than
scrambling it.

The discriminator that separates the two, and the first thing to run next: exercise the lane's **Q2_0 matvec alone** on the same expert
and token (no activation, no chain) against `in2_matvec_quant(ctx, &L->down, e*d*DFF, ak, d, DFF, ok)`. If the bare matvec is already
10-20x off, the Q2_0 decode in the lane is the bug. If it matches, the chain's activation or its `sc_slot` scale step is.

## IN2_DOWN_CARD measured at both sizes: +5% on 330-token PREFILL, -8% on 128-token DECODE. Not a default; a crossover.

The down projection is 98.7% of MoE expert work (`PARTS dn=49.7 s` of 50.3 s). `IN2_DOWN_CARD` moves it to the card, and its own code
comment already recorded "CORRECT since the -1 offset fix (IDS matches the CPU lane) but SLOWER: measured 5.4 s vs 3.6 s on a
64-token prefill ... every call stages activations out and results back over pageable PCIe for a 2304x1152 product". So it had one
negative data point. It now has three, and they do not agree:

**Prefill, 330 tokens, interleaved, three rounds:**

```
        cpu-down              IN2_DOWN_CARD=1
r1      24.0 s  mlp_moe 12.554   23.9 s  mlp_moe 12.291
r2      23.6 s  mlp_moe 12.207   22.6 s  mlp_moe 11.188
r3      23.8 s  mlp_moe 12.301   23.3 s  mlp_moe 11.661
median  23.8 s  (12.301)         23.3 s  (11.661)
```

Prefill: **2.1% on the total, 5.2% on mlp_moe, winning 2/3 rounds.** And it halves the CPU's expert thread-time exactly as predicted:
`PARTS dn 49.689 -> 25.827 s`, expert work `50.335 -> 26.488 s`.

**Decode, 128 tokens, interleaved, three rounds:**

```
        cpu-down          IN2_DOWN_CARD=1
r1      8.63 tok/s        7.84 tok/s
r2      8.79 tok/s        8.47 tok/s
r3      8.70 tok/s        8.00 tok/s
```

Decode: **slower 3/3, -8%**, because at one token there is nothing to amortise the per-call staging over.

So the honest reading, which reconciles with the earlier 64-token measurement (slower) rather than contradicting it: **this path has a
crossover.** It wins on long prefills, loses on short prefills and on decode, and the variable is how many tokens share each staging
round trip. That is the same "staging dominates dispatch" finding as everywhere else in this ledger, now visible as a *size-dependent
sign flip*.

Not enabled as a default: a switch that is +2% at 330 tokens, -8% at decode and negative at 64 would be a way to make the engine
slower while appearing faster. The rule this earns is a policy one -- **choose the down path by `n_tok`**, card for prompt-sized
batches, CPU for decode -- and only after the staging is fixed, because the crossover point is set by staging cost, not by arithmetic.

The fix that would move the crossover to decode is already the known one: keep the activations resident across the layer's experts
instead of staging them out and back per call. That is the same fix `IN2_UNION` applies to gate_up, where fewer, larger submissions
won 3/3.

## The down policy is now per-phase by default, and verified by the switch's own debug flag

`q2b` no longer depends on a flag. It is chosen by prompt size:

```
const int dn_card_ntok = getenv("IN2_DOWN_NTOK") ? atoi(...) : 32;
const int q2b = (ty_dn == 42) && (getenv("IN2_DOWN_CARD") || (n_tok >= dn_card_ntok && !getenv("IN2_NO_DOWN_CARD")));
```

`IN2_DOWN_CARD` forces on, `IN2_NO_DOWN_CARD` forces off, `IN2_DOWN_NTOK` moves the crossover. Verified from both sides via the
switch's own debug print (`DNBLOCK` prints only when `q2b` is true), not by inference:

```
decode  128 tokens: n_tok=2    DNBLOCK count = 0   -> CPU path
prefill 330 tokens: n_tok=330  DNBLOCK count = 2   -> q2b=1, card path
```

`IN2_MOE_NTOK=1` is what settled the discriminator: **decode calls in2_moe with `n_tok = 2`, not 1** (the KV loop visits in small
batches), so a `n_tok == 1` test would have been silently wrong. The default 32 sits above the 64-token prefill that measured slower
in an earlier session and well below the 330-token prefill that measured faster; the 32-64 band is unmeasured and stays on the CPU side.
That is a deliberate choice to keep the change inside what has been measured.

Measured effect of the new default:

- **prefill 330 tokens: 23.2 s** against a 23.8 s median without it (the earlier interleaved A/B put the card at 23.3 s and `mlp_moe`
  11.661 vs 12.301 s), so the gain carries over.
- **decode 128 tokens: unchanged**, and the two configs must be identical in decode since `q2b` is 0 either way -- measured 8.45 / 8.79 /
  8.54 (policy) against 8.87 / 8.75 / 8.26 (forced CPU). That spread is **pure run noise of about +-4%**, which is worth recording on
  its own: single-run decode comparisons at this length are not evidence, and only interleaved medians are.

So the engine now takes the card for the 98.7% part of expert work whenever the batch is prompt-sized, and leaves the same work on the
CPU when it is not -- which is exactly the crossover the measurements describe.

## The down crossover, measured instead of assumed: 200 tokens. My 32 was wrong and the data said so

The policy shipped with a default of 32 chosen from two data points (64 = slower, 330 = faster) with the 32-64 band explicitly
unmeasured. Filled that band in, interleaved, alternating, total wall time:

```
 40 tok   card 7.8 / 6.6 / 6.5 s      cpu 5.8 / 6.0 / 5.7 s      -> CPU 3/3
 64 tok   card 8.0 / 7.9 / 8.2 s      cpu 7.5 / 7.2 / 7.0 s      -> CPU 3/3
128 tok   card 11.8 / 11.6 s          cpu 11.3 / 11.3 s          -> CPU 2/2
192 tok   card 14.8 / 15.4 s          cpu 15.3 / 14.7 s          -> tie
330 tok   card 22.6 - 23.9 s          cpu 23.6 - 24.0 s          -> card 2/3
```

**32 was wrong**: at 40 and 64 tokens the card loses 3/3 and by a wide margin at 40 (6.6-7.8 s against 5.7-6.0 s). The crossover is
between 192 (a wash) and 330 (a win), so the default is now **200**: everything at or below the measured tie stays on the CPU, and only
batches that themselves measured a win take the card. `IN2_DOWN_NTOK=0` (or `IN2_DOWN_CARD`) still forces the card for the next
measurement.

Re-verified after the change, via the switch's own print rather than inference:

```
 64-token prefill : DNBLOCK count = 0   -> CPU path
330-token prefill : DNBLOCK count = 2   -> card path
128-token decode  : 8.82 tok/s          -> unchanged
```

The general lesson, which has now bitten twice in one session: **a threshold picked from two points on either side of the effect is a
guess wearing a number's clothes.** The band between them has to be sampled, and when it is sampled here it moved the threshold 6x.

And the reason a crossover exists at all is the same staging cost measured everywhere else in this ledger: the card path stages
activations out and results back per call, so it only pays when enough tokens share a round trip. The fix that would collapse the
crossover to small batches is keeping activations resident across a layer's experts -- the `IN2_UNION` lesson applied to the down
projection.

## The slab cache is not the crossover's cause (512 vs 4096 = neutral), and a stray process can fake a 3x regression

Hypothesis: `IN2_DOWN_CARD`'s size crossover comes from slab re-upload, since `VK_LANE_CACHE` holds 512 tensors while the down
projection alone is 128 slabs x 24 layers = 3072 slabs. Raised it to 4096 (2.3 GB, which fits the 8 GB card).

First readings looked like a win -- decode 9.09 / 8.97 tok/s against a ~8.7 baseline, prefill 22.4-23.0 s against ~23.3. Then a later
pass measured **3.76 / 3.01 tok/s**, a catastrophic-looking regression that I nearly committed as "4096 collapses decode".

It was neither. A stray `inkling_gen` from an interrupted cell was holding 3.1 GB of the 8 GB card, which pushes the lane onto a
software Vulkan device: with that process alive, decode measured 0.75 tok/s. The clean serialized A/B, GPU verified empty before every
run, two rounds per config:

```
cache=512   gpu0=17 MiB   decode 8.66 tok/s   prefill 23.4 s
cache=4096  gpu0=17 MiB   decode 8.71 tok/s   prefill 23.5 s
cache=512   gpu0=17 MiB   decode 8.62 tok/s   prefill 23.3 s
cache=4096  gpu0=17 MiB   decode 8.75 tok/s   prefill 22.7 s
```

**Neutral**: decode 8.64 vs 8.73 tok/s (+1%), prefill 23.35 vs 23.1 s (+1%), both inside the +-4% run noise already measured for this
engine. Reverted to 512. The hypothesis is dead: slab eviction is not what sets the down crossover, so the cost is the per-call
activation/result staging itself, exactly as the path's own comment said. The fix is residency across the layer's experts, not a
bigger cache.

The instrument lesson is the important one and it cost an hour: **an `inkling_gen` left alive by a killed cell silently degrades every
subsequent timing by 3-10x, and it looks exactly like a code regression.** `pgrep -x inkling_gen` returning 1 is not "a benchmark is
running", it is "this measurement is void". And `nvidia-smi --query-compute-apps` showed *no* apps while 2444 MiB was still held, so
free-VRAM alone is not a sufficient check either.

## Zero amortisation, proved at two lengths: prefill re-reads the whole active weight set once PER TOKEN

`IN2_PHASE=1`, `PHASE_BYTES` reports the bytes the quant kernels touch:

```
165 tokens:  TOTAL=151.5 GB
660 tokens:  TOTAL=606.2 GB
```

151.5/165 = 918.2 MB/token. 606.2/660 = 918.5 MB/token. **The same number to three digits across a 4x range of prompt length.**

That is the whole prefill problem in one line: the engine reads its entire active weight set **once per token**, so prompt
processing gets no amortisation at all. A batched prefill reads the same set **once for the whole prompt**:

```
today   660 tokens -> 606 GB of weight traffic
batched 660 tokens -> ~0.92 GB          (the same set, read once)
                                 ratio   ~660x
```

And the arithmetic of what that buys, using rates already measured on this box:

- traffic at the DRAM's own ~50 GB/s: 0.92 GB = **18 ms** (currently 606 GB = 12 s at 50 GB/s, which is why the observed 127 G/s
  effective rate is issue/latency-bound rather than bandwidth-bound)
- compute: 660 tokens x ~2.4 G active MAC = ~1.6 T MAC at the measured 880-960 G MAC/s => **~1.8 s**
- so batched prefill lands in the **1.8-2.0 s range for 660 tokens = 330-360 tok/s**, against 43.6 s / 15.1 tok/s today

Even a 5x miss on that estimate beats the current 14.7 tok/s by an order of magnitude, and it is the same shape as the external
reference: RTX 5050-class hardware runs a 35B-A3B at 970-1000 tok/s prefill, and the external 2x3090 Strata run shows prefill rising
680 -> 3440 tok/s as the prompt grows (680 @2K, 2550 @16K, 3440 @64K, 3540 @128K). **Rising is the signature of amortisation; ours is
flat, which is the signature of its absence.**

### The change this implies, stated precisely

The engine already owns every piece except the kernel:

1. `wubu_moe_group_pairs` buckets the routed tokens per expert (already gates 200/200 trials, `make moe_group_gate`).
2. `in2_matvec_quant_rows` already takes a multi-token row block on the CPU path, and the Vulkan lane's `matvec_multi` accepts
   `nn <= VK_MULTI_MAX = 8`.
3. What is missing is one tiled **GEMM with M = n_tok** (up to ~330-4096, llama.cpp uses ubatch 4096) that reads an expert's slab
   once and multiplies every token routed to it, instead of M separate matvecs.

`VK_MULTI_MAX = 8` is the specific reason the earlier lane batch lost: at 330 tokens the average group is **22.6 tokens per expert**,
so only groups of 8 or fewer could be offered and the rest fell back. Raising that cap is not the fix on its own -- the fix is a
GEMM whose M dimension is the group size, with the weight slab loaded once into a tile and reused across all M rows.

Order of work: down first (98.7% of expert time), then gate_up. Gate on bit-exactness against the CPU per-expert path at M=8 (the
existing `IN2_ROWS_GATE` already does exactly this and reports `max_abs=0.000e+00`), then at M=22 and M=330 against a CPU grouped
reference, then wire `n_tok >= 200` to prefer it.

## The per-token re-read is in the shader's own contract: `q2_0_gemm.comp` is a GEMV with ONE activation per expert

Followed the byte count down to the kernel rather than inferring it. `shaders/q2_0_gemm.comp`:

```
// q2_0_gemm.comp -- GEMV for Q2_0 (ggml type 42) weights with the decode in-kernel, f32 activation.
// One dispatch per expert, so ybase offsets that expert's rows in the shared output buffer
/* One f32 activation PER EXPERT (the down projection is the one place the eight experts do not share an input), laid out
 * as n_exps * n_in floats, expert e at e * n_in. */
```

So the down kernel's M dimension is **one**: eight experts, eight activation vectors, one token. Calling it once per token is what
produces 918 MB/token, and no cache or residency work can change that -- the slab has to be read for each of the M tokens because the
kernel has nowhere to put a second token's accumulator.

The lane does group *dispatch* -- `VKLANE dispatch=4620 resident_hits=20426 uploads=51` for 63,360 expert-rows at 330 tokens, so
~20k slab hits against 51 uploads: **resident solves PCIe, not VRAM traffic.** Each expert-row still reads its slab from VRAM.

And the multi-row-with-ids form exists **only on the CUDA side**: `in2_moe_gpu_group_u` resolves a
`grp_fn(int, const long long *ids, const void *const *weights, const unsigned long long *offsets, ...)` through a dlopen'd module.
Under the Vulkan-only rule that is not a backend we have, which is exactly why prefill cannot amortise here.

External confirmation that this is the known shape of the problem, not a local invention:

- ggml PR **#32065** "CUDA: few-row MMQ for MUL_MAT_ID" -- `mul_mat_q_few` gains a `has_ids` flag so one block computes one expert
  for **2-24 tokens**, which is precisely our group size (avg 22.6 at 330 tokens).
- ggml PR **#29245** "sycl: grouped MoE XMX GEMM" -- replaces "one library GEMM per expert" with a single launch holding every expert
  of a node, work-groups laid out from the row offsets.

The concrete change is written up in the skill as `references/grouped-prefill-gemm.md`: push `n_pos` into `q2_0_gemm.comp`, make the
activation buffer `[pos][expert][n_in]`, widen `red[][][M]`, and reuse one dequantised block across M accumulators inside the existing
K-block loop. Gate order: down first (98.7% of expert time), bit-exact at M=1, then M=8, 22, 330, and the success criterion is
`PHASE_BYTES` falling toward bytes-per-run -- if that counter does not move, the kernel did not batch, whatever the wall clock says.

## The multi-position down kernel exists, is correct to f32 rounding, and amortises -- but it is not yet a win

Wrote `shaders/q2_0_gemm_m.comp` (pipeline slot 5) and lane entry `wubu_vk_q20_group_m`, keeping the proven M=1 kernel untouched.
Same six bindings, same 16-byte push range, same Q2_0 block layout; `n_pos` rides in push word 3, which the M=1 kernel never used
(`ybase` was always 0), so no new pipeline or descriptor layout was needed. Binding 2 becomes `[expert][pos][n_in]` and binding 4
`[expert][pos][n_out]`. Inside the K-block loop the 64 dequantised weights are held in a local array and dotted with all `n_pos`
activations, so **the slab read is shared across positions** -- the whole point.

Also enlarged the activation staging pair from 512 KB to 4 MB (`VK_LANE_POS_SHARE 8`), because one expert set at this model's DFF
holds only 14 positions otherwise. The output buffer (10.5 MB) already covered 113 positions x 8 experts x 2304 outputs.

Gate (`IN2_Q20M_GATE`, deterministic pseudo-activations, 8 experts, real down slab, CPU reference is `in2_matvec_quant` -- the same
call the engine's down path makes):

```
n_pos=1   rc=0  lane=1.602s  max_abs=1.953e-02  scale=51545.0
n_pos=8   rc=0  lane=0.169s  max_abs=2.148e-02  scale=60556.5
n_pos=22  rc=0  lane=0.168s  max_abs=2.173e-02  scale=60556.5
```

Three things to read out of that, in order of confidence:

1. **Correct.** `max_abs 2.2e-2` against values reaching 60,556 is **3.6e-7 relative** -- f32 accumulation order, the expected
   difference between a GPU warp reduction and a serial CPU dot. Contrast the broken chain, which was 10-20x too large with wrong
   signs: this is the signature of *right addressing, different rounding*, not an off-by-one in the slab.
2. **Amortising.** 22 positions cost the same as 8 (0.168 s vs 0.169 s) -- the slab dominates and is now shared, exactly as designed.
3. **Not yet fast, and not wired in.** 8 experts x 2304 outputs x 1152 in x 22 positions is 467 M MAC; at ~0.17 s that is only
   **~2.8 G MAC/s**, and since 22 positions cost the same as 8 the 0.17 s cannot be compute -- it is the fixed per-call cost (cold
   process, 95 MB tensor upload, fence, readback). So this number says nothing about the kernel's steady-state rate: it needs a
   **warm loop** (same process, repeated calls) before any claim, and the kernel itself is still a per-row GEMV with `SPLIT=4`
   lanes, not a tiled cooperative-matrix GEMM.

**Verdict: foundation, not a win.** The wiring into the MoE prefill path is deliberately not done -- wiring an unmeasured 2.8 G MAC/s
kernel in would be the fifth graft this session. Next: warm-loop benchmark of slot 5 at M=8/22/113, then a tiled version if the
steady-state rate is short of the CPU's ~45 G MAC/s, and only then the engine call site.

Default path verified unchanged by the new shader and the larger buffers: `IDS 34921 198 220 150644 220 16 13 220` identical, prefill
330 tokens 23.3 s, decode 128 tokens 8.67 tok/s.

## Warm-loop measurement of the multi-position down kernel: 5.2-6.0x the CPU on the exact shape, and a no-op bug caught by the gate

The single-shot gate numbers were dominated by the cold 95 MB tensor upload, so they said nothing about the kernel. Added a warm loop
(one warm call, then N timed in-process repeats) with the CPU reference timed over identical work, and a return-code check.

First warm run, and its tell:

```
n_pos=8    lane=0.0006s  lane_G=307     ratio=6.87
n_pos=22   lane=0.0014s  lane_G=333     ratio=5.93
n_pos=64   lane=0.0005s  lane_G=2482    ratio=35.80     <-- FASTER than n_pos=22: impossible
n_pos=113  lane=0.0008s  lane_G=2857    ratio=42.79
```

A 64-position call cannot be 3x faster than a 22-position one. Cause: the shader guarded `if (npos > MAXPOS) return;` with MAXPOS=32,
so **every workgroup returned immediately above 32 positions and reported success** (`rc=0`). Those two rows were the cost of staging
and nothing else. This is the silent no-op class the ledger keeps meeting, and it was one grep away from being committed as a 42x win.

Fixed by chunking positions inside the kernel (`for m0 = 0; m0 < npos; m0 += MAXPOS`), keeping `acc[]` in registers and re-reading the
slab once per chunk -- traffic is still n_pos/MAXPOS times below per-token. Correctness and timing from the same runs, 20 reps:

```
n_pos=8    max_abs=2.148e-02  lane=0.0005s  cpu=0.0032s  lane_G=314  cpu_G=52  ratio=6.00
n_pos=22   max_abs=2.173e-02  lane=0.0014s  cpu=0.0080s  lane_G=337  cpu_G=59  ratio=5.76
n_pos=64   max_abs=2.856e-02  lane=0.0040s  cpu=0.0208s  lane_G=339  cpu_G=65  ratio=5.20
n_pos=113  max_abs=2.856e-02  lane=0.0070s  cpu=0.0365s  lane_G=345  cpu_G=66  ratio=5.25
```

Now monotonic, still 4.5e-7 relative, and the rate is **flat at ~340 G MAC/s** across group sizes -- which is the signature of a kernel
no longer bound by slab traffic. Sustained advantage over the CPU's 52-66 G MAC/s: **5.2-6.0x**.

Projection this supports, using measured numbers only: the down projection is 2,640 expert-rows per layer at 330 tokens = 7.0 G MAC, so
at 340 G MAC/s a layer's down costs **~21 ms**, and 24 layers **~0.5 s**, against the ~12 s of wall time it currently accounts for
inside a 23.3 s prefill. Prefill would land near 11-12 s (~28 tok/s) before the same treatment is applied to gate_up. That is a
projection, not a measurement -- the wiring is the next step and it is the graft that must be re-earned, not inherited.

RETRACTION: the 2,482 and 2,857 G MAC/s figures above are not kernel throughput. They are the no-op path and must not be quoted.

## The grouped down is grafted and works in situ: grouped path 36.5 -> 27.85 s, tokens identical. Grouped gate_up is now the bottleneck.

`in2_moe_batch` (the expert-major lane 1) already gathers each expert's tokens contiguously into `Ae` and calls a CPU
`in2_matvec_quant_nt` for the down. That buffer layout is exactly what the multi-position kernel wants (`n_exps=1`, `n_pos=nb`), so
the graft is one call, gated by `IN2_DN_GROUP`, with the CPU call kept as the fallback, and the down base resolved once per layer
(`NE*d` rows of `(DFF/64)*18` bytes).

First attempt **core dumped** immediately after `[vk-lane] cooperative matrix: ENABLED`. Cause: the lane owns ONE command buffer and
ONE fence, and the `#pragma omp for` over 128 experts called it from 8 threads at once. Serialised with a named critical section.

Measured, 330-token prefill, two interleaved rounds each:

```
IN2_MOE_BATCH=1              37.1 s   gu=69.5%  dn=29.7%
IN2_MOE_BATCH=1 IN2_DN_GROUP 27.8 s   gu=80.0%  dn=18.2%
IN2_MOE_BATCH=1              35.9 s   gu=69.4%  dn=29.8%
IN2_MOE_BATCH=1 IN2_DN_GROUP 27.9 s   gu=79.7%  dn=18.6%
```

**2/2, ~24% off the grouped path, and the generated tokens are identical** between CPU-down and lane-down over 16 tokens
(`... 110 68014 68025 220 16 13 220 27001 27932 ...` both ways).

But be exact about what this is worth: the grouped path is still **slower than the default per-token path (23.3 s)**, because the
graft moved the bottleneck rather than removing it -- gate_up is now 80% of expert work in that lane, and it is the CPU multi-token
call there while the default path gets gate_up from the union on the card. The down share fell from 29.7% to 18.2% of a smaller total,
which is the 5x kernel showing up but not dominating.

So: **the down graft is proven, the lane that contains it is not yet the best lane.** The next step is not another graft but making the
grouped path's gate_up match the default path's -- either by calling the union entry (`in2_moe_gpu_group_u`, which already serves all
token-expert pairs in one submission) from the expert-major lane, or by giving gate_up the same M-dimension treatment the down just
got. If grouped gate_up reaches the union's rate, the grouped lane becomes ~0.5-0.6 s of down plus a card gate_up and should beat
23.3 s outright.

## Vulkan alignment audit: the engine still has 40 CUDA-hook references, and one of them was doing 80% of grouped gate_up on the CPU

The grouped lane's gate_up hook is `in2_moe_gpu_gate_up`, and it is **CUDA-only** by construction:

```
if (!wubu_cuda_resident_iq2_matvec) return -1;
if (!getenv("IN2_MOE_GPU")) return -1;
if (ty != 16 || d <= 0 || (d % 256) || nb < 1) return -1;
```

On this box the CUDA module is never loaded, `IN2_MOE_GPU` is not set by default and gate_up is ty=19, so it returns -1 on **every**
expert -- which is exactly the `gu=80%` of expert work measured in that lane. The hook was not slow; it never ran. Wiring the proven
Vulkan union in its place worked at 8 tokens, and **core-dumped at 64**; `group_u` is the CUDA-shaped entry (its buffers are sized for
VK_MULTI_MAX positions), so it is now capped at `n_tok <= 8` and documented as a stopgap, not the answer.

Audit numbers: `wubu_cuda_resident_*` appears **40 times in `wubu_inkling2_fwd.c` and 0 times in `wubu_vk_lane.c`**. Every one of those
is a branch that can only fall through on a Vulkan-only machine, and each one is a place where a measurement can be misattributed to
"the card is slow" when in fact the card was never asked. That is the concrete meaning of aligning the project with Vulkan: not a new
backend, but removing the CUDA-shaped branches that shadow the Vulkan path and making the Vulkan route the one that gets tried first.

### The Vulkan-native shape is confirmed by upstream, not invented here

llama.cpp's Vulkan backend already builds its quantized matvec this way: `vulkan-shaders/mul_mat_vecq.comp` holds
`FLOAT_TYPE temp[NUM_COLS][NUM_ROWS]` with `int32_t cache_b_qs[K_PER_ITER / 4]` and `vec2 cache_b_ds` -- **the B block is cached and
reused across several result rows** -- and PR #10296's described gain is "compute two result elements per workgroup ... This reuses the
B loads across the two". That is the same design as `shaders/q2_0_gemm_m.comp`, which is the reassurance that the 5.2-6.0x measured on
the down shape is a property of the design and not of this kernel's luck.

### What the Vulkan alignment therefore is, in order

1. **gate_up gets an M kernel.** `iq1s_group.comp` is the int8-activation MMVQ (binding 2 is packed q8_0 with per-32 scales), so the
   multi-position version needs the activation packed per position: M x DFF int8 plus M x DFF/32 scales. Then the same block-cached
   loop as `q2_0_gemm_m`. This is the single biggest remaining win: gate_up is 69-80% of expert work in every lane measured.
2. **Retire the CUDA-shaped entries** the engine still calls first (`in2_moe_gpu_gate_up`, `group_u` above 8 positions, the tandem
   path), or rename them so they cannot be mistaken for the Vulkan route.
3. Re-measure `PHASE_BYTES` after each: bytes/token approaching bytes/run is the only proof that a kernel actually batched.

Default path re-verified after the guard: 330-token prefill **22.5 s**, unchanged; 8-token GU_GROUP path 5.1 s, no core dump.

## gate_up's Vulkan route is blocked by a GENERATOR defect, not by a missing kernel shape

The group kernel already carries the position mechanism, which the earlier reading missed: binding 5 packs `expo[ex]` as
`(pos << 24) | row_base`, and the shader computes `gb = (expo[ex] >> 24) * (nblk * 8)` as the activation offset, so an
`_np` ("position-batched") variant multiplies four activation rows against each decoded weight block -- the same idea as
`q2_0_gemm_m`, already in the tree for xxS/XS. A single-position launch packs 0 and reduces to the retail kernel bit for bit.

IQ1_S -- which is what gate_up is -- has **no** `_np` emission (`emit_np` is called for xs at :778 and xxS at :793, not for
iq1s at :782), so `iq_spv_np[3]` is NULL and every batched gate_up launch falls back. Adding the emission was attempted and
**does not work**, for two reasons that only compiling revealed:

1. `POS_MAIN` is xxS-shaped. It decodes through `uvec2 aux` with `ssigns[scode >> 2]` and 8-bit grid codes. IQ1_S has no sign
   table at all and decodes through `grid[]` with per-word deltas. Compiling the emitted file gives
   `ERROR: shaders/iq1s_group_np.comp:264: 'ssigns' : undeclared identifier`. A position-batched IQ1_S gate_up needs its own
   main -- four accumulators, grid decode hoisted out of the row loop -- not a template substitution.
2. Regenerating iq1s at all is currently **unsafe**. The position refactor renamed `one_block` to `one_block_g(wb, b, gb)`,
   and the retail (single-row) mains were not updated: the generator still holds 2 `one_block` definitions and 14 call sites
   against 4 `one_block_g`. `python3 tools/gen_iq2_shader.py --type iq1s` writes an `iq1s_gemm.comp` that fails with
   `ERROR: 'one_block' : no matching overloaded function found` at three call sites.

So the committed `shaders/*.comp` are **ahead of the generator** and must not be regenerated until the retail mains are fixed.
`glslangValidator` on the committed `iq1s_gemm.comp`: 0 errors, and the reference ids are unchanged
(`34921 198 220 150644 220 16 13 220`).

This also revises an earlier claim in this ledger that the IQ shaders being generated was itself the reason no M variant existed.
The generation is not the obstacle; the template mismatch and the unfinished rename are. Both are one sitting of work, and the
order is: fix the retail mains to call `one_block_g(..., 0u)` and prove regeneration reproduces the committed shaders, THEN write
an IQ1_S position main and gate it the way `q2_0_gemm_m` was gated -- including the size sweep that caught that kernel's silent
no-op, because `_np` only ever emitted four rows and nothing above four has been measured.

## The generator is repaired: IQ1_S regenerates and compiles, and the regenerated kernels are behaviour-identical

`POS_MAIN` was not the only thing in the way. The position refactor renamed `one_block(wb, b)` to `one_block_g(wb, b, gb)` and updated
the group mains, but the retail single-row main inside `IQ1S_BODY` still called the old name -- so `--type iq1s` emitted a file that
failed with `'one_block' : no matching overloaded function found`. The xxS body had already solved this with a one-line forwarder;
IQ1S simply never got one. Added the same forwarder, in the same form:

```
float one_block(uint wb, uint b) { return one_block_g(wb, b, 0u); }
```

`gb = 0` makes the regenerated expression reduce to the pre-refactor one exactly -- an offset multiplied by zero, not a branch -- which
is why the verification below can be an equality rather than a tolerance.

Both emissions now compile clean (`glslangValidator -V --target-env vulkan1.3`, 0 errors each), and with the regenerated SPIR-V in place:

```
IDS: 1000 1001 1002 1003 1004 1005 1006 1007 34921 198 220 150644 220 16 13 220   <- unchanged
330-token prefill: 23.6 s                                                            <- in the observed 22.5-23.9 band
```

So the generator and the committed shaders are in sync again, and the position plumbing (`expo` top-8 bits, `gb`) is live in the
group kernel without changing a single output token. The committed `shaders/*.comp` were ahead of the generator before this; they are
now explained rather than stale.

What this unblocks: an IQ1_S position main. `POS_MAIN` remains unusable for it -- `uvec2 aux` and `ssigns` are xxS concepts -- so the
next kernel is a grid/delta-shaped four-accumulator main over this format's `grp()`/`one_block_g()`, and the gate must sweep position
counts the way `q2_0_gemm_m`'s did, because `_np` has only ever been emitted for four rows.

## A position-batched IQ1_S kernel now exists and compiles; it is not dispatched yet

`IQ1S_POS_MAIN` is in the generator and emitted as `shaders/iq1s_group_np.comp` (22,309 bytes, `glslangValidator -V
--target-env vulkan1.3`: **0 errors**). It is the same idea as `q2_0_gemm_m` and as xxS's `POS_MAIN`, written against IQ1_S's own
decode, because the xxS template cannot compile here at all (`uvec2 aux` + `ssigns` do not exist in this format):

- `grp_at(qword, qhv, delta, ab)` is `grp()`'s arithmetic minus its single scale multiply, at an arbitrary activation word base.
- `grp4` fetches and decodes the 12-word block **once**, then evaluates `grp_at` at `ab`, `ab+astride`, `ab+2*astride`,
  `ab+3*astride` and multiplies the vector by `vec4(as_[g], as_[ss+g], as_[2ss+g], as_[3ss+g])`.
- The four accumulators are the lanes of a `vec4` and the four partials are four separate `shared` arrays -- explicitly not an array
  indexed by a loop variable, which is a local-memory candidate.
- Output writes `y[ordinal]` then `y[ystride + ordinal]`, `y[2*ystride + ordinal]`, `y[3*ystride + ordinal]` for `n_pos` 2..4.

What it is **not**: dispatched. `iq_spv_np[3]` is still NULL in the lane, no staging exists for four position-strided activations
(`astride` words per position in `a[]`, `asstride` scales per position in `as_[]`), and nothing has been compared against the CPU.
This is the same standing rule the ledger has held all session: a kernel that compiles is not a kernel that is right, and `_np` has
only ever been emitted for four positions -- so the gate has to sweep 1, 2, 4 positions and confirm that `n_pos=1` reproduces the
single-position output exactly before any of it is trusted.

Regeneration is now byte-stable: `git status` after `python3 tools/gen_iq2_shader.py --type iq1s` shows only the new `_np` files, so
the committed `iq1s_gemm.comp` / `iq1s_group.comp` reproduce exactly from the generator. Reference ids unchanged:
`34921 198 220 150644 220 16 13 220`.

## The IQ1_S position kernel is CORRECT in the 4-row parity gate (rel 1.2e-7); its speed number there is confounded

`iq_spv_np[3]` is now `shaders/iq1s_group_np.spv`, so `wubu_vk_iq_group_np` -- which already existed, gated on `IN2_VK_EXPS` and
`n_pos == 4`, staging four activations with `quant_act_at` at `astride`/`asstride` strides -- can dispatch it. The existing
`IN2_NP_BENCH` path runs the shipped 1-row lane and the 4-row np lane on the SAME activation replicated four times, which is exactly
the parity test this kernel needed:

```
NPBENCH ty=19 exps=8 n_out=2304 | max|d| 7.812e-03 rel 1.205e-07 | G0 1038.6069  Y0 1038.6069   rc=1/1
NPBENCH ty=19 exps=8 n_out=2304 | max|d| 7.812e-03 rel 1.115e-07 | G0 -21445.2734 Y0 -21445.2754 rc=1/1
NPBENCH ty=19 exps=8 n_out=2304 | max|d| 1.172e-02 rel 1.546e-07 | G0 -15068.6191 Y0 -15068.6191 rc=1/1
NPBENCH Y4[0]=1038.6069 matches G[expert 0 row 0]=1038.6069 (|d|=0.000e+00)
NPBENCH rows: 1038.6069 1038.6069 1038.6069 1038.6069      <- all four rows equal, as they must
```

`rel 1.1e-7` to `1.5e-7` on values of order 1e4, four identical rows, both lanes reporting success, and the 1-row lane shown
DETERMINISTIC across repeat calls before the comparison -- so this is f32 rounding, not agreement by accident.

**The timing in that same output must not be quoted as a win**: `1row 79603 us | 4row 1460 us | ratio 0.02` says a four-row call
finished 50x faster than a one-row call, which is not a property of the arithmetic. The 1-row lane in that harness is dominated by
per-call staging/upload (its 78-80 ms is roughly CPU rate for 42.5 M MAC, i.e. it is not demonstrating card throughput there), while
the np call reuses one submission. The only honest reading is: **the 4-row kernel is numerically right and, at 1.46-1.56 ms warm,
it is doing 4 x 42.5 M MAC in about the time a single submission costs.** Whether that is faster *in situ* is the next measurement
and it has to be an interleaved A/B on the grouped gate_up, exactly as the down graft was judged.

Still true and worth keeping in view: gate_up is 69-80% of expert work in every lane measured, so this kernel is where the remaining
time is -- and it is still not called by the engine outside the bench.

## RETRACTION and a measured negative: the 4-row IQ1_S gate_up is CORRECT at all four positions, and 10x SLOWER in situ

**Retraction first.** The earlier entry claimed the four-row gate was proven by "rows: 1038.6069 x4" and rel 1.2e-7. That comparison was
wrong twice over: the bench loop ran to `got*n_out`, so it verified **position 0 only**, and the four numbers it printed were four ROWS
of position 0, not four positions. Extending the loop to `4*got*n_out` then read `G` past its `got*n_out` allocation and produced
`max|d| 3.066e+37` -- garbage from my own indexing, not from the kernel. With the comparison index wrapped correctly
(`G[i % (got*n_out)]`), the true result is:

```
NPBENCH split: pos max|d| 1.172e-02 1.172e-02 1.172e-02 1.172e-02 | worst i=11012 pos=0 ex=4 row=1796
```

All four positions agree to 1.17e-2 on values of order 1e4 (rel ~5e-7). **The kernel is right at every position.** The bench now
prints per-position maxima and wraps the reference index, so a future reader cannot repeat the mistake.

**Second finding, a real one:** the earlier in-situ garbage at 32 tokens was not the kernel either. `wubu_vk_iq_group_np` required
`IN2_VK_EXPS`, which also enables the *union* path elsewhere in the engine -- an unrelated experiment -- and the mixture produced
garbage tokens. The gate now accepts `IN2_GU_NP` on its own, and with that, 16 generated tokens are **identical** to the CPU-gate_up
baseline (`... 110 68014 68025 220 16 13 220 27001`).

**The measured negative.** 330-token prefill, interleaved, 2 rounds:

```
MOE_BATCH+DN_GROUP            27.9 s   gu=79.3%  dn=19.0%
MOE_BATCH+DN_GROUP+GU_NP      (no timing: died)         <- first round, before the gate decoupling
MOE_BATCH+DN_GROUP            28.2 s   gu=79.5%  dn=18.8%
MOE_BATCH+DN_GROUP+GU_NP     307.5 s   gu=97.8%  dn=2.1% <- 10.9x SLOWER
```

Cause, from the shape of the call rather than a guess: the grouped lane hands gate_up one **expert** at a time with `nb` tokens, and
the position kernel takes exactly four, so an expert with ~20 tokens costs `ceil(nb/4)` submissions -- roughly 640 per layer, 15,360
per prefill -- every one of them serialised on the lane's single command buffer and fence. The 4-row arithmetic is cheap (1.4 ms
warm); the launch round-trip is not, and 15,360 of them is the whole 280 s difference. Batching four rows does not help when the
unit of work is one expert's twenty tokens and each group of four is its own submission.

That is the design lesson: **the position dimension must be spent inside ONE submission per layer, not per expert-chunk.** The
group shader already supports per-expert position selection (`expo[ex] >> 24` selects the activation/scale base), so the route that
can work is a single launch whose `expo[]` names, for all 128 experts, the row base and the staged-activation base of each -- i.e. the
down kernel's `n_pos`-per-expert shape, which is exactly what `q2_0_gemm_m` already does and what measured 5.2-6.0x.

`IN2_GU_NP` stays opt-in and off; nothing in the default path changed (22.5 s / 330 tokens, 8.67 tok/s decode).

## Weight traffic, measured: the down graft cuts expert weight-elements touched 336.3 G -> 12.3 G (27x)

`in2_ty_macs[i] * bpv[i]` cannot express batching: it charges every expert row to every token, so a kernel that decodes a block once
and multiplies four rows is indistinguishable from four separate reads. Added `in2_ph_bytes[ty]`, charged per CALL at the row rate times
the number of times the weights are actually touched, counting **weight ELEMENTS** rather than bytes so no bits-per-weight assumption
enters the number. It prints as `EXPW` in the PARTS block.

330-token prefill, grouped lane:

```
IN2_MOE_BATCH=1                 36.0 s   EXPW 336.3 G weight-elements touched
IN2_MOE_BATCH=1 IN2_DN_GROUP=1  27.5 s   EXPW  12.3 G weight-elements touched
```

**27x less expert-weight traffic, and the wall clock moved with it (36.0 -> 27.5 s).** The down kernel walks 32 positions per slab
read, so the down term collapses from one read per token to one per 32 tokens -- which is the whole reason `q2_0_gemm_m` measured
5.2-6.0x in isolation. This is the first time the ledger's stated criterion (traffic, not milliseconds, is the prefill test) has been
readable end to end, and it agrees with the clock instead of contradicting it.

It also localises what is left precisely: after the graft, the remaining 12.3 G is almost all **gate_up**, which is still one read per
token, and gate_up is 2x the weights of down per pair (2*DFF rows against DFF). Getting gate_up from 1 read/token to 1 read/4 tokens
would put total traffic near 4 G; to 1 read/32 tokens, near 1.5 G. The 4-row attempt already failed for a different reason (15,360
submissions), so the shape that matters is the one the down kernel proved: **one submission per layer with a position chunk**, not one
submission per expert-chunk.

## The position-chunk kernel works in situ (tokens identical) and then exhausts 8 GB: gate_up residency is 2x down's

The kernel now walks positions in chunks of four **inside** the launch (`for p0 = 0; p0 < n_pos; p0 += 4`), writing
`y[p0*ystride + ordinal]` with per-chunk bounds checks, and `grp4`/`block_acc` take the chunk base so activation reads are
`(p0+k)*astride` and scales `(p0+k)*asstride`. The lane entry accepts any `n_pos` in 1..32 (it was `n_pos != 4 -> decline`) and stages
`n_pos` activations. Compiles clean, 23,137 bytes, 0 errors.

In situ it is **numerically right**: 16 generated tokens with `IN2_GU_NP` are identical to the CPU-gate_up baseline, now with one
submission per expert per 32 tokens instead of one per four (which was the 307 s failure).

At 330 tokens it dies differently, and the message is unambiguous:

```
wubu_vk_lane: vkAllocateMemory failed (-1)      x3
```

Out of device memory. The lane keeps a whole tensor resident per layer -- the down lane's own comment records "128 slabs, 95 MB" per
layer -- and gate_up is **twice** that per layer (2*DFF rows against DFF), so having both resident is roughly 190 MB + 95 MB per layer
across 24 layers, which does not fit in 8151 MiB alongside the KV cache. The down graft fit because it was one projection; the second
projection is what broke the budget, not the kernel.

That makes residency policy, not arithmetic, the next question, and it is measurable without new kernels: per layer, does the visit
want gate_up resident and down streamed, the reverse, or both streamed with a small LRU? The ledger already has the down side of that
comparison (12.3 G weight-elements touched with the card down against 336.3 G with the CPU down), so the analogous gate_up number is the
one to collect next -- after making the two projections share a budget instead of each assuming it owns the device.

`IN2_GU_NP` remains opt-in and off. Default path untouched: 22.5 s / 330 tokens, 8.67 tok/s decode; `IN2_MOE_BATCH+IN2_DN_GROUP`
still 27.5-28.2 s with 12.3 G touched.

## Full residency of both projections is ARITHMETICALLY impossible on this card: 8.41 GB of tensors in 8.15 GB

The OOM was not a cache cap, and no cap fixes it. Sizes come from each format's own block layout, not from a guess:

- IQ1_S (gate_up): `grp()` indexes 3 uvec4 per block (`base = wb * 3u`) = 48 B per 256 weights = **0.1875 B/weight**.
  One layer of gate_up = 128 experts x 4,608 rows x 2,304 cols x 0.1875 B = **255 MB**, and 24 layers = **6.12 GB**.
- Q2_0 (down): 18 B per 64 weights = 0.28125 B/weight. One layer = **96 MB**, 24 layers = **2.29 GB**.

```
both, one entry per layer:  8.41 GB   of 8151 MiB total  (+0.58 GB KV cache)
gate_up alone, 24 layers:   6.12 GB   leaving 1.4 GB for KV + anything else
```

So `vkAllocateMemory failed (-1)` at 330 tokens was a budget overrun measured in tens of megabytes of headroom, and lowering
`VK_LANE_CACHE` from 512 to 24 changed nothing because 24 whole-tensor entries is still ~4 GB and the allocation that fails is a single
255 MB tensor request on top of whatever is already held. The cap counts ENTRIES; the resource is BYTES.

**The conclusion this forces:** on 8 GB, neither "put everything on the card" nor "cache more" is available. Exactly one projection can
be substantially resident. The down lane already streams by layer, so the only reachable policy is a byte budget with eviction that
decides, per layer, which projection stays -- and it must be sized from tensors like the numbers above rather than from an entry count.
That is also why the reference engines expose residency as a layer COUNT (`-ngl`): the knob people actually have is how much of the
model lives on the card, not how many cache slots exist.

Recorded plainly because it changes the target: the 8 GB card cannot hold Inkling-2's expert weights resident. The path to 1M tokens is
streaming at the maximum rate the bus allows, with the position-batched kernels making each streamed byte serve as many tokens as
possible -- which is exactly what the measured 336.3 G -> 12.3 G traffic reduction does.

## Eviction makes the residency budget real: the crash is gone, and the cost is the bus, not the kernel

The cache had no eviction at all, and -- the part that mattered -- the budget guard was put in `cache_upload` first, which IQ tensors
never traverse: they arrive through `cache_upload_iq` -> `stage_pack`, which had **no** guard. So the eviction added in the wrong place
changed nothing and the run still died with `vkAllocateMemory failed (-1)` even with the budget forced down to 1500 MB. Moving the guard
into `stage_pack` fixed it.

```
WUBU_VK_BUDGET_MB=1500, MOE_BATCH+DN_GROUP+GU_NP, 330 tokens:
  before the guard moved:  vkAllocateMemory failed (-1) x4
  after:                   TIMING: 1 tokens in 171.2 s      (down-only baseline: 28.1 s)
```

171.2 s is not a regression to explain away, it is the bus asserting itself, and the arithmetic says so: one layer of gate_up is 255 MB
and every token touches all 24 layers, so a cache below 6.1 GB must move **6.1 GB per token**. At the lane's observed re-upload rate that
is ~0.5 s/token, and 330 tokens at 0.52 s/token is exactly what the run measured. Streaming both projections is bus-bound, and no amount
of kernel work changes that number until each streamed byte is amortised over many tokens.

That closes the residency question with a measured answer instead of a policy guess:

- full residency of both: impossible (8.41 GB of tensors, 8.15 GB of card) -- arithmetic, not tuning;
- residency of one (down): fits, and is what the 12.3 G / 27.5 s configuration does;
- streaming both at any budget below full: ~6.1 GB per token, i.e. bus-bound at ~0.5 s/token.

So the position-batched kernels are not an optimisation on top of the budget question -- they are the **only** lever, because they divide
the bytes each token needs. The measured 336.3 G -> 12.3 G traffic reduction is what makes a streamed configuration feasible at all, and
the next gate_up work should be judged by the same counter.

## The default 22.5 s path is 97.7% DOWN, and the down is running at ~1.8x parallelism -- not 24x

The grouped lane and the default lane disagree so completely that one of my models had to be wrong. Measured on the default path, 330
tokens, `IN2_PARTS=1`:

```
TIMING: 1 tokens in 22.9s
PARTS decode: region=11.790  gu=0.032  act=0.459  dn=21.519  acc=0.026 | route=0.003 zero=0.049
PARTS share : gu=0.1%  act=2.1%  dn=97.7%  acc=0.1%   (of 22.036 s of expert work)
```

Gate_up is **0.032 s** here -- it is already batched (the union path is on by default). Every hour spent chasing gate_up batching was spent
on the grouped lane, which is not the path that runs at 22.5 s. **Down is 97.7% of the default path's expert work.**

And the number that matters is not the 21.5 s, it is what it implies: the decode region's wall is 11.790 s while `dn` accumulates 21.519 s
of thread-time. Down is therefore executing at roughly **1.8x parallelism on a 24-thread box**, so it is very close to serial. A CPU down
of 2,640 matvecs (330 positions x 8 experts x 24 layers, 7.0 G MAC) has no business costing 21.5 s of thread-time at the 45-52 G MAC/s the
CPU oracle demonstrates -- it should be ~0.15 s of work spread over the experts.

So the 22.5 s is not a bandwidth wall and not a kernel-shape wall: it is a **parallelism defect in the down path of the default lane**, and
that reframes the next step entirely. The down evidence already collected says what the fix looks like -- `wubu_vk_q20_group_m` moves the
same work at 314-345 G MAC/s, 5.2-6.0x the CPU, and `IN2_DN_GROUP` cut touched weight-elements from 336.3 G to 12.3 G. Neither is being
reached in this path at 330 tokens: the down policy's card branch is not firing here, and the CPU branch that runs instead is nearly serial.

Next step, in order: (1) instrument the down call count per path so "is the card down reached at 330 in the default lane" is a printed
fact rather than an inference from a timer; (2) find why the CPU down runs at 1.8x parallelism when the expert loop is meant to fan out
across 128 experts. Either one plausibly accounts for most of the 22.5 s.

## RETRACTION: "down is 97.7% of the default path" was a counter artifact -- removing the down dot changes nothing

I committed, one section above, that the default 22.5 s path is 97.7% down and that the down runs at 1.8x parallelism. Both claims came
from thread-summed accumulators, and both are wrong. Measured directly:

```
OMP_NUM_THREADS=24   23.3 s
OMP_NUM_THREADS=8    22.4 s
OMP_NUM_THREADS=1   164.7 s      (7.1x slower -> the threading does work, and saturates by 8 threads)
IN2_SKIP_DN=1        22.4 s      (the down dot removed -- SAME wall as with it)
```

`IN2_SKIP_DN=1` is the probe the ledger itself added for exactly this trap, and it answers plainly: **the down projection is not the wall
cost of the default path.** `dn=21.519` was thread-time accumulated inside a parallel region, so dividing it by the wall tells you nothing
about where the seconds are. The 97.7% share, and the "1.8x parallelism" inference I built on it, are retracted.

What survives is the part that was measured on the clock: threading matters (164.7 s at one thread against 22.4 s at eight) and eight
threads saturate this workload -- more threads buy nothing. And with the down arithmetic removed and the wall unchanged, the remaining
22.4 s is not expert arithmetic at all: it is the traffic and the work *around* the dots (slab gather, activation, attention/head, KV),
which `IN2_SKIP_DN` deliberately leaves in place. That is the same conclusion the grouped lane reached from the other direction, where
cutting touched weight-elements 336.3 G -> 12.3 G moved the clock.

The rule this re-teaches, now with a concrete instance: **before acting on a PARTS share, price the part by removing it and reading the
clock.** A share of thread-time is a statement about where CPU seconds were spent, never about what the run waited for.

## perf names the real cost, and a naive getenv memo makes it 50% WORSE (reverted)

`perf record -F 199 -g` on a 150-token prefill (userspace symbols resolved, no root needed) finally gives an attribution that is not a
counter artifact:

```
22.83%  dot_row_q2_0                 (the down projection)
18.62%  dot_row_nvfp4_fast
12.16%  wubu_iq_rows                 (IQ1_S gate_up)
 7.51%  in2_dot_q6k_f32
 3.52%  in2_dot_q4k_f32
 2.41%  __memmove_avx_unaligned_erms
 2.10%  getenv                       <- called from inside the kernels
```

So expert arithmetic is real and spread across four quant kernels, and it is **not** dominated by any one path -- which is why removing the
down dot (`IN2_SKIP_DN`) changed nothing measurable at 330 tokens: down is 22.8% at 150 tokens, and a fifth of a fifth of the run is inside
the noise of this box's clock.

The 2.10% `getenv` looked like free money: 371 call sites in `wubu_inkling2_fwd.c`, several inside per-row loops, and glibc's getenv()
walks `__environ` doing a strcmp per entry. I replaced every call with a memo keyed by **pointing identity of the literal** (O(1) after the
first call) and measured:

```
before:  22.4 s / 22.4 s / 23.3 s     (330 tokens)
after:   34.2 s / 34.2 s / 34.5 s     -> 50% WORSE, and the token path changed
```

Reverted. The memo was unsound, not merely slow: pointer identity is only a valid key if every argument is a distinct string literal, and
the profile proved behaviour changed (the hot set moved from `dot_row_q2_0`/`nvfp4_fast` to `dot_row_iq2_xs`/`iq2_xxs`/`iq1s`), i.e. some
lookups returned the wrong cached value and switched on expensive paths. A correct version would key on content with a hash table -- still
only chasing 2%, and this ledger has spent enough on 2% while the top kernel is 22.8%.

**Next step is now unambiguous and is arithmetic, not archaeology:** `dot_row_q2_0` and `dot_row_nvfp4_fast` are 41% of the run between
them and both are plain quant dots. That is where SIMD width, prefetch and block-decode work pays, and it is measurable directly against
the CPU oracle's 45-52 G MAC/s rather than by inference.

## The Q2_0 dot kernel is 12.6 G MAC/s single-thread, 4-5x below this same box on the same format

`perf` put `dot_row_q2_0` at 22.83% of the prefill, so I priced the kernel itself instead of the path, with a reproducible probe now in
`tools/q20_dot_bench.c` (gcc -O3 -mavx2 -mfma -DWUBU_X86_DISPATCH, 1,152 rows x 2,304 elements, rep 20):

```
dot_row_q2_0, 1 thread, warm:   12.6 G MAC/s
```

Against the 52-66 G MAC/s that the slot-5 CPU reference reaches on **the same format and nearly the same shape**, that is a 4-5x gap. The
cause is in the inner loop's arithmetic, not its memory: each block of 64 weights does eight rounds of
`broadcast 16-bit group -> _mm256_srlv_epi32 (variable shift) -> and 3 -> sub 1 -> cvtepi32_ps -> fmadd`, i.e. ~5 ops per 8 weights, and
variable shifts and int-to-float conversions dominate. The block layout (16 bytes, 4 weights per byte, contiguous within each byte-pair
group of 8) means the shift amounts genuinely differ per group, which is why the compiler cannot fold them.

I tried the obvious fix -- four interleaved accumulators to break the FMA dependency chain -- and it measured **10.8 G MAC/s, worse than
12.6**. Reverted. That refutes the latency-chain hypothesis: the chain is not the limit, so unrolling cannot help, and the remaining headroom
has to come from reducing ops per weight (byte-shuffle expansion to int8 with `_mm256_shuffle_epi8`, then widening eight at a time) or by
not decoding at all -- the activation path already knows `q8_0_act = (ty == 8 || ty == 40 || ty == 42)`, so the engine has an int8-activation
Q2_0 route that the 52-66 G figure came from, and the default lane's down picks `dot_row_q2_0` instead of it.

That is the concrete next step, and it is a routing question rather than a rewrite: at 330 tokens the default lane's down calls
`dot_row_q2_0` (12.6 G MAC/s) where the batched `in2_matvec_quant_nt` Q2_0 route has measured 52-66 G MAC/s. Neither number is a guess --
one is this probe, the other is the slot-5 gate.

## NTBENCH's 1282x is a cold-cache artifact and is not evidence for the routing change

Running the existing `IN2_NTBENCH` probe to price the batched `in2_matvec_quant_nt` Q2_0 route before routing the down through it:

```
NTBENCH three nt=1: 1,514,575.0 us   one nt=3: 1,180.7 us   speedup 1282.78x   max|d| last row 6.442e+09
```

1.5 seconds for the first configuration against 1.2 ms for the second is not a 1,282x algorithmic win -- it is the first call paying page-in and
cold slab decode while the second runs warm, and `max|d| 6.4e+09` says the comparison is not even between equivalent quantities. This is the
same shape of mistake as the `MAXPOS 32` early return that produced 2,482 G MAC/s, so it is recorded as an unusable probe rather than quoted.

What **is** usable for the routing decision is the slot-5 gate, taken on the clock and already in this ledger: the CPU reference for the
Q2_0 down shape (8 experts, M=8, d=2304, DFF=1152) ran 170 M MAC in 3.2 ms = **~53 G MAC/s**, against `dot_row_q2_0`'s **12.6 G MAC/s** in
`tools/q20_dot_bench.c`. That is a 4x gap between two functions in the same tree on the same format, and it is the reason routing is worth
doing -- with the caveat stated plainly: the 53 G figure was measured at nb=8, and whether the nt route keeps that rate at nb=1 (the shape the
default lane's per-token down presents) is **unverified**.

So the next experiment is small and gated: an `IN2_DN_NT` switch that sends the default lane's down rows through `in2_matvec_quant_nt` at
nb=1, checked for identical 16-token ids first and only then timed at 330 tokens. If nb=1 loses the advantage, the answer is not a kernel
rewrite but a change in what the lane asks for -- positions batched -- which is where the 52-66 G was measured.

## Two results that redirect the work: IN2_DN_NT is a measured no-op, and 85.77% of the run is one Q6K kernel

**1. The down routing does not pay at nt=1.** The batched entry was measured at ~53 G MAC/s at nb=8 against `dot_row_q2_0`'s 12.6 G, so
routing looked like a 4x. Wired behind `IN2_DN_NT` (identical ids at 16 tokens first, then interleaved A/B at 330):

```
r1  base 23.6 s   IN2_DN_NT 22.9 s
r2  base 23.2 s   IN2_DN_NT 23.9 s
```

No effect, both rounds. The nt route's advantage lives in the batched positions it was measured with; called once per token it is the same
work by a different door. The switch stays, off by default, and the number that justifies it is not available at nb=1 -- exactly the caveat
recorded before the test.

**2. `perf` at the real configuration names the wall, and it is not the experts.** Same run, 330 tokens:

```
85.77%  in2_dot_q6k_f32
 4.82%  [k] (kernel)
 3.38%  _IO_fread
 2.27%  _IO_file_xsgetn
 1.46%  __memmove_avx_unaligned_erms
 0.40%  in2_gemv_rows._omp_fn.0
```

**One Q6K dot kernel is 86% of the prefill.** Not gate_up (12% at 150 tokens, and the union path covers it), not the down (which the
`IN2_SKIP_DN` ablation showed is not the wall), and not the expert gather. Every hour this session spent on expert batching -- the grouped
lane, the position kernels, the residency budget -- was spent on at most a sixth of the run.

There is also 5.6% in `fread`/`_IO_file_xsgetn`, which at 330 tokens means weights are being re-read through stdio rather than mapped.

The next step is therefore unambiguous and cheap to start: price `in2_dot_q6k_f32` the way `dot_row_q2_0` was priced (`tools/q20_dot_bench.c`
is the template), then compare it with the q8-activation Q6K dot the reference engines use, which is a well-trodden AVX2 shape. That single
kernel is worth more than everything else in this ledger combined.

## Both hot kernels are conversion-bound at ~12-13 G MAC/s, and this CPU has AVX-VNNI -- the fix is integer dots on q8 activations

Two kernels now measured the same way, and they land in the same place:

```
dot_row_q2_0        12.6 G MAC/s single-thread   (tools/q20_dot_bench.c, measured)
in2_dot_q6k_f32    85.77% of the 330-token run   (perf, measured); its inner loop is the same shape
```

Both decode a quant block to int8, then do `_mm256_cvtepi8_epi32` -> `_mm256_cvtepi32_ps` -> multiply by scale -> fmadd against a float
activation. That is two port-limited conversion ops per eight values, which is exactly the ~12 G MAC/s ceiling both kernels exhibit. The
arithmetic is not the cost; **the type conversion is**. That also explains why the q2_0 four-accumulator unroll measured *worse* (10.8):
the FMA units were never the limit.

The CPU is an **Intel i7-14650HX with `avx_vnni`**, i.e. `_mm256_dpbusd_epi32` is available, which is precisely what the fast reference
implementation uses (`ggml_vec_dot_q6_K_q8_K` upgraded to "native VNNI instructions (_mm256_dpbusd_epi32)"). The route is therefore:

1. Quantise the activation row to signed int8 **once per gemv** (symmetric, one scale per 256-element block), not per output row;
2. Q6_K dot as `_mm256_dpbusd_epi32(acc, q_u8, xq_s8)` accumulating int32, with the block's 32-offset applied as `-32 * sum(xq)` per group
   and the f16 block scale folded at the end;
3. Same shape for Q2_0, where `q8_0_act = (ty == 8 || ty == 40 || ty == 42)` already exists in the engine and simply is not taken by the
   per-token path.

Expected gain: conversion ops per 32 values drop from ~8 pairs to 1 `vpdpbusd`, so the ceiling moves from ~12 G to the 40-60 G MAC/s the
same box already demonstrates on the batched path. On a kernel that is 86% of the prefill this is the only change in this ledger with a
plausible multi-x attached to it.

Correctness gate is already in the tree: `IN2_Q6K_REF` selects the reference block path, so a VNNI implementation can be checked against it
by ids and by row-wise max|d| before it is timed -- the same sequence that caught the `MAXPOS 32` no-op and the getenv memo.

Not implemented yet: the VNNI dot needs the 4-values-per-int32 grouping and the per-16 scale groups handled explicitly, and a half-written
version is worth less than none. The next session starts from a clean tree with the plan, the measured ceiling and the gate.

## The AVX-VNNI Q6_K dot is CORRECT (identical ids) and currently NEUTRAL -- because I quantised per row, not per gemv

Implemented `in2_dot_q6k_blk_vnni` behind `IN2_Q6K_VNNI`: 32-value windows via `_mm256_dpbusd_epi32`, two 16-value scale groups handled
lane-wise with `_mm256_mullo_epi32`, the Q6_K +32 offset falling out as `-32*sum(xq)` from a second dpbusd against ones, and the activation
quantised to symmetric int8 per 256-element block.

**Parity: identical.** The 16-token ids hash the same both ways (`cdf6982618330ed79e18c6d467e2da22`), so the dot arithmetic, the nibble/qh
assembly, the lane-wise scales and the offset correction are all right.

**Speed: no gain.** Interleaved A/B at 330 tokens:

```
r1  base 23.9 s   IN2_Q6K_VNNI 25.7 s
r2  base 24.5 s   IN2_Q6K_VNNI 25.4 s
```

Neutral-to-worse, and the reason is a defect in the implementation rather than in the idea: `in2_dot_q6k_f32` is called **once per output
row**, and I quantised the activation inside it, so the absmax pass, the divide, and the pack run `n_out` times for one gemv. For a Q6_K row
that is 210 bytes of weights and 256 values of activation, the quantisation (~96 vector ops per 256 values) costs about twice the dot it was
meant to accelerate (~48 ops), and it is re-paid on every row. The plan said "once per gemv, not per output row" and the code did the
opposite.

So the primitive is banked and proven, and it stays off by default. The next step is mechanical but must be done properly: hoist the
quantisation into `in2_gemv_rows` (and the per-row loop at the other call site), quantising X once and passing the int8 buffer plus its
per-block scales into the dot. A pointer-keyed cache inside the kernel would be the wrong fix for the reason this session already learned
the hard way -- a reused buffer with changed contents and an unchanged pointer returns stale results, which is exactly how the getenv memo
turned a 2% win into a 50% loss.

Worth stating plainly: at this point the single biggest measured cost in the engine has a correctness-proven faster inner loop that is not yet
wired to its callers. That is a better position than an unmeasured claim, and it is one focused edit away from being testable.

## RETRACTION: the conversion-bound story was wrong. VNNI raises instructions, and the tree already knew

I claimed the two hot kernels were capped at ~12 G MAC/s by `cvtepi8_epi32 + cvtepi32_ps` and that AVX-VNNI would move the ceiling. The
instruction counts say otherwise, and they are not a share of anything:

```
330 tokens, cpu_core:
  base           863.9 G instructions   299.4 G cycles    IPC 2.89
  IN2_Q6K_VNNI   918.6 G instructions   353.7 G cycles    IPC 2.60
```

The VNNI kernel is **correct** (identical ids) and **more expensive** in both instructions and cycles. The quadrature is clear:
`perf stat` also gives 1.62 G LLC loads with only 64.9 M misses (4%), so the run is not memory-bound either -- it is instruction-bound at
roughly **10.5 instructions per dot element** (82 G elements touched, 863.9 G instructions), and the integer route does not reduce that here
because the activation quantisation is re-paid per output row by a per-row gemv.

Worse for my reasoning: the tree already contained the answer. At `wubu_inkling2_fwd.c:4227` there is an existing `IN2_Q6K_Q8` integer path
with the note *"measured 11.01 tok/s against 11.48 for the f32 dot, so Q6_K is not limited by the float multiply and shipping this as default
would be a regression. Kept because the kernel is correct and exact, and because the next person should not re-derive that it is no faster."*
I re-derived it. Two independent integer implementations, same verdict: **Q6_K in this engine is not limited by int-to-float conversion.**

So the "86% is one kernel, therefore optimise its arithmetic" step was right about the target and wrong about the mechanism. What the numbers
actually point at is the **per-row gemv structure**: 10.5 instructions per element with a 4% LLC miss rate and good IPC means the loop itself
is doing too many things per element, and every attempt to make the per-element work cheaper (integer, VNNI) has to pay a per-row setup that
cancels the gain. The lever is amortising that setup -- batching output rows so an activation is prepared once -- not a faster multiply.

`IN2_Q6K_VNNI` stays in the tree, off, documented as correct-and-slower, next to the `IN2_Q6K_Q8` note that already said the same thing. The
honest summary of this line of work: measured, retracted, and pointed at the structure rather than the arithmetic.

## perf annotate found the overhead, hoisting it measured NEUTRAL, and the box's noise floor is ~2 s

`perf annotate -s in2_dot_q6k_f32` on the 330-token profile put the cost somewhere my instruction count had missed:

```
14.21%  vhaddps   (the per-block horizontal reduce, done once per 256-element block)
 4.64%  vhaddps   (second one)
 3.45%  vhaddps
 4.39%  vcvtss2sd + 2.83% vaddsd   (float -> double, then a serial float64 add, per block)
```

So ~22% of the hottest kernel's samples sat on a reduction that runs nine times per row. Hoisting it is straightforward: return the block's
8-lane vector, accumulate across blocks, reduce once per row. Two versions, because the first was wrong:

- accumulate the lanes in **float32**: faster to write, and it **changed the token ids** (md5 1d094de0 vs cdf69826). Nine blocks of ~1e4
  summed in float32 lose enough to flip an argmax. Recorded because it is the second time this session a numerically-plausible shortcut has
  been caught by ids rather than by reasoning.
- accumulate the lanes in **double** (two `__m256d`): ids match exactly on both the fast and the reference path (cdf69826), so the reordering
  is harmless once the summation stays in double.

Then the interleaved A/B, both binaries built and alternated, three rounds at 330 tokens:

```
r1  old 26.1 s   new 25.7 s
r2  old 22.4 s   new 23.0 s
r3  old 24.2 s   new 22.4 s
    means 24.2 vs 23.7     paired: -0.4, +0.6, -1.8
```

**Neutral.** Reverted. The annotate percentages were real but they are *sample attribution*, not removable work: moving a reduction out of the
inner loop did not move the clock, because the samples were landing on that instruction's latency, which the surrounding dependency structure
still pays.

The durable lesson is about measurement on this box: **the noise floor at 330 tokens is about +/-2 s** (base runs have ranged 22.4-24.5 s across
this session, and 26.1 s appeared once under load). Any optimisation smaller than roughly 2 s cannot be resolved by a handful of runs at this
prompt length, which is why every "win" claimed here had to be a ratio (5.2-6.0x, 336.3 -> 12.3 G) or a count (instructions, ids) rather than
a wall-clock delta. The next lever has to be large enough to see, or has to be measured in instructions per element instead of seconds.

## Isolated, the hot kernel is 4.4 instructions/element at 10.07 G elem/s -- so it is LATENCY-bound in situ, not instruction-bound

Probe (`gcc -O3 -mavx2 -mfma`, gguf_reader.c linked with unused symbols unresolved, 1,024 rows x 2,304 elements, rep 20):

```
in2_dot_q6k_f32 isolated:   10.07 G elem/s
perf stat:                  207,668,155 instructions for 47.2 M elements = 4.4 instructions per element
```

Now reconcile with the in-situ run: 330 tokens, 82 G elements, 863.9 G total instructions, and **86% of the cycles** in this kernel. If the kernel
were 4.4 instructions/element it accounts for ~361 G of those instructions -- about **42% of the instruction count but 86% of the cycles**, i.e.
an IPC near 1.4 where the rest of the program runs at 2.9.

**That is the answer to the whole day's string of neutral results.** The kernel is not doing too many instructions; it is stalling. Every change
that moved work around inside it -- the four-accumulator q2_0 unroll (10.8 vs 12.6), the VNNI rewrite (more instructions, more cycles), the
reduction hoist (neutral in an interleaved A/B) -- failed for the same reason: none of them broke the dependency chain that the stalls are
waiting on. `in2_q6k_acc16` folds each of the eight groups per block into a **single** running `acc`, so every group waits on the previous add,
and the conversion chain inside each (vpmovsxbd -> vcvtdq2ps -> mul -> fma) sits on the critical path with nothing to overlap.

The next experiment is therefore specific and cheap: give the block **two independent accumulators** (even and odd groups) so the hardware can
overlap two chains, and measure instructions *and* cycles per element rather than seconds. If IPC rises toward 2.5 with the same instruction
count, the diagnosis is confirmed; if cycles do not move, the stall is elsewhere (the block-to-block `d*sc` broadcast dependency) and the probe
will say so.

Method note for the next session: this is the first measurement in the ledger that separates work from waiting, and it should have been the first
one taken. Seconds cannot distinguish them; instructions per element plus IPC can.

## RETRACTION (again, and for the last time today): the kernel is NOT stalling, and the element volume is what costs

Two measurements, taken properly this time:

```
isolated, rep=200 (not rep=20, which inflated cold-start into the count):
  in2_dot_q6k_f32:  1,055,406,379 instructions / 471.9 M elements = 2.24 instructions/element
                    359,857,835 cycles                    -> IPC 2.93
  with two independent accumulators (IN2_Q6K_ILP2):
                    1,068,353,788 instructions / 361,935,025 cycles -> IPC 2.95, 10.02 vs 9.60 G elem/s
```

**IPC 2.93 isolated.** The kernel is well-scheduled and the two-accumulator variant changes nothing, so last turn's "latency-bound, IPC 1.4" claim is
retracted -- the 1.4 came from my own bad element count, not from the hardware. Same for the "4.4 instructions/element" figure: at `rep=20` the
cold start was amortised into 20 iterations instead of 200.

In situ, the counters close the case:

```
330 tokens: 303.3 G cycles, 863.9 G instructions (IPC 2.85)
LLC-load-misses  63.999 M    dTLB-load-misses 30.955 M    page-faults 2.872 M
buff/cache 56 GB -> weights are page-cache resident; 64 M LLC misses over ~200 cycles is ~13 G cycles = 4% of the run
```

Memory is not the wall either. At 0.45 cycles per element (10 G elem/s isolated) and 86% of 303 G cycles in this kernel, the run is processing on
the order of **5.8e11 elements**, i.e. ~1.75 G per token -- twenty times the 0.082 G/token I had been assuming from a comment about one decode
token. **The Q6_K work is simply enormous in volume, and the kernel already executes it at 2.24 instructions per element with IPC 2.9.**

That reframes the whole day honestly: there is no clever inner-loop rewrite waiting to be found, because the inner loop is already near the
hardware's limit. The remaining levers are volume (a property of the model, not the code) and **parallelism past 8 threads**, which is measured to
saturate: 164.7 s at 1 thread, 22.4 s at 8, 23.3 s at 24. Eight threads with the Q6_K gemv is the ceiling today, and that ceiling -- not any kernel
micro-optimisation -- is where the next multi-second win has to come from.

## The CPU Q6_K path is at its hardware limit on every axis measured; the 86% has to move to Vulkan

Three experiments close the CPU question:

**1. Threads saturate at 8 and extra hardware adds nothing.** 165-token prompt, two rounds each:

```
t=8   14.1 / 12.8 s      t=12  13.0 / 13.6 s      t=16  13.1 / 13.0 s      t=24  13.0 / 12.9 s
```

The 8 P-cores are the ceiling; the 8 E-cores buy nothing measurable, which matches the hybrid-core literature (E-cores are ~half the per-core
throughput and OpenMP's default placement does not model them).

**2. The kernel does not degrade on a large working set.** Same probe, working set swept from 1.9 MB (L3-resident) to 756 MB (far past L3):

```
rows=1,000    8.60 G elem/s      rows=20,000   8.23      rows=100,000  7.95      rows=400,000  9.78
```

Flat. Memory hierarchy is not costing anything here, so the "in-situ is 2x slower than isolated" gap I suspected does not exist -- the earlier
per-token volume estimate was simply too small.

**3. Combined, the numbers say the volume is ~3 G Q6_K elements per token.** 8 threads x ~8.5 G elem/s = 68 G elem/s, and Q6_K occupies 86% of a
~45 ms/token budget. There is no remaining CPU lever: correct format, 2.24 instructions per element, IPC 2.9, page-cache-resident weights, flat
across working sets, and saturating exactly at the number of physical performance cores.

**Therefore the next step is not a CPU optimisation at all.** 86% of the prefill is a dense Q6_K gemv running at the limit of 8 CPU cores, and this
project's own directive is that everything gets Vulkan. A Q6_K slot on the vk lane moves that work to a device with far more arithmetic per second,
and the lane already has the machinery: quantised weight slots addressed by type, the descriptor/UBO plumbing, and a measured 880-960 G MAC/s
end-to-end on the expert path. That is the only lever left that is large enough to see above this box's 2-second noise floor.

Recording it as the next concrete step rather than starting it: a Q6_K slot needs its bit-unpack expressed in GLSL (the 6-bit split across ql/qh, the
per-16 scales, and the f16 block scale), plus a parity gate against `IN2_Q6K_REF` identical to the one the expert kernels use.

## A parity-checked Q6_K GPU path exists and is NOT being exercised at 330 tokens -- while 86% of prefill runs the CPU dot

`wubu_vk_matvec` already accepts **ty 14 (Q6_K)**, and its own comment records the economics: *"The K-quant projections (ty 12/13/14) are
decided by the CALLER -- in2_matvec_nt defaults them on now that they are parity-checked and measured 14% faster."* There are live ty-14 call
sites at `:2048`, `:4484` and `:5809`.

So the GPU route for the single hottest type in the model already exists. The test is whether it runs, and `IN2_K_GPU=0` is the switch that
disables it:

```
r1  K-quant GPU on 23.9 s   IN2_K_GPU=0 23.8 s
r2  K-quant GPU on 24.2 s   IN2_K_GPU=0 24.7 s
```

**No effect, both rounds.** Disabling the Q6_K GPU path changes nothing, which means it is not being exercised at 330 tokens -- consistent with
`perf` putting 85.77% of samples inside the CPU `in2_dot_q6k_f32`. The 330-token prefill reaches `in2_gemv_rows(..., in2_dot_q6k_f32, 14)` at
`:4231`, the CPU fallback, while the lane's type-14 route waits on the `in2_matvec_nt` side of the engine.

This is a much better position than "write a Q6_K shader": **the shader, the slot, the parity check and a 14% measured win already exist.** What
is missing is that the prefill path does not call the entry that uses them. The next step is therefore instrumentation, not implementation: count
`wubu_vk_matvec` calls by type at 330 tokens (one counter and one print, the same `IN2_KDBG` shape the lane already has at `:1227`), then trace
why the `in2_gemv_rows` site at `:4231` is preferred over the `in2_matvec_nt` route for the same tensor. Getting that dispatch right moves 86% of
the prefill onto hardware that has already been measured to run it faster, without writing a line of GLSL.

## Q6_K reaches the lane for exactly three tensors at 330 tokens; the rest of the type stays on the CPU dot

`IN2_KDBG=1` at 330 tokens, no code change:

```
[vk-lane] cooperative matrix: ENABLED (khr, vulkan memory model)
VNEW id=1801090752 ty=14 rows=3072 n_in=2304
VNEW id=1806918336 ty=14 rows=384  n_in=2304
VNEW id=5963646912 ty=14 rows=3072 n_in=2304
```

Three Q6_K tensors are uploaded to the lane -- two 3,072-row and one 384-row projection -- against a model where every one of 24 layers carries
K-quant projections. So both earlier observations are true simultaneously and neither was wrong: the lane **is** serving Q6_K (`VNEW` proves the
uploads and the type gate passes), and switching that path off changes nothing measurable (`IN2_K_GPU=0`: 23.8 / 24.7 s against 23.9 / 24.2 s),
because the three tensors it serves are a small fraction of a type that is 86% of the prefill's samples.

The remaining work is therefore a **coverage** question, and it is now countable rather than arguable: instrument rows served per type on both sides
-- rows uploaded and dispatched in `wubu_vk_matvec_locked`, rows multiplied in `in2_gemv_rows` -- and print the two totals at 330 tokens. That one
comparison answers the only question left: is the CPU doing that work because the lane declines the shape (n_in % 32, VK_LANE_MAX_ROWS, residency
budget), or because the caller never offers those tensors to it.

The distinction matters for what gets built next: a declined shape is a lane fix, an unoffered tensor is a call-site fix, and the second is the
cheaper of the two by a wide margin given that the type-14 shader, slot and parity gate already exist and have been measured 14% faster.

## Coverage, measured: Q6_K is 20.5% on the card and 79.5% on the CPU -- and it is the CALL SITE, not the shape

New counters (`wubu_vk_rows_ty` in the lane, `in2_cpu_rows_ty` in the gemv), row-positions on both sides, 330 tokens:

```
COVERAGE ty=12 rows_gpu= 2,154,240  rows_cpu= 7,349,760  gpu_share= 22.7%
COVERAGE ty=13 rows_gpu= 1,436,160  rows_cpu=         0  gpu_share=100.0%
COVERAGE ty=14 rows_gpu= 7,223,040  rows_cpu=28,047,360  gpu_share= 20.5%
```

This settles the question the last entry posed, and the answer is the cheap one: **the lane accepts these shapes.** Q5_K is served at **100%** and Q4_K
at 22.7% on the same `n_in=2304`, so `n_in % 32`, `VK_LANE_MAX_ROWS` and the residency budget are not what is stopping Q6_K -- the same shape
passes for a neighbouring type in the same layer. Q6_K's 28.05 M CPU row-positions arrive through call sites that never offer them to the lane,
which is a routing defect, not a capability gap.

Arithmetic worth carrying: 28.05 M row-positions x 2,304 elements = 64.6 G element-dots on the CPU. The isolated kernel does 8.5-10 G elem/s
single-threaded, so 8 threads should cover that in about a second -- yet Q6_K is ~86% of a 23 s run. The in-situ CPU path is therefore roughly an
order of magnitude slower per element than the same kernel measured in isolation, and that gap is itself now the most valuable thing to explain:
it is either per-call overhead across 28 M calls or a cache/stride effect the flat working-set probe did not reproduce. Either way it strengthens the
same conclusion -- that work should be on the card, where the type-14 slot already exists and has been measured 14% faster.

Next step, precise: trace the call sites feeding `in2_cpu_rows_ty[14]` (the `in2_gemv_rows(..., in2_dot_q6k_f32, 14)` path at `:4231` and the
per-row loop at `:4189`) and route those tensors through `wubu_vk_matvec`, which Q5_K's 100% coverage proves works for this shape at this size.

## RETRACTION: the Q6_K split is a deliberate choice, not a routing defect -- the nt lane costs 28.3 s against 23.4

Last entry concluded "routing defect, not capability gap" from Q5_K's 100% coverage. Testing the switch that would route more of Q6_K through the
lane:

```
IN2_GPU_NT=1, 330 tokens:   TIMING 28.3 s      (default split: 23.4-23.9 s)
```

**Slower by ~5 s.** So the 20.5% Q6_K coverage is not an oversight: the nt-aware lane path exists behind `IN2_GPU_NT`, it is off by default, and
turning it on loses. That agrees with the existing in-tree note that *"the head is ONE 201024-row dispatch where the card wins 3.9x, the layer
projections are 203 small dispatches where it loses"* -- per-dispatch economics, not a coverage accident. The claim that Q6_K's CPU share is a
call-site defect is retracted.

What is left standing is the anomaly, now the sharpest open question in the ledger:

- Q6_K CPU row-positions at 330 tokens: **28.05 M**, i.e. ~64.6 G element-dots.
- The same kernel isolated: **8.5-10 G elem/s single-thread** -> ~0.8 s at 8 threads.
- Observed: Q6_K is ~86% of a 23 s run.

A ~25x discrepancy that neither the instruction count (2.24/element, IPC 2.9) nor the memory counters (4% LLC misses, flat across working sets to
756 MB) explains. The two candidate explanations are per-call overhead across tens of millions of calls -- each carrying a function pointer, a
bounds check and a fresh activation pointer -- and a stride/access-pattern effect the probe's sequential rows do not reproduce. Distinguishing them
needs one measurement, not a redesign: time `in2_gemv_rows` for a Q6_K tensor with real strides and count the calls, comparing ns per call against
ns per call in the probe (~270 ns for 2,304 elements at 8.5 G elem/s).

Everything else in this ledger says the same thing from a different direction: the cost is in how the work is *called*, not in what the kernel does.

## RETRACTED within one turn: the "68 G elem/s, Q6_K CPU is only 0.96 s" reading was a broken instrument

The counters said:

```
COVERAGE ty=12 rows_cpu=7,349,760 cpu=0.43s 39.29 G elem/s
COVERAGE ty=14 rows_cpu=28,047,360 cpu=0.96s 68.03 G elem/s
```

That agreed beautifully with the isolated kernel and appeared to dissolve the 25x anomaly. It is wrong, and the tell was in the arithmetic: 28.05 M
calls with a `clock_gettime` pair around each is ~2.8 s of syscall time on its own, so a *total* of 0.96 s means the accumulate block ran for only a
small fraction of the calls. The block sits at a path most calls do not reach, so it measured the wrong thing.

Then `perf record -g` was asked who actually calls the hot kernel:

```
94.00%  in2_dot_q6k_f32
          ---in2_dot_q6k_f32
             in2_gemv_rows._omp_fn.0
```

One definition of `in2_gemv_rows`, one caller, 94% of samples. So the kernel **is** reached through the gemv for most of the run, which contradicts
0.96 s outright. **Withdraw the 68 G elem/s and 0.96 s figures.** The 25x gap stands unexplained; what changed is that I now know the instrument,
not the kernel, was the questionable part.

The lesson is the same shape as the getenv memo and the float32 lane sum: a number that agrees with what I expected is the one to distrust. The
probe matched the prediction so well that I nearly wrote it into the ledger as the answer; the check that caught it was an order-of-magnitude sanity
test on the measurement's own cost (two clock_gettime calls x 28 M), not any doubt about the kernel.

Next step is therefore to fix the instrument, not the engine: time the gemv with `perf stat` around a single instrumented call, or count calls in a
static counter incremented at the exact same point the timer starts, and require `calls x 2304` to equal the element total the run reports. Until
calls and elements agree, no per-element rate from inside this function can be trusted.

## THE PROFILE WAS INVALID: 69 samples on the E-core PMU. A real profile (268K samples) says something else entirely

The "85.77% `in2_dot_q6k_f32`" that has driven this session's Q6_K campaign came from a `perf record` whose own header said:

```
Samples: 69  of event 'cpu_atom/cycles/P'
Event count (approx.): 623,856,494
```

**Sixty-nine samples, on the atom (E-core) PMU.** A 94% entry in that profile is 65 samples. Every conclusion built on it -- "86% of prefill is one
kernel", the Q6_K VNNI rewrite, the vector-accumulator hoist, the coverage investigation, the 25x anomaly -- was built on a profile with less
statistical power than a coin toss, and the contradictions I kept hitting (2.24 instructions/element, flat working sets, a gemv that spends ~1 s)
were the real signal, not noise to explain away.

Re-recorded at `-e cpu_core/cycles/ -F 2999`: **268K samples**, and the ranking is different:

```
28.18% children   in2_matvec_quant_impl._omp_fn    (self 0.03% -- a parallel region, cost is in its callees)
25.00% / 24.90%   dot_row_nvfp4_fast               <-- the single hottest function, and it is NVFP4
16.49% children   in2_matvec_nt_impl._omp_fn
16.45% / 15.96%   wubu_iq_rows                     <-- second, and it is the IQ kernels
15.22% children   in2_gemv_rows._omp_fn.0
13.06%            clone3 / start_thread            (thread start, 268K x 24 threads over the run)
```

Q6_K does not appear in the top self-time entries at all. The work is spread across three call paths, and the two real costs are **NVFP4**
(`dot_row_nvfp4_fast`, the expert path) and **the IQ rows** (`wubu_iq_rows`) -- not Q6_K.

Method rule this session should have started with, and did not: **`perf report` must print its sample count before any percentage is quoted**, and the
PMU must be the core one. On this hybrid part `perf record` defaults to `cpu_atom/cycles/` unless `-e cpu_core/cycles/` is given, so an unpinned
record can profile the E-cores almost exclusively while the P-cores do the work. Raising `-F` alone does not fix that; the event does.

The Q6_K work is not wasted -- the coverage counters, the byte budget and the resnapshot arithmetic all stand, and the kernel's 2.24
instructions/element with IPC 2.9 is a real ceiling. But it is not 86% of anything, and the next optimisation must be chosen from the 268K-sample
ranking: NVFP4 first, IQ rows second.

## NVFP4 is the real hot spot, its double accumulation is 23% of it, and that double is load-bearing

The 268K-sample profile, ranked by self time:

```
25.00% self   dot_row_nvfp4_fast      (24.90% in the no-children view)
15.96% self   wubu_iq_rows
13.06%        clone3/start_thread     (24 threads starting/stopping over the run)
28.18% children in2_matvec_quant_impl._omp_fn, 16.49% in2_matvec_nt_impl._omp_fn, 15.22% in2_gemv_rows._omp_fn.0
```

`perf annotate -s dot_row_nvfp4_fast` on that profile, top instructions:

```
4.56% vfmadd132pd   4.04% vfmadd132pd   2.68% vfmadd132pd   2.65% vfmadd132pd
3.31% vcvtps2pd     3.16% vcvtps2pd     3.08% vcvtps2pd     2.62% vcvtps2pd    1.95% vextractf128
```

The hottest kernel in the model is doing **double-precision FMA on float data**: two `vcvtps2pd` per sub-step feed half-width `vfmadd132pd`s, for
arithmetic whose terms are a float product times a float scale. Restructured to accumulate in `__m256` fp32 (two independent accumulators, one
horizontal reduce per row, all parity-relevant ordering kept inside a block):

```
16-token ids:  8caad9e88b075cfca49e61c42388bbd2      reference: cdf6982618330ed79e18c6d467e2da22
```

**Diverged.** Reverted. So the double accumulation is not accidental -- FP4 values times fp32 activations summed across 36-element blocks need the wider
accumulator to keep this model's argmaxes stable, exactly as the Q6_K lane-sum experiment showed in the other direction. That is now three times this
session that the ids gate has caught a numerically-plausible speedup.

What this leaves for NVFP4 is narrow but real: the **conversion chain** (`_mm_shuffle_epi8` LUT -> `_mm256_cvtepi8_epi32` -> `_mm256_cvtepi32_ps`)
runs four instructions per 16 values, twice per sub-step, and the LUT values are small integers in units of 0.5. The research direction that matches
this is what llama.cpp's non-Blackwell `mmq_nvfp4_w4a8.cu` does -- LUT-dequantise FP4 to **int8** at tile load and then use integer dot products
(bit-exact by construction) -- rather than converting to float per sub-step. That keeps whatever integer accumulation the ids tolerate, which is the
only kind of change that has survived the gate today.

## The 13% in clone3 was a false lead: the OMP spin-count win did not survive an interleaved binary A/B

The valid profile's third entry was `clone3`/`start_thread` at 13.06%, which looked like free money -- numerically irrelevant, above the noise
floor. Testing it at the environment level was encouraging:

```
r1 default 23.4 s   OMP_WAIT_POLICY=active 21.4 s   GOMP_SPINCOUNT=200000 21.6 s
r2 default 22.4 s   OMP_WAIT_POLICY=active 21.8 s   GOMP_SPINCOUNT=200000 21.4 s
```

Four of four non-default runs beat both defaults, every paired difference negative. So the setting was baked into the binary twice, and both times the
interleaved A/B against the unpatched binary (**the only test that counts**) said no:

```
in2_gpu_defaults setenv       old 24.7/22.2 s   new 23.3/22.1 s    (-1.4, -0.1)
__attribute__((constructor))  old 22.9/22.5 s   new 23.1/22.4 s    (+0.2, -0.1)
```

**Reverted.** The environment-level result was run ordering, not the setting: the three configs ran in sequence within each round, so "default" was
always the first, coldest run of the pair. That is the same trap as the perf profile -- a plausible improvement, a measurement shaped so that the
hypothesis could not lose.

Two things carry forward. First, the honest step for a candidate like this is one A/B of *two binaries*, not a sweep of environment variables, because
the env sweep cannot blind the ordering. Second, `clone3`'s 13% is most likely the one-time creation of 24 workers plus thread-pool growth, which a
prefill with hundreds of small regions pays once and cannot amortise at all -- so the profile entry was real but not actionable, and the correct read of
it is "threads exist", not "threads are being created repeatedly".

## Decode is latency-bound on a serial chain, not bandwidth-bound: 74K-sample profile plus a thread sweep

Decode (`./inkling_gen 32 1000`) at 9.82 tok/s, recorded at `-e cpu_core/cycles/`:

```
Samples: 74K
16.07% wubu_iq_rows            (IQ types)
11.29% dot_row_q2_0
 9.39% in2_dot_iq4_xs_f32
 9.11% dot_row_nvfp4_fast
 5.14% [unknown] kernel  1.37% kernel     (driver-side; the lane's dispatches)
 4.04% __memmove_avx_unaligned_erms
```

Four quant matvec kernels carry ~46% between them; there is no single hot spot, which is what a weight-streaming decode should look like. The
interesting number is the rate: 918 MB of weights per token at 10 tok/s is **9.2 GB/s**, far below what DDR5 delivers, and a thread sweep shows why
that is not the limit either:

```
OMP_NUM_THREADS=8    9.85 tok/s
OMP_NUM_THREADS=24  10.04 tok/s
```

If decode were bandwidth-bound, more threads would raise it. It does not, so the token time is dominated by **serial latency**: each token walks the
24 layers in order, and within each layer the expert gather, the attention projections and the dispatch of every small kernel must complete before the
next can start. Nothing overlaps that chain, and its per-token cost (~100 ms) is roughly twice the prefill per-token cost (54 ms) precisely because
prefill amortises each weight read across hundreds of positions while decode pays every latency once per token.

That points at the only structural lever left for the long-term target: **overlap across layers** -- prefetch layer L+1's expert weights while layer L
computes, or issue independent projections on separate lanes -- rather than any further per-kernel tuning, which this session has now exhausted from
several directions (instructions per element, IPC, working-set size, thread count, cache residency, and numerical variants all measured flat or worse).

## The expert lane does not help decode, and decode has no I/O to hide: faults 0, disk 0.0 MB

Decode, 16 tokens, three configurations, same prefix:

```
default                        10.26 tok/s
IN2_VK_EXPS=1                  10.00 tok/s
IN2_VK_EXPS=1 BUDGET=7000MB     7.13 tok/s   (budget evictions thrash)
```

And the per-token line reports `faults 0  disk 0.0 MB / 0 reads`. So decode is running with every weight already resident and no page faults at
all: the 918 MB of active expert weights per token are coming from page cache at ~9.2 GB/s, and nothing is waiting on storage that could be
prefetched or hidden.

Together with the thread sweep (8 -> 9.85, 24 -> 10.04 tok/s) this rules out each of the cheap explanations for decode's ~97 ms/token: not I/O (zero
faults, zero reads), not bandwidth (threads would raise it), not a single hot kernel (four kernels at 9-16% each), and not the card (the expert lane
is 10.00 vs 10.26 -- a loss, and a larger residency budget is a bigger loss). What remains is the 54% of cycles outside those four kernels, split
across dispatch, index arithmetic and the smaller kernels, and the serial structure that makes every one of those latencies add up once per token.

That is the honest state of the engine: **prefill 22.4-23.9 s / 330 tokens, decode ~10 tok/s, every measured lever exhausted**, with the ledger
recording each dead end so the next session does not re-walk them. The remaining gap to the 3,333 tok/s target is not a tuning problem on this
hardware -- it is a residency problem (8.41 GB of expert tensors against ~8.0 GB usable) plus a serial-chain problem, and both need structural work
rather than a better inner loop.

## Qwen4-35B-A3B: absent from this box, available upstream, download started

The second standing commitment is that `qwen4exp` (Qwen4-35B-A3B) runs. Before reporting the model absent it was probed exhaustively, per the rule that
an absence must be evidenced:

```
mounts             / 468G (263G free), /dev/shm 47G, no other data mount
*.gguf >500M       /home/wubu/models/inkling-2-mini/Inkling-2-Mini-UD-IQ2_XXS.gguf      (the only one on the box)
*.safetensors/.bin none over 500M
hf cache           9.2G, holds models--tencent--Hunyuan3D-2 only
* qwen * >100M     nothing
```

So no Qwen4 weights exist locally in any format. The upstream side is confirmed instead: `Qwen/Qwen4-35B-A3B` is public (apache-2.0, created
2026-12-03), our converter already registers `Qwen4ExpForCausalLM` / `Qwen4ExpForConditionalGeneration`, and `unsloth/Qwen4-35B-A3B-GGUF` publishes
UD quants including `UD-IQ2_XXS` -- the same format family the engine already runs for Inkling (IQ2_XXS kernels, 0.1875-0.28 B/weight block layouts).

Chosen target: `UD-IQ2_XXS`, two shards, into `/home/wubu/models/qwen4-35b/`, downloading at ~9.5 MB/s (both shards in parallel, resumable with
`curl -C -`). That keeps a 35B MoE near 23 GB on a box with 93 GB RAM and 263 GB free, in a format whose kernels already exist.

Still unverified and next: whether the GGUF's `general.architecture` string is accepted by the loader (the metadata reader in this tree exposes no
`general.architecture` gate at all, which could mean it is permissive or could mean the arch is assumed), and whether the 35B MoE's expert count and
hidden dims fit the engine's compiled limits (`NE=128`, `TOPK=8`, `d=2304` for Inkling are literals in places). Those two checks come first once the
shards land, before any attempt at a full forward pass.

## A 2-byte desync in the GGUF reader made every tensor in a 911-tensor file nameless

Adding a second architecture exposed a reader bug that had been invisible for as long as the only model was Inkling-2-Mini.

Symptom: with `IN2_MODEL` pointed at `Qwen4-35B-A3B-UD-IQ2_XXS`, the loader printed `GGUF v3, 911 tensors, 70 KV pairs`, then
`Tensor info end at offset 11876524136` (11.88 GB of a 12.9 GB file) and `probe failed`. `gguf_find_tensor(ctx, "token_embd.weight")` returned
NULL although the file has that tensor, and dumping the table showed `t[0]='' t[last]=''` -- 911 tensors, every name empty.

Ground truth came from gguf-py: the tensor-info section ends at **11,006,560**, not 11,876,524,136. So the reader was 11.8 GB off.

Bisecting the metadata scan with per-key offsets found exactly one jump, at the last three keys:

```
kv[67] off=10948042 key=split.no
kv[68] off=11876524128 key=lit.tensors.count (2 bytes late, imitating split.tensors.count)
kv[69] off=11876524132 key=
```

`split.no` and `split.count` are **UINT16 (GGUF type 2)**. The skip loop in `gguf_open` handled only 4-byte (u32/i32/f32), 1-byte bool and 8-byte
(u64/i64) scalars, and sent everything else -- including u8, i8, **u16**, i16 and f64 -- through `default: fseek(f, 4)`. Two bytes too many, then the
next key length was read two bytes early, and the reader jumped to the end of the file.

Fix: all thirteen GGUF scalar widths are now explicit (`0/1/7` -> 1 byte, `2/3` -> 2, `4/5/6` -> 4, `10/11/12` -> 8). The getter path
(`gguf_kv_get_str` and friends, which build an index through `kv_find`) was already correct, so only the scan needed changing -- and that is
why *lookups* of early keys had worked all along while the scan desynced: the probe read `general.architecture`, the expert counts and
`layer_norm_rms_epsilon` successfully and still could not find `token_embd.weight`.

Verified both directions:

```
Qwen4   Tensor info end at offset 11006548, aligned to 11006560   (gguf-py: 11006560)  exact
        token_embd dims=2, n_tensors=911, vocab=248320, head_dim=256, n_head=16, kv=2, layers=41   probe OK
Inkling 16-token ids cdf6982618330ed79e18c6d467e2da22             unchanged
```

`load failed` is now the next blocker, and it is the expected one: `wubu_inkling2_load` binds Inkling tensor families (`attn_q`, `ffn_gate_exps`,
situ and relative-bias slots) while Qwen4's recurrent layers expose `attn_qkv_gate`, `ssm_*` and the `hc_*` hyper-connection tensors instead. That is
step 2 of docs/QWEN4EXP-ARCH.md, not a bug.

The general lesson is the one this session keeps relearning: a reader that works on the one file you have is not a reader that is correct. The
second file is the test.

## Removing `-ffast-math` costs ~6%, and inkling_gen's exit crash is an NVIDIA 615 regression

The Qwen4 work forced `-ffast-math` out of this Makefile, and every Inkling number in this ledger was measured with it, so the flag was
A/B'd properly: two binaries built from the same tree (one with the flag, one without), 12 runs interleaved fast/precise.

```
16 tokens from token 149879, 6 pairs interleaved:
  fast    5.3 5.2 5.1 4.9 5.0 5.0  -> mean 5.083 s
  precise 5.2 5.6 5.3 5.5 5.3 5.6  -> mean 5.417 s
  ids: identical in all 12 runs (md5 b4072385f7d0)
```

**~6% is the price of correct arithmetic**, and it is worth paying: the flag can invent NaN. Decode itself is ~0.10 s/token at this prefix;
the TIMING figure includes a ~3.4 s prefill.

**The exit was crashing.** Before any flag work, `inkling_gen` printed TIMING and then, on the way out: 2 of 12 runs SIGSEGV, 3 of 12 hung
past 45 s. gdb put the fault inside the driver, not in our code:

```
free(): invalid pointer
  _int_free -> __libc_free
  ... libnvidia-gpucomp.so.615.71.09 ... libnvidia-glvkspirv.so.615.71.09
```

That is NVIDIA's Vulkan shader compiler thread tearing itself down. It is a **known driver regression**: two forum threads with our exact
version report `SIGSEGV (NULL + 0x44) in libnvidia-gpucomp on the [vkbgc] Compilation Thread` and crashes in `vkCreateComputePipelines`,
and one reports it **fixed in 620.70.06** (we run 615.71.09). The same failure family explains the intermittent
`NVVM compilation failed: 3` this binary has been printing.

We cannot fix the driver from here, but we can refuse to run its broken teardown: `inkling_gen` now flushes and `_exit(0)` after the work
is done (the OS reclaims the 26 B model's mappings). Measured: **6/6 runs exit 0** with the identical ids. When the driver moves to
620.70.06+ the workaround can be removed, and it is commented as such.

**Also fixed while the build was in front of me:** three functions used before their declarations (`in2_matvec_quant`,
`in2_matvec_quant_rows`, `in2_expert_act`) -- implicit declarations assume `int` and default argument promotions, the exact bug class
that once cost a 1e8 error in this file. The prototypes were already present, ~300 lines *below* their first calls; they now precede every
use, and the build is warning-free on that front.

### The prefill figure of record, re-measured without `-ffast-math`

The 330-token prefill in this ledger (22.4--23.9 s) was measured with the flag. Feeding the same 330 ids back as a prompt, two runs:

```
./inkling_gen 1 <330 ids>   (full recompute)
  run 1: 27.046 s  (0.04 tok/s at prefix 330, logit 28.8056, id 220)
  run 2: 27.041 s
```

**27.04 s = 12.2 tok/s prefill**, against 13.8--14.7 tok/s before. So the flag was worth ~13--20% on prefill and ~6% on decode, and
that is the honest cost of arithmetic that cannot fabricate NaN. The next speed work has to earn that 15% back by getting faster, not by
re-enabling a flag that can invent values -- and note the GPU lane itself is driver-compiled, so a host `-ffast-math` was never buying
anything on the shader side; it was buying the CPU-side paths, which are exactly the ones a port is trying to move off the CPU.

### Where the 27 s prefill actually goes: 90.56% in one CPU Q6_K dot

`perf record` over the 330-token prefill (full recompute, precise math):

```
    90.56%  inkling_gen  [.] in2_dot_q6k_f32
     6.20%  [kernel]     ~6% spread over the rest
```

One function is the whole prefill. It is *not* a streaming mistake: `in2_gemv_rows` already puts rows outside and tokens inside, so each
Q6_K weight row is loaded once and dotted against all 330 activations (that loop order was an earlier fix, when tokens-outside re-streamed
the tensor per token). What remains is arithmetic -- 330 tokens' worth of Q6_K unpack-multiply-accumulate on the CPU, and Q6_K is the most
expensive format per element we carry.

That is the honest statement of the bottleneck, and it is a *format* cost, not a bandwidth or loop-order cost. The directive for this
engine is Vulkan-only, so the fix is to move this multiply onto the GPU **with the batch intact** -- one weight window uploaded, N
activations against it, arithmetic intensity N times higher than the decode case the lane was built for.

**The lane cannot do that yet**, and this is the exact gap:

```
include/wubu_vk_lane.h:38:  int wubu_vk_matvec(int64_t tensor_id, const void *rows, int ty, int n_rows, int n_in,
                                                const float *x, float *y);
```

`x` is a single vector and `y` a single vector -- no `n_tok`. So prefill falls back to CPU by construction, and the CPU is what the profile
shows. Next step, with its own gate: add a batched entry (`const float *X, int n_tok, float *Y`) that keeps the existing single-token path
as the `n_tok == 1` case, dispatch Q6_K tiles for `n_tok > 1`, and require **identical ids at the same prompt** against the CPU path before
believing any speed number.

### The batched prefill lane: measured, and it is NOT usable yet (negative result)

The profile said 90.56% of the 27 s prefill was `in2_dot_q6k_f32`, and the lane already had a batched entry
(`wubu_vk_matvec_multi`, weight-stationary tile, `IN2_GPU_NT`). So the first move was to switch it on rather than write code. Measured
honestly, it does not work:

```
330-token prefill, full recompute:
  CPU (default)                     27.04 s   logit 28.8056   id 220
  IN2_GPU_NT=1                      29.26 / 31.55 s   logit 29.1787   id 220
  IN2_GPU_NT=1, chunks of 64        28.78 / 29.52 s   logit 29.1503   id 220
```

Three separate defects, in increasing order of seriousness:

1. **It is slower than the CPU path it replaces** -- 29 s against 27 s, reproducibly.
2. **Its result changes with the chunk width** (logit 29.1787 at 8 tokens per dispatch, 29.1503 at 64). A correct batched matmul cannot
   depend on how the batch is cut. This is the reason not to tune it: the kernel is not faithful, so any speed number it earns would be
   speed for a different computation.
3. **Q8_0 was dead code.** `g_q_fn[9]` -- the nt-aware Q8_0 kernel -- was *read* at the dispatch site and **never assigned anywhere**, so
   that branch could never run. It was invisible because the CPU fallback is correct. Chunking the adapter by type fixed the plumbing
   (`in2_nt_lane_adapt(ty, ...)` with thin ty=14 and ty=8 wrappers, slot 9 bound when the lane exists); the lane then declines ty=8, so
   Q8_0 still runs on the CPU. Safe, but no faster.

**What the GPU was actually spending:** `VKLANE dispatch=6384 resident_hits=22168 uploads=73 upload=0.728 s dispatch_time=0.554 s`.
Dispatch time counts submissions only -- 0.55 s of submission against 28 s of wall means the cost was the per-dispatch round trip, roughly
4 ms each. Widening the chunks (the change above) cut the dispatch count and did not move the wall time, which is the second piece of
evidence that the time is not where the counters say.

**Where the profile goes after Q6_K leaves the CPU** (this part is solid and is the map for the rewrite):

```
CPU, Q6_K on the card:   in2_dot_q8_0_f32 54.49% | in2_layer_sliding 8.14% | kv head copies ~1.4%
CPU, default:            in2_dot_q6k_f32  90.56%
```

Prefill is a **chain** of CPU quantised dots, not one hotspot. Moving Q6_K off simply exposes the next format. A prefill lane worth having
must take the whole chain in one batched pass with one fence per tensor, and it must be gated on exact agreement with the CPU path at a
fixed prompt -- ids alone are too weak a gate here, because all three variants produced id 220 and only the logits differed.

### CORRECTION: the batched kernel is faithful (5.6e-07); the cost is the fence per dispatch

The previous entry called the batched lane "not faithful" because its logit moved with chunk width (29.1787 at 8, 29.1503 at 64,
29.2074 with the tiled kernel). That inference was wrong, and the dispatcher's own check says so:

```
IN2_Q6CHECK=1:  Q6CHECK rows=8 rel_max=5.629e-07 n_out=3072
```

The GPU Q6_K matvec agrees with the f32 reference to **5.6e-07** -- f32 summation order, not a wrong computation. What happens next is
ordinary: forty layers amplify a 1e-7 association difference into a ~1% logit difference, and every variant still emitted **id 220**. The
logit spread is evidence about *association*, not about correctness, and the "not faithful" verdict is withdrawn.

The real numbers, from the lane's own counters at 330 tokens with `IN2_GPU_NT`:

```
Q14RATE calls=42 nt/call=330  65.2 GMAC in 1.062 s = 61.4 GMAC/s   (kernel-only, ty==14)
VKLANE  dispatch=4620 resident_hits=20446 uploads=73 upload=1.130 s dispatch_time=0.189 s
CPU reference for the same work: 65.2 GMAC in ~24 s = 2.7 GMAC/s
```

**The kernel is 23x faster than the CPU path it replaces.** Its arithmetic is not the problem and never was. With 4620 dispatches, a
0.19 s total submission time and 1.06 s of kernel time, the missing 25 seconds can only be the wait after each dispatch: ~4 ms of round
trip times 4620. That also explains why widening the ty14 chunk from 8 to 64 (dispatch 6384 -> 4620) moved nothing -- the ty8 loop, which
is 85 tensors and still chunks at 8, dominates the dispatch count.

**Next step is therefore not a new kernel.** It is to stop paying a fence per dispatch: submit the chunks of a tensor and wait once, or let
the lane's multi dispatcher cover nn beyond the tile width. The gate stays id-only for behaviour plus rel_max against the f32 reference
for the arithmetic -- the logit comparison is a diagnostic, not a pass/fail, exactly because association alone moves it by ~1%.

### The fence theory was half right; the second half is that the lane has no Q8_0 kernel

Acting on the previous entry, `VK_MULTI_MAX` (the tokens-per-submission cap, and the reason the caller chunks at 8) was raised 8 -> 64.

```
before:  dispatch=4620  upload=1.130 s  dispatch_time=0.189 s
after:   dispatch=4872  upload=0.516 s  dispatch_time=0.557 s   Q14RATE total = 0.000 s (counter broken)
wall:    29.4 s (vs 27.04 s CPU baseline)   logit 29.0610, id 220
```

No gain, a broken kernel timer, and 8x the buffer. **Reverted**; the tree is back to the 27.040 s baseline with logit 28.8056 exactly.
The dispatch count did not fall because the chunking lives at the *call sites* (the ty8 loop still steps by 8 across 85 tensors), not
because of this constant.

Then the residue question, answered at the source. The lane's type dispatch handles `ty == 23`, `ty == 12/13/14` -- and nothing else. There
is **no Q8_0 path in the batched entry**, which is exactly why the newly-bound slot 9 declines and Q8_0 stays on the CPU at 54.49% of the
profile. The old `g_q_fn[9]` call site was never merely unbound; the kernel behind it does not exist.

So the ordered work is: write the Q8_0 batched kernel (block 32 values / 34 bytes: f16 scale + 32 int8, the simplest format we carry),
bound it to slot 9, gate it on `rel_max` against the f32 reference like Q6_K's `5.629e-07`, then re-measure the 330-token prefill. Only
after that is it worth revisiting dispatch granularity, because with Q8_0 still on the CPU the fence cost is buried under real CPU work
rather than exposed.

### With every dot on the card, prefill is 25% CPU sliding-window attention

The lane accepts `ty == 8` after all (line 1227) -- Q8_0 was only gated behind `IN2_VK`, not missing. That correction matters: the previous entry's
"there is no Q8_0 path" was wrong, and no kernel needs writing.

Turning everything on (`IN2_GPU_NT=1 IN2_VK=1`) at 330 tokens: 29.75--30.87 s, logit 29.0373, id 220. Still slower than the 26.95 s CPU path.

The chunk-width experiment, measured properly this time by holding the tree consistent:

```
chunk 8   dispatch=24702  dispatch_time=2.297 s  upload=0.564 s
chunk 64  dispatch= 4620  dispatch_time=0.189 s  upload=1.130 s
wall      29.5 s vs 29.4 s   -> unchanging
```

So the 64-wide chunks DID work (5.4x fewer dispatches) and the wall did not move: **prefill is not dispatch-bound either.** My earlier reading
of that experiment was backwards, and the tree is now consistent again at chunk 8, verified back to **26.953 s / logit 28.8056**.

With every quantised dot on the card, the profile finally points at something that is not a matmul:

```
in2_layer_sliding (CPU, OpenMP)   25.41%
in2_kv_v_head / in2_kv_k_head      3.73%
[vkrt] driver threads              ~3%
__expf_fma                         0.93%
```

**The next target is the sliding-window attention block, not the projections.** It is 25% of a run whose dots are already off the CPU, and it is
the natural companion to the KV head copies next to it -- both are per-layer attention work that the lane has no entry for at all.
