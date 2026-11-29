# Profiling a decode step: order of attack, and the traps

Use when a ported engine is correct but slower than the upstream engine that loads the same file. Work top-down:
one forward, one token, wall clock, phase table, then sub-timers, then threads, then kernels. Every step below
produced a real finding in this order; skipping to the kernel rewrite would have wasted the effort.

## 0. Fix the measurement before measuring anything

- **Wall clock, external.** `clock()` is CPU time and sums over threads: a threaded build reports *more* seconds
  for *less* wall time, and phase percentages stay flat while the code gets faster. Wrap the process:
  `s=$(date +%s%N); <run> >/dev/null; e=$(date +%s%N); echo $(( (e-s)/1000000 ))ms`.
- **Alternate, never pair.** The first process in a group pays page-cache fill for a multi-GB model, so a
  cold-vs-warm pair measures the file system. A/B/A/B, two samples each, minimum.
- **Convert the in-engine layer totals to wall time too.** Mixing one clock for the total and another for the
  phases produces a permanent phantom gap; ours printed a 0.86 s layer total whose phases summed to 0.60 s, and
  after half the conversion printed `-22276 s`. Grep every site that captures the start stamp, not just the one
  the compiler shows you.
- **Gate every perf run on output.** One templated prompt through the detokeniser, or the oracle token list. A
  benchmark cannot tell you the graph is still right.

## 0b. Check what the compiler actually targets, before the numbers mean anything

The phase table tells you where time goes; the build flags decide how fast each loop could go. Establish the second
before optimising any row of the first.

```bash
# what does the canonical line define? (Windows gcc: point at an empty file, `/dev/null` fails)
: > C:/tmp/empty.c && gcc -dM -E C:/tmp/empty.c | grep -E "__AVX2__|__FMA__|__AVX512F__"
gcc -march=znver4 -dM -E C:/tmp/empty.c | grep -E "__AVX512F__|__FMA__"   # what the machine could do
```

No output from the first command means baseline x86-64: **every plain-C loop auto-vectorises to SSE2 only** —
dequant, float gemv, norms, attention, softmax. A quant-kernel file can still be fully AVX2 without that, because
per-function `__attribute__((target("avx2,fma,f16c")))` compiles intrinsics regardless of the TU's flags and a
`__builtin_cpu_supports` dispatch picks them at runtime. So "the kernels are SIMD" and "the engine is SIMD" are
independent facts, and a throughput number can be describing only the scalar half.

Trial a flag without forking the build line: give the script `OUT=` and `EXTRA=` passthrough, then
`OUT=gen_zn.exe EXTRA="-march=znver4" bash tools/build_gen_fast.sh`. Two traps when you copy such a script instead:
it cds to `$(dirname "$0")/..`, and the gcc line uses variables (`$UP`) defined above it — extract the preamble with
the command or the build fails on missing includes.

Every flag trial is a numerics trial: ISO `-std=c11` should keep `-ffp-contract=off` so wider vectors do not fuse
multiply-adds and change the summation, but confirm on the full token-oracle set rather than assuming it. A flag that
wins 10% and moves one near-tie is a different deliverable, not a speedup.

## 1. Get the split inside one forward

Add three wall stamps: forward entry, end of the layer stack, end of the head. One token, one line:

```
FWD wall: embed+layers=0.442 s  head=0.027 s  (ntok=1)
```

This decides whether to look at layers, head, or the host (argmax, tanh over vocab). It also gives you the honest
tokens/second: divide by 1 and invert, do not trust a CPU-time counter.

## 2. Phase table, then make it add up

Per-layer phase markers around: depth mix, q, k+v+conv, rel-bias/sink, attention, gate+out-proj, residual conv,
mlp+MoE. Then:

- Split the total by **layer kind** (sliding vs full attention). In one port 8 full-attention visits of 48 were
  32% of layer time and were in no phase at all, because that path carried no markers. A missing third of the
  time is usually an untimed sibling path, not a mystery.
- **If the sub-timers do not add up to the phase total, the gap is between your markers.** Push the inner timer
  as early as possible — before the first tensor load and allocation — and narrow from there. In this engine the
  `k+v+conv` phase showed 0.121 s while its projections measured 0.013 s and its conv 0.001 s: the 0.107 s was two
  dead matrix loads between the phase marker and the first inner timer.
- Sanity-check phase cost against the arithmetic it contains. A phase whose matvec is 7M MACs should not cost 10x
  the phase whose matvec is 4.7M; an inversion like that means the expensive part is not the matvec.

## 3. Audit per-visit materialisation before touching kernels

For every buffer the per-layer function loads from the weight store, count its uses **inside that function**:

- one occurrence = a dead load (removed 750 MB/token here, and a leak of the same size);
- a "borrow" accessor implemented via the copy-returning one = a full matrix memcpy per call;
- a copied dequantised matrix where the kernel could read the mapping = the same waste with a different name.

Only after those are gone is the residual cost a kernel property.

## 4. Threads: default on, persistent pool, and measure the phase

- The thread-count helper must default to the machine, not to 1, or every "threading experiment" silently runs
  serial.
- Spawning an OS thread per matvec call is not parallelisation: ~270 calls per decode step makes spawn cost the
  dominant term. Use a pool whose runtime keeps workers (OpenMP `parallel for` with libgomp is enough), splitting
  output rows — race-free by construction, and a partition of the same byte range so results cannot change.
- Measure the **phase** across 1/2/4/8 threads. Flat means the work is not on the parallel path (that is a bug);
  weak scaling means memory or synchronisation limits (that is a property).
- Before interpreting any sweep, establish who owns the parallelism. A standalone row-kernel probe that reports the
  same throughput at 1 and 12 threads has measured one thread: `grep -c "pragma omp" src/<kernel>.c` returning 0
  means the threading lives in the engine's row-split helper, not in the kernel, so that probe can never produce a
  scaling curve. A flat line across several working-set sizes is the tell - a real memory curve bends between L2 and
  DRAM, so invariance from 512 KB to 2 GB says the measurement never left one core.
- Take the ceiling from the curve, before looking at any phase. Amdahl on the 1-to-8-thread ratio gives the serial
  fraction, and that is the hard bound for everything else you might parallelise:

  ```
  threads:  1     2     3     4     6     8    12
  tok/s:  2.00  2.88  3.24  3.48  3.61  3.68  3.71     -> 1.84x at 8, serial 48%, ceiling 2.09x
  ```

  A curve finished by 4 threads with no movement after it means the remaining time is serial, not badly scaled; more
  threads cannot help and neither can a faster kernel on the parallel part.
- Then split the serial remainder BY PHASE, summing the per-layer timers at 1 and N threads. Whichever phase does not
  move is the target:

  ```
            total     MoE            everything else
  1 thread  4.10 s   2.47 s (60%)   1.63 s
  8 threads 2.20 s   0.76 s (34%)   1.44 s
  scaling    1.86x     3.25x          1.13x
  ```

  The MoE was already parallel and had been the optimisation target for the whole campaign; the non-MoE path
  (projections, attention, norms, router, embedding, head) was effectively serial and had become 65 % of the step.
  A phase timer per phase is all this needs - no profiler.
- Bound a suspected cause before testing it. Per-tensor barriers were the obvious suspect for that remainder: 270
  regions/step x ~23 us of libgomp barrier = 6.2 ms of a 180 ms gap, 3.5 %, which retired the theory in one
  calculation. Compute what a candidate COULD explain as a fraction of the gap first; only test the ones that can
  explain a meaningful share.

Observed on a 6-core/12-thread laptop with a 2304-dim, 128-expert, top-8 MoE:

| phase | 1 thr | 2 thr | 4 thr | 8 thr |
|---|---|---|---|---|
| MoE | 0.434 s | 0.262 s | 0.198 s | 0.205 s |
| k+v+conv (before the dead-load fix) | 0.113 s | 0.117 s | 0.114 s | 0.116 s |

Flat-then-dropping in the same table is the diagnostic: the MoE was already parallel, the second phase was pure
serial waste.

## 5. Judge the kernel last, with two benchmarks

Run the row kernel standalone (a small tool taking the tensor name and a rep count):

- **cache-hot**: repeat on ONE expert slice. This is the compute ceiling — 35 GFLOPS for IQ2_XXS here.
- **streaming**: cycle the whole expert table (`slice = raw_size * n_out`, `base + slice*e`, e over all experts).
  This is what a decode step gets — 21.6 GFLOPS / 2.8 GB/s, and it matched the in-situ MoE number exactly,
  which is what proves the engine is not wasting time there.

Format differences are real and large: in the same run, IQ2_S measured 9.8 GFLOPS / 0.95 GB/s against IQ2_XXS
21.6 / 2.78. Before concluding "our kernel is slow", compare against upstream on identical hardware
(`llama-server -t <same> -m <same file>` and read `timings.predicted_per_second`) — 4.31 tok/s at 232 ms/token
in that case — and only then decide whether the gap is kernel work or engine overhead.

## 6. Memory: measure it before you "fix" it

Time gets profiled and memory gets guessed. Sample peak working set from outside the process, because the usual
listers report current usage only and a leak shows in the peak:

```powershell
$p = Start-Process -FilePath .\engine.exe -ArgumentList "12","<tokens>" -NoNewWindow -PassThru \
     -RedirectStandardOutput out.txt
$peak = 0; while (-not $p.HasExited) { $p.Refresh(); if ($p.PeakWorkingSet64 -gt $peak) { $peak = $p.PeakWorkingSet64 }; Start-Sleep -Milliseconds 200 }
"{0:N0} MB peak" -f ($peak/1MB)
```

Attribute the number before calling it a leak. On a 16 GB box a 12-token run peaked at 7.0 GB and a 24-token run at
10.1 GB, which is the 8.5 GB **read-only mapping** being touched plus a 604 MB K/V cache — evictable page cache, not
anonymous memory. The dequant cache, the natural suspect, reported 450 MB / 512 entries once it was made to print its
own footprint; guessing it was "the 2.6 GB one" would have sent the session after the wrong allocation.

Two rules follow: make every cache report its own size under the timing flag (entries AND bytes), and bound caches by
**bytes**, not entry count — a 512-entry cap on "whatever was touched" is unbounded in practice.

## Trap list specific to this engine

- `in2_tensor_to_f32` returns an owned COPY; `in2_tensor_borrow` is the read-only view. Both are per-call costs,
  so any of them inside a per-visit path is a leak of bandwidth (and, if unfreed, of memory).
- A float fallback triggered by one unverified quant type looks like a mystery slowdown: print the per-shape
  kernel-vs-fallback decision (`ty`, `n_in`, `n_out`, supported, verified) and confirm which shapes are affected.
  In one run only the 24-row sink projection legitimately fell back.
- The mapped view beats reading into a buffer (0.623 s vs 0.885 s for a token) — do not "fix" page faults by
  replacing mmap with pread; measure both first.
- A hardcoded report line is worse than no report line. The runner printed `(full recompute, no KV cache)`
  unconditionally, so for many runs it described the wrong decode path while the timings made the change look
  effective. Derive every such label from the branch actually taken, and check it in both modes (3.7 s as
  "KV cache" vs 8.1 s as "full recompute" on identical output is the cheap confirmation).
