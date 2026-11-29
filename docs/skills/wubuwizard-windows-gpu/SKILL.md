---
name: wubuwizard-windows-gpu
description: Use for wubuwizard Windows CUDA builds and GPU gates.
version: 1.0.0
author: Hermes Agent
license: WaefreBeorn-UMV3
metadata:
  hermes:
    tags: [windows, cuda, wubuwizard, gpu, make]
    related_skills: [windows-toolchain-setup, hermes-windows-long-run-safety]
---

## When to Use

Use when building or debugging wubuwizard's CUDA path on Windows, invoking `nvcc` from `Makefile.win`, or verifying a GPU smoke gate through the real build entrypoint.

# wubuwizard Windows GPU path

Verified on the RTX 4050 Laptop host (6141 MiB, compute capability 8.9).

## Standing rules for this work

- Performance work: read `references/perf-attribution.md` first. Time on QPC (never `clock()`), reconcile
  every breakdown against the wall total, and prove a lane helps at equal thread count, and interleave every A/B through one env-gated binary — before believing it.
- Oracle identity checks compare **stdout**: the generated `IDS:` line goes to stdout while timing and
  profiling noise goes to stderr. Diffing a captured stderr file against the golden string reports
  MISMATCH on every rep and reads exactly like a correctness regression. Prefer `tools/oracle_gate.sh`;
  if hand-rolling, capture stdout only.

- **Never report context as spent, and never stop because of it.** It is not observable from inside the
  turn and it reads as an invented excuse. If a stretch of work is finished, say what measured it;
  otherwise take the next concrete step.
- **Improvements go inside the quant kernels, not around them.** Reorganising launches, staging or
  plumbing around a matvec has repeatedly measured within noise; the changes that moved prefill were
  all inside the decode/dot itself or removed an entire repeated stage.
- **Read the upstream implementation before designing a kernel.** Fetch the reference source
  (`ggml/src/ggml-cuda/mmq*.cuh` for this work) and match its structure before hand-rolling: one
  fetch corrected both the target (dp4a, not tensor cores) and the method (256-K tiles with padded
  shared layout) and would have saved a session of guessing.
- **Check `research/engine-sources/` before designing a feature — the engines are already cloned there.**
  Forty-odd trees with real source: `ik_llama.cpp` (its `src/llama-moe-cache*` is a complete
  expert-cache implementation), `ktransformers`, `PowerInfer`, `vllm`, `sglang`, `flashinfer`,
  `mistral.rs`, `MNN`, `Strata`, `project-maya`. A design that was worked out from first principles
  and measured for a session turned out to be shipped upstream already, with a better shape (segmented
  LRU, a guard row, an id->slot map) and a published hit-rate/throughput table. Grep the corpus first;
  it converts a design round into a reading round.

## Toolchain facts

- CUDA Toolkit 13.5 lives at `C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.5`.
- **`source /etc/profile` is the recovery for a broken build shell.** The WinLibs UCRT `gcc` and
  `mingw32-make` that `Makefile.win` expects come from `/etc/profile`; exporting `PATH` by hand (to add
  MSVC or CUDA for an `nvcc` probe) drops them and every later `mingw32-make` fails as if the
  toolchain were gone. Re-source `/etc/profile` in that shell and confirm with `which gcc
  mingw32-make` before rebuilding — do not reinstall anything.
- CUDA DLLs (`cublas64_13.dll`, `cudart64_13.dll`) are in `bin/x64`, **not** `bin`; both `bin` and `bin/x64` belong on the runtime PATH.
- **CUDA 13 dropped `cudaDeviceProp::clockRate`** — before copying a WuBuMM/upstream `.cu` bench that prints it, delete the field or nvcc fails on `no member "clockRate"` while `cl`/`nvcc` are otherwise fine.
- `nvcc` needs the MSVC x64 host environment (MSVC 14.44). It rejects MinGW `gcc` as a host compiler with `Host compiler targets unsupported OS.`
- Compiling a **standalone** probe or instrument `.cu` from git-bash, outside `Makefile.win`, needs
  the same MSVC environment exported: `nvcc` stops with `Cannot find compiler 'cl.exe' in PATH`
  until `INCLUDE`, `LIB` and the MSVC `HostX64/x64` directory are on `PATH`. Copy the `export` lines
  from the top of `Makefile.win` (they were captured from `vcvars64.bat`) into the shell — then nvcc
  and the resulting `.exe` run directly, which is what makes a 10-second harness loop possible.
- This host's GNU make **cannot** spawn `cmd.exe`, nor any recipe containing shell metacharacters such as `&&` or `. script`. Both fail with `make (e=5): Access is denied.` Do not try to call `vcvars64.bat` from a recipe.
- Treat `make (e=5): Access is denied` on a recipe as a shell-metacharacter problem first, not a broken compiler. Reduce the recipe to a plain command with no `&&`, no `. script` and no `cmd.exe`; confirm with a minimal Makefile target before debugging nvcc flags.

## Working Makefile.win pattern

1. Capture `INCLUDE`, `LIB`, `LIBPATH` once from `vcvars64.bat` and export them directly from `Makefile.win` (`export NAME := value`).
2. Export a space-free PATH containing the 8.3 CUDA bin path, CUDA `bin/x64`, and the 8.3 MSVC `HostX64/x64` path.
3. Invoke nvcc by 8.3 path as a **plain command** with no `&&`, no `. script`, no `cmd.exe`:
   `C:/PROGRA~1/NVIDIA~2/CUDA/v13.5/bin/nvcc.exe -O2 -std=c++17 -arch=sm_89 ...`

## Gate

`mingw32-make.exe -f Makefile.win test_gpu_smoke` compiles `tools/gpu_smoke.cu` and runs it. Expected: device cc 8.9, SiLU maxerr ~1.2e-7, cuBLAS sgemm `c=[19 22 43 50]`, `gpu_smoke: PASS`. Full config is in `docs/GPU-WINDOWS.md`.

## Known separate defect

Compiling all of `src/cuda_kernels.cu` on Windows still gives 12 errors: SSM kernels use `SSM_D_STATE`, `SSM_K_HEADS`, `DT_RANK` (fields of runtime `__constant__ WUBU_DIMS_DEV`) as template arguments and `__shared__` array sizes. Convert them to compile-time constants or dynamic shared memory; keep this as a separate tracked item rather than blocking the device/toolchain gate.

After any Makefile change, re-run both the GPU smoke target and the full CPU gate suite; the Makefile exports must not disturb CPU targets.

## Engine binary build/link pitfalls (CPU lane too)

Learned while wiring EG-111 into `gen_text_gemma4`; every one of these cost a round trip.

1. **Link engine binaries with `-static`.** A dynamically linked `gen_text_gemma4.exe`
   imports `libgomp-1.dll`/`libwinpthread-1.dll` and dies at load with
   `0xC0000022` (`-1073741790`) and no output when run from bash (bash reports 127).
   The recipe now appends `-static`.
2. **Never put a quoted path in a recipe.** `LDLIBS` used `-L"C:/Program Files/..."`,
   which makes GNU make fail with `make (e=5): Access is denied` before it even spawns sh.
   Use `CUDA_LIB83 = C:/PROGRA~1/NVIDIA~2/CUDA/v13.5/lib/x64`.
3. **Recipe `@echo "text"` also fails with (e=5).** The sandbox denies spawning
   `echo.exe` from make recipes; delete the echo or accept a failed target after a
   successful link (check the binary timestamp instead).
4. **Never link mixed-age objects.** A stale `src/*.o` built against an older struct
   layout links fine and then corrupts the heap at runtime
   (`warning: Critical error detected c0000374`, crashing inside an unrelated
   `*_free`). After any header change: `rm -f src/*.o tools/*.o` and rebuild.
   Diagnose with `gdb -batch -ex run -ex bt --args ./bin <args>` — the backtrace names
   the real culprit's frame, not the corrupted one. The Makefile tracks sources, not
   headers, so a header-only edit recompiles nothing: the symptom is *both* a slower
   decode (measured 4.4 tok/s where a clean build gives 10) *and* a different greedy
   prefix. If either appears after an edit that should not change semantics, delete the
   objects and re-measure before debugging the change.
5. **Gate modules share one namespace.** `wubu_unified_arena.c` and `wubu_arena.c` both
   defined `wubu_arena_create/free/used`, so every engine link either failed with
   `multiple definition` or silently bound the wrong implementation. The unified-arena
   API is now `wubu_uarena_*`. When a new gate module links into `CORE_OBJ`, check its
   exported names against `src/` before linking.
6. **GPU work: build a DLL, do not link nvcc objects.** Build the kernels into
   `wubu_cuda.dll` (nvcc + MSVC link) and load it from the MinGW engine with
   `LoadLibrary` + `GetProcAddress` over `extern "C"` symbols (`src/wubu_gpu.c`).
   Gate: `mingw32-make -f Makefile.win wubu_cuda.dll test_cuda_bridge test_eg115_cuda_matvec`.
7. **Never put lookup tables in `__constant__` when lanes index them differently.**
   The IQ2_S/IQ3_S grids are 1024/512 entries; constant memory serializes divergent
   addresses and cost 2x until they moved to `__device__` arrays (2.6x -> 5.5x on a
   15360x3840 IQ2_S matvec).
8. **A device quantizer must mirror `quantize_row_q8_K()` exactly**, including the
   signed `max_val`, `iscale = -127/max_val` and `d = -max_val/127`. Getting the sign or
   the reciprocal wrong produces plausible-looking but inverted logits (garbage tokens
   like `<mask>`). The rounding is a trap of its own: the CPU body is
   `int v = (int)(iscale * x + (x >= 0 ? 0.5f : -0.5f))`, i.e. **truncation toward zero**,
   and `iscale` carries the sign of `max_val`, so for `x >= 0` the product is usually
   negative and `floorf(v + 0.5f)` / `ceilf(v - 0.5f)` disagree with it by one step.
   Transcribe the CPU expression verbatim and cast, rather than picking the floor/ceil
   helper that "looks like" round-half-away — the wrong one leaves every dot correct in
   isolation and the two paths disagreeing by ~2.5e-02 on q/k/v, which shows up as greedy
   divergence several tokens in.
9. **nvcc objects cannot link with MinGW ld.** nvcc/`cudart.lib` emit MSVC-ABI objects
   (`__security_cookie`, `__GSHandlerCheck`, `_Init_thread_epoch`); `ld.exe` cannot
   resolve them. A Windows GPU engine needs a cl.exe/link.exe lane — `Makefile.win`
   keeps `gen_text_gemma4_gpu` as scaffolding, not a working target.
10. **A new source called from a widely compiled file must be added to every gate recipe that
    compiles it.** Adding a dequantiser call inside `gguf_reader.c` left six gates failing with
    `undefined reference to wubu_fp4_raw_size`, because their targets list `src/gguf_reader.c`
    directly. Fix it with one `replace_all` on the repeated source list in `Makefile.win`, then
    re-run the whole sweep — a per-target fix misses the next gate added.
11. **A missing `GetProcAddress` silently downgrades a type to CPU.** The `wubu_gpu.c` bridge
    keeps `G.mvN` NULL when the DLL exports no such symbol, so the matvec quietly runs on the CPU
    at full correctness and a fifth of the speed. After adding or renaming a device kernel, check
    `WUBU_GPU_STATS=1` for a row with that type id and a non-zero call count; no row means it
    never reached the device. Gate the DLL itself with a device-vs-CPU column test, since the
    bridge cannot report the mismatch.
12. **A source edit that "compiles" in the same second as the last build does not compile.** GNU make
    compares mtimes at one-second resolution: edit, rebuild, edit again inside the same second and
    the second build reports the target up to date. Every timing after that measures the previous
    binary, and the output is plausible, so nothing looks wrong. `touch <source>` or `rm -f <exe>`
    before building, and confirm the change landed with `strings <exe> | grep <new literal>` — an
    empty result means the code you are timing is not in the binary. `make -B` works but rebuilds
    the whole tree (~70 s), so prefer the touch. This cost a false "neutral" result on a change that
    was actually a 2x win.
13. **A branch inside `#ifdef GPU_SUPPORT` in `tools/gen_text_gemma4.c` never runs.** The default
    engine target does not pass that define; only the `gen_text_gemma4_gpu` link line does, and that
    target is scaffolding (see item 9). Device dispatch lives in the model object and `wubu_gpu.c`,
    reached through `g4_model_forward_from_tokens` / `g4_model_decode`, so instrument and gate there.
    Instrumentation in the ifdef is silently dead, which reads exactly like "the change made no
difference".
14. **`G4_GPU` is opt-in: without it you get the CPU fallback at 5.3 tok/s and a different
    continuation.** That is not a build failure and not a regression — check the flag before
    comparing any number against a device run, and put it on every benchmark command line.

## Gate and harness hygiene

Rules for the test and benchmark harness itself; each of these burned a round by making the
engine look broken when the harness was.

- **Never benchmark while anything else runs, and interleave the A/B.** A background test suite moved
  the same binary from 18.5 to 16.0 tok/s — a 15 % swing, wider than every effect measured here. Warm
  the model (page cache) before a CPU-vs-GPU decode A/B, and interleave the arms: a cold run pays the
  same ~6 s NVMe load on both sides, so whatever wins load looks faster, and a two-arm order that is
  not interleaved lets a warm cache masquerade as a speedup (a per-tensor GPU resident path that looked
  3.4x faster cold measured 0.95x, a tie, warm). Run
  build-A / build-B / build-A / build-B and compare the spread; one pair of runs cannot separate a
  3 % win from ambient drift. Check for an in-flight suite or engine process before measuring, and
  treat any number taken during one as void rather than as a data point. This produced two published
  wrong verdicts on the same tile parameter.
- **Rewriting a repo source from Python flattens its CRLF and turns a ten-line edit into a
  whole-file diff.** `open(p, 'w')` after reading a CRLF file writes LF, so `git diff --stat` shows
  thousands of changed lines and the real change is unreviewable. Use the patch tool for repo
  sources; keep scripted rewrites for scratch harnesses outside the tree.

- **A file has no K, so `kvd` and `qd` are easy to misread when computing a rate.** Whole rounds went
  to a phantom "qkv runs at 6.8 GB/s against the FFN's 20" that was purely `qd = 4096` assumed where
  it is 8192. Before concluding one projection is slower than another, pull the real dimensions from
  the layer struct (or the GGUF tensor shapes) and recompute; a uniform ~11 GB/s across every shape
  means there is no slow path to find.
- **`VAR=` (empty) is NOT the same as unset.** `getenv("G4_NO_MMA")` returns non-NULL for an empty
  value, so `G4_NO_MMA=$v` with `v=""` disables the feature in *both* arms of an A/B and the run
  reports a perfect tie. Build the arms as unset-vs-`VAR=1` (`env G4_X=1 ./prog` in one branch, plain
  `./prog` in the other), or the flag reads enabled when you think it is off.
- **Take a quantity from the tool's own printed counter, never from an assumption about the input.** A prefill
  rate derived by dividing wall time by a character-count estimate was off 4.8x: the engine prints `prefix N` on
  every step line and the prompt was 97 tokens, not the ~22 assumed. That error survived into a published claim
  about how long a context would take to fill. These engines already print the dimension, the token count, the
  allocation and the per-type rate — read those fields before dividing anything, and when a number is going into
  a report, quote the field it came from.
- **A result that differs between two builds is your own edit until proven otherwise — diff the source before
  calling it nondeterminism.** Which bit-widths produced correct output "moved between builds" and was filed as a
  memory-safety defect with a day of hunting attached; the codebook had been edited between the two runs. Before
  attributing anything to layout, addresses or allocator behaviour, read `git log -p` on the files touched since
  the last good measurement.
- **Advance the test fixture's PRNG per element, not per block.** A block filler that reads
  the RNG state without stepping it writes the *same* weight block into every column; the
  projection then returns an identical value for every output column and reads exactly like
  a matvec that ignores `col_stride`. Step the generator inside the byte loop and once more
  for the scale, or assert that two generated blocks differ before timing anything.
- **Upload the device lookup tables in every process that runs a device gate.** Dot kernels
  read their grids from `__device__` arrays filled by `wubu_cuda_upload_tables*`; a fresh
  test process that skips the upload gets exactly `0.0` for every dot with a successful
  launch. All-zero output means "missing table", not "broken kernel".
- **A bench or test tool that is not a `Makefile.win` target is stale by default.** Editing
  `tools/bench_*.c` and re-running the existing `.exe` silently measures the old binary —
  and a `grep` of the output for the new line returns nothing rather than failing. Add the
  target, or compile it explicitly (`gcc -O2 -o bench_x.exe tools/bench_x.c -static`) and
  check the binary timestamp changed before trusting a number.
- **Kill anything holding `wubu_cuda.dll` before relinking it.** A lingering engine process
  makes the DLL link fail with `LNK1104: cannot open file 'wubu_cuda.dll'`; the following
  run then silently uses the old DLL or, if the file is gone, falls back to the CPU path.
  The tell is a decode rate near 1.3 tok/s instead of ~11. `tasklist | grep gen_text`,
  `taskkill //F //PID <pid>`, then confirm `objdump -p wubu_cuda.dll | grep <newexport>`
  lists the symbol you just added. A decode that collapses to CPU speed is a harness
  failure, not a regression — do not start bisecting the change until the export check passes.
- **Print device residency on every measurement run — it depends on free VRAM at load, not on the
  code.** Tensor uploads are budget-gated by a `free - reserve` test, so the same binary can upload
  all 337 tensors on one run (4005 MiB, `fused=48`) and nothing on the next (engine falls back to
  7.3 tok/s against ~31 device). Before comparing any number, print the upload line and the fused
  count; a run that silently stayed on the host is not a data point, and one such run was nearly
  filed as a 4x regression.
- **Run the correctness gate with the same env as the benchmark — a mode you never verified is a mode
  you must not report.** Every batched-prefill figure here was taken with `G4_PREFILL_BATCH=1` while
  every token check ran the default per-token loop, so the benchmarked path's output was never once
  compared to the reference: it emitted a wholly different continuation (`197512 ...` against
  `45518 107 236775 ...`) through hours of published "4.6x faster" reporting. One line prevents it —
  run the reference prompt under the exact env of the timed run and diff the greedy ids before quoting
  any rate — so keep the flag set identical on both, or the two drift apart one export at a time.
- **Time only when profiling.** Two clock reads per matvec is ~400 per token and cost
  11.4 -> 11.2 tok/s on its own; gate the timers behind `G4_PROF` with a `static int` read
  once, not per call.
- **When two instruments disagree by orders of magnitude, delete the liar — do not annotate it.**
  A staged-q probe reported a 0.49 error while an end-to-end attention comparison measured 2.8e-07
  in the same build; those cannot both be true, and the reconstruction inside the probe was the
  wrong side. Decide by which instrument measures the model's actual reference rather than a
  rebuilt shadow, then remove the other one: a diagnostic that reports a wrong number costs more
  time than having no diagnostic, because it is trusted.
- **Assert the reference is non-degenerate before trusting a comparison.** An A/B reporting `max_abs = 0.000e+00`
  against `max|ref| = 0` is two zeros agreeing: a missing table upload, an all-zero kernel and a dead path all look
  identical that way, and the harness reads as a perfect match. Print the reference magnitude (or a non-zero count) and
  refuse the run when it is zero. Synthetic weight slabs need valid fp16 block scales too — random bytes give NaN on both
  sides, and NaN-vs-NaN passes every tolerance while proving nothing.
- **Validate a new instrument against something already known before believing any number it prints.**
  Every wrong conclusion in one stretch came from an unvalidated probe, and each looked plausible:
  per-layer dumps reporting 3 % differences between two builds whose end-to-end output was
  **bit-identical**; a logits dump whose **argmax did not equal the token the engine printed**; and a
  per-layer A/B that flagged a known-good layer as 6x wrong. Two cheap assertions catch this class:
  an instrumented logits dump must reproduce the printed first token as its argmax, and a per-layer
  dump must report **zero** difference between two configurations that generate identical text. Until
  it passes one of those, its output is not evidence — fix or delete it rather than reasoning from it.
- **A hand-written benchmark must reproduce the shipped kernel's memory-space qualifiers.** A
  decomposition harness that put the IQ2_S codebook in `__constant__` (the shipped kernel uses a
  `__device__` global for exactly this reason — divergent addresses serialise 32 ways in constant
  memory) reported the block decode as **75 %** of kernel time; re-run with the table in global
  memory it was **18 %**, with loads at 82 %. A benchmark that disagrees with the shipped kernel by
  several times is a benchmark bug: copy the declaration, the launch shape and the qualifiers before
  interpreting any number, and diff its rate against a real in-pipeline call.
- **Forward-declare anything a new block calls, in the same edit that inserts it.** Inserting a
  device function above kernels it calls fails with `identifier "X" is undefined` even though the
  definition is 40 lines below, and the same trap hits a host helper (`pool_get`) placed before its
  own definition. One build round each. When a patch lands code above existing kernels, add the
  prototypes at the top of the inserted block.
- **Declaring a DLL export you call from earlier in the same file has its own two-round trap.**
  `extern "C"` is illegal inside a function body, and a bare `extern int f(...)` prototype at file
  scope conflicts with the definition's dllexport (`redeclaration cannot add dllexport/dllimport`).
  Put `WUBU_EXPORT int f(...);` at file scope, above the first call site. A **plain-C** caller cannot
  link the export at all — it reaches the DLL through a `GetProcAddress` wrapper in `src/wubu_gpu.c`,
  or the link dies with `undefined reference to wubu_cuda_<name>` while the DLL itself built fine.
- **`git checkout -- <file>` to revert an experiment also destroys uncommitted work in that file.**
  Reverting is the right move for a neutral result, but the file may hold a *separate* change made
  earlier in the same session that was never committed — this deleted a working fused-Q/K/V export
  and cost a re-apply. Commit a change the moment it measures positive, or revert with
  `git stash push <file>` so the other edit survives.

- **Before any claim about GPU behaviour, compare `wubu_cuda.dll`'s mtime against `src/wubu_cuda_*.cu`.**
  `tools/build_gen_fast.sh` builds only the C11 engine, so an engine-only rebuild leaves the DLL
  behind, and the engine never says "DLL older than source" — it emits per-type `refused ty=N rc=-99`
  lines that read exactly like missing kernel support. Measured here: a DLL 27 h older than
  `wubu_cuda_quant.cu` produced "the GPU does zero work, there is no tandem path" as a published
  conclusion, when rebuilding it (`mingw32-make -f Makefile.win wubu_cuda.dll`, nvcc 13.5, sm_89)
  yielded 706048 bytes against the stale 657408 and the same run then printed `NT-GPU ok ty=8` and
  `GPU tier: engaged`. One `ls` prevents a whole wrong section.

## GPU kernel shape, and when to stop optimising

- **One warp per output column, looping the column's 256-element blocks in registers with a
  single write**, beat one warp per (column, block) with `atomicAdd`: 0.25 ms vs 0.35 ms for a
  15360x3840 IQ2_S matvec, and no per-call output memset. Fold sign bits into the grid bytes and
  use `__dp4a` for the 4-wide int8 multiply-add (one lane per grid entry: `lane = group*4 + entry`).
- **A rate gap between two quant formats is not a speedup opportunity until you measure what the slow one spends
  its time on.** Per-type accounting (`IN2_TIMETY`) showed the K-quants at ~105 GOPS against 12-23 for the low-bit
  formats, which reads as a 6x prize, and the same rows show NVFP4 + Q2_0 are 35 % of prefill time. They also show
  why: a 2-bit value costs a shift, an and, a subtract and a pack before any arithmetic runs, and measuring the
  expansion alone put it at **56 % of the dot** — so a perfect multiply caps that win at **1.79x**, not 6x. Measure
  the floor (rerun the loop with the multiply removed) before designing a kernel; the result is governed by format
  density, not by the instruction.
- **One warp per column only pays when a column has at least 32 blocks; below that, map two columns per
  warp.** The LM head and the q/k/v projections are 3840-wide rows = 15 QK_K blocks, so 17 of 32 lanes
  had nothing to do. Two columns per warp — lanes 0-15 and 16-31 take one each, `blk = lane & 15`,
  reduction stays inside each half — measured head **10.96 -> 6.53 ms** (36 -> 59 GB/s, 385 MB/token)
  and the attention phase **26.07 -> 23.59 ms**, token-identical. Scope it to `K / QK_K <= 16` and keep
  it beside the generic kernel: on the FFN's 60-block columns the same mapping is neutral-to-worse (see
  the ~40 %-of-peak bullet below), so one tile width for all shapes loses more than it wins.
- **When a quantized matvec sits at ~40 % of peak bandwidth, check the instruction mix before
  restructuring memory access.** On the IQ2_S kernel every memory-shaped fix measured
  neutral-or-worse: 2/4/8/16 warps per block are flat (76.7-78.8 GB/s), two columns per warp
  reaches 83 GB/s then falls behind, and a coalesced 3x32-byte block read with shuffles is
  *slower* (77.5 GB/s) despite fetching 96 B instead of 160 B per block. The actual cost was the
  hand-written `f16_to_f32_dev`: one call per lane per block, with a branch and a normalise loop
  for subnormals. `__half2float` (`#include <cuda_fp16.h>`) took the kernel from **78 to 100
  GB/s (+28 %)** with no other change, and the same edit covers every device kernel. Read the
  generated SASS or count per-lane ALU ops before writing another layout.
- **Bound a ceiling question with a rate the engine already achieves, before writing a new
  instrument.** When the open question is "how much headroom is left", an existing call that is
  already streaming answers it for free: the 262k-vocab head matvec moves 1.2 GB in 10.0 ms =
  **120 GB/s**, so a kernel sitting at 90-99 GB/s has ~25 % left, not 2x, and the restructure is a
  +1.5 tok/s decision rather than an open-ended one. A purpose-built probe is a second experiment
  with its own failure modes and can eat the whole round; only write one when no existing call
  already spans the access pattern you need to measure.
- **Benchmark streaming kernels with 2-3 rotating weight buffers.** Re-reading one 19 MB buffer
  reports ~240 GB/s from L2 hits; three buffers rotated report the true 76-100 GB/s the engine
  sees. Anything measured on a single repeated buffer overstates weight-streaming throughput.
- **A benchmark must use the engine's launch shape for every kernel it times.** Timing the q8_K
  quantiser with a single-block launch reported 38 us/call; the engine's one-warp-per-K-block
  shape costs a fraction of that, which sent a whole round of optimisation at the wrong target.
- **A cubic grid over (token, q-head, kv-head) rotates each head once per block, not once per
  head.** Launching `rope_kernel<<<dim3(1, n_q_heads, n_kv_heads), 128>>>` and running the Q loop
  and the K loop in *every* block rotates each Q head `n_kv_heads` times and each K head
  `n_q_heads` times. Symptom: one tensor of the pair is exact and the other is off (measured q
  wrong by ~12 max-abs while k and v matched to 1e-07), which reads like a math bug rather than a
  launch bug. Give each loop a slice guard — Q only when `blockIdx.z == 0`, K only when
  `blockIdx.y == 0` — or launch two grids. This is the CUDA form of the strided-write rule: the
  rotating head must be a function of ONE grid dimension.
- **A kernel that returns all zeros is usually a missing table upload, not a broken kernel.**
  Dot kernels read the IQ grids from `__device__` arrays populated by
  `wubu_cuda_upload_tables*`; skip the upload and every dot is exactly 0 while the launch
  returns success and the timing looks healthy. Any device-vs-CPU gate must upload the tables
  first, and a column of zeros in the result is the tell.
- **A narrow matvec costs host sequencing, not bandwidth — enumerate the wait sources before
  optimising.** Measure each one and record the elimination with its number: host wait policy,
  syncs per call, staging copies, allocation fragmentation, clocks and driver persistence, idle gaps
  between submissions. All of them are already tested and closed here, with the measurements in
  `references/decode-path-profiling.md` — pinning (no gain end to end, reverted), one-shot
  `upload+quantise+launch+download+1 sync` (0.265 vs 0.259 ms/call, neutral), 48-way allocation
  fragmentation (identical), clock throttling (63 C, no slow-down flags) and `nvidia-smi -pm 1`
  (`[N/A]` on this GeForce part). Do not re-test them.
  What survives is scheduling: the device idles while the CPU runs the sections that have no device
  implementation, and every submission after such a gap pays to resume (55-67 % utilisation through
  a whole generation). The per-stage split (`wubu_gpu_stage_report` under `G4_PROF`) sums to within
  8 % of what the weight traffic alone predicts, so the matvec lane is at its floor; the fix is to
  stop going idle — a device-resident half-layer, advantage scaling with the idle (65 tokens
  11.4 -> 13.5 tok/s, 200 tokens 9.8 -> 13.0) — not to rewrite the kernel.
- **After the fusions, decode issues a few dozen calls per token — measure per-call overhead before
  optimising a kernel's block decode.** Once q/k/v and the FFN each collapse to one submission this
  engine runs **49 matvecs per token** (48 x IQ3_S + 1 x Q3_K), and the o-projection still costs
  0.273 ms/call for a 0.045 ms kernel. Two kernel-level fixes — a compile-time-typed kernel (no
  runtime type switch in the block loop, 8 warps/block) and branch-free sign application (a
  16-entry `__constant__` byte-mask table plus `__vsub4` instead of eight conditional byte
  negations per 4-byte group) — measured **12.9 / 12.7 tok/s against 12.8 / 12.8 without**: neutral,
  reverted. A cheaper decode buys nothing when the cost is the launch plus the synchronising
  download; check the call-count-per-token before touching the inner loop.
- **Divide a section's milliseconds by the calls it claims before optimising inside it.** A
  section timer says nothing about whether it is timing what you think: tag the bridge with the
  current section (`wubu_gpu_tag`) and accumulate ms *and* call count per tag, then compare
  ms/call against the isolated measurement of that shape. This is how the o-projection's
  12.5 ms/48 calls became a defensible 0.259 ms/call instead of an "unexplained" number, and how
  an isolated bench that reported 0.110 ms was shown to be the unreliable one.
  A section can also report a *different* section's time: an early `goto` to a label that skips the
  timer reset folds the whole preceding block into the next bucket, which is how "attn norm+resid
  26 ms" got reported for an RMS norm over 3840 floats. Confirm attribution by A/B instead of by label
  — flip the block to its CPU implementation and re-read the number; if it does not move, the label is
  wrong, not the block. Here forcing the attention onto the host left the figure at 26.04 against
  26.32 ms, which is what proved the cost was the projections' idle lanes and not the attention.
- **An isolated bench with rotating buffers can still be optimistic when the engine interleaves
  CPU work between launches.** Three 3.1 MB buffers fit in L2; forty-eight separate allocations
  do not, yet both report the same 0.041 ms, while the in-situ call costs 0.259 ms. When bench and
  engine disagree by more than the transfer time, the difference is the schedule (idle gaps,
  resume latency), not the kernel — reproduce the interleaving before rewriting the kernel.
- **A composite that passes a numeric gate can still fail the token bar, and that is a shippable
  opt-in rather than a rejection.** A fused attention half-layer measured q/k/v/attn at 4e-07 and
  the projection output at 1.5e-05 against a CPU sequence, yet flipped a near-tie at the third
  token. Quantify the divergence per stage, keep the exact path as the default, and expose the
  faster one behind an env flag (`G4_ATTN_DEV=1`) with the measured gain in the commit and the doc.
  Then quantify how far it diverges before deciding: diff the generated token ids over a long run,
  not just the first flip — here **118 of 120 positions differed**, i.e. a different continuation
  rather than a marginal rounding difference. That count is what makes it opt-in instead of the
  default; a one-token difference that later re-converges would be a different decision.
  Silently shipping the faster path breaks the identical-token bar; discarding it throws away a
  measured 33 % at longer context.
- **Read the decoded text of the faster path before promoting it — token ids are not the quality
  signal.** With q/k/v, the FFN and incremental prefill all fused, the device half-layer ran
  **14.1-14.3 tok/s against 12.8-12.9** at 65 tokens (13.5 vs 12.0 at 257) and its arithmetic
  matched the CPU sequence to 4e-07 / 1.5e-05. Made default, it collapsed into a loop of control
  tokens (`237542, 236779, 236756` repeating) that decodes to `_`, while the CPU-attention path
  reached "This is a classic philosophical question". Same weights, same prompt, and every numeric
  gate passed. It was reverted to opt-in and stayed there for a long session on the theory that a
  per-layer deviation compounds off the model's manifold - that theory was wrong. The degeneration
  was a **dispatch fall-through**: the composite's q/k/v chain listed three type ids explicitly and
  sent everything else to a generic kernel that does not implement IQ2_XS and answers with zeros and
  `rc=0`, so the five layers with an IQ2_XS `attn_k` attended on an all-zero K. With one shared
  type-to-kernel dispatch it became the default: **14.3 tok/s at 65 and 13.5 at 257** (from 13.1 /
  12.4), token-identical 24/24 on six prompts, first divergence at token 31 of a 40-token run.
  Diff ids *and* decode them; a speedup that degrades the continuation is a regression, not a
  speedup - and when a large residual survives every precision fix, suspect a path that never ran.
  Corollary: "identical tokens" is a within-path regression gate, not a claim that the device path
  reproduces the CPU reference — running with `G4_GPU` unset takes the CPU fallback at 5.3 tok/s and
gives a different continuation (193634 rather than 37475 at position 22). Never compare a run that
dropped `G4_GPU=1` against device numbers and call it a regression.
- **A device-resident layer needs its CPU routines mirrored and gated first, and its KV budgeted.**
  Mirror RMS norm, residual add, RoPE and attention from the CPU bodies and gate each element-wise
  against a transcript of that function (measured worst_abs: 3.6e-07 / 6e-08 / 2.1e-06 / 6e-07).
  The KV cache is the binding constraint on a small card: `kvd floats x positions x 2 x layers`
  is 8 KB per position per layer here, i.e. 3.2 GB for a 4096-token context across 48 layers — not
  available beside 4 GB of resident weights on 6 GB. Budget it (256-512 positions, ~192-384 MB),
  fall back to CPU attention past the budget, and say so in the commit instead of evicting weights
  or failing on a long context.
- Engine flags that exist for this: `G4_GPU=1` (opt-in device path, CPU stays default),
  `WUBU_GPU_STATS=1` (per-type calls/ms for GPU and CPU paths, plus a forward-vs-sample split) and
  `G4_PROF=1` (per-section ms per decode token from inside the CPU forward: norm+qkv, qk
  norm+rope, attention, attn out+resid, ffn proj/gelu/norm, head, plus per-type decode matvec
  counts). `tools/bench_gpu_stages.c` calls the DLL's `wubu_cuda_bench_stages` /
  `wubu_cuda_bench_wpb` for isolated per-stage timings.
  Kernel-porting workflow and per-type block-format traps live in the
  `inference-engine-absorption` skill (its quant-kernel-porting reference file).

## GPU compute doctrine, project-wide: DMA discipline + Vulkan coopmat GEMM (not cuBLAS M=1)

Two failures cost a full session and both are project-wide, not per-lane.

**1. The DMA sin: never a synchronous, per-op, pageable round trip.** Measured on this host
(`tools/dma_test.cu`, 2000 small GEMMs 2304x3072 N=1):
- per-call `cudaDeviceSynchronize` = **64.5 us/call** vs **30.7 us/call** enqueue-only = **2.1x**.
  A device matvec that syncs after every call burns ~65 ms/token on ~2000 calls and *loses to the CPU*
  even when the weights are already in VRAM. This is the single biggest reason a per-tensor device lane
  ties or loses. Use one sync at the end (or an event), never one per op.
- pageable (`malloc`) vs pinned (`cudaHostAlloc`) H2D on this laptop PCIe: **12.0 vs 13.4 GB/s (1.1x)** —
  the desktop "2x pinned" does NOT reproduce under WDDM here, so pinning alone will not rescue a lane;
  the sync is the real cost. `cudaMemcpyAsync` on pageable memory is silently synchronous (no overlap).
- Rule: for any device path, one submission + one sync per stage, weights/activations **resident** on
  device, advanced via events; the CUDA equivalent of Vulkan's one `vkQueueSubmit` per layer. CUDA graphs
  helped less than enqueue-only here (52.4 vs 30.7 us/call) because 2000 identical N=1 nodes still pay
  per-node GPU overhead — graphs pay off with many *distinct* small kernels, not a repeated GEMM.

**2. cuBLAS at N=1 is a GEMV and can never use tensor cores** — it is memory-bound, so it ties the CPU
DRAM read no matter how clean the DMA. The optimal the project ALREADY has is **WuBuMM's Vulkan coopmat
GEMM** (`shaders/gemm_coopmat_f16.comp`, host `wubumm_vk_gemm_coopmat_v6` in `src/wubumm_vk2.c`,
measured **5.57-6.11 TFLOPS** on FFN shapes). Learn it, do not re-derive:
- one subgroup per **16x16 output tile**, `coopmat<float16_t,Subgroup,16,16,MatrixUseA/B>` +
  `float` accumulator (the 16x16x16 f16/f16/f32 config); `local_size_x=32`.
- **Load the A tile ONCE per K-step and reuse it across the 4 N sub-tiles.** The naive version reloaded A
  per 16-wide tile so A traffic scaled with N/16 -> **1.96 TFLOPS**; sharing A -> **5.57-6.11 TFLOPS (3x)**.
  That is the arithmetic-intensity law in one line: reuse the tile you already staged.
- W is `[N,K]` row-major == col-major `[K,N]` -> `coopMatLoad(..., ColumnMajor)` gives B[k][n] with **no
  transpose**. `coopMatMulAdd` RETURNS its result (no in-place accumulate). glslang 16.4 has no
  `coopMatFill` -> caller ZEROes C and loads it as the zero accumulator. Shapes must be multiples of 16
  (H3: M=944,N=28672,K=5376); pad, do not branch inside the K loop.
- **Tile law (measured, L108/L109): weight re-reads scale as M/tile_M.** v6 128x64/4 warps sits at
  17% tensor + 44% DRAM peak at once -> "the limiter is work-in-flight"; v9 (8 warps, 128x64) halves the
  weight re-reads and is 2.23 s faster end-to-end, bit-identical; v10 16 warps/128x128 is the next step.
  v7 removes the shared-memory staging (deletes 10,752 staging instructions + 336 barriers per 32 MMAs);
  v8 pads staging rows 32->36 halves to kill 8-way bank conflicts. Dispatch is ONE `vkCmdDispatch` per
  GEMM with weights persistent in device-local buffers.
- **Therefore single-token decode (M=1) is fundamentally memory-bound and a better GEMM will not fix it.**
  The lever is **batching** to raise M (speculative/multi-token draft, prompt batching, or expert-grouped
  GEMM where M = tokens routed to one expert), so each weight read serves M>=16 rows and the coopmat
  tensor-core tile engages. This is exactly the `M`-row prefill rule below, generalised: decode is bounded
  by bytes, prefill by arithmetic intensity.
- **Do not write new CUDA for wubuwizard's GPU compute.** The project's GPU stack is Vulkan (WuBuOS
  `src/hosted/wubu_vulkan*`, WuBuMM `shaders/*.comp`), nvcc objects cannot link with MinGW ld (item 9),
  and cuBLAS is the wrong backend for the one shape that matters (M=1). Read the WuBuMM coopmat shader
  before designing any GEMM; it is the reference optimal for this hardware.
- **MEASURED on this Ada laptop (both backends, K=2304): naive/fallback coopmat is ~6-10x slower than cuBLAS,
  but that is NOT a fair Vulkan verdict - the device runs 64-wide subgroups and the correct kernel fails.**
  cuBLAS f16 tensor cores: M=1 455 GF/s at N=3072 -> 17,882 GF/s at M=128; N=8192 (>L2) M=1 = 181 GB/s
  (full VRAM) = 14x the CPU's ~13 GB/s DRAM read. WuBuMM coopmat measured 0.34-2.74 TFLOPS (cos 0.999999993,
  PASS) - BUT its v10 (the CORRECT 128x128 + 16 KB shared-staging kernel) **fails pipeline creation here
  (VK_ERROR_INVALID_SHADER_NV)** and the host never pins `requiredSubgroupSize`, while `vulkaninfo`/a probe shows
  this RTX 4050 has **subgroupSize=64** (min 32, max 64; subgroupSizeControl=true) and 15 coopmat configs **all
  subgroup scope** incl. 16x16x16 f16/f32, **no workgroup scope** (so VK_NV_cooperative_matrix2 is unavailable).
  So the 6-10x number is the FALLBACK path (v6/SMEM; v7 even deletes shared staging, the documented anti-pattern),
  not a verdict on coopmat. **Do not repeat the claim that 'CUDA is 6-10x faster than Vulkan' - it is a rigged
  comparison.** The honest statement: naive/fallback coopmat = 0.34-2.74 TFLOPS here, cuBLAS up to 17.9 TFLOPS,
  and the gap is TILING + subgroup width. Enumerate configs first (`tools/probe_coopmat_props.c` pattern:
  vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR) - never assume warp=32 or 16x16x16.
- **Coopmat REQUIRES large workgroup tiles + cooperative global->shared staging; subgroup-tile used naively is
  documentedly slow (Khronos).** Reference pattern (Khronos/NVIDIA Vulkanised talk): 8 subgroups split a 256x256
  tile into 8x 128x64 (K=32), cooperate to copy A(256x32)+B(32x256) into shared, each subgroup loads from shared ->
  **21.8 TFLOPS on an RTX 2070** vs low single digits naive. **TESTED AND FALSIFIED: pinning
  `requiredSubgroupSize=32` (via VkPhysicalDeviceSubgroupSizeControlFeatures + the per-stage
  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo) took effect but did NOT change perf - so subgroup width
  is RULED OUT as a cause of the slow numbers — BUT it WAS the cause of SILENT WRONG RESULTS: variants written
  for warp==32 (`local_size_x=128` = 4 warps) returned cos 0.32-0.35 unpinned and cos 0.999999993 with
  `requiredSubgroupSize=32` on the same binary/inputs, because on a 64-wide-subgroup device 128 threads is only
  2 subgroups and half of every tile is never written. **Default behaviour now: query
  `VkPhysicalDeviceSubgroupSizeControlFeatures/Properties` at init and pin `requiredSubgroupSize=32` whenever
  `minSubgroupSize<=32 && maxSubgroupSize>32`** (env override = do not pin). All five coopmat variants then pass
  at M=64 and M=256. Two-stage truth, keep both halves: subgroup width is NOT a perf lever and NOT why shader 38
  failed to create; it IS why warp-assuming shaders silently computed garbage.
- **`VK_ERROR_INVALID_SHADER_NV` ALWAYS has a reason - never write "unknown reason".** The VkResult spec says it
  means "failed to compile or link; details reported via VK_EXT_debug_report if enabled". Procedure that works:
  (1) enable `VK_LAYER_KHRONOS_validation`; (2) call **`vkCreateDebugUtilsMessengerEXT` and KEEP the messenger** -
  a messenger passed through `VkInstanceCreateInfo.pNext` only fires during vkCreateInstance/vkDestroyInstance, so
  pipeline failures stay invisible; (3) when elevated the loader IGNORES `VK_LAYER_PATH`, so register the manifest
  under `HKLM\SOFTWARE\Khronos\Vulkan\ExplicitLayers` (REG_DWORD 0); (4) reproduce ONE SPIR-V blob standalone with
  configurable push-constant bytes / buffer count / extensions / apiVersion and bisect there.
  **Real case (WuBuMM):** "shader 38 failed pipeline creation" was `gemm_i8_tiled_shader` (5688 B) registered with
  **3 buffers / 6 push words** while the blob declares **4 buffers (binding 3 = "C") + a 32-byte push block** ->
  validation `VUID-VkComputePipelineCreateInfo-layout-07988` ("uses descriptor Binding 3 but the binding was not
  declared") -> NVIDIA returns INVALID_SHADER_NV. Registering 4/8 fixed it. Same sweep also found a real pNext bug:
  `tail` was `&v12` instead of `&st16`, so appending the coopmat feature OVERWROTE `v12.pNext` and dropped
  `VkPhysicalDevice16BitStorageFeatures` from `VkDeviceCreateInfo` - `uniformAndStorageBuffer16BitAccess` was never
  enabled despite querying as supported (`VUID-RuntimeSpirv-uniformAndStorageBuffer16BitAccess-06332`), which kills
  any shader with f16 inside a push-constant block.
- **Lesson for register-site authoring: the precompiled Slang blobs and their `register_shader(ctx, blob, size,
  buffers, push_words)` args drift.** Mismatches do NOT fail at module creation - they fail at
  `vkCreateComputePipelines` with no message. Verify each blob's real binding count and push-block size when a
  shader reports a pipeline failure.
- **Batching M is the universal lever for BOTH backends, and M=1 is memory-bound on either.** 455 -> 17,882
  GF/s (cuBLAS, M=1->128) and 0.34 -> 2.74 TFLOPS (coopmat, M=16->256). Decode (M=1) is bytes-bound; prefill /
  speculative / expert-grouped (M>=16) is where tensor cores pay.
- **The GPU is NOT bandwidth-limited against the CPU here, so a tied/losing resident lane indicts the
  overhead, not physics.** M=1 reads the 37.7 MB weight at **181 GB/s (full VRAM)** = **14x the CPU's ~13 GB/s
  DRAM read**. A correctly-overlapped resident lane must therefore beat the CPU on the weight read; the measured
  2.1x per-call `cudaDeviceSynchronize` penalty plus host round trips were the entire blocker.
- **Installing the toolchain when you are admin:** `winget install --id KhronosGroup.VulkanSDK -e
  --accept-package-agreements --accept-source-agreements --disable-interactivity` installs to
  `C:/VulkanSDK/<ver>` (headers `Include/vulkan`, lib `Lib/vulkan-1.lib`). Building WuBuMM's coopmat test with
  MinGW gcc needs `-include '<scratch>/prelude.h'` carrying `static int up_pipe_on(void);` (a missing forward
  decl is a hard `static declaration follows non-static` error, and `-include /tmp/...` fails because MSYS
  path conversion is off - pass a native `C:/...` path).

## Phase attribution, and what "faster" for a RAM-resident model actually needs

- **A section-timer sum that is far below wall means the weight reads/dequant are not timed — attribute
  the real split before choosing an optimisation.** An `IN2_PERF` phase dump (prints `in2_fph[8]`)
  summed to 37 ms/token on a 226 ms/token decode: the reads/dequant/streaming the section timers do not
  cover was ~188 ms/token. A plan aimed at the dense compute the timers *do* name (an f16 dense lane)
  therefore targets ~10 % of the decode and is not the win it looks like. When the split is incomplete,
  instrument bytes-read/time on the weight path (or bisect by stubbing experts vs dense) before building
  the wrong thing.
- **Do not rationalise a CPU-bound ceiling from a partial measurement — when the user calls out "you
  are not doing proper GPU acceleration", the fix is to read the actual reference kernel and build it,
  not to re-derive the wall.** The working answers for a RAM-resident model live upstream/in WuBuMM:
  keep weights **resident** in VRAM and fuse the whole per-layer chain into one device submission
  (WuBuMM's "ONE vkQueueSubmit kills the per-layer cost"; the Gemma `qkv3`/`ffn3` fused lanes are the
  same pattern). A per-tensor device matvec carries per-call overhead (lock + activation H2D + launch +
  result D2H) that at M=1 equals the CPU's DRAM read of the same weights, so it ties no matter how many
  types you cover — the win is fusion, not coverage.
- **f16 is a compute lever, not a bandwidth lever.** Two f16 bytes/value is ~3.6x the bytes of an
  IQ2/K-quant weight (~0.55 B/value), so staging a quantized tier to two-f16 RAISES bytes. It helps only
  if the tier fits resident (reads stay in VRAM) AND tensor cores beat the CPU dot for the same K.
  Residency is the gate: the non-expert tier (tandem_budget.py, 1084 MiB IQ2 -> ~3.9 GB f16) plus KV and
  traffic fit ~5.0 GB free VRAM only just, so measure the actual resident footprint before promising
  a speedup.
- **f16 dense lane, MEASURED: the f16 compute is NOT 1:1 in absolute terms, but its error is COMMON-MODE,
  and that is why greedy tokens survive.** A resident single-f16 lane (dequant every non-expert tensor to
  f16, `cublasGemmEx` f16×f16→f32-accum) is token-identical to the CPU oracle on this engine. Verify it
  the way that has teeth: (1) dequant-vs-engine dot over ~50 random q8_K activations — a near-cancelling
  dot inflates RELATIVE error, so treat >1e-6 as fp32 summation order, not a transcription bug; (2) lane
  logits (f16 cuBLAS) vs exact-f32 double-accum reference over several activations, reporting err@top1 and
  err@top2 separately. When they are near-equal (err@top1 ≈ err@top2, difference ≈ the margin) the error is
  common-mode and argmax is preserved even at a 0.007 margin — the absolute logit error on large-magnitude
  outputs can be ~3.0 and still be safe. Confirm with the oracle gate running UNDER the env
  (`IN2_GPU_F16=1`), never with the local number alone.
- **Scope a dense lane by its share of the token before building it.** On a MoE model the non-expert dense
  tier is ~24 ms of a ~350 ms/token budget (~7 %), so a perfect f16 dense lane measures ~2 % overall —
  expert (MoE) traffic dominates. The 1.4x belongs to the dense TIER; never quote it as a model speedup.
- **A device-matvec hook goes at the single-threaded batched entry, not the per-token one inside the omp
  region.** The decode's dense path is the batched `in2_matvec_nt` (wq/wk/wv/wo/gate/...), which
  parallelises tokens and calls `in2_matvec_quant` inside the OpenMP region — a hook in `in2_matvec_quant`
  guarded by `omp_in_parallel()` never fires, and one without the guard races the DLL's shared activation
  scratch (not thread-safe). Hook `in2_matvec_nt` at the top (before its own OpenMP), dispatch each token
  serially, return only if EVERY token succeeded else fall through untouched. Confirm the hook actually ran:
  a `scanned N tensors` line without a `HIT` line means it fell back (check the size-mismatch: a tensor
  matvec'd in row-chunks has `n_in*chunk*2` bytes, not the whole tensor's).
- **cuBLAS `alpha`/`beta` under `CUBLAS_COMPUTE_32F` must be `float*`, never `__half*`.** A half pointer
  makes cuBLAS read 4 bytes from 2 and every output returns NaN while `cublasGemmEx` returns SUCCESS —
  indistinguishable from a broken kernel until a standalone dlopen test prints the values. Use
  `float one=1.0f, zero=0.0f;`. Building the DLL for cuBLAS needs `-lcublas` added to the `wubu_cuda.dll`
  link line (it is `-lcudart` only by default); pass **native `C:/...` paths to `LoadLibraryA` and to
  nvcc-built exes** — MSYS path conversion is disabled here, so a `/c/...` argument yields
  `load fail 126`; and both `bin` and `bin/x64` must be on PATH for the cublas/cudart deps.
- **WuBuMM's f16 "endian wrapping" rule, in two DISTINCT cases — do not conflate them.** (a) *Split
  precision* of ONE value (`x = hi + lo/2^11`, hi=f16(x), lo=f16((x-hi)*2^11), measured 8e-8/4e-7 vs
  f32) keeps `hi` and `lo` in **separate** f16 buffers; packing THAT pair (two halves of one number) into
  a uint32 is the documented trap. (b) *Storage/stream packing* of two INDEPENDENT f16 words into one u32
  is a pure layout transform and is bit-exact: on little-endian x86 the first word is the LOW half,
  `u32 = w[2j+1]<<16 | w[2j]` — verified round-trip exact over all 646 tensors. Wider loads read whole
  f16 words and are endian-free either way. **bf16 decode is a BIT REINTERPRET, never a numeric cast:**
  bf16 is the HI 16 bits of an f32, `u=(uint32)bf16<<16; memcpy(&f,&u,4)`; `(float)((uint32)bf16<<16)`
  decodes 1.0 (0x3F80) to 1.065e9 — the exact bug WuBuMM fixed (audited over all 65,536 patterns). Keep
  the residual stream and RMSNorm statistics f32 (an H3-class residual overflows f16 ~7.6x), and note
  bf16 is **emulated** on Turing/Ada parts — f16 is the only tensor-core path. Storing ALL weights packed
  as u32 hi/lo and streaming them through a WuBuHIVE `wb_hive` ring instead of holding them resident:
  `references/hive-ring-weight-streaming.md`.
- **A bit-identical device matvec reproduces the CPU reference's exact accumulation, not the same
  reference family.** ggml-faithful Q8_K-activation dots (`row_dot_iq2xs`) fold the per-half scale
  **inside int32**, do one float `fma(dx*db, block_int, acc)` per block per lane, combine the lanes in
  the specific `hsum` pairwise order, and fold the format constant (`0.125`) **once at the very end**. A
  device kernel that folds scale+const+d*db into float per 8-element chunk engages through an opened
  type-gate, stays at CPU speed, and diverges tokens by a 64-token run. `__half2float` already matches
  the CPU's `h2f` (exact IEEE fp16->fp32), so the divergence is purely accumulation order. Enable a type
  in the resident gate only after its full 64-token IDS is identical — never after one tolerance number.

## Decode path: the six things that actually moved the number

Ordered by measured payoff on the 12B IQ2 model. Each one is a rule, not a story — see
`references/decode-path-profiling.md` for the numbers and the recipes.

1. **Prove where the time is before touching a kernel.** `G4_PROF=1` gives per-section ms/token;
   `WUBU_GPU_STATS=1` gives per-type GPU/CPU ms and call counts. "The rest must be norms and
   routing" is a guess that was wrong twice: the remaining time was matvec work that had been
   starved, then a serialised attention loop.
2. **A per-layer loop guarded by `#pragma omp parallel for if(N > 1)` runs single-threaded during
   decode** (N == 1 always). Parallelise over the *flattened* work item — `(token, head)`, not
   `token` — for blocks big enough to pay for it: attention went 8.4 -> 5.2 ms that way. But do
   **not** apply it to small per-layer blocks: the Q/K head norms went 3.5 -> 9.5 ms because two
   OpenMP fork/join pairs per layer (~60 us each, ~96 per token) cost more than the 16x128-element
   norms they distribute. Never nest a `#pragma omp parallel for` inside an outer parallel loop —
   one such nesting took a 3.5 ms block to 33 ms.
3. **Fuse the whole per-layer chain into one device round trip, and check the precondition
   completely before staging anything.** gate+up+gelu+down as one call with the GELU as a device
   kernel: FFN 48.1 -> 37.6 ms, the CPU-side GELU 7.5 -> 1.8 ms. Mirror that GELU's exact form
   when you move it (`ggml_gelu` is the erf form; this engine's helper is *named* `g4_gelu_tanh`
   but implements erf, and a tanh-approximation kernel diverges ~1e-3 per element). A fusion that checks its
   precondition lazily runs the work twice (staged path *and* fallback) and is slower than not
   fusing at all — qkv 22.4 -> 28.4 ms until the eligibility test moved before the first stage.
4. **Confirm completeness with per-type call counts, not with aggregate timing.** Printing
   "202 matvecs/token, 202 on GPU, 0 on CPU" is what proves the device path is complete; the
   aggregate hid five IQ2_XS matvecs still on the CPU, and an earlier counters-at-entry bug
   reported 202 *CPU* calls when there were five. Increment per-type counters at the branch that
   actually runs (after the GPU attempt returns non-zero, or in the GPU success path) and print
   the per-type totals so a wrong aggregate is visible.

5. **Give every fused device entry point a quant type per tensor, not one for the group.** A fused
   path keyed on a single ggml type silently excludes every layer whose tensors disagree — and a
   real model disagrees (`attn_q` IQ2_S, `attn_k` IQ3_S, FFN gate/up/down mixed), so most layers
   fell back to three separate round trips while the fused path looked wired. The tell is per-tag
   call counts: 2.5 device calls per layer where 1 was intended. Parameterise the entry point with
   a type per projection (`wubu_cuda_qkv_dev3`, `wubu_cuda_ffn_dev3`) and dispatch inside it; keep
   the old single-type export delegating to the new one so existing gates keep linking. Measured:
   norm+qkv 16.3 -> 12.6 ms, FFN fallback gone, decode 12.1 -> 12.8 -> 13.2 tok/s, tokens identical.
6. **Vectorise a CPU reduction without changing its accumulation order — and re-check tokens after
   every loop restructure.** Rewriting the attention value loop from `d`-outer / `kp`-inner to
   `kp`-outer with `out[d] += w*v[d]` is bit-exact (independent output lanes, `kp` still ascending)
   and took the attention section 7.4 -> 4.6 ms at 32 tokens and 29.1 -> 9.0 ms at 256, which
   flattened the context curve.   In the *full*-attention body the `kp`-outer rewrite flipped greedy token 22 even though the algebra
   is identical (the compiler applies different rounding), so that one stays `d`-outer — but `d`-outer
   was **not** vectorised the way an earlier version of this rule claimed. It read `cache->v[kp*kvd +
   kv_h*hd + d]` at a **stride of kvd floats (16 KB)**, so every inner iteration was a cache miss:
   measured at 1407 positions the attention section was 102.89 ms of a 174.85 ms decode step. Register-
   blocking **eight d values at a time** keeps each element's accumulation order over `kp` identical
   (bit-exact, tokens unchanged) while making the V reads contiguous 8-float chunks: **attention
   102.89 -> 37.47 ms, layer total 174.85 -> 100.48 ms, decode at 1407 tokens 5.1 -> 9.7 tok/s.** So
   the rule is not "leave this loop alone" — it is "fix its access pattern without changing the order of
   any one element's sum". Still closed: dropping the OpenMP region for the single-token case (12.5 vs
   12.8 tok/s), a persistent scores buffer instead of per-layer `malloc` (4.01 -> 3.97 ms), and fusing
   the two q heads of a kv group into one thread to halve KV reads — that one is bit-exact and halves
   traffic, but it also halves the parallel iterations (16 threads to 8 on a 12-thread CPU) and measured
   9.0 against 9.7 in a non-interleaved run, so it was reverted as **inconclusive**; re-open it only
   with an interleaved A/B and only if the thread count can be kept whole.
7. **Quote decode at a long context as well as a short one — the short number hides the real curve.**
   Every rate published here was at 65-129 tokens, where attention is a rounding error; at 1407 tokens
   the same build decoded at **5.1 tok/s, a 3x collapse**, and it took a linked note about KV memory to
   prompt the measurement at all. KV traffic scales with context and the cache is f32 here
   (~1.04 GB at 1407 positions across 8 full x 1407 + 40 sliding x 1024 window), so treat 129-token
   decode as one data point and 1407-token decode as the one a user feels: `-p 1407 -n 32`. The memory
   arithmetic is worth doing before optimising attention — heads x head_dim x positions x k,v x 4 B x
   layers — because it predicts the collapse and names the fix (quantise the cache, or stop reading it
   twice) without a profiler. If a `__attribute__((optimize("O2", "no-tree-vectorize")))` is needed to keep
   accumulation order, put it on a separate helper called from inside the parallel region — on the
   function that contains the `#pragma omp parallel for` it hangs or segfaults.

## Localising a device path that disagrees, and what counts as a result

- **Capture the buffer the path that ran actually filled, and read the stage you think you are
  reading.** A probe that fetched the attention row through `wubu_gpu_get_attn_dump` in stage-only
  mode read stale data — that capture belongs to the fused path, which does not run there — and
  reported differences over 100; the stage-only call had already downloaded its own row. A
  comparison placed *before* the CPU o-projection compares against the pre-attention activation and
  looks equally catastrophic. Both were instrument bugs, not engine bugs: check which stage wrote
  the buffer before believing a number that large.
- **Check which buffer each stage writes before suspecting arithmetic.** `gelu_mul_kernel(g, u, n)`
  stores its product in its **second** argument. `ffn_mrow_impl` ran it as `(dg, du)` and then
  quantised `dg` for the down projection, so the batched FFN consumed the raw gate instead of
  `gelu(gate)*up`. Every component measured correct in isolation — Q8_K byte-identical between the
  M-row and M=1 launches, both M-row matvecs within 3e-07 of the decode path — while the assembled
  path was 110% wrong. That pattern (components exact, assembly wrong, degenerate repeated tokens)
  is wiring, and the fix is to read the buffer each stage feeds, not to re-examine the kernels.
- **A config that faults in one build and merely returns wrong numbers in another is a memory error, not
  precision.** The same flags at `-O3` produced SIGSEGV and at `-O1` exited normally, emitting a wrong token at the
  same position — identical input, one build level apart. That asymmetry means a read or write outside the intended
  region: it lands in mapped memory when unoptimised and off the end when optimised. Stop bisecting numerics and
  look for an unbounded index (an expert gather needs its guard row for exactly this), and treat a build-level flip
  in behaviour as the signature of this class rather than a data point about precision.
- **Separate the kernel from everything wrapped around it by feeding it a caller-supplied slab.** When a quantized
  device path disagrees end to end, add an export that runs the *same* kernel on bytes the caller passes and hands
  back `y`, then compute the reference with the engine's own CPU kernel on those identical bytes. Measured this way
  the IQ2 kernels agreed to **6e-08** while the same tensors through the resident cache were wrong on ~70 % of rows —
  one run named the cache after nine rounds of engine-level instrumentation had not. Two preconditions: the probe must
  upload the tables itself (a self-test that runs before `in2_gpu_init` has loaded the grid reports exactly 0 and
  looks like a broken kernel), and the synthetic weights need valid fp16 block scales or random bytes give NaN on
  both sides and prove nothing.
- **Test a cached path against a stateless one on identical inputs before reading anything into a miss/hit guess.**
  Add an env branch that calls the same kernel with no slot, no eviction and no hit detection, then diff both against
  the  CPU row by row: **242/242 exact stateless against 114/242 cached on the same bytes** is evidence about the
  cache, not about the arithmetic. Report per-type medians, not just a total — a median relative error of exactly
  1.000 means the output is all zeros (nothing was computed), which is a different defect from a wrong value.
- **When a device path is wrong for a random-looking fraction of calls, run it single-threaded before you touch
  anything else.** A failure rate that is uniform across tensors, layers and quant types is not a data defect; it is a
  per-call decision, and concurrency is the first candidate. The same build measured **111-114 of 242 expert rows
  correct at 8 threads and 242/242 exact at one thread**, on identical slabs with the same kernel. The resident tier
  kept one activation staging buffer, one pinned copy and one output buffer for every caller while the engine called it
  from OpenMP threads, so one thread overwrote the activation another was still using — and the kernel, proven correct
  on caller-supplied bytes, faithfully returned the wrong answer for the mixed-up input. That explains every symptom
  that had sent earlier rounds after slices, eviction and pointer keys: per-call, uniform, unaffected by bounds guards,
  and exact whenever the call happened to be serial. Put `IN2_THREADS=1` on the suspicion list before a bisect.
- **A lock must guard the function that does the work, not the wrapper that delegates to it.** The old pointer-keyed
  export is a one-line back-compat wrapper calling the identity-keyed one; putting the RAII guard on the wrapper made
  it re-enter its own lock and hang. Also: **nvcc's Windows host has no `__sync_lock_test_and_set`** (it is MSVC's
  cl.exe, not gcc, even when the engine links with MinGW), so use `std::atomic<int>` with `compare_exchange_weak`, and
  release through an RAII destructor — hand-wrapping every `return` in the entry misses the ones added later, and a
  missed unlock is a hang with no output.
- **Never strip text out of a repo source with a global string replace; revert and re-apply one minimal patch.**
  `s.replace('{ res_unlock(); ', '')` to undo an experiment also ate the destructor body and a second copy of the
  pattern three hundred lines away, turning a working file into a cascade of `expected a declaration` errors that look
  like a toolchain fault. `git checkout -- <file>` back to the last green commit, then re-apply the intended change as
  one anchored replacement, then grep the new symbol back.
- **A device cache keyed on the host pointer is unsound for sliced tensors.** The caller stages a miss into a
  per-call buffer that the allocator hands back at the same address for every slice of the same size, so two experts
  of one tensor collide on `(pointer, byte_count)` and the second call is served the first one's weights. Key on a
  stable identity — tensor file offset plus element offset — and keep the pointer key only for whole-tensor callers;
  carry the id as an extra parameter on a *new* export and leave a wrapper on the old name so existing callers keep
  linking. Verify the identity actually fixes things: this change was correct, kept, and moved the bad-row count from
  170 to 166 — real defect, not the cause.
- **A hot path with two near-identical device call sites will take a scripted patch on the wrong one.** This engine
  has a per-token site using `src` / `ty_mv` / `boff` and a batched site using `base` / `ty`; two anchors built from
  the shared condition text landed on the batched site and each produced a segfault that looked like a kernel bug.
  Put a variable unique to the site *inside* the anchor, grep the new symbol back afterwards, and prefer adding a new
  function over widening a shared condition when the two paths differ only by local names.
- **Compare a row difference after the projection before calling it an error.** Per-layer attention
  rows differed by 17-20 % of scale on six of 48 layers while the continuation stayed identical: a
  sharply peaked attention distribution shifts weight between keys carrying similar values, so the
  projected vector barely moves (2.4 absolute in the row -> 0.49 after the o-projection). Project
  both rows through the same CPU matvec and report that figure; a raw row diff overstates the error
  and sends the hunt after a defect that is not there.
- **When two pure configurations each match the reference and a mixture of them does not, the
  residual is at the arithmetic floor — stop tuning.** Force one half onto the CPU with a flag
  (`G4_FFN_CPU`) to separate them: CPU-only and device-FFN+fused-attention both reproduced the
  reference for 24 tokens, while fused-attention+CPU-FFN parted at token 22. Three configs within
  1e-07 of each other, so which pair agrees first is decided by which components share a rounding
  path — an integer `dp4a` device matvec can never be bit-identical to a float CPU one. Say that in
  the doc with the numbers and stop; the remaining percent is not reachable by kernel work.
  Scope that rule to disagreements at the rounding floor: a mixture that emits **degenerate text**
  while both pure configurations reproduce the reference exactly is not the arithmetic floor and must
  not be filed as one — that is an unexplained state bug, and the honest record is "mixture is broken,
  cause open" rather than "residual is at the floor".
- **Commit messages: write to a fresh scratch filename every time.** `git commit -F <path>` against a
  path that already exists from an earlier session commits that *old* message verbatim — a refused
  overwrite still leaves the stale file in place — and the log then describes work that was not
  done. Use a new filename, then read `git log --oneline -1` back and confirm it matches before
  pushing.

- **Read the model's own reference implementation before bisecting numerics, every time.** The spec is
  the model's reference code, not another engine's loader: `transformers/models/<arch>/modular_<arch>.py`
  in `huggingface/transformers` (the shipped `modeling_<arch>.py` is generated from the modular file),
  plus the repo's `config.json` and model card. Read the op order there and check it against the fused
  path before hunting a numeric difference. For Gemma 4 it is Q -> q_norm -> rope, K -> k_norm -> rope,
  V -> `ggml_rms_norm` with no learned weight and no rope, then attention with
  `hparams.f_attention_scale`. "The composite applies a different order than the model wants" is a
  hypothesis that costs a round; this one was checked and dismissed in one fetch, which is what turned
  the hunt toward the KV cache and the window span. **llama.cpp is a sanity check for ops it fully
  implements, never the spec and never the comparative target** — it lags an architecture for weeks
  after release and can be a deliberately partial implementation (its `inkling2` runs a single pass with
  no loop driver at all), so a port validated against it is validated against a fragment of the model.
  The loop semantics a naive re-run gets wrong are in `references/new-model-family-onboarding.md`. For Gemma 4 it is Q -> q_norm -> rope, K -> k_norm -> rope, V -> `ggml_rms_norm`
  with no learned weight and no rope, then attention with `hparams.f_attention_scale`. "The composite
  applies a different order than the model wants" is a hypothesis that costs a round; this one was
  checked and dismissed in one fetch, which is what turned the hunt toward the KV cache and the
  window span.
- **Gate every layer shape the model actually has, at real dimensions.** The 12B mixes full-attention
  layers (head_dim 512, 1 KV head, q_dim 8192, rope base 1e6 with only ~25 % of the positions
  active) and sliding layers (256, 8 KV heads, q_dim 4096, base 1e4). A composite that passed a
  scaled-down fixture (hidden 256 / hd 64 / 2 KV heads) was wrong at full width, and a gate
  parameterised only by the first shape reports PASS while the other kind breaks every layer. Run
  each shape the model has; small fixtures hide size-dependent bugs.
- **Prime a device cache on a successful append, never on position.** At position 0 `kv_len` is 0
  (the CPU cache is not sized yet) so the fused call is skipped — but the layer had already been
  flagged primed, so the one-time upload never ran and every later token attended over an
  uninitialised device row 0. Set the flag where the append returns success, and re-check the
  token sequence afterwards: this moved the fused continuation from wrong-at-token-0 to matching
  two tokens.
- **Derive an attention span from the position; never clamp it by a cache size you read before the
  append.** `cache->size` on this engine is how many rows have been *allocated* so far, which at
  position p is p — so `kv_len = min(size - 1, pos) + 1` silently drops the current token and the
  fused path computes attention over the wrong window while every returned tensor (q, k, v, the
  device rows) still matches the reference. The tell is a stage that agrees element-wise but whose
  attention output is off by O(1). Compute `pos + 1` (or `pos - window + 1`), keep the CPU body as
  the definition of the span, and gate the two against each other at p = 1, where the difference is
  one row.
- **Bisect by layer class before concluding "numerics", and decide with per-layer error x layer
  count.** Add an env selector that fuses one kind at a time (`G4_ATTN_DEV=full|slide|all`) — here
  fusing only the full-attention layers was bit-identical over 64 tokens while the sliding layers
  parted at the second generated token, which localised the fault to 40 of 48 layers in one run.
  The same per-layer difference is invisible or fatal purely by count: measured 1.07e-05 absolute on
  a hidden state of scale 49.3 (2e-07 relative) per layer, harmless across 8 layers and enough to
  flip a greedy token across 40. Report that product instead of arguing about whether 1e-05
  "should" matter, and ship the subset that is exact rather than narrowing the whole path.
- **Quantify a residual difference by dumping one hidden vector and diffing it, not by reading token
  ids.** Gate the engine to write the post-layer hidden state at a chosen layer and position to a
  file (`G4_HSTATE=<path>`), run both paths, and report worst absolute difference, the vector's max
  magnitude, and the count above a threshold. One diff then answers "wrong computation or wrong
  order": 1.07e-05 worst on max|x| = 49.3 with nothing above 1e-03 says the terms are right and only
  the association differs, which retires a hunt — token ids cannot tell those two apart.
  Dump the row the consumer actually reads: prefill samples from the **last** logits row, so a dump of
  row 0 shows token 0's distribution, can match exactly while the text diverges, and is not evidence.
  And never compare **two separate processes** — the states have already diverged, so the first thing
  that differs is the input, not the output (measured: layer 1's normalised input differed 76 % across
  runs before any of that layer's work). Compare at the first layer where the two paths diverge, and
  prefer computing both paths in one process into separate buffers, compared before anything else
  touches them.
- **A diagnostic call that reuses the real path mutates what it measures.** Running the composite
  twice to build a shadow (once for the comparison, once for the real forward) appends the same KV
  row twice, so k/v diverge from the second position onward and the probe's own perturbation looks
  like a growing engine bug. Make the probe read-only or compare at the earliest position where the
  extra write is inert, and drop the probe's scaffolding once the stage is cleared.
- **Diff the device path against a CPU shadow, per stage, instead of diffing tokens.** Run the CPU
  sequence alongside the device one behind an env gate and print max-abs for the intermediates in
  pipeline order (q, k, v, attention, projection output). One run then says which stage breaks:
  q exact + k/v exact + attention wrong points at the KV view or the attention call, while
  q wrong alone points at the projection or the rope. Token comparison only says "something".
- **Snapshot the input buffer before the fused call.** A fused path writes its output into the
  same buffer that feeds it (this engine's `normed`), so a shadow that recomputes from that buffer
  *afterwards* compares against clobbered data — measured as a phantom 10-unit error that moved
  the hunt in the wrong direction for a full round.
- **Bit-exactness has a floor in the libm, not in the code under test.** After every reduction order
  is matched the attention row still differs ~3e-07, because CUDA's `expf` and glibc's disagree on
  ~30 % of the softmax's inputs by 1-2 ulp (CUDA `1255/4096` vs a shared implementation's `0/4096`).
  Two consequences: a shared `__host__ __device__` transcendental (`fmaf` + `floorf` + exponent-field
  is one route to identical bits (the cheaper one is to evaluate in double on both sides, which
    `-ffast-math` cannot transform and both toolchains evaluate identically), and it must be done for **all** of them in one change
  change — sharing expf alone perturbed the CPU reference's tokens while the residual simply moved
  upstream to RoPE's `cosf`/`sinf`/`powf`. Ship a probe that reports device-vs-libc (never zero) and
  asserts device-vs-shared-CPU is zero; a single pass/fail on the first comparison gets loosened
  until it is meaningless. Recipe and the reduction-tree transcription:
  `references/attention-composite-gates.md`.
- **objdump the CPU reference function before hypothesising about numeric parity.** `-ffast-math`
  exchanges exact operations for approximations the GPU has no equivalent for, and the source does
  not show it: `1.0f / sqrtf(x)` becomes `vrsqrtss` plus one Newton step (seen in `g4_rms_norm`), so a
  device kernel calling the exact reciprocal square root can never match it. Four hypotheses were
  burned before that one instruction was read — reduction order, expf, the quantiser, and a guessed
  accumulator tree — and the rejection was that the CPU has no `vrsqrtss`. Run
  `objdump -d --start-address=A --stop-address=B src/<file>.o | grep -E 'vfmadd|vaddps|vrsqrt|vdiv|call'`
  on the function that defines the reference first; then either reproduce it or put both sides on a
  form neither compiler rewrites (`(float)(1.0 / sqrt((double)(ss / n + eps)))` took the attention
  row from 2.82e-07 to 1.63e-07 here, tokens and speed unchanged). A reduction tree is worth
  transcribing only once the disassembly shows a tree.
- **A stage diff at one layer is a number; at every layer it is a diagnosis.** Run the comparison
  across all layers and read the distribution instead of the worst case: here it came out bimodal —
  43 layers at 1e-07..9e-06 and five at 9.7..16.7 — and those five were exactly the layers whose
  `attn_k` is IQ2_XS, which is what intersecting the outlier set with the GGUF per-tensor type map
  shows. Two rules follow: a type can be wrong while the default path measures exact (the default may
  never fuse the layers that use that type), and a type that reaches the device through two dispatch
  tables will disagree with itself. Payload trap for that family: the IQ2_XS grid is **unsigned**, so
  casting grid bytes to `int8` flips every magnitude >= 128. Recipes and the parse in
  `references/attention-composite-gates.md`.
- **One dispatch function maps ggml type to kernel, shared by every device entry point.** A
  hand-written `if (t == 22) ... else if (t == 18) ... else generic()` inside one fused path is a
  hole waiting for the first model that uses another type: when the generic kernel does not
  implement it either, the call returns **success with a zeroed output buffer**, so the stage looks
  healthy, the launch count is right, and the resulting wrong attention reads exactly like precision
  drift. Measured here: `max|k| = 0.0e+00` on five layers while their device weight bytes matched the
  host bytes exactly and the lookup-table upload returned 0. One `mv_any()` used by the composite,
  the stage-only probe and the o-projection removed it, and all-zero output now has two known
  causes - a missing table upload, or a type that no kernel claims.
- **Measure tolerance with a jitter probe before arguing about magnitude.** Injecting i.i.d. +-3e-5
  into every layer's attention output left the continuation unchanged for 14 tokens while the fused
  path's *coherent* ~1e-07 residual flipped the third one: i.i.d. noise cancels as sqrt(n), a bias
  accumulates linearly. So a tiny gate number plus a token change points at a systematic difference
  (different dispatch, an always-one-way approximation, a form the compiler rewrites), not at a
  sensitivity floor — and a jitter pass does not clear a residual either. Sanity-check the probe once
  at a huge magnitude so a dead probe cannot read as "tolerant".
- **Read the number a gate prints, not just its PASS.** A gate with a loose tolerance reports the
  defect as a passing value for as long as it exists: this engine's RoPE check printed
  `worst_abs=2.384e-06` on every suite run while passing at 1e-5, and that figure *was* the residual
  being hunted across a whole session. When starting a parity hunt, grep the existing gate output for
  each stage's worst-case number before writing a new instrument, and make the per-stage figure (or a
  bit-difference count) the output the gate is read by.
- **An isolated benchmark number is a hypothesis, not a result.** Accept a change only when the
  end-to-end tok/s moves with the greedy token sequence unchanged; then delete anything that came
  out neutral or negative (pinned staging, split-K, two-columns-per-warp and the shared-memory
  staging were all removed this way). Keeping a plausible-looking optimisation that does not move
  the number is how a kernel directory fills with dead experiments. Make the comparison an explicit
  A/B: rebuild the DLL, run each side twice, and compare the spread — run-to-run noise here is
  ~0.2 tok/s and ambient drift across a long session is the same size, so one run cannot separate
  neutral from a 3 % change. `git stash push <file>` / rebuild / measure / `git stash drop` is the
  cheapest form. A patch tool that reports an ambiguous match wrote *nothing*: grep the new symbol back in the source
  (`grep -c <symbol> src/<file>`) after every edit instead of trusting the success flag, because a
  half-applied change to a shared block-dot left this engine emitting one token forever with no crash
  and no warning. Identical blocks across kernels (`int32_t a0, a1;` appears once in the IQ2_S kernel
  and once in the IQ2_XS one) make a success flag meaningless on its own: include enough surrounding
  context to name the one site you mean, then confirm by grep.
- **A performance document describes the engine as it is, not how it got there.** Current numbers
  up front in one table, then the profile, the isolated kernel rates and the correctness bar; no
  incremental "0.1 -> 0.7 -> 1.1 tok/s" ladder and no accumulated sections that contradict each
  other. When the numbers change, rewrite the file — this user reads it as the baseline, and an
  append-only changelog with an obsolete first line is a defect.
  Keep the *numbers* current, but keep *corrections* explicit: when a measurement overturns a claim that
  was already written down, state the correction next to it ("the transfer-bound explanation was wrong;
  the stage events say 98 % matvec") and delete the claim it replaces. This user treats the benchmark
  doc as the audit trail for published conclusions, so silently overwriting one is worse than a short
  retraction, and a retraction is not the same thing as the incremental ladder above.

Prefill and decode are separate paths: decode dispatches per tensor with `M == 1`, while a batched
forward (`M > 1`) falls through to the CPU matmul unless an `M`-row device path exists.
**At short prompts, feeding the prompt one token at a time through the `M == 1` path beats the
batched forward, and it is 2x:**

| prompt | batch forward | one token at a time |
|---|---|---|
| 21 tokens | 3.11 s (6.8 tok/s) | **1.54 s (13.6 tok/s)** |
| 54 tokens | 7.96 s (6.8 tok/s) | **4.10 s (13.2 tok/s)** |
| 321 tokens | 49.46 s (6.5 tok/s) | **26.77 s (12.0 tok/s)** |

Identical greedy tokens at every length, and at short prompts the per-token cost settles at
70-81 ms, the same as decode.

**That is not "prefill is solved", and the short-prompt table above hides the real number.**
Measured on a 1717-token prompt: **7.3 tok/s, i.e. 235 s before the first output token**, against
14.6 tok/s on a 21-token prompt. The per-token loop degrades with prompt length the way an
unbatched attention pass does, and TTFT is what a user feels.

Structures measured, in the order they were tried:

| structure | tok/s at ~87 tokens | verdict |
|---|---|---|
| batched forward, CPU matmul | 7.3 | loses to the loop: a CPU streaming the whole weight set loses to a card that already holds it |
| loop through the `M == 1` device kernel | 3.4 | dead: M sync round trips per tensor per layer, weight read never amortised |
| per-token loop (device FFN + fused attention) | 14.1 | today's default |
| **batched forward, `M`-row kernel (IQ2_S + IQ3_S)** | **17.2** | beats the loop by 24 %; ties it at 14.3 with IQ2_S alone |

- **What an `M`-row prefill kernel must amortise is the weight DECODE, not the dot.** The grid
  lookup, eight sign tests, scale nibble and block scale are identical for every prompt row; decode
  a block once into registers and reuse it across MT=4 rows (`iq2s_matvec_mrow_kernel`, one warp per
  column, reduce per row). That took the batched path 7.3 -> 14.3 tok/s, and the same shape applied
  to IQ3_S (`ffn_down`, `attn_v`, `attn_out` - most of the remaining volume) reached **17.2 against
  the loop's 13.9**. Current batched prefill: **18.5-18.6 tok/s at 87 tokens** with device attention,
  fused Q/K/V and MT=16 on top, and **1717 tokens in 109 s** (was 235 s), i.e. 15.8 tok/s at length. The
  first "MT=8 is slower (occupancy)" reading was invalid — it changed `IQ2S_MT` and `IQ3S_MT` in one
  edit. Re-test one define at a time, and **only by interleaved A/B on an idle card: MT=16 is the
  measured best** (4.69 s vs 4.85/4.88 s at MT=4, +3.6 %, reproduced by alternating the builds).
  There is a real occupancy cliff past it, because `acc[MT]` costs one register per row: MT=16 is 56
  registers (48 warps/SM, full), MT=32 is 128 (16 warps/SM), MT=64 is 254 (8 warps) and MT=96 spills
  into a 384-byte stack frame. An earlier "MT=16 is slower, cause unexplained" verdict was recorded
  while a test suite was running and was simply wrong — see the benchmark-isolation rule below.
  Recipe, gate, dead ends and traps: `references/prefill-batching.md`.
- **Do not optimise prefill from an inferred bottleneck — but the attribution now exists, so use it.**
  `G4_PROF_PREFILL=1` routes `N > 1` phases to their own accumulator via `g4p_acc(slot, N, ms)` and
  prints a prefill table (it must print with zero decode tokens too, or a pure-prefill run says
  nothing). Measured 87 tokens, **1678 ms**: **ffn 685 (ffn proj 678, o-proj 54), norm+qkv 641,
  attn out 250, qk norm+rope 28, attention 16, head 6** — the two big stages are 79 % of prefill. The
  per-stage CUDA events inside the fused FFN say why: **gate+up 9.00 ms and down 4.31 ms per layer,
  i.e. 3.4 GB/s on every M-row stage, against the 65 GB/s the decode matvecs reach on the same
  weights** — 1678 ms for 700 GFLOP is 0.5 TFLOP/s, ~1.7 % of this part's int8 peak. So the prefill
  gap is not one slow path: it is the M-row tensor-core kernels failing to hide per-byte block decode,
  because prefill has 480 column-blocks where decode hides the same work behind 15360 warps. Check the
  arithmetic (bytes / achieved GB/s) per stage before hunting, and compare against a shape that is
  already fast rather than against peak.
- **Prefill only consumes the last row's logits.** Generation samples from the final prompt
  position; computing the tied head for all M rows is M times the largest matmul for nothing. Guard
  it (`N > 1` -> last row only) with an escape hatch for callers that do want every row, and write
  the last row at offset 0 when the caller allocated a single row.
- **Verify the path you think you are comparing against is the path that ran.** A forward entry
  point that takes `B` and `T` and uses `N = B * T` turns an 87-token prompt into 7569 rows when the
  prompt length is passed for both — it allocates, then dies, which reads as the engine's batched
  path crashing. And `w->dev` is NULL unless the model was loaded with `G4_GPU=1`, so a "new kernel
  vs CPU" A/B without that flag compares CPU against CPU and reports a perfect tie. Print the row
  count and whether the device pointer is set before believing any tie.

**Do not anchor throughput work on llama.cpp, or on decode tok/s — the reference class is Strata and
Project Maya.** llama.cpp's rates are an external datapoint, not a target to close: it is CPU-first and
lags new architectures, so a gap against it does not specify work to do. For the quant formats, the
producers (AtomicChat, unsloth) and the base model's own definition decide what is correct. The engines
that ship measure
time-to-first-token and prefill throughput in the thousands of tok/s, and take their decode gains
from a small drafter GGUF verified in one batched pass (token-identical by construction), plus KV
quantisation and SSD/RAM expert streaming to fit small cards. A percent of decode is the smallest
lever in the room: report TTFT on a >=1000-token prompt alongside any decode figure, and consider
drafting, KV compression and offload before another kernel rewrite.

**But measure the same box before optimising a rate, and read which backend actually ran.**
`llama-bench` ships here in two builds: the CUDA one has no `ggml-cuda.dll` and silently falls back to
**CPU** (pp87 7.28, tg32 4.60 tok/s), while the Vulkan one uses the card (pp87 **477.36 +- 2.46**,
tg32 **24.31 +- 0.65** on a 12B IQ2_M). Confirm the `backend` column says Vulkan/CUDA before
treating a baseline as a GPU number — a mislabelled CPU baseline is two orders off and sets the wrong
target. Against that reference this engine's **decode is within 1.8x** and its **prefill is 26x
behind**, and the gap decomposes exactly rather than vaguely: llama.cpp runs an 87-token prompt as
**one** pass over the weights (~22 GB/s), this engine runs **six** (M=87 at MT=16) at ~11 GB/s.

- **Prefill is a matrix-matrix product computed with a single-row instruction — but the instruction
  is only half the gap.** `__dp4a` does 4 multiply-accumulates per lane per instruction;
  `mma.sync.aligned.m16n8k32.s8.s8.s32` does 4096, and sm_89 has it. Moving IQ2_S and IQ3_S to it
  (decode unchanged, only its destination moved to a padded shared tile) measured **87 tokens
  18.4 -> 23.5 tok/s and 1717 tokens 105 -> 80 s** — real, but 28-32 %, not the 26x the reference
  number implies. The rest is staging: llama.cpp's mmq dispatches **IQ2_S and IQ3_S to dp4a**, and
  reaches its rate from 256-K tiles decoded once per row-tile into a bank-conflict-padded shared
  layout. So do not conclude "the instruction is the answer" (an earlier version of this skill said
  exactly that and was wrong); measure what the tensor-core swap actually buys, then go after the
  tile staging. Rows-per-weight-pass still cannot be bought with shared accumulators: an
  accumulator-in-shared-memory GEMM (one decoded block feeding all 87 rows, 45 KB/block) ran
  **23.7 ms against the register version's 11.1 ms — 0.47x**, because a shared read-modify-write is
  three instructions where a register add is one and the allocation caps the block at four warps.
- **What the tensor-core prefill ladder actually cost, in order.** 18.4 (dp4a) -> 23.5 (mma, 4 warps,
  16 rows) -> 24.8 (**pad the shared tile to an odd word stride: 260 B, not 256**; at 256 every column
  started at the same bank offset and the fragment reads collided) -> 26.0 at 87 tokens and 75.2 ->
  **72.5 s** at 1717 (**two row-halves per warp**: one decoded tile serves 32 rows with occupancy
  untouched). `IQ2S_MMA_RH` sets how many 16-row halves one block serves, and it must cover the whole prompt in
  one y-block: at `RH 2` a block covers 32 rows, so an 87-row prompt splits into **three** y-blocks
  that each re-read the entire weight matrix. `RH 6` (96 rows, one y-block) measured **32.2 / 32.1
  against 31.3 / 31.3 tok/s** interleaved (+3 %), with `RH 4` at 31.4 and `RH 8` at 31.2. Sweep it
  against the prompt length you actually run; the earlier "RH=4 is no gain, keep 2" verdict was taken
  at a shape where the split did not matter. Going to **8 warps with 32
  rows instead was reverted**: 26.7 at 87 tokens but **107.3 s at 1717 against 79.8**, because at
  length there are already 54 row-tiles filling the card and halving the block count buys nothing
  while the extra warps contend for one tile. Reach for rows-per-warp before warps-per-block, and
  judge it at 1717 tokens, not 87.
- **Keep prefill launch geometry per kernel, never in a shared expression.** Widening the grid to 32
  rows per block also widened IQ3_S's grid, whose kernel computes only one 16-row half — half its
  rows were silently never written, and every prompt diverged. Deriving `IQ2S_MMA_COLS` from the warp
  count did the same thing a different way: doubling the warps made each block claim 64 columns while
  the warp->column mapping covered 32. Both were caught by the token gate, not by timing.
  The reverse also holds — one compile-time tile cannot serve both prefill shapes. `IQ2S_MMA_WPB 8`
  measured **12.93 ms per FFN layer against 13.57 at WPB 4** (a wider tile reuses the decoded block
  across more columns) yet took whole-prompt prefill from **51.5 to 39.3 tok/s**, because the narrow
  qkv projections are starved by the same tile; WPB 2 was worse still (38.9, 13.93 ms). Pick tile width
  per shape and judge it on whole-prompt tok/s at the length you ship, not on one stage's ms.
- **Never `return` early from a kernel that has a `__syncthreads()` in its loop.** A warp whose
  row-half lands past the end (any prompt under 32 rows) exited before a barrier the other warps were
  waiting on. Let the row guards produce zeros and skip only the write-back.
- **Instrument a fused block's stages with CUDA events before blaming transfer.** A section timer
  cannot separate a matvec from the copy around it, and arithmetic on transfer sizes is not a
  measurement. Six events inside the M-row FFN (upload, q8(x), gate+up, gelu, q8(gu), down, download)
  printed per layer: `upload 0.16 · q8 0.04 · gate+up 8.07 · gelu 0.05 · q8 0.03 · down 3.92 ·
  download 0.00 = 12.27 ms` — **98 % matvec, 1.3 % transfer.** The version of this rule written from
  transfer arithmetic ("the remaining cost is the call, not the maths") was wrong: folding the
  o-projection and the residual add into the attention block removed 2.6 MB per layer of round trip
  and measured 31.4 against 31.5 tok/s, i.e. nothing. Attribute with events, then optimise the stage
  the events name. Recipe: `references/prefill-batching.md`.
- **Print per-layer wall time before believing a coverage counter.** `fused=43/48` looks healthy while
  five layers cost **205-253 ms each against 11-15** — 1170 ms of a 2720 ms prefill. A per-layer
  print (`[FFNL] <layer> <ms> fused=<0|1>`) plus a per-layer quant-type dump is what turned "five
  layers fall back, cause unknown" into a 43 % target in one run. Whenever coverage is not 100 %,
  print the outliers before theorising about why.
- **Every quant type the model actually uses needs an M-row path.** The per-row kernels for IQ3_XXS
  (18) and IQ4_XS (23) are correct, but the batched path called them once per row and each row
  re-reads the whole 19.9 MB matrix: M=87 x one matrix per call is the 230 ms/layer. Dump `ggml_type`
  per tensor instead of assuming the model is two types — a model can be 22/21 in most layers and
  18/23 in five.
- **A `GetProcAddress` typedef must list the export's arguments exactly.** Adding a parameter to a
  `.cu` export without adding it to the bridge's `typedef int (*fn)(...)` shifts every later argument:
  the callee received `K=87, M=3840, hidden=15360`, failed its `K % 256` precondition, and the fused
  path was **silently dead** on every layer while the counter read `fused=0`. Change the typedef in the
  same edit as the export signature, and treat a sudden `fused=0` as an ABI mismatch before a kernel
  bug.
- **Moving one tensor to the device is not a win when host-side stages touch it.** Keeping `q`
  resident between the projection and attention measured 30.0 against 28.0 tok/s at 87 tokens and
  62.5 against 67.6 s at 1717 — and diverged on 5 of 5 prompts, because the per-head norms and RoPE
  still ran on the host copy, so attention received an un-rotated `q`. The unit of migration is the
  whole chain (pre-norm, projections, head norms, V norm, RoPE, KV append, attention, o-projection).
  Any subset is either slower or wrong; that chain moved together is **+11 %** (prefill total 3513 ->
  2766 ms, `norm+qkv` 1153 -> 651 ms, `qk norm+rope` 171 -> 37 ms, `attention` 55 -> 21 ms), and it
  must return non-zero so the caller keeps its host path for positions that do not start at 0 and
  for `share_kv` / `kv_eq` layers.

**Two measurement traps made this look neutral first, and both generalise.** A branch placed inside
`#ifdef GPU_SUPPORT` in `tools/gen_text_gemma4.c` is dead code: that tool is built *without* the
define (only the `gen_text_gemma4_gpu` link line passes it), because the model object owns the
device dispatch — instrument through `g4_model_forward_from_tokens` / `g4_model_decode` instead. And
`make -f Makefile.win <target>` reports success without recompiling when the source and the exe
carry the same timestamp second: `strings gen_text_gemma4.exe | grep <your new literal>` returning
nothing is the tell. `touch` the source (or `rm -f` the exe) before building; `-B` also works but
rebuilds everything and costs ~70 s.

GGUF-side knowledge that shapes all of the above — quant type ids, block sizes, logical vs
physical layer counts, and how to validate a raw-size calculation against the file — is in
`references/gguf-quant-types-and-layout.md`.

MoE expert offload — device-resident experts, the id->slot map, the guard row, LRU vs CLASSLRU, hybrid CPU-share for
misses, and why a 6 GB card should start with layer-wise residency instead of a uniform partial cache — is in
`references/moe-expert-offload.md`. That file also names the reference implementation already cloned under
`research/engine-sources/`; read it before writing any device expert path.

Long-context KV work has **two ceilings and they are set by different code**: memory (size per visit — full visits grow
with context, sliding visits never exceed the window — and fit the slope from two large contexts) and time (a tier that
decompresses on every read makes prefill O(N^2), so establish the exponent from two prefixes before projecting anything).
Price both, and keep an **uncompressed arm in every long-context measurement** — when the uncompressed path already
costs hours, a compression change cannot be the constraint and should not be reported as the fix. A compressed tier is a
**decode-only** feature until chunked prefill decodes each old row once per chunk. Tables, the per-visit sizing formula
and the harness rules are in `references/kv-tier-long-context.md`.

Before pointing this engine at a **new architecture** (a different model family, not a new quant of
the same one), run `scripts/gguf_census.py <model.gguf>` and read
`references/new-model-family-onboarding.md`: it carries the three numbers to cross-check before writing
C (physical vs executed layer count, `rope.dimension_count`, expert counts), the census of what a
looped MoE family actually ships, the loop semantics a naive re-run gets wrong (later passes restart
from the pre-loop state and carry only messages, not the previous pass's residual), and the rule that
the spec is the base model's own reference code rather than another engine's loader.

The fused attention half-layer has its own file: `references/attention-composite-gates.md` — the
two layer shapes it must serve, which gate (EG-123/124/126/127) proves which stage, the Q8_K
`bsums` field the dots do not read, the probe order that isolates a disagreeing stage, the
bit-exactness floor in the libm, and how to transcribe `g4_dotf`'s accumulator tree into CUDA.
