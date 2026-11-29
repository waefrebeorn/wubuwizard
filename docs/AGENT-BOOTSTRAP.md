# Paste this into the other agent

You are working the wubuwizard tree on a Linux box with an RTX 5050 8 GB. No CUDA path is built there
yet; the CPU/AVX2 path is what runs (6.53 GMAC/s measured against 0.34 scalar). The agent that wrote this
engine has left you a notebook. Read it in this order and do not skip step 0.

---

## Step 0 — read, in this order (30 minutes, no code)

1. `docs/SAUCE.md` — the notebook. §1 says the repo has **two engines** (`G4_*` gemma4/CUDA and `IN2_*`
   Inkling-2/CPU). Every number you quote must say which one. §0 gives the MEASURED/MODELLED/BELIEVED
   labels; use them in your own reports.
2. `docs/STATUS.md` (73 lines) — the current truth for the Inkling engine: 88 ms/token prefill,
   172 ms/token decode, moe 41.9%, thread scaling 2.29× at 8 threads, and the seven standing corrections.
3. `docs/INKLING2-REALITY-CHECK.md` — the retraction log. Read §3, §11, and the four corrections at the
   end before you form a hypothesis about this engine. Four hypotheses in a row measured wrong; the pattern
   is written down so it does not have to be repeated.
4. `docs/ENGINE-THROUGHPUT-BASELINE.md:1-60` and `:261-384` — the gemma4 lane, the workspace pool, and the
   prefill ladder. Read the rest only when you touch that lane.

Do not form an optimisation opinion before step 0 is done. The log is 2,182 commits of exactly that mistake
being corrected.

---

## Step 1 — prove the engine runs, before measuring anything

```bash
make -j4 gen_fast                      # or whatever target your Linux build produces
bash tools/oracle_gate.sh --rebuild    # must print GATE PASS (15/15 tokens)
```

The golden line is 3 prompt + 12 generated = **15** tokens:

```
371 151451 149879 149876 220 36838 182189 149933 220 50843 11 149984 149933 151534 149919
```

If it does not pass, **stop and report**. Do not tune a binary that fails its oracle; every number after
that is meaningless. If the gate itself errors (missing binary, empty ids, short reference), that is a
harness problem (exit 2), not a mismatch.

---

## Step 2 — measure the baseline with the harness, never by hand

```bash
python tools/bench.py -n 5 -g 3 371 151451 149879
```

It warms once, runs N times and prints median/min/max/spread. The model is 8.4 GB and memory-mapped: the
first run after a rebuild faults pages in from disk and the difference is **25% of decode throughput**
(`030114a2`). A single run spread 1.7× on identical work in this tree. Any delta inside the printed spread
is not a result.

Record in your report: box, CPU, RAM, model file, the exact token prompt, thread count, flags, commit hash,
median, spread. That is the format `docs/SAUCE.md` uses and the format a future agent needs.

---

## Step 3 — the work, in the order the measurements justify

1. **The AVX2 quant kernels** (the 5.33× stretch in the log). C11 + `immintrin.h` +
   `__attribute__((target("avx2,fma")))` + `__builtin_cpu_supports` dispatch, so the rest of the binary
   stays baseline. Gate: the parity sweep, **144/144 bit-identical to ggml's AVX2 dot, max|diff| 0.000e+00**.
   Start at `src/wubu_iq_c11.c` and `tools/iq_bench.c`.
2. **The KV/conv cache.** If your build does not already have it, it is the O(n²) → O(n) fix and the single
   largest algorithmic win in the tree (11.7× at prefix 20). Gate: 1+1 incremental must match a full
   recompute to `max|dlogit| < 1e-4` **within one activation mode**, ids identical. Read
   `docs/INKLING2-KV-CACHE.md` §"Interface" and the four bugs in §"KV cache lands" first — each of them
   presents as a silent wrong answer, not a crash.
3. **Thread across independent calls, never inside one.** 2.29× at 8 threads on 6 cores is real. Delegating
   a single-token matvec to a parallel entry measured **7% slower** (`0e7795f4`) because spawn cost exceeds
   the split; the only inner parallelism that paid was 25 independent chunk matvecs in the head loop
   (`49115856`).
4. Only then consider the GPU lane. On 8 GB the gemma4 model (4.0 GB) fits with a 256–512-position device
   KV; the Inkling model (8.4 GB) does not, and the reference for that shape is atomic-engine's
   SSD-streaming 43 tok/s at 8 GB, not maya's 3090.

Do **not** re-try these: fused scalar dots (14% slower), arenas (measured zero — `calloc` is lazily
zeroed), `madvise(WILLNEED)` over the whole blob (7.9 GB, self-defeating on 16 GB), int8 kernels for small
per-position projections (slower *and* changes top-1), more threads inside one matvec. Reasons and numbers
are in `docs/SAUCE.md` §8.

---

## Step 4 — the rules you are held to

1. A gate must be able to fail (empty output must not equal empty output).
2. Bit-identity is required where the token stream is the product. A change that alters greedy output is a
   contract change: give it its own named gate and record the decision.
3. A gate that passes at 1e-5 cannot see a 1e-06 defect that matters after 40 layers.
4. A/B every kernel at `n_tok = 1` **and** `n_tok > 1`. The direction of a change cannot be predicted; it
   was predicted wrong in `47f3386e`.
5. Median of ≥3, warm first, claim only deltas larger than the spread.
6. Build clean before measuring (`rm -f src/*.o`); a stale object changes struct layout and produced 4.4
   tok/s with a different greedy prefix once.
7. When measurement contradicts a stated conclusion, write RETRACTED next to the original and say which
   earlier numbers it invalidates. Do not delete the original.
8. An instrument that reports a wrong number is removed, not caveated.
9. Speed that produces a token the CPU path never would is not a speedup.

---

## Step 5 — what to send back

For each change: the commit hash, the gate result (exit code and the exact line), the bench median and
spread before/after, and one sentence on **which bound** the change moved (bytes, instruction count,
schedule, or storage). If you cannot name the bound, the change is not understood yet.

If a number in `docs/SAUCE.md` does not reproduce on your box, that is a finding, not a nuisance: report it
with your conditions and the file will be corrected. The document labels its weak rows deliberately
(`MODELLED`, `BELIEVED`, and the 1.5× loop-factor ambiguity in §5.1) so that the discovery costs you
minutes rather than a day.

---

## Where the captured skills are

`docs/skills/` holds the working skills from the stretch that produced this engine, verbatim — procedures,
pitfalls and checklists, not narrative. Start with `docs/skills/INDEX.md`, then:

- `c-monolith-splitting` — how a C monolith was split with output identity proven (hash equality), not
  assumed. This tree is C11-only with opaque structs and no god headers; this is the procedure that keeps
  that true.
- `tiered-inference-runtime` — weight/token streaming and the residency ladder (SSD → RAM → VRAM).
- `gemma4-engine-parity` — how the gemma4 lane is kept bit-identical to its references, gate by gate.
- `multi-model-inference-runtime` — dispatching GGUF models across engine families without duplicating
  kernels.
- `inference-engine-absorption` — the sanctioned way to take another engine's kernel design (maya/llama.cpp)
  into this tree: algorithms yes, translation units no.
- `atomic-engine-streaming` — SSD expert streaming with an explicit RAM budget, the reference design for an
  8 GB machine.
- `wubuwizard-windows-gpu` — the CUDA lane on Windows (dll loading, driver quirks, build flags). Useful as a
  record of what the GPU path needs, even from a Linux box.
