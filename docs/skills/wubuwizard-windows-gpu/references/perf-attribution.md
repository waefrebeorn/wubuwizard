# Performance attribution: making the profile trustworthy before acting on it

A profile that is wrong is worse than no profile, because every later decision inherits its error. These
rules come from measuring this engine and repeatedly discovering the *instrument* was the defect.

## 1. Time with QPC, never `clock()`

On Windows `clock()` quantises to ~15.6 ms, so any kernel shorter than that reports `0.000 s` and the
profile is mostly aliasing. Use `QueryPerformanceCounter` for every timer in the engine (`in2_now()` in
`src/wubu_inkling2_fwd.c` is already QPC — reuse it, and do not introduce a parallel clock helper).

When you find `clock()` in an accumulator, convert **both** the declaration (`clock_t _t0 = clock()` ->
`double _t0 = in2_now()`) and the delta (`(double)(clock()-_t0)/CLOCKS_PER_SEC` -> `(in2_now() - _t0)`).

## 2. Reconcile the sum against the wall total, every time

Before reading any breakdown, check that its parts sum to roughly the wall time of the **same scope**.
A breakdown that sums to more than the run (e.g. 4.20 s of parts inside a 3.50 s run) is broken;
stop and fix the instrument instead of interpreting the numbers.

Checks that catch this class of bug:

- sum of per-type seconds vs `TIMING` wall for the same run;
- `moe L` line count vs layers x forwards (48 lines for 2 forwards of 24 layers is consistent);
- a single-token run, where accumulated == one forward, removes the "is this per-forward or per-run?"
  ambiguity entirely. If a dump label says "last forward" but the accumulator is never reset, the label
  is a lie — verify with a 1-token run before quoting per-forward numbers.

## 3. Time the leaf, guard the depth, and never share a depth counter across threads

Per-type timers placed at **call sites** double count, because a batch entry calls the per-row entry.
Put the timer at the leaf kernel and ignore nested spans:

- leaf timers with a depth guard (`if (depth == 0)` around the accumulate);
- a parallel region gets **one** span, attributed at the region, with leaf timers suppressed inside it
  (a flag such as `in2_ty_par`) — summing concurrent per-thread spans over-states by the thread count;
- a plain global `depth` counter is **not thread safe**; under OpenMP the guard misfires. Suppressing
  workers via the region flag (rather than relying on depth) is what actually makes it correct.

For exact sub-part attribution run `IN2_THREADS=1`: serial spans are additive, so `gu`/`down`/`act` then
sum to the phase. State the thread count whenever you quote a percentage; CPU-seconds across 8 threads
are not wall time and must not be subtracted from a wall total.

**A suppression flag silently under-counts, so its numbers must be corroborated.** Suppressing leaf timers
inside parallel regions (`in2_ty_par`, above) fixes double counting but makes the per-type profile report
almost nothing for any kernel that runs inside a region. Here that produced "the dot is only 18% of layer
time" while a timed wrapper around the whole entry showed the kernel branch was ~100% of it. Rule: when a
suppression flag hides a region, that region needs its own timed span at the boundary (a wrapper around the
entry), and the two numbers must be reconciled before either is quoted. A guard that hides work without
reporting how much it hid is an under-counter, not a profiler.

## 4. Never compute GFLOPS from a MAC counter that ignores selection

A counter that charges `n_out * n_in` per call counts the **whole tensor** even when only a few experts
run. Do the arithmetic before believing a rate: a figure implying ~90% of the machine's peak, or 8x above
the DRAM ceiling, means the numerator is wrong. Compute the rate from real parameter counts instead:
`params/token = layers * experts_used * (2*D*DFF + D*DFF)`, bytes = params * bpw / 8.

Watch the units you print: MB divided by seconds is GB/s after dividing by 1000 once, not by 1e6.

## 5. Prove a GPU lane accelerates the phase, at equal thread count

Before claiming a lane helps, A/B it with the **same thread count** and the same prompt:
CPU-only (no f16 dir, no CUDA dll) vs lane on. Identical tok/s means the lane is not serving that phase.

Then read the gate. A lane can be *engaged* (uploads, reuses, evictions in its stats) and still skip the
work you care about, because of guards evaluated before any dispatch:

```
elem_off != 0            -> experts are per-slab offsets, never 0
name contains "exps"     -> explicit refusal
omp_in_parallel()        -> the expert k-loop is OMP
```

So `F16STAT ups=161 reuse=3771` describes **dense** tensors, not experts. Confirm which tensors a lane
serves by grepping the try-path's guards, not by reading its hit counters.

## 6. Decide a hot-set cache from the routing distribution, not from intuition

A residency cache only pays if the working set fits. Measure before building it:

- distinct slabs touched vs pool size (e.g. 1984/3072 = 65% in 64 tokens, min count 1 — diffuse routing);
- the coverage curve: how many slabs for 50/80/90% of picks, and the MB that implies;
- compare against **free** VRAM, and against one token's minimum (layers x experts_used slabs).

If 90% of picks needs 16 GB on a 6 GB card, and one token alone exceeds free VRAM, the f16 residency
answer is *not viable* — say so and pivot to keeping weights compressed (device-side dequant) rather than
proposing the cache anyway.

## 7. Audit per-visit allocation against the path that actually uses it

Hot loops that `malloc` large scratch per visit are worth one pass each: check which branch uses each
buffer. Buffers sized for the opt-in/legacy path (`IN2_STAGE`) were being allocated on the default fused
path where they are never touched — 42 MB of malloc/free per layer visit, 456 visits in a 12-token run,
worth **+0.7% interleaved** (mean 3.508 vs 3.484 tok/s, 5/5 pairs). An earlier before/after reading of the
same change said +6% and was session drift — see §9. Deleting dead work is still right; the size was 8x over-reported.

The debug print that dumps the buffer pointers is the confirmation tool: a `NULL` pointer for an unused
buffer proves the lazy allocation took effect. Make scratch lazy (`float *p = NULL` + allocate in the
branch that needs it) rather than deleting it, so the opt-in path still works.

## 8. Report framework

Quote one measurement set at a time and name its thread count, scope and clock. When a number you
published earlier turns out to be an artefact, **retract it explicitly** in the research doc and the
commit message rather than quietly replacing it — the ledger is what stops the same wrong claim being
re-derived. "Falsified" is a valid, useful result; write it up as one.

## 9. An A/B is only a result if both arms are interleaved through one binary

Session-to-session drift on this host is larger than most effects being chased (3.43-3.64 tok/s across one
day, 3.46-3.52 within minutes). A before/after comparison taken minutes apart attributes that drift to the
change. So:

- Make the change switchable at runtime (`if (getenv("IN2_X")) { /* old behaviour */ }`) instead of
  rebuilding twice. One `getenv` in a cold path buys an exact comparison.
- Run >=5 pairs in one loop, print every pair, and report the **means plus how many pairs the new arm won**.
- **Alternate ABBA, not ABAB.** Pairwise (old,new / old,new ...) gives one arm the second position in every
  pair, and on this host the second run in a pair wins regardless of which arm it is — page cache and GPU
  warm-up. A +1.4% "win" with 5/5 pairs reversed to **-0.7%** under ABBA (A 3.585 vs B 3.610 mean). Each arm
  must occupy both positions equally: `A B B A`, twice, then compare position-balanced means.
- Re-run the identity gate inside the same loop: both arms must be byte-identical to the oracle, or the
  arms differ in something you did not intend.

Knob sweeps obey the same rule: a single-pass sweep produced a phantom +1.3% that vanished on interleaving,
and an unreproducible baseline 30% above anything else measurable. Re-run the sweep winner against baseline,
interleaved, before believing either number.

## 10. Confirm the counter is attached to code that runs

Before trusting any dump, grep for the writes to its accumulator:

```
grep -c 'in2_phase\[[0-9]\] *=' src/*.c      # 0 across the tree => never written
```

A declared-and-printed-but-never-written array reads as zeros or garbage and silently mislabels the profile.
A function can be dead the same way: a layer body marked "superseded by X, kept only for single-token
reference" had never been called, so timers inside it never fired. Check with `grep -rn 'fn_name(' src tools`
— if the only hits are the declaration and the definition, the instrument lives in dead code. The live path
is whatever the model's layer-loop macro calls; put timers there.

Grepping callers is necessary but NOT sufficient — live code can contain a second path this run never
enters. The decisive test is a one-shot firing probe inside the instrumented block:
`{ static int d; if (d++ == 0) fprintf(stderr, "HIT %s\n", __func__); }`. If a neighbouring block
(`TIMING`) prints and the probe does not, the instrument is attached to code the run never reaches,
whatever the grep said. Corollary: a counter that reads `0.000` while its neighbours read real values is
evidence about PLACEMENT, not about the counter — do not conclude the accumulator is broken.

## 11. Name every slot, in slot order

A printed table is only readable if its name array matches the slot order. Two printers existed for one
instrument: one correct, one shifted by one with no name for the final slot — so the largest span printed as
`"?"` and every other row named the slot before it, producing a plausible but wrong bottleneck. **When the
biggest row of a phase table is unnamed, stop and fix the table instead of interpreting it.**

Related trap: a dump nested inside another env guard prints nothing when its own flag is set alone
(`IN2_MOESPLIT` and `IN2_TIMETY` both sat inside `if (getenv("IN2_PERF"))`). Grep the dump's enclosing `if`
before concluding the flag is broken. If it still emits nothing with the right flags set, **move the dump
beside a block that demonstrably prints** rather than guessing at the guard — the `PHASE` dump in
`tools/inkling_gen.c` runs and prints, while a per-forward stats block in `wubu_inkling2_model.c` never
emitted at all. An instrument that emits nothing is worse than none; revert it instead of keeping it "just
in case".

## 12. Distinguish overhead-bound from compute-bound by arithmetic

Compute the achieved rate for a single call before optimising it. Dense projections costing ~1.0 ms per call
for a few hundred thousand MAC is orders of magnitude below the machine, so the cost is *overhead*, not
arithmetic.

Take the shape from a trace, not from the tensor name. Reading `q` as d->d (2304x2304, 5.3 MMAC) instead of
the actual 2304->384 (0.88 MMAC) inflated every rate derived from it by 6x without changing the verdict — but
it would have, near a threshold. `IN2_TRACE_NT=1` prints `ty/n_in/n_out` per call; use it. In that state the suspects are per-call allocation, dequant materialisation (e.g.
`in2_tensor_to_f32` on a tensor the `*_nt` quant-kernel branch never reads), and cache lookups — not the
kernel body.

Corollary: **prefill and decode have different bottlenecks.** In this engine prefill is expert-dominated
(~41% mlp+moe) while decode is dense-projection dominated (q + gate+wo + kv+conv ~59% against experts ~25%).
A split measured on a multi-token forward does not transfer to decode; measure at `n_tok=1` and at
`n_tok>=2` separately, and say which one a quoted share came from.

## 13. Three counter-hygiene rules that each cost a wrong conclusion

1. **Never report an identity result from a build that did not succeed.** A failed link leaves the previous
   executable in place, so the next run silently tests the OLD binary — producing both a false `IDENTICAL`
   (stale, unpatched) and false `MISMATCH` readings. Put the build and the test in the SAME command and
   require the build's `built` line before the numbers below it mean anything.
   Stronger form: the build command itself may not exist. `bash tools/build.sh` returned "No such file or
   directory" while the real entrypoint was `tools/build_gen_fast.sh`, and `oracle_gate.sh` rebuilds ONLY
   when the binary is missing — so several turns of `GATE PASS` ran a binary that predated every edit, and
   the resulting null speed result was read as evidence AGAINST a hypothesis. A build that does not build
   looks exactly like a change that does not help. Print the binary's mtime beside the gate line
   (`ls -l --time-style=+%H:%M:%S gen_fast.exe`) and require it to be newer than your newest source edit
   before quoting any timing.
2. **A grouped count is only a count if nothing truncates it.** `... | sort | uniq -c` piped through
   `head -10` cut a per-shape list after ten rows and turned 448 calls into "48", which was then written up
   as a structural correction. Sum the groups in code, or check the group count against the expected number of distinct shapes. The same trap applies to a profiler
   that prints only its top-N rows: a 220-site census printed 14, so a category sum read experts at 39% of the
   total when the full list put them at 72%. Gate the full print behind a flag (`IN2_CS_ALL=1`) and re-derive
   any category split from the complete list before acting on it.
3. **Know the accumulator's scope before dividing.** Cross-check it against a quantity whose scope you know:
   a run-wide total of 0.7387 s beside a per-forward phase total of 0.183 s means four forwards, not one.
   Divide by the forward count, then by calls.

Also: **never divide a phase's wall time by an assumed call count.** Count entries at every dense entry point
first (`in2_matvec_nt`, `in2_matvec_quant`, `in2_matvec`, `in2_matvec_quant_mt`, and the sliding-layer path),
because most work may not pass through the one you instrumented. A counter at a single entry point saw 24 of
~168 calls; a timed wrapper around the whole entry saw 448 run-wide. Per-call figures built on a guessed
population are the most common wrong number in this codebase.

Wrap the whole entry instead of editing each return: rename the body to `*_impl` and add a small wrapper that
times the call and counts it. That captures the early-return lane, the kernel branch and the float tail with
one edit, and it is what showed `in2_matvec_nt` is ~100% of layer time with `read 0.0000 s` — i.e. the cost is
inside the kernel branch (dequant + dispatch), not I/O and not call overhead.

## 14. Identity is per-operator engine routing, not "always use the fast path"

This engine deliberately runs a **mix** of numerics: most tensors take the quant kernel, and at least one
(`ty=30`, the sink projection, 2304->24) always takes the float fallback. That mix is load-bearing — forcing
everything onto the fallback (`IN2_NOFAST=1`) does **not** reproduce the oracle.

So the identity condition when touching a matvec path is: **each operator must keep using exactly the engine
the unblocked call used.** Not "use the kernel everywhere", and not "the result is close enough". Measured
consequences:

- Splitting one matvec's output rows across threads changes tokens in every implementation tried, including one
  that advanced `file_offset` by `row_off * row_bytes` and called the SAME `in2_matvec_nt` with a reduced
  `n_out` (identical per-row code by construction). A partial slab changes which engine the call routes to;
  two engines over one output range flips a greedy token. Before blaming floating-point reassociation for a
  mismatch, check routing: `IN2_TRACE_NT=1` prints `-> kernel` vs `-> FLOAT-FALLBACK` per call.
- Parallelising independent **ops** (e.g. `wk` and `wv` in two OpenMP sections) is identity-safe by
  construction — each call keeps its arguments and engine — but measured **-0.7%** under ABBA, because a
  parallel region per layer costs more than two concurrent 2304->384 matvecs save.
- `in2_try_f16` declines on `elem_off != 0`, so a row-offset call can never reach the GPU lane while offset-0
  can. Any scheme handing different offsets to different calls mixes engines by definition.
- `in2_matvec_nt` has no row-offset parameter, and `in2_matvec_quant` (which does) is a different kernel that
  does not agree bit-for-bit with it. Adding a row range is a kernel change with its own gate, not a wiring
  change — do not attempt it as a "quick parallelisation".

Gate every step: `bash tools/oracle_gate.sh` must print `15/15` before any timing is quoted, and the identity
run belongs in the same command as the build.

## 15. Prove the cost participates in threading BEFORE designing any parallelisation

One measurement decides whether a parallelisation idea has any chance, and it is not the tok/s A/B. Take the
single call you intend to speed up and time it at rising thread counts (`IN2_THREADS=1/2/4/8`, per-call
microseconds, same shape). If per-call time is flat, the kernel is serial and **every caller-side scheme —
row split, op split, block size, extra threads — is competing for a resource the bottleneck never used.**

Measured here for one 2304->384 quant matvec: 1633 / 1605 / 1588 / 1634 us at 1 / 2 / 4 / 8 threads, i.e.
~1.08 GFLOP/s single-core at every thread count. The whole-run 1.66x from 1 to 8 threads came entirely from
`mix` and attention, not from the projections holding ~82% of layer time. That one check retro-explains a
long run of correct measurements that produced no speedup, and it is cheaper than every experiment it saves.

Signature worth memorising: a per-call time implausible on **both** axes at once — e.g. ~1 GFLOPS *and*
~135 MB/s for the same call — is neither ALU-bound nor DRAM-bound. It is one core working while the others
idle. Call that serialisation, not "overhead"; "overhead" sends the next session hunting allocations.

Then the fix goes **inside** the kernel (parallelise output rows where every block runs the same code on the
same weights), not at the caller, and the acceptance test is the direct one: per-call kernel microseconds
must fall as threads rise, independently of tok/s — plus the gate at 15/15.

## 16. Microbenchmarks: state the working set, and multiply factors instead of hunting one mechanism

A probe whose working set fits in L2 measures COMPUTE, not memory. Print the working-set bytes next to every
ns/element or GB/s and compare only like-for-like; otherwise a cache-resident number gets compared against a
DRAM-bound engine and manufactures a bogus 7x. Measured on the same kernel and geometry, varying only the
memory behind it: 0.173 us/row L2-resident, 0.175 us/row over 113 MB pre-filled (residency costs ~nothing),
0.275 us/row over 113 MB never touched (first-touch faults ~1.6x), 0.342 us/row over the real GGUF through a
file-backed mapping (~1.95x).

When no single factor explains the gap, MULTIPLY the independently measured factors and check the product
before inventing a mechanism: 0.175 x 1.95 x 2.5 = 0.855 us/row against 1.25 measured left a residual of
1.46x and no mystery. Single-factor probes each eliminate a suspect; they do not have to reproduce the
engine's environment to be useful, but they cannot be added when the effects are multiplicative.

Express cost in ROWS and SECONDS, and treat bytes as a derived quantity. Per-row cost is only comparable
within one kernel family and quant type (a 2.56-bit IQ kernel legitimately costs more per element than Q8_0).
Deriving bytes from a row count without enumerating the per-tensor types produced a figure 6x wrong and a
"% of model per token" claim that had to be retracted; substituting one representative bpw across a mixed
type set is the error, every time.

Prefer a device counter to an inference about the device. Before building anything to fix a suspected I/O
limit, measure it: `typeperf "\PhysicalDisk(_Total)\Disk Read Bytes/sec" -si 1 -sc 9 -f CSV` during a
run showed 0.1 MB/s while the engine was supposedly streaming 100+ MB/token — which falsified the entire
I/O narrative and cancelled a resident-cache project that would have bought 0%. Run the falsifier the model
implies BEFORE implementing the fix it justifies; a falsifier that fires before the code exists is the
cheapest result in this whole workflow.
