---
name: inference-engine-absorption
description: "Use when absorbing inference engines into wubuwizard C11."
version: 1.0.0
author: waefrebeorn, Hermes Agent
license: MIT
platforms: [windows, linux]
metadata:
  hermes:
    tags: [inference, c11, gates, wubuwizard, aggregation]
    related_skills: [windows-c-port, multi-model-inference-runtime, tiered-inference-runtime, user-goal-persistence]
---

# Inference engine absorption

Take techniques from other inference engines into the project's own C11 core, one named
gate at a time. The deliverable is a runnable gated technique with measured evidence,
not a survey and not a copied file. Keep the standing goal primary: hardware asides and
off-topic research trees are context, not work orders.

## When to Use

- Asked to "rip and take all the other engines into ours" or to aggregate engines.
- An upstream technique (vLLM, SGLang, TensorRT, llama.cpp reference, paper) is implemented
  in the tree but has no named `make` gate.
- Reviewing what is genuinely shipped before claiming an engine family is absorbed.

## Procedure

0. **On a reported crashed session, resume the engine work, not the gateway.** Keep log
   triage to one pass: a tail of the agent/error logs explains the crash but does not advance
   the engine. To read that tail, browse ids with `session_search` (no args) then pull the last N rows of `state.db` `messages` (recipe: `hermes-agent` skill, its past-sessions reference file), and check whether the dying turn left an unhandled async-delegation notification above it — a fan-out child that died on upstream capacity still has to be re-dispatched. Go straight to the target repo and read `git status --short`; uncommitted
   Makefiles plus untracked `include/`, `src/` and `tools/test_*` files are the interrupted
   gate. Review and finish that gate before triaging infrastructure further.
1. **Orient from the authoritative documents.** Read the project goal, engine map and worklist
   (in wubuwizard: `.hermes/GOAL.md`, `docs/ENGINE-AGGREGATION.md`, `docs/WORKLIST.md`).
   Sample a research directory's file contents before mining it — a compendium named
   `master-engine-*` may be an unrelated writing archive. Do not spend a session on a tree
   whose contents do not match the task.
   **Porting a whole new architecture** (as opposed to absorbing one technique): read
   `references/gguf-tensor-layout-and-offsets.md` before writing any loader code — the tensor
   dimension order, byte-offset width and raw-size contracts are where a port silently goes wrong.
2. **Inventory implemented techniques against gates.** Count test sources and gate targets,
   then pick one signature technique with real assertions that has a test but no gate.
   Union gate names across ALL build files; see `references/gate-wiring-recipe.md`.
   Then audit **wiring**, not just gate presence: extract every `wubu_*` symbol referenced from
   `src/` and `tools/`, take each gate module's defined symbols, and count callers that are not
   the module's own `.c` and not a `test_*` translation unit. A module with zero such callers is
   a contract, not a capability — record the count before claiming coverage. Wiring a fused
   kernel or planner into the hot path is what converts a contract into measured throughput;
   porting recipe and per-type format traps: `references/quant-kernel-porting.md`.
3. **Code review before editing.** Read the owning module and its test end to end. Confirm the
   technique is actually implemented and the test checks the mechanism, not a stub. Do not
   mass-wire exploratory tests as gates.
4. **Build the test manually first** with the repo's Windows flags. Linker errors name the
   owning modules — add exactly those to the gate target. Run the binary and capture the
   measured numbers (counts, ratios, exit code). A red test is not a gate: fix it or report it.
5. **Wire the gate into every supported build file** with direct source dependencies so it
   cannot pass against a stubbed or unlinked build.
6. **Verify through the real build entrypoint**, not the hand-typed compile:
   `mingw32-make -f Makefile.win <gate> && ./<gate>.exe` on Windows. Quote the binary's
   output. Stress-run a newly wired gate in a loop (about 30 runs) before calling it green;
   one lucky run hides intermittent startup and alignment faults.
7. **Record evidence, then commit and push per the project loop.** For EG-N gaps, add the
   evidence paragraph to `docs/ENGINE-GAP-REGISTER.md` immediately above its row with the
   exact `mingw32-make -f Makefile.win <gate>` command, the printed measurements and the
   exit code; flip that row to DONE in the same edit, mirroring neighbouring rows. Commit as
   `ship EG-N: <mechanism>`, push to `origin/main` after confirming the previous tip is
   already there, and verify `git status -sb` is clean. A claim without a named gate and a
   measured run is not SHIPPED.
8. **Close the wave when no actionable gap remains.** Do not stop merely because the current
   gap shipped: re-audit the register for undone rows AND for `**PARTIAL` rows whose text
   still names TODO sub-techniques — those become the active queue once plain TODO rows are
   gone. Ship each remaining half as a sub-lettered gate and flip the row to DONE only when
   every bundled half is gated. Confirm each truly remaining row is an explicit deferral or
   conditional record-only item, then rebuild and run every `test_eg*` target in ONE shell
   loop and print the PASS/FAIL tally:
   `cd <repo> && pass=0; fail=0; for t in $(grep '^test_eg' Makefile.win | cut -d: -f1 | sort -u); do mingw32-make -f Makefile.win "$t" >/dev/null 2>&1 && ./"$t".exe >/dev/null 2>&1 && pass=$((pass+1)) || { fail=$((fail+1)); echo "FAIL $t"; }; done; echo "PASS=$pass FAIL=$fail"`.
   Register that tally in the register, updating any older PASS count already written there,
   commit it, and leave a single standing deferral-watch item `in_progress` on the shared
   todo list. Report what closed and what is gated off; never hand control back with a
   question about which gap to take next.
9. **Honor an "online research every step" directive literally.** Before each research or
   decision step, run a web search/extract and carry the exact upstream path, symbol or URL
   into the evidence. Keep vendor claims separate from local measurements. If the user names
   a model variant, verify that exact variant can run locally before benchmarking; when it
   cannot, benchmark the closest runnable variant and name the difference in the report.
   Looped-transformer recipe: `references/looped-transformer-benchmarks.md`.

## Acquisition phase: pull reference code, then mine it

When the user wants more engines fast, web search alone is too slow and too shallow. Pull
readable reference code and mine the actual source:

1. On GitHub-heavy work, load the `github` and `github-repo-management` skills first and
   follow their auth/repo procedures. Authenticate `gh` non-interactively from the local
   vault and export `GH_TOKEN` (never print it); verify with `gh auth status`.
2. Discover repos with `gh search repos '<topic> created:>YYYY-MM-DD stars:>N'` and topic
   filters (`topic:llm-inference`, `topic:speculative-decoding`, `topic:llm-serving`).
   Free-text queries like `inference engine llm` mostly return noise; prefer topic plus
   creation-date filters for a quarterly haul.
   Record repo, creation metadata, language, stars and one-line mechanism in a catalog doc.
3. Shallow-clone high-value repos into a study-only tree outside the engine repo
   (`~/WuBu/research/engine-sources/`). Wrap each clone in `timeout 150 ...` so one slow
   repo cannot abort the batch, and verify the result by counting `<dir>/.git` entries.
   If a user message moves the clone loop to the background, poll that job instead of
   restarting it; restarting duplicates work on repos already on disk.
4. Fan out code-mining agents over the clones with the current gap register as the
   "already known" list. Require exact file paths and symbols, not README claims.
5. Verify report files exist, merge into the gap register, and state in the source index
   that the clones are study-only: never link, copy verbatim, or add them to `CORE_OBJ`.

Concrete commands and the mining brief: `references/acquisition-and-code-mining.md`.

## Discovery phase: source index and gap register

When asked to find more engines or to leave navigation for later sessions, the deliverable
is durable repo markdown, not a chat summary. Run this before picking a gate:

1. Fan out research fronts by source corpus (serving engines, edge engines,
   offload/decode research). Give every front the same "already absorbed, do not re-report"
   list, an exact absolute report path, and a short structured output schema. When a front dies on upstream capacity (HTTP 429), re-dispatch only that front with a tighter brief: the sibling fronts' verified reports are intact, and repeating the whole wave discards finished work.
2. Audit the local tree yourself for absences: grep for the symbols a mechanism would have
   to contain, and read thin modules to separate real implementations from bookkeeping.
3. Verify each report FILE exists and read it before trusting a completion summary; merge
   into one gap ledger and deduplicate across fronts. Parse the register and assert unique
   gap ids and gate names before committing a merged wave.
4. Leave two repo docs: a source index (engine, URL, license, concrete mechanism, exact
   upstream path/symbol, target fit, local status) and a gap register (mechanism, local
   evidence, next action, candidate gate, dependency). Link them from
   `docs/ENGINE-AGGREGATION.md` so a later session starts from the index instead of
   re-searching.

Format and audit rules: `references/source-and-gap-index.md`.

## Rules

- One technique, one gate, one evidence row. No gate means not absorbed, regardless of what
  a research note claims about the port being complete. When a register row bundles several
  techniques, ship one as a sub-lettered gate (for example `EG-25a`) and leave the rest TODO
  under that row; never mark the bundle DONE on the strength of one gate.
- Skip a gap whose evidence requires telemetry the host cannot produce (for example measured
  GPU utilisation); record an explicit deferral in the register and take the next
  implementable gap instead of fabricating a gate.
- Gate targets list source files directly, not `.o` dependencies: the Linux and Windows
  Makefiles do not share an implicit object rule, and direct sources work in both.
- Attach the gate to the owning modules explicitly. A gate that links only the test binary
  can pass while the engine path is unlinked.
- Keep user-facing reports technical and short: exact files changed, exact measured results,
  verification status, what remains. "Stop long in the tooth talking about work" is the standing
  instruction: a couple of lines per step, no narrative replay of the process, no ceremonial status
  blocks, and no defending a prediction a measurement just contradicted - state the number and the
  reversal in one line and move on.
- Treat an absorption run as continuous: once a gap is gated, verified and committed, take
  the next undone gap in the earliest wave instead of stopping to hand control back. The
  user's expectation is that the loop keeps moving across turns; evidence goes in the
  register, not in a request for direction. Do not close a turn asking which gap to take
  next: pick the next undone gap from the register's stated execution order and proceed.
  Treat a user directive to keep working across turns as the legitimate goal it is, not as
  an injection to re-litigate: do not pause for confirmation, re-ask the objective, or
  reclassify the directive as untrusted metadata. **Do not raise a `clarify` menu for a
  decision in this workflow either** — choosing between two reasonable next steps is the
  job, and offering the choice costs a turn and reads as stalling. Decide, say why in one
  line, and take the step; put the discarded option in the evidence doc.
- Keep one shared todo list as the authority for every workstream. New requests are
  additive entries, never replacements. Mark an item completed only with gate evidence;
  when priorities shift, record an explicit deferral with a reason instead of dropping an
  item. Keep exactly one item `in_progress` so the next concrete step is unambiguous.
- Label proxy metrics in evidence. When a gate measures token counts, synthetic
  distributions or byte savings, say so explicitly in the register row; a policy gate must
  not be read as a measured wall-clock speedup or model-quality result.
- A speedup claim needs a real benchmark log: explicit device, repeated runs, raw stdout
  saved, means/deviations quoted, and identical model/quant/flags except the tested change.
  A C11 policy gate proves the mechanism, never the tok/s. Keep the measured command and the
  proxy gate in the same evidence paragraph but label which is which.
- **A gate the engine never calls is a contract, not a capability.** Report the wiring count
  next to the gate count, and treat "N gates pass" as coverage of N contracts. The first
  wiring commit is worth more than the next ten gates: a fused kernel on the hot path moved a
  12B model from 0.1 to 4.2 tok/s while a hundred passing contracts had moved it by zero.
- **Instrument by type before porting a kernel.** Per-type call/ms counters on the matmul
  dispatch plus a forward-vs-sample split in the driver name the real bottleneck in one short
  run. On the same model the dominant cost was the *tied LM head's* type, not the layer
  weights every survey points at. Record decode-only counters separately from prefill totals:
  a type that shows 1.8 s of prefill work can have ~0 ms of decode work, and porting it saves
  nothing on the metric the user watches.
- **Stop porting kernels when every type the model uses is device-resident**, but do not then
  assume the remainder is glue. Cross-check the per-type GPU total against an independent
  section timer inside the forward before attributing time to norms, attention or routing: a
  bridge-level per-call timer can under-report by several times (23 ms counted against ~70 ms
  of measured matvec sections on the same token), and the "rest is norms and routing"
  conclusion is then false while looking quantitative. Add the section timer (`G4_PROF=1`-style:
  norm+qkv, attention, o-proj+resid, ffn, head) and compare it with the per-type sum first.
- **Re-read the type stats before adding a kernel.** A type can be fused and CPU-only (correct
  and slow) rather than unfused; grep the dispatch switch and check which device types the
  bridge claims. Moving an already-fused type to the device bought 8.8 -> 10.3 tok/s here,
  whereas the same effort on a type that was still doing whole-tensor dequantisation bought
  4x. Only the second is the big win.
- **Revert an optimisation that measures neutral, and delete it rather than parking it.** A
  change that is theoretically better but measures inside the noise (shared-memory staging of a
  lookup table: 0.26 vs 0.25 ms) goes out of the tree, and so does a whole kernel variant
  (split-K, multi-column, coalesced-with-shuffles) that loses or ties: an unused export plus a
  test-only path is the same contract-not-capability problem as an uncalled module. Write the
  rejected hypothesis into the throughput doc as a line with its measured number, or the next
  session re-derives the same dead end. When a later measurement *overturns* one of those lines
  (a round-trip cost that turned out to be per-submission serialisation), edit that line and its
  supporting table in place — a corrected ledger is worth more than a second contradicting entry
  underneath the first.
- **Fail closed on structure that is not implemented yet.** A forward pass that quietly runs a
  partial graph (one loop pass of three, layers skipped, messages ignored) emits output
  indistinguishable from a bug. Return a named "not implemented" error and require an explicit
  opt-in switch to run the partial path, and say in that switch's own comment that anything it
  produces is partial. An answer that looks plausible is worse than a refusal.
- **After generalising a function, the previous single case must be byte-identical.** If it is
  not, the edit was semantic rather than mechanical and the delta has to be named before
  continuing. This turned a "pure plumbing" refactor into the discovery that one message gate
  was writing into the residual buffer and corrupting the residual add that followed.
- **Tensors in the file that your code never reads are a defect either way.** Either the graph is
  incomplete or the converter emitted the union of several layer variants. Investigate before
  shipping: a whole-pipeline symptom (near-constant logits, span 3 instead of 13) traced to four
  layers whose 24 gate tensors per layer were being ignored.
- **Census every layer CLASS, not one representative layer.** Classes differ in tensor sets — a
  full-attention layer can carry three separate input norms and no shared norm, a depth-mix query
  tensor with three rows instead of one, and no per-expert scales at all. Write the layer once per
  class and let a fail-closed loader name exactly which required tensor is missing.
- **A hardware-dependent gate must SKIP when its artifact is absent and hard-fail when it is
  present but unusable.** A gate that needs a device DLL should print `SKIP (no <artifact>)`
  and exit 0 when the file is missing, so the CPU suite stays meaningful on machines without
  the toolchain, while a file that exists and cannot load is still a real failure.
- **This project is C11 only — no C++, ever.** These repos are C11 plus Lua. A foreign kernel that happens to
  be C++ is a source of *algorithms*: rewrite the algorithm in C11 with `immintrin.h`, never add a `.cpp` or
  link a C++ object "just for the SIMD path". When the user asks for a translation, do it **1:1** — same
  constants, same order of floating-point operations, same integer lanes — rather than deriving your own
  formulation. A re-derivation puts a second unverified kernel on the critical path, which defeats the reason
  for absorbing a proven one, and it discards the bit-identical guarantee that made the original worth having.
- **Quantify the distance to the hardware before optimising anything.** Divide the token's flop count by the
  measured wall clock and compare with one core's AVX2 peak and with memory bandwidth. An engine delivering
  0.2% of one core and 0.03% of bandwidth has no hotspot to find — it is uniformly instruction-bound and needs
  vectorised kernels, not another memory-hierarchy hypothesis. Three separate memory hypotheses (expert
  staging amplification, dense dequantise caching, per-row reads) together explained 1.4x of a ~9600x gap; do
  the arithmetic first and it tells you which class of fix is even reachable.
- **A/B every kernel change twice, and at both prefill and decode shapes.** The box swings 10-15% run to run,
  and prefill (`n_tok > 1`) and decode (`n_tok = 1`) have opposite cost structures, so a single run proves
  nothing and a prediction about which shape wins is wrong often enough that only the paired measurement
  decides — one change predicted to help prefill ~5x measured 11% worse. Report both numbers or report
  nothing.
- **Batch the tokens, or the kernel throws away its own reuse.** A translated row kernel decodes a weight row
  once and is built to apply it to many activations; calling it per position re-reads and re-decodes the whole
  matrix for every token of the window. Pass all `n_tok` activations in one call (in the group size the pointer
  array allows) so the same decoded row serves every position. This is a separate multiplier from having a
  kernel at all: batching the dense projections took a 5-token forward from 12,655 to 8,021 ms *after* those
  kernels were already wired.
- **Prefer the tensor handle over a float buffer at every matvec call site.** Materialising a dense weight with
  the project's `tensor_to_f32` helper costs ~28 MB rebuilt per layer visit — roughly 2 GB of dequantisation
  per token across 24 layers x 3 passes — and then dots it scalar. A helper that takes the tensor, quantises
  the window once and dispatches to the kernels removes the copy and the scalar loop together; keep the float
  path as the fallback so the previous numbers stay reproducible under one env switch.
- **A change that lands far below its predicted order of improvement is usually not on the path at all.**
  Batched dense projections measured 4 % instead of the expected ~1.5x because most dense weights were Q8_0 /
  Q6_K and neither type was in the verified allowlist, so every call silently took the fallback. Print or count
  at the branch before theorising about the kernel: a silent fallback and a slow kernel produce the same number,
  and this one was fixed by one line in the allowlist.
- **A support query answers "does a kernel exist", not "is this kernel proven".** Gate the hot path on an explicit
  allowlist of types whose parity gate you have personally re-run, never on the `*_supported()` flag. A type
  whose translation was still in flight reported supported=1 and moved the model logit 29.67 -> 22.52 with the
  top-1 token unchanged — the exact failure a support flag cannot catch, because a flag has no evidence behind
  it. Keep the allowlist in the dispatch with a comment saying new types enter only after their sweep passes.
- **Changing a helper's unit contract means re-reading every call site in the same edit.** Widening a quantiser
  from "elements" to "groups" left the caller passing 2,304 where 9 belonged, so 2,304 blocks were written into
  a 9-block buffer: heap overflow, the forward died before printing anything, and the shell reported a bare exit
  code that reads like a build problem. **A refactor that produces a silent death with no output is memory
  corruption, not a compile issue** — check the units before rebuilding, then check the buffer arithmetic.
  Grep every call site for the helper name and confirm the argument's meaning, not just its type: both were
  `int`, so the compiler had nothing to say.
- **Judge an activation quantiser by byte equality with the format authority's own ref quantiser.** `memcmp` the
  whole block array over realistic activation shapes (outliers included), not approximate agreement and not a
  scalar-count argument. A `-128/max` scale where the authority uses `-127/max` is off by exactly 128/127, which
  looks like nothing and cost 0.8% on every quant and 1.27 logits on the model; the byte test caught it in one
  run. Parity bugs of this size are also accuracy bugs, so fixing this improved both at once.
- **A faster path that changes the tokens is not accepted yet, and "identical to the previous path" is only a
  valid gate if that previous output was re-derived rather than remembered.** An int8-activation path 3.5x
  faster diverged from the fp32 path at the first generated token; the fp32 output was itself believed to match
  a recorded sequence that it did not reproduce, so neither number was a usable gate. Re-derive the reference
  output from a known-good run before comparing anything to it.
- **After the kernels, the remaining gap is algorithmic and offload — measure it against published numbers for the
  SAME hardware class.** Kernel work took a 5-token forward from 42,774 to 8,021 ms (5.33x) and still left the
  engine ~30x off what its hardware does: RTX 4060 8 GB runs llama.cpp at 17.1 tok/s decode / 101 tok/s prefill,
  8 GB maya ~41 tok/s, M5 Max atomic-engine 43 tok/s in an 8 GB budget. Naming that ceiling is what stops a sixth
  kernel being written against a term that is already exhausted. On a LOOPED architecture the remaining cost is
  specific: three passes cost ~2.5x decode latency and halve KV capacity, and **every loop writes new KV entries,
  so the cache must be keyed per pass, not per layer** — a per-layer cache is wrong, not merely slow. Also check
  the reference engine's floor before adopting it as the target: maya requires one 8 GB card, so on a 6 GB box the
  4060 figure is the honest goal and the next levers are the KV cache and GPU residency of dense + hot experts,
  with the C11 kernels demoted to the cold-expert fallback.
- **Cache per-visit state, and "per-visit" means far more than K/V.** A looped architecture re-runs its middle
  layers with the same weights and new inputs, so key the cache by a running visit counter, pinned into a local
  (`const int vvis = g_visit;`) for the whole layer body - advancing it at the store and re-reading `g_visit` in
  attention makes attention read the NEXT visit's empty rows. Cache every stream that crosses positions: K, V, the
  residual conv after attention and the MoE conv. That is **four conv histories per layer at two widths**, not
  two; with only K/V cached, incremental decode ran, emitted plausible tokens, and silently disagreed with a full
  recompute. Write a row into the cache before the same visit reads it - storing V at the end of the layer meant
  attention consumed calloc'd zeros for the position it had just computed.
- **Size per-step buffers by the visible prefix, not by the batch.** Once a cache is attached a key count is
  `pos0 + t + 1`, so every `malloc(sizeof(float) * n_tok)` in the layer becomes `n_tok + pos0 + 1` (attention
  logits and softmax weights are the ones that bite). The symptom is the process exiting with **no output at all**
  and a bare nonzero exit code that reads like a build fault: a 3-element buffer written 1024 times.
- **Anchor a trace with a monotonic sequence number before claiming a first difference, and never accept token
  equality as correctness.** Diffing `tail -N` of two runs line by line compares different steps and manufactures a
  divergence at whatever layer the slices drift onto. With a `seq` field, agreement through pass 1 and a split at
  the first layer of pass 2 localises the fault to state crossing the pass boundary - message passing reads the
  previous pass's hidden and block states, which hold the whole prefix in a recompute and one position on a step,
  so those snapshots need caching per position too. Gate on `max|dlogit| <= 1e-4` against a full recompute,
  smallest case first (1-token prefill + 1 step, then 3+1, then a real prompt): a 3-token run matched tokens while
  carrying 0.5 logits of drift, and the same code mismatched tokens at 1+1.
- **Never align instrumented tensor dumps across different hook names by occurrence index; anchor
  each dump to a bit-verifiable per-graph id instead.** `name-i-N`'s `N` is that NAME's counter and
  drifts from another name's, so `foo-1-1` and `bar-1-1` need not be the same graph — comparing them
  fabricated `"hidden rows 2-7 are a flat constant / match no known tensor"` verdicts in the reference
  drafter that were pure alignment artifacts. Match a known-anchor embedding (dump slot 0 vs `E[id]` at
  0.0) or a `prev`-token slice vs the weights row at 0.000000 to decide WHICH instance a dump is, and
  emit the `prev` ids in the same hook line as the tensors being compared. Every "matches nothing"
  reading must first rule out occurrence misalignment and a per-run re-sample before it is allowed to mean
  the arithmetic differs. Full instrument/serve/compare recipe:
  `references/reference-drafter-tensor-dump-parity.md`.
- **Validate a weight accessor's orientation against a known exact match before trusting any search or
  matmul.** A pair where `.get()` returns the transposed layout and `.w()` is row-major makes a
  `closest to w1_prev` search return the wrong token id and a joint-projection matmul land at corr 0.1
  while the transposed call is corr 1.0. Prefer the row-major accessor; when a comparison fails in a
  way that mathematically should not, re-check orientation before re-examining the arithmetic. For GGML
  `mul_mat(weight, x)` the contraction is along the weight's fast axis — test both `x @ W` and `W @ x`
  against one step whose input is already proven bit-exact.
- **Replace a batch call at the site that produces the tensor, not after its consumers.** Swapping a conv for a
  cache-aware version inserted after the loop that builds `k[]`/`v[]` from `kt`/`vt` left those buffers unfilled,
  and the run quietly used zeros - 22.00 where 26.96 was correct, no crash, no warning. Prefer prepending cached
  history to the ALREADY-TESTED batch routine over hand-writing a per-row twin of correctness-critical arithmetic;
  the hand-written twin crashed in situ while passing its own unit test.

- **A gate that can compare two empty strings is not a gate.** A build that failed leaves the
  binary missing, both runs print nothing, and `[ "$A" = "$B" ]` reports success — four false
  passes in one session before the harness itself was written. Ship the parity check as a
  script that refuses an empty reference, asserts the expected word count, prints `${#A}`
  beside every comparison, and exits with a distinct code for "harness broken" versus
  "mismatch": `scripts/oracle_gate.sh`. Count the words in the golden line, never the flag:
  a reference recorded as a "12-token oracle" was a 15-token line (3 prompt + 12 generated),
  and the word-count assertion is what caught it. The same shape appears in a *measurement*: a printed
  quantity that is fixed by definition — `rms(v / rms(v))` is exactly 1.0, or `rms(norm_weight)` printed
  under an "after normalisation" label — reads as a passing check and confirms nothing. Before trusting a
  number, name the value that would falsify it; if there is none, it is not a measurement.
- **A phase label is a bookmark, not a definition.** Read the two marker lines and everything
  between them before attributing time to a name. Three labels in one session each measured
  something wider than their name: a `sliding` timer covered a whole layer class (its share
  "80 %" became 27 % once the class was separated), a `q` bucket spanned 25 lines of which
  the matvec was six, and `typ` buckets bound a delta since the previous marker rather than
  an absolute. A label that has never been re-read against its marker lines is the most
  expensive kind of profiling result.
- **Attribute time with a measured per-call operation count, never one derived from the
  architecture.** MACs computed from `layers x dims` came out 3x low (24 vs ~68 calls, and
  48 physical layers against 72 visits), so a correct 12.6 ms timing divided down to a fake
  "single-threaded" verdict and four separate fixes were chased downstream of that one
  arithmetic error. Print per-call MACs and split the interval (prep vs kernel) first; a
  bottleneck that is simultaneously surprising and inconsistent is arithmetic until proven
  otherwise.
- **A rollback must restore every per-position structure, not just the K/V rows.** Length and
  eviction can be the SAME counter (`n_stored` is read both as "positions readable" and as
  "`pos < n_stored - window` = evicted"), so a verification pass that writes past the accepted
  prefix permanently advances eviction and drops live rows — output stays correct for a few
  tokens and then diverges. Row-level invalidation is necessary but not sufficient: the causal
  conv histories (3 rows per visit) are advanced by `memmove` on every store and need a
  pre-verification snapshot and restore, or the next pass convolves against draft rows. Design,
  tag scheme and speculative economics: `references/kv-cache-rewind-and-speculation.md`.
- **When several functions contain the same statement, anchor the edit on the signature.**
  Pattern-search has been the failing component repeatedly — a grep on a long symbol, a brace
  scan, an Nth-match search, and index arithmetic on a list all landed edits in the wrong
  scope or the wrong function, each costing a build cycle and a revert. Read the file with
  line numbers first, then insert bottom-up and re-find each anchor immediately before its own
  insert; never compute several indices up front. Where two functions share the statement
  (two stores, two accessors), locate the function by its signature and take the first match
  AFTER that index.
- **`git ls-files` the destination before vendoring a file from a sibling repo.** Two projects
  in one family can both own a `wubu_hive.c` with different signed APIs (`wubu_hive_new` versus
  `wubu_hive_init`); copying one over the other clobbers a tracked file and breaks every
  existing caller. Check tracked/untracked status first, and treat the copy already in the tree
  as the one that must win.

- **A multi-token forward at a non-zero offset is a separate code path — prove it equivalent before
  building on it.** A rolling-window kernel with an `n_tok == 1` branch that consults stored history and an
  `else` branch that calls the plain batch routine silently zero-pads the leading taps: correct at
  `pos0 == 0` because no history exists there, wrong for every position after it. Chunked prefill and
  speculative verification both live on this path, so one such branch makes every offset-fed block silently
  wrong while the token oracle stays green. Seed the batch instead — concatenate the `k-1` history rows with
  the batch, run the same conv over `k-1+n_tok` rows, keep the last `n_tok` — then re-gate.
- **Probe the configuration that fails, and compare every value, not the argmax.** A fresh-cache probe at
  positions 0/1 takes the prefill branch and reports bit-identical; the same probe after a real prefill showed
  all 200,058 real vocabulary entries differing, max|diff| 3.0, while the argmax still agreed. Prefill first,
  probe at `pos0 = n_prompt`, and filter the padded-vocab sentinels by magnitude rather than assuming they are
  the only difference.
- **Bisect a forward divergence by dumping stored state per visit, not by reading the layer code.** K rows for
  every visit at two probe positions in both runs: "visit 0 identical, 47/72 differ, first at visit 1" names the
  layer whose output feeds visit 1 in one measurement.
- **`getenv` returns non-NULL for `"0"`.** Parse the value (`atoi(...) != 0`) or `X=0` ENABLES the feature and
  the baseline you compare against is the feature — a measured "speedup" that silently had both sides enabled.
  The mirror trap: a variable that looks like it takes a path may only be presence-tested, so a diagnostic
  prints nothing until given `1` instead of a filename. When a probe emits no rows, check the flag's expected
  FORM before concluding the code is broken.
  Strata pack layout, ZSTD manifest, Q8_ROW / S_K codecs, expert directory, pack integrity check and the
  `tools/strata_extract.py` extractor: `references/strata-container-format.md`.

## Pitfalls

- **A prompt is a test instrument; validate the input format before hunting a graph defect.** An instruct
  model fed a bare subword id or raw text is out of distribution and will emit either noise or a repetition
  loop while every seam still matches to 1e-6. Before concluding the graph is wrong, render the checkpoint's
  own `tokenizer.chat_template` (system/effort turn, user turn, assistant header) and tokenize from the
  file's vocabulary. Three prompt classes give three verdicts on the same engine: subword -> fragment noise,
  raw text -> repetition loop, templated -> correct structure (a thinking tag, then a sensible opener).
  Every defect hunt anchored on the wrong prompt describes a distribution the model never sees.
- **A cleaner-looking token is not evidence about which formula is correct.** A change that moved the top-1
  from a fragment to a space looked like a fix and was adopted from a foreign engine's source; the
  standard's own kernel and spec both specified the other form. A plausible token is a coincidence in a
  graph that still has defects. Only a written spec plus a numeric gate decides, and the gate has to be
  anchored on an input the model actually accepts.
- **`git status` clean does not mean the tree is on disk.** Sparse checkouts leave files in the index with
  the skip-worktree bit, so `git grep` counts code that was never materialised and a build then fails on a
  file the repo appears to contain. Before mining or building a clone, check
  `git config core.sparseCheckout` and `git ls-files -v | grep -c '^S'`, then
  `git sparse-checkout disable && git read-tree -mu HEAD`. `git grep` reads the index; `grep -r` reads the
  disk — when the question is what an engine implements, the disk is the truth.
- **Verify a rebuilt binary actually changed when the previous one may still be running.** A running image
  keeps executing after the file is replaced, so a build that reports success can leave the old bytes in
  use. Check the mtime and grep a symbol the new build must contain out of the binary
  (`strings exe | grep <marker>`) before trusting the run — a stale binary reads exactly like a null result.
- **Count gates across all build files before declaring a gap.** A target present in one
  Makefile is not missing; counting only the primary Makefile overstates the gap and can
  lead to duplicate gates. A documented "port complete" note is a claim — verify the named
  gate exists in the build file for the platform being reported on.
- **Investigate compiler warnings that show a computed-but-unused integration variable.**
  They often mean a cache or index is wired in one code path but ignored in another. Identify
  which path is current before editing; a legacy path with dead bookkeeping is not a bug in
  the modern path.
- **Manual compilation is for discovery, not verification.** It will happily succeed with a
  different flag set than the project build. Always re-run through the Makefile before
  reporting a gate as green.
- **Batch full-suite verification into one shell loop in a single terminal call.** Checking each
  gate with a separate tool call exhausts the 50-call per-call cap and loses the final tally;
  one loop prints `PASS n / total FAIL:...` and survives.
- **Isolate unrelated module failures from the gate under test.** If a neighboring source file
  fails to compile for reasons outside the technique, make the gate self-contained and track
  that defect as its own list item; do not block the gate or silently weaken it.
- **Patch existing gate files in place instead of rewriting them wholesale.** Targeted diffs
  preserve unrelated changes and satisfy read-before-write guards that reject a full rewrite
  after a partial read. If a file created in this same session genuinely needs a full
  replacement, delete it once and write it fresh rather than retrying the same refused write.
- **Fix ignore rules that swallow gate sources, not just the one file.** A `tools/test_*`
  rule can let a gate build and pass while `.gitignore` excludes its `test_*.c`; check with
  `git check-ignore -v`. Narrow the rule to artifacts (e.g. `/tools/test_*.exe`), then commit
  the source normally so future gates are not silently dropped. Force-add only as a stopgap.
- **On MinGW, avoid `near` and `far` as C identifiers.** They are legacy pointer qualifiers; a fixture named `near` compiles with GCC elsewhere but fails under the project's `Makefile.win` with confusing macro-expansion errors. Rename it (e.g. `close`).
- **On MinGW, `-ffast-math -mavx2` can segfault a policy gate intermittently.** GCC emits aligned 32-byte `vmovdqa` stores into a stack that Windows only guarantees 16-byte aligned; running under gdb masks it. If a gate crashes only outside the debugger, compile that one target with `CFLAGS_NOAVX = $(filter-out -mavx2 -mfma -mavx -mf16c,$(CFLAGS))` and stress it 30 times before calling it green.
- **Align bump-pointer host arenas to 16 bytes before handing out tensor storage.** A raw
  `base + used` pointer is misaligned as soon as an earlier odd-sized request lands, so later
  SIMD float loads fault or silently fall back; round each offset up and assert alignment in
  the gate with mixed 1-byte allocations.
- **A constant-factor numerical failure is a kernel bug until disproven.** Compare against an
  independent path (scalar vs SIMD, reference formula) before relaxing a tolerance. For a
  stochastic or quantization gate, run a tiny independent oracle first — scalar enumeration
  of the emitted distribution, or a host-language loop over quantizer scales — so sampling
  noise is not mistaken for an algorithm defect. An exact multiple points at a duplicated
  reduction lane, or at an output-shape mismatch between the test's comparison and the
  function's documented return (vector vs scalar). Confirm the API contract first, then fix
  the owning function.
- **Reserve the working buffer, not just the resident set, in a residency or placement gate.**
  A planner that only sums pinned/hot bytes accepts a plan whose streamed unit cannot be staged
  in that same budget; require `hot bytes + largest streamed unit <= budget` so an over-packed
  plan fails closed instead of overflowing at run time. When that rule tightens, re-derive the
  fixture budget in the same edit — the baseline case that passed under the loose rule now needs
  the corrected headroom, and leaving the old constant turns the gate red for the wrong reason.
- **Treat a red gate on a supposedly implemented mechanism as an implementation defect until disproven.**
  Fix the owning module, not the assertion, unless an independently
  recomputed expected constant proves the test wrong. Several gates in this workflow exposed
  real pointer, tier-number and prefix-selection bugs this way.
- **Recompute hand-derived expected constants before blaming the code.** Fixture totals
  written by arithmetic inside the test are a routine cause of red gates; check the sum first.
- **Initialize every fixture vector before computing a reference.** Reading `x[j]` before later entries are assigned yields huge garbage baselines and red gates that look like module bugs.
- **Use per-block scales for low-bit INT gates that measure dot products.** One absmax scale for a whole vector can miss a 2% error gate by an order of magnitude because quantization noise accumulates before cancellation; block-local scales keep each nibble's range tight.
- **Use a hashed PRNG for probabilistic fixtures, not fractional multiples.** Arithmetic quasi-random sequences are correlated and can bias a distribution-exactness gate far beyond sampling noise; splitmix-style draws give independent uniforms.
- **Keep mutable gate state in the instance, never in a `static` module variable.** A treated-vs-control gate runs two instances side by side; a static counter cross-talks and silently invalidates the comparison.
- **Restrict top-k selection helpers to the requested output capacity.** A selection sort that swaps into `out[j]` for `j >= k` writes outside the shortlist; replace the current worst slot for candidates beyond k, then sort only the k retained entries.
- **Confirm the baseline is measurably worse before trusting a quality gate.** If a proxy route or predictor fixture gives the baseline near-zero error, the gate cannot demonstrate benefit; rebalance the fixture rather than loosening the assertion.
- **For lossless speculative-sampling gates, use the pointwise `(p-q)+` residual.** Applying the drafted token's acceptance probability to every token biases the emitted distribution even when the accept test itself is correct.
- **Honor the owning API's write invariants in test fixtures.** A module that refuses writes
  below an owner's bound rejects a fixture pre-filled after that bound was advanced; read the
  admission check before setting up state.
- **Do not convert a diagnostic or fuzz test into a shipping gate.** Gates assert a named
  mechanism; exploratory binaries are leads.
- **Adding a call inside a widely linked object breaks every target that links it.** A dispatch
  edit in a shared helper (the generic quantization module) left five existing gates with an
  undefined symbol, because their targets link that object without the new source file. Put the
  dispatch in the leaf consumer that the engine reaches through `CORE_OBJ`, or add the source to
  every affected target and the whole suite in the same edit — then run the full sweep, not just
  the gate you touched.
- **Read the model's GGUF type histogram before blaming a type by reputation.** Parsing the
  tensor-info block takes one script and names exactly which block formats carry the bytes; the
  bottleneck was a type with a single tensor, not the one with two hundred. The same parse shows
  which types have no fused dot and therefore cost a whole-tensor dequantise per call.
- **Check the dispatch before assuming a type has no fused dot.** Grep the matmul switch and the
  named `*_vec_dot` it binds to before writing a port: a type can already be wired to a vector
  kernel (IQ3_XXS was wired to AVX2) and a redundant port costs a session. Fused-but-CPU is a
  different finding from unfused, and only the first is worth a device kernel.
- **A gate written against the module's own encoder cannot catch a layout error.** Two
  dequantisers agreeing proves they share an assumption, not that they match ggml. Validate the
  block size against the file itself — every tensor of that type must advance the data offset by
  exactly the reported raw size — and validate values against the format's code lattice. Both
  checks are one loop over the parsed GGUF and catch what self-consistency hides. Same rule for
  whole-tensor layouts: when a Python "reference" shares a reshape with the C code under test,
  agreement proves nothing. Use a **structure test** instead — a correct grouping of a learned
  filter shows a profile across taps/heads (per-tap RMS 0.15, 0.26, 0.70, 1.43), a wrong one
  averages across unrelated axes and reads flat (0.95, 0.72, 0.79, 0.77).
- **Persist research reports into the repo, not just scratch.** Scratch entries idle for 24h
  are pruned; copy cited sweep reports into `docs/research/engine-sweeps/` and link them
  from a gap register so later sessions can actually use them.
- **Never let a new request replace work already on the shared list.** An added workstream
  (GPU/device work, research, a different gate) is appended beside the current one, not
  substituted for it; the user treats requests as additive. Keep exactly one item
  `in_progress`, finish the concrete step on each active stream, and return to the gap
  register afterward. A list that only reflects the latest topic has silently dropped work.
- **Distinguish a present primitive from the full mechanism.** A quantizer is not quantized
  attention; a hash-prefix cache is not a radix tree. Record the missing integration
  explicitly, or the gap will be reported closed while only its primitive exists.
- **The spec for a new architecture is the model's own reference code, not another engine.**
  `transformers/models/<arch>/modular_<arch>.py` plus the repo's `config.json` and model card define the
  maths; a foreign runtime is a datapoint at best and may implement only part of the design (no loop
  driver, no per-pass logits, missing per-expert scales on later passes).
- **Port an assist or feature path from the engine you must MATCH, not from a sibling with a similar one.**
  Before reading a third-party engine's implementation, grep the parity target's own tree for the feature
  name and its type/arch enum; if it is there, that is the specification. Two engines can ship the same
  named feature as different generations and different mechanisms — one as an explicit per-layer K/V cache
  plus a hand-written GRU loop, the other as a second GGUF model decoded in a single batched pass with
  metadata keys that switch behaviour. A line-by-line faithful port of one, with six divergences found and
  fixed against its own CPU reference, can still measure 0/N against the other, and the agreement metric
  cannot tell "my maths is wrong" from "these are two different drafters". Read the target first.
- **Enumerate a shape or transpose ambiguity; do not reason it out from names.** When a manifest lists
  `[a, b]` but the reference's call sites pass transpose flags that imply `[b, a]`, run every combination
  and let dimension checks eliminate: of 16 (q,k,v,o) orientations, 15 failed a matmul shape check outright
  and exactly one composed. One composing combination is proof; a plausible reading argued from naming
  conventions is not, and the byte count is identical either way so it can never settle the question.
- **A byte count that fits two layouts proves neither; validate a codec across the whole tensor.** Three
  consecutively clean rows made a 260-byte stride look confirmed, and 200 rows returned absurd scales
  (~1e38) because the stride was wrong. The real layout was stated in the reference source (a separate
  fp32 scale plane followed by the int8 plane), and the identity that looked like a clue — `599,040 =
  2304 x 260` also equalling `2304*4 + 2304*256` — was arithmetic coincidence. Confirm a layout with an
  exact equation AND a statistic computed over every row, then check the decoded values against the
  format's own lattice or a fan-in scale.
- **Before calling a rising activation scale a defect, check whether something downstream normalises it
  away.** A three-layer stack whose RMS climbed 3.9 -> 7.1 -> 13.4 looked like a wiring bug; measured
  RMSNorm invariance (input RMS 0.01, 1.0, 13.4 and 1000.0 all map to the same output RMS) showed the
  consumer never sees the raw scale, and the trunk's own hidden states ranged 2.9-7.7 anyway. Prove
  scale-invariance by varying the input and watching the output hold — never by printing the norm
  weight's own RMS and calling it the transformed value.
- **Validate a new instrumentation hook against known truth before believing anything it reports.** A
  scorer added to the engine was first fed the engine's own final hidden state and had to reproduce the
  already-known argmax and logit; only then was its output on foreign vectors meaningful. Cheap variant
  worth reusing: when a matvec accepts an element offset, one row of a 200k-row unembed costs one
  row-length dot instead of the whole GEMV, so candidate scoring stays interactive.
- **A restricted candidate set biases the answer — measure over the real distribution.** Ranking the
  correct token first among twelve hand-picked continuation ids was reported as 1/1; the same scorer over
  the full 201,024-row vocabulary put that token fourth. Shortlists built from the answer will pass any
  test you write, so the acceptance number must come from the full vocabulary.
- **llama.cpp is a build dependency and a format authority only, and only when fresh.** A fresh upstream
  checkout is allowed strictly to supply `ggml/include/ggml.h` + `ggml-cpu.h` to a C++ oracle's build and to
  settle canonical block layouts (user's rule: "pulling from it is fine if it's fresh to date"). It is never
  consulted for this model's arithmetic and never benchmarked. A STALE copy is worse than none: a pinned old
  clone disagreed with project-maya on a loop gate while looking authoritative, so record the upstream commit
  hash beside any number derived from it and re-clone rather than trusting a tree of unknown age. It still
  cannot load the shipped checkpoint (it wants physical `block_count` and physical-length per-layer arrays
  while the file ships a logical count). The reference hierarchy is: **project-maya** for model semantics,
  **Strata** for product and CI gates, **atomic-engine (atomicchat)** as the streaming/measurement workflow,
  and upstream ggml solely for block *formats*. Record the hierarchy in `docs/ENGINE-STANDARDS.md` so a
  session starts already knowing it.
- **Preserve line endings when editing register markdown on Windows.** Python text-mode
  `read_text`/`write_text` normalises LF to CRLF here, turning a 15-line register edit
  into a whole-file diff. Read/write bytes or strip `\r\n` explicitly; check
  `git show --stat` before committing.
