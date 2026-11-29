# Differential probing: making a parity test that can actually fail

A probe that cannot fail is worse than no probe: it converts a bug into a false conclusion that then gets committed to a
roadmap. These rules came from a session where three successive hypotheses were destroyed by measurement for exactly the
reasons below.

## 1. Probe the failing configuration, not a convenient one

The failure mode is choosing the cheapest input that exercises the code path, not the input on which the path breaks.

- A batched-vs-sequential comparison at `pos0 = 0` (fresh cache) proved bit-equality; the same comparison after a prefill, at
  `pos0 > 0`, differed on **every** logit by up to 3.0. The `pos0 == 0` case takes a different branch entirely.
- Rule: build the probe input from the real caller's state - populated cache, realistic prefix length, the actual visit count -
  then vary one thing.
- Corollary: "it matches at position 0" is a statement about the prefill branch only.

## 2. Keep a control that isolates the harness from the feature

When adding an optional feature to a loop, add a mode where the feature is a no-op and the loop still runs.

- A draft-length-0 run (loop skeleton, no drafting, no verification) matched the reference exactly, which proved the loop was
  correct and moved the fault into verification. Without that control, the loop bug and the feature bug were
  indistinguishable for hours.
- Rule: before blaming the new code, show the same harness with the new code disabled reproduces the reference.

## 3. Bisect on intermediate state, and name the first differing unit

Comparing outputs only tells you *that* it diverges. Dump the intermediate state and find the first unit that differs.

    for each visit/layer: copy the stored K row at the probe position; compare batched vs sequential
    -> visit 0 identical, 47 of 72 differ, first differing visit = 1

The first differing index names the subsystem. Here it pointed at the very first layer boundary - a residual conv - not at the
projections or the cache, which is where intuition had been pointing.

## 4. Reject degenerate comparisons mechanically

An equality test between two empty strings passes. So does one between two zero vectors.

- Require a non-empty reference and print its length before comparing (`[ -n "$A" ]`, `echo ${#A}`).
- Give the gate three exit codes: `0` identical, `1` mismatch, `2` harness problem (missing binary, empty output, wrong token
  count). A build failure then cannot masquerade as a pass.
- Encode the expected token count in the gate. If the reference line holds N ids plus a label, assert that word count, so a
  truncated run fails loudly.
- A shipped gate script that refuses to pass on a zero reference catches label errors too: the first run reported "expected 13
  words, got 16" and exposed that the documented "12-token oracle" was really 15 tokens.

## 5. Never infer a binary layout from a byte count

`599040 bytes` for a `[2304, 256]` tensor is consistent with **both** `2304 x 260` (interleaved 4-byte header per row) and
`2304*4 + 2304*256` (a separate scale plane). Two different formats, one number. The first reading produced three rows of
plausible weights and a committed conclusion that was wrong.

- Read the decoder from the source that parses it (`dequant_*`, `unpack_*`, the layout comment next to the reader) before
  writing any extractor.
- Validate a candidate layout statistically, not anecdotally: per-row stdev uniform across the matrix, scale values bounded and
  positive, saturation fraction consistent. Three sane rows is a sample of three.
- Same rule for containers: a section table entry that parses plausibly at several offsets is not evidence; the reader's own
  `memcpy` offsets are.

## 6. A field that serves two roles will break your rollback

When invalidating state, enumerate every reader of the counter you are restoring.

- `n_stored` was both a readability bound and the **eviction frontier** for a sliding window. A speculative pass advanced it,
  and invalidating rows did not undo the eviction it had triggered - so the answer stayed wrong while the fix looked complete.
- Rule: `grep` every read of the counter/flag before concluding a rollback is sufficient, and check whether each read is a
  length, a capacity, or an eviction decision.
- Related: per-position state hides outside the main cache. Here a 4-tap causal conv kept 3 rows per visit in a *second* cache
  instance, advanced by `memmove`; invalidating KV rows did nothing to it. Snapshot/restore must cover every cache that carries
  history.

## 7. Env switches: parse the value, do not presence-test

`getenv("FLAG")` returns non-NULL for `"0"`, so `FLAG=0` enables the feature. Use
`getenv("FLAG") && atoi(getenv("FLAG")) != 0`. This silently invalidated a measured baseline: the "plain path" run was
actually running the new path.

- Prefer a value-bearing variable (`IN2_HIST=1`) over a path (`IN2_HIST=/tmp/x`): a path silently produced zero rows because
  the code only required presence and wrote nothing.
- When a diagnostic prints to stderr, capture with `2>&1 >/dev/null` (order matters) and `grep` the marker prefix.

## 8. Trust the tensor table over the metadata

`block_count = 48` described **visits**, while the tensor names covered blocks 0..23. Two independent distributions of the same
model (a GGUF and a foreign pack) both listed 24 physical layers.

- Before doing arithmetic on layer counts, `grep -oE "blk\.[0-9]+\." | sort -u | wc -l` on the tensor table and compare to the
  metadata field. They are different quantities.
- Where a model loops (`num_loops`, core layer range), state explicitly whether a count is physical layers or visits, and label
  every derived MAC/bandwidth number with which one it used.
- The convention is not one scalar alone: per-layer arrays follow it too. A visit-indexed file carried `attention.head_count`
  with 48 entries against 24 physical layers, so a loader trusting `block_count` reported a wrong array length and refused the
  model outright. Enumerate every per-layer key (heads, eps, rope, sliding window) before assuming a single-value patch converts
  a file.
- Do not convert visit-indexed to physical by truncation. Under a schedule of 6 plain layers, a 12-layer core run three times,
  then 6 tail layers, the first 24 visit entries cover the head and core and **omit the tail layers entirely**; the physical
  selection is `[0..17] + [42..47]`. Truncating silently maps a whole block of layers onto the wrong weights and yields a model
  that loads and runs while being miswired. A real conversion is a header rewrite with a data shift, re-verified against the
  byte budget.

## 9. Editing discipline for generated/patched C

Most wasted cycles in parity work come from the edit, not the C.

- Compute **no** line indices in advance: insert bottom-up, re-finding each anchor immediately before its insert, or earlier
  inserts shift later ones and the declaration lands in a different scope from its use.
- Anchor multi-function files by signature-string then offset, not by "the Nth occurrence of this line".
- `git ls-files <dest>` before copying a file in from a sibling repo: two projects in a family can both have `wubu_hive.c`
  with different APIs, and the one in the tree is the one that must win.
- `git add` explicit paths when the tree may hold in-flight work you have not committed yet.
- After any revert, rebuild and re-run the gate before trusting the tree again.

## 10. A check whose value cannot vary is not a check

Three separate "verifications" in one session were definitions restated as measurements:

- A `rms_pre` column computed from `out / norm` where `out = v / rms(v) * norm` - algebraically `v / rms(v)`, whose RMS is
  **exactly 1.0000 for every row**. It printed 1.0000 four times and looked like a passing check.
- A line labelled "after rmsnorm(dspark.norm) = 3.0923" that printed `rms(norm_w)` instead of the transformed vector.

Rule: before treating a printed number as evidence, ask **what input change would move it**. If the answer is "none", it is a
restatement - delete it or replace it with a test that varies the input. The working form: feed the identity rms 0.01 and 1000
and show the output scale holds (measured 3.067 / 3.082 - that is a real check).

Same trap in assertions: `assert out.count(TOKEN) == 2` failed three times because the token also appeared in the inserted
comment. Count a marker that exists only in code, or assert `out != src` plus a behaviour check.

## 11. A ranking among hand-picked candidates is not a measurement

Scoring the drafter against the 12 known oracle continuation ids put the truth first: 1/1, and it was reported as progress.
The same vector scored over the full 201,024-row vocabulary put the truth **4th**. The candidate set had been chosen with
knowledge of the answer, so the test could only confirm wiring, never accuracy.

- A subset test is admissible only when the subset is fixed before the answer is known - a real top-k from the system under
  test, or the full space.
- When only a subset is affordable, say which bias the subset carries, in the same sentence as the result.
- Prefer the full-space check even when it is 20x the compute: one 463 MMAC scan settled a question that a curated subset had
  answered wrongly.

## 12. Structural elimination beats hypothesis ranking

Enumerate the structural choices and let the shapes veto them, instead of guessing which one is wrong.

- Ran all 16 combinations of (q, k, v, o) transposition: **15 failed a dimension check outright**, one composed. That
  converts "maybe my orientation is wrong" into a proof that no such bug exists - cheap, exhaustive, and it retires a
  hypothesis permanently.
- An activation statistic moving the wrong way is not evidence of a bug when a scale-invariant op sits downstream. Residual
  RMS climbed 3.9 -> 7.1 -> 13.4 per layer and was called a red flag; RMSNorm at the output makes the head blind to that
  climb, and the same four trunk taps measured 7.75 / 3.76 / 4.12 / 2.89. Measure the invariance before reporting the symptom.
- After a real fix, report the **change in failure mode**, not just the count: degenerate repetition (`x,x,x,x,y,y,y`) became
  seven distinct wrong tokens, which is what proved the init fix landed even though acceptance stayed 0/7.

## 13. Name the parity target before porting, and prove it is the same artifact

Two implementations of one feature are not interchangeable, and a faithful port of the wrong one measures as pure failure. Read
this section before the first line of port code, because it decides what every later number means.

1. **Compare skeletons, not counts.** Parse both tensor tables and normalise indices (`blk.N.attn_k.weight`), then compare the
   name/shape/dtype set. A metadata-only parser works on multi-GB files and cannot hit the array-field blowups that kill
   hand-rolled struct walks: a 734-tensor table parsed fine where a 40 MB `grep` had only turned up vocabulary strings.
2. **A name or shape difference is a possible architecture difference, not packaging.** One pack used `dflare_norm` with a
   `[4,4]` fuse matrix and a single `markov_w1 [vocab, rank]`; the other used per-layer `ctx_mix [4]`, `ctx_norm`,
   `markov_ctx_mix/norm`, and a second `markov_w2 [rank, vocab]` projection straight to the vocabulary. Same feature name,
   different design - no amount of correct arithmetic for one matches the other. Two rank-256 projections to vocab and a
   2304-wide correction dotted against a shared unembed are different mechanisms, not different packing.
3. **Check the mechanism, not the comment.** A hand-written per-layer cache plus a 7-step GRU loop in one engine, versus a
   drafter loaded as a second GGUF model and decoded in a single graph pass in another, are different implementations even when
   both call themselves "block-8 recurrent markov".
4. **Write the target into the roadmap before porting.** Otherwise later measurements answer "does my code match its own
   source" instead of "does my engine match the reference", and zero-acceptance runs get debugged as arithmetic bugs for a
   whole session.

When a port turns out to be of the wrong implementation, say so plainly and keep the work: divergences fixed against a readable
reference remain correct for that reference, and the structural knowledge transfers.

## 14. Prove the harness consumed the input you think it did

A flag that silently fails to take effect produces a smaller, valid-looking run that answers a different question.

- A text-prompt mode gated on `argc >= 4` fell through to numeric-prompt parsing when invoked with one argument too few, so
  `"--text"` was parsed as token 0 and a 1300-byte prompt became a **single-token** prefill. The dumps were well-formed, the
  sizes were plausible, and the whole experiment measured a different configuration.
- Rule: after any harness run, assert a property of the INPUT that the intended mode must produce - prompt token count above
  one for a long prompt, a printed input size line, a byte count that matches the file. `TEXT_FILE 1302 bytes cap 1310` in the
  log is the tell; its absence is the bug.
- The same check applies to depth/branch switches: assert the counter (visits, steps, layers dumped) equals the intended value
  before reading any measurement that depends on it.

## 15. An acceptance count is a statistic - check which tokens produced it

`MATCH 1/7` reads as partial progress. Most often it is the most predictable token in the language.

- **Print the index and the token of every match.** A lone hit at the position whose oracle token is a space, a comma or a
  newline is exactly what a broken drafter produces by accident, because those are the highest-prior continuations. Acceptance
  is informative only when the matched tokens are *content* tokens. Before reporting a partial score, name the matched ids and
  say whether they are content or separator.
- **A degenerate oracle makes acceptance meaningless.** A prompt built by repeating one sentence made the model loop on the same
  two ids; against an oracle of `a,b,a,b,a,b,a` a drafter emitting `a,b` scores 7/7 while knowing nothing. Assert before
  measuring: `len(set(oracle))` close to its length, and no short cycle. Build validation prompts from distinct sentences, not
  repetitions of one.
- **Choose a configuration on one oracle, confirm on another.** Scanning all 24 orderings of a 4-tap set gave 8 orderings at
  1/7 and 16 at 0/7 - no ordering separated, which *is* the answer: order is not the missing piece. A parameter that matters
  produces a spread; one that does not produces ties at the floor. Anything that does separate must be confirmed on a second
  prompt whose tokens the selection never saw.
- **Eliminate a hypothesis with one cheap structural measurement, then state which.** "Norms are multiplicative, not Gemma
  `1+w`" is settled by printing mean and RMS of every norm tensor: centred on 1 is multiplicative, centred on 0 is `1+w`.
  Discriminators of this kind retire a hypothesis permanently; ranking guesses does not.
- **When a stated expectation disagrees with a produced size, redo the arithmetic before declaring a bug.** A written
  "expected 1853637376" against a produced 1852637184 was my own slip - `201024 * 2304 * 4` is the produced figure. A wrong
  expectation is a bug in the check; treating it as a bug in the code burns a cycle and teaches the next reader to distrust
  output that was correct.

## 16. Compare inside ONE serve, and prove the graph before believing any number

Once the reference DRAWS tokens by sampling (any speculative drafter does), its hidden state and generated sequence change from
run to run for the same prompt. A per-slot tensor compared across two separate serves then disagrees for reasons that have nothing
to do with your arithmetic - it is the reference's own nondeterminism. A cleaner block that measured 0.05 per slot in-serve looked
like a 1.0 failure cross-serve, and "the block is wrong" was a phantom.

- **Capture every hook you want to compare in a single serve**, and before comparing anything, prove which graph occurrence you
  hold by matching its anchor slot to a known embedding **bit-exact** (`slot_0 == E[token], mean|diff| == 0.00000000`). Only then
  is slot 1..7 meaningful.
- **Do not compare tensors across separate serves** when the reference samples; a same-prompt sequence that differs between runs
  (and drives the drafter's hidden rows) invalidates the pairing even when the first slot matches. Re-run with all hooks together.

## 17. Reconstruct the reference's repeated state; never trust a dump's row order

An engine that packs per-step state stores it in a tensor that is **block-major-restore permuted** before export, so reading it
row-by-row and calling the result "the reference's chain in slot order" is wrong - it silently misorders the chain you then debug
(a "1 wrong link at step 2" that was really two different reference orders). Rule: if the tensor is documented or observed to be
permuted, do not build the chain from its rows.

- **Reconstruct the true per-step sequence by brute-force exact-match** against a larger weight matrix: for the step that caches
  `w1[prev]`, search all `markov_w1` rows for the one that equals the dumped slice `mean|diff| == 0.000000`. A 200k-way scan is
  seconds and returns the reference's real `prev` per step, unambiguously.
- **Search with the accessor that reproduces a known-exact match.** Two helpers for the same weight can return opposite
  orientations (`get` vs `w`, `(vocab, rank)` vs `(rank, vocab)`); the wrong one reports a plausible fake "closest id" where the
  truth is something else entirely. Pin the accessor on a slice you already know matches exactly before trusting its search.
- **Check sampled vs argmax before claiming token parity.** If a step's column argmax differs from the token that step feeds
  forward as the next `prev`, the reference samples (top-k / inv_temp / cumsum) and is not greedy. Under sampling, "argmax
  matches N/7" and "N/7 of my generated tokens appear in its list" are both non-results; parity means reproducing the sampler and
  then comparing draws, and the reference's own list is run-to-run unstable, so position is undefined.

## 18. A fixed-weight rmsnorm has constant row RMS - vary-per-row is a different tensor

With one weight vector, `rmsnorm(x, w)` of every row has the same RMS (the RMS of `w`), because the row is unitised first. If a
dumped "normed block" has rows whose RMS differ (2.16 vs 3.70), it is not a fixed-weight RMSNorm of what you think, or it carries
per-row gating - do not compare your normed rows against it, and keep looking for the real tensor. The symmetric trap is a check
whose value *cannot* vary (a column that is algebraically always 1.0000): treat a constant as a restatement, not evidence.

## 19. An exported env var silently selects the path every later arm exercises

Pairwise/ABBA ordering removes drift *within* an experiment. It does not protect you from a variable that was exported
before the experiment began - and a stale export can invert a published result.

- A GPU lane flag had been exported early in a session and never cleared. Every later "cold vs warm page-cache" pair was
  really "lane off vs lane on": the +25% attributed to a warm cache was the flag, and the whole baseline was understated by
  25%. Re-measuring with `env -u <flag>` gave a different number for the default.
- Rule: the arm command carries its own environment (`env -u FLAG_A -u FLAG_B ./binary`), and the run prints the
  path-selecting variables it saw next to the measurement, in the same output. Then a stale export cannot be invisible.
- Audit before a sweep: `env | grep -E '^(APP|FEATURE)_' | sort` and decide, per line, whether it selects a code path.

## 20. A ratio inherits the error of its least-measured factor; a full table is a lower bound

Two denominators were invented rather than measured in one session, and both produced headline claims that had to be
retracted.

- `336 calls per token / 112 per forward = 3 forwards per token` was reported as a 3x control-flow win. The 112 came from
  dividing another count by an assumed forward count. The loop called one forward per step. Every ratio built on that divisor
  was wrong, and the "3x opportunity" did not exist.
- A per-name census table capped at 96 entries printed exactly "96 sites". Two conclusions were published on it - a tensor
  "absent from every entry point" and a 24.4% share - and both were artefacts of the cap; the truncated total was 0.80 s of a
  real 6.24 s, and the "absent" tensor was present at 6.0%.
- Rule: for every quoted ratio, name each factor and whether it was measured. For every bounded table, print `N/cap` and emit
  a warning when the table fills; if a report shows exactly its capacity, treat the summary as a lower bound.

## 21. Print the data, not just the verdict

Shell comparisons fabricate failures more easily than they fabricate passes, and an identity check is the worst place for
one.

- A prefix test reported NO twice on tokens that were in fact an exact prefix: first because the id line includes the prompt
  tokens (off by three), then because a `sed` failed to strip the `IDS:` label so the strings could never be equal.
- Rule: when a comparison fails, print both operands and their lengths before recording the failure - `printf '%s\n%s\n' "$a"
  "$b"`, `${#a} ${#b}`. Prove the comparator works on a case you know is equal before trusting a NO.
- The same discipline applies to acceptance counts and error tables: print min/median/max, not a mean alone. A 1273x
  spread between min and max turned a healthy kernel (147 us) into a reported 6187 us mean and two wrong mechanisms.

## 22. Count the dispatch tag; never infer the path from call sites you have read

One mathematical operation was implemented five-plus times in one engine (`_nt`, `_mt`, plain, GPU batch, GPU batch
resolution, materialising dequant), each selected by a flag. Reasoning from "the head must go through this function" produced
three wrong explanations in a row, each killed only by reading the actual dispatch or tagging it.

- Rule: before optimising any kernel, add `long long path[8]` and increment one slot immediately before each candidate call
  site, print the non-zero slots at exit, and run at two or three problem sizes. Ten lines, one build, and the question "which
  implementation executes" stops being a hypothesis.
- The scaling behaviour of the counter is the second half of the answer: a slot that is constant across sizes is
  prefill/one-off, a slot that scales with tokens is the hot path.
- Corollary: "dead code" is a measurement, not a reading. Every batched and GPU MoE path here looked live in the source and
  none of them executed on the shipped configuration - which is why three earlier optimisation attempts measured as no-ops.

## 23. Compute the payoff ceiling from measured numbers before building the change

The mechanism can be real and the payoff still be single-digit percent. Do the arithmetic first.

- Sharing an expert slab across a batch sounds like "one stream instead of N". With `TOPK=8` of `NE=128`, the expected
  distinct-expert count is `NE*(1-(1-TOPK/NE)^n)`, giving 3.1% saved at n=2, 9.0% at n=4 and 19% at n=8. A 200-line
  restructuring of identity-critical code for 3-9% is a bad trade, and the "8x" framing was an artefact of assuming perfect
  overlap.
- Measure the ceiling with the cheapest existing path that already does the thing: a prefill forward already batches, so
  its per-position cost bounds what batched decode could ever reach (measured 167 ms/position against 275 ms/token, i.e. a
  1.65x ceiling - not the 3x the mechanism suggested).
- If a positive result depends on a batch size the engine cannot reach without paying more than it saves, say so instead of
  building it.

## 24. A harness is not evidence until it reproduces a known-good value

An independent reference test is the only thing that can catch deterministic drift (both your paths agreeing with each other
and both wrong). Building one is worth it - but its output means nothing until it can produce a number you already trust.

- A fresh kernel-vs-spec test returned `0.000000` against a reference of `-5.224327`. That is a *did-not-compute* signature,
  not a wrong-answer signature, and it was harness misuse: the row-range entry point was fine but the arguments/index
  convention were not, and the single-row variant reported `supported=0` on that CPU.
- Diagnostics that convert this from guesswork to elimination, in order: print `supported(type)`, the per-path support
  query, and `sizeof(block)` against the format authority's stride; then confirm which early-return can zero the output
  (`if (!cpu_ok()) { zero_out(); return; }`) and prove the gate actually passed rather than assuming it failed.
- Rule: while a harness is unverified, record it as an unfinished test, never as a verdict on the kernel. State the
  eliminated hypotheses and the single remaining one; a zeros result is a harness problem until proven otherwise.


