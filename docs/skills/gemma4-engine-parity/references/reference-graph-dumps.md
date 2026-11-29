# Dumping and pairing the reference's own graph tensors

Use when a port's *end-to-end* output disagrees while every component looks plausible in isolation. The method is to diff the
reference's own intermediate tensors against yours, one stage at a time, and never to argue from magnitudes alone.

## 1. Look for an existing hook before adding one

Model graphs already name many intermediates. Grep the graph builder for the callback/dump macro first:

```
grep -n 'cb(' src/models/<model>.cpp | head -30
```

Typical pre-existing names: `Qcur_raw`, `Qcur`, `Kcur`, `Vcur`, `attn_post_norm`, `ffn_inp`, `ffn_out`, `l_out`, `result_norm`,
plus architecture-specific ones. Dumping an existing name costs one environment variable; adding a hook costs a rebuild. Read the
builder top-to-bottom and write down the full hook list before writing any code.

A corollary that saves a rebuild: the post-attention residual (`ffn_inp`) and the pre-FFN norm (`ffn_norm`) split attention from the
MLP for free.

## 2. Dump every occurrence, indexed, with its shape in a sidecar

A helper that keeps only the **first** occurrence of each tensor name dumps the warmup/reserve graph and silently suppresses every
real one. The symptom is unmistakable once named: every file carries the reserve shape (two tokens where the block is eight) and
the real graphs are invisible.

```cpp
const int occurrence = counts[name]++;              // never: if (counts[name]++ > 0) return;
snprintf(path, "%s/%s-%d.bin", dir, name, occurrence);
```

Write a `name-<occ>.txt` sidecar with `ne[0..3]` and `nbytes`, and derive row counts from `ne` rather than from file size divided
by a guessed width. A width that is not a whole number of rows is the tell that the tensor is not the one you think.

Model builders commonly return early for anything that is not a real workload (a reserve or warmup graph):
`if (n_tokens % n_blocks != 0 || block_drafts > block_size) return get_rows(...)`. So the same name legitimately appears at two
different widths, and the narrow one is not a different code path to fix.

## 3. Pair graphs by content, never by occurrence index

Per-name counters advance independently - one name may be emitted per layer, another only for real workloads, another also in
reserve graphs. `<nameA>-1` and `<nameB>-1` are therefore **not** the same graph instance, and comparing them produces confident
nonsense.

Pair on a reproducible identity instead:

- a graph input you can regenerate bit-exactly (for example the token embedding of a known id) and diff against the candidate dump;
  accept only `mean|diff| == 0`;
- failing that, slot count plus correlation against a tensor already verified in that graph.

Check and print the pairing before drawing any conclusion from the comparison. A comparison performed on an unpaired graph is not
evidence.

## 4. Report three numbers, never one

For every stage: `mean|diff|`, both `rms` values, and `corr`. `rms` matching is **not** agreement - variance can match while the
vector is unrelated - and a mean difference alone hides a scale error. State the strength of the evidence in the same message as
the number.

## 5. Signatures that name the class of bug

- **Equal rms, unrelated content.** A norm-preserving map: a rotation (RoPE), a wrong angle/position, a permutation. Scan the
discrete alternatives and take the measured minimum - position offset, rotary width (full versus partial), half-split versus
interleaved pairing, theta. A 54x improvement from one integer offset is normal for this bug class.
- **Different rms.** Wrong matrix or wrong scale: extraction, orientation, or a missing multiply. Do not hunt for an angle.
- **Error a constant few percent per layer, growing monotonically with depth.** One systematic difference applied once per layer.
  Do **not** rewrite the structure; the structure is right and the constant is wrong.
- **Oracle token at a rank near vocab/2.** The projection matrix is not the model's at all. Suspect extraction provenance, not maths.

## 6. Diagnostic nodes get pruned

A dump callback attached to a `reshape` that feeds a norm may never execute: ggml eliminates the node. Insert an identity operation
before the callback to keep it alive:

```cpp
cur = ggml_scale(ctx0, cur, 1.0f);
cb(cur, "trunk_mix", -1);
```

Two related traps: the string being present in the binary proves only that it compiled; and model code lives in the shared library,
not the launcher executable, so `grep` the `.dll`/`.so`, not the thin `exe`.

## 7. Grade a drafter on drafts, not on generated text

A speculative drafter is a proposal channel with acceptance well below 1. Comparing its drafted tokens against the tokens the
reference *generated* scores a correct drafter near zero and tells you nothing. Either dump the packed draws (the block's own token
ids) and compare those index by index, or use a prompt with near-total acceptance so accepted tokens are the drafts.

When comparing drafts, read the *shape* of the answer: a correct prefix followed by divergence is a propagation/indexing bug; a
suffix that matches one index earlier than expected is an off-by-one in the chain's state or `prev`; uniform mismatch back to the
first slot is an input or weight problem.

## 8. An extracted weight table is a claim until diffed against the file

- Dequantise the same tensor from the GGUF and diff it (unquantised types must give exactly 0.0).
- If the pack uses quant types your reader does not implement, look for another packaging of the same checkpoint that stores that
  tensor in a supported type - `output.weight` in particular is often plain `Q8_0` even in aggressively quantised packs.
- A table whose origin cannot be reproduced is not evidence, however plausible its rms looks.

## 9. Validate the harness, then the finding

Before trusting a dump-and-compare, prove the harness on a known-good input: compare a reference tensor against itself, or against
a value computed independently. Reimplementing a graph operation in numpy and then comparing it to the engine produces
self-inflicted "defects" - compare engine to engine wherever possible, and when a formula must be used, validate that formula
against the reference's own inputs first.

## 10. When the reference's contract is unclear, read the source and the upstream discussion

Signatures, block sizes, layer-id conventions (0- versus 1-based), and sampling flags are answered exactly by the builder and by
upstream PRs. Grep the builder (`build_*_inp_block`, `build_*_markov_head`) and search the upstream PR/docs before guessing - a
layer list documented as 1-based against a 0-based implementation is otherwise indistinguishable from an off-by-one bug.

## 11. One run per comparison

Capture every tensor you intend to compare from a **single** reference invocation. The reference is not required to be
deterministic between runs: speculative sampling, scheduler batching and warmup paths all change which graph runs and what it
computes. Two runs of the same prompt can emit different token sequences and different hidden states.

A pairing check that passes in both runs does **not** make a cross-run comparison valid - you can match the graph input
bit-exactly in each run and still be comparing two different workload instances. The symptom is specific: the first slot matches
and later slots disagree, and re-running the same question produces a different answer.

Corollary: when a stage keeps "disagreeing" after its arithmetic has been checked, verify the tensors were captured in the same
run before re-examining the maths.

## 12. Identify an unknown slice or fed-back value by exact-match search

When you do not know which row, slot or layer a value came from, do not assume - search the candidate table and accept only an
exact match (`mean|diff| == 0`): which vocabulary row matches this `w1_prev` slice across all rows of the embedding table, which
block slot matches this `hidden` slice across all slots, which layer's normed output matches this fed-back hidden.

Two rules make the search trustworthy. First, **validate the search on a case whose answer you already know to be exact** - if it
does not return that answer at 0.0, the orientation or accessor is wrong (an `ne`-order getter and a matmul-ready transposed view
of the same tensor are not interchangeable) and every "nearest match" it reports afterwards is noise. Second, if no candidate
matches, the value comes from a tensor you have not dumped yet - go dump it by name instead of widening the search.

## 13. Constancy is an oracle

When the graph says a tensor is fixed - a context summary computed once outside a loop, a norm gain, a bias row - and its `rms`
changes between steps, the slice boundaries or the source tensor are wrong. Stop computing from slices and dump that tensor by
name, per step. A value that changes although the code says it is constant is one of the cheapest signals available and it
points directly at the stage to instrument.

Related: dumping a **view** returns the parent's data at an offset, so a per-step view must stay consistent with the row it
addresses; if it does not, the parent changed, not the view.

## 14. Two vocabularies in one head

A drafter that borrows the target's LM head is wider than its own tables: the head may produce N rows while the drafter's bias,
embedding and output tables hold N-k. Broadcast-compatible widths let arithmetic proceed silently on mismatched vocabularies.
Slice to the narrower width explicitly and assert it at the boundary rather than relying on broadcasting to "work":

```python
base = base[:, :n_vocab_draft]   # trunk head is wider than the drafter's own tables
```

## 15. A non-greedy picker voids any argmax test

If the token the reference feeds forward as `prev` is not the argmax of its own logits column, its picker samples (top-k plus a
cumulative draw) and no argmax-based parity test can pass. Confirm this before scoring anything: compare the reference's fed-back
token against the argmax of the corresponding column. When they differ, measure parity either on the column tensors themselves or
on the sampler's actual draw.

Prefer the reference's per-step column tensor as ground truth over a bundled "draws" tensor: the draws are commonly permuted for
batch ordering before they are exposed, so their row order is not the slot order.

## 16. Attribute a dump to the graph variant that actually ran

One architecture class can build several graph classes tied to metadata flags (a backbone pick, a single-pass toggle), and the
variant decides where the head wiring lives. A hook you place in the variant you *assume* runs will silently never fire - the DLL
greps positive (it compiled) and the sibling head still dumps (its code ran in the *other* variant) - so "the string is in the
binary" and "the neighbouring dump fired" do not place your hook. Before attributing any tensor, confirm which variant instantiated:

- read the graph factory and the metadata flag it switches on (e.g. `backbone = dsv4_hc_single_pass ? DSV41 : DSV4`, then
  `BACKBONE_DSV4 -> graph_dsv4`);
- dump a discriminator that only one variant emits and check its value (for a DSpark family, the markov joint width 5120 with the
  rnn head's fused state vs 2816 without is a reliable split; a tensor present in only one variant works too).

Attributing hidden/state tensors to the wrong variant is how a "constant, unexplained low rms" that is really the rnn's per-step
draw state gets misread as a block-output defect. When rows of a head input are near-constant rms and equal no tensor the block can
produce, suspect the head is fed the sampler's draw state (token/ids/probs packed rows) at draft steps, not the block norm.
