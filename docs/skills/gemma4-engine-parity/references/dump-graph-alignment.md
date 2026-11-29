# Compare tensors only inside the same graph, aligned by a known-exact anchor

Reference dump hooks write `name-<i>-<occ>.bin`, but the occurrence index `<occ>` is a **per-name
counter that drifts**: it advances by the number of times THAT tensor name fires in each graph
invocation, which is different for different names. `tensorA-<i>-7` and `tensorB-<i>-7` can therefore
come from different graphs, and `tensorA-<i>-0` across different `i` may not be one graph either.
This produces plausible-but-fake disagreements that look like real bugs: a whole sub-architecture was
"proven" to differ from the block output (rows of near-constant rms vs the block's varying rows)
until the comparison was re-done inside one serve and it was a misaligned occurrence index all along.

Rules that stop the re-derivation:

- **Dump every tensor you intend to compare in ONE serve** from one request. Then anchor the graph
  identity by matching a slice you can compute exactly (e.g. input-embedding slot 0 vs the committed
  token's embedding, or a normed block row already matched at 0.0000). Only compare rows inside the
  anchored occurrence. Any per-slot or per-step pairing that crosses separate serves, or crosses
  tensor names at their own occurrence index, is unpaired — treat the agreement as a result and the
  disagreement as *first* an index problem, not arithmetic.
- **Prefer the occurrence-0 files of the anchored graph.** Independent later graphs (longer context)
  legitimately have different hidden rows; reuse them only with their own anchor.
- **A graph-input tensor may never appear in the dumps.** ggml `ggml_set_input` tensors (and any
  tensor whose pointer is reused/deduped against an already-dumped name) are dropped by the dump
  callback, so zero files for a hook is NOT evidence the code path did not run. When you need values
  that only live in such a tensor, or need per-step alignment across names, add ONE fused hook that
  dumps the values together in the same callback line (e.g. `prev` ids + pre-matmul input + post
  output, all `cb(...,(int)i)`): the fused index is self-consistent by construction.
- **A print before a branch proves nothing; a `cb`/dump that never fires proves nothing about
  ordering.** Put the hook inside the taken branch.

## Greedy speculative decoding cannot change the emitted token sequence

On pure greedy decode a drafter only PROPOSES; a draft is accepted only where the target model's own
argmax equals it, and the first disagreement is corrected to the target's argmax, so the emitted tokens
are exactly the plain greedy continuation independent of the drafter. Consequences:

- Token-for-token identity on greedy is settled by verifying the TRUNK forward is identical (a gate
  against a golden oracle derived from upstream) — the drafter is a pure speed/VRAM lever and its
  porting must not block the identity claim.
- You cannot claim any speedup without a number: record the non-speculative baseline (e.g. tok/s) and
  only claim ``faster`` if a post-drafter measurement beats it, with a same-backend comparison to the
  reference (a CPU engine vs a CUDA reference is not a valid cross-backend claim unless stated).
- Before building a drafter, verify that its batched `n_tok>1` verify is bit-identical to sequential
  stepping (probe with the engine's own state save/restore so both run from the same cache, including
  a warmed, populated cache). If it is bit-identical, speculation is safe; the limit that matters is
  the drafter's accept rate, which you see in the accept line, not in a stale ``diverges`` comment.

## numpy->standalone-C port verification

When porting a numerically-verified reference to dependency-free C: write pure kernel functions
(no model-arena deps), compile standalone with the same include/flag set, and unit-test each function
against the reference dumps with a correlation/mean-|diff| threshold. Verify the projection matrix
accessor orientation against a known-exact case first (a transposed read gives a plausible corr ~0.1
where the row-major read gives 1.00000); if a function ``compiles but fails high``, re-check the
accessor/layout before any arithmetic. Feed a fixed known-good reference dump set (bin files written
from the owner, not regenerated at test time) so the C test is deterministic. Never hardcode a
specific run's counts into a static fprintf as if it were dynamic output — print the real measured
variables or nothing.
