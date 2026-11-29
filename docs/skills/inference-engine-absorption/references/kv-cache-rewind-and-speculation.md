# KV cache rewind and speculative verification

Depth for the two rules in SKILL.md: "a rollback must restore every per-position structure"
and "attribute time with a measured per-call operation count". Applies to any position-addressed
KV cache — looped transformers, sliding-window layers, and anything that wants speculative
decoding.

## What a modulo ring cannot express

A sliding-window visit usually stores at `slot = pos % cap`. That mapping has no way to say
"this row is invalid": the only way to make room is to overwrite `pos % window`, which is
exactly the row that is still live for the pass in progress. Consequences that matter:

- speculative verification cannot be rolled back — rejected drafts stay readable;
- a rejected draft permanently advances any monotonic high-water counter;
- after enough rejects, live rows silently drop out of the window.

## Tag scheme that works (and costs nothing when unused)

One int per row, per stream:

    pos + 1   this row holds that position
    -1        deliberately invalidated
     0        never written -> behave exactly as before

- stores set `tag = pos + 1`;
- the accessor returns NULL when `tag == -1 || (tag && tag != pos + 1)`;
- `rewind(from_pos)` clears `== pos+1` tags in `[from_pos, n_stored)`, sets them to `-1`, and
  pulls `n_stored` back to `from_pos`.

Because *every* live row's tag equals the position it holds, the accessor never fires on the
existing path: adding the tags is gate-clean by construction, which is what makes the change
safe to land before any speculative code exists.

Two valid invalidation strategies, pick by range size:

| strategy | cost per reject | when |
| --- | --- | --- |
| bounded range clear (tags) | O(visits x K), K <= 8 | small drafts, keeps other rows valid |
| global epoch bump (`slot_pos = epoch<<32 \| pos`) | O(1) | whole-cache discard, simpler bookkeeping |

A foreign engine using the epoch form is not evidence the epoch is required; a bounded clear is
cheaper when only a handful of positions need to die.

## What else must be restored

Invalidating K/V rows is not a rollback. Every structure that advances per position has to be
restored, or the next pass reads state written by rejected drafts:

- **the causal conv histories** — typically 3 rows per visit, advanced by `memmove` inside the
  store. Small (`3 x dim` per visit) so a pre-verification snapshot plus restore on reject is
  cheap. Skipping this reproduces exactly the same symptom as an untouched ring.
- **decoded-mirror visit tags** — a per-position mirror keyed by visit id also needs its tags
  dropped for the rewound range.
- **any high-water counter used for eviction**, not just for length.

The diagnostic signature of a missed structure: output identical for a handful of tokens, then
diverging. Five-then-wrong is the pattern of state that accumulates, not of an arithmetic bug.

## Per-position logits: the API speculative verification needs

A forward that returns logits for the last position only cannot verify K drafts — reading K
vectors is required. Add it additively rather than by refactoring the head:

1. a file-scope pointer plus setter (`set_logits_all(buf)`), NULL for every existing caller;
2. wrap the head block in one loop whose NULL case runs ONCE with `pos = n_tok-1` and the
   original output pointer — the same instructions as before, so the existing oracle is a valid
   gate on the wrapping alone;
3. only then allocate and loop over positions.

Prefer the loop wrapper over extracting the head into a helper: the block typically touches
function locals and timers, so extraction becomes a per-line judgement call, while the wrapper
is three inserted lines and a handful of identifier renames.

## Speculative economics on a small-VRAM box

Verification costs one forward over K+1 tokens plus K extra head passes; it saves K forwards.
On a 48-layer 26B-MoE with a 201k vocabulary the head is ~463 MMAC (~13.6 ms at the engine's
best CPU rate) against a ~172 ms forward, so the extra heads are ~8 % of what they save:

    K=3  save 516 ms  pay  41 ms
    K=4  save 688 ms  pay  54 ms
    K=8  save 1376 ms pay 109 ms

Even at 50 % acceptance K=4 still nets ~290 ms. This is the opposite of the usual speculative
economics (which assumes an expensive head) and holds whenever the head is cheap relative to a
deep stack — measure the ratio before dismissing speculation as needing high acceptance.

Parity is preserved by construction: the drafter only PROPOSES, and a proposal is accepted only
when the target's own greedy argmax agrees. Every emitted token is one the plain loop would have
emitted from the same logits, so the ordinary oracle remains the gate.

## Measuring acceptance honestly

Suffix/prompt-lookup acceptance measured on a degenerate output (a repetition loop) reports
100 % and means nothing. Measure on real prose, or state the caveat next to the number: the
mechanism's availability is what such a run establishes, not its hit rate.
