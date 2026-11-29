# Quantised KV cache: a memory win and the speed trap that follows

Converting a float32 KV cache to a block quantiser shrinks bytes ~3.8x at q8_0 and can be parity-neutral, but the
straightforward implementation is SLOWER, and the reason is loop order rather than arithmetic volume. Read this before
proposing KV quantisation for speed.

## The two-step discipline that makes a storage-format swap safe

A KV format change touches the store path, the load path and the attention loop. Landing it in one edit means a failure
has three possible homes. Split it:

1. **Write the quantiser standalone and verify it in isolation** - round-trip error against the format's own bound, not
   against 'looks right'. `tools/kv_q8_test.c` is the shape: bytes/element, worst error vs the analytic envelope, a
   zero row must round-trip exactly, and a memory table derived from the measured row size.
2. **Refactor the store path with the format still unchanged**, and require the f32 path to stay BIT-IDENTICAL (full
   token oracle). This is what proves the plumbing before the format moves.
3. Only then swap the storage.

When the swap then produced a repeat-token collapse, exactly one line was suspect and the first arithmetic-explained
hypothesis was the answer. Without step 2 the same failure looks like a quantiser bug, a plumbing bug or a cache bug.

## Store through an explicit call, not through the accessor

The KV accessor is typically used as a WRITE pointer - the engine memcpy's post-conv K and V rows through it. A
quantised cache cannot hand out a writable scratch: the data lands in the scratch and is dropped, and every later read
returns whatever the scratch held last. Give the store its own function (`..._store_post_k/_v`) that owns the format,
and leave the accessor read-only. That is also the cleaner shape, and it puts the quantiser where the format lives.

## Pitfall: a unit claim in a struct comment is not documentation

One struct said `off[]` was an element offset; the accessor multiplied it by `dim`, so it was a ROW offset. Code written
from the comment computed `el / dim * row_bytes`, dividing an already-row quantity by `dim` - so every store and read
resolved to row 0 and the model emitted one token forever (`of of of of`). Verify a documented unit against the
arithmetic that consumes it, not against the comment. A collapsed model with a FINITE output and no crash is the
signature: check the row arithmetic before blaming the maths.

## The speed trap: dequantise-on-read multiplies by the head count

Measured on a 1098-position prompt: f32 KV 167.8 s, q8 KV 323.7 s - **1.93x slower**, with identical bytes saved.

The attention loop is normally `for (h in heads) { for (j in keys) { k = accessor(j) ... } }` - head OUTER, key INNER.
Every row is therefore re-dequantised once per head: `visits x keys x heads` dequantisations where `visits x keys`
would do, which is a 24x multiplier at 24 query heads.

A one-entry memo keyed on `(visit, pos)` does NOT fix this and was measured to change nothing (327.8 s vs 323.7 s),
because consecutive calls are different keys - the same row is never requested twice in a row. That is the diagnostic:
if a memo keyed on the natural key never hits, the loop order, not the memo, is the problem.

The fixes that work, in preference order:

1. **Dequantise the visible window once per visit** into a scratch of `n_key x dim` floats, then run the head loop over
the dequantised copy. Keeps the accumulation order identical, so parity is preserved by construction. Cost: one buffer
   (1024 keys x 1024 dims x 4 B = 4 MB for a sliding window).
2. Transpose the loops to key-outer/head-inner, which needs no scratch but changes the per-head summation order - verify
   parity before believing it.

Option 1 is the one to take: it preserves bit-parity by construction. Note the work is dominated by the SLIDING visits
(64 visits x 1024 keys = 88 % of the dequantisation calls at 1k context), so a hybrid - q8 for the full-attention visits
that grow with context, f32 for the small constant-size sliding ones - captures the memory win where it matters and
leaves the hot path untouched.

## Tier 2: a data-oblivious scalar quantiser (TurboQuant)

The algorithm, its bounds and the C11 layout live in the `manifold-math` skill (`references/turboquant-retrieval.md`) -
read that first. What matters here is the engine-side wiring, which differs from a block quantiser in four ways:

1. **Store a per-row norm.** The construction's Beta coordinate law describes UNIT vectors, so encode `row/||row||` and
   keep `||row||` (4 B) beside the code; decode multiplies it back. KV rows are far from unit norm - 24.87 measured for
   a 1024-wide row - and the norm is also where the dynamic range lives.
2. **The rotation must mix globally** (random signs + fast Walsh-Hadamard, one seed). A block-diagonal rotation measures
   identical on random unit vectors and is 15x worse on real rows; see the manifold-math reference for the measurement.
3. **The Lloyd-Max grid lives in `u = t*sqrt(d)` with `hi ~ 6`.** A grid over `[-1,1]`, or stretched to `sqrt(d)`, leaves
   empty bins at high bit-widths so b=8 decodes worse than b=6.
4. **Decode must never early-return.** Allocate its scratch once in the context; a stack buffer with `if (d > 256)
   return;` silently writes nothing for a 1024-wide row and the caller reads uninitialised memory.

Measured in-engine at a 1024-position cache, same 12-token oracle:

```
tier            KV memory   vs f32   result
f32 (baseline)  576.0 MB    1.0x     correct, 12/12 tokens identical to oracle
b=6  tier       108.6 MB    5.3x     correct, 10/12 tokens identical
b=7  tier       126.6 MB    4.5x     correct
b=4  tier        72.6 MB    7.9x     WRONG answer (different city named)
```

**The b=4 figure is not shippable and must not be quoted as the tier's saving.** Its row error is 1.6 % (0.31-0.39
absolute on a norm-24.87 row), which is enough to change greedy output; b=6 is ~0.5 % and holds. So the tier ships at 6
bits and above with 5.3x, and lower widths clamp to 6 with a one-shot warning rather than answering confidently wrong.
The general lesson: the floor is a property of the model's tolerance, not of the quantiser's distortion bound, and only
an end-to-end run locates it.

Instrument the swap with an **f32 shadow** behind an env gate: mirror every stored row and compare the decoded value
against the mirror on each read. A slot mismatch shows as a large error on the wrong row, a decode defect shows as
error at the predicted bound, and a bug outside the path shows as none. That instrument is what disproved a suspected
memory-safety defect - the shadow error matched the standalone quantiser's predicted error scaled by the row norm, so
the reads were correct all along.

## Memory arithmetic (verify with the engine, not on paper)

Print the allocation from the engine itself rather than computing a table by hand. Per-visit KV is
`(n_full x ctx + n_sliding x window) x dim x 2 tensors x bytes_per_element`:

```
ctx      f32 KV     q8 KV
 65536   4,608 MB   1,228 MB
131072   8,704 MB   2,312 MB
262144  16,896 MB   4,490 MB
524288  33,792 MB   8,980 MB
```

With a 7.9 GB model on a 16 GB box: f32 tops out near 64k, q8 reaches ~256k, and 512k needs q4 (~4.6 GB) because q8
at 512k is 9.0 GB and the model leaves only 8.1 GB. State that as a fit/no-fit verdict per context, not a ratio.

## Parity gate for quantised KV

Quantised KV cannot be bit-identical to f32 KV, so the f32 oracle is the WRONG reference. Gate against the reference
engine started with matching KV quantisation (`-ctk q8_0 -ctv q8_0` on llama.cpp), the same rule that applies to any
backend difference. Measured in practice: q8_0 KV reproduced the f32 token stream exactly on two oracle prompts at
short context, which is a quality result to report alongside the bytes, not a substitute for the matching-reference gate
at long context.
