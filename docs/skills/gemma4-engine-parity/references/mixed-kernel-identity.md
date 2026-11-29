# When a mixed-kernel engine still matches its reference

A matching engine does not have to be arithmetically uniform, and usually is not. Before "fixing" a path that
looks inconsistent, establish which routing is load-bearing.

## 1. Establish the routing map before touching numerics

Many engines route each operator to one of several implementations: a quantised kernel, a dequant-to-float
kernel, a vendor library (cuBLAS/cuDNN), a fused or grouped variant. The choice is per tensor and can differ
between two projections of the same shape in the same layer.

So the identity condition for any change is **not** "use the fast path everywhere". It is:

> Every operator must keep using exactly the engine the unblocked call used.

Consequences that are easy to get wrong:

- A **fallback is part of the contract**. If one operator (a small projection, a sink, an unusual quant type)
  routes to the float path in the reference-matching build, that is not a bug to optimise away. Forcing every
  op onto the primary kernel changes tokens; so does forcing everything onto the fallback. Both are detectable
  only by re-running the token gate.
- **A routed path can be gated on arguments, not just types.** A resident/GPU lane that declines on a non-zero
  element offset means "same tensor, different offset" silently splits one output across two engines.
- **Two entry points for one shape are not interchangeable.** If a row-offset helper exists alongside the main
  entry, assume different arithmetic until proven otherwise by a token gate, not by a float comparison.

## 2. Attribute work by call population, not by phase name

Before quoting a per-call cost, count entries at every implementation of the operation. Instrument the whole
entry with a wrapper (rename the body `*_impl`, time and count in a thin wrapper) so every early return is
covered. A counter placed at one internal branch sees a subset — a single branch saw 24 calls where the entry
as a whole saw 448 — and per-call figures built on that subset are wrong by the ratio.

Useful shape of the output, per forward: total entry seconds, call count, whole-entry cost, the measured subset
(reads, kernel), and the residual. The residual is the honest name for "dispatch and staging", and it is where
these engines usually spend the majority of the time.

## 3. Before blaming floating point, check which engine ran

A token flip after a refactor has two usual causes, and they need different fixes:

1. **Routing changed** — a subset of calls now takes a different implementation. Symptoms: mismatch even when
   the new code calls the same function with identical per-row arguments. Fix: make the new path reproduce the
   routing decision (assert it, do not assume it), rather than making the arithmetic "more uniform".
2. **Summation order changed** — blocking, tile size, thread count or vector width altered the reduction tree
   inside a dot product.

Test 1 first. It is cheaper: most engines expose a per-call trace of which kernel was chosen, and a mismatch
with a single-iteration / single-block configuration (block size equal to the output width, one call) proves the
engine differs rather than the blocking.

## 4. Identity-safe parallelism, ranked

- **Across independent operators** (two projections that share an input, run in separate sections): safe by
  construction, since each call keeps its arguments and engine. But measure it — per-layer parallel-region
  overhead can exceed the gain on small matvecs.
- **Across tokens** (batched prefill): normally safe because the reference batches too. Verify at `n_tok=1` and
  `n_tok>=2` separately; a share measured on a batch does not transfer to decode.
- **Within one output's rows**: not safe as a drop-in. Row ranges can change blocking *and* which engine runs.
  Treat it as a kernel change with its own gate, never as a wiring change.
- **Within a single dot product's K dimension**: only safe if the reduction order is independent of thread
  count AND identical to the pre-change order. Sequential accumulation has no such parallel form, so this is a
  kernel rewrite, not a loop annotation.

## 5. One-time costs are not per-token costs

A resident-weight or lazy-load path often pays a large one-time transfer on its first call. Measured after the
fact it looks like a recurring per-token cost and invites a phantom optimisation. Check before concluding:

- the hit/upload counters should be **identical** for a short run and a long run if the transfer is one-time;
- the arithmetic must fit: a cost larger than the whole per-token budget cannot be recurring. Twelve tokens at
  275 ms each cannot contain twelve 297 ms operations.
- the resident-set totals should account for the large tensor, or its absence proves the path was never taken.
