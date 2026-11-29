# Reference drafter parity by instrumented tensor dump

When matching your reimplementation against an upstream ggml/llama.cpp drafter (spec/MLP/MoE
backend), diff real per-step tensors instead of reasoning about the source. The loop:

## Instrument
- Patch the reference source: add `g.cb(tensor, "name", (int) i)` inside the head/loop you are
  studying, right before and after the op you isolate (e.g. `dspark_joint_in` before the matmul,
  `dspark_joint` after). Inside a graph-constructor context the callback is `cb(...)` (bare); the
  standalone head function receives `llm_graph_context & g` and calls `g.cb(...)`.
- Dump anchor tensors too: the committed-token ids at each step (`prev`) and the graph input whose
  slot 0 is a known embedding, so you can identify WHICH graph instance a dump came from.

## Rebuild (MSVC)
- Kill every resident `build-msvc/bin/llama*` process first or the old binary keeps running and the
  build fails to overwrite / the stale image runs.
- Build to a log, then confirm the hook is actually IN the binary:
  `grep -ac dspark_prev build-msvc/bin/llama.dll` must return >= 1. A missing symbol means the cb was
  in dead code (wrong graph class) or didn't compile.
- Record `llama.dll` mtime so you know you aren't serving a stale build.

## Serve + capture
- Serve with the callback names in the dump match:
  `LLAMA_DUMP_DIR=<dir> LLAMA_DUMP_MATCH="name1;name2;anchor" llama.exe serve ... --port <fresh>`,
  curl `/health`, then POST one completion. Files land as `<name>-<i>-<N>.bin` (step x dump counter).
- Confirm a hook fired at all by listing the dump dir; `name` missing while others present means that
  code path did not run (e.g. a `has_conf` branch that only builds when rnn_state is set).
- Read `.bin` as `<f4` and reshape row-per-token; `prev` dumps are `<i4` token ids.

## Align THEN compare (the rule that saves the session)
- **The dump occurrence counter `N` is per-tensor-NAME and diverges across names** (and even across
  steps of one graph). `foo-1-1` and `bar-1-1` are NOT the same graph instance. The consequence is
  hallucinated "the reference's X is a constant / matches nothing" reported as arithmetic bugs that
  are pure alignment artifacts.
- Align dumps by a bit-verifiable per-graph anchor, never by matching occurrence numbers:
  match `inp_noise_embd` slot 0 to a known anchor embedding (`E[id]` at mean|d| == 0), then
  `prev` slices to `markov_w1[prev]` at 0.000000, then everything else to those.
- Verify each comparison target is non-empty and bit-verifiable before trusting the equality.
  Emit `prev` ids in the same line as the tensors you care about so you never have to reverse-engineer
  which graph a later drop belongs to.
- The upstream reference RESAMPLES its draft chain on every run (and per graph build). A `prev` chain
  recovered from one run is wrong for the next; always recover it from the current run's own `prev`
  dump, never reuse a hardcoded chain.

## Accessor orientation (dr.get vs dr.w)
- A weight accessor pair where `.get()` returns the tensor transposed relative to row-major `.w()` is a
  recurring false lead. A wrong orientation makes a "closest row" search return garbage ids and a
  matmul land at corr 0.1 while the right orientation is corr 1.0.
- Rule: validate the accessor against a known exact match (e.g. a `w1_prev` slice reproduced at
  0.000000) BEFORE trusting any search result or matmul; prefer the row-major accessor; when a
  comparison fails in a way that "shouldn't", re-check orientation before re-examining the maths.
- For GGML `mul_mat(weight, x)` the contraction runs along the weight's fast (ne[0]) axis; confirm
  which axis the file lays out as before assuming `x @ W` vs `W @ x`. Test both orientations against
  one step where the input is already proven bit-exact.

## Commit discipline
- Record the numeric verdict (corr, mean|d|, rms pair) for every stage in the plan doc, push each
  confirmed stage, and gate before every commit (oracle_gate.sh). Revert earlier notes in place when a
  later alignment correction becomes available; a "hidden rows match nothing" note that a later
  occurrence-aligned read overturned should be edited, not left with an UPDATE underneath.
