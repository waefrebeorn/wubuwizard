# Multi-sequence decode: the state that has to exist first

Status: **design + landed prerequisite**. Written 2026-12-02 after the disjoint probe proved there is nothing to batch
against yet. Read this before touching the scheduler.

## What is already true

- `in2_layer_sliding()` and `in2_layer_full_seq()` take a trailing `const int *pos` (`POS(t) = pos ? pos[t] : pos0 + t`)
  used for the tau log scale, the causal bound, the kv store/read index and the attention workspace size (`_maxp + 1`).
  `pos == NULL` is the contiguous batch and is bit-identical to the previous code: gate 15/15, 9.35-9.44 tok/s.
- `in2_set_pos(const int *)` installs the array for the duration of one forward without changing
  `in2_forward_at()`'s signature.
- `in2_kv_rewind()` now bounds its invalidation with `n_pos_hi` (a high-water position) instead of `n_stored`
  (a token count). The two are equal only while positions are contiguous and never repeat.
- Fixed along the way: a heap overflow at `fullseq.c:374` (the per-thread attention scratch was sized
  `n_tok + pos0 + 1` instead of `_maxp + 1`; ASan named it in one run), and a per-row `getenv()` in the kv hot path.

## What does not exist, and is the actual prerequisite

The engine has **one** of each of these, globally:

    g_kv, g_kv2     4-tap conv histories (residual stream, attention output, MoE), advanced per token
    n_stored/kitag/kpostag   one position space, one stream
    the depth-mix block bank one workspace, indexed by [slot][position]

A second sequence sharing a step must not convolve against the first sequence's history, so per-token positions alone
buy nothing. Evidence: `IN2_DISJOINT_PROBE=1` with positions `{3, 11}` disagrees with the single-token arms in
201023/201024 logits, and the single arm at position 11 degenerates to `argmax 0` -- because positions 4..10 never
existed, so there is no conv state for the arm to start from. The test asked an unanswerable question; the code was
not lying.

## The design

Introduce one struct that owns everything a stream needs, and pass a pointer to it instead of relying on file-scope
globals:

```c
typedef struct {
    in2_kv_t  *kv;                 /* KV rows + tags, already per-instance */
    float     *conv;               /* g_kv  shadow: 3 * d per visit, zeroed at stream start */
    float     *conv2;              /* g_kv2 shadow */
    int        n_conv;             /* visits covered by conv/conv2 */
    int        base;               /* first position this stream owns in the shared cache */
    int        len;                /* tokens fed so far */
    int        seq_id;
} in2_stream_t;
```

Steps, each independently verifiable:

1. **Lift the conv histories into `in2_stream_t`.** `g_kv`/`g_kv2` become `st->conv`/`st->conv2`. With one stream
   created at startup and `st->conv` sized as today, the gate must still pass 15/15 and the tok/s must not move.
   This is a pure refactor and it is the whole risk of the design.
2. **Segment the cache.** Give `in2_stream_t` a `base` and make every kv index `base + relative_pos`, with residency
   decided by `kpostag` (already per row) rather than by a global count. `n_stored` then becomes per-stream.
3. **Segmented attention bounds.** The causal loop becomes `for (j = max(stream_lo, jstart); j <= gp; ++j)` where
   `stream_lo` is the stream's base -- so a token never attends another stream's rows even when the window overlaps.
4. **Only then** a scheduler: N streams, one batched `in2_forward_at` per step with `pos[]` built from each stream's
   `base + len`.

## The gates each step must pass

- `bash tools/oracle_gate.sh` -> `GATE PASS: 15/15` (contiguous, single stream, unaffected).
- `IN2_DISJOINT_PROBE=1 IN2_DISJOINT_GAP=8` -> `row0 max|d|=0` and `row1 max|d|=0`. **This probe does not yet test the
  right thing** (see above: the gap has no single-token equivalent). Replace it with: prefill stream A at base 0 and
  stream B at base 64, then one batched step taking a token from each, compared against running the two streams
  separately and interleaved. That version has a single-token equivalent by construction.
- ASan build of the probe (`-fsanitize=address -g`) clean, because the last attempt found a real overflow.

## The prize, kept honest

Measured with `IN2_BATCH_SPEED`: batched forward at B=4 is **1.36x** the sequential time (79.3 vs 107.6 ms/token)
with the expert-major bucketer correctly gated to `n_tok >= 8`. That is prompt processing, i.e. one sequence. Turning
it into decode throughput requires the four steps above; nothing in this document is measured yet.
