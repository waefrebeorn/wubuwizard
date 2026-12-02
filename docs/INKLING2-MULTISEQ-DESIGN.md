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

## The design (corrected: the conv history is ALREADY per-instance)

The first version of this document said the 4-tap conv histories were file-scope float arrays that had to be lifted into
a new struct. **That is wrong**, and the correction makes the work considerably smaller: the conv history lives inside
`in2_kv_t` as `kraw`/`vraw` (`[n_visit][3][dim]`, advanced by memmove), and `g_kv`, `g_kv2` are merely *pointers* to two
`in2_kv_t` instances:

    in2_kv_t *g_kv;    /* set by in2_kv_attach(kv, pos0) -- rows + the residual-stream conv */
    in2_kv_t *g_kv2;   /* conv-only companion, bootstrapped at fwd.c:3764 with n_visit = 72 */

So a stream is already almost a thing you can hold: **a pair of `in2_kv_t` pointers plus a base position**. Nothing needs
lifting; what is missing is (a) a place to keep N pairs, and (b) per-token selection at the two seams where the pointer
is read -- `in2_kv_attach()` and every `g_kv2` use (`in2_conv_stream(g_kv2, ...)` at 4187/4311, `in2_conv_out/_moe` at
788/790).

```c
typedef struct {
    in2_kv_t *kv;     /* rows + residual conv, already per-instance */
    in2_kv_t *kv2;    /* conv-only companion */
    int       base;   /* first absolute position this stream owns */
    int       len;    /* tokens fed so far */
} in2_stream_t;
```

Steps, each independently verifiable:

1. **N streams, one active.** An `in2_stream_t` array with `in2_stream_attach(i)` setting `g_kv`/`g_kv2`/`g_kv_pos` from
   stream `i`. With one stream the pointers are what they are today, so the gate must pass 15/15 and tok/s must not move.
   The risk is limited to the bootstrap order at `fwd.c:3764` (that lazy `boot2` must become per-stream).
2. **Segment the cache.** Give `in2_stream_t` a `base` and make every kv index `base + relative_pos`, with residency
   decided by `kpostag` (already per row) rather than by a global count. `n_stored` then becomes per-stream.
3. **Segmented attention bounds.** The causal loop becomes `for (j = max(stream_lo, jstart); j <= gp; ++j)` where
   `stream_lo` is the stream's base -- so a token never attends another stream's rows even when the window overlaps.
   Note `g_kv_window` (the sliding window) is another file-scope value a stream owns.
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

## First two-stream result: it runs now, and it is wrong (2026-12-02)

The probe stalled for hours at `IN2_KV_STREAMS=2` because `in2_conv_off()` was calling itself -- an infinite tail call, not an
allocation bug (see the bandwidth ledger). With that fixed the probe completes in seconds:

    TWO_STREAM entry base=20000 p0=3
    TWO_STREAM stream=1 created
    TWO_STREAM prefilled at 20000
    TWO_STREAM solo done
    TWO_STREAM base=20000 | stream1 row max|d|=1.000e+30 (201024/201024 differ)

**Every one of the 201,024 logits differs, and the magnitude is the 1e30 sentinel** -- so the batched pass over stream 1 is
reading memory that was never written (the base-20000 rows the solo arm wrote are not the rows the batched arm reads), not
merely computing with different rounding. That is a stronger failure than "close but not equal": it says the base/stream
wiring is not reaching the attention bound in the batched path at all.

Next probes, in order:
1. Print `in2_stream_current()` and `in2_stream_base()` inside the batched pass, per layer, and confirm they are 1 and 20000 --
   the cheap way to tell "wrong stream" from "right stream, wrong rows".
2. Check the row pointer: stream 1's `kv->k` is *shared* with stream 0 (that was the point of `in2_stream_new`), so if the
   batched path dereferences `g_kv` instead of the current stream's `kv`, it silently reads stream 0's rows.
3. Only then look at `jlo`: if the bound is right and the pointers are right, the remaining suspect is `POS(t)` in the batched
   attention, where the batch's positions are 20000..20003 while `pos0` is 20000.

Status: **unverified and currently wrong.** Nothing depends on it (default `n_stream = 1`), but no throughput claim may be made
from this path until a row matches.
