# Attributing prefill time before choosing a target

Rules 95-98 of `gemma4-engine-parity`. Load this when a prefill is slow and the next move is not obvious, or when a
fix you already landed measured flat and you are deciding whether to keep it.

The ordering that matters: attribute time PER PHASE and PER TOKEN at two lengths, then per configuration, before
optimising anything. Most of the wrong turns recorded below came from choosing a target by share of arithmetic.

## 95. A conditional-path fix must be measured in the configuration that uses that path

A per-visit KV mirror (decode each cached row once into a window-sized buffer, tagged with the visit id so a new
visit invalidates every slot for free) moved nothing in the default configuration:

    f32 KV   (tq == NULL, decode-on-read inactive):  layers 5.713 -> 5.661 s   sliding 4.449 -> 4.396 s   (1.2 %)
    TQ-6 KV  (decode-on-read active):                layers ~28.7 -> 5.932 s   (4.8x), within 4 % of f32

Both are true and only the pair is useful: the change does not speed up the engine as configured today, and it makes
the memory-efficient configuration viable (TQ-6 at 12.06 KB/token, 5.932 s against f32's 5.661 s).

Rules:
- sweep the condition before judging a gated change; "flat" in the default is evidence the path was INACTIVE, not
  that the fix is worthless;
- state which regime every number describes, because the same build legitimately yields both rows above;
- size the mirror from the WINDOW, never from rows-total: 72 visits x 1024 pos x 1024 dim x 4 B = 288 MB is
  impossible beside a 7.9 GB model, while one window is 4.0 MB plus 4 KB of stamps. The obvious `nrows * dim`
  allocation is the one that silently turns a 4 MB change into a 300 MB one;
- a memo keyed on (visit,pos) is only worth building after checking the ACCESS ORDER - head-outer/key-inner means
  consecutive requests are different keys, which is why a one-entry memo measured 327.8 s against 323.7 s and the
  window-level mirror is the version that works.

## 96. Per-token cost per phase, at two prefix lengths

Same prompt at 60 and 480 tokens, 8 threads:

                       60 tokens        480 tokens    growth    per token
    layers total        5.713 s         64.204 s      11.2x
      full (ar-block)   1.264 s (22 %)  13.067 s (20 %)   10.3x
      sliding           4.449 s (78 %)  51.137 s (80 %)   11.5x   74.2 -> 106.5 ms  GROWING
      moe               2.325 s (41 %)  18.335 s (29 %)    7.9x   38.8 ->  38.2 ms  FLAT

- FLAT ms/token is linear and healthy: the MoE is fine, its threading is fine, and its batching has nothing to buy
  (it also SHRINKS as a share, 40.7 % -> 28.6 %, because attention grows faster).
- GROWING ms/token is the superlinear term and the only worthwhile target: sliding attention was 4 of every 5 seconds
  and nobody was looking there.
- Never size a target by share of OPERATIONS. Per-type wall-time tables decide; here the five expensive types carried
  83 % of prefill while the projections that the optimisation work targeted sat inside a 22 % term.
- A per-type trace also settles WHICH tensors a type serves: shapes and types for the matvec path named the attention
  projections (Q8_0 and the K-quants), and the expensive types never appeared in it at all - which is itself the
  evidence that they belong to the expert path.

## 97. Degrading thread scaling indicts contention, not granularity

    1 thread   14,700 ms      4 threads  7,661 ms (1.92x)      8 threads  6,415 ms (2.29x)   nb ~ 4 rows/expert
    1 thread  124,397 ms      8 threads 66,517 ms (1.87x)                                 nb ~ 30 rows/expert

Scaling got WORSE with more work per task, the opposite of the "tiny dynamic-scheduled tasks starve the pool" theory.
Hoisting ~12,000 malloc/free pairs out of the parallel expert loop (~4 per expert x 128 x 24 layers) measured exactly
flat: 14,727 / 6,411 ms = 2.30x against 14,700 / 6,415 = 2.29x.

- degradation as per-task work grows is the signature of a saturating shared resource (memory channel or cache), not
  of scheduling;
- revert a flat optimisation instead of keeping it as a tidy-up - that is how a phantom gain enters a roadmap;
- before concluding a 2.3x is a defect, compute what the observed aggregate rate implies: 11.9 GMAC/s per thread x
  2.29 = ~27 GMAC/s, which matched the per-type profile (12.5-23.1 GOPS) exactly, so the profile and the scaling curve
  were describing the same ceiling rather than two problems.

## 98. Hybrid models put experts on a subset of blocks - check the file, not the note

    inkling2.block_count = 48        expert tensors on blocks 0..23 only
    ffn_gate_up_exps, ffn_down_exps, ffn_gate_inp     24 layers, contiguous

So a routing histogram showing contiguous layer ids 0..23 was CORRECT, and a note that assumed 48 expert layers had
inflated the MoE MAC share by 2x - which cost three rounds of chasing a contradiction that did not exist.

- grep the model file for `blk.N.<tensor_pattern>` (a plain string scan is often enough; a structured GGUF walk can
  mis-skip an array type and die with MemoryError) before ANY per-layer arithmetic;
- when a measurement disagrees with a written note, check the NOTE against the file first - reading tells you what CAN
  happen, a file query tells you what IS;
- for "how big is the token block reaching this stage", print `(layer, n_tok)` at the function entry behind an env
  flag: one run (48 calls of n_tok=120) answered what three rounds of reading call sites got wrong;
- a counter that prints nothing is not automatically broken - it may be registered lazily inside a function the mode
  you are measuring never reaches, or it may be reporting a smaller path faithfully (383 routings for a 480-token
  prompt = 2 tokens' worth, i.e. decode only).
