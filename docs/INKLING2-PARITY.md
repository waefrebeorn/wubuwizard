# Inkling-2 parity against the spec engine

The golden line in `tools/oracle_gate.sh` is **not** authoritative. It was produced on another box from an
unknown file, and on the published `unsloth/Inkling-2-Mini-GGUF` `UD-IQ2_XXS` (8.49 GB) it is contradicted by
the spec engine.

## The oracle

`mw00/project-maya` v1.1.78 (`1016876`), MIT. `ref/inkling2.py` is a float64 teacher-forced forward pass over
any `inkling2` GGUF, checked end to end against transformers. Cloned to `/home/wubu/opt/project-maya`.
Runs on CPU only, in its own systemd scope: the tool cgroup caps a process at ~4.2 GB and the float64 pass
needs more, so a normal run is OOM-killed with no traceback.

`tools/parity/inkling2_ref_published.py` is that reference with the published file's *names* folded into the
canonical ones, because the reference hardcodes `"inkling2."` (ref/inkling2.py:89):

- metadata: `inkling2_loop.*` -> `inkling2.*`, with `loop.count/start/end` -> `num_loops/core_start/core_end`
- `block_count` 24 is the **stored** count; logical 48 is derived (the same trap as the engine's, and the
  reference dies on it with `IndexError` at `c.sliding[L]`)
- the sliding-window pattern is stored per stored layer (24); expanded to 48 visits
- `loop_{q,ffn}_ctrl_*` -> `loop_{attn,mlp}_*` (k and v are spelled the same on both sides, so the mapping is
  by elimination)
- `loop_res_query` / `loop_kv_res_query` are absent; assembled from per-block `loop_msg_query` `[d,4]` in the
  spec's order (q, moe, k, v)

No arithmetic is changed. Every fold is a name or a count, and each is printed to stderr as it happens.

## Measured, this box, 2026-11-27

    tokens fed : 371 151451 149879 220 41876 30911
    ref top-1  : [220, 149879, 220, 41876, 30911, 11]
    engine ids : 371 151451 149879 220 41876 30911 149884 ...

Four consecutive generated positions agree. The fifth diverges (oracle `11`, engine `149884`). The golden's
`149876` does not appear in the oracle at any position.

## The fifth token, measured (`tools/in2_logits.c`)

Not a near-tie, so not quantisation noise:

    ref   (log-softmax) : token 11 -1.525957, token 149884 -1.685382   gap 0.159
    engine (raw logits) : token 149884 25.095259, token 11 24.134733   gap 0.960, token 6 between them

Both engines put the same two tokens on top; they disagree on the order and on the gap. The weights are
identical -- both read the same IQ2 file, the oracle dequantising the same bytes to float64 -- so the
difference is arithmetic inside the engine, after 48 visits. Activation quantisation is the first suspect
(wubu_act_quant.c) and the seam dumps (IN2_DUMP_Q, IN2_DUMP_ATTN, ..) exist to localise it.

## The profile, position by position (teacher-forced, same 6 tokens)

    pos  oracle top-1 (gap)      engine top-1 (gap)     order
    0    220 (2.63)             220 (2.67)             agree on top-1, rank-2+ differ entirely
    1    149879 (1.10)          152652 (0.24)          FLIPPED
    2    220 (0.014)            220 (0.177)            agree, same order
    5    11 (0.159)             149884 (0.960)         flipped

The engine is more than a logit away from the reference by position 1 on identical weights, which is far
larger than IQ2 dequant rounding (mean relative error 3.6e-3). The golden line is separately explained:
at position 2 the reference's top two are 220 (-1.4616) and 149876 (-1.4754), a 0.0138 near-tie, and the
golden took the loser. A golden built on a near-tie is not a gate.

## Open

Which seam first diverges, and whether disabling activation quantisation closes it. Do not treat "four
positions agree" as parity, and do not treat "same top two tokens" as parity either: the order is the
prediction.
