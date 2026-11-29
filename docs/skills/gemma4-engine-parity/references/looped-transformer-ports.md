# Porting a looped transformer (recurrent-depth / loop-LM) architecture

A looped model stores one block and executes it several times per token. Everything below is what differs from
an ordinary port; the stage-differential method in SKILL.md still applies unchanged.

## Structure

- `block_count` in the metadata is the LOGICAL depth; the file stores fewer physical layers. Physical count =
  `pre + core + post`, and a layer index after the core must be mapped as
  `core_start + (after % core_len)` inside the loop and `core_end + (after - core_len * n_loops)` after it.
  Derive `n_layer_phys` from that arithmetic and fail closed if it disagrees with the tensor census.
- Each later pass restarts from the PRE-LOOP state and carries only the messages, not the previous pass's
  output. Read the reference `forward()` for where the recurrent state is saved and restored; getting this
  wrong produces output that looks structurally sane.
- Per-pass block states: the residual bank grows within a pass and is re-based each pass. A state banked after
  the layer returns instead of between its two mixes leaves the second mix one entry short on boundary layers
  every pass — an ordering defect that no output diff will name, only reading the reference will.
- A graph that implements fewer passes than `n_loops` must return its own error code rather than the output of
  a shallower model. A partial loop is indistinguishable from a correct one at a glance.

## The cross-pass message path

From the second pass on, a core layer's q/k/v and MoE inputs are produced by a learned gate that mixes the
current layer input with a message from the previous pass. Take the exact form from the model's own spec:
implementations disagree on the normalisation, and a wrong choice still yields finite, sensible-looking logits.

- A message is an attention residual over the PREVIOUS pass's block states plus that pass's final stream, with
  one learned query per (core layer, slot). Two query tensors commonly cover four messages — one for q and the
  MoE, one for k and v — each contributing `2` rows per core layer, so a `[d, 2 * core_len]` tensor.
- Gate, as documented for such a family (rank 64):
  `g = D [rms(x); rms(m)]` — each vector its own UNWEIGHTED rms at eps, concatenated with x first — then
  `y = (1 - tanh(F g)) x + tanh(G g) m`, with `D [rank][2d]` and `F, G [rank][d]`.
  The two norms are SEPARATE. One joint norm over the concatenation is a different function and therefore a
  different model; do not accept it because a token looked better.
- The gate is applied to the depth-mixed state BEFORE that state's input norm, and on a sliding layer it
  produces three distinct q/k/v inputs (one per control slot) from the same mix.

### Failure-mode checklist for a looped port

Each of these is documented as parity-breaking for a real looped model. Walk them against the spec one at a
time; all of them keep the output finite.

- dynamic conv taps indexed by tap instead of by lag (`dyn[t, head * 4 + lag]`)
- the attention sink dropped
- log-position scaling dropped, or applied to q but not to the relative-bias query
- an expert's `.scale` dropped (see `quant-decoder-reference.md`)
- the residual stream not restarted at a block boundary
- the residual norm's eps
- the sliding window off by one
- the router's selection bias folded into the weights instead of used only for selection

## Decode-time contrast of recurrent passes (LoopCD, arXiv 2610.02185)

The first pass over the core is a WEAK prediction of the same next token — it embodies less computation than
the last pass. Standard decoding discards it. Keeping it is a `memcpy` at the point the pass loop already has
it in hand, and it enables guidance with no extra recurrent compute:

- **Hidden-space** (one head pass, zero extra output cost):
  `h' = h_R + w * (h_R - h_1)`, applied to the state BEFORE the coda/post-loop layers.
- **Logit-space** (one extra coda + head pass): `z' = z_R + w * (z_R - z_1)`; both states go through the same
  coda and head.
- **Adaptive strength**: `w = w_max * (1 - (p_R,(1) - p_R,(2)))` from the two leading probabilities of the
  unguided distribution — maximum guidance when the top two candidates are tied, none when one dominates.
- `w = 0` MUST reproduce the unguided baseline bit-exactly. That identity is the instrument check; verify it
  before reporting any sweep.

Honest limit to state when reporting: guidance amplifies whatever the recurrent states encode. It cannot
repair a graph that is still wrong, so do not score `w` sweeps on quality while the output is degenerate —
report only that the mechanism is live and measurable. Quality sweeps come after the defect hunt is closed.

The same structure also lets the loop count be halved at decode time while matching full depth (the paper's
FLOP result). That, and per-pass contrast, are capabilities a single-pass engine cannot express, so they are
the honest differentiators of a looped port rather than throughput parity with one.
