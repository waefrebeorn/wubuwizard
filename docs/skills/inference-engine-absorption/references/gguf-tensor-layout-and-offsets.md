# Reading a GGUF correctly: dimension order, offsets, raw sizes

Depth for porting a new architecture: the failures here produce plausible numbers rather than
crashes, so each item below is a rule plus the mechanism that makes it bite.

## Dimension order is reversed from PyTorch

`ggml` stores `ne[0]` as the FASTEST-varying axis, so a tensor recorded as `(a, b)` is row-major
`[b][a]`, i.e. the transpose of the PyTorch parameter of the same name.

| Tensor kind | File dims | Index |
|---|---|---|
| Linear weight | `(n_in, n_out)` | `W[o * n_in + i]` — plain `[out][in]` rows |
| Depthwise conv filter | `(k, channels)` | `W[c * k + tap]` (tap 0 = current token) |
| Profile bank / embedding table | `(rows, n)` | `P[d * rows + r]` — rows are the fastest axis, so this is `torch_P.T` |
| Per-head scale | `(dim, heads)` | `s[h * dim + i]` |
| 3-D expert block | `(w, h, n_expert)` | expert `e` at `e * w * h`, contiguous and 256-aligned |

Consequences that cost real time:

- `P[dist * d_rel + r]` for a `(d_rel, extent)` bank means the bias is `rel_states @ P.T`, not
  `@ P`. Getting this wrong still yields a smooth-looking bias table.
- A conv filter read as `[tap][c]` instead of `[c][tap]` runs, is finite, and is wrong. Detect it
  with a structure test (see SKILL.md), not with a value comparison.

## Raw size must equal the dequantiser's own block constant

Keep one block-size constant per type and derive both the reader's element count and the
dequantiser's stride from it. A raw-size table that is SMALLER than the dequantiser's stride
under-allocates: on a 256-element probe the overrun lands inside a padded buffer and the values
look correct, and on a full tensor it corrupts the heap and segfaults far away from the cause.

Check: `block_iq1_s` is `d[2] + qs[32] + qh[8 uint16] = 50` bytes, not 42 — `qh` is `uint16_t[8]`.
Any type whose header comment disagrees with its size constant is the bug, and the comment is
usually right.

## Byte offsets need 64-bit seeks

Model blobs exceed 2 GB routinely. `fseek(file, (long)offset, SEEK_SET)` truncates on Win64 and
reads from the WRONG place — which presents as a dequantiser bug (a correct Q4_K block read at the
wrong offset showed values of 1.5e6). Use `_fseeki64` / `fseeko` and treat any suspicious
magnitude as an offset bug until the raw block header (`d`, `dmin`) has been inspected at the
computed offset.

## `raw_size(n <= 0)` may be -1

Byte-offset helpers commonly return -1 for zero elements. Computing the offset of element 0 by
calling the helper with `0` therefore fails, which means **expert 0 of every MoE tensor** fails to
decode while experts 1..N work — an asymmetry that reads as "mostly fine". Special-case offset 0.

## Multi-GB blobs are not mapped

`gguf_buffer_data`-style whole-blob mapping refuses or fails on multi-GB files. Read by offset from
the file handle instead, and keep a per-tensor `(info, file_offset)` pair rather than a RAM pointer:
that is also the staging point for SSD->RAM->VRAM streaming later.

## Census the file before writing the loader

Three one-liners over the parsed tensor list pay for themselves:

1. **Type histogram.** Which quant ids actually carry bytes, and how many tensors each.
2. **Per-layer-class family sets.** Count families for one layer of each class (first, a loop-core
   layer, the last full-attention layer...). Classes differ: a full-attention layer may have three
   input norms and no shared norm, a query tensor with three rows, or no expert scales.
3. **Where optional families stop.** A per-expert `.scale` companion that exists on layers 0..19 and
   not 20..23 is normal, not a truncated file.

Then let the loader fail closed: name every required tensor that is absent, per layer class, and
report optional-absent separately so a legitimate absence is not mistaken for a defect.

## Config keys worth reading from the file, not from the model card

Clip thresholds, softcap betas, routed scaling factor, sliding-window extent, rope dimension count
(often 0 for relative-bias architectures), and the loop core start/end. Several of these are
no-ops at position 0 and sequence length 1 — a `tau = 1 + alpha*log(max((pos+1)/floor, 1))` term is
exactly 1.0 for every position below `floor`, so a single-token run never exercises it. Say so
explicitly rather than implying the term is verified.

## Prefill-before-cache, and what it cannot test

A per-step full recompute (embed whole prefix, run every layer, take last-position logits) is the
correct-by-construction step before any KV cache. It validates the graph but never exercises:

- the sliding window (clips nothing below `window` tokens),
- position-dependent scaling below its floor,
- anything about per-token cache layout.

Name those as untested rather than letting a running prefill imply coverage.

## Compare two artifacts before you port: the skeleton diff

When a feature ships as its own model file (an assist/draft head, an adapter), the file your parity target actually loads is
the specification. Two artifacts can share a feature's name and still be different generations, so diff them structurally
before writing any maths.

1. **Parse metadata and tensor-info only.** Header, then KV pairs, then tensor infos (name, n_dims, dims, type, offset) — the
data section is never touched, so multi-GB files parse in a second. Skip KV values by their declared type, and for arrays by
`elem_type` plus `count`; a hand-rolled struct walk that guesses at an array field dies on it, and the failure looks like a
missing feature.
2. **Normalise indices and compare skeletons, not counts.** `blk.N.attn_k.weight` with every index collapsed to `N`, sorted,
plus shapes and dtypes. A count hides everything: 54 versus 58 tensors looked like packaging, while the skeleton diff showed
per-layer `ctx_mix [4]` / `ctx_norm [2304]` and a second `markov_w2 [rank, vocab]` projection on one side against
`dflare_norm` plus a single `[vocab, rank]` table on the other. Two rank-256 projections straight to the vocabulary and a
2304-wide correction dotted against a shared unembed are different mechanisms, not different packing.
3. **Read the assist model's metadata keys as behaviour switches.** Names like `*.sample_from_anchor`, `*.has_markov_context`,
`*.has_confidence_head` change draft length and context handling, so a port that ignores them is guessing at control flow
even when every tensor is read correctly.
4. **Check the mechanism, not the comment.** A hand-written per-layer cache plus an N-step recurrent loop, versus the same
feature loaded as a second model and decoded in one graph pass, are different implementations of one name; both files will say
"block-8" and neither will be wrong.
5. **A string grep is not a tensor table.** A `grep` over 40 MB matched only tokenizer vocabulary strings and appeared to show
the feature was absent; the actual parse of all 734 entries proved it, and also proved the feature lives in a separate file.
When the question is "does this artifact contain X", parse names, never search bytes.
