# Tensor layout and quant-verification instruments

How to pin a GGUF file's layout and prove a dequantiser before building a forward pass on top of it.

## Axis convention

`dims[0]` is the fastest-varying axis. Consequences:

- A linear weight stored `(n_in, n_out)` is row-major `[out][in]`: `y[o] = dot(W + o*n_in, x)`.
- Per-head scale banks stored `(dim, n_heads)` index as `scale[h*dim + d]`.
- A profile bank stored `(d_rel, extent)` indexes as `P[dist*d_rel + r]`, so a bias over distances is
  `rel_states @ P.T`. Reading it as `P[r*extent + dist]` still produces plausible numbers and is
  wrong.
- 3-D expert blocks `(d_ff, d_model, n_expert)` are expert-major and contiguous, each slice aligned to
  the type's block size, so one expert can be read without dequantising the other N-1 (which can be
  several GB).
- Element offset to byte offset is `raw_size(type, elem_off)` only when `elem_off` is a multiple of the
  block size (256 for k-quants). Guard the slice function on that alignment.

All of these are the transpose of the PyTorch parameter in the `(last dim = slowest)` sense; when the
file and the reference disagree about which axis is which, assume the reference is right and the read is
transposed.

## Independent reimplementation recipe

1. Parse the header and record `dims`, type id and data offset for the tensors under test.
2. Write the dequant from the format definition (ggml block struct or the reference implementation),
   not from the C you are checking - otherwise you replicate its bugs.
3. Have the engine dump the activation and the output to files; recompute the same dot products in the
   script from the file bytes and the dumped activation.
4. Compare relative error. f32 accumulation lands around 1e-8; anything at 1e-3 or worse is a real
   disagreement. Print magnitudes next to the diff so a 1e-7 absolute diff on values of 1e-9 cannot be
   mistaken for a pass or a fail.
5. Cover one linear, one scale bank and one 3-D expert slice. Those three exercise the axis rules, the
   transposes and the slicing.

False disagreements and their causes:

- Q6_K: 210-byte block. Per 128-element half the `ql` pointer advances 64, `qh` 32, and the **scale
  pointer advances 8**; forgetting that last one yields a mismatch of order 1 while the code under test
  is correct.
- IQ4_XS: 136-byte block (fp16 d, `scales_h`, `scales_l[4]`, `qs[128]`); the sub-block scale is
  `((scales_l[ib/2] >> (4*(ib%2))) & 0xF) | (((scales_h >> (2*ib)) & 3) << 4)` and the value is
  `d * (scale - 32) * kvalue` over a 16-entry codebook.
- Q8_0: 34-byte block (fp16 d plus 32 int8). BF16 widening is the high 16 bits of the f32 pattern.

## Block-size sanity

- `raw_size(type, n)` must equal the dequantiser's block struct size times the block count. Compare
  both, not just one: a `raw_size` that is short by a few bytes per block allocates too small a buffer,
  the dequantiser overruns it, the decoded values are still correct, and the heap corruption surfaces
  later as an unrelated crash.
- Cross-check against the file itself: consecutive tensors' `data_offset` gap must equal
  `raw_size(n_elems)` for the earlier tensor.
- Exercise a multi-megabyte slice. Small samples hide both a short buffer and a truncated offset.

## Magnitude smell tests

- Dense weight tensors: roughly +-0.02 to 0.1. An embedding column has RMS near 1.0 - a cheap
  independent check that a gather and its dequant are right.
- Values at 1e3 or above on a weight tensor mean one of three things: the offset is misaligned, a
  per-tensor scale companion has not been applied, or `raw_size` is wrong.
- MoE expert tensors are frequently stored pre-scaled with a per-expert `.scale` companion. That is the
  file's convention, not corruption: the product lands back in the normal range. Apply it at load and
  say so in the port notes.
- Logit/attention magnitudes worth recording per architecture: embeddings ~1.0 RMS, post-norm
  activations O(1), attention outputs after a gated projection O(1).
