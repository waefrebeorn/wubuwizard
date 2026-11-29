# Verifying a quantised matvec kernel against an independent specification

For when a GGUF engine streams a model through hand-written SIMD dequant/dot kernels and you need to know the
kernels are RIGHT, not merely self-consistent. Self-comparison (KV vs full-recompute, prefix property, repeat runs)
cannot see drift that both paths share.

## Procedure, in this order

1. **Identify what each ggml type is actually fed.** The activation block format is a property of the weight format,
   not a choice: 32-element `block_q8_0` for Q8_0/Q2_0/NVFP4-style types, 256-element `block_q8_K` for the K-quants and
   the IQ2/IQ3/IQ1 families. Feeding the wrong one yields plausible numbers rather than a crash, so key it off the type
   and print it.

2. **Take the dequantiser from upstream source, verbatim.** Fetch the function (`dequantize_row_<type>`) and copy its
   loop structure exactly. Do not re-derive bit packing, sign tables, grid indices or scale nibbles from memory — every
   recalled detail in this class of work has been wrong at least once (sign bytes interleaved with grid bytes, a bias
   subtracted inside the dot rather than in the dequant, a per-group scale advancing separately from the grid index).

3. **Assert the block layout in code before using it.** `static_assert(sizeof(blk) == 66, "...")` at file scope. A wrong
   block size does not fail loudly; it makes the kernel read past the row and produces `nan` on one row and a huge number
   on another, which reads exactly like a decode disagreement.

4. **Confirm the type is on the hot path before investing.** Parse the GGUF header and group tensors by role
   (attention / expert / head / other) and by type, then count. A kernel can be verified correct and still be measuring
   a cold path: the most common attention type was verified first and the 39%-of-runtime expert path was a different
   format entirely. Derive the data-section origin rather than assuming it (see pitfall on GGUF ordering).

5. **Compare against a double-precision reference, not a float one.** Dequantise each block to `double`, accumulate the
   dot in `double`. A float reference reproduces the kernel's own rounding and hides real error.

6. **Set the tolerance from a measured noise floor, not an arbitrary constant.** Compute a plain sequential float
   accumulation of the same terms and measure ITS distance from the double value; that is the floor any float kernel
   has to live with. Assert `kernel_err <= K * floor`. Report min/median/max relative error, never a mean alone.

7. **Calibrate K by sweeping the problem size, not by raising it until green.** Sweep the element count and look at the
   ratio and the absolute error: a constant ratio with error that scales with N is accumulation-order noise (widened
   vector accumulators, FMA, different summation order). An O(1) relative error (1e-2 scale) that does NOT shrink at
   small N is a per-element defect. Encode whichever signature you measured in a comment next to the constant.

8. **Synthetic first, then real file bytes.** Synthetic blocks prove the decode; real bytes prove the addressing.
   Real-byte comparison needs a correct tensor offset, which is the single most error-prone input to the test.

9. **Wire every check into one runner that compiles each binary immediately before running it** and prints each
   binary's size and mtime before its numbers. Staleness is then impossible by construction, and a result can never be
   attributed to a binary that was not just built.

## Pitfalls

- **Pointer width silently changes the stride.** Upstream writes `memcpy(aux32, x[i].qs + 4*ib32, 8)` where `qs` is
  `uint16_t*`. Retyped as `uint8_t*`, the same expression is a 4-byte stride. Symptom: the FIRST group matches exactly
  and every later group diverges (observed as first six values identical, worst element at index 177). Read the
  declaration, then the expression — not the expression alone.

- **The same format name can describe two different layouts in one tree.** A 32-element/`qs[8]`/bias-2 variant and a
  64-element/`qs[16]`/bias-1 variant both called `Q2_0` coexisted. Dequantising with the wrong one is worse than failing:
  it produces a self-consistent wrong answer and invites "fixing" the kernel to match the wrong variant. Take the
  convention from the kernel that streams the real tensors and state which one you are targeting in the test header.

- **GGUF data origin is `metadata kv -> tensor-info records -> align -> data`.** Capturing the file position after the
  metadata section and aligning it points the data ~47 KB early (the size of the tensor-info block). Symptom: alternating
  zero scales, or scales of the right shape at some byte shifts. Cross-check the computed origin against the engine's own
  reader (`ctx->data_blob_offset`) and against the offsets it reports per tensor; they must be equal to the byte.

- **Probe the fp16 scale magnitude before comparing any numbers on real bytes.** For a 2-bit format the block scale is
  small and positive (order 1e-3..1e-2, never zero for a block that carries values); a run of zeros or values near 1.0
  means the offset or stride is wrong. One command separates "wrong bytes" from "wrong decode" and saves the whole
  investigation. With a per-expert external `F32 .scale` tensor in the model, block scales can legitimately be larger.

- **A stale binary will produce a confident wrong conclusion.** A FAIL line from a pre-patch executable was read as a
  live result and a whole section of conclusions had to be retracted. Never invoke a test `.exe` by hand after patching;
  run the runner, or check the mtime first.

- **Assert dimensions on both sides before comparing.** Print the kernel's derived block count (`nb = n / block_elems`)
  beside the reference's block count and assert they are equal. `n` is the ELEMENT count of one row, not the row count;
  passing the row count makes `nb = n/256 = 0`, the dot runs over zero blocks and returns exactly 0.0.

- **A comment can lie in the safe direction.** A `needs rewrite` note on the type table referred to code that had
  already been rewritten to the canonical layout. Read the function before believing the comment; a stale comment builds
  a wrong prior just as effectively as a wrong number.

- **A proprietary format has no upstream oracle.** For a format this project invented, the only independent check is a
  second in-project implementation (a scalar table-lookup dequantiser vs the SIMD nibble-shuffle kernel). That is genuine
  cross-validation of the two implementations, and it cannot catch a shared misreading of the layout — which is exactly
  why the layout assertion in step 3 is mandatory.

- **Coverage is not the goal; the number of tensors behind it is.** Track verified formats against tensor counts per
  role so the remaining list is bounded ("18 expert tensors, two formats") rather than open ("K-quants unverified").

## What these tests cannot establish

Agreement with an external implementation. Kernel-vs-spec and kernel-vs-second-implementation both pass if the
specification and the kernel share a misreading, and if the model file's writer used a different convention than the
source you fetched. Say so explicitly in the write-up rather than letting a passing test imply upstream parity. Only a
differently-written reference (or the revision that actually produced the file) closes that gap.
