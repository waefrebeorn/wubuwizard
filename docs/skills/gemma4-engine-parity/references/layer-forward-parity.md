# C layer-forward parity vs a numpy/upstream reference

When a ported C forward (block/layer) must reproduce a verified numpy reference bit-close (target corr ~>=0.999), validate with a **stepwise ladder**, not the final-output corr alone. Each rung localizes the fault before it compounds across layers.

## Validation ladder (do these in order, dump at every rung)
1. **Input x0 bit-identical** (corr 1.0 / max|d| = 0). If this is off, everything below is noise — fix the input assembly/load first. A downsampled or one-row tap read can silently give wrong context.
2. **Per-slot projections post-norm + post-rope** (q/k) corr 1.0, per head. Confirms weights orientation, norms, rope.
3. **Attention pre-projection output** `o = softmax(q·K)·V` corr 1.0. Isolates the softmax/accumulation and the K/V assembly.
4. **Post-projection** o->out corr 1.0. Isolates the output gemv.
5. **Residual / ffn** contribution. FFN is a strong nonlinearity: small input deltas become large output deltas, so it hides upstream faults and makes a whole-layer corr look worse than the real bug.
6. Final hidden `h` per slot.
Do not conclude from the full-output corr alone: a small correct perturbation (like attention with rms ~0.7 beside a ffn-driven residual rms ~20) can leave the full-output corr ~0.999 even when that perturbation is 50% wrong.

## Pitfall: writing float output into a double[] via a `(float*)` cast
`rms_row(x, len, w, (float*)nb)` where `nb` is `double[HD]` writes each f32 result into the low half of a double and the garbage `nb[d]` read as double is enormous (rms ~1e5). Every float-valued helper must take a `float*` destination; convert to double only for accumulation and cast back explicitly.

## Pitfall: hardcoded index vs packed dimension
A buffer packed with T rows but read with a hardcoded larger stride (e.g. ctx taps packed as T=1 but indexed `(t*4+c)`) reads **uninitialized memory** past the written region -> garbage context keys.

Signature of this class of bug: the **self-attention-dominant slot (the anchor) stays corr ~0.99 while the mask/draft slots drop to ~0.2-0.8**. The anchor's own path is dominated by its huge self-attention so it survives; the small slots depend on the (wrong) context and collapse. Asymmetric per-slot corruption means the per-slot input/ctx assembly is wrong — check ctx K/V and tap layout before the attention math.

## tf64: gguf flat orientation and gemv index
A ggml flat tensor is ne0-fastest. The verified `w(name)` = raw.reshape(in,out) -> (out,in) row-major, i.e. element (out, in) at `flat[out*in0 + in]`; a gemv `y[o] = sum_k x[k]*W[o*inN+k]` indexes `W + o*inN`. Verify the C reader's materialization once against the numpy slice (joint_proj type-30 came out bit-exact: max|d|=0 over 3.9M elems) before trusting any projection.

## Verify structural constants by counting, not by grep-limiting
Count distinct `blk.<N>.*` prefixes in the GGUF to get the true layer count; a pattern that matches the first and last block name can make you believe there are 18 layers when there are 3. The reference's hardcoded `N_LAYER` is authoritative.

## Speculative drafter economics: measure before integrating
For a speculative drafter, the batched `n_tok>1` verification forward may be **bit-identical** to sequential stepping yet ~1.7x SLOWER per token on a CPU engine (decode ~285 ms/tok batched vs ~165 ms/tok sequential). Bit-identical correctness does not imply cheaper: prove the mechanism amortizes with a wall-time comparison (1 batched N-token forward vs N sequential 1-token forwards, same prefill) BEFORE building the verify/accept/replay splice. If it does not amortize, speculative drafting cannot speed up that engine and any 'faster' claim is false.

## Same-serve, occurrence-paired comparisons
When the reference samples drafts nondeterministically, never compare tensors across two serves. Compare only within one serve, occurrence-paired, with the anchor identity checked first (e.g. `inp_noise_embd` slot 0 == the expected embedding).
