# Attention composite: shapes, gates, and what each gate covers

Depth for the fused attention half-layer (`wubu_cuda_attn_half_dev`): the layer shapes it has to
serve, which gate proves which stage, the state bugs that survive every numeric gate, and the
measurements that decide whether a residual difference is a defect or just arithmetic order.

## Layer shapes in the 12B model

`g4_layer_is_full(il)` selects between two kinds, and the composite must be called with the
per-layer values, not the global maxima:

| | full attention | sliding |
|---|---|---|
| head_dim | 512 | 256 |
| q_dim | 8192 (16 heads) | 4096 (16 heads) |
| KV heads | 1 | 8 |
| kv_dim | 512 | 2048 |
| n_rot | 512 (full) | 256 (full) |
| rope base | 1e6 | 1e4 |
| rotary coverage | ~25 %: the inactive entries are marked `> 1e20` in `rope_freqs` and skipped | 100 % |
| window | none | `G4_SLIDING_WINDOW` (1024) |
| count in the 12B | 8 of 48 | 40 of 48 |

A test fixture built from one row of that table proves nothing about the other. Pass the shape in
(`./test_eg126_attn_dev.exe wubu_cuda.dll full` selects the 512/1 shape) and run both.

## Which gate covers which stage

| gate | stage | shape | criterion |
|---|---|---|---|
| EG-123 | RMS norm, residual add, RoPE | real (16 heads, hd 256, n_rot 256) | max-abs ~1e-7 |
| EG-124 | whole composite vs a CPU transcript | small (hidden 256, hd 64, 2 KV) | q/k/v 4e-07, out 1.5e-05 |
| EG-126 | `attn_decode_kernel` vs a double reference | both real shapes | rel ~4e-06 |
| EG-127 | device Q8_K vs `quantize_row_q8_K` | n = 4096 | `d` and all `qs` identical |

The gap EG-124 leaves is exactly the one that matters: small shapes pass while the real model is
wrong, so re-run any new composite gate at real width before believing it.

## State bugs that pass every numeric gate

Two defects here produced a wrong continuation while every element-wise gate passed, because both
change *which* data the kernel sees rather than how it computes:

1. **Primed flag set at position 0.** At p = 0 `kv_len` is 0 (the CPU cache is not sized yet) so the
   fused call is skipped, but the layer was flagged primed anyway — the one-time prime then never ran
   and every later token attended over an uninitialised device row 0. Set the flag where the append
   returns success.
2. **Span clamped by the allocated cache size.** `cache->size` is rows allocated so far, i.e. p at
   position p, so `min(size - 1, pos) + 1` drops the current token. Measured at p = 1: composite
   attended **1 row**, CPU sequence attends **2**. Same q, k, v and same device rows, different
   attention. Derive the span from the position.

Both were only visible by diffing a stage against a CPU shadow at a fixed position; the token stream
showed them as "numerically worse", which is indistinguishable from rounding.

## Is the residual a defect or arithmetic order

Bisect by layer class first, then measure the per-layer magnitude:

| fused subset | 64-token continuation |
|---|---|
| full-attention layers only | identical to the CPU reference |
| sliding layers only | parts at generated token 2 |
| all layers | same as sliding, which dominates |

Then dump one post-layer hidden vector from each path and diff it in Python (`G4_HSTATE=<path>`, one
layer and position, `fwrite(x, sizeof(float), N * G4_HIDDEN, f)` at the end of the layer):

```
worst absolute 1.07e-05 on a vector with max|x| = 49.3   (~2e-07 relative)
no element above 1e-03
```

That says the terms are right and only the association differs — no third bug to find. Whether it
matters is the product of that per-layer error and the number of layers using the path: 8 layers
tolerate it invisibly, 40 flip a greedy token. Ship the subset that is exact; keep the rest behind a
flag with the measured gain and divergence.

## Bit-exactness has a floor: order is fixable, libm is not

Matching every reduction order gets a device stage to ~3e-07 relative, not to zero, because the
transcendental functions are different implementations per toolchain. Measured with a probe that
runs the softmax's own input range through both:

```
CUDA expf vs glibc expf : 1255 / 4096 values differ, max 2 ulp
shared expf device vs CPU:    0 / 4096 values differ   <- bit-identical
shared expf vs glibc      :  654 / 4096 values differ, max 2 ulp
```

So a hand-written `__host__ __device__` expf does close the gap. The shape that works:
`fmaf` range reduction (`k = floorf(fmaf(x, log2e, 0.5f))`, then two `fmaf(-k, ln2h, ...)` steps
with `ln2_hi`/`ln2_lo`), a Horner polynomial entirely in `fmaf`, and the 2^k scale built by
writing `(k + 127) << 23` into the exponent field. `fmaf` and `floorf` are IEEE-defined on both
sides, so the two compilers produce the same bits; the header needs
`__host__ __device__` under `__CUDACC__` (a plain `static inline` fails to compile in device code
with "calling a __host__ function from a __global__ function").

**Cheaper than a shared transcendental: evaluate in double on both sides.** Any expression that
neither compiler rewrites is bit-identical across toolchains by construction, and `-ffast-math`
leaves the double form alone. The softmax exponential computed as `(float)exp((double)(score - max))`
on both sides moved the attention row 1.63e-07 -> **1.52e-07** and the fused path's reference-matching
tracking 21 -> 24 tokens, with no shared `expf` at all. The reciprocal square root uses the same trick
(see below). Reach for a shared transcendental only when the double route is too slow on the device,
and note the general rule the three cases share: **matching the two implementations beats making
either one more accurate.** The engine's own `wubu_expf` is 2 ulp from libm, so sharing it made the
row *worse* (2.60e-07); double `exp` is 0 ulp from itself.

Two rules that come out of it:

- **Wire all of them in one change, then re-baseline once.** Sharing expf alone changed the CPU
  reference's token sequence (first divergence moved to generated token 10) while the fused path
  still differed 3.0e-07, because the residual had moved one stage upstream: q differed by 1.4e-06,
  which is RoPE's `cosf`/`sinf`/`powf`. A partial swap buys nothing and costs the baseline, so it
  gets reverted. Share expf, cosf, sinf and the per-layer rope theta together, then accept one new
  token baseline.
- **Report the probe as a measurement, not a pass/fail gate.** The device-vs-libc half always has
  non-zero differences; only device-vs-shared-CPU must be 0. A gate that fails on the first
  comparison will be "fixed" by loosening the thing that matters.

## The other floor: `-ffast-math` rewrites maths CUDA cannot reproduce

The libm floor above is one kind. The second kind is the compiler exchanging an exact operation for
an approximation, and `objdump` on the CPU object file is the only reliable way to see it. In this
engine `g4_rms_norm` contains

```
vdivss   %xmm2,%xmm6,%xmm9        ; ss / n
vaddss   %xmm3,%xmm9,%xmm3        ; + eps
vrsqrtss %xmm3,%xmm3,%xmm7        ; hardware reciprocal-sqrt APPROXIMATION
vmulss   ...                      ; Newton-Raphson refinement
```

so `1.0f / sqrtf(x)` under `-ffast-math` is an approximation with a specific error pattern, and a
CUDA kernel calling the exact `1.0f/sqrtf(x)` can never match it. That difference (3.576e-07 in the
norm) was the real residual, and it explains why reproducing the *reduction* op for op changed
nothing at all.

Fix: compute the reciprocal square root through double on both sides —
`(float)(1.0 / sqrt((double)(ss / (float)n + eps)))`. `-ffast-math` does not transform the double
form and CUDA evaluates it identically, so the two paths agree by construction. Measured: attention
row vs CPU **2.82e-07 -> 1.63e-07**, default token sequence and 13.4-13.5 tok/s unchanged.

Order of work when a stage disagrees (four hypotheses were burned in the wrong order here):

1. `objdump -d --start-address=... --stop-address=... src/<file>.o | grep -E 'vfmadd|vaddps|vrsqrt|vdiv|call'`
   on the CPU function that defines the reference value. Read what it actually does.
2. Only then decide whether to reproduce it in CUDA or to change both sides to a form neither
   compiler rewrites (double, or an explicit `fmaf`/`__fmaf_rn` chain).
3. A reduction tree is worth transcribing only after step 1 shows a tree; guessing the lane count
   cost three attempts, and the one function where guessing happened to be right (`g4_dotf`) was the
   one whose source spells the intrinsics out.

Wiring the shared `wubu_expf` in *without* this fix made ADIFF worse (1.63e-07 -> 2.60e-07), which is
the same lesson as the "wire all of them in one change" rule: a partial swap moves the residual
rather than removing it, and can move it to a larger term.

## Replicating a CPU reduction tree in CUDA

"Same order" means the same accumulator structure, not the same mathematical sum. This engine's
`g4_dotf` is two 8-lane AVX2 accumulators combined by `_mm256_add_ps` then two `_mm_hadd_ps`, which
transcribes as 16 explicit accumulators and a fixed combine:

```cuda
float a[16];
for (j = 0; j < 16; ++j) a[j] = __fmaf_rn(qvec[d + j], kvp[d + j], a[j]);   // d += 16
for (j = 0; j < 8;  ++j) l[j] = a[j] + a[j + 8];
sc = ((l[0] + l[4]) + (l[1] + l[5])) + ((l[2] + l[6]) + (l[3] + l[7]));
```

with the softmax sum accumulated sequentially in one thread instead of a warp tree, and the value
loop writing `(e * inv) * v` in `kp` order rather than summing `e * v` and scaling afterwards.
Measured effect: attention row vs CPU 4.34e-07 -> **3.47e-07** relative and the fused sliding
continuation's first divergence moved from generated token 2 to **token 8**, at no speed cost
(13.3 tok/s unchanged on the default path). Worth doing; not sufficient on its own (see the libm
floor above).

The probe that measures it (`G4_ATTN_ADIFF=1`) stages the attention on the device into a host
buffer and lets the CPU path run as well, then diffs the two rows for one layer and position. It
needs the o-projection skipped on the device side, which means an export that stops after the
attention kernel.

## Q8_K block fields the dots do not read

The device quantiser writes `d` and `qs` identically to the CPU routine but leaves the 16 `int16`
`bsums` untouched. No device or CPU dot in this engine reads them, so a byte-for-byte comparison of
the whole 292-byte block reports 437 differing bytes (109 ints) and fails for nothing. Compare
`d` + `qs`; if a future kernel starts consuming `bsums`, either fill them in
`quantize_q8k_kernel` or state the restriction at the kernel.

Synthetic floats are not enough to clear a quantiser: give the gate a file argument and feed it a
real activation (`G4_DUMP_NORMED=<path>` writes the pre-attention vector at one layer and position),
then compare. On real data here: `d_mismatch_blocks=0/15  qs=0/3840` — the quantiser was never the
residual, which retired it in one run.

## Probing order that converges

1. Confirm the graph order against upstream (llama.cpp model file) — cheap, rules out a class.
2. Compare the cheapest returned tensors first: k and v at a single position (matched to 1e-07 here,
   which cleared q/k/v projections, head norms and rope in one measurement).
3. Read device KV rows back and diff them against the CPU cache directly (`G4_ATTN_KVCHK=1`): zero
   difference proves the cache, so a disagreeing attention is span or kernel, not data.
4. Diff the attention row end-to-end (`G4_ATTN_ADIFF=1`): it stages the device attention into a host
   buffer and runs the CPU path as well, so it compares against the model's real reference. A staged-q
   probe (`G4_QDUMP`) that rebuilt the shadow inside the diagnostic was **deleted for lying**: it
   reported q off by 0.49 while ADIFF measured the attention row off by 2.8e-07 in the same build,
   which is impossible, and the reconstruction was the wrong side. If two instruments disagree by
   orders of magnitude, the one that contradicts an end-to-end measurement is the broken one —
   delete it rather than annotating it. Any shadow probe that recomputes from a buffer the fused
   call writes into must snapshot the input **before** the call (a phantom ~10-unit error came from
   comparing against clobbered data).
5. Only then compare attention, and remember the composite shares its scratch: a second call to
   build a shadow double-appends the KV row.
6. When attention still disagrees while q, k, v and the device rows all match, look at the span and
   the primed state before the kernel — EG-126 already clears the kernel at both shapes.

## Per-layer diffs: read the distribution, then intersect it with the tensor type map

A stage diff at one layer reports a worst case; the same diff at **every** layer reports a shape, and
the shape is the diagnosis. Running the composite-vs-CPU attention comparison for all 48 layers gave a
bimodal split: most sliding layers 1e-07 .. 9e-06, and exactly five layers at **9.7 .. 16.7 absolute**
(on a row of scale ~11). One layer would have read as "the worst case is large"; five of forty-eight
reads as "five layers are broken, forty-three are fine".

Then intersect the outlier set with the per-tensor ggml type map. The GGUF tensor infos give
`blk.<i>.<tensor>.weight` -> type id, which is a short parse of the header (names, dims, type, offset)
and needs no engine support. Here the five outlier layers were exactly the five whose `attn_k` is
IQ2_XS — the only IQ2_XS K tensors in the model, and therefore the only ones the composite ever ran
that type on.

Two rules come out of it:

- **A fused path can be wrong for exactly one quant type, and "the default path is exact" does not
  clear it.** The default only fuses full-attention layers, whose K is IQ3_XXS/IQ2_S; the broken type
  appeared solely in layers the default never fused. Check per type *and* per consumer, not once.
- **Route every type through ONE dispatch function, not one chain per path.** A per-path
  `if`-chain is how a type ends up claimed by no kernel at all; the fix is `mv_any()` used by the
  composite, the stage-only probe and the o-projection alike. The tell is a clean subset by type
  while every other layer matches, plus a device output of exactly zero (`max|k| = 0.0e+00`) even
  though the device weight bytes match the host bytes.

## The real cause behind a type-shaped outlier set: a dispatch fall-through

The 9.7 .. 16.7 outliers were **not** a payload-decoding bug. `wubu_cuda_attn_half_dev` spelled its
own dispatch for the three projections:

```c
if (tq == 22) ... iq2s_v3
else if (tq == 18) ... iq3xxs
else if (tq == 23) ... iq4xs
else rc = wubu_cuda_quant_matvec(...);        /* everything else */
```

and the generic kernel does not implement type 17. It answers with a zero buffer and `rc = 0`, so on
the five layers whose `attn_k` is IQ2_XS the composite attended on an **all-zero K** - no error, no
fallback, every other stage measuring correct. Proof: `max|k| = 0.0e+00` for that layer while a
`wubu_gpu_peek()` of its device weights showed bytes identical to the host copy and the table upload
returned rc=0. Forcing a different kernel to compute K changed nothing; fixing the dispatch did.

One `mv_any()` now serves the composite, the stage-only path and the o-projection (which carried the
same hand-written chain and would have bitten the first model with an exotic `attn_out` type).
Effect: `max|k|` 0.0 -> 9.25e-01, worst per-layer ADIFF 9.7..16.7 -> 2.0..2.4, all-layer fusion from
"stutters at token 3" to reference-identical for 30 of 40 tokens, and 24/24 identical on six prompts
against the previous default - which is why all-layer fusion is now the default at 14.3 / 13.5 tok/s
(65 / 257) versus 13.1 / 12.4.

Generalised: an all-zero device tensor has two causes that look identical - a missing table upload,
or a type no kernel claims. Check the dispatch first; it is the cheaper test and the one a numeric
gate cannot see.

## Quant payload trap: the IQ2_XS grid is unsigned

The IQ2_XS grid stores **unsigned magnitudes** (upstream: `y = db * grid_value`, with the sign applied
from `ksigns`). The device kernel did cast those bytes to `int8`, which flips every magnitude >= 128 -
a real latent defect, fixed by reading `uint8` and applying the sign explicitly in a scalar loop (a 255
magnitude does not fit `int8`, so it cannot go through `__dp4a`). It was **not** the cause of the
9.7 .. 16.7 error; that kernel was never running. Be suspicious of a payload theory that explains a
clean per-type subset: a type that never reaches its kernel also fails cleanly by type.

## Random noise vs coherent bias: what a jitter probe proves

"The error is only 1e-07, it cannot matter" is not an argument. Inject i.i.d. noise of a chosen
magnitude into every layer's attention output (`G4_ATTN_JITTER_ABS`), and sanity-check the probe once
with a huge value (1.0 scrambles the continuation, so the probe is live). Measured here:

| injected into every layer | continuation |
|---|---|
| i.i.d. +-3e-5 absolute | unchanged for 14 tokens |
| i.i.d. +-1.0 (sanity check) | scrambled |

The fused path's ~1e-07 residual, by contrast, flips the third token. Both facts are true because
**i.i.d. noise cancels (sqrt(n)) while a coherent bias accumulates linearly** — dozens of layers
applying the same rounding difference in the same direction. So when a gate reports a tiny number and
tokens still move, hunt a *systematic* difference (a different dispatch, an approximation that always
errs one way, a form the compiler rewrites) rather than more magnitude work. Conversely, a jitter-probe
pass does not clear a residual.

## Before trusting any A/B diff, prove both arms did the work AND saw the same input

Two ways a comparison reads as an engine bug when the comparison itself is invalid:

1. **The narrowed arm may not have run.** A "fuse only layer 0" selector measured 5.7e-06 at layer 0
   while the all-layers mode measured 4.3e-01 at the *same* layer. Put a per-mode marker in the output
   (per-layer return code, per-tag call count, a printed flag) and check it before reasoning from a
   narrowed comparison.
2. **The dump may be comparing different tokens.** A per-layer hidden-state diff at position p is only
   meaningful while both paths still emit the same token at p: once they diverge, the layer sees a
   different input and the diff reports a large difference *at layer 0*, which reads as "the first
   layer is broken" and is pure artefact. Dump the layer's **input** as well as its output
   (`G4_XIN`, and `G4_HSTATE_AT` to pick the position), then compare them: input identical + output
   different is a real in-layer difference, input different means pick an earlier position.

The general shape: an "impossible" pair of numbers means an assumption in the instrument, not a new
engine defect. Confirm the instrument before widening the search - in this session two rounds went to
an impossible comparison that a two-line input dump would have settled immediately.
