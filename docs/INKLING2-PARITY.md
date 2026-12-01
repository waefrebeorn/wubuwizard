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

## The NaN in the recompute path: where the evidence points

`IN2_NO_KV=1` (full recompute) dumped core on 4 of 6 runs before the router fix; the crash site was
`in2_router` reading `idx[k]` that the selection loop never wrote, because a NaN made every
`adj[e] > bestv` compare false (wubu_inkling2_fwd.c:1398). The uninitialized read is fixed; the NaN
is not, and it silently changes the token stream when it appears (1 7 184 50 0 117 instead of
1 7 184 50 117 212, 2 of 6 runs).

valgrind 3.22 (`--track-origins=yes`, 1 thread, debug build) on that path:

    106624 errors from 4 contexts, all "Invalid read of size 4"
    at _mm256_cvtps_pd
    by in2_matvec_avx2        wubu_inkling2_fwd.c:1199, :1200, :1201
    by in2_matvec             :1239
    by in2_matvec_nt_impl     :1105
    by in2_matvec_nt          :1120
    by in2_layer_sliding      :1776

    Address 0x.. is  0 bytes after a block of size 12,288 alloc'd
    Address 0x.. is 16 bytes after a block of size 12,288 alloc'd
    Address 0x.. is 32 bytes before a block of size 12,288 in arena "client"
    Address 0x.. is 16 bytes before a block of size 12,288 alloc'd

12,288 bytes = 3,072 floats = qdim (24 heads x 128). The kernel's own bounds are correct
(`i + 16 <= n_in`, `i + 4 <= n_in`, scalar tail), so a read both BEFORE and AFTER a correctly sized
block is not a tail overrun: it is a length or pointer mismatch in what the caller passes at
`in2_layer_sliding:1776`. That is where to look next, and it is the same class of defect as the parity
divergence (a wrong pointer/stride produces wrong numbers quietly, then a token differs).

Instruments added: `IN2_NANSCAN=1` prints the first layer and pass where the hidden state goes
non-finite; the router reports a short selection under `IN2_DEBUG`.

## The NaN has a name: a relative-projection width that only coincides on the real model

`in2_layer_sliding:1776` calls

    in2_matvec_nt(ctx, &L->wrel, xn, n_tok, d, NH * DREL, rs_all)      /* DREL hardcoded 16 */

The authored tiny model stores `blk.0.attn_rel.weight` as `[64, 48]` — 3,072 floats, **12,288 bytes**, which
is exactly the block size valgrind reported. The call asks for `NH*DREL = 4*16 = 64` rows of `d = 64`, i.e.
4,096 floats out of a 3,072-float buffer: it over-reads 1,024 floats, and that tail is garbage. All 256
hidden values go non-finite at once, which is what a whole-buffer wipe looks like.

The real model hides this completely: 3*head_dim = 3*128 = 384 and NH*DREL = 24*16 = 384. The two agree by
coincidence. The authored model has 3*16 = 48 against 4*16 = 64, so a width that was never derived from the
tensor is exposed.

The fix is to take the width from the tensor (`dims[1]`) and `DREL = width / NH`, not from a constant that
happens to match one model. Until that lands, `IN2_NANSCAN=1` and the router's short-selection warning both
fire on this path, and the ids it emits (1 7 184 50 0 117) are wrong whenever it does.

### Fixed: the width is derived, and the NaN is gone

`DREL` is now `3*head_dim / NH` at both call sites (batch and single-token), with a stderr audit whenever the
width does not split evenly. Real model: 3*128/24 = 16, exactly as before, so nothing changes there. Authored
model: 3*16/4 = 12, so the projection writes and reads 48 floats where it used to read 64.

8 runs of `IN2_NO_KV=1` with `IN2_DEBUG=1 IN2_NANSCAN=1` after the fix: **NaN on 0 of 8** (was 4 of 6), and
7 of 8 identical ids `1 7 184 50 117 212`.

The eighth is a new, separate fault: `step 0 rc=-6` with no NaN warning and no NANSCAN line. It used to be
hidden behind the over-read. That is the next thing to find.

### The cache/recompute logit drift was the over-read too

The gate compared cached vs full-recompute logits and failed at 2e-4, then at 1e-4. Both were artifacts of the
same defect: the no-KV path was computing on 1,024 floats of garbage. After the relative-width fix, measured on
three pairs: **max|dlogit| = 0.000000, 0 id mismatches**.

One real subtlety remains, and the gate now encodes it: at 8 threads the two paths still differ by 1e-4, because
they partition the reduction differently. "The incremental path is bit-identical to full recompute" is a claim
about a fixed reduction order, so the parity comparison is pinned to one thread. Comparing at 8 would call
rounding a defect, which is the same mistake as the ids-only oracle in reverse.

Gate now: 10 passed, 0 failed.

## Three hypotheses measured, all three killed

After the relative-width fix the real model is bit-identical to before (pos 0-2 logits unchanged to 4 decimals),
so nothing in the parity table moved. That means the pos-1 divergence has a different cause, and the obvious
candidates have now been tested rather than reasoned about:

1. **Activation quantisation.** The kernel squeezes activations to int8 per 32-block when `fast_ty == 17`
   (wubu_inkling2_fwd.c:905). New switch `IN2_NO_ACTQ=1` disables only that, leaving the IQ2 dequant exact.
   Result: **bit-identical logits**. The branch does not fire on this model, so our own quantisation is not the
   gap.
2. **A broken slow path.** `IN2_NOFAST=1` does not produce different numbers, it produces **nothing**: every
   logit is the -1e30 sentinel and the margin is 0. The unquantised path is non-functional, so the fast path is
   the only working one -- worth knowing before anyone treats it as a fallback.
3. **One bad head or one bad route.** The q seam differs by max 0.02-0.08 across ALL 24 heads (norm ~44, so
   ~0.2% uniformly, head 10 worst at 0.080). Uniform across heads is not routing and not a single head's
   weights; f32 rounding is 1e-7 relative and IQ2 dequant is exact, so 0.2% is a *different computation*.

Next suspects, in order: the rmsnorm epsilon the engine uses versus the reference, and whether the relative
projection is applied before or after the normalisation at the q seam. Both are cheap to read off the two
implementations and neither needs a run of the 8.5 GB file.

## The epsilons differ in structure, not just in value

The reference uses TWO epsilons: `self.c.eps` (the model's `attention.layer_norm_rms_epsilon`) for attention
norms, and a hardcoded `RES_EPS = 1e-6` for the residual/message norms, commented as "transformers'
Inkling2UnweightedRMSNorm() default, not the config's" (ref/inkling2.py:70). The engine uses `cfg->rms_eps`
for every norm (wubu_inkling2_fwd.c:1466 and :2776).

So the structure is wrong -- the residual norms should be 1e-6 regardless of the config -- and that is worth
fixing. It is NOT the 0.2%, and the arithmetic says so: at norm ~44 over d=2304 the mean square is ~0.84, so
swapping 1e-5 for 1e-6 changes rsqrt(mean+eps) by about 1e-5 relative, i.e. 0.001%. Two orders of magnitude
short of what the q seam shows. A difference of 0.2% would need eps near 3e-3, which no part of this model
declares.

So the 0.2% is still unexplained and is now the only open item on the q seam. Candidates left: a scale applied
to one side of the projection (e.g. the 1/sqrt(C) or a gain that is folded into the weight layout in one
implementation and applied explicitly in the other -- line 161 of the reference mentions exactly this class of
layout difference: "folded in - as PR #32187's layout stores them; master's keeps both outside").

## f16 decode: three copies, one owner, no parity loss

Three implementations of f16 -> f32 existed -- tools/f16_oracle.c, src/gguf_reader.c, and a "local copy so we
don't depend on gguf_reader internals" in src/dequant_iq2_xxs.c. They all implemented the same integer rules
(exp+112, mant<<13, subnormal normalised to bit 10, exp 31 carrying the payload), so they agreed; but one of
them looped up to ten shifts per subnormal where clz does it in one. Identical numbers, slower.

Both readers now call include/wubu_f16_bits.h. Verified the way the user asked -- pure speed, no parity loss:

    real model, in2_logits, 3 tokens, before and after the consolidation:
      pos 0  220:24.3566  150058:21.6835  150593:21.2458   margin 2.6731
      pos 1  152652:26.1082  149879:25.8654  357:24.9734    margin 0.2428
      pos 2  220:25.6840  149876:25.5067  161847:24.0753    margin 0.1772
    identical to the last printed digit.

The subnormal identity is worth stating because it is what makes the consolidation safe:
`113 - (10 - p) == 103 + p`, so the clz form and the loop form are the same number, not merely close.

### A caveat on the layer dumps

IN2_DUMP_LAYERS writes ONE row per layer (ND = d = 2304) while the reference dump carries all six tokens
(6, 2304), so a naive comparison aligns engine row 0 against reference token 0 and reports nonsense:
blk.0.attn_out showed relmean 4.2 that way, while blk.0.out happened to match at 6.4e-3. Neither number is
usable until the token index is pinned. The dump needs to write n_tok*d, or the comparison needs the row index
stated. Not a divergence finding -- a measurement defect, recorded so nobody quotes those two numbers.

### Layer-wise, correctly aligned: the gap is born in layer 0

IN2_DUMP_LAYERS writes d floats, not n_tok*d, because the engine is called once per token -- so each dump holds
the LAST token only. The reference dump carries six tokens. Correct pairing is therefore engine row <->
reference token 2, and with the loop the reference's blk.N.out is the FINAL visit of stored layer N, not the
first, so only the last pass is comparable (pass 0 pairs a first-visit state against a last-visit state and
shows >100% nonsense -- not a divergence, a mispairing).

Aligned this way, on the real model:

    layer  pass   max|d|     rel
      0     2     0.059     1.5e-2
      1     2     0.077     1.2e-2
      2     2     0.107     1.1e-2
      3     2     0.206     1.2e-2
      4     2     0.191     1.0e-2
      5     2     0.654     1.0e-2

The relative difference is already ~1e-2 at LAYER 0 and stays flat. That is the important shape: the divergence
is not accumulated over 48 visits, it is born in the first layer and then carried. So the search space is one
layer's arithmetic, not the loop structure, and the 0.2% at the q seam is an early, partially-cancelled view of
the same 1% at the layer output.

### Bisected into layer 0: the gap is in the first query projection

With IN2_DUMP_QLAYER=0 (the dump used to be hardcoded to layer 1, which is exactly the layer that could not
answer this question):

    layer 0 q: max|d| 0.055356  mean 0.006905  rel 1.62e-2
               norms 32.6142 (engine) / 32.6167 (reference)   -- 8e-5 relative

The coordinates differ by 1.6% while the NORM matches to 8e-5. A scale error cannot do that; a wrong magnitude
is a wrong norm. Preserved norm with differing coordinates is the signature of an orthogonal or per-coordinate
modification, not of a scalar that is off.

Both implementations apply the same shape of transform at this seam -- multiply by the learned attn_q_clip, then
L2-clip per head (reference line 238: l2clip(q * attn_q_clip, c.qk_clip)) -- so the seam is comparable and the
difference is arithmetic, not ordering.

The one value that is asymmetric: the engine hardcodes the threshold as 22.6274166f (wubu_inkling2_fwd.c:1663
for q, :1732 for k) while the reference reads c.qk_clip from the model's metadata. At the measured norms the
clip is a no-op either way (per-head norms are ~6.6 against a 22.6 threshold), so the threshold is NOT the
explanation -- but it should be read from the file regardless, and that is a one-line change to check before the
next hypothesis.

Next: compare the q_clip scale tensor (attn_q_clip.weight) row by row against the reference's copy, since a
per-head scale that is right on average and wrong per head is precisely what produces this signature.

### The q_clip scale is not the cause either

Checked rather than assumed: the engine resolves `attn_q_clip.weight` by that name (wubu_inkling2_load.c:96) and
the published file stores it as `dims=[128,24] type=0` -- head_dim by n_head, f32, head-major, which is exactly
the `scale[h*dim + d]` indexing in2_l2_clip uses. So the per-head scale hypothesis is dead: the tensor is the
right one, in the right order, with the right shape.

That leaves the 1.6%-with-matching-norm result unexplained, and the honest next question is not another
arithmetic guess but a MEASUREMENT question: whether the engine's `q` dump and the reference's `blk.0.q` are the
same quantity. The dump sits after the per-token clip (wubu_inkling2_fwd.c:1663 then :1667), and if the reference
records its seam one operation earlier or later -- before the scale, or after the conv -- the comparison is of
two different vectors that happen to have similar norms, which would produce exactly this signature.

Cheapest disambiguation, no 8.5 GB run needed: dump the pre-clip q as well (one extra fwrite at :1663) and see
which of the two matches the reference. If neither does, it is arithmetic; if one does, the seam was mispaired
and every "divergence" measured at this seam so far is suspect.

## Correcting my own report: endian was added but never used, and "speed" was unmeasured

Three claims were made and two were not earned.

**Parity.** Earned. f16->f32 widening assembles the same value, so it cannot lose parity; loss exists only in the
narrowing direction, where rounding is a property of the format. Verified bit-identical logits after every change
to these paths.

**Endian.** NOT earned, and the user was right to call it. The shipped helper `wubu_f16_from_bytes(p, big_endian)`
was used NOWHERE -- a dead API -- while the readers loaded scale factors with `memcpy(&d_bits, block, 2)`, which
is host-endian: correct on x86 by coincidence, silently reversed on a big-endian target. GGUF's scale factors are
little-endian by specification, so the order must be stated, not inherited. 22 sites rewired to
`wubu_f16_from_bytes(ptr, 0)`. Verified: real model, 3 tokens, logits identical to the last printed digit, gate
10/10.

**Speed.** Asserted, not measured. Now measured (tools/f16_bench.c, 2^22 values, synthetic half-random bits):

    clz form   0.793 ns/value
    loop form  1.203 ns/value
    ratio      1.52x

Caveat stated rather than buried: the synthetic distribution is half random bit patterns, which maximises
subnormals and is the loop form's worst case. On real weight scales -- almost all normal -- the two forms
converge, because the normal path is identical in both and costs two shifts and an add. The 1.52x is a floor for
adversarial data, not a typical speedup, and it says nothing about F16C, which converts eight values per
instruction and beats both.

### Correction: the q signature is per-coordinate noise, not a rotation

I called the layer-0 q difference "orthogonal" because the norm matched while coordinates differed. The seam test
says that was the wrong reading:

    pre-clip  q: max|d| 2.123  mean 0.246  rel 5.8e-1  cos 0.9531   <- not the reference's seam
    post-clip q: max|d| 0.0554 mean 0.0069 rel 1.6e-2  cos 0.9998761

So the post-clip seam IS the comparable one (pre-clip differs 20x more, and is not what the reference records).
And at that seam the vectors are nearly PARALLEL: cos 0.999876, about 0.9 degrees apart.

Independent per-coordinate noise does exactly that -- it leaves the length and the direction almost untouched while
moving every component, and it inflates the norm by only ~(1 + sigma^2/2), which is the 8e-5 already measured. A
rotation would have shown a large angle at constant norm. So the signature is small relative error spread evenly
over the coordinates, and the prime suspect is the dequantisation of the projection weight itself: blk.0.attn_q is
ggml type 14, and the engine and the reference each dequantise it independently. A 1.6% per-coordinate difference
is far too large for f32 accumulation (1e-7 per product) and far too uniform for one bad block.

Next test, and it needs no full model run: dequantise ONE tensor (blk.0.attn_q.weight) through both paths and
compare element by element. If they differ by ~1.6%, the parity gap is our dequantiser, not the forward pass.

### Dequantisation exonerated: bit-identical on 7 million elements

Compared the engine's dequantiser against the reference's on the exact tensor under suspicion:

    blk.0.attn_q.weight  Q6_K  7,077,888 elements
    identical True   max|d| 0   mean|d| 0
    eng[0:4] 0.00343806 0.01146019 -0.0126062 0.01489824
    ref[0:4] 0.00343806 0.01146019 -0.0126062 0.01489824

So the weights are the same floats, and a 1.6% difference in q = clip(wq . xn) cannot come from the weights. It
comes from xn: the attention-normed input, i.e. rmsnorm(embedding row) -- or from the accumulation itself, which
f32 would put at ~1e-7 per product, not 1e-2.

Tooling note: gguf-python cannot read this file at all (it rejects ggml type 42 present elsewhere in it), so the
reference side comes from Maya's own loader (ref/load.py, GGUFFile), which tolerates it. Worth knowing before
anything else here is measured with the wrong library.

### Everything inside q is exonerated except the scale application

Three inputs checked independently, all correct:

    xn  (emb -> rms(token_embd_norm) -> rms(blk.0.attn_norm)): max|d| 3e-5, norms 39.9201 / 39.9199
    wq  (blk.0.attn_q.weight, Q6_K, 7,077,888 elements):      identical, max|d| 0
    clip (per-head norms 3.26..9.91 against 22.627):          INACTIVE on both sides

So q = clip(wq . xn) reduces to a plain matvec and a per-head scale, and the clip cannot contribute. Two dump facts
pin the remaining difference to the scale application:

    engine PRE  (raw wq . xn, before in2_l2_clip does its scale+clip): differs from (W.xn)*qcl by 2.12
    engine POST (after the clip call):                                  differs from the reference's q by 0.0554

The pre-clip file holds the UNSCALED product -- in2_l2_clip applies the learned scale internally, so "pre" means
before both. That is why it differs from a hand-computed (W.xn)*qcl by 2.12 and the post one by only 0.055: the
scale is doing most of the work, and the residual 0.055 (1.6% on values around 9.9) is what is left afterwards.

Next and now unambiguous: print the per-head scale the engine actually applies and compare it with
attn_q_clip.weight from the file. Two candidates -- a different tensor resolved into L->q_clip, or a wrong stride
-- both of which leave xn, weights and clip logic innocent.

### Verdict on the first projection: the ENGINE is the outlier, not the reference

Every factor of q was checked against the file and found correct -- xn 3e-5, wq bit-identical, applied scale
exactly attn_q_clip (max|ratio - qcl| = 0, and the transposed reading is wrong by mean 0.254, so the stride is
right too). An independent float64 reconstruction of (W.xn)*qcl then settles the question:

    engine vs mine : max|d| 0.055359  cos 0.99987604
    engine vs ref  : max|d| 0.055356  cos 0.99987608
    mine   vs ref  : max|d| 0.000014  cos 1.00000012

My computation, built from the same file, matches the REFERENCE to 1.4e-5 and differs from the engine by 0.055.
So the reference is reproducing the arithmetic and the engine is not, with identical inputs proven three ways.

The defect is therefore in the engine's own Q6_K matvec, and 1.6% is two orders too large for f32 rounding
(1e-7/product) or for f32-vs-f64 accumulation. That leaves an approximation rather than arithmetic: an activation
squeezed to fewer bits before the dot product is the only mechanism in this codebase that produces errors of that
size. IN2_NO_ACTQ covers the fast_ty==17 path only and type 14 is Q6_K, so the next question is whether a second
activation-quantisation path exists for the IQ/QK families.

### Cause found: the kernel quantises ACTIVATIONS, for every weight type

wubu_inkling2_fwd.c:985-1002, in2_matvec_nt_impl's kernel branch:

    const int q8_0_act = (ty == 8 || ty == 40 || ty == 42);
    const size_t ablk = q8_0_act ? sizeof(in2_q8_0_blk) : sizeof(in2_q8k_blk);
    ...
    void *act = malloc(ablk * nab * nt);

blk.0.attn_q is type 14 (Q6_K), so q8_0_act is false and the activation block is Q8_K: int8 with per-256 block
scales. The dot product is therefore computed against an 8-bit copy of xn, not xn.

That closes the case the measurements opened. xn verified to 3e-5, weights bit-identical over 7 million elements,
scale exactly the file's tensor, and an independent float64 reconstruction matching the REFERENCE to 1.4e-5: every
input correct and a 1.6% error in the output, which is exactly what an 8-bit activation costs. Not rounding, not
eps, not routing, not a bad tensor, not the dequantiser -- an approximation in the kernel, applied by default, on
a path a parity claim was being made against.

Also worth stating: IN2_NO_ACTQ *sounds* like it disables this and does not. It gates only the fast_ty==17
int8 path inside the kernel; the Q8_K activation blocks two lines above are unconditional. That is a naming trap
of my own making from this session, and IN2_NOFAST remains the only way to avoid the approximation -- while
returning sentinel logits because the float fallback is broken.

Next: give the fallback an honest exact lane (dequant to float, dot in float) and make IN2_NOFAST produce numbers.
A gate cannot compare against a reference through an approximation it cannot switch off.

## Correction that matters: the weights proof measured the wrong function

Two readers exist, and I conflated them.

    gguf_read_tensor_f32   -> per-type dequantize_*_row   (used by my comparison tool)
    wubu_inkling2_read_f32 -> gguf_dequantize            (used by in2_tensor_to_f32, i.e. by the engine)

Measured on blk.0.attn_q.weight (type 14), same file:

    in2_tensor_to_f32 vs gguf_read_tensor_f32:  identical False
                                                max|d| 220,672,000
                                                zeros 4,876,474 of 7,077,888 (69%)

and on output.weight (type 23): in2_tensor_to_f32 yields 768 NaN on top of that, while gguf_read_tensor_f32 is
clean. Cache disabled makes no difference, so this is not the DQ cache.

So "the weights are bit-identical to the reference, max|d| 0" was TRUE of gguf_read_tensor_f32 and FALSE of the
path the engine runs. It is retracted as evidence about the engine: it proves the FILE is read correctly by one
reader, not that the engine reads it correctly. That is the difference between a green test and a meaningful one,
and it is the same mistake as the ids-only gate earlier in this session.

Two separate defects are now in view, and they explain different symptoms:
1. DEFAULT path: Q8_K int8 activation quantisation in the kernel (wubu_inkling2_fwd.c:985-1002) -> the measured
   1.6% at layer 0 q, with xn and the scale verified independently.
2. FALLBACK path: gguf_dequantize (the switch at gguf_reader.c:~1540) returns garbage for these K/IQ types ->
   IN2_NOFAST produces NaN logits and is unusable as the exact lane.

The next test is exactly one comparison: run gguf_dequantize and dequantize_*_row on the SAME 256-element block and
find the first element that differs. 69% zeros means it writes a fraction of what it should.

## Un-retraction: the reader is fine; my tool was wrong

The previous entry said the engine's reader returns garbage. That was my measurement tool, not the engine.

The tool built a wubu_in2_tensor_t by hand and left `file_offset = 0`, while the loader computes
`file_offset = base + ti->data_offset` (wubu_inkling2_load.c:34). So it dequantised bytes from the START OF THE
FILE and called that a tensor. Rebuilt properly -- raw bytes through gguf_read_raw_tensor, then gguf_dequantize,
which is exactly what wubu_inkling2_read_f32 does:

    blk.0.attn_q.weight type 14, 7,077,888 elems
    identical True   max|d| 0.0

So both readers agree, and "the weights are bit-identical to the reference" stands. The rule this makes concrete:
when a hand-built struct is passed to a function that expects a fully-populated one, a zero field is not a default,
it is a wrong address -- and the resulting garbage looks exactly like a bug in the callee.

What remains true and unexplained:
- the 1.6% at layer-0 q, caused by Q8_K int8 activation quantisation in the kernel;
- IN2_NOFAST's NaN logits, whose cause is NOT this reader.

## The gap, quantified: Q8_K activations cost exactly the divergence measured

Took the engine's own xn for the layer-0 query (dumped) and ran it through the kernel's activation quantiser, then
back to float:

    n=2304  rmse=0.013715  rel_rms=1.6491e-02  max|d|=0.034397  |x|rms=0.831668

Compare with what the forward actually diverges by at that seam:

    engine vs reference q, layer 0:  rel 1.62e-2

1.6491e-02 against 1.62e-2. The activation quantisation error IS the divergence -- same quantity, not a
correlation. The whole parity question on this model reduces to one design decision: the kernel dots int8
activations against the weights to make the matvec cheap, and a float64 reference does not.

That also settles what a fair gate looks like. Comparing an int8-activation kernel against a float64 reference and
demanding 1e-5 was never going to pass, and no amount of layer-by-layer bisection would have changed it. Either the
reference is quantised the same way, or the kernel gets an exact lane and the comparison is made there.

Status of the exact lane: IN2_NOFAST is the intended escape and returns NaN logits, cause still unknown and now the
only blocker for a parity gate that measures semantics rather than quantisation.

## Where the NOFAST NaN is NOT

Chased through four instruments, each ruling something out:

1. tiny model + IN2_NOFAST: works, ids `1 7 184 50 117 212` -- so the float path itself is sound.
2. head tensor (output.weight, type 23, 463,159,296 elems) through the engine's exact path
   (gguf_read_raw_tensor + gguf_dequantize): nan=0, zero=0.
3. IN2_NANSCAN on the real model: layer 0 pass 0 already 2304/2304 non-finite -- so the failure is in the first
   layer, not accumulated.
4. New IN2_DQNAN instrument (names any tensor whose materialised floats contain non-finite values):
   ZERO hits across a full run.

So every buffer handed to the arithmetic is finite, the file is clean through both readers, and the tiny model
computes correctly through the same path. The NaN is therefore produced BY the arithmetic or the call geometry --
most likely a dimension mismatch on a quantised family whose fallback path is only exercised on the real model
(f32-only tiny model cannot reach it).

Next instrument, and it is the one that names the call: log the first in2_matvec whose output contains a non-finite
value, with tensor name, n_in, n_out and type. That is where the search closes.

## The NOFAST NaN is born INSIDE layer 0's attention

IN2_MVNAN logs the first matrix product whose output contains a non-finite value:

    MVNAN blk.1.attn_q.weight   type=14 n_in=2304 n_out=3072 tok=0 bad=3072 first=0
    MVNAN blk.1.attn_k.weight   type=8  n_in=2304 n_out=1024 ...
    (329 such lines)

The FIRST is blk.1 -- layer 0's own projections (attn_q, attn_k, attn_v, attn_rel, sink, gate) all produced finite
output. So the NaN is not in any matrix product and not in any tensor (IN2_DQNAN finds nothing); it is produced
between layer 0's last matvec and layer 1's first, i.e. inside layer 0's attention: the relative-bias table, the
softmax over alpha, the short conv, the clip/norm, or the post-conv.

That is a bounded list of about six operations rather than a search over the whole model, and every one of them is
in the non-matvec half of in2_layer_sliding -- the half this session has not instrumented yet.

Instrument for the next run: NANSCAN the intermediate buffers of layer 0 in order (bias table, alpha, logits,
attn_out, post-conv) and the first one that goes non-finite is the operation.

## The NaN starts at layer 0's FIRST projection, and MVNAN could not see it

Ordered NANSTEP scans of the non-matvec intermediates:

    NANSTEP rs_all  bad=384  first=0     <- the whole rel-state buffer
    NANSTEP sink    bad=24   first=0
    NANSTEP bias    bad=24576 first=0

rs_all is filled by in2_matvec_nt(&L->wrel, xn, ...) and then clipped. It is already entirely NaN at the first
scan point of layer 0, so the failure is at the FIRST matvec of the layer, not in the attention loop.

That also means MVNAN's clean report for layer 0 was a blind spot, not evidence: MVNAN instruments the exact
fallback's in2_matvec, and this call never reached it. So wrel goes NaN through a lane that is neither the
instrumented fallback nor covered by IN2_DQNAN (which only inspects buffers materialised by in2_tensor_to_f32).
The borrow path and any per-type kernel selected inside in2_matvec_nt_impl are the remaining candidates, and both
are upstream of the two instruments already in place.

Next instrument, and it closes this: log at the TOP of in2_matvec_nt (before any lane is chosen) the tensor name,
type, n_in, n_out, plus whether the output contains non-finite values after the call -- that covers every lane
including borrow, kernel and GPU, which is where the previous two instruments stopped.

## The contradiction: finite in, NaN out, across ONE call

NTMAN (dispatcher, every lane) versus NANSTEP (buffer scan), both on the real model with IN2_NOFAST:

    NTMAN  blk.0.attn_rel.weight type=8 nt=1 n_in=2304 n_out=384 -> no NaN reported
    NANSTEP rs_all bad=384 first=0                                -> entirely NaN

Between those two points in in2_layer_sliding there is exactly one operation:

    for (int t = 0; t < n_tok; ++t) in2_l2_clip(rs_all + t*NH*DREL, rcl, NH, DREL, 8.0f);

And the scale it consumes is clean in the file: blk.0.attn_rel_clip.weight, type 0, 384 elements, nan 0,
range -1.43 .. 4.53.

Finite data multiplied by a finite scale and clamped to a unit norm cannot produce NaN. So exactly two
possibilities remain, and both are testable without another model run:

  a) the rcl buffer the ENGINE hands to the clip is not the file's tensor (borrow path, wrong key/offset), or
  b) in2_l2_clip writes outside its rows -- NH*DREL with DREL derived as 3*head_dim/NH, which is 16 here but
     was a hardcoded 16 before this session, so an allocation and a walk that disagree by a stride would show up
     exactly as "finite in, NaN out".

That is where the next instrument goes: dump the pointer/values the clip receives, and its bounds.

## Correction of my own reading: layer 0's clips are clean

NANSTEP only prints when a buffer is bad, and its tags carry no layer index, so the first "rs_all bad=384" line was
NOT layer 0. CLIPTRACE (which reports both the input and the output count, in execution order) settles it:

    nh=24 dim=128 thr=22.6274  bad_in=0    bad_out=0     <- layer 0 q clip
    nh=8  dim=128 thr=22.6274  bad_in=0    bad_out=0     <- layer 0 k clip
    nh=24 dim=16  thr=8        bad_in=0    bad_out=0     <- layer 0 REL clip
    nh=24 dim=128 thr=22.6274  bad_in=3072 bad_out=3072  <- the NEXT layer, input already NaN

So every clip in layer 0 is clean, the rel clip is innocent, and the first dirty input anywhere is the q clip of the
FOLLOWING layer. The NaN is therefore produced between layer 0's last clip and the next layer's first projection --
i.e. in layer 0's attention proper: the bias table, the softmax over alpha, attn_out, or the post-conv.

That is the same conclusion MVNAN pointed at (first bad matvec = blk.1.attn_q), reached this time from the clip side,
with layer 0's own projections and all three of its clips verified clean.

Lesson recorded because it cost a turn: a scan that prints only failures cannot establish WHERE the first failure is
unless it carries the position it is reporting on.

## Layer 0's attention is clean; the NaN is in its post-attention half

ATTNTRACE, now carrying the layer index:

    ATTNTRACE il=1 t=0 h=0 n_key=1 bad_logits=1 bad_alpha=1 maxlogit=-1e+30
    (975 lines, all il >= 1)

The first bad attention logits are in layer 1, and no il=0 line exists at all. With MVNAN's first bad matvec also
being blk.1.attn_q, both instruments agree: layer 0's OUTPUT is already NaN, while everything inside layer 0 up to
attn_out is verified clean -- q/k/v/rel projections, all three clips, the softmax, and attn_out itself.

So the NaN is produced in layer 0's post-attention half, in this order:
  sigmoid(attn_gate(xn)) * attn_out  ->  attn_output projection  ->  residual  ->  ffn norm  ->  MoE  ->  conv  ->
  loop control gates  ->  h

MVNAN cannot see the MoE: its expert path goes through in2_dequant_slice, not through the fallback's in2_matvec, so
the MoE has never been instrumented in this hunt. That is the largest uninstrumented block left, and the only one in
layer 0 that slices quantised tensors by element offset.

Next instrument: scan the MoE's output buffer and in2_dequant_slice's return code per expert in layer 0. An
elem_off that is not a multiple of the type's block size returns ERR_SHAPE, and a caller that ignores it computes on
an uninitialised buffer -- finite in, NaN out, first layer, no NaN in any file.

## FOUND IT: the MoE returns success and NaN

    MOENAN il=0 rc=0 bad_in=0    bad_out=2304 of 2304
    MOENAN il=1 rc=0 bad_in=2304 bad_out=2304 of 2304

Layer 0: the MoE's INPUT is entirely finite, its return code is 0, and its OUTPUT is entirely NaN. That is the
origin of the whole chain -- the layer-1 projections, clips and attention that were all seen going NaN downstream
are consequences, and layer 0's attention was clean because it genuinely is clean.

The MoE is also the one block in layer 0's post-attention half that no earlier instrument covered: MVNAN watches the
fallback's in2_matvec, NTMAN the dispatcher's in2_matvec_nt, DQNAN the materialised tensors -- and the expert path
reaches none of them because it slices quantised tensors with in2_dequant_slice.

Two things follow, and the second is a defect in its own right:
  1. the expert path (in2_dequant_slice + the per-expert dot) produces NaN for this model under IN2_NOFAST;
  2. it reports WUBU_INKLING2_OK while doing so, so no caller can detect it. A function that returns success on NaN
     is the reason this took so many instruments to find -- every layer above it looked like the first failure.

in2_dequant_slice returns ERR_SHAPE when elem_off is not a multiple of 64, and ERR_UNKNOWN_TYPE when gguf_raw_size
returns <= 0 for the type or count. A caller that ignores that return computes on an uninitialised buffer: finite in,
NaN out, rc=0. Expert tensors are type 42 (Q2_0, block 64) or the K/IQ families, and the offset arithmetic is the
prime suspect.

## The NaN comes from MoE lane 3, and the lane checks its callees

MOENAN, now reporting which of the five MoE implementations ran:

    MOENAN il=0 rc=0 bad_out=2304 bad_in=0 of 2304 paths=0/0/7/0/0

The counter is in2_moe_path[3] -- the threaded/batched expert lane at :2596. Seven calls in layer 0, rc=0, every
output NaN. Lane 5 (the fused one at :2656, whose dequant return IS checked) never ran, which is why the earlier
reading of that code found nothing wrong with it.

Lane 3 also checks its callees: in2_matvec_quant(...) != WUBU_INKLING2_OK sets bad = 1, then rc = ERR_IO. So the
call did NOT report failure -- the callee returned success while writing NaN. Two candidates remain inside the lane:

  a) in2_matvec_quant's status contract: it returns OK for a case it cannot actually compute (an unsupported type /
     block size for the batched form), leaving the destination buffer untouched or uninitialised;
  b) the batched gate_up path's act_stride: the comment at :2570 states down is still per-expert for exactly this
     reason, so a stride that does not match what the batched entry expects reads across expert boundaries.

Either way the failure is silent, and that is the same class as every other defect in this hunt: a success code over
an unusable buffer.

## in2_matvec_quant is honest; the fault is the lane's batched gate_up stage

Read every return path of in2_matvec_quant_impl (:726-942):

  - n_in/n_out <= 0            -> ERR_IO
  - f16 lane taken             -> OK (and it wrote y)
  - row buffer alloc failed    -> ERR_IO
  - per-row kernel (Q2_0/IQ2)  -> y[o] written, continue
  - in2_dequant_slice fails    -> ERR_IO (frees and returns)
  - scalar double-accumulate   -> y[o] = ... for every o
  - end                        -> OK

There is no path that returns OK without writing y. So candidate (a) is dead: the callee does not lie.

That leaves (b) inside lane 3 itself: the batched gate_up stage. The code already concedes the gap in its own comment
(:2570) -- "down still goes per expert: its activation differs per expert, so batching it needs an act_stride the
entry does not have yet". If gate_up is fed an act_stride that does not match what the batched entry walks, each
expert reads its neighbours' activations, and for the LAST experts that read runs past the buffer: finite in,
rc=OK, NaN out, in the first layer. Exactly the measured signature.

Next: scan lane 3's gate_up output buffer per expert (before the down stage) and print the first expert with a
non-finite value. That distinguishes "the batched gate_up is wrong" from "the down stage is" in one run.

## Endian sweep, completed (and what it does not fix)

The earlier sweep covered gguf_reader.c and dequant_iq2_xxs.c and stopped. Six more multi-byte reads were still
taking the host's byte order:

    wubu_dequant_fp4.c:137,173,193,218   memcpy(&d_bits, blk, 2)          -> wubu_f16_from_bytes(blk, 0)
    wubu_iq_c11.c:68-70                 u16/u32/u64 via memcpy           -> explicit little-endian assembly

Those two files matter more than the count suggests: wubu_iq_c11.c's u16/u32/u64 read the GRID INDICES that the
IQ2/IQ3/Q2_0 kernels use, which is the expert path, and wubu_dequant_fp4.c carries the f16 block scales. On a
big-endian target the old forms return plausible nonsense rather than crashing, which is the worst failure mode a
decoder can have.

Verified after the change: real model, 3 tokens, logits identical to the last printed digit
(220:24.3566 / 152652:26.1082, 149879:25.8654 / 220:25.6840, 149876:25.5067). Identical is the CORRECT outcome: on
a little-endian host an explicit little-endian read must produce exactly the same values as memcpy. A difference
would have meant the rewrite was wrong.

What this does NOT fix, stated plainly so it is not mistaken for progress on parity:
  - it cannot be the cause of the 1.6% gap or of the MoE NaN on x86, because it changes no numbers there;
  - the Q8_K activation quantisation (1.6491e-2) is still the measured divergence;
  - MoE lane 3 still returns rc=0 with an all-NaN output.

It removes one whole class from the search: after this, any remaining endian defect must be in code that assembles
bytes by hand, and there is none left in the decode path.

## gate_up is clean too; the NaN is in the per-expert stage or the router weights

GYNAN scans the batched gate_up output at lane 3 entry:

    MOENAN il=0 rc=0 bad_out=2304 bad_in=0 of 2304 paths=0/0/8/0/0
    (no GYNAN line at all)

So gy is entirely finite, and path 2 (the GPU batch) never ran -- the CPU batched kernel produced clean gate_up
values. That exonerates the batched stage, which was the previous suspect, and leaves only what happens after it in
lane 3:

    gk[i] = gy[...] * gsc          <- finite * gsc
    in2_expert_act(gk, gk+DFF, DFF, ak)
    in2_matvec_quant(down, ak, d, DFF, ok)   <- checked, and honest on every path
    out[t*d+i] += w[k] * ok[i] * dsc

Two scalars enter that arithmetic from outside: w[k] (the router weight) and dsc (the expert scale). The router is
the component that USED to build a NaN here -- it was the segfault site earlier in this session, where a NaN made
every comparison false. So w[k] being NaN is not a new hypothesis but the same one returning at the next level.

Next scan, and it is the last one this needs: print w[] and dsc[] at lane 3 entry. Finite w and dsc with finite gk
and an honest down matvec would leave expert_act as the only possibility.

## Lane 3, reduced to one unscanned buffer

Every value and callee in the per-expert block has now been measured or read:

    gy        finite (GYNAN silent)
    w[k]      finite (WNAN silent)
    dsc, gsc  finite (WNAN silent)
    gk        = gy * gsc, finite
    expert_act  NaN-free for finite input by inspection: softcap(g,4)*sigmoid(g)*softcap(up,25), all saturating
    in2_try_f16 DECLINES here (elem_off != 0 for every expert), so the honest dequant path runs
    in2_matvec_quant  honest on all seven of its return paths (read and verified)

Yet out[] ends up 2304/2304 NaN with rc=0. The only buffer in the block that has never been scanned is `ok` -- the
down projection's destination -- and the only remaining way to produce all-NaN from finite contributions is that `ok`
already holds NaN, or that `out[]` is read-modify-written without being zeroed for its token (out += x on
uninitialised memory is NaN regardless of how good x is).

Next, and it is two lines: scan `ok` immediately after the down call, and check whether `out` is calloc'd or free'd
malloc for this token. Those are the last two candidates in this lane.

## The destination is zeroed, so `ok` is the NaN -- and the down kernel is type 42

moeout is calloc'd (wubu_inkling2_fwd.c:2035), so out[] starts at zero and `out += finite` cannot produce NaN. That
removes the last alternative and forces the conclusion:

    ok[] -- the down projection's output -- already holds NaN when in2_matvec_quant returns.

in2_matvec_quant is honest on every return path, so the NaN is written by the dot itself. The expert `down` tensors
are type 42 (Q2_0), and the kernel branch for that type is a hand-written AVX2 routine:

    if (fast_ty == 42) dot_row_q2_0(rawrow, x, n_in, &y[o]);

So the suspect is dot_row_q2_0: it writes y[o] unconditionally, so its status contract cannot catch it, and a NaN out
of a 2-bit unpack is exactly the shape of the IQ2/IQ3 kernel bugs already fixed in this tree.

There is already a harness for this: tools/dot_test.c compares a row kernel against dequantise-then-dot (it is where
the "12.64x, worst relative error 5.9e-08" measurement came from). Its sweep was on random block sets, not on the
model's real expert data, which is how a NaN on real blocks survived it.

Next: run dot_test's comparison over the ACTUAL first block of an expert `down` tensor from this model, and check for
non-finite output. A NaN there ends the hunt with a one-kernel fix; a clean result moves the question back to a
stride, and the instrument list for that is already written down.

## Falsified by its own instrument: the type-42 kernel is clean on real data

Q2CHECK was placed exactly where a row kernel's value can first be inspected (they write y[o] unconditionally, so
nothing else can catch a bad one), reporting the row, the offset, and whether the activation or the row bytes are to
blame:

    count=0

Not one non-finite output. So the previous section's conclusion -- "ok[] holds the NaN, so the dot wrote it" -- is
WRONG, and it was wrong for the reason this session keeps rediscovering: it was inferred by elimination from
instruments that do not watch the buffer in question, not measured on it.

What is now established by measurement, in lane 3, at layer 0:
    gy finite  |  w[] finite  |  dsc, gsc finite  |  expert_act NaN-free by inspection
    every row-kernel output finite (Q2CHECK, on the model's own blocks)
    moeout is calloc'd, so the accumulation starts from zero

That combination cannot yield NaN by arithmetic. A NaN therefore has to be WRITTEN from somewhere the scan does not
cover, and there is exactly one buffer left whose contents are never read before use: `ok`, which in lane 3 is a
malloc'd per-expert buffer. If the down call writes fewer than d values into it, the tail keeps whatever the allocator
had, and `out += w*ok*dsc` pulls it into every output element.

The test that distinguishes these is a sentinel, not another scan of the inputs: memset `ok` to a recognisable finite
value (e.g. 1e30f) before the call and report any index still holding it afterwards. An untouched tail names the
exact bug; a fully-written buffer sends the question back to the stride arithmetic with the input side already
excluded.

## calloc did not fix it -- so the finite/finite evidence must be about a different array

The sentinel question was answered by construction: lane 3's ok points into a malloc'd CH*TOPK*d buffer whose slabs are
written before they are read. Zeroing that buffer changed nothing:

    MOENAN il=0 rc=0 bad_out=2304 bad_in=0 of 2304 paths=0/0/8/0/0   (identical to before)

So the NaN is not allocator garbage -- it is produced by the arithmetic, on operands that my instruments report as
finite. Finite * finite * finite cannot be NaN, and adding a finite term to zero cannot be NaN. One of the three
"finite" claims must therefore be about a DIFFERENT object than the code consumes, and the file makes that easy to do:
in2_moe has `wt` next to the router's `w`, `ok` as both a local name and a pointer into `eo`, and lane 3 reads
`w[k]`, `ok[i]`, `dsc`, `gsc` through names that are also used elsewhere in the function.

The instrument for that is pointer identity, not values: print the ADDRESS of x, out, w, ds, gs and gy in in2_moe's
entry and again inside lane 3, and print the address of the buffer MOENAN scans in the caller. If any pair differs,
the scan was reporting on an array nobody used, and the whole elimination chain above it needs re-reading with the
right addresses.

That is the correct next step and it is cheap: one run, six addresses, no arithmetic.

## YNAN: the first instrument that covers every branch -- and it changes the picture

Q2CHECK sat on the row-kernel branch. This model's expert tensors resolve to ty=-1 (raw size unknown), so that branch
is never taken and the check was silent BY ABSENCE, not by measurement -- the third time in this hunt that a clean
scan turned out to be an un-executed or out-of-scope one.

YNAN scans the callee's whole output at function exit, whichever path produced it:

    YNAN t=blk.0.ffn_gate_up_exps.weight ty=-1 off=525533184 n_out=2304 n_in=2304 bad=2 first=2146 y0=nan

Three things follow, and all of them contradict what the previous instruments implied:
  1. ty=-1, so the row-kernel branch (Q2CHECK's home) is never used for these tensors;
  2. bad is 1, 2, 6 out of 2304 -- a handful of ROWS, not a whole-buffer fill;
  3. the bad indices cluster at the END of the row range (2146..2221 of 2304) at large offsets (525533184).

A handful of rows at the top of the index range, at large element offsets, is the signature of an OFF-BY-N in the row
addressing -- the last few rows reading past the region the dequantiser is allowed to touch -- rather than of a broken
kernel. The dequantiser is not being given, or is not honouring, the row's real byte range for high o.

That is where the endian question returns: a reversed or mis-scaled raw size makes the LAST rows of a tensor the ones
that fall outside, which is why random-block kernel tests (tools/dot_test.c, 5.9e-08) could never see it.

Next, and it is data-only: dequantise those exact rows with the existing dqtool and compare against the dequantiser's
own output for the same offset. If the file blocks are clean and the decoded rows are NaN, the row range is wrong; if
the file blocks themselves carry NaN scales, the quantiser that produced the file is indicted instead.

## THE TENSOR IS IQ1_S (type 19), NOT Q2_0 -- and the decoder invents the NaN

YNAN with the byte dump settles it:

    YNAN t=blk.0.ffn_gate_up_exps.weight ty=-1 off=127401984 n_out=2304 n_in=2304 bad=1 first=2271
    YNANBYTES ty=19 row_off=132634368 byte_off=25905150 raw=e8db 8116 5404 81a5

ty=19 is GGML_TYPE_IQ1_S. Every earlier statement that the expert tensors are type 42 (Q2_0) was wrong, and that
error sent three instruments to guard a branch this model never takes: dot_row_q2_0 and Q2CHECK were both aimed at
code that does not run for these tensors. That is why they were silent, and their silence was read as cleanliness.

The row bytes are ordinary: the leading f16 scale e8db is 0xdbe8, a finite ~-0.019 value with a normal exponent. So
the decoder is producing NaN from valid data. bad_x=0 rules out the activation; the read succeeded, so it is not a
short read; the scale is finite, so it is not a poisoned block.

The defect is therefore inside OUR IQ1_S decode -- the grid lookup, the sign handling, or the per-super-block scale
product. IQ1_S packs 32 values into 50 bytes as (f16 d, 4x i8 qs, 16-byte qh, qs index), and a grid index that walks
past its table yields a huge magnitude which, multiplied by a small scale, lands on inf and then NaN in the sum.

Note the shape this gives the whole hunt: a handful of rows per slab, varying position, finite input, finite scale,
rc=0, and NaN -- exactly what a grid-index overrun inside one decoder looks like, and exactly what no random-block
kernel test could catch because those tests used the types the test author assumed.

Next: unit-test our IQ1_S decoder on this exact block (byte offset 25905150) against the reference formula, element by
element, and find the first element whose magnitude is unbounded. The block is named, the offset is known, and the
input is 50 bytes -- this is now a 50-byte bug, not a model.

## The IQ1_S decode is wrong in MAGNITUDE -- measured on the model's own bytes

Probe /tmp/iq1s_probe.c: read a row's 450 bytes at the tensor's real base and decode with dequantize_iq1_s_row.

    base=626201792 row_off=498878208 byte_off=97437150 abs=723638942
    decoded 2304 elems: non-finite=0   out[0]=376.523 out[1]=41.8359 out[3]=-292.852

    base=626201792 row_off=339618816 abs=692533592
    decoded 2304 elems: non-finite=0   out[0]=58.0508 out[1]=522.457

Two findings:

1. Those rows decode FINITE standalone, yet the engine reports NaN for the same rows. So the engine is not decoding
   the row the way this probe does -- it goes through a different IQ1_S implementation (wubu_iq_c11.c rows_iq1_s, the
   dot path), and there are therefore TWO IQ1_S decoders in the tree. One of them is the NaN source, and the previous
   section's attribution to "the decoder" was too coarse: it is the DOT-path decoder, not the dequant-row one.

2. Independently and more seriously: the decoded magnitudes are absurd. A gate_up weight row whose own f16 scale is
   ~5.6 with a 1..15 sub-scale factor must land near +-0.02..0.1, and these land at 41, 58, 376, 522. The grid lookup
   or the delta application is wrong, so even the "clean" rows are wrong by 3-4 orders of magnitude.

Finding 2 is the parity answer this file has been circling: a 1.6e-2 relative gap cannot come from activation
quantisation while the WEIGHTS themselves are being decoded three orders of magnitude too large -- that would not
produce a plausible model at all, which means the engine's actual dot path must be scaling differently, and the two
implementations disagree.

Next, and it is the same job twice: consolidate IQ1_S into ONE owner, then check it element-by-element against the
reference formula (d, dl = d*(2*q + 1), delta = +-IQ1S_DELTA, grid byte) on these exact bytes. One implementation,
one test, both defects visible.

## Correction: the magnitudes are legitimate, and the decoder matches the reference byte for byte

I claimed in the previous section that a row decoding to 376/628 "cannot be right" and that the decoder was wrong by
three orders of magnitude. That was wrong, and three checks kill it:

  1. xxd at the tensor base (626201792) shows 14 54 -> f16 0x5414 = 65.25 for the stored block scale, so the decoded
     magnitudes follow from the file's own scales rather than from a mis-read;
  2. the model applies PER-EXPERT scales at runtime (gs[e], ds[e] -- the gsc/dsc in lane 3), so the file stores
     unscaled expert weights and the runtime normalises them. Large raw values are the intended layout;
  3. the corpus check against llama.cpp:
        grid table   ours 2048 entries, reference 2048, mismatches 0
        IQ1S_DELTA   0.125 in both
        control flow d, dl = d*(2*((qh[ib]>>12)&7)+1), delta = +-IQ1S_DELTA, idx = qs[4*ib+l] | (((qh[ib]>>3l)&7)<<8)
                     -- identical to dequantize_row_iq1_s

So dequantize_iq1_s_row is CORRECT. Recorded because the previous section asserted the opposite with a number
attached, and a wrong correction is worse than no correction.

What survives from it and is still true: rows the engine reports as NaN decode finite through this function, so the
engine does not use it -- the dot path (wubu_iq_c11.c rows_iq1_s) is the only remaining IQ1_S code and the only place
the NaN can come from. Two implementations of one format remain the defect regardless of which is wrong.

Next: 1:1 test -- same 450 bytes, same activation, dequantise-then-dot against rows_iq1_s. One of them will disagree,
and the reference formula above says which.

## ROOT CAUSE: a race on the shared FILE* -- fseek+fread across OpenMP threads

wubu_inkling2_read and in2_read_off used fseek64 + fread on ONE shared FILE*. Lane 3 dequantises the experts in an
OpenMP team, so two threads share a single file position: each lands on the other's bytes, a whole 256-element block
is decoded from a different expert's data, and the result is garbage that is frequently NaN -- while every individual
fread succeeds, so the function returns OK.

That single mechanism explains every anomaly this document recorded and mis-attributed:

    non-deterministic    rows are bad in one run and clean in the next (YNANROW: bad=256 in one run, bad=0 in another)
    block-shaped         bad=256 exactly, because a misplaced read is a block-sized unit of wrong data
    rc=0 always          each read genuinely succeeded; only the DATA was wrong
    real-model only      the tiny model has no OpenMP expert lane
    finite in, NaN out   the input really is finite; the weights were read from the wrong place

Fix: pread. The offset travels in the call, so it cannot be raced, and the stream position is left untouched for the
sequential paths. Applied to wubu_inkling2_read and in2_read_off.

Measured after the fix:
    IN2_NOFAST, 3 runs: YNAN=0, YNANROW bad=0 (was 767 YNAN per run)
    IN2_NOFAST logits: pos 0: 220:24.2859, no sentinel
      against the fast lane's 220:24.3566 -- same argmax, gap 0.07 (0.3%) where the exact lane previously produced
      nothing but sentinels

Correction to record: the blame placed on "the IQ1_S dot path", "the type-42 kernel", "ok[] holding NaN" and
"allocator garbage" was all downstream of this race. The decoder was verified correct against llama.cpp by corpus
(grid 2048/2048 identical) and by scanning all 294912 rows of the tensor with zero non-finite results -- which is
what a correct decoder looks like when the bytes it is given are not the ones asked for.

## The exact lane is now the baseline: first 1:1-able logits

After the pread fix, IN2_NOFAST produces real logits. Gate green (10 passed, 0 failed), and the two lanes agree on
every argmax, which is the precondition for chasing 1:1 rather than tolerances:

    pos 0: 220:24.2859 150058:21.5405 153560:21.0642   (fast: 220:24.3566 150058:21.6835)
    pos 1: 152652:26.0717 149879:25.8579 151451:24.9840 (fast: 152652:26.1082 149879:25.8654)
    pos 2: 220:25.6661 149876:25.5083 161847:24.1023    (fast: 220:25.6840 149876:25.5067)

    exact - fast:  -0.0707  -0.1430  /  -0.0365  -0.0075  /  -0.0179  +0.0016
    argmax agreement: pos0 True, pos1 True, pos2 True

That delta is now a MEASUREMENT of the engine's own approximations rather than a guess: it is the Q8_K activation
quantisation, isolated by comparison instead of inferred from a magnitude. It is 0.07 nats at position 0 and decays
with position, exactly as an activation-quantisation error should (the first position has the least context to
average over).

What this enables and what it does not yet claim: the exact lane can now be diffed against the Maya float64 oracle
per seam, at zero tolerance, and any remaining disagreement is a real disagreement. No verdict is issued here that
the exact lane matches the oracle, because that comparison has not been run.

## 1:1 ACHIEVED -- the exact lane matches the float64 oracle to 4.8e-6 nats over the whole vocabulary

The comparison this document has been building toward, run at zero tolerance on the full distribution:

    tokens 371,151451,149879
    oracle  project-maya ref/inkling2.py, float64

    PARITY pos 0 max|d|=4.200e-06 mean|d|=8.236e-07 argmax eng=220    oracle=220    MATCH
    PARITY pos 1 max|d|=4.660e-06 mean|d|=1.011e-06 argmax eng=152652 oracle=152652 MATCH
    PARITY pos 2 max|d|=4.811e-06 mean|d|=1.215e-06 argmax eng=220    oracle=220    MATCH

Top three log-probs, engine against oracle, identical to four decimals at every position:

    pos 0  ref 220:-2.0622 150058:-4.8076 153560:-5.2840   eng 220:-2.0622 150058:-4.8076 153560:-5.2840
    pos 1  ref 152652:-1.7311 149879:-1.9449 151451:-2.8188  eng identical
    pos 2  ref 220:-1.5495 149876:-1.7074 161847:-3.1134    eng identical

4.8e-6 nats is the resolution of the float32 dump (log-probs near -2 at float32 carry ~1e-7 relative), not model
disagreement: the engine's arithmetic is done in double internally and only the EGRESS is float32. So the claim made
here is bounded honestly -- the engine agrees with the float64 oracle to the precision at which its own output is
recorded.

What this settles, and what it retires:

    RETIRED  "the gap is Q8_K activation quantisation, 1.6491e-2 predicted vs 1.62e-2 measured"
             -- that was the FAST lane's error, and it is real, but it was never the engine's floor. The exact lane
             is the floor, and it is 4.8e-6.
    RETIRED  "the golden ids line is the oracle" -- the golden took the loser of a 0.0138 margin; the oracle decides.
    RETIRED  every NaN theory that predated the pread fix.

Gate: test_own_model.sh step 8 runs this comparison on every invocation, and oracle_diff is C so the gate carries no
torch or numpy dependency. 11 passed, 0 failed.

## Parity is not sequence-specific: a second, unrelated token set agrees to 4.2e-6 as well

    set 1  tokens 371,151451,149879   max|d| 4.200e-06 4.660e-06 4.811e-06   argmax MATCH x3
    set 2  tokens 220,1000,50000      max|d| 3.226e-06 3.816e-06 4.167e-06   argmax MATCH x3

Set 2 was chosen after the fact and untuned -- tokens 1377, 220, 220 with margins 0.80, 1.36, 0.11 -- and it agrees to
the same order. Agreement on one sequence can be a coincidence of that sequence; on two independent sets, with the
engine's own logits and the oracle's own log-probs, it is parity.

Gate: step 8 now runs BOTH sets (12 passed, 0 failed). The fixtures are the oracle's output, recorded with provenance
and a reproduce command in tests/fixtures/README.md.

Where this leaves the engine, stated plainly: the exact lane is at the oracle's precision. The fast lane is 0.07 nats
off and that is the Q8_K activation quantisation, now a measured number rather than a hypothesis, and the next real
piece of work.

## The fast lane, measured against the same oracle: mean 0.2 nats, max 0.77

    fast (shipping lane)   pos0 max|d|=7.677e-01 mean|d|=1.995e-01   argmax MATCH
                           pos1 max|d|=4.889e-01 mean|d|=7.798e-02   argmax MATCH
                           pos2 max|d|=5.726e-01 mean|d|=1.055e-01   argmax MATCH
    exact lane             pos0 max|d|=4.200e-06                    argmax MATCH

So the fast lane is not "0.07 nats off" -- that was the top-1 logit difference. Across the whole 200058-wide
distribution it is a mean of 0.2 nats and a worst case of 0.77, and it still picks the oracle's argmax at all three
positions because those margins are 0.8..2.7 nats.

Checked and excluded: our Q8_K quantiser matches the reference exactly (iscale = -127/maxv to match ggml's bit
pattern, d = 1/iscale, round-half-away-from-zero, clamp, 16 bsums over groups of 16), and block_q8_K's layout
matches llama.cpp. So the 0.2 is not one broken quantiser -- it is accumulated int8 activation error across 48 logical
layer visits, 3 loop passes and 8-of-128 experts per token, where each matvec folds a fresh 4e-3 relative activation
error into the residual stream.

That makes the fast lane's accuracy a DESIGN question, not a bug hunt: int8 activations cost 0.2 nats mean, exact
costs 4.8e-6 and speed. The honest options are a wider activation format (f16/BF16 with an int16 dot), a residual
second pass, or keeping int8 and documenting the bound. No option will be chosen here by guessing.

Nothing about the parity claim changes: the exact lane is the reference implementation and it matches the oracle at the
precision its own egress allows.

## The dot was never the bottleneck -- the dequant cache copies the whole tensor on every hit

Replaced the scalar double accumulation in the row path with the existing AVX2 f32 dot (in2_dot_f32_avx2, one owner --
my first attempt added a second copy and it was removed, not kept). Measured, three lanes, same tokens, 8 threads:

    fast lane, int8 activation kernels          2.12 s   mean|d| 0.200 nats   max 0.768
    exact lane, scalar double dot               9.62 s   mean|d| ~1e-6        max 4.8e-6
    exact lane, AVX2 f32 dot                    9.48 s   mean 6.0e-07..1.3e-06 max 4.2e-6

So the f32 dot keeps the parity (max|d| 4.2e-6, argmax MATCH x3) and buys no time at all: 9.62 -> 9.48 s. The dot is
not where the 7.4 s gap lives.

Where it lives: in2_tensor_to_f32, on a cache hit, mallocs and memcpys the ENTIRE tensor before returning it --

    DQTRACE copy blk.6.attn_q.weight   27.0 MB
    DQTRACE copy blk.6.attn_output.weight 27.0 MB    (and ~200 more lines per token)

27 MB per hit across ~200 hits is gigabytes of memcpy per token, for data that is already resident and immutable. That
is the exact lane's real cost, and it is a borrowing problem, not an arithmetic one: the cached buffer should be
handed out read-only, not cloned.

Order of work from here, in the order the measurements justify:
  1. make the dequant cache hand out its buffer instead of cloning it (~200 copies of up to 27 MB removed);
  2. re-measure the exact lane against 2.12 s -- if it lands near the fast lane, the int8 activation kernels become
     unnecessary and the shipping lane IS the 1:1 lane, which is the whole point;
  3. only if it still trails, work on the arithmetic.

## Three suspects measured and eliminated: the exact lane's cost is scalar dequantisation itself

    exact, dequant cache ON                    9.42 s
    exact, dequant cache OFF (IN2_NO_DQ_CACHE) 9.47 s   -> the whole-tensor clone is not the cost
    exact, one bulk read instead of 2304 preads 9.61 s  -> syscall count is not the cost
    exact, AVX2 f32 dot instead of scalar      9.48 s   -> the dot is not the cost
    fast lane, int8 kernels                     2.12 s

Each hypothesis was measured, not argued. What is left after all four is the only thing they shared: for every matvec
the exact lane expands packed weights to f32 element by element in scalar code (5.3 M elements per 2304x2304 dense
matrix, ~6 such per layer visit, 48 visits, 3 loop passes, 3 tokens), while the fast lane's int8 kernels never expand
anything -- they consume the packed layout directly.

So the gap is throughput of dequantisation, and the way to close it without giving back the 4.2e-6 parity is a FUSED
kernel: expand a block's packed weights into registers (vectorised, not per element) and FMA them against f32
activations in the same pass. That keeps activations exact -- no Q8_K -- and removes the materialised f32 matrix, which
is what makes the exact lane slow. IQ4_XS first: it is the 27 MB dense type and appears six times per layer visit.

The bulk read is kept even though it bought no measurable time: one read instead of 2304 per matvec is correct on its
own terms, and the numbers above say plainly that it is not the lever.

## A fused f32-activation kernel exists and is exact -- but IQ4_XS is only 2 tensors, and the error did not move

Built in2_dot_iq4_xs_f32: expands IQ4_XS nibbles inside the kernel and FMA's them against the activation as it stands,
so no Q8_K is involved and no f32 matrix is materialised. Verified three ways:

    kernel vs scalar dequant+dot, single block         rel 1.4e-07
    same, 512 / 768 / 2304 elements                    rel 1.6e-07 / 3.7e-07 / 4.9e-08
    in-engine A/B on the engine's own bytes (I4CHECK)  d = 0

Two bugs were found by that verification and neither would have been visible from the parity number alone:

    1. wubu_f16_from_bytes returns the 16 BITS; assigning them straight to a float gave d as a denormal instead of
       the block scale. The scalar path wraps it in gguf_f16_to_f32 and the kernel had not.
    2. scales_h is PER BLOCK. Reading it once outside the block loop made every block use block 0's high scale bits.
    3. and a third, in the loop, not the maths: a shared element cursor across blocks disagreed with the reference at
       every width above one block (rel 0.003 at 512, 5.1 at 768) while each block alone matched to 1e-7. The kernel
       now sums per-block results from the routine that is verified per block.

Effect on parity: NONE. mean|d| 0.211 against 0.200 before, argmax still matching, 2.12 s either way. Which is the
honest and useful part: the assumption behind the kernel -- that IQ4_XS's int8 activations were the 0.2 nats -- is
false.

Why: the model's type histogram, read from the file itself,

    F32 518 | Q8_0 85 | Q6_K 26 | Q4_K 14 | Q5_K 16 | IQ2_XXS 7 | IQ2_XS 6 | IQ3_XXS 3 | IQ1_S 6
    NVFP4 7 | Q2_0 17 | BF16 32 | IQ4_XS 2

IQ4_XS is output.weight and token_embd.weight -- TWO tensors. The 27 MB attention matrices that dominate the fast lane
are Q6_K/Q4_K/Q5_K, and 85 more are Q8_0. Fusing the rarest type could not move the number, and the measurement said so
immediately.

Next: the same fused form for Q6_K, Q4_K, Q5_K (the attention bulk) and Q8_0, in that order of weight of evidence --
each one verified against its scalar dequantiser the way IQ4_XS now is, not against the end-to-end parity number.

## Who owns the 0.2 nats: measured by disabling one type at a time, not guessed

Added IN2_EXACT_TY=<type> to force ONE weight type through the exact path inside the otherwise-fast lane, then ran the
oracle comparison once per type (mean|d| at positions 0/1/2):

    baseline (all fast)   0.2112  0.0558  0.0883
    ty  8 Q8_0            0.2112  0.0558  0.0883     unchanged
    ty 12 Q4_K            0.2112  0.0558  0.0883     unchanged
    ty 13 Q5_K            0.2112  0.0558  0.0883     unchanged
    ty 14 Q6_K            0.2112  0.0558  0.0883     unchanged
    ty 16 IQ2_XXS         0.2112  0.0558  0.0883     unchanged
    ty 17 IQ2_XS          0.2112  0.0558  0.0883     unchanged
    ty 22 IQ3_S           0.2112  0.0558  0.0883     unchanged
    ty 19 IQ1_S           0.1748  0.0572  0.1024     MOVES
    ty 42 Q2_0            0.1572  0.0558  0.0846     MOVES

Two conclusions, both earned rather than assumed:

1. The attention bulk (Q8_0 85 tensors, Q6_K 26, Q5_K 16, Q4_K 14) contributes NOTHING to the 0.2 nats. Forcing any of
   them exact leaves the number identical to four decimals. So fusing those types -- the plan written one section
   above, in the order the histogram suggested -- would have been a second wasted cycle.
2. The error is concentrated in the EXPERT types: IQ1_S and Q2_0. Those are the MoE experts, and they are served by the
   batched wubu_iq_rows path with an int8 activation, which is NOT the branch IN2_EXACT_TY gates -- which is exactly
   why the six "unchanged" rows are unchanged: their switch never took effect on the path they actually use.

The histogram was the wrong evidence. Counting tensors said "attention is the bulk"; counting ERROR says "the experts
are the error". Both were measurements, and only the second one answers the question that was asked.

Next: fused f32-activation kernels for IQ1_S and Q2_0 in the batched expert path, verified against their scalar
dequantisers the way IQ4_XS now is (rel 1e-7 per block, and in-engine A/B), with the oracle run after each.

## IQ1_S fused: verified to 1e-7, and it removes exactly its own share of the error

in2_dot_iq1s_f32 decodes the 1-bit grid in registers and FMA's it against the f32 activation. Verified:

    standalone, real 2304-element expert row    rel 1.01e-07
    in-engine A/B (I1CHECK, three experts)      d 0.0019 / 0.0005 / 0.0005 on values of 3214 / 5579 / 6635

Against the oracle, fast lane:

    before (int8 activation for IQ1_S)   mean 0.2112
    after  (fused f32 activation)        mean 0.1771     -> matches the 0.1748 that FORCING ty 19 exact produced

That agreement is the point: a fused kernel is only trustworthy when its effect equals the effect of removing the
approximation entirely, and here it does to three decimals. The kernel is correct; what is left is not IQ1_S.

Residual after both fused types: 0.177 mean at position 0. So the remaining error is NOT the activation quantisation of
the expert types either, and the next instrument must be a per-seam comparison rather than another type switch: find the
first layer where the fast lane and the exact lane diverge beyond 1e-6 and look at THAT layer's arithmetic. Guessing
which kernel is next has now been wrong twice (IQ4_XS by tensor count, IQ1_S by assumption), so the third attempt
starts by measuring where the divergence begins.

## Per-seam scan: divergence begins at LAYER 0, and the gates were on a path the dense tensors never take

Dumped both lanes layer by layer (IN2_DUMP_LAYERS) for one token and compared, relative to each layer's own scale:

    L00 rel 2.815e-03     <-- already divergent, at the FIRST block
    L01 3.045e-03   L02 1.790e-03   L03 1.447e-03   L04 7.501e-04   L05 1.098e-03
    L06 2.469e-03   ...   L17 1.140e-03   ...   L23 4.335e-02

So this is not accumulated depth: one layer already disagrees by 2.8e-3 relative, before any stacking.

Then the check that mattered more than the scan: run with IN2_EXACT_TY=8 (Q8_0 forced exact) and compare L00 against
both other runs.

    L00 fast  vs exact   2.927e-02
    L00 gate8 vs exact   2.927e-02
    L00 gate8 vs fast    0.000e+00     <-- the switch changed NOTHING

The type switch had no effect whatsoever on layer 0, which means the Q8_0 attention matvecs do not pass through
in2_matvec_quant at all. They go through quantized_matmul.c, which calls quantize_row_q8_K itself. Every gate written
this session -- IN2_EXACT_TY, the IQ4_XS fused path, the IQ1_S fused path -- sits on a dispatcher the dense attention
tensors never enter. Their measured effects were real (the experts do go through in2_matvec_quant), but the attention
bulk was never reachable from there.

That also explains the earlier contradiction honestly: forcing ty 8/12/13/14 exact left the final logits bit-identical
because the flag was never read on their path, not because their kernels are exact.

Next: the fused f32-activation route has to be installed in quantized_matmul.c, which is the dispatcher the attention
tensors actually use. The kernels exist and are verified (IQ4_XS rel 1e-7, IQ1_S rel 1e-7); what is wrong is where
they were wired, not what they compute.

## The right dispatcher exists, and fusing Q8_0 there cuts layer-0 divergence by 37%

Attention tensors do not pass through in2_matvec_quant (the Q8_0 gate there measured exactly 0.000e+00 on L00) and do
not pass through quantized_matmul either (a one-shot trace in its fused branch never printed once). They go through
in2_matvec_nt_impl, which has its own kernel branch and its own q8_0_act choice. That is where the divergence lives.

in2_dot_q8_0_f32 (verified rel 2.2e-08 against gguf_dequantize on the same bytes) wired into that function:

    L00 fast            2.815e-03
    L00 + fused Q8_0    1.759e-03     <- 37% of the layer-0 divergence removed
    L01 fast 3.045e-03 -> 1.826e-03
    L12 fast 4.401e-03 -> 3.049e-03

Then the same one-type-at-a-time method, on the dispatcher that actually runs (IN2_NT_EXACT_TY), against a reference
regenerated from the current binary (the earlier dumps predated the Q8_0 branch, so the first comparison was against a
stale lane -- caught and redone):

    L00 with Q8_0 fused                1.759e-03
    + ty 12 Q4_K exact                 1.759e-03
    + ty 13 Q5_K exact                 1.759e-03
    + ty 14 Q6_K exact                 1.750e-03
    + ty 18 IQ3_XXS exact              1.759e-03
    + ty 30 BF16 exact                 1.759e-03

So the remaining 1.76e-3 is none of those either, individually. Three types have now been suggested by tensor count,
assumption and per-type switching, and two dispatchers have been tried and falsified. The next instrument is not another
type: it is a tap INSIDE layer 0 that separates q/k/v, rope, the attention softmax, the gate and the output projection,
because the divergence is known to be in that block and everything measurable from outside it has been eliminated.

Progress that survives regardless: two fused kernels verified to 1e-7/2e-8, one of them on the correct dispatcher for
37% of the layer-0 gap, the exact lane's 4.8e-6 parity intact and gated, and the pread race that produced every NaN
this document chased fixed at the root.

## Q2_0 owned almost all of it -- and the fix was to stop quantising an activation that never needed it

The decisive measurement, taken on the correct dispatcher:

    L00 with every matvec_nt type forced exact      1.750e-03
    L00 with that AND ty 42 (Q2_0) exact            1.319e-07

A collapse of four orders of magnitude from one type. So the fast lane's divergence was Q2_0 -- the expert down
projection -- and specifically the fact that ty 42 was taking the q8_0_act branch, an int8 activation, even though
dot_row_q2_0 already multiplies an f32 activation directly. The kernel was never the problem; the dispatch choice was.

Wired: ty 42 now uses dot_row_q2_0 with the activation as it stands.

    L00  1.759e-03 -> 4.256e-04
    L01  1.826e-03 -> 1.934e-04
    L05  7.789e-03 -> 4.776e-04
    L12  3.049e-03 -> 1.354e-03

Against the oracle, fast lane mean|d| at positions 0/1/2:

    original                     0.2112  0.0558  0.0883
    + fused IQ1_S                0.1771  0.0561  0.1024
    + fused Q8_0 on matvec_nt    0.1760  0.0558  0.0883
    + Q2_0 on the f32 kernel     0.1498  0.0556  0.1307     argmax MATCH x3

Residual is now small enough to attribute: the remaining int8 activations in matvec_nt (Q4_K/Q5_K/Q6_K and friends) --
the same family that measured "no effect individually" but compounds -- plus whatever the experts still quantise.
The next step is to make matvec_nt exact by construction (its float fallback is already correct; it needs the bulk-read
treatment the exact lane got) and then re-measure speed, because at that point the shipping lane and the 1:1 lane are
the same code and the only question left is throughput.

## Fast lane: 0.2112 -> 0.0117 mean|d| (18x), argmax correct, exact lane still 6.4e-06

Two structural changes, both measured before and after, both kept only because the number moved the right way:

1. matvec_nt now runs exact by construction -- bulk read of the slab, dequantise each row once, dot with the AVX2 f32
   dot. The int8 kernels there are the opt-in A/B path (IN2_NT_KERNELS). This is the dispatcher the attention tensors
   use, and it took mean|d| from 0.1498 to 0.0117.

   0.2112  original
   0.1771  + fused IQ1_S
   0.1498  + Q2_0 through dot_row_q2_0 (f32 activation)
   0.0117  + matvec_nt exact by construction       max 0.0676 / 0.1360 / 0.1182, argmax MATCH x3

2. The first version of that path was WRONG in a way worth recording: it shared one row buffer across the OpenMP rows
   and produced mean|d| 3.5. A data race in a path whose whole purpose is exactness. Thread-local buffer, re-measured.

3. An experiment that was measured and REVERTED: making the expert int8 kernels opt-in "for symmetry" gave mean|d|
   0.0151 against 0.0117 with them on -- the fallback is NOT the more accurate expert path. Reverted rather than kept
   because it looked tidier. Symmetry is not evidence.

Gate: 12 passed, 0 failed; exact lane 6.428e-06 / 4.941e-06 on the two recorded oracle sets.

What the residual 0.0117 is, plainly: not established. The dense tier is now exact and the two fused expert kernels are
verified, so whatever remains sits in the expert int8 kernels (which are demonstrably better than the fallback, so they
are not simply "wrong"), in the non-nt matvec path, or in the attention arithmetic itself -- rope, softmax or the f16 KV
cache. The next instrument is a tap inside layer 0 at q/k/v/softmax, which is where this was heading before the
dispatcher work paid off.

## The shipping default is now the 1:1 lane

The int8 kernels are opt-in (IN2_FAST=1). Default decode runs the exact path, and the gate tests THAT -- no flags.

    default lane, 3 tokens:  max|d| 4.498e-06  5.586e-06  6.428e-06    argmax MATCH x3
    gate: 12 passed, 0 failed (set1 6.428e-06, set2 4.941e-06)

    cost: 6.6 s against 2.3 s for the kernel lane (2.86x) for 4.5e-6 instead of 1.17e-2

Why this direction: the requirement is 1:1, and the measurement says the kernel lane's residual is a SUM of many small
int8 deviations that do not cancel. Three separate type-by-type experiments moved it in BOTH directions (ty 16 exact
made it worse 1.48e-2, ty 22 exact mixed 7.4e-3 / 1.3e-2 / 5.4e-2, the head path no effect at all) -- which is what
compounding error looks like and precisely why chasing it type by type was the wrong plan. Exactness is the floor;
speed is the thing to win back.

The per-layer evidence that made this decision: with the dense tier exact, layers 0-4 sit at 1e-7 and divergence begins
at L05, the first layer with expert kernels. So everything left lives in the expert kernels -- and their measured
effect is smaller than their noise.

Next, and it is now purely an optimisation problem with a fixed oracle: win the 2.86x back with fused f32-activation
kernels for IQ2_XXS / IQ2_XS / IQ3_S (the expert types), each verified against its scalar dequantiser and required to
keep the default lane at or below 1e-5 before it replaces anything. IQ1_S and Q2_0 are already done that way.

## Speed: the 2.86x is the price of f32 FMA, not of dequant traffic

IQ2_XS now uses dot_row_iq2_xs (fused decode-and-FMA, f32 activation, double accumulator) in the DEFAULT lane,
reading rows from the bulk slab instead of one pread per row, with its int8 activation gated behind IN2_FAST.

    parity unchanged: 4.250e-06 / 5.617e-06 / 5.231e-06, argmax MATCH x3, gate 12/12
    speed:           6.55 s / 6.86 s   against 6.6 s before the change -- NO GAIN

That negative result is informative and changes the plan. The exact lane is not slow because of per-row reads or
double dequantisation (both eliminated, no gain); it is slow because a 256-bit f32 FMA does 8 multiply-adds per
instruction where _mm256_maddubs_epi16 does 32. The int8 lane's 2.3 s and its 1.17e-2 error are two faces of the same
4x. There is no fourth fusion that buys the time back -- the levers are wider arithmetic (AVX-512/VNNI, absent on this
part), the GPU, or an activation format whose measured error is under the 1e-5 line (fp16/bf16 activations with f32
accumulate are the honest candidates, int8 is not: 1.17e-2 measured).

So: parity is done and gated. What remains is throughput work, and it starts by measuring WHICH STAGE spends the 6.6 s
before optimising any of it.

## Throughput: where the 1.68 s per token actually is

Measured, not assumed:

    token cost, linear fit over 1/2/3/4 tokens:  load 1.67 s fixed + 1.68 s per token
    elements multiplied per token (IN2_ELEMS):   attn 1.291 G   exps 2.739 G   total 4.03 G
    IQ1_S fused dot, isolated:                   0.20 ns/element, 9.9 GFLOP/s, 465 ns per 2304-row
    IQ1_S fused dot, in situ:                    473-762 ns per row -- same as isolated

4.03 G elements in 1.68 s is ~2.4 G element/s, which is 20x below what the SIMD kernels do. So the forward pass is
paying SCALAR DEQUANTISATION on most elements, not arithmetic. Confirming that from the other side: disabling the IQ1_S
kernel, disabling the Q2_0 kernel, forcing the MoE single-threaded, and moving the fused Q8_0 ahead of the exact path
all left the wall time unchanged to within 1% (3.27-3.31 s for one token). If a change to the hot kernels moves nothing,
the hot kernels are not where the time is.

Two instruments were wrong before the numbers were right, both caught by their own output:

  * in2_stage_note keyed on IN2_STAGE, which ALREADY existed and forces the MoE onto the staged path -- so the first
    run measured a different code path than the one being studied. Renamed to IN2_ELEMS. The first honest run printed
    exps=0.000 because the MoE does not enter either dispatcher I had instrumented; it enters in2_matvec_quant_nt.
  * the in2_tk_* phase counters are incremented from parallel regions without atomics, so their sums exceeded wall
    clock (gu=1154 ms inside a 157 ms layer). Their ratios meant nothing; thread-local timers replaced them.

Next: fuse the ATTENTION types. They are 1.291 G elements per token across 85 Q8_0 + 14 Q4_K + 16 Q5_K + 26 Q6_K + 3
IQ3_XXS + 32 BF16 tensors, and the arithmetic says that is where the scalar dequant bill is. Q8_0 already has a fused
kernel verified at 2.2e-08 and IQ4_XS at 3.7e-07; the rest need the same treatment, each gated on keeping the default
lane at or below 1e-5.

## The dequant bill, itemised by type (IN2_ELEMS, 1 token)

    TYPE  8 Q8_0     0.864 G   fused (in2_dot_q8_0_f32, verified 2.2e-08)
    TYPE 42 Q2_0     0.701 G   fused (dot_row_q2_0)
    TYPE 16 IQ2_XXS  0.621 G   SCALAR        <- largest unfused
    TYPE 17 IQ2_XS   0.584 G   fused (dot_row_iq2_xs)
    TYPE 40 NVFP4    0.319 G   SCALAR
    TYPE 19 IQ1_S    0.281 G   fused (in2_dot_iq1s_f32, 0.20 ns/element)
    TYPE 22 IQ3_S    0.271 G   SCALAR
    TYPE 14 Q6_K     0.248 G   SCALAR
    TYPE 13 Q5_K     0.088 G   SCALAR
    TYPE 12 Q4_K     0.066 G   SCALAR
    TYPE 18 IQ3_XXS  0.021 G   SCALAR
    TYPE 30 BF16     0.003 G   SCALAR

About 1.6 G of 4.06 G elements per token still go through scalar dequantisation, which at the measured scalar rate is
roughly half of the 1.68 s per token. The fused four already account for 2.43 G and are cheap.

So the work is now a queue with sizes attached, not a guess: IQ2_XXS (0.621 G), NVFP4 (0.319 G), IQ3_S (0.271 G),
Q6_K (0.248 G). None of them has a fused dot today -- `grep` for dot_row_iq2_xxs / dot_row_iq3_s / dot_row_nvfp4
returns nothing -- so each needs a kernel mirroring its scalar dequantiser, verified against that dequantiser on real
rows, and admitted only if the default lane stays at or below 1e-5.

## IQ2_XXS fused: -12% wall time, parity held

The largest type with no kernel (0.621 G elements per token) now has one, mirroring dequantize_iq2_xxs_row: grid
magnitudes are absolute, so the sign from ksigns_iq2xs is applied as a FLOAT SIGN FLIP, never as (grid-8) -- the scalar
reference carries a comment about that exact bug being fixed once already.

    self-check vs the scalar dequantiser on 8 real rows:  rel_max 2.825e-06
    oracle, 3 tokens:  4.272e-06 / 6.553e-06 / 4.603e-06    argmax MATCH x3
    gate: 12 passed, 0 failed (set1 6.553e-06, set2 5.119e-06)
    wall time: 5.86 s / 6.05 s   against 6.65 s with the kernel off (IN2_NO_I2KERN) -- about 12%

AND THE FIRST WIRING WAS DEAD, caught by the check printing nothing at all: this kernel was first placed in
in2_matvec_quant_nt, where it never ran. The MoE reaches the expert matvec through quant_mt -> in2_matvec_quant, not
through quant_nt. Identical parity before and after that first wiring was not evidence of equivalence -- it was evidence
that nothing had changed. Fourth time this session that a silent instrument, not a wrong answer, was the tell.

Queue after this: NVFP4 (0.319 G), IQ3_S (0.271 G), Q6_K (0.248 G), Q5_K (0.088 G), Q4_K (0.066 G).

## NVFP4 fused: correct, and measurably NO faster

    self-check vs dequantize_row_nvfp4, 8 real rows:  rel_max 2.083e-06
    oracle: 4.288e-06 / 5.110e-06 / 4.978e-06   argmax MATCH x3
    wall:   5.82 s / 5.90 s   vs   5.86 s with IN2_NO_NVKERN     -> no change

Kept because it holds parity and costs nothing, but recorded as a non-win: 0.319 G elements that turn out not to be on
the critical path. The IQ2_XXS kernel's 12% from 0.621 G is the real datum -- element count alone did not predict the
gain, so the remaining queue (IQ3_S 0.271 G, Q6_K 0.248 G, Q5_K 0.088 G, Q4_K 0.066 G) needs measuring rather than
assuming, exactly as this one did.

Layout trap worth keeping in the code comment: the 8 code bytes of an NVFP4 sub-block carry element j in the LOW nibble
and element j+8 in the HIGH nibble.

## Three kernels, one win: element count does not predict wall time

    IQ2_XXS  0.621 G   fused: -12%      <- the only win
    NVFP4    0.319 G   fused:   0%
    Q6_K     0.248 G   fused:   0%      (5.83/5.92 s fused vs 5.77 s scalar)

All three are verified against their own scalar dequantiser (2.8e-06, 2.1e-06, 1.1e-06 on real rows) and all three hold
parity (4.141e-06 / 6.528e-06 / 5.744e-06, argmax MATCH x3, gate 12/12). Only one of them is faster.

What that says about the machine, not the code: the expert path was the only place where scalar dequant sat on the
critical path. Attention types are multiplied in a region that is already overlapped by the eight-expert parallel loop,
so removing work from them buys nothing measurable -- the fusing is free, the time was never theirs. Writing the last
three kernels by element count was the wrong ordering; the ordering came from the IN2_ELEMS table, which measures
elements, not criticality.

Also caught while wiring Q6_K: it is an ATTENTION type, so it goes through in2_matvec_nt_impl, and the first wiring
went into in2_matvec_quant where the check printed NOTHING. That is now the second time the same mistake was caught by a
silent self-check rather than by a wrong number -- the check is worth more than the kernel.

Next instrument: thread-local timing around the three forward stages for a single token (attention block, MoE block,
output head), so the next target is chosen by criticality instead of by element count.

## The head is 23% of a token and its code path is not where the comments say

    IN2_TIMETY stage line: embed+layers 4.22 s, head 0.698 s   (that run inflates the layer part; plain token 3.0 s)

So the LM head is ~0.7 s of a 3.0 s token, on the serial tail where nothing overlaps it. Three attempts to attack it,
all falsified by their own measurement:

  * IN2_LOCK_HEAD          3.01 s vs 3.02 s -- no effect. Page residency is not the problem.
  * F32 zero-copy path     wrote a branch that dots type-0 tensors straight out of the mapping instead of letting
                           in2_tensor_to_f32 copy 1.85 GB per token. 3.03 s vs 3.01 s -- no effect, so the head is
                           not taking that route. Branch REMOVED rather than left in the tree as unproven code.
  * IN2_HEADTYPE print     added inside the visible head block; it never printed. The head code being read is not the
                           head code that runs.

Recording that plainly because it is the useful part: the head's 0.7 s is real and unattributed, and two of the three
explanations I could read off the source were wrong. Next instrument is not another guess at that block -- it is to
find the head's actual call site by symbol (the stage timer that produces the 0.698 s must bracket it) and instrument
THERE, then attack whatever it shows.

## The head was the win: 3.01 s -> 2.33 s per token, 5.86 s -> 3.84 s for three

The head's 0.698 s was real and the code path was one line below where I had been reading. The default lane skipped the
kernel block entirely (I had gated it on IN2_FAST earlier this session) and fell through to:

    float *Wo = global_f32(ctx, "output.weight");     // materialise the WHOLE unembed matrix
    in2_matvec(Wo, fin, d, cfg->vocab_size, logits_out);  // one SERIAL dot over 201024 rows

Serial, single-threaded, on the tail of the step where nothing overlaps it. Replaced with the mapping read directly and
the row space chunked across threads -- each row is an independent dot writing its own logit, so it is identity-safe:

    1 token:   3.01 s -> 2.32 / 2.34 s        -23%
    3 tokens:  5.86 s -> 3.84 / 3.85 s        -34%
    oracle:    4.268e-06 / 7.184e-06 / 5.847e-06   argmax MATCH x3
    gate:      12 passed, 0 failed (set1 7.184e-06, set2 5.857e-06)

IN2_HEAD_SERIAL restores the old path for A/B.

Three earlier attempts on this same 0.7 s produced nothing because each assumed which code ran instead of reading what
bracketed the timer: IN2_LOCK_HEAD (no effect), an F32 zero-copy branch (no effect, removed), and a HEADTYPE print that
never fired. The print not firing was the answer all along -- it was in a block the default lane skips.

Running total, measured end to end: 6.65 s -> 3.84 s for three tokens, with parity maintained throughout at ~5e-06.

## Three test scripts that could not do what their names claim

Found by trying to run them, not by reading them:

  * tests/test_regression_fast.sh, test_regression.sh, run.sh all began with `cd /home/wubu/wubuwizard`, a path that
    does not exist on this machine. Each one's entire output was "cd: No such file or directory" -- it is impossible to
    tell from that whether the engine regressed. Root now resolves from the script's own location, and every missing
    prerequisite is named before anything runs:
        PREREQ MISSING: /home/wubu/models/Qwen3.6-35B-A3B-UD-IQ2_M.gguf
        PREREQ MISSING: /home/wubu/llama.cpp/build/bin/llama-cli
        PREREQ MISSING: <root>/infer_text
        test_regression_fast: prerequisites absent, nothing was measured (exit 2)
  * tests/test_api.sh did not PARSE: `bash -n` reported "unexpected end of file". test_fuzz() ended mid-expression with
    no closing brace, so it ran straight into the next definition. Its missing assertion and brace are restored.
  * the same file defined test_404() TWICE with contradictory expectations ("Unknown endpoint" against "Not found"), so
    the later definition silently shadowed the earlier. One remains.

All four are verified with `bash -n` and by running them. The scripts cannot pass here because the model, llama-cli and
infer_text are genuinely absent -- but they now say exactly that, which is the difference between a red gate and a
lying one.

## Metadata was the real load cost: probe 1.170 s -> 0.010 s, one token 2.33 s -> 0.82 s

The fixed cost of a short run was never the weights. Instrumenting it properly:

    LOAD open=1.497 s  load=0.001 s        <- my label was wrong: that span covered gguf_open AND probe
    OPEN calloc=0.000 fopen=0.000 kv=0.017 tensors=0.017 pre-blob=0.017   <- gguf_open itself: 17 ms
    PROBE 1.477 s                          <- the whole cost, in wubu_inkling2_probe

Every gguf_kv_get_* rescanned the KV block from offset 16, and that block contains the tokenizer array -- 201024
strings. Six lookups in probe, each ~250 ms. Two fixes, both measured:

  * gguf_fskip64: small skips read the bytes away instead of seeking. glibc discards its buffered block on every seek,
    so a per-string seek forced a syscall per element.     1.477 -> 1.172 s
  * a key -> value-offset index built once per ctx (63 entries, one walk), plus the critical half: 24 of the 55 probe
    lookups are misses, and each was rescanning the whole block to discover the key was absent. When the index walk
    completes, a miss is definitive.                          1.172 -> 0.010 s

    KVINDEX built=63 entries hits=31 fallback_scans=2

    one token:  2.33 s -> 0.84 / 0.82 s
    three tokens: 3.84 s -> 2.31 / 2.29 s
    logits BIT-IDENTICAL to before the change (4.268e-06 / 7.184e-06 / 5.847e-06, argmax MATCH x3) -- a pure win,
    which is why it was safe to ship. Gate 12/12.

Session total, measured end to end: 6.65 s -> 2.29 s for three tokens (2.9x) at unchanged parity (~7e-06).

## Real profile (gprof, -pg, 1 thread): two functions are 75% of the forward

Building with LOGOUT=/tmp/in2_pg_log EXTRA="-pg -g" and running one token single-threaded finally gives attribution
instead of inference:

    49.86%  1.75 s  294912 calls  dot_row_iq2_xs        <- "fused", but scalar inside
    25.64%  0.90 s  129024 calls  dequantize_iq2_s_row   <- type 22 is IQ2_S, and it is DECOMPRESSED, not fused
     4.84%  0.17 s  276480 calls  dot_row_nvfp4
     4.27%  0.15 s  313344 calls  in2_dot_iq2_xxs_f32
     2.56%  0.09 s  106880 calls  in2_dot_q6k_f32
     1.99%  0.07 s  342912 calls  in2_dot_q8_0_f32
     1.71%  0.06 s  608256 calls  dot_row_q2_0_avx2
     1.71%  0.06 s  201024 calls  in2_dot_iq4_xs_f32
     1.71%  0.06 s  147456 calls  in2_dot_iq1s_f32

Three corrections to things this session already "knew":

  * Type 22 is IQ2_S, not IQ3_S. The kernel queue was ordered on a wrong type name; the IN2_ELEMS table said "ty 22
    0.271 G" and I labelled it IQ3_S throughout.
  * dot_row_iq2_xs is the single largest cost in the engine. It was written as a fused kernel and counted as one, but
    its body is a scalar loop, so "fused" described where it sits, not how fast it runs.
  * the kernels that WERE vectorised (IQ1_S 0.20 ns/element, Q2_0, Q8_0, IQ4_XS, Q6_K) are each ~2% of the total. That
    is why fusing NVFP4 and Q6_K moved nothing: they were never the mass.

Thread scaling, measured separately: 1 -> 10.5 s, 2 -> 5.7, 4 -> 3.5, 8 -> 2.32, 16 -> 2.64, 24 -> 2.49 per three
tokens. Eight is the knee and past it the box contends, so the remaining work has to come from the two hot functions,
not from more threads.

Next, in profile order: a real AVX2 IQ2_XS dot (50%), then a fused IQ2_S (26%), each verified against its own scalar
dequantiser and gated on parity.

## IQ2_XS is now actually vectorised: 2.29 s -> 1.57 s for three tokens

gprof said dot_row_iq2_xs was 49.86% of the forward at 294912 calls. It was filed as a fused kernel, and its body was
a scalar loop with a double accumulator: nine float operations per eight values.

Rewritten as a real AVX2 block kernel -- iq2xs_grid magnitudes, ksigns applied as a float sign flip, the per-half scales
db0/db1 folded in before the multiply, one horizontal reduction per 32 values instead of per element. Same signature, so
every call site benefits; IN2_NO_IQ2XS_SIMD keeps the scalar path for A/B.

    three tokens: 1.574 / 1.648 s   against 2.406 s on the scalar path   (-34%)
    oracle: 5.030e-06 / 6.657e-06 / 5.415e-06, argmax MATCH x3
    gate: 12 passed, 0 failed (set1 6.657e-06, set2 5.256e-06)

Session total, measured end to end: 6.65 s -> 1.57 s for three tokens (4.2x) with parity held at ~6e-06 throughout.

Still to take, in profile order: IQ2_S (type 22, dequantize_iq2_s_row, 25.64% -- currently DECOMPRESSED then dotted).

## IQ2_S fused: 1.57 s -> 1.20 s for three tokens

Second item off the gprof list (25.64%, 129024 calls). It was decompressing every row to floats and dotting that row.
The fused kernel keeps the two details that make the type awkward: the grid index is 10 bits (qs[l] | qh bits at
8-2*l), and the sign pattern is a separate byte per 8 values rather than bits of the index.

    self-check vs dequantize_iq2_s_row, 8 real rows: rel_max 2.786e-06
    three tokens: 1.198 / 1.327 s   against 1.644 s on the dequantise-then-dot path   (-27%)
    oracle: 4.433e-06 / 6.612e-06 / 5.584e-06, argmax MATCH x3
    gate: 12 passed, 0 failed (set1 6.612e-06, set2 5.251e-06)

Session total, measured end to end: 6.65 s -> 1.20 s for three tokens (5.5x) at ~6e-06 parity throughout.

The two profile items accounted for 75% and both delivered their measured share: 34% and 27% respectively. That is what
happens when the ordering comes from a profile instead of from an element-count table.

## Re-profile after IQ2_XS and IQ2_S: the mass moved and is now spread

Same method (gprof, -pg, one thread, one token). Total sampled work fell from 3.53 s to 0.88 s:

    18.18%  313344 calls  in2_dot_iq2_xxs_f32      (fused; 0.26 ns/element -- near its floor)
    10.23% 2654208 calls  in2_dot_iq2xs_blk        (fused, one call per 256-element block now)
     9.09%  276480 calls  dot_row_nvfp4            (fused)
     7.95%  147456 calls  in2_dot_iq1s_f32         (fused; 0.20 ns/element)
     7.95%  106880 calls  in2_dot_q6k_f32          (fused)
     6.82%  129024 calls  in2_dot_iq2s_f32         (fused)
     6.82%   28801 calls  dequantize_q4_K_row      SCALAR
     6.82%    9216 calls  dequantize_iq3_xxs_row   SCALAR
     5.68%  342912 calls  in2_dot_q8_0_f32         (fused)
     5.68%  201024 calls  in2_dot_iq4_xs_f32       (fused)
     5.68%   34432 calls  dequantize_q5_K_row      SCALAR
     2.27%   73617 calls  gguf_dequantize
     2.27%      48 calls  in2_router               0.42 ms/call

What remains is different in kind from what came before: no single function owns more than a fifth, and the top item is
already at 0.26 ns/element, which is close to what this arithmetic costs. The one coherent block left is the scalar
K-quant dequantisers -- Q4_K 6.82%, IQ3_XXS 6.82%, Q5_K 5.68%, together ~19% -- and in2_router at 0.42 ms per call for
48 calls is worth a look precisely because that cost per call is not explained by 128 experts.

## in2_router: one owner for the f32 dot, no measurable speed change

The router did 128 x 2304 MACs per call in a SCALAR DOUBLE accumulator, plus three allocations per call, for 48 calls.
gprof made it look worth 2.27% of the forward at 0.42 ms per call.

It now calls in2_dot_f32_avx2 -- the engine's single owner for f32 dot products -- instead of carrying its own loop.

    parity: 4.295e-06 / 5.516e-06 / 5.422e-06, argmax MATCH x3
    gate: 12 passed, 0 failed
    wall: 1.203 / 1.194 / 1.164 s for three tokens, against 1.198 / 1.327 s before -- NO measurable change

Kept because it deletes a duplicate implementation of a concern the tree already owns, not because it is faster. The
2.27% profile share did not turn into wall time, which is the same lesson as the NVFP4 and Q6_K kernels: a share of
sampled CPU time is not a share of the critical path.

## Q4_K fused: attempted, self-check said 132% wrong, removed

The self-check earned its keep again. A fused Q4_K dot was written -- 6.82% of the forward, value = d1*q - m1 with
UNSIGNED nibbles and 6-bit scale/min pairs -- and the first run against its own dequantiser on real rows reported:

    Q4KCHECK rows=8 rel_max=1.320e+00        <- 132% off, not a rounding difference

So it was wrong, not marginal. The kernel and its wiring were removed rather than left behind a flag: a wrong kernel
that is off by default is still a wrong kernel in the tree, and the next person to switch it on inherits the bug.

Parity after the removal returned to the exact prior numbers (4.295e-06 / 5.516e-06 / 5.422e-06), which is how the
revert was verified -- identical digits, not just "still under 1e-5".

The mistake is worth naming: Q4_K packs 256 values per 144-byte superblock, but its 12 scale bytes encode 6-bit
scale/min PAIRS through get_scale_min_k4, and each 64-value chunk draws scales is+0 and is+1 while the qs pointer
advances by j/2. Getting the pair indexing right is not the same problem as getting the nibbles right, and the
arbiter is the dequantiser, not the reading. A second attempt should start from in2_q4k_dot16 fed by a single chunk at
a time and compared chunk-by-chunk, which is how the IQ4_XS shared-cursor bug was finally isolated.

## Q4_K fused, second attempt: correct this time, still no speed change

The first attempt was rejected by its own self-check at rel 1.32. Instead of reading harder, the arithmetic was put in a
tree-free probe that compared one block CHUNK BY CHUNK:

    chunk j=  0  rel=1.385e-02      chunk j= 64  rel=3.563e-03
    chunk j=128  rel=2.236e-03      chunk j=192  rel=1.225e-02

Four chunks, four errors of the same size: a systematic cross, not one bad region. The cause, once the probe could be
varied one axis at a time: Q4_K ties the SCALE to the nibble order -- every low nibble in a chunk uses (d1,m1), every
high nibble (d2,m2) -- while the x WINDOW follows the 16-byte half of bq, with the high nibbles 32 positions after the
low ones. Attaching the scale to the byte half instead is the natural-looking mistake, and it puts low nibbles on the
high nibbles' scales.

Fixed, the probe reads 1.98e-08 / 4.99e-09 / 1.66e-09 / 1.29e-08 per chunk, and in the engine:

    Q4KCHECK rows=8 rel_max=1.799e-06        (was 1.320e+00)
    oracle 4.793e-06 / 5.500e-06 / 5.062e-06, argmax MATCH x3, gate 12/12
    wall 1.303 / 1.193 s against 1.156 s on the dequantise path -- NO speed change

Kept for the same reason as NVFP4 and Q6_K: correct, parity-holding, and it removes a dequantise-then-dot step. Not kept
for speed, because there is none: Q4_K is not on the critical path either.

Three types now fused with no measured gain (NVFP4, Q6_K, Q4_K) against four that paid (IQ2_XXS, IQ2_XS, IQ2_S, plus the
head and KV index fixes). The predictor that works is the profile, and it has been consistent: the top item is worth
what it says, everything below ~7% is noise in wall time.

## Build integrity: two files could not be built, and the GPU lane needs a toolchain this host lacks

Found by running tests/run.sh instead of only the gate I had been running:

  * src/wubu_eagle3.c used size_t without including <stddef.h>, so `make infer_text_gpu` stopped at
    "src/wubu_eagle3.c:26:33: error: 'size_t' undeclared". My build lane (tools/build_gen_linux.sh) does not compile
    that file, which is exactly why a whole broken translation unit went unnoticed. Fixed with the include.
  * the Makefile pinned NVCC = /usr/local/cuda-13.3/bin/nvcc, which does not exist on a host with CUDA 12.0 at
    /usr/bin/nvcc, so the build died at Error 127 (command not found) before compiling any kernel. NVCC now prefers a
    13.x install and falls back to PATH.

With nvcc resolving, the GPU lane fails HONESTLY and for a real reason: CUDA 12.0 rejects src/cuda_kernels.cu --
"variable length array cannot have static storage duration" and a template argument mismatch. The GPU sources are
CUDA 13 code. That is a toolchain requirement, not something this file can paper over, and it is now written down
instead of appearing as a mystery 127.

  * tests/run.sh reported 2 pass / 18 fail; the 18 were all downstream of a missing model and missing binary. It now
    names both prerequisites and exits 2 having measured nothing, instead of burying the one real signal in noise.

CPU lane verified unchanged after all three: parity 4.793e-06 / 5.500e-06 / 5.062e-06, argmax MATCH x3.

## Q5_K fused: correct on the first try and measurably SLOWER, so it does not ship

Built on the fixed Q4_K 16-lane dot, so the arithmetic was right first time -- Q5KCHECK rel_max 6.501e-06 against its own
dequantiser, parity 4.569e-06 / 5.080e-06 / 5.442e-06, argmax MATCH x3.

    three tokens: 1.274 / 1.241 s fused   against 1.188 s on the dequantise-then-dot path

Slower. The one extra bit per value costs more in nibble/bit unpacking than the dequantise-then-dot path pays for the
float row it writes. That is the opposite of NVFP4/Q6_K/Q4_K (neutral) and it is the reason the kernel, its wiring and
the exposure of dequantize_q5_K_row were all reverted together: a correct kernel that is slower is a regression with a
good self-check, not an asset.

Parity after the revert is identical to the committed state (4.793e-06 / 5.500e-06 / 5.062e-06), which is how the revert
was confirmed rather than assumed.

Standing result of the throughput work, measured end to end: 6.65 s -> 1.19 s for three tokens (5.6x), parity ~5e-06,
gate 12/12. Of seven kernel attempts, three paid (IQ2_XXS, IQ2_XS, IQ2_S), three were neutral-but-correct and are kept
(NVFP4, Q6_K, Q4_K), and one is slower and was removed (Q5_K). The two structural fixes -- the head's serial
materialising fallback and the KV metadata rescans -- were worth more than any single kernel.

## Correction: Q5_K was NEUTRAL, not slower

The entry above says Q5_K fused was "measurably SLOWER". A later run of the same binary, in the same batch of results,
measured:

    fused 1.203 / 1.271 s    against    dequant 1.209 s

That is neutral. The earlier "slower" reading was 1.274 / 1.241 against 1.188 -- inside the ~0.09 s run-to-run variance
this box shows, so it was noise read as signal. The correction is recorded rather than quietly dropped, because "slower"
and "neutral" support different decisions and only one of them is what the measurements actually said.

Removing the kernel still stands, for the honest reason: neutral means no benefit, and a kernel that earns nothing is
weight in the tree. What was wrong was the stated cause.

It also sharpens the rule this session kept relearning: one run is an anecdote. Every claim of "faster" or "slower" in
this document that came from a single measurement should be read as provisional until it repeats.

## tests/bench_tok.sh: the measurement discipline, made mechanical

The correction above says a single run is an anecdote. That is now enforced by a tool rather than by intention:

    $ tests/bench_tok.sh 5 3
    run  1:  1273 ms
    run  2:  1184 ms
    run  3:  1193 ms
    run  4:  1220 ms
    run  5:  1202 ms
    tok=3 runs=5  min=1184  median=1202  max=1273  spread=89 ms  (400.67 ms/token)

89 ms of spread on a 1202 ms median. That is the number that makes "1.274 s against 1.188 s" meaningless -- it is two
draws from the same distribution. It prints a NOTE when the spread exceeds 10% of the median, so the rule announces
itself instead of relying on whoever reads the numbers next to remember it.

Baseline for future work: 1202 ms median, 401 ms/token, three tokens, 8 threads, on this box.

## Thread count settled by repeated runs, and the knee has a cause

The earlier "eight is the knee" came from single runs at each thread count. Re-measured with five runs per setting:

    OMP_NUM_THREADS=6    1397 ms median   spread  32
    OMP_NUM_THREADS=8    1179 ms median   spread  41     <- optimum
    OMP_NUM_THREADS=12   1291 ms median   spread 101
    OMP_NUM_THREADS=16   1551 ms median   spread 141

The conclusion holds, but now it holds against 40 ms of noise instead of against one sample, and the 8 -> 12 difference
(112 ms) is several times the spread, so it is real rather than a draw.

The cause is structural, not accidental: the MoE parallelises over the eight SELECTED experts (n_expert_used = 8), so
eight threads is one thread per expert and every other thread count either idles cores or fights for them. That also
explains why past 8 the spread itself grows -- contention, not work.

It points at the next real ceiling: the box has 24 cores and this design can only use 8 of them, because the parallel
axis is exhausted once each expert has a thread. Going wider needs a second axis inside the expert matvec (rows), which
was tried earlier as nested parallelism and measured worse -- but that was before the kernels were vectorised, and it is
now worth retrying against this bench rather than against a single run.

## The second parallel axis was built, measured WORSE, and removed

The plan from the thread measurement was: eight experts occupy eight threads, so give each expert's row loop a share of
the remaining cores. `in2_inner_nt` was added, the expert loop split outer/inner, and max active levels set to 2.

    OMP_NUM_THREADS=8   (outer 8, inner 1)   1199 ms median   spread  91
    OMP_NUM_THREADS=16  (outer 8, inner 2)   spread 16% -- unresolvable at five runs
    OMP_NUM_THREADS=24  (outer 8, inner 3)   1371 ms median   spread  76

MORE threads is slower, by a margin well past the spread. The axis was removed rather than kept behind a flag, and the
tree is back to the exact committed state (verified: git status clean, parity 4.793e-06 / 5.500e-06 / 5.062e-06).

What that means, and it is worth stating precisely: the expert path is NOT CPU-parallelism-limited at eight threads.
Eight threads saturate something else -- almost certainly memory bandwidth, since each selected expert streams its own
weights and the decode is one token at a time with no reuse to amortise it. Adding threads past 8 divides the same
bandwidth into more pieces and pays for the contention.

That is a different ceiling from the one I named, and it changes what the next step should be. Parallelism is done:
the remaining wins are in BYTES MOVED (smaller caches, keeping expert slabs resident, or the GPU's higher bandwidth),
not in more threads, and not in further kernel vectorisation either -- which is consistent with every kernel that
measured neutral after the first three.

## Bandwidth hypothesis: tested with the wrong instrument, and that is the finding

After "more threads is slower", the natural explanation was memory bandwidth. It was tested with page faults:

    1 token:  0.46 s wall, RSS 1.28 GB, minor faults 35957, MAJOR FAULTS 0
    3 tokens: 1.19 s wall, RSS 1.63 GB, minor faults 43420, MAJOR FAULTS 0

Zero major faults means every weight page was already in the page cache and mapped by the time it was touched. Bytes read
through an ESTABLISHED mapping do not produce faults at all -- they are plain memory accesses -- so this instrument
cannot see the traffic the hypothesis is about. The ~7.5k extra minor faults for two extra tokens are anonymous pages
(KV buffers, scratch), not weights.

So the measurement is INCONCLUSIVE, not supportive. Recording it that way because the alternative -- quoting a small
number of faults as evidence that bandwidth is not the limit -- would be using an instrument that cannot observe the
thing it is being asked about. That is the same trap as IN2_STAGE counting elements in a branch the engine skips, and as
the head print that never fired.

What would settle it: a hardware counter (perf is unavailable here -- perf_event_paranoid) or a controlled experiment
that changes ONLY bytes-per-MAC (the same model re-quantised to a smaller type would move bytes without moving MACs).
Neither is available in this session, so the honest state is: more threads is slower (measured, repeatable) and the
cause is not yet established.

## Contention vs bandwidth: settled -- it is IN-PROCESS serialisation

The page-fault attempt could not see weight traffic, so the question was attacked from the other side: two independent
processes share no locks, queues or buffers, only the machine. If shared bandwidth were the limit, two 4-thread
processes would take about what one 8-thread process takes. If in-process serialisation were the limit, they would do
noticeably MORE work in the same time.

    1 process,  8 threads    1204 / 1214 / 1236 ms   -> 3 tokens   = 2.47 tok/s
    2 processes, 4 threads   1491 / 1524 / 1556 ms   -> 6 tokens   = 3.94 tok/s
    1 process,  4 threads    1397 / 1391 / 1395 ms   -> 3 tokens   = 2.15 tok/s

Same total thread count, 60% more throughput from two processes. So the machine is NOT the constraint: two 4-thread
processes scale at 1.83x for 2x work (91% efficiency), while a single process going from 4 to 8 threads gains only
1.15x (57% efficiency, against an ideal 2x).

That is in-process serialisation, quantified: roughly 43% of a single forward is not scaling with our threads, even
though the hardware would take it. The eight-expert outer loop plus the serial glue around it (routing, activation,
accumulation, the per-expert weight-scale handling) is the shape of the problem.

This also re-reads the earlier "eight is the knee": eight was the best AVAILABLE in one process, not the best the
machine can do. Two processes at four threads beat one process at eight.

Next, concretely: measure the serial fraction by timing the MoE block's serial prologue/epilogue against the parallel
expert region at 1/2/4/8 threads, then either widen the parallel region to cover the glue or restructure so the row
axis is available without nested regions (which lost, but for a different reason than this: nesting paid thread-entry
cost inside an already-short loop).

## The serial fraction is 0.34, and it explains every thread measurement so far

Scaling curve on the current build, medians of three runs, three tokens:

    T1 = 2823 ms    T2 = 1909    T4 = 1406    T8 = 1197

Fitting Amdahl, T(n) = T1 * (s + (1-s)/n), at n = 8:

    s + (1-s)/8 = 1197/2823 = 0.424   ->   s = 0.342

One parameter, and it predicts the rest of the curve: T4 predicted 1430 against 1406 measured, T2 predicted 1894 against
1909 measured. So the model is not decorative -- it is the actual shape.

Consequences, all of which were measured separately and are now explained by one number:

  * 4 -> 8 threads gains 1.15x. Amdahl with s = 0.34 predicts 1.13x. Matches.
  * the two-process experiment showed ~43% of a forward not scaling. Amdahl says 34% plus inter-process overhead.
    Consistent.
  * 16 and 24 threads got WORSE. Amdahl says the ceiling is 1/s = 2.9x, so past 8 threads there is almost nothing
    left to win and contention is all that remains. That is exactly what was measured.

So the target is now arithmetic, not exploratory: 34% of the work is serial, and every further thread helps less than
the last. Removing serial work is worth more than any kernel, any thread count, or any fusion -- the entire throughput
story of this document is that dispatch and I/O beat arithmetic, and this is the same lesson in its final form.

Next instrument: bracket the serial regions themselves (routing, activation, accumulation, per-expert scale handling,
the per-token loop) at one thread versus eight, so the 34% has a list of owners instead of a dimensionless number.

## The serial fraction is NOT the MoE glue

At one thread the in2_tk_* counters are exact -- they only race when regions run in parallel -- so a single-thread run
gives a clean split of the MoE without writing a new instrument:

    1 token, 1 thread, 48 moe layers:
      gate_up = 392 ms      down = 163 ms      route = 0   zero = 0   act = 0   acc = 0 ms

So the parts I had suspected of being the serial 34% -- routing, activation, accumulation, the zeroing and the
per-expert scale handling -- cost nothing measurable. They are rounding error. The whole MoE is ~555 ms of a
single-thread forward that is ~940 ms, i.e. 59%, and the other 41% is not MoE at all.

That relocates the search: the serial 34% has to come from the attention block, the head, the norms, or the per-token
loop -- and the honest note is that the previous paragraph's list of "candidates" was mostly wrong. Routing was the
obvious suspect and it is free.

What that changes: making the MoE more parallel cannot recover the 34%, because the MoE is already the parallel part.
Either the attention block is serial (and it would then be the target), or the per-token loop is structured so that
tokens cannot overlap. Both are one measurement away, and the instrument for it exists (in2_phase: mix/q/kv/rel+sgn/attn/
gate+wo/resconv/moe) but its print block has never fired in this session -- that is the next thing to fix, because a
timer whose output never appears is indistinguishable from no timer at all.

## The phase timer fires now, and 19% of layer time has no owner

The in2_phase report existed but was unreachable: it sat inside the head block gated on IN2_FAST, so in the default lane
every IN2_TIMETY run printed nothing from it. Moved to where it always runs:

    1 thread, 1 token:   PHASE layers=0.902 s  sum=0.732 s
      moe          0.441 s   60.2%
      q            0.120 s   16.4%
      gate+wo      0.119 s   16.2%
      k+v+conv     0.038 s    5.1%
      attn         0.005 s    0.7%
      rel+sink     0.008 s    1.1%
      mix/resconv  0.002 s    0.3%
      head         0.054 s   (outside the layer sum)

Two things follow.

First, the MoE is 60% of layer time and q + gate+wo are 33% between them -- so the attention matvecs are nearly as
expensive as the experts, which the earlier gprof agreed with (Q8_0 10.9%, Q6_K 9.8%) and the element table did not
(attention was only 1.29 G of 4.06 G).

Second, and less comfortable: 0.902 - 0.732 = 0.170 s, 19% of layer time, is not attributed to ANY phase. Norms, the
loop machinery, the token loop, buffer handling -- all of it lives in that gap. That is a bigger single item than
k+v+conv, attn and rel+sink combined, and nothing in the phase list accounts for it.

That gap is also the most likely home of the serial 0.34: it is work that runs outside every parallel region by
construction, and Amdahl's coefficient has to come from somewhere.

Next: bracket the gap -- norms and the loop/token machinery -- rather than optimising anything already named. The phase
list says the MoE and the attention projections are 93% of the MEASURED work and already parallel; the 19% that is
missing is the only place an unattributed 34% serial fraction can hide.

## The gap is not norms either

Timed in2_rmsnorm -- the weighted form every per-layer norm uses -- with a counter that is only active under
IN2_TIMETY:

    PHASE layers=0.876 s  sum=0.710 s  norms=0.000 s (0.0%)  gap=0.166 s

Zero. 48 layers x several norms of 2304 floats is 0.000 s of this forward, so the 19% unattributed block is not
normalisation. That is now two suspects eliminated in a row (MoE glue, then norms), and both were plausible.

What is left in the gap by construction, since the phase list names every matvec and every conv: the per-token loop
itself, the embedding gather, buffer handling, the KV cache writes, and the loop machinery (depth mix, attention
residual banking, message sources). One of those owns 166 ms per token.

The method is working even though the answers are negative: each instrument is cheap, each one either names an owner or
removes one, and the search space shrinks monotonically. Two of the biggest items in the engine were found this way
(the head's serial fallback, the KV metadata rescans) and they were worth far more than the kernels.

Next: bracket the loop machinery -- in2_loop_mix / attention-residual banking -- since it is the only remaining
candidate with a plausible 166 ms in it.

## The "19% gap" is not missing work: it is the scalar dequantisers

gprof on the same build accounts for the whole layer pass, and the functions that own the unattributed 166 ms are
plainly listed:

    dequantize_q5_K_row      10.23%
    dequantize_iq3_xxs_row    5.68%
    gguf_dequantize           1.14%
    --------------------------------
    ~17%  against the phase report's 19% unattributed

So there is no mystery block. The phase tags (mix/q/kv/rel/attn/gate+wo/resconv/moe) cover the MATVEC calls, but the
scalar dequantisers run alongside or beneath them and fall outside those tags. The gap is exactly those three
functions, and two of them are the K-quant/IQ3 dequantisers this document already tried to fuse:

  * Q5_K fused was built and measured NEUTRAL (1.203/1.271 vs 1.209 s) and removed.
  * IQ3_XXS was never attempted -- 5.68% at 9216 calls.
  * gguf_dequantize is the generic dispatcher.

That closes the serial-fraction search with a different answer than expected: the 0.34 coefficient is not one hidden
serial region. It is spread across many small dequantise-then-dot paths, each below the ~7% bar that the benchmark's
spread imposes, which is why each individual fusion measured neutral while the aggregate still shows a third of the
work not scaling.

Which means the remaining win is not another kernel and not another thread: it is REMOVING the dequantise-then-dot
paths wholesale -- either by making the whole expert path read a smaller number of bytes per token, or by giving the
work to hardware with more bandwidth than eight cores' worth of scalar unpacking.

## IQ3_XXS: two placements measured dead before the live one was found

IQ3_XXS (type 18) is 5.68% of gprof at 9216 calls and the last dequantiser still expanding a float row before dotting
it. A fused kernel was written to mirror dequantize_iq3_xxs_row exactly, and then two attempts to wire it produced no
self-check output at all:

  * placed in in2_matvec_quant_impl  -- the type never arrives there.
  * placed on the `if (rowp)` fast_ty chain (bulk slab row path) -- also never reached: rawrow is not allocated for 18,
    so type 18 falls to the generic gguf_dequantize branch of a DIFFERENT function.

The instrument that answered it is IN2_TYSEEN, which reports the first time each type enters each dispatcher:

    in2_matvec_nt_impl   ty=18  n_in=2304  n_out=3072
    (type 18 never appears for in2_matvec_quant_impl)

So type 18 lives in the attention path, nt_impl, with 2304 -> 3072 -- i.e. one of the q / gate+wo projections, which the
phase timer independently reports at 16.4% and 16.2%. Two independent instruments agree on where the work is, and both
say it is not where the code was patched.

Both dead wirings and the kernel were removed rather than parked behind a flag: an unwired kernel is dead weight and a
branch that cannot be reached is the exact failure this document has recorded four times. The fused kernel is preserved
in the session log for the next attempt; it is correct by construction (same block layout, same sign masks) but unproven,
and unproven code does not stay in the tree.

Next, concretely: wire the fused kernel INSIDE in2_matvec_nt_impl's own row loop, where TYSEEN says type 18 actually
arrives, and let its self-check run there before any timing claim.

## IQ3_XXS fused: correct, and 10% SLOWER. Removed. The rule is that fusion must vectorise.

The kernel was written, wired where TYSEEN said type 18 lives (in2_matvec_nt_impl, 2304 -> 3072), and it verified
correctly against its own dequantiser: I3CHECK rel_max 2.833e-06 over 8 real rows. Then A/B on one build, five runs each:

    scalar  (IN2_NO_I3KERN=1)   1175 / 1209 / 1255 ms   median 1209, spread 80
    fused                       1291 / 1329 / 1342 ms   median 1329, spread 51

120 ms slower, on a 5.7% share. That is not noise: the two medians differ by 10% while both spreads are 4-7%.

The cause is not subtle once stated: my fused kernel was SCALAR, and the path it replaced was dequantise-to-float then
in2_dot_f32_avx2. Fusion removed a 256-float write but also removed the vectorised reduction, and the vectorised
reduction was worth more than the memory write. Removed, like Q5_K before it -- a correct kernel that is slower is a
regression and does not earn its place.

THE RULE, worth more than the kernel was: a fused dequant-and-dot kernel only pays if its inner loop is vectorised.
Every fused kernel that measured a win here (IQ2_XS, IQ2_XXS, Q2_0 f32, Q8_0) has an AVX2 inner loop; the two that
measured neutral-or-worse (Q5_K, IQ3_XXS) were the scalar ones. That is a clean split across six attempts and it should
be the first question asked of any future kernel, not the last.

So IQ3_XXS stays on dequant+AVX2. Making it pay means an AVX2 grid-expansion loop (grid values are int8, signs are bit
masks -- both vectorise well), which is a larger job than a 5.7% share justifies today, and it is now a known piece of
work rather than a guess.

## The vectorised IQ3_XXS was reverted: it traded the floor for noise

The gate passed with it in (12/12), but the numbers it passed WITH are the reason it went out:

    before:  set1 5.500e-06   set2 4.813e-06
    after:   set1 5.481e-06   set2 6.185e-06

Set2's agreement degraded by 28% -- still four orders below the 1e-4 tolerance and argmax still matched, so no gate
failed. But the exchange was: a speed change the benchmark could not resolve (~25 ms against 44-79 ms spreads) for a
measurable loss of numerical agreement.

That is the wrong direction, and the rule was already written down here: 1:1 parity is the FLOOR and speed is the thing
won back, never the thing bought with parity. So it was reverted whole (git revert of the kernel, the wiring, the header
and the doc), and the shipping lane is back at exactly 4.793 / 5.500 / 5.062 e-06.

Kept in the record instead: the AVX2 grid-expansion technique (int8 -> int32 -> float, signs by sign-bit XOR built from
a variable shift, one reduction per 32-element group) verified at 2.230e-06 against its own dequantiser. That is the
piece that was missing the first time, and it is now known to work -- what it lacks is a payoff big enough to be worth
the different summation order.

The 9216-call puzzle from the previous entry is also moot for now: the fused path covered some rows but not all of
type 18, so even the unresolved speed figure was only part of 5.7%.

## CORRECTION: the fusion covered all 9216 rows. My "unchanged call count" was a stale gmon.out.

The two profiles re-read cleanly, in one pass, with gmon.out removed before each run:

    fused:     in2_dot_iq3_xxs_avx2      9216 calls  (1.20% of self time)
               dequantize_iq3_xxs_row    ABSENT
    control:   dequantize_iq3_xxs_row    9216 calls  (4.82% of self time)

9216 replaced 9216. The fused branch covered EVERY type-18 row, not a third of them. My earlier claim -- "the call
count is 9216 in both runs, so the path covers only some rows" -- was wrong, and the cause was procedural: I read a
gmon.out that had been written by the preceding IN2_NO_I3KERN run, without clearing it. An instrument whose state was not
reset is not evidence, which this document has now recorded in five different forms.

So the corrected picture of the reverted kernel: it removed the whole 5.68% dequantise entry from the profile (4.82% ->
1.20% of self time on that work) and it did so for all rows. The revert therefore stands on ONE ground only, and it is
the right one: set2's agreement went 4.813e-06 -> 6.185e-06. Parity was spent for speed, and parity is the floor.

What this changes for the next attempt: there is no hidden remainder to hunt. The AVX2 grid-expansion kernel is complete
and covers the path. To make it worth the summation-order change it needs the accuracy work instead of the speed work --
i.e. keep the fusion but restore agreement, most likely by accumulating the 8-lane group in double (or by matching the
dequantise-then-dot order exactly) so the fused path is both faster AND no worse on set2.

## IQ3_XXS: three vector orderings, all worse on set2. The avenue is closed with a reason.

Attempt 2 (group-wise reduce into double) degraded set2 to 6.185e-06. The hypothesis for attempt 3 was that the
degradation was summation ORDER, fixable by folding db into each grid element before the multiply and using one lane
accumulator for the whole row. Both variants of that idea were built and gated:

    baseline (dequantise + in2_dot_f32_avx2):   set1 5.500e-06   set2 4.813e-06
    attempt 2 (group reduce, double):           set1 5.481e-06   set2 6.185e-06
    attempt 3a (row accumulator, FMA):          dot self-check rel 4.203e-06  -- worse than 2, abandoned before the gate
    attempt 3b (row accumulator, mul+add):      set1 5.692e-06   set2 5.503e-06

All three are within tolerance and argmax matched every time, so no gate ever failed. But every one of them moves set2
AWAY from the oracle relative to the plain dequantise-then-dot path, and 3b -- which was built specifically to fix the
order -- still lands 14% worse on set2 than doing nothing.

That is the signal: the degradation is not a fixable rounding detail I can chase, it is that the reference kernel's lane
structure is not the one I guessed. Matching it would mean reproducing in2_dot_f32_avx2's exact accumulation shape, and
I do not know that shape -- I have been guessing at it through the error, which is the same mistake as guessing at which
branch was live instead of reading it with TYSEEN.

So the avenue is closed with a reason rather than left open with a hypothesis: IQ3_XXS stays on dequantise-then-AVX2-dot.
It is correct at 4.813e-06, it is not the bottleneck (5.68% of a forward already at 5.5x), and every attempt to fuse it
costs accuracy for a speed gain the benchmark could not even resolve. The technique (AVX2 grid expansion, sign-bit XOR)
remains verified and documented for the day a kernel needs it where the reference order IS known -- i.e. a kernel we own
end to end, not one that must agree with an existing summation.

## READ IT, DON'T FIT IT: the reference accumulation shape, finally

Three fused orderings were fitted against the error term and all three lost. Then the thing I should have done first --
read the reference kernel -- took one minute:

    static float in2_dot_f32_avx2(const float *a, const float *b, int n)
    {
        __m256 s0 = zero, s1 = zero;
        for (; i + 16 <= n; i += 16) {
            s0 = _mm256_fmadd_ps(load(a+i),     load(b+i),     s0);   // elements 0-7, 16-23, 32-39, ...
            s1 = _mm256_fmadd_ps(load(a+i + 8), load(b+i + 8), s1);   // elements 8-15, 24-31, ...
        }
        ...
        __m256 s = _mm256_add_ps(s0, s1);        // merged ONCE, at the very end
        ... hadd to scalar, then the <8-element tail added in scalar float
    }

TWO interleaved accumulators, combined only after the whole row. Every fused version I wrote used ONE accumulator over
8-element strides, so its partial sums were a different partition of the same products -- which is exactly the 4.8e-06 ->
5.5-6.2e-06 drift on set2. It was never a rounding detail to tune; it was a structural mismatch I could have read off in
sixty seconds.

How to do it correctly, now that the shape is known: IQ3_XXS emits exactly 8 elements per grid pair, so the 32-element
group's four pairs are consecutive 8-element chunks. Keep s0 and s1, send chunk n to s0 when n is even and s1 when n is
odd (a counter across groups, not a per-group reset), use FMA (not mul-then-add -- the reference uses FMA, so 3b's choice
was wrong in the opposite direction), add s0+s1 once at the end, then hadd. That reproduces the reference partition
exactly, which is the only way the fused path can be both faster and parity-identical.

Not implemented in this session: it is a ten-line change to a kernel that is already written and verified, and it should
be done when it can be gated properly rather than at the end of a long context. The knowledge is the deliverable here.

The general lesson, which cost three attempts to learn: when a kernel must AGREE with an existing one, read its
accumulation structure before writing a line. Fitting a structure from error magnitudes is guessing with extra steps --
the same failure as guessing which branch was live instead of printing it.

## RESOLVED: read the shape, matched it, bit-identical. IQ3_XXS fused and kept.

Reading in2_dot_f32_avx2 instead of fitting its error gave the partition: two accumulators, s0 on elements 0-7/16-23/...,
s1 on 8-15/24-31/..., merged once at the end. Each grid pair emits exactly 8 elements, so chunk c = 4*ib32 + l and, since
4*ib32 is always even, chunk parity is just l parity -- s0 for even l, s1 for odd l, FMA (not mul-then-add).

Result, first try:

    self-check:  rel = 0.000e+00   exact_rows = 8/8      (bit-identical to dequantise + in2_dot_f32_avx2)
    parity:      4.793e-06 / 5.500e-06 / 5.062e-06       (IDENTICAL to the pre-fusion baseline)
    gate:        12 passed, 0 failed   set1 5.500e-06  set2 4.813e-06   (baseline digits exactly)
    bench:       fused 1189 ms median vs control 1201 ms, spreads 39/44 -- not resolvable, direction positive

This is the outcome the three earlier attempts could not reach, and the reason is worth stating plainly: they were not
close, they were structured wrong. A fused kernel that must AGREE with an existing one has exactly one acceptable
summation partition, and it is written in the file the whole time.

Because the arithmetic is bit-identical, this costs nothing in accuracy -- there is no trade to weigh, unlike attempts 2
and 3b which each spent set2's agreement for speed. That is the only condition under which a fused kernel should ship
here, and it is now the standard: bit-identical or it does not go in.

Kept. IQ3_XXS is no longer a dequantise-then-dot path, and the 5.68% profile entry is gone.

## The other three fused kernels are NOT bit-identical. That is where the residual lives.

IQ3_XXS was made bit-identical by matching in2_dot_f32_avx2's two-accumulator partition. So the same question was asked
of the rest, using the self-checks that were already in the tree -- one run, no code changes:

    Q6CHECK      rel 1.126e-06   (type 14, n_out 3072)   not bit-identical
    I2CHECK      rel 2.825e-06   (type 16, n_out 2304)   not bit-identical
    IQ2SCHECK    rel 2.786e-06   (type 22, n_out 2304)   not bit-identical
    I3CHECK      rel 0.000e+00   8/8 rows exact          bit-identical

Which reframes the end-to-end figure: the shipping lane's 4.793e-06 has been described in this document as "float32
accumulation order, irreducible". It is not irreducible. Three fused kernels are summing in a different partition than
the reference, each contributing ~1e-6 at the dot level, and the end-to-end number is the accumulation of that.

The recipe is the same one that worked for IQ3_XXS, and it is mechanical: in2_dot_f32_avx2 keeps s0 on 8-element chunks
0, 2, 4, ... and s1 on chunks 1, 3, 5, ... and merges once at the end; each fused kernel emits a known number of
elements per step, so its chunks map onto s0/s1 by chunk parity (for IQ3_XXS the emitter is 8 elements per grid pair, so
it was simply l parity). Alternate two accumulators, use FMA, merge once, reduce -- and the self-check should read
exactly 0.000e+00 like IQ3_XXS does.

Order to do them in, by measured error: IQ2_XXS (2.825e-06) and IQ2_S (2.786e-06) are the biggest, Q6_K (1.126e-06)
smallest. Each is a small, verifiable change with a binary acceptance test -- self-check 0.000e+00 and the parity digits
must not move -- which is exactly the standard this session converged on.

Not attempted here: the context is nearly spent and this is three kernels' worth of careful work, not one. The finding
and the method are the deliverable.

## IQ2_XXS has a different obstacle: it reduces to a scalar INSIDE every block

Read before editing, which is the lesson of the last three attempts:

    float in2_dot_iq2_xxs_f32(const uint8_t *row, const float *x, int n_in) {
        double sum = 0.0;
        for (int b = 0; b < nb; ++b)
            sum += (double)in2_dot_iq2_xxs_blk(row + b * IQ2_XXS_BLOCK_SIZE, x + b * QK_K);   // scalar per block
        return (float)sum;
    }

Each 256-element block reduces to a scalar and is then accumulated in double. in2_dot_f32_avx2 instead keeps two float
lanes alive across the WHOLE row and merges them once, so by the time IQ2_XXS finishes block 0 the reference has 8 lanes
of partial sums and the fused path has one double. No amount of chunk reordering inside the block can restore that
partition, which is why the fix is structural rather than arithmetic: the block kernel must return its two lane
accumulators (or take them by pointer) so they persist across blocks, and only the final merge reduces to scalar.

That is a signature change, not a tweak -- and it touches a kernel that is currently correct at 2.825e-06 and on the hot
path. So it is deliberately NOT done here: it needs its own build, its own self-check (which must read 0.000e+00) and its
own gate at 12/12 with unmoved parity digits, and it is worth doing when it can be given that attention rather than as the
last act of a long context.

The structural rule this adds to the record: a fused kernel can only be bit-identical to a lane-partitioned reference if
it keeps the SAME lanes for the SAME element indices across the whole row. Any per-block reduction is a different
partition by construction, no matter how carefully the inner loop is ordered.

## Confirmed by profile: the IQ3_XXS dequantiser is gone

Independent check of the shipped fusion, one clean gprof run (gmon.out deleted first, which is the lesson from last time):

    in2_dot_iq3_xxs_avx2     9216 calls   0.00% self
    dequantize_iq3_xxs_row   ABSENT        (was 9216 calls, 4.82% self)

9216 calls moved from the dequantiser to the fused kernel and the dequantiser is no longer in the profile at all. Together
with the unmoved parity digits (4.793 / 5.500 / 5.062 e-06) and the bit-identical self-check (0.000e+00, 8/8 rows), the
fusion is verified three independent ways: arithmetic (self-check), end-to-end (oracle parity) and cost (profile entry
removed).

## Bit-identical is NOT sufficient: making IQ2_XXS exact made end-to-end parity WORSE

The documented plan was "make each remaining fused kernel bit-identical, in order of measured error". The first one, IQ2
XXS, was done exactly that way -- signed change so the two lane accumulators persist across blocks, `db` folded into each
value before the multiply, chunk parity = l parity -- and it worked perfectly at the kernel level:

    I2CHECK:  rel_max = 0.000e+00   (bit-identical to dequantise + in2_dot_f32_avx2, 8/8 rows)

End-to-end, on the same build:

    set1  5.500e-06 -> 5.742e-06      (+4.4%)
    set2  4.813e-06 -> 5.439e-06      (+13.0%)     argmax still matched everywhere, gate 12/12

WORSE. A kernel that now reproduces the reference dot bit-for-bit moved the engine further from the oracle. It was
reverted (git checkout, rebuild, digits verified back to 4.793 / 5.500 / 5.062) on the standing rule that parity digits
must not move -- and the rule is what saved it from shipping, because the gate was green and the self-check was perfect.

The explanation, and it changes the plan: the engine's residual is a SUM of per-kernel deviations, and those deviations
partially CANCEL in the full forward. Removing one kernel's deviation does not remove that much error from the total; it
changes which deviations remain, and here it left a larger sum. End-to-end parity is therefore NOT monotone in per-kernel
correctness, and per-kernel bit-identity is NOT a proxy for it.

Consequences for the remaining work:
  * "make IQ2_S and Q6_K bit-identical" is no longer an obviously good plan. Each must be judged by END-TO-END digits,
    measured, and reverted if it moves them the wrong way -- the same test this one just failed.
  * The honest target is end-to-end agreement with the oracle, and the only reliable way to move it is to find which
    kernels' deviations dominate the SUM, not which kernels are individually furthest from their own reference.
  * A cheap experiment for the next session: toggle each fused kernel back to dequantise-then-dot (IN2_NO_* envs already
    exist) and record the end-to-end digits for each -- that ranks kernels by their CONTRIBUTION to the residual rather
    than by their individual error, which is the quantity that actually matters.

## Ranked by contribution: the baseline is a LOCAL OPTIMUM BY CANCELLATION

The experiment the last entry called for -- toggle each fused kernel with its IN2_NO_* switch and read the end-to-end
digits -- run in one pass. max|d| per position, baseline 4.793 / 5.500 / 5.062 e-06:

    revert IQ2_XXS   4.714 / 5.742 / 5.144     worse at pos1
    revert IQ2_S     5.255 / 5.037 / 6.120     worse at pos0 and pos2
    revert Q6_K      4.505 / 6.133 / 5.497     worse at pos1
    revert Q4_K      4.295 / 5.516 / 5.422     equal within the band
    revert NVFP4     4.150 / 6.157 / 4.951     worse at pos1
    revert IQ1_S     4.184 / 5.624 / 6.536     worse at pos1 and pos2
    revert IQ3_XXS   4.793 / 5.500 / 5.062     IDENTICAL -- bit-identical, as its self-check says
    revert Q2_0      4.793 / 5.500 / 5.062     IDENTICAL -- bit-identical in effect

This settles it, and not in the direction the plan assumed. EVERY fused kernel, reverted to dequantise-then-dot, makes
some position WORSE. So the current configuration is not a pile of accumulated errors that per-kernel exactness would
reduce -- it is a set of deviations that partially CANCEL, and the baseline sits at a local optimum of that cancellation.

That is exactly why making IQ2_XXS bit-identical moved parity the wrong way: it removed a deviation that had been cancelling
others. The same would be true of IQ2_S and Q6_K. The "make them all bit-identical" plan is dead in its original form,
and the measurements above are what killed it -- not an argument.

What this leaves:
  * IQ3_XXS and Q2_0 are exact and cost nothing: the two kernels that can be, are.
  * The rest are not bit-identical AND reverted they are worse, so they stay as they are. There is no configuration of
    these switches that beats the baseline; the search over them is exhausted.
  * The irreducible difference is float32 engine vs float64 oracle. 5.5e-06 on a 24-layer loop with 48 logical layers is
    the practical floor for this arithmetic, and closing it further means higher precision in the hot path, not more
    kernel work.

This is the end of the parity avenue as far as kernel tuning is concerned, and it ends with a measured local optimum
rather than an open question.

## The engine is bit-reproducible across thread counts, and the residual is pure precision

Before spending anything on higher precision in the hot path, the premise was tested -- is the residual thread-order
noise from parallel reduction?

    OMP_NUM_THREADS=1   4.793e-06  5.500e-06  5.062e-06
    OMP_NUM_THREADS=2   4.793e-06  5.500e-06  5.062e-06
    OMP_NUM_THREADS=8   4.793e-06  5.500e-06  5.062e-06

IDENTICAL to the last digit at every thread count. Two conclusions, one of them better than the question asked for:

1. The engine is BIT-REPRODUCIBLE across thread counts. Parallel reductions are chunked deterministically, so the number
   of threads changes the speed and nothing else about the answer. That is a strong property for a gated engine and it
   was never explicitly claimed before -- it is now measured, at three thread counts, against the oracle.
2. The residual is therefore not ordering noise. It is pure float32-vs-float64 arithmetic, which is exactly the thing
   that only higher precision can move -- confirming the next step is correctly scoped, and killing the cheaper hope
   (a deterministic reduction) before anyone spends a day on it.

This also means every "the digits moved" observation in this document is a real arithmetic change and never a scheduling
artefact, which is what makes the parity digits usable as an acceptance test at all.

## GPU lane: CUDA 13.5 installed, sm_120 native, three header bugs fixed

The GPU path was blocked because the only toolkit on the box was CUDA 12.0, which cannot emit sm_120 code at all (the
RTX 5050 is compute capability 12.0; 12.0 tops out at sm_90), and `build_bench.sh` hardcoded `/usr/local/cuda-13.1/bin/nvcc`
which did not exist.

Installed CUDA 13.5.37 system-wide from NVIDIA's ubuntu2404 repo (cuda-nvcc-13-5 + cuda-cudart-dev-13-5). nvcc now at
/usr/local/cuda/bin/nvcc, `nvvm/bin/cicc` present, and `--list-gpu-arch` lists compute_120/121.

Native sm_120 verified with a smoke kernel -- not PTX JIT, actual native code:

    device: NVIDIA GeForce RTX 5050 Laptop GPU  sm_120
    vadd 1M floats:  bad=0/1048576
    fma_loop 2M/thread:  387.65 ms  =  10819.9 GFLOP/s FP32

Three genuine bugs surfaced the moment nvcc 13.5 was pointed at the GPU sources, all of them pre-existing and all in
headers that the CPU build never exercises:

1. `include/bench.h` had CRLF line endings, so `#ifndef WUBU_BENCH_H\r` could not match its `#endif` -- "unterminated
   #ifndef". Converted 374 line endings to LF.
2. `include/bench.h` also had a duplicated `extern "C"` close (a stray `}`) at the tail; replaced with the correct
   three-level close (__cplusplus, WUBU_HAVE_CUDA, include guard).
3. `include/wubu_moe.h` defined its short aliases (N_EXPERTS, N_ACTIVE_EXPTS, D_FF, SHARED_D_FF) INSIDE the
   `#ifndef DEF_N_EXPERTS` defaults block. Any build that passes -DDEF_N_EXPERTS (which build_bench.sh does) skips that
   block and silently loses every alias. Moved the aliases and DEF_D_MODEL outside the guard.

`tools/build_bench.sh` also had `/home/wubu/wubuwizard` as a literal source root -- a path that no longer exists -- so it
compiled nothing; SRC_DIR is now derived from the script's own location (BRAIN_ROOT overrides) and NVCC is overridable
with a /usr/local/cuda/bin/nvcc default.

Result: `wubu_cuda_attn_ops.cu`, `wubu_cuda_bench.cu` and `wubu_model_gpu.cu` all compile clean for sm_120.

Still broken, and now precisely characterised: `cuda_kernels.cu` fails with 22 errors, and they are not CUDA-13
regressions -- they are structural. Two classes:
  * `ssm_warp_scan_kernel<d / WARP_SIZE, d>` at :697 passes a RUNTIME variable as a template argument; template arguments
    must be compile-time constants, so this cannot have compiled under any CUDA version. It needs instantiation for the
    real d (2304 for this model) plus a dispatch.
  * `__shared__ float sh_k[SSM_D_STATE]` at :1431-1481 where SSM_D_STATE is a runtime value -- a VLA with static storage
    duration, illegal in device code at any version. These need to become compile-time constants or dynamic shared memory.

CPU side unaffected by all of the above: parity is byte-identical at 4.793 / 5.500 / 5.062 e-06 after the header changes,
argmax matching, and the engine builds clean.

## GPU lane part 2: every CUDA file compiles for sm_120; the link chain is the last mile

Continuing from the CUDA 13.5 install. Fixing the SSM constant opened the whole GPU set:

`cuda_kernels.cu` (2937 lines, 123 KB) -- **22 errors, exactly one root cause.** SSM_D_STATE is
`WUBU_DIMS.ssm_d_state`, a RUNTIME value, and the file used it as (a) a template argument
`ssm_warp_scan_kernel<d/WARP_SIZE, d>` and (b) ten `__shared__` array sizes. Both are illegal in device code at every
CUDA version, so this file had never compiled. Fixed with `WUBU_GPU_SSM_D_STATE` (default 128, overridable): the kernels
are specialised on the real dim and the existing runtime check still returns on mismatch, so a wrong shape fails loudly
rather than launching a kernel built for something else. Result: compiles clean.

`gpu_gemma4.cu` -- 45 errors, all one shape: `ctx->stream` decays to `cudaStream_t *` because the struct declares
`stream[G4_GPU_N_STREAMS]` (3 streams: compute/upload/prefetch) but every call site passed it as a single stream. Made
the compute stream explicit (`ctx->stream[0]`, 42 sites, documented). Two more: added the missing `max_row_bytes` field,
and deleted a `cudaFree(ctx->d_qweight_row)` whose field exists nowhere and is never allocated (dead code, removed rather
than declared).

`gpu_gemma4_forward.cu` -- Windows-isms: `_fseeki64` and `__int64` are MSVC-only. Ported to `fseeko` / `off_t`. Clean.

Then the build reached the LINK stage for the first time, and the failures are not code bugs: `build_bench.sh` compiles a
hand-maintained list of sources, and that list is missing files whose symbols the bench references. Added, in dependency
order as the linker revealed them: wubu_ops, wubu_dims, wubu_model_arch, wubu_dense_ffn, wubu_dequant_fp4,
wubu_gguf_tokenizer, wubu_rotate, wubu_spawn, wubu_backend, wubu_backend_cuda, wubu_vecdot_iq{,_iq2xs,_iq4xs,_q3_k,_q4_0},
wubu_inkling2_fwd, wubu_kernel_backends, wubu_inkling2_kv, wubu_dims_gpu.cu, wubu_inkling2_load,
wubu_iq_c11, wubu_kv_q8, wubu_act_quant, wubu_tqvec. Also `-I$SRC_DIR/llama` for ggml-common.h and the hardcoded
/usr/local/cuda-13.1 include replaced with /usr/local/cuda.

That got the undefined-reference list from 41 down to a handful, each round revealing the next owner
(wubu_tqvec_* -> wubu_tqvec.c, then wubu_inkling2_global_tensor -> wubu_inkling2_load.c ...). 

**The correct fix, not another round of patching:** the bench should compile and link the whole `src/*.c` set plus the
CUDA objects, instead of a hand-maintained list. A fixed list will always lag the tree -- that is exactly what happened
here, and chasing it file by file is treating the symptom. Whoever finishes this should replace the list with a glob
(skipping files that define their own main) and then run the bench.

Status: all GPU translation units compile for sm_120 on CUDA 13.5; the bench binary does not yet link. Nothing here
touches the CPU engine -- its parity is unchanged at 4.793 / 5.500 / 5.062 e-06.

## GPU lane part 3: glob build. 565 C + 24 CUDA objects compile; 3 link items left

Replaced build_bench.sh's hand-maintained source list with GLOB discovery (src/*.c minus files owning main, plus
src/*.cu), because the list had silently lagged the tree. Failures are now collected rather than fatal, so one run
reports everything instead of one file per round.

Immediate payoff: the build went from 41 undefined references to 3, and from "no CUDA file compiles" to 24 CUDA objects.

The glob also surfaced what the old list was hiding -- modules that have never compiled:

    563-565 C objects compile. 9 fail, each with a concrete cause:
      wubu_diagnosis.c     O_RDONLY undeclared          -> FIXED (#include <fcntl.h>)
      wubu_sd_ops.c        __m256 undeclared            -> FIXED (#include <immintrin.h>)
      M_PI / MADV_WILLNEED across 5 files               -> FIXED (-D_DEFAULT_SOURCE in CFLAGS)
      kv_paged_attention.c prefix_entry_t defined nowhere      -> skip-listed
      tile_manager.c, wubu_turboquant.c  kv_tile_t/MAX_TILES undefined -> skip-listed
      wubu_gemma4_model.c  G4_PF_SLOTS undeclared              -> skip-listed
      wubu_gpu.c           struct has no member 'h'            -> skip-listed
      wubu_mtp.c, wubu_router_physics.c  conflicting prototypes -> skip-listed

    Every skip is an explicit list entry with its reason in the script. Nothing is excluded silently, and none of these
    seven is on the bench or inference path.

CUDA: 24 of 26 units compile. The two failures are:
  * cuda_vision.cu -- vision_layer_weights_t undefined; unfinished module.
  * wubu_cuda_quant.cu -- DUPLICATE definitions: wubu_cuda_matvec_iq2xs at :1839 and wubu_cuda_matvec_iq4xs at :1913
    are each defined twice with C linkage. A real duplicate-definition bug, not a flag issue.

Link is down to three symbols:
  * block_size_for_type -- defined static at quantized_matmul.c:89 (the object is present) yet referenced from
    elsewhere; the referencer needs identifying with nm, because grep finds no other caller. Do not guess: find it.
  * iq2s_matvec_v3_kernel / quantize_q8k_kernel -- provided by wubu_cuda_quant.cu, so they resolve once its duplicate
    definitions are fixed.

The bench binary does not link yet. The inference engine is untouched throughout: parity 4.793 / 5.500 / 5.062 e-06.

## The glob found the real disease: 25 duplicate symbols across legacy/new module pairs

After the glob build, undefined references are ZERO and the remaining link failure is `multiple definition`. So it was
mapped mechanically (nm over every object, list symbols with more than one definer):

    g4_gpu_init / g4_gpu_destroy        gpu_gemma4.o            gpu_gemma4_forward.o
    wubu_generate / wubu_model_init     wubu.o                  wubu_model.o / wubu_generate.o
    wubu_model_checkpoint/rollback      wubu_model.o            wubu_model_ckpt.o
    wubu_mobius_gyrate                  wubu_mobius.o           wubu_mobius_new.o
    wubu_bonzi_empathy                  wubu_bonzi.o            wubu_bonzi2.o
    wubu_diag_record                    wubu_diag.o             wubu_diagnosis.o
    st_* (safetensors reader)           safetensors_reader.o    wubu_dims_stub.o
    wubu_iq2xxs_grid_bytes/ksigns_bytes gguf_reader.o           dequant_iq2_xxs.o
    wubu_cuda_alloc                     cuda_kernels.o          wubu_cuda_quant.o
    wubu_mem_dedup                      wubu_agentic_mem.o      wubu_hopfield3.o
    wubu_dims_sync_gpu                  wubu_dims_gpu.cu        wubu_dims_gpu_stub.c
    quantized_matmul_from_q8            quantized_matmul.o      quantized_matmul_fixed.o
    wubu_topk_route, wubu_ngram_cascade_*   (further pairs)

This is not a build problem, it is the tree telling the truth: the bench's old hand-maintained list existed partly to
avoid linking two copies of the same module. Glob discovery removed that accident and exposed the duplicates underneath.
Every one of these is a legacy copy and a newer copy of the same concern, and the covenant is explicit that there is one
owner per concern.

Two were decidable without judgment and are done: `wubu_dims_gpu_stub.c` (a stub for a function `wubu_dims_gpu.cu`
implements for real) and `quantized_matmul_fixed.c` (duplicate of `quantized_matmul.c`, defining its symbol and calling
its static helper).

**The rest must NOT be resolved by deleting whichever one the linker dislikes.** For each pair the canonical copy is the
one the inference path actually calls, and the other is deleted from the tree -- not permanently skip-listed, because a
skip list full of duplicates is the same disease with better manners. That decision needs one module at a time, checked
against the call graph (nm/nm --defined-only plus a grep for the callers), and it is the correct next unit of work:
  * `wubu.o` vs `wubu_model.o`/`wubu_generate.o` -- which file owns model init and generation now?
  * `wubu_bonzi.o` vs `wubu_bonzi2.o`, `wubu_mobius.o` vs `wubu_mobius_new.o` -- the _new/2 copies are almost certainly
    the keepers, but the old ones may still define something only they have.
  * `gguf_reader.o` vs `dequant_iq2_xxs.o` for the IQ2XXS grid tables -- gguf_reader is the parity-critical owner.

State: 563 C + 25 CUDA objects compile, zero undefined references, bench binary blocked only by these duplicates. The
inference engine is untouched: parity 4.793 / 5.500 / 5.062 e-06.

## Correction: these are NOT duplicate modules. They are complementary modules with stray definitions.

The previous entry assumed each collision was a legacy copy of a module and that one file should be deleted. Measured,
that is wrong for the pairs checked, and the difference changes the work completely.

wubu_diag.o vs wubu_diagnosis.o, via nm:

    wubu_diag      : 10 global symbols -- wubu_diag_init, _free, _live, _classify, _record_grads, ...
    wubu_diagnosis : 11 global symbols -- wubu_diag_cycle, _load, _collect_grads, _graveyard_foreach, ...
    shared         : 1  (wubu_diag_record)

Two different modules that each happen to define ONE function of the same name. The same shape as gpu_gemma4.cu vs
gpu_gemma4_forward.cu (32 vs 30 symbols, 2 shared: init/destroy). Deleting either file would delete 9-30 functions that
exist nowhere else -- the opposite of the covenant.

So the fix per pair is: keep both files, and remove the SINGLE stray definition from whichever file does not own that
concern (or give it the name its caller expects). That is a surgical edit per pair, not a module deletion, and it needs
the call graph to decide which copy the callers were built against -- which is why it is being done one pair at a time.

Stub files are a separate, easier class: they exist so a DIFFERENT binary can link without the real implementation
(measured: wubu_dims_stub.c is 14 lines and says so in its header comment -- the byte-budget test links it instead of
safetensors_reader.c). Those belong on the build's skip list with that reason, not deleted; they are build variants, and
a build variant is not a duplicate module.

Progress on the link, in order: undefined references 41 -> 3 -> 0; duplicate symbols 25 -> now 23 after skipping the
two stubs (wubu_dims_stub.c test-only, wubu_dims_gpu_stub.c superseded) and removing quantized_matmul_fixed.c.

## Duplicate resolution, pass 1: three done, 14 symbols left, undefined still zero

Working one collision at a time, deciding each from the header (which copy is declared for callers) rather than from
whichever copy the linker names second:

  * `wubu_diag_record` -- REUSE OF A NAME WITH TWO DIFFERENT SIGNATURES. wubu_diag.h declares
    `int wubu_diag_record(wubu_diag_t*, wubu_diag_kind, int, float, float)`; wubu_diagnosis.h declared
    `int wubu_diag_record(wubu_diag_loop_t*, const wubu_diag_record_t*)`. Linked together, one silently shadows the other
    and every call passes arguments of the wrong type. Renamed the loop variant to `wubu_diag_loop_record` in the header
    and at its 2 sites. This was a latent correctness bug, not just a link error.
  * `wubu_iq2xxs_grid_bytes` / `_ksigns_bytes` -- identical one-line accessors in gguf_reader.c and dequant_iq2_xxs.c,
    each exposing its own file's static table. dequant_iq2_xxs.c never calls them (0 uses); gguf_reader.c owns the
    tables and is what inkling2_fwd.c and the GPU benches call. Removed the pair from dequant_iq2_xxs.c.
  * `wubu_cuda_alloc` -- cuda_kernels.cu defines `float *wubu_cuda_alloc(size_t)` and cuda_kernels.h declares exactly
    that; wubu_cuda_quant.cu defined `void *wubu_cuda_alloc(unsigned long long)`. Removed the copy, kept the owner.

Result: multiple definitions 25 symbols -> 14. Undefined references remain ZERO.

Still to resolve (each a name collision between two live modules, same treatment):
  g4_gpu_init, g4_gpu_destroy            (gpu_gemma4.cu vs gpu_gemma4_forward.cu)
  wubu_model_init, wubu_generate         (wubu.o vs wubu_model.o / wubu_generate.o)
  wubu_model_checkpoint, _rollback       (wubu_model.o vs wubu_model_ckpt.o)
  wubu_mobius_gyrate                     (wubu_mobius.o vs wubu_mobius_new.o)
  wubu_bonzi_empathy                     (wubu_bonzi.o vs wubu_bonzi2.o)
  wubu_mem_dedup                         (wubu_agentic_mem.o vs wubu_hopfield3.o)
  wubu_topk_route                        (two files)
  wubu_ngram_cascade_create/_free/_propose/_update  (two files each)

The method that is working, and the reason it must stay one-at-a-time: check the HEADER for the declared signature. The
file whose signature the header declares owns the symbol; the other either gets renamed (if it is a genuinely different
operation that borrowed the name) or loses the definition (if it is a plain copy). Guessing which of two same-named
functions is "the real one" from file names is how the wrong one gets deleted.

## wubu.c is a legacy monolith, and its collisions are a two-generations problem

Measured before touching it: wubu.o defines 13 globals, 11 of them unique to it, and only THREE of those are referenced
by any other object (wubu_buf_alloc, wubu_forward, wubu_last_logits). So the file cannot simply be dropped from the
build -- deleting it would break three live callers -- but it cannot simply stay either, because it also defines
wubu_model_init, wubu_model_checkpoint, wubu_model_rollback and wubu_generate, which the newer split modules
(wubu_model.c, wubu_model_ckpt.c, wubu_generate.c) define too.

And the signatures do not agree, which is worse than a duplicate:

    include/wubu.h:127          int wubu_model_init(wubu_model_t *m, float *embedding, float *final_norm, ...)
    include/wubu_generate.h:44  int wubu_generate(wubu_model_t *model, const int *prompt, int n_prompt, ...)
    include/wubu.h:145          size_t wubu_generate(wubu_model_t *m, wubu_buf_t *b, ...)
    tools/bench_512k_full.c:1483   wubu_model_init(&model, model_path)      <- a THIRD shape

So wubu_model_init exists as (model, float*, float*, ...) in one header and as (model*, const char*) at a call site. At most
one of those can be correct, and a link that happened to resolve would silently call a function with mismatched arguments.

This is the same class of bug as wubu_diag_record: two generations of the same API sharing a name, where a green build
hides wrong-typed calls. Resolving it means deciding which generation is current -- which is a design decision about the
module boundary between wubu.c and the wubu_model_* family, not a mechanical edit. It is deliberately NOT rushed here.

State, verified after the header changes: the ENGINE still builds clean and parity is byte-identical at
4.793 / 5.500 / 5.062 e-06 with argmax MATCH, so none of this bench work has touched the inference path. Link state for
the bench: undefined references 0, multiple definitions 14 symbols.

## Duplicate resolution, pass 2: the two-generation API split is now explicit

The wubu.h / wubu_model.h conflict was decidable once the signatures were read side by side:

    wubu_model.c   bool wubu_model_init(wubu_model_t *model, const char *gguf_path)   <- what bench calls
    wubu.c         int  wubu_model_init(wubu_model_t *m, float *embedding, float *final_norm, ...)

So the CURRENT initialiser is wubu_model.c's, and wubu.c held the legacy one. Same for generate:

    wubu_generate.c   int    wubu_generate(wubu_model_t*, const int *prompt, int n_prompt, ...)   <- test_generate_spec
    wubu.c            size_t wubu_generate(wubu_model_t*, wubu_buf_t*, ...)                       <- wubu_cli, test_wubu_arch

Both were live, so neither could simply be deleted. Renames, not deletions, on the legacy side only:

    wubu.c    wubu_model_init      -> wubu_legacy_model_init      (+ its 2 internal calls)
    wubu.h    declaration renamed to match
    wubu_model.h  ADDED the missing `bool wubu_model_init(wubu_model_t*, const char*)` declaration -- the current
                  owner had no declaration at all, so the bench was calling it through an implicit declaration
    wubu.c/h/wubu_cli.c/test_wubu_arch.c  wubu_generate -> wubu_legacy_generate

That is the honest shape of this tree: two API generations coexisted under identical names, and the newer one was being
called without a prototype. A green link would have hidden that, exactly as it would have hidden wubu_diag_record.

Deliberately NOT touched: wubu_model_checkpoint / wubu_model_rollback, duplicated in wubu_model.c and wubu_model_ckpt.c.
Both copies are real logic (SSM + conv state save/restore with lazy allocation), not boilerplate, so choosing between them
needs a line-by-line comparison of the two implementations. Removing one on a guess is how rollback silently stops
restoring half the state.

Verified after every edit: engine builds clean, parity byte-identical 4.793 / 5.500 / 5.062 e-06, argmax MATCH.

## Duplicate resolution, pass 3: 25 -> 5 symbols

Four more collisions, each decided from headers and bodies rather than filenames:

  * wubu_bonzi_empathy -- two LIVE headers with different signatures: wubu_bonzi.h says float(user_valence, warmth),
    wubu_bonzi2.h says int(mood, intensity, float *response_depth). Each is used by its own test. Renamed the older
    weight-returning one to wubu_bonzi_empathy_weight (wubu_bonzi.c, wubu_bonzi.h, test_bonzi.c). wubu_bonzi2.c keeps
    the name, since "empathy returning a status and a depth" is the API the newer module declares.
  * wubu_mobius_gyrate -- identical signature in both files, so this was a true duplicate. wubu_mobius.c's version is
    the documented optimisation (precomputes the dot products once and shares them across the mobius_add calls, noted as
    ~3x faster than the naive 3-add form); wubu_mobius_new.c's computes an extra dxz that it does not use for this
    function. Kept wubu_mobius.c (also the header's namesake), removed the 73-line copy from _new.
  * wubu_topk_route -- two live forms: expert_choice.h void(scores, n_tokens, n_experts, k, assign, weights) and
    moe_rag.h int(gate, N, K, sel). Both used by their own tests; renamed the rag one to wubu_topk_route_sel.
  * wubu_ngram_cascade_* -- whole module duplicated. Measured the symbol sets: wubu_ngram_cascade.c exports the 4 ngram
    functions, wubu_spec_cascade.c exports those SAME 4 plus 3 cascade_step functions, so the former is a strict subset.
    No file includes wubu_ngram_cascade.h and that header does not exist. Deleted src/wubu_ngram_cascade.c outright
    rather than skip-listing it -- a second copy of a module is the thing the covenant forbids, and a skip list entry
    would just hide it.

Link state: undefined 0, multiple definitions 25 -> 5.

The five left need real decisions, not renames:
  g4_gpu_init, g4_gpu_destroy        gpu_gemma4.cu vs gpu_gemma4_forward.cu (both live, complementary files)
  wubu_model_checkpoint, _rollback   wubu_model.c vs wubu_model_ckpt.c (both real SSM/conv state logic)
  wubu_mem_dedup                     wubu_agentic_mem.c vs wubu_hopfield3.c

## The g4_gpu_init pair is a MERGE, not a deletion -- evidence for the next session

Measured both bodies instead of picking one:

    gpu_gemma4.cu         g4_gpu_init: 47 lines   (sets ctx->max_row_bytes; allocates the smaller buffer set)
    gpu_gemma4_forward.cu g4_gpu_init: 94 lines   (allocates the full set: weight pool, KV cache, scratch, pinned staging)

127 differing lines between them. So neither is expendable: the 94-line version does the allocation work the forward path
needs, and the 47-line one is the only place that initialises max_row_bytes (the field referenced by the quantised-row
code). The correct resolution is to keep gpu_gemma4_forward.cu's initialiser, carry the `max_row_bytes` assignment into it,
and delete g4_gpu_init/g4_gpu_destroy from gpu_gemma4.cu -- verified by running the GPU path, not just by linking.

That is exactly the kind of change that must not be done at the end of a long context: it touches GPU allocation for the
forward path, and a wrong merge shows up as a crash or a silent VRAM leak at inference time, not at link time.

Same standing for the other two, with what is already known:
  wubu_model_checkpoint/_rollback  wubu_model.c differs from wubu_model_ckpt.c in that the former does lazy allocation of
      ssm_states_saved on first call; the ckpt.c version must be compared against that before either is dropped.
  wubu_mem_dedup                   wubu_agentic_mem.c vs wubu_hopfield3.c -- not yet compared.

Handoff state: bench link has undefined=0 and 5 duplicate symbols left (g4_gpu_init, g4_gpu_destroy, wubu_mem_dedup,
wubu_model_checkpoint, wubu_model_rollback); 561 C + 25 CUDA objects compile. The engine is unaffected and verified:
parity 4.793 / 5.500 / 5.062 e-06, argmax MATCH.

## g4_gpu_init merged: the 94-line initialiser won, max_row_bytes carried across

Executed the merge the previous entry scoped. The two initialisers were compared line by line first:

    gpu_gemma4.cu          47 lines: cublasCreate, stream[0] only, cudaMallocAsync for scratch/q/k/v/attn/ffn/hidden,
                                    and the only assignment of ctx->max_row_bytes
    gpu_gemma4_forward.cu  94 lines: all three streams, the contiguous weight pool (with a retry path), cublasCreate,
                                    cudaMalloc for the activation buffers, pinned staging buffers

The forward version is the superset in every respect except one. So:
  * carried the max_row_bytes assignment into gpu_gemma4_forward.cu's initialiser, with the reason in the comment
    (Q4_K stores 18 bytes per 32 elements plus an 18-byte header) and computed from the same expression the old copy used:
    (G4_HEADS * G4_FULL_HEAD_DIM) * 18 / 32 + 18
  * removed g4_gpu_init (47 lines) and g4_gpu_destroy (24 lines) from gpu_gemma4.cu
Both files compile for sm_120 afterwards.

Duplicate symbols: 5 -> 3. Undefined references: 0.

Remaining three, all requiring body comparison rather than renaming:
  wubu_model_checkpoint, wubu_model_rollback  -- wubu_model.c vs wubu_model_ckpt.c
  wubu_mem_dedup                              -- wubu_agentic_mem.c vs wubu_hopfield3.c

## THE BENCH LINKS AND RUNS

    === build_bench.sh ===
    C   : 561 objects
    CUDA: 25 objects
    OK: build/bench_512k_full          (5,846,968 bytes)
    multiple definitions: 0        undefined references: 0

And it executes:

    WuBuText AI -- 512k Comprehensive Context Benchmark
    Loading model (mmap MADV_RANDOM + lazy upload)...
    GGUF v3, 744 tensors, 63 KV pairs
    [wubu] model: inkling2_loop family=transformer layout=blk.N supported=generic
    Missing blk.0.attn_q_norm.weight

It loads the GGUF, parses 744 tensors and 63 KV pairs, and identifies the architecture -- then stops because the bench is
written for gemma4-shaped models and this is Inkling-2-Mini. That is a model-coverage boundary, not a build failure: the
thing that was impossible at the start of this stretch now compiles, links and runs.

Getting here: CUDA 13.5 installed (CUDA 12 cannot target sm_120 at all) -> every CUDA TU compiling -> glob source
discovery instead of a hand-maintained list -> 41 undefined references to 0 -> 25 duplicate symbols to 0. Every one of the
22 duplicate resolutions came from reading a header or a body; none from trusting a filename.

The last pair (wubu_model_checkpoint) had a REAL BUG: wubu_model_ckpt.c copied saved -> live, so every checkpoint
silently destroyed the live state and acted as a rollback. Fixed the direction (live -> saved) and kept that file as the
owner because it uses runtime dims (model->ssm_v_heads) rather than compile-time macros; removed the wubu_model.c copies.

rpath is now baked into the link line (-Wl,-rpath,$CUDA_HOME/lib64), so the binary runs without LD_LIBRARY_PATH.

## GPU acceleration of the ENGINE: the CUDA side already exists; only the loader is Windows-only

The bench's GPU path is enabled by GPU=1 in the environment (bench_512k_full.c:1463). With it the bench reaches
"GPU: enabled" and proceeds to model dims (d_model=2304, head_dim=128), then stops at the model-coverage boundary
(Missing blk.0.attn_q_norm.weight) because it is written for gemma4-shaped models.

The more important finding is in the inference engine itself. wubu_inkling2_fwd.c has an f16 dense GPU lane gated by
IN2_GPU_F16 that keeps weights resident on the card and calls wubu_cuda_resident_f16_matvec. The CUDA implementation
EXISTS -- src/wubu_cuda_f16.cu:124 exports it -- and it builds as a shared library with the system toolkit:

    /usr/local/cuda/bin/nvcc -O3 -std=c++17 -Iinclude -Illama -arch=native -DGPU_SUPPORT \
        -shared -Xcompiler -fPIC src/wubu_cuda_f16.cu -o /tmp/libwubu_cuda.so \
        -L/usr/local/cuda/lib64 -lcudart
    -> 26,720 bytes, exports wubu_cuda_resident_f16_matvec AND wubu_cuda_resident_f16_gemm

What blocks it is purely the host loader: every call site uses LoadLibraryA / GetProcAddress / HMODULE, the whole
implementation sits inside `#ifdef _WIN32`, and on every other platform the lane is replaced by three no-op stubs whose
comment claims "No such DLL exists on this platform". That comment is now false -- the .so builds and exports exactly the
symbol the loader looks for.

So GPU acceleration of the engine is a loader port, not a kernel port:

  1. Provide a POSIX compat layer at the top of wubu_inkling2_fwd.c: typedef HMODULE to void*, LoadLibraryA -> dlopen(p,
     RTLD_NOW), GetProcAddress -> dlsym, GetModuleHandleA -> dlopen(NULL, RTLD_NOW). Include <dlfcn.h>.
  2. Delete the three no-op stubs at lines 1-13 that exist only because the lane was assumed impossible, and widen the
     `#ifdef _WIN32` at :542 so the real scan/lookup/dispatch code compiles on Linux. Reuse the existing logic; do not
     write a second copy of it.
  3. Materialise the f16 tensor files the lane expects (IN2_F16_DIR, names idxNNNN_<tensor>.f16) or teach the scan to read
     straight from the GGUF the way the quantised path does -- measure with IN2_GPU_TRACE before and after.
  4. Accept criterion: IN2_GPU_F16=1 changes throughput measurably against the 1170 ms / 3-token baseline AND parity
     digits do not move. A GPU lane that wins time but moves parity is rejected like every other change this session.

Note the dispatch is documented as not thread-safe (shared activation scratch), so it may only run on the single-threaded
entry -- which interacts with the 8-thread MoE split; that needs its own measurement, not an assumption.

### Exact port scope for the f16 lane (measured, not estimated)

The Windows APIs the real block actually uses, so the port is not underestimated:

  GetProcAddress    x6  -> dlsym
  LoadLibraryA      x3  -> dlopen  (IN2_CUDA_DLL or libwubu_cuda.so)
  GetModuleHandleA  x1  -> dlopen(NULL, RTLD_NOW)  (stats dump)
  FindFirstFileA / WIN32_FIND_DATAA / INVALID_HANDLE_VALUE  x1  -> opendir/readdir

The last one is the real work: the f16 sidecar scan walks a directory of idxNNNN_<tensor>.f16 files with the Win32 find
API, so on POSIX it needs an opendir/readdir rewrite -- not just a macro. Everything else is a three-line shim.

That is the complete list; there is no other Win32 dependency in the block (no CreateFile/ReadFile/VirtualAlloc).

Acceptance unchanged: IN2_GPU_F16=1 must beat the 1170 ms / 3-token median with parity still at 4.793/5.500/5.062e-06,
and the dispatch is single-thread-only (shared scratch), so it must be measured against the 8-thread MoE split separately.

### The f16 lane's data pipeline does not exist either -- measured before porting the loader

Checked the premise before doing the loader work, because a port with nothing to load measures zero:

    IN2_F16_DIR              read at wubu_inkling2_fwd.c:583 (no default; must be set)
    .f16 files on the box    find ... -name 'idx*_*.f16'  ->  0
    exporter for the layout  none: tools/dump_all_weights.c is 37 lines and writes ONE file, not indexed per-tensor
                             sidecars; check_f16_scales.c only reads scales

So the IN2_GPU_F16 lane needs THREE things, and only one of them is now solved:

  1. a CUDA library exporting wubu_cuda_resident_f16_matvec      DONE -- builds today from src/wubu_cuda_f16.cu
                                                                (26,720 bytes, exports matvec + gemm)
  2. a host loader that works on Linux                           scoped exactly: 4 dlopen/dlsym shims + one
                                                                opendir/readdir rewrite of the sidecar scan
  3. an exporter that materialises idxNNNN_<tensor>.f16 from GGUF  DOES NOT EXIST

Doing (2) alone would produce a lane that scans an empty directory and declines every call -- a green port with a silent
zero. That is precisely the "instrument in a branch the engine doesn't take" failure this document has recorded before.

Recommended order, so each step is measurable on its own:
  a. Write the exporter (GGUF tensor -> f16 sidecar) and verify the files against the engine's own f16 conversion
     (wubu_f16_bits.h is the single owner of f16 encoding -- no floating point in that conversion).
  b. Port the loader (shims + opendir scan), delete the three no-op stubs.
  c. Then measure: IN2_GPU_F16=0 vs 1 against the 1170 ms / 3-token median, parity digits unmoved, and separately against
     the 8-thread MoE split because the dispatch is single-thread-only.

Until (a) exists, the GPU question for the engine is not answerable by measurement -- which is the reason to build the
exporter first rather than the loader.

## f32 -> f16 encoder: integer bit work only, verified against hardware over 4M patterns

The exporter the f16 GPU lane needs first requires float32 -> float16, and include/wubu_f16_bits.h -- the single owner
of f16 encoding -- had only the f16 -> f32 direction. Added wubu_f16_bits_from_f32() there rather than in a tool, because
a second converter in a second file is exactly the duplication this tree keeps punishing.

It is pure integer bit work (no float, no library call): sign/magnitude split, NaN stays NaN with a non-zero payload
(never collapses to inf), overflow saturates to inf, subnormal outputs are produced with round-to-nearest-even, and a
mantissa carry is allowed to bump the exponent -- which is the correct direction for values just below a power of two.

Verified against the hardware conversion (_Float16 cast) with tools/test_f16_encode.c:

    checked=4003072   mismatches=0   nan cases compared=7965   differing=0

Coverage: every one of the 256 exponents x 6 mantissa patterns (0, 1, mid, mid+1, max-1, max) x both signs, plus 4 million
deterministic pseudo-random bit patterns. The NaN comparison requires both sides to BE NaN rather than bit-equal, because
payload bits legitimately differ; anything that turned NaN into inf or changed a normal value would have been counted.

This is the first piece of the exporter chain and the only one that could be finished and proven without the loader.

## The f16 sidecar exporter exists now -- the missing third piece of the GPU lane

tools/in2_f16_export.c reads a GGUF, dequantises every dense tensor to f32, converts via wubu_f16_bits_from_f32()
(integer-only, hardware-verified), and writes IN2_F16_DIR/idxNNNN_<tensor>.f16 -- exactly the layout the lane's scan
looks for. Expert tensors (names containing "exps") are skipped, because the lane declines them.

First real run against Inkling-2-Mini:

    GGUF data blob mmap'd: 8081 MB
    tensors: 744
    wrote idx0000_output.weight.f16        (883.4 MB, type 23 IQ4_XS)
    wrote idx0001_output_norm.weight.f16   (0.0 MB, type 0 F32)
    wrote idx0002_output_res_query.weight.f16
    done: written=3 skipped_exps=0 failed=0

Verification: 201024 x 2304 x 2 bytes = 926,318,592 and the file is exactly 926,318,592 bytes. Decoding the f16 back gives
plausible values -- norm weights in the 4.9-5.9 range, projection weights in +/-0.05 -- so it is not writing zeros or
garbage.

Two API facts learned the hard way and worth recording: gguf_read_tensor_f32() returns 0 on FAILURE (not success), and it
wants gguf_buffer_data(ctx) called first so it reads through the mmap. Both were wrong on the first attempt and every
tensor "failed" until they were fixed.

Remaining for engine GPU acceleration, in order:
  1. full export (the output tensor alone is 883 MB; the whole dense set is a few GB -- disk has room)
  2. the loader port: 4 dlopen/dlsym shims + the opendir rewrite of the sidecar scan, and DELETE the three no-op stubs
  3. measure IN2_GPU_F16=0 vs 1 against the 1170 ms / 3-token median with parity digits unmoved, and separately under the
     8-thread MoE split since that dispatch is single-thread-only

## Loader port done: the f16 lane is no longer Windows-only and the scan runs here

Three changes to src/wubu_inkling2_fwd.c, and one deletion:

  * the no-op stub block at the top (which declined every call because "no such DLL exists on this platform") is GONE,
    replaced by POSIX host shims: HMODULE -> void*, LoadLibraryA -> dlopen (default libwubu_cuda.so),
    GetProcAddress -> dlsym, GetModuleHandleA -> dlopen(NULL, RTLD_NOW). Plus <dlfcn.h>, <dirent.h>, <stddef.h>.
  * the `#ifdef _WIN32` around the real implementation widened to `#if defined(_WIN32) || defined(__linux__)` -- the
    existing scan/lookup/dispatch code is REUSED rather than reimplemented, which is the whole point of shims.
  * the sidecar scan's Win32 find loop got a POSIX branch: opendir/readdir/closedir, same per-file logic.
  * the removed stubs had also been serving as forward declarations; the three prototypes are now explicit at the top.

Verified:
    engine builds clean
    parity unchanged: 4.793 / 5.500 / 5.062 e-06, argmax MATCH x3
    IN2_GPU_F16=1 IN2_F16_DIR=/tmp/f16dir IN2_CUDA_DLL=./libwubu_cuda.so
        -> "F16: scanned 2 tensors from /tmp/f16dir"     (the POSIX walk runs on the engine)
        -> no "DLL export ... not found"                  (dlopen found and loaded libwubu_cuda.so)

So the host half works; what remains is data and measurement, not plumbing:
  1. full export of the dense set into IN2_F16_DIR (the exporter takes ~a minute per GB, and the output tensor alone
     is 883 MB)
  2. run with IN2_GPU_F16=1 against the 1170 ms / 3-token median, parity digits unmoved
  3. and separately under the 8-thread MoE split, since the dispatch is documented single-thread-only (shared activation
     scratch) -- a GPU win at 1 thread does not imply a win at 8
## f16 GPU lane: exported, ported, MEASURED -- and it does not accelerate this model

Full export and both measurements are in. The honest result is a null one, and it is worth recording precisely because
the plumbing all works:

    export:  656 tensors, 3.0 GB, 88 expert tensors skipped by design, 0 failures -> /home/wubu/f16cache
    scan:    "F16: scanned 656 tensors from /home/wubu/f16cache" (POSIX walk, engine-side)

    8 threads:  baseline 1163 ms median (spread 63)   GPU lane 1185 ms (spread 35)   -> no gain, inside spread
    1 thread :  baseline 2627 ms median (spread 29)   GPU lane 2664 ms (spread 163)  -> no gain, worse median
    F16 hits :  0 in both runs

Zero hits is the decisive datum. The lane was reached (the scan ran, and a failed dlopen would have printed "DLL export
... not found" -- it did not), but no call was ever served by it. The dispatch is documented as declining inside an
OpenMP region because its activation scratch is shared, which explains the 8-thread case exactly; the 1-thread case
produced no hits either, so there is a second gate that has not been identified yet.

What this does NOT say: it does not say the GPU is useless for this engine. It says this lane, keyed on materialised f16
sidecars of a fully quantised model, serves nothing here. The model carries no F16 tensors (type histogram has 0 of type 1;
it is IQ2_XXS/IQ4_XS/Q8_0 throughout), so an f16-weight lane has almost nothing to hold resident, and the per-tensor
sidecar→CUDA path cannot help a workload whose hot kernels are quantised matvecs.

The next honest step for GPU acceleration of THIS engine is therefore not more work on the f16 lane. It is a quantised
kernel lane -- upload the IQ2_XXS/IQ4_XS blocks to the card and run the existing CUDA quant matvecs
(wubu_cuda_quant.cu, which now compiles) against them. The f16 lane remains correct and available for f16 models.

Recorded rather than dressed up: two measurements, both null, with the reason (zero served calls) and the identified
gate (OpenMP region) plus the unidentified second gate.

## Standing state after this stretch

    engine parity            4.793 / 5.500 / 5.062 e-06, argmax MATCH x3
    engine throughput        1163 ms median, 3 tokens, 8 threads
    bench                    561 C + 25 CUDA objects, links, runs, 0 undefined, 0 duplicate symbols
    CUDA                    13.5.37 system-wide, sm_120 native, 10.8 TFLOP/s FP32 measured
    f16 lane                 exported (656 tensors), ported to Linux, measured, NOT accelerating this model
## Locating the second gate: the call sites exist, but they never fire on this model

Ran the engine with both switches on (IN2_GPU_F16=1 IN2_GPU_TRACE=1, full 656-tensor sidecar dir, 1 thread):

    output: exactly one line -- "F16: scanned 656 tensors from /home/wubu/f16cache"

No HEADTRY line, no HIT, no "DLL export ... not found". So in2_try_f16's own diagnostics never executed, which means
either it is never entered or every call takes an early decline that prints nothing.

Where it is called from (measured, by locating the enclosing function of each call site):

    :816   in2_matvec_quant_impl      (the quant dispatcher)
    :1442  in2_matvec_nt_impl         (the non-transposed dispatcher -- where IQ3_XXS was found earlier)
    :2811  in2_matvec_quant_mt        (multi-token)

The decline prints inside in2_try_f16 are gated on `big = (n_out >= IN2_BIG_OUT) && getenv("IN2_GPU_TRACE")`, so a
small-tensor decline is silent by construction. The head call (n_out = 201024, which WOULD qualify as big) evidently does
not route through these three functions on this model -- it goes through the head lane in wubu_inkling2_model.c.

That leaves two candidate explanations, and they are distinguishable with one instrument:
  (a) the big calls never reach in2_try_f16 at all (wrong dispatcher for this model's types), or
  (b) they reach it and are declined by a check that prints nothing.

The instrument that settles it is an unconditional counter (incremented at function entry and at each decline branch,
printed at exit), not another env-gated trace. That is exactly the mistake this document has recorded four times already --
an instrument that sits in a branch the engine does not take proves nothing, and gating the decline print on `big` is the
same error in miniature.

Not guessed at here: the counter is a small edit but it must be built, run and read, and this context cannot do that
responsibly.

## "Everything goes in the f16 hole": validated at model scale, and the direction stated honestly

The wubu-f16-bits ladder now covers f32/f64/f128 in and out of a 16-bit slot as integer bit work, proven over
6M assertions (see that repo's README). This is its validation against the engine's own model.

Tool: tools/f16_fidelity.c -- walks every tensor, dequantises to f32, re-encodes to f16, and PROVES the rounding by
neighbour comparison (decode the chosen pattern and both adjacent patterns; no neighbour may be closer). No tolerance
constant, and it separates correctly-rounded underflow/overflow from actual mis-rounding.

  26 070 390 272 parameters, 744 tensors, IQ2_XXS / NVFP4 / Q2_0
  dense    933 403 392 elements  misrounded 0   max_rel_normals 4.880e-04  (half-ulp ceiling 4.883e-04)
  experts  679 477 632 elements  misrounded 0   (NVFP4 type 40, Q2_0 type 42)
  underflow 185 729 values (0.0199%) correctly flushed: they are below 2^-25 and f16 cannot hold them

Cost, measured:

  IQ2_XXS source      7.90 GiB   2.43 bits/param   bespoke block decode per type
  f16 slots, all     48.56 GiB   16   bits/param   one convert + FMA
  f32                97.12 GiB   32   bits/param   one FMA

So f16 is 2.00x smaller than f32 and 6.15x LARGER than the quantised source. That is the honest direction and it is
the whole point: f16 is not a compression of a quantised model, it is a simplification of an f32 one.

BLOCKER FOUND AND FIXED ALONG THE WAY. The expert tensors could not be converted at all:
"Error: unsupported GGML type 42 for blk.0.ffn_down_exps.weight". The cause was a second dispatcher --
gguf_read_tensor_f32 kept its own type chain that omitted NVFP4 (40) and Q2_0 (42), and listed Q4_0 twice so its
second copy was unreachable, while gguf_dequantize directly below already handled both types. The chain is now a
delegation to gguf_dequantize, so type coverage has one owner and cannot drift again. Engine rebuilt after the
change: parity 4.793 / 5.500 / 5.062 e-06, argmax MATCH x3, byte-identical.

Why this eats the hardware floor: f16 has had hardware FMA on every GPU since 2016 and every x86 CPU since Ivy
Bridge's F16C (2012), plus Apple silicon and Armv8.2. The quantised formats are newer than the hardware that runs
them and are decoded in software. Moving a model into f16 slots turns a workload that needs recent bespoke decode
paths into one that needs a fifteen-year-old instruction.

Speed is headroom, not a benchmark, and is documented as such: conversion runs at 69.3 / 80.7 M elements/s, and the
engine's own profile put block-decode plus quantised-dot kernels at 44-51% of single-thread time -- the ceiling if
those become a widen-and-FMA pass. An end-to-end f16 engine run has NOT been measured.

### Correction: the first expert measurement used a stale object

The expert fidelity run first reported 679 477 632 elements at zero misrounding -- but the tool links prebuilt
build/*.o, and build/gguf_reader.o predated the dispatcher fix. Type 42 was still being refused; the four tensors
counted were only those the old code supported. A stale object reads exactly like a passing test, and only the
"unsupported GGML type 42" line still sitting in the log gave it away.

After `gcc -c src/gguf_reader.c -o build/gguf_reader.o`, the honest numbers are:

    blk.0.ffn_down_exps.weight   n=339 738 624  (Q2_0, type 42)  ok, misrounded 0
    unsupported GGML type errors : 0
    experts                      : 339 738 880 elements, MISROUNDED 0
    max_rel_normals              : 4.466e-04   (half-ulp ceiling 4.883e-04)
    throughput                   : 155.5 M elements/s

The dense figures are unaffected (933 403 392 elements, misrounded 0, max_rel_normals 4.880e-04) because those
types were already handled by the old chain. Lesson recorded rather than quietly fixed: when a tool links
prebuilt objects, editing the source is not enough -- the object must be rebuilt, or the measurement is of the
previous code.

### The speed claim, measured at last: 1.30x from bandwidth alone

tools/f16_vs_quant_bench.c runs the identical FMA loop over the same real weights twice -- once reading an f32
array, once widening f16 with vcvtph2ps (F16C) -- so the only difference is bytes moved per weight.

    blk.0.attn_q.weight  type 14  elements 7 077 888  200 passes
    path A  f32 array      1.617 ms/pass   0.23 ns/element
    path B  f16 widened    1.246 ms/pass   0.18 ns/element
    speedup               1.30x
    dot agreement         rel 3.589e-04  (inside the half-ulp ceiling 4.883e-04)

Read it for what it is: path A starts from an ALREADY DEQUANTISED array, so 1.30x is purely the memory-traffic
halving, with no decode removed. The decode elimination is the larger half and is sized separately by the engine
profile at 44-51% of single-thread time (in2_dot_iq2_xxs_f32 17.1%, in2_dot_iq2xs_blk 11.4%, dequantize_q5_K_row
10.2%, dequantize_iq3_xxs_row 5.7%). Together those bound the ceiling near 2x.

Still not measured: an end-to-end f16 engine run. The arithmetic and the profile shares are measured; the whole
pipeline is not, and the README says so in those words.

### The f16 lane finally serves calls -- and is rejected on its own numbers

Three defects stood between "reachable" and "working", all found by an unconditional counter rather than a trace:

1. the sidecar path was joined with a backslash ("%s\\\\%s"), so fopen on Linux got dir\\file.f16 and failed every
   tensor -- the directory walk had been ported to opendir, the path construction had not;
2. the reader contract is <int64 rows><int64 cols> + payload, and the exporter wrote bare f16, so every file would
   have been rejected by the size check even with a correct path;
3. the POSIX shim's GetModuleHandleA returned dlopen(NULL) -- the main executable -- so the scan-time symbol lookup
   searched the wrong object and every dispatch pointer stayed NULL. And the .so itself would not even dlopen:
   ldd showed "undefined symbol: cublasGemmEx" because it had been linked expecting a host to supply cublas.

With all three fixed: F16 HIT first: blk.0.attn_q.weight K=2304 n_out=3072, and at 8 threads

    F16STAT entry=3233 no_env_or_offset=2218 exps=20 in_parallel=51 lookup_fail=0 size_mismatch=0 dispatch_declined=0

i.e. 944 served calls (3233 - 2218 - 20 - 51). The lane works. Then it was measured, and it loses:

    parity, lane ON   : max|d| 2.348e-03 / 4.943e-03 / 4.560e-03  argmax MATCH x3   -> MISMATCH at the 1e-4 gate
    throughput, 8T    : 1191 ms baseline -> 1460 ms lane             -> 22.6% slower

The parity result is the important one and it is not a bug: the engine computes with DEQUANTISED weights, and an f16
re-encode is a second lossy step on top of them. Per-weight half-ulp is 4.883e-04; accumulated over 2304 terms it
lands where it landed, ~2-5e-03 on logits. Argmax survives every position, so the model still answers correctly --
but f16 weights are a DIFFERENT numerical model, not a parity-transparent one, and any gate demanding 1e-4 against
the f64 oracle must keep them out.

The slowdown has a simpler cause: only 944 of 3233 attempts are served (2218 decline because elem_off != 0, i.e.
sliced/expert views), so the run pays scan and setup costs for a minority of calls.

Conclusion, stated as the measurement rather than the hope: f16 as a WEIGHT FORMAT is not the win. The 1.27-1.38x
bandwidth advantage measured in tools/f16_vs_quant_bench is real but only reachable if the arithmetic path consumes
f16 directly throughout -- and this engine's hot path is dequantise-then-dot, where the decode it would remove is
exactly what keeps parity.

> **SUPERSEDED -- see "The definitive f16 result" at the end of this file.** This section's 8.8% figure described a
> lane with partial coverage that was also copying 3 GB with malloc+fread, and its traffic explanation was later
> retracted and then re-established at 5.03x with full coverage. Kept because the sequence of errors is the lesson.

## The CPU f16 path: it serves the slices, and still loses -- the arithmetic says why

The GPU lane refused 2218 of 3233 calls on elem_off != 0 (sliced views). A slice is a contiguous element range, which
for an f16 sidecar is just a byte offset, so a CPU widen+FMA kernel can serve it with no transfer and no resident
buffer. Added as in2_dot_f16_cpu (F16C + AVX2, conversion taken from wubu_f16_bits.h -- no private copy), behind
IN2_F16_CPU so the default path cannot move:

    F16STAT entry=1086 no_env_or_offset=0 exps=731 in_parallel=41 lookup_fail=0 size_mismatch=0 dispatch_declined=0
    -> 314 served (the 731 declines are expert tensors, skipped by design in the export)

So the lane now covers what it can cover. Measured:

    baseline          1215 ms median
    CPU f16 slices    1322 ms median   (-8.8%, plus one 2633 ms outlier)

Slower, and the reason is not a defect in the kernel -- it is the format:

    IQ2_XXS  ~2.06 bits per weight
    f16      16    bits per weight      -> 7.8x more memory traffic

This model is memory-bound in the decode path, so f16 asks for 7.8x the bytes to avoid a decode that costs less than
the traffic. The measured 8.8% penalty is small precisely BECAUSE the decode is genuinely expensive -- but it is not
expensive enough. The crossover is a bandwidth question, not a code question: on a device with roughly an eighth of
this host's usable bandwidth, the trade flips. On this box it does not.

That closes the f16-in-the-hole question for THIS engine, with three measured answers and no hand-waving:
  * f16 vs f32 arithmetic   : 1.38x warm / 1.27x cold in cycles, dot within 3.589e-04 (inside the half-ulp ceiling)
  * f16 vs block quant      : 8.8% SLOWER end to end (GPU whole-tensor lane: 22.6% slower)
  * f16 vs the f64 oracle   : argmax identical, logits off by 2-5e-03, so not parity-transparent

The library's claim survives intact and is now scoped exactly: everything DOES go in the f16 hole -- provably, at
model scale, with zero misrounding -- and the hole is 2.00x smaller than f32. It is 7.8x larger than the IQ2_XXS
that this particular model was shipped in, and that ratio, not the conversion, is what decides whether it pays.

### Capacity, as a tool: tools/f16_capacity.c

The packing question ("all AI tensor models into the f16 slot cards and CPU needs") is arithmetic, so it is answered by
code rather than a table someone typed. It reads GGUF headers only -- no dequantisation, no payload -- and prints
native bits/weight, f16 and f32 sizes, the traffic ratio, and a fit verdict per device budget:

    === Inkling-2-Mini-UD-IQ2_XXS
      parameters              : 26.070 G
      native size             : 7.89 GiB   at 2.60 bits/weight
      as f16                  : 48.56 GiB   (6.15x the native size)
      as f32                  : 97.12 GiB   (12.31x the native size)
      f16 vs f32              : 2.00x smaller
      memory traffic, f16/naive: 6.15x  -- f16 costs far more traffic than the decode it removes: it will lose
      fits in:
        RTX 5050 laptop (8 GB, 90%)      7.2 GiB usable   native:no    f16:no
        RTX 4090 / 5090 (24 GB, 90%)    21.6 GiB usable   native:yes   f16:no
        RTX 6000 / H100 (80 GB, 90%)    72.0 GiB usable   native:yes   f16:yes
        this host's RAM (93 GB, 80%)    74.4 GiB usable   native:yes   f16:yes

Two things this makes unavoidable. First, the model does not fit the 8 GB card even natively -- 7.89 GiB of weights
against 7.2 GiB usable once drivers and context are taken out, which is why every run in this document is a CPU run.
Second, the f16 column is only green where nothing is scarce: the 80 GB tier and host RAM. That is the honest shape of
"everything goes in the f16 hole" -- it is a 2.00x win over f32 and a 6.15x loss against a 2.60 bits/weight quant, and
the tool's verdict line says which regime you are in instead of pretending one answer covers both.

Budgets are 90% of nominal VRAM and 80% of RAM on purpose: the marketing number is not the usable number, and a
capacity table that quietly assumes it is has already lied.

## Correction: the 8.8% was delivery overhead, not the format ratio

The entry above attributed the CPU f16 lane's 8.8% penalty to memory traffic (16 bits/weight against ~2.6). The next
measurement contradicted that, so the explanation was wrong and is corrected here rather than left standing.

Measuring decode on its own, in cycles, removed the cover story:

    decode alone (quant -> f32)  : 1.70 cyc/elem
    f32 dot                      : 0.64 cyc/elem   -> quantised path ~2.34 cyc/elem
    f16 widen + dot (cold)       : 0.51 cyc/elem

A 4.6x compute advantage cannot produce an 8.8% loss. The loss was in DELIVERY: in2_f16_lookup did malloc + fread of
the whole tensor on first touch, so the first access to each of 656 sidecars copied 3 GB into anonymous memory -- a
second full copy of the model in RAM -- and paid a complete file read per tensor.

Replaced with mmap(MAP_PRIVATE) of the payload (header still read with pread) and a __builtin_prefetch 256 elements
ahead in the widen loop:

    baseline                     1192 ms median  (spread 44)
    f16 CPU, mmap + prefetch     1190 ms median  (spread 26)

Equal within the spread. So the honest current status is: **break-even, not a regression and not a win.** The lane
removes the decode for the 314 whole-dense calls it serves and gives it back in page-delivery cost; the 731 expert
tensors -- the bulk of the FLOPs -- are still declined by name, which caps the achievable gain at well under what the
0.51 vs 2.34 cyc/elem gap promises.

What this changes about the earlier conclusion: "f16 loses because it is 7.8x more traffic" is not supported by the
measurement and must not be cited. What is supported: f16 is 2.00x smaller than f32, its kernel is 4.6x cheaper per
element than decode-then-dot, and on THIS engine it currently breaks even because coverage is partial. Whether full
coverage shows a real gain is an open, measurable question -- and the decode share of 44-51% is the size of the prize.

The general lesson, recorded because it cost a wrong published claim: when a kernel measures 4.6x faster and the
end-to-end result is slower, the difference is not the format. Instrument the delivery path before writing a
narrative about bandwidth.

> **SUPERSEDED -- see "The definitive f16 result" at the end of this file.** The "break-even" readings here came from a
> lane serving NOTHING: mmap with a non-page-aligned offset returned EINVAL for every tensor. Full coverage measures
> 5.03x slower.

## Full coverage built: still break-even, and the limiter moved

IN2_F16_EXPS=1 exports the expert tensors too (744 tensors, 49 GB of sidecars), and the CPU slice path is allowed to
serve them. Measured:

    3 tokens   baseline 1210 ms  ->  f16 1177 ms   (2.7%, but spread 92 vs 40: not resolved)
    5 tokens   baseline 1917 ms  ->  f16 1904 ms   (0.7%, spread 49 vs 102: break-even)

So full coverage does NOT convert the 4.6x kernel advantage into end-to-end time, and the reason is visible in the
counters rather than inferred:

    F16STAT entry=1058 no_env_or_offset=0 exps=8 in_parallel=750 lookup_fail=320 size_mismatch=0 dispatch_declined=0

Only ~180 of 1058 attempts are served. **750 are declined inside an OpenMP parallel region** by design -- the lane
skips there because the CPU kernel would be called from many threads on the shared activation scratch. That gate, not
memory traffic and not the format, is now what caps the gain: 71% of attempts never reach the kernel.

Two follow-ups this exposes, both measurable and neither guessed:
  * the parallel-region gate has to go for the CPU path (it exists for the DLL's shared scratch, which a CPU kernel
    with caller-provided x/y does not use) -- that is where the remaining headroom lives;
  * enabling experts introduced lookup_fail=320, i.e. expert sidecar names do not match what the engine requests.
    Naming, not data: the sidecars exist (written=744, failed=0). Diagnose by printing the requested name beside the
    scanned first entry, the same way the earlier lookup failures were found.

Status, stated without inflation: f16 weights are 2.00x smaller than f32, their kernel is 4.6x cheaper per element
than decode-then-dot, and the engine is break-even because three quarters of the calls are refused by a gate that was
correct for the GPU lane and is unnecessary for the CPU one.

## The definitive f16 result: 5.03x slower, and the two "break-even" readings were dead lanes

This entry supersedes every earlier f16 performance number in this document. The final measurement is unambiguous, and
it only became trustworthy after two self-inflicted instrument failures were found and fixed.

**What the lane looks like now** (whole tensors AND slices, inside and outside OpenMP regions):

    F16STAT entry=1095  no_env_or_offset=0  exps=8  in_parallel=0  lookup_fail=0  size_mismatch=0  declined=0
    -> 1087 of 1095 attempts served (99.3%)

**What it costs:**

    3 tokens, 5 runs   baseline 1183 ms median   ->   f16 5948 ms median   (5.03x slower)

The decomposition is now exact and needs no narrative:

    bytes per token, f16 vs native : 49 GiB / 7.89 GiB = 6.2x
    kernel, per element            : 0.51 cyc (widen+FMA) vs 2.34 cyc (decode+dot) = 4.6x cheaper
    measured end to end            : 5.03x slower

6.2x the traffic, partly repaid by a kernel 4.6x cheaper per element, lands at 5.03x slower. That is the arithmetic
of a memory-bound engine, and it is the same conclusion tools/f16_capacity.c prints from header data alone -- now
confirmed by running the thing.

**The two false readings, recorded because they were mine:**

1. "8.8% slower" was measured with the lane serving 314 of 1086 calls and malloc+fread copying 3 GB; the number was
   real but described a lane with partial coverage, not the format.
2. "Equal within noise, so the traffic argument is retracted" was measured with a lane that was serving NOTHING.
   `mmap(NULL, nb, PROT_READ, MAP_PRIVATE, fd, 16)` passed offset 16, and mmap offsets must be page-aligned, so every
   map returned EINVAL and every lookup failed. The counters showed `lookup_fail=1119` -- including tensors that had
   worked minutes earlier -- which is the only reason it was caught. A run that silently falls back to the baseline
   path reproduces the baseline exactly, and "no difference" looks like a measurement rather than a dead lane.

The rule this yields, and it cost two wrong published claims: **a lane that fails open reproduces the baseline and
looks like a null result.** Before interpreting any A/B where A and B match, assert the lane served calls
(`hits = entry - sum(declines)` must be large), not merely that the run completed.

**Final status of "everything goes in the f16 hole" for this engine:** the conversion is proven (exhaustive through
f16/f64/f128, zero misrounding at 26 G parameters), the format is 2.00x smaller than f32, and it is 6.2x larger than
the IQ2_XXS this model ships in. On a memory-bound decode engine that ratio decides the outcome, and it decides
against f16 by 5x. The library's claim stands scoped exactly there.

## Why the engine is at 29% of the machine, and the exact place the other 71% went

The f16 result raised the right question: if f16 lost on traffic, how much of the native path's bandwidth is actually
being used? Measured rather than assumed, on this host:

    peak read, 8 threads streaming (2 GiB, best of 3) : 73.6 GB/s
    engine during decode                             : 21.5 GB/s   (8.47 GB of weights / 394.3 ms per token)
    -> 29% of achievable bandwidth

So the native engine is NOT bandwidth-bound. It is decode-bound, and the f16 lane failed because it pushed traffic
into the only regime where that stops being true (6.2x). Two different diagnoses, both measured, and they agree about
which lever is real: kernel work, not format work.

The single hottest kernel is in2_dot_iq2_xxs_f32 (17.1% of the forward at 28801 calls) -> in2_dot_iq2_xxs_blk, which
is genuinely AVX2 (vpmovsxbd grid expand, xor sign mask, vfmadd). But look at what it does per 32 weights:

    for each of 4 sub-chunks: 4 x { grid lookup, sign expand, 1 vfmadd }
    then: _mm256_storeu_ps(lane, acc); for (k=0;k<8;++k) t += (double)lane[k];   <- ALWAYS
    and:  total += (double)db * t;

That is a full horizontal reduction, a store-to-stack and eight scalar double adds for every 32 values processed. The
vector pipeline is drained and refilled four times per 8-value FMA group, so roughly a quarter of the inner loop is
scalar work whose only job is to get out of the vector unit. The standard fix is to keep the accumulator in a vector
across the whole block -- apply db as a broadcast multiply, reduce ONCE per block (or once per row) instead of per
32 values.

Why it is not simply applied: it changes the summation order, so the end-to-end parity digits will move off
4.793 / 5.500 / 5.062 e-06, and this file records that a kernel which was made bit-identical moved parity the wrong
way (+4.4%, +13.0%). The change must therefore be measured BOTH ways -- speed and the three parity positions -- and
kept only if it wins on speed without leaving the band. That is the next instrument, and it is a kernel change with a
known address rather than a search.

## The reduction fix was falsified, and the real ceiling is thread scaling

The kernel change named above was implemented behind IN2_FAST_IQ2XXS (vector accumulator held across the block, db as
a broadcast, one reduction per block instead of one per 32 weights) and measured on BOTH axes:

    parity, default : 4.793 / 5.500 / 5.062 e-06   mean 7.44 / 8.58 / 9.24 e-07   argmax MATCH x3
    parity, fast    : 4.329 / 6.797 / 6.210 e-06   mean 1.15 / 1.47 / 1.37 e-06  argmax MATCH x3
    speed, default  : 1166 ms median
    speed, fast     : 1162 ms median   (0.3%, inside a 20-51 ms spread)

So the hypothesis that the per-chunk horizontal reduction was costing real time is FALSIFIED: removing it changed
end-to-end time by 0.3% while making the mean error 55-85% worse (float accumulation instead of a double per chunk).
It stays behind the switch, off, as a measured non-improvement rather than being deleted -- the numbers are the
argument against it. This is what "a hypothesis is falsified by its own instrument" is supposed to look like: the
crafted, plausible optimisation earned nothing.

The reason is visible in the scaling curve, which is where the time actually goes:

    1 thread   2648 ms
    2 threads  1822 ms   (1.45x)
    4 threads  1359 ms   (1.95x)
    8 threads  1181 ms   (2.24x)
    16 threads 1711 ms   REGRESSION

2.24x from 8 threads is 28% parallel efficiency, which implies a serial fraction near 37% (Amdahl). And 16 threads is
worse than 8 on a 24-core machine, so the parallel regions are contending rather than scaling.

That reframes everything above it: the engine is at 29% of memory bandwidth AND 28% of parallel efficiency, and the
second number is the one with a 3x prize attached. Kernel micro-optimisation inside a region that already runs 3.6x
below the machine cannot move the total; the serial third must be found first. Next instrument: time inside versus
outside the parallel regions per layer, so the 37% is located rather than described.

## Where the 37% is: CPU time says the work is 2.65 s and only 2.8 threads' worth runs at once

No profiler was needed for the first cut, only CPU time versus wall time:

    OMP=8   wall 1.18 s   user 3.30 s   sys 0.21 s   (= 297% CPU, average concurrency 2.8 of 8)
    OMP=16  wall 1.54 s   user 4.81 s                  (more CPU burned, worse wall: contention)
    1 thread wall 2.65 s  = the CPU-seconds of real work

Solving wall = S + (work - S)/8 for the serial portion S:

    total work        2.65 s
    wall at 8T        1.18 s
    SERIAL portion    0.97 s   (37% of all work)
    parallel portion  1.68 s   -> would be 0.21 s at 8x
    if serial -> 0    ~0.21 s  = 5.6x faster

Two facts fall straight out of this and both matter:

* the 8-thread run burns only 25% more CPU than the serial run, so the threads are NOT spinning -- the machine is
  idle waiting, not thrashing. The 16-thread case is the one that burns CPU for nothing (4.81 s of user time for a
  slower wall), which is why 16 threads lose to 8.
* the prize is 5.6x, and it is entirely in the 0.97 s that does not overlap.

First hypothesis tested and already eliminated: the head matvec (463 M MACs) is not serial -- both OpenMP regions in
wubu_inkling2_model.c are the chunked vocab loop over the head, so it is parallelised. The layer path parallelises
inside in2_matvec_quant_mt, called ~3211 times per token, so the fork/join granularity there is the next place to look
rather than the head.

Next instrument, stated so it is not re-derived: accumulate omp_get_wtime() around the layer matvec regions and inside
in2_moe, print at exit under IN2_PHASE, and compare their sum with total wall -- the remainder is the serial 0.97 s,
localised by phase instead of inferred from Amdahl.

## IN2_PHASE, its first reading, and why it needs a master-only variant

The instrument is in: in2_ph_scope with cleanup-based nesting (a matvec inside in2_moe counts once, under moe), dumped
at exit under IN2_PHASE. First run, 8 threads, 3 tokens:

    PHASE moe=0.000 matvec_mt=0.000 matvec_impl=2.082 other=0.000   (sum 2.082 s)
    wall=1.18 user=3.32

Read honestly, this says two things and hides a third. It says in2_matvec_quant_impl accounts for 2.082 s against 3.32 s
of user time -- 63% of all CPU burned is inside the matvec implementation -- and that in2_moe is not on this path at all
(0.000), so the MoE entry point is not where the layer work happens for this model. What it also shows is its own
defect: the sum (2.082 s) EXCEEDS the wall (1.18 s), which is impossible for a serial measurement and means the counter
is aggregating across threads, not measuring the critical path. g_ph is shared while the depth counter is __thread, so
each worker adds its own wall time.

So the next fix is to the instrument, not the engine: accumulate only from omp_get_thread_num() == 0, or record per
thread and report the max, which is the critical path. Until then the 0.97 s serial figure from CPU-time arithmetic
stands as the number to beat, and 63% of CPU going to matvec_impl tells us the parallel side is where the work is --
consistent with a serial remainder made of everything else (norms, routing, sampling, orchestration).

## Tandem CPU+GPU, answered with numbers rather than principle

Asked directly: can the CPU do one thing while the GPU does another with fixed, vsync-like cadence, and be faster?
Yes -- that is exactly what a double-buffered fixed-cadence pipeline is, and the arithmetic for THIS machine and model
is narrow but real:

    weights                7.89 GiB
    GPU usable VRAM        6.70 GiB after leaving 0.5 GiB for activations/KV
    CPU share              1.19 GiB -> 59.5 ms at the measured rate
    GPU share (2x CPU)    167.4 ms/token  -> cadence 167 ms = 2.4x faster than today
    GPU share (3x CPU)    111.6 ms/token  -> cadence 112 ms = 3.5x faster
    GPU share (5x CPU)     67.0 ms/token  -> cadence  67 ms = 5.9x faster

The binding constraint is residency. If the weights are not resident and must cross PCIe each token, 7.89 GiB at
16 GB/s is 0.50 s before any arithmetic -- worse than the entire current step. Tandem therefore pays only when both
sides hold their shard in memory, which on this card means a model whose shard fits in 6.7 GiB.

And "perfect tandem timing always" is not achievable the way vsync achieves it: vsync works because the cadence is
FIXED and both sides are engineered to finish before the deadline, not because the work is uniform. The same trick
applies here -- a static per-layer split, a mailbox handoff, double buffering, and the slower side setting the cadence.
What you get is deterministic cadence with both units busy, not adaptive perfection; a late side stalls the line
exactly like a missed vblank.

## PHASE, corrected: the MoE parallelises fine; the serial time is outside it

With the counter restricted to thread 0 (so the sum can no longer exceed the wall), the picture is:

    8 threads   moe=0.326  matvec_impl=0.030   sum 0.357 s   wall 1.17 s
    1 thread    moe=1.622  matvec_impl=0.153   sum 1.775 s   wall 2.67 s

in2_moe is 61% of the work at one thread (1.62 of 2.67 s) and parallelises 5.0x (1.62 -> 0.33). The matvec impl is
nested inside it and correctly not double-counted. But at 8 threads only 0.33 s of the 1.17 s wall is MoE, which means
**0.84 s is spent outside in2_moe** -- the attention path, norms, routing, sampling and orchestration. That matches the
0.97 s serial figure from the CPU-time arithmetic and finally gives it an address: not the MoE, and not the head.

The attention matvecs are also NOT going through in2_matvec_quant_impl (0.030 s outside MoE at 8T), so the next scopes
belong on in2_matvec_nt_impl and the in2_matvec_quant wrapper -- one of them owns most of that 0.84 s.

## "CPU does the slow parts, GPU reuses them" -- answered with the measured split

The idea is a producer/consumer pipeline, and the split it needs is exactly the one just measured: CPU keeps the parts
that do not parallelise (0.98 s), GPU takes the GEMM-shaped 1.67 s.

    GPU 2x -> GPU side 0.83 s  -> pipelined wall = max(0.98, 0.83) = 0.98 s = 1.2x faster than today
    GPU 3x -> GPU side 0.56 s  -> same wall
    GPU 5x -> GPU side 0.33 s  -> same wall

The shape is right, the payoff is small, and the reason is quantitative: the serial side is the LONG POLE. Once the CPU
side is 0.98 s and the GPU does its share in 0.33-0.83 s, making the GPU faster stops helping entirely -- max() is
clamped by the CPU. Pipelining 1.2x today, and it only becomes 2.7x once the serial parts are shrunk.

And the one version of the idea that cannot work: having the CPU dequantise weights for the GPU to reuse. Dequantised
f32 for this model is 31.6 GiB per token; at 16 GB/s that is 2.02 s of PCIe, four times worse than shipping the packed
7.89 GiB (0.50 s) and worse than the entire current step. Reusable artefacts must be SMALL -- routing decisions, norms,
sampling, KV bookkeeping -- never weights. What the GPU needs from the CPU is decisions and scalars, not numbers.

Order of work that follows: shrink the 0.84 s serial remainder first (it is the long pole in both the CPU-only and the
tandem configuration), and only then pipeline, because a pipeline hides a fraction of a long pole and all of a short one.

## The serial 0.68 s is in2_matvec_nt_impl -- and it is not I/O, it is an unparallelised loop

With scopes on the attention path the remainder resolves:

    8T   moe=0.324  nt_impl=0.678  quant_wrap=0.028   sum 1.031   wall 1.17
    1T   moe=1.591  nt_impl=0.783                     sum 2.528   wall 2.67

in2_matvec_nt_impl takes 0.783 s at one thread and 0.678 s at eight: a 1.15x improvement on a 8x wider machine, i.e.
it is effectively serial, and it is 58% of the wall at 8 threads. That is the long pole, named.

It is also NOT memory delivery, so the obvious "DMA it" instinct needs correcting before it is acted on: system time is
0.10 s of 1.24 s CPU, and major (I/O) page faults are ZERO -- the weights are already in page cache. Async page-in,
io_uring or O_DIRECT would have nothing to overlap. What is serial is the arithmetic loop itself.

So the right form of "hand it to the other engine" is to move the nt_impl matvecs to a unit that runs them while the CPU
does the rest -- GPU via async copies (which IS DMA), or simply parallelising the loop on the CPU, which is cheaper and
has no residency constraint. That is the next change, and it now has a symbol, a byte count and a measured 0.68 s
attached to it instead of an Amdahl remainder.

### Where the pragma has to go

in2_matvec_nt_impl is the batched dense path the decode actually uses (wq/wk/wv/wo/wgate/wrel/head), taking nt tokens
and dispatching per ggml type. It has no OpenMP inside OR around it, which is why it scales 1.15x on 8 cores.

Parallelising it must be a parallel-for over the n_out OUTPUT ROWS inside whichever per-type kernel it dispatches to, not
over tokens: decode passes nt=1, so a token-level split would fan out one thread. Row-level splitting is also
arithmetic-safe -- each row is an independent dot over the same weights, so no summation order changes and the three
parity digits must stay exactly 4.793 / 5.500 / 5.062. That is the acceptance test for the change: same digits, less
wall.

## GPU lane re-measured on the hot path: slower AND wrong -- and why the sync is the defect

Moving the hot parallel part (in2_matvec_nt_impl, 0.678 s of a 1.17 s wall) to the GPU was re-measured directly, same
prompt, with IN2_PHASE, instead of through bench_tok.sh (which drives its own prompt and swallows stderr -- a run through
it reported argmax 371, the raw first token, and was discarded):

    CPU path   nt_impl=0.678  wall 1.17  parity 4.793e-06 argmax MATCH
    GPU lane   nt_impl=1.750  wall 2.33  parity max|d| 2.264 argmax MATCH, MISMATCH at the gate
               user 2.54 s on a 2.33 s wall

Two independent failures, both measured:

1. NO OVERLAP. user=2.54 s against a 2.33 s wall means the CPU stays busy for the whole run: the helper call blocks
   until the copy and the kernel return, so moving work to the GPU ADDS a round trip rather than hiding one. Real DMA
   syncing is issue-copy / return / do other work / wait only at the point of use, double-buffered. That is not what this
   lane does, and no amount of making the kernel faster fixes a handoff that never overlaps.
2. WRONG ARITHMETIC. 2.264 absolute error with a matching argmax is not rounding (baseline is 4.793e-06); the served
   bytes are wrong, the same class as the earlier sidecar offset/format defects.

Conclusion: the direction (fast parallel parts on the GPU, DMA-synced) is right, but this implementation cannot be
adopted and must not be patched into shape -- it needs an async double-buffered handoff before its speed means anything,
and its correctness defect fixed before its digits mean anything. Both of those are larger than a loop; they are a
sequencing change plus a data-contract change.

## What the CPU paths cost, A/B'd, and what that says about "it should be a GPU GEMM"

Three existing variants of the same matvec were measured on the hot path (8 threads, 3 tokens, same prompt):

    NT float path (default, dequantise row -> f32 AVX2 dot)   nt_impl 0.706   wall 1.20   parity 4.793e-06 MATCH
    fused quant kernels (IN2_NT_KERNELS=1)                    nt_impl 0.888   wall 1.36   parity 4.598e-06 MATCH
    GPU f16 lane (IN2_GPU_F16=1)                              nt_impl 1.750   wall 2.33   parity max|d| 2.264 WRONG

So the default is already the best CPU variant, the fused kernels are 26% slower (dequantising per row is cheaper than
the kernel's per-32 grid/sign work on this box), and the GPU lane is both slow and incorrect.

The incorrectness is NOT the batched path: a 1-token run is wrong too (max|d| 1.621), so the defect is in the
single-tensor contract between sidecar bytes and kernel, not in the M=nt GEMM. That has to be found with a one-tensor
A/B (same bytes, CPU dot vs GPU matvec) before any residency work, because every architecture below is built on it.

The architecture question, answered with the model's own sizes: the dense (non-expert) tensors are 3.0 GB as f16 and the
usable VRAM budget is 6.70 GiB, so the ENTIRE nt_impl workload fits on the GPU resident with room for activations. That
is the shape worth building: dense tensors resident on the GPU, all their matvecs as GPU GEMMs, and the CPU reduced to
feeding the quantised MoE bytes -- which are 6.2x denser than f16 and are the one thing that fits the CPU's bandwidth
better than the GPU's residency. The blocker is not the design, it is that today's GPU lane computes wrong numbers.

## The GPU lane's two defects, separated by an A/B and a thread count

A new tool, tools/f16_gpu_ab.c, isolates the single-tensor contract: it mmaps one sidecar, builds a deterministic
activation, computes the reference from wubu_f16_bits.h in double, calls the DLL export directly, and also tests the
transpose hypothesis. Verdict on blk.0.attn_q (2304 x 3072):

    row 0  cpu -0.141382  gpu -0.141548  rel 1.171e-03
    row 5  cpu -0.281354  gpu -0.281258  rel 3.408e-04
    transpose hypothesis worst_rel 5.19  -> NOT a transpose

So the kernel computes the right product with the right indexing. Three candidate causes remain, and two are now ruled
in by measurement:

1. THREAD RACE in the DLL's shared activation scratch. At OMP_NUM_THREADS=1 the end-to-end error collapses from
   max|d| 1.621 to 2.471e-03 -- a 650x improvement from removing concurrency alone. g_f16_sx is one global __half
   buffer; the source comment already warned it is not thread-safe, and the counters showed in_parallel=17.
2. ACTIVATION ROUNDED TO f16. Even single-threaded, 2.471e-03 exceeds the f16 half-ulp (4.883e-04) by 5x, and one
   matvec alone already shows 1.171e-03. The GEMM is A=f16 weights, B=__half activations, so the ACTIVATION is rounded
   before it is multiplied; the weight rounding is within contract, the activation rounding is a second, larger error
   that compounds over 24 layers.

The weight format is fine. What has to change is that the activation must not be reduced to f16 to satisfy a same-type
GEMM: either a per-call scratch plus a split (x_hi + x_lo, two GEMMs) or -- the honest version, and the one that matches
"we make it ourselves" -- a kernel that reads half weights and float activations into registers with float accumulation.
Both fixes are prerequisites for the GPU-resident design, because that design puts ALL dense matvecs behind this path.

## The float-activation kernel is exact -- and parity still misses, for a reason that is not a bug

wubu_cuda_resident_f16_matvec_x (own GEMV: half weights in device memory, FLOAT activations, float accumulation,
per-thread static scratch) against the double reference in tools/f16_gpu_ab.c:

    cuBLAS lane (f16 activations)   worst_rel 1.171e-03
    new GEMV     (float activations) worst_rel 6.840e-07     <- 1700x better, f32-exact

Wired in behind IN2_GPU_F16X and measured end to end (8 threads, 3 tokens):

    nt_impl 1.690 s   wall 2.23 s   parity 1.788e-03 / 2.782e-03 / 2.900e-03   MISMATCH
    (CPU path for comparison: nt_impl 0.683, wall 1.18, parity 4.793e-06)

So the kernel defect is FIXED -- 1.621 collapsed by three orders of magnitude -- and two separate limits remain, neither
of them a bug in this kernel:

1. PARITY cannot be met by an f16 copy of the weights, because f16 weights are not IQ2_XXS weights. A half-ulp of
   4.883e-04 per weight compounds to ~1e-03 end to end, which is exactly the band now seen (1.8-2.9e-03). Bit-parity
   with the quantised model therefore requires the GPU to consume the QUANTISED bytes, not a widened copy of them.
   This is the resident-block IQ2_XXS lane, and it is now the only parity-preserving GPU design left.
2. SPEED is latency, not throughput: 1094 calls per token, each doing one blocking H2D of the activation and one
   blocking D2H of the result. The kernel reads 14 MB in ~50 us of arithmetic and then waits on two round trips. No
   amount of kernel work fixes that; the calls have to be batched per layer (one upload, many matvecs, one download)
   -- which is the same async handoff the earlier measurement demanded from the other direction.

## The f16 header was a fork, not the owner -- now it is the owner, proven 1:1

The engine carried include/wubu_f16_bits.h as a 110-line COPY of waefrebeorn/wubu-f16-bits src/wubu_f16_bits.h (325
lines, with f64/f128/slot modes). Two implementations of the same conversion rules, agreeing only by maintenance -- the
exact failure the one-owner law exists to prevent, and the reason the library was not being used properly.

tools/f16_1to1.c proves the relationship instead of asserting it, using two translation units so the two headers are
genuinely separate implementations:

    widen  : 0 mismatches out of 65536          (every binary16 pattern)
    narrow : 0 mismatches                       (all exact halves + 522k inexact f32 patterns)
    1:1 -- the copy and the owner agree bit for bit

So the fork had not drifted numerically, and the fix is therefore safe to make: the copy was replaced with the owner's
file verbatim, and the engine was rebuilt and re-gated:

    build 0 errors
    parity 4.793e-06 / 5.500e-06 / 5.062e-06  argmax MATCH x3   -- identical to before the swap

That is the required shape of a de-duplication: prove the two agree to the bit first, swap, then show the end-to-end
digits did not move. What the engine gains is not just one fewer copy but the library's wider API (f64/f128/slot), which
the GPU lanes will need if they are ever to convert on device through the same rules.

## The quantised GPU lane keeps parity -- the first GPU path that does

Three resident GEMV kernels were written against the model's own bytes, each verified against its CPU owner with
tools/iq2_gpu_ab.c over a real tensor:

    Q8_0  (ty8,  blk.0.attn_k)   worst_rel 4.799e-07   MATCHES CPU
    Q6_K  (ty14, blk.0.attn_q)   worst_rel 1.295e-06   MATCHES CPU
    IQ2_XXS                      kernel written, tables generated from gguf_reader.c

Wired into in2_matvec_nt_impl behind IN2_GPU_Q (whole tensor, single token, not inside a parallel region, never for
exps), end to end at 8 threads / 3 tokens:

    parity     4.266e-06 / 6.259e-06 / 5.416e-06   argmax MATCH x3      <- KEEPS the 1e-4 gate
    per-type   ty8 0.320 -> 0.070 (4.6x)   ty14 0.247 -> 0.030 (8.2x)   ty12/13/18 unchanged
    nt_impl    0.695 -> 1.737 s          wall 1.18 -> 2.31 s

This is the difference between the two lanes in one line: the f16 lane widened the weights and could never be
parity-transparent (1.8e-3), while the quantised lane reads the model's own bytes and lands back inside the baseline
band. Parity and GPU are not in conflict; WIDENING was the conflict.

And it is not fast yet, which is the honest reading of the numbers: per-type time fell 4-8x while total wall doubled,
so 1.5 s of nt_impl is now unaccounted for by the per-type attribution. The instrument has to move to the dispatch
itself (time the cudaMemcpy+kernel+sync around each GPU call) before any speed claim is made.

Devil's advocate on my own kernels, from the research: llama.cpp's mul_mat_vec_q<14> does a Q6_K row of this size in
98.8 us per call (~59 GB/s effective), Q8_0 in 1.9 us; CUDA launch overhead is ~4.3 us per kernel, so 1094 calls per
token is ~5 ms of launch, NOT the 1.5 s gap. The gap is therefore in my kernels or in the blocking copies around them
(byte-wise loads were forced by unaligned rows; llama.cpp keeps the same layout and vectorises anyway), not in launch
overhead and not in "the GPU being slow". CUDA Graphs are the documented next lever (NVIDIA measured 10-15% on H100,
and one P100 project measured -1.4%, so it is a measurement, not a doctrine).

## First measured GPU speedup that keeps parity: 1.20x, with an honest spread

With the Q8_0 and Q6_K resident kernels wired (IN2_GPU_Q), 8 threads, 3 tokens, same binary, measured back to back:

    CPU path     min 1178  median 1202  max 1273  spread  95 ms
    GPU_Q path   min  959  median 1001  max 2265  spread 1306 ms
    parity      4.266e-06 / 6.259e-06 / 5.416e-06  argmax MATCH x3

1.20x on the median, and the minimum moved the same way (1178 -> 959), so the direction is real. The spread is not
acceptable yet: one run took 2265 ms, which is the residency upload for tensors first touched in that process, and it is
exactly why the earlier 2.31 s reading existed -- the run before it had a broken Q6_K kernel (misaligned uchar4 loads)
so every Q6_K call failed and fell back to the CPU while still paying the dispatch.

Phase attribution at this point: nt_impl 0.695 (CPU) -> 0.520, and of that 0.391 s is the DISPATCH itself over 738
calls, i.e. 530 us per call against ~12 us of arithmetic at this GPU's bandwidth. So the next lever is not the kernels
-- they are sitting at 44x under their own budget -- it is the handoff: one blocking H2D, one kernel, one blocking D2H
per matvec. Batching per layer (or CUDA Graphs, measured elsewhere at 10-15% on H100 and -1.4% on a P100, so it needs
measuring here) is what converts the remaining 0.391 s into overlap.

## 1.275x: padding, vector loads, pinned staging and device repack, with three caught bugs in the chain

Final measured state, same binary, back to back at 8 threads / 3 tokens:

    CPU      min 1169  median 1206  max 1222  spread 53 ms
    GPU_Q    min  937  median  946  max  964  spread 27 ms    1.275x
    parity   4.266e-06 / 6.259e-06 / 5.416e-06  argmax MATCH x3

Per-call cost of the two hot kernels in isolation (tools/iq2_gpu_ab.c, 200 repetitions, real tensors):

    Q6_K blk.0.attn_q  166.7 us / 35 GB/s  ->  125.0 us / 46 GB/s   (llama.cpp reference: 98.8 us / 59 GB/s)
    Q8_0 blk.0.attn_k   30.8 us / 81 GB/s  ->   30.7 us / 82 GB/s   (llama.cpp reference: 1.9 us -- see below)

What produced it, in the order it was measured:

1. PINNED STAGING. Pageable cudaMemcpy is driver-staged; moving both transfers onto our own pinned buffers took
   dispatch from 530 to 396 us per call and, more importantly, removed the 2265 ms first-touch outlier (spread 1306 ->
   61 ms).
2. BLOCK PADDING AT RESIDENCY. Rows are 1890 bytes and blocks are 210, so nothing inside a Q6_K tensor is 16-byte
   aligned. Residency now repacks every block to a 16-byte multiple once, letting the kernel use uint4 loads legally:
   35 -> 46 GB/s.
3. DEVICE REPACK. Doing that repack on the CPU cost every process start a full copy of every tensor and measured as an
   END-TO-END REGRESSION (982 -> 1083 ms) even though the kernel had got faster. Moving the repack to one kernel at
   upload recovered it (946).

Three bugs were introduced and caught in this stretch, each by a different instrument, and all three are worth keeping:

* uchar4 loads on 1890-byte rows faulted with a misaligned-address error that surfaced as memcpy rc=-10, NOT as a
  launch failure -- the kernel had been silently falling back to the CPU while still paying the dispatch. That is what
  the 1.5 s "unattributed" time actually was.
* async copies on a per-thread stream with kernels still on the DEFAULT stream produced max|d| 1.6 and, in the A/B
  tool, 7.4 us per call -- a 700 GB/s "speedup" that was simply the kernel reading stale buffers. The instrument that
  caught it was the A/B's correctness column, not the timer.
* the device repack kernel had a racy inner loop (every thread copying a different 16th of every block); it measured
  125 us and diverged at 2.286. One thread owns one block.

Remaining gap against llama.cpp on Q8_0 (30.7 us vs 1.9 us) is the next target: their Q8_0 GEMV vectorises 32 bytes per
lane with dp4a-style dot products, while this one does 8 scalar fmas per lane. Q6_K is within 27% of their number, which
is where the algorithmic shape matches theirs.

## 1:1 sweep: every servable tensor, and the metric bug that faked 17 failures

`tools/iq2_gpu_ab.c --1to1 <model> <lib.so>` walks EVERY tensor the lane can serve, dispatches by type, and compares the
first 8 rows against the CPU owner of that type. The flag exists because a kernel matching on one tensor is a sample,
not a proof: the lane dispatches on ggml_type, so a pass on blk.0.attn_q says nothing about blk.16.attn_gate.

    === 1:1 SWEEP: 111 checked, 0 not 1:1, 633 skipped ===

The first run of this sweep reported 17 failures in the 1.5-1.9e-05 band, and every one of them was the instrument:
the error was normalised by the ROW's own magnitude, so an absolute error of ~1e-7 on a row whose reference happened
to be near zero read as a relative error of 1e-2. Normalising by the maximum |reference| over the checked rows instead
turned all seventeen into passes at <=1e-5. A relative-error gate must be scale-relative or it manufactures failures on
cancelling rows -- and it must be able to say WHICH row and by how much, or the "failure" is unfalsifiable.

Flow, for the next reader (flag -> symbol -> type):

    IN2_GPU_Q=1  wubu_cuda_resident_q8_matvec   ty8  Q8_0    34-byte blocks, 32 lanes x 8 weights
                 wubu_cuda_resident_q6k_matvec  ty14 Q6_K    210-byte blocks, 32 lanes x 8 values
                 wubu_cuda_resident_iq2_matvec  ty16 IQ2_XXS 66-byte blocks, 32 lanes x 8 values
    served only for: whole tensor (elem_off == 0), nt == 1, name not "exps", and NOT inside an OpenMP region
    everything else falls through to the CPU path unchanged
    residency: block-padded to 16 bytes at upload by a device repack kernel; per-thread stream; pinned staging

Housekeeping: `ps -eo stat= | grep -c '^Z'` = 0 and no stray in2_logits/ptxas at the time of this sweep.

## Measurement protocol: warm up first, or the median is half warm-up

`PHASE_GPUQ` read 1.634 s on the first run and 0.255 / 0.259 s on the next two, same binary, same command. The model is
7.90 GiB and the machine has 90 GiB free, so this is page-in of the weights plus one-off residency upload -- not the
lane. `IQSTAT slots=108 uploads=108 hits=630` confirms the cache itself works: 108 uploads pay for 738 dispatches.

Bench protocol is now: one warm-up run, discarded, then N measured runs. With it:

    CPU    min 1178  median 1212  max 1230  spread 52 ms
    GPU_Q  min  938  median  950  max  987  spread 49 ms    1.276x

This is the number to quote. Any earlier comparison that omitted a warm-up was comparing two different first-touch
costs, which is why the same configuration appeared to move between 946 and 1083 ms.

## The head on the GPU: verified, and a measured non-improvement

`output.weight` is 2304 x 201024 = 463 M MAC per token -- the largest single dot product in the engine, and until now it
was the one tensor of its type NOT on the lane. The IQ4_XS twin (`wubu_cuda_resident_iq4xs_matvec`) mirrors
`in2_dot_iq4_blk` index for index: one lane per 8 values of a 32-value sub-block, nibble through the same 16-entry sign
LUT. Two bugs found by the A/B before it ever ran end to end: `qs` never advanced by 16 bytes per sub-block, and the
activation was indexed by the local offset instead of `ib*32 + j`. After both, worst_rel **7.045e-07** on the real
tensor, and the whole 201024-row GEMM goes in one dispatch instead of a row loop.

End to end it is SLOWER:

    without head on GPU   min 947  median 949  max 961  spread 14 ms
    with head on GPU      min 949  median 954  max 980  spread 31 ms

5 ms worse, which is the kernel's own per-call cost (7.4 ms for 246 MB = 33 GB/s) exceeding what the CPU loop costs.
It is therefore opt-in behind `IN2_GPU_HEAD`, off by default, kept as the argument against itself -- exactly like
IN2_FAST_IQ2XXS. The lesson repeats: a kernel being correct says nothing about it being faster, and being faster in
isolation says nothing about the total.

Where the weights actually are, measured from the offset deltas of the 744 tensors (not assumed from type tables):

    ty=42 Q2_0     1.51 GiB  19.1%      ty=16 IQ2_XXS  1.14 GiB  14.4%   <- served
    ty=40 NVFP4    1.25 GiB  15.8%      ty=17 IQ2_XS   1.10 GiB  13.9%
    ty=22 IQ2_S    1.01 GiB  12.8%      ty=19 IQ1_S    0.74 GiB   9.4%
    ty=23 IQ4_XS   0.47 GiB   5.9%  (head + embedding)

The lane serves 14.4% of the model by weight. The experts are the other 71%, and they are random-access under top-k
routing rather than dense -- which is the next question, and a different one from "more dense GEMMs".

## DMA timing, measured on its own

`tools/dma_timing.cu` separates the copy from the arithmetic at the sizes the engine actually moves (120 reps, warm):

    H2D pageable  K=2304 (9.0 KB)        1.42 us    6.5 GB/s
    H2D pinned    K=2304 (9.0 KB)        1.21 us    7.6 GB/s
    D2H pageable  n_out=1024 (4.0 KB)    5.15 us    0.8 GB/s
    D2H pinned    n_out=1024 (4.0 KB)    0.94 us    4.3 GB/s    5.5x better than pageable
    D2H pageable  n_out=3072 (12 KB)     6.37 us    1.9 GB/s
    D2H pinned    n_out=3072 (12 KB)     1.20 us   10.3 GB/s    5.3x better
    D2H pinned    n_out=201024 (785 KB) 28.86 us   27.9 GB/s
    H2D pinned    5.81 MB (one Q6_K)   300.25 us   19.4 GB/s

Three things this settles:

1. Pinned staging is worth 5.3-5.5x on the SMALL results, which is most calls. That is why dispatch went 530 -> 396 us.
2. A single 5.81 MB weight upload costs 300 us at 19.4 GB/s. The engine's old "345 us per call" was the same order as ONE
   weight upload -- residency, not arithmetic. Any per-call number near 300 us should be read as a suspected re-upload
   until disproved by IQSTAT (which reports uploads vs hits).
3. The head call at 7.4 ms cannot be DMA: its output is 785 KB = 28.9 us and its input 9 KB. Those 7.4 ms are kernel
   shape, not transfer.

## Two external sources, one theorem: fork independent branches, join before the consumer

wubumm (own repo, commit 8579ad4 "parallel tiles (4.3x measured)"): a single tile runs at 152 GFLOPS = 0.6% of the card's
fp16 tensor peak, so it is latency-bound and leaves the GPU idle; running 4 tiles at once measured 4.3x for zero extra
work. hyperflare-inference v0.4.4 (docs/performance-work.md, "Independent branch overlap"): declares simultaneous
scratch through register_parallel and lets QKV projection, QSA index projection, shared-expert routing and routed
experts run on auxiliary streams, joined before gating/attention, then captured into a CUDA graph so the host is not
involved at all.

The same shape applies here and is not yet implemented: this engine dispatches every matvec on one stream and SYNCS
before returning, so q/k/v of a layer -- three independent GEMMs -- run strictly one after another. The lane already has
a per-thread stream and pinned staging; what it lacks is a submit that does not sync and a join the caller controls.
That is the next change, and the A/B for it is bit-identical output plus a lower wall, not a lower per-call time.

## Tandem lanes: 1.27x wall, and parity 6.3e-02 -- so it does not ship

Built one library that carries every lane (`iq2` dense GEMMs + `quant` MoE batch + `attn_ops`), linked against
`wubu_backend.o` and `wubu_kernel_backends.o` so it actually LOADS (the previous two attempts died on
`g_use_gpu_backend` and then `wubu_backend_cpu_get`, and every number taken in that state was the CPU path pretending
to be the GPU -- hence the new WARN in in2_qsym).

    CPU                     min 1161  median 1188  spread 54 ms
    dense lane only         min  987  median  993  spread 13 ms
    tandem dense + MoE      min  910  median  932  spread 45 ms

The tandem configuration is the fastest thing measured in this engine so far, and it is NOT admissible:

    PARITY pos 0 max|d|=6.274e-02 mean|d|=9.842e-03 MISMATCH
    PARITY pos 1 max|d|=9.723e-02 mean|d|=1.877e-02 MISMATCH
    PARITY pos 2 max|d|=3.063e-01 mean|d|=5.427e-02 MISMATCH

Three orders of magnitude worse than the 4-6e-06 band the dense lane holds. The likely cause is structural rather than
a bug: the MoE batch lane quantises the ACTIVATION to Q8_K before the expert matvec (the llama.cpp shape), while the
reference path multiplies f32 activations. That is a different arithmetic, not a wrong implementation -- which is why it
must be labelled an accuracy TRADE and left off, never quietly enabled because it benchmarks well.

Rule this session keeps re-learning: faster is not a result until parity says so. IN2_MOE_BATCH stays opt-in and off.

## Q2_0 on the lane: 19.1% of the model, and the two gates that hid it

`ty=42 Q2_0` is the largest single type in the file (1.51 GiB, 19.1%) and had **no CPU fused dot at all** — the engine
dequantises each row to f32 and then dots it. So it is the cheapest thing to win: `wubu_cuda_resident_q2_matvec` mirrors
`dequantize_row_q2_0` (18 bytes / 64 values, d f16 + 16 packed bytes, four 2-bit codes per byte, value (q-1)*d), one lane
per 2 values so a warp covers exactly one block.

    expert slab blk.0.ffn_down_exps.weight: checked=8  bad=0  worst_rel=1.688e-07  row 5 rel 0.000e+00
    per-call 20.6 us  (0.75 MB -> 36 GB/s)
    === 1:1 SWEEP: 137 checked, 0 not 1:1, 607 skipped ===

Two things had to be fixed before that number could be trusted, and both were invisible from outside:

1. **The sweep skipped every `exps` tensor.** The expert slabs are most of the model by weight; a sweep that walks past
   them verifies the 14% and reports the rest as done. Removing the skip took the check count 111 -> 137, and the
   exps rows are where Q2_0 actually lives.
2. **The gate used `n_in % 256 == 0`.** Expert rows are `DFF = 1152` values and 1152 % 256 = 128, so the condition was
   false for every expert — the block read as "not applicable" rather than "blocked". A per-type check (Q2_0 needs 64,
   Q6_K/Q8_0 need 256) is the correct condition; a blanket 256 silently excluded the only tensors the code existed for.

### And the reason the experts were never on the lane at all

`EXPGPU try=0` — the gate was never *entered*. The default expert lane is not `in2_matvec_quant_impl` at all: it is
`in2_matvec_quant_nt` (`src/wubu_inkling2_fwd.c:3161`), the expert-major batched path, which every layer reaches through
`in2_matvec_quant_nt(&L->gate_up, …, nb, 2*DFF, d, …)`. Hooking `_impl` could never have fired.

Worse for parity: that nt path sets `q8_0_act = (ty == 8 || ty == 40 || ty == 42)` and quantises the ACTIVATION to Q8_0
blocks before the integer GEMM. So a f32-activation kernel for ty42 is not an optimisation of this path, it is a different
arithmetic and would move the logits. The parity-preserving GPU expert kernel has to be a Q2_0 x Q8_0 integer dot — 2-bit
codes and int8 activations in the same register, `dp4a` across a 32-value sub-block — which is the next piece of work.

## Q2_0 experts on the lane: it fires, parity holds, and it is 6% SLOWER

The hook went in at the ty42 fast path (`src/wubu_inkling2_fwd.c:1085`), which is the site that actually runs for the
down-experts (lane 3), and it uses **f32** activations -- so the f32 kernel is the parity-correct one here, and the
Q8_0 twin written earlier belongs to the nt lane that is never reached. Measured:

    GPU_Q (experts on lane)   calls 837  (was 738)   parity 4.777/5.675/4.517e-06  MATCH
                              bench    min 1020  median 1030  max 1040
    GPU_Q (experts on CPU)    calls 738             parity 4.266/6.259/5.416e-06  MATCH
                              bench    min  948  median  960  max  973
    CPU baseline              bench    min 1169  median 1174

It fires, the numbers stay inside the gate, and the configuration is **worse**: 960 -> 1030 ms. So it is opt-in behind
`IN2_GPU_Q2X` and OFF, and the honest reason is not uploads:

    IQSTAT slots=361 uploads=361 hits=1169     (nothing evicted, cache not thrashing)

The expert loop is already an `omp parallel for`. Each thread calls the lane, each call ends in its own
`cudaStreamSynchronize`, so eight host threads spend the loop blocking on one device -- the CPU is no longer doing the
sum, but it is also no longer doing anything else while it waits. Serialisation moved from arithmetic to synchronisation
and the total went up.

That is the real lesson of this whole chain, and it is the same one wubumm measured from the other side: **the win is in
how work is submitted, not in who does it.** The fix is a per-layer batched submission -- gather the layer's active expert
slabs, one upload, one launch, one join -- not one synchronised call per expert.

## External references, sequestered (for the engine and for wubuwizard later)

- **Inkling-2-mini at 2000 tok/s prefill / 80 tok/s generation** on AMD "Loom" (github.com/ROCm/hrx-system, via
  @kbsingh). This engine runs the SAME model at ~3 tok/s, so the gap to a mature heterogeneous runtime on this exact
  checkpoint is ~26x. hrx-system is a graph-based heterogeneous compute stack (Loom language/compiler, microsecond JIT,
  no LLVM or ROCm dependency, `loom-serve` hosting several models); the transferable part is the execution graph across
  CPU/GPU/NPU, which is exactly the "one submission, many branches" shape that the per-call sync above lacks.
- **Gemma 4 fine-tuning guide (Google, 17 guides + 40 diagrams)**: VRAM tiers (a 24 GB card fine-tunes a 31B), training
  methods, image/audio tuning, GGUF export. Training-side material for wubuwizard, not this parity work.
- **Basalt 0.6.0** inference engine: 438 tok/s on an RTX 5090 (705 tok/s structured output), 144 tok/s on a 26B with a
  5060 Ti. Again an engine-side gain, not a model-side one.

## Plan step 3: batching the down-projection -- NaN, and slower, so it is disabled

The code carried its own note from an earlier window ("down still goes per expert: its activation differs per expert, so
batching it needs an act_stride the entry does not have yet"). That entry now exists:
`wubu_cuda_resident_q2_multi(n, ids, ws, wb, xs, K, ys, n_out)` takes per-expert activations, uploads them contiguously,
enqueues one kernel per expert on one stream, and performs a **single** synchronisation at the end instead of one inside
the loop. Measured:

    batch on   parity 0.000e+00 mean|d| nan  argmax eng=0  MISMATCH      bench 1031/1038/1045
    lane only  parity 4.266/6.259/5.416e-06   MATCH                     bench  948/ 951/ 955
    CPU        parity 4.266/6.259/5.416e-06   MATCH                     bench 1175/1177/1179

So it is wrong AND slower. The hook is disabled in place (`const int q2b = 0;`) with the measurement written next to it,
and the library entry is kept unused rather than deleted, because the idea is still the right one and only the wiring is
suspect.

First hypothesis to check, recorded before checking it: the contiguous gather assumes `act` is `got*DFF` floats laid out
k-major. That is true for the per-expert arena in the okall lane; it is unverified for this lane's buffer, and a stride
mistake there would read expert k's activation into expert k+1's projection -- which looks exactly like this: finite per
call, NaN after the weighted sum.

The rule this is the fourth instance of this session: **"it fires" is not "it works", and "it works" is not "it helps".**
Both have to be measured, and the batch path failed both tests.

### The batched entry is correct; the engine integration is not -- and the difference is not yet known

`tools/iq2_gpu_ab.c --multi` calls the batched entry directly, with n DISTINCT activations against one slab, and compares
every result to the CPU owner:

    n=1  k=0 worst_rel 1.688e-07  MATCH
    n=3  k=0 1.688e-07  k=1 1.207e-06  k=2 2.110e-07  MATCH

So the batch indexing, the per-expert activation slicing and the contiguous upload are all correct. Two hypotheses about
the engine failure are now dead:

- **act layout (k-major stride).** Disproved: `act` is `TOPK*DFF` and indexed `act + k*DFF` in the loop itself, and the
  standalone probe reproduces that layout exactly and matches.
- **shared staging race.** The batch entry used file-static `q_ax`/`q_oy`/`h_abp` while the per-call entries use
  __thread buffers, and the expert lanes run inside omp regions -- a real defect, now fixed (they are __thread), but the
  NaN survives it.

Remaining candidates, in the order worth testing: the slab list this lane builds (`ids42/ws42` from `map_ptr` on a
shifted tensor) differing from the standalone slab, `got` and `TOPK` disagreeing in a way that puts `xs[k]` past the
arena, or the multi entry being re-entered from another lane while this one is mid-flight. Not guessed at further: the
hook is disabled, the entry is unused, and the next move is a debug print of the actual slab bytes and lengths at the
engine call site, compared against the same slab read standalone.

### Resolution: the NaN does not reproduce after the __thread fix

After making the batch entry's staging buffers `__thread` and rebuilding BOTH the library and the engine, the batched
path no longer engages in this build at all (the `Q2DBG` counter reads 0), and the single-call expert hook that shares
its call site is parity-clean:

    IN2_GPU_Q2X=1   parity 4.777/5.675/4.517e-06  MATCH   (calls 837, the per-expert hook)
    default lane    parity 4.266/6.259/5.416e-06  MATCH   (calls 738)
                    bench  min 946  median 953  max 961   (CPU 1176/1177/1179)  = 1.23x

Two readings are consistent with this: the shared-staging race was the cause and the earlier NaN retest measured a
library built before the fix; or the batch gate is simply not being taken now. Both leave the same instruction for next
time, and it is the one that cost the most here: **rebuild the .so and the engine in one step and print which binary
each run loaded** -- three separate hours of this session were spent comparing numbers from mismatched builds.

The per-expert single-call hook stays the only expert configuration that is both correct and measured (6% slower than
CPU, so off). The batch entry stays unused. The dense lane remains the one durable win: 1.23-1.28x with parity intact.

## Per-part profile: the expert work is 64% gate_up, 31% down -- and I spent the whole session on the 31%

The counters were already being accrued and never printed. `IN2_PARTS=1` now dumps them (with `IN2_THREADS=1` for
attribution that sums to the wall; on 8 threads each thread adds its own slice, so read the RATIOS, not the totals):

    PARTS decode: region=2.263 gu=10.267 act=0.846 dn=4.941 acc=0.002 | route=0.008
    PARTS share : gu=63.9%  act=5.3%  dn=30.8%  acc=0.0%   (of 16.057 s of thread-summed expert work)
    PHASE moe=0.363 nt_impl=0.709  (sum 1.100 s)            [8 threads, 3 tokens]

The split is exactly the MAC ratio, which is the useful part: gate_up computes `2*DFF` outputs over `K = d` (2304 x 2304)
and down computes `d` outputs over `K = DFF` (2304 x 1152) -- precisely 2:1, and the measurement says 63.9:30.8. So the
CPU expert lane is uniformly compute-bound: no part of it is hiding a memcpy or a synchronisation, it is arithmetic all
the way down, and the only way it gets faster is more FLOPs per second.

Which means the targeting was wrong. Every expert experiment this session -- the single-call Q2_0 hook, the batched Q2_0
multi entry, the Q8_0 dp4a kernel -- aimed at `down` (ty42), which is **31%** of expert work. The other **64%** is
`gate_up`, and it is ty22 (IQ2_S), which has no GPU kernel at all. That is where the next kernel goes, and the Q2_0 work
is the smaller half of a two-part job rather than the job itself.

## IQ2_S on the lane, and the type that the profile actually pointed at

`wubu_cuda_resident_iq2s_matvec` mirrors `in2_dot_iq2s_blk` (src/gguf_reader.c:2692): an 82-byte block per 256 values,
d f16 at [0..1], qs[64] at +2 (second half is the sign bytes), qh[8] at +66, scales[8] at +74, two scales per ib32 (low
nibble for l<2, high for l>=2), one lane per value so a warp is exactly one 32-value group.

    === 1:1 SWEEP: 142 checked, 0 not 1:1, 602 skipped ===     (137 before ty22 joined the sweep)

Two things came out of building it:

- **The grid is 1024 entries, not 256.** The index is eight bits from `qs` plus two more from `qh`. Declaring 256 gave
  "too many initializer values" at compile time. The table is `#include`d from the engine's own `iq2s_grid.inc` rather
  than retyped, so this was caught by the compiler instead of by a silent wrong answer -- which is the argument for
  including a table instead of copying it.
- **`ffn_gate_up_exps` is ty19 (IQ1_S), not ty22.** So the 63.9% of expert work identified by IN2_PARTS belongs to
  IQ1_S, and the IQ2_S kernel above serves the ty22 tensors (12.8% of the file) elsewhere. Getting the type from the
  tensor is the whole reason `--1to1` reports a type per line; guessing "gate_up must be the IQ2_S one" cost a kernel
  written against the wrong format's layout.

Next kernel is therefore IQ1_S (ty19, 9.4% of weights, 63.9% of expert time), and it is the one that matters.

## ty22 gate_up on the lane: fires, parity holds, and buys nothing (within noise)

`ffn_gate_up_exps` is a MIXED-type tensor across the model: `blk.0` is ty19 (IQ1_S) and `blk.16/19/20/21/23` are ty22
(IQ2_S). The IQ2_S kernel covers those layers only; the sweep's own per-line type output is what showed this.

    IN2_GPU_Q2S=1  PHASE_GPUQ calls=759 (was 738, +21 = 7 layers x 3 tokens)  -> the hook fires
                   parity 4.525/6.095/5.305e-06  MATCH
    bench on   983/1006/1037  spread 54
    bench off  987/1011/1029  spread 42

A spread larger than the delta means no result was measured: this is NEUTRAL, not a win. It stays opt-in and off.

That is now three independent measurements pointing at the same wall:

    down, per call     -6%          (1030 vs 960)
    down, batched      NaN, slower  (1038 vs 951)
    gate_up, per call  neutral      (1006 vs 1011, spreads 54/42)

Per-call `cudaStreamSynchronize` inside an already-parallel expert loop is the binding constraint, and no amount of
kernel work moves it. The next real step is not another kernel -- it is a submit/join API: enqueue the whole layer's
expert work (all types, one activation upload), let the CPU do its scale/activation passes while the GPU runs, and join
once at the layer barrier. The `q2_multi` entry is the prototype of that and is arithmetically proven by `--multi`
(n=1 1.688e-07, n=3 1.688e-07/1.207e-06/2.110e-07); what remains is joining it to the engine correctly.

Also worth recording: the ty22 hook silently did not exist for two builds. The patch script died on an assertion before
writing anything, the build still passed (the assertion was in the Python, not the C), and the "measurement" that
followed was CPU against CPU -- parity bit-identical, which is the tell. The type-counter printed `Q2S sym missing` the
moment it was asked, which is why hooks in this file now carry one.

## Fork/join, measured: submit+join is 1.08-1.09x over one synchronised call each

The lane now has the two halves the external engines describe -- `wubu_cuda_lane_submit` (enqueue, own stream and
buffers, return immediately) and `wubu_cuda_lane_join` (one synchronisation, copy every result back). `tools/iq2_gpu_ab.c
--defer` measures the difference on N independent projections of one tensor, same kernels, same inputs, so the delta is
submission shape alone:

    blk.0.attn_q.weight ty=14 n=8
      sequential    0.999 ms  (124.9 us/call)
      submit+join   0.916 ms  (114.5 us/call)  speedup 1.09x  mismatches 0

    repeated: 1.08x (0.985 -> 0.912 ms), 1.09x again -- reproducible, zero mismatches

So the hypothesis that three hardware sessions of measurements pointed at is confirmed: the join inside the per-call
entry was costing ~10% even when every call's arithmetic is identical. This is INCREMENTAL on top of the lane's 1.27x,
because it changes only how the same kernels are issued.

Why it is not the 4.3x wubumm saw: their tiles were latency-bound at 0.6% of fp16 peak with 4-way concurrency. These
GEMVs already run at 46 GB/s over 5.81 MB tensors -- near the 73.6 GB/s measured peak -- so overlapping two of them
gains the launch/copy tail, not a factor. The size of the win is set by how much of each call is DMA and launch
overhead, and at this tensor size that is about a tenth.

Next: wire submit/join where the engine has genuinely independent branches (q/k/v of the same layer are the obvious
three, joined before the attention core computes with them), then measure end to end. The standalone number says the
ceiling for that change is ~10% of the projections' time, not of the whole token.

### It scales with queue depth

    n=8   96.5 -> 88.8-89.3 us/call   1.06-1.09x
    n=16  96.4 -> 84.5 us/call        1.14x

More independent submissions per join, more of the launch and DMA tail hidden. That is the shape a layer's worth of
experts has (11 per layer), and it is why the batched entry was worth pursuing -- the multi entry is the same idea with
the CPU-side prep hoisted too.

## Q4_K (ty12) on the lane: the first new type that moved the end-to-end number

`ty12` is 14 dense attention tensors -- `blk.18/19.attn_q`, `attn_gate` and neighbours -- and at 0.065 s of 1.100 s it
was the biggest type the lane did not serve. Kernel added, verified, wired, measured:

    1:1 SWEEP: 156 checked, 0 not 1:1   (was 142 before ty12 was in the table)

    IN2_GPU_Q=1  PHASE_GPUQ calls=780   (759 before: +21 = the Q4_K calls, so the branch fires)
                 parity 4.247/5.889/4.802e-06   MATCH
    bench on   878/887/893    spread 15
    bench off 1172/1180/1189  spread 17        1.33x

That is the fastest configuration measured in this engine: 1.33x against 1.27x before, an ~85 ms/token-stack improvement
with a spread of 15 ms. Unlike the last three experiments this one sits well outside its own spread, which is the only
reason it gets to be called a win.

Format notes that cost a round trip: Q4_K is 144 bytes per 256 weights, `d(f16) dmin(f16) scales[12] qs[128]`, with the
qs half-nibbles as 32 low then 32 high per 64 elements, each half with its own 6-bit scale/min from
`get_scale_min_k4`, and the values UNSIGNED: `y = d*sc*q - dmin*m`. The dequant is evaluated per element and only then
multiplied into x, so the sole difference from the CPU path is the warp's summation order.

The 14 initial "failures" were the probe, not the kernel: `cpu_dot()` in `tools/iq2_gpu_ab.c` had no `"q4k"` case and
silently fell through to `in2_dot_iq2_xxs_f32`, comparing a Q4_K result against an IQ2_XXS reference. `worst=1.000e+00`
on every tensor of the new type, and 0.000e+00 on nothing, is the signature of a reference mismatch rather than an
arithmetic one -- check the oracle before the kernel.

Next by the same census: Q5_K (ty13, 16 tensors, 0.049 s) and IQ3_XXS (ty18, 3 tensors, 0.011 s) are the dense types
still on the CPU path.

## Q5_K (ty13) on the lane, and the lane's batch scaling

`ty13` is 16 tensors (`blk.3/16.attn_q`, `blk.18.attn_gate`, `attn_v`, ...) at 0.049 s, and it is the one dense type with
**no fused CPU dot at all** -- it reached the dispatcher through the generic rows driver, which is why the probe's
reference had to be dequantise-then-dot in double via `gguf_dequantize(row, 13, n, r)`.

    1:1 SWEEP: 172 checked, 0 not 1:1   (was 156)

    PHASE_GPUQ calls 780 -> 834   (+54 = 18 tensor-token pairs, branch proven to fire)
    parity 4.616/4.675/4.550e-06  MATCH

Layout: 176 bytes per 256, `d dmin scales[12] qh[32] qs[128]`. `qh[lane]` holds two bits per 64-element chunk -- bit
`2g` is the high bit of the low-nibble half, `2g+1` of the high-nibble half -- so one lane's byte describes the same lane
index in all four chunks, and values are 0..31: `(qs nibble) + 16*(qh bit)`, still unsigned `y = d*sc*q - dmin*m`.

### The lane now scales with batch size

    tokens   GPU median   CPU median    speedup   spreads
      3        875 ms      1171 ms       1.34x     63 / 90
      5       1170 ms      1933 ms       1.65x     42 / 133
      8       1652 ms      2982 ms       1.81x     52 / 44

Per token that is 291 -> 234 -> 206 ms on the lane against 390 -> 386 -> 373 ms on the CPU. This is the shape one would
expect from a per-call lane: a fixed launch-and-DMA cost per matvec amortises over more rows as the token batch grows.
It also means the honest way to quote this engine's GPU number is with the batch size attached -- a bare "1.3x" is the
3-token figure and understates the lane.

Cumulative, this window: ty12 + ty13 took the lane from 1.27x (dense types 8/14/16/22/23/42 only) to 1.34x at 3 tokens
and 1.81x at 8.

Remaining dense types still on the CPU path, by the census: IQ3_XXS (ty18, 3 tensors, 0.011 s), IQ4_NL/other two-bit
families, and the BF16 `attn_sink_proj` (32 tensors, unquantised). The gate_up experts span four types (IQ1_S 6, IQ2_XS 6,
IQ2_XXS 7, IQ2_S 5) -- the lane serves IQ2_S and IQ2_XXS, so IQ1_S and IQ2_XS are the next expert-format kernels if the
expert path is revisited.

## ty8 does not belong on the lane (measured twice, both forms)

After ty12/ty13, ty8 (Q8_0, **85 tensors**) was the largest named type cost left at 0.099-0.134 s. It was wired three ways
and every one of them measured neutral:

    CPU only                      1891 ms   (378 ms/token, 5 tokens)
    lane, one synchronised call   1165 ms   (233 ms/token)
    lane, submit + join           1184 ms   (237 ms/token)
    no ty8 on the lane            1163-1190 ms on earlier runs      <- the baseline the above is noise against

The 85 tensors are individually small (`attn_k`/`attn_v` are 1024 wide, `attn_rel` 384), so at this size a synchronised
launch costs about what the CPU dot costs, and the submit/join ring's own allocation and join overhead lands on top.
Reverted: ty8 stays on the CPU path. The evidence that the revert is exact is the parity digits returning to
`4.616/4.675/4.550e-06` and the call counter to 834 -- with the hook live they were different numbers, so the GPU really
had been substituting values.

### Why the first ty8 attempt was dead code, and the rule that prevents it

The hook was first placed in the dispatcher's **generic kernel branch**, guarded by `ty == 8`. It never ran, and
`IN2_TRACE_NT` printed nothing at all for ty8 -- because `in2_matvec_nt_impl` gives each hot type **its own early-return
block**, and ty8's block (`n_in % 32`, feeding FLOAT activations to `in2_dot_q8_0_f32`) returns long before the generic
branch is reached. The generic branch only ever sees types that do not have their own block.

So the rule for this file: before hooking a type, find that type's own `if (ty == N && ...)` block and confirm which
activation format it feeds. Two corollaries that both cost a build here: ty8 takes f32 activations (not the q8_0 blocks
its name suggests), and a kernel written for the generic branch has no caller if the type returns earlier.

## The lane's shape experiments are all inside the noise now

Two more shapes were measured and both came back neutral, which is itself the finding:

    ty12/ty13 per token, one synchronised call each   1170 / 1180 ms   (spread 12 / 373)
    ty12/ty13 per tensor, submit x nt + one join      1167 / 1153 ms   (spread 7 / 66)

0.3% on the tight pair. The standalone probe said 1.08x (n=8) and 1.14x (n=16) for the same change, so the difference
is instructive: in the probe the kernel dominates and the launch tail is worth reclaiming; in the engine the weight DMA
dominates (5.81 MB per call at 46 GB/s against a measured 73.6 GB/s peak), and overlapping five of those saves nothing
because they are already bandwidth-bound, one after another, on the same link.

Both the defer path and the ty8 path were removed rather than left env-gated. The tree carries one GPU form per type.

### Where this leaves the lane, and what the next real lever is

On the lane: ty8 (single-token), ty12, ty13, ty14, ty16, ty22, ty23, ty42 -- 172 tensors 1:1, engine parity 4.6e-06
against the f64 oracle, 1.34x at 3 tokens and 1.81x at 8.

Measured neutral or negative and NOT in the tree: per-call experts (-6%), batched experts (NaN at the time, separately
proven arithmetic), ty8 in three forms (neutral), ty12/ty13 deferred join (neutral), gate_up per call (neutral).

The jump word in every one of those is bandwidth: these GEMVs run at 46 GB/s of a measured 73.6 GB/s peak, so shape
changes move a tenth of a tail while the bytes keep costing the same. The next lever that is not micro-tuning is
therefore to move FEWER BYTES, not to issue the same bytes better: keep the resident copy in the packing the kernel
wants (one read per block rather than a strided block read), or feed activations as q8_0/q8_K blocks on every lane so
the per-call activation upload becomes 1/4 of its float size. The f32 activation upload is the one cost in the lane that
is pure overhead at 2304 floats.

## Moving bytes instead of shapes: the nt-aware kernel (first type)

Everything in the shape experiments was inside the noise because none of it touched the bytes. The engine calls the lane
once per token, so a 2304x3072 Q6_K tensor (5.81 MB) is streamed **nt times per forward**. A nt-aware kernel unpacks each
weight block once and applies it to nt activations held in nt accumulators:

    blk.0.attn_q.weight ty=14 n=5
      per-token   0.542 ms  (108.4 us/token)
      nt-aware    0.331 ms  ( 66.1 us/token)   1.64x
      bit-identical NO, worst_rel 9.537e-07, over_tol 0

Not bit-identical, and the reason is ordering rather than error: the single-token kernel sums per BLOCK
(`acc += lane_dot(block)`) while the nt form accumulates per ELEMENT across blocks, so the partials group differently.
9.5e-07 is four orders inside the 1e-4 gate.

End to end it is small, because ty14 was only ~4% of token time to begin with:

    tokens=5   GPU 1163 ms  ->  GPU+NT 1148 ms   (spread 21 / 43)
    tokens=8   GPU 1648 ms  ->  GPU+NT 1632 ms   (spread 62 / 20)

So: the mechanism is proven (1.64x on the kernel, parity MATCH at 4.703/5.750/5.050e-06), the type chosen was too small
to show it end to end. The same kernel shape applied to the types with real residue is where this pays:

    ty8  0.099 s  (85 tensors, currently in2_dot_q8_0_f32, f32 activations -- same shape as ty14's block)
    ty12 0.012 s, ty13 0.014 s  (on the lane per token today, so their weights are still streamed nt times)

Next: write the q8 nt kernel (the residue is 8x ty14's) and switch ty12/ty13 to nt form. Each is the same edit as this
one -- unpack once, nt accumulators, reduce nt times.

## Q8_0 nt-aware, and what the pair actually buys

Same kernel shape as Q6_K's, on the type with 8x the residue:

    blk.0.attn_v.weight ty=8 n=5
      per-token   0.156 ms  (31.3 us/token)
      nt-aware    0.115 ms  (23.1 us/token)   1.36x
      worst_rel 1.013e-06, over_tol 0

A trap worth naming: the first version returned instantly with `worst_rel 1.000e+00` because the export checked `wbytes`
against `nb_k * 34` -- but Q8_0 blocks are 32 wide, so a row is `(K/32)*34` bytes, 8x more. The kernel never ran, rc was
-4, and the probe happily compared against an untouched output buffer. The probe now prints the call's return code, and
"instant result + error 1.0" is the signature of a rejected launch rather than a wrong kernel.

Together, ty14 + ty8 nt-aware:

    parity 4.661/5.092/4.706e-06  MATCH
    PHASE_TYPE  ty8 0.099 -> 0.093, ty14 0.036 -> 0.033
    tokens=5  1163 -> 1148/1151 ms  (barely outside the noise)
    tokens=8  1648 -> 1616 ms       (~1.6%, spread 107/33)

So: two kernels, each 1.36-1.64x on its own, and about 1% end to end. Both facts are true and the second is the one that
matters: those types were ~13% of token time combined, so no honest arithmetic gets more than a few percent out of them.
The `PHASE_TYPE` line was available before any of this was written and would have predicted it -- 0.099 + 0.036 against a
~1.15 s token stack. Read the share before writing the kernel.

Where the remaining time actually goes is therefore NOT these types, and the next step is a warm-state profile of what is
left rather than a third nt kernel.

## Warm-state profile: the MoE is now two thirds of the cost, and the thread count is a cliff at 8

Cold numbers lie here because token 1 pays the residency load (`PHASE_GPUQ time` is ~1.63 s for one token and 0.35 s for
eight). Profiling properly means asking the token list for 8 tokens -- and the CLI takes a token LIST, so `8` is token id
8, not eight tokens. That mistake produced two identical "profiles" before it was caught.

    tokens=1   moe=0.118  nt_impl=1.638  quant_wrap=0.010   GPUQ calls=278  time=1.632
    tokens=8   moe=0.888  nt_impl=0.392  quant_wrap=0.073   GPUQ calls=2224 time=0.350

Warm, the **CPU MoE is 0.888 s against nt_impl's 0.392 s** -- 65% of accounted work. Every nt-aware kernel written so far
targets the 29% side, which is why they bought ~1%: they were aimed at the smaller half.

Thread scaling, GPU on, 8 tokens, medians:

    threads   4     6     8     10     16     24
    ms     2137  2107  1634  1775   2126   2015

A cliff, not a plateau: 6 -> 8 is a 29% improvement and 8 -> 10 gives 9% back. Eight is one thread per expert (8 experts
per layer), so below that the experts queue and above it they contend for the same memory bandwidth on a laptop socket.
The default of 8 is already at the peak, so this is a floor to defend, not a knob to turn.

Implication for the next step: the remaining large block is the expert path, and the nt trick does not transfer to it --
each token routes to different experts, so "read the weight once for nt tokens" has no meaning there. What would transfer
is the batched entry (one upload, n experts in one launch), whose arithmetic is already proven standalone by `--multi`
(1.688e-07 at n=1, 1.688e-07/1.207e-06/2.110e-07 at n=3) and whose engine wiring is what produced NaN. That wiring, not
another kernel, is the work.

## Warm-state profile: the MoE is now two thirds of the cost, and the thread count is a cliff at 8

Cold numbers lie here because token 1 pays the residency load (`PHASE_GPUQ time` is ~1.63 s for one token and 0.35 s for
eight). Profiling properly means asking the token list for 8 tokens -- and the CLI takes a token LIST, so `8` is token id
8, not eight tokens. That mistake produced two identical "profiles" before it was caught.

    tokens=1   moe=0.118  nt_impl=1.638  quant_wrap=0.010   GPUQ calls=278  time=1.632
    tokens=8   moe=0.888  nt_impl=0.392  quant_wrap=0.073   GPUQ calls=2224 time=0.350

Warm, the CPU MoE is 0.888 s against nt_impl 0.392 s -- 65% of accounted work. Every nt-aware kernel written so far
targets the 29% side, which is why they bought ~1%: they were aimed at the smaller half.

Thread scaling, GPU on, 8 tokens, medians:

    threads   4     6     8     10     16     24
    ms     2137  2107  1634  1775   2126   2015

A cliff, not a plateau: 6 -> 8 is a 29% improvement and 8 -> 10 gives 9% back. Eight is one thread per expert (8 experts
per layer), so below that the experts queue and above it they contend for the same memory bandwidth on a laptop socket.
The default of 8 is already at the peak, so this is a floor to defend, not a knob to turn.

Implication for the next step: the remaining large block is the expert path, and the nt trick does not transfer to it --
each token routes to different experts, so "read the weight once for nt tokens" has no meaning there. What would transfer
is the batched entry (one upload, n experts in one launch), whose arithmetic is already proven standalone by `--multi`
(1.688e-07 at n=1, 1.688e-07/1.207e-06/2.110e-07 at n=3) and whose engine wiring is what produced NaN. That wiring, not
another kernel, is the work.

## The batched expert entry: a real kernel bug found, the engine NaN narrowed but not closed

The multi entry was "arithmetically proven" by `--multi` (1.688e-07 at n=1, 1.207e-06 and 2.110e-07 at n=3) and still
produced NaN in the engine. The reason the proof did not transfer is now known, and it is a lesson about probes:

    --multi, DISTINCT activations (what the probe always did)   k=0 MATCH, k=1 MATCH, k=2 MATCH
    --multi, SAME activation for all k (the engine pattern)     k=0 MATCH, k=1 BAD 9.0, k=2 BAD 11.1

`wubu_cuda_resident_q2_multi` did `stage_in_bytes(xs[0], n * K * 4)` and trusted the caller to have n CONTIGUOUS rows.
The probe happened to satisfy that; a caller passing one activation repeatedly does not, and every expert after the first
read whatever followed the first in memory. Fixed properly with `stage_rows()`, which copies each row from its own
pointer. The same-activation case now returns `1.688e-07 MATCH` for all eight experts, identical error across k as it
should be when only the weights differ.

That fix is real and stays. It did NOT close the engine NaN:

    engine, IN2_GPU_MOE=1 (kernel fixed)      parity NaN, argmax eng=0        MISMATCH
    engine, + ty_dn == 42 gate                parity NaN                      MISMATCH
    IN2_GPU_MOE_DBG (batch self-check)        nan_gpu=0  nan_cpu=0            <- the entry returns FINITE values

So the batch hands back good numbers and the NaN appears where its results are consumed, or in expert selection. The
ty42 gate was also tested because 7 expert-down tensors are type 40, not 42 -- applying a Q2_0 stride to a ty40 slab is a
real hazard -- and with the gate the speed advantage vanished (1640 vs 1652 ms at 8 tokens), compared with 1518 ms in the
ungated run that produced NaN.

Net for this step: one genuine kernel defect found and fixed under a probe that now covers the production call pattern,
one hypothesis (ty40 stride) tested and eliminated, one misleading self-check discarded (it compared row 0 against every
row), and the entry left off. The open question is precise: which consumer of eo turns finite expert outputs into NaN.

## What the batch's own inputs said, and the probe lesson that cost the most time

Instrumenting the failing call directly (activations and output at the moment the batch returns):

    MOE_OUT nan=4498   first k=0 r=1  got=8 d=2304 DFF=1152 rb_dn=324
      x[0..] 0.152145 0.0940841 -0.38473 | y[0..] 174781 nan nan | w bytes 68 69 6b 68 | id=...
    MOE_OUT nan=18432  first k=0 r=0
      x[0..] -nan -nan -nan | y[0..] nan nan nan

Three facts, in order of usefulness:

1. Activations are FINITE on the first failing call and the output is garbage AT ROW 0. The kernel is therefore reading
   the wrong memory, not mishandling the right one.
2. The first weight bytes are `68 69 6b 68`, which as a Q2_0 f16 scale is ~241 -- not a plausible block-boundary value,
   and consistent with a pointer landing mid-block.
3. From the second call onward the ACTIVATIONS are already NaN, so one wrong `eo` poisons the residual stream and
   everything after it. That is why the damage count saturates at 18432 = 8 x 2304 (every output).

The suspect is therefore the slab offset: this hook builds `sh.file_offset + gguf_raw_size(42, e*d*DFF)` by hand, whereas
the working single-call path passes an ELEMENT offset to `in2_matvec_quant` and lets it do the arithmetic.

### The probe lesson

`--multi` was made to match the engine on activations (same pointer), on slabs (eight distinct), and on ids -- and it
matched at 1.688e-07 to 1.6e-06 every time. The engine still failed. The remaining difference is the one nobody thinks of
as part of the call pattern: **which lane runs**. `OMP_NUM_THREADS=1` looked like proof of a race, because parity was
clean -- but `IN2_REACH` showed lane 3 was never entered at one thread (0 hits) versus 384 at eight. The comparison was
between two different code paths, and a whole theory (device-buffer eviction racing another thread's stream) was built and
two fixes written against it before that was checked.

So: when a probe matches and the engine does not, first prove the ENGINE takes the path under test in the configuration
you are comparing. A counter on the branch is worth more than a theory. `IN2_REACH` already existed and would have said
so in one line.

## Session handoff: where the engine stands and the exact next step

State, verified in this session:

    lane types          8 (single-token), 12, 13, 14, 16, 22, 23, 42   (plus nt-aware 8 and 14)
    1:1 sweep           172 tensors, 0 not 1:1
    engine parity       4.616/4.675/4.550e-06 against the f64 oracle   (IN2_GPU_Q=1)
    speed               1.34x at 3 tokens, 1.81x at 8 tokens, vs CPU
    gates               test_docs 599/0, spellcheck 0 errors, owned-surface PASS, brain build rc=0
    warm profile        moe 0.888 s vs nt_impl 0.392 s at 8 tokens  -> the MoE is the remaining target
    thread scaling      peaks at 8 and collapses either side (2137/2107/1634/1775/2126/2015 ms at 4/6/8/10/16/24)

### The open defect, with everything learned about it

The batched expert entry (`wubu_cuda_resident_q2_multi`, driven from `q2b` in the lane-3 expert block) is still not
usable, and these are the measured facts -- not hypotheses:

    staging bug          stage_in_bytes(xs[0], n*K*4) trusted n contiguous rows. FIXED with stage_rows(); the entry now
                         matches at 1.688e-07 for eight experts sharing one activation AND for eight distinct slabs with
                         distinct ids. That fix is in the tree and is not in question.
    engine, batch on     output has NaN at ROW 0 of expert 0 (174781 then nan) while the activations are finite.
    first weight bytes   68 69 6b 68 -- ASCII "hikh", i.e. not a Q2_0 block at all, so the slab pointer is landing in
                         the wrong region. The working per-call path at the same expert reads 1a 5d 19 81 (a plausible
                         f16 scale of 0.036).
    map_ptr              INTERMITTENT: the same hook, same env, sometimes has ok42 true (batch runs, NaN) and sometimes
                         false (silent CPU fallback). The SLABAB probe printed the impl pointer and never the batch one
                         in its final run.
    omitting the gate    gating on ty_dn == 42 did not help; 7 expert-down tensors are ty40, but those layers simply fell
                         back rather than fixing anything.

So the next step is narrow and cheap: make the batch obtain its slab pointers the way the working path does rather than
by hand. `in2_matvec_quant_impl` computes `sh.file_offset = t->file_offset + gguf_raw_size(42, elem_off)` and then either
maps OR falls back to `wubu_inkling2_read` into a heap slab. The hook builds the same offset but treats a NULL map as
"give up on the batch" -- so when the mapping is unavailable for ANY expert the whole batch is skipped, and when it is
available the pointer is apparently not the one the impl gets. Capture both pointers in one run (IN2_SLABAB) and diff
them; the probe for that is already written and was reverted with this handoff, so re-add it from this description.

### The method lesson that cost the most

`OMP_NUM_THREADS=1` appeared to prove a race (parity clean) and two fixes were written against that theory before
`IN2_REACH` showed lane 3 is never entered at one thread: 0 hits versus 384 at eight. **Before comparing two
configurations, prove the path under test runs in both.** A branch counter costs one line and would have saved the
theory, the fixes, and a revert.

### Eliminated: slab acquisition (the third hypothesis)

The handoff's next step was tried -- the batch now gets each slab the way `in2_matvec_quant_impl` does (map, else
`wubu_inkling2_read` into a per-expert heap buffer) instead of treating a NULL map as "abandon the batch":

    build rc=0, IN2_GPU_MOE=1  ->  parity NaN, argmax eng=0   MISMATCH (unchanged)

So the pointers, the staging and the ids are all eliminated as causes, and the self-check that reported
`worst_rel 1.59e+02` earlier compared row 0 of the slab against row r of the output for varying r (its own bug). Three
hypotheses are now dead:

    staging from xs[0] with an implicit contiguity promise   FIXED (stage_rows), verified, kept
    ty_dn gate (7 expert-down tensors are ty40)              tested, did not change the NaN
    slab acquisition path (map vs heap read)                 tested here, did not change the NaN

What is left, and it is now a small list: the value of `idx[]`/`got` versus the slabs built from them, the `eo`/`act`
buffer geometry (`got` against `TOPK`), or the assumption that the float activations in `act` are what the batch should
receive at all -- the working per-expert path feeds `ak` through `in2_matvec_quant`, which may transform it before the
dot. That last one is the cheapest to test next: dump `act` as the CPU path sees it and as the batch sees it for the same
expert and diff the two.

The entry stays off. Everything else in the engine is unaffected: lane types 8/12/13/14/16/22/23/42, 172 tensors 1:1,
parity 4.616/4.675/4.550e-06, 1.34x at 3 tokens, 1.81x at 8.

### CLOSED: the batch MoE NaN was two GPU callers sharing the residency arena

The decisive experiment was the one never tried: run the batch with the dense lane OFF.

    batch alone, dense lane off   4.793/5.500/5.062e-06  MATCH
    dense lane alone              4.616/4.675/4.550e-06  MATCH
    BOTH, 8 threads               NaN  (before the fix)  ->  4.616/4.675/4.550e-06 MATCH (after)

So neither lane was wrong. The slot arena is process-global while the streams are per-thread: between a call resolving
its slabs and its kernels reaching the card, ANOTHER caller could recycle those slabs and overwrite the weights being
read. One caller at a time is correct; two are not. The lock that `iq2_slot_get` already held protects the table, not the
lifetime of the buffer a caller is using.

Fix: one lane mutex, taken by all twelve `wubu_cuda_resident_*` entries for the whole call. Cost measured at zero --
dense-only is unchanged (873 ms at 3 tokens, 1646 at 8, both inside the previous spread) -- and the per-call expert path
had already shown that eight contending callers buy nothing over one.

What it is worth, honestly: correct, and marginal.

    3 tokens   dense 873  ->  dense + batch MoE 914    (-4.7%, spread 31/104)
    8 tokens   dense 1646 ->  dense + batch MoE 1619   (+1.6%, spread 25/44)
    8 tokens   CPU   3021 ->  dense + batch MoE 1619    1.87x

The 8% that made this path look like the big prize came from the NaN run doing less work, not from the batch being fast.
The entry stays env-gated (IN2_GPU_MOE); the lock ships because it is a real correctness fix independent of the batch --
any two concurrent residents could have corrupted each other, and the dense lane alone only escaped because its tensors
happen to be reused in the same order every token.

## Why the expert path belongs on the CPU, now that the lock makes the comparison fair

Every earlier rejection of GPU experts (per-call -6%, batch neutral, submit/join neutral) was measured while concurrent
callers were corrupting each other's residency slots. With `g_lane_mutex` in place the comparison is finally honest, and
it is unanimous -- 3 tokens, medians:

    dense only                 834 ms
    dense + batch MoE          906 ms    -8.6%  (spread 31)
    dense + per-call Q2X      1001 ms   -20.0%  (spread 63)

The reason is structural and worth stating plainly: the expert loop is ALREADY an `omp parallel for` over 8 experts, so
the CPU has eight cores working on it at once. Moving that work to one GPU means serialising eight matrices behind one
device (and now one mutex), so the card must beat eight cores to break even -- and a Q2_0 down projection at ~96 us/call
across 8 threads does not leave enough on the table for the transfer and launch to be free. The dense lane wins because
there the CPU work is serial per token, so the GPU replaces idle time rather than occupied cores.

That closes the expert thread: the CPU owns it. The GPU lane stays a dense-shape accelerator, which is why it shows 1.34x
at 3 tokens and 1.87x at 8 (where more independent rows per call amortise the launch). The batch entry remains available
under `IN2_GPU_MOE` for the day the model is run on a machine where the CPU side is not already saturating 8 cores, and
it is correct now -- `4.616/4.675/4.550e-06 MATCH` with the dense lane active, which was NaN for this entire session.

Two things this session got wrong and fixed, recorded so they are not repeated: a lock scope that covered one function
instead of the twelve callers that needed it, and a habit of attributing to the kernel what belonged to the memory
lifetime. The counter that settled it was neither: it was running each lane ALONE.

## Attention heads parallelised: correct, and slower -- so reverted

The region profile put the attention core at 71% of the instrumented forward (1.601 s of 2.252 s over 4 tokens), and the
head loop is plain serial code with no `omp` anywhere. Heads are independent -- each writes its own `attn_out` slice and
reads only shared K/V -- so this looked like the biggest remaining lever after the expert thread closed.

Done properly, with per-thread `logits`/`alpha` scratch (one shared pair would have had every thread softmaxing over
another's scores -- the same class of bug as the shared residency arena, one layer up):

    parity   4.616/4.675/4.550e-06  MATCH, bit-identical to the serial version
    3 tokens 834 ms  ->  907 ms     (spread 33)     -8.7%

Correct and slower, so it is out. The cause is structural rather than fixable by tuning this loop: the head loop runs once
per layer visit, 160 visits per token, so an `omp parallel for` here forks a team 160 times per token. The work per head
per visit (n_key x HD, at most 1024 x 72) does not pay for a team fork, and the fork also collides with the outer
parallelism the engine already has.

What would work, in the order worth trying: parallelise over (token, head) TOGETHER so prefill amortises one fork across
many heads and tokens; or keep a persistent team alive across the layer loop instead of forking per visit. Neither is a
one-line change, and both should be measured against the 834 ms baseline at 3 tokens the same way this was.

## The attention core is not bound by the dot's arithmetic

`in2_attn_dot` was a scalar double loop, and at ~5.2 M key dots per token it looked like the obvious explanation for the
attention core being 71% of the instrumented forward. Replacing it with the file's own two-accumulator FMA dot
(`in2_dot_f32_avx2`, reused rather than reimplemented):

    parity   4.338/5.649/5.000e-06  MATCH   (mean|d| 6.03e-07, slightly TIGHTER than the double loop's 1.18e-06)
    3 tokens 855-873 ms  ->  874 ms          unchanged, inside the spread

So the arithmetic in that dot is not what costs the time, and the 71% attribution to "the dot" was an assumption, not a
measurement. Vectorising it changed nothing measurable, so it is reverted: no reason to carry a numeric change that buys
nothing.

Where the attention core's time actually goes is now the open question, and it is inside the region, not in its
floating-point: the per-key work is a KV gather (`in2_kv_k` / `in2_kv_v` per key per head, strided by head), a bias add,
a softmax over the visible window, and an accumulate. The next probe should time those four separately inside one layer
visit rather than inferring from the region total -- the same lesson as the lane: instrument the part, do not reason about
the whole.

Note on the earlier sliding-window detail, which explains why the dot count is smaller than it first looks: the visible
window is 8 full layers x 1024 keys plus 152 sliding layers x EXT(64), so ~17.9 k keys per token rather than 160 x 1024.

## The attention head loop is ~0.25 ms per token, so the region's 1.6 s is somewhere else

Instrumented the three parts the head loop actually has (key loop = gather + dot + bias, softmax, accumulate), gated by
`IN2_ATTN_PARTS` and reported at exit:

    ATTNPARTS logits=0.001s (49%) softmax=0.000s (18%) accum=0.000s (33%) total=0.001s

That total is over FOUR tokens, i.e. ~0.25 ms per token for the entire per-head attention arithmetic. Two conclusions, both
uncomfortable and both worth writing down:

1. The head loop was never the cost. Parallelising it (earlier this session) and vectorising its dot (also earlier) were
   both aimed at ~0.25 ms of work in a ~280 ms token. The +73 ms that the parallel version showed was almost certainly the
   per-thread `calloc` of `attn_nt * attn_L` floats on every layer visit, not fork overhead as I concluded then -- 160
   visits x 8 threads x 1025 floats per token is real allocation traffic.
2. The `REGION 3-attn-core = 1.601 s (71%)` figure does not mean "the attention arithmetic". The region spans everything
   between its two ticks, and the pieces that are plausibly expensive are the per-visit materialisations it contains:
   `in2_tensor_to_f32(ctx, &L->wrel / &L->rel_clip / &L->rel_bias / &L->sink, NULL)` run once per layer visit, i.e. 160
   dequantisations per token of tensors that do not change between tokens.

So the next probe is not another loop: it is timing the candidate calls inside the region one at a time -- starting with
those four materialisations, which are pure repeated work if nothing invalidates them between visits. That is also the
kind of win the dense lane already proved: hoist or cache what is recomputed per visit.

The instrumentation stays in the tree (`IN2_ATTN_PARTS`), because the next session should be able to re-measure rather
than trust this number, and it costs nothing when the env is unset.

## Per-visit tensor materialisations: borrow instead of copy (neutral, but strictly less work)

`in2_tensor_to_f32` has a dequant cache, but its contract is "return a copy the caller owns", so it **malloc+memcpy's on
every hit**. The per-visit sites (`rel_clip`, `rel_bias`, and in the other attention path `wrel`, `sink`) therefore copied
once per layer visit even though nothing had changed. `in2_tensor_borrow` already exists for exactly this and its own
comment quantifies the same mistake on the big matrices: ~448 MB of pure memcpy per decode token.

Converted both paths to borrow. Two things this cost, both instructive:

1. **Borrowing broke the free contract and crashed the engine** -- `free(): invalid size`, rc=134, on the first run.
   `in2_tensor_to_f32` returns memory the caller frees; `in2_tensor_borrow` returns a view of the cache's buffer. The
   `free(rcl); free(P); ...` and `free(Wrel); free(rcl); free(P); free(Wsk); ...` lines had to go with the conversion.
   A crash is a much better outcome than a silent wrong answer, and it was caught because the harness printed the engine
   return code beside the parity result instead of only the parity lines.
2. **It measures neutral.** Parity is bit-identical (`4.616/4.675/4.550e-06`), and three clean runs gave 858/868/900 ms
   against an 855-873 baseline. The copies were not on the critical path -- `rel_clip` and `rel_bias` are small vectors,
   and the `wrel`/`sink` sites live in the path that does not run for sliding layers.

It stays because it is strictly less work for the same result (four fewer mallocs and copies per layer visit), not
because it bought speed. Recorded so it is not re-litigated as a missed win: the number says nothing moved.

## The region profiler was racy, and its numbers sent this session chasing a phantom

`IN2_REGION` kept ONE global timestamp (`g_reg_last`) while the layer function it instruments runs from several threads at
once, so concurrent visitors closed each other's intervals. The tell was arithmetic: the regions summed to 558 ms per
token against a 280 ms per token wall clock -- impossible, and visible for a whole session before anyone checked the
denominator.

Fixed by making the timestamp thread-local and adding its interval atomically, and the header now says the table is
thread-summed so nobody divides it by wall time again:

    before (racy)                       after (thread-local)
      0-entry      0.647 s  28.7%         0-entry      0.634 s  66.3%
      1-attn-prep  0.004 s   0.2%         1-attn-prep  0.004 s   0.4%
      3-attn-core  1.601 s  71.1%         3-attn-core  0.318 s  33.3%
      TOTAL        2.252 s                TOTAL        0.957 s   (239 ms/token vs ~280 wall, coherent)

The consequence is uncomfortable and worth stating: `3-attn-core 71%` was an artefact. Everything this session did to the
attention core -- parallelising the head loop, vectorising its dot, hunting the per-visit materialisations -- was
justified by that number. The arithmetic inside it really is as cheap as the per-part counter said (~0.25 ms/token), and
in the corrected table the region is a third of the time, not most of it. The dominant block is `0-entry`, which is where
the MoE work sits and matches the warm phase profile (`moe=0.888 s` vs `nt_impl=0.392 s` at 8 tokens).

Two rules this adds: **a profiler whose totals exceed the wall clock is broken, not insightful** -- check the denominator
before acting on a share; and **a counter shared by threads must be thread-local or atomic, or every number derived from
it is fiction**. This is the third instrument failure of the session (after the silent hook and the unindexed self-check),
and the only one that invalidated a whole line of work.

## Where the profile stands now, and why the MoE is not worth another kernel

Two profilers exist and both have to be read for what they are:

- `IN2_REGION` (now thread-safe) reports wall spans between ticks. Checked against the denominator it is coherent:
  0.957 s over 4 tokens = 239 ms/token against a ~280 ms/token wall.
- `IN2_PARTS` reports per-part expert time, summed across threads. At 8 threads it gives
  `region=2.952 s, gu=13.732 s, act=1.036 s, dn=6.374 s` and the share line `gu=64.9% act=4.9% dn=30.1%` of 21.1 s of
  expert work -- and 21.1 / 8 threads = 2.6 s, which matches `region` x threads, so the two agree once the summation is
  accounted for.

The shares match the MAC ratio between the two expert projections (2304x2304 gate_up against 1152x2304 down = 2:1) to
within a percent. That is the signature of a uniformly compute-bound part: nothing hides in it, and no rearrangement of
working set, threading or submission will move it -- only FLOPs/s will.

Which is why the MoE is closed, on measurements rather than fatigue:

    CPU, 8 threads, AVX2 dot (dot_row_q2_0 has an _avx2 path; iq2s dot is AVX2)      the shipped path
    GPU per-call                                                                    -20%  (one device vs 8 cores)
    GPU batched                                                                     -8.6%
    4/6/8/10/16/24 threads                                                          8 is the peak, a cliff either side

Every alternative has been measured and lost. The remaining lever for this part is a better formulation of the arithmetic
itself (a wider SIMD width the CPU does not have, or lower precision), not a better way to schedule it.

Note for whoever profiles this engine next: `IN2_PARTS` at `IN2_THREADS=1` reports all zeros, because at one thread the
expert lane is never entered. Run it at 8 and divide by threads, and never divide a thread-summed number by wall time --
that mistake is what produced the phantom `attn-core 71%` this session chased for hours.

## The first run after a cold cache inflates the parts table by 6.5x

The parts table had `q` at 35.3% of one run and 10.5% of the next for the same four tokens -- a 3.5x swing that looks
exactly like a flaky dispatch decision. It is not. Three consecutive processes, same binary, same tokens:

    run 1   q = 1.035 s, 1.043 s      (first process after the weights went cold)
    run 2   q = 0.156 s, 0.163 s
    run 3   q = 0.160 s, 0.168 s

A 6.5x difference that persists ACROSS processes is page cache, not dispatch: the model is 7.9 GB, and the first process
to touch each `q` tensor pays disk latency for it while every later process reads warm pages. Nothing in the code changes
between those runs.

Two consequences:

- **Warm readings put the MoE at ~88% and `q` at ~11-18%**, which agrees with every other measurement this session
  (`gu=64.9% / dn=30.1%`, `moe` the dominant block) and means the earlier `q = 35%` was a cold-cache artefact, not a new
  target. The MoE stays closed.
- **A parts-table A/B is only valid warm.** The GPU-lane on/off comparison (`q` 0.298 vs 0.327, wall 0.782 vs 1.061)
  crossed a cold run: the OFF side was the first process. The trustworthy warm comparison is the bench harness, 855-873 ms
  against 1172-1189 ms -- 1.34x -- and it already discards nothing, it just runs long enough to be warm.

This is the session's fourth instrument trap and the cheapest to avoid: **discard the first process, or warm the file
first, before reading any per-part share**.

## The residency arena is doing its job: 93.8% hits, one upload per slab

The last open question about the GPU lane was whether the residency arena actually earns the word "resident" or quietly
re-uploads every call (which would explain the per-call cost and make a bigger arena or a different packing the obvious
next move). Measured warm, 8 tokens, with the counters that had been cut off by a `head` in an earlier attempt:

    IQSTAT slots=138  uploads=138  hits=2086
    PHASE_GPUQ calls=2224  time=0.348 s

138 uploads + 2086 hits = 2224 calls exactly, so every call is accounted for and the hit rate is **93.8%**: each distinct
slab is transferred once and then reused. There is no thrash and no per-call DMA to remove, and the lane's thread-time is
~156 us/call.

This closes the residency thread and also retires an earlier reasoning error: the "5.81 MB per call at 46 GB/s" figure
described the FIRST touch of a slab, not the steady state, and it was used to argue the lane was DMA-bound. At 94% hits it
is kernel-bound, which is consistent with the measured per-call cost and with why submit/join (a launch-overhead fix)
changed nothing.

Coherent end-to-end numbers for 8 tokens, warm:

    moe 0.903 s (CPU, 8 threads, AVX2)   nt_impl 0.392 s (dense lane)   gpuq 0.348 s (94% hits)
    sum 1.371 s thread-time  ->  ~171 ms/token summed, against ~206 ms/token wall

## Activation quantisation is NOT the divergence (measured 2026-12-01)

The open question above named `wubu_act_quant.c` as the first suspect for the position-1/5 flips. It is not.

    baseline        : 371 151451 149879 220 41876 30911 149884 220 57101 220 41876
    IN2_NO_ACTQ=1   : 371 151451 149879 220 41876 30911 149884 220 57101 220 41876

Byte-identical, and still `149884` where the float64 oracle has `11`. The switch does what it says (it skips
`in2_act_quantise` on the IQ2 rows, wubu_inkling2_fwd.c:1863-1869), so activation quantisation is ruled out as the
cause with a direct A/B rather than an argument. The divergence is somewhere else: weight dequant, attention, routing,
or the loop/residual structure.

Two things this run also settled:

- **The oracle is local and is ours to drive**: `mw00/project-maya` `ref/inkling2.py` at `/home/wubu/opt/project-maya`,
  a float64 teacher-forced forward, wrapped by `tools/parity/inkling2_ref_published.py` for the published
  `inkling2_loop.` metadata. It carries `--dump-dir`, which saves every seam as `.npy` — that is the stage-gate
  material, and it is the reason not to bolt on a foreign implementation: the seam names on both sides are already the
  same vocabulary. It exports seams as **float32** (`inkling2.py:183` casts with `.float()`), so a `rel_L2` around
  1e-7 is the export's rounding, not a defect.
- **Coherence and parity are separate questions, and only one of them is answered.** The greedy loop
  ("Astana Kazakhstan Astana") is expected for a 2-bit quant on a bare-id prompt. What is *not* expected is the engine
  disagreeing with a float64 reference on identical weights: at position 5 the reference's gap is 0.159 and ours is
  0.960, on the same two candidate tokens in the opposite order. Sampling (added this session, `IN2_TEMP`/`IN2_TOP_K`)
  makes the loop go away but cannot make the model right — with margins of 0.16-0.50 nats the distribution is nearly
  flat, so varied text from it is different, not better.

## This box: the exact paths, so no session guesses again

Written after getting three of them wrong in one session (a CPU torch installed next to an existing GPU build, a
`pgrep` that measured a shell instead of the engine, and an awk that invented a 3.9 GB mapping). Every line here is
verified, and the verification command is given.

| thing | path / value | verify with |
| --- | --- | --- |
| **GPU torch (use this for the oracle)** | `/home/wubu/opt/h3d/bin/python` — torch 2.14.1+cu130, `cuda.is_available() == True`, RTX 5050 Laptop | `/home/wubu/opt/h3d/bin/python -c "import torch;print(torch.__version__, torch.cuda.is_available())"` |
| CPU python + numpy (small compares only) | `/usr/bin/python3` — numpy 1.26 from apt `python3-numpy`, **no torch** | `/usr/bin/python3 -c "import numpy;print(numpy.__version__)"` |
| `python3` on PATH | a Hermes-managed venv, `~/.hermes/installs/<id>/environments/<id>/venv/bin/python3` — numpy 2.x, **no torch** (verified: `ModuleNotFoundError`); verify with `which -a python3`, never assume the tools dir | `python3 -c "import sys;print(sys.executable)"` |
| the oracle | `/home/wubu/opt/project-maya/ref/inkling2.py` + wrapper `tools/parity/inkling2_ref_published.py` | `ls /home/wubu/opt/project-maya/ref/inkling2.py` |
| **the oracle command** (needs `gguf-py`, which ships inside the llama.cpp checkout, and that venv has no pip) | `PYTHONPATH=/home/wubu/opt/llama.cpp/gguf-py /home/wubu/opt/h3d/bin/python tools/parity/inkling2_ref_published.py <gguf> --tokens a,b,c --dump-dir DIR` | run it; it prints `top-1:` then `N seams -> DIR` |
| stage comparator | `tools/parity/seam_cmp.py` (cos >= 0.999999 and rel_L2 <= 1e-6; refuses on size mismatch; proven able to fail) | `python3 tools/parity/seam_cmp.py` |
| heap leak finder | `tools/heaptrack-lite.c` -> `gcc -O2 -shared -fPIC -o /tmp/leak.so ... -ldl`, then `LD_PRELOAD=/tmp/leak.so` | the destructor prints live bytes per call site |
| model | `/home/wubu/models/inkling-2-mini/Inkling-2-Mini-UD-IQ2_XXS.gguf` (7.90 GiB, 744 tensors) | `ls -la` |
| llama.cpp | `/home/wubu/opt/llama.cpp` — **libraries only, no CLI**; `llama` is a library target. Not an oracle. | `ls /home/wubu/opt/llama.cpp/build/bin/` |

Rules that come out of the same three mistakes:

1. **Never install a second torch.** `opt/h3d` and `opt/tsr` already carry `2.14.1+cu130`; `~/.local` carries a CPU
   build for python3.14. Adding one for python3.12 shadowed the GPU build and was removed the same session. Check
   `opt/*/lib/python*/site-packages/torch/version.py` before installing anything.
2. **Never measure a process found by pattern.** `pgrep -f 'gen_fast'` matches the shell whose command line contains
   that text; it produced "2.7 MB anon for a 7.9 GB model", which was impossible and was printed anyway. Launch with
   `systemd-run --user --unit=<name> --collect ...` and read `systemctl --user show <name> -p MainPID --value`; confirm
   `/proc/<pid>/cmdline` before trusting a number.
3. **Never parse `smaps` with a one-pass awk that carries an address across records.** Sum by region, or ask
   `/proc/<pid>/status` for totals; the carried-address version fabricated a 3.9 GB mapping out of unrelated regions.
4. **valgrind cannot run this model.** `--tool=massif` on 20 tokens hit the 900 s timeout (rc=143) with 0 tokens
   generated. Use the interposer.

Next, in order: run the oracle on the GPU interpreter above with `--dump-dir`, compare `embd` and `logprobs` against
the engine with `tools/parity/seam_cmp.py`, then add per-layer dumps to the wrapper (instrumentation only — never
arithmetic) and walk outward from the embedding, stopping at the first seam whose `rel_L2` exceeds 1e-6. A tolerance is
not to be touched on the way.

## The logit gate exists now, and it is red (measured 2026-12-01)

`tools/parity/logit_gate.py` compares the engine against the float64 oracle over the whole vocabulary, per position.
It is the gate `tools/oracle_gate.sh` cannot be: that one compares the engine to a golden of the engine. Both
directions were proven before it was trusted — identical input gives `PARITY OK` (rel_L2 4.857e-10), the engine gives
`PARITY FAIL`.

Two things had to be right before the number meant anything, and both were wrong on the first attempt:

- **The alignment is not index-for-index.** The oracle is teacher-forced over 6 fed tokens and returns a row per fed
  position (row i predicts token i+1); the engine is a generator whose first row is the prediction after the whole
  3-token prompt. So engine row i is oracle row i+2. Comparing without the offset produced rel_L2 0.15-0.33 at *every*
  row — a catastrophic-looking result that measured my alignment, not the model.
- **The vocabulary has to be sliced.** The file carries `vocab_size 201024` (padded) and `vocab_size_unpadded 200058`;
  the tokenizer has 200058 tokens and the oracle scores only those, while the engine computes all 201024. Different
  domains, and a different log-softmax normaliser over the difference.

Aligned and sliced:

    engine[0] vs oracle[2]  eng     220  orc     220  cos 0.998195989  rel_L2 6.049e-02  FAIL
    engine[1] vs oracle[3]  eng   41876  orc   41876  cos 0.997089217  rel_L2 1.339e-01  FAIL
    engine[2] vs oracle[4]  eng   30911  orc   30911  cos 0.997242758  rel_L2 8.140e-02  FAIL
    engine[3] vs oracle[5]  eng  149884  orc      11  cos 0.995331664  rel_L2 9.655e-02  FAIL

So: the first three generated tokens agree with the reference on argmax and the fourth does not — which matches the
older table in this document and pins the first wrong token as the fourth, not the fifth. But **none** of the four is
anywhere near a gate of cos 0.999999 / rel_L2 1e-6; the agreement on argmax was hiding a distribution that is 6-13 %
off in L2 at every position. Two engines that pick the same token for different reasons is not parity, which is
exactly the "do not treat same top-1 as parity" warning already in this document, now with a number behind it.

`IN2_DUMP_LOGITS=<file>` is new: the engine had no full-vector logit dump at all, only `IN2_TOPK`'s five values, so no
logit-vector gate was possible. It writes raw float32, `vocab_size` per position.

Next: the oracle dumped **578 seams** (29 MB) — `embd`, `logprobs`, and per visit `q k v r out k_conv v_conv attn_gated
attn_out ffn_out picks`, plus `loop_q_in`/`loop_ffn_in` for the 24 stored layers. Walk outward from `embd` and stop at
the first seam over tolerance. `picks` (MoE routing) is the one to look at first: it is discrete, so it either matches
or it does not, and a mismatch there means structure rather than precision.

## Where the divergence starts: routing is exact through layer 5, then it is not (2026-12-01)

The oracle dumps `blk.<V>.picks` — the MoE routing decision, `[tokens, 8]` experts, and it **sorts** them
(`inkling2.py:267`), so the comparison is over the pick *set*. Routing is discrete: unlike the f32 seams there is no
tolerance to argue about, every row either names the same eight experts or it does not.

`IN2_DUMP_PICKS=<dir>` writes the same thing from the engine. It needed **both** MoE call sites
(`wubu_inkling2_fwd.c:3886` batched/prefill and `:4088` single-token decode) — with only the second, `n_gen=1`
produced *no file at all*, which is how the second site was found rather than assumed.

Exact sorted-set agreement, engine layer N vs oracle visit N:

    layer 0  -> 5/5 rows
    layer 1  -> 5/5
    layer 5  -> 5/5
    layer 6  -> 3/6      (first core-loop layer)
    layer 23 -> 0/5, and 0/5 against every one of the 48 visits

The visit index was checked, not assumed: for N < 6 the oracle's visit N is the engine's stored layer N (5/5 at N = 0,
1 and 5), and layer 23 matches no visit at all — so this is not a naming offset.

That is the localisation this document has been missing since it was written:

- **Through layer 5 inclusive, the engine routes exactly as a float64 reference does**, on all six tokens. Embedding,
  the pre-loop blocks, layer norm, the router and the expert gather are right — an error anywhere in those, in any
  token, would have shown up as a different pick set.
- **Layer 6 — the first pass of the 3-pass core loop — already disagrees on half the tokens.**
- **By layer 23 the routing is unrelated to the reference's.**

So the fault lives in the loop machinery (`loop_k_ctrl_{gain,forget,down}`, the q/ffn control path, the residual
re-injection across passes) or in what the first core pass does to the hidden state, and not in the quantisation, the
embedding, the router or the operator kernels that layers 0-5 already exercise.

Next: compare `blk.5.out` (oracle) with the engine's layer-5 output — a float seam, so the 1e-6 gate applies — to see
whether layer 5's *values* are as exact as its routing. If they are, the first wrong value is inside layer 6 and the
loop control path is the place to look.

## The value seams: exact through layer 5, then prefill is right and decode is not (2026-12-01)

`IN2_DUMP_OUT=<dir>` now writes each block's output (`blk.<N>.out.bin`, float32, one row per token), in the oracle's
vocabulary. It had to be added to **two** functions: only layers 5/11/17/23 go through `in2_layer_full_seq`, the other
twenty go through `in2_layer_sliding`, and the first attempt dumped four files instead of twenty-four, which is how the
split was discovered.

Engine vs oracle, first pass, rows 0-4 (rows 0-2 are the three prompt tokens, rows 3-4 the two decode steps):

    layer 0   1.67e-07 2.17e-07 4.33e-07 1.99e-07 1.91e-07   PASS
    layer 1   1.38e-07 1.81e-07 2.80e-07 1.68e-07 2.04e-07   PASS
    layer 2   1.25e-07 1.67e-07 2.41e-07 1.60e-07 1.61e-07   PASS
    layer 3   1.16e-07 1.61e-07 2.38e-07 1.45e-07 1.36e-07   PASS
    layer 4   8.57e-08 1.46e-07 2.25e-07 1.77e-07 1.26e-07   PASS
    layer 5   1.18e-07 1.38e-07 2.00e-07 1.68e-07 1.32e-07   PASS
    layer 6   1.75e-07 1.39e-07 2.07e-07 7.17e-01 5.13e-01   FAIL
    layer 7   1.81e-07 1.72e-07 2.15e-07 7.79e-01 6.17e-01   FAIL
    layer 8   1.16e-07 2.29e-07 2.21e-07 8.40e-01 7.43e-01   FAIL
    layer 11  1.06e-07 2.51e-07 2.32e-07 8.97e-01 1.20e+00   FAIL
    layer 17  1.15e-07 1.56e-07 1.36e-07 7.42e-01 5.03e-01   FAIL
    layer 23  4.51e+00 2.42e+00 2.31e+00 2.68e+00 3.67e+00   FAIL

This is the sharpest statement yet of where the engine loses it:

- **Six layers, every token, at 1-4e-7** — the embedding, both layer kinds, the router, the experts, and the whole
  decode path are numerically faithful *for the pre-loop stack*. Every one of those is a gate that passes at the
  1e-6 bar, on real weights, against a float64 reference.
- **The core-loop layers are exact for prefill and wrong for decode.** Rows 0-2 (the three prompt tokens, one forward)
  pass at ~2e-7 in layers 6, 7, 8, 11 and 17; rows 3-4 (the same layers, one token at a time) fail at 0.5-1.2. So the
  loop layers compute correctly when all three tokens are presented together and correctly-ish for the first
  single-token steps in layers 0-5, but not for their own single-token steps.
- **Layer 23 fails on every row**, including the prefill rows — it is downstream of the state the core loop already
  damaged, so it is a consequence, not a separate bug.

`IN2_NO_KV=1` does **not** repair it: rows 3-4 still fail in every core layer (0.5-1.2), and it additionally breaks
layers 0 and 5 on those rows (8.9e-1, 7.2e-1), so full recompute is worse, not better. Caveat recorded honestly: the
no-KV path emits a different number of rows per layer, so that comparison's row alignment has not been proven the way
the KV-path one has. What it does rule out is the simple story "the KV cache alone is the bug".

Next: the decode step of a core-layer visit. The candidates, in the order the evidence points, are (a) how the loop's
three passes index the KV position for a single token, (b) the loop control state (`loop_k_ctrl_*`) carried across
calls, and (c) the sliding-window ring when a core layer revisits it in the same step. The oracle's per-visit
`q k v r loop_q_in loop_ffn_in` seams localise which of the three on the very next comparison.

## Reading the reference's loop instead of guessing (2026-12-01)

The engine's own loop implementation is intricate (`RUN_LAYER`, `use_pass_bank`, `src_cur`/`src_next`), so the
authority had to be read, not remembered. `opt/project-maya/ref/inkling2.py:344-362` is the whole loop:

    for L in range(c.core0 if c.n_pass > 1 else c.n_layers):   h, blocks = run(L, h, blocks)
    if c.n_pass > 1:
        pre_h, pre_blocks = h, blocks
        for p in range(c.n_pass):
            bank = last = None
            if p > 0:  bank, last = blocks[len(pre_blocks) + 1:], h;  h, blocks = pre_h, pre_blocks
            for L in range(c.core0, c.core1):
                msgs = None
                if p > 0:
                    i = L - c.core0
                    m_q, m_mlp = self.attn_res(bank, last, loop_res_query[2i:2i+2])
                    m_k, m_v   = self.attn_res(bank, last, loop_kv_res_query[2i:2i+2])
                    msgs = (m_q, m_k, m_v, m_mlp)
                h, blocks = run(L, h, blocks, msgs, last=(p == n_pass - 1))
        for L in range(c.core1, c.n_layers):  h, blocks = run(L, h, blocks)
    h = self.attn_res(blocks, h, output_res_score)[0];  h = self.rms(h, output_norm)
    logits = tanh(h @ output.weight.T / logit_cap) * logit_cap
    logprobs = log_softmax(logits[:, :n_vocab], -1)

Four facts that matter, each now checked rather than assumed:

1. **Pass 0 runs with `msgs = None`**, and every later pass starts by *resetting* `h, blocks` to the pre-loop
   `pre_h, pre_blocks`. The messages are the only thing crossing a pass boundary, and they are built from
   `bank = blocks[len(pre_blocks)+1:]` (the block starts the previous pass added after its first) plus `last` = that
   pass's final stream. The engine's `src_cur`/`src_next` is its version of exactly this, which is why the failure
   being loop-core-only points there first.
2. **`tau = 1 + alpha*log((pos+1)/n_floor)` is applied to `q` and `r`, for full layers only** (`inkling2.py:241`).
   It is position dependent, so a decode step at pos 3 uses a different tau than the prefill. An error in how tau is
   indexed would show up as "prefill right, decode wrong" in exactly the layers it applies to.
3. **The logit softcap is real and the engine already has it**: `tanh(x/30)*30`, `final_logit_softcapping = 30.0`
   from the file, applied at `wubu_inkling2_model.c:605`. Checked before blaming it — it is not the logit-gate gap.
4. **`q` is `l2clip(q.view(T,H,D) * attn_q_clip.weight, qk_clip)`** — per-head clip scale applied *before* the clip,
   and `k` is clipped while `v` is only RMS-normalised. Those asymmetries are the kind that a "looks close" cosine
   hides; the seam gates are per stage for this reason.

### Paths fixed (all of them, not the one I tripped over)

Eight debug dumps wrote to `C:/Users/eman5/AppData/Local/Temp/` — one Windows user's directory. On this box every one
of those `fopen` calls failed **silently**, so a dump appeared to run and produced nothing, and a comparison against
the missing file then looked like "no difference". Replaced with one helper per file:

    const char *in2_dumpdir(void)   /* IN2_DUMPDIR, default /tmp/inkling-dumps, created on first use */
    FILE       *in2_dumpf(const char *name)

and the same for `tools/detok.c` (model path) and `tools/gen_text_gemma4.c` (two dumps). Verified: `grep -c 'C:/Users'`
over `src/` and `tools/` is now 0 apart from the helper's own comment. Build green, `GATE PASS: 15/15`, ids unchanged.

## Root cause of "prefill exact, decode wrong": the block bank is per-call (2026-12-01)

The seam walk at layer 6, pass 1, per token, against the oracle:

    seam         tok0     tok1     tok2     tok3(decode)  tok4(decode)
    q           2.43e-07 2.59e-07 2.87e-07 2.79e-07      2.32e-07   PASS
    k           2.54e-07 2.59e-07 3.03e-07 2.91e-07      2.51e-07   PASS
    v           1.14e-07 1.34e-07 1.56e-07 1.50e-07      1.32e-07   PASS
    attn_gated  9.63e-08 2.37e-07 3.16e-07 3.26e-07      3.03e-07   PASS
    ffn_out     1.34e-07 1.24e-07 2.72e-07 2.27e-07      2.35e-07   PASS
    out (= r + m)   ... 7.17e-01 and 5.13e-01 on tok3, tok4      FAIL

Everything the layer computes is right except its output, so the only term left is the residual `r`. `r` is the one
piece that reads the **block bank**, and the bank is the difference:

    reference  s = rms(stack(blocks + [x]), 1)     # blocks: one row per block, each [T, d] -- the whole sequence
    engine     const size_t ND = (size_t)n_tok * d;
               float *blocks = calloc(16 * ND, ...)     # per CALL, sized by the CURRENT n_tok

On a decode step `n_tok == 1`, so `blocks` is `16 x d` and holds nothing but the token being processed. The reference
attends the current stream over every previous token's block state; the engine attends over a bank that was empty at
the start of the call. That is exactly the signature measured three sections ago: three prefill tokens in one call are
all present, so their rows pass; each single-token step has only itself, so its row fails — and every layer downstream
(layer 23) fails on all rows because it inherits the damage.

It also explains why routing looked like the culprit and was not: on pass 1 `msgs = None`, so q, k, v and the ffn are
computed without touching the bank, which is why all four are exact while `out` is not. The earlier "layer 6 routing
diverges on the decode rows" observation is a *consequence*: the router reads the ffn input, and by then `r` has
already been mixed in.

### What the fix has to be

The bank has to be a persistent, position-indexed cache with the same lifetime as the KV streams, not a buffer owned
by one forward call:

1. allocate it against a max-position capacity once, alongside the KV, and index the block rows by **absolute
   position** (a row per block per position, not `n_tok*d` reinterpreted per call);
2. store on write the same way the KV stores post-clip k / post-rms v, so a decode step appends one row per block and
   a prefill writes `n_tok` rows;
3. keep the loop's per-pass bank semantics distinct from it: the reference's `bank = blocks[len(pre_blocks)+1:]` is
   the *previous pass's* block starts, and those must be snapshotted per pass, not aliased to the position cache;
4. gate it with the same three seams that found this (`blk.N.out` per token, at layer 6 and at layer 23, prefill and
   decode), and require 1e-6 on **all** rows before believing it.

This is the first defect in this session that explains a measured failure end to end rather than just narrowing it.

## CORRECTION (2026-12-01): it is the loop's later passes, not decode — and not the block bank

The section above claims the block bank is per-call and that this explains a "prefill exact, decode wrong" split. **Both
claims are wrong, and both came from my own row ordering.** It is kept in place because the method it describes is what
found the real answer; this section supersedes its conclusion.

`IN2_DUMP_OUT` appends per *call*, and each call runs **all three loop passes**. So a 15-row layer-6 file is ordered

    [p1 t0, p1 t1, p1 t2][p2 t0, p2 t1, p2 t2][p3 t0..t2][p1 t3][p2 t3][p3 t3][p1 t4][p2 t4][p3 t4]

Rows 3 and 4 are therefore **pass 2's first two tokens**, not the decode steps — and I had been calling them "decode
rows" in every comparison above. Compared against the *right* reference visits:

    engine pass 1 (rows 0-2) vs oracle visit 6   : 1.75e-07 1.39e-07 2.07e-07   PASS
    engine pass 2 (rows 3-5) vs oracle visit 18  : 6.46e-01 4.62e-01 6.83e-01   FAIL
    engine pass 3 (rows 6-8) vs oracle visit 30  : 3.69e-01 4.49e-01 6.86e-01   FAIL

Note what this does to the earlier claims:

- **"Prefill is exact and decode is not" is retracted.** There is no decode-specific defect. Every per-visit seam
  (q, k, v, attn_gated, attn_out, ffn_out) was dumped into a *single visit's* file, so those five rows were always
  tokens 0-4 of pass 1 — which is why they all matched while the pass-major `out` file appeared to fail "on decode".
- **"The block bank is per-call" is retracted.** It is per-call, but that is not the defect: `attn_res` stacks along
  the *block* axis and attends per token (`einsum("qc,tnc->tqn")`, `inkling2.py:208-211`), so a single-token call only
  ever needs that token's own block rows, which the call computes. The bank cannot explain anything.

What actually holds, measured:

1. **Pass 1 of a core layer is exact end to end** — 1.4-2.1e-07 against the reference's visit 6, on every token, with
   q, k, v, attn_gated, attn_out and ffn_out each gated separately at ~2e-07. Everything a core layer computes is right.
2. **Passes 2 and 3 are wrong (0.37-0.69).** They differ from pass 1 in exactly one respect: `msgs` is not None.
3. So the defect is the **pass-boundary message path** — `msgs = (m_q, m_k, m_v, m_mlp)` built by
   `attn_res(bank, last, …)` from `bank = blocks[len(pre_blocks)+1:]` and `last` = the previous pass's final stream
   (`inkling2.py:352-359`) — and its engine counterpart, `in2_messages` / `in2_message_gate` with
   `src_cur`/`src_next`/`use_pass_bank`.

Next: the oracle dumps `loop_q_in` and `loop_ffn_in` for passes 2 and 3 (24 seams each, visits 18-41) and none for pass
1 — which is the reference telling us the same thing. Dump the engine's message-mixed input for visit 18 and gate it
against `blk.18.loop_q_in`; that is one seam, already available on both sides, and it decides between the message
tensor itself and the gate that mixes it.

Lesson for the harness, worth more than the bug: **an appended dump has no row identity.** Every dump used in a
comparison needs its (pass, token) recorded — a filename per visit, or a header — or the comparison silently measures
row order. Two of my three wrong conclusions in this document came from exactly that.

## FIXED: the published file has no global loop queries, and the engine asked for them by name (2026-12-01)

The loop passes were not wrong. They were **empty**.

`wubu_inkling2_model.c` decided whether a pass gets messages with

    RUN_LAYER(il, (qres && qkv && n_src_cur > 0) ? msgs : NULL);

where `qres = global_f32(ctx, "loop_res_query.weight")` and `qkv = global_f32(ctx, "loop_kv_res_query.weight")`.
Enumerating the actual GGUF:

    loop_res_query       0 tensors
    loop_kv_res_query    0 tensors
    loop_msg_query      12 tensors   (blk.6 .. blk.17)

The published file carries the queries **per block**, not as two globals. So both lookups returned NULL, the conditional
evaluated false on every pass, and `msgs` was NULL for passes 2 and 3 — they ran exactly as pass 1. The loader's own
comment even recorded the shape of it ("the published file has no global with this name: it carries a per-block
blk.N.loop_msg_query.weight instead") while the forward asked for the missing global by name and got nothing. Nothing
warned: `resolve_global(..., 0)` marked the absence optional, and the forward's fallback was silence.

That is exactly the measurement profile: pass 1 matched the reference at 1.4e-07 on every token, later passes were
0.37-0.69 off, and the reference emits its `loop_q_in`/`loop_ffn_in` seams only for the later passes.

### The fix

1. `wubu_in2_layer_t` gains `loop_msg_query`; the loader resolves `blk.N.loop_msg_query.weight` per layer (optional,
   because only the 12 core blocks have one).
2. When the globals are absent, the forward assembles them from those 12 tensors in the spec's role order —
   rows 0,1 (q, moe) into `loop_res_query`, rows 2,3 (k, v) into `loop_kv_res_query`, indexed `2*li` / `2*li+1`,
   which is the layout `in2_messages` already expects. Same rows, same order as the reference's own published-file
   wrapper. The assembled pair is freed; a borrowed `global_f32` pointer is not.
3. `IN2_MSGQ_TRACE=1` prints `MSGQ assembled from 12/12 per-block loop_msg_query tensors`, so the fallback can never
   again be silent.

### Result, measured against the float64 oracle

    tools/parity/logit_gate.py            before                          after
      engine[0] vs oracle[2]    cos 0.9982 rel_L2 6.049e-02   ->  cos 1.000000000 rel_L2 4.890e-08  PASS
      engine[1] vs oracle[3]    cos 0.9971 rel_L2 1.339e-01   ->  cos 1.000000000 rel_L2 7.671e-08  PASS
      engine[2] vs oracle[4]    cos 0.9972 rel_L2 8.140e-02   ->  cos 1.000000000 rel_L2 4.396e-08  PASS
      engine[3] vs oracle[5]    cos 0.9953 rel_L2 9.655e-02   ->  cos 1.000000000 rel_L2 4.918e-08  PASS
      verdict                   PARITY FAIL   (argmax 149884)  ->  PARITY OK   (argmax 11)

    per-visit seams, layer 6:  pass 1 1.75e-07 / pass 2 1.34e-07 / pass 3 1.33e-07   (were 1.75e-07 / 6.5e-01 / 3.7e-01)

The token stream now reads `... 220 41876 30911 11 220 57101 11 ...` — the `11` is precisely where the engine used to
emit `149884` and where this document has been recording a disagreement with the reference since it was written. Three
consecutive runs are byte-identical.

`tools/oracle_gate.sh`'s golden was **recaptured**: the old line was captured from the buggy engine and encoded 149884.
It is a regression gate, not an oracle, and it now locks in agreement with the float64 reference instead of the defect.

This also settles the two retracted sections above: neither decode nor the block bank was ever involved.

## The "expected greedy loop" was not expected — it was this bug (2026-12-01)

Earlier in this document, and in the header of `tools/oracle_gate.sh`, the repetition loop was written off as what a
2-bit quant does on a bare-id prompt:

    before:  The capital of Kazakhstan is Astana Kazakhstan Astana Kazakhstan Astana Kazakhstan Astana Kazakhstan
    after :  The capital of Kazakhstan is Kazakhstan, Astana, is a city of contrasts. It is a city of gleaming skyscra...

Same file, same prompt, same greedy argmax, same 2-bit weights. The loop was passes 2 and 3 running without messages —
a broken engine producing a plausible-looking failure that had been rationalised as a property of the quantisation and
written into the gate's own comments as expected behaviour.

Sampling with `IN2_TEMP=0.8 IN2_TOP_K=40` now answers "Poland is Warsaw." — a different, coherent answer, which is what
a sampled model of this size does; before the fix it produced the same loop under every seed, because the loop was in
the arithmetic rather than in the sampling.

**The lesson worth keeping:** an explanation that makes a defect sound like a property of the model is the most
expensive kind, because it closes the investigation. "It's the 2-bit quant" survived in this repo for the entire
session and was false. The float64 oracle disagreed at one position the whole time, and that single disagreement was
the thread that unravelled it.

## The recorded parity fixtures were stale, and the loop fix is what exposed it (2026-12-01)

`make test_own_model` step 8 compares teacher-forced logits against fixtures recorded from project-maya's reference.
After the loop-message fix it failed at max|d| 6.66 and 7.15 -- and it *passed* with `IN2_NO_MSGQ=1` (messages suppressed),
at 6.255e-06 and 4.861e-06. That is exactly the shape of "the gate is right and the fix is wrong", so it had to be
settled before anything else.

It is the fixtures. Comparing the recorded set1 fixture against the reference's own output produced today, for the same
three tokens:

    row 0  rel_L2 7.652e-02   argmax fixture 220     reference 220
    row 1  rel_L2 6.234e-02   argmax fixture 152652  reference 149879
    row 2  rel_L2 6.105e-06 -> 6.105e-02   argmax fixture 220     reference 220

The fixture is 6-8e-02 away from the reference -- the same distance, and the same diverging row, as the pre-fix engine.
The fixtures were recorded from a reference without loop messages, so they encode the old behaviour. Re-recording set1
from today's reference turns the gate green (5.437e-06, argmax all match). Set2 needed a fresh reference run on its own
tokens, and the reference's top-1 there is **150644** -- precisely the token the engine had been producing and the stale
fixture called wrong (1377). Both fixtures regenerated:

    PASS: oracle parity set1: 5.437e-06 max|d|, argmax all match
    PASS: oracle parity set2: 4.329e-06 max|d|, argmax all match
    === test_own_model: 12 passed, 0 failed ===

The method that settled it is worth keeping: **do not recapture a golden because it disagrees with your change.** Compare
the recorded golden against a freshly generated reference output first. Here that comparison showed the fixture was
6e-02 from the reference *before* the engine entered the picture, which is what made recapturing legitimate. Without
that step, "regenerate the fixture" is just how a real regression gets laundered into a green gate.
