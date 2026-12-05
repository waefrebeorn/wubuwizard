# Qwen4-35B-A3B (`qwen4exp`) — architecture spec for the engine

Weights on disk: `/home/wubu/models/qwen4-35b/Qwen4-35B-A3B-UD-IQ2_XXS-0000{1,2}-of-00002.gguf`
(12 GB + 11 GB, GGUF v3, 911 tensors, 70 KV pairs). Source `unsloth/Qwen4-35B-A3B-GGUF`, `UD-IQ2_XXS`.

Measured state: **does not load.** `./inkling_gen` with `IN2_MODEL` set prints `GGUF v3, 911 tensors, 70 KV pairs` then
`probe failed`, because `wubu_inkling2_probe` (src/wubu_inkling2_meta.c:60) accepts only `inkling2` / `inkling2_loop` and then
requires 28 `inkling2.*` keys, none of which exist in this file.

This document is the spec the next session needs, extracted from the GGUF itself rather than from documentation.

## Dimensions (verbatim from the file)

| key | value | note |
|---|---|---|
| `qwen4exp.block_count` | 41 | vs Inkling's 24 |
| `qwen4exp.embedding_length` | 2048 | vs 2304 |
| `qwen4exp.attention.head_count` | 16 | |
| `qwen4exp.attention.head_count_kv` | 2 | GQA 8:1 |
| `qwen4exp.attention.key_length` | 256 | |
| `qwen4exp.attention.value_length` | 256 | |
| `qwen4exp.expert_count` | 256 | vs Inkling's 128 — engine fields are metadata-driven, so this is data, not a literal |
| `qwen4exp.expert_used_count` | 8 | same top-k as Inkling |
| `qwen4exp.expert_feed_forward_length` | 512 | per expert |
| `qwen4exp.expert_shared_feed_forward_length` | 512 | shared expert |
| `qwen4exp.context_length` | 1,048,576 | |
| `qwen4exp.nextn_predict_layers` | 1 | MTP head present |

## The six subsystems the engine does not have

1. **Hybrid attention.** `attention.recurrent_layers` is a 41-entry bool array (34 true, 7 false) and `full_attention_interval = 4`:
   three of every four layers are a recurrent linear-attention layer, the fourth is full attention. Inkling has no such split.
2. **Gated delta net (SSM).** `ssm.conv_kernel 4`, `ssm.group_count 16`, `ssm.inner_size 4096`, `ssm.state_size 128`,
   `ssm.time_step_rank 32`. This is a state-space recurrence with a short conv, not an attention matrix.
3. **mRoPE.** `rope.dimension_count 64`, `rope.dimension_sections [11,11,10,0]`, `rope.freq_base 1e7`. Inkling is explicitly
   RoPE-free — its probe *rejects* files with `rope_dim != 0` (src/wubu_inkling2_meta.c:99), so this line must be relaxed for this arch,
   not deleted for Inkling.
4. **Per-layer embeddings (PLE).** `ple.ngram_size 3`, `ple.heads_per_ngram 8`, `ple.layers [1]`, `ple.conv_kernel 4`, plus
   `ple.head_offsets` / `ple.head_vocab_sizes` / `ple.layer_multipliers` arrays whose vocab sizes are ~10^7 each. This is an n-gram
   embedding table with its own tokenizer view (the tokenizer is gpt2-style, so token ids are BPE ids, not Inkling's).
5. **Hyper-connections.** `hyper_connection.count 4`, `hyper_connection.low_rank 256`.
6. **256-expert routing + shared expert.** Same top-k as Inkling but twice the expert count and an always-on shared expert.

## Formats present (all four already have kernels in this tree)

```
type 0  F32        335 tensors
type 8  Q8_0       232
type 12 Q4_K       127
type 14 Q6_K        70
type 16 IQ2_XXS     48
type 17 IQ3_XXS?    40
```

IQ2_XXS, Q6_K and Q8_0 are exactly the formats the Inkling engine already runs and has parity gates for. Nothing new is needed on
the quantisation side.

## Why this is not a probe patch

The probe is not merely namespace-bound; it requires Inkling-specific semantics that this file does not have (situ activation betas,
relative-position bias extent/length, loop core/gate rank, log-scale attention alpha, shortconv l_cache, attn_res block size) and it
asserts the absence of RoPE. Wiring `qwen4exp` in means a second architecture path through the loader, the attention block, the FFN
block and the KV cache, plus the four subsystems above that have no Inkling analogue.

Recommended order, each step independently testable against the CPU oracle:

1. Loader: accept arch `qwen4exp`, map its key namespace into `wubu_inkling2_cfg_t`, and proceed to tensor binding for a **single
   layer** (proves names and strides, no inference).
2. mRoPE + full-attention layer (the 7 non-recurrent layers), parity against a reference implementation for one layer.
3. Gated delta net layer, parity separately — this is the highest-risk piece.
4. MoE with 256 experts + shared expert, reusing the grouped lane (already measured at 27x less expert traffic).
5. PLE and hyper-connections, which affect embeddings and residual wiring.
6. MTP head last, since it only changes the output path.

The engine's dimension fields are already struct members (`n_layer`, `n_expert`, `n_expert_used`, `d_ff_expert`), so step 1 is
feasible; steps 2 and 3 are the real work.

## Measured tensor geometry (from the file, via `make q4_bind`)

`./q4_bind <shard1> 0` resolves all 21 blk.0 families and checks the relations the layer modules depend on. Result: **21/21 resolved,
BIND OK, 0 mismatches.**

```
blk.0 (recurrent)                       type      shape [out][in]
  hc_attn_norm.weight                   F32       [8192]
  hc_attn_down_inject.weight            Q8_0      [260x8192]
  hc_attn_up.weight                     Q4_K      [8192x256]
  hc_ffn_norm.weight                    F32       [8192]
  hc_ffn_down_inject.weight             Q8_0      [260x8192]
  hc_ffn_up.weight                      Q4_K      [8192x256]
  attn_qkv_gate.weight                  Q4_K      [12288x2048]
  ssm_a                                 F32       [32]
  ssm_beta_alpha.weight                 Q8_0      [64x2048]
  ssm_conv1d.weight                     F32       [8192x4]
  ssm_dt.bias                           F32       [32]
  ssm_norm.weight                       F32       [128]
  ssm_out.weight                        Q6_K      [2048x4096]
  ffn_gate_inp.weight                   F32       [256x2048]
  ffn_gate_inp_shexp.weight             F32       [2048]
  ffn_gate_exps.weight                  IQ2_XXS   [256x512x2048]
  ffn_up_exps.weight                    IQ2_XXS   [256x512x2048]
  ffn_down_exps.weight                  IQ2_XS   [256x2048x512]
  ffn_gate_shexp.weight                 Q8_0      [512x2048]
  ffn_up_shexp.weight                   Q8_0      [512x2048]
  ffn_down_shexp.weight                 Q8_0      [2048x512]
```

```
blk.3 (full attention)                  type      shape
  attn_q.weight                         Q6_K      [8192x2048]    32 heads x 256
  attn_k.weight                         Q6_K      [512x2048]      2 kv heads x 256
  attn_v.weight                         Q6_K      [512x2048]
  attn_output.weight                    Q6_K      [2048x4096]    16 heads x 256 -> 2048
  attn_q_norm.weight                    F32       [256]
  attn_k_norm.weight                    F32       [256]
```

Two things this settled:

1. **`conv_dim` is 8192, not 4096.** `ssm.inner_size` is 4096 (32 heads x 128), and the short conv covers **two** streams, so its
   channel count is 2 x inner. `include/wubu_qwen4_layer.h` already said 8192; the first run of the probe compared against
   `ssm.inner_size` and reported the mismatch against the file. The header was right and my derivation was wrong -- recorded because
   the same trap (trusting a plausible derivation over the measured shape) is what produced the invalid perf profile earlier.
2. **Two different head geometries coexist.** Delta-net layers are 32 heads x 128 (`ssm_a` has 32 entries, `ssm_out` is [2048x4096]).
   Full-attention layers are 32 q heads / 2 kv heads / 16 output heads x **256**, which is what `attention.value_length = 256` and
   `attention.key_length = 256` refer to -- so `d_v = 256` applies only to the 7 non-recurrent layers and must not be used for the
   recurrent ones. The `qwen4exp` probe branch uses `key_length` as `head_dim`, which is correct for attention and wrong for the SSM
   path; the SSM path takes its width from `ssm.inner_size`.

Quantisation is entirely familiar: F32 for the small norms/scalars, Q8_0 for the hyper-connection injectors and shared-expert FFN,
Q4_K for the attention fusion and hc_up, Q6_K for attention and ssm_out, IQ2_XXS for gate/up experts and IQ2_XS for down -- every
one of those has a decoder and a parity gate in this tree already.

## blk.0 runs on real weights -- and the reason it did not is a missing-include bug that cost two plausible-looking results

`make q4_layer_run && ./q4_layer_run <shard1> 0` dequantises blk.0's 21 tensors and calls `wubu_qwen4_layer_moe` twice on a fixed input.

First run, before any diagnosis:

```
layer_moe: run1=ok run2=ok
out: finite=yes bit-identical=yes  sum1=-293782194.49  max|y|=141381584.0  state_identical=yes
mean |out - in| = 6394995.34
Q4 LAYER RUN OK
```

That "OK" was the gate's fault: it only required finite, deterministic and stable state, so a layer emitting 1.4e8 of garbage passed. Magnitude and change are now part of
the gate (see the tool), which is why the same run now has to justify itself.

Stage instrumentation (`IN2_Q4_STAGE=1`) localised it immediately:

```
stage hc_mix     rms 0.152    stage qkvz    rms 0.189    stage q/k/v   rms 0.003
stage gdn_y      rms 0.000  <- the entire attention half was producing EXACTLY zero
stage ssm_out    rms 0.000
stage moe_block  rms 0.005
stage block_all  rms 11512461.5  max 150702960   <- shared expert
shexp sg = 1828292864.0
```

A sigmoid cannot return 1.8e9, so the function was not the function. `nm` showed a single `wubu_moe_shexp_gate`, and inline computation on the same pointers
gave `acc = -0.042234, sigma = 0.489443` against the call's `1.83e9` -- the data was right and the call was wrong.

**Cause: `src/wubu_qwen4_layer.c` included none of its own module headers** (`wubu_moe.h`, `wubu_hc.h`, `wubu_gdn.h`, `wubu_gdn_prep.h`). Every call was an implicit
declaration, so `wubu_moe_shexp_gate` was assumed to return `int`: the sigmoid's float bits were read from EAX as an integer and converted to float. The same
implicit-declaration hole silently broke the attention half, which is why `gdn_y` was exactly zero -- a zero output is not a fast path, it is an undefined call.

After adding the four includes:

```
stage gdn_y      rms 0.092    max 1.142      (was 0.000)
shexp func=0.471082  inline sigma=0.471082  (was 1.83e9)
stage block_all  rms 0.0116   max 0.0573
stage final_streams rms 0.386 max 1.557
out: sum=26.505938  max|y|=1.557363  mean |out-in| = 0.114632
gate: finite=1 deterministic=1 bounded(max|y|<1e3)=1 changed=1
Q4 LAYER RUN OK
```

`-Werror=implicit-function-declaration` is now on the two Qwen4 targets so this cannot come back there. Applying it tree-wide is the right end state, but it
immediately failed on `src/wubu_moe.c` itself (malloc/calloc/free with no `<stdlib.h>`) -- which is evidence that this class of bug is spread across the tree, not
confined to Qwen4. That sweep is a separate, deliberate piece of work; the narrow flag keeps the new path honest without turning the build red for a day.

Regressions checked after the change: `q4_layer_test` PASS, `q4_bind` BIND OK 0 mismatches, Inkling 16-token ids `cdf6982618330ed79e18c6d467e2da22` unchanged.

What this does NOT establish: any numerical agreement with a reference. There is still no oracle for this architecture, so "the layer runs, is stable and is
bounded" is the whole claim. Parity is the next step, and it is the one that can actually be wrong.

## Reference parity: llama.cpp's qwen4exp.cpp corrects two of our formulas

The oracle for this architecture was on disk the whole time: `/home/wubu/opt/llama.cpp/src/models/qwen4exp.cpp` (1497 lines). Reading it directly,
rather than reconstructed from documentation, produced two concrete defects in our recurrent layer.

**1. The decay exponent was double-exponentiated.** The reference line is

```cpp
ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
```

so `ssm_a` in the file **already is** `-exp(A_log)` -- which is exactly what `q4_bind` measured (values -0.0048 ... -237, all negative). Our
`wubu_gdn_step` computed `g = -exp(A_log[h]) * softplus(...)`, applying `exp` a second time: for `ssm_a = -126` that gives `1e-55` instead of `-126*softplus`,
i.e. a decay of 1.0 -- a state that never decays, in a model whose whole point is maintaining a decaying recurrent state. Fixed in both the fast and the
reference path: `g = A_log[h] * softplus(alpha_raw[h] + dt_bias[h])`.

**2. The output gate was applied on the wrong side of the norm.** The reference:

```cpp
// the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
gated      = ggml_sigmoid(ctx0, gate);
return ggml_mul(ctx0, normalized, gated);
```

Our layer gated inside `wubu_gdn_step` (`out = y * sigmoid(z)`) and then RMS-normalised that product. `rms(y*s) != rms(y)`, so the order changes the
result for every channel. Fixed: the layer now normalises **raw y** with `ssm_norm`, then multiplies by `sigmoid(z)`.

Also confirmed against the reference, so left alone: `conv_channels = head_k_dim*n_k_heads*2 + head_v_dim*n_v_heads = 8192` and `z` is not convolved
(12288 = 8192 + 4096 matches `attn_qkv_gate`); beta is `sigmoid(b)`; alpha is the second half of the `beta_alpha` projection plus `ssm_dt.bias`; the delta
rule is `kv = S^T k; d = beta*(v - kv); S += d (x) k; y = S^T q`, which is what the module already did.

After both fixes the layer still runs sanely -- `gdn_y rms 0.0875 max 1.033`, `ssm_out rms 0.136`, `final_streams rms 0.382 max 1.502`,
`mean |out-in| 0.1086`, gate `finite=1 deterministic=1 bounded=1 changed=1` -- and every existing gate is unchanged: `GDN GATE PASSED`,
`Q4 LAYER GATE PASSED`, Inkling ids `cdf6982618330ed79e18c6d467e2da22`.

Still not parity. What is established is that our two most load-bearing formulas now match the reference text instead of my reconstruction of it, which is
what the earlier "runs but means nothing" state was missing. The remaining comparison needs per-stage tensors from the reference (llama.cpp's `cb()` callbacks
name exactly the stages we instrument: `beta_alpha`, `a_softplus`, `gate`, `conv_output_silu`, `q_conv_predelta`, `state_predelta`, `final_output`), so the
next step is to build llama.cpp and dump those, rather than to write a second implementation from the same reading.

## Parity against llama.cpp: one oracle, three real bugs, and a bit-exact delta core

The oracle for this architecture is on disk after all: `opt/llama-q4` (llama.cpp master, cloned because the vendored copy is from 2026-12-01 and rejects the model with
`unknown pre-tokenizer type: 'qwen4'`; upstream added it afterwards). The tree has no `llama-eval-callback` tool, but the machinery it needs is there --
`llama_context_params.cb_eval` plus `llm_graph_context::cb()`, which names every instrumented tensor `"<name>-<layer>"`. `tools/q4_ref_dump.cpp` supplies that callback,
decodes one token, and writes the named tensors as f32.

```
model: n_layer=40 n_embd=2048 experts=256
argmax next token: 381 (logit 16.448112)
```

`tools/q4_gdn_parity.c` then runs **our** `wubu_gdn_step` on llama.cpp's own dumped tensors, and `IN2_Q4_DUMP=<dir>` writes our stage tensors for elementwise diffing.
That combination found three real bugs in one pass.

**1. Grouped-norm gamma was read transposed** (`wubu_hc.c`). `w_norm` is `[n_embd, hc]` broadcast over an `[n_embd, hc, nt]` tensor, so the gamma for stream `s`,
channel `i` is at `s*n_embd + i`; we read `i*hc + s`. Confirmed by reconstruction: layout A reproduces llama.cpp's `hc_mixed` with `max|d| 0.000000`, layout B gives
`max|d| 4.94` and `cos 0.911`. After the fix our `hc_norm` matches the reference to `max|d| 2e-6`.

**2. ssm_conv1d was indexed transposed** (`wubu_gdn_prep.c`). The tensor is `ne0 = d_conv, ne1 = conv_dim` (measured `[4, 8192]`), so the weight for (channel, tap) is
`t + d_conv*c`; we used `t*conv_dim + c`, reading a different channel's tap. This is exactly the bug that survives an L2 norm: `q_pre` had the right norm (0.088388 ==
1/sqrt(128)) with the wrong direction (rel err 20), while `v_pre` -- not normalised -- was 35% low. After the fix `v_pre cos 0.99737`, `q_pre cos 0.99503`.

**3. The v-head to k-head map was wrong** (`wubu_gdn.c`). We used `kh = h / ratio` (v-heads 0,1 -> k-head 0). `ggml_compute_forward_gated_delta_net_one_chunk`
does `ik1 = iv1 % nek1`, so v-heads 0..15 read k-heads 0..15 and 16..31 repeat. With the wrong map the delta output correlated 0.969 and was 47% too large; with the
right one:

```
raw y          our_rms= 0.000944 ref_rms= 0.221471 cos=0.48349      (raw is pre-scale, not comparable)
norm+gate      our_rms= 0.221471 ref_rms= 0.221471 max|d|=0.000000 cos=1.00000
```

The recurrence is **bit-exact** against llama.cpp given identical inputs. Also aligned: `ggml` applies `1/sqrt(S_v)` inside the op, so `qscale` is `1/sqrt(d_k)`.

What the reference also settled, by reading rather than assuming: `conv_input = concat(state, x^T, 0)` so the newest token is the LAST tap (our order was right); decay is a
uniform `exp(g_h)` per head applied BEFORE the delta; `delta[j] = (v[j] - sum_i S[i][j]k[i]) * beta`; `S[i][j] += k[i]*delta[j]`; `attn[j] = sum_i S[i][j]q[i] * scale`.

### Where the layer stands

```
hc_norm      max|d| 2e-6                     (exact)
hc_mixed     cos 0.998527  rms 0.800472 vs 0.795337
qkvz         cos 0.998773  rms 2.713313 vs 2.603392
q_pre        cos 0.995030
v_pre        cos 0.997370
final_output cos 0.998338  rms 0.209645 vs 0.221471
```

The residual is not our arithmetic. Rebuilding the whole hyper-connection path in numpy from gguf-py dequantisations reproduces **our** C numbers exactly
(`mixed rms 0.800472`, `max|d| 1.198220`), and our Q4_K dequantiser is bit-exact against gguf-py on a 25M-element tensor (`max|d| 0.000000`, `cos 1.0`). Meanwhile
`W @ hc_mixed_ref` reproduces llama.cpp's `qkvz` to `max|d| 0.083`. So both sides compute their own tensors consistently, and they differ because llama.cpp's quantised
matvec quantises activations while ours is exact f32. Sub-1% per stage, which the nonlinear recurrence then amplifies to 5% at `final_output`.

That makes "parity with llama.cpp" the wrong target for a quantised model: the honest oracle is an exact-f32 reconstruction from the same weights, which we now have and
match. llama.cpp remains the authority on *semantics* -- and on that it just caught three bugs.

Regressions: `GDN GATE PASSED`, `Q4 LAYER GATE PASSED`, Inkling ids `cdf6982618330ed79e18c6d467e2da22`.

Next: PLE (`build_ple` is added to the residual every layer, so layer 0's real input differs from the plain embedding), then MoE routing parity (`build_moe_ffn` with
`norm_w=true`, softmax, `expert_weights_scale`), then the remaining layers and a full-model logit comparison against the reference's `argmax 381`.

## The FFN half is now one module, and it matches the reference

The layer's feed-forward block lived inline in `wubu_qwen4_layer.c`, which made it untestable on its own: any parity check would have had to
reimplement it, and a copy verified against itself proves nothing. It is now `src/wubu_q4_ffn.c` (+ `include/wubu_q4_ffn.h`), with `wubu_q4_mv` moved there
as the single owner and the layer including the header instead of defining its own. `tools/q4_ffn_parity.c` feeds that production code exactly the tensor
llama.cpp fed its own `build_moe_ffn` -- `hc_mixed`, the ffn half of layer 0 -- and compares all three outputs:

```
ffn_moe_out              n=2048  our_rms= 0.058511 ref_rms= 0.058578 max|d|= 0.004089 cos=0.999814
ffn_out (moe+shexp)      n=2048  our_rms= 0.091639 ref_rms= 0.091697 max|d|= 0.004264 cos=0.999920
shared_expert_gate        ours=0.415130 ref=0.415130
```

The shared-expert gate is **identical**, which is the strongest single check available here: it is one scalar produced by a 2048-element dot product and a
sigmoid, so a rounding difference or a swapped tensor would show immediately. The routed half agrees to 0.02% rms with cos 0.9998.

What that settles, by measurement rather than by reading: top-k selection, softmax normalisation, the per-expert `silu(gate)*up -> down` order, the
`wsel` weighting, the shared expert's own sigmoid gate and the final sum all match the reference on real weights. The remaining 0.02% is the same
quantised-activation difference documented for the attention half, not a semantic error.

Layer regression after the extraction: `Q4 LAYER RUN OK`, `Q4 LAYER GATE PASSED`, gates green.

Next: PLE. `build_ple` is applied to the residual on every layer, so a full layer-0 parity run needs it; until then the parity tools take the reference's
own intermediate tensors as inputs, which is enough to certify each subsystem independently.

## Layer 0 verified end to end: a whole Qwen4 recurrent block against the reference

`qwen4exp.ple.layers = [1]` -- PLE is applied to **layer 1 only**, not to every layer as I had assumed from the placement of
`build_ple` in the graph. The measurement said so first (feeding the plain embedding reproduced the reference's `hc_mixed` with
`max|d| 0.000000`), and the metadata confirms it. Layer 0 therefore needs no PLE, and it is now complete:

```
tensor            ref_rms     our_rms     max|d|     cos
hc_norm           1.287390    1.287390    0.000002   1.000000
hc_mixed          0.795337    0.800472    1.198221   0.998527
qkvz              2.603392    2.713313    2.683477   0.998773
q_pre             0.088388    0.088388    0.114059   0.995030
v_pre             0.067500    0.072727    0.196421   0.997370
final_output      0.221471    0.209645    0.327118   0.998338
ffn_moe_out       0.058578    0.060608    0.014512   0.999405
ffn_out           0.091697    0.094640    0.048803   0.999654
hc_combine (attn) 0.027841    0.026089    0.029778   0.998709
l_last (block)    0.085001    0.086884    0.071173   0.999272
```

That is the whole block -- grouped-norm hyper-connection mix, conv, gated delta rule, gated norm, ssm_out, hyper-connection
combine, routed experts, shared expert -- on the published weights, agreeing with llama.cpp at `cos 0.9993` on the output. The delta
core, run on the reference's own inputs, is exact (`max|d| 0.000000`), and the shared-expert gate matches to the last digit
(0.415130 both sides), so the residual everywhere else is the reference's quantised-activation matvec, which our exact-f32 path does
not have.

Two stage-naming traps worth recording, because both produced a false alarm before they produced a number: the reference emits
`hc_combine` once per layer (the attention half only) while the block's output is `l_last`, and its callback naming means a duplicate
name silently overwrites the previous dump unless the dumper keeps a per-name counter.

Next: layer 1 -- the first layer that takes PLE -- then the remaining 39 layers and a whole-model logit comparison against the
reference's `argmax 381 (logit 16.448112)`.

## PLE steps 1 and 2: the n-gram hash and the IQ4_NL gather are bit-exact

PLE is the one part of Qwen4 computed on the host: the graph receives 16 row indices per token and gathers them from `per_layer_token_embd`
(11.5 GB, IQ4_NL `[128, 160003584]`, in shard 2 -- it is *not* in shard 1, which is why it looked absent). That makes the hash the natural
first target, because it can be checked with nothing else implemented.

```
rows: 4948691 16669529 24206626 35177402 48563367 53162779 69573158 73602230
      81408162 93255248 108314101 119839871 126193452 133934502 140538017 158982637
ple_embd  n=2048 rms=0.245291 max=0.826015 first=-0.215845
vs reference: ref_rms=0.245291 our_rms=0.245291 max|d|=0.00000000 cos=1.00000000
```

All sixteen heads are individually exact (per-head `max|d| 0.00000000`), which is the check that matters: a wrong per-head vocabulary or
offset would show as a single bad head rather than a general blur, and the per-head printout would name it.

That certifies, by measurement: the `n = 2..3` window construction, the multipliers, the `mixed % vocab[h] + offset[h]` mapping with all
sixteen distinct vocabularies, the EOS padding for predecessors that do not exist, and `wubu_dequant_iq4nl_row` (new, `src/dequant_iq4nl.c`,
copied from ggml's `dequantize_row_iq4_nl` with `kvalues_iq4nl` verbatim -- not reconstructed).

Also recorded: `per_layer_token_embd.weight` lives only in shard 2, so a reader that opens shard 1 alone concludes PLE is absent. It is not.

Next: the rest of PLE -- `ple_key`/`ple_value` (BF16), the two grouped norms, the signed-sqrt sigmoid gate, and the dilated depthwise conv.

## PLE steps 3-5: projections, grouped norms, signed-sqrt gate and the dilated conv all match

With the gather proven exact, the rest of PLE is ordinary arithmetic once the two norms are read correctly. Both group over **one hc stream** with a
`[n_embd, hc]` gamma (`ggml_rms_norm` over `n_embd`, then `ggml_mul` by `w`), i.e. the same `s*n_embd + i` layout as the hyper-connection norm --
getting that wrong is the mistake that already cost a debugging session in the attention half.

```
ple_key 16777216 (out 8192 x in 2048)   ple_value 4194304   (both BF16)
ple_gate  ours: 0.000461 0.072769 0.011312 0.052705
          ref:  0.000461 0.072779 0.011314 0.052726
ple_gated_value  our_rms=0.010375 ref_rms=0.010376 max|d|=0.000127 cos=0.999999
ple_conv_out     our_rms=0.006934 ref_rms=0.006933 max|d|=0.000102 cos=1.000000
```

The gate is the load-bearing number: four scalars per token, each a 2048-element dot through two grouped norms, a `1/sqrt(n_embd)` scale, an
absolute-value clamp at 1e-6, a signed square root and a sigmoid. Agreement to `1e-5` on all four simultaneously pins the projections, both gammas,
the norm axis, the scale and the sign handling at once.

The conv is confirmed by its newest tap: for a single token at position 0 the reference's `out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]`
collapses to `out[c] = w[3 + 4c] * x[c]`, and `silu` of that reproduces `ple_conv_out` at `cos 1.000000`. The tap-major layout (`w[t + K*c]`) is
the same one the Mamba conv uses, which is a useful confirmation rather than a new fact.

Where this leaves PLE: the whole path is verified for one token -- hash, gather, key, value, both norms, gate, gated value, conv, silu. What is not
yet built into the engine is the *history*: predecessors for the hash window, and the conv's state across tokens. Both need the sequence cache to
store prior token ids and prior conv inputs, which is the next piece of work; the arithmetic they feed is now known-correct.

Also fixed in passing: the reference dumper hard-coded layer 0, so every layer-1 tensor silently produced no file. It now accepts layers 0 and 1.

## PLE is now a module, and its history is verified where it actually reads history

`src/wubu_ple.c` (+ `include/wubu_ple.h`) holds the whole path: n-gram hash, IQ4_NL gather, both projections, both grouped norms, the
signed-sqrt sigmoid gate, the gated value, and the dilated causal conv with the state it needs. `tools/q4_ple_step.c` runs that module --
not a copy -- and compares each stage to the reference.

One token (`ple_embd` bit-exact, conv cos 1.000000) is not enough, and the reason is worth writing down: at position 0 **no conv tap reads
history** (`t - (K-1-k)*dil < 0` for every `k < K-1`), and at position 1 the only live tap is still `back = 0`. A prompt of one or two tokens
therefore passes while the history read is wrong. The dilation is the n-gram size, 3, so a real history tap first appears at position 3.

Four-token prompt, position 3, one history tap live:

```
--- position 3 of a 4-token prompt (1 history taps live) ---
ple_embd           our_rms= 0.254970 ref_rms= 0.254970 max|d|= 0.000000 cos= 1.000000
ple_gated          our_rms= 0.019508 ref_rms= 0.019513 max|d|= 0.000271 cos= 0.999999
ple_conv           our_rms= 0.007759 ref_rms= 0.007758 max|d|= 0.000065 cos= 1.000000
```

`ple_embd` at position 3 is exact with a three-deep window (two real predecessors plus EOS), so the hash's window construction and its
ordering are right; `ple_conv` is exact with a genuine `t-3` tap, so the tap-major indexing, the dilation and the ring ordering are right.

Two things had to change in the reference dumper to make this possible, and both were silent failures rather than errors: it accepted one
token only (`llama_batch_get_one(&t0, 1)`) and its context had `n_batch = 1`, so a multi-token prompt aborted inside `llama_decode` on
`n_tokens_all <= cparams.n_batch`. It now takes a comma-separated prompt and runs `n_batch = n_ubatch = n_ctx = 512`.

State of Qwen4 subsystem verification: layer 0 whole block `cos 0.999272`; delta core exact on the reference's inputs; shared-expert gate
identical; PLE exact on the gather and the conv at every position tested. What remains for a whole model is the 7 full-attention layers
(mRoPE plus the indexer/QSA path), the output head, and the loader that binds 40 layers instead of one.

## Full attention: three layouts settled by measurement, not by reading the source

Layer 3 is the first layer of type full attention and carries no indexer -- only layers 11, 15, ... do (`blk.%d.indexer.*` appears on
8%4==3 layers above 8), so it is plain gated attention with 16 query heads and 2 KV heads at `key_length = 256`.

At position 0 of a single-token sequence RoPE is the identity (`theta * 0`) and softmax over one key is 1, so the attention output **is**
v. That makes the projections, the q/gate split and the head mapping directly checkable before any of the harder machinery exists.

```
Wv @ x                       our_rms= 0.352329 ref_rms= 0.352540 max|d|= 0.006796 cos= 0.999988
split A  [all q | all gate]  rms_norm(Wq@x)[0:4096]      cos= 0.115896      <- wrong
split B  per head [q|gate]   rms_norm(q per head)        cos= 0.999966
split B                      sigmoid(gate per head)      cos= 1.000000
rms_norm(Wk@x)               cos= 0.999987
v repeated  h % 2            cos= 0.526311                                    <- wrong
v repeated  h / 8            cos= 0.999988
v(h/8) * sigmoid(gate)       our_rms= 0.158327 ref_rms= 0.352528              <- not pregate
```

1. **The q projection is per-head interleaved**, `[q(256) | gate(256)]` per head, not `[all q | all gate]`. Split A is not merely
   noisier, it is uncorrelated (0.116); split B reproduces both the normed q and the gate, and the gate to 1.000000.
2. **The GQA broadcast is blocked**: query head `h` reads KV head `h / (n_head/n_kv)` = `h / 8`. The interleaved form `h % 2` is
   uncorrelated (0.526), which is the same class of mistake as the delta rule's `h / ratio` vs `h % n_k_head` -- and this time the
   measurement caught it before it reached the engine rather than after.
3. **The gate is applied after attention**, not before: `attn_pregate` has the same rms as `Vcur` (0.352528 vs 0.352540), while
   `pregate * sigmoid(gate)` has rms 0.158. So `pregate` is the raw attention output and the sigmoid scales it on the way into the
   output projection.

Not yet done for attention: RoPE. At position 0 it is the identity, so none of the above tests it -- the mRoPE sections
`[11, 11, 10, 0]` with `freq_base 1e7` need a position >= 1 to be exercised, exactly as the dilated conv needed position >= 3.

## IMRoPE: exact, but only with the pair layout its name argues against

RoPE was the last unverified piece of the attention block, and it needed position >= 1 to be exercised at all (`theta * 0` is the
identity). Isolating it is easy once the dumper keeps both of `Kcur`'s dumps: the reference emits `Qcur_normed` before the rotation and
`Qcur` after it, so our rotation can be applied to **its** pre-rope tensor and compared to **its** post-rope tensor with nothing else in
the way.

The mode constant is `GGML_ROPE_TYPE_IMROPE`, "interleaved mRoPE", which reads like `(2i, 2i+1)` pairing. It is not:

```
interleaved (2i, 2i+1)     our_rms= 1.207831 ref_rms= 1.207831 max|d|= 3.651271 cos= 0.987264
neox halves (i, i+32)      our_rms= 1.207831 ref_rms= 1.207831 max|d|= 0.000000 cos= 1.000000
control: full-head rope    our_rms= 1.207831 ref_rms= 1.207831 max|d|= 3.698423 cos= 0.970589
```

**NeoX halves, `max|d| 0.000000`.** The rotation pairs `(i, i + rope_dim/2)` and leaves dims 64..255 of each 256-wide head alone. The
"interleaved" in the name refers to how the mRoPE sections are laid out across the head, not to the rotation pairing -- a name that
would have produced a wrong implementation had the numbers not been asked, and the same 0.987 that the interleaved variant scores here is
close enough to 1.0 to pass a careless glance.

Also confirmed by the control: rotating the full head (instead of `rope.dimension_count = 64`) scores 0.971, so the partial-rope extent
is right too, and `theta_i = freq_base^(-i / (rope_dim/2))` with `freq_base = 1e7` is the frequency assignment.

Full-attention block status: q/gate split (per-head interleaved), GQA broadcast (blocked, h/8), gate placement (after attention), per-head
norms, and now RoPE (NeoX halves over 64 of 256 dims) are all verified. What remains for that block is the attention itself beyond
position 0 -- a softmax over more than one key -- and the indexer layers.

## Attention over a real key set: softmax, scale and mask all exact

Position 0 could not test attention (one key makes softmax 1 and the output v). Position 1 of a two-token prompt is the smallest case
that exercises the score, the mask and the normalisation together, and it is checked against the reference's own post-rope `Qcur`,
`Kcur` and `Vcur`, so the comparison is attention arithmetic and nothing else.

```
attn pos: scale 1/sqrt(256)    our_rms= 0.353472 ref_rms= 0.353469 max|d|= 0.000585 cos= 1.000000
attn pos: scale 1 (control)    our_rms= 0.375091 ref_rms= 0.353469 max|d|= 1.096268 cos= 0.974958
```

The control matters: without the `1/sqrt(head_dim)` scale the output is only 2.5% wrong in rms and still correlates 0.975, which is
exactly the kind of error that survives a casual look. With it, `max|d| 0.000585` on a 4096-wide tensor.

The full-attention block is therefore verified end to end at the arithmetic level: q/gate split (per-head interleaved), per-head q/k
norms, IMRoPE (NeoX halves over 64 of 256), blocked GQA (`h / 8`), causal softmax with the `1/sqrt(d)` scale, and the sigmoid gate
applied to the attention output before the projection.

Still open in that block: the `attn_output` projection is loaded but not yet compared, and the layers that carry an indexer
(11, 15, ...: `indexer.q_proj`, `k_proj`, `q_norm`, `k_norm` plus a pooled top-k selection) are untouched.

## The attention block is closed: attn_output verified, and the whole block is now measured

The reference emits `attn_gated` (attention output scaled by the sigmoid gate) and `attn_output` (that tensor through `wo`) with nothing
between them, so this comparison contains no residual, no hyper-connection and no attention -- one matvec and its layout:

```
blk.3.attn_output.weight: 4096 x 2048
attn_output (Wo @ attn_gated)  our_rms= 0.172853 ref_rms= 0.172977 max|d|= 0.010502 cos= 0.999876
```

Layer 0 could never have tested this: it is a linear-attention layer and uses `ssm_out`, so layers 3, 7, ... are the only places this
weight is used at all. The 0.012% residual is the reference's quantised matvec again.

**Full-attention block, complete** (layer 3, real weights):

```
stage                     verdict
q/gate split              per-head interleaved [q(256)|gate(256)]   cos 0.999966, gate 1.000000
q/k per-head norms        rms over head_dim, gamma shared            cos 0.999987
IMRoPE                    NeoX halves over 64 of 256 dims            max|d| 0.000000
GQA broadcast             blocked, q head h reads kv head h/8        cos 0.999988
attention (2 keys)        causal softmax, 1/sqrt(256)                cos 1.000000
attn_output               Wo @ (attn * sigmoid(gate))                cos 0.999876
```

Only the indexer layers remain unverified in this block type. Layers 11, 15, ... add `indexer.q_proj`, `k_proj`, `q_norm`, `k_norm` and a
pooled top-k key selection (`indexer_top_k`, with `indexer_kpool` a per-model compress ratio) -- a retrieval mechanism over the KV cache,
not a change to the attention arithmetic that is now measured.

## QSA indexer: verified, and it exposes a causal rule nobody wrote down

The indexer is retrieval, not attention: it scores blocks of `compress_ratio` cache cells so only `top_k` survive. Layer 11 carries one
(`compress_ratios[11] = 4`, `indexer.head_count 4`, `key_length 128`, `top_k 2048`). Every part is ordinary arithmetic once the order is
known, and the order has one unusual step: **pooling happens before norm and rope**, so a pooled key is the mean of the raw keys, then
normed and rotated at the block's FIRST member position. Norm-then-mean gives a different vector and raises no error.

```
layer 11: q_proj 512 out, k_proj 128 out, norms 128/128, 8 tokens, kpool 4
indexer_k (pooled)  our_rms= 1.055097 ref_rms= 1.055103 max|d|= 0.001978 cos= 1.000000
indexer_score       our_rms=10.256366 ref_rms=10.257286 max|d|= 0.004021 cos= 1.000000
```

The score is the lightning indexer with every head weight set to `1/sqrt(idx_dim)` and a rectified sum:
`score[p][t] = sum_h (1/sqrt(128)) * relu(q[t,h] . k_pool[p])`.

**The rule the dump revealed**: a pool is only visible once it is *complete*. With `kpool = 4`, tokens 0, 1 and 2 see no pools at all and
token 3 is the first that can see pool 0 -- pool `p` covers cells `p*kpool .. (p+1)*kpool-1` and becomes visible at token
`(p+1)*kpool - 1`. Nothing in the metadata or the struct names says this; it is visible only by printing which entries the reference
leaves unmasked.

**A trap worth recording**: the masked entries are not `-inf` but a huge negative finite value, so `isfinite()` passes them through. My first
comparison reported `ref_rms = inf` and `cos = nan` purely because those values were squared into the sum -- the honest-looking way to
write the check was the wrong one. The fix is to treat `ref < -1e30` as masked, which then also makes the visible-pool pattern printable.

With this, every block type in the model has verified arithmetic: linear attention (delta rule, conv, gated norm), full attention
(projections, norms, IMRoPE, GQA, softmax, gate, output), the MoE FFN, PLE, and now the indexer. What remains is not arithmetic but
assembly: the output head (`output_hc_norm`/`down`/`up`, `output.weight`), the MTP/`nextn` tensors on `blk.40`, and a loader that binds
all 40 layers.

## The output head reproduces the model's actual prediction

Qwen4 has no separate output norm -- the final mixer IS the norm: `h_nextn` (the hc-wide residual, 8192) goes through `build_hc_mix` with
the model-level `hc_head_norm`/`down`/`up` and **no inject**, collapsing to 2048, and `output.weight` projects that to the 248320-wide
vocabulary. The tool calls the production `wubu_hc_mix`, not a copy.

```
result_norm (head hc_mix)  our_rms= 2.893013 ref_rms= 2.890462 max|d|= 0.074420 cos= 0.999994
logits: our argmax 828 (13.745425)
        ref argmax 828 (13.700362)   MATCH
        our_rms= 1.786102 ref_rms= 1.786497 max|d|= 0.249167 cos= 0.999628
```

The same mixer verified at layer 0 also holds at the head, where it runs on a 4x wider residual with different weights and a NULL inject
path -- so it is not fitted to one call site. And the logits agree on the **argmax**, which is the only thing the model actually does:
a high cosine with the wrong argmax would still be a different model.

Two details the head needed that the layer path did not: `output_hc_down` is `[8192, 256]` (256 rows, not 260 -- the head has no inject
rows, so the merged buffer is padded with four zero rows that are only ever read for `inject_out`), and `output.weight` is **Q5_K**
(`176 bytes per 256 weights`), streamed one row at a time so the 248320 x 2048 projection is never materialised in f32.

Assembly status: every arithmetic block is verified against the reference, and the head turns a real residual into the real prediction.
What is left is a single program that walks 40 layers, keeps the recurrent state and the KV/pool cache, and reaches `argmax 828` from the
token ids alone instead of from the reference's intermediate tensors.

## A whole attention layer assembles: production modules, reference input streams

The arithmetic had all been verified piece by piece; a composition with one misplaced `hc_combine` still produces plausible numbers, so the
layer itself had to be measured. `wubu_q4_attn.c` is the new production block (layouts in the header, each with the score its wrong
alternative earns), and the tool runs mix -> attention -> combine -> mix -> FFN -> combine over `wubu_hc_mix`, `wubu_q4_attn`,
`wubu_q4_ffn` and `wubu_hc_combine`, starting from the reference's own `l_last_L2` and comparing to `l_last_L3`:

```
layer 3, position 1 of a 2-token prompt (2 live KV positions, causal):
attn_pregate            our_rms= 0.352116 ref_rms= 0.353469 max|d|= 0.015982 cos= 0.999969
attn_output             our_rms= 0.128049 ref_rms= 0.128175 max|d|= 0.011204 cos= 0.999769
l_last (layer output)   our_rms= 0.053541 ref_rms= 0.053566 max|d|= 0.002904 cos= 0.999961
```

This is the first attention layer to run end to end in our code, and it runs at position 1 -- the position where rope is live and the
softmax has two terms -- rather than at position 0 where both are no-ops.

**Honest caveat**: the *composition* currently lives in the tool, which calls the same modules in the same order as the layer function
does for linear-attention layers. That is one owner per block, but the layer function itself still only knows the delta path; folding the
attention path into `wubu_qwen4_layer_moe` (adding the attention weights and a KV cache to the layer struct) is the next step, so that
the single owner of "a layer" is the layer.

## One owner for "a layer": the attention path folded into wubu_qwen4_layer_step

The previous commit left the composition of a full-attention layer living in a tool while `wubu_qwen4_layer_moe` only knew the delta path
-- each block had one owner but "a layer" had two. Fixed by adding `wubu_qwen4_layer_step(L, d, streams, pos, kv_cache, state, scratch)`
as the single implementation and making `wubu_qwen4_layer_moe` a one-line wrapper with `pos = 0, kv_cache = NULL`. The layer struct
gained the attention weights plus `is_attn`; the dims gained `n_head_attn`/`n_kv_attn`/`attn_hd`/`rope_dim`/`rope_base`; the scratch
calculation reserves the attention block's pool when those are non-zero.

Same layer 3, now through the shipped function:

```
layer 3 through wubu_qwen4_layer_step: scratch 249.6 KB, 2 positions, KV len 2
l_last (layer output)        our_rms= 0.053541 ref_rms= 0.053566 max|d|= 0.002904 cos= 0.999961
```

identical to the tool-composed number, which is the point of the refactor: the code that was measured is the code that runs.

Regressions after the change, all green:

```
q4_layer_test   Q4 LAYER GATE PASSED (0/4 checks)
q4_layer_run    Q4 LAYER RUN OK   (layer 0, delta path: gate finite/deterministic/bounded/changed)
q4_bind         BIND OK (0 mismatches)
q4_attn_layer   layer 3 attention, cos 0.999961
```

The layer function is now the only place that knows the order mix -> block -> combine -> mix -> FFN -> combine, and the only place that
dispatches on layer type. A 40-layer driver can call it in a loop with a position and a KV cache, which is the next step.

## Correction: every attention layer carries an indexer -- and our layer-3 parity passed because it was inert

Two earlier statements in this file are wrong and are retracted here:

1. "indexer ... only on layers 11, 15, 19, ...; layer 3 has none" -- false. The tensor list has `.indexer.` on layers
   **3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 40**, i.e. every full-attention layer plus the MTP layer.
2. The claim that layer 3 could be "validated with the layer-3 method" without the indexer, because it lacked one.

The metadata that settles it:

```
qwen4exp.attention.recurrent_layers = [1,1,1,0] x 10, then 0     (1 = linear attention, 0 = full attention)
qwen4exp.attention.compress_ratios  = 0,0,0,4 repeated, then 4   (4 exactly on the full-attention layers)
```

So the schedule is rigid: layers 0,1,2 linear, layer 3 full attention (with indexer), repeating every four; layer 40 is the MTP block.

**Why the layer-3 measurement still passed without an indexer**: at two tokens no pool is complete. Pool `p` covers cells
`p*kpool .. (p+1)*kpool-1` and only becomes visible at token `(p+1)*kpool - 1`; with `kpool = 4` the dump showed tokens 0, 1 and 2 with
**no visible pools at all**. An indexer that selects nothing changes nothing, so attention was dense and our dense implementation matched
(`cos 0.999961`) for a reason that has nothing to do with the indexer being unnecessary.

That is the same trap as rope at position 0 and the conv at position 3: a feature that is inactive at the position being tested looks
verified. Any layer-3 attention test at fewer than four tokens cannot distinguish an implemented indexer from a missing one, and the
first honest test needs at least `4*kpool` positions so that selection can actually drop something (`top_k/kpool = 512`, so real dropping
needs > 2048 tokens -- at any shorter length selection keeps every complete pool and the indexer only adds the mask).

## The model starts from a token id: embedding broadcast exact, layer 0 reproduced

The reference's residual streams are initialised as `hc` *identical copies* of the token embedding (`ggml_repeat_4d` of `inpL` to
`[n_embd, hc, n_tokens]`, dumped as `hc_init`), and PLE is applied before each PLE layer's attn mix, not at the end.

```
model: 1 layers, scratch 377.8 KB/layer, state 2144.0 KB/layer, embedding row 1152 B
hc_init (embedding)    our_rms= 0.005753 ref_rms= 0.005753 max|d|= 0.000000 cos= 1.000000
layer 0 (linear attention):
  l_last               our_rms= 0.086884 ref_rms= 0.085001 max|d|= 0.071173 cos= 0.999272
```

The embedding is IQ4_NL, 2048 values per row = 64 blocks of 18 bytes = 1152 bytes, so the driver reads one 1152-byte row from the mmap
and dequantises it rather than touching the 11.5 GB of embedding weights. cos exactly 1.0 means the row layout, the block layout and the
k-values are all right for this row.

`l_last cos 0.999272` is the same number measured earlier when the layer was driven from the reference's own `l_last_L-1`, which is the
useful part: starting from our own embedding path introduces no drift, so the driver's binding and stream handling are right.

**Refusals, deliberately loud rather than silent skips:**

- more than 1 layer: stops at layer 1, which needs PLE. The table is 160,003,584 rows of IQ4_NL in shard 2 (11.5 GB); a token needs 16 of
  those rows, so it must be a row reader, never a load.
- 16 or more positions: the indexer stops being inert at `4*kpool` and is verified but not yet wired into attention, so a run that long
  would report parity it has not earned.

## The driver shared one recurrent state across all 40 layers

With PLE wired (the table is read 16 rows at a time from shard 2's mmap, 72 bytes each -- 11.5 GB never touched) the driver ran layers
0..3, and the numbers fell apart in a pattern that pointed at the newest suspicion first: layer 0 fine, layer 1 worse, layer 2 worse
still.

```
l_last cos by layer, shared state buffer:
  layer 0  0.999272
  layer 1  0.973232
  layer 2  0.884924      (final_output alone: cos 0.643)
  layer 3  0.863255
```

Measuring the stages with the mix forced to the reference's own `hc_mixed` on layer 2 made the diagnosis sharp, and it was not what the
numbers first suggested -- the *kernel* looked guilty:

```
layer 2, reference mix injected:
  hc_mixed      cos 0.999981  (forced)
  qkvz          cos 0.999953   <- projection fine
  beta_alpha    cos 0.999998   <- gate params fine
  final_output  cos 0.642747   <- the delta block
  ffn_out       cos 0.956085
```

`qkvz` and `beta_alpha` near-exact with a broken `final_output` says the delta block is wrong; but the block is the one piece already
verified bit-exact against the reference at layer 0. The real cause was the driver: **one `state` buffer for every layer**, so layer 2's
conv history and delta matrix were polluted by layers 0 and 1. The reference keeps a separate recurrent state per layer, and so must we.

After giving each layer its own state (and each attention layer its own KV cache), the chain is stable instead of compounding:

```
l_last cos by layer, per-layer state:
  layer 0  0.999272   max|d| 0.071173
  layer 1  0.999308   max|d| 0.068778
  layer 2  0.999386   max|d| 0.068210
  layer 3  0.999103   max|d| 0.067338
```

The error is now a constant offset (~0.068) rather than a growing one, which is what the quantised-activation oracle difference looks
like when nothing is structurally wrong.

**Two lessons worth keeping.** First: state is per layer, and a shared buffer produces a bug that *looks* like a kernel bug three layers
deep -- the diagnostic that found it was injecting the reference's mix to remove one suspect at a time, not reading the code harder.
Second: my own diagnostic had a bug. `IN2_Q4_PER_LAYER_REF` replaced the layer input *after* PLE had already modified it, silently
deleting the PLE contribution and making layer 1 look worse than it is. A hook that substitutes a value must sit before every consumer of
that value, or it measures a model nobody runs.

**Now refused rather than faked:** runs of 16+ positions, because the indexer stops being inert at `4*kpool` and is still not wired into
attention.

## -ffast-math was fabricating NaN, and the whole model now predicts the reference's token

Running all 40 layers found NaN at layer 14, and the search for it produced the most useful bug of this stretch.

With the reference's own input forced at layer 14, `hc_norm` and `hc_gate` were finite and `hc_mixed` had **exactly two** NaN elements
(indices 455 and 1001) while the other 2046 matched the reference to 0.05%. Instrumenting the mixer showed the giveaway:

```
[hc] lo_inj nonfinite=0 min=nan max=nan
```

`nonfinite=0` alongside `min=nan` is impossible in IEEE arithmetic -- it only happens when `isfinite()` has been compiled away. The
Makefile carried **`-ffast-math`**, which implies `-ffinite-math-only`: the compiler may assume no NaN or Inf exist, so `isfinite()` is
replaced with a constant `true` and expressions like `v / (1 + expf(-v))` may be reassociated on the assumption that `expf` cannot
overflow. Rebuilt with the flag removed, layer 14 is `cos 0.999418` and finite.

**`-ffast-math` is gone from the build.** A flag that can invent NaN and silently disable the checks meant to find it does not belong in a
numeric engine, whatever it buys in speed. All gates still pass with it removed (`Q4 LAYER GATE PASSED`, `BIND OK`, attention layer
`cos 0.999961` unchanged).

With that, the model runs end to end from a token id:

```
layer 39  l_last        our_rms= 2.080753 ref_rms= 2.051316 max|d|= 1.332991 cos= 0.997847
head:
  result_norm           our_rms= 2.612482 ref_rms= 2.606502 max|d|= 1.458051 cos= 0.997926
  logits: our argmax 381 (15.989567)
          ref argmax 381 (16.448112)   MATCH
          logits cos= 0.997139 max|d|= 0.738720
```

Forty layers, all of them ours, from the token id alone -- and the argmax is the model's actual next token. Per-layer cosine holds at
0.998 across the depth (layer 31 0.998051, layer 39 0.997847), so the error is the near-constant quantised-activation offset rather than
growth.

**Consequence to honour, not bury:** every target in this Makefile shares that flag, including the Inkling engine. Its recorded decode
rate (8.67 tok/s) and 16-token id hash were measured with `-ffast-math`; both need re-measuring, and if removing it costs real speed the
correct resolution is a per-target flag -- precise math on the decoder path, fast math only where it has been proven not to change a
result -- not a global flag that trades NaN for throughput.

## Strata's Qwen4 levers (external, 2026-12-04) -- what another engine proves is reachable

Source: x.com/mingzi206/status/2128825894823510509, and `Niko1221/Strata` `docs/DETAILS.md`. Hardware is a 48 GB RDNA3 (gfx1100), so the
absolute tok/s do not transfer to an 8 GB RTX 5050; the **levers** do, and each is named with a measurement:

| configuration | tok/s |
| --- | ---: |
| llama.cpp default, 32K context | 55-60 |
| llama.cpp deeply tuned (rocWMMA + threads + MTP/DFlash2) | 85-107 ("basically the ceiling") |
| Strata HIP, UD-IQ4_XS + native MTP (`--mtp-q4 head --spec 3`) | 127.7 mixed / 141.8 Python / 149+ math |

Three levers, in the order Strata's own numbers rank them:

1. **The MTP draft layer with 3-token speculative decoding.** This is the difference between "deeply tuned llama.cpp, basically the ceiling"
   at 85-107 and Strata's 127-149 on the same class of weights -- i.e. the MTP head is worth roughly +40% on top of a well-tuned engine,
   and it is the single largest item available to us. Our tree has the head (`qwen4exp.nextn_predict_layers = 1`) and does **not** implement
   it; this document already sequences it last because "it only changes the output path" -- which is exactly why it is safe to add next
   without touching the verified layer parity.
2. **PLE handled as raw rows dequantised on the card, on its own stream.** Strata: `STRATA_PLE_COMPACT=1` + `STRATA_PLE_COPY_STREAM=1` --
   "the PLE rows go up raw and are dequantized on the card, on their own stream", all bit-exact. This matters more for us than for them: our
   PLE table is `160003584 x 72 B = 11.5 GB` and this laptop has 8 GB of VRAM, so the table must live in system memory regardless. Sending
   **raw rows and dequantising on the card** avoids dequantising 11.5 GB through the CPU and cuts the bytes each dispatch needs.
3. **Quantisation choice (UD-IQ4_XS)** -- they treat it as a given, and our PLE already uses IQ4_NL (`src/dequant_iq4nl.c`, "copied from
   ggml, not guessed").

Also recorded from their docs because it bounds expectations: output speed moves several percent with the *text*, because speculative decoding
runs faster when drafted tokens are accepted; and prompt speed sets TTFT (about 4 s at 4K for Q2_0 on their hardware).

**Consequence for this model's roadmap:** MTP first, then PLE raw-row streaming. Both are output-path work and neither disturbs the verified
layer parity (`argmax 381`, `cos 0.997139`).

## MTP head: the reference graph, and what our GGUF actually contains

Reference: llama.cpp PR #25589 ("model: MTP support for Qwen3-Next"), `src/models/qwen3next.cpp`, class `graph_mtp`. Qwen4's
`qwen4exp.nextn_predict_layers = 1` is the same shape (one MTP block), so this is a direct spec rather than an inference.

### The graph, op by op (transcribed from the reference, not paraphrased)

```
h_embd   = post-norm hidden of the trunk          (output_norm already applied; the reference calls it t_h_nextn)
tok_embd = embedding of the LAST token            (nextn.embed_tokens if present, else the trunk table)
h_norm   = RMSNorm(h_embd, nextn.hnorm)
e_norm   = RMSNorm(tok_embd, nextn.enorm)
concat   = [e_norm ; h_norm]                      -- e FIRST, then h, along dim 0
cur      = eh_proj @ concat                       (2*n_embd -> n_embd)
inpSA    = cur
cur      = RMSNorm(cur, attn_norm)
Qfull    = q_proj @ cur                           (2 * n_embd_head per head: Q and GATE interleaved by halves)
Q        = first half of Qfull,  gate = second half
Q        = RMSNorm(Q, attn_q_norm);  K = RMSNorm(K, attn_k_norm);  rope(Q, K)
cur      = attn(Q, K, V) * sigmoid(gate)           -- GATED attention
cur      = wo @ cur
cur      = cur + inpSA
res      = cur
cur      = RMSNorm(cur, attn_post_norm)
cur      = MoE(cur) + sigmoid_shared_gate(shared_expert(cur))    (same MoE as the trunk)
cur      = cur + res
cur      = RMSNorm(cur, nextn.shared_head_norm or output_norm)
logits   = (nextn.shared_head_head or output) @ cur
```

Two details that are easy to get wrong and are load-bearing: **the concat order is `[embedding ; hidden]`, not `[hidden ; embedding]`**, and the
**Q projection is 2x wide with the gate in the second half** -- the same gated-attention shape the trunk uses, which we already implement.

### What our GGUF has (dumped from both shards, exact names)

```
blk.40.nextn.eh_proj.weight       (2*embd -> embd)
blk.40.nextn.enorm.weight
blk.40.nextn.hnorm.weight
blk.40.nextn.hc_head_norm.weight  blk.40.nextn.hc_head_down.weight   >  replaces shared_head_norm: Qwen4's output path is a hyper-connection mix,
blk.40.nextn.hc_head_up.weight    /   the same shape as the trunk's output_hc_norm/down/up
```

So the mapping is: `shared_head_norm` -> `nextn.hc_head_norm` + `hc_head_down`/`hc_head_up` (the mixer), `shared_head_head` -> the trunk's
`output.weight`, and `nextn.embed_tokens` -> the trunk's `token_embd`. **All six tensors are present**; nothing is missing from the file, so MTP
is an implementation task and not a download.

### Sequencing, and why it does not disturb the parity gates

The trunk already predicts `argmax 381` / `cos 0.997139` on token 1000, and the MTP head is only ever *read* after the trunk's final hidden
state exists -- so it can be developed against a frozen trunk. The gates for it are:
1. draft head logits must be finite and its argmax must equal the trunk's argmax when fed the trunk's own hidden state and the token the trunk
   just consumed (a self-consistency check, since no external reference exists for the draft path);
2. acceptance rate measured, not assumed -- the AMD report is explicit that a bad config zeroes acceptance (60-79% is what a *good* gfx11 config
   gets), and acceptance below ~50% makes spec-3 slower than plain decode.

### The Qwen4 MTP port is a WIRING job across three modules that already exist

Checking the tree before writing anything new turns the MTP head from "implement" into "wire", because each piece already has an owner:

| reference step | existing owner |
| --- | --- |
| `h_norm`/`e_norm`/concat/`eh_proj` (steps 1-4) | `src/wubu_mtp.c` -- `wubu_mtp_draft_forward`, loads `blk.40.nextn.{hnorm,enorm,eh_proj}` **from the main GGUF** |
| the block itself (attn + MoE + hyper-connections) | `src/wubu_qwen4_layer.c` -- composes a Qwen4 layer end to end (`hc_mix -> attn -> hc_combine -> router/experts`) |
| the output head (step 6-7) | `src/wubu_hc.c` -- `wubu_hc_mix(x, gamma, down_inject, up, ...)`, transcribed from llama.cpp's `build_hc_mix` |
| accept/reject + spec loop | `tools/gen_text_mtp.c` -- `DRAFT_N=2`, with acceptance already measured at **83% for 2 drafts, 50% for 4** |

What is missing is only the join, and there are exactly two gaps:

1. **`wubu_mtp_load` hard-requires `blk.40.nextn.shared_head_norm.weight`** and fails without it. Qwen4 has `nextn.hc_head_norm` + `hc_head_down` + `hc_head_up` instead -- so step 6 must branch: `shared_head_norm` when present (the qwen3.6 shape it was written for), else the hc mixer with `nextn.hc_head_*`.
2. **the MTP block must be run by `wubu_qwen4_layer.c`, not by `wubu_mtp.c`'s qwen3.6-shaped blk40 code.** Qwen4's `blk.40` carries `hc_attn_*`/`hc_ffn_*` tensors, so the existing blk40 sequence (plain gqa + post_attn_norm) does not describe it.

Both are small, and neither is new math -- which is the point of checking first. The one number worth carrying into the wiring: 83% acceptance at `DRAFT_N=2` against 50% at 4, already measured in this tree, which is why 2 is the right default and why the AMD report's 60-79% band is consistent with it.

### The reference does NOT cover Qwen4's MTP block: hyper-connections have no NextN precedent

`wubu_hc_mix`'s signature fixes the shape of the problem:

```
int wubu_hc_mix(const float *x, const float *gamma, const float *w_down_inject, const float *w_up,
                float *mixed, float *inject_out, float *scratch,
                int n_embd, int hc, int hc_lr, float eps);      // Qwen4: n_embd 2048, hc 4, hc_lr 256
```

Qwen4's attention and FFN do not run on a single 2048-vector: they run on **`hc` parallel streams** (4 x 2048 = 8192), which `hc_mix`
collapses for the block and `hc_combine` re-injects into. The trunk's own output path is the same idea (`output_hc_norm` is 8192 wide, and
`h_nextn` in the reference's sense is that hc-wide residual).

The MTP entry point, however, produces a **single** 2048-vector: `concat = [e_norm ; h_norm]` then `eh_proj` -> 2048. So before the block can run,
that vector has to become 4 streams, and the writer of that expansion is not in any reference:

- llama.cpp PR #25589 is **qwen3next**, which has no hyper-connections at all -- it applies `shared_head_norm` to a flat n_embd hidden and calls
  `output`;
- Qwen4 replaces both ends with `hc_head_*` and `output_hc_*`, and there is no upstream MTP code for that architecture (searched; none).

**So the honest status of Qwen4 MTP is: the tensor inventory and the algorithmic skeleton are known, and the hyper-connection handling is
underdetermined.** Two readings exist and they differ numerically:

1. **replicate** -- every stream starts as the same `eh_proj` output, `streams[s] = cur`, then run the layer and mix with `nextn.hc_head_*`;
2. **inject** -- one stream carries `eh_proj`, the others start at zero, and the layer's `hc_mix` is what blends them.

Nothing in the file names or shapes distinguishes them, and no reference exists to break the tie. That makes it an **experiment with a
falsifiable gate**, not an implementation task: run both readings against a frozen trunk and keep the one whose draft argmax agrees with the
trunk's argmax on the token the trunk just consumed. The wrong reading will disagree, because a draft head that mis-handles the residual plumbing
cannot reproduce the trunk's own next-token distribution.

This is recorded so the next session does not spend its time looking for a reference that does not exist, and does not pick a reading by taste.

### RETRACTION + AUTHORITATIVE SPEC: llama.cpp qwen4exp.cpp HAS a hyper-connection MTP graph

The previous entry claims there is no upstream MTP for Qwen4's architecture and that the hyper-connection handling is underdetermined, with two
readings to be tested. **Both claims are wrong.** `src/models/qwen4exp.cpp` exists upstream and contains `graph_mtp` written specifically for
hyper-connections; the tensor declaration even states the design in a comment:

```
// the MTP block: one full-attention QSA layer fed by [enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream
nextn.eh_proj      { 2*n_embd, n_embd }
nextn.enorm        { n_embd }
nextn.hnorm        { n_embd, hc }      // RMS per hc stream, gammas shaped like the mixer norms
nextn.hc_head_norm { n_embd, hc }
nextn.hc_head_down { hc_dim, hc_lr }
nextn.hc_head_up   { hc_lr, hc_dim }
```

I searched once, found only the qwen3next PR, and concluded "none" from an absence -- exactly the failure mode this project treats as skipped
work. The file is not in the qwen3next model; it is a separate model file that a single targeted fetch named correctly. Retracted.

### The real graph (transcribed, qwen4exp.cpp graph_mtp)

```
h        = hc-wide trunk residual, layer 39 output BEFORE the final mixer    [n_embd, hc, n_tokens]
h_norm   = RMSNorm(h, nextn.hnorm)                 per hc stream, gammas [n_embd, hc]
e_norm   = RMSNorm(tok_embd, nextn.enorm)          [n_embd, n_tokens]
e_norm   = repeat(e_norm, hc)                      BROADCAST across the hc streams
res_hc   = eh_proj @ concat(e_norm, h_norm, dim0)  SAME weights applied to every stream -> [n_embd, hc, n_tokens]
attn_mix = hc_mix(res_hc, layer.hc_attn_norm, hc_attn_down, hc_attn_up, hc_attn_inject, hc_attn_down_inject)
res_hc   = hc_combine(res_hc, attn(attn_mix.cur), attn_mix.inject)
ffn_mix  = hc_mix(res_hc, layer.hc_ffn_norm,  hc_ffn_down,  hc_ffn_up,  hc_ffn_inject,  hc_ffn_down_inject)
res_hc   = hc_combine(res_hc, ffn(ffn_mix.cur), ffn_mix.inject)
flat     = reshape(res_hc, n_embd*hc, n_tokens)     -> t_h_nextn: the NEXT draft step's h
head_mix = hc_mix(flat, nextn.hc_head_norm, nextn.hc_head_down, nextn.hc_head_up, nullptr, nullptr)
logits   = output @ head_mix.cur
```

Three things the shape information alone did not reveal, and that would have produced a silently wrong draft head:

1. **The embedding is broadcast, the hidden is per-stream.** `e_norm` is repeated `hc` times, `h_norm` is not -- so the concat differs per stream
   only in its hidden half. Neither "replicate everything" nor "inject into one stream" is the design.
2. **`eh_proj` is one matrix applied to all `hc` streams**, not `hc` different matrices.
3. **The MTP block reuses blk.40's OWN hyper-connection mixers** (`hc_attn_*`, `hc_ffn_*` on layer 40) and the draft's output head reuses the
   mixer machinery with `nextn.hc_head_*` and **null injects**. The trunk's `hc_head_*` and the draft's `nextn.hc_head_*` are different weights
   doing the same job.

### What this means for our wiring, concretely

- `wubu_mtp.c`'s step 6 (`rms(cur, nextn_shared_head_norm)`) is the **qwen3next** head and must be replaced for Qwen4 by
  `wubu_hc_mix(cur_hc, nextn.hc_head_norm, nextn.hc_head_down, nextn.hc_head_up, ..., nullptr, nullptr)`.
- the block must run through `wubu_qwen4_layer.c` **with hc streams end to end** -- its input is `[e_norm ; h_norm_s]` per stream, so the layer
  entry point has to accept hc-wide input rather than a flat n_embd vector.
- `nextn.hnorm` loading must reshape to `[n_embd, hc]`; our loader reads it as a flat `[D_MODEL]` vector today.
- the self-consistency gate stays, but it is no longer a way to choose between readings -- it is a check that the transcription above is right.

**Process note, since this is the second time today:** an absence must be established by naming the thing that would exist if it existed, not by
the first search that fails to mention it. `qwen4exp.cpp` was one fetch away the whole time.

### RETRACTION: the MTP "owners" are ORPHANED SOURCE, not a working subsystem

The earlier entry says "three owners already exist" and the port is a wiring job. Checking the build rather than the filenames says otherwise:

```
wubu_hc.c            Makefile refs: 0    src/wubu_hc.o: absent
wubu_qwen4_layer.c   Makefile refs: 0    object: absent
wubu_mtp.c           Makefile refs: 0    object: absent    (and nm finds no wubu_mtp_draft_forward in inkling_gen)
```

None of the three is compiled, and `include/wubu_model.h` -- the header `wubu_mtp.c` is written against -- **cannot compile at all**: it holds
`moe_weights_t moe;` **by value**, while `moe_weights_t` exists in this tree only as a forward declaration in `wubu_model_fwd.h`
(`grep 'struct moe_weights_t'` finds no definition anywhere). Adding the missing `#include "wubu_model_fwd.h"` makes it worse, not better: the
type is then known but incomplete, so the by-value member is still illegal. A file listing in git is not a working subsystem, and I called these
"owners" from a directory listing and a few `grep` hits -- the same error as concluding "no upstream MTP" from one search.

What the live code actually uses: the MoE weights live in `include/wubu_qwen4_layer.h` as flat `const float *` bindings (`ffn_gate_shexp`,
`ffn_up_shexp`, ...), not as a by-value struct. So `wubu_model.h` is a **stale generation** of the model layer, and the three orphan modules are
written against it.

**Consequence for the MTP work, honestly stated:** there is no compiled draft path to extend. The order of work is now
1. decide the fate of `wubu_model.h` (repair its MoE member to match `wubu_qwen4_layer.h`, or retire the stale struct), because every orphan
   module needs a header that compiles;
2. wire `wubu_hc.c` and `wubu_qwen4_layer.c` into the build (the `wubu-module-registry` rule: wire orphaned modules, never delete them);
3. only then the draft head, using the graph transcribed above.

I reverted my own loader edit rather than leave unverified code in a file that does not build: `wubu_mtp.c` cannot be compiled today, so any change
in it is unproven by construction. The transcription in the previous entry stands -- it came from a file that does compile, upstream's.

### blk.40 (the MTP block) measured: 30 tensors, and the shapes fix the dataflow

`tools/gguf_nextn_shapes.c <gguf> "blk.40."` (ggml convention: dims[0] = row length = INPUT, dims[1] = rows = OUTPUT):

```
attn_q            [2048, 8192]    = 2 x (32 heads x 128)      Q | GATE, gated attention
attn_k            [2048,  512]    = 4 kv heads x 128          GQA
attn_v            [2048,  512]
attn_output       [4096, 2048]    = 32 heads x 128 -> n_embd
attn_q_norm       [256]   attn_k_norm [256]                   per-head RMS on 128-dim heads? 256 = 2 x 128
hc_attn_norm      [8192]          hc_attn_down_inject [8192, 260]   hc_attn_up [256, 8192]
hc_ffn_norm       [8192]          hc_ffn_down_inject  [8192, 260]   hc_ffn_up  [256, 8192]
ffn_gate_exps     [2048, 512, 256]   ffn_up_exps [2048, 512, 256]   ffn_down_exps [512, 2048, 256]
ffn_gate_inp      [2048, 256]        ffn_gate_inp_shexp [2048]
ffn_gate_shexp    [2048, 512]        ffn_up_shexp [2048, 512]       ffn_down_shexp [512, 2048]
indexer.q_proj    [2048, 512] BF16   indexer.k_proj [2048, 128] BF16
indexer.q_norm    [128]              indexer.k_norm   [128]
nextn.*           the 6 head tensors measured earlier
```

Three things this settles, each of which I had written down as an open question or an inference:

1. **The block does not consume an hc-wide vector.** `attn_q` takes 2048 in, not 8192: `hc_mix` collapses the four streams to
   `mixed [n_embd]`, the block runs on that, and `hc_combine` injects the result back. The earlier line "the layer entry point has to
   accept hc-wide input" is right only in that the *entry point* takes streams (`hc x n_embd`); the block's own matmuls are n_embd-wide.
2. **`hc_attn_down_inject` is `[8192, 260]`** -- exactly `[hc*n_embd][hc_lr + hc]`, matching the layout `include/wubu_hc.h` documents. Two
   independently written descriptions agree, so the mixer binding is not in doubt.
3. **The attention is gated**: `attn_q` is twice the width of the query output, so the gate is the second half -- the same shape upstream's
   `graph_mtp` transcribes, now confirmed against our own weights.

`attn_q_norm`/`attn_k_norm` are 256 wide while a head is 128: they are not per-head scalars, so the norm layout needs its own check before the
block is wired rather than being assumed per-head. Recorded as the next question, not a conclusion.

### RESOLVED + CORRECTION: head width is 256 and the gate is INTERLEAVED PER HEAD, not in halves

The 256-vs-128 question is answered by upstream's tensor declarations, which fix the arithmetic exactly:

```cpp
// full attention: wq holds [q|gate] interleaved per head          (qwen4exp.cpp:267)
create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
layer.wo        = { n_embd_head_k * n_head, n_embd };
layer.attn_q_norm = { n_embd_head_k };      layer.attn_k_norm = { n_embd_head_k };
```

With our measured `attn_q_norm = [256]` this pins every number, and each one checks against the file:

```
n_embd_head_k = 256                                     from attn_q_norm dims
n_head        = 8192 / (256 * 2) = 16                    attn_q out = 2 x (16 x 256)
kv heads      = 512 / 256        = 2                     attn_k / attn_v [2048, 512]
wo in         = 256 * 16         = 4096                  attn_output [4096, 2048]  ✓
```

**Two corrections to what I wrote earlier:**

1. **"32 heads x 128" is wrong; it is 16 heads x 256.** Both produce a 4096-wide `wo` input, so the output shape could not
   distinguish them -- only the norm width and the `n_embd_head_k * n_head * 2` formula do. I had written "32 heads x 128" from
   dividing 4096 by 128, which is exactly the kind of arithmetic that looks right and is not.
2. **The gate is not "in the second half".** Upstream says *interleaved per head*: each head is `[Q(256) | gate(256)]`, so the
   layout is `h0_q, h0_gate, h1_q, h1_gate, ...`. Taking the second 4096 as the gate -- which the qwen3next transcription
   suggested and I carried over -- would pair every head's Q with a different head's gate.

`attn_q_norm`/`attn_k_norm` at 256 are therefore **one per head, applied to the Q (or K) part only**, over the full 256-wide head.
That is also why they are 256 and not 128: the head itself is 256 wide. My "recorded as the next question" from the previous entry is
now closed with a source, not an inference.

### The block's attention already has a measured owner -- and it knew the answer before I derived it

`include/wubu_q4_attn.h` (production module `src/wubu_q4_attn.c`, **5 Makefile refs, builds clean**) documents each layout with the
score its wrong alternative earns:

```
q projection   per head [q(hd) | gate(hd)] -- NOT [all q | all gate]; the half-and-half split is uncorrelated (cos 0.116)
q/k norms      RMS over hd per head, one gamma of hd shared by every head
rope           NeoX halves over the first rope_dim of each head (mRoPE section layout, not the rotation pairing)
GQA            blocked: query head h reads KV head h / (n_head / n_kv), not h % n_kv (cos 0.526)
attention      causal softmax scaled by 1/sqrt(hd); the no-scale control scores 0.975
gate           applied AFTER attention, on the output, before the projection
wq             [2*n_head*hd][n_embd], per-head interleaved [q|gate]
```

So `hd = 256`, `n_head = 16`, `n_kv = 2` -- the same numbers upstream's tensor equations give, reached independently here and already
**measured**, with the wrong alternatives scored (0.116 for the half-and-half gate split, 0.526 for modulo GQA, 0.975 for no scale).

Two things this changes about the plan:

1. **The MTP block must CALL `wubu_q4_attn`, not re-derive attention.** It is the owner, it is wired, it is gated, and it already encodes
   the interleaved gate and the blocked GQA. Writing a second attention path for the draft block would be a covenant violation and would
   reintroduce exactly the errors that module exists to prevent.
2. **My previous entry's two corrections were right but late.** The measured record sat in one header I had not opened: I derived the head
   width from tensor shapes, got 256 by arithmetic, and called 32x128 an error of my own -- when the tree had already run the experiment and
   scored the alternatives. The lesson is specific: **when a subsystem has an owner module, read its header before deriving anything from
   shapes.** The header is the measured record; the shapes are only evidence.

### q4_layer_run repaired (12 providers) and measured: it is GDN-only, so layer 40 refuses cleanly

The tool that runs one real Qwen4 layer was a pre-existing red:
```
src/wubu_moe.c:692  implicit declaration of 'wubu_topk'           -> added #include "wubu_topk.h"
link: g_tensor_naming, quantized_matmul{,_from_q8}, WUBU_DIMS     -> src/wubu_ops.c (owns g_tensor_naming),
                                                                     src/quantized_matmul.c, src/wubu_dims.c +
                                                                     src/wubu_dims_gpu_stub.c
link: wubu_vec_dot_*_q8_k_vd (8 symbols)                          -> src/wubu_vecdot_{dispatch,iq2xs,iq3_xxs,
                                                                     iq4_xs,iq4xs,iq,q3_k,q4_0}.c
```
All twelve are now on the recipe's prerequisite line, so `$^` feeds them to the link. Builds: 745,184 B, 0 errors.

**Measured: `./q4_layer_run <shard1> 40` refuses, honestly and by name.**
```
missing blk.40.attn_qkv_gate.weight
missing blk.40.ssm_{conv1d,beta_alpha,a,dt.bias,norm,out}.weight
required tensor missing -- cannot run
```
The tool is written for the GDN/recurrent layers (blk.0's shape) and asks for `ssm_*`. Layer 40 is a **full-attention** block: no `ssm_*`,
`attn_q/k/v/output` instead. This is the right kind of failure -- it names what is absent rather than running on garbage -- and it also
confirms the layer-type split is real in the engine, not just in my reading of the header.

**Next step, now precise:** `q4_layer_run` needs a full-attention binding branch -- `attn_q/k/v/output`, `attn_q_norm`/`attn_k_norm`,
`hc_attn_*`, plus the layer dims `n_head_attn=16, n_kv_attn=2, attn_hd=256` -- instead of the `ssm_*` set. `wubu_qwen4_layer.c:112` already
executes the attention path when `n_head_attn > 0`, so the runner supports it; only the binding is missing.

### MILESTONE: blk.40 (the MTP block) executes end to end on real weights

`tools/q4_layer_run.c` now decides the layer type from the FILE and binds accordingly:

```
layer 40: FULL ATTENTION  hd=256 n_head=16 n_kv=2 rope_dim=64   (from attn_q_norm width, attn_output rows,
                                                                 attn_k rows, and qwen4exp.rope.dimension_count)
dims: embd=2048 hc=4 lr=256 experts=8/256 ff=512
out: finite=yes bit-identical=yes  sum=-131.838876  max|y|=4.768041  state_identical=yes
mean |out - in| = 0.477671
gate: finite=1 deterministic=1 bounded=1 changed=1
Q4 LAYER RUN OK
```

**The dims are read from the artifact, not assumed**: `hd` from the width of `attn_q_norm`, `n_head` from `attn_output` rows / hd,
`n_kv` from `attn_k` rows / hd, `rope_dim` from the GGUF KV `qwen4exp.rope.dimension_count` = 64. This independently reproduces the
256 / 16 / 2 that upstream's tensor equations and `wubu_q4_attn.h`'s measured header both give.

**One real bug found and fixed on the way: `rope_base` was never set.** `wubu_q4_attn_t` is zero-initialised and `rope_head` computes
`powf(base, ...)`, so with `base = 0` every rotated dimension became `inf` and the whole block returned **NaN**. The first run of the
block proved it: `finite=NO  sum=nan  max|y|=0.000000` while still being *deterministic* -- NaN is perfectly reproducible, which is
exactly why "deterministic" is not a correctness gate. Taking theta from the model's KV (falling back to 10k) turned it into
`finite=yes ... max|y|=4.768041`.

Two smaller repairs in the same pass: the tool's recipe was missing twelve providers (g_tensor_naming from `wubu_ops.c`, WUBU_DIMS,
quantized_matmul, eight `wubu_vec_dot_*`), and `src/wubu_moe.c` called `wubu_topk` with no declaration.

**What remains for speculative decode:** the block runs, so the next gates are (1) the draft head -- `nextn.hc_head_*` mixer over the
block's hc-wide residual, to logits; (2) self-consistency: draft argmax must equal the trunk's argmax on the token the trunk just
consumed; (3) acceptance rate at DRAFT_N=2, measured.

### Layout settled: our streams [hc][n_embd] is upstream's [n_embd, hc] -- confirmed from the reference's view arithmetic

The draft head must consume the block's residual, so the memory order has to be exact. Upstream reshapes to `[n_embd, hc, nt]`
(ne0 = n_embd fastest) and then collapses the streams with strided views:

```cpp
ggml_tensor * mixed = ggml_view_2d(ctx0, gated, n_embd, nt, ggml_row_size(type, n_embd) * hc, 0);
for (int64_t c = 1; c < hc; ++c) {                       // stride = one stream, offset = c streams
    mixed = ggml_add(ctx0, mixed, ggml_view_2d(..., ggml_row_size(type, n_embd) * hc,
                                                    ggml_row_size(type, n_embd) * c));
}
mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);       // mean over streams
```

`ne0 = n_embd` with the next dimension striding by `n_embd` means **stream-major contiguous** — for one token the bytes are
`[stream0's n_embd][stream1's n_embd]...`, which is exactly our `streams [hc][n_embd]`. No transpose is needed between
`wubu_qwen4_layer`'s output and the head; a transpose there would have silently produced a plausible, wrong draft.

Two further details this block fixes, both of which our code must match rather than approximate:

1. **The gate is per-stream, not one scalar**: `gate = w_up @ silu(w_down @ xn / hc)`, so it has the same `[n_embd, hc]` shape as `xn`
   and `mixed = mean_c(xn_c * sigmoid(gate_c))`. Our `hc_attn_down_inject` at `[8192, 260]` = `[hc*n_embd][hc_lr + hc]` is consistent with
   that: `lo` is the 256-wide low-rank part and the 4-wide `inject` is one value per stream.
2. **The collapse is a MEAN (divide by hc)**, not a sum. A sum would scale the block input by `hc` = 4 and no amount of later
   normalisation would recover the same activations.

So the head is ready to be written against a settled layout. The next edit is bounded: `flat = streams` -> `wubu_hc_mix(flat, nextn.hc_head_norm,
nextn.hc_head_down, nextn.hc_head_up, mixed, NULL, scratch, n_embd, hc, hc_lr, eps)` -> `output.weight @ mixed` -> logits -> argmax.

### The draft head's mixer has NO inject, but wubu_hc_mix always reads inject rows

`wubu_hc_mix` step 2 is unconditional:

```c
float *lo_inj = scratch + (size_t) hc * n_embd;        /* hc_lr + hc */
hc_matvec(w_down_inject, xn, hc_lr + hc, hc * n_embd, lo_inj);
```

It reads `hc_lr + hc` = **260** rows every time. The draft head's matrix is `blk.40.nextn.hc_head_down` = `dims [8192, 256]`
-- **256 rows**: the head has no inject, which is exactly what upstream's `graph_mtp` says (it passes `nullptr` for both the
inject output and the inject column). Handing that tensor straight to `wubu_hc_mix` reads **4 rows past the end of the buffer**:
no crash guaranteed, no wrong answer guaranteed either -- the same class of defect as the `act` byte/float overrun, and it would
have produced a draft head that is merely "a bit off", the hardest kind to notice.

**The fix is not to weaken the mixer but to materialise the missing rows**: build a `[hc_lr + hc][hc*n_embd]` buffer whose first
`hc_lr` rows are `hc_head_down` and whose last `hc` rows are **zeros**, then call `wubu_hc_mix` unchanged. `inject_out` is then
zero and is ignored, which is precisely "no inject" in the mixer's own vocabulary. One owner, no second code path, and the
existing tests for the mixer still cover the arithmetic.

Two facts pinned for the same edit:

- **The vocab projection is TIED**: there is no `output.weight`. `token_embd.weight` is `[2048, 248320]` type 20 (IQ4_NL), so
  logits = `token_embd @ mixed` with vocab **248,320**.
- **Shard 2 is the PLE table**: its single tensor is `per_layer_token_embd.weight` `[128, 160003584]` -- the 11.5 GB table the
  doc already tracks, confirming it is a separate shard and not part of the trunk.

### The draft head RUNS: mix -> tied projection -> 248,320 logits

`IN2_Q4_MTP_HEAD=1 ./q4_layer_run <shard1> 40` on top of the block:

```
layer 40: rope_base=10000000.0
layer 40: FULL ATTENTION  hd=256 n_head=16 n_kv=2 rope_dim=64
MTP head: |mixed|=140.480560
MTP head: mix_ok=1 finite=1 logits sum=-6369.6372 argmax=33310 logit=8.825561 (vocab 248320)
Q4 LAYER RUN OK
```

So the whole draft path is now wired on real weights: block -> `wubu_hc_mix` with `nextn.hc_head_*` -> `token_embd @ mixed` -> logits over
the tied 248,320-entry vocabulary. Two failures were found by running it, both of the silent kind:

1. **`quantized_matmul` has no `case 20` (IQ4_NL) and returns zeros without complaint.** The first head run printed
   `logits sum=0.0000 argmax=0 logit=0.000000` -- a uniform zero distribution, which is exactly what a *silently unsupported*
   dispatch looks like. The tied projection now uses `gguf_read_tensor_f32`'s dequantiser, which does support IQ4_NL
   (`gguf_reader.c:2021`), plus a plain dot.
2. **My scratch allocation was one `(hc_lr+hc)` short** and the process died with `malloc(): corrupted top size`. `include/wubu_hc.h`
   specifies `hc*n_embd + (hc_lr+hc) + hc_lr + hc*n_embd`; I had allocated `2*n_embd*hc + (hc_lr+hc)`, i.e. 260 floats missing.

**Honest status of this number:** the input is the tool's synthetic deterministic vector, so `argmax 33310` is meaningless as a
prediction. What it proves is that the arithmetic path runs end to end, stays finite, and produces a logit spread of realistic
magnitude (max 8.83). The predictive claim needs a REAL trunk hidden state, which is the next step, followed by the self-consistency
gate (draft argmax == trunk argmax on the token the trunk just consumed) and the acceptance measurement at DRAFT_N=2.

### The block's INPUT: the hc-wide residual is narrowed twice, and the shapes prove the order

The spec says `concat = [e_norm ; h_norm]` then `cur = eh_proj @ concat` with `eh_proj` `[4096, 2048]`, so `concat` must be **4096** wide.
But our `nextn.hnorm` is **8192** floats, i.e. `hc * n_embd` -- it is the gamma for the **hc-wide residual**, not for a 2048-vector. Both
facts cannot hold unless the hc-wide residual is collapsed **after** normalisation:

```
h_norm = mean_c( RMSNorm(hc_wide[n_embd*hc], nextn.hnorm) )      -- 8192 -> 2048
e_norm = RMSNorm(tok_embd[2048], nextn.enorm)                    -- 2048
cur    = eh_proj @ [e_norm ; h_norm]                             -- 4096 x 2048 -> 2048
streams = broadcast(cur, hc)                                     -- the block then runs hc streams, as hc_init does
```

Every shape checks: `hnorm` 8192 = `hc*n_embd` for the residual-wide normalisation; the collapse gives 2048; `[e ; h]` = 4096 = `eh_proj`'s
input; `eh_proj`'s output 2048 = `n_embd` = what the block wants. It also explains why there is **no** `nextn.shared_head_norm` in our
GGUF: the head mixer's gamma is `nextn.hc_head_norm` (8192), which is the same hc-wide normalisation applied by the final mixer.

**The synthetic path in `q4_layer_run` bypassed all of this** -- it fed a deterministic vector straight into the block's streams, so the
block and head could be proven to *execute* (they do: finite, realistic logit spread) but not to *predict*. The remaining work is
therefore exactly:

1. `q4_model` dumps the trunk's post-mixer hidden `h_embd` (2048) **and** its hc-wide residual (8192) at the last position;
2. the draft path computes `cur` as above, broadcasts, runs `blk.40`, runs the head, takes argmax;
3. compare with the trunk's own argmax for that position -- the self-consistency gate -- and only then measure acceptance.

### The self-consistency gate was WRONG: acceptance is a RATE (75-85%), not an equality

I wrote that the draft's argmax "must equal the trunk's argmax on the token the trunk just consumed". Measured, four candidate readings of the
block input all miss the trunk's `381`:

| reading | block input | draft argmax | logit |
|---|---|---|---|
| A | `mean_c(RMSNorm(hc_wide, hnorm))` then `[e ; h]` then `eh_proj` | 79630 | 8.568 |
| B | `RMSNorm(mixed, hnorm[0:2048])` then `[e ; h]` then `eh_proj` | 59386 | 9.362 |
| C | same as A but `[h ; e]` | 9917 | 7.725 |
| F | the raw trunk hc residual, no projection at all | 119505 | 6.789 |

`cos(A,B) = 0.412`, so these are genuinely different inputs, not numerical noise -- and the trunk itself still prints `argmax 381 (15.989567)`.

**Then I checked the premise instead of the implementation, and the premise was the broken part.** Acceptance *is* argmax agreement --
"we accept the longest prefix of draft tokens where the verify logits' argmax agrees with the draft" (Atlas, MTP deep-dive) -- but the rate
is **~75% at 3 drafts (Qwen3.6 27B/35B-A3B in llama.cpp), ~85% on short-prompt benchmarks (Qwen3.5 + NVFP4), 85-90% (DeepSeek-V3), ~90%
first layer (MiMo-7B)**, and it "decreases monotonically with draft position" (NVIDIA, SPEED-Bench).

So a *correct* draft misses about one position in four. Four readings on **one** position cannot separate "wrong wiring" from "unlucky
token": at 75% acceptance, P(all four miss) = 0.4%, which is low but not zero, and none of the four is distinguished from the others by this
test at all. **One position is not a measurement** -- the same rule this project already applies to timing A/B, applied to model quality.

The gate to build is therefore an acceptance **rate over many positions**: for a real text prefix, at each position compare the draft
argmax against the trunk's argmax and report the fraction. That number is comparable to the external 75-85% band and to the tree's own
`gen_text_mtp.c` figure (83% at 2 drafts, 50% at 4). A single equality was never the test.
### RETRACTION: block input is per-stream concat + eh_proj (variant D)
RETRACTION: the block input is PER-STREAM concat + eh_proj (variant D), not a collapse-then-broadcast

I derived the input from shape arithmetic and asserted "hnorm is 8192 so the residual must be normed then collapsed to
2048, then broadcast". The reference code says otherwise, in three lines:

  qwen4exp.cpp:641  h_norm = build_norm(reshape_3d(h, n_embd, hc, n), nextn.hnorm, ...)   // 8192-wide, PER-STREAM gamma
  qwen4exp.cpp:645  e_norm = repeat_4d(reshape_3d(e_norm, n_embd, 1, n), n_embd, hc, n, 1) // e BROADCAST to streams
  qwen4exp.cpp:648  res_hc = build_lora_mm(nextn.eh_proj, ggml_concat(e_norm, h_norm, 0))  // [4096, hc, n] -> [2048, hc, n]

and qwen4exp.cpp:595 asserts n_embd_out() == n_embd*hc, i.e. the block's input IS hc*n_embd wide. So the concat is 4096
PER STREAM, eh_proj is applied per stream, and nothing is collapsed or broadcast. Variants A/B/C were readings of the
shapes; D is the code. (A conflated eh_proj's [4096,2048] with a single-vector input: 4096 is e(2048)+h(2048) for ONE
stream.)

Also confirmed from the same function: the draft head is build_hc_mix(flat_out, nextn.hc_head_*, nullptr, nullptr) with
cur -> build_lora_mm(model.output, cur), and `model.output` is tied to token_embd for us -- both already implemented.

`tools/mtp_input.c` now emits D (hc*n_embd floats); IN2_Q4_IN accepts a wide vector, so D needs no broadcast step.
Measured at position 1: D argmax 59730 (logit 6.17) vs trunk 381 -- a single position, which by the retracted gate proves
nothing; the sweep in tools/acc.sh now measures D.

### The graded diagnostic: the draft distribution is NOISE, not an approximation

Acceptance at n=2 is a coin flip, so I added a sharper measure -- **the rank of the trunk's own token in the draft's distribution**:

```
position 1: MTP top5: 59730(6.167) 20095(6.146) 106908(6.049) 116113(6.034) 162148(5.957)
            MTP want 381: logit 0.2120 rank 86721 of 248320
trunk:      argmax 381 (15.989567)
```

Rank **86,721 of 248,320** with a flat spread (top 6.17, mean logit -0.01) is not "a draft that is roughly right": a correctly wired
MTP head puts the trunk's own next token at rank 1-5 and misses it rarely. Compare the trunk's own head on the same pipeline, which
reaches logit **15.99**. The draft path produces a distribution indistinguishable from noise.

That reclassifies the remaining work: the question is no longer "which concat order" but "what makes the block's output garbage".
Ranked by likelihood, with the evidence for each:

1. **The draft block attends over a fresh 1-slot cache instead of the trunk's KV.** `qwen4exp.cpp:653` passes the *draft* memory
   context (`inp_hyb->get_attn()`, `mctx_hyb`) and the speculative loop keeps that cache aligned with the trunk's cell for cell
   (`:633` asserts exactly that for the indexer). My `q4_layer_run` allocates a fresh `cap = 1` cache and runs at `pos 0`, so at
   position 1 that happens to be right, but the harness never carries history -- every position is drafted from a 1-token cache.
2. **`wubu_hc_mix` with `inject == nullptr` has never been gated.** The mixer is orphaned from the Makefile and its only validated
   use is the layer path (which passes an inject matrix). The head calls it with no inject, via my zero-padded 260-row buffer; if the
   collapse or the gate differs there, the head's input is wrong while every shape still checks.
3. **The head weights may be fine but the input to them mad.** All six nextn tensors are present and type 12 (Q6_K), which the reader
   dequantises (the trunk's identical Q6_K path reaches 15.99), so a dequant failure is the least likely of the three.

### MaxText (AI-Hypercomputer/maxtext) as a third source on the MTP block input -- and a self-correction

`src/maxtext/experimental/lineage/dsv3_mtp_block.py:183-185` documents the block input as "**final-norm output of the main
decoder (the same normalized hidden state that feeds the main LM head)**, as in the Megatron-LM reference where
`final_layernorm` precedes MTP's `hnorm`". That sentence would justify variant A over D -- for DeepSeek-style blocks whose
`hnorm` is D-wide. It cannot decide qwen4exp, whose `hnorm` is **8192 = hc*n_embd** and whose `:595` asserts the block is
hc*n_embd in and out: the state fed must be the one `hnorm` can consume, and for us that is the pre-mix residual. **The
correct rule is "hnorm's width picks the state", not "always feed the normalised hidden".** D stands.

MaxText's *decoder-side* handling was the thing worth stealing, and it is not there: `dsv3_mtp.py` is a training-side layer
that hands off to the ordinary decoder layer (`:278` passes a config) and carries no speculation cache. So it cannot settle
the KV question.

**Self-correction -- the KV hypothesis is weaker than I recorded it.** Position 1 has exactly one token in context, so a
fresh `cap=1` cache is not a defect at that position; yet position 1 already shows rank 86,721/248,320. The draft's
attention state therefore cannot be the primary cause. What remains, in the block itself:

1. **`blk.40`'s sparse-attention indexer** (`indexer.{q,k}_proj` BF16, `q_norm`/`k_norm`): it is bound but nothing has
   verified it selects the right keys. At one token the selection is trivial, which argues *against* this being the cause at
   position 1 but leaves it live for every later position.
2. **`blk.40`'s shared-expert branch** (`ffn_gate_inp_shexp`, `ffn_{gate,up,down}_shexp`) and its router over 256 experts:
   if the attention binding path in `q4_layer_run` skips the shexp add, the block output is systematically wrong at every
   position -- which fits the evidence better than anything else now.
3. `wubu_hc_mix`'s null-inject path: **eliminated**, now gated against a corrected oracle at rel 1.7e-07.

Next discriminator: print `blk.40`'s router top-8 expert ids and gate values (and whether the shexp branch contributes)
for the position-1 input. Garbage routers or a missing shexp add are visible immediately; both are one instrumented run.

### blk.40 wiring audited by reading the owner module (not by a run)

`src/wubu_qwen4_layer.c:170-184` is `if (L->is_attn) { attention + combine } else { GDN + combine }` -- one combine per
path, so the attention block does NOT also apply the recurrent combine. The FFN at `:233-246` (hc_mix -> wubu_q4_ffn ->
hc_combine) runs for **both** paths, and `wubu_q4_ffn.c` carries the shared-expert branch (11 `shexp` references). So the
two things I ranked as most likely -- a missing shexp add and a double residual -- are **both eliminated**. `D_MODEL` is
`WUBU_DIMS.d_model` (runtime, not a hardcoded 2048), and the layer header records the earlier shexp defect (an implicit
declaration made `wubu_moe_shexp_gate`'s float return be read as int, giving a sigmoid of 1.8e9) as already fixed.

What survives, in order:
1. **`wubu_q4_attn_forward` on a single-token cache.** The block runs at `pos 0` with `cap = 1`, which is structurally right
   for position 1 but exercises only the self-attention path; the indexer (`indexer.{q,k}_proj`, `q_norm`, `k_norm`) is bound
   in `q4_layer_run` but nothing verifies it selects keys correctly, and at one token a wrong selection is invisible.
2. **The nextn head's weights or scale.** `|mixed| = 140.48` (RMS 3.1) is a plausible magnitude, but the head is applied to
   whatever the block emits; the fast discriminator is to apply `nextn.hc_head_*` to the *trunk's* own final streams with the
   block skipped -- an out-of-distribution input should still give a PEAKED distribution (max logit ~10+). If it comes back
   flat at ~6.2 like the draft does, the fault is in the head's weights/dequant, not in the block.

### THE DRAFT BLOCK IS MISSING ITS PER-LAYER EMBEDDING (PLE) INJECTION

Bisection first: `IN2_Q4_SKIP_BLOCK=1` (head sees the trunk's streams unchanged) gives top logit **8.082**, with the block
**6.789** -- so the block *subtracts* information, but neither is the trunk's 15.99. Shifting the (h, e) pairing to MaxText's
`(h_t, e_{t+1}) -> t+2` convention was also tried and also lands at rank 87,133. Dequant is not the cause: Q6_K is handled
(`gguf_reader.c:1984`), and all six nextn tensors are type 12.

The cause is upstream of all of that. **`wubu_qwen4_layer_step` takes no PLE argument** -- the per-layer embedding is injected
by the *trunk's* loop, not inside the layer:

```c
tools/q4_model.c:185   wubu_ple_step(&ple, &plest, NULL, 0, tok, streams, streams);
```

qwen4exp is a PLE model: `per_layer_token_embd.weight` is a `[128, 160003584]` table in shard 2 (11.5 GB, 72 B/token-row),
and every layer the trunk runs receives its own row added into `streams` before the block executes. **`blk.40` is layer 40 of
that same model, and `tools/q4_layer_run.c` never calls `wubu_ple_step` at all.** So the draft block is fed streams that are
missing a term it was trained with -- a trained transformer layer given a systematically absent input produces exactly the
observed signature: plausible magnitude, flat head, near-random rank.

Note this also invalidates the block-skipped control as a test of the *head*: with the block skipped the head reads raw trunk
streams, which is not what either head was trained on, so that run can only show "the weights are live", which it does.

Next step, concrete: bind `per_layer_token_embd` from shard 2 in `q4_layer_run`, call `wubu_ple_step(&ple, &plest, NULL, 0,
last_token_id, streams, streams)` with layer index 40 **before** `wubu_qwen4_layer_step`, and re-measure the rank. The rank is
the gate: 1-5 is a working draft; ~86,000 is still broken.

### RETRACTION (same day): the PLE finding above is WRONG -- layer 40 is not a PLE layer

`tools/q4_model.c:66` is the whole story:

```c
static int is_ple_layer(int il) { return il == 1; }
```

PLE is injected at **layer 1 only**. `blk.40` is not a PLE layer, so the draft block is not "missing a term it was trained
with" and `wubu_ple_step` must NOT be called for it. I asserted the opposite from the mere existence of the 11.5 GB table and
the `wubu_ple_step` call in the trunk loop, without reading the predicate that gates it -- the exact failure mode the standing
order exists to prevent. **Do not add PLE to the draft block.**

### What that leaves, and a lead that is worth more than the retracted one

The trunk runs **attention** blocks too (layer 3 of every group of 4) through the *same* `wubu_qwen4_layer_step` ->
`wubu_q4_attn_forward` path, and the trunk reproduces the reference argmax **381**. So the attention path, the hc mixes, the
router/expert path and the shexp branch are all *validated by the trunk's own success* on this exact model. The bleed-through
suspects are therefore no longer "is the layer code right" but:

1. **the dumped state itself.** Everything downstream consumes `/tmp/trunk.streams.f32` from `IN2_DUMP_H`. Nothing has
   verified that this file is the same tensor `q4_model` feeds its own head. The cheap check: apply the trunk's own head
   (`output_hc_*`) to the dump and confirm it returns 381; if it does not, the dump is stale/misplaced and every conclusion
   drawn from `cur.D` inherits the error.
2. **`pos`.** The trunk runs layers at their real positions; `q4_layer_run` runs `blk.40` at `pos 0` always. At position 1 that
   matches, later positions do not, and rope differences would show up as exactly this kind of no-signal.
3. **the indexer.** Inert below 4*kpool = 16 positions per the tool's own refusal message, so it cannot be the cause at the
   positions measured here.

### Qwen4 35B sampling recipe, from the source's own config panel (x.com/aestherml/status/2128949047369298409)

The post's prose and its screenshot DISAGREE, and the screenshot is the running configuration:

    prose:   temperature 0.6-1.0, top_p 0.95, top_k 20, min_p 0.05-0.15 ("absolutely do not set to 0")
    PANEL:   Temperature 0.60, Top K (blank), Top P 0.95, Min P 0.15, Repeat penalty 1.00, DRY 1, Draft Tokens Auto

Two things in the panel that the prose never mentions: **DRY 1** and **Draft Tokens: Auto** -- the drafting count is adaptive, not
a fixed 2 or 3. Our `gen_text_mtp.c` hardcodes DRAFT_N (83% at 2, 50% at 4); the panel's answer to that trade-off is to choose
per request. Since acceptance is now measurable here (2/3 on the corrected projection), an adaptive count is a small change:
draft N, accept the prefix, raise N while acceptance stays high.

`tools/q4_sampler_gate.c` pins the panel's recipe against `wubu_sampler_chain` (which HAS the MIN_P stage, WIRED). Verified:
min_p = 0 keeps all 12 of 12 candidates -- correct semantics and exactly the footgun the post names; min_p 0.15 keeps the exact
probability prefix {i : p_i >= 0.15 * p_max}. **Limitation, stated plainly:** on the synthetic vector p_max = 0.948, so top_p
0.95 alone already reduces to one candidate and min_p is not independently exercised -- the gate proves the prefix rule, not
min_p's marginal behaviour on a flat distribution. A flat-logit vector is the next revision.

Also learned the hard way: `wubu_sampler_chain_add` returns **0 on success**, not a boolean. Using it as `a && b && c` made the
gate fail while the module was innocent.

### MTP acceptance, finished sweep: 3/7 = 42.9 % over seven positions (variant D, corrected output.weight)

`tools/acc.sh 8 /tmp/accW` completed after the projection fix, per position (trunk greedy continuation vs draft argmax):

    k=1  trunk    381   draft    381   ACCEPT
    k=2  trunk   2858   draft    895   reject
    k=3  trunk    310   draft    310   ACCEPT
    k=4  trunk    279   draft    279   ACCEPT
    k=5  trunk     64   draft     82   reject
    k=6  trunk     13   draft     25   reject
    k=7  trunk    353   draft     19   reject
    k=8  trunk produced no argmax

    acceptance: 3/7 = 42.9 %

Read against the 75-85 % band this is low, but the sample cannot carry that conclusion: the 95 % Wilson interval is **15.8 % to
75.0 %**, and P(3/7 | p = 0.75) = **7.1 %** -- unlikely, not excluded. What the numbers do show is shape: acceptance holds for the
first four positions (3 of 4) and then fails four in a row, which is the decay a correct-but-imperfect draft produces and not the
flat-zero signature of a wrong matrix (that was rank 86,721 of 248,320 before the fix).

**k=8 still produced no argmax.** That is the harness, not the model: the trunk run grows with prefix length and the inner
`timeout 900` is being reached at the eighth position, so the sweep's last row is a timeout dressed as a rejection. Either raise
the cap or mark the row `timeout` explicitly -- a silent non-answer must not be counted as a reject.

### Prefill baseline re-confirmed

A background run of the same 330-token prefill returned 31.669 s wall (fwd 31.669 s), against 31.131 / 30.951 / 28.340 s in
separate runs this session. That is a **2-10 % spread across runs of an identical command**, which is the number any future
prefill claim has to clear before it is called an improvement.
