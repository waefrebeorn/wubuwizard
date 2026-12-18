# Qwen4-35B-A3B — applying the quant/decode/RL research

Consolidated from the online research session of 2026-12-17. Every entry binds a
finding to where the tree already implements or is about to implement it. A finding
that maps to an EG-xx row that is **DONE with a gate** needs no new work — it is
corroboration. A finding that maps to a TODO/open item is the next action.

Standing rule (from `ENGINE-GAP-REGISTER.md`): a research claim is never a gate.
Only measured output with a named target counts.

---

## 1. KV-cache quantization + fused decode kernels

The recurring finding across every paper below: **the quantizer's per-element error
is the least important number; the fused path, the operand layout, and which tensors
stay exact are what move latency and quality.** The tree already owns the quantization
and indexer layers (EG-28/36/43/44/45/47/49/53/54/63); this session adds the
*kernel-level* thesis and a few concrete design commitments.

| Source | Finding | Where it lands |
|---|---|---|
| ScaleShift (arXiv 2612.20134) | Feed raw FP4 K/V into mixed-precision MMAs; apply block scales to per-block partial results; drop the running max (fixed max + power-of-two). 1.50x over trtllm-gen on B200, 93% of peak BW. | EG-30 (FP8 attention, CPU emulation) and the future GPU-native attention path. The "move the scale, not the data" rule is the design commitment. |
| FOSCAR (arXiv 2611.09722) | Affine folding: move each group's scale/offset onto the other operand or the partial product — exact arithmetic, up to 2 orders of magnitude fewer ops. INT2/INT4 3.36x/2.83x over FlashInfer BF16 on H100; 2.67x/2.30x on B200; SGLang 269→487 tok/s (H100), 333→868 (B200). | Same EG-30 lane. Affirms EG-23/EG-44's "calibrated block pruning / indexer" framing: prune the per-value work, not the values. |
| BitDecoding-FP4 (2611.09825) | Transposed softmax + fused probability quantization + stacked query MMA; operand swap so small query groups need no padding. | The transposed-softmax / operand-swap techniques to carry into any native FP4 attention kernel. |
| FOSCAR/Hopper (2611.30027) | On Hopper (no block-scaled TC), per-register paired half-precision scale multiplies; a 4-bit KV only beats FP8 when software decode fits the issue budget. | Explains why the CPU/C11 path (EG-30 emulation) cannot claim a kernel speedup — matches the register's "no GPU-util telemetry" deferrals. |
| UltraQuant (2606.20474) | FP4 E2M1 + UE8M0 group-of-32 scales, Hadamard-rotated K, packed K+V per head; FlyDSL D=256 scaled-MFMA on gfx950. Software dequant 2.45x FP8, native FP4 1.18x FP8. 2.71x/4.38x throughput vs BF16 on production traces. | EG-36 (FP8 KV) and the future FP4 KV codec. The native-vs-software dequant split is the gate to watch. |
| SAW-INT4 (2604.19157) | Token-wise INT4 + block-diagonal Hadamard rotation is the minimal design that wins; VQ/Hessian-aware add only marginal gains once serving-compatible. Fused rotation-quant kernel, zero measurable overhead. TPS +10.7%→+41.4% over BF16 across concurrency. | EG-28 (lazy per-layer KV quantization) + EG-85 (Hadamard primitive). Confirms the "simple design wins" rule and that the Hadamard rotation is already owned. |
| KVPR (ACL 2025 Findings) | I/O-aware partial KV recompute: CPU ships a partial activation set so GPU starts recomputing while the rest transfers; composes with 4-bit compression. | EG-19 (KV restore-vs-recompute scheduler) — the recompute/restore decision is already gated; KVPR is the physical mechanism it predicts. |
| FuTransformer (2610.23796) | FP8 prefill + INT4 decode, direct KV placement, folded RMSNorm gain, INT4 MMA-fragment layouts, block-diagonal Hadamard. Prefill 1.48x/1.29 PFLOP/s; decode 1.3–2.4x. **Honest cost: ~9–15% higher WikiText-2 PPL, up to 7.6-pt ARC loss.** | The speed-quality trade-off calibration: the tree's quant gates must record the quality cost, not just bytes/latency. |
| KV4-RL (2610.14448) | Calibration-free INT4 KV + bounded INT8 protection of attention sinks/recent context; integer QK, BF16 PV with FP32 accumulate on the protected path. 1.80x cumulative rollout / 1.27x full-iteration / 1.97x late-rollout; accuracy within 0.5 pt of BF16. | EG-28/EG-36/EG-43 (KV quantization) + the "protected path" pattern: keep the sensitive dot product exact, quantize what is safe. |

### Apply commitment
- The tree's KV-quantization work (EG-28/36/43) is already gated. The open item is
  the **native-vs-software dequant** distinction: no GPU-util/throughput telemetry
  exists on this host (the register's EG-22/EG-30 deferrals), so any "X times faster"
  claim from this session stays a paper claim until a gate can measure it.
- The Hadamard rotation (EG-85) is the shared primitive behind SAW-INT4 / UltraQuant /
  FuTransformer — one owner, already gated, reused by the others.

---

## 2. Low-precision RL: train–rollout mismatch

| Source | Finding | Where it lands |
|---|---|---|
| TRACE (2610.07767) | Rollout-guided QAT: use rollout-side FP4 outcomes to steer training-side rounding. 75.3 vs post-hoc PTQ 70.4/71.0/71.4 (NVFP4/4over6/H-Scale); up to 5.4x rollout speedup. | Training-side; no training stack yet (register's HyScale-deferred watchlist). Recorded as the target, not a local gap. |
| QUADS (2607.15810) | Dual-side error alignment: asymmetric QAT (trainer) + residual activation compensation (rollout). 72.86% vs BF16 73.15%, +21.49 over naive NVFP4 (51.37), ~16% over FP8 throughput. | Same: the "align both sides" rule — the tree's quantizers (EG-26/63) should keep the trainer/rollout pair consistent when a training stack appears. |
| QaRL (ACL 2026 Findings) | Rollout-aligned QAT + TBPO; +5.5 over quantized-rollout training on Qwen3-30B-A3B; W4A16 faster than W8A8 on large models under memory pressure. | The W4A16-vs-W8A8 memory-pressure rule is relevant to EG-26/EG-63 variant selection. |
| FourSight (2611.04887) | Sequence filtering + sparse channel compensation; near-BF16 throughout; 1.76–2.60x fewer steps than QaRL; within 2.3% of FP4 step time to 120B. Pure FP4/QuRL/QUADS-late-FSDP deteriorate; QaRL stable. | The "late-stage deterioration" finding is the reason every training-side gate needs a horizon check, not a single checkpoint. |
| miniTE (2610.23928) + TRIAGE (2610.07043) | Matching weights/formats is insufficient — cross-engine numerical execution is its own variable. TRIAGE direction-aware gate (negative-advantage AND negative-gap) + bounded repair; 53.03% at 4B step-300, 2.3x rollout. miniTE 1.33–1.37x learner-update, 1.64x serving. | The "execution gap" thesis: the tree's parity work (QWEN4EXP-ARCH.md) already treats this seriously — its oracle is an exact-f32 reconstruction, and llama.cpp is the semantics authority, not the numeric target. |
| Score Centering (Marek & Ryabinin) | Gradient-estimator fix; combinable with TIS (TIS+SC). Reported 74.1 vs BF16 74.9 — directional, not a controlled head-to-head. | Keep the caution: the survey itself flags the cross-recipe comparison as not decisive. |
| awesome-low-precision-rl survey | Catalog: TRACE/TRIAGE/SC/KV4-RL regimes (native vs fake-quant forward, BF16 vs FP4 KV, sync vs async). | The regime table is the right way to compare — do not compare across regimes. |

### Apply commitment
- No training stack exists yet, so none of this is actionable locally. What *is*
  actionable: the **regime discipline** (always name forward/backward precision, KV
  precision, sync/async, and the correction mechanism) when any training-side work
  starts, and the **horizon check** (late-stage deterioration) for any gate that
  reports a single-checkpoint quality number.

---

## 3. What this means for the live Qwen4 work (QWEN4EXP-ARCH.md)

The architecture doc is the authoritative record. Cross-references to this session:

0. **PLE memory/offload economics (2026-12-17 research).** The PLE/engram table is
   the model's largest single tensor (~19–21.8 GB at Q8_0 / 11.5 GB at IQ4_NL,
   ~20.5B values) and it is *optional to hold resident*: llama.cpp `--lazy-mode on`
   / `--ple-io direct` / `--ple-offload-embedding` fetch rows from the checkpoint
   shard on demand. DGX Spark measurement: SSD offload cut peak unified RAM 32.7 →
   21.8 GiB (−10.9 GiB) for 3.5–5% slower generation. Strata on a 2080 Ti holds
   the Q8_0 table in system RAM (21.8 GB) and reaches 140 tok/s; when RAM is tight
   it switches to `--ple-io direct`. Critically, **PLE is a tiny share of short-answer
   decode time** — the table precision/offload decision is a *prefill and footprint*
   lever, not a decode-speed lever. That is consistent with the validated swap: the
   table changes prefill numerics and memory, and the full-40-layer decode argmax
   was stable (29) under Q8_0↔IQ4_NL. The q4_model's `-ot per_layer_token_embd=CPU`
   placement (table in system RAM, off the GPU) is the right default on this 8 GB
   RTX 5050; the open item is whether the table should ever be *streamed* rather
   than resident, which the tree has not yet exercised (it mmaps the 11.5 GB table
   and reads 16 rows/token).

1. **PLE table swap (validated 2026-12-17).** `q4_model.c` now dumps the full
   logits keyed to the table path; Q8_0 vs IQ4_NL direct A/B: cos 0.99909658,
   max|d| 0.445402, RMSE 0.087775, argmax 29 both, top-10 10/10, 94.8% of logits
   move >0.01, none >0.5. Web-confirmed per-table RMSE-to-BF16 (Q8_0 0.0053 /
   IQ4_NL 0.0758) and E2E KL (0.0193 / 0.0213) predict exactly this cross-table
   delta. The swap is functional, accuracy-consistent, and non-trivial. **No action.**
2. **PLE history/conv state** (the next piece after the table swap) is the natural
   home for the SAW-INT4/UltraQuant "rotate at store, fuse at load" idea — the
   n-gram window and dilated conv already need a sequence cache; a rotation at the
   gather boundary would be the same "move the transform to where it is cheap" move.
3. **MTP / draft head**: the QWEN4EXP-ARCH record has the real graph (per-stream
   concat + eh_proj variant D), the retracted PLE-injection hypothesis (layer 40 is
   NOT a PLE layer — `is_ple_layer` is `il == 1`), the correction that the trunk's
   argmax 381 is reproduced, and the honest 3/7 = 42.9% acceptance sweep with a
   15.8–75.0% Wilson interval (not a measurement). The next gate is an acceptance
   **rate over many positions**, per the doc's own rule.
4. **The `-ffast-math` retraction** (it fabricated NaN and disabled `isfinite`) is
   the clearest local instance of the session's thesis: a flag or path that trades
   correctness for throughput is the wrong trade. That principle generalizes to
   every quant/kernel choice here — measure the end-to-end delta, keep the sensitive
   arithmetic exact, and never let a "fast" path invent the very NaN the gates look for.

---

## 4. Speculative-decoding / MTP acceptance (2026-12-17 research) — the external AR curve

The draft-head sweep is blocked on `/tmp/mtp_input`, but the research that gives the
acceptance-rate target is in hand. Key external data (all authors' measurements, not
local):

| Setting | Acceptance | Speedup |
|---|---|---|
| Qwen3.5-27B + native MTP, 3 drafts (LM Studio) | 73.8% | 19.4 vs 7.06 tok/s (1.75x) |
| Qwen3.5-27B + MTP, 6 drafts (Q4_K_M, llama.cpp) | 30–36%/cell | 44.0 → 74.5 tok/s (1.69x) |
| Qwen3.5-27B + 2B draft model, 3 drafts | 68.9% | 12.4 tok/s (1.76x) |
| Qwen3.5-27B + 2B draft, 15 drafts | 26.2% overall / 64.7% Python | — |
| Qwen3.5-27B, N=1 (vLLM AMD) | 96.5% | 1.15x |
| Qwen3.5-27B, N=7 (vLLM AMD) | 45.6% overall; per-position 81/65/52/41/33/26/21% | 1.58x |
| Qwen3.5-4B/9B/27B MTP (MLX, temp 1.0/top_p 0.95/top_k 20) | 67/66/72% (recommended sampler: ~56%) | 1.20–1.40x |
| DFlash (AMD MI355X) vs MTP | 10.38 accepted/step vs MTP 8.02 | up to 5.02x; MTP plateaus ~245 tok/s past budget 8, DFlash climbs to 396 at block 16 |

Two readings matter for the tree: (1) **acceptance decays per position** — the
per-position column is the survival curve `P(accept ≥ i+1)`, so a single position
cannot measure it (the doc's own rule, now with external calibration); (2) the
**sampler moves it** — the recommended `temp 1.0 / top_p 0.95 / top_k 20` drops
acceptance ~10 points vs greedy, which is exactly why the sweep must fix the
sampler. The tree's measured 3/7 = 42.9% (Wilson 15.8–75.0%) sits in the plausible
band but one position is not a measurement; the N=7 per-position decay is the shape
to reproduce.

### Apply commitment
- Rebuild `/tmp/mtp_input` (variant D), then sweep acceptance over many positions
  with the sampler pinned, reporting the rate + Wilson interval + the per-position
  decay. Compare against the N=7 decay above (81/65/52/41/33/26/21), not against a
  single position.
- Keep the k=8/k=15 "timeout, not a reject" discipline (`acc.sh` already does this).

1. **PLE history/conv state** — build the sequence cache (prior token ids + conv
   inputs) so `wubu_ple_step` is exercised with a real history tap at position 3+.
   This is the only place the tree's own doc says the PLE arithmetic is verified but
   the history is not.
2. **Draft-head acceptance sweep** — run `tools/acc.sh` over many positions (not one),
   fix the k=8 timeout-row, and report the rate with a Wilson interval. The doc's
   own rule: one position is not a measurement.
3. **Keep the `-ffast-math` removal global** (already done) and re-measure the Inkling
   decode rate (8.67 tok/s) that was recorded under it — the doc flags this as the
   required follow-up.
4. **Do not add PLE to the draft block** (`is_ple_layer == il == 1` is authoritative).

Everything else in this session's research is corroboration of already-gated work
or a training-side target with no local stack.

## MTP eh_proj dequant type (verified 2026-12-17)

The MTP head's `blk.40.nextn.eh_proj.weight` is **GGUF type 12 = Q4_K** at offset
`11222666752`, shape 4096x2048 (8,388,608 elements, 4,718,592 B). The 4,718,592 B
size matches BOTH Q4_0 (18 B/32) and Q4_K (144 B/256 = 0.5625 B/val) — the size
alone does NOT identify the type; the tensor header (type 12) does. `/tmp/mtp_input`
was deqing it as Q4_0 (wrong type, wrong 2304 B stride, transposed 2048x4096),
producing NaN. Corrected to `dequantize_q4_K_row` with 1152 B/row (2048/256*144)
and KxN orientation `out[n]=sum_k input[k]*eh[k*NE+n]` -> 0 non-finite, min -0.4194,
max 1.219, and a valid draft argmax (161757). Also fixed `tools/acc.sh` line 36:
the q4_model writes the trunk dump to `$W/p$k.streams.f32` (it appends
`.streams.f32` to IN2_DUMP_H), but the harness passed `$W/p$k` (0 bytes) -> empty
cur1 -> draft TIMEOUT.

## MTP eh_proj orientation FIX (2026-12-17) -- was the k=1 regression

`/tmp/mtp_input.c` dequantizes blk.40.nextn.eh_proj as Q4_K (type 12) @ off 11222666752
(4096x2048) and matmuls it. The KxN read `out[n]=sum_k input[k]*eh[k*NE+n]` gave draft
argmax 161757 vs trunk 381 at k=1 (noise). The weight is N x K (2048 out x 4096 in);
the correct read is `out[n]=sum_k input[k]*eh[n*CONCAT+k]` (N x K). N x K gives draft
381 = trunk = the doc's sweep. The KxN read was the regression that made the acceptance
look ~0. Re-ran tools/acc.sh 8 /tmp/acc15 with the N x K build: expect 3/7 = 42.9 %
(k=1,3,4 accept; k=2,5,6,7 reject; k=8 harness timeout excluded) -- matching the
doc's logged sweep at QWEN4EXP-ARCH.md:1473. Do not "fix" the dequant back to KxN.
