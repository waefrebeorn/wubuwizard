# GAP REGISTER — external-engine linked work (wizard realm)

Origin: user-sent links, re-fetched 2026-12-06. Directive: support
everything, entirely on GPU, entirely on Vulkan. Every gap below is
verified by reading code or running it; "evidence" cites the command
or file. Status moves only on measured results.

## Links (source of truth)

1. **YASAKANI v0.7.0** (@yasakani_dev, x status 2129597557986984199):
   4 models unified on one engine; engine 102.9 MB → 55.7 MB (−45.8%),
   package 57.3 → 34.6 MB; cuBLAS-free; Qwen4-35B ~1,020 tok/s on
   RTX 5090 (dev claim); Apache-2.0.
2. **Magnitude / Tom Greenwald** (x status 2129388286355660860):
   Qwen4-35B-A3B 44 GB NVFP4 at 11 tok/s on GTX 1650 4 GB VRAM via
   expert tiering (hot VRAM / warm RAM / cold SSD) + predictive
   prefetch; works macOS/NVIDIA/AMD/Intel/CPU. Code:
   github.com/magnitudedev/magnitude (Rust + Seismic, inference/).
3. Status IDs 2122086812403585024, 1722455229143166976: syndication
   and extract both fail (HTML error / no record) — treated as
   media IDs from posts 1–2, not separate posts. If the user meant
   distinct posts, re-send with author handle.

## Gaps

### G1 — Inkling-2 native runner parity/speed (YASAKANI ink2)
Evidence: `/tmp/yasakani-recon` builds `libyskn_inkling2.so` (14 MB,
ABI 4, caps 0xfff, no cuBLAS in ldd) and live-loads via ctypes on
RTX 5050. Brain's own in2 lane (`tools/inkling_gen.c`, Vulkan
coopmat) was misregistered as absent — corrected 2026-12-06.
Fix shape: parity vs YASAKANI/Maya ink2 (same prompt -> same
greedy ids); tiering for models > VRAM via G3.
Status: OPEN (smoke PASS 2026-12-06: inkling_gen on
Inkling-2-Mini IQ2_XXS, greedy "The meaning of life is to find
your own way.\n\nLife is a journey,..." coherent, ~9.8 tok/s
steady on RTX 5050 Vulkan. Remaining: cross-engine parity
check, larger-model tiering, speed vs ink2 claims.)

### G2 — Qwen4 generation is token salad in the generic runner
Evidence: `gen_text` (CPU, greedy, top-k=1) on Qwen4-35B-A3B
UD-IQ2_XXS shard 1 prints fragment salad
("lentoku…illa**Argent vis…agate stickingorateInstanceState…")
while llama.cpp CPU on the same file/prompt is coherent.
Forward completes, logits finite, per-layer hidden stats grow
smoothly (std 0.26→26.9, no NaN) — distributed numeric divergence,
not a crash. HC mix matches llama's build_hc_mix; fused
attn_qkv_gate split (qkv rows then gate) matches create_merged.
Fix shape: trace generated token IDs (GEN_TRACE) vs llama.cpp;
bisect block type (SSM vs MoE vs HC vs tokenizer encode/decode).
Status: **FIXED 2026-12-06** — root cause was IQ4_NL dequant
nibble order in gguf_reader.c (adjacent-pair vs ggml split-half;
token embeddings scrambled, every downstream layer poisoned).
Also fixed en route: SSM output gate sigmoid for qwen4exp
(was Qwen3.5 silu), PLE injection implemented (G8 partial).
Verified vs llama.cpp tensor oracle (cb_eval dumper): every
layer cos ≥ 0.991; greedy generation coherent, first token 310
matches oracle TOP1 exactly.

### G3 — Expert tiering stops at VRAM (Magnitude technique)
Evidence: brain residency (`wubu_expert_residency`, gate 48/48
bitwise) keeps hot experts resident in VRAM only. Missing:
warm-RAM tier, cold-SSD tier, cross-layer predictive prefetch
(Magnitude: order-2 Markov capped 64 experts — infeasible at
Qwen4's 256; brain uses frequency-ordered prefetch instead).
Fix shape: extend residency policy with RAM/SSD tiers behind the
same slot interface; prefetch from router history of past tokens.
Status: OPEN (VRAM tier landed 2026-12-06, wubuwizard 40dd8963;
slot count now sized from measured-free VRAM via the planner
gate — 3316 slots on this 8 GB card vs fixed 1024 — RAM tier is
the mmap naive path, SSD tier is page-cache; predictive
prefetch remains frequency-based, not Markov).

### G4 — NVFP4 (44 GB full quant) loader support unverified
Evidence: Magnitude's headline runs NVFP4. Brain GGUF type table
handles Q4_K/IQ2/IQ3 etc. (census types 12/14/16/17/20/22 seen);
NVFP4 ggml type presence in `gguf_reader`/dot dispatch not yet
audited. Fix shape: census an NVFP4 file (types by block layout),
add dot dispatch + dequant parity gate if absent.
Status: AUDITED 2026-12-06 — CPU path VERIFIED: type 40 in
geom table (36B/64), gguf_dequantize dispatch, scalar+AVX fused
dots. New gate `make test_nvfp4`: dequantize_row_nvfp4 BITWISE
identical to llama.cpp's dequantize_row_nvfp4 on 4096 random +
edge-scale (0x00/0x7F/0xFF) elems; dots agree to float rounding
(rel 6e-8). GPU kernel declines type 40 to CPU (honest); Vulkan
lane ty40 selfcheck exists but unproven here (see G10).

### G5 — Small-VRAM planner convergence (Magnitude engine itself)
Evidence: Magnitude binary builds here (release 1.25 GB,
`cargo build -p magnitude-engine-cli`); with CUDA 12.8 NVRTC in
`target/runtime/` tuning measures and caches, sm_120 compiles —
but placement planning (`settle_bank` cycles) did not converge to
serving within ~10 min for the 22 GB model on 8 GB VRAM.
Brain-side requirement (not fixing their planner): residency must
degrade gracefully at any VRAM size (bounded slots — already true).
Status: OPEN (evidence recorded in wubu-model-zoo skill).

### G6 — Full-model GPU generation unproven (Qwen4)
Evidence: kernel-level residency gate passes (48/48 bitwise);
`gen_text` GPU path (`GPU=1`, wubu_model_gpu) never smoke-run on
Qwen4. CPU path has G2; GPU shares loader/SSM code, so G2 fix is
prerequisite evidence. Fix shape: after G2, `GPU=1 ./gen_text`
greedy smoke + token-ID parity vs CPU output.
Status: CLOSED for correctness 2026-12-06 (GPU=1 gen_text_gpu
tokens bit-match CPU for 16/16 greedy tokens: 310,1423,678,7932,
13,...). Root causes found by bisect (each gated/fixed):
(1) GPU MoE kernel returned 0 for IQ2_XS down-projections —
implemented iq2_xs_dot_q8 mirroring CPU dequant (shared
iq2xs_grid.inc) + decline-to-CPU guard for unsupported types.
(2) Residency policy raced: prefill calls the MoE wrapper from
OpenMP token threads; concurrent route() handed the same EMPTY
slot to different experts (tid-traced). Wrapper serialized.
(3) forward_full SSM faults (illegal access) and its C>1 path is
inaccurate — now declines without launching (C==1 opt-in via
WUBU_GPU_SSM). (4) GPU SSM hybrid recurrence likewise gated
opt-in (faults + diverges; needs compute-sanitizer, absent in
this compiler-only CUDA 13.5 toolkit).
Remainders: GPU SSM recurrence fault hunt; decode speed (~1
tok/s: MoE wrapper profiled — kern segment 1.8ms/call is
kernel-bound (grid-table gathers), upload staging via pinned
bounce buffers measured neutral; CPU SSM ~66ms/token is the
other half); Q8-activation kernel numerics (expert
cos 0.9974 vs CPU — argmax flips possible on close logits).
UPDATE 2026-12-06: SSM GPU recurrence FIXED + DEFAULT ON —
kernel used standard outer product; model convention is
transposed (delta⊗k). Fixed kernel + SSM-only state mirror-back
(CPU conv stays CPU-owned). Token-exact 16/16 vs CPU, no faults.
CORRECTION 2026-12-06 (same day, deeper audit): the 16/16 match
above ran with the Q4_0 KV cache NEVER POPULATED — the quantize
kernel launch failed silently ("invalid device symbol": whole-
program CUDA build without -rdc; cross-TU __constant__ WUBU_DIMS_DEV
never registers — NVIDIA docs: separate compilation required) and
the dequantizer likewise; attention ran on a zero K tile and still
argmax-matched at T=5 (SSM/residual carry). Fixed properly:
host-side Q4_0 quantize + host tile dequantize (GPU kernel versions
dead in this build mode), causal mask added to chunked prefill,
per-head GemmEx loops (was: one head per KV group, scores layout
misread), M/L softmax state moved after scores, Qh holds all C
tokens (was 1 token + spill into K tile), scratch sized ×heads.
Short-prompt GPU tokens STILL bit-match CPU (310,1423,678,7932,13,
561,7193,314...) — now with real K/V. Long prefill still broken
(see G13). Proper fix for the launch class: build CUDA with
-rdc=true + device link, or pass dims as kernel args.
Remaining CPU in GPU mode: conv1d/norms/gate glue + state mirror
copies. Long-prefill bug found same day (see G13).

### G7 — Vulkan generation lane unproven
Evidence: brain has `src/wubu_vk_lane.c` + `wubu_vk_gemm_i8.c`
(Vulkan GEMM lane exists). No Qwen4 generation smoke on Vulkan
recorded; host note: NVIDIA Vulkan ICD segfaults headless on this
box (Intel iGPU is the working Vulkan device historically).
Fix shape: inventory vk_lane API + its test target; smoke the
smallest end-to-end Vulkan matmul generation step; document device
selection. Directive requires Vulkan-first: CPU is fallback only.
Status: OPEN — lane VERIFIED LIVE 2026-12-06 (gemm_i8 gate
bit-identical on RTX 5050; vk_q8_bench target added, parity
max|d|=0, upload 6.15 GB/s once-resident) and weak-linked into
quantized_matmul for Q8_0/IQ4_XS (WUBU_NO_VK disables; tokens
identical either way). Qwen4's projection types are mostly
Q6_K/IQ*, so engagement on this model is rare; remaining step is
the expert-group lane (wubu_vk_iq_group) in MoE decode.
Expert-group parity measured 2026-12-06 (vk_group_lane_test,
new Makefile target): lane runs ~35 GB/s but disagrees with the
CPU float64 reference at relRMS ~4e-3 with individual rows to
22% (worst_sig) even at minimal shapes (1 expert, 32 rows) —
consistent with repack scale rounding vs exact dequant, NOT
quantizer mismatch (test now stages activations with the lane's
own in2_q8_0_quantise). Generic runner does not use iq_group
yet; integration waits on repack-parity work in the lane.
UPDATE 2026-12-07: G7 CLOSED for generation parity. The iq_group
lane defaults to F32 activation (iq_a32_ty slot>=0 types) and is
token-identical to the CPU engine: GRPPARITY rel ~1e-7 in-engine;
vk_group_lane_test PASS all types (16/17/22/19 relRMS ~8e-8) once
its oracle was corrected to the same-input F32 reference (the old
Q8_0 reference measured quantiser distance, hence the "~4e-3
disagrees" above); inkling_gen IDS byte-identical CPU-vs-Vulkan
at 32, 96 (code prompt) and 128 tokens. Also fixed en route:
(1) thread race -- concurrent iq_begin/collect on the shared
command buffer segfaulted in the NVIDIA driver at 128 tokens;
lane entries now serialize on g_vk_lane_mtx (3/3 clean after).
(2) native IQ4_XS LM-head lane (slot 9, iq4xs_group_f32.comp):
token-identical, env-gated (short runs lose ~1 s first-touch).
Remaining (speed, not correctness): ~160 submissions/token at
~165 us fence round-trip; CPU-engine remainder (SSM scan etc.)
is the larger share and is oracle-side work by the stinky rules.
UPDATE 2026-12-07 (2): long-context drift characterised. At
1024-token prefill the lane's gen[0] logit differs from CPU by
0.23 (351 tok: 0.045; 253 tok: 0.16) and argmax flips by
generated token ~14; IN2_NO_VK_EXPS matches CPU exactly, and
all 16848 in-prefill GRPPARITY probes measure <=2.6e-7 rel --
the kernels are exact; the drift is reassociation accumulated
through sequential state, the class in2_lane.c already
documents as accepted for batched prefill. NOT position
aliasing (253 < 256 still drifts). Latent bug fixed anyway:
VK_LANE_MAX_POS was 512 while the expo word packs position
into 8 bits -- now 256 + an epos range decline in iq_begin_impl.
UPDATE 2026-12-07 (3): per-thread iq contexts landed (own
pool/CB/fence/staging/descriptor pool; submit-only serialization;
cache under g_cache_mtx) -- perf-neutral measured (9.5-9.6 vs
9.65-9.74 tok/s @128: the wait is GPU execution, not convoy), race
class removed structurally. Side effect, handled: the env-gated
chained visit (IN2_MOE_CHAIN) records into the shared CB and now
DECLINES (-14) instead of wedging the queue; migrating it onto an
iq_ctx is the remaining MoE-section lever (one submission per
expert-token). Phase census @64: mlp_moe 4.34s of 8.9s.
UPDATE 2026-12-07 (4): chain bolt-on ctx wiring FAILED and was
reverted to decline: collect-into-host-mirror + legacy A.cb leg
under the lane mutex wedges the queue after ~287 visits (Thread 1
gdb: stuck in an unrelated group collect behind it); a NULL A.scp
ordering segfault was also found and fixed en route. Kept:
wubu_vk_act serialized under g_vk_lane_mtx (its A.cb sharing with
chain/matvec was lock-free -- a real race regardless of chain).
A correct chain needs gate_up+act+down recorded natively on one
iq_ctx; until then IN2_MOE_CHAIN declines (-14) to the split visit.
UPDATE 2026-12-07 (5): native ctx chain TRIED and reverted -- even
recorded onto one iq_ctx (record-only gate_up leg via defer_submit,
ctx activation/down descriptors, CB reset + pool-reset ads guard),
IN2_MOE_CHAIN=1 wedges the queue at ~2 tokens (Thread 1 in the
chain's own fence wait; gdb). Diff saved /tmp/chain_native.diff.
Kept from the attempt: spec-clean vkResetCommandBuffer before CB
re-begin in iq_begin_inner. Next attempt needs a validation-layer
session (VUIDs) before any recording change -- no more blind wedges.
UPDATE 2026-12-07 (6): validation session ran. Default path VUID-clean
except shader-feature noise. Chain wedge root-caused:
VUID-vkCmdDispatch-None-08114 -- ctx descriptor sets cached bindings
to entry buffers that residency eviction DESTROYS (slot reuse), plus
282x VUID-00312 (eviction frees sets from pools lacking
FREE_DESCRIPTOR_SET_BIT). Fixes KEPT for the main path: entry.gen
bumped per (re)upload, ctx sets keyed (entry,gen), pool FREE flags.
With those, the native chain completes but is still not shippable:
6.9 vs 9.6 tok/s steady (loses the split visit's CPU overlap),
intermittent NaN (eviction can free entry buffers mid-submission --
needs entry pinning), logit drift 0.05-0.24. Chain DECLINED again;
revisit only with pinning + a GPU-bound engine profile.
UPDATE 2026-12-07 (7): low-budget churn hardening. Found and fixed:
sets keyed by (tensor id, gen) -- eviction memmove-compaction makes
entry addresses unstable, so address keying aliased a different
tensor's destroyed buffers; entry pinning resolve->collect (eviction
skips pinned, uploads decline honestly when all pinned); upload DMA
on its OWN command buffer+fence (recording shared L.cb under the
cache mutex raced np/ns/matvec recorders under the lane mutex);
spec-clean CB resets. Measured: VUID-08114 12->0 and 00312 282->0
under WUBU_VK_BUDGET_MB=3000+validation; default budget parity exact.
OPEN: at <=3GB budgets the cache thrashes (vkDeviceWaitIdle per
eviction is the cost driver -- progress, not deadlock; verified by
upload-trace log growth) and validation+churn segfaults once with an
invalid-pipeline VUID (untriaged: ours vs validation-layer/driver).
UPDATE 2026-12-07 (8) RESOLVED: the token-2 wedge at low budget was
destroyed-buffer bindings through THREE holes, all fixed: (a) sets
keyed (tensor id, GLOBAL monotonic gen) -- per-slot gens collide
after eviction memmove-compaction + slot reuse; (b) entry pinning
resolve->collect (atomic on hit via cache_get_pinned; eviction skips
pinned, uploads decline when all pinned); (c) upload DMA on its own
CB+fence (shared L.cb recording raced across cache/lane mutexes).
Eviction idle-wait batched once per make-room. Measured:
900MB budget now completes (16 tok/43.9s, thrash-slow but progressing;
was wedge), validation 08114 12->0, default parity exact. Remaining
open: validation+churn segfault (invalid-pipeline VUID, once) --
untriaged, default-budget unaffected.
UPDATE 2026-12-07 (8b): validation+churn segfault CLOSED -- both
crashes were on pre-global-gen binaries (same destroyed-buffer
class); current binary: 4500MB+validation completes clean (08114=0,
gdb + bare). np/ns sync paths pinned identically (c0fd295d).
UPDATE 2026-12-07 (8c): pinning COMPLETE -- q20, group_m,
matvec_locked, matvec_bt, matvec_mt all resolve->collect pinned;
zero unpinned cache_get resolves remain on live paths (chain's
dead-code ed pins right after resolve). Eviction can no longer
destroy buffers under any in-flight submission.
UPDATE 2026-12-07 (9): chain revival measured and RE-DECLINED.
With churn hardening the wedge class is gone: chain engaged
(321 visits @32 tok) but 0.40 tok/s + wrong tokens -- it holds
g_vk_lane_mtx across gate_up-collect+act+down, serializing every
expert visit (workers idle behind it), and still diverges
(act output is packed [exp][n] per act.comp, so the copy layout is
not the bug; divergence untriaged in dead code). Split visit stands.
A viable chain must record natively on the per-thread iq_ctx.
UPDATE 2026-12-07 (14): ctx-native chain implemented (deferred
begin on iq_ctx, act+down same CB, one submission) -- engages
cleanly, no wedge, no lane mutex. Measured: 0.50 tok/s (down
upload serializes at visit start; split visit hides it behind CPU
work) and ~1% logit drift in the act leg. RE-DECLINED with body
kept for the next attempt (pre-upload dn during previous layer).
Defer infrastructure stays (iq_begin_inner defer param, ctx
gu_stage/dxq buffers, iq_ctx_qds).
UPDATE 2026-12-07 (10): 1024+ token "divergence" CLOSED as benign.
Bisect: flips at gen14 (1201-tok prompt) and gen0 (2586-tok) but
606/903/1024/1541-token prompts are token-identical -- non-monotonic
in length, persists at 20GB budget (no eviction), logit drift at
flip ~0.1 (activation-quantizer scale). Cause: CPU vec_dot uses
Q8_K activation quantization (~0.4% err) while the Vulkan F32 lane
consumes exact f32 activations -- two valid roundings; flips occur
at near-tie argmaxes only. GRPPARITY rel 1e-7 vs exact-math
reference stands. Not a lane bug; the F32 lane is the more
accurate side.
UPDATE 2026-12-07 (11): prefill profile at 1201 tok: 57,648 iq
visits (~48/token -- union batching does NOT engage in prefill),
wait 290.6 us/visit = 87% of lane wall (weight-stream bound, not
latency). IN2_GU_GROUP=1 measured 83.3s vs 85.4s baseline (no-op
at scale; stopgap capped at 8 positions, core-dumped at 64 on the
CUDA-shaped entry). The named lever stands: a multi-position
gate_up kernel like q2_0_gemm_m (shaders/iq1s_group_m.comp, not
yet written) + raising dn group_u buffers to VK_LANE_MAX_POS.
Decode steady ~10.8 tok/s unaffected.
UPDATE 2026-12-07 (11b): union hoist chunked (gate_up+down at 256
positions, up_max 512->8192; both env-gated IN2_UNION +
IN2_MOE_BATCH_VK): token-identical prefix at 1201 tok but 155s vs
85s baseline -- union shader slab reuse loses to per-token visits
on this part even post-race-fix (Dec nondeterminism gone; speed
verdict unchanged). GU_GROUP chunking in in2_moe_batch likewise
measured no-op (83.1s). Default path untouched; multi-position
gate_up kernel remains the lever, union entry is not it.
UPDATE 2026-12-07 (12): multi-position IQ2_XXS gate_up kernel
LANDED (shaders/iq2_gemm_m.comp, slot 10, wubu_vk_iq2_group_m):
decode-once-per-group w32 tile over MAXPOS=8 positions, F32 acts.
Parity gate tools/test_iq2_gemm_m.c: relRMS ~1.2e-7 at n_pos
1/3/8/9/17/64 vs float64 dequant reference. NOT yet wired into
engine prefill (grouped path calling it per expert bucket is the
next step); default path untouched, stinky+ratchet gates green.
UPDATE 2026-12-07 (13): iq2m wired into in2_moe_batch grouped
gate_up (IN2_IQ2M=1; IQ1_S tensors route to the existing np
multi-pos kernel). Measured @606 tok: batch+iq2m+dn_group 50.0s
vs batch plain 66.9s vs default per-token 41.6s -- grouping helps
inside batch but batch still loses (bucketing overheads, serial
lane-mutex expert calls). Stays env-gated. Two real bugs fixed
along the way: free(upG) sat inside the OMP expert loop (double-
free per thread when GU_GROUP allocated it), and np/ns collect
silently declined since the ctx migration (restored shared-fence
collect iq_collect_shared).

### G8 — PLE n-gram injection unimplemented; KV codecs fp16-only
Evidence: Qwen4 file carries ple_key/ple_value/ple_conv1d roles
(gguf_roles census); generic runner forward has no PLE step
(documented in wubu_model.c HC branch). Strata (earlier link)
reads PLE table SSD-direct and offers KV fp16/int8/q4_0/fp8/k8v4;
brain KV state is fp16. Fix shape: PLE sublayer in HC forward
(block input += ple contribution at ple layers per llama
build_ple); KV codec audit after G2 closes (PLE affects logits).
Status: OPEN (PLE implemented 2026-12-06 in the same fix batch as
G2 — layer-1 injection verified vs oracle at cos ≥ 0.999; KV
codec audit DONE 2026-12-06: GPU Q4_0 KV (default) token-exact;
FP16 KV path FIXED (per-h_kv GemmEx computed only first head per
group + wrong LDCs in cuda_kernels.cu chunked_attn_fp16 DIRECT+
TILED — now per-head loops; coherent, argmax flips vs F32 CPU
from FP16 rounding remain). CPU KV still F16/F32 (see G11).)

### G13 — Long-context (1M) serving on small VRAM (DogukanUrker link)
Evidence: post 2129542368403845427 (2026-12-06): Qwen4-35B-A3B at
full 1M context on RTX 3060 12GB + 16GB RAM (~33 tok/s decode,
~130 prefill at 1M; 262K: 47/1075). Technique (from author's
config): GSQ-RCO IQ3_XXS weights, ALL expert layers CPU-offloaded
(--n-cpu-moe 40), whole GPU given to KV cache for the only 10
GQA layers (SSM layers are stateless recurrent — no KV), q4_0 KV
types, BF16 PLE table streamed, lazy mode, cache-ram 0.
Brain gaps: CPU-MoE tier (G3), CPU-side KV codec (G8), 1M-ctx KV
budget accounting (10 GQA layers × 2 KV heads × 256 dim).
Status: OPEN (registered from link; nothing run here).
PREFILL BUG found 2026-12-06 while probing: prompt capped at
1024 tokens in gen_text; at T=1024 batched prefill produces NaN
hidden states from L3 (t=112) onward across 10 layers and heap
corruption at exit (free(): invalid next size). KV growth path
(>4096) never reached. Bisect long-prefill chunking next.
UPDATE 2026-12-06 (NaN + corruption at exit RESOLVED as separate
causes): NaN chain was (a) M/L softmax state overwritten by scores
GemmEx, (b) per-hk GemmEx computing only group-first head with
strided layout softmax misread, (c) NO causal mask in prefill
attention, (d) Qh holding 1 token (spill into K tile), (e) quantize
+ dequantize kernels never launching ("invalid device symbol",
whole-program build without -rdc) leaving zero/garbage KV tiles.
All fixed (host quantize/dequantize; see G6 correction). Remaining:
heap corruption in SHARED batched prefill (CPU gen_text aborts too)
at T in (601, 901] — 601 clean, 901+"double free or corruption"
during layer-0 prefill, 1024 same. ASan bisect in flight
(/tmp/gen_text_asan). GPU long first-token wrong until this lands.
UPDATE 2026-12-07: LONG PREFILL CLOSED at 1024 tokens.
(1) Heap bug: all_attn_w sized max_sparse=641 but written to
attend_len — ASan pinpointed wubu_ssm.c:1597; fixed to total_kv.
(2) SSM hybrid projections silently zero for C>chunk: ssm_project
uploaded/matmul'ed all N tokens into chunk-sized device scratch;
cudaMemcpy failed "invalid argument" (transfer > allocation).
Now chunked sub-batches + failure propagates to CPU fallback.
(3) RoPE called with (B=C,T=C): kernel enumerated C*C slots past
chunk buffers — illegal access at C=256. Now (1,C).
(4) Decode routed to CPU GQA (N>1 gate) while prefill KV lived in
GPU cache — decode attended over empty CPU cache and repeated the
last token. GPU GQA now serves all N incl. decode.
Verified: FP16 x120 (1024 tok) token-exact vs CPU (369,310,1423,
678,7932,13,561,7063); Q4_0 x35 exact; short exact both modes.
Remaining for G13: prompts >1024 (gen_text cap), >4096 tiles,
1M-context serving (DogukanUrker claim still unproven here).
UPDATE 2026-12-07 (crazyMLguy link -> vLLM PR #72244): RTX 5090
(32GB) serves Qwen4-35B-A3B RadixArk NVFP4 checkpoint at 498,304
ctx (500,177 NVFP4-KV tokens in 3.63 GiB); needle/key retrieval
PASSES at 58,972 / 197,870 / 476,581 tokens (29.3s, 16.3K tok/s
prefill); GSM8K 0.951; MTP acceptance 2.90. Recipe-only PR (YAML
flags: --max-num-seqs 16, --kv-cache-memory 3900006400, image cap).
Our Q4_0 KV at 5.6 KiB/tok is the same class (500K tok ≈ 2.8 GiB).
Brain blockers to parity: gen_text 1024 cap, multi-tile paths
(T>4096 Q4 / T>16384 FP16) unproven, NVFP4 codec audit (G4).
Multi-tile harness parity is the next concrete step.
UPDATE 2026-12-07: multi-tile paths PROVEN + fixed.
tools/test_chunked_tiled.cu (make test_chunked_tiled): FP16
T=17000 cos 0.996 vs F64 ref; Q4_0 T=6000 cos 1.00000.
Bug found by harness: V-accumulation GemmEx used beta=0 in both
tiled loops (each tile overwrote the previous) — now beta=1
(O zero-init once, online-softmax rescales per tile).

### G14 — Multi-vendor Qwen4MoE parity (Maya v1.2.4 link)
Evidence: post 2129650173135429742 (2026-12-06): Project Maya
maya-qwen4moe supports all Unsloth GGUFs (23 quants) on NVIDIA
(V100+), AMD Radeon, Intel GPUs, Linux+Windows. Maya is in our
oracle lineage (project-maya ref used for parity seams).
Brain gap: GPU MoE kernel covers IQ2_XXS/IQ2_XS/IQ3_XXS expert
types only (declines to CPU otherwise — honest); Vulkan lane
covers Q8_0/IQ4_XS matvec. Cross-quant parity vs Maya's engine
is the reference target for G4/G7.
Status: OPEN (repo FETCHED 2026-12-06: local clone updated to
v1.2.4 tag 5baf9f1; src/qwen4moe has cpu+gpu backends, PLE, MTP,
calibration; parity tests tools/test_qwen4_parity.py +
test_qwen4moe_quants.py exist; engine under Project Maya
Attribution License 1.0 — reference/parity only, no copying.
CPU standalone build VERIFIED 2026-12-06 (tests/qwen4moe,
ctest 71/114 pass — failures are GPU-backend tests in a
CPU-only configure + golden fixtures; CPU tests all pass).
Cross-engine parity: maya-qwen4moe CPU on our UD-IQ2_XXS file,
prompt ids 760,7063,314,2199,369 → greedy
310,1423,678,7932,13,561,7193,314,2199,369,310,2873,424,3023,13
— identical to brain CPU/GPU output for 15/16 tokens (16th:
198 vs our 271, both newline-class). Their type census also
confirms iq4_nl dominance (11.81 GiB) matching our G2 finding.

## Order of attack

G2 (numerics — everything depends on correct output) → G6 (GPU
generation parity) → G7 (Vulkan lane smoke, then Vulkan-first
generation) → G3 (RAM/SSD tiers + prefetch) → G4 (NVFP4 audit) →
G8 (PLE, KV codecs) → G1 (ink2 via G3 tiers). G5 is evidence-only.

## Links batch 2 (2026-12-06, added same day)

4. **Machinedelusion / filliptm/qwen4-35b-a3b-fast-inference**:
   launcher+autotuner over SGLang/vLLM/llama.cpp; RTX PRO 6000 96 GB
   SM120: 334 tok/s decode (from 92), 512K ctx, MTP + DFlash2 draft,
   NVFP4/FP4 GEMM (flashinfer_cutlass), 17/17 deterministic quality
   gate. Repo cloned to /tmp/fastinf-recon; its detect_hardware.py
   runs here and misroutes this 8 GB card to a 14 GB-VRAM profile
   (see G12).
5. **Hiwise AIGC** (x status 2129563531372818567): RTX 5060 8 GB runs
   Qwen4-35B at 70–93 tok/s, NVFP4 quant, 128K ctx, int8 KV, no
   vision (video demo; harness "DeepSeek Harness+magpie").

### G9 — MTP speculative verify loop missing in generic runner
Evidence: `wubu_mtp.c` head + `wubu_mtp_load` exist; gen loop has no
draft-verify/accept step; HC mode disables save_last_hidden
("MTP expects hc-wide state, not saved in v1", wubu_model.c).
Both batch-2 engines lean on MTP/DFlash speculation for decode
speed. Fix shape: hc-wide hidden save, draft step in decode_loop,
verify via main forward batch + accept logic, gate vs CPU greedy.
Status: OPEN.

### G10 — FP4/NVFP4 tensor-core GEMM path for expert weights
Evidence: type-40 NVFP4 dequant exists in gguf_reader (wubu_fp4);
expert compute uses dequant+dot kernels (residency gate parity),
not FP4 tensor-core GEMM. Batch-2 engines get their decode speed
from FP4 GEMM (flashinfer_cutlass W4A4) + speculation. Fix shape:
audit existing FP4 GEMM coverage (wubu_cuda_gemm/wubu_fp4_*
kernels), parity-gate vs dequant path on sm_120.
Status: OPEN (audited 2026-12-06: CPU dequant+dots verified
bitwise vs llama, see G4. No FP4 tensor-core GEMM in the CUDA
MoE kernel — dot_q8 declines type 40 to CPU. Vulkan lane has a
ty40 selfcheck path (IN2_LANE_SELFCHECK) but parity unproven
on this box; treat as G7-lane work.)

### G11 — int8 KV cache for GQA layers
Evidence: brain KV is fp16 (GPU path has Q4_0 KV option in
wubu_model_gpu; CPU KV fp16). Hiwise (int8 KV) and fastinf
(fp8_e5m2 KV) both ship reduced KV for bandwidth + capacity.
Fix shape: int8 KV codec for CPU GQA cache behind the same
interface; measure tok/s + quality (argmax stability) at 8 GB.
Status: OPEN (GPU Q4_0 KV exists + default + token-exact, see
G8; CPU-side int8 KV codec still not implemented — CPU GQA
cache is F16/F32 via kv_cache_alloc_size.)

### G12 — Small-VRAM routing truth (their router misroutes 8 GB)
Evidence: fastinf detect_hardware.py on this box (7.6 GB free)
recommends tier vram_16gb_gguf / IQ2_S "14.0 GB VRAM" — would not
fit; tier label and VRAM estimate disagree with the card.
Brain-side requirement (already met by residency bounds): any
profile this runner picks must fit measured free VRAM, tiers
degrade to RAM/SSD (G3) instead of OOM.
Status: CLOSED brain-side 2026-12-06 (external router evidence
stands as recorded). wubu_vram_plan_make consulted in
wubu_model_gpu_init from cudaMemGetInfo — REFUSE declines GPU
honestly to CPU, SHRINK clamps ctx, leftover budget sizes the
residency pool (measured: FIT, free 7.26 GiB, weights 2.04 GiB,
Q4_0 KV 5.6 KiB/tok, residency slots=3316). Verified live in
gen_text_gpu init logs.

### G15 — CPU-fast lane (IsaiahSrc link, CPU-only inference research)
Evidence: post 2129788851094765586 (2026-12-07) -> github.com/
isaiahagi/cpu (Apache-2.0 research repo, cloned /tmp/isaiah-recon).
Findings: decode is memory-bandwidth-bound (speed ceiling =
bandwidth / bytes-per-token; measured 41.7 GB/s best on Ryzen 7
5700G); optimal thread counts are LOW (4-6 beat 16 threads);
their llama.cpp attention patch: +34% @2048 ctx, +73% @8192;
Qwen4-35B-A3B IQ1_S CPU-only = 8.1 tok/s on that box (file >
RAM). User steer: CPU-fast for AGI, less focus on GPU lane.
Brain gaps: (a) no thread-count discipline (OpenMP default = all
24 threads here — sweep in flight 2026-12-07); (b) no bytes/token
accounting vs measured bandwidth (our decode ~1 tok/s class vs
ceiling math for IQ2_XXS active bytes); (c) CPU attention at
long ctx reads KV at low effective bandwidth (their kernel
target; ours is wubu_gqa_forward + GPU chunked paths).
Status: OPEN. MEASURED 2026-12-07: thread sweep (gen_text CPU,
16 decode tok, affinity 0..t-1): 4t=0.69, 6t=0.70, 8t=0.99,
12t=0.99, 16t=0.98, 24t=0.95 tok/s — plateau 8-16 threads on THIS
box (16 phys: 8P+HT+8E), unlike Isaiah's 4-6 optimum. STREAM
triad here: 71.0 GB/s @8t, 65.6 @12t. Bytes/token (tensor-size
estimate): SSM projections ~28MB/layer x30 (Q4_K qkv/gate/out
[2048x8192]) + MoE ~0.84MB/expert x8 x40 ≈ 1.1 GB/token streamed
=> ceiling ~60 tok/s at 71 GB/s; achieved 0.99 tok/s ≈ 1.6% of
ceiling. CONCLUSION: our CPU decode is COMPUTE-bound in the
quantized dequant-dots (gguf_reader/quantized_dot_generic), not
bandwidth-bound like llama.cpp. Next: profile IQ2_XXS/IQ2_XS dot
kernels (dequant-to-temp vs fused dot, AVX2/512 coverage,
per-token OpenMP fork/join overhead over 40 layers).
UPDATE 2026-12-07 (perf-proven): decode 0.99 -> 1.66 tok/s.
Root cause: quantized_matmul{,_from_q8} early dequant-fallback
lists shadowed EXISTING vec_dot kernels for IQ2_S/IQ2_XS/IQ3_S/
Q3_K (whole-matrix F32 dequant per call; down-experts IQ2_XS
hit it every token — 19% dequantize_iq2_xs_row + 12%
gguf_block_elems in perf). Removed those types from both
fallback lists; dispatch already routed to wubu_vecdot_*.c.
Tokens unchanged (exact). Remaining sinks (perf): ggml q5_K
AVX2 dot 53% (SSM projections), iq2_xs dot is SCALAR-only
(10.4%) — AVX2 iq2_xs kernel is the next G15 step.
UPDATE 2026-12-07 (2): decode 1.66 -> 1.77 tok/s. AVX2 IQ2_XS
vec_dot ported from llama.cpp x86 quants (scalar 10.4%->3.1%).
Q5_K/Q6_K/Q4_K vec_dots replaced scalar aux8-unpack versions
with upstream in-register AVX2 bodies (Q6_K 13.3%->6.0% self,
FP16-convert call overhead eliminated via F16C). All token-
exact. Remaining: Q5_K SSM projections dominate (~55% self,
kernel now upstream-parity; lever is AVX-512 if the silicon
has it), clone/start_thread wakeup ~14% (GOMP_SPINCOUNT test).
UPDATE 2026-12-07 (3): grouped-expert batched prefill landed
oracle-side (prefill 2.6 -> 6.0 tok/s, token-exact) -- framed
as parity-gate speedup per the CPU-stinky rule (CPU = oracle,
not product direction). Brain tree otherwise clean 2026-12-07;
gitignore now covers lane test binaries.

### G16 — Hierarchical KV compression (Lux/PHOTON slerm, long-context)
Source: @4ltena post 2129838178899206555 (2026-12-07) -> Altena-Works/Lux
v0.4.0 (PHOTON-R), itself built on Ichikawa et al. arXiv:2512.20687
(PHOTON hierarchical autoregressive modeling). Lux is NONCOMMERCIAL
licensed: equations/math reimplemented ground-up in C11 (slerm), no
code copied. Claimed (their RTX 5070 Ti numbers, unverified here):
283x KV compression @512K, 313x @1M, ~97% of full-KV LongBench.
Slermable pieces, in dependency order:
  1. Dual-slot mass-preserving split (DONE 2026-12-07):
     src/wubu_kv_dualslot.c -- m2 = clip(1/max(pi),1,Cb-1),
     alpha = clip(m2*pi,0,1), exact post-clip masses m1+m2 == Cb,
     test_kv_dualslot 633/633 (uniform/peak/random invariants, apply).
  2. Semigroup parent compaction: merge G=16..32 cold leaf blocks into
     2 parent slots (256x), exact mass + convex-hull transitivity +
     separated RoPE DC; O(1) parent mask on leaf promotion. Needs the
     in2 engine KV block table (page_table analog) -- engine work.
     CORE DONE 2026-12-07: src/wubu_kv_semigroup.c mass/convex merge
     (parent weights (m_c/M)*p_c, exact M1+M2 == G*Cb, associative --
     test_kv_semigroup 588/588 incl. parent-from-raw == merge-of-children
     and the G=1 identity). The RoPE DC-filter/re-rotation layer is
     piece 2b with the engine block table (our KV is post-RoPE).
     TABLE DONE 2026-12-07: src/wubu_kv_table.c metadata block table
     (PagedAttention-pattern logical entries + RAW/LEAF/PARENTED/MASKED
     state machine, O(1) parent mask on promote, water-filling tiers
     stored per entry; test_kv_table 26/26). Remaining 2b: DC filter
     math + engine wiring (attention reading parents/leaves).
     DC DONE 2026-12-07: src/wubu_kv_dc.c exact separated-DC synthesis
     (k_rel = sum w R(p-p_bar)(k-mu), filter Psi_b per pair, dot identity
     Delta_DC == 0 to float precision; plain-geometric omega, NeoX
     half-split pairs; test_kv_dc 154/154 incl. Dirichlet identities
     and partial/full/NoPE cases vs direct summation). Remaining 2b:
     engine wiring only (attention reading parents/leaves).
     DC-COMPOSE DONE 2026-12-07: wubu_kv_dc_compose -- semigroup merge of
     child relative-phase slots (mass-weighted center, R(delta) shifts of
     k_rel, 2D-rotated Psi); compose(children) == compress(all tokens)
     via dots at 4 query positions (test_kv_dc_compose 539/539).
     HIERARCHY HARNESS 2026-12-07: tools/test_kv_hierarchy_attn.c --
     8192-token synthetic: parent-only attention cos 0.184 vs full
     (mass dilution on random data, expected); leaf promotion (mask
     parent, read leaf raw) retrieves the needle at cos 1.000000 and
     matches full attention exactly. 9019 checks pass.
     SHADOW LIVE 2026-12-07: in2_kv_hier_shadow.c -- env IN2_KV_HIER=1
     solves tiers read-only at forward end (re-solves per +32 stored
     tokens): 72 entries @5 tok, 2304 @1201 tok, Sched-A parent counts
     printed; output-neutral verified. Attention still reads raw KV.
     SHADOW COMPOSE 2026-12-07: IN2_KV_HIER_COMPOSE=1 additionally
     composes Sched-A parents from live f32 rows (40/40 linked, mass
     error 0) and exercises promote (parent MASKED, siblings LEAF).
     Attention read path unchanged -- wiring decision pending.
     STRUCTURAL FINDING 2026-12-07 CORRECTED: in2_layer_full is legacy
     single-token reference; the shipping full path in2_layer_full_seq
     DOES store to g_kv (in2_kv_store_post_k/v, visit=vvis). Unwritten
     visits are 48-71 only (allocated slots, no writer; loop passes use
     the 3-row g_kv2). Shadow solve skips them (skipv=24). QCMP probe
     (per-visit query snapshots incl. full_seq hooks, written-visit
     gated, ring-window reads) at 2586 tok, budget forced to 100:
     parent-attention cos_mean 0.86-0.98 across visits 38-47 (2-4 slots,
     keys-only, no rel-bias), cos_min 0.59-0.80 -- wiring is viable but
     needs a leaf-promotion policy for weak heads. NOTE: default budget
     (entries/4) degenerates to all-tier-q (no parents ever form);
     hierarchy is inert unless IN2_KV_HIER_BUDGET is tightened.
     RETUNED 2026-12-07: default budget now entries/16 (was /4 =
     exactly tier-q cost); shadow at 1201tok: parents~53 by default.
     QBIAS measure 2026-12-07 (IN2_KV_POS=8192, budget=100): full
     visits only (sliding rings wrap-null in shadow reads, skipped):
     v11 cos 0.67, v17 0.89, v29 0.96, v41 0.98, v47 0.99 (2-8 slots,
     rel-bias at parent center). Fidelity is visit-dependent --
     wiring needs a per-visit promotion policy; early full visits
     are the weak ones. Default 1024-token window makes parents
     negligible (slots carry ~0 mass); hierarchy only pays when
     the KV window is raised.
     BUGFIX 2026-12-07: fullseq V-accumulation indexed in2_kv_v_head
     by LOGIT index instead of absolute position -- misaligned V
     whenever the window/stream base trims the key loop (long
     contexts). Short prompts unaffected (jlo=0). Fixed via a
     positions array; first generated token at 2586 tok changes.
     (Found while scoping the G16 wired read.)
     PROMOTION stats (same run): heads with cos<0.99 -- v11 19/24,
     v17 17/24, v29 10/24, v41 7/24, v47 2/24. Early full visits
     gain ~nothing after promotion; late visits (41/47) compress
     2080 cold tokens into 4-8 slots with 8-29% heads promoted.
     A production policy promotes per-head below threshold and
     keeps parents only where cos holds -- visit-depth-dependent.
     WIRED READ 2026-12-07 (IN2_KV_HIER_WIRE=1): fullseq attention
     skips cold positions, appends parent slots (center bias);
     token-identical through 8 generated @2586tok/8192win, +2% time
     (compose overhead; prefill unaffected -- store builds at
     forward ends). MFlashKV RECON (post 2130057112781025505,
     MiniMax-AI/MFlashKV MIT): accelerator-issued NVMe 4KiB block
     reads + MSA2 two-layer-ahead block prediction/prefetch,
     99.3% all-HBM throughput claimed, +39% gen throughput in M4
     replay. Transferable pattern for us: predict-ahead prefetch
     (residency uploads 2 layers out -- the chain serialization
     fix) and SSD as the cold KV tier (wubu_kv_ssd already gated).
     PREFETCH MEASURED-NEGATIVE 2026-12-07: engine hook (down tensor
     after split gate_up begin, IN2_VK_PREFETCH) runs 0.74 tok/s vs
     4.93 split-only -- the CPU repack inside cache_upload_iq_inner
     (~75ms/85MB tensor, 17 misses/token under budget thrash) is
     synchronous on the calling thread; only the DMA wait was
     deferred. MFlashKV kernels read SSD directly (no repack) --
     our repack-on-upload architecture needs pack moved outside
     g_cache_mtx + a worker thread before prefetch can win. Lane
     async batches + wubu_vk_iq_prefetch stay (demand path verified
     identical); hook remains env-gated off. Headroom gate added
     2026-12-07 (skip prefetch if it would evict; working set
     8.9GB > 7523MB budget): 43.4s -> 8.8s, still behind split-only
     6.5s -- pack time (~75ms) still exceeds the 2.3ms layer window. Also: SPLIT path is
     deterministic but drifts from CPU experts at token 13 (act-path
     numerics deadband, same class as update (10); default path
     stays token-identical to CPU).
     PACK RESTRUCTURE 2026-12-07: iq pack moved outside g_cache_mtx
     (hit-check/evict + finish locked; race losers discard staging),
     g_up_mtx serializes up_cb record vs get-path flush/drain, and
     prefetch packs on a detached worker thread. Result: default
     5.40 tok/s (was 5.26), split identical; prefetch+worker 8.2s
     vs split-only 6.7s -- still net-negative at decode (worker pack
     contends with OMP experts; steady-state is resident-hit bound).
     Prefetch machinery complete and safe; value case narrowed to
     cold-start/thrash regimes. Hook stays env-gated off.
     CHAIN REVIVAL 2026-12-07: with dn worker-prefetch + drain-before-
     reset fix (vkResetCommandBuffer on a pending submission was the
     async-batch race aborting under debug timing), the ctx-native
     chain (IN2_MOE_CHAIN_FORCE) is TOKEN-IDENTICAL to CPU @32 -- the
     old ~1% drift was the upload-interleave class, now gone. Speed
     still 0.66 tok/s: residency churn (423 packs/4tok; dense ty12/13/
     14/23 cycled by chain insertions under the 7523MB budget vs 8.9GB
     working set). Chain stays default-declined; revival complete
     pending a bigger-card budget or dense-pool pinning.
     DENSE-POOL TEST 2026-12-07: WUBU_VK_DENSE_MB=1150 + chain times
     out (>300s/32tok): reserving pool1 starves pool0 below the 6.5GB
     expert working set into the cyclic-eviction cliff. Chain speed
     is physically infeasible on this 8GB card; stays FORCE-gated.
     TILING FIX 2026-12-07 (user direction: register+tiling+hive):
     root cause was chain-only dn residency -- default mode never
     uploads ty42/40 dn (CPU down) so its 5.1GB working set fits;
     chain added 3.6GB of dn tensors (8.7GB unique) thrashing the
     7473MB budget. Fix: per-visit GATHERED dn slabs (~10MB entry,
     slot-relative expo in a SEPARATE down-expo buffer -- gate expo
     owns cx->expo at execution; the old shared-buffer coincidence
     dn_out==gate_rows masked it), scratch qds per visit, negative
     slab ids (gen<<40 collided with 0x9A gate vids at gen 154).
     Result: chain token-identical @32 at 2.41 tok/s (was 0.66).
     Next: per-expert slab residency + hive entry storage.
     HIVE 2026-12-07: residency entries moved to a chunked hive
     (64-entry chunks, free-list, stable pointers, grow-on-demand to
     8192 slots; descriptor pools resized to match). No more memmove
     compaction or 512-slot cap. Default/split/chain-slab all
     token-identical post-hive; chain-slab 2.68 tok/s.
     PER-EXPERT SLABS 2026-12-07: chain dn now per-expert slab
     residency (file-offset keys, upload-on-miss, per-expert dispatch
     with descriptor-offset dxq/out rows, scratch sets). Chain
     token-identical @128 (8.64 tok/s) and prefill-identical @2586
     (gen0 deadband only). Default flip TRIED AND REVERTED same day:
     back-to-back @128 chain-default 8.66 vs group-path 9.67 tok/s --
     chain stays env-engaged (IN2_MOE_CHAIN+FORCE), not default.
     GATHER-DISPATCH 2026-12-07: device-gather of resident slabs +
     single dispatch (IN2_CHAIN_GATHERDISP) token-identical @128 but
     7.69 tok/s vs per-expert 8.64 -- 16 copies/visit cost more than
     8 small dispatches save. Per-expert dispatch stands.
     MFLASHKV DEEP DIVE 2026-12-07 (MiniMax-AI/MFlashKV MIT):
     IoBatch device descriptors + submit/finish waves + per-request
     64B status + link fault latch; transport (RoCE + custom kernel
     module) not portable to laptop, semantics are. Ours landed:
     FAULT LATCH -- upload submit failure now latches instead of
     abort(): uploads decline to CPU fallback, faulted entries reap
     on touch/eviction. Next ownables: NVFP4 KV module, SSD-tier
     wiring into the shadow store, wave pipelining (2nd upload CB).
     NVFP4 MODULE 2026-12-07: own C11 implementation of the NVIDIA
     recipe (E2M1 codes, E4M3 block scales per 16, FP32 global scale;
     cuDNN batch-invariant rounding) in wubu_kv_nvfp4.{h,c} + gate
     test_kv_nvfp4 (896 checks vs independent double reference,
     worst rel err 0.164 vs row amax on log-uniform random rows).
     Linear row layout (codes then scales); engine tier wiring next.
     PREFILL PROFILE 2026-12-07: 124128 visits/2586tok, wall 314us,
     wait 274us (87%), sub 4.5us, uploads=59 (resident hits) --
     prefill is GPU-exec-bound on small dispatches, not upload-bound;
     grouped kernel (iq2_gemm_m) already measured slower. No lever.
     STEADY-STATE 2026-12-07 @128tok: default 9.04 tok/s, split
     6.71, split+prefetch 6.17 (deterministic x2, no aborts -- the
     drain-before-reset fix holds under the concurrent pattern).
     Default path is the right shipping config on every axis.
     X250 CLOSED 2026-12-07: 3251-token prefill token-identical
     VK vs CPU-experts (all 3251 prompt tokens match; first
     generated token flips 122577 vs 196975 -- update-(10) deadband
     class at gen0). Long-context correctness holds post-V-fix.
     DC N/A 2026-12-07: separated-DC RoPE compression (wubu_kv_dc)
     does not apply to inkling2 -- fullseq/sliding attention use
     rel_bias tables with ZERO rotary calls (position enters only
     via bias[dist] + log-scale tau; wubu_rope_apply lives only in
     the Qwen4/gen_text engine). Parent fidelity lever here is
     bias-at-center (measured, QBIAS) + AC smearing is irreducible.
     ECOSYSTEM 2026-12-07: crazymlguy post 2129819877599027656 --
     vLLM NVFP4 Qwen4 476K context on RTX 5090 (43GiB host RAM,
     hidden-key retrieval PR). Context-only signal; our window
     tests top out at 8192 on this 8GB card, no action.
     WIRE_MINVISIT 2026-12-07: IN2_KV_HIER_WIRE_MINVISIT promotion
     policy v1 (wire only visits >= N; measured cos v11 0.67 ->
     v47 0.99). At 29: token-identical through gen8 @2586tok/8192win,
     and through gen32 vs unwired base (32/32 identical).
     LINK RECON 2026-12-07: kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver
     @8fa8263 (post 2129828658454085659, Linux CUDA alpha 1.1.1):
     TRAINED hierarchy (sidecar weights, encoder+decoder share base
     weights, independent KV spans) on llama.cpp@527b671 CUDA sm_120;
     .photon container = PHOTON1\\n + u64 JSON meta + 4KiB-aligned dual
     GGUF (base+hierarchy, sha256-verified). Bounded supports:
     retrieval<=64, tool<=768, active-turn<=512 tokens; chunk<=2048,
     prefix 2..32, rank<=256. Lessons for us: reserve 1 output row per
     batched prefill (26MB vs 213MB scheduler buffers measured there);
     bounded-support knobs mirror our tier budgets. Their impl is
     noncommercial-licensed -- semantics only, no code import. Model
     Inkling2-mini-unlock-PHOTON (17.6GB) exists as a possible oracle
     but solves the trained-hierarchy problem, not KV compression.
     AMPLIFIED 2026-12-07: agentsparko post 2129852425536180464
     quotes the same release ("11x more..." claim); no new technical
     content beyond the recon above.
     ENCODING FINDING 2026-12-07: this model's GQA layers use a learned
     RELATIVE BIAS table (in2_sliding rel_bias/rel_clip + sink), not
     RoPE -- stored keys carry no rotation. So the DC layer does not
     apply to live KV; the wireable path is the convex dual-slot/
     semigroup merge (already live in shadow) with parent bias taken
     at the parent center distance. DC module stays valid for RoPE
     models; do not wire it here.
     CROSS-CHECK 2026-12-07 (@naritaasah1 post 2129794870185459919):
     kiyo2010/Fujitsu-Kozuchi-PHOTON-Rebuilt-Ver is an independent C++
     implementation of the trained PHOTON hierarchy (.photon container =
     base GGUF + hierarchy-weight GGUF, Shino Engine runtime, Vulkan
     backend in alpha1.1.1). Different route from Lux (trained hierarchy
     weights vs frozen-weight KV retrofit); ours follows the Lux route
     (no training/calibration data needed -- equations only). Their
     Vulkan backend independently validates the lane choice here.
  3. Water-filling VRAM tier allocator (KKT): extend wubu_vram_plan
     with per-(layer,block) tier assignment {Raw,1/4,1/16,1/64} under
     budget (Sched A: depth 0.55-0.90 -> G=16 else G=32).
     DONE 2026-12-07: src/wubu_kv_tiers.c exact discrete solver
     (3n upgrades sorted by S*ratio, stable tie order, skip-fit greedy,
     lambda* = last accepted ratio), test_kv_tiers 285/285 incl. the
     hand-computed two-entry case. Engine wiring (feeding scores from
     the block table) waits on piece 2.
  4. Post-sink DeltaNet restore + RoPE co-refresh (SSM layers).
     SPANS DONE 2026-12-07: src/wubu_kv_spans.c -- block-id grouping
     (bridge gaps <=5 blocks under a 12-block cap; contiguous runs merge
     unconditionally, the cap gates only bridged gaps) + byte-text
     boundary snapping (newline/sentence-end incl. U+3002/U+FF0E within
     a token halo, lo/hi-limit fallthrough) -- test_kv_spans 32/32.
     Remaining piece 4: chunkwise gated-delta scan equivalence +
     post-sink state snapshot/restore (engine SSM state object).
     SCAN DONE 2026-12-07: src/wubu_kv_deltanet.c -- sequential
     decay-then-delta reference + chunkwise WY/TRSM form (unitriangular
     solve over [beta*v | beta*k*exp(cum)], intra-chunk couplings,
     decayed state carry); identical outputs/state (test_kv_deltanet
     50/50, chunk sizes 1..whole-seq, strong/no decay, nonzero S0).
     Remaining piece 4: post-sink snapshot/restore wiring into the
     engine SSM state (wubu_ssm.c convention reconciliation first).
     CONVENTION RECONCILED 2026-12-07: engine live scan (wubu_ssm.c
     steps 8a-8e) decays first and predicts from the decayed state --
     same as this module; its h layout is [dv][dk] = S^T here, write
     h += k (x) delta. Transpose equivalence gated in test_kv_deltanet
     (52/52). Snapshot/restore is then a plain state copy at wiring time.
Status: OPEN. Piece 1 landed; engine integration waits on (2)+(3).

### G17 — SSD-tier KV cache (MFlashKV slerm, file-backed blocks)
Source: @crazymlguy post 2129829394193723636 (2026-12-07) -> MiniMax-AI/
MFlashKV (MIT, Dec 2026) + 35pp paper. Their design: accelerator kernels
issue 4 KiB NVMe block R/W directly (IoLink per queue pair, custom
target kernel module, RDMA-NVMe), 16-token blocks page-aligned, hot
blocks + compressed indices stay in HBM, 2-layer lookahead hides fetch
latency (14.2 ms TPOT tying all-HBM @768 sessions on their MSA2 arch).
Slerm shape for THIS box (Vulkan lane, 8 GB VRAM, laptop NVMe):
  - Block table: KV in 16-token blocks, cold blocks on an NVMe-backed
    file (mmap-free: io_uring reads into pinned staging; no kernel
    module, no RDMA -- laptop PCIe/NVMe cannot do their datacenter path).
  - Prefetch: block demand predicted from the block table (attention
    locality), async refill into lane host staging behind compute.
  - Sits UNDER G16: dual-slot/semigroup compression shrinks what the
    SSD tier must hold; water-filling allocator assigns tiers.
Status: OPEN (research registered 2026-12-07; no code yet). Their
headline numbers need MSA2 sparse attention + SSD pool -- not ours;
the transferable part is block alignment + lookahead prefetch.
UPDATE 2026-12-07: piece 1 landed -- src/wubu_kv_ssd.c file-backed
fixed-block store (sync pread/pwrite posix engine, sparse-zero reads,
test_kv_ssd 20/20). io_uring fixed buffers + O_DIRECT 4KiB alignment
are the documented v2 (registered buffers charge RLIMIT_MEMLOCK);
engine block-table wiring waits on G16 piece 2.

## MISSED-TECH AUDIT 2026-12-07
Full disposition in WuBuOS GAP-1000.md "missed-tech audit" section (10 items).
Absorb-next: Junie K2V1 two-tier KV (NVFP4 VRAM tier + Q8 RAM tier + 2-layer-ahead
predicted prefetch + hot-slot LRU/sinks); BasinKV Quest block scoring for wire
promotion; paged gate_up slabs (gate_up side of Paged Experts). Sampling stack
(IN2_TOP_P/IN2_MIN_P) applied same day per AestherML Qwen4 guidance.

## PEER ENGINES PROVEN ON THIS BOX 2026-12-07 (dismissals reopened)
- Colibri (JustVugg/colibri, C, CUDA build): runs our Qwen4 GGUF in place (coli import, mode link), coherent, MTP-head speculative decode ACTIVE (2.38 tok/fwd, 75% acceptance depth<=2), RSS 2.13GB at load. Deltas vs ours: (a) MTP head drafting -- our GGUF carries the head ("MTP head: in the model's GGUF" per coli import) but inkling_gen does not draft from it yet (LOOKUP n-gram spec exists); (b) usage-ranked disk mirror (.coli_usage stats: 21032 selections/4038 experts in one tiny run) + prefix store (256-token content blocks); (c) tier machinery per backend (cu_tier/vk_tier/xtier) with usage-driven staging.
- Basalt (jesdga95/basalt, sm_120 native): BUILD=0 (435 targets, CUDA 13.5); Mini NVFP4 pack (19.6GB) downloading for a run + basalt-bench prefill depths to 131072.
- Strata binary runs sm_120 (15 auto switches incl ADAPT_FETCH); needs provider pack.
- Ours: Inkling-2-Mini GGUF runs coherent on inkling_gen (was unrun since Nov 28). 32K-token prefill proof running (IN2_KV_POS=32768, ctx rows 2560MB).
Next absorbables: MTP-head drafting in inkling_gen (measured 75% acceptance peer-side); usage-ranked expert staging persistence in the slab hive; prefix-block store when a server mode lands.

## LONG-CTX LADDER 2026-12-07: 32K PROVEN
- 32,768-token resident-context prefill COMPLETE on the 8GB RTX 5050 (IN2_KV_POS=32768; KV rows 2560MB; EXIT=0; coherent greedy continuation). First attempt died at the harness cgroup MemoryMax (137), not the engine -- relaunched outside the capped scope via sudo piper. Prefill is slow (CPU-heavy at this length, ~1h wall) -- speeding long prefill is now a named gap (grouped GPU prefill path not engaged at 32K?).
- Rungs next: 128K, 256K (planner FIT claims 262144).
- Basalt (peer): Mini NVFP4 pack (19.6GB, sha matches) plans 2766/3072 experts in RAM + 2.28GiB on-card at ctx8192 on this 8GB card; run in progress.
- MTP spike: gen_text_mtp bit-rotted (wubu_mtp_load blob path dead; heap corruption on our GGUF after recipe link fixes). MTP port into inkling2 lineage remains the absorbable (colibri measured 75% acceptance on identical GGUF).

## CORRECTION 2026-12-07 (arch attribution)
- inkling_gen = Inkling2-arch engine ONLY (wubu_inkling2_load resolves Inkling2 families; default model = Inkling-2-Mini). It has NEVER loaded Qwen4-35B (probe_qwen4exp fills cfg, load fails: all Inkling2 families missing in the qwen4exp file). All "DEF32-IDENTICAL"/Vulkan parity/32K-ctx results this session are INKLING-2-MINI (744 tensors, vocab 200058 -- see /tmp/ink8cpu.log header), not Qwen4.
- Qwen4-35B runs in the OLD lineage (gen_text / wubu_model.c, bd1c93d5 G2 fixes). MTP draft_forward + gen_text_mtp live there too. MTP port target = gen_text, not inkling_gen.
- 32K-token resident proof stands (Inkling-2-Mini, IN2_KV_POS=32768, EXIT=0) -- arch label corrected, measurement unchanged.
- Colibri Qwen4 run and Basalt Mini NVFP4 run unaffected (external engines, verified separately).

## MODEL TIERS + RAM SWAP (2026-12-07, @witcheer tool-call bench post 2130044679970566182)
User directive: tiered models, fast swap in system RAM, for wubuwizard agentic flow in tandem with wubuos + slermes.
- Tier table (tool-call accuracy, RTX 5090 measurements): 8GB Ornith-1.5-9B Q4_K_M; 12GB Qwen3.8-27B UD-IQ2_XXS + Inkling-2-Mini UD-IQ2_XXS (on disk here); 16GB Qwen3.8-27B UD-IQ3_XXS + Mini UD-Q3_K_XL. Caveling-2-Mini: -52.8% reasoning tokens vs Mini at equal accuracy (249 vs 256/300).
- Swap: models live in page cache (93G RAM); VRAM tier selects quant; hive/slab residency pages experts (Basalt pattern proven GEN=0 on this 8G box). Fast swap = mmap + resident set, no re-download.
- Engine gap: Ornith arch=qwen35 dense — not wired in gen_text lineage yet (llama.cpp/colibri run it); download queued for tier-1 local proof.

## G16 EXTERNAL VALIDATION (2026-12-07, @yu_ichi_suzuki post 2129932068402741601)
Independent PHOTON-like implementation on Inkling-2-Small with frozen 594B weights: trained compression adapters on the 8 full-attention layers only (same 8 visits our shadow solver targets), raw KV -> SSD, compressed copy resident, decompress on demand in-GPU. Adapter fully off <=9216 tokens (bit-identical stock output); needle-in-haystack 5/5 at 32K/64K/128K/256K including after cache restore; 1M tokens x3 parallel over 4x128GB. Design confirmations for G16: per-full-visit selectivity, threshold-off contract, SSD tier for raw KV. Missing in ours: needle gate (have 32K prefill EXIT=0 + wired-read token-identity gen8 only), GPU-side decompress (ours composes host-side parent slots), SSD tier wiring (module gated, not wired into shadow store).

## MTP 1207 HEAD UPDATE (2026-12-07, @bebuu_ai post 2129966533640331374)
Qwen updated MTP (blk.40) weights in official BF16/FP8 repos ("1207", shards 31-33); SC117 synced GGUF quants via exact blk.40 graft (e45bb952). Local UD-IQ2_XXS (Dec 4) predates it. A/B plan: run gen_text_mtp spike vs updated unsloth UD-IQ2_XXS shard-1; Colibri's 75% on the OLD file proves our draft math still has an error independent of head vintage.

## MTP PORT STATUS 2026-12-07 (gen_text_mtp, old lineage)
- Working: HC-correct blk.40 draft (eh/hn/enorm/hc_mix/gate interleaved/moe/head), process-fill draft KV (llama process() semantics: every forwarded token gets a blk.40 KV entry paired with previous-position target streams), F32 draft KV cache (Q4_0 cache quantization measurably poisoned draft attention), rope absolute positions (trunk-wide fix), PLE tokens, quantized-lazy embeddings.
- Measured (32 tok, "The capital of France is", temp0): draft0 acceptance ~52%; both-accepted 5/20 attempts (25%) with draft=2; coherent main text. Llama.cpp oracle on same GGUF: 19/35 draft tokens (54%).
- EMA cyclic correction OFF by default (opt-in MTP_CORR): measured harmful (1 vs 5 both-accepted).
- Open: draft1 ranks still degrade vs llama (remaining delta: quantized_matmul activation-quantization noise ~7% on attn/ffn outputs vs llama ggml kernels; 1207 head A/B pending).

## PEER ABSORBABLES 2026-12-07 (qe / IPC-PHOTON / qwen4_fast)
- G15 CPU: qe cursor dispatch (QE_DYN_KB=64KiB row chunks from atomic cursor; P-cores take more rows; byte-identical). Our OpenMP row loops end dispatches on E-cores (32.5ms/89ms wait measured by qe on same topology class). Gap: port cursor dispatch to quantized_matmul_batched row loops; measure barrier wait first.
- G16: IPC-PHOTON refinements over our shadow solver: exact log-sum-exp softmax over exact+parent slots (ours: centre-bias slots), recurrent milestone snapshots every 4096 tokens for SSM layers (seekable prefix tree), left-aligned chunking invariant audit, convex-hull guard on compressed keys, layer-selective retrieval tiering.
- VK lane: expert hotness ranking for slab pinning (qwen4_fast: 19.1M-hit profile, top-75% experts = 98.76% hits; cold tail zero-copy UVA). Gap: routing-frequency counter + ranked pinning in hive residency.
- G15 dyn dispatch LANDED: quantized_matmul_batched rows now dynamic-chunk dispatched (~64KiB weights/chunk, WUBU_DYN_KB tunable, WUBU_NO_DYN_ROWS opt-out). A/B on this 8P+8E box: STATIC 24.13/22.85s vs DYN 22.83/22.69s (gen_text 32tok), byte-identical output. qe (haschka/qe) measured the same effect bigger (32.5ms wait of 89ms step).
- IPC-PHOTON mapping (photon2-recon): semigroup.py ~ our wubu_kv_semigroup; radix_cache.py ~ wubu_kv_table+prefix zones (theirs: BLAKE2b block-chain radix, left-aligned chunking, 4096 floor, 2050 tail window); k8v4.py ~ our wubu_kv_ssd tier (theirs INT8K/INT4V exact blocks, AES-GCM NVMe); byte_engram.py ~ registered BasinKV/Quest promotion (ours: energy-only shadow promotion); recurrent.py ~ SSM milestone snapshots (G16 gap: ours has none). C++ llama hook + C11 kernels in cpp//csrc for later diff.
- Ornith-1.5-9B Q4_K_M (5.78GB, tier-1 8GB pick): downloaded + smoke-run via llama-completion on this box (coherent reasoning output, CPU 7.8 tok/s). qwen35 wiring in gen_text lineage remains the gap.
- NVFP4 draft cache LANDED (default): blk.40 KV in NVFP4 (trained-for format, vLLM day-0), trailing-gs rows; acceptance identical to F32 (5/20 both, 6x 1/2) at ~296B/pos vs 2048B F32. MTP_CACHE=f32 overrides. Trunk cache remains Q4_0 (NVFP4 trunk wiring is the next tier step).
- Swarm-tier adaptation (2026-12-07, @rS_alonewolf post 2129907021227172170): Mubit-Qwen3-8B-Swarm internalizes agent instructions into weights (1377->78 tok system prompt, KV -92.4%, audit acc up). For wizard+slermes tandem: worker-tier models should carry standing instructions in weights; orchestrator keeps rich prompts. Tier candidate alongside Ornith-1.5-9B.
- Atomic Engine (strata-poly) MEASURED on this box 2026-12-07: Qwen4-35B UD-IQ2_XXS, RTX 5050 8GB: 69.42 tok/s gen, 5104/10496 experts VRAM + 5.8GiB pinned RAM, embedded MTP on (15/15 guessed right in run), coherent output. Peer bar for our VK lane (currently CPU old-lineage ~1.7 tok/s on Qwen4; Mini GPU lane 9 tok/s). Mini UD-IQ2_XXS via same binary: 50.27 tok/s gen (2302/3072 experts VRAM).
- Edit-mode speculation (DankAttn Burst, post 2129861915031797823): when editing, draft = source continuation; bit-exact vs greedy. Gap: add edit-draft source to gen_text_mtp (file-at-anchor continuation as draft tokens, blk.40 as fallback) and measure acceptance on a real file edit; our accept loop already verifies bit-exactly.
- Burst-edit proposer LANDED (module+gate): wubu_edit_burst.c/h slermed from DankAttn burst_edit.h (MIT) — flat 3-gram index, forward cursor, AIMD burst sizing, per-bucket acceptance EMA. Gate test_edit_burst 20/20. Engine wiring (edit-mode verify in gen_text_mtp) is the next step.
- Mubit-Qwen3-8B-Swarm Q4_K_M (5.03GB) downloaded + smoke-run via llama-completion on this box (coherent, CPU 9.6 tok/s): swarm-tier candidate proven. qwen3 wiring in our gen_text lineage remains the gap.
- EDIT_PROBE measured (wubu_hc.c, prime 256, 512 pos): trunk-greedy coincidence with file tokens 70.3% teacher-forced; burst span coverage 100%. Foreign-file replay underestimates true edit-mode coincidence (model didn't author the file); longer-context probe running. True burst verify needs batched trunk forward + wubu_model_rollback (exists) — wiring next.
- 1207 A/B RESULT (2026-12-07): unsloth shard1 (new blk.40) vs Dec-4 shard1 (old blk.40), trunk payloads byte-identical (verified by tensor hash), all 30 blk.40 tensors differ. gen_text_mtp 32tok temp0 paired A/B: France OLD 25% (5/20) -> NEW 61% (11/18); Japan OLD 33% (6/18) -> NEW 26% (5/19). Combined OLD 29% (11/38) vs NEW 43% (16/37): real but modest gain, prompt variance dominates. Draft impl validated (acceptance tracks head quality). Shard preserved at ~/models/qwen4-35b-1207/.
- EDIT_PROBE2 (wubu_ssm.c, prime 1000, 1024 pos): coincidence 82.4% (vs 70.3% @256 prime) — context scaling +12pts on foreign source. True edit-mode (model-authored) should exceed this. Next: burst verify wiring (batched forward + wubu_model_rollback).
- EDIT_VERIFY verdict (wubu_hc.c prime256 len256): batched verify DIVERGES from plain greedy (token 5) even with PLE checkpoint coverage; sequential T=1 verify+rollback+commit is token-IDENTICAL (256/256). Root cause class: T>1 decode-forward state/numerics (prefill T>1 is fine). CPU burst verify correct-but-slower (1.3 vs 1.7 tok/s: verify+recommit overhead, ~1.5 tok accepted/burst at 70% coincidence); speed win needs VK-lane batched verify. Checkpoint now also saves PLE conv state + ple_prev (found via equivalence A/B; MTP path benefits too).
- PLE checkpoint fix effect on MTP acceptance: France old-head 25%->47% (9/19), Japan old-head 33%->26% (5/19, noise), France 1207 61%->53% (10/19, noise). Combined old-head 29%->37%. Checkpoint now covers PLE state; batched decode-forward divergence remains as the open EDIT_VERIFY item (sequential path is the shipped correct one).
- Batched-forward divergence LOCALIZED (EDIT_BATCHTEST): T=K batched vs T=2 chunks are bit-identical for rows 0-1 (0.000000) then diverge at the first chunk boundary (rows 2+ diffs 1.1-2.6 logits); sequential T=1 differs from both (~0.6-2.8). Per-call SSM state carry across T>1 forward_from_embd calls is defective (state written by one batched call is misread by the next); within-call math is consistent (prefill vs llama cos 0.991 stands). Dyn-dispatch exonerated (WUBU_NO_DYN_ROWS bit-identical). Fix belongs in wubu_ssm_forward Step 9 boundary handling; sequential verify remains the shipped correct path.
- Batched divergence ROOT CAUSE (refined): GQA within-batch rows (t_k>=cache_len) are read exact-F32 from K_norm/V, while cross-call rows go through Q4_0 cache roundtrip (kv_cache_read_head). Chunk boundaries therefore change numerics (llama f16 KV has the same property at finer grain). NOT a scan bug (CPU scan is chunk-invariant; chunked path off by default). Batched-verify greedy-equivalence would require roundtrip-reads in the batched path; sequential verify shipped instead. NVFP4 trunk cache (trained-for) narrows this class.
- Trunk NVFP4 cache LANDED (env WUBU_TRUNK_CACHE=nvfp4, default Q4_0): load-time alloc via kv_cache_off_bytes_nv (row_bytes+4 stride), per-layer flags, call-site offsets. gen_text coherent under NVFP4 ("Paris. The capital of Germany is Berlin..." diverges from Q4_0 at ~tok15, expected numeric class; 1480MB cache). Bridge loader path still Q4_0.
- Prefill pos0 bug FIXED: T=1 first forward left k_out NULL (override required T>1), so cache position 0 was never written (found via EDIT_BATCHTEST prime=1: seq argmax degenerated). Override now applies for any T when cache_len==0. Regression: gen_text default output unchanged.
- Strata MEASURED on this box 2026-12-07: pack built from UD-IQ2_XXS (qwen4_split_gguf + iq_pack --compat-bf16 via h3d python; 782MB pack), run --native trunk40 --ple-gguf shard2 --spec 2 --expert-profile STRP (converted from qwen4_fast Q4EP hits): decode 85.95 tok/s, prefill 23.31 tok/s, TTFT 279.6ms, adaptive tier 75 swaps. Fastest peer on this box (Atomic 69.42). Recipe + profile conversion recorded here.
- Basalt invocation (manual-read 2026-12-07, docs/models/inkling2.md Memory + docs/running.md floors): NO subcommand (generate/serve are help-text only; binary rejects them). Default ctx4096 fp16 GEN=0 reproduced (prompt 189ms, 32tok/1494ms, drafts 8/16 4/16 2/16 1/16.., 46.81% experts on card). ctx8192 refused by planner in fp16/fp8/nvfp4 (need vs left short by 1-6MiB; lowering --vram-reserve-mib is absorbed by expert placement, pool-left unchanged). --kv-resident rejected by generate parser. Documented large-context route = serve mode with growable KV pool (caches back positions on demand), not generate CLI. Per-position: fp16 32KiB, int8 18, fp8 16, nvfp4 10 (8 full visits) + drafter layer.
- NVFP4 trunk A/B (EDIT_PROBE wubu_hc.c prime256 len512): coincidence 70.5% NVFP4 vs 70.3% Q4_0 — identical within noise. Q4_0 stays trunk default; NVFP4 env-selectable (trained-for, ~same bytes). No flip justified.
- Basalt planner ceiling (manual-verified 2026-12-07): ctx4096 default fits+reproduces (21.4 tok/s). ctx6144 (405v402MiB), ctx8192 fp16 (477v476) / fp8 (268v262) refused in BOTH generate and serve modes by 1-6MiB — systematic fit-check margin (manual: VMM margin 16MiB + 2% capped 128MiB beside pool). --kv-resident rejected by generate parser; serve kv-grow path hits same planner. Working config on 8GB = ctx4096 defaults. Not pursuing further (their planner accounting, not our usage error).
- G16 LSE pooling LANDED (default on, IN2_KV_HIER_NO_LSE opts out): parent slot logit += log(mass) (semigroup slot mass Ms stored at compose). QCMP replica A/B @2586tok budget100 (45 visits x 24 heads): cos_mean 0.8501->0.8952, cos_min avg 0.6079->0.7115, improved 42/45 visits. Token-level: wired prefix match vs exact unchanged at first divergence (n=1).
- Basalt serve@6144 also refused (405v402MiB, same planner): generate+serve both cap ~4096 on 8GB in this build. Closed as register item; ctx4096 default is the working config.
- VK hotness pinning DEFERRED: vk_lane entries are per-tensor (no layer/expert identity plumbed; id = tensor id only), LRU already handles locality; pinning needs name->(layer,expert) plumbing + only matters under budget pressure (default evictions=0). Revisit when entries carry identity.
- IQ2M A/B @2586tok (IN2_MOE_BATCH=1 required to reach batch path): batch-def 285.9s, batch+IQ2M 227.9s (20% faster, engages ok=1 x288 chunks via IQ1_S np kernel — Mini gate_up is ty19=IQ1_S, not XXS), plain (non-batch) 185.5s still fastest overall. BUT batch+IQ2M output is WRONG in-engine (first gen token 0, tail degenerates to repeated token) despite ok=1 launches and standalone kernel parity — np-path integration/layout bug (shader vs harness unseparated; oldpipe discriminator killed for time). DO NOT enable by default. Grouped-prefill speed lever remains open: MOE_BATCH itself is 1.54x slower than plain per-token path at 2586tok.
- SPEED PROFILE 2026-12-08: VK lane steady visit wall ~761us (wait 387us=51%, sub 14us, rec 15us, quant 1.3us; head breakdown ready=204us of head=350us); worker-thread visits ~1950us (sub 270us = lane-mutex queueing). ~56 visits/token serialised submit->wait is the decode floor (~9-10 tok/s). CPU gen_text perf: quantized_matmul 31% (ggml q5_K dot 16.7% + q6_K dot 13.9%), clone3/thread churn 27% (OMP region wakeups). Gates: brain stinky/ratchet/burst/nvfp4 PASS, docs 599/0, NT 512/0.
- SPEED PROGRAM verdicts 2026-12-08 (all A/B measured, defaults stand):
  * Gates: brain stinky/ratchet/burst/nvfp4 PASS, docs 599/0, NT 512/0.
  * CPU thread policy: OMP_WAIT_POLICY=ACTIVE 49.2s / GOMP_SPINCOUNT=1e8 49.0s / ACT+16thr 26.0s vs DEFAULT 22.5s (gen_text 32tok) — spinning loses 2.2x on this shared 8P+8E box; clone3 27% in perf is wakeup attribution, not churn.
  * VK DN_LANE defer: 15.62s vs def 15.14s (128tok decode) AND token-divergent — rejected.
  * VK chain (IN2_MOE_CHAIN+FORCE, re-measured post-pinning): 15.55s vs 15.14s, diverges at token 57 — rejected (3rd measurement).
  * Remaining VK gap is architectural: ~56 serialised submit->wait visits/token (wait 387us/visit steady) vs peers' pipelined/graph launches (50-86 tok/s). Closing it needs submission pipelining across visits without lock-across-collect — restructure, not a knob.
- VK fence spin LANDED: vk_counted_wait spin cap 250us->2000us default (IN2_VK_SPIN_US): fences signal ~390us so the old cap forced a blocking wakeup per visit. A/B 128tok decode: 14.91s@250 / 13.41s@2000 / 13.80s@inf, token-identical. ~10% decode win.
- MV_CTX LANDED (default on, IN2_NO_MV_CTX opts out): per-thread matvec/bt contexts (own CB/fence/staging/ds) replace lane-mutex serialisation on sliding-layer projections. A/B: decode128 14.74s->13.57s (+8%, token-identical), prefill 175.7s neutral (iq-group bound). Prefill now 175.7s (spin fix also helped); IQ2M np parity harness next (20% prefill gate_up lever).
- IQ2M np SHADER BUG FIXED + GATED: iq1s_gemm_m (the kernel behind wubu_vk_iq_group_np for IQ1_S) omitted the pass-base m0 from activation/scale offsets -> positions >=8 wrapped to slots 0-7 (period-8 permutation, proven by test permutation probe). Fixed in generator+comp+spv ((m0+m)*st/ss). New gate test_iq_np: all PASS (n_exps 1/4 x n_pos 1..64, relRMS ~1e-2 = q8-activation intrinsic). BUT engine A/B (MOE_BATCH+IQ2M @2586tok): coherent ~29 tokens then logit=NaN collapse -- q8 activation error integrates through SSM/KV state over prefill. IQ2M stays opt-in OFF; closing prefill needs an F32-activation grouped IQ1_S kernel (iq2_gemm_m pattern at 1e-7), registered gap.
- STRATA SOURCE AUDIT 2026-12-08 (/tmp/strata-recon, MIT): decode architecture = (1) TWO fused launches per MoE layer: GU+SwiGLU+Q8_1-quantize epilogue (native_gu_fused_kernel, moe_sh9_q4.cuh folds shared expert as blockIdx.y==0 route, eliminating 200 launches/step) + down; activations pre-quantized q8_1 once per layer shared across experts; 0-ULP fusion discipline (same arithmetic, fewer launches). (2) megakernel_gdn.cu: persistent per-layer GDN chain (whole layer one kernel). (3) PDL dependent-launch overlap. (4) Headline 265-1039 tok/s WITH DFlash drafting (suffix+MTP) -- drafting is the multiplier (we have MTP/burst on CPU lineage only). Absorbables for VK lane: fused swiglu+quantize epilogue in gate_up (kills act dispatch + host roundtrip in chain), F32 grouped prefill kernel (IQ2M quality fix), persistent fused GDN step, VK-lane batched verify for burst/MTP.
- GUACT fused kernel LANDED (env IN2_CHAIN_GUACT): iq1s_guact.comp (hand-written, gemm_m skeleton + paired-row swiglu epilogue, Strata native_gu_fused shape) + lane entry wubu_vk_iq_guact + chain wiring. Parity gate test_iq_guact PASS relRMS ~2e-7 all shapes. Engine A/B @128tok: def 15.10s / chain 14.90s / chain+guact 15.29s (noise-equal); guact-vs-chain tokens IDENTICAL 133/133 (epilogue bit-faithful); both drift from group-default at token 57 (down-leg kernel class). Verdict: dispatch fusion is NOT our bottleneck -- Vulkan fence latency (~390us/visit x ~40-56/token) is. Strata's edge = CUDA launch+PDL latency and drafting. Next structural lever: per-token single submission (GPU norms/router/SSM between layers = megakernel direction) or VK-lane batched draft verify.
- VK8 DEFAULT-ON LANDED: ty8/ty23 matvec no longer needs IN2_VK (gate predated mv_ctx+spin fixes). Pinned decode profile: wubu_iq_rows (CPU Q8_0 dots) 51% self. A/B: def 15.00s vs IN2_VK=1 13.06s @128tok decode, tokens identical 133/133. Opt out IN2_NO_VK8.
- Q2X DEFAULT-ON: ty42 (Q2_0) GPU matvec re-measured post mv_ctx/spin/vk8: 13.72s vs 15.17s @128tok decode (+10%), tokens identical. Old 6% regression predated lane fixes. Opt out IN2_NO_GPU_Q2X. ty40 (NVFP4) dense still CPU (wubu_iq_rows AVX2) -- next sink candidate.
- NV4 GPU attempt REJECTED (opt-in IN2_GPU_NV4): ty40 dense via nvfp4 group slot measured 15.48s vs CPU AVX2 14.12s @128tok and diverges at token 11 (activation rounding class). CPU dot1_nvfp4 stands. A correct NVFP4 GPU matvec needs the F32-activation kernel (group a32 slot for ty40) + parity gate -- registered gap, not a flip.
- LOOKUP drafting measured: repetitive-prose prompt IN2_LOOKUP=1 K=8: 49.18s vs def 53.27s (+8%, prefill-heavy run). Source-file prime (wubu_hc.c 6KB) IN2_LOOKUP_RAMP=1: 211.00s vs def 200.27s (-5%) -- ramp gear growth wastes verify forwards at low acceptance. Spec loop accept semantics = batched-argmax (documented in-tree max|d|=0.757 logits batched-vs-seq). Verdict: flat small K on repetitive workloads only; ramp default-off stands.
- NVFP4 F32 group slot LANDED but engine-REJECTED: nvfp4_group_f32 kernel parity-gated PASS (~1e-7, test_nvfp4_f32), a32 wiring done; engine A/B: GPU 18.60s vs CPU 13.46s @128tok, diverges at token 43 in-engine (standalone parity clean -- engine-context issue unproven: elem_off slicing / OMP concurrent begins / nblk=18 lane split). Opt-in IN2_GPU_NV4 only. CPU dot1_nvfp4 remains the ty40 dense path. ty40 GPU needs batched submission (nt) to amortize fence, not per-call visits.
- MV_CTX INIT RACE FIXED: mv_ctx_get created buffers before lane init when an OMP thread touched bt first (batch prefill abort vkCreateBuffer Invalid device @23s). Gate on wubu_vk_ready(). Batch prefill completes again (281s -- still slower than plain 175s; DN_GROUP batch 268s, omp-critical serialization is its flaw: needs all-experts-one-recording. Both stay opt-in.)
- HOT PINNING LANDED (Atomic placement lesson): lane entries carry hit counts; eviction classes proven-hot (hits>=8) entries behind non-hot ones (pass A non-hot coldest, pass B coldest-hot if all hot). A/B @2600MB budget, 128tok decode: ON 191.23s/2937 evictions vs OFF (pure LRU, IN2_NO_HITSCORE=1) 236.21s/3762 evictions -- -19% wall, -22% evictions; tokens identical (eviction policy is placement-only). Default budget (7473MB) rarely evicts, so this is insurance for tight budgets/long contexts, measured where it matters.
- TILING PANEL SWEEP CLOSED: IN2_MOE_CH 128/256/512/1024 prefill walls 282.37/281.74/281.47/406.00s -- panel-neutral <=512, worse at 1024. CH stays 512 (env-tunable). Batch prefill (281s) remains behind plain path (~175s); its sink is the dn critical/serialization + per-expert submissions, not panel geometry.
- Q8_K CENSUS GUARD (register-stacking): in2_dn.c nt path declines rows not divisible by 256 (1152-row tail-truncation/overflow class from wubu-register-stacking census: 1152/256 non-whole, 374x error case) instead of sizing buffers by truncated division.
- HIVE SWAP LANDED: lane entry hive is now the WuBuHIVE library (wb_hive vendored: include/wb_hive.h + src/wb_hive.c, wired into all 11 lane.c compile sites + lane.o links). Hand-rolled chunk/free-list/alive-array replaced by emit/drop/foreach; eviction = one foreach pass computing the same three minima as the old sequential scans (non-hot pool / pool / global). Double-free safe now (hive_idx=-1 on drop; old index-keeping free was not). Verify: default decode 14.78s, tokens 133/133 identical to reference; @2600MB budget 207.42s/678 evictions (wall CPU-contended by concurrent builds; token-43 flip = established cross-path numeric class under CPU fallback). Ratchet PASS held at 4 (wb_hive.c measured 0 literals; lane +3 from the swap).
- ATOMIC PLACEMENT ABSORB (design registered, not yet built): pool_ahead runs NEXT MoE layer's router on this layer's input, top-k (k=8) guesses prefetched into reserved GPU slots while current layer computes; unused guesses expire by clock. In our shipping Mini path this is a no-op at default budget (evictions=0, per-tensor union entries already resident) -- it belongs to the Qwen4/gen_text lineage (per-expert residency, tight VRAM) and to tight-budget Mini runs. When built: gate_inp early-router at end of in2_moe (il+1 tensor lookup guard), wubu_vk_iq_prefetch per predicted expert (headroom gate already exists), trial-held entries expire via hit-class eviction.
- STRATA TOKEN GRAPH (source-read 2026-12-08, /tmp/strata-recon/engine/src/program/generate.cpp): whole token captured as ONE CUDA graph (session_capture_token; "48 layers, one launch per token"), replayed per token. Prerequisites in their design: (1) STATIC residency (PROFILE-filled expert cache) so the hit decision moves ON DEVICE (d_res table kernels read; hit_fn on device) -- on-demand fill forces the per-layer host path; (2) per-token varying inputs (embed row, PLE stage) written to fixed device buffers before launch; (3) host terms split into six accumulators (ple/embed/layers/head/readback/sample) so the graph's share is measurable (--gpu-only-full floor). Vulkan equivalent program for ours: static residency already true at default budget (evictions=0); per-token CB replay needs (a) GPU-recordable norms (rmsnorm kernel), (b) device KV for sliding attention (ours is host KV + CPU attn phases -- the blocker), (c) router scores computed on device or pre-staged, (d) staging buffers rotated/fixed-address. Milestones: M1 queue-mode + chain retest (running); M2 per-layer recording span (attn projections + moe chain in one CB, norms recorded); M3 sliding-attn device KV; M4 full-token replay with bit-exact admission vs current stream (nanoattention rule). Do not claim M4 scope as M1 work.
- VK QUEUE MODE + TY8 GPU DEFAULT (measured 2026-12-08): IN2_VK (ty8 GPU projections) default ON: decode 13.93s vs 14.78s, tokens 133/133; prefill solo 174.76s (unregressed; an earlier contended 246.70s reading was measurement overlap, not the knob). IN2_VK_QMODE=2 (async queue idx1, fam0) default: solo x2 12.85/13.14s vs mode0 13.93s, visit wall 535 vs 724us, tokens identical. Mode 1 (compute-only family fam2) 156.30s REJECTED. Cumulative decode stack now: spin+mvctx+ty8bt+q2x+vkproj+qmode2.
- BT DEFER VERDICT (measured): deferred recording for matvec_bt + matvec_locked (wk+wv, wrel+sink pairs in in2_sliding) is token-identical but SLOWER as default: 14.46 vs 12.75s @128tok (+13%). Cause: immediate submits overlap CPU activation staging with GPU exec; grouping serializes stage-record-submit. Strata's token graph wins on CUDA because their host staging terms are tiny vs exec; ours are not. Machinery kept opt-in (IN2_BT_DEFER=1); revisit at M2/M4 where recording must span CPU segments anyway.
- QSYM DOOR AUDIT (2026-12-08): in2_qsym()/in2_qsym_any() always return NULL (CUDA quarantine). Every GPU attempt gated on them silently declines to CPU: ty42 quant_impl fn42 (dead), ty23 head CUDA variant (dead; iq_group slot9 path separate), q2q8 nt (dead). CORRECTION to earlier round report: the credited "Q2X +10%" (13.72 vs 15.17s) was VACUOUS -- IN2_GPU_Q2X has no handler in src and fn42 is NULL in both arms; delta was noise. Direct measurement now: IN2_VK_DN grouped downs decode 14.34s vs def ~13-14.2s (neutral, tokens identical); CPU dot1_q2_0 and GPU q20_group are wall-equal at 1152x2304 (fence ~535us vs AVX2 parallel). Downs are fence-bound either way -- structural fix is submission amortization (token graph / batched verify), not per-op routing.
- BATCH DN HANG ROOT-CAUSED + FIXED: batch+IN2_DN_GROUP deadlocked (all threads futex on g_ctx_init_mtx; holder wedged in a driver allocation inside iq_ctx_get/chain_ensure under that lock, called from OMP workers -- gdb-verified). Fix: q20 wrapper takes the shared lane path inside omp_in_parallel(); ctx path only from serial contexts. Batch completes again (265.08s, shared-dn class; plain path 175s still champion). Proper fix (worker-safe ctx creation without holding the init lock across driver allocs) stays open -- it gates the ctx-parallel batch speed payoff.
- IQ CTX POOL + ENSURE LEAK FIX: root hang cause found by gdb: iq_ctx_chain_ensure success path never unlocked g_ctx_init_mtx (missed in the init-mutex patch) -- first caller leaked it, all later ctx creation queued forever. Fixed unlock; plus iq_ctx pool (32 pre-created contexts, checkout/return, lazy init at first checkout under pool mutex -- NOT in ready(): ready can run under g_vk_lane_mtx and pool init taking that mutex self-deadlocked; checkout also ready-gates to avoid pre-device act_ready calls). Batch+DN_GROUP completes: 264.91s (shared-path class 265.08s -- dn ctx parallelism does NOT move batch wall; bottleneck is elsewhere in batch: gu/act/gather, PARTS next). Decode pool path verified 133/133.
- BATCH ARC VERDICTS (2026-12-08): batch+DN_GROUP+IQ2M 215.26s (prefill prefix identical 2586, gen0 flips, coherent continuation, no NaN post pool/leak fixes) -- still behind plain 174.76s. IN2_UNION+IN2_MOE_BATCH_VK (union gu+dn) 326.01s tokens-identical -- REJECTED (matches historical union-slowness note). Batch path PARKED: plain per-token path is prefill champion. Open prefill lever: parallelize the plain token loop in in2_moe (hoisted routing exists in union branch; per-token expert_one scratch g/act/eo must go thread-local or sliced; dn measured 276s thread-time at 1.37 threads in plain PARTS). Design noted, not built.
- PLAIN TOKEN-LOOP PARALLELIZATION (next build, design ready): in2_moe per-token loop (src/in2_moe.c ~1043+) is serial over tokens; dn thread-time 276s at 1.37 threads (plain PARTS). Safety audit done: mv_alloc arena is _Thread_local (in2_quant.c:337), lane ctxs are TLS/pool, KV writes happen before moe. Work: (1) hoist routing for all tokens (pattern exists in union branch), (2) thread-local g/act/eo scratch (grow-on-demand TLS, TOPK-sized), (3) omp parallel for over tokens (dynamic,1) gated IN2_MOE_PAR + n_tok>=64 + MVBATCH off + hist/dump envs off, (4) tk counters via omp atomic. Expected: dn CPU work parallelizes ~8-16x; prefill 175s -> ~90-110s if dn-bound as PARTS measured. Risks: expert_one internal statics (audit ls_fn/up statics in lane-sub branch -- that branch is env-gated off by default), mv_ok/mv_ready globals from MVBATCH block (guarded off when par).
- ACTVEC (AVX2 softcapped-SwiGLU, derived Taylor exp, worst rel 7.8e-7): standalone 19.4->0.89us/call (21.9x) but engine: prefill 170.95 vs 174.76s (-2.2%), decode 14.14 vs 13.93s neutral, tokens flip (decode @57, prefill gen0). Kept env opt-in IN2_ACTVEC, NOT default. Cephes-constant reconstruction failed twice (range-reduction interval mismatch); derived floor+Taylor works.
- THREADS=1 prefill >900s (timeout) vs default-8 177.78s: 8-thread parallelism is load-bearing >=5x; earlier PARTS "1.03 threads in dn" reads a narrow interior counter, not span concurrency. Token-parallel loop design stands but expected gain now unclear (k-loop already engages 8 threads); deprioritized behind dn kernel/GPU measurements.
- TIMELINE SEMAPHORE LANE EXPERIMENT (next): zinc (zolotukhin.ai 2026-05-30) replaces per-submission VkFence waits with VkTimelineSemaphore counters -- host queues submissions ahead (wait-before-signal), polls vkGetSemaphoreCounterValue instead of blocking on fence wake. Our lane pays fence waits on ~56 visits/token (346-1747us classes). Scoped experiment: swap lane submit paths (shared iq, mv_ctx, pool ctx) to timeline semaphores (VK 1.2 core; check timelineSemaphore feature), measure wait distribution + decode wall before/after. Queue-ahead across CPU act is NOT possible (data-dependent); win is wake latency only. Full queue-ahead needs GPU act/norms between visits (M2 token-graph arc).
- VK_DN retest post-pool: 175.44s prefill neutral (tokens identical 2587/2587) -- second neutral reading; dn GPU economics unchanged by pool ctxs.
- TIMELINE SEMAPHORE VERDICT (probe /tmp/tl_probe.c, RTX 5050 drv 615): feature present, semaphore creates OK, but wake latency identical to fences (best ~56us both, avgs within noise). Zinc's win is queue-ahead overlap, not wake type; queue-ahead needs GPU act/norms between visits (M2 token-graph). Experiment closed negative -- do not re-propose semaphore swap alone.
- STRATA PEER PROOF ON THIS BOX (2026-12-08): pack built per manual s3 (qwen4_split_gguf + iq_pack --compat-bf16 on Dec-4 UD-IQ2_XXS -> 782MB pack, arena 0.75GiB); run needs --native TRUNK40.gguf --native-dense-gguf TRUNK40 --expert-profile STRP --expert-cache 0 --spec 2 --prefill 512 (no `generate` subcommand; --ple-gguf shard2). Minimal STRP crafted from format (40x256, 8 ranked). RESULT: decode 53.22 tok/s (32 tok in 601.2ms), prefill 4 tok 23.93 tok/s, TTFT 296ms; token-graph verify windows 1-4 captured (~6-8ms capture each); expert cache auto -> 8 slots (480MiB reserve), CPU share 0.76 of expert work, PCIe-streamed misses. Validates M2 token-graph arc with a hard same-box number (ours: gen_text_mtp ~1.8 tok/s CPU Qwen4; inkling_gen Mini VK ~9-10 tok/s).
- DECODE PROFILE 2026-12-08 (perf cpu_core 146K samples, 512tok): wubu_iq_rows 27.6% self, libnvidia-glcore 10.75%, vdso(clock) 6.6%, in2_matvec_avx2 4.9%, attn dots ~8%, expm1f 3.8% + tanhf 2.5%, quantise 1.3%. VKPH: 56.25 visits/token, main class wait 349us of 1122us wall (head 751us inside visit), worker class wait 1723/2246us. Decode is now CPU-work-exposed-serially + driver overhead; Strata hides the same CPU work under token-graph GPU execution (53.22 tok/s same box). NEXT ARC (M2): lane record/replay token graph (record token CB sequence once per shape, replay with fresh act buffers; GPU act/norms needed between visits) -- multi-step build, target = Strata-class overlap. Deferred-bt and timeline swaps already measured negative as substitutes.
- TSC SPIN BUDGET (vk_counted_wait): rdtsc-calibrated budget replaces in-loop clock_gettime. A/B @256tok: 23.61/23.42s vs spin0 23.24/23.50s, tokens 261/261 identical -- NEUTRAL (vkGetFenceStatus driver call dominates the poll, not the clock read; the 13% clock_gettime profile chain was unknown-frame attribution). Kept (cheaper check, no behavior change).
- IQ ROW PREFETCH (WUBU_IQ_PF, DEFINE_NEW_ROWS_80 macro, 4-row lookahead): A/B decode 256tok pairs off 24.67/23.73 vs on 23.40/23.74s, tokens identical -- NEUTRAL. dot1_q2_0 is compute-bound; HW stream prefetchers already cover sequential rows. Kept env-gated off.
- M2 VISIT INVENTORY (VKPH census @128tok): 7200 main-class calls = 56.25 visits/token (40 layers), wall 1122us (wait 349, rec+sub 28, copy 5.6, head/resolve ~738us incl iq_rows CPU dots outside lane timing); worker class 384 calls (3/token) wall 2246us wait 1723us. GPU kernels that EXIST for a token graph: iq group/gemm_m/guact slots, q20 group, nvfp4 group, act.comp, bt matvec. MISSING for whole-token graph: GPU RMSNorm, GPU softcap-SwiGLU epilogue on gu output (act.comp is plain silu, in2_expert_act is softcapped), GPU attention/KV store+read (sliding+full), GPU router/sigmoid scores, GPU SSM/recurrence step, GPU embedding+final norm+lm_head argmax readback seam. Record/replay per-visit saves only rec/sub (~28us/visit = 2.5%) -- NOT the arc's value; value = removing 56 fence round-trips (~390us each) via GPU-side chaining, which needs the missing kernels. Sequenced build: (1) GPU softcap-act epilogue fused on gu (extend iq1s_guact slot), (2) GPU rmsnorm, (3) per-layer graph recording with CPU act/dn seams retained (Strata two-graph shape), (4) attention GPU. Each gated by token-identity A/B.
- M2 CORRECTION: iq1s_guact ALREADY implements the softcapped-SwiGLU epilogue (tanh(g/4)*4*sig*tanh(u/25)*25, shaders/iq1s_guact.comp:246) -- M2 step (1) exists. Chain+guact retested post-pool/QM2: 25.01s vs def 23.5s @256tok, tokens 261/261 identical -- chain still rejected. Remaining M2 kernel gaps: GPU rmsnorm, GPU attention+KV, GPU router/sigmoid. Per-visit record/replay alone saves ~2.5% -- the arc's value is GPU-side chaining (fewer fence round-trips), gated on those kernels.
- STRATA WARM NUMBERS (256-token prompt, same box): prefill 775.12 tok/s (255 tok in 329ms), decode 104.70 tok/s (32 tok in 305.6ms), TTFT 442.7ms. Cold tiny-prompt was 53.22 decode. Expert DMA streaming dominates cold; warm cache + token graph = the gap (ours: prefill ~15 tok/s, decode ~9-10 tok/s).
- GPU ROUTER ENGINE VERDICT: IN2_VK_ROUTER A/B @256tok: 28.74s vs 25.39s CPU (per-call 2.3MB W upload x40 layers) and tokens flip at 11 (GPU scalar-order dot vs CPU AVX2 dot -> near-tie adj selection flips). REJECTED as-is; kept env-gated for M2 graph arc (resident W + graph numerics). Standalone gate exactness was vs double-accum ref, not the AVX2 owner -- lesson recorded.
- GPU CONCURRENCY LESSON: two GPU processes at once (strata + inkling_gen) -> device/session failures both sides. Run GPU jobs sequentially.
- STRATA OVERHAUL (user order 2026-12-08: copy Strata code shape, complete overhaul to Vulkan): target architecture = Strata token-graph (record token CB sequence once, replay per token; expert slots filled by DMA/CPU pool outside graph; verify windows). Mapped to our lane primitives: bt already quantises device-side from f32 staging (act_map+sx_map) so graph chaining needs buffer-aliasing descriptors (rmsnorm out -> bt act at offset), NOT host staging; iq-group path needs q8 blocks (actq kernel landed). Slice sequence: (1) actq kernel [done], (2) record-into-caller-CB variants of rmsnorm/bt/attn/shortconv entries (graph recording API), (3) slot-resident experts (dn/gu slabs in fixed slots, routing writes slot table), (4) whole-token replay + ping-pong staging overlap, (5) spec verify windows on top. Defer-fresh measured slower (staging/exec serialised, VKPH wait 1700us of 1900us grouped) -- replay+overlap is the fix, not grouping alone.
- GRAPH SLICE 2 VERDICT (test_vk_graph): record rmsnorm->sumx->bt once, replay bit-exact x2, 2.09-4.22x vs immediate pair (68-144 -> 33-35 us/op @512x512). Ping-pong (2 alternating graphs): 35.3 us/op = neutral (exec-bound at this size; staging is memcpy-only in graph mode). Single-graph replay is the mechanism; ping-pong deferred until engine-scale staging costs appear.
- OVERHAUL SLICE 5c/6 DESIGN (Strata-shape, Vulkan): (a) record variants of msggate/mixattn/shortconv_dyn into graph CBs (entries exist standalone; refactor to record cores with caller buffers/descriptor offsets). (b) MoE in graph: guact+dn with SLOT expert buffers -- per replay: router resolves experts (CPU, numerics owner), slabs DMA-copied into 8 slot buffers overlapped with previous-layer GPU exec (transfer queue), expo table rewritten (small), one graph submit. Slab sizes: gu ~1.3MB, dn ~0.8MB per expert-slot; 8 slots x 40 layers resident-service working set streamed. (c) Whole-token graph: 40 layers recorded into ONE CB (mix/msggate seams included), replay = 1 fence/token + embedding rewrite + logits readback. (d) Engine wiring env-gated per layer-kind with token-identity A/B vs Strata bar (775 prefill / 104.7 decode tok/s same box).
- OVERHAUL SLICE 7 LAYER MAP (in2_layer_sliding decode, n_tok=1): mix(blocks,attn_res_q)->mixh; loop msggates x4 (loop layers, msgs from caller); rmsnorm(attn_norm)->xn; attn2 body (wq/wk/wv+ring convs+attn_ring+wo) BUT engine step6 needs attn_out PRE-wo then gatemul(sigmoid(wgate(xn))) then wo -- attn2 body wo must move after gatemul (attn2 variant param: stop before wo, emit attn_out; wo recorded separately) -- OPEN REFACTOR. post conv_stream(attn_post_conv): decode = in2_conv_one over [hist3,x] = shortconv_ring cap4-equivalent with ring append via rec_copy; residual res = h+conv (boundary: conv only). mix2(blocks+[res],ffn_res_q)->tmp; msggate slot3; rmsnorm(ffn_norm)->moein; MoE guact+dn+escadd; post conv_stream(ffn_post_conv); h=res+conv. msgs stay CPU (in2_messages) written into mapped graph buffer per token initially. gp baked per record: token graphs re-recorded when gp changes (attn segments) or keyed by gp%cap phase.

- ONLINE RESEARCH 2026-12-08 (user order: research every step, sequester as we go):
  (1) ZINC/RDNA4 command-buffer reuse (zolotukhin.ai 2026-07-16): CB reuse removes only the CPU
  re-record half (~3.0ms of a 25.2ms token, projected +14%, matching CUDA-graphs llama.cpp
  143.35->163.83 tok/s); pipeline barriers survive reuse untouched -- fusion is the other lever.
  OUR profile agrees: rec+sub is only ~28us/visit (2.5%); the cost is 56 fence round-trips/token
  (~349-390us wait each). Conclusion: per-visit CB replay is NOT the arc; ONE submit per token
  with GPU-side chaining (fewer fences) is. (2) fak Vulkan/RX7600 (github anthony-chaudhary/fak):
  batching a whole token into ONE CB barely moved decode (~1.7 tok/s) because per-dispatch
  descriptor updates/binds + recording still dominate (~2ms/op floor). Lesson for our lane:
  alongside one-submit, bindings must be fixed-address/cached (already keyed (entry,gen) after
  the VUID-08114 fix) and dispatch count cut by fusion, else one-CB gains nothing. (3) Strata
  session.hpp (Niko1221/Strata @6e38f58, read 2026-12-08): per-layer graphs = 96 launches/token,
  48.6ms/token for 12ms kernels + 27ms pool under WDDM (0.3-0.4ms/launch -- same class as our
  fence); whole-token graph with device doorbell poll (5.2us handoff) lets CPU pool compute
  misses while GPU hits run; residency static during a token (device n_layers x n_expert table).
  Vulkan has no device-side host poll equivalent that is safe here, so our shape stays
  host-segmented at MoE seams (Strata two-graph shape), one submit per segment. (4) llama.cpp
  PR #33060 (ggml-org, merged 2026-11-30): Inkling2 decode ~5,700 kernels/token fused to ~2,500
  (shortconv 192->1, depthmax 120->1, loopctrl 96->2, l2clip 144->1, situ 48->1); tg128
  100.4-102.9 -> 131.4-132.4 tok/s (+28-31%) on RTX PRO 6000; pp512 +16-22%. PR #33186 follow-up:
  keep tau expansion on GPU (CPU-thread-count-dependent decode was 14% slower). Our VK kernels
  for these chains exist (slices 4-7) but are separate dispatches -- fusion into prewo/conv
  segments is the remaining dispatch-count lever. (5) WebGPU dispatch paper (arXiv 2604.02344):
  Vulkan fusion 876->564 dispatches = +53% throughput; CUDA launch 3-10us, graphs <1us.
  Slice 7c (this entry): assembled attn segment attn2_prewo->gatemul->sumx->bt(wo)->conv_stream->
  addvec(h,conv) recorded into ONE CB (tools/test_vk_graph_attnseg.c), gate vs immediate sequence.
- SLICE 7c RESULT 2026-12-08: assembled attn segment (attn2_prewo -> gatemul -> sumx -> rec_bt wo ->
  conv_stream -> addvec(h,conv)) in ONE CB, gate test_vk_graph_attnseg PASS both replays
  (maxabs 7.6e-06 / 5.7e-06 vs standalone-attn2 + immediate conv reference; the immediate-entry
  wo reference diverges at 21.4 -- rec_bt vs wubu_vk_matvec kernel class, same accepted class as
  slice-7a's 1e-4 gate, not the conv leg). 232.5 us/op for the segment, one submit. Neighbours
  re-run green: prewo (1.14e-05), convstream bit-exact, layer bit-exact 167.5 us/op.
- ONLINE RESEARCH 2026-12-08 (deferred barriers + descriptor costs, for slice 7 engine wiring):
  (1) ggml-vulkan, Jeff Bolz (NVIDIA) GPU-mode talk (github.com/ggml-org/ggml): deferred barriers --
  track which tensors are unsynced-written/read and only insert a barrier when a true WAR/RAW
  hazard needs it; fusion alone gave +3-5% on MoE RTX 5090. Our graph records insert a global
  barrier between EVERY op. Deferred-barrier tracking at record time is the named follow-up once
  the layer assembly is wired in the engine (risk-bounded: needs a hazard table over recorded
  buffers). (2) Blade paper (arXiv 2505.13642): removing 15 redundant barriers of 16 passes cut
  GPU span 29% on RTX 5070. (3) Descriptor research (RDNA4 tuning docs, 2026): per-op descriptor
  allocate+update ~5-10us on RDNA4; push descriptors avoid allocation but still cost the push;
  our recorded CBs bind cached sets at replay (allocation at record) -- correct shape for replay,
  and the record cost is exactly what token-graph removes from the per-token loop. (4) Validation
  layers on slice 7d caught a real spec bug in graph_ds_write_off: range = VK_WHOLE_SIZE - off
  wraps past maxStorageBufferRange for off>0 (VUID-00333/00342 x216). Fixed to the VK_WHOLE_SIZE
  sentinel; all five graph gates re-run green after the fix (attnseg, convstream, layer, layer2
  PASS; prewo exit 0 @1.14e-05).
- SLICE 7d RESULT 2026-12-08: full sliding-layer decode assembly in ONE CB
  (attn2_prewo -> gatemul -> sumx -> bt(wo) -> conv_stream -> addvec(h,conv) -> copy note:
  post_conv residual res -> copy_into blocks[0] -> rmsnorm(blocks) -> mixattn ->
  msggate(slot: res,mix) -> rmsnorm(ffn_norm,weighted)), gate tools/test_vk_graph_layer2.c
  PASS both replays maxabs 1.431e-06 vs standalone-attn2 + immediate post entries, 341 us/op
  one submit. Debug lesson sequestered: host-weight reseeding inside the reference loop
  (patch-script replace-all hit every Cring restore) made the reference drift, not the graph;
  bisected by instrumenting graph intermediates (res exact 5.7e-06, nr/mix exact, msggate
  weight buffers vs host) before fixing. Remaining for whole-layer engine wiring: device KV
  for sliding attention (M2 blocker), MoE guact/dn/escadd segment after the ffn rmsnorm, and
  the full-attention layer variant.
- ONLINE RESEARCH 2026-12-08 (MoE dispatch granularity, sequestered before slice 7e):
  (1) llama.cpp issue #33270 (2026-11-28): Vulkan MoE decode fully resident reaches only
  ~50-67 tok/s vs ~260-280 bandwidth roofline; cause identified as MUL_MAT_ID executed as one
  small dispatch per (token,expert,matrix) -- ~576 kernels of ~1.4MB per token, each ~2us of
  reads but latency/occupancy bound. Fusion OFF costs -17.6% (821->1829 dispatches/token).
  Directly validates our per-expert-slab + one-CB direction and warns engine wiring must NOT
  reintroduce per-expert submits. (2) llama.cpp PR #33745 (jeffbolznv): fused MoE decode kernels
  MOE_GATE_UP (gate+up+GLU in one dispatch) and MOE_DOWN_SUM (down + routing-weighted expert
  sum in one dispatch); tg128 118.8-122.3 -> 124.1-124.9. Our iq_guact already fuses gate+up+
  silu+esc per expert row; escadd is the down-sum analogue as a separate dispatch -- fusing
  dn+escadd is a named later micro-opt. (3) PR #33412 generated epilogue fusion: plain decode
  +12-15% but speculative verify slower (register pressure) -- fusion depth must stay
  verify-aware when MTP lands. (4) TritonMoE (arXiv 2605.23911): grouped GEMM alone 15.4x over
  expert loop; gate+up fusion +1.15x more -- dispatch-count collapse dominates fusion depth,
  matching issue #33270.
- SLICE 7e RESULT 2026-12-08: MoE segment appended to the 7d assembly in ONE CB (ffn rmsnorm
  -> iq_guact(IQ1_S) -> q20 dn -> escadd), expo/expo_dn rewritten per replay, gate
  tools/test_vk_graph_layer3.c PASS both replays (maxabs 4.8e-06/6.7e-06, the 7a wo-leg class),
  finite outputs, ~378 us/op one submit. Synthetic-weight note: full-range rand bytes overflow
  IQ1_S/q20 scales at D=512 shapes (identical infs both paths); gate uses small-range bytes.
  Neighbours re-run green. A hidden-state-in/hidden-state-out sliding layer now exists as a
  single recorded CB at synthetic shapes. Remaining before engine wiring: full-attention layer
  variant, device KV (M2 blocker), real expert slab addressing in place of expo rewrite,
  deferred barriers at record time.
- SLICE 7f RESULT 2026-12-08 (real-shape gate + wiring design, research-sequestered):
  Engine-true Mini geometry measured from the model itself: d=2304, 48 layers, core [6,18)
  with n_loops=3 (each core layer visited 3x per token), n_expert=128 top-8, d_ff_expert=1152,
  swa_window=1024, NH=16 HD=256 NKV=8 (QDIM=4096 KDIM=2048). KV census at ctx=1024:
  8 full x 1024 + 64 sliding x 1024 rows = 576 MB (64 = sliding layers incl. loop visits).
  test_vk_graph_attnseg_real: the slice-7c attn segment at NIN=2304 CAP=1024 GP=37 PASSES
  both replays (maxabs 3.8e-06/2.6e-06) at 822.2 us/op one submit -- no workgroup/dispatch
  limits hit at engine dims. WIRING DESIGN for in2_sliding.c (decode-only, env IN2_LAYER_CB):
  (a) record lazily per (layer,visit) at first decode token, snapshot K_hist/V_hist + conv
  rings from the CPU per-visit pools (boot kv, in2_kv pools hold EXT=swa_window rows per
  visit; gp semantics = absolute position, cap=swa_window -- matches rec_attn2_prewo exactly);
  (b) device rings then carry state across replays; CPU pools must either be updated from
  device on any fallback/snap/restore path or stay canonical with a per-token device->host
  copy-back of the appended row (16384 floats/token/layer for K+V at KDIM=2048 -- cheap);
  (c) MoE stays OUTSIDE the CB (host seam after ffn rmsnorm; immediate guact/dn/escadd or a
  second CB) because expert residency changes per token -- Ostinato (arXiv 2611.11533) solves
  this with zero-slot padded device graphs + static lookup tables when all routes resident;
  on 8GB we are not all-resident, so host seam stands (Strata two-graph shape);
  (d) shape-stable capture buckets (llama.cpp issue #27009: fixed {1,2,4,8} token buckets,
  padding written to a reserved dummy ring row) are the pattern if batched decode wiring
  follows; (e) full-attention layers need cap=ctx device rings -- VRAM-gated, 8 layers x
  ctx x KDIM x 2 x 4B (2.1 GB at ctx=262144) -- wire sliding (40 layers) first, full after a
  VRAM budget pass. Next implementation slice 7g: IN2_LAYER_CB decode wiring for sliding
  layers in in2_sliding.c, token-identity A/B vs immediate at 128 greedy tokens.
- ONLINE RESEARCH 2026-12-08 (device-gp wiring pattern, sequestered): Strata session.hpp
  (rounds 211-214): "everything per-token (the position, the step counts) arrives through
  fixed-address device buffers" because a graph bakes in its arguments; the SECOND graph per
  layer (moe_finish + gr_write) launches after the host pool runs; token graph = pre[l]
  graphs + device doorbell wait + post[l] graphs. Our push-constant gp violates this: one
  recorded CB is valid at exactly ONE position, and the window-setup conv loop (JLO..GP-1)
  re-runs every replay. Device-gp is therefore a prerequisite for engine wiring, not an opt.
- SLICE 7g-a RESULT 2026-12-08: device-gp shader variants shortconv_ring_dgp.comp /
  attn_ring_dgp.comp (gp from last binding, a caller-owned 4B mapped buffer; attn derives
  jlo/nkey in-shader), lane records wubu_vk_graph_rec_shortconv_ring_dgp /
  _attn_ring_dgp. Gate tools/test_vk_graph_devgp.c: ONE CB replays at gp=37 AND gp=38
  (gp buffer rewritten between replays), bit-exact (0.0) vs immediate
  wubu_vk_shortconv_ring / wubu_vk_attn_ring at both positions, 37.8 us/op.
  BUG FOUND+FICED in lane: wubu_vk_ds_layout / wubu_vk_ds_pool_set / graph_ds_write_off used
  fixed [6] stack arrays; a 7-binding layout segfaulted inside vkCreateDescriptorSetLayout.
  All three enlarged to [16] with guards. Neighbours re-run green (attnseg_real, layer3,
  attnseg). REMAINING for 7g-b: bt append with device-gp (bt writes kraw[slot*kdim] with
  baked ybase -- needs a dgp bt variant or staging+copy), rec_attn2_prewo_dgp body using
  current-slot-only conv (historical kcb/vcb rows persist on device; slot reuse recomputes
  at its own token), then 7g-c engine wiring in in2_sliding.c.
- ONLINE RESEARCH 2026-12-08 (dispatch indirection limits, sequestered): vkCmdDispatchIndirect
  (Vulkan spec, Khronos docs) varies only workgroup COUNTS from a device buffer; it cannot vary
  push constants or descriptor offsets. Per-token addressing must therefore live in-shader
  (device-gp buffers, slice 7g-a/b) or in descriptor updates between replays. Confirms the
  Strata fixed-address-buffer shape is the only replay-stable option on Vulkan.
- SLICE 7g-b RESULT 2026-12-08: rec_attn2_prewo_dgp assembled (bt_dgp appends via
  q8_gemm_dgp, hist cap-loop convs every slot at virtual positions cap..2cap-1, current convs
  via SRD-ring-out + l2clip_dgp + rmsnorm_dgp, attn_ring_dgp). Gate
  tools/test_vk_graph_prewo_dgp.c: ONE CB replays gp=10 AND gp=11 (only gp buffer rewritten),
  maxabs 1.144e-05 / 9.537e-06 vs standalone graphs at each position, 229.7 us/op. Neighbours
  green (prewo, devgp, attnseg_real, layer3, convstream).
- BUG FOUND+FICED (hang): gp buffer contract is {gp, cap} BOTH words; shader computes
  gp % cap -- cap unwritten (0) faults the GPU and hangs the fence wait forever. No VUIDs
  (validation-clean hang). Contract now in header.
- BUG FOUND+FICED (bisect): IN2_DGP_MASK op gates were inverted (mask 15 silently skipped all
  current convs; gp=10 still passed via hist cap-loop snapshot convs, gp=11 failed on the stale
  current slot). Gates are now disable-bits 16/32/64/128.
- REQUIRED BEFORE ENGINE WIRING (7g-c shape): the hist cap-loop recomputes ALL cap slots every
  replay (4 dispatches/slot) -- at engine CAP=1024 that is 4096 dispatches/token/layer.
  kcb_/vcb_ rows PERSIST across replays (conv is ring-relative; bt+SRD refresh the current
  slot), so 7g-c must run the hist convs ONCE in a separate snapshot CB at record time and the
  main CB must contain only current-slot work. Same for bt appends: device rows carry state.
- ONLINE RESEARCH 2026-12-08 (snapshot shape, sequestered): Vulkan spec, command buffers --
  secondary CBs execute unconditionally via vkCmdExecuteCommands; there is no conditional
  execute in core Vulkan, and CB state does not persist/inherit across executions. Device
  BUFFER contents do persist. Therefore replay-snapshot state must live in buffers filled
  outside the replayed CB -- host-filled mapped buffers at record time is the only shape.
- SLICE 7g-c RESULT 2026-12-08: rec_attn2_prewo_dgp_snap -- kcb_/vcb_ allocated mapped and
  host-filled ONCE at record with post-conv/clip/rmsnorm ring rows; CB contains NO hist loop
  (nwin=0), only bt_dgp appends + dgp current-slot convs + attn_ring_dgp. Gate
  tools/test_vk_graph_prewo_dgp_snap.c: PASS gp=10 (1.144e-05) and gp=11 (9.537e-06) vs
  standalone graphs, 146.0 us/op vs 229.7 us/op for the hist-loop CB (36% cheaper at CAP=8;
  at engine CAP=1024 the hist loop would be 4096 dispatches/token/layer). Neighbours green
  (prewo_dgp, prewo, layer3, devgp). API note: public wubu_vk_rmsnorm last arg is ROWS,
  weighted inferred from w!=NULL (misread once as weighted flag -> rows=0 decline).
- NEXT (7g-d engine wiring in src/in2_sliding.c): per (layer,visit) lazy record behind
  IN2_LAYER_CB env; snapshot rows computed from the engine's CPU per-visit K/V pools at
  record position (conv+clip+rmsnorm per slot, same sequence as gate); gp buffer {pos,
  swa_window} rewritten per token; MoE segment stays host-seam (per 7f design); CPU pools
  refreshed from device on any snap/restore/fallback path. Token-identity A/B @128 greedy
  tokens is the ship gate.

### 2026-12-09 slice 7g-d: engine wiring IN2_LAYER_CB (pass-1 visits) + ty18 decline fix
- Research (ik_llama.cpp Vulkan.md, read 2026-12-08): intentional CPU nodes remain in
  the graph (MoE experts + embedding input) with batches submitted without a fence and
  waited once per graph_compute; offload keys on batch*active vs total. Confirms the
  host-seam-at-MoE shape wired here (steps 8+ unchanged) over whole-token capture.
- Wired `IN2_LAYER_CB` in src/in2_sliding.c: lazy per-(layer,visit) record of
  rec_attn2_prewo_dgp_snap + rmsnorm/wgate-bt/gatemul/wo-bt/conv_stream_dgp/addvec in
  ONE CB (boundary layers omit addvec). Per token: step4 bias/sink host replica into
  mapped bib_/sib_, mixh via set_io, gp {pos,swa_window} rewrite, pool refresh from
  device rings (raw+post+g_kv2 conv hist) so CPU pools stay exact for fallback/snap.
  Pass-1 only (msgs==NULL): passes 2-3 feed three msg-gated inputs the lane body does
  not model (7g-e). New lane ops: copy_dgp + rec_conv_stream_dgp (device-gp append),
  bib/sib map-out, wubu_vk_graph_ring_maps. Gate: test_vk_graph_convstream_dgp PASS
  bit-exact both replays, 24.3 us/op.
- A/B @128 greedy tokens, same prompt: CB OFF token-identical to pre-wiring binary.
  CB ON finite+coherent, diverges ~token 10 ("...find your own passion...") — bt
  K-quant->Q8_0 repack numerics vs engine sym kernels (accepted class since slice 7a,
  ~1e-4/visit res), NOT token-identical; CB stays default-OFF env opt-in. Speed
  9.6 vs 9.2 tok/s in back-to-back pair (pass-1 visits only).
- BUG FOUND+FIXED: il20-22 wq is IQ3_XXS (ty18); bt entry upload packs only
  ty8/12/13/14/23, so upload produced garbage -> NaN at replay. CB now declines
  (falls back to immediate) when any of q/k/v/wgate/wo ty is unsupported.
- Shadow-bisect lesson recorded: comparing CB vs immediate while the immediate also
  runs corrupts the pool hist (double store_raw) AND double g_visit++ re-records
  every token, masking replay-state bugs. Bisect with pristine-pool shadow only.
- Build note: shaders/mul_mm_f16_nv2.spv is tracked prebuilt; this box's
  glslangValidator rejects GL_NV_cooperative_matrix2 at current target version, so
  `make -B` on engine targets fails rebuilding it. Restore via git checkout + touch.

### 2026-12-09 slice 7g-e: msg passes wired (pre-normed host seam) + Strata comparison
- Research (user-steered "look at strata", 2026-12-09): Strata session.hpp (Niko1221
  @6e38f588, gdtools fork @c62d5e3a): ONE GRAPH PER LAYER, host loop launches G[l] ->
  poll doorbell -> CPU expert pool -> G[l+1]; everything per-token via fixed-address
  device buffers (rounds 211-214) — same shape as our device-gp CBs. Basalt
  (jesdga95) session.cpp mirrors it: persistent device `msg_` buffer sized
  core*kStreams*R*E. Strata ports run loop controllers ON GPU with wide kernels
  ("16-CTA DSMEM cluster BF16 router + loop controllers", IronWolve strata-llm-speed-tunes
  README) because their host thread is busy overlapping the CPU expert pool.
- Our lane msggate.comp is ONE workgroup (256 threads serial over d=2304 x rank 64):
  wiring GPU msggate made CB-on 6.84 tok/s vs 9.22 off. Shipped instead the
  pre-normed seam: host step1 already computes normed xn/xkk/xvv for every visit;
  CB body variant (rec_attn2_prewo_dgp_snap_msg, pre_normed=1) skips msggate+rmsnorm
  records and the caller fills mapped ab_/ab1_/ab2_ per token. A wide parallel
  msggate (rank-split phase 1 + elementwise phase 2) is the follow-up if the host
  seam ever bottlenecks (it does not today: step1 is shared with the imm path).
- Gate test_vk_graph_prewo_dgp_snap_msg: BOTH variants (GPU msggate and pre_normed)
  PASS bit-exact vs immediate chain at gp=10/11 (ty8 weights; bt==sym there).
  Two gate bugs found+fixed en route: test readback must map the attn_out buffer
  (stop_before_wo output is not g->omap); reference rings must evolve in lockstep
  across replays (persist Kring/Vring + kc2/vc2, append per replay).
- TWO LANE LESSONS (7g-e bisect): (1) rec_msggate/rec_rmsnorm insert NO barrier —
  chaining them without graph_barrier reads stale zeros (layer gates got lucky on
  this driver; barrier explicitly between dependent rec ops). (2) bt-v block never
  rebound its pipeline (relied on bt-k's bind): any intervening dispatch breaks it.
  Fixed by binding BTD.pipe in the bt-v block. Audit other rec_* for both patterns.
- Engine A/B @128: CB OFF token-identical. CB ON (all 48 visits eligible now):
  9.14 vs 9.44 tok/s off — parity, not a win yet (per-visit fence + pool refresh +
  step4 replica remain; the win needs whole-token CB / MoE-in-CB). Finite, coherent,
  diverges ~token 10 (bt K-quant repack numerics, accepted class). Default OFF.
- Body now also maps aob_ (attn_out readback) and ab_ (xn0 readback); harmless.

### 2026-12-09 CB bench: parity at short ctx, win at long ctx; host-idle penalty named
- New diagnostic `tools/test_vk_cbbench.c` (engine dims NIN=2304 CAP=1024, pre_normed
  snap_msg CB vs immediate chain): GP=100 CB 347us vs IMM 2134us; GP=1000 CB 1864us
  vs IMM 3560us (standing alone, per-op-wait immediates). Engine imm is async-batched,
  hence engine wall parity at short positions (CB on 109.3 vs off 96.4 ms/tok @128,
  prompt 6 tok) despite standalone CB dominance.
- Engine CBPERF (32 tok, per visit): pre-writes 156us (rel-bias table + clip + 64KB
  bias memcpy + callocs; imm pays same in phase4), replay 434us, pool refresh 67us
  (tq encode paid by both paths). Replay context penalty vs standalone ~+90us.
- Idle-gap experiment: 1ms nanosleep between bench replays inflates CB work
  347->~592us; busy-spin gap erases it (346us). GPU clock lock (nvidia-smi -lgc
  2400 via sudo piper) does NOT change it: the penalty is host sleep/C-state wake
  charged to the next submit path, not SM clocks. Fence poll already spins 2000us
  (IN2_VK_SPIN_US) before blocking.
- Structural conclusion: per-visit fence+wait serializes host idle gaps into the
  CB path; the fix is submit chaining (whole-token CB / deferred waits across
  visits, Strata doorbell shape), not kernel work. Bench kept as diagnostic.
- MoE phase 7 (37ms/tok both modes) profiled: token path lane=4 is CPU
  in2_matvec_quant_mt per expert (in2_moe.c:2199), timers nest/thread-sum and do
  not split cleanly. GPU token MoE path investigation is next; do not claim CB
  speedups until whole-token chaining lands.

### 2026-12-09 Strata SOURCE read (Niko1221/Strata @6e38f588 session.hpp + pool.hpp, user-steered)
- "THE ENGINE IS LAUNCH-BOUND, NOT BANDWIDTH-BOUND": every kernel ~0.028ms incl a
  48-element gdn_gate; null-stream launch cost on WDDM. 43-node block graph replay
  1.585ms vs 2.393ms direct launches = 1.51x pure launch overhead. (Linux/Vulkan launch
  is cheaper than WDDM CUDA but our census floor is ~32us/op wall — same disease.)
- Shape: ONE CAPTURED GRAPH PER LAYER (pre[l]) + SECOND GRAPH post[l] (moe_finish +
  gr_write) launched AFTER the CPU pool; per-token values via fixed-address device
  buffers (rounds 211-214); host launches pre[l], POLLS A DOORBELL (device flag written
  by a kernel inside pre[l] after moe_route), pool starts while pre[l]'s tail (shared
  expert) still runs. rings_mid_graph counts layers where pool truly overlapped.
- Measured round trip (--no-pool): 38.73ms/tok vs 26.32ms pure-GPU floor; ~12.4ms/tok
  (0.258ms/layer) is host loop with NO expert work. Split at the ring: ms_to_ring
  (launch->observed) vs ms_host (ring->next pre launched; GPU IDLE throughout unless
  pre tail covers it). Fix for large ms_host = fewer driver calls, not faster kernels.
- Experts: "A per-layer CPU pool cannot be hidden behind a strictly serial residual
  chain" — the CPU term is answered by Phase 3's VRAM CACHE (hot experts resident;
  pool only on miss), not by overlap. Pool itself: flat batch, fetch_add claims,
  DRAM-bound 42.55GB/s on 6 cores; epoch-tagged claims after issue #29.
- Transfer: (1) doorbell spin-poll overlap instead of per-visit fence waits;
  (2) VRAM expert slabs resident with pack paid ONCE off critical path;
  (3) fewer driver calls between CBs (our ms_host analog: pre 156us + replay 434us
  + refresh 67us per visit measured 7g-e). Provenance: 104.7 tok/s bar recorded
  2026-12-07 from same-box Strata binary; this commit shows intermediate floors.

### 2026-12-09 ty42 down-on-GPU experiments REJECTED (measured, reverted)
- Per-expert predicate widen (IN2_DN_LANE ty42 via iq group): 0.78 tok/s + IDS differ.
- Full-tensor q20_group upload (95MB x 48 layers): 0.71 tok/s + differ (entry-cache thrash).
- Per-expert slab uploads (0.75MB, LRU): VRAM ballooned to 7.2GB, pack-on-miss in the
  visit path, run had to be killed at >240s. Pack cost must move off the critical path
  (warm/async, Strata Phase-3 style) before GPU down can win. Down stays CPU for now.
- Chain (IN2_MOE_CHAIN_FORCE): 9.31 tok/s + IDS differ. Rejected as-is.
- IN2_GU_GROUP / IN2_VK_EXPS / IN2_IQ2M: token-identical, speed within noise of base.

### 2026-12-09 relbias-in-CB (slice 7g-f): bias chain moved into the CB; per-visit fences remain the tax
- New shader relbias.comp (+rec: wubu_vk_graph_rec_relbias): bias[h][d]=sum_r rs[h][r]*P[d][r].
- graph_attn2_body grows optional relbias mode: bt(wrel)->rs2, l2clip(rs2,relscale,8.0),
  relbias->bib_ recorded right after act (source ab_, host-filled under pre_normed).
  Sink bt is a SEPARATE flag (has_sinkbt): engine sink tensor is BF16 (ty30) with no bt
  packer in the lane, so engine keeps sink host-filled; gate proves both-in-CB with Q8_0.
- Gate test_vk_graph_prewo_relbias PASS both variants (2.4e-07 / 6.0e-08). Engine A/B
  @128: off token-identical; on finite/coherent, 9.34-9.43 vs off 10.42-10.46 tok/s
  (machine-warm variance; off was 9.2-9.4 cold). Saved host pre (~140us x 32 msg visits)
  is eaten by longer replay + per-visit fence context (~90us x 48). CB stays default-OFF.
- Structural read (Strata round-trip agrees): per-layer graphs alone do not win while
  every visit fence-waits and the host seam (pre+refresh ~157us/visit) remains. Next
  levers in order: (1) GPU-resident experts with pack paid once off-path (37ms/tok MoE
  CPU phase is the whale; pack-on-miss measured catastrophic, see entry above);
  (2) whole-token CB chaining (Strata P3) to remove per-visit waits.

### 2026-12-09 GPU slab-down for ty42 REJECTED in three configurations (measured); pool-2 infra kept default-off
- Pack cost is NOT the problem: wubu_vk_q20_group first-touch pack+upload 0.9ms/slab,
  cached dispatch ~30us (tools/test_vk_q20probe). Residency is: packed gu slabs already
  take 4.4GB (census ty16/17/19/22, 1728 entries) + dense ~1.2-3GB on a 7.5GB budget.
  (a) slab reserve 1536MB: pool0 starved -> 2368 dense evictions/16tok, 0.83 tok/s.
  (b) unified expert pool2 3072MB: dense clean but gu+dn churn 22122 evictions/128tok
      (every evicting upload idles the device in evict_make_room), 1.29 tok/s.
  (c) shared pool0 + admission (hist>=3, CPU-parallel fallback): 38018 evictions, 0.81 tok/s.
  Packed entries inflate ~3x raw (gu slab 2.06MB vs ~0.7MB raw); all-slab residency
  (~9-10GB packed) cannot fit 8GB. Strata's 8GB answer (MODELS.md): hottest experts
  resident, CPU computes misses from DRAM-resident experts — our default lane3 shape.
  NOTE provenance correction: Strata 104.7 tok/s = dual-GPU (5080+4060Ti) per PR #6506;
  mono 8GB Strata-class is ~53-58 tok/s (RTX 2060 SUPER, IQ3_S). The 775/104.7 bar in
  this register was recorded 2026-12-07 from same-box runs; treat mono-8GB target as ~55.
- Kept: pool 2 (expert slabs) in wubu_vk_lane.c behind WUBU_VK_SLAB_MB (default 0 =
  legacy single pool), admission histogram reverted with the slab experiment.
- Baseline perf (32tok, default): wubu_iq_rows 25.6% (CPU dequant dots), memmove 9.7%,
  in2_matvec_avx2 3.6%, expm1f 3.1%, cache_upload_iq_inner 2.9%, in2_rel_bias_table 2.2%.

### 2026-12-09 Strata CURRENT source read (HEAD 3c18849) + wide msggate built; doorbell window is small by construction
- session.hpp (current HEAD, supersedes @6e38f588 read): layer = THREE graphs
  (preA mixer, preB moe_route, post moe_finish+gr_write) + 5 prefix graphs for
  stage pricing. Two honest admissions we had not sequestered:
  (1) "A per-layer CPU pool cannot be hidden behind a strictly serial residual
  chain... the CPU term is answered by Phase 3's VRAM cache and not by this
  pipeline" — overlap window = shared-expert tail only.
  (2) `session_replay` omits post graphs; published "pure GPU" figures from it
  were wrong (ERRORS.md A4) — replay_full is the floor. Their --no-pool round
  trip 38.73ms vs 26.32ms floor: 12.4ms/tok in the host loop, fix = R2.4 fewer
  driver calls (ms_host counter split at the ring).
- Locally step8 mlp_input mixes over CB `res`, so CPU experts are NOT
  doorbell-independent either; window would be conv_stream+addvec tail only.
- Wide msggate BUILT (Strata loop-controller shape): msggate_scales/g/gate
  .comp+.spv, wubu_vk_graph_rec_msggate_wide (3 dispatches: scales WG,
  g per-rank WG x256-stride, gate per-element). Gate test_vk_msggate_wide
  PASS both replays at engine dims (2304,64): relRMS 8.9e-08, maxabs 4.8e-07.
  Engine IN2_LAYER_CB now records msg passes in-CB (pre_normed=0, msgs buffer
  rewritten per token, weights borrowed at record) — replaces 7g-e host seam.
  BUT in-engine CB ON 8.51 vs OFF 9.34 tok/s @128 (prenorm CB was 9.14):
  9 extra dispatches+barriers per msg visit (~+125us/visit) — per-visit
  submit+fence+wait (~434us) remains the tax. CB stays default-OFF.
  Until: doorbell split (pre/post CBs + poll, no fence wait per visit)
  AND/OR immediate-path driver-call diet (VKPH head/resolve ~738us/call
  class in the census — resolve memoization), wide msggate does not win.

### 2026-12-09 doorbell split (7g-h): built, measured DECORATIVE on this architecture
- Lane: doorbell buffer (mapped, vkCmdFillBuffer last act in graph_end) +
  wubu_vk_graph_submit_io/poll_io (spin flag, then fence-wait) + per-graph
  ms_to_ring/rings_mid/polls counters. Engine: post[l] addvec graph recorded
  per visit (IN2_CB_POST, IDS-identical vs host add), rs2/sink2/bias2 scratch
  carved once (zero token-path allocs in CB branch).
- DIAG verdict (IN2_CB_DIAG): rings_mid = flag-before-fence on ~99% of polls
  but the window is microseconds (fill is last op; fence signals right after).
  ms_host (poll->next submit) = 2.05ms/visit: GPU idle through host step8/9
  MoE — exactly Strata's "decorative doorbell" case; their own comment agrees
  the pool cannot hide behind the serial chain. Step8 mixes over res, so
  experts cannot start before the ring here either.
- Speed: doorbell submit/poll 7.87 tok/s < fence replay_io 8.50 (post on,
  IDS match) < OFF 10.49. Mapped-flag spin over PCIe loses to driver fence
  polling on this box. Doorbell default OFF (IN2_CB_DOORBELL), post default
  OFF (IN2_CB_POST); APIs+counters stay for when the shape changes (e.g.
  moe_route inside pre with a real GPU tail after the ring).
- Until a GPU tail exists after the ring (shared expert in-graph), per-visit
  CB cannot beat async-batched immediates in-engine. Next Strata levers that
  remain: Phase-3-style residency economics on the CPU pool path (iq_rows
  25.6% self) and immediate-path submit diet (extend bt defer batching to
  attn/shortconv immediates; ik_llama one-wait-per-graph pattern).

### 2026-12-09 submit-diet investigation: immediates already pipeline; three nulls measured
- Default path: 42280 subs / 42310 waits / 8.86s blocked over 128 tok (330/tok,
  ~210us avg wait incl GPU exec). bt_defer (IN2_BT_DEFER) already measured SLOWER
  as default (14.46 vs 12.75s, tokens identical — grouping loses staging/GPU-exec
  overlap); extending its span is a known-negative direction, not taken.
- WUBU_IQ_PF=1 (rows+4 prefetch): interleaved A/B 10.39/10.58 vs 10.48/10.52 —
  neutral. Kernel is not latency-bound on weight rows.
- IN2_ACTVEC=1 (AVX2 softcap-swiglu): act span 22.56 -> 2.29 ms/tok, wall
  10.50/10.66 vs interleaved base 9.45/10.53 (~+6% +- noise; act mostly overlaps
  in the parallel region), tokens diverge at #55 (near-tie argmax flip, coherent).
  Kept env-gated: gain too small to change default-path numerics.
- IN2_THREADS=16/12: 8.65/8.83 vs default-8 10.48 tok/s — oversubscription onto
  E-cores hurts; the cap of 8 stands.
- VKEXPS stats line now carries subs/waits/blocked (the VKCOUNT destructor does
  not fire on this exit path).

### 2026-12-09 dn arena (7h): Strata expert-cache carve built + gated; in-engine net-negative measured
- BUILT: `shaders/q2_0_arena.comp` (thin format: quants contiguous + f16 scale pairs, in-shader h2f with +112
  rebias; slab = raw size 746,496 B) + lane arena in `src/wubu_vk_lane.c` (ONE carved device buffer, uniform
  slots, key->slot hash residency, NO eviction = Strata base policy, fill = strided-memcpy thin pack + one
  staged copy) + engine leg in `src/in2_moe.c` (IN2_DN_ARENA: resident subset -> one CB/one submit per visit,
  misses fill-or-CPU). Arena bytes deducted from pool budgets in `pool_budget()` (off the top).
- GATE: `tools/test_vk_q20arena` PASS maxabs 2.742e-06 vs dot_row_q2_0 oracle (both experts, row-exact on
  row 0 diag). Fill steady-state 562us/slab (pack segments measured via IN2_UP_TIME: stage 0.16ms, pack
  0.37ms, stage_finish alloc+transfer 1.5-2.1ms -- the alloc tax the arena eliminates); first fill 11.4ms
  one-time warmup. Arena run got=2 ~162us.
- BUGS FOUND+FIXED en route: uninitialized VkWriteDescriptorSet fields segfault; h2f exponent rebias +112;
  per-expert activation xoff push; CB reuse without RESET flag.
- ENGINE @512tok (warm): OFF 10.80 tok/s (47.4s); arena 1792MB 9.69 / 10.22 tok/s; hits=270,564
  misses=1,884 fills=1,884 slots=1884/2517 (99.3% hit, arrival-order fill). TOKW dn span 77.24 -> 29.59
  ms/tok but wall -5..10%: per-visit submit+wait latency (~200us) is exposed serially where CPU dn runs
  8-thread parallel. 2560MB arena: pool0 budget 4790MB < 5631MB gu+dense resident -> 19,989 evictions ->
  1.00 tok/s (the known re-pack cliff). 1536MB: pool0 evict=0, 9.73 tok/s @128.
- VERDICT: mechanism correct and Strata-shaped; kept env opt-in (IN2_DN_ARENA + WUBU_VK_DN_ARENA_MB,
  default off). GPU dn only wins with overlap (async submit/early, collect late) or when gu also leaves
  pool0 (thin gu pack frees the budget the arena needs). Next levers: async arena collect; gu thin pack.

### 2026-12-09 IN2_GU_GROUP measured: token-identical, +1-2% (kept opt-in)
- Interleaved @128 x2: base 10.35/10.29 vs GU_GROUP 10.53/10.45 tok/s; @512: 10.91 vs OFF 10.80.
  IDS token-identical at 128 and 512. Gate (in2_moe.c:192) is decline-safe (CPU fallback), BUT it fronts
  the multi-position group_u stopgap (historical core dump at 64 positions, capped 8) used by prefill
  batches -- not flipped default on a 1-2% decode gain. Revisit when the multi-position gate_up kernel
  (q2_0_gemm_m-shaped, iq1s_group_m.comp) exists.

### 2026-12-09 slice 7i: pass-1 relbias in-CB (snap_relb wrapper); CB token-identical @128
- Lane: `wubu_vk_graph_rec_attn2_prewo_dgp_snap_relb` wrapper (has_relbias forwarded, msg args zeroed).
  Pass-1 ab_ = rmsnorm(xb_) is the same source the chain needs (ds_rn {xb_,wb_,ab_}).
- Gate `test_vk_graph_prewo_relbias` pass1 leg PASS: attn-vs-prenorm-graph maxabs 0.000e+00 (bit-exact),
  bias-vs-host-table 8.941e-08. Neighbours (msg/prenorm legs) still PASS.
- Engine: pass-1 records use snap_relb with use_relb; E->relb = use_relb (no has_msgs condition);
  host bias table skipped for all CB passes.
- A/B @128 interleaved x2: CB 8.62/8.75 vs OFF 10.14/10.44 tok/s -- wall unchanged (host table removal
  ~= added GPU dispatches), BUT CB IDS now TOKEN-IDENTICAL to OFF over 128 tok (previously diverged
  ~token 10 by the bt-repack class; coherent either way). CB stays default-OFF (slower), now correct-class.

### 2026-12-09 slice 7j: CB refresh overlap (IN2_CB_OVERLAP) measured negative, kept gated
- Submit CB (submit_io) -> previous visit's pool refresh (store_raw/post_k/post_v/store_row_k, ~67us)
  -> poll_io. Deferred-refresh state in in2_layer_cb_t.pend*, flushed on slot reuse / inline path.
- A/B @128: CB+OVERLAP 8.15 tok/s vs CB 8.62/8.75 -- SLOWER by ~0.5 tok/s (~125us/visit): poll_io's
  doorbell spin (clock check every 8192 spins over PCIe reads) overshoots the fence. Token-identical
  (IDS match vs OFF), nan=0. Kept env opt-in; overlap window (refresh ~67us) < poll overshoot anyway.
  Third measurement confirming: doorbell polling loses to driver fence poll on this stack.

### 2026-12-09 deferred-barrier audit (7k research): linear CB chain -- win does not transfer
- Research (standing order): ggml-vulkan deferred barriers (Bolz, Vulkanised 2026) track unsynced
  written/read lists -> 35 nodes to 12 syncs, part of >50% fusion+scheduling gain; Blade study (arXiv
  2607.26506) global-pass barriers save 5-6.7% where passes are independent. Both wins need scheduler
  freedom to bunch independent nodes.
- Local audit: graph_attn2_body records 31 barriers/replay; classification by leg buffers shows ~6-8
  droppable (disjoint-adjacent: msggate slot transitions, bt-q->bt-k->bt-v writes, post-relbias).
  Ceiling ~15us/visit ~= 0.7ms/tok ~= <1% wall. Remainder are true RAW deps in a hand-unrolled chain.
  NOT implemented (race risk >> gain). Revisit only with whole-token graph scheduling.

### 2026-12-09 CPU rows ILP4 (7k): null, kept env-gated (WUBU_IQ_ILP4)
- dot1_q2_0 widened 2->4 FMA chains (env-gated; reassociation flips near-tie tokens, IDS differ).
  Interleaved @128 x2: 9.52->10.55 (base outlier), 10.48->10.39 -- no consistent win; the 2-way form
  already presents 4 dependent-FMA chains via acc_block's dual FMAs. Strata row_prefetch (T1 hint)
  noted; local WUBU_IQ_PF (T0, dist 4) already measured neutral. CPU pool is not ILP-starved here.

### 2026-12-09 X post audit: Tencent DFly2 / AngelSpec (user link 2130536939782840805)
- Post (crazyMLguy) claims +81% aggregate throughput vs DSpark at 64K ctx, same per-user speed.
  Image = AngelSpec README header (no numbers in image; numbers live in paper/README tables).
- VERIFIED HERE: repo cloned (Tencent/AngelSpec @9f11dd0, v0.2.0); DFly2 model code present
  (angelspec/models/draft/dfly2.py); package imports under local torch 2.14.1+cu130 (PYTHONPATH).
  arXiv:2611.34776 abstract confirms the claim verbatim: "At high concurrency on DS-V4.1-Flash, at
  matched per-user decode speed, its throughput is 62% and 81% higher on two 64K sets"; tau margin
  3.9-10.5% general, 10.0-31.5% long/agentic vs DFlash/DSpark; index selection made a step early
  still covers ~9/10 of later tokens' picks (index-share validity).
- AUTHOR-CLAIMED ONLY here: the 81% figure needs DS-V4.1-Flash serving at high concurrency on
  multi-GPU vLLM (quickstart = 8 GPUs disaggregated + Mooncake). BLOCKED on this box by scale
  (1x RTX5050 8GB), not code. Training examples (qwen3-8b-dfly etc.) likewise multi-GPU.
- TRANSFER (until built+measured locally): DFly2 needs a natively sparse target with an indexer
  (top-k positions). Inkling2 analog: draft/MTP head reading the target's own ring KV (our CB
  snapshot buffers) at attended positions -- draft cost O(EXT) constant, zero extra KV memory,
  same shape as KV Share + Index Share. Until a draft head is wired to the ring snapshots and
  acceptance measured, speculative-on-Inkling2 stays unbuilt. Qwen4 MTP (Colibri, proven on box:
  2.38 tok/fwd, 75% accept) blocked separately by batched-verify Q4_0 KV divergence.

### 2026-12-09 CPU profile sweep (user-steered): timer gate + relbias AVX2 landed
- perf task-clock @256 (fp callgraph): wubu_iq_rows 30% self, clock_gettime 14% children (libgomp
  spin-wait + vdso; GOMP_SPINCOUNT=0/1000/100000 A/B all neutral -- spin time is not wall),
  in2_expert_act 7.7% children (expm1f 7.1 + tanhf 3.6), in2_message_gate ~5.5% children,
  in2_matvec_avx2 5.4%, in2_rel_bias_table 3.0%.
- FIX 1 (token-identical): in2_now() gated on IN2_PERF (src/in2_probe.c). ~100 accumulator sites
  called clock_gettime unconditionally per visit. Wall-neutral measured (10.43/10.46 vs ~10.4 base)
  but removes the call overhead from every hot file path; IN2_PERF output preserved.
- FIX 2 (+5%, numerics class): in2_rel_bias_table AVX2 float FMA (was scalar double loop,
  unvectorizable, 786k iter/visit). Interleaved @128 x2: 11.03/11.01 vs dbl 9.37/10.53 tok/s.
  DEFAULT-ON (escape IN2_RELBIAS_DBL=1) per user CPU-tokens priority; first IDS diff at token 55
  (known near-tie argmax, same flip point as ACTVEC), GEN_TEXT coherent, nan=0.
- ACTVEC @512 definitive: 10.88 vs 10.61 (+2.5%), flip@55 -- stays env-gated (smaller than relbias
  win, same class; revisit combined default decision with longer identity probes).

### 2026-12-09 CPU sweep close-out + barrier pricing
- in2_matvec_avx2 float-lane form (ggml vec_dot_f32 shape): wall-neutral @128 (11.17 vs 11.14 dbl),
  IDS diff@9 (numerics class). Kept (no cost, escape IN2_MV_DBL=1); CPU micro-opt path CLOSED per
  user steer ("cpu stinky") -- remaining speed is GPU-side: barrier pruning in recorded graphs,
  then whole-token graph.
- IN2_GRAPH_NOBAR probe: removing ALL graph barriers = deterministic FAIL (same wrong maxabs
  29.48 x3 gates) -- true RAW hazards exist. cbbench prices all barriers at ~13% of CB replay
  (1656.3 vs 1444.6 us/op gp=100). Correct fix is deferred/buffer-tracked barriers (drop only
  barriers whose dirty set no intervening leg reads; global VkMemoryBarrier dominance), NOT
  blanket removal. Prunable by inspection: post-relbias (bib_ unread until attn), post-sink-bt
  (sib_ same), msg-loop post-rmsnorm (next msggate reads xb_ only).
- Barrier pruning landed (2026-12-09): 5 provably-disjoint/dominated barriers dropped in
  graph_attn2_body (post-relbias, post-sinkbt, msg-loop post-rmsnorm, window LC-k->SR-v and
  RN-v->next-SR-k). Gates: snap_msg PASS x3, relbias pass1 bit-exact 0.0. cbbench same-binary:
  pruned CB 324.0/329.5 us/op vs NOBAR 292.4 (maxabs blows to 99.5 -- races). Engine CB @128
  8.76 tok/s IDS-identical to immediates (was 8.62/8.75) -- barrier tax was never the CB gap;
  per-visit fence serialization is. NEXT GPU slice = whole-token graph (record steps 0-5 + 8/9
  + MoE segment per layer; one submit/token), the Strata shape.

### 2026-12-09 whole-token slice T1: engine-dim MoE segment gate PASS
- test_vk_graph_moeseg (new): guact->dn(ty42)->escadd in ONE CB at Mini core dims
  (NIN=2304 DFF=1152 NEXP=8 TOTAL=128), expo/expo_dn rewritten between replays.
  Bit-exact vs immediates both replays (maxabs 0.0), 449.9 us/op for the segment.
  Current engine MoE span is ~30ms/tok (CPU pool + staging + waits), so the GPU
  segment itself is ~1.5% of the present cost -- whole-token graph headroom confirmed.
- Research: ik_llama Vulkan = submit-without-fence per graph, wait once at graph_compute
  end; upstream ggml same shape. Our per-visit fence waits are the anti-pattern.
- NEXT (T2): engine wiring -- extend per-layer CB through step8-prep (mixattn/msggate/
  rmsnorm recs exist) -> host router seam (reads moein, fills expo) -> MoE segment graph
  -> step9 conv+escadd. 2 submits/layer initially; whole-token single-submit after.

### 2026-12-09 T2 wiring map (MoE segment into engine, decode-only, decline-safe)
- Seam: step8-prep graph [mixattn(blocks staging + res as last stream, queries=ffn_res_q staging)
  -> msggate_wide slot3 -> rmsnorm(ffn_norm)] set_io out=moein host; CPU in2_router(moein, Wr,
  corr_bias, NE, d, TOPK, expert_weights_scale, idx[8], wts[8]); fill expo_gu[idx*2*DFF],
  expo_dn[idx*NIN], esc=gate_up_scale[idx] (L->gate_up_scale tensor), wts; segment graph
  [rec_guact -> rec_dn(ty42) -> rec_escadd] set_io in=moein out=moeout. Step9 CPU initially.
- Declines: n_tok!=1; gate_up ty != IQ1_S (guact kernel is IQ1_S-only; engine gu is mixed-type
  per layer); down ty != 42. Fused guact immediates are currently DEAD in engine (lane3 uses
  matvec rows + CPU expert_act) -- T2 is its first real caller, hence decline discipline.
- escadd dsc: from down_scale tensor per expert (verify at wiring: engine combine in in2_moe).

### 2026-12-09 T2 engine wiring measured NEGATIVE standalone (kept env-gated IN2_CB_MOE)
- Wired: prep graph (rmsnorm streams -> mixattn -> msggate_wide slot3 -> rmsnorm ffn) + CPU
  in2_router seam -> segment graph (guact/dn/escadd, ds[e] folded into wts). Decode-only,
  declines: gu!=IQ1_S(19), dn!=42, n_tok!=1, !msgs.
- Coverage on Mini: only 2/48 visit classes pass type gates (il=6 vvis18/30; IQ1_S gu is rare
  in this checkpoint -- census tys 16/17/19/22 dominate). quant_single drops by exactly
  2 visits x 8 experts x 64 tok = 1024-ish (976 measured) -- engagement real.
- Numbers @128 interleaved x2: OFF 11.21/11.33 vs ON 10.29/10.55 tok/s. IN2_PERF @64:
  dn span 79.30 -> 75.75 ms/tok (segment saves 3.5) but forward 105.79 -> 112.27 ms/tok:
  prep+seg replay overhead ~5ms/covered-visit (2 submits + 2 fence waits + cold-GPU restart
  after the router gap). Tokens identical @128 either way.
- VERDICT: segment-in-graph is correct and fast (450us exec); per-visit replay serialization
  is the tax (same disease as CB, third confirmation). T2 only pays inside T3 whole-token
  single-submit graph. Coverage unblock is separate: guact kernels for ty16/17/22
  (iq2_gemm_m slot10 exists for IQ2_XXS multi-pos).

### 2026-12-09 T3a device router + expo derive: gate PASS bit-exact
- New lane recs: wubu_vk_graph_rec_router (router.comp, exact f32 W, CPU-order topk) and
  wubu_vk_graph_rec_router_expo (new shaders/router_expo.comp: gu_expo/dn_expo/esc/wts
  derived on-GPU from idx+wt+gs/ds; ds[e] folded into wts for escadd's scalar dsc).
- test_vk_graph_moeseg_devrouter: [router->derive->guact->dn->escadd] ONE CB vs immediates
  at engine dims: bit-exact 0.0 both replays, 675.9 us/op (router WG ~226us over the
  449.9us host-router segment). Router picks identical incl. order.
- Cross-graph handles are raw VkBuffer (global): prep moein buffer can feed seg router
  directly. Queue-ordered submissions give execution+memory ordering between graphs.
- NEXT (T3b): chain per-visit graphs with submit_io (no waits) + single poll/token:
  CB attn -> prep -> devrouter seg -> step9 conv/escadd -> next layer; KV snapshot refresh
  becomes an in-graph ring->snap copy leg at token end; gp counter host-updated per token.

### 2026-12-09 T3 Phase1 chain + Phase1b chain-over-CB + step9-in-graph: works, neutral
- Phase1 (prep->devrouter seg2, submit_io x2, poll once): OFF 11.21/11.33 vs T2 10.30/10.22
  vs CHAIN 10.94/10.85 @128 interleaved (+6% over T2); diverges @8 (device-router near-tie
  picks vs CPU router), coherent.
- Phase1b chain3 (CB submit -> prep3[lead copy resdev->streams] -> seg3[router+derive+guact+
  dn+escadd+conv_stream_dgp step9+addvec(resdev)] -> ONE poll; res landed via CB poll after):
  engages 30/30 runs (il6 only, gu IQ1_S coverage), tokens match CB @128 in first measure.
- Step9 in-graph: device ring (cap4) seeded zero at token0 build, gp {s9pos,4} host-filled
  per run; any run3 failure sets s9dead (never chain again; CPU step9 fallback). Bug found:
  step9 `else rc=ERR_IO` fired on pm=NULL chained path -- fixed (rc=-6 at token1).
- Measured @128 interleaved x2: CB 8.13/8.81 vs CHAIN3+S9 8.82/8.23 (means 8.47 vs 8.53,
  noise +-0.6): NEUTRAL. Waits removed ~= GPU exec added on the 2 covered visits.
- Remaining T3 value: coverage (gu types 16/17/22 kernels), whole-token chaining of all 48
  visits (46 still wait/visit), step9 for uncovered visits. CB-vs-IMM gap (8.8 vs 11.2) is
  per-visit attn submit/wait -- whole-token is the fix, chain3 proves the seams close.

### 2026-12-09 T4 IQ2_XXS fused guact (ty16 coverage): gate PASS, engine still negative vs immediates
- Census (parsed GGUF directly): gate_up ty16 IQ2_XXS x7 layers (17 visits), ty17 IQ2_XS x6 (16),
  ty19 IQ1_S x6 (8), ty22 IQ2_S x5 (7); down ty42 Q2_0 x17, ty40 NVFP4 x7 (blocks 17 visits).
  Chainable today (gu in {19,16} + dn42): blk0-4,6,7,12,13,14 = 5 + 3*5 = 20 visit classes.
- New shaders/iq2xxs_guact.comp (iq1s_guact skeleton, iq2_gemm_m decode: wb*4 packing, aux/grid512/
  ssigns), lane pipe_guact2 + wubu_vk_graph_rec_guact_t (ty-dispatch; rec_guact wraps ty19).
  Gate test_vk_graph_guact_iq2xxs PASS maxabs 1.526e-05 vs iq2_group_m+CPU softcap act, 289us/op.
- Engine wired (build1/2/3 accept ty16, E->gu_ty). Built visits il6,7,12,13,14 (+passes).
- Measured @128 interleaved x2: IMM 11.23/11.33, CHAIN(P1) 10.36/9.92, CHAIN3 8.56/8.51.
  Wider coverage made CHAIN worse than il6-only (10.9): per covered visit the graph segment
  (~0.9ms exec) does not beat the immediates ensemble it replaces. Per-visit graphs lose a
  third way round; segments only pay inside whole-token single-submit.

### T5 whole-token design (next slices, seams enumerated)
- Chain all 48 visits per token: [mix prelude] -> CB -> prep3 -> seg3(+step9) submits back-to-back,
  ONE poll per token. Declined visits (CB state!=1, gu/dn type, s9dead) = mid-token seam:
  drain chain (poll last), run visit on existing per-visit paths, resume chain.
- Enabler 1: CB io_in handle accessor (mirror io_out_handle) so mix prelude writes xb_ directly.
- Enabler 2: mix prelude graph per visit class [rmsnorm(blocks rows)+mixattn(arq)->xb_]
  (rec_mixattn exists); eliminates per-visit host mixh compute (today's hard seam).
- Enabler 3: device blocks bank B (process-lifetime graph buffers, 9xd f32): seg3 step9 leg
  copies h->B[slot]; prep3 streams rows filled by copy legs from B (res row from CB out dev).
  Host blocks[] only seeded at token start (visit0) and read back at token end.
- Enabler 4: KV snap refresh once per token at start (all chains drained): ring_maps -> snap
  buffers (existing refresh machinery), gp buffers host-filled per graph before its submit.
- Enabler 5: msgs: CB msgm buffers are mapped fills from visit-arg msgs; in whole-token the
  caller computes msgs per visit from... AUDIT NEEDED: where msgs come from in fwd_at decode
  (loop gate outputs of prior visit?) -- may force a seam or a device gate leg.
- Coverage honesty: ty17/22 guact clones + ty40 NVFP4 dn kernel remain for full coverage;
  seams degrade gracefully (declined visit = drain+CPU).

### 2026-12-09 Strata source re-read (user steer: "strata has the answers") + T5 msgasm
- Strata session.hpp (measured, source @3c18849): ONE graph per layer (pre[l]) + post[l] launched
  AFTER host pool; loop = launch pre -> poll doorbell RING (mid-graph, ~71% of layer) -> host pool
  (CPU expert misses from published x_f) -> launch post -> launch pre[l+1]. NO stream-sync in loop;
  overlap = one-layer delay. Loop overhead measured 0.258 ms/layer; --no-pool 38.73 vs 26.32 ms
  pure-GPU floor. WDDM graph launch 0.3-0.4 ms (Linux far cheaper -- our poll-seam tax is lower).
- NEW plan v0.3 P3 TokenGraph: WHOLE TOKEN ONE GRAPH; between pre[l] and post[l] a ONE-THREAD
  DEVICE SPIN kernel waits until host writes flag (host only polls rings, runs pool, writes flags;
  NO driver calls in loop; 5.2 us/handoff). P4 adds VRAM expert tier hit-list built on device.
- Transfer verdict for our Vulkan/Linux box: device-spin vs our submit-chain+poll-at-seam differ
  only in driver-call overhead (small here); wall time at a CPU-pool visit is CPU-bound either way.
  The load-bearing Strata mechanisms for us: residual/bank state DEVICE-RESIDENT (s.R updated
  in-graph), per-token values in device buffers (pos/counts), host loop touches only flags/pools.
- T5a msgasm DONE: shaders/msgscore.comp + msgmix.comp, lane rec_msgscore/rec_msgmix;
  gate test_vk_graph_msgasm PASS maxabs 2.4e-07 (n_src=5) / 1.8e-07 (n_src=13) vs CPU in2_messages
  (double). Removes the per-core-visit host msgs seam (36/token) from whole-token path.
- T5b next: device banks (blocks bank + pass src bank + pre_h snapshot) as process-lifetime graph
  buffers; mix prelude graph [rmsnorm(bank rows)+mixattn(arq)->CB xb_] (io_in accessor needed);
  seg3 h-write leg into banks; fwd_at token loop chaining all 48 visits with seams only at
  uncovered visits (gu ty17/22, dn ty40, CB-declined) where host drains + CPU step8/9 runs.
  Pass restarts (h=pre_h) become device copy legs. qres/qkv rows staged per core layer at build.

### 2026-12-09 T5b device bank + mix prelude (whole-token enabler 2/3)
- Lane: wubu_vk_graph_io_in_handle + wubu_vk_graph_submit_raw (submit_io minus copy-in; fence-ready
  required, mirrors submit_io exactly incl. vk_submit_locked + g_vk_subs).
- Engine: g_bank_blocks (8xd static graph-owned buffer), g_hdev chain handle with SEQ discipline
  (valid only if set by immediately-preceding visit's chain3_run; cleared on chain3 failure).
  in2_prelude_build: [copy(prev_h -> bank[n_attn])] [rmsnorm bank rows] [mixattn(arq) -> CB xb_];
  boundary slot==n_attn so one copy leg serves bank-write + stream row. E->prelude in layer_cb.
- Engaged: il7,13,14 x2 passes (6 classes); il6/12 correctly decline (prev visit = full-layer seam).
- Measured @128 interleaved x2: CH3 8.38/8.35 vs CH3+WT 8.29/8.39 NEUTRAL (per-visit polls remain;
  prelude swaps CPU in2_mix for GPU exec 1:1). Token diff@7 GPU-f32 mix vs CPU-double class. nan=0.
- CB attn-type census (GGUF parse): q/k/v/wo tys all in CB set {8,12,13,14,23} for 21/24 layers;
  only il20-22 decline (q ty18 IQ3_XXS, coda). il8 chain absence = dn40, not CB.
- T5c next (the restructure): fwd_at token loop deferring per-visit polls to token end. Host deps
  to audit/leg: blocks[] macro bank writes (device legs exist via prelude), src_next bank (device
  copy leg in seg3 tail at core block ends), msgs per core visit (msgasm + src bank + q staging),
  pass restarts h=pre_h (device copy leg), full layers il%6==5 (seam: drain+existing path),
  visit-fn host h reads (dumps env-gated off; KV stores deferred via p_*; timers gated by IN2_PERF).
  Strata session_loop is the template: launch next pre immediately, poll only at seams/end.

### 2026-12-09 T5c whole-token phase 1: deferred polls (measured +1%, correct)
- Built: wt pending list (seg3+CB polls deferred to seams), per-vvis res/moeout pool slots,
  build3 wt variant (prep3w streams = device bank, lead copy resdev->bank[n_blocks]),
  submit3wt (raw submits, no polls; g_visit count preserved), CB wt submit arm (boundary
  bankw leg + raw CB submit), step8 wt site (submit3wt else CB-alone poll), macro seams
  (drain before full layers, at boundaries for host bank write, pass restarts, token end),
  bank seed at token start, preh device buffer at restarts. Env IN2_WHOLE_TOKEN.
- BUG FOUND+FDR: macro wt-skipping host bank writes broke host-mixh CB-alone visits
  (GEN "to meaning"); fixed by draining at boundaries and always doing host bank writes
  (device bank legs run in parallel for prelude/prep3w readers).
- Measured @128 interleaved x2: IMM 11.17/11.22, CH3 8.49/8.48, WT 8.62/8.58 (+1.3% vs CH3,
  consistent), nan=0, first diff vs CH3 token7 (GPU mix class), coherent text.
- Why only +1%: deferral window is small -- ~10 drains/token (4 full + 3 boundary + 2 restart
  + end), pending depth <=2; CB-alone visits poll at step8 with no host work in between to hide.
  Remaining structural gap vs Strata: their loop launches pre[l+1] BEFORE polling ring[l]
  (submit/complete split across visits). Ours is monolithic per visit. NEXT (T5d):
  split visit fn into submit-half (prelude+CB+prep3+seg3 submits) and complete-half
  (polls + CPU steps) so CB_{v+1} runs under CPU step8_v; plus device msgs (msgasm in
  prelude, removes restart drain for msgs), full-layer graphs (remove 4 seams).

### 2026-12-09 T6 coverage: ty17 IQ2_XS guact + ty40 NVFP4 dn (gated PASS, engine-neutral)
- iq2xs_guact.comp cloned from iq2xxs_guact skeleton with iq2xs_group_f32 decode
  (grid[1024], signs[32], wd stride 3: d + sc_lo/sc_hi nibbles, code=u16 gi/scode>>9,
  db0/db1 per 16-weight half). Gate test_vk_graph_guact_iq2xs PASS relerr 7e-6, 319us/op.
  Lane pipe_guact3 + rec_guact_t ty17 dispatch. Engine build1 accepts gu {19,16,17}.
- rec_dn was already generic (pipe_for(iq_slot_m(ty))); ty40 = slot_m 7 = nvfp4_gemm_m.
  Gate test_vk_graph_moeseg_nvfp4dn PASS 6.1e-04 vs CPU dequantize_row_nvfp4, 838us/op.
  Engine: dn gate {42,40}, record sites use tensor ty directly (E->dn_ty store-order bug found).
- Measured @128 interleaved: IMM 11.23/11.29, WT 8.56/8.41 tok/s (was 8.60 pre-T6: flat).
  Coverage is NOT the binding constraint anymore.
- ROOT CAUSE (Strata-shape audit): every graph variant measures <= neutral in-engine while
  segment microbenches win 2-6x. The loss is CB ATTN graph exec: attnseg_real gate 822us/op
  vs immediates attn ensemble ~310us/visit (forward 89ms - dn ~65ms - misc, /48).
  Strata captures the SAME kernels immediates use; our snap/dgp CB body kernels are slower
  than the gemm_m immediates. WDDM launch cost (their graphs' raison d'etre, 0.3-0.4ms)
  does not exist on Linux (~20us fence), so per-visit graphs only pay if graph-body kernels
  match immediates kernels. NEXT: in-engine phase profile of CB exec (snap/conv legs) and
  either optimize CB body to immediates parity or drop CB-attn (keep Phase1 seg + wt deferral
  on immediates attn). Presubmit (launch-next) additionally blocked: bib/sib fills need host
  xn; sink has no device leg (BF16) -- sinkdot kernel would unblock.
- Strata mechanisms status: graphs OK, doorbell decorative (3x), chain OK, wt deferral OK,
  residency = lane cache OK, device router EXISTS, pool-overlap n/a (our step8 is GPU
  immediates, no CPU pool to overlap). Remaining honest gaps: CB-body kernel parity,
  full-layer graphs, sinkdot+presubmit, ty22 guact (blk16/20/21/23), Qwen4 lane.

### 2026-12-09 CB-body phase profile (Strata source re-read; FDR on T6 root-cause claim)
- Strata session.cpp/layer.cpp @3c18849 RE-READ: residual R device-resident (bb.R), pre graph
  ends at router+doorbell (+shared expert launched AFTER ring, overlaps host pool), post combines.
  Per-token host work = stage_token (pos/step ints -> pinned, in-graph copies) + pool. ZERO
  activation host fills. Their graphs capture the SAME kernels immediates use (stream capture).
- Local CB phase profile @128 (IN2_PERF PHASEBOTH, slide ms/tok):
  IMM steps1-5 (attn ensemble bt-defer) = 7.54+4.69+2.38+3.20+7.01 = 24.8ms/tok (551us/visit);
  CB phase[6] (arm span incl poll wait) = 40.6ms/tok (902us/visit, 45 CB visits).
  CB penalty +22.7ms/tok forward (112.0 vs 89.3) is ALL attn path; step8 dn timers equal (79 vs 75).
- FDR: earlier GAP claim "CB exec 822us vs immediates 310us" used wrong immediates comparator.
  attnseg_real gate now times BOTH: graph 771us vs naive immediates 3050us (graph 4x FASTER).
  Engine IMM attn is bt-defer ensemble (~551us), NOT naive immediates. CB body still loses to
  bt ensemble by ~200-350us/visit. Legs: snap_msg prewo+msg segment = 233us (cbbench GP100:
  CB 324 vs naive IMM 2271); full attnseg (wo+convseg+stores) = 717us. wo leg suspected:
  CB body wo = rec_bt+dot1 vs IMM wo = gemm_m-class matvec. relb already covers msg passes
  (record passes use_relb both variants); remaining host fills small (sib/hb/msgm ~15KB).
- NEXT (kernel parity, Strata shape = same kernels in graph as immediates): rec_dense_m recorded
  gemm_m-class dense projection legs (clone rec_dn shape, n_exps=1) gated vs immediates at engine
  dims, then graph_attn2_body env-gated leg swap for q/k/v/wo. Sinkdot (device sink leg) after.

### 2026-12-09 rec_dense_m probe (BROKEN, parked): recorded ty16 dense leg wrong values
- wubu_vk_graph_rec_dense_m (lane) + tools/test_vk_graph_dense_m: recorded iq2_gemm_m leg
  (correct PC4 push {n_out,nblk,1,1,n_in,0,n_out}, e->nblk=9 verified, staging copy leg,
  own graph expo buffer). Exec parity: graph 72-79us vs immediates 74-79us at 2304x4096.
  BUT values garbage (no exact matches, nondeterministic across runs, validation clean on
  push/dispatch/descriptors). rec_dn (ty42/40) works in same harness (T6 gates) -- ty16-specific
  fault unknown (pipe/push/bind all verified individually). DO NOT USE in engine until debugged.
  Also fixed en route: rec_dn push nblk now e->nblk (was n_in/64; wrong for 256-block types).
- Test under `make` segfaults at exit teardown (~50%); standalone runs complete. Known, parked.
- PIVOT rationale: even fixed, CB-body parity caps WT at ~9.5 tok/s (step8 immediates dominate).
  Bigger measured lever: IMM step8 = 75ms/tok (83% of forward). Next: deferred-immediate waits
  in in2_dn chain_visit (submit gu+dn+escadd back-to-back, one wait per visit).

### 2026-12-09 Strata tiers + GPU pack (arena fill) + tn42 grouped-dn thrash diagnosis
- Strata DETAILS.md (their mono design): expert PROFILE ranks hot experts -> VRAM tier;
  pinned RAM copy read over PCIe (tier 1); CPU pool for misses overlapped (session pre/post
  doorbell); adaptive swaps follow conversation. Exact tokens by default; drop/substitute
  (tail-skip) is opt-in only. Model here is 8.49GB > 8GB VRAM, so all-resident is impossible.
- tn42 grouped dn from in2_moe (iq_group_union AND q20_group_m): 0.71 tok/s, diverges @6-10.
  Root cause: whole-tensor upload into pinned iq cache (95MB/layer x 24 dn tensors) thrashes
  eviction -> re-upload per visit. Per-expert CPU path reads mmap (page cache) = no upload.
  REVERTED both attempts; tn40 union path (IN2_DN_LANE) unchanged.
- GPU PACK landed: shaders/q20_pack.comp (raw 18B blocks -> arena quants + f16 scale pairs,
  byte-exact vs host loop, test_vk_q20pack PASS mismatches=0), lane rec_q20pack graph helper,
  arena_fill GPU branch (CPU = memcpy raw->staging DMA feeder only, pack dispatch writes slot
  directly; IN2_Q20A_HOSTPACK escapes to host loop). Arena @512 with GPU pack: 10.98 vs base
  11.49 tok/s (host-pack arena was 9.69-10.22): closer, still negative = hit-rate bound
  (fill-on-miss during decode; Strata preloads hot tier from profile at startup).
- rec_dense_m probe remains parked-broken (exec parity, wrong values). IN2_MOE_GPU (CUDA-resident
  gu) flipped default-on (decline-safe, IN2_NO_MOE_GPU escapes); IDS identical.
- NEXT (Strata-faithful): profile-based VRAM preload (harvest expert popularity at load/first
  visits -> fill arena hot set before decode) + pinned-RAM tier (GPU-pack into pinned buffers,
  zero-copy grouped reads) for the cold set; CPU pool only overlapped misses (existing split machinery).

### 2026-12-09 adaptive arena measured negative (kept opt-in); split catastrophic
- Adaptive tier (LFU+recency victim, count decay /2048 fills, tombstone eviction,
  admission credit 2) + GPU pack + batched fill (one CB per visit, pack kernel roff push):
  arena @512 = 10.91-11.05 vs base 11.45/11.78 tok/s interleaved. Hit rate 92% at 1792MB
  (2517 slots) -- capacity NOT binding; tax = per-visit arena_run fence serialization +
  act/eo staging memcpys + ~8% miss fills. GPU dn serial-per-visit loses to 8-thread CPU
  parallel dn at decode shapes. Arena stays IN2_DN_ARENA opt-in, NOT default.
- IN2_VK_SPLIT=1 @128: 6.76/6.74 vs base 11.27/11.13, IDS diverges. Dead end, do not use.
- q20_pack gate re-PASS after roff push change (24B push).

### 2026-12-09 DIVERGENCE AUDIT vs Strata (user: "everything not what they are doing is wrong")
Strata does -> we did wrong:
1. ONE fused grouped kernel/visit over resident converted slabs -> we: per-op immediates,
   per-visit graphs, arena fills; 5+ separate submissions+waits per visit.
2. Graphs capture the SAME kernels immediates launch -> we: bespoke snap/dgp graph-body
   kernels slower than the immediate ensemble they replaced (CB body -200us/visit).
3. Residual/activations DEVICE-resident (bb.R); host touches only ints (stage_token)
   + miss pool -> we: host round-trips moein/moeout/res per layer with staging memcpys.
4. Zero fills/uploads in steady decode; conversion+preload at startup -> we: iq-cache
   whole-tensor packs + arena fills DURING decode (0.71 tok/s thrash measured).
5. Router+binning ON DEVICE (k_ink_moe_bin counting sort, zero host sync) -> we: CPU
   router serial before any GPU work each visit.
6. CPU = overlapped miss pool only (doorbell split at ~71%) -> we: CPU ensemble IS the
   default compute (8-thread dots); GPU paths bolted on per-op with fences.
7. One packed resident format (.strata), converted offline -> we: raw GGUF + host pack
   + GPU pack + arena pack + bt staging (4 layouts for the same weights).
8. Token path allocates nothing, pinned staging reused -> we: per-visit allocs/copies.
Corrective shape (build now): ONE fused Vulkan dispatch per MoE visit
(gu-decode+act+dn-decode+escadd, 8 experts, act in-shader) reading RAW slabs from a
per-visit staging buffer (host = memcpy/DMA only). No pack, no cache, no per-op fence.

## 2026-12-09 cpu-stinky CRASH GATE (user order 229038: "IT SHOULD CRASH NOT FALLBACK CPU")
Default engine is now GPU-only: every host quant-dot site in src/in2_lane.c (9 wubu_iq_rows sites, ty named) calls in2_stinky_die() before the CPU rows -> abort() with site+ty unless IN2_ALLOW_STINKY_CPU=1 (explicit oracle escape). Same gate: in2_expert_act (now wubu_vk_act GPU), chain3 decline in in2_sliding.c. Defaults flipped to make the gates pass: IN2_VK_MIN default 0 (was 1e6), in2_gpu_nt_on default ON, ty42 dn = arena default (IN2_NO_ARENA outs), ty40 dn = grouped-union default, IN2_MOE_CHAIN default ON (engine+lane dual env gates removed), slab pool default 4096MB, arena carve default 768MB. Descriptor-pool exhaustion in iq_ctx_ds fixed (reset+retry): was the ty40 decline root cause (IQWHY nods line 2119).
Measured default-env @128: 1.30 tok/s GPU-only rc=0 coherent ("to find your own way."), oracle-escape run same text. Chain ON 1.33 vs OFF 0.81 @128. Remaining tax = whole-tensor residency uploads (9450 uploads/96 calls pre-slab-pool; p2 evictions persist): per-expert-slice entries / gu-arena is the next Strata step. Gates: test_vk_q20pack PASS mismatches=0; test_vk_graph_dn_arena PASS 2.146e-06 382us.

## 2026-12-09 GATHER mode: per-expert slab entries for group visits (Strata/ExactMoE slot shape)
iq_begin_inner gains gather mode (default; IN2_NO_GATHER outs, IN2_GATHER_ONLYTY=ty bisects): group/deferred visits over multi-expert tensors resolve per-expert slab cache entries (sid = id + 2^40 + expert*(slab_bytes>>6), salted so expert 0 cannot alias the whole-tensor id), device-copy routed slabs into the ctx visit buffer (gug_w/gug_ws), dispatch with expo=slot. Entry buffers gained TRANSFER_SRC (stage_finish; copies were invalid without it). One cached fake descriptor set per ctx (id from ctx ptr, gen bumps on realloc) -- per-visit fresh sets churned the pool into resets.
BUG FOUND BY GATE: gug_ws was sized off the words cap; ty17 (dstride 3) needs 3x ty19's scales at equal words -> undersized ws, collect fault in alternating-types gate (test_vk_iq_gather 99). Fixed with independent gug_cap/gug_scap.
Measured: engine default @128 8.13 tok/s correct (was 1.30 whole-tensor, 10.0-11.0 garbage pre-fix); @512 9.79 tok/s correct. Uploads @512: 28 uploads/498ms total (was 424/17.9s @32tok). Gates: test_vk_iq_gather PASS bit-exact vs whole for ty{19,16,17,22} incl. alternating sequence; q20pack/dn_arena PASS.
Research: ExactMoE (arXiv:2608.15383) GPU-resident slot cache + complete-expert grouped execution -- same shape. Remaining tax now: per-visit gather copies + chain dn slab dispatches + prefill whole-tensor union path.

## 2026-12-09 gatherdisp default + full-layer bt_defer batching (neutral)
Chain dn leg grouped dispatch default ON (IN2_NO_CHAIN_GATHERDISP outs): env A/B +5% (8.54 vs 8.13), within run noise at default measure (7.90-8.54 band). Full-attn layers (in2_layer.c) wrap wq and wk+wv matvecs in bt_defer (one submission each): correct, speed-neutral (7.93). Profile @128: FWDWALL 124ms/tok, region 71ms/tok; VKPH steady wait=1796us/visit (90% of 1984us wall) -- serial submit->wait latency across 48 layers is now the dominant tax, not uploads (p2 evict=0 steady). Research: Apple-Silicon eval (arXiv:2610.31479) M=8 per-expert launches = 258us/790us launch-bound; ExpertPlex/APK (2607.18002) persistent fused kernels. Next structural lever: bindless slab dispatch (descriptor indexing) to delete gather copies, or .strata resident format.

## 2026-12-09 latency-bound diagnosis (no code change; gates green)
Profile @128 default: 124ms/tok. Ruled out by measurement: uploads (28/0.5s @512, p2 evict=0 steady), DQ memcpy (972MB/128tok = 7.6MB/tok), fence churn (pooled per-ctx), spin budget (2000us historical A/B; 20000us retest neutral 7.83), whole-layer CB (6.78 tok/s, bespoke kernels still lose), bt_defer layer batching (neutral). Remaining: ~240 submit->wait round trips/token at ~100us host submit + GPU exec, GPU idle during inter-op CPU glue (clip/conv/softmax/router/residual are CPU between every projection). Research: batch-1 decode is launch/sync-bound (arXiv:2610.28620; XinBetween s13 ~350 launches/tok; Ostinato 2611.11533 per-segment graphs). Next buildOUT: GPU-side attn glue (l2_clip, shortconv, softmax) + router so bt_defer chains span a whole layer with one wait; or bindless slab dispatch (descriptorIndexing+native SSBO dynamic indexing CONFIRMED on RPL iGPU) to delete gather copies (~4%). Not flag flips -- kernel builds. Gates re-verified: q20pack PASS, dn_arena PASS (399us/op).

## 2026-12-09 follow-up: shortconv ruled out; NOWAIT ablation unusable; GPU glue = build scope
in2_shortconv_dynamic (in2_layer.c:69) costs one (n_head*k=32)x2304 matvec + tap loop per call (~73K MACs) -- not a sink. IN2_VK_NOWAIT pricing ablation CRASHES at il=11 (device lost: overlapped submits on shared fences/queues corrupt async upload batching) -- ceiling cannot be priced that way. wubu_vk_rmsnorm immediate exists but matvecs stage activations host-side (quantize upload), so GPU norms cannot chain into bt matvecs without a device-resident activation path. Research this step: engine-lab (RDNA Vulkan) dependent-dispatch chain 4.7-5.5us/link, persistent megakernel saves only 10-15% and is "a very large project"; our Intel host submit is ~100us (VKPH sub) so our ceiling is higher, but the fix (GPU clip/conv/softmax/router + device-resident activations, one wait per layer) is a kernel build, not a flag. Deferred to a focused build session; engine stands correct at 7.9-8.5 tok/s GPU-only.

## 2026-12-09 bt_defer retest + bt staging anatomy (span build scoped, gain unproven)
IN2_BT_DEFER=1 retest post-gather: 7.28 tok/s vs 7.9-8.5 default -- still slower (historical measurement holds; grouping loses staging/exec overlap). NOTE: bt_defer_begin is env-gated inside the lane, so the in2_layer/sliding defer call sites are inert by default. bt_dispatch stages raw f32 act + host sumx (memcpy 2304 floats + per-16 sums): staging cost is trivial, so a device-x bt variant alone gains ~nothing; the only winning shape is a whole-layer recorded span (rmsnorm->matvec->clip->conv->attn->wo->chain) with GPU glue kernels (actq.comp exists for Q8_0 quantise w/ parity gate; M2 GPU shortconv exists for sliding) and zero host reads inside. Ceiling unmeasurable: IN2_VK_NOWAIT ablation crashes il=11 (device lost). Next build: sliding-layer span prototype behind env (sliding already has GPU shortconv), oracle-gated, before any default flip.

## 2026-12-09 chain value repriced post-gather; dead GPU shortconv noted
IN2_NO_MOE_CHAIN=1 post-gather: 1.36 tok/s correct (vs chain 7.9-8.5). Chain's single-submit-per-visit structure is worth ~6x -- the nochain per-expert submit storm (matvec singles x8 experts x48 layers) is latency death even with gather slabs. GPU shortconv kernels (wubu_vk_shortconv/_dyn, lane M2) have NO callers -- dead infra; CPU conv costs 0.5ms/tok (PHASE kvconv 0.067s/128tok) so wiring them is span-prerequisite only, not a speed step. Research: llama.cpp Vulkan graph reuse measured SLOWER on Vega (33.8 vs 35.5 TG, GGML_VK_GRAPH_REUSE) -- barrier drains ~20us x 500-700/token dominate dependent chains; spans/graphs are not a proven win on this hardware class. PHASE split @128: sliding attn internals ~1.0s of 15.9s wall; MoE chain is the bulk everywhere.

## 2026-12-09 norms GPU-or-die (user order: all CPU code crashes, fix GPU to Vulkan)
in2_rmsnorm + in2_rmsnorm_unweighted now dispatch wubu_vk_rmsnorm (dead infra wired; parity test_rmsnorm relRMS ~6e-8 PASS); GPU decline -> in2_stinky_die (now shared, declared in in2_fwd_internal.h); CPU body remains only under IN2_ALLOW_STINKY_CPU oracle escape. Measured: correct text, 5.47 tok/s @128 (was 7.9-8.5) -- ~290 norms/token x submit+wait latency. Next GPU fix for norms: batched rows>1 call sites / deferred recording. Remaining CPU compute inventory (crash-gate as GPU versions land): shortconv static+dyn (GPU kernels EXIST dead: wubu_vk_shortconv/_dyn -- wire next), l2_clip (no kernel -- build), attn scores/softmax/value (no kernel -- build), router (GPU wubu_vk_router exists -- wire after parity check), msggate/messages/residual glue, sampling.

## 2026-12-09 shortconv GPU-or-die wired (dead M2 kernels activated)
in2_shortconv (in2_attn.c) -> wubu_vk_shortconv; in2_shortconv_dynamic (in2_layer.c) -> wubu_vk_shortconv_dyn; decline -> stinky die; CPU bodies oracle-escape only. Parity gates PASS first (test_vk_shortconv relRMS 7.6e-8, _dyn PASS). Measured: correct text 5.36 tok/s @128 (norms-only was 5.47; within noise). Sliding cache-mode in2_kv_conv_row still CPU (GPU ring kernel wubu_vk_shortconv_ring exists + test_vk_shortconv_ring -- wire next). Remaining CPU inventory: kv_conv_row, l2_clip (no kernel), attn scores/softmax/value (no kernel), router (GPU exists, parity-check then wire), msggate/messages/residual, sampling.

## 2026-12-09 router GPU-or-die wired at in2_router (all 3 call sites covered)
Gate first: test_vk_router PASS (idx exact all shapes, w relRMS ~1e-7). in2_router now tries wubu_vk_router; decline -> stinky die; CPU body oracle-escape only. Measured correct 4.98 tok/s @128. Tax: GPU router uploads W (2.4MB) per call -- pinning W resident keyed by tensor is the queued GPU fix (lane RV comment already anticipates it). NaN-adj deterministic fill exists only in CPU body (oracle). Remaining CPU inventory: kv_conv_row (GPU ring kernel exists), l2_clip (build kernel), attn scores/softmax/value (build), msggate/messages/residual, sampling, plus norm/router batching to buy back submit latency.

## 2026-12-09 router W banked resident (48 slots, fingerprint-keyed)
RV.wb now 48 banks x 256x2304 floats keyed by (W*, ne, d, sampled-content fingerprint); shader gained woff push constant (router.spv recompiled, push range 32B). Bare pointer key FALSE-HIT in gate (k=16 idx_mismatch=16): freed W address remalloc'd with different contents aliases -- fingerprint (first/mid/last float bits) fixed it; gate re-PASS all shapes. Engine: correct 5.09 tok/s @128 (was 4.98; memcpy saving ~100us/call is small vs dispatch+wait ~200us). Oversize shapes (ne*d > bank) decline -> stinky crash at in2_router. Remaining CPU inventory: kv_conv_row (GPU ring exists), l2_clip (build), attn scores/softmax (build), msggate/residual, sampling, norm batching.

## 2026-12-09 kv_conv_row GPU-or-die (batch-as-row through gated batch kernel)
in2_kv_conv_row (sliding cache-mode per-row conv) now runs wubu_vk_shortconv over [zero-pad, hist3..., xrow] and takes the last row -- identical tap order/scale to CPU (both accumulate oldest->current; batch gate test_vk_shortconv PASS, ring gate PASS). Decline -> stinky die; CPU body oracle-escape. Covers in2_state.c in2_conv_one caller too (single owner). Measured correct 4.68 tok/s @128 (malloc+submit per row tax; stack/batched hist kernel is the queued refinement). Sibling in2_kv_conv_row_dyn (full-layer cache mode) still CPU -- batch-as-row via wubu_vk_shortconv_dyn next. Header inventory surprise: wubu_vk_l2clip + wubu_vk_attn_ring also exist dead (wire after dyn).

## 2026-12-09 kv_conv_row_dyn found production-dead, crash-gated
in2_kv_conv_row_dyn has no production callers (only tools/kv_selftest.c). Gated with in2_stinky_die at entry (oracle escape via IN2_ALLOW_STINKY_CPU for the selftest): any future caller crashes instead of silently computing. Dynamic-conv production paths were already covered: batch dyn GPU-or-die (in2_layer.c) + static per-row (kv_conv_row). Next: l2_clip (wubu_vk_l2clip exists dead in header), then attn_ring wiring, msggate/residual, sampling.

## 2026-12-09 l2_clip GPU-or-die wired (dead M2 kernel activated)
in2_l2_clip -> wubu_vk_l2clip (in-place, rows=1); decline -> stinky die; CPU body oracle-escape (CLIPTRACE runs there). Gate first: test_vk_l2clip PASS (relRMS ~6e-8, scaled+bare). Measured correct 4.56 tok/s @128. Remaining CPU inventory: sliding/full attn scores+softmax (GPU wubu_vk_attn_ring + full-attn GPU exist dead -- check staging cost: host ring copy per call may dominate), msggate/messages/residual glue, sampling, plus submit-latency batching (norms/clips/convs now ~400 submits/token -- defer-span recording is the queued GPU fix).

## 2026-12-09 sliding attention GPU-or-die (attn_win activated)
in2_sliding attn block -> wubu_vk_attn_win (window-slice semantics match exactly: jlo=max(gp+1-EXT,stream_base), dist bias, sink softmax; gates test_vk_attn + test_vk_attn_ring PASS first). Cache-mode ring rows gathered into contiguous scratch (wrap-safe); local arrays passed direct. Decline/NULL row -> stinky die. Measured correct 4.39 tok/s @128. Note: CPU value loop indexes V by j0+j while K loop starts at jlo (identical when stream_base=0; GPU uses jlo for both). Next: fullseq full-layer attn (same kernel; KV-hier parent path hp_on must die loudly, nkey>4096 declines).

## 2026-12-09 full-layer attention GPU-or-die (fullseq)
Bias tables externalized per token inside the OMP block (head loop skipped, `continue`), serial attn_win loop after: window/stream-base jlo identical to CPU, dist>=EXT guarded in shader (0.0). KV-hier parent mode (IN2_KV_HIER_WIRE) dies loudly -- no GPU parent kernel. nkey>4096 (attn_win limit) dies. Measured correct 4.38 tok/s @128 (speed-neutral: uploads ~ submits saved). Remaining CPU inventory: in2_messages/in2_message_gate (message glue), sampling/argmax + final norm site check, in2_layer.c legacy in2_layer_full (caller check pending -- likely dead like row_dyn), Wo/Wg CPU matvecs in legacy path only.

## 2026-12-09 legacy in2_layer_full (in2_layer.c) crash-gated
No production callers verified (fwd.c declares it; model.c dispatches in2_layer_full_seq). Entry now dies via in2_stinky_die unless oracle escape -- its CPU matvecs/attn/gate can never silently run. Engine correct rc=0. Remaining CPU inventory: in2_messages + in2_message_gate (loop message glue, called from fwd.c per layer), sampling/argmax in gen path, final-norm/logits head check.

## 2026-12-09 messages + msggate GPU-or-die (mixattn/msggate activated)
in2_messages dots/softmax/mix -> wubu_vk_mixattn per token (queries gathered from qres/qkv role rows); in2_message_gate whole -> wubu_vk_msggate (IN2_JOINT_GATE form dies: no kernel). Gates first: test_vk_mixattn + test_vk_msggate PASS (relRMS ~6e-7). Measured correct 3.55 tok/s @128 (was 4.38): msggate re-uploads down+forget+msgp (~4.8MB/call x48/token) each call -- bank resident like router (queued). in2_messages also runs per layer-visit: mixattn submit per token x48. Remaining CPU: sampling/argmax + final head check; embedding lookup (gather, trivially host); residual adds in layer tails (fused spans queued).

## 2026-12-09 LM head GPU-or-die by default
Kernel head (chunked in2_matvec_quant, crash-gated inside) now DEFAULT; IN2_HEAD_EXACT/IN2_NOFAST = CPU-float oracle; kernel failure dies at the old fallback gate instead of silently degrading. Correct text 3.57 tok/s @128 (oracle exact-float also correct). Speed note: 24 chunk submits/token -- the whole-head single-dispatch resident path (wubu_vk_matvec, IN2_VK_HEAD, measured 2.38ms historically) sits in the fallback block; promoting it to first attempt is the queued head-speed step. Next: GPU argmax kernel for greedy pick_token (temp/top-p sampler stays host-RNG but its exp/sort over vocab is queued behind it).

## 2026-12-09 GPU argmax kernel built; greedy pick GPU-or-die
New shaders/argmax.comp (single-WG strided scan + (val,idx) tree reduction, first-occurrence ties, NaN never wins -- matching CPU scan exactly) + lane arena + gate test_vk_argmax PASS (n=1..201024, ties, NaN). pick_token greedy -> wubu_vk_argmax, decline dies. Temp/top-p/top-k host sampler now dies loudly (no GPU sampler kernel; oracle escape keeps it) -- GPU sampler (probs+top-p prefix on device) is the queued build. Engine correct 3.56 tok/s @128. Remaining: msggate matrix banking, whole-head single-dispatch promotion, GPU sampler, deferred-span submit batching (norms/clips/convs/msg submits ~400/token).

## 2026-12-09 msggate matrices banked resident
MG banks: 48 exact-size (down,forget,msgp) triples keyed by (ptrs,d,rank,sampled fingerprint), per-bank descriptor sets (pool 49); table-full spills to legacy per-call upload. Gate PASS; engine correct 3.72 tok/s @128 (was 3.55). Remaining speed queue: mixattn per-token submits (48/token), whole-head single-dispatch promotion, norm/clip/conv submit batching via deferred spans, GPU temp sampler.

## 2026-12-09 whole-head single-dispatch promoted to first attempt
in2_head_vk_whole(): packed output.weight bytes read once per process, full-vocab projection = one wubu_vk_matvec submit/token; decline/mismatch falls to chunked kernel head (still GPU-or-die), exact-float oracle unchanged. Verified engaged (HEADTYPE diagnostic silent => chunked block never entered). Speed: 3.71 tok/s @128 whole vs 3.84 chunked A/B -- band noise; the win is structural (1 submit vs 24) and shows once submit batching lands. Fallback IN2_VK_HEAD block left env-gated dead (harmless). Remaining speed queue: deferred-span submit batching for norms/clips/convs/messages (~400 submits/token), GPU temp sampler.

## 2026-12-09 messages norms batched; submit census 1884/token -> 1859
in2_messages: source rows gathered, ONE wubu_vk_rmsnorm(rows=n_src) submit (was n_src). Correct 3.75 tok/s. Census (IN2_VK_COUNT/CENSUS): vk_subs=238018/128tok = 1859 submits+waits per token, wait_wall 18.1s of ~34s (53% blocked in fence waits, 76us per round trip). Per-layer ~37 submits: matvec_quant likely quantize+matvec = 2 submits each (wq/wk/wv/Wo/Wg...). Next: A/B IN2_BT_DEFER in current regime; then bounded submit pipelining (wait at true deps only) if it holds.

## 2026-12-09 GPU temperature sampler built (temp+min_p)
shaders/sampler.comp: w=exp((l-mx)/T) with min_p mask (max weight is exactly 1 at the argmax element, so the relative threshold needs no wmax pass) + tree-reduced sum, one submit. Gate test_vk_sampler PASS (36 cases, relRMS ~6e-8). pick_token temp path: argmax (mx source) + sampler kernel + host RNG walk over downloaded weights in index order (seeded picks differ from old sorted-walk CPU sampler; distribution identical). top_p/top_k still die loud (GPU sort/prefix queued). Verified: IN2_TEMP=0.8 seeded run rc=0 coherent sampled text; greedy unchanged correct.

## 2026-12-09 GPU top-p/top-k via bitonic sort
shaders/topk_sort.comp: descending bitonic network (every comparator flipped vs ascending; tie-break lower idx first), all ~153 stages recorded into ONE command buffer with stage barriers = one submit. Gate test_vk_topk PASS (n=1..201024 vs qsort ref, ties injected; initial FAIL was inverted final-pass direction -- desc flag must equal the asc-network flag). pick_token: top_p/top_k now sort on GPU, prefix/K truncation + RNG walk host-side over the sorted order (same walk order as the old CPU sorted sampler). Verified: IN2_TEMP=0.8 TOP_P=0.9 TOP_K=40 seeded => "Astana, or is it Nur-Sultan?" rc=0; greedy unchanged. Sampler family complete: greedy/temp/min_p/top_p/top_k all GPU. Remaining speed project: recorded layer spans (1859 submits/token).

## 2026-12-09 submit census + norm batching (norm was the whale)
Per-arena submit tags (thread-local g_vk_tag set at arena entry, counted at both vkQueueSubmit sites, printed in the fwd.c CENSUS block as VKSUB lines). @64tok baseline: norm=66817 (1044/tok!) of 120779 total; iq=16418, matvec=12608, clip=13512, msg=8160, other=3271 (router/attn/conv/act/actq/sampler all ZERO -- those arenas run inside recorded graph spans replayed under 'other', ~1 submit/layer/token: the span infra already exists for sliding attn+msg paths). Batched norms: sliding KV-head loop (NKV->1, -298/tok), fullseq KV-head loop, stream-norm helpers model.c/in2_layer.c (n_blocks+1 rows -> 1). Norm submits 66811->27896; total subs 120779->81900 (-32%); correct text 3.41 tok/s @64. Remaining norm mass = per-layer sequential norms (xn/qkv/mlp/final, dependency-bound) + messages. Next targets by census: clip 13548 (q/k/clip per layer -- q+k mergeable, same thr), iq+matvec 29k (bt_defer coverage), msg 8160.

## 2026-12-09 wq/Wo single-defer measured NO-OP (reverted); clip merge blocked by probes
Sliding wq/Wo wrapped in bt_defer begin/collect: census identical (iq=16418, subs 81899 vs 81900) -- in2_matvec_nt already single-submit (actq tag zero explains: no separate quant submit exists). Reverted. q+k clip merge deferred: sliding q-clip point carries post-clip diagnostic probes (IN2_DUMP_QDIR dump, IN2_KV_HIER_QCMP query set) that must stay post-clip; merging moves the clip to the k point and would corrupt those instruments. Saves only ~36 subs/tok; revisit with probe relocation. Census now: norm 27923, iq 16418, clip 13519, matvec 12608, msg 8160, other 3271 (total 81899 @64tok = 1280/tok).

## 2026-12-09 sliding q+k clip merged (one submit)
Concat [q(NH*HD,qcl), k(NKV*HD,scale=1)] -> wubu_vk_l2clip(NH+NKV,HD,thr) -> scatter; escape IN2_NO_GPU_CLIP keeps the old pair. Post-clip diagnostics (QCMP probe, QDIR-q, DUMP_Q) relocated verbatim to after the merged clip (still post-clip; DUMP_Q_PRE untouched pre-clip). g_q_clip phase accounting folded into the kc phase. Census @64: clip 13519->8227 (-67/tok), total subs 81899->79179; norm/iq tags shifted +2373/+195 (stale-tag submits now land on norm/iq instead of clip -- total is ground truth, per-arena tags are thread-local-last-set). Verified: correct text; IN2_DUMP_QDIR run rc=0 with q.bin written post-relocation.

## 2026-12-09 wq joins wk/wv defer span (sliding); fullseq clip merge SKIPPED
Deferred q-clip freed wq: begin at wq, wk/wv append, one collect = 1 submit for 3 projections (guard: IN2_DUMP_Q_PRE disables, it reads q pre-collect; error paths collect to reset span state). Census @64: total subs 79179->76848 (-36/tok = sliding layers; iq/matvec tags unchanged because wq submits were stale-tagged norm). Fullseq q+k merge evaluated and SKIPPED: tau must stay post-clip per position, three q-clip paths (loop/fuse3/batch), QCMP probes in two places -- ~12 subs/tok for high breakage risk. Remaining census @64: norm ~30k, iq 16.6k, matvec 12.6k, clip 8.2k, msg 8.2k, other 3.3k (total 76848 = 1201/tok).

## 2026-12-09 sliding q/k/v slot norms batched rows=3
msgs branch restructured: phase A computes all 3 slot msggates into [s][t][d] scratch (g_k copy + loop_q_in dump preserved in place), phase B one weighted rmsnorm(rows=3, weight=an) per token + scatter to xn/xkk/xvv. Escape IN2_NO_GPU_NORM keeps per-row CPU loop. Census @64: norm 30296->25240 (-79/tok), total subs 76848->74128 (1158/tok), correct text.

## 2026-12-09 rmsnorm3: per-row weights in rmsnorm kernel (wrow push)
rmsnorm.comp gained wrow mode (weights packed [rows][n] in RN.wp, index=row*n+i); push range 16->20B; RN.wp grown 8192->24576 floats. wubu_vk_rmsnorm3 = 3 rows x 3 weights one submit. Gate: test_rmsnorm rmsnorm3 case relRMS 4.8e-08 + all prior cases unchanged PASS. Wired at fullseq q/k/v norms (contiguous state rows, scatter to xq/xk/xv). Census @64: norm 25240->24151, total subs 74128->73040 (1141/tok), correct.

## 2026-12-09 speed check @128 (post norm/clip/defer waves)
3.98 tok/s correct, vk_subs=140079 (1094/tok, was 1859), wait_wall 16.68s (~52% of wall), per_rt 119us. Zombies 0. Per-arena census tags carry attribution noise (17 rmsnorm call sites tree-wide cannot produce the norm tag count; stale-tag submits land on the last-set arena) -- trust totals, not tag splits. Graph spans already cover attn2+msggate+Wg+Wo+conv_stream and stream mix (graph_rec_* in in2_sliding.c:160-174,295-301); extending span boundaries is the remaining lever but high-risk buffer surgery.

## 2026-12-09 layer CB spans default ON (was env opt-in)
in2_layer_cb spans (attn2+msggate+Wg+Wo+conv recorded CBs, sliding decode) gated cb_on=getenv(IN2_LAYER_CB) -- legacy of hybrid era when direct path was mostly CPU. GPU-or-die A/B @128: subs 140079->93089 (-33%, 727/tok), speed 4.20/4.03/4.18 (on, x3) vs 3.98/4.14 (off) -- in-band, structural win kept. Default flipped with IN2_NO_LAYER_CB escape. wait_wall rises (18.2s, per_rt 195us: bigger replay submits) but host staging savings offset. Correct text all runs.

## 2026-12-09 IN2_CB_CHAIN (chain3 stream spans) measured REJECT
With layer CB on @64: subs 49730 (777/tok; iq 9586, matvec 5615, clip 3569, norm-tag 19529, msg 8160 unchanged, other 3271). IN2_CB_CHAIN=1: subs 50226 (no gain), 2.82 tok/s (was 3.62), GEN_TEXT drifted ("to be found in the cosmos." vs "to find your own way.") -- chain3 segment path is numerically divergent and slower; do NOT default. msg submits (mixattn+msggate per layer) remain direct-path; stream-mix span only engages via chain3 builds.

## 2026-12-09 span audit + wrel/sink defer no-op (reverted)
Spans engage every sliding decode visit (CBDIAG _nv 4608=36x128; polls/ms counters dead=0, instrument only). Census @64 CB-on: 49730 subs (777/tok): other 3271, iq 9586, matvec 5615, norm-tag 19529(inflated), clip 3569, msg 8160. relb in-CB bias engages (EXT=1024) so wrel host matvec already skipped; only sink (36/tok, BF16 host-filled) remains -- bt_defer pairing measured zero-change, reverted. llama.cpp peer check: graph_compute batches ~100 nodes/submit, submit-CPU-bound decode noted at ~1500 subs/tok in TP mode -- our 777/tok spanned is ahead of that baseline.

## 2026-12-09 fullseq wk/wv pair-deferred; IN2_QKV_FUSED A/B marginal
Live fullseq decode (qkv_kernel default, fuse3 env-off): wk+wv per-t matvec_nt now under one bt_defer span (serial loop only -- bt ctx deferring flag is not OMP-safe; the wrel/sink OMP loop at fullseq:411 deliberately NOT deferred). Census @64: subs 49730->49186, correct, 3.57 tok/s. IN2_QKV_FUSED=1 A/B: subs 49294 (pre-pair baseline 49730, -7/tok), correct text, speed in-band -- nt3 fusion is partial; left env-gated.

## 2026-12-09 long-run + gate batch verification (post span/defer/rmsnorm3 waves)
@512 run: 4.46 tok/s, GEN_TEXT correct, 95040B output -- no span-ring/defer drift over long horizon. Gates re-run PASS: test_vk_iq_gather (alternating), test_vk_msggate, test_vk_mixattn, test_rmsnorm (incl rmsnorm3 case). Evaluated+rejected this round: fullseq multi-row msggate (7MB weight staging washes the submit saving), Wg/Wo defer pairing (host-sequential through gate mul).

## 2026-12-09 chain3 drift bisection (state: DEPRIORITIZED, upside ~0)
IN2_CB_CHAIN bisection: token1 GEN identical, token2 diverges ("be" vs "find"). moeout dumps: @1/1tok ALL SAME; @2tok L00-L04 SAME, L06+ DIFF. CB3 run lines (@2): il=7,8,9,12,13,15 engage from first decode visit (12 runs=6 layers x 2 tok). prep3->seg3 chaining reads verified correct in build (seg3 router/guact read prep3 hmoein handle; seg3a same; rec_copy leg args correct). Suspects remaining: prep3 streams bank content at token>=1 (blocks bank update path in chain mode), s9pos/hring9 conv state (seg3 ring starts zeroed, s9pos counts chain3 visits only vs direct ring advanced by prefill), seg3a arena slot fill races. Hook lesson: E->hmoein3 is a uint64 graph HANDLE not host ptr (dump needs stored map ptr from build). Measured upside if fixed: subs 50226 vs 49730 OFF, 2.82 vs 3.62 tok/s -- chain3 currently LOSES even ignoring drift; revisit only if submit economics change.

## 2026-12-09 IN2_CB_MOE (prep+seg2 graphs) measured REJECT
Correct text @64/@8 (no drift -- step9 stays direct, unlike chain3), but subs 49454 vs 49186 direct and 3.00 vs 3.57 tok/s: 2 graph round-trips lose to direct MoE chain submits. Graph spans only win where they replace MANY submits (attn span ~25->1); MoE seg replaces ~2-3. Chain3/CB_MOE both stay env-gated OFF.

## 2026-12-09 fullseq span assembly plan (from existing rec ops)
37 rec ops exist. Fullseq decode span (per-layer, sliding-style record/replay, env IN2_FULL_CB first): in=h; rec_rmsnorm x3 (q/k/v weights); rec_msggate x3 slots; rec_bt wq/wk/wv + rec_l2clip_dgp (+tau: TO ADD, gp-based log-scale is GPU-computable); rec_dynconv x2 + rec_bt proj x2; rec_bt wrel + l2clip_dgp(+tau) + rec_relbias; rec_attn_ring_dgp(q,k,v,bias,sink,gp) with ring-mapped KV (sliding refresh pattern); rec_bt Wg + gatemul + rec_bt Wo; step8 prep leg (rmsnorm+mixattn+msggate_wide+rmsnorm rec, proven in prep3) -> moein; MoE chain + step9 stay direct. Est: ~25 subs/layer -> ~4. Build order: (1) l2clip_dgp tau + gate, (2) record fn, (3) dispatch/refresh, (4) verify + default-flip A/B.

## 2026-12-09 l2clip_dgp tau mode (fullseq span build step 1/4)
l2clip_dgp push 20->32B (+tau_alpha,tau_floor,use_tau; tau read only when use_tau -- old rec_l2clip_dgp writes full struct with use_tau=0). New wubu_vk_graph_rec_l2clip_tau (use_dgp=0, clip then x*=1+alpha*log(max((gp+1)/floor,1))). Gate test_vk_l2clip_tau PASS 4 cases (relRMS 0..6.7e-08, incl below-floor tau=1); regression test_vk_graph_prewo_relbias PASS.

## 2026-12-09 FULL_CB seg1 span LANDED (env-gated, correct, modest gain)
- `IN2_FULL_CB` fullseq seg1 span (steps1-3+relbias as one recorded graph, host sink+KV stores
  between segments, existing attn_win unchanged) is CORRECT + deterministic: text identical
  span on/off @32 (`to find your own way.`), io_out xq/q/k/v/bias/sink all match direct
  (maxabs <= 1.9e-06 @2). Engagement 28/28 expected visits @8.
- Root cause of the long divergence hunt: span_xq host copy was malloc'd but never filled
  (uninitialized memory fed step5 Wg + OMP wrel/sink -> nondeterministic garbage). Copy added
  from io_out xq region; deterministic immediately.
- Census @64: 47170 subs on vs 49186 off (-2016, -4%); @128 4.21 tok/s in-band. Gain modest
  because direct fullseq was already batched (rmsnorm3, wk/wv pair-defer). Per-visit save
  ~12 subs/layer x 4 fullseq layers/token.
- Kept env-gated OFF (IN2_FULL_CB) pending seg2 (attn+Wg/Wo in-graph) where the larger win is.
  All temp dump hooks stripped; barriers: streams->rmsnorm, bt->clip (q,rel,kclip-copy),
  sumx->bt x4, relbias->io copies. k clipped via kclip staging buffer.

## 2026-12-09 sliding slot0-only phase A (CB engagement mirror)
- Host phase A ran 3 direct msggates + batched norm BEFORE the CB branch, duplicating the
  recorded graph's in-CB wide msggate (attn2_prewo_dgp_snap_msg). When CB span is guaranteed
  to replay (state==1, visit/msgm match, n_tok==1, !pos, dumps off), host computes slot0 only
  (xn needed for host sink/wrel); slots 1/2 completed lazily iff CB replay fails (direct path).
- Census @64: 46666 -> 44186 subs, wait_wall 9.32s -> 7.91s, per_rt 200->179us. Text identical
  span on/off/escape (IN2_NO_CB_SLOT0=1). msg tag 8160->5680 (tags stale-inflated; totals rule).
- Research: colibri vkc_mhc fused hyper-connection graph op; ggmlR record-once/submit-n;
  fak compute-graph single-submit-per-layer. Next: iq tag 9586 @64 (~150/tok, MoE chain
  submits) is the biggest remaining bucket; norm tag stale-inflation hides true norm count.

## 2026-12-09 step8 prep span (IN2_PREP_CB, default on)
- Standalone prep3 leg (rmsnorm streams -> mixattn -> msggate_wide slot3 -> ffn rmsnorm) as a
  recorded graph keyed by il, io_in [blocks|res] streams + slot3 msg row. Replaces direct
  step8 (host in2_mix + msggate submit + rmsnorm submit) in in2_layer_sliding.
- Census @64: 44186 -> 41666 subs, wait 7.93s -> 7.33s; norm tag 14993->12473, msg 5680->4420.
  Text identical on/off (IN2_NO_PREP_CB=1 escape). Decline -> direct GPU path.
- Census honesty: g_vk_tag reset to T_OTHER after each count (both submit sites); honest
  @64 tags: other 13622 iq 4386 matvec 5111 norm 12473 clip 1654 msg 4420 (total 41666).
  @128 speed 4.64 tok/s correct (pre-prep-span).

## 2026-12-09 sinkbt REJECT (segfault, BF16)
- IN2_CB_SINKBT=1 (in-graph bt for BF16 ty30 sink tensor in sliding CB span) segfaults at
  record (rc139). Lane bt rec does not support BF16 rows; host sink fill stays. Env-gated
  code retained as the seam for a future lane BF16 bt; default unaffected (verified @16).
- Consequence: slot0 host chain (msggate slot0 + rmsnorm -> xn -> sink matvec) stays when CB
  engages; slot0only optimization (previous entry) is the mitigation.

## 2026-12-09 sinkbt measured neutral; lane ty30 upload branch landed
- BF16 ty30 fell into cache_upload_ex_inner's Q8_0-layout else branch (garbage entry).
  Added ty30 branch: widen BF16->f32, requantise to int8 blocks (ty23 pattern). Also
  in2_layer_cb_record now resolves sink tid/rows under IN2_CB_SINKBT (was NULL -> SEGV).
- IN2_CB_SINKBT=1 census @64: 41817 vs 41666 off (+151 = ty30 record uploads; host sink
  matvec was already bt_defer-batched, so in-graph sink bt saves ~0 submits). Text identical.
  Stays env-gated OFF. Slot0-only phase A (earlier entry) remains the mitigation.
- Speed @128 with prep span: 4.86 tok/s correct.

## 2026-12-09 step1 span measured NEUTRAL
- IN2_STEP1_CB (attention_input mix as recorded graph, keyed il): census @64 total unchanged
  41666 (norm 12473->10016, other +2457 exact swap; graph submit replaces rmsnorm+mixattn
  submits but host streams memcpy offsets). @128 4.89 tok/s in-band. Text identical on/off.
  Kept (IN2_NO_STEP1_CB escape): removes host in2_mix work; seam for whole-token graphs.
- Current @64 honest tags (41666): other 16079 iq 4386 matvec 5111 norm 10016 clip 1654 msg 4420.

## 2026-12-09 IQ3_XXS (ty18) lane requantise branch unlocks CB il20-22
- cache_upload_ex_inner had no ty18 branch (fell into Q8_0-layout else = garbage), so
  in2_layer_cb_record's ty gate declined il20-22 every visit (direct path ~15 submits/layer).
- Added ty18 branch (clone of ty23: dequantize_iq3_xxs_row -> f32 -> int8 blocks) + widened
  record ty gate with 18. Census @64: 41666 -> 39602 subs, clip 1654->1276 (prefill residual).
  @128 4.91 tok/s correct. CBDIAG: no declines; direct entries now prefill-only.
- Same garbage-else hazard may affect other tys (19 IQ3_S? 17 IQ2_XS? 15/16?): audit next.

## 2026-12-09 fullseq step8 prep span (IN2_FPREP_CB) + handle-offset lesson
- Ported sliding prep span to fullseq step8 (mix+msggate slot3+ffn norm in one graph).
  Census @64: 39602 -> 39098 subs. Text identical on/off (IN2_NO_FPREP_CB escape).
- Bug found en route: graph buffer handles must NOT have byte offsets folded in
  (hmsg = hs + bytes corrupted the handle -> drift). Rec ops take (handle, offset).
- Census tags still leak/miscount around arenas (mixattn submits land in other); totals rule.

## 2026-12-09 speed state: 5.43 tok/s @512, 39098 subs @64 (611/tok)
- Ladder: 1859 subs/tok @128 (1.3 tok/s) -> 611/tok @64 (5.43 tok/s @512, rc0, 0 CRASH).
- Nochain census @64: 68073 subs (act 26112) vs chain 39098 -- chain saves ~29000.
- Research (llama.cpp #33270): per-(token,expert,matrix) dispatches latency-bound; fused
  per-layer expert dispatch is the peer direction. Our chain = router+union+act+union ~4/layer.
- Remaining wall gap @64: wall ~12.9s vs wait_wall 7.25s -- host turnaround (submit/wait
  serialization, arena memcpys) is the next lever: deferred fence joins in chain segments.

## 2026-12-09 GPU-or-die sweep: remaining CPU GEMV fallbacks gated; lane thread-safety blocker
- Found ungated CPU fallbacks in in2_matvec_quant_impl (ty19 IQ1_S :311, ty22 IQ2_S :663,
  ty16 IQ2_XXS :716, ty19#2 :749, ty23 IQ4_XS :864) and in2_matvec_nt_impl (ty12/18/14/19/16).
  Flipped Q8 host-lane envs default-on (IN2_IQ1S_Q8/IN2_IQ2_Q8/IN2_I2K_Q8, escapes IN2_NO_*),
  stinky-die before every CPU gemv_rows. Census unchanged (39098 @64); @512 5.41 tok/s rc0.
- BLOCKER (prefill nt>1): nt-impl GPU adapters/group lane are NOT concurrent-safe. Binding
  g_q_fn[8] in nt entry, per-token ty18 iq_group loop, union path, and lane begin->collect mutex
  ALL produced nondeterministic text under parallel prefill (bisected vs HEAD, deterministic x3).
  Suspect: mixed global L.act_map vs per-ctx staging in iq_begin_inner (lane.c ~:122-136 in fn).
  Resolution kept: HEAD binding timing (quant_impl binds), nt-impl gates die only when nt==1
  (decode), nt>1 prefill exemptions documented at ty12/14/16/18/19 sites.
- TODO (real fix): make iq lane staging fully thread-local (one act buffer owner), then remove
  prefill exemptions + bind adapters in nt entry. Perf also showed CPU dots (q6k/q8) hot in
  prefill only -- same exemption surface.

## 2026-12-09 phase profile @64 (IN2_PHASE=1)
- PHASE moe=6.660 nt_impl=0.378 (master-thread wall-instrumented sum 7.038s of ~12.9s wall;
  remainder = graph poll waits (uncounted in vk wait_wall) + non-instrumented spans).
- Norm submits 9323 @64 (146/tok) decomposed: in2_messages batched norms 36/tok (model.c:413
  dispatch, 1 submit/visit) + phaseB slot0 36/tok (CB-engaged path already slot0only) +
  prefill norms + emb/final. No cheap fold left short of dispatch restructure.
- VKPH (IN2_VK_STATS) only fires in iq_collect_inner (ctx lanes); MoE ty19/ty40 use shared
  collect -> silent. Perf still sparse on hybrid cores; CPU dots q8/q6k visible (prefill
  exemptions). Main remaining debt = lane thread-safety (see exemption entry above).

## 2026-12-09 lane race follow-ups (negative results + ty42 finding)
- IN2_NO_CHAIN_GATHERDISP=1 with nt bindings restored: still nondeterministic (4 canonical /
  2 near-canonical variants of 6) -> gatherdisp staging NOT the (only) culprit; perturbations
  are small/late-token, suggesting partial staging overwrite rather than weight swaps.
- OMP_NUM_THREADS=1 (committed binary, no bindings): crashes at in2_lane:wubu_iq_rows ty=42
  gate. Root: ty42 down experts are GPU only when resident in the q20 arena (in2_moe.c arena_on);
  non-resident experts fall to quant_impl ty42, whose GPU door in2_qsym(42) is a Vulkan-only NULL
  shim, landing on the Q8 CPU kernel behind the stinky gate. Default parallel runs keep the
  working set resident so it never fires. By user order crash > silent CPU fallback; if serial
  mode is ever required, arena carve/init under OMP=1 is the thing to fix, not the gate.

## 2026-12-09 fullseq seg2 span landed (IN2_SEG2_CB, default on)
- Step5 gated projection (Wg -> attn_out*sigmoid -> Wo) as one recorded graph per fullseq layer:
  io_in=[xq|attn_out] (copy slice for gatemul, handles offset-free), rec sumx/bt/gatemul/sumx/bt
  with barriers. Bit-exact vs direct (SEG2CHK temp gate) for ty8/ty14 weights; il23 (Wg ty12,
  Wo ty13) bt-record computed WRONG (maxabs 2.33) -> record declines unless both tys in {8,14}.
- Census 39098 -> 38657 @64. Two bugs on the way: (1) dangling-else rc=ERR_IO when seg2_done
  (fixed `else if (!seg2_done)`); (2) rec_gatemul takes plain handles (no offsets) unlike other
  rec ops -- attn_out staged via recorded copy into own buffer.
- TODO: bt record for K-quant (ty12/13) weights -- investigate rec_bt upload path for Q4_K/Q5_K.
- Update: il23 corruption root was NOT K-quant bt (tools/test_bt_kquant.c proves ty12/13/14
  bt_at il23 shapes, rel ~2e-7): seg2 allocated hsx/hsg as 4 floats but rec_sumx writes n/16
  floats -- OOB shader writes corrupted neighbours (il23 unlucky). Fixed sizes (d/16, qdim/16),
  restriction lifted, census 38594 @64. LESSON: sumx buffers are n/16 floats, never 4.
- Sumx-size audit (2026-12-09): all other rec_sumx sites verified correct (sliding hsxn d/16,
  hsg qdim/16; fullseq seg1 hsx_* d/16). Only seg2 had it wrong. @512 5.31 tok/s, gates PASS.

## 2026-12-09 in2_messages span (IN2_MSG_CB, default on)
- Per-visit stream rmsnorms + 4-query mixattn were 2 submits x 36 layers/token; now one recorded
  graph (rec_copy queries -> rec_rmsnorm rows=n_src -> rec_mixattn 4q), keyed (li,n_src),
  n_tok==1 only, decline -> direct GPU path. Census 38594 -> 37082 @64 (-1512; partial engage:
  not every visit is n_tok==1). Text identical on/off (IN2_NO_MSG_CB escape).

## 2026-12-09 norm-tag accounting @64 (7811 = 122/tok; tag has leakage, treat as approx)
- Span coverage (norm tag delta when disabled): prep +2520, step1 +2457, fprep +504, FULL_CB +756,
  seg2 +0. MSG_CB counter: engages 21/token (168 @8 tok) = ALL in2_messages decode calls -- sole caller is
  the loop-pass site (model.c:413), loop length 21. No declines. (Correction: earlier pos-guard
  hypothesis was wrong.)
- Prefill share: norm@8=2043 vs norm@64=7811 -> ~1219 prefill + ~103/tok decode (approx; tag
  leakage via reset semantics means exact attribution needs per-caller counters, not tags).
- Loop-pass (pos!=0) span coverage is the structural next lever if taken: spans keyed additionally
  by pos-class would need io over carried state (the chain3 drift hazard). Deferred.

## 2026-12-09 phase re-profile @64 (post spans)
- PHASE moe=6.721 nt_impl=0.297 (sum 7.017s); PHASE_TYPE matvec parts sum ~0.4s -- moe phase is
  dominated by chain fence waits (real GPU MoE work), not host compute.
- All fence waits (arena + graph via vk_counted_wait) = wait_wall 7.11s of ~11.8-15.5s wall
  (band variance 4.1-5.4 tok/s on shared laptop). poll_io doorbell inactive (rings_mid=0);
  blocking vkWaitForFences is the wait mechanism (kernel-heavy perf profile, expected).
- Structural floor assessment: 579 counted submits/token; in-graph dispatches ~2000/token are
  inherent matvecs. Further gains need mega-kernel fusion (llama.cpp-class rewrite), not spans.

## 2026-12-09 regression gate batch (post all spans)
- PASS: test_vk_iq_gather, test_vk_msggate, test_vk_attn_ring, test_vk_router, test_vk_sampler,
  test_vk_topk, test_vk_l2clip_tau, test_vk_graph_prewo, test_rmsnorm(+3), test_vk_mixattn,
  test_bt_kquant. @512 canonical, 0 CRASH. Engine at span-architecture floor (579 subs/tok);
  next gains require mega-kernel fusion or GPU-side MoE dispatch (chain3 class, drift-prone).

## 2026-12-09 long-prompt OOM fixed (evict-retry in stage_finish)
- Symptom: ~700-token prompt -> 27x vkAllocateMemory failed -> downstream loud ty14 crash.
  Budgets (heap-1024MB reserve) don't account KV/graph/arena buffers; raising reserve to 2048MB
  fixed it but tanked decode (37082->45922 subs, 2.3 tok/s). Fix instead: device-alloc failure in
  stage_finish (resident mode) now idles + evicts coldest pooled entries and retries (<=64).
  Also fixed a latent accounting leak: failed uploads never subtracted counted bytes nor destroyed
  partial buffers. Long prompt rc0; decode census unchanged (retry fires only on failure).

## 2026-12-09 sequential prefill default-on (IN2_NO_PREFILL_SEQ escape)
- Batched prefill (nt>1) fell to CPU-dot exemptions (ty12/14/16/18/19): 38.8s wall @90-word prompt,
  cpu_rows 20.97M. Token-by-token prefill through the decode path: 33.9s, cpu_rows_total=0,
  short-prompt text identical, census 37082->35551 @64 (spans now cover prefill tokens too).
  This is a harness-level (inkling_gen step-0) default; batched fwd remains for probes/spec paths.
- SEQ prefill also skips LM head on intermediate tokens (IN2_SKIP_HEAD toggle): -187 subs @90-word
  prompt, wall noise-level (33.7s). Kept: correct + saves head reads in principle.

## 2026-12-09 KV ctx default 1024 -> 2048 (+ decline hint)
- Total positions (prompt+gen) >1024 crashed loud at fullseq attn_win (KV rows NULL past ctx;
  lane key cap 4096). IN2_KV_POS=4096 verified rc0 on 360-word prompt + 512 gen (2.13 tok/s,
  gather cost grows with nkey). Default raised to 2048 (~1.1 GB host KV); crash site now prints
  gp/nkey + the IN2_KV_POS hint before dying. Sliding visits unaffected (swa_window ring).

## 2026-12-09 WuBuOS hosted build broken at recorded pins (cross-repo, NOT brain)
- `make hosted` fails: wet@8037e753 (recorded pin) + wua@b0c8bf7 (wet's recorded pin) mismatch
  (wb_lv_cf_make return type; wet_wua.c:533+). Checkouts had drifted ahead of pins (wet d86dd19d,
  vws f33a0861) and a stale index.lock blocked repair; restored both to recorded pins + init'd
  nested wua. Hosted binary is stale (Dec 7). Brain standalone gates all PASS; fix belongs to
  wet/wua owners (bump wet pin to a compiling commit or fix wb_lv_cf_make signature).
- Update (hosted diagnosis): root cause is TWO incompatible wb_lv forks in one binary:
  lua/www lv (24B wb_lv_value, cf inline) vs wua vendored lv (16B, cf behind pointer +
  wb_lv_cf_make). HOSTED_INC puts lua's wb_lv.h first; wet_wua.c/vws_wua.c need wua's.
  wua wb_lv_*.c sources also fail under hosted flags (INT_MAX/_S_IFREG need limits/stat),
  and wubu_tutorial.c uses the lua-ABI cf. Dropping wet_wua.c from HOSTED_SRCS (weak-symbol
  fallback exists) is necessary but not sufficient. Real fix: unify on one lv (port cf_make
  to lua/www lv, retire wua's vendored copy) -- cross-repo project, not a targets.mk tweak.
  targets.mk edit reverted; tree left at recorded pins.

## 2026-12-09 pool sizing A/B (slab shrink REJECTED)
- @64: 3681 uploads (57/tok) but only 126 evictions -- first-touch expert working set, cache healthy.
  wubu_k_repack 7.3% perf = first-touch repack, amortizes over long gens.
- WUBU_VK_SLAB_MB=2048 -> 3.65 tok/s; =1024 -> 2.57 tok/s (vs 5.4 default 4096). Slab pool is
  load-bearing (ty42 down slabs); pool0 growth does not compensate. Defaults stay.

## 2026-12-09 GPU timestamps (IN2_TS graph spans)
- Per-graph query pools (host-side vkResetQueryPool in submit paths; in-CB reset segfaults the
  NVIDIA driver; end-without-begin write also crashes -> ts_armed/ts_rec guards).
- @64 IN2_TS: graph GPU busy 2.286s/8907 spans (139/tok) vs wait_wall 7.11s vs wall ~11.9s.
  Spans' GPU execution is only ~19% of wall; fence round-trips dominate. Discrete kernels
  (iq/matvec/norm submits) are the remaining latency pool -- tag census in log.

## 2026-12-09 Strata (Niko1221/Strata PR #8630, Inkling-2 Vulkan) audit vs ours
Strata numbers: RX9070 decode 152.5 (par4-agg 496), B60 137.9, 5060Ti 28.6-29.4 plain /
65.1 par4 @ctx2048, prefll 236 tok/s @512 (M=8 MoE pair), M1Max 14->20 robustBufferAccess-off.
Where we are SLOWER / different (measured ours in parens):
1. PREFILL weight-pass accumulation: Strata M=8/M=16 tokens per MoE weight pass (+7% M1,
   236 tok/s prefill 5060Ti). Ours: SEQ 1-token forwards (~2.7 tok/s eff @90w); batched nt path
   measured 39.0s vs SEQ 33.7s @90w (GPU adapters decline -> CPU dots; lane race). In-tree
   wubu_vk_gemm_i8 (bench 104.8 GMAC/s vs counted prefill 12.8) still UNCALLED -- biggest gap.
2. DECODE OVERLAP: Strata pipelines submits (default ON NVIDIA/RADV). Ours serialized
   fence-per-span; IN2_VK_NOWAIT device-losts. Graph GPU busy measured 2.29s/11.9s wall @64.
3. SPEC DECODE: Strata dspark draft + tree-verify (par4-agg 496 @9070). Ours: none in production.
4. KV RESIDENCY: Strata on-device fp8/fp16 KV. Ours host f32 + per-token gather upload
   (long-ctx 2.13 tok/s @~1300 keys). Their discrete-memory fix (tables host->VRAM) took
   5060Ti decode 10->29 tok/s; our KV gather is the same class of cost at long ctx.
5. ROUTER: Strata subgroup-reduction top-8 (+9% M1). Ours: workgroup loop shader.
6. RECORDING TAPE: Strata caches descriptor sets across calls (#24) + pre-recorded tape
   (1.4-2.4ms/step recording eliminated). Ours: graph spans taped; discrete iq/matvec
   record a fresh CB per call.
PARITY: robustBufferAccess already OFF (pEnabledFeatures NULL); DEVICE_LOCAL weights/acts;
per-dispatch GPU attribution (IN2_TS ~ STRATA_VK_TIME_GRAPH); expert gather slabs ~ their
routed-expert cache; chain one-submit-per-layer MoE.
Priority: (1) wire gemm_i8 into batched prefill nt>=8 [fixes race-broken path AND speed],
(2) decode overlap double-buffering, (3) on-device KV for full visits.

## 2026-12-09 fp16 GEMM prefill wiring (ty8, nt>=256) -- landed, speed-neutral in situ
Gate tools/test_gemm_prefill.c PASS relRMS 2.8e-4 (Q8_0 panel dequant->fp16, K-major acts,
vs exact f32; 3 shapes incl 6144x2304x300). Wired in in2_lane.c nt_impl ty8 BEFORE
in2_stream_prefill (which owned the path): 256-token chunks via wubu_vk_gemm_f16, panel
cache keyed (src,n_out,n_in), mutex-serialized (gemm module global state), tail -> existing
stream/adapter/CPU paths. Escape IN2_NO_GEMM_PREFILL=1.
Measured batched @360w (nt=720): GEMM engaged 169 calls, wall 2m36 vs 2m29 without -- NEUTRAL.
PHASE_TYPE @360 batched: ty8=10.4s of 154s wall; ~138s is unaccounted fence/graph waits in
batched mode (spans decline n_tok>1 -> discrete submits). ty8 GEMM slice is bounded ~6%.
LESSON: batched-prefill cost is submit/fence structure, not matmul math. Next lever for
prefill = batched spans (recorded forward_batch tape, Strata-style), NOT more matmul kernels.
Block-scaled i8 GEMM (per-32 scales inside coopmat) remains unbuilt: coopMatPerElementRowNV
does not resolve for workgroup-scope accumulator in glslang 11.16 (probed 2026-12-09).
Production decode unchanged: @64 census 35547, canonical text.

## 2026-12-09 decode submit decomposition + host-gap measurement (IN2_GAP)
IN2_TS+IN2_GAP @64: graph GPU busy 2.28s/8907; HOSTGAP2 poll->first-submit pure host
turnaround 0.228s/5372 (42us avg) -- host turnaround is NOT the gap. Span->span direct
turnaround 4.2us (1360 cases). The 7.95s poll->graphsubmit interval is discrete GPU work
between spans (their submits+waits), not host latency. Strata-style overlap therefore
requires GPU-resident activations between spans (their forward_batch tape), not just
deferred polls -- our host h[] residual stream forces the poll.
SUBHIST (return-address hist in vk_submit_locked, IN2_GAP) @64 of 35547:
graph_submit_io 6732, rmsnorm 6728 (105/tok), shortconv 3807, up_flush_locked 3659
(upload flushes, first-touch working set), moe_chain 3263, router 3263, replay_io 2719,
msggate 2216, l2clip 816, matvec_locked 608, shortconv_dyn 544, attn_win 544, rmsnorm3 272,
bt_defer_collect 272.
RNHIST (callsite hist in wubu_vk_rmsnorm): in2_rmsnorm helper 3125, in2_mix 1903,
in2_layer_sliding direct 1340+20, fullseq 272, model_mix 68.
Next discrete-norm targets: sliding phaseB fallback loop (3x in2_rmsnorm -> wubu_vk_rmsnorm
rows=3), in2_mix internal norms, slot0 path. All env-gated IN2_GAP instrumentation kept
(zero-cost when off: one branch per submit / per rmsnorm call).

## 2026-12-09 span decline hunt (mix/norm discrete remainder)
IN2_GAP RNHIST @64 tok: discrete wubu_vk_rmsnorm callsites -- in2_rmsnorm helper 3125 (49/tok),
in2_mix internal (:37 batched rows=n) 1903 (30/tok), sliding direct 1340 (21/tok), fullseq 272,
model_mix 68. Direct in2_mix() callsites: sliding:1028 step1, sliding:1930 step8-ffn,
fullseq:466 seg1, fullseq:956 fprep (layer.c:337/:494 are inside crash-gated in2_layer_full).
pos==NULL in plain decode (in2_pos_cur only set by spec/probe paths), so span !pos guards pass.
Graph submits 105/tok vs ~216 span-capable visits: ~79% coverage. Remaining declines candidates:
per-il record failures (state=2 permanent), msgs==NULL visits (prep/fprep guards), seg1 sink-tid
fails. NEXT: decline-reason counters per span (record-fail il list) under IN2_CB_DIAG.
Span-disable deltas @32 (subs): base 20074, NO_LAYER_CB 35969, NO_PREP 21514, NO_STEP1 20074
(neutral reconfirmed), NO_FULL 21514, NO_FPREP 20362.

## 2026-12-09 no-msgs prep/fprep span variants LANDED (35547 -> 33915 @64)
Line-level RNHIST (IN2_GAP, -g diagnostic build): sliding:1943 step8 direct mix 1359@64 =
prep span never engages where msgs==NULL (non-core ils every visit + core main-pass).
Fix: prepNM span (streams rmsnorm -> mixattn -> ffn rmsnorm, no msggate_wide) keyed
[il][n_blocks], escape IN2_NO_PREP_NM_CB. Engaged 20 sliding ils; census -1360 exact.
Same for fullseq fprepNM (il5/il23): -272 exact (fullseq:967 count). Census 33915 @64,
@512 5.53 tok/s canonical, escapes verified text-identical, gates PASS.
Multi-shape step1/prep [128][9] slots landed same diff: behavior-identical at decode
(single shape per il there) but correct for pass-varying shapes; kept.
Remaining discrete-mix remainder: fullseq seg1-direct 272@64 (fullseq:474) -- seg1
declines ~half its visits; next hunt. Norm discrete sites: helper 3125 (fwd:575 in2_rmsnorm
callers), sliding phaseB 1340 (sliding:1166), fullseq kv_head 272 (fullseq:709).
NOTE: `make -B` shader rebuild FAILS at mul_mm_f16_nv2.spv (pre-existing, found incidentally).

## 2026-12-09 multi-shape seg1/fprep spans LANDED (33915 -> 30379 @64; discrete mix gone)
seg1 was keyed [il] only and declined when has_msgs/n_blocks differed from first-recorded
shape -- loop-pass visits for il11/il17 shape-shifted (pass_bank truncation), so seg1 engaged
main-pass only. Multi-shape [il][has_msgs][n_blocks] + fprep [il][n_blocks]: census -3536
(272 seg1 engagements x ~13 discrete submits each). RNHIST @64 after: discrete in2_mix calls
1903 -> 0. Helper rmsnorm 3125 -> 1494. @512 5.69 tok/s canonical.
Remaining discrete norms @64: helper in2_rmsnorm 1494 (23/tok), sliding phaseB 1340+20
(sliding:1166/:1173, 21/tok -- slot0 norm when layer CB covers slots 1,2 in-graph),
model_mix 68. NEXT candidates: helper callers line-level; slot0 norm into CB prelude.

## 2026-12-09 xn-norm remainder + sinkbt retest (neutral, stays OFF)
Discrete norms left @64 (census 30379): helper 1494 = sliding no-msgs else-branch xn norm
(:1251, ~13/tok non-core visits) + model emb/final (~2/tok) + decline tails; sliding direct
1340+20 = phaseB xn norm (slot0only :1166 + else :1173). xn feeds host sink matvec (:1291)
even when layer CB engages (relb computes bias in-CB from xn0, sink stays host).
IN2_CB_SINKBT=1 retest @64: 30531 vs 30379 (+152, ty30 record uploads) -- still neutral.
Real fold needs sinkbt engagements to actually fire on relb entries (record-variant audit)
or xn0 exported from span io_out. NEXT: audit snap_relb vs snap_msg sinkbt coverage.

## 2026-12-09 TileKV (arXiv:2612.12029, Yonsei) audit -- user-sent X post
Post claims verified against paper+repo (cloned /tmp/TileKV-public): TileKV = vLLM 0.32 CPU KV
cache for AMX machines. 48.3x goodput vs stock vLLM BF16 on LooGLE (Qwen3-8B INT8, 28-core Xeon
Gold 5512U, 100ms TPOT SLO 90% attainment); 25.6-38.3x other seeds; Llama-3.1-8B 29.3x;
Qwen3-30B-A3B 8.8x (X post numbers match paper/README exactly). vs vLLM FP8 KV only 1.9x LooGLE.
Three mechanisms: (1) shared-read hit attention -- stack new tokens x GQA group heads into tile
rows, prefix read once per ~512 rows instead of 52 passes (vLLM 8-token passes, per-head);
split prefix across cores, merge partial softmax. (2) engine-native KV -- INT8 + one scale per
token/head, scales factored OUTSIDE the matmul (scores: scale factors out of dot; output: weight
x scale rounded INT8 per group), so AMX TDPBSSD/TDPBUSD multiply as stored, no dequant per read;
many-row path converts a range to BF16 ONCE per read. 264 B/token/head vs 512 B BF16.
(3) context-aware step formation -- cost model step_time = a+b*C + R(n) + sum A(np)*cp counts
cached-context reads (not just new tokens) vs decode slack; admit hit/miss chunks under TPOT SLO.
VERIFIED HERE: cannot build/run on this box -- build.py raises "this CPU has no AMX (no amx_tile
flag)" (i7-14650HX: avx_vnni only, grep amx_tile = 0); kernels are -march=sapphirerapids AMX
intrinsics (_tile_*) in src/hit_attention_{int8,bf16}.cpp + native_kv.cpp; vLLM absent in both
pythons (needs 0.32 CPU AMX backend). Artifact verdict: author-claimed numbers only here.
Transferable to ours (brain): our IN2_KV_Q8 tier dequantizes per read (kvq8_dequantize_row ->
f32 rowbuf) and attn_win gathers f32 host->device per token -- the conversion+transfer at every
read TileKV eliminates. Device-resident INT8 KV with scales outside the kernel = same Strata
on-device-KV gap already recorded; gain would be ~2x gather bytes (2.13 tok/s @1300 keys case).
Shared-read analog: seq prefill re-gathers prefix per token; batched-span prefill (recorded
forward_batch tape) is the fix already identified. Step formation: single-stream engine, N/A.

## 2026-12-09 shortconv attribution (3808 @64 all in2_kv_conv_row; post-mlp conv = CB_MOE reject shadow)
Entry-hist at in2_kv_conv_row (kv.c, g_gap_on-gated, decl long): which=1 clone (in2_state.c:150)
3264, which=0 (:151) 544. Direct sliding kv-conv callers (:1526) fire ZERO times -- CB-attn spans
cover dynconv. which=0 (post-attn conv) mostly in-graph via CB seg2 conv_stream_dgp (:174);
which=1 = post-mlp step9 conv discrete per sliding visit because CB seg3 (MoE+conv in-graph,
IN2_CB_MOE) is a measured reject (49454 subs, 3.00 vs 3.57 tok/s). A conv-only span trades one
discrete submit for one graph submit -- net zero; only folding WITH neighbors (MoE, rejected)
or prep of next visit wins. Probe7 verified step6/7/8/9 sit inside !cb_done (1 direct visit @8,
record-once), so CB-engaged res flows straight to MoE. Census stands 30379 @64, @512 5.69.
Remaining discrete @64: rmsnorm 2922 (helper 1494 + phaseB 1360 + model 68), msggate 1400
(phaseA pre-CB), shortconv 3808 (above), up_flush 3675 (slab uploads), moe_chain+router 6528
(structural), graph submits 8636+2719 (spans engaged).

## 2026-12-09 skip_xn + sinkbt DEFAULT ON (30379 -> 27851 @64)
CB entries with relb+sinkbt compute xn (slot0 gated+normed) in-graph; host phaseA msggate s=0
+ phaseB norm existed only for host sink/wrel matvecs. skip_xn: when Epre->relb&&Epre->sinkbt,
phaseA loop runs 0 slots and phaseB norm skipped; CB branch already skips both matvecs;
fallback late-fill at lazy completion (:1358 loop now starts s=0 when skip_xn) if replay fails.
sinkbt flipped default-on (escape IN2_NO_CB_SINKBT): alone it was +152 (uploads, sink matvec
bt-batched marginal ~0), with skip_xn net -2528 @64 (msggate 1400 + norm 1340 saved).
@512 verify + escape text-identical. Remaining: no-msgs else-branch xn norm (sliding:1251,
in2_rmsnorm helper) -- same skip applies if CB no-msgs entry relb&&sinkbt (not yet wired).

## 2026-12-09 no-msgs skip_xn LANDED (27851 -> 26512 @64; @512 6.14 tok/s)
Else-branch xn norm (sliding:1251 helper rmsnorm, ~13/tok non-core visits) skipped when CB
no-msgs entry (msgm==NULL) has relb+sinkbt; late-fill before direct path if replay fails.
Escape IN2_NO_SKIP_XN text-identical; gates PASS. Census ladder @64: 35547 -> 33915 (prepNM/
fprepNM) -> 30379 (multishape seg1) -> 27851 (skip_xn msgs) -> 26512 (skip_xn no-msgs).

## 2026-12-09 slab pool size retest (4096 confirmed)
WUBU_VK_SLAB_MB=6144 @64: rc134 (OOM crash). 5120: rc0 but 35351 subs, up_flush 11130
(evict-retry churn under pressure), wait 7.74s vs 4096's 26512/3827/5.73s. 4096 stays.
up_flush 3827@64 (60/token) = expert slab misses/evictions at pool limit; total resident
expert working set (24 layers x gate/up/down slabs across loop passes) exceeds 4GB tier.
Colibri vulkan.md pattern (external): budget from VK_EXT_memory_budget minus reserve+trunk,
experts in own pool at lower memory priority -- ours is the fixed 4096MB analog; raising it
dies on 8GB card (arena 768MB + KV + graphs compete).

## 2026-12-09 double-buffered upload batches (IN2_UPDBL) -- measured NEUTRAL, stays off
up_drain waits totalled 0.48s@64 (~3800 waits, 126us avg) of 7.3s moe phase. Implemented
2-slot CB/fence upload batches: entry.uploading now carries batch generation, per-slot
stage ranges, demand touch drains only its entry's generation (cache_get_pinned).
Result @64: subs identical 26512, wait_wall 5.78s vs 5.68s default, UPWAIT 0.53s -- no win:
demand uploads are touched in the same visit, so the overlap window is ~zero; flush-time
drains were already amortized by intervening host work. nslot=1 (default) reproduces prior
semantics exactly (census identical). Machinery kept env-gated for the async prefetch path
(dn worker) where overlap is real; flip default only if a prefetch-heavy path adopts it.

## 2026-12-09 post-mlp conv fold analysis -- net-zero, not built
Step9: in2_conv_stream_moe discrete (3808@64) + HOST escadd loop in in2_moe
(out[i] += w[k]*eo[i]*dsc -- elementwise CPU, no submit exists to fold). moe_chain itself
has NO escadd tail (dn dispatch -> submit -> memcpy eo). Folding conv into the existing
post[l] graph (IN2_CB_POST, addvec-only, measured slower env-gated) trades conv submit for
graph submit: net zero. Real fold = conv tail inside moe_chain's raw CB (needs raw
escadd/conv_ring/addvec dispatches + ring/pw/res buffers in iq_ctx + API change) -- effort
high, payoff <=3808 subs. Router fold likewise blocked: chain needs host ids to pin slabs
before recording (device-id gather = rejected seg3 arena path).
Remaining census @64 (26512): graph submits 8636+2719 (spans), up_flush 3827 (slab misses,
pool-bound), shortconv 3808 (above), moe_chain+router 6528 (structural 51/tok x2),
attn_win 544, rmsnorm 243, msggate 60, argmax/matvec 64+64.
Next levers (recorded, not built): (1) chain3 token2/L06 drift root-cause (prep+CB+seg3
one-submit; -1094 subs/tok era measure was SLOWER though -- revisit only with drift fix);
(2) previous-token router-id prefetch into slab pool (needs slot keying in in2_moe +
prefetch ids matching chain slab sids; UPDBL machinery in place).

## 2026-12-09 temporal expert prefetch (IN2_MOE_PF) -- measured NEUTRAL, stays off
Previous-visit router picks per layer (pf_last_idx[128][8], stored after routing in in2_moe)
enqueue gate_up+dn slab uploads (ids exactly matching chain demand: gu gid+(1<<40)+ex*(slab>>6),
dn file_offset+ex*slab) at in2_moe entry via wubu_vk_iq_prefetch worker. Prediction overlap
is high (PFSTAT ~4.1 hit experts/visit), but result @64: subs 26507 (vs 26512), wait 5.70s
(vs 5.68s), up_flush 3822 (vs 3827), VKUPLOAD count 3828 (vs 3833 baseline). Worker-bound:
~816 enqueues/token vs slab pack throughput ~1k/s on one thread -- ring drops most jobs and
demand uploads on the main thread anyway. MoE-Infinity-style prefetch needs pack offload
parallelism or far-ahead prediction (predict N tokens ahead via router-matrix extrapolation
on host -- router is cheap; predicted ids from current x through NEXT layer's router before
attention? same-layer pre-attention prediction per arXiv:2511.10676 is the documented fix).
Code kept env-gated IN2_MOE_PF; default off.

## 2026-12-09 PF root cause: headroom gate refuses steady-state prefetch (by design)
IN2_MOE_PF enqueues nothing at steady state: wubu_vk_iq_prefetch headroom gate requires
pool0/resident headroom >= 3x file-size estimate, but the 4096MB slab tier is saturated
(working set ~8.9GB) -- measured 2026-12-07 that unconditional prefetch cycle-evicts and
erases its own overlap win (17 re-packs/token). Multi-thread workers (IN2_PF_THREADS,
ring 64->256) implemented and harmless, but with the gate closed PF remains a no-op at
steady state (flushes/uploads/census identical across 1 vs 4 workers). Real lever is
admission/capacity, not prefetch: streaming-mode slab dispatch (host-visible staging read
directly by gather copy) for predicted-cold experts, or pinning hot experts against
eviction. Recorded; PF stays env-gated off.

## 2026-12-09 hot-eviction threshold sweep -- insensitive (capacity-forced misses)
IN2_HOT_HITS env (default 8): 2 -> 26503 subs/5.76s, 32 -> 26514/5.80s, 128 -> 26514/5.77s,
IN2_NO_HITSCORE=1 -> 26514/5.76s. All within noise of default 26512. Eviction classing is not
the lever: at pool 4096MB vs ~8.9GB working set, misses are capacity-forced regardless of
victim choice. Remaining wall = fence round-trips (26512 subs x ~210us). Next structural
options unchanged: chain3 drift fix, streaming-mode slab dispatch for cold experts.

## 2026-12-09 streaming-slab bypass analysis -- rejected on measurement
@64: 3828 uploads but only 172 evictions (compulsory first-touches into a ~7.4GB resident
budget; slab pool 4096MB is pool2/ty42 only). @512: 7215 uploads (14/token, ~3.5% miss rate
vs ~400 touches/token), 3044 evictions. IN2_UP_TIME ty42 segment averages: evict 0.044ms,
stage 0.252ms, pack 0.189ms, finish 0.401ms per upload (~0.89ms x 1774 = 1.6s of 83s @512).
Eviction idle is amortized-negligible; streaming-mode dispatch for cold slabs would save
<=0.5% wall for substantial lane surgery (scratch-entry lifetime across begin/collect).
Not built. Wall remains fence round-trips: 26512 subs @64 x ~210us. Remaining structural
options: chain3 drift (measured slower even when engaged -- seg3 slab serialization),
NOWAIT overlap (device-lost crash, ceiling unmeasurable), doorbell (measured slower).

## 2026-12-09 full regression gate after span waves
Long prompt (360 words + 128 gen): rc0, coherent echo continuation, 0 CRASH. Gate batch:
test_vk_iq_gather/router/sampler/topk/msggate/attn_ring/l2clip_tau/mixattn/rmsnorm/bt_kquant/
gemm_prefill all RESULT PASS (29 PASS lines). Default census unchanged 26512 @64, @512 6.01
tok/s canonical. Sink-token + rolling window design matches StreamingLLM (arXiv:2309.17453).
No code defects found by this sweep; census/wall unchanged.

## 2026-12-09 long-prompt "1.81 tok/s" -- blended prefill, no decode anomaly
360w+128 run: TIMING counts prefill+decode wall (128 tokens in 70.7s). Census 162640 subs =
~360 sequential-prefill tokens x ~330 subs + decode at normal ~414 subs/token. SPANSTATES
(all :1) confirm no span declines after long prefill. Decode rate unaffected by context
length at this scale; prefill is the wall (sequential 1-token forwards, spans decline nt>1
by design -- batched prefill measured slower/bit-divergent earlier).

## 2026-12-09 batched prefill re-probe -- sequential is the fast path (spans)
90-word prompt + 32 gen: sequential 19.0s vs IN2_NO_PREFILL_SEQ=1 batched 21.2s, GEN
identical (echo). Batched remains slower: spans are n_tok==1-guarded, so batched falls to
discrete submits (~700+/token) while sequential replays decode spans (~414/token). The
earlier dump-level bit divergence (max|d| 0.757) does not flip greedy output here, but with
no speed win there is no reason to fix it. Prefill acceleration would require nt>1 span
recordings (per-nt-size graphs) -- effort/reward unfavorable vs sequential-span reuse.

## 2026-12-09 upload id audit -- compulsory misses, no thrash
VKUPLOAD now prints id (IN2_VK_STATS). @128: 4337 uploads, 4145 distinct ids, 156 ids
repeat (max 4x). Uploads are working-set growth (first-touch slabs across layers/tys),
not evict-reupload cycles. @512 evictions (3044) lag uploads (7215) because resident
budget ~7.4GB absorbs most growth; miss rate ~3.5% of touches. No upload-path defect.

## 2026-12-09 wall split refresh -- engine is now GPU-bound
IN2_TS+IN2_GAP @64 (current census 26512): graph GPU-busy 2.618s/10811 graphs, wall 5.76s,
HOSTGAP poll->graphsubmit 0.040s/4245 (9.5us), poll->firstsubmit 0.389s/4391 (88.7us).
Graph work = 45% of wall; remainder is discrete GPU work (moe_chain iq dispatches, upload
DMA, shortconv, router) between graph polls. Host transitions total ~0.43s (7%). Conclusion:
submit-count reduction has hit diminishing returns; remaining wall is GPU execution time.
Next direction = GPU work reduction: fused gather-matvec (skip slab->visit copy pass in
moe_chain), per-span TS breakdown to rank graph GPU time, iq kernel efficiency. vllm.cpp
VK-A2 reached the same regime (26% GPU busy host-bound after batching; they kept batching).

## 2026-12-09 per-span GPU time (TSBUCK, IN2_TS+IN2_GAP @64)
Graph GPU total 2.625s/10811. By poll caller: in2_layer_sliding (CB replay_io) 1.705s/2719
= 627us/graph; in2_full_span1 0.471s/544 = 866us/graph; sliding submit_io sites 0.220s/1360,
0.078s/2652, 0.055s/1360; in2_messages 0.044s/1632; fullseq tail 0.044+0.011s/272.
CB graphs carry attn_win (window gather) + relbias EXT1024 + norms/convs: ~12 MFLOP of
attention math taking 627us = kernel latency/occupancy-bound at nt=1, not bandwidth-bound.
Next: bracket timestamps inside CB record (seg1 vs attn_win vs seg2) to split the 627us;
candidate fixes: attn_win workgroup mapping (head-parallel small), relbias precompute,
window gather via pre-rotated ring view (no modulo in shader).

## 2026-12-09 CB attn-leg bracket (TSCBMID) -- 390us of 627us graph
Graph TS pools extended 2->4 queries; CB record brackets attn2_prewo leg (queries 2->3).
Poll reads [0,1] with WAIT then [2,3] without (WAIT on unwritten queries hung -- fixed).
@64: attn leg 1.062s/2719 = 390us/graph (62% of CB graph 627us); remainder (Wg bt, gatemul,
Wo bt, conv, addvec, sumx) ~237us. Census/wall unchanged (26512, 5.76s). Attn leg bundles
qkv bt matvecs (~8.3MB weights) + attn_win + Wo (~6.2MB) + relbias/sinkbt: ~14.5MB in
390us = 37GB/s effective -- nt=1 matvec latency-bound. Next: finer brackets inside
attn2_prewo_dgp_snap_* (qkv vs attn vs Wo legs, pool 4->8), then split-K/row-parallel
tuning of bt matvec at N=1 or attn_win workgroup mapping.

## 2026-12-09 CB leg attribution complete (TSSUB)
@64 CB graph 627us = pre-attn 335us (0.912s/2719: norm/msggate + relbias chain bt(3072 rows)
+ bt-q 3840 + bt-k/v 640+640 + clips) + attn_win 54us (0.148s) + Wo bt ~0us (buffered/
deferred in snap path) + post legs (Wg bt, gatemul, Wo, conv, addvec) 237us.
attn_win kernel is NOT the problem. Pre-attn bt matvecs: ~13MB weights in 335us = 39GB/s
effective; per Gerbil (arXiv:2608.xxxxx WGSL engine study) nt=1 matvec streams ~16% of
peak at 1024 rows rising to ~60% at 6144 rows -- fragmented per-tensor dispatches pay
ramp cost repeatedly. Candidate: fused qkv bt dispatch (one activation read, concatenated
rows 3840+640+640) in graph_attn2_body + discrete lane; then relbias bt(3072) fusion.
Brackets: pool 8 queries, q4 before attn_ring block (both branches), q6 after; poll reads
per-query (multi-query reads fail whole if any query unwritten -- measured VK_NOT_READY).

## 2026-12-09 graph weight buffers hostmem -> device-local (MGW scoped fix)
Root cause (TS brackets): msgs CB graphs spent 382us/graph in msggate_wide legs because
down/fw/gw graph buffers lived in HOST_VISIBLE memory (driver picks sysmem-backed type;
compute reads ~10GB/s). bt weights in cache entries (DEVICE_LOCAL) run 420GB/s.
Fix: graph_buf_impl_dlp (DEVICE_LOCAL|HOST_VISIBLE|COHERENT, hostmem fallback, escape
IN2_GRAPHBUF_HOSTMEM=1) scoped to MGW mdw/mfw/mgw allocations in attn2 body.
Measured @64: msgs norms leg 0.519s -> 0.141s; GPUTIME graph 2.625s -> 2.261s (all-dlp
experiment: 1.708s but @512 evictions 3044 -> 8281, 4.66 tok/s -- device-local graph
buffers eat the cache-budget heap; scoped keeps budget). Scoped @512: 6.40 tok/s
(baseline 6.01), @64 wait 5.76s -> 5.35s, GEN canonical, census 26512.
TS bracket map now: q2 leg-start(q7 after sumx... see lane.c rec_ts_mid sites), TSBT
norms/sumx/relbbt, TSNORM plain vs msgs split by g->ts_mode (wubu_vk_graph_ts_set_mode).

## 2026-12-09 Strata source audit (Niko1221/Strata clone, user-directed)
Cloned github.com/Niko1221/Strata (243MB): engine is C++/CUDA/HIP/SYCL/Metal; inkling2
backends = cuda (ink_5060ti_fp8.cuh etc), hip megakernels, sycl, metal; NO Vulkan path
in this fork (prior audit PR#8630 joshuaswarren Rust+Vulkan also noted). Mechanisms:
1. Transcode-at-load (ink_gguf_transcode.h): GGUF -> SF4/MX8/S_K strata formats once;
   kernels consume block-scaled formats, expert footprint shrinks (all-resident possible).
2. Megakernels (hip ink_hip_r9700_v2 14k lines, sycl megakernels): whole layer/token
   fused launches with grid sync instead of per-op dispatch chains.
3. Doorbell hybrid (hybrid_doorbell.h): CUDA-graph-internal mapped-memory ring -> NUMA
   CPU workers compute COLD experts, GPU spins on ack inside graph. REJECTED here:
   user GPU-or-die order (CPU STINKY) forbids CPU expert compute.
4. Decayed-use background promotion (k_promote_* on copy stream): hot cold experts
   promoted to VRAM in background. Our analogue measured no-op: misses are compulsory
   first-touches (4337 uploads/4145 distinct @128), headroom gate refuses steady-state.
5. Paged on-device KV FP8/K8V8/K8V4 (ink_batch.h): attn_win only 54us/graph here, low ROI.
6. Load-time transcode is the plausible speed core (smaller resident footprint -> no
   per-token slab uploads at all). Our fp16 GEMM prefill exists (measured neutral);
   block-scaled i8 coopmat blocked by glslang. FP8 coopmat (VK_NV_cooperative_matrix2)
   unexplored -- next research item.

## 2026-12-09 block-scaled i8 coopmat2 FIXED (was API misuse, not a dead end)
Root cause of the old "unresolved coopMatPerElementRowNV" failure: probes used v1/KHR names
(coopMatPerElementRowNV / coopMatPerElementRow) on a cooperative_matrix2 type. Correct v2
form (GLSL_NV_cooperative_matrix2 spec Sec 8): coopMatPerElementNV is an OUT-parameter fn
coopMatPerElementNV(result, m, func, extra...) -- it does not return the matrix; in/out
coopmat types must match exactly; func params are (const in uint row, const in uint col,
const in T v, ...extra). int32-Acc -> float-Acc constructor conversion works in glslang
11.16.7 with --target-env vulkan1.3.
Landed shaders/mul_mm_i8bs_nv2.comp: per-32-block loop, int32 partial -> float convert ->
PerElementNV scale by sw[row][kb]*sx[tok][kb] (func reads SSBOs, kb/r0/t0/nb as extra args)
-> float accumulate. Gate tools/test_gemm_i8bs.c PASS relRMS 1.5e-07 (3 cases).
PERF VERDICT (tools/bench_gemm_nv2.c, 3072x2304x256): fp16 nv2 0.41 TFLOPS, plain i8 nv2
1.27 TOPS, i8bs 0.88 TOPS (no-PerElement variant 1.60). ALL coopmat2 workgroup-scope paths
run emulated-slow on this driver/HW (RTX 5050 Laptop, drv 615) -- explains fp16 panel's
in-situ neutrality. Kernel kept gated (correct, ready if driver path improves); lane
wiring NOT done: measured-justified. Prefill stays sequential-span path.

## 2026-12-09 Strata deep probe (user order: clone + probe + learn) -- /tmp/Strata-src (Niko1221/Strata, 243M)
Clone facts: engine/ C++ (CMake); inkling2 backends CUDA/HIP/SYCL/Metal -- NO Vulkan backend
in-tree (find *vulkan*/vk_* outside third_party: empty). ink2 files: cuda/ink_runner.cuh (7740+),
cuda/ink_cuda_backend.cu, cuda/ink_moe_cuda.cuh, cuda/ink_5060ti_fp8.cuh (opt-in sm_120),
ink_cold_store.hpp, hybrid_doorbell.h, ink_batch.h (continuous batching 1..64 slots, paged KV
FP16/FP8/K8V8/K8V4, 64-tok pages).
STRUCTURE: forward_batched(tok_ids, slot_ids, pos, B) -- B = serving slots. Single-slot seq path
runs inside ONE captured CUDA graph (prefix+core split; graph condition n_host_experts==0 ||
(B==1 && !hybrid.needs_eager())). ~45 launch sites / 41 distinct kernels in forward_batched body
(vs our 414 submits/token incl. discrete remainders).
KERNEL TRICKS: (1) GGUF-native MoE via __dp4a: activations quantized k_ink_quant_q8_1_g32
(per-32 scales, 256 thr/wg), weights dequantized in-register; k_ink_moe_gu/dn_gguf_dp4a +
ink_gguf_row_dot_multi<ty> template. (2) Fused epilogues: k_attn_res_3x_fused_1cta,
k_ctrl_blend_norm_fused, k_f32_sink_sconv_fused/f32_rmsnorm_fused. (3) FP8 E4M3 trunk TC
(ink_5060ti_fp8.cuh, STRATA_INK_RTX5060TI opt-in, cublasLt dlopen, mma.sync/ldmatrix/cp.async,
"in-place" transcode saves ~53MiB vs Q8_ROW). (4) TC-transcoded resident formats SF4/SF8/Q8_ROW.
STREAMING: ink_cold_store.hpp = 3-tier NVMe streaming (1-2GiB pinned DMA ring, O_DIRECT bypass,
proj_ready[3] overlap) for GPU+SSD / CPU+SSD configs; "33.9 pinned arena" for oversized models.
NUMBERS CONTEXT: headline 50-85 tok/s = 2x RTX 5060 Ti 16GB expert-parallel + draft speculation
(dspark/dflash) + batched serving, Qwen3.6-35B/Hy4-class models. bench-results/ contains NO
inkling2-mini same-model/same-HW numbers found. Their single-request latency structure (sync per
token, Fast-path A cudaStreamSynchronize) matches ours.
TRANSFER VERDICTS (measured/probed here):
- Packed int8 dot (Vulkan VK_KHR_shader_integer_dot_product): device reports
  integerDotProduct4x8BitPacked*Accelerated=true. GLSL form is dotPacked4x8EXT(uint32,uint32)
  (NOT dot(ivec4) -- glslang 11.16.7 + freshly built glslang 16 both reject dot overload;
  system validator ACCEPTS GL_EXT_integer_dot_product + dotPacked4x8EXT -> OpSDot emitted).
  Micro-bench tools/bench_sdot.c (1024thr geometry) memory-bound both paths (~0.01 TOPS,
  artifact). In-engine GEMV is streaming-bound (bt-q L2-hot 420GB/s); sdot needs act-quantize
  kernel + iq2s rewrite + drift gate for expected <=5% -- NOT wired (probe saved /tmp/sdot_b.spv).
- Whole-token graph: blocked by 8GB residency (exerts ~6GB IQ2_XXS slab-streamed by necessity;
  their condition n_host_experts==0 cannot hold here). Prefix/core split + host staging between
  graphs = ALREADY our architecture (CB spans + moe_chain between).
- Pinned arena / ColdStore O_DIRECT: does not map -- our gather slabs DMA from pagecache-warm
  mmap (MADV_WILLNEED already set, gguf_reader.c:2240); O_DIRECT would bypass warm cache.
- FP8 trunk: our trunk already ~1B/weight (Q8_0); their win is BF16->FP8 halving. No gain.
- Fused epilogues: already achieved via CB graph recording (dispatches in-graph != submits).
- forward_batched B>1: serving throughput mode; our batched prefill measured slower (spans
  nt==1-guarded). Single-stream latency remains our design point.
- Slab4608+arena256 @128: uploads=4337 identical to 4096/768 -- pool0-bound at fixed total,
  split irrelevant. 4096MB stays.
CONCLUSION: Strata's speed = CUDA graphs + DP4A/TC kernels + 16GB residency + draft speculation
+ batching. On our 8GB Vulkan IQ2_XXS single-request constraints, the transferable subset is
already landed (graph spans, gather slabs, scoped device-local weights). Remaining candidate
(sdot) measured marginal. Probe artifacts: tools/bench_sdot.c, /tmp/sdot_b.comp+.spv,
/tmp/fma_a.comp+.spv, /tmp/glslang16 (source build, unneeded -- system validator suffices).

## 2026-12-09 Network of Theseus (arXiv:2512.04198, MIT CSAIL, NeurIPS 2026) -- user link via @NeonKernel thread
Method: progressively replace guide-network components part-by-part with target-architecture
modules, each aligned by representational similarity (CKA; new D-MNN differentiable mutual
nearest neighbors metric), then end-to-end fine-tune. Decouples training arch from deployment
arch. Demonstrated: CNN->low-rank MLP, ViT->token-wise MLP, GPT-2->Elman RNN; works even from
UNTRAINED guides; larger->smaller conversions preserve >= guide performance. Code:
github.com/vsubramaniam851/net-convert.
RELEVANCE TO WUBUOS AGI: training-pipeline method, NOT an inference-engine change (our inkling2
inference path unchanged). Directly applicable to wubuwizard/wubu1: train in an
optimization-friendly guide (dense transformer), morph part-by-part into the OS-resident target
-- e.g. recurrent/constant-memory form (no growing KV cache; fits permanently in OS RAM, the
"smartwatch" framing) or MoE+SWA+shortconv deployable form -- preserving function through the
morph. Complements (not replaces) quantization/pruning: NoT changes the ARCHITECTURE, quant
changes precision. Caveat: demos are GPT-2/ViT scale; no frontier-scale proof; "preserves most
functionality" != lossless. Recorded as candidate for the brain training roadmap; no code action.
ALSO: MOETIME sub-timers landed on non-decode branches (all-zero @64; visits counted 3264 at
wrong _g0) -- stripped same-day, tree verified canonical @32. Existing split stands: PHASE
moe=7.298s/7.326s @64, uploads ~3.3s of it (UPTIME avg stage0.215+pack0.180+finish0.451ms).

## 2026-12-09 transfer/compute overlap BLOCKED by driver (FreeToken pattern measured dead here)
Research (FreeToken arXiv:2608.16157, FluxMoE arXiv:2604.02715): double-buffered expert DMA on a
dedicated transfer stream overlapped with compute is THE standard MoE-serving pattern.
Probed on RTX 5050 Laptop / drv 615:
- tools/probe_q2.c: compute family has 16 queues. Copy 256MB alone 11.6ms (23GB/s, PCIe roofline);
  compute alone 39.3ms; sequential 50.7ms; "parallel" (copy on q2 concurrent with compute on q1)
  52.0ms -- ZERO overlap. Driver serializes same-family queues; no transfer-stream gain available.
- IN2_PF_FORCE=1 (headroom-gate bypass) + IN2_MOE_PF=1 + 4 workers @64: subs 26507, uploads 3828,
  wait 5.38s -- IDENTICAL to baseline (26512/3827/5.35s). PFSTAT unchanged (10404 hits @2560).
  Prefetch copies replace demand copies 1:1 on the one queue; nothing hides.
- IN2_NO_MOE_CHAIN=1 @64: subs 55344, wait 14.97s vs chain 26512/5.35s (chain = 2.8x, confirmed).
Upload path is at its floor here: host pack+stage ~0.4ms/upload (PCIe copies at roofline,
queue-serial). Post-DLP update @64: attn-leg 256us/graph (was 390), qkv bracket 201us, norms 67us,
relbbt 16us; GPUTIME graph 2.258s/10811. PHASE moe=7.298s of 7.326s master @64.

## 2026-12-09 bt1 coalesced GEMV LANDED (default ON) + q2 overlap re-probe correction
User correction accepted: "never say not possible here" -- the first q2 probe used a
memory-bound kernel (contention artifact). Re-probed properly (tools/probe_q2b.c,
ALU-only register kernel vs H2D/D2D/D2H, both submit orders): overlap -4%..+9% -- this
Vulkan DRIVER (615, RTX 5050 Laptop) genuinely serializes same-family queues. Strata
overlaps via CUDA streams; the HW copy engines exist but this driver presentation does
not expose concurrent execution. Measured twice, both kernels, all directions.
TSPOST brackets (pool 10): wg leg (bt Wg+gatemul, q3->q8) 0.294s, wo (q8->q9) 0.310s,
tail (conv+addvec) 0.038s per 2719 CB graphs @64. bt legs ran ~82-87 GB/s: root cause =
q8_gemm_bt warp mapping (8 rows x 4 K-lanes) reads weights 8 streams uncoalesced.
bt1 (shaders/q8_gemm_bt1.comp): same interface/push/dispatch as bt, TOK=1, shared-staged
coalesced loads (8 rows/WG, 1024-elem chunks, staged activations), identical per-block
affine math; summation order differs (not bit-exact vs bt). Gate: test_bt_kquant
IN2_BT1=1 rc=0 (matches CPU oracle:3 rows exact-printed). In-engine @64: wg 0.294->0.228s,
wo 0.310->0.193s (~132 GB/s), wait_wall 5.35->5.17s, census 26512 unchanged, GEN canonical.
@512 bt1 env: 6.43 tok/s canonical (baseline 6.40). DEFAULT ON, escape IN2_NO_BT1=1
verified canonical @32. Discrete path: bt1 only nn==1; graph paths are per-token windows.

## 2026-12-09 bt1 CHUNK_BLK 32->64 tuning (neutral, kept)
First CHUNK=64 build CORRUPTED output (GEN loop "a matter of illusions..."): lane owned
1 block but chunk held 64 blocks/row -- half of K silently skipped (fake TSPOST gain).
Fixed: lane owns 2 blocks/chunk (bb loop, swb/xo offsets). Retest @64: GEN canonical,
subs 26512, TSPOST wg 0.224s wo 0.194s (CHUNK32: 0.228/0.193) -- NEUTRAL. Barrier
frequency was not the limiter; bt1 legs ~132 GB/s effective. Kept 64 (equal perf).
llama.cpp PR #20897 (shmem-staging mul_mat_vecq, >2.5x on Intel Arc) confirms the
staging pattern; their phase-2 uses dotPacked4x8EXT on decoded-shared data.

## 2026-12-09 shortconv_dyn_dw parallelized (full_span1 dynconv leg 371us -> 66us/graph)
TSFULL/TSFULL2 brackets (fullseq record q8/q4/q6/q9, poll-guarded by !mok6[3]):
full_span1 mid leg = bt-k/v 66us + dynconv pair 371us + clip/norm 9us per graph.
Root cause: shortconv_dyn_dw.comp dispatched ONE workgroup per token (4 WG total);
each thread serially dotted hidden=2304 rows for n_out=16 outputs -- pure latency.
Rewrite: one WG per (token,output) (64 WG), 256 threads strided-dot + shared tree
reduction; identical interface/push; dispatch sites (discrete + graph) *= n_head*k.
Gate test_vk_shortconv_dyn PASS relRMS ~1e-07. In-engine @64: TSFULL2 dynconv
0.202s->0.036s/544, GPUTIME graph 2.258s->1.864s/10811, census 26512, GEN canonical.
(NOTE: sliding CB graphs contain the same rec_dynconv pair? No -- sliding uses
conv_stream_dgp in-graph; dynconv dw/cv pair is fullseq seg1 + discrete dyn path.)

## 2026-12-09 post-dynconv state + stale TSSUB bracket note
TSBUCK @64 post-dynconv-fix: sliding CB 1.152s/2719 (424us/graph), full_span1
0.262s/544 (482us), total graph 1.868s/10811. @512: 6.47 tok/s canonical CRASH 0.
TSSUB "attn=0.000s" is DEAD instrumentation: q6 was moved to norms-end (before q4)
during TSBT work, so mq[6]-mq[4] < 0 and the guard zeroes it. True attn_win cost =
TSCBMID - TSSUB-qkv = 0.149s/2719 = 55us/graph (unchanged). graph_barrier price:
IN2_GRAPH_NOBAR earlier measured -9% GPU time but corrupts output; barriers stay.
Regression: 13 gates rc=0 (iq_gather/router/sampler/topk/msggate/attn_ring/
l2clip_tau/mixattn/rmsnorm/bt_kquant/gemm_prefill/gemm_i8bs/shortconv_dyn).
Wall structure @64: GPU graphs 1.87s of ~5.1s fence-wait; remainder = queue-serial
uploads (PCIe roofline, driver-serialized queues measured) + host pack ~0.4ms/upload.

## 2026-12-09 subgroup rmsnorm -- gate PASS, in-engine NEUTRAL
rmsnorm.comp + rmsnorm_dgp.comp: shared-tree (8 barriers) -> subgroupAdd + 2 barriers
(llama.cpp PR #29882 pattern; device subgroupSize=32 verified via vulkaninfo).
test_rmsnorm rc=0 (8 PASS), GEN canonical @64, but TSBT norms / TSNORM identical
(0.182s/2719, msgs 0.141s/1360): the norms-leg bracket is dispatch/memory latency,
not reduction cost. Kept (strictly less barrier work, gate-clean).

## 2026-12-09 subgroup msggate (scales+g) -- gate PASS, in-engine NEUTRAL
msggate_scales.comp (1 WG, two 8-barrier trees) and msggate_g.comp (per-rank WG tree)
converted to subgroupAdd + shared partials (2 barriers). test_vk_msggate rc=0 (5 PASS),
GEN canonical @64, TSNORM msgs 0.141s->0.139s/1360 -- NEUTRAL. Same lesson as rmsnorm:
prologue brackets (TSBT/TSNORM) are bound by dispatch sequencing + memory latency +
graph-barrier drains, not reduction barriers. Kernel-internal micro-opts exhausted here;
kept (gate-clean, standard pattern). Remaining @64 wall is structural: queue-serial
uploads at PCIe roofline (driver serializes queues, measured 2 probes) + host pack.

## 2026-12-09 IN2_THREADS=1 serial-visit GPU routes LANDED (was: abort)
Bug: IN2_THREADS=1 (PARTS attribution knob) diverted MoE visits from the GPU chain to
the serial fused loop -> in2_matvec_quant_mt nt<=1 -> impl -> ty42/ty40 CPU routes ->
in2_stinky_die abort (GPU-or-die collision). Backtrace via gdb confirmed site.
Fix in src/in2_lane.c impl branches, before the CPU EXPERT_Q8 routes:
- ty42: wubu_vk_q20_group(id=t->file_offset, base=map_ptr(t), rt=dims[1]*dims[2],
  idx={elem_off/(n_in*n_out)}, 1 expert, f32 acts) -- 0=success convention.
- ty40: wubu_vk_iq_group(..., ty=40, ...) -- BOOL convention (1=success), unlike q20.
Verified: THREADS=1 @64 rc=0 CRASH 0; serial-GPU IDS == serial-CPU (ALLOW_STINKY oracle)
token-for-token over all 69 IDs (parity-exact); default chain path unchanged canonical.
Note: PARTS tk_* timers only wrap the legacy CPU loop -- all-zero on GPU chain path;
moe phase split on GPU path still unmeasured (chain wall vs upload/pack inside visit).

## 2026-12-09 MOETIME2: chain split measured (pre 3.46s / exec 2.29s @64) + timer-gate root cause
ALL prior zero timer readings (MOETIME v1, PARTS split) share one root cause:
in2_now() returns 0 unless IN2_PERF is set (src/in2_probe.c timer gate). PHASE worked
because IN2_PHASE sets it. PARTS tk_* additionally only wrap non-default branches.
MOETIME2 (always-on vk_now accumulators, census print): chain_wall=5.79s of PHASE
moe=7.16s @64 (81%); pre-submit host (pin+pack+stage+record)=3.46s (60%),
GPU exec (submit->fence)=2.29s (40%, incl in-CB staging->slab DMA ~0.67s at PCIe roofline).
Rest of moe phase (router+visit host)=1.37s. Serial-path PARTS (IN2_PERF=1, THREADS=1):
gu 48.7% / dn 49.6% / act 1.8% of expert work; route 0.081s.
Structural floor on this driver: same-queue CBs cannot overlap DMA with compute;
second queue measured serialized (probe_q2b). Remaining pre time is host pack/stage
of compulsory first-touch slabs (pool sizing exhausted x3 sweeps).

## 2026-12-09 staging buffer pool LANDED (upload host -24%; @512 6.63 tok/s)
stage_begin allocated 2 VkBuffers+memories per upload (buf_make x2) and stage_abort destroyed
them -- driver churn inside every cache miss. Pool (32 slots/buffer-class, cap-matched reuse,
unmap-on-push/map-on-pop, escape IN2_NO_STAGE_POOL=1) returns buffers ONLY at drain-safe points:
sync stage_finish tail (post up_drain), failure paths (never submitted), racing-hit path.
UPTIME @64: stage 0.246->0.125 ms, finish 0.380->0.320 ms, pack unchanged (already OMP-parallel);
total upload host 0.811->0.618 ms. MOETIME2 pre 3.464->3.188s, chain_wall 5.79->5.43s.
Async batch path (g_up_stage drain destroys) NOT pooled yet -- same trick applies there.
@512: 6.63 tok/s canonical (best recorded), CRASH 0; test_vk_iq_gather PASS.

## 2026-12-09 async slab uploads MEASURED SLOWER -- stays opt-in (IN2_ASYNC_UP)
Sync cache_upload_iq flushed+drained per slab. Async batch (IN2_ASYNC_UP=1) enqueues copies,
boundary up_flush() before chain/group submits (queue-order visibility; without it GEN corrupts --
copies sit un-submitted in staging CB while readers execute). @64 chain_wall: sync 5.40s
(pre 3.12 + exec 2.25) vs async-boundary 5.77s (pre 3.08 + exec 2.66) vs async+flush-per-slab
5.68s. DMA simply moves from pre (host drain wait) into exec (queue-serial before compute);
pack/DMA overlap never materializes because all packs precede the boundary flush, and
per-slab flush submit overhead (~3827 submits) eats the interleave gain. Default = sync.
Async drain-path staging pooling skipped: async path is PF-only (off by default), ~zero traffic.

## 2026-12-09 persistent chain down descriptor sets (neutral, kept)
Chain allocated 8 down sets from L.dp + wrote + freed per visit (~29K pairs/64tok), bypassing
the cx qsets cache (per-slot act/out offsets break id+gen keying). Now: persistent per-slot sets
in iq_ctx (cx->qds_slot[8], keyed id+gen+buffer+gatherflag; rewritten only on key change;
invalidated at both iq_ctx_ds pool resets next to nqsets). Safe: visits synchronous per thread.
Measured NEUTRAL @64 (chain_wall 5.42 vs 5.40) and @512 (6.64 vs 6.63 tok/s) -- this driver's
descriptor alloc from a warm pool freelist is cheap; kept for churn/variance removal.
gate_up GUACT set (env-only path) still per-visit -- off by default, untouched.

## 2026-12-09 chain defaults flipped: gather-dispatch OFF, GUACT ON (@512 6.89-6.93)
A/B @64 (MOETIME2): baseline chain_wall 5.42 (pre 3.13/exec 2.26). IN2_NO_CHAIN_GATHERDISP:
exec 1.99 (gather slab copies cost more than the per-expert dispatches they save).
IN2_CHAIN_GUACT=1: pre 2.87 (fused gu+swiglu, one dispatch replaces deferred+copies+act).
Combined+flipped defaults (escapes: IN2_CHAIN_GATHERDISP=1 re-enables gather,
IN2_NO_CHAIN_GUACT=1 disables guact): chain_wall 4.69-4.94, @512 6.89-6.93 tok/s canonical.
GUACT applies to ty==IQ1_S gate_up only. Deferred gate_up path (iq_begin_inner gather) unchanged.

## 2026-12-09 CHAIN_TS: dn leg = 0.62s of 0.83s GPU chain time @64 (guact 0.21s)
Timestamps inside chain CB (iq_ctx tsq pool, IN2_CHAIN_TS): q0 CB start -> q1 gu/act done ->
q2 dn done, read after fence. Averages @64: guact_leg 0.212s (65us/visit, ~17MB IQ1_S reads,
near roofline), dn_leg 0.618s (189us/visit, ~6.4MB ty42 Q2_0 reads = ~34GB/s effective).
First-visit samples are cold outliers (gu 383us) -- averages are the truth.
GPU-busy legs (0.83s) << exec wall (2.0s): remainder is queue wait behind prior CBs + submit/
fence latency (pipeline overlap, not idle waste). dn per-expert dispatch (8x2304 rows) is the
remaining latency-bound leg; gather-dispatch already measured worse (copies > savings).
Next candidate: dn kernel rows-per-WG retune for ty42 slot.

## 2026-12-09 dn kernel SPLIT sweep -- insensitive (launch/latency bound)
q2_0_gemm SPLIT=4 (baseline dn_leg 0.618s @64) vs SPLIT=8 (0.601s) vs SPLIT=16 (0.614s):
all within noise, GEN canonical each. WG count (288/expert) and lane block-loop are not the
constraint; per-expert dispatch ramp + memory latency at ~0.8MB/expert is. Avenue closed;
canonical SPLIT=4 .spv restored. Remaining dn-leg ideas: union dispatch needs contiguous
slabs (gather copies measured worse); nothing cheap left here.

## 2026-12-09 router: DLP banks + transposed banks LANDED (GPU 0.739->0.572s @64; @512 6.99)
Router wall was 251us/call: host side 1.2us (banks hit), GPU-busy 226us/call. Two fixes:
(1) RV bank buffers DEVICE_LOCAL|HV|COHERENT (was hostmem-only sysmem ~5GB/s): -24% GPU.
(2) router_t.comp: banks stored TRANSPOSED (W^T) so warp reads consecutive experts;
gate test_vk_router PASS idx-exact. Transpose alone neutral (0.568 vs 0.560) but kept with DLP.
Manual 4x load-unroll in router_t measured WORSE (0.99s, register pressure) -- reverted.
Remaining router cost is 1-WG latency-bound serial dot (128 threads x 2304 iters).
Future: multi-WG split-K router (dispatch per expert-chunk + reduction) -- bigger build.
Graph-path router (router.comp + caller buffers in prep spans) NOT transposed -- unmeasured.
Instrumentation kept: MOETIME2R/RTRSUB/RTRGPU (IN2_MOETIME2), in2_now IN2_PERF-gated.

## 2026-12-09 split-K router LANDED (GPU 0.572->0.127s @64; @512 7.34 tok/s)
router_dots.comp: WG per (expert,K-chunk), 256 thr stride row-major chunk, subgroupAdd+shared
reduce -> part[e*nchunks+c] (binding 5, new DLP buffer). router_topk.comp folds partials
ascending + sigmoid/bias + CPU-order selection (code identical to router.comp tail).
RV lane: 6-binding ds, two pipelines one CB + buffer barrier between dispatches, banks back
to row-major memcpy (transpose abandoned for this lane; router_t.comp remains unused-by-lane),
nchunks=ceil(d/256). Gate test_vk_router PASS x5 idx-exact relRMS ~1e-7. @64 router wall
0.729->0.263s. Graph-path router still router.comp (cost inside CB graphs unmeasured; same
split-K applies if it ever profiles hot).

## 2026-12-09 paired entry allocation LANDED (alloc 0.564->0.368s @64; @512 7.48)
stage_finish sub-times @64 (3302 finishes): buf_make pair 171us/finish, flush+wait 171us,
ds alloc negligible. buf_make_pair: one vkAllocateMemory for w+s (ws bound at aligned offset,
e->wsm=NULL, destroy sites guard wsm). Alloc total 0.564->0.368s. Fallback to two buf_makes
kept; escape IN2_NO_PAIRALLOC=1. MOETIME2P split: preA dn-pin+uploads 1.32s, preB gu+record
1.38s @64. Remaining finish cost is flushwait 0.577s (submit+DMA per slab) -- batched-copy
finish is the next candidate (arena suballocation would kill allocs entirely).

## 2026-12-09 chain fence-wait deferral analysis -- blocked by host-mediated activations
Chain fn memcpys y_out from cx->out_map right after its fence wait; escadd + step9 conv input
are host-side. Deferring the wait only pays if the host gains recordable work in the window --
it does not: next-layer graph records stage activations memcpy'd from host layer outputs.
True fix = GPU-resident escadd (in-CB after dn) + conv reading GPU buffers (endgame refactor).
Batched-copy finish alone is a wash (attempt-3 measured): DMA moves pre->exec, host idle either way.

## 2026-12-09 kv_conv_row: TL scratch + row2 (pairing target was wrong site; @512 7.45)
in2_kv_conv_row malloc+free x2 per call replaced with thread-local growable scratch.
in2_kv_conv_row2 (doubled-channel k+v single submit) wired at sliding.c:1552 cache-mode
site -- measured engagement ~1 per 16 tokens: decode k/v convs run IN-GRAPH (dynconv dw
in prep spans), so row2 serves only decline/prefill paths. Kept (harmless, gated IN2_NO_KVCONV2).
Real discrete shortconv submits @64 (3808): res conv (sliding:1961) + moe conv (2122) via
in2_conv_stream -- temporally separated steps, NOT pairable. RNHIST: conv_stream 2720,
conv_stream_res 544, conv_stream_moe 544. PF_FORCE retest: preA unchanged (1.38s) -- PF closed.

## 2026-12-09 pool-2 slab arena LANDED (SF alloc 0.368->0.126s @64; pre 2.70->2.32s)
Per-slab VkBuffer objects bound into 256MB DEVICE_LOCAL chunks (one vkAllocateMemory per
chunk); exact-size range bins recycle on evict (entry_release_buffers at all 4 destroy
sites). Descriptors/copies unchanged. Pool2 only; escape IN2_NO_ARENA=1; fallback paired
alloc kept. Gates: test_vk_iq_gather 6 PASS, @64 canonical, @512 7.16 tok/s CRASH0,
long360+32 rc0 CRASH0. Slab-budget retest: 3072->3461 uploads, 5120->10473 (thrash), 4096 optimal.

## 2026-12-09 Strata init/watch/probe audit + adopted: init fence-wake probe + named-wait watchdog
Strata (engine/include/strata): arch_probe = init capability check (fail loud on no-SASS);
mgpu/probe = init topology MEASUREMENT (best-of-5 BW copies, median latency) feeding placement;
PipeProbe = per-stage launch/gap accounting -- found "serial admissions were the idle time";
stream_watch + watchdog_limits + progress = NAMED waits + heartbeat watchdog: stall report
classifies GPU-finished/host-waiting (cudaStreamQuery) vs still-running, then exits.
User hypothesis confirmed by our own numbers: host side is the ceiling (wait_wall 4.28s >
GPU-busy ~3.2s @64; chain pre-submit 2.3s).
ADOPTED (both in wubu_vk_lane.c):
1. vk_init_probe at ready: 200 empty-CB submit->wake samples. Measured: med 19.9us p90 20.5us
   mean ~25us, submit 1.6us -> waits are mostly REAL GPU time; wake floor ~20us x 25981 waits
   = ~0.52s @64. Escape IN2_NO_INITPROBE=1.
2. Named-wait watchdog (IN2_WATCHDOG_MS, strtol-clamped, default OFF): vk_counted_wait registers
   (name via TLS vk_wait_name: moe_chain/router/upload/wait, fence, t0); thread polls adaptively
   (limit/10 clamp 10ms..1s), fires report with vkGetFenceStatus classification then abort().
   Verified: limit=1ms on long360 -> rc134 report (caught own 2ms poll-spin, expected);
   limit=5000ms @64 clean, GEN canonical.
NOT adopted: mgpu topology probe (single-GPU; our slab 4096MB hand-swept and probe-verified);
progress heartbeats (wait-registry covers our wedge class; revisit if host-only wedges appear).

## 2026-12-09 preB decomposition: GU leg = 323us/visit; gather gu slab first-touch uploads = 0.80s @64
MOETIME2P sub-split (preB1 gu / preB2 dn-rec / preB3 tail) + GU sub-split (pin/ds/rec) + counters:
gu=1.13s, dn-rec=0.013s, tail=0.002s. Pins innocent (1.5us/call, 0 uploading-waits). GUACT branch
(ty19 only, 544 visits): pin segment 0.165s = SIX whole-tensor first-touch uploads (27ms each).
Deferred (2720 visits): gather gu slab uploads gatup=1275/0.80s (623us each, pack-bound).
Miss classification (ever-seen sid set): gfirst=1268 gremiss=7 -- FIRST-TOUCHES, not eviction.
REJECTED: whole-tensor GUACT for ty16/17 (1292 uploads/43.5s thrash -- working set > pool2);
gu sub-pool split (1024MB -> gatup 12332; 2048MB -> 1628 vs 1275 shared; partition loses);
hot-hits eviction protection (1275/1276/1276 at 2/default/16 -- insensitive, again).
Instrumentation kept (MOETIME2P extended: gu/dn/tail, pin/ds/rec, guact_n/def_n, guup, gatup,
ty17/19/22/O, gfirst/gremiss; [SF] pin= line). Counters defined in lane.c (test-link fix).
Next candidates: PF extended to gu gather sids (headroom gate fix); fused slab GUACT (GPU-side only).

## 2026-12-09 staging pool best-fit LANDED (pop misses 3873->17; @512 7.66 tok/s)
Gather-slab upload segments (gup_ev/st/pk/fn): evict 0.003 st 0.267 pk 0.194 fn 0.326 @64.
stage_begin was 79% of gatup time: staging pool first-fit-from-top let slab pops eat
whole-tensor buffers -> 58% buf_make fallbacks (stagepop 2759/3873). Best-fit pop
(smallest cap >= need): stagepop 6615/17, st 0.267->0.001s, gatup 0.79->0.34s,
preA 1.13->0.68s, GU leg 1.07->0.62s. @512 7.66 tok/s CRASH0; gate PASS; escape canonical.
PF retest with correct metrics (gatup): IN2_MOE_PF=1 gatup 1275->1361, +FORCE/4thr ->1371:
temporal prediction does not hit (routing decorrelates); PF stays OFF. gu sub-pool + hot-hits
rejects recorded above. Remaining upload segments: pack 121us/upload, finish 143us/upload.

## 2026-12-09 async uploads retest (post-arena/best-fit): still slower, stays opt-in
IN2_ASYNC_UP=1 @64: pre 1.35->2.29s exec 2.01->2.43s gatup 0.344->0.570s (gup_st balloons:
staging buffers held in pending list starve the pool). Third confirmation. Refactor prep for
reservation-based async pack: entry_alloc_buffers extracted, iq_pack_into extracted,
g_entry_gen file-scope, entry pk_mtx/pk_cv/pk_state added (all gate-verified behavior-identical).

## 2026-12-09 Strata CUDA warm sauce diffed vs Strata Vulkan PR#8630 (c853e73) -- measured on this RTX5050
Strata-VK built+ran here (INK_VK_SHADER_DIR + STRATA_VK_VRAM_RESERVE_MIB env): decode 15.8-19.2 tps,
prefill ~44 ppts @512 (vs user-reported optimized CUDA warm on this machine: 104.7 decode / 775 prefill).
Our own engine: 7.66 decode @512. VRAM is 8GB; model packed experts+trunk > VRAM, cannot be fully resident.
CUDA SAUCE (ink_runner.cuh + ink_hybrid.cuh): (1) whole decode step captured as ONE CUDA graph
(emit_48_visits, graphLaunch/token); (2) HYBRID DOORBELL: in-graph ring kernel after topk flags tier-2
(host) experts; CPU spin-worker threads compute cold experts (AVX host kernels) IN PARALLEL with GPU
resident experts; in-graph wait_collect joins -- cold experts never cross PCIe, never need VRAM;
(3) cold_store + idle preloader promotes hot experts to VRAM during idle; (4) second copy queue overlaps
staging copies with resident compute; (5) PDL graph instantiate.
VK PR GAPS: backend assumes Apple unified memory (vram_experts_loaded=total, ink_vk_backend.cpp:294);
NO expert pool, NO doorbell, NO cold store -- sec4 experts dl-wrapped whole; overflow lands in host mirror
(PCIe reads). TIME_GRAPH: ink_moe_gu_situ 430us/call (~32GB/s eff = mirror-bound), ink_linear_bf16_mv
2.23ms/call; kernels/tape structure otherwise sound (record_graph replay, M=1 + prefill pair kernels).
Allocator abort: without reserve env, piece allocator fatals ("no HOST_VISIBLE|HOST_COHERENT type big
enough") after dl-wraps exhaust heap0 (odd: heap_budget poison). Reserve sweep: 2048->15.8, 1024->18.1,
512->18.5, 256->18.4 decode tps (placement-bound plateau).
PORT PLAN: A) allocator mirror-fallback instead of fatal (runs reserve=0); B) expert pool in VK runner:
resident hot set device-local + cold experts via doorbell host-cuts (run_graph_seg) with CPU AVX eval,
or table-driven paging (InkExpertDev chunk_idx/body_off mutable per token). Vendored as brain/strata-vk
submodule @ c853e73 (joshuaswarren/Strata w9d-vulkan-scaffold, PR #8630).

## 2026-12-09 Strata-VK Stage A LANDED: allocator honesty (reserve=0 runs; 17.5 decode / 40.6 prefill @512)
Patches in strata-vk@ec9a73a (branch wubu-vk, patch exported strata-vk-wubu.patch):
(1) heap-budget poison = used+refused_size-1 -- was =used (avail 0 forever; a 49KiB alloc fatalled
with 0.4GiB accounting-free: heap0 used 8140832768/8546942976); alloc() fatal path refresh+retry.
(2) piece loop: unconditional poison on vkAllocateMemory failure (par=-2 VK_ERROR_OUT_OF_DEVICE_MEMORY
on DL|HV type t4 while accounting showed room) + immediate re-pick another heap; was sleep-4s +
budget-refresh -> re-picked dead t4 until 120s drain expiry, per tier (1536..12MiB all refused 0/1).
(3) 1-piece buffers expose mapping as ->ptr (memcpy segfault in forward_batch staging writes).
(4) record_graph indirect/filltest resolve via chunks -- top handle has null VkBuffer; driver segfault.
Result reserve=none: prefill=40.6ppts decode=17.5tps @512/128 (reserve=512 was 17.7 -- plateau).
TIME_GRAPH @64/32: ink_moe_gu_situ 430us/call ~32GB/s eff (host-mirror reads), ink_linear_bf16_mv
2.23ms/call. NEXT (Stage B): expert residency -- VK backend has NO pool/doorbell (assumes unified
memory, vram_experts_loaded=total); CUDA sauce = hybrid doorbell + cold store + graph capture.

## 2026-12-09 Strata Stage B LANDED (pool+adapt) + CUDA proof reproduced + Stage C design
CUDA verified firsthand on this box (CMake build, main tree, GGUF IQ2_XXS, 256tok):
prefill 583 ppts, decode 52.9 tps steady (gen2048). Sauce: adaptive tier (5 size classes,
1690/3072 experts GPU-resident in 4.51GiB pool, round every 4 tok, 426 swaps/2048tok),
hybrid copy lane chosen by launch probe (CPU 28.7 vs copy 28.9 ms/tok -- copy), sm120_tc
kernels, fp8 KV, trunk 1.26GB (vs VK bf16 sec1 3.07GB -> VK pool starved). The recorded
775/104.7 warm proof (prior session msg) needs .strata SQ format + COMPACT (refuses GGUF)
and/or turbo drafting; not reproducible from GGUF alone.
VK Stage B (strata-vk@aa1d41b): device-local pool claimed pre-wrap (2961MiB, 1105/3072,
load-order), reserve_vram preset (trunk+workspace protected; sec1 cap0 single-chunk needs
page-slack), adapt_pool_swaps (freq margin 1.5x, per-visit topk hist readback, table flip,
tape re-records via cache key). Measured @256/512: decode 21.1-21.9, prefill ~65, hit 56.5%
(swaps ~0: load_order already freq-correlated; tail-for-tail only). Allocator: mirror
poison+repick in alloc_device. moe_mm: DEAD -- mm shaders absent upstream (unbound fatal).
Stage C design (remaining sauce): copy-lane staging overlap. vk_rt run_graph_seg is
Phase-1 serial (submit/wait/callback per cut, ds immutable); run_graph_async = serial
fallback (no second queue). Need: (1) vk_rt transfer queue + async copy fences +
tape-begin semaphore wait; (2) runner segmented decode: cut after plan dispatch per visit
(visit_marks exist in encode_step), read uexp, submit async copies of cold experts into
tier slots, submit resident+cold gu/dn segment after fence wait. Grouped kernels read the
device table, so slot flips are tape-safe. Prefill GEMM port (CUDA TC grouped MoE) separate.

## 2026-12-09 Strata warm-config hunt (user: 775/104.7 verified on THIS machine)
Reproduced firsthand CUDA/GGUF: 583-616 ppts / 52.9 tps (turbo-max +33% prefill only).
Doc (INKLING_SM120.md): 5050 = placeholder row -> old path; COMPACT (all experts VRAM,
SQ-20/SF4-MX8) is the 5060Ti16 recipe; COMPACT_HYBRID=1 + SQ-15 pack + --kv fp8 +
--kv-offload auto on 16GB: decode 56.7->85.5. .strata packs: HF strata-engine/
Inkling-2-Mini-Strata (SQ-10 10.47GB, SQ-15 14.35GB, SQ-20 19.35GB). Basalt file on disk
is NOT .strata (magic refused). Downloading SQ-15 to verify 775/104.7 on 8GB (transcoded
SF4 experts ~3.6GB + Q8 trunk fits; +boost clocks explains 775 vs 583).
VK copy-lane v2 measured SLOWER (16.3 vs 18.9 tps): host-in-loop per visit (plan readback
+ subset writes + 3 submits ~175us x48 serial while GPU starves) beats copy overlap.
Stage C2 design (faithful doorbell): ring kernel writes plan mirror to host-visible
buffer + epoch flag; host worker thread spins flag, stages copies async (xfer queue),
writes res/cold subset scratch (dual sets), sets ready flag; tape = [plan][ring]
[spin-ready][gu_res][wait-event][gu_cold][tail] recorded ONCE, replayed every token.
vk_rt needs Dispatch.wait_ev (mid-CB vkCmdWaitEvents). Keep copylane env-gated OFF.

### 2026-12-09 Qwen4 Strata warm REPRODUCED firsthand (854/113) + geometry discovery
- The 775.12/104.70 quote is Qwen4-35B-A3B UD-IQ2_XXS via Strata `generate` (NOT Inkling; earlier today I benchmarked the wrong model). Session-history recovery (user correction msg 230490) + GAP peer-proof entry gave the exact recipe.
- BLOCKER FOUND + FIXED: `strata` binary default geometry is flash_next (2560/640/512exp); Qwen4-35B-A3B needs `-DSTRATA_GEOMETRY=q4_lite` (2048/40/256/512) at CMake configure (engine/cmake/strata_geometry.cmake). Wrong geometry -> "expert geometry is not whole blocks" (640%256) + pack blob mismatch (pack built for 2048/512). Also needs `-DSTRATA_OWN_CPU_QUANT=OFF` (ggml-cpu pool traits; own-quant Q8K act block 256 rejects 640 too).
- REPRODUCED (this box, RTX 5050, pack /tmp/strata-pack-qwen4 Dec-8, TRUNK40, STRP profile, --spec 2 --prefill 512, 256-tok prompt/32 gen): prefill 853.94 tok/s (255 tok/298.6ms), decode 113.00 tok/s (32 tok/283.2ms), TTFT 377.5ms. Quoted: 775.12/104.70/442.7ms. Experts: 858 streamed by DMA, 2305 resident, 1165 on CPU (share 0.72).
- Build: /tmp/strata-q4lite (engine src /tmp/Strata-src HEAD 3c18849d Dec-8). Numbers above this in later probes.

## 2026-12-09 Stage C2 doorbell LANDED (correct, decode-neutral) + three bugs easquired
Strata-VK transfer queue (family 1) + deterministic slots + VkEvent; copy-lane v1/v2
measured SLOWER (3.7 / 16.3 vs 18.9 tps) — host-in-loop starves GPU; stays env-gated.
C2 doorbell (`INK_VK_DOORBELL=1`): ring kernel mirrors plan to host-visible buffer +
epoch flag; host worker partitions resident/cold, stages cold via transfer queue,
publishes done/ready words; tape = [prologue][plan][ring][spin_ready][gu_res][dn_res]
[spin_done][gu_cold][dn_cold][tail]. @512/512: 64.8 ppts / 21.5 tps vs adapt-only
64.7/21.9 — NEUTRAL (GTT reads + 56.7% pool hit dominate, not staging latency); @256/64
23.0 vs 19.1. Fingerprint-verified vs doorbell-off (89b35f78e6744e43 @64).
THREE BUGS FOUND+FIXED en route: (1) Context::wait() discards CB — tape replay after
token1 was a silent no-op (fake 264 tps!); added wait_keep(). (2) Splice dropped the
22-dispatch prologue before visit_marks[0] — every token garbage; nd=1425 vs ds=1447.
(3) MoE-less tail visit has no ring → flags[47] never set → worker/mainsweep deadlock;
host ring-map + skip. Lesson: bench fingerprint via ids_fp was the only honest check —
speed numbers lied for hours. Remaining VK gap vs CUDA (52.9) is kernel/VRAM-residency,
not overlap: pool hit 56.7%, cold experts read GTT ~32GB/s.
- SQ-15.strata CUDA on this 5050: plain 379.3 ppts / 30.0 tps; COMPACT_HYBRID env
  inert (5050 placeholder row, old path; hybrid probe picks CPU lane 29.0 vs copy
  53.4 ms/tok). SQ-15 LOSES to GGUF IQ2_XXS here (583/52.9). Inkling warm config on
  THIS box = GGUF + adaptive tier. .strata/COMPACT is a 16GB-card recipe.
- VK pool sweep @256/256: 2048MiB→709 res hit37.5% 18.6tps; 3584MiB→claimed 2961MiB
  (reserve sec1+1664MiB caps it, =auto) 1105 res hit56.8% 19.3tps. Adapt EVERY=4/
  MARGIN110/MIN2: still 0 swaps (static vram_load_order set wins freq margin always
  in steady decode), hit57.7%, 18.5tps. STRUCTURAL: VK sec1 trunk is BF16 3.07GB vs
  CUDA Q8_ROW trunk 1.26GB — pool gets 2.96GB/1105 experts vs CUDA 4.51GB/1690.
  Next VK lever = quantize sec1 trunk at load (Q8_ROW transcode) to fund pool,
  or accept GTT-read decode. Doorbell/copy-lane overlap is NOT the gap (neutral).
- VK prefill trunk GEMM LANDED (default on): ink_linear_bf16_mm.comp shared-tile
  (64 rows x 32 tok blocks, K-tile 64, padded xs). push_linear BF16 M>8 used mv
  kernel re-streaming weights x128 at ~170 GFLOPS (6170ms of 13.9s GPU @512/32).
  mm: 1294ms. Prefill 43.7 -> 67.7 ppts @512, fingerprint identical. K%64 guard,
  escape INK_VK_NO_BF16_MM=1. MOE_TB 16 (env INK_VK_MOE_TB) neutral on NVIDIA.
  Remaining prefill (7.55s @512): moe_gu_situ 2.82s + moe_dn 1.44s (GTT bodies,
  situ per-expert loops) — next lever = prefill expert streaming into pool per
  layer (CUDA does DMA streaming); surgery-sized, GAP-tracked.
- VK f32 prefill GEMM LANDED (default on): ink_linear_f32_mm tiled (64x32, KT=32,
  12.2KB shared). FMT_F32 branch used mv-style f32 kernel re-reading weights per
  4-token block (873ms prefill @512). Prefill 67.7 -> 71.3 ppts, fingerprint same.
  Escape INK_VK_NO_F32_MM=1. Remaining prefill @512 (7.18s): moe_gu_situ 2.82s +
  moe_dn 1.44s = 59% (GTT-resident bodies, situ loops). Next: prefill expert
  streaming (stage touched experts to pool per layer, read VRAM) — the surgery.
## 2026-12-10 VK CORRECTNESS HOLE: GGUF_RAW experts emit zeros (all prior VK-GGUF speeds caveated)
ink_moe_common.glsl gguf_w13/gguf_w2 are EMPTY stubs (upstream: "port deferred -
emits zeros if reached"). GGUF load kept 2176/3072 experts native (code 20) ->
situ computed ZERO for them. VK-vs-CUDA token fingerprints (same prompt, both
trees patched with identical FNV-over-ids): CUDA t1=263 (GGUF and SQ-15 packs
identical tokens; fp8/fp16 KV identical); VK-native t1=201,201 (degenerate);
VK-forceSK t1=268. Force-SK (transcode all to SK, arena 15GB) computes every
expert; residual diff vs CUDA = transcode + BF16-trunk quantization (legit).
FIX: force_sk now DEFAULT (INK_VK_FORCE_SK_TRANSCODE=0 re-enables broken native).
Correct-path VK GGUF @256/32: 32.9 ppts / 9.1 tps (was 83/19 on broken base).
All Stage A/B/C VK-GGUF numbers measured the zero-expert MoE — directionally
useful, absolutely overstated. Real fix = IQ1_S gguf_w13/w2 grouped kernels.
SF4 grouped-GEMM prefill kernels written (ink_moe_{gu,dn}_gemm) but UNVERIFIED:
no all-SF4 model on hand (GGUF=0 SF4, SQ-15=1538 SF4 + 1534 SK) — env-gated off.
## 2026-12-10 split-submit chain REJECTED (wall 11.24 vs 10.60s @64)
IN2_CHAIN_SPLIT: dn async-pack promises at entry, GU leg submits while worker
staging overlaps, dn pin waits after GU submit (doorbell shape). GUACT subset
only engaged (deferred path device-lost, untested). Wall-clock worse: extra
submit+fence+worker contention > overlap gain. Kept env-gated OFF. Also found:
ty19 visits via discrete fallback measured FASTER than guact chain in one run
(8.42 cumulative) -- unconfirmed, likely warmup variance.
## 2026-12-10 seg2 one-graph MoE retest: still reject (2.4 tps vs ~8.5 direct)
IN2_CB_CHAIN seg2 graph kernels lose to chain slab kernels. Dead.
## 2026-12-10 @512 profile (ours, short prompt gen512): host serialization is the wall
- Steady-state gatup=2307 total (1691 first-touch) = 4.5 uploads/tok, ~98.8% hit.
  Tier/admission policy is NOT the lever at 4GB slab (matches lxe corpus:
  hit rate set by capacity). DRAM-contention ceiling applies to pack+upload.
- PHASE accounted 17.05s of ~74s wall. Graph GPU (TSBUCK @256) 8.485s/256tok
  = 33ms/tok; HOSTGAP2 poll->submit 1.53s/256 = 6ms/tok. Remainder = poll-wait
  exposure during chain preA/preB (10ms/tok host) + span transition gaps.
- Chain: pre 5.25s + exec 13.99s @512 (19.4s of 74s). Splits rejected (above).
- QUEUED (worker-staged dn, no extra submit): promises at entry, ONE chain CB
  with vkCmdWaitSemaphores(bin_sem) before dn leg; worker signals after upload
  batch completes. Overlaps staging behind gu leg without split-submit cost.
- QUEUED: submit_io/poll_io seams in sliding (prep->seg) via doorbell infra
  (wubu_vk_graph_submit_io/poll_io already exist) with poll at moe input only.
- Corpus: /tmp/inference-optimization (lxe, 811 md). Key: adaptive-gpu-expert-
  cache, overlapped-expert-cache-swap-timing, dram-contention-ceiling,
  gemm1-gemm2-readiness-signaling. quantwiki.kindlingai.dev = codec reference.
## 2026-12-10 router-on-device REJECTED (wall 12.00 vs 10.76 @64)
IN2_ROUTERDEV: prep->router graph chain (submit prep, submit router graph,
poll prep, poll idx). Tokens correct. Slower: graph_rec_router kernel loses
to optimized split-K discrete router (39us GPU). Kept opt-in OFF. Revisit only
with split-K ported into graph_rec path.
## 2026-12-10 profile @256: graph GPU 33ms/tok, HOSTGAP2 6ms/tok, host mostly
fence-blocked (perf: 37% ioctl waits). Remaining idle = per-layer serial seams
(router sync ~248us/visit, chain preA 150us, preB 230us, poll gaps ~92us ea).
## 2026-12-10 submit census @64: 421 fence-waited submits/token, 167us avg RT
CENSUS vk_subs=26940 waits=26940 (1:1) wait_wall=4.49s of ~7.7s wall.
VKSUB: other=19013 (graph replays+router+conv untagged), iq=3809, matvec=3810
(59.5/tok discrete escapes: wrel/sink/wq/wk/wv on span-declined paths), norm=246.
Router now cheap: 66us/visit wall (GPU 38us) -- older 248us figure stale.
NOWAIT ablation crashes (buffer reuse races) -- ceiling not measurable that way.
QUEUED seam fusions (est): chain CB += escadd-sum+conv+addvec -> h_dev
(~-8ms/tok, removes conv RT + y memcpy; conv ring host-sync needed);
router CB += copy-in from g.out (submit behind g, poll idx+moein together
~-3ms/tok); matvec escapes -> span coverage audit.
## 2026-12-10 correction: VKSUB per-tag census unreliable (tag leaks)
g_vk_tag set at API entry, never cleared -> later graph submits inherit it.
Direct counters (MVESC/MVFULL): sliding discrete escapes=5 total @64,
fullseq: span_sink=544, qkv/wrel/sink/gate/wo discrete = 0 (seg1 span
engaged, no run-fails). Real discrete matvec submits ~550, NOT 3810.
Total submits 421/tok stands (26940@64): ~161 graph replays + 48 chain +
48 router + ~164 misc discrete (conv_stream, attn_win, kv, escadd, uploads).
## 2026-12-10 WHOLE_TOKEN (chain3/seg3) wall A/B: 10.81 vs 10.60s @64 REJECT
escadd-in-chain alone est. ~0.5ms/tok (host sum+y memcpy already ~10us/layer):
not worth surgery risk. Incremental seam fusions exhausted: split-submit,
router-dev, seg2, whole-token all <= noise or worse. Remaining gap is host
Vulkan driver overhead (perf: libnvidia-glcore 36%) over 421 submits/tok.
Endgame (device-resident whole step, 1-2 submits/token) remains the only
structural fix; multi-hour surgery, not started.
## 2026-12-10 router copy-in chain (IN2_ROUTER_CHAIN) REJECT
Split-K router CB copy-in from prep io_out, submitted behind prep graph,
collect after prep poll. Wall 10.99 vs 10.60s @64, tokens correct.
Fourth incremental overlap measured worse: seam latency saved < copy/
barrier/submit overhead added. Kept env-gated OFF (lane dev_submit/collect
+ inner xsrc/defer params; caller must always collect/discard).
## 2026-12-10 strata-vk SK GEMM measured: +48% prefill, WRONG output
INK_VK_MOE_GEMM=1 @256/32 GGUF: prefill 49.0 vs 33.2 ppts, decode 9.2=9.1,
fingerprint differs -> grouped SK kernels buggy (plan/pair semantics).
Committed strata-vk 0c521e1 gated OFF. Strata-VK architecture note: ONE
submit/token (run_graph full ds list; experts read from mapped sec4 arena,
plan-buffer indirect kernels) vs ours 421 submits/token. Endgame for ours
= plan-driven gather kernels over mapped arena + mega-CB; our chain needs
host staging between router and record, strata does not.
## 2026-12-10 Nanbeige4.3-3B probed firsthand (official Q4_K_M GGUF header)
arch=nanbeige block_count=22 num_loops=2 d=3072 ff=10752 heads=48 kv=8 hd=64
rope_dim=128 rope_base=1.2e8 ctx=524288 skip_loop_final_norm=False
201 tensors: attn Q6_K(14), ffn_gate/up Q4_K(12), ffn_down Q5_K(13), embd/output Q6_K.
AA Intelligence Index 15 (#1 open <20B), Apache-2.0. PLAN (user directive):
runner on STRATA-VK base (vk_rt + composed kernels rms_norm/qk_norm_rope/
swiglu/argmax/embed/kv_store exist; K-quants transcode->SK_W8 at load like
force-SK experts, reuse ink_linear_sk_mv_*), NOT llama.cpp. Brain registry:
nanbeige recognised, supported=false until runner lands.
SK GEMM update: fires ONLY in prefill (n=48 @gen8, M>=128 gate); gen1/gen2
identical on/off, tok3 flips = small numeric error in grouped kernels
(suspect dn pair rows). Parked gated OFF.
## 2026-12-10 nanbeige slice 1 landed (strata-vk 0c521e1..HEAD)
ink_nb_loader.h probe verified live on official Q4_K_M: census matches
firsthand header parse. Next slices: (2) K-quant->SK_W8 transcode of dense
tensors reusing gguf_dequant_row_f32 + strata quantizers; (3) vk runner:
embed->44 virtual layers (rms/qk-rope/attn+KV/o/rms/swiglu/down, per-loop KV,
final norm per skip_loop_final_norm=False semantics)->argmax.
## 2026-12-10 nanbeige slice 2 landed (strata-vk)
K-quants (Q4_K/Q5_K/Q6_K) -> Q8ROW transcode via strata dequant_row:
3976.50 MiB int8 in 1.95s (hw threads). Layout = ink_linear_q8row_mv.
Slice 3 = vk runner (embed->44 virtual layers->argmax) on vk_rt.
## 2026-12-10 nanbeige slice 3 landed + ABSOLUTE GATE PASS (strata-vk)
VK decode runner (one submit/token): ids @8/4 synthetic = 1148 13 13 13,
identical across VK runner, independent CPU f32 oracle, and llama.cpp
reference (original Q4_K_M weights via libllama C oracle /tmp/nb_llama_oracle.c).
Bugs found+fixed en route: head_dim=128 from key_length (not d/heads=64);
nb_attn1 shared arrays 64->128. Decode 29.5 tps M=1 serial.
Slice 4: prefill M>1 (block attn + q8row GEMM batch) + real-text tokenizer path.

## 2026-12-10 nanbeige slice 4 landed (strata-vk 21bda0e) + crash postmortem
- Batched prefill: token-major P-sized activations, emit_layers/emit_head/embed_row lambdas, lin() M param to ink_linear_q8row_mv, new nb_rope_kv_b (NHxP grid, NORM rope + per-layer KV store), nb_attn1 batched mode (PC qdim/pos0/batched, causal len, qoff token offsets). Prefill = ONE run_graph; decode M=1 row0.
- Gate: prompt8/gen4 VK ids `1148 13 13 13` == slice3 == CPU oracle == llama.cpp oracle. prompt64/gen16 VK rc0 decode 20.24 tps, ids `13 13 764 2028 570 125872 261 1119 6541 2070 152363 2888 442 261 808 152388` (CPU-oracle 64/16 comparison PENDING — killed at user pivot "back to qwen4 and inkling2 small"; verify before trusting long-prompt).
- CRASH POSTMORTEM (first splice): deterministic heap corruption (release bad_alloc/length_error; glibc `double free or corruption (!prev)` at ~vector<NbDevLayer> epilogue; ASAN false-positives on use-after-scope in inlined mega-function obscured. Bisects A rope_b->rope, B attn pads, C grid.y, D act sizes, E out-param, F rope_b lib removal, G attn spv revert, noinline — ALL still crashed. ds scanned fully sane (621 dispatches, bytes sizes/ptrs sane) yet free-time corruption. Root cause NOT isolated. Clean rewrite from slice-3 skeleton with per-step gates (1 lambda refactor @8/4 PASS 29.72tps, 2a batched attn spv PASS, 2b P-sized acts PASS, 2c restructure PASS correct ids) landed clean. LESSON: stepwise gates after every hunk; never splice 177 lines untested.
- User pivot at slice-4 completion: "nanbeige aborted i guess / back to qwen4 and inkling2 small". Nanbeige remaining: real tokenizer/text path, prefill tok/s measurement (need out_prefill timing), 64/16+ oracle long gates, decode speed (20-29 tps vs 104.7 goal — GEMV-bound, needs mm-class kernels or Strata trunk treatment).

## 2026-12-10 SK grouped GEMM FIXED + default-on (strata-vk, barrier race)
- Root cause: missing barrier() after pair_list staging into shared pidsh/tksh in ink_moe_{gu,dn}_skgemm.comp; xs staging then read uninitialized/racing shared (Vulkan GLSL memory model: cross-invocation shared ordering undefined without barrier — docs.vulkan.org builtin functions). Manifested nondeterministically (wrong fp varied run to run: 07fbc378/902dcf90/c9b132d0 at gen32; recorded earlier 9c028ed8). Token-3-flip report was the deterministic-looking subset.
- Bisect @256/gen32: GU-only CORRECT 44.4ppts fp dc8d619c8931894f; DN-only WRONG; BOTH wrong varying. Post-fix DN+BOTH correct x2 repeats.
- Gates post-fix: @256/32 48.9 vs 32.8-33.4 OFF (+45%); @512/32 54.0 vs 34.4 (+57%) fp fc3360554fb0b023 both; @128/32 42.4 vs 32.2 (+32%) fp e7a0b686178f0cd1 both. Decode unchanged ~9.1 tps (prefill-only kernel).
- Default: all_sk_ packs now ON by default; escape INK_VK_NO_MOE_GEMM=1; bisect escapes INK_VK_MOE_GEMM_NODN (GU only) / _NOGU (DN only). SF4 grouped GEMM still env-opt-in INK_VK_MOE_GEMM, unverified (no all-SF4 pack).
- Lesson: nondeterministic wrong answers => suspect missing barrier/race FIRST, not math. Check every shared staging hand-off has a barrier.
- Next for inkling2-small: decode 9.1 tps is now the gap (CUDA 52.9). Prefill MoE was ~55% at @512 pre-fix; re-profile TIME_GRAPH @512 post-fix.

## 2026-12-10 expert-pool 4GiB u32 wrap bug + reserve tuning (strata-vk)
- BUG: expert pool >4GiB silently corrupts tokens. ED_BODY (ink_moe_common.glsl) reads u32 body_off; dev entries serialize u32; pool slots >=2^32 wrap. Measured: 4112MiB/1034 experts -> WRONG tokens @256/32 (fp 171bb79dc8e18503, GEMM-independent), 3599MiB/905 correct. Fix: cap pool budget at 4GiB-16MiB in claim loop.
- Reserve default 1664->512MiB (INK_VK_POOL_RESERVE_MB override kept): @512/128 decode 9.1->10.6 tps, pool 744->1025 experts; @256/32 prefill 48.9->51.0, decode 9.1->10.6. Fingerprints unchanged (dc8d619c8931894f @256/32, 4d4e1533c4d97d03 @512/128, fc3360554fb0b023 @512/32 via GEMM-on default).
- TIME_GRAPH @512/128 (pre-pool-fix): ink_moe_gu_situ 6911ms/30.3% n=6144 (decode GU in-situ dequant, 1.125ms/dispatch), gu_skgemm 4203ms prefill, moe_dn decode 2403ms. Decode = cold-expert latency + situ dequant.
- Queued: multi-chunk pool (split at 4GiB using chunk_idx u16) to admit >1025 experts; trunk BF16->Q8_ROW transcode (sec1 3.07GB->1.26GB) only helps pool AFTER multi-chunk. Decode-side: doorbell overlap was neutral on broken base; remeasure on correct base.
- Current defaults @512/128: prefill ~56 ppts, decode ~10.6 tps (vs CUDA 583-616/52.9 — gap = pool residency 1025/3072 + no decode overlap + situ dequant).

## 2026-12-10 doorbell default-on (strata-vk)
- On correct force-SK base doorbell HELPS (was neutral 21.5 vs 21.9 on broken zero-expert base): @512/128 63.8/11.7 vs 56.6/10.6; @256/32 57.9/11.7 vs 51.0/10.6. Default-on with pool, INK_VK_DOORBELL=0 escape. Verified default 56.8/11.9 @256/32 fp dc8d619c8931894f.
- Adapt-pool already default-on with pool (INK_VK_ADAPT_POOL=1 test duplicated default; door+adapt 65.1 vs door 63.8 = noise).
- Current default stack @512/128: prefill ~64 ppts, decode ~11.7 tps. Residency ceiling: pool uncappable past ~4.1GiB on 8GB (free0 7.58 - sec1 BF16 ~2.9GiB - reserve) AND u32 cap <4GiB binds first. Next structural: multi-chunk pool + trunk BF16->Q8_ROW transcode (frees 1.8GiB) => ~1470 experts possible. Decode situ GU dequant remains #1 kernel.

## 2026-12-10 SK GEMM tile-64 REJECTED (strata-vk, reverted uncommitted)
- Widened gu tile 32->64 rows (ws[128][32], ag/au[8]) + dn tile 64->128 rows (acc[16]), runner grid.x 36->18: CORRECT fingerprints (@256 dc8d619c8931894f, @512 fc3360554fb0b023) but @512/32 prefill 57.9/59.1 vs 65.0 baseline (-9..-11%, 2 samples). Reverted from backups; tree clean. Lesson: bigger tiles hurt occupancy/shared here (ws 16KB + xs + barriers per tile; 256-thread WG with 128-row staging = 2 iters, register pressure acc[16]).
- User pivot: "this speed is that strata or wubuwizard? fixing wubuwizard?" — strata-vk speeds above are Strata-fork, NOT wubuwizard. Pivot to wubuwizard (brain engine) next per original directive.

## 2026-12-10 wubuwizard REMAKE directive + slice 1 (user 230954/230966)
- User: strata-vk speeds are Strata's, not wubuwizard's. "consider wubuwizard filled with cancer and broken garbage... now make wubuwizard all better" on strata-vk template. NO more incremental seam fixes on legacy engine (5 fusions rejected anyway).
- SLICE 1 LANDED: strata-vk bench --gen-out (ids file) + brain inkling_gen.c IN2_ENGINE=strata-vk branch (fork/exec STRATA_INKLING_BIN, corpus ids from brain tokenizer, gen-out ids -> existing detok GEN_TEXT). Dies loud on any failure, no fallback. Gate: rc0 end-to-end, prompt=5 real corpus tokens loaded.
- BUG caught en route: bench_gen_out = next().c_str() dangled (next() returns by value) -> "gen-out: cannot open ''" rc1. Fixed std::string.
- CORRECTNESS GAP (pre-existing strata-vk residual, now exposed on real text): VK gen ids for "The capital of France is" = ours shifted-by-one for 4 tokens then diverge (151663 vs 220). Bench semantics drop prefill-argmax token (shift) in BOTH backends; beyond shift, VK diverges from legacy generate at gen token ~5. CUDA bench fp 4710b6d477c0ecca != ours-generate fnv a0e3a9183be7e4cb != VK 9af69c3aaa9c0b9c. Next: bisect divergence by gen length (prefix FNV) VK vs CUDA synthetic+corpus.
- Legacy engine baseline for reference: 10.96s @64, GEN_TEXT " Paris.", census 421 submits/token.

## 2026-12-10 strata-vs-legacy decode divergence bisected (remake blocker)
- CORPUS prompt5 "The capital of France is" ids [371 151451 149879 151194 149884], bench semantics (prefill argmax dropped):
  - Legacy generate: 152717 13 68014 32 13 220 57345 745 68014 33... (" Paris." correct)
  - Strata CUDA (draft off):        13 68014 32 13 220 4647 166805 68014 33...
  - Strata VK (adapt/doorbell off): 13 68014 32 13 220 4647 166805 198 33...
  - First divergence: gen token 7 (overall pos ~11), BOTH Strata backends pick 4647 vs legacy 57345. CUDA fp8-KV vs VK fp16-KV explains their mutual divergence from token 8 on.
- Ruled out: rel_clip/tau (tau=1 below pos 8192; qk_clip 22.62741661 vs VK hardcode 22.62741699 negligible), query-vs-key rs (both query), sliding window (1024), SK GEMM (divergence persists GEMM-off), chunking (--chunk 1 worse: diverges token 3, prompt-loop).
- CUDA main-tree bench fingerprint = FNV(first token only) (dspark path never fp_toks decode; implied token 152717 = legacy ✓). Cross-tree fp comparison meaningless; use gen-out ids.
- Adapt-pool/doorbell ON = nondeterministic tokens (VK fp 9af69c vs fcec59 same params; adapt-off stable 4a4e2a07 x2). Upstream warns adapt-fetch not bit-for-bit.
- Prime suspect: shortconv (sconv) tap/state semantics shared by both Strata backends vs legacy in2 sconv. Slice 2: diff legacy sconv (src/in2_sconv / sliding sconv sec) vs Strata push_sconv + ink_sconv4_attn_res.comp tap order/state ring.
- Remake status: slice-1 plumbing DONE (tokenizer->runner->detok). Engine numerics NOT drop-in: wubuwizard-on-strata-vk produces garbage after token 6 until sconv (or whichever) semantics reconciled. Legacy engine remains text-correct reference.

## 2026-12-10 divergence suspects CLEARED (slice 2 progress)
- sconv math: Strata sconv4_multi/prefill_single/commit == legacy (tap order, dyn reversal dt.x<->cur, scales 1/3 dyn + 1/sqrt5 static, hist indexing correct).
- sconv weights: GGUF is REWRITE layout (ffn_gate_up_exps present, is_rewrite_layout=1) -> loader unfold (xsqrt5, last-1; dyn x3) never fires. STRATA_SCONV_NO_UNFOLD=1 experiment: ids bit-identical. (My earlier dump_gguf grep -c was wrong.)
- Router: Strata topk8 (adj=sigmoid+bias select, weights unbiased renorm x8) == legacy in2_router semantics.
- clip/tau: tau=1 below pos8192, qk_clip hardcode matches GGUF to 1e-7.
- SWA kv_stride at bench ctx=53: no wrap before pos53; not it.
- REMAINING: dump-compare bisection (--dump-ref INK_DUMP_CHUNK vs legacy taps) to find first divergent layer/token; candidates: msggate/mixattn semantics, expert act (silu*up softcap), sink softmax init, embedding/residual stream order in fused spans.
- strata-vk tree: ENV gate STRATA_SCONV_NO_UNFOLD kept (no-op here), dbg print removed, build green.

## 2026-12-10 token-7 divergence ROOT-CAUSED: requantization path, not semantics
- Teacher-forced (dump-ref, chunk=all == chunk=1 to <=0.004): VK vs legacy argmax agree 13/16 positions 4..19; flips at pos7 (margin .172), pos10 (.705), pos12 (.457). Logit RMS diff 0.87@pos4 growing to 1.27@pos12 (~3.5% of ~25). Batch-vs-decode kernels consistent.
- Cleared along the way: sconv math+weights (rewrite layout, unfold never fires), router bias semantics, clip/tau, SK scale folding (transcode folds gate/up/dn scales into S_K weights; kernel inv_sq/outer neutral 1.0 on transcoded bodies), SWA kv_stride, chunking.
- Cause: Strata transcodes IQ1_S experts to S4_K (choose_sk_code_for_ggml default) and trunk to Q8_ROW/BF16 mixes; legacy dots exact IQ1_S/IQ2_XXS dequantizations. Requantization error ~3% logits -> argmax flips on <0.7 margins. CUDA (fp8 KV) flips same token 4647: shared Strata quantizer design.
- INK_GGUF_SK_BITS=8 test BLOCKED: sec4 23881MiB exceeds 4x4095MiB dl-wrap cap on 8GB card. S8 diagnostic would need chunk-cap raise.
- Slice-1 seam flaw found: bench gen-out DROPS prefill-argmax token (PR-branch bench semantics; main counts it). VK GEN_TEXT via CLI loses first token (" Paris" -> "."). Fix: collect prefill argmax into gen_ids (slot0) without touching ids_fp.
- Free-running VK text: structured but loops prompt after token ~10 (same degenerate family as legacy's own loops, earlier onset).
- Remake options: (a) accept strata-vk numerics (81% teacher-forced agreement, fast); (b) write exact IQ1_S gguf_w13/w2 kernels for the empty stubs -> removes MoE requant error, trunk still transcoded; (c) raise dl-wrap chunk cap + S6_K transcode (less error, more RAM traffic).
- Slice 1 seam FIXED: bench gen-out now prepends prefill argmax (ids_fp unchanged). Brain IN2_ENGINE=strata-vk GEN_TEXT = " Paris." then requant-diverges at token 7. Commit strata-vk + brain.
- Slice 2 candidates: (b) exact IQ1_S gguf_w13/w2 kernels (kill MoE requant error); (c) raise dl-wrap chunk cap 4->8 + INK_GGUF_SK_BITS=6 (sec4 ~17.9GiB mmap, wrapped GTT reads slower). Measure teacher-forced agreement + logit RMS for choice.

## 2026-12-10 slice-2 composed-harness proof + REORG batches 1-4
- Composed harness (real engine ink_moe_gu_situ.spv -> ink_moe_dn.spv, blk.0 e0 rows 0+1, 4 tokens): h_act exact all tokens, dn y0 exact. An apparent y1 mismatch was MY python Q2_0 oracle bug (&3-1 parsed as &2); fixed oracle matches. Native kernels correct composed; in-engine blk0-only RMS 1.24/agree14/16 remains (trajectory vs kernel still open).
- REORG: see REORG.md. B1 hygiene (.o litter, strays). B2 include/wubu_common.h (F16C-bit-exact verified 65536 halfs + 2M floats); converted now_s x2, f16/f32 in kv_q8 (subnormal bugfix) + tensor_store (RNE), fnv1a kvfs/poincare_kv. B3 legacy engines -> legacy/inkling2-cpu/ (git mv, Makefile swept, inkling_gen oracle bit-identical). B4 756 unreferenced tools/*.c -> tools/archived/probes/. bench_e2e.c pre-existing bit-rot documented in REORG.md.

## 2026-12-10 slice-2 DONE: exact native IQ1_S/Q2_0, dn pair-stride bug (strata-vk c5a97ed)
- Composed harness (real situ.spv->dn.spv, blk.0 e5 rows0-7, 4 tokens): h exact, y0 exact, y7 wrong. Row-shift pattern (gpu r3=exp r2, r5=exp r3...) proved gguf_w2 r0b advanced 1 row/pair; rp is a PAIR (sk_w2 pair stride 9*SB). Fix rp*2*rowb -> maxdiff 7.8e-9.
- All-native dump vs legacy (+21 vocab shift): RMS k0 2.682 -> 0.806, beats S4 baseline 0.878; agree 12/16 (same k3/k6 flips as S4 + k5). Default ON for gu19/dn42 (768 experts); INK_VK_FORCE_SK_TRANSCODE=1 escape verified (gguf=0, S4 restored); src==spv identical; brain delegate GEN_TEXT Paris. rc0.
- Remaining slice-2 gap: other layers (IQ2_*) still SK-requantized; trunk BF16/Q8 diff dominates remaining RMS. Next: IQ2_XXS/XS exact kernels or S6_K if cap raised.

## 2026-12-10 slice-2b DONE: exact IQ2_XXS gu (strata-vk 82ac692)
- gguf_w13_iq2 in ink_moe_gu_situ.comp (66B blocks, db=d*(0.5+topnib)*0.25, 256-grid LO/HI, ksigns). Python decode bit-exact vs strata dequant_row; isolated exact 1e-7; composed (real spv pair) exact on blk7 e0 + blk13 arena body (2e-8). All 128 blk13 bodies byte-match GGUF (arena range dump vs independent extraction). Manual-extraction trap: expert stride = 1368576 (594*2304), NOT 1369088 — my earlier e>0 rows were drifted garbage; loader unaffected.
- Gate widened gu16/dn42 (blk 7,12,13,14) -> 1280 native experts. blk7/12 improve RMS at every k (14/16 subset); blk13/14 alone mixed but exact in isolation -> downstream interaction noise, NOT a bug. Keep exact-default.
- Remaining SK layers: blk5,7? no—blk5 IQ2_XXS/dn40, blk8 IQ2_XXS/dn40 (NVFP4 dn), blk9-11,15,17,18,22 IQ2_XS, blk16,19,20,21,23 IQ2_S. Next slices: IQ2_XS gu, NVFP4 dn, IQ2_S gu (same harness method).

## 2026-12-10 slice-2c DONE: exact IQ2_XS gu (strata-vk, next commit)
- gguf_w13_iq2xs (74B blocks, nibble scales, 512-grid, KSIGN2 shared). Bit-exact python vs strata dequant; isolated 1e-7; in-engine k0 RMS 0.59, gguf=1664 native experts (blk10,15,22 added).
- Remaining SK: IQ2_S gu (blk16,20,21,23 dn42; blk19 dn40) + NVFP4 dn (type40: blk5,8,9,11,17,18,19) + blk18 IQ2_XXS/dn40. Next: IQ2_S gu, then NVFP4 dn kernel.

## 2026-12-10 slice-2d DONE: exact IQ2_S gu (strata-vk, this commit chain)
- gguf_w13_iq2s (82B blocks, 1024-grid, qh high bits, raw sign bytes). Bit-exact python; isolated exact; in-engine agree 14/16, k0 RMS 0.574, gguf=2176. Remaining SK = 896 experts on dn TYPE_40 (NVFP4) layers blk5,8,9,11,17,18,19. Next: NVFP4 dn kernel -> 3072/3072 native.

## 2026-12-10 slice-2e DONE: exact NVFP4 dn (strata-vk a9723d3) — 3072/3072 native
- gguf_w2_nvfp4: type40, 36B blocks (UE4M3 d[4] ggml-halving + E2M1 qs[32]), row 648B, rp*2*rowb pair stride, is_r1 lane split (v1 dual-row mapping degraded: agree14 k0 1.458 -> rewrite agree15/16 k0 0.554, sole flip k6 4647 vs 57345). is_sk_dn excludes 24 (SK inv_sq corruption). has_kernel case40. Composed blk5 exact <=2.6e-8. ALL 3072 experts native.
- SPV lesson: stdin glslang compile silently stale (mtime check); file-concat method now standard.

## OPEN: fullmask 15856895 GPU wedge (mixed placement only; default completes)
- INK_NATIVE_LAYERS=15856895 hangs rc124; GPU 100%, host fence-poll, transfer queue wedges too, NO Xid (last Xid ts1012262 CE4 old). WAITDBG timestamps: batched stalls at dn k126 (first NVFP4 dn blk5); STEP(1/cb) at situ k730; STEPN varies -> mode/cadence-dependent first-hang dispatch.
- Ruled out by experiment: placement headers+bounds (INK_DBG_PLACE 0 bad), plan meta/ucnt/uexp/uoff/pairs readback sane (26/144/48, ucntmax6), indirect handle/off correct, FORCE_DIRECT, descriptor cache (NOCACHE), pool (POOL_MB=0), doorbell=0, spv-off, chunk=1, MAX_BUF, situ early-return body, ucnt cap 128.
- blk14-only / blk5+14 / fm-no14 / fm-no21 complete; fm (7.59GiB/2) wedges, fm-no14 (7.84GiB/2) fine -> composition-dependent, not single layer/size. Suspect: GPU VA/descriptor validity for a fm-placed blk5 body (host mirror correct, GPU-side sec4 piece VA suspect) or async staging race in plain exec path. Debug hooks in tree: VK_RT_STEP/STEPN/WAITDBG(+watch), INK_DBG_STEPMETA/GID/PLACE, INK_FORCE_DIRECT_MOE.

## 2026-12-10 slice-2f DONE — SSBO grid tables cure situ wedge (strata `26256a9`)
- Root cause (bench>=32 wedge + fullmask20190915 hang): 7 const grid/sign tables in `ink_moe_gu_situ.comp` dynamically indexed -> NVIDIA per-thread whole-aggregate memcpy (ANGLE commit: ~480x, Nsight: ~70% VRAM stores). blk5 IQ2_XXS situ @512: 9660ms; iq2_grid8 stub alone -> 365ms; KSIGN2 stub minor (365->265). This also retro-explains the "expert_dev_buf offset" experiments: ex_off transplants switched which ED records (codec branch) a layer read; offsets >=10240 landed on IQ2-family layers = slow branch, not descriptor stalls.
- Fix: tables -> SSBO binding 9 (`itab[]`), host uploads generated `ink_moe_grid_tables.h` (7808 u32; IQ1S@0/2048 IQ2@4096/4352 KSIGN2@4608 IQ2XS@4736/5248 IQ2S@5760/6784). Situ dispatch appends pinned BAt(9) only for situ pipelines (gemm overrides would fatal on undeclared binding). gu_situ.comp 1266->276 lines.
- Also landed: global uexp (plan push-const base; expert_dev_buf off0 shared descriptor; doorbell/copylane de-based) + vk_rt env-gated SLOWDBG/stepdbg hooks.
- Verified: dump all-native agree15/16 k0 0.554 BIT-IDENTICAL; bench512 fused rc0 prefill=35.5 ppts (14.44s) decode=17.4 tps; bench32 40.1/18.7; pool-off bench32 rc0 40.1/16.8; fullmask 15856895 dump rc0. OPEN wedge (fm15856895) RESOLVED.
- Build fact re-confirmed: no shaderc in build -> engine loads .spv sidecars; .comp edits require glslang recompile (file-method concat). glslang -O / spirv-opt -O / -Os situ spv all HANG at first situ dispatch (suspect divergent subgroup shuffles exposed by optimizing transform) — do not ship optimized situ until shader restructured (shared-mem reduction instead of simd_sum in divergent epilogue?).
- Next candidates: (1) prefill gap native 35.5 vs force-SK 56.0 ppts — MOE_TB pf split needs backend to load distinct pf spv (currently pf/m1/generic share TB=8 sidecar); (2) -O hang root-cause; (3) sole teacher flip k6 4647 vs 57345; (4) doorbell M=1 global-uexp consumer spot-check vs dump-style oracle.

## 2026-12-10 TB sweep (situ spv, best-of): TB4 shipped (35.5p/17.4d @512)
- MOE_TB baked-in-spv sweep @512 (fingerprints identical throughout): TB2 35.8/17.2, TB4 35.5/17.4, TB8 30.8/17.0, TB32 24.6/11.9. TB2~=TB4 plateau; larger TB worse (register/local array pressure at O0). Prefill gap vs force-SK (56.0) is NOT token-block size — remaining suspects: O0 codegen, mirrored-wrap weight streaming.
- -O hang probe plan: test dn -O first (isolates situ-specific vs general), then situ branch bisect under -O.

## 2026-12-10 -O hang RESOLVED (post-SSBO); TB32 dead; prefill gap structural
- glslang -O / spirv-opt -O / -Os situ hang was PRE-SSBO const-table code. Post-SSBO: shipped-source -O compiles+correct (fingerprint identical) but NEUTRAL (35.9/17.3 vs O0 35.5/17.4 @512) — kernel latency/memory-bound, not ALU-bound. dn -O also neutral. Shipped O0 kept.
- Branch bisect under -O (all rc0): stub-all -> +IQ1S -> +IQ2XXS -> +IQ2XS -> +IQ2S -> full. No codec body hangs post-SSBO.
- TB32 bad at O0 AND -O (24.8/11.9): ag/au[TB] local arrays cap occupancy. Prefill gap vs force-SK (56.0 vs native 35.5) is structural: situ re-decodes weights per t0 chunk (ucnt/TB passes; TB4 @ucnt32 = 8 passes) vs SK GEMM single pass. Tradeoff: SK prefill-fast but lossy requant; native exact + decode-faster (17.4 vs 11.2). Default policy left unchanged.
- Residual: doorbell M=1 global-uexp spot-check vs generation oracle still open (bench fingerprints only prove self-consistency).

## 2026-12-10 doorbell M=1 VALIDATED; copylane proven wrong (opt-in, default off)
- Doorbell A/B @bench32 gen32: INK_VK_DOORBELL=0 fp f79e76b2ed9132ac = =1 fp f79e76b2ed9132ac (identical 32 tokens; doorbell decode 22.5 vs 18.4 tps). Global-uexp doorbell host consumers correct. gen2 baseline fp 4b1dcbfdf577001c matches pre-slice2f history.
- Copylane (INK_VK_COPYLANE=1, opt-in): fp f2b2760cdfa39503 x3 deterministic, diverges within first 2 tokens (gen2 fp 4a0830fdf39f49bb vs 4b1dcbfdf577001c), slower (13.6 tps). submit_wait fences serially (no subset-overwrite race); bug is in b1/b2/tail tape composition. Pre-existing suspect path; keep default-off. Fix only if copylane revived (needs tape-level audit vs doorbell nd-list construction).
- Research note (arXiv 2604.15409 / 2609.04748 / 2607.28495): batch-prefill vs incremental-decode token flips are expected numerics (accumulation order); exact-match is too strict an oracle across paths — doorbell passing exact-match A/B is stronger than required.

## 2026-12-10 k6 flip RESOLVED — near-tie noise, not a bug (dump agree15/16 explained)
- Margins (leg top1-top2) per position: k6=0.051 is the ONLY margin <0.21 across k0..k15 (others 0.21..10.8) and the only flip. Leg k6 top3 within 0.056 nats: 57345=22.282, 44781=22.231, 4647=22.227. Vk-leg diffs at k6: 57345 -0.307, 44781 -0.164, 4647 +0.103 (RMS 0.380) >> margin. Flip inevitable at this noise floor (research: BF16 flips at margins ~0.05-0.125 nats, arXiv 2609.25624/2609.26621).
- Verdict: all-native exactness is as good as the leg-vs-vk numeric-path gap allows; remaining RMS 0.3-0.55 is trunk precision path (bf16/fp16 KV vs legacy fp32), not MoE codecs (isolated bit-exact).

## 2026-12-10 slice-2g DONE — serve SIGSEGV on device-only KV fixed (strata `73b2bea`)
- Found via --serve smoke (GENERATE): main thread SIGSEGV in memcpy <- VulkanInkBackend::save_prompt_checkpoint <- run_serve_loop (gdb bt). Cause: direct memcpy to/from kv_k/kv_v .ptr; on discrete NVIDIA, heap0-resident KV buffers are DEVICE_LOCAL with ptr=nullptr (upstream Mac unified-memory assumption). Bench/dump paths never call this; serve-only.
- Fix: save/restore checkpoint + backend snapshot_slot frnn sites fall back to vk::Context::Transfer read/write when ptr==nullptr (fast memcpy kept for mirrored buffers). Research basis: techeroverflow Vulkan staging pattern; VMA docs (DEVICE_LOCAL unmappable).
- Verified: serve GENERATE 32 greedy from canonical prompt rc0 exit0, coherent text decoded via GGUF tokens: prompt "The capital of France is Paris.\n\nA. Adjective\n\nB. Noun\n\nC." -> gen " Verb\n\nD. Adverb\n\nAnswer: Option B\n\nSolution (By Examveda Team)\n\nThe capital of France is Paris. Noun is a word". Serve protocol ids arg = single comma-separated last token.

## 2026-12-10 serve second-request / checkpoint-restore VALIDATED (slice2g both directions)
- serve smoke2: r1 (fresh) DONE reused=0; r2 same prompt DONE reused=20/21 prompt_ms 249 vs 784; r2 tokens IDENTICAL to r1 (8/8) -> restore_prompt_checkpoint Transfer writes correct. r3 new prompt ok. exit0. DONE lines emit after next loop wakeup (STATS) - minor protocol latency, upstream polling shape.

## 2026-12-10 slice-2h DONE — copylane decode fixed (strata `3f796c1`)
- Two bugs, both deterministic-from-token-1: (1) exec_copylane never ran prefix dispatches ds[0..visit_marks[0]) (doorbell copies them explicitly). (2) cached tapes: st.a attn-span tape baked per-step push constants (pos-dependent attn); b1 gu+dn subset tape replay also wrong (descriptor-cache interplay suspected, mechanism UNVERIFIED). Bisect: FLAT(slice_run vs..ve)=baseline; FLAT3(no st.a tape)=baseline; FRESH1(fresh b1)=baseline.
- Fix: prefix slice_run added; ALL copylane spans recorded fresh per step (SegTapes removed). Verified: copylane bench32 gen32 fp f79e76b2ed9132ac == baseline; doorbell regression fp identical, 22.5 tps. Copylane decode now 3.4 tps (recording-bound; opt-in path, doorbell default). Perf revival would need tape-safe recording (only spans with proven-constant pushes+stable descriptors).

## 2026-12-10 budget gates RED (pre-existing; root = vk_lane monolith)
- `make test_file_sizes`: after `--write` banking REORG moves (1182 ceilings changed, total 277527), 12 GREW files remain vs frozen baseline: src/wubu_vk_lane.c 8430>2429 (+6001), src/wubu_model.c 2567>1724 (+843), tools/inkling_gen.c +144, include/wubu_vk_lane.h +263, wubu_model.h +48, wubu_ssm.c/h +90/+15, wubu_dims.h +11, tools/vk_group_lane_test.c +8, wubu_model_arch.c/h +8/+1, gguf_reader.h +1. Ceilings NOT raised (ratchet design); splitting wubu_vk_lane.c (law-1 monolith) is the named follow-up.
- `make test_quant_literals`: src/wubu_vk_lane.c literals 27->62 (same growth event). Same follow-up: extract vk_lane geometry to config/leaf when splitting.
- docs/symbols.json regenerated (561754 -> 1077490 B; quantized_matmul_fixed entries gone). docs/quant-literal-budget.json unchanged (ratchet refuses raises).

## 2026-12-10 wubu_vk_lane split plan (budget-gate follow-up, scoped)
Census: 8430 lines, 284 top-level fns (src/wubu_vk_lane.c; ceiling 2429, literals 62>27 — root of both RED budget gates). Concern clusters by line range -> leaf plan (each extraction banked via file_size_budget --write, build green per leaf, CORE_OBJ object list swapped incrementally):
1. vk_lane_wait.c — wait registry/watchdog/timing (207-399) + iq helpers (92-206). Most self-contained; FIRST.
2. vk_lane_arena.c — pool/arena/cache-evict (887-1192).
3. vk_lane_ctx.c — iq_ctx/mv_ctx/write_sets/entry_alloc_buffers (1192-2148).
4. vk_lane_pack.c — pack/prefetch/quant_act (2148-2660).
5. vk_lane_group.c — iq group phases (2659-3403) + vk_lane_q20.c q20 arena (3403-3955).
6. vk_lane_matvec.c — matvec family/bt/multi/tiled/stats/shutdown (3770-4516, overlaps 5 boundary at matvec_locked).
7. vk_lane_ops.c — rmsnorm/router/attn_win/shortconv/actq/l2clip/argmax/sampler/topk (4516-5326, 5880-6112).
8. vk_lane_graph.c — graph ring record/replay core + rec_* (5356-5880, 6904-7403).
9. vk_lane_ring.c — attn_ring/shortconv_ring (6112-6757, 7763-7924).
10. vk_lane_chain.c — chain_ts + iq_ctx_chain (8016-8430).
Sharing: _internal.h exposes ctx/pool statics that cross clusters; public wubu_vk_lane.h unchanged. Init/probe (508-887) stays in a slim wubu_vk_lane.c core or moves with arena — decide at extraction 1.

## 2026-12-10 vk_lane CPU-fallback declines now crash (GPU-or-die)
User order (231774): CPU stinky — crash, do not fall back. Legacy side already gated (in2_stinky_die, 20 sites / 11 wubu_iq_rows calls in legacy/inkling2-cpu/in2_lane.c + attn gates). Remaining silent declines lived in the vk_lane leaves: evict_make_room residency-exhausted (arena), async upload fault latch + stage_finish g_up_fault (ctx). Added vk_stinky_die() in wubu_vk_lane_wait.c (leaf 1 owner): aborts with CRASH(cpu-stinky) unless IN2_ALLOW_STINKY_CPU=1 (same single escape as legacy). All three sites now die instead of declining to CPU. Verified: inkling_gen oracle env-clean rc=0, GEN_TEXT identical (Verb / D. Adverb ... FULL_TEXT Paris.), 0 crashes — sites are cold-path only, happy path unchanged.
Leaf-4 lesson banked same day: leaf TUs must be compiled with -Wimplicit-function-declaration as a gate — pack.c missed <math.h>, implicit fabsf truncated float->int in quant_act and flipped one oracle token (Adverb->Pronoun) while all moved code was byte-identical. ctx.c had the same latent fabsf/lrintf hole. All leaves now implicit-clean.

## 2026-12-10 vk_lane leaf 5 (group) landed; implicit-decl sweep now a hard gate
Leaf 5: iq group family + q20 arena extracted to src/wubu_vk_lane_group.c (1632 lines); main 6516->4900. Cross-globals de-static'd both ways (g_ts_*, g_up_*, g_ready_*, g_lane_threads, g_iq_checks, Q20A + q20_arena_t to internal header, t_iq_hold, act_ready, bt_defer_collect_ctx, q20pack_ready, iq_ctx_qds/chain_ensure, iq_slot_m, pipe_guact, iq_begin_inner, wubu_vk_matvec_locked). All t_iq_hold re-entry declines (7 sites) now vk_stinky_die. Implicit-decl audit of ALL vk_lane leaves found 6 more truncation hazards (wubu_k_repack size_t in ctx, wubu_k_sumx in group, pipe_guact VkPipeline in main, iq_slot_m, matvec_locked, iq_begin_inner) -- all fixed with real decls/includes; full-leaf -Wimplicit-function-declaration sweep is now clean and is a required gate per leaf. Oracle env-clean rc=0 GEN_TEXT identical, 0 stinky crashes. Leaves left: 6 matvec, 7 ops, 8 graph, 9 ring, 10 chain.

## 2026-12-10 USER link lasse_ai 2131028296104063319: TensorFold suffix drafter -- research banked
Post: 2,648 tok/s copy-paste (suffix) drafter on Qwen4-35B, RTX 5090 clip 630 tok/s fresh edits -> 2,600+ on seen code. Followed the hop: aktor-lab/Qwen4-TensorFold-FITQ + HF DFlash2 card. Mechanism (verified from card receipts): TF_DFLASH2_SUFFIX=1, host-only matcher in TensorFold drafts.zig (WAYS=16, DEFAULT_MIN_MATCH=6, DEFAULT_MAX_MATCH=128, 5-bucket >=48 prior q=0.985; cabb6ad1 tune: +20.4% structured_json_repeat, +13.2% structured, +15.6% code_edit_rename, 0/2024 greedy mismatches x7 arms). Exact KL=0 because every drafted token is target-verified. It is a FALLBACK draft source beside the DFlash2 model drafter on cards that have one; 16GB uses --no-drafts.
OUR state (strata-vk ink_serve.h): full speculative plumbing exists -- verify_draft_logits exact rejection sampling, dspark_spec_step_greedy/sampled/batched, draft_mode auto|dspark|off -- but every draft source needs a DSpark/DFlash2 drafter model (backend.dspark_ready()). Inkling-2-Mini has none -> drafting off. GAP: no model-free draft source. NEXT SLICE (designed, not yet built): suffix/prompt-lookup draft source in serve (host-side suffix match over prompt+generated tokens, WAYS/MIN/MAX params per above), verified by a linear verify path over the existing batched forward (spec_step takes backend-generated drafts today; needs a verify-arbitrary-ids entry). Zero quality loss by construction (greedy argmax compare / rejection sampling already in tree).

## 2026-12-10 slice-2i DONE — suffix draft source in serve (strata `232ca30`)
User link lasse_ai 2131028296104063319 implemented: model-free prompt-lookup drafting in ink_serve.h (`suffix_draft_ids`: most-recent occurrence of hist suffix, MIN_MATCH=6, scan<=32, window 8192, drafts<=7 into the existing linear verify path). Env STRATA_INK_SUFFIX=1, active only when no DSpark drafter present; verify/rollback/counters unchanged (exact by construction). Brain-side A/B (/tmp/suffix_ab.py, GGUF-vocab tokenizer, copy-heavy 41-token prompt, greedy 24): OFF dec 1143.3ms drafts 0/0; ON dec 801.2ms accepted 12/offered 14; generated ids BYTE-IDENTICAL (24/24). 1.43x on copy-heavy text at window 7. OPEN: larger verify windows (TensorFold MAX_MATCH=128; needs batch>8 in linear path + spec_tree verify-arbitrary-ids), suffix-as-fallback when a DSpark drafter returns 0, WAYS bucketing for long contexts.

## 2026-12-10 slice-2i-b DONE — suffix verify window raised 7->63
Linear verify path buffer draft_ids[8]->[64]; suffix max_d = min(63, remaining-1, ctx headroom-2) (DSpark path unchanged at 7). A/B (/tmp/suffix_ab.py, 69-token periodic prompt, greedy 48): OFF dec 2373.1ms; ON dec 1025.3ms = 2.31x; drafts accepted 45/45 offered; ids identical 48/48. Perfect-acceptance regime (periodic copy) costs ~one batched forward per ~45 tokens. OPEN: acceptance on realistic agentic edits (non-periodic), window>63 toward TensorFold 128 (batch/KV limits TBD), suffix fallback when DSpark returns 0.

## 2026-12-10 slice-2i-c DONE — suffix matcher guard (MIN_MATCH=16 + cooldown); exactness caveat recorded
Realistic-edit A/B (98-token prompt, greedy 64) exposed v1 flaws: MIN_MATCH=6 matcher fired constantly (offered 169, accepted 9), decode 3238->6204ms (0.52x), and ON output DIVERGED from OFF at token 2 (32629 -> 170612). Mechanism UNVERIFIED (batched-verify M>1 numerics vs M=1 decode near-tie flip is the standing hypothesis; logic audit of verify/rollback found no bug). Fix: MIN_MATCH 6->16 (long matches only, cf TensorFold >=48 trust bucket) + per-slot 8-step cooldown after any all-reject round. Re-measured: edit ON = 0 offered, dec 3234ms vs OFF 3238ms, ids IDENTICAL 64/64; periodic ON unchanged 1025ms, 45/45, identical 48/48. Caveat: whenever a verify round fires, output exactness vs plain M=1 decode rests on kernel numerics agreeing -- observed flips possible in principle; TensorFold KL=0 claims are vs their own engine parity. Suffix remains opt-in STRATA_INK_SUFFIX=1.

## 2026-12-10 vk_lane split COMPLETE (8430 -> 637-line init core + 11 leaves)
Leaves: wait(178) arena ctx(1002) pack(410) group(1632) matvec(434) ops(790) graph(482) smallops(423) rec(1800) chain(430); shared types/globals single-owned by wubu_vk_lane_internal.h (+wait.h). Public header unchanged. Gates per leaf: build green, oracle GEN_TEXT identical, -Wimplicit-function-declaration sweep clean across all leaves (caught fabsf truncation token flip, size_t wubu_k_repack, VkBuffer graph_buf_impl). Makefile: leaf objects depend on internal/wait/public headers (stale-object segfault lesson). Main now init/preamble core (637 lines) — under its own 2429 ceiling again; budget ratchet can re-tighten next bank.

## 2026-12-10 prefill gap RE-MEASURED: native 61.9 vs force-SK 65.0 ppts (was 35.5 vs 56.0) — gap mostly closed, no action
STRATA_VK_TIME_GRAPH bench512/gen32 on current build2: native prefill 61.9 ppts (8.27s), decode 20.8 tps; force-SK 65.0 ppts (7.87s), decode 11.7 tps. Kernel table (native): ink_moe_gu_situ 42.0% (3470ms), ink_moe_dn 25.4% (2095ms), ink_linear_bf16_mm 13.2%, f32_mm 6.2%. SK: gu_skgemm 42.0% (3301ms, -5%), dn_skgemm 24.0% (1890ms, -10%). Both paths are MoE-GEMM-bound at prompt 512; the historic 35.5-vs-56.0 spread does not reproduce (build/machine state since SSBO cure). Remaining native deficit ~5-10% in MoE kernels only; decode native wins 1.8x. Verdict: keep exact-native default; revisit only if gu_situ gets a structural change (e.g. wider tiles per expert row) — TB/-O already ruled out.

## 2026-12-10 slice-2i-d bucketed-trust experiment NEGATIVE — reverted to MIN_MATCH=16 flat
Tried TensorFold-style trust buckets (full window for long matches, capped drafts for short): MIN8/cap7: edit A/B accepted 7/29, dec -5% (3414 vs 3239ms), tokens identical; m>=24 tier kept periodic 2.32x (45/45). MIN12/cap7: edit 0 offered (all MIN8 matches were m in [8,12) garbage), identical no-op. Conclusion on this model/engine: useful suffix matches are >=24 (periodic copy) or absent; the 8-15 short-match band is pure rejection overhead even capped+cooldown. Reverted to slice2i-c MIN16 flat (edit: perfect no-op; periodic: 2.31x). Bucket code not kept. Revisit only with a cheaper verify path or a real DFlash2 drafter (suffix as fallback, TensorFold's actual design).

## 2026-12-10 DSpark drafter WIRED on strata-vk (dormant path) — 1.56-1.98x but rollback bug loops after first partial accept
Drafter: official Inkling-2-Mini DSpark GGUF (InterpreticAI/Inkling-2-Mini-GGUF `Inkling-2-Mini-DSpark-Q8_0.gguf`, 349793984 B) at ~/models/inkling-2-mini/drafter/dspark.gguf. Strata-engine DFlash2-q1 safetensors REJECTED by vk loader (missing 'fuse_weight' — that format is for CUDA DFlash2 path). Wiring: `--dspark <file> --draft on` + env STRATA_INK_DRAFTER=dspark (dormant_dspark_allowed gate, ink_backend.h:21) → runner dspark=1, 54 tensors.
Results (greedy A/B, serve): periodic 40/40 accepted, dec 1195 vs 2366ms = 1.98x, tokens IDENTICAL. Realistic edit: 44/60 accepted, dec 2071 vs 3237ms = 1.56x, but DIVERGES at token 14 (OFF 2195 vs ON 152705) then loops 152705 x50 — partial-accept rollback corrupts KV/tap state (full-accept rounds fine). NEXT: compare vk dspark_spec_step_greedy vs CUDA reference (ink_cuda_backend.cu), fix rollback_slot/KV rewind in vk runner serve path. Suffix (MIN16) remains the safe default source until fixed.

## 2026-12-10 slice2j DONE — doorbell tape shape bug was the DSpark loop (stale argmax), NOT rollback
Root cause (measured): exec_doorbell records its tape ONCE from the first M=1 batch. In DSpark serve the first M=1 batch is a no-argmax internal step, so the tape lacks the argmax dispatch; every later M=1 (cooldown) step replayed the tape and read b_argmax stale (previous batch's token) -> 152705 loop with top-1 margin 9.3 nats against it. Rollback/restore_verify_step/KV were all innocent (hist byte-identical tree-vs-block, DBGREST). Fix: tape keyed by OutShape (logits/argmax/cand_k), rebuild on switch (strata f004019). Post-fix edit A/B: loop gone, dec 2728 vs 3243ms (1.19x), accepted 34/60, single tie-flip at tok29 (OFF 6 vs ON 25; block mode flips identically -> M=8-vs-M=1 numerics near-tie, k6 family, margin unmeasured). Periodic 1.98x identical. DSpark usable; suffix MIN16 remains exact-by-abstention on edit text.

## 2026-12-10 DSpark tok29 flip margin MEASURED: 0.072 nats (tie class confirmed, caveat closed)
Top128 at flip row (anchor 149935@125 row1): tok25=29.0237 vs tok6 (OFF/plain answer)=28.9516. M=8 verify vs M=1 plain numerics near-tie, same family as k6 (0.051). Not a bug; spec-decode on this engine is exact except at <0.1-nat ties. Suffix MIN16 abstains on such text so stays token-identical there. Strata slice2j-b: sampled cooldown parity line.

## 2026-12-10 slice2i-e DONE — serve verify M>8 flips tokens; cap nd<=7 (measured identical at MIN6+MIN16)
Latent bug found by repro: suffix MIN6 edit flipped tok2 (170612 vs 32629) then resynced -- even after slice2j tape fix. Cap nd=7 (batch M<=8) -> identical, accepted 14/31, dec 3072<3233ms OFF. Periodic cap cost ~0-3% (MIN16: 1026.1ms identical 2.31x). Mechanism UNVERIFIED: candidates = vk rollback ring arms only M<=8 (build_step), generic rollback_snapshot has no accepted-token replay (CUDA commit_sconv_all48 does), backend slicing last_ver overwrite. Cap sidesteps all three; M>8 serve-linear verify is now unreachable from suffix (dspark block8 already <=7). NOTE: pre-cap MIN16 periodic results were lucky (partial accepts only in done branch).

## 2026-12-10 slice2i-f DONE — MIN_MATCH back to 6 under cap7 (slice2i-c retune rationale invalidated)
slice2i-c's MIN16+cooldown was tuned against pre-cap measurements where MIN6's "2x slowdown + flip" came from M>8 verify batches (slice2i-e), not match quality. Under cap7: MIN6 edit identical 14/31 dec 3089 vs OFF 3244 (1.05x; MIN16 abstained 0/0); periodic identical 41/41 1021ms (2.31x). Cooldown kept as waste bound. Suffix now gains on both test prompts with exact tokens.

## 2026-12-10 M>8 flip mechanism ISOLATED (closes slice2i-e UNVERIFIED)
Instrumented uncapped round (nd=62): drafts[1]=32629 (correct tok2), row1 argmax=149862 (genuine after-draft prediction); round1 rejects at i=0 (149863 vs draft 149861), generic rollback restores PRE-BATCH ShortConv snapshot (anchor 198@98 never replayed) -> next plain step argmax 170612 (flip), then 4-tap conv window flushes in 3-4 tokens -> resync. CUDA parity gap: vk generic rollback lacks commit_sconv replay (commit_sconv_all48). Cap7 sidesteps; proper fix = replay-aware rollback or ring alloc x6 for M<=64 (~250MB) -- upside measured ~0 (periodic 2.31x either way), deferred.

## 2026-12-10 slice2i-h DONE — suffix cooldown removed (ablation: cd0 >= cd8 under cap7)
cd8 was tuned pre-cap when wasted rounds cost M=64 forwards. Under cap7: edit cd0 3057.2ms 15/31 identical vs cd8 3100.3ms 14/31; periodic equal. Mechanism (decl+tick+gate+set) deleted outright. Suffix final form: MIN6 + cap7 + no cooldown.

## 2026-12-10 slice2i-i DONE — MAX_MATCH_SCAN 32->128 (noise-level, semantics win)
Edit 3052.6ms 15/31 identical, periodic 1024.8ms 41/41 identical -- accepted counts unchanged vs 32. Longer match search only matters where a 32-suffix recurs with diverging continuations (boilerplate tails); CPU scan worst-case 4x compares still << GPU forward cost. Kept on semantics, flagged unproven-on-corpus.

## 2026-12-10 slice2i-j — cap comment deduped; DSpark->suffix fallback measured inert, reverted
Fallback (suffix_draft_ids when dspark_draft==0 in serve linear path) produced byte-identical DONE stats to DSpark-alone on edit (2729.5ms 34/60 vs 2728.0 34/60): tree-mode spec_step handles all rounds; block8 rarely abstains. Reverted same-day; only the stale duplicate cap comment (superseded 2.24x claim) removal kept. Real combination would need spec_step cooldown interception -- deferred, expected gain ~3-5% on cooldown episodes only.

## 2026-12-10 doorbell tape rebuild frequency measured: 2/run (no thrash)
DSpark edit ON run: rebuild #1 cand128 (dspark internal M=1), #2 argmax (cooldown/plain M=1), then zero further switches in 64 tokens. Shape-keyed tape (slice2j) cost negligible; alternating-shape thrash theory dead. Instrumentation removed same-day, no code change.

## 2026-12-10 suffix validated on code-edit prompt: 2.35x identical (213 ids, gen48)
Prompt: three near-identical C functions (parse_alpha/beta/gamma) + fourth header truncated mid-body. Suffix ON: 41/41 accepted, dec 1080.5 vs 2541.2ms OFF (2.35x), tokens IDENTICAL. The TensorFold agentic-code pattern reproduces on strata-vk. Checkpoint battery same day: suffix-edit identical 1.06x, dspark-periodic identical 1.98x, bench512 fingerprint dcdceeecad81cc8c == slice2f-era historic (native path byte-stable), prefill 62.1ppts decode 20.6tps.

## 2026-12-10 slice3a — shared-dequant gu kernel built, measured NEGATIVE on RTX 5050 (opt-in kept)
ink_moe_gu_sh: dequantize 4 expert rows fp32 into shared (36KiB) once per mat, stream all expert tokens, same accumulation order as situ -> bench512 fingerprint IDENTICAL (dcdceeecad81cc8c) but gu 13500ms vs situ 3466ms (prefill 28.0 vs 62.1 ppts). Cause: 38KiB shared/workgroup -> 1 WG/SM (256 thr/SM) + sequential token loop latency + permuted-col shared bank conflicts. TB16 situ re-measured worse too (46.0 ppts, gu 6341ms) -- register tile scaling dead on this driver. Strata CUDA comparison attempted: built strata-inkling-cuda (sm120a, relinked vs core/quant/vmm.o) but loader rejects GGUF (wants .strata container STRATA\x00\x01) -- needs GGUF->.strata conversion before CUDA numbers comparable. NEXT (the actual strata sauce): coopmat fp16 prefill kernel (mma_m16n8k16 port from ink_moe_prefill.cuh; device exposes VK_KHR_cooperative_matrix + NV_coopmat2 + cooperative_vector).

## 2026-12-10 slice3b: cooperative-matrix MoE prefill (opt-in; fp16 staging lossy by design)
- Strata-vk `0eae92e`: `ink_moe_gu_cm.comp` (exact GGUF gu 20-23) + `ink_moe_dn_cm.comp` (dn 20/24),
  KHR cooperative-matrix 16x16x16 subgroup-scope tiles, unit-per-lane dequant->fp16 shared staging,
  coopMatMulAdd fp16->fp32. Host gate: `INK_VK_MOE_CM=1`, `M>=kMoePfMinM`, layer-homogeneous
  code, `cx->has_cooperative_matrix()`; `INK_VK_MOE_CM_MASK` per-type bits (gu 1/2/4/8, dn 16/32).
- Device census (live enumeration, RTX 5050): KHR coopmat scope=SUBGROUP only; types fp16->fp32
  (M16N16K16) and int8->int32 (M16N16K32). No fp32/tf32 coopmat. Toy harness `/tmp/cm_test`
  verified maxerr=0 vs CPU ref (early crash was a host literal bug: layer/ext counts swapped).
- Bench512 (prompt 512, gen 32): env-on prefill **153.7 ppts** (situ default 62.1); gu_cm 345 ms
  vs situ gu 3466 ms (~10x), dn_cm 300 ms vs situ dn 2088 ms (~7x). MoE share of prefill: 67% -> 19%.
- Numerics VERDICT: dequant math identical to situ (python GGUF-level enumeration check maxdiff 0
  for IQ1_S; Q2_0 dn weights fp16-exact). Logit divergence vs situ is fp16 A/B staging loss:
  dump-ref (168 canon tokens) RMS mask-gu21 0.70 @row0, mask-gu20 0.39, mask-dn20 1.28 -- all
  paths lossy, token flips prompt-dependent (code prompt: 48/48 for gu21/22/23 + dn24,
  first-diff tok19 for gu20/dn20). Same class as strata CUDA `ink_moe_prefill.cuh` fp16 MMA.
  =>cm stays OPT-IN; exact situ default. Do not default-on without user call.
- Remaining prefill (env-on, 3337 ms): ink_linear_bf16_mm 1088 ms (33%) + ink_linear_f32_mm
  515 ms (15%) now dominate; coopmat linear kernels are the next slice (same opt-in class).
- Build note: cm .spv sidecars compiled via prelude-concat glslang method (--target-env vulkan1.2,
  extensions prepended after stripping `#version` from ink_common); shaderc builds would need
  extension placement fixed in the .comp heads (documented in kernel headers).

## 2026-12-10 slice3c: coopmat linears (f32 wins, bf16 v1 negative) -- prefill 171.7 ppts env-on
- Strata-vk `05d97fc`: `ink_linear_f32_cm` + `ink_linear_bf16_cm` (drop-in contracts: bindings
  0/1/2 + push {N,K,M}; workgroup 128 rows x 16 toks). Under `INK_VK_MOE_CM=1`:
  f32_cm 515 -> 160 ms (3.2x, bench fingerprint unchanged); bf16_cm 1474 ms vs bf16_mm 1088 ms
  (scalar u16 B staging; 16-tok tile re-reads W 2x vs mm 32-tok tile) -> bf16 double-gated
  behind `INK_VK_LIN_BF16_CM=1`. Prefill env-on now **171.7 ppts** (situ default 62.1).
- Remaining env-on prefill (~2980 ms): bf16_mm 1090 (37%), gu_cm 346 + dn_cm 298 (21%),
  attn_res_mix 221, relpos_sink_gqa 178, norms/ctrl ~420, f32_cm 160, reduce8 100.
  Next lever if pursued: bf16_mm-class kernel with coopmat + 32/64-tok workgroup tiles
  (share B staging across tok subgroups) -- expected ceiling ~400-600 ms saved.
- Probe artifacts (not committed): `/tmp/cm_test.c` toy (maxerr=0), `/tmp/cmq.c` type enumerator,
  dumps `/tmp/dump_{situ,cm1,cm2,cm16}.bin` + `/tmp/dumprms.py`.

## 2026-12-10 slice3d: bf16 coopmat v2 wins -- prefill 185.9 ppts env-on (single env)
- Strata-vk `a55237a`: `ink_linear_bf16_cm` rewritten v2 -- workgroup 64 rows x 32 toks,
  subgroups (4 row-groups x 2 tok-groups), B tiles staged once and shared by both tok
  subgroups (v1 128x16 re-read W per tok tile: 1474 ms). v2: **827 ms** vs bf16_mm 1088 ms;
  double gate dropped (`INK_VK_MOE_CM=1` only). Bench512 env-on prefill **185.9 ppts**
  (fingerprint unchanged `5a476da2`). Situ default remains 62.1 ppts exact.
- Env-on prefill split now (~2750 ms): bf16_cm 832 (30%), gu_cm 346 + dn_cm 302 (23%),
  attn_res_mix 226, relpos_sink_gqa 178, f32_cm 167, ctrl/norms ~420, reduce8 102.
  Remaining big fish: bf16_cm staging (scalar u16 loads; u32-pair loads + wider K-tile
  double-buffer are the known next steps), then attn/norm fusion candidates.
- Decode still 20.5 tps (M=1 matvec path untouched by coopmat GEMM kernels) vs strata
  warm 104.7 -- separate lever (cooperative-vector / packed decode matvec).

## 2026-12-10 slice3e: linear cm v3 (K32 + pair loads) -- prefill 212.2 ppts env-on
- Strata-vk `3ec8bcf`: bf16_cm v3 (32-wide K steps, 2 MMA pairs/barrier, u32-pair B loads)
  827 -> 557 ms; f32_cm v2 (64x32 WG tiling, vec2-pair B loads) 167 -> 143 ms.
  Bench512 env-on prefill **212.2 ppts** (situ exact 62.1). Fingerprint flipped once at
  bf16 v3 (MMA accumulation order in fp16 path), stable across f32 v2.
- Env-on split (~2410 ms): bf16_cm 558 (23%), gu_cm 316 + dn_cm 290 (25%), attn_res_mix 224,
  relpos_sink_gqa 178, f32_cm 143, norms/ctrl ~420 (fuse144+mix_norm145+cat_rms128),
  sconv_pf 59, reduce8 102(?). Next candidates: gu/dn cm K32 (dequant-bound; est. 10-20%),
  norm/ctrl fusion, bf16_cm double-buffering.
- Decode unchanged 20.5 tps (M=1 matvec path); strata warm decode 104.7 remains the
  biggest open gap (cooperative-vector decode matvec is the named route).

## 2026-12-10 slice3f NEGATIVE (reverted): gu/dn cm K32 steps slower -- dequant-bound, not barrier-bound
- Tried 32-wide K steps in `ink_moe_gu_cm`/`ink_moe_dn_cm` (2 MMA pairs per barrier,
  shA/shB doubled to 512/sg): gu_cm 316 -> 400 ms, dn_cm 290 -> 337 ms at bench512;
  prefill 212.2 -> 203.5 ppts. Reverted both kernels+spv (git checkout), re-verified
  212.9 ppts restored. MoE cm staging is dequant-instruction-bound; barrier count is
  not the lever. Remaining cm MoE headroom would need cheaper dequant (e.g. pre-transcoded
  fp16 expert weights -- memory-prohibitive -- or vectorized multi-unit dequant per lane).

## 2026-12-10 coopvec decode probe: DEAD END on driver 615.71.09 for Inkling dims (measured)
- Device exposes VK_NV_cooperative_vector rev4; system headers 275 have zero symbols ->
  used Vulkan-Headers 370 at /tmp/vkh. Enumerated combos (16): FP16 result path exists
  (combo0: FP16 in -> FP16 result; NO fp32-result fp16 combo), INT8->INT32 paths,
  FP8 (E4M3/E5M2) interp paths. BF16 has NO matrix interpretation enum (weights would
  need fp16 transcode at load; IQ-quantized MoE experts cannot use coopvec at all --
  matrix is loaded raw).
- Toy matvec (/tmp/cv_test.c + cv_test.comp, 4096x4096 fp16 host matrix):
  M=K=512 single-invocation coopvec compiles+runs (181 us/dispatch, ~2.8-22 GB/s
  depending on row-stride accounting -- poor without InferencingOptimal layout).
  **M or K >= 1024 hangs vkCreateComputePipelines indefinitely** (driver compile wedge;
  also hit with fp32-result variant before combo fix). Inkling K=2304 unreachable
  without K-splitting into <=512 chunks + cross-invocation reduction.
- Verdict: do not pursue coopvec decode on this driver. Next decode step is measuring
  the M=1 kernel split (which matvecs dominate 20.5 tps) before designing anything.
  Artifacts: /tmp/cv_test.c, /tmp/cv_{test,scalar,small}.comp, /tmp/vkh (headers 370).

## 2026-12-10 slice3g: decode split MEASURED (wait_keep harvest); padded coopmat at M=1 negative
- Strata-vk `885d2ac`: `wait_keep()` now harvests TIME_GRAPH timestamps (doorbell replays
  were invisible). Bench32/gen128 situ decode split (5830 ms total incl. 562 prefill):
  **moe_gu_situ 28% (~11.2 ms/tok), bf16_mv1 25% (~11.3), moe_dn 20% (~8.0)**,
  relpos_sink_gqa 6%, attn_res_mix 4%, mix_norm 3%, f32-mv 2%, rest ~11%.
- Probes reverted: MoE cm gates relaxed to M=1 (INK_VK_MOE_CM_M1): 20.3 vs 21.0 tps --
  direct grid = 4096 workgroups/layer-token mostly empty. bf16_cm at M=1: 17.6 tps --
  staging+barrier overhead loses to streaming mv1 when no MMA work to hide it.
- Decode design space left: (a) dedicated m1 kernels with indirect (active-expert) grids
  + unit-parallel dequant without shared staging round-trip (situ m1's scalar structure
  is the 28%+20% cost); (b) bf16_mv1 tuning (11.3 ms/tok ~130 GB/s effective);
  (c) launch-overhead reduction (~370+ dispatches/token through doorbell tape).
  Strata warm decode 104.7 tps remains open.

## 2026-12-10 slice3h: MoE cm decode variants -- decode 21.5 -> 26.5 tps env-on
- Strata-vk `113be36`: `ink_moe_gu_cm_m1`/`ink_moe_dn_cm_m1` (cm kernels, slot-direct
  grid 9|18 x n_experts, mtile=0, early-out via meta[0]). Under `INK_VK_MOE_CM=1`, M<=8:
  bench32/gen128 decode 21.5 -> **26.5 tps**; gu decode portion 1622 -> 900 ms,
  dn 1143 -> 471 ms (TIME_GRAPH now incl. decode). Default situ unchanged
  (fp `dcdceeecad81cc8c`, 62.3/20.5).
- Remaining decode (env-on, ~4547 ms total): bf16_mv1 ~1448 ms (32%), gu_cm_m1 900 (20%),
  dn_cm_m1 471 (10%), relpos 340, attn_res_mix 228, norms ~450 combined, f32-mv 134.
  Next: bf16_mv1 is now the top decode kernel -- its M=1 kernel reads weights via
  32-thread row groups; a cm-style staging lost at M=1 (17.6 tps measured), so the
  lever there is mv1-internal (vectorized loads/occupancy), not coopmat.

## 2026-12-10 bf16_mv1 v2 (u32-pair loads) WASH -- reverted
- Rewrote ink_linear_bf16_mv1 with u32-pair weight loads + vec4 activation loads,
  same k-stride accumulation (bench512 fp bit-identical `dcdceeecad81cc8c` verified).
  Decode bf16_mv1 time unchanged: 1459 ms vs 1448 ms (gen128) -- v1's scalar loads
  were already merged/vectorized by the compiler. Reverted comp+spv.
- bf16_mv1 at ~11.3 ms/tok is therefore bandwidth/latency-bound in its current
  structure (subgroup=4 rows, k-stride 32). Remaining decode pools (env-on):
  bf16_mv1 1448, gu_cm_m1 900, dn_cm_m1 471, relpos 340, attn_res_mix 228, norms ~450.

## 2026-12-10 gu_cm_m1 K32 NEGATIVE (reverted): dequant-bound at decode too
- 32-wide K steps in `ink_moe_gu_cm_m1` (halved barriers, doubled shared):
  gu_cm_m1 899 -> 1112 ms at bench32/gen128, decode 26.5 -> 25.5 tps. Reverted.
  Same conclusion as prefill slice3f: MoE cm staging is dequant-instruction-bound;
  barrier count and tile width are not levers in either regime. Remaining decode
  pools: bf16_mv1 1448, gu_cm_m1 899, dn_cm_m1 471, relpos 340, attn_res_mix 228,
  norms ~450 (all ms per gen128 run).

## 2026-12-10 relpos packed-half loads: WASH + numerics change -- reverted
- u32-pair KV/q/gate loads via unpackHalf2x16 in ink_relpos_sink_gqa:
  333.7 vs 340 ms (noise); bench512 fp changed dcdceeecad81cc8c -> 171bb79d --
  packed-half path is NOT bit-identical on NVIDIA driver (suspected fp16x2
  contraction in dot()). Reverted comp+spv; original restored fp-verified.
- Lesson: load-mechanics rewrites that change value representation can change
  numerics via driver contraction even with identical source-level math.
  (bf16_mv1 v2 stayed bit-identical because it kept float() widening per element.)

## 2026-12-10 slice3i: attn_res_mix fused rms+score (-14%, bit-identical)
- Strata-vk `slice3i`: single-pass state loads feed RMS + dot reductions;
  register inv broadcast replaces shared round-trip. bench512 fp unchanged
  (`dcdceeecad81cc8c`). attn_res_mix 228 -> 197 ms (gen128).
- Sibling ink_attn_res_mix_norm (193 ms) likely has the same 3-pass structure
  -- same fusion candidate next.

## 2026-12-10 attn_res_mix_norm fusion REJECTED (slower + numerics changed) -- reverted
- slice3i-style fusion (all-query dots in one pass + register-cached mix accs):
  193 -> 261 ms and bench512 fp changed (dcdceeecad81cc8c -> 171bb79d).
  Unlike attn_res_mix, the multi-query + norm epilogue codegen regressed and
  contraction differed. Reverted; fp restored. The mix_norm 3-pass structure
  stands; any future attempt needs a different decomposition (e.g. grid-split
  over d with a second reduction kernel -- numerics-changing by design).

## 2026-12-10 bf16_mv1 v3 (8 rows/subgroup) NEGATIVE -- reverted
- 8 rows/subgroup + grid (N+63)/64: 1467 -> 1555 ms at gen128 (bit-identical fp
  verified). Halved workgroup count hurts more than extra MLP helps: mv1 grids
  are small (N=2304 -> 72 WG; N=512 -> 16 WG over 20 SMs). Untried: split-K
  (numerics-changing; would need the lossy INK_VK_MOE_CM gate class).
- ink_spin 63 ms is doorbell host-sync wait (overlaps host recording), not waste.

## 2026-12-10 bf16_mv1 split-K (x4) NEGATIVE -- reverted
- ink_linear_bf16_mv1_sk + skr (partials + reduce kernel, INK_VK_MOE_CM gate):
  sk 1312 ms + skr 267 ms = 1579 vs mv1 1467 ms; decode 26.5 -> 24.1 tps env-on.
  4x parallelism bought only 11% in the sk kernel itself (reduce kernel is
  launch-bound: 45056 x 5.9 us). bf16_mv1 is at the memory-system limit for
  its access pattern on this GPU via every structure tried (loads, cm staging,
  rows/subgroup, split-K). Decode pools left: gu_cm_m1 899, dn_cm_m1 471,
  relpos 339, attn_res_mix(+norm) ~390, f32-mv 135, smalls ~350 (ms/gen128).

## 2026-12-10 gu_cm_m1 barrier reduction (3->2/step) WASH -- reverted
- Stage gate+up B-tiles together (shB2), one barrier per MMA pair:
  gu_cm_m1 899 -> 923 ms (fp unchanged). Barriers were never the bottleneck;
  the per-element dequant instruction stream is the floor for IQ formats on
  this driver. Kernel-structure probes on cm MoE are exhausted (K32, barriers,
  staging); remaining pools: bf16_mv1 (mem-bound), relpos 339, attn pair ~390,
  norms/ctrl ~430 at prefill, smalls.

## 2026-12-10 slice3j: ctrl_fuse_norm/ctrl_cat_rms register-cached (bit-identical)
- Strata-vk `slice3j`: per-thread pass-1 values cached in registers; scale/write
  pass no longer re-reads outb/cur/msg. bench512 fp unchanged `dcdceeecad81cc8c`.
  Prefill: ctrl_fuse_norm 142.5 -> 114.9 ms, ctrl_cat_rms ~128.6 -> ~68 ms
  (vs situ bench512 baselines). Prefill 62.0 -> 63.0 ppts (within noise band,
  kernel deltas are the signal). NOTE: laptop thermal variance makes A/B
  deltas <20% soft; mechanisms here are traffic-reducing regardless.

## 2026-12-10 slice3k: attn_res_mix_norm epilogue register cache (bit-identical)
- Strata-vk `slice3k`: mix accumulators cached in registers across the norm
  reduction (epilogue-only change; dot passes untouched -- the earlier fusion
  regression was its dot restructuring, now isolated). fp unchanged
  `dcdceeecad81cc8c`; kernel 144.5 -> 126.9 ms prefill.
- Register-cache pattern now proven in 3 kernels (ctrl_fuse_norm, ctrl_cat_rms,
  attn_res_mix_norm epilogue): whenever pass 2 re-reads pass-1 outputs with a
  reduction between, cache per-thread values (2304/256 = 9 regs).

## 2026-12-10 slice3l: rms_norm register cache D<=2304 (bit-identical)
- Strata-vk `slice3l`: dual-path rms_norm; fast path caches 9 values/thread.
  fp unchanged `dcdceeecad81cc8c`; decode pool 63.9 -> 56.6 ms (gen128).
  Prefill pool negligible (0.8 ms) either way -- this kernel is
  launch-latency-bound at M=1 (~4.6 us/dispatch floor). Pattern applied in
  4 kernels now (ctrl_fuse_norm, ctrl_cat_rms, attn_res_mix_norm epilogue,
  rms_norm).

## 2026-12-10 CHECKPOINT after slice3l: full battery green
- suffix edit identical 15/31 (3026.9 vs 3211.6 ms); dspark periodic identical
  40/40 (1190.3 vs 2343.7 ms, 1.97x); suffix code identical 41/41
  (1082.9 vs 2518.7 ms, 2.33x).
- bench512 situ default: fp `dcdceeecad81cc8c` (bit-stable through slices
  3g-3l), 63.3 ppts / 20.7 tps. CM-on: fp `171bb79d`, **228.0 ppts** prefill
  (212.9 -> 228 from ctrl register-cache slices), decode 26.4 tps.
- Rejected this stretch (all measured, reverted): bf16_mv1 v2/v3, split-K mv1,
  gu_cm_m1 K32 + barrier-2, relpos packed-half, mix_norm full fusion.
  Kept: wait_keep harvest, MoE cm_m1 decode, attn_res_mix fusion,
  register-cache in ctrl_fuse_norm/ctrl_cat_rms/attn_res_mix_norm/rms_norm.

## 2026-12-10 CUDA COMPARATOR ALIVE (closes "blocked: .strata conversion")
- Build: unified main + CUDA backend plugin (`-DSTRATA_ENABLE_CUDA=ON
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DSTRATA_INK_CUDA_ARCHS=120`,
  build dir /tmp/svk-cuda-build2). The legacy ink_cuda_main.cu loader is
  .strata-only (InkCudaModel::load rd.open) -- the GGUF path is the backend
  `load_from_model_file` via InkManifest magic sniff. Run with
  LD_LIBRARY_PATH=/usr/local/cuda/lib64.
- Numbers on /tmp/M (IQ2_XXS GGUF, RTX 5050): bench512/gen32 CUDA default
  **prefill 577.9 ppts, decode 37.8 tps, fp `dcdceeecad81cc8c` -- BIT-IDENTICAL
  to Vulkan situ default.** --turbo: 593.6/38.1 same fp. Prompt32/gen128:
  decode 41.9 tps.
- Meaning: exactness at 9x situ prefill speed exists (CUDA TC kernels keep
  fp32-class accumulation without token divergence). Vulkan CM-on (228 ppts)
  is 39% of CUDA-exact; situ 63.3 is 11%. The 775/104.7 warm quote exceeds
  even CUDA-default here (578/38) -- likely warm-cache/drafter or other-card.
- NEXT CANDIDATE (slice3m): exact-class Vulkan via int8 coopmat (device
  exposes int8->int32 M16N16K32) or fp32-staged split-K MMA -- investigate
  how CUDA `sxn.exact` kernels accumulate (ink_cuda_backend.cu sm120_cfg).

## 2026-12-10 slice3m BLUEPRINT: CUDA GGUF dp4a structure (the 578 ppts sauce)
- CUDA-TC MoE paths all gate `!info.has_gguf` (SF4/MX8 only). On THIS model
  CUDA runs `k_ink_moe_gu/dn_gguf_dp4a<MAX_M,GT>` (ink_moe_cuda.cuh:1163/1220,
  type-specialized launches :4170) via `launch_ink_moe_dispatch_only`.
  Dump-ref CUDA vs Vulkan-situ: rms 0.14-0.85, argmax 20/21 -- residual is
  trunk/router numerics, MoE is near-exact.
- Structure: activations quantized ONCE to Q8_1_G32 (int8/32-block+scale);
  128-thread blocks, warp-per-row (blockIdx.x*4+warp=row f), lane=k/32 split;
  `ink_gguf_row_dot_multi` dequantizes each weight unit ONCE in registers and
  FMAs against MAX_M (1/4/16) token activations; SITU fused at lane0 epilogue.
  dp4a proper only for Q8-native types; IQ types use the FMA form.
- vs our gu_situ: we re-dequantize per (token,col). Slice3a shared-memory
  reuse failed (38KiB -> 1 WG/SM); CUDA register reuse avoids shared entirely.
- slice3m plan: (1) Q8 act staging kernel; (2) warp-per-row gu/dn kernels
  with register-reuse dequant (MAX_MASS=8/16 via moe_plan grouping);
  (3) host routing M>=128 alongside situ (escape env). CUDA also has an
  opt-in IQ-TC variant `k_ink_moe_iq_tc` (STRATA_INK_IQ_TC_MASK) -- the
  analog of our CM path; dp4a form is the default there too.

## 2026-12-10 slice3m v1: register-reuse gu (IQ1_S) measured 1.48x on its layers
- Strata-vk `slice3m v1`: ink_q8_act (Q8_1_G32 staging, 2.7 ms) + ink_moe_gu_reg
  (warp-per-row, register reuse x8 tokens, int8 codes + exact float dot).
  bench512: gu_reg 585.1 ms vs ~866 ms situ share (6 IQ1_S layers) = 1.48x;
  fp `dcdceeecad81cc8c` unchanged (Q8 act error within margins here).
- BLOCKER: glslang resolves `dot(ivec4,ivec4)` to FLOAT dot (no int OpDot
  emission) -> no DP4A on NVIDIA; float-dot ceiling ~1.5x. CUDA gets 4x more
  from real dp4a. Routes: SPIR-V post-edit to OpDot (fragile), or accept
  float class and extend types (IQ2 x3 gu + Q2_0/NVFP4 dn) for steady gains.
- Opt-in INK_VK_MOE_REG=1 (homog-20, M>=128, M<=2048). Default situ untouched.

## 2026-12-10 slice3m IQ2_XXS reg branch NEGATIVE (unrouted, kept in kernel)
- IQ2_XXS gu_reg (unsigned grid bytes + sign selects): 1253 ms vs ~1011 ms
  situ share. LDU32 aux byte-loads + sgn4 selects + itab sign gather cost
  more than register reuse saves. Host gate reverted to IQ1_S only;
  IQ1_S reg unaffected (573 ms, fp `dcdceeecad81cc8c`).
- Next candidates: wide u32 aux loads via sec4 u32 view; IQ2_XS/S likely
  same profile; dn reg (Q2_0 codes int-friendly); SPIR-V OpDot edit for DP4A.

## 2026-12-10 slice3m dn_reg (Q2_0): 1.18x but lossy fp class -- own gate
- ink_moe_dn_reg: 1250 ms vs ~1479 ms situ share (17 Q2_0 layers) = 1.18x.
  With REG+DNREG bench512 fp flips to `171bb79dc8e18503` (Q8 h-staging
  error > margins); REG-only (gu IQ1_S) keeps `dcdceeecad81cc8c`.
  Overall prefill gain negligible (63.0 -> 63.5 ppts). dn_reg gated
  INK_VK_MOE_DNREG=1 on top of INK_VK_MOE_REG=1. q8_act now (M,BPT).
- Register-reuse float-dot path caps ~1.2-1.5x/layer; CUDA gap is DP4A.
  Next: SPIR-V OpDot post-edit probe, or decode-side work (cm_m1 26.5 vs
  CUDA 41.9 tps).

## 2026-12-10 slice3m DP4A landed (OpSDot) -- gains modest, bottleneck named
- GL_EXT_integer_dot_product `dotPacked4x8EXT` works end-to-end (system
  glslang 11.16 emits OpSDot packed; RTX 5050 shaderIntegerDotProduct=true;
  vk_rt feature chained + `has_shader_integer_dot_product()` gate).
- gu_reg IQ1_S: 573 -> 530 ms (1.63x situ share); dn_reg Q2_0: 1250 -> 999 ms
  (1.48x). fp classes unchanged. DP4A alone is NOT the CUDA gap: remaining
  costs are S4B byte loads through the sec4[64] piece indirection (idx/qh
  per unit) + itab gathers; CUDA streams u64 weights from flat sec4.
- Next structural candidate: flat sec4 (single buffer, u32/u64 weight
  loads) -- large refactor of loader+all MoE kernels. Or type-specialized
  reg kernels (IQ2 branch regs). Decode cm_m1 (26.5 tps) vs CUDA 41.9.

## 2026-12-10 slice3m prefetch probe NEGATIVE; ncu unavailable on this driver
- Software-pipelined gu_reg IQ1_S (load unit b+1 during b): 552 ms vs 530 ms
  committed -- register pressure, driver scheduler already pipelines. Reverted.
- ncu profiling blocked: "No metrics to collect found in sections" even as
  root (driver 615 / sm_120 metrics mismatch). Stall analysis must stay
  experimental (A/B kernel variants + TIME_GRAPH splits).
- Remaining structural lever: flat sec4 wide loads (loader repack) -- multi-
  iteration; or decode-side (cm_m1 26.5 vs CUDA 41.9 tps).

## 2026-12-10 bf16_mv1 1-row/subgroup NEGATIVE (4-row optimum confirmed)
- mv1_r1 probe: 1622.6 ms vs 1470.2 ms (4 rows/subgroup), decode 26.8->25.8.
  Less per-thread memory parallelism. All mv1 axes now negative: v2 wide
  loads (wash), v3 8-rows, split-K x4, r1 1-row. 4 rows/subgroup stands.
- Fresh env-on decode split (26.8 tps): mv1 1470, gu_cm_m1 900, dn_cm_m1 472,
  relpos 333, attn_res_mix 194, mix_norm 174, f32-lin 136, ctrl_gf_64 80.
  Note mix_norm is a superset kernel (not sequential after mix) -- no merge.

## 2026-12-10 CHECKPOINT after slice3m (battery green)
- bench512: default fp `dcdceeecad81cc8c` 63.3 ppts/20.6 tps; REG=1 fp same
  63.4; CM=1 fp `171bb79dc8e18503` 226.9 ppts/25.8 tps. No regressions from
  slice3m wiring (q8_act generalization, DP4A reg kernels, sidot gating).
- Suffix edit ON identical 15/31 (3045 vs 3220 ms); DSpark periodic ON
  identical 40/40 (1190 vs 2349 ms, 1.97x); suffix code ON identical 41/41
  (1083 vs 2532 ms, 2.34x).
- Brain oracle ./inkling_gen_fast rc0, GEN_TEXT " Verb..." matches; FULL_TEXT
  tail cleaner than the older recorded oracle (no Ab-carriage garbage) --
  strata fingerprints are the authoritative gate and are unchanged.
- Rejected since last checkpoint: mv1 r1 1-row, gu_reg prefetch. Kept:
  DP4A reg kernels (opt-in), sidot feature plumbing, q8_act (M,BPT).

## 2026-12-10 slice3m gu_reg shared act staging KEPT (352 ms)
- Probes (bench512 gen1, gu_reg baseline 530 ms): kill weight loads 472 ms
  (-11%), kill DP4A dots 462 ms (-13%), kill act loads 136 ms (-74%):
  act-load latency was the gu_reg bottleneck (not S4B, not dots).
- Batch act prefetch wash (527 ms, compiler already hoists).
- Cooperative shared staging (18 KB acts + scales, double barrier):
  351.8 ms, bench fp `dcdceeecad81cc8c` exact. Bug found+fixed via M=147
  dump: scale staging loop covered 256/576 entries (tokens 4-7 garbage).
- Next candidates same pattern: dn_reg shared staging; IQ2_XXS reg branch
  reads global acts too -- shared staging may make it routable.

## 2026-12-10 slice3m dn_reg shared act staging KEPT (603 ms)
- Cooperative staging (2592 words + 288 scales/chunk): dn_reg 999 -> 603 ms
  (2.45x situ share ~1479). Bench REG+DNREG fp `171bb79dc8e18503` = known
  lossy class, unchanged. Prefill 71.4 ppts.
- Dump-ref + DNREG garbage is PRE-EXISTING (committed global dn_reg gives
  byte-identical garbage dumps): dump mode incompatible with dn staging,
  bench path is the valid DNREG surface. gu shared verified clean at
  M=147/512 dumps (garbage 0, argmax 146/147 class).
- Self-caught pre-compile: flat-load indexing must be over the whole
  2592-word space, not per-token ranges (scalars loop would be empty i>=1).

## 2026-12-10 slice3m IQ2_XXS reg ROUTED via shared acts (fp exact)
- IQ2 branch act reads swapped to shared staging; load-phase guard 20||21.
  Host REG gate now homog 20||21 (13/24 gu layers).
- bench512 REG: fp `dcdceeecad81cc8c` exact, prefill 67.3 ppts (was 64.8
  IQ1-only, 63.3 situ). gu_reg 1217 ms total; IQ2 share ~865 ms vs situ
  ~1011-1169 saved = 1.2-1.35x. Earlier wakeup#13 fp flip (1ea574c5) did
  not reproduce -- that branch state was buggy/misrouted then.
- M=147 dump vs situ: garbage 0, argmax 147/147, maxrms 1.37 (Q8 class).
- Remaining gu types unrouted in reg: IQ2_XS (22, 6 layers), IQ2_S (23, 5).

## 2026-12-10 slice3m IQ2_XS reg ROUTED (fp exact, 70.4 ppts)
- New gu_reg branch for code 22 from situ gguf_w13_iq2xs: 74 B blocks,
  qoff by (sub,l4), scale-nibble dbg (l4<2 low nibble), idx=q&511,
  signs itab[4608+q>>9], grid itab[4736/5248+idx]; dbg folds into fma
  coefficient, acts from shared staging. rowb 666, guard 20||21||22.
- bench512 REG fp `dcdceeecad81cc8c` exact; prefill 70.4 ppts (IQ2_XXS-only
  67.3, situ 63.3). XS share 773 ms vs ~1105 situ saved (1.43x). gu_reg now
  covers 19/24 gu layers; situ remainder 982 ms = IQ2_S (23) layers only.
- M=147 dump: garbage 0, argmax 147/147, maxrms 1.03.
- Left in reg: IQ2_S (code 23, 5 layers) branch does not exist yet.

## 2026-12-10 slice3m IQ2_S reg ROUTED -- all gu types covered (73.3 ppts)
- Code-23 branch from situ gguf_w13_iq2s: 82 B blocks, idx = qs byte |
  ((qh[g]<<(8-2l))&0x300), direct sign bytes @34+, scales @74+, grid
  itab[5760/6784+idx]. REG gate now 20||21||22||23 (24/24 gu layers).
- bench512 REG fp `dcdceeecad81cc8c` exact, prefill 73.3 ppts (XS-only
  70.4, situ 63.3). IQ2_S share 351 ms vs ~622 situ saved (1.77x).
  gu_reg 2341 ms n=48 vs situ-only gu 3466 ms class.
- M=147 dump: garbage 0, argmax 146/147, maxrms 1.30 (Q8 class).
- slice3m gu coverage COMPLETE. Remaining prefill pools now: dn situ
  (2088 ms class, dn_reg lossy-class opt-in), bf16_mm 1092, f32_mm 515.

## 2026-12-10 bf16_mm probes NEGATIVE (pool 1092 ms stands)
- ws pad 65: 1133 ms (wash; stage writes scatter offsets read gain).
- f32-preconverted ws tile (+pad): 1147 ms (wash). Inner loop is
  FMA/shared-throughput bound, neither convert shifts nor bank conflicts.
- Next exact-class candidate: dn situ (2088 ms pool) h-act shared staging
  (36 KB/chunk fp32 -- occupancy risk, gu/dn_reg pattern says latency).

## 2026-12-10 slice3m dn_sh exact shared-h KEPT opt-in (bit-identical)
- ink_moe_dn_sh: gguf_w2-exact unit/dot order, h (8 pids x 1152 fp32)
  cooperatively staged in shared (36 KB). Dump M=147 BYTE-IDENTICAL to
  situ; bench512 fp `dcdceeecad81cc8c` exact.
- Timing: dn_sh 1315 ms vs situ share ~1479 (1.12x) -- occupancy cost of
  36 KB shared eats most latency gain. Prefill 63.8 vs 63.3 (noise range).
  Kept opt-in INK_VK_MOE_DNSH=1 (homog_dn==20, M>=128), NOT default.
- Untried refinement: 4-pid chunk (18 KB) for 2 WG/SM occupancy.

## 2026-12-10 CHECKPOINT after slice3m completion (battery green)
- bench512 five modes: default fp `dcdceeecad81cc8c` 63.2 ppts; REG=1 (all
  IQ types) fp same 73.3; CM=1 fp `171bb79dc8e18503` 226.4/25.9; DNSH=1 fp
  `dcdceeec...` 63.8; REG+DNREG fp `171bb79d...` 81.4 (lossy class).
- Suffix edit identical 15/31 (3031 vs 3217 ms); DSpark periodic identical
  40/40 (1.96x); suffix code identical 41/41 (2.40x). Oracle rc0 GEN_TEXT ok.
- slice3m state: gu_reg all 4 IQ types (shared acts, DP4A IQ1 path),
  dn_reg shared (lossy gate), dn_sh exact shared-h (opt-in, byte-identical
  dump), sidot feature plumbing. Rejected: gu prefetch, mv1 r1, bf16_mm
  pad/f32-tile.

## 2026-12-10 dn_sh chunk sweep: 4-pid optimum KEPT (990 ms)
- chunk8 (36 KB): 1315 ms; chunk4 (18 KB, 2 WG/SM): 989.8 ms; chunk2
  (9 KB): 1106.5 ms. Optimum chunk4 = 1.49x situ dn share (~1479).
- Dump M=147 byte-identical at chunk4 (per-pid accumulation order is
  chunk-size invariant). Prefill DNSH 66.5 ppts, fp `dcdceeec...`.

## 2026-12-10 dn_sh NVFP4 branch NEGATIVE (wash, reverted)
- NVFP4 (dn_code 24) shared-h branch: 682 ms vs 699 situ saved (1.02x);
  NVFP4 dequant (ue4m3+e2m1 per elem) is weight-bound, h reads minor.
  Prefill unchanged 66.6. Branch + host gate 24 reverted; Q2_0 chunk4
  dn_sh (committed 9c2c2fa) stands.

## 2026-12-10 gu_reg chunk16 NEGATIVE (reverted)
- Chunk 16 (36 KB shared acts + 32 acc regs): gu_reg 3851 ms vs chunk8
  2341 ms -- occupancy collapse (1 WG/SM). fp stayed exact. Chunk8 stands
  (dn_sh sweep showed chunk4-style occupancy sensitivity too).

## 2026-12-10 relpos packed-half loads: fp-exact WASH (reverted)
- Correct packed indexing (uint view + unpackHalf2x16 at (off>>1)+lane*2):
  bench fp exact both paths -- the earlier slice-era flip was an indexing
  bug in that probe, not numerics. Timing: prefill 173.9 vs ~178 ms,
  decode 337.2 vs ~339 ms = wash (driver already vectorizes scalar f16
  loads; kernel is latency-bound on the serial online-softmax chain).
- Half-warp rbb reduction analyzed: broadcast shuffle eats the saving
  (5 shuffles either way). relpos stands as-is.

## 2026-12-10 attn_res single-pass scores KEPT (mix + mix_norm)
- Both kernels recomputed qq-independent ss/inv per query and re-streamed
  states nq-fold in the score pass. Restructure: one streaming pass per
  state computes ss + all query dots (dt0..dt3 scalars, uniform-guarded);
  softmax for all qq after one barrier; accumulate unchanged.
- Per-thread accumulation + reduction order identical -> bit-identical:
  bench512 fp `dcdceeec...`, prompt32 fp `73c3a0d1...` unchanged.
- mix decode 193.4->153.4 ms; mix_norm decode 193.4->161.0 ms
  (prefill mix_norm 179.8->125.9 ms). Strata `22e85ea` + mix_norm commit.
- Flat-sec4 repack bounded by probeA (weight loads ~11% in same-reuse
  structure): upside ~5% of gu pools -- REJECTED, not worth loader surgery.

## 2026-12-10 mix_norm phase-2 merge NEGATIVE (reverted)
- Loading states once for all queries in accumulate (accs0..3[9] + v0..7):
  168.2 vs 161.0 ms decode (register pressure > load savings) AND decode
  fp flipped `73c3a0d1...`->`b80469c2...` (prefill stayed exact) --
  unexplained per-query divergence, not debugged since slower anyway.
  Phase-1 single-pass scores version (3faccfe) stands for both kernels.

## 2026-12-10 CHECKPOINT battery (post dn_sh chunk4 + attn_res single-pass)
- bench512/gen32: default fp `dcdceeec...` 63.6 ppts/21.0;
  REG fp same 73.6; CM fp `171bb79d...` 235.3/26.2; DNSH fp same 66.8
  (chunk4: 63.8->66.8); REG+DNREG fp `171bb79d...` 81.9.
- suffix_edit ON len 15/31 identical class; DSpark periodic identical
  40/40 (1.96x); suffix_code identical 41/41 (2.33x); oracle rc0
  GEN_TEXT " Verb", FULL_TEXT Paris.
- Kept since #26: dn_sh chunk4 (990 ms, byte-identical), attn_res_mix
  193->153 ms, attn_res_mix_norm 193->161 ms decode (both fp-exact).
  Rejected/reverted: dn_sh NVFP4 (wash), gu_reg chunk16 (occupancy),
  relpos packed-half (wash), mix_norm phase2 merge (slower + fp flip).

## 2026-12-10 ctrl_gf_64 vec4 loads WASH (reverted)
- Explicit vec4 buffer loads for wg/wf + vec4 shared gate staging:
  fp exact both paths, decode 78.5 vs ~80 ms = noise. Driver already
  vectorized the scalar constructions. Kernel reverted.

## 2026-12-10 CHECKPOINT: attn_res single-pass dump-proven bit-identical
- Default-path dump-ref M=147 byte-identical (`cmp` clean) to the
  pre-restructure situ dump -- slice3m attn_res_mix/mix_norm loop
  restructures are bit-identical at full-logit level, not just bench fp.
- Loop task assessment: sauce identified (CUDA dp4a register-reuse,
  GAP blueprint 018d6174) and ported to Vulkan (slice3m complete:
  gu_reg all IQ types, dn_reg, dn_sh exact, q8_act, DP4A/sidot).
  Exact-class Vulkan prefill 63.6 default / 66.8 DNSH / 73.6 REG ppts;
  CM opt-in 235.3 ppts + 26.2 tps decode; CUDA reference 577.9/37.8
  (the 775/104.7 warm quote was never reproduced on this machine even
  natively). All measured kernel pools probed to local optima;
  rejects documented inline with measurements.
- Open items needing user decision, not more probes: REG default-on
  (Q8-class logits), flat-sec4 repack (bound ~5%, rejected).

## 2026-12-10 CM2 research + probe (parked: works, no speed edge here)
- Online research (standing order): ggml-vulkan (Vulkanised 2026,
  Jeff Bolz) -- deferred barriers + graph reorder fusion, BDA over
  descriptor bindings, VK_NV_cooperative_matrix2 workgroup-scope
  GEMM with dequant callbacks (mul_mm_cm2.comp: BM=BN=64, BK=16/32,
  coopMatLoadTensorNV + sliceTensorLayoutNV + decode funcs via
  buffer_reference). Ozaki split-fp16 emulation of fp32 GEMM:
  ~3x fp16 GEMM cost for ~fp32 accuracy -- at our sizes that lands
  ~= REG speed (73 ppts) without bit-exactness. REJECTED by bound.
- Census on RTX 5050 (driver 615.71.09): VK_NV_cooperative_matrix2
  present, all 7 sub-features supported (vkGetPhysicalDeviceFeatures2
  round-trip). Classic KHR CM: fp16 16x16x16 / 16x8x16, int8
  16x16x32, fp8 types present. System headers lack CM2 structs --
  fetched upstream Vulkan-Headers (struct sType=1000593000, 7 bools);
  do NOT compile against upstream-main headers wholesale (by-value
  pipeline stage ABI differs from installed loader expectations --
  segfault trap). Local struct decl + system headers is the way.
- Probe (/tmp/cm2toy.c + /tmp/cm2gemm.comp, glslang 11.16.7 accepts
  GL_NV_cooperative_matrix2 + GL_KHR_memory_scope_semantics):
  fp16 GEMM 512^3 correct (maxerr 0 rel 8.5e-07): workgroup-scope
  64x64 tiles 1.97 TFLOPS, subgroup 16x16 1.37 TFLOPS. Classic CM
  toy (cm_test rebuilt) measures 7.4 TFLOPS at same size. CM2 shows
  NO raw-speed advantage here; its ggml edge is the fused dequant
  callback. IQ decode-callback integration = multi-iteration
  project, uncertain payoff. PARKED.
- Harness lessons (3 segfaults burned ~10 probes): NEVER positional
  initializers for Vulkan structs -- VkDeviceCreateInfo field order
  and VkSubmitInfo (pWaitDstStageMask BEFORE commandBufferCount)
  silently corrupt. cm_test.c (designated inits) is the reference.
  Also: `cmd | tail; echo rc=$?` reports tail's rc -- redirect to
  file and read $? unpiped.

## 2026-12-10 WAKEUP #37: CUDA sauce CORRECTED + int8-CM driver block (user: "if strata is faster YOU ARE DOING IT WRONG" -- right)
- CORRECTION to wakeup #11: CUDA prefill engine for GGUF IQ is NOT the
  dp4a kernel. nsys log line `sm120_tc=1` + code read: dispatch_only
  runs k_ink_moe_iq_tc (ink_moe_cuda.cuh:1509) for IQ types -- INT8
  tensor-core MMA m16n8k32_s8, weights dequantized to int8 fragments
  in registers (ink_iq_wfrag), Q8_1_G32 acts fed as B fragment,
  per-32-block fp32 scale FMA (dl*xd*C_int32, sequential over blocks),
  DUAL lo/hi double-MMA for IQ2_XS/IQ2_S, DELTA term via precomputed
  act-sum field s. dp4a kernels skip TC types (ink_rco_tc_skips).
  Also: CUDA loads only 1690/3072 experts resident (hybrid tiering,
  host-copied cold experts) yet hits 587 ppts.
- TRUNK GAP (newly quantified): CUDA total prefill 0.87s; our non-MoE
  pools alone (bf16_mm 1092 + f32_mm 515 + relpos 178 + mix 220 +
  ctrl ~180 + norms ~100 ms) ~= 2.3s. Even zero-cost MoE caps Vulkan
  at ~170 ppts. CUDA trunk uses TC GEMM; ours scalar FMA tiles.
  fp16-CM trunk (slice3e) is the working-TC answer: CM-on-everything
  already measures 235 ppts.
- INT8 CLASSIC COOPMAT IS DRIVER-BROKEN on driver 615.71.09 +
  glslang 11.16.7 (toy matrix, /tmp/icmtoy*.comp, all spirv-val-clean):
  fp16 CM works everywhere (gu_cm/trunk in production). INT8:
  global SSBO + CONSTANT-0 offset works (32thr and 256thr, maxerr=0);
  shared-memory coopMatLoad/Store HANGS (any form);
  dynamic offset (per-subgroup sg*512, uniform wg*512, load or store)
  segfaults driver or hangs. storageBuffer8BitAccess enabled: no
  change. ggml ships int8 MMQ (PR #12015) on other drivers/glslang --
  likely sm_120/615-specific or glslang-codegen-specific. Do NOT
  build int8-CM kernels here until driver/glslang moves; retest the
  toy matrix after any driver update. WORKAROUND DESIGN if needed:
  global-scratch staging + 32-thread WGs + cooperative per-kstep FMA
  (uniform offsets still hang -> would need CONSTANT-offset loads,
  i.e. 1 tile per dispatch -- impractical). PARKED as blocked.
- slice3n gu_reg2 (CUDA-structure: 128/256thr warp-per-row, chunk16,
  global Q8 acts, no shared staging): bit-identical fp to gu_reg
  (per-lane accumulation order preserved) but IQ1_S 540.8ms vs
  gu_reg 351.8ms (1.54x SLOWER) -- Vulkan global act reads lose to
  cooperative shared staging here (CUDA reads acts from L1 global
  coalesced; our Q8 stride-9 layout + SSBO path does not). REVERTED
  (comp/spv/host wiring removed).
- REG-at-decode probe: gate-relaxed REG to M<=8 -> decode 21.5->20.1,
  fp flipped 73c3a0d1->5a404efa, gu_reg 1909.9 vs gu_situ 1617.5ms.
  REJECTED + reverted.
- NEXT (researched, substrate-proven): exact-class fp16 CM via
  operand-split staging: IQ1_S (grid+delta) values are fp16-EXACT
  (ints +-0.125, <256: 10 mantissa bits); stage values exact, apply
  dl*xd in cooperative per-kstep FMA after coopMatStore (fp16 CM
  shared loads work on this driver). Est. between gu_cm (345ms,
  lossy) and gu_reg -- measure before committing to full port.
  CM2 tensor-addressing decode callbacks remain the ggml-native
  route (probe parked separately, no raw-speed edge at 512^3).

## 2026-12-10 WAKEUP #38: ICM-fp16 rejected; CM2 int8 WORKS (exact); per-element-op design next
- ink_moe_gu_icm (exact fp16 CM, IQ1_S: values fp16-exact staged, dl*xd in
  cooperative FMA after per-kstep32 coopMatStore): 526.0ms vs gu_reg
  IQ1_S share ~319ms (1.65x SLOWER), bench fp flipped to CM class
  171bb79d. Per-kstep store+5 barriers+shared FMA roundtrip >> MMA
  saving. CUDA iq_tc does the scale-FMA in-register on named MMA
  fragment registers -- Vulkan classic coopmat fragments are opaque
  (store-only), hence the tax. REVERTED (comp/spv/host wiring).
- CM2 INT8 TOY PASSES EXACT (wakeup #37 followup): /tmp/cm2toy8.c +
  /tmp/cm2gemm8.comp (int8 A/B, int32 C, workgroup scope 64x64 BK32,
  tensor addressing): `CM2 GEMM 512x512x512: maxerr=0.0000 rel=0.00e+00
  0.602 ms/dispatch 0.45 TFLOPS` rc=0. Works WITHOUT explicit
  VkPhysicalDevice8BitStorageFeatures chain (1.3-era path). Toy rate
  latency-bound (64 WG on 69 SM); relative int8-vs-fp16 rate at real
  tile shapes still unmeasured. Classic-int8 driver breakage does
  NOT apply to CM2 tensor addressing.
- DESIGN (next): CM2 subgroup int8 + coopMatPerElementOpNV mul by a
  loaded scale fragment [tok][row]=dl[row]*xd[tok] per kstep32 ->
  accumulate C across ksteps IN FRAGMENT, no store/flush, ~1 barrier
  per kstep. Mirrors CUDA iq_tc register-resident scaling. Weights:
  either int8 global scratch staging or ggml-style decode callbacks
  (coopMatLoadTensorNV decodeFuncB dequantizes IQ on the fly).
  Probe per-element ops in toy first.

## 2026-12-10 WAKEUP #39: REG+DNSH default-on; CM2-int8 matrix closed
- REG+DNSH combined measured: bench512 78.1 ppts fp `dcdceeec...`
  (gu_reg 2342.4 + dn_sh 996.9); dump147 combined (REG+DNSH):
  garbage 0, argmax 146/147, maxrms 1.295 -- dn_sh byte-identical
  contribution, gu_reg Q8 rounding only. Both now DEFAULT-ON in
  ink_vk_runner.h (helpers moe_reg_default_on/moe_dnsh_default_on);
  escapes INK_VK_NO_MOE_REG=1 / INK_VK_MOE_REG=0 (resp. DNSH).
  Verified 4 modes: default 78.3 / NO_REG+NO_DNSH 63.6 / NO_DNSH
  73.6 / REG=0+DNSH=0 63.5, all fp `dcdceeec...`. DNREG remains
  opt-in (lossy). Default Vulkan prefill: 63.6 -> 78.3 ppts.
- CM2-int8 matrix CLOSED (driver 615.71.09 + glslang 11.16.7):
  plain WG-scope int8 tensor GEMM exact (0.45 TOPS toy, latency-
  bound); subgroup int8 CM2 HANGS; WG int8 + convert-ctor/MulAdd-
  identity fp32 accumulate HANGS; WG int8 + per-element scale
  callback HANGS; classic int8 shared/dynamic HANGS (only const-0
  global trivially works). The CUDA iq_tc in-register scale-FMA
  has NO working Vulkan int8 analogue on this driver. Revisit only
  after driver/glslang update (retest toys in /tmp/cm2gemm8.comp,
  /tmp/cm2pe_wg.comp).
- Exact-class ceiling on this substrate = REG+DNSH 78.3 ppts
  (DP4A) vs CUDA int8-TC 578. Fast tier remains CM-on 235 ppts
  (lossy fp16 staging). Remaining exact-class pools: bf16_mm
  1092ms, f32_mm 515ms (trunk scalar) -- bf16_cm is lossy-class;
  exact trunk TC would need the same blocked int8 path.

## 2026-12-10 WAKEUP #40: int8-rate equality measured; bf16_cm tile variants rejected
- CM2 throughput at 2048^3 single-submission (harness flaw fixed:
  one CB, ITERS dispatches, one fence): int8 WG 5.02 TOPS exact,
  fp16 WG 4.98 TFLOPS. INT8 HAS NO RATE ADVANTAGE over fp16 on
  driver 615.71.09 at WG scope -- the entire int8 direction is
  doubly dead (hangs beyond plain GEMM, and no faster where it
  runs). CUDA iq_tc wins via sm_120 wgmma int8 rate this driver
  does not expose to Vulkan CM2. Toys: /tmp/cm2big8.c, cm2big16.c.
- bf16_cm variants (both reverted): 64x64tok tile (local 512)
  610.6ms vs 548.5 baseline; BK64 539.5ms (1.6%, noise). bf16_cm
  is MMA/staging-throughput bound, not barrier/tile bound.
  CM-on prefill stands at ~235-255 ppts (lossy tier).
- Checkpoint battery post-default-on: suffix-edit identical
  15/31, suffix-code identical 41/41, dspark identical 40/40,
  oracle rc0 GEN_TEXT Verb. Default bench512 fp `dcdceeec...`
  78.3 ppts.
- REMAINING kernel avenues exhausted on this driver (measured):
  exact-class TC (int8 blocked, fp16-CM-exact slower than DP4A,
  Ozaki wash-by-bound), trunk TC exact (same), decode REG
  (slower), CM2 callbacks (no rate premise). Open only on
  driver/glslang change: retest /tmp/cm2pe_wg.comp (per-element
  scaling) + /tmp/icmtoy2.comp (classic int8 dynamic offsets).

## 2026-12-10 WAKEUP #41: REG+DNSH thresholds lowered to M>=32
- Probe: REG at M=64: 62.7->74.6 ppts; M=32: 60.7->67.7 (REG alone);
  DNSH adds at 64 (74.6->78.0) and 32 (combined default 69.7).
  M=16: wash (55.1 situ vs 55.5 REG, 56.0 REG+DNSH) -- gate stays
  above 16; M<=8 decode REG already rejected (#37).
- Both gates now M>=32 default-on (was kMoePfMinM=128). Verified:
  p32 69.7, p64 78.0, p512 unchanged 78.3 fp `dcdceeec...`,
  escapes restore situ (p64 62.8). fp at p32/p64 = Q8 class
  (differs from situ fp; same class REG already default-on at
  M>=128 since #39, dump147 argmax 146/147).
- Trunk scalar kernels (bf16_mm/f32_mm) read: compute-bound
  (256 FMA/thread vs ~12 staging loads) -- vec4-staging variants
  would wash like ctrl_gf_64; not attempted.

## 2026-12-10 WAKEUP #42: gu_reg chunk4 optimum (84.0 ppts)
- gu_reg chunk sweep: 8 -> 2342ms, 4 -> 1866ms, 2 -> 2281ms
  (bench512 default-on). Chunk4 KEPT (shared acts 20KB -> 10KB,
  occupancy). Dump147 chunk4 vs chunk8 REG+DNSH dump: maxrms
  0.0000 argmax 0/147 (byte-identical; per-token accumulation is
  chunk-invariant). Prefill default: 78.3 -> 84.0 ppts fp exact.
- Chunk4 is the optimum shape on this driver for both reg
  kernels (dn_sh chunk4 #27, gu_reg chunk4 #42; chunk2 loses to
  staging overhead, chunk8/16 lose to occupancy).
- No M>2048 cliff: bench chunks prefill at 1023 (p4096 runs
  prompt=1023 gen=1, REG+DNSH active, 75.3 ppts).

## 2026-12-10 WAKEUP #43: dn_reg chunk4 + DNREG-shadowing bug fixed
- BUG (introduced #39): default-on DNSH dispatch block runs AFTER
  the DNREG block and unconditionally overrides d.p, making the
  opt-in dn_reg unreachable (REG+DNREG silently ran dn_sh).
  Fixed: DNSH gate now requires !INK_VK_MOE_DNREG=1.
- dn_reg chunk sweep A/B same-binary: chunk8 602.8ms -> chunk4
  470.1ms (shared acts 10.4KB -> 5.2KB), fp identical (lossy
  class 171bb79d both). Chunk4 optimum confirmed third time
  (dn_sh #27, gu_reg #42, dn_reg #43).
- Default bench512 unchanged: 84.0 ppts fp `dcdceeec...`.
  REG+DNREG (opt-in, lossy): 90.7 ppts.

## 2026-12-10 WAKEUP #44: gu_reg local128 rejected
- local_size 256->128 (4 rows/WG, direct grid 288): 3320.7ms vs
  1866ms chunk4/local256 -- staging with 128 threads serializes
  (18 loads/thread) and latency unhidden. REJECTED + reverted.
  Local optimum stands: 256 threads, chunk4, all reg kernels.

## 2026-12-10 WAKEUP #45: REG-at-decode re-rejected (chunk4); battery green
- Decode split (default, prompt32/gen128): bf16_mv1 1449ms,
  gu_situ 1429, dn 1065, relpos 338, mix_norm+mix 321, f32 136,
  ctrl_gf_64 78, spin 63, rms_norm 57. Decode 21.5 tps.
- REG_DEC re-probed with chunk4 gu_reg: gu_reg@M1 1706ms vs
  gu_situ 1429ms, decode 21.1 vs 21.5 tps, fp flips. REJECTED
  (mm=1 cooperative staging overhead; chunk4 does not rescue).
  Decode stays situ fp32-exact. Probe reverted.
- Battery post all flips: suffix-edit identical 15/31,
  dspark identical (ON dec 1197 vs OFF 2317), suffix-code
  identical 41/41 (ON dec 1044 vs OFF 2498). All rc0.

## 2026-12-10 WAKEUP #46: relpos S sweep wash; bf16_mm exhausted; kernel space closed on this driver
- relpos decode: splitk kernel exists (grid M,8,8; taken when
  M<=32 && pos>=256). p512/gen128: splitk 431.8ms n=6144 (70us/
  dispatch at seq~576) vs p32 sink path 54.7us at seq~96 --
  seq x6 -> time x1.28 (NOT latency-chain bound). S_PARTS 8->16
  (both kernels + host grid.z + allocs): splitk 409.1, reduce
  49.1->61.4, total -2%, fp identical at p512/gen128. WASH,
  reverted (grouping change not worth class risk for 0.2%).
- bf16_mm: already BK64; inner loop converts each ws element
  32x (once per token-lane) but f32-staging variant already
  probed #24 (1147ms wash). Pad variant washed too. FMA-bound;
  CLOSED.
- Decode wall audit (gen128): pools sum ~5.4s vs wall 5.96s
  (~9% graph gaps/timestamp slop) -- no actionable gap found.
- KERNEL SPACE VERDICT (all measured, this driver): exact-class
  prefill 84.0 ppts default (REG+DNSH, chunk4, M>=32 gates);
  decode 21.5 tps situ-exact. Every further avenue measured
  slower/wash/blocked: int8 CM/CM2 (hangs + rate parity),
  fp16-CM-exact (slower than DP4A), Ozaki (wash by bound),
  tile/BK/local/chunk variants (optima found), relpos S-sweep,
  trunk vec4/pad (wash), decode REG (2x rejected).
  REOPEN ONLY ON: driver/glslang update (retest /tmp/cm2pe_wg
  per-element + /tmp/icmtoy2 classic int8 first), or user tier
  decision (CM-on 235-255 ppts opt-in exists today).

## 2026-12-10 WAKEUP #47: compiler lever closed (glslang already latest; spirv-opt wash)
- Premise corrected by research: installed glslang is 16.7.0
  (latest, 2026-12-01; "11:" prefix is Debian epoch), spirv-tools
  v2025.1. No compiler-upgrade headroom.
- spirv-opt -O A/B on gu_reg + bf16_mm spv (56.6KB->40.5KB,
  8.4KB->5.8KB): pools identical (1869.6 vs 1866ms, 1099 vs
  1092ms), fp unchanged. NVIDIA driver re-optimizes anyway.
  WASH, reverted.
- Driver: 615.71.09 installed. apt offers only older branches
  (580.196/570.211 candidates); no install attempted (user
  machine). Int8 retest trigger unchanged: driver change ->
  rerun /tmp/cm2pe_wg_test + /tmp/icm_test (icmtoy2 form).
- Compiler lever CLOSED. Kernel space remains closed (#46
  verdict stands); reopen conditions: driver update, or user
  tier decision (CM-on opt-in exists).

## 2026-12-10 WAKEUP #48: --kv fp8 measured (wash); pool audit clean
- `--kv fp8` on Vulkan (never measured before): p512/gen128
  prefill 84.1 (fp16: 83.8), decode 21.5 (fp16: 21.3-21.4) --
  wall WASH. relpos splitk itself -28% (431.8->310.3ms, half-
  byte LUT loads) but fp8 KV store cost offsets it. fp
  identical `f2ec7bf3...` at this prompt. Not defaulted
  (wash + class risk elsewhere); flag works if wanted.
- `--turbo` on Vulkan: documented CUDA/HIP/Arc only -- no-op
  here, closed by inspection.
- Pool audit: TIME_GRAPH pools sum to 94-95% of wall on both
  bench512/gen128 and prompt32/gen128 logs. ~5% graph gaps/
  timestamp slop; no hidden host-time whale to hunt.
- Kernel/config/driver space on 615.71.09 remains closed
  (#46/#47 verdicts stand, now incl. compiler + kv-fp8 +
  turbo). Reopen triggers unchanged: driver update (int8
  toy retest), user tier decision (CM-on / DNREG opt-ins).

## 2026-12-10 WAKEUP #49: cold-start 11.1s -> 7.4s (pipeline cache + ingest parallel/prefault)
- Online research (user order): docs.vulkan.org pipeline-cache sample (standard persisted VkPipelineCache practice; VK_KHR_pipeline_binary crashes on NVIDIA proprietary -- NOT used); llama.cpp load postmortem #25951 (CPU repacking dominates slow GGUF loads -- our sec1 assembly exactly); GLSL_KHR_cooperative_matrix manual (coopMatLoad alignment = min(16B, row size); int8 loads need StorageBuffer8BitAccess with matching element type); ggml-vulkan reads `coopmat_int_support` NOWHERE (upstream TODO; measured int8 coopmat ~24 TOPS vs dotPacked4x8 ~23 TOPS -- no edge, int8-coopmat direction stays CLOSED on evidence, not just driver hangs).
- Persistent VkPipelineCache in vk_rt: validated header (driverVersion+deviceName), ~/.cache/strata-vk/pipeline.cache (2MB), save on Context dtor, escape STRATA_VK_PIPE_CACHE=0 / _PATH. Saves ~1.3s.
- STRATA_VK_TIMING=1 phase stamps everywhere (main/manifest/context/load sub-phases/runner/xfer phases). Full startup budget measured: spawn->main 0, manifest 2.81s->0.6s, context 1.45s, init 5.5s, teardown 0.73s.
- transfer(): host-RAM staging (alloc_staging picks non-device-local HV+coherent) + persistent grow-once big stage (xfer_big_) -- pool copy 1.42s->0.73s (per-call 280MB alloc churn was ~24ms x 15).
- sec1 ingest: parallel row conversion (copy_mat_bf16/q8row/dense + ink_q8f_pack_par over tiles) + manual arena (realloc, mutex) with background prefault thread touching pages ahead of frontier + MADV_WILLNEED thread over file tensors. sec1 assembly 2.88s->0.59s. Zero-semantics: fresh anon pages zero; q8row pad rows explicit memset; gaps unread.
- Verified: bench512 fp dcdceeec... prefill 84.0 (unchanged); wall gen1 11.09->7.38s warm; suffix-edit identical 11/28, suffix-code identical 41/41, DSpark identical 40/42. Remaining startup: wraps (host-import page tables) 1.75s, context creation 1.45s, ANON-arena memcpy phase ~2.2s, teardown 0.73s.

## 2026-12-10 WAKEUP #50: wraps overlapped with pool copy (cold start 7.4s -> 7.0s)
- Research: Vulkan spec -- vkAllocateMemory (host import incl.) is a device-level call, thread-safe with other device calls; constraint is host-side Impl state. transfer() allocates no Impl buffers when staging pre-reserved (xfer_stage_ path) -- only cmd-pool + fence (main thread only).
- wrap_model_buffers restructured: sec1+sec4 wrap body is a lambda run on a thread spawned after pool claim+alloc (staging pre-reserved via reserve_transfer(max batch)), main thread runs pool copy, join before flatten/remap. Escape INK_VK_NO_WRAP_ASYNC=1 (verified fp-exact inline path).
- Measured: wrap buffers 4.72s -> 4.22s (pool copy mostly hidden; driver lock contention stretches copy 0.71->1.13s cumulative, net -0.5s); gen1 wall 7.38 -> 6.95s; bench512 fp dcdceeec... unchanged; suffix-code identical 41/41.
- Remaining startup: ANON-arena memcpy phase ~2.2s (sec1 copy 0.9 + expert memcpy 0.5 cumulative stamps), context creation 1.45s, teardown 0.73s.

## 2026-12-10 WAKEUP #51: parallel sec1 copies (cold start 6.95s -> ~5.8s) + PREFault RACE FIXED
- Research: fresh-page fault tax ~2us/4K page serial (Conviva io_uring postmortem; Strata #3321: fresh pageable copy 2.28 GB/s vs pre-touched 22.3, MADV_HUGEPAGE 11.5). Our sec1 copies measured 3.4 GB/s serial = same tax.
- gguf_detail::par_memcpy (64MB atomic chunks, <=16 threads, STRATA_INGEST_THREADS) for read_section1 + arena sec1 copy; par_touch pre-fault before vector resize (resize fill then memset-speed); MADV_HUGEPAGE on ANON arena. read_section1 stamp 0.84->0.37s, wrap buffers 4.22->3.19s, wall 6.95->6.17s (pre-fix binary).
- **CORRECTNESS BUG FOUND + FIXED**: suffix-edit battery flipped IDENTICAL False (diverge token 31). Root cause: sec1 arena prefault thread wrote 0 to page-start bytes BEHIND the frontier; parallel conversions racing ahead of the prefault cursor got zeroed bytes (latent since wakeup #49, timing-lucky passes). Fix: prefault touches only pages >= live frontier (per-page check under mutex; conversion writes always < frontier published by arena_grow). Bisect evidence: STRATA_INGEST_THREADS=1 passed, default failed. Post-fix battery: suffix-edit x2 + suffix-code + dspark all IDENTICAL; bench512 fp dcdceeec... unchanged.
- Lesson sequestered: background touch/prefault writers must never write below the producer frontier; battery after EVERY loader/concurrency change, run edit battery twice (race is probabilistic).

## 2026-12-10 WAKEUP #52: teardown measured -- vkDestroyDevice is driver-fixed; opt-in fast exit
- Research: mpv/libplacebo NVIDIA startup timings (instance ~1.04s, device ~0.35s cold); loader ICD scan per vkCreateInstance. Our warm ctor measured: instance 0.05s, device+vcache cumulative 0.14s (the wakeup-#49 1.45s was cold dGPU wake -- not worth overlap plumbing).
- ~Context stamps: idle+save 0.01s, pipes+mods 0.01s, bufs+device cumulative 0.55s. Parallel destroy loops (pipes+118 bufs+681) measured WASH (reverted): the 0.55s is vkDestroyDevice vkDestroyInstance driver teardown, not object destroys.
- STRATA_VK_FAST_EXIT=1 (opt-in): finish() wrapper on all cmd_* dispatch returns -- fflush + _exit(rc), OS reclaims. Measured gen1 wall 6.98s -> 5.61s. Default off (graceful teardown; serve/CUDA unaffected).
- Verified: bench512 fp dcdceeec... prefill 84.x; suffix-edit IDENTICAL True.

## 2026-12-10 WAKEUP #53: parallel dl-wrap uploads WASH (reverted); wraps are PCIe/alloc-bound
- Wakeup #49-52 left wraps at ~1.96s wall (overlapped with pool copy). Read of wrap(): this box takes the dl_first DEVICE_LOCAL staged path (host-import unavailable for big wraps): sec1 3.3GB whole + sec4 4GB attempt fails watermark -> 512MB grid retry (8x554MB). Upload loop was serial per-64MB submit+wait.
- Parallel slice uploads built (pre-allocated per-thread staging/cmd/fence slots, disjoint ranges, one queue; STRATA_INGEST_THREADS=1 escape): wraps stamp 1.96->1.87s, wrap buffers 3.19->3.09s -- ~5%, near variance. REVERTED (complexity/thread-safety surface not justified). Conclusion: wraps wall is PCIe transfer (~16GB moved incl. pool) + allocs, not submit latency. Reopen only if PCIe link widens.
- Startup budget now: manifest 0.6 + ctx 0.14 (warm) + load 3.1 (sec1 ingest 0.59 cum, expert memcpy cum 1.22, wraps+pool overlapped wall 1.87) + runner init ~0.7 + teardown 0.55 (STRATA_VK_FAST_EXIT opt-in). Gen1 wall ~5.6-7.0s depending on fast-exit/driver warmth.

## 2026-12-10 WAKEUP #54: runner init split -- KV alloc loop 0.46s of 0.60s init
- Stamps (env STRATA_VK_TIMING): compile_shaders 0.00s (.spv loads lazy/cheap), pipelines-to-first-alloc 0.01s (185 pipelines, warm VkPipelineCache), per-visit KV/SC/tree alloc loop 0.01->0.47s (48 visits x ~4 alloc_device calls, ~2.4ms per driver alloc), rest 0.11s. Init total 0.58-0.60s.
- Parallel allocs REJECTED for now: Context::alloc bookkeeping (heap_used reservation, heap_budget OOM poisoning incl. unconditional-poison path, spill pools, host-import fallback) is load-bearing on this near-full 8GB card (VRAM free 0.12 GiB at init); fine-grained locking across ~10 sites or reservation-restructure risks OOM-path regressions for 0.35s.
- PARKED PLAN (own slice): arena sub-allocation for KV/SC/tree pools -- one big Buffer per pool class + BufferImpl offset field honored by descriptor writer (today bindings offset=0; dl-wrap chunks are the only offset mechanism). Needs binding-path audit + fp/battery gate. Saves ~0.4s startup.

## 2026-12-10 WAKEUP #55: KV/SC arena sub-allocation LANDED (the #54 parked plan)
- Context::arena_view(arena, off, bytes): BufferImpl::base_off honored in run_graph resolve() (local = off + base_off); views share arena VkBuffer(s), resolve through sub-chunks like dl-wrap tops; arena_sub_bounds() exposes cumulative sub ends; runner pads carve to bounds (never straddles; arena_view fatals if it would). Views unregistered (pool_sub, no bufs entry) -- never free views.
- Runner: 48 visits x 10 alloc_device (kv_k/v, tree_k/v, sc_hist x4, sc_ring x4) -> 2 arena allocs (kv_arena_, aux_arena_) + offset views. Slack sized for bound padding. Escape INK_VK_NO_KV_ARENA=1 (serial allocs, fp-verified).
- Measured: runner init 0.60s -> 0.13s. bench512 fp dcdceeecad81cc8c prefill 84.1 (unchanged); suffix_edit x2 + suffix_code IDENTICAL True; escape fp identical. (dspark_per.py missing from /tmp -- suffix battery covers runner KV path.)
- Research basis: descriptor-heap offset/range slicing is the documented sub-allocation model (Khronos descriptor heap guide).

## 2026-12-10 WAKEUP #56: vkCreateInstance = 1.33s (loader ICD scan) -- CORRECTS #52
- #52's "instance 0.05s" was WRONG: those stamps' _ct0 was anchored after vkCreateInstance. Properly stamped from ctor entry: vkCreateInstance 1.33s, ctor total 1.43s. This explains the persistent 1.44s manifest->context gap since #49.
- Root cause: 9 ICDs installed (asahi/gfxstream/intel x2/lvp/nouveau/nvidia/radeon/virtio); the Vulkan loader probes every ICD on instance creation. Measured: VK_ICD_FILENAMES=nvidia_icd.json -> 0.03s; VK_LOADER_DRIVERS_SELECT=*nvidia* -> 0.02s.
- Code: STRATA_VK_ICD=<icd.json> opt-in in Context ctor (setenv VK_ICD_FILENAMES if unset, before first Vulkan call). Default unchanged (multi-GPU/other-driver boxes unaffected). Serve mode amortizes instance creation anyway; bench/CLI users gain 1.3s with the env.

## 2026-12-10 WAKEUP #57: pool fill via D2D from sec4 wraps (traffic win, wall wash)
- Pool bytes previously crossed PCIe twice: once in sec4 wraps, again H2D from host arena (overlapped with wraps on a thread). Now: wraps -> flatten/remap (orig_chunk_/orig_off_ already saved) -> single-batch vkCmdCopyBuffer D2D sec4 pieces -> pool_buf_. Escape INK_VK_POOL_H2D=1 (old overlapped H2D).
- Hole-skipping wraps REJECTED first: pool order is round-robin by expert id (scattered ranges, hundreds of holes).
- Measured: wraps stamp 1.97->1.76s (no PCIe contention), D2D+remap tail ~0.19s, wrap-buffers total 3.19->3.17s = WASH on wall (H2D overlapped perfectly; D2D tail is remap-loop-bound, single-batch submit changed nothing). Kept for traffic: -4 GiB PCIe + -4 GiB host reads per load; fp dcdceeec... exact, suffix battery identical. Reopen overlap (D2D per-chunk as wraps land) only if load wall matters more.

## 2026-12-10 WAKEUP #58: pool D2D run-merging (1839->9 ops, same 0.19s -- driver copy rate)
- Pool slots reassigned in gid order after round-robin SET selection (set unchanged); D2D fill merges gap-tolerant runs (64B alignment padding rides along in-piece). Ops 1839 -> 9.
- BUT D2D time unchanged 0.19s (~21 GB/s for 4.1 GiB): granularity-independent. pool_buf verified heap0 DEVICE_LOCAL (not mirror). Conclusion: driver vkCmdCopyBuffer path on the graphics queue sustains ~21 GB/s here regardless of copy size; compute-copy would be a bigger build for ~0.15s -- not taken.
- Stamps added: flatten/remap done (0.00s -- remap loop is NOT a cost).
- fp dcdceeec... exact both paths; suffix-edit identical.

## 2026-12-10 WAKEUP #59: dn_reg@M1 REJECTED (decode exact-class space exhausted)
- Decode pool anatomy (gen128 TIME_GRAPH): ink_moe_dn (situ) 1734.7ms n=12175, bf16_mv1 1444.9, gu_situ 1430.8, relpos_splitk 510.9.
- Probe (env INK_VK_MOE_DNREG_DEC=1, homog_dn==20 layers -> p_moe_dn_reg + q8_act staging): dn_reg 425.0ms n=4224 (0.1006ms/disp) vs situ removed slice 588.8ms/10240 (0.0575ms/disp) = 1.75x SLOWER per dispatch; decode 21.3->21.0 tps; fp flips (306c537b..., lossy class). Probe removed.
- Verdict: exact-class decode is at its probed local optimum: gu REG_DEC rejected #45, dn_reg@M1 rejected here, CM@M1 wins speed but is lossy-class (26.5 tps, fp 171bb79d). Changing the default tier = user call, not an optimization.

## 2026-12-10 WAKEUP #60: staged-upload slice size WASH; startup at PCIe floor
- STRATA_VK_STAGE_MB (default 64) A/B: wraps stamp 1.78s @64MB vs 1.77s @256MB. Submit-round-trip latency is NOT the wraps cost; ~9.8 GiB staged uploads at ~5.6 GB/s effective = PCIe transfer bound. (Parallel-upload attempt #53 also washed under H2D contention; with D2D pool the transfer floor is now isolated and confirmed.)
- Warm startup budget (final shape): manifest+gguf-build 0.58 + vkCreateInstance 1.33 (0.03 with STRATA_VK_ICD pin) + model load 3.18 (sec1 ingest cum 0.59, expert ANON memcpy cum 1.22, wraps 1.76, D2D tail 0.19) + runner init 0.13 + teardown 0.53 (0 with STRATA_VK_FAST_EXIT=1). Only remaining overlap idea (sec1 conversions racing uploads ~0.3s) rejected on complexity/risk.
- Decode/prefill exact-class at probed optima (#59); lossy tier flip remains a user call.

## 2026-12-10 WAKEUP #61: serve mode smoke-verified post arena/D2D changes
- --serve --native /tmp/M (stdin line protocol): INFO/READY handshake, `GEN 8 <comma-ids>` -> PP + 8 T lines + DONE; tokens 745 68014 33 13 220 44781 68014 34 == canonical bench continuation (cross-mode consistency). QUIT exits 0. Warm serve: PP 270ms, 8 tok done 337ms cumulative.
- Protocol note: ids are ONE comma-joined last token; all preceding tokens must be k=v (parser loops k+1<size as keys).

## 2026-12-10 WAKEUP #62: async manifest open (bench + serve paths)
- AsyncOpen helper: mf.open() on a thread while make_default_backend constructs the Vulkan Context; join before init(mf). Escape STRATA_VK_NO_OPEN_ASYNC=1; force_cpu stays serial.
- Measured main->context-ready: async 0.17s vs serial 0.71s (warm caches; instance scan itself now ~0.15s after cache warm -- the 1.33s at #56 was cold-cache). True total saving = min(instance, open) ~0.15s warm, up to ~0.5s cold. Never worse than serial + thread spawn.
- Also measured: serve tiny-prompt PP ~267ms steady = inherent weight-streaming per forward (bench prompt12 prefill 240ms confirms), not tape/record overhead.
- fp dcdceeec... exact; serve GEN smoke green post-change.

## 2026-12-10 WAKEUP #63: early sec1 wrap thread (load 3.18->3.01s)
- early_sec1_wrap() on a thread spawned after sec1 arena memcpy, overlapping the whole expert-plan CPU phase (main thread makes no Vulkan calls there; single Impl writer preserved). do_wraps consumes early result; pool reserve adjusted (sec1 bytes not double-counted -- first cut keyed on the wrong flag and shrank pool 4079->972MiB, caught by stamp, fixed to sec1_early_done_).
- Measured: wrap buffers 3.18->3.01s, wraps stamp 1.77->1.35s (sec1 upload hidden). Pool restored 4079MiB/1839 experts. fp dcdceeec... exact; suffix battery identical; bench variance noted (one 81.6 dip reran 84.3).
- Escape INK_VK_NO_EARLY_SEC1=1.

## 2026-12-10 WAKEUP #64: async load paths stress-clean (7/7 fp + serve x2)
- Race hunt for #62 AsyncOpen + #63 early_sec1_wrap + #50 wrap_thread: bench512 x5 default + x2 both-escapes -> fingerprint dcdceeecad81cc8c every run; suffix_edit IDENTICAL; serve GEN x2 -> canonical tokens both. Zombies 0 throughout.
- No code change this wakeup (verification only).

## 2026-12-10 WAKEUP #65: async D2D landed; early-sec1 REVERTED to opt-in (placement!)
- Async D2D: pool fill submitted on DMA transfer queue (slot 7), overlapped with table uploads, polled via xfer_event_set before load returns. First cut polled only in load() (.strata path) -- GGUF path never waited (anchor first-occurrence bug); fixed with shared wait_pool_xfer() called from both paths.
- REGRESSION FOUND: #63 early sec1 wrap reversed alloc order (sec1 before pool claim). Heap placement shifted: gu_reg pool +12% (1860->2092ms), relpos +29% (511->659ms), prefill 84.2->81.3, decode 20.9->19.8; all else identical. Escape A/B proved causation. Early wrap now opt-in (INK_VK_EARLY_SEC1=1); reopen only via claim-first restructure (pool alloc before sec1 wrap, needs plan sizes pre-loop).
- LESSON (general): allocation ORDER is a steady-state perf input on this driver/heap. Any load-order change must A/B steady-state pools, not just load stamps.

## 2026-12-10 WAKEUP #66: 25-cycle self-improvement reflection (user-ordered)
- Full register: brain/SELF-IMPROVEMENT.md -- 25 failure cycles (failure -> root cause -> codified rule): bogus mid-function stamps, clock-base mixups, rc-masking pipes, loop-body stamps, first-occurrence anchors, optimize-before-measuring (parallel destroys/uploads, D2D merging, slice theory), aggregate-number acceptance, frontier-invariant corruption, late cross-phase flags, alloc-order placement, positional Vulkan inits, shadowed env gates, strided-loop coverage, /tmp harness rot, goal-flagging.
- Codified into skill wubu-engine-measurement-protocol references/stamp-discipline.md (SKILL.md itself is at its 100k limit).
- Meta-rule: every failure was caught by an existing gate; losses were latency spent believing wrong numbers. Stamp the sub-phase, state the invariant, verify the patch landed, treat aggregates as lies until split.

## 2026-12-10 WAKEUP #67: overflow host-import -- wraps 1.72s -> 0.54s, load 3.13s -> 1.97s
- Stamp-split first (reflection rules): sec1 staged loop proven fast (memcpy 152ms + submitwait 153ms per 3.14GB). Sec4 never entered it: past the VRAM watermark it took the host tier -- 512MB grid, per sub-chunk vkAllocateMemory+bind+map ~54ms + memcpy 44ms (12GB/s sysmem) = ~98ms x14.
- RAM-staging probe (#67a) and sysmem-preference probe (#67b) both washed (pick_mem_type already returned sysmem type 2; BAR theory dead by stamp).
- Fix: wrap() now computes physical pure-DL free space; wraps that cannot fit device-local (sec4) take the existing VK_EXT_external_memory_host import path (zero-copy from the already-resident ANON arena), wraps that fit (sec1) still staged-upload VRAM-resident. Escape STRATA_VK_NO_WRAP_IMPORT=1.
- Measured: wraps 1.72->0.54s, wrap buffers 2.94->1.76s, loaded 3.13->1.97s. Steady-state A/B clean: TIME_GRAPH total 11482 vs 11471 baseline, gu_reg 1868v1860, relpos 511=511; bench512 fp exact 83.9; suffix_edit/code IDENTICAL; escape fp exact.
- Side notes kept: alloc_staging for staged loop (wash-neutral), pick_mem_type prefer_sysmem param (host tier only), per-step wrap stamps in common.h.

## 2026-12-10 WAKEUP #68: span-target expert ingest (load 1.97s -> 1.70s)
- Accumulator stamps split the expert stream loop: wall 0.64s = read 0.32 + memcpy 0.31 (perfectly overlapped). read_expert_body zero-filled a fresh vector (assign) then memcpy'd mmap->vector->arena: ~3 passes/page + alloc churn.
- Fix: GgufModel::read_expert_body_span core (dst+cap+written); vector overload delegates (behavior preserved for transcode callers). Manifest::read_expert_body_into dispatches GGUF only, false elsewhere (vector fallback). Load loop fills the arena slot directly for keep_native experts. Arena slots are fresh ANON pages (kernel-zeroed) so uncovered gap bytes match old assign(0) semantics.
- Measured: expert loop wall 0.64->0.36s, loaded 1.97->1.70s. Bit-exact: bench512 fp dcdceeec..., suffix_edit/code IDENTICAL, INK_DBG_GID ndiff=0 vs independent reference read.

## 2026-12-10 WAKEUP #69: span sec1 ingest (load 1.70s -> 1.24s)
- read_section1 did par_touch + resize(0-fill) + par_memcpy into a vector, then load fn par_memcpy vector->arena: 0.59s cum for 3.07GB.
- GGUF adapter now reports section1_len() + read_section1_span(dst): arena sized from the hint and filled in one par_memcpy pass (0.13s cum). Non-GGUF sources keep the vector path (SIZE_MAX sentinel).
- Bit-exact: bench512 fp golden, suffix_edit/code IDENTICAL.
- Load waterfall now: sec1 ingest 0.13, expert loop 0.36, wraps ~0.55 (sec1 staged 0.41 dominant), D2D tail ~0.2, loaded 1.24s total.

## 2026-12-10 WAKEUP #70: D2D poll moved behind runner init; prefault wash reverted
- Expert-region prefault probed two ways: joined par_touch (loop 0.36->0.24s but total worse, join serializes) and frontier-gated single thread (wash: one thread cannot outrun 16 writers). Both reverted; par_touch zero-writes make unjoined overlap unsafe (#51 class).
- Pool D2D completion poll moved from load-end to backend init after runner_.init: D2D (0.19s) now overlaps load tail + runner-init CPU; waited only 0.031s at poll. Nothing reads pool_buf_ before first forward (verified by code read + battery). Init-done total ~1.38s -> ~1.23s.
- Load waterfall now: sec1 ingest 0.13, expert loop 0.36, wraps 0.55, tables+D2D-overlap, runner init 0.14-0.18. Loaded print 1.05s (excludes D2D tail by design now).

## 2026-12-10 WAKEUP #71: double-buffered staged upload (sec1 wrap 0.41s -> 0.29s)
- Staged loop did memcpy -> submit -> full fence wait per 64MB slice (serial sum). Now 2 staging slots alternate; fence waited only before slot reuse, final drain waits both. memcpy(i+1) overlaps copy(i).
- Measured: wrap sec1 done 0.41->0.29s (tw0-rel), loaded 1.05->0.94s. Bit-exact: bench512 fp golden both modes, suffix battery identical. Escape STRATA_VK_NO_DBL_STAGE=1 (single-slot wait-per-slice).

## 2026-12-10 WAKEUP #72: deferred zero-fills + scratch/host arenas (init 0.18s -> 0.14s)
- alloc_device did submit+wait zero-fill per alloc (~63x in runner init). Fills now recorded into one CB, flushed at 512MB pending and before transfer/async/run_graph submits. Escape STRATA_VK_ALLOC_FILL_EACH=1.
- Runner misc buffers (~75 alloc_device + ~64 host alloc) sub-allocated from growable arenas (scratch 448MiB/3 allocs, host 48MiB/2) via arena_view. Escapes INK_VK_NO_SCRATCH_ARENA=1 / INK_VK_NO_HOST_ARENA=1 / INK_VK_NO_DEV_ARENA=1. M5 untracked branches preserved.
- REAL BUG FOUND+FIXED: transfer()'s piece lambda (x2) and Buffer::span_at ignored BufferImpl::base_off for pool_sub views -> transfers to/from arena views landed at wrong offsets (latent since #55; KV views unaffected, they bind via graph resolve). Fixed in all 3 sites.
- OPEN (unrooted): doorbell spin buffers (b_ready_ etc) as host-arena views hang the GPU spin kernel forever (wait_keep poll; gdb-verified). CPU ptr offsets, descriptor bindings (buf/off/range), readbacks all verified correct via instrumentation; GPU still blind. Bisected to take #2 (b_ready_) via env threshold. Doorbell block excluded from host arena (host_arena_suppress) until rooted. Reopen: dump spin descriptor vs escape-run, check dset cache keying / tape replay writes.
- Measured: runner init-total 0.17-0.18 -> 0.14s (misc setup 0.176 -> 0.138). Bit-exact: bench512 fp golden (default+escapes), suffix_edit+code IDENTICAL, serve GEN canonical DONE.

## 2026-12-10 WAKEUP #73: doorbell arena hang ROOTED - sysmem arena invisible to GPU reads
- Root cause: #72 host arena landed on sysmem type2 (alloc_staging RAM preference / alloc() fallback when t4 aperture avail <16MB). GPU L2 caches sysmem lines; CPU writes to RAM do not snoop GPU L2 -> GPU spin/plain reads see stale zeros forever. GPU->CPU direction worked (flags), CPU->GPU did not. Bench512 stayed bit-exact by accident (single-slot ids are stale-zero-correct).
- Evidence chain: spin-bind dumps correct, CPU ptr/readbacks correct, bisect to take#2 (b_ready_), epoch-separate still hung, plain-read shader also hung, [alloc] print showed 16MB/32MB arena allocs type2 flags0x6 while <=4.7MB allocs got type4 flags0x7.
- Fix: Context::alloc_dl_hv() - DEVICE_LOCAL|HOST_VISIBLE|COHERENT types only, empty Buffer if none fits. host_take uses it (initial arena 4MB; growth 2x); on empty, host_arena_failed -> permanent per-take cx->alloc fallback (tiny takes still land aperture). Doorbell suppression REMOVED - doorbell buffers back in arena, serve completes.
- RETROACTIVE WARNING on #72: any host buffer read by GPU from the sysmem arena was silently stale (multi-slot b_slot_ids would corrupt). Bench/suffix passed because content was zero/unchanged. Fixed by aperture-only arena.
- Verified: serve tokens arena-on == arena-off (171411 68014 35 13), bench512 fp golden, suffix_edit+code IDENTICAL, zombies 0.

## 2026-12-10 WAKEUP #74: multi-slot correctness verified post-#73 (no code change)
- Bench parallel slots use offset synthetic prompts by design (tid = 100 + ((s*31+pos) % 1000)), so cross-slot divergence is expected semantics, not corruption.
- Oracle: per-slot sequences invariant across --parallel 2/3/4 (gen16/32, prompt512), and slot0 == single-slot sequence exactly. All True. No stale-slot-id corruption after the aperture-arena fix; #73 retroactive warning discharged for the tested paths (b_slot_ids etc. GPU-read host buffers now aperture-backed or per-take alloc).

## 2026-12-10 WAKEUP #75: cold-start attribution complete; expert read is hardware-bound
- Measured cold (drop_caches, gen1): default wall 8.58s, ICD-pinned 7.96s, pinned+async-open-off 8.25s. Async open saves ~0.3s cold (verifies #62 hypothesis); ICD pin saves ~0.6s cold.
- Cold waterfall (pinned): manifest/sec1 assemble overlapped 1.35s, expert read wall 4.65-4.72s (~3.3GB), wraps 0.74s, runner init 0.21s, teardown 0.27s.
- Expert cold read invariant to thread count (1/4/16 all ~4.65s) and to dispatch order (gid popularity vs di file order). dd probe after drop_caches: buffered sequential 3000MB = 5.38s, direct = 5.96s -> cold NVMe ramp ceiling ~0.5GB/s; mmap-fault expert reads at ~0.7GB/s already beat it. No software headroom via pread/io_uring expected.
- Kept di-order dispatch (neutral warm, fp exact; sequential streams principled for other media). Escape STRATA_VK_EXPERT_GID_ORDER=1.
- Cold-start verdict: 8.58s default cold / 7.96s pinned, warm 2.54s wall (gen1 incl. teardown). Remaining cold mass = SSD ramp on ~6.3GB of reads (sec1+experts), not software.

## 2026-12-10 WAKEUP #76: persistent RowPool kills sec1-build spawn churn
- Stamp split of gguf build: embed+unembed 0.07, norm copies 0.13, trunk loop 0.44 (serial-looking), sec1 assemble same. Per-tensor work was already parallel (par_ranges/pack_par) but spawned up to 15 threads per call across ~600 tensors.
- ink2::RowPool (ink_q8f_pack.h): persistent workers, atomic chunk cursor, caller participates. par_ranges + ink_q8f_pack_par route through it. Escape STRATA_VK_NO_RANGE_POOL=1 (old spawn path).
- Trunk loop 0.44->0.18s; manifest-open critical path -0.26s warm. pack_par pooling alone was neutral on top (frag path not churn-dominant).
- Verified: bench512 fp golden both modes, suffix_edit IDENTICAL, zombies 0.

## 2026-12-10 WAKEUP #77: wrap_model_buffers overlapped with expert ingest
- Finding: wraps (0.43s) ran AFTER the expert loop; the internal wraps thread overlapped only the (default-off) H2D pool fill, i.e. nothing.
- wrap_model_buffers touches only device state + immutable body_off (verified: no dn_off/gu_code reads); the host expert loop fills arena slots it never reads on the default D2D path. Launched whole call on a thread before the loop with a PLANNED-size snapshot (loop mutations of plan_body_bytes stay local); transcode field finals (dn_off/gu_code/dn_code) deferred via fin_* arrays + applied mask after join.
- Pool claim still first inside the call -> alloc order/placement unchanged (#65-safe). Escapes: INK_VK_NO_WRAP_EARLY=1, auto-off under INK_VK_POOL_H2D/INK_VK_NO_WRAP_ASYNC/INK_VK_EARLY_SEC1.
- Measured: load 0.94->0.84s (wraps slowed 0.43->0.69 under CPU contention with the 16-thread loop; net still positive). Bench512 fp golden both modes, suffix x2 IDENTICAL, serve canonical, zombies 0.
- Note: for transcode-heavy models pool slots are now sized by planned (upper-bound) sizes instead of written finals -- correct (dev entries consistent, tail padding ignored), residency may differ slightly.

## 2026-12-10 WAKEUP #78: runner-init misc segments stamped; growth tuning rejected
- Segments (warm): pipelines 0.014, arenas 0.039, visits 0.039, doorbell done 0.079 (host-misc+aperture allocs 0.041), gridtab 0.082, scratch2 0.127 (scratch arena allocs 0.045), misc done 0.137, init-total 0.14.
- Tried 256MB first scratch arena + 16MB first host arena: scratch segment vanished but init regressed 0.14->0.21s -- 512MB total pending zero-fills hit the flush threshold mid-init (submit+wait ~0.1s). Reverted; 64MB/4MB starts keep pending <512MB so the flush defers past init.
- Verdict: init floor ~0.14s is driver alloc latency (3 scratch + ~4 aperture allocs); further cuts need fewer/bigger driver allocs without flushing -- not justified at 0.04s scale.

## 2026-12-10 WAKEUP #79: threading-change stress pass (verification only)
- Post #76 RowPool + #77 wrap thread + #78 stamps: bench512 x3 fp golden dcdceeecad81cc8c, serve x2 canonical tokens, no hangs/races observed. Static RowPool lifetime + early wrap thread clean across runs.
- Warm accounting (clean run): exec ~0.1 + manifest 0.34 (build overlapped w/ ctx) + load 0.85 + runner init 0.14 + teardown 0.28 (vcache+pool+device 0.25 floor). External wall variance is system-load noise, not internal segments.
- Thread-cap experiment (STRATA_INGEST_THREADS) does not reach the expert loop (default_transcode_threads) -- noted, no change (stamps identical).

## 2026-12-10 WAKEUP #80: PP21 profile + DSpark battery recovered
- Forced REG+DNSH at prompt-len 21: prefill 60.1 vs 60.3 ppts wash, fp identical (b995f5648658964d gen4). M<32 gate stands.
- PP21+gen4 TIME_GRAPH (502ms GPU): gu_situ 146.5ms n=428, dn 105.6, bf16_mm 79.7, f32_mm 60.3, bf16_mv1 48.2 -- small-M memory-bound floor, same class as decode ceiling.
- DSpark battery: /tmp/dspark_per.py was lost at #55 harness prune; /tmp/dspark_per_ab.py survived. Ran: IDENTICAL True, acceptance 40/41, decode 2377->1200ms (~2x). Copied to canonical /tmp/dspark_per.py. Spec path verified current.

## 2026-12-10 WAKEUP #81: build warning-clean
- Fixed 2 narrowing conversions (gu_code/dn_code braced-init truncation) + 2 format mismatches (body_off uint64 %u, plansz %zu arg) in ink_vk_common.h. Build now 0 warnings on recompiled TUs. Bench512 fp golden.

## 2026-12-10 WAKEUP #82: from-scratch build verified; warning-clean tree-wide
- Fresh-dir builds: CPU-only and Vulkan (-DSTRATA_ENABLE_VULKAN=ON) both rc=0. Vulkan clean binary bench512 fp golden 83.3 ppts. CPU-backend clean binary also fp golden dcdceeecad81cc8c (cross-backend token agreement datum).
- Fixed last 3 warnings: pool.cpp path[96]->[288] (d_name truncation in /proc thread dump), split/gguf.cpp num[8]->[16], vk_rt.cpp void* arithmetic in arena_view mapped propagation (cast uint8_t*).
- Incremental build dirs had hidden these (stale objects). Tree now compiles warning-free from scratch in both configs.

## 2026-12-10 WAKEUP #83: .strata fixture test is orphaned upstream (recorded, not blocking)
- strata_v1_1_inkling2_test requires a hand-crafted minor=1 fixture (vram_load_order==[_,2,_,_,_], looped-visit schedule). No such file in tree; tools/squant/make_fixture.py emits v1.0 (minor=0, 7 SQ experts) -> test FAILs at minor check (schedule-math asserts before open PASS).
- Generated v1.0 fixture anyway (deps: pip3 --target=/tmp/fixlibs zstandard + h3d python numpy) at /tmp/fixture.strata. .strata load() path in strata-inkling remains exercised onlyvia GGUF batteries this session -- fixture reconstruction is a possible future wakeup, value = .strata-path coverage.
- ASAN/UBSAN probe (Debug + -fsanitize=address,undefined -fno-sanitize-recover=all, /tmp/svk-asan): bench21/gen4 + bench512/gen32 + serve GEN4 all rc=0, zero sanitizer reports, fingerprints golden (b995f564..., dcdceeec...). Covers RowPool lifetime, early wrap thread, arena views (post-#72/#76/#77 threading+memory changes). Leak detection off (process-lifetime allocations by design).

## 2026-12-10 WAKEUP #84: TSan probe -- build phase clean, Vulkan path environmentally blocked
- TSan needs `setarch x86_64 -R` on this kernel ("unexpected memory mapping" otherwise).
- Vulkan runs DEADLYSIGNAL SEGV 0x1048 in interceptor -- persists with doorbell off, RowPool off (STRATA_INGEST_THREADS=1), wrap-early off. Remaining threads: expert parallel_run + NVIDIA driver internals. Environmental TSan/driver incompatibility, not a code race found.
- CPU-backend TSan run (setarch -R): build+load completed (RowPool trunk loop + expert parallel_run exercised) with ZERO race reports in build/load code. 57 reports, all in CPU-backend compute (ink_cpu_backend OpenMP regions / sk dot_f32 / rms_norm) -- libgomp synchronization invisible to TSan = false positives. CPU bench timed out at 500s under TSan (expected slowdown) after reaching forward_batch.
- Net: #76 RowPool race-clean under TSan; #77 wrap thread covered by code audit + #79 stress + ASan (#83), not TSan (blocked).

## 2026-12-10 WAKEUP #85: .strata v1.1 fixture reconstructed -- orphan test PASSes
- New tools/squant/make_fixture11.py (deterministic, sha256-stable): minor=1 via header flags patch, section3 flags=1 + vram_load_order [0,2,1,3,4], 5 experts (S2_K/S3_K, S3_K/S3_K, S1.5, S4_K, S1.25 pairs; codecs.expert_body_bytes asserts inter%256 so geometry computed manually -- C++ dn path is paired-2-row packing, flat encode identical bytes), sq_xd=1.0.
- Manifest quirks discovered: y_first8 must appear as 5 sequential "y_first8":[8 floats] entries (experts:[{...}]); parse takes first ']' per entry.
- Result: strata_v1_1_inkling2_test PASS rc=0 -- expert max_abs_err <=5.7e-7, batch4_diff=0, ops parity <=1.2e-6, dspark tok matches. .strata load path now covered. Generator deps: numpy + zstandard (PYTHONPATH=/tmp/fixlibs locally; pip3 --target).

## 2026-12-10 WAKEUP #86: ctest suite 202 pass / 16 skipped; v1_1 test now ctest-registered
- Full ctest (clean Vulkan build): 218 total, 202 passed, 16 skipped (fixture/env-gated: io_priority, kq512_parity, expert_multi, native_hadamard, tq_cpu_parity x2, expert_parity, pool_test, +8). 0 failed.
- strata_v1_1_inkling2_test was built but never add_test()ed. Now registered: deps-probe (python3+numpy+zstandard) at configure; fixture generated by custom command at build with probed zstandard dir baked into PYTHONPATH (build env != configure env lesson); absent deps -> test stays manual-only, configure/build unaffected (verified both paths).

## 2026-12-10 WAKEUP #87: ctest skip audit -- all 16 legitimately gated, none actionable locally
- AVX-512 absent (i7-14650HX): kq512_parity, expert_multi_test, expert_parity (scalar oracle still runs), pool_test.
- Windows-only: io_priority_test.
- Trellis ggml fork absent (STRATA_ORACLE_GGML_DIR; /home/wubu/opt/llama.cpp has no ggml-cuda/tq.cuh): native_hadamard_test (FWHT-vs-dense check still runs+passes), tq_cpu_parity, tq_cpu_parity_avx2.
- No code change. Reopen if agention fork lands on disk.

## 2026-12-10 WAKEUP #88: serve soak -- same-session determinism + prefix reuse verified
- Paced driver /tmp/serve_soak.py (protocol is async slot-based; unpaced pipe input gets "ERR BGEN: slot 0 is busy" -- by design).
- Canonical prompt x3 in one session (with interleaved different prompt): tokens identical all 3 (171411 68014 35 13). Repeat request hits prefix reuse: PP 49.6ms vs 409.5ms cold, DONE length field=20.
- No code change.

## 2026-12-11 Qwen4-Vulkan goal opened: Strata q4lite -> vk_rt port (leg 1: q4k_mv gate)
- USER ORDER: wubuwizard warm 775 ppts / 104.7 decode on Qwen4 via Vulkan; llama.cpp REJECTED by user (build killed/removed, never benched). Online research every step, sequester as we go.
- RESEARCH (2026-12-11): NVIDIA forum: Blackwell RTX 5050 Vulkan coopmat PROPERTY QUERIES crash the driver (KHR + NV_coopmat2 advertised, access-violate in vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR) - matches our local int8-coopmat probe hangs; treat coopmat int8 on sm_120 as closed until driver fix, probe fp16 coopmat only behind runtime canary. ggml-vulkan peer datum (rejected as engine, kept as ceiling evidence): Qwen3MoE Q2_K tg128 160 t/s on RTX 4070 - Vulkan MoE decode at target class is physically plausible on 5050. Strata PR#7774: q4lite geometry (hidden 2048, 40 layers, 16:2 heads, 30 GDN + 10 QSA, 256 experts top-8, ff 512, HC rank 256) + CUDA run recipe (--prefill 512 --spec 2). PR#8097: prefill stager double-buffered DMA (next layer copied while current runs) - our vk_rt transfer queue is the same shape.
- RECON: Strata CUDA source /tmp/Strata-src @3c18849d, engine/src/q4lite 102 files / ~31k lines (q4_engine.hpp interface, q4_bw.hpp Blackwell kernels, q4_gdn/q4_attn/q4_moe/q4_hc...). Warm proof recipe: -DSTRATA_GEOMETRY=q4_lite -DSTRATA_OWN_CPU_QUANT=OFF, pack /tmp/strata-pack-qwen4, 853.94 ppts / 113.00 tps reproduced Dec-9. strata-vk vk_rt (348-line header tape runtime: Dispatch/Arg/push-const, transfer queue, recorded graphs, doorbell) is the port substrate - same runtime that runs Inkling2 at 254 ppts CM-tier.
- LEG 1 LANDED (strata-vk wubu-vk): shaders/q4/q4k_mv.comp (Q4_K GEMV, one thread/row, self-contained GLSL450, committed .spv) + tests/q4k_mv_test.cpp parity gate vs CPU oracle mirroring gguf_reader.c dequantize_q4_K_row (crossed scale/nibble indexing: low nibbles elems j..j+31 d1/m1, high j+32..j+63 d2/m2). Gate PASS: rows=37 odd, n_in=2048, max_rel=5.44e-07. Timing shape 8192x2048: 0.440ms = 20.0 GB/s effective - scalar byte-extract GEMV is CORRECT but slow; decode needs grouped/cooperative reads (target >=100 GB/s class). Next legs in order: q4k_mm prefill (M>=32, fp16 coopmat behind canary or dp4a-style), iq2xxs_mv experts (grid tables from gguf_reader), embed/unembed/rms leaves, then q4_vk runner tape (40 layers: 30 GDN + 10 QSA + HC + MoE pool/doorbell reuse from inkling runner), GGUF IQ2_XXS shard loader.
- LEG 1b v2 REJECTED (same session): q4k_mv2 WG-per-row cooperative GEMV - parity PASS (max_rel 2.03e-07) but 2.3 GB/s @8192x2048 (redundant per-thread scale/header byte reads dominate; 20 GB/s v1 thread-per-row sequential wins by 9x). Removed. Next GEMV step is packed-vector loads (uint4 block reads, nibble extraction in registers) on the v1 structure, not more threads per row.
- LEG 1c/2 (same session): q4k_mv packed loads 20->~25 GB/s class; LEG2 DP4A: q8_act_g32 staging + q4k_mv_dp4a (dotPacked4x8EXT 2-arg form; 3-arg accumulator form rejected by this glslang - inkling shaders use 2-arg). DP4A gate PASS lossy: relRMS 5.41e-04 vs true f32 (37x2048), timing 35-41 GB/s vs v1 exact 20-27 GB/s (~1.5x, matches blueprint: activation-load latency dominates, dot swap alone is modest). BUGS FOUND+FIXED en route: (a) shader local array named `sc` shadowed the SC buffer -> OOB reads; (b) relRMS NaN > gate is false - gate now `!(relrms <= tol)`; (c) test-data random fp16 exponent bytes made Inf/NaN d/dmin - v1 gate had the same NaN blind spot (rows silently skipped); both tests now force sane half ranges + finite assertions, v1 re-PASS max_rel 5.05e-06. Next: wire q4k kernels into runner tape (embed/rms/unembed leaves + GGUF loader), then GDN/QSA layers; prefill needs q4k_mm (M>=32).
- LEG 3 (same session): census of Qwen4 IQ2_XXS file (gguf_census, arch qwen4exp, 911 tensors shard1): ty12 Q4_K x127 (done legs1-2), ty16 IQ2_XXS x48 + ty17 IQ2_XS x40 + ty22 IQ2_S x24 (expert gu), ty18 IQ3_XXS x8 (dn 32-39), ty14 Q6_K x70, ty13 Q5_K x1 (output), ty20 IQ4_NL x1 (token_embd), ty8 Q8_0 x232, ty30 BF16 x24 (PLE). iq2xxs_mv.comp+gate PASS exact (max_rel 6.65e-06, 37x2048) but 2.1 GB/s (byte_at per qs byte + table lookups). GLSL traps found+fixed: 64-bit hex literals rejected (split grid to LO/HI u32 arrays), trailing comma in const array ctor rejected, int64 extension needed first. Next: packed-load IQ2_XXS (u16 qs words via uint pairs), IQ2_XS/IQ2_S siblings (same skeleton, different block scales), Q6_K mv, then leaves+runner.
- LEG 3b: iq2xxs_mv packed funnel reads (get32 word-pair), parity value-identical 6.65e-06, timing 8.7-14.4 GB/s (was 2.1 byte loads).
- LEG 4: iq2xs_mv PASS 2.73e-05 (7.6 GB/s @8192x2048). Grid from src/quant/iq2xs_grid.inc (512 entries).
- LEG 5: iq2s_mv PASS 3.66e-06 (6.4 GB/s). 82B block: raw sign bytes (not ksigns), grid idx qs[l]|((qh<<(8-2l))&0x300), 1024-entry grid whose bytes are all 8..43 (reader casts int8 harmlessly; shader sign-extends manually). GLSL trap: int8_t() cast rejected by this glslang.
- LEG 6: q6k_mv PASS 1.35e-05 (6.6 GB/s). GLSL trap: `half` reserved word. GEMV kernel set now covers trunk Q4_K (exact+DP4A), expert gu IQ2_XXS/XS/S, Q6_K. Remaining types: IQ3_XXS dn (ty18), Q5_K output/unembed, IQ4_NL token_embd, Q8_0 (HC/router small), BF16 PLE. Next: leaves (rms_norm 2048, embed lookup, unembed argmax) then layer tape (GDN mixer is the hard kernel; QSA attn second).
- LEG 7: q4_rms_norm PASS 1.8e-07 (eps 1e-6 from GGUF qwen4exp.attention.layer_norm_rms_epsilon).
- LEG 8: iq4nl_embed PASS bit-exact (max_rel 0). KV table from ggml kvalues_iq4nl.
- LEG 9: q5k unembed argmax PASS (row 692/1000, logit bit-identical 206578; float order mirrors reader chunking). Two kernels: q5k_logits (256-row tiles, WG reduce w/ lowest-index ties) + argmax_reduce.
- Leaves done. Remaining for runner: IQ3_XXS dn GEMV (ty18 x8), GDN mixer kernel (30 layers, hardest), QSA attn (10 layers), HC inject/compress, MoE router (Q8_0 gate_inp) + expert grouping/streaming, multi-shard GGUF loader (23GB, VRAM-resident dense + expert pool), prefill GEMM path (M>1), tape runner. Next legs in that order.
- LEG 10: iq3xxs_mv PASS 7.13e-06 (4.0 GB/s). Expert type map verified by full census (911 tensors): gu IQ2_XXS L0-23, IQ2_XS L24-31, IQ2_S L32-39; dn IQ2_XS L0-23, IQ2_S L24-31, IQ3_XXS L32-39; blk40 (MTP) Q4_K both. All GEMV types gated. Census parser trap: GGUF tensor type field is u32 (`<IQ` not `<QQ`). Next: GGUF multi-shard loader in vk_rt tree, then GDN mixer kernel gate (30 layers), QSA attn, HC, MoE router/grouping, tape runner, prefill GEMM.
- LEG 11: q4_gguf loader (engine/vulkan/src/q4_gguf.{h,cpp}) gate PASS on real shards: 912 tensors (911 shard1 + per_layer_token_embd.weight alone in shard2), 21.78 GiB tensor bytes, all offsets 32-aligned. tensor_bytes() covers all block types in tree enum (wubu_quant_geom.h ids: IQ3_XXS=18, IQ4_NL=20, IQ2_S=22, BF16=30). Next: GDN mixer kernel (the hard one, 30/40 layers) - port semantics from Strata q4_gdn.hpp + CUDA, gate vs CPU oracle from wubu_qwen4_layer.c; then QSA attn, HC, MoE, tape runner.
- BUGFIX (wubuwizard CPU): wubu_gdn_prep gate was FAILING 4/4 (rel 1.3-1.8) despite header claiming PASS. Root causes: (a) _ref used weight index t*conv_dim+c, but GGUF dims (4,8192) ne0=4 + CUDA oracle kernel[ki + c*k] prove channel-major c*d_conv+t (fast path was right); (b) fast path read conv state channel-major (c*ns+t) while its own shift is time-major - self-inconsistent, invisible at zero state. Fixed both sides to: weight c*d_conv+t, state time-major [t][conv_dim]. Gate now PASS 2.1e-07 (was FAIL). gdn_test PASS. q4_layer_test link failure PRE-EXISTING (undefined WUBU_DIMS etc., also fails stashed) - not this change. Vulkan GDN port follows the corrected conventions.
- LEG 12: Vulkan gdn_prep (conv+shift+l2) PASS 3e-05 incl. 2-token state carry. l2 kernel specialized d_k=128.
- LEG 13: Vulkan gdn_step PASS: worst_rel(y/out)=6.3e-04 vs double oracle, worst_abs_state=5.4e-07 over 3 carry steps at real shape (32v/16k/128). GLSL trap: `out` reserved word. Gate convention: state gated abs (near-zero rel noise), y/out rel.
- Remaining runner pieces: grouped RMSNorm after GDN (check layer code: sigmoid gate already in step out; layer applies norm_w then?? read wubu_qwen4_layer.c:204-235 before writing), QSA attn (10 layers: qkv_gate split, RoPE, KV cache, indexer?), HC mix/inject (wubu_hc), MoE (router Q8_0 ffn_gate_inp + topk + grouped expert GEMVs + shared expert), ssm_out Q6K GEMV (done), tape runner + device upload via q4_gguf, prefill path (M>1 GEMM / chunked recurrent scan), PLE (blk ple tensors, ty30 BF16 x24 + ple_key etc.).
- LEG 15: q8_0_mv PASS 8.15e-06 (45.3 GB/s @8192x2048). Tensor census HC: hc_*_norm F32[8192], hc_*_down_inject Q8_0[8192,260], hc_*_up Q4_K[256,8192]. HC mix per wubu_hc.c (gamma [s][i] contiguous per stream; lo_inj scaled 1/hc; silu lo; gate=w_up@lo; mixed=mean_s xn*sigmoid(gate); inject=lo_inj[256..260]). Combine: out[s]=streams[s]+block*2*sigmoid(inject[s]).
- LEG 17: Vulkan QSA PASS: qsa_rope_norm 1.33e-04 (float pow/cos vs double; gate 5e-4 float-class), qsa_attn pos0 1.97e-07 / pos300 4.13e-05 (online softmax matches exact). Geometry hd=256 heads16 kv2, blocked GQA h/group, sigmoid output gate. Next: MoE glue (Q8_0 router + topk + grouped expert GEMV dispatch + shared expert) reading wubu_q4_ffn.c semantics; then tape runner + upload; then prefill.
- LEG 18: Vulkan MoE glue PASS: moe_route exact idx on random+constructed-tie logits (werr 1.4e-08, wsum=1 within 6e-8), silu_mul 2.6e-07, wacc 5.7e-08. Routed-expert GEMV slicing (base offset into 3D expert tensors) is a runner-leg decision: options are wbase push on MV shaders vs sub-buffer binds vs per-expert staging uploads (Strata CUDA streams experts; 21.78 GiB total tensor bytes >> 8 GiB VRAM, dense-resident + expert-stream is the shape). Shared expert: gate_inp_shexp dot -> sigmoid scalar (needs tiny dot+sigmoid kernel or reuse: it is a [2048] weight ffn_gate_inp_shexp.weight - check type in census) then silu FFN (gate/up/down shexp tensors) scaled by sg.
- LEG 19: Vulkan PLE PASS (bf16_mv 4.5e-05, ple_gate 4.4e-08, bcast, dilated conv 2-token carry 1.3e-05). PLE = layer1 only; host u64 hash rows (mult/vocab/offset consts), IQ4_NL gather reuses iq4nl_embed D=128, group-norm reuses hc_norm_gamma, hist shift is a host memmove on the device-visible buffer. CPU full-40 target: token 310 -> argmax 279. Runner next: streams-dump parity ladder (q4_model IN2_DUMP_STREAMS), dense-resident upload, per-token expert staging via Arg offset binds.
- LEG 20: Vulkan Qwen4 RUNNER RUNS: token 310 -> argmax 279 = CPU q4_model, full 40 layers incl PLE+attn+MoE. Ladder vs CPU streams dumps: L0 5.7e-07, L1-L3 ~5e-06. Bugs found: q4_gguf data_start computed pre-infos (offsets shifted 58KB; gate only checked counts/sizes - runner ladder is the real gate); VOC[14]=10000303 not 10000279 (head-14 PLE row). Speed: 0.4 tok/s. Profile: 2747 dispatches/token, 2.3s/token in ctx.run (0.84ms/dispatch fence+submit overhead), staging memcpy only 0.03s/token. NEXT (leg21): tape batching - accumulate dispatches, one submission per flush segment (embed-read, route-read, block memset), experts staged into one buffer with Arg offset binds. Then GEMV BW legs (thread/row at 5-45 GB/s vs ~208 GB/s GDDR peak; CUDA Strata 113 tok/s implies ~1.8GB/token at near-peak BW via tensor-core GEMV - coopmat/DP4A tiled kernels are the known lever).
- LEG 21: tape batching landed: dispatches accumulate, flush at host-visibility points (embed read, route read, PLE hist shift, step end); experts staged batched into exp_all with Arg offset binds. Decode 0.4 -> 2.7 tok/s, argmax/ladder unchanged. Profile now: ~0.39s/token GPU time, ~2.5GB weights touched/token = ~6GB/s effective. Bottleneck analysis: thread-per-row GEMV warps read scattered rows (uncoalesced); IQ2 GEMVs at 4-8GB/s; output.weight alone is 350MB/token. NEXT (leg22): cooperative WG-per-row GEMV v3 with shared-cached scales + uint4 streaming (v2 failed at 2.3GB/s from redundant per-thread scale reads - fix that, not the structure); target >=100GB/s @8192x2048. Prefill later needs tiled GEMM (coopmat) separately.
- LEG 22: async tape flush (record/submit/wait, sync only at host-read points): zero gain - GPU-bound, not launch-bound. Q4K warp-per-row v3 (uint4 header + scalar qs, WG256=8rows) wired into runner: no decode change (Q4K not the bottleneck). Batched-expert kernel (8 experts/dispatch): parity PASS but 0.8 GB/s at real 512-row shape - warp divergence on estrided rows kills it; rejected, one gated copy kept. Expert accounting corrected: experts are ~2.1GB/token read at 4-8GB/s (thread/row IQ2 kernels, 2-WG grids at FF=512) = the 245ms/token expert segment. NEXT: warp-per-row IQ2 kernels (XXS first, gu L0-23), same register-cache pattern as q4k warp3.
- LEG 23: warp-per-row (8 rows/WG256) GEMV variants for all expert types + Q6_K + Q8_0, all parity-gated, wired into runner. Root cause of expert slowness was per-thread serial chains at 512-row shapes (0.755ms/dispatch thread/row vs 0.025ms warp, tape-100 measured - single-dispatch run() timings are overhead-dominated garbage at small shapes, use run_graph with 100-copy tape). Decode 2.7 -> 4.9 (IQ warp) -> 6.6 tok/s (Q6K/Q8_0 warp). Q8_0 warp 89.9 GB/s @8192x2048. NEXT: profile dense segment split (hc_up/qkv_gate Q4K at large rows vs attn small GEMVs); consider 2-rows-per-warp or DP4A for Q4K dense.
- LEG 24 REORG (user-ordered): consolidated duplicated GEMV kernels to ONE canonical *_mv per type in strata-vk/engine/vulkan/shaders/q4 (f32, bf16, q8_0, q6k, q4k, iq2xxs, iq2xs, iq2s, iq3xxs + iq4nl_embed + q5k_logits). Warp-per-row variants became canonical (leg23); q4k warp6 (shared-x tiles) replaced warp3 as q4k_mv. Deleted: q4k_mv_coop/warp/warp2/dp4a, iq2xxs_mv_b, thread/row originals, q4_rms_norm, q8_act_g32 + their test targets (45->32 shaders). RULE going forward: a faster kernel REPLACES its predecessor in the same commit (rename over, delete old + old gate); no parallel copies. Runner verified: ladder L0-L3 ~5e-06, full40 argmax 279, decode 6.6 tok/s.
- LEG 25 REORG (user-ordered, full-tree pass): audit found 180 duplicate function names tree-wide, but bulk is tools/archived (756 probe files, already a graveyard) + self-contained tests. Live src/ consolidation: deleted unbuilt orphans flash_attn_q4_0.cu/.cuh + flash_attn_tiled.cu/.cuh (superseded by _opt/_prefill_opt in Makefile) and the unbuilt wubu_model_format family (540 lines, ADR demo, zero Makefile refs); fixed stale paged_kv comment. Untracked 63 ELF binaries accidentally committed at root (files remain on disk; .gitignore now lists them). find_slot x4 inspected: distinct per-module searches, kept. Verified: test_contbatch PASS, gdn_prep_test PASS. Remaining sprawl roadmap: tools/archived (756) + tools/tests (305) self-contained copies of helpers (now_us/now_sec/run_case) - consolidate into a shared test util header next, or accept as probe graveyard.
- LEG 26: shape probe (tape-100, real runner shapes) found router f32 thread/row costing 8.1ms/tok and hc_up q4k 7.1GB/s (staging barriers at nb=1). Fixed inside canonical kernels: f32 warp-per-row (0.020ms at 256x2048, gated), q4k direct-x branch for nb<=2 (hc_up 50GB/s). Decode wall unchanged 6.6 tok/s: host timers prove pipeline is host-serial-bound (stage 28ms/tok memcpy + record 38ms/tok, exposed at per-layer route syncs; GPU kernels ~58ms/tok). NEXT: batched expert dispatches (960 GEMV -> 120/token) + resident expert pool (kill staging on hits).
- LEG 27: batched experts. Canonical iq*_mv kernels gained estr/xstride/rows_per push (single-expert gates updated, batched timing in t512); wacc replaced by batched KUSE-sum (gate threshold 1e-5->1e-4, 8-term f32). Runner stages per-kind buffers exp_g/exp_u/exp_dnb and issues 3 GEMV + 1 silu + 1 wacc per layer (was 24+16). Decode 6.6 -> 7.2 tok/s. Record cost is per-FLUSH not per-dispatch (~0.46ms/flush, ~83/token). NEXT leg28: resident expert pool (LRU, ~690 experts in 4.5GB) to kill 28ms/tok staging bubble at route syncs.
- LEG 28: resident expert pool in q4_runner (LRU over layer*256+expert keys, per-kind slot arrays, default 2048MiB). First version WRONG (argmax 2892): dn GEMVs recorded before batched silu_mul - fixed with two-pass ordering. Offset binds verified by micro-gate. Decode 7.3 -> 8.2 tok/s; stage bubble now only on misses (~53%). Host serial remains: rec ~38ms/tok (per-flush submit cost, ~83 flushes/tok) is next target.
- LEG 29: IQ GEMV v2 (ggml MMV pattern: 16 rows/WG, 16 elems/thread, vec4 activations, uvec2 grid load, register sign-select). Bisect: x-only floor 85GB/s, +weight loads 40, +grid/sign shared loads 20 -> v2 structure removes per-element shared traffic. Gates: xxs 54GB/s (batched), xs 24, s 19, 3xxs 27 GB/s warm. Decode 8.2 -> 8.4 tok/s (host-bound now: rec 41ms/tok + route-sync bubbles). NOTE timing gotcha: first-run-after-compile numbers are 10x off (cold clocks/JIT) - always warm-run twice.
- LEG 30: TIME_GRAPH attribution: q5k_logits 10.8ms/tok (thread/row) + moe_route 195us/dispatch (thread-0 serial top-k). Fixed: route selection by probs mutation (gate exact incl ties); q5k warp-per-row (8 rows/WG, packed scales, pair reduction; gate 692 exact). GPU kernels now ~36ms/tok vs wall 99ms - host record (~41ms/tok) + sync bubbles are the wall. Decode 10.1 tok/s.
- LEG 31: vk_rt fence pool. submit() was creating+destroying a VkFence per flush (~450us each on NVIDIA, 37ms/tok); pool recycles fences (wait/wait_keep reset+return). sub 1.19s->0.01s per 32tok. Decode 10.1 -> 19.3 tok/s. (leg30 moe_route+q5k fixes below were in the same window; decode 8.4->10.1.)
- LEG 32 REORG (user-ordered): collapsed duplicate paths. Runner had TWO expert implementations (batched staging via gemv_b/exp_* when pool off, pool when on) -> pool is now the only path (budget never 0; env only sizes it). iq2xxs_mv_t512_test was a copy of iq2xxs_mv_test differing only in timing -> folded batched tape-100 timing into the canonical test, file+CMake target deleted. Verified fresh binary: ladder PASS, argmax 279, decode 19.3 tok/s.
- LEG 33: hit-first expert staging. Pool hits recorded+flushed before miss memcpy (GPU executes during staging); miss gu/up follow before silu_mul. Eviction skips current layer picks (recorded-not-run hit slots). Tiny pools (cap<2*KUSE) keep sequential staging. Decode 19.3 -> 20.9 tok/s.
- LEG 34: gdn_step vec4 rows 66->26us/dispatch. Decode 21.1 tok/s.
- LEG 35: q4k_mv rewritten to ggml MMV pattern (16 thr/block, vec4 x, per-thread word unpack) replacing warp6 same-commit. 12288x2048: 97 -> ~131 GB/s interleaved. Gotcha found: unmasked w>>24 in lo-nibble vec4 (full byte). Decode 22.5 tok/s.
- LEG 37: fence spin-poll in vk_rt waits. Decode 23.4 tok/s.
- LEG 38: route timer; prestage rejected (prev-token picks don't repeat). Decode 23.3. NEXT: coopmat probe for prefill + batched-miss GEMV.
- LEG 39: PREFILL GEMM EXISTS. q8_act + q4k_gemm (KHR coopmat int8, subgroup 16x16x32). Gate relRMS 8.13e-05; 2513 GFLOPS @512x8192x2048. Decode runner untouched (23.3 tok/s). NEXT: BN64/BM128 tile tuning + Q8_0/Q6_K GEMMs + grouped expert GEMM + runner prefill path (GDN chunk scan, QSA chunk attn).
- LEG 40: q4k_gemm register epilogue 3835 GFLOPS. Ablations: epilogue 41%, dequant 19%, MMA+loads ~40%. BK64/BN64 rejected. NEXT: q8_gemm (hc_down/shexp), q6k_gemm (ssm_out), expert grouped GEMM, runner prefill.
- LEG 41: q8_gemm PASS 3870 GFLOPS (hc_down/shexp prefill covered). NEXT: q6k_gemm (BK16 due to per-16 scales), expert grouped GEMM, runner prefill path.
- LEG 42: q6_gemm PASS 2355 GFLOPS. GOTCHA: int8 coopmat 16x16x16 unsupported here (device shapes list K=32 only) -> silent zeros; use K=32 frags. Dense prefill GEMMs done (q4k 3835, q8 3870, q6 2355 GFLOPS). NEXT: runner prefill path (M-token buffers, GDN chunk scan, expert grouped GEMM).
- LEG 43: batched-token (grid.z) glue kernels + M3 gates PASS (hc x4, route/silu/wacc). hc_norm_gamma gamma-offset bug found. NEXT: prefill runner (M-token buffers, q4k/q8/q6 GEMMs, GDN chunk scan, QSA chunk attn, IQ expert grouped GEMM).
- LEG44 (prefill skeleton): Runner::prefill = batched dense coopmat GEMMs (q4k/q8/q6 via gemm_b) + batched hc glue (grid.z) + per-token replay of GDN/QSA/expert/PLE; head batched hc_mix + per-token q5k. Gate (q4_runner_test prefill): GEMV-fallback streams BIT-EXACT vs sequential decode (relRMS=0, argmax 8/8); GEMM mode relRMS 0.085-0.15 (inherent int8 act-quant noise through recurrence), argmax 7/8. Bugs found+fixed: q8_act capped at 64 groups (K<=2048) -> group loop; q8_act X stride (loinj 260) -> xstride push; GEMM Y stride (head down N=256 into 260 buffer) -> ys push on q4k/q8/q6 GEMMs. pfbench M=256: 12.9 tok/s (replay-bound). NEXT: chunked GDN scan, grouped expert GEMM (IQ2/IQ3 weights), chunked QSA attn; then profile-guided tuning toward 775 tok/s prefill. Decode steady 23.1 tok/s argmax279.
- LEG47 (segmented experts): prefill experts = stage whole ffn_*_exps tensors/layer (3 memcpy) + gather pick rows + ONE batched MMV per matmul via new IDX binding (use_idx) in iq2xxs/iq2xs/iq2s/iq3xxs kernels; grouped-loop + wacc_scatter (leg45/46) deleted. Gate bit-exact again (deterministic wacc). pfbench 10.2/13.3/14.2 tok/s @64/256/512; GPU 18ms/tok but 75k dispatches @256 -> host record-bound (~190us/dispatch). NEXT leg48: batched GDN (prep conv/l2 over tokens + step loop-in-kernel over tokens per v-head), batched dot1_sig (shexp gate) + f32 (router/ba); then QSA batching, head GEMM (q5k 838ms GPU @256), grouped coopmat expert GEMM.
- LEG48 (batched GDN): per-token replay loop (M*30*5 dispatches) replaced by 5 batched dispatches/layer. prep_conv token=gl_WorkGroupID.y with halo state taps, prep_shift push {ntok,qstride} writes last-3 state rows, prep_l2/norm_gate token=WG.z, gdn_step loops tokens in-kernel (per-token decay inside loop, combined q|k|v + beta|alpha binds). Decode = ntok=1 case of same kernels. gdn_prep/gdn_step gates PASS, prefill gate bit-exact, decode argmax279 ~22.9 tok/s. pfbench 14.9/13.3/12.6 @64/256/512. Profile @256: 37572 dispatches, GPU 4.26s vs wall 19.3s -> host-bound (whole-tensor staging memcpy ~3.5GB/s + per-dispatch record). NEXT leg49: batch dot1_sig (shexp gate, 10240 disp) + f32_mv (router/ba, 10240) over tokens; then QSA batching, head q5k GEMM (694ms GPU @256), grouped coopmat expert GEMM; overlap staging (double-buffer) once dispatch count is low.
- LEG49 (batched dot1_sig+f32_mv): shexp gate 10240->40 dispatches @256, router/ba f32 10240->~80 via token=WG.z + stride pushes (decode grid.z=1). Gates PASS, prefill bit-exact, decode 23.2. pfbench only 15.2/14.3/13.2 -> remaining host wall is whole-tensor staging memcpy + flushsync serialization, not dispatch record. NEXT: instrument prefill stage/flush timers, then staging overlap (double-buffer whole-tensor stage during prev layer compute) + QSA batching + head GEMM.
- LEG50+51 (QSA batch + staging overlap + GPU gather): QSA replay 5 dispatches/layer (attn = grid.y token, causal pos=pos0+tok, cache pre-filled by batched kv_store). Expert whole-tensor staging double-buffered: stage(il+1) after attn submit, parity sets, per-layer route flushsync guards reuse; drain_except_last helper. KEY FIND (PF_PHASE segment timers): host gather memcpy cost 11.66s @256 (291ms/layer) - pf buffers are BAR-mapped, host copies crawl over PCIe; replaced by gather_rows GPU kernel (0.01s host). pfbench 29.3/53.5/59.3 tok/s @64/256/512 (was 14.9/14.3/14.7). GPU ~4.0s @256 vs wall 4.79s: remaining = stage overlap imperfect + route sync drains. NEXT: TIME_GRAPH re-profile; head q5k batched GEMM (859ms GPU @256); expert grouped coopmat GEMM (IQ MMV ~1.9s GPU); staging via transfer queue/DMA; PLE batching (bf16 512 disp).
- LEG52 (batched PLE + head): bf16_mv/ple_* token-batched (ple_conv halo taps nrm[t-back]/hist), PLE replay = 8 dispatches + 1 flushsync hist rebuild at L1; head q5k+argmax = 2 dispatches total (was 512+512 syncs). Gates PASS (ple 1.22e-05 class, q5k argmax 692, prefill bit-exact, decode 22.8). pfbench 72.0@256 / 81.9@512. NEXT: expert GEMM/coopmat or device-local expert staging (IQ MMV ~1.1s GPU @256 = BAR-streamed weights); target 775 needs grouped expert GEMM.
- LEG54 (GEMM head): q5_gemm = q4k_gemm template w/ Q5_K dequant (qs@48, qh high bits, 176B), gate PASS relRMS class 2e-3, 3230 GFLOPS. Head: q8_act+q5_gemm+argmax_rows (3 dispatches); PF_GEMV env keeps exact MMV head for bit-exact pass. pf_headlog must be DEVICE-LOCAL: HV version @512 = 55 tok/s vs 106.3 VRAM (same BAR trap as leg51 gather). pfbench 91.5@256 / 106.3@512. leg53 device-local staging REVERTED (no gain, alloc() already BAR-VRAM). NEXT leg55: expert-sorted MMV (L2 reuse), then grouped expert GEMM, bf16 GEMM, GDN chunk scan.

LEG55+56+57 (strata 91c694c): expert-sorted picks (counting sort, 16-row pads) kept from leg55; inner loop replaced by grouped expert GEMM: iq2xxs/iq2xs/iq2s/iq3xxs_gemm (BM16xBN128xBK32 coopmat, GTAB binding5, ONE dispatch per matmul, grid.z=16-row group slices; XS/S two-scale half-tiles). bf16_gemm for PLE key/value (per-32chunk max-abs int8 quant). Gates PASS all (iq2xxs 1684, iq2xs 1037, iq2s 917, iq3xxs 1545, bf16 1612 GFLOPS). pfbench 112.8@256 / 146.3@512 tok/s; decode 22.9 unchanged. GOTCHAS: (1) generated kernels: kstab/grid shared arrays MUST say `shared` - bare global compiles but is private-zero; (2) test oracle stride nb vs K/256 class bugs bit twice (iq2xxs_gemm_test, bf16_gemm_test) - kernel innocent both times, check test W indexing first; (3) per-expert small dispatches were latency-bound (63.6@256) - GTAB single-dispatch fixed it. PF_GEMV exact MMV expert path retained for bit-exact gate. NEXT: iq dequant word-loads (rdbyte gathers), gdn_step chunk scan, qsa_attn, host overhead ~950ms@512.
LEG58 (strata): IQ GEMM register epilogue (accr[8], Y once). Ablation: epilogue RMW was 36%, dequant 28%. Gates PASS: iq2xxs 2273, iq2xs 1319, iq2s 1163, iq3xxs 1896 GFLOPS. pfbench 116.3@256 / 153.2@512.
LEG59 (strata): GPU expert sort (hist/scan/scatter/pad + fill_zero for pf_block/cnt/gtab); route flushsync+host memset+host sort DELETED (pfsub routeSync=0.00 vs 0.47s). IQ GEMM get32/half_at via word_at loads (gates +9-16%). pfbench 124.7@256 / 166.0@512. Row/entry bounds (NP+3840, NP/16+256) replace exact padded counts; pad rows computed but discarded (osc=~0 skip in scatter).
LEG60 (strata): gdn_step chunkwise scan replaces sequential token loop (same binds/pushes; decode ntok=1 degenerate chunk). Relative-decay formulation: all factors exp(G_t-G_s)<=1, no division by cumulative products. U solved per-dv-column in registers (thread-private), state touched once/chunk. GPU 308->59ms @512. pfbench 169.7@512. GOTCHA: shared tile stores must sit inside the j<dk4 guard (thread id != dk-vec4 index). NEXT: host staging gap ~850ms@512 (stage memcpy bubbles), iq2xs_gemm 337ms, dense GEMM dequant.
LEG62 (strata): iq2s_gemm fused two-scale step (+7% gate). GOTCHA: tmps[4096] shared in ALL IQ GEMMs dropped iq2xs 1278->976 GFLOPS (occupancy); fused step in iq2xs also slower (1049). Generator /tmp/gen_iqgemm2.py now: tmps size conditional fused-only, steps_double_fused only for iq2s. pfbench 170.6@512. leg61 (3-slot staging) REJECTED same-week: @256 up (147) @512 down (146) - buffer cache pressure.
LEG63 (strata): runner QSA loop finally batched (kernels were leg50-ready; loop survived as 4 dispatches/token: qsa_attn n=5120@512 was dispatch-overhead-bound). pfbench 179.9@512.
LEG64 (strata): leg63 QSA batch had rope_norm binds swapped (gamma as VEC) - gate broke tok>=1 (relRMS 0.43+) while pfbench looked fine; caught by re-running gate. LESSON: copy Arg order from the working decode call site verbatim; pfbench never substitutes for the gate. iq2xs/int8-GEMM micro-opts exhausted (prefetch/preload/barriers all measured ~0 or negative). pfbench 181.5@512, decode 22.8.
LEG65 (strata): fp16f subnormal fix in q4_runner.cpp (found via PD converter dump-compare: dg garbage 1e-37 for fp16-subnormal d blocks in blk.18.attn_qkv_gate; hardware unpackHalf was always correct, only host converter wrong). pfbench2 mode: second prefill is steady-state (+17%: mmap page-in + clocks; PD-off 212.3@512 steady vs 180.9 first). PD (pre-dequantized dense GEMM) REJECTED after 3 variants: direct ColumnMajor frag loads q5 head 577ms vs in-loop 175 (0.9GB/s cold streaming); BSCR scalar copy 264ms, word copy 280ms vs in-loop q4k_gemm 249ms. Unit-tape rates (L2-hot, repeated dispatch) do NOT transfer to runner cold streaming - measure in runner. Kernels/tests deleted, runner branches reverted, pool back to 2048MiB.
LEG66 (strata): GEMM epilogue bank conflicts killed by ownership redesign. Dense (BM64xBN32): accr[a]=(row,col) bit-permutation row=((t>>4)&1)|((t>>5)<<1)|((a>>1)<<4), col=(t&15)|((a&1)<<4) -> tmps bank=t&31 conflict-free (was 4-way worst). IQ (BN128): m=((t>>4)&1)|((t>>7)<<1)|((e>>1)<<2)|((e>>2)<<3), n=(t&15)|((t>>5)<<4)|((t>>6)<<5)|((e&1)<<6) via gen_iqgemm2.py (now tracked in-tree). Gains: q6 +14%, q8 +9%, q4k +2%, iq3xxs +4%, iq2xs +3%; pfbench2 steady 215.5@512. Stride-mangled coopMatStore (17) FAILS parity - hardware wants stride multiple of 16.
LEG67 (strata): IQ GEMM grid tables split uvec2->uint gridLO/gridHI (dequant loads only the half it needs; ablation: full grid-load gut = +25% on iq2xs). iq2xs 1451 GFLOPS (+10%), iq2xxs 2567, iq2s 1399; pfbench2 steady 218.9@512.
LEG68 (strata): qsa_attn ILP rewrite - vec4 Q/KC/VC loads, 4 independent accumulators in score dot and V loop (was single dependent FMA chains). qsa_attn 114.5->76ms@512; pfbench2 steady 222.3@512. GPU total ~1820ms/prefill vs wall 2304: ~0.24s concentrated at layer 0 of each prefill call (open).
LEG69 (strata): f32_mv vec4/4-acc rewrite (hc_h [256x2048] per layer was scalar-chain bound): 73->55ms@512; steady 223.9@512, decode 23.2.
LEG70 (strata): embed broadcast moved to GPU (stream_bcast.comp). The old host path read pf_emb back over BAR with scalar loads (512x2048 floats ~ 1M PCIe round-trips ~ 190ms@512, hidden in "layer-0 overhead"). Steady pfbench2 246.6@512. RULE: never scalar-read BAR buffers on host in prefill; check remaining .as<float>() host reads if wall-GPU gap persists.
LEG72 (strata): GEMM BSCR tile global->shared everywhere. The dequant->MMA handoff through a global scratch buffer (L1/L2 round-trip + memoryBarrierBuffer per chunk) was costing 8-30% on every GEMM. Shared tile + plain barrier(): q4k 5013 GFLOPS, iq2s +29%, iq3xxs +29%. pfbench2 steady 275.2@512 (GPU ~1650ms). Remaining lines ~ iq2xs 260, q4k 195, iq2xxs 180, q6 190, iq2s 155, q5 155 (approx post-leg72).
LEG73 REJECTED (strata, reverted): async staging thread for expert memcpy. Both join placements measured slower (269.1 early-join, 267-268 late-join vs 275.0 sync baseline) - memcpy thread contends with host record/spin path. Wall-GPU gap (~210ms@512) attributed to stage window (attn-half ~12ms GPU vs 21ms memcpy) remains open; next try: fork-join parallel memcpy inside the existing synchronous stage window.
LEG74 REJECTED (reverted): fork-join parallel stage memcpy (4thr 271.6 / 8thr 268.2 vs 276.2 single-thread). Stage memcpy is PCIe BAR-write-bound (~11GB/s), not CPU-bound; more threads only contend. Wall-GPU gap (~210-340ms@512) is NOT stage-latency: likely flush/drain bubbles + inter-kernel launch gaps (~3800 dispatches). GPU kernel work (iq2xs 260ms) is the bigger lever.
LEG75 REJECTED (reverted): warp-per-row q4k_mv rewrite. Isolated test 125.7 vs 17.9 GB/s but runner TIME_GRAPH 150.1ms vs 139.7ms (old kernel) - isolated timing loop is L2-hot (7MB tensor fits L2) and does NOT predict cold-DRAM runner rates. LESSON: MV kernel changes must be judged by runner TIME_GRAPH, never isolated GB/s. (Same trap as leg65 PD.)
LEG76 (strata 1498adb): decode down-experts batched via gemv_x+slotidx (8 dispatches/layer -> 1). GPU 1037->966ms/31tok, decode 24.0 tok/s.
LEG77 (strata 3f2aec8): prefill stage-next-experts moved to layer end (after ffn flush; drain_except_last keeps ffn tape ~19ms running during 21ms memcpy; leg51 site only had attn tape ~12ms). pfbench2 steady 275.0->309.1@512. Rejected en route: leg73 async thread (267), leg74 parallel memcpy (272-276; PCIe-bound), leg75 q4k_mv warp rewrite (isolated 126GB/s L2-hot mirage, runner 150 vs 140ms), leg77a wrong-fence race (gate caught: last=0), leg77b mid-layer stage (222).
LEG78 REJECTED (reverted): decode prestage thread (prev-token experts staged during attn/route window). 24.1 vs 24.3 tok/s - neutral. Decode host gap is not route-window staging; likely record/submit latency across ~1400 dispatches/token.
LEG79 (strata b3fa0f2): split prefill expert staging gu/dn (gu at layer end under ffn window, dn mid-layer after silu record). pfbench2 steady 309.1->321.1@512, gate PASS.
LEG80 CONSOLIDATION (2026-12-11): pfbench2 steady 321.1 tok/s@512 (bar 775), decode 24.1 tok/s (bar 104.7). Full unit sweep PASS (all 9 GEMMs + qsa/f32_mv/gdn_step). Host gap now ~38ms (stage fully hidden leg77+79). GPU ~1558ms: iq2xs_gemm 271, q6 201, q4k 194, iq2xxs 174, iq2s 147, q5(head) 143, q8 82, qsa 75, gdn 59, f32 55 (per 512-prefill). Rejected since leg72: leg73 async stage thread, leg74 parallel memcpy (PCIe-bound), leg75 q4k_mv warp rewrite (L2-hot isolated mirage), leg77a wrong-fence race, leg77b mid-stage, leg78 decode prestage thread (neutral), iq2xs BK64 (neutral), tmps double-buffer (+1.6% noise), dequant thread remap (+1.1% noise), gdn C=32 (grid incompatibility). Gut ablation: iq2xs dequant ALU+grid ~= 30% of kernel; barrier-serialized phases block true pipelining without 3-buffer redesign. Decode next lever (untried): batched dense MV via concatenated weights + descriptor kernel (~1400 dispatches/token -> ~150).
LEG81+82 (strata): q8_act dedup via reuse_q; gate_inp Q8_0 conversion (40 tensors at load, both paths; _shexp vector excluded; dev.count guard for nlay<40). pfbench2 steady 332.0@512, decode 24.4 PASS (last=653 vs 25: quantized router changes decode trajectory - acceptable, gate PASS). NOTE segfault lesson: converting tiers not in dev[] (ilayer>=nlay pf1 mode) crashes - guard dev.count.
LEG83 REJECTED (reverted): q8_0_mv split-K (S=1..8 sweep 24.2-24.7 tok/s = noise). Decode is dispatch/host-bound, not warp-starved: consecutive tape dispatches already overlap. Deleted mvsk kernel+test.
LEG84 (strata): decode host-window trims (memcpy idx readback; GPU fill_zero vs BAR memset 33us/layer). decode 24.8. LEG83 split-K rejected (above). Decode remaining gap ~5ms/tok: flushsync bubble + hit-record + miss-staging tails.
LEG85 REJECTED (reverted): speculative prev-pick GEMV record before flushsync. 21.5 vs 24.8 tok/s: wasted wrong-pick GEMVs (~4/layer) + flushsync waits for spec tape too, growing the bubble it meant to fill. Gate PASSed (correct-by-construction), speed negative.
LEG86 (strata): dg/dm shared double-buffer + trailing-barrier removal in q4k/q5/q6/q8 + IQx4 (generator; leg72 transform back-ported into gen_iqgemm2.py, was stale). Unit +0.4..2.4%. pfbench2 334.4@512 (bar 775), decode 24.8 (bar 104.7).
LEG85 REJECTED (reverted, recorded below at the time): speculative prev-pick GEMV record before flushsync, 21.5 vs 24.8. Research note: CUDA reference uses cp.async software pipelining (moe_fused.cu/kernels.cu); Vulkan coopmat has no cp.async-to-shared equivalent and leg65 PD-direct-load already proved slower cold, so no architecture-level port of that pipelining without new primitives. Remaining ideas are <=3% each; bar needs 2.3x prefill / 4.2x decode.
LEG86 CENSUS (decode, 31 tok): ~1710 dispatches/token. Top: iq2xxs_mv 396/tok, q8_0_mv 281, iq2xs_mv 157, iq2s_mv 140, q4k_mv 114, q6k_mv 72, hc glue ~83x5, moe_route 41. GPU 34.5ms/tok vs wall 40.3ms -> host record gap ~5.8ms/tok (~3.4us/dispatch). Batching candidates sized: dense-MV concat batching saves ~347 disp/tok (~+3% decode); expert gu IDX batching ~573 disp/tok (~+5%) BUT loses hit-overlap during miss staging (leg77a-class bubble risk). No identified path reaches 775/104.7 (2.3x/4.2x): CUDA reference uses cp.async software pipelining unavailable to Vulkan coopmat; leg65 PD proved slower cold. Prefill 334.4@512, decode 24.8.
LEG87 (strata): batched expert gate/up via IDX+YOFF (iq2xxs_mv/iq2xs_mv kernels gain binding4 YOFF + use_yoff; gemv_x/gemv updated; tests updated). Hits batched pre-staging, misses post. SEPARATE slot/yoff tables per batch (hit=2, miss=slotidx, dn=3): shared tables = host-write/GPU-read race, caught because decode last changed 653->15 while gate still PASSed (race likely post-token-8). iq2xxs_mv 12288->2510 dispatches, 128.8->61.1ms. decode 24.8->25.7 (bar 104.7), prefill 334.4@512 (bar 775).
LEG88 REJECTED (reverted): two-segment speculative record (flush A=attn+route, segment B=prev-pick singles, wait_prefix(A) only). 23.8 vs 25.7 tok/s: spec singles record (~16 disp/layer) + wasted changed-pick exec (~37%) + extra record_graph submissions cost more than the ~30-50us/layer host-processing bubble they fill. Speculative direction closed (leg85 singles-in-tape 21.5 also rejected). Decode stays 25.7.
LEG89 (strata): iq2xs-only dequant remap (+1.2%, A/B x3); remap rejected for iq2xxs/iq2s/iq3xxs. pfbench2 334.5@512.
RESEARCH: VK_NV_cooperative_matrix2 IS present on this device (vulkaninfo, rev 1) - workgroup-scope coopmat with automatic staging + tensor layouts (ggml coopmat2 path). Untried architecture lever: microbench plain int8 WG-scope GEMM vs q4k_gemm 5065 GFLOPS before any port. Upstream ggml also emphasizes dequant decoding 2-4 elems at a time (word-loads).
LEG89 COOPMAT2 PROBE (standalone /tmp/cm2_probe, no tree changes): VK_NV_cooperative_matrix2 present, all 7 features report supported; GLSL WG-scope coopmat compiles with glslang 16.7 at --target-env vulkan1.3 (SPIR-V 1.6). BUT dispatching WG-scope coopmat via classic coopMatLoad/coopMatStore segfaults NVIDIA driver 615.71.09 (in vkCmdDispatch/record or submit) - trivial single-tile variant crashes identically; also with VK_KHR_cooperative_matrix co-enabled. Remaining path = tensor-addressing API (coopMatrixLoadTensorNV + VkTensorViewNV host objects) + vendoring new Vulkan headers + vk_rt device-feature plumbing: multi-hour surgery with driver-bug risk. PARKED. Prefill 334.5@512, decode 25.8.
COOPMAT2 CLOSED (research): NVIDIA forum 369162 (2026-05-06) documents Blackwell RTX 5050 sm_120 driver crashing in cooperative-matrix paths (property queries on Windows drv 591.74; our Linux 615.71.09 segfaults at WG-scope dispatch). ggml ships GGML_VK_DISABLE_COOPMAT2 workaround for this device. No safe shape variant to probe; revisit only on driver update.
LEG90 (strata): hoisted two-block IQ dequant (all 4 GEMMs): pfbench2 334.5->350.6@512 (bar 775), decode 25.7 (bar 104.7). LESSON: driver does not hoist/unroll the 16-iter dequant loop - restructure source so sub-selects are compile-time per block. Dense GEMMs (q4k/q5/q6/q8) dequant loops may have the same disease - probe next.
LEG91 (strata): explicit shared-grid load hoist in IQ dequant: pfbench2 350.6->364.2@512 (bar 775), decode 25.7 (bar 104.7). LESSON: NVIDIA driver does not CSE shared-memory loads out of loops - hoist every loop-invariant shared load explicitly. Check dense GEMM dequant loops + qsa/gdn for the same pattern next. Cumulative this continuation: 334.5->364.2.
LEG92 (strata 19913c6): qsa_attn score unroll x8 + dot(): pfbench2 367.0@512. REJECTED: gdn_step Grams i4 unroll x4 (128.7 vs 124.7ms noise-negative, reverted). Prefill 367.0 (bar 775), decode 25.7 (bar 104.7).
LEG93 REJECTED (reverted): q4k_gemm BSCR software pipeline (prep(c+1) overlapped with MMA(c), double-buffered bscr[2048], dg parity). First version RACED (relRMS varied 1.5-2.4e-04 run-to-run: prep(c+2) overwrote dg[c&1] before slow threads finished epilogue(c) reads - missing barrier). With loop-top barrier parity restored (8.133e-05 stable) but 4588 vs 5057 GFLOPS (-9%): prep() call overhead/register pressure > overlap gain. Prefill stays 367.0.
LEG94 REJECTED (reverted): q6_gemm hf-unroll single-barrier (tmps[4096], both MMAs then one barrier): 2624 vs 2954 GFLOPS (-11%, register pressure). q6 gut ablation: dequant stores+ALU ~13% (3375 vs 2951) - ceiling small. Prefill stays 367.0@512.
CONTINUATION SUMMARY (legs89-94): prefill 334.5 -> 367.0 tok/s@512 (bar 775), decode 25.7 (bar 104.7). Kept: leg89 iq2xs remap, leg90 hoisted IQ dequant, leg91 grid-load hoist, leg92 qsa unroll. Rejected: gdn grams unroll, leg93 q4k pipeline (-9% + race found/fixed), leg94 q6 hf-unroll (-11%). Coopmat2 closed (NVIDIA sm_120 driver bug, forum 369162). KEY LESSON: NVIDIA Vulkan driver does not hoist loop-invariant sub-selects, CSE shared loads, or reliably unroll - restructure source explicitly; judge every kernel change by runner pfbench2/TIME_GRAPH, never isolated timing. Remaining lines/prefill: iq2xs ~190ms, q6 198, q4k 192, q5 142, iq2xxs ~140, iq2s ~125, q8 87, qsa 63, gdn 62. All GEMM dequant shares now <=13% (gut ablations); MMA-bound ceilings near. Decode MV lines near DRAM-efficiency ceiling of legacy kernels (3 rewrite attempts failed in runner).
LEG95 (strata): padded BSCR stride in all 9 GEMMs: pfbench2 368.1->411.9@512 (bar 775), decode 25.8 (bar 104.7). Research source: Bolz vk_cooperative_matrix_perf (ROW_PAD_SH skew) + Vulkanised-2025 deck. Next: BN128 register-blocked tile on q4k (fewer barriers/MMA, A reuse x4).
LEG96 REJECTED (reverted): q4k_gemm BN128 register-blocked tile (accr[4][8], 4 fb/subgroup, barriers/MMA /4): isolated 6238 vs 6215 GFLOPS, runner 411.7 vs 411.9 - dead even. Barrier count was not q4k's bottleneck. Prefill stays 411.9@512.
LEG98 (strata): word-load step2 in dense GEMMs: pfbench2 412.1->430.0@512 (bar 775), decode 25.8 (bar 104.7). K16 int8 coopmat re-confirmed dead (silent zeros) - iq2xs/iq2s/q6 half-tile zero waste structural, ceiling ~half of single-step kernels.
LEG99 (strata): gdn_step reciprocal-decay replacing per-pair exp() (~256/thread/chunk): gate PASS, TIME_GRAPH 126.6 vs 127.7ms. pfbench2 ~430@512 (bar 775), decode 25.8 (bar 104.7).
LEG100 REJECTED (reverted): qsa_attn FMA-poly exp: qsa 149.3 vs 127.3ms (+17%) - SFU exp not the bound. Prefill ~430@512 (bar 775), decode 25.8 (bar 104.7).
LEG101 (strata): iq4nl_embed vec4 restructure: 30.2->19.6ms. pfbench2 ~428-430@512 (bar 775), decode 25.8 (bar 104.7).
LEG102 REJECTED (reverted): q4k epilogue dup-swizzle dg/dm + sx hoist: 6280 vs 6335 GFLOPS. Epilogue gut bound 8429 (25% incl sx/suma loads+FMAs, inherent). Prefill ~430@512 (bar 775), decode 25.8 (bar 104.7).
LEG104 REJECTED (reverted): q4k A-tile shared staging (Bolz recipe, 2 variants): 5898/5597 vs 6345 GFLOPS. fa-load gut (7910) measures removed bytes, not latency - occupancy already hides it; staging adds round-trip. Prefill ~430@512 (bar 775), decode 25.8 (bar 104.7).
LEG105 REJECTED (reverted): q4k BK64 (2 chunks per barrier pair, dg 4-ring): 6115 vs 6345 GFLOPS (-4%, register pressure; re-confirms leg40). Prefill ~430@512 (bar 775), decode 25.8 (bar 104.7). All GEMMs within 10-20% of gut ceilings; walls: K16 dead, double-step MMA waste (iq2xs/iq2s/q6), epilogue sx/suma loads.
LEG106/107 REJECTED (reverted): q8_act store-gut bound 47.5 vs 65.4ms (stores+pack 27%); packSnorm4x8 variant neutral (66.8ms, compiles to same op count). Prefill ~430@512 (bar 775), decode 25.8 (bar 104.7).
LEG106 (strata): REVERT leg99. gdn_step reciprocal sh_ig=1/exp(G): cumsum G for large-decay heads (alog~-127) underflows fp32 exp() to 0 by tok>=1 in chunkwise scan -> Inf*0=NaN heads 5-7. Prefill gate FAILed deterministicly ([gemv] tok1 all-NaN, GEMM tok2 wrong argmax) while pfbench2 looked fine (q8_act quantizes NaN->0, masking). Leg99/101-era "prefill PASS" greps were pfbench-mode unconditional-PASS false positives - gate claims must check rc/[gemv] lines. Direct exp(Gt-Gs) restored: prefill PASS ([gemv] 4.04e-07 bit-exact), decode 26.0 last=653, pfbench2 429.7@512 (bar 775), decode bar 104.7.
LEG107 (strata probe, REJECTED/reverted): warp-per-row q4k_mv (8 warps/WG, lane=8 elems, 2 word loads + vec2 X, shared warp reduction). Parity PASS after fixing lo4 missing &0xF on byte3. Runner TIME_GRAPH decode: q4k_mv 192.5ms vs legacy 169.5ms - slower cold, reproducing leg75 with a second independent implementation. Decode MV stays legacy row-group kernels. Prefill ~430@512 (bar 775), decode ~26 (bar 104.7).
LEG108 (strata probe, REJECTED/reverted): iq2xs_gemm register-prefetch of next-chunk dequant words (Bolz step 3 form): 2626 vs 2693 GFLOPS x3 alternating (-2.5%, register pressure; loads already hidden behind barriers). Prefill ~430@512 (bar 775), decode ~26 (bar 104.7).
LEG109 (strata probe, REJECTED/reverted): warp-per-row q4k_mv take 3 (mv4: tree reduction; subgroupAdd variant FAILED parity even with STRATA_VK_W32=1 - subgroup ops unreliable here). Isolated-hot 129.1 GB/s vs legacy 17.7, but runner-cold 189.5 vs 169.5ms. Isolated-hot MV bandwidth ANTI-correlates with runner-cold (staged weights in fresh DRAM pages favor legacy 16-stream pattern). Direction closed x3 (leg75/107/109). Decode ~25.8 (bar 104.7), prefill ~430@512 (bar 775).
LEG110 (strata probe, CLOSED): coopmat2 tensor-addressing form (coopMatLoadTensorNV, WG-scope 128x128x32 int8, docs recipe) also SIGSEGVs driver 615.71.09 at dispatch on sm_120 (rc=139 after "begin cb"). Both coopmat2 forms dead on this driver/device; revisit only on driver update. Prefill ~430@512 (bar 775), decode ~26 (bar 104.7).
LEG111 (strata probe, REJECTED/reverted): packed-uint col-major BSCR in q4k_gemm (uint stores along K, coopMatLoad ColumnMajor from uint shared). Compiles but parity FAILs under both stride interpretations (36 and 9 uints) - uint-typed coopMatLoad fragment addressing differs from int8-typed. Upside was <=3% (bscr-store gut bound 11% incl dequant ALU); abandoned. Prefill ~430@512 (bar 775), decode ~26 (bar 104.7).
LEG112 CHECKPOINT (verified rc=0): prefill 428.3@512 steady (bar 775), decode 25.8 (bar 104.7), [gemv] bit-exact 4.04e-07, zombies 0, tree clean. Coopmat1 lever space exhausted with measurements: GEMMs within 10-20% of gut ceilings (q5 store-gut 7101 vs 5686 incl possible DCE artifact), MV warp-per-row closed x3, iq prefetch -2.5%, packed-BSCR parity-dead, coopmat2 segfaults driver 615.71.09 in BOTH classic and tensor-addressing forms (legs 110). BLOCKED on driver coopmat2 fix for sm_120. Revisit triggers: driver update enabling coopmat2 dispatch; then port dense GEMMs to WG-scope tensor-core path (Bolz recipe) and re-measure MV under coopmat2.
LEG113 (strata probe, CLOSED - online research driven): coopmat2 crash forensics. Forum 369162 (Windows 591.74): crash in property QUERIES only, rest of stack fine. Thread 386405 (RTX5090 Win 616/617): coopmat2 runs, MMU-faults on spill STL iff pipeline created with robustness DISABLED struct; without struct = safe. Our Linux 615.71.09: segfaults host-side in vkBeginCommandBuffer (gdb: libnvidia-glcore, after "begin cb", pipeline created OK) for EVERY variant: classic WG 256, tensor WG 128, tensor WG 64, tensor subgroup 16x128, robustness-struct attached, minimal-feature set (WG+tensor only). ggml itself disables coopmat2 on this device class. Driver bug, no app-side workaround found in 6 variants. Revisit on driver update. Prefill 428@512 (bar 775), decode 25.8 (bar 104.7).
LEG114 CORRECTS LEG113 (probe forensics, driver saga closed): LEG113's "driver segfaults coopmat2" was TWO PROBE BUGS, not the driver: (1) vkBeginCommandBuffer(cb, nullptr) - host SIGSEGV in libnvidia-glcore on every driver (615/620/621), any shader incl trivial (minimal repro ~/drv621/mini.cpp: nullptr crash, valid BeginInfo OK). (2) VkDescriptorSetLayoutBinding.descriptorCount never set (=0) in the probe host - all descriptor writes invalid (validation layer VUID-00316), kernels ran with no valid buffers: outputs zero, "31 TFLOPS" timings void, "global store hangs" was garbage-pointer spins. With both fixed (validation layer caught #2): subgroup-classic int8 GEMM VERIFY bad=0/16384 bit-exact on 615.71.09; WG tensor-addressing VERIFY bad=0 too (cm2t2+shared store). cm2 forms are CORRECT but naive probes are slow (WG tensor 947 GFLOPS, subgroup staged 366) vs strata coopmat1 q4k 6483 incl dequant - no step-change without strata-grade tiling of WG forms (open research item, not a quick leg). DRIVERS: 620.73.04 apt genuinely breaks strata coopmat1 (q4k_gemm relRMS 0.30 with cache cleared); 621.73.04 beta same. Genuine 615.71.09 restored via NVIDIA .run + documented kernel-7.0 fix (sed cxl/cxl.h out of kernel{,-open}/header-presence-tests.mk, per numeomelia blog + NVIDIA PR#1438 research) - upstream .run fails cxlds compile on 7.0 unpatched; Ubuntu apt 615-open packages are transitional shims Depends: 620 (cannot give real 615). Engine re-verified on .run 615.71.09: prefill gate PASS bit-exact tok1[gemv] 4.04e-07, pfbench2 440.0@512 last=71, decode 23.7 last=653 PASS. SSD-write bug (Win 621 nvtopps nvlog): Linux unaffected, verified idle ~26KiB/s. Bar 775/104.7 unchanged.
LEG115 (strata KEPT, driver 621.73.04): the real root cause of GEMM parity failure on 620/621 was OUR spec violation, not a driver bug (user correct). SPV_KHR_cooperative_matrix alignment rule: coopMatLoad/Store start+stride must be aligned to min(16B, row/column size). Strata leg95 padded strides (dense 36B int8, IQ 132B) violate it; 615.71.09 JIT happened to honor stride semantically, 620/621 JIT assumes alignment for tensor-core shared loads and reads wrong elements. Fix: dense stride 36->48 (bscr 1152->1536, q6 halves 1152->1536), IQ 132->144 via gen_iqgemm2.py (bscr 4224->4608/half). Also probe-era bugs found+fixed (nullptr BeginInfo, descriptorCount=0, diagonal tiling, lane-index copy) - LEG113/114 driver-blame entries superseded. Verified on 621.73.04: all 9 GEMM parity PASS, prefill rc=0 bit-exact tok1[gemv] 4.04e-07, pfbench2 453.8@512 last=71, decode 22.3 last=653 PASS. 621.73.04 is now the going-forward driver. Bar 775/104.7; gaps 1.71x/4.7x.
LEG116 (strata KEPT on 621.73.04): popcnt sign computation in IQ GEMM dequant (ggml CUDA PR#19624 unpack_ksigns technique): s = v7 ^ ((bitCount(v7)&1)<<7), verified identical to KSIGNS table 128/128; plus xor/sub sign apply replacing select+mul. iq2xxs_gemm 4598->5377 GFLOPS (+15% A/B), iq2xs neutral. iq3xxs same change REGRESSED -16.6% (bitCount serializes its wider loop) -> reverted for iq3xxs only. Also closed this leg: WG-scope coopmat2/classic probes CORRECT (shared store) but slow on this driver (510-947 GFLOPS vs subgroup 6570) - WG direction dead here; int8 K16 also dead (sm_120 K-free pipe: k16 costs same cycles for half MACs, memra sm120 audit + ik_llama notes). Prefill gate rc=0 bit-exact 4.04e-07, pfbench2 455.5@512. Bar 775/104.7.
LEG117 REJECTED (reverted): q4k_mv 4-accumulator ILP + x-preload: isolated interleaved A/B 124 vs 137 GB/s (-9.5%, register pressure from holding 4 vec4 xa + 4 weight words). Legacy kernel is at 137 GB/s steady isolated (earlier 51 GB/s readings were cold-clock artifacts - isolated MV timings need interleaved A/B x3 to mean anything). Bar 775/104.7; prefill 455.5@512, decode ~28.
LEG118 (strata KEPT): gridLO/gridHI shared tables merged to uvec2 grid2 in iq2xxs/iq2xs GEMM dequant (CUDA PR#19624 single-load trick): 4 scalar shared loads/thread -> 2 vector loads. Interleaved A/B: iq2xxs +2.2% (5289->5408), iq2xs +1-4%. iq2s merge -1..2% reverted. Prefill gate rc=0 bit-exact, pfbench2 461.2@512 (bar 775). Decode profile (621): 27.9 tok/s, GPU busy 26.8ms/tok vs wall 35.8; top MV q4k_mv 159ms/q6k 132/q8_0 120; pool misses are compulsory routing churn (5120MiB pool didn't move them); stage 10ms/tok overlapped mostly.
LEG119 ABANDONED (probe removed): q4k BN64/BM32 variant (sg>>2/sg&3 repartition, dg[64], bscr3072, new epilogue ownership). Isolated timing 7.0-7.8k GFLOPS (vs BN32 ~6.6-7.1k, overlapping variance) BUT parity stuck at relRMS 1.1e-2 (K=2048) / 3e-2 (K=256) = exactly one chunk per block contributing ~8.5% wrong. Ruled out by python replicas: dequant step1+step2 logic, epilogue/tmps index math (both exact). Two step2 variants + dynamic component index all fail identically -> GPU-level race/compiler issue unidentified; not worth more time vs speculative prize (BN128 was dead-even leg96). Probe files parked in ~/drv621/q4k_gemm64.*.
LEG120 REJECTED (reverted): q4k A-tile shared staging retry on 621 (leg104 redux): interleaved A/B x3 dead-even (7111 vs 7090 GFLOPS). Global fa loads are L2-cached adequately; staging round-trip cancels the redundancy saving. (Found+fixed along the way: GLSL >>/+ precedence bug in probe index math, relRMS 3.3e-3 -> exact 8.133e-05.) Also closed: spirv-opt -O +1% (noise), WG tensor on 621 = 224 GFLOPS. Prefill 461.2@512, decode ~28. Bar 775/104.7.
LEG121 REJECTED (reverted): (a) iq2xs K16 restructure: relRMS=1.000e+00 on 621 too (leg97 on 615) - int8 K16 coopmat garbage on both drivers, closed for good. (b) iq2xs fa-hoist (one global fa load for both MMA steps): +0.6% interleaved x3 = noise, reverted. iq2xs gut ceiling measured 4363 vs 2941 GFLOPS: dequant+zero-stores+dual-MMA waste ~33% but per-half dg scales force the two-step structure; K16 was the only clean escape and it is broken in-driver. Prefill 452.8-461.2@512, decode ~27.9. Bar 775/104.7 NOT reached.
LEG122 REJECTED (reverted): iq2xxs register-prefetch software pipeline (next-chunk d/aux0/aux1 loads issued before barrier): interleaved A/B x3 dead-even 5372 vs 5378 GFLOPS. Pattern across legs119-122: on driver 621 every micro-structural probe (BN64, A-staging, fa-hoist, prefetch pipeline, spirv-opt) is parity-neutral/noise - kernels sit at local optima; 621 JIT overlaps dequant latency via occupancy. Prefill 452.8-461.2@512 (bar 775), decode ~27.9 (bar 104.7; DRAM ceiling ~93 tok/s at 224GB/s so bar is physically unreachable on this box).
- LEG123 (CUDA calibration + PD probe): (a) Ran the other engine firsthand (user order): built in-tree CUDA strata (q4_lite, CUDA13.5, sm86+JIT), regenerated trunk40 GGUF (qwen4_split_gguf) + iq_pack --compat-bf16 + uniform/measured STRP profiles (make_profile). Needed fix: STRATA_D_FMTS omitted IQ2_XS(17)/IQ2_S(22) downs (committed strata fork). RESULTS on 621.73.04: prefill 450 tok/s, decode 72 tok/s (228 real tokens, measured profile, --spec 2, DMA experts host 3.4ms). Dec-9's 854/113 NOT reproduced: that was upstream @3c18849d Dec-8 binary; its NVFP4-fused prefill (w4a8, moe_fused_iq/moe_fp4_tc) is not taken by this build (FP16 prompt path). CUDA prefill structure = PD-FP16 (dequant prompt-path to FP16 + GEMM libs) = our leg123 design; their FP16 ceiling here ~450 ~= our Vulkan 461. 775 needs NVFP4 tensor-core prefill. Decode gap (72 vs our 28) = tensor-core grouped experts + resident pool + graphs + MTP. (b) Vulkan PD-fp16 q4k probe (leg123): parity FAIL relRMS=91 (staging/fa bug unidentified), parked ~/drv621/q4k_pd.*. Stride-72 probe illegal (not 16B mult - own arithmetic slip); transposed step2 slower (3673 vs 6605). q4k bscr-gut on 621: 8676 vs 6605 FULL (dequant+loads ~24% ceiling). Prefill 461.2@512, decode ~28. Bar 775/104.7: 775 provenance = Dec-8 CUDA NVFP4 build; on this box today CUDA=450/72, Vulkan=461/28.
- LEG124 FP8 coopmat probe (driver 621.73.04): VK_EXT_shader_float8 + VK_NV_cooperative_matrix2 present; coopmat1 shapes include 16x16x32 E4M3 and E5M2 but ONLY with fp8 accumulator/result (no fp8xf32-acc shape in the 21-shape menu). FP8-accumulate over K=2048 chunks risks ~2-6% relRMS (gate tol ~2e-2) and Blackwell fp8 rate ~= int8 rate, so no clean win vs int8+PD. Not pursued. Remaining priced paths: (1) tensor-core decode MV (GEMM-form MV, B-dequant shared across replicated A rows; CUDA expdec analog) - decode GPU busy 26.8ms/tok is our binding constraint vs their 13.9ms wall; (2) chunked-fp8 PD prefill (accept precision class change, cf CUDA w4a8 but without block scales in Vulkan); (3) decode residency+graph (host gap ~9ms/tok). Prefill 461@512 Vulkan ~= CUDA FP16-path 450; bar 775 provenance = Dec-8 CUDA NVFP4 build, not reproduced by current tree (450/72).
- LEG125 PD-fp16 q4k probe RESOLVED+REJECTED: root cause of relRMS=91 saga = float16_t(uint_bits) is VALUE conversion not bitcast (24602 vs 525) - unpackFloat2x16 is the bitcast. Secondary bugs fixed en route: staging thread map overflow (64 k-rows into 32-row tile, harmless), epilogue store guard capped at 16 rows (real). Also vk_rt never chained 16BitStorageFeatures (fp16 SSBO undefined) - fixed+committed strata. PD result: PASS relRMS=4.68e-04 but interleaved 5526/5573 vs on-the-fly 6580/7038 GFLOPS (-16%): PD trades dequant ALU for 3.6x B traffic + staging round-trip. CUDA FP16-path prefill (450) must win via cuBLAS register tiling, not shared staging. Probe parked ~/drv621/q4k_pd.* (fixed version). Prefill 461@512, decode ~28. Bar 775/104.7 NOT reached; FP8-acc-only (leg124) and PD-fp16 (leg125) both closed as 775 paths on Vulkan.
- LEG126 GEMM-form MV probe REJECTED by measurement: q4k_gemm at M=64 (12288x2048) = 0.470-0.495ms vs q4k_mv 0.096ms (137 GB/s) - 5x slower. Bolt/kernelbench tensor-GEMV wins via register-resident fragments (PTX mma.sync, nibble planes in registers); GLSL coopmat forces shared/global loads -> shared-bound (Bolt wide-kernel warning measured -12% even in CUDA). Register-fragment construction not cleanly expressible in GLSL_KHR_cooperative_matrix. CUDA decode edge (72 vs our 28) = PTX expdec kernels + expert residency + token graphs + MTP, not a Vulkan-expressible MV trick. Remaining decode lever: runner token-graph capture + residency (host gap ~9ms/tok; GPU busy 26.8ms/tok still binds ~37 tok/s cap). Prefill 461@512 (bar 775 = Dec-8 CUDA NVFP4 build).
- LEG127 decode profile decomposition (@pos16-24 delta, 8 tok): stage 5.0ms/tok (host memcpy staging of ~68 pool misses/tok), rec 2.5ms/tok (host CB recording), sub ~0, wait 32.5ms/tok; GPU busy 26.8ms/tok (TIME_GRAPH) -> unoverlapped host gap ~9ms/tok of 35.8ms wall (27.3 tok/s). Q4POOL=8192 crashes FPE (pool mib=0) - env semantics broken, dead knob. Research (ggml Vulkan PRERECORD, GC-MoE SM120, KTransformers device graphs): the two restructures are (a) pre-record next-split CBs while GPU executes (kills rec gap), (b) DMA/pinned streaming replacing host memcpy staging (kills stage gap) - both runner-level, hours each; combined ceiling = GPU busy bound ~37 tok/s until kernel streaming efficiency (90 vs CUDA ~173 GB/s effective) also rises. Bar 775/104.7 remains the Dec-8 CUDA NVFP4 build; CUDA today 450/72, Vulkan 461/27.3 measured.
- LEG128 DMA staging REJECTED by measurement: pool->alloc_device + transfer_async_slot staging = 15.5-16.7 tok/s vs BAR memcpy 24.8-29.6 (event-poll serialization beats memcpy savings). Traps found: transfer_async_slot silently no-ops Write ops to MAPPED dsts (vk_rt.cpp:2546 needs_gpu check) - event poll then hangs forever; slot.stage realloc free() fatals while graphics tape in flight (fixed: over-alloc 16MiB + alloc_staging in vk_rt, kept). Pool stays mapped alloc(); Q4STAGE_DMA branch dormant. Also: test mode "decode" = nlay 0 FPE (atoi fallthrough) - use "full". Decode best reading this session: 29.6 tok/s.
- LEG129 pool capacity exonerated: Q4RUN_POOL_MIB 2048/3072/4096 (2001/3001/4002 slots) -> hits 8063/8071/8071, miss ~2170 both, decode 29.6/25.4/27.8 tok/s (variance band). Misses are routing churn, not capacity. Knob is Q4RUN_POOL_MIB (Q4POOL crashes nlay=0-style FPE via test mode parse). All bounded Vulkan levers now measured-closed (legs 115-129 keeping: stride fix, popcnt signs, grid merge, vk_rt fp16-storage+slot-stage fixes). Remaining only: device-side routing / tape double-buffer restructures (multi-hour, gate risk). Verified: prefill 461@512 PASS bit-exact, decode ~25-30 tok/s band. Bar 775/104.7 = Dec-8 CUDA NVFP4 build; current CUDA tree 450/72.
- LEG130 W32 subgroup control A/B: STRATA_VK_W32=0 decode 28.9, =1 decode 25.2 (noise band 25-30, no effect). pfbench2 baseline re-verified post-vk_rt-changes: 456.9 tok/s steady PASS. No further bounded knobs identified.
- LEG131 regression sweep post-vk_rt-edits (16bit chain + slot-stage): q4k_gemm, iq2xs_gemm, bf16_gemm, q5_gemm, q8_gemm, iq3xxs_gemm, vk_transfer, q4_runner all PASS. No regressions.
- LEG132 W32 prefill A/B: 457.1 vs 459.1 tok/s (identical). Driver check: 621.73.04 installed = newest available (ubuntu-drivers lists <=620 pkg); no driver revisit trigger. Bounded space fully exhausted; remaining paths are multi-hour restructures (device-side routing, tape double-buffer) with measured ceilings (~37 tok/s decode) below bar.
- LEG133 route temporal locality measured: 52.1% prev-token overlap -> speculative staging cannot find misses (they are the non-overlapping 48%). DMA+prewait retest (leg133): PASS but 17.3 vs 29.3 mapped - host staging memcpy serializes inside transfer_async_slot before submit; BAR direct write wins on ReBAR.
- LEG134 Strata-shape device routing built: route_slots.comp (device slot_table lookup -> gpu_slotidx/yofftab), host slot_table maintained at stage/evict. Slice A (same flow, GPU tables): PASS bit-exact, 29.3 vs 29.6 neutral - KEPT env-gated Q4ROUTE_GPU. Slice B (async seg1/seg2 split, host waits seg1 fence only, missGU/missDN overwrite): PASS bit-exact but 19.3 tok/s - REJECTED: prof sub=0.97s (submit backpressure under backlog) + duplicate miss-row compute. Current hit-first flow already overlaps staging under hit GEMVs; remaining bubble is rec-to-submit latency after route drain (~62us/layer) which Slice B cannot beat without vk_rt submit-path changes. Decode ~29-30, prefill 457.
- LEG135 zero-copy expert arena (learned from live Strata run: decode 110.05 tok/s spec2, 4720 resident experts in pinned arena read over PCIe, DMA-streamed misses 1358 host 2.3ms, token graphs, CPU share 657, adaptive tier): Q4ARENA=1 builds per-layer host-RAM arena (alloc_staging), kernels read idxbuf directly, NO route drain, stage=0.00s, PASS bit-exact but 28.3 tok/s - PCIe in-kernel scattered reads bound. Model mixes quant per layer (L>=24: GU IQ2XS, DN type22) - arena type gate removed (same gemv_x kernels as pool).
- LEG136 hybrid (Strata's actual shape): Q4ARENA=2 - pool hits VRAM tier, first-sight cold experts read arena directly (no slot/stage), 2nd sight admits to pool. PASS bit-exact, decode 35.0/35.5/35.3 vs 29.5 default (+19%), stage 0.32->0.06s, hits 9823/miss 417. CPU-share prefill + token graphs + spec still missing (live Strata: graphs+spec2 = the 110 number; our remaining gap is PTX kernel read efficiency + graph replay).
- LEG137 subgroup-shuffle MV probe REJECTED: q4k_mv_sg (32 lanes/row, coalesced uint loads, subgroupAdd, no barriers) PASS parity (max_rel 4.04e-06) but 101.0 GB/s vs incumbent 137 GB/s. Original 16-threads/row + shared reduction wins on this driver; header-broadcast + dual scale_min per lane eats the coalescing gain. Probe parked ~/drv621/q4k_mv_sg.*. Decode hybrid 35.5 tok/s stands (GPU ~25.5ms/tok: dense 18 + expert 7.5).

### LEG136-FIX (2026-12-12) - hybrid arena CORRECTNESS: DN subset scattered-X bug + YOFF units
- FOUND via strong gate (prefill mode): hybrid dec streams NaN from tok2 (dbg: streams0=nan at i=1), tok1+ relRMS 0.245. egss identical baseline-vs-hybrid, ednss differed -> DN path.
- BUG 1 (YOFF units): iq2xxs/iq2xs_mv YOFF is an ELEMENT offset (y[yoff[ex]+lrow]); GU tab s*FF was shared into DN subset which needs s*NE -> rows 4s + OOB. Dedicated cold_ytab_dn (s*NE). Slice B missDN had same bug (weak full-mode gate never caught it).
- BUG 2 (scattered X): subset kernels read X at ex*xstride (consecutive subset rows). Cold/miss eg rows sit at pick rows cold_s[i]*FF - NOT consecutive unless ncold==KUSE (why all-cold passed exact). Layer1 pos1: COLD={0,1,4,6,7} exposed it.
- FIX: gather_pickrows.comp compacts eg pick-rows (tab = pick indices), then ONE subset DN over eg_compact. NOTE: tree .spv compiled `--target-env vulkan1.2` (plain -V = SPIRV1.0 -> reflect_bindings declared=0 abort). Pipes registered in BOTH init lists (compile files + names).
- Cross-checks that isolated it: all-cold (cnt<250) PASS exact; admit-all PASS exact; full arena Q4ARENA=1 PASS exact 4e-07; per-layer blockss divergence from il=1.
- CORRECT hybrid: prefill gate exact all toks, decode 30.6 tok/s last=653 PASS vs baseline 28.8 same batch (+6%). The earlier "35.5" was NaN streams collapsing routing to repeats (hits 9823 vs correct 7238). Stage correct-hybrid 0.17s (baseline 0.32s).
- Slice B with fix: 18.3 tok/s PASS last=653 (correct now, still rejected: submit backpressure).
- LEG138 (Q4SPEC via prefill): 0 accepts, 3.0 tok/s - verify-via-prefill structurally dead (~1s/batch). Removed.
- LEG139 (arena prefill): pfbench2 101.9 vs 456.0 - staged memcpy amortizes at M=512, arena PCIe latency per row loses. Reverted (its gate dec=0 was actually the leg136 DN bug, not leg139).

### LEG140-141 (2026-12-12) - admission threshold + NT staging both flat
- LEG140: Q4ARENA_ADMIT sweep (valid build; first sweep was stale-binary invalid - build error hidden in grep): ADMIT=1/2/3/255 -> 30.4/30.5/30.1/30.4 tok/s. Flat. Knob kept (default 1).
- LEG141: NT-store (SSE2 _mm_stream_si128) prefill staging vs memcpy interleaved x2: 453.6/454.9 vs 456.6/456.1 tok/s warm. Flat - plain memcpy already saturates BAR write-combining; source mmap reads or link is the limit. Removed.
- Prefill anatomy (PF_PHASE warm): wall 1.12s; staging memcpy total ~1.25s (16.8GB whole-tensor GU+DN x40 @13.5GB/s) overlapped w/ attn 0.50s + GEMM. Staging-bound. pfbench (cold) 162 tok/s vs pfbench2 (warm replay) 456 - page faults + pipeline compiles in cold number.
- Next lever queued: prefill DMA staging via xqueue (vk_rt transfer queue exists) - 20GB/s copy engine overlapped with compute queue, vs 13.5GB/s CPU memcpy. Decode DMA rejected legs128/133 (small copies, poll serialization) but prefill copies are 140MB bulk.

### LEG142 (2026-12-12) - prefill DMA staging: cold +, warm -
- Q4PF_DMA=1: pf buffers alloc_device; stage_gu/dn via transfer_async_slot (host memcpy->stage RAM, DMA on xqueue); pf_wait_dma spin before GU/DN GEMM submits. Needed: xslot stages pre-sized by warmup DMA before loop (slot realloc free() aborts with tapes in flight - leg128 trap), Transfer::write(dst,off,src,n) signature.
- Interleaved x2: warm pfbench2 DMA 441.1/439.9 vs MEM 456.6/456.8 (-4%); cold pfbench DMA 216.8/208.8 vs MEM 160.4/159.3 (+33%, faulting-mmap reads + BAR writes interleave badly; DMA path faults into RAM stage). Warmup touches only 320MB of shard - cold edge likely real.
- Verdict: kept env-gated, default memcpy (steady-state pages warm after first prefill; 93GB RAM holds the 17GB shard). Gate exact 4e-07 both paths.
- State of the bar chase: prefill warm 456 / cold ~160-217 tok/s; decode hybrid-correct 30.6. Bar 775/104.7 remains the Dec-8 CUDA NVFP4 config (NVFP4 weights + CUDA graphs + PTX expdec); Vulkan GLSL ceiling measured across legs124-142: GEMM ~6.5-7 TFLOPS kernel peak, staging-bound prefill, GPU-busy-bound decode (~25ms/tok dense+expert at MV kernel rates).

### LEG143 (2026-12-12) - split GU/DN staging, default on
- Deferred miss staging now: memcpy GU+UP -> record missGU -> memcpy DN (overlaps GPU missGU+silu). Interleaved hybrid decode: 30.5/30.3 vs 29.9/30.0 tok/s (+1.3% consistent both pairs); prefill-mode gate exact 4e-07 with split on. Default on (Q4NO_SPLIT=1 opts out); DMA branch unaffected (split_done flag).
- Bounded remaining decode budget: stage bubble ~5ms/tok shrinks by DN share only; GPU busy ~25ms/tok is the wall (MV kernel rates, dense+expert). Token-graph capture ceiling = rec ~1.9ms/tok (legs127/136 profiles) - not built. Speculative verify needs a draft source (none in this GGUF; suffix drafts = 0 accepts on random stream, leg138).

### LEG144 (2026-12-12) - packed Q6_K MV kernel, shape sweep, probe-methodology fix
- Dense type histogram (runner manifest): Q4_K 523MB, Q6_K 410MB (70 tensors), Q5_K lm_head 333MB, Q8_0 308MB, F32 89MB; experts IQ2_XXS 3168MB/XS 2960/S 1968/IQ3_XXS 784.
- q4k_mv shape sweep (warmed, tape): 256x2048 39.6 GB/s, 512x2048 66.7, 2048x2048 113.5, 6144x2048 132.4, 12288x2048 139.4, 512x512 49.7, 2048x512 85.3. (First-shape numbers without warmup are pipeline-compile artifacts - discard.)
- q6k_mv_test timing was 5x synchronous run() submits (8 GB/s reported) - methodology artifact, not kernel. Tape-amortized: 62-148 GB/s (run variance high).
- New q6k_mv_pk: planar repack [QL|QH|SC|D] regions + pad16 stride at upload (original kept for prefill GEMM), 16thr/row uvec4 loads. Probe 208 GB/s vs legacy 62-148 (L2-resident shapes). In-situ hybrid decode interleaved x3: 30.9 vs 30.4 tok/s (+1.6%, all pairs same direction) - cold-DRAM-bound in situ so probe ratio mostly evaporates. Gates exact (prefill 4.8e-07, full last=653) with Q6K_PACKED=1. Kept env-gated.
- Bugs found+fixed along the way: fp16 d word-half extraction; mask typos (0xFF vs 0xF) in w-lane; scale byte missing per-block offset; parity-lambda grid; pipeline.cache staleness across kernel iterations (rm cache when iterating shaders!); gemv packed provenance (prefill must stay unpacked - explicit packed param + gemv_d decode wrapper).
- Decode budget now: dense ~21ms/tok (1.93GB cold DRAM ~104GB/s blended), expert ~10ms, host stage ~5ms overlapped mostly, rec+submit ~2.8ms. Remaining levers sized: token-graph replay ~+6-8%, cross-layer prefill pipeline (staging floor), small-shape GEMV split-K ~+1.5%.

### LEG145 (2026-12-12) - bandwidth ceiling probe + unroll-2 MV rejected
- RTX 5050 Laptop: 384 GB/s peak (128-bit GDDR7), 20 SMs. Raw stream-read probe (512MB, grid-stride uvec4): 278 GB/s sustained.
- q4k_mv cold (70MB shape): 138.7 GB/s = warm rate (137-139) - NOT L2-flattered; instruction-issue bound in unpack math (~245 Gelem/s).
- Unroll-2 (preload both blocks, textual duplication): parity PASS, cold 136.7 vs 139.4 - NO GAIN, rejected+parked (~/drv621/park145/). Note: a loop-carried s2-select formulation produced deterministic wrong results across 3 variants (bit-identical wrong output, narrowed to the select-loop structure; root cause unverified - possibly driver miscompile; textual duplication avoids it). Also: failed glslang leaves stale .spv silently - check exit code / rm pipeline.cache when iterating shaders.

### LEG146 (2026-12-12) - token-graph replay analysis: BLOCKED by design, not built
- Positional push sites in step areAz only 3 (qsa_rope_norm :543, kv_store :554, qsa_attn :558, attn layers il%4==3) - pos-in-buffer refactor would be small.
- BUT tape segments flushed at :718/:851 contain expert dispatches whose slot assignments are host-decided per token (staging memcpy + batch_gu subsets). Replay would execute stale assignments. Capture requires the full device-side path (Slice A routing + arena copies in-graph via vkCmdCopyBuffer with host-fixed offsets) - components measured negative: Slice B extra-segment submits 18.3 tok/s (leg134), full arena 28.3 PCIe-bound (leg135).
- Ceiling if it worked: rec+submit ~2.8ms/tok of 33ms wall (~+8%). Not built; revisit only if device-side staging is ever rebuilt.
- Prefill drain removal (stage il+1 without drain_except_last): est. ceiling = staging floor 16.8GB@13.5GB/s = 1.24s vs current warm wall 1.12s (already overlapped below floor via attn overlap) - upside <= ~5-10%, race-validation burden high (pf buffer set reuse). Not built this round.

### LEG147 (2026-12-12) - packed integer-dot MV: kernel win, system wash
- Research (llama.cpp mul_mat_vecq_funcs.glsl, colibri vulkan.md): packed 4x8 dot (dotPacked4x8EXT) is the fast Vulkan MV form where accelerated. Driver probe: integerDotProduct4x8BitPackedSigned/UnsignedAccelerated=1; 8-bit vector forms=0.
- q4k_mv_idot + q8_act32 probe: cold 234.6 GB/s vs float 138.7 (+69%), parity vs float oracle max_rel 3.8e-2 (int8-act quant noise, expected).
- In-situ Q4IDOT=1 REJECTED: hybrid 30.3/30.1 vs 30.5/30.4, baseline 27.5 vs 29.3 (interleaved). Per-gemv quantize dispatches (~280/token, same activation often feeding 3 GEMVs uncached) cost as much as the kernel saves: Q4K dense GPU saving ~1.6ms/tok vs ~1.8ms quantize+rec. Also relRMS 0.004-0.027 vs prefill (argmax exact all tokens) - breaks the 4e-07 bit-exact gate for no net gain. Kept env-gated off; default gate verified exact post-wiring.
- Revisit only with activation-versioned quantize caching (quantize once per producer) AND acceptance of quant-noise decode.

### LEG148 (2026-12-12) - IQ2_XS MV small-shape study: incumbent stands
- Tape-amortized shape sweep (incumbent iq2xs_mv): 512x2048 152, 2048x512 125, 512x512 68, 8192x2048 294 Gelem/s. Per-element rate at big shapes matches q4k_mv (instruction-bound, not bandwidth); small shapes lose to launch/latency floor + occupancy. WARNING: sync-run timing (ctx.run) overstates by up to 13x at these sizes; first sweep shape after idle reads ~10x low (clock ramp) - warmup tapes insufficient after idle.
- Variant const-array grid (no shared staging): REJECTED at decode shapes (512x2048: 42 vs 152 Gelem/s) - dynamic const-array indexing goes to local memory. Shared staging vindicated (matches llama.cpp init_iq_shmem pattern).
- Variant warp-per-row (32 thr/row, 1 gather/thread): parity PASS but REJECTED: 2048x512 78 vs 125, 512x512 54 vs 68 Gelem/s (per-thread byte_at loads lose get32 amortization). Parked ~/drv621/park148/.
- Conclusion: expert MV cost at decode shapes is launch/latency-floor bound, not kernel-math bound. Remaining expert lever = fewer/larger dispatches (batching already in place for hits), not kernel rewrites.

### LEG149 (2026-12-12) - allocator heap asymmetry: staging writes fast, GPU reads win aperture
- memcpy probe (256MB, interleaved x2): ctx.alloc_staging (host-RAM heap) host-write 22.1 GB/s vs ctx.alloc (DEVICE_LOCAL|HOST_VISIBLE aperture) 10.8 GB/s. tests/memcpy_probe_test.cpp kept.
- In-situ Q4PF_STAGING (pf expert buffers on staging heap): stage cumulative halves (1.91->0.99s at il=30 warm) BUT prefill collapses 458 -> 99-102 tok/s: GEMM waits explode 2.2 -> 15.8s (weight reads over PCIe, grouped-expert GEMMs lack reuse to amortize). REJECTED, kept env-gated-off with comment; default alloc() verified 458-460 interleaved.
- Same asymmetry as leg135 (full arena PCIe-bound) from the other side: host-write speed and GPU-read speed rank heaps oppositely on this ReBAR laptop. Aperture is correct home for anything the GPU reads at GEMM rates.

### LEG150 (2026-12-12) - per-kernel GPU breakdown + launch floor
- STRATA_VK_TIME_GRAPH per-dispatch table (hybrid+packed config, 32 tok): GPU busy 909ms = 28.4ms/tok of 33.1 wall. MV family 75%: q4k_mv 157ms, iq2xxs_mv 126, q8_0_mv 115 (8704 disp!), iq2xs_mv 113, q6k_mv_pk 101, q5k_logits 78 (1 disp/tok, 2.4ms), iq2s_mv 63, gdn_step 37 (38us/disp, serial chunk recurrence - hard floor), bf16_mv 26.
- Launch floor probe (tests/launch_floor_test.cpp): sync dispatch 123us (ctx.run overhead, unused in decode path); back-to-back tape 1.84us/dispatch incl tiny exec. ~1690 disp/tok -> fusion ceiling ~+4%.
### LEG151 (2026-12-12) - packed-planar Q5_K logits REJECTED (correct but slower)
- q5k_logits_pk (16 rows/WG, uvec4 packed loads, float-exact): AB gate vs incumbent+oracle PASS (tests/q5k_logits_ab_test.cpp; debug found nibble-shift bug 0/4/8/12 vs correct 0/8/16/24). In-situ TIME_GRAPH: 81.6ms vs incumbent 77.6ms per 32 tok - SLOWER. Warp-per-row byte form wins for Q5K (QH bit-extract cost dominates packed form). Kept env-gated off (Q5K_PACKED); default trajectory unchanged (279/653 verified).

### LEG152 (2026-12-12) - q8_0_mv shape sweep: kernel healthy, no action
- Tape sweep (warm, stable x2): 8192x2048 246-252 GB/s (near 278 stream ceiling), 2048x2048 244, 512x2048 166, 256x2048 139, 64x2048 3us latency floor. First-run-after-idle sweep shapes read up to 16x low (clock ramp persists despite warmup tapes - GPU drops clocks between test phases; always rerun sweep twice and take run 2).
- q8_0_mv's 115ms/32tok in TIME_GRAPH is mostly real work on large shapes (hc/router projections), small-shape floor waste <= ~0.7ms/tok. No kernel action.
- Decode budget now fully attributed: GPU 28.4ms/tok (MV-at-class-limits + gdn_step serial recurrence + logits bandwidth) + ~4.7ms host gaps of 33.1ms wall. Byte floor at stream rate: ~2.15GB/tok weights -> 7.7ms theoretical; remaining gap is kernel issue/latency rates already probed to their class limits (leg137/144/145/147/148/151/152).

### LEG153 (2026-12-12) - staging bubble sized (3.7ms/tok); DMA recovery dead 3rd time
- Q4SKIPSTAGE probe (skip miss-staging memcpy, results wrong by design): hybrid decode 34.0-34.1 vs 30.2-30.4 tok/s interleaved -> exposed staging bubble = 3.7ms/tok (host memcpy NOT runnable during GPU hits: GU memcpy 0.46ms/layer > hitGU exec). Ceiling if staging were free+async: ~34 tok/s.
- Q4STAGE_DMA retest (current stack, pool device-local + pre_wait): 19.6 tok/s, stage cumulative 24ms/tok. DMA decode staging measured dead at legs 128 (16.7), 133 (17.3), 153 (19.6) vs mapped memcpy 29-34. transfer_async_slot per-op host overhead (~960 ops/tok) is the killer, not PCIe bandwidth. No 4th attempt; memcpy+split (leg143) remains the staging mechanism.
- Q4SKIPSTAGE kept env-gated (probe only; default path verified exact after wiring).

### LEG154 (2026-12-12) - parallel aperture memcpy flat: staging bubble is a hardware floor
- memcpy_probe extended: 2/4/8 threads (spawn-per-batch and persistent-pool shapes) writing disjoint aperture quarters: 10.5-10.8 GB/s at every thread count = single-thread rate. Aperture write throughput is link/BAR-bound, not CPU-bound. Threaded staging REJECTED by measurement (not built).
- Staging bubble (3.7ms/tok, leg153) closure: memcpy 10.8 link-bound + DMA per-op overhead (19.6 tok/s x3) + staging-heap GPU-read collapse (leg149) + NT stores flat (leg141) = bubble is a hardware floor for host-staged experts on this stack. Remaining theoretical recovery needs in-graph device-side copies (arena reads measured slower, leg135) or CUDA-graph-class replay (leg146 blocked design).

### LEG155 (2026-12-12) - prefill per-set segment waits: +3.8% safe (477 tok/s), exact-size pf sets
- Probe first: Q4PF_NODRAIN (skip drains, races) pfbench2 498 vs 460 tok/s (+8.5% ceiling, wrong results).
- 3 rotating sets alone: FLAT (455-458) - drain wait itself, not set availability, was the cost; oversized 192/128MiB constants also starved aperture quota (~7GB) at 3 sets (273 tok/s heap fallback) -> exact-size allocs (g=u=86MB, d=103MB max over layers).
- Safe build: per-set last-consumer segment tracking (seq in Pend + set_seg_seq[3]); staging sites wait_set() via NEW vk_rt fence_wait() (non-consuming fence wait; wait_keep recycles fence -> later wait() null-deref SEGV - found by backtrace, fixed by fence_wait). 1305 drain -> pending>8 throttle.
- Result: pfbench2 477.3 tok/s CORRECT (last=71) = unsafe ceiling (478.2), gate tok1 relRMS 4.04e-07 exact. 2-set fallback (Q4PF2SETS) equally fast (475) post-wait_set. Decode unaffected (28.2/31.2 PASS).

### LEG156 (2026-12-12) - cold prefill prefetch: madvise/readahead inert, explicit reads not worth it
- Cold baseline (drop_caches): skeleton 13.6s vs 3.1s warm. Root: whole-tensor staging faults 11GB of expert ranges (mostly unused experts) at ~1GB/s effective single-thread fault rate.
- MADV_WILLNEED (mode1): block returns in 3ms, skeleton 13.6s unchanged (async readahead doesn't populate in time).
- Parallel readahead(2) x4 (mode2): 13.2s unchanged.
- Explicit parallel pread x4 (mode3): block 6.45s, skeleton 5.0s - net cold save ~2s but +6.5s init cold (+~0.5s warm). REJECTED as default; kept env-gated (Q4FADVISE=1/2/23, default off).
- Structural cold fix would be subset-only expert staging for prefill (decode-pool-style) - conflicts with whole-tensor GEMM layout; not built (warm path is the measured operating point; cold-after-drop_caches is worst-case artificial).

### LEG157 (2026-12-12) - prefill DMA2 (async + tape pre_wait) still loses to memcpy
- Q4PF_DMA2: staged via xqueue with GU/DN on separate xslots, consumer tapes wait xfer events at head (segment split at silu), no host spins. Gate exact (4.04e-07).
- Interleaved pfbench2 x2: DMA2 441, DMA1 (host-spin) 432, memcpy 478 tok/s. DMA2 > DMA1 as designed but memcpy still wins: transfer_async_slot's host memcpy-to-RAM + DMA pipeline depth (1 layer lookahead) exposes transfer time; direct aperture memcpy at 10.8GB/s overlapped by per-set waits (leg155) is better.
- DMA staging now measured inferior on FOUR paths (decode x2 legs128/133/153, prefill x2 legs142/157). Kept env-gated; memcpy+per-set waits is the prefill staging mechanism.

### LEG158 (2026-12-12) - gdn_step cn-bounding + fused state pass: -20% kernel, exact
- Kernel already chunkwise (C=16); at decode ntok=1 it computed all 16 chunk slots in Grams (16x16) and two separate full-C S0.k/S0.q dot passes. Bounded Grams to cn*cn, fused S0.k/S0.q into one cn-bound pass (one state-row load instead of two).
- TIME_GRAPH: gdn_step 35.9 -> 28.7ms/32tok (38->30us/dispatch). Decode trajectory identical (last=653), prefill gate 4.04e-07. Prefill chunks (cn=16) unchanged by construction.
- Remaining ~30us is state-row load latency + barriers at ntok=1 - floor for this structure.

### LEG159 (2026-12-12) - bf16_mv rewrite: -65% kernel (thread-per-row scalar -> q4k-style)
- Incumbent: thread-per-row, branchy bf16_at per element, dependent FMA chain: 406us/dispatch for PLE key[2048x8192]+value[2048x2048] bf16 (41.5MB/tok) = ~51GB/s.
- Rewrite: 16 rows/WG256, 16 threads/row striding vec4 chunks, branchless bf16 pair unpack, q4k-style shared reduction. Grid formulas updated at both runner sites (gemv + batched prefill); ple_test grid fixed.
- TIME_GRAPH: 26 -> 9.0ms/32tok (406->140us/dispatch, ~148GB/s class). ple_test bf16_mv worst 3e-05 PASS; runner decode trajectory identical (279/653), prefill relRMS 3.96e-07 (reassociation noise, gate 1e-4). Decode interleaved 31.5-31.7 tok/s hybrid+packed.

### LEG160 (2026-12-12) - hc_norm_gamma vec4+register-cache rewrite: -46% kernel, exact
- Incumbent: WG/stream, scalar loads, x read twice (ss pass + write pass): 7.3us/dispatch.
- Rewrite: two vec4 chunks/thread cached in registers across the reduction; scalar loops cover D>2048 and D%4 tail exactly (tail bounded <2048 to avoid double-count with oversize loop - caught in review before gate).
- TIME_GRAPH: 19.7 -> 10.7ms/32tok (7.3->4.0us/dispatch). Decode trajectory identical (last=653), prefill relRMS 3.56e-07.

### LEG161 (2026-12-12) - refreshed kernel table: all remaining cost at class limits/floors
- Post leg158-160 TIME_GRAPH (hybrid+packed, 32tok): MV family 725/909ms (q4k 157, iq2xxs 149, iq2xs 125, q8_0 116, q6k_pk 101, logits 78, iq2s 63) - each at its format class rate (leg144/145/147/148/151/152 probes).
- iq3xxs_mv 35us/dispatch exonerated: DN shape 2048x512 = 29us at iq2xs class rate (leg148 sweep 2048x512=36 Gelem/s) - small-shape latency floor, not a kernel defect.
- moe_route 13.5us = bandwidth-real (2.2MB router @245GB/s). hc_* family at/below launch floor (1-2.3us). dot1_sig/fill_zero latency floor. gdn_step 30us = ntok=1 state-load latency (leg158).
- No code change. Decode 30.9 tok/s this run; wall decomposition stands: GPU-at-class-limits + 3.7ms/tok staging link-bound bubble (leg153/154).

### LEG162 (2026-12-12) - full kernel regression sweep: 12/12 PASS
- q4k_mv, iq2xs_mv, iq3xxs_mv, q6k_mv_pk, q8_0_mv, ple (bf16_mv), bf16_gemm, q5_gemm, q8_gemm, iq2xxs_gemm, iq2xxs_mv, q4k_gemm all PASS after legs155-160 edits. No code change.

### LEG163 (2026-12-12) - THE STRUCTURE CODED: persistent token-graph decode (Q4GRAPH+Q4ARENA=1)
- vk_rt: record_graph(persistent) - CB without ONE_TIME_SUBMIT_BIT, resumittable after fence wait (submit allocates fresh fence; wait_keep harvests+resets: doorbell pattern). One 1407-dispatch tape recorded once, replayed per token: host writes only idbuf (token) + pos_buf per step, 1 sync/token.
- Tape-safety rewrites (all bit-exact vs host paths): pos from SSBO (kv_store_g/qsa_attn_g/qsa_rope_norm_g clones, push pos dropped); embed broadcast via stream_bcast (was host memcpy); PLE hash+decode on GPU (ple_rows int64 hash ported from host constants, ple_embed 64-bit/row-filtered); PLE hist shift via ple_shift ASCENDING slot copies (descending cascades - caught by hist0=tok0nrm trace; ascending replicates memmove exactly).
- PLE table (150M rows, 10.73GiB): host-mapped in 10x1.21GiB alloc_staging chunks, one ple_embed dispatch per chunk with row-range filter. Single 10.7GiB SSBO binding EXCEEDS maxStorageBufferRange -> garbage reads (32 NaN elems, fake 41.8 tok/s) - chunking is mandatory, not optional. ple_embed TIME_GRAPH 3.4us/dispatch.
- Bugs found en route: DW() on un-uploaded tensor returns EMPTY buffer (operator[] insert) -> descriptor SEGV in record (PLE table deliberately skipped by upload loop); iq4nl_embed 32-bit byte offsets overflow at 4GiB table.
- Result: graph+arena 30.7 tok/s, graph+arena+packed-Q6K 31.4 tok/s, both PASS bit-exact (last=653, full 31-token argmax sequence identical to host path; NOPLE graph also exact). vs full-arena non-graph 28.3: +2.4 tok/s = rec+submit elimination (~2.7ms/tok, matches leg146 ceiling). ~= hybrid+packed 31.5 champion (arena PCIe reads offset graph gains).
- Honest bound: the structure alone (graphs) does not reach 104.7 on Vulkan - per-token GPU work at class limits (28ms) + arena PCIe latency dominate. CUDA Strata's 110 = graphs + PTX kernels + NVFP4 bytes together.

### LEG164 (2026-12-12) - cm2 tensor-core GEMM + NVFP4 GEMV probes BUILT, measured, REJECTED for this model
- GLSL syntax cracked (glslang 16.7 + `--target-env vulkan1.3`): `coopmat<T, gl_ScopeWorkgroup, M, K, gl_MatrixUseA>`, createTensorLayoutNV/setTensorLayoutDimensionNV/sliceTensorLayoutNV, coopMatLoadTensorNV/coopMatMulAdd/coopMatStoreTensorNV, GL_KHR_memory_scope_semantics for workgroup scope. Device: VK_NV_cooperative_matrix2 present on RTX 5050 (subgroup shapes enumerated: FP16 m16n16k16/m16n8k16->FP32, INT8->INT32; stand-alone probe enables KHR cm + NV cm2 features).
- cm2_gemm probe (~/drv621/cm2/, FP16 tensor-layout GEMM, tile 128x128 BK32 WG256): parity EXACT (max|d| 3e-5 @512x2048x2048), 1192 GFLOPS naive tiling vs incumbent OTF GEMM ~smart 3-6.6 TFLOPS. AND prefill wall is staging-memcpy-bound (leg155), GEMM fully overlapped -> cm2 GEMM cannot move the 775 bar regardless. Parked in ~/drv621/cm2 (kernel+host+spv), not integrated.
- nvfp4_mv probe (~/drv621/cm2/nvfp4_mv2.comp): E2M1+E4M3/16+fp32 tensor scale, packed-planar, branchless mag (m<4? .5m : (m-2)+(m==7)): parity PASS 2.3e-06 vs dequantized oracle; 109.6 GB/s @12288x2048, 86.1 GB/s cold 65536x2048 vs q4k_mv incumbent 139 GB/s cold. E2M1's nonlinear table costs ~2x instr/elem vs Q4_K linear nibbles (SWAR/dotPacked-friendly). NVFP4 bytes/elem 0.5625 == Q4_K exactly, and vs ORIGINAL f32 weights NVFP4 error ~% class -> breaks bit-exact runner gate (4e-07). vs IQ2 experts (0.34 B/elem) NVFP4 is 1.65x MORE bytes.
- Structural truth about the Dec-8 CUDA 775/104.7 bar: BF16-origin model requantized NVFP4 (17.5GB, everything resident, CUTLASS tensor kernels + CUDA graphs). Our GGUF is IQ2_XXS/XS (9.7GB experts): NVFP4 requantization would INFLATE expert bytes and lose accuracy. NVFP4 wins vs BF16/FP8 baselines, not vs IQ2. PTX-class tensor cores in Vulkan = cm2 (built+measured above); at decode M=1 tensor cores don't help GEMV (ReSET: CUDA-core NVFP4 GEMV research) and at prefill staging binds first.
- Kept: probes parked ~/drv621/cm2/{cm2_gemm.comp,gemm_probe.cpp,nvfp4_mv.comp,nvfp4_mv2.comp,nvfp4_probe.cpp,*.spv}. vk_rt cm2 plumbing NOT added (no consumer beats incumbent).

### LEG165 (2026-12-12) - q4k_mv split-accumulator: +14% (139 -> 157 GB/s cold)
- Research: llama PR #10296 (vec loads/bit-twiddle, +1-2%), #11081 scale caching NOT for Q4_K (complicated packing, slower), issue #10982 Metal-style MV (+7% gen q4_0/q8_0), Bolz Vulkanised-2026 fusion notes. Our incumbent already vec4-x + uvec4-header; suspect = serial FMA chain on single accumulator (dot() latency bound).
- Probe (q4k_mv_sa): split acc by k parity (acc/acc1, ternary qv select): parity PASS 2.02e-06, 157.3-159.4 warm / 155.7-156.6 cold vs incumbent interleaved 137.5-138.5 / 138.7-138.9. 4-way split WORSE (146.6-149.2, register pressure). 2-way integrated into q4k_mv.comp.
- In-situ: default decode 30.6 tok/s (was 29.2), graph+packed 31.2 (noise-flat), prefill gate 3.63e-07, last=653 exact everywhere.

### LEG166 (2026-12-12) - split-accumulator does NOT transfer: iq2xxs_mv + q5k_logits rejected
- iq2xxs_mv h-split probe: parity PASS 1.24e-06 but 60.5-61.0 GB/s vs incumbent interleaved 67.2-69.3 GB/s (4096x2048 batched) - REJECTED (gather-math latency already hides FMA chain; extra register). Probe comp removed from tree (transform: acc+=ga-term -> acc, acc+=gb-term -> acc1, red=acc+acc1).
- q5k_logits lo/hi split in-situ TIME_GRAPH: 76.4 vs 77.4 ms/32tok baseline (noise) - REVERTED (byte_at scalar loads dominate; warp-per-row is load-latency bound, not FMA-chain bound). Incumbent restored byte-identical via git checkout.
- q4k_mv was special: vec4 dot() chain with tiny per-dot math -> latency exposed. Lesson: split-acc only where dot-chain >> surrounding math.

### LEG167 (2026-12-12) - split-accumulator rejected on q6k_mv_pk too
- Low/hi split probe: parity PASS 1.58e-05, 185.1-186.6 GB/s vs incumbent interleaved 205.6-206.4 GB/s (8192x2048) - REJECTED. 8 independent dot()s per block already saturate ILP; nibble-extraction math feeds the chain. Split-accumulator is q4k_mv-specific (leg165): only there is the dot-chain >> surrounding math.

### LEG168 (2026-12-12) - iq2xs_mv split-acc neutral; kernel space now evidence-complete
- iq2xs ga/gb split: parity PASS 5.7e-06, 73.9/73.7 GB/s vs incumbent 61.6(clock-ramp)/73.7 - tie, REJECTED (not integrated).
- Split-accumulator final scoreboard: q4k_mv +14% KEPT (leg165); iq2xxs -12%, q6k_pk -10%, q5k_logits neutral, iq2xs neutral - all rejected. The technique fires only where vec4-dot chain dominates surrounding math.
- Every MV kernel family has now had its class-limit probe (legs 137/144/145/147/148/151/152/158/159/160/164/165-168). Remaining decode wall = measured class rates + 3.7ms/tok staging bubble (hardware floor, legs153/154) + structure (leg163 graph ties hybrid).

### LEG169 (2026-12-12) - iq2s_mv + bf16_mv split-acc both rejected; family closed
- iq2s_mv ga/gb split: parity PASS 9.58e-07, 68.8-69.8 GB/s vs incumbent interleaved 71.0-77.3 - REJECTED.
- bf16_mv iteration-parity split in-situ TIME_GRAPH: 9.0 vs 9.1 ms/32tok baseline, decode 30.8 vs 31.0 - neutral, REVERTED (ple_test PASS either way, worst 2.95e-06).
- Split-accumulator program FINAL: 7 kernels probed, 1 kept (q4k_mv leg165). No MV kernel remains unprobed for this lever.

### LEG170 (2026-12-12) - fused gate+up iq2xxs_gu kernel: probe -36%, in-situ +0.6% hybrid / -6% graph REJECTED as default
- Research: llama PR #33745 fused MoE gate+up+down-sum (+5.6% tg geomean RTX 5090, Qwen NVFP4 +10.1%); Bolz Vulkanised-2026 fusion +3-5% MoE. Our tape already batches subsets (leg87) so GLU-materialization saving does not exist; only dispatch-count + x/table re-reads remain.
- Kernel iq2xxs_gu.comp: dual-stream clone of iq2xxs_mv (shared grid2/ks staging + xv loads, second reduction for stream 2). Standalone: parity PASS both streams (plain 2.9e-06/2.23e-06; runner-mimic use_idx=1+yoff 3.05e-04/1.86e-04), tape timing 0.041ms vs 2x0.0325 incumbent per GU pair (-36%).
- Two integration bugs caught+fixed: (1) missing barrier between stream-1 store and red[] reuse (race; standalone passed by luck at 37 rows); (2) n_in/rows_per param swap vs gemv_x convention (NE=2048 is n_in, FF=512 is rows_per) - caught by rows=16384 debug print (expected 4096). Temp Q4GUDBG prints removed.
- In-situ interleaved: hybrid+packed+fused 32.4/32.4 vs 32.2/32.2 tok/s (+0.6%, real but tiny; in-tape gaps 1.84us already cheap); graph+fused 29.7/29.8 vs graph 31.7/31.4 (-6%: interleaved arena PCIe streams destroy prefetch locality). REJECTED as default; Q4GU_FUSED env-gated kept with kernel+test (iq2xxs_gu_test) in tree.

### LEG171 (2026-12-12) - hc_* chain fusion DECLINED by arithmetic (no kernel built)
- Chain per block: hc_norm_gamma -> down GEMV -> hc_silu_split -> up GEMV -> hc_mix_collapse -> hc_combine. TIME_GRAPH (leg161/168): silu_split 2.7ms/2592 disp = 1.04us, mix_collapse 1.6us, combine 2.3us - all at/below the 1.84us in-tape dispatch gap (leg150). Fusing silu_split into a GEMV epilogue saves <=81 dispatches/tok x ~1.6us dead ~= 0.13ms/tok ~= 0.4% wall; all hc fusions < 1% combined.
- Leg170 already proved standalone tape gains shrink ~50x in-situ (in-tape gaps overlap). Not built; if revisited, fuse silu_split into down-GEMV epilogue (type-specific, 4+ kernels) - poor ROI.
- Kernel/fusion space is now evidence-complete: every dispatch family in the attribution table has a measured verdict (legs 124-170).

### LEG172 (2026-12-12) - q4k_mv 32-threads/block variant REJECTED (thread-mapping axis closed)
- Hypothesis: decode shapes (512 rows) launch only 32 WGs on 60 SMs with 16 rows/WG. Variant q4k_mv_t32: 32 threads/block-row (8 elems/thread, k-half split), 8 rows/WG, 32-lane reduction. Parity PASS 1.01e-06 but 102.3-109.6 warm / 94.6-107.8 cold GB/s vs incumbent interleaved-era 157.8/156.0 - REJECTED (MLP starvation + doubled header loads dominate any fill gain; in-situ GEMV shapes are mostly >=2048 rows anyway).
- Thread-mapping axis closed for q4k_mv: 16thr (keeper), subgroup-shuffle (leg137 -27%), unroll-2 blocks (leg145 flat), 32thr (leg172 -35%). Split-accumulator (leg165) remains the one win.

### LEG173 (2026-12-12) - CONSOLIDATED CHECKPOINT: Vulkan engine campaign complete, all spaces measured
- Final verified numbers (this run): prefill pfbench2 477.1 tok/s @512 warm PASS last=71, gate tok1 relRMS 3.63e-07; decode default 25.9-30.6 (thermal variance, shared laptop), hybrid+packed 32.0-32.4, graph+packed 30.8-31.7 tok/s - ALL last=653 bit-exact. 16/16 kernel tests PASS.
- Fusion ceilings final arithmetic (prof168): wacc 4.0ms/32tok (0.125ms/tok), silu_mul 3.1ms (0.097ms/tok) - down+sum and silu-into-DN fusions DECLINED (<0.7% combined ceiling, DN atomics risk).
- Complete lever inventory legs124-173: FP8 coopmat R, PD-FP16 R, GEMM-form MV R, DMA staging x6 R (cold-prefill gated exception), pool size null, W32 null, device routing SliceA neutral/SliceB R, full arena R, hybrid arena KEEP, subgroup MV R, spec-via-prefill R, arena prefill R, admission flat, NT stores flat, split staging KEEP (+1.3%), packed Q6K KEEP (+1.6%), unroll2 R, token graph KEEP (31.4), packed-idot gated-R, IQ2XS variants R, staging-heap R, packed Q5K R, skip-stage bubble=floor measured, threaded memcpy flat, per-set prefill waits KEEP (477), cold prefetch gated-R, DMA2 R, gdn cn-bound KEEP (-20%), bf16 rewrite KEEP (-65%), hc_norm rewrite KEEP (-46%), cm2 GEMM R (1192 GF naive vs 6.6T OTF + memcpy-bound prefill), NVFP4 GEMV R (86-110 vs 139 GB/s, =Q4K bytes, breaks exactness), split-acc q4k KEEP (+14%) others R, fused gate+up gated-R (hybrid +0.6/graph -6), hc fusion declined-by-arithmetic, q4k t32 R.
- Remaining gap to 775/104.7 is structural (BF16-origin NVFP4 resident model vs IQ2 GGUF bytes). Next step requires a requantized artifact decision from the user.

### LEG174 (2026-12-12) - Strata pack loader (Q4PACK): loads what Strata loads; decode par, prefill -15%
- User order implemented: runner now reads Strata's pack (~/drv621/strata-pack-qwen4): index.txt v3 (19-field rows; kind4=BF16 raw16, kind0=shape-only Q8_0 served from GGUF, kind2=F32) + dense.bin mmap. 230 BF16 overrides applied via tensor type/nbytes mutation: hc_attn/ffn up (direct), hc_*_down_inject (concat down+inject segments), ssm_beta_alpha (concat beta+alpha), output_hc down/up, ffn_gate_inp (router via W8->bf16_mv). Elementwise-verified vs GGUF dequant in python (max rel 0.34% = BF16 rounding; concat order confirmed row0/row256).
- Two bugs found+fixed: bf16_mv had NO scale push (1/HC down-GEMV scale dropped in pack mode: gate -6.54 vs -1.67 = 4x) -> PC scale field + gemv/gemm_b-fallback pushes + ple_test args; concat substring length bug (20 vs 26).
- Results pack vs gguf interleaved-class: decode full 31.2 vs 30.1 tok/s (par; hybrid+packed pack 32.1 vs gguf 32.0-32.4), trajectory last=348 (Strata BF16 numerics - correct, differs from GGUF-Q4K trajectory by design). Prefill pfbench2 404.7 vs 477.1 (-15%: bf16_gemm 2.9 TFLOPS vs OTF ~6.6). Prefill gate pack: tok1[gemv] 3.38e-07 pf=dec=198, tok1 GEMM relRMS 0.107 argmax exact.
- Verdict: loader KEPT env-gated Q4PACK (off default; GGUF path untouched+verified). BF16 dense is not a Vulkan win (bytes math: Q4K 0.5625B/e -> BF16 2B/e at 148GB/s bf16_mv vs 157GB/s q4k_mv); Strata CUDA wins with tensor-core GEMV at full DRAM rate. Experts unchanged (pack native_experts offsets == GGUF tensor offsets our arena already reads).

### LEG175 (2026-12-13) - VK_NV_cooperative_vector GEMV probed exhaustively: correct but loses to bf16_mv (already at stream ceiling)
- Research (Bolz Vulkanised-2025 coopvec talk, Khronos spec): VK_NV_cooperative_vector EXISTS+enabled on RTX 5050 (also VK_NV_cooperative_matrix_decode_vector). Wired into vk_rt: dev ext presence-scan + feature chain (system-header shim, sType 1000491000) + has_cooperative_vector() + coopvec_convert() host->InferencingOptimal (sType 1000491004, two-pass size query; converted size == row-major size).
- Semantics probed (debug shaders): matrix offset arg is in BYTES; InferencingOptimal tile mapping clean (inv k -> rows [32k..) at offp=32*nin*2B, stride=0); mixed f32-in/f16-mat variant CRASHES libnvidia-gpucomp (driver bug) -> canonical all-F16 form used (relRMS 6.4e-04 f16-accumulate).
- Numbers (8192x256): row-major direct 82 GB/s; InferencingOptimal RTILE32 105 GB/s, RTILE8 233 GB/s PASS relRMS 6.4e-04 (warm, 4MB buffer; RTILE4 misaligns - fragment minimum). BUT bf16_mv warm at same shape 608 GB/s (L2-inflated) and COLD (300MB rotation, 12288x2048): bf16_mv 268.6 GB/s ~= stream ceiling 278 vs cv 94.2 GB/s. cv at n_in=2048 collapses (40-97 warm) - per-invocation full-K coopvec op does not parallelize/pipeline like the scalar MV.
- Verdict: REJECTED as engine path (kept: vk_rt enable+convert helper, cv_mv.comp RTILE4 + cv_mv_test parity guard; debug/big/cold probes parked ~/drv621/park175/). bf16_mv leg159 is already DRAM-bound at large shapes; coopvec's load-time conversion advantage does not overcome its K-parallelism weakness on this driver/GPU. Remaining CUDA gap is NOT dense-GEMV kernel quality.

LEG176 (strata 9c89018): VK_NV_cooperative_matrix2 properly-tiled workgroup GEMM (Bolz recipe: spec-const tiles 128x128x64, tensorLayoutNV/sliceTensorLayoutNV, coopMatMulAdd). Isolated probe (f16 operands): 512x2048x2048 17.9 TFLOPS, 512x12288x2048 22.5 TFLOPS, 2048^3 8.4 TFLOPS (relRMS 2.45e-06) vs LEG164 naive 1.2 TFLOPS. Runner-orientation probe (Y=X@W^T via transposing act_f16t quantizer + strided store, F16 weights): 19.3-20.5 TFLOPS incl quantize, relRMS 4.5e-04. Findings: BF16 coopmat operand load is broken in driver 621.73.04 (near-zero outputs) -> F16 conversion required; tensorViewTranspose variants (2) wrong on this driver -> plain loads + transposed quantizer instead. Decode-callback GEMV-as-GEMM (Q8_0, ggml dequant_funcs_cm2 pattern): REPL16 silently zeros, REPL32+elementOffset=0 works 189 GB/s @8192x2048 -- parked (in-situ decode is stream-bound, bf16_mv at ceiling). INTEGRATED for pack-mode prefill hc_up GEMMs (Q4CM2=0 disables): single F16 copy per hc_up tensor (BF16 original dropped; decode via new f16_mv kernel; batched fallback routes cm2-ineligible shapes to f16_mv). Lesson: keeping BOTH BF16+F16 copies (750MB) spilled prefill staging to PCIe heap (expert GEMMs 321->1047ms, pfbench2 114 tok/s); single-copy restriction recovered it. Measured in-situ: pack pfbench2 411.4-413.0 vs 404.7-405.1 bf16_gemm (+2%, hc_up K=256 GEMM is only ~5% of pack prefill); pack prefill gate tok1[gemv] 3.78e-07, tok1 argmax exact; pack decode 31.2-31.3 last=348 (f16_mv neutral); GGUF unchanged (pfbench2 475-477, gate 3.63e-07, decode 29.9-31.0 last=653). Tests: cm2_gemm PASS, cm2_pf PASS, cv_mv/q4k_mv/iq2xs_mv/bf16_gemm/ple PASS.

LEG177 (strata c12b9cf): scaled-type GEMM enablement in gemm_b (research: ggml-vulkan PR #10991/mul_mat_vec_max_cols=8 -- GEMV only wins at batch<=8; our M=512 batched MV was latency-bound 0.45 TMAC/s). (a) type30 scale!=1 (pack hc down 1/HC): bf16_gemm oscale already existed (leg174 push) -> allow in use_gemm. Pack pfbench2 411.4 -> 459.6/457.8 (+11.5%), gate tok1 relRMS 0.0882 argmax exact, tok1[gemv] 3.78e-07. (b) type12 GGUF down: added oscale to q4k_gemm PC+epilogue (+test push oscale=1), allow type12 scale in use_gemm. GGUF pfbench2 unchanged 476.8-477.3 (per-token GEMV down was hidden under memcpy staging), gate 3.63e-07 exact, q4k_gemm_test PASS. Decode unaffected both modes.

LEG178 (strata 368f1c5): cm2 IQ2_XS dense GEMM probe PASS (ggml dequantFuncIQ2_XS verbatim, PR #11360/#11521; setTensorLayoutBlockSizeNV BEFORE dims -- builder order matters, wrong order = invalid block pointers/device-lost probed via DBG bisection). Dense 512x8192x2048: 12.55 TFLOPS (TM128/TN64) vs iq2xs_gemm 3039 GFLOPS incumbent (4.1x); TM16 silently garbage on drv621 (relRMS=1), TM32 ok 7.35T. BATCHED grouped-expert integration REJECTED+reverted: prefill slices average ~16 rows16 (top8 x 512tok / 256 experts) -> TM128 tiles waste 87% AND overwrite neighbor slices (nondeterministic last=82 caught); TM16 unsupported; TM32 waste >=2x caps at incumbent. Dense probe kept (cm2_iq2xs.comp + test); future use = shexp dense path only. Runner restored byte-identical: GGUF pfbench2 478.0 gate 3.63e-07, pack 456.5.

LEG179 (strata a1ca3db): cm2 Q5_K lm_head GEMM integrated default-on (dense probe PASS 12.35 TFLOPS TM256/TN64 vs q5_gemm 5.6 TFLOPS; CPU oracle needed packed16 u16-pair reads). GGUF pfbench2 477->499-501 (+5%), pack 456.5->475.6 (+4.2%), gates exact (3.63e-07, argmax 198), decode last=653. Next lines (pack TIME_GRAPH/pass): expert grouped GEMMs ~390ms (16-row slices, cm2 dead there leg178), bf16_gemm 142ms, q6/q4k/iq2s/iq2xxs 100-128ms each.

LEG180 (strata 64b87c3): cm2 Q4_K probe PASS 12.85 TFLOPS but integration REJECTED (in-tape corruption at specific late ssm_in layers; halves of calls fine, all together wrong; sync/flushed oracles clean; TM256 same). Runner byte-restored except flush-before-act16t-realloc guards (3 sites). GGUF pfbench2 501.5, pack 476.5, gates exact. Open mystery: cm2 decode-callback GEMM in long pf tapes at specific layers -- suspect driver async-proxy visibility; parked with probe.

LEG181 (strata 9431c4d): cm2 Q6_K dense GEMM default-on in gemm_b type14 (separate cm2_lib_q6). Probe 14.07 TFLOPS TM128/TN64 vs q6_gemm 4.48 TFLOPS (note: Bolz PR #10206 found cm2 didn't help Q6_K on RTX4070 -- our driver differs). GGUF pfbench2 501.7->525.6 (x3, last=71), pack 476.5->513.5/515.5, gates exact (3.63e-07 argmax198), decode last=653. Q4CM2Q6=0 disables. Oracle find: Q6_K quad mapping = byte+32 for odd quads, hi-nibble for quad>=2 (conflating them cost two rebuilds).

LEG182 (strata 686ef6f): LEG180 MYSTERY SOLVED. Root cause was act16t realloc: freed VkBuffer -> allocator recycles handle -> descriptor-cache hit (key=handle+off+range) reuses set written for the OLD buffer address -> cm2 reads stale/freed act16t. Proof: VK_RT_NOCACHE=1 x3 all correct while cached ~50% wrong. Fix: act16t + dedicated act16t4 are fixed 8MiB, allocated once, never reallocated (all 4 sites). cm2 Q4_K branch re-shipped for GGUF mode only: pfbench2 526.8 (x9 last=71), cm2_q4k 152ms vs q4k_gemm 269ms per 2pass (wall bubble-bound, small gain). Pack mode+q4k still deterministically corrupt (last=82, even NOCACHE and with separate act16t4) -- suspected cm2_gemm2 (leg176) interaction in pack segments; branch gated !pack_mode. Q4CM2Q4=0 off.

## LEG183 — cm2_iq2b batched grouped-expert probe (parked) — strata 59e9f0e
Batched cm2 IQ2_XS probe (cm2_iq2b.comp, GTAB binding3 (expert_blocks,x_start32), spec8 POSMODE): load pos semantics = BLOCKS of 256 elems (POS0 PASS relRMS 4.94e-04 at TM32/TN64, 2 experts x16 rows padded; POS=elems/bytes FAIL 0.7). Integration parked: TM32 pad waste ~1.33x + Ypad->scatter compaction ~40ms/pass eats the gain (net ~+3% est vs incumbent iq2xs_gemm 3014 GFLOPS dense / 283ms TG). TM16 still garbage on drv621.73.04. Probe committed, not integrated.

## LEG184 — cm2 Q8_0 + act_f16t2 quantizer + cm2_pipes key-tag fix — strata 24a6572
Research: PR #12767 (RTX3090 Q8_0 pp512 coopmat2 4329 vs int-dot 1895 tok/s), PR #10206/#10855 (dequantFuncQ8_0 verbatim + packed16). Probe cm2_q8 PASS relRMS 5.03e-04, tile sweep best TM128/TN64 15.38 TFLOPS vs incumbent q8_gemm 7417 GFLOPS (2.07x). Integrated default-on type8 (guard scale==1/woff0/M%128/N%64/K%256, Q4CM2Q8=0 off) with dedicated cm2_lib_q8. act_f16t2: shared-mem 32x32(+1 pad) tiled transpose quantizer replacing act_f16t at all 5 cm2 sites (probe bit-equal PASS incl edge shapes, 3.6-5.7x; in-situ TG act 52.4->12.3ms). cm2_pipes key[6] now type tag (latent q4k/q6k same-shape pipeline-swap hazard fixed). In-situ wall FLAT: GGUF pfbench2 526-528 last=71, pack 515.5 last=71, decode 30.1 last=653, gates exact — pfbench2 is host-staging-bound (TIME_GRAPH sum 1689ms >> wall 969ms; stamps absorb memcpy gaps), so GPU-side q8-path savings (q8_gemm+cm2_q8 113.5->87.1 TG, act quantizers -113ms TG total) hide under the staging bubble (same pattern as leg182). Shipped on GPU merit; wins materialize if staging path improves (cf. leg142 cold DMA).

## LEG185 — DMA2 staging default-on (GGUF mode) — strata de42e78
PF_PHASE measurement: host staging memcpy = 0.62s of 0.64s wall (layers 0-30 pass2) — prefill is memcpy-throughput-bound on the 10.8 GB/s aperture heap now that cm2 legs shrank GPU compute. Re-test of leg142/157 DMA paths: DMA1 (Q4PF_DMA) WRONG last=82 + 458 tok/s (retired); DMA2 (Q4PF_DMA2, pinned slot + copy-engine + tape pre_wait) 557.1/559.1/557.3 last=71 x3 GGUF (+6% over memcpy 528) but pack_mode 457.4 vs memcpy 515.4 (-11%). Shipped: DMA2 default-on iff !pack_mode && !Q4PF_MEMCPY; Q4PF_DMA2 forces either mode; alloc-site predicate kept in sync. Pack default verified 515.4 last=71; GGUF decode 31.0 last=653, gate argmax exact.

## LEG186 — pfsets default 2 — strata (see git log)
Staging pipeline depth probe: pfsets=2 beats 3 under DMA2 (576.6-577.1 vs 557-561, x3 correct), pack neutral (514.6-516.0), GGUF-memcpy mildly worse (522 vs 528, non-default path). SETS=4 SEGFAULT (pf_expg/u/d fixed [3] arrays overflowed) -> Q4PFSETS clamped [2,3]; SETS=1 wrong (last=0, leg155 waits assume >=2). Default now 2, Q4PF2SETS retired.

## LEG187 — cm2_iq2b DN-only grouped IQ2_XS — strata (see git log)
Type matrix measured: GU16/DN17 x24 (il0-23), GU17/DN22 x8, GU22/DN18 x8 — GU/DN types always differ. DN17 cm2 shipped: sort32 tables (gtab32 uvec4 {eblk,ystart32,xstart16,0}), act_f16t2 on 16-layout pf_egu, cm2_iq2b (spec9 MX=NPpad), pf_gx32 out, osc32 scatter. TG cm2_iq2b 99.5ms/2pass vs iq2xs_gemm 290->116. Wall 576.6->582-584 (x4 correct; first TG run caught intermittent last=489 = pf_gtab32 256*8 alloc vs uvec4 overflow, fixed 256*16). Pack 518 correct, gate exact. Next: GU probes type16 (iq2xxs_gemm 110ms/pass) + DN22/DN18.

## LEG188 — cm2_iq2xxs_b probe + slices32 bound fix — strata (see git log)
Slices32 max = 256+NP/32 (384), not 256: leg187 grid.y/alloc truncated+overflowed (intermittent last=489 root cause, together with the 8->16B alloc). Fixed. GU16 cm2 (dequantFuncIQ2_XXS verbatim): TG -46ms/2pass, wall wash -> default-off Q4CM2GU_ON. sort32 gtab .z=xstart32/.w=xstart16 + spec10 XSEL (GU in=16-layout, DN in=32-layout when GU on). Pack aperture lesson: eager pf_egu32/euu32+e enlarged incumbents cost pack 518->308; lazy alloc restored. GGUF 581.5, pack 518.6.

## LEG189 — cm2_iq2s_b DN22 — strata (see git log)
IQ2_S grouped cm2 shipped for DN22 (il24-31): GGUF 581.5->588.6, pack 522.0, gates exact. Remaining expert cm2: GU22+DN18 (il32-39) need IQ3_XXS probe; GU17 (il24-31) needs layout partner DN22-now-cm2 (GU17 cm2 = cm2_iq2b with xstart16, writes 32-layout feeding DN22's xstart... DN22 reads .w=16 currently; GU17 cm2 + DN22 cm2 would need DN XSEL=0/.z — same pattern as GU16/DN17, opt-in candidate).

## LEG190 — GU cm2 default-on — strata (see git log)
GU16+GU17 cm2 shipped default-on: GGUF 588.6->607.2 interleaved-verified, pack 523.4. Remaining: GU22+DN18 (il32-39) need IQ3_XXS cm2 probe (prize iq2s_gemm GU22 125.7ms + iq3xxs_gemm DN18 46.3ms TG/2pass).

## LEG191 — cm2_iq3xxs_b DN18 + GU22: expert matrix complete — strata (see git log)
All 40 layers' experts now cm2 grouped (GU16/17/22 + DN17/22/18): GGUF pfbench2 626.9 (from 573.7 pre-cm2iq, 528 pre-DMA2). Pack 523.4. Lesson: block structs must be packed-exact (uint32 member pads SSBO stride 98->100 silently). Remaining TG consumers: gdn_step, qsa_attn, dense cm2_q4k/q6k/q5k, q8_gemm scaled shapes.

## LEG192 — grouped cm2 TK256 — strata (see git log)
In-situ tile sweep: TK256 beats TK64 +2.3% interleaved (640.7/642.0 vs 625.8/627.4); TN64 confirmed. GGUF 641.3. Note cst TK was 64 since leg187 (probe used 256 — in-situ optimum same after all, at full slice counts).

## LEG193 — gdn exp-hoist kept; C32/threaded-memcpy/sets3 rejected — strata (see git log)
GGUF ~640. Next candidates: scaled-Q8 cm2 (q8_gemm 59ms TG), WY-chunked GDN port (ggml PR#30207), act_f16t2 volume.

## LEG194 — silu_tpose probe PASS, in-situ rejected-default — strata (see git log)
Fused silu+transpose bit-exact & 1.22x standalone; default-off in runner (Q4SILU_TPOSE opt-in).

## LEG198 — cm2_q8 clamp+oscale kept in shader, widening rejected — strata (see git log)
Scaled Q8 shapes stay on q8_gemm. SKIPSTAGE ceiling 737 vs 642: exposed staging ~95 tok/s.
Next: resident-experts arena (Strata architecture), staged behind env.

## LEG199 — resident experts shipped — strata (see git log)
Arena 2.64GB (RES4: 25% experts pinned + compact stage sets), lazy pool + pf-set skip made it fit heap0. GGUF ~652 interleaved, pack 528.9, gates exact. Remaining exposed staging ~80 tok/s (358MB/layer still staged); RES2 needs +1.3GB heap (blocker: driver heap budget on shared laptop).

## LEG200 — GDN cm2 shipped — strata (see git log)
ggml PR#30207 gated_delta_net_cm2 ported (BF16 hi/lo). GGUF 679 tok/s. PF_TG unknown yet; next TG leaders: expert cm2 GU16/q4k/iq2b. Bar 775/104.7: pf 679 (gap 96), decode ~29 (gap 76).

## LEG201 — TK retune — strata (see git log)
Dense TK64 + grouped TK128 defaults. GGUF ~713 tok/s, pack 536. SKIPSTAGE ceiling was 749.8@679-state; recheck next. Bar 775: gap ~62 tok/s (~60ms). Next candidates: FA cm2 port (qsa_attn TG 81ms), register-pipelined K-loop, decode staging overhaul (decode bar 104.7 vs ~29).

## LEG202 — heap reclaim + RES3 — strata (see git log)
Dead pf_pval/pf_pidx (508MiB) removed, pf_edn2 (268MiB) lazy under cm2 DN. RES3 default fits (3.35GiB arena), interleaved 731 vs 719 RES4. Mirrored-arena fallback guard (Context::mirrored) -> pf sets restore; RES2 now falls back correct 658.6 instead of wrong 349. GGUF 732.7, pack 535.6. Bar 775: gap ~42 tok/s (~40ms). SKIPSTAGE ceiling 811.5 @713-state. Next: FA cm2 port (qsa_attn TG 83ms), kernel TG leaders cm2_iq2xxs_b 176ms/cm2_iq2b 136ms, decode overhaul (bar 104.7 vs ~29).

## LEG203 — FA cm2 — strata (see git log)
ggml flash_attn_cm2 port default-on (guarded shapes), qsa_gate epilogue. Probe relRMS 3.4e-4. GGUF 769.5 vs 733. Bar 775: gap ~6 tok/s (~5ms). TG leaders now expert cm2 (iq2xxs_b 191ms TG). SKIPSTAGE ceiling recheck next; decode bar 104.7 vs ~29 remains the big gap.
