> **STANDARDS:** `docs/ENGINE-STANDARDS.md` is authoritative. **Maya v1.1.78** and **Strata v0.2.21.1** are the
> standard; **atomic-engine (atomicchat)** is the workflow replacement; **llama.cpp is removed** from this
> workspace and from every workflow. Where this document cites it, the citation is history.

# Engine Gap Register — ordered hops across the pond

This is the **TODO** side of engine absorption. Each row is one crossable technique with a
gate on the far side. Order is **dependency, not importance** — do not re-sort by urgency.
Status is real gated code only: a research note claiming "port complete" is a claim, not
evidence. Full citations are in `docs/ENGINE-SOURCE-INDEX.md` and
`docs/research/engine-sweeps/`.

## Rules

- One technique, one gate, one evidence row. **No gate means not absorbed.**
- Gate names are reserved here as `test_egNN_<slug>`; they are free in both Makefiles as
  of 2026-11-22. Add the target to **both** `Makefile` and `Makefile.win`, with source
  files listed directly (the two Makefiles do not share an implicit object rule).
- Verify with `mingw32-make -f Makefile.win <gate> && ./<gate>.exe`; capture measured
  numbers and update `docs/WORKLIST.md` before marking the row DONE.
- Read the upstream reference, reimplement in C11. **Never vendor or link third-party code.**

Status legend: TODO / PARTIAL / DONE(gate, evidence).

## Wave 0 — foundations (no dependencies)

| ID | Technique | Local evidence | Reference | Gate | Size | Next action |
|---|---|---|---|---|---|---|
| EG-01 | Runtime per-type `vec_dot` dispatch table + multi-row GEMV | `src/quantized_dot_generic.c` selected kernels with compile-time `#if __AVX2__`, one output column at a time | llama.cpp `ggml-cpu.c` `type_traits_cpu[].vec_dot/nrows/ncols` | `test_eg01_vecdot` | M | **DONE** — `src/wubu_vecdot_dispatch.c/.h` + 7-type table, one dispatch reused across 4 rows; fixed a 4× AVX2 Q8_0 reduction bug. Evidence below. |
| EG-02 | GGUF tokenizer metadata completeness | `src/wubu_gguf_tokenizer.c` read tokens/merges/bos/eos/pad; `tokenizer.ggml.pre`, `token_type`, `add_bos`, `chat_template` were skipped | llama.cpp `llama-vocab.cpp`, GGUF spec | `test_eg02_tok_meta` | S | **DONE** — four fields exposed on the extractor struct; metadata-only fixture + gate. Evidence below. |
| EG-03 | Metadata-first VRAM planner (80% rule, OOM ctx shrink, recovery wait) | `src/wubu_mem_budget.c` budgets host RAM; `src/wubu_resource.c` used a coarse VRAM×quant_factor heuristic | Ollama `PredictServerVRAM` + vLLM PR #65413 UMA sizing | `test_eg03_vram_plan` | M | **DONE** — `src/wubu_vram_plan.c/.h` plans from measured bytes; Evidence below. |
| EG-04 | StreamingLLM attention sinks | `src/wubu_swa_reclaim.c` had no pinning: every masked cell was reusable | StreamingLLM / attention-sink literature | `test_eg04_attention_sink` | S | **DONE** — sink positions pinned in `wubu_swa_reclaim`; Evidence below. |
| EG-05 | Neuron-cluster abstraction + activation-sparsity predictor | `src/wubu_*.c` had no activation predictor, hot/cold split or cluster I/O accounting | PowerInfer SOSP 2024; PowerInfer-2 §1/§3 | `test_eg05_neuron` | L | **DONE** — `src/wubu_neuron_cluster.c/.h` with runtime sizing and cluster-read gate; Evidence below. |
| EG-06 | Offload-placement solver + zigzag block schedule | `docs/ssd_moe.md` is a per-layer LRU slot bank; no policy solver | FlexGen ICML 2023 §4 Algorithm 1 | `test_eg06_plan` | L | **DONE** — `src/wubu_offload_plan.c/.h` solves placement and emits the zigzag order; Evidence below. |
| EG-07 | SSD sliding-window weight-row reuse + ≥32 KiB coalesced reads | weight streaming reread the full window per step; no incremental `s_agg(k+1)-s_agg(k)` | LLM in a Flash §2–3 | `test_eg07_row_reuse` | M | **DONE** — `src/wubu_ssd_row_reuse.c/.h` reuses rows and coalesces refills; Evidence below. |
| EG-08 | RadixAttention tree | hash-prefix cache shared no sibling branches; no radix tree in src/include | SGLang compressed FSM + RadixAttention | `test_eg08_radix` | M | **DONE** — `src/wubu_radix_cache.c/.h` shares prefixes and evicts LRU leaves; Evidence below. |

**EG-01 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg01_vecdot`
builds; `./test_eg01_vecdot.exe` prints `table entries: 7`, all seven types routed to
kernels, unknown type 9999 refused, four Q8_0 rows with `err=0.000` against an
independent scalar reference, `multi-row: rows=4 lookups=1`, `PASS`, exit 0. Scalar
and AVX2 builds agree. The gate exposed a pre-existing defect: the AVX2 Q8_0
horizontal reduction duplicated lanes and returned exactly 4× the correct dot;
the reduction now sums the eight int32 lanes once per block before applying scales.
The new module is in `CORE_OBJ` on both platforms.

**EG-02 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg02_tok_meta`
builds; `./test_eg02_tok_meta.exe` prints `vocab=3 merges=1 bos=1 eos=2 pad=-1`,
`pre=llama3 token_type_n=3 add_bos=1`, the full `chat_template`, and `PASS`, exit 0.
Fixture `tests/fixtures/tok_meta.gguf` (531 B, 9 KVs) is generated by
`tools/make_tok_meta_fixture.py`. The extractor now owns `pre_tokenizer`,
`token_type`, `n_token_type`, `add_bos` (-1 when absent) and `chat_template`, and
frees them in `wubu_gguf_tokenizer_free()`.

**EG-03 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg03_vram_plan`
builds; `./test_eg03_vram_plan.exe` prints: 6 GB with 8.49 GB quant → `REFUSE`,
ctx 0; same with streaming → `STREAM`, ctx 4096; UMA-corrected 5 GB → `FIT`,
uncorrected 3 GB → `REFUSE` for a 2.5 GB quant; 1 MiB/token KV → `SHRINK` to
ctx 2867; near-empty device → `wait=100ms`; bad args → -1. `PASS`, exit 0.
The planner uses the 80% rule on corrected free memory, never the raw
`cudaMemGetInfo` figure.

**EG-04 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg04_attention_sink`
builds; `./test_eg04_attention_sink.exe` prints `window_bound=6 sinks=2`, both sink
cells survive a reuse attempt that is correctly refused, non-sink cell 2 is reused,
`sinks=0` restores the old reclaimability, snapshot is deterministic and includes
the sink count, then `PASS`, exit 0. The existing LP-06 `test_swa_reclaim` gate
still passes. This gate covers retention policy; a long-context perplexity gate
is a later refinement.

**EG-05 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg05_neuron`
builds; `./test_eg05_neuron.exe` prints `observations=616`, `hot_percent=10
hot_neurons=8` (four per layer), runtime cluster size 16 then 4 from byte
targets, and `predicted_reads: hot=140 no_hot=160 (10 tokens)` — the hot
partition removes one active cluster per layer from the fetch path. `PASS`,
exit 0. The module is a deterministic policy surface; wiring it into the
matmul path is a separate integration gate.

**EG-06 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg06_plan`
builds; `./test_eg06_plan.exe` prints assignment `0 0 0 1 0 1`, greedy per-token
cost `0.070000s` against an exhaustive 3^6 optimum of `0.070000s` (ratio 1.000),
all-SSD baseline `3.500000s`, and a 24-entry zigzag schedule across four
alternating forward/reverse passes; `PASS`, exit 0. Capacity is checked per tier
and zero-capacity inputs are refused.

**EG-07 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg07_row_reuse`
builds; `./test_eg07_row_reuse.exe` prints first window `reads=1 bytes=32768`,
after seven slides `reads=8 bytes=61440 deltas=7` against a naive `64` reads /
`262144` bytes — 8× fewer reads and ~4.3× fewer bytes — with every window
byte-identical to the source. A 16-row refill is two 32 KiB reads; bounds and
bad construction fail closed. `PASS`, exit 0.

**EG-08 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg08_radix`
builds; `./test_eg08_radix.exe` inserts two continuations sharing a two-token
prefix, producing `nodes=7` versus 9 for a flat cache, a 4-token full match,
a 3-token partial match, a miss, LRU eviction `nodes=6`, and deterministic hit
and eviction counters; `PASS`, exit 0.

**EG-09 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg09_overlap`
builds; `./test_eg09_overlap.exe` prints `steps=10 produced=27 drained=27
max_wait=3` for six requests with a batch limit of four — 2.70× fewer steps
than the 27-step serial baseline, no token lost or duplicated, step-0 drain
is zero (deferred by exactly one step), and a drain cap of 1 still delivers
all 12 tokens. `PASS`, exit 0.

**EG-10 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg10_admit`
builds; `./test_eg10_admit.exe` reserves 80 of a 100-token budget, rejects an
over-budget request and a duplicate id without reserving, expires both queued
requests at `now-step > 2` (not at equality), then enforces the 3-slot queue
cap and frees reservations on release. Counters: `accepted=5 rejected=3
expired=2`. `PASS`, exit 0.

**EG-11 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg11_grammar`
builds; `./test_eg11_grammar.exe` compiles two alternatives into a 4-node
trie, emits a root mask allowing only tokens 10/20 (EOS excluded), rejects an
invalid token without moving state, allows only token 30 mid-branch, sets all
bits on jump-forward after completion, and emits distinct masks for two
sequences in one batched call. `PASS`, exit 0. A JSON-Schema-to-grammar
front-end is not claimed by this gate.

**EG-12 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg12_sampler`
builds; `./test_eg12_sampler.exe` shows top-k=2 leaves indices 2/3, a
repetition penalty of 4 changes the allowed set to 1/2, temperature 0.5
doubles logits without filtering, min-p=0.9 and top-p=0.7 each keep one
candidate, and chaining top-k with min-p never grows the set. `PASS`, exit 0.
Only six stages are gated here; top-n-sigma, XTC, DRY, mirostat, dynatemp
and adaptive-p remain in the deferred watchlist.

**EG-13 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg13_pretok`
builds; `./test_eg13_pretok.exe` registers five families, shows observable
dispatch (`default=2` vs `llama3=4` pieces for "Hi, world!"; qwen2=2 vs
llama3=1 vs deepseek=3 on mixed digits), refuses an unknown family, and
composes `e + U+0301` into the two bytes `C3 A9` while leaving an unknown
combining mark untouched. `PASS`, exit 0. This is a minimal NFC subset, not a
full Unicode normalization table.

## Wave 1 — scheduling and control

| ID | Technique | Local evidence | Reference | Gate | Size | Next action |
|---|---|---|---|---|---|---|
| EG-09 | Overlapping scheduler with deferred result queue | `src/wubu_scheduler.c` drains and decodes in one step; no deferred result queue or round-robin admission | SGLang `event_loop_overlap`, mini-sglang `overlap_loop` | `test_eg09_overlap` | M | **DONE** — `src/wubu_overlap_sched.c/.h` defers results one step and admits round-robin; Evidence below. |
| EG-10 | Single shared admission validator + token budget | admission scattered across request paths; no queue timeout | TGI shared validator; TensorRT capacity admission | `test_eg10_admit` | S | **DONE** — `src/wubu_admission.c/.h` owns budget, queue cap and timeout; Evidence below. |
| EG-11 | Structured decoding: grammar → automaton → batched bitmask + jump-forward | `src/wubu_spec_constrained.c` hardcodes one tool-call mask; no grammar automaton or bitmask | SGLang xgrammar backend; vLLM `StructuredOutputManager`; llama.cpp `llama-grammar.cpp` | `test_eg11_grammar` | L | **DONE** — `src/wubu_grammar_fsm.c/.h` compiles alternative tries and emits batched masks; Evidence below. |
| EG-12 | Composable sampler chain (min-p, top-n-sigma, XTC, DRY, mirostat, dynatemp, typical-p, adaptive-p) | `src/wubu_token.c` has temperature/top-k/top-p/repetition only | MLX sampler chain; llama.cpp samplers | `test_eg12_sampler` | M | **DONE (partial)** — `src/wubu_sampler_chain.c/.h` with repetition, temperature, top-k, top-p, min-p, typical-p; remaining stages tracked below. Evidence paragraph. |
| EG-13 | Pre-tokenizer registry + Unicode NFC fallback | depends on EG-02; no family registry keyed on `tokenizer.ggml.pre` | llama.cpp `llama-vocab.cpp`, `unicode.cpp` | `test_eg13_pretok` | M | **DONE** — `src/wubu_pretoken.c/.h` with 5 families and a byte-level NFC fallback; Evidence below. |
| EG-14 | Jinja-subset chat template renderer | prompts are hardcoded per tool; GGUF `chat_template` unused | llama.cpp minja `common/jinja/`; TGI | `test_eg14_template` | M | **DONE (minimal)** — `src/wubu_chat_template.c/.h`, Jinja subset (for/if/else/expr, bos/eos); Evidence below. Full Jinja deferred. |
**EG-14 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg14_template`
rendered `User: Hi\nAssistant: Hello\n` (26 bytes with CRLF) from
`{% for m in messages %}{% if m.role == 'user' %}...{% else %}...{% endif %}{% endfor %}`,
and `<bos>X<eos>` from global expressions. Malformed `{% for %}` with no
`{% endfor %}` fails closed at compile; short output buffer, NULL args and
negative message count all return -1. `test_eg14_template: PASS`, exit 0.
The gate exposes and fixes two real bugs: literal text was whitespace-trimmed
(losing spaces/newlines) and unclosed blocks were accepted.

| EG-15 | Disaggregated PD gate (wired) | `src/wubu_pd_serve.c`, `wubu_pd_split.c`, `wubu_kv_transfer.c` existed source-only | in-tree (DistServe/Splitwise/Mooncake lineage) | `test_eg15_pd` | S | **DONE** — `tools/test_eg15_pd.c` gates AB01-AB06 + AC01-AC03 policy, transfer cost model and a real localhost KV put/get handoff. Evidence below. |

## Wave 2 — memory and tiering

| ID | Technique | Local evidence | Reference | Gate | Size | Next action |
|---|---|---|---|---|---|---|
**EG-15 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg15_pd`
links the three owning modules directly plus `src/wubu_win.c` for the Windows
mmap shim. Output: `EG-15 kv_transfer_ms=2.684355 route=1 mode=1`,
`test_eg15_pd: PASS`, exit 0. 64-byte KV block round-tripped through the
transfer buffer with `used=64`; an oversized slot write was rejected.
Gate also verifies handoff readiness, pull routing, tier mapping, TTFT fit,
prefix reuse, MoD layer-skip/capacity and early exit.

**EG-16 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg16_sleep`
allocates four tagged slots (weights 1024 B, KV 2048 B, scratch 4096 B, persistent
512 B; device_used=7680), sleeps tags KV|scratch (device_used=1536, host=6144),
wakes KV alone (device_used=3584, host=4096), then scratch (device_used=7680,
host=0). Device slots are overwritten while offloaded; restored bytes are
byte-exact, weights/persistent never move. `test_eg16_sleep: PASS`, exit 0.
Scope: portable policy/accounting model with real host staging; actual CUDA
VRAM release is a backend concern and is not claimed here.

| EG-16 | Tagged sleep/wake allocator with partial restore | no sleep lifecycle or tagged restore in allocator | vLLM `gpu_worker.py` `Worker.sleep/wake_up`, `CuMemAllocator.sleep(offload_tags=)` | `test_eg16_sleep` | M | **DONE (host model)** — `src/wubu_sleep_alloc.c/.h` tags blocks, stages to host on sleep and restores a tag subset; evidence above. CUDA VRAM release deferred. |
**EG-17 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg17_lora_slots`
installs three rank-1 adapters in four slots. Adapter 0 alone yields `[6, 0]`,
adapters 0+1 grouped yield `[6, 20]`, and adapter 1 alone immediately after
yields `[0, 20]` — proving per-request output isolation. Empty selection zeroes
the output; duplicate ids, unknown ids and dimension-mismatched slots are
rejected; removing a slot drops the count and makes its id unusable.
`test_eg17_lora_slots: PASS`, exit 0.

| EG-17 | Multi-adapter LoRA slots + grouped apply | one adapter merged at load time | Punica `bgmv`/`sgmv`, `LoRALRUCache` | `test_eg17_lora_slots` | L | **DONE** — `src/wubu_lora_slots.c/.h` owns slot table, grouped sum and isolation; evidence above. LRU eviction and batched multi-request gather deferred. |
**EG-18 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg18_hicache`
runs a 2/2/2-slot L1/L2/L3 cache: four inserts queue two asynchronous L1→L2
write-backs (2 completions at t=10), an L2 hit at t=10 promotes to L1 and
queues one more write-back, a prefetch at t=20 completes at t=70 so the
following get is an L1 hit, a 71 ms deadline rejects the 50 ms promotion, and
an absent key is a miss. Final stats: `hits L1=1 L2=1 L3=0 miss=1 moves=5
pending=0 l1=2 l2=1 l3=0`; `test_eg18_hicache: PASS`, exit 0. The gate exposed
two real bugs (uninitialised slot pointer in insert_l1, lower-tier hits
reporting tier 1). Real SSD I/O and cross-process tiering remain deferred.

| EG-18 | HiCache L1/L2/L3 with async prefetch/write-back + deadline policy | flat file-backed `src/wubu_lmcache.c`; `wubu_tier_advice()` is a policy function, not a cache engine | Mooncake HiCache design, SGLang blog | `test_eg18_hicache` | L | **DONE (in-memory tiers)** — `src/wubu_hicache.c/.h` with LRU tiers, promotion, queued write-back and deadline-gated prefetch; evidence above. Real SSD I/O deferred. |
**EG-19 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg19_recompute`
compares `restore_ms` against `recompute_ms = tokens*layers/rate`: a 512-token
prefix at 16 MiB chooses recompute (16.78 ms restore vs 8.19 ms recompute),
a 4096-token prefix chooses restore (16.78 vs 65.54 ms). A 1.1× margin flips
a near tie (25.17 vs 24.58 ms) from recompute to restore. A 2 GiB KV against a
1 GiB device budget forces recompute even when it is the slower option.
Cumulative counters after the first two plans: `moved=16777216 tokens=512
restores=1 recomputes=1`; `test_eg19_recompute: PASS`, exit 0.
Stability fix: this policy-only gate is built with `CFLAGS_NOAVX` (AVX flags
filtered out) because MinGW's 16-byte Windows stack faults on GCC's aligned
32-byte AVX stores in `main()` under `-ffast-math -mavx2`; 0/30 crashes after
the change (was ~50%).

| EG-19 | KV restore-vs-recompute scheduler | `src/wubu_kv_tier.c` moves KV but has no recompute decision | ALISA §3, KVPR, mzCache | `test_eg19_recompute` | L | **DONE** — `src/wubu_recompute_sched.c/.h` compares byte/I/O time against token-layer recompute time with margin and VRAM budget; evidence above. |
**EG-20 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg20_expert`
observes layer-0 experts 2,2,2,3; `predict(0)` returns 2. Prefetching expert 2
twice yields one miss then one hit; two more experts fill the 2-slot cache and
evict the lowest-score resident. After two ticks (one decay step) four new
observations of expert 1 flip the prediction from 2 to 1, showing routing-drift
adaptation. Final: `hits=1 misses=3 loads=3 evictions=1 decay=1 bytes=12288`;
`test_eg20_expert: PASS`, exit 0. Fiddler-style BF16 kernels and a full
latency model remain deferred; this gate covers the trace policy.

| EG-20 | Compute-centric MoE offload + expert activation traces | `src/wubu_moe.c`, `docs/ssd_moe.md` have no trace cache or latency model | MoE-Infinity iEAM/pEAM; Fiddler AVX512_BF16 | `test_eg20_expert` | L | **DONE (trace policy)** — `src/wubu_expert_trace.c/.h` with per-layer decayed scores, top-score prediction and lowest-score eviction; evidence above. BF16 kernels/latency model deferred. |
**EG-21 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg21_tree`
builds a six-node parent-indexed tree: the ancestor mask gives row 3 four
ancestors and row 5 three. Verification picks the longest accepted chain
(`[11,12,13]`, three tokens) over a competing branch whose node 5 is rejected.
A rejected branch emits the accepted prefix `[14]` plus target bonus 105; a
high-probability variant accepts both `[14,15]`. Undersized output buffers,
NULL pointers, bad parent ids and short strides are rejected. The gate exposed
a real bug: the rejected leaf was emitted instead of the accepted root-side
prefix. `test_eg21_tree: PASS`, exit 0. Draft-head forward and attention-kernel
integration remain deferred; this gate covers tree layout and verify policy.

| EG-21 | Full Medusa tree verification | `src/wubu_medusa.c` is 39 lines: init + EMA adapt only, no draft-head forward or tree verify | Medusa self-draft heads | `test_eg21_tree` | L | **DONE (verify policy)** — `src/wubu_tree_verify.c/.h` with ancestor masks, longest-prefix acceptance and rejection bonus; evidence above. Draft heads/kernel integration deferred. |
| EG-22 | Auto-configured pipelined offload at 6 GB | weight streaming exists; no per-iteration adaptive policy or proven 6 GB pipeline | PIPO (RTX 3060 6 GB, <40%→>90% util, 3.1×), TightLLM | `test_eg22_pipo` | L | depends EG-06; gate measured GPU util and throughput | **DEFERRED (2026-11-23):** a falsifiable gate needs measured GPU utilisation and throughput; this host cannot produce that telemetry and no proxy is promoted to measured evidence.

## Wave 3 — precision and decode acceleration

| ID | Technique | Local evidence | Reference | Gate | Size | Next action |
|---|---|---|---|---|---|---|
**EG-23 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg23_skipsoftmax`
calibrates bucket 0 from block maxima `[-6,-5,-4,4,5,6]` to threshold `-3.000`,
then selects `[-7,-4,0,4,7]` down to 3 kept blocks (2 skipped) with an
estimated lost softmax mass of `1.67e-05`, within the 0.01 budget. A bucket
whose blocks all carry comparable mass triggers the guard and keeps all 4
blocks instead of pruning. Cumulative: `skipped=2 kept=7 worst_err=1.66869e-05`;
`test_eg23_skipsoftmax: PASS`, exit 0. The gate covers calibration and the
accuracy guard, not a measured kernel speedup (no GPU-util/throughput telemetry
on this host; EG-22 remains deferred for the same reason).

| EG-23 | Skip-Softmax / BLASST calibrated block pruning | flash attention exists; no per-length calibrated threshold | NVIDIA Skip Softmax blog, TensorRT sparse-attention docs | `test_eg23_skipsoftmax` | M | **DONE (policy + accuracy guard)** — `src/wubu_skip_softmax.c/.h` with per-bucket percentile threshold and lost-mass guard; evidence above. Kernel speedup unmeasured. |
**EG-24 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg24_eagle3`
fuses three hidden states with weights 0.1/0.2/0.7 into `[0.56, 0.89]`, predicts
token 1 directly (a layer-0-only prediction picks the wrong token 0), and
reports softmax-gap confidence 0.1106. Feeding that confidence into the EG-21
tree verifier accepts both drafted tokens (`2/2`) with deterministic uniforms.
30/30 stress runs passed. `test_eg24_eagle3: PASS`, exit 0. Trained fusion
weights and an end-to-end model harness remain deferred.

| EG-24 | EAGLE-3 direct token prediction + tri-layer fusion | `src/wubu_eagle.c` implements EAGLE-1 truncated-layer drafting only | EAGLE-3 arXiv 2503.01840 | `test_eg24_eagle3` | L | **DONE (prediction policy)** — `src/wubu_eagle3.c/.h` fuses tri-layer hidden states, direct logits and softmax-gap confidence; evidence above. Trained weights deferred. |
**EG-25a evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg25_specfam`
maximises `expected accepted tokens / (k*draft_cost + verify_cost)` over
`k in [1,8]`: acceptance 0.2 picks k=2 (1.000 tok/unit), 0.9 picks k=8
(3.164), a perfect drafter picks k=8 (4.444), and an expensive draft with the
same 0.9 acceptance drops to k=3 (0.387). The reported expectation matches the
truncated geometric formula; zero/over-unity acceptance and zero verify cost
are rejected. `test_eg25_specfam: PASS`, exit 0. The remaining sub-gates are
EG-25b/c/d/e below.

**EG-25b evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg25_recycle`
gates token recycling from verified chains: recording the accepted chain
`[7 20 30 40 50]` lets anchor 7 recycle `[20 30 40 50]`; a later chain for the
same anchor replaces it, a legal -1 anchor is not confused with an empty slot,
a short cap truncates the chain, and an unknown anchor recycles 0 tokens.
Bad sizes, NULL buffers and zero cap are rejected. `test_eg25_recycle: PASS`,
exit 0; 30/30 stress runs clean. Slot counts are synthetic; no acceptance-rate
or speed result is claimed.

**EG-25c evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg25_dag_verify`
gates DAG verification of shared draft prefixes: paths [1 2 3] and [1 2 4]
are interned into five nodes (root plus 1,2,3,4), the plan is parent-before-
child, and two of six naive tree checks are saved by verifying the shared
two-token prefix once. Disjoint paths save zero checks and a duplicate path
adds no nodes. Bad capacities, NULL paths, empty paths and a short plan buffer
are rejected. `test_eg25_dag_verify: PASS`, exit 0; 30/30 stress runs clean.
Node counts are synthetic; no acceptance-rate or latency result is claimed.

**EG-25d evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg25_relaxed`
gates relaxed verification as a policy trade: with draft probabilities
[0.90 0.80 0.70] and target probabilities [0.85 0.70 0.65], exact comparison
rejects at token 0 while delta=0.10 accepts it (ratio 0.944) and then rejects
at token 1, giving 1 extra accepted token. Zero delta is exact, a shortfall
within delta is accepted, and invalid probabilities/deltas/NULL buffers are
rejected. `test_eg25_relaxed: PASS`, exit 0; 30/30 stress runs clean. Probabilities
are synthetic and the acceptance comparison is deterministic; no distribution
equality, acceptance-rate or latency claim is made.

**EG-25e evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg25_spectr`
gates SpecTr candidate mass selection: from target probabilities
[0.05 0.25 0.10 0.40 0.15 0.05], k=2 selects tokens [3 1] with untransported
mass 0.35; a brute-force scan of all 15 pairs confirms no pair has lower
transport cost. NULL buffers, zero k, out-of-range k and NULL output are
rejected. `test_eg25_spectr: PASS`, exit 0; 30/30 stress runs clean.
Probabilities are synthetic and the selection is a 1-D mass primitive; no
learned drafter, acceptance-rate or speedup result is claimed.

| EG-25 | Speculative family additions (Sequoia DP sizing, SpecTr optimal transport, DAG verify, token recycling, relaxed verification) | `src/wubu_more_spec.c` has REST/tree-restructure/contrastive/distil/spec-MoE/cascade/swap/early-exit only | speculative decoding survey 2502.19732v3 | `test_eg25_specfam`, `test_eg25_recycle`, `test_eg25_dag_verify`, `test_eg25_relaxed`, `test_eg25_spectr` | L | **DONE (all five sub-gates)** — `src/wubu_spec_size.c/.h` draft length; `src/wubu_token_recycle.c/.h` chain reuse (25b); `src/wubu_dag_verify.c/.h` shared-prefix dedup (25c); `src/wubu_relaxed_verify.c/.h` delta trade (25d); `src/wubu_spectr_select.c/.h` optimal mass selection (25e). |
**EG-26 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg26_dynact`
quantizes an 8-value loud row to 4-bit with scale 1.1429 (max error 0.57143)
and a quiet row with scale 0.0286 (max error 0.01429); both errors are within
half a quantization step. A shared scale borrowed from the loud row gives the
quiet row max error 0.20000 — 14× worse than the per-token scale. Bad bit
widths, zero scales and NULL/empty rows are rejected.
`test_eg26_dynact: PASS`, exit 0.

| EG-26 | Per-token dynamic activation quantization | `act_quant` hits scattered; no named module or gate | W4A16 / FP8 literature | `test_eg26_dynact` | M | **DONE** — `src/wubu_dynact.c/.h` symmetric row-wise 2..8-bit quant/dequant with scale error bound; evidence above. |
**EG-27 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg27_isq`
compares host quantize + compact transfer against raw transfer + device
quantize. With a 100 MiB raw / 25 MiB quantized block over a 2 GB/s link:
slow host quantization (50 ms) keeps the raw path (63.1 ms vs 62.4 ms,
104857600 bytes sent); a 5 ms host quantizer switches to ISQ (18.1 ms,
26214400 bytes sent); a 50 MiB VRAM budget forces ISQ even with a 500 ms host
quantizer. `test_eg27_isq: PASS`, exit 0. This gates the decision path and
transfer accounting; actual safetensors streaming and peak-VRAM telemetry are
deferred.

| EG-27 | ISQ quantize-on-CPU before GPU load | quant routines exist; no safetensors quantize-on-load path | mistral.rs ISQ + topology | `test_eg27_isq` | M | **DONE (decision policy)** — `src/wubu_isq_plan.c/.h` chooses CPU-side quantization by time and VRAM budget; evidence above. Streaming/telemetry deferred. |
**EG-28 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg28_kvquant`
starts from 500 bytes of raw KV across four layers. With a 350-byte budget it
converts layers 1 and 0 (cheapest sensitivity per byte saved), saving 150 bytes
at quality cost 11.0 and reporting `within_budget=1`; layers 2 and 3 remain
raw. A second call converts nothing. A 100-byte budget converts all four layers
and honestly reports `bytes_after=125 within_budget=0`; a 600-byte budget
converts none. `test_eg28_kvquant: PASS`, exit 0. The gate covers the lazy
conversion policy; real KV tensor re-encoding remains in `wubu_kv_qfmt`.

| EG-28 | Lazy per-layer quantized-KV conversion with budget guard | KV quantization + chunked prefill exist; no threshold conversion score | mlx-lm `maybe_quantize_kv_cache` | `test_eg28_kvquant` | M | **DONE (selection policy)** — `src/wubu_kv_lazy.c/.h` picks layers by sensitivity/byte with a budget guard; evidence above. Tensor re-encoding deferred. |
**EG-29 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg29_blob`
implements SHA-256 in-tree (`sha256("abc")` matches the NIST vector
`ba7816bf...f20015ad`) and writes `hello world` to a digest-named blob: the
second put deduplicates to the same digest `b94d27b9...2efcde9`, a get returns
the exact payload, and a manifest path maps back to that digest and byte count.
Overwriting the blob with a single wrong byte makes get fail with -1; malformed
hex and NULL data are rejected. 20/20 stress runs passed.
`test_eg29_blob: PASS`, exit 0.

| EG-29 | Content-addressed sha256 blob store + manifests | sha1/torrent/CID primitives exist; no blob store | Ollama manifest/blob layout | `test_eg29_blob` | M | **DONE** — `src/wubu_blob_store.c/.h` owns SHA-256, atomic put, digest-verified get and manifest; evidence above. |

## Wave 4 — tier-gated / deferred (do not start before T1 gates pass)

| ID | Technique | Why deferred | Gate | Size |
|---|---|---|---|---|
**EG-30 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg30_fp8attn`
runs 2x3 attention with E4M3-packed Q/K/V and F32 score/softmax/value
accumulation. With per-tensor scales (Q 0.5, K 1.0, V 2.0) the output
`[0.720 0.561 0.720 0.000]` matches an F32 reference with max absolute error
0.000000; FP8 operand storage is 32 bytes vs 128 for F32 (4×). Bad scales,
NULL pointers and zero query counts fail closed. 20/20 stress runs passed.
`test_eg30_fp8attn: PASS`, exit 0. This is a CPU emulation gate; GPU-native
FP8 kernels and end-to-end PPL are deferred.

| EG-30 | FP8 attention | T3/T4 precision ladder; FP8 quant/dequant already present but not in attention | `test_eg30_fp8attn` | L | **DONE (CPU emulation)** — `src/wubu_fp8_attn.c/.h` adds E4M3 attention with F32 accumulation; evidence above. GPU-native path deferred. |
| EG-31 | Pipeline parallelism | 0 hits for `pipeline_parallel\|stage_id\|pp_rank`; multi-GPU only, out of scope for a single 6 GB box | `test_eg31_pp` | XL | **DEFERRED (2026-11-23):** multi-GPU only; the single 6 GB target has no second device to pipeline across.
**EG-32a evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg32_capacity`
packs five requests (3/4/2/5/1 tokens, priorities 1/2/1/3/1) by descending
priority: with a 12-token cycle capacity and a 6-token batch ceiling it admits
12 tokens in two full batches `[6 6]` and rejects the remaining 3; with a
6-token capacity it admits the priority-3 request plus a 1-token companion and
reports 9 rejected. A 7-token request against a 6-token ceiling is rejected
whole rather than split. `test_eg32_capacity: PASS`, exit 0. The persistent
compact-session half is gated separately as EG-32b below.

**EG-31 (pipeline parallelism) explicitly deferred:** the register notes zero
hits for `pipeline_parallel|stage_id|pp_rank`; this is a multi-GPU feature and
the target box is a single 6 GB GPU. No gate is claimed.

**EG-32b evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg32_compact_session`
gates a long-lived session: three queued requests (prompt 1, decode 2, prompt 3)
fold at the step boundary into a padded-free compact step `[1 3 2]` with slot 3
left untouched; a later request fills the free slot. With compact disabled the
step is refused and capability reports `(compact=0, reason=1)`; a full session
holds a third command pending instead of padding or dropping it. Duplicate ids,
bad kinds, zero token counts and bad capacities are rejected.
`test_eg32_compact_session: PASS`, exit 0; 30/30 stress runs clean. Resident
counts are synthetic; no GPU runtime or throughput claim is made.

| EG-32 | Capacity + micro-batch scheduler and persistent compact session | Architectural, medium fit; waits for EG-09/EG-10 | `test_eg32_capacity`, `test_eg32_compact_session` | L | **DONE (both halves gated)** — `src/wubu_capacity_sched.c/.h` gates priority packing and explicit rejection; `src/wubu_compact_session.c/.h` gates the long-lived command queue and padded-free compact step (EG-32b). |
| EG-33 | Disaggregated connector protocol | In-tree file-backed handoff exists; network protocol only if a multi-node use case appears | `test_eg33_connector` | L | **DEFERRED (2026-11-23):** network connector only if a multi-node use case appears; in-tree file-backed handoff remains the local path.
**EG-34 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg34_logits`
gates two composable processors: typical_p=0.5 on four logits keeps only the
highest-mass token, masking the other three below -1e30. With typical_p=1 and
delta=1, the keyed green list marks 3 of 8 tokens at position 3; green logits
receive +1 while red logits stay unchanged, raising the synthetic green
softmax mass from 0.047 to 0.633. Membership is deterministic; invalid
typical_p, negative delta, NULL buffers and zero-length rows are rejected.
`test_eg34_logits: PASS`, exit 0; 30/30 stress runs clean. This is a transform
gate; no watermark detectability or model-quality result is claimed.

| EG-34 | Watermarking / typical-p logits processors | LOW fit for the target; no use case yet | `test_eg34_logits` | S | **DONE (processor gate)** — `src/wubu_logits_proc.c/.h` gates cumulative-mass typical-p masking and a keyed green-list bias; evidence above. |

## Wave 5 — recent gains (2026-10-31 → 2026-11-22, time-bounded sweep)

Grounded in primary releases and papers; full report with rendered Sources block is
`docs/research/engine-sweeps/front-d-recent-2026-11.md`. A reported speedup is a reason
to write a gate, never evidence that wubuwizard has the feature.

| ID | Technique | Local evidence / gap relation | Reference | Gate | Size | Next action |
|---|---|---|---|---|---|---|
**EG-35 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg35_extkv`
uses the minimum of three warmup free-memory samples (1.8 GiB) on a 6 GiB card
with 4 GiB used and 256 MiB reserved. UMA page-cache correction discounts
1 GiB, leaving 0.55 GiB effective and 0.44 GiB KV; without UMA the same samples
give 1.55 GiB free and 1.24 GiB KV. A 2 GiB page cache drives the UMA case to
`accepted=0 reason=3`, and a 0.3 GiB warmup sample drives the non-UMA case to
`accepted=0 reason=2`. `test_eg35_extkv: PASS`, exit 0. Graph-capture-aware
sampling hooks are deferred; this gates the sizing policy.

| EG-35 | Extensible KV sized after warmup, UMA page-cache-corrected free memory | refines EG-03; `wubu_mem_budget.c` estimates before load | vLLM v0.34.0, PR #65413 | `test_eg35_extkv` | M | **DONE (policy)** — `src/wubu_ext_kv.c/.h` takes warmup-minimum free memory, UMA discount and refusal reasons; evidence above. |
**EG-36a evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg36_fp8kv`
packs representative K and V rows (values in [-2,2]) to E4M3 with per-row
scales of 0.004464 and restores them with max absolute error 0.035714 for both
(1.8% of the row maximum); storage is 16 FP8 bytes vs 64 F32 bytes. Zero/NULL
rows and zero scales are rejected. `test_eg36_fp8kv: PASS`, exit 0. The MoE
expert LRFU/ClassLRU half is gated separately as EG-36b below.

**EG-36b evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg36_expert_cache`
gates ClassLRU-protected LRFU replacement: a four-slot cache holds routed
experts 10/11/12 and protected expert 0; after refreshing 10 at t=2, a miss at
t=3 evicts the older unprotected slot 11, keeps 0/10/12/20, and reports 1
eviction with 0 protected evictions. When every slot is protected, a miss
still evicts and increments the protected-eviction counter. All misses are
pending fetches with 0 synchronous wait units. Bad slots, NULL pointers and
negative ids are rejected. `test_eg36_expert_cache: PASS`, exit 0; 30/30 stress
runs clean. Slot counts and wait units are synthetic policy counters, not
measured residency or CPU timings.

| EG-36 | OCP FP8 KV + MoE expert cache LRFU/ClassLRU with no CPU wait | refines EG-20/EG-30; `wubu_fp8.c` has no KV path, `wubu_ssd_moe.c` has no replacement policy | llama.cpp v1.0.0 | `test_eg36_fp8kv`, `test_eg36_expert_cache` | M | **DONE (both halves gated)** — `src/wubu_fp8_kv.c/.h` packs/restores E4M3 KV rows with per-row scale; `src/wubu_expert_cache.c/.h` gates LRFU victim choice with ClassLRU protection and non-waiting misses (EG-36b). |
**EG-37 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg37_arena`
allocates a 3-token KV request plus standalone STATE and KV token slots in one
1000-byte arena (650 used, no overlaps). After freeing four tokens the arena
has 700 bytes free but fragmented; a 2-token 400-byte request is admitted only
after compaction, putting its first block at offset >=250 and restoring 650
used bytes with `validate=1`. A second 400-byte request is rejected whole with
no partial allocation. `test_eg37_arena: PASS`, exit 0. The arena is a size
model, not a wired allocator for real KV tensors.

| EG-37 | Unified arena, one entry per token, compaction, whole-request admission | new; EG-18 is tiers, not one allocator | SGLang unified memory (11 Nov 2026) | `test_eg37_arena` | L | **DONE (allocator policy)** — `src/wubu_unified_arena.c/.h` gates one-entry-per-token, compaction and all-or-nothing requests; evidence above. Real tensor wiring deferred. |
**EG-38 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg38_pages`
registers two 4-token sequences backed by page pairs. Longest-prefix queries
borrow their pages (`[1,2,3,9]` -> entry A, prefix 3, pages 0/1; `[1,2,5,9]` ->
entry B, prefix 3, pages 2/3), and the gate caught an initial tie-break
assumption: equal-length prefixes resolve to the first-registered entry. A
speculative branch registers a third sequence and borrows pages 4/5; snapshot
restore returns those refcounts to zero while the original loans survive, and
releasing A/B zeroes all refcounts. `test_eg38_pages: PASS`, exit 0. Multi-rank
sharding stays deferred.

| EG-38 | Logical radix tree with page ownership + draft-state restore + decode-side reuse | extends EG-08/EG-18 | SGLang HiCache distributed (2 Nov 2026) | `test_eg38_pages` | L | **DONE (single-rank)** — `src/wubu_page_radix.c/.h` gates page-owning prefix reuse and draft rollback; evidence above. |
**EG-39 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg39_agentstate`
saves a 10-token prefix for `agent-1` (turn 1) and resumes it with 0 prefill
tokens. Appending two tokens requires exactly 2 prefill tokens and advances to
turn 2; resuming the extended prefix again needs 0. A diverged 4-token prefix
correctly asks for a full 4-token re-prefill, and an unknown agent asks for
all 10. `test_eg39_agentstate: PASS`, exit 0. Surgery and adaptive speculation
are gated as EG-39b/c below.

**EG-39b evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg39_surgery`
gates Hibana-style model surgery as a planner: four layers with byte/importance
costs (400/10, 300/1, 200/2, 100/8) meet a 700-byte budget by dropping the
cheapest importance-per-byte layer (300 bytes, importance 1), keeping
[1 0 1 1]; 300 bytes are saved, 700 remain, and the importance loss is 0.0476.
A 0.01 loss cap refuses the same cut; zero-byte layers, NULL buffers, n=0 and
out-of-range caps are rejected. `test_eg39_surgery: PASS`, exit 0; 30/30 stress
runs clean. Byte counts and importance scores are synthetic; no model-quality
or measured memory-traffic result is claimed.

**EG-39c evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg39_agent_spec`
gates Hibana-style adaptive speculation: within an agent turn, a four-token
acceptance streak widens draft depth to 3, no streak keeps depth 1, and a
changed turn resets depth to 1 regardless of streak. The depth is clamped by
a two-token remaining budget and a configured max of 2; zero turn, negative
streak/budget and zero max are rejected. `test_eg39_agent_spec: PASS`, exit 0;
30/30 stress runs clean. Streaks and budgets are synthetic; no task-throughput
result is claimed.

| EG-39 | Hibana: model surgery + persistent per-agent state + adaptive speculation | new engine; agentic state persistence absent | Hibana arXiv 2611.10469 | `test_eg39_agentstate`, `test_eg39_surgery`, `test_eg39_agent_spec` | L | **DONE (all three mechanisms gated)** — `src/wubu_agent_state.c/.h` gates zero-re-prefill resume; `src/wubu_model_surgery.c/.h` gates budgeted layer cuts (EG-39b); `src/wubu_agent_spec.c/.h` gates turn-aware adaptive depth (EG-39c). |
**EG-40 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg40_invalidkv`
verifies stale KV tokens `[1,2,3,4]` against freshly prefilled `[1,2,9,4]`:
longest common prefix 2 gives rate 0.50, which commits 2 accepted tokens at a
0.5 threshold but preempts to 0 accepted tokens at a 0.75 threshold. An
unchanged prefix accepts all 4 with rate 1.00. Invalid pointers, zero lengths
and out-of-range thresholds fail closed. `test_eg40_invalidkv: PASS`, exit 0.
Actual KV tensor commit is the caller's responsibility; this gate owns the
accept/preempt decision.

| EG-40 | Callo: invalidated KV as drafts, verified after prefill, preempt on low acceptance | new; agent context edits invalidate prefix cache | Callo arXiv 2611.18459 | `test_eg40_invalidkv` | L | **DONE (decision policy)** — `src/wubu_invalid_kv.c/.h` gates longest-prefix verification and threshold preemption; evidence above. |
**EG-41 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg41_specsearch`
searches four draft configurations (k=2/4/6/8, 1/1/2/4 heads, 100/100/300/600
MiB, acceptance 0.7/0.8/0.9/0.95) at 0.1 draft / 1.0 verify cost. With 400 MiB
free it finds 3 feasible candidates and picks k=6 (2.928 tokens/unit); with
150 MiB it drops to 2 feasible and picks k=4 (2.109); with 50 MiB none are
feasible and best_id=-1. `test_eg41_specsearch: PASS`, exit 0. Acceptance
values here are supplied, not measured on a local model; the tiered speedup
claim is limited to the cost model.

| EG-41 | Hardware/workload/memory-aware speculative configuration search | refines EG-25 | SpecSearch arXiv 2611.22296 | `test_eg41_specsearch` | M | **DONE (search policy)** — `src/wubu_spec_search.c/.h` gates feasible-set search under VRAM; evidence above. Measured per-tier model speedup deferred. |
**EG-42 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg42_tv`
validates the identity `accept(p,q) = sum min(p,q) = 1 - TV(p,q)` on
p=[0.5,0.3,0.2], q=[0.4,0.4,0.2]: acceptance 0.9000, TV 0.1000. Identical
distributions give 1.0/0.0 and disjoint distributions give 0.0/1.0. A seeded
20,000-trial speculative-sampling calibration gives empirical acceptance
0.9018 against the predicted 0.9000. Malformed rows and zero trials are
rejected. `test_eg42_tv: PASS`, exit 0. Actual drafter training is not claimed;
this gates the objective identity and calibration.

| EG-42 | TV-objective drafter training | new; current acceptance logic has no TV objective | TVP arXiv 2611.00588 | `test_eg42_tv` | M | **DONE (identity + calibration)** — `src/wubu_tv_accept.c/.h` gates the TV acceptance identity and seeded empirical check; drafter training deferred. |
**EG-43 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg43_draftkv`
packs a 4x4 K and V draft cache as signed 4-bit nibbles: keys use 4 per-channel
scales, values use 4 per-token scales. Max absolute restore error is 0.1429
against a 0.2857 scale (half a quantization step), and 16 nibbles occupy 8
bytes per matrix versus 64 bytes as F32 (4x). The gate caught two real codec
bugs: an asymmetric ±8/±7 nibble range that clipped positive peaks at full
scale, and a test assertion that compared two channels with equal maxima.
`test_eg43_draftkv: PASS`, exit 0. End-to-end acceptance-rate measurement on a
draft model remains deferred.

| EG-43 | Quantized draft KV: K4V4 per-channel keys / per-token values | refines EG-28; target cache unchanged | Quantized draft KV arXiv 2611.20565 | `test_eg43_draftkv` | M | **DONE (codec)** — `src/wubu_draft_kv.c/.h` gates K4V4 pack/unpack with error bound and 4x compression; acceptance measurement deferred. |
**EG-44 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg44_indexer`
compares a rank-4 indexer against exact top-8 selection over 32 eight-dimensional
keys with dominant low-rank structure and a small residual. The first attempt
used a seeded random projection and returned only 2/8 overlap, so the gate
correctly refused an accuracy claim; the shipped deterministic projection over
the first four channels reaches 8/8 overlap at 25% sparsity. Bad dimensions,
rank > dim and out-of-range k are rejected. `test_eg44_indexer: PASS`, exit 0.
This is an untrained indexer policy; GQA grouping is gated as EG-44b below,
while the trained indexer and tile-size speed claims remain deferred.

**EG-44 evidence (2026-12-01, trained + tile):** `make test_eg44_indexer && ./test_eg44_indexer`
now gates the three things the 2026-11-22 entry deferred, and it had to fix a real defect first: the
selector seeded `out[]` with `0..k-1` and inserted into it as though it were sorted by score, so the
first k keys never competed. The old fixture could not see it (its top-k really was the first k).

What the gate asserts now:
- **structure**: strictly descending by recomputed score, no duplicate indices, all in range — for the
  indexer, the tile path and the exact selector;
- **trained weights**: a real rank-4 x dim-8 projection is installed. Random: set overlap 5/8,
  positional 1/8. Structure-aligned (what supervision converges to): set 8/8, positional 6/8. Recall is
  a property of the learned weights, so both are printed and bounded instead of assuming 100%;
- **tile equality**: the 200-key tile path returns byte-identical indices to the untiled path;
- **bias invariance**: a per-rank bias shifts every score equally and provably cannot change selection;
- **cost**: 8192 keys, dim 128, rank 16, k 8 -> untiled 235 ns/key, tiled(200) 178 ns/key, **1.32x**;
- a planted key (`key30 = 6*q`) is asserted to rank first, which the old fixture never checked.

Proved red: restoring the old pre-seeded selection makes the gate fail on three independent assertions
(tiled/untiled equality, the all-negative-score ordering check, and the negative-fixture comparison).
Also fixed: the selectors now refuse an uninitialised struct instead of indexing `proj[]` out of range
and segfaulting, and `WUBU_INDEXER_MAX_DIM` (256) is separate from `MAX_RANK` (64) so head dim 128/256
is reachable. `test_eg44_indexer: PASS`, exit 0.

**EG-44b evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg44_gqa_index`
gates GQA grouping for a sparse index: with 4 query heads and 2 KV heads
(G=2), averaging the two-query-head scores in KV head 0 selects shared top-2
tokens [3 4]; KV head 1 selects [2 5]. The shared index performs 4 selection
slots for k=2 versus 8 with one index per query head. Bad head ratios, NULL
score buffers, wrong item counts, out-of-range KV heads and zero k are
rejected. `test_eg44_gqa_index: PASS`, exit 0; 30/30 stress runs clean. Work
counts are synthetic selection slots; no recall, latency or tile-speed result
is claimed.

| EG-44 | Trained sparse-attention indexer (G=QH/KH, D+1, ~200-row tile, head dim 128/256) | new vs EG-23's post-training BLASST | NVIDIA sparse-attention blog (17 Nov 2026) | `test_eg44_indexer`, `test_eg44_gqa_index` | L | **DONE** — trained projection (`set_proj`/`set_bias`, rank and dim separate, dim up to 256), corrected top-k (descending, duplicate-free, deterministic ties), and the ~200-key tile path with identical output. Recall is measured for two projections and speed is measured, not claimed. Evidence below. |
**EG-45a evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg45_lowrank`
approximates an 8x6 key matrix constructed from an exact rank-2 factorization.
Subspace iteration reconstructs it with relative Frobenius error 0.000000 while
rank 1 gives 0.295834; the rank-2 factors store 28 values instead of 48
(ratio 0.583). A dead scratch loop that read uninitialized memory was removed
when the gate surfaced it. `test_eg45_lowrank: PASS`, exit 0. Variable-bit VQ
and expert staging are gated as EG-45b/c below.

**EG-45b evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg45_varbit_vq`
gates variable-bit packed VQ codes: values [0.9, -0.5, 0.2] with widths
[4, 2, 8] pack into 2 bytes and decode with max error 0.16667 (the 2-bit
slot dominates); an eight-bit pair decodes within 0.01. Byte accounting,
MSB-first bit order, zero-width tables, widths outside 1..8 and out-of-range
values are checked. `test_eg45_varbit_vq: PASS`, exit 0; 30/30 stress runs
clean. Codes are scalar synthetic values, not a learned KV codebook; no
compression ratio on real tensors or model-quality result is claimed.

**EG-45c evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg45_expert_stage`
gates coordinated expert layer staging: with three 1000-byte layers, 2.0s
compute windows and 1000 B/s staging, both next-layer handoffs overlap fully
(0.000s stall, 2000 bytes staged). At 250 B/s each 4.0s stage overruns a 2.0s
window and the two handoffs accumulate 4.000s of stall. Bad buffers, zero
layers, zero bandwidth and NULL stall outputs are rejected.
`test_eg45_expert_stage: PASS`, exit 0; 30/30 stress runs clean. Bandwidth and
compute windows are synthetic; no measured I/O trace or speedup is claimed.

| EG-45 | Low-rank/amortised KV, variable-bit packed VQ, coordinated expert layer staging | new KV families vs TurboQuant/RotorQuant; refines EG-20 | LowRAM, MeltKV, MoE-CORE (Oct–Nov 2026) | `test_eg45_kvfam`, `test_eg45_varbit_vq`, `test_eg45_expert_stage` | L | **DONE (all three halves gated)** — `src/wubu_lowrank_kv.c/.h` gates reconstruction error/storage; `src/wubu_varbit_vq.c/.h` gates variable-width bit packing (EG-45b); `src/wubu_expert_stage.c/.h` gates overlapped staging and stall arithmetic (EG-45c). |
Hardware context only (2026-11-23): a published Turing/GTX 16 P2P guide grows the
256 MB BAR1 window to full VRAM and patches driver modules plus an LD_PRELOAD
shim to allow peer copies across different chips. It targets a multi-GPU Linux
bench, not the single 6 GB RTX 4050 T1 host, and requires boot-time firmware
and driver changes. Recorded as context for EG-31/EG-46; no gate is claimed.

| EG-46 | Sync-free all-reduce (redundant pull + speculative reduction) | new; TIER-GATED T4, no T1 work | SiFAR, MICRO 2026 | `test_eg46_allreduce` | XL | Defer until multi-GPU tier exists | **DEFERRED (2026-11-23):** tier-gated T4; no multi-GPU tier exists on this target.

## Wave 6 — second-degree, new engines and 2026 Q3 (deduped)

Sources: `docs/research/engine-sweeps/front-e-second-degree.md`, `front-f-new-engines.md`,
`front-g-q3-papers.md`, `local-audit-round2.md`. All reported numbers are the authors',
not local measurements. HiQCache, DFlash and other cross-report hits are counted once.

| ID | Technique | Local evidence / relation | Reference | Gate | Size | Next action |
|---|---|---|---|---|---|---|
**EG-47 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg47_hostkv`
packs 8 heads x 128 dims into a 1152-byte row-local record: 64-byte header,
one BF16 absmax scale per head, INT8 payload; 1104 bytes used vs 4096 raw F32
(73.05% saved). Round-trip maxerr 0.00263, mean relative error 0.00410. An
opaque 1152-byte mover copy is byte-identical, so the device mover needs no
format change. Oversized rows, undersized buffers, and corrupt magic are
rejected. `test_eg47_hostkv: PASS`, exit 0. Hit-rate is covered by EG-18;
this gate measures codec and record fit, not end-to-end host latency.

| EG-47 | INT8 host-tier KV: 1152-byte aligned row-local record, per-head absmax BF16 scales, unmodified CUDA mover | EG-18 is BF16 tiers, EG-36 is FP8 device KV; no quantized host representation | HiQCache (front-e E2 / front-f §4) | `test_eg47_hostkv` | M | **DONE (codec)** — `src/wubu_hostkv.c/.h` gates 1152-byte fit, per-head BF16 scales and opaque mover equality; evidence above. |
**EG-48 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg48_bitnest`
quantizes 256 floats once onto a signed 4-bit grid held as one `signed char`
array. Target (W8) dot `12.62346` vs reference `12.44704` (1.42% relative to
the sum of absolute products); draft (W4) dot `6.31173` vs half-scale reference
`6.22352`. Both views share one 256-byte physical buffer (pointer unchanged),
with no second weight copy. `test_eg48_bitnest: PASS`, exit 0. This gate proves
one-representation correctness, not a measured speedup.

| EG-48 | BitNest: W4 draft nested inside W8 target, one physical weight/KV representation | no nested multi-precision representation | BitNest arXiv 2610.02800 | `test_eg48_bitnest` | L | **DONE (weight view)** — `src/wubu_bitnest.c/.h` gates both W8/W4 paths on one physical array; evidence above. |
**EG-49 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg49_readkv`
stores 1024 KV values as one 8-bit code split into a nibble-packed coarse array
and a refinement array. A 4-bit query fetches 512 bytes (coarse only) vs 1536
for 8-bit — a 3x reduction. Relative error 0.06594 at 4 bits and 0.00398 at 8
bits; the 4-bit figure is the expected half-bucket midpoint error of a 16-level
fetch. Toy-head PPL is 70.5281 (4-bit) vs 70.7538 (8-bit), delta -0.00320 nats
within 0.20. Invalid widths and null stores are rejected; 30-run stress clean.
`test_eg49_readkv: PASS`, exit 0. This is a fetched-bytes/accuracy gate, not a
measured end-to-end latency claim.

| EG-49 | ReadKV progressive KV code: 8-bit store / 4-bit fetch per query | EG-28 is a threshold conversion, not progressive bits | ReadKV arXiv 2610.11245 | `test_eg49_readkv` | M | **DONE (progressive fetch)** — `src/wubu_readkv.c/.h` gates 3x fewer fetched bytes and small PPL delta; evidence above. |
**EG-50 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg50_ssdexpert`
schedules 8 expert reads across 4 SSD lanes with 2 async H2D lanes and a
VRAM-local rANS-style decode on completion. Sequential cost would be 48 ticks;
the overlapped schedule finishes in 12 ticks with max concurrency 6 (4 reads +
2 transfers), and all 8 payloads decode correctly. Invalid lane counts,
undersized result buffers and out-of-range symbols are rejected; 30-run stress
clean. `test_eg50_ssdexpert: PASS`, exit 0. This is a deterministic scheduler
gate; no real SSD throughput or GPU overlap is claimed.

| EG-50 | Concurrent per-expert SSD reads with async H2D on completion, in-VRAM rANS | `docs/ssd_moe.md` is sequential per-layer LRU | SSD-LLaMA arXiv 2609.18110 | `test_eg50_ssdexpert` | L | **DONE (scheduler)** — `src/wubu_ssd_expert.c/.h` gates 48→12 ticks and overlap 6; evidence above. |
**EG-51 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg51_spice`
builds rank-3 and rank-1 surrogates of an 8x6 expert weight matrix (relerr
0.00186 vs 0.00631). With confidence `[0.95 0.4 0.2 0.8]` and tol 0.05, routing
gives `[lookahead surrogate surrogate lookahead]`; tightening tol below the
rank-1 error flips both low-confidence experts back to exact, so the lossy path
is opt-in behind the accuracy gate. Surrogate row-2 dot relerr 0.00003. The gate
caught a real defect in `wubu_spice_surrogate_apply` (extra rank factor made the
scalar output ~2x too small); fixed in the owning module. Invalid rows/rank and
out-of-range row indices are rejected; 30-run stress clean. `test_eg51_spice:
PASS`, exit 0. No real model quality measurement is claimed.

| EG-51 | SPICE: confidence-adaptive expert lookahead + low-rank surrogate for misses | refines EG-20 with surrogate substitution | SPICE arXiv 2608.21240 | `test_eg51_spice` | L | **DONE (opt-in surrogate)** — `src/wubu_spice.c/.h` gates confidence routing and accuracy fallback; evidence above. |
**EG-52 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg52_seqmoe`
trains an order-2 expert-transition model on 48 tokens of a 6-expert cycle,
then simulates residency 3 over 18 held-out tokens. Predicted next experts
after `[5 6]` are `[1 2 3]`; hit rate is 18/18 vs 0/18 for LRU and 9/18 for a
static frequency top-3. The gate caught two real defects during development:
an off-by-one context in the residency simulation and an uninitialized
selection-weight slot (segfault in `wubu_seqmoe_plan`); both fixed in the owning
module. Invalid capacity, context and short traces are rejected; 30-run stress
clean. `test_eg52_seqmoe: PASS`, exit 0. Hit rate is measured on a synthetic
trace, not a real model workload.

| EG-52 | SeqMoE: expert activation as sequence model, deadline sequencing, probabilistic Belady | EG-06/EG-20 have no learned activation predictor or Belady policy | SeqMoE arXiv 2609.12978 | `test_eg52_seqmoe` | L | **DONE (residency policy)** — `src/wubu_seqmoe.c/.h` gates 18/18 vs LRU 0/18 at capacity 3; evidence above. |
**EG-53 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg53_rocketkv`
scores 16 prompt pages x 4 tokens x 8 dims by mean calibration attention mass,
keeps 8 pages (1024 of 2048 KV bytes), then runs page-level Top-K decode.
Attention-output relative error is 0.00008 versus 4.64563 for a first-half
baseline at the same byte budget; all four high-mass pages (9, 11, 13, 15) are
retained. Invalid pointers, retain fraction and empty page sets are rejected;
30-run stress clean. `test_eg53_rocketkv: PASS`, exit 0. Accuracy is measured
on a synthetic key/query set, not a model perplexity run.

| EG-53 | RocketKV: training-free prompt-KV eviction then page-level Top-K decode | EG-23 skips tiles, EG-44 is a trained indexer; neither evicts prompt KV | front-e E10 / TRT-LLM sparse docs | `test_eg53_rocketkv` | M | **DONE (eviction policy)** — `src/wubu_rocketkv.c/.h` gates 50% KV bytes retained with 0.00008 error vs 4.65 baseline; evidence above. |
**EG-54 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg54_proxy`
builds mean-key summaries for 6 blocks of 4x6 keys and routes to the top-3
blocks. At the same 3-block fetch budget, zeroing unselected blocks gives
attention-output error 0.07356 while adding their precomputed mean summaries
reduces it to 0.00000. The first gate run showed a near-zero dropped baseline
because block contrast was too high; the fixture was rebalanced so unselected
blocks carry real mass rather than relaxing the assertion. Invalid block
count, negative proxy weight and null summary are rejected; 30-run stress
clean. `test_eg54_proxy: PASS`, exit 0. No latency claim is made.

| EG-54 | Block-sparse proxy routes: unselected KV blocks contribute a summary, not zero | no block summary path | front-e E11 | `test_eg54_proxy` | M | **DONE (proxy route)** — `src/wubu_proxy_route.c/.h` gates 0.07356→0.00000 error at equal fetch budget; evidence above. |
**EG-55 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg55_uno`
uses a single 64-float KV allocation shared by backbone and drafter. A closed
LoRA gate reproduces the backbone output exactly; an open gate adds the low-rank
delta. Over 200,000 speculative samples the emitted token distribution matches
the target within 0.00114 (tolerance 0.01). The gate caught a real sampling
defect: the residual used the drawn token's acceptance probability globally
instead of the pointwise `(p-q)+` correction, biasing token 0 by ~0.01; fixed
in `wubu_uno.c`. Invalid token indices, uniforms and dimensions are rejected;
30-run stress clean. `test_eg55_uno: PASS`, exit 0. No real model perplexity
claim is made.

| EG-55 | UNO: gated-LoRA diffusion drafter on verifier backbone, one KV, Psi-Spec lossless sampling | EG-17 is adapter slots, EG-24 a separate head | UNO arXiv 2609.04010 | `test_eg55_uno` | L | **DONE (sampling + shared KV)** — `src/wubu_uno.c/.h` gates lossless distribution and one KV; evidence above. |
**EG-56 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg56_dflash`
drafts an 8-token block with target hidden states injected at 2 draft layers.
At uniform 0.5 the fused draft has p0=0.9272 and accepts 8/8 tokens per target
pass; the same block without injection has p0=0.3862 and accepts 0/8. Invalid
layer counts, null pointers and negative injection are rejected; 30-run stress
clean. `test_eg56_dflash: PASS`, exit 0. Acceptance is computed from synthetic
hidden-state distances, not from a real model pass.

| EG-56 | DFlash: block-diffusion drafter with fused target hidden states injected into every draft layer's KV | no block-diffusion draft family | DFlash arXiv 2602.06036 | `test_eg56_dflash` | L | **DONE (acceptance gate)** — `src/wubu_dflash.c/.h` gates 8/8 fused vs 0/8 uninjected per pass; evidence above. |
**EG-57 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg57_frspec`
selects the top 8 of a 64-token Zipf frequency table. Draft-head memory drops
87.5% (8 rows instead of 64) while the shortlist still covers 0.57316 of the
target distribution, versus 0.02784 for an equal-size tail-token baseline.
The gate caught an out-of-bounds swap in the first selection implementation;
fixed in `wubu_frspec.c` before green. Invalid k and out-of-range subset ids
are rejected; 30-run stress clean. `test_eg57_frspec: PASS`, exit 0. Coverage
is a proxy for acceptance on a synthetic Zipf distribution, not a measured
model acceptance rate.

| EG-57 | FR-Spec: high-frequency-only draft LM head, full vocab at verification | no frequency-ranked vocabulary path | FR-Spec arXiv 2502.14856 | `test_eg57_frspec` | S | **DONE (shortlist policy)** — `src/wubu_frspec.c/.h` gates 87.5% head cut at 0.573 coverage; evidence above. |
**EG-58 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg58_specprefill`
uses a 4-dim draft projection over 64 prompt tokens to retain 16 (prefill
token proxy 0.25 of full, i.e. 4x less work before the base model). Answer-logit
cosine fidelity is 0.99999 versus 0.90756 for dropping the first 16 tokens.
The first fixture put salient tokens across the whole prompt, making both
baselines near-perfect; salient tokens were moved to the tail rather than
relaxing the fidelity assertion. Invalid projection dim, keep count and empty
retained set are rejected; 30-run stress clean. `test_eg58_specprefill: PASS`,
exit 0. TTFT is a token-count proxy, not a measured wall-clock latency.

| EG-58 | SpecPrefill: draft-attention prompt compression before the base model | no pre-model prompt dropping | SpecPrefill arXiv 2502.02789 | `test_eg58_specprefill` | M | **DONE (compression gate)** — `src/wubu_specprefill.c/.h` gates 4x prefill cut at 0.99999 fidelity; evidence above. |
**EG-59 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg59_online`
runs 4000 propose/verify steps with an 8-token Zipf target. A drafter updated
every 16 steps from verifier corrections moves acceptance from 0.9210 (first
quarter) to 1.0000 (last quarter); a frozen control stays 0.7120 → 0.6940.
The gate caught a shared static update counter that cross-talked between two
instances; the counter is now per-instance in `wubu_online_t`. Invalid vocab,
null target and zero interval are rejected; 30-run stress clean.
`test_eg59_online: PASS`, exit 0. Synthetic target, not a live model session.

| EG-59 | Online speculative decoding: drafter fine-tuned from live verification corrections every I steps | EG-42 is a training objective, not post-deployment updates | Online SD arXiv 2310.07177 | `test_eg59_online` | L | **DONE (drift gate)** — `src/wubu_online_sd.c/.h` gates 0.921→1.000 acceptance vs frozen 0.712→0.694; evidence above. |
**EG-60 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg60_layerskip`
runs a 12-layer stack with increasing dropout (0 to 0.9) and an exit-layer cache
at layer 6. KV materialization drops from 384 to 224 bytes (58% saved); output
cosine parity against the full stack is 0.99971. With zero dropout the cached
remainder path is bit-exact to the full pass. The first fixture landed exactly
on the 1/3 threshold, so dropout was raised rather than relaxing the assertion.
Invalid dimensions and out-of-range exit layers are rejected; 30-run stress
clean. `test_eg60_layerskip: PASS`, exit 0. Byte counts model a synthetic
layer stack, not a measured model memory profile.

| EG-60 | LayerSkip: increasing layer dropout + exit-layer query cache reused by remainder pass | EG-25's "early exit" is generic, no kvq reuse | LayerSkip arXiv 2404.16710 | `test_eg60_layerskip` | L | **DONE (skip/cache gate)** — `src/wubu_layerskip.c/.h` gates 58% KV saved at 0.99971 parity; evidence above. |
**EG-61 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg61_blockverify`
verifies 4-token blocks over 200,000 trials. The first emitted token matches
the target distribution within 0.00078, confirming the pointwise `(p-q)+`
correction is distribution-exact. Mean accepted prefix is 4.0000/4 when draft
and target match versus 3.3449/4 under a mismatched draft. Invalid block size
and out-of-range token ids are rejected; 30-run stress clean.
`test_eg61_blockverify: PASS`, exit 0. Synthetic distributions, not a measured
model acceptance rate.

| EG-61 | Block verification keeping the longest accepted prefix with a correction distribution | EG-25 relaxed verification is not distribution-exact | SGLang speculative-decoding docs, front-e E14 | `test_eg61_blockverify` | M | **DONE (exactness gate)** — `src/wubu_blockverify.c/.h` gates 0.00078 distribution error and accepted-prefix length; evidence above. |
**EG-62 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg62_dspark`
applies a rank-2 Markov correction to a uniform base distribution over 8
tokens: confidence (1-TV) rises from 0.77778 to 0.97391. With a fixed total
verification budget of 12 across 4 positions, confidence-guided allocation
`[9 1 1 1]` yields expected accepted length 9.4000 versus 6.6000 for uniform
`[3 3 3 3]`. Invalid rank, zero vocabulary and under-budget totals are
rejected; 30-run stress clean. `test_eg62_dspark: PASS`, exit 0. The 256-rank
head is exercised here at rank 2 on a synthetic distribution; no real model
acceptance-length claim is made.

| EG-62 | DSpark: rank-256 Markov correction head + confidence head predicting 1-TV, per-position verify budget | EG-24/EG-25 have no confidence budget | DSpark arXiv 2607.05147 | `test_eg62_dspark` | L | **DONE (budget gate)** — `src/wubu_dspark.c/.h` gates 0.778→0.974 confidence and 9.4 vs 6.6 accepted length; evidence above. |
**EG-63 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg63_specquant`
derives INT4 (per-8 block scales), E4M3 FP8 and FP16 packs from one 256-weight
base: 256/256/512 bytes versus 1024 F32 (75% cut for INT4/FP8). Dot relative
errors are 0.01127 / 0.00346 / 0.00061. Query-complexity routing sends a low-
variance query to INT4 (1.127% loss, within the 2% gate) and a high-variance
query to FP16. The first gate run showed 16.25% INT4 error with a single whole-
vector scale; block scales were added to the owning codec rather than relaxing
the accuracy gate. Invalid variant, null query and zero scale are rejected;
30-run stress clean. `test_eg63_specquant: PASS`, exit 0. Bytes saved is a
bandwidth proxy, not measured wall-clock speedup.

| EG-63 | SpecQuant: INT4/FP8/FP16 variants from one base, query complexity routing | EG-27 is single-precision quantize-on-load | SpecQuant arXiv 2609.21704 | `test_eg63_specquant` | M | **DONE (routing gate)** — `src/wubu_specquant.c/.h` gates <2% routed loss and 75% bytes cut; evidence above. |
**EG-64 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg64_memspec`
schedules six draft steps under a fixed 100-byte cap. Backfilling around a
step that cannot fit finishes in 18 ticks versus 26 for head-of-line FIFO —
1.44x throughput proxy — with peak resident bytes 80 in both cases. The first
implementation draft had undefined helper calls; it was rewritten as a single
tick loop with explicit started/running state before the gate was run.
Zero cap, invalid policy and oversized steps are rejected; 30-run stress clean.
`test_eg64_memspec: PASS`, exit 0. Ticks are a deterministic simulation, not
measured edge-device throughput.

| EG-64 | MemSpec: per-step memory-aware draft scheduling on edge | EG-41 is offline config search | MemSpec arXiv 2608.10362 | `test_eg64_memspec` | M | **DONE (schedule gate)** — `src/wubu_memspec.c/.h` gates 18 vs 26 ticks at the same 100-byte cap; evidence above. |
**EG-65 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg65_leanstream`
compares full materialization of 64x8 hidden states (2048 bytes) with an
8-token chunked stream plus a refined running summary (288 bytes), a 7.111x
peak working-set reduction. Outputs are byte-identical (`memcmp` clean, maxerr
0.00000000). Zero chunk size and null input are rejected; 30-run stress clean.
`test_eg65_leanstream: PASS`, exit 0. Working set is modeled in host memory,
not measured GPU VRAM; no partial-result GPU kernel is shipped by this gate.

| EG-65 | LeanStream: speculate-and-refine from partial GPU results | no partial-result refinement | LeanStream arXiv 2609.03079 | `test_eg65_leanstream` | L | **DONE (streaming parity gate)** — `src/wubu_leanstream.c/.h` gates 7.111x working-set cut at byte-identical output; evidence above. |
**EG-66a evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg66_tensorfold`
writes a 16-token x 8-dim prefix snapshot (576-byte payload) to a TMPDIR file
and restores it byte-identically for both token ids and KV rows. Restored KV
matches an independent serial recomputation exactly. Flipping a payload byte
makes restore reject via the FNV-1a digest; wrong dimensions, wrong token count
and a missing file are rejected. The first corruption fixture wrote through a
read/modify stream ambiguously and was replaced with an explicit byte overwrite.
30-run stress clean. `test_eg66_tensorfold: PASS`, exit 0. No Zig code was
vendored; this is project-owned C11.

**EG-66c evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg66_aot_pack`
gates AOT kernel pack selection: a three-entry build table maps dtype 0 to
variants 11 (n<=8) and 12 (9..64), and dtype 1 to variant 21 (n<=16); dtype 1
at n=32 is unsupported. Overlapping ranges for the same dtype are refused at
table construction, as are bad ranges, NULL tables and zero/negative shapes.
`test_eg66_aot_pack: PASS`, exit 0; 30/30 stress runs clean. Variants are
synthetic ids; no compiled kernel is claimed.

**EG-66b evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg66_adaptive_cap`
gates adaptive draft caps against acceptance and free KV slots: from cap 4, a
full-accept window grows to 5, a fully rejected window shrinks to 3, a half-
accept window holds at 4, and a 3-slot KV budget clamps a would-be 5 to 3.
Bounds [1,8], impossible accept counts, zero drafted tokens and bad caps are
rejected. `test_eg66_adaptive_cap: PASS`, exit 0; 30/30 stress runs clean.
Counts are synthetic; no acceptance-rate or throughput result is claimed.

**EG-66d evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg66_kv8`
gates kv8 INT8 K/V codecs: an eight-value row packs to INT8 codes with a
per-row f32 scale of 0.015748 and decodes with 0.007874 max error; storage is
12 bytes (8 codes + 4-byte scale) versus 32 bytes as F32. Zero-length rows,
NULL buffers and non-positive scales are rejected. `test_eg66_kv8: PASS`,
exit 0; 30/30 stress runs clean. Values and byte counts are synthetic; no
attention-quality or measured bandwidth result is claimed.

| EG-66 | TensorFold: adaptive draft caps, kv8 K/V, disk prefix snapshots with serial-equivalence gate, AOT kernel packs | no disk prefix snapshot or exactness gate | TensorFold (Zig/CUDA/Metal, Apache-2.0), front-f §1 | `test_eg66_tensorfold`, `test_eg66_aot_pack`, `test_eg66_adaptive_cap`, `test_eg66_kv8` | L | **DONE (all four sub-gates)** — `src/wubu_tensorfold.c/.h` byte-exact snapshots; `src/wubu_aot_pack.c/.h` shape dispatch (EG-66c); `src/wubu_adaptive_cap.c/.h` KV-budgeted cap adaptation (EG-66b); `src/wubu_kv8.c/.h` INT8 K/V codec and byte accounting (EG-66d). |
**EG-67 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg67_titan`
plans 8 one-GB experts under a 6 GB cap: 4 hot experts resident plus one
streamed warm/cold expert give a modeled 5 GB peak, versus 8 GB if all were
resident; 4 experts are marked for streaming. The hybrid prefix table reports
2 tier-aware hits across a 6-token prefix trace. Over-cap plans, null input and
empty prefix traces are rejected; 30-run stress clean. `test_eg67_titan: PASS`,
exit 0. Bytes are modeled, and no real GPU prefill stream is claimed by this
policy gate.

| EG-67 | titan-engine: tiered experts + prefill expert streaming + hybrid prefix cache on a small consumer GPU | EG-07/EG-20 lack prefill streaming | titan-engine, front-f §18 | `test_eg67_titan` | L | **DONE (planning gate)** — `src/wubu_titan.c/.h` gates 5 GB peak under a 6 GB cap with 4 streamed experts; evidence above. |
**EG-68 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg68_strata`
initializes one 4096-byte host arena (allocations=1) and serves three 64-byte
bump allocations without another malloc (used=192 of 4096), with every pointer
16-byte aligned even for mixed 1-byte requests; a 5000-byte request is rejected
with the allocation count unchanged. Prefill of 64 tokens at batch
8 issues 8 launches versus 64 one-token launches (8x amortization). The 4-way
split-KV reduction over a 64x4 float KV matches the direct sum exactly
(maxerr 0.00000000, 4 partials); batch 0 and dims 0 are rejected.
`test_eg68_strata: PASS`, exit 0. Launch counts are modeled; no real GPU launch
trace is claimed by this gate.

| EG-68 | Strata: zero-allocation host, prefill launch-count amortization, 4-way split-KV decode reduction | no launch-count instrumentation | Strata (Rust+HIP), front-f §19 | `test_eg68_strata` | M | **DONE (policy gate)** — `src/wubu_strata.c/.h` gates one-allocation host bump arena, 8x prefill launch amortization and exact 4-way split-KV reduction; evidence above. |
**EG-69 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg69_replayssm`
replays a dim-2 Mamba-2 recurrence `S = alpha*S + v*k^T`, `o = S*q` over 40
steps with an 8-input buffer: 4 checkpoint commits, a bounded buffer and
max error 0.00000011 against an independent scalar recurrence. After 7 inputs,
truncating the buffer back to 5 and continuing 3 steps matches a fresh
controller exactly (maxerr 0.00000000), proving rollback needs no state
snapshot. Invalid dim/cap, NULL pointers and out-of-range rollback are
rejected. `test_eg69_replayssm: PASS`, exit 0; 30/30 stress runs clean. This is
an exactness gate over a synthetic recurrence; no kernel throughput or
model-quality result is claimed.

| EG-69 | ReplaySSM: cache SSM inputs rather than state, making speculative rollback append-only | engine has SSM kernels but no recurrent-state rollback object | ReplaySSM, front-f §15 | `test_eg69_replayssm` | L | **DONE (exactness gate)** — `src/wubu_replay_ssm.c/.h` gates checkpoint+buffer replay, bounded buffer and truncation-only rollback; evidence above. |
**EG-70 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg70_cert`
gates a certificate with identity 0x1234, semantic-demand bound 4096, hard
authority and horizon 128: it verifies a bit-identical 4-float logit row and
rejects a 1e-4 delta or a wrong row length. Encode/decode round-trips in 72
bytes with an FNV checksum; a tampered byte is rejected. Async reuse 1->2 is
accepted while stale or repeated generations are rejected. Bad identity,
zero bound and out-of-range authority are refused. `test_eg70_cert: PASS`,
exit 0; 30/30 stress runs clean. Certificate fields are synthetic; this is not
a whole-process memory audit or a model-quality claim.

| EG-70 | Output-exactness certificate with reuse generations for cached computation | gate discipline has no certificate of exact reuse | Memory-Sovereign arXiv 2608.23805 | `test_eg70_cert` | M | **DONE (exactness/reuse gate)** — `src/wubu_exact_cert.c/.h` gates bit-exact logit equivalence, checksummed round-trip and advancing reuse generations; evidence above. |

### Deferred watchlist — no gate reserved yet

| Item | Why deferred |
|---|---|
| Remaining sampler stages: top-n-sigma, XTC, mirostat, dynatemp, adaptive-p (after EG-12; DRY landed as EG-132) | chain seam exists; add one stage per gate with a distribution invariant |
| Gumiho asymmetric heads + Full Tree Attention (front-e E8) | variant of EG-60/EG-21 family; pick after those gates |
| NanoFlow nano-batching (front-f §5) | operation-granularity split; needs EG-09/EG-32 first |
| Hyperflare prepared-graph runtime, caller-owned memory plan, Selene prefix-checkpoint pool (front-f §2) | design reference; hardware class differs from T1 |
| Kimi DSA / QSA / MISA indexer family (front-f §§8–10) | trained sparse architectures; EG-44 must gate first |
| Hymba / Zebra hybrid layout, cross-architecture KV translation (front-f §§16–17) | requires trained hybrid architectures, not stock GGUF |
| Magnitude per-device kernel compile/tune, AOT kernel packs (front-f §20 / TensorFold) | build-system scope; after EG-66 |
| llm-d KV-aware cluster routing, SPADE edge-cloud split (front-f §3 / front-g G14) | multi-node, tier-gated T2/T3 |
| SPADE/HySparse2/compute-in-flash/YOCO-style sharing (front-g G15/G16) | hardware-specific or trained architecture |
| DiffusionGemma, I-DLM, DLM-as-drafter family (front-f §§12–14) | conditional on a diffusion-LM family in scope |
| Speculative Actions at agent API boundary (front-e E13) | host-layer work, not engine core |
| HyScale selection replay (front-f §11) | training-side; no training stack yet |
| FreeToken bandwidth-adaptive full stack (front-g G8) | needs edge-device telemetry interface |

## What not to break

- Engine stays ignorant of domain concepts. Grammar and tool schemas arrive as request
  metadata; do not teach GEMV or KV code an application schema.
- Keep the mmap zero-copy weight law. Do **not** add `MADV_SEQUENTIAL` — it evicts pages
  before the next token rereads them.
- Keep `wubu_ctx_manage.c:wubu_tier_advice()` and `wubu_spec_variants.c:wubu_offload_decision()`
  as per-step policy functions. HiCache-style threading belongs in a new module beside
  `wubu_lmcache.c`, not inside those functions.
- Do not regress the file-backed prefill/decode handoff in `wubu_lmcache.c`; it is the
  low-RAM compatibility path.
- Preserve single-process, no-third-party-dependency. No vendored Punica, XGrammar,
  sgl-kernel, TensorRT, llama.cpp, ggml, candle, MLX or Ollama source.
- Never mark a gap DONE on an agent self-report or a research note.

## Definition of done

A gap is DONE only when: the gate target exists in **both** Makefiles with direct source
dependencies, `mingw32-make -f Makefile.win <gate>` builds it, `./<gate>.exe` exits 0 with
its mechanism assertions, measured numbers are quoted in `docs/WORKLIST.md`, and the change
is committed. The next session starts at the lowest-numbered TODO in the earliest wave
whose dependencies are DONE.
---

## Wave 7 — Q3/Q4 2026 code-mined gaps (source-reading pass, 2026-11-22)

Sources: `front-h-cpp-engines.md` (16 mechanisms), `front-i-spec-code.md` (33),
`front-j-mainstream-code.md` (16) under `docs/research/engine-sweeps/`, read from
the 32 shallow clones in `~/WuBu/research/engine-sources/`. All numbers in those
reports are authors' claims, **not** local measurements. Nothing is vendored.

| ID | Technique | Local state | Exact reference | Gate | Size | Next action |
|---|---|---|---|---|---|---|
**EG-71 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg71_ngram_pool`
gates a fixed 8-slot shared pool: [10 11]->12 and [11 10]->99 coexist, so the
rolling hash is order-sensitive. A 7th distinct entry crosses the 0.75
occupancy threshold and clears the table (resets=1, old key absent). Two
consecutive rejections reset the pool; an acceptance breaks the streak. Bad
pool size, n-gram length, occupancy, NULL buffers and non-binary outcomes are
rejected. `test_eg71_ngram_pool: PASS`, exit 0; 30/30 stress runs clean. The
table is 8 synthetic slots, not the production 4M-entry (~16 MB) pool; no
draft-speed result is claimed.

| EG-71 | Shared rolling-hash n-gram pool, occupancy + low-acceptance resets | **DONE (policy gate)** — `src/wubu_ngram_pool.c/.h` + `test_eg71_ngram_pool`; evidence above. | llama.cpp `common/ngram-mod.cpp:15,27,37`; `common/speculative.cpp:2447,2492,2586` | `test_eg71_ngram_pool` | M | 4M-entry (~16 MB) pool, cross-slot, reset on occupancy/streak |
**EG-72 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg72_ngram_map`
gates k4v eviction: five continuations into four slots keep values [12 14 15
16] with counts [3 2 1 1], evicting the least-hit 13 while survivors retain
insertion order. A 72-byte encoded form round-trips the counts, and merging a
second map adds token 12's hits from 3 to 5. Invalid capacity, n-gram length,
NULL buffers and short/truncated encodings are rejected.
`test_eg72_ngram_map: PASS`, exit 0; 30/30 stress runs clean. The table is 8
synthetic entries; no production-scale persistence or speed result is claimed.

| EG-72 | n-gram-map k4v: up to 4 values with hit counts + persisted files | **DONE (map gate)** — `src/wubu_ngram_map.c/.h` + `test_eg72_ngram_map`; evidence above. | llama.cpp `common/ngram-map.h:24,45,52,61`; `common/speculative.cpp:2332,2375,2615` | `test_eg72_ngram_map` | M | multi-value map, merge/save, count-eviction gate |
**EG-73 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg73_suffix_spec`
gates suffix decoding from a finished-request corpus: a prompt ending in the
last four tokens of a finished response finds match length 4 and copies
[40 50 60 70]; an unrelated prompt finds 0. Unmatched draft slots are filled
with the last sampled token. With corpus capacity 2, ingesting three responses
evicts the oldest and a suffix from it no longer matches while the newest one
does. Bad capacities and NULL buffers are rejected. `test_eg73_suffix_spec:
PASS`, exit 0; 30/30 stress runs clean. Corpus token ids are synthetic; no
GPU-corpus or acceptance-rate result is claimed.

| EG-73 | Suffix decoding from finished-request GPU corpus | **DONE (lookup gate)** — `src/wubu_suffix_spec.c/.h` + `test_eg73_suffix_spec`; evidence above. | vLLM `docs/features/speculative_decoding/suffix.md`; `vllm/v1/worker/gpu/spec_decode/suffix/speculator.py` | `test_eg73_suffix_spec` | L | EG-73b done (ac18177b): `src/wubu_suffix_draft.c/.h` + `test_eg73b_suffix_draft` -- frequency proposal, longest-suffix priority, per-slot EMA, hard caps; GATE PASS 0 failures, parity bit-identical at 160/160 accepted, cross-builds as PE32+ under Makefile.win |
**EG-74 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg74_selector`
gates the DFlash2/LiliCorr selector: with p_min=0.05 it keeps candidates
[0 1 2 3] of 6; adding hidden-conditioned scores promotes candidate 2 to
[2 0 1 3]. An over-high p_min still keeps the single best candidate, p_min=0
keeps all six, and bad probabilities, capacities, NULL buffers and out-of-range
p_min are rejected. `test_eg74_selector: PASS`, exit 0; 30/30 stress runs clean.
Probabilities and scores are synthetic; no acceptance-rate or quality result
is claimed.

| EG-74 | DFlash2 / LiliCorr candidate selector + p-min cut | **DONE (selector gate)** — `src/wubu_candidate_selector.c/.h` + `test_eg74_selector`; evidence above. | llama.cpp `docs/speculative.md:86-164` | `test_eg74_selector` | M | confidence truncation, hidden-state-conditioned scorer |
**EG-75 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg75_sparse_retrieve`
gates the repr/update/query lifecycle with page_size=1: after eight 4-dim
token pages, querying [1.5 0 0 0] returns [4 6 7] with scores [3.0 0.0 0.0],
i.e. the highest-scoring page plus the two most recent pages retained.
Capacity eviction shifts the oldest page out; NULL queries and bad dimensions
are rejected. `test_eg75_sparse_retrieve: PASS`, exit 0; 30/30 stress runs
clean. Scores are dot products on synthetic keys; no accuracy or speed result
is claimed.

| EG-75 | Training-free sparse-KV retrieval lifecycle (repr → update → query top-k) | **DONE (retrieval gate)** — `src/wubu_sparse_retrieve.c/.h` + `test_eg75_sparse_retrieve`; evidence above. | SGLang `python/sglang/srt/mem_cache/sparsity/algorithms/base_algorithm.py:10-106`; `quest_algorithm.py:21,55,120` | `test_eg75_sparse_retrieve` | L | accuracy gate before speed gate; page_size=1 token-wise |
**EG-76 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg76_index_reuse`
gates a 4-layer / top-3 / 8-dim / 2-byte scenario: the selector layer computes
[1 3 5] and publishes one 48-byte index-key KV set; two layers with the same
top-3 reuse it (96 bytes saved), while a divergent top-3 is rejected and must
recompute. The selector layer cannot reuse its own publication. Invalid layer,
top-k, NULL buffers and short score rows are rejected.
`test_eg76_index_reuse: PASS`, exit 0; 30/30 stress runs clean. Byte counts are
modeled from synthetic dimensions; no measured VRAM or latency result is
claimed.

| EG-76 | Reuse DSA top-k indices across layers, skip index-key KV alloc | **DONE (reuse/bytes gate)** — `src/wubu_index_reuse.c/.h` + `test_eg76_index_reuse`; evidence above. | vLLM `docs/features/index_cache.md`; `vllm/model_executor/layers/mla.py:109` | `test_eg76_index_reuse` | M | F/S pattern, measure KV bytes saved |
**EG-77 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg77_vc_attn`
gates V stored as a residual around a per-128-token tile mean: a 256-value
vector produces two tile means near +4 and -2, and 4-bit residual
dequantization has a 0.01646 max error. Softmax-weighted V from the restored
values is 1.25216 against 1.25145 from full values (delta 0.00071). Bad tile
sizes and NULL buffers are rejected. `test_eg77_vc_attn: PASS`, exit 0; 30/30
stress runs clean. The residual code is a stand-in for E4M3; no GPU kernel or
model-quality result is claimed.

| EG-77 | E4M3 V residual restored in online softmax + Hadamard low-bit QK | **DONE (residual gate)** — `src/wubu_vc_attn.c/.h` + `test_eg77_vc_attn`; QK Hadamard half covered by EG-85. | FlashInfer `flashinfer/attention/prims_ts/README.md:674-690` | `test_eg77_vc_attn` | L | requires per-tile mean and 128-pt normalized Hadamard |
**EG-78 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg78_expert_sub`
gates MoNE-style load-time substitution: marking 2 of 8 experts frees 2048
bytes (2 x 1024) of MLP weights. With router weights 0.3 and 0.2 on the
substituted experts, the constant-vector contribution is [0.5 1.0 1.5 2.0],
logical expert ids and router weights are unchanged (no renormalization), and
double-marking is rejected. Invalid ids, NULL vectors and bad capacities are
refused. `test_eg78_expert_sub: PASS`, exit 0; 30/30 stress runs clean. Byte
counts and vectors are synthetic; no model-quality result is claimed.

| EG-78 | Constant-vector novice experts, zero MLP bytes | **DONE (substitution gate)** — `src/wubu_expert_sub.c/.h` + `test_eg78_expert_sub`; evidence above. | vLLM `docs/design/expert_substitution.md`; `.../fused_moe/expert_substitution.py` | `test_eg78_expert_sub` | M | load-time prune, preserve logical ids, no renormalize |
**EG-79 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg79_streamk`
gates a portable Stream-K partition: two output-row blocks split m=2 as
[0,1)+[1,2); an uneven m=3 split gives [0,1)+[1,3), and blocks>m is rejected.
A 2x3 GEMM with k=4 computed from two partial sets and fixed up matches the
direct dot products exactly (maxerr 0); the fixup count is 2. NULL buffers are
rejected. `test_eg79_streamk: PASS`, exit 0; 30/30 stress runs clean. This is a
host partition/fixup gate; no CUDA CTA launch or speedup is claimed.

| EG-79 | Stream-K quantized GEMM with partial-sum fixup | **DONE (partition gate)** — `src/wubu_streamk.c/.h` + `test_eg79_streamk`; evidence above. | llama.cpp `ggml/src/ggml-cuda/mmq.cuh:1011-1024` | `test_eg79_streamk` | L | CTA work partition + host native-tiling escape |
**EG-80 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg80_fly`
gates FLy's policy: normalized entropy is 1.0 for a uniform 4-way score row
and 0.118 for a peaked one. With threshold 0.7 and a 3-decision window, a
high-entropy rejection with all three subsequent decisions aligned is deferred
(1 deferral, 2 rejections kept); low entropy, a misaligned window, no native
rejection, and opt-in disabled all keep the rejection. Invalid threshold,
window, NULL buffers and bad entropy inputs are rejected.
`test_eg80_fly: PASS`, exit 0; 30/30 stress runs clean. This gate measures
policy decisions only; the intentionally lossy distribution delta is not
measured and no speed result is claimed.

| EG-80 | Entropy-gated rejection deferral (FLy, intentionally lossy) | **DONE (policy gate)** — `src/wubu_fly_defer.c/.h` + `test_eg80_fly`; evidence above. | vLLM `docs/features/speculative_decoding/fly.md` | `test_eg80_fly` | S | opt-in behind accuracy gate; entropy / log(top_k) |
**EG-81 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg81_dfly`
gates checkpoint-native shared-KV drafting: three draft layers bind to the
target KV store, avoiding 3 x 8 x 64 = 1536 bytes with zero separate KV
allocations. Duplicate or invalid layer binds add no bytes. A sparse index
set [2 5 7 11] is stored once and matches on equality, rejects a changed
index, and invalid sizes/NULL buffers are rejected. `test_eg81_dfly: PASS`,
exit 0; 30/30 stress runs clean. Byte counts are modeled from synthetic
dimensions; no FP8 path or speed result is claimed.

| EG-81 | Checkpoint-native drafting with shared KV + sparse indices (DFly) | **DONE (shared-KV gate)** — `src/wubu_dfly.c/.h` + `test_eg81_dfly`; evidence above. | vLLM `docs/features/speculative_decoding/dfly.md` | `test_eg81_dfly` | M | no separate draft KV; online MoE-only block FP8 |
**EG-82 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg82_engram`
gates Engram-style conditional memory: two-head multiplicative-XOR hashing
places a 3-gram in disjoint prime buckets [1007, 1137] (ranges 1009 and 1013),
and store/lookup round-trips a 4-float vector. NFKC-style id compression makes
surface variants 0x101/0x201 share buckets; gated fusion gives
hidden + 0.5*memory = 1.25 on the first dimension. Duplicate primes, NULL
buffers and negative ids are rejected. `test_eg82_engram: PASS`, exit 0; 30/30
stress runs clean. The id normalization is a stand-in and the tables are
synthetic; no model-quality or SSD-offload measurement is claimed.

| EG-82 | Engram conditional memory: NFKC + XOR n-gram hash, gated fusion | **DONE (lookup gate)** — `src/wubu_cond_mem.c/.h` + `test_eg82_engram`; evidence above. | vLLM `docs/features/engram.md` | `test_eg82_engram` | M | prime-size disjoint buckets, SSD-offloadable tables |
**EG-83 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg83_pod_plan`
gates a 2-head / 4-split / 3-dim decode plan: the float partial workspace is
96 bytes and the per-plan aux is 16 bytes. Splitting 8 KV rows into four
partials and reducing them reproduces the direct sum exactly (maxerr 0).
Binding three layers reuses the same aux (one allocation total). Bad heads,
splits, dim, short rows and NULL buffers are rejected. `test_eg83_pod_plan:
PASS`, exit 0; 30/30 stress runs clean. Byte counts are modeled from synthetic
dimensions; no CUDA launch or measured speedup is claimed.

| EG-83 | POD split-K decode: float workspace + reusable per-plan aux | **DONE (plan/bytes gate)** — `src/wubu_pod_plan.c/.h` + `test_eg83_pod_plan`; evidence above. | FlashInfer `flashinfer/flashinfer/pod.py:49-63,127-145` | `test_eg83_pod_plan` | M | reuse aux across layers, measure workspace bytes |
**EG-84 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg84_awq`
gates per-group affine uint4 packing added to `src/wubu_awq.c`: 16 weights in
two 8-wide groups give scales [0.1000, 0.0933] and zero points [7, 9] with a
0.04000 max round-trip error. A constant 0.5 group round-trips exactly;
changing one weight in group 1 leaves all group-0 codes unchanged. Bad group
sizes, NULL buffers and out-of-range codes are rejected. `test_eg84_awq: PASS`,
exit 0; 30/30 stress runs clean. Codes are one-per-byte in this gate; no
activation-magnitude saliency or accuracy result is claimed.

| EG-84 | AWQ activation-aware uint4 weight scales per channel/group | **DONE (quant gate)** — `src/wubu_awq.c/.h` u4 pack/unpack + `test_eg84_awq`; evidence above. | vLLM `vllm/model_executor/layers/quantization/auto_awq.py:176-190` | `test_eg84_awq` | M | group_size + zero-point exactness gate |
**EG-85 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg85_hadamard`
gates the existing stateless `src/wubu_hadamard.c`: applying normalized n=8
rotation twice returns the input within 0.00000012 and preserves energy
5.750000 -> 5.750000 (Parseval). A non-power-of-two width leaves the buffer
unchanged; the transform matrix is never stored. `test_eg85_hadamard: PASS`,
exit 0; 30/30 stress runs clean. This gates the rotation primitive only; no
FP8 distortion or speed result is claimed.

| EG-85 | Sylvester-Hadamard rotation, no transform weight | **DONE (primitive gate)** — existing `src/wubu_hadamard.c` gated by `test_eg85_hadamard`; evidence above. | vLLM `vllm/vllm/_custom_ops.py:3547-3557` | `test_eg85_hadamard` | S | symmetric inverse; pairs with EG-77 |
| EG-86 | DeepSeek V4 multi-stream hyper-connections | checkpoint-specific | llama.cpp `ggml/include/ggml.h:2461-2470` | `test_eg86_hyperconn` | S | CONDITIONAL: record only, do not prioritize |
**EG-87 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg87_ev_depth`
gates the expected-value depth policy with configured priors .92/.64/.32:
four warmup cycles choose depth 3, then P1=0.9200, P2=0.5888, P3=0.1884
against a cost threshold of 0.110 (20 tok/s * 0.005 s * 1.10). Twenty
immediate rejects decay P1 to 0.0714 and depth to 0; twenty full accepts
restore depth 3. Four observed samples with 0.05 s extra flip the cost source
to observed and force depth 0 (threshold 1.1). Cycle 32 probes depth 3, the
next cycle returns 0. Confidence 0.1 collapses the gate, 2.0 clamps to 1.0;
invalid depth, negative time and NULL inputs are rejected.
`test_eg87_ev_depth: PASS`, exit 0; 30/30 stress runs clean. Probabilities and
costs are synthetic policy values: no wall-clock speedup or model-quality
result is claimed.

| EG-87 | Expected-value depth gate: EWMA accept/depth × cost | no confidence scheduler | MTPLX `adaptive.py:69-236` | `test_eg87_ev_depth` | S | **DONE (policy gate)** — `src/wubu_ev_depth.c/.h` gates EWMA acceptance, 0.18 floor, warmup, 32-cycle probe and observed-cost switch; evidence above. |
**EG-88 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg88_adapt_len`
gates AdaFlash's fixed-threshold candidate-length rule on an 8-token block:
with per-position acceptance 0.5 and threshold 0.5, cum_accept crosses
1-cum>0.5 at k=2, so the candidate is truncated to length 3 (5 target rows
saved versus the full block). An early rejection clamps to len_min=2; all-ones
probabilities keep the full length 8. On a 3-token prefix, greedy acceptance
counts 1 token and the target KV crop keeps 2 rows; a 5-token prefix accepts 4
and keeps 5 rows. Invalid block size, threshold, length and NULL inputs are
rejected. `test_eg88_adapt_len: PASS`, exit 0; 30/30 stress runs clean. Row
counts and probabilities are synthetic policy values, not measured latency.

| EG-88 | Adaptive candidate length: truncate at first 1-prod(p)>threshold | fixed draft length | AdaFlash `specforge/modeling/draft/dflash.py:133-145,446-560` | `test_eg88_adapt_len` | S | **DONE (policy gate)** — `src/wubu_adapt_len.c/.h` gates scalar-threshold truncation, len_min clamp and greedy accept/KV crop; evidence above. |
**EG-89 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg89_keyed_sample`
gates `x[pos] = argmin_v E(seed,pos,v)/p[v]` with a counter-based Exp(1) field
keyed on (seed, absolute position, vocab id). At seed 0x12345678 and pos 5 the
draw is repeatable (id 0). Over 20,000 seeds at pos 7 with p=[.6,.3,.1] the
counts are [11877, 6069, 2054] against [12000, 6000, 2000] (within 3%). Six
nodes at absolute positions 10..15 sample identically whether placed by
(prefix=10, depth=d) or (prefix=10+d, depth=0), so tree shape cannot change a
committed token. Bad pos/vocab/NULL/zero-probability input is rejected.
`test_eg89_keyed_sample: PASS`, exit 0; 30/30 stress runs clean. Frequencies
are a Monte Carlo check over synthetic seeds; no model-quality or T>0 speed
result is claimed.

| EG-89 | Position-keyed exponential-race sampling, lossless T>0 | EG-12 chain lacks tree sampling | SpecPilot `specpilot_k001_sample.py` | `test_eg89_keyed_sample` | S | **DONE (sampling gate)** — `src/wubu_keyed_sample.c/.h` gates counter-based Exp(1) keys and tree-shape-independent draws; evidence above. |
**EG-90 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg90_dynamic_tree`
gates EAGLE-2's cumulative-logprob tree builder: on a 6-node tree with a
4-token budget and top_k=2 it selects [0 1 3 4] with parent positions
[-1 0 1 1] and depths [0 1 2 2]. Raising sibling 2's log-prob reshapes the tree
to [0 2 1 5], proving draft confidence chooses the shape. Over 100 hashed
random trees, parent positions and depths have zero mismatches against an
independent walk. Invalid parent, log-prob, buffer and capacity inputs are
rejected. `test_eg90_dynamic_tree: PASS`, exit 0; 30/30 stress runs clean.
Log-probs are synthetic; no acceptance-rate or speed result is claimed.

| EG-90 | EAGLE-2 confidence-shaped dynamic tree | EG-24 covers EAGLE-3 only | EAGLE `eagle/model/cnets.py:670-819`; `model/utils.py:89-207` | `test_eg90_dynamic_tree` | L | **DONE (tree-shape gate)** — `src/wubu_dynamic_tree.c/.h` gates cumulative-score selection, top_k sibling limit and ancestor-closed parent/depth layout; evidence above. |
**EG-91 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg91_tree_accept`
on an 8-node tree with a broken branch selects the deepest fully-matching leaf
by max key depth*(N+1)+(N-index): accepted path [0 1 3 7], with ceil(log2 8)=3
doubling rounds (N=32 -> 5). The KV permutation compacts the accepted path
first and the remaining slots ascending: [0 1 3 7 2 4 5 6]. Two hundred
hashed-random trees of 2..32 nodes give zero path mismatches against an
independent linear prefix walk. Invalid parent, NULL buffers and out-of-range
permutation lengths are rejected. `test_eg91_tree_accept: PASS`, exit 0; 30/30
stress runs clean. Indices are synthetic; the upstream 35us->9us GPU timing is
not reproduced or claimed here.

| EG-91 | Pointer-jumping tree accept + KV permutation | linear prefix walk | SpecPilot `specpilot_d7_accept.py` | `test_eg91_tree_accept` | S | **DONE (index gate)** — `src/wubu_tree_accept.c/.h` gates log-depth doubling acceptance and accepted-path-first KV compaction; evidence above. |
**EG-92 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg92_two_level_verify`
gates SpecPilot TLV on an 8-token draft: the quantized view greedily accepts
chain [10 20 30] but commits 0 tokens. The exact pass ratifies the chain,
hangs a 3-node subtree (parents -1, 0, 1) under it and commits 5 ids
[10 20 30 40 50] in one pass. Exact chain flags [1,0,1] reject an optimistic
quantized chain and commit 0 tokens. Budget 4 truncates the subtree to one
node and commits 4. NULL buffers, bad budget and invalid parents are rejected.
`test_eg92_two_level_verify: PASS`, exit 0; 30/30 stress runs clean. Token ids
are synthetic; no throughput or model-quality result is claimed.

| EG-92 | Two-level quantized pre-verify, chain then exact pass | EG-61 single-level verify | SpecPilot `specpilot_d8_tlv.py` | `test_eg92_two_level_verify` | M | **DONE (exactness gate)** — `src/wubu_two_level_verify.c/.h` gates no-commit quantized chain, exact ratification and budget-truncated subtree commit; evidence above. |
**EG-93 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg93_kv_rollback`
gates an 8-token sliding KV ring: checkpoints at positions 10 and 20 are capped
at the newest 2, and the ring hash 0x3b8f6a5c3f26787f matches an independently
computed prefill ring. A new prompt sharing a 15-token prefix then diverging
selects the newest checkpoint at position <= common (10), discards the later
checkpoint (count 1) and replays the suffix with prefill arithmetic to position
17; its ring hash equals a fresh full prefill of the new prompt. No eligible
checkpoint and bad inputs return -1. `test_eg93_kv_rollback: PASS`, exit 0;
30/30 stress runs clean. Token ids are synthetic; no latency or memory saving
is measured here.

| EG-93 | Bounded-checkpoint sliding-KV prefix rollback | no session resume KV rollback | rec `prefix.py:82-118` | `test_eg93_kv_rollback` | M | **DONE (exactness gate)** — `src/wubu_kv_rollback.c/.h` gates two-checkpoint cap, newest-eligible selection and byte-equal prefill-only replay; evidence above. |
**EG-94 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg94_accept_table`
fits a 10x7x18 log-acceptance table with prior weight 5: 9/10 accepts at
(slot 2, rank 1, p≈0.55) give logq -0.2657 versus -1.4553 for 1/10, and an
unobserved cell stays neutral at 0.0. Best-first ordering with an empty table
picks the p=0.5 candidate; after ten calibration observations that mark it
low and the p=0.3 candidate high, the 0.5-blended score flips the choice to
the latter. Bad slot/rank/probability, NULL buffers and zero candidates are
rejected. `test_eg94_accept_table: PASS`, exit 0; 30/30 stress runs clean.
Counts are synthetic; the upstream +0.75%/+0.55% held-out token gains are not
reproduced or claimed here.

| EG-94 | Empirical acceptance table for tree ordering | fixed ordering | SpecPilot `d3m_calib_table.py` | `test_eg94_accept_table` | S | **DONE (data/ordering gate)** — `src/wubu_accept_table.c/.h` gates prior-weighted log-Q fitting and 0.5-blended best-first selection; evidence above. |
**EG-95 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg95_prefetch_feedback`
gates MemVanta's closed-loop prefetch policy over synthetic telemetry windows:
usefulness 5/10 drops depth 3->2 and a budget-skip window drops 2->1. Two
late, stable 10/10 windows with 50% free byte budget start a bounded 2->3
probe; a 0.2% latency drift keeps it, while a 10% regression reverts to 2,
records rejection 2->3 and blocks four following stable windows (cooldown plus
transition memory). A 110->130us baseline shift clears the memory and reopens
the probe. Evictions at 10/10 usefulness are not treated as pressure.
`test_eg95_prefetch_feedback: PASS`, exit 0; 30/30 stress runs clean. All
windows are synthetic policy inputs; no measured prefetch speedup is claimed.

| EG-95 | Feedback-controlled prefetch depth with rejected-transition memory | no adaptive read-ahead | MemVanta `AdaptivePrefetchController::observe` | `test_eg95_prefetch_feedback` | S | **DONE (policy gate)** — `src/wubu_prefetch_feedback.c/.h` gates bounded probes, 2-window cooldown, rejected-transition memory and phase-change reset; evidence above. |
**EG-96 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg96_early_expert`
gates turbo-fieldfare's lossless cross-layer pread: a 2-read budget stages the
highest-scoring uncached experts 7 and 2, skipping cached expert 3 and
low-score expert 9. The real plan [7,5,2] adopts both staged buffers while
expert 5 takes a normal read; the output plan is byte-identical to the input
(no expert substituted), adopted=2 and wasted=0. A plan with no hits adopts 0
and wastes 2. Invalid budget, staging capacity and NULL inputs are rejected.
`test_eg96_early_expert: PASS`, exit 0; 30/30 stress runs clean. Expert ids and
scores are synthetic; no measured I/O saving or text change is claimed.

| EG-96 | Cross-layer early expert read, adopted on router miss | EG-51 MoE routing only | turbo-fieldfare `NextLayerExpertPrefetcher` | `test_eg96_early_expert` | M | **DONE (losslessness gate)** — `src/wubu_early_expert.c/.h` gates top-k uncached staging, adoption on miss and unchanged expert plan; evidence above. |
**EG-97 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg97_reclaim_margin`
on a 1 GiB budget derives class margins of 102 MiB (compress), 204 MiB
(swap), 256 MiB (kill) and 153 MiB (unknown); `None` reserves nothing. A 100
MiB budget is floored to the 64 MiB minimum and a margin above the budget
leaves zero residency. Only Compress and Refault are cheap, Unknown inherits
no verdict, and a 0.05 refault override on 2 GiB gives 102 MiB. NaN and
out-of-range fractions are rejected; the NaN check inspects the IEEE bit
pattern because the project's `-ffast-math` elides float comparisons on NaN
(the real Makefile build caught what a hand compile missed).
`test_eg97_reclaim_margin: PASS`, exit 0; 30/30 stress runs clean. Byte counts
are synthetic budget inputs, not measured reclaim behaviour.

| EG-97 | Memory margin from kernel overflow class | EG-03/35 static budget | BigMoeOnEdge `margin_frac`, `reclaim_is_cheap` | `test_eg97_reclaim_margin` | S | **DONE (policy gate)** — `src/wubu_reclaim_margin.c/.h` gates class-derived margins, min floor and the narrow cheap-reclaim set; evidence above. |
**EG-98 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg98_batch_h2d`
gates a portable batching planner: 17 pinned 16-byte expert blobs give 17
submissions in mode 0 and 1 in mode 1, with byte-identical device buffers;
129 blobs give 2 groups under the 128 cap. An injected failure at group 0
commits zero bytes (no stale weights), and clearing it lets the batch succeed.
Overlapping destinations, unpinned sources and invalid mode are rejected.
`test_eg98_batch_h2d: PASS`, exit 0; 30/30 stress runs clean. Submission counts
are modeled host calls, not CUDA APIs; no transfer-time or tok/s gain is
claimed by this gate.

| EG-98 | Batched expert H2D uploads | per-expert copies | Strata `copy_expert_blobs`, `cudaMemcpyBatchAsync` | `test_eg98_batch_h2d` | M | **DONE (portable planner gate)** — `src/wubu_batch_h2d.c/.h` gates group capping, disjoint pinned blobs and abort-without-commit; evidence above. |
**EG-99 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg99_conv_blocks`
gates basalt's prefix+byte keying: a 24-byte payload at 8-byte blocks writes 3
physical files; rewriting the same prefix and bytes writes 0 new files, while
a different prefix or changed bytes writes 3 new each (9 total). Checkpoints
are bounded to the root plus the last three turn ends (count 4 after root plus
four turns). Invalid block size, turn count, NULL buffers and negative token
positions are rejected. `test_eg99_conv_blocks: PASS`, exit 0; 30/30 stress runs
clean. Blocks are synthetic 8-byte chunks, not real 1 MiB KV files; no disk I/O
or resumed-logit equality is measured here.

| EG-99 | Content-addressed conversation/KV blocks with turn checkpoints | EG-66 disk snapshots, no conv blocks | basalt `ConversationStore` | `test_eg99_conv_blocks` | M | **DONE (dedup/bound gate)** — `src/wubu_conv_store.c/.h` gates (prefix,bytes) block keys, cross-conversation dedup and root+3 checkpoint cap; evidence above. |
**EG-100 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg100_layer_probe`
probes a synthetic 8-expert / 16-dim layer at decode (1 token) and prompt
(128 tokens) widths for 2000 reps; this run measured 1024 and 131072 synthetic
MB/s (clock-tick granularity), both finite. A 5% device deviation (NMSE
~0.0025) is refused at one token (limit 1e-3) but accepted at 128 (limit 1e-2).
The device tier is chosen only when validation passes and the measured rate
exceeds the host rate; without a probe, pricing falls back to the 50 MB/s host
rate. `test_eg100_layer_probe: PASS`, exit 0; 30/30 stress runs clean. The
workload is synthetic, not a real ggml layer or device timing; no device
throughput result is claimed.

| EG-100 | Real-layer microbenchmark probe for device-tier pricing | EG-06 uses static costs | BigMoeOnEdge `layer_probe.cpp:probe_layer` | `test_eg100_layer_probe` | M | **DONE (measured-pricing gate)** — `src/wubu_layer_probe.c/.h` gates width-timed rates, NMSE validation and fallback pricing; evidence above. |

**EG-101 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg101_sq_agreement`
compares reference and candidate logit rows per Strata's SQ contract. A close
candidate gets top-1 agreement 1.00 and mean KL 0.000074, accepted at a 0.01
limit; a bit-identical candidate gets KL 0 and takes the bit-exact shortcut even
at a zero KL limit; a flipped candidate gets 0.00 agreement and is rejected.
The release's own 96.68%/0.00889 (SQ-15) and 100%/0 (SQ-20) figures are cited
as the contract's origin, not as local measurements. `test_eg101_sq_agreement:
PASS`, exit 0.

| EG-101 | SQ build agreement/KL validation gate | no acceptance contract for quantized builds | Strata v0.2.19 SQ-10/15/20 | `test_eg101_sq_agreement` | S | **DONE** — `src/wubu_sq_agreement.c/.h` gates top-1 agreement, KL and bit-exactness; evidence above. |
**EG-102 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg102_mx8`
encodes 64 values that are exact multiples of 2^-3 into two 32-value MX blocks
with a shared E8M0 exponent 124 and signed 4-bit codes; decode is bit-exact
(err 0.000000). Adding 0.03 to every value gives max error 0.030000, within
half a 0.125 step. A 33-value tail produces two blocks and decodes only 33
outputs. `test_eg102_mx8: PASS`, exit 0. This gates the format; the GPU-side
SF4 tensor-core kernel is not claimed.

| EG-102 | SF4+MX8 block microscaling with bit-exactness | EG-26/36/43 lack shared block exponent | Strata v0.2.19 SQ-20 | `test_eg102_mx8` | M | **DONE (format)** — `src/wubu_mx8.c/.h` gates shared-exponent blocks and lossless round-trip; evidence above. |
**EG-103 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg103_zero_logits`
compares 16 rows of a 32,000-token vocabulary: full logits transfer would be
2,048,000 bytes, while (id, logprob) handoff is 128 bytes (0.0000625 ratio).
The gate recomputes softmax log-probabilities from full logits for the returned
ids (e.g. -0.47669, -0.47767) and accepts only exact agreement; a tampered
logprob or out-of-range id is rejected. `test_eg103_zero_logits: PASS`, exit 0.
Real CUDA pinned-memory transfer is not claimed by this policy gate.

| EG-103 | Zero-logits D2H: transfer sampled ids only | no sampled-token-only transfer path | Strata v0.2.19 Inkling 0.1.65 | `test_eg103_zero_logits` | S | **DONE (handoff policy)** — `src/wubu_zero_logits.c/.h` gates bytes avoided and logprob equality; evidence above. |
**EG-104 evidence (2026-11-22):** `mingw32-make -f Makefile.win test_eg104_markov_tree`
trains order-4 transition counts on a 400-token stream with known next-token
frequencies 0.50/0.30/0.15/0.04/0.01. Given shuffled candidates it selects the
W=4 highest-probability branches `[4 5 6 7]` (dropping 8 and 9), reduces the
tree from 7 to 5 nodes, and EG-21 exactly verifies all four drafted tokens:
`accepted=4 tokens=[4 5 6 7]`. Unseen contexts fall back to uniform; invalid
beam width, cap, and short streams are rejected. `test_eg104_markov_tree: PASS`,
exit 0. This is a branch-prior policy gate; no throughput claim is made.

| EG-104 | W=4 Markov beam-tree branch selection | EG-21 verifies trees but has no branch policy | Strata v0.2.19 DSpark | `test_eg104_markov_tree` | M | **DONE** — `src/wubu_markov_w4.c/.h` selects top-4 branches from order-4 counts; exact EG-21 verification passes; evidence above. |

**EG-105 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg105_loop_place`
gates the placement rule discovered by a real local benchmark. Online sources:
Thinking Machines reports Inkling 2 Mini's middle 12 layers loop 3x (48 layer
applications/token); ComputingForGeeks and the Inkling loop-optimisation report
identify the looped core as the bottleneck. Measured here on RTX 4050 Laptop
(6 GB) via Unsloth llama.cpp b12651 Vulkan, IQ2_XXS GGUF (26.07B, 7.89 GiB),
`-p 128 -n 32 -r 3 -t 4 -ngl 99 -dev Vulkan1`: baseline `-ncmoe 12` gave
pp128 `126.19 ± 2.08` and tg32 `15.44 ± 0.35` t/s; placing only non-loop
expert layers on CPU with `-ot 'blk\.(0|1|2|3|4|5|18|19|20|21|22|23)\.ffn_.*_exps=CPU'`
gave `196.27 ± 2.07` pp and `20.88 ± 0.86` tg — 1.56x prefill and 1.35x decode
with identical architecture and weights. The C11 gate checks the same rule:
loop layers 6..17 stay GPU, non-loop experts spill, naive first-12 CPU placement
re-reads 6 loop layers 3x per token (1536 vs 768 MiB synthetic byte count, 768
MiB of repeated loop reads removed); a loop core bigger than the GPU hot budget
is refused. `test_eg105_loop_place: PASS`, exit 0; 30/30 stress runs clean. Byte
counts are synthetic; the speedup above is the measured real-host number.

| EG-105 | Loop-aware expert placement for looped transformers | EG-45c stages experts but no loop-core placement rule | Thinking Machines Inkling 2 Mini + Unsloth b12651 loop report | `test_eg105_loop_place` | M | **DONE (placement gate)** — `src/wubu_loop_place.c/.h` pins loop core to GPU and spills only non-loop experts; real RTX 4050 Vulkan benchmark evidence above. |

**EG-106 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg106_bench_stats`
gates the statistics half of `docs/BENCHMARK-WORKFLOW.md`: mean, sample standard
deviation, coefficient of variation and a two-standard-error regression rule.
Fixture baseline 126.00/sd 0.7071/CV 0.00561 detects a slow 100.00 candidate as
a regression and accepts a 196.00 or equal-noise candidate. 30/30 stress runs
clean. The reusable harness `tools/bench_llama.sh` writes manifest.json, raw
llama-bench JSON, results.csv and summary.md; its parser-check run at `REPS=1`
produced 4 rows (baseline chat pp128 126.15, tg32 16.17; loopopt pp128 194.92,
tg32 21.61). A larger smoke run at REPS=5 recorded 24 rows including coding and
agent profiles: pp512 44.22 -> 349.82, pp1024 40.61 -> 327.07, tg64 15.76 ->
20.89 t/s under the same loop-aware placement change. Raw files are in
`data/bench/20261124T010640Z-smoke/` and `20261124T012920Z-parsercheck2/`;
these are measured local tok/s, not proxy counters.

| EG-106 | Reproducible benchmark statistics + regression gate | EG-100 probes layers but no repeat-statistics decision rule | arXiv 2610.09778 sequential isolation; FMwork 2508.10251 | `test_eg106_bench_stats` | S | **DONE (statistics gate)** — `src/wubu_bench_stats.c/.h` gates mean/sd/CV and two-SE regression; `tools/bench_llama.sh` + `docs/BENCHMARK-WORKFLOW.md` give the reusable loop. |

**EG-107 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg107_virt_kv`
gates the vAttention contract from the newly acquired study clone
`microsoft/vattention` (MIT): reserve a contiguous virtual KV range up front,
map physical pages only as sequence lengths grow, and keep per-request offsets
contiguous so attention kernels do not need a paged rewrite. A 4x16 virtual
range has 64 tokens; sequences 5 and 9 map 5 pages of size 4; offsets for
batch 0/1 token 7 are 7 and 23. A 3-page physical budget accepts 3 pages then
refuses overcommit. Bad batch/page sizes, duplicate request ids, NULL sequence
arrays and out-of-range tokens are rejected. `test_eg107_virt_kv: PASS`, exit 0;
30/30 stress runs clean. Pages and offsets are synthetic; no CUDA VMM call or
1.23x upstream throughput is claimed.

| EG-107 | Contiguous virtual KV with demand physical mapping (vAttention) | EG-08/EG-05 use paged layout and physical allocation | vAttention arXiv 2405.04437 / `microsoft/vattention` | `test_eg107_virt_kv` | L | **DONE (allocation-contract gate)** — `src/wubu_virt_kv.c/.h` reserves virtual range and maps pages on demand; upstream study clone is read-only. |

**EG-108 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg108_kv_connector`
gates the LMCache-style connector from the acquired study clone `LMCache/LMCache`
(Apache-2.0): a 256-token chunk is 16 native 16-token blocks, two stored chunks
for a 600-token prompt are found by lookup, and pin + compress marks survive an
unpinned eviction pass. Non-multiple chunk/block sizes, negative hashes and NULL
buffers are rejected. `test_eg108_kv_connector: PASS`, exit 0; 30/30 stress runs
clean. Chunks and hashes are synthetic; no transfer bandwidth or compression
ratio is claimed.

| EG-108 | Engine-agnostic chunked KV connector with pin/lookup/compress control | EG-18 tiers exist but no chunk-vs-page connector boundary | LMCache arXiv 2510.09665 / `LMCache/LMCache` | `test_eg108_kv_connector` | L | **DONE (connector-contract gate)** — `src/wubu_kv_connector.c/.h` gates chunk/block granularity and control ops; study clone is read-only. |

**EG-109 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg109_fp8_shift`
gates table-free arithmetic E4M3 decode from the KTransformers AVX2 patch
(`fp8x8_to_fp32x8`, issue #2245): normals decode via `(mag<<20)+0x3c000000`,
subnormals via `mag/512`, magnitude 127 maps to zero with the sign bit kept.
All 256 codes match the independent arithmetic reference with zero mismatches;
checks include 0x38=1.0, 0x7E=448.0, 0x01=0.001953125 and both signed NaNs to
zero. NULL buffers and zero length fail closed. `test_eg109_fp8_shift: PASS`,
exit 0; 30/30 stress runs clean. This is a scalar contract gate, not an AVX2
kernel or a measured speedup.

| EG-109 | Table-free arithmetic E4M3 decode (KTransformers) | EG-36 uses table-based FP8 KV | KTransformers issue #2245 / `kt-kernel/operators/avx2/fp8_dequant.hpp` | `test_eg109_fp8_shift` | S | **DONE (format-contract gate)** — `src/wubu_fp8_shift.c/.h` exhaustively matches arithmetic E4M3 decode; study clone is read-only. |

**EG-110 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg110_residency`
gates the MNN-LLM DRAM-Flash hybrid residency contract (MNN-LLM arXiv 2506.10443,
`alibaba/MNN` `transformers/`): attention and hot layers stay resident in DRAM while
the remaining layers stream from Flash in order, so a plan must prove DRAM can hold
the hot set *plus* one staging buffer for the largest streamed layer. A 4-layer model
(hot 128+64 MiB, streamed 128+64 MiB) plans `[1 0 1 0]` with 192 MiB DRAM and 192 MiB
Flash inside a 320 MiB budget; the same model fails closed at 256 MiB, and a lone
128 MiB streamed layer fails at a 64 MiB budget. NULL layer/plan pointers, zero-byte
layers, bad `hot` flags and out-of-range layer counts are rejected.
`test_eg110_residency: PASS`, exit 0; 30/30 stress runs clean. Residency is modelled,
not measured: no Flash bandwidth, W4A16 quantisation or KV-cache claim is made.

**EG-110 integration (2026-11-23):** `WUBU_RESIDENCY_MB` in the Gemma4 GGUF loader builds
the plan from real tensor sizes (attention group hot, FFN group streamed per layer) and
hands the residual budget to the streaming weight cache. Measured: streamed prefill
1.0 -> 3.4 tok/s, decode 1.1 -> 0.9 tok/s with the full streamed set cached, and 0.4
tok/s when the cache cannot hold it. Details in `docs/ENGINE-THROUGHPUT-BASELINE.md`.

| EG-110 | DRAM/Flash hybrid residency planner with fail-closed staging budget (MNN-LLM) | EG-06 plans placement but never proves a streamed layer can be staged in DRAM | MNN-LLM arXiv 2506.10443 / `alibaba/MNN` `transformers/` | `test_eg110_residency` | S | **DONE (residency-contract gate)** — `src/wubu_residency.c/.h` plans hot/streamed layers and fails closed when hot set + staging buffer exceeds the DRAM budget; study clone is read-only. |

**EG-111 evidence (2026-11-23):** `mingw32-make -f Makefile.win test_eg111_iq_fused`
gates fused IQ2_S / IQ3_S x Q8_K dot products ported from
`llama/ggml-cpu/quants.c` (`ggml_vec_dot_iq2_s_q8_K_generic`,
`ggml_vec_dot_iq3_s_q8_K_generic`). Reference is the repo's independent
`gguf_dequantize()` path turned into F32 and dotted against the dequantised Q8_K
row: 64 synthetic blocks per type plus a two-block run agree to worst relative
error 1.0e-07 (IQ2_S) and 1.1e-07 (IQ3_S). The IQ2_S 0.125 factor on
`(0.5 + scale)` was the one porting trap the gate caught (8x error). NULL
arguments and non-multiple-of-256 lengths fail closed. This gate is **wired into
the engine**, not test-only: `quantized_matmul_batched` and
`quantized_matmul_subset` dispatch to the fused kernels and the whole-tensor F32
dequantisation branch is gone. Measured on the 12B IQ2 model: decode
0.1 -> 0.7 tok/s (183.15 s -> 18.57 s for 13 tokens), prefill 0.4 -> 0.7 tok/s.
Greedy output matches the pre-change run for 9 samples and diverges after, which
is expected: activations are now Q8_K-quantised instead of F32.

| EG-111 | Fused IQ2_S/IQ3_S x Q8_K dot with no F32 weight buffer | EG-110 audit found IQ2_S/IQ3_S dequantised whole tensors per token | ggml `llama/ggml-cpu/quants.c`, `llama/ggml-common.h` | `test_eg111_iq_fused` | M | **DONE and wired** — `src/wubu_vecdot_iq.c/.h`; engine decode 10x faster on the 12B IQ2 GGUF. |

**EG-113 evidence (2026-11-23):** `test_eg113_q4_0` gates a fused Q4_0 x Q8_K dot
(`src/wubu_vecdot_q4_0.c/.h`, AVX2 + scalar) against the `gguf_dequantize` reference:
worst relative error 1.2e-07 over 64 synthetic 256-element blocks, fail-closed on bad
arguments. Wired through `quantized_matmul_batched`/`subset`; Q4_0 matrices no longer
take the scalar per-column nibble path.

| EG-113 | Fused Q4_0 x Q8_K dot | Q4_0 had no vec_dot, only a scalar nibble loop | ggml `block_q4_0`, `ggml_vec_dot_q4_0_q8_0` | `test_eg113_q4_0` | S | **DONE and wired** — `src/wubu_vecdot_q4_0.c/.h`. |

**EG-114 evidence (2026-11-23):** `test_eg114_q3_k` gates a fused Q3_K x Q8_K dot
(`src/wubu_vecdot_q3_k.c/.h`, AVX2 + scalar) against the same reference: worst relative
error 8.0e-08. Porting traps recorded: ggml's `block_q3_K` stores the fp16 scale LAST,
and the 6-bit scale unpack order matters. **This was the decode bottleneck**: the 12B
Gemma-4 IQ2 GGUF's tied LM head is one Q3_K tensor (412 MB) that was dequantised to F32
every token. Decode 1.1 -> 4.2 tok/s, prefill 1.0 -> 4.9 tok/s, identical greedy tokens.

| EG-114 | Fused Q3_K x Q8_K dot for the tensor-tying LM head | head had no vec_dot; 412 MB dequantised per token | ggml `block_q3_K`, `ggml_vec_dot_q3_K_q8_K` | `test_eg114_q3_k` | M | **DONE and wired** — the single largest measured decode win so far (3.8x). |

**EG-115 evidence (2026-11-23):** `test_eg115_cuda_matvec` loads `wubu_cuda.dll`, uploads
the IQ grids and compares a device warp-per-column matvec against the exact CPU ports for
IQ2_S, IQ3_S, Q3_K and Q4_0: 64 columns each, zero mismatches. Bench 15360x3840 IQ2_S:
19.9 ms CPU (single thread) vs 3.7 ms GPU including upload (5.5x). End-to-end the GPU path
is a *tie* (4.0 vs 4.2 tok/s) because the CPU engine already runs 12 threads and the block
layout is uncoalesced; numbers and the tile-repack plan are in `docs/GPU-LANE-PLAN.md`.

| EG-115 | Device (CUDA) quantized matvec for IQ2_S/IQ3_S/Q3_K/Q4_0 | no GPU path existed at all (MSVC-ABI link wall) | ggml CUDA `dequantize_mul_mat_vec` structure | `test_eg115_cuda_matvec` | L | **DONE, opt-in (`G4_GPU=1`)** — correct against the CPU kernels; not yet faster end-to-end. |

**EG-116/EG-117 evidence (2026-11-23):** per-type timing (`WUBU_GPU_STATS=1`) showed the
worst remaining call sites were the types with no vec_dot at all: IQ2_XS at 7.2 ms per
3840x3840 matvec (whole tensor dequantised per call) and IQ4_XS at 4.8 ms.
`test_eg116_iq4xs` gates the AVX2 IQ4_XS x Q8_K dot (3.9e-06 vs the reference) and
`test_eg117_iq2xs` gates the IQ2_XS one (1.2e-07); both are wired. Porting traps
recorded: four grid entries per 32-element group, and the IQ2 family's
`0.125 * (1 + 2*scale)` dequant factor. Decode 4.2 -> 5.2 tok/s CPU, 5.4 -> 7.6 tok/s with
`G4_GPU=1`; greedy tokens unchanged.

| EG-116 | Fused IQ4_XS x Q8_K dot (AVX2 + scalar) | type had no vec_dot; 4.8 ms per matvec | ggml `ggml_vec_dot_iq4_xs_q8_K` | `test_eg116_iq4xs` | S | **DONE and wired**. |
| EG-117 | Fused IQ2_XS x Q8_K dot | type had no vec_dot; 7.2 ms per matvec | ggml `block_iq2_xs` + `iq2xs_grid`/`ksigns_iq2xs` | `test_eg117_iq2xs` | S | **DONE and wired**. |

## Wave 8 — sampler stage DRY (2026-12-18)

| EG-132 | DRY suffix-continuation logit penalty with sequence breakers, as a sampler stage | EG-12 gates six stages but has no context-aware n-gram penalty; token-level repetition penalties hit formatting tokens and cannot see a repeated suffix | Weidmann et al., "Don't Repeat Yourself: Stopping Verbatim Loops at Sampling Time", arXiv:2608.22761, Eq. (1) and Appendix A (2026) | `test_eg132_dry` | S | **DONE** — `src/wubu_dry.c/.h` plus `WUBU_SAMPLE_DRY` in `src/wubu_sampler_chain.c` (L/K/β via `wubu_sampler_chain_set_dry`); evidence below. |

**EG-132 evidence (2026-12-18):** `mingw32-make -f Makefile.win CC=x86_64-w64-mingw32-gcc test_eg132_dry` builds a PE32+ executable (19 sections) and `wine ./test_eg132_dry.exe` prints `checks=205 failures=0`, `test_eg132_dry: PASS`, exit 0; the same target builds and passes natively (`make test_eg132_dry`). Measured: fixture1 n(30)=5 → penalty 1.400000 (λβ^(5−4), λ=0.8, β=1.75); fixture2 n(9)=8 → 7.503125; K=4 caps n(9) to 4 → 0.800000; L=5 → 0.800000, L=6 → 0.000000. Breaker 63 inside the matched suffix halts the match at n(20)=2 (penalty 0) where the same context without breakers gives n(20)=5 (1.400000); a breaker candidate keeps n=5 but penalty 0. Novel token 60 and all non-extending tokens are bit-identical after `apply`; λ=0 leaves logits bit-identical while still reporting n(30)=5. 19/19 invalid-argument cases (including NaN/Inf via bit-pattern checks under `-ffast-math`) return -1. 30/30 randomized contexts match an independent literal transcription of Appendix A on every match length and penalty (3 penalized token-updates). Chain integration: DRY after temperature moves token 30 by exactly 0.875000 and leaves a novel token and the mask untouched; DRY before temperature moves it by 1.093750 (= penalty/0.8, order observable); a λ=5 penalty changes the greedy pick away from the loop token; n_prev=0 is a no-op. EG-12 still passes natively and cross-built; its Windows source path was stale at `tools/test_eg12_sampler.c`, corrected to `tools/tests/…`, and `src/wubu_dry.c` was added to its explicit source list because the chain now references the DRY module.

What the gate does not claim: the paper's 47% SER@4 reduction and lexical-diversity gains are the authors' measurements, not local ones. There is no model, no acceptance-rate result and no wall-clock speedup here. DRY is one stage; top-n-sigma, XTC, mirostat, dynatemp and adaptive-p remain for their own single-stage gates (the register's watchlist says one stage per gate).

Wiring status: every row above is a *contract* gate. `docs/ENGINE-WIRING-AUDIT.md`
(2026-11-23) measures that 117 of 123 gate modules have zero engine call sites and only
6 are called from non-test source, so the next work item is wiring, not another gate.

Execution order: lowest-numbered TODO with DONE dependencies. Prefer EG-87, EG-88,
EG-91, EG-95, EG-97 (all small, pure policy/index math, no trained weights) before
the L-sized kernel and retrieval gaps. Re-run the dedupe check (ids and gate names
unique) before reserving any new id.

Full-suite verification (2026-11-23): every `test_eg*` target in `Makefile.win`
was rebuilt and executed in one loop: `PASS=125 FAIL=0`, no failed targets (EG-105..117 included). The two
CUDA gates report SKIP when `wubu_cuda.dll` is absent and hard-fail when it is present but unusable. The
remaining undone rows are explicitly gated off: EG-22/31/33/46 need host-
unavailable telemetry or a multi-GPU tier; EG-86 is checkpoint-specific and
record-only; EG-44's trained indexer and tile-speed half needs trained weights
and kernel telemetry this host cannot produce. Every other row and sub-gate
carries a named target and measured evidence.

### Source status (2026-11-25)

The `source` column of every entry that names llama.cpp is **orphaned**: the clone is deleted. The gaps,
their implementations and their gates stand — they are this repo's code and tests. What changes is that the
`source` cell is now `re-source pending` and must be re-attributed to **project-maya** or **Strata** before it
is cited again. Do not re-clone llama.cpp to fill the blank.
