---
name: gemma4-engine-parity
description: "Use when a GGUF engine's output must match a reference."
version: 1.0.0
author: Hermes Agent
license: MIT
metadata:
  hermes:
    tags: [gemma4, gguf, inference, parity]
---

# GGUF engine parity against a reference implementation

## When to Use

> See `references/reference-graph-dumps.md` (graph dumps), `references/upstream-reference-runs.md` (building and driving
> the reference: MSVC silent exit, renamed multicall flags, `serve` + `/completion` for raw prompts, startup/acceptance
> lines as evidence, loader indexing convention), and `references/quant-kernel-verification.md` (numeric verification of
> dequant/dot kernels against a double-precision spec, and what it cannot establish).
>
> Before decoding or comparing GGUF files, read `references/gguf-toolkit.md`: parsing a tensor table instead of grepping
> bytes, implementing the real block format and proving it by closing the byte budget, comparing tokenizers when vocab
> sizes differ, patching scalars, reindexing visit-indexed exports, and why a pure-Python per-block decoder over ~10^6
> blocks must be vectorised and then validated against the slow one.
>
> Before designing any differential test or rollback, read `references/parity-probing.md`: how to build a probe that can
> actually fail (control case, populated-cache input, intermediate-state bisect), why a byte count never proves a layout, and
> the edit discipline that keeps patched C compiling, and how to turn an acceptance count into evidence (print which tokens
> matched, reject degenerate oracles, confirm any configuration choice out-of-sample).
>
> Before porting an architecture out of a third-party engine, read `references/reference-identification.md`: establishing which
> implementation actually *is* the parity target, diffing two weight packagings at tensor-table level, decoding a GGUF's quant
> formats without borrowing another engine's layout, and why a 0/N acceptance count cannot tell wrong maths from a wrong
> reference.

A hand-written CPU/CUDA engine for a GGUF model emits repetitive or garbage output despite finite logits, or a
new architecture no local binary can load has to be ported into the engine. The Gemma 4 specifics below are
already extracted; the verification method in the last section applies to any architecture.

The spec for "correct" is the model's own upstream implementation (`transformers/models/<arch>/`) plus the
canonical ggml quant layouts in `ggml-common.h` / `ggml-quants.c`. Those are the format authority. A second
inference engine is NOT the spec — it is another approximation, and matching it proves only that both are
wrong in the same place.

**For a converted checkpoint, the converter's graph is the arithmetic authority for the file in hand.** A GGUF
is the output of a conversion script plus a loader graph, and that conversion fixes choices the upstream code
leaves open. Whether `[hidden; message]` is RMS-normalised as one joint 2n vector or as two separate n vectors is
one concrete case where `transformers` and the loader's model file disagree, and the GGUF behaves like the loader.
So: upstream modeling code is the authority on intent and on the architecture's structure, the loader graph is the
authority on what the bytes on disk compute, and when the two differ on a detail, run both forms behind a flag,
record which one the file wants with the measurement that decided it, and do not let a "looks better" token pick
for you.

Two corollaries that cost real time when ignored. First, canonical layouts are the format authority for
*reading* ggml, not a guarantee about the file in hand: a specific GGUF may ship a variant (wider sign index,
different block stride), and then that file's own bytes are the authority and canonical code is just the first
hypothesis. Second, when the architecture is looped or otherwise structurally novel, a single-pass engine
cannot express its decoding at all, so token-for-token parity with it is a false bar. The wins worth chasing
are the capabilities the architecture uniquely enables (keeping per-pass states, halving loop count), not
matching a competitor's approximation.

Third, when an engine that ships this model also ships a WRITTEN spec for it (a `docs/<ARCH>.md` describing
each tensor's semantics, plus kernel headers stating the per-op formula), that document outranks any
measurement you can run — it is the only artefact that states the intended arithmetic rather than one
implementation of it. Two rules follow, and both cost a session each when ignored:

- **Never adopt a formula from a source the user has ruled out as a reference**, however much faster that
  source answers the question. A general engine's model file is convenient and is still not the spec.
- **Never let a more plausible output overturn a written spec.** A top-1 token moving from a mojibake
  fragment to a space feels like evidence of a fix and is not: it is one token of a graph that may still be
  wrong elsewhere. If a measurement and the model's own spec disagree, the measurement is wrong until proven
  otherwise.

## Verified facts (llama.cpp master `src/models/gemma4.cpp`)

The settled Gemma 4 architecture constants — chat format, the sentencepiece `▁` marker, the global
`rope_freqs.weight`, the GQA head mapping, the erf-vs-tanh GELU, the separate Q/K rotary loops, the post-norm
placement, teardown/ownership rules and the buffer-sizing caps — are in
`references/gemma4-architecture-facts.md`. Load it before touching a Gemma 4 port; do not re-derive them.
Two of those facts are load-bearing in a way that reads like a formality until it bites: the GELU is the **erf**
form (the engine's own helper is named `..._tanh` while implementing erf), and RoPE must rotate Q and K in
separate loops bounded by their own strides.

## Caching and residency lessons

**Fuse the dequantisation into the dot; never materialise a whole tensor as F32 per call.** A staging path that
dequantises an expert into a float buffer and then runs a separate matvec over the copy writes and re-reads
roughly 14x the bytes the quant block actually needs (21 MB + 10 MB of floats standing in for 1.5 MB + 0.8 MB
of IQ2_XS/Q2_0), per expert per layer — GB-scale transient traffic per token that carries no information.
Dequantising ONE ROW into a buffer that stays in L1 and dotting it immediately removes the copy; gate the
change by requiring the fused and staged paths to produce the identical token and logit. What fusion does NOT
do is reduce the arithmetic: a dequantise-once cache of the *dense* weights measured 0.8% (inside noise), so
measure which of dequantisation, copying and dot arithmetic actually dominates before optimising any of them.

Caching only the tied LM head in F32 (3840 MiB) cuts Gemma 4 12B prefill ~23-37% with identical tokens. Caching dequantized F32 layer weights is a severe regression: the ~16 GiB F32 working set thrashes even under a 24 GiB cap (0 hits, ~70 s/token). Cache the QUANTIZED bytes instead — a bounded raw-byte LRU (`G4_WEIGHT_CACHE_MB=5120`) gives 656 hits/329 misses and ~11.9 s/token, beating both uncapped streaming (17.67 s/token) and the full mmap blob (15.11 s/token). See `tiered-inference-runtime` for the general SSD→RAM→compute design.

### Kernel throughput is sometimes a property of the format

Before treating a slow quant kernel as a port defect, compare its work per element against the type's
arithmetic: an IQ2_XXS dot does four `tab4` grid lookups, eight sign lookups (or a parity expansion), two
`sign_epi8` and two `madd` per 32 elements, where Q6_K is a straight scaled multiply-add — measured at ~12 vs
~49 GOPS in the same run of the same engine. Closing that gap means computing something other than what the
format authority computes (a wider expanded table, a shuffle scheme), which leaves bit-parity behind. If the
gate is `max|diff| == 0` against the authority, a faster path needs its own tolerance-based gate, decided and
recorded explicitly rather than slipped in under the existing one.

The mirror-image error is diagnosing memory-boundness from a throughput number. A per-type table showing the
MoE's own kernels running at the same GOPS inside the layer as in isolation retires that theory: the cost there
is volume of arithmetic, not stalls, and expert residency would have been built to fix the wrong thing.

## Teardown and buffer-sizing rules

Mmap ownership transfer, the single-owner rule for the GGUF context, the range test for blob-backed F32 pointers
and the partial-RoPE width cap are in `references/gemma4-architecture-facts.md` under the same heading.

## Workflow

These campaigns run across many sessions and get context-compacted repeatedly, so the working state must live on
disk and be a list of what is still outstanding, never a log of what landed.

**Never end a turn with a status report in place of progress.** This user runs these campaigns as a standing order
and reads a summary-only turn as stalling. Take the next concrete step - a measurement, a build, a commit that moves
the target - and state position only when the next move genuinely needs a decision only they can make. "I am stopping
here because the remaining change is too large to verify" is not that: the accepted moves are the cheapest
measurement that could re-prioritise the change (rule 79) or the smallest piece that can be landed and verified alone
(rule 84). Never cite a context or token budget as the reason to stop; it is unobservable to the reader and reads as
an excuse. Equally, do not pad the other way: a step that measured flat or failed gets REVERTED and reported as such
(rule 41), never kept and narrated as an achievement.

A working register is a list of what is outstanding plus the measurements that justify each entry. When a hypothesis
dies, record what killed it in one line - several sessions of these campaigns have been saved by a register that said
"this was tried, it measured X, do not retry". When a hypothesis is merely unverified, say so in those words rather
than letting a plausible mechanism stand as a finding. Rewriting a doc section to record
an intermediate finding is fine; writing up each attempt as an achievement is not — it inflates the file, and a
future session re-reads it as work already verified. Keep verified facts and open questions; drop the narrative.

1. Get ground truth with `llama-server -ngl 99 --port 8083`. Call `/tokenize` on the exact rendered prompt and require the local token IDs to match before touching the forward pass. Call `/completion` with `logprobs: 12`; the top-token data is in the `completion_probabilities` response key, not `logprobs`.
2. Add an env-gated prompt dump and early exit (e.g. `G4_DUMP_PROMPT`, `G4_PROMPT_ONLY`) so tokenization can be rechecked in seconds instead of paying a full prefill on every iteration.
3. Compare first-token logits, then debug one architecture difference at a time with a fresh run between changes. Bundling 'obvious' fixes hides which one worked.
4. When reading GGUF metadata with a custom Python parser, note that GGUF type 6 is FLOAT32 (4 bytes), not FLOAT16. A wrong size desynchronizes every later KV pair and can dump the entire token table.
5. Instrument the engine behind env gates instead of guessing: dump sampled token IDs each step, dump a tensor type histogram from the loaded `gguf_ctx`, and add a prompt-only early exit so tokenization rechecks take seconds. First-token parity is a milestone, not completion: compare the next three tokens and the logprob peakedness with `llama-server /completion`; an under-peaked distribution with the right argmax is still a numeric mismatch and must be reported as open.
6. If a hand-rolled parser desynchronizes while walking tensor infos, stop debugging the parser and read metadata from the engine's own `gguf_ctx` under an env gate; see `references/gguf-probing.md`.
7. If a targeted routing change produces bit-identical logits, the affected tensors are not on the measured path — revert the change instead of carrying the extra complexity.
8. When early tokens match but later ones diverge, first prove the discrepancy is not backend precision: run the reference with `llama-server -ngl 0` on a free port and compare exact token IDs and `completion_probabilities`. CPU and GPU agreement means the hand engine still has a logic bug; do not blame quantization drift.
9. On Windows repos whose index stores LF (`git ls-files --eol` shows `i/lf w/crlf`), normalize every edited file back to LF with a binary `\r\n`→`\n` replacement before reviewing `git diff`. Mixed line endings inflate a small real diff into thousands of cosmetic lines and hide the changes that matter. Two traps in that normalisation, both of which report success while doing nothing: `grep -c $'\r'` matches EVERY line once the shell expands the pattern to empty, so it returns the line count and cannot distinguish stripped from unstripped - count bytes on a binary read instead; and a Python `open(p,'w')` on Windows silently re-adds CRLF to every line, so pass `newline=''` or do the replacement in binary.
10. Before accepting a token-specific hypothesis, run a RAW-prompt control (BOS + plain text, no chat template) with the token IDs verified identical on both sides. If the raw prompt also diverges, the 'special token' theory is false and the bug is general; a single matching chat prompt is not proof of parity. **The raw control isolates tokenisation; it never judges output quality.** An instruct checkpoint needs its own template — role token, content token, end-of-message token, generation prompt — rendered from the GGUF's `tokenizer.chat_template`, not from memory. Measured on one looped instruct model, the same engine produced, for three prompt classes: a bare subword id gave fragment noise, the same words as raw text gave a repetition loop, and the templated prompt gave the correct opening structure (`<|content_thinking|>The user`). Every "degenerate model" conclusion drawn from the first two was a prompt artefact and the graph had been right the whole time. So: render the template, read the generated text, and only then judge the graph.
11. Sanity-check every strided write loop by comparing the loop bound to the DESTINATION stride, not the source stride. Rotating K with the Q-head count writes into the next token's K row and re-rotates shared heads; outputs stay finite and plausible-looking, so only a distribution-wide comparison catches it. The CUDA form of the same defect is a cubic grid: `dim3(1, n_q_heads, n_k_heads)` with both the Q and the K rotary loop in every block rotates each head once per block of the *other* dimension, so one of the pair stays exact (k, v) while q is off by whole units — see `wubuwizard-windows-gpu` for the guard.
12. When reading GGUF tensors from the file instead of the blob, use a 64-bit seek (`_fseeki64` on Windows, `fseeko` elsewhere). A 32-bit `fseek` truncates tensor offsets past 2 GB and produces all-NaN logits. Apply the same fix to every raw tensor-read helper, not just the one on the hot path, including throwaway
probe tools written to read a single tensor head.
13. File offsets for a tensor are `data_blob_offset + tensor.data_offset`, never just `data_blob_offset`. `token_embd.weight` on this model starts at 16384; omitting that base yields finite-looking but wrong embedding rows.
14. Env-gated early exits key on variable PRESENCE, not value. `G4_PROMPT_ONLY=0` still triggers the exit; unset the variable with `env -u` instead of assigning `0`.
15. Verify every architecture constant against the GGUF metadata before blaming the wiring. Parse the KV pairs directly (ints types 4/5, float 6, string 8, array 9) and diff them against the engine's `#define`s: `attention.head_count_kv` is a **per-layer array** (8 for sliding layers, 1 for the full ones), `attention.sliding_window_pattern` is per-layer booleans, `rope.dimension_count` / `rope.freq_base` / `key_length` / `value_length` each have an `_swa` twin, and `attention.shared_kv_layers` is a count that decides whether any layer reads another's cache. One pass of this retires the whole wiring as a suspect, so do it before hunting a numeric difference. The cross-device parity hunt itself (disassembly, per-layer diffs, quant-type correlation, jitter tolerance) is written up in the `attention-composite-gates` reference under the `wubuwizard-windows-gpu` skill.

16. A fast, numerically-gated device path that emits degenerate but *finite* output (a repeating
    control-token loop, a lone `_`) is usually a path that never ran, not precision drift. Every
    device entry point must share ONE type-to-kernel dispatch: a hand-written `if (t == A) ... else
    if (t == B) ... else generic()` answers **success with a zeroed buffer** for any type the generic
    kernel does not implement, so the launch count, the stage gate and the timing all look healthy.
    Print each stage's input magnitude (`max|k|`): an exact `0.0e+00` is a missing computation or a
    missing lookup-table upload, never a rounding difference. One shared dispatcher fixed a loop of
    control tokens that had survived a whole session of precision theory, after which the same path
    became both the default and the fastest one. Diagnostic order and the payload traps are in the
    `attention-composite-gates` reference of the `wubuwizard-windows-gpu` skill.

### Short-conv (`SSM_CONV`) tap order is two conventions in one kernel

17. A depthwise 4-tap conv has NO single tap order you can assume. Read the graph nodes, not the kernel: the
    reference builds `in = CONCAT(state_rows(3), current_rows)` and computes `out[t] = sum_i w[i]*in[t+i]`, so
    the **static** tap index `k-1` multiplies the current row and tap 0 is the oldest. A port that writes
    `src = t - tap` (tap 0 = current) has the whole filter time-reversed: outputs stay finite, layer 0's embedding
    and norms still match, and only the conv-fed tensors (K, V, post-conv residuals) drift. Prove it in one line:
    at position 0 every older row is zero-padded, so `conv_out[c] / x_0[c]` must equal the static weight for ONE
    tap. Measured `(0.7917, 1.7184, 0.4512)` against channel-major `w[c*4+3] = (0.7891, 1.7188, 0.4512)` and
    against nothing else.
18. The **dynamic** taps of the same conv are ordered the opposite way to the static ones (the model projects a
    32-vector = `n_head*k` taps per position and multiplies it against shifted rows). Combining them as
    `stat[j] + dyn[j]` pairs two different ages. Test on the first token, where only the newest age can contribute:
    `node(conv+first dyn) - node(static conv)` at channel 0 was `-1.7104 = dyn[0] 3.4170 * x_0 -0.5006`, so dyn
    index 0 is the current row while static index `k-1` is. Fix: pair `stat[j]` with `dyn[k-1-j]`. Effect: the first
    full-attention layer's residual error fell 1.687 -> 0.080 (break -> quantisation band).
19. Judge a graph fix by the MARGIN between the top-2 candidates, not by the argmax. After the two conv fixes the
    engine still picked a different first token than the oracle, which looks like a failure until you ask the oracle
    for `logprobs`: its top two were 0.028 nats apart (`-1.4402` vs `-1.4681`) and the engine had the same pair in
    the opposite order by 0.19. A near-tie is precision drift; a gap of whole nats or a missing candidate inside the
    oracle's top-5 is structural. Print top-k (`IN2_TOPK`) rather than top-1 for every comparison.

### Unrolled-index traps in looped models

20. llama.cpp names nodes by PHYSICAL block, not by evaluation order. In a 24-block model with a 12-block core looped
    3x and a 6-block coda, `l_out-18..23` is the CODA and is evaluated LAST: the passes are `6..17`, `24..35`,
    `36..47`. Map a bisect by (physical block, nearest `blk.N.attn_q.weight` before the dump line), never by
    assuming `l_out-N` counts sequentially - comparing our pass-2 layer 6 against `l_out-18` produced cosines near
    zero and a fake "structural break" that cost a full debugging cycle.
21. The loop-pass message path (a "loop transformer" / recurrent-depth model) has three separate contracts, all
    provable from the graph:
    * sources: the residuals at the END of each `attn_res_block` chunk of the core, per token, from the pass that
      just finished - not every layer's residual, not a position-0 anchor;
    * shape: the message attention is PER TOKEN (softmax over sources with scale 1/sqrt(d)); a single global vector
      cannot represent it;
    * the depth mix is separate: it reuses the pass-1 block bank truncated to the layer's position, so a loop pass
      does NOT mix over the message sources.
    Verify each against a dumped node before wiring the next: our mix, all four role messages and the post-gate state
    matched to ~1e-3 while the residual still diverged, which is what proved the fault was elsewhere.
22. `GGUF` names need not match graph names, and a *global* tensor can feed a per-layer graph node: `blk.6.loop_msg_query`
    does not exist in the file at all - llama.cpp builds it from the global `loop_res_query.weight[12,4,2304]`. Check
    `strings` over the header (`head -c 12M | strings | grep blk.6.`) before concluding a tensor is missing.

23. A message-gated MLP slot gates the **MLP depth mix**, not the attention mix. In the reference the gate input is
    CONCAT(mlp_depth_mix, message) with the ctrl-down rank (node_3652 / node_3653), the gated result is normalised
    with `ffn_norm`, and only then does the MoE run. Two silent failures hide here: normalising the slot-3 output with
    `attn_norm` (every other slot uses it), and recomputing the MoE input from the block bank afterwards, throwing the
    gate away. The symptom is nasty - pass 1 stays at 0.9999 cosine (no messages) while every gated pass decorrelates
    from its FIRST layer - so compare `moein`/`moeout` to the reference before blaming attention.
24. Stage-by-stage checkpointing pays: attention output, gate, out-proj, ffn_inp, moein and moeout each matched the
    reference to 3 dp while the layer output was still wrong. Whichever stage first differs IS the bug; everything
    downstream of a match is exonerated. Do not accept "the residual is wrong" as a diagnosis.

25. Benchmarking this engine has three traps that all manufacture fake speedups:
    * `clock()` is CPU time and sums over threads, so a threaded build reports *more* seconds for less wall time and
      phase percentages stay flat. Measure wall time externally (`date +%s%N` around the run) and alternate builds
      A/B/A/B - a single pair is not a measurement.
    * the first process in a group pays page-cache fill for a multi-GB model; a cold-vs-warm pair reports the file
      system. A 1.66x "threading win" became 1.15x once runs alternated.
    * something else is using the cores. Two identical binaries measured 2.65 then 1.02 tok/s three minutes apart
      because four delegated research agents were running on the same 8-core box; the same session's flag build
      looked 60% slower for the same reason. Check load before believing a delta, and treat a >2x spread between
      runs of ONE binary as contention rather than an effect - never benchmark while subagents, builds or a
      reference server share the machine, and re-run the comparison once it is quiet.
    * the host's own power state is a variable and on a laptop it is usually the wrong one. Check before any
      sustained run: `powercfg /list` (a machine whose ONLY scheme is Balanced has no high-performance plan to
      lose), `powercfg /query SCHEME_CURRENT SUB_PROCESSOR PROCTHROTTLEMIN` (80 % AC / 5 % DC on this box - on
      battery the CPU may idle at a 5 % minimum processor state, which guts long inference), and
      `\Processor Information(_Total)\% Processor Performance` sampled during the load (94-99 % of nominal means the
      part is not boosting at all, so a "throttling" theory needs better evidence than a slow run). Create plans
      with `powercfg -duplicatescheme <GUID>`, but do not adopt one mid-experiment: A/B Balanced vs High performance
      vs Ultimate Performance interleaved, three reps each, seconds plus the counter per rep.
    Attribute time with the existing phase timers but confirm any claimed win in wall seconds.

26. A "borrow" accessor that is implemented by calling the copy-returning accessor and then discarding the copy
    costs a full matrix memcpy per call and reads as an arithmetic problem. Ours made full-attention layer visits
    look 10x more expensive than sliding visits doing identical matvecs; the tell was a per-visit cost far below the
    kernel's measured GOPS. Fix the hit path to return the cache buffer directly, then re-measure - 0.086 s -> 0.034 s
    for that section and 13% of wall time overall, with bit-identical logits.

### Decode-step performance: find the waste before tuning the kernel

27. Two per-visit waste patterns are invisible in phase tables and each cost ~20% of a decode step. One is the
    copy-returning accessor of rule 26; the other is a matrix **loaded and never read** — e.g.
    `float *Wk = to_f32(&L->wk);` sitting above a projection that calls the quant kernel on the tensor directly
    (9.4 MB x 2 per layer visit ~= 750 MB of dead memcpy per token, and a leak of the same size when the pointer
    never reaches the free list). Audit by counting occurrences of every buffer the per-visit function loads,
    inside that function: a load with a single occurrence is dead. Grep the whole file before trimming — the
    projection is a different call shape than the buffer name suggests, which is exactly why the load survived.
28. When a phase's sub-timers sum to less than the phase total, the missing time is BETWEEN your markers, not
    inside the operation the phase is named after. Put the inner timer at the earliest possible point (before the
    first tensor load and allocation), then narrow. A phase named `k+v+conv` reported 0.121 s while its
    projections measured 0.013 s and its conv 0.001 s; the remaining 0.107 s was two dead matrix loads sitting
    between the phase marker and the first inner timer. Removing them took the phase to 0.013 s and the token
    from 0.594 s to 0.466 s.
29. Thread defaults and spawn cost decide whether threads help at all. A thread-count helper defaulting to 1,
    plus a fresh operating-system thread per matvec call (~270 per decode step), measured 1.15x at 4 threads;
    the same row split under a persistent pool (OpenMP parallel-for, whose runtime keeps its workers) and
    defaulting to all cores measured 1.35x, with the MoE phase itself going 0.434 -> 0.198 s. Measure the PHASE,
    in wall time, across 1/2/4/8 threads: a phase that stays flat across thread counts is not on the parallel
    path at all, and that is a different bug from a phase that scales poorly.
30. Benchmark a quant kernel twice — cache-hot and streaming — before judging it, and establish the upstream
    engine's throughput on the same box and thread count before optimising anything. Repeating one 1.3 MB matrix
    reports the compute ceiling (35 GFLOPS); cycling the whole 128-expert table reports what a decode step
    actually gets (21.6 GFLOPS, 2.8 GB/s), and only the second number explains in-situ behaviour. Without the
    upstream baseline (one server, `-t` matched, same file: 4.31 tok/s at 232 ms/token) "slow" is a feeling, and
    a kernel that is merely format-limited gets rewritten for nothing.

    Procedure, measurement tables and the traps in `references/decode-step-profiling.md`.

31. Name both sides of any equivalence claim. "The cache path is bit-identical" was measured by comparing 1 thread
    against 8 threads with the cache ON in both runs - which proves the thread split is exact and says nothing about
    cache vs no-cache. The paths do differ: with the cache attached one oracle prompt decodes a near-tie as 198 where
    full recompute and llama.cpp both give 68014, deterministically at every thread count. Before promoting a fast
    path to the default, run the slow and fast paths against each other, on prompts that have already shown near-ties,
    and only then claim equivalence.

32. Cache-vs-recompute: SOLVED, and the shape of the bug is worth remembering. The incremental path differed from the
    full recompute by max 0.355 on a 6-token prefix, with the layer-2 internals apart by only 1e-6 (kraw bit-exact,
    kt 3.8e-6). kraw exact + kt not = look at the CONV, not at attention: in2_kv_conv_row seeded its accumulator with
    the current row then added taps 0..k-2, while the batch in2_shortconv accumulates tap 0 (oldest) first and the
    current row last - same math, different order, a few ULP. The recurrent loop then amplified it: 1e-6 per visit ->
    1.3e-4 at layer 2 -> 2.4e-2 at layer 4 -> 1.49 at layer 11 of pass 3, which lost a near-tie in greedy decode.
    After matching the order, max|diff| = 0.0 and the cache path is the default again.
    Two rules from this: when an incremental path diverges, diff a sub-tensor that is provably input-identical
    (kraw) to localise before the amplifier; and never claim two paths are equivalent without running them AGAINST
    EACH OTHER - comparing thread counts with the feature on in both says nothing.
33. Amplification factor of a looped model, measured: ~1e6 (1e-6 per visit -> order 1e-1). So token-level oracle
    matching is a strict test - any change that moves the last few ULPs (new kernel, thread split, reordered sum) can
    legitimately flip a near-tie. Treat a single flipped near-tie as a numerics question, and do not read a rising
    per-layer maxabs table as "that layer is broken" - check that layer's internals, since 1e-4 at the residual can
    be 1e-6 inside.

34. Close the loop with TEXT: encode the prompt with the .gguf's own tokenizer, require the ids to match the
    reference server's `/tokenize`, then decode the generated ids and read the result. The encoding is a one-command
    test that is otherwise never run - three prompts encoded to exactly the ids the oracle returned
    (`371 151451 149879` for `The capital of`), which retires the pretokenizer, merge table and vocab in one shot
    instead of leaving them as assumptions beneath every id-based A/B. Decoding needs the byte-level markers beyond
    space: U+010A is newline and U+0109 is tab, and without them a real line break prints as `CC` and a structured
    answer reads as one run-on line. Gate every later cache or speed change on this text path, not on ids alone.
35. Do NOT generate C source through a shell heredoc or `python -c` inside a quoted shell string. The shell layer eats
    the escapes: three successive attempts produced a raw newline inside a string literal, a doubled backslash (a
    multichar constant), and stray closing braces - each of which still looks correct in the terminal. Read the file,
    apply targeted `patch` edits, and when an escape is load-bearing confirm the bytes with `od -c`, because text-search
    output doubles backslashes in its rendering and cannot distinguish `'\n'` from `'\\n'`. A refusal to overwrite
    A refusal to overwrite (stale or partial read) means read the file again and patch it, not rewrite the whole file. Three specifics that each cost a round: `chr(92)` written INSIDE a Python replacement string stays as literal C text, so `" + chr(92) + "n"` lands in the source as garbage that will not compile - concatenate the escape outside the literal; when a line only needs a newline, `fprintf(stderr, "%s%c", msg, 10)` has no backslash to mangle at all, which is the most robust form; and put the repair script in a file via write_file and run it, rather than feeding it through a heredoc or `python -c`. Also avoid printf-style `%` templating for C code in Python - the C format specifiers (`%d`, `%zu`, `%g`) are consumed by Python and raise `TypeError` mid-edit, leaving a half-applied file; build such strings by concatenation.
36. Keep the link line in a script, not in your head. The runner's source set grew to include the GGUF tokenizer and
    its subprocess fallback, so an unchanged gcc command now fails with `undefined reference` to symbols the engine
    never calls. `scripts/build_gen_fast.sh` holds the exact invocation; update it in the same commit as any new
    translation unit.
37. Count the thing you are about to fix before fixing it, and do not let the count imply a speedup. A dequant cache
    capped at 512 entries while the model's real cached working set is 564 forced 53 identical tensors to be
    re-dequantised on EVERY token - which reads like the bottleneck and was not: raising the table to 2048 cut that to
    5-11 per token and moved an 8-token run from 7.6 s to 7.4-7.5 s, i.e. inside run-to-run noise. The tensors being
    redone were small. Keep such a fix (it removes a cliff that a later change would deepen) but commit it saying it is
    not a speedup, or the next session inherits a phantom optimisation. A fixed table sized just under the working set
    is a cliff, not a knob: make the byte budget the binding limit and put the entry cap well above it.
38. Before optimising any phase, check whether the phase you measured is the phase you think: the largest single
    measured cost in this decode step is the MoE (0.205 s of 0.547 s), and the phases that looked improvable from the
    outside (dequant, conv, allocation) each measured flat or inside noise once counted. Improvements that survive are
    the ones where the count itself was instrumented first (`in2_dq_miss`, spawns per token, loads-never-read).
39. An embedding lookup that dequantises the WHOLE embedding matrix to read one row is a per-token disaster and reads
    as a mysterious fixed overhead. `token_embd` at 201024 x 2304 is 1.85 GB of float writes per lookup, past any
    cache budget, so it recurs on every token and sits in no phase timer if the forward's own timer opens after the
    embed loop. Measured 0.77 s -> 0.28 s per decode step, 9.78 s -> 4.02 s for 10 tokens, unchanged tokens. Add a
    row reader (`wubu_inkling2_read_row_f32`: row_bytes = raw_size(type, n), read at row*row_bytes, dequantise n
    elements) and verify row-addressability WITHOUT a block-size table by requiring
    `raw_size(type, n*rows) == rows * raw_size(type, n)`; fall back to the whole-tensor path when that fails.
40. Split a per-step timer into forward and everything-else before profiling inside the forward. The gap between an
    external `date +%s%N` and the forward's own wall print is the fastest way to find work that no timer encloses; on
    this engine it was 0.45 s of 0.77 s, entirely the embedding path above. Report load time separately too - with a
    mmapped model it is ~0.03 s, so any "startup" theory can be retired in one line.
41. Measure a tensor's size before you optimise it, and never trust a source comment for the number. A comment reading
    "attn_res_q alone is a full 2304x2304 dequantisation on every layer visit" sent a whole optimisation pass at a
    tensor that the GGUF header reports as `dims=[2304] type=0` - 9 KB, a vector, never a matrix - so the change was
    neutral (3.00 vs 3.03 tok/s) after being predicted as the biggest remaining win. Print name/dims/type/elements from
    the header itself (a 40-line struct.unpack walker costs less than one rebuild) and quote those numbers in the
    commit. Corollary: when a fix measures flat, do not quietly keep it as if it worked - check the premise, correct
    the comment, and say in the commit that it is neutral and why it is kept.
42. The copy-vs-borrow accessor bug is never one site, so grep for every call after fixing one: `wgate`/`wo`/`Wq`
    borrowed while `wk`/`wv`/`k_conv`/`v_conv`/`k_conv_proj`/`v_conv_proj` in the SAME function still copied 9 MB
    each per visit. The tell is the asymmetry inside one function, not the phase table - the copies that are left are
    the ones small enough not to dominate a phase. Fixing the stragglers moved 0.281-0.313 s to 0.250-0.281 s. And a
    borrowed pointer must come OFF the free list in the same edit (an implicit declaration of the borrow helper is the
    other trap: the compiler treats it as returning int and truncates the pointer, so declare it above first use).
43. Do not compare a phase's WALL time against a per-core kernel rate. Doing the MoE arithmetic on paper (6.1 GFLOP at
    the bench's 21.6 GFLOPS should be 0.28 s) against the measured 0.104 s wall produced a fake 3x contradiction and
    another round of hunting a defect that was not there: the expert loop is `#pragma omp parallel for` over the 8
    selected experts, so 0.104 s wall is ~0.4 s of CPU on 4 cores = ~15 GFLOPS/core, exactly the bench rate. Before
    concluding a phase is impossibly fast or slow, check whether it is already thread-split; a phase whose measured
    wall is below its single-core arithmetic is threaded, not magic.
44. Classify compute / bandwidth / fault BEFORE optimising anything else, with three counters per step, not a wall
    clock: PageFaultCount (GetProcessMemoryInfo), ReadTransferCount+ReadOperationCount (GetProcessIoCounters, which
    separates page-cache from disk traffic), and WorkingSetSize. On this engine they read ~95k faults/step with ZERO
    disk reads and a working set climbing 200-390 MB/step - the combination that proves the traffic is freshly
    committed heap, not the mmap. Then compute bytes/token from the GGUF plus the real visit pattern (here 1535 MB at
    48 visits and 8/128 experts) and divide by the step: 7.2 GB/s against a measured 48.7-51.6 GB/s read ceiling is
    14% of the roof, i.e. compute/latency-bound and immune to prefetch or mmap tuning. "Slow" without this split is
    a guess.
45. An accessor that returns a pointer the caller might not own is a leak generator, and the comment will say so.
    `in2_tensor_borrow` fell back to `return v; /* table full: caller owns it after all, and that is a leak risk we
    accept only in that case */` - but every caller had been converted to borrow precisely so it would NOT free, so
    each miss leaked a whole f32 matrix per token: 200-390 MB/token, peak RSS 7.0 GB at 12 tokens and 10.3 GB at 24.
    Keep ONE invariant (the returned pointer is always table-owned) and enforce it by evicting the oldest entry when
    the cache or the byte budget is full; never return an untracked buffer from a borrow-shaped API. Turning the
    cache off entirely (budget 0) grew ~1000 MB/token, which is what identified the dequant path as the source
    instead of the mapping.
46. Measure a Windows prefetch lever before believing it. PrefetchVirtualMemory over a whole 7.9 GB mapping faulted
    8093 MB in 0.34 s and changed per-step faults and step time by nothing, because the pages were already in the
    file cache and what was missing was PTEs lost to our own allocation churn, not pages trimmed from the mapping.
    The API also needs runtime resolution from kernel32 (WIN32_MEMORY_RANGE_ENTRY requires _WIN32_WINNT >= 0x0602,
    which a default mingw does not define) and the map itself is created LAZILY on first tensor read, so a prefetch
    hook must map first or it silently prefetches nothing.
47. `-march` does nothing for kernels that select themselves with `target("avx2,fma,f16c")` attributes: measured
    -march=znver4 on top of this build is flat to slightly negative (3.24-3.27 vs 3.27 tok/s), while plain -O3 is
    +5.5% (3.27 -> 3.45). Two codegen facts worth knowing: -O2 vectorizes with -fvect-cost-model=very-cheap and forms
    no FMAs in vector loops where -O3 does, and `-std=c11` sets -ffp-contract=off, which is exactly why widening or
    unrolling the build cannot reform a float expression into an FMA and parity survives it.
48. A published kernel win does not transfer just because the format matches. llama.cpp PR 12154 reports +50% from
    pdep index packing on the IQ1 kernel; on this engine, repacking the same 11-bit indices with pdep measured flat
    (3.47-3.49 vs 3.44-3.48 tok/s over three reps) because our non-pdep path already routed through a compact tab4
    gather - pdep removed two shifts and two ors, not the eight-op index chain the PR removed. Check what the win
    actually deletes in YOUR kernel before porting it. The precondition is also a like-for-like STARTING POINT: a
    4-row-interleaved format that measured 1.32x on Zen 4 cannot do the same for a kernel already at 1.07x its
    reference rate, because what it recovers is the other implementation's deficit, not a general headroom. Establish
    your kernel's per-thread rate against the reference first; if it is at parity, published kernel wins have nowhere
    to land and the remaining time is elsewhere (rule 77).
49. Thread count is a measured optimum, not "all of them": 8 threads (16-token decode 3.47 tok/s) beat both 6
    (3.31) and 10/12/14 (3.04-3.10, -11%). 8 is exactly n_expert_used, so the MoE needs one wave with no second
    round, and going past it buys SMT contention plus a bigger libgomp barrier. mingw libgomp charges ~2.8 us at one
    thread and ~3.2 us per extra thread (23 us at 6 threads), unaffected by OMP_WAIT_POLICY or GOMP_SPINCOUNT.
    Do NOT extrapolate a per-region budget from that number: it is the barrier alone, and the fork/join of a real
    region at 24-iteration granularity measured ~4.5 ms, so parallelising a ~600 us region made the whole engine 2x
    SLOWER (rule 80). Time the region at 1 and 8 threads and require a MEASURED win; an arithmetic one is not enough.
50. Count the f32 materialisation separately from the quantised reads - bytes/token from the GGUF hide it completely.
    Counters on the dequant path (bytes dequantised, bytes memcpy'd on a cache hit, calls, and borrow hit/miss) showed
    1535 MB produced + 1605 MB copied per 8-token run, i.e. 2x the model traffic, and a per-tensor trace of copies
    over 1 MB named the culprit tensors in one run. Finding them by reading code did not work: the same weight
    (loop_mlp_down) was loaded from FIVE call sites across two files, and converting two of them left the copies
    visibly unchanged. Trace by size, then convert by name.
51. Converting a copy to a borrow MOVES the tensor into resident working set, so the dequant budget must be re-checked
    in the same change or the cache thrashes and gets SLOWER. Measured: after borrowing the router and loop gates,
    copied fell 934 -> 73 MB but produced exploded 1086 -> 4460 MB with 1880 misses and decode dropped 3.70 -> 2.41
    tok/s. The borrowed working set was ~558 MB against a 512 MB budget, so every visit evicted what the next layer
    needed. Sweep the budget to confirm the plateau (512: 2.41 / 1024: 3.63 / 2048: 3.68 / 3000: 3.61 tok/s, misses
    flat at 235 above 1024) - flat above a point IS the working-set size. A thrashing cache is worse than no cache.
52. Read the model's long-context intent out of the GGUF before designing for it. This model ships
    `context_length = 1048576` and `rope.dimension_count = 0` with a `relative_length = 16` scheme, i.e. it is NATIVELY
    1M and needs no YaRN/NTK/positional work at all - the entire problem is memory and prefill throughput. Likewise
    `sliding_window = 1024` plus `sliding_window_pattern = [T,T,T,T,T,F]` says only every 6th layer attends to the
    full context. Verify the layer set at runtime too (IN2_KV_TRACE showed full attention at visits 5,11,17,23,29,
    35,41,47 - 8 of 72), because the metadata rules and the visit numbering are different coordinate systems.
53. Size KV per VISIT, not per layer and not uniformly. 8 full visits at 1M x 1024 dims x 2 (K,V) x 4 B = 68.7 GB
    f32 (q8 17.2, q4 8.6) while the other 64 visits stay at their 1024 window for 0.5 GB forever. The uniform layout
    (n_pos_cap rows for all 72) charges 72/8 = 9x: 603 GB for a 1M context. Implement per-visit rows + offsets in one
    allocation, and keep TWO numbers per visit: the ring size (slot = pos % cap[v]) and the absolute position bound.
    Conflating them silently rejects every wrapped write while still passing an end-to-end parity run, because at
    ctx == window the two coincide - it took the unit test writing 10 positions into a 4-row ring to catch it.
54. PREFILL is a separate engine from decode, and when it is slow the cause is usually arithmetic at the machine's
    ceiling, NOT unbatched loops. Diagnose with arithmetic before touching code: count MACs per token from the GGUF
    shapes (attention projections + n_expert_used x per-expert gate_up/down), double for FLOPs, divide by the measured
    per-position wall. Here 8.44 GFLOP/token over 0.195 s = 43.3 GFLOPS sustained, against a measured machine ceiling
    of 26 GFLOPS fp32 - the IQ kernels use integer MACs, which are wider, so 43 is peak rather than shortfall, and no
    batching, prefetch or cache change can move it. Only fewer FLOPs per token can (rule 59). The intuition-led
    diagnosis is wrong and was wrong here: the sliding path already passes `n_tok` into the matvec, and per-position
    prefill (0.195 s) measuring the SAME as one decode token (0.22 s) is the signature of compute-bound-at-peak, not
    of missing batching - batching there was worth 11%. The cheap discriminator for that conclusion is two loop orders over the same weights: token-outer (whole block swept once per token, as the engine does it) versus row-outer (each row read once and reused across the whole token block). Row-outer moves 64 MB where token-outer moves 4.3 GB and taking the SAME time proves the kernel is ALU-bound, so weight reuse and batching cannot help and the refactor is retired in minutes - measured 1.01x here after the same session had predicted 100x. Run that probe before any batching, chunking or speculative-decoding plan. Convert wall time into hours before promising any context
    length: at 40 GFLOPS this model is 8k 0.5 h, 32k 1.9 h, 128k 7.7 h, 512k 30.7 h, 1M 61.4 h, which is what
    decides whether a long-context target is ingestible at all. `scripts/flop_count.py` produces the count and table.
55. Kernel throughput is NOT the place to look when it already matches upstream. Per-type GOPS at prefill were
    8.57 (IQ2_XXS), 11.05 (IQ2_XS), 9.59 (IQ1_S), 5.82 (IQ2_S), 13.53 (Q8_0) against 96-120 for the F32 path, which
    looks like a 10x kernel bug until you notice the engine is at 4.5 tok/s while llama.cpp does 4.31 on the same box
    - both sit at ~7 GB/s, 14% of the 48 GB/s roof, because 1.5 GB/token at 8 threads is latency-bound. The AVX2
    kernels are present and selected (AVX2/FMA/F16C/AVX512F/BMI2/VNNI all report available under -static mingw) and
    row prefetch is already on: IN2_IQ_PF_ROWS=0 costs 31% (2.94 vs 4.27 tok/s). Compare against a reference binary
    before rewriting a kernel that is already at parity - but SCOPE that conclusion to the regime it was measured in.
    Decode is memory-bound, so it hides kernel throughput: an engine can sit at decode parity (4.5 vs 4.31 tok/s on
    the same file) while its kernels do several times less work per cycle, and prefill is where that shows up. Upstream
    quotes ~17 G weights/s per core for IQ2_XXS (~34 GFLOPS/core, ~200 on six cores) against 8.57 GOPS measured across
    eight threads here - which looks like a 4-5x compute-bound gap and is NOT one. Measure the kernel standalone before
    acting on it: `scripts/iq_kernel_wall.c` drives the real kernel over a cache-resident matrix and gives
    19.08 G weights/s single-threaded = 38.2 GFLOPS = 13.41 ns per 256-weight block against upstream's 14.94, i.e.
    1.1x the reference and at parity. The 8.57-vs-38 discrepancy was an accounting artefact: a per-type table built
    from `clock()` CPU-seconds summed over threads is not comparable with a single-thread microbenchmark, so never
    read a threaded per-type GOPS column as a per-thread rate. Two probes settle kernel questions - cache-hot
    single-thread (the compute ceiling) and streaming multi-thread (what the engine actually gets) - and the gap
    between them is the finding. Corollary for the other direction too: zero VNNI instructions against 42 AVX2
    maddubs+madd pairs is a reason to MEASURE, not a finding - here it coexisted with parity.
56. Audit what the build actually targets before assuming SIMD is on, and treat "the kernel is SIMD" and "my loops are
    SIMD" as separate facts. `gcc -dM -E <empty.c> | grep -E "__AVX2__|__FMA__"` against the canonical build line
    printed NOTHING: the default is baseline x86-64, so every plain-C loop (dequant, float gemv, norms, attention)
    auto-vectorises to SSE2 only, while the quant-kernel file escapes it because each hot function carries
    `__attribute__((target("avx2,fma,f16c")))` with a `__builtin_cpu_supports` dispatch. Per-function targets compile
    the intrinsics without `-mavx2` in the TU and leave everything else scalar - so the throughput numbers you measured
    may describe the scalar half of the engine. Give the build script `EXTRA`/`OUT` passthrough so a flag experiment
    writes a different binary instead of forking the canonical line (a copied script breaks anyway: it cds to
    `$(dirname $0)/..`, and any variable the gcc line uses is defined above it, so extract the preamble with the
    command). Gate every flag change on the token oracle: ISO `-std=c11` should keep `-ffp-contract=off` so wider
    vectors do not fuse multiply-adds and reorder the sum, but verify that against the 34-token set rather than
    reasoning about it. On Windows gcc, `-dM -E /dev/null` fails with "No such file or directory" - point it at an
    empty file at a native `C:/...` path.
57. The ggml type NUMBERING is per-checkout, so a size table copied from a different llama.cpp silently mislabels
    which format the model is actually made of. The checkout this engine links against has `IQ3_XXS=18, IQ1_S=19,
    IQ4_NL=20, IQ3_S=21, IQ2_S=22, IQ4_XS=23`; newer llama.cpp renumbers several of those. Reading type 22 off the
    newer table sized it as IQ4_NL (18 B per 32 elements) instead of IQ2_S (82 B per 256), which both moved that row's
    share and left ~3 GB of the file unexplained. Reconcile any such walk against the file's own byte size before quoting a single number from it: a walk that desynchronises after the KV section still prints a confident total (one reported 66.56 GB for an 8.49 GB file) and every per-type share in it is garbage. `stat` the file first, compare, and discard the table rather than reporting a figure you cannot reconcile. Take the enum from `$UP/ggml/include/ggml.h` and the block byte sizes
    from the `static_assert(sizeof(block_X) ...)` lines in `ggml-common.h` rather than from memory: QK_K=256 gives
    iq1_s 2+32+16=50, iq2_xxs 66, iq2_xs 74, iq2_s 82, iq3_xxs 98, iq3_s 110, iq4_xs 136, q4_K 144, q5_K 176,
    q6_K 210; QK8_0/QK4_NL=32 gives q8_0 34, iq4_nl 18. Then print per-type bytes AND their share of the file - the
    format the filename advertises can be third by volume. The type worth optimising is the one in the tensor the
    per-token loop actually touches (here `blk.N.ffn_gate_up_exps.weight` is IQ1_S, the lowest-bit format in the
    file, not the IQ2 in its name), and its kernel rate is the number to compare across types.
    `scripts/gguf_type_distribution.py` performs this walk.

58. At long context the binding term is the NUMBER OF KEYS ATTENDED, not the bytes stored, and a bandwidth-only
    estimate overstates the ceiling by an order of magnitude. Measure the score loop directly instead of reasoning
    about it: one pass over 1,048,576 keys of 128 dims took 0.060 s = 57 ns/key = 2.24 GMAC/s single-threaded, so
    64 passes (8 full visits x 8 kv heads) x2 for QK and PV is 7.67 s/token = 0.13 tok/s from attention ALONE, ~0.8
    tok/s spread over 6 cores. The companion arithmetic that said "all-resident KV streams ~10.5 GiB/token against
    50 GB/s, so it caps at 4.3 tok/s" was answering the memory question and silently assuming the maths was free.
    Keep a standalone probe that times one pass over n keys (`tools/attn_wall.c` is 40 lines and settles it), and
    cost any scheme as keys_attended x dims x 2 x pairs / measured_MAC_rate BEFORE designing around it. The loop
    does vectorise (AVX-512 vcvtps2pd/vmulpd) but a `double` reduction cannot be reassociated under `-std=c11`, so
    it sits at ~2 cycles/element - and breaking that chain changes the summation order and voids the token-parity
    contract. The fix for long context is FEWER KEYS, never a faster dot.
59. KV cost is MULTIPLICATIVE across entry size x sequence x precision, and quantising precision is the weakest of
    the three because it shrinks bytes without shrinking the key count. Entry size is GQA/MLA (heads x head_dim);
    sequence is folding every m tokens into one entry, which divides the stored bytes AND the per-token read AND the
    arithmetic by m; precision is q8/q4/fp4, which only divides bytes. A design that quantises to q4 to fit 68.7 GB
    into 8.6 GB still reads 8.6 GB and still does every MAC, so it moves the memory wall and leaves the speed wall
    exactly where it was. Spend the effort in that order: sequence compression (measure m = 2/4/8/32 on retrieval),
    then selection (bounds keys per query without changing what is stored), then precision on whatever remains.
    `references/long-context-kv-budget.md` holds the geometry formula, the byte tables, the measured I/O ceilings
    and which trained architectures do and do not retrofit.
60. A `calloc` reservation is not residency, so a context sweep that generates three tokens proves nothing about
    memory. Windows commits on first touch, so `IN2_KV_POS=262144` reserving 16.9 GB ran fine while touching almost
    none of it (and a 68.7 GB f32 1M reservation would have looked equally healthy). Verify long-context memory by
    generating over real positions - a 1000-token prompt exercises ~1000 rows in every full visit - and read
    WorkingSetSize rather than trusting the allocation print. The same distinction decides whether a scheme is
    feasible: q4 at 1M is 8.6 GB committed and 8.6 GB STREAMED per token, which is two different verdicts.
61. Batching a per-token loop: judge it by TWO numbers, and let the chunk sweep decide whether reads were ever the
    limit. Making the MoE expert-major (route all tokens, counting-sort the (token, slot) pairs by expert, one
    nt-sized matvec per expert) cut kernel calls 25x (43477 -> 1714) and raised per-type throughput 2.6-3.7x
    (IQ2_XXS 8.57 -> 22.21 GOPS), yet prefill only went 47.5 -> 37.4 s. The tell is the PAIR: kernel CPU-time fell
    74 -> 33.5 s while wall fell 47.5 -> 37.4 s, so average busy cores dropped 1.56 -> 0.9 - the restructure spread
    WORSE than the row-split it replaced, and that was the next lever, not more batching. Always report CPU-time and
    wall together for a parallel restructure: a large CPU win with a small wall win is a scheduling regression
    wearing a speedup.
    Amortisation depends on bucket size, and bucket size is n_tok * topk / n_experts - with 128 experts and 8-of-128
    routing, a chunk of 32 tokens already selects nearly every expert, so every slab is read once per chunk anyway
    and a small chunk merely halves the reads. The discriminating experiment is to sweep the chunk (32 -> 512
    measured 38.4 -> 37.4 s); if that sweep is flat, slab reads were never the bottleneck and batching cannot fix
    it - say so and stop instead of tuning further. Preserve the accumulation order across the restructure: stage
    per-(token, slot) expert outputs and keep the per-token weighted sum a serial k-order loop, which is what holds
    token parity while the expert matvecs move.
62. Split CPU and GPU by TENSOR ROLE, not by layer, and measure the model's tiers out of the GGUF before designing
    the split. Every engine that serves a model larger than VRAM on one box (Strata, project-maya, Avalon) puts the
    small always-read tier - attention projections and mixers, routers, shared experts, output head, part of KV -
    permanently in VRAM with an adapting expert cache behind it, and has the CPU compute the expert misses IN PLACE
    while the GPU works on the cached ones. The concurrency primitive is a doorbell: the GPU writes the chosen expert
    ids into pinned host memory and the CPU spins on that instead of waiting on the driver, then splits hits (GPU) /
    copies (copy engine, concurrent) / CPU work. The stream-versus-compute share is a per-format constant, not a
    knob - those engines copy ~55% of i-quant misses to the GPU and only ~20% of Q2_0's, because the CPU needs the
    RAM bandwidth itself. Do the tier arithmetic first (`scripts/tandem_budget.py`): on this file experts are 91.3%
    of 12,444 MiB while the entire non-expert tier is 1,084 MiB, so 5,920 MiB of VRAM holds all of it plus 43% of
    the expert population - a split that is arithmetic rather than a compromise. Then the fetch-vs-compute rule is
    also arithmetic: an 0.83 MB slab copies over PCIe 4.0 x8 in ~70-85 us against ~119 us to compute it on the CPU
    at the engine's measured 7 GB/s, so stream misses while the link is idle and compute only when the CPU is already
    starved. Mechanisms, measured numbers from all three engines, and the state of this repo's GPU tier are in
    `references/tandem-cpu-gpu.md`: it builds, the IQ2_XXS device kernel now computes once its two tables are
    uploaded (max |ref-gpu| 2.86e-06 against a 35.9 magnitude), and a resident IQ2_XXS slab streams at
    219 G weights/s = 56 GB/s, 11.5x one CPU thread.

63. Convert weights/s into BYTES/s with the format's own bytes per weight before comparing anything against a
    stream or DRAM ceiling, or the roofline answers a different question. A kernel at 19.08 G weights/s read as
    int8 (1 B/w) is 19 GB/s against a 42-55 GB/s stream and looks pinned at the wall; the same number at
    IQ2_XXS's 0.258 B/w (66 B per 256 weights) is 4.9 GB/s, i.e. 22% of it and therefore dequant-bound, with 4x of
    headroom on the decode side of the block. This inverted a carefully measured external brief - its synthetic
    GEMV matched a pure sequential read of the same bytes, from which it concluded no codegen could ever help -
    which is true for int8 and false here. Put bytes/weight next to every rate, and derive it from the block size
    rather than the type's name.
64. Measure whether a batch amortises BEFORE designing any multi-token or speculative scheme: rho(B) = T(B
    positions)/T(1 position). Force full-prefix recompute (a no-KV mode) so step k is one pass over n =
    prompt+k positions, fit t(n) = a + b*n, divide by the single-token step. Measured here a = 0.041 s and
    b = 0.240 s per position against a 0.281 s step, so rho(9) = 7.83: the batch amortises almost nothing, and a
    9-position proposal pass yielding 1.67 tokens would be ~4.5x SLOWER than plain greedy. A dense-engine figure
    such as rho(9) = 1.27 does not transfer - the failure mode is a verify loop that calls the single-token GEMV B
    times, which makes rho(B) = B. One measurement retires a whole class of schemes.
65. An engine that must run on a box with no card cannot link the CUDA library: resolve the device entry points
    with LoadLibrary/GetProcAddress behind one lazy init and fall back to the CPU kernel when they are NULL. Two
    obligations follow. Every refusal has to be logged once, because a silent fallback hides a broken device path
    for an entire session (the only symptom was a step time that never improved). Count ACCEPTED against REFUSED
    calls per type on the real model, because a device path can load the library, engage, log its refusals and still
    accept ZERO of the types the model is made of - five refusals and no accepted call, i.e. an idle GPU behind a
    path that looks wired up - so "the DLL loaded" is never evidence the device contributes work. And each format's device kernel
    needs ITS OWN tables uploaded - IQ4_XS reads a 16-entry `c_iq4nl`, IQ2_XXS a 256-entry grid plus a 128-entry
    sign table - and a kernel missing its table returns rc=0 with a zeroed buffer. Some of those tables are
    declared `__device__` and never populated by the uploader a caller actually uses, and nothing notices because
    a sibling kernel reads its signs out of the block bytes instead of the table.
66. Re-derive a research brief's load-bearing numbers against your own format before filing them. Two briefs in
    one batch were wrong about this engine in ways that would have misdirected work: one assumed 1 B/w (rule 63),
    the other's "1,836 MB of float32 per token" multiplied tensor sizes as if all of them were re-read every
    token, when the engine's own counters read 16 MB copied per token with 1,793 of 2,028 lookups served by
    borrow. Tensor size is a residency fact; only a counter tells you traffic. File the correction in place and
    label it, rather than editing the wrong number away.

67. TWO functions with the SAME NAME in one file is normal (a `fullseq` copy and the live one), so "instrument the
    matvec" is ambiguous and guessing cost several rounds here: the hook went into `in2_matvec_quant_mt` while the
    projections were handled by `in2_matvec_nt` 1000 lines above, and every trace then reported only the path that
    WAS instrumented (experts), which reads exactly like "the dense tensors never arrive". Confirm the definition
    before editing (`grep -n "^int name("`, not `grep name`), and make every hook prove it fires with a one-shot
    print per type - a hook that never prints and a hook whose condition is never met are indistinguishable.
68. When the thing under test carries no identity, trace its SHAPE. A float matvec takes no tensor name, but
    2304->3072 is attn_q, 2304->1024 is attn_k/attn_v, 3072->2304 is attn_output, 4608->64 is the loop bank. One
    shape trace localised in a single run what three rounds of reading call sites could not, and it also proved a
    routing change worked: the shapes VANISH from the float path when the quantised one takes over, which is
    positive evidence a type table can never give (it only sees what already arrived there).
69. Never generalise a tensor's quant type from one layer. `attn_q` is Q6_K on layer 0, Q5_K on layer 3, Q4_K on
    layer 18 and IQ3_XXS on layer 20 of the SAME model, with byte sizes stepping 5.81 -> 4.87 -> 3.98 -> 2.71 MB for
    an identical 2304x3072 shape, so "add a Q6_K kernel" was one kernel short of four. Enumerate dtype per layer
    from the header before planning any per-format work.
70. Gate a resident/offloaded path on types whose kernels have been CHECKED, and make the gate an allow-list rather
    than a fall-through. Letting one unverified format through produced no crash and no log line - the last greedy
    token simply moved (220 -> 167815) because the generic dispatcher answered success with a zeroed buffer. A
    refusal must return non-zero so the caller silently falls back to the CPU kernel, and the tokens must be
    compared before and after every such change.
71. A synchronous per-call device path cannot beat a CPU that is already thread-split, and no micro-optimisation
    inside the call fixes it. Measured: ~35 us of memcpy+launch+sync per tensor against 28 us for one tensor on 8
    CPU threads, so k/v/rel lost, the 7 MB projection tied, and 40 % of the token's bytes resident on the card
    produced exactly zero (3.13 vs 3.15 tok/s over three interleaved rounds). Page-locked staging buffers changed
    nothing, which is the experiment that proves the cost is the round trip and not the memcpy. The fix changes the
    GRANULARITY - submit a layer or a token and synchronise once (the doorbell shape) - and until then an
    offload tier can be correct, verified, holding 40 % of the bytes, and worth nothing.
72. Quant block scales are not one type. `block_q8_0` stores BOTH scales as fp16 BITS on the device side, unlike
    `block_q8_K` whose `d` is a float; using the raw uint16 as a float multiplied every block by ~7.8e5 and produced
    3.6e+06 where the reference is 7.63 - finite, plausible, and wrong. That is the harder sibling of the zero-buffer
    trap: check the scale's TYPE against the struct, and gate on a numeric error against an exact dequantised
    reference, not on non-zero output alone.

73. A fixed-size slab cache sized from an arithmetic claim in its own comment is a silent capacity cliff; compute the
    count instead. One here read "48 layers x 5 tensors plus the head, so 96 is enough" - 48 x 5 is 240 - so layers
    ~19-47 fell back to the CPU with `return -2` and no message at all, and a per-TYPE one-shot trace hid it because
    the first success consumed the single print. A cache that fills must say so once, and the slot count should be
    derived from the tensor count the loader reports, not from prose.
74. Verify the BUILD ARTEFACT is newer than the source before believing any measurement, and never filter a compiler's
    output through a pattern that only matches one dialect of failure. A device library stayed at its old timestamp
    through two rebuild attempts because the output was piped to `grep "error:"` and the real complaint did not match,
    so two committed conclusions (a page-locked-staging null result and a batching argument) described the previous
    binary. Two cheap checks catch it every time: compare mtimes, or grep the artefact for a string the change added.
75. Sanity-check a CPU-time figure against the rate it claims before using it as an argument: a per-call comparison
    said 28 us for one tensor where the same arithmetic gave 213 us, because the per-thread rate had already been
    divided by 8 and was divided again. An 8x error like that inverted the conclusion - it made a genuinely 5x-faster
    device path look like a tie, and produced a plausible story ("sync overhead") that was committed before the
    division was checked. Any number that decides a design should be recomputed a second way first.

76. A standalone probe whose numbers are IDENTICAL across thread counts measured ONE thread, not a scaling curve.
    A row-kernel sweep reported 18.3 G weights/s at 1, 2, 4, 6, 8 and 12 threads across 512 KB, 8 MB and 2 GB with
    0-16 % spread - which reads as a beautiful memory result and is not: the kernel library carries no `#pragma omp`
    at all (check with `grep -c "pragma omp" <kernel>.c`) and every thread lives in the engine's row-split helper, so
    the probe was serial by construction. Establish who OWNS the parallelism before interpreting a sweep. What such a
    sweep still proves is worth having: the per-thread rate was 18.31 G weights/s = 4.72 GB/s, identical from L2
    through DRAM, i.e. 1.07x the upstream per-core reference and indifferent to working-set size - which retires both
    "streaming defeats the prefetcher" and any remaining kernel-headroom theory in one run.
77. Attribute the serial fraction from the scaling curve, then per phase - and expect it to be somewhere you are not
    optimising. 1/2/3/4/6/8/12 threads gave 2.00/2.88/3.24/3.48/3.61/3.68/3.71 tok/s, so 8 threads buys 1.84x and
    Amdahl puts the serial fraction at 48 % with a hard ceiling of 2.09x - no amount of parallel work can pass that,
    so it bounds the whole campaign. Summing the per-layer timers at 1 and 8 threads then named the culprit: the MoE
    scaled 3.25x (2.47 -> 0.76 s) while every other phase together scaled 1.13x (1.63 -> 1.44 s) and became 65 % of
    the eight-thread step. The phase that had absorbed every optimisation for the campaign was the one part already
    parallel. Run the curve and split it by phase BEFORE writing more code, and stop believing the largest phase by
    name is the target.
78. Bound a candidate cause by arithmetic before testing it, and drop it when the bound is small. The obvious theory
    for a serial remainder was per-tensor OpenMP barriers; 270 regions per step x ~23 us of libgomp barrier = 6.2 ms
    against a 180 ms remainder, i.e. 3.5 %, so persisting the thread pool could not have been the fix and the theory
    died in one calculation instead of a session. The same test works as a positive prior: if a candidate could
    explain most of the gap, that is the strongest reason to probe it first. Either way the number comes before the
    experiment.

79. When a planned change looks too big to land and verify in one sitting, neither start it nor stop: find the
    cheapest measurement that could change its PRIORITY, and run that. Both times this was done in a long campaign it
    invalidated the change outright - a probe of the resident device path showed a 5x-faster path tied because of a
    capacity cliff (rule 73), and a thread-scaling curve showed the "kernel headroom" the next month was aimed at did
    not exist (rules 76-77). The probe is also what makes the plan honest: an unmeasured design written into the
    roadmap reads as a decision, while a measured one names its own ceiling (Amdahl, parity, or the serial fraction)
    and the next session inherits a target instead of a belief. Prefer the discriminating experiment over both a
    half-landed change and a status report.

80. The engine usually already has the phase table you are about to reconstruct - find it before attributing any
    cost, and never compare a SUBSET table against a SUPERSET total. An eight-phase per-layer breakdown sat behind
    one env flag, and a SECOND table covered the full-attention layers separately, so greps that filtered for the
    shape of one line hid both for most of a session while MAC arithmetic produced four false defects in a row. The
    tell that you are comparing incomparable things is that the phases sum to less than the total: here sliding
    phases (0.402 s) against `layers` = full + sliding (0.707 s) looked like "43 % unmeasured" and was simply the
    full layers' own table, excluded by the comparator. Dump every table, label what each one covers, and only then
    divide anything. A phase that does not move between 1 and 8 threads localises a defect in one run.
81. A per-token timer counts THAT token's positions, and the first token is the prefill. Dividing a per-token phase
    by ONE position of work invented two anomalies in one session - attention "180 ms" and sliding-q "3.77 G
    weights/s" - when the real figures were ~15 ms and 14.6 G weights/s, i.e. 80 % of the kernel rate and healthy.
    The same units error makes short benchmark runs lie in the other direction: a 6-token run whose first token is a
    3-token prefill spends ~47 % of its wall time in that prefill, so the "decode rate" quoted from it (3.7 tok/s)
    was a prefill-weighted average while steady-state decode was 5.6-6.2 tok/s. Derive decode rate from token 2
    Derive decode rate from token 2 onward or from the per-token layer timer, and state which one you are quoting.
        Take the work quantity from the engine's OWN print (a `prefix N` on the step line) instead of inferring prompt
        tokens from character count: dividing by an assumed count overstated a real 0.093 s/token as 0.45 s/token, a
        4.8x error that propagated into a "6.4 days to fill the context" projection when the honest figure was ~35 h.
        Any per-token cost, throughput or time-to-length number computed from an assumed workload is a guess wearing a
        measurement's clothes - grep the run's own output for the count before dividing.
82. A comment that states a UNIT is a claim, and the consuming arithmetic outranks it. An offset accessor returned a
    ROW offset while its struct comment said "element offset of each visit"; the cache code divided by `dim` a value
    already in rows, so every store and every read resolved to row 0 and the model emitted one token forever. Verify
    units from how the value is USED - `(off + slot) * dim` proves `off` is rows - never from the comment. When an
    indexed structure misbehaves, print the resolved index/slot/byte-offset for two DIFFERENT positions first: a
    collapsed index is visible in one line and indistinguishable from precision drift in the token stream.
83. Check the ACCESS ORDER before adding a cache; reuse is a property of the loop, not of locality. A one-entry memo
    keyed on (visit,pos) measured 327.8 s against 323.7 s - nothing - because the attention loop is head-outer /
    key-inner, so consecutive requests are different keys and the same row is rebuilt once per head, 24x. It was
    reverted rather than shipped, which is rule 41's corollary applied to a self-authored change. Before writing any
    memoise/reuse layer, write down the order the calls actually occur in; then pick the fix that fits that order
    (here: dequantise the whole visible window once per visit into scratch and run the head loop over the copy, which
    also preserves the accumulation order and therefore parity).
84. Quantising an existing cache is THREE landings, each verified alone: quantiser standalone against a round-trip
    error bound; the store split out of the accessor and landed BIT-IDENTICAL on the old format; then the format
    swap. The middle landing is not optional - these accessors were WRITE pointers (`memcpy(in2_kv_k(...), row)` at
    four sites), so a dequantise-on-read design would have written into a scratch and dropped the data, which would
    have presented as a quantisation-quality problem and sent the hunt to the wrong layer entirely. It is also what
    made the swap's one real bug (rule 82) a single-line suspect. Two adjunct checks in the same spirit: confirm the
    function you are about to optimise is actually CALLED (`grep` its call sites outside its own file - a
    fast-attention path that looked like the culprit was dead code), and if a quantised path turns out SLOWER, say so
    plainly: the feature can be a memory win and a throughput regression at the same time, and calling that a win is
    how a phantom optimisation enters the roadmap.

85. The bit-width floor of a quantised KV cache is set by the MODEL's tolerance of row error, not by the quantiser's
    distortion bound, and only an end-to-end oracle run locates it. A near-optimal quantiser can be correct by its own
    bound at a width the model cannot tolerate: measured on one engine, a stored row of norm 24.87 quantised at b=4
    carried 0.31-0.39 absolute error (1.6 %) and the greedy answer changed to a different city, while b=6 carried ~0.12
    (0.5 %) and produced the correct answer with 10 of 12 oracle tokens identical. So report the tier as the highest
    verified width with its measured memory saving (here 576.0 MB f32 -> 108.6 MB, 5.3x), and CLAIM anything lower.
    That is the same shape as rule 70: a width below the model's floor must clamp with a one-shot warning, never answer
    confidently and wrongly. And do not quote the ratio you got at an unverified width - a 7.9x saving at b=4 was
    withdrawn because 4 bits does not hold the oracle.
86. Instrument a storage-format swap with an f32 SHADOW: mirror every stored row and compare the decoded value against
    the mirror on each read. It splits three causes that look identical in the output - a slot/offset mismatch (large
    error, wrong row), a decode defect (error at the predicted bound), and a bug outside the path (no error at all) -
    and it is what proved a suspected memory-safety defect did not exist. Concretely measured on real rows: shadow
    error 0.307/0.275/0.392 was exactly the standalone module's predicted b=4 error scaled by the row norm, so the reads
    were correct and the loss was plain quantisation.
87. When a result appears to move between builds, diff what you CHANGED between those measurements before diagnosing
    nondeterminism, and never call it a memory-safety defect on layout evidence alone. The trigger here was the set of
    bit-widths that produced correct output differing across builds, which reads exactly like heap-layout dependence - it
    was the codebook being edited twice in the same window. The tell that would have short-circuited it: the same
    binary is reproducible run to run (three identical runs), so a difference ACROSS builds is a difference in the
    source. Rebuild-and-rerun with the source held fixed before blaming the allocator, and when the diagnosis turns out
    wrong, retract it in the same place it was committed.

88. Before declaring a hardware wall, grep which SIBLING models in the same tree call the shared kernel - the odd one
    out is the gap. A batched quantised matmul supporting this model's exact format may already exist and be used by
    every other model: `quantized_matmul_batched` handles IQ2_XXS/IQ3_XXS/IQ4_XS/Q5_K/Q6_K and is called from four
    sibling model files while the fifth called a per-token matvec at nine sites. The tell is a doc comment naming the
    cost being paid ("weight data read ONCE ... shared across all N tokens") that describes exactly what the odd file
    does not do. Two adjunct checks: confirm the kernel you found is even capable for this format (`wubu_gemm.c` was
    f32-only and could never serve a 2-bit model, so it was the wrong lead), and do not assert an implementation
    property you have not grepped - "the engine is scalar C" was false here, with AVX2 intrinsics in ten files
    including the forward pass (rule 56). Finding the batched kernel is not finding the win, so price it before
    wiring: a batched quantised matmul over a 1.31 MB IQ2_XXS slab measured 1.57x at 32 tokens, 1.56x at 128 and
    1.21x at 512 - flat in batch size, BIT-IDENTICAL to the per-token calls, because the slab is already
    cache-resident and the engine's whole-model ~13 GMAC/s already sits at that kernel family's measured 11.9
    GMAC/s ceiling. Take the 1.5x if the wiring is free, and stop describing it as the fix: the order-of-magnitude
    lever is the device (this card measured 15.9 TFLOP/s attention and 23.7 TFLOP/s GEMM at the model's own
    shapes), not the batching.

89. A batched entry that GATHERS from a cache must FILL it, and the isolation number never predicts the wired result.
    Replacing per-item calls with one batched call deletes the calls that populated the cache the batch reads from, so
    every call misses and pays the full gather path - the cache cannot warm itself when the filling code is the code
    being bypassed. Measured in sequence: 2.39x in a standalone price harness, 0.87x once wired (host gather of 8 slabs
    per layer = 250 MB/token over PCIe), 0.87x again with a device-to-device entry that never hit, then 0.97x only
    after populate-on-miss. Give the batched entry miss-fill, keep the per-item path as the fallback, and price every
    stage on the real path; the isolation figure ranks candidates and is otherwise worth nothing (rules 61, 64).

90. Before extrapolating a per-token cost to a long context, measure it at TWO prefix lengths and check it is flat.
    Flat (0.117 then 0.110 s/token at 60 and 120 tokens) says the weight path dominates and attention is not yet the
    term; growing (0.479 then 0.827, excess fitting 0.006 x N s/token with no free parameters) means an O(N^2) term is
    present and every small-N projection is void - the same build projected 262k prefill at 35 h from a 49-token point
    when the fit says ~1e5 h. A KV accessor that DECODES on every read produces exactly that quadratic, since attention
    touches every key once per query; decode-on-read is right for decode (one query, N keys) and fatal for prefill, and
    the fix is chunked prefill with an f32 mirror, not a faster decoder. Require the harness to prove it consumed the
    prompt at all - its own `prefix N` matching the file, and the text-mode flag the file path needs, since a silently
    ignored prompt file yields a 2-token "prefill" that measures nothing (rule 81).

91. An EQUALITY that passes against an empty or zero reference is not a pass - require a non-zero reference magnitude
    and a non-empty output before believing any comparison. This bit FOUR times in one campaign: a gate compared two
    kernels that both emitted zeros (the IQ2 grid and k-sign tables live in `__constant__` memory and are empty until
    uploaded, so `max|diff| = 0` against `max|ref| = 0` read as "bit-identical" until the harness printed the reference
    norm); and a build that failed left the binary absent, both runs returned EMPTY output lines, and a shell
    `[ "$A" = "$B" ]` compared `""` to `""` and reported "oracle exact". Print the length and the reference norm on
    every gate, and make the gate REFUSE a verdict when either is zero. This is the zero-buffer dispatcher trap one
    layer out: there the kernel lied about success, here the harness does, and the harness is the easier one to trust.

92. A column-blocked kernel trades parallelism for reuse, so it wins at large M and LOSES at M = 1 - gate it on the
    batch in the same commit. An 8-columns-per-warp tile measured 1.73x at M = 8 and 1.76x at M = 64, bit-identical to
    the shipping one-column kernel, then cost +37 % end to end when wired globally (7031 ms against 5138 ms for 24
    decode tokens): `groups = ceil(n_cols/8)` gives the grid eight times fewer warps for the same work, and a
    single-row call leaves each warp almost nothing to amortise. Land it behind an explicit `n_tok >= 8` condition so
    the default path cannot move, and re-run the end-to-end A/B before claiming the win - kernel parity, kernel speed
    and engine throughput are three separate gates (rules 88, 89). Before blaming weight movement for the residual,
    print the resident tier's own counters first: a 97.7 % hit rate (110 misses = the weight set filled once) retired
    the residency theory outright and left the call SHAPE - one synchronise per projection (rule 71) - as the suspect.

93. `objdump -p` TRUNCATES long export names, so "the symbol is missing" is a claim about your grep, not the binary.
    A newly added DLL export looked absent through `objdump -p | grep -c wubu_cuda_resident_matvec_nt` while
    `objdump -p | grep -oE "wubu_cuda_resident_matvec[a-z_]*"` listed it. Grepping the full name of a long symbol and
    seeing nothing is the failure mode; dump the export table and read it, or match on a prefix. Concluding otherwise
    cost a reverted change and a wrong root-cause note (a linkage theory for a symbol that had been exported all along).
    Same discipline as rule 74: the filter decides what you can see, so let the artefact answer.

94. A device entry that may FILL a cache needs the caller's mapped weight pointer, never the tensor descriptor, and
    must refuse when it cannot prove its input is the weights. A batched residency entry takes `(h_w, wbytes)` because
    a miss does a host-to-device copy; handing it `t->info` copies metadata into VRAM, computes garbage, and still
    RETURNS 0 - so the "fall back on non-zero" contract never fires and the parity gate breaks with no signal. Resolve
    the pointer the single-row path already uses (`map_ptr` on a shadow tensor at the same file offset), read into a
    buffer when unmapped, and skip the branch entirely rather than proceed on an unprovable source. An entry point
    cannot both be the thing that validates its input and the thing that reports success unconditionally.

95. Measure a gated fix in the configuration that USES its path, normalise each phase per token at two prefix lengths
    (flat = linear and healthy, growing = the superlinear term), read degrading thread scaling as contention rather than
    granularity, and check hybrid models for experts on a SUBSET of blocks (`block_count` is not the expert-layer count)
    before any per-layer arithmetic. Rules 95-98 in depth, with the measured tables behind every clause, are in
    `references/prefill-cost-attribution.md`: why a per-visit KV mirror is 4.8x in compressed-KV mode and 1.2 % flat in
    f32, why the MoE was never the target at long context, and the 288 MB-vs-4 MB allocation trap.

## Stage-differential verification (the method that actually finds defects)

Comparing only final logits tells you *that* the graph is wrong, never *where*. Dump each stage under an env
gate, reimplement that stage independently, and bisect. One comparison then splits the remaining suspect list
in half instead of adding another theory.

1. Verify the last stage first when the output is garbage. The final norm + LM head + softcap is one matvec:
dump the final hidden state, dequantise the matching weight rows with a hand-written decoder, dot, and undo
the softcap (`30*atanh(y/30)`). A match exonerates the head, the dequantiser, the row indexing and the norm in
one shot and narrows everything to the transformer stack.
2. Then walk upward one stage at a time: embedding, each layer's mix/norm/q-k-v/attention/gate/residual,
router, experts. Add `IN2_DUMP_LAYERS=<dir>` style per-layer hidden-state dumps so any stage can be bisected
later without a rebuild. Dump the post-embedding stream as well — it is the cheapest checkpoint there is, and an
exact match there retires the tokenizer, the embedding row lookup, the dequantiser and the embedding norm in one
run. Compare against the oracle's own per-node dump instead of hand-building a second oracle:
`llama-eval-callback` prints every node as `name = (f32) OP(args) = {ne0,ne1,...}`, values nested
outermost-highest-dim and elided to the first and last three per row, so pick checkpoints with stable names
(`embd`, `Qcur-N`, `attn_out-N`, `l_out-N`) and remember six values per row is all the text gives you.
3. Match at float32 precision (`<= ~2e-06`), not approximately. A "close" stage hides an ordering bug.
4. Confirm each verified stage can actually *fail*: check that the term does something. A clip whose threshold
never engages, a sink that removes no mass, a gate at 0.5 everywhere, a conv filter of zeros — all "match" and
prove nothing. Report the magnitude (`rms`, active fraction, weight span) next to the diff.
5. **Generate real text before adding a KV cache or any speed work.** Full-recompute greedy generation is
slow but cannot hide a cache bug, so it is the right first output; afterwards any cached-vs-uncached
divergence is attributable by construction. Generating tokens found two defects in one step that every
structural check had passed (a gate written into the residual stream it later added to, and an unmasked padded
vocab selecting an empty token) — neither was visible in logit statistics. Build the detok CLI first (the GGUF
carries its own vocab; U+2581 and `Ġ` both mean a space) and read the whole top-k as text: an expected token
**absent** from the top-k means a structural defect, not drift, and looping/threading/caching work started before
the engine can answer one prompt is wasted. Recipe and decode traps in `references/reading-engine-output.md`.

### Instrument discipline: the check fails more often than the engine

In one port, five verification instruments produced confident wrong answers against four real defects. Assume
the instrument first, and clear these before believing any dramatic finding:

- **Design checks as discriminators, not cross-checks.** Compute the expected value under BOTH candidate
  hypotheses (e.g. `w[c*k + tap]` vs `w[tap*channels + c]`) from one dumped input. The correct one matches to
  ~1e-07 and the wrong one is off by whole units. A check where C and Python share the same index expression
  is circular and verifies nothing.
- **Confirm the dump fires after the value is computed.** A dump inserted one line early reports `calloc`
  zeros and looks like a catastrophic "this branch contributes nothing" defect. If a dumped buffer is exactly
  zero, suspect the dump's position before the code.
- **Never read results from a run whose build failed.** Delete the binary before the build (`rm -f x.exe`) and
  assert it exists afterwards; a stale executable makes "output unchanged" look like evidence that a change
  was neutral. On Windows a rebuild launched while that executable is still running cannot replace the image,
  so the build message is not proof either: confirm the marker you added is actually in the file
  (`strings x.exe | grep <new-marker>`) before measuring.
- **Check the comparison formula before the finding.** `res == conv(ao)` differing by 8 units was the wrong
  formula, not a residual bug; the correct comparison was `h_in + conv(ao)`.
- **Extract canonical decoders and tables from the format authority**, never from memory. `dequantize_row_*`
  and the lookup tables (`kvalues_iq4nl`, `iq1s_grid`) are in `ggml-quants.c` / `ggml-common.h`; copy the loop
  structure exactly, including the per-sub-block pointer advance.
- **Calibrate a new feature with its identity setting.** A decode-time feature with a strength parameter
  (guidance weight, contrast coefficient, clip threshold) is only trustworthy once its neutral value
  reproduces the baseline bit-exactly — same token id, same logit. If `w = 0` does not return the unguided
  result exactly, the plumbing (buffer copy, position index, which state feeds what) is wrong, and every
  sweep afterwards is measuring that bug.
- **Scope every dump to a target, and verify one of each variant.** A dump written to a fixed path inside a
  per-layer loop silently keeps only the LAST layer to run, so "the layer is verified" can quietly mean "the
  one layer whose properties are atypical" — e.g. the only block of layers that lacks an optional tensor. Give
  dumps a layer-select argument. Where a class of layers differs by an optional tensor, verify at least one of
  each kind, and pick a layer whose quant types you already trust so the check tests one thing.
- **Test position-dependent terms past their operating point.** A log-position scale, a sliding window, a
  rotary base or a clip that equals the identity at the start of a sequence passes every check anyone runs at
  position 0 and can still be wrong. Either evaluate it where it is not the identity, or record it explicitly
  as unexercised rather than as verified.
- **Solve for the packing instead of inferring it.** When a decoder disagrees, stop reading source and take a
  test vector: dump the engine's own decode of one block beside that block's raw bytes, then solve. A value
  that is constant across a sub-block (the per-sub-block scale) collapses the candidate sets to a unique
  answer. Recipe in `references/quant-decoder-reference.md`.
- **Match the timer to the region, and look for the parallel path with no tick.** Three contradictory phase
  tables described one span of one build: `clock()` on Windows resolves at ~15.6 ms, so every per-visit phase
  shorter than that reported exactly `0.000 s` while its 40-visit total was real; and a second code path (the
  architecture's full-attention layers) carried no ticks at all, so its time sat in the total but never in the
  breakdown. Before theorising about a missing third of the time, grep for the untimed sibling path, then move
  to `QueryPerformanceCounter` and re-read: a region that still reports zero at high resolution really is
  negligible, and a table whose parts then still miss the whole has a path you have not found.
- **The allocator is rarely the bottleneck; check what the zeroing costs.** An arena replacing 23 per-layer
  allocations measured exactly no change, because `calloc` gets lazily-zeroed pages from the OS for large blocks
  while the arena's eager `memset` touched them itself — the bookkeeping it removed was never the cost, and the
  zeroing it added was the same work done worse. Confirm alloc/free actually appears in a profile before
  rebuilding around it.
- **A benchmark cannot tell you the engine is right.** A warm median-of-N harness with 0% spread reported
  steadily improving numbers for a build whose generated text was nonsense. Gate every perf run on a text smoke
  check (one templated prompt, top-k through the detokeniser) so speed is never measured on a graph that answers
  nothing.
- **A test that fails by a small, stable margin is a tolerance bug, not a code bug.** A quantiser round-trip check
  failed twice at a steady 5 % over its bound while the quantiser was correct both times: the first bound was `d/2`
  and ignored that the scale is stored as fp16, the second added that term and still missed the float-reciprocal's
  contribution. The tell is STABILITY - a real numeric defect scatters, a wrong bound is exceeded by a consistent
  factor - so fix the bound rather than the code, or assert the format's practical envelope and print the measured
  worst so a regression shows up as a number instead of a pass.

### Reading the reference beats experimenting on placement questions

When the question is *where* a step belongs in the order rather than *what* it computes, read the upstream
`forward()` and follow it line by line. One real defect (a block state banked after the layer instead of
between its two mixes) was found purely by reading, and no amount of output-diffing would have named it. Write
the ordering out as the reference's statements and diff that against your code's statement order.

## Silent no-op traps

- **A benchmark harness must assert its output is non-zero.** A device entry built as a type switch returns `rc=0`
  with an all-zero buffer for any type the generic kernel does not cover, so the probe times a no-op and reports a
  plausible number; print a value from the middle of the result and require it to be non-zero before timing
  anything. Same class as the dispatcher trap above, one layer out: the harness is the instrument.
- Optional tensors that resolve to NULL turn a stage into the identity without any error: the mix becomes
  `memcpy(h, h)`, the gate is skipped, the run still returns 0 and still prints plausible logits. Count
  `optional absent` in the loader and print the resolved pointer per feature at load time.
- A partial graph must refuse rather than answer. Returning the output of a shallower model is
  indistinguishable from a correct one at a glance; give the incomplete case its own error code and require an
  explicit override to run it.
- Tensor names carry a suffix: `blk.N.attn_res_query.weight`, `.bias`, `.scale`. Probing for the bare stem
  finds nothing, which reads exactly like "this tensor does not exist" and sends you hunting a silently
  skipped code path. Grep the actual tensor list for the stem before concluding absence. The OVER-match is the
  quieter half: a substring probe for `ffn_gate_up_exps` hits `ffn_gate_up_exps.scale` (`dims=[128]`) before the
  `[2304,2304,128]` expert weight, so a FLOP counter silently used a 128-element vector and under-counted the MoE
  by 25x - turning a 61-hour projection into 18. Match exact names (or exclude `.scale`/`.bias`), and reconcile a
  shape-product total against a hand calculation of one layer before trusting it.

See `scripts/build_gen_fast.sh` for the exact gcc invocation that builds the runner (keep it in step with added
source files; `OUT=`/`EXTRA=` are the experiment hooks). See `scripts/flop_count.py` for the per-token MAC/FLOP count
from GGUF shapes plus the prefill-hours table that decides whether a context length is ingestible on the box (rule 54),
and `scripts/gguf_type_distribution.py` for the
enum-correct per-type byte/share walk of a GGUF (rule 45). See `scripts/tandem_budget.py` for the tier budget that
decides a CPU+GPU split before any GPU code is written (rule 62): expert bytes versus the non-expert tier that can be
resident permanently, against a stated VRAM size. See `scripts/iq_kernel_wall.c` for the standalone per-thread
kernel-throughput probe (rule 55): it runs cache-hot on purpose, so it reports the compute ceiling, and comparing that
with the streaming rate the engine actually gets is what distinguishes a slow kernel from a slow engine. See `references/standalone-probe-builds.md` for compiling a standalone probe against the quantised kernels on
MinGW - the exact include set, the full symbol list the linker asks for in order, the `gguf_reader.c`/`sys/mman.h`
avoidance and inlined block table, and the synthetic-slab fp16-scale trap that otherwise produces an `inf` reference
and a meaningless ratio. See `references/decode-step-profiling.md` for the order to attack a slow decode step (wall-clock discipline, phase
attribution, per-visit waste audit, thread-scaling tables, cache-hot vs streaming kernel benchmarks) and the
trap list that goes with it. See `references/gemma4-architecture-facts.md` for the settled Gemma 4 constants and
the teardown/ownership rules. See `references/gguf-probing.md` for the KV value-size table, a bounded parser recipe, and the engine-side metadata probe. See `references/quant-decoder-reference.md` for GGUF addressing, per-type decoder layouts (Q6_K / Q8_0 / IQ4_XS / IQ1_S / IQ2_XS / BF16 / Q2_0), the softcap and padded-vocab inversions, the test-vector method for an unfamiliar packing, and the order to verify a newly ported architecture. See `references/looped-transformer-ports.md` for ports of looped architectures: physical-vs-logical layer counts, the pass loop, and decode-time contrast of recurrent passes (LoopCD). See `references/reference-engine-oracles.md` for choosing and validating a reference engine, probing whether it
can load the file in hand at all (a looped layout is rejected for a missing `blk.N` tensor), the MinGW
static-link / target-name / flag-drift fixes that make a freshly built oracle answer `--version`, checking
whether a clone set is actually complete (sparse checkouts), and building a `FetchContent` project against a
local dependency when its own fetch is blocked or unwanted, the vendor mainline-repack escape for a file the
mainstream loader refuses, the HF API → `config.json` → `modeling_<arch>.py` chain that produces the spec, and
`llama-eval-callback` per-node dumps as the bisect oracle. See `references/tandem-cpu-gpu.md` for the CPU+GPU split
that Strata / project-maya / Avalon actually implement (doorbell, per-format stream share, Aged-LFU expert cache with
a promotion floor, static per-layer placement plan), the tier-budget procedure with this box's measured numbers, the
PCIe fetch-vs-compute arithmetic, and the Windows CUDA build recipe with the two silent exit-127 traps. For the
device-side expert GATHER itself — an id->slot map per layer, the guard row a non-resident expert must index (an
unbounded index here is a SIGSEGV, not a wrong number), LRU vs CLASSLRU, and why a uniform partial cache churns on a
small card — see `moe-expert-offload.md` in the `references/` directory of the `wubuwizard-windows-gpu` skill. Reusing a dense matvec
entry with a byte offset is not an expert path: it has no id mapping and no guard row. See
`references/kv-cache-quantisation.md` for quantising the KV cache itself (rules 82-84 in depth): the three verified
landings, why the store must leave the accessor, the dequantise-per-head cost that makes quantised KV a memory win and
a throughput REGRESSION at 1.93x, the loop-orders that fix it, the exact-fit table per context length, and the
data-oblivious TurboQuant tier (unit-norm + stored norm, global Hadamard rotation, 5.3x at 6 bits, and why 4 bits is
not shippable). See
`references/long-context-kv-budget.md` for taking an
engine from a 1k window to 128k-1M on one box: the bytes/token geometry formula, byte tables per precision, the
multiplicative entry/sequence/precision levers and their retrofit verdicts, the measured bandwidth and
NO_BUFFERING/mmap/PrefetchVirtualMemory ceilings, the measured attention wall (and why fewer keys beats a faster
dot), selection page-size and GQA-grouping rules, and the verification order.
