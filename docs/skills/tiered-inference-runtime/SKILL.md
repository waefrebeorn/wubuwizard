---
name: tiered-inference-runtime
description: "Use when implementing model weight or token streaming."
version: 1.0.0
author: Hermes Agent
license: MIT
metadata:
  hermes:
    tags: [inference, streaming, gguf, sse, offload, windows]
---

# Tiered inference runtime: weight streaming and token streaming

## When to Use

A local engine must serve a model larger than its fast memory, or an OpenAI-compatible API must emit tokens as they are generated. Covers SSD→RAM→GPU weight residency, tandem CPU/GPU execution, and SSE token delivery.

## Procedure

1. Separate the two meanings of streaming before touching code: **weight streaming** moves model bytes between storage tiers; **token streaming** moves generated text to a client. They share measurement discipline but not mechanisms.
2. Survey broadly before designing. Fan out across multiple engine families (vLLM, SGLang, TensorRT-LLM/Edge-LLM, mistral.rs, LMDeploy, llama.swift) and the offload literature (FlexGen/PowerInfer/Zero-Inference lineage) in addition to llama.cpp. For each source record: what is resident where, movement granularity (tensor/layer/expert/page), when it moves, and any published numbers. Do not let one codebase define the search space.
3. Lock a parity baseline first: exact prompt token IDs, first-token logits/top5, next several tokens. Keep an env-gated prompt dump / early exit so tokenization rechecks are seconds, not a full prefill.
4. Implement weight streaming on the real file handle: 64-bit seeks, correct per-tensor base offsets, and a bounded LRU over **raw quantized bytes**. Measure residency hits/misses and prefill/decode separately.
5. Implement token streaming with an explicit stream-start marker, incomplete-UTF-8 buffering, idle keepalive pings, and an in-process loopback self-test that exercises the real writer over sockets — not just a mocked handler.
6. Finish with parity + gates + process hygiene: rerun the baseline, run all targeted gates, confirm no inference processes were left behind, then report measured deltas rather than adjectives.

## Standing rules

- Cache quantized bytes, not dequantized F32, for the RAM tier. F32 multiplies the working set ~4× and thrashes even when the nominal cap looks generous; raw bytes hold the whole model and still avoid storage reads.
- Measure cache hit/miss counts before claiming a tier works. Zero hits with a large cap means the working set exceeds the cap, not that caching is ineffective in principle.
- Compare streaming output against the unstreamed reference on identical inputs before tuning. A fast wrong answer is a regression.
- Research prompts must name multiple engine families explicitly; a single-codebase sweep is incomplete for this task class.
- For SSE, send loader/banner output to stderr or gate it behind a marker; never let startup logs become `delta.content`.
- Keep the user-facing result technical and direct: measured numbers, file/functions changed, verification status.

## Pitfalls

- Open GGUF/tensor offsets with a 64-bit seek (`_fseeki64`/`fseeko`), not `fseek` — offsets past 2 GB truncate silently and surface as all-NaN logits many layers later.
- Compute a tensor's file position as `data_blob_offset + tensor.data_offset`, not from the blob base alone — embedding tables commonly have a nonzero tensor offset.
- Treat env gates as present/not-present, never as truthy strings — assigning `0` still sets the variable and triggers early exits.
- On Windows, set child-process env in the parent with `_putenv` and convert the executable to its 8.3 short path before `popen` — `cmd.exe` misparses a quoted executable followed by quoted arguments, and `VAR=value command` prefixes are shell syntax it does not accept.
- Wait on the child pipe with a timed handle wait and emit `: \n\n` on timeout — idle SSE connections are otherwise dropped by proxies.
- Buffer incomplete UTF-8 sequences across token chunks — a token boundary can split a multibyte codepoint and produce invalid JSON strings.
- Cap the RAM tier by raw model bytes, not by available RAM; add an explicit disable path so regressions can be A/B tested without recompiling.
- When a weight struct is aliased (tied embeddings/output, shared KV), zero every cache/LRU field after the struct copy. Otherwise the alias inherits another tensor's cache pointer and linked-list links, corrupting the LRU.
- Apply the same 64-bit, tensor-offset rules to the GPU uploader: deriving the file offset from `data_ptr - data_blob` and using 32-bit `fseek` breaks as soon as `data_blob` is NULL in stream mode.
- Do not report success from a sandbox-only SSE test — run one end-to-end stream through the real inference binary.

## References

- `references/tiered-weight-residency.md` — tier design, cache experiments, and measurement recipe.
- `references/windows-c11-streaming.md` — Windows file I/O, process spawning, and SSE transport recipes.
- Use `multi-model-inference-runtime` when the question is which engine family should run a model, not how its bytes move between tiers.
