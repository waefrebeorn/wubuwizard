---
name: multi-model-inference-runtime
description: "Use when dispatching GGUF models across engine families."
version: 1.0.0
author: Hermes Agent
license: MIT
metadata:
  hermes:
    tags: [inference, gguf, dispatch, registry, multi-model]
---

# Multi-model inference runtime

## When to Use

A local engine must accept many GGUF architectures without hard-coding one model family, or a runner must refuse unsupported models instead of mis-executing them with the wrong kernel family.

## Procedure

0. Before writing anything, check whether the architecture is already started: search the tree for the arch name and for existing step-gated tests. A write refused because the file already exists means a prior pass built the probe already - extend it, do not duplicate it. Two independent `*_probe` tools for one arch is wasted work and splits the census.

1. Probe before loading. Open the GGUF, read `general.architecture`, and produce a concrete spec: architecture id, kernel family, tensor layout, core dimensions, vocabulary, runner capability, and whether metadata was complete.
2. Read numeric metadata with the architecture prefix (`gemma4.block_count`, `llama.embedding_length`, `qwen3moe.attention.head_count`). Fall back across known prefixes and unprefixed keys only after the detected prefix fails; tensor names and shapes are a last resort, not the primary dispatch key.
3. Register each architecture in a table mapping metadata name → family, layout, and runner. Put the runner in the spec and print it in the probe tool so dispatch is auditable.
4. Fail closed. MoE, hybrid-SSM, and unknown architectures must not silently reach a dense generic runner. Presence of weights is not proof that a kernel family supports them.
5. Wire the generic transformer path completely: pre/post norms, attention, dense FFN, output projection. A pass-through FFN is a placeholder, not support for dense LLaMA/Qwen/Mistral/Phi models.
6. Verify in three layers: metadata-only fixtures for dispatch decisions, a small synthetic model for forward execution, and a real model for parity. A fixture that finishes a forward but crashes at teardown is diagnostic, not a gate.
7. On Windows, read the true process exit status with PowerShell; git-bash can mask STATUS_HEAP_CORRUPTION as `127`.
8. Report which families actually execute and which are refused. Do not claim "works with all models" when only dispatch and loader geometry are generic.

## Standing rules

- Do not build a runner around one model family's tensor names or fixed dimensions. Borrow the manifest/capability pattern: registry first, probe second, fallback third.
- Unknown architecture means refuse with a clear message, not guess. A wrong answer is worse than a clean refusal.
- The spec's runner capability is part of the public result; keep it in the probe output and in the runner's dispatch branch.
- Keep loader cleanup single-owner: the model free function owns the GGUF context, its tensor array, and its data blob. Failure paths call the same free function.
- Keep the user-facing result technical: measured parity, exact files/functions changed, and explicit unsupported families.
- Take the specification from the base model's own reference implementation (the Transformers `modeling_*` / `modular_*` module, the vendor's released code, or the paper), never from another C engine's port. Another engine may implement only a partial graph - a looped or multi-pass architecture can ship there as a single pass with the loop driver genuinely absent - so matching it means matching a partial implementation and baking its omissions into your loader. Use other engines for throughput comparison only, against whatever reference class the user names; use the GGUF producers plus the base model for format conventions.

## Pitfalls

- Do not read generic `block_count` or `embedding_length` first: GGUF writers prefix keys with `general.architecture`, and missing prefixed keys are the usual cause of a 'partial metadata' probe.
- Do not route an MoE model through a dense transformer path because both have `blk.N.*` tensor names — the FFN tensor naming differs (`ffn_*_exps` vs `ffn_gate/up/down`) and the kernels are not interchangeable.
- Do not treat an absent `post_attention_norm.weight` as optional in a dense transformer fixture; the generic forward dereferences it and crashes with a heap symptom rather than a clean error.
- A dense GQA loader that assumes fused Q+gate projections needs q weight width `2 * q_heads * head_dim` and an output projection whose input width matches; unfused shapes can overflow internal buffers even with finite logits.
- Do not derive head counts from `embedding_length`. q width is its own constant (a 2304-wide model shipped a 3072-wide q projection); read `attention.head_count` / `head_count_kv`, and when they are absent derive from the actual `attn_q` / `attn_k` dims.
- Do not validate a looped architecture against `block_count`. The declared count is logical; the file stores the core blocks once, so iterating that many blocks reports hundreds of missing tensors. Compute the stored count and map logical -> physical in one function (formula in the dispatch reference).
- Do not skip probing every tensor's type id. Unknown ids concentrate in one family (all routed experts on one model), and a probe that counts per id names the blocker in one pass instead of failing later inside the forward.
- Zero-copy F32 aliases into an mmap'd blob must be range-checked before freeing; equality with the blob base misses every real tensor pointer.
- Cap partial-RoPE width to `head_dim`; `rope.dimension_count` larger than the head writes past Q/K rows and corrupts the heap later.
- Validate the instrument before believing the mismatch. A disagreement between the engine and an independent recomputation is a statement about the pair, not about the engine; confirm the checker on something already known first. A forgotten per-half scale-pointer advance in a from-scratch dequantiser looks exactly like a wrong kernel and sends you rewriting correct code.
- Seek tensor offsets with a 64-bit call (`_fseeki64` / `fseeko`), never `fseek` with a `long`. Model files pass 2 GB immediately, `long` is 32-bit on Windows, and a truncated seek silently reads another tensor's bytes - which presents as absurd magnitudes from the dequantiser (weights at 1e6 instead of 1e-2), not as an I/O error.
- Block byte counts in `raw_size` must equal the dequantiser's block struct, and a short count is invisible at small n: the overrun lands in a padded buffer, the values stay correct, and the heap is corrupted for later. Cross-check every type against its struct and exercise at least one multi-megabyte slice, not a 256-element sample.
- Treat ggml dims as `dims[0]` fastest: a `(n_in, n_out)` linear is row-major `[out][in]`, and 2-D banks (per-head scales `(dim, n_heads)`, profile banks `(d_rel, extent)`) are stored transposed relative to the PyTorch parameter. Pin the convention with one four-row dot-product comparison before building on it.

## References

- `references/gguf-architecture-dispatch.md` — key prefixes, capability matrix, and fixture recipe.
- `references/gguf-tensor-layout-instruments.md` — axis convention, the independent-reimplementation recipe, block-size sanity checks, and magnitude smell tests.
