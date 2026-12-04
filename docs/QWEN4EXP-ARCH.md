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
