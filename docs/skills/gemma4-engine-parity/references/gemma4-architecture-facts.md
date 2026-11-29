# Gemma 4 architecture facts (llama.cpp master `src/models/gemma4.cpp`)

Load this when porting Gemma 4 specifically. The parity method itself lives in SKILL.md; these are the
architecture constants and layout decisions that are already settled, so a port does not rediscover them.

- Chat format for `gemma-4-12b-it`: `<|turn>system\n<|think|>\n<turn|>\n<|turn>user\n{prompt}<turn|>\n<|turn>model\n`. Gemma 2/3's `<start_of_turn>` does not exist in this vocab.
- SentencePiece uses U+2581 (`▁`) as the space marker and `<0xXX>` byte fallbacks; a GPT-2 `Ġ` byte map breaks every `▁ word` BPE merge. Correct tokenization must be checked against `llama-server /tokenize` on the rendered prompt.
- `tokenizer.ggml.suppress_tokens` for this model = `[258883 <audio|>, 258882 <image|>]`; apply -inf at sampling.
- V IS RMS-normalized with no learned weight (unlike Gemma 3). Q/K use learned q_norm/k_norm. Reusing the Gemma 3 rule breaks the LM head.
- Attention scale is exactly 1.0 (`f_attention_scale = 1.0f`); do NOT apply 1/sqrt(head_dim). Gemma 3 does apply it.
- `gemma4.attention.shared_kv_layers` must be read from GGUF; this model has 0 — every layer has its own K/V tensors. Never hardcode a shared-KV range, and KV-cache lookup must use the layer's own cache when sharing is off.
- Full-attention layers use per-dimension RoPE factors; this GGUF ships ONE global `rope_freqs.weight` [n_embd_head/2] and no `blk.N.rope_freqs.weight`. Load the global tensor and use it for every full layer; a NULL factor makes all rotary pairs rotate instead of only the active 25%. SWA layers use `rope_freq_base_swa`. RoPE is NEOX half-split (pairs j, j+D/2): theta = pos * pow(base^(-2/D), j) / factors[j], with factors 1.0 for the first D/8 pairs and 1e30 (identity) for the rest. Full rotary dim count = `gemma4.rope.dimension_count` = full head dim (512 on 12B), not 25% of it.
- GQA mapping is `kv_head = q_head / (n_head / n_head_kv)` (consecutive Q heads share a KV head), NOT `q_head % n_head_kv`. The 12B SWA layers have 16 Q / 8 KV heads; modulo mapping corrupts half the heads.
- CRITICAL: RoPE must rotate Q in a loop bounded by `q_stride` and K in a SEPARATE loop bounded by `k_stride`. Using the Q-head offset for K writes past each K row into the next token's K and re-rotates shared K heads — logits stay finite but the whole distribution is wrong (top5 completely different).
- GGUF stores ONE global `rope_freqs.weight` [n_embd_head/2], not `blk.N.rope_freqs.weight`. Fall back to the global tensor for all full-attention layers; otherwise factors are NULL and all rotary pairs rotate instead of only the first 25%.
- Full-attention score buffers must hold one score per cached position; SWA-sized buffers overflow past 1024 tokens.
- Norm weights in GGUF already include the `1 + w` fold; plain RMS multiply is right.
- FFN is `build_ffn(cur, ffn_up, ..., ffn_gate, ...)` with GELU: effective activation is `GELU(gate) * up`. Do not swap the two weight tensors. The GELU is `ggml_gelu`, the **erf** form `0.5x(1+erf(x/sqrt(2)))`, not the tanh approximation `0.5x(1+tanh(sqrt(2/pi)(x+0.044715x^3)))`. The two differ by ~1e-3 per element: close enough to keep greedy tokens and far enough that a CPU path and a device path built on different forms disagree on every FFN activation. Read the expression out of the reference code instead of assuming the common approximation — this engine's own CPU helper is *named* `g4_gelu_tanh` while implementing erf.
- `attn_post_norm` and `ffn_post_norm` are applied to the branch output BEFORE the residual add; `output_norm` is applied to the final residual before the tied LM head; logit softcapping is `tanh(x/cap)*cap`.
- Per-layer `out_scale` multiplies the residual after the FFN branch. When `gemma4.embedding_length_per_layer_input` is 0, there is no per-layer-embedding path to implement.

## Teardown and buffer-sizing rules

- When the model takes ownership of an mmap'd GGUF blob, transfer the mmap base and length into the model and unmap with `wubu_munmap`; call `free()` only on malloc'd blobs. Freeing an mmap pointer corrupts the CRT heap (0xC0000374) at teardown, not at load time.
- Give the GGUF context exactly one owner. A failure path must call `wubu_model_free()` directly, not `gguf_close()` followed by `wubu_model_free()` — the latter double-closes and frees blob-backed pointers with a NULL ownership context.
- F32 tensors read zero-copy from the blob need explicit F32 pointers for `proj_matmul`, but ownership is a range test (`base <= p < base+size`), not equality with the blob base: valid tensors sit at `base + data_offset`.
- Cap partial-RoPE width to the actual `head_dim`. Using `rope.dimension_count` directly overruns Q/K rows when metadata exceeds the head width; finite logits do not expose this until the heap fails.
