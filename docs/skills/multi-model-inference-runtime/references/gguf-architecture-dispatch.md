# GGUF architecture dispatch

## Spec fields worth carrying

`arch_name`, `id`, `family` (transformer / hybrid-ssm / moe), `layout` (`blk.N` / `model.layers.N`), `runner` (gemma4 / generic-transformer / moe / hybrid-ssm / unknown), `n_layers`, `d_model`, `d_ff`, `n_heads`, `n_kv_heads`, `head_dim`, `rotary_dim`, `vocab_size`, `rope_base`, `sliding_window`, `metadata_complete`, `supported`.

## Metadata key prefixes

Read `general.architecture` first, then use it as the key prefix:

- `gemma4.block_count`, `gemma4.embedding_length`, `gemma4.rope.freq_base`
- `llama.block_count`, `llama.attention.head_count`, `llama.rope.dimension_count`
- `qwen3moe.attention.head_count_kv`, `deepseek2.feed_forward_length`

Try the detected prefix, then every known prefix, then unprefixed keys. `vocab_size` and tokenizer token counts are global, not architecture-prefixed. Mark metadata incomplete only when a core dimension is missing; sliding-window absence is normal.

## Looped and reused layers: `block_count` is logical, not stored

An architecture with looped (repeated) blocks declares the LOGICAL layer count, while the file
stores the core blocks once:

```
stored = block_count - (n_loops - 1) * (core_end - core_start)
logical < core_start        -> stored = logical
core_start <= logical < ... -> stored = core_start + ((logical - core_start) % core_len)
logical >= core_start + core_len*n_loops -> stored = core_end + (logical - ...)
```

Validate tensors over **stored** blocks and map logical -> physical in the forward. Validating
`block_count` blocks reports hundreds of "missing tensor" errors past the highest stored index,
which reads as a broken file rather than a wrong loop assumption. Keep the mapping in one
function and gate it with an explicit index table (front, each loop pass, back).

## Sizes that cannot be derived from `embedding_length`

- Head counts: q width is not `embedding_length` and not `2 * embedding_length`. A 2304-wide
  model shipped a 3072-wide q projection (24 heads x 128). Read `attention.head_count` /
  `head_count_kv` from metadata; when absent, derive from the actual `attn_q` / `attn_k` dims,
  never from `d_model`.
- Per-layer families are not uniform: attention-residual or conv projections can exist only on
  full-attention layers, and the first layer can lack a residual query. Probe each family's
  presence per block instead of assuming all blocks share one tensor set.

## Unknown quantization ids must be enumerated, not guessed

ggml type ids move over time; a probe should walk every tensor, count per type id, and fail
closed with an explicit "unknown type" code plus the first offending tensor name. That list is
the loading blocker, and it is usually concentrated: on one model every routed expert block was
an id this engine could not decode. Current ids worth knowing: 39 MXFP4, 40 NVFP4, 41 Q1_0,
42 **Q2_0** (not MXFP4), 43 F8_E4M3.

Confirm a block layout against the file rather than against your own encoder: for every tensor of
that type, the gap to the next tensor's `data_offset` must equal `raw_size(n_elements)` exactly.
One loop over the parsed header proves the block size, and dequantised values should additionally
land on the format's code lattice.

## Capability matrix

| Architecture / family | Runner | Action |
|---|---|---|
| gemma4, gemma4_text | gemma4 | dedicated engine |
| llama, qwen2/3, mistral, phi | generic-transformer | generic engine |
| qwen2moe, qwen3moe, deepseek2 | moe | refuse until MoE runner is wired |
| lfm2 or ssm tensors | hybrid-ssm | refuse until SSM runner is wired |
| unregistered | unknown | refuse; do not guess |

## Fixture recipe

A metadata-only GGUF with `general.architecture` plus prefixed core keys is enough to test dispatch. Generate one per registered family and one unknown name; assert the printed runner and capability, not just the architecture string.

A forward-execution fixture additionally needs F32 tensors for norms, embeddings, output projection, fused Q+gate projection, K/V/output projections, and dense `ffn_gate/up/down`. Keep shapes internally consistent: fused Q width `2 * q_heads * head_dim`, output input width equal to that, `post_attention_norm.weight` present, and rotary width no larger than `head_dim`. Treat teardown exit status as part of the gate; forward-only success is insufficient.
