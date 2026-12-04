# Model support: Inkling-2-Mini and Qwen4-35B-A3B

Two models, one engine. This records what each one actually requires, read from its GGUF metadata rather than from an
announcement, and where this engine stands against both.

## Inkling-2-Mini (26.4B total / 3.4B active) -- supported

Full attention with a mix of full and local/sliding-window layers, MoE routing, standard GGUF blocks. This is the model the
engine was built against, and the state is measured: decode 11.66 tok/s (card) vs 9.92 (CPU), prefill 15.40 tok/s, parity
of the K-quant repack at 4.048e-07 / 1.991e-06 / 1.754e-07.

## Qwen4-35B-A3B -- architecture `qwen4exp`, not supported yet

Read from `ggml-org/Qwen4-35B-A3B-GGUF` Q4_K_M header (70 KV pairs, 882 tensors). The GGUF architecture string is
**`qwen4exp`**, which differs from the HF `model_type` (`qwen4_moe`) and from the HF architecture class
(`Qwen4MoeForConditionalGeneration`) -- dispatch has to key on the GGUF string, and a reader that keys on the HF name
will fall through to "unknown architecture".

The shape, verbatim:

```
qwen4exp.block_count                = 40
qwen4exp.embedding_length           = 2048
qwen4exp.context_length             = 1048576
qwen4exp.expert_count               = 256
qwen4exp.expert_used_count          = 8
qwen4exp.expert_feed_forward_length = 512
qwen4exp.expert_shared_feed_forward_length = 512
qwen4exp.attention.head_count       = 16
qwen4exp.attention.head_count_kv    = 2
qwen4exp.attention.key_length       = 256
qwen4exp.attention.value_length     = 256
qwen4exp.attention.recurrent_layers = list[40] = [True, True, True, False, ...]
qwen4exp.attention.compress_ratios  = list[40] = [0, 0, 0, 4, ...]
qwen4exp.attention.indexer.head_count  = 4
qwen4exp.attention.indexer.key_length  = 128
qwen4exp.attention.indexer.top_k       = 2048
qwen4exp.ssm.inner_size      = 4096
qwen4exp.ssm.state_size      = 128
qwen4exp.ssm.group_count     = 16
qwen4exp.ssm.time_step_rank  = 32
qwen4exp.ssm.conv_kernel     = 4
qwen4exp.ple.head_vocab_sizes = list[16] = [10000019, 10000079, ...]
qwen4exp.ple.conv_kernel      = 4
qwen4exp.ple.heads_per_ngram  = 8
qwen4exp.rope.dimension_sections = [11, 11, 10, 0]
```

What that means in engineering terms, ordered by how much work each item is:

1. **3:1 hybrid layers.** `recurrent_layers` is True for three layers then False for one, repeated over 40 layers -- 30
   SSM layers and 10 full-attention layers. The SSM parameters (`inner_size 4096`, `state_size 128`, `time_step_rank 32`,
   `conv_kernel 4`) are Mamba-2 shaped: a gated state-space layer with a short causal conv. **This is a new kernel family,
   not a config flag.** It is also the reason the model can claim 1M context cheaply: 30 of 40 layers hold a constant-size
   state instead of a growing KV cache.
2. **Sparse indexer + compressed KV on the 10 full-attention layers.** `indexer.top_k 2048` with `compress_ratios` 4 on
   exactly the non-recurrent layers: a DeepSeek-style lightning indexer selecting 2048 positions, over KV stored at 1/4
   resolution. Without this, 1M context is unaffordable; with it, the attention cost stops growing linearly.
3. **Per-layer embeddings (`ple.*`).** 16 heads, each with a ~10M-entry vocabulary (10000019, 10000079, ...), 128-dim per
   head, `heads_per_ngram 8`, `conv_kernel 4`. These tables are where most of the "35B total" lives against 3B active --
   they must be gathered, convolved and added per layer, and they are large enough to change the memory budget.
4. **Multimodal.** HF ships a vision tower (`Qwen4MoeForConditionalGeneration`, `image_token_id 248056`) and the GGUF repo
   ships `mmproj-Qwen4-35B-A3B-BF16.gguf`. Text-only is a defensible first target; the projector is a separate graph.
5. **MTP drafter.** The repo also ships `mtp-*.gguf` -- a multi-token-prediction head, which is the speculative-decoding
   path and a separate decision.

Also note the tokenizer: `tokenizer.ggml.tokens` alone overran a 700 KB header read, so the vocab is large and the reader
must stream it rather than assume it fits in a first chunk.

**Honest verdict:** supporting both is an engine generalisation, not a parser tweak. Inkling needs full attention and MoE
routing, both present. Qwen4 needs SSM layers (2), an indexer with compressed KV (2), and per-layer embedding tables (3)
-- three new subsystems, each with its own numerics to verify against an oracle. The cheapest useful first step is item 0:
**arch dispatch on `qwen4exp` plus a metadata-only load that prints the shape without running tensors**, which turns the
"can we even open it" question into a measured yes/no.

## Device notes: the iGPU measured, and what a tandem is worth

The Intel iGPU was measured on the same 128-token decode as the discrete card, same session:

```
dGPU 'NVIDIA GeForce RTX 5050 Laptop GPU'  128 tokens in 15.8s  = 8.13 tok/s
iGPU 'Intel(R) Graphics (RPL-S)'           128 tokens in 105.7s = 1.21 tok/s
```

**6.7x slower alone, and slower than the CPU's 9.92 tok/s** -- it cannot carry a lane by itself. But it does not need to:
it is fast enough to take part of the work in parallel. If it takes fraction f and the card takes the rest, both finish
together when `1.21(1-f) = 8.13f`, giving **f ~ 13% and about +15% overall** -- a real but modest gain, and only if the two
devices run concurrently rather than taking turns.

The Vulkan facts that decide how: **device groups are single-vendor only** (Khronos: "multiple physical devices
(single-vendor) represented as a single logical device"), so Intel + NVIDIA cannot share one `VkDevice`; a tandem needs two
independent devices and host memory as the meeting point. And llama.cpp's own multi-GPU guidance says `-sm tensor` is
**not implemented for MoE architectures** and that `layer`-split -- a contiguous slice of layers per GPU, with a small
activation handoff at each boundary -- is the default precisely because it "can tolerate slow interconnect speeds". Our
interconnect measured 10.8 GB/s, so layer-split is the only shape that can pay: weights stay resident per device and only
~9 KB of activations cross per layer boundary.

## CORRECTION (evidence: the 882 tensor shapes in the real file)

Qwen4's 30 recurrent layers are **Gated DeltaNet**, not Mamba-2. What the header's `ssm.*` keys suggested was wrong; what
the tensors show is decisive:

```
blk.0.attn_qkv_gate.weight  [2048, 12288]   fused q,k,v + gate (3 x 4096)
blk.0.ssm_beta_alpha.weight [2048, 64]      per-head beta and alpha  -> 32 heads
blk.0.ssm_a                 [32]             one decay per head
blk.0.ssm_conv1d.weight     [4, 8192]       conv over 2 x 4096
blk.0.ssm_norm.weight       [128]           norm over head_dim
blk.0.ssm_out.weight        [4096, 2048]
```

No `ssm_in` exists. `head_count 16` describes the ten attention layers; the recurrent layers run **32 heads x 128**.

Kernel status against the corrected picture:

| kernel | on Qwen4's path? |
| --- | --- |
| `wubu_indexer_scores` (4 heads x 128) | **yes** -- matches `indexer.q_proj [2048, 512]` |
| `wubu_topk` (top_k 2048) | **yes** |
| `wubu_mamba2_scan` | no -- correct Mamba-2, wrong algorithm |
| `wubu_mamba2_conv1d` | no -- same |
| `wubu_mamba2_check_geometry` | no -- encodes Mamba-2's `d_in_proj` |

Unaccounted subsystem: `hc_attn_*` / `hc_ffn_*` on every layer -- an 8192-wide block with a 260-dim injection.

## `hc_*` decoded: hyper-connections, count 4, low rank 256

The unexplained 8192-wide blocks are **hyper-connections** (parallel residual streams), and the GGUF states the two
constants directly:

```
qwen4exp.hyper_connection.count     4
qwen4exp.hyper_connection.low_rank  256
qwen4exp.attention.compress_ratios  [0,0,0,4, 0,0,0,4, ...]   every 4th layer pools 4:1 == the 10 attention layers
qwen4exp.attention.indexer.head_count 4 / key_length 128 / top_k 2048
```

`hc_dim = hc_mult * n_embd = 4 * 2048 = 8192`, which is why every `hc_*` tensor is 8192 wide, and llama.cpp's
`qwen4exp.cpp` builds `hc_attn_down [8192,256]` and `hc_attn_inject [8192,4]` as a **merged** tensor -- `256 + 4 = 260`,
which is exactly the `[8192, 260]` shape in the file. So the residual path is not
`h = h + f(h)` but four parallel streams with a low-rank bottleneck mixing them and a per-stream injection.

Consequence for our engine: the trunk is 4 streams x 2048, not 2048. A layer loop written for a single residual stream
would be structurally wrong at every layer of all 40 -- and it would run, because every shape still lines up until the
injection dimension.
