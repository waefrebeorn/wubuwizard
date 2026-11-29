# Adding a new model family to the engine (worked example: inkling2)

A GGUF with a new architecture is not a config change for this engine. `g4_*` is Gemma-4 shaped
throughout (RoPE, its norm/head layout, dense FFN); a different family needs its own loader and layer
math. Do the census first, read the model's own reference code second, write the layer forward third,
and never start from the tensor names you remember from the previous model.

## 1. Census the file before writing any C

`scripts/gguf_census.py <model.gguf>` prints every metadata key and a tensor-name census with
`blk.N.` collapsed, so the repeating per-layer set and the one-off globals are visible in one screen.
That census is what tells you how many *physical* layers the file has and which tensors are
gates/norms/convs nobody mentioned in the model card.

Cross-check three numbers before building anything:
- **physical layers** (max `blk.N` + 1) against `block_count` / `num_hidden_layers` — these disagree
  whenever the model loops, and the looped count is the executed count.
- **`rope.dimension_count`** — if it is 0 or absent there is no RoPE and the attention is built on
  something else (relative keys, ALiBi-style bias). Assuming RoPE here wastes a whole implementation.
- **expert_count / expert_used_count** — above 1 means MoE routing, i.e. per-token expert selection
  rather than one dense FFN matvec, which changes the kernel budget completely.

## 2. What inkling2 ships (from the GGUF, not the card prose)

From the released GGUF (`general.architecture = inkling2`):

```
block_count 48 = 6 pre + 12 core x 3 loop passes + 6 post   -> 24 PHYSICAL layers of tensors
expert_count 128, expert_used_count 8, expert_ff 1152, expert_weights_scale 8.0
hidden 2304, heads 24, kv heads 8, key/value length 128, vocab 201024 (gpt2 BPE, pre=inkling2)
loop: core_start 6, core_end 18, num_loops 3, gate_rank 64
tensors present only on the 12 core layers: loop_{attn,k,v,mlp}_{gain,forget,down}
attention: relative_length 16, relative_extent 1024, rel_clip 8.0, qk_clip 22.62,
           sliding_window 1024 with pattern [1,1,1,1,1,0] (every 6th layer global)
           rope.dimension_count = 0  ->  NO RoPE
shortconv l_cache 4, situ activation (betas 4.0 gate / 25.0 up), final_logit_softcapping 30
attn_res block_size 6, attn_res_query on all but one layer
734 tensors total
```

The per-layer tensor set (24 of each unless noted): `attn_q/k/v`, `attn_output`, `attn_gate`,
`attn_q_clip`, `attn_rel`, `attn_rel_bias`, `attn_rel_clip`, `attn_k_conv`, `attn_v_conv`,
`attn_post_conv`, `attn_sink_proj`, `attn_res_query`, `attn_norm`, `ffn_norm`, `ffn_gate_up_exps`,
`ffn_down_exps` (fused gate+up, and 20 of them carry a separate `.scale`), `ffn_gate_inp` (router),
`exp_probs_b.bias`, `ffn_post_conv`, `ffn_res_query`. Four layers also carry
`attn_{k,v}_conv_proj` and `attn_{k,v}_inp_norm`. Globals: `token_embd`, `token_embd_norm`,
`output`, `output_norm`, `loop_res_query`, `loop_kv_res_query`, `output_res_query`.

Measured dims worth having before writing the loader, because several are not derivable from
`hidden`: `ffn_gate_up_exps [2304, 2304, 128]` (gate+up fused per expert), `attn_rel_bias [16, 1024]`,
`attn_k_conv [4, 1024]` (4 taps x 8 kv heads x 128), `attn_k_conv_proj [2304, 32]` (4 taps x 8 heads,
full-attention layers only), `loop_*_down [4608, 64]` (2 x hidden -> rank), `loop_{gain,forget} [64, 2304]`.

The ports that actually cost time are: **MoE routing** (8-of-128 per token, route_scale applied to
expert outputs), **the looped core**, **relative attention replacing RoPE**, shortconv on the k/v/post
paths with a recurrent state, and the L2 clips plus softcaps. That is a family, not a retarget.

## 3. Loop semantics a naive re-run gets wrong

The authoritative source is `modular_inkling2_loop.py`. Executed depth is
`num_hidden_layers + (loop_num_passes - 1) * core_len` (24 + 2*12 = 48 here), which is what
`block_count` reports. The passes are **not** a chain:

```
pre     : layers 0 .. loop_start-1
pass 1  : layers loop_start .. loop_end-1, block_states accumulate at block boundaries
pass 2+ : hidden_states, block_states <- pre_loop_hidden_states, pre_loop_block_states   (RESTART)
          messages = message_input(previous_block_states, previous_hidden_states, loop_layer_idx)
          each layer gates its q/k/v/mlp inputs with those messages, using its OWN cache copies
post    : layers loop_end .. end
final   : final_input(block_states, hidden_states)[0] -> norm
```

1. **Later passes restart from the pre-loop state.** They do not compound through the residual stream;
   what carries over is only the messages. An implementation that feeds pass 2 the output of pass 1 is
   a different model.
2. **Messages are recomputed from the previous pass's hidden and block states** by a learned-query
   attention over the depth axis: queries of shape `[core_len, 4, hidden]` (`[12, 4, 2304]`), one per
   loop layer per slot, attending over `rms_norm(concat(block_states, partial))` with scaling
   `hidden**-0.5`. The four slots are query, key, value, mlp.
3. **Each pass owns its own KV cache copies** — `cache.layers` is extended by
   `deepcopy(loop_cache_layers) * (passes - 1)` and addressed by `cache_offset`. That is the 3x KV the
   model costs by default, and sharing the copies back down is where a looped model's memory savings live.

Message gate, applied per input (`Inkling2LoopMessageGate`):

```
gate     = down_proj(concat(rms(h), rms(message)))   # 2*hidden -> gate_rank (64)
forget   = tanh(forget_gate_proj(gate))              # 64 -> hidden
msg_gate = tanh(message_gate_proj(gate))
out      = (1 - forget) * h + msg_gate * message
```

Norm is unweighted RMS; the gate projections are fp32 in the reference. Sliding layers use one
`input_layernorm` for q/k/v; full-attention layers have separate `attn_{q,k,v}_inp_norm` — which is why
those tensors exist on exactly the global layers and nowhere else. Tensor presence is a check on your
reading of the block, not a detail.

## 4. The spec is the base model; a foreign build is not an oracle

For a correctness claim, the reference is the model's own definition: `modular_<arch>.py` in
Transformers, the repo's `config.json`, and the model card. A foreign binary is at best a datapoint and
may be a **partial** implementation — llama.cpp's `inkling2` runs a single pass and has no loop driver,
so "matches llama.cpp" is not a correctness claim for a looped model, and matching it would mean
matching a fragment.

Reading a foreign build's load error is still useful, because the two failure modes name different
things:
- build older than the architecture: `failed to load model` with no tensor name.
- build that expects one block-tensor set per **executed** block rather than per physical layer:
  `check_tensor_dims: tensor 'blk.24.attn_q.weight' not found`, then, after patching `block_count`,
  `key <arch>.attention.head_count has wrong array length; expected 24, got 48`.

For throughput and design, compare against **Strata** and **Project Maya**; for the quant formats, the
producers (AtomicChat, unsloth) and the base model's own definition decide. Do not spend a session
tuning a kernel toward another engine's rate.

## 5. Check for step 1 already in the tree before writing a loader

A prior session may have landed the classification pass already. Before writing new files:

```
grep -rln "<arch>" include src tools docs      # existing headers, probes, docs
grep -oE '^test_eg[0-9]+[a-z_]*:' Makefile.win | tail   # existing EG gates
```

Here that found a config probe, a logical->physical block mapping helper, tensor-name resolution, a
fail-closed validator and a gate test — i.e. step 1 done and gated — and the write tool refused to
overwrite the header, which is what stopped a duplicated loader. Read what exists and continue at the
next step; add a complementary tool only if it measures something the existing one does not.

## 6. A decode method may need logits from a middle pass

Contrastive loop decoding (contrast the final pass's logits against the first pass's to amplify what
looping improved) is decode-time-only, and it means the forward must be able to return **per-pass**
logits, not just the last one. Design the loop so pass index is a parameter of the head call rather
than a side effect of the last iteration; retrofitting that later means re-running the head per token
for nothing.

The file's other layout traps — per-expert `.scale` companions that make MoE weights decode 4 orders
larger than dense ones, and the 64-bit seek an 8 GB GGUF needs — are in
`references/gguf-quant-types-and-layout.md`.
