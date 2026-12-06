# Modularity: every concern gets an owner, every file gets one concern

The directive: our files must be modular, and they must support **everything** — the models of the past, of now, and of the
future. This document is the rule and the measured state, so the next session can act on numbers instead of on adjectives.

## The rule

1. **One file, one concern.** Past ~500 lines a file is a directory of concerns wearing a single name. It gets dissolved,
   not expanded.
2. **Support comes from structure, never from a list of formats.** Nothing may branch on "this is model X". A loader asks
   the *file* what it has: roles, shapes, types, counts. A new architecture must be admitted by adding a role to the
   vocabulary, not by adding an `if` to a runner.
3. **Geometry belongs to its owner.** Block bytes and block elems come from `gguf_block_bytes`/`gguf_block_elems`; expert
   counts and top-k come from the file, per layer; never from a literal and never from a `switch` on a name.
4. **A capability must be discoverable before it is required.** The anatomy tool exists so a file's roles can be listed
   before a runner refuses at layer 0 with one missing name.
5. **Nothing is deleted. It is WIRED, SUPERSEDED or BROKEN**, and a ratchet holds the line so a monolith cannot regrow.

## Measured state (2026-12-05, `find src -name '*.c' | wc -l`)

| file | lines | concern it claims | verdict |
|---|---:|---|---|
| `wubu_inkling2_fwd.c` | 724 (was 9,444; leaves 1-13 in src/in2_*.c -- remainder is counters, decls, and the CPU oracle lane) | the whole Inkling forward: attention, SSM, MoE, quantised dots, probes, timers, lane staging | **monolith — splitting: leaves 1–6 landed (`in2_cuda_sidecar.c`, `in2_probe.c`, `in2_attn.c`, `in2_quant.c`, `in2_tensor.c`, `in2_state.c`)** |
| `gguf_reader.c` | 3,423 | container + every dequantiser + a GEMV + kv reader | container and numerics are two concerns |
| `wubu_ssm.c` | 3,003 | SSM forward + backward + state | forward/backward are separable |
| `wubu_gemma4_model.c` | 2,275 | one architecture as one file | the pattern to generalise, not to copy |
| `wubu_vk_lane.c` | 2,239 | Vulkan lane: slots, upload, dispatch, matvec, matmul | three concerns in one file |
| `wubu_iq_c11.c` | 2,090 | every IQ dot kernel | one concern, but one file per family |
| `wubu_model.c` | 1,724 | the single-stream GGUF runner | must become a *profile*, not a runner |

## The proof that structure-driven support works

`make gguf_roles` and `./gguf_roles <file.gguf>` group every tensor by the part after `blk.N.` and report count, layers,
type and shape per role.

**Inkling-2 Mini** — 744 tensors, 47 roles, 24 layers. Reveals roles no note had listed: `attn_gate`, `attn_k_conv`,
`attn_post_conv`, `output_res_query`, `token_embd_norm`.

**Qwen4-35B-A3B (shard 1)** — 41 layers, and in three lines the whole of what the runner cannot do:

```
ffn_gate_inp.weight        41  41  F32   [2048,256]     -> 256 experts, d_model 2048
hc_attn_norm.weight        41  41  F32   [8192]        -> 4 streams x 2048 = hyper-connections
hc_attn_down_inject.weight 41  41  Q8_0  [8192,260]    -> HC injection, rank 260
ple_key.weight              1   1  BF16  [2048,8192]    -> the per-layer n-gram table
ple_value.weight            1   1  BF16  [2048,2048]    -> ...as predicted by the Basalt card
ssm_beta_alpha.weight      30  30  Q8_0  [2048,64]     -> 30 SSM layers, plus 11 attention
```

So "Qwen4 does not run" is now six named roles rather than a mystery, and every one of them is discoverable from the file
itself. That is the difference between supporting everything and supporting what we happened to implement.

## Split order (by damage, not by taste)

1. **`wubu_inkling2_fwd.c`** → `in2_fwd_internal.h` + leaves: `in2_attn.c`, `in2_ssm.c`, `in2_moe.c`, `in2_quant.c`,
   `in2_probe.c` (timers, counters, env), `in2_lane.c` (staging/dispatch). Split at function boundaries that are already
   taking a `in2_ctx *`; no behaviour change, verified by the 15-token id sequence after **each** leaf.
2. **`gguf_reader.c`** → `gguf_container.c` (parse, kv, mmap) and `gguf_dequant_*.c` per family, with the type table
   (`gguf_block_bytes`/`gguf_block_elems`/`gguf_raw_size`) as the single owner both sides call.
3. **`wubu_vk_lane.c`** → `vk_slot.c`, `vk_upload.c`, `vk_dispatch.c`.
4. **`wubu_model.c`** → becomes an *architecture profile* driven by the role table, so a new file needs a profile, not a
   runner.

Each step ends with: build green, the id sequence unchanged, and the size ratchet lowered. A split that cannot show those
three is not a split, it is a rewrite.
