# The Vulkan MoE plan — numbers first, shader second

Written 2026-12-05 after the staging measurements. Everything here has a measured number or a cited source beside it.

## The problem in one line

A token needs **424 MB** of expert weights (24 layers x top-8 of 128 experts, ~2.2 MB each). The lane moves **9.68 GB**
to deliver it, because it repacks every tensor in full -- and repacking runs on the host, at ~2.8 GB/s, inside the lane's
global mutex.

## The numbers we have

| quantity | value | how |
|---|---|---|
| weight bytes a token needs | 424 MB | 24 x 8 x 2.2 MB |
| weight bytes the chain stages | 9.68 GB | `stage_pack` sum, one token |
| host repack throughput | ~2.8 GB/s | 9.68 GB in ~3.5 s |
| device upload throughput | ~20 GB/s | lane counter: 0.467 s for 9.68 GB |
| mmap streaming (1 thread) | 19.59 GB/s | `tools/gguf_randbw` SEQ, whole 8.49 GB |
| CPU decode | 93 ms/token | oracle-exact default, 10.76 tok/s |
| chain, 1 thread | ~2.3 s/token | OMP=1, 2 tokens in 4.7 s |
| chain, 24 threads | 104 s (2 tokens) | lock convoy, 22x worse than 1 |

## What llama.cpp does (cite before building)

`ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `ggml_vk_mul_mat_id_q_f16` (`:8706`):

- weights in a **persistent device buffer** (`src0->buffer`), expert index as an **i32 tensor**
  (`ids->type == GGML_TYPE_I32`), experts on dim 2 (`n_as = ne02`), addressed as `expert * nb[2]`;
- a separate `count_experts` pipeline schedules per-expert work;
- nothing is re-uploaded per token.

`ggml/src/ggml-vulkan/vulkan-shaders/dequant_funcs.glsl`, `DATA_A_IQ1_S` (`:158`) — **the decisive one**:

```glsl
const uint qh = data_a[a_offset + ib].qh[ib32];
const uint qs = data_a[a_offset + ib].qs[ib8];
const float dl = float(2 * bitfieldExtract(qh, 12, 3) + 1);
const float delta = ((qh & 0x8000) != 0) ? -IQ1S_DELTA : IQ1S_DELTA;
const uint idxhi = bitfieldExtract(qh, 3 * int(ib8 & 3), 3);
const int16_t grid = int16_t(iq1s_grid[qs | (idxhi << 8)]);
```

IQ1_S is decoded **straight from the 34-byte raw block**: 8 qs words + a uint16 `qh`, the scale derived from three bits of
`qh`, the weights from a 2048-entry grid. No repack, no precomputed f32 scales.

## Why our lane repacks, and what it costs

Our repack turns each 34-byte block into 8 payload words + one **f32** scale (36 B, `nblk=9`), which buys the shader
aligned 32-bit loads and a free scale. That is a reasonable shader optimisation and a catastrophic staging strategy: it
runs per visit, over all 128 experts, on the host, under a global mutex.

## The plan

1. **Raw upload path for the routed set.** Gather the 8 expert slabs (11 MB gate_up + 5 MB down per layer) from the mmap
   into a host-cached staging buffer with `memcpy` -- no transform -- and upload. Measured primitives: gather 19.6 GB/s,
   upload 20 GB/s, so 424 MB/token is **~21 ms + ~21 ms**, against 93 ms on the CPU.
2. **A `DATA_A_IQ1_S`-style shader variant** that reads the raw 34-byte block, transcribed from the llama.cpp fragment
   above (grid lookup + bitfieldExtract + 3-bit scale). This is the piece that makes step 1 possible.
3. **Keep the CPU as the parity reference.** Every step is gated on the oracle sequence
   (`... 6085 140133 2369 68014 18035 24749 ...`), not on "it ran".
4. **Batch is where the win multiplies.** One 424 MB read serves a verify batch of 8: ~5.6 ms/token amortised. The
   existing `IN2_LOOKUP` already drafts K=8-16; it currently loses only because the verify step is slow.

## What is explicitly NOT the plan

- Raising the lane budget (measured: 7000 MB staged *more*, 19.08 GB, and never finished).
- Capping the repack's OpenMP width (measured: 104 s -> 94 s, reverted).
- Lighting `in2_gpu_state` on the Vulkan lane (that variable gates six CUDA-only branches; it manufactured an unwritten
  buffer, not a fast path).
