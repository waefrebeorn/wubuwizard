# The Vulkan MoE plan — numbers first, shader second

Written 2026-12-05 after the staging measurements. Everything here has a measured number or a cited source beside it.

## The problem in one line

A token needs **319 MB** of expert weights -- measured, not estimated: 24 layers x 8 experts x (995,328 B gate_up +
663,552 B down), the sizes `stage_pack` itself reports. The lane moves **9.68 GB** to deliver it, because it repacks every
tensor in full, and repacking runs on the host at ~2.8 GB/s inside the lane's global mutex.

## The numbers we have

| quantity | value | how |
|---|---|---|
| weight bytes a token needs | **319 MB** | `tools/gguf_gather`: 24x8x(995,328+663,552) |
| weight bytes the chain stages | 9.68 GB | `stage_pack` sum, one token |
| host repack throughput | ~2.8 GB/s | 9.68 GB in ~3.5 s |
| device upload throughput | ~20 GB/s | lane counter: 0.467 s for 9.68 GB |
| mmap streaming (1 thread) | 19.59 GB/s | `tools/gguf_randbw` SEQ, whole 8.49 GB |
| **gather, full memcpy, warm** | **13.4 GB/s = 23.7 ms/token** | `tools/gguf_gather`, reps 1-4 |
| gather, cold (first touch) | 8.0 GB/s = 39.8 ms/token | same, rep 0 |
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
   into a host-cached staging buffer with `memcpy` -- no transform -- and upload. Measured primitives: **gather 13.4 GB/s
   = 23.7 ms** (`tools/gguf_gather`, warm; 39.8 ms cold) and upload ~20 GB/s = ~16 ms, so **~40 ms/token against 93 ms on
   the CPU** -- 2.3x single-stream before any GPU compute is counted.
2. **A `DATA_A_IQ1_S`-style shader variant** that reads the raw 34-byte block, transcribed from the llama.cpp fragment
   above (grid lookup + bitfieldExtract + 3-bit scale). This is the piece that makes step 1 possible.
3. **Keep the CPU as the parity reference.** Every step is gated on the oracle sequence
   (`... 6085 140133 2369 68014 18035 24749 ...`), not on "it ran".
4. **Batch is where the win multiplies.** One 319 MB read serves a verify batch of 8: **~3 ms/token** amortised (24 ms / 8),
   well under the 12 ms a token costs the CPU at 8x. The
   existing `IN2_LOOKUP` already drafts K=8-16; it currently loses only because the verify step is slow.

## Verified raw block reader (compiles to SPIR-V)

The only obstacle to reading a 50-byte block in place is that the 48-byte payload starts 2 bytes past a word boundary.
Vulkan forbids a 32-bit SSBO read there; two aligned words and a funnel shift are legal and cheap. Stride 50 means
`bo & 3` is 0 or 2, so the f16 load is always within one word:

```glsl
float f16_at(uint byte_off) {
    const uint word = w[byte_off >> 2u];
    const uint half_bits = ((byte_off & 2u) != 0u) ? (word >> 16u) : (word & 0xFFFFu);
    return unpackHalf2x16(half_bits).x;
}
uint u32_at(uint byte_off) {
    const uint i = byte_off >> 2u, sh = (byte_off & 3u) * 8u;
    return sh == 0u ? w[i] : ((w[i] >> sh) | (w[i + 1u] << (32u - sh)));
}
```

Then per block `nb`: `bo = nb * 50`, `d = f16_at(bo)`, `qs[i] = u32_at(bo + 2 + 4*i)` for i in 0..7, and
`qh0/qh1 = u32_at(bo + 34/38)` -- exactly the split the packed kernel reads from `p4[base+0..1]` and `p4[base+2]`.

Verified: written to `/tmp/iq1s_raw_probe.comp` and compiled with `glslangValidator -V --target-env vulkan1.3`,
which produced a 3,888-byte SPIR-V module with no diagnostics. The remaining work is mechanical: emit this reader in place
of `grp()`'s packed version from `tools/gen_iq2_shader.py`, and add a lane entry that uploads the gathered slab with no
transform.

## The pivot: per-expert residency, not a raw kernel

Research, before more code (the numbers below are arithmetic on measured slab sizes, the hit rates are cited):

- **MoE-CORE** (arXiv 2610.01950) -- the standard architecture is a decode cache "organizing its capacity into
  **per-layer caches with K_l resident expert slots**", and its measured mean exact hit rate rises 89.05% -> 92.43% ->
  93.81% -> 94.05% with prefetch depth 1/2/3.
- **CECAR** (arXiv 2611.20119) -- 86.87% hit rate on one model and **96.6% with 12.5 tok/s on Qwen3-30B-A3B**, the same
  family as the Qwen4-35B-A3B we already initialise.
- **FlashMoE** (arXiv 2601.17063) -- expert loading is **>70% of decode time**, LRU reaches 73% against Belady's 86%,
  and evicted experts were reused 34.2% of the time within 5 steps (so plain LRU leaves real hits on the floor).
- **"Not All Models Suit Expert Offloading"** (arXiv 2505.16056) -- local routing consistency across consecutive tokens is
  the property that decides whether offloading pays, and it varies by model: measurable, not assumed.
- **ReMoE** (arXiv 2605.27081) -- "within a decode step, an expert weight tensor (if missing) needs to be loaded at most
  once even if selected multiple times across batch items" -- exactly the batch case, where one fetch serves B tokens.

### Why this reframes our problem

The chain already visits per expert: we measured **24 distinct `(gu_off, dn_off)` pairs**, one per layer. But it calls
`stage_pack` with `n_rows = 294912` -- all 128 experts of the tensor -- so every visit repacks the whole tensor and the
routed 8 are a rounding error inside it.

Slab sizes are measured, from `stage_pack`'s own counters: gate_up **995,328 B/expert**, down **663,552 B/expert** =
**1.66 MB per expert** per layer, and the packed kernel already accepts any row range. Therefore:

| design | bytes/token | at 2.8 GB/s repack | at 5.5 GB budget |
|---|---|---|---|
| whole tensor, today | 9.68 GB | ~3.5 s | 7.3 GB needed -- does not fit |
| per-expert, no cache | 318 MB | ~116 ms | fits |
| per-expert, 32 slots/layer resident | ~32 MB of misses at 90% hit | ~13 ms | **1.27 GB resident** |
| CPU path (for comparison) | 319 MB gathered | -- | 93 ms/token |

24 layers x 32 slots x 1.66 MB = **1.27 GB**, which fits the 5.5 GB budget with room for the dense weights. That is the
configuration the cited systems run at 90-96% hit rate, and it needs **no new shader**: the raw kernel was solving the
repack cost, but per-expert staging removes the repack volume first, and a resident expert is never repacked at all.

### The order of work this implies

1. **Per-expert cache entries** in the chain: id encodes `(tensor, expert)`, rows = `n_in`, pointer = expert slab. 318 MB
   per token, and a whole routed set fits the cache array.
2. **Measure the hit rate on our model**, not on the cited ones -- our Inkling 24-layer 8-of-128 routing may be more or
   less consistent than Qwen3-30B-A3B.
3. **Only then** the raw kernel, which by then is an optimisation of the residual 10% of traffic, not the main event.

## What is explicitly NOT the plan

- Raising the lane budget (measured: 7000 MB staged *more*, 19.08 GB, and never finished).
- Capping the repack's OpenMP width (measured: 104 s -> 94 s, reverted).
- Lighting `in2_gpu_state` on the Vulkan lane (that variable gates six CUDA-only branches; it manufactured an unwritten
  buffer, not a fast path).
