# The sauce: what 2,182 commits actually established

Harvested from the commit log (2024-12-19 → 2026-11-28, 2,182 commits; 117 name a tok/s
figure, 522 name a gate or test, 84 name a budget or Amdahl ceiling). This is the
engine's own record of what it measured and what it retracted — not a summary of intent.

## 1. The model is a looped transformer, and that fixes every per-token estimate

`57ad2461` (2026-11-26). The GGUF metadata says `num_loops=3`, `loop.core_start=6`,
`loop.core_end=18`, `loop.gate_rank=64`. Layers 6..17 therefore run three times per
token, and `load.c` was already right about it (`is_loop_layer`).

The arithmetic that matches observation exactly: MoE on layers 0..23 with the core
tripled is `6 + 12x3 + 6 = 48` passes — precisely the `48 n_tok=120` line that
`IN2_MOE_NTOK` printed and that had been unexplained. Full stack: 72 layer-passes.

**Retracted in the same commit**: the earlier finding that 24 histogram ids halve MoE
MAC to 183.5 GMAC/token, total 249 GMAC. Wrong by exactly the loop factor. Every
per-token estimate that assumed 48 was 1.5x low — which also means the measured
88 ms/token prefill and 172 ms/token decode were better than they looked.

## 2. The measured ladder (each line is a commit, not a hope)

| commit | change | measured |
|---|---|---|
| `47f3386e` | map the GGUF once instead of seek+read per row | 61,346 → 42,774 ms/token (1.43x), identical logits `151451/29.6508`. Cause: `in2_dequant_slice` did malloc+fseek+fread+free **per row**, 2.2M pairs/token |
| `b8741162` | prefill through tensor cores | 87 tok 18.4 → 23.5 tok/s; 1717 tok 16.3 → 21.5; TTFT 105 → 80 s |
| `34ddd2a4` | two row-halves per warp (32 rows/tile, no extra warps) | kept |
| `62d1acb9` → `657dcf54` | 32-row staged tile + padded tile | 18.4 → 26.7 tok/s **reverted** — it traded prefill for something else |
| `48e7fae4` | batched device attention | 1717-token prefill 196 s → 111 s (8.8 → 15.5 tok/s) |
| `0ce2c106` | fused Q/K/V, one staging + one Q8_K pass per layer | 17.4 → 17.6 tok/s |
| `fa7f7c93` | fused Q/K/V covers kv_eq layers too | 38 of 48 layers on one staging |
| `cf7d25b6` | prefill scaling | +24% at 87 tok, +21% at 1717; **the wall is attention** |
| `0a3cdd70` | tile-width sweep on the prefill mma kernel | WPB 8 is faster *per layer* (12.93 vs 13.57 ms) but prefill worse overall (39.3 vs 51.5 tok/s) — the narrow qkv projection starves; **two shapes need two tiles**; reverted to 4 |
| `f209498c` | M-row IQ3_S prefill kernel | 14.3 → 17.2 tok/s (+24% over the loop) |
| `c0080b43` | IQ3_XXS/IQ4_XS M-row kernels default-on | 1.8x faster (87 tok 56.2 vs 31.0 tok/s); matches the per-token reference in 13/16 cases vs 9/16. `G4_XXS_MMA=0` disables |
| `d296bb41` | **FFN batched fix**: `ffn_mrow_impl` quantised `dg` (raw gate) instead of `du` (gated product written by `gelu_mul_kernel`) before the down projection | one argument; 31.0 → 55.3 tok/s with XXS, 1407 tok in 29.81 s, decode reference exact |
| `297f60d5` | fuse the FFN chain on device (prefill) | 87 tok +6%; 1717 tok 72.7 → 67.6 s |
| `1bfa07d9` | whole attention block on device (prefill) | 87 tok 27.8 → 31.0; 1717 tok 68.4 → 61.4 s |

## 3. The reference class, and why the gap was not memory

`47f3386e` recorded, and the parent's `docs/INKLING2-REALITY-CHECK.md` carries:

- maya **124.6 tok/s** on a 3090 (2,542 prefill)
- atomic-engine **43 tok/s** in 8 GB RAM
- wubuwizard, at that point, **0.013 tok/s** — a 9,600x gap
- 13.0 GFLOP/token delivered at 0.169 GFLOP/s = **0.2 % of one core**
- all three memory hypotheses together explain **1.4x** of that gap

Conclusion recorded then: the inner loop was uniformly ~500x off peak and needed
vectorised quant dots, not tuning. The ladder in section 2 is that work being done.

`57ad2461` adds independent confirmation from the Strata pack data: RTX 5070 SQ-10 at
93.9–101.4 tok/s **with their built-in DSpark drafter**, SQ-20 bit-identical. So the
remaining decode speed is speculation, not kernel work.

## 4. Method rules the log proves by its own retractions

1. **A number that contradicts your model of the code means the model is wrong.** The
   `48 n_tok` line was printed by the engine and dismissed for weeks; when it was
   finally read, it was the loop factor and it fixed every estimate at once.
2. **Revert when the measurement contradicts the prediction.** `0a3cdd70` and
   `657dcf54` are both "faster in isolation, worse overall, reverted to 4" — the
   per-layer win was real and the shape cost was bigger.
3. **One argument can be worth 24 tok/s** (`d296bb41`): the batched FFN was quantising
   the wrong buffer, so the whole batched path plus two kernels were wrong until it
   was fixed. Speed numbers from a wrong path are not evidence.
4. **Bit-identity is a per-path property, not a global one.** The batched path stays
   opt-in *because tensor cores cannot be bit-identical to dp4a* (`c0080b43`), and the
   M-row kernels are default-on only where they match the per-token reference 13/16
   vs 9/16.
5. **Thresholds get stated with the measurement**, never chosen to fit: `G4_XXS_MMA=0`
   disables, `IN2_NO_MAP` A/Bs the mapping, `IN2_Q_TRACE` prints the per-matvec type.

## 5. What this box has and does not have

Built and verified here on Linux (2026-11-28, `a065da65`): the CPU/AVX2 path, the GGUF
reader (v3, 25 tensors parsed), the Inkling probe, and a real `mmap` + `posix_madvise`
loader instead of the Windows-only `CreateFileMapping`/`PrefetchVirtualMemory`.
Measured kernel here: AVX2 IQ2_XS 6.53 GMAC/s vs 0.34 GMAC/s scalar (19.1x) at 2.31 bpw.

**A forward pass now runs on this box** — on a model we author ourselves
(`tools/make_inkling_gguf.c`): 115 tensors, 1.3 MB, probe accepts the metadata, the loader
resolves every required tensor, and generation produces `IDS: 1 7 184 50 117 212` at 133 tok/s
(tiny model, so that number says nothing about the real one). The engine's own oracle holds on
it: the KV-cache path and `IN2_NO_KV` full recompute produce **identical ids**. Gated by
`tests/test_own_model.sh` (7 checks), mutation-proven by dropping `ffn_norm` from the writer:
4 missing tensors, no ids, 3 failures; restored, 7/7.

Two contract lessons from building that model, both recorded in the writer:
`block_count` is the LOGICAL layer count (`n_phys = block_count - (loops-1)*core_len`), and
`validate()` is **not** the load contract -- a file can report "tensor map problems=0" and still
fail `wubu_inkling2_load()`, which resolves ~30 families per block against validate()'s 15.

**Not** built here: the CUDA path (all the mma/device work in section 2). No real Inkling-2
model exists on this machine, so every number in section 2 remains the Windows box's, not this
box's.

## 6. The loop and the cache: answered in-tree, not by guessing

`docs/INKLING2-KV-CACHE.md:25` states the rule the loop implies: **the KV cache and the conv
histories are a _visit's_**, not a layer's. Layer 6 runs three times per token and each visit
must see its own 3 rows of history — a cache keyed only by layer index silently carries pass 2's
history into pass 3 and corrupts every looped layer. Second trap in the same doc: the loop
**restarts from the prelude**, so a resume point must be snapshotted after the pre-loop layers
and after pass 1 separately; the resume point differs per pass. Keying is
`[visit][conv_idx]` for histories and `[layer]` for the sliding rings, and the gate for the whole
cache is the project's existing one: a cached step and a full recompute must produce the same
token (identical ids, `max|logit diff| < 1e-4`), never "subtly different".

## 7. Still to be written down (needs the author, not the log)

- The exact GPU config those numbers were taken on, and which of the mma paths were left opt-in.
- The design intent behind the staged/device pipeline (roles, staging lifetime) that `69b8b2f9`
  implemented — the log records the mechanism, not the rule.
