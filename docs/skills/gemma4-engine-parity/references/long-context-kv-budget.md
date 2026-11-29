# Long-context KV budget: geometry, the three levers, and the measured walls

Depth for taking a GGUF engine from a 1k window to 128k-1M context on one 16 GB machine. Read rule 58/59/60 first:
the short version is that bytes stored and keys attended are different walls, and the second one usually binds.

## 1. Geometry

Only full-attention layers grow with context. Sliding-window layers are a fixed ring and its cost never changes.

    bytes/token      = full_visits * kv_dim * 2 (K and V) * bytes_per_element
    total(ctx)       = bytes/token * ctx
    sliding_state    = sliding_visits * window * kv_dim * 2 * bytes_per_element   (constant in ctx)

Worked example, a hybrid model with 48 layers / 72 KV visits of which 8 are full attention (every 6th layer), each
visit 8 kv heads x 128 dims = 1024 elements, sliding window 1024:

| precision      | bytes/token | 1M total | 128k total | notes                                   |
|----------------|-------------|----------|------------|-----------------------------------------|
| f32            | 65,536      | 68.7 GB  | 8.6 GB     | the honest baseline                     |
| f16/bf16       | 32,768      | 34.4 GB  | 4.3 GB     | no scale overhead                        |
| q8_0 (8.5 bpw) | ~17.4 KB    | 17.2 GB  | 2.2 GB     | ~2x, quality essentially free            |
| q4_0 (4.5 bpw) | ~9.2 KB     | 8.6 GB   | 1.1 GB     | fits 16 GB with a ~5 GB resident model   |
| ~2 bit         | ~4 KB       | 4.3 GB   | 0.5 GB     | needs per-group scales; vectorise unpack |

Sliding state for the same model is 0.5 GB at every context length. Do not quantise it and do not persist it.

Sizing trap: allocating `ctx` rows for all visits costs visits/full_visits = 9x here (603 GB for a 1M context).
Rows and offsets must be per visit, and each visit needs TWO numbers - the ring size (slot = pos %% cap[v]) and the
absolute position bound. Conflating them rejects every wrapped write while still passing an end-to-end parity run,
because at ctx == window the two coincide; only a unit test that writes more positions than the ring has catches it.

## 2. The three levers, and why order matters

KV cost is multiplicative. Engines that reach extreme context attack all three; a hand port typically uses only one.

| lever     | mechanism                         | divides bytes | divides keys attended | retrofittable to an existing checkpoint |
|-----------|-----------------------------------|---------------|-----------------------|-----------------------------------------|
| entry     | GQA / MLA latent                  | yes           | yes                   | GQA: already in the file. MLA: needs conversion |
| sequence  | fold every m tokens into 1 entry  | yes (m)       | yes (m)               | learned compressor: no. pooling: an approximation, must be measured |
| precision | q8 / q4 / fp4 KV                  | yes           | **no**                | yes, but gate on tokens not bits         |
| layer     | share KV / indices across layers  | yes           | yes (indices)         | shared KV: trained. reusing Top-K indices: an approximation |

Consequence for planning: q4 takes 68.7 GB to 8.6 GB and still reads 8.6 GB per token and still performs every MAC.
Sequence compression by m divides all three. If the target is *usable speed at 1M* rather than *fits in RAM*, m is
the master lever and precision merely spends the space it leaves.

## 3. The measured walls on this class of box (Ryzen 5 8645HS, 6c/12t, 16 GB, NVMe)

**Bandwidth.** Sustained read 48.7-51.6 GB/s (one core with prefetch nearly saturates it). Triad 30-33 GB/s
(write-allocate). Random 1 MiB reads ~= sequential, so KV block granularity is kind to the drive as long as blocks
are >= 64 KiB; 4 KiB chunks collapse to 0.27 GB/s.

**Disk streaming, measured three ways on the same box:**

| path                                    | GB/s |
|-----------------------------------------|------|
| NO_BUFFERING + OVERLAPPED, 1 MiB, QD>=4 | 4.33 |
| mmap demand fault, cold                 | 1.39 |
| mmap + PrefetchVirtualMemory            | 2.0-2.2 (hard ceiling; independent of window and depth) |
| 64 KiB chunks                           | 2.34 |
| 4 KiB chunks                            | 0.27 |
| append 64 KiB, preallocated file        | 1.21 |
| append 64 KiB, extend-on-write          | 0.54 |

Two Windows facts that decide designs: `VirtualAlloc`+`MEM_RESET` fails on a file mapping (no `MADV_DONTNEED`
equivalent), and `NO_BUFFERING` is the only per-handle cache bypass - which makes it also the only way to stream KV
without evicting the resident model.

**Dense disk-backed attention at 1M is 0.34 tok/s** (4.33 GB/s against ~103 GB of f32 KV, or ~13 GB at q4 with 40%
that must stream). It does not become viable by tuning: only selectivity does (f = fraction of KV read per token;
f=0.10 was 3.4 tok/s, f=0.03 was 11 tok/s, crossover against all-resident dense at f~0.08).

**Arithmetic, which is usually the tighter wall.** A `double`-accumulating score loop measured 57 ns/key at 128 dims
(2.24 GMAC/s single-thread, ~2 cycles/element). At 1M keys x 64 (head,visit) pairs x 2 for QK and PV: 7.67 s/token
= 0.13 tok/s, ~0.8 tok/s over 6 cores. It vectorises (AVX-512 vcvtps2pd/vmulpd) but cannot be reassociated under
`-std=c11`, and reassociating would break token parity. Project m-scaling from that measured rate, not from FLOP/s:
m=8 lands near 1 tok/s and m=32 near 4 tok/s with heads spread over cores.

## 4. Selection, if it is used

- Page/block size >= 256 is not a detail. Per-page metadata scoring at page 16 costs 6.44 GB scanned per step
  (184 ms) - the index can exceed the attention it saves; at page 256 the same scan is 402 MB (12 ms).
- Under GQA, selection happens at KV-group granularity: per-query-head selections must be unioned across the heads
  sharing a slot, or heads silently disagree about what they attended.
- No selection scheme is equal to full attention. Eviction is a hard cap, not a quality knob: measured evictors lose
  roughly 8 RULER points per doubling of context and die first between 128k and 1M.
- Cheapest bookkeeping in order: streaming sinks+window (zero at decode) < static selection < quantisation <
  chunk-mean indexers < per-page bounds < ANN search.

## 5. Positional extension is usually not the problem

Check the GGUF before designing anything: `context_length` states the trained window and `rope.dimension_count = 0`
with a relative-position key means no RoPE at all. A natively long model needs no YaRN/NTK work. When extension IS
needed, training-free methods have a hard ~2-4x ceiling - measured RULER at 128k on one 8B model: YaRN 49.39, NTK
73.19, LongRoPE2 82.03 - and ranking is base-frequency specific, so never port a recipe by reputation.

## 6. Trained architectures that do not retrofit

Reading an extreme-compression design (DeepSeek-V4.1-Flash, arXiv 2609.19969, 890 B/token global KV at 1M in 40
layers) is useful for the *dimensionality* of the problem, not as a plan. Recorded so it is not attempted:

- Decoder KV projected from an earlier layer's hidden state, halving prefill: needs trained per-layer `W_KV`.
- Static Full / Reindex / Reuse assignment of which layers share KV and indices: a trained schedule.
- FP4 KV as evidence: theirs is quantised during training. Post-hoc quantisation must be measured on your own cache.

What does transfer: bounded replay of the sliding state. Exact reconstruction of a decoder's sliding KV needs
`layers x window` replayed tokens; replaying only `window` measured negligibly worse, so sliding KV need never be
persisted - persist the full-attention visits only and replay one window on resume.

## 7. Verification order

1. Unit-test the cache layout in isolation (ring size vs position bound, aliasing on slot reuse, reservation size).
2. Prove token parity at a short context with the new layout before touching representation.
3. Only then measure anything long: a retrieval test at 128k-1M is how m, precision and selection get validated,
   and it needs affordable prefill. Batched prefill gates this whole area - per-position prefill at decode speed
   makes a 1M prompt a multi-day job and the test unaffordable.
4. Report memory as committed AND as bytes read per token. Those are the two numbers that decide feasibility, and
   they are not the same number.
