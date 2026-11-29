# Tiered weight residency

## Tier roles

| Tier | Content | Lifetime | Eviction |
|---|---|---|---|
| SSD/file | canonical quantized GGUF tensors | permanent | none |
| RAM | raw quantized bytes for hot tensors | bounded by env cap | LRU |
| Compute scratch | dequantized F32 for one matmul | one call | freed immediately |

Cache the raw bytes. An F32 cache multiplies the working set by the quantisation ratio (roughly 4× for 2–4 bit weights); it thrashes under caps that comfortably hold the raw model, and hit counts expose the failure before timings do.

Consume the raw bytes natively when the matmul supports the quant type; only dequantize to F32 as a fallback. A cached raw tensor passed to a SIMD quantized matmul removes both the 4× scratch allocation and a separate dequant pass. On one IQ2 12B model this cut decode 11.48 -> 9.99 s/token and made streamed logits exactly match the unstreamed reference, while an explicit dequant-to-F32 path had shown small top5 differences.

## Minimal implementation shape

Per weight: `raw_cache` pointer, `last_use` stamp, `cache_prev/cache_next`. Per process: head/tail, byte total, byte cap, hit/miss counters. Environment cap is parsed once at model init; zero disables the tier so every claim can be A/B tested without recompiling.

Read path:

1. On `raw_cache` hit: touch LRU, increment hits, use cached bytes.
2. On miss: increment misses, allocate `raw_bytes`, read with the file-based reader, insert into LRU if the tensor fits the cap.
3. Dequantize into a fresh F32 scratch buffer; caller frees it after the matmul.
4. LRU eviction frees the victim's raw bytes until total is under cap.
5. Model destroy clears all cached raw buffers and prints hit/miss totals.

A tied LM head may use its own explicit F32 cache; it is one tensor and behaves differently from the layer-weight working set.

## Ownership and RoPE pitfalls

When a loader exposes F32 tensors as zero-copy pointers into an mmap'd blob, ownership cannot be decided by comparing to the blob base alone: pointers are base + tensor offset. Use a range check (base <= p < base+size) before freeing, or teardown corrupts the CRT heap (0xC0000374). Also cap partial-RoPE width to the actual head_dim; using rope.dimension_count directly overruns Q/K head buffers when the metadata value is larger.

## Measurement recipe

Run the same prompt and token count in three modes: no RAM tier, RAM tier enabled, and the baseline full-blob/mmap path.

Record separately:

- first-token top5 and token IDs (parity gate, must be identical)
- prefill wall time
- per-token decode time
- cache hits and misses

Interpretation: a large cap with zero hits means the working set exceeds the cap; increase the cap or shrink representation before drawing conclusions about the tier. A modest cap that produces hits but no decode gain means I/O was not the bottleneck.

## Calibration example

On a 12B IQ2 model with a 5 GiB raw-byte cap: 656 hits / 329 misses, decode about 11.9 s/token versus 17.7 s/token uncached and 15.1 s/token for the full blob. An F32 cache under 8–24 GiB caps produced zero hits and a much slower decode. Use these only as scale intuition; measure on the current model and machine.

## Prefetch and overlap

Once residency works, the next win is overlapping: while layer *i* computes, issue the read for layer *i+1* into a staging buffer, and pin the current layer until its matmul completes. Keep eviction behind a layer barrier so a prefetched tensor cannot be evicted before use. Only add this after hit counts prove the tier is working.

The worker must own a separate `FILE*` and must never touch LRU lists. Use a bounded queue of slots with an interlocked state (0 idle / 1 requested / 2 ready); the main thread adopts ready buffers at the layer boundary and releases stale slots before reuse. Join the worker before closing the model's GGUF handle.

For static model weights, prime the queue at model load rather than only at runtime lookahead. On a 12B IQ2 model, a one-layer runtime lookahead was unreliable, a 16-slot load-time queue gave 765 hits/220 misses, and a 32-slot queue gave 874/111 versus 656/329 without prefetch; prefill fell 27.88 s -> 25.76 s. Decode gains were small because weights were resident by then. Treat hit/miss counts, not a single timing run, as the evidence that prefetch is working.
