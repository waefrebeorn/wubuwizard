# gen_fast.exe decode: the real bottleneck, and the instruments that lied

## CONCLUSION (measured; supersedes the earlier "serial kernel" and "row split" theories)
Decode is **I/O bound at SSD speed**. `GetProcessIoCounters` around a 12-token run:
- `READIO ops=6330 bytes=2,230,110,370` (~2.23 GB) — **identical across two runs**, so deterministic, not cache luck
- 186 MB/token; at ~637 MB/s that is 3.66 s of I/O against a 3.5 s wall time
- tok/s: **~3.45 cold, ~4.48 warm** (warm = file pre-read into page cache; the delta is ~25%)
- kernels are not the problem: warm cost is 102–147 us/call (39–57 GB/s on a 5.8 MB tensor)

Traffic is layer + expert weights, inherent to streaming a 7.9 GB MoE at 2.06 bpw one token at a time — no large
redundancy to remove. Levers left: batch tokens so each byte serves more output, touch fewer experts, or accept it.

## What does NOT work (each tested and rejected — do not retry blind)
- **Thread count**: per-call kernel time flat 1→8 threads (1633/1605/1588/1634 us). Threads add compute, not disk.
- **Layer-ahead prefetch** (`PrefetchVirtualMemory`): 3.43/3.44 vs 3.48/3.48 tok/s, and 1,429,294 vs 1,428,925 page
  faults — it ADDS 369 faults (its own page touches) and changes nothing. Deleted; `wubu_gguf_prefetch()` left unused.
- **`IN2_DQ_MB`**: 256 vs 1024 MB gives identical 2126.7/2126.8 MB read — the dequant cache never sees these reads.
  `IN2_DQ_MB=0` prints nothing at all; looks like a hard failure, not an off switch.
- **Row split at the call level** (3 attempts): identity fails. The row-parallel helper itself is FINE — 18.6 us/192
  rows at 2 threads vs 3.5 us/48 rows at 8 threads (5.3x, near-perfect 1/N); it simply is not where the time is.

## Identity rule (hard)
The baseline deliberately mixes engines: 24 kernel + 24 FLOAT-FALLBACK per forward; the 24 fallbacks are `ty=30`,
`n_out=24` (sink). `IN2_NOFAST=1` MISMATCHES the oracle. Identity means each operator keeps the engine the unblocked
call used — NOT "always use the kernel". Gate: `bash tools/oracle_gate.sh` → 15/15 before every commit.

## Instrument traps (each one produced a wrong conclusion)
1. `clock()` on Windows resolves at ~15.6 ms — short spans read 0.000. Use QPC (`in2_now`/`in2_wall_now`).
2. `in2_ty_par > 0` suppresses leaf timers inside parallel regions. The rows kernel runs inside one, so `TIMETY`
   measured ~nothing of the region holding the time. A suppression flag must report what it suppressed.
3. A dump inside `wubu_inkling2_model.c`'s per-forward block NEVER prints. Put instruments beside the `PHASE` block in
   `tools/inkling_gen.c` — that block demonstrably runs.
4. Run-wide counters are not per-forward: divide by the forward count (4 in a full-recompute run). `ENTRY nt=448` is a
   run total = 112/forward.
5. Piping grouped output through `head -10` truncated a shape list and produced a false "48 calls". Print the total.
6. A stale binary fakes passes AND failures. Never report a gate/identity result unless the same command printed
   `built gen_fast.exe`.
7. **Print min/max, not just mean.** One shape's mean was 6187 us with min 147 and max 187,192 — a 1273x bimodal
   spread. Every "located the bottleneck" claim built on means was an average over a mixture.
8. **Count calls by tensor NAME, not by shape.** Two attributions in a row were wrong because they were reasoned from
   read call sites. The name census (`CALLSITE CENSUS` in inkling_gen.c) settled it in one run.

## Where things actually are (Inkling-2-Mini: d=2304, 24 physical layers, vocab 201024, top-8 of 128)
- Dense shapes seen: 2304→3072, 3072→2304, 2304→1024, 2304→384. **No 2304→201024** — the LM head is on neither
  `in2_matvec_nt` nor `in2_matvec_quant`. Where it runs on the KV path is still unknown.
- `blk.0.attn_q.weight`: 12 calls, 16,363 us/call = 24.4% of entry-point time, vs ~400 us for the same shape in
  layers 7–13 — it is the first tensor touched each run, so it pays the cold page-in.
- Call-volume sanity: 12-token KV run shows `nt=4144, quant=8748`; a 1-token full-recompute run shows `quant=1`.
  These are different code paths — do not profile decode on the full-recompute path.

## Editing pitfalls in this repo
A multi-line `/* */` comment or a blank line inside a backslash-continued macro **silently ends the macro**; the
following lines compile at file scope and report `'IL' undeclared` / `'_bs' undeclared`. It looks like a scope bug and
is a continuation break.

## Measurement protocol
ABBA ordering (pairwise interleaving gave +1.4% then -0.7% for the same change). Single non-overlapping span per
invocation. For caching questions use `GetProcessIoCounters` (READIO bytes) and `PageFaultCount`, never tok/s alone —
tok/s conflates cache state with everything else, and Windows offers no drop_caches to control it.
