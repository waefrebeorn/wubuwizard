# Inkling 2 Mini on one RTX 5090 — the Platform Q recipe, and what of it applies here

Harvested 2026-12-01 from
[platform-q-ai/inkling-mini-5090](https://github.com/platform-q-ai/inkling-mini-5090) (Apache-2.0, 4 commits, tree
`5a95765`), announced as "Inkling 2 Mini RTX 5090 Recipe V2" by
[@SW_Quigley](https://x.com/SW_Quigley/status/2127494999868928144) on 2026-11-30. Model:
[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) — the same 26B looped-MoE this
engine runs, here as UD-IQ2_XXS.

This is a **vLLM patch set** (62 numbered patches applied at image build). We do not take its code — it is Triton and
CUDA on top of vLLM, and this tree is C11 with its own kernels. What transfers is the precision layout, the decode
technique list, the thresholds, and above all the **way it justifies a lossy change**.

## Their measured numbers (RTX 5090 32 GB, CUDA 13, temp 1.0, DFlash 2 drafter, 7 drafts)

| | before (DSpark) | now (DFlash 2) |
|---|---|---|
| 4 agents, ~10k ctx each, total tok/s (warm) | 914 ± 21 | **1,041 ± 23** |
| 4 agents, ~90k ctx each, total tok/s (warm) | ~655 | **~800** |
| 1 agent, ~10k ctx, tok/s | 399 ± 25 | **504 ± 25** |
| short prompts (1 stream): code / JSON / prose | 340 / 380 / 250 | **426 / 489 / 363** |
| prefill, 60k-token prompt | — | ~11k tok/s |
| KV pool / max context | 423k | **474k / 344k tokens** |
| accuracy: next-token agreement vs f64 reference | — | **95.7%** (reference self-agreement 96.4%) |

Memory freed by moving dense layers to FP8 is what buys the KV pool (423k → 474k tokens). The accuracy cost of FP8
*prefill* is 95.7% vs 96.5% for decode-only changes; keeping BF16 prefill gives 96.1% and costs ~115k tokens of pool.

## Precision layout (the target shape)

| part | precision |
|---|---|
| routed MoE experts | NVFP4 as shipped; **layers 20–23 MXFP8** |
| attention projections (24 layers, qkv + out) | FP8 E4M3 weights, per-row scales; prefill activations FP8 per token, **decode activations BF16** |
| LM head | FP8 E4M3 |
| drafter linears + context K/V | FP8 E4M3 |
| drafter candidate head | 4-bit, **one BF16 scale per 128 weights** |
| embeddings, router, loop gates, norms, short convs | BF16 |
| KV cache | **FP8** (drafter's own cache BF16) |

Two asymmetries worth remembering: decode activations stay BF16 while prefill activations go FP8 (decode is
memory-bound, prefill is compute-bound), and the short convolutions stay BF16 — they are tiny and their inputs are not
well-scaled for a per-tensor FP8.

## Their decode technique list, mapped to this tree

| their patch family | what it does | our module / state |
|---|---|---|
| 05, 09, 17, 43 `*_pdl` | programmatic dependent launch: chain kernel N+1 while N drains, weights loaded before the wait | not modelled — our `IN2_GPU_Q` path launches serially |
| 10, 20 `multi_segment_gemv` | several projections in ONE launch | **actionable**: q/k/v are three launches per layer today |
| 06, 12, 18, 22, 24 MoE tiles/triggers/route tiles/maxk | tiled expert GEMM, per-expert launch triggers | `wubu_moe.c`, `wubu_seqmoe.c`, `wubu_expert_*.c` |
| 13, 14 split-KV local attention + exact combine | split KV, combine exactly in f32 | `wubu_gqa_index.c`, attention path |
| 03 draft vocab 16,384 | drafter scores only a 16k subset (`build/data/draft-vocab-16384.txt`) | `wubu_dflash.c` — our drafter scores the full vocab |
| 61 adaptive verification thresholds | accept threshold 0.1 at 1–2 streams, up to 0.2 at 4 | `wubu_sq_agreement.c`, `wubu_relaxed_verify.c`, `wubu_two_level_verify.c` — no batch-size policy |
| 41 head softcap, 42 gain/forget, 47 anchor mix | attention-sink / gating numerics specific to this model | `wubu_swa_reclaim.c`, `wubu_attn_*` — unverified |
| 52–62 DFlash 2 drafter | 5 layers, 7 drafts, FP8, fused norms/RoPE/conv/cache writes; adaptive av threshold | `wubu_dflash.c`, `wubu_spec_*.c` |
| `e22_gate.cu` + `patch_gate.py` | byte-identical output gate over the patched engine | our `oracle_diff` parity gate |
| `think_nudge/` | reasoning-effort profiles (`low` 0.2 / `medium` 0.7 / `high` 0.99) + a thinking-budget logits processor | `wubu_ttc_budget.c`, `wubu_goal*.c` — no effort profile |

## What we take, in order

1. **Agreement as a gate metric, not max|d|** (taken now). Their accuracy claim is "next token matches the
   full-precision reference 95.7% of the time, and the reference agrees with itself 96.4%" — a bound on where the
   ceiling is. `max|d| ≤ 1e-4` says nothing about whether a token would have changed, so it cannot license an
   approximation. `tools/oracle_diff.c` now prints, per position, the reference top-1 probability, the **rank** of the
   reference's choice in our distribution, and **KL(reference ‖ engine)**, plus a summary line of agreement count, mean
   KL and the weakest margin among the agreed positions.
2. **Batch-size-dependent verification threshold** (their 0.1 → 0.2). Cheap to implement and measurable with the gate
   above: at 4 streams a wrong accept costs less than a missed accept.
3. **Multi-segment GEMV**: one launch for q/k/v instead of three. This is the single biggest structural difference in the
   decode path — we measured `gu 64.9%` of decode time in weight-MACs, and per-launch overhead is unmeasured.
4. **FP8 KV cache** — the largest single memory win (474k → 344k context headroom). Only attempt after (1) lands, so the
   damage is measurable rather than argued.

## What we do not take

No patch, no Triton kernel, no vLLM file. Per the standing rule: a fork is not a slerm — these ideas get reimplemented in
C11 with our own gate, or they do not land.

## Measured here, today (the gap this document exists to close)

Same model, our C11 engine, 12-token greedy decode of prompt `371 151451 149879`, `OMP_NUM_THREADS=8`:

| path | tokens | wall | tok/s |
|---|---|---|---|
| CPU (no GPU lanes) | 12 | 5.7 s | **2.10** |
| `IN2_GPU_Q=1` (CUDA matvec) | 12 | 3.5 s | **3.45** |

Both produce the **same 15 ids**, so the GPU lane is still bit-identical — 1.64× for free. Against their 504 tok/s
single-stream on a 5090 that is a **146× gap**, and against their 4-agent 1,041 tok/s it is far worse. Two caveats before
anyone quotes that ratio: they serve batched multi-stream traffic with speculative decoding on a 32 GB 5090, and we run a
7.90 GiB IQ2_XXS on 8 CPU threads. The comparison is not like for like — but it is the honest shape of the work left, and
it is now measured by one command (`./gen_fast 12 371 151451 149879` prints `TIMING: ... tok/s`).

The token golden is a **regression lock**, not a correctness claim: the previous line came from the Windows box and
contradicted the f64 oracle at position 2 (oracle and engine both say `220`, the old golden said `149876`). It was
recaptured with its model sha256 and the KV/full-recompute agreement recorded in `tools/oracle_gate.sh` itself.


`oracle_diff` now reports, per position, the reference top-1 probability, the **rank** of the reference's choice in our
distribution, and KL(reference ‖ engine), with a summary line:

```
PARITY pos 0 max|d|=4.616e-06 mean|d|=1.182e-06 KL=8.07e-13 p1=0.127 rank=0 argmax eng=220 oracle=220 MATCH
PARITY pos 1 max|d|=4.675e-06 mean|d|=7.742e-07 KL=6.45e-13 p1=0.177 rank=0 argmax eng=152652 oracle=152652 MATCH
PARITY pos 2 max|d|=4.550e-06 mean|d|=8.525e-07 KL=5.69e-13 p1=0.212 rank=0 argmax eng=220 oracle=220 MATCH
SUMMARY agreement 3/3  mean KL=6.74e-13  reference top-1 p: min=0.127
```

The digits that must not move did not move (`4.616 / 4.675 / 4.550e-06`). Proved the new columns can go red by
lowering the oracle's own choice at position 0 in a copy of the dump:

```
PARITY pos 0 ... KL=2.53e-01 p1=0.127 rank=1 argmax eng=150058 oracle=220 MISMATCH
SUMMARY agreement 2/3  mean KL=8.42e-02      (exit 1)
```

`rank=1` is the useful part: it says the engine was exactly one choice away, not "something broke".

**The caveat this exposed, which their framing hides:** at these three positions the reference's own top-1 probability
is only 0.127 / 0.177 / 0.212. On a distribution that flat, agreement is nearly free — a 3/3 on flat positions is not
evidence that an approximation is safe, and a disagreement there is not evidence that it is broken. Agreement is only a
decision metric at **confident** positions (`p1` high, as in code or JSON output). Their 95.7% is measured over ~11,000
positions including a 57k-token code prompt; three low-confidence positions are not the same measurement, and this gate
must report `p1` beside every count or the count will be read as stronger than it is.

## Where the time actually goes (measured, 2026-12-01)

Roofline first, so "memory-bound" is a measurement: `tools/bw_probe.c` streams 1.5 GiB and sums it.

| threads | read GB/s | copy GB/s |
|---|---|---|
| 1 | 6.0 | 9.7 |
| 8 | 29.1 | 48.6 |
| 16 | 43.3 | 60.6 |

7.90 GiB / 29.1 GB/s = 0.292 s per token if decode were a straight stream of the whole model at 8 threads, which is
exactly the 0.29 s/token we measured. That looked like proof of memory-boundedness. **It was a coincidence.**

The test that refuted it: 16 threads must give ~5 tok/s if bandwidth-bound. Measured 2.31 / 1.94 / 2.11 tok/s at
8 / 16 / 24 threads -- thread count changed nothing, so the bottleneck was not bandwidth. Per-type accounting then
showed the absurdity directly: Q8_0 (the attention projections, 4.5% of the model's bytes) took 28% of the time at
0.78 GB/s, and Q6_K (1.2% of bytes) took 23% at 0.25 GB/s -- 37x and 116x below the roofline.

Root cause: every per-type branch of both quantised dispatchers ended in

    for (int o = 0; o < n_out; ++o) y[o] = in2_dot_<type>_f32(src + o * rb, x, n_in);

with **no `#pragma omp`**. Decode was single-threaded mod the few OpenMP regions elsewhere, so OMP_NUM_THREADS was
decorative. One shared driver, `in2_gemv_rows()`, now partitions the row loop. Each output row reads only X row i and
weight row o and writes its own slot of Y, so the partition is EXACT: the result is bit-identical at any thread count
(no reduction, no reordering of adds). The token gate proves it -- `GATE PASS: 15/15` before and after.

| | before | after |
|---|---|---|
| 1 thread | -- | 1.02 tok/s |
| 8 threads | 2.10 / 2.31 | **2.83 / 2.90 / 2.94** (median 2.90) |
| 16 threads | 1.94 | 1.89 |

+26% on 8 threads and 2.84x going from 1 to 8. 16 threads is *slower* than 8: on this laptop the row partition
oversubscribes into a power/thermal ceiling rather than a bandwidth one.

Measurement caveat learned here: the `PHASE`/`PHASE_TYPE` counters sum across threads, so after parallelisation
`ty8=0.501` does not mean 0.5 s of wall -- it is ~8 x 0.06 s. Reading a thread-summed counter as wall time makes a
fixed hotspot look unchanged. The `PARTS` block is comparable only against itself (thread-summed on both sides:
`gu=10.646 s` of expert work in 1.5 s of wall).

Next target, from the same instrument: of the expert work, `gu` (gate+up) is **69.6%** and `dn` (down) 27.6%. That is
where their multi-segment GEMV / PDL patches aim, and it is the only large block left.
