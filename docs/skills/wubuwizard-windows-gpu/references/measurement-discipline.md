# Measurement discipline + measured state of GPU offload (wubuwizard, RTX 4050 laptop)

## Rule: decode speed claims need >=5 INTERLEAVED reps and the MEDIAN
This box drifts +/-5% run to run — the same CPU baseline measured **3903 ms and 4102 ms** minutes apart.

- Interleave the configs inside ONE loop (`for i in 1..5; c=$(cpu); g=$(gpu); done`), then take medians.
- Never compare two timings taken at different times, and never announce a win from a single run.
- Concrete miss: a single run showed GPU_DENSE 3885 ms vs CPU 4102 ms (-5.3%) and looked like a win. Interleaved x5
  medians gave CPU 3969 ms vs all-GPU-lanes 3918 ms = **-1.3%, i.e. noise**. The "win" was drift.
- Always assert token identity (gate 15/15) in the same run, so a speed number can never hide a wrong result.

## Measured state: GPU offload is NOT the lever for this engine on this box

| lever | measured |
|---|---|
| dense f16 resident lane (matvec / M-batch) | ~1% decode; 1-4.6% on 120-128 token prefill |
| M-token GEMM (whole prompt in one cuBLAS call) | correct (IDS identical), same 1-4.6% |
| GPU MoE batch (`IN2_GPU_MOE`) | neutral to WORSE (4112/4214 vs 3904) |
| resident quant tier | engages only **ty=8 (Q8_0)**; ty=12/14 refused (rc=-1/-99) |
| all lanes together | **-1.3% (noise)** |
| LM head | **6-7 ms/token** — already one f16 GPU call, NOT the bottleneck |

Earlier claim "~187 ms/token unattributed = CPU head" was WRONG and is retracted. `IN2_TIME` shows
`embed+layers = 162-198 ms/token`, head 6-7 ms.

## Where the time actually is
Per-type CPU seconds over 15 forwards (3 prefill + 12 decode), with MAC counts:

```
ty=16  1.189 s  1783 calls  10101.9 M
ty=17  0.800 s  1675 calls   9507.4 M
ty=42  0.751 s  3478 calls   9810.0 M
ty=22  0.634 s   747 calls   4161.8 M
ty=19  0.592 s   855 calls   4751.0 M
ty=40  0.477 s  1583 calls   4459.1 M
ty=8   0.005 s    84 calls     74.3 M
ty=12/14 0.001 s each
```

The six expert types are 4.44 s and ~42.8 GMAC (~85.6 GFLOP) -> **~19 GFLOPS effective**.

Thread scaling (12 tokens): threads=1 6655/6549 ms, 2 5284, 4 4359, 8 4011/3985, 12 4019.
6655/4011 = **1.66x at 8 threads** => serial fraction ~0.55. Phase comparison 1t vs 8t: only the expert block scales
(0.658 -> 0.232 s, 2.8x); q / kv+conv / attention / mlp+moe are FLAT and gate+wo gets worse (0.056 -> 0.086).

## Conclusion / next lever
The expert matvec is both the dominant cost and the worst-parallelised part (19 GFLOPS, 1.77x of 8x). Work the
expert kernel — fused dequant->dot so quantised bytes are read once, and a larger unit of work per OpenMP region
(1783 tiny per-expert calls) — not more residency or more GPU lanes.

## Env knobs used for this profiling
`IN2_PERF` (PHASE + TIMING), `IN2_TIME` (per-forward HEAD vs embed+layers), `IN2_TIMETY` (per-type dump at exit;
`in2_ty_*` now accumulates across the run instead of being cleared at end-of-forward), `IN2_THREADS`,
`IN2_GPU_F16`, `IN2_GPU_DENSE`, `IN2_GPU_EXPS`, `IN2_GPU_MOE`, `IN2_F16_STATS`, `IN2_GPU_TRACE`.
