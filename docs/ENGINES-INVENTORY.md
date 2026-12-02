# Engines and tools on this box: what each one is, and what it measures

Written after the reference engine was finally run instead of assumed. Every number below was produced on this machine
(Mint 22.3, i7-class 24 logical CPUs: 8P+SMT 0-15, 8E 16-23), AC power, `performance` profile, model
`~/models/inkling-2-mini/Inkling-2-Mini-UD-IQ2_XXS.gguf` (7.89 GiB, 26.07 B params, 2.06 bpw).

## Inference engines

| engine | path | version | runs Inkling-2-Mini | decode (tg) | prefill (pp) |
|---|---|---|---|---|---|
| wubu_inkling2 (ours) | `~/wubuos/src/brain` | brain e81db1b5 | yes, oracle-exact 15/15 | **9.47 t/s** @8 thr | **14.8 t/s** (B=16) |
| llama.cpp | `~/opt/llama.cpp/build-ninja/bin` | `ba16f3f` | **yes, `inkling2_loop`** | **11.15 t/s** @8 | **46.20 t/s** @24 (pp128) |
| project-maya (upstream) | `~/opt/project-maya` | v1.1.89 tree | yes (its own pack) | not yet measured | not yet measured |

llama.cpp thread sweep on the same file, same box:

    t=8   pp64  43.42 t/s   tg16  11.15 t/s
    t=16  pp128 40.18 t/s   tg16   8.28 t/s
    t=24  pp128 46.20 t/s   tg16   7.35 t/s

**Decode peaks at 8 threads and prefill at 24.** Those are different budgets, and using one for both leaves performance on the
table. Our engine, same sweep at B=16: 67.47 ms/tok @8, 69.29 @16, 67.80 @24 -- i.e. **threads buy us nothing**, which says the
batched path is not thread-starved; it is re-reading weights per token.

## Measured gap, stated plainly

    decode   ours 105.6 ms/tok   llama.cpp  89.7 ms/tok    -> 1.18x
    prefill  ours  67.5 ms/tok   llama.cpp  21.6 ms/tok    -> 3.13x   (the real deficit)

Decode is within 18 % of a mature engine running the same quantisation. **Prefill is 3.1x behind**, and that is the number to
close, because prefill is what makes long context usable at all.

## Supporting libraries gathered for that work

| tool | path | what it gives | measured here |
|---|---|---|---|
| WuBuTiling | `~/WuBuTiling` | tiled AVX2 f32 GEMM + microkernel sweep | **109.27 GFLOPS** packed nt=128 kt=64 (1024^3); z-order neutral (0.99, 1.00) |
| wubu-f16-bits | `~/wubu-f16-bits` | header-only f16 bit ops | used for `IN2_KV_F16SIM`, gate 15/15 |
| WuBuHIVE | `~/WuBuHIVE` | `wb_hive`/`wb_pool`/`wb_frame`/`wb_tagheap` stable-pointer allocation | not yet wired |
| c11-reference-porting | `~/c11-reference-porting` | SKILL.md, port methodology | reference doc |

## Oracles and gates

- `tools/oracle_gate.sh` in `src/brain` -- 15/15 golden tokens. Builds and runs **its own** binary, so a green gate is a
  correctness oracle only, never a liveness check.
- `~/opt/project-maya/ref/inkling2.py` + `tools/parity/seam_cmp.py` -- the foreign oracle.
- `IN2_KV_F16SIM=1` -- f16 rounding of stored K/V, gate 15/15 (f16 KV is exact where q8 dies at token 4).

## Not inference engines (checked and set aside)

`~/opt/{h3d,Hunyuan3D-2,rembg,omarchy,slermes,reference,refos,b313,bmds,a64-binutils,...}` -- Python pipelines, toolchains,
reference OS images and archives. No LLM inference role for this task.

## Why prefill is 3.1x behind: the research says it exactly

Measured gap (`llama.cpp ba16f3f` vs us, same model, same box): prefill 21.6 ms/token vs 67.5 ms/token.

llama.cpp PR #27402 (bartowski1182, AVX2 prompt processing for IQ models) states the mechanism in one line: *"instead of
decoding each weight 512 times at batch 512, we decode 8 rows at a time into a cache-sized `int8` tile and run integer GEMM over
it"* -- reported ~2x on CPU MoE layers, more on dense, switching on at 8 columns (`GGML_IQP_MIN_BATCH_ID = 8` in
`ggml/src/ggml-cpu/iqp.h`).

That is precisely our defect, visible in our own kernel: `src/wubu_iq_c11.c` routes type 8 to

    rows_q8_0(nt, wp, row_bytes, n, act, out, r0, r1)   /* "ggml's own AVX2 dots, one per (row, token)" */

-- one decode of the weight block **per (row, token) pair**. At B=16 each weight block is decoded 16 times. llama.cpp decodes it
once into a panel and runs an integer GEMM across the 16 activations. Memory traffic is identical; the *dequantisation work* is
16x larger for us, and that is the 3.1x.

Independent corroboration that this is the right lever, not a guess:
- SYLEN report on a 16-core Zen 5: multi-column `{8,4,3,2}` AVX-512BW register tiling lifted prompt prefill **25.0 -> 44.36
  tok/s** (+77 %), with L1D 32 KB / L2 1 MB / L3 64 MB tiling -- the same panel/multi-column idea.
- llama.cpp PR #27861: keeping hot expert weights resident lifted prefill **17.4 -> 30.5 tok/s (+75 %)** and the gain grows with
  prompt length.

## The work this implies (ordered by measured value)

1. **Panel GEMM for the dense IQ types** (ty 8/14/19/22): for `nt >= 8`, dequantise 8 weight rows once into an int8 tile sized to
   L1, then integer-GEMM all `nt` activations against it. This is the 3.1x, and `in2_rows_q8_nt()` already exists as the call
   site shape it needs.
2. **Split the thread budget**: decode 8 threads (measured best: 11.15 t/s), prefill 24 (measured best: 46.20 t/s). Our engine
   currently uses one OMP setting for both and gains nothing from threads at B=16.
3. **f16 KV storage** (`_Float16` beside `kq`/`vq`): halves 1M-context RAM to ~34.5 GB at gate-exact fidelity, and halves the
   per-token KV read at depth.

Sources: llama.cpp PR #27402, PR #27861, issue #25859; SYLEN systems report (Zen 5 IQ2_XXS prefill tiling).
