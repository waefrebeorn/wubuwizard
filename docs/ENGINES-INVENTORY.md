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
