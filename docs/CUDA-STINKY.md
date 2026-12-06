# CUDA census — what is stinky and what replaced it (2026-12-06)

User PSA: **CUDA is stinky. Vulkan is the GPU lane.** This page is the map so the
quarantine stays honest: what CUDA code exists, who reaches it, and the Vulkan
status of each piece.

## The rule

- `inkling_gen` (the shipping engine) links **no CUDA code**. `make cuda_stinky_gate`
  proves it from the binary's defined symbols. The dlopen sidecar that used to
  reach a CUDA library by name (`IN2_CUDA_DLL`) now moves in
  `src/CUDA_STINKY_NOT_VULKAN/`; the forward carries decline-only shims.
- New GPU work lands in the Vulkan lane (`src/wubu_vk_lane.c`, `shaders/*.comp`)
  or not at all. A CUDA kernel returns only with a measured reason and a gate.
- The `src/*.cu` kernels below still build bench/test targets that compare
  against them. They are not reachable from `inkling_gen`. Each retires into the
  stinky folder when its Vulkan replacement carries the same gate.

## Census

| CUDA piece | Reached from | Vulkan status |
|---|---|---|
| `in2_cuda_sidecar.c` (dlopen handle + f16 dispatch) | was `inkling_gen` | **Quarantined 2026-12-06.** f16 dense dispatch has `wubu_vk_gemm_f16` (IN2_GEMMF16); expert f16 sidecar has no Vulkan equivalent and now declines to CPU |
| `wubu_cuda_iq2.cu`, `wubu_cuda_nvfp4.cu`, `wubu_cuda_q2_0.cu` | dlopen'd `.so` via IN2_CUDA_DLL (bench paths) | Replaced by `wubu_vk_lane.c` + `shaders/nvfp4_group.comp` et al. DN down is oracle-exact on Vulkan (30-token gate) |
| `wubu_cuda_gemm.cu`, `gpu_quant_matmul*.cu`, `gpu_moe_kernel.cu` | test/bench targets | Vulkan grouped lane (`iq_group`/`q20_group_m`/`gemm_m`) is the shipping path |
| `flash_attn_q4_0*.cu`, `cuda_kernels.cu`, `gpu_ssm_recurrence.cu`, `poincare_attn.cu`, `kv_arena.cu`, `rotorquant.cu`, vision/attn ops | bench/test targets (`test_gpu`, `gen_text`) | No Vulkan equivalents yet for several; they stay bench-only until parity gates exist |
| `wubu_backend_cuda.c`, `wubu_cuda_bridge.cu`, `wubu_cuda_pool.cu`, `wubu_gpu_weight_cache.cu`, `wubu_model_gpu.cu` | older model/bench drivers | Superseded by the Vulkan residency cache in `wubu_vk_lane.c` |

## Why Vulkan won here

One residency design (stage once, resident, keyed by tensor offset), one
submission contract, and numerics we can gate token-for-token against the CPU
oracle. The CUDA stack had its own staging, its own quantisation choices, and
its own silent divergences (the DN lane's Q8_K-vs-Q8_0 activation mismatch was
found by comparing the two). Two GPU stacks × two arithmetics = streams that
disagree for reasons nobody logs. One lane, one arithmetic, receipts.
