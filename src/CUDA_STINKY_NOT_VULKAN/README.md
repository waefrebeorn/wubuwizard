# CUDA_STINKY_NOT_VULKAN — quarantined CUDA lane (2026-12-06)

**Rule: nothing in the shipping binary (`inkling_gen`) may call code from this
folder. `make cuda_stinky_gate` proves it** (no defined `wubu_cuda*`/`in2_f16_dispatch*`
symbols in the binary). Vulkan (`src/wubu_vk_lane.c`, `shaders/*.comp`) is the GPU
lane; CPU is the oracle. CUDA was the previous GPU lane and lost: the kernels here
and in `src/*.cu` predate the Vulkan lane's residency design, and maintaining two
GPU stacks with different numerics is how token streams diverge silently.

## What lives here

- `in2_cuda_sidecar.c` — the dlopen handle owner (`wubu_cuda_mod/proc/handle`) and
  the f16 sidecar dispatch (`in2_f16_lookup/dispatch/dispatch_m`) that fed CUDA
  kernels from a runtime-loaded library. Moved here 2026-12-06; the forward now
  carries decline-only shims of the same names (every entry declines, exactly as
  when no `IN2_CUDA_DLL` library was named).
- The `src/*.cu` kernels are **not** in this folder yet: they still feed bench and
  test targets (`test_gpu`, `gen_text`, …) that measure against them. Each moves
  here (or is deleted with its target) only when its Vulkan replacement carries
  the same gate. Until then: no new CUDA work, and nothing in `inkling_gen` may
  reach it.
- `docs/CUDA-STINKY.md` has the full census (who calls what, Vulkan status).

## Why a folder and not deletion

Nothing is deleted in this tree. The code stays readable and buildable standalone
(`gcc -c` on the file with `-Iinclude -Isrc`), it just stops being part of the
product. If a kernel here is ever proven needed again, it returns the way the CPU
audit code is allowed to: as a measured reference, never as a silent fallback.
