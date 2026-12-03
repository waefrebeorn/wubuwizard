#!/usr/bin/env bash
# Build the CUDA offload library for the hosted engine on Linux.
#
# The lane was written against a Windows build and loaded with LoadLibraryA inside `#ifdef _WIN32`, so on Linux every
# IN2_GPU_* switch was dead code no matter what the hardware did. src/wubu_gpu.c now shims LoadLibraryA/GetProcAddress
# onto dlopen/dlsym, and this script produces the library it looks for.
#
# -arch=compute_80 + -code=compute_80: nvcc 12.0 predates sm_120 (RTX 50-series), so the build emits PTX and the
# installed driver JITs it. Measured on this box: a copy kernel reaches 262 GB/s that way, 5.4x the CPU's DRAM rate,
# which is why the lane is worth having even without native SASS.
#
# Usage:  bash tools/build_cuda_linux.sh [out.so]
#         WUBU_CUDA_DLL=lib/libwubu_cuda.so IN2_GPU_Q=1 ./gen_fast ...
set -eu
cd "$(dirname "$0")/.."

OUT="${1:-lib/libwubu_cuda.so}"
NVCC="${NVCC:-nvcc}"
ARCH="${CUDA_ARCH:-compute_80}"
# nvcc wants a VIRTUAL arch for -arch and a real one for -code. Accept "sm_120" and split it, so the arch can be selected
# from the command line without knowing that distinction (measured: -arch=sm_120 is a fatal nvcc error).
ARCHNOM="${ARCHNOM:-}"   # set -u: this stays unset when ARCH is a compute_* default, which killed the build at line 42
[[ "$ARCH" == sm_* ]] && ARCHNOM="${ARCH#sm_}"
[[ "$ARCH" == sm_* ]] && ARCH="compute_${ARCHNOM}" && ARCHCODE="sm_${ARCHNOM}"

SRCS=(
  src/wubu_cuda_bridge.cu
  src/wubu_cuda_quant.cu
  src/wubu_cuda_iq2.cu
  src/wubu_cuda_q2_0.cu
  src/wubu_cuda_nvfp4.cu
  src/wubu_cuda_pool.cu     # the resident per-type matvecs the engine binds by name (q8/q6k/iq2/iq4xs/q2k/q4k/q5k)
  src/wubu_cuda_attn_ops.cu  # rope_kernel + wubu_cuda_attn_dev, referenced by the quant/bridge objects
  src/wubu_cuda_gemm.cu     # the GGUF-layout cuBLAS GEMM (was in cuda_kernels.cu, never linked)
)

mkdir -p "$(dirname "$OUT")"
echo "[cuda] $($NVCC --version | tail -2 | head -1)"
# A toolkit that predates the target arch does not fail here -- it fails at the first launch, or worse, silently falls back to
# a JIT for an older virtual arch. Gate it: sm_100+ needs CUDA 12.9+, and this box has 13.5 for the 5050.
# Resolve the toolkit BEFORE nvcc is first used. The previous order set NVCC from PATH first, so a 12.0 nvcc on PATH silently
# won over the 13.5 root and sm_120 died at the version gate below -- which is how the default build produced a library that
# loaded and then segfaulted (undefined cudaGetDeviceProperties_v2). Toolkit root first, explicit NVCC env honoured.
_NVCC_ENV="${NVCC:-}"
if [ -z "${CUDA_HOME:-}" ]; then
    for _c in /usr/local/cuda-13.5 /usr/local/cuda-13 /usr/local/cuda; do
        [ -x "$_c/bin/nvcc" ] && CUDA_HOME="$_c" && break
    done
fi
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
# Line 18 defaults NVCC to the bare word "nvcc", so a non-empty NVCC does NOT mean the caller chose one. Treat that sentinel as
# "whatever is on PATH" and prefer the resolved toolkit root, which is the only place a new enough nvcc is guaranteed to live.
if [ -n "$_NVCC_ENV" ] && [ "$_NVCC_ENV" != "nvcc" ] && [ -x "$_NVCC_ENV" ]; then NVCC="$_NVCC_ENV"; else NVCC="$CUDA_HOME/bin/nvcc"; fi
NVCC_MAJ=$("$NVCC" --version | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1/p' | head -1)
NVCC_MIN=$("$NVCC" --version | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\2/p' | head -1)
if [[ -n "$NVCC_MAJ" && "${ARCHNOM:-0}" -ge 100 ]]; then
    if (( NVCC_MAJ < 12 || (NVCC_MAJ == 12 && NVCC_MIN < 9) )); then
        echo "[cuda] NVCC_TOO_OLD: $NVCC is release $NVCC_MAJ.$NVCC_MIN but sm_${ARCHNOM} needs 12.9+ (use CUDA_HOME=/usr/local/cuda-13.5 NVCC=/usr/local/cuda-13.5/bin/nvcc)" >&2
        exit 1
    fi
fi
echo "[cuda] arch=$ARCH  out=$OUT"

# -Xcompiler -fPIC is required for a shared object; keeping -O3 because the kernels are memory-bound and the unroll
# matters more than compile time here.
# Link against an EXPLICIT runtime and name it in the rpath. Without this the .so picks up whichever libcudart the loader
# finds while the harness dlopens another, and two CUDA runtimes in one process fail at launch with a bare error code
# (An earlier session measured every kernel returning rc=-9 from a 13.5/sm_120 build and defaulted to PTX because of it. Re-measured
# 2026-12-03: `CUDA_HOME=/usr/local/cuda-13.5 NVCC=.../nvcc CUDA_ARCH=sm_120` builds 1,133,712 bytes and runs -- the engine's card lane
# returns the golden IDS and tools/q2_multi_scan reports badrows=0. The same code built by the *default* path below produced 1,649,456
# bytes that loads and then SIGSEGVs (undefined cudaGetDeviceProperties_v2 behind an unchecked weak pointer). So: pick the toolkit
# explicitly, never inherit whichever /usr/local/cuda happens to point at.)
"$NVCC" -shared -Xcompiler -fPIC -arch="$ARCH" -code="${ARCHCODE:-$ARCH}" -O3 -Iinclude -Isrc "${SRCS[@]}" \
    -L"$CUDA_HOME/lib64" -lcublas -lcudart -Xlinker -rpath -Xlinker "$CUDA_HOME/lib64" -o "$OUT"

echo "[cuda] built $OUT ($(stat -c %s "$OUT") bytes)"
echo "[cuda] exported wubu_cuda_* symbols: $(nm -D "$OUT" | grep -c ' T wubu_cuda_' || true)"
# The real smoke test is the engine itself, because the ABI is a table of function pointers, not a header:
#   WUBU_CUDA_DLL=$PWD/$OUT IN2_GPU_TRACE=1 ./gen_fast 2 371 151451 149879
