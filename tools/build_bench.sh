#!/bin/bash
# build_bench.sh - build the 512k comprehensive benchmark (CPU + CUDA)
#
# Source discovery is a GLOB, not a hand-maintained list. The old fixed list silently lagged the tree and
# produced 41 undefined references, each one a file nobody remembered to add. The tree is the source of
# truth; a list of filenames is a bug generator.
#
# Paths derive from this script's own location so the tree can move. Overrides: BRAIN_ROOT, CC, NVCC.
set -euo pipefail

SRC_DIR="${BRAIN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
BUILD_DIR="$SRC_DIR/build"
TOOLS_DIR="$SRC_DIR/tools"
SRC="$SRC_DIR/src"
INC="$SRC_DIR/include"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

CC="${CC:-gcc}"
NVCC="${NVCC:-$CUDA_HOME/bin/nvcc}"
CFLAGS="-O3 -march=native -w -std=c11 -D_POSIX_C_SOURCE=200809L -D_DEFAULT_SOURCE -I$INC -I$SRC_DIR/llama"
NVCC_FLAGS="-O3 -std=c++17 -w -I$INC -I$SRC_DIR/llama -arch=native -DGPU_SUPPORT \
-DDEF_N_EXPERTS=256 -DDEF_N_ACTIVE_EXPTS=8 -DDEF_D_FF=512 -DDEF_SHARED_D_FF=512 -DDEF_D_MODEL=2048"
LDFLAGS="-pthread -fopenmp -L$CUDA_HOME/lib64 -L$CUDA_HOME/targets/x86_64-linux/lib -Wl,-rpath,$CUDA_HOME/lib64 \
-lcublas -lcudart -lcuda -lcurand -lstdc++ -lz -ljson-c -lm -ldl"

mkdir -p "$BUILD_DIR"
echo "Building 512k comprehensive benchmark"
echo "  src : $SRC"
echo "  out : $BUILD_DIR"
echo "  nvcc: $NVCC"

# ---- C sources: everything in src/ except files that own a main() -------------------------------
# Explicit skip list, each entry with its reason. A file is never excluded silently.
#   wubu_dims_stub.c -- test-only stub: it exists so the byte-budget test links WITHOUT the safetensors reader.
#                       safetensors_reader.c is the real implementation, and both in one binary is a duplicate.
#   wubu_dims_gpu_stub.c -- stub for wubu_dims_sync_gpu; wubu_dims_gpu.cu implements it for real, and both defining
#                          it is what the linker rejected.
#   quantized_matmul_fixed.c -- DUPLICATE of quantized_matmul.c: defines the same global symbol and calls the other
#                              file's static helper block_size_for_type. DELETED 2026-12-10 (REORG item 2 census:
#                              the only true duplicate definition in src/quant+src/gemm+legacy; its type coverage
#                              was a subset of the live file's).
#   kv_paged_attention.c -- uses prefix_entry_t 9x; the type exists in no header or source.
#   tile_manager.c / wubu_turboquant.c -- include/wubu_turboquant.h uses kv_tile_t and MAX_TILES, neither defined,
#                                          and lacks <stddef.h> for size_t. Module is unfinished.
#   wubu_gemma4_model.c  -- G4_PF_SLOTS undeclared: the prefetch-slot constant was never added.
#   wubu_gpu.c           -- accesses a member 'h' that its anonymous struct does not have.
#   wubu_mtp.c           -- conflicting prototypes for wubu_mtp_load (header vs definition disagree).
#   wubu_router_physics.c-- conflicting prototypes for wubu_moe_forward (same problem).
# These are recorded rather than fixed: each needs its own design decision (what the type or constant should be),
# and guessing a definition to make a build go green is how wrong behaviour ships. They are NOT needed by the bench
# or the inference path; the 563 other translation units compile.
skip_c=" wubu_dims_stub.c wubu_dims_gpu_stub.c kv_paged_attention.c tile_manager.c wubu_turboquant.c wubu_gemma4_model.c wubu_gpu.c wubu_mtp.c wubu_router_physics.c "
skip_cu=""   # CUDA files that do not compile, each needs a reason here when added
c_objs=(); skipped_main=()
for f in "$SRC"/*.c; do
    [ -e "$f" ] || continue
    base="$(basename "${f%.c}")"
    if grep -qE '^[[:space:]]*int[[:space:]]+main[[:space:]]*\(' "$f"; then
        skipped_main+=("$base"); continue
    fi
    case "$skip_c" in *" $base.c "*)
        echo "  skip (incomplete): $base.c"; continue;;
    esac
    "$CC" $CFLAGS -c "$f" -o "$BUILD_DIR/$base.o"
    c_objs+=("$BUILD_DIR/$base.o")
done
echo "  C   : ${#c_objs[@]} objects (own-main skipped: ${skipped_main[*]:-none})"

# ---- CUDA sources -------------------------------------------------------------------------------
# Failures are collected rather than fatal, so one run reports every unit that does not compile.
# Anything that fails is reported at the end and must be fixed or explicitly skip-listed.
cu_objs=(); cu_fail=()
for f in "$SRC"/*.cu; do
    [ -e "$f" ] || continue
    base="$(basename "${f%.cu}")"
    case " $skip_cu " in *" $base.cu "*)
        echo "  skip (incomplete): $base.cu"; continue;;
    esac
    if "$NVCC" $NVCC_FLAGS -c "$f" -o "$BUILD_DIR/$base.o" 2>"/tmp/cu_$base.err"; then
        cu_objs+=("$BUILD_DIR/$base.o")
    else
        cu_fail+=("$base: $(grep -m1 'error:' "/tmp/cu_$base.err" | cut -c1-110)")
    fi
done
echo "  CUDA: ${#cu_objs[@]} objects, ${#cu_fail[@]} failed"
for m in "${cu_fail[@]:-}"; do [ -n "$m" ] && echo "    FAIL $m"; done

# ---- the benchmark itself, then link ------------------------------------------------------------
"$CC" $CFLAGS -I"$CUDA_HOME/include" -c "$TOOLS_DIR/bench_512k_full.c" -o "$BUILD_DIR/bench_512k_full.o"

"$CC" -o "$BUILD_DIR/bench_512k_full" \
    "$BUILD_DIR/bench_512k_full.o" "${c_objs[@]}" "${cu_objs[@]}" $LDFLAGS

echo "OK: $BUILD_DIR/bench_512k_full"
echo "Usage: $BUILD_DIR/bench_512k_full <model_path> [ctx_len] [trials] [bench_type]"
echo "  bench_type: 0=NIAH 1=RULER 2=LongCode 3=AgentLong 4=LongBench-v2 5=MIR 6=ALL"
