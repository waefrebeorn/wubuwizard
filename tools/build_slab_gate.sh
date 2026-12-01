#!/usr/bin/env bash
# build_slab_gate.sh -- build tools/slab_gpu_gate.c: one expert slab through the CPU path and the
# resident IQ2_XXS GPU lane, with the relative error of every expert printed.
#
# WHY A SCRIPT: the build is two compilers and an arch decision, and both halves are easy to get
# subtly wrong:
#
#   nvcc must embed PTX, not just sm_80 SASS. This card is sm_120 and CUDA 12.0 has no sm_120 target,
#   so `-arch=compute_80 -code=sm_80` produces an object the driver cannot load: the kernel launch
#   fails and the lane returns -9 (its cudaGetLastError branch). It looks exactly like a broken kernel
#   and it is a broken build. `-gencode arch=compute_80,code=compute_80` embeds PTX and the driver
#   JITs it for sm_120 -- which is how every other GPU tool in this tree is built.
#
#   The engine sources must be compiled with -march=native: the AVX2 kernels are #ifdef'd, and a build
#   without them measures a different engine (and fails to link the _vd symbols).
#
# usage: bash tools/build_slab_gate.sh            -> build/slab_gpu_gate
set -euo pipefail
cd "$(dirname "$0")/.."

OBJ=${OBJ:-build/wubu_cuda_iq2.o}
OUT=${OUT:-build/slab_gpu_gate}

nvcc -c -O3 -std=c++14 -gencode arch=compute_80,code=compute_80 \
     -o "$OBJ" src/wubu_cuda_iq2.cu -I include

# The source list lives in tools/build_gen_linux.sh; read it from there rather than copying it, so a
# new engine file cannot end up in one build and not the other.
SRCS=$(python3 - <<'PY'
import pathlib
lines = pathlib.Path('tools/build_gen_linux.sh').read_text().splitlines()
out, on = [], False
for ln in lines:
    if ln.strip().startswith('SRCS=('):
        on = True
        continue
    if on:
        if ln.strip() == ')':
            break
        c = ln.split('#')[0].strip()
        if c:
            out.append(c)
print(' '.join(out))
PY
)

gcc -O3 -std=c11 -march=native -funroll-loops -ftree-vectorize -fopenmp \
    -D_POSIX_C_SOURCE=200809L -D_DEFAULT_SOURCE -I include -I llama \
    -o "$OUT" tools/slab_gpu_gate.c $SRCS "$OBJ" -lcudart -lstdc++ -lm

echo "built $OUT"
echo "run: OMP_NUM_THREADS=8 $OUT <model.gguf> [layer] [iters]"
