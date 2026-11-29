#!/bin/bash
# build_gen_linux.sh -- the Linux lane of the Inkling-2 CPU engine runner.
#
# Why this exists: tools/build_gen_fast.sh is a Windows-targeted build. It compiles on Linux only by
# accident, because the tree carries shims for the POSIX headers mingw lacks -- `-I include/win32` puts a
# sys/mman.h that defines PROT_READ, MAP_PRIVATE or the MADV constants to none at all in front of glibc's.
# A POSIX mapping therefore cannot be built through that lane: the shim shadows the real header.
#
# This lane is the same sources, the same optimisation level, and no Windows: no -DWUBU_BUILD_WIN, no
# -include wubu_win.h, no include/win32, no wubu_win.c/wubu_spawn_win.c. The platform feature level is
# declared here, once, rather than in any module -- the same rule the WuBuOS egojar applies to its shelf.
#
# usage: bash tools/build_gen_linux.sh [out]        (default out: gen_fast)
set -euo pipefail
cd "$(dirname "$0")/.."

OUT="${1:-${OUT:-gen_fast}}"
EXTRA="${EXTRA:-}"

gcc -O3 -std=c11 -D_POSIX_C_SOURCE=200809L -D_DEFAULT_SOURCE -fopenmp $EXTRA \
  -I include -I llama \
  -o "$OUT" \
  tools/inkling_gen.c \
  src/wubu_inkling2_meta.c \
  src/wubu_inkling2_load.c \
  src/wubu_inkling2_fwd.c \
  src/wubu_inkling2_fullseq.c \
  src/wubu_inkling2_model.c \
  src/wubu_inkling2_kv.c \
  src/wubu_kv_q8.c \
  src/wubu_tqvec.c \
  src/wubu_gguf_tokenizer.c \
  src/wubu_tokenizer.c \
  src/wubu_spawn.c \
  src/gguf_reader.c \
  src/wubu_dequant_fp4.c \
  src/wubu_iq_c11.c \
  src/wubu_act_quant.c \
  -lm

echo "built $OUT (linux lane)"
