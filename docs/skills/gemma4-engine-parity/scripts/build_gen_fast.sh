#!/usr/bin/env bash
# Build gen_fast.exe -- the Inkling-2-Mini CPU engine runner (single gcc invocation).
#
# The source set is not guessable from `ls src`: the GGUF tokenizer drags in its subprocess fallback
# (wubu_spawn + wubu_spawn_win), so a link line missing them fails with undefined references to symbols the
# engine itself never calls. Keep this file in step with any new translation unit.
#
# UP points at an upstream ggml checkout (only its headers are used).
#
# OUT and EXTRA are experiment hooks on purpose: a flag trial must write a DIFFERENT binary and never edit this
# file, so the canonical line stays flag-for-flag reproducible. Example:
#   OUT=gen_zn.exe EXTRA="-march=znver4" bash scripts/build_gen_fast.sh
# Note the default line defines no __AVX2__/__FMA__ at all (baseline x86-64); the IQ kernels still use AVX2 via
# per-function target("avx2,fma,f16c") attributes. Check with: gcc -dM -E <empty.c> | grep -E "__AVX2__|__FMA__"
set -euo pipefail

UP="${UP:-C:/Users/eman5/WuBu/research/upstream-ggml}"
OUT="${OUT:-gen_fast.exe}"
EXTRA="${EXTRA:-}"
cd "$(dirname "$0")/.."

gcc -O2 -std=c11 -fopenmp $EXTRA \
  -I include -I include/win32 -I "$UP/ggml/src" -I "$UP/ggml/include" \
  -DWUBU_BUILD_WIN -include wubu_win.h \
  -o "$OUT" \
  tools/inkling_gen.c \
  src/wubu_inkling2_meta.c \
  src/wubu_inkling2_load.c \
  src/wubu_inkling2_fwd.c \
  src/wubu_inkling2_fullseq.c \
  src/wubu_inkling2_model.c \
  src/wubu_inkling2_kv.c \
  src/wubu_gguf_tokenizer.c \
  src/wubu_tokenizer.c \
  src/wubu_spawn.c \
  src/wubu_spawn_win.c \
  src/gguf_reader.c \
  src/wubu_win.c \
  src/wubu_dequant_fp4.c \
  src/wubu_iq_c11.c \
  src/wubu_act_quant.c \
  -static -lm

echo "built $OUT"
