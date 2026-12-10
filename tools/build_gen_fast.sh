#!/usr/bin/env bash
# Build gen_fast.exe -- the Inkling-2-Mini CPU engine runner.
#
# Single gcc invocation on purpose: this is the iteration build used to chase the engine against llama.cpp's
# eval-callback dump, and a build-system round trip costs more than it saves while that work is in flight.
#
# Requires a mingw64 gcc with OpenMP (WinLibs works) and an upstream ggml checkout for the kernel headers:
#   UP=/c/Users/eman5/WuBu/research/upstream-ggml
set -euo pipefail

UP="${UP:-C:/Users/eman5/WuBu/research/upstream-ggml}"
OUT="${OUT:-gen_fast.exe}"
# Extra flags for experiments (e.g. EXTRA="-march=znver4"). Keep the canonical line flag-for-flag reproducible: an
# experiment writes a different OUT and never edits this file.
EXTRA="${EXTRA:-}"
cd "$(dirname "$0")/.."

# -O3, measured on the target box (Ryzen 5 8645HS, 6C/12T): 16-token decode 3.27 -> 3.45 tok/s, three interleaved
# reps each, and token-for-token parity unchanged (34/34 on the three oracle prompts). -march=znver4 on top adds ~1%
# and costs a portable binary, because the hot kernels are hand-written AVX2 selected by target("avx2,fma,f16c")
# attributes and never see this flag; pass EXTRA="-march=znver4" to try it locally.
gcc -O3 -std=c11 -D_POSIX_C_SOURCE=200809L -D_DEFAULT_SOURCE -fopenmp $EXTRA \
  -I include -I include/win32 -I "$UP/ggml/src" -I "$UP/ggml/include" \
  -DWUBU_BUILD_WIN -include wubu_win.h \
  -o "$OUT" \
  tools/inkling_gen.c \
  legacy/inkling2-cpu/wubu_inkling2_meta.c \
  legacy/inkling2-cpu/wubu_inkling2_load.c \
  legacy/inkling2-cpu/wubu_inkling2_fwd.c \
  legacy/inkling2-cpu/in2_probe.c \
  legacy/inkling2-cpu/in2_attn.c \
  legacy/inkling2-cpu/in2_quant.c \
  legacy/inkling2-cpu/in2_moe.c \
  legacy/inkling2-cpu/in2_lane.c \
  legacy/inkling2-cpu/in2_dn.c \
  legacy/inkling2-cpu/in2_sliding.c \
  legacy/inkling2-cpu/in2_layer.c \
  legacy/inkling2-cpu/in2_phase.c \
  legacy/inkling2-cpu/in2_init.c \
  legacy/inkling2-cpu/in2_tensor.c \
  legacy/inkling2-cpu/in2_state.c \
  src/quant/wubu_q8_dot.c \
  legacy/inkling2-cpu/wubu_inkling2_fullseq.c \
  legacy/inkling2-cpu/wubu_inkling2_model.c \
  legacy/inkling2-cpu/wubu_inkling2_kv.c      # cache layout + f32/q8/tq tiers; decode row is per-thread
  legacy/inkling2-cpu/wubu_inkling2_kv_half.c # IEEE half codec for the f16 tier
  legacy/inkling2-cpu/wubu_inkling2_mem.c     # allocator contract: bump arena + A/B switch
  legacy/inkling2-cpu/wubu_inkling2_w16.c     # f16 weight staging: half the bytes for matrices decode streams \
  src/kv/wubu_kv_q8.c \
  src/wubu_tqvec.c \
  src/gemm/wubu_gemm_tandem.c \
  src/wubu_gguf_tokenizer.c \
  src/wubu_tokenizer.c \
  src/wubu_spawn.c \
  src/wubu_spawn_win.c \
  src/quant/gguf_reader.c \
  src/wubu_win.c \
  src/quant/wubu_dequant_fp4.c \
  src/quant/wubu_iq_c11.c \
  src/quant/wubu_act_quant.c \
  -static -lm

echo "built $OUT"
