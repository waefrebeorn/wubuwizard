#!/bin/bash
# build_gen_linux.sh -- the Linux lane of the Inkling-2 CPU engine.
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
# The source list lives here ONCE. gen_fast and in2_logits are two entry points over the same engine, so
# the parity tool cannot drift from the runner it is meant to measure.
#
# usage: bash tools/build_gen_linux.sh [out]        (default out: gen_fast, builds both)
set -euo pipefail
cd "$(dirname "$0")/.."

OUT="${1:-${OUT:-gen_fast}}"
LOGOUT="${LOGOUT:-in2_logits}"
EXTRA="${EXTRA:-}"

SRCS=(
  src/wubu_affinity.c
  legacy/inkling2-cpu/wubu_inkling2_meta.c
  legacy/inkling2-cpu/wubu_inkling2_load.c
  src/wubu_omp_pool.c
  src/wubu_wall.c
  legacy/inkling2-cpu/wubu_inkling2_fwd.c
  legacy/inkling2-cpu/in2_probe.c          # split leaf 2 of the forward: clock, matvec census, dump helper
  legacy/inkling2-cpu/in2_attn.c           # split leaf 3 of the forward: attention helpers (attn_dot, matvec, shortconv, router)
  legacy/inkling2-cpu/in2_quant.c          # split leaf 4 of the forward: quantised row kernels + mv arena
  legacy/inkling2-cpu/in2_moe.c            # split leaf 7 of the forward: MoE dispatch bodies (batch, in2_moe)
  legacy/inkling2-cpu/in2_lane.c           # split leaf 8 of the forward: quantised matvec dispatch (impl, nt, mt)
  legacy/inkling2-cpu/in2_dn.c             # split leaf 9 of the forward: DN group-lane cluster (expert_one, groups, probe)
  legacy/inkling2-cpu/in2_sliding.c        # split leaf 10 of the forward: sliding-attention layer body
  legacy/inkling2-cpu/in2_layer.c          # split leaf 11 of the forward: mix/message/shortconv + layer_full
  legacy/inkling2-cpu/in2_phase.c          # split leaf 12 of the forward: phase/region reporting cluster
  legacy/inkling2-cpu/in2_init.c           # split leaf 13 of the forward: GPU init cluster (stats/init/resident/stage)
  legacy/inkling2-cpu/in2_tensor.c         # split leaf 5 of the forward: tensor dequantise + dq cache + embed
  legacy/inkling2-cpu/in2_state.c          # split leaf 6 of the forward: KV/stream/state/conv helpers + their globals
  src/quant/wubu_q8_dot.c
  legacy/inkling2-cpu/wubu_inkling2_fullseq.c
  legacy/inkling2-cpu/wubu_inkling2_model.c
  legacy/inkling2-cpu/wubu_inkling2_kv.c      # cache layout + f32/q8/tq tiers; decode row is per-thread
  legacy/inkling2-cpu/wubu_inkling2_kv_half.c # IEEE half codec for the f16 tier
# Split leaves of the Vulkan lane (the Makefile inkling_gen rule carries them; this lane drifted and
  # lost them at the reorg, which left g_rn_hist_n / wubu_vk_shortconv undefined at link).
  src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c
  src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c
  src/wubu_vk_lane_rec.c  src/wubu_vk_lane_chain.c
  src/wubu_vk_lane_wait.c src/wubu_vk_lane_ctx_sets.c src/wubu_vk_lane_wait_mtx.c src/wubu_vk_lane_wait_time.c src/wubu_vk_lane_wait_tag.c src/wubu_vk_lane_arena_evict.c
  tools/inkling_gen_io.c            # wall_now + the io helpers tools/inkling_gen.c calls (Makefile rule carries it)
  legacy/inkling2-cpu/wubu_inkling2_kv_snap.c
  legacy/inkling2-cpu/wubu_inkling2_mem.c     # allocator contract: bump arena + A/B switch
  legacy/inkling2-cpu/wubu_inkling2_w16.c     # f16 weight staging: half the bytes for matrices decode streams
  src/kv/wubu_kv_q8.c
  src/wubu_tqvec.c
  src/wubu_gguf_tokenizer.c
  src/wubu_tokenizer.c
  src/wubu_spawn.c
  src/quant/gguf_reader.c
  src/quant/wubu_dequant_fp4.c
  src/quant/wubu_iq_c11.c
  src/quant/wubu_act_quant.c
  src/quant/wubu_vecdot_iq.c
  src/quant/quantized_dot_generic.c
  src/quant/quantized_matmul.c    # owns quantized_matmul(): activation quantise + q8 madd kernel (head path)
  src/quant/wubu_vecdot_q4_0.c    # _vd kernel owners it dispatches to
  src/quant/wubu_vecdot_iq4xs.c
  src/quant/wubu_vecdot_iq2xs.c src/quant/wubu_vecdot_iq2xs_kernels.c
  src/quant/wubu_vecdot_q3_k.c
  src/wubu_dims.c           # WUBU_DIMS
  src/wubu_dims_gpu_stub.c  # wubu_dims_sync_gpu (no-GPU build: stub owner)
  src/gemm/wubu_gemm_tandem.c    # wubu_gemm_tandem_q8_nt: the IN2_GPU_GEMM split in2_rows_q8 calls (weak CUDA hooks)
  # The Vulkan lane is part of the engine now, and wubu_inkling2_fwd.c references it unconditionally: without these three
  # objects the gate does not LINK, and a gate that cannot build silently reuses a stale ./gen_fast and reports GATE PASS
  # from a tree it never compiled. That is what it was doing. Keep this list equal to the Makefile's inkling_gen rule.
  src/wubu_vk_lane.c        # wubu_vk_act, wubu_vk_rows_ty, wubu_vk_q20_group_m, g_iq_slot, in2_vk_wait_us
  src/gemm/wubu_vk_gemm_i8.c     # wubu_vk_gemm_f16, wubu_vk_gemm_f16_ready
  src/moe/wubu_moe_group.c      # wubu_moe_group_pairs
  src/quant/wubu_iq2_panel.c    # synced from the Makefile inkling_gen rule: the builder had drifted and the gate could not link
  src/wubu_k_repack.c    # synced from the Makefile inkling_gen rule: the builder had drifted and the gate could not link
  src/quant/dequant_iq2_xxs.c    # synced from the Makefile inkling_gen rule: the builder had drifted and the gate could not link
  legacy/inkling2-cpu/in2_kv_hier_shadow.c    # in2_kv_hier: KV-hierarchy shadow (wubu_inkling2_model.c references it; lane omitted -> link fail)
  src/kv/wubu_kv_table.c src/kv/wubu_kv_tiers.c src/kv/wubu_kv_dualslot.c src/kv/wubu_kv_semigroup.c
  src/wb_hive.c    # wb_hive_foreach, referenced by wubu_vk_lane.c (in the Makefile inkling_gen rule; lane omitted -> link fail)
)  # synced to the Makefile inkling_gen rule (line 608)

# $EXTRA lets a caller add flags. -march=native matches the Makefile's CFLAGS so the lane binary exercises the same
# #ifdef __AVX2__ paths the suite does: without it, every timing AND the oracle token gate ran a build in which the AVX2
# kernels were compiled out, and the vectorised IQ2_S kernel measured 2.47x in a bench but slower in an engine that had
# no AVX2 to call. -ffast-math is deliberately NOT added: it can move parity digits and this binary is the token gate.
CFLAGS_LANE="-O3 -std=c11 -march=native -funroll-loops -ftree-vectorize -D_POSIX_C_SOURCE=200809L -D_DEFAULT_SOURCE -fopenmp $EXTRA -I include -I src -I llama"

gcc $CFLAGS_LANE -o "$OUT" tools/inkling_gen.c "${SRCS[@]}" -lvulkan -ldl -lm
# head_bench: the LM head alone, ms/call and MAC/s. End-to-end tok/s cannot resolve a 28 %-of-time component on a
# laptop that drifts 20 % between runs; a fixed-input bench with min-of-N can.
gcc $CFLAGS_LANE -o "$(dirname "$OUT")/head_bench" tools/head_bench.c "${SRCS[@]}" -lvulkan -ldl -lm
gcc $CFLAGS_LANE -o "$(dirname "$OUT")/moe_bench" tools/moe_bench.c "${SRCS[@]}" -lvulkan -ldl -lm
echo "built $OUT (linux lane)"

# The parity tool: prints the engine's own top-k logits, so a token divergence can be told apart from a
# near-tie instead of being argued about.
gcc $CFLAGS_LANE -o "$LOGOUT" tools/in2_logits.c "${SRCS[@]}" -lvulkan -ldl -lm
echo "built $LOGOUT (linux lane)"
