# Hardcoding census — brain (2026-12-06)

Measured with wubuos `tools/hardcode_census.py --root src/brain`; baseline in
`docs/hardcode-census-baseline.json` (regenerate ONLY when a count goes DOWN).

## Fixed in the 2026-12-06 sweep

- Quant block-geometry literals: budget 50 → 0 (`make test_quant_literals`),
  see `quant-literal-budget.json`. Runtime geometry asks `gguf_block_elems/bytes`;
  compile-time facts live once in `include/wubu_quant_geom.h` / `gguf_reader.h`.
- All 13 remaining src `QK_K 256` defines (vecdot kernels, CUDA lanes, ssm):
  C files name `WUBU_QK_K`; CUDA files alias to it (literal exists once).
- Block-size defines duplicated inside `gguf_reader.c` (IQ2_XXS/XS, IQ3_XXS/S,
  IQ1_M, Q4_K, Q5_K, Q6_K, NGRID_IQ1S, IQ1S_DELTA): moved to `gguf_reader.h`.
- Header-owned caps redefined in .c files (WUBU_DGM_MAX_NODES,
  WUBU_SYNTH_MAX_OUTPUT, WUBU_TOOL_MAX_NAME/SCHEMA, WUBU_MAX_LAYERS in
  wubu_train.h): deleted, header is the one owner.
- Local `M_PI`/`WUBU_M_PI` copies (bear_mlp, gaad, polarquant, polar_pso):
  deleted; `wubu_std.h` owns M_PI.
- Dead `#ifndef GQA_MAX_CTX 4096` fallback in wubu_ssm.c (wubu_model.h already
  included above it): deleted.
- Duplicate `in2_dumpdir/in2_dumpf` in wubu_inkling2_model.c: deleted; the
  in2_probe.c leaf (seam header) is the one owner.
- Literal alloc sizes in src (uuid 37, dsv4 name 128, fs path 512, moondream
  caption 256): named constants at their owners.

## Remaining census classes — triaged, do not "fix" blindly

Totals at baseline: dup_conflicts=79, dup_mirrors=41, paths=506, env=1131,
alloc=20, sleep=3 (files=2324).

## Wave 2 (2026-12-06, same day): budget scope widened, 81 -> 9

The tree-wide scan found 454 scored literals in 104 files outside the original
budget scope. Most are NOT quant geometry (name buffers `char x[256]`, model
dims in research files, image sizes) -- widening the budget to them would flood
the gate with false positives, which teaches people to ignore it. The
quant-adjacent files joined the scope instead (`gguf_reader.c`, `dequant_iq2_xxs.c`,
`wubu_k_repack.c`, `wubu_iq2_panel.c`, `wubu_q8_dot.c`, `wubu_q2_0_q8.c`,
`wubu_gemm_tandem.c`, `wubu_vecdot_iq.c`, `quantized_matmul_fixed.c`,
`wubu_iq_c11.c`, `wubu_tensor_store.c`, `wubu_vk_gemm_i8.c`): 81 -> 9.

- The GGML type enum and all block-size defines moved from `gguf_reader.h` to
  `wubu_quant_geom.h` (gguf_reader.h includes it back): `wubu_iq_c11.c` includes
  ggml-common.h, whose `block_q8_K` collides with gguf_reader.h's, so the format
  facts both files ask for now live in the header neither conflicts with.
- The IQ2_XXS codebook existed FOUR times (gguf_reader, dequant_iq2_xxs,
  quantized_dot_generic, tensor_store; all byte-identical, verified before
  dedupe). One copy remains in gguf_reader.c, declared extern in gguf_reader.h.
- `wubu_tensor_store.c`'s private `q_bytes` table deleted: forwards to
  `gguf_raw_size`.
- Residual 9, all in `wubu_iq_c11.c`: numeric type ids pasted into identifiers
  by the DEFINE_ROW_DOT/IQ_CASE macro families (`rows1_##TY`). The paste operand
  cannot be an enum name; removing these means splitting every macro family
  into (enum, number) pairs. Tracked here, budgeted honestly at 9.

- `WUBU_*` dims (wubu.h vs wubu_runtime_dims.h): DESIGNED. wubu.h includes the
  runtime-dims revolver first; its literals are the `#ifndef` fallback defaults
  for the un-probed seed geometry. Values differ because they are different
  things (fallback vs active rotation), not two owners.
- `_GNU_SOURCE`/`_POSIX_C_SOURCE`/`BP_WEAK`: census parser sees guard-macro
  re-definitions across TUs; feature-test macros are per-TU by design.
- `CPU_SETSIZE`/`MAP_HUGETLB`: `#ifndef` platform fallbacks in the files that
  need the constant where the system header may not provide it.
- Mirrors vs `llama/ggml-common.h` and tools/: vendored/benched copies measured
  in their own checkout; the src owner is named above for each.
- env (1131): mostly IN2_* debug knobs read at one site. 28 names are read in
  two src files; spot-checked semantics agree (presence checks / the one
  IN2_DUMPDIR helper, now single-owner). A full env registry is its own campaign.
- paths (506): mostly test/bench harnesses and model-file arguments; src debug
  dump defaults route through in2_dumpdir (IN2_DUMPDIR-overridable).
- alloc (20): calloc(1) idiom and tools/ harnesses; src literal sizes are 0.
- sleep (3): tools/ only.
