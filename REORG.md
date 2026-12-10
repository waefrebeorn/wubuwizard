# Brain tree reorganization — survey + batch log (2026-12-10)

User order: full reorganization; the tree had the same code copied 11× over.
This file is the map. Batches land build-green or they do not land.

## Survey evidence (measured, not impressions)

- `src/` 627 .c files flat (was) + `tools/` 1156 .c; 300k LOC across
  src+include+tools top level alone. 183 stray .o files littering src/.
- **Three Inkling2 engines for one model**: `src/in2_*` (legacy lane),
  `src/wubu_inkling2_*` (second engine), `strata-vk/` submodule (third,
  the one the remake builds on). Plus stratas `ink_*` in the submodule.
- **126 function names defined in more than one file.** Worst: `now_s` ×26
  files, `f16_to_f32` ×12, `f32_to_f16` ×8, `h2f` ×4, `fnv1a` ×7 in src
  alone (three different bodies under one name), `rng_f` ×8, `mix64` ×8.
- Quant kernels exist per-file: gguf_reader.c (3462 ln) reimplements what
  wubu_iq_c11.c (2136 ln), quantized_dot_generic.c (1080 ln) and
  quantized_matmul.c (673 ln) also do, in different dialects.
- Stray outputs in repo root: token dumps named like tensors
  (`inkling2_loop.attention.head_count_kv`), symlink `M`.

## Batch 1 — hygiene (done)

- Removed src/*.o litter (183 files, gitignored anyway), root strays.
- NOTE: Makefile builds objects next to sources by design; `make clean`
  recipes already rm them. Removed copies were pure litter.

## Batch 2 — one canonical helpers header (done)

`include/wubu_common.h`: wb_now_s, wb_f16_to_f32, wb_f32_to_f16,
wb_fnv1a64_str, wb_fnv1a32_str. Verified bit-exact vs F16C hardware:
65536/65536 halfs, 2,000,000/2,000,000 random floats (incl. NaN
payloads, subnormals, overflow).

Converted src/ call sites (identical semantics unless noted):
- now_s → wb_now_s: wubu_gemm_tandem.c, wubu_ubus.c
- f16/f32 conversions: wubu_kv_q8.c (BUGFIX: its f16_to_f32 encoded
  subnormal halfs as fp32 subnormals — off by 2^112; expert scales like
  4.5e-05 are subnormal halfs) and wubu_tensor_store.c (now RNE;
  was truncating)
- fnv1a string: wubu_kvfs.c → wb_fnv1a64_str (identical),
  wubu_poincare_kv.c → wb_fnv1a32_str (identical)

Deliberately NOT converted (documented traps):
- wubu_lmcache.c / wubu_loopguard.c fnv1a: wrong 64-bit offset basis
  (1469598103934665603, one digit short). Fixing changes every key;
  do it deliberately with cache invalidation, not in a sweep.
- wubu_kv2026c.c fnv1a: different function (32-bit over float bytes).
- wubu_iq_c11.c h2f: F16C intrinsic, same semantics, faster. Keep.
- tools/ probes (1156 files): standalone by design; they keep local
  copies. New code uses the header.

## Batch 3 — legacy engines quarantined (done)

`legacy/inkling2-cpu/` now holds in2_* (13 .c), wubu_inkling2_* (10 .c),
their internal headers, and include/wubu_inkling2_*.h (6). git mv —
history preserved, zero content edits. Makefile/Makefile.win/
tools/build_gen_fast.sh/build_gen_linux.sh swept `src/in2_` →
`legacy/inkling2-cpu/in2_` (+ wubu_inkling2_); CFLAGS gained
`-Ilegacy/inkling2-cpu`.

Verified: `make inkling_gen` builds; legacy oracle output unchanged
(GEN_TEXT:  Paris., ids bit-identical). The legacy engine remains
buildable as oracle — quarantine is organization, not deletion.

## Batch 4 — tools/ probes quarantined (done)

756 of 1152 tools/*.c are referenced by no Makefile recipe and no
tools/*.sh script. Moved (git mv) to tools/archived/probes/.
tools/*.c: 1152 → 396 referenced files. tools/archived/, tools/parity/,
tools/agent_gauntlet/, tools/repodoc/, tools/vault/ already existed.

## Found broken during reorg (pre-existing, NOT reorg damage — documented, not fixed here)

- `tools/test_iq2_xxs_dot.c` does not compile: it #includes
  iq2xxs_grid_data.inc (a full `static const ... = {...}` definition)
  inside its own initializer braces. Found via Batch 5a (quant move);
  file contents unchanged by git mv. Fix the test to include the
  declaration at file scope or regenerate a bare-values .inc.

- `tools/bench_e2e.c` does not compile: D_INNER undeclared (removed in
  0e614de2 "runtime dims"), gqa_layer_weights.gqa member drift. The
  file and wubu_model.h are both untouched by this reorg. Fix or
  quarantine to archived/probes when the dims API settles.

## Batch 5 — remaining (next, in order)

1. **src/ subdirectories** (627→~600 files still flat): group by concern.
   DONE 5a: quant/ — 33 files (gguf_reader, wubu_iq*, quantized_*,
   dequant_*, vecdot_*, grid .incs) git-mv'd, 728 Makefile tokens +
   4 python tools swept, -Isrc/quant added. inkling_gen relinked from
   new paths, oracle GEN_TEXT bit-identical. Headers stay in include/.
   CUDA .cu quant files deliberately left in src/ root (nvcc rules).
   DONE 5b: kv/ — 42 files (wubu_kv*, wubu_lmcache), 102 refs swept,
   -Isrc/kv added, inkling_gen relinked + oracle bit-identical.
   DONE 5c: gemm/ — wubu_gemm*, wubu_vk_gemm_i8 (3 files) + leftover
   vecdot_q3_k/q4_0/dispatch joined quant/ (36 files). 112 refs swept,
   oracle bit-identical (that gemm_tandem now uses wb_now_s - clean).
   DONE 5d: moe/ — 21 files (wubu_moe*, wubu_expert_*, wubu_router*,
   latentmoe, seqmoe, ssd_moe), 79 refs swept, oracle bit-identical.
   GPU .cu moe kernel stays in src/ root with other .cu.
   REMAINING: ~508 flat files across many small subsystems (tok/,
   attn/ssm, vk-lane, misc engines). Per-group sweeps continue
   mechanically; the substantive remaining item is quant-kernel
   unification (REORG Batch 5.2), which needs an owner-per-format
   decision, not a move.
2. PARTIAL 2026-12-10 (symbol level done; dialect level remains):
   **Quant kernel unification** census over src/quant+src/gemm+legacy
   (brace-required definition match): exactly ONE true duplicate
   definition existed — quantized_matmul_from_q8 in quantized_matmul.c
   (live, CORE_OBJ) vs quantized_matmul_fixed.c (unreferenced, type
   coverage a subset, already on build_bench.sh skip list). DELETED
   _fixed; test_quantized_matmul gate now links (CORE_OBJ closure
   objects added) and honest-SKIPs without its model. Other census hits
   were extern decls (vecdot_* in wubu_vecdot_dispatch.c) or single-owner
   already (wubu_iq_rows -> wubu_iq_c11.c). Remaining dialect work (the
   real "11 copies"): per-format dequant (gguf_reader.c gguf_dequantize)
   vs dot kernels (wubu_iq_c11.c rows, quantized_dot_generic.c vec_dot,
   wubu_vecdot_{iq,q3_k,q4_0,iq4xs,iq2xs}.c, wubu_q8_dot.c) — pick ONE
   owner per format with scalar/SIMD/F16C dialects under one header,
   delete-by-rewire, one format at a time. Gates: iq1s_ref_check +
   dot parity tools (test_vec_dot_types, test_eg01_vecdot,
   test_quantized_matmul) must stay green per format. Generated
   inventories docs/{symbols,quant-literal-budget,file-size-budget}.json
   still list the deleted file — regenerate on next inventory pass.
   Q4_0 dialect DONE 2026-12-10: wire dequant extracted to
   gguf_reader.c dequantize_q4_0_row (precedent: dequantize_iq2_xxs_row;
   bit-exact parity test PASS incl. tail+switch path); dead callerless
   quantize/dequantize_q4_0_block inline pair deleted from
   wubu_turboquant.h. Owners now: wire dequant = gguf_reader.c row fn,
   dot = wubu_vecdot_q4_0.c. NOT copies: wubu_model.h cache dialect
   (interleaved nibbles, KV-cache blocks) and CUDA cache kernels.
   Next formats by same pattern: Q8_0, Q4_K/Q5_K/Q6_K (dot in
   quantized_dot_generic.c vs dequant rows), IQ family rows.
   Q8_0 dialect DONE 2026-12-10: dequantize_q8_0_row extracted
   (bit-exact parity PASS incl. tail+switch). Dot side has two distinct
   APIs, both legitimate owners: q8_0_vec_dot (Q8xQ8, quantized_dot_
   generic.c dispatch) vs wubu_q8_f32_dot* (Q8xf32 exact lane,
   wubu_q8_dot.c). gguf_dequantize switch is now fully row-dispatched
   (only F16/BF16 conversions remain inline, appropriately).
   IQ4_XS dot DONE 2026-12-10: three ggml-style implementations existed
   (generic scalar in quantized_dot_generic.c, per-format AVX2 in
   wubu_vecdot_iq4xs.c, one-shot in wubu_vecdot_iq4_xs.c). Dispatch table
   rewired generic->AVX2 vd (quantized_matmul already used it); generic
   ggml_vec_dot_iq4_xs_q8_K_generic + wrapper + block typedef deleted.
   Gates: test_eg116_iq4xs PASS (3.87e-06), test_eg01_vecdot PASS err=0.
   One-shot wubu_vec_dot_iq4_xs_q8_K kept (CUDA-bridge API, eg121/122).
   Dot census otherwise clean: Q4_K/Q5_K/Q6_K/Q8_0/IQ2_XXS/IQ3_XXS sole
   owner quantized_dot_generic.c; Q4_0/Q3_K/IQ2_XS/IQ2_S/IQ3_S sole
   per-format files; wubu_iq_c11.c rows API is a distinct shape.
3. DONE (main classes) 2026-12-10: **tools/ referenced 396**: grouped
   test_*/bench_*/infer_*/train_*/gen_* into tools/{tests,bench,infer,
   train,gen}/ (327 programs, Makefile paths + run_test.sh updated;
   bench_e2e + test_vk_q20pack PASS rebuild green). tools/ root keeps
   69 misc-prefix programs (q4*/vk*/verify*/moe*/check_*...) flat for a
   later classification pass — 69 is navigable, 396 was not. (Items 4-6
   below already marked DONE at their texts.)
4. DONE 2026-12-10: **docs/skills/.../build_gen_fast.sh** copy had drifted
   (pre-REORG paths, -O2) — replaced with pointer exec'ing canonical
   tools/build_gen_fast.sh.
5. DONE 2026-12-10: wubu_lmcache fnv1a offset-basis fixed to
   14695981039346656037ULL (old-basis persisted entries = safe misses).
6. DONE 2026-12-10: bench_e2e.c FIXED vs runtime-dims API (D_INNER print,
   gqa_forward +d_model/flattened struct, bench.o -DWUBU_HAVE_CUDA,
   rotary +dim, quant/*.inc paths, full link closure). make bench_e2e rc=0.
