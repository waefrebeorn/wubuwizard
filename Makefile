CC = gcc
CXX = g++
# Resolve nvcc instead of pinning one CUDA install: this line said /usr/local/cuda-13.3/bin/nvcc, which does not exist
# on a host that has CUDA 12 at /usr/bin/nvcc, so `make infer_text_gpu` died with Error 127 (command not found) before
# compiling a single kernel. The comment below already promises "hosts without nvcc get a full CPU build", which only
# works if a missing nvcc is detectable rather than a hardcoded path.
# Prefer the CUDA 13.3 install the GPU lane is written for; otherwise take whatever nvcc is on PATH. MEASURED on this
# host: CUDA 12.0 at /usr/bin/nvcc rejects src/cuda_kernels.cu (variable length arrays with static storage duration,
# template argument mismatch), so the GPU lane genuinely requires 13.x -- that is a toolchain requirement, not a bug
# this file can fix. The CPU lanes are unaffected and remain the default.
NVCC = $(firstword $(wildcard /usr/local/cuda-13.3/bin/nvcc) $(shell command -v nvcc 2>/dev/null) /usr/local/cuda/bin/nvcc)
CUDA_HOME = /usr/local/cuda-13.3
CFLAGS = -D_POSIX_C_SOURCE=200809L -D_DEFAULT_SOURCE -O3 -march=native -funroll-loops -ftree-vectorize -Wall -Wextra -Wno-unused-parameter -I include -Ilegacy/inkling2-cpu -Isrc/quant -Isrc/kv -Isrc/gemm -Isrc/moe -I$(CUDA_HOME)/targets/x86_64-linux/include -fopenmp
# Policy-only gates that must not use aligned AVX stack stores on MinGW.
CFLAGS_NOAVX = $(filter-out -mavx2 -mfma -mavx -mf16c,$(CFLAGS))
LDFLAGS = -lm -fopenmp
NVCC_FLAGS = -O3 -I include -arch=sm_86
CUDA_LIBS = -lcublas -lcudart
CUDA_INC = -I$(CUDA_HOME)/targets/x86_64-linux/include

.PHONY: all clean test_iq2s_q8
# A file target whose recipe is "build then run" stops running the moment the file exists -- `make test_sd_ops` then
# prints "is up to date" and exits 0 without executing anything, which is the exact failure this session keeps finding.
# Everything named test_* must be phony: the run is the gate, not the artefact.
.PHONY: test test_wubu_wall test_sd_ops test_own_model test_f16_oracle test_quant_literals test_file_sizes \
        test_vec_dot_types test_quantized_matmul test_oracle_diff oracle_diff_bin

# GPU targets are optional: hosts without nvcc get a full CPU build.
NVCC_PRESENT := $(shell test -x $(NVCC) && echo yes)
ifeq ($(NVCC_PRESENT),yes)
GPU_ALL := infer_vision_gpu infer_poincare test_kv_cache train_integrated
else
GPU_ALL :=
endif

all: test_nested_ssm test_nested_ssm_backward load_model test_model test_cpu_timing infer_moe infer_moe_lazy infer_unified infer_vision test_256k infer_vision_text test_poincare_gqa test_tst test_moe_hyperbolic test_mobius_linear test_hyperbolic_output_proj test_chunked_ssm api_server $(GPU_ALL)

api_server: tools/api_server.c
	$(CC) -O2 -g -Wall -I include -o $@ $< -lssl -lcrypto -lm

test_sse: tools/api_server.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

# Object files
CORE_OBJ = src/wubu_wall.o src/wubu_sd_ops.o src/wubu_ssm.o src/wubu_ssm_chunked.o src/wubu_mobius.o src/wubu_nested_ssm.o src/wubu_nested_ssm_backward.o src/moe/wubu_moe.o src/wubu_topk.o src/moe/wubu_moe_backward.o src/moe/wubu_moe_hyperbolic.o src/wubu_poincare_ssm_backward.o src/wubu_poincare_gqa.o src/wubu_poincare_gqa_backward.o src/wubu_mobius_linear.o src/wubu_hyperbolic_output_proj.o src/wubu_vision.o src/wubu_dims.o src/wubu_dims_gpu_stub.o src/wubu_model_arch.o src/wubu_rotate.o src/wubu_ops.o src/wubu_dense_ffn.o src/quant/gguf_reader.o src/qlearner.o src/rsgd.o src/wubu_tst.o src/quant/dequant_iq2_xxs.o src/quant/quantized_matmul.o src/quant/quantized_dot_generic.o src/quant/wubu_vecdot_iq.o src/quant/wubu_dequant_fp4.o src/quant/wubu_vecdot_q3_k.o src/quant/wubu_vecdot_iq4xs.o src/quant/wubu_vecdot_q4_0.o src/quant/wubu_vecdot_iq2xs.o src/quant/wubu_vecdot_iq2xs_kernels.o src/wubu_fp8.o src/wubu_lora.o src/quant/wubu_vecdot_dispatch.o src/wubu_vram_plan.o src/wubu_neuron_cluster.o src/wubu_offload_plan.o src/wubu_ssd_row_reuse.o src/wubu_radix_cache.o src/wubu_overlap_sched.o src/wubu_admission.o src/wubu_grammar_fsm.o src/wubu_sampler_chain.o src/wubu_pretoken.o src/wubu_chat_template.o src/wubu_sleep_alloc.o src/wubu_lora_slots.o src/wubu_hicache.o src/wubu_recompute_sched.o src/moe/wubu_expert_trace.o src/wubu_tree_verify.o src/wubu_skip_softmax.o src/wubu_eagle3.o src/wubu_spec_size.o src/wubu_dynact.o src/wubu_isq_plan.o src/kv/wubu_kv_lazy.o src/wubu_blob_store.o src/wubu_fp8_attn.o src/wubu_capacity_sched.o src/wubu_ext_kv.o src/wubu_fp8_kv.o src/wubu_unified_arena.o src/wubu_page_radix.o src/wubu_agent_state.o src/wubu_invalid_kv.o src/wubu_spec_search.o src/wubu_tv_accept.o src/wubu_draft_kv.o src/wubu_sparse_indexer.o src/wubu_lowrank_kv.o src/wubu_sq_agreement.o src/wubu_mx8.o src/wubu_zero_logits.o src/wubu_markov_w4.o src/wubu_hostkv.o src/wubu_bitnest.o src/wubu_readkv.o src/wubu_ssd_expert.o src/moe/wubu_seqmoe.o src/moe/wubu_expert_residency.o src/wubu_hc.o src/wubu_spice.o src/wubu_rocketkv.o src/wubu_proxy_route.o src/wubu_uno.o src/wubu_dflash.o src/wubu_frspec.o src/wubu_specprefill.o src/wubu_online_sd.o src/wubu_layerskip.o src/wubu_blockverify.o src/wubu_dspark.o src/quant/wubu_specquant.o src/wubu_memspec.o src/wubu_leanstream.o src/wubu_tensorfold.o src/wubu_titan.o src/wubu_strata.o src/wubu_goal.o src/wubu_goal_steer.o src/wubu_goal_resample.o src/wubu_harness_bandit.o src/wubu_ttc_budget.o src/kv/wubu_kv_exact.o src/wubu_swa_reclaim.o src/wubu_spec_budget.o src/wubu_spec_seed.o src/wubu_spec_constrained.o src/wubu_kernel_spec.o src/kv/wubu_kv_qfmt.o src/kv/wubu_kv_fetch.o src/quant/wubu_simd_quant.o src/wubu_diff_sampler.o src/wubu_state_version.o
# wubu_gguf_names.o belongs to the model layer, not to one tool: it is the ROLE resolver every loader site should use
# instead of a hardcoded "blk.%d.<name>", and a resolver that only some binaries link is a resolver that drifts.
CORE_OBJ += src/kv/wubu_kv_nvfp4.o src/wubu_backend.o src/wubu_gguf_names.o src/wubu_kernel_backends.o
MODEL_OBJ = src/wubu_model.o $(CORE_OBJ)
CORE_OBJ += src/wubu_ev_depth.o
CORE_OBJ += src/wubu_adapt_len.o
CORE_OBJ += src/wubu_tree_accept.o
CORE_OBJ += src/wubu_prefetch_feedback.o
CORE_OBJ += src/wubu_reclaim_margin.o
CORE_OBJ += src/wubu_replay_ssm.o
CORE_OBJ += src/wubu_keyed_sample.o
CORE_OBJ += src/wubu_accept_table.o
CORE_OBJ += src/wubu_two_level_verify.o
CORE_OBJ += src/kv/wubu_kv_rollback.o
CORE_OBJ += src/wubu_early_expert.o
CORE_OBJ += src/wubu_batch_h2d.o
CORE_OBJ += src/wubu_layer_probe.o
CORE_OBJ += src/wubu_exact_cert.o
CORE_OBJ += src/wubu_dynamic_tree.o
CORE_OBJ += src/wubu_conv_store.o
CORE_OBJ += src/wubu_logits_proc.o
CORE_OBJ += src/wubu_ngram_pool.o
CORE_OBJ += src/wubu_ngram_map.o
CORE_OBJ += src/wubu_candidate_selector.o
CORE_OBJ += src/wubu_index_reuse.o
CORE_OBJ += src/moe/wubu_expert_sub.o
CORE_OBJ += src/wubu_fly_defer.o
CORE_OBJ += src/wubu_pod_plan.o
CORE_OBJ += src/wubu_cond_mem.o
CORE_OBJ += src/wubu_hadamard.o
CORE_OBJ += src/wubu_streamk.o
CORE_OBJ += src/wubu_vc_attn.o
CORE_OBJ += src/wubu_dfly.o
CORE_OBJ += src/wubu_sparse_retrieve.o
CORE_OBJ += src/wubu_suffix_spec.o
CORE_OBJ += src/wubu_token_recycle.o
CORE_OBJ += src/moe/wubu_expert_cache.o
CORE_OBJ += src/wubu_dag_verify.o
CORE_OBJ += src/wubu_relaxed_verify.o
CORE_OBJ += src/wubu_compact_session.o
CORE_OBJ += src/wubu_model_surgery.o
CORE_OBJ += src/wubu_varbit_vq.o
CORE_OBJ += src/wubu_gqa_index.o
CORE_OBJ += src/moe/wubu_expert_stage.o
CORE_OBJ += src/wubu_aot_pack.o
CORE_OBJ += src/wubu_adaptive_cap.o
CORE_OBJ += src/kv/wubu_kv8.o
CORE_OBJ += src/wubu_agent_spec.o
CORE_OBJ += src/wubu_spectr_select.o
CORE_OBJ += src/wubu_loop_place.o
CORE_OBJ += src/wubu_bench_stats.o
CORE_OBJ += src/wubu_virt_kv.o
CORE_OBJ += src/kv/wubu_kv_connector.o
CORE_OBJ += src/wubu_fp8_shift.o
# gguf_reader.c calls wubu_iq_dot_q6_K_q8K (defined in wubu_iq_c11.c) for Q6_K dequant, so every target that links
# the reader needs this object. It was only in the inkling_gen line, which is why test_iq2s_q8_bin and test_sd_ops_bin
# failed to LINK (not to compile) while the engine itself built fine.
CORE_OBJ += src/quant/wubu_iq_c11.o
CORE_OBJ += src/quant/wubu_iq2_panel.o
CORE_OBJ += src/quant/wubu_q8_dot.o
# ...and that object needs ggml-common.h, which lives in llama/ and is not on the global include path: give it its own
# rule instead of widening CFLAGS for every translation unit in the tree.
src/quant/wubu_iq_c11.o: src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -Iinclude -Isrc -Illama -c -o $@ $<
CUDA_OBJ = src/cuda_kernels.o src/gpu_output_proj.o src/flash_attn_q4_0_opt.o src/flash_attn_q4_0_prefill_opt.o
GPU_OBJ = src/wubu_model_gpu.o src/gpu_quant_matmul.o src/gpu_quant_matmul_row_major.o src/gpu_moe_kernel.o src/gpu_ssm_recurrence.o
RSGD_OBJ = src/rsgd.o

src/qlearner.o: src/qlearner.c include/qlearner.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_ssm.o: src/wubu_ssm.c include/wubu_ssm.h include/wubu_mobius.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/quant/wubu_vecdot_dispatch.o: src/quant/wubu_vecdot_dispatch.c include/wubu_vecdot_dispatch.h include/gguf_reader.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_vram_plan.o: src/wubu_vram_plan.c include/wubu_vram_plan.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_neuron_cluster.o: src/wubu_neuron_cluster.c include/wubu_neuron_cluster.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_offload_plan.o: src/wubu_offload_plan.c include/wubu_offload_plan.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_ssd_row_reuse.o: src/wubu_ssd_row_reuse.c include/wubu_ssd_row_reuse.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_radix_cache.o: src/wubu_radix_cache.c include/wubu_radix_cache.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_overlap_sched.o: src/wubu_overlap_sched.c include/wubu_overlap_sched.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_admission.o: src/wubu_admission.c include/wubu_admission.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_grammar_fsm.o: src/wubu_grammar_fsm.c include/wubu_grammar_fsm.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_sampler_chain.o: src/wubu_sampler_chain.c include/wubu_sampler_chain.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_pretoken.o: src/wubu_pretoken.c include/wubu_pretoken.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_chat_template.o: src/wubu_chat_template.c include/wubu_chat_template.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_sleep_alloc.o: src/wubu_sleep_alloc.c include/wubu_sleep_alloc.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_lora_slots.o: src/wubu_lora_slots.c include/wubu_lora_slots.h include/wubu_lora.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_hicache.o: src/wubu_hicache.c include/wubu_hicache.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_recompute_sched.o: src/wubu_recompute_sched.c include/wubu_recompute_sched.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/moe/wubu_expert_trace.o: src/moe/wubu_expert_trace.c include/wubu_expert_trace.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_tree_verify.o: src/wubu_tree_verify.c include/wubu_tree_verify.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_skip_softmax.o: src/wubu_skip_softmax.c include/wubu_skip_softmax.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_eagle3.o: src/wubu_eagle3.c include/wubu_eagle3.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_spec_size.o: src/wubu_spec_size.c include/wubu_spec_size.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_dynact.o: src/wubu_dynact.c include/wubu_dynact.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_isq_plan.o: src/wubu_isq_plan.c include/wubu_isq_plan.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/kv/wubu_kv_lazy.o: src/kv/wubu_kv_lazy.c include/wubu_kv_lazy.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_blob_store.o: src/wubu_blob_store.c include/wubu_blob_store.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_fp8_attn.o: src/wubu_fp8_attn.c include/wubu_fp8_attn.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_capacity_sched.o: src/wubu_capacity_sched.c include/wubu_capacity_sched.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_ext_kv.o: src/wubu_ext_kv.c include/wubu_ext_kv.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_fp8_kv.o: src/wubu_fp8_kv.c include/wubu_fp8_kv.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_unified_arena.o: src/wubu_unified_arena.c include/wubu_unified_arena.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_page_radix.o: src/wubu_page_radix.c include/wubu_page_radix.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_agent_state.o: src/wubu_agent_state.c include/wubu_agent_state.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_invalid_kv.o: src/wubu_invalid_kv.c include/wubu_invalid_kv.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_spec_search.o: src/wubu_spec_search.c include/wubu_spec_search.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_tv_accept.o: src/wubu_tv_accept.c include/wubu_tv_accept.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_draft_kv.o: src/wubu_draft_kv.c include/wubu_draft_kv.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_sparse_indexer.o: src/wubu_sparse_indexer.c include/wubu_sparse_indexer.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_lowrank_kv.o: src/wubu_lowrank_kv.c include/wubu_lowrank_kv.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_sq_agreement.o: src/wubu_sq_agreement.c include/wubu_sq_agreement.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_mx8.o: src/wubu_mx8.c include/wubu_mx8.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_zero_logits.o: src/wubu_zero_logits.c include/wubu_zero_logits.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_markov_w4.o: src/wubu_markov_w4.c include/wubu_markov_w4.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_hostkv.o: src/wubu_hostkv.c include/wubu_hostkv.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_bitnest.o: src/wubu_bitnest.c include/wubu_bitnest.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_readkv.o: src/wubu_readkv.c include/wubu_readkv.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_ssd_expert.o: src/wubu_ssd_expert.c include/wubu_ssd_expert.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/moe/wubu_seqmoe.o: src/moe/wubu_seqmoe.c include/wubu_seqmoe.h
src/moe/wubu_expert_residency.o: src/moe/wubu_expert_residency.c include/wubu_expert_residency.h
src/wubu_hc.o: src/wubu_hc.c include/wubu_hc.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_spice.o: src/wubu_spice.c include/wubu_spice.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_rocketkv.o: src/wubu_rocketkv.c include/wubu_rocketkv.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_proxy_route.o: src/wubu_proxy_route.c include/wubu_proxy_route.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_uno.o: src/wubu_uno.c include/wubu_uno.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_dflash.o: src/wubu_dflash.c include/wubu_dflash.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_frspec.o: src/wubu_frspec.c include/wubu_frspec.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_specprefill.o: src/wubu_specprefill.c include/wubu_specprefill.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_online_sd.o: src/wubu_online_sd.c include/wubu_online_sd.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_layerskip.o: src/wubu_layerskip.c include/wubu_layerskip.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_blockverify.o: src/wubu_blockverify.c include/wubu_blockverify.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_dspark.o: src/wubu_dspark.c include/wubu_dspark.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/quant/wubu_specquant.o: src/quant/wubu_specquant.c include/wubu_specquant.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_memspec.o: src/wubu_memspec.c include/wubu_memspec.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_leanstream.o: src/wubu_leanstream.c include/wubu_leanstream.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_tensorfold.o: src/wubu_tensorfold.c include/wubu_tensorfold.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_titan.o: src/wubu_titan.c include/wubu_titan.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_strata.o: src/wubu_strata.c include/wubu_strata.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_ev_depth.o: src/wubu_ev_depth.c include/wubu_ev_depth.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_adapt_len.o: src/wubu_adapt_len.c include/wubu_adapt_len.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_tree_accept.o: src/wubu_tree_accept.c include/wubu_tree_accept.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_prefetch_feedback.o: src/wubu_prefetch_feedback.c include/wubu_prefetch_feedback.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_reclaim_margin.o: src/wubu_reclaim_margin.c include/wubu_reclaim_margin.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_replay_ssm.o: src/wubu_replay_ssm.c include/wubu_replay_ssm.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_keyed_sample.o: src/wubu_keyed_sample.c include/wubu_keyed_sample.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_accept_table.o: src/wubu_accept_table.c include/wubu_accept_table.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_two_level_verify.o: src/wubu_two_level_verify.c include/wubu_two_level_verify.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/kv/wubu_kv_rollback.o: src/kv/wubu_kv_rollback.c include/wubu_kv_rollback.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_early_expert.o: src/wubu_early_expert.c include/wubu_early_expert.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_batch_h2d.o: src/wubu_batch_h2d.c include/wubu_batch_h2d.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_layer_probe.o: src/wubu_layer_probe.c include/wubu_layer_probe.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_exact_cert.o: src/wubu_exact_cert.c include/wubu_exact_cert.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_dynamic_tree.o: src/wubu_dynamic_tree.c include/wubu_dynamic_tree.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_conv_store.o: src/wubu_conv_store.c include/wubu_conv_store.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_logits_proc.o: src/wubu_logits_proc.c include/wubu_logits_proc.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_ngram_pool.o: src/wubu_ngram_pool.c include/wubu_ngram_pool.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_ngram_map.o: src/wubu_ngram_map.c include/wubu_ngram_map.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_candidate_selector.o: src/wubu_candidate_selector.c include/wubu_candidate_selector.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_index_reuse.o: src/wubu_index_reuse.c include/wubu_index_reuse.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/moe/wubu_expert_sub.o: src/moe/wubu_expert_sub.c include/wubu_expert_sub.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_fly_defer.o: src/wubu_fly_defer.c include/wubu_fly_defer.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_pod_plan.o: src/wubu_pod_plan.c include/wubu_pod_plan.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_cond_mem.o: src/wubu_cond_mem.c include/wubu_cond_mem.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_streamk.o: src/wubu_streamk.c include/wubu_streamk.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_vc_attn.o: src/wubu_vc_attn.c include/wubu_vc_attn.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_dfly.o: src/wubu_dfly.c include/wubu_dfly.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_sparse_retrieve.o: src/wubu_sparse_retrieve.c include/wubu_sparse_retrieve.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_suffix_spec.o: src/wubu_suffix_spec.c include/wubu_suffix_spec.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_token_recycle.o: src/wubu_token_recycle.c include/wubu_token_recycle.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/moe/wubu_expert_cache.o: src/moe/wubu_expert_cache.c include/wubu_expert_cache.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_dag_verify.o: src/wubu_dag_verify.c include/wubu_dag_verify.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_relaxed_verify.o: src/wubu_relaxed_verify.c include/wubu_relaxed_verify.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_compact_session.o: src/wubu_compact_session.c include/wubu_compact_session.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_model_surgery.o: src/wubu_model_surgery.c include/wubu_model_surgery.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_varbit_vq.o: src/wubu_varbit_vq.c include/wubu_varbit_vq.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_gqa_index.o: src/wubu_gqa_index.c include/wubu_gqa_index.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/moe/wubu_expert_stage.o: src/moe/wubu_expert_stage.c include/wubu_expert_stage.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_aot_pack.o: src/wubu_aot_pack.c include/wubu_aot_pack.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_adaptive_cap.o: src/wubu_adaptive_cap.c include/wubu_adaptive_cap.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/kv/wubu_kv8.o: src/kv/wubu_kv8.c include/wubu_kv8.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_agent_spec.o: src/wubu_agent_spec.c include/wubu_agent_spec.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_spectr_select.o: src/wubu_spectr_select.c include/wubu_spectr_select.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_loop_place.o: src/wubu_loop_place.c include/wubu_loop_place.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_bench_stats.o: src/wubu_bench_stats.c include/wubu_bench_stats.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_virt_kv.o: src/wubu_virt_kv.c include/wubu_virt_kv.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/kv/wubu_kv_connector.o: src/kv/wubu_kv_connector.c include/wubu_kv_connector.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_fp8_shift.o: src/wubu_fp8_shift.c include/wubu_fp8_shift.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_ssm_chunked.o: src/wubu_ssm_chunked.c include/wubu_ssm.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/qlearner.o: src/qlearner.c include/qlearner.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_nested_ssm.o: src/wubu_nested_ssm.c include/wubu_nested_ssm.h include/wubu_ssm.h include/wubu_mobius.h include/gguf_reader.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_nested_ssm_backward.o: src/wubu_nested_ssm_backward.c include/wubu_nested_ssm.h include/wubu_ssm.h include/wubu_mobius.h include/gguf_reader.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_mobius.o: src/wubu_mobius.c include/wubu_mobius.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/moe/wubu_moe.o: src/moe/wubu_moe.c include/wubu_moe.h include/wubu_ssm.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/moe/wubu_moe_hyperbolic.o: src/moe/wubu_moe_hyperbolic.c include/wubu_moe_hyperbolic.h include/wubu_moe.h include/wubu_mobius.h include/wubu_ssm.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/moe/wubu_moe_backward.o: src/moe/wubu_moe_backward.c include/wubu_moe.h include/wubu_ssm.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_poincare_ssm_backward.o: src/wubu_poincare_ssm_backward.c include/wubu_ssm.h include/wubu_mobius.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_poincare_gqa.o: src/wubu_poincare_gqa.c include/wubu_poincare_gqa.h include/wubu_ssm.h include/wubu_mobius.h include/gguf_reader.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_poincare_gqa_backward.o: src/wubu_poincare_gqa_backward.c include/wubu_poincare_gqa.h include/wubu_ssm.h include/wubu_mobius.h include/gguf_reader.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_mobius_linear.o: src/wubu_mobius_linear.c include/wubu_mobius_linear.h include/wubu_mobius.h include/gguf_reader.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_mobius_gyrate.o: src/wubu_mobius_gyrate.c include/wubu_mobius.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/moe/wubu_moe_hyperbolic_backward.o: src/moe/wubu_moe_hyperbolic_backward.c include/wubu_moe_hyperbolic.h include/wubu_mobius.h include/gguf_reader.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_hyperbolic_output_proj.o: src/wubu_hyperbolic_output_proj.c include/wubu_hyperbolic_output_proj.h include/wubu_mobius_linear.h include/gguf_reader.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_vision.o: src/wubu_vision.c include/wubu_vision.h include/wubu_ssm.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/quant/gguf_reader.o: src/quant/gguf_reader.c include/gguf_reader.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_model.o: src/wubu_model.c include/wubu_model.h include/wubu_ssm.h include/wubu_moe.h include/gguf_reader.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/cuda_kernels.o: src/cuda_kernels.cu include/cuda_kernels.h include/wubu_dims.h
	$(NVCC) $(NVCC_FLAGS) -c -o $@ $<

src/gpu_output_proj.o: src/gpu_output_proj.cu include/gpu_output_proj.h include/wubu_dims.h
	$(NVCC) $(NVCC_FLAGS) -c -o $@ $<

src/wubu_model_gpu.o: src/wubu_model_gpu.cu include/wubu_model.h include/cuda_kernels.h include/bench.h include/wubu_dims.h
	$(NVCC) $(NVCC_FLAGS) -c -o $@ $<

src/wubu_cuda_gemm.o: src/wubu_cuda_gemm.cu
	$(NVCC) $(NVCC_FLAGS) -c -o $@ $<

src/gpu_quant_matmul.o: src/gpu_quant_matmul.cu include/gpu_quant_matmul.h include/gguf_reader.h include/wubu_dims.h
	$(NVCC) $(NVCC_FLAGS) -c -o $@ $<

src/gpu_quant_matmul_row_major.o: src/gpu_quant_matmul_row_major.cu include/gpu_quant_matmul.h include/gguf_reader.h include/wubu_dims.h
	$(NVCC) $(NVCC_FLAGS) -c -o $@ $<

src/gpu_moe_kernel.o: src/gpu_moe_kernel.cu include/gpu_moe_kernel.h include/gguf_reader.h src/quant/iq2xxs_grid_data.inc src/quant/iq3xxs_grid.inc src/quant/iq2xs_grid.inc include/wubu_dims.h
	$(NVCC) $(NVCC_FLAGS) -c -o $@ $<

src/gpu_ssm_recurrence.o: src/gpu_ssm_recurrence.cu include/gpu_ssm_recurrence.h include/wubu_dims.h
	$(NVCC) $(NVCC_FLAGS) -c -o $@ $<

src/flash_attn_q4_0_opt.o: src/flash_attn_q4_0_opt.cu include/cuda_kernels.h include/wubu_dims.h
	$(NVCC) $(NVCC_FLAGS) -c -o $@ $<

src/flash_attn_q4_0_prefill_opt.o: src/flash_attn_q4_0_prefill_opt.cu include/cuda_kernels.h include/wubu_dims.h
	$(NVCC) $(NVCC_FLAGS) -c -o $@ $<

src/gpu_gemma4.o: src/gpu_gemma4.cu include/gpu_gemma4.h include/wubu_gemma4.h
	$(NVCC) $(NVCC_FLAGS) -c -o $@ $<

src/gpu_gemma4_forward.o: src/gpu_gemma4_forward.cu include/gpu_gemma4.h include/wubu_gemma4.h
	$(NVCC) $(NVCC_FLAGS) -c -o $@ $<

src/rsgd.o: src/rsgd.c include/rsgd.h include/gguf_reader.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/wubu_tst.o: src/wubu_tst.c include/wubu_tst.h
	$(CC) $(CFLAGS) -c -o $@ $<

src/bench.o: src/bench.c include/bench.h include/cuda_kernels.h include/wubu_ssm.h
	$(CC) $(CFLAGS) -DWUBU_HAVE_CUDA $(CUDA_INC) -c -o $@ $<

src/quant/dequant_iq2_xxs.o: src/quant/dequant_iq2_xxs.c include/gguf_reader.h
	$(CC) $(CFLAGS) -c -o $@ $<

# Test binaries

test_chunked_ssm: tools/tests/test_chunked_ssm.c src/wubu_moe_cpu.o $(filter-out src/moe/wubu_moe.o,$(CORE_OBJ))
	$(CC) $(CFLAGS) -o $@ tools/tests/test_chunked_ssm.c src/wubu_moe_cpu.o $(filter-out src/moe/wubu_moe.o,$(CORE_OBJ)) $(LDFLAGS)

test_decode_path: tools/tests/test_decode_path.c $(MODEL_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)


# The decode binary the bandwidth ledger's tok/s numbers came from had no rule at all, so nothing could rebuild it and
# `make tools/inkling_gen` fell through to the builtin rule and failed at link. Its dependency set is the Inkling-2 forward
# plus the quantisation paths it calls; discovered by linking, not guessed (MODEL_OBJ is the 40-layer Qwen model, not this).
# ---- Vulkan shaders -------------------------------------------------------------------------------------------
# These were previously produced by hand: 15 sources, 13 SPIR-V blobs, and nothing in the tree named the compiler,
# so a fresh clone could not build the Vulkan lane at all. Every .comp now has a rule and the engine depends on all
# of them, which makes the shader set part of the build instead of part of one developer's shell history.
GLSLANG ?= glslangValidator
SPV_SRC := $(wildcard shaders/*.comp)
SPV_BIN := $(patsubst shaders/%.comp,shaders/%.spv,$(SPV_SRC))

shaders/%.spv: shaders/%.comp
	$(GLSLANG) -V $< -o $@

spv: $(SPV_BIN)
.PHONY: spv

# One descriptor for ANY GGUF. Reads the architecture, the geometry, each layer's KIND from the tensor families it
# actually carries, and the type table by BLOCK LAYOUT (elements-per-block, never the format's name). Run it on a new
# model before writing a line of loader code: it is the census the generic loader consumes, and it proves the tree
# describes more than one architecture from the file instead of from a hardcoded config.
gguf_census: tools/gguf_census.c src/quant/gguf_reader.c src/wubu_wall.c src/quant/wubu_dequant_fp4.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections $^ -Wl,--gc-sections -o $@ $(LDFLAGS)

inkling_gen: | $(SPV_BIN)
inkling_gen: tools/inkling_gen.c tools/inkling_gen_io.c src/quant/wubu_iq2_panel.c src/quant/wubu_q8_dot.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c legacy/inkling2-cpu/in2_probe.c legacy/inkling2-cpu/in2_moe.c legacy/inkling2-cpu/in2_lane.c legacy/inkling2-cpu/in2_dn.c legacy/inkling2-cpu/in2_sliding.c legacy/inkling2-cpu/in2_layer.c legacy/inkling2-cpu/in2_phase.c legacy/inkling2-cpu/in2_init.c legacy/inkling2-cpu/in2_attn.c legacy/inkling2-cpu/in2_quant.c legacy/inkling2-cpu/in2_tensor.c legacy/inkling2-cpu/in2_state.c src/wubu_k_repack.c src/quant/dequant_iq2_xxs.c src/quant/gguf_reader.c \
             src/quant/quantized_dot_generic.c \
             src/quant/quantized_matmul.c src/wubu_dims.c src/wubu_dims_gpu_stub.c \
             src/quant/wubu_act_quant.c \
             src/wubu_affinity.c \
             src/quant/wubu_dequant_fp4.c \
             src/gemm/wubu_gemm_tandem.c \
             src/gemm/wubu_vk_gemm_i8.c \
             src/wubu_gguf_tokenizer.c \
             legacy/inkling2-cpu/wubu_inkling2_fullseq.c \
             legacy/inkling2-cpu/wubu_inkling2_fwd.c \
             legacy/inkling2-cpu/wubu_inkling2_kv.c legacy/inkling2-cpu/wubu_inkling2_kv_snap.c \
             legacy/inkling2-cpu/in2_kv_hier_shadow.c src/kv/wubu_kv_table.c src/kv/wubu_kv_tiers.c src/kv/wubu_kv_dualslot.c src/kv/wubu_kv_semigroup.c \
             legacy/inkling2-cpu/wubu_inkling2_kv_half.c \
             legacy/inkling2-cpu/wubu_inkling2_load.c \
             src/moe/wubu_moe_group.c \
             legacy/inkling2-cpu/wubu_inkling2_mem.c \
             legacy/inkling2-cpu/wubu_inkling2_meta.c \
             legacy/inkling2-cpu/wubu_inkling2_model.c \
             legacy/inkling2-cpu/wubu_inkling2_w16.c \
             src/quant/wubu_iq_c11.c \
             src/kv/wubu_kv_q8.c \
             src/wubu_spawn.c \
             src/wubu_tokenizer.c \
             src/wubu_tqvec.c \
             src/quant/wubu_vecdot_iq.c \
             src/quant/wubu_vecdot_iq2xs.c src/quant/wubu_vecdot_iq2xs_kernels.c \
             src/quant/wubu_vecdot_iq4xs.c \
             src/quant/wubu_vecdot_q3_k.c \
             src/quant/wubu_vecdot_q4_0.c \
             src/wubu_wall.c
	$(CC) $(CFLAGS) -fopenmp -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -lm -lpthread -ldl -lvulkan

test_nested_ssm: tools/tests/test_nested_ssm.c $(CORE_OBJ) src/wubu_dry.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_nested_ssm_backward: tools/tests/test_nested_ssm_backward.c $(CORE_OBJ) src/wubu_dry.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)


test_poincare_gqa: tools/tests/test_poincare_gqa.c $(CORE_OBJ) src/wubu_dry.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_poincare_kv_cache: tools/tests/test_poincare_kv_cache.c $(CORE_OBJ) src/wubu_dry.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_pga_backward: tools/tests/test_pga_backward.c $(CORE_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_mobius_linear: tools/tests/test_mobius_linear.c $(CORE_OBJ) src/wubu_dry.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_hyperbolic_output_proj: tools/tests/test_hyperbolic_output_proj.c $(CORE_OBJ) src/wubu_dry.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_gpu_layers: tools/tests/test_gpu_layers.c $(CORE_OBJ) $(CUDA_OBJ) src/bench.o
	$(CC) $(CFLAGS) $(CUDA_INC) -o $@ $^ $(LDFLAGS) $(CUDA_LIBS) -L/usr/local/cuda-13.3/targets/x86_64-linux/lib -lstdc++

test_gyrate: tools/tests/test_gyrate.c src/wubu_mobius.o src/wubu_mobius_gyrate.o src/wubu_dry.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_poincare_router_backward: tools/tests/test_poincare_router_backward.c $(CORE_OBJ) src/moe/wubu_moe_hyperbolic_backward.o src/wubu_dry.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_nested_moe_router_backward: tools/tests/test_nested_moe_router_backward.c $(CORE_OBJ) src/moe/wubu_moe_hyperbolic_backward.o src/wubu_dry.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_tokenizer: tools/tests/test_tokenizer.c src/wubu_tokenizer.o src/quant/gguf_reader.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_magnet: tools/tests/test_magnet.c src/wubu_magnet.c
	$(CC) $(CFLAGS) -Iinclude -o $@ $^ $(LDFLAGS)
	./$@

test_sha1: tools/tests/test_sha1.c src/wubu_sha1.c
	$(CC) $(CFLAGS) -Iinclude -o $@ $^ $(LDFLAGS)
	./$@

test_torrent: tools/tests/test_torrent.c src/wubu_torrent.c src/wubu_sha1.c
	$(CC) $(CFLAGS) -Iinclude -o $@ $^ $(LDFLAGS)
	./$@

test_dht: tools/tests/test_dht.c src/wubu_dht.c src/wubu_sha1.c
	$(CC) $(CFLAGS) -Iinclude -o $@ $^ $(LDFLAGS)
	./$@

test_dht_table: tools/tests/test_dht_table.c src/wubu_dht_table.c src/wubu_dht.c src/wubu_sha1.c
	$(CC) $(CFLAGS) -Iinclude -o $@ $^ $(LDFLAGS)
	./$@

test_multiaddr: tools/tests/test_multiaddr.c src/wubu_multiaddr.c
	$(CC) $(CFLAGS) -Iinclude -o $@ $^ $(LDFLAGS)
	./$@

test_cid: tools/tests/test_cid.c src/wubu_cid.c
	$(CC) $(CFLAGS) -Iinclude -o $@ $^ $(LDFLAGS)
	./$@

test_bitswap: tools/tests/test_bitswap.c src/wubu_bitswap.c src/wubu_cid.c
	$(CC) $(CFLAGS) -Iinclude -o $@ $^ $(LDFLAGS)
	./$@

test_multistream: tools/tests/test_multistream.c src/wubu_multistream.c src/wubu_cid.c
	$(CC) $(CFLAGS) -Iinclude -o $@ $^ $(LDFLAGS)
	./$@

test_yamux: tools/tests/test_yamux.c src/wubu_yamux.c
	$(CC) $(CFLAGS) -Iinclude -o $@ $^ $(LDFLAGS)
	./$@

test_model: tools/tests/test_model.c $(MODEL_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_moe: tools/tests/test_moe.c $(CORE_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_moe_hyperbolic: tools/tests/test_moe_hyperbolic.c $(CORE_OBJ) src/wubu_dry.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_expert_residency: tools/tests/test_expert_residency.c src/moe/wubu_expert_residency.c
	$(CC) $(CFLAGS) -Iinclude -o $@ $^ $(LDFLAGS)
	./$@

test_expert_residency_gpu: tools/tests/test_expert_residency_gpu.cu src/gpu_moe_kernel.o src/moe/wubu_expert_residency.o src/quant/gguf_reader.o src/quant/wubu_dequant_fp4.o src/quant/quantized_dot_generic.o src/wubu_fp8.o src/quant/wubu_iq_c11.o src/wubu_wall.o
	$(NVCC) $(NVCC_FLAGS) -o $@ tools/tests/test_expert_residency_gpu.cu src/gpu_moe_kernel.o src/moe/wubu_expert_residency.o src/quant/gguf_reader.o src/quant/wubu_dequant_fp4.o src/quant/quantized_dot_generic.o src/wubu_fp8.o src/quant/wubu_iq_c11.o src/wubu_wall.o -lcudart -lm -lgomp
	./$@

# Multi-tile chunked-attention parity (FP16 T>16384, Q4_0 T>4096):
# exercises tiled branches normal prompts never reach.
test_chunked_tiled: tools/tests/test_chunked_tiled.cu src/cuda_kernels.o src/wubu_cuda_gemm.o src/wubu_dims.o src/wubu_dims_gpu.o src/flash_attn_q4_0_opt.o src/flash_attn_q4_0_prefill_opt.o src/gpu_output_proj.o
	$(NVCC) $(NVCC_FLAGS) -o $@ tools/tests/test_chunked_tiled.cu src/cuda_kernels.o src/wubu_cuda_gemm.o src/wubu_dims.o src/wubu_dims_gpu.o src/flash_attn_q4_0_opt.o src/flash_attn_q4_0_prefill_opt.o src/gpu_output_proj.o -L/usr/local/cuda-13.5/targets/x86_64-linux/lib -Wl,-rpath,/usr/local/cuda-13.5/targets/x86_64-linux/lib -lcudart -lcublas -lm -lpthread -ldl
	LD_LIBRARY_PATH=/usr/local/cuda-13.5/targets/x86_64-linux/lib ./$@

test_full_moe: tools/tests/test_full_moe.c $(MODEL_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_rope_t2: tools/tests/test_rope_t2.c $(MODEL_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# The tokenizer path needs the GGUF tokenizer extractor, the sampler needs wubu_topk, and the tokenizer's detokenise
# path shells out through wubu_spawn -- none of the three were in this target, so `make gen_text` (the generic engine's
# entry point, the one that runs ANY architecture) had not linked for as long as those calls have existed.
GEN_TEXT_EXTRA = src/wubu_tokenizer.o src/wubu_gguf_tokenizer.o src/wubu_topk.o src/wubu_spawn.o
gen_text: tools/gen/gen_text.c $(MODEL_OBJ) $(GEN_TEXT_EXTRA) src/wubu_vk_lane.o src/wubu_vk_lane_wait.o src/wubu_vk_lane_arena.o src/wubu_vk_lane_ctx.o src/wubu_vk_lane_pack.o src/wubu_vk_lane_group.o src/wubu_vk_lane_matvec.o src/wubu_vk_lane_ops.o src/wubu_vk_lane_graph.o src/wubu_vk_lane_smallops.o src/wubu_vk_lane_rec.o src/wubu_vk_lane_chain.o src/wb_hive.o src/wubu_k_repack.o src/gemm/wubu_vk_gemm_i8.o src/quant/wubu_act_quant.o
	$(CC) $(CFLAGS) -o $@ tools/gen/gen_text.c $(sort $(MODEL_OBJ) $(GEN_TEXT_EXTRA) src/wubu_vk_lane.o src/wubu_vk_lane_wait.o src/wubu_vk_lane_arena.o src/wubu_vk_lane_ctx.o src/wubu_vk_lane_pack.o src/wubu_vk_lane_group.o src/wubu_vk_lane_matvec.o src/wubu_vk_lane_ops.o src/wubu_vk_lane_graph.o src/wubu_vk_lane_smallops.o src/wubu_vk_lane_rec.o src/wubu_vk_lane_chain.o src/wb_hive.o src/wubu_k_repack.o src/gemm/wubu_vk_gemm_i8.o src/quant/wubu_act_quant.o) $(LDFLAGS) -lvulkan

# CPU-only gen_text (recompiles wubu_model + wubu_moe without GPU_SUPPORT)
gen_text_cpu: CFLAGS_FILTERED = $(filter-out -I/usr/local/cuda-13.1/include,$(CFLAGS))
gen_text_cpu: src/wubu_model_cpu.o src/wubu_moe_cpu.o $(filter-out src/moe/wubu_moe.o,$(CORE_OBJ)) src/wubu_tokenizer.o
	$(CC) $(CFLAGS_FILTERED) -o $@ tools/gen/gen_text.c src/wubu_model_cpu.o src/wubu_moe_cpu.o $(filter-out src/moe/wubu_moe.o,$(CORE_OBJ)) src/wubu_tokenizer.o $(LDFLAGS)
	@echo "gen_text_cpu built (CPU-only, no GPU support)"

src/wubu_model_cpu.o: src/wubu_model.c include/wubu_model.h include/wubu_ssm.h include/wubu_moe.h include/gguf_reader.h
	$(CC) $(CFLAGS) -o $@ -c $<

# CPU-only wubu_moe (no GPU_SUPPORT)
src/wubu_moe_cpu.o: src/moe/wubu_moe.c include/wubu_moe.h include/wubu_ssm.h
	$(CC) $(CFLAGS) -o $@ -c $<

# GPU-support variants: the base objects build without -DGPU_SUPPORT, which
# compiled every GPU branch in the forward loop out of every binary.
src/wubu_model_gpuobj.o: src/wubu_model.c include/wubu_model.h include/wubu_ssm.h include/wubu_moe.h include/gguf_reader.h
	$(CC) $(CFLAGS) -DGPU_SUPPORT -c -o $@ $<
src/wubu_ssm_gpuobj.o: src/wubu_ssm.c include/wubu_ssm.h include/wubu_mobius.h
	$(CC) $(CFLAGS) -DGPU_SUPPORT -c -o $@ $<
src/wubu_moe_gpuobj.o: src/moe/wubu_moe.c include/wubu_moe.h include/wubu_ssm.h
	$(CC) $(CFLAGS) -DGPU_SUPPORT -c -o $@ $<
src/wubu_dims_gpu.o: src/wubu_dims_gpu.cu include/wubu_dims.h
	$(NVCC) $(NVCC_FLAGS) -c -o $@ $<

run_bos: tools/run_bos.c $(MODEL_OBJ)
	$(CC) $(CFLAGS) -o $@ tools/run_bos.c $(MODEL_OBJ) $(LDFLAGS)

gen_text_mtp: tools/gen/gen_text_mtp.c $(MODEL_OBJ) $(GEN_TEXT_EXTRA) src/wubu_model_checkpoint.o src/wubu_model_rollback.o src/wubu_edit_burst.o
	$(CC) $(CFLAGS) -o $@ $(filter %.c %.o,$^) $(LDFLAGS)

gen_text_gpu: tools/gen/gen_text.c $(MODEL_OBJ) $(GEN_TEXT_EXTRA) src/wubu_backend.o src/wubu_backend_cuda.o src/wubu_cuda_gemm.o src/wubu_kernel_backends.o src/wubu_model_gpuobj.o src/wubu_ssm_gpuobj.o src/wubu_moe_gpuobj.o src/wubu_dims_gpu.o src/wubu_vk_lane.o src/wubu_vk_lane_wait.o src/wubu_vk_lane_arena.o src/wubu_vk_lane_ctx.o src/wubu_vk_lane_pack.o src/wubu_vk_lane_group.o src/wubu_vk_lane_matvec.o src/wubu_vk_lane_ops.o src/wubu_vk_lane_graph.o src/wubu_vk_lane_smallops.o src/wubu_vk_lane_rec.o src/wubu_vk_lane_chain.o src/wb_hive.o src/wubu_k_repack.o src/gemm/wubu_vk_gemm_i8.o src/quant/wubu_act_quant.o $(CUDA_OBJ) $(GPU_OBJ)
	$(CXX) $(CFLAGS) $(CUDA_INC) -DGPU_SUPPORT -o $@ tools/gen/gen_text.c $(filter-out src/wubu_model.o src/wubu_ssm.o src/moe/wubu_moe.o src/wubu_dims_gpu_stub.o,$(sort $(MODEL_OBJ) $(GEN_TEXT_EXTRA) src/wubu_backend.o src/wubu_backend_cuda.o src/wubu_cuda_gemm.o src/wubu_kernel_backends.o src/wubu_vk_lane.o src/wubu_vk_lane_wait.o src/wubu_vk_lane_arena.o src/wubu_vk_lane_ctx.o src/wubu_vk_lane_pack.o src/wubu_vk_lane_group.o src/wubu_vk_lane_matvec.o src/wubu_vk_lane_ops.o src/wubu_vk_lane_graph.o src/wubu_vk_lane_smallops.o src/wubu_vk_lane_rec.o src/wubu_vk_lane_chain.o src/wb_hive.o src/wubu_k_repack.o src/gemm/wubu_vk_gemm_i8.o src/quant/wubu_act_quant.o)) src/wubu_model_gpuobj.o src/wubu_ssm_gpuobj.o src/wubu_moe_gpuobj.o src/wubu_dims_gpu.o $(CUDA_OBJ) $(GPU_OBJ) $(LDFLAGS) $(CUDA_LIBS) -L/usr/local/cuda-13.3/targets/x86_64-linux/lib -lstdc++ -lvulkan

test_tok_debug: tools/tests/test_tok_debug.c src/wubu_tokenizer.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

ref_dumper: tools/ref_dumper.cpp
	$(CXX) $(CFLAGS) -std=c++17 -I $(HOME)/llama.cpp/include -I $(HOME)/llama.cpp/ggml/include -o $@ $^ $(LDFLAGS) $(HOME)/llama.cpp/build/bin/libllama.so $(HOME)/llama.cpp/build/bin/libggml.so $(HOME)/llama.cpp/build/bin/libggml-cpu.so $(HOME)/llama.cpp/build/bin/libggml-base.so -Wl,-rpath,$(HOME)/llama.cpp/build/bin

ref_dumper_mtp: tools/ref_dumper_mtp.cpp
	$(CXX) $(CFLAGS) -std=c++17 -I $(HOME)/llama.cpp/include -I $(HOME)/llama.cpp/src -I $(HOME)/llama.cpp/ggml/include -o $@ $^ $(LDFLAGS) $(HOME)/llama.cpp/build/bin/libllama.so $(HOME)/llama.cpp/build/bin/libggml.so $(HOME)/llama.cpp/build/bin/libggml-cpu.so $(HOME)/llama.cpp/build/bin/libggml-base.so -Wl,-rpath,$(HOME)/llama.cpp/build/bin

test_quantized_matmul_bin: tools/tests/test_quantized_matmul.c $(CORE_OBJ) src/wubu_lora.o src/wubu_fp8.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_quantized_matmul: test_quantized_matmul_bin
	@./test_quantized_matmul_bin $(IN2_MODEL); rc=$$?; if [ $$rc -eq 77 ]; then echo "SKIP: test_quantized_matmul (prerequisite missing)"; else exit $$rc; fi

test_vec_dot_types_bin: tools/tests/test_vec_dot_types.c $(CORE_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_vec_dot_types: test_vec_dot_types_bin
	@./test_vec_dot_types_bin $(IN2_MODEL); rc=$$?; if [ $$rc -eq 77 ]; then echo "SKIP: test_vec_dot_types (GGUF half needs a model)"; else exit $$rc; fi

test_iq_dot: tools/tests/test_iq_dot.c $(CORE_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

load_model: tools/load_model_layer.c $(CORE_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_gpu: tools/tests/test_gpu.c $(CORE_OBJ) $(CUDA_OBJ)
	$(CC) $(CFLAGS) $(CUDA_INC) -o $@ $^ $(LDFLAGS) $(CUDA_LIBS) -L/usr/local/cuda-13.3/targets/x86_64-linux/lib -lstdc++

bench_e2e: tools/bench/bench_e2e.c src/bench.o $(CORE_OBJ) $(CUDA_OBJ) $(GPU_OBJ) src/wubu_cuda_gemm.o src/wubu_backend_cuda.o
	$(CC) $(CFLAGS) $(CUDA_INC) -o $@ $^ $(LDFLAGS) $(CUDA_LIBS) -L/usr/local/cuda-13.3/targets/x86_64-linux/lib -lstdc++

test_parallel_scan: tools/tests/test_parallel_scan.c $(CORE_OBJ) $(CUDA_OBJ)
	$(CC) $(CFLAGS) $(CUDA_INC) -o $@ $^ $(LDFLAGS) $(CUDA_LIBS) -L/usr/local/cuda-13.3/targets/x86_64-linux/lib -lstdc++

test_fused: tools/tests/test_fused.c $(CORE_OBJ) $(CUDA_OBJ)
	$(CC) $(CFLAGS) $(CUDA_INC) -o $@ $^ $(LDFLAGS) $(CUDA_LIBS) -L/usr/local/cuda-13.3/targets/x86_64-linux/lib -lstdc++

test_fused_vs_old: tools/tests/test_fused_vs_old.c $(CORE_OBJ) $(CUDA_OBJ)
	$(CC) $(CFLAGS) $(CUDA_INC) -o $@ $^ $(LDFLAGS) $(CUDA_LIBS) -L/usr/local/cuda-13.3/targets/x86_64-linux/lib -lstdc++

debug_beta_layout: tools/debug_beta_layout.c src/quant/gguf_reader.o src/quant/dequant_iq2_xxs.o src/cuda_kernels.o
	$(CC) $(CFLAGS) $(CUDA_INC) -o $@ $^ $(LDFLAGS) $(CUDA_LIBS) -L/usr/local/cuda-13.3/targets/x86_64-linux/lib -lstdc++

verify_phase26: tools/verify_phase26_fusions.c $(CORE_OBJ) $(CUDA_OBJ)
	$(CC) $(CFLAGS) $(CUDA_INC) -o $@ $^ $(LDFLAGS) $(CUDA_LIBS) -L/usr/local/cuda-13.3/targets/x86_64-linux/lib -lstdc++

train_integrated: tools/train/train_integrated.c $(MODEL_OBJ) src/wubu_tokenizer.o $(CUDA_OBJ) src/bench.o $(GPU_OBJ)
	$(CC) $(CFLAGS) $(CUDA_INC) -o $@ $^ $(LDFLAGS) $(CUDA_LIBS) -L/usr/local/cuda-13.3/targets/x86_64-linux/lib -lstdc++

infer_text: tools/infer/infer_text.c $(MODEL_OBJ) src/wubu_tokenizer.o src/bench.o $(CUDA_OBJ)
	$(CC) $(CFLAGS) $(CUDA_INC) -o $@ $^ $(LDFLAGS) $(CUDA_LIBS) -L/usr/local/cuda-13.3/targets/x86_64-linux/lib -lstdc++

infer_text_gpu: tools/infer/infer_text_gpu.c $(MODEL_OBJ) src/wubu_tokenizer.o src/bench.o $(CUDA_OBJ) $(GPU_OBJ) src/wubu_backend.o src/wubu_backend_cuda.o src/wubu_cuda_gemm.o src/wubu_kernel_backends.o
	$(CC) $(CFLAGS) $(CUDA_INC) -o $@ $^ $(LDFLAGS) $(CUDA_LIBS) -L/usr/local/cuda-13.3/targets/x86_64-linux/lib -lstdc++

test_cuda_kernels: tools/tests/test_cuda_kernels.c $(CORE_OBJ) $(CUDA_OBJ)
	$(CC) $(CFLAGS) $(CUDA_INC) -o $@ $^ $(LDFLAGS) $(CUDA_LIBS) -L/usr/local/cuda-13.3/targets/x86_64-linux/lib -lstdc++

# Compare our logits vs llama.cpp
compare_logits: tools/compare_logits.c $(MODEL_OBJ) src/wubu_tokenizer.o
	g++ -std=c++11 -O2 -I include -I /home/wubu/llama.cpp/include -I /home/wubu/llama.cpp/ggml/include \
		-o $@ $^ \
		-L /home/wubu/llama.cpp/build/bin -lllama -lggml-base -lggml-cpu -lggml \
		-lm -fopenmp -Wl,-rpath,/home/wubu/llama.cpp/build/bin

# Per-layer cos-sim comparison tool
layer_cos_sim: tools/layer_cos_sim.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

# Hidden state dumper (standalone, no llama deps)
dump_hidden: tools/dump_hidden.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

# Training & tools
train_stub: tools/train/train_stub.c
	$(CC) -O0 -g -Wall -Wextra -Wno-unused-parameter -I include -fopenmp -o $@ $< -lm -fopenmp

# Inference engines
infer_moe: tools/infer/infer_moe.c $(CORE_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

infer_moe_lazy: tools/infer/infer_moe_lazy.c $(CORE_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

infer_unified: tools/infer/infer_unified.c $(MODEL_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

infer_vision: tools/infer/infer_vision.c $(CORE_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

infer_vision_text: tools/infer/infer_vision_text.c $(MODEL_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_vision_real: tools/tests/test_vision_real.c $(MODEL_OBJ) $(CUDA_OBJ) $(GPU_OBJ)
	$(CXX) $(CFLAGS) -DGPU_SUPPORT -o $@ tools/tests/test_vision_real.c $(MODEL_OBJ) $(CUDA_OBJ) $(GPU_OBJ) $(LDFLAGS) -L/usr/local/cuda-13.3/targets/x86_64-linux/lib -lcublas -lcudart
	@echo "test_vision_real built (GPU vision + text)"

infer_vision_text_gpu: tools/infer/infer_vision_text_gpu_nvcc.o $(MODEL_OBJ) $(CUDA_OBJ) src/cuda_vision.o $(GPU_OBJ)
	$(CXX) $(CFLAGS) $(CUDA_INC) -DGPU_SUPPORT -o $@ $^ $(LDFLAGS) $(CUDA_LIBS) -L/usr/local/cuda-13.3/targets/x86_64-linux/lib -lcublas -lcudart -lstdc++

tools/infer/infer_vision_text_gpu_nvcc.o: tools/infer/infer_vision_text_gpu.cu include/cuda_vision.h include/wubu_vision.h
	$(NVCC) $(NVCC_FLAGS) -c -o $@ $<

infer_poincare: tools/infer/infer_poincare.c src/bench.o $(CORE_OBJ) $(CUDA_OBJ)
	$(CC) $(CFLAGS) $(CUDA_INC) -o $@ $^ $(LDFLAGS) $(CUDA_LIBS) -L/usr/local/cuda-13.3/targets/x86_64-linux/lib -lstdc++

tailslayer: tools/tailslayer.c $(MODEL_OBJ) src/wubu_tokenizer.o src/bench.o $(CUDA_OBJ)
	$(CC) $(CFLAGS) $(CUDA_INC) -o $@ $^ $(LDFLAGS) $(CUDA_LIBS) -L/usr/local/cuda-13.3/targets/x86_64-linux/lib -lstdc++

infer_vision_gpu: tools/infer/infer_vision_gpu.o $(CORE_OBJ) src/cuda_vision.o
	$(CC) $(CFLAGS) $(CUDA_INC) -o $@ $^ $(LDFLAGS) $(CUDA_LIBS) -L/usr/local/cuda-13.3/targets/x86_64-linux/lib -lstdc++

tools/infer/infer_vision_gpu.o: tools/infer/infer_vision_gpu.cu include/cuda_vision.h
	$(NVCC) $(NVCC_FLAGS) -c -o $@ $<

src/cuda_vision.o: src/cuda_vision.cu include/cuda_vision.h include/wubu_vision.h
	$(NVCC) $(NVCC_FLAGS) -c -o $@ $<

test_256k: tools/tests/test_256k.c $(CORE_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_256k_context: tools/tests/test_256k_context.c $(CORE_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_kv_cache: tools/tests/test_kv_cache.c $(CORE_OBJ) $(CUDA_OBJ)
	$(CC) $(CFLAGS) $(CUDA_INC) -o $@ $^ $(LDFLAGS) $(CUDA_LIBS) -L/usr/local/cuda-13.3/targets/x86_64-linux/lib -lstdc++

tokenize_corpus: tools/tokenize_corpus.c src/wubu_tokenizer.o src/quant/gguf_reader.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

train_real: tools/train/train_real.c $(MODEL_OBJ) src/wubu_tokenizer.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

train_backprop: tools/train/train_backprop.c $(MODEL_OBJ) src/wubu_tokenizer.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

train_gpu: tools/train/train_gpu.c src/bench.o $(MODEL_OBJ) $(CUDA_OBJ) src/wubu_tokenizer.o $(GPU_OBJ)
	$(CC) $(CFLAGS) $(CUDA_INC) -o $@ $^ $(LDFLAGS) $(CUDA_LIBS) -L/usr/local/cuda-13.3/targets/x86_64-linux/lib -lstdc++

dump_mmproj: tools/dump_mmproj.c src/quant/gguf_reader.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

verify_iq2s: tools/verify_iq2s.c src/quant/gguf_reader.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

check_iq2xxs_stride: tools/check_iq2xxs_stride.c src/quant/gguf_reader.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

verify_dequant: tools/verify_dequant.c src/quant/gguf_reader.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_iq2_dequant: tools/tests/test_iq2_dequant.c src/quant/gguf_reader.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_dequant: tools/tests/test_dequant.c $(MODEL_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

check_forward: tools/check_forward.c $(MODEL_OBJ) src/wubu_tokenizer.o src/wubu_gguf_tokenizer.o src/wubu_spawn.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_iq2_xxs_dot: tools/tests/test_iq2_xxs_dot.c src/quant/gguf_reader.o src/quant/dequant_iq2_xxs.o src/moe/wubu_moe.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# Test runners
test_own_model:
	@bash tests/test_own_model.sh

# Hardcoding budget: fails if a quant module gains a new block-geometry literal.
# "Wubu does not hardcode" is auditable only as a number that can go down and cannot go up.
# A monolith may shrink, never grow. Ceilings live in docs/file-size-budget.json and --write only lowers them, so a split is
# banked for good. A file that needs more lines must become two files instead.
test_file_sizes:
	@python3 scripts/file_size_budget.py || { echo "FAIL: a source file grew past its budget"; exit 1; }

test_quant_literals:
	@python3 scripts/quant_literals.py --check

# test_ssm was a prerequisite here with no rule, no source (tools/tests/test_ssm.c does not exist) and no built binary, so
# `make test` failed at graph construction and ran nothing. Removed rather than stubbed: a gate that cannot be built is
# not a gate, and an empty recipe that exits 0 would be worse than the failure it replaced.
test_wubu_wall: tools/tests/test_wubu_wall.c src/wubu_wall.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)
	@./$@

test_sd_ops_bin: tools/tests/test_sd_ops_q40.c $(CORE_OBJ) src/kv/wubu_kv_nvfp4.o src/wubu_dry.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_sd_ops: test_sd_ops_bin
	@./test_sd_ops_bin

test: test_wubu_wall test_sd_ops test_own_model test_f16_oracle test_quant_literals test_file_sizes test_iq2s_q8
	@echo "brain test aggregate: wubu_wall + sd_ops + own_model + f16_oracle + quant_literals"

test_nested_ssm_run: test_nested_ssm
	./test_nested_ssm

test_poincare_gqa_run: test_poincare_gqa
	./test_poincare_gqa

test_tst: tools/tests/test_tst.c $(CORE_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_tst_run: test_tst
	./test_tst

test_gpu_run: test_gpu
	./test_gpu

bench_e2e_run: bench_e2e
	./bench_e2e

train_stub_run: train_stub
	./train_stub

test_regression: tools/tests/test_regression.c $(MODEL_OBJ) src/wubu_tokenizer.o $(CUDA_OBJ)
	$(CC) $(CFLAGS) $(CUDA_INC) -o $@ $^ $(LDFLAGS) $(CUDA_LIBS) -L/usr/local/cuda-13.3/targets/x86_64-linux/lib -lstdc++

test_gpu_poincare: tools/tests/test_gpu_poincare.c $(CORE_OBJ) $(CUDA_OBJ) src/bench.o
	$(CC) $(CFLAGS) $(CUDA_INC) -o $@ $^ $(LDFLAGS) $(CUDA_LIBS) -L/usr/local/cuda-13.3/targets/x86_64-linux/lib -lstdc++

test_rsgd: tools/tests/test_rsgd.c $(RSGD_OBJ) src/quant/gguf_reader.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_backward: tools/tests/test_backward.c $(CORE_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_bwd_model: tools/tests/test_bwd_model.c $(MODEL_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_backward_simple: tools/tests/test_backward_simple.c $(CORE_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# CPU timing + hedged spec tests (from tailslayer pattern)
test_cpu_timing: tools/tests/test_cpu_timing.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS) -lpthread

check_weights: tools/check_weights.c $(MODEL_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

check_ssm_a: tools/check_ssm_a.c $(MODEL_OBJ)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# Gemma 4 12B test binaries
test_gemma4: tools/tests/test_gemma4.c $(MODEL_OBJ) src/wubu_gemma4_model.o
	$(CC) $(CFLAGS) -o $@ tools/tests/test_gemma4.c $(MODEL_OBJ) src/wubu_gemma4_model.o $(LDFLAGS)

test_goal: tools/tests/test_goal.c src/wubu_goal.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_goal_steer: tools/tests/test_goal_steer.c src/wubu_goal_steer.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_goal_resample: tools/tests/test_goal_resample.c src/wubu_goal_resample.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-01: runtime per-type vec_dot table + multi-row GEMV.
test_eg01_vecdot: tools/tests/test_eg01_vecdot.c src/quant/wubu_vecdot_dispatch.c src/quant/quantized_dot_generic.c src/quant/wubu_vecdot_iq4xs.c src/quant/gguf_reader.c src/quant/wubu_iq_c11.o src/quant/dequant_iq2_xxs.c src/wubu_wall.c src/quant/wubu_dequant_fp4.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-13: pre-tokenizer family registry + NFC fallback.
test_eg13_pretok: tools/tests/test_eg13_pretok.c src/wubu_pretoken.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-14: Jinja-subset chat template renderer.
test_eg14_template: tools/tests/test_eg14_template.c src/wubu_chat_template.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-15: disaggregated prefill/decode handoff.
test_eg15_pd: tools/tests/test_eg15_pd.c src/wubu_pd_serve.c src/wubu_pd_split.c src/kv/wubu_kv_transfer.c src/wubu_win.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-16: tagged sleep/wake allocator with partial restore.
test_eg16_sleep: tools/tests/test_eg16_sleep.c src/wubu_sleep_alloc.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-17: multi-adapter LoRA slots + grouped apply.
test_eg17_lora_slots: tools/tests/test_eg17_lora_slots.c src/wubu_lora_slots.c src/wubu_lora.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-18: three-tier cache with async write-back + deadline prefetch.
test_eg18_hicache: tools/tests/test_eg18_hicache.c src/wubu_hicache.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-19: KV restore-vs-recompute scheduler.
test_eg19_recompute: tools/tests/test_eg19_recompute.c src/wubu_recompute_sched.c
	$(CC) $(CFLAGS_NOAVX) -o $@ $^ $(LDFLAGS)

# EG-20: MoE expert activation trace cache.
test_eg20_expert: tools/tests/test_eg20_expert.c src/moe/wubu_expert_trace.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-21: Medusa-style tree verification.
test_eg21_tree: tools/tests/test_eg21_tree.c src/wubu_tree_verify.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-23: calibrated attention block pruning.
test_eg23_skipsoftmax: tools/tests/test_eg23_skipsoftmax.c src/wubu_skip_softmax.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-24: EAGLE-3 tri-layer fusion + direct prediction.
test_eg24_eagle3: tools/tests/test_eg24_eagle3.c src/wubu_eagle3.c src/wubu_tree_verify.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-25a: Sequoia-style draft-length sizing.
test_eg25_specfam: tools/tests/test_eg25_specfam.c src/wubu_spec_size.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-26: per-token dynamic activation quantization.
test_eg26_dynact: tools/tests/test_eg26_dynact.c src/wubu_dynact.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-27: ISQ quantize-on-CPU before device load.
test_eg27_isq: tools/tests/test_eg27_isq.c src/wubu_isq_plan.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-28: lazy per-layer KV quantization.
test_eg28_kvquant: tools/tests/test_eg28_kvquant.c src/kv/wubu_kv_lazy.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-29: SHA-256 content-addressed blob store.
test_eg29_blob: tools/tests/test_eg29_blob.c src/wubu_blob_store.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-30: FP8 attention with F32 accumulation.
test_eg30_fp8attn: tools/tests/test_eg30_fp8attn.c src/wubu_fp8_attn.c src/wubu_fp8.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-32a: capacity + micro-batch scheduler.
test_eg32_capacity: tools/tests/test_eg32_capacity.c src/wubu_capacity_sched.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-35: UMA-corrected KV sizing after warmup.
test_eg35_extkv: tools/tests/test_eg35_extkv.c src/wubu_ext_kv.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-36a: OCP FP8 KV round-trip.
test_eg36_fp8kv: tools/tests/test_eg36_fp8kv.c src/wubu_fp8_kv.c src/wubu_fp8.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-37: unified arena with compaction and whole-request admission.
test_eg37_arena: tools/tests/test_eg37_arena.c src/wubu_unified_arena.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-38: page-owning radix with draft-state rollback.
test_eg38_pages: tools/tests/test_eg38_pages.c src/wubu_page_radix.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-39: persistent per-agent state with prefix-digest resume.
test_eg39_agentstate: tools/tests/test_eg39_agentstate.c src/wubu_agent_state.c src/wubu_blob_store.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-40: invalidated-KV draft verification with preemption.
test_eg40_invalidkv: tools/tests/test_eg40_invalidkv.c src/wubu_invalid_kv.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-41: hardware/memory-aware speculative config search.
test_eg41_specsearch: tools/tests/test_eg41_specsearch.c src/wubu_spec_search.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-42: TV acceptance identity and calibration.
test_eg42_tv: tools/tests/test_eg42_tv.c src/wubu_tv_accept.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-43: K4V4 quantized draft KV.
test_eg43_draftkv: tools/tests/test_eg43_draftkv.c src/wubu_draft_kv.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-44: sparse-attention indexer accuracy gate.
# f16 conversion audit: the four hand copies against the vendored owner header. Numbers only -- this is an
# audit of a duplicated concern, and docs/F16-CONVERTER-AUDIT.md records why it cannot be a speed lever.
# IQ2_XS kernel pricing: the shipped 8-wide reduction against the 32-wide one, standalone, with a bit-identity
# check on the same buffer. The engine cannot resolve this ratio -- IQ2_XS is ~17 % of a token.
bench-iq2xs:
	$(CC) $(CFLAGS) -I include -o /tmp/iq2xs_wall tools/iq2xs_wall.c src/quant/gguf_reader.c src/wubu_wall.c src/quant/wubu_dequant_fp4.c src/wubu_fp8.c -lm
	@/tmp/iq2xs_wall

# Role anatomy of a GGUF: every tensor grouped by the part after "blk.N." so a file for an architecture this tree has never
# seen prints ~40 lines instead of 2,000, and a role nobody implemented is visible before a runner fails on it. Grouping,
# not listing, is the point: a 41-layer file is one line per role.
gguf_roles: tools/gguf_roles.c src/quant/gguf_reader.c src/wubu_wall.c src/quant/quantized_dot_generic.c src/quant/wubu_iq_c11.c src/quant/wubu_dequant_fp4.c
	$(CC) $(CFLAGS) -I include -I src -I llama -o $@ tools/gguf_roles.c src/quant/gguf_reader.c src/wubu_wall.c src/quant/quantized_dot_generic.c src/quant/wubu_iq_c11.c src/quant/wubu_dequant_fp4.c -lm

bench_f16_converters: tools/bench/bench_f16_converters.c include/wubu_f16_bits.h
	$(CC) $(CFLAGS) -o $@ tools/bench/bench_f16_converters.c -lm
	@./$@

test_eg44_indexer: tools/tests/test_eg44_indexer.c src/wubu_sparse_indexer.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# --- EG gates that existed as sources but had no build rule (found by a 135-gate sweep: 17 could not be built
# at all). A gate that cannot be built is not a gate, whatever its evidence row says. Deps follow the pattern of
# the EG-111/113/114 rules: the kernel module, the reader that supplies tensors, and the generic quantiser.
test_eg115_cuda_matvec: tools/tests/test_eg115_cuda_matvec.c src/quant/wubu_vecdot_iq.c src/quant/wubu_vecdot_q3_k.c src/quant/wubu_vecdot_q4_0.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/wubu_dequant_fp4.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_eg116_iq4xs: tools/tests/test_eg116_iq4xs.c src/quant/wubu_vecdot_iq4xs.c src/quant/gguf_reader.c src/quant/wubu_iq_c11.o src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/wubu_dequant_fp4.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_eg117_iq2xs: tools/tests/test_eg117_iq2xs.c src/quant/wubu_vecdot_iq2xs.c src/quant/wubu_vecdot_iq2xs_kernels.c src/quant/wubu_iq_c11.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/wubu_dequant_fp4.c
	$(CC) $(CFLAGS) -Illama -o $@ $^ $(LDFLAGS)

test_eg118_inkling_meta: tools/tests/test_eg118_inkling_meta.c legacy/inkling2-cpu/wubu_inkling2_meta.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/wubu_dequant_fp4.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_eg119_fp4_upstream: tools/tests/test_eg119_fp4_upstream.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/wubu_iq_c11.c src/quant/quantized_dot_generic.c src/wubu_wall.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_eg120_iq3_xxs: tools/tests/test_eg120_iq3_xxs.c src/quant/wubu_vecdot_iq3_xxs.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/wubu_dequant_fp4.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_eg121_iq4_xs: tools/tests/test_eg121_iq4_xs.c src/quant/wubu_vecdot_iq4_xs.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/wubu_dequant_fp4.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_eg122_cuda_iq_new: tools/tests/test_eg122_cuda_iq_new.c src/quant/wubu_vecdot_iq3_xxs.c src/quant/wubu_vecdot_iq4_xs.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/wubu_dequant_fp4.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_eg123_layer_kernels: tools/tests/test_eg123_layer_kernels.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_eg124_attn_half: tools/tests/test_eg124_attn_half.c src/quant/wubu_vecdot_iq.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/wubu_dequant_fp4.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_eg126_attn_dev: tools/tests/test_eg126_attn_dev.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_eg127_q8k: tools/tests/test_eg127_q8k.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_eg128_expf: tools/tests/test_eg128_expf.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-131: SHA-256 (FIPS 180-4) known-answer vectors and streaming equality.
test_eg131_sha256: tools/tests/test_eg131_sha256.c src/wubu_sha256.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-133: permanence manifest hash chain (tamper-evident artifact binding).
test_eg133_permanence: tools/tests/test_eg133_permanence.c src/wubu_permanence.c src/wubu_sha256.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-NN gates are opt-in: not wired into the default test tier (matching
# test_eg01..eg133). Run via `make -C src/brain test_egNN`. Linux gate =
# native build+run; mingw target = Makefile.win $(CC) build+run (real Windows
# ABI verified under wine). RFC 7748 6.1 vector 1 gate.
# EG-134: X25519 (RFC 7748) slerm gate - correct Montgomery ladder, RFC 7748 6.1 vector 1.
test_eg134_x25519: ../runtime/wubu_x25519_test.c ../runtime/wubu_x25519.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)
	./$@

# EG-135: AEAD (RFC 8439 §2.8.2, one-shot + streaming) + HKDF-SHA-256 (RFC 5869).
# The test includes the chacha .c for the opaque streaming context; hkdf+sha256
# are linked separately (-Isrc resolves the included .c and headers).
test_eg135_crypto: tools/tests/test_eg135_crypto.c src/wubu_hkdf.c src/wubu_sha256.c
	$(CC) $(CFLAGS) -Iinclude -Isrc -o $@ $^ $(LDFLAGS)
	./$@

# EG-136: secure channel (ephemeral X25519 + HKDF-SHA-256 + ChaCha20-Poly1305).
# Reuses ../runtime/wubu_x25519.c and the tree's chacha/hkdf/sha256 primitives.
test_eg136_secure_channel: tools/tests/test_eg136_secure_channel.c src/wubu_secure_channel.c src/wubu_chacha20poly1305.c src/wubu_hkdf.c src/wubu_sha256.c ../runtime/wubu_x25519.c
	$(CC) $(CFLAGS) -Iinclude -Isrc -I../runtime -o $@ $^ $(LDFLAGS)
	./$@

# EG-137: Noise IK handshake (SHA256/ChaChaPoly/25519) + transport, gated against
# the official Noise_IK_25519_ChaChaPoly_SHA256 vector (noise-c); rejects a wrong
# remote static, an impostor responder, and transport tamper/replay. Reuses the
# tree's x25519/chacha/hkdf/sha256 primitives.
test_eg137_noise_ik: tools/tests/test_eg137_noise_ik.c src/wubu_noise_ik.c src/wubu_chacha20poly1305.c src/wubu_hkdf.c src/wubu_sha256.c ../runtime/wubu_x25519.c
	$(CC) $(CFLAGS) -Iinclude -Isrc -I../runtime -o $@ $^ $(LDFLAGS)
	./$@

# EG-132: DRY suffix-continuation penalty (arXiv:2608.22761 Eq. 1 / App. A).
test_eg132_dry: tools/tests/test_eg132_dry.c src/wubu_dry.c src/wubu_sampler_chain.c
	$(CC) $(CFLAGS_NOAVX) -o $@ $^ $(LDFLAGS)

# EG-45a: low-rank key approximation.
test_eg45_lowrank: tools/tests/test_eg45_lowrank.c src/wubu_lowrank_kv.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-101: SQ build agreement/KL gate.
test_eg101_sq_agreement: tools/tests/test_eg101_sq_agreement.c src/wubu_sq_agreement.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-102: MX8 block microscaling.
test_eg102_mx8: tools/tests/test_eg102_mx8.c src/wubu_mx8.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-103: zero-logits D2H handoff.
test_eg103_zero_logits: tools/tests/test_eg103_zero_logits.c src/wubu_zero_logits.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-104: W=4 Markov beam-tree branch selection.
test_eg104_markov_tree: tools/tests/test_eg104_markov_tree.c src/wubu_markov_w4.c src/wubu_tree_verify.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-47: INT8 host-tier KV row-local record.
test_eg47_hostkv: tools/tests/test_eg47_hostkv.c src/wubu_hostkv.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-48: nested W4 draft inside W8 target.
test_eg48_bitnest: tools/tests/test_eg48_bitnest.c src/wubu_bitnest.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-49: progressive KV code: 8-bit store / 4-bit fetch.
test_eg49_readkv: tools/tests/test_eg49_readkv.c src/wubu_readkv.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-50: concurrent SSD expert reads + async H2D.
test_eg50_ssdexpert: tools/tests/test_eg50_ssdexpert.c src/wubu_ssd_expert.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-52: sequence-model expert residency.
test_eg52_seqmoe: tools/tests/test_eg52_seqmoe.c src/moe/wubu_seqmoe.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-51: SPICE confidence routing + accuracy-gated surrogate.
test_eg51_spice: tools/tests/test_eg51_spice.c src/wubu_spice.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-53: RocketKV training-free prompt-KV eviction.
test_eg53_rocketkv: tools/tests/test_eg53_rocketkv.c src/wubu_rocketkv.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-54: block-sparse proxy routes.
test_eg54_proxy: tools/tests/test_eg54_proxy.c src/wubu_proxy_route.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-55: UNO gated-LoRA drafter + lossless Psi-Spec sampling.
test_eg55_uno: tools/tests/test_eg55_uno.c src/wubu_uno.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-56: DFlash block-diffusion drafting.
test_eg56_dflash: tools/tests/test_eg56_dflash.c src/wubu_dflash.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-57: FR-Spec frequency-ranked draft head.
test_eg57_frspec: tools/tests/test_eg57_frspec.c src/wubu_frspec.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-58: SpecPrefill draft-attention prompt compression.
test_eg58_specprefill: tools/tests/test_eg58_specprefill.c src/wubu_specprefill.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-59: online speculative decoding.
test_eg59_online: tools/tests/test_eg59_online.c src/wubu_online_sd.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-60: LayerSkip layer dropout + exit-cache remainder.
test_eg60_layerskip: tools/tests/test_eg60_layerskip.c src/wubu_layerskip.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-61: block verification with distribution-exact correction.
test_eg61_blockverify: tools/tests/test_eg61_blockverify.c src/wubu_blockverify.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-62: DSpark correction/confidence/budget.
test_eg62_dspark: tools/tests/test_eg62_dspark.c src/wubu_dspark.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-63: SpecQuant precision routing.
test_eg63_specquant: tools/tests/test_eg63_specquant.c src/quant/wubu_specquant.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-64: MemSpec memory-aware draft scheduling.
test_eg64_memspec: tools/tests/test_eg64_memspec.c src/wubu_memspec.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-65: LeanStream partial-result streaming.
test_eg65_leanstream: tools/tests/test_eg65_leanstream.c src/wubu_leanstream.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-66a: TensorFold disk prefix snapshot round-trip.
test_eg66_tensorfold: tools/tests/test_eg66_tensorfold.c src/wubu_tensorfold.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-67: titan-engine tiered expert planning.
test_eg67_titan: tools/tests/test_eg67_titan.c src/wubu_titan.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-68: Strata host/launch/split-KV gate.
test_eg68_strata: tools/tests/test_eg68_strata.c src/wubu_strata.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-87: expected-value speculative depth gate.
test_eg87_ev_depth: tools/tests/test_eg87_ev_depth.c src/wubu_ev_depth.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-88: adaptive candidate length gate.
test_eg88_adapt_len: tools/tests/test_eg88_adapt_len.c src/wubu_adapt_len.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-91: pointer-jumping tree acceptance gate.
test_eg91_tree_accept: tools/tests/test_eg91_tree_accept.c src/wubu_tree_accept.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-95: closed-loop prefetch depth gate.
test_eg95_prefetch_feedback: tools/tests/test_eg95_prefetch_feedback.c src/wubu_prefetch_feedback.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-97: overflow-class memory margin gate.
test_eg97_reclaim_margin: tools/tests/test_eg97_reclaim_margin.c src/wubu_reclaim_margin.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-69: checkpoint+input-buffer SSM rollback gate.
test_eg69_replayssm: tools/tests/test_eg69_replayssm.c src/wubu_replay_ssm.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-89: position-keyed exponential-race sampling gate.
test_eg89_keyed_sample: tools/tests/test_eg89_keyed_sample.c src/wubu_keyed_sample.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-94: empirical tree-ordering acceptance table gate.
test_eg94_accept_table: tools/tests/test_eg94_accept_table.c src/wubu_accept_table.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-92: two-level quantized pre-verify then exact commit gate.
test_eg92_two_level_verify: tools/tests/test_eg92_two_level_verify.c src/wubu_two_level_verify.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-93: bounded-checkpoint KV prefix rollback gate.
test_eg93_kv_rollback: tools/tests/test_eg93_kv_rollback.c src/kv/wubu_kv_rollback.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-96: cross-layer early expert read gate.
test_eg96_early_expert: tools/tests/test_eg96_early_expert.c src/wubu_early_expert.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-98: batched expert H2D upload gate.
test_eg98_batch_h2d: tools/tests/test_eg98_batch_h2d.c src/wubu_batch_h2d.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-100: measured layer probe pricing gate.
test_eg100_layer_probe: tools/tests/test_eg100_layer_probe.c src/wubu_layer_probe.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-70: output-exactness certificate gate.
test_eg70_cert: tools/tests/test_eg70_cert.c src/wubu_exact_cert.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-90: EAGLE-2 confidence-shaped dynamic tree gate.
test_eg90_dynamic_tree: tools/tests/test_eg90_dynamic_tree.c src/wubu_dynamic_tree.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-99: content-addressed conversation blocks gate.
test_eg99_conv_blocks: tools/tests/test_eg99_conv_blocks.c src/wubu_conv_store.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-34: typical-p + watermark logits processors gate.
test_eg34_logits: tools/tests/test_eg34_logits.c src/wubu_logits_proc.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-71: shared rolling-hash n-gram pool gate.
test_eg71_ngram_pool: tools/tests/test_eg71_ngram_pool.c src/wubu_ngram_pool.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-72: k4v n-gram map gate.
test_eg72_ngram_map: tools/tests/test_eg72_ngram_map.c src/wubu_ngram_map.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-74: candidate selector with p-min cut gate.
test_eg74_selector: tools/tests/test_eg74_selector.c src/wubu_candidate_selector.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-76: cross-layer DSA index reuse gate.
test_eg76_index_reuse: tools/tests/test_eg76_index_reuse.c src/wubu_index_reuse.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-78: constant novice expert substitution gate.
test_eg78_expert_sub: tools/tests/test_eg78_expert_sub.c src/moe/wubu_expert_sub.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-80: entropy-gated rejection deferral gate.
test_eg80_fly: tools/tests/test_eg80_fly.c src/wubu_fly_defer.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-83: POD split-K workspace and aux reuse gate.
test_eg83_pod_plan: tools/tests/test_eg83_pod_plan.c src/wubu_pod_plan.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-82: Engram conditional-memory gate.
test_eg82_engram: tools/tests/test_eg82_engram.c src/wubu_cond_mem.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-85: stateless Sylvester-Hadamard rotation gate (existing module).
test_eg85_hadamard: tools/tests/test_eg85_hadamard.c src/wubu_hadamard.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-84: AWQ uint4 group scale/zero-point gate.
test_eg84_awq: tools/tests/test_eg84_awq.c src/wubu_awq.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-79: Stream-K partition and partial-sum fixup gate.
test_eg79_streamk: tools/tests/test_eg79_streamk.c src/wubu_streamk.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-77: V-residual attention gate.
test_eg77_vc_attn: tools/tests/test_eg77_vc_attn.c src/wubu_vc_attn.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-81: checkpoint-native shared-KV drafting gate.
test_eg81_dfly: tools/tests/test_eg81_dfly.c src/wubu_dfly.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-75: sparse-KV retrieval lifecycle gate.
test_eg75_sparse_retrieve: tools/tests/test_eg75_sparse_retrieve.c src/wubu_sparse_retrieve.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-73: suffix decoding from finished-request corpus gate.
test_eg73_suffix_spec: tools/tests/test_eg73_suffix_spec.c src/wubu_suffix_spec.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-73b: corpus suffix drafter -- frequency proposal + per-slot acceptance.
test_eg73b_suffix_draft: tools/tests/test_eg73b_suffix_draft.c src/wubu_suffix_draft.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-25b: token recycling from verified chains.
test_eg25_recycle: tools/tests/test_eg25_recycle.c src/wubu_token_recycle.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-36b: MoE expert LRFU/ClassLRU cache gate.
test_eg36_expert_cache: tools/tests/test_eg36_expert_cache.c src/moe/wubu_expert_cache.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-25c: DAG verification of shared draft prefixes.
test_eg25_dag_verify: tools/tests/test_eg25_dag_verify.c src/wubu_dag_verify.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-25d: relaxed speculative verification gate.
test_eg25_relaxed: tools/tests/test_eg25_relaxed.c src/wubu_relaxed_verify.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-32b: long-lived compact session gate.
test_eg32_compact_session: tools/tests/test_eg32_compact_session.c src/wubu_compact_session.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-39b: model surgery planner gate.
test_eg39_surgery: tools/tests/test_eg39_surgery.c src/wubu_model_surgery.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-45b: variable-bit packed VQ gate.
test_eg45_varbit_vq: tools/tests/test_eg45_varbit_vq.c src/wubu_varbit_vq.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-44b: GQA grouping for sparse index gate.
test_eg44_gqa_index: tools/tests/test_eg44_gqa_index.c src/wubu_gqa_index.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-45c: coordinated expert layer staging gate.
test_eg45_expert_stage: tools/tests/test_eg45_expert_stage.c src/moe/wubu_expert_stage.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-66c: AOT kernel pack selector gate.
test_eg66_aot_pack: tools/tests/test_eg66_aot_pack.c src/wubu_aot_pack.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-66b: adaptive draft cap gate.
test_eg66_adaptive_cap: tools/tests/test_eg66_adaptive_cap.c src/wubu_adaptive_cap.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-66d: kv8 INT8 K/V codec gate.
test_eg66_kv8: tools/tests/test_eg66_kv8.c src/kv/wubu_kv8.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-39c: adaptive agent speculation gate.
test_eg39_agent_spec: tools/tests/test_eg39_agent_spec.c src/wubu_agent_spec.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-25e: SpecTr candidate mass selection gate.
test_eg25_spectr: tools/tests/test_eg25_spectr.c src/wubu_spectr_select.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-105: loop-aware expert placement gate.
test_eg105_loop_place: tools/tests/test_eg105_loop_place.c src/wubu_loop_place.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-106: benchmark statistics gate.
test_eg106_bench_stats: tools/tests/test_eg106_bench_stats.c src/wubu_bench_stats.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-107: contiguous virtual KV + demand physical mapping gate.
test_eg107_virt_kv: tools/tests/test_eg107_virt_kv.c src/wubu_virt_kv.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-108: LMCache-style KV connector gate.
test_eg108_kv_connector: tools/tests/test_eg108_kv_connector.c src/kv/wubu_kv_connector.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-109: table-free E4M3 arithmetic decode gate.
test_eg114_q3_k: tools/tests/test_eg114_q3_k.c src/quant/wubu_vecdot_q3_k.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/wubu_dequant_fp4.c
	$(CC) $(CFLAGS) -o $@ $^ -lm

test_eg113_q4_0: tools/tests/test_eg113_q4_0.c src/quant/wubu_vecdot_q4_0.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/wubu_dequant_fp4.c
	$(CC) $(CFLAGS) -o $@ $^ -lm

test_eg111_iq_fused: tools/tests/test_eg111_iq_fused.c src/quant/wubu_vecdot_iq.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/wubu_dequant_fp4.c
	$(CC) $(CFLAGS) -o $@ $^ -lm

test_eg110_residency: tools/tests/test_eg110_residency.c src/wubu_residency.c
	$(CC) $(CFLAGS) -o $@ $^ -lm

test_eg109_fp8_shift: tools/tests/test_eg109_fp8_shift.c src/wubu_fp8_shift.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-12: composable sampler chain.
test_eg12_sampler: tools/tests/test_eg12_sampler.c src/wubu_sampler_chain.c src/wubu_dry.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-11: grammar automaton with batched masks and jump-forward.
test_eg11_grammar: tools/tests/test_eg11_grammar.c src/wubu_grammar_fsm.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-10: shared admission validator with token budget.
test_eg10_admit: tools/tests/test_eg10_admit.c src/wubu_admission.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-09: overlapping scheduler with a one-step deferred result queue.
test_eg09_overlap: tools/tests/test_eg09_overlap.c src/wubu_overlap_sched.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-08: RadixAttention-style prefix tree with LRU eviction.
test_eg08_radix: tools/tests/test_eg08_radix.c src/wubu_radix_cache.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-07: SSD sliding-window row reuse with coalesced reads.
test_eg07_row_reuse: tools/tests/test_eg07_row_reuse.c src/wubu_ssd_row_reuse.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-06: FlexGen-style placement solver + zigzag schedule.
test_eg06_plan: tools/tests/test_eg06_plan.c src/wubu_offload_plan.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-05: neuron-cluster predictor + cluster I/O accounting.
test_eg05_neuron: tools/tests/test_eg05_neuron.c src/wubu_neuron_cluster.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-04: attention sinks pin the first N KV positions in SWA reclaim.
test_eg04_attention_sink: tools/tests/test_eg04_attention_sink.c src/wubu_swa_reclaim.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-03: metadata-first VRAM planner.
test_eg03_vram_plan: tools/tests/test_eg03_vram_plan.c src/wubu_vram_plan.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# EG-02: GGUF tokenizer metadata completeness. Fixture generated by
# tools/make_tok_meta_fixture.py; gate runs from the repo root.
test_eg02_tok_meta: tools/tests/test_eg02_tok_meta.c src/wubu_gguf_tokenizer.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

# Engine aggregation gates: vLLM-style iteration-level batching and
# SGLang-style cross-request prefix KV reuse. Sources are listed directly so
# the gate does not depend on an implicit object rule.
test_contbatch: tools/tests/test_continuous_batching.c src/wubu_scheduler.c src/wubu_continuous_batching.c src/wubu_contbatch.c src/wubu_paged_kv.c src/wubu_prefix_cache.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_prefix_reuse: tools/tests/test_prefix_reuse.c src/wubu_prefix_cache.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_harness_bandit: tools/tests/test_harness_bandit.c src/wubu_harness_bandit.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_ttc_budget: tools/tests/test_ttc_budget.c src/wubu_ttc_budget.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_kv_alloc_exact: tools/tests/test_kv_alloc_exact.c src/kv/wubu_kv_exact.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_swa_reclaim: tools/tests/test_swa_reclaim.c src/wubu_swa_reclaim.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_spec_budget: tools/tests/test_spec_budget.c src/wubu_spec_budget.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_spec_seed: tools/tests/test_spec_seed.c src/wubu_spec_seed.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_spec_constrained: tools/tests/test_spec_constrained.c src/wubu_spec_constrained.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_kernel_identity: tools/tests/test_kernel_identity.c src/wubu_kernel_spec.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_kv_qfmt: tools/tests/test_kv_qfmt.c src/kv/wubu_kv_qfmt.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_kv_fetch: tools/tests/test_kv_fetch.c src/kv/wubu_kv_fetch.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_simd_quant: tools/tests/test_simd_quant.c src/quant/wubu_simd_quant.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_diffusion_sampler: tools/tests/test_diffusion_sampler.c src/wubu_diff_sampler.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_state_version: tools/tests/test_state_version.c src/wubu_state_version.o
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

test_gemma4_gpu: tools/tests/test_gemma4.c $(MODEL_OBJ) src/wubu_gemma4_model.o src/gpu_gemma4_forward.o src/gpu_quant_matmul.o src/gpu_quant_matmul_row_major.o src/cuda_kernels.o src/flash_attn_q4_0_opt.o src/flash_attn_q4_0_prefill_opt.o
	$(CXX) $(CFLAGS) $(CUDA_INC) -DGPU_SUPPORT -o $@ tools/tests/test_gemma4.c $(MODEL_OBJ) src/wubu_gemma4_model.o src/gpu_gemma4_forward.o src/gpu_quant_matmul.o src/gpu_quant_matmul_row_major.o src/cuda_kernels.o src/flash_attn_q4_0_opt.o src/flash_attn_q4_0_prefill_opt.o $(LDFLAGS) -L/usr/local/cuda-13.3/targets/x86_64-linux/lib -lcublas -lcudart -lstdc++

gen_text_gemma4: tools/gen/gen_text_gemma4.c $(MODEL_OBJ) src/wubu_gemma4_model.o
	$(CC) $(CFLAGS) -o $@ tools/gen/gen_text_gemma4.c $(MODEL_OBJ) src/wubu_gemma4_model.o $(LDFLAGS)

gen_text_gemma4_gpu: tools/gen/gen_text_gemma4.c src/wubu_gemma4_model.o src/quant/gguf_reader.o src/quant/quantized_matmul.o src/quant/quantized_dot_generic.o src/gpu_gemma4_forward.o src/gpu_quant_matmul.o src/gpu_quant_matmul_row_major.o src/cuda_kernels.o src/flash_attn_q4_0_opt.o src/flash_attn_q4_0_prefill_opt.o
	$(CXX) $(CFLAGS) $(CUDA_INC) -DGPU_SUPPORT -o $@ tools/gen/gen_text_gemma4.c src/wubu_gemma4_model.o src/quant/gguf_reader.o src/quant/quantized_matmul.o src/quant/quantized_dot_generic.o src/gpu_gemma4_forward.o src/gpu_quant_matmul.o src/gpu_quant_matmul_row_major.o src/cuda_kernels.o src/flash_attn_q4_0_opt.o src/flash_attn_q4_0_prefill_opt.o $(LDFLAGS) -L/usr/local/cuda-13.3/targets/x86_64-linux/lib -lcublas -lcudart -lstdc++

clean:
	rm -f test_nested_ssm test_poincare_ssm test_poincare_gqa load_model test_model test_gpu tokenize_corpus test_moe test_moe_hyperbolic train_real bench_e2e verify_iq2s inspect_iq2s inspect_model train_backprop train_gpu test_gpu_poincare test_rsgd test_backward test_cpu_timing infer_moe infer_moe_lazy infer_unified infer_vision infer_poincare infer_vision_gpu test_256k test_kv_cache test_tst test_nested_moe_router_backward tailslayer test_iq2_dequant test_iq2_xxs_dot test_gemma4 test_gemma4_gpu gen_text_gemma4 gen_text_gemma4_gpu src/*.o tools/*.o tools/*/*.o

# The float16 oracle: high/low halves combined by byte order, every rule of binary16 asserted, and the
# gate is mutation-proven (a wrong exponent bias and swapped halves both fail it).
test_f16_oracle:
	gcc -O2 -std=c11 -Wall -Wextra -o f16_oracle_test tools/f16_oracle.c -lm
	./f16_oracle_test --selftest
oracle_diff_bin: tools/oracle_diff.c
	gcc -O2 -std=c11 -Wall -Wextra -o oracle_diff tools/oracle_diff.c -lm

test_oracle_diff: oracle_diff_bin
	@echo "oracle_diff built (needs a logits dump + fixture; run: ./oracle_diff <eng.f32> <oracle.f64> <n_pos> <n_vocab> <tol>)"

# IQ2_S vs its AVX2 q8_K kernel, judged against a DOUBLE reference built from the dequantiser on the same Q8_K blocks.
# Two separate questions, because they have different answers: the kernel must be exact (sum rel ~1e-7), and the
# activation quantisation is a deliberate trade (measured 8.5e-03 on random data). A faster kernel that returns
# different numbers is not a candidate, so this gate exists before any wiring.
# panel arithmetic vs a float64 reference on identical activations (builds standalone, no engine)
iq2_panel_gemm_probe_bin: tools/iq2_panel_gemm_probe.c src/quant/wubu_iq2_panel.c src/quant/dequant_iq2_xxs.c
	$(CC) $(CFLAGS) -Iinclude -Isrc -Illama -o $@ $^ -lm

test_iq2s_q8_bin: tools/tests/test_iq2s_q8.c $(CORE_OBJ) src/wubu_dry.c
	$(CC) $(CFLAGS) -o $@ tools/tests/test_iq2s_q8.c $(CORE_OBJ) src/wubu_dry.c $(LDFLAGS)

.PHONY: test_iq2s_q8
test_iq2s_q8: test_iq2s_q8_bin
	./test_iq2s_q8_bin 64

bench_dot_iq2s_bin: tools/bench/bench_dot_iq2s.c $(CORE_OBJ)
	$(CC) $(CFLAGS) -o $@ tools/bench/bench_dot_iq2s.c $(CORE_OBJ) $(LDFLAGS)

# The CUDA object had NO rule: `make build/wubu_cuda_iq2.o` answered "Nothing to be done" and "No rule to make target",
# so edits to wubu_cuda_iq2.cu were never compiled and the engine linked a stale artifact. PTX (compute_86) is emitted
# as well as SASS because this host's card is sm_120: the driver JITs the PTX, the sm_86 cubin is for older cards.
build/wubu_cuda_iq2.o: src/wubu_cuda_iq2.cu
	@mkdir -p build
	$(NVCC) $(NVCC_FLAGS) -gencode arch=compute_86,code=compute_86 -c -o $@ $<

# tools/model_arch_probe.c existed with no build rule -- a probe that cannot be run is the same class of bug as a code
# path with no caller. Deliberately minimal: gguf metadata + arch dispatch only, no Vulkan lane, so it links fast and
# can be pointed at a HEADER-ONLY download of a 20 GB model (curl -r 0-4000000) to answer "can we even open this".
model_arch_probe: tools/model_arch_probe.c src/wubu_model_arch.c src/wubu_wall.c \
             src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/quant/quantized_matmul.c \
             src/quant/wubu_iq_c11.c src/quant/dequant_iq2_xxs.c src/quant/wubu_dequant_fp4.c src/quant/wubu_q8_dot.c \
             src/quant/wubu_vecdot_dispatch.c src/quant/wubu_vecdot_iq.c src/quant/wubu_vecdot_iq2xs.c src/quant/wubu_vecdot_iq2xs_kernels.c src/quant/wubu_vecdot_iq3_xxs.c src/quant/wubu_vecdot_iq4_xs.c src/quant/wubu_vecdot_iq4xs.c src/quant/wubu_vecdot_q3_k.c src/quant/wubu_vecdot_q4_0.c \
             src/wubu_dims.c src/wubu_dims_gpu_stub.c
	$(CC) $(CFLAGS) -fopenmp -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -lm -lpthread

# Gate for the Mamba-2 scan core: float path vs its double-precision reference, plus state carry across calls.
mamba2_test: tools/mamba2_test.c src/wubu_mamba2.c
	$(CC) $(CFLAGS) -Iinclude -o $@ $^ $(LDFLAGS) -lm

# Gate for the sparse indexer's selection core: heap top-k vs brute force, dense ties included.
topk_test: tools/topk_test.c src/wubu_topk.c
	$(CC) $(CFLAGS) -Iinclude -o $@ $^ $(LDFLAGS) -lm

# Gate for the Lightning Indexer: scores vs a double reference, pooling vs a direct average.
indexer_test: tools/indexer_test.c src/wubu_indexer.c
	$(CC) $(CFLAGS) -Iinclude -o $@ $^ $(LDFLAGS) -lm

# Geometry contract for a Mamba-2 layer (conv covers x+B+C, d_in_proj = d_inner + conv_dim + dt_rank).
mamba2_geom_test: tools/mamba2_geom_test.c src/wubu_mamba2.c
	$(CC) $(CFLAGS) -Iinclude -o $@ $^ $(LDFLAGS) -lm

# Gate for the Gated DeltaNet step (Qwen4's recurrent layers): float vs double reference, state carry.
gdn_test: tools/gdn_test.c src/wubu_gdn.c
	$(CC) $(CFLAGS) -Iinclude -o $@ $^ $(LDFLAGS) -lm

# Gate for Gated DeltaNet preprocessing: qkvz split, 4-tap conv over qkv only, silu, L2 norms.
gdn_prep_test: tools/gdn_prep_test.c src/wubu_gdn_prep.c
	$(CC) $(CFLAGS) -Iinclude -o $@ $^ $(LDFLAGS) -lm

# Gate for Qwen4 hyper-connections: pre-mix vs double ref, combine properties.
hc_test: tools/hc_test.c src/wubu_hc.c
	$(CC) $(CFLAGS) -Iinclude -o $@ $^ $(LDFLAGS) -lm

# Gate for Qwen4 MoE routing (softmax -> top-8 -> renorm) and the shared-expert scalar gate.
moe_test: tools/moe_test.c src/moe/wubu_moe.c src/wubu_topk.c
	$(CC) $(CFLAGS) -Iinclude -o $@ $^ $(LDFLAGS) -lm

# Structural gate for the composed Qwen4 recurrent layer (identity, determinism, canaries).
q4_layer_test: tools/q4_layer_test.c src/wubu_q4_ffn.c src/wubu_q4_attn.c src/wubu_qwen4_layer.c src/wubu_hc.c src/wubu_gdn.c src/wubu_gdn_prep.c src/moe/wubu_moe.c src/wubu_topk.c src/wubu_ops.c src/quant/quantized_matmul.c src/wubu_dims.c src/quant/gguf_byte.c src/quant/wubu_vecdot_iq.c src/quant/quantized_dot_generic.c src/wubu_dims_gpu_stub.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/wubu_act_quant.c src/quant/dequant_iq2_xxs.c src/quant/wubu_vecdot_q4_0.c src/quant/wubu_vecdot_iq4xs.c src/quant/wubu_vecdot_iq2xs.c src/quant/wubu_vecdot_iq2xs_kernels.c src/quant/wubu_vecdot_q3_k.c src/wubu_wall.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_iq_c11.c src/kv/wubu_kv_q8.c src/wubu_tqvec.c src/wubu_gguf_tokenizer.c src/wubu_tokenizer.c src/wubu_spawn.c src/quant/gguf_meta.c src/quant/gguf_tensor.c src/moe/wubu_moe_group.c src/quant/wubu_iq2_panel.c
	$(CC) $(CFLAGS) -Werror=implicit-function-declaration -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -lm

# Bind the published Qwen4-35B-A3B GGUF's blk.N tensors to the engine's layer geometry (no arithmetic).
# Run ONE real Qwen4 recurrent layer on the published weights (dequantises blk.N, no oracle yet).
q4_model: tools/q4_model.c src/quant/dequant_iq4nl.c src/wubu_ple.c src/wubu_q4_attn.c src/wubu_qwen4_layer.c src/wubu_q4_ffn.c src/wubu_hc.c src/wubu_gdn.c src/wubu_gdn_prep.c src/moe/wubu_moe.c src/wubu_topk.c src/quant/gguf_reader.c src/quant/wubu_iq_c11.c src/wubu_wall.c src/quant/wubu_dequant_fp4.c src/quant/quantized_dot_generic.c src/quant/dequant_iq2_xxs.c src/wubu_ops.c src/wubu_dims.c src/wubu_dims_gpu_stub.c src/quant/quantized_matmul.c src/quant/wubu_vecdot_dispatch.c src/quant/wubu_vecdot_iq2xs.c src/quant/wubu_vecdot_iq2xs_kernels.c src/quant/wubu_vecdot_iq3_xxs.c src/quant/wubu_vecdot_iq4_xs.c src/quant/wubu_vecdot_iq4xs.c src/quant/wubu_vecdot_iq.c src/quant/wubu_vecdot_q3_k.c src/quant/wubu_vecdot_q4_0.c
	$(CC) $(CFLAGS) -Werror=implicit-function-declaration -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -lm

q4_attn_layer: tools/q4_attn_layer.c src/wubu_q4_attn.c src/wubu_qwen4_layer.c src/wubu_gdn.c src/wubu_gdn_prep.c src/wubu_q4_ffn.c src/wubu_hc.c src/moe/wubu_moe.c src/wubu_topk.c src/quant/gguf_reader.c src/quant/wubu_iq_c11.c src/wubu_wall.c src/quant/wubu_dequant_fp4.c src/quant/quantized_dot_generic.c src/quant/dequant_iq2_xxs.c
	$(CC) $(CFLAGS) -Werror=implicit-function-declaration -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -lm

q4_head_parity: tools/q4_head_parity.c src/wubu_hc.c src/quant/gguf_reader.c src/quant/wubu_iq_c11.c src/wubu_wall.c src/quant/wubu_dequant_fp4.c src/quant/quantized_dot_generic.c src/quant/dequant_iq2_xxs.c
	$(CC) $(CFLAGS) -Werror=implicit-function-declaration -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -lm

q4_idx_parity: tools/q4_idx_parity.c src/quant/gguf_reader.c src/quant/wubu_iq_c11.c src/wubu_wall.c src/quant/wubu_dequant_fp4.c src/quant/quantized_dot_generic.c src/quant/dequant_iq2_xxs.c
	$(CC) $(CFLAGS) -Werror=implicit-function-declaration -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -lm

q4_wo_parity: tools/q4_wo_parity.c src/quant/gguf_reader.c src/quant/wubu_iq_c11.c src/wubu_wall.c src/quant/wubu_dequant_fp4.c src/quant/quantized_dot_generic.c src/quant/dequant_iq2_xxs.c
	$(CC) $(CFLAGS) -Werror=implicit-function-declaration -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -lm

q4_attn2_parity: tools/q4_attn2_parity.c
	$(CC) $(CFLAGS) -Iinclude -Isrc -o $@ $^ $(LDFLAGS) -lm

q4_rope_parity: tools/q4_rope_parity.c
	$(CC) $(CFLAGS) -Iinclude -Isrc -o $@ $^ $(LDFLAGS) -lm

q4_attn_parity: tools/q4_attn_parity.c src/quant/gguf_reader.c src/quant/wubu_iq_c11.c src/wubu_wall.c src/quant/wubu_dequant_fp4.c src/quant/quantized_dot_generic.c src/quant/dequant_iq2_xxs.c
	$(CC) $(CFLAGS) -Werror=implicit-function-declaration -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -lm

q4_ple_step: tools/q4_ple_step.c src/wubu_ple.c src/quant/dequant_iq4nl.c src/quant/gguf_reader.c src/quant/wubu_iq_c11.c src/wubu_wall.c src/quant/wubu_dequant_fp4.c src/quant/quantized_dot_generic.c src/quant/dequant_iq2_xxs.c
	$(CC) $(CFLAGS) -Werror=implicit-function-declaration -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -lm

q4_ple_gate: tools/q4_ple_gate.c src/quant/gguf_reader.c src/quant/wubu_iq_c11.c src/wubu_wall.c src/quant/wubu_dequant_fp4.c src/quant/quantized_dot_generic.c src/quant/dequant_iq2_xxs.c
	$(CC) $(CFLAGS) -Werror=implicit-function-declaration -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -lm

q4_ple_hash: tools/q4_ple_hash.c src/quant/dequant_iq4nl.c src/quant/gguf_reader.c src/quant/wubu_iq_c11.c src/wubu_wall.c src/quant/wubu_dequant_fp4.c src/quant/quantized_dot_generic.c src/quant/dequant_iq2_xxs.c
	$(CC) $(CFLAGS) -Werror=implicit-function-declaration -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -lm

q4_ffn_parity: tools/q4_ffn_parity.c src/wubu_q4_ffn.c src/moe/wubu_moe.c src/wubu_topk.c src/quant/gguf_reader.c src/quant/wubu_iq_c11.c src/wubu_wall.c src/quant/wubu_dequant_fp4.c src/quant/quantized_dot_generic.c src/quant/dequant_iq2_xxs.c
	$(CC) $(CFLAGS) -Werror=implicit-function-declaration -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -lm

q4_gdn_parity: tools/q4_gdn_parity.c src/wubu_gdn.c src/quant/gguf_reader.c src/quant/wubu_iq_c11.c src/wubu_wall.c src/quant/wubu_dequant_fp4.c src/quant/quantized_dot_generic.c src/quant/dequant_iq2_xxs.c
	$(CC) $(CFLAGS) -Werror=implicit-function-declaration -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -lm

q4_sampler_gate: tools/q4_sampler_gate.c src/wubu_sampler_chain.c
	$(CC) $(CFLAGS) -o $@ tools/q4_sampler_gate.c src/wubu_sampler_chain.c $(LDFLAGS) -lm

q4_layer_run: tools/q4_layer_run.c src/wubu_q4_ffn.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/wubu_dequant_fp4.c src/quant/dequant_iq2_xxs.c src/quant/wubu_iq_c11.c src/wubu_q4_attn.c src/wubu_qwen4_layer.c src/wubu_hc.c src/wubu_gdn.c src/wubu_gdn_prep.c src/moe/wubu_moe.c src/wubu_topk.c src/wubu_ops.c src/wubu_dims.c src/wubu_dims_gpu_stub.c src/quant/quantized_matmul.c src/quant/wubu_vecdot_dispatch.c src/quant/wubu_vecdot_iq2xs.c src/quant/wubu_vecdot_iq2xs_kernels.c src/quant/wubu_vecdot_iq3_xxs.c src/quant/wubu_vecdot_iq4_xs.c src/quant/wubu_vecdot_iq4xs.c src/quant/wubu_vecdot_iq.c src/quant/wubu_vecdot_q3_k.c src/quant/wubu_vecdot_q4_0.c
	$(CC) $(CFLAGS) -Werror=implicit-function-declaration -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -lm -fopenmp

q4_bind: tools/q4_bind.c src/wubu_q4_ffn.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/wubu_dequant_fp4.c src/quant/dequant_iq2_xxs.c src/quant/wubu_iq_c11.c src/moe/wubu_moe.c src/wubu_topk.c src/wubu_gdn.c src/wubu_gdn_prep.c src/wubu_hc.c src/wubu_q4_attn.c src/wubu_qwen4_layer.c
	$(CC) $(CFLAGS) -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -lm

# Gate for grouped-query attention over selected spans (Qwen4's attention layers).
gqa_test: tools/gqa_test.c src/wubu_gqa.c
	$(CC) $(CFLAGS) -Iinclude -o $@ $^ $(LDFLAGS) -lm

# Gate for partial rotary embedding (Qwen4: 64 of 256 dims, rotate_half).
rope_test: tools/rope_test.c src/wubu_rope.c
	$(CC) $(CFLAGS) -Iinclude -o $@ $^ $(LDFLAGS) -lm

# Gate for per-head RMS norm and KV pooling (Qwen4 attention layers).
attn_prep_test: tools/attn_prep_test.c src/wubu_attn_prep.c
	$(CC) $(CFLAGS) -Iinclude -o $@ $^ $(LDFLAGS) -lm

# Gate for the attention q|gate/k/v projection chain (interleaved q+gate, norms, IMROPE).
attn_qkv_test: tools/attn_qkv_test.c src/wubu_attn_qkv.c src/wubu_attn_prep.c src/wubu_rope.c
	$(CC) $(CFLAGS) -Iinclude -o $@ $^ $(LDFLAGS) -lm

# Crossover probe: activations per dispatch at which the card beats the CPU (Q6_K, synthetic weights).
# The oracle (in2_dot_q6k_f32) lives in gguf_reader.c, which pulls a dependency graph this probe does not use.
# -ffunction-sections + --gc-sections drop the unreferenced functions instead of dragging in the whole engine.
block_iso: tools/block_iso.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -g -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan

vk_xover: tools/vk_xover.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan

vk_q8_bench: tools/vk_q8_bench.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan

vk_group_lane_test: tools/vk_group_lane_test.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan

test_iq2_gemm_m: tools/tests/test_iq2_gemm_m.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@
test_iq_np: tools/tests/test_iq_np.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@
test_nvfp4_f32: tools/tests/test_nvfp4_f32.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c src/wubu_vk_lane_wait_time.c src/wubu_vk_lane_wait_mtx.c src/quant/gguf_byte.c src/wubu_vk_lane_ctx_sets.c src/wubu_vk_lane_arena_evict.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@
test_attn_layer3: tools/test_attn_layer3.c tools/basalt_reader.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan -lcrypto && ./$@
test_vk_nvfp4_real: tools/test_vk_nvfp4_real.c tools/basalt_reader.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c src/wubu_vk_lane_wait_time.c src/wubu_vk_lane_wait_mtx.c src/quant/gguf_byte.c src/wubu_vk_lane_ctx_sets.c src/wubu_vk_lane_arena_evict.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lcrypto -lvulkan && ./$@
test_moe_real: tools/test_moe_real.c tools/basalt_reader.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lcrypto -lvulkan && ./$@

test_rmsnorm: tools/tests/test_rmsnorm.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_router: tools/tests/test_vk_router.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_attn: tools/tests/test_vk_attn.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_shortconv: tools/tests/test_vk_shortconv.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_shortconv_dyn: tools/tests/test_vk_shortconv_dyn.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_actq: tools/tests/test_vk_actq.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_graph: tools/tests/test_vk_graph.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_graph_attn: tools/tests/test_vk_graph_attn.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_l2clip: tools/tests/test_vk_l2clip.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
test_vk_argmax: tools/tests/test_vk_argmax.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
test_vk_sampler: tools/tests/test_vk_sampler.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@
test_vk_topk: tools/tests/test_vk_topk.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@
test_moe_real: tools/test_moe_real.c tools/basalt_reader.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lcrypto -lvulkan && ./$@
test_iq_guact: tools/tests/test_iq_guact.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_attn_ring: tools/tests/test_vk_attn_ring.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_shortconv_ring: tools/tests/test_vk_shortconv_ring.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_graph_attn2: tools/tests/test_vk_graph_attn2.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_msggate: tools/tests/test_vk_msggate.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@
test_vk_msggate_wide: tools/tests/test_vk_msggate_wide.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_mixattn: tools/tests/test_vk_mixattn.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_graph_ops: tools/tests/test_vk_graph_ops.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
test_vk_l2clip_tau: tools/tests/test_vk_l2clip_tau.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_graph_guact: tools/tests/test_vk_graph_guact.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_graph_dn: tools/tests/test_vk_graph_dn.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_escadd: tools/tests/test_vk_escadd.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_graph_dynconv: tools/tests/test_vk_graph_dynconv.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_graph_layer: tools/tests/test_vk_graph_layer.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_graph_attn2x: tools/tests/test_vk_graph_attn2x.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_elemgate: tools/tests/test_vk_elemgate.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_bt_kquant: tools/tests/test_bt_kquant.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan -fopenmp && ./$@

test_matvec_pipe: tools/tests/test_matvec_pipe.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan -fopenmp && ./$@

test_vk_graph_prewo: tools/tests/test_vk_graph_prewo.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_graph_attnseg: tools/tests/test_vk_graph_attnseg.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_graph_layer2: tools/tests/test_vk_graph_layer2.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_graph_layer3: tools/tests/test_vk_graph_layer3.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_graph_moeseg: tools/tests/test_vk_graph_moeseg.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_graph_moeseg_devrouter: tools/tests/test_vk_graph_moeseg_devrouter.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_q20pack: tools/tests/test_vk_q20pack.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_iq_gather: tools/tests/test_vk_iq_gather.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_graph_dn_arena: tools/tests/test_vk_graph_dn_arena.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_graph_moeseg_nvfp4dn: tools/tests/test_vk_graph_moeseg_nvfp4dn.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_graph_dense_m: tools/tests/test_vk_graph_dense_m.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_graph_guact_iq2xxs: tools/tests/test_vk_graph_guact_iq2xxs.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_graph_guact_iq2xs: tools/tests/test_vk_graph_guact_iq2xs.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_graph_msgasm: tools/tests/test_vk_graph_msgasm.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_graph_attnseg_real: tools/tests/test_vk_graph_attnseg_real.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_graph_devgp: tools/tests/test_vk_graph_devgp.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_graph_prewo_dgp: tools/tests/test_vk_graph_prewo_dgp.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_graph_prewo_dgp_snap_msg: tools/tests/test_vk_graph_prewo_dgp_snap_msg.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@
test_vk_graph_prewo_relbias: tools/tests/test_vk_graph_prewo_relbias.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@
test_vk_q20arena: tools/tests/test_vk_q20arena.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@
test_vk_q20probe: tools/tests/test_vk_q20probe.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@
test_vk_cbbench: tools/tests/test_vk_cbbench.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_graph_prewo_dgp_snap: tools/tests/test_vk_graph_prewo_dgp_snap.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_graph_convstream_dgp: tools/tests/test_vk_graph_convstream_dgp.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_vk_graph_convstream: tools/tests/test_vk_graph_convstream.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/wubu_dequant_fp4.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_act_quant.c src/gemm/wubu_vk_gemm_i8.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -ffunction-sections -fdata-sections -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -Wl,--gc-sections -lm -lpthread -ldl -lvulkan && ./$@

test_nvfp4: tools/tests/test_nvfp4_audit.c src/quant/wubu_dequant_fp4.c
	$(CC) $(CFLAGS) -Iinclude -o $@ $^ $(LDFLAGS) -lm && ./$@

cm_probe: tools/cm_probe.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS) -lvulkan

test_gemm_prefill: tools/tests/test_gemm_prefill.c src/gemm/wubu_vk_gemm_i8.c shaders/mul_mm_i8_nv2.spv shaders/mul_mm_f16_nv2.spv
	$(CC) $(CFLAGS) -Iinclude -o $@ tools/tests/test_gemm_prefill.c src/gemm/wubu_vk_gemm_i8.c $(LDFLAGS) -lvulkan

test_gemm_i8bs: tools/tests/test_gemm_i8bs.c shaders/mul_mm_i8bs_nv2.spv
	$(CC) $(CFLAGS) -Iinclude -o $@ tools/tests/test_gemm_i8bs.c $(LDFLAGS) -lvulkan -lm

bench_gemm_nv2: tools/bench/bench_gemm_nv2.c src/gemm/wubu_vk_gemm_i8.c shaders/mul_mm_i8_nv2.spv shaders/mul_mm_f16_nv2.spv
	$(CC) $(CFLAGS) -Iinclude -o $@ tools/bench/bench_gemm_nv2.c src/gemm/wubu_vk_gemm_i8.c $(LDFLAGS) -lvulkan

shaders/mul_mm_i8bs_nv2.spv: shaders/mul_mm_i8bs_nv2.comp
	glslangValidator -V --target-env vulkan1.3 $< -o $@

gemm_i8_test: tools/gemm_i8_test.c src/gemm/wubu_vk_gemm_i8.c shaders/mul_mm_i8.spv
	$(CC) $(CFLAGS) -Iinclude -o $@ tools/gemm_i8_test.c src/gemm/wubu_vk_gemm_i8.c $(LDFLAGS) -lvulkan

shaders/mul_mm_i8.spv: shaders/mul_mm_i8.comp
	glslangValidator -V --target-env vulkan1.3 $< -o $@

test_kv_dualslot: tools/tests/test_kv_dualslot.c src/kv/wubu_kv_dualslot.c include/wubu_kv_dualslot.h
	$(CC) $(CFLAGS) -Iinclude -o $@ tools/tests/test_kv_dualslot.c src/kv/wubu_kv_dualslot.c -lm
test_kv_snap: tools/tests/test_kv_snap.c src/quant/wubu_iq2_panel.c src/quant/wubu_q8_dot.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c legacy/inkling2-cpu/in2_probe.c legacy/inkling2-cpu/in2_moe.c legacy/inkling2-cpu/in2_lane.c legacy/inkling2-cpu/in2_dn.c legacy/inkling2-cpu/in2_sliding.c legacy/inkling2-cpu/in2_layer.c legacy/inkling2-cpu/in2_phase.c legacy/inkling2-cpu/in2_init.c legacy/inkling2-cpu/in2_attn.c legacy/inkling2-cpu/in2_quant.c legacy/inkling2-cpu/in2_tensor.c legacy/inkling2-cpu/in2_state.c src/wubu_k_repack.c src/quant/dequant_iq2_xxs.c src/quant/gguf_reader.c \
             src/quant/quantized_dot_generic.c \
             src/quant/quantized_matmul.c src/wubu_dims.c src/wubu_dims_gpu_stub.c \
             src/quant/wubu_act_quant.c \
             src/wubu_affinity.c \
             src/quant/wubu_dequant_fp4.c \
             src/gemm/wubu_gemm_tandem.c \
             src/gemm/wubu_vk_gemm_i8.c \
             src/wubu_gguf_tokenizer.c \
             legacy/inkling2-cpu/wubu_inkling2_fullseq.c \
             legacy/inkling2-cpu/wubu_inkling2_fwd.c \
             legacy/inkling2-cpu/wubu_inkling2_kv.c legacy/inkling2-cpu/wubu_inkling2_kv_snap.c \
             legacy/inkling2-cpu/in2_kv_hier_shadow.c src/kv/wubu_kv_table.c src/kv/wubu_kv_tiers.c src/kv/wubu_kv_dualslot.c src/kv/wubu_kv_semigroup.c \
             legacy/inkling2-cpu/wubu_inkling2_kv_half.c \
             legacy/inkling2-cpu/wubu_inkling2_load.c \
             src/moe/wubu_moe_group.c \
             legacy/inkling2-cpu/wubu_inkling2_mem.c \
             legacy/inkling2-cpu/wubu_inkling2_meta.c \
             legacy/inkling2-cpu/wubu_inkling2_model.c \
             legacy/inkling2-cpu/wubu_inkling2_w16.c \
             src/quant/wubu_iq_c11.c \
             src/kv/wubu_kv_q8.c \
             src/wubu_spawn.c \
             src/wubu_tokenizer.c \
             src/wubu_tqvec.c \
             src/quant/wubu_vecdot_iq.c \
             src/quant/wubu_vecdot_iq2xs.c src/quant/wubu_vecdot_iq2xs_kernels.c \
             src/quant/wubu_vecdot_iq4xs.c \
             src/quant/wubu_vecdot_q3_k.c \
             src/quant/wubu_vecdot_q4_0.c \
             src/wubu_wall.c
	$(CC) $(CFLAGS) -fopenmp -Iinclude -Isrc -Illama -o $@ $^ $(LDFLAGS) -lm -lpthread -ldl -lvulkan

test_kv_tiers: tools/tests/test_kv_tiers.c src/kv/wubu_kv_tiers.c include/wubu_kv_tiers.h
	$(CC) $(CFLAGS) -Iinclude -o $@ tools/tests/test_kv_tiers.c src/kv/wubu_kv_tiers.c -lm

test_kv_ssd: tools/tests/test_kv_ssd.c src/kv/wubu_kv_ssd.c include/wubu_kv_ssd.h
	$(CC) $(CFLAGS) -Iinclude -o $@ tools/tests/test_kv_ssd.c src/kv/wubu_kv_ssd.c -lpthread

test_kv_nvfp4: tools/tests/test_kv_nvfp4.c src/kv/wubu_kv_nvfp4.c include/wubu_kv_nvfp4.h
	$(CC) $(CFLAGS) -Iinclude -o $@ tools/tests/test_kv_nvfp4.c src/kv/wubu_kv_nvfp4.c -lm
test_edit_burst: tools/tests/test_edit_burst.c src/wubu_edit_burst.c include/wubu_edit_burst.h
	$(CC) $(CFLAGS) -Iinclude -o $@ tools/tests/test_edit_burst.c src/wubu_edit_burst.c -lm
	./$@

test_kv_semigroup: tools/tests/test_kv_semigroup.c src/kv/wubu_kv_semigroup.c src/kv/wubu_kv_dualslot.c include/wubu_kv_semigroup.h include/wubu_kv_dualslot.h
	$(CC) $(CFLAGS) -Iinclude -o $@ tools/tests/test_kv_semigroup.c src/kv/wubu_kv_semigroup.c src/kv/wubu_kv_dualslot.c -lm

test_kv_table: tools/tests/test_kv_table.c src/kv/wubu_kv_table.c src/kv/wubu_kv_tiers.c include/wubu_kv_table.h include/wubu_kv_tiers.h
	$(CC) $(CFLAGS) -Iinclude -o $@ tools/tests/test_kv_table.c src/kv/wubu_kv_table.c src/kv/wubu_kv_tiers.c -lm

test_kv_dc: tools/tests/test_kv_dc.c src/kv/wubu_kv_dc.c include/wubu_kv_dc.h
	$(CC) $(CFLAGS) -Iinclude -o $@ tools/tests/test_kv_dc.c src/kv/wubu_kv_dc.c -lm

test_kv_dc_compose: tools/tests/test_kv_dc_compose.c src/kv/wubu_kv_dc.c include/wubu_kv_dc.h
	$(CC) $(CFLAGS) -Iinclude -o $@ tools/tests/test_kv_dc_compose.c src/kv/wubu_kv_dc.c -lm

test_kv_spans: tools/tests/test_kv_spans.c src/kv/wubu_kv_spans.c include/wubu_kv_spans.h
	$(CC) $(CFLAGS) -Iinclude -o $@ tools/tests/test_kv_spans.c src/kv/wubu_kv_spans.c -lm

test_kv_deltanet: tools/tests/test_kv_deltanet.c src/kv/wubu_kv_deltanet.c include/wubu_kv_deltanet.h
	$(CC) $(CFLAGS) -Iinclude -o $@ tools/tests/test_kv_deltanet.c src/kv/wubu_kv_deltanet.c -lm

test_kv_hierarchy_attn: tools/tests/test_kv_hierarchy_attn.c src/kv/wubu_kv_dc.c src/kv/wubu_kv_dualslot.c include/wubu_kv_dc.h include/wubu_kv_dualslot.h
	$(CC) $(CFLAGS) -Iinclude -o $@ tools/tests/test_kv_hierarchy_attn.c src/kv/wubu_kv_dc.c src/kv/wubu_kv_dualslot.c -lm

gemm_i8_bench: tools/gemm_i8_bench.c src/gemm/wubu_vk_gemm_i8.c shaders/mul_mm_i8.spv
	$(CC) $(CFLAGS) -Iinclude -o $@ tools/gemm_i8_bench.c src/gemm/wubu_vk_gemm_i8.c $(LDFLAGS) -lvulkan

# Grouped-MoE bucketing gate: pure logic, gated against brute force on random routing.
moe_group_test: tools/moe_group_test.c src/moe/wubu_moe_group.c include/wubu_moe_group.h
	$(CC) $(CFLAGS) -Iinclude tools/moe_group_test.c src/moe/wubu_moe_group.c -o $@ -lm

moe_group_gate: moe_group_test
	./moe_group_test

# Fits the Vulkan lane's per-dispatch cost: t = a + b*N, from N calls of one resident Q8_0 matvec.
# Answers "is this lane dispatch-bound?" with a measured constant instead of wall-minus-counter.
# Run with IN2_VK=1 (the gate that lets Q8_0 reach the card); exits 77 when the lane declines.
VKD_SRC = tools/vk_dispatch_probe.c src/wubu_vk_lane.c src/wubu_vk_lane_wait.c src/wubu_vk_lane_arena.c src/wubu_vk_lane_ctx.c src/wubu_vk_lane_pack.c src/wubu_vk_lane_group.c src/wubu_vk_lane_matvec.c src/wubu_vk_lane_ops.c src/wubu_vk_lane_graph.c src/wubu_vk_lane_smallops.c src/wubu_vk_lane_rec.c src/wubu_vk_lane_chain.c src/wb_hive.c src/wubu_k_repack.c src/quant/dequant_iq2_xxs.c src/quant/gguf_reader.c \
          src/quant/wubu_iq2_panel.c src/quant/wubu_q8_dot.c src/quant/wubu_dequant_fp4.c src/wubu_affinity.c src/quant/wubu_act_quant.c \
          src/quant/quantized_dot_generic.c src/wubu_dims.c src/wubu_wall.c src/quant/wubu_iq_c11.c src/wubu_dims_gpu_stub.c
vk_dispatch_probe: $(VKD_SRC) include/wubu_vk_lane.h
	$(CC) $(CFLAGS) -Iinclude -Illama -o $@ $(VKD_SRC) $(LDFLAGS) -lpthread -lvulkan

# CPU STINKY: reference-side numerics only -- see src/CPU_STINKY_DO_NOT_USE_ONLY_FOR_COSINE_MARH/README.md.
# The audit is built from this folder and exists to be the reference side of a parity/cosine comparison.
CPU_STINKY_DIR := src/CPU_STINKY_DO_NOT_USE_ONLY_FOR_COSINE_MARH
cpu_stinky_audit: tools/tests/test_numerical_audit.c $(CPU_STINKY_DIR)/wubu_numerical_audit.c src/kv/wubu_kv_adaptive.c
	$(CC) $(CFLAGS) -Iinclude -o /tmp/cpu_stinky_audit $^ $(LDFLAGS)
	/tmp/cpu_stinky_audit

# Fails if an audit symbol reached the shipping engine: the folder is a reference, never a dependency.
cuda_stinky_gate: inkling_gen
	@n=$$(nm inkling_gen 2>/dev/null | grep -cE ' [Tt] wubu_cuda'); \
	echo "cuda_stinky_gate: defined CUDA symbols in inkling_gen = $$n"; \
	[ "$$n" -eq 0 ] || { echo "FAIL: CUDA code linked into the shipping binary (Vulkan is the lane)"; exit 1; }

cpu_stinky_gate: inkling_gen
	@n=$$(nm -a inkling_gen 2>/dev/null | grep -c 'wubu_audit_'); \
	echo "cpu_stinky_gate: audit symbols in inkling_gen = $$n"; \
	[ "$$n" -eq 0 ] || { echo "FAIL: CPU STINKY code linked into the shipping binary"; exit 1; }

# vk_lane leaf objects depend on the shared internal/wait headers (stale-object segfault 2026-12-10: header-only change did not rebuild)
src/wubu_vk_lane.o src/wubu_vk_lane_wait.o src/wubu_vk_lane_arena.o src/wubu_vk_lane_ctx.o src/wubu_vk_lane_pack.o src/wubu_vk_lane_group.o src/wubu_vk_lane_matvec.o src/wubu_vk_lane_ops.o src/wubu_vk_lane_graph.o src/wubu_vk_lane_smallops.o src/wubu_vk_lane_rec.o src/wubu_vk_lane_chain.o src/wubu_vk_lane_chain.o src/wubu_vk_lane_rec.o src/wubu_vk_lane_chain.o src/wubu_vk_lane_chain.o src/wubu_vk_lane_smallops.o src/wubu_vk_lane_rec.o src/wubu_vk_lane_chain.o src/wubu_vk_lane_chain.o src/wubu_vk_lane_rec.o src/wubu_vk_lane_chain.o src/wubu_vk_lane_chain.o: src/wubu_vk_lane_internal.h src/wubu_vk_lane_wait.h include/wubu_vk_lane.h

runner_forward: tools/runner_forward.c tools/basalt_reader.c src/quant/wubu_dequant_fp4.c src/wubu_q4_ffn.c src/wubu_q4_attn.c src/wubu_qwen4_layer.c src/wubu_hc.c src/wubu_gdn.c src/wubu_gdn_prep.c src/moe/wubu_moe.c src/wubu_topk.c src/wubu_ops.c src/wubu_dims.c src/wubu_dims_gpu_stub.c src/quant/quantized_matmul.c src/quant/wubu_vecdot_dispatch.c src/quant/wubu_vecdot_iq2xs.c src/quant/wubu_vecdot_iq2xs_kernels.c src/quant/wubu_vecdot_iq3_xxs.c src/quant/wubu_vecdot_iq4_xs.c src/quant/wubu_vecdot_iq4xs.c src/quant/wubu_vecdot_iq.c src/quant/wubu_vecdot_q3_k.c src/quant/wubu_vecdot_q4_0.c src/quant/gguf_reader.c src/quant/quantized_dot_generic.c src/wubu_wall.c src/quant/dequant_iq2_xxs.c src/quant/wubu_iq_c11.c
	$(CC) $(CFLAGS) -O2 -Iinclude -Itools -Isrc -Illama -o $@ $^ $(LDFLAGS) -lm -lcrypto && ./$@
