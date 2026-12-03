# Inkling-2-Mini: draft-model survey (researched 2026-12-03)

Target: `thinkingmachines/Inkling-2-Mini` (arch `inkling2_loop`, released 2026-11-20, Apache-2.0, ~20 GB NVFP4+MXFP8
checkpoint). Our local file is `Inkling-2-Mini-UD-IQ2_XXS.gguf` (8,486,237,632 B, 744 tensors).

Every option below is listed with what it costs us, because "support all drafters" is only useful if the engine can host
each one behind the same propose/verify seam.

## 1. DFlash2 draft for Inkling-2-Mini -- the purpose-built one

- `incoai/Inkling-2-Mini-DFlash2` (Apache-2.0). 0.5 B block-diffusion drafter: predicts a whole block in one pass, keeps
  the top-16 candidates per position, and a lightweight selector traces one coherent path through them; two-tap dynamic
  convolutions stop the draft decaying toward the end of the block. Target verification preserves the target's sampling
  distribution.
- Published numbers: **4.96 accepted tokens per step on GSM8K**, **2.77x** throughput at batch 1 on one H200 with SGLang,
  block size 8 (7 draft tokens per verification step), temperature 1.0 / top-p 1.0.
- GGUF ports exist: `maternion/Inkling-2-Mini-DFlash2-GGUF` mirrors `ufrik/...-Dflash2-GGUF` and adds quants --
  BF16 1001 MB, Q8_0 538 MB, Q6_K 418 MB, Q5_K_M 357 MB, **Q4_K_M 300 MB** (82 tensors). Needs a llama.cpp master build with
  Inkling DFlash2 support (`--spec-type draft-dflash2`, upstream PR #33073); stock builds abort on the first token.
- Cost to us: DFlash2 is not a transformer-equal draft -- it needs its own block-diffusion backbone + path selector. The tree
  already carries `wubu_dflash.c` (EG-56 block-diffusion draft gate), `wubu_blockverify.c` (EG-61) and
  `wubu_accept_table.c`, so the decision seam exists; the backbone does not.

## 2. The target's own MTP head -- cheapest if the weights are there

- Inkling-2-Mini ships a multi-token-prediction head: the DFlash2 release measures it at **3.52 accepted tokens per step**
  on the same benchmark, i.e. it already gives most of the benefit with no second model.
- **Our GGUF does not contain it.** Parsed all 744 tensor names: zero matches for `mtp|nextn|eh_proj|draft|eagle`. The
  third-party IQ2_XXS conversion dropped the nextn/MTP tensors. Getting it means re-converting from the 20 GB original.
- The tree has `wubu_mtp_draft_forward()` ready for exactly this.

## 3. EAGLE-3 draft head

- llama.cpp supports `--spec-type draft-eagle3` with checkpoints converted using `--target-model-dir` so the draft inherits
  the target tokenizer; the draft reads the target's hidden states and beats a standalone drafter of the same size.
- No Inkling-2-Mini EAGLE-3 checkpoint was found in this survey. In-tree: `wubu_eagle_draft_init()` / `wubu_eagle_draft_generate()`.

## 4. N-gram / prompt-lookup -- zero extra model, works today

- llama.cpp `--spec-type ngram`: drafts by matching the current suffix against earlier tokens; no second model, no vocab risk.
- In-tree and self-contained: `wubu_ngram_cascade_create()` / `wubu_ngram_cascade_propose()` in `wubu_spec_cascade.c`, plus
  `wubu_spec_decode.h` and the whole cascade loop. Strong on repetitive/structured output, weak on free prose.

## 5. Self-cascade -- a small local model as the drafter

- In-tree: `wubu_self_cascade.c`, the "small local model for a big target" flavour of the cascade, plus `wubu_draft_kv.c`
  for the draft's own KV.
- This is the flavour that pairs with the idle Intel iGPU: a 0.5 B class drafter at Q4_K_M is ~300 MB and the iGPU is doing
  nothing today, so drafting there costs zero wall time on the 5050.

## 6. Same-family smaller sibling

- `Baekpica/Inkling-2-Small-VQ-GGUF` exists in the wild. If Inkling-2-Small shares the Mini tokenizer it is a legitimate
  vocabulary-compatible drafter; unverified, and it is a full model rather than a draft head.

## The blocker measured in this engine, before any of the above can pay

Speculation only pays if verifying k tokens costs less than k single-token forwards. Measured today on the card, warm:

    prompt  6 -> wall 4.4 s
    prompt 24 -> wall 5.6 s      => 1.2 s for 18 extra tokens = 67 ms/token
    decode steady state                                      = 79 ms/token

So a batched forward is only **15 % cheaper per token**, not the ~4x the DGX numbers assume. Cause: `in2_moe()` loops
`for (int t = 0; t < n_tok; ++t)` over positions, so every position re-reads all 24 layers x 8 expert slabs. A verify pass of
8 draft tokens would cost ~8 x 39 ms of moe instead of one pass over the weights, and that alone eats the entire 2.77x.

**Order of work, therefore:**

1. Batch the expert GEMM over positions: read each expert's IQ2_XXS block once, hold k accumulators, emit k outputs. Target
   moe 39 ms/token -> ~12-15 ms/token at k=4-8. This is worth doing even with zero speculation, because prefill pays it today.
2. Then host any drafter behind one seam. Priority by evidence: MTP head (3.52) if we can get weights, DFlash2 (4.96) when the
   backbone exists, n-gram (zero cost, available now) for structured text, and self-cascade on the iGPU.
3. Acceptance bookkeeping already exists (`wubu_accept_table`, `wubu_adapt_len`, `wubu_blockverify`) and must gate all of them.

Sources: huggingface.co/incoai/Inkling-2-Mini-DFlash2, huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF,
huggingface.co/thinkingmachines/Inkling-2-Mini, llama.cpp docs/speculative.md, llama.cpp PR #33073, alphasignal.ai model note.
