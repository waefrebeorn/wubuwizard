# RoCoKV — what is worth taking, and what is not applicable

Source: **RoCoKV: Accelerating LLM Inference Serving through Uncertainty and Redundancy Aware KV Cache
Compression**, Behnam, Sobhani, Amin, Hassan, Khan, Chakraborty, Patwa, Kundu, Tumanov — Georgia Tech + Intel,
arXiv **2611.25433v1**, 19 Nov 2026 (CC BY 4.0). Found via @crazyMLguy.

Prior art it builds on (do not attribute to this paper): **R-KV** (arXiv 2505.24133) scored tokens by attention
importance *and* key-vector redundancy; **RocketKV** supplied the hybrid sparse attention and the permanent-eviction
plus dynamic-selection split that RoCoKV parametrises.

## The two ideas, in their own terms

**1. Uncertainty-guided adaptive pruning.** Long reasoning traces vary in confidence. When the model is unsure it
needs more context; when it is confident, harder pruning is safe. Their evidence: with a 128-token KV budget they sort
decode steps into uncertainty deciles and show that RocketKV's approximation degrades differently across them, with
retained attention mass and top-k overlap rising with uncertainty — i.e. at confident steps very few keys carry the
mass, so the budget is being wasted there.

The policy is small enough to restate completely:

    u_t   = H(p_t) / log|V|                     normalised entropy of the sampling distribution, u_t in [0,1]
    u_bar = lambda * u_bar_{t-1} + (1-lambda) * u_t                      smoothed uncertainty
    alpha = 0                       if u_bar <= tau_low
            1                       if u_bar >= tau_high
            smoothstep between tau_low and tau_high otherwise            relaxation factor
    k_t   = (1 - alpha) * k_hard  + alpha * k_relax                       KV budget this step
    rho_t = (1 - alpha) * rho_hard + alpha * rho_relax                    compression ratio this step

Confident step -> alpha 0 -> hard budget and hard compression. Uncertain step -> alpha 1 -> relaxed budget. The two
thresholds and the smoothing constant are the only knobs.

**2. Redundancy-aware selection.** Tokens highly similar to *recent* reasoning content get their attention scores
penalised, so the budget goes to diverse, informative tokens rather than to near-duplicates from loops and self-
corrections. Their observation that motivates it: redundant reasoning tokens often carry high attention precisely
because they are temporally close to important ones, so a pure attention-score ranking keeps the loop.

**3. Serving co-design.** Fused three-phase CUDA decode kernels, per-request adaptive budgets kept inside a single
captured CUDA graph (grid size depends on batch size, never on sequence lengths, so a graph replays while the plan
tensor changes underneath), and work-proportional block assignment for skewed batches (greedy handout in three passes:
splits with >= 4 tiles first, then down to one tile, then neutral padding splits).

Reported: DeepSeek-R1-Distill-Llama-8B on A40, **1.27x** end-to-end and **+38%** throughput on AIME25, **1.43x** and
**+45%** on a long synthetic workload, versus Full-KV.

## What transfers to us, honestly

**Not the pruning — not yet.** Our measured decode path runs at a prefix of 8-14 tokens. There is nothing to compress;
a policy that must choose 128 of 14 keys is a no-op with added risk. Our measured bottleneck is elsewhere and is
quantified: the expert gate+up GEMV is 69.6% of expert work, reading ~260 MB of 2-bit expert weights per token at
roughly 0.6 GB/s.

**The uncertainty signal, yes — it is already in our gate.** `u_t` is computed from the same next-token distribution
that `tools/oracle_diff.c` already prints as `p1` and KL. Normalised entropy costs one pass over the logits we have
in hand at every step, so the policy is implementable in C11 without touching the model path.

**The redundancy signal, yes at long context.** When the batched 10k/90k case lands (their recipe's 1,041 tok/s and
~800 tok/s rows), longest-prefix batching makes per-request budgets mandatory, and this is the part that stops a
looping trace from eating another request's cache.

**Where it is already relevant today:** wubuwizard's KV-as-FS store, which holds long agent contexts. A budget policy
expressed as (u_bar -> alpha -> k, rho) is the kind of thing that belongs there, not in the 14-token decode gate.

## What we do not take

The CUDA kernels and the vLLM plugin. They are prior art for a design, not code to fork; the fused three-phase decode
has no counterpart in a batch-1 C11 engine, and our GPU lane is a quantised GEMV shim, not paged attention.

## If it gets implemented

One module, one owner: `u_t` and the policy (normalised entropy, EMA, thresholds, interpolation) belong beside the
existing KV code, with a gate that fails on: alpha not monotone in `u_bar`; alpha outside [0,1]; `k_t` outside
[min(k_hard,k_relax), max(...)]; a constant input not reproducing steady-state alpha; entropy of a one-hot
distribution not being 0 and of a uniform distribution not being 1. The gate is a pure function of a distribution, so
it needs no model — the same discipline as the Q8_0 and Q4_0 gates, both of which run on synthetic blocks.
