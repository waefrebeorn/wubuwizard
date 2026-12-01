# DISCO: distributed speculative decoding without vocabulary-scale messages

Source: **arXiv 2610.35957v1** (25 Oct 2026), Joohyun Shin, Byeonghyeon Park, Keumseo Ryum, Joonhyuk Kang —
KAIST. Found via @crazyMLguy, 2026-11-30.

## The bottleneck they name

Distributed speculative decoding splits a draft model (device) from a target model (server). Exact rejection
sampling needs the draft-side distribution at the verifier, so existing methods (DSD, DSSD) ship probability mass
across the wire. The payload is **O(vocabulary)** per token: at 128k tokens × 2 bytes that is ~256 KB per token, or
~205 ms per token on a 10 Mbps link — larger than the compute it is trying to hide.

## What DISCO does

Put a **replica of the draft SLM on the server**. The server then computes the draft-side distribution locally, so
the wire only carries the drafted **token indices and their scalar probabilities** — O(draft length γ), not O(|V|).
They keep the exact target distribution (no approximation of the rejection test); this is a communication change, not
an accuracy trade.

## Their numbers

- Setup: RTX A100 40 GB, RTT 20 ms, bandwidth 1–100 Mbps, γ = 2–8, 100 samples/dataset, 3 seeds, GSM8K /
  CNN-DailyMail / HumanEval.
- **≈1.5× speedup even at 1 Mbps**, where DSD and DSSD degrade sharply.
- Best-in-all-settings on GSM8K; **>1.3×** for both model pairs; up to **1.9×** in their device–server deployment.
- Break-even bandwidth versus DSSD: **BW\* ≈ 16.4/1.5 × 10 ≈ 109 Mbps**, and it **scales linearly with vocabulary
  size** — so the advantage grows as vocabularies grow.

## What transfers to us

The swarm wire should never carry logits or full distributions. A token on the wire is `(id, prob)` — a few bytes —
and the *semantic* payload is "the peer can recompute this itself".

That has a precondition worth stating plainly, because it is the part the paper's setup quietly assumes and ours does
not: **the server's draft replica must produce the same distribution as the device's**. If our C11 engine and the
peer's engine disagree in the last bits, the rejection test diverges and the "exact target distribution" claim is
false even though the protocol is right. Which means the prerequisite for adopting DISCO's wire is not a protocol
change — it is the parity gate we already run: `tools/oracle_gate.sh` (15/15 identical tokens) plus
`tools/oracle_diff` (KL / p1 / rank against a f64 oracle). Two implementations that pass that can exchange `(id, prob)`
safely; two that do not must ship the distribution.

Corollary for the KV/attention work: a 2-bit expert GEMV bottleneck on one box is a different problem from a wire
bottleneck across boxes, and DISCO only addresses the second. It is not a lever for our 2.90 tok/s single-box number.

## What we do not take

Their simulator, their dataset harness, their bash script, and the A100 numbers as if they were ours. What we take is
the payload argument (vocabulary-scale → token-scale) and the break-even formula.
