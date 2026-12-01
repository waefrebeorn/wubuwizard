# Inkling-2-Mini: what other engines achieve, and where we sit

Three independent sourcings of the same model. Numbers are theirs; the comparison column is ours and measured by the
commands in `docs/INKLING2-5090-RECIPE.md`.

## tqLLM 1.9.4 — @coffeecup2020, 2026-11-30 (github.com/turbo-tan/tqllm)

Claimed "the fastest Inkling-2-Mini engine", beating Strata, project-maya, PolyStrata and llama.cpp.

| config | tok/s |
|---|---|
| one user, RTX 3090, 40 prompts, first token included, tqLLM 1.9.4 | **164.2** |
| same, project-maya | 157.3 |
| same, Strata | 131.0 |
| same, PolyStrata | 121.9 |
| same, llama.cpp (Flash2) | not reported as tok/s |
| time to first token, tqLLM | 0.21 s (llama.cpp 0.26, project-maya 0.38, PolyStrata 0.39) |
| 32 drawings, one RTX 3090 each, all 32 done | 184 s (Strata 378 s) |
| **AMD RX 580 8 GB, nearly 10 years old** | **18.5** vs llama.cpp 11.6 → 1.6x |

The RX 580 row is the useful one for us: a 2017 GPU with ~256 GB/s of bandwidth and 8 GB of VRAM runs this model at
18.5 tok/s. That is the floor our 8 GB RTX 5050 should clear, and ours is 2.90 tok/s on either lane — a 6.4x gap on
strictly better hardware. It is a hardware-independent statement about engine efficiency, which is why it belongs here
rather than in a wishlist.

## llama.cpp PR #33060 — Inkling 2 CUDA kernels (merged 2026-11-30)

The most directly transferable result of the three. Decode was launching **~5,700 small GPU kernels per token**; the PR
reorders the graph and fuses five op chains:

| chain | calls per token before | after |
|---|---|---|
| short convolution | 192 | 1 kernel (recent K columns kept in registers) |
| depthmax | 120 | 1 kernel (118 fused; memory-overlap limits the rest) |
| loop controller | 96 | 2 kernels (batch up to 8 tokens) |
| L2 clip | 144 | 1 kernel |
| situ activation | 48 | 1 kernel |
| **total launches per token** | **~5,700** | **~2,500** |

Measured with `llama-bench -fa 1 -r 3` on RTX PRO 6000 Blackwell (sm_120):

- pp4: 222.8-227.6 → 355.1-359.8 t/s (**+58% to +61%**)
- pp512: 4,844-4,994 → 5,799-5,930 t/s (+16% to +22%)
- tg128: 100.4-102.9 → 131.4-132.4 t/s (**+28% to +31%**)

Accuracy gate, wikitext-2: the three fusions that preserve operation order give mean KLD ~0; depthmax, which changes
the addition order, gives mean KLD 0.00205 (PPL ratio 0.9996 ± 0.0013) against a standard-to-standard baseline of
0.00225. So: measured, gated, and reported with the same "agreement licences the change" framing we use.

**Why it matters to a CPU engine:** a fork/join costs the same order as a small launch. If their token is 5,700 tiny
GPU ops, ours is the same thousands of tiny MICRO-ops, and the same census applies. What we measured when we tested
that hypothesis is in the recipe doc: the fork cost itself is not the problem (always-fork 2.89 tok/s vs thresholded
2.90 vs never-fork 2.38), so the remaining gap is per-thread kernel throughput, not dispatch.

## Our position, measured

| config | tok/s | note |
|---|---|---|
| CPU, 8 threads (P-cores), 12-token greedy | **2.83 / 2.90 / 2.94** | median 2.90, after the row-loop fix |
| CPU, 1 thread | 1.02 | 2.84x from 1 to 8 threads |
| CPU pinned to E-cores only | 1.85 | E-cores are 3.7 GHz vs 5.0-5.2 |
| GPU lane (`IN2_GPU_Q=1`), 8 threads | **2.90** | bit-identical tokens; NOT faster than the CPU lane since the row-loop fix |
| RX 580 8 GB (tqLLM) | 18.5 | 2017 hardware, ~5.4x ours |
| RTX 3090 (tqLLM) | 164.2 | 1 token at a time, 40 prompts |
| RTX PRO 6000 (llama.cpp, fused) | 131.4 | tg128 |

Single-core kernel reality on this box, from `tools/bench_dot_iq2` with enough work to be trustworthy (32,768 rows x
20 reps; the default 2048x8 finishes in 1-3 ms, which is noise):

- fused IQ2_XS scalar: 3.68 GMAC/s, 1,063 MB/s of weights
- f32 dot: 2.90 GMAC/s, 11,619 MB/s (32 bpw: wins bandwidth, loses MACs)
- AVX2 `iq2_xs_q8`: **7.10 GMAC/s**, 2,054 MB/s

The engine delivers ~3.6 GMAC/s aggregated over 8 threads — half of ONE core's kernel speed. That number is the target
now, and it is a property of the engine's dispatch, not of the kernel or the hardware.

## Retraction, kept because it is the more useful half of the lesson

An earlier measurement had the GPU lane at 3.45 tok/s against a 2.10 tok/s CPU lane and I wrote "1.64x for free" into
the recipe doc. After the row-loop fix the same GPU lane measures **2.90** -- exactly the CPU lane. The shim was not
faster; it was the only path that had been running in parallel. A speedup measured against a broken baseline is not a
property of the thing you changed, and the correct response is to delete the claim, not to keep the better number.
