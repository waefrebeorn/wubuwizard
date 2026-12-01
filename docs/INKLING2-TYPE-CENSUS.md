# Inkling-2-Mini: the type census, and what the engine actually runs per type

Measured from the GGUF itself (744 tensors, offsets give the true byte sizes) and from the engine's own dispatchers.
This replaces per-name guesses: **one tensor name is several quant types across layers**, so "the GateUp kernel" does not
exist as a single thing in this model.

## What is in the file — 7.892 GiB

| type | ggml | tensors | GiB | share | role | kernel in the engine |
|---|---|---|---|---|---|---|
| 42 | **Q2_0** | 17 | 1.513 | 19.2% | `ffn_down_exps` | `dot_row_q2_0` (AVX2 when `WUBU_X86_DISPATCH`) |
| 40 | **NVFP4** | 7 | 1.246 | 15.8% | `ffn_down_exps` | `dot_row_nvfp4` (SIMD dequant, scalar double accumulate) |
| 16 | IQ2_XXS | 7 | 1.142 | 14.5% | `ffn_gate_up_exps` | ty16 branch |
| 17 | IQ2_XS | 6 | 1.098 | 13.9% | `ffn_gate_up_exps` | `dot_row_iq2_xs_q8` (AVX2 q8) |
| 22 | IQ2_S | 5 | 1.013 | 12.8% | `ffn_gate_up_exps` | scalar `in2_dot_iq2s_f32` (AVX2 q8 available, opt-in) |
| 19 | IQ1_S | 6 | 0.742 | 9.4% | `ffn_gate_up_exps` | scalar `in2_dot_iq1s_f32` |
| 23 | IQ4_XS | 2 | 0.458 | 5.8% | dense | ty23 branch |
| 8 | Q8_0 | 85 | 0.357 | 4.5% | attention projections | fused f32 dot (AVX2) |
| 0 | F32 | 518 | 0.137 | 1.7% | norms, small gates | f32 dots |
| 14 | Q6_K | 26 | 0.093 | 1.2% | `attn_q`/`attn_gate` in some layers | fused |
| 13/12 | Q5_K/Q4_K | 16/14 | 0.047/0.035 | 1.0% | attention in later layers | fused |
| 18 | IQ3_XXS | 3 | 0.008 | 0.1% | — | — |
| 30 | BF16 | 32 | 0.004 | 0.0% | 24-wide sinks | f16 |

**Expert weights are 86% of the model and span SIX formats.** Any single-type kernel serves at most a fifth of the
layers, which is why the IQ2_S work below measured neutral.

### Correction worth keeping

I had assumed ty40 was a sibling of ty42 (Q2_0). It is not. Upstream `ggml.h`: 40 = `GGML_TYPE_NVFP4`, 41 = `Q1_0`,
42 = `GGML_TYPE_Q2_0`. The two largest blocks in the model are therefore two different kernel families, and NVFP4 is
4-bit float with E4M3 block scales, not 2-bit integer.

## The lane that measured nothing — a compile-flag defect

`CFLAGS` in the Makefile had `-O3 -march=native`; `tools/build_gen_linux.sh`, which builds the `gen_fast` binary behind
every timing AND the oracle token gate, had plain `-O3`. So `#ifdef __AVX2__` in the vecdot dispatcher had **never been
true in any measured binary**, and neither had the AVX2/F16C blocks in `wubu_inkling2_fwd.c` (which had no
`<immintrin.h>` at all — it sat at their first *use*, hundreds of lines below the first user).

Aligning the flags found that dead code immediately (`error: unknown type name '__m256'`), and after fixing it:

| build | tok/s (12 tokens, 8 threads) |
|---|---|
| before, no `-march=native` | 2.90 / 2.90 / 2.91 |
| after, `-march=native` | **3.00 / 3.01 / 3.07** |

+3.4%, from the f16 and f32 dots. `-ffast-math` was deliberately **not** added: this binary is the parity gate.

## IQ2_S: a 2.47x kernel that buys nothing

`tools/bench_dot_iq2s.c`, 8192 rows x 20 reps at n=2304: scalar `in2_dot_iq2s_f32` 8.02 GMAC/s, AVX2
`wubu_vec_dot_iq2_s_q8_k` **19.84 GMAC/s (2.47x)**. Correctness first, because a faster wrong kernel is worthless:

`tools/test_iq2s_q8.c` builds a double-precision reference from the dequantiser against the SAME Q8_K activation the
kernel consumes:

- AVX2 vs that reference: **7.7e-08** sum-relative (float rounding — the kernel is the same function).
- f32-activation scalar vs the same reference: **8.5e-03** — exactly the "1%" the bench reported, now attributed to the
  activation quantisation rather than a bug.

Upstream check (not assumed): `ggml_vec_dot_iq2_s_q8_K_generic` uses integer scales `ls = 1 + 2*(scales & 0xf)` and ends
`*s = 0.125f * sumf`; our `0.25f*(0.5f+s)` formulation is the same constant, which is why the double reference agrees.

**Engine A/B with AVX2 compiled: 3.01 tok/s (q8) vs 3.00 (exact) — neutral.** IQ2_S is 5 of 24 layers and its dot was
measured at `fetch_share=0.0%` (mmap served 437/440 slices, so the "1.7 MB slab copy per call" theory died too). The
path stays as **opt-in** (`IN2_Q8IQ2S=1`): it costs activation precision and buys no measured speed, and the tree's rule
is that such a path defaults off with its measurement beside it.

## The instruments were lying, and that came first

- `g_ph[...] += ...` and `g_t22_dot += ...` ran inside parallel regions with **no atomic** — every PHASE/PARTS share this
  session was an undercount, and the "MoE wall rises with threads" reading was fiction built on a lost-update race.
- `g_ph_ty[]` was gated on `omp_get_thread_num() == 0`, so the per-type table was **one thread's share**: a type called
  192 times looked cheap.
- Both fixed (31 atomic pragmas, all-thread timing, call counts). First honest per-type table, 8 tokens:

| type | calls | s (thread-summed) |
|---|---|---|
| Q8_0 (8) | 1692 | 1.037 |
| Q6_K (14) | 415 | 0.253 |
| Q5_K (13) | 150 | 0.106 |
| Q4_K (12) | 118 | 0.053 |
| IQ3_XXS (18) | 24 | 0.009 |
| BF16 (30) | 400 | 0.005 |

Expert types do **not** appear because the MoE path calls `in2_matvec_quant_nt`, a different dispatcher from the timed
`in2_matvec_nt` — so this table covers dense only, and the MoE needs its own instrumentation.

## Where the next work is

### Upstream's answer for both big types: q8_0 activations, integer accumulation

Checked in llama.cpp's `ggml/src/ggml-cpu/quants.c` rather than guessed. Both of our largest blocks have a kernel there,
and neither consumes f32 activations:

- `ggml_vec_dot_nvfp4_q8_0_generic`: NVFP4 super-block is 64 values = 4 sub-blocks of 16 = **two q8_0 blocks**. Per
  sub-block it accumulates an **integer** dot (`sumi_lo`, `sumi_hi`) of the two nibbles against the q8 codes, then does
  `sumf += dy * d * (sumi_lo + sumi_hi)` once per 16 values — one float multiply per sub-block, not per element.
- `ggml_vec_dot_q2_0_q8_0_generic`: one Q2_0 block (64 weights) maps to two q8_0 blocks; per block it sums
  `(q2 - 1) * q8` in **int**, then `sumi += d1 * sumi_block`.

Our `dot_row_nvfp4` instead converts each nibble to float, multiplies in float32, stores 8 lanes to a stack array and
adds them in **double** every 16 elements — and `dot_row_q2_0_avx2` exists but the f32 variant is what the branch feeds.
The upstream shape (integer accumulate + one float scale per sub-block) is the measured-efficient one and is the design
to reimplement in C11 with our own gate.

### Order of attack

1. **NVFP4 down-experts (15.8%)**: rewrite as q8_0-activation integer accumulation, gated end-to-end (not by self-check —
  a different accumulation order is a different arithmetic, which this tree has already learned).
2. **Q2_0 down-experts (19.2%)**: confirm `dot_row_q2_0_avx2` is reached now that the lane compiles AVX2; then the same
  q8_0-activation treatment if the f32 feed is the cost.
3. **Dense Q8_0 (1692 calls/token, top per-type time)**: split fetch vs dot before touching the kernel — the IQ2_S branch
  spent `0.0%` in fetch, so the same instrument decides this one too.
4. **IQ1_S (9.4%) and IQ2_XXS (14.5%)**: scalar today; upstream has `ggml_vec_dot_q1_0_q8_0_generic`-style kernels to
  read, and IQ2_XXS has an AVX2 q8_K kernel in ggml-cpu/arch/x86.
