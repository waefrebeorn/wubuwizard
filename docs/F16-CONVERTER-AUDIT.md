# The brain's four f32→f16 converters, audited against the owner header

`include/wubu_f16_bits.h` is vendored here as the single owner of the f16 conversion ladder (proved over
all 2^32 inputs in its own repo). Four modules still convert by hand:

| site | rounding | subnormals | NaN | measured against the owner |
|---|---|---|---|---|
| `src/wubu_act_quant.c` `in2_f32_to_f16` | nearest, ties to even | handled | payload forced to 0x200 | differs only on NaN payload |
| `src/wubu_kv_q8.c` `f32_to_f16` | **truncates** | flushed to zero | **becomes inf** | 4544 of 69632 differed, up to 1023 ulp |
| `src/wubu_sd_ops.c` `wubu_sd_f32_to_f16` | **round half up** | truncated | inf | 4290 differed, up to 1023 ulp |
| `src/wubu_tensor_store.c` `f32_to_f16` | round half up | truncated | inf | 2178 differed, up to 1023 ulp |
| owner `wubu_f16_bits_from_f32` | nearest, ties to even | handled | payload carried | reference, 0 |

Three different roundings for one operation, and the vendored copy of the owner was two versions stale
(missing the branchless encoder and the lane helpers).

## This cannot speed anything up, and the measurement says so

Per token the quantisers convert roughly 86 400 block scales (1 200 matvecs x 72 q8_0 blocks). At the
owner's 1.278 ns/value that is **110 us, or 0.033 % of a 333 ms token**; even a hypothetical 4 ns/value
copy accounts for 0.1 %. **Conversion cost is not a lever on the token rate.** The engine is at 68-87 %
of the DRAM roofline (see `INKLING2-BANDWIDTH-LEDGER.md`), and that is where the time goes.

## What is worth doing, and in what order

1. **Delegate, do not optimise.** Each of the four should become `wubu_f16_from_f32` (the branchless
   owner, bit-identical over all 2^32). That is a behaviour change for three of them -- truncation and
   half-up become ties-to-even, and NaN stops collapsing to inf -- so each swap must be followed by the
   token gate (`tools/oracle_gate.sh`), not by a glance at the outputs.
2. **`act_quant` first**: it is already nearest/ties-to-even, so the only delta is NaN payload, and the
   gate should stay 15/15 with identical ids.
3. **`kv_q8` next**: truncation biases every KV scale downward by up to one ulp; ties-to-even removes a
   systematic bias rather than merely rounding differently, which is the strongest argument for the swap.
4. **`sd_ops` / `tensor_store` after**: same class of change, larger surface (sd_ops writes half a tensor).
5. **Then gate the drift**: a test that fails when the vendored header's version marker no longer matches
   the owner, so a stale copy is a red gate rather than a surprise found during an audit.

Tool: `tools/bench_f16_converters.c` (`make bench_f16_converters`) reproduces the table and the share.
