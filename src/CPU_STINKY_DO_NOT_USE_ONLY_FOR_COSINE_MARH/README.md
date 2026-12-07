# CPU STINKY — DO NOT USE, ONLY FOR COSINE MARH

Named by WaefreBeorn, verbatim 2026-12-05: *"move all cpu code to a folder marked 'CPU STINKY DO NOT USE ONLY FOR
COSINE MARH' fuck i despise cpu"*.

The name is the rule. **Nothing in a shipping path may call a file in this folder.** Code here exists for exactly one
purpose: to be the reference side of a parity/cosine comparison — the thing the GPU answer is checked against, and
nothing else.

## Why this is not yet "all CPU code"

The Vulkan MoE lane is reachable as of `7892318b` (128 visits per token, `in2_gpu_state=1`) and **numerically wrong**:
the same prompt that gives `6085 140133 2369 68014 18035 24749` on CPU gives `17 13 220 18 13 220 19 13 220` on lane 2.
Until that is fixed, `in2_moe_expert_one` and the whole scalar path are the only computation that produces correct
tokens, and moving them here would delete the oracle along with the fallback — the build would be green and the answers
would be garbage. Everything that actually ships a token stays in `src/` until the card is right.

Moving them is the *goal*, not a rename: the folder is the destination, and the route is a correct Vulkan path, not a
`git mv`.

## The manifest

| file | why it is here | used by |
|---|---|---|
| `wubu_numerical_audit.c` | CPU numerical audit — round-trip, drift, cosine against a reference | `tools/test_numerical_audit.c` only |

## The gate

`make cpu_stinky_gate` fails if this folder appears in more than one Makefile target (the audit is allowed to reference
it; the shipping binaries are not). Run it with the rest of the suite.

## UPDATE 2026-12-07: the Vulkan lane is no longer numerically wrong

The "reachable but numerically wrong" state above was fixed by the F32-activation
group configuration (`iq_a32_ty`, default ON; int8 staging kept behind
`IN2_GRP_Q8`). Verified on RTX 5050, 2026-12-07:

- Engine parity probe `IN2_GRP_PARITY=1`: card group output vs host F32 oracle
  rel ≈ 1e-7 (`GRPPARITY` in `in2_dn.c`).
- `tools/vk_group_lane_test` (F32 same-input reference): iq2_xxs / iq2_xs /
  iq2_s / iq1_s all PASS at relRMS ≈ 8e-8, including K=2048 with a 256-expert
  spread. (The test previously FAILed against a Q8_0-activation reference —
  that measured quantiser distance, not kernel error.)
- `inkling_gen 32 --text "The meaning of life is"`: Vulkan-mode IDS are
  byte-identical to `IN2_NO_GPU=1` CPU-mode IDS over the full 32-token
  generation.

CPU therefore remains the oracle *and* the fallback, per the rule above — but
the obstacle named in "Why this is not yet all CPU code" no longer holds. The
route to moving CPU code here is now a measured migration (piece by piece,
each with its parity gate), not a rescue.
