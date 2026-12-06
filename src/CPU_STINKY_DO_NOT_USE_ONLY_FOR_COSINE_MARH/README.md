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
