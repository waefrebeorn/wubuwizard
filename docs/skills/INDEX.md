# Skills captured from the wubuwizard engine work

These are the working skills from the stretch that produced `docs/SAUCE.md`, copied verbatim (procedures,
pitfalls, checklists). They are here so another agent can read them without depending on a particular
agent's profile directory. They are not narrative and not a tutorial.

| skill | use it when | the single rule it exists for |
|---|---|---|
| `c-monolith-splitting/` | splitting a large C file into translation units | prove output identity (hash equality over a corpus) **before** and after the split; a split that changes a number is a rewrite |
| `tiered-inference-runtime/` | implementing weight or token streaming, residency tiers | every tier has a declared budget and a documented eviction policy; unbudgeted streaming is slower than none |
| `gemma4-engine-parity/` | working the gemma4 lane | bit-identity where the token stream is the product; a tolerance gate cannot see a 1e-06 defect that compounds over 40 layers |
| `multi-model-inference-runtime/` | dispatching several GGUF model families from one runtime | one dispatch function per capability, never a per-callsite type chain — a silent `else` fallthrough answered with a zero buffer and cost a session |
| `inference-engine-absorption/` | taking another engine's kernel design into this tree | absorb algorithms, never translation units; C11 only, no C++ linked in |
| `atomic-engine-streaming/` | SSD expert streaming on a small-VRAM machine | the RAM budget is the design input, not a tuning knob |
| `wubuwizard-windows-gpu/` | building/loading the CUDA lane on Windows | the DLL boundary and the build flags are part of the measurement; a stale object changes struct layout and the numbers with it |

Each directory has its own `SKILL.md`; several carry `references/` and `scripts/` that are read on demand,
not up front.

Reading order for a new agent: `c-monolith-splitting` (how code changes are proven), then
`tiered-inference-runtime` and `atomic-engine-streaming` (where the machine's limits are), then
`gemma4-engine-parity` if and when a CUDA path exists on the box.
