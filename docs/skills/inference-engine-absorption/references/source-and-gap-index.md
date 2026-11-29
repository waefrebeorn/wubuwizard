# Source index and gap register (engine absorption)

Topical depth for the discovery phase: turn a multi-front engine sweep into navigation
docs a later session can act on without repeating the research. Adapt paths to the repo.

## Source index row format

One row per upstream engine or paper. Keep it factual and pointer-first:

- **Engine / paper** and canonical URL.
- **Language / license** — study-only status, never a dependency to vendor.
- **Concrete mechanism** in one or two sentences. No marketing adjectives.
- **Exact upstream pointer**: file path, function/class/section name. A row without a
  pointer is a lead, not a source.
- **Target fit**: whether it helps the actual budget (e.g. 6 GB VRAM / 16 GB RAM / SSD),
  or which higher tier it belongs to.
- **Local status**: ABSORBED / PARTIAL / GAP / NON-FIT, with the local evidence.

Mark NON-FIT explicitly for hardware-dependent techniques (compute-in-flash, exotic
interconnects). A non-fit is an honest outcome, not a missing pad.

## Local absence audit

Grep for the symbols an absent feature would have to contain, not for its name:

```bash
# examples: attention sinks, radix tree, pipeline parallelism, FP8 attention
grep -rilE 'attention_sink|attn_sink|sink_token|streaming_llm' src include tools
grep -rilE 'radix|prefix_tree' src include
grep -rilE 'pipeline_parallel|stage_id|pp_rank' src include
grep -rilE 'fp8_[a-z_]*attn|attn_[a-z_]*fp8' src include
```

Then read the thin implementations. A module under roughly 150 lines whose name promises a
full technique is usually init/bookkeeping unless the body shows the mechanism:

- Real: the body implements the named operation with explicit inputs and invariants.
- Bookkeeping: constants, EMA updates, struct copies, or delegation to another module.
  Record it as PARTIAL, not SHIPPED.

Check near-misses before calling a gap closed: a prefix hash cache is not a radix tree with
LRU and branch sharing; an FP8 quantizer is not FP8 attention; a spec-helper is not tree
verification. Name the missing integration, not just the missing primitive.

## Gap register row format

| Field | Content |
|---|---|
| Mechanism | One named technique, not a theme |
| Local evidence | Exact grep result or thin module with line count |
| Why it matters | One clause tying it to the stated hardware target |
| Next action | The first code-review step, not "consider X" |
| Gate | Candidate `make test_<name>`; write TODO if none exists |
| Depends on | Earlier gap or existing shipped pad |
| Size | S / M / L |

Order by dependency, not importance. Mark tier-gated items as tier-gated so a T1 session
does not pick a multi-GPU or T3/T4 pad by accident.

When authoring a fresh single table, keep evidence paragraphs **after** the last row: a prose
line inside a Markdown table silently ends it and drops the remaining rows from rendering.
`docs/ENGINE-GAP-REGISTER.md` is an established exception — its rows are already interleaved
with evidence paragraphs, and a shipped gap's evidence goes directly above its own row so the
claim sits beside the status it justifies. Mirror the file's existing pattern instead of
appending unrelated prose to the end.

## Gate naming and pre-commit validation

Reserve candidate gate names as `test_<id>_<slug>` using the register's own item ids, so
a row is traceable to a gate and a future front cannot accidentally reuse a name.
Before committing a new batch of rows, check mechanically:

- every id is unique and the gate list has no duplicates;
- no reserved gate already exists in **any** build file — a collision means the new row
  would verify somebody else's test;
- every local path referenced in the index and register exists — a phantom path sends
  the next session looking for a module that was never written.

Do this with a short script over the two markdown files and the build files, not by eye.
Deduplicate cross-report findings before assigning ids: the same technique found by two
fronts is one row, counted once.

## Deferred watchlist

Not every finding deserves a reserved gate. Items that require a trained architecture,
a multi-node fleet, a different hardware tier, or a host-layer feature that the engine
does not own go in a separate deferred table with **no** gate name and a one-clause
reason. This keeps the gated register crossable at the current tier while preserving the
research. Promote an item only when its prerequisite gate exists.

## Async front discipline

- Give every child the same absolute report path and the same "already absorbed" list;
  otherwise fronts rediscover the same gaps and re-report closed ones.
- Keep one shared scratch gap ledger; append each verified front's findings there as it
  lands, deduplicating before the repo docs are written.
- A child completion summary is a self-report. Check that the report file exists and read
  it before merging; a returned status does not prove the file landed.
- Only merge report content that cites a retrievable source. Drop unsupported claims
  rather than filling the gap with a plausible guess.

## What not to put in the docs

No vendored code, no third-party library as a recommended fix, no per-session narrative,
no incident dates. The index and register are navigation for the next session: pointers,
mechanisms, evidence, and the next crossable step.
