# SELF-IMPROVEMENT — 25 failure cycles (2026-12-10, wakeup #65 reflection)

Each cycle: what failed (evidence) → root cause → codified rule. Written after
the user ordered a full reflection over all sessions. Rules marked [skill] are
also patched into the measurement/honesty skills.

## Measurement & stamps
1. **Bogus ctor stamps (#52).** Claimed "vkCreateInstance 0.05s" in GAP+report;
   stamps were anchored *after* the call. Truth (stamped from entry): 1.33s.
   Root: cumulative timers must start at function entry; never mid-body.
   Rule: `_t0` is the first statement of the function; sanity-check child
   stamps against the enclosing phase stamp — a 1.44s unexplained gap means
   re-stamp, not accept. [skill]
2. **Phantom tail from clock-base mixup (#53).** Subtracted tw0-relative from
   t0-relative stamps, invented a 0.60s tail that didn't exist.
   Rule: one aligned waterfall run; label every stamp's clock base; only
   subtract same-base stamps. [skill]
3. **build_rc=0 masking (recurring).** `cmake | tail` reported rc of tail;
   failed builds looked green (#49 arena, #52 stamps ×2, #60).
   Rule: never pipe builds through tail/head; check rc unpiped, then grep log.
4. **Stamp inside loop body (#52 dtor).** Anchor matched a for-line; stamp
   printed per-iteration (681×). Rule: verify stamp placement by reading the
   patched region; a stamp that prints >1× per run is misplaced. [skill]
5. **Anchor first-occurrence in multi-function files (#65).** Poll block
   landed in load() instead of load_from_model_file — async wait missing on
   the hot path. Rule: anchor patches with ≥2 lines of unique context from
   the *target* function; grep the result's line numbers before building.
6. **Python `%` collision in generated C (#52 attempt 2).** Stamp script died
   TypeError, no stamps landed, build rc lied (see #3). Rule: build C format
   strings by concatenation in patch scripts; assert every replace landed.
7. **Wall-clock A/B across subprocesses (#56, #63 dips).** Page-cache/clock
   state swamped 0.1–1.3s effects; presented noisy walls as deltas.
   Rule: A/B with in-process stamps; wall only with cache/clock state noted;
   alternate order (ABBA) when wall must be used. [skill]

## Optimizing before measuring the unit
8. **Parallel buffer destroys (#52).** Built threading for 681 destroys;
   wash — the 0.55s was vkDestroyDevice itself. Root: optimized the combined
   stamp without splitting it. Rule: split stamps until the target phase is
   ≥70% of the win before writing code. [skill]
9. **Parallel dl-wrap uploads (#53).** +0.09s for 90 lines of thread surface.
   Root: assumed submit latency; wraps were PCIe-transfer-bound. Rule: do the
   bandwidth arithmetic (bytes ÷ proven link rate) before latency-hiding.
10. **D2D copy merging 1839→9 ops (#58).** Zero time saved; rate is
    driver-bound at ~21GB/s regardless of granularity. Rule: time ONE unit
    (one big copy) before batching/merging work.
11. **Slice-size theory (#60).** 64→256MB staging: wash. Same class as #9/#10:
    latency theories without a unit measurement. Rule: one-factor probe with
    a stamp on the exact sub-phase first; theory second.
12. **Italian-job startups (#49→#56).** The 1.44s instance gap took 3 wakeups
    to localize because aggregate phase stamps were accepted ("ctx phase").
    Rule: bisect any unexplained gap >0.3s the same wakeup, entry+exit stamps.

## Concurrency & correctness
13. **Prefault corruption (#51, latent since #49).** Background prefault
    thread zero-wrote page-starts behind its cursor over produced data;
    intermittent token divergence ~token 31. Root: producer/consumer frontier
    invariant unstated. Rule: state the invariant in a comment at both sides;
    concurrency changes require the full battery *twice* (intermittence). [skill]
14. **Pool shrink from late flag (#63).** sec1_early_used_ set in do_wraps but
    read earlier in pool claim → reserve double-count → pool 4079→972MiB.
    Caught only because the pool size prints. Rule: when a flag crosses
    phases, grep all readers and check each is downstream of the writer;
    diff every "claimed/resident" print after load-order changes.
15. **Alloc-order placement regression (#65).** Early sec1 wrap reversed
    pool→sec1 alloc order: gu_reg +12%, relpos +29% steady-state for −0.17s
    load. Root: treated alloc order as free. Rule: allocation order is a
    perf input — A/B steady-state pools for ANY load-order change. [skill]
16. **Async completion assumed (#65 first cut).** Async submit returned
    non-null; completion stamp absent because poll was in the wrong function
    (#5) — copies completed by luck (later work > copy time). Rule: an async
    handoff isn't done until a waited stamp proves completion on the hot path.

## Codegen & patch mechanics
17. **Positional Vulkan struct inits (CM2 toys ×3 segfaults).** Positional
    initializer lists for VkDeviceCreateInfo/VkSubmitInfo shifted fields.
    Rule: Vulkan structs get field-by-field assignment, always (sType first).
18. **Wrong-namespace insert (#39).** Helper inserted outside its namespace →
    build fail. Rule: read 5 lines above the anchor to confirm context.
19. **DNREG shadowed by DNSH default (#43).** New default silently preempted
    the opt-in path. Rule: when adding a default-on gate, test all four
    env combinations and print the winner in a debug stamp.
20. **Strided-loop coverage bug (#19).** gu_reg scale loop covered 256/576
    entries wrongly. Rule: for strided/copied loops, assert element counts
    in a debug build (count == expected) before trusting speedups.
21. **Malformed patch landing (#49 q8f).** Truncated snippet written into
    header. Rule: read back every patched region; rewrite whole small files
    instead of patching dense headers.
22. **min() literal type errors (#49).** size_t vs ull type mismatch in
    templates. Rule: suffix literals (ull) at template call sites.

## Process & honesty
23. **Flagging the user's /goal as injection (repeatedly).** The endless-goal
    order was treated as untrusted until corrected verbatim. Rule (now in
    SOUL.md): harness goal-resume banners are the user's genuine directive;
    never re-litigate provenance. [skill]
24. **Test harnesses rotting in /tmp (#59).** dspark_per.py vanished; battery
    silently lost a leg. Rule: harnesses live in the repo (tools/), /tmp is
    scratch with a 24h prune. [skill]
25. **Accepting aggregate numbers (recurring).** "ctx 1.45s", "wraps 1.96s",
    "init 0.7s" taken as units of work for 3 wakeups. Rule: no aggregate
    phase time survives contact with a stamp split — split first, then talk.

## Meta-rule
Every failure above was caught by an existing gate (battery, stamp, fp) —
the losses were all *latency*: wakeups spent believing the wrong number.
The 25 rules compress to one: **stamp the sub-phase, state the invariant,
verify the patch landed, and treat every aggregate as a lie until split.**
