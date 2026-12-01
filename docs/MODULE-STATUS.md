# Module reachability audit

Method: for every `src/*.c` with an exported `wubu_*`/`in2_*` function, count references to those
functions from other `src/*.c` and from non-test `tools/*.c`. A module is **used** when the engine
itself calls it, **test-only** when only a `tools/test_*.c` calls it, and **unreachable** when
nothing but its own translation unit mentions it. Re-run with the snippet at the bottom.

Measured on this tree:

| status | modules |
|---|---|
| reachable from the engine | 156 |
| **test-only** (only their own gate calls them) | **376** |
| **unreachable** (not even a gate) | **8** |

This is not automatically wrong — a research tree accumulates candidates and each one carries a
gate, which is better than the alternative. But "has a gate" is not "is wired", and the difference
should be visible instead of implied.

## The eight with no caller at all

| module | note |
|---|---|
| `wubu_backend_cuda.c` | the GPU backend — no caller. The GPU lane exists but is not dispatched from the engine. |
| `wubu_q4k_m.c` | Q4_K matrix path, no caller. |
| `wubu_safetensors_model.c` | safetensors model path; the bridge is used, this is not. |
| `wubu_ssm_workspace.c` | SSM scratch space, no caller. |
| `wubu_graph.c` | graph container, no caller. |
| `wubu_multiteach.c` | teacher/student helper, no caller. |
| `wubu_poincare_ssm_backward.c` | backward pass, no caller (no training path here). |
| `dspark_markov.c` | name does not follow the `wubu_` convention at all. |

## Performance modules that are test-only — the ones worth checking first

These are the modules where "test-only" is most likely to mean the engine built its own copy
inline, i.e. the second-copy problem the tree standard forbids:

`wubu_gemv_dispatch.c`, `wubu_gemv_tune.c`, `wubu_attn_kernels.c`, `wubu_fast_attn.c`,
`wubu_vecdot_dispatch.c`, `wubu_vecdot_q4_0.c`, `wubu_vecdot_q3_k.c`, `wubu_simd_quant.c`,
`wubu_hadamard.c`, `wubu_flashdecode.c`, `wubu_flash_prefill.c`, `wubu_megakernel.c`.

Before wiring any of them, the question to answer is: **does the engine already do this work inline?**
If yes, the fix is to delete the inline copy and call the module, not to add a second caller.

That question was asked of the first entry and the answer is *not* the obvious one.
`wubu_gemv_dispatch.c` exposes `wubu_disp_init/reladder/gemv/stats` over a
`wubu_precision_plan_t` — it is a **policy layer**, not a kernel. The engine's inline code is a
per-quant-type kernel dispatch (`in2_gemv_rows` routing `ty16/ty17/ty19`, plus `dot_row_q2_0`,
`dot_row_iq2_xs`, `dot_row_nvfp4`), which is the part that was tuned this session. So there is no
duplicated kernel to remove: there are **two answers to the same dispatch question**, one measured
and used, one unmeasured and unused. Wiring the module means replacing a tuned dispatch with an
untuned one, so the honest step is a measurement, not a deletion — and until then the module is
correctly labelled unreachable rather than quietly counted as wired.

## What this audit does not claim

- Reference counting is textual, so a function called only through a function pointer looks
  unreachable. Confirm by reading before deleting anything.
- "Test-only" says nothing about correctness — EG-16 (`wubu_sleep_alloc.c`) is test-only and its
  gate is honest about modelling policy rather than VRAM.
- Nothing here should be deleted on the strength of a name. The rule that produced this list is
  *surface it*, not *remove it*.

## Re-run

```python
import re, pathlib, collections
src = pathlib.Path('src')
defs = collections.defaultdict(list)
for f in src.glob('*.c'):
    for m in re.finditer(r'^[A-Za-z_][A-Za-z0-9_ \*]*?\b((?:wubu|in2)_[a-z0-9_]+)\s*\([^;]*\)\s*\{',
                         f.read_text(errors='ignore'), re.M):
        defs[m.group(1)].append(f.name)
files = [f for f in src.glob('*.c')] + [f for f in pathlib.Path('tools').glob('*.c')
                                        if 'test' not in f.name]
texts = {f: f.read_text(errors='ignore') for f in files}
for mod in sorted(src.glob('*.c')):
    own = {fn for fn, fl in defs.items() if mod.name in fl}
    refs = sum(len(re.findall(r'\b' + re.escape(fn) + r'\s*\(', tx))
               for fn in own for f, tx in texts.items() if f.name != mod.name)
    if refs == 0:
        print(mod.name, len(own))
```
