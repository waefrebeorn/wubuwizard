# Standing up a runnable reference implementation

Use when parity work needs a reference you can *execute*, not just read. Reading a reference's source answers "what should
it do"; only a running reference answers "what does it actually produce on this model, on this machine".

## Standing rules for this work

- **Research upstream before the next local experiment.** When the port disagrees with you, search the project's docs,
  issues and merged PRs first: one fetch of the architecture contract ("the anchor is `norm(E[a])`, the seven masks are
  `mask_embd`") retires a guess, and an upstream metadata list documented as 1-based settles an index convention that
  otherwise costs hours of dump archaeology.
- **Instrument before hypothesising, and make every dump self-identifying**: occurrence index in the filename, `ne[]` in a
  sidecar. Never conclude anything from a tensor whose graph identity you cannot name - the first occurrence of a name is
  usually the warmup/reserve graph, and a reserve dump looks exactly like a small real one.
- **Identity is decided by correlation on aligned layouts, never by a norm matching.** Equal norm with zero correlation is
  different data (wrong tensor or wrong extraction), not a scale and not a transpose.
- **Localise outside-in, then switch to a token-level gate.** Match intermediate tensors only while each probe comes from a
  graph you can identify; once the inputs are verified, drafted-token identity is the only meaningful test, and continuing
  to diff tensors after that gate fails means measuring an unknown graph.

## Build it locally before trusting any prebuilt binary

A prebuilt reference binary that exits with no output and no error text is usually a DLL-load failure, not a version
mismatch. Run it once, and if it produces literally nothing, check its imports: a MinGW/UCRT build can import
`api-ms-win-crt-private-l1-1-0.dll`, a private UCRT shim that consumer Windows does not ship. The fix is to rebuild with
MSVC, which links the public UCRT:

```bat
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cmake -S <src> -B <src>\build-msvc -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON
cmake --build <src>\build-msvc --target llama-app -j 6
```

- Target names drift: `llama-cli` may now be `llama-app`, producing a multicall `llama.exe`. Read the linker error
  (`unknown target 'X', did you mean 'Y'?`) rather than guessing.
- Enable the server even for CLI-only work: the CLI target links `llama-server-impl.lib`, so `-DLLAMA_BUILD_SERVER=OFF`
  fails at link with `LNK1181: cannot open input file 'llama-server-impl.lib'`.
- A changed `-D` option is ignored if the build dir already has it cached; clear the build dir or the reconfigure is a
  silent no-op that reproduces the old failure.
- Relinking over an artefact that a previous run mapped fails with `LNK1104: cannot open file 'bin\*.dll'` (or `'bin\*.exe'`).
  Delete the stale DLL/exe and relink rather than retrying: deleting always succeeds when replacing does not, and that
  asymmetry is the tell. Build `-j 1` to remove the concurrent-link variant, and stop any still-running `llama.exe` first —
  it keeps `llama-common.dll` open.

Verify with a version command before spending time on a model load. `--version` printing a build string is the proof the
binary runs.

Invoke the build script from bash as `cmd /c script.bat`, not `cmd //c` — when MSYS path conversion is disabled the double
slash is passed through literally and cmd opens an interactive shell that prints a banner and runs nothing, which looks like
a silent build failure.

## Driving a multicall CLI

The modern entry point is `llama.exe <command> ...` with `cli`, `serve`, `completion`, `bench`, `quantize`, etc. Flag and
command names change between releases; read the error, it is literal:

- `--draft-max` / `--draft-n` were removed -> `--spec-draft-n-max`.
- Speculative types are spelled `draft-<name>` (`draft-dspark`, `draft-dflash`, `draft-eagle3`), and are inferred from the
  draft GGUF's metadata when a draft model is passed, so the type flag is usually unnecessary.
- `completion` accepts draft cache types but **not** a draft model, so it cannot exercise speculation.
- `cli` may force conversation mode and reject `-no-cnv` even though `arg.cpp` defines it, which wraps the prompt in a
  chat template and destroys comparison against a raw-text reference.

The combination that works for raw-prompt parity work is `serve` plus a POST to `/completion`:

```bash
./llama.exe serve -m trunk.gguf -md drafter.gguf --spec-type draft-dspark --spec-draft-n-max 7 -c 2048 --port 8099
```

```python
body = json.dumps({'prompt': raw_text, 'n_predict': 16, 'temperature': 0.0, 'top_k': 1, 'seed': 0,
                   'cache_prompt': False})
```

`/completion` takes the prompt verbatim with no chat template; `/chat/completions` does not.

## Read the startup log as evidence, not decoration

Before trusting any comparison, confirm in the log that the reference feature actually engaged:

```
adding speculative implementation 'draft-dspark'
- n_max=7, n_min=0, p_min=0.00, block_size=8, mask_token_id=0, n_extract=4
- sample_from_anchor=false, has_markov_context=true
```

Those parameter lines are free independent confirmation of the parameter set you implemented against. A model that loads
and generates but never prints an acceptance line is not speculating, and comparing against it measures nothing.

At the end of a run the server prints the metric that matters:

```
draft acceptance = 0.14894 ( 7 accepted / 47 generated ), mean len = 2.00
```

That is the acceptance target for the port, measured on the same prompt and model. Without it, "0 of 7 drafts accepted"
looks like a defect; with it, a reference at ~15% makes clear the drafter is expected to be imperfect and the gap is real.

## Read acceptance from the response, not from one log line

The `/completion` response carries the same counters as fields, which is what an automated loop should use:

```
timings.draft_n        timings.draft_n_accepted
```

Acceptance varies per request (0.10 with `n_predict=16` and 0.149 with `n_predict=12` on the same prompt and model), so
report it as a band measured per request, never as a constant quoted from a single run. Compare only at `temperature 0` on
the identical prompt.

### Do not read a small match as signal

Before calling any acceptance number progress, check *which* positions matched. A lone match is usually the most frequent
token in the language (a space) and says nothing about the drafter. Two cheap guards:

- Print the matched indices, not just the count. One match at a position whose oracle token is a space is a coincidence
  until proven otherwise.
- Validate out of sample on a prompt whose continuation tokens are all distinct. A prompt built by repeating one sentence
  makes the model loop (`1377 68014 1377 68014 ...`), and a looping oracle lets a broken implementation "match" by chance.
  Discard such a prompt rather than reporting a hit against it.

### A parameter sweep that does not separate is an elimination, not a failure

Sweeping variants (tap orderings, tap phases, offset conventions) and getting 8 at 1/N and 16 at 0/N means the parameter is
not the cause: if it were, some variant would separate from the pack. Record the elimination and move to the next variable
instead of promoting the best of a flat distribution to "the fix".

## Dump the reference's internal tensors instead of inferring them

When the port disagrees and every input-side variable has already been varied, stop forming hypotheses and read the
reference's own intermediate values. `llama_context_params` carries `cb_eval`; a callback that writes named tensors to disk
turns any graph node into evidence without touching the model code:

- Install it where context params are assembled (the shared `common_*` path), gated on env vars so normal runs are
  untouched: `LLAMA_DUMP_DIR=<dir>` and `LLAMA_DUMP_MATCH=<semicolon-separated substrings>`.
- `ask=true` means "do you want this tensor" — return true. On the real call read device buffers with
  `ggml_backend_tensor_get`, or use `t->data` directly when `ggml_backend_buffer_is_host(t->buffer)`.
- Dump EVERY occurrence of a name, never just the first. "Once per name" captures whichever graph ran first — the
  warmup/reserve graph — and then silently suppresses the graph you actually wanted. The reserve path returns early with
  `n_tokens` of 1-2 (a real draft block is 8), so the dump reads back as 2 slots and every comparison built on it is
  fiction. Index the filename (`name-<n>.bin`) and write `ne[]` into a `.txt` sidecar, so the slot count lives in the file
  and not in your assumption.
- Prefill is chunked, so one graph's dump holds that chunk's rows only: a 263-token prompt yields a 259-row dump. Compare
  against rows actually captured, and never align two dumps by row index when their token counts differ.

Useful node names in practice: `inp_target_features` (the taps the drafter consumes), `f_rnn` (the recurrent context
vector), and the drafter's final logits tensor.

## Identify which states a reference consumes: metadata list first, then elementwise diff

**The authoritative list is usually metadata, and it is usually an ARRAY.** Before inferring anything from visit
arithmetic, look for a per-target index list in the draft/aux model's KV section - DSpark carries
`dflash.target_layers = [5, 23, 41, 48]`. Those ids are **0-based visit indices into the trunk's per-visit layer-input
array**, not layer numbers and not 1-based visit counts. A scalar-only GGUF reader skips arrays and reports the key as
absent, which is how a correct list goes unnoticed across a dozen metadata inspections; re-read with an array-capable
reader before concluding a key is missing.

A dumped `[n_extract, n_embd, n_tokens]` tensor is tap-fastest (`ne[0] = n_extract`). Reshape to
`[n_extract, n_tokens, n_embd]` and cosine-match every tap against all the candidate dumps you already hold (per layer,
per pass). This answers "which states does it actually read" from the reference's own numbers:

```
tap 0 -> L04_p0  cos +0.999918
tap 1 -> L10_p1  cos +0.994184
tap 2 -> L16_p2  cos +0.987634
tap 3 -> L22_p2  cos +0.648514
```

An earlier version of this file concluded from that table that tap 3 was `L22_p2`. It was wrong: a cosine over views
reshaped differently is a plausible-looking number that can mean nothing, and the metadata list contradicted it. Prove the
set by dumping *every* visit input and diffing elementwise instead - instrument each `t_layer_inp[visit++]` assignment in
the trunk's layer loop with `cb(cur, "trunk_inp", visit)` and match:

```
tap 0 = visit 5    mean|diff| 0.00000     (neighbouring visit 4 -> 1.43)
tap 1 = visit 23   mean|diff| 0.00000
tap 2 = visit 41   mean|diff| 0.00000
tap 3 = no match   best neighbour -> 2.88
```

`0.00000` is bit-identical and settles the question permanently; it also proves the trunk's weights, schedule and numerics
at widely separated points in the sequence. A lone outlier like tap 3 stays an open question - do not average it away, and
do not promote the best-of-a-flat-set to "identified".

The same trap applies to your own dumps: a hook named `*_out` / `l_out` writes the layer's OUTPUT, while a tap is the state
ENTERING visit k - which is the output of visit k-1. The same tap measured 1.52 against our `V005` dump and 0.0150 against
`V004`; the index convention, not the engine, was wrong. Encode the convention in every dump name (`v_in_k` vs `v_out_k`)
or you will re-derive it each time and call the engine broken in between.

### Use elementwise difference once layouts can differ

Report `mean|diff|` and `max|diff|` after aligning the layout; keep cosine only for same-shaped, already-aligned tensors.
Two conclusions in one session had to be retracted for violating this: an "orthogonal content" verdict on projections that
were in fact correct to 0.028, and a tap identification that the metadata list contradicted. A norm matching to four
A norm matching to four decimals while the content looks uncorrelated is a *layout* bug (see the ggml orientation rule in
`references/gguf-toolkit.md`), not a modelling one.

Equal norms with ~zero correlation is the stronger signal and has a different cause: it means **different data**, so check
that the tensor you loaded is the tensor you think it is before touching orientation. Hand-rolled f32 extraction is the
usual culprit (stale copy, wrong source file, an extraction that normalised rows on the way out). Our mask rows matched the
reference at 0.5956 rms while correlating 0.008 - a scale error keeps correlation high with a constant ratio and a
transpose leaves a permutation signature; zero correlation with equal norm is simply another vector.

When the two sides tokenise differently, force alignment with a single-token prompt instead of hunting for an offset: one
token on both sides makes row 0 correspond exactly, and RoPE at position 0 is the identity, so a weight check becomes a
plain vector diff. A 263-vs-259 position mismatch cannot be rescued by scanning for the best row - that search returns a
meaningless "best" around 2.5 and reads as a defect.

The same correlation applied to a quantity you compute yourself is the cheapest proof a sub-path is correct: matching the
reference's `f_rnn` at cosine 0.9987 on the first row moved the whole context-mixing path (weights, norm, layout) from
"believed" to "verified" without touching the remaining unknowns.

### RoPE positions are per-sequence, not absolute

A draft/noise block is its own sequence: its positions restart at 0 rather than continuing from the anchor's position.
Sweep the base and take the one that makes the post-norm, post-RoPE tensor match:

```
no rope        max|diff|  6.167
rope@0         max|diff|  0.077   <- exact
rope@256..259  max|diff| ~25
```

The error is invisible in the architecture and fatal in the maths: every tap, RoPE and offset experiment run before the
fix inherits it, so establish the position base at the same time as the first projection check.

## Check the reference loader's indexing convention before blaming your own wiring

Reference loaders commonly read `block_count` as the number of *physical layers* and demand one tensor set per layer. A
checkpoint exported in a different convention (for example one whose `block_count` equals a *visit* count while holding
half as many layer tensors) fails to load with:

```
check_tensor_dims: tensor 'blk.24.attn_q.weight' not found
key <arch>.attention.head_count has wrong array length; expected 24, got 48
```

Before rewriting headers to force a fit, search the model directory for an alternative export (a `mainline/` subdirectory
is a common place). A correct export usually already exists, and patching a scalar only exposes the next array-length
mismatch. Upstream's `--override-kv KEY=TYPE:VALUE` covers scalar metadata when a same-size patch is genuinely needed.

If you must rewrite, note that GGUF tensor offsets are relative to the data-section start, so shortening the KV section
moves nothing inside the data: rebuild the header, realign the data start, and copy the data region verbatim. Truncating
per-layer arrays is lossless only when the arrays are provably periodic with the declared block size - assert that and
refuse otherwise, because the wrong selection silently miswires the layers rather than failing.

## Localise by stage, not by theory

Once the reference is instrumented, stop varying hypotheses and walk the graph from its input forward. Each stage gets one
cosine against your own construction, and the FIRST stage below ~1.0 is where the bug is:

```
reference block input, mask row            cos +1.000000   (rms identical)
reference block input, anchor row          cos +1.000000
reference layer-0 pre-attention norm       cos +1.000000
reference layer-1 / layer-2 norms          cos +0.09       <- downstream of layer 0's output, so expected
```

Three exact matches confine the defect to a single layer's attention-or-FFN, which is a different job from "the model".
Do this before touching arithmetic: a 0-of-N acceptance with every input verified narrows to one stage, while the same
0-of-N with no verified stages says nothing at all.

### Verify your implementation's INPUTS against the reference's dumped inputs first

A wrong input travels through correct math and makes every architecture check look like it failed. If a stage that
consumes an input disagrees, dump the reference's raw tensor *before* its normalisation (`cb()` it there, or name it) and
cosine it against the vector your side feeds in:

```
cos(reference raw anchor embedding, our engine's dumped "anchor embedding") = 0.066
cos(reference position 0, tok_norm(that raw embedding))                    = 1.000000
```

The second line is the useful one: it proves the formula was right and the *vector* was wrong. Your own debug dumps are
not automatically trustworthy - validate any dump used as an input against the reference before concluding anything from
the stages downstream of it. In this case the engine's embedding dump matched neither the reference's anchor nor the
packaged embedding row, so every hypothesis tested through it was measured against a corrupted input.

### Check for existing tensor names before patching new ones in

Model code often already names the nodes it cares about through its own callback (`inp_noise_embd`, `noise_norm-<il>`,
`Qcur`, `Kcur`, `Vcur`). Grep the model source for `cb(` and try those names in `LLAMA_DUMP_MATCH` before editing graph
code at all - it saves a rebuild.

When a node genuinely has no name, `ggml_set_name(t, "name")` is enough. Add it immediately before the build call and
keep the build call: dropping the adjacent `ggml_build_forward_expand(g.gf, t)` removes that output from the graph and the
run quietly produces nothing useful, which reads as a modelling failure rather than a missing line.

A named node is not a computed node. ggml prunes any node with no consumer, so a `cb` attached to a `reshape` that feeds
`rms_norm` never executes: the string is present in the binary and the dump directory is empty. Give it real work -
`cur = ggml_scale(ctx0, cur, 1.0f);` immediately before the `cb` - and grep the DLL holding the model code, not the thin
launcher exe, when checking whether an edit is in the build at all.

