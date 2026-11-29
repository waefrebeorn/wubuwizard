# Standing up another engine as an oracle, and inventorying a clone set

For parity work the reference must be an engine that (a) runs the checkpoint and (b) is sanctioned by the
project. Which engine that is, is a project decision, not a technical one: one engine is the **semantics
standard**, a second may be the **workflow standard** for memory/benchmarking practice, and an engine the user
has ruled out is out — even when its source answers a question fastest. Read the repo's own standards document
first; when it and a convenient source disagree, the standards document wins.

## Is the clone actually complete?

`git status` reporting clean does NOT mean the working tree is on disk. A sparse checkout keeps files in the
index with the skip-worktree bit set, so every count taken from `git grep` describes the INDEX while the
build sees a half-empty tree.

```
git -C <repo> config core.sparseCheckout                 # true => sparse
git -C <repo> ls-files -v | grep -c '^S'                 # skip-worktree count
git -C <repo> sparse-checkout disable && git -C <repo> read-tree -mu HEAD
```

Four clones in one engine set were sparse (one with >3k files absent, another >10k). Consequences to expect:
builds fail on files that "should" exist (`cmake/<name>.cmake` not found), and any "engine X supports model Y"
count is inflated or deflated by whatever happened to be materialised. Rule: **`git grep` reads the index,
`grep -r` reads the disk** — when the question is what an engine implements, the disk is the truth, and check
the sparse flags before quoting any count.

## Building an engine whose dependency fetch is blocked or unwanted

A project that declares its dependency via CMake `FetchContent` can be pointed at a local checkout instead of
cloning, which is the escape that keeps a banned or offline dependency out of the tree:

```
cmake -B <build> -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DFETCHCONTENT_SOURCE_DIR_<UPPERCASE_NAME>=<path to local source>
```

Two follow-ons that are easy to miss, both of which look like the project's own bug:

- **Include paths are not inherited from a supplied source dir.** If the project expected the fetched tree's
  headers, add them yourself: `-DCMAKE_CXX_FLAGS="-I<src>/<include-dir>" -DCMAKE_C_FLAGS=...`.
- **A vendored subdirectory often holds only the format tables, not the public headers.** Check what the
  project actually tracks there before assuming a fetch is unnecessary: a directory containing the block-layout
  header and licence text implies the public headers still come from the dependency.
- **MinGW: `CreateFile2` and friends need `_WIN32_WINNT` set.** `-D_WIN32_WINNT=0x0A00` in the compiler flags;
the error is `'::CreateFile2' has not been declared; did you mean 'CreateFileW'?` in any vendored HTTP client.

Record the dependency's commit or tag beside any oracle number, and refuse a stale one: a pinned-but-old copy
of an engine can disagree with the standard on the very semantics you are checking, which turns the oracle into
a second opinion of unknown age.

## Verify the oracle can LOAD the file in hand, not just the architecture

Supporting an architecture in source is not the same as loading the specific GGUF on disk. A model whose core
layers are stored once and looped is rejected outright — `check_tensor_dims: tensor 'blk.24.attn_q.weight' not
found` — because the loader reads the logical layer count (48) and demands every physical block, while the file
stores 24 and repeats the core. Probe loadability BEFORE building comparison infrastructure around an engine:

```
<oracle>/llama-cli.exe -m <file.gguf> -p "The capital of France is" -n 4 --temp 0 -st -ngl 0
```

Three Windows/MinGW follow-ons, each of which masquerades as a different problem:

- **A freshly linked dynamic exe exits 127 and prints nothing at all.** The MinGW runtime DLLs cannot load, so
  every argument error you chase is fictional. Reconfigure with `-DCMAKE_EXE_LINKER_FLAGS="-static"`, rebuild,
  and require `--version` to answer before trusting any other result.
- **The CMake target is not the binary name.** `--target llama-cli` fails with `unknown target 'llama-cli', did
you mean 'llama-app'`, and target `llama-app` produces `bin/llama-cli.exe`. List the real targets with
  `cmake --build <dir> --target help | grep -v phony` rather than guessing from the binary you want.
- **CLI flags drift between versions.** `-no-cnv` was removed in favour of `-st` / `--single-turn`; the failure
  is `error: invalid argument: -no-cnv`, which reads like a broken build rather than a renamed flag. Read the
  error, then `--help`, before rebuilding.

Also note which build toggles are load-bearing: disabling the server target to dodge a vendored HTTP client can
break the umbrella app target's link (`cannot find -llama-cli-impl`), so fixing `_WIN32_WINNT` and leaving the
server enabled is usually cheaper than pruning targets.

## Before declaring the file un-loadable, look for a mainline repack

The same checkpoint repo often ships a second copy in the layout the mainstream loader reads: identical tensor
bytes, different names and metadata only. The vendor usually states the agreement between the two files
(perplexity against KLD), which makes it a usable stand-in. Look for a `Mainline_Support/` folder, a `*_mainline`
suffix, or a per-layout subdirectory; the extension is sometimes deliberately changed so listing tools do not mix
the two, so rename after download:

```
curl -L -o model.gguf "https://huggingface.co/<org>/<repo>/resolve/main/Mainline_Support/<name>.gguf_file"
<oracle>/llama-cli.exe -m model.gguf -p "The capital of France is" -n 4 --temp 0 -st -ngl 0
```

That turns "no oracle exists for this layout" from a blocking question into one large download, which is cheap
next to a bisect run against guesses. Only when there is no repack AND no layout-aware build does the block
become real: then stop and ask for the architecture spec or one known-good (prompt → next token) pair, because
bisecting without ground truth turns one unknown into a chain of guesses that each cost a build and a benchmark.

## Using the oracle

Prefer an engine that ships **seam dumps** (per-op intermediates under a flag) over one that only prints text:
a seam-by-seam diff localises a defect in one run, while final-logit comparison only says the graph is wrong.
Validate the oracle before trusting it — a reference implementation that ships its own floating-point
comparison against the model's upstream code, with a stated `max|dlogp|`/KL/top-1 agreement, is worth far more
than one that merely runs.

## Per-node seam dumps with llama-eval-callback

```
<oracle>/llama-eval-callback.exe -m model.gguf -p "<prompt>" -n 1 --temp 0 -ngl 0 -c 512 > dump.txt
```

Every executed node is one line plus a value block:

```
common_debug_cb_eval:   l_out-0 = (f32)  ADD(ffn_inp-0{2304, 3, 1, 1}, ffn_out-0{2304, 3, 1, 1}) = {2304, 3, 1, 1}
    [ [ [ 0.2097, -0.0531, -0.0882, ..., -0.1687, -0.2858, -0.2617 ],
```

Reading it: the name carries the layer suffix the graph assigned (`embd`, `Qcur-0`, `attn_out-0`, `ffn_inp-0`,
`l_out-0`, `ffn_moe_topk-0`); `ne` is `{ne0, ne1, ne2, ne3}`, so `{2304, 3, 1, 1}` is 2304 features by 3 tokens
laid out token-major; and the printed values are elided to the first and last three per row — enough to
discriminate a stage, not enough to compute a full-vector statistic. This tool also rejects wrapper-only flags
(`error: invalid argument: -st`) that the chat CLI accepts, so drop them here.

Bisect order by cost, each step retiring a group of suspects: post-embedding stream (tokenizer, embedding rows,
dequantiser, embedding norm) → `Qcur-0` (input norm, q weight binding, q clip/scale) → `attn_out-0` → `l_out-0`.
A first divergence at `Qcur-0` while `embd` matches to four decimals puts the defect in the first few operations
of the first layer rather than somewhere in a 40-plus-application loop, which is the difference between one
afternoon and a week. Expect the reference to look strange in ways that are not bugs: attention outputs that are
near-zero or exactly zero across a whole head mean the learned sink absorbed that head's probability mass, so a
correctness check must reproduce the collapse rather than treat it as degeneracy.

## Getting the specification itself

Two HTTP calls outrank any blog or forum post, and are the fastest way out of an "is this even the right
architecture" argument:

```
curl -s "https://huggingface.co/api/models?search=<arch>"                     # find the official org repo
curl -sL "https://huggingface.co/<org>/<repo>/raw/main/config.json"           # authoritative hparams
curl -s -o modeling_<arch>.py -w '%{http_code}' \
  "https://raw.githubusercontent.com/huggingface/transformers/main/src/transformers/models/<arch>/modeling_<arch>.py"
```

A 404 on the last means transformers has not merged the architecture yet; the fallback is the loader's own graph
in `src/models/<arch>*.cpp`, which for a converted checkpoint is also the arithmetic authority. Read `config.json`
even when the GGUF looks healthy: a field that disagrees with an engine constant (`sliding_window_size`,
`rel_extent`, `num_experts_per_tok`, a per-layer `local_layer_ids` list) is a defect that logits will not name.
