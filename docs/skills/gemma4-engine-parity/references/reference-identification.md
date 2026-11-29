# Identifying the real reference before porting an architecture

A parity port has two failure modes that produce the *same* symptom: your arithmetic is wrong, or you are porting an
implementation that was never the thing you must match. They are indistinguishable from output alone, so establish which one
you are in before debugging maths.

## Establish the parity target first

- **When the contract is "identical to upstream X", the reference is X's own code.** Grep the upstream checkout for the feature
  name, arch string, or a signature tensor name (`ctx_mix`, `draft-dspark`, `markov_w2`) *before* extracting a single tensor from
  any other engine's pack. A third-party engine shipping the same model may implement a different generation of the
  architecture; a faithful port of it will never match, and no amount of intermediate-tensor debugging will say why.
- **Bound the search with the feature name, not the model name.** The model name matches vocabulary and licensing boilerplate;
  the internal feature name (`dflash`, `dspark`) lands on the graph builder, the loader, the CLI flag, and the arch table in one
  pass.
- **If a reference binary exists locally, confirm it starts before planning any oracle run.** Exit 127 with *zero* output is an
  import-resolution failure, not silence: `objdump -p <exe> | grep "DLL Name"` lists imports, and a private UCRT shim such as
  `api-ms-win-crt-...private...` is not present on consumer Windows, so that binary needs a local rebuild to be usable at all.

## A parity metric cannot tell you which failure you have

- **Before trusting an acceptance/equality metric, verify both sides consume the same artifacts**: tensor count, tensor names,
  shapes, and layout orientation. If the names disagree, stop measuring and compare tables — a 0/N acceptance count is equally
  consistent with "my maths is wrong" and "these are two different architectures".
- **Name the mechanism difference explicitly when you find it.** "The head emits a 2304-wide correction dotted against a shared
  unembed" and "the head emits a rank-256 vocabulary bias added to the block logits" are different mechanisms that can share
  every tensor name and still never agree. Write the two side by side before writing code.

## Diff two weight packagings at tensor-table level

- Dump each table as `name, dims, type` and normalise indices (`blk.N.`, `markov_wN.`) to compare *generations* rather than
  instances. Absent tensors and transposed shapes are the signal: `[out, in]` in one pack versus `[in, out]` in the other is a
  layout difference, not a naming quirk.
- Renames alone prove nothing; renames *plus* absent tensors (`ctx_mix`, `ctx_norm`, `markov_w2`) prove a different generation.
- **Prove two packagings hold the same weights with high-precision scalars, not names.** A norm's RMS reproduces to several
  significant figures across packagings, and a tiny learned vector in one pack equals the softmax of a matrix row in the other
  (a pre-softmaxed `[4]` mix versus a `[4,4]` matrix softmaxed per output feature). Values matching while names differ is
  positive evidence the packs derive from one checkpoint and the difference is wiring.

## Reading a GGUF without loading it

- Read the header, skip the KV section, then read tensor infos only; never touch the data region to enumerate a table. Skip
  metadata arrays by element type (fixed-width scalars bulk-skipped, strings length-prefixed) — a blind struct walk dies on
  array fields with `MemoryError` on multi-GB files.
- **Dequantise per packaging; never share a decoder across packs.** ggml `Q8_0` is a 34-byte block per 32 weights
  (`fp16 d` + `32 x int8`, `value = d*q`); a separate plane-layout `[rows] f32 scales` followed by `[rows][cols] int8` is a
  different format that merely has a similar name. A shared decoder is the bug.
- **Close the byte budget before trusting any decode**: `data_start + sum(tensor_bytes) == file_size` to within alignment
  padding (tens of bytes). Then sanity-check one tensor's RMS against the scale expected for weights rather than garbage.
- **Validate a fast decoder against the verified slow one before using it at scale.** A per-superblock Python loop over ~1.8M
  superblocks runs for hours; a vectorised numpy version decodes the same 358 MB in seconds. Trust it only after
  `max|fast - slow|` over a few hundred superblocks sits at float noise (measured 1.5e-08 across 51,200 weights). A fast path
  that silently disagrees poisons every downstream logit and presents as a modelling bug, not a decoding one.
- **When two vocabularies disagree in width, read the tokenizer arrays instead of assuming a permutation.** A drafter's
  projections were 200058 wide against a trunk matrix of 201024 rows; `tokenizer.ggml.tokens` showed both files carry exactly
  200058 entries, identical at every index, so the extra rows are padding and ids align by prefix. Settle that from the token
  arrays before building any id mapping - a permutation assumption is unfalsifiable once it is baked into the codec.

## Harness and CLI pitfalls

- **A mode flag that silently does nothing is almost always an argument-count guard.** Read the argv parsing
  (`argc >= 4 && strcmp(argv[2], "--text") == 0`) instead of re-running with different content; a missing third argument falls
  through to the numeric path and can even turn the flag string into token `0`.
- **Confirm a mode engaged through a log line only that mode prints**, not through the absence of an error. "No crash" is not
  "the branch ran".
- **Put a real context length behind any acceptance measurement.** A drafter or speculative head measured against a
  one-position cache is measuring the cache, not the algorithm; verify the prefill path produced N positions (dump byte size
  divided by hidden width) before believing an acceptance number.
