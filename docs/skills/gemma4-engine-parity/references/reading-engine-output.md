# Turning engine output into text, and judging it

A hand-written engine prints token IDs. Nobody can tell whether `149876` is a correct answer or a repetition loop,
and every "the logits look plausible" conclusion is unfalsifiable until the bytes are decoded. Build the decoder
first - before the first KV cache, before the first kernel, before any speed claim.

## Build the detok tool before anything else

The GGUF already contains `tokenizer.ggml.tokens`; nothing needs to be extracted externally. If the repo has a
tokenizer extractor (e.g. `wubu_gguf_tokenizer_extract(path, &data)` giving `char **tokens`, `int n_tokens`), the CLI
is ~60 lines: parse ids, print `tokens[id]` with three rewrites.

- **U+2581 (bytes `E2 96 81`)** is SentencePiece's space marker -> print `' '`.
- **U+0120 (bytes `C4 A0`, rendered `Ġ`)** is byte-level BPE's space marker -> print `' '`. Missing this turns
  `" the The capital"` into `"ĠtheĠTheĠcapital"`, which reads like mojibake and hides a real repetition loop.
- **`<0xNN>`** is a raw byte fallback -> print `(char)strtol(hex)`.

Traps that cost time:

- The extractor's `free()` already owns the token strings and the array. Freeing `tokens[i]` first and then calling
the extractor's free is a double free, and because C stdio is block-buffered the crash lands **after** the output -
so a segfault with no visible output is usually a teardown bug, not a decode bug. `fflush(stdout)` before teardown
makes that distinguishable.
- A native `.exe` cannot open an MSYS path like `/tmp/ids.txt`. Write id files under `$TMPDIR` or a
  `C:/...` path when passing `-f` to a native binary.

## Reading the result: structural or numeric?

Decode the whole top-k, not just top-1.

- **Expected token present in top-k but not first** -> numeric drift; look at accumulation precision, quantisation,
  norms.
- **Expected token absent from the top-k entirely** -> structural; something upstream is wrong (embedding lookup,
  tensor wiring, norm, head) and tuning precision will never fix it. Stop optimising and go bisect stages.

Concrete shape of the check: prompt `"The capital of France is"` in its proper chat template must have
`" Paris"` in the top few. A measured engine produced top-5 `","`, `" "`, `" The"`, `":"`, `" |"` - i.e. structurally
wrong - while every internal stage "looked plausible".

Also decode the prompt itself back to text before trusting a generation: a prompt that decodes to garbage was never
the prompt you thought you were testing.

## Separate loop bugs from upstream bugs in one run

For looped / multi-pass architectures, rerun the same prompt with the loop count forced to 1. If single-pass is also
incoherent (or worse), the defect is upstream of the pass structure - embedding, layer 0..N wiring, final norm, or
head - and no amount of message/pass debugging will find it.

## Do not start speed work until text is coherent

An engine can pass kernel parity sweeps (bit-identical dots), consume the KV cache exactly, and still write `", then"`
for "The capital of France is". Parity of components is not coherence of the product. Order of work is:

1. decode output to text,
2. get one prompt class right end to end,
3. then cache, then kernels, then threads.

Performance work done before step 2 can be entirely wasted, and the numbers get quoted as progress for an engine
that does not answer questions.
