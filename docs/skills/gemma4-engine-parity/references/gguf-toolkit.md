# GGUF inspection toolkit

Five jobs come up constantly when a port disagrees with a reference. Each maps to a small, reusable script shape. Keep
them as tools in the working repo; they are cheap to write and each one retires a whole class of guesswork.

## 1. Tensor table (names, dims, types) - parse the header, never grep the bytes

Read magic, version, counts, then walk the KV section skipping values by type (scalars by width, strings by length
prefix, arrays by element type + count), then read tensor infos. Nothing touches tensor data, so it is fast and memory-light
on multi-GB files and cannot blow up on a large array field.

This is the tool for "does this checkpoint contain X" questions. A `grep` over the file bytes is not: it matches the
tokenizer vocabulary, so ordinary words in the vocab produce false hits and a whole "is there a head for this" question
gets answered wrongly. Parse 700+ tensor entries and report the count instead.

**Record array-typed keys, do not just skip past them.** A walker that stores scalars and merely advances over arrays hides
the most authoritative metadata in the file: `dflash.target_layers = [5, 23, 41, 48]` is an array, so a scalar-only reader
reports the key as absent - and that absence was believed across a dozen inspections while the answer sat in the file.
Keep a second mode that materialises arrays (element type + count, then the elements), and whenever a key you expect is
missing, re-read with it before concluding anything.

## 2. Dequantise to f32 - implement the actual block format, then prove it

GGML block formats are not interchangeable between packs. `Q8_0` is a 34-byte block per 32 weights: an fp16 scale `d`
followed by 32 int8 values, `value = d * q`. A separate-plane layout with a per-row float scale is a different format that
happens to produce plausible numbers on a few rows.

Two cheap proofs that the decoder is right:

- Close the byte budget: `data_start + sum(tensor_bytes)` must equal the file size modulo alignment padding. A mismatch of
a few hundred bytes is padding; a mismatch of megabytes is a wrong element size.
- Check the decoded statistics are model-like: weight rms in the 1e-2 range for projections, norm weights centred near 1.

The strongest cross-check is free: a value decoded from one pack should reproduce a value measured independently in another.
A norm tensor whose rms matches to four significant figures across two packagings proves both decoders agree and that the
two packs derive from the same checkpoint.

## 3. Compare tokenizers - a vocab-size difference may be padding, not permutation

When projection weights are narrower than the trunk's embedding rows (for example 200058 against 201024), do not assume a
remapping tensor is required. Ports often pad the embedding matrix with unused rows. Compare the tokenizer token arrays
index by index: identical entries up to the smaller length means the narrower matrix is a prefix and ids line up directly.
Settle it with data before designing any d2t mapping.

## 4. Patch a scalar metadata value

GGUF v3 stores scalars inline in the KV section, so rewriting an integer with a same-size value in place is safe and shifts
nothing. Copy the file (never edit the original another process depends on), seek to the value offset found while parsing,
write, then re-read to verify.

Changing a value to a different *width*, or dropping array elements, changes the header length and therefore the data-start
offset. Allowed only if you rebuild the header and move the data section - see `references/upstream-reference-runs.md`.

## 5. Reindex layers (visit-indexed export -> physical-indexed)

If per-layer arrays carry more entries than there are layer tensors, the export uses a different indexing convention.
Truncating is correct only when the arrays are periodic with the declared block size; assert
`vals[i] == vals[i % period]` for every entry and refuse to write otherwise. Getting the selection wrong miswires layers
silently instead of failing loudly, which is far worse than refusing.

## 6. Consume decoded weights in ggml's layout, not numpy's

ggml is column-major with `ne0` fastest: element `(i, j)` lives at offset `i + ne0*j`. Reading a tensor's flat f32 dump
with `np.fromfile(...).reshape(dims)` in row-major order therefore yields the **transpose** of the matrix the file
represents. For a `mul_mat` weight of ggml dims `(ne0, ne1)`:

```python
W = flat.reshape(ne1, ne0)      # (out, in)
y = x @ W.T                     # matches ggml_mul_mat
```

The tell is a magnitude that is right to four decimals while the content looks uncorrelated: with the wrong orientation a
`[2304, 3072]` q-projection gave rms 1.6453, with the correct one 1.9230 against a reference 1.9231. Every projection in a
forward pass carries this silently - nine matmul sites in one small block - so implement it once in a single helper and
route all of them through it rather than reshaping per call site.

A contiguous row of a `(vocab, rank)` matrix is the correct lookup for an embedding-style gather (`W[token]`); slicing the
row-major view instead yields a strided run of unrelated values and produces plausible-but-wrong vectors.

## Speed: pure-Python per-block decoders do not scale

A per-superblock Python loop over ~1.8 million superblocks (a 463M-weight unembed) runs for hours. Vectorise instead:
read a chunk of blocks as uint8, view the fp16 scales as `<f2`, build `u[g]` by repeating group indices, and unpack
packed quants with a 4-byte gather, shift and mask:

```python
pl_pad = np.concatenate([pl, np.zeros((nsb, 4), np.uint8)], axis=1)
by, sh = bp >> 3, (bp & 7).astype(np.uint32)
w = np.zeros((nsb, QK_S), np.uint32)
for k in range(4):
    w |= pl_pad[:, by + k].astype(np.uint32) << np.uint32(8 * k)
q = (w >> sh[None, :]) & np.uint32(mask)
```

Write chunk results into a `np.memmap`. **Validate the fast decoder against the slow verified one on a few hundred blocks
first** and report max absolute and relative error: a fast decoder that silently disagrees poisons every downstream logit,
and the resulting failure looks like a modelling error rather than a decoding one.
