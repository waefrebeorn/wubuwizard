# GGUF metadata probing

## Value sizes by GGUF type

| type | meaning | bytes |
|---|---|---|
| 0 | UINT8 | 1 |
| 1 | INT8 | 1 |
| 2 | UINT16 | 2 |
| 3 | INT16 | 2 |
| 4 | UINT32 | 4 |
| 5 | INT32 | 4 |
| 6 | FLOAT32 | 4 |
| 7 | BOOL | 1 |
| 8 | STRING | 8-byte length + bytes |
| 9 | ARRAY | uint32 element type + uint64 count + payload |
| 10 | UINT64 | 8 |
| 11 | INT64 | 8 |
| 12 | FLOAT64 | 8 |

Type 6 is the common desync bug: treating it as FLOAT16 (2 bytes) shifts every subsequent KV pair and can produce a multi-megabyte garbage dump.

## Parser recipe

- Read the 24-byte header as `magic(4s), version(I), n_tensors(Q), n_kv(Q)`.
- For each KV: read a u64-length string key, a u32 type, then the value using the table above.
- For ARRAY of STRING read each element as its own u64-length string; for ARRAY of BOOL read `count` raw bytes; for ARRAY of numeric types read `count * size[type]`.
- Never print an entire array value during debugging. Print key names, lengths, histograms, and only the indices you need.
- Tensor infos follow the KVs: u32 `n_dims`, `n_dims * u64` dims, u32 type, u64 offset, then the name string.

## Engine-side metadata probe

When a Python KV parser desynchronizes, get the same facts from the engine's `gguf_ctx` with an env-gated loop in model init: histogram `ctx->tensors[i].ggml_type`, print a handful of tensor names and norm values, then return. This bypasses parser bugs entirely and reveals which quant layouts dominate the weight matrix.

- Run the probe BEFORE the loader transfers `ctx->tensors` to the model and frees `ctx`; reading it afterwards is a use-after-free and prints null names.
- A quant-type histogram is decision-grade: it tells you which dequantizers to audit first (dominant types affect every projection) and whether two paths are even worth testing.
- Norm-weight values decide whether the `1 + w` fold is already in the file: values near 1 (or larger, e.g. output-norm weights around 7) mean folded; values near 0 mean the graph must add 1.

## Quant-layout audit

When logits are under-peaked but argmax is partly right, audit dequantizers against canonical `ggml-quants.c` before changing the architecture again.

- Compare block structs and grid/sign tables byte-for-byte first; identical tables narrow the search to scale codes and fp16 decoding.
- Canonical fp16 subnormal decode uses biased exponent `113 - shift`. Starting from `112` halves every subnormal block scale (`d`), which halves all dequantized weights in that quant type.
- Report a dequant bug only if the model actually contains tensors of that type; a real bug in an unused quant path does not explain the observed logits. Still fix it, but keep it separate from the active hypothesis.
- If the dominant dequantizers already match canonical code, and embedding rows are finite with normal L2, the remaining divergence is in the graph logic, not the quant tables.
