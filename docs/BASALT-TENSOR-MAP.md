# .basalt tensor map (Qwen4-35B-A3B-NVFP4) — for the wubuwizard runner

How every weight in the real 34.4GB artifact is addressed. The runner loads tensors by
index; nothing here is hardcoded to a model — these are the *layouts* the v2 format
defines, and the tool reads them per file.

## Sections (20, 2 MiB aligned, one 34.4GB file)
`BASALTMF` v2: 64 KiB header + up to 511 SectionEntry(name, offset, size, SHA-256).

| section | bytes | holds | indexed by |
|---|---|---|---|
| `dense` | 130,175,488 | 739 F16/F32 per-layer tensors (norms, ssm conv/alpha/beta, gates, hyper-conn, indexer.q_proj, ple_key/value, ffn_gate_inp, small attn_qkv) | `dense.index` v3: `name gu_type d_type offset blob_bytes …` (cols 3=offset, 4=blob) |
| `experts` | 18,119,557,120 | 40 layers × 256 NVFP4 experts, blob = `[gate|up|down]`, each ends in FP32 `{s_gate,s_up,s_down,0}` | `experts.layout` v6: `layer gu_type d_type offset blob_bytes` (col 3=offset, 4=per-expert blob; expert E at layer_offset + E*blob). 256×blob×40 == section size (verified: last expert ends at 18,119,557,120). |
| `gguf` | 12,060,602,368 | 2 embedding tensors: `token_embd.weight` (Q8_0, off 0, 540,344,320) + `per_layer_token_embd.weight` (IQ4_NL, off 540,344,320, 11,520,258,048); offsets sum to the section size | `meta.tensors` (name → type/shape/bytes/offset) |
| `head_i8` | 509,552,640 | lm_head int8 + per-row fp32 scales | offset 0, size from meta |
| `dense_i8` | 1,420,887,040 | int8 copy of the checkpoint projections (only_copy) + fp32 row scales | per-tensor offset/scales_offset/in/out in meta.dense_i8.tensors |
| `hc_fp8` | 353,740,800 | hyper-connection matrices E4M3 + BF16 row scales | per-tensor rows/cols/codes/scales in meta.hc_fp8.tensors |
| `dflash2` | 549,472,768 | DFlash/MTP drafter (5 target layers) | meta.dflash2.tensors (name→offset/bytes/type) |
| `mtp/*`, `vision/*` | — | MTP drafter, vision projector/text vocab | meta.mtp / meta.vision |

`meta.gguf_kv` = architecture: qwen4exp, 40 blocks, embed 2048, 16/2 GQA heads,
partial RoPE [11,11,10,0] freq 1e7, rms_eps 1e-6, ctx 1M; MoE 256 experts/layer,
top-8, ff 512 (+ shared 512); recurrent every 4th layer (compress 4); indexer
(4 heads, klen 128, top_k 2048); hyper_connection 4×rank 256; PLE ngram heads;
SSM state 128 / inner 4096 / groups 16 / dt rank 32 / conv 4; sampling temp 1,
top_k 20, top_p 0.95.

## Tool
`tools/basalt_tensor_load.c` (reader `basalt_reader.c`): `--dense NAME`, `--expert L E`,
`--gguf NAME` (via meta.tensors), `--head_i8`. Loads/verifies the real tensor's size,
offset and header from the mapped section; expert blobs expose their trailing scales.