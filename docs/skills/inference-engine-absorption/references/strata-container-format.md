# Strata `.strata` container — layout, integrity check, codecs, and what is worth copying

Source: `github.com/Niko1221/Strata` (MIT). Read the parser before parsing anything yourself:
`engine/src/artifact/strata_reader.cpp` (`open()` and the section-3 block) and
`engine/include/strata/artifact/strata_reader.hpp` (packed structs). Guessing offsets from a hex dump produced
plausible-but-wrong statistics that were then committed, twice in one session.

## Header

Magic `STRATA\0\1` at offset 0, then — per `open()` — flags `u32` at 8, profile `u16` at 12, `num_sections`
`u16` at 14, the section table at **0x10**, engram shard hash at 0x190. Six sections, each 64 B packed:

    struct StrataSectionEntry {   // sizeof == 64
        uint64_t file_offset;     // must be 4096-aligned when byte_length > 0
        uint64_t byte_length;     // 0 = section unused, and that is legal
        uint8_t  sha256[32];      // per-section integrity
        uint32_t section_id;
        uint32_t flags;           // section[3].flags & 1 => load-order table present
        uint64_t reserved;
    };

A 6×64 = 384-byte table does not fit a 256-byte header read; read at least 512 bytes or the table appears invalid.

## Section roles (as decoded on an Inkling-2-Mini pack)

    sec 0  manifest JSON (small, at the END of the file) — ZSTD-compressed, see below
    sec 1  weights part A: trunk tensors, then the DSpark drafter at the tail
    sec 2  empty in this pack
    sec 3  EXPERT DIRECTORY
    sec 4  expert bodies (the bulk)
    sec 5  small trailer

## Section 0 is ZSTD, and it is the tensor index

Section 0 is **not** plain JSON and does not start with `{`. `strata_reader.cpp` (~lines 71-107) decompresses it:

    pip install zstandard
    raw = f.read(s0_len)
    json.loads(zstandard.ZstdDecompressor().decompress(raw, max_output_size=1 << 26))

On a 10.5 GB SQ-10 pack that turns 10,780 stored bytes into ~92,499 bytes of manifest: `format strata-v1.1`,
`arch inkling2_loop`, `allocation global_hessian_knapsack_v2`, `num_physical_layers 24`,
`num_experts_per_layer 128`, `trunk_tensors 646`, `dspark_tensors 54`, plus per-tensor `name` / `format` /
`shape` / `bytes` / `offset`. Parse the manifest instead of walking bytes; it names every tensor you want.

`code_counts` in the manifest sums to exactly `layers × experts` (658 + 1814 + 585 + 15 = 3,072), which is how
the mixed-precision scheme is actually per-expert (a knapsack over bit widths), not shared per tensor group.

## Tensor offsets are relative to section 1's start, not to the file

`tensor['offset']` is an offset into section 1, so the file position is `section1.file_offset + offset` (4,096 on
this pack). Verify with tensors whose values you can predict — a layernorm weight near 1.0, and a tensor whose
computed position lands just inside section 1's end while the other candidate bases produce float garbage.

## Codecs: Q8_ROW and the S_K superblock family

Both are stated in the reference source; do not reverse-engineer them from bytes.

**Q8_ROW** (`ink_cpu_backend.cpp:50`, `ink_hip_codecs.hip.h:2836`) is a **separate scale plane**, not an
interleaved per-row header:

    [rows] float32 scales, then [rows][cols] int8 weights
    size = rows*4 + rows*cols        # [2304,256] -> 599,040 bytes, exact

**S_K** (`engine/src/quant/sk_codecs.cpp:520-570`) is a 256-weight superblock; `dequant_sk_row()` handles
S1_25 / S2_K / S3_K / S4_K / S5_K / S6_K / S8_K:

    2 B   fp16 D           superblock scale
    4 B   u[0..3]          per-subgroup multipliers, applied as u/255
    rest  packed q         bits per weight, 4 subgroups of 64 weights
    value = (q - half) * D * (u[g] / 255),  half = (2^bits - 1) / 2   -> 15.5 for 5-bit
    bytes per 256 weights: S2 70, S3 102, S4 134, S5 166, S6 198, S8 262

Sanity check a decode against the tensor's own size equation first, then against a fan-in invariant: for an
`[out, in]` matrix the weight stdev should sit near `1/sqrt(in)` if the checkpoint respects init scale. Q8_ROW
tensors landed within 0.2% of that on two different shapes, which is what confirmed the extractor. S5_K tensors
scattered 1.5-2.0x, so **a constant dequant factor could be ruled out** (a constant error would give a constant
ratio) — do not tune one.

## xpert directory: NOT interleaved

`reader.cpp` copies **all** `n * 32` bytes of `StrataExpertEntry` first, then `n * 2` bytes of `uint16_t
vram_load_order`. For 3,072 experts that is 98,304 + 6,144 = 104,448, which must equal `byte_length`.

    struct StrataExpertEntry {    // sizeof == 32
        uint16_t expert_id;
        uint8_t  gu_code_id;      // codebook for the gate/up matrix
        uint8_t  dn_code_id;      // codebook for the down matrix
        uint16_t cluster_id;
        uint16_t flags;
        uint64_t body_offset;
        uint32_t body_bytes;
        uint32_t dn_offset;
        uint32_t aux_offsets[2];
    };

Parsing the section as 34-byte interleaved records reads entries at the wrong stride and yields believable nonsense
("220 distinct codebooks, ~1,100 specialised experts") when the truth was three codebooks and one cluster id. Verify a
parse by checking the implied counts against the model's own topology: 3,072 = 24 MoE layers × 128 experts.

## `vram_load_order` is a real artifact worth understanding

It is a full permutation of `0..n_experts-1` (index = layer × 128 + expert), i.e. residency decided offline at pack
time rather than at load time. Before importing one, test whether it predicts YOUR measured routing: ours showed
0/25 overlap with the 50 hottest experts' head (median priority rank 901 of 3072), so the table is pack- and
prompt-specific and was correctly not adopted. An offline ordering is the transferable idea; a given table is not.

## Integrity check (do this on every downloaded pack)

Stream each section and compare SHA-256 against its header entry, then decode section 3 and assert the expert count
against the architecture. A downloaded file being the right size is not evidence it is intact:

    for each section with byte_length > 0 (
        seek(file_offset)); stream in 16 MB blocks; sha256 == entry.sha256
    )
    n = section3.byte_length // 34        # then assert n == layers_with_experts * n_experts

Also confirm the pack's directory agrees with the local GGUF's metadata (block count, expert count, experts used).
Two independent formats agreeing on topology is the strongest available confirmation that the loader's own parse is
right.

## Quality-per-byte note

Their 10.47 GB pack for a 26.4B model (~3.17 bits/parameter) matches the original's next token ~92% of the time; their
19.35 GB pack matches 100%. Anything that changes the emitted token is **incompatible with a bit-identical parity
gate** — a compressed pack can be studied for technique, never used as the reference.

## The extractor that already exists

`tools/strata_extract.py` in wubuwizard reads any tensor out of a pack to raw f32 and handles F32 / BF16 / F16 /
Q8_ROW / every S_K variant, using the layouts above. `--list` prints name/format/shape/bytes for all 700 tensors;
`--dump NAME OUT.f32` writes one; `--dump-dspark DIR` writes the 54 drafter tensors (~1.2 GB). Use it instead of
writing another one-off decoder, and check its output sizes against the manifest's own element counts.
