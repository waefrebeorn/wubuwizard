# Storing all weights packed, streamed through a WuBuHIVE ring

Goal: hold a bounded working set instead of the whole weight tier resident, by packing every f16 weight
into u32 hi/lo words and streaming them in FIFO order through the WuBuOS `wb_hive` substrate. Verified on
the 3.22 GB single-f16 dense set (646 non-expert tensors) of the Inkling-2-Mini IQ2_XXS engine.

## The WuBuHIVE substrate (WuBuHIVE repo, `include/wb_hive.h`, `src/wb_hive.c`)

`wb_hive` is explicitly built to **replace FIFO rings and malloc/free chains**: linked fixed-size element
blocks, each a contiguous `cap * elem_size` array with a `uint8_t` skipfield and a LIFO freelist. A live
element's address is **stable from `emit()` until `drop()`** - that contract is what lets you keep a ring
of plain pointers over hive slots and never copy an element.

API: `wb_hive_init(&h, elem_size, block_cap)` -> `wb_hive_emit(&h)` (void* or NULL) -> `wb_hive_drop(&h,
p)` / `wb_hive_drop_at(&h, blk, slot)`; `wb_hive_validate(&h)` returns 0 when every invariant holds
(use it as a hard gate).

**`elem_size` is FIXED per hive.** Variable-size tensors cannot each be one element - cut the packed
stream into fixed CHUNKs (e.g. `elem_size = 1 MB`) and emit/drop slabs. A 926 MB head and a 4 KB norm
become the same stream of 1 MB slabs.

## Packing two f16 into one u32 (storage/stream case, distinct from split precision)

Two INDEPENDENT f16 words into one u32 is a pure layout transform, bit-exact either way; it fills the
32-bit bus so a bulk load reads whole words. Little-endian x86: **first word = LOW half**,
`u32 = w[2j+1] << 16 | w[2j]` (odd-length tensors: pad the missing hi word with 0). Unpack with the
inverse. Do NOT confuse this with the *split precision* of ONE value (`x = hi + lo/2^11`), whose hi/lo
must stay in separate f16 buffers - packing that pair is the trap. See the SKILL.md endian rule.

## Recipe (tools/f16_hive_stream.c)

1. `wb_hive_init(&hive, CHUNK, 8)`. Keep `void **ring = calloc(ringSlots, sizeof(void*))`, `head`,
   `tail`, `live`.
2. For each tensor file (`idxNNNN_<name>.f16`, 16-byte dim header then u16 words): pack the whole tensor
   to a u32 array, then walk it in `CHUNK/4`-word pieces. Per piece: `slot = wb_hive_emit(&hive)`,
   `memcpy(slot, packed+off, n*4)`, **assert bit-exact round-trip on that slab** (unpack each u32 to
   lo/hi and compare the source u16s), then push the slot pointer onto the ring.
3. `PUSH`: `ring[head]=p; head=(head+1)%ringSlots;` and only when full drop the OLDEST
   (`wb_hive_drop(&hive, ring[tail]); tail=(tail+1)%ringSlots`) - that is the FIFO, over stable slots.
4. At the end `wb_hive_validate(&hive)` must return 0.

This is the substrate for a streaming resident lane: instead of holding the 3.22 GB tier in VRAM, bed each
slab to the device as the decode walks tensor order and evict the oldest - a bounded ring, not a permanent
residency.

## Measured (this host)

- `hi-lo trick`: `0x3F80` bf16 -> bit-reinterpret `1.000000`; numeric cast `1065353216` (the 1.065e9 bug).
- `packed ALL`: 646 tensors, 1,609,204,224 f16 words -> 804,602,112 u32 hi/lo = 3.22 GB -> 3,564 slabs of
  1 MB.
- `bit-exact round-trip: PASS, 0 mismatches`.
- `hive ring`: 16 slots live (16 MB working set), `wb_hive_validate=0`, 1232 slabs/s, ~1.11 GB/s
  pack+verify (pure memcpy-class; the value is the bound, not the rate).

## Pitfalls

- **Build `-static`.** A fresh dynamic gcc exe here dies at load with no output (bash reports 127 - the
  CodeIntegrity/unsigned-exe class). `gcc -O2 -std=c11 -static -I <hive>/include -o tool tool.c
  <hive>/src/wb_hive.c -lm`, and check `${PIPESTATUS[0]}` not the grep's exit when a build is piped.
- **No `dirent.h` under MSVC; and MSYS path conversion is off.** Enumerate with the Win32
  `FindFirstFileA`/`FindNextFileA` loop and build a native `dir\\*.f16` pattern; pass `C:/...` paths. (A
  mingw-built tool can use dirent, but FindFirstFile keeps it uniform with the nvcc side.)
- **Skip the `_ref.f32` siblings** when scanning the f16 dir (the 1:1 audit writes them next to each
  `.f16`) - filter names containing `_ref.f32`, and skip `.`/`..`.
- **Verify on the slab you actually wrote**, not on the packed source array - that is what catches a
  wrong endianness assumption (lo/hi swap) at the write site.
- **`elem_size` fixed:** pick the chunk so a whole slab is `elem_size` bytes; an emit that assumes the
  slab is exactly the tensor size silently truncates or overruns.
