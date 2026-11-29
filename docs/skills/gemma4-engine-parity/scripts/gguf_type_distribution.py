#!/usr/bin/env python3
"""Per-type byte/share distribution of a GGUF, using the CHECKOUT'S OWN ggml enum.

Why this exists: ggml type numbers are not stable across llama.cpp versions. An older checkout has
IQ3_XXS=18, IQ1_S=19, IQ4_NL=20, IQ3_S=21, IQ2_S=22, IQ4_XS=23; newer ones renumber several of those. Reading
sizes off the wrong table quietly mislabels which format dominates a model and leaves GBs unaccounted, which then
sends an optimisation pass at the wrong kernel.

Two sources of truth, both local:
  enum        $UP/ggml/include/ggml.h            (GGML_TYPE_* = N)
  block bytes $UP/ggml/src/ggml-common.h         (static_assert(sizeof(block_X) == ...) )
The table below is for the enum printed by `sed -n '/GGML_TYPE_Q3_K/,/GGML_TYPE_F8_E4M3/p' $UP/ggml/include/ggml.h`.
If that header disagrees with this table, the header wins - fix the table.

Usage:
  python gguf_type_distribution.py <model.gguf> [--enum-file <ggml.h>]

Block layout cheatsheet (QK_K=256, QK8_0=QK4_NL=32):
  iq1_s 2+32+16=50   iq2_xxs 2+64=66   iq2_xs 2+64+8=74   iq2_s 2+64+16=82
  iq3_xxs 2+96=98    iq3_s 2+104+4=110 iq4_xs 2+2+4+128=136  iq4_nl 2+16=18
  q4_K 4+12+128=144  q5_K 176          q6_K 2+16+192=210    q8_0 2+32=34
"""
import collections
import re
import struct
import sys

# (block_elems, block_bytes, name); block_elems 1 means element-wise
TYPES = {
    0: (1, 4, "F32"), 1: (1, 2, "F16"), 2: (32, 18, "Q4_0"), 3: (32, 20, "Q4_1"),
    8: (32, 34, "Q8_0"), 9: (32, 36, "Q8_1"), 10: (256, 84, "Q2_K"), 11: (256, 110, "Q3_K"),
    12: (256, 144, "Q4_K"), 13: (256, 176, "Q5_K"), 14: (256, 210, "Q6_K"), 15: (256, 292, "Q8_K"),
    16: (256, 66, "IQ2_XXS"), 17: (256, 74, "IQ2_XS"), 18: (256, 98, "IQ3_XXS"),
    19: (256, 50, "IQ1_S"), 20: (32, 18, "IQ4_NL"), 21: (256, 110, "IQ3_S"), 22: (256, 82, "IQ2_S"),
    23: (256, 136, "IQ4_XS"), 24: (1, 1, "I8"), 25: (1, 2, "I16"), 26: (1, 4, "I32"), 27: (1, 8, "I64"),
    28: (1, 8, "F64"), 29: (256, 56, "IQ1_M"), 30: (1, 2, "BF16"), 34: (256, 54, "TQ1_0"),
    35: (256, 66, "TQ2_0"), 39: (32, 17, "MXFP4"), 41: (128, 18, "Q1_0"), 42: (128, 34, "Q2_0"),
}
SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def check_enum(enum_file):
    """Cross-check the table against a ggml.h enum when one is available."""
    try:
        text = open(enum_file, encoding="utf-8", errors="replace").read()
    except OSError as e:
        print(f"(enum file not read: {e})")
        return
    seen = {m.group(1): int(m.group(2)) for m in re.finditer(r"GGML_TYPE_([A-Z0-9_]+)\s*=\s*(\d+)", text)}
    by_val = {v: k for k, v in seen.items()}
    bad = [(v, TYPES[v][2], by_val.get(v)) for v in TYPES if v in by_val and by_val[v].replace("_", "").lower()
           != TYPES[v][2].replace("_", "").lower()]
    if bad:
        print("WARNING: table disagrees with " + enum_file)
        for v, mine, theirs in bad:
            print(f"  type {v}: table says {mine}, header says {theirs}")
    else:
        print(f"enum table matches {enum_file}")


class Reader:
    def __init__(self, fh):
        self.fh = fh

    def take(self, n):
        b = self.fh.read(n)
        if len(b) != n:
            raise EOFError("short read")
        return b

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def string(self):
        return self.take(self.u64()).decode("utf-8", "replace")

    def value(self, t):
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.u32(), self.u64()
            for _ in range(n):
                self.value(et)
            return None
        fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
               10: "<Q", 11: "<q", 12: "<d"}[t]
        return struct.unpack(fmt, self.take(SCALAR[t]))[0]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    enum_file = None
    for i, a in enumerate(sys.argv):
        if a == "--enum-file":
            enum_file = sys.argv[i + 1]
    if not args:
        sys.exit(__doc__)
    path = args[0]
    if enum_file:
        check_enum(enum_file)
    raw = collections.Counter()
    count = collections.Counter()
    with open(path, "rb") as fh:
        r = Reader(fh)
        if r.take(4) != b"GGUF":
            sys.exit("not a GGUF")
        r.u32()
        n_tensors, n_kv = r.u64(), r.u64()
        for _ in range(n_kv):
            r.string()
            r.value(r.u32())
        for _ in range(n_tensors):
            r.string()
            nd = r.u32()
            dims = [r.u64() for _ in range(nd)]
            ty = r.u32()
            r.u64()  # offset
            ne = 1
            for d in dims:
                ne *= d
            bs, ts, _ = TYPES.get(ty, (0, 0, "?"))
            raw[ty] += (ne // bs) * ts if bs else 0
            count[ty] += 1
    total = sum(raw.values())
    print(f"{'type':>4} {'name':<14} {'tensors':>7} {'MB':>10} {'share':>7}")
    for ty, b in raw.most_common():
        print(f"{ty:>4} {TYPES.get(ty, (0, 0, '?'))[2]:<14} {count[ty]:>7} {b / 1048576:>10.1f} {100 * b / total:>6.1f}%")
    print(f"sized total {total / 2**30:.2f} GB; unsized types are counted as 0, so a large gap against the file")
    print("size means a type is missing from the table - read its block struct before trusting the shares.")


if __name__ == "__main__":
    main()
