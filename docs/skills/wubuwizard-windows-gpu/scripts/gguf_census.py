#!/usr/bin/env python3
"""GGUF census: metadata + tensor-name census for any GGUF, before porting an architecture.

    python gguf_census.py <model.gguf> [--suffix] [--layer N]

Prints every metadata key (truncated) and collapses tensor names to `blk.N.` so the repeating
per-layer set is visible on one screen. `--suffix` groups by name suffix with counts; `--layer N`
dumps the full shape/type list for that layer index. No dependencies beyond the stdlib.
"""
import struct, sys, re, collections


def rd_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def rd_val(f, t):
    if t in (0, 1):  return struct.unpack("<B", f.read(1))[0]
    if t in (2, 3):  return struct.unpack("<H", f.read(2))[0]
    if t in (4, 5):  return struct.unpack("<I", f.read(4))[0]
    if t == 6:       return struct.unpack("<f", f.read(4))[0]
    if t == 7:       return struct.unpack("<B", f.read(1))[0]
    if t == 8:       return rd_str(f)
    if t in (10, 11): return struct.unpack("<Q", f.read(8))[0]
    if t == 12:      return struct.unpack("<d", f.read(8))[0]
    if t == 9:
        at, an = struct.unpack("<IQ", f.read(12))
        return [rd_val(f, at) for _ in range(an)]
    raise ValueError("bad kv type %d" % t)


def main(argv):
    path = argv[1]
    show_layer = None
    if "--layer" in argv:
        show_layer = int(argv[argv.index("--layer") + 1])
    f = open(path, "rb")
    magic = f.read(4)
    if magic != b"GGUF":
        sys.exit("not a GGUF: %r" % magic)
    ver = struct.unpack("<I", f.read(4))[0]
    n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
    print("GGUF v%d  tensors=%d  kv=%d" % (ver, n_tensors, n_kv))

    meta = {}
    for _ in range(n_kv):
        k = rd_str(f)
        t = struct.unpack("<I", f.read(4))[0]
        meta[k] = rd_val(f, t)
    for k in sorted(meta):
        print("  %s = %s" % (k, str(meta[k])[:120]))

    tensors = []
    for _ in range(n_tensors):
        name = rd_str(f)
        nd = struct.unpack("<I", f.read(4))[0]
        dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
        tt = struct.unpack("<I", f.read(4))[0]
        struct.unpack("<Q", f.read(8))[0]  # offset
        tensors.append((name, dims, tt))

    print("\n-- tensor census (blk.N collapsed) --")
    c = collections.Counter(re.sub(r"blk\.\d+\.", "blk.N.", n) for n, _, _ in tensors)
    for k, v in sorted(c.items()):
        print("  %4d  %s" % (v, k))

    layers = [int(m.group(1)) for n, _, _ in tensors
              for m in [re.match(r"blk\.(\d+)\.", n)] if m]
    if layers:
        print("\nphysical layers: %d (blk.0..blk.%d)" % (max(layers) + 1, max(layers)))

    if show_layer is not None:
        pat = re.compile(r"^blk\.%d\." % show_layer)
        print("\n-- layer %d tensors --" % show_layer)
        for n, dims, tt in tensors:
            if pat.match(n):
                print("  %-38s dims=%s type=%d" % (n, dims, tt))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv)
