#!/usr/bin/env python3
"""flop_count.py - MACs per token read from the GGUF's own tensor shapes, plus the prefill-hours table.

WHY: prefill slowness is usually diagnosed as "the loops are not batched". The load-bearing question is whether the
work per token is already at the machine's FLOP ceiling - if it is, no batching, prefetch or cache change helps and
only fewer FLOPs per token does. Deriving it by hand is error-prone, and a substring probe for `ffn_gate_up_exps`
hits `ffn_gate_up_exps.scale` (a 128-element vector) before the real `[2304,2304,128]` expert tensor, which
under-counts the MoE by 25x. So read EXACT names and real dims from the file; never hardcode shapes.

How a per-token count is derived, per representative block:
  * 2-D `.weight` with both dims > 1  -> a dense projection: rows*cols MAC per token
  * 3-D `.weight` (…, n_experts)      -> an expert tensor: n_expert_used * rows*cols (fused gate+up and down both count)
  * 1-D, `.scale`, `.bias`            -> skipped (per-channel/per-expert vectors, no MAC per token)
  * names containing `loop_`           -> rank-64 slices; tiny, but they are counted, which only makes the total safer

Usage: python flop_count.py /path/to/model.gguf [per_position_seconds]
       The optional second argument converts the count into sustained GFLOPS so it can be compared with the machine's
       measured ceiling - if they agree, prefill is at peak and only fewer FLOPs per token will move it.
"""
import struct
import sys

EXPERT_KEYS = ('expert_used_count', 'expert_count')
LAYER_KEYS = ('block_count',)


def walk(path):
    """Return (meta dict, {tensor_name: dims}). Handles the GGUF value types actually used by these files."""
    f = open(path, 'rb')
    T = {0: ('B', 1), 1: ('b', 1), 2: ('H', 2), 3: ('h', 2), 4: ('I', 4), 5: ('i', 4),
         6: ('f', 4), 7: ('?', 1), 10: ('Q', 8), 11: ('q', 8), 12: ('d', 8)}

    def rs():
        n = struct.unpack('<Q', f.read(8))[0]
        return f.read(n).decode('utf-8', 'replace')

    def rv(t):
        if t == 8:
            return rs()
        if t == 9:                      # array: element type, then count, then values
            et = struct.unpack('<I', f.read(4))[0]
            n = struct.unpack('<Q', f.read(8))[0]
            return [rv(et) for _ in range(n)]
        fmt, sz = T[t]
        return struct.unpack('<' + fmt, f.read(sz))[0]

    _magic, _ver, n_tensors, n_kv = struct.unpack('<IIQQ', f.read(24))
    meta = {}
    for _ in range(n_kv):
        k = rs()
        t = struct.unpack('<I', f.read(4))[0]
        meta[k] = rv(t)
    tensors = {}
    for _ in range(n_tensors):
        name = rs()
        nd = struct.unpack('<I', f.read(4))[0]
        dims = [struct.unpack('<Q', f.read(8))[0] for _ in range(nd)]
        struct.unpack('<I', f.read(4))[0]     # ggml type
        struct.unpack('<Q', f.read(8))[0]     # data offset
        tensors[name] = dims
    f.close()
    return meta, tensors


def meta_num(meta, suffix, default):
    for k, v in meta.items():
        if k.endswith(suffix) and isinstance(v, int):
            return v
    return default


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        print('example: python flop_count.py model.gguf 0.195')
        return 1
    path = sys.argv[1]
    per_pos = float(sys.argv[2]) if len(sys.argv) > 2 else None

    meta, tensors = walk(path)
    n_layer = meta_num(meta, 'block_count', 0)
    n_used = meta_num(meta, 'expert_used_count', 0)
    if n_layer <= 0 or n_used <= 0:
        print('could not read block_count / expert_used_count from the metadata; refusing to guess')
        return 1

    # One representative block: the last one, so any coda-only tensors are included.
    prefix = f'blk.{n_layer - 1}.'
    rows = []
    total_mac = 0
    for name, dims in sorted(tensors.items()):
        if not name.startswith(prefix):
            continue
        base = name[len(prefix):]
        if base.endswith('.scale') or base.endswith('.bias') or not base.endswith('.weight'):
            continue
        if len(dims) == 3:                       # expert tensor: last dim is the expert axis
            per_token = dims[0] * dims[1] * n_used
            kind = f'expert x{n_used}'
        elif len(dims) == 2 and dims[0] > 1 and dims[1] > 1:
            per_token = dims[0] * dims[1]
            kind = 'dense'
        else:
            continue                             # norms and other vectors	
        rows.append((base, dims, per_token, kind))
        total_mac += per_token

    print(f'{path}')
    print(f'layers={n_layer} experts_used={n_used}')
    for base, dims, per_token, kind in rows:
        print(f'  {base:34s} {str(dims):22s} {kind:11s} {per_token / 1e6:8.2f} M MAC')
    print(f'  {"per layer":34s} {"":22s} {"":11s} {total_mac / 1e6:8.2f} M MAC')

    mac = total_mac * n_layer
    flop = 2.0 * mac
    print(f'\nper token: {mac / 1e9:.2f} GMAC = {flop / 1e9:.2f} GFLOP over {n_layer} layers')

    if per_pos and per_pos > 0:
        print(f'at the given {per_pos:.3f} s per prefilled position -> {flop / per_pos / 1e9:.1f} GFLOPS sustained')
        print('  compare with the measured machine FLOP ceiling: agreement means prefill is at peak, and only\n'
              '  fewer FLOPs per token will move it')

    print()
    for gflops in (40.0, 80.0):
        print(f'prefill hours at a sustained {gflops:.0f} GFLOPS:')
        for n in (8192, 32768, 131072, 524288, 1048576):
            print(f'  {n:>9,} tokens: {flop * n / (gflops * 1e9) / 3600:6.1f} h')
    return 0


if __name__ == '__main__':
    sys.exit(main())
