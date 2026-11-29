#!/usr/bin/env python3
"""Tier budget for a CPU+GPU split: sum GGUF tensor bytes by category.

Use before designing any offload split. The question it answers is not "how much fits" but "which tier is small
enough to be resident permanently", which is what makes a tandem split cheap.

    python tandem_budget.py <model.gguf> [vram_mib]

Block sizes are per ggml's static_asserts (QK_K=256): iq1_s 50, iq2_xxs 66, iq2_xs 74, iq2_s 82, iq3_xxs 98,
iq3_s 110, iq4_xs 136, q4_K 144, q5_K 176, q6_K 210; QK8_0/QK4_NL=32: q8_0 34, iq4_nl 18. GGUF type NUMBERS are
per-checkout - confirm against the checkout's own ggml.h before trusting a table copied from elsewhere.
"""
import struct
import sys

BLK = {0: (1, 1), 1: (1, 1), 2: (34, 32), 3: (18, 32), 6: (210, 256), 7: (144, 256), 8: (34, 32),
       9: (176, 256), 10: (82, 256), 11: (110, 256), 12: (34, 32), 13: (50, 256), 14: (34, 32),
       16: (66, 256), 17: (74, 256), 18: (98, 256), 19: (50, 256), 20: (18, 32), 21: (110, 256),
       22: (82, 256), 23: (136, 256), 29: (56, 256), 30: (34, 32), 39: (18, 32), 40: (20, 32),
       41: (18, 32), 42: (34, 32)}
SCALAR = {0: ('B', 1), 1: ('b', 1), 2: ('H', 2), 3: ('h', 2), 4: ('I', 4), 5: ('i', 4),
          6: ('f', 4), 7: ('?', 1), 10: ('Q', 8), 11: ('q', 8), 12: ('d', 8)}


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else 'model.gguf'
    vram = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    f = open(path, 'rb')
    _magic, _ver, nt, nkv = struct.unpack('<IIQQ', f.read(24))

    def rs():
        n = struct.unpack('<Q', f.read(8))[0]
        return f.read(n).decode('utf-8', 'replace')

    def rv(t):
        if t == 8:
            return rs()
        if t == 9:
            et = struct.unpack('<I', f.read(4))[0]
            n = struct.unpack('<Q', f.read(8))[0]
            return [rv(et) for _ in range(n)]
        fmt, sz = SCALAR[t]
        return struct.unpack('<' + fmt, f.read(sz))[0]

    for _ in range(nkv):
        rs()
        rv(struct.unpack('<I', f.read(4))[0])

    tiers = {'experts': 0, 'attention': 0, 'router+shared': 0, 'head+embed': 0, 'small': 0}
    for _ in range(nt):
        nm = rs()
        nd = struct.unpack('<I', f.read(4))[0]
        dims = [struct.unpack('<Q', f.read(8))[0] for _ in range(nd)]
        ty = struct.unpack('<I', f.read(4))[0]
        struct.unpack('<Q', f.read(8))[0]
        elems = 1
        for x in dims:
            elems *= x
        bb, be = BLK.get(ty, (1, 1))
        nbytes = (elems // be) * bb
        # exact-name matching: a substring probe hits '..._exps.scale' (a vector) before the expert tensor
        if 'exps' in nm:
            tiers['experts'] += nbytes
        elif nm.startswith('blk.') and 'attn_' in nm and 'res_query' not in nm:
            tiers['attention'] += nbytes
        elif nm.startswith('blk.') and ('gate_inp' in nm or 'shexp' in nm or 'scale' in nm):
            tiers['router+shared'] += nbytes
        elif nm.startswith('token_embd') or nm.startswith('output'):
            tiers['head+embed'] += nbytes
        else:
            tiers['small'] += nbytes

    total = sum(tiers.values())
    print(f'{path}  total {total / 1048576:.0f} MiB')
    for k, v in sorted(tiers.items(), key=lambda kv: -kv[1]):
        print(f'  {k:14s} {v / 1048576:8.0f} MiB  {100.0 * v / total:5.1f}%')
    dense = total - tiers['experts']
    print(f'\nnon-expert (residency candidate) = {dense / 1048576:.0f} MiB')
    if vram:
        print(f'VRAM {vram:.0f} MiB -> {(vram - dense / 1048576):.0f} MiB left for an expert cache + KV')
        print(f'   = {100.0 * (vram - dense / 1048576) / (tiers["experts"] / 1048576):.0f}% of the expert population')


if __name__ == '__main__':
    main()
