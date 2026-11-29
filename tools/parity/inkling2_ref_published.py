"""Run project-maya's float64 Inkling 2 reference over the PUBLISHED (unsloth) file.

WHY THIS FILE EXISTS
The reference hardcodes the canonical metadata namespace "inkling2." (ref/inkling2.py:89). The published
unsloth Inkling-2-Mini GGUF carries ONLY the "inkling2_loop." namespace, with the loop trio spelled
loop.count / loop.start / loop.end. Without the alias below the reference reads num_loops as 1, sees no
loop at all, and silently predicts for a 24-layer unlooped model -- the same class of failure the engine
itself had, and the reason "it runs" is not "it is right".

WHAT THIS CHANGES, EXACTLY
Nothing arithmetic. It copies metadata values that are already in the file under the published names to
the canonical names the reference reads, and asserts the resulting loop configuration is the one the spec
states (num_loops 3, core [6, 18), 48 visits). If the aliased values do not describe that model, this
script exits instead of producing a number that looks like parity.

The reference's own tensors, ops and float64 arithmetic are untouched: this is the oracle, and an oracle
that has been edited to agree is not an oracle.
"""
import pathlib
import sys

REF = pathlib.Path("/home/wubu/opt/project-maya/ref")
sys.path.insert(0, str(REF))

import inkling2 as R  # noqa: E402

PUB = "inkling2_loop."
CANON = "inkling2."
RENAMES = {
    "loop.count": "num_loops",
    "loop.start": "loop.core_start",
    "loop.end": "loop.core_end",
}


def alias(md):
    added = {}
    for k, v in list(md.items()):
        if k.startswith(PUB):
            short = k[len(PUB):]
            canon = CANON + (RENAMES.get(short) or short)
            if canon not in md:
                md[canon] = v
                added[canon] = v
    return added


_orig_init = R.Gguf.__init__


def _patched(self, path, *a, **k):
    _orig_init(self, path, *a, **k)
    md = self.g.g.metadata if hasattr(self.g, "g") else self.g.metadata
    added = alias(md)
    n_pass = md.get("inkling2.num_loops")
    core = (md.get("inkling2.loop.core_start"), md.get("inkling2.loop.core_end"))
    n_vis = md.get("inkling2.block_count")
    print(f"[alias] {len(added)} keys mapped to the canonical namespace", file=sys.stderr)
    print(f"[alias] num_loops={n_pass} core={core} block_count={n_vis}", file=sys.stderr)

    # THE SAME CONVENTION TRAP THE ENGINE HAD, now in the oracle. ref/inkling2.py:127 computes
    # n_layers = n_visits - (n_pass - 1) * n_core, i.e. it reads block_count as the LOGICAL count (48).
    # The published file stores 24 -- the stored count -- so n_layers comes out 0 and `c.sliding[L]`
    # is an IndexError. Two conventions exist for the same number; derive the logical count from the
    # stored one instead of assuming which the file used. This moves no arithmetic: it decides how many
    # layers there are, and the assertion below pins that decision to the model the spec describes.
    if n_vis is not None and core[0] is not None and core[1] is not None and n_pass:
        n_core = core[1] - core[0]
        derived = n_vis - (n_pass - 1) * n_core
        if derived <= 0:
            stored = n_vis
            logical = stored + (n_pass - 1) * n_core
            md["inkling2.block_count"] = logical
            n_vis = logical
            print(f"[alias] block_count {stored} is the STORED count; logical = {logical} "
                  f"({n_pass} passes over a {stored}-layer stack, {n_core} of them core)",
                  file=sys.stderr)

    # THE PATTERN IS ALSO PER STORED LAYER. ref/inkling2.py:131-133 asserts the sliding-window pattern has
    # one entry per VISIT (48) and then indexes it by visit. The published file stores it per stored layer
    # (24), so expand it into visit order: the layers before the core, the core repeated n_pass times, the
    # layers after it. Entries are copied, never invented -- a core layer's pattern is the same in every
    # pass (ref/inkling2.py:130 says exactly that).
    pat_key = "inkling2.attention.sliding_window_pattern"
    pat = md.get(pat_key)
    if (isinstance(pat, (list, tuple)) and pat and len(pat) != n_vis
            and core[0] is not None and core[1] is not None):
        c0, c1 = int(core[0]), int(core[1])
        if len(pat) == n_vis - (n_pass - 1) * (c1 - c0):
            expanded = list(pat[:c0]) + list(pat[c0:c1]) * n_pass + list(pat[c1:])
            md[pat_key] = expanded
            print(f"[alias] sliding pattern {len(pat)} stored -> {len(expanded)} visits",
                  file=sys.stderr)

    # A model that does not describe the looped Mini is not the subject of this parity run.
    if n_pass != 3 or core != (6, 18) or n_vis != 48:
        sys.exit(f"[alias] refusing: the aliased metadata does not describe Inkling-2-Mini "
                 f"(num_loops={n_pass}, core={core}, block_count={n_vis})")


R.Gguf.__init__ = _patched

# THE FOUR MESSAGE VECTORS ARE PER BLOCK IN THE PUBLISHED FILE. The canonical layout has two globals with
# two rows per core layer -- loop_res_query (q's, the MoE's) and loop_kv_res_query (k's, v's), read at
# ref/inkling2.py:358-359 as rows 2i and 2i+1. The published file has neither: it carries
# blk.{6..17}.loop_msg_query.weight of shape [d, 4], four vectors per core layer. Assemble the globals from
# those columns in the spec's order (q, moe, k, v) so the oracle sees the layout it was written for.
# This is a re-layout of the same numbers, and the test of it is arithmetic: if the order is right the
# oracle's top-1 agrees with the engine's greedy token.
_tensor = R.Gguf.tensor
CORE0, CORE1 = 6, 18


def _msg_tensor(self, name, _orig=_tensor):
    # The loop gates: canonical blk.L.loop_{attn,k,v,mlp}_{down,gain,forget}.weight; the published file
    # spells the slot names q/k/v/ffn with a "_ctrl" infix. The spec's own control() at ref/inkling2.py:49
    # names the canonical form, and k/v are spelled identically on both sides, so q->attn and ffn->mlp
    # follow by elimination (identical shapes, checked with gguf dims).
    if name.startswith("blk.") and ".loop_" in name and name.endswith(".weight"):
        import re
        import numpy as np  # noqa: F401  (imported here so the module stays importable without numpy)
        m = re.match(r"(blk\.\d+\.loop_)(attn|k|v|mlp)_(down|gain|forget)\.weight$", name)
        if m:
            pub = {"attn": "q", "k": "k", "v": "v", "mlp": "ffn"}[m.group(2)]
            alt = f"{m.group(1)}{pub}_ctrl_{m.group(3)}.weight"
            try:
                return _orig(self, name)
            except KeyError:
                return _orig(self, alt)
    if name in ("loop_res_query.weight", "loop_kv_res_query.weight"):
        import numpy as np
        per = [_orig(self, f"blk.{L}.loop_msg_query.weight") for L in range(CORE0, CORE1)]
        m0 = np.asarray(per[0], dtype=np.float32)
        quad = np.stack([np.asarray(m, dtype=np.float32) for m in per], 0)   # [core, a, b]
        # The reader hands back whichever orientation the file stores; the four vectors are the axis of
        # length 4, and the model dimension is the other one. Do not assume which.
        if quad.shape[1] != 4:
            quad = quad.transpose(0, 2, 1)                                    # [core, 4, d]
        d = quad.shape[2]
        if name == "loop_kv_res_query.weight":
            rows = quad[:, 2:4, :]                                            # k, v
        else:
            rows = quad[:, 0:2, :]                                            # q, moe
        out = rows.reshape(-1, d)                                             # [2*core, d]
        print(f"[alias] {name} assembled from per-block loop_msg_query: {out.shape}", file=sys.stderr)
        return out
    return _orig(self, name)


R.Gguf.tensor = _msg_tensor

if __name__ == "__main__":
    sys.argv[0] = str(REF / "inkling2.py")
    R.main()
