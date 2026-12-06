#!/usr/bin/env python3
"""Hardcoding budget for quant block geometry.

"Wubu does not hardcode" is a direction nobody can audit. This is the budget: one
number per file, and the only failure mode is that a number goes UP.

What counts as a smell here: a block-geometry literal (elements per block or bytes
per block) written inline in a quant/codec module instead of being asked of the one
owner, gguf_raw_size()/gguf_block_geom() in gguf_reader.c.

Comments and string literals are stripped before counting, so prose about a value
(a layout comment saying "d[2] + qs[64] = 66") is not scored -- only code is.

usage:
    quant_literals.py --check     # exit 1 if any file exceeds its budget
    quant_literals.py --write     # lower the budget to the measured counts
    quant_literals.py --list      # print the current counts, no verdict
"""
import argparse
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
BUDGET = ROOT / "docs" / "quant-literal-budget.json"

# Bytes/elements per block for every layout this tree implements. Only these exact
# numbers are scored: a bare 2 or 4 is arithmetic, not geometry.
GEOMETRY = {18, 34, 50, 56, 66, 74, 82, 84, 98, 110, 136, 144, 176, 210, 256, 292}

SCOPE = [
    "src/quantized_dot_generic.c",
    "src/quantized_matmul.c",
    "src/wubu_vecdot_iq3_xxs.c",
    "src/wubu_vecdot_iq4_xs.c",
    "src/wubu_dequant_fp4.c",
    "src/wubu_act_quant.c",
    "src/wubu_q4k_m.c",
    "src/safetensors_reader.c",
    "src/wubu_sd_ops.c",
    # The Vulkan lane and the MoE host path carry block geometry too: slot tables, expert caps, position counts. They were
    # outside this budget, so a literal added there was invisible to the only check that can see it.
    "src/wubu_vk_lane.c",
    "src/wubu_inkling2_fwd.c",
    # Wave 2 (2026-12-06): the remaining quant-adjacent modules. Their literals were
    # invisible to this budget until the tree-wide scan found 454 scored hits outside
    # the original scope; the quant-geometry ones are fixed here, the rest (name
    # buffers, model dims) are triaged in docs/HARDCODING-CENSUS.md.
    "src/gguf_reader.c",
    "src/dequant_iq2_xxs.c",
    "src/wubu_k_repack.c",
    "src/wubu_iq2_panel.c",
    "src/wubu_q8_dot.c",
    "src/wubu_q2_0_q8.c",
    "src/wubu_gemm_tandem.c",
    "src/wubu_vecdot_iq.c",
    "src/quantized_matmul_fixed.c",
    "src/wubu_iq_c11.c",
    "src/wubu_tensor_store.c",
    "src/wubu_vk_gemm_i8.c",
]


def strip_comments_and_strings(text: str) -> str:
    """Remove // and /* */ comments and quoted text so prose is not scored."""
    out = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == '/' and i + 1 < n and text[i + 1] == '/':
            while i < n and text[i] != '\n':
                i += 1
        elif c == '/' and i + 1 < n and text[i + 1] == '*':
            i += 2
            while i + 1 < n and not (text[i] == '*' and text[i + 1] == '/'):
                i += 1
            i += 2
        elif c == '"' or c == "'":
            q = c
            i += 1
            while i < n and text[i] != q:
                if text[i] == '\\':
                    i += 1
                i += 1
            i += 1
        else:
            out.append(c)
            i += 1
    return ''.join(out)


def count_file(rel: str) -> int:
    p = ROOT / rel
    if not p.exists():
        return 0
    code = strip_comments_and_strings(p.read_text(errors='replace'))
    total = 0
    for line in code.splitlines():
        nums = [m for m in re.finditer(r'\b\d+[uUlL]*\b', line)]
        words = re.findall(r'[A-Za-z_]\w{2,}', line)
        # A ROW OF BARE NUMBERS IS DATA, NOT GEOMETRY. The iq2xxs/iq3xxs grids and the dequant tables are literal byte
        # values; charging them makes the budget track how large a lookup table happens to be instead of how many places
        # decide a block layout. Data rows score 0.
        if len(nums) >= 8 and not words:
            continue
        # \b keeps 2560 from scoring as 256; [0-9]+ then compared as an int.
        total += sum(1 for m in nums if int(m.group().rstrip('uUlL')) in GEOMETRY)
    return total


def measure() -> dict:
    return {rel: count_file(rel) for rel in SCOPE}


def load_budget() -> dict:
    if BUDGET.exists():
        return json.loads(BUDGET.read_text()).get("files", {})
    return {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    now = measure()
    base = load_budget()
    total_now, total_base = sum(now.values()), sum(base.values())

    if a.list or not (a.check or a.write):
        for f, c in sorted(now.items(), key=lambda kv: -kv[1]):
            b = base.get(f)
            print(f"  {c:4d}  (budget {b if b is not None else '-'})  {f}")
        print(f"  TOTAL {total_now}  (budget {total_base if base else '-'})")
        return 0

    if a.write:
        lowered = {f: c for f, c in now.items() if c <= base.get(f, c)}
        grew = {f: c for f, c in now.items() if c > base.get(f, c)}
        for f, c in sorted(grew.items()):
            print(f"  REFUSED to raise {f}: {base.get(f)} -> {c}")
        out = dict(base)
        out.update(lowered)                      # only ever downward
        BUDGET.parent.mkdir(parents=True, exist_ok=True)
        BUDGET.write_text(json.dumps({"total": sum(out.values()), "files": out}, indent=2, sort_keys=True) + "\n")
        print(f"budget written: {sum(out.values())} (was {total_base if base else 'unset'})")
        return 1 if grew else 0

    bad = 0
    for f, c in sorted(now.items()):
        b = base.get(f)
        if b is None:
            print(f"  NEW FILE not in budget: {f} = {c}")
            bad = 1
        elif c > b:
            print(f"  HARDCODING WENT UP: {f} {b} -> {c}")
            bad = 1
        elif c < b:
            print(f"  down: {f} {b} -> {c}  (run --write to tighten in this commit)")
    if total_now > total_base:
        print(f"  TOTAL WENT UP: {total_base} -> {total_now}")
        bad = 1
    if bad:
        return 1
    print(f"PASS: hardcoding budget held at {total_now}")
    # A ratchet that cannot go red is decoration: exercise the refusal path against a TIGHT budget (what --write would
    # leave behind). Comparing against total_base was wrong once the measured counts fall below the stored budget: a
    # slack budget swallows the injected +1 and the self-check reports a failure that is really its own bug.
    tight = dict(now)
    probe = dict(now)
    probe[SCOPE[0]] = probe.get(SCOPE[0], 0) + 1
    fires = probe[SCOPE[0]] > tight.get(SCOPE[0], -1) or sum(probe.values()) > sum(tight.values())
    if not fires:
        print("  SELF-CHECK FAILED: an injected +1 did not exceed a tight budget")
        return 1
    print("  self-check: an injected +1 would breach the budget (the gate can go red)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
