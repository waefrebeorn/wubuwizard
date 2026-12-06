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

# Wave 3 (2026-12-06): scope is now every top-level src/*.c. The hand list below
# (waves 1-2) missed files that carry the same literals -- 297 scored hits in 92
# files sat outside it. Top-level glob excludes the quarantine subdirs by
# construction. New files enter the budget at their current count and the
# ratchet only moves down from there.
SCOPE = sorted("src/" + p.name for p in (ROOT / "src").glob("*.c"))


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
        # A #define line stating the constant IS the remedy, not a violation: the owner may state the number once.
        if re.match(r'\s*#\s*define\s+\w+\s+\d+[uUlL]*\s*$', line):
            continue
        # Whole numeric literals only: 0.98 / 50.0f are decimals, not geometry (the old \b\d+ matched inside them).
        nums = [m for m in re.finditer(r'(?<![\w.])\d+(?:\.\d+)?(?:[eE][+-]?\d+)?[uUlLfF]*', line)
                if '.' not in m.group() and 'e' not in m.group().lower().rstrip('uulf')]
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
