#!/usr/bin/env python3
"""File-size ratchet: a monolith may shrink, never grow.

One file, one concern -- but a rule with no gate is a hope. This freezes every source file at its current length. A change
that adds lines to a budgeted file fails the gate and must either justify raising the ceiling (refused) or put the code in
a leaf of its own, which is the point. `--write` only ever LOWERS a ceiling, so a split is banked permanently.

usage: file_size_budget.py [--list] [--write] [--max N] [--dir DIR]
exit:  0 within budget, 1 a file grew, 2 usage error
"""
import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUDGET = os.path.join(ROOT, "docs", "file-size-budget.json")


def count(path):
    with open(path, "rb") as f:
        return f.read().count(b"\n")


def files(root, subdirs=("src", "tools", "include")):
    out = []
    for sub in subdirs:
        base = os.path.join(root, sub)
        if not os.path.isdir(base):
            continue
        for dirpath, _dirnames, names in os.walk(base):
            for n in sorted(names):
                if n.endswith((".c", ".h")):
                    p = os.path.join(dirpath, n)
                    out.append(os.path.relpath(p, root))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--max", type=int, default=0, help="only report files above this")
    ap.add_argument("--dir", default=ROOT)
    a = ap.parse_args()

    root = os.path.abspath(a.dir)
    budget = {}
    if os.path.exists(BUDGET):
        with open(BUDGET) as f:
            budget = json.load(f)

    now = {rel: count(os.path.join(root, rel)) for rel in files(root)}
    ceilings = budget.get("files", {})

    if a.write:
        changed = 0
        for rel, n in now.items():
            old = ceilings.get(rel)
            if old is None or n < old:
                ceilings[rel] = n
                changed += 1
        # a file that vanished keeps its entry as history only if it is still on disk
        for rel in list(ceilings):
            if rel not in now:
                del ceilings[rel]
        with open(BUDGET, "w") as f:
            json.dump({"total": sum(ceilings.values()), "files": ceilings}, f, indent=1, sort_keys=True)
            f.write("\n")
        print("wrote %s: %d ceilings changed, total %d" % (BUDGET, changed, sum(ceilings.values())))

    bad = []
    for rel, n in now.items():
        ceil = ceilings.get(rel)
        if ceil is None:
            bad.append((rel, n, None))
        elif n > ceil:
            bad.append((rel, n, ceil))

    if a.list or a.max:
        rows = sorted(now.items(), key=lambda kv: -kv[1])
        for rel, n in rows:
            if a.max and n <= a.max:
                break
            ceil = ceilings.get(rel)
            tag = "" if ceil is None else ("  slack %d" % (ceil - n) if n <= ceil else "  OVER +%d" % (n - ceil))
            print("%6d  %-44s%s" % (n, rel, tag))

    if bad:
        for rel, n, ceil in bad:
            if ceil is None:
                print("UNBUDGETED %-44s %d lines -- run --write to freeze it" % (rel, n))
            else:
                print("GREW      %-44s %d > %d (+%d) -- put the code in a leaf, or split this file" % (rel, n, ceil, n - ceil))
        return 1
    print("PASS: every source file within its size budget (%d files, total %d lines)" % (len(now), sum(now.values())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
