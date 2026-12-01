#!/bin/bash
# regen_fixtures.sh -- rebuild the float64 oracle fixtures that tests/test_own_model.sh step 8 compares against.
#
# WHY THIS EXISTS: the fixtures are large (3 x 200058 float64 = 4.8 MB each) and gitignored, so a fresh clone has no
# oracle and step 8 fails with "fixture or model missing". Worse, when the fixtures DO exist they can be older than the
# reference: in 2026-12 the checked-in copies had been recorded before the reference gained loop messages, and they sat
# 6-8e-02 away from the reference's own output -- the same distance as a real engine bug. Regenerating them is a
# deliberate act, so it lives in a script with the reference commit printed, not in a hand-typed command.
#
# Prerequisites: the GPU torch build and gguf-py (the reference needs both):
#   /home/wubu/opt/h3d/bin/python  with torch 2.14.1+cu130
#   PYTHONPATH=/home/wubu/opt/llama.cpp/gguf-py
#
# Usage: bash tools/parity/regen_fixtures.sh [MODEL.gguf]
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MODEL="${1:-/home/wubu/models/inkling-2-mini/Inkling-2-Mini-UD-IQ2_XXS.gguf}"
PY=/home/wubu/opt/h3d/bin/python
REF=/home/wubu/opt/project-maya
export PYTHONPATH=/home/wubu/opt/llama.cpp/gguf-py

[ -x "$PY" ] || { echo "FAIL: $PY missing (GPU torch interpreter)"; exit 1; }
[ -f "$MODEL" ] || { echo "FAIL: model $MODEL missing"; exit 1; }

echo "reference: $REF @ $(cd $REF && git rev-parse --short HEAD 2>/dev/null)  oracle sha256 $(sha256sum $REF/ref/inkling2.py | cut -d' ' -f1)"
echo "model    : $MODEL"

regen() {   # $1 = label  $2 = comma tokens  $3 = fixture path
    local tmp; tmp="$(mktemp -d)"
    echo "== $1: tokens $2"
    if ! "$PY" "$ROOT/tools/parity/inkling2_ref_published.py" "$MODEL" --tokens "$2" --dump-dir "$tmp" >"$tmp/run.log" 2>&1; then
        echo "FAIL: reference run failed for $1"; tail -5 "$tmp/run.log"; return 1
    fi
    grep -a 'top-1' "$tmp/run.log" | head -1 | sed 's/^/   /'
    /usr/bin/python3 - "$tmp/logprobs.npy" "$3" <<'PY'
import sys, numpy as np
src, dst = sys.argv[1], sys.argv[2]
b = np.load(src).astype(np.float64)
# step 8 feeds exactly three tokens, so the fixture is the first three rows of the reference's log-softmax
b[:3].tofile(dst)
print(f"   wrote {dst}: {b[:3].shape} float64 ({b[:3].nbytes} bytes)")
PY
    rm -rf "$tmp"
}

regen set1 "371,151451,149879" "$ROOT/tests/fixtures/oracle_inkling2_3tok_f64.bin"
regen set2 "220,1000,50000"    "$ROOT/tests/fixtures/oracle_inkling2_set2_f64.bin"

echo
echo "Now re-run: make test_own_model   (step 8 must report 12 passed, 0 failed)"
echo "Before trusting a regeneration, remember the rule: compare the OLD fixture against the reference's output first."
echo "If the old fixture was already far from the reference, regenerating is a correction; if it was close, the engine"
echo "is what changed and regenerating would be laundering a regression into a green gate."
