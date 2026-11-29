#!/usr/bin/env bash
# oracle_gate.sh - gate any change on a token-for-token parity oracle, safely.
#
# The failure this prevents: a build fails, the binary is missing, both runs print nothing,
# and an equality test compares "" to "" and reports success. That passed four times in one
# session before this harness existed.
#
# Copy beside the engine and set GOLDEN, WANT_TOKENS and CMD. Exit codes are deliberately
# distinct so a broken harness is never mistaken for a parity failure:
#   0 = identical   1 = mismatch   2 = harness problem (missing/empty/short reference)
set -u
cd "$(dirname "$0")/.." || exit 2

# ---- edit these three -------------------------------------------------------
GOLDEN="IDS: 1 2 3"                       # the exact golden line, copied from a known-good run
WANT_WORDS=4                              # words in the golden line, COUNTED not guessed
BIN=./engine.exe                          # binary under test
ARGS="12 prompt words"                    # arguments that reproduce the golden run
REBUILD=""                               # e.g. "bash tools/build.sh", empty to skip
# -----------------------------------------------------------------------------

if [ -n "$REBUILD" ] || [ ! -x "$BIN" ]; then
    rm -f "$BIN"
    if ! bash -c "$REBUILD" >/tmp/oracle_build.log 2>&1; then
        echo "GATE FAIL(2): build failed - see /tmp/oracle_build.log"
        grep -E " error" /tmp/oracle_build.log | head -5
        exit 2
    fi
fi

ids=$($BIN $ARGS 2>/dev/null | grep '^IDS:')

if [ -z "$ids" ]; then
    echo "GATE FAIL(2): no output line - build broken, binary missing, or crash"
    exit 2
fi

n=$(printf '%s' "$ids" | wc -w)
if [ "$n" -ne "$WANT_WORDS" ]; then
    echo "GATE FAIL(2): expected $WANT_WORDS words, got $n -> '$ids'"
    exit 2
fi

if [ "$ids" = "$GOLDEN" ]; then
    echo "GATE PASS: $n/$n tokens identical"
    exit 0
fi

echo "GATE FAIL(1): mismatch"
echo "  want: $GOLDEN"
echo "  got : $ids"
exit 1
