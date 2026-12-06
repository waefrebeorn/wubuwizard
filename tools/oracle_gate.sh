#!/usr/bin/env bash
# oracle_gate.sh - the parity gate this project keeps needing, as one command.
#
# Every change in this repo is gated on the 12-token oracle being token-for-token identical. Doing that by hand has
# repeatedly gone wrong in this session in the same way: a failed build leaves gen_fast.exe missing, both runs return an
# EMPTY ids line, and an equality test compares "" to "" and reports success. This script cannot make that mistake:
# it requires the reference to be non-empty, requires the expected token count, and compares the whole line.
#
#   usage: bash tools/oracle_gate.sh [--rebuild]
#   exit:  0 = identical to the golden oracle, 1 = mismatch, 2 = harness problem (missing/empty/too few tokens)
#
# Golden oracle (12 tokens from prompt 371 151451 149879).
#
# RECAPTURED 2026-12-01 on Linux. The previous line (149876 220 36838 ...) came from the Windows box and contradicted
# the float64 oracle: at position 2 the oracle's argmax is 220 and so is the engine's, while that golden claimed 149876.
# Two independent sources agreeing against it makes it a stale golden, not an engine bug -- and until now this gate could
# not even run on Linux (the generator opened a C:/Users/... path and exited 1, so every run reported "produced no IDS
# line"). What this line locks down is REGRESSION, not correctness: correctness is the f64 oracle parity gate
# (tools/oracle_diff.c, max|d| <= 1e-4 + argmax agreement at p1-reporting positions). Provenance for this capture:
#   model sha256 2f953a44281cf861b19ccfdb2ce65f76... Inkling-2-Mini-UD-IQ2_XXS.gguf (7.90 GiB)
#   KV-cached and full-recompute (IN2_NO_KV=1) paths agree token for token on this prompt
# Captured output decodes to: "The capital of Kazakhstan is Astana Kazakhstan Astana" -- correct answer, then a greedy
# loop, which is what this 2-bit quant does on a bare-id prompt with no chat template.
set -u
cd "$(dirname "$0")/.." || exit 2

# RECAPTURED 2026-12-01 after the loop-message fix. The previous line was captured from an engine that silently ran
# loop passes 2 and 3 with no messages (the published GGUF has no global loop_res_query / loop_kv_res_query, only
# per-block loop_msg_query, and nothing resolved those), so it encoded the defect at exactly the position the float64
# oracle disagreed on: it read 149884 where the reference reads 11. With the messages assembled the engine now emits
# 11 and its logits match the oracle at rel_L2 4.4e-08 - 7.7e-08 on all four comparable positions.
GOLDEN="IDS: 371 151451 149879 220 41876 30911 11 220 57101 11 149884 149878 152652 149879 155035"
WANT_TOKENS=12   # n_gen; the IDS line holds 3 prompt + 12 generated = 15 tokens

# This tree was written on Windows; the Linux box needs its own lane because the win32 include dir
# shadows glibc's sys/mman.h with a shim that defines none of PROT_READ/MAP_PRIVATE. Same sources,
# same oracle, different platform declaration.
BIN=./gen_fast.exe
BUILDER=tools/build_gen_fast.sh
if [ "$(uname -s)" = "Linux" ]; then
    BIN=./gen_fast
    BUILDER=tools/build_gen_linux.sh
fi

# A stale binary is a lie: this gate reported PASS for the whole period in which it could not even LINK, because the
# missing ./gen_fast was reused from an older tree. Rebuild when any source is newer than the binary, not only on --rebuild.
if [ -n "$(find src include tools -newer "$BIN" \( -name '*.c' -o -name '*.h' \) -print -quit 2>/dev/null)" ] && [ -x "$BIN" ]; then
    echo "GATE: sources newer than $BIN -- rebuilding so the gate tests this tree, not an older one"
fi
if [ "${1:-}" = "--rebuild" ] || [ ! -x "$BIN" ] || [ -n "$(find src include tools -newer "$BIN" \( -name '*.c' -o -name '*.h' \) -print -quit 2>/dev/null)" ]; then
    rm -f "$BIN"
    if ! bash "$BUILDER" > /tmp/oracle_build.log 2>&1; then
        echo "GATE FAIL(2): build failed - see /tmp/oracle_build.log"
        grep -E " error" /tmp/oracle_build.log | head -5
        exit 2
    fi
fi

ids=$("$BIN" $WANT_TOKENS 371 151451 149879 2>/dev/null | grep '^IDS:')
rc=$?

# harness checks first: an empty or short line is NOT a pass, it is a broken run.
if [ -z "$ids" ]; then
    echo "GATE FAIL(2): oracle produced no IDS line (build broken, binary missing, or crash)"
    exit 2
fi
n=$(printf '%s' "$ids" | wc -w)
# IDS: + 12 tokens = 13 words
if [ "$n" -ne 16 ]; then
    echo "GATE FAIL(2): expected 16 words (IDS: + 3 prompt + 12 generated), got $n -> '$ids'"
    exit 2
fi

if [ "$ids" = "$GOLDEN" ]; then
    echo "GATE PASS: 15/15 oracle tokens identical (3 prompt + 12 generated)"
    exit 0
fi

echo "GATE FAIL(1): oracle mismatch"
echo "  want: $GOLDEN"
echo "  got : $ids"
exit 1
