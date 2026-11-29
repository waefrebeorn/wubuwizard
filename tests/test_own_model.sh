#!/bin/bash
# test_own_model.sh -- the engine gate this repository could not have before: a model we author
# ourselves, loaded and run by the engine, checked against the engine's own oracle.
#
# Why this exists: the Inkling model gate used to print "SKIP (no model)" and return 0 on any machine
# without the 8 GB download. A gate that returns 0 when its subject is absent cannot fail, so it was
# not a gate. This one builds the model it tests, so the subject is always present.
#
# What it asserts:
#   1. the writer builds and emits a model whose tensor contract the engine accepts (0 missing)
#   2. the engine runs a forward pass and produces token ids
#   3. THE ORACLE: the KV-cache path and the full-recompute path (IN2_NO_KV) produce identical ids.
#      This is the repository's own rule -- "a cached step and a full recompute must produce the same
#      token" -- applied to a model nobody has tuned to pass it.
#   4. CONTROL: a file that is not an Inkling-2 model must be REJECTED. Without this, the gate would
#      still pass if the loader accepted anything at all.
#
# usage: bash tests/test_own_model.sh
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
TMP="${TMPDIR:-/tmp}/in2-own-model-$$"
mkdir -p "$TMP"
MODEL="$TMP/inkling-tiny.gguf"
# PINNED THREADS, and that is itself a finding: this engine's greedy output depends on the thread
# count. Same model, same binary: OMP_NUM_THREADS=1 gives ids ending 117, =8 gives 212, each perfectly
# repeatable. That is a parallel-reduction order difference, not a race. The cache path and the
# full-recompute path do not default to the same thread count, so an unpinned oracle compares two
# different arithmetic orders and reports a mismatch. Until the engine makes its reductions
# order-invariant, the gate pins the count so it measures the thing it claims to measure.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

PASS=0; FAIL=0
pass() { echo "  PASS: $*"; PASS=$((PASS+1)); }
fail() { echo "  FAIL: $*"; FAIL=$((FAIL+1)); }

SRCS="tools/inkling_gen.c src/wubu_inkling2_meta.c src/wubu_inkling2_load.c src/wubu_inkling2_fwd.c \
src/wubu_inkling2_fullseq.c src/wubu_inkling2_model.c src/wubu_inkling2_kv.c src/wubu_kv_q8.c \
src/wubu_tqvec.c src/wubu_gguf_tokenizer.c src/wubu_tokenizer.c src/wubu_spawn.c src/wubu_iq_c11.c \
src/wubu_act_quant.c src/gguf_reader.c src/wubu_dequant_fp4.c"
CFLAGS="-O2 -std=gnu11 -fopenmp -D_FILE_OFFSET_BITS=64 -I include -I llama"

echo "=== 1. build the writer and the runner ==="
gcc -O2 -std=c11 -Wall tools/make_inkling_gguf.c -o "$TMP/mkink" 2>"$TMP/w.log" \
    && pass "writer builds" || { fail "writer build"; cat "$TMP/w.log"; }
# shellcheck disable=SC2086
gcc $CFLAGS -o "$TMP/inkling_gen" $SRCS -lm 2>"$TMP/r.log" \
    && pass "runner builds" || { fail "runner build"; tail -5 "$TMP/r.log"; }

echo "=== 2. author the model (no download, no vendor file) ==="
"$TMP/mkink" "$MODEL" 4 64 4 3 >"$TMP/gen.log" 2>&1 \
    && pass "model written: $(du -h "$MODEL" 2>/dev/null | cut -f1)" || { fail "model write"; cat "$TMP/gen.log"; }

echo "=== 3. the engine accepts our model's tensor contract ==="
MISSING=$(IN2_MODEL="$MODEL" IN2_VERBOSE=1 timeout 120 "$TMP/inkling_gen" 1 1 2>&1 | grep -ac 'MISSING')
[ "$MISSING" -eq 0 ] && pass "0 missing tensors" || fail "$MISSING missing tensors"

echo "=== 4. a forward pass produces tokens ==="
CACHED=$(IN2_MODEL="$MODEL" timeout 180 "$TMP/inkling_gen" 4 1 7 2>&1 | grep -a '^IDS')
[ -n "$CACHED" ] && pass "ran: $CACHED" || fail "no token ids produced"

echo "=== 5. ORACLE: cache path == full recompute ==="
FULL=$(IN2_MODEL="$MODEL" IN2_NO_KV=1 timeout 300 "$TMP/inkling_gen" 4 1 7 2>&1 | grep -a '^IDS')
if [ -z "$FULL" ]; then
    fail "full-recompute path produced no ids"
elif [ "$CACHED" = "$FULL" ]; then
    pass "identical ids: $FULL"
else
    fail "ids differ: cached [$CACHED] vs recompute [$FULL]"
fi

echo "=== 6. CONTROL: a non-Inkling file must be rejected ==="
if IN2_MODEL=tests/fixtures/dense_llama.gguf timeout 60 "$TMP/inkling_gen" 1 1 >"$TMP/ctl.log" 2>&1; then
    fail "control file was ACCEPTED -- the loader accepts anything"
else
    pass "control rejected ($(grep -aoE 'probe failed|load failed' "$TMP/ctl.log" | head -1))"
fi

echo "=== 7. THE LOOP: the core must be visited loops times, and the count must track the metadata ==="
# This is the property that was misunderstood for weeks: the GGUF says num_loops, so a stored core block
# runs several times per token. IN2_MOE_NTOK prints one line per MoE layer visit, which makes it countable.
# Two different loop counts are run on purpose: if the expectation were a constant, one of them would fail.
loop_visits() {   # $1 = loops, $2 = expected sequence
    "$TMP/mkink" "$TMP/loop$1.gguf" 4 64 4 "$1" >/dev/null 2>&1 || { echo "gen"; return; }
    IN2_MODEL="$TMP/loop$1.gguf" IN2_MOE_NTOK=1 timeout 120 "$TMP/inkling_gen" 1 1 2>&1 \
        | grep -a 'MOENT' | sed 's/.*il=\([0-9]*\).*/\1/' | tr '\n' ' ' | sed 's/ $//'
}
V3=$(loop_visits 3)
V2=$(loop_visits 2)
[ "$V3" = "0 1 2 1 2 1 2 3" ] && pass "loops=3 visits: $V3" || fail "loops=3 visits: [$V3], expected [0 1 2 1 2 1 2 3]"
[ "$V2" = "0 1 2 1 2 3" ]     && pass "loops=2 visits: $V2"     || fail "loops=2 visits: [$V2], expected [0 1 2 1 2 3]"


rm -rf "$TMP"
echo "=== test_own_model: $PASS passed, $FAIL failed ==="
[ "$FAIL" -eq 0 ]
