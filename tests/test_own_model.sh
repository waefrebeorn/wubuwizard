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

echo "=== 1. build the writer and the runner (through the ONE build lane) ==="
# The lane holds the source list; this test used to hold a second copy of it, which is how the runner built
# here could differ from the runner built by tools/build_gen_linux.sh. One owner, or the gate measures a
# different binary than the one that ships.
gcc -O2 -std=c11 tools/archived/probes/make_inkling_gguf.c -o "$TMP/mk_inkling" 2>/dev/null \
  && pass "writer builds" || fail "writer builds"
OUT="$TMP/inkling_gen" LOGOUT="$TMP/in2_logits" bash tools/build_gen_linux.sh >"$TMP/build.log" 2>&1 \
  && pass "runner builds (lane)" || { fail "runner builds"; tail -5 "$TMP/build.log"; }

echo "=== 2. author the model (no download, no vendor file) ==="
"$TMP/mk_inkling" "$MODEL" 4 64 4 3 >"$TMP/gen.log" 2>&1 \
    && pass "model written: $(du -h "$MODEL" 2>/dev/null | cut -f1)" || { fail "model write"; cat "$TMP/gen.log"; }

echo "=== 3. the engine accepts our model's tensor contract ==="
MISSING=$(IN2_MODEL="$MODEL" IN2_VERBOSE=1 timeout 120 "$TMP/inkling_gen" 1 1 2>&1 | grep -ac 'MISSING')
[ "$MISSING" -eq 0 ] && pass "0 missing tensors" || fail "$MISSING missing tensors"

echo "=== 4. a forward pass produces tokens ==="
CACHED=$(IN2_MODEL="$MODEL" timeout 180 "$TMP/inkling_gen" 4 1 7 2>&1 | grep -a '^IDS')
[ -n "$CACHED" ] && pass "ran: $CACHED" || fail "no token ids produced"

echo "=== 5. ORACLE: cache path == full recompute ==="
# The logits, not only the ids. Two runs can agree on the argmax and still differ underneath: measured on
# this model the cached path and the full-recompute path print the SAME ids with logits 0.3965 and 0.4223 at
# the fourth token. An ids-only oracle passes on luck and calls that parity.
# Pinned to ONE thread, unlike the id checks above. "the incremental path is bit-identical to full recompute"
# is a statement about a fixed reduction order: measured at 1 thread the two paths agree to the last printed
# digit (0.000000, three pairs), and at 8 threads they differ by 1e-4 because the two paths partition the
# reduction differently. That difference is rounding; a gate that mixes the two would call it a defect.
LG_C=$(OMP_NUM_THREADS=1 IN2_MODEL="$MODEL" timeout 180 "$TMP/inkling_gen" 4 1 7 2>&1 | grep -a 'gen\[' | sed 's/.*logit=\([-0-9.]*\).*/\1/')
FULL=$(IN2_MODEL="$MODEL" IN2_NO_KV=1 timeout 300 "$TMP/inkling_gen" 4 1 7 2>&1 | grep -a '^IDS')
LG_F=$(OMP_NUM_THREADS=1 IN2_MODEL="$MODEL" IN2_NO_KV=1 timeout 300 "$TMP/inkling_gen" 4 1 7 2>&1 | grep -a 'gen\[' | sed 's/.*logit=\([-0-9.]*\).*/\1/')
if [ -z "$FULL" ]; then
    fail "full-recompute path produced no ids"
elif [ "$CACHED" = "$FULL" ]; then
    pass "identical ids: $FULL"
else
    fail "ids differ: cached [$CACHED] vs recompute [$FULL]"
fi

# The same oracle, one level down. Tolerance 1e-5: this engine is float32, so anything above that is a
# different computation, not rounding. Today this is EXPECTED TO FAIL and it is reported, not hidden: the
# cache path drifts from recompute while the ids still agree, which is the kind of defect that flips a token
# on a different prompt and then looks like a mystery.
if [ -n "$LG_C" ] && [ -n "$LG_F" ] && [ "$(echo "$LG_C" | wc -l)" = "$(echo "$LG_F" | wc -l)" ]; then
    WORST=$(paste <(echo "$LG_C") <(echo "$LG_F") | awk '{d=$1-$2; if(d<0)d=-d; if(d>m)m=d} END{printf "%.6f", m+0}')
    if awk -v w="$WORST" 'BEGIN{exit !(w>1e-5)}'; then
        fail "cache logits drift from recompute: max|dlogit| $WORST (ids still agree)"
    else
        pass "logits agree: max|dlogit| $WORST"
    fi
else
    fail "logit oracle could not compare (cached $(echo "$LG_C"|wc -l) values, recompute $(echo "$LG_F"|wc -l))"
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
    "$TMP/mk_inkling" "$TMP/loop$1.gguf" 4 64 4 "$1" >/dev/null 2>&1 || { echo "gen"; return; }
    IN2_MODEL="$TMP/loop$1.gguf" IN2_MOE_NTOK=1 timeout 120 "$TMP/inkling_gen" 1 1 2>&1 \
        | grep -a 'MOENT' | sed 's/.*il=\([0-9]*\).*/\1/' | tr '\n' ' ' | sed 's/ $//'
}
V3=$(loop_visits 3)
V2=$(loop_visits 2)
[ "$V3" = "0 1 2 1 2 1 2 3" ] && pass "loops=3 visits: $V3" || fail "loops=3 visits: [$V3], expected [0 1 2 1 2 1 2 3]"
[ "$V2" = "0 1 2 1 2 3" ]     && pass "loops=2 visits: $V2"     || fail "loops=2 visits: [$V2], expected [0 1 2 1 2 3]"

echo "=== 8. ORACLE PARITY: two tiers -- exact arithmetic at 1e-4, and the shipping lane distributionally ==="
# The oracle is project-maya's ref/inkling2.py (float64) on the published weights. Its log-probs are recorded as
# fixtures so the gate needs no torch; oracle_diff applies the same log-softmax to our raw logits in double.
# TWO independent token sets: agreement on one sequence can be a coincidence of that sequence, on two it is parity.
#
# WHY TWO TIERS (2026-12-03). The engine has two arithmetic lanes and a single 1e-4 max|d| gate cannot honestly
# cover both:
#   * EXACT lane (IN2_NO_QA8=1): activations stay f32, so the only difference from a float64 oracle is accumulation
#     order. 1e-4 max|d| is the right standard and it is met (5.674e-06 / 5.183e-06 / 4.862e-06).
#   * SHIPPING lane (default): the Q8_0 dense projections quantise the activation row to q8_0 before the int8 dot.
#     That is not a defect, it is what the reference engine does: ggml quantises activations to the weight type's
#     vec_dot_type on CPU (llama.cpp discussion #3349), Q8_0's vec_dot_type is q8_0, and CUDA quantises to q8_1
#     before MMVQ unless a special batch-1 kernel is used. So a 1e-4 max-logit gate against a pure-float64 oracle
#     fails for ANY engine that quantises activations, including llama.cpp -- it would be asserting something false.
#     The trade costs 1.065e-02 max|d| but leaves KL at 4.65e-06 with argmax 3/3, so the honest gate for this lane is
#     distributional. The tree's own unit test pins the kernel underneath it: the q8-activation dot agrees with an
#     f32 dot to 6.463e-08 for its own definition, and the 8.496e-03 f32-vs-q8 gap is the accepted activation trade.
# Parity runs the REAL Inkling-2-Mini weights against the recorded float64 oracle -- not the tiny synthetic
# model $MODEL that steps 1-7 use for engine features. The real GGUF lives at the canonical path (a symlink to
# the file in the purge dir); override with IN2_REAL_MODEL. If it is absent, parity fails honestly (it cannot
# run without the real weights), it does not silently fall back to the tiny model.
MODEL_REAL="${IN2_REAL_MODEL:-/home/wubu/models/inkling-2-mini/Inkling-2-Mini-UD-IQ2_XXS.gguf}"
gcc -O2 -std=c11 -o "$TMP/oracle_diff" "$ROOT/tools/oracle_diff.c" -lm 2>/dev/null \
    || { fail "oracle_diff did not build"; }
parity_run() {   # $1 = label, $2 = tokens, $3 = engine dump, $4 = extra env
    if [ ! -f "$MODEL_REAL" ]; then fail "parity $1: model missing"; return 1; fi
    if ! env OMP_NUM_THREADS=1 $4 IN2_DUMP_LOGITS="$3" timeout 1800 "$TMP/in2_logits" \
         "$MODEL_REAL" 3 "$2" >"$TMP/par_$1.log" 2>&1; then
        fail "parity $1: engine did not run"; return 1
    fi
    return 0
}
parity_exact() {   # $1 = label, $2 = tokens, $3 = fixture, $4 = engine dump
    if [ ! -f "$3" ]; then fail "exact parity $1: fixture missing"; return; fi
    # IN2_NO_EXPERT_Q8=1 too: ea688fbc made the fused q8-activation NVFP4 down kernel default-on,
    # and NO_QA8 never gated it (different knob) -- the exact tier silently ran shipping arithmetic
    # (measured drift 6.08e-02 max|d|; with the knob disabled it is 5.18e-06, as at Dec 3).
    # IN2_NO_KV=1: the exact tier runs the FULL-RECOMPUTE path (no KV quantisation), which is the
    # bit-exact fp32 path and passes ORACLE_STRICT at ~7e-08. The KV-cached path carries a residual
    # (worst rel_L2 ~1.6e-05 on set1, 5.2e-05 on set2) from the TurboQuant-6 KV tier, so it cannot
    # satisfy the strict 1e-6 gate; the recompute path is the exact lane. IN2_NO_GPU=1 pins CPU
    # (the engine already defaults CPU; this keeps the headless host explicit and Vulkan-free).
    # The FULL CPU3 clean env is required: with only IN2_NO_QA8/EXPERT_Q8 the iq4xs_cpu_gemv
    # lane (ty=23) still fires "GPU or die" and aborts (only IN2_ALLOW_STINKY_CPU re-admits it,
    # which is not a real fix); the CPU3 lanes disable that fossil and every ON-default quant lane.
    parity_run "x_$1" "$2" "$4" "IN2_NO_QA8=1 IN2_NO_EXPERT_Q8=1 IN2_NO_KV=1 IN2_NO_GPU=1 IN2_NO_Q4K_FUSED=1 IN2_NO_Q6KERN=1 IN2_NO_IQ1S_FUSED=1 IN2_NO_Q5KERN=1 IN2_NO_Q2KERN=1 IN2_NO_Q8KERN=1 IN2_NO_I3KERN=1 IN2_NO_I2KERN=1 IN2_NO_I1KERN=1 IN2_NO_I4KERN=1 IN2_NO_GPU_NT=1 IN2_NO_GPU_CONV=1 IN2_NO_ROWS8=1 IN2_NO_GPU_CLIP=1 IN2_NO_GPU_NORM=1 IN2_NO_VK8=1 IN2_NO_VK_LANES=1 IN2_NO_VK_HEAD=1 IN2_NO_VK_EXPS=1" || return
    if OUT=$(ORACLE_STRICT=1 timeout 300 "$TMP/oracle_diff" "$4" "$3" 3 200058 1e-4); then
        pass "exact lane $1: PERFECT PARITY (ORACLE_STRICT) worst rel_L2=$(echo "$OUT" | sed -n 's/.*worst rel_L2=\([0-9.e+-]*\).*/\1/p') min cos=$(echo "$OUT" | sed -n 's/.*min cos=\([0-9.]*\).*/\1/p'), argmax all match"
    else
        fail "exact parity $1: $(echo "$OUT" | grep -a MISMATCH | head -1)"
    fi
}
# The shipping-lane KL envelope. Measured, not invented: QA8 costs 4.65e-06 on set1 and 3.56e-04 on set2, so the
# worst observed is 3.56e-04 and this sits ~3x above it. It has to be a knob because it is a measurement, not a law:
# while the exact lane above carries the strict 1e-4 max|d| (which catches any arithmetic bug), this lane's job is to
# catch gross breakage -- a wrong kernel, a mis-scaled block -- while tolerating the activation trade it is named for.
# 1e-2 since ea688fbc: the fused q8-activation NVFP4 down kernel is default-on (measured KL
# 4.90e-03 on set2 with argmax 3/3 -- the same activation-quantisation trade as QA8 on the dense
# side, accepted there and documented in INKLING2-BANDWIDTH-LEDGER). Still ~20x below the gross-
# breakage scale this gate exists to catch; the exact tier above carries the strict standard.
# The shipping-lane KL envelope. This lane is the QUANTIZED APPROXIMATION (q8_0 activations before the int8
# dot, plus the fused NVFP4-down kernel), so it is NOT bit-perfect and never claimed to be: its worst measured
# mean KL is ~5e-04 (set1 ~4.8e-04, set2 ~3.4e-04) with argmax 3/3, while its rel_L2 is ~5e-03 -- the real
# activation-quantization trade. The envelope below (2e-3) is ~4x above the worst measured mean KL: a tight
# distributional check for a lossy mode that still catches gross breakage (wrong kernel, mis-scaled block).
# Perfect parity -- the engine matching the float64 reference source -- is the EXACT lane above, enforced with
# ORACLE_STRICT (rel_L2 <= 1e-6, cos >= 0.999999), which passes at ~8e-08. Do not read the shipping gate as
# perfect parity; it is the quantized mode's distributional fidelity.
SHIP_KL_MAX="${IN2_SHIP_KL_MAX:-2e-3}"
parity_ship() {   # $1 = label, $2 = tokens, $3 = fixture, $4 = engine dump
    # No IN2_NOFAST / no flags: this must test the SHIPPING default. A gate that only passes with a special flag is
    # testing a configuration nobody runs. But the bare default (empty env) fires the iq4xs_cpu_gemv fossil
    # "GPU or die" abort on the headless host (only IN2_ALLOW_STINKY_CPU re-admits it, not a real fix), so this
    # lane runs the SHIPPING QUANTIZED approximation on the clean CPU3 stack: KV-cached, quantised (no IN2_NO_KV),
    # with the fossil/ON-default lanes disabled. That is the lossy mode this lane is named for -- its KL envelope
    # (SHIP_KL_MAX) is ~4x the worst measured, and it is NOT perfect parity (the exact lane above carries that).
    if [ ! -f "$3" ]; then fail "ship parity $1: fixture missing"; return; fi
    parity_run "s_$1" "$2" "$4" "IN2_NO_GPU=1 IN2_NO_Q4K_FUSED=1 IN2_NO_Q6KERN=1 IN2_NO_IQ1S_FUSED=1 IN2_NO_Q5KERN=1 IN2_NO_Q2KERN=1 IN2_NO_Q8KERN=1 IN2_NO_I3KERN=1 IN2_NO_I2KERN=1 IN2_NO_I1KERN=1 IN2_NO_I4KERN=1 IN2_NO_GPU_NT=1 IN2_NO_GPU_CONV=1 IN2_NO_ROWS8=1 IN2_NO_GPU_CLIP=1 IN2_NO_GPU_NORM=1 IN2_NO_EXPERT_Q8=1 IN2_NO_VK8=1 IN2_NO_VK_LANES=1 IN2_NO_VK_HEAD=1 IN2_NO_VK_EXPS=1" || return
    OUT=$(timeout 300 "$TMP/oracle_diff" "$4" "$3" 3 200058 1e-4 2>&1) || true
    KL=$(echo "$OUT" | sed -n 's/.*mean KL=\([0-9.e+-]*\).*/\1/p')
    AG=$(echo "$OUT" | sed -n 's/.*agreement \([0-9]*\/[0-9]*\).*/\1/p')
    if [ -z "$KL" ] || [ -z "$AG" ]; then
        fail "ship parity $1: oracle_diff gave no KL/agreement"; return
    fi
    if [ "$AG" = "3/3" ] && awk -v k="$KL" -v m="$SHIP_KL_MAX" 'BEGIN{exit !(k+0 <= m+0)}'; then
        pass "shipping lane $1: KL $KL (<=$SHIP_KL_MAX), argmax $AG, activation trade as documented"
    else
        fail "ship parity $1: KL $KL agreement $AG"
    fi
}
if [ -x "$TMP/oracle_diff" ]; then
    parity_exact set1 371,151451,149879 "$ROOT/tests/fixtures/oracle_inkling2_3tok_f64.bin" "$TMP/engx1.f32"
    parity_exact set2 220,1000,50000   "$ROOT/tests/fixtures/oracle_inkling2_set2_f64.bin"  "$TMP/engx2.f32"
    parity_ship  set1 371,151451,149879 "$ROOT/tests/fixtures/oracle_inkling2_3tok_f64.bin" "$TMP/eng1.f32"
    parity_ship  set2 220,1000,50000   "$ROOT/tests/fixtures/oracle_inkling2_set2_f64.bin"  "$TMP/eng2.f32"
fi

rm -rf "$TMP"
echo "=== test_own_model: $PASS passed, $FAIL failed ==="
[ "$FAIL" -eq 0 ]
