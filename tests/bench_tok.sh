#!/bin/bash
# bench_tok.sh -- repeated-run timing for the own model, so a "faster"/"slower" claim has a spread attached.
#
# Why: this engine's timings move by ~0.09 s run to run on this box. A single run said a fused Q5_K kernel was slower
# (1.274 vs 1.188) and a later single run said it was neutral (1.203 vs 1.209). Both were anecdotes. This reports
# min / median / max over N runs so the next comparison is against noise instead of against a memory.
#
# usage: tests/bench_tok.sh [runs] [tokens]
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${IN2_MODEL:-/home/wubu/models/inkling-2-mini/Inkling-2-Mini-UD-IQ2_XXS.gguf}"
BIN="$ROOT/in2_logits"
RUNS="${1:-5}"
NTOK="${2:-3}"

[ -x "$BIN" ] || { echo "PREREQ MISSING: $BIN (build with tools/build_gen_linux.sh)" >&2; exit 2; }
[ -f "$MODEL" ] || { echo "PREREQ MISSING: $MODEL (override with IN2_MODEL)" >&2; exit 2; }

TOKS=""
for i in $(seq 1 "$NTOK"); do TOKS="${TOKS}371,"; done
TOKS="${TOKS%,}"

# Warm-up run, discarded. First touch of this 7.9 GiB model costs ~1.3 s of page-in and residency upload: measured
# PHASE_GPUQ 1.634 s on run 1 vs 0.255 / 0.259 on runs 2 and 3 of the same binary. Without a warm-up, a 3-run median is
# half warm-up, and two configurations with different first-touch costs cannot be compared at all.
OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" "$BIN" "$MODEL" 1 371 >/dev/null 2>&1

times=()
for i in $(seq 1 "$RUNS"); do
    s=$(date +%s%N)
    OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" "$BIN" "$MODEL" "$NTOK" "$TOKS" >/dev/null 2>&1
    e=$(date +%s%N)
    ms=$(( (e - s) / 1000000 ))
    times+=("$ms")
    printf 'run %2d: %5d ms\n' "$i" "$ms"
done

printf '%s\n' "${times[@]}" | sort -n | awk -v n="$RUNS" -v k="$NTOK" '
{ a[NR] = $1; sum += $1 }
END {
    med = (NR % 2) ? a[(NR + 1) / 2] : int((a[NR / 2] + a[NR / 2 + 1]) / 2);
    printf "tok=%d runs=%d  min=%d  median=%d  max=%d  spread=%d ms  (%.2f ms/token)\n",
           k, n, a[1], med, a[NR], a[NR] - a[1], med / k;
    if (a[NR] - a[1] > med * 0.10)
        printf "NOTE: spread is %.0f%% of the median -- a single run cannot resolve a difference smaller than that\n",
               100 * (a[NR] - a[1]) / med;
}'
