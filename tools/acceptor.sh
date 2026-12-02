#!/usr/bin/env bash
# acceptor.sh - measure a self-speculative drafter's per-position acceptance on the Inkling-2 engine.
#
# WHY: the looped-model papers (LoopSpec 2609.17184, WaveFront 2609.23033, Closing the Loop 2610.00673) price
# speculation by ACCEPTANCE, and 0.92 average hides the region that decides whether it pays. The engine already
# contains the drafter they describe -- pass 1 of cfg->n_loops, reachable as IN2_SINGLE_PASS=1 -- so the ceiling is
# measurable before any accept loop is written. This compares argmax per position between a drafter arm and the full
# model, prints the per-position verdict, the overall rate, and the distribution of contiguous accepted runs (which is
# what a k-token draft chain actually gets).
#
#   tools/acceptor.sh MODEL.gguf "371,151451,149879"            # pass 1 vs full
#   IN2_ACCEPT_ENV="IN2_LOOPCD=0.5" tools/acceptor.sh M "..."   # any other drafter arm
set -u
M=${1:?usage: acceptor.sh MODEL.gguf tok0,tok1,... [ktok]}
TOKS=${2:?usage: acceptor.sh MODEL.gguf tok0,tok1,... [ktok]}
K=${3:-1}
BIN=$(dirname "$0")/../in2_logits
[ -x "$BIN" ] || { echo "acceptor: $BIN not built (bash tools/build_gen_linux.sh)" >&2; exit 2; }

tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
"$BIN" "$M" "$K" "$TOKS" > "$tmp/full.txt" 2>"$tmp/full.err" || { echo "acceptor: full run failed" >&2; cat "$tmp/full.err" >&2; exit 1; }
env ${IN2_ACCEPT_ENV:-IN2_SINGLE_PASS=1} "$BIN" "$M" "$K" "$TOKS" > "$tmp/draft.txt" 2>"$tmp/draft.err" || {
    echo "acceptor: draft run failed" >&2; cat "$tmp/draft.err" >&2; exit 1; }

awk -v arm="${IN2_ACCEPT_ENV:-IN2_SINGLE_PASS=1}" '
    FNR==1 { f++ }
    $1=="pos" { pos=$2; sub(":", "", pos); id=$3; sub(":.*", "", id)
               if (f==1) full[pos]=id; else draft[pos]=id; n=pos+1 }
    END {
        hit=0; printf "pos  full   draft  %s\n", (hit==0 ? "match" : "")
        run=0; best=0; nruns=0; sumruns=0
        for (p=0; p<n; ++p) {
            m = (full[p]==draft[p])
            printf "%4d %6d %6d  %s\n", p, full[p], draft[p], (m ? "yes" : "NO")
            if (m) { hit++; run++ } else { if (run) { nruns++; sumruns+=run; if (run>best) best=run } run=0 }
        }
        if (run) { nruns++; sumruns+=run; if (run>best) best=run }
        printf "\nACCEPT %d/%d = %.3f   runs=%d mean_run=%.2f longest=%d   arm=%s\n",
               hit, n, (n ? hit/n : 0), nruns, (nruns ? sumruns/nruns : 0), best, arm
    }' "$tmp/full.txt" "$tmp/draft.txt"
