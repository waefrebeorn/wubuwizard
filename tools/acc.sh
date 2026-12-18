#!/bin/bash
# acc.sh -- draft-vs-trunk acceptance RATE over positions (the gate that replaced "argmax must equal").
#
# At each position k: run the trunk over ids[0..k-1] (it prints its argmax = the token it would emit), dump that
# position's hc-wide residual, then build blk.40's input from the dump and run block 40 + the nextn head to get the
# draft's argmax. Acceptance is the fraction of positions where the two agree.
#
# The token sequence is the trunk's own greedy continuation, so no tokenizer is needed and the prefix is always in
# distribution. Note the trunk tool refuses n_pos > 15 (indexer stops being inert at 4*kpool=16).
set -u
B=/home/wubu/wubuos/src/brain
S1=/home/wubu/models/qwen4-35b/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
S2=/home/wubu/models/qwen4-35b/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf
REF=/home/wubu/opt/project-maya/ref
N=${1:-6}
W=${2:-/tmp/acc}
# ACC_REPORT=1 -- just re-draft every cached position and print the rates (no trunk work, fast).
[ "${ACC_REPORT:-0}" = "1" ] && N=0
if { [ "${ACC_KEEP:-0}" = "1" ] || [ "${ACC_REPORT:-0}" = "1" ]; } && [ -f "$W/results.tsv" ]; then
  mkdir -p "$W"
else
  rm -rf "$W"; mkdir -p "$W"; : > "$W/results.tsv"
fi
[ -s "$W/ids.bin" ] || python3 - "$W/ids.bin" <<'PY'
import sys, struct
open(sys.argv[1], 'wb').write(struct.pack('<i', 1000))
PY

timed_out=0
for k in $(seq 1 "$N"); do
  # ACC_BACKFILL_K=k -- re-run just this position's trunk to recover its logits (for the margin table) without
  # touching ids.bin or results.tsv; the prefix is the first k tokens and n_pos=k, exactly what the position used.
  bk="${ACC_BACKFILL_K:-0}"
  want=0
  for kk in $bk; do [ "$kk" = "$k" ] && want=1; done
  if [ "$want" = "1" ] && [ -f "$W/results.tsv" ] && cut -f1 "$W/results.tsv" | grep -qx "$k" && [ ! -f "$W/logits$k.f32" ]; then
    python3 - "$W/ids.bin" "$k" "$W/ids$k.bin" <<'PY'
import sys, struct
d = open(sys.argv[1], 'rb').read(); k = int(sys.argv[2])
toks = list(struct.unpack('<%di' % (len(d) // 4), d))[:k]
open(sys.argv[3], 'wb').write(struct.pack('<%di' % len(toks), *toks))
PY
    t=$( cd "$W" && IN2_IDS="$W/ids$k.bin" IN2_DUMP_H="$W/p$k" timeout 900 "$B/q4_model" "$S1" "$REF" 1000 40 "$k" "$S2" 2>/dev/null \
        | grep -oE 'our argmax [0-9]+' | tail -1 | awk '{print $3}' )
    cp "$W/$(basename "$S2").logits.f32" "$W/logits$k.f32" 2>/dev/null || true
    printf 'k=%2d backfilled logits (trunk %s)\n' "$k" "$t"
    continue
  fi
  if cut -f1 "$W/results.tsv" | grep -qx "$k"; then
    printf 'k=%2d already done, skipping\n' "$k"
    continue
  fi
  ids=$(python3 -c "import struct,sys;d=open('$W/ids.bin','rb').read();print(len(d)//4)")
  # Checkpoint the trunk's argmax: the trunk is the slow half (it grows with the prefix) and the window can kill the
  # run right after it. Without this, a kill mid-position redoes a ~5 min trunk for nothing.
  trunkf="$W/trunk$k"
  if [ -f "$trunkf" ]; then
    trunk=$(cat "$trunkf")
  else
    # Run the trunk with $W as cwd so its full-logits dump lands there; the margin (top1-top2 of the trunk's
    # own logits) is what separates a real draft error from a coin-flip position the trunk cannot decide.
    trunk=$( cd "$W" && IN2_IDS="$W/ids.bin" IN2_DUMP_H="$W/p$k" \
            timeout 900 "$B/q4_model" "$S1" "$REF" 1000 40 "$ids" "$S2" 2>/dev/null \
            | grep -oE 'our argmax [0-9]+' | tail -1 | awk '{print $3}' )
    [ -n "$trunk" ] && printf '%s\n' "$trunk" > "$trunkf"
    cp "$W/$(basename "$S2").logits.f32" "$W/logits$k.f32" 2>/dev/null || true
  fi
  # A non-answer is NOT a rejection. The trunk run grows with prefix length and hits the inner timeout at the eighth
  # position, which was being printed as "produced no argmax" and then silently dropped from the rate -- so the sweep's
  # last row looked like a reject to a reader and like nothing at all to the arithmetic. Say TIMEOUT and stop counting.
  [ -z "$trunk" ] && { echo "k=$k trunk TIMEOUT (no argmax, not a reject) -- excluded from the rate"; timed_out=1; break; }
  tok=$(( k - 1 ))
  lastid=$(python3 -c "import struct;d=open('$W/ids.bin','rb').read();print(struct.unpack('<i',d[-4:])[0])")
  /tmp/mtp_input "$S1" "$W/p$k.streams.f32" "$lastid" "$W/cur$k" >/dev/null 2>&1
  draft=$(IN2_Q4_MTP_HEAD=1 IN2_Q4_IN="$W/cur$k.D.f32" timeout 280 "$B/q4_layer_run" "$S1" 40 2>/dev/null \
          | grep -oE 'argmax=[0-9]+' | tail -1 | cut -d= -f2)
  [ -z "$draft" ] && { echo "k=$k draft TIMEOUT (no argmax, not a reject) -- excluded from the rate"; timed_out=1; break; }
  if [ "$trunk" = "$draft" ]; then mark=ACCEPT; else mark=reject; fi
  printf '%s\t%s\t%s\t%s\n' "$k" "$trunk" "$draft" "$mark" >> "$W/results.tsv"
  printf 'k=%2d trunk=%7s draft=%7s %s\n' "$k" "$trunk" "$draft" "$mark"
  rm -f "$trunkf"
  python3 - "$W/ids.bin" "$trunk" <<'PY'
import sys, struct
p, t = sys.argv[1], int(sys.argv[2])
open(p, 'ab').write(struct.pack('<i', t))
PY
done
tot=$(wc -l < "$W/results.tsv")
if [ "$tot" -gt 0 ]; then
  acc=$(awk -F'\t' '$4=="ACCEPT"' "$W/results.tsv" | wc -l)
  sufx=""; [ "${timed_out:-0}" = "1" ] && sufx=" [sweep stopped early on a timeout: positions beyond the break were NOT tested]"
  python3 -c "print('acceptance: $acc/$tot = %.1f%% (variant D, n=$tot positions)$sufx' % (100.0*$acc/$tot))"
fi

# Top-5 diagnostic: re-draft each cached position from its stored input (the draft is deterministic) and check whether
# the trunk's token is in the draft's top five. A near-miss -- true token ranked 2nd/3rd -- is not a broken head;
# this separates "close" from "wrong" instead of letting a strict-argmax reject hide the head's quality.
# (No set-equality metric: the MTP head's tail legitimately differs from the trunk's, so exact top-five set match
# is 0 even for clean accepts and would read as a total failure.)
top5_hits=0; top5_n=0
while IFS=$'\t' read -r k trunk draft mark; do
  [ -f "$W/cur$k.D.f32" ] || continue
  top5=$(IN2_Q4_MTP_HEAD=1 IN2_Q4_IN="$W/cur$k.D.f32" timeout 280 "$B/q4_layer_run" "$S1" 40 2>/dev/null \
        | grep -oE 'MTP top5:.*' | head -1)
  top5_n=$((top5_n + 1))
  case " $top5 " in *" ${trunk}("*) top5_hits=$((top5_hits + 1)) ;; esac
done < "$W/results.tsv"
if [ "$top5_n" -gt 0 ]; then
  python3 -c "print('top5 hit: $top5_hits/$top5_n = %.1f%%' % (100.0*$top5_hits/$top5_n))"
fi

# Per-position trunk margin and a clean acceptance on confident positions (margin >= 0.5 nat).
# A strict reject on an ambiguous (coin-flip) position is not a head error: the trunk cannot decide it either.
printf 'k  trunk  draft  strict  margin\n'
conf_tot=0; conf_acc=0; amb_rej=0; seen=0
while IFS=$'\t' read -r k trunk draft mark; do
  m=""
  [ -f "$W/logits$k.f32" ] && m=$(python3 - "$W/logits$k.f32" <<'PY'
import os, sys, struct
lg = struct.unpack('<%df' % (os.path.getsize(sys.argv[1]) // 4), open(sys.argv[1], 'rb').read())
o = sorted(range(len(lg)), key=lambda i: -lg[i])[:2]
print("%.3f" % (lg[o[0]] - lg[o[1]]))
PY
)
  [ -n "$m" ] || continue
  seen=$((seen + 1))
  if awk -v m="$m" 'BEGIN{exit !(m >= 0.5)}'; then
    conf_tot=$((conf_tot + 1))
    [ "$mark" = "ACCEPT" ] && conf_acc=$((conf_acc + 1))
  else
    [ "$mark" = "reject" ] && amb_rej=$((amb_rej + 1))
  fi
  printf '%2s  %6s  %6s  %-6s  %s\n' "$k" "$trunk" "$draft" "$mark" "$m"
done < "$W/results.tsv"
[ "$seen" -gt 0 ] && python3 -c "print('confident (margin>=0.5): $conf_tot positions, $conf_acc accept -> clean acceptance %.1f%%; ambiguous rejects: $amb_rej; margins known for $seen of $tot' % (100.0*$conf_acc/$conf_tot))"
