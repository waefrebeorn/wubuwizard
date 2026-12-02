#!/usr/bin/env bash
# mapsprobe.sh - is the model file (or anything else) being mapped more than once?
# The engine reserves ~270 MB of address space per prefill token and mallopt makes NO difference, so the growth is not
# malloc/free from glibc's heap: something maps address space directly and never unmaps it. This counts it over a run.
# Portable awk hex (mawk has no strtonum).
set -u
BIN=${BIN:-./gen_fast}
N=${1:-512}
P=$(python3 -c "print(' '.join(['371 151451 149879']*$(( (N+2)/3 ))))")
IN2_KV_POS=$N $BIN 1 $P > /tmp/mp_$N.log 2>&1 &
pid=$!
for t in 1 1 2 4 8 16; do
    sleep $t
    kill -0 $pid 2>/dev/null || break
    awk '
      function h(s,  i,c,v){ v=0; for(i=1;i<=length(s);i++){ c=index("0123456789abcdef", tolower(substr(s,i,1))); if(c==0) return v; v=v*16+(c-1) } return v }
      { split($1,a,"-"); sz=h(a[2])-h(a[1]); tot+=sz; n++;
        if ($0 ~ /gguf|inkling-2-mini/) { msz+=sz; mn++ } }
      END { printf "total_maps=%d (%.0f MB)  model_maps=%d (%.0f MB)\n", n, tot/1048576, mn, msz/1048576 }
    ' /proc/$pid/maps 2>/dev/null
done
wait $pid 2>/dev/null
echo "run rc=$?"
