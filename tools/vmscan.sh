#!/usr/bin/env bash
# vmscan.sh - how does the engine's address-space reservation scale with prompt length?
# VmPeak (not RSS) is what the cgroup OOM killer and overcommit see, and a 3840-token prefill died at 824 GB of it.
set -u
BIN=${BIN:-./gen_fast}
for n in 128 256 512 1024 2048 3072; do
    P=$(python3 -c "print(' '.join(['371 151451 149879']*$(( (n+2)/3 ))))")
    IN2_KV_POS=$n $BIN 1 $P > /tmp/vm_$n.log 2>&1 &
    pid=$!
    peak=0; rss=0
    while kill -0 $pid 2>/dev/null; do
        read -r v r < <(awk '/VmPeak/{v=$2} /VmRSS/{r=$2} END{print v, r}' /proc/$pid/status 2>/dev/null)
        [ -n "${v:-}" ] && [ "$v" -gt "$peak" ] 2>/dev/null && peak=$v
        [ -n "${r:-}" ] && [ "$r" -gt "$rss" ] 2>/dev/null && rss=$r
        sleep 0.2
    done
    wait $pid; rc=$?
    kv=$(grep -oE '= [0-9.]+ MB' /tmp/vm_$n.log | tail -1)
    printf "n=%-5s rc=%d VmPeak=%8.2f GB VmRSS=%6.2f GB %s\n" "$n" "$rc" \
        "$(awk -v k=$peak 'BEGIN{print k/1048576}')" "$(awk -v k=$rss 'BEGIN{print k/1048576}')" "$kv"
done
