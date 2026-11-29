#!/bin/sh
# dup-scan.sh — duplicated code blocks, so "do not double code" is a gate and not a
# convention. Shell + awk on purpose: no Python in a build path, no dependencies.
#
# WHY IT EXISTS: line budget, orphan and self-containment gates all passed while the
# same CHECK macro sat in 21 test files and a shape helper was written three times
# inside one module. Copies are invisible to a reader and expensive to a
# context-window model, so they need a counter.
#
# HOW: every window of N consecutive meaningful lines becomes one line of text; the
# windows are counted; anything appearing twice is a duplicate. Comments and
# brace-only lines are dropped first, so formatting differences neither hide a copy
# nor invent one.
#
# KEY DETAIL: count by the window text ONLY. Emitting "window<TAB>file" and counting
# whole lines counts (window,file) pairs, which never repeat across files — the scan
# then reports 1 where the tree has 27. Key on field 1, keep the file as payload so
# the report can name the sharers.
#
# Usage: dup-scan.sh [root] [window]      DUP_BUDGET=12 by default
#   exit 0 under budget, 1 over it. Tuning: window 6 lines over src/ tools/ tests/
#   catches macros, fixtures and helpers; window 3 floods on two-line guards.
set -u

root=${1:-.}
win=${2:-6}
budget=${DUP_BUDGET:-12}

list=$(mktemp) || exit 1
groups=$(mktemp) || exit 2
trap 'rm -f "$list" "$groups"' EXIT INT TERM

find "$root/src" "$root/tools" "$root/tests" -name '*.c' -type f 2>/dev/null | sort |
while read -r f; do
    # Accumulate the file's meaningful lines, then emit windows from the array.
    # A ring buffer indexed with NR % n looks tidier and gets the order wrong.
    awk -v file="$f" -v n="$win" '
        {
            line = $0
            sub(/\/\/.*$/, "", line)
            if (line ~ /^[ \t]*\/\*.*\*\/[ \t]*$/) next    # one-line block comment
            if (line ~ /^[ \t]*\*/) next                   # inside a block comment
            gsub(/[ \t]+/, " ", line)
            sub(/^ /, "", line)
            sub(/ $/, "", line)
            if (line == "" || line == "{" || line == "}" || line == "};") next
            if (length(line) < 8) next
            k++; body[k] = line
        }
        END {
            for (i = 1; i + n - 1 <= k; ++i) {
                w = ""
                for (j = 0; j < n; ++j) w = w body[i + j] "|"
                print w "\t" file
            }
        }' "$f"
done >"$list"

total=$(grep -c '' "$list" 2>/dev/null || echo 0)
cut -f1 "$list" | sort | uniq -c | awk '$1 > 1' >"$groups"
dups=$(grep -c '' "$groups" 2>/dev/null || echo 0)
printf 'duplicate blocks: %s  windows: %s  window: %s lines  budget: %s\n' \
    "$dups" "$total" "$win" "$budget"

sort -rn "$groups" | head -6 | while read -r count window; do
    files=$(grep -F "$window	" "$list" | cut -f2 | sort -u | sed 's|.*/||' | tr '\n' ' ')
    printf '  %sx %s :: %s\n' "$count" "$files" "$(printf '%s' "$window" | cut -c1-64 | tr '|' ' ')"
done

if [ "$dups" -gt "$budget" ]; then
    echo "DUP-SCAN FAIL: $dups duplicated blocks over budget $budget"
    exit 1
fi
exit 0
