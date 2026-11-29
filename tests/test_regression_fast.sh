#!/bin/bash
# Simple sequential regression — 3 prompts, ours vs llama.cpp.
#
# This script hardcoded /home/wubu/wubuwizard, which does not exist on this machine, so its only output was
# "cd: No such file or directory" -- a gate that fails for a path reason and says nothing about the work is worse
# than no gate. Root now resolves from the script's own location, and every prerequisite is named before anything runs.
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${WUBU_REGRESSION_MODEL:-/home/wubu/models/Qwen3.6-35B-A3B-UD-IQ2_M.gguf}"
LLAMA="${WUBU_LLAMA_CLI:-/home/wubu/llama.cpp/build/bin/llama-cli}"
OURS="$ROOT/infer_text"

missing=0
for p in "$MODEL" "$LLAMA" "$OURS"; do
    if [ ! -e "$p" ]; then echo "PREREQ MISSING: $p" >&2; missing=1; fi
done
if [ "$missing" -ne 0 ]; then
    echo "test_regression_fast: prerequisites absent, nothing was measured (exit 2)" >&2
    exit 2
fi
cd "$ROOT"

echo "=== Quick Regression (3 prompts) ==="
PASS=0; TOTAL=0

for prompt in "Hello world" "The capital of France is" "2+2="; do
    TOTAL=$((TOTAL + 1))
    echo "--- [$TOTAL] \"$prompt\" ---"
    
    # Our engine — GPU, 4 tokens, 30s timeout
    OUR=$(timeout 30 ./infer_text "$MODEL" "$prompt" 4 20 2>/dev/null | grep "Top-5" | head -1)
    echo "  Ours: ${OUR:-TIMEOUT}"
    
    # llama — 4 tokens, 60s timeout
    LLM=$(timeout 60 bash -c 'echo -n "$1" | '"$LLAMA"' -m "$MODEL" -n 4 -t 24 --temp 1.0 --top-k 20 --top-p 0.95 --no-display-prompt 2>/dev/null' _ "$prompt" | tr -s '\n' ' ' | grep -oP '[A-Za-z].*?(?=\[|$)' | head -1)
    echo "  llama: ${LLM:-TIMEOUT}"
    
    [ -n "$OUR" ] && PASS=$((PASS + 1)) && echo "  ✅" || echo "  ❌"
    echo ""
done

echo "=== Result: $PASS/$TOTAL producing output ==="
[ $PASS -gt 0 ] && echo "PASS" || { echo "FAIL"; exit 1; }
