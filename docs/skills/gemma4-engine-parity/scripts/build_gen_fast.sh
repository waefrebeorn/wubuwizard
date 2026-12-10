#!/usr/bin/env bash
# Pointer only (REORG item 4): the canonical build script is
# tools/build_gen_fast.sh at the repo root. This copy previously drifted
# (pre-REORG src/ paths, -O2) and no longer matched the engine tree.
# Kept so SKILL.md references to scripts/build_gen_fast.sh keep working.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../../.." && pwd)"
exec bash "$ROOT/tools/build_gen_fast.sh" "$@"
