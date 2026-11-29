---
name: c-monolith-splitting
description: "Split C monoliths into TUs with output-identity proof."
version: 1.0.0
author: Hermes Agent
license: MIT
platforms: [windows, linux, macos]
metadata:
  hermes:
    tags: [c, c11, refactor, splitting, translation-units, verification, oracle]
    category: software-development
    related_skills: [eink-panel-visual-qa, windows-c-port, requesting-code-review]
---

# Splitting a C monolith into single-responsibility TUs

## When to Use

Use when a C/C11 file has grown past roughly 150 lines and mixes more than one
responsibility (parsing with I/O, policy with hardware, container handling with
payload handling), when asked to "split all the monoliths", or before adding a
feature to an oversized file — the split is what makes the new logic testable on
the host instead of on the device.

A split is done when the new files exist, the build is clean, and the program's
OUTPUT is provably unchanged. "It looks cleaner" is not a split, and reading the
diff is not proof.

Conventions these splits must keep (this user's standing rules): C11 only,
opaque structs, minimal includes, no god headers, one responsibility per
file, and reuse existing modules instead of copying their logic into the new
file. A split that duplicates a helper has made the tree worse.

## Procedure

1. **Pick the target by real line count — including the vendored ones.**
   `find src tools -name '*.c' | xargs wc -l | sort -rn | head -14`. Earlier
audits go stale fast — re-run it, because a file you split last session may
still be listed and a vendored file may now be on top.

   **An allowlist entry is a claim to re-test, not an exemption.** A vendored
decoder sat at 348 lines on the reasoning "splitting it diverges from the source",
and split cleanly along seams the RFC itself draws (bit reader, Huffman, block,
driver, wrapper) with decode output proven identical over a corpus — the exemption
was hiding a file that *could* be small, not one that had to be large. Keep a file
whole only when the split would have to *rewrite* logic rather than move it, and say
which it is when you leave one unsplit.

2. **Find the seam along a failure mode, not along "first 100 lines".** Good
seams have been: container vs pixel pipeline (a malformed file vs a bad
stream), option parsing vs panel session vs main, daemon policy/config vs
thread and panel ownership. A seam is right when each side can be described in
one sentence and neither needs the other's includes.

3. **Move the entry point's job out of `main`.** Argument parsing, registry or
config mapping, and anything with branches belongs in its own TU. The payoff is
not aesthetics: `main` was the reason the mapping could not be tested without a
device.

4. **Use a private `*_internal.h` for a two-file seam.** Declare the seam type
and the two or three functions that cross it; include it only from the files on
either side. Never widen a public header to make a split compile.

5. **Rebuild and prove identity before committing.** Choose the strongest
oracle available (see below), record the before values, delete the old binary,
rebuild, and compare.

6. **Write the host test the split just made possible.** Extracting a TU that
links without the panel, socket or RTOS is the entire point; a new host suite
covering it is the deliverable that stops the logic regressing. Add it to the
harness in the same commit.

7. **Make the tree prove it, not the diff.** Three gates catch what a split
   quietly breaks, and all three are cheap: no source over the line budget, every
   `.c` referenced by some build script, and **every TU compiling alone** with
   the build's own flags (`-Wall -Wextra -Werror -fsyntax-only`). That last one
   is the real test of "self-contained": an all-in-one build happily compiles a
   file that forgot `#include <string.h>` because a neighbour included it first.
   Keep one flag file sourced by both the build and the checker — a checker with
   different flags than the build has tested something else. Recipes, the flag
   trap (`-std=c11` hides POSIX declarations), and the gate scripts:
   `references/tree-gates.md`.

   A fourth gate catches what motivated the splits in the first place: **the same
   block written twice**. Normalise lines (drop comments and brace-only lines), join
   N consecutive ones into a window, and count by the window text *only* — keying on
   `file + window` makes every cross-file copy invisible and reports 1 instead of 27.
   It finds the copied test macro, the pasted fixture and the third hand-rolled
   version of a shape helper. `scripts/dup-scan.sh` is that gate (shell + awk, no
   Python in the build path, `DUP_BUDGET` env var).

8. **Commit the numbers.** Line counts before/after per file, the oracle values,
and the host-suite result. Do not narrate the edit.

## Oracles, strongest first

- **Byte-identical artifact of the real workload**: render N frames/samples and
  compare hashes before and after. Best because it exercises the whole tree.
- **Corpus oracle for a decoder or serializer**: let the *reference implementation*
  write the inputs (zlib compresses, PIL saves the PNG), decode each with the code
  under test, and diff a per-case line — `rc`, produced length, hash — **including
  the error codes for malformed inputs**. Identity on the happy path plus unchanged
  refusals is what proves a decoder split; a fixture you typed by hand proves only
  that your fixture round-trips, and hand-written stream bytes are wrong often enough
  to have failed this way once. Recipes for both: `references/identity-oracles.md`.
- **Identical service response**: run the rebuilt daemon/binary against its real
  config on a scratch port and diff the JSON/status payload it returns.
- **Existing test suite**, if it already covers the moved code end to end.
- Weakest: "it compiles". Never commit a split on this.

A hash is only an oracle together with its program and its inputs. A reference
value inherited from an earlier session (a bare `fd7d41e2…` with no fixture
recorded) cannot distinguish a regression from a different input set; rebuild the
same oracle program against `git archive HEAD | tar -x -C /tmp/headtree` and
compare the two builds on identical arguments. Record the new value *with* its
inputs in the oracle's own header comment.

## Pitfalls that cost real time

- **A failed build leaves the old binary, and every later measurement silently
  repeats the previous result.** `test -x build/x` passes either way. Delete the
  binary before building (`rm -f build/x`), then require it to exist AND check
  the build's exit status **for that target** — a script building ten targets
  returns 1 while the earlier ones are already fresh, so a from-scratch
  "9/9 identical" pass can be the old build compared against itself. Four
  "different" measurements once turned out to be the same stale binary.

- **Editing build lists by substring replace mangles paths.** Replacing
  `png_decode.c` inside `src/apps/gallery/png_decode.c` yields
  `src/apps/gallery/png_chunk.c png_decode.c` — a bare filename that the
  compiler rejects with `No such file or directory`. Replace the full path
  token, then `grep -o '<newfile> [^ ]*'` every build script and CMake file to
  confirm the result.

- **Adding a dep to a test harness that already links it as a shared core**
  fails to link with `multiple definition of <symbol>`. Check whether the TUs
  are already in `CORE` before listing them again per target.

- **Scripted edits corrupt C string literals.** Writing source through a
  shell/python heredoc turns `printf("failed\n")` into a literal newline inside
  the quotes, and the error is `missing terminating " character`. Use the
  `write_file`/`patch` tools for C, or build the escape explicitly
  (`chr(92)+'n'`), never `\n` inside a heredoc body.

- **A tool that is not in the build script is not covered by `rc=0`.** `badapple`
  compiled ad hoc for sessions and was absent from `build-device.sh`; the device
  build stayed green while the file had undefined symbols in it. After splitting
  a tool, grep the build script for its name and add a target if it is missing —
  `ls -l build/<tool>` and `nm build/<tool> | grep <symbol>` are the check, not
  the exit status.

- **The same unit listed per target drifts.** A new TU was added to the shared
  `CORE` list but not to two targets that spelled the same sources out again; the
  host suites passed and the device link failed on the missing symbol. One
  variable per unit (`DRV="..."`, used by every target that needs it) removes the
  class; when you must add a TU, replace the whole unit block with the variable in
  the same edit.

- **A dead convenience layer usually sits next to three hand-rolled copies.**
  The tidy "do the whole pipeline" helper had no callers outside its own test
  while two real callers each re-implemented the same create/dither/pack/free
  sequence. The fix is to route the real callers through the helper (and let it
  own the scratch for the object's lifetime) — but only after proving the bytes
  are unchanged with the frame or stream oracle, because the two implementations
  can differ in mode, threshold or baseline without looking different in code.
  Deleting the helper and keeping the copies is the wrong direction: it makes the
  duplication permanent.

- **Test the guard before trusting it.** A size check written after the write
  is not a check: `pack_bits()`-style APIs that take no capacity will have
  overflowed already. Write the short-buffer test first, watch it fail, then
  move the check ahead of the call.

- **`argc` must equal the argv array length, `argv[0]` included.** A parser test
  passing `argc = 13` for a 15-element array silently drops the last two
  arguments, which then reads exactly like a parser bug ("labels after `--` are
  ignored"). Count the elements, and put the count in a comment next to the call
  (`/* program name + 14 args */`) so the next edit keeps them in step.

- **Clamping hides flags in a combined test.** `-s 3` followed by two labels
  ends with `selected` clamped to `count - 1`, so a test that both passes `-s 3`
  and shortens the label list must supply enough labels for 3 to survive — or
  split the clamp into its own case. Same class of bug as the `argc` one: the
  assertion is right, the fixture is wrong.

- **Delete-then-write when a tool refuses to overwrite a file you read with
  pagination.** `rm` the file and create it fresh rather than looping on a
  stale-write guard.

- **A split is the code review you did not schedule — fix what it exposes.** A
  file cut down to one job becomes short enough to actually read, and that is
  where the bugs surface. Three shapes seen in one pass: a setter that refused an
  out-of-range index and left the old selection in place, so the caller then acted
  on the stale value (`GET /app/999` launched whatever row happened to be
  selected, holding a lock for 22 s); a line parser that truncated an over-long
  line and decoded the fragment, inventing a plausible-but-wrong value; and a
  file-format header field that was read but never validated (`compression`,
  `filter`). Rule: fix the defect and pin it with a test in the same commit —
  "byte-identical output" is not a reason to preserve a wrong branch, and the
  identity proof still holds for every case the bug did not touch. Two corollaries
  worth their own check: a refusal-setter (`menu_select` clamps) must be bounded
  by the caller before it acts, and a protocol parser must drop an over-long
  message whole rather than decode a prefix.

- **Hand-copied build commands rot faster than anything else in a repo.** An
  install script that prints `gcc <30 sources>` keeps naming files that were split
  away, so the operator's first move after a refactor is a compile error.
  Replace such a line with a call to the one build script
  (`./tools/build-device.sh build`) rather than updating the copy.

- **Consolidate a per-file test harness before splitting more tests.** Twenty-one
  suites each carried their own `CHECK` macro, a failures counter and an ALL PASS
  tail; they had drifted (`FAIL: %s (line %d)` to stderr in some, plain stdout in
  others), and one 618-byte PNG fixture was pasted into two of them, so editing one
  copy would have left the suites testing different images. One header with
  `CHECK`/`CHECK_INT`/`CHECK_STR` plus `TEST_END(name)` and `file:line` in every
  message removed all of it in one pass. Do not harvest those macros with a regex
  over the whole file: multi-line bodies leave continuation fragments (`do {`,
  `if (!(cond)) {`) and a suite's own bespoke macro disappears with them, which
  reads as `expected identifier or '(' before 'do'`. Rewrite only the region between
  the last `#include` and the first declaration, keep every `#define` the suite
  actually uses, and compile immediately.

- **Splitting must not copy helpers.** If both sides need the routine, it is a
  third module or a private header — not two copies. Reuse the existing house
  module (the codebase usually already has one) rather than vendoring a second
  implementation.
