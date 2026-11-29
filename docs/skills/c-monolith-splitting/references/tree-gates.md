# Tree gates: budget, orphans, self-containment

A split is only durable if something fails when the property is violated. These
three gates are cheap, run in seconds, and each one caught a real defect on its
first run (dead variables, hidden POSIX dependencies, a tool that had stopped
linking months earlier). Put them in one script a developer runs before commit.

Run order matters for legibility: budget, orphans, self-containment, then the
test suite. A build break is a clearer message than twenty failing asserts.

A wrapper must not skip a gate that can scope itself. Once the self-containment
check counts platform-bound TUs as "out of scope here" instead of failing them,
the wrapper can call it unconditionally on a workstation instead of carrying its
own `if termios.h exists` branch — one place decides what is in scope.

## 1. Line budget (sources and headers)

```sh
# default 160 lines per .c; headers get a looser budget but a hard include limit
MAX=${1:-160}; HMAX=${HMAX:-150}; HINC_MAX=${HINC_MAX:-8}
find src tools -name '*.c' | while read -r f; do
    n=$(wc -l < "$f"); [ "$n" -gt "$MAX" ] && echo "OVER $n $f"
done
find src tools -name '*.h' | while read -r f; do
    hn=$(wc -l < "$f"); hinc=$(grep -c '^#include' "$f")
    { [ "$hn" -gt "$HMAX" ] || [ "$hinc" -gt "$HINC_MAX" ]; } && echo "HEADER $hn/$hinc $f"
done
```

"No god headers" is two properties, not one: a header over the line budget has
become a module, and one with more than ~8 includes is the include-everything
header that makes every TU depend on everything. **The include count is the
structural rule; the line budget is a backstop** — a public API header carries
prose on purpose and will legitimately sit above the .c budget.

Allowlist vendored files explicitly, with the reason in a comment (upstream is
the truth; splitting diverges from what you must keep absorbing).

## 2. Orphans (every .c is built by something)

```sh
for f in $(find src tools -name '*.c'); do
    grep -qs -- "$f" tools/build*.sh tools/host-tests.sh CMakeLists.txt tests/ || echo "ORPHAN $f"
done
```

A tool absent from the build script still "works" until someone needs it: it is
not compiled, so nothing fails — and it has silently stopped linking. This is
the same defect as a missing build-list entry, from the other side.

## 3. Self-containment (every TU compiles alone)

```sh
. tools/flags.sh   # CFLAGS_BASE / WARN / INC — the SAME flags the build uses
CFLAGS="$CFLAGS_BASE $WARN $INC -Werror -Wno-unused-parameter"
for f in $(find src tools -name '*.c'); do
    $CC $CFLAGS -fsyntax-only "$f" || echo "NOT SELF-CONTAINED $f"
done
```

Two things this finds that nothing else does:

- **Hidden dependencies on include order.** A file using `memcpy` without
  `<string.h>`, or `clock_gettime` without a feature-test macro, compiles in the
  full build because a neighbour TU's header happened to run first. Alone, it
  fails — which is what "self-contained module" means in practice.
- **Dead variables inside kernels**, which the normal build only warns about
  because nobody builds with `-Werror`.

Skip TUs that are legitimately platform-bound (Windows-only camera code with
`windows.h`) **and print the skip count**: a gate that silently passes is worse
than no gate.

## The flag trap: `-std=c11` hides POSIX

Strict ISO mode defines `__STRICT_ANSI__`, so glibc hides `clock_gettime`,
`strtok_r`, `termios`, `ioctl` and friends. They then resolve only if some other
header defined `_POSIX_C_SOURCE` first; a per-TU build unhides the bug as
`implicit declaration of function`. Declare it once, for every TU:

```sh
# tools/flags.sh  — sourced by the build AND the checker
CFLAGS_BASE="-std=c11 -O2 -pthread -D_POSIX_C_SOURCE=200809L"
INC="-Isrc -Isrc/hw/einkdrv -Isrc/ui/gui -Itools"
WARN="-Wall -Wextra"
CFLAGS="$CFLAGS_BASE $WARN $INC"
```

A `#define _POSIX_C_SOURCE` at the top of individual .c files is the fragile
version of this: the next new file forgets it and only the per-TU gate notices.

## Oracles: what to compare after a move

Pick the strongest available, record the value *before* the edit, and re-check
after:

| oracle | how | survives what |
|---|---|---|
| byte stream on the wire | a harness with fake transport ops that hashes every (pin, byte) pair | any driver refactor |
| rendered frame hash | render a fixed input, FNV/sha the packed bytes | layout, font, dither, packing |
| artifact set | render N real inputs, sha256 each output file | whole-pipeline splits |
| service payload | run the rebuilt daemon on a scratch port, diff the JSON | daemon/config splits |

Keep the oracle as a checked-in tool, not an ad-hoc script: if the only way to
compare the menu frame was a throwaway program, the next session cannot repeat
the proof. A tiny `tools/<area>_oracle.c` that prints `hash=<value>` plus one or
two derived numbers (black %, byte count) pays for itself immediately.

**Compare against the reference implementation, not against your own earlier
session**, whenever one exists: run the vendor's own driver/binary on the same
input and same measurement setup. That is what turns "ours looks worse" into a
number.

**A hash needs its program and its inputs, or it is not an oracle.** A value
recorded in an earlier session and a fresh oracle's value will disagree even when
the code is identical, because the fixture changed. When you inherit a bare hash,
do not "fix" the code to match it — build the same oracle program against the
pre-split tree and compare like with like:

```sh
rm -rf /tmp/headtree && mkdir -p /tmp/headtree
git archive HEAD | tar -x -C /tmp/headtree
cp tools/gui_oracle.c /tmp/headtree/tools/     # same program on both sides
(cd /tmp/headtree && gcc $FLAGS -o /tmp/o_head tools/gui_oracle.c <sources>)
gcc $FLAGS -o /tmp/o_work tools/gui_oracle.c <sources>
/tmp/o_head; /tmp/o_work      # equal => the move changed nothing
```

Then write the value into the oracle's own header comment together with the
inputs that produced it (item count, selection, status), so the next session does
not repeat the confusion.

## Verifying a constant table against a reference

When a behaviour debate hinges on a table (waveform LUT, font, CRC polynomial),
extract both sides as token lists and diff index by index, instead of eyeballing
hex rows:

```python
ref = re.findall(r'0x([0-9A-Fa-f]{2})', reference_source[ref_start:ref_end])
ours = re.findall(r'0x([0-9A-Fa-f]{2})', our_header[ours_start:ours_end])
for i, (a, b) in enumerate(zip(ref, ours)):
    if a.lower() != b.lower():
        print(i, a, b)
```

Caveat that costs an hour: **the reference array usually continues past the
table into the register sequence** that writes it (command bytes then values). A
token-count mismatch (272 vs 216) therefore looks like a data difference when
the first 216 are byte-identical. Compare the first N, then inspect what the
remainder actually is before concluding anything.

## Stale artifacts defeat every oracle

Delete the target binary before building, require the build's own success for
that target, and only then measure. A link failure leaves the previous binary in
place and the oracle compares the old build against itself — a full "9/9
identical" pass against a binary that was never rebuilt.
