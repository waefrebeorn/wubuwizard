# Gate-wiring recipe (wubuwizard C11 engine)

Topical depth for turning an implemented, tested technique into a named gate in both
build files. Adapt paths to the repo being worked on.

## 1. Inventory the real gap

```bash
cd C:/path/to/wubuwizard
echo -n "test sources: "; ls tools/test_*.c | wc -l
echo -n "gates (union): "
{ grep -oE '^test_[a-zA-Z0-9_]+:' Makefile; \
  grep -oE '^test_[a-zA-Z0-9_]+:' Makefile.win; } | tr -d ':' | sort -u | wc -l
```

Do not subtract one count from the other and call the difference "missing gates". Many test
sources are diagnostics, and a target may live in only one build file. Pick a named technique
by reviewing its test assertions, not by position in a list.

## 2. Discover link dependencies by compiling once by hand

Use the repo's Windows CFLAGS from `Makefile.win`:

```bash
gcc -O2 -std=c11 -I include -I include/win32 -DWUBU_BUILD_WIN -include wubu_win.h \
  tools/test_<technique>.c src/<owning_module>.c \
  -o "$TMPDIR/test_<technique>.exe" -lm 2>&1 | head -40
```

Undefined references in the linker output are the modules the gate must include. Add them
to the command until it links, then run the binary and record its exact output. Build into
`$TMPDIR` or the repo — not the MSYS virtual `/tmp`, which cannot execute `.exe` files.

## 3. Add the same gate to both build files

Direct source dependencies avoid the differing implicit object rules (`Makefile.win` has
`src/%.o: src/%.c`; the Linux `Makefile` may not).

When the technique lands as a **new module**, also add its object to `CORE_OBJ` in every
build file so it ships with the engine rather than only with the test. The Linux Makefile
needs an explicit `src/<module>.o: src/<module>.c include/<module>.h` recipe; Makefile.win
already has the pattern rule. Compile the object through each Makefile, not just the gate.

```make
test_<technique>: tools/test_<technique>.c src/<owning_module>.c src/<dep1>.c
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)
```

Windows variant uses the repo's link libraries:

```make
test_<technique>: tools/test_<technique>.c src/<owning_module>.c src/<dep1>.c
	$(CC) $(CFLAGS) -o $@ $^ -lws2_32 -ladvapi32 -lkernel32 -luser32 -fopenmp -lm -static
```

Keep the two targets adjacent to related gates so the build file stays navigable.

## 4. Verify through the build entrypoint

On Windows hosts `make` may be absent while `mingw32-make` is installed. Locate it with
`Get-Command mingw32-make` in PowerShell, then:

```bash
MK="/c/path/to/mingw64/bin/mingw32-make.exe"
"$MK" -f Makefile.win test_<technique>
./test_<technique>.exe; echo "exit=$?"
```

Judge the gate by the binary's exit code and its printed measurements, not by the absence
of compiler errors. Check `git diff --stat` after editing Makefiles: a whole-file diff means
the CRLF endings were flattened, not that the gate changed.

## 5. Record evidence

For numbered EG gaps, `docs/ENGINE-GAP-REGISTER.md` is authoritative: write a short evidence
paragraph with the exact gate command, measured numbers and exit code immediately above the
gap's row, then flip its status to DONE in the same edit. Use `docs/WORKLIST.md` for evidence
that does not belong to an EG row. Commit as `ship EG-N: <mechanism>` and push once the
previous tip is on the remote.
