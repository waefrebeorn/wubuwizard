# Bisecting a C forward port against a numpy reference

Use when you re-implement a reference `forward()` (attention + FFN + norm + rope + ctx) in C and
want it to come out corr ~1.0 against the numpy version on the same inputs, not just token-close.
This is the fastest path when your C layer output matches on one row and diverges on the others.

## Method: dump the C operator output and compare it to that *same* numpy operator

Do not diff the final output and guess. At the first divergent stage, emit from C and recompute in
numpy, per RESOLUTION DIMENSION:

1. per-slot `x` after each layer  (8 slots when your arch is 1-anchor + N block rows)
2. per-slot `q`/`k`/`v`, **after** norm and rope
3. the raw attention logits per head `(B, NH, TotalKeys)`
4. the attention output `o` **before** the output projection, per head
5. `o` after the output projection

Compare corr per slot AND per head. This tells you the exact operator that diverges. The load-bearing
sequence rule: **verify a stage's INPUT is corr 1.0 before suspecting the stage.** If q,k are corr 1.0
but the softmax-weighted `o` is corr 0.5, the bug is the softmax/`o` accumulation or the K/V assembly,
not q/k production.

Keep the reference inputs themselves to the SAME resolution the reference used. If the numpy reference
built `taps` as `[4, T, 2304]`, a bare `np.stack` of four row vectors gives `[4, 2304]` and tensordot
decomposes on the wrong axis — verify the tensor SHAPE you feed the numpy operator, not just its data.

## Signatures: bit-identical inputs, one row right, the rest wrong

If `x0` is bit-identical (corr 1.0, max|d| 0) and the per-row math is symmetric, and yet the dominant
row (e.g. the anchor) is near-exact while the others are ~0.2-0.9, the defect is a SHARED memory/index/
type bug — not the per-row code. Two concrete classes, both seen as head/slot-specific
DECORRELATION that looks like an arithmetic error:

- **Hardcoded stride against a runtime-packed buffer.** If a tap/ctx buffer is packed at stride `T`
  read from the file, every read site must use `T`, never a constant that equalled the initial
  assumption. A hardcoded `(t*4+c)` while `T==1` reads UNINITIALIZED memory for every t>0. Because only
  the rows whose softmax is dominated by that garbage differ, the failure is per-head, not global —
  easy to misread as wrong attention maths.
- **Helper `float*` output into a `double[HD]` buffer via a `(float*)` cast.** An rms/norm helper whose
  last arg is `float *out` writes f32 bytes; pointing it at a `double` array and later reading it as
  double silently reinterprets every f32 as half a double (rms 2 -> 115k). Match the buffer type to the
  helper's declared output exactly; do not cast a wider storage and read it back as its own type.

## Always rebuild and re-run the probe with the source

Keep `gcc` + the comparison in ONE script invoked per iteration. A probe left over from a pre-fix build
reports the old numbers and convinces you the fix did nothing; the moments the comparison flipped to
corr 1.0 were the runs that re-compiled the current source first. If numbers cannot flip without a
rebuild, the script must rebuild.
