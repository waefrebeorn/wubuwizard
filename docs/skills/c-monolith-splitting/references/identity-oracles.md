# Identity oracles: proving a refactor changed no output

A split, a dedup or a signature change is only finished when the program's output is
provably the same. Two harnesses do almost all of that work. Both are throwaway —
keep them in a scratch directory and record their values in the commit message, or
add the corpus as a permanent suite (preferred, see the last section).

## 1. Golden hash harness (drawing, layout, transforms)

When the code has an opaque API and no natural file output, hash the artifact for a
**list of cases** and diff the list.

```c
/* hash every shape this module can draw, so a refactor is checked for pixel
 * identity instead of "the tests still pass" */
static canvas *fresh(void)
{
    canvas *c = canvas_create(120, 90);
    canvas_clear(c, 0);      /* black bed */
    canvas_set_pen(c, 255);  /* so a drawn pixel is a change */
    return c;
}
static void case_report(const char *name, void (*draw)(canvas *))
{
    canvas *c = fresh();
    draw(c);
    printf("%-22s %08x\n", name, (unsigned)wubu_crc32(canvas_data(c),
                                                  canvas_width(c) * canvas_height(c)));
    canvas_free(c);
}
```

Case list — the boundaries, not the pretty shapes: radius 0, radius 3, radius 9, a
border thicker than the radius, `t = 0`, a shape clipped by the canvas edge, an
oversized radius, an odd width, plus one ordinary case per entry point. Eleven cases
cost nothing and cover every branch that the dedup will merge.

Run it three times: before any edit, after the in-place change, and after the file
split. All three outputs must be byte-identical, and the commit carries them.

**Pitfall that makes the whole harness useless silently:** if the pen equals the
cleared background, every case hashes to the same value and "11/11 identical" is a
comparison of nothing. Check the *before* file has distinct hashes per case before
trusting a single diff line. (Seen: eleven lines all `be70383f` because a black pen
drew on a black canvas.)

## 2. Corpus oracle (decoders, parsers, serializers)

Let the **reference implementation** write the inputs; never type stream bytes by hand.

```python
# generator (python is fine here: verification only, never shipped)
streams = [(name, zlib.compress(payload, level)) for name, payload, level in CASES]
out = struct.pack("<I", len(streams))
for s in streams:
    out += struct.pack("<I", len(s)) + s          # u32 length prefix, then bytes
```

Cases worth generating: empty, one byte, text, random, runs of one value, mixed
alphabet, a 20 KB synthetic block, each at levels 0/1/6/9 — that reaches stored,
fixed-Huffman and dynamic-Huffman blocks, which is where a decoder's seams are. Then
append the **malformed** ones: truncated, one bad trailing byte, empty input, a
short header, a wrong method byte.

The C side prints one line per case and nothing else, so `diff` is the assertion:

```
z00 rc=0 out=500 used=512 crc=1a2b3c4d
...
bad truncated  rc=0 out=500
bad bad_adler  rc=0 out=500
total fffffc1f
```

The `rc` column is the half that proves a split did not quietly turn an error into a
success. Fold the codes into a `total` line so a single hash covers the whole run and
"identical" is one comparison.

Include one input with *no* wrapper (a raw DEFLATE body against the zlib entry point)
to pin down what each entry point refuses.

## 3. Make it permanent

A throwaway corpus proves today's split; it does not stop the next change. Add the
small cases (a few hundred bytes total) as a host suite: one embedded stream per block
type, the refusal cases with their expected codes, and known values for the checksum
the wrapper is supposed to compute. That suite is also how a real defect surfaces —
the corpus run showed a truncated stream decoding happily because the trailer was
never verified, which only became a rule once a test stated the expectation.
