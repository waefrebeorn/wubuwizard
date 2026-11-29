# The KV tier at long context: two ceilings, and which one actually binds

Long-context work fails on whichever ceiling is lower — memory or time — and they are set by different code. Price both
before optimising either, and quote the compressed *and* uncompressed figures in the same table so it is visible which
one is the constraint.

## The memory ceiling: size per visit, then fit the slope

A model whose layers alternate full and windowed attention does not store a full-length row per visit. Count the visits
and size each one by its own rule — full visits grow with context, sliding visits never exceed the window:

    rows[v] = (v < n_layer && (v % rb) == (rb - 1)) ? ctx : min(swa, ctx)      // rb = attention-residual block

Measured on 48 layers / 72 visits / 8 full + 64 sliding at window 1024, 6-bit KV:

    ctx=1024   8 x 1024  + 64 x 1024 = 108.6 MB
    ctx=8192   8 x 8192  + 64 x 1024 = 193.0 MB
    ctx=65536  8 x 65536 + 64 x 1024 = 868.5 MB

Two points give the whole curve, because the full visits make it exactly linear — here **12.06 KB per token**. Take the
slope from two large contexts rather than from ctx=1024, where the sliding term dominates and flattens the fit. Then
add the model bytes and compare against the machine:

    ctx        KV (6-bit)   + model 7.9 GB   fits 16 GB
    131072       1.60 GB         9.50 GB    yes
    524288       6.13 GB        14.03 GB    yes
    1048576     12.16 GB        20.06 GB    NO

So the ceiling is *between* those points, and it is worth saying so with the arithmetic visible. A 4-bit tier may land
just under the limit and still be unusable because 4-bit is below the fidelity floor — check both before proposing it.

## The time ceiling: a decode-on-read tier makes prefill quadratic

A compressed KV tier that decompresses on every touch is correct for **decode** (one query, N keys, O(N) decodes per
token) and fatal for **prefill**, where attention touches every key once per query: decodes become
`n_visit x N(N+1)/2 x 2`, i.e. O(N^2), where the uncompressed path costs nothing extra.

Establish the exponent with two prefixes, not one. Per-token cost that doubles when the prefix doubles means cost is
linear in N per token and therefore quadratic overall:

    N= 60   f32 0.117 s/tok   compressed 0.479 s/tok   excess 0.362   excess/N 0.00603
    N=120   f32 0.110 s/tok   compressed 0.827 s/tok   excess 0.717   excess/N 0.00597

`excess/N` constant to within 1 % gives a model with no free parameters — `excess = 0.00597 x N s/token` — which then
projects any context:

    ctx        compressed as-is   chunked mirror (512)   uncompressed baseline
    8192            55.7 h               3.5 h                 0.3 h
    65536         3563   h              27.8 h                 2.0 h
    262144       57016   h             111.4 h                 8.0 h

**Read the last column before doing any compression work.** If the uncompressed path already costs hours, the tier is not
what stands between this box and long context — throughput is, and a KV or cache change cannot close it. Report it that
way rather than shipping a 500x improvement to a number that was never the constraint.

## What a compressed tier needs before it can serve prefill

- **Decode each old row once per chunk, not once per query.** Chunked prefill with a chunk of C reduces decodes from
  `N^2/2` to `N x (N/C)` per visit — ~256x at C=512 — and the f32 mirror only has to hold one chunk
  (`C x row_dim x 4 B x 2 x n_visit`; 300 MB at C=512 for 72 visits).
- **Treat the tier as decode-only until that exists**, in the flags' documentation and in any number quoted from it.
  A rate measured on a 49-token prompt is nowhere near the asymptotic regime and overstates long-context performance by
  orders of magnitude — that is how a "35 hour" estimate turned out to be two orders low.
- **Check a per-row encode optimisation against the row's whole cost before building it.** Replacing a linear
  centroid scan with a bisection (64 comparisons to 6) measured **3 % slower** end to end: the scan is noise beside the
  1024-point Hadamard and the quantise pass, and bisection adds branch mispredicts. Fewer operations is not a speedup
  unless it is measured inside the loop that owns the time.

## Harness notes for long-context A/B

- Feed a long prompt from a file, and **check the mode flag**: a text-file env var that is only read in `--text` mode is
  silently ignored otherwise, so the run encodes `argv[3]` and reports `prefix 2` while looking healthy. Echo the
  engine's own `prefix N` on every run and refuse to compare two runs whose prefixes differ.
- Compare at the *same* prefix. Two rates taken at different prompt lengths are different experiments, and a change that
  looks like a win can be a length artefact.
- Keep an uncompressed arm in every long-context measurement. It is the only way to tell a compression regression from a
  throughput wall, and it costs one extra run.
