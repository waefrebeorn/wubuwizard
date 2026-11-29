# Per-shape test harness (the WuBuMM pattern) — for any GEMM/kernel

Single-shape cosine checks miss real bugs. A kernel can be exact at one shape and silently wrong at others.
Both bugs found on 2026-11-28 were invisible to a one-shape check.

## The recipe

1. **Double-precision reference**, computed on the host from the SAME values the GPU sees (convert f16 → f32
   exactly before the reference dot; never compare against a differently-rounded path).
2. **Per-case PASS/FAIL line**, not one aggregate verdict:
   `cos=%.9f  max|abs diff|=%.3e` plus a threshold, per path (grouped AND per-op) so they can be compared.
3. **POISON check.** Fill the output with a sentinel (e.g. `12345.0f`) before the call and count elements still
   equal to it afterwards. Non-zero = an unwritten region, which a cosine can hide. This is the single most
   valuable check: it catches bounds/tiling bugs directly.
4. **Bounds-heavy shape list, deliberately awkward:**
   - M ∈ {1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65} (prime, tile−1, tile, tile+1)
   - K, N at both tiny and engine sizes (16/32/1536/3072/2304)
   - mixed-width groups so per-op offsets and `ldc` changes are exercised
5. **Minimal reproducer with identity weights.** W = identity ⇒ expected Y[m][o] == X[m][o] exactly. Print both
   matrices. The failure MODE (transposed / row 0 only / tail wrong) identifies the bug faster than any metric.
6. **Final `VERDICT: n/m cases PASS`,** exit non-zero on failure so it can gate CI.
7. On failure, **attribute the failure to a specific op/element**: count bad elements and print the first bad
   index as (row, col). "op2, 143/1536 elements wrong starting at col 1393" localised the cuBLAS bug instantly.

## Traps this pattern exposed

- **Cache keys must mirror reality.** The resident weight cache keys on `(ident, wbytes)` and assumes
  ident ⇒ immutable bytes (the engine keys on `file_offset`). A test that reuses fixed idents with fresh random
  weights gets *legitimate* stale-cache hits and reports false failures (15/18 FAIL). Derive the ident from the
  shape AND seed the RNG from that same ident so one ident always means one weight set.
- **A non-zero base offset + changing `ldc` into one buffer can silently underwrite** (measured with cuBLAS
  `cublasGemmEx` tensor-op path: the narrower last op came back with ~150 trailing elements never written, and
  compute-sanitizer reported **0 errors** — no OOB, just an underwrite). Fix: one device region per op, each GEMM
  at offset 0 with its own `ldc`.
- **Non-deterministic metrics mean race or underwrite, not logic.** The bad-element count moved 145 → 143 between
  runs. Chase that with compute-sanitizer (`--tool memcheck`) and a minimal reproducer, not with more cos runs.
- Test the *aggregate-of-paths* boundary too: 1 op / 2 ops / 3 ops, and same-width vs mixed-width groups. The bug
  only appeared at 3 ops with a width change.

## Tools

- `tools/test_f16_group.c` — grouped vs per-op vs double reference on the f16 GEMM, 22 cases, poison + verdict.
- `tools/test_gemm_m_probe.c` — identity-weight minimal reproducer printing expected vs actual matrices.
- `tools/probe_coopmat_props.c` — enumerate device cooperative-matrix configs before assuming 16x16x16@warp32.
