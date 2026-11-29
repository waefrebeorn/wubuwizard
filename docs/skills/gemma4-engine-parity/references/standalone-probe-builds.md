# Building a standalone probe against this engine's quantised kernels (MinGW/Windows)

A probe that prices one kernel change is worth more than a session of reading call sites (rules 55, 79, 88). Getting
one to LINK against the real quantised code is the part that costs an afternoon, so the symbols and flags are here.

## The link line

The engine's own build line is the only correct starting point - copy its include set, because the kernels compile
against the upstream ggml headers, not against `include/` alone:

    UP=C:/Users/eman5/WuBu/research/upstream-ggml
    gcc -O3 -std=c11 -fopenmp \
        -I include -I include/win32 -I "$UP/ggml/src" -I "$UP/ggml/include" \
        -DWUBU_BUILD_WIN -include wubu_win.h \
        -o my_probe.exe tools/my_probe.c \
        src/quantized_matmul.c src/quantized_dot_generic.c src/wubu_vecdot_*.c \
        src/wubu_dims.c src/wubu_act_quant.c src/wubu_iq_c11.c src/wubu_dequant_fp4.c src/wubu_win.c \
        -static -lm

`-include wubu_win.h` and `-DWUBU_BUILD_WIN` are not optional: the Win32 shims and the static-link behaviour depend on
them, and without them the link fails in ways that look like missing source files.

## The symbol set, in the order the linker asks for it

Deriving this by whack-a-mole costs one rebuild per symbol. Link all of it at once:

| symbol | lives in |
|---|---|
| `quantized_matmul`, `quantized_matmul_batched` | `src/quantized_matmul.c` |
| `quantize_row_q8_K` | `src/quantized_dot_generic.c` |
| `wubu_vec_dot_*_q8_k_vd` (q4_0, q3_k, iq3_s, iq4_xs, ...) | `src/wubu_vecdot_*.c` (glob the lot) |
| `q6_K_vec_dot` | `src/quantized_dot_generic.c` |
| `WUBU_DIMS` | `src/wubu_dims.c` |
| `wubu_dims_sync_gpu` | **nothing** - stub it in the probe |

`wubu_dims.c` references a GPU hook that only the device build defines, so a CPU probe needs
`void wubu_dims_sync_gpu(void) { }` in its own translation unit. Put it at the end of the probe file with a comment
saying why, or a future reader deletes it as dead code and the link breaks again.

## Do NOT pull in `gguf_reader.c`

It includes `<sys/mman.h>` and does not build outside the project's own script. A probe usually only needs
`gguf_raw_size`, so inline the block table for the types you actually test (QK_K = 256 weights per block):

    IQ2_XXS 66 B   IQ2_S 82   IQ3_XXS 98   IQ3_S 110   IQ4_XS 136   Q4_K 144   Q6_K 210   Q8_0 34 (QK8_0=32)

Verify one row against the printed size before trusting the rest: K=2304 -> 9 blocks x 66 = 594 B for IQ2_XXS. A
wrong table does not fail loudly, it reads past the slab - a wrong IQ3_S entry produced a segfault, not a bad number.

## A synthetic slab measures nothing until its scales are finite

Filling a quant slab with an LCG's raw bytes is the fastest way to get a weight-independent throughput number and the
fastest way to waste a run: those bytes decode as fp16 scale fields, so random data yields `inf`/`NaN` outputs, the
reference magnitude prints as `inf`, and the ratio is meaningless - the same degenerate-comparison trap as an all-zero
reference. Force the per-block scale to 1.0h before timing:

    if (type == 16) for (size_t b = 0; b + 66 <= wbytes; b += 66) { w[b] = 0x00; w[b+1] = 0x3C; }

Then require a FINITE, non-zero `max|ref|` in the output line. A probe that prints `max|ref|=inf` or `0.000e+00` has
measured nothing, whatever its ratio column says.

## What the probe must report

Print both rates (GMAC/s, not just ms), the speedup, `max|diff|` and `max|ref|`, and a warning line when the reference
magnitude is degenerate. `max|diff| == 0` across a batched and a per-item path is a real and useful finding: it says
the restructure can be wired without a parity argument, which is exactly the question the gate would otherwise have to
settle by end-to-end run.

## Gating a NEW device kernel against the shipping one (DLL harness)

When the candidate kernel lives behind a `-shared` CUDA DLL, do not link CUDA into the harness at all: LoadLibraryA +
GetProcAddress costs nothing to build and keeps the gate independent of the device build flags.

    HMODULE h = LoadLibraryA("wubu_cuda.dll");
    int (*fn)(int,int,int,double*,double*,double*,double*) = GetProcAddress(h, "wubu_cuda_iq2x8_check");

Structure the entry so ONE run answers both gates: parity and speed. Inside the DLL, run each kernel once untimed
(module load and first-touch faults must not be charged to either), then time each with `cudaEventRecord` /
`cudaEventElapsedTime` and return both millisecond values through out-parameters alongside `max|diff|` / `max|ref|`.
The host then prints ms, GMAC/s and the speedup for both from a single invocation - a separate timing path drifts out
of step with the parity path and eventually measures a different kernel than the one that was checked.

### Upload the format's `__constant__` tables BEFORE comparing

A device kernel reads its sign/grid tables from `__constant__` memory which is EMPTY until the engine's upload entry
runs. A gate that skips the upload compares two kernels that both compute with zero weights and reports
`max|diff| = 0.000e+00` against `max|ref| = 0.000e+00` - a pass that proves nothing. Call the uploader first and print
its return code:

    int (*up)(const void*, const void*) = GetProcAddress(h, "wubu_cuda_upload_iq2xxs");
    up(grid, signs);      /* the same .bin tables the engine loads: 256 x uint64 grid, 128 B ksigns */

Then require `max|ref| > 0` before printing any verdict. The harness must REFUSE the comparison, not pass it, when the
reference magnitude is zero - a check that cannot fail is not a check.

### Confirm the export exists without a full-name grep

`objdump -p` truncates long export names, so `grep -c <full_symbol_name>` returns 0 for a symbol that IS exported:

    objdump -p wubu_cuda.dll | grep -oE "wubu_cuda_resident_matvec[a-z_]*" | sort -u
      wubu_cuda_resident_matvec
      wubu_cuda_resident_matvec_id
      wubu_cuda_resident_matvec_nt

Match a prefix, or dump the table and read it. Same class as asserting an artefact by size/timestamp rather than by
filtering compiler output: let the binary answer, not the filter.

### Build the harness from a file, never through an inline string edit

A `printf` injected through `python -c` inside a quoted shell string arrives with a literal newline in the format
string, and the tool then dies with a segfault that reads like a kernel fault (rule 35). Write the whole `.c` with a
file tool, or patch exact lines; when a rewrite is needed, remove the file first so a stale partial copy cannot linger.

## Reference

`tools/pf_batch_probe.c` in the wubuwizard tree is the CPU recipe in full: N single-token gemv calls versus one batched
call over the same slab, with the finite-scale fix and the degenerate-reference warning. Reuse it rather than
re-deriving the link line. `tools/iq2x8_check.c` is the DLL-harness form: LoadLibrary + table upload + a single entry
returning parity AND both timings.
