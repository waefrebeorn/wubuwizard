# Reference pulls, 2026-12-01 — what each one actually gained

Pulled every reference checkout on the box and read what changed. Recorded so the next session does not re-pull and
re-read them.

| checkout | before | after | gain useful to us? |
|---|---|---|---|
| `/home/wubu/opt/project-maya` | `1016876` (2026-11-24, v1.1.78) | tags `v1.1.86/87/88` fetched, **working tree deliberately left at 1016876** | yes — see below |
| `/home/wubu/opt/llama.cpp` | `779b413` (11-30) | `ba16f3f` (12-01) | no perf commits in range |
| `/home/wubu/refs/sh4zam` | `60eda9e` (11-29) | `4fb8aa0` (11-30) | one correctness fix, see below |
| `/home/wubu/opt/reference/impossible-os` | `be8c286` (11-19) | `e319d00` (12-01) | no |

## project-maya v1.1.88 — expert placement and repeated expert reads

The oracle checkout is pinned on purpose: `ref/inkling2.py` is the parity gold standard and its sha256 is
`2678db752acf34662856e2a50297adbb5cc221035246ba0b0c59e1981d41dacb`. Fetching the tags updates nothing in the working
tree, so that hash is unchanged and every parity number in this repo still refers to the same oracle. Read v1.1.88 with
`git show v1.1.88:path`, never by checking it out.

Three items matter, in order of relevance to the WuBu engine:

1. **"GLM now keeps more of its experts in VRAM where the model does not fit there whole" — decode about 8 % faster.**
   The lever is *where the experts live*, not the dot kernel. Our engine has the same shape of problem: a 7.9 GB file
   on a box with 8 GB of VRAM and 93 GB of RAM, streaming expert bytes from DRAM at 5 GB/s (10x below the floor,
   `tools/moe_bench`).
2. **`MAYA_GLM_WIN_CPU_MERGE=1` — "saves repeated expert reads in a drafting window, with the same answers".** This is
   the same defect class we measured: the engine re-reads the *same* expert weights more than once. In Inkling the
   3 loop passes walk the 12 core layers three times per token; where the routing repeats across passes, those are
   repeated reads of identical bytes, and Maya's note that the answers are unchanged is the property we would need too.
3. **EXL3 4 bpw CPU kernel for AVX-512 VNNI + VBMI2, bit-exact — NOT AVAILABLE HERE.** Measured, not assumed:
   `grep avx512 /proc/cpuinfo` on this i7-14650HX returns **nothing**. Raptor Lake ships with AVX-512 fused off. Any
   plan that depends on VBMI2 byte-permute unpacking is a dead end on this machine, however attractive the bit-exactness
   argument is.

Their control-plane (tiering, staggering, `MAYA_GLM_WIN_STAGGER_MIN_T`, `MAYA_GLM_WIN_ALLCPU_MAX_T`) is specific to
splitting a model across VRAM/RAM/disk, which is the one thing our CPU engine does not do at all.

## sh4zam — a dot kernel with a stale register

`4fb8aa0  Fixed shz_vec3_dot3() reading a stale FR3 in its second FIPR.` A dot product that read a register left over
from the previous instruction group and still produced plausible numbers. Same failure family as the IQ2_S/IQ1_S mix-up
in this repo: a kernel that is *almost* right is worse than one that crashes, because the outputs look like answers. The
countermeasure we already have is `tools/moe_bench ROWTEST`, which compares one row through two paths.

## llama.cpp and impossible-os

llama.cpp `779b413..ba16f3f` contains no commit matching perf/speed/faster/optimi/avx/simd/gemv/batch/thread. Nothing
to harvest this pull. impossible-os is TPM PCR contention and CI work (TODO-13), unrelated to inference throughput.

## What to try next, in order

1. **Measure routing repetition across the 3 loop passes** (`IN2_MOE_HIST` exists for expert concentration). If the
   same experts are picked for a layer in pass 1 and pass 2, the second read is redundant by construction and the fix
   is a per-layer expert slab cache keyed by expert id — the exact thing Maya's `WIN_CPU_MERGE` does in its window.
2. Only then consider placement: pin the hottest experts' bytes in a buffer that survives the pass, so the read that
   stays is an L3 hit instead of DRAM. The arithmetic is `tools/moe_bench`: 8.3 MB per layer-group, 12 core layers.

## Measured: 56 % of expert reads repeat, and a CPU cache still cannot help (2026-12-01)

`IN2_MOE_IDS=1` on a 12-token run gives 528 router calls with their picks. Consecutive-call Jaccard over the top-8:

    layers 6-17 (the loop core, 33 calls each = 3 passes x 11 steps)   mean 0.376 .. 0.575
    overall, 504 consecutive pairs                                     mean 0.390

Random overlap over a 176-expert layer would be ~0.045, so 0.390 is **8.7x above chance** — routing is strongly
concentrated. In set terms, J = k/(16-k) = 0.39 gives k ~= 4.5, i.e. **about 4.5 of the 8 experts read in one pass were
already read in the previous pass**: ~56 % of the expert bytes per pass are re-reads.

That is exactly the condition Maya's `MAYA_GLM_WIN_CPU_MERGE` exploits, and the numbers say it exists here too. But the
mechanism does not transfer, and the arithmetic says why:

- The file is already mmap'd, so the page cache *is* a cache; a second RAM copy of an expert is the same DRAM path and
  the same 5 GB/s.
- For L3 to serve the re-read, the 8-expert group (~12 MB at 1.5 MB/expert) would have to survive the intervening work.
  Between layer 6 in pass 1 and layer 6 in pass 2 the schedule walks 11 other layers at ~12 MB each — ~132 MB of traffic
  through a ~30 MB L3. It is evicted by construction.
- Reordering to keep it hot is forbidden: the passes are sequential, which is why the redundancy exists at all.

Maya gets its win because its tiers are VRAM and RAM over PCIe — avoiding a *transfer*, not a cache miss. Our engine has
one tier, so there is nothing to avoid.

**What the measurement is still good for:** it rules out a whole optimisation branch (expert slab caching, hot-set
pinning) before anyone builds it, which is cheaper than building it. The remaining lever for the MoE is per-thread
throughput — the same 12 MB in 1.66 ms is ~650 MB/s and ~3.3 GMAC/s per thread, which is instruction-bound inside the
IQ1_S unpack, and the fused dispatch changing nothing in situ (ty19 0.304 vs 0.294) is consistent with both paths
already sitting on that same instruction limit.
