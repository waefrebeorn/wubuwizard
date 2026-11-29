# Tandem CPU+GPU for a model larger than VRAM

When the model does not fit VRAM and the box has both a usable GPU and enough RAM/disk, the win is not "offload some
layers". It is a split by tensor role with both processors working on the same token. Three engines implement this and
agree on the shape; the numbers below are theirs where marked and measured here where not.

## The split

| tier | where | why |
|---|---|---|
| attention projections, mixers, gated-residual, routers, shared experts, output head, MTP/draft layer, part of KV | VRAM, permanently | small, read on every token, latency-critical |
| the expert population | VRAM cache of the hottest + CPU + optionally disk | it is the bulk of the file and only a few are used per token |

The CPU computes the experts the GPU does not hold **in place**, concurrently with the GPU's work on the cached ones.
Avalon puts the payoff plainly: refusing the split and keeping all experts on the CPU "throws away the VRAM tier
entirely and drops back to baseline speed".

## The doorbell (the part that makes it concurrent rather than alternating)

Per layer, the GPU writes the chosen expert ids into a small block of **pinned host memory**; the CPU **spins on that
block instead of waiting on the driver** and immediately partitions the experts into (a) VRAM cache hits, (b) copies to
stream over PCIe by the copy engine while everything else runs, (c) CPU work. Without it the CPU discovers the routing
only after a synchronisation, which serialises the two processors and gives you offload without overlap.

## The stream share is per-format, not a knob

Strata streams **~55% of misses for i-quant files and ~20% for Q2_0**, because "the CPU needs the RAM bandwidth
itself". i.e. the decision rule is: copy a miss when the PCIe link is idle and the CPU is the contended resource;
compute it when the CPU is idle and the link is not. That makes the ratio a property of the format's decode cost and
the current split, not a constant to tune globally.

## Cache policy

Aged-LFU for the VRAM expert cache, **with a promotion floor** so a newly touched expert cannot displace a
long-proven-hot one on a single hit. The failure it prevents is promotion thrash: hit rate that *falls* as the cache
fills. Report hit rate over a long generation, not over the first hundred tokens.

## Placement plan

A **static per-layer plan**, decided before the run, beats per-token optimisation. project-maya's plans read like
"1-2 PCIe fetches/layer, up to 7 CPU", i.e. how many experts of each layer are allowed to stream versus be computed.
Decide this from the measured per-layer expert bytes and the link rate, not at runtime by need.

## Multi-token expert rows (bit-identical, and the CPU lane's main win)

When several tokens of a prefill select the same expert, decode that expert's weights ONCE and dot against the whole
bucket. project-maya measures 455/681/889/1794/3554 us against 333/375/434/864/1684 us for 1/2/3/4/8/16 tokens - about
2.1x at 4 and at 16 tokens, with outputs bit-identical to ggml's per-token dots. Two constraints: the per-token
weighted sum must stay a serial k-order loop (stage per-(token, slot) outputs, see the batching rule in SKILL.md), and
the chunk size must be swept because with 128 experts and 8-of-128 routing a small chunk already selects nearly every
expert, so a small chunk only halves the slab reads instead of amortising them.

## CPU-lane kernel notes

- **An AVX-512 one-token IQ2_XXS row that reads neither the codebook nor the sign table** is worth +6-8% decode in
  project-maya, because ggml's AVX2 dot "spends most of a block on the codebook: 32 scalar grid loads assembled into
  vectors and 32 sign-table loads per 256 values". If the CPU lane only handles misses, this is the long pole.
- Decode-time fp16 GEMV variants of the grid formats measured +8-13% on real requests for those engines; treat as a
  per-card experiment, not a rule.

## Tiers before design: the budget procedure

Run `scripts/tandem_budget.py <model.gguf>`; it sums tensor bytes by category from the file. Measured on a 48-layer
48ka-hybrid MoE (12,444 MiB of tensors):

    experts              11,360 MiB   91.3%
    attention               587 MiB    4.7%
    head+embed              469 MiB    3.8%
    norms/scales/small       28 MiB    0.2%
    non-expert total      1,084 MiB   -> fits VRAM outright
    VRAM free (6141 card) 5,920 MiB   -> 4,836 MiB left = 43% of the expert population
      (KV: 64 MiB at 1k ctx for 8 full visits, 1,024 MiB at 16k)

The conclusion to draw is not "43%" but that **the non-expert tier is small enough to be resident always**, which is
what makes the split cheap: dense 696 MB + head 469 MB per token (1.17 GB of the 1.53 GB token) move to a 192 GB/s link
and the CPU is left only with expert misses.

## Fetch-versus-compute arithmetic

Compute it per box before writing a scheduler. On a laptop 4050 (PCIe 4.0 **x8**, ~10-13 GB/s real):

- 0.83 MB expert slab by copy: ~70-85 us
- the same slab by CPU compute at this engine's measured 7 GB/s: ~119 us

So **fetching beats computing** whenever the link is idle - which is exactly why the engines above stream rather than
compute their i-quant misses, and why their share drops when the CPU needs the bandwidth. Read the link width from
`nvidia-smi --query-gpu=pcie.link.gen.max,pcie.link.width.max`; laptop cards are routinely x8, halving the naive x16
estimate.

## Order of work

1. A **bit-exact device row kernel for the dominant quant format**, verified against the CPU reference probe. Without
   it the dense tier cannot live on the card, and everything downstream is decoration.
2. The doorbell and the split loop for one layer, gated on the token being bit-identical to the CPU-only path.
3. The resident non-expert tier; confirm a decode step issues no host reads for those tensors.
4. The expert cache with Aged-LFU + promotion floor, and a written fetch-vs-compute rule from the arithmetic above.

## Windows CUDA build recipe (and two silent failures)

`make` may not exist and the repo's CUDA targets still have to be built, so invoke nvcc directly with the flags from
the repo's makefile and point it at the MSVC compiler:

    nvcc -O2 -std=c++17 -I include -DWUBU_BUILD_WIN -arch=sm_89 -shared \
         -ccbin "<VS>/<ver>/VC/Tools/MSVC/<ver>/bin/Hostx64/x64/cl.exe" \
         -o out.dll src/<bridge>.cu src/<quant>.cu -lcudart

- Without `-ccbin`, nvcc fails with `Cannot find compiler 'cl.exe' in PATH`. Find it under
  `C:/Program Files (x86)/Microsoft Visual Studio/*/*/VC/Tools/MSVC/*/bin/Hostx64/x64`.
- **A CUDA install's runtime DLLs live in `bin/x64`, not `bin/`.** A PATH set from `bin/` makes any nvcc-built DLL
  fail to load with a bare exit 127 that names no missing file. Add `bin/x64`.
- **A harness linked without `-static` imports `api-ms-win-crt-private-l1-1-0.dll`**, which current Windows builds do
  not ship - another exit 127 with no message. Build every probe `-static`, and when a probe exits 127 with empty
  output, check the import table (`objdump -p x.exe | grep "DLL Name"`) before touching the code.
- Assert the probe's output is non-zero before timing (see the silent no-op bullet in SKILL.md).
