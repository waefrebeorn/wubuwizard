# MoE expert offload on a small card: prior art and the shape that works

Read this before writing any device MoE/expert path. The feature exists in the engines already cloned under
`research/engine-sources/`; the reference implementation to copy is
`research/engine-sources/ik_llama.cpp/src/llama-moe-cache{,-policy,-share}.{cpp,h}` (LRU **and** CLASSLRU, ~1400 lines).
Read it before hand-rolling — a hand-rolled version that omitted one structural piece crashed the engine for a whole
session.

## The flag surface (what the naming means)

    --cpu-moe             all expert tensors stay in host RAM
    --n-cpu-moe N         experts of the first N layers stay in host RAM, rest on device
    -ot <regex>=<buffer>  any tensor by name, e.g. blk\.1[89]\.ffn_.*_exps.*=CPU
    --moe-cache-mib N     device-resident cache for the host-side experts (LRU/CLASSLRU), misses uploaded
    --moe-cache-hybrid    cache hits on device, misses computed on CPU in parallel (no upload at all)
    --moe-cache-profile F seed the cache from an offline routing profile

Measured payoff on a single card: decode **1.7-1.9x** at **86-96 % hit rate**, while prompt throughput *drops*
9-27 % — the cache is a decode-time feature. Reference band: 85.9 % hit at a cache of ~6.5 GB, 95.8 % at 15 GB.

## Four structural pieces; omitting any one gives wrong numbers or a crash

1. **An id -> slot map per layer, per step.** `plan(il, ids, n_ids, ...)` returns `fills` (the experts to upload) plus
   `gpu_map` / `cpu_map` (expert id -> slot, -1 when absent). A dense matvec entry handed a *byte offset* into a shared
   tensor is not an expert path: there is no mapping, so the slab may hold the wrong expert and nothing reports it.
2. **Upload only misses**, with a per-layer per-step insert cap. Uploading a whole expert tensor on first touch is both
   slower and hides the cache's whole point.
3. **A guard row.** The bank reserves `guard_slots = 1` beside the real slots so a requested expert that is not resident
   indexes a valid row instead of running off the end. This is the crash insurance; an unbounded index in a gather is a
   SIGSEGV, and it is exactly what a dense-entry-with-offset hack produces.
4. **A scan-resistant policy.** Plain LRU loses its hot set to a burst of one-off experts; upstream moved LRU -> SLRU and
   the reference keeps CLASSLRU (`n_class = 8`, `half_life = 128` tokens). Measure drift before choosing: a hot set
   learned on the first half of a run hit only ~63 % later, versus 79-86 % for a live LRU at the same size.

## The option that removes the miss cost entirely

Hybrid CPU-share: cache hits run on the device, **misses run on the CPU in parallel**, and ``zero slots'' let the device
contribute zeros for absent experts; the two partial results are summed. This deletes the host->device transfer from the
miss path, which is the cost that makes naive streaming lose (measured here: everything-streamed was 14 % slower than
CPU-only). If an experiment shows streaming loses, the conclusion is "streaming is the wrong miss strategy", not "MoE
cannot go on the device".

## Sizing on a 6 GB card (where the upstream guidance does not transfer)

Upstream: a cache of ~10 % of total expert bytes is a good default. That assumes a big card. Concretely here: 7.25 GB of
IQ2/IQ1/NVFP4/Q2_0 expert weights, 24 MoE layers, 128 experts each, 8 routed per token.

    10 % (725 MB)   ~12 experts/layer   ~55-63 % hit
    37 % (2.72 GB)  ~48 experts/layer   ~85.7 % hit

A uniform partial cache at 37 % means *every* layer pays upload churn on ~14 % of its routes. On a small card the better
first shape is layer-wise residency (`--n-cpu-moe`-style: some layers fully resident, the rest fully host-side, zero
churn), then a cache only for the layers that stay split.

## Constraints the reference encodes, worth copying verbatim

    batch        <= 32 tokens (decode feature; prefill bypasses the cache)
    accounting   hits and evictions are counted and reported live, never inferred from timing
    guard row    always present, one slot, never a computed offset

## The pointer table is a limit before the byte budget is

Read `evict` and the slot count together, not the hit rate alone. A resident tier that reports **`evict=0` with
`slots` sitting exactly on its cap** was never evicting because it never got the chance: its table filled while its
byte budget was ~90 % unused, so every slab past the last free entry was refused to the CPU. Measured on this engine,
same 3 GB budget both times:

    320 slots    hit 78.1 %   miss 2140   evict 0   (≈320 MB of a 3072 MB budget in use)
    1536 slots   hit 92.2 %   miss  766   evict 0

Size the table from `budget / typical_slab` before tuning an eviction policy — a policy cannot help a table that
refuses the entry. Export hits/misses/evictions/slots/budget as a single stats call and print it at exit on every
measured run; a cache whose hit rate nobody printed is a cache nobody can reason about.

## Correct is not the same as profitable: count launches per token first

An expert path can be exact against the reference and still lose to leaving the experts on the CPU. Measured here with
a correct, oracle-matching device expert path on a 24-layer, 128-expert, top-8 model:

    24-token decode   CPU 5470 ms | dense-only device 5134 ms | dense + experts 5495 ms

One token activates 24 x 8 = **192 expert matvecs**, each a small (1152 x 2304) launch, and once the entry is
serialised (it has to be — see the shared-buffer race) launch overhead dominates the ~2.6 MMAC each one performs. A
92 % hit rate does not help, because a *hit* still pays a call: the cache removes the PCIe upload, not the launch.
**The lever is batching the 8 active experts of a layer into one submission**, not caching them harder; until that
exists, ship the correct path opt-in behind a flag and say in the doc that it is a measured loss rather than an
unfinished win. Measure the loss against the dense-only device path *and* against CPU, because the dense tier's own
gain can hide the expert path's regression.

## A batched entry must WARM the cache, because it is what removed the warming calls

Batching replaces the per-expert calls — and those calls were what populated the resident tier. A batched entry that
only *reads* the cache therefore misses on every slab and silently degrades to a full host gather, which is slower than
the path it replaced. Four measurements of the same feature, each one taken against the real engine:

    2.39x      isolation harness (slabs already in hand - the condition the engine cannot create)
    0.87x      wired, gathering 8 x 1.31 MB per layer = 250 MB/token of PCIe
    0.87x      with a D2D gather entry that never hit, for the reason above
    0.97x      once the batch entry allocates a slot, uploads once and records the identity on a miss

So a cache-populating batch entry is not an optimisation, it is the precondition: on a miss, allocate the slot, upload,
record the key, and gather device-to-device from then on. Reproduce the isolation number only as a ceiling, and report
every stage of the ladder rather than the first one.

## Check the kernel's argument shape before promising a batched projection

`matvec(d_w, d_q8, y, K, n_cols, stride)` takes **one** quantised activation shared by all rows. A projection whose
activation differs per expert (`down`, after the per-expert gating) cannot be batched by adding an `act_stride` — it
needs a kernel that indexes the activation by row group. Read the kernel signature before writing the plan, and expect
the naive version of the plan ("add a stride parameter") to be wrong.
