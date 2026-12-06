# Qwen4-35B-A3B — what Basalt's model card tells us (2026-12-05)

**Update 2026-12-06 (user-supplied):** `@lasse_ai` reports **901.5 tok/s bit-exact Qwen4-35B NVFP4 on a
stock RTX 5090**, Basalt workload suite (structured/conversation/prose). Recipes, configs and verification
receipts live at `github.com/aktor-lab/Qwen4-Basalt-NVFP4` (Lasse / Maxrio9 & Niklas Lenz): per-card tiers
(16 GB 5060 Ti, 32 GB 5090 / PRO 4500, 96 GB, DGX Spark), pinned engine/pack/profile hashes, and receipts
carrying **greedy-parity token IDs per card** (`--spec 0` exact at c=1 by default, `--deterministic-parity`
at c=4/8). That receipt discipline — parity IDs printed next to every speed number, engine hash named in
the same breath — is the same gate this tree sets (`IN2_VERIFY_BITS`, oracle-ID diff before timing). The
numbers are theirs on their cards; on our RTX 5050 Laptop (8 GB, sm_120) there is no tier, and 35B NVFP4
does not fit without the expert-offload design in point 5 below. What transfers is the design and the
receipt bar, not the tok/s.

**Related (2026-12-06, user-supplied): looped/recurrent depth for Qwen4.** Two independent reports of the
same idea: (a) `sliderforthewin/Looped-Qwen4-35B-A3B` (github `jasontitus/loopedqwen`, MIT) — a 22.8 MB
adapter, no base-weight changes, middle 16 layers processed 3×; claims +18.3pp coding / +6.7pp maths;
(b) the Strata framework (`Niko1221/Strata`) ships Qwen4-35B-A3B with Loop (2 steps) as an optional
推理策略, separable from MTP speculation (speed vs quality as a runtime dial). For us this lands on old
ground: recurrent depth is our SSM heritage, and a layer-range loop is a forward-loop shape, not a kernel
shape. It stays behind the loader work below (hc_* roles first) — looping layers we cannot yet load
buys nothing — but it is recorded here so the role/architecture design leaves room for a loop range
rather than baking single-pass layer order into the runner.

Source of the claim: `@mapte_fireball`, 2026-12-05T08:40Z — Basalt now runs Qwen4; **298.6 tok/s peak for Qwen4-35B-A3B on
an RTX 5070 Ti (16 GB)**, against **~73 tok/s for llama.cpp on the same PC**.

Engine: `github.com/jesdga95/basalt` — "local inference engine optimized for NVIDIA Blackwell", i.e. **sm_120, our own
architecture**. Model card: `huggingface.co/jesdga/Qwen4-35B-A3B-Basalt`. Website `basalt.jgulfo.com`. Qwen4 support needs
Basalt 0.7.0+ (PR #1263 at the time of writing).

Read this as a **reference build**, not a competitor to beat on a different card: a 5070 Ti has 16 GB and 1 TB/s-class
memory against our 8 GB and ~350 GB/s, and 298.6 tok/s is a peak, not a sustained single-stream number. What transfers is
the *design*, and the file itself is a map of what Qwen4 actually contains.

## The architecture, as their file states it

| part | format in their pack | note for us |
|---|---|---|
| routed experts | **256 per layer, top 8**, calibrated NVFP4 | Qwen4 has **256** experts, not Inkling's 128. Our 8-of-128 reasoning still holds but the constant is model-owned |
| attention, **GDN**, **QSA**, shared-expert matrices, indexer q/k | int8 rows + one FP32 row scale | three distinct attention-ish roles we do not implement |
| router, **GDN alpha/beta** | BF16 | |
| **hyper-connections (4 streams, rank 256)** | FP8 E4M3 rows + one BF16 scale | this is our `Missing role ATTN_NORM at layer 0 -- this file has hc_attn_norm` blocker, in its native form |
| **per-layer n-gram table** | **IQ4_NL**, read from SSD or RAM (`--ple-io ram`) | an embedding looked up by the **last three tokens**, each n-gram hashed into 16 bits |
| output head | int8 rows + FP32 row scale | |
| token embedding | Q8_0 | |
| MTP drafter | model's own layer, Q2_0 experts + draft vocabulary | |
| **DFlash 2** drafter (RadixArk) | Q8_0 projections, **drafts a block of 7 tokens per pass** | |
| vision tower | BF16 (F32 norms/biases) | |

Context up to **1,048,576** tokens (`--max-context`, default 8192); `--kv int8` shrinks the cache. Up to 64 concurrent
requests.

## What actually matters for us, in order

1. **Hyper-connections are a first-class role, not an attention variant.** The file names `hc_attn_norm`; our runner
   refuses at layer 0 because it expects `ATTN_NORM`. That is a *loader vocabulary* gap, not a maths gap: 4 streams of
   rank 256, FP8 E4M3 with a BF16 scale. Until the role table knows `hc_*`, Qwen4 cannot even initialise past layer 0.
2. **256 experts per layer, top 8.** Any 128 in our Qwen4 path is wrong-by-construction; the count must come from the
   file, per layer.
3. **The n-gram table is a lookup layer we already have a shape for.** Qwen4 looks up a per-layer table by the last three
   tokens (n-gram hashed to 16 bits), and Basalt keeps it on **SSD** or optionally RAM. Our `IN2_LOOKUP` probe is the same
   idea applied to drafting; this is the model's own version of it, and it is IQ4_NL (so: another block format to own).
4. **Speculation is block-shaped and lossless.** DFlash 2 drafts **7 tokens per pass** and "drafted tokens are verified,
   so the output is the model's own: greedy output is bitwise the same with drafting on or off". That is the same gate we
   set ourselves (`IN2_VERIFY_BITS`), and it tells us the batch size that matters is ~7-8, not 16.
5. **Their 16 GB story is our 8 GB story.** "every expert on a 32 GB card, and on a 16 GB card the experts that do not fit
   stay in system RAM" — per-expert offload with residency, which is exactly the design the literature and our own
   measurements pointed at. The card does not claim 298.6 tok/s for the 16 GB partial case.

## Claims to keep apart (do not average these)

| system | model | card | decode | note |
|---|---|---|---|---|
| Basalt | Qwen4-35B-A3B | RTX 5070 Ti 16 GB | 298.6 tok/s peak | second-hand report; llama.cpp ~73 on the same box |
| YASAKANI v0.6.3 | Qwen4-35B-A3B | (unstated, HBM-class) | 1,209 tok/s | prefill 12,285 tok/s |
| satellitedown | Qwen4-35B-A3B | (unstated) | 1,193 tok/s | single stream |
| llama.cpp | Inkling-2 Mini | RTX 5050 8 GB | 20.44 tok/s | our own measurement, `tg128` |
| **WuBu** | Inkling-2 Mini | RTX 5050 8 GB | **10.76 tok/s** | oracle-exact, our own measurement |

## Next concrete steps this implies

- Teach the loader the `hc_*` role vocabulary (4 streams, rank 256, FP8 E4M3 + BF16 scale) so Qwen4 passes layer 0.
- Take expert count and top-k **from the file per layer**, never a constant (the 256-vs-128 trap).
- Add IQ4_NL to the format table with its block geometry owned by `gguf_reader.c`.
- Keep speculation at a 7-8 token block and keep the bitwise gate.
