# Looped-transformer benchmark and placement recipe

Use when asked to actually benchmark or speed up looped MoE transformers on a single consumer GPU.

## Verify facts online first
- Confirm the looped architecture from the vendor/model-card source: physical layer count, loop start/end, passes per token, active/total params, and which variant is locally runnable.
- A named larger variant may require a multi-GPU cluster; do not silently substitute it. Benchmark the local variant and state the difference.
- Let the runtime's model load line settle the architecture and quant; README prose is secondary.

## Host benchmark pattern
- Use a loop-aware runtime build; old builds either reject the architecture or lose per-expert scales on later loop passes.
- Iterate with a short prompt and generation, then repeat for stable numbers:
  `llama-bench -m "$MODEL" -p 128 -n 32 -r 3 -ngl 99 -dev <DEVICE> -t 4`
  Use the explicit device (`Vulkan1`, `CUDA0`, ...), not auto-selection, when comparing configurations.
- Save stdout to a log and quote pp/tg numbers with deviations plus the runtime build line.
- On native Windows binaries, pass `C:/...` paths; MSYS `/c/...` paths are not translated for native program arguments.

## Placement rule
- `--n-cpu-moe N` spills the first N layers. If N reaches into the loop core, loop weights are re-read on every pass.
- Keep the loop core on GPU and spill only non-loop experts with a tensor override, for example:
  `-ot 'blk\.(0|1|2|3|4|5|18|19|20|21|22|23)\.ffn_.*_exps=CPU'`
  Adapt the layer numbers to the verified loop range; quote the regex and avoid spaces.
- Compare only runs with the same model, quant, backend, device, threads and repetition count; vary one flag.

## Gate the policy, not the timing
- Write a C11 gate that asserts the placement rule and counts re-reads with synthetic bytes.
- Label the bytes as proxy in the evidence; attach the real benchmark command and measured ratios separately.
- Never claim the C11 gate measured tok/s.

## Pitfalls
- Do not report the larger named variant when the smaller local one ran.
- Do not compare different quantizations, devices, rep counts or context lengths as a speedup.
- A short-prompt gain does not extrapolate to long context or another backend; scope the claim to the measured setup.
- **A looped model's passes are not a re-run of the same layer.** Read the model's own reference
  implementation (`transformers/models/<arch>/modular_<arch>.py`), not a runtime's loader, because a
  runtime may implement only part of the design — llama.cpp's `inkling2` runs a single pass and has no
  loop driver, so it cannot be the correctness reference for a looped model. Executed depth is
  `num_hidden_layers + (passes - 1) * core_len`; later passes **restart from the pre-loop hidden and
  block states** and carry over only `messages`, which are recomputed from the previous pass's states
  by learned-query attention over the depth axis (one query per core layer per input slot: query, key,
  value, mlp). Each pass also owns its own KV cache copies, which is why the loop core costs 3x KV and
  why sharing those copies is the model's headline memory saving. An implementation that feeds pass 2
  the output of pass 1 is a different, cheaper model that  will not match a reference token stream.

## Reconcile the loop range against a measured call count

Do not trust either the metadata or your arithmetic alone; the two together are decisive.

- A loader that stores the core once derives the physical count as
  `n_phys = n_visits_meta - (passes - 1) * core_len`, and resolves a virtual visit to a physical
  layer as `core_start + (rel % core_len)`. Feed it the visit count implied by the file and check
  the arithmetic lands on the block count the parser reports (`72 - 2*12 = 48` matched).
- Then confirm from the engine itself: instrument the per-layer call site and count calls for one
  token block. With MoE on layers 0..23 and the core (6..17) tripled, the expected number of MoE
  passes is `6 + 12*3 + 6 = 48`. A measured 48 and a predicted 48 settles the range; a mismatch
  means the core bounds or the layer-class census is wrong, not that the counter is broken.
- This is the fastest way to kill a "N vs 2N layers" argument, which otherwise burns turns: the
  metadata gives the visit count, the loader formula gives the physical count, and the call-site
  count confirms both against the running engine.

## Pack-design levers worth copying from a commercial engine

A pack format built for small cards encodes decisions that a from-scratch engine usually makes at
load time instead. Three are worth taking whenever a reference pack is studied:

- **Per-expert codebook selection.** An expert directory entry may carry its own codebook id per
  matrix (`gate/up`, `down`) rather than pointing all experts at one global quantisation. That is
  how a ~3-bit pack reaches ~92 % same-next-token agreement where a single-grid quantisation at the
  same size does worse. Cost is a per-expert indirection; the win is quality at fixed bytes.
- **A shipped VRAM load order.** The pack can carry a per-expert priority table so residency is
  decided offline at pack time instead of by a runtime heuristic. For a card smaller than the model
  this is the whole trick, and it removes the need for a hit-rate policy at load time.
- **Expert clustering.** A `cluster_id` per expert groups bodies physically so a routing burst hits
  one region of the file instead of scattering; this is a direct lever on per-token read cost for
  SSD-resident experts.

Record the pack's own header fields before ranking them: magic and version, section table with
per-section hashes, and which section holds the expert directory versus the expert bodies. A
sectioned container with per-entry offsets is what makes all three levers implementable locally.
