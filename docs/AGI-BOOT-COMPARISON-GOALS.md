# AGI boot — comparison goals

Saved 2026-12-05 at WaefreBeorn's instruction ("THIS ONE GETS SAVED AS A COMPARISON GOAL FOR AGI BOOT NEEDS IT HAS A
LOT"). These are the outside systems that set the bar for a self-hosting AI computer, and the measured state of ours
beside each claim. **A row is only usable if the number next to it was measured on this box** — the peer claims are
recorded as claims, with their hardware, because two of them are physically impossible here and one of them is the
blueprint.

## The bar: lm.asm (UEFI bare metal)

`@dahaozi130`, 2026-12-05 06:18Z — "lm.asm: a bare-metal AI system that boots directly from UEFI. It bypasses the
traditional OS and runs a local LLM straight on the hardware, and it can even compile and hot-reload C applications in
real time inside Ring-0."

| capability | lm.asm claims | WuBuOS today |
|---|---|---|
| boots from UEFI, no OS | yes | **yes** — `wubufw` builds a UEFI image from C11 with no EDK2/OVMF; Linus/host is not in the kernel path |
| GPU inference at boot | RTX 3090 | Vulkan lane exists and runs (476/481 MoE chain visits returned ok); no boot-time GPU path yet |
| local 35B-class LLM | Qwen4-35B-A3B, 64K ctx | Qwen4-35B-A3B **initialises** (40 layers: 30 SSM + 10 GQA, 248320 vocab) and stops at hyper-connections; Inkling-2-Mini runs at 10.76 tok/s oracle-exact |
| compile C in Ring-0 | "standard C subset" | `wubunos` is a C11 compiler with its own ISA + JIT; HolyC-flavoured front end in the OS tree. **Not yet invoked from Ring-0 at boot** |
| hot reload in Ring-0 | yes | not yet |
| no Linux, no X11 | implied | display path is UEFI GOP + EDID over the GPU bus, host XRandR is hosted-only — the doctrine is already right |

**The gap this sets:** lm.asm's four claims are the WuBuOS thesis stated by someone else: boot, GPU, big model, compile
and reload in the kernel. Ours has more pieces (own compiler, own ISA, own WM, 9P namespace, cap authority) but it has
not been demonstrated as **one boot that runs a model**. That single end-to-end demo is the comparison goal.

## Speed claims on the same model (why they are not our target)

| system | claim | hardware class it needs |
|---|---|---|
| YASAKANI v0.6.3 | Qwen4-35B-A3B prefill 12,285 tok/s, **decode 1,209 tok/s**, reads ~3x faster, gen +47 %, fixes "prefetch not firing" and 16 GB-RAM load failures | ~1 TB/s memory → HBM/B200 class |
| satellitedown | **1,193 tok/s single stream** on Qwen 4 35B, plus an abliterated build | same |
| SonicBoom v0.1.0 | Gemma 4 E4B **657.3** tok/s, Qwen2.5-7B **518.6**, 1.39x/1.38x llama.cpp's fastest speculative mode, bit-identical with spec on/off; **18.9 vs llama.cpp 22.0** on Qwen3.6-35B-A3B | RTX 3050 8 GB — a real laptop comparable |
| Strata 0.2.26 | Qwen4-35B-A3B on **6 GB VRAM / 16 GB Mac**, `strata-q4-lite` + three `.strata` quant tiers (was 32 GB two days earlier) | small-VRAM laptop |
| llama.cpp | `tg128 20.44 ± 0.30` tok/s on this model | this box |

1,200 tok/s on a 35B MoE is 0.83 ms/token against hundreds of MB of expert weights per token, so it requires HBM
bandwidth. It is evidence for the design, not a number this laptop can reach. **Strata and SonicBoom are the two
comparable datapoints**, and SonicBoom losing on the 35B-A3B (18.9 vs 22.0) is the honest warning that streaming
experts from host memory does not pay on a small card.

## Ours, measured (the row that must stay honest)

- **Inkling-2-Mini, Vulkan-only, oracle-exact default: 10.76 tok/s decode (93 ms/token)**, oracle gate 15/15, CUDA not a
  backend.
- Per-token cost split (`IN2_PHASE`): **mlp_moe 70 %**, gate_wo 9.5 %, q 8.4 %, attn 5.7 %, kv 4.2 %.
- A token touches **~424 MB** of expert weights (128 experts, top-8, 24 layers); the engine sustains 4.6-5.2 GB/s from
  page cache where a single thread can stream the same file at **19.59 GB/s** → decode is **dequant-bound, not
  bandwidth-bound**.
- Thread scaling saturates: 1 -> 8 threads 4.4x, **8 -> 24 threads 1.06x**.
- Batched forward is not bit-identical to sequential: max|d| 0.757 logits, source a 1.2e-06 KV-row reassociation amplified
  over 24 layers. Speculation therefore can only be distribution-lossless.
- Prompt-lookup speculation is wired (`IN2_LOOKUP`): 27.8-38.5 % acceptance, 0.83 fwd/token, **1.12-1.24x slower** than
  plain decode because a 5-position verify costs ~3x one step.

## The two goals this file fixes

1. **Boot-goal (from lm.asm):** one WuBuOS boot, no Linux, that loads a model, answers a prompt, and hot-reloads a C
   change in Ring-0. Everything needed exists in pieces; none of it has been shown in one boot.
2. **Speed-goal (from SonicBoom/Strata, not YASAKANI):** beat llama.cpp's 20.44 tok/s on this 8 GB box with weights on
   the card. The arithmetic says the card is the only path — a token's 424 MB at VRAM bandwidth is milliseconds, at page
   cache it is 80+.
