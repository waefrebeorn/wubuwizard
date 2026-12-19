/* wubu_model_arch_registry.c — the architecture registry table and lookup.
 * Split out of wubu_model_arch.c; the probe itself stays there. */
#include "wubu_model_arch_registry.h"
#include <string.h>

static const wubu_arch_entry_t g_arch_registry[] = {
    { "llama",       WUBU_ARCH_LLAMA,     WUBU_FAMILY_TRANSFORMER, WUBU_LAYOUT_BLK,          true,  true,  false },
    { "mistral",     WUBU_ARCH_MISTRAL,   WUBU_FAMILY_TRANSFORMER, WUBU_LAYOUT_BLK,          true,  true,  true  },
    { "mistral5",    WUBU_ARCH_MISTRAL5,  WUBU_FAMILY_HYBRID_SSM,  WUBU_LAYOUT_BLK,          false, true,  true  },
    { "gemma",       WUBU_ARCH_GEMMA,     WUBU_FAMILY_TRANSFORMER, WUBU_LAYOUT_BLK,          true,  true,  false },
    { "gemma2",      WUBU_ARCH_GEMMA,     WUBU_FAMILY_TRANSFORMER, WUBU_LAYOUT_BLK,          true,  true,  true  },
    { "gemma3",      WUBU_ARCH_GEMMA,     WUBU_FAMILY_TRANSFORMER, WUBU_LAYOUT_BLK,          true,  true,  true  },
    { "gemma3_text", WUBU_ARCH_GEMMA,     WUBU_FAMILY_TRANSFORMER, WUBU_LAYOUT_BLK,          true,  true,  true  },
    { "gemma4",      WUBU_ARCH_GEMMA4,    WUBU_FAMILY_TRANSFORMER, WUBU_LAYOUT_BLK,          true,  true,  true  },
    { "gemma4_text", WUBU_ARCH_GEMMA4,    WUBU_FAMILY_TRANSFORMER, WUBU_LAYOUT_BLK,          true,  true,  true  },
    { "qwen2",       WUBU_ARCH_QWEN,      WUBU_FAMILY_TRANSFORMER, WUBU_LAYOUT_BLK,          true,  true,  false },
    { "qwen3",       WUBU_ARCH_QWEN,      WUBU_FAMILY_TRANSFORMER, WUBU_LAYOUT_BLK,          true,  true,  false },
    { "qwen2moe",    WUBU_ARCH_QWEN_MOE,  WUBU_FAMILY_MOE,        WUBU_LAYOUT_BLK,          true,  true,  false },
    { "qwen3moe",    WUBU_ARCH_QWEN_MOE,  WUBU_FAMILY_MOE,        WUBU_LAYOUT_BLK,          true,  true,  false },
    /* Qwen4-35B-A3B. Read from the ggml-org GGUF header: architecture string is `qwen4exp` (the HF model_type is
     * `qwen4_moe` and the HF class `Qwen4MoeForConditionalGeneration`, so keying on either of those misses this file).
     * recurrent_layers = [True,True,True,False,...] over 40 layers => 30 Mamba-2-shaped SSM layers and 10 full-attention
     * layers carrying a 2048-entry sparse indexer and 4:1 compressed KV, plus ple.* per-layer embedding tables.
     * RECOGNISED so the geometry can be read and printed; NOT runnable -- there is no SSM/indexer/PLE implementation yet,
     * which is why the runner below is forced to UNKNOWN and `supported` reports honestly. */
    { "qwen4exp",    WUBU_ARCH_QWEN4EXP, WUBU_FAMILY_HYBRID_SSM, WUBU_LAYOUT_BLK,         false, true,  false },
    /* Nanbeige4.3-3B: dense looped transformer. Probed firsthand from official Q4_K_M GGUF:
     * block_count=22, num_loops=2 (44 virtual layers, weights shared, per-loop KV),
     * d=3072, ffn=10752, heads=48 kv=8 (hd=64), rope_dim=128 base=1.2e8, ctx=524288,
     * skip_loop_final_norm=False. RECOGNISED so geometry reads honestly; NOT runnable yet --
     * runner is being built on the strata-vk base (vk_rt + SK transcode + composed kernels),
     * NOT llama.cpp (user directive: llama is slow debt). */
    { "nanbeige",    WUBU_ARCH_NANBEIGE, WUBU_FAMILY_TRANSFORMER, WUBU_LAYOUT_BLK,         false, true,  false },
    { "deepseek2",   WUBU_ARCH_DEEPSEEK,  WUBU_FAMILY_MOE,        WUBU_LAYOUT_BLK,          true,  true,  false },
    { "phi2",        WUBU_ARCH_PHI,       WUBU_FAMILY_TRANSFORMER, WUBU_LAYOUT_BLK,         true,  true,  false },
    { "phi3",        WUBU_ARCH_PHI,       WUBU_FAMILY_TRANSFORMER, WUBU_LAYOUT_BLK,         true,  true,  false },
    { "lfm2",        WUBU_ARCH_LFM2,      WUBU_FAMILY_HYBRID_SSM, WUBU_LAYOUT_BLK,          true,  true,  false }
};

const wubu_arch_entry_t *wubu_arch_registry(void) { return g_arch_registry; }
int wubu_arch_registry_count(void) {
    return (int)(sizeof(g_arch_registry) / sizeof(g_arch_registry[0]));
}

const wubu_arch_entry_t *wubu_arch_lookup(const char *name)
{
    if (!name) return NULL;
    for (int i = 0; i < wubu_arch_registry_count(); i++)
        if (strcmp(g_arch_registry[i].gguf_arch, name) == 0) return &g_arch_registry[i];
    return NULL;
}
