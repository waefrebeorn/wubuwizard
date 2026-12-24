/*
 * wubu_dims.c -- runtime dimension global for wubuwizard.
 * See wubu_dims.h. The loader sets WUBU_DIMS from real tensor shapes;
 * the forward passes read it via the macro aliases.
 */
#include "wubu_dims.h"
#define WUBU_DIMS_DEFAULT_HEAD_DIM 256   /* fallback when metadata omits head_dim */

wubu_dims_t WUBU_DIMS = {0};

/* Runtime dims used to stay zero until a model was loaded or the host called
 * wubu_dims_default(). Unit tests that never load a model then ran with
 * D_MODEL = 0 and could pass vacuously. Boot with the documented defaults;
 * a model load still overwrites them through wubu_dims_set(). */
__attribute__((constructor)) static void wubu_dims_boot_defaults(void) {
    if (WUBU_DIMS.d_model == 0) wubu_dims_default();
}

void wubu_dims_set(const wubu_dims_t *d) {
    if (!d) return;
    WUBU_DIMS = *d;
    wubu_dims_finalize(&WUBU_DIMS);
    wubu_dims_sync_gpu();   /* mirror to CUDA __constant__ for device kernels */
}

wubu_dims_t wubu_dims_get_host(void) {
    return WUBU_DIMS;
}

void wubu_dims_finalize(wubu_dims_t *d) {
    if (!d) return;
    /* Derive the cross-products the forward expects. */
    if (d->ssm_k_heads > 0 && d->ssm_d_state > 0)
        d->key_dim = d->ssm_d_state * d->ssm_k_heads;
    if (d->ssm_k_heads > 0 && d->ssm_v_heads > 0 && d->ssm_d_state > 0) {
        d->conv_dim = d->key_dim * 2 + (d->ssm_d_state * d->ssm_v_heads);
        /* value_dim is the SSM value-projection output width = v_heads * d_state.
           Without this, VALUE_DIM stays 0 -> v_conv is a 0-byte alloc in
           wubu_ssm_forward -> SIGSEGV in wubu_ssm_chunked_recurrence. Mirrors the
           derivation already done in wubu_dims_default() (d.value_dim = d.ssm_d_state * d.ssm_v_heads). */
        d->value_dim = d->ssm_d_state * d->ssm_v_heads;
    }
    if (d->gqa_kv_heads > 0 && d->gqa_head_dim > 0)
        d->gqa_kv_dim = d->gqa_kv_heads * d->gqa_head_dim;
    /* MLA derived: head_dim_full = head_dim + rope_head_dim */
    if (d->rope_head_dim > 0 && d->gqa_head_dim > 0)
        d->head_dim_full = d->gqa_head_dim + d->rope_head_dim;
    else if (d->gqa_head_dim > 0)
        d->head_dim_full = d->gqa_head_dim * 2; /* fallback: no RoPE split */
}

void wubu_dims_default(void) {
    wubu_dims_t d;
    d.d_model     = 2048;
    d.ssm_d_state = 128;
    d.ssm_k_heads = 16;
    d.ssm_v_heads = 32;
    d.conv_kernel = 4;
    d.dt_rank     = 32;
    d.gqa_q_heads  = 16;
    d.gqa_kv_heads = 2;
    d.gqa_head_dim = WUBU_DIMS_DEFAULT_HEAD_DIM;
    /* MLA defaults (DeepSeek-V2 style: q_lora=1536, kv_lora=512, rope=64) */
    d.q_lora_rank = 1536;
    d.kv_lora_rank = 512;
    d.rope_head_dim = 64;
    /* key_dim / conv_dim / gqa_kv_dim / value_dim / head_dim_full derived by finalize */
    wubu_dims_finalize(&d);
    WUBU_DIMS = d;
    wubu_dims_sync_gpu();
}
