/* wubu_model_rollback.c — Restore the model to the saved checkpoint state
 * (rollback side of the ckpt seam). Extracted from wubu_model_ckpt.c;
 * behavior byte-identical. */

#include "wubu_model.h"
#include <string.h>

/* Restore the model to the saved checkpoint state. */
void wubu_model_rollback(wubu_model_t *model)
{
    if (!model->ssm_states_saved) return;
    int n_layers = model->n_layers;
    int ssm_sz = n_layers * model->ssm_v_heads * model->ssm_d_state * model->ssm_d_state;
    int conv_sz = n_layers * (model->conv_kernel - 1) * model->conv_dim;
    memcpy(model->ssm_states, model->ssm_states_saved, (ssm_sz + conv_sz) * sizeof(float));
    model->gqa_cache_len = model->gqa_cache_len_saved;
    model->mtp.cache_len = model->mtp_cache_len_saved;
    if (model->ple_conv_state && model->ple_conv_state_saved) {
        const int hist = (model->ple_conv_kernel - 1) * model->ple_ngram;
        const int hd = model->hc_count * model->d_model;
        memcpy(model->ple_conv_state, model->ple_conv_state_saved, (size_t)hist * hd * sizeof(float));
        model->ple_prev[0] = model->ple_prev_saved[0];
        model->ple_prev[1] = model->ple_prev_saved[1];
    }
}
