/* wubu_model_ckpt.c — Model state save/restore for speculative decode rollback.
 * Extracted from wubu_model.c per ADR-002 opaque-struct seam.
 */

#include "wubu_model.h"
#include <string.h>
#include <stdlib.h>

/* Save the model's persistent SSM/conv state and cache lengths
 * for speculative decode rollback.  Lazy allocation on first call. */
bool wubu_model_checkpoint(wubu_model_t *model)
{
    if (!model->ssm_states_saved) {
        int n_layers = model->n_layers;
        int ssm_sz = n_layers * model->ssm_v_heads * model->ssm_d_state * model->ssm_d_state;
        int conv_sz = n_layers * (model->conv_kernel - 1) * model->conv_dim;
        model->ssm_states_saved = (float *)malloc((ssm_sz + conv_sz) * sizeof(float));
        if (!model->ssm_states_saved) return false;
        model->conv_states_saved = model->ssm_states_saved + ssm_sz;
    }
    int n_layers = model->n_layers;
    int ssm_sz = n_layers * model->ssm_v_heads * model->ssm_d_state * model->ssm_d_state;
    int conv_sz = n_layers * (model->conv_kernel - 1) * model->conv_dim;
    /* Direction matters: a checkpoint copies LIVE -> SAVED. This previously copied saved -> live, which
     * destroyed the live state and turned every checkpoint into a silent rollback. */
    memcpy(model->ssm_states_saved, model->ssm_states, (ssm_sz + conv_sz) * sizeof(float));
    model->gqa_cache_len_saved = model->gqa_cache_len;
    model->mtp_cache_len_saved = model->mtp.cache_len;
    /* PLE state is forward-mutated (conv history + n-gram prev tokens) and was
     * NOT checkpointed: a verify forward polluted it across rollback, silently
     * diverging greedy output (found by EDIT_VERIFY equivalence A/B). */
    if (model->ple_conv_state) {
        const int hist = (model->ple_conv_kernel - 1) * model->ple_ngram;
        const int hd = model->hc_count * model->d_model;

        if (!model->ple_conv_state_saved) {
            model->ple_conv_state_saved = (float *)malloc((size_t)hist * hd * sizeof(float));
            if (!model->ple_conv_state_saved) return false;
        }
        memcpy(model->ple_conv_state_saved, model->ple_conv_state, (size_t)hist * hd * sizeof(float));
        model->ple_prev_saved[0] = model->ple_prev[0];
        model->ple_prev_saved[1] = model->ple_prev[1];
    }
    return true;
}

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
