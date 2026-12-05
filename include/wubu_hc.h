#ifndef WUBU_HC_H
#define WUBU_HC_H

#ifdef __cplusplus
extern "C" {
#endif

/* Qwen4 hyper-connection pre-mix: four parallel residual streams -> one [n_embd] view.
 *   x [hc][n_embd], gamma [hc][n_embd] (stream-major: gamma[c*n_embd + i] -- what a GGUF {n_embd,hc} tensor
 *                                  stores; NOT [n_embd][hc], which is stream-minor and reads as a different model),
 *   w_down_inject [hc_lr+hc][hc*n_embd], w_up [hc*n_embd][hc_lr]
 *   mixed [n_embd], inject_out [hc], scratch >= hc*n_embd + hc_lr + hc + hc_lr + hc*n_embd floats
 * Qwen4: n_embd 2048, hc 4, hc_lr 256. */
int wubu_hc_mix(const float *x, const float *gamma, const float *w_down_inject, const float *w_up,
                float *mixed, float *inject_out, float *scratch,
                int n_embd, int hc, int hc_lr, float eps);
int wubu_hc_mix_ref(const float *x, const float *gamma, const float *w_down_inject, const float *w_up,
                    float *mixed, float *inject_out, float *scratch,
                    int n_embd, int hc, int hc_lr, float eps);

/* Combine: out[s] = residual[s] + block_out * (2*sigmoid(inject[s])). Zero injection => plain residual add. */
int wubu_hc_combine(const float *residual, const float *block_out, const float *inject, float *out,
                    int n_embd, int hc);

#ifdef __cplusplus
}
#endif
#endif
