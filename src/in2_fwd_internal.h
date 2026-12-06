#ifndef IN2_FWD_INTERNAL_H
#define IN2_FWD_INTERNAL_H
#include <stdio.h>
#include "wubu_inkling2.h"
/* Seams between wubu_inkling2_fwd.c and its leaves. A leaf may only see what is declared here. */

/* --- in2_cuda_sidecar.c: the CUDA module handle, and the f16 sidecar lane that feeds it --- */
void *wubu_cuda_mod(const char *path);              /* open once, return the one handle */
void *wubu_cuda_proc(void *handle, const char *sym);
void *wubu_cuda_mod_handle(const char *hint);

int  in2_f16_lookup(const char *name, void **buf, long long *len);
int  in2_f16_dispatch(long long ident, const void *w, long long wbytes,
                      const float *x, int K, float *y, int n_out);
int  in2_f16_dispatch_m(long long ident, const void *w, long long wbytes,
                        const float *x, int M, int K, float *y, int n_out);


/* --- in2_probe.c: the wall clock, the matvec census, and the dump helper --- */
double in2_now(void);
const char *in2_dumpdir(void);
FILE *in2_dumpf(const char *name);
void in2_tot_add(int ni, int no);
void in2_tot_done(void);
void in2_shp_add(int ni, int no, int ty, double sec);
void in2_cs_add2(int entry, const wubu_in2_tensor_t *t, int ni, int no, double sec);
void in2_cs_report(void);


/* --- in2_attn.c: attention-side numeric helpers (stateless; the statics that were here are gone) --- */
float in2_dot_f32_avx2(const float *a, const float *b, int n);
void in2_saxpy_avx2(float *y, const float *x, float a, int n);
int in2_avx2(void);
float in2_attn_dot(const float *a, const float *b, int n);
void in2_attn_accum(float *y, const float *x, float a, int n);
void in2_matvec_avx2(const float *W, const float *x, int n_in, int n_out, float *y);
int in2_have_avx2(void);
void in2_matvec(const float *W, const float *x, int n_in, int n_out, float *y);
void in2_shortconv(const float *x, int n_tok, int channels, const float *w, int k, float *out);
void in2_l2_clip(float *x, const float *scale, int n_head, int dim, float threshold);
void in2_rel_bias_table(const float *rel_states, const float *P, int n_head, int d_rel, int extent, float *bias);
int in2_dequant_slice(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t elem_off, int64_t n_elems, float *dst);
float in2_softcap(float x, float c);
void in2_expert_act(const float *gate, const float *up, int n, float *out);
void in2_expert_act_s(const float *gate, const float *up, int n, float *out, float s);
int in2_router(const float *x, const float *W, const float *corr_bias, int n_expert, int d_model,
               int top_k, float scale, int *idx, float *w);
void in2_softmax_sink(const float *logits, int n_key, float sink, float *alpha);
void in2_matvec_row_major(const float *W, const float *x, int n_in, int n_out, float *y);

#endif
