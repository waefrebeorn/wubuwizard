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


/* --- in2_quant.c: quantised row kernels, block geometry forwarder, and the mv arena --- */
#ifndef IN2_GPU_MIN_ROWS
/* Rows below which one dispatch per tensor costs more than it saves (was defined in the forward). */
#define IN2_GPU_MIN_ROWS (1 << 8)

#endif
typedef float (*in2_dot_row_fn)(const uint8_t *, const float *, int);
extern long in2_cpu_rows_ty[64];
extern double in2_cpu_sec[64], in2_cpu_elems[64];
int in2_blk_elems(int ty);
long in2_gemv_min_macs(void);
int wubu_in2_threads(void);
const unsigned char *wubu_inkling2_map_ptr(gguf_ctx *, const wubu_in2_tensor_t *);
const unsigned char *wubu_inkling2_map_ptr_n(gguf_ctx *, const wubu_in2_tensor_t *, size_t);
int in2_rows_q8_nt(int ty, const void *w, int64_t rb, int n_in, int n_out, const float *X, int nt, float *Y);
int in2_rows_q8(int ty, const void *w, int64_t rb, int n_in, int n_out, const float *X, float *Y);
int in2_matvec_nt3(gguf_ctx *ctx, const wubu_in2_tensor_t *ct0, const float *x0, int n0, float *y0,
                   const wubu_in2_tensor_t *ct1, const float *x1, int n1, float *y1,
                   const wubu_in2_tensor_t *ct2, const float *x2, int n2, float *y2, int n_in);
void in2_gemv_rows(int nt, int n_in, int n_out, int64_t rb, const uint8_t *src, const float *X, float *Y, in2_dot_row_fn dot, int ty);
void *mv_alloc(size_t n);
void mv_release(void *q);
void in2_mv_reset(void);


/* --- in2_tensor.c: whole-tensor dequantise, the dq once-cache, embed --- */
extern int g_force_cache;
int in2_dq_force_begin(void);
void in2_dq_force_end(int saved);
extern int in2_dq_n;
extern size_t in2_dq_bytes;
extern long in2_dq_miss;
extern unsigned long long in2_dq_produced, in2_dq_copied, in2_dq_fast_calls, in2_dq_borrow_hit, in2_dq_borrow_miss;
float *in2_tensor_to_f32(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t *n_out);
const float *in2_tensor_borrow(gguf_ctx *ctx, const wubu_in2_tensor_t *t);
int in2_embed(gguf_ctx *ctx, const wubu_inkling2_model_t *m, const wubu_inkling2_cfg_t *cfg, int token, float *out);


/* --- in2_state.c: KV/stream/state/conv helpers and the state they own --- */
#include "wubu_inkling2_kv.h"
#define IN2_MAX_STREAMS 8
typedef struct { in2_kv_t *kv; in2_kv_t *kv2; int base; } in2_stream_t;
extern in2_kv_t *g_kv, *g_kv2;
extern int g_visit, g_kv_pos, g_kv_window, g_stream_cur;
extern in2_kv_t g_boot2[IN2_MAX_STREAMS];
extern in2_stream_t g_streams[IN2_MAX_STREAMS];
extern const int *g_conv_ids;
int in2_stream_attach(int i, in2_kv_t *kv, in2_kv_t *kv2, int base);
int in2_stream_use(int i);
int in2_stream_current(void);
int in2_stream_new(int base);
int in2_stream_base(void);
int in2_probe_rows(int pos, float *out, int stride, int *out_dim);
void in2_conv_set_ids(const int *ids);
void in2_conv_one(in2_kv_t *kvc, int vvis, int which, const float *x, int ch, const float *w, int k, float *out);
void in2_conv_stream(in2_kv_t *kvc, int vvis, int which, const float *x, int n_tok, int ch, const float *w, int k, float *out);
void in2_kv_attach(in2_kv_t *kv, int pos0);

/* Forward-local thresholds the literal budget counts in the .c: named here, next to the other seam facts. */
enum { IN2_ROWMIN_DEFAULT = 256, IN2_GEMMF16_MIN_TOK = 256 };

#endif
