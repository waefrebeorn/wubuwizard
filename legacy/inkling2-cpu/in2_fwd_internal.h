void in2_stinky_die(const char *site, int ty);   /* in in2_lane.c; CPU-stinky crash gate */
#ifndef IN2_FWD_INTERNAL_H
#define IN2_FWD_INTERNAL_H
#include <stdio.h>
#include <time.h>
#include "wubu_inkling2.h"
/* Seams between wubu_inkling2_fwd.c and its leaves. A leaf may only see what is declared here. */

/* --- CUDA sidecar: QUARANTINED 2026-12-06 to src/CUDA_STINKY_NOT_VULKAN/ ---
 * The dlopen handle + f16 dispatch declarations lived here (leaf 1). The forward now
 * carries decline-only shims of the same names; Vulkan is the GPU lane and no CUDA
 * code links into inkling_gen (make cuda_stinky_gate). */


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


/* --- in2_moe.c: MoE dispatch bodies (leaf 7) + the DN helpers/globals they share with the forward --- */
typedef struct {
    gguf_ctx *ctx;
    const wubu_in2_layer_t *L;
    const int *idx;
    int got, d, DFF, q2b, il;
    int64_t t;
    const float *x;
    float *g, *act, *eo;
    const float *gs;
} in2_moe_xargs;
int in2_moe_gpu_gate_up(gguf_ctx *ctx, wubu_in2_tensor_t *t, int64_t elem_off, const float *X, int nb, int n_out, int d, float *G, int ty);
void in2_moe_expert_one(const in2_moe_xargs *a, int k, int gu_done, int *bad);
int in2_moe_gpu_group(gguf_ctx *ctx, wubu_in2_tensor_t *t, const int *idx, int got, const float *x, float *G, int d, int n_out, int ty);
int in2_moe_gpu_group_u(gguf_ctx *ctx, wubu_in2_tensor_t *t, const int *idx, int got, const float *x, float *G, int d, int n_out, int ty, const int *epos, int n_entries, int n_pos);
int in2_moe_chain_visit(gguf_ctx *ctx, wubu_in2_layer_t *L, const int *idx, int got, const float *x, const float *gs, float *eo, int d, int DFF);
void in2_moe_gpu_probe(gguf_ctx *ctx, wubu_in2_tensor_t *t, int64_t elem_off, const float *X, int nb, int n_out, int d, const float *G_cpu, int layer, int expert, int ty);
int in2_gpu_moe_batch_res(int type, const int64_t *ids, const void *const *w, int n_exp, size_t wbytes_each, const void *act, int act_bytes, float *y, int K, int n_rows);
int in2_gpu_moe_batch(int type, const void *const *w, int n_exp, size_t wbytes_each, const void *act, int act_bytes, float *y, int K, int n_rows);
#define IN2_MAX_EXPERTS (1 << 8)   /* moved to the seam with leaf 7: batch scratch + router caps share it */
extern int in2_gpu_state;
extern long long in2_moe_path[8];
void moe_hist_dump(void);
extern const float *g_mv_eo;
extern int g_mv_on;
extern int g_dn_defer;
extern void *in2_gpu_batch_fn;
extern long in2_dn_vk_hits;
extern double g_ph[6];
extern int g_ph_on;
extern long in2_dn_grp_calls;

/* --- leaf 7 shared counters + phase-scope plumbing (definitions stay in the forward) --- */
#define IN2_TYPE_SLOTS (1 << 8)
extern long in2_cardn_card, in2_cardn_got, in2_cardn_zero, in2_cardn_calls, in2_dn_n, in2_coll_n;
extern long in2_moe_calls_all, in2_nt_calls;
extern long long g_ph_qcalls;
extern double in2_dn_stage_s, in2_tk_coll, in2_w_card;
extern double in2_dn_span0, in2_dn_span1, in2_tk_map, in2_tk_gcall;
extern int in2_dn_now, in2_dn_max;
extern double in2_ms_setup, in2_ms_free, in2_ms_route, in2_ms_gath, in2_ms_gu, in2_ms_act, in2_ms_dn, in2_ms_scat, in2_ms_acc;
extern double in2_tk_gu, in2_tk_act, in2_tk_dn, in2_tk_acc, in2_tk_route, in2_tk_region, in2_tk_zero;
extern double in2_moe_setup_sec, in2_moe_tail_sec;
extern double in2_ph_bytes[IN2_TYPE_SLOTS];
extern int wubu_vk_iq_group_union(int64_t, const void *, int, int, int, const int *, const int *, int, int, int,
                                  const float *, float *) __attribute__((weak));
typedef struct { double t0; int idx; } in2_ph_scope;
in2_ph_scope in2_ph_enter(int idx);
void in2_ph_finish(in2_ph_scope *s);
#define TKPH(i) do { const double _n = in2_now(); \
    if (omp_get_thread_num() == 0) in2_phase[i] += _n - _tkh; \
    _tkh = _n; } while (0)
#define IN2_PH_SCOPE(var, idx) in2_ph_scope var __attribute__((cleanup(in2_ph_finish))) = in2_ph_enter(idx)

/* --- leaf 7 remainder: card-open state, q2_0 group handle, moe call counters, dlopen shims --- */
extern int in2_moe_card_n;
extern int in2_moe_card_open;
extern void *in2_gpu_q2_0_grp;
extern long in2_moe_gpu_calls, in2_moe_cpu_calls;
typedef void *HMODULE;
/* CUDA-STINKY decline shims: definitions stay in the forward (one owner); the leaf's in2_cuda_mod
 * calls through these wrappers exactly as the forward's init cluster does. */
void *in2_dlopen_decline(const char *p);
void *in2_dlsym_decline(void *h, const char *n);
void *in2_dlopen_handle_decline(const char *n);
static inline HMODULE LoadLibraryA(const char *p) { return (HMODULE) in2_dlopen_decline(p); }
static inline void *GetProcAddress(HMODULE h, const char *n) { return in2_dlsym_decline((void *) h, n); }
static inline HMODULE GetModuleHandleA(const char *n) { return (HMODULE) in2_dlopen_handle_decline(n); }

/* --- leaf 7 callees that stay in the forward --- */
void in2_gpu_init(void);
float *in2_tensor_to_f32(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t *n_out);   /* leaf 5 (in2_tensor.c) */
void *in2_cuda_mod(void);
int in2_nonfinite(float v);
const unsigned char *in2_expert_slab(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t elem_off,
                                     int ty, int n_in, int n_out, unsigned char *scratch, size_t *wbytes);

/* --- in2_lane.c callees/counters that stay in the forward + weak lane externs (leaf 8) --- */
int in2_iq_supports(int ty);
int in2_try_f16(const wubu_in2_tensor_t *t, int64_t elem_off, const float *x, int n_out, int n_in, float *y);
int in2_try_f16_m(const wubu_in2_tensor_t *t, const float *x, int nt, int n_out, int n_in, float *y);
int in2_rows_parallel(int ty, const void *w, size_t rb, int n, const void *const *act, int nt, float *const *out, int n_out);
int in2_ty_verified(int ty);
int in2_gpu_resident(int type, const void *w, size_t wbytes, const void *act, int act_bytes, float *y, int K, int n_cols, int64_t stride);
int in2_gpu_resident_id(int type, int64_t ident, const void *w, size_t wbytes, const void *act, int act_bytes, float *y, int K, int n_cols, int64_t stride);
void in2_stage_note(const wubu_in2_tensor_t *t, int64_t n_out, int64_t n_in);
int in2_kernels_enabled(void);
extern double in2_ty_sec[IN2_TYPE_SLOTS];
extern long in2_ty_calls[IN2_TYPE_SLOTS];
extern long in2_dn42_map, in2_dn42_copy;
extern double in2_ty_macs[IN2_TYPE_SLOTS];
extern long g_q14_hit, g_q14_miss, g_q14_calls, g_q14_ntsum, g_q14_nested, g_q14_q8;
extern double g_q14_macs, g_q14_sec, g_q14_map_sec, g_q14_pre;
extern long g_head_calls;
extern double g_head_sec;
extern double in2_nt_read_sec, in2_nt_kern_sec, in2_nt_act_sec;
extern long in2_nt_unmapped;
extern long in2_ent_calls[8];
extern double in2_ent_sec[8];
extern long g_t22_calls, g_t22_mmap;
extern double g_t22_fetch, g_t22_dot;
extern double g_ph_ty[64];
extern long g_ph_tyn[64];
extern double g_ph_exty[IN2_TYPE_SLOTS];
extern long g_ph_extyn[IN2_TYPE_SLOTS];
extern long long g_eg_try, g_eg_nosym, g_eg_noraw, g_eg_nomap, g_eg_ok;
extern double in2_gpu_sec;
extern long in2_gpu_calls;
extern void *in2_gpu_iq1s_fn;
extern long g_q8_map_hit, g_q8_map_miss;
extern int wubu_vk_q8_matvec(int64_t, const void *, int, int, const float *, float *) __attribute__((weak));
extern void wubu_vk_stats(long *, long *, long *, double *, double *) __attribute__((weak));
extern int wubu_vk_matvec(int64_t, const void *, int, int, int, const float *, float *) __attribute__((weak));
extern int wubu_vk_matvec_multi(int64_t, const void *, int, int, int, const float *, int, float *) __attribute__((weak));
extern int wubu_vk_matvec_tiled(int64_t, const void *, int, int, int, const float *, int, float *) __attribute__((weak));
extern int wubu_vk_matvec_bt_stream(const void *, int, int, int, const float *, int, float *) __attribute__((weak));
/* The group/collect/Q2_0 entries had NO declaration here at all, so five call sites were implicit (warnings that C11
 * only tolerates by extension). Declared weak with the header's exact types: same reason as the three above. */
extern int wubu_vk_iq_group_begin(int64_t, const void *, int, int, int, const int *, int, int, const float *) __attribute__((weak));
extern int wubu_vk_iq_supports(int) __attribute__((weak));
extern int wubu_vk_iq_group_np(int64_t, const void *, int, int, int, const int *, int, int, const float *, int, float *);
extern int wubu_vk_iq_group_union(int64_t, const void *, int, int, int, const int *, const int *, int, int, int,
                                  const float *, float *) __attribute__((weak));
extern int wubu_vk_iq_group(int64_t, const void *, int, int, int, const int *, int, int, const float *, float *) __attribute__((weak));
extern int wubu_vk_iq_group_collect(float *) __attribute__((weak));
extern int wubu_vk_q20_group(int64_t, const void *, int, int, const int *, int, int,
                             const float *const *, float **) __attribute__((weak));

/* --- in2_sliding.c callees that stay in the forward (leaf 10) --- */
void in2_rmsnorm(const float *x, const float *w, int n, float eps, float *out);
void in2_rmsnorm_unweighted(const float *x, int n, float eps, float *out);
void in2_mix(const float *blocks, int n_blocks, int block_stride, int pos_off, const float *partial, const float *queries, int n_q, int d, float eps, float *out);
void in2_message_gate(const float *h, const float *message, const float *down, const float *forget, const float *msgp, int d, int rank, float eps, float *out);
void in2_region_tick(int id);
extern double in2_arq_sec, in2_alloc_sec, in2_moe_prep_sec, in2_kvproj_sec;
extern long in2_moe_calls_ext;
extern double g_q_norm, g_q_mm, g_q_clip, g_q_gate, g_q_rms;
extern long g_q_calls;
extern int g_q_rank;
extern double g_ap[3];
extern int g_ap_on, g_ap_armed;
extern double in2_kvconv_sec, in2_mixfn_sec, in2_tail_sec;
extern long in2_arq_calls;
extern double in2_phase[8];
extern clock_t _tk;
extern double _tkh;
int in2_kv_enabled(void);
void in2_ap_report(void);
extern void *in2_gpu_batch_res_fn;

/* --- in2_layer.c state (leaf 11): definitions in the leaf, read by in2_dump_counters --- */
extern double in2_mix_t[3];
extern long in2_mix_n, in2_mix_blk;
extern double in2_gate_sec;
extern long in2_gate_n;
extern long long in2_rows_macs;

/* --- in2_phase.c (leaf 12) --- */
void in2_ph_dump(void);
extern long wubu_vk_rows_ty[64];
extern long in2_resid_hits, in2_resid_miss;
extern double in2_gpu_gemm_sec;
extern long in2_gpu_gemm_calls;

/* --- in2_init.c (leaf 13) --- */
extern void *in2_gpu_res_fn;
extern void *in2_gpu_res_id_fn;
extern void *in2_gpu_batch_res_fn;
#endif
