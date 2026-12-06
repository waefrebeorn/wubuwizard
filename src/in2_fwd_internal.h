#ifndef IN2_FWD_INTERNAL_H
#define IN2_FWD_INTERNAL_H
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

#endif
