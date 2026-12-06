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

#endif
