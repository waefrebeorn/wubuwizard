
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>
void dot_row_q2_0(const unsigned char *data, const float *x, long n_elems, float *out);
float q2_0_dot_q8(const unsigned char *data, const signed char *xq, const float *xsc, long n_elems);
void q2_quant_act32(const float *x, long n, signed char *q, float *sc);
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}
int main(int argc,char**argv){
    const long n=(argc>1)?atol(argv[1]):2304, rows=(argc>2)?atol(argv[2]):4096;
    const long nb=n/64;
    unsigned char *w=malloc((size_t)rows*nb*18);
    float *x=malloc(sizeof(float)*n),*xr=malloc(sizeof(float)*n);
    signed char *xq=malloc((size_t)n); float *xsc=malloc(sizeof(float)*(n/32));
    float *yr=malloc(sizeof(float)*rows),*yq=malloc(sizeof(float)*rows);
    srand(99);
    for(long i=0;i<rows*nb*18;i++) w[i]=(unsigned char)(rand()&0xFF);
    for(long i=0;i<n;i++) x[i]=((float)rand()/RAND_MAX-0.5f)*3.0f;
    q2_quant_act32(x,n,xq,xsc);
    for(long i=0;i<n;i++) xr[i]=(float)xq[i]*xsc[i/32];
    for(long r=0;r<rows;r++) dot_row_q2_0(w+r*nb*18,xr,n,&yr[r]);
    for(long r=0;r<rows;r++) yq[r]=q2_0_dot_q8(w+r*nb*18,xq,xsc,n);
    double mx=0,mrel=0;
    for(long r=0;r<rows;r++){ double d=fabs(yr[r]-yq[r]); if(d>mx)mx=d; double rel=d/(fabs(yr[r])>1e-9?fabs(yr[r]):1.0); if(rel>mrel)mrel=rel; }
    printf("STRUCTURAL maxabs=%.3e maxrel=%.3e\n",mx,mrel);
    double tr=1e9,tq=1e9;
    for(int i=0;i<3;i++){
        double t0=now(); for(long r=0;r<rows;r++) dot_row_q2_0(w+r*nb*18,x,n,&yr[r]); double t1=now();
        for(long r=0;r<rows;r++) yq[r]=q2_0_dot_q8(w+r*nb*18,xq,xsc,n); double t2=now();
        if(t1-t0<tr)tr=t1-t0; if(t2-t1<tq)tq=t2-t1;
    }
    printf("SPEED f32=%.2f ms (%.2f G/s)  q8=%.2f ms (%.2f G/s)  ratio=%.2fx\n",
        tr*1e3,(double)rows*n/tr/1e9,tq*1e3,(double)rows*n/tq/1e9,tr/tq);
    return 0;
}
