/* test_vk_q20probe: timing of wubu_vk_q20_group slab upload (pack) vs dispatch.
 * One expert slab: 2304 rows x 1152 in, Q2_0 324B/row. First call uploads+packs,
 * repeat calls are cache hits. Decides whether GPU-resident expert slabs can pay
 * pack cost once off the critical path (2026-12-09). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "wubu_vk_lane.h"

static double now_us(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e6+t.tv_nsec*1e-3; }

int main(void)
{
    const int NROW=2304, NIN=1152, RB=324;
    unsigned char *rows=malloc((size_t)NROW*RB);
    float *x=malloc(sizeof(float)*NIN), *y=malloc(sizeof(float)*NROW);
    srand(999);
    for(size_t i=0;i<(size_t)NROW*RB;i++) rows[i]=(unsigned char)(rand()&0x3f);
    for(int i=0;i<NIN;i++) x[i]=(rand()/(float)RAND_MAX-0.5f)*0.2f;
    const int idx0[1]={0};
    const float *xs[1]={x}; float *ys[1]={y};
    double t0=now_us();
    int rc=wubu_vk_q20_group(424242001LL, rows, NROW, NIN, idx0, 1, NROW, xs, ys);
    double t1=now_us();
    int rc2=wubu_vk_q20_group(424242001LL, rows, NROW, NIN, idx0, 1, NROW, xs, ys);
    double t2=now_us();
    /* 8 fresh slabs (one visit worth), first touch */
    double t3=now_us();
    for(int k=0;k<8;k++){
        unsigned char *r2=malloc((size_t)NROW*RB);
        memset(r2, 0x20+k, (size_t)NROW*RB);
        double _t=now_us(); int _rc=wubu_vk_q20_group(424243000LL+k, r2, NROW, NIN, idx0, 1, NROW, xs, ys); printf("slab %d %.1fus rc=%d\n",k,now_us()-_t,_rc); if(_rc!=0){printf("FAIL slab %d\n",k);return 1;}
        free(r2);
    }
    double t4=now_us();
    int nf=0; for(int i=0;i<NROW;i++) if(!isfinite(y[i])) nf++;
    printf("Q20PROBE rc=%d first=%.1fus repeat=%.1fus 8fresh=%.1fus finite_bad=%d\n",
           rc, t1-t0, t2-t1, t4-t3, nf);
    printf("RESULT %s\n", (rc==0&&rc2==0&&nf==0)?"PASS":"FAIL");
    return (rc==0&&rc2==0&&nf==0)?0:1;
}
