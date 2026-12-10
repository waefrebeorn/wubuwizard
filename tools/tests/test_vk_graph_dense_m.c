/* test_vk_graph_dense_m.c -- recorded rec_dn (gemm_m-class) as dense projection
 * vs wubu_vk_matvec immediate, engine dims (NIN=2304 -> QDIM=4096, ty16 IQ2_XXS).
 * Kernel-parity probe for CB body legs: if exec matches immediates, CB body can
 * swap bt+dot1 legs for recorded gemm_m legs. Nonfinite compare is FAIL. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "wubu_vk_lane.h"

static double now_us(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec*1e6+ts.tv_nsec/1e3; }

int main(void){
    const int NIN=2304, QDIM=4096, TY=16;
    const int64_t TID=0xD0000001LL;
    const size_t wbytes=(size_t)(NIN/256)*66*QDIM; /* IQ2_XXS 66B/256 */
    uint8_t *W=malloc(wbytes);
    float *x1=malloc(sizeof(float)*NIN), *x2=malloc(sizeof(float)*NIN);
    float *ref1=malloc(sizeof(float)*QDIM), *ref2=malloc(sizeof(float)*QDIM);
    float *g1=malloc(sizeof(float)*QDIM), *g2=malloc(sizeof(float)*QDIM);
    if(!W||!x1||!x2||!ref1||!ref2||!g1||!g2){printf("FAIL alloc\n");return 1;}
    srand(4242);
    for(size_t i=0;i<wbytes;i++)W[i]=(uint8_t)(rand()&0xFF);
    for(int i=0;i<NIN;i++){x1[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f; x2[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;}

    { int z0[1]={0};
      if(wubu_vk_iq2_group_m(TID,W,QDIM,NIN,z0,1,QDIM,1,x1,ref1)!=0){printf("FAIL ref1 group_m\n");return 1;}
      if(wubu_vk_iq2_group_m(TID,W,QDIM,NIN,z0,1,QDIM,1,x2,ref2)!=0){printf("FAIL ref2 group_m\n");return 1;} }

    vk_graph_t *gp=wubu_vk_graph_new();
    if(!gp){printf("FAIL graph new\n");return 1;}
    uint64_t hx=wubu_vk_graph_buf(gp,sizeof(float)*NIN,1,NULL);
    uint64_t hy=wubu_vk_graph_buf(gp,sizeof(float)*QDIM,1,NULL);
    uint64_t he=wubu_vk_graph_buf(gp,sizeof(uint32_t),1,NULL);
    float *mx=(float*)wubu_vk_graph_buf_map(gp,hx);
    uint32_t *me=(uint32_t*)wubu_vk_graph_buf_map(gp,he);
    if(!mx||!me){printf("FAIL map\n");return 1;}
    me[0]=0;
    if(!wubu_vk_graph_begin(gp)){printf("FAIL begin\n");return 1;}
    if(wubu_vk_graph_rec_dense_m(gp,TID,W,TY,QDIM,NIN,QDIM,hx,hy)!=1){printf("FAIL rec_dense_m\n");return 1;}
    wubu_vk_graph_rec_barrier(gp);
    if(!wubu_vk_graph_end(gp)){printf("FAIL end\n");return 1;}
    wubu_vk_graph_set_io(gp,hx,sizeof(float)*NIN,hy,sizeof(float)*QDIM);

    { int z0[1]={0}; double t0=now_us(); for(int i=0;i<50;i++) if(wubu_vk_iq2_group_m(TID,W,QDIM,NIN,z0,1,QDIM,1,x1,ref1)!=0){printf("FAIL timed ref\n");return 1;}
      printf("TIMING imm group_m %.1f us/op\n",(now_us()-t0)/50.0); }
    if(wubu_vk_graph_replay_io(gp,x1,g1)!=1){printf("FAIL replay1\n");return 1;}
    if(wubu_vk_graph_replay_io(gp,x2,g2)!=1){printf("FAIL replay2\n");return 1;}
    double m1=0,m2=0; int nb=0;
    for(int k=0;k<QDIM;k++){ double d=fabs((double)g1[k]-ref1[k]); if(d>m1)m1=d; d=fabs((double)g2[k]-ref2[k]); if(d>m2)m2=d;
        if(!isfinite(g1[k])||!isfinite(ref1[k])||!isfinite(g2[k])||!isfinite(ref2[k]))nb++; }
    const int e1=m1<2e-3, e2=m2<2e-3;
    printf("g1[0..3]=%.4g %.4g %.4g %.4g ref1[0..3]=%.4g %.4g %.4g %.4g\n",g1[0],g1[1],g1[2],g1[3],ref1[0],ref1[1],ref1[2],ref1[3]);
    for(int k2=0;k2<4096;k2++) if(g1[k2]==ref1[k2]) {printf("exact match at %d\n",k2); break;}
    {int nz=0; for(int k2=0;k2<QDIM;k2++) if(g1[k2]!=0.0f) nz++; printf("g1 nonzero=%d\n",nz);}
    printf("%s dense_m replay1 vs matvec (maxabs %.3e < 2e-3)\n",e1?"PASS":"FAIL",m1);
    printf("%s dense_m replay2 vs matvec (maxabs %.3e < 2e-3)\n",e2?"PASS":"FAIL",m2);
    printf("nonfinite=%d\n",nb);
    { double t0=now_us(); for(int i=0;i<50;i++) if(wubu_vk_graph_replay_io(gp,x1,g1)!=1){printf("FAIL timed\n");return 1;}
      printf("TIMING graph dense_m %.1f us/op\n",(now_us()-t0)/50.0); }
    if(!e1||!e2||nb){printf("RESULT FAIL\n");return 1;}
    printf("RESULT PASS\n"); return 0;
}
