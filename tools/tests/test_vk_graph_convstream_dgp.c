/* test_vk_graph_convstream_dgp: slice 7g-d. ONE conv_stream_dgp CB replays at gp=5 then
 * gp=6 (gp buffer rewritten): append x to ring slot, ring-conv. References: immediate
 * wubu_vk_shortconv_ring over host rings appended in lockstep. Bit-exact expected. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "wubu_vk_lane.h"
static double now_us(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e6+t.tv_nsec*1e-3; }
int main(void)
{
    const int D=512, CAP=4, K=4;
    float *ring0=malloc(sizeof(float)*(size_t)D*CAP), *w=malloc(sizeof(float)*(size_t)D*K);
    float *x1=malloc(sizeof(float)*D), *x2=malloc(sizeof(float)*D);
    float *o1=malloc(sizeof(float)*D), *o2=malloc(sizeof(float)*D);
    float *r1=malloc(sizeof(float)*D), *r2=malloc(sizeof(float)*D);
    float *ringH=malloc(sizeof(float)*(size_t)D*CAP);
    srand(777001);
    for(int i=0;i<D*CAP;i++) ring0[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;
    for(int i=0;i<D*K;i++) w[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;
    for(int i=0;i<D;i++){x1[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;x2[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;}
    memcpy(ringH,ring0,sizeof(float)*(size_t)D*CAP);
    const int GP1=5, GP2=6;
    memcpy(ringH+(size_t)(GP1%CAP)*D,x1,sizeof(float)*D);
    if(wubu_vk_shortconv_ring(ringH,CAP,GP1,D,w,K,r1)!=1){printf("FAIL imm1\n");return 1;}
    memcpy(ringH+(size_t)(GP2%CAP)*D,x2,sizeof(float)*D);
    if(wubu_vk_shortconv_ring(ringH,CAP,GP2,D,w,K,r2)!=1){printf("FAIL imm2\n");return 1;}

    vk_graph_t *g=wubu_vk_graph_new(); if(!g){printf("FAIL new\n");return 1;}
    float *xb=NULL,*rb=NULL,*wb=NULL,*ob=NULL,*gb=NULL,*cb=NULL;
    uint64_t hxb=wubu_vk_graph_buf(g,sizeof(float)*D,1,&xb);
    uint64_t hrb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)D*CAP,1,&rb);
    uint64_t hwb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)D*K,1,&wb);
    uint64_t hob=wubu_vk_graph_buf(g,sizeof(float)*D,1,&ob);
    uint64_t hgb=wubu_vk_graph_buf(g,8,1,&gb);
    uint64_t hcb=wubu_vk_graph_buf(g,sizeof(float)*D,0,&cb);
    if(!hxb||!hrb||!hwb||!hob||!hgb||!hcb){printf("FAIL buf\n");return 1;}
    memcpy(rb,ring0,sizeof(float)*(size_t)D*CAP); memcpy(wb,w,sizeof(float)*(size_t)D*K);
    *(uint32_t*)gb=GP1; ((uint32_t*)gb)[1]=(uint32_t)CAP;
    if(!wubu_vk_graph_begin(g)){printf("FAIL begin\n");return 1;}
    if(wubu_vk_graph_rec_conv_stream_dgp(g,hxb,hrb,hwb,hob,hgb,CAP,D,K)!=1){printf("FAIL rec\n");return 1;}
    if(!wubu_vk_graph_end(g)){printf("FAIL end\n");return 1;}
    wubu_vk_graph_set_io(g,xb,sizeof(float)*D,ob,sizeof(float)*D);
    if(wubu_vk_graph_replay_io(g,x1,o1)!=1){printf("FAIL replay1\n");return 1;}
    *(uint32_t*)gb=GP2; ((uint32_t*)gb)[1]=(uint32_t)CAP;
    if(wubu_vk_graph_replay_io(g,x2,o2)!=1){printf("FAIL replay2\n");return 1;}
    int fails=0;
    { double m1=0,m2=0; int nb=0;
      for(int k=0;k<D;k++){double d=fabs((double)o1[k]-r1[k]); if(d>m1)m1=d; d=fabs((double)o2[k]-r2[k]); if(d>m2)m2=d; if(!isfinite(o1[k])||!isfinite(o2[k]))nb++;}
      printf("%s convstream_dgp gp=%d (maxabs %.3e)\n",m1<=1e-6?"PASS":"FAIL",GP1,m1);
      printf("%s convstream_dgp gp=%d (maxabs %.3e)\n",m2<=1e-6?"PASS":"FAIL",GP2,m2);
      printf("nonfinite=%d\n",nb);
      fails += !(m1<=1e-6&&m2<=1e-6&&nb==0);
    }
    { double t0=now_us(); for(int i=0;i<50;i++) if(wubu_vk_graph_replay_io(g,x1,o1)!=1){printf("FAIL timed\n");return 1;}
      printf("TIMING graph convstream_dgp %.1f us/op\n",(now_us()-t0)/50.0); }
    printf(fails?"RESULT FAIL\n":"RESULT PASS\n");
    return fails!=0;
}
