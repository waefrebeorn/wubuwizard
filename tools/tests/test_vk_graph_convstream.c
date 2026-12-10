/* test_vk_graph_convstream: slice-7b graph record of the conv_stream decode step
 * (append x to ring slot gp%cap + ring shortconv -> conv, then residual addvec h+conv)
 * must reproduce the immediate entry sequence BIT-EXACTLY for two replays at GP,
 * and must agree with the CPU in2_kv_conv_row tap order to <1e-5.
 * Solar lesson kept: a bit-exact compare on a nonfinite buffer is a FAIL, not a pass. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "wubu_vk_lane.h"
static double now_us(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e6+t.tv_nsec*1e-3; }
static int all_finite(const float *v,int n){ for(int i=0;i<n;i++) if(!isfinite(v[i])) return 0; return 1; }
int main(void)
{
    const int D=512, CAP=4, K=4, GP=5, SLOT=GP%CAP;
    float *ring0=malloc(sizeof(float)*(size_t)CAP*D), *w=malloc(sizeof(float)*(size_t)D*K);
    float *h=malloc(sizeof(float)*D), *x1=malloc(sizeof(float)*D), *x2=malloc(sizeof(float)*D);
    float *ringI=malloc(sizeof(float)*(size_t)CAP*D), *cov=malloc(sizeof(float)*D);
    float *y1=malloc(sizeof(float)*D), *y2=malloc(sizeof(float)*D);
    float *g1=malloc(sizeof(float)*D), *g2=malloc(sizeof(float)*D), *cpu=malloc(sizeof(float)*D);
    if(!ring0||!w||!h||!x1||!x2||!ringI||!cov||!y1||!y2||!g1||!g2||!cpu){printf("FAIL alloc\n");return 1;}
    srand(777001);
    for(size_t i=0;i<(size_t)CAP*D;i++)ring0[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;
    for(size_t i=0;i<(size_t)D*K;i++)w[i]=(rand()/(float)RAND_MAX-0.5f)*0.4f;
    for(int i=0;i<D;i++){h[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;x1[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;x2[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;}
    memcpy(ringI,ring0,sizeof(float)*(size_t)CAP*D);
    /* immediate: append at SLOT, ring conv, residual h+conv (non-boundary rule) */
    const float *xs[2]={x1,x2}; float *ys[2]={y1,y2};
    for(int rep=0;rep<2;rep++){
        memcpy(ringI+(size_t)SLOT*D,xs[rep],sizeof(float)*D);
        if(wubu_vk_shortconv_ring(ringI,CAP,GP,D,w,K,cov)!=1){printf("FAIL imm ringconv rep%d\n",rep);return 1;}
        if(wubu_vk_addvec(h,cov,D,ys[rep])!=1){printf("FAIL imm addvec rep%d\n",rep);return 1;}
    }
    if(!all_finite(y1,D)||!all_finite(y2,D)){printf("FAIL imm nonfinite reference\n");return 1;}
    /* CPU tap-order reference for rep1: hist3 = ring rows GP-3..GP-1 (time order) before append */
    {   const float scale=1.0f/sqrtf((float)(K+1));
        for(int c=0;c<D;c++){ float acc=0.0f;
            for(int tap=0;tap<K;tap++){ const int age=K-1-tap;
                if(age==0){acc+=w[(size_t)c*K+tap]*x1[c];}
                else { const int p=GP-age; acc+=w[(size_t)c*K+tap]*ring0[(size_t)(p%CAP)*D+c]; } }
            cpu[c]=(acc+x1[c])*scale; }
    }
    /* decline check: cap < k must be refused (append would clobber the oldest tap) */
    vk_graph_t *gd=wubu_vk_graph_new();
    if(!gd){printf("FAIL graph_new decline\n");return 1;}
    if(!wubu_vk_graph_begin(gd)){printf("FAIL begin decline\n");return 1;}
    if(wubu_vk_graph_rec_conv_stream(gd,0,0,0,0,GP,3,D,K)==1){printf("FAIL cap<k not declined\n");return 1;}
    wubu_vk_graph_free(gd);
    printf("PASS cap<k declined\n");
    /* graph: conv_stream -> addvec(h,conv) */
    vk_graph_t *g=wubu_vk_graph_new();
    if(!g){printf("FAIL graph_new\n");return 1;}
    float *xbp=NULL,*rbp=NULL,*wbp=NULL,*hbp=NULL,*cobp=NULL,*obp=NULL;
    uint64_t xb=wubu_vk_graph_buf(g,sizeof(float)*D,1,&xbp);
    uint64_t rb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)CAP*D,1,&rbp);
    uint64_t wb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)D*K,1,&wbp);
    uint64_t hb=wubu_vk_graph_buf(g,sizeof(float)*D,1,&hbp);
    uint64_t cob=wubu_vk_graph_buf(g,sizeof(float)*D,0,&cobp);
    uint64_t ob=wubu_vk_graph_buf(g,sizeof(float)*D,1,&obp);
    if(!xb||!rb||!wb||!hb||!cob||!ob){printf("FAIL graph_buf\n");return 1;}
    memcpy(rbp,ring0,sizeof(float)*(size_t)CAP*D);
    memcpy(wbp,w,sizeof(float)*(size_t)D*K);
    memcpy(hbp,h,sizeof(float)*D);
    (void) xbp; (void) cobp;
    if(!wubu_vk_graph_begin(g)){printf("FAIL begin\n");return 1;}
    int ok=wubu_vk_graph_rec_conv_stream(g,xb,rb,wb,cob,GP,CAP,D,K);
    wubu_vk_graph_rec_barrier(g);
    ok&=wubu_vk_graph_rec_addvec(g,hb,cob,ob,D);
    if(!ok||!wubu_vk_graph_end(g)){printf("FAIL record ok=%d\n",ok);return 1;}
    wubu_vk_graph_set_io(g,xbp,sizeof(float)*D,obp,sizeof(float)*D);
    /* graph io input buffer is its own mapped buffer: replay_io copies host x in */
    if(wubu_vk_graph_replay_io(g,x1,g1)!=1){printf("FAIL replay1\n");return 1;}
    if(wubu_vk_graph_replay_io(g,x2,g2)!=1){printf("FAIL replay2\n");return 1;}
    int fails=0;
    if(!all_finite(g1,D)||!all_finite(g2,D)){printf("FAIL graph nonfinite\n");fails++;}
    const int e1=memcmp(g1,y1,sizeof(float)*D)==0, e2=memcmp(g2,y2,sizeof(float)*D)==0;
    printf("%s convstream replay1 bit-exact: %d\n",e1?"PASS":"FAIL",e1);
    printf("%s convstream replay2 bit-exact: %d\n",e2?"PASS":"FAIL",e2);
    fails+=!e1; fails+=!e2;
    if(!e1){double mx=0;for(int i=0;i<D;i++){double d=fabs((double)g1[i]-y1[i]);if(d>mx)mx=d;}printf("  r1 maxabs=%.3e\n",mx);}
    if(!e2){double mx=0;for(int i=0;i<D;i++){double d=fabs((double)g2[i]-y2[i]);if(d>mx)mx=d;}printf("  r2 maxabs=%.3e\n",mx);}
    { double mx=0; for(int i=0;i<D;i++){double d=fabs((double)(g1[i]-h[i])-cpu[i]);if(d>mx)mx=d;}
      const int cok=mx<1e-5; printf("%s conv vs CPU tap order maxabs=%.3e\n",cok?"PASS":"FAIL",mx); fails+=!cok; }
    { double t0=now_us(); for(int i=0;i<50;i++) if(wubu_vk_graph_replay_io(g,x1,g1)!=1){printf("FAIL timed\n");return 1;}
      printf("TIMING graph convstream %.1f us/op\n",(now_us()-t0)/50.0); }
    wubu_vk_graph_free(g);
    printf(fails?"RESULT FAIL %d\n":"RESULT PASS\n",fails);
    return fails!=0;
}
