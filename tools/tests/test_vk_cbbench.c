/* test_vk_cbbench: engine-dims timing, snap_msg CB (pre_normed) vs immediate chain.
 * Isolates the ~250us/visit CB deficit seen in IN2_PERF phase6 (2026-12-09). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "wubu_vk_lane.h"
#include "wubu_iq2q8.h"
static double now_us(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e6+t.tv_nsec*1e-3; }
int main(void)
{
    const int NH=16, HD=256, NKV=8, NIN=2304, QDIM=NH*HD, KDIM=NKV*HD, TY=8;
    const int CAP=1024, CONVK=4, RANK=64, EXT=1024, GP0=100, REPS=30;
    const size_t qb=(size_t)(NIN/32*34)*QDIM, kb=(size_t)(NIN/32*34)*KDIM;
    uint8_t *rq=malloc(qb), *rk=malloc(kb), *rv=malloc(kb);
    float *nw=malloc(sizeof(float)*NIN), *qcl=malloc(sizeof(float)*QDIM);
    float *x=malloc(sizeof(float)*NIN);
    float *Kh=malloc(sizeof(float)*(size_t)CAP*KDIM), *Vh=malloc(sizeof(float)*(size_t)CAP*KDIM);
    float *kcw=malloc(sizeof(float)*(size_t)KDIM*CONVK), *vcw=malloc(sizeof(float)*(size_t)KDIM*CONVK);
    float *bias=malloc(sizeof(float)*(size_t)NH*EXT), *sink=malloc(sizeof(float)*NH);
    float *kcb_snap=malloc(sizeof(float)*(size_t)CAP*KDIM), *vcb_snap=malloc(sizeof(float)*(size_t)CAP*KDIM);
    srand(424242);
    { const int qrow=(NIN/32)*34, krowb=(NIN/32)*34;
      float *tmp=malloc(sizeof(float)*NIN);
      for(int r=0;r<QDIM;r++){ for(int i=0;i<NIN;i++) tmp[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;
        in2_q8_0_quantise(tmp,NIN/32,(in2_q8_0_blk*)(rq+(size_t)r*qrow)); }
      for(int r=0;r<KDIM;r++){ for(int i=0;i<NIN;i++) tmp[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;
        in2_q8_0_quantise(tmp,NIN/32,(in2_q8_0_blk*)(rk+(size_t)r*krowb));
        in2_q8_0_quantise(tmp,NIN/32,(in2_q8_0_blk*)(rv+(size_t)r*krowb)); }
      free(tmp); }
    for(int i=0;i<NIN;i++){nw[i]=0.5f+rand()/(float)RAND_MAX;x[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;}
    for(int i=0;i<QDIM;i++)qcl[i]=0.5f+rand()/(float)RAND_MAX;
    for(size_t i=0;i<(size_t)CAP*KDIM;i++){Kh[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;Vh[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;}
    for(size_t i=0;i<(size_t)KDIM*CONVK;i++){kcw[i]=(rand()/(float)RAND_MAX-0.5f)*0.2f;vcw[i]=(rand()/(float)RAND_MAX-0.5f)*0.2f;}
    for(size_t i=0;i<(size_t)NH*EXT;i++)bias[i]=(rand()/(float)RAND_MAX-0.5f)*0.1f;
    for(int h=0;h<NH;h++)sink[h]=(rand()/(float)RAND_MAX-0.5f)*0.1f;
    /* snapshots: virtual-gp convs per slot (same construction as snap gate) */
    { float *rr=malloc(sizeof(float)*KDIM);
      for(int sl=0;sl<CAP;sl++){
        if(wubu_vk_shortconv_ring(Kh,CAP,sl+CAP,KDIM,kcw,CONVK,rr)!=1){printf("FAIL snap srk\n");return 1;}
        if(wubu_vk_l2clip(rr,NULL,NKV,HD,22.6274166f,1,rr)!=1){printf("FAIL snap lck\n");return 1;}
        memcpy(kcb_snap+(size_t)sl*KDIM,rr,sizeof(float)*KDIM);
        if(wubu_vk_shortconv_ring(Vh,CAP,sl+CAP,KDIM,vcw,CONVK,rr)!=1){printf("FAIL snap srv\n");return 1;}
        for(int h=0;h<NKV;h++) if(wubu_vk_rmsnorm(rr+(size_t)h*HD,NULL,HD,1e-5f,rr+(size_t)h*HD,1)!=1){printf("FAIL snap rnv\n");return 1;}
        memcpy(vcb_snap+(size_t)sl*KDIM,rr,sizeof(float)*KDIM);
      } free(rr); }
    /* host normed q/k/v inputs (pre_normed seam: same xn for all slots here) */
    float *xn=malloc(sizeof(float)*NIN);
    if(wubu_vk_rmsnorm(x,nw,NIN,1e-5f,xn,1)!=1){printf("FAIL rn\n");return 1;}
    /* ---- CB (pre_normed, stop_before_wo wrapper) ---- */
    vk_graph_t *gp=wubu_vk_graph_new(); float *xb=NULL,*obp=NULL,*gpbp=NULL;
    uint64_t hxb=wubu_vk_graph_buf(gp,sizeof(float)*NIN,1,&xb);
    uint64_t hob=wubu_vk_graph_buf(gp,sizeof(float)*QDIM,1,&obp);
    uint64_t hgpb=wubu_vk_graph_buf(gp,8,1,&gpbp);
    if(!hxb||!hob||!hgpb||!wubu_vk_graph_begin(gp)){printf("FAIL begin\n");return 1;}
    uint64_t ao=0,x0=0,x1h=0,x2h=0; float *bibm=NULL,*sibm=NULL;
    if(!wubu_vk_graph_rec_attn2_prewo_dgp_snap_msg(gp,987654330LL,rq,TY,987654330LL+7,rk,TY,987654330LL+13,rv,TY,987654330LL+99,rq,TY,NIN,nw,qcl,1e-5f,NIN,NH,HD,NKV,GP0,CAP,CONVK,kcw,vcw,Kh,Vh,bias,sink,kcb_snap,vcb_snap,hxb,hgpb,0,NULL,NULL,NULL,RANK,&ao,&x0,&bibm,&sibm,1,&x1h,&x2h,0,0,NULL,0,0,NULL,0,NULL,NULL,0,1024,0)){printf("FAIL rec cb\n");return 1;}
    if(!wubu_vk_graph_end(gp)){printf("FAIL end\n");return 1;}
    float *aom=wubu_vk_graph_buf_map(gp,ao), *x0m=wubu_vk_graph_buf_map(gp,x0), *x1m=wubu_vk_graph_buf_map(gp,x1h), *x2m=wubu_vk_graph_buf_map(gp,x2h);
    if(!aom||!x0m||!x1m||!x2m){printf("FAIL maps\n");return 1;}
    wubu_vk_graph_set_io(gp,xb,sizeof(float)*NIN,aom,sizeof(float)*QDIM);
    memcpy(xb,x,sizeof(float)*NIN);
    memcpy(x0m,xn,sizeof(float)*NIN); memcpy(x1m,xn,sizeof(float)*NIN); memcpy(x2m,xn,sizeof(float)*NIN);
    /* warm */
    *(uint32_t *)gpbp=(uint32_t)GP0; ((uint32_t *)gpbp)[1]=(uint32_t)CAP;
    if(wubu_vk_graph_replay_io(gp,xb,aom)!=1){printf("FAIL warm cb\n");return 1;}
    double t0=now_us();
    for(int r=0;r<REPS;r++){ *(uint32_t *)gpbp=(uint32_t)(GP0+r); ((uint32_t *)gpbp)[1]=(uint32_t)CAP;
      if(wubu_vk_graph_replay_io(gp,xb,aom)!=1){printf("FAIL cb rep\n");return 1;}
 }
    double cb_us=(now_us()-t0)/REPS;
    /* ---- immediate chain ---- */
    float *q=malloc(sizeof(float)*QDIM), *kr=malloc(sizeof(float)*KDIM), *vr=malloc(sizeof(float)*KDIM);
    float *Kring=malloc(sizeof(float)*(size_t)CAP*KDIM), *Vring=malloc(sizeof(float)*(size_t)CAP*KDIM);
    float *kc2=malloc(sizeof(float)*(size_t)CAP*KDIM), *vc2=malloc(sizeof(float)*(size_t)CAP*KDIM);
    float *tmp2=malloc(sizeof(float)*KDIM), *refao=malloc(sizeof(float)*QDIM);
    memcpy(Kring,Kh,sizeof(float)*(size_t)CAP*KDIM); memcpy(Vring,Vh,sizeof(float)*(size_t)CAP*KDIM);
    memcpy(kc2,kcb_snap,sizeof(float)*(size_t)CAP*KDIM); memcpy(vc2,vcb_snap,sizeof(float)*(size_t)CAP*KDIM);
    t0=now_us();
    for(int r=0;r<REPS;r++){ int gpv=GP0+r;
      if(wubu_vk_matvec(987654330LL,rq,TY,QDIM,NIN,xn,q)!=1){printf("FAIL imm q\n");return 1;}
      if(wubu_vk_l2clip(q,NULL,NH,HD,22.6274166f,1,q)!=1){printf("FAIL imm l2q\n");return 1;}
      if(wubu_vk_matvec(987654330LL+7,rk,TY,KDIM,NIN,xn,kr)!=1){printf("FAIL imm k\n");return 1;}
      memcpy(Kring+(size_t)(gpv%CAP)*KDIM,kr,sizeof(float)*KDIM);
      if(wubu_vk_shortconv_ring(Kring,CAP,gpv,KDIM,kcw,CONVK,tmp2)!=1){printf("FAIL imm srk\n");return 1;}
      if(wubu_vk_l2clip(tmp2,NULL,NKV,HD,22.6274166f,1,tmp2)!=1){printf("FAIL imm lck\n");return 1;}
      memcpy(kc2+(size_t)(gpv%CAP)*KDIM,tmp2,sizeof(float)*KDIM);
      if(wubu_vk_matvec(987654330LL+13,rv,TY,KDIM,NIN,xn,vr)!=1){printf("FAIL imm v\n");return 1;}
      memcpy(Vring+(size_t)(gpv%CAP)*KDIM,vr,sizeof(float)*KDIM);
      if(wubu_vk_shortconv_ring(Vring,CAP,gpv,KDIM,vcw,CONVK,tmp2)!=1){printf("FAIL imm srv\n");return 1;}
      for(int h=0;h<NKV;h++) if(wubu_vk_rmsnorm(tmp2+(size_t)h*HD,NULL,HD,1e-5f,tmp2+(size_t)h*HD,1)!=1){printf("FAIL imm rnv\n");return 1;}
      memcpy(vc2+(size_t)(gpv%CAP)*KDIM,tmp2,sizeof(float)*KDIM);
      int jlo = gpv+1>CAP ? gpv+1-CAP : 0;
      if(wubu_vk_attn_ring(q,kc2,vc2,bias,sink,NH,HD,KDIM,gpv-jlo+1,NH/NKV,gpv,jlo,EXT,CAP,refao)!=1){printf("FAIL imm attn\n");return 1;}
    }
    double imm_us=(now_us()-t0)/REPS;
    double md=0; for(int k=0;k<QDIM;k++){double d=fabs((double)aom[k]-refao[k]); if(d>md)md=d;}
    printf("BENCH gp=%d CB %.1f us/op  IMM %.1f us/op  maxabs %.3e (class check)\n",GP0,cb_us,imm_us,md);
    printf("RESULT %s\n",(cb_us<imm_us*1.5)?"PASS":"NOTE");
    return 0;
}
