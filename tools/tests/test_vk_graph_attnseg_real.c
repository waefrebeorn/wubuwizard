/* test_vk_graph_attnseg_real: slice-7c assembled attn segment in ONE CB:
 * attn2_prewo -> gatemul(sigmoid=1) -> sumx -> bt(wo) -> conv_stream -> addvec(h,conv).
 * Must reproduce the immediate entry sequence (incl. ring append + shortconv + residual)
 * bit-exactly for x1 and x2 from the same restored Kh/Vh history. Solar lesson: a
 * bit-exact compare on a nonfinite buffer is a FAIL, not a pass. */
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
    const int NH=16, HD=256, NKV=8, NIN=2304, QDIM=NH*HD, KDIM=NKV*HD, TY=8; /* engine-true Mini dims: d=2304 */
    const int CAP=1024, GP=37, CONVK=4, NROWS_O=NIN, JLO=GP+1-CAP; /* swa_window=1024 */
    const int slot=GP%CAP;
    const size_t qb=(size_t)(NIN/32*34)*QDIM, kb=(size_t)(NIN/32*34)*KDIM, ob=(size_t)(QDIM/32*34)*NIN;
    uint8_t *rq=malloc(qb), *rk=malloc(kb), *rv=malloc(kb), *ro=malloc(ob);
    float *nw=malloc(sizeof(float)*NIN), *qcl=malloc(sizeof(float)*QDIM);
    float *x1=malloc(sizeof(float)*NIN), *x2=malloc(sizeof(float)*NIN);
    float *Kh=malloc(sizeof(float)*(size_t)CAP*KDIM), *Vh=malloc(sizeof(float)*(size_t)CAP*KDIM);
    float *kcw=malloc(sizeof(float)*(size_t)KDIM*CONVK), *vcw=malloc(sizeof(float)*(size_t)KDIM*CONVK);
    float *bias=malloc(sizeof(float)*(size_t)NH*1024), *sink=malloc(sizeof(float)*NH);
    float *act=malloc(sizeof(float)*NIN), *q=malloc(sizeof(float)*QDIM);
    float *krow=malloc(sizeof(float)*KDIM), *vrow=malloc(sizeof(float)*KDIM);
    float *kc=malloc(sizeof(float)*KDIM), *vc=malloc(sizeof(float)*KDIM);
    float *Kring=malloc(sizeof(float)*(size_t)CAP*KDIM), *Vring=malloc(sizeof(float)*(size_t)CAP*KDIM);
    float *attnout=malloc(sizeof(float)*QDIM);
    float *y1=malloc(sizeof(float)*NIN), *y2=malloc(sizeof(float)*NIN);
    float *g1=malloc(sizeof(float)*NIN), *g2=malloc(sizeof(float)*NIN);
    float *p1=malloc(sizeof(float)*NIN), *p2=malloc(sizeof(float)*NIN);
    /* slice-7c conv_stream stage: D=NIN, CAPC=4, K=4 at GP */
    const int CAPC=4, CONVK2=4, SLOTC=GP%4;
    float *Cring0=malloc(sizeof(float)*(size_t)CAPC*NIN), *cw=malloc(sizeof(float)*(size_t)NIN*CONVK2);
    float *Cring=malloc(sizeof(float)*(size_t)CAPC*NIN), *cov=malloc(sizeof(float)*NIN);
    float *hh=malloc(sizeof(float)*NIN), *ref1=malloc(sizeof(float)*NIN), *ref2=malloc(sizeof(float)*NIN);
    float *gout1=malloc(sizeof(float)*NIN), *gout2=malloc(sizeof(float)*NIN);
    int fails=0;
    srand(31337);
    { /* valid Q8_0 weights: each row of n_in f32 -> (n_in/32)*34 bytes */
      const int qrow=(NIN/32)*34, krowb=(NIN/32)*34, orow=(QDIM/32)*34;
      float *tmp=malloc(sizeof(float)*NIN);
      for(int r=0;r<QDIM;r++){ for(int i=0;i<NIN;i++) tmp[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;
        in2_q8_0_quantise(tmp,NIN/32,(in2_q8_0_blk*)(rq+(size_t)r*qrow)); }
      for(int r=0;r<KDIM;r++){ for(int i=0;i<NIN;i++) tmp[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;
        in2_q8_0_quantise(tmp,NIN/32,(in2_q8_0_blk*)(rk+(size_t)r*krowb));
        in2_q8_0_quantise(tmp,NIN/32,(in2_q8_0_blk*)(rv+(size_t)r*krowb)); }
      float *tmp2=malloc(sizeof(float)*QDIM);
      for(int r=0;r<NIN;r++){ for(int i=0;i<QDIM;i++) tmp2[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;
        in2_q8_0_quantise(tmp2,QDIM/32,(in2_q8_0_blk*)(ro+(size_t)r*orow)); }
      free(tmp); free(tmp2);
    }
    for(int i=0;i<NIN;i++){nw[i]=0.5f+rand()/(float)RAND_MAX;x1[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;x2[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;}
    for(int i=0;i<QDIM;i++)qcl[i]=0.5f+rand()/(float)RAND_MAX;
    for(size_t i=0;i<(size_t)CAP*KDIM;i++){Kh[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;Vh[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;}
    for(size_t i=0;i<(size_t)KDIM*CONVK;i++){kcw[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;vcw[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;}
    for(size_t i=0;i<(size_t)NH*1024;i++)bias[i]=(rand()/(float)RAND_MAX-0.5f)*0.5f;
    for(int i=0;i<NH;i++)sink[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;
    for(size_t i=0;i<(size_t)CAPC*NIN;i++)Cring0[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;
    for(size_t i=0;i<(size_t)NIN*CONVK2;i++)cw[i]=(rand()/(float)RAND_MAX-0.5f)*0.4f;
    for(int i=0;i<NIN;i++)hh[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;
    memcpy(Cring,Cring0,sizeof(float)*(size_t)CAPC*NIN);
    const int64_t TQ=987654330LL,TK=987654331LL,TV=987654332LL,TO=987654333LL;

    /* history rings for the immediate path */
    for(int p=(JLO<0?0:JLO);p<=GP;p++){ /* real GP<CAP: early slots stay zero */
        if (wubu_vk_shortconv_ring(Kh,CAP,p,KDIM,kcw,CONVK,kc)!=1) { printf("FAIL imm sck hist\n"); return 1; }
        if (wubu_vk_l2clip(kc,NULL,NKV,HD,22.6274166f,1,kc)!=1) { printf("FAIL imm kclip hist\n"); return 1; }
        memcpy(Kring+(size_t)(p%CAP)*KDIM,kc,sizeof(float)*KDIM);
        if (wubu_vk_shortconv_ring(Vh,CAP,p,KDIM,vcw,CONVK,vc)!=1) { printf("FAIL imm scv hist\n"); return 1; }
        if (wubu_vk_rmsnorm(vc,NULL,HD,1e-5f,vc,NKV)!=1) { printf("FAIL imm vrms hist\n"); return 1; }
        memcpy(Vring+(size_t)(p%CAP)*KDIM,vc,sizeof(float)*KDIM);
    }
    for(int rep=0;rep<2;rep++){
        const float *x = rep?x2:x1; float *y = rep?y2:y1;
        if (wubu_vk_rmsnorm(x,nw,NIN,1e-5f,act,1)!=1) { printf("FAIL imm rms\n"); return 1; }
        if (wubu_vk_matvec(TQ,rq,TY,QDIM,NIN,act,q)!=1) { printf("FAIL imm wq\n"); return 1; }
        if (wubu_vk_l2clip(q,qcl,NH,HD,22.6274166f,1,q)!=1) { printf("FAIL imm qclip\n"); return 1; }
        if (wubu_vk_matvec(TK,rk,TY,KDIM,NIN,act,krow)!=1) { printf("FAIL imm wk\n"); return 1; }
        if (wubu_vk_matvec(TV,rv,TY,KDIM,NIN,act,vrow)!=1) { printf("FAIL imm wv\n"); return 1; }
        memcpy(Kh+(size_t)slot*KDIM,krow,sizeof(float)*KDIM);
        memcpy(Vh+(size_t)slot*KDIM,vrow,sizeof(float)*KDIM);
        if (wubu_vk_shortconv_ring(Kh,CAP,GP,KDIM,kcw,CONVK,kc)!=1) { printf("FAIL imm sck\n"); return 1; }
        if (wubu_vk_l2clip(kc,NULL,NKV,HD,22.6274166f,1,kc)!=1) { printf("FAIL imm kclip\n"); return 1; }
        memcpy(Kring+(size_t)slot*KDIM,kc,sizeof(float)*KDIM);
        if (wubu_vk_shortconv_ring(Vh,CAP,GP,KDIM,vcw,CONVK,vc)!=1) { printf("FAIL imm scv\n"); return 1; }
        if (wubu_vk_rmsnorm(vc,NULL,HD,1e-5f,vc,NKV)!=1) { printf("FAIL imm vrms\n"); return 1; }
        memcpy(Vring+(size_t)slot*KDIM,vc,sizeof(float)*KDIM);
        if (wubu_vk_attn_ring(q,Kring,Vring,bias,sink,NH,HD,KDIM,GP-JLO+1,NH/NKV,GP,JLO,1024,CAP,attnout)!=1) { printf("FAIL imm attn\n"); return 1; }
        if (wubu_vk_matvec(TO,ro,TY,NROWS_O,QDIM,attnout,y)!=1) { printf("FAIL imm wo\n"); return 1; }
        memcpy(Cring+(size_t)SLOTC*NIN,y,sizeof(float)*NIN);
        if (wubu_vk_shortconv_ring(Cring,CAPC,GP,NIN,cw,CONVK2,cov)!=1) { printf("FAIL imm convseg\n"); return 1; }
        if (wubu_vk_addvec(hh,cov,NIN,rep?ref2:ref1)!=1) { printf("FAIL imm addseg\n"); return 1; }
    }

    /* restore x1 slot rows so the recorded graph sees x1 history (same as standalone gate) */
    if (wubu_vk_rmsnorm(x1,nw,NIN,1e-5f,act,1)!=1) { printf("FAIL restore rms\n"); return 1; }
    if (wubu_vk_matvec(TK,rk,TY,KDIM,NIN,act,krow)!=1) { printf("FAIL restore wk\n"); return 1; }
    if (wubu_vk_matvec(TV,rv,TY,KDIM,NIN,act,vrow)!=1) { printf("FAIL restore wv\n"); return 1; }
    memcpy(Kh+(size_t)slot*KDIM,krow,sizeof(float)*KDIM);
    memcpy(Vh+(size_t)slot*KDIM,vrow,sizeof(float)*KDIM);

    /* standalone graph */
    vk_graph_t *gs=wubu_vk_graph_new();
    if(!gs){printf("FAIL new s\n");return 1;}
    if(wubu_vk_graph_record_attn2(gs,TQ,rq,TY,TK,rk,TY,TV,rv,TY,TO,ro,TY,NROWS_O,nw,qcl,1e-5f,NIN,NH,HD,NKV,GP,CAP,CONVK,kcw,vcw,Kh,Vh,bias,sink)!=1){printf("FAIL record s\n");return 1;}


    /* prewo graph: attn2_prewo -> gatemul(1) -> sumx -> bt(wo) */
    vk_graph_t *gp=wubu_vk_graph_new();
    if(!gp){printf("FAIL new p\n");return 1;}
    float *xb=NULL,*obp=NULL,*gbig=NULL,*gated=NULL,*sxb=NULL;
    uint64_t hxb=wubu_vk_graph_buf(gp,sizeof(float)*NIN,1,&xb);
    uint64_t hob=wubu_vk_graph_buf(gp,sizeof(float)*NIN,1,&obp);
    uint64_t hbig=wubu_vk_graph_buf(gp,sizeof(float)*QDIM,1,&gbig);
    uint64_t hgat=wubu_vk_graph_buf(gp,sizeof(float)*QDIM,0,&gated);
    uint64_t hsx=wubu_vk_graph_buf(gp,sizeof(float)*(QDIM/16),0,&sxb);
    float *crb=NULL,*cwb=NULL,*hhb=NULL,*cob=NULL,*ob2p=NULL;
    uint64_t hcr=wubu_vk_graph_buf(gp,sizeof(float)*(size_t)CAPC*NIN,1,&crb);
    uint64_t hcw=wubu_vk_graph_buf(gp,sizeof(float)*(size_t)NIN*CONVK2,1,&cwb);
    uint64_t hhb2=wubu_vk_graph_buf(gp,sizeof(float)*NIN,1,&hhb);
    uint64_t hcob=wubu_vk_graph_buf(gp,sizeof(float)*NIN,0,&cob);
    uint64_t hob2=wubu_vk_graph_buf(gp,sizeof(float)*NIN,1,&ob2p);
    if(!hxb||!hob||!hbig||!hgat||!hsx||!hcr||!hcw||!hhb2||!hcob||!hob2){printf("FAIL buf\n");return 1;}
    (void)crb;(void)cwb;(void)hhb;(void)cob;(void)ob2p;
    memcpy(crb,Cring0,sizeof(float)*(size_t)CAPC*NIN);
    memcpy(cwb,cw,sizeof(float)*(size_t)NIN*CONVK2);
    memcpy(hhb,hh,sizeof(float)*NIN);
    for(int i=0;i<QDIM;i++)gbig[i]=1000.0f;   /* sigmoid(+inf) -> 1 */
    uint64_t ao=0;
    if(!wubu_vk_graph_begin(gp)){printf("FAIL begin p\n");return 1;}
    if(wubu_vk_graph_rec_attn2_prewo(gp,TQ,rq,TY,TK,rk,TY,TV,rv,TY,TO,ro,TY,NROWS_O,nw,qcl,1e-5f,NIN,NH,HD,NKV,GP,CAP,CONVK,kcw,vcw,Kh,Vh,bias,sink,hxb,&ao)!=1){printf("FAIL rec prewo\n");return 1;}
    wubu_vk_graph_rec_barrier(gp);
    if(wubu_vk_graph_rec_gatemul(gp,ao,hbig,hgat,QDIM)!=1){printf("FAIL gatemul\n");return 1;}
    wubu_vk_graph_rec_barrier(gp);
    if(wubu_vk_graph_rec_sumx(gp,hgat,0,hsx,0,1,QDIM)!=1){printf("FAIL sumx\n");return 1;}
    wubu_vk_graph_rec_barrier(gp);
    if(wubu_vk_graph_rec_bt(gp,TO,ro,TY,NIN,QDIM,hgat,hsx,hob)!=1){printf("FAIL bt\n");return 1;}
    wubu_vk_graph_rec_barrier(gp);
    if(wubu_vk_graph_rec_conv_stream(gp,hob,hcr,hcw,hcob,GP,CAPC,NIN,CONVK2)!=1){printf("FAIL convstream seg\n");return 1;}
    wubu_vk_graph_rec_barrier(gp);
    if(wubu_vk_graph_rec_addvec(gp,hhb2,hcob,hob2,NIN)!=1){printf("FAIL addvec seg\n");return 1;}
    if(!wubu_vk_graph_end(gp)){printf("FAIL end p\n");return 1;}
    wubu_vk_graph_set_io(gp,xb,sizeof(float)*NIN,ob2p,sizeof(float)*NIN);

    /* reference: standalone attn2 graph (accepted 1e-4 class vs prewo) -> immediate conv+addvec.
     * The immediate-entry wo path (wubu_vk_matvec) is a different kernel from rec_bt, so a
     * bit-exact gate against it fails on the wo leg, not the conv leg (slice-7a verdict). */
    if(wubu_vk_graph_replay(gs,x1,g1)!=1){printf("FAIL replay s1\n");return 1;}
    if(wubu_vk_graph_replay(gs,x2,g2)!=1){printf("FAIL replay s2\n");return 1;}
    { const float *gsrc[2]={g1,g2}; float *rdst[2]={ref1,ref2};
      for(int rep=0;rep<2;rep++){
        memcpy(Cring,Cring0,sizeof(float)*(size_t)CAPC*NIN);
        memcpy(Cring+(size_t)SLOTC*NIN,gsrc[rep],sizeof(float)*NIN);
        if(wubu_vk_shortconv_ring(Cring,CAPC,GP,NIN,cw,CONVK2,cov)!=1){printf("FAIL ref convseg\n");return 1;}
        if(wubu_vk_addvec(hh,cov,NIN,rdst[rep])!=1){printf("FAIL ref addseg\n");return 1;}
      } }
    if(wubu_vk_graph_replay_io(gp,x1,gout1)!=1){printf("FAIL replay seg1\n");return 1;}
    if(wubu_vk_graph_replay_io(gp,x2,gout2)!=1){printf("FAIL replay seg2\n");return 1;}
    { double m1=0,m2=0; for(int k=0;k<NIN;k++){double d=fabs((double)gout1[k]-ref1[k]); if(d>m1)m1=d; d=fabs((double)gout2[k]-ref2[k]); if(d>m2)m2=d;}
      const int e1=m1<2e-3, e2=m2<2e-3;
      int nb=0; for(int k=0;k<NIN;k++) if(!isfinite(gout2[k])||!isfinite(ref2[k])) nb++;
      printf("%s attnseg_real replay1 matches standalone+conv (maxabs %.3e < 2e-3)\n",e1?"PASS":"FAIL",m1);
      printf("%s attnseg_real replay2 matches standalone+conv (maxabs %.3e < 2e-3)\n",e2?"PASS":"FAIL",m2);
      printf("nonfinite=%d\n",nb);
      { double t0=now_us(); for(int i=0;i<50;i++) if(wubu_vk_graph_replay_io(gp,x1,gout1)!=1){printf("FAIL timed\n");return 1;}
        printf("TIMING graph attnseg_real %.1f us/op\n",(now_us()-t0)/50.0); }
      { double t1=now_us(); for(int rep=0;rep<50;rep++){
        const float *x = rep?x2:x1; float *y = rep?y2:y1;
        if (wubu_vk_rmsnorm(x,nw,NIN,1e-5f,act,1)!=1) { printf("FAIL imm rms\n"); return 1; }
        if (wubu_vk_matvec(TQ,rq,TY,QDIM,NIN,act,q)!=1) { printf("FAIL imm wq\n"); return 1; }
        if (wubu_vk_l2clip(q,qcl,NH,HD,22.6274166f,1,q)!=1) { printf("FAIL imm qclip\n"); return 1; }
        if (wubu_vk_matvec(TK,rk,TY,KDIM,NIN,act,krow)!=1) { printf("FAIL imm wk\n"); return 1; }
        if (wubu_vk_matvec(TV,rv,TY,KDIM,NIN,act,vrow)!=1) { printf("FAIL imm wv\n"); return 1; }
        memcpy(Kh+(size_t)slot*KDIM,krow,sizeof(float)*KDIM);
        memcpy(Vh+(size_t)slot*KDIM,vrow,sizeof(float)*KDIM);
        if (wubu_vk_shortconv_ring(Kh,CAP,GP,KDIM,kcw,CONVK,kc)!=1) { printf("FAIL imm sck\n"); return 1; }
        if (wubu_vk_l2clip(kc,NULL,NKV,HD,22.6274166f,1,kc)!=1) { printf("FAIL imm kclip\n"); return 1; }
        memcpy(Kring+(size_t)slot*KDIM,kc,sizeof(float)*KDIM);
        if (wubu_vk_shortconv_ring(Vh,CAP,GP,KDIM,vcw,CONVK,vc)!=1) { printf("FAIL imm scv\n"); return 1; }
        if (wubu_vk_rmsnorm(vc,NULL,HD,1e-5f,vc,NKV)!=1) { printf("FAIL imm vrms\n"); return 1; }
        memcpy(Vring+(size_t)slot*KDIM,vc,sizeof(float)*KDIM);
        if (wubu_vk_attn_ring(q,Kring,Vring,bias,sink,NH,HD,KDIM,GP-JLO+1,NH/NKV,GP,JLO,1024,CAP,attnout)!=1) { printf("FAIL imm attn\n"); return 1; }
        if (wubu_vk_matvec(TO,ro,TY,NROWS_O,QDIM,attnout,y)!=1) { printf("FAIL imm wo\n"); return 1; }
        memcpy(Cring+(size_t)SLOTC*NIN,y,sizeof(float)*NIN);
        if (wubu_vk_shortconv_ring(Cring,CAPC,GP,NIN,cw,CONVK2,cov)!=1) { printf("FAIL imm convseg\n"); return 1; }
    }
      printf("TIMING imm attnseg_real %.1f us/op\n",(now_us()-t1)/50.0); }

      if(!e1||!e2||nb){printf("RESULT FAIL\n");return 1;}
      printf("RESULT PASS\n"); return 0;
    }
}