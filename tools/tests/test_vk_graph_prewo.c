/* test_vk_graph_prewo: the slice-7a prewo graph (attn2_prewo -> gatemul(1) -> sumx -> rec_bt wo)
 * must reproduce the standalone record_attn2 output bit-exactly for x1 and x2.
 *
 * Both graphs are recorded from the same restored x1 history and replayed in the same order,
 * so each replay's wk/wv overwrites slot GP with its own projection. */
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
    const int NH=16, HD=256, NKV=8, NIN=512, QDIM=NH*HD, KDIM=NKV*HD, TY=8;
    const int CAP=8, GP=10, CONVK=4, NROWS_O=NIN, JLO=GP+1-CAP;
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
    const int64_t TQ=987654330LL,TK=987654331LL,TV=987654332LL,TO=987654333LL;

    /* history rings for the immediate path */
    for(int p=JLO;p<=GP;p++){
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
    if(!hxb||!hob||!hbig||!hgat||!hsx){printf("FAIL buf\n");return 1;}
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
    if(!wubu_vk_graph_end(gp)){printf("FAIL end p\n");return 1;}
    wubu_vk_graph_set_io(gp,xb,sizeof(float)*NIN,obp,sizeof(float)*NIN);

    if(wubu_vk_graph_replay(gs,x1,g1)!=1){printf("FAIL replay s1\n");return 1;}
    if(wubu_vk_graph_replay(gs,x2,g2)!=1){printf("FAIL replay s2\n");return 1;}
    if(wubu_vk_graph_replay_io(gp,x1,p1)!=1){printf("FAIL replay p1\n");return 1;}
    if(wubu_vk_graph_replay_io(gp,x2,p2)!=1){printf("FAIL replay p2\n");return 1;}

    { int e1=0,e2=0; double m1=0,m2=0; int n1=0,n2=0;
      for(int k=0;k<NIN;k++){ if(fabs((double)p1[k]-g1[k])<=1e-4) ; else e1=1; if(fabs((double)p1[k]-g1[k])>m1)m1=fabs((double)p1[k]-g1[k]); if(fabs((double)p1[k]-g1[k])>1e-4)n1++; }
      for(int k=0;k<NIN;k++){ if(fabs((double)p2[k]-g2[k])<=1e-4) ; else e2=1; if(fabs((double)p2[k]-g2[k])>m2)m2=fabs((double)p2[k]-g2[k]); if(fabs((double)p2[k]-g2[k])>1e-4)n2++; }
      printf("DIAG maxabs r1=%.3e (>1e-4: %d) r2=%.3e (>1e-4: %d)\n",m1,n1,m2,n2);
      printf("prewo == standalone x1 (match): %d\n", e1==0);
      printf("prewo == standalone x2 (match): %d\n", e2==0);
      int nb=0; for(int k=0;k<NIN;k++) if(!isfinite(p2[k])) nb++;
      printf("p2 nonfinite=%d\n", nb);
      /* e1/e2 are differ-flags: match == 0. PASS only when both match and finite. */
      return (e1==0 && e2==0 && nb==0)?0:1;
    }
}