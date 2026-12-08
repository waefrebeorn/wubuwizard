/* test_vk_graph_attn2: recorded full sliding chain vs immediate entry sequence (small ring). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "wubu_vk_lane.h"
static double now_us(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e6+t.tv_nsec*1e-3; }
int main(void)
{
    const int NH=16, HD=256, NKV=8, NIN=512, QDIM=NH*HD, KDIM=NKV*HD, TY=8;
    const int CAP=8, GP=10, CONVK=4, NROWS_O=NIN, JLO=GP+1-CAP, NKEY=GP-JLO+1;
    const size_t qb=(size_t)(NIN/32*34)*QDIM, kb=(size_t)(NIN/32*34)*KDIM, ob=(size_t)(QDIM/32*34)*NIN;
    uint8_t *rq=malloc(qb), *rk=malloc(kb), *rv=malloc(kb), *ro=malloc(ob);
    float *nw=malloc(sizeof(float)*NIN), *qcl=malloc(sizeof(float)*QDIM);
    float *x1=malloc(sizeof(float)*NIN), *x2=malloc(sizeof(float)*NIN);
    float *Kh=malloc(sizeof(float)*(size_t)CAP*KDIM), *Vh=malloc(sizeof(float)*(size_t)CAP*KDIM);
    float *kcw=malloc(sizeof(float)*(size_t)KDIM*CONVK), *vcw=malloc(sizeof(float)*(size_t)KDIM*CONVK);
    float *bias=malloc(sizeof(float)*(size_t)NH*1024), *sink=malloc(sizeof(float)*NH);
    float *act=malloc(sizeof(float)*NIN), *q=malloc(sizeof(float)*QDIM), *ao=malloc(sizeof(float)*QDIM);
    float *krow=malloc(sizeof(float)*KDIM), *vrow=malloc(sizeof(float)*KDIM), *kc=malloc(sizeof(float)*KDIM), *vc=malloc(sizeof(float)*KDIM);
    float *Kring=malloc(sizeof(float)*(size_t)CAP*KDIM), *Vring=malloc(sizeof(float)*(size_t)CAP*KDIM);
    float *y1=malloc(sizeof(float)*NIN), *y2=malloc(sizeof(float)*NIN), *g1=malloc(sizeof(float)*NIN), *g2=malloc(sizeof(float)*NIN);
    srand(31337);
    for(size_t i=0;i<qb;i++)rq[i]=(uint8_t)rand();
    for(size_t i=0;i<kb;i++){rk[i]=(uint8_t)rand();rv[i]=(uint8_t)rand();}
    for(size_t i=0;i<ob;i++)ro[i]=(uint8_t)rand();
    for(int i=0;i<NIN;i++){nw[i]=0.5f+rand()/(float)RAND_MAX;x1[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;x2[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;}
    for(int i=0;i<QDIM;i++)qcl[i]=0.5f+rand()/(float)RAND_MAX;
    for(size_t i=0;i<(size_t)CAP*KDIM;i++){Kh[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;Vh[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;}
    for(size_t i=0;i<(size_t)KDIM*CONVK;i++){kcw[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;vcw[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;}
    for(size_t i=0;i<(size_t)NH*1024;i++)bias[i]=(rand()/(float)RAND_MAX-0.5f)*0.5f;
    for(int i=0;i<NH;i++)sink[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;
    const int64_t TQ=987654330LL,TK=987654331LL,TV=987654332LL,TO=987654333LL;
    const int slot=GP%CAP;
    int fails=0;
    /* history rings (conv+clip applied per position) for the immediate path */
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
        /* current-token raw k/v rows overwrite history slot GP in the RAW rings;
           conv/clip rebuild that slot in the attn rings (same result as graph dispatches) */
        if (wubu_vk_rmsnorm(x,nw,NIN,1e-5f,act,1)!=1) { printf("FAIL imm rms\n"); return 1; }
        if (wubu_vk_matvec_bt(TQ,rq,TY,QDIM,NIN,act,1,q)!=1) { printf("FAIL imm wq\n"); return 1; }
        if (wubu_vk_l2clip(q,qcl,NH,HD,22.6274166f,1,q)!=1) { printf("FAIL imm qclip\n"); return 1; }
        if (wubu_vk_matvec_bt(TK,rk,TY,KDIM,NIN,act,1,krow)!=1) { printf("FAIL imm wk\n"); return 1; }
        if (wubu_vk_matvec_bt(TV,rv,TY,KDIM,NIN,act,1,vrow)!=1) { printf("FAIL imm wv\n"); return 1; }
        memcpy(Kh+(size_t)slot*KDIM,krow,sizeof(float)*KDIM);
        memcpy(Vh+(size_t)slot*KDIM,vrow,sizeof(float)*KDIM);
        if (wubu_vk_shortconv_ring(Kh,CAP,GP,KDIM,kcw,CONVK,kc)!=1) { printf("FAIL imm sck\n"); return 1; }
        if (wubu_vk_l2clip(kc,NULL,NKV,HD,22.6274166f,1,kc)!=1) { printf("FAIL imm kclip\n"); return 1; }
        memcpy(Kring+(size_t)slot*KDIM,kc,sizeof(float)*KDIM);
        if (wubu_vk_shortconv_ring(Vh,CAP,GP,KDIM,vcw,CONVK,vc)!=1) { printf("FAIL imm scv\n"); return 1; }
        if (wubu_vk_rmsnorm(vc,NULL,HD,1e-5f,vc,NKV)!=1) { printf("FAIL imm vrms\n"); return 1; }
        memcpy(Vring+(size_t)slot*KDIM,vc,sizeof(float)*KDIM);
        if (wubu_vk_attn_ring(q,Kring,Vring,bias,sink,NH,HD,KDIM,NKEY,NH/NKV,GP,JLO,1024,CAP,ao)!=1) { printf("FAIL imm attn\n"); return 1; }
        if (wubu_vk_matvec_bt(TO,ro,TY,NROWS_O,QDIM,ao,1,y)!=1) { printf("FAIL imm wo\n"); return 1; }
    }
    /* graph: history rings Kh/Vh now hold x2's slot rows; restore x1's slot rows before record;
       graph replay(x1) then sees x1 history, replay(x2) sees x2 history in slot GP only --
       taps read slots GP-3..GP: for x2 replay the raw history slots GP-3..GP-1 must also match
       the immediate run's (they do: unchanged), slot GP raw gets overwritten by graph wk/wv.
       So: restore x1 slot rows, record, replay x1 (exact vs y1), replay x2 (exact vs y2). */
    if (wubu_vk_rmsnorm(x1,nw,NIN,1e-5f,act,1)!=1) { printf("FAIL restore rms\n"); return 1; }
    if (wubu_vk_matvec_bt(TK,rk,TY,KDIM,NIN,act,1,krow)!=1 || wubu_vk_matvec_bt(TV,rv,TY,KDIM,NIN,act,1,vrow)!=1) { printf("FAIL restore proj\n"); return 1; }
    memcpy(Kh+(size_t)slot*KDIM,krow,sizeof(float)*KDIM);
    memcpy(Vh+(size_t)slot*KDIM,vrow,sizeof(float)*KDIM);
    vk_graph_t *g = wubu_vk_graph_new();
    if (!g) { printf("FAIL graph_new\n"); return 1; }
    if (wubu_vk_graph_record_attn2(g,TQ,rq,TY,TK,rk,TY,TV,rv,TY,TO,ro,TY,NROWS_O,nw,qcl,1e-5f,NIN,NH,HD,NKV,GP,CAP,CONVK,kcw,vcw,Kh,Vh,bias,sink)!=1) { printf("FAIL record_attn2 declined\n"); return 1; }
    if (wubu_vk_graph_replay(g,x1,g1)!=1) { printf("FAIL replay1\n"); return 1; }
    if (wubu_vk_graph_replay(g,x2,g2)!=1) { printf("FAIL replay2\n"); return 1; }
    const int e1 = memcmp(g1,y1,sizeof(float)*NIN)==0, e2 = memcmp(g2,y2,sizeof(float)*NIN)==0;
    printf("%s attn2 replay1 bit-exact: %d\n", e1?"PASS":"FAIL", e1);
    printf("%s attn2 replay2 bit-exact: %d\n", e2?"PASS":"FAIL", e2);
    fails += !e1; fails += !e2;
    if (!e1) { double mx=0; for(int i=0;i<NIN;i++){double d=fabs((double)g1[i]-y1[i]); if(d>mx)mx=d;} printf("  r1 maxabs=%.3e\n",mx); }
    if (!e2) { double mx=0; for(int i=0;i<NIN;i++){double d=fabs((double)g2[i]-y2[i]); if(d>mx)mx=d;} printf("  r2 maxabs=%.3e\n",mx); }
    {   double t0=now_us();
        for(int i=0;i<50;i++){ if(wubu_vk_graph_replay(g,x1,g1)!=1){printf("FAIL timed replay\n"); return 1;} }
        printf("TIMING graph attn2 %.1f us/op\n", (now_us()-t0)/50.0);
    }
    wubu_vk_graph_free(g);
    printf(fails?"RESULT FAIL %d\n":"RESULT PASS\n", fails);
    return fails!=0;
}
