/* test_vk_graph_attn2: recorded full sliding chain vs immediate entry sequence (small ring).
 * The graph must reproduce the immediate conv+clip+rms+attn+proj sequence bit-exactly,
 * including the current-token slot that wk/wv overwrite before the final conv. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubu_vk_lane.h"
#include "wubu_iq2q8.h"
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
    float *y1=malloc(sizeof(float)*NIN), *y2=malloc(sizeof(float)*NIN), *g1=malloc(sizeof(float)*NIN), *g2b=malloc(sizeof(float)*NIN);
    srand(31337);
    { /* valid Q8_0 weights: each row of n_in f32 -> (n_in/32)*34 bytes, n_rows rows */
      const int qrow=(NIN/32)*34, krowb=(NIN/32)*34;
      float *tmp=malloc(sizeof(float)*NIN);
      for(int r=0;r<QDIM;r++){ for(int i=0;i<NIN;i++) tmp[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;
        in2_q8_0_quantise(tmp,NIN/32,(in2_q8_0_blk*)(rq+(size_t)r*qrow)); }
      for(int r=0;r<KDIM;r++){ for(int i=0;i<NIN;i++) tmp[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;
        in2_q8_0_quantise(tmp,NIN/32,(in2_q8_0_blk*)(rk+(size_t)r*krowb));
        in2_q8_0_quantise(tmp,NIN/32,(in2_q8_0_blk*)(rv+(size_t)r*krowb)); }
      free(tmp);
    }
    { /* ro: NIN rows of QDIM, Q8_0 */
      const int orow=(QDIM/32)*34;
      float *tmp=malloc(sizeof(float)*QDIM);
      for(int r=0;r<NIN;r++){ for(int i=0;i<QDIM;i++) tmp[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;
        in2_q8_0_quantise(tmp,QDIM/32,(in2_q8_0_blk*)(ro+(size_t)r*orow)); }
      free(tmp);
    }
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
    /* Save slot GP%CAP (the original random the hist loop conv'd against) BEFORE the
       rep loop overwrites slot GP with the current token; the graph must conv the
       historical window JLO..GP-1 against this original value, and its wk/wv writes
       the replay token into slot GP and convs only the current position. */
    float *saved_k = malloc(sizeof(float) * (size_t) KDIM);
    float *saved_v = malloc(sizeof(float) * (size_t) KDIM);
    memcpy(saved_k, Kh + (size_t) slot * KDIM, sizeof(float) * (size_t) KDIM);
    memcpy(saved_v, Vh + (size_t) slot * KDIM, sizeof(float) * (size_t) KDIM);
    for(int rep=0;rep<2;rep++){
        const float *x = rep?x2:x1; float *y = rep?y2:y1;
        /* current-token raw k/v rows overwrite history slot GP in the RAW rings;
           conv/clip rebuild that slot in the attn rings (same result as graph dispatches) */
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
        if (wubu_vk_attn_ring(q,Kring,Vring,bias,sink,NH,HD,KDIM,NKEY,NH/NKV,GP,JLO,1024,CAP,ao)!=1) { printf("FAIL imm attn\n"); return 1; }
        if (wubu_vk_matvec(TO,ro,TY,NROWS_O,QDIM,ao,y)!=1) { printf("FAIL imm wo\n"); return 1; }
        { int fa=0,fq=0,fk=0,fv=0,fo=0,fy=0;
          for(int i=0;i<NIN;i++) if(isfinite(act[i])) fa++;
          for(int i=0;i<QDIM;i++){ if(isfinite(q[i])) fq++; if(isfinite(ao[i])) fo++; }
          for(int i=0;i<KDIM;i++){ if(isfinite(krow[i])) fk++; if(isfinite(vrow[i])) fv++; }
          for(int i=0;i<NIN;i++) if(isfinite(y[i])) fy++;
          printf("  rep%d finite act=%d/%d q=%d/%d k=%d/%d v=%d/%d ao=%d/%d y=%d/%d\n",
             rep,fa,NIN,fq,QDIM,fk,KDIM,fv,KDIM,fo,QDIM,fy,NIN); }
    }
    /* Gate integrity: a NaN reference must FAIL, never memcmp-equal (NaN==NaN). */
    { int nb=0; for(int i=0;i<NIN;i++){ if(!isfinite(y1[i]))nb++; if(!isfinite(y2[i]))nb++; }
      if(nb){ printf("FAIL reference nonfinite=%d (vacuous gate)\n",nb); return 1; } }
    /* Restore slot GP%CAP to the original random the hist loop conv'd against (the
       rep loop overwrote it with the current token). The graph convs JLO..GP-1
       against this original, then wk/wv writes the replay token and convs only the
       current slot -- matching the immediate's hist loop then rep0/rep1. */
    memcpy(Kh+(size_t)slot*KDIM,saved_k,sizeof(float)*KDIM);
    memcpy(Vh+(size_t)slot*KDIM,saved_v,sizeof(float)*KDIM);
    /* g: recorded with x1's history in slots 0..GP-1 and slot GP left as the
       original random (the hist loop's value for the historical convs). */
    vk_graph_t *g = wubu_vk_graph_new();
    if (!g) { printf("FAIL graph_new\n"); return 1; }
    if (!wubu_vk_graph_record_attn2(g,TQ,rq,TY,TK,rk,TY,TV,rv,TY,TO,ro,TY,NROWS_O,nw,qcl,1e-5f,NIN,NH,HD,NKV,GP,CAP,CONVK,kcw,vcw,Kh,Vh,bias,sink)){printf("FAIL rec g\n");return 1;}
    if (wubu_vk_graph_replay(g,x1,g1)!=1) { printf("FAIL replay g\n"); return 1; }
    /* The graph bakes the slot's krow/vrow at record time, so each input needs
       its own record: g with x1 in the slot, g3 with x2 in the slot. */
    vk_graph_t *g3 = wubu_vk_graph_new();
    if (!g3) { printf("FAIL graph_new3\n"); return 1; }
    if(!wubu_vk_graph_record_attn2(g3,TQ,rq,TY,TK,rk,TY,TV,rv,TY,TO,ro,TY,NROWS_O,nw,qcl,1e-5f,NIN,NH,HD,NKV,GP,CAP,CONVK,kcw,vcw,Kh,Vh,bias,sink)){printf("FAIL rec g3\n");return 1;}
    if(wubu_vk_graph_replay(g3,x2,g2b)!=1){printf("FAIL replay g3\n");return 1;}
    const int e1 = memcmp(g1,y1,sizeof(float)*NIN)==0;
    const int e2 = memcmp(g2b,y2,sizeof(float)*NIN)==0;
    { double m1=0,m2=0; int n1=0,n2=0;
      for(int i=0;i<NIN;i++){ double d=fabs((double)g1[i]-y1[i]); if(d>m1)m1=d; if(d>1e-4)n1++; }
      for(int i=0;i<NIN;i++){ double d=fabs((double)g2b[i]-y2[i]); if(d>m2)m2=d; if(d>1e-4)n2++; }
      printf("DIAG maxabs r1=%.3e (>1e-4: %d) r2=%.3e (>1e-4: %d)\n",m1,n1,m2,n2);
      { int c10=0,c100=0,c1000=0; double top1=0,top2=0,top3=0; int i1=-1,i2=-1,i3=-1;
        for(int i=0;i<NIN;i++){ double d=fabs((double)g1[i]-y1[i]);
          if(d>0.1)c10++; if(d>1.0)c100++; if(d>10.0)c1000++;
          if(d>top1){top3=top2;top2=top1;top1=d;i3=i2;i2=i1;i1=i;}
          else if(d>top2){top3=top2;top2=d;i3=i2;i2=i;}
          else if(d>top3){top3=d;i3=i;} }
        printf("DIAG r1 >0.1:%d >1:%d >10:%d | top1=%.3f@%d y=%.3f g=%.3f | top2=%.3f@%d top3=%.3f@%d\n",
          c10,c100,c1000,top1,i1,y1[i1],g1[i1],top2,i2,top3,i3); }
      { double n1n=0,n2n=0,g1n=0,g2n=0;
        for(int i=0;i<NIN;i++){ n1n+=y1[i]*y1[i]; n2n+=y2[i]*y2[i]; g1n+=g1[i]*g1[i]; g2n+=g2b[i]*g2b[i]; }
        printf("DIAG norm y1=%.4f g1=%.4f | y2=%.4f g2=%.4f\n", sqrt(n1n), sqrt(g1n), sqrt(n2n), sqrt(g2n)); }
    }
    printf("%s attn2 replay1 (x1 slot) bit-exact: %d\n", e1?"PASS":"FAIL", e1);
    printf("%s attn2 replay2 (x2 slot) bit-exact: %d\n", e2?"PASS":"FAIL", e2);
    fails += !e1; fails += !e2;
    wubu_vk_graph_free(g3);
    wubu_vk_graph_free(g);
    free(g2b);
    printf(fails?"RESULT FAIL %d\n":"RESULT PASS\n", fails);
    return fails!=0;
}