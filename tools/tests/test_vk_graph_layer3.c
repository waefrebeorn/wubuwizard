/* test_vk_graph_layer3: slice-7e = 7d sliding-layer assembly + MoE segment
 * (iq_guact -> q20 dn -> escadd) in ONE CB, expo/expo_dn rewritten per replay:
 * attn2_prewo -> gatemul -> sumx -> bt(wo) -> conv_stream -> addvec(h,conv)
 * -> copy(res->blocks[0]) -> rmsnorm(blocks) -> mixattn -> msggate -> rmsnorm(ffn).
 * Reference: standalone attn2 graph (accepted 1e-4 wo class) -> immediate conv/addvec/
 * rmsnorm/mix/msggate/rmsnorm entries. Solar lesson: nonfinite compare is FAIL. */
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
    /* slice-7c conv_stream stage: D=NIN, CAPC=4, K=4 at GP */
    const int CAPC=4, CONVK2=4, SLOTC=GP%4;
    float *Cring0=malloc(sizeof(float)*(size_t)CAPC*NIN), *cw=malloc(sizeof(float)*(size_t)NIN*CONVK2);
    float *Cring=malloc(sizeof(float)*(size_t)CAPC*NIN), *cov=malloc(sizeof(float)*NIN);
    float *hh=malloc(sizeof(float)*NIN), *ref1=malloc(sizeof(float)*NIN), *ref2=malloc(sizeof(float)*NIN);
    float *gout1=malloc(sizeof(float)*NIN), *gout2=malloc(sizeof(float)*NIN);
    /* slice-7d post segment decls */
    const int RANK=32, NSTR=2; const float EPS7=1e-5f;
    float *down7=malloc(sizeof(float)*(size_t)RANK*2*NIN), *forget7=malloc(sizeof(float)*(size_t)NIN*RANK), *msgp7=malloc(sizeof(float)*(size_t)NIN*RANK);
    float *ffnw7=malloc(sizeof(float)*NIN), *blk7=malloc(sizeof(float)*(size_t)NSTR*NIN);
    float *nr7=malloc(sizeof(float)*(size_t)NSTR*NIN), *mix7=malloc(sizeof(float)*NIN), *msg7=malloc(sizeof(float)*NIN);
    float *resA=malloc(sizeof(float)*NIN), *resB=malloc(sizeof(float)*NIN);
    /* slice-7e MoE decls (transplanted from slice-6e layer gate shapes) */
    const int DFF=64, NEXP=4, TOTAL7=16, TYDN7=42; const float DSC7=2.0f;
    const int64_t TGU7=0x9a7c9000LL+77, TDN7=0x9a7c9000LL+88;
    const int idx1_7[4]={2,9,5,14}, idx2_7[4]={7,7,1,11};
    const float esc7[4]={0.7f,1.1f,0.9f,1.3f};
    uint8_t *gu_t7=malloc((size_t)TOTAL7*2*DFF*(NIN/256)*50);
    uint8_t *dn_t7=malloc((size_t)TOTAL7*NIN*(DFF/32)*42);
    float *wts7=malloc(sizeof(float)*NEXP), *moein7=malloc(sizeof(float)*NIN);
    float *dxq7=malloc(sizeof(float)*(size_t)NEXP*DFF), *dnout7=malloc(sizeof(float)*(size_t)NEXP*NIN);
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
    for(size_t i=0;i<(size_t)RANK*2*NIN;i++)down7[i]=(rand()/(float)RAND_MAX-0.5f)*0.05f;
    for(size_t i=0;i<(size_t)NIN*RANK;i++){forget7[i]=(rand()/(float)RAND_MAX-0.5f)*0.1f;msgp7[i]=(rand()/(float)RAND_MAX-0.5f)*0.1f;}
    for(int i=0;i<NIN;i++)ffnw7[i]=0.02f+0.05f*(rand()/(float)RAND_MAX); /* small: random IQ1_S rows overflow at unit RMS input */
    for(size_t i=0;i<(size_t)TOTAL7*2*DFF*(NIN/256)*50;i++)gu_t7[i]=(uint8_t)(rand()&0x3f); /* small-range: full rand bytes overflow IQ1_S scales here */
    for(size_t i=0;i<(size_t)TOTAL7*NIN*(DFF/32)*42;i++)dn_t7[i]=(uint8_t)(rand()&0x3f);
    for(int e=0;e<NEXP;e++)wts7[e]=0.1f+0.2f*(rand()/(float)RAND_MAX);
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
    float *blkb=NULL,*dwb7=NULL,*fwb7=NULL,*mpb7=NULL,*fwb2=NULL,*finb=NULL;
    uint64_t hblk=wubu_vk_graph_buf(gp,sizeof(float)*(size_t)NSTR*NIN,1,&blkb);
    float *nrb7p=NULL,*mixb7p=NULL,*msgb7p=NULL;
    uint64_t hnr7=wubu_vk_graph_buf(gp,sizeof(float)*(size_t)NSTR*NIN,1,&nrb7p);
    uint64_t hmix7=wubu_vk_graph_buf(gp,sizeof(float)*NIN,1,&mixb7p);
    uint64_t hdown7=wubu_vk_graph_buf(gp,sizeof(float)*(size_t)RANK*2*NIN,1,&dwb7);
    uint64_t hforget7=wubu_vk_graph_buf(gp,sizeof(float)*(size_t)NIN*RANK,1,&fwb7);
    uint64_t hmsgp7=wubu_vk_graph_buf(gp,sizeof(float)*(size_t)NIN*RANK,1,&mpb7);
    uint64_t hmsgout7=wubu_vk_graph_buf(gp,sizeof(float)*NIN,1,&msgb7p);
    uint64_t hffnw7=wubu_vk_graph_buf(gp,sizeof(float)*NIN,1,&fwb2);
    uint64_t hfin7=wubu_vk_graph_buf(gp,sizeof(float)*NIN,1,&finb);
    if(!hblk||!hnr7||!hmix7||!hdown7||!hforget7||!hmsgp7||!hmsgout7||!hffnw7||!hfin7){printf("FAIL buf7\n");return 1;}
    memcpy(blkb+NIN,hh,sizeof(float)*NIN);
    memcpy(dwb7,down7,sizeof(float)*(size_t)RANK*2*NIN);
    memcpy(fwb7,forget7,sizeof(float)*(size_t)NIN*RANK);
    memcpy(mpb7,msgp7,sizeof(float)*(size_t)NIN*RANK);
    memcpy(fwb2,ffnw7,sizeof(float)*NIN);
    float *eses7p=NULL,*out7p=NULL; uint32_t *exp7up=NULL,*edn7up=NULL;
    uint64_t hes7=wubu_vk_graph_buf(gp,sizeof(float)*NEXP,1,&eses7p);
    uint64_t hdx7=wubu_vk_graph_buf(gp,sizeof(float)*(size_t)NEXP*DFF,0,NULL);
    uint64_t hexp7=wubu_vk_graph_buf(gp,sizeof(float)*NEXP,1,(float**)&exp7up);
    uint64_t hdnx7=wubu_vk_graph_buf(gp,sizeof(float)*(size_t)NEXP*DFF,0,NULL);
    uint64_t hdnout7=wubu_vk_graph_buf(gp,sizeof(float)*(size_t)NEXP*NIN,0,NULL);
    uint64_t hednexp7=wubu_vk_graph_buf(gp,sizeof(float)*NEXP,1,(float**)&edn7up);
    float *wts7p=NULL; uint64_t hwts7=wubu_vk_graph_buf(gp,sizeof(float)*NEXP,1,&wts7p);
    uint64_t hout7e=wubu_vk_graph_buf(gp,sizeof(float)*NIN,1,&out7p);
    if(!hes7||!hdx7||!hexp7||!hdnx7||!hdnout7||!hednexp7||!hwts7||!hout7e){printf("FAIL buf7e\n");return 1;}
    memcpy(eses7p,esc7,sizeof(float)*NEXP);
    memcpy(wts7p,wts7,sizeof(float)*NEXP);
    for(int e=0;e<NEXP;e++){exp7up[e]=(uint32_t)(idx1_7[e]*2*DFF);edn7up[e]=(uint32_t)(idx1_7[e]*NIN);}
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
    wubu_vk_graph_rec_barrier(gp);
    if(wubu_vk_graph_rec_copy(gp,hob2,0,hblk,0,sizeof(float)*NIN)!=1){printf("FAIL copy7\n");return 1;}
    wubu_vk_graph_rec_barrier(gp);
    if(wubu_vk_graph_rec_rmsnorm(gp,hblk,0,wubu_vk_graph_buf(gp,4,0,NULL),0,hnr7,0,NIN,NSTR,EPS7,0)!=1){printf("FAIL rms7\n");return 1;}
    wubu_vk_graph_rec_barrier(gp);
    if(wubu_vk_graph_rec_mixattn(gp,hnr7,0,hob2,0,hmix7,0,NSTR,1,NIN)!=1){printf("FAIL mix7\n");return 1;}
    wubu_vk_graph_rec_barrier(gp);
    if(wubu_vk_graph_rec_msggate(gp,hob2,0,hmix7,0,hdown7,0,hforget7,0,hmsgp7,0,hmsgout7,0,NIN,RANK,EPS7)!=1){printf("FAIL gate7\n");return 1;}
    wubu_vk_graph_rec_barrier(gp);
    if(wubu_vk_graph_rec_rmsnorm(gp,hmsgout7,0,hffnw7,0,hfin7,0,NIN,1,EPS7,1)!=1){printf("FAIL fnorm7\n");return 1;}
    (void)hdnx7;
    wubu_vk_graph_rec_barrier(gp);
    if(wubu_vk_graph_rec_guact(gp,TGU7,gu_t7,TOTAL7*2*DFF,NIN,NEXP,DFF,hfin7,hes7,hdx7,hexp7)!=1){printf("FAIL gu7\n");return 1;}
    wubu_vk_graph_rec_barrier(gp);
    if(wubu_vk_graph_rec_dn(gp,TDN7,dn_t7,TYDN7,TOTAL7*NIN,DFF,NIN,NEXP,hdx7,hdx7,hdnout7,hednexp7)!=1){printf("FAIL dn7\n");return 1;}
    wubu_vk_graph_rec_barrier(gp);
    if(wubu_vk_graph_rec_escadd(gp,hdnout7,hwts7,hout7e,NEXP,NIN,DSC7)!=1){printf("FAIL esc7\n");return 1;}
    if(!wubu_vk_graph_end(gp)){printf("FAIL end p\n");return 1;}
    wubu_vk_graph_set_io(gp,xb,sizeof(float)*NIN,out7p,sizeof(float)*NIN);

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
        if(wubu_vk_addvec(hh,cov,NIN,rep?resB:resA)!=1){printf("FAIL ref addseg\n");return 1;}
        memcpy(blk7,rep?resB:resA,sizeof(float)*NIN);
        memcpy(blk7+NIN,hh,sizeof(float)*NIN);
        if(wubu_vk_rmsnorm(blk7,NULL,NIN,EPS7,nr7,NSTR)!=1){printf("FAIL ref rms7\n");return 1;}
        if(wubu_vk_mixattn(nr7,rep?resB:resA,NSTR,1,NIN,mix7)!=1){printf("FAIL ref mix7\n");return 1;}
        if(wubu_vk_msggate(rep?resB:resA,mix7,down7,forget7,msgp7,NIN,RANK,EPS7,msg7)!=1){printf("FAIL ref gate7\n");return 1;}
        if(wubu_vk_rmsnorm(msg7,ffnw7,NIN,EPS7,moein7,1)!=1){printf("FAIL ref fnorm7\n");return 1;}
        { const int *idx=rep?idx2_7:idx1_7;
          if(wubu_vk_iq_guact(TGU7,gu_t7,TOTAL7*2*DFF,NIN,idx,NEXP,DFF,moein7,1,esc7,dxq7)!=1){printf("FAIL ref gu7\n");return 1;}
          if(wubu_vk_q20_group_m(TDN7,dn_t7,TOTAL7*NIN,DFF,idx,NEXP,NIN,1,dxq7,dnout7,TYDN7)!=0){printf("FAIL ref dn7\n");return 1;}
          if(wubu_vk_escadd(dnout7,wts7,DSC7,NEXP,NIN,rdst[rep])!=1){printf("FAIL ref esc7\n");return 1;} }
      } }
    if(wubu_vk_graph_replay_io(gp,x1,gout1)!=1){printf("FAIL replay seg1\n");return 1;}
    for(int e=0;e<NEXP;e++){exp7up[e]=(uint32_t)(idx2_7[e]*2*DFF);edn7up[e]=(uint32_t)(idx2_7[e]*NIN);}
    if(wubu_vk_graph_replay_io(gp,x2,gout2)!=1){printf("FAIL replay seg2\n");return 1;}
    { double m1=0,m2=0; for(int k=0;k<NIN;k++){double d=fabs((double)gout1[k]-ref1[k]); if(d>m1)m1=d; d=fabs((double)gout2[k]-ref2[k]); if(d>m2)m2=d;}
      const int e1=m1<2e-3, e2=m2<2e-3;
      int nb=0; for(int k=0;k<NIN;k++) if(!isfinite(gout2[k])||!isfinite(ref2[k])) nb++;
      printf("%s layer3 replay1 matches standalone+post (maxabs %.3e < 2e-3)\n",e1?"PASS":"FAIL",m1);
      printf("%s layer3 replay2 matches standalone+post (maxabs %.3e < 2e-3)\n",e2?"PASS":"FAIL",m2);
      printf("nonfinite=%d\n",nb);
      { double t0=now_us(); for(int i=0;i<50;i++) if(wubu_vk_graph_replay_io(gp,x1,gout1)!=1){printf("FAIL timed\n");return 1;}
        printf("TIMING graph layer3 %.1f us/op\n",(now_us()-t0)/50.0); }
      if(!e1||!e2||nb){printf("RESULT FAIL\n");return 1;}
      printf("RESULT PASS\n"); return 0;
    }
}