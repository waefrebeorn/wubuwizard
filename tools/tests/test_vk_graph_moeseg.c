/* test_vk_graph_moeseg: whole-token-graph slice T1 -- engine-dim MoE segment
 * (iq_guact -> q20 dn -> escadd) recorded in ONE CB vs immediates, expo/expo_dn
 * rewritten between replays (router seam stays host, segment itself is GPU).
 * Dims = Inkling-2-Mini core: NIN=2304 DFF=1152 NEXP=8 TOTAL=128, dn ty42.
 * Synthetic gu layout = layer3's (50B/256-block); file-tensor type parity is
 * the engine wiring's decline concern. Nonfinite compare is FAIL. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "wubu_vk_lane.h"
static double now_us(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e6+t.tv_nsec*1e-3; }
int main(void)
{
    const int NIN=2304, DFF=1152, NEXP=8, TOTAL=128, TYDN=42; const float DSC=2.0f;
    const int64_t TGU=0x9a7c9100LL+77, TDN=0x9a7c9100LL+88;
    const int idx1[8]={2,9,5,14,100,127,0,63}, idx2[8]={7,7,1,11,42,42,90,3};
    const float esc[8]={0.7f,1.1f,0.9f,1.3f,0.6f,1.0f,1.2f,0.8f};
    uint8_t *gu_t=malloc((size_t)TOTAL*2*DFF*(NIN/256)*50);
    uint8_t *dn_t=malloc((size_t)TOTAL*NIN*(DFF/32)*42);
    float *wts=malloc(sizeof(float)*NEXP), *moein=malloc(sizeof(float)*NIN);
    float *dxq=malloc(sizeof(float)*(size_t)NEXP*DFF), *dnout=malloc(sizeof(float)*(size_t)NEXP*NIN);
    float *ref1=malloc(sizeof(float)*NIN), *ref2=malloc(sizeof(float)*NIN);
    float *gout1=malloc(sizeof(float)*NIN), *gout2=malloc(sizeof(float)*NIN);
    float *moein2=malloc(sizeof(float)*NIN);
    if(!gu_t||!dn_t||!wts||!moein||!dxq||!dnout||!ref1||!ref2||!gout1||!gout2||!moein2){printf("FAIL alloc\n");return 1;}
    srand(4242);
    for(size_t i=0;i<(size_t)TOTAL*2*DFF*(NIN/256)*50;i++)gu_t[i]=(uint8_t)(rand()&0x3f);
    for(size_t i=0;i<(size_t)TOTAL*NIN*(DFF/32)*42;i++)dn_t[i]=(uint8_t)(rand()&0x3f);
    for(int i=0;i<NIN;i++){moein[i]=(rand()/(float)RAND_MAX-0.5f)*0.4f; moein2[i]=(rand()/(float)RAND_MAX-0.5f)*0.4f;}
    for(int e=0;e<NEXP;e++)wts[e]=0.1f+0.2f*(rand()/(float)RAND_MAX);

    /* references (immediates) */
    for(int rep=0;rep<2;rep++){
        const int *idx=rep?idx2:idx1;
        const float *mi=rep?moein2:moein;
        if(wubu_vk_iq_guact(TGU,gu_t,TOTAL*2*DFF,NIN,idx,NEXP,DFF,(float*)mi,1,esc,dxq)!=1){printf("FAIL ref gu\n");return 1;}
        if(wubu_vk_q20_group_m(TDN,dn_t,TOTAL*NIN,DFF,idx,NEXP,NIN,1,dxq,dnout,TYDN)!=0){printf("FAIL ref dn\n");return 1;}
        if(wubu_vk_escadd(dnout,wts,DSC,NEXP,NIN,rep?ref2:ref1)!=1){printf("FAIL ref esc\n");return 1;}
    }

    /* graph: guact -> dn -> escadd, moein via set_io staging */
    vk_graph_t *gp=wubu_vk_graph_new();
    float *inb=NULL,*outb=NULL,*esb=NULL,*wb=NULL;
    uint32_t *expup=NULL,*ednup=NULL;
    uint64_t hin=wubu_vk_graph_buf(gp,sizeof(float)*NIN,1,&inb);
    uint64_t hes=wubu_vk_graph_buf(gp,sizeof(float)*NEXP,1,&esb);
    uint64_t hdx=wubu_vk_graph_buf(gp,sizeof(float)*(size_t)NEXP*DFF,0,NULL);
    uint64_t hexp=wubu_vk_graph_buf(gp,sizeof(float)*NEXP,1,(float**)&expup);
    uint64_t hdnout=wubu_vk_graph_buf(gp,sizeof(float)*(size_t)NEXP*NIN,0,NULL);
    uint64_t hednexp=wubu_vk_graph_buf(gp,sizeof(float)*NEXP,1,(float**)&ednup);
    uint64_t hwts=wubu_vk_graph_buf(gp,sizeof(float)*NEXP,1,&wb);
    uint64_t hout=wubu_vk_graph_buf(gp,sizeof(float)*NIN,1,&outb);
    if(!gp||!hin||!hes||!hdx||!hexp||!hdnout||!hednexp||!hwts||!hout){printf("FAIL buf\n");return 1;}
    memcpy(esb,esc,sizeof(float)*NEXP);
    memcpy(wb,wts,sizeof(float)*NEXP);
    for(int e=0;e<NEXP;e++){expup[e]=(uint32_t)(idx1[e]*2*DFF);ednup[e]=(uint32_t)(idx1[e]*NIN);}
    if(!wubu_vk_graph_begin(gp)){printf("FAIL begin\n");return 1;}
    if(wubu_vk_graph_rec_guact(gp,TGU,gu_t,TOTAL*2*DFF,NIN,NEXP,DFF,hin,hes,hdx,hexp)!=1){printf("FAIL rec gu\n");return 1;}
    wubu_vk_graph_rec_barrier(gp);
    if(wubu_vk_graph_rec_dn(gp,TDN,dn_t,TYDN,TOTAL*NIN,DFF,NIN,NEXP,hdx,hdx,hdnout,hednexp)!=1){printf("FAIL rec dn\n");return 1;}
    wubu_vk_graph_rec_barrier(gp);
    if(wubu_vk_graph_rec_escadd(gp,hdnout,hwts,hout,NEXP,NIN,DSC)!=1){printf("FAIL rec esc\n");return 1;}
    if(!wubu_vk_graph_end(gp)){printf("FAIL end\n");return 1;}
    wubu_vk_graph_set_io(gp,inb,sizeof(float)*NIN,outb,sizeof(float)*NIN);

    if(wubu_vk_graph_replay_io(gp,moein,gout1)!=1){printf("FAIL rep1\n");return 1;}
    for(int e=0;e<NEXP;e++){expup[e]=(uint32_t)(idx2[e]*2*DFF);ednup[e]=(uint32_t)(idx2[e]*NIN);}
    if(wubu_vk_graph_replay_io(gp,moein2,gout2)!=1){printf("FAIL rep2\n");return 1;}

    double m1=0,m2=0; int nb=0;
    for(int k=0;k<NIN;k++){double d=fabs((double)gout1[k]-ref1[k]); if(d>m1)m1=d; d=fabs((double)gout2[k]-ref2[k]); if(d>m2)m2=d;
        if(!isfinite(gout1[k])||!isfinite(ref1[k])||!isfinite(gout2[k])||!isfinite(ref2[k])) nb++;}
    const int e1=m1<2e-3, e2=m2<2e-3;
    printf("%s moeseg replay1 matches immediates (maxabs %.3e < 2e-3)\n",e1?"PASS":"FAIL",m1);
    printf("%s moeseg replay2 expo-rewrite matches (maxabs %.3e < 2e-3)\n",e2?"PASS":"FAIL",m2);
    printf("nonfinite=%d\n",nb);
    { double t0=now_us(); for(int i=0;i<50;i++) if(wubu_vk_graph_replay_io(gp,moein,gout1)!=1){printf("FAIL timed\n");return 1;}
      printf("TIMING graph moeseg %.1f us/op\n",(now_us()-t0)/50.0); }
    if(!e1||!e2||nb){printf("RESULT FAIL\n");return 1;}
    printf("RESULT PASS\n");
    return 0;
}
