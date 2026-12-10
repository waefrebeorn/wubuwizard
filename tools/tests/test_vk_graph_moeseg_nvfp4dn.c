/* test_vk_graph_moeseg_devrouter: whole-token T3 -- router + expo-derive + guact +
 * dn + escadd recorded in ONE CB (no host seam) vs immediates (wubu_vk_router +
 * host derive + iq_guact + CPU dot_row_nvfp4 + escadd). Engine dims, dn ty40 NVFP4.
 * Nonfinite compare is FAIL. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "wubu_vk_lane.h"
#include "wubu_dequant_fp4.h"
static double now_us(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e6+t.tv_nsec*1e-3; }
int main(void)
{
    const int NE=128, NIN=2304, DFF=1152, NEXP=8, TOTAL=128, TYDN=40; const float DSC=1.0f, RSC=2.5f;
    const int64_t TGU=0x9a7c9200LL+77, TDN=0x9a7c9200LL+88;
    uint8_t *gu_t=malloc((size_t)TOTAL*2*DFF*(NIN/256)*50);
    uint8_t *dn_t=malloc((size_t)TOTAL*NIN*(DFF/64)*36); /* NVFP4 36B/64 */
    float *W=malloc(sizeof(float)*(size_t)NE*NIN), *cbias=malloc(sizeof(float)*NE);
    float *gs=malloc(sizeof(float)*NE), *ds=malloc(sizeof(float)*NE);
    float *moein=malloc(sizeof(float)*NIN), *moein2=malloc(sizeof(float)*NIN);
    float *dxq=malloc(sizeof(float)*(size_t)NEXP*DFF), *dnout=malloc(sizeof(float)*(size_t)NEXP*NIN);
    float *ref1=malloc(sizeof(float)*NIN), *ref2=malloc(sizeof(float)*NIN);
    float *gout1=malloc(sizeof(float)*NIN), *gout2=malloc(sizeof(float)*NIN);
    if(!gu_t||!dn_t||!W||!cbias||!gs||!ds||!moein||!moein2||!dxq||!dnout||!ref1||!ref2||!gout1||!gout2){printf("FAIL alloc\n");return 1;}
    srand(777);
    for(size_t i=0;i<(size_t)TOTAL*2*DFF*(NIN/256)*50;i++)gu_t[i]=(uint8_t)(rand()&0x3f);
    for(size_t i=0;i<(size_t)TOTAL*NIN*(DFF/64)*36;i++)dn_t[i]=(uint8_t)(rand()&0x3f);
    for(size_t b=0;b<(size_t)TOTAL*NIN*(DFF/64);b++){ dn_t[b*36+0]=0x38; dn_t[b*36+1]=0x30; dn_t[b*36+2]=0x38; dn_t[b*36+3]=0x28; } /* sane UE4M3 scales */
    for(size_t i=0;i<(size_t)NE*NIN;i++)W[i]=(rand()/(float)RAND_MAX-0.5f)*0.06f;
    for(int e=0;e<NE;e++){cbias[e]=(rand()/(float)RAND_MAX-0.5f)*0.2f; gs[e]=0.5f+rand()/(float)RAND_MAX; ds[e]=0.5f+rand()/(float)RAND_MAX;}
    for(int i=0;i<NIN;i++){moein[i]=(rand()/(float)RAND_MAX-0.5f)*0.4f; moein2[i]=(rand()/(float)RAND_MAX-0.5f)*0.4f;}

    /* references (immediates + host derive) */
    for(int rep=0;rep<2;rep++){
        const float *mi=rep?moein2:moein;
        int idx[8]; float wt[8], esc[8], wts[8]; uint32_t gue[8], dne[8];
        if(wubu_vk_router(mi,W,cbias,NE,NIN,NEXP,RSC,idx,wt)!=1){printf("FAIL ref router rep%d\n",rep);return 1;}
        for(int k=0;k<NEXP;k++){gue[k]=(uint32_t)(idx[k]*2*DFF); dne[k]=(uint32_t)(idx[k]*NIN); esc[k]=gs[idx[k]]; wts[k]=wt[k]*ds[idx[k]];}
        if(wubu_vk_iq_guact(TGU,gu_t,TOTAL*2*DFF,NIN,idx,NEXP,DFF,(float*)mi,1,esc,dxq)!=1){printf("FAIL ref gu\n");return 1;}
        { static float rowbuf[1152];
          for(int k=0;k<NEXP;k++){ const int e=idx[k];
            for(int j=0;j<NIN;j++){ dequantize_row_nvfp4(dn_t+((size_t)(e*NIN+j))*((DFF/64)*36), rowbuf, DFF);
              double a=0; for(int t=0;t<DFF;t++) a+=(double)rowbuf[t]*dxq[(size_t)k*DFF+t]; dnout[(size_t)k*NIN+j]=(float)a; } } }
        if(wubu_vk_escadd(dnout,wts,DSC,NEXP,NIN,rep?ref2:ref1)!=1){printf("FAIL ref esc\n");return 1;}
        printf("ref rep%d idx=%d,%d,%d,%d wt0=%.4f\n",rep,idx[0],idx[1],idx[2],idx[3],wt[0]);
    }

    /* graph: router -> derive -> guact -> dn -> escadd */
    vk_graph_t *gp=wubu_vk_graph_new();
    float *inb=NULL,*outb=NULL,*pb=NULL,*bb=NULL,*gsb=NULL,*dsb=NULL;
    uint64_t hin=wubu_vk_graph_buf(gp,sizeof(float)*NIN,1,&inb);
    uint64_t hW=wubu_vk_graph_buf(gp,sizeof(float)*(size_t)NE*NIN,1,&pb);
    uint64_t hb=wubu_vk_graph_buf(gp,sizeof(float)*NE,1,&bb);
    uint64_t hgs=wubu_vk_graph_buf(gp,sizeof(float)*NE,1,&gsb);
    uint64_t hds=wubu_vk_graph_buf(gp,sizeof(float)*NE,1,&dsb);
    uint64_t hidx=wubu_vk_graph_buf(gp,sizeof(float)*NEXP,0,NULL);
    uint64_t hwt=wubu_vk_graph_buf(gp,sizeof(float)*NEXP,0,NULL);
    uint64_t hgue=wubu_vk_graph_buf(gp,sizeof(float)*NEXP,0,NULL);
    uint64_t hdne=wubu_vk_graph_buf(gp,sizeof(float)*NEXP,0,NULL);
    uint64_t hesc=wubu_vk_graph_buf(gp,sizeof(float)*NEXP,0,NULL);
    uint64_t hwts=wubu_vk_graph_buf(gp,sizeof(float)*NEXP,0,NULL);
    uint64_t hdx=wubu_vk_graph_buf(gp,sizeof(float)*(size_t)NEXP*DFF,0,NULL);
    uint64_t hdnout=wubu_vk_graph_buf(gp,sizeof(float)*(size_t)NEXP*NIN,0,NULL);
    uint64_t hout=wubu_vk_graph_buf(gp,sizeof(float)*NIN,1,&outb);
    if(!gp||!hin||!hW||!hb||!hgs||!hds||!hidx||!hwt||!hgue||!hdne||!hesc||!hwts||!hdx||!hdnout||!hout){printf("FAIL buf\n");return 1;}
    memcpy(pb,W,sizeof(float)*(size_t)NE*NIN);
    memcpy(bb,cbias,sizeof(float)*NE); memcpy(gsb,gs,sizeof(float)*NE); memcpy(dsb,ds,sizeof(float)*NE);
    if(!wubu_vk_graph_begin(gp)){printf("FAIL begin\n");return 1;}
    if(wubu_vk_graph_rec_router(gp,hin,0,hW,0,hb,0,hidx,0,hwt,0,NE,NIN,NEXP,RSC,1)!=1){printf("FAIL rec router\n");return 1;}
    wubu_vk_graph_rec_barrier(gp);
    if(wubu_vk_graph_rec_router_expo(gp,hidx,0,hwt,0,hgs,0,hds,0,hgue,0,hdne,0,hesc,0,hwts,0,NEXP,DFF,NIN,1,1)!=1){printf("FAIL rec derive\n");return 1;}
    wubu_vk_graph_rec_barrier(gp);
    if(wubu_vk_graph_rec_guact(gp,TGU,gu_t,TOTAL*2*DFF,NIN,NEXP,DFF,hin,hesc,hdx,hgue)!=1){printf("FAIL rec gu\n");return 1;}
    wubu_vk_graph_rec_barrier(gp);
    if(wubu_vk_graph_rec_dn(gp,TDN,dn_t,TYDN,TOTAL*NIN,DFF,NIN,NEXP,hdx,hdx,hdnout,hdne)!=1){printf("FAIL rec dn\n");return 1;}
    wubu_vk_graph_rec_barrier(gp);
    if(wubu_vk_graph_rec_escadd(gp,hdnout,hwts,hout,NEXP,NIN,DSC)!=1){printf("FAIL rec esc\n");return 1;}
    if(!wubu_vk_graph_end(gp)){printf("FAIL end\n");return 1;}
    wubu_vk_graph_set_io(gp,inb,sizeof(float)*NIN,outb,sizeof(float)*NIN);

    if(wubu_vk_graph_replay_io(gp,moein,gout1)!=1){printf("FAIL rep1\n");return 1;}
    if(wubu_vk_graph_replay_io(gp,moein2,gout2)!=1){printf("FAIL rep2\n");return 1;}

    double m1=0,m2=0; int nb=0;
    for(int k=0;k<NIN;k++){double d=fabs((double)gout1[k]-ref1[k]); if(d>m1)m1=d; d=fabs((double)gout2[k]-ref2[k]); if(d>m2)m2=d;
        if(!isfinite(gout1[k])||!isfinite(ref1[k])||!isfinite(gout2[k])||!isfinite(ref2[k])) nb++;}
    const int e1=m1<2e-3, e2=m2<2e-3;
    printf("%s devrouter replay1 matches immediates (maxabs %.3e < 2e-3)\n",e1?"PASS":"FAIL",m1);
    printf("%s devrouter replay2 matches immediates (maxabs %.3e < 2e-3)\n",e2?"PASS":"FAIL",m2);
    printf("nonfinite=%d\n",nb);
    { double t0=now_us(); for(int i=0;i<50;i++) if(wubu_vk_graph_replay_io(gp,moein,gout1)!=1){printf("FAIL timed\n");return 1;}
      printf("TIMING graph devrouter-seg %.1f us/op\n",(now_us()-t0)/50.0); }
    if(!e1||!e2||nb){printf("RESULT FAIL\n");return 1;}
    printf("RESULT PASS\n");
    return 0;
}
