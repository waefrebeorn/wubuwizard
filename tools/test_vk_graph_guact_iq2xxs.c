/* test_vk_graph_guact_iq2xxs: fused IQ2_XXS (ty16) gate_up graph rec vs
 * wubu_vk_iq2_group_m immediate + CPU softcapped-SwiGLU (act.comp formula).
 * Engine dims. Nonfinite compare is FAIL. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "wubu_vk_lane.h"
static double now_us(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e6+t.tv_nsec*1e-3; }
int main(void)
{
    const int NIN=2304, DFF=1152, NEXP=8, TOTAL=128;
    const int64_t TGU=0x9a7c9200LL+99;
    const size_t rowbytes=(size_t)(NIN/256)*66; /* IQ2_XXS 66B per 256-block */
    uint8_t *gu_t=malloc((size_t)TOTAL*2*DFF*rowbytes);
    float *x=malloc(sizeof(float)*NIN), *x2=malloc(sizeof(float)*NIN);
    float *esc=malloc(sizeof(float)*NEXP);
    float *ref_g=malloc(sizeof(float)*(size_t)NEXP*2*DFF), *ref_u=malloc(sizeof(float)*(size_t)NEXP*2*DFF);
    float *ref1=malloc(sizeof(float)*(size_t)NEXP*DFF), *ref2=malloc(sizeof(float)*(size_t)NEXP*DFF);
    float *gout1=malloc(sizeof(float)*(size_t)NEXP*DFF), *gout2=malloc(sizeof(float)*(size_t)NEXP*DFF);
    if(!gu_t||!x||!x2||!esc||!ref_g||!ref_u||!ref1||!ref2||!gout1||!gout2){printf("FAIL alloc\n");return 1;}
    srand(4242);
    for(size_t i=0;i<(size_t)TOTAL*2*DFF*rowbytes;i++)gu_t[i]=(uint8_t)(rand()&0x3f);
    for(int i=0;i<NIN;i++){x[i]=(rand()/(float)RAND_MAX-0.5f)*0.2f; x2[i]=(rand()/(float)RAND_MAX-0.5f)*0.2f;}
    for(int k=0;k<NEXP;k++) esc[k]=0.5f+rand()/(float)RAND_MAX;
    float *xsbuf=malloc(sizeof(float)*(size_t)NEXP*NIN);
    if(!xsbuf){printf("FAIL alloc xs\n");return 1;}
    int idx[NEXP]; uint32_t gue[NEXP];
    for(int k=0;k<NEXP;k++){idx[k]=(k*37+11)%TOTAL; gue[k]=(uint32_t)(idx[k]*2*DFF);}
    /* refs */
    for(int rep=0;rep<2;rep++){
        const float *xi=rep?x2:x;
        for(int k=0;k<NEXP;k++) memcpy(xsbuf+(size_t)k*NIN, xi, sizeof(float)*NIN);
        int rc=wubu_vk_iq2_group_m(TGU,gu_t,TOTAL*2*DFF,NIN,idx,NEXP,2*DFF,1,xsbuf,rep?ref_u:ref_g);
        if(rc!=0){printf("FAIL ref iq2_group_m rep%d rc=%d\n",rep,rc);return 1;} /* 0 = success for this API */
        float *gu=rep?ref_u:ref_g, *out=rep?ref2:ref1;
        for(int k=0;k<NEXP;k++) for(int j=0;j<DFF;j++){
            const float g=gu[k*2*DFF+j]*esc[k], u=gu[k*2*DFF+DFF+j]*esc[k];
            out[k*DFF+j]=tanhf(g*0.25f)*4.0f*(1.0f/(1.0f+expf(-g)))*tanhf(u*0.04f)*25.0f;
        }
    }
    /* graph */
    vk_graph_t *gp=wubu_vk_graph_new();
    float *pin=NULL,*pesc=NULL,*pexp=NULL,*pout=NULL;
    uint64_t hin=wubu_vk_graph_buf(gp,sizeof(float)*NIN,1,&pin);
    uint64_t hesc=wubu_vk_graph_buf(gp,sizeof(float)*NEXP,1,&pesc);
    float *pexp_map=NULL;
    uint64_t hexp=wubu_vk_graph_buf(gp,sizeof(float)*NEXP,1,&pexp_map);
    uint64_t hout=wubu_vk_graph_buf(gp,sizeof(float)*(size_t)NEXP*DFF,1,&pout);
    if(!gp||!hin||!hesc||!hexp||!hout||!pexp_map){printf("FAIL buf\n");return 1;}
    memcpy(pesc,esc,sizeof(float)*NEXP);
    memcpy(pexp_map,gue,sizeof(float)*NEXP);
    if(!wubu_vk_graph_begin(gp)){printf("FAIL begin\n");return 1;}
    if(wubu_vk_graph_rec_guact_t(gp,TGU,gu_t,16,TOTAL*2*DFF,NIN,NEXP,DFF,hin,hesc,hout,hexp)!=1){printf("FAIL rec guact_t\n");return 1;}
    if(!wubu_vk_graph_end(gp)){printf("FAIL end\n");return 1;}
    wubu_vk_graph_set_io(gp,pin,sizeof(float)*NIN,pout,sizeof(float)*(size_t)NEXP*DFF);
    if(wubu_vk_graph_replay_io(gp,x,gout1)!=1){printf("FAIL rep1\n");return 1;}
    if(wubu_vk_graph_replay_io(gp,x2,gout2)!=1){printf("FAIL rep2\n");return 1;}
    double m1=0,m2=0,rmax=0; int nb=0;
    for(size_t i=0;i<(size_t)NEXP*DFF;i++){
        double d=fabs((double)gout1[i]-ref1[i]); if(d>m1)m1=d;
        d=fabs((double)gout2[i]-ref2[i]); if(d>m2)m2=d;
        if(fabs((double)ref1[i])>rmax)rmax=fabs((double)ref1[i]);
        if(!isfinite(gout1[i])||!isfinite(ref1[i])||!isfinite(gout2[i])||!isfinite(ref2[i])) nb++;
    }
    const double tol=1e-3+1e-3*rmax;
    const int e1=m1<=tol, e2=m2<=tol;
    printf("%s iq2xxs guact replay1 vs iq_group+cpuact (maxabs %.3e tol %.3e refmax %.2f)\n",e1?"PASS":"FAIL",m1,tol,rmax);
    printf("%s iq2xxs guact replay2 vs iq_group+cpuact (maxabs %.3e tol %.3e)\n",e2?"PASS":"FAIL",m2,tol);
    printf("nonfinite=%d\n",nb);
    { double t0=now_us(); for(int i=0;i<50;i++) if(wubu_vk_graph_replay_io(gp,x,gout1)!=1){printf("FAIL timed\n");return 1;}
      printf("TIMING graph iq2xxs-guact %.1f us/op\n",(now_us()-t0)/50.0); }
    if(!e1||!e2||nb){printf("RESULT FAIL\n");return 1;}
    printf("RESULT PASS\n");
    return 0;
}
