/* test_vk_graph_layer: assembled one-layer graph chain (mix->msggate->dynconv->guact->dn->escadd)
 * replay vs immediate entry sequence. Expo/expo_dn rewritten per replay (two selections). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "wubu_vk_lane.h"
static double now_us(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e6+t.tv_nsec*1e-3; }
int main(void)
{
    const int D=512, NSTR=3, RANK=32, HID=128, NH=8, KC=4, DFF=64, NEXP=4, TOTAL=16, TYDN=42;
    const float EPS=1e-5f, DSC=2.0f;
    const int nblk_gu=(D/256)*50; /* IQ1_S row bytes at K=D: (K/256)*50 */
    uint8_t *gu_t=malloc((size_t)TOTAL*2*DFF*(D/256)*50);
    uint8_t *dn_t=malloc((size_t)TOTAL*D*(DFF/32)*42);
    float *streams=malloc(sizeof(float)*(size_t)NSTR*D);
    float *down=malloc(sizeof(float)*(size_t)RANK*2*D), *forget=malloc(sizeof(float)*(size_t)D*RANK), *msgp=malloc(sizeof(float)*(size_t)D*RANK);
    float *stat=malloc(sizeof(float)*(size_t)D*KC), *dproj=malloc(sizeof(float)*(size_t)NH*KC*HID);
    float *wts=malloc(sizeof(float)*NEXP);
    float *x1=malloc(sizeof(float)*D), *x2=malloc(sizeof(float)*D);
    float *nr=malloc(sizeof(float)*(size_t)NSTR*D), *a=malloc(sizeof(float)*D), *g1b=malloc(sizeof(float)*D);
    float *cout=malloc(sizeof(float)*D), *dxq=malloc(sizeof(float)*(size_t)NEXP*DFF), *dnout=malloc(sizeof(float)*(size_t)NEXP*D);
    float *y1=malloc(sizeof(float)*D), *y2=malloc(sizeof(float)*D), *gr1=malloc(sizeof(float)*D), *gr2=malloc(sizeof(float)*D);
    srand(60606);
    for(size_t i=0;i<(size_t)TOTAL*2*DFF*(D/256)*50;i++)gu_t[i]=(uint8_t)rand();
    for(size_t i=0;i<(size_t)TOTAL*D*(DFF/32)*42;i++)dn_t[i]=(uint8_t)rand();
    for(size_t i=0;i<(size_t)NSTR*D;i++)streams[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;
    for(size_t i=0;i<(size_t)RANK*2*D;i++)down[i]=(rand()/(float)RAND_MAX-0.5f)*0.05f;
    for(size_t i=0;i<(size_t)D*RANK;i++){forget[i]=(rand()/(float)RAND_MAX-0.5f)*0.1f;msgp[i]=(rand()/(float)RAND_MAX-0.5f)*0.1f;}
    for(size_t i=0;i<(size_t)D*KC;i++)stat[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;
    for(size_t i=0;i<(size_t)NH*KC*HID;i++)dproj[i]=(rand()/(float)RAND_MAX-0.5f)*0.2f;
    for(int i=0;i<D;i++){x1[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;x2[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;}
    for(int e=0;e<NEXP;e++)wts[e]=0.1f+0.2f*(rand()/(float)RAND_MAX);
    const int idx1[4]={2,9,5,14}, idx2[4]={7,7,1,11};
    const float esc[4]={0.7f,1.1f,0.9f,1.3f};
    const int64_t TGU=0x9a7c9000LL+11, TDN=0x9a7c9000LL+22;
    const int bar = wubu_vk_ready();
    (void) bar;
    int fails=0;
    for(int rep=0;rep<2;rep++){
        const float *x=rep?x2:x1; float *y=rep?y2:y1;
        const int *idx=rep?idx2:idx1;
        if(wubu_vk_rmsnorm(streams,NULL,D,EPS,nr,NSTR)!=1){printf("FAIL imm rms\n");return 1;}
        if(wubu_vk_mixattn(nr,x,NSTR,1,D,a)!=1){printf("FAIL imm mix\n");return 1;}
        if(wubu_vk_msggate(x,a,down,forget,msgp,D,RANK,EPS,g1b)!=1){printf("FAIL imm gate\n");return 1;}
        if(wubu_vk_shortconv_dyn(g1b,1,D,stat,dproj,g1b,HID,NH,KC,cout)!=1){printf("FAIL imm conv\n");return 1;}
        if(wubu_vk_iq_guact(TGU,gu_t,TOTAL*2*DFF,D,idx,NEXP,DFF,cout,1,esc,dxq)!=1){printf("FAIL imm gu\n");return 1;}
        if(wubu_vk_q20_group_m(TDN,dn_t,TOTAL*D,DFF,idx,NEXP,D,1,dxq,dnout,TYDN)!=0){printf("FAIL imm dn\n");return 1;}
        if(wubu_vk_escadd(dnout,wts,DSC,NEXP,D,y)!=1){printf("FAIL imm esc\n");return 1;}
    }
    vk_graph_t *g=wubu_vk_graph_new();
    if(!g){printf("FAIL graph_new\n");return 1;}
    float *xbp=NULL,*sbp=NULL,*nrb=NULL,*abp=NULL,*gb1=NULL,*dbp2=NULL,*fbp=NULL,*gbp2=NULL,*statbp=NULL,*dibp=NULL,*dpbp=NULL,*dwbp=NULL,*cobp=NULL,*esbp=NULL,*dxbp=NULL,*expbp=NULL,*dnxb=NULL,*dnobp=NULL,*ednbp=NULL,*wb2=NULL,*obp=NULL;
    uint32_t *expup=NULL,*ednup=NULL;
    uint64_t xb=wubu_vk_graph_buf(g,sizeof(float)*D,1,&xbp);
    uint64_t sb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)NSTR*D,1,&sbp);
    uint64_t nrb2=wubu_vk_graph_buf(g,sizeof(float)*(size_t)NSTR*D,0,&nrb);
    uint64_t ab=wubu_vk_graph_buf(g,sizeof(float)*D,0,&abp);
    uint64_t gb=wubu_vk_graph_buf(g,sizeof(float)*D,0,&gb1);
    uint64_t db2=wubu_vk_graph_buf(g,sizeof(float)*(size_t)RANK*2*D,1,&dbp2);
    uint64_t fb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)D*RANK,1,&fbp);
    uint64_t gb2=wubu_vk_graph_buf(g,sizeof(float)*(size_t)D*RANK,1,&gbp2);
    uint64_t statb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)D*KC,1,&statbp);
    uint64_t dib=wubu_vk_graph_buf(g,sizeof(float)*HID,1,&dibp);
    uint64_t dpb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)NH*KC*HID,1,&dpbp);
    uint64_t dwb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)NH*KC,0,&dwbp);
    uint64_t cob=wubu_vk_graph_buf(g,sizeof(float)*D,0,&cobp);
    uint64_t esb=wubu_vk_graph_buf(g,sizeof(float)*NEXP,1,&esbp);
    uint64_t dxb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)NEXP*DFF,0,&dxbp);
    uint64_t expb=wubu_vk_graph_buf(g,sizeof(float)*NEXP,1,(float**)&expup);
    uint64_t dnxb2=wubu_vk_graph_buf(g,sizeof(float)*(size_t)NEXP*DFF,0,&dnxb);
    uint64_t dnob=wubu_vk_graph_buf(g,sizeof(float)*(size_t)NEXP*D,0,&dnobp);
    uint64_t ednb=wubu_vk_graph_buf(g,sizeof(float)*NEXP,1,(float**)&ednup);
    uint64_t wb22=wubu_vk_graph_buf(g,sizeof(float)*NEXP,1,&wb2);
    uint64_t ob=wubu_vk_graph_buf(g,sizeof(float)*D,1,&obp);
    (void) expbp; (void) ednbp; (void) dnobp;
    if(!xb||!sb||!nrb2||!ab||!gb||!db2||!fb||!gb2||!statb||!dib||!dpb||!dwb||!cob||!esb||!dxb||!expb||!dnxb2||!dnob||!ednb||!wb22||!ob){printf("FAIL graph_buf\n");return 1;}
    memcpy(sbp,streams,sizeof(float)*(size_t)NSTR*D);
    memcpy(dbp2,down,sizeof(float)*(size_t)RANK*2*D);
    memcpy(fbp,forget,sizeof(float)*(size_t)D*RANK);
    memcpy(gbp2,msgp,sizeof(float)*(size_t)D*RANK);
    memcpy(statbp,stat,sizeof(float)*(size_t)D*KC);
    memcpy(dpbp,dproj,sizeof(float)*(size_t)NH*KC*HID);
    memcpy(esbp,esc,sizeof(float)*NEXP);
    memcpy(wb2,wts,sizeof(float)*NEXP);
    for(int e=0;e<NEXP;e++){expup[e]=(uint32_t)(idx1[e]*2*DFF);ednup[e]=(uint32_t)(idx1[e]*D);}
    if(!wubu_vk_graph_begin(g)){printf("FAIL begin\n");return 1;}
    int ok=1;
    ok&=wubu_vk_graph_rec_rmsnorm(g,sb,0,wubu_vk_graph_buf(g,4,0,NULL),0,nrb2,0,D,NSTR,EPS,0);
    wubu_vk_graph_rec_barrier(g);
    ok&=wubu_vk_graph_rec_mixattn(g,nrb2,0,xb,0,ab,0,NSTR,1,D);
    wubu_vk_graph_rec_barrier(g);
    ok&=wubu_vk_graph_rec_msggate(g,xb,0,ab,0,db2,0,fb,0,gb2,0,gb,0,D,RANK,EPS);
    wubu_vk_graph_rec_barrier(g);
    /* dynconv dyn_input = g1 (hidden slice: reuse gb buffer offset 0; HID<=D) */
    ok&=wubu_vk_graph_rec_dynconv(g,gb,statb,gb,dpb,dwb,cob,1,D,HID,NH,KC);
    wubu_vk_graph_rec_barrier(g);
    ok&=wubu_vk_graph_rec_guact(g,TGU,gu_t,TOTAL*2*DFF,D,NEXP,DFF,cob,esb,dxb,expb);
    wubu_vk_graph_rec_barrier(g);
    ok&=wubu_vk_graph_rec_dn(g,TDN,dn_t,TYDN,TOTAL*D,DFF,D,NEXP,dxb,dxb,dnob,ednb);
    wubu_vk_graph_rec_barrier(g);
    ok&=wubu_vk_graph_rec_escadd(g,dnob,wb22,ob,NEXP,D,DSC);
    if(!ok||!wubu_vk_graph_end(g)){printf("FAIL record ok=%d\n",ok);return 1;}
    wubu_vk_graph_set_io(g,xbp,sizeof(float)*D,obp,sizeof(float)*D);
    if(wubu_vk_graph_replay_io(g,x1,gr1)!=1){printf("FAIL replay1\n");return 1;}
    for(int e=0;e<NEXP;e++){expup[e]=(uint32_t)(idx2[e]*2*DFF);ednup[e]=(uint32_t)(idx2[e]*D);}
    if(wubu_vk_graph_replay_io(g,x2,gr2)!=1){printf("FAIL replay2\n");return 1;}
    const int e1=memcmp(gr1,y1,sizeof(float)*D)==0, e2=memcmp(gr2,y2,sizeof(float)*D)==0;
    printf("%s layer replay1 bit-exact: %d\n",e1?"PASS":"FAIL",e1);
    printf("%s layer replay2 bit-exact: %d\n",e2?"PASS":"FAIL",e2);
    fails+=!e1; fails+=!e2;
    if(!e1){double mx=0;for(int i=0;i<D;i++){double d=fabs((double)gr1[i]-y1[i]);if(d>mx)mx=d;}printf("  r1 maxabs=%.3e\n",mx);}
    if(!e2){double mx=0;for(int i=0;i<D;i++){double d=fabs((double)gr2[i]-y2[i]);if(d>mx)mx=d;}printf("  r2 maxabs=%.3e\n",mx);}
    {   double t0=now_us();
        for(int i=0;i<50;i++){ if(wubu_vk_graph_replay_io(g,x1,gr1)!=1){printf("FAIL timed\n");return 1;} }
        printf("TIMING graph layer %.1f us/op\n",(now_us()-t0)/50.0);
    }
    wubu_vk_graph_free(g);
    printf(fails?"RESULT FAIL %d\n":"RESULT PASS\n",fails);
    return fails!=0;
}
