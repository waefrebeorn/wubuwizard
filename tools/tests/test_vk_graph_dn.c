/* test_vk_graph_dn: recorded q20 down replay vs immediate wubu_vk_q20_group_m, expo_dn rewritten. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "wubu_vk_lane.h"
static double now_us(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e6+t.tv_nsec*1e-3; }
int main(void)
{
    const int TY=42, NIN=512, NOUT=256, TOTAL=32, NEXP=4;
    const int blk=42, nblk=NIN/32, n_rows_total=TOTAL*NOUT;
    uint8_t *tensor=malloc((size_t)n_rows_total*nblk*blk);
    float *xs=malloc(sizeof(float)*(size_t)NEXP*NIN);
    float *y1=malloc(sizeof(float)*(size_t)NEXP*NOUT), *y2=malloc(sizeof(float)*(size_t)NEXP*NOUT);
    float *g1=malloc(sizeof(float)*(size_t)NEXP*NOUT), *g2=malloc(sizeof(float)*(size_t)NEXP*NOUT);
    srand(4242);
    for(size_t i=0;i<(size_t)n_rows_total*nblk*blk;i++)tensor[i]=(uint8_t)rand();
    for(size_t i=0;i<(size_t)NEXP*NIN;i++)xs[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;
    const int idx1[4]={3,17,29,7}, idx2[4]={30,1,1,12};
    const int64_t TID=0x9a7c8000LL+7331;
    int fails=0;
    if(wubu_vk_q20_group_m(TID,tensor,n_rows_total,NIN,idx1,NEXP,NOUT,1,xs,y1,TY)!=0){printf("FAIL imm1\n");return 1;}
    if(wubu_vk_q20_group_m(TID,tensor,n_rows_total,NIN,idx2,NEXP,NOUT,1,xs,y2,TY)!=0){printf("FAIL imm2\n");return 1;}
    vk_graph_t *g=wubu_vk_graph_new();
    if(!g){printf("FAIL graph_new\n");return 1;}
    float *xbp=NULL,*dxp=NULL,*obp=NULL; uint32_t *expbp=NULL;
    uint64_t xq=wubu_vk_graph_buf(g,sizeof(float)*(size_t)NEXP*NIN,1,&xbp);
    uint64_t dxb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)NEXP*NIN,0,NULL);
    uint64_t ob=wubu_vk_graph_buf(g,sizeof(float)*(size_t)NEXP*NOUT,1,&obp);
    uint64_t expb=wubu_vk_graph_buf(g,sizeof(float)*NEXP,1,(float**)&expbp);
    if(!xq||!dxb||!ob||!expb){printf("FAIL graph_buf\n");return 1;}
    memcpy(xbp,xs,sizeof(float)*(size_t)NEXP*NIN);
    for(int e=0;e<NEXP;e++)expbp[e]=(uint32_t)(idx1[e]*NOUT);
    if(!wubu_vk_graph_begin(g)){printf("FAIL begin\n");return 1;}
    if(wubu_vk_graph_rec_dn(g,TID,tensor,TY,n_rows_total,NIN,NOUT,NEXP,xq,dxb,ob,expb)!=1){printf("FAIL rec_dn\n");return 1;}
    if(!wubu_vk_graph_end(g)){printf("FAIL end\n");return 1;}
    wubu_vk_graph_set_io(g,xbp,sizeof(float)*(size_t)NEXP*NIN,obp,sizeof(float)*(size_t)NEXP*NOUT);
    if(wubu_vk_graph_replay_io(g,xs,g1)!=1){printf("FAIL replay1\n");return 1;}
    for(int e=0;e<NEXP;e++)expbp[e]=(uint32_t)(idx2[e]*NOUT);
    if(wubu_vk_graph_replay_io(g,xs,g2)!=1){printf("FAIL replay2\n");return 1;}
    const int e1=memcmp(g1,y1,sizeof(float)*(size_t)NEXP*NOUT)==0;
    const int e2=memcmp(g2,y2,sizeof(float)*(size_t)NEXP*NOUT)==0;
    printf("%s graph dn sel1 bit-exact: %d\n",e1?"PASS":"FAIL",e1);
    printf("%s graph dn sel2 bit-exact: %d\n",e2?"PASS":"FAIL",e2);
    fails+=!e1; fails+=!e2;
    if(!e1){double mx=0;for(int i=0;i<NEXP*NOUT;i++){double d=fabs((double)g1[i]-y1[i]);if(d>mx)mx=d;}printf("  s1 maxabs=%.3e\n",mx);}
    if(!e2){double mx=0;for(int i=0;i<NEXP*NOUT;i++){double d=fabs((double)g2[i]-y2[i]);if(d>mx)mx=d;}printf("  s2 maxabs=%.3e\n",mx);}
    {   double t0=now_us();
        for(int i=0;i<100;i++){ if(wubu_vk_graph_replay_io(g,xs,g1)!=1){printf("FAIL timed\n");return 1;} }
        printf("TIMING graph dn %.1f us/op\n",(now_us()-t0)/100.0);
    }
    wubu_vk_graph_free(g);
    printf(fails?"RESULT FAIL %d\n":"RESULT PASS\n",fails);
    return fails!=0;
}
