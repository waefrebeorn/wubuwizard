/* test_vk_graph_guact: recorded guact replay vs immediate wubu_vk_iq_guact, expo rewritten per replay. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "wubu_vk_lane.h"
static double now_us(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e6+t.tv_nsec*1e-3; }
int main(void)
{
    const int TOTAL=64, DFF=32, K=1024, NEXP=4;
    const int blk=50, nblk=K/256, n_rows_total=TOTAL*2*DFF;
    uint8_t *tensor=malloc((size_t)n_rows_total*nblk*blk);
    float *xs=malloc(sizeof(float)*K), *esc=malloc(sizeof(float)*NEXP);
    float *y1=malloc(sizeof(float)*(size_t)NEXP*DFF), *y2=malloc(sizeof(float)*(size_t)NEXP*DFF);
    float *g1=malloc(sizeof(float)*(size_t)NEXP*DFF), *g2=malloc(sizeof(float)*(size_t)NEXP*DFF);
    srand(777);
    for(size_t i=0;i<(size_t)n_rows_total*nblk*blk;i++)tensor[i]=(uint8_t)rand();
    for(int i=0;i<K;i++)xs[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;
    for(int e=0;e<NEXP;e++)esc[e]=0.5f+0.25f*(rand()/(float)RAND_MAX);
    const int idx1[4]={3,17,42,60}, idx2[4]={5,5,61,0};
    const int64_t TID=0x9a7c7000LL+4099;
    int fails=0;
    if(wubu_vk_iq_guact(TID,tensor,n_rows_total,K,idx1,NEXP,DFF,xs,1,esc,y1)!=1){printf("FAIL imm1\n");return 1;}
    if(wubu_vk_iq_guact(TID,tensor,n_rows_total,K,idx2,NEXP,DFF,xs,1,esc,y2)!=1){printf("FAIL imm2\n");return 1;}
    vk_graph_t *g=wubu_vk_graph_new();
    if(!g){printf("FAIL graph_new\n");return 1;}
    float *xbp=NULL,*esbp=NULL,*dxbp=NULL; uint32_t *expbp=NULL;
    uint64_t xb=wubu_vk_graph_buf(g,sizeof(float)*K,1,(float**)&xbp);
    uint64_t esb=wubu_vk_graph_buf(g,sizeof(float)*NEXP,1,&esbp);
    uint64_t dxb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)NEXP*DFF,1,&dxbp);
    uint64_t expb=wubu_vk_graph_buf(g,sizeof(float)*NEXP,1,(float**)&expbp);
    if(!xb||!esb||!dxb||!expb){printf("FAIL graph_buf\n");return 1;}
    memcpy(xbp,xs,sizeof(float)*K);
    memcpy(esbp,esc,sizeof(float)*NEXP);
    for(int e=0;e<NEXP;e++)expbp[e]=(uint32_t)(idx1[e]*2*DFF);
    if(!wubu_vk_graph_begin(g)){printf("FAIL begin\n");return 1;}
    if(wubu_vk_graph_rec_guact(g,TID,tensor,n_rows_total,K,NEXP,DFF,xb,esb,dxb,expb)!=1){printf("FAIL rec_guact\n");return 1;}
    if(!wubu_vk_graph_end(g)){printf("FAIL end\n");return 1;}
    wubu_vk_graph_set_io(g,xbp,sizeof(float)*K,dxbp,sizeof(float)*(size_t)NEXP*DFF);
    if(wubu_vk_graph_replay_io(g,xs,g1)!=1){printf("FAIL replay1\n");return 1;}
    for(int e=0;e<NEXP;e++)expbp[e]=(uint32_t)(idx2[e]*2*DFF);
    if(wubu_vk_graph_replay_io(g,xs,g2)!=1){printf("FAIL replay2\n");return 1;}
    const int e1=memcmp(g1,y1,sizeof(float)*(size_t)NEXP*DFF)==0;
    const int e2=memcmp(g2,y2,sizeof(float)*(size_t)NEXP*DFF)==0;
    printf("%s graph guact sel1 bit-exact: %d\n",e1?"PASS":"FAIL",e1);
    printf("%s graph guact sel2 bit-exact: %d\n",e2?"PASS":"FAIL",e2);
    fails+=!e1; fails+=!e2;
    if(!e1){double mx=0;for(int i=0;i<NEXP*DFF;i++){double d=fabs((double)g1[i]-y1[i]);if(d>mx)mx=d;}printf("  s1 maxabs=%.3e\n",mx);}
    if(!e2){double mx=0;for(int i=0;i<NEXP*DFF;i++){double d=fabs((double)g2[i]-y2[i]);if(d>mx)mx=d;}printf("  s2 maxabs=%.3e\n",mx);}
    {   double t0=now_us();
        for(int i=0;i<100;i++){ if(wubu_vk_graph_replay_io(g,xs,g1)!=1){printf("FAIL timed\n");return 1;} }
        printf("TIMING graph guact %.1f us/op\n",(now_us()-t0)/100.0);
    }
    wubu_vk_graph_free(g);
    printf(fails?"RESULT FAIL %d\n":"RESULT PASS\n",fails);
    return fails!=0;
}
