/* test_vk_graph_attn2x: two append-form attn2 bodies chained in ONE CB vs two standalone graphs. */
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
    const int CAP=8, GP=10, CONVK=4;
    const size_t qb=(size_t)(NIN/32*34)*QDIM, kb=(size_t)(NIN/32*34)*KDIM, ob=(size_t)(QDIM/32*34)*QDIM;
    uint8_t *rq=malloc(qb), *rk=malloc(kb), *rv=malloc(kb), *ro=malloc(ob);
    float *nw=malloc(sizeof(float)*NIN), *qcl=malloc(sizeof(float)*QDIM);
    float *x1=malloc(sizeof(float)*NIN), *x2=malloc(sizeof(float)*NIN);
    float *Kh=malloc(sizeof(float)*(size_t)CAP*KDIM), *Vh=malloc(sizeof(float)*(size_t)CAP*KDIM);
    float *kcw=malloc(sizeof(float)*(size_t)KDIM*CONVK), *vcw=malloc(sizeof(float)*(size_t)KDIM*CONVK);
    float *bias=malloc(sizeof(float)*(size_t)NH*1024), *sink=malloc(sizeof(float)*NH);
    float *mid=malloc(sizeof(float)*NIN), *fin=malloc(sizeof(float)*NIN);
    float *mid2=malloc(sizeof(float)*NIN), *fin2=malloc(sizeof(float)*NIN), *fin3=malloc(sizeof(float)*NIN);
    srand(999);
    for(size_t i=0;i<qb;i++)rq[i]=(uint8_t)rand();
    for(size_t i=0;i<kb;i++){rk[i]=(uint8_t)rand();rv[i]=(uint8_t)rand();}
    for(size_t i=0;i<ob;i++)ro[i]=(uint8_t)rand();
    for(int i=0;i<NIN;i++){nw[i]=0.5f+rand()/(float)RAND_MAX;x1[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;x2[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;}
    for(int i=0;i<QDIM;i++)qcl[i]=0.5f+rand()/(float)RAND_MAX;
    for(size_t i=0;i<(size_t)CAP*KDIM;i++){Kh[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;Vh[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;}
    for(size_t i=0;i<(size_t)KDIM*CONVK;i++){kcw[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;vcw[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;}
    for(size_t i=0;i<(size_t)NH*1024;i++)bias[i]=(rand()/(float)RAND_MAX-0.5f)*0.5f;
    for(int i=0;i<NH;i++)sink[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;
    const int64_t TQ=987654340LL,TK=987654341LL,TV=987654342LL,TO=987654343LL;
    int fails=0;
    /* standalone stage A: record_attn2 + replay(x1) -> mid ; stage B: fresh graph replay(mid) -> fin */
    vk_graph_t *ga=wubu_vk_graph_new();
    if(!ga){printf("FAIL ga new\n");return 1;}
    if(wubu_vk_graph_record_attn2(ga,TQ,rq,TY,TK,rk,TY,TV,rv,TY,TO,ro,TY,NIN,nw,qcl,1e-5f,NIN,NH,HD,NKV,GP,CAP,CONVK,kcw,vcw,Kh,Vh,bias,sink)!=1){printf("FAIL ga record\n");return 1;}
    if(wubu_vk_graph_replay(ga,x1,mid)!=1){printf("FAIL ga replay\n");return 1;}
    vk_graph_t *gb=wubu_vk_graph_new();
    if(!gb){printf("FAIL gb new\n");return 1;}
    if(wubu_vk_graph_record_attn2(gb,TQ,rq,TY,TK,rk,TY,TV,rv,TY,TO,ro,TY,NIN,nw,qcl,1e-5f,NIN,NH,HD,NKV,GP,CAP,CONVK,kcw,vcw,Kh,Vh,bias,sink)!=1){printf("FAIL gb record\n");return 1;}
    if(wubu_vk_graph_replay(gb,mid,fin)!=1){printf("FAIL gb replay\n");return 1;}
    /* chained graph: body(xb0) -> body(out1) */
    vk_graph_t *gc=wubu_vk_graph_new();
    if(!gc){printf("FAIL gc new\n");return 1;}
    float *xbp=NULL;
    uint64_t xb0=wubu_vk_graph_buf(gc,sizeof(float)*NIN,1,&xbp);
    if(!xb0){printf("FAIL gc buf\n");return 1;}
    uint64_t out1=0, out2=0;
    if(!wubu_vk_graph_begin(gc)){printf("FAIL gc begin\n");return 1;}
    if(wubu_vk_graph_rec_attn2(gc,TQ,rq,TY,TK,rk,TY,TV,rv,TY,TO,ro,TY,NIN,nw,qcl,1e-5f,NIN,NH,HD,NKV,GP,CAP,CONVK,kcw,vcw,Kh,Vh,bias,sink,xb0,&out1)!=1){printf("FAIL gc rec1\n");return 1;}
    if(wubu_vk_graph_rec_attn2(gc,TQ,rq,TY,TK,rk,TY,TV,rv,TY,TO,ro,TY,NIN,nw,qcl,1e-5f,NIN,NH,HD,NKV,GP,CAP,CONVK,kcw,vcw,Kh,Vh,bias,sink,out1,&out2)!=1){printf("FAIL gc rec2\n");return 1;}
    if(!wubu_vk_graph_end(gc)){printf("FAIL gc end\n");return 1;}
    float *out2map=wubu_vk_graph_buf_map(gc,out2);
    if(!out2map){printf("FAIL gc out2 map null\n");return 1;}
    wubu_vk_graph_set_io(gc,xbp,sizeof(float)*NIN,out2map,sizeof(float)*NIN);
    if(wubu_vk_graph_replay_io(gc,x1,fin2)!=1){printf("FAIL gc replay1\n");return 1;}
    if(wubu_vk_graph_replay_io(gc,x1,fin3)!=1){printf("FAIL gc replay2\n");return 1;}
    const int e1=memcmp(fin2,fin,sizeof(float)*NIN)==0;
    const int e2=memcmp(fin3,fin2,sizeof(float)*NIN)==0;
    printf("%s chained attn2 == standalone x2: %d\n",e1?"PASS":"FAIL",e1);
    printf("%s chained replay deterministic: %d\n",e2?"PASS":"FAIL",e2);
    fails+=!e1; fails+=!e2;
    if(!e1){double mx=0;for(int i=0;i<NIN;i++){double d=fabs((double)fin2[i]-fin[i]);if(d>mx)mx=d;}printf("  maxabs=%.3e\n",mx);}
    {   double t0=now_us();
        for(int i=0;i<50;i++){ if(wubu_vk_graph_replay_io(gc,x1,fin2)!=1){printf("FAIL timed\n");return 1;} }
        printf("TIMING chained attn2x2 %.1f us/op\n",(now_us()-t0)/50.0);
    }
    wubu_vk_graph_free(ga); wubu_vk_graph_free(gb); wubu_vk_graph_free(gc);
    printf(fails?"RESULT FAIL %d\n":"RESULT PASS\n",fails);
    return fails!=0;
}
