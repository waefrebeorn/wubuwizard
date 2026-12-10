/* test_vk_graph_dynconv: recorded dynconv replay vs immediate wubu_vk_shortconv_dyn. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "wubu_vk_lane.h"
static double now_us(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e6+t.tv_nsec*1e-3; }
static int run_case(int n_tok, int channels, int hidden, int n_head, int k, unsigned seed)
{
    float *x1=malloc(sizeof(float)*(size_t)n_tok*channels), *x2=malloc(sizeof(float)*(size_t)n_tok*channels);
    float *stat=malloc(sizeof(float)*(size_t)channels*k);
    float *dproj=malloc(sizeof(float)*(size_t)n_head*k*hidden), *dinput=malloc(sizeof(float)*(size_t)n_tok*hidden);
    float *y1=malloc(sizeof(float)*(size_t)n_tok*channels), *y2=malloc(sizeof(float)*(size_t)n_tok*channels);
    float *g1=malloc(sizeof(float)*(size_t)n_tok*channels), *g2=malloc(sizeof(float)*(size_t)n_tok*channels);
    srand(seed);
    for(size_t i=0;i<(size_t)n_tok*channels;i++){x1[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;x2[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;}
    for(size_t i=0;i<(size_t)channels*k;i++)stat[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;
    for(size_t i=0;i<(size_t)n_head*k*hidden;i++)dproj[i]=(rand()/(float)RAND_MAX-0.5f)*0.2f;
    for(size_t i=0;i<(size_t)n_tok*hidden;i++)dinput[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;
    if(wubu_vk_shortconv_dyn(x1,n_tok,channels,stat,dproj,dinput,hidden,n_head,k,y1)!=1){printf("FAIL imm1\n");return 1;}
    if(wubu_vk_shortconv_dyn(x2,n_tok,channels,stat,dproj,dinput,hidden,n_head,k,y2)!=1){printf("FAIL imm2\n");return 1;}
    vk_graph_t *g=wubu_vk_graph_new();
    if(!g){printf("FAIL graph_new\n");return 1;}
    float *xbp=NULL,*sbp=NULL,*dibp=NULL,*dpbp=NULL,*dwbp=NULL,*obp=NULL;
    uint64_t xb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)n_tok*channels,1,&xbp);
    uint64_t sb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)channels*k,1,&sbp);
    uint64_t dib=wubu_vk_graph_buf(g,sizeof(float)*(size_t)n_tok*hidden,1,&dibp);
    uint64_t dpb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)n_head*k*hidden,1,&dpbp);
    uint64_t dwb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)n_tok*n_head*k,0,&dwbp);
    uint64_t ob=wubu_vk_graph_buf(g,sizeof(float)*(size_t)n_tok*channels,1,&obp);
    if(!xb||!sb||!dib||!dpb||!dwb||!ob){printf("FAIL graph_buf\n");return 1;}
    memcpy(xbp,x1,sizeof(float)*(size_t)n_tok*channels);
    memcpy(sbp,stat,sizeof(float)*(size_t)channels*k);
    memcpy(dibp,dinput,sizeof(float)*(size_t)n_tok*hidden);
    memcpy(dpbp,dproj,sizeof(float)*(size_t)n_head*k*hidden);
    if(!wubu_vk_graph_begin(g)){printf("FAIL begin\n");return 1;}
    if(wubu_vk_graph_rec_dynconv(g,xb,sb,dib,dpb,dwb,ob,n_tok,channels,hidden,n_head,k)!=1){printf("FAIL rec\n");return 1;}
    if(!wubu_vk_graph_end(g)){printf("FAIL end\n");return 1;}
    wubu_vk_graph_set_io(g,xbp,sizeof(float)*(size_t)n_tok*channels,obp,sizeof(float)*(size_t)n_tok*channels);
    if(wubu_vk_graph_replay_io(g,x1,g1)!=1){printf("FAIL replay1\n");return 1;}
    if(wubu_vk_graph_replay_io(g,x2,g2)!=1){printf("FAIL replay2\n");return 1;}
    wubu_vk_graph_free(g);
    const int e1=memcmp(g1,y1,sizeof(float)*(size_t)n_tok*channels)==0;
    const int e2=memcmp(g2,y2,sizeof(float)*(size_t)n_tok*channels)==0;
    double mx1=0,mx2=0;
    for(size_t i=0;i<(size_t)n_tok*channels;i++){double a=fabs((double)g1[i]-y1[i]);if(a>mx1)mx1=a;double b=fabs((double)g2[i]-y2[i]);if(b>mx2)mx2=b;}
    printf("%s tok=%d ch=%d hid=%d nh=%d k=%d r1=%d r2=%d maxabs=%.3e/%.3e\n",
           (e1&&e2)?"PASS":"FAIL",n_tok,channels,hidden,n_head,k,e1,e2,mx1,mx2);
    free(x1);free(x2);free(stat);free(dproj);free(dinput);free(y1);free(y2);free(g1);free(g2);
    return !(e1&&e2);
}
int main(void)
{
    int fails=0;
    fails+=run_case(1,2304,512,16,4,11);
    fails+=run_case(4,512,256,8,3,22);
    fails+=run_case(2,2048,1024,16,4,33);
    {   const int NT=1,CH=2304,HID=512,NH=16,K=4;
        vk_graph_t *g=wubu_vk_graph_new();
        float *xbp=NULL,*sbp=NULL,*dibp=NULL,*dpbp=NULL,*dwbp=NULL,*obp=NULL;
        uint64_t xb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)NT*CH,1,&xbp);
        uint64_t sbb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)CH*K,1,&sbp);
        uint64_t dib=wubu_vk_graph_buf(g,sizeof(float)*(size_t)NT*HID,1,&dibp);
        uint64_t dpb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)NH*K*HID,1,&dpbp);
        uint64_t dwb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)NT*NH*K,0,&dwbp);
        uint64_t ob=wubu_vk_graph_buf(g,sizeof(float)*(size_t)NT*CH,1,&obp);
        float *x=malloc(sizeof(float)*(size_t)NT*CH), *o=malloc(sizeof(float)*(size_t)NT*CH);
        srand(5);
        for(size_t i=0;i<(size_t)NT*CH;i++)x[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;
        for(size_t i=0;i<(size_t)CH*K;i++)sbp[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;
        for(size_t i=0;i<(size_t)NT*HID;i++)dibp[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;
        for(size_t i=0;i<(size_t)NH*K*HID;i++)dpbp[i]=(rand()/(float)RAND_MAX-0.5f)*0.2f;
        memcpy(xbp,x,sizeof(float)*(size_t)NT*CH);
        wubu_vk_graph_begin(g);
        wubu_vk_graph_rec_dynconv(g,xb,sbb,dib,dpb,dwb,ob,NT,CH,HID,NH,K);
        wubu_vk_graph_end(g);
        wubu_vk_graph_set_io(g,xbp,sizeof(float)*(size_t)NT*CH,obp,sizeof(float)*(size_t)NT*CH);
        double t0=now_us();
        for(int i=0;i<100;i++){ if(wubu_vk_graph_replay_io(g,x,o)!=1){printf("FAIL timed\n");return 1;} }
        printf("TIMING graph dynconv %.1f us/op\n",(now_us()-t0)/100.0);
        wubu_vk_graph_free(g); free(x); free(o);
    }
    printf(fails?"RESULT FAIL %d\n":"RESULT PASS\n",fails);
    return fails!=0;
}
