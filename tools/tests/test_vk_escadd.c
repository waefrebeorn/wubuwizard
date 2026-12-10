/* test_vk_escadd: GPU expert combine (entry + graph record) vs CPU in2_moe accumulate. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "wubu_vk_lane.h"
static double now_us(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e6+t.tv_nsec*1e-3; }
static int run_case(int n_exps, int d, float dsc, unsigned seed)
{
    float *dn=malloc(sizeof(float)*(size_t)n_exps*d), *w=malloc(sizeof(float)*n_exps);
    float *ref=malloc(sizeof(float)*d), *got=malloc(sizeof(float)*d), *gr=malloc(sizeof(float)*d);
    srand(seed);
    for(size_t i=0;i<(size_t)n_exps*d;i++)dn[i]=(rand()/(float)RAND_MAX-0.5f)*8.0f;
    for(int k=0;k<n_exps;k++){w[k]=rand()/(float)RAND_MAX;ref[k]=0;}
    for(int i=0;i<d;i++){float a=0.0f;for(int k=0;k<n_exps;k++)a+=w[k]*dn[(size_t)k*d+i]*dsc;ref[i]=a;}
    if(wubu_vk_escadd(dn,w,dsc,n_exps,d,got)!=1){printf("FAIL entry n=%d d=%d\n",n_exps,d);return 1;}
    vk_graph_t *g=wubu_vk_graph_new();
    if(!g){printf("FAIL graph_new\n");return 1;}
    float *dbp=NULL,*wbp=NULL,*obp=NULL;
    uint64_t db=wubu_vk_graph_buf(g,sizeof(float)*(size_t)n_exps*d,1,&dbp);
    uint64_t wb=wubu_vk_graph_buf(g,sizeof(float)*n_exps,1,&wbp);
    uint64_t ob=wubu_vk_graph_buf(g,sizeof(float)*d,1,&obp);
    if(!db||!wb||!ob){printf("FAIL graph_buf\n");return 1;}
    memcpy(dbp,dn,sizeof(float)*(size_t)n_exps*d);
    memcpy(wbp,w,sizeof(float)*n_exps);
    if(!wubu_vk_graph_begin(g)){printf("FAIL begin\n");return 1;}
    if(wubu_vk_graph_rec_escadd(g,db,wb,ob,n_exps,d,dsc)!=1){printf("FAIL rec\n");return 1;}
    if(!wubu_vk_graph_end(g)){printf("FAIL end\n");return 1;}
    wubu_vk_graph_set_io(g,dbp,sizeof(float)*n_exps,obp,sizeof(float)*d);
    if(wubu_vk_graph_replay_io(g,dn,gr)!=1){printf("FAIL replay\n");return 1;}
    wubu_vk_graph_free(g);
    /* CPU ref contracts w*dn*dsc into FMA; GPU shader keeps mul+mul+add separate.
       Tolerance class (not bit-exact): relRMS < 1e-6, entry==graph both checked. */
    double se=0,sr=0,sx=0,sy=0; for(int i=0;i<d;i++){double dd=(double)got[i]-ref[i];se+=dd*dd;sr+=(double)ref[i]*ref[i];sx+=dd*dd;sy+=(double)got[i]*got[i];(void)sx;(void)sy;}
    double se2=0,sr2=0; for(int i=0;i<d;i++){double dd=(double)gr[i]-ref[i];se2+=dd*dd;sr2+=(double)ref[i]*ref[i];}
    const double rr_e=sqrt(se/(sr>0?sr:1)), rr_g=sqrt(se2/(sr2>0?sr2:1));
    const int same=memcmp(got,gr,sizeof(float)*d)==0;
    const int bad=!(rr_e<1e-6&&rr_g<1e-6&&same);
    printf("%s n_exps=%d d=%d dsc=%g relRMS=%.3e/%.3e entry==graph=%d\n",
           bad?"FAIL":"PASS",n_exps,d,dsc,rr_e,rr_g,same);
    free(dn);free(w);free(ref);free(got);free(gr);
    return bad;
}
int main(void)
{
    int fails=0;
    fails+=run_case(8,2304,2.0f,11);
    fails+=run_case(4,512,1.5f,22);
    fails+=run_case(1,128,0.5f,33);
    fails+=run_case(16,1024,3.25f,44);
    {   /* timing: graph escadd at engine shape */
        const int NE=8,D=2304;
        float *dn=malloc(sizeof(float)*(size_t)NE*D),*w=malloc(sizeof(float)*NE),*o=malloc(sizeof(float)*D);
        srand(9); for(size_t i=0;i<(size_t)NE*D;i++)dn[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;
        for(int k=0;k<NE;k++)w[k]=0.1f;
        vk_graph_t *g=wubu_vk_graph_new();
        float *dbp=NULL,*wbp=NULL,*obp=NULL;
        uint64_t db=wubu_vk_graph_buf(g,sizeof(float)*(size_t)NE*D,1,&dbp);
        uint64_t wb=wubu_vk_graph_buf(g,sizeof(float)*NE,1,&wbp);
        uint64_t ob=wubu_vk_graph_buf(g,sizeof(float)*D,1,&obp);
        memcpy(dbp,dn,sizeof(float)*(size_t)NE*D); memcpy(wbp,w,sizeof(float)*NE);
        wubu_vk_graph_begin(g); wubu_vk_graph_rec_escadd(g,db,wb,ob,NE,D,2.0f); wubu_vk_graph_end(g);
        wubu_vk_graph_set_io(g,dbp,4,obp,sizeof(float)*D);
        double t0=now_us();
        for(int i=0;i<200;i++){ if(wubu_vk_graph_replay_io(g,dn,o)!=1){printf("FAIL timed\n");return 1;} }
        printf("TIMING graph escadd 8x2304 %.1f us/op\n",(now_us()-t0)/200.0);
        wubu_vk_graph_free(g); free(dn);free(w);free(o);
    }
    printf(fails?"RESULT FAIL %d\n":"RESULT PASS\n",fails);
    return fails!=0;
}
