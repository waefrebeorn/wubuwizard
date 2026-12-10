/* test_vk_graph_ops: rec-op graph (rmsnorm -> mixattn -> msggate) replay vs immediate entries. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "wubu_vk_lane.h"
static double now_us(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e6+t.tv_nsec*1e-3; }
int main(void)
{
    const int D=512, N=5, NQ=1, RANK=64;
    const float EPS=1e-5f;
    float *streams=malloc(sizeof(float)*(size_t)N*D), *queries=malloc(sizeof(float)*(size_t)NQ*D);
    float *down=malloc(sizeof(float)*(size_t)RANK*2*D), *forget=malloc(sizeof(float)*(size_t)D*RANK), *msgp=malloc(sizeof(float)*(size_t)D*RANK);
    float *x1=malloc(sizeof(float)*D), *x2=malloc(sizeof(float)*D);
    float *nr=malloc(sizeof(float)*(size_t)N*D), *msg=malloc(sizeof(float)*D);
    float *y1=malloc(sizeof(float)*D), *y2=malloc(sizeof(float)*D), *g1=malloc(sizeof(float)*D), *g2=malloc(sizeof(float)*D);
    srand(2024);
    for(size_t i=0;i<(size_t)N*D;i++)streams[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;
    for(size_t i=0;i<(size_t)NQ*D;i++)queries[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;
    for(size_t i=0;i<(size_t)RANK*2*D;i++)down[i]=(rand()/(float)RAND_MAX-0.5f)*0.05f;
    for(size_t i=0;i<(size_t)D*RANK;i++){forget[i]=(rand()/(float)RAND_MAX-0.5f)*0.1f;msgp[i]=(rand()/(float)RAND_MAX-0.5f)*0.1f;}
    for(int i=0;i<D;i++){x1[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;x2[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;}
    int fails=0;
    /* immediate x1/x2 */
    for(int rep=0;rep<2;rep++){
        const float *x=rep?x2:x1; float *y=rep?y2:y1;
        if(wubu_vk_rmsnorm(streams,NULL,D,EPS,nr,N)!=1){printf("FAIL imm rms\n");return 1;}
        if(wubu_vk_mixattn(nr,queries,N,NQ,D,msg)!=1){printf("FAIL imm mix\n");return 1;}
        if(wubu_vk_msggate(x,msg,down,forget,msgp,D,RANK,EPS,y)!=1){printf("FAIL imm gate\n");return 1;}
    }
    /* graph */
    vk_graph_t *g=wubu_vk_graph_new();
    if(!g){printf("FAIL graph_new\n");return 1;}
    float *xbp=NULL,*sbp=NULL,*nrb=NULL,*qbp=NULL,*msgp2=NULL,*dbp=NULL,*fbp=NULL,*gbp=NULL,*obp=NULL;
    uint64_t xb=wubu_vk_graph_buf(g,sizeof(float)*D,1,&xbp);
    uint64_t sb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)N*D,1,&sbp);
    uint64_t nrb2=wubu_vk_graph_buf(g,sizeof(float)*(size_t)N*D,0,&nrb);
    uint64_t qb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)NQ*D,1,&qbp);
    uint64_t msgb=wubu_vk_graph_buf(g,sizeof(float)*D,0,&msgp2);
    uint64_t db=wubu_vk_graph_buf(g,sizeof(float)*(size_t)RANK*2*D,1,&dbp);
    uint64_t fb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)D*RANK,1,&fbp);
    uint64_t gb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)D*RANK,1,&gbp);
    uint64_t ob=wubu_vk_graph_buf(g,sizeof(float)*D,1,&obp);
    if(!xb||!sb||!nrb2||!qb||!msgb||!db||!fb||!gb||!ob){printf("FAIL graph_buf\n");return 1;}
    memcpy(sbp,streams,sizeof(float)*(size_t)N*D);
    memcpy(qbp,queries,sizeof(float)*(size_t)NQ*D);
    memcpy(dbp,down,sizeof(float)*(size_t)RANK*2*D);
    memcpy(fbp,forget,sizeof(float)*(size_t)D*RANK);
    memcpy(gbp,msgp,sizeof(float)*(size_t)D*RANK);
    if(!wubu_vk_graph_begin(g)){printf("FAIL begin\n");return 1;}
    int ok=1;
    ok &= wubu_vk_graph_rec_rmsnorm(g,sb,0,wubu_vk_graph_buf(g,4,0,NULL),0,nrb2,0,D,N,EPS,0);
    wubu_vk_graph_rec_barrier(g);
    ok &= wubu_vk_graph_rec_mixattn(g,nrb2,0,qb,0,msgb,0,N,NQ,D);
    wubu_vk_graph_rec_barrier(g);
    ok &= wubu_vk_graph_rec_msggate(g,xb,0,msgb,0,db,0,fb,0,gb,0,ob,0,D,RANK,EPS);
    if(!ok||!wubu_vk_graph_end(g)){printf("FAIL record ops ok=%d\n",ok);return 1;}
    wubu_vk_graph_set_io(g,xbp,sizeof(float)*D,obp,sizeof(float)*D);
    if(wubu_vk_graph_replay_io(g,x1,g1)!=1){printf("FAIL replay1\n");return 1;}
    if(wubu_vk_graph_replay_io(g,x2,g2)!=1){printf("FAIL replay2\n");return 1;}
    const int e1=memcmp(g1,y1,sizeof(float)*D)==0, e2=memcmp(g2,y2,sizeof(float)*D)==0;
    printf("%s rec-ops replay1 bit-exact: %d\n",e1?"PASS":"FAIL",e1);
    printf("%s rec-ops replay2 bit-exact: %d\n",e2?"PASS":"FAIL",e2);
    fails+=!e1; fails+=!e2;
    if(!e1){double mx=0;for(int i=0;i<D;i++){double d=fabs((double)g1[i]-y1[i]);if(d>mx)mx=d;}printf("  r1 maxabs=%.3e\n",mx);}
    if(!e2){double mx=0;for(int i=0;i<D;i++){double d=fabs((double)g2[i]-y2[i]);if(d>mx)mx=d;}printf("  r2 maxabs=%.3e\n",mx);}
    {   double t0=now_us();
        for(int i=0;i<100;i++){ if(wubu_vk_graph_replay_io(g,x1,g1)!=1){printf("FAIL timed\n");return 1;} }
        printf("TIMING graph rec-ops %.1f us/op\n",(now_us()-t0)/100.0);
    }
    wubu_vk_graph_free(g);
    printf(fails?"RESULT FAIL %d\n":"RESULT PASS\n",fails);
    return fails!=0;
}
