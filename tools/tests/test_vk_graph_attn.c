/* test_vk_graph_attn: recorded rmsnorm->wq->attn->wo chain replay vs immediate sequence. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "wubu_vk_lane.h"
static double now_us(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e6+t.tv_nsec*1e-3; }
int main(void)
{
    const int NH=16, HD=256, NIN=512, KDIM=2048, NKEY=300, STRIDE=2, GP=299, JLO=0, EXT=1024;
    const int QDIM = NH * HD, TY = 8;
    const size_t qbytes = (size_t) (NIN/32*34) * QDIM, obytes = (size_t) (QDIM/32*34) * NIN;
    uint8_t *rowsq = malloc(qbytes), *rowso = malloc(obytes);
    float *nw = malloc(sizeof(float)*NIN), *x1 = malloc(sizeof(float)*NIN), *x2 = malloc(sizeof(float)*NIN);
    float *K = malloc(sizeof(float)*(size_t)NKEY*KDIM), *V = malloc(sizeof(float)*(size_t)NKEY*KDIM);
    float *bias = malloc(sizeof(float)*(size_t)NH*EXT), *sink = malloc(sizeof(float)*NH);
    float *normd = malloc(sizeof(float)*NIN), *q = malloc(sizeof(float)*QDIM), *ao = malloc(sizeof(float)*QDIM);
    float *y1 = malloc(sizeof(float)*NIN), *y2 = malloc(sizeof(float)*NIN), *g1 = malloc(sizeof(float)*NIN), *g2 = malloc(sizeof(float)*NIN);
    srand(777);
    for (size_t i=0;i<qbytes;i++) rowsq[i]=(uint8_t)rand();
    for (size_t i=0;i<obytes;i++) rowso[i]=(uint8_t)rand();
    for (int i=0;i<NIN;i++){ nw[i]=0.5f+rand()/(float)RAND_MAX; x1[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f; x2[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f; }
    for (size_t i=0;i<(size_t)NKEY*KDIM;i++){ K[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f; V[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f; }
    for (size_t i=0;i<(size_t)NH*EXT;i++) bias[i]=(rand()/(float)RAND_MAX-0.5f)*0.5f;
    for (int i=0;i<NH;i++) sink[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;
    const int64_t TQ=987654322LL, TO=987654323LL;
    int fails=0;
    /* immediate x1 */
    if (wubu_vk_rmsnorm(x1,nw,NIN,1e-5f,normd,1)!=1 || wubu_vk_matvec_bt(TQ,rowsq,TY,QDIM,NIN,normd,1,q)!=1 ||
        wubu_vk_attn_win(q,K,V,bias,sink,NH,HD,KDIM,NKEY,STRIDE,GP,JLO,EXT,ao)!=1 ||
        wubu_vk_matvec_bt(TO,rowso,TY,NIN,QDIM,ao,1,y1)!=1) { printf("FAIL immediate1 declined\n"); return 1; }
    if (wubu_vk_rmsnorm(x2,nw,NIN,1e-5f,normd,1)!=1 || wubu_vk_matvec_bt(TQ,rowsq,TY,QDIM,NIN,normd,1,q)!=1 ||
        wubu_vk_attn_win(q,K,V,bias,sink,NH,HD,KDIM,NKEY,STRIDE,GP,JLO,EXT,ao)!=1 ||
        wubu_vk_matvec_bt(TO,rowso,TY,NIN,QDIM,ao,1,y2)!=1) { printf("FAIL immediate2 declined\n"); return 1; }
    vk_graph_t *g = wubu_vk_graph_new();
    if (!g) { printf("FAIL graph_new\n"); return 1; }
    if (wubu_vk_graph_record_attn(g,TQ,rowsq,TY,QDIM,TO,rowso,TY,NIN,nw,1e-5f,NIN,NH,HD,KDIM,NKEY,STRIDE,GP,JLO,EXT,K,V,bias,sink)!=1) { printf("FAIL record_attn declined\n"); return 1; }
    if (wubu_vk_graph_replay(g,x1,g1)!=1) { printf("FAIL replay1\n"); return 1; }
    if (wubu_vk_graph_replay(g,x2,g2)!=1) { printf("FAIL replay2\n"); return 1; }
    const int e1 = memcmp(g1,y1,sizeof(float)*NIN)==0, e2 = memcmp(g2,y2,sizeof(float)*NIN)==0;
    printf("%s attn-chain replay1 bit-exact: %d\n", e1?"PASS":"FAIL", e1);
    printf("%s attn-chain replay2 bit-exact: %d\n", e2?"PASS":"FAIL", e2);
    fails += !e1; fails += !e2;
    if (!e1) { double mx=0; for(int i=0;i<NIN;i++){double d=fabs((double)g1[i]-y1[i]); if(d>mx)mx=d;} printf("  r1 maxabs=%.3e\n",mx); }
    if (!e2) { double mx=0; for(int i=0;i<NIN;i++){double d=fabs((double)g2[i]-y2[i]); if(d>mx)mx=d;} printf("  r2 maxabs=%.3e\n",mx); }
    {   double t0=now_us();
        for(int i=0;i<100;i++){ wubu_vk_rmsnorm(x1,nw,NIN,1e-5f,normd,1); wubu_vk_matvec_bt(TQ,rowsq,TY,QDIM,NIN,normd,1,q); wubu_vk_attn_win(q,K,V,bias,sink,NH,HD,KDIM,NKEY,STRIDE,GP,JLO,EXT,ao); wubu_vk_matvec_bt(TO,rowso,TY,NIN,QDIM,ao,1,y1); }
        double ti=now_us()-t0; t0=now_us();
        for(int i=0;i<100;i++){ if(wubu_vk_graph_replay(g,x1,g1)!=1){printf("FAIL timed replay\n"); return 1;} }
        double tg=now_us()-t0;
        printf("TIMING immediate %.1f us/op | graph attn-chain %.1f us/op (%.2fx)\n", ti/100.0, tg/100.0, ti/tg);
    }
    wubu_vk_graph_free(g);
    printf(fails?"RESULT FAIL %d\n":"RESULT PASS\n", fails);
    return fails!=0;
}
