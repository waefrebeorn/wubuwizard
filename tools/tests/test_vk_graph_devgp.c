/* test_vk_graph_devgp: slice 7g-a device-gp ring ops. ONE recorded CB containing
 * shortconv_ring_dgp + attn_ring_dgp replays at TWO positions (37, 38) by rewriting
 * only the gp buffer -- the property push-constant gp cannot express. Reference:
 * immediate wubu_vk_shortconv_ring / wubu_vk_attn_ring entries at each gp.
 * Solar lesson: a bit-exact compare on a nonfinite buffer is a FAIL, not a pass. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "wubu_vk_lane.h"
static double now_us(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e6+t.tv_nsec*1e-3; }
int main(void)
{
    const int C=128, CAP=16, K=4;
    const int NH=4, HD=32, NKV=2, KDIM=NKV*HD, EXT=16;
    const int QD=NH*HD;
    float *ring=malloc(sizeof(float)*(size_t)CAP*C), *cw=malloc(sizeof(float)*(size_t)C*K);
    float *cov=malloc(sizeof(float)*C);
    float *q=malloc(sizeof(float)*QD), *kr=malloc(sizeof(float)*(size_t)CAP*KDIM), *vr=malloc(sizeof(float)*(size_t)CAP*KDIM);
    float *bias=malloc(sizeof(float)*(size_t)NH*EXT), *sink=malloc(sizeof(float)*NH);
    float *ao=malloc(sizeof(float)*QD), *refao=malloc(sizeof(float)*QD);
    srand(4242);
    for(size_t i=0;i<(size_t)CAP*C;i++) ring[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;
    for(size_t i=0;i<(size_t)C*K;i++) cw[i]=(rand()/(float)RAND_MAX-0.5f)*0.5f;
    for(size_t i=0;i<(size_t)QD;i++) q[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;
    for(size_t i=0;i<(size_t)CAP*KDIM;i++){ kr[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f; vr[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f; }
    for(size_t i=0;i<(size_t)NH*EXT;i++) bias[i]=(rand()/(float)RAND_MAX-0.5f)*0.2f;
    for(int i=0;i<NH;i++) sink[i]=(rand()/(float)RAND_MAX-0.5f)*0.5f;

    vk_graph_t *g=wubu_vk_graph_new();
    if(!g){printf("FAIL graph_new\n");return 1;}
    float *ringb_p=NULL,*cwb_p=NULL,*cob_p=NULL,*gpb_p=NULL,*qb_p=NULL,*kb_p=NULL,*vb_p=NULL,*bib_p=NULL,*sib_p=NULL,*aob_p=NULL;
    uint64_t ringb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)CAP*C,1,&ringb_p);
    uint64_t cwb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)C*K,1,&cwb_p);
    uint64_t cob=wubu_vk_graph_buf(g,sizeof(float)*C,1,&cob_p);
    uint64_t gpb=wubu_vk_graph_buf(g,4,1,&gpb_p);
    uint64_t qb=wubu_vk_graph_buf(g,sizeof(float)*QD,1,&qb_p);
    uint64_t kb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)CAP*KDIM,1,&kb_p);
    uint64_t vb=wubu_vk_graph_buf(g,sizeof(float)*(size_t)CAP*KDIM,1,&vb_p);
    uint64_t bib=wubu_vk_graph_buf(g,sizeof(float)*(size_t)NH*EXT,1,&bib_p);
    uint64_t sib=wubu_vk_graph_buf(g,sizeof(float)*NH,1,&sib_p);
    uint64_t aob=wubu_vk_graph_buf(g,sizeof(float)*QD,1,&aob_p);
    if(!ringb||!cwb||!cob||!gpb||!qb||!kb||!vb||!bib||!sib||!aob){printf("FAIL graph_buf\n");return 1;}
    memcpy(ringb_p,ring,sizeof(float)*(size_t)CAP*C);
    memcpy(cwb_p,cw,sizeof(float)*(size_t)C*K);
    memcpy(qb_p,q,sizeof(float)*QD);
    memcpy(kb_p,kr,sizeof(float)*(size_t)CAP*KDIM);
    memcpy(vb_p,vr,sizeof(float)*(size_t)CAP*KDIM);
    memcpy(bib_p,bias,sizeof(float)*(size_t)NH*EXT);
    memcpy(sib_p,sink,sizeof(float)*NH);
    *(uint32_t *)gpb_p=37;
    if(!wubu_vk_graph_begin(g)){printf("FAIL begin\n");return 1;}
    if(wubu_vk_graph_rec_shortconv_ring_dgp(g,ringb,cwb,cob,gpb,CAP,C,K)!=1){printf("FAIL rec srdgp\n");return 1;}
    wubu_vk_graph_rec_barrier(g);
    if(wubu_vk_graph_rec_attn_ring_dgp(g,qb,kb,vb,bib,sib,aob,gpb,NH,HD,KDIM,NH/NKV,EXT,CAP)!=1){printf("FAIL rec ardgp\n");return 1;}
    if(!wubu_vk_graph_end(g)){printf("FAIL end\n");return 1;}

    int fails=0;
    for(int rep=0;rep<2;rep++){
        const int gp = rep ? 38 : 37;
        *(uint32_t *)gpb_p=(uint32_t)gp;
        if(wubu_vk_graph_replay(g,cov,cov)!=1){printf("FAIL replay gp=%d\n",gp);return 1;}
        if(wubu_vk_shortconv_ring(ring,CAP,gp,C,cw,K,cov)!=1){printf("FAIL imm sr gp=%d\n",gp);return 1;}
        double msr=0; for(int i=0;i<C;i++){double d=fabs((double)cob_p[i]-cov[i]); if(d>msr)msr=d;}
        const int jlo = gp+1>CAP ? gp+1-CAP : 0, nkey = gp-jlo+1;
        if(wubu_vk_attn_ring(q,kr,vr,bias,sink,NH,HD,KDIM,nkey,NH/NKV,gp,jlo,EXT,CAP,refao)!=1){printf("FAIL imm ar gp=%d\n",gp);return 1;}
        double mar=0; int nb=0;
        for(int i=0;i<QD;i++){double d=fabs((double)aob_p[i]-refao[i]); if(d>mar)mar=d; if(!isfinite(aob_p[i])||!isfinite(refao[i]))nb++;}
        const int ok = msr<1e-5 && mar<1e-4 && nb==0;
        printf("%s devgp replay gp=%d sr maxabs=%.3e attn maxabs=%.3e nonfinite=%d\n",ok?"PASS":"FAIL",gp,msr,mar,nb);
        fails += !ok;
    }
    { double t0=now_us(); for(int i=0;i<50;i++) if(wubu_vk_graph_replay(g,cov,cov)!=1){printf("FAIL timed\n");return 1;}
      printf("TIMING graph devgp %.1f us/op\n",(now_us()-t0)/50.0); }
    wubu_vk_graph_free(g);
    printf(fails?"RESULT FAIL %d\n":"RESULT PASS\n",fails);
    return fails!=0;
}
