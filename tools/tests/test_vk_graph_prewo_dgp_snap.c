/* test_vk_graph_prewo_dgp_snap: slice 7g-c snapshot prewo. Hist convs host-filled once
 * into persistent kcb_/vcb_ at record; CB has NO hist loop. ONE recorded CB
 * (attn2_prewo_dgp -> gatemul -> sumx -> bt wo) replays at gp=10 then gp=11 by
 * rewriting only the gp buffer. References: standalone record_attn2 graphs
 * recorded at gp=10 and gp=11 (accepted 1e-4 wo class from slice 7a).
 * Solar lesson: a bit-exact compare on a nonfinite buffer is a FAIL, not a pass. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "wubu_vk_lane.h"
#include "wubu_iq2q8.h"
static double now_us(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e6+t.tv_nsec*1e-3; }
int main(void)
{
    const int NH=16, HD=256, NKV=8, NIN=512, QDIM=NH*HD, KDIM=NKV*HD, TY=8;
    const int CAP=8, GP1=10, GP2=11, CONVK=4, NROWS_O=NIN;
    const int slot1=GP1%CAP;
    const size_t qb=(size_t)(NIN/32*34)*QDIM, kb=(size_t)(NIN/32*34)*KDIM, ob=(size_t)(QDIM/32*34)*NIN;
    uint8_t *rq=malloc(qb), *rk=malloc(kb), *rv=malloc(kb), *ro=malloc(ob);
    float *nw=malloc(sizeof(float)*NIN), *qcl=malloc(sizeof(float)*QDIM);
    float *x1=malloc(sizeof(float)*NIN), *x2=malloc(sizeof(float)*NIN);
    float *Kh=malloc(sizeof(float)*(size_t)CAP*KDIM), *Vh=malloc(sizeof(float)*(size_t)CAP*KDIM);
    float *kcw=malloc(sizeof(float)*(size_t)KDIM*CONVK), *vcw=malloc(sizeof(float)*(size_t)KDIM*CONVK);
    float *bias=malloc(sizeof(float)*(size_t)NH*1024), *sink=malloc(sizeof(float)*NH);
    float *act=malloc(sizeof(float)*NIN), *krow=malloc(sizeof(float)*KDIM), *vrow=malloc(sizeof(float)*KDIM);
    float *g1=malloc(sizeof(float)*NIN), *g2=malloc(sizeof(float)*NIN);
    float *p1=malloc(sizeof(float)*NIN), *p2=malloc(sizeof(float)*NIN);
    srand(31337);
    { const int qrow=(NIN/32)*34, krowb=(NIN/32)*34, orow=(QDIM/32)*34;
      float *tmp=malloc(sizeof(float)*NIN);
      for(int r=0;r<QDIM;r++){ for(int i=0;i<NIN;i++) tmp[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;
        in2_q8_0_quantise(tmp,NIN/32,(in2_q8_0_blk*)(rq+(size_t)r*qrow)); }
      for(int r=0;r<KDIM;r++){ for(int i=0;i<NIN;i++) tmp[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;
        in2_q8_0_quantise(tmp,NIN/32,(in2_q8_0_blk*)(rk+(size_t)r*krowb));
        in2_q8_0_quantise(tmp,NIN/32,(in2_q8_0_blk*)(rv+(size_t)r*krowb)); }
      float *tmp2=malloc(sizeof(float)*QDIM);
      for(int r=0;r<NIN;r++){ for(int i=0;i<QDIM;i++) tmp2[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;
        in2_q8_0_quantise(tmp2,QDIM/32,(in2_q8_0_blk*)(ro+(size_t)r*orow)); }
      free(tmp); free(tmp2);
    }
    for(int i=0;i<NIN;i++){nw[i]=0.5f+rand()/(float)RAND_MAX;x1[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;x2[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;}
    for(int i=0;i<QDIM;i++)qcl[i]=0.5f+rand()/(float)RAND_MAX;
    for(size_t i=0;i<(size_t)CAP*KDIM;i++){Kh[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;Vh[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;}
    for(size_t i=0;i<(size_t)KDIM*CONVK;i++){kcw[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;vcw[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;}
    for(size_t i=0;i<(size_t)NH*1024;i++)bias[i]=(rand()/(float)RAND_MAX-0.5f)*0.5f;
    for(int i=0;i<NH;i++)sink[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;
    const int64_t TQ=987654330LL,TK=987654331LL,TV=987654332LL,TO=987654333LL;
    /* snapshot history through gp1-1: x1 projected into slot1 */
    if (wubu_vk_rmsnorm(x1,nw,NIN,1e-5f,act,1)!=1) { printf("FAIL restore rms\n"); return 1; }
    if (wubu_vk_matvec(TK,rk,TY,KDIM,NIN,act,krow)!=1) { printf("FAIL restore wk\n"); return 1; }
    if (wubu_vk_matvec(TV,rv,TY,KDIM,NIN,act,vrow)!=1) { printf("FAIL restore wv\n"); return 1; }
    memcpy(Kh+(size_t)slot1*KDIM,krow,sizeof(float)*KDIM);
    memcpy(Vh+(size_t)slot1*KDIM,vrow,sizeof(float)*KDIM);

    vk_graph_t *gs1=wubu_vk_graph_new();
    if(!gs1){printf("FAIL new s1\n");return 1;}
    if(wubu_vk_graph_record_attn2(gs1,TQ,rq,TY,TK,rk,TY,TV,rv,TY,TO,ro,TY,NROWS_O,nw,qcl,1e-5f,NIN,NH,HD,NKV,GP1,CAP,CONVK,kcw,vcw,Kh,Vh,bias,sink)!=1){printf("FAIL record s1\n");return 1;}
    vk_graph_t *gs2=wubu_vk_graph_new();
    if(!gs2){printf("FAIL new s2\n");return 1;}
    if(wubu_vk_graph_record_attn2(gs2,TQ,rq,TY,TK,rk,TY,TV,rv,TY,TO,ro,TY,NROWS_O,nw,qcl,1e-5f,NIN,NH,HD,NKV,GP2,CAP,CONVK,kcw,vcw,Kh,Vh,bias,sink)!=1){printf("FAIL record s2\n");return 1;}

    /* host snapshot: post-conv/clip (K) and post-conv/rmsnorm (V) rows for every slot */
    float *kcb_snap=malloc(sizeof(float)*(size_t)CAP*KDIM), *vcb_snap=malloc(sizeof(float)*(size_t)CAP*KDIM);
    { float *row=malloc(sizeof(float)*KDIM);
      for(int sl=0;sl<CAP;sl++){
        if(wubu_vk_shortconv_ring(Kh,CAP,sl+CAP,KDIM,kcw,CONVK,row)!=1){printf("FAIL snap srk\n");return 1;}
        if(wubu_vk_l2clip(row,NULL,NKV,HD,22.6274166f,1,row)!=1){printf("FAIL snap lc\n");return 1;}
        memcpy(kcb_snap+(size_t)sl*KDIM,row,sizeof(float)*KDIM);
        if(wubu_vk_shortconv_ring(Vh,CAP,sl+CAP,KDIM,vcw,CONVK,row)!=1){printf("FAIL snap srv\n");return 1;}
        for(int h=0;h<NKV;h++) if(wubu_vk_rmsnorm(row+(size_t)h*HD,NULL,HD,1e-5f,row+(size_t)h*HD,1)!=1){printf("FAIL snap rn\n");return 1;}
        memcpy(vcb_snap+(size_t)sl*KDIM,row,sizeof(float)*KDIM);
      }
      free(row); }
    vk_graph_t *gp=wubu_vk_graph_new();
    if(!gp){printf("FAIL new p\n");return 1;}
    float *xb=NULL,*obp=NULL,*gbig=NULL,*gated=NULL,*sxb=NULL,*gpbp=NULL;
    uint64_t hxb=wubu_vk_graph_buf(gp,sizeof(float)*NIN,1,&xb);
    uint64_t hob=wubu_vk_graph_buf(gp,sizeof(float)*NIN,1,&obp);
    uint64_t hbig=wubu_vk_graph_buf(gp,sizeof(float)*QDIM,1,&gbig);
    uint64_t hgat=wubu_vk_graph_buf(gp,sizeof(float)*QDIM,0,&gated);
    uint64_t hsx=wubu_vk_graph_buf(gp,sizeof(float)*(QDIM/16),0,&sxb);
    uint64_t hgpb=wubu_vk_graph_buf(gp,8,1,&gpbp);
    if(!hxb||!hob||!hbig||!hgat||!hsx||!hgpb){printf("FAIL buf\n");return 1;}
    for(int i=0;i<QDIM;i++)gbig[i]=1000.0f;
    *(uint32_t *)gpbp=(uint32_t)GP1; ((uint32_t *)gpbp)[1]=(uint32_t)CAP; /* gp buffer = {gp,cap} */
    uint64_t ao=0;
    if(!wubu_vk_graph_begin(gp)){printf("FAIL begin p\n");return 1;}
    if(wubu_vk_graph_rec_attn2_prewo_dgp_snap(gp,TQ,rq,TY,TK,rk,TY,TV,rv,TY,TO,ro,TY,NROWS_O,nw,qcl,1e-5f,NIN,NH,HD,NKV,GP1,CAP,CONVK,kcw,vcw,Kh,Vh,bias,sink,kcb_snap,vcb_snap,hxb,hgpb,&ao,NULL,NULL)!=1){printf("FAIL rec dgp\n");return 1;}
    wubu_vk_graph_rec_barrier(gp);
    if(wubu_vk_graph_rec_gatemul(gp,ao,hbig,hgat,QDIM)!=1){printf("FAIL gatemul\n");return 1;}
    wubu_vk_graph_rec_barrier(gp);
    if(wubu_vk_graph_rec_sumx(gp,hgat,0,hsx,0,1,QDIM)!=1){printf("FAIL sumx\n");return 1;}
    wubu_vk_graph_rec_barrier(gp);
    if(wubu_vk_graph_rec_bt(gp,TO,ro,TY,NIN,QDIM,hgat,hsx,hob)!=1){printf("FAIL bt\n");return 1;}
    if(!wubu_vk_graph_end(gp)){printf("FAIL end p\n");return 1;}
    wubu_vk_graph_set_io(gp,xb,sizeof(float)*NIN,obp,sizeof(float)*NIN);

    if(wubu_vk_graph_replay(gs1,x1,g1)!=1){printf("FAIL replay s1\n");return 1;}
    if(wubu_vk_graph_replay(gs2,x2,g2)!=1){printf("FAIL replay s2\n");return 1;}
    if(wubu_vk_graph_replay_io(gp,x1,p1)!=1){printf("FAIL replay p1\n");return 1;}
    *(uint32_t *)gpbp=(uint32_t)GP2; ((uint32_t *)gpbp)[1]=(uint32_t)CAP;
    if(wubu_vk_graph_replay_io(gp,x2,p2)!=1){printf("FAIL replay p2\n");return 1;}

    int fails=0;
    { double m1=0,m2=0; int nb=0;
      for(int k=0;k<NIN;k++){double d=fabs((double)p1[k]-g1[k]); if(d>m1)m1=d; d=fabs((double)p2[k]-g2[k]); if(d>m2)m2=d; if(!isfinite(p1[k])||!isfinite(p2[k])||!isfinite(g1[k])||!isfinite(g2[k]))nb++;}
      const int e1=m1<=1e-4, e2=m2<=1e-4;
      printf("%s dgp_snap gp=%d matches standalone (maxabs %.3e)\n",e1?"PASS":"FAIL",GP1,m1);
      printf("%s dgp_snap gp=%d matches standalone (maxabs %.3e)\n",e2?"PASS":"FAIL",GP2,m2);
      printf("nonfinite=%d\n",nb);
      fails += !(e1&&e2&&nb==0);
    }
    { double t0=now_us(); for(int i=0;i<50;i++) if(wubu_vk_graph_replay_io(gp,x1,p1)!=1){printf("FAIL timed\n");return 1;}
      printf("TIMING graph prewo_dgp_snap %.1f us/op\n",(now_us()-t0)/50.0); }
    printf(fails?"RESULT FAIL\n":"RESULT PASS\n");
    return fails!=0;
}
