/* test_vk_graph_prewo_relbias: slice 7g-c/e CB + relbias chain in-CB (bt wrel/sink -> l2clip -> relbias -> bib_/sib_, 2026-12-09). Msg variant only; prenorm variant unchanged regression. */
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
    const int CAP=8, GP1=10, GP2=11, CONVK=4, NROWS_O=NIN, RANK=64, EXT=1024, DREL2=3*HD/NH; /* relbias gate (2026-12-09) */
    const size_t qb=(size_t)(NIN/32*34)*QDIM, kb=(size_t)(NIN/32*34)*KDIM, ob=(size_t)(QDIM/32*34)*NIN;
    uint8_t *rq=malloc(qb), *rk=malloc(kb), *rv=malloc(kb), *ro=malloc(ob);
    uint8_t *rwrel=malloc((size_t)(NIN/32*34)*(size_t)NH*DREL2), *rsink=malloc((size_t)(NIN/32*34)*NH);
    float *relP=malloc(sizeof(float)*(size_t)EXT*DREL2), *relscale=malloc(sizeof(float)*(size_t)NH*DREL2);
    float *nw=malloc(sizeof(float)*NIN), *qcl=malloc(sizeof(float)*QDIM);
    float *x1=malloc(sizeof(float)*NIN), *x2=malloc(sizeof(float)*NIN);
    float *Kh=malloc(sizeof(float)*(size_t)CAP*KDIM), *Vh=malloc(sizeof(float)*(size_t)CAP*KDIM);
    float *kcw=malloc(sizeof(float)*(size_t)KDIM*CONVK), *vcw=malloc(sizeof(float)*(size_t)KDIM*CONVK);
    float *bias=malloc(sizeof(float)*(size_t)NH*1024), *sink=malloc(sizeof(float)*NH);
    float *msgdw[3], *msgfw[3], *msggw[3], *msgs1, *msgs2;
    float *m1=malloc(sizeof(float)*NIN), *m2=malloc(sizeof(float)*NIN);
    float *p1=malloc(sizeof(float)*QDIM), *p2=malloc(sizeof(float)*QDIM);
    float *r1=malloc(sizeof(float)*QDIM), *r2=malloc(sizeof(float)*QDIM);
    srand(424242);
    { const int qrow=(NIN/32)*34, krowb=(NIN/32)*34, orow=(QDIM/32)*34;
      float *tmp=malloc(sizeof(float)*NIN);
      for(int r=0;r<QDIM;r++){ for(int i=0;i<NIN;i++) tmp[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;
        in2_q8_0_quantise(tmp,NIN/32,(in2_q8_0_blk*)(rq+(size_t)r*qrow)); }
      for(int r=0;r<KDIM;r++){ for(int i=0;i<NIN;i++) tmp[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;
        in2_q8_0_quantise(tmp,NIN/32,(in2_q8_0_blk*)(rk+(size_t)r*krowb));
        in2_q8_0_quantise(tmp,NIN/32,(in2_q8_0_blk*)(rv+(size_t)r*krowb)); }
      for(int r=0;r<NH*DREL2;r++){ for(int i=0;i<NIN;i++) tmp[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;
        in2_q8_0_quantise(tmp,NIN/32,(in2_q8_0_blk*)(rwrel+(size_t)r*qrow)); }
      for(int r=0;r<NH;r++){ for(int i=0;i<NIN;i++) tmp[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;
        in2_q8_0_quantise(tmp,NIN/32,(in2_q8_0_blk*)(rsink+(size_t)r*qrow)); }
      float *tmp2=malloc(sizeof(float)*QDIM);
      for(int r=0;r<NIN;r++){ for(int i=0;i<QDIM;i++) tmp2[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;
        in2_q8_0_quantise(tmp2,QDIM/32,(in2_q8_0_blk*)(ro+(size_t)r*orow)); }
      free(tmp); free(tmp2);
    }
    for(int i=0;i<NIN;i++){nw[i]=0.5f+rand()/(float)RAND_MAX;x1[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;x2[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;
                           m1[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;m2[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;}
    for(int i=0;i<QDIM;i++)qcl[i]=0.5f+rand()/(float)RAND_MAX;
    for(size_t i=0;i<(size_t)CAP*KDIM;i++){Kh[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;Vh[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;}
    for(size_t i=0;i<(size_t)KDIM*CONVK;i++){kcw[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;vcw[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;}
    for(size_t i=0;i<(size_t)NH*1024;i++)bias[i]=(rand()/(float)RAND_MAX-0.5f)*0.5f;
    for(int i=0;i<NH;i++)sink[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;
    for(size_t i=0;i<(size_t)EXT*DREL2;i++)relP[i]=(rand()/(float)RAND_MAX-0.5f)*0.04f;
    for(size_t i=0;i<(size_t)NH*DREL2;i++)relscale[i]=0.5f+rand()/(float)RAND_MAX;
    msgs1=malloc(sizeof(float)*4*NIN); msgs2=malloc(sizeof(float)*4*NIN);
    for(int s3=0;s3<3;s3++){
        msgdw[s3]=malloc(sizeof(float)*(size_t)RANK*2*NIN);
        msgfw[s3]=malloc(sizeof(float)*(size_t)RANK*NIN);
        msggw[s3]=malloc(sizeof(float)*(size_t)RANK*NIN);
        for(size_t i=0;i<(size_t)RANK*2*NIN;i++)msgdw[s3][i]=(rand()/(float)RAND_MAX-0.5f)*0.1f;
        for(size_t i=0;i<(size_t)RANK*NIN;i++){msgfw[s3][i]=(rand()/(float)RAND_MAX-0.5f)*0.1f;msggw[s3][i]=(rand()/(float)RAND_MAX-0.5f)*0.1f;}
        for(int i=0;i<NIN;i++){msgs1[s3*NIN+i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;msgs2[s3*NIN+i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;}
    }
    for(int i=0;i<NIN;i++){msgs1[3*NIN+i]=0.0f;msgs2[3*NIN+i]=0.0f;}
    const int64_t TQ=987654340LL,TK=987654341LL,TV=987654342LL,TO=987654343LL,TWREL=987654344LL,TSINK=987654345LL;

    /* host snapshot rows (same construction as slice 7g-c gate) */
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

    /* immediate reference per gp: msggate+rmsnorm per slot, matvecs, conv current, attn */
    float *gated=malloc(sizeof(float)*NIN), *xn0=malloc(sizeof(float)*NIN), *xn1=malloc(sizeof(float)*NIN), *xn2=malloc(sizeof(float)*NIN);
    float *qbuf=malloc(sizeof(float)*QDIM), *krow=malloc(sizeof(float)*KDIM), *vrow=malloc(sizeof(float)*KDIM), *crow=malloc(sizeof(float)*KDIM);
    float *Kring=malloc(sizeof(float)*(size_t)CAP*KDIM), *Vring=malloc(sizeof(float)*(size_t)CAP*KDIM);
    const int gps[2]={GP1,GP2}; const float *xs[2]={x1,x2}; const float *mss[2]={msgs1,msgs2}; float *refs[2]={r1,r2};
    memcpy(Kring,Kh,sizeof(float)*(size_t)CAP*KDIM); memcpy(Vring,Vh,sizeof(float)*(size_t)CAP*KDIM); /* rings evolve in lockstep across replays */
    for(int t2=0;t2<2;t2++){
        const int gp=gps[t2]; const float *x=xs[t2]; const float *ms=mss[t2];
        float *xns[3]={xn0,xn1,xn2};
        for(int s3=0;s3<3;s3++){
            if(wubu_vk_msggate(x,ms+(size_t)s3*NIN,msgdw[s3],msgfw[s3],msggw[s3],NIN,RANK,1e-5f,gated)!=1){printf("FAIL imm mg\n");return 1;}
            if(wubu_vk_rmsnorm(gated,nw,NIN,1e-5f,xns[s3],1)!=1){printf("FAIL imm rn\n");return 1;}
        }
        { float *rs2r=malloc(sizeof(float)*(size_t)NH*DREL2); /* relbias reference: bias/sink from xn0 (2026-12-09) */
          if(wubu_vk_matvec(TWREL,rwrel,TY,NH*DREL2,NIN,xn0,rs2r)!=1){printf("FAIL imm wrel\n");return 1;}
          if(wubu_vk_l2clip(rs2r,relscale,NH,DREL2,8.0f,1,rs2r)!=1){printf("FAIL imm lcrs\n");return 1;}
          if(wubu_vk_matvec(TSINK,rsink,TY,NH,NIN,xn0,sink)!=1){printf("FAIL imm sink\n");return 1;}
          for(int h2=0;h2<NH;h2++)for(int d2=0;d2<EXT;d2++){double acc=0;for(int r2=0;r2<DREL2;r2++)acc+=(double)rs2r[(size_t)h2*DREL2+r2]*(double)relP[(size_t)d2*DREL2+r2];bias[(size_t)h2*EXT+d2]=(float)acc;}
          free(rs2r); }
        if(wubu_vk_matvec(TQ,rq,TY,QDIM,NIN,xn0,qbuf)!=1){printf("FAIL imm wq\n");return 1;}
        if(wubu_vk_l2clip(qbuf,qcl,NH,HD,22.6274166f,1,qbuf)!=1){printf("FAIL imm lcq\n");return 1;}
        if(wubu_vk_matvec(TK,rk,TY,KDIM,NIN,xn1,krow)!=1){printf("FAIL imm wk\n");return 1;}
        if(wubu_vk_matvec(TV,rv,TY,KDIM,NIN,xn2,vrow)!=1){printf("FAIL imm wv\n");return 1;}
        /* rings persist: slot gp%CAP overwritten below, older slots keep prior appends */
        memcpy(Kring+(size_t)(gp%CAP)*KDIM,krow,sizeof(float)*KDIM);
        memcpy(Vring+(size_t)(gp%CAP)*KDIM,vrow,sizeof(float)*KDIM);
        if(wubu_vk_shortconv_ring(Kring,CAP,gp,KDIM,kcw,CONVK,crow)!=1){printf("FAIL imm srk\n");return 1;}
        if(wubu_vk_l2clip(crow,NULL,NKV,HD,22.6274166f,1,crow)!=1){printf("FAIL imm lck\n");return 1;}
        /* place current post rows into snapshot copies for attn */
        static float *kc2=NULL,*vc2=NULL;
        if(!kc2){kc2=malloc(sizeof(float)*(size_t)CAP*KDIM);vc2=malloc(sizeof(float)*(size_t)CAP*KDIM);
                 memcpy(kc2,kcb_snap,sizeof(float)*(size_t)CAP*KDIM); memcpy(vc2,vcb_snap,sizeof(float)*(size_t)CAP*KDIM);} /* persist across replays */
        memcpy(kc2+(size_t)(gp%CAP)*KDIM,crow,sizeof(float)*KDIM);
        if(wubu_vk_shortconv_ring(Vring,CAP,gp,KDIM,vcw,CONVK,crow)!=1){printf("FAIL imm srv\n");return 1;}
        for(int h=0;h<NKV;h++) if(wubu_vk_rmsnorm(crow+(size_t)h*HD,NULL,HD,1e-5f,crow+(size_t)h*HD,1)!=1){printf("FAIL imm rnv\n");return 1;}
        memcpy(vc2+(size_t)(gp%CAP)*KDIM,crow,sizeof(float)*KDIM);
        const int jlo=(gp+1> CAP)? gp+1-CAP:0; const int nkey=gp-jlo+1;
        if(wubu_vk_attn_ring(qbuf,kc2,vc2,bias,sink,NH,HD,KDIM,nkey,NH/NKV,gp,jlo,EXT,CAP,refs[t2])!=1){printf("FAIL imm ar\n");return 1;}
    }

    vk_graph_t *gp=wubu_vk_graph_new();
    if(!gp){printf("FAIL new p\n");return 1;}
    float *xb=NULL,*obp=NULL,*gpbp=NULL,*msgp=NULL;
    uint64_t hxb=wubu_vk_graph_buf(gp,sizeof(float)*NIN,1,&xb);
    uint64_t hob=wubu_vk_graph_buf(gp,sizeof(float)*QDIM,1,&obp);
    uint64_t hgpb=wubu_vk_graph_buf(gp,8,1,&gpbp);
    uint64_t hmsg=wubu_vk_graph_buf(gp,sizeof(float)*4*NIN,1,&msgp);
    if(!hxb||!hob||!hgpb||!hmsg){printf("FAIL buf\n");return 1;}
    memcpy(msgp,msgs1,sizeof(float)*4*NIN);
    *(uint32_t *)gpbp=(uint32_t)GP1; ((uint32_t *)gpbp)[1]=(uint32_t)CAP; /* gp buffer = {gp,cap} */
    uint64_t ao=0, xn0b=0;
    if(!wubu_vk_graph_begin(gp)){printf("FAIL begin p\n");return 1;}
    if(!wubu_vk_graph_rec_attn2_prewo_dgp_snap_msg(gp,TQ,rq,TY,TK,rk,TY,TV,rv,TY,TO,ro,TY,NROWS_O,nw,qcl,1e-5f,NIN,NH,HD,NKV,GP1,CAP,CONVK,kcw,vcw,Kh,Vh,bias,sink,kcb_snap,vcb_snap,hxb,hgpb,hmsg,msgdw,msgfw,msggw,RANK,&ao,&xn0b,NULL,NULL,0,NULL,NULL,1,TWREL,rwrel,TY,TSINK,rsink,TY,relP,relscale,DREL2,EXT,1)){printf("FAIL rec msg\n");return 1;}
    if(!wubu_vk_graph_end(gp)){printf("FAIL end p\n");return 1;}
    float *aomap=wubu_vk_graph_buf_map(gp,ao); /* stop_before_wo: output lives in attn_out buf */
    if(!aomap){printf("FAIL ao map\n");return 1;}
    (void)hob; (void)obp;
    wubu_vk_graph_set_io(gp,xb,sizeof(float)*NIN,aomap,sizeof(float)*QDIM);

    if(wubu_vk_graph_replay_io(gp,x1,p1)!=1){printf("FAIL replay p1\n");return 1;}
    memcpy(msgp,msgs2,sizeof(float)*4*NIN);
    *(uint32_t *)gpbp=(uint32_t)GP2; ((uint32_t *)gpbp)[1]=(uint32_t)CAP;
    if(wubu_vk_graph_replay_io(gp,x2,p2)!=1){printf("FAIL replay p2\n");return 1;}
    /* pre_normed variant: host fills normed xn buffers per replay (7g-e engine seam) */
    { vk_graph_t *gq=wubu_vk_graph_new(); float *xb2=NULL,*ob2=NULL,*gpb2=NULL,*xn0m2=NULL,*xn1m2=NULL,*xn2m2=NULL;
      uint64_t hxb2=wubu_vk_graph_buf(gq,sizeof(float)*NIN,1,&xb2);
      uint64_t hob2=wubu_vk_graph_buf(gq,sizeof(float)*QDIM,1,&ob2);
      uint64_t hgpb2=wubu_vk_graph_buf(gq,8,1,&gpb2);
      if(!hxb2||!hob2||!hgpb2||!wubu_vk_graph_begin(gq)){printf("FAIL prenorm new\n");return 1;}
      uint64_t ao2=0,x0=0,x1h=0,x2h=0;
      if(!wubu_vk_graph_rec_attn2_prewo_dgp_snap_msg(gq,TQ,rq,TY,TK,rk,TY,TV,rv,TY,TO,ro,TY,NROWS_O,nw,qcl,1e-5f,NIN,NH,HD,NKV,GP1,CAP,CONVK,kcw,vcw,Kh,Vh,bias,sink,kcb_snap,vcb_snap,hxb2,hgpb2,0,NULL,NULL,NULL,RANK,&ao2,&x0,NULL,NULL,1,&x1h,&x2h,1,TWREL,rwrel,TY,TSINK,rsink,TY,relP,relscale,DREL2,EXT,1)){printf("FAIL rec prenorm\n");return 1;}
      if(!wubu_vk_graph_end(gq)){printf("FAIL end prenorm\n");return 1;}
      float *aom2=wubu_vk_graph_buf_map(gq,ao2); xn0m2=wubu_vk_graph_buf_map(gq,x0); xn1m2=wubu_vk_graph_buf_map(gq,x1h); xn2m2=wubu_vk_graph_buf_map(gq,x2h);
      if(!aom2||!xn0m2||!xn1m2||!xn2m2){printf("FAIL prenorm maps\n");return 1;}
      wubu_vk_graph_set_io(gq,xb2,sizeof(float)*NIN,aom2,sizeof(float)*QDIM);
      float *gg=malloc(sizeof(float)*NIN), *xx[3]={malloc(sizeof(float)*NIN),malloc(sizeof(float)*NIN),malloc(sizeof(float)*NIN)};
      float *xms[3]={xn0m2,xn1m2,xn2m2};
      for(int s3=0;s3<3;s3++){
        if(wubu_vk_msggate(x1,msgs1+(size_t)s3*NIN,msgdw[s3],msgfw[s3],msggw[s3],NIN,RANK,1e-5f,gg)!=1){printf("FAIL pn mg\n");return 1;}
        if(wubu_vk_rmsnorm(gg,nw,NIN,1e-5f,xx[s3],1)!=1){printf("FAIL pn rn\n");return 1;}
        memcpy(xms[s3],xx[s3],sizeof(float)*NIN);
      }
      *(uint32_t *)gpb2=(uint32_t)GP1; ((uint32_t *)gpb2)[1]=(uint32_t)CAP;
      if(wubu_vk_graph_replay_io(gq,x1,p1)!=1){printf("FAIL replay pn\n");return 1;}
      double md=0; int nb2=0; for(int k=0;k<QDIM;k++){double d=fabs((double)p1[k]-r1[k]); if(d>md)md=d; if(!isfinite(p1[k]))nb2++;}
      printf("%s prenorm gp=%d matches immediate chain (maxabs %.3e)\n",(md<=2e-3&&nb2==0)?"PASS":"FAIL",GP1,md);
      if(!(md<=2e-3&&nb2==0)) { printf("RESULT FAIL\n"); return 1; }
    }

    /* pass-1 leg (7i): snap_relb graph (rmsnorm+relbias in-CB) vs prenorm graph fed rmsnorm(x) in all slots */
    { vk_graph_t *g1=wubu_vk_graph_new(); vk_graph_t *g2=wubu_vk_graph_new();
      float *xb1=NULL,*ob1=NULL,*gpb1=NULL,*xb3=NULL,*ob3=NULL,*gpb3=NULL;
      uint64_t hxb1=wubu_vk_graph_buf(g1,sizeof(float)*NIN,1,&xb1);
      uint64_t hob1=wubu_vk_graph_buf(g1,sizeof(float)*QDIM,1,&ob1);
      uint64_t hgpb1=wubu_vk_graph_buf(g1,8,1,&gpb1);
      uint64_t hxb3=wubu_vk_graph_buf(g2,sizeof(float)*NIN,1,&xb3);
      uint64_t hob3=wubu_vk_graph_buf(g2,sizeof(float)*QDIM,1,&ob3);
      uint64_t hgpb3=wubu_vk_graph_buf(g2,8,1,&gpb3);
      if(!hxb1||!hob1||!hgpb1||!hxb3||!hob3||!hgpb3||!wubu_vk_graph_begin(g1)||!wubu_vk_graph_begin(g2)){printf("FAIL pass1 new\n");return 1;}
      uint64_t ao1=0,ao3=0,y0=0,y1h=0,y2h=0; float *bib1=NULL,*sib1=NULL;
      if(!wubu_vk_graph_rec_attn2_prewo_dgp_snap_relb(g1,TQ,rq,TY,TK,rk,TY,TV,rv,TY,TO,ro,TY,NROWS_O,nw,qcl,1e-5f,NIN,NH,HD,NKV,GP1,CAP,CONVK,kcw,vcw,Kh,Vh,bias,sink,kcb_snap,vcb_snap,hxb1,hgpb1,&ao1,&bib1,&sib1,1,TWREL,rwrel,TY,TSINK,rsink,TY,relP,relscale,DREL2,EXT,1)){printf("FAIL rec pass1\n");return 1;}
      if(!wubu_vk_graph_rec_attn2_prewo_dgp_snap_msg(g2,TQ,rq,TY,TK,rk,TY,TV,rv,TY,TO,ro,TY,NROWS_O,nw,qcl,1e-5f,NIN,NH,HD,NKV,GP1,CAP,CONVK,kcw,vcw,Kh,Vh,bias,sink,kcb_snap,vcb_snap,hxb3,hgpb3,0,NULL,NULL,NULL,RANK,&ao3,&y0,NULL,NULL,1,&y1h,&y2h,1,TWREL,rwrel,TY,TSINK,rsink,TY,relP,relscale,DREL2,EXT,1)){printf("FAIL rec pass1ref\n");return 1;}
      if(!wubu_vk_graph_end(g1)||!wubu_vk_graph_end(g2)){printf("FAIL end pass1\n");return 1;}
      float *aom1=wubu_vk_graph_buf_map(g1,ao1); float *aom3=wubu_vk_graph_buf_map(g2,ao3);
      float *y0m=wubu_vk_graph_buf_map(g2,y0); float *y1m=wubu_vk_graph_buf_map(g2,y1h); float *y2m=wubu_vk_graph_buf_map(g2,y2h);
      if(!aom1||!aom3||!y0m||!y1m||!y2m||!bib1){printf("FAIL pass1 maps\n");return 1;}
      wubu_vk_graph_set_io(g1,xb1,sizeof(float)*NIN,aom1,sizeof(float)*QDIM);
      wubu_vk_graph_set_io(g2,xb3,sizeof(float)*NIN,aom3,sizeof(float)*QDIM);
      float *rnx=malloc(sizeof(float)*NIN);
      if(wubu_vk_rmsnorm(x1,nw,NIN,1e-5f,rnx,1)!=1){printf("FAIL pass1 rn\n");return 1;}
      memcpy(y0m,rnx,sizeof(float)*NIN); memcpy(y1m,rnx,sizeof(float)*NIN); memcpy(y2m,rnx,sizeof(float)*NIN);
      *(uint32_t *)gpb1=(uint32_t)GP1; ((uint32_t *)gpb1)[1]=(uint32_t)CAP;
      *(uint32_t *)gpb3=(uint32_t)GP1; ((uint32_t *)gpb3)[1]=(uint32_t)CAP;
      float *q1o=malloc(sizeof(float)*QDIM), *q3o=malloc(sizeof(float)*QDIM);
      if(wubu_vk_graph_replay_io(g1,x1,q1o)!=1||wubu_vk_graph_replay_io(g2,x1,q3o)!=1){printf("FAIL replay pass1\n");return 1;}
      double md1p=0; int nbp=0; for(int k=0;k<QDIM;k++){double d=fabs((double)q1o[k]-q3o[k]); if(d>md1p)md1p=d; if(!isfinite(q1o[k]))nbp++;}
      /* bias leg: device bib_ vs host table from rmsnorm(x) */
      float *rsr=malloc(sizeof(float)*NH*DREL2);
      if(wubu_vk_matvec(TWREL,rwrel,TY,NH*DREL2,NIN,rnx,rsr)!=1){printf("FAIL pass1 bias mv\n");return 1;}
      if(wubu_vk_l2clip(rsr,relscale,NH,DREL2,8.0f,1,rsr)!=1){printf("FAIL pass1 bias clip\n");return 1;}
      float *bref=malloc(sizeof(float)*NH*EXT);
      for(int h=0;h<NH;h++) for(int dd=0;dd<EXT;dd++){ double acc=0; for(int r2=0;r2<DREL2;r2++) acc+=(double)rsr[h*DREL2+r2]*(double)relP[dd*DREL2+r2]; bref[h*EXT+dd]=(float)acc; }
      double mdb=0; for(int k=0;k<NH*EXT;k++){double d=fabs((double)bib1[k]-bref[k]); if(d>mdb)mdb=d;}
      printf("%s pass1-relb gp=%d attn-vs-prenorm maxabs %.3e bias-vs-host %.3e nonfinite=%d\n",(md1p<=2e-3&&mdb<=2e-3&&nbp==0)?"PASS":"FAIL",GP1,md1p,mdb,nbp);
      if(!(md1p<=2e-3&&mdb<=2e-3&&nbp==0)) { printf("RESULT FAIL\n"); return 1; }
    }

    int fails=0;
    { double m1v=0,m2v=0; int nb=0;
      for(int k=0;k<QDIM;k++){double d=fabs((double)p1[k]-r1[k]); if(d>m1v)m1v=d; d=fabs((double)p2[k]-r2[k]); if(d>m2v)m2v=d; if(!isfinite(p1[k])||!isfinite(p2[k])||!isfinite(r1[k])||!isfinite(r2[k]))nb++;}
      const int e1=m1v<=2e-3, e2=m2v<=2e-3;
      printf("%s dgp_snap_msg gp=%d matches immediate chain (maxabs %.3e)\n",e1?"PASS":"FAIL",GP1,m1v);
      printf("%s dgp_snap_msg gp=%d matches immediate chain (maxabs %.3e)\n",e2?"PASS":"FAIL",GP2,m2v);
      printf("nonfinite=%d\n",nb);
      fails += !(e1&&e2&&nb==0);
    }
    { double t0=now_us(); for(int i=0;i<50;i++) if(wubu_vk_graph_replay_io(gp,x1,p1)!=1){printf("FAIL timed\n");return 1;}
      printf("TIMING graph prewo_dgp_snap_msg %.1f us/op\n",(now_us()-t0)/50.0); }
    printf(fails?"RESULT FAIL\n":"RESULT PASS\n");
    return fails!=0;
}
