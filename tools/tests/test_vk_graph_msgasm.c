/* test_vk_graph_msgasm: device in2_messages assembly (rmsnorm+scores+softmax mix)
 * vs CPU replication (double accumulators, as in2_layer.c). Two n_src cases. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "wubu_vk_lane.h"
static double now_us(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e6+t.tv_nsec*1e-3; }
static const int D=2304; static const float EPS=1e-6f;
static void cpu_ref(const float *srcs,int n_src,const float *q,float *out)
{
    float *nr=malloc(sizeof(float)*(size_t)n_src*D);
    float al[64]; const float inv=1.0f/sqrtf((float)D);
    for(int s=0;s<n_src;s++){
        double ss=0; for(int j=0;j<D;j++){double v=srcs[(size_t)s*D+j]; ss+=v*v;}
        float rs=(float)(1.0/sqrt(ss/D+EPS));
        for(int j=0;j<D;j++) nr[(size_t)s*D+j]=srcs[(size_t)s*D+j]*rs;
    }
    for(int r=0;r<4;r++){
        float mx=-1e30f;
        for(int s=0;s<n_src;s++){ double acc=0; for(int j=0;j<D;j++)acc+=(double)q[(size_t)r*D+j]*nr[(size_t)s*D+j];
            al[s]=(float)acc*inv; if(al[s]>mx)mx=al[s]; }
        double sum=0; for(int s=0;s<n_src;s++){al[s]=expf(al[s]-mx); sum+=al[s];}
        for(int s=0;s<n_src;s++) al[s]=(float)(al[s]/sum);
        for(int j=0;j<D;j++){ double acc=0; for(int s=0;s<n_src;s++)acc+=(double)al[s]*nr[(size_t)s*D+j];
            out[(size_t)r*D+j]=(float)acc; }
    }
    free(nr);
}
static int run_case(int n_src, const float *srcs, const float *q)
{
    float *ref=malloc(sizeof(float)*4*D), *got=malloc(sizeof(float)*4*D);
    cpu_ref(srcs,n_src,q,ref);
    vk_graph_t *gp=wubu_vk_graph_new();
    float *psrc=NULL,*pq=NULL,*pout=NULL;
    uint64_t hsrc=wubu_vk_graph_buf(gp,sizeof(float)*(size_t)n_src*D,1,&psrc);
    uint64_t hq=wubu_vk_graph_buf(gp,sizeof(float)*4*D,1,&pq);
    uint64_t hnr=wubu_vk_graph_buf(gp,sizeof(float)*(size_t)n_src*D,0,NULL);
    uint64_t hsc=wubu_vk_graph_buf(gp,sizeof(float)*4*n_src,0,NULL);
    uint64_t hout=wubu_vk_graph_buf(gp,sizeof(float)*4*D,1,&pout);
    if(!gp||!hsrc||!hq||!hnr||!hsc||!hout){printf("FAIL buf nsrc=%d\n",n_src);return 0;}
    memcpy(pq,q,sizeof(float)*4*D);
    if(!wubu_vk_graph_begin(gp)){printf("FAIL begin\n");return 0;}
    if(wubu_vk_graph_rec_rmsnorm(gp,hsrc,0,0,0,hnr,0,D,n_src,EPS,0)!=1){printf("FAIL rec rms\n");return 0;}
    wubu_vk_graph_rec_barrier(gp);
    if(wubu_vk_graph_rec_msgscore(gp,hnr,hq,hsc,n_src,D)!=1){printf("FAIL rec score\n");return 0;}
    wubu_vk_graph_rec_barrier(gp);
    if(wubu_vk_graph_rec_msgmix(gp,hnr,hsc,hout,n_src,D)!=1){printf("FAIL rec mix\n");return 0;}
    if(!wubu_vk_graph_end(gp)){printf("FAIL end\n");return 0;}
    wubu_vk_graph_set_io(gp,psrc,sizeof(float)*(size_t)n_src*D,pout,sizeof(float)*4*D);
    if(wubu_vk_graph_replay_io(gp,srcs,got)!=1){printf("FAIL replay\n");return 0;}
    double m=0,rmx=0; int nb=0;
    for(int i=0;i<4*D;i++){double d=fabs((double)got[i]-ref[i]); if(d>m)m=d; if(fabs((double)ref[i])>rmx)rmx=fabs((double)ref[i]);
        if(!isfinite(got[i])||!isfinite(ref[i]))nb++;}
    const double tol=1e-4+1e-4*rmx;
    printf("%s msgasm n_src=%d (maxabs %.3e tol %.3e refmax %.3f nonfinite %d)\n", (m<=tol&&!nb)?"PASS":"FAIL", n_src,m,tol,rmx,nb);
    { double t0=now_us(); for(int i=0;i<100;i++) if(wubu_vk_graph_replay_io(gp,srcs,got)!=1){printf("FAIL timed\n");exit(1);}
      printf("TIMING msgasm n_src=%d %.1f us/op\n",n_src,(now_us()-t0)/100.0); }
    wubu_vk_graph_free(gp); free(ref); free(got);
    return m<=tol&&!nb;
}
int main(void)
{
    srand(99);
    float *srcs5=malloc(sizeof(float)*5*D), *srcs13=malloc(sizeof(float)*13*D), *q=malloc(sizeof(float)*4*D);
    if(!srcs5||!srcs13||!q){printf("FAIL alloc\n");return 1;}
    for(int i=0;i<5*D;i++)srcs5[i]=(rand()/(float)RAND_MAX-0.5f)*0.6f;
    for(int i=0;i<13*D;i++)srcs13[i]=(rand()/(float)RAND_MAX-0.5f)*0.6f;
    for(int i=0;i<4*D;i++)q[i]=(rand()/(float)RAND_MAX-0.5f)*0.2f;
    int ok=run_case(5,srcs5,q)&run_case(13,srcs13,q);
    printf("RESULT %s\n", ok?"PASS":"FAIL");
    return ok?0:1;
}
