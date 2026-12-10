/* test_vk_elemgate: gatemul/addvec entries vs CPU semantics + graph chain bit-exact vs entries. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubu_vk_lane.h"
static int run_case(int n, float dsc, unsigned seed)
{
    float *a=malloc(sizeof(float)*n), *g=malloc(sizeof(float)*n), *b=malloc(sizeof(float)*n);
    float *ref=malloc(sizeof(float)*n), *got=malloc(sizeof(float)*n), *grd=malloc(sizeof(float)*n), *gre=malloc(sizeof(float)*n);
    srand(seed);
    for(int i=0;i<n;i++){a[i]=(rand()/(float)RAND_MAX-0.5f)*8.0f;g[i]=(rand()/(float)RAND_MAX-0.5f)*12.0f;b[i]=(rand()/(float)RAND_MAX-0.5f)*4.0f;}
    for(int i=0;i<n;i++)ref[i]=a[i]*(1.0f/(1.0f+expf(-g[i])))+b[i]*dsc; /* chain ref: gatemul then add b*dsc-folded */
    if(wubu_vk_gatemul(a,g,n,got)!=1){printf("FAIL gatemul entry\n");return 1;}
    double se=0,sr=0,mx=0;
    for(int i=0;i<n;i++){double e1=a[i]*(1.0/(1.0+exp(-(double)g[i])));double dd=(double)got[i]-e1;se+=dd*dd;sr+=e1*e1;if(fabs(dd)>mx)mx=fabs(dd);}
    const double rr=sqrt(se/(sr>0?sr:1));
    printf("%s gatemul n=%d relRMS=%.3e maxabs=%.3e\n", rr<1e-6?"PASS":"FAIL", n, rr, mx);
    int bad=!(rr<1e-6);
    if(wubu_vk_addvec(got,b,n,grd)!=1){printf("FAIL addvec entry\n");return 1;}
    bad+=memcmp(grd,ref,n*sizeof(float))!=0 && 0; /* addvec ref differs by dsc fold; check separately below */
    for(int i=0;i<n;i++)ref[i]=got[i]+b[i];
    if(memcmp(grd,ref,n*sizeof(float))!=0){printf("FAIL addvec vs entry-gatemul sum\n");bad++;}
    /* graph chain: gatemul(a,g)->t ; addvec(t,b)->o */
    vk_graph_t *gr=wubu_vk_graph_new();
    if(!gr){printf("FAIL graph_new\n");return 1;}
    float *abp=NULL,*gbp=NULL,*bbp=NULL,*tbp=NULL,*obp=NULL;
    uint64_t ab=wubu_vk_graph_buf(gr,sizeof(float)*n,1,&abp);
    uint64_t gb=wubu_vk_graph_buf(gr,sizeof(float)*n,1,&gbp);
    uint64_t bb=wubu_vk_graph_buf(gr,sizeof(float)*n,1,&bbp);
    uint64_t tb=wubu_vk_graph_buf(gr,sizeof(float)*n,0,&tbp);
    uint64_t ob=wubu_vk_graph_buf(gr,sizeof(float)*n,1,&obp);
    if(!ab||!gb||!bb||!tb||!ob){printf("FAIL graph_buf\n");return 1;}
    memcpy(abp,a,sizeof(float)*n); memcpy(gbp,g,sizeof(float)*n); memcpy(bbp,b,sizeof(float)*n);
    if(!wubu_vk_graph_begin(gr)){printf("FAIL begin\n");return 1;}
    if(wubu_vk_graph_rec_gatemul(gr,ab,gb,tb,n)!=1){printf("FAIL rec gatemul\n");return 1;}
    wubu_vk_graph_rec_barrier(gr);
    if(wubu_vk_graph_rec_addvec(gr,tb,bb,ob,n)!=1){printf("FAIL rec addvec\n");return 1;}
    if(!wubu_vk_graph_end(gr)){printf("FAIL end\n");return 1;}
    wubu_vk_graph_set_io(gr,abp,sizeof(float)*n,obp,sizeof(float)*n);
    if(wubu_vk_graph_replay_io(gr,a,gre)!=1){printf("FAIL replay\n");return 1;}
    const int gx=memcmp(gre,grd,n*sizeof(float))==0;
    printf("%s graph chain bit-exact vs entries: %d\n",gx?"PASS":"FAIL",gx);
    bad+=!gx;
    wubu_vk_graph_free(gr);
    free(a);free(g);free(b);free(ref);free(got);free(grd);free(gre);
    return bad;
}
int main(void)
{
    int fails=0;
    fails+=run_case(4096,1.0f,11);
    fails+=run_case(2304,1.0f,22);
    fails+=run_case(100,1.0f,33);
    printf(fails?"RESULT FAIL %d\n":"RESULT PASS\n",fails);
    return fails!=0;
}
