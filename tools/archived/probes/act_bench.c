
#define _POSIX_C_SOURCE 199309L
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>
void in2_expert_act(const float *gate, const float *up, int n, float *out);
static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+1e-9*t.tv_nsec; }
int main(void){
    const int n = 330*8*1152;            /* tokens x TOPK x DFF -- one layer's activation, exactly */
    float *g=malloc(4L*n),*u=malloc(4L*n),*o=malloc(4L*n);
    for(int i=0;i<n;i++){ g[i]=((i*2654435761u)%2000u)/500.0f-2.0f; u[i]=((i*40503u)%2000u)/500.0f-2.0f; }
    in2_expert_act(g,u,n,o);             /* warm */
    double best=1e9;
    for(int r=0;r<5;r++){ double t0=now(); in2_expert_act(g,u,n,o); double d=now()-t0; if(d<best)best=d; }
    printf("act n=%d  best %.2f ms  (%.2f ns/elem, single thread)  out[0]=%.6f\n", n, best*1e3, best*1e9/n, o[0]);
    /* what the transcendentals alone cost, for attribution: 2 tanhf + 1 expf + 1 division per element */
    double t0=now(); float s=0;
    for(int i=0;i<n;i++){ s += tanhf(g[i]*0.25f)+tanhf(u[i]*0.04f)+1.0f/(1.0f+expf(-g[i])); }
    double d=now()-t0;
    printf("pure transcendentals %.2f ms  (%.2f ns/elem)  sink=%.3f\n", d*1e3, d*1e9/n, s);
    return 0;
}
