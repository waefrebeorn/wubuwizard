/* Build: gcc -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -Iinclude -o /tmp/bench tools/f16_bench.c */
/* Does the clz form actually beat the loop form, and where does it sit against F16C? Measured, not asserted. */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include "wubu_f16_bits.h"

static uint32_t loop_form(uint16_t h) {
    const uint32_t s=(uint32_t)(h>>15)<<31, e=(h>>10)&0x1F, m=h&0x3FF;
    if(!e){ if(!m) return s; uint32_t ee=113, mm=m; while(!(mm&0x400)){mm<<=1;--ee;}
            return s|(ee<<23)|((mm&0x3FF)<<13); }
    if(e==31) return s|(0xFFu<<23)|(m<<13);
    return s|((e+112u)<<23)|(m<<13);
}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}
int main(void){
    enum { N = 1<<22 };
    static uint16_t src[N]; static float dst[N];
    for (int i=0;i<N;++i) src[i]=(uint16_t)(i*2654435761u>>16);
    volatile float sink=0;
    for (int pass=0;pass<2;++pass){
        double t0=now(); for(int i=0;i<N;++i) dst[i]=wubu_f16_to_f32(src[i]); double t1=now();
        for(int i=0;i<N;++i) sink+=dst[i];
        double t2=now(); for(int i=0;i<N;++i){uint32_t b=loop_form(src[i]); float f; memcpy(&f,&b,4); dst[i]=f;} double t3=now();
        for(int i=0;i<N;++i) sink+=dst[i];
        if(pass==1){ printf("clz  %.3f ns/value\nloop %.3f ns/value\nratio %.2fx\n",
            (t1-t0)/N*1e9,(t3-t2)/N*1e9,(t3-t2)/(t1-t0)); }
    }
    printf("sink %g\n",(double)sink);
    return 0;
}
