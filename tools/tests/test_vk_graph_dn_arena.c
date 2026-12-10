/* test_vk_graph_dn_arena.c -- recorded multi-expert arena dn (ONE dispatch, slot SSBO)
 * vs CPU double-dot oracle over raw Q2_0 slabs, engine dims (8 experts, n_in 1152, rows 2304).
 * Strata segment shape: resident slabs, zero host fills in the visit. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include "wubu_vk_lane.h"
#include "wubu_f16_bits.h"

static double now_us(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec*1e6+ts.tv_nsec*1e-3; }

int main(void){
    if(!wubu_vk_ready()){printf("SKIP vk not ready\n");return 77;}
    setenv("WUBU_VK_DN_ARENA_MB","64",1);
    const int ROWS=2304, NIN=1152, NBLK=18, GOT=8;
    if(!wubu_vk_q20_arena_init(ROWS,NIN)){printf("FAIL arena init\n");return 1;}
    const size_t slab_bytes=(size_t)ROWS*NBLK*18;
    unsigned char *raws[GOT]; float *ref=malloc(sizeof(float)*GOT*ROWS);
    float *acts=malloc(sizeof(float)*GOT*NIN);
    srand(777);
    for(int k=0;k<GOT;k++){
        raws[k]=malloc(slab_bytes);
        for(size_t i=0;i<slab_bytes;i++) raws[k][i]=(unsigned char)(rand()&0xFF);
        for(int r=0;r<ROWS;r++) for(int b=0;b<NBLK;b++){ unsigned char *p=raws[k]+((size_t)r*NBLK+b)*18; p[0]=0x00; p[1]=0x38; }
        for(int i=0;i<NIN;i++) acts[(size_t)k*NIN+i]=(rand()/(float)RAND_MAX-0.5f)*0.2f;
        int64_t key=(int64_t)(0x5000+k);
        int sl=wubu_vk_q20_arena_fill(key,raws[k]);
        if(sl<0){printf("FAIL fill k=%d\n",k);return 1;}
    }
    /* CPU oracle */
    for(int k=0;k<GOT;k++) for(int r=0;r<ROWS;r++){
        double acc=0;
        const unsigned char *row=raws[k]+(size_t)r*NBLK*18;
        for(int b=0;b<NBLK;b++){
            const unsigned char *blk=row+(size_t)b*18;
            uint16_t hb; memcpy(&hb,blk,2); float d=wubu_f16_to_f32(hb);
            for(int j=0;j<64;j++){ int byte=2+(j>>2); int q=(blk[byte]>>(2*(j&3)))&3; acc += (double)((q-1)*d) * acts[(size_t)k*NIN + b*64 + j]; }
        }
        ref[(size_t)k*ROWS+r]=(float)acc;
    }
    vk_graph_t *g=wubu_vk_graph_new(); if(!g){printf("FAIL graph new\n");return 1;}
    float *amap=NULL,*smap=NULL,*omap=NULL;
    uint64_t hab=wubu_vk_graph_buf(g,(size_t)GOT*NIN*4,1,(float**)&amap);
    uint64_t hsb=wubu_vk_graph_buf(g,(size_t)GOT*4,1,(float**)&smap);
    uint64_t hob=wubu_vk_graph_buf(g,(size_t)GOT*ROWS*4,1,(float**)&omap);
    if(!hab||!hsb||!hob||!wubu_vk_graph_begin(g)){printf("FAIL alloc/begin\n");return 1;}
    if(!wubu_vk_graph_rec_dn_arena(g,hab,hsb,hob,ROWS,NIN,NBLK,GOT)){printf("FAIL rec_dn_arena\n");return 1;}
    if(!wubu_vk_graph_end(g)){printf("FAIL end\n");return 1;}
    wubu_vk_graph_set_io(g,amap,(size_t)GOT*NIN*4,omap,(size_t)GOT*ROWS*4);
    uint32_t *slots=(uint32_t*)smap;
    for(int k=0;k<GOT;k++){ int sl=wubu_vk_q20_arena_slot((int64_t)(0x5000+k)); slots[k]=(uint32_t)sl; if(sl<0){printf("FAIL slot lookup\n");return 1;} }
    float *gotbuf=malloc(sizeof(float)*GOT*ROWS);
    double t0=now_us();
    if(!wubu_vk_graph_replay_io(g,acts,gotbuf)){printf("FAIL replay\n");return 1;}
    double us=now_us()-t0;
    double maxabs=0; int bad=0;
    for(size_t i=0;i<(size_t)GOT*ROWS;i++){ double d=fabs((double)gotbuf[i]-ref[i]); if(d>maxabs)maxabs=d; if(d>1e-2+1e-3*fabs(ref[i])) bad++; }
    int ok=(bad==0);
    printf("%s dn_arena recorded maxabs=%.3e bad=%d  %.1f us/op\n", ok?"PASS":"FAIL", maxabs, bad, us);
    return ok?0:1;
}
