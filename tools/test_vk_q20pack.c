/* test_vk_q20pack.c -- GPU pack (q20_pack.spv) vs host arena layout, engine dims.
 * Raw Q2_0 slab (2304 rows x 18 blocks x 18 B) -> packed (quants 16 B/block +
 * f16 scale pairs). Byte-exact vs host loop; times both paths. Strata shape:
 * pack on device so arena fills stop paying host pack cost. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include "wubu_vk_lane.h"

static double now_us(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec*1e6+ts.tv_nsec/1e-3; }

int main(void){
    if(!wubu_vk_ready()){printf("SKIP vk not ready\n");return 77;}
    const int ROWS=2304, NBLK=18;
    const size_t raw_bytes=(size_t)ROWS*NBLK*18;
    const size_t qbytes=(size_t)ROWS*NBLK*16, sbytes=(size_t)ROWS*(NBLK/2)*4;
    unsigned char *raw=malloc(raw_bytes);
    srand(4242);
    for(size_t i=0;i<raw_bytes;i++) raw[i]=(unsigned char)(rand()&0xFF);
    /* sane f16 scales: exponent ~2^-3 */
    for(int r=0;r<ROWS;r++) for(int b=0;b<NBLK;b++){ unsigned char *p=raw+((size_t)r*NBLK+b)*18; p[0]=0x00; p[1]=0x38; }
    /* host expected layout */
    unsigned char *exp=malloc(qbytes+sbytes); memset(exp,0,qbytes+sbytes);
    for(int r=0;r<ROWS;r++){
        const unsigned char *srow=raw+(size_t)r*NBLK*18;
        unsigned char *drow=exp+(size_t)r*NBLK*16;
        for(int b=0;b<NBLK;b++) memcpy(drow+(size_t)b*16, srow+(size_t)b*18+2, 16);
        uint32_t *sw=(uint32_t*)(exp+qbytes)+(size_t)r*(NBLK/2);
        for(int wb=0;wb<NBLK/2;wb++){ uint16_t h0,h1; memcpy(&h0,srow+(size_t)(2*wb)*18,2); memcpy(&h1,srow+(size_t)(2*wb+1)*18,2); sw[wb]=(uint32_t)h0|((uint32_t)h1<<16); }
    }
    double t0=now_us();
    { unsigned char *tmp=malloc(qbytes+sbytes);
      for(int r=0;r<ROWS;r++){ const unsigned char *srow=raw+(size_t)r*NBLK*18; unsigned char *drow=tmp+(size_t)r*NBLK*16;
        for(int b=0;b<NBLK;b++) memcpy(drow+(size_t)b*16, srow+(size_t)b*18+2, 16); }
      free(tmp); }
    double host_us=now_us()-t0;
    /* GPU pack via graph: raw io -> pack kernel -> packed io (two dispatches) */
    vk_graph_t *g=wubu_vk_graph_new(); if(!g){printf("FAIL graph new\n");return 1;}
    float *mraw=NULL,*mout=NULL;
    uint64_t hraw=wubu_vk_graph_buf(g,raw_bytes,1,(float**)&mraw);
    uint64_t hout=wubu_vk_graph_buf(g,qbytes+sbytes,1,(float**)&mout);
    if(!hraw||!hout||!wubu_vk_graph_begin(g)){printf("FAIL alloc/begin\n");return 1;}
    /* pack kernel recorded through lane helper (raw graph buffer -> out graph buffer) */
    extern int wubu_vk_graph_rec_q20pack(vk_graph_t*,uint64_t,uint64_t,int,int);
    if(!wubu_vk_graph_rec_q20pack(g,hraw,hout,ROWS,NBLK)){printf("FAIL rec_q20pack\n");return 1;}
    if(!wubu_vk_graph_end(g)){printf("FAIL end\n");return 1;}
    wubu_vk_graph_set_io(g,mraw,raw_bytes,mout,qbytes+sbytes);
    unsigned char *got=malloc(qbytes+sbytes);
    t0=now_us();
    if(!wubu_vk_graph_replay_io(g,raw,got)){printf("FAIL replay\n");return 1;}
    double gpu_us=now_us()-t0;
    size_t bad=0; for(size_t i=0;i<qbytes+sbytes;i++) if(got[i]!=exp[i]){ if(bad<3) printf("byte %zu got %02x exp %02x\n",i,got[i],exp[i]); bad++; }
    int ok=(bad==0);
    printf("%s q20pack bytes %zu mismatches=%zu\n", ok?"PASS":"FAIL", qbytes+sbytes, bad);
    printf("TIMING host-pack %.1f us/op (memcpy leg only) gpu-pack+replay %.1f us/op\n", host_us, gpu_us);
    return ok?0:1;
}
