/* test_matvec_pipe: is the graph's L.pipe_bt (bt_any nn=1) the same matvec as the
 * standalone's L.pipe (wubu_vk_matvec)? Compare both to a naive CPU dequant matvec. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "wubu_vk_lane.h"
#include "wubu_iq2q8.h"

extern int wubu_vk_matvec_bt_any(int64_t tensor_id, const void *rows, int ty, int n_rows, int n_in,
                                const float *X, int nn, float *Y);

static double maxdiff(const float *a, const float *b, int n){ double m=0; for(int i=0;i<n;i++){ double d=fabs((double)a[i]-b[i]); if(d>m)m=d; } return m; }

int main(void){
    const int NR=64, NI=64;              /* 2 blocks of 32 per row */
    const size_t qb=(size_t)NR*(NI/32)*34;
    uint8_t *rows=malloc(qb);
    float *x=malloc(sizeof(float)*NI), *yp=malloc(sizeof(float)*NR),
           *yb=malloc(sizeof(float)*NR), *yc=malloc(sizeof(float)*NR);
    srand(12345);
    for(int i=0;i<NI;i++) x[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;
    for(int r=0;r<NR;r++){
        float row[NI];
        for(int i=0;i<NI;i++) row[i]=(rand()/(float)RAND_MAX-0.5f)*2.0f;
        in2_q8_0_quantise(row, NI/32, (in2_q8_0_blk*)(rows+(size_t)r*(NI/32)*34));
    }
    const int64_t T=777001;
    if(wubu_vk_matvec(T, rows, 8, NR, NI, x, yp)!=1){ printf("matvec(L.pipe) FAILED\n"); return 1; }
    if(wubu_vk_matvec_bt_any(T, rows, 8, NR, NI, x, 1, yb)!=1){ printf("bt_any nn=1 FAILED\n"); return 1; }
    /* naive CPU dequant matvec: ground truth */
    for(int i=0;i<NR;i++){
        double s=0;
        const in2_q8_0_blk *b=(const in2_q8_0_blk*)(rows+(size_t)i*(NI/32)*34);
        for(int g=0;g<NI/32;g++){
            float d=in2_f16_to_f32(b[g].d);
            for(int k=0;k<32;k++) s += (double)(d*b[g].qs[k]) * (double)x[g*32+k];
        }
        yc[i]=(float)s;
    }
    double dp=maxdiff(yp,yc,NR), db=maxdiff(yb,yc,NR), dt=maxdiff(yp,yb,NR);
    printf("L.pipe  vs CPU maxabs=%.4g\n", dp);
    printf("L.pipe_bt(nn=1) vs CPU maxabs=%.4g\n", db);
    printf("L.pipe  vs L.pipe_bt maxabs=%.4g\n", dt);
    printf("y_cpu[0..3]=%.5g %.5g %.5g %.5g\n", yc[0],yc[1],yc[2],yc[3]);
    printf("y_pipe[0..3]=%.5g %.5g %.5g %.5g\n", yp[0],yp[1],yp[2],yp[3]);
    printf("y_bt  [0..3]=%.5g %.5g %.5g %.5g\n", yb[0],yb[1],yb[2],yb[3]);
    free(rows);free(x);free(yp);free(yb);free(yc);
    return 0;
}