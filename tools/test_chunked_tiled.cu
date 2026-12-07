/* test_chunked_tiled.cu — multi-tile chunked-attention parity harness.
 *
 * Exercises the TILED branches that normal prompts never reach:
 *   FP16 path with T_cache > ATTEN_TILE (16384)
 *   Q4_0 path with T_cache > ATTEN (4096)
 * against a naive CPU reference computed in this harness.
 * Dims mirror the Qwen4 target (n_q=16, n_kv=2, hd=256) via
 * wubu_dims_set; gate buffer is zeros => sigmoid(0)=0.5 factor,
 * applied identically in reference. Output projection = identity
 * (q_dim x q_dim identity in the first q_dim columns... actually
 * wubu_cuda_matmul computes [C,q_dim]x[q_dim,D_MODEL]; we pass
 * D_MODEL=q_dim edge via a square identity weight buffer so the
 * output equals gated attention output directly.
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "cuda_kernels.h"
#include "wubu_dims.h"

static int g_fail = 0;
#define CHECK(cond, ...) do{ if(!(cond)){ printf("FAIL: "); printf(__VA_ARGS__); printf("\n"); g_fail++; } else { printf("ok: "); printf(__VA_ARGS__); printf("\n"); } }while(0)

static void cpu_ref_attn(const float *Q, const float *K, const float *V,
                         int C, int T, int n_q, int n_kv, int hd,
                         float *out) {
    const int gs = n_q / n_kv;
    const float scale = 1.0f / sqrtf((float)hd);
    const int q_base = T - C;
    for (int c = 0; c < C; c++) {
        for (int h = 0; h < n_q; h++) {
            const int hk = h / gs;
            float mx = -1e30f;
            /* scores on the fly, causal */
            float *sc = (float*)malloc(sizeof(float)*T);
            for (int t = 0; t < T; t++) {
                if (t > q_base + c) { sc[t] = -INFINITY; continue; }
                double s = 0;
                for (int d = 0; d < hd; d++)
                    s += (double)Q[((size_t)c*n_q+h)*hd+d] * K[((size_t)t*n_kv+hk)*hd+d];
                sc[t] = (float)(s*scale);
                if (sc[t] > mx) mx = sc[t];
            }
            double sum = 0;
            for (int t = 0; t < T; t++) { sc[t] = expf(sc[t]-mx); sum += sc[t]; }
            float *o = out + ((size_t)c*n_q+h)*hd;
            memset(o, 0, hd*sizeof(float));
            for (int t = 0; t < T; t++) {
                float w = (float)(sc[t]/sum) * 0.5f; /* gate sigmoid(0)=0.5 */
                if (w == 0.0f) continue;
                for (int d = 0; d < hd; d++) o[d] += w * V[((size_t)t*n_kv+hk)*hd+d];
            }
            free(sc);
        }
    }
}

static float maxrel(const float *a, const float *b, int n, double *cosv) {
    double d1=0,d2=0,dot=0,mr=0;
    for (int i=0;i<n;i++){
        double x=a[i],y=b[i]; dot+=x*y; d1+=x*x; d2+=y*y;
        double den = fabs(x) > 1e-6 ? fabs(x) : 1.0;
        double r = fabs(x-y)/den; if (r>mr) mr=r;
    }
    *cosv = dot/sqrt(d1*d2+1e-30);
    return (float)mr;
}

int main(void) {
    /* dims: Qwen4-like */
    wubu_dims_t dm; memset(&dm,0,sizeof(dm));
    dm.d_model=4096; dm.gqa_q_heads=16; dm.gqa_kv_heads=2; dm.gqa_head_dim=256;
    dm.rope_head_dim=64; dm.value_dim=8192; dm.key_dim=1024; dm.conv_dim=8192;
    dm.conv_kernel=4; dm.dt_rank=32; dm.ssm_k_heads=32; dm.ssm_v_heads=32; dm.ssm_d_state=128;
    /* NOTE: dims struct fields beyond those used by chunked attn are set
       defensively; the kernels read GQA_Q_HEADS etc. via WUBU_DIMS. */
    wubu_dims_set(&dm);
    const int n_q=16, n_kv=2, hd=256, q_dim=n_q*hd, kv_dim=n_kv*hd;

    cudaSetDevice(0);
    cublasHandle_t handle; cublasCreate(&handle);
    cudaStream_t st; cudaStreamCreate(&st);
    cublasSetStream(handle, st);

    srand(42);
    auto rnd=[&](float s){ return (float)((rand()/(double)RAND_MAX)*2-1)*s; };

    /* ---------- FP16 TILED: T=20000 (>16384), C=64 ---------- */
    {
        const int C=64, T=17000;
        float *hQ=(float*)malloc((size_t)C*q_dim*4);
        float *hK=(float*)malloc((size_t)T*kv_dim*4);
        float *hV=(float*)malloc((size_t)T*kv_dim*4);
        for (int i=0;i<C*q_dim;i++) hQ[i]=rnd(0.5f);
        for (int i=0;i<T*kv_dim;i++){ hK[i]=rnd(0.5f); hV[i]=rnd(0.5f); }
        /* FP16 cache round-trip reference inputs (what GPU actually reads) */
        __half *hK16=(__half*)malloc((size_t)T*kv_dim*2);
        __half *hV16=(__half*)malloc((size_t)T*kv_dim*2);
        float *Kf=(float*)malloc((size_t)T*kv_dim*4);
        float *Vf=(float*)malloc((size_t)T*kv_dim*4);
        for (int i=0;i<T*kv_dim;i++){ hK16[i]=__float2half(hK[i]); Kf[i]=__half2float(hK16[i]);
                                      hV16[i]=__float2half(hV[i]); Vf[i]=__half2float(hV16[i]); }
        float *dQ,*dK,*dV,*dGate,*dOut,*dW;
        cudaMalloc(&dQ,(size_t)C*q_dim*4); cudaMalloc(&dK,(size_t)T*kv_dim*2);
        cudaMalloc(&dV,(size_t)T*kv_dim*2); cudaMalloc(&dGate,(size_t)C*q_dim*4);
        cudaMalloc(&dOut,(size_t)C*q_dim*4); cudaMalloc(&dW,(size_t)q_dim*q_dim*4);
        cudaMemcpy(dQ,hQ,(size_t)C*q_dim*4,cudaMemcpyHostToDevice);
        cudaMemcpy(dK,hK16,(size_t)T*kv_dim*2,cudaMemcpyHostToDevice);
        cudaMemcpy(dV,hV16,(size_t)T*kv_dim*2,cudaMemcpyHostToDevice);
        cudaMemset(dGate,0,(size_t)C*q_dim*4);
        float *hW=(float*)calloc((size_t)q_dim*q_dim,4);
        for (int i=0;i<q_dim;i++) hW[(size_t)i*q_dim+i]=1.0f;
        cudaMemcpy(dW,hW,(size_t)q_dim*q_dim*4,cudaMemcpyHostToDevice);
        size_t scr = wubu_cuda_chunked_attn_query_scratch(C, T);
        float *dScr; cudaError_t _ae = cudaMalloc(&dScr, scr);
        if (_ae != cudaSuccess) { printf("FAIL: dScr alloc %zu: %s\n", scr, cudaGetErrorString(_ae)); g_fail++; }
        __half *dHp; _ae = cudaMalloc(&dHp, (size_t)8*1024*1024*2);
        if (_ae != cudaSuccess) { printf("FAIL: dHp alloc: %s\n", cudaGetErrorString(_ae)); g_fail++; }
        printf("scratch bytes=%zu dScr=%p dHp=%p\n", scr, (void*)dScr, (void*)dHp);
        wubu_cuda_chunked_attn_fp16(handle, st, C, T, dQ, dK, dV, dGate, dW, dOut, dScr, dHp, 0);
        cudaStreamSynchronize(st);
        printf("FP16 err=%s\n", cudaGetErrorString(cudaGetLastError()));
        float *hOut=(float*)malloc((size_t)C*q_dim*4);
        cudaMemcpy(hOut,dOut,(size_t)C*q_dim*4,cudaMemcpyDeviceToHost);
        float *ref=(float*)malloc((size_t)C*q_dim*4);
        cpu_ref_attn(hQ,Kf,Vf,C,T,n_q,n_kv,hd,ref);
        double cosv; float mr=maxrel(ref,hOut,C*q_dim,&cosv);
        printf("FP16 TILED T=%d C=%d cos=%.5f maxrel=%.4f\n", T, C, cosv, mr);
        for (int tk : {0, 1, 32, 63}) {
            double dd1=0,dd2=0,dt=0;
            for (int i=0;i<q_dim;i++){ double x=ref[(size_t)tk*q_dim+i], y=hOut[(size_t)tk*q_dim+i]; dt+=x*y; dd1+=x*x; dd2+=y*y; }
            printf("  tok%d cos=%.4f ref[:3]=%.4f %.4f %.4f got[:3]=%.4f %.4f %.4f\n", tk, dt/sqrt(dd1*dd2+1e-30),
                   ref[(size_t)tk*q_dim], ref[(size_t)tk*q_dim+1], ref[(size_t)tk*q_dim+2],
                   hOut[(size_t)tk*q_dim], hOut[(size_t)tk*q_dim+1], hOut[(size_t)tk*q_dim+2]);
            if (tk==0) for (int h=0;h<16;h++){
                double a1=0,a2=0,at=0;
                for (int i=0;i<hd;i++){ double x=ref[(size_t)tk*q_dim+h*hd+i], y=hOut[(size_t)tk*q_dim+h*hd+i]; at+=x*y; a1+=x*x; a2+=y*y; }
                printf("    h%d %.3f", h, at/sqrt(a1*a2+1e-30));
            }
            printf("\n");
        }
        /* 0.996: FP16 KV storage + TF32 GemmEx vs F64 CPU reference. */
        CHECK(cosv>0.995, "fp16 tiled cos>0.995");
        free(hQ);free(hK);free(hV);free(hK16);free(hV16);free(Kf);free(Vf);free(hOut);free(ref);free(hW);
        cudaFree(dQ);cudaFree(dK);cudaFree(dV);cudaFree(dGate);cudaFree(dOut);cudaFree(dW);cudaFree(dScr);cudaFree(dHp);
    }

    /* ---------- Q4_0 multi-tile: T=6000 (>4096), C=64 ---------- */
    {
        const int C=64, T=6000;
        float *hQ=(float*)malloc((size_t)C*q_dim*4);
        float *hK=(float*)malloc((size_t)T*kv_dim*4);
        float *hV=(float*)malloc((size_t)T*kv_dim*4);
        for (int i=0;i<C*q_dim;i++) hQ[i]=rnd(0.5f);
        for (int i=0;i<T*kv_dim;i++){ hK[i]=rnd(0.5f); hV[i]=rnd(0.5f); }
        /* host quantize (round-to-nearest, mirrors quant_q4_0_host) + dequant ref */
        auto quant=[&](const float *in, uint8_t *blocks, float *deq){
            int64_t nb=((int64_t)T*kv_dim+31)/32;
            for (int64_t b=0;b<nb;b++){
                const float *xb=in+b*32;
                float amax=0; for(int i=0;i<32;i++){float a=fabsf(xb[i]); if(a>amax)amax=a;}
                uint16_t *ds=(uint16_t*)(blocks+b*18); uint8_t *qs=blocks+b*18+2;
                memset(qs,0,16);
                if (amax==0){ *ds=0; for(int i=0;i<32;i++)deq[b*32+i]=0; continue; }
                float d=amax/7.0f, id=1.0f/d;
                __half hd=__float2half(d); memcpy(ds,&hd,2);
                float dd=__half2float(hd);
                for(int i=0;i<32;i++){
                    int q=(int)lrintf(xb[i]*id)+8; if(q<0)q=0; if(q>15)q=15;
                    qs[i/2]|=(uint8_t)(q<<(4*(i%2)));
                    deq[b*32+i]=__half2float(__float2half((float)(q-8)*dd));
                }
            }
        };
        int64_t nb=((int64_t)T*kv_dim+31)/32;
        uint8_t *qK=(uint8_t*)malloc(nb*18), *qV=(uint8_t*)malloc(nb*18);
        float *Kdq=(float*)malloc((size_t)T*kv_dim*4), *Vdq=(float*)malloc((size_t)T*kv_dim*4);
        quant(hK,qK,Kdq); quant(hV,qV,Vdq);
        float *dQ,*dK,*dV,*dGate,*dOut,*dW;
        cudaMalloc(&dQ,(size_t)C*q_dim*4); cudaMalloc(&dK,(size_t)nb*18);
        cudaMalloc(&dV,(size_t)nb*18); cudaMalloc(&dGate,(size_t)C*q_dim*4);
        cudaMalloc(&dOut,(size_t)C*q_dim*4); cudaMalloc(&dW,(size_t)q_dim*q_dim*4);
        cudaMemcpy(dQ,hQ,(size_t)C*q_dim*4,cudaMemcpyHostToDevice);
        cudaMemcpy(dK,qK,(size_t)nb*18,cudaMemcpyHostToDevice);
        cudaMemcpy(dV,qV,(size_t)nb*18,cudaMemcpyHostToDevice);
        cudaMemset(dGate,0,(size_t)C*q_dim*4);
        float *hW=(float*)calloc((size_t)q_dim*q_dim,4);
        for (int i=0;i<q_dim;i++) hW[(size_t)i*q_dim+i]=1.0f;
        cudaMemcpy(dW,hW,(size_t)q_dim*q_dim*4,cudaMemcpyHostToDevice);
        size_t scr = wubu_cuda_chunked_attn_query_scratch(C, T);
        float *dScr; cudaMalloc(&dScr, scr);
        __half *dHp; cudaMalloc(&dHp, (size_t)8*1024*1024*2);
        wubu_cuda_chunked_attn_q4_0(handle, st, C, T, dQ, dK, dV, dGate, dW, dOut, dScr, dHp, 0);
        cudaStreamSynchronize(st);
        float *hOut=(float*)malloc((size_t)C*q_dim*4);
        cudaMemcpy(hOut,dOut,(size_t)C*q_dim*4,cudaMemcpyDeviceToHost);
        float *ref=(float*)malloc((size_t)C*q_dim*4);
        cpu_ref_attn(hQ,Kdq,Vdq,C,T,n_q,n_kv,hd,ref);
        double cosv; float mr=maxrel(ref,hOut,C*q_dim,&cosv);
        printf("Q4_0 TILED T=%d C=%d cos=%.5f maxrel=%.4f\n", T, C, cosv, mr);
        CHECK(cosv>0.999, "q4_0 tiled cos>0.999");
        free(hQ);free(hK);free(hV);free(qK);free(qV);free(Kdq);free(Vdq);free(hOut);free(ref);free(hW);
        cudaFree(dQ);cudaFree(dK);cudaFree(dV);cudaFree(dGate);cudaFree(dOut);cudaFree(dW);cudaFree(dScr);cudaFree(dHp);
    }
    printf("Results: %d failed\n", g_fail);
    return g_fail?1:0;
}
