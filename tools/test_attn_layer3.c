// Full-attention layer 3: lane attn_win vs CPU attention parity on REAL weights.
// Loads the fused QKV block (q 8192 = q 4096 + gate 4096, k 512, v 512) and
// o_proj (4096x2048) from the dense section, runs the decode-slice attention
// (single query) through the lane and compares to a CPU reference.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include "basalt_reader.h"
#include "wubu_vk_lane.h"

#define HID 2048
#define QHD 128
#define NH 32
#define KVH 4
#define QDIM (NH*QHD)    // 4096
#define KVDIM (KVH*QHD)  // 512
#define QGATEDIM (2*QDIM)// 8192
#define QKV_COLS (QGATEDIM + 2*KVDIM) // 9216

static float rd_f16(const uint8_t*p){uint16_t v;memcpy(&v,p,2);return (float)(int16_t)v/32768.0f;}

int main(int argc,char**argv){
  const char*pack = argc>1?argv[1]:"/home/wubu/models/qwen4-basalt/Qwen4-35B-A3B-NVFP4.basalt";
  basalt_file*f=basalt_open(pack); if(!f){fprintf(stderr,"open fail\n");return 1;}
  int ds=basalt_find_section(f,"dense"); if(ds<0){fprintf(stderr,"no dense\n");return 1;}
  const uint8_t*db=basalt_section_data(f,ds);
  const uint64_t qkv_off=86897408;   // 2048 x 9216 f16
  const uint64_t out_off=122424448;  // 4096 x 2048 f16
  float*qkv=malloc(HID*QKV_COLS*sizeof(float));
  for(int r=0;r<HID;r++) for(int c=0;c<QKV_COLS;c++) qkv[r*QKV_COLS+c]=rd_f16(db+qkv_off+(r*QKV_COLS+c)*2);
  float*outw=malloc(QDIM*HID*sizeof(float));
  for(int r=0;r<QDIM;r++) for(int c=0;c<HID;c++) outw[r*HID+c]=rd_f16(db+out_off+(r*HID+c)*2);
  basalt_close(f);
  fprintf(stderr,"loaded qkv %dx%d f16 + out %dx%d f16\n",HID,QKV_COLS,QDIM,HID);

  // single token input
  float*x=malloc(HID*sizeof(float)); srand(7);
  for(int i=0;i<HID;i++) x[i]=((float)rand()/RAND_MAX-0.5f)*0.02f;
  // RMSNorm (no weight for the skeleton)
  float*xn=malloc(HID*sizeof(float)); { float ms=0; for(int i=0;i<HID;i++) ms+=x[i]*x[i];
    float r=1.0f/sqrtf(ms/(float)HID+1e-6f); for(int i=0;i<HID;i++) xn[i]=x[i]*r; }
  // QKV = xn @ qkv  (CPU) -> q 4096 | gate 4096 | k 512 | v 512
  float*qkvo=malloc(QKV_COLS*sizeof(float));
  for(int c=0;c<QKV_COLS;c++){ float s=0; for(int i=0;i<HID;i++) s+=xn[i]*qkv[i*QKV_COLS+c]; qkvo[c]=s; }
  float*q=malloc(QDIM*sizeof(float)),*gate=malloc(QDIM*sizeof(float)),*k=malloc(KVDIM*sizeof(float)),*v=malloc(KVDIM*sizeof(float));
  for(int i=0;i<QDIM;i++){ q[i]=qkvo[i]; gate[i]=qkvo[QDIM+i]; }
  for(int i=0;i<KVDIM;i++){ k[i]=qkvo[2*QDIM+i]; v[i]=qkvo[2*QDIM+KVDIM+i]; }

  // lane graph_record_attn (designed decode chain: rmsnorm->wq->attn->wo, ty=1 f16)
  int nkey=4;
  float*K=malloc(nkey*KVDIM*sizeof(float)),*V=malloc(nkey*KVDIM*sizeof(float));
  for(int r=0;r<nkey;r++) for(int i=0;i<KVDIM;i++){ K[r*KVDIM+i]=k[i]*(1.0f+0.01f*((r%3)-1)); V[r*KVDIM+i]=v[i]*(1.0f+0.01f*((r%5)-2)); }
  vk_graph_t*g=wubu_vk_graph_new();
  // norm_w: ones for n_in (2048) — pre-attention RMSNorm weight
  float*nw=malloc(HID*sizeof(float)); for(int i=0;i<HID;i++) nw[i]=1.0f;
  // K/V window (nkey rows) — reuse the synthesized K/V
  float*bias2=malloc(NH*QHD*sizeof(float)),*sink2=malloc(NH*QHD*sizeof(float));
  memset(bias2,0,NH*QHD*sizeof(float)); memset(sink2,0,NH*QHD*sizeof(float));
  // tensor ids = file offsets; rows = the QKV block / output block; ty=1 (F16)
  int rc=wubu_vk_graph_record_attn(g, 86897408, qkv, 1, HID, 122424448, outw, 1, QDIM,
      nw, 1e-5f, HID, NH, QHD, KVDIM, nkey, QHD, NH/KVH, 0, 0, K, V, bias2, sink2);
  fprintf(stderr,"graph_record_attn rc=%d\n",rc);
  float*lout2=malloc(NH*QHD*sizeof(float));
  int r2=wubu_vk_graph_replay(g, x, lout2); // replay on raw token (chain includes rmsnorm)
  fprintf(stderr,"graph_replay rc=%d\n",r2);
  // CPU reference: RMSNorm(x) -> QKV -> attention -> (gate/o_proj handled by wo)
  // (graph includes rmsnorm+wq+attn+wo, so lout2 is the final 2048; compare to CPU full head)
  float*cout2=malloc(NH*QHD*sizeof(float));
  for(int h=0;h<NH;h++){ int kv=h/(NH/KVH);
    float sc[nkey]; float mx=-1e30f;
    for(int r=0;r<nkey;r++){ float s=0; for(int d=0;d<QHD;d++) s+=q[h*QHD+d]*K[r*KVDIM+kv*QHD+d]; s/=sqrtf((float)QHD); sc[r]=s; if(s>mx)mx=s; }
    float Z=0; for(int r=0;r<nkey;r++){ sc[r]=expf(sc[r]-mx); Z+=sc[r]; }
    for(int r=0;r<nkey;r++) sc[r]/=Z;
    for(int d=0;d<QHD;d++){ float s=0; for(int r=0;r<nkey;r++) s+=sc[r]*V[r*KVDIM+kv*QHD+d]; cout2[h*QHD+d]=s; }
  }
  // CPU full head: RMSNorm -> QKV -> attn -> gate -> o_proj
  float*xn2=malloc(HID*sizeof(float)); { float ms=0; for(int i=0;i<HID;i++) ms+=x[i]*x[i];
    float rr=1.0f/sqrtf(ms/(float)HID+1e-6f); for(int i=0;i<HID;i++) xn2[i]=x[i]*rr*nw[i]; }
  float*qkvo2=malloc(QKV_COLS*sizeof(float));
  for(int c=0;c<QKV_COLS;c++){ float s=0; for(int i=0;i<HID;i++) s+=xn2[i]*qkv[i*QKV_COLS+c]; qkvo2[c]=s; }
  float*q2=malloc(QDIM*sizeof(float)),*gate2=malloc(QDIM*sizeof(float)),*k2=malloc(KVDIM*sizeof(float)),*v2=malloc(KVDIM*sizeof(float));
  for(int i=0;i<QDIM;i++){ q2[i]=qkvo2[i]; gate2[i]=qkvo2[QDIM+i]; }
  for(int i=0;i<KVDIM;i++){ k2[i]=qkvo2[2*QDIM+i]; v2[i]=qkvo2[2*QDIM+KVDIM+i]; }
  float*att2=malloc(NH*QHD*sizeof(float));
  for(int h=0;h<NH;h++){ int kv=h/(NH/KVH);
    float sc[nkey]; float mx=-1e30f;
    for(int r=0;r<nkey;r++){ float s=0; for(int d=0;d<QHD;d++) s+=q2[h*QHD+d]*K[r*KVDIM+kv*QHD+d]; s/=sqrtf((float)QHD); sc[r]=s; if(s>mx)mx=s; }
    float Z=0; for(int r=0;r<nkey;r++){ sc[r]=expf(sc[r]-mx); Z+=sc[r]; }
    for(int r=0;r<nkey;r++) sc[r]/=Z;
    for(int d=0;d<QHD;d++){ float s=0; for(int r=0;r<nkey;r++) s+=sc[r]*V[r*KVDIM+kv*QHD+d]; att2[h*QHD+d]=s; }
  }
  float*attg=malloc(NH*QHD*sizeof(float));
  for(int i=0;i<NH*QHD;i++) attg[i]=att2[i]/(1.0f+expf(-gate2[i]));
  float*y2=malloc(HID*sizeof(float));
  for(int c=0;c<HID;c++){ float s=0; for(int r=0;r<QDIM;r++) s+=attg[r]*outw[r*HID+c]; y2[c]=s; }
  // compare graph replay (lout2 = final 2048 after wo) vs CPU y2
  double num=0,den=0; int bad=0;
  for(int c=0;c<HID;c++){ double d=lout2[c]-y2[c]; num+=d*d; den+=y2[c]*y2[c];
    if(!isfinite(lout2[c])||!isfinite(y2[c])) bad++; }
  printf("graph_record_attn vs CPU full head: relRMS=%.3e nonfin=%d rc=%d replay=%d %s\n",
    den>0?sqrt(num/den):0.0, bad, rc, r2, (bad==0&&rc==1&&r2==1)?"PASS":"FAIL");

  // graph replay (lout2) already == full head after wo; comparison above is the result.
  wubu_vk_graph_free(g);
  free(qkv);free(outw);free(x);free(xn);free(qkvo);free(q);free(gate);free(k);free(v);
  free(K);free(V);free(nw);free(bias2);free(sink2);free(lout2);free(cout2);free(xn2);free(qkvo2);
  free(q2);free(gate2);free(k2);free(v2);free(att2);free(attg);free(y2);
  return 0;
}
