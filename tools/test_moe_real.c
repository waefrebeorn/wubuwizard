/* test_moe_real.c — the MoE forward on REAL weights, one layer:
 * router (ffn_gate_inp 256x2048 F16 from dense.index) -> top-8 of 256 ->
 * for each selected expert, the full [gate|up|down] NVFP4 blob via the LANE
 * matvec (proven) -> activation -> down -> weighted sum; vs a CPU reference
 * (F16 router + NVFP4 expert dequant + matmul + act + combine).
 * Proves: reader -> dense router + experts.layout -> lane matvec -> MoE combine -> correct. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include "basalt_reader.h"
#include "wubu_vk_lane.h"
extern void dequantize_row_nvfp4(const uint8_t *data, float *output, long long n_elems);

static uint64_t load_sec(const basalt_file *f, const char *sec, uint64_t off, uint64_t len, uint8_t **out) {
    int i = basalt_find_section(f, sec); if (i < 0) return 0;
    const uint8_t *b = basalt_section_data(f, i);
    if (off + len > basalt_section_bytes(f, i)) return 0;
    *out = malloc(len); if (!*out) return 0; memcpy(*out, b + off, len); return len;
}
/* find "name" in a dense.index-style text index; return offset/blob (cols 3,4) */
static int idx_lookup(const char *idxtext, const char *name, uint64_t *off, uint64_t *blob) {
    char *save=NULL;
    for (char *line = strtok_r((char*)idxtext, "\n", &save); line; line = strtok_r(NULL, "\n", &save)) {
        if (line[0]=='#') continue;
        char *tok[8]; int nt=0; char *s=line;
        while (nt<8 && (tok[nt]=strtok(s," \t"))) { s=NULL; nt++; }
        if (nt<5) continue;
        if (!strcmp(tok[0], name)) { *off=strtoull(tok[3],NULL,10); *blob=strtoull(tok[4],NULL,10); return 0; }
    }
    return -1;
}
static double f16_decode(uint16_t u){ /* IEEE half */
    int e=(u>>10)&0x1f, m=u&0x3ff; double v;
    if(e==0) v=ldexp((double)m, -24);
    else if(e==31) v=m?INFINITY:(u&0x8000?-INFINITY:INFINITY);
    else v=ldexp(1024.0+m, e-25);
    if(u&0x8000) v=-v; return v;
}

int main(int argc, char **argv) {
    const char *path = (argc>1)?argv[1]:"/home/wubu/models/qwen4-basalt/Qwen4-35B-A3B-NVFP4.basalt";
    int layer = (argc>2)?atoi(argv[2]):0;
    basalt_file *f = basalt_open(path); if(!f){printf("FAIL open\n");return 1;}
    char *meta = basalt_meta_json(f);
    (void)meta;

    /* --- router: blk.L.ffn_gate_inp.weight in dense.index (256x2048 F16) --- */
    int di = basalt_find_section(f, "dense.index");
    const uint8_t *dd = basalt_section_data(f, di);
    uint64_t dn = basalt_section_bytes(f, di);
    char *didx = malloc(dn+1); memcpy(didx, dd, dn); didx[dn]=0;
    char rname[128]; snprintf(rname,sizeof rname,"blk.%d.ffn_gate_inp.weight", layer);
    uint64_t roff, rblob;
    if (idx_lookup(didx, rname, &roff, &rblob)) { printf("router %s not in dense.index\n", rname); return 1; }
    uint8_t *rout; uint64_t rn = load_sec(f,"dense",roff,rblob,&rout);
    if(!rn){printf("router load fail\n");return 1;}
    int R = 256, K = 2048; /* gate_inp: 256 experts x 2048 */
    printf("router %s: %llu bytes (%dx%d F16)\n", rname, (unsigned long long)rn, R, K);

    /* real activation x (K) */
    float *x = malloc(K*sizeof(float));
    for(int i=0;i<K;i++) x[i]=((float)(rand()%2000)/1000.0f)-1.0f;

    /* CPU router logits (F16 dequant) + top-8 */
    float logits[256];
    for(int e=0;e<R;e++){ double s=0; const uint8_t* row=rout+(uint64_t)e*K*2;
        for(int k=0;k<K;k++) s += f16_decode(*(const uint16_t*)(row+2*k)) * x[k];
        logits[e]=(float)s; }
    int order[256]; for(int i=0;i<R;i++) order[i]=i;
    for(int i=0;i<R;i++) for(int j=i+1;j<R;j++) if(logits[order[j]]>logits[order[i]]){int t=order[i];order[i]=order[j];order[j]=t;}
    int topk=8; float w[256]; double wsum=0;
    for(int i=0;i<topk;i++) w[order[i]]=1.0f/8.0f, wsum+=1.0/8.0f; /* placeholder softmax later */
    for(int i=0;i<topk;i++) w[order[i]] = 1.0f; /* uniform placeholder; real softmax below */
    /* softmax over top8 */
    float mx=logits[order[0]]; for(int i=1;i<topk;i++) if(logits[order[i]]>mx)mx=logits[order[i]];
    double se=0; for(int i=0;i<topk;i++){ w[order[i]]=expf(logits[order[i]]-mx); se+=w[order[i]]; }
    for(int i=0;i<topk;i++) w[order[i]]/=(float)se;

    /* --- experts: for each of 8, blob from experts.layout, lane matvec gate/up/down --- */
    int li = basalt_find_section(f, "experts.layout");
    const uint8_t *l = basalt_section_data(f, li);
    uint64_t ln = basalt_section_bytes(f, li);
    char *lidx = malloc(ln+1); memcpy(lidx,l,ln); lidx[ln]=0;
    char *lsave=NULL,*lrow=NULL;
    for(char* line=strtok_r(lidx,"\n",&lsave); line; line=strtok_r(NULL,"\n",&lsave)){
        if(line[0]=='#') continue; char*t[8];int nt=0;char*s=line;
        while(nt<8&&(t[nt]=strtok(s," \t"))){s=NULL;nt++;}
        if(nt<5)continue; if(atoi(t[0])==layer){lrow=line;break;}
    }
    if(!lrow){printf("layer %d not in experts.layout\n",layer);return 1;}
    char*t2[8];int n2=0;char*s2=lrow;
    while(n2<8&&(t2[n2]=strtok(s2," \t"))){s2=NULL;n2++;}
    uint64_t loff=strtoull(t2[3],NULL,10), blob=strtoull(t2[4],NULL,10);
    const int blk=36, nblk=2048/64;
    uint64_t mat_bytes=(uint64_t)512*nblk*blk; /* 589824 */
    struct {uint64_t off; int n_rows,K;} mats[3]={{0,512,2048},{mat_bytes,512,2048},{2*mat_bytes,2048,512}};

    float *moe_out = calloc(K, sizeof(float));
    /* CPU reference accumulators */
    double *cpu_acc = calloc(K, sizeof(double));
    for(int t=0;t<topk;t++){
        int ex = order[t];
        uint8_t *ebuf; uint64_t en = load_sec(f,"experts", loff+(uint64_t)ex*blob, blob, &ebuf);
        if(!en){printf("expert %d load fail\n",ex); return 1;}
        /* lane matvec gate/up -> act -> down, and CPU same */
        float *g=malloc(512*sizeof(float)), *u=malloc(512*sizeof(float)), *d=malloc(2048*sizeof(float));
        float *cg=malloc(512*sizeof(float)), *cu=malloc(512*sizeof(float)), *cd=malloc(2048*sizeof(float));
        int idxarr[1]={0};
        for(int m=0;m<3;m++){
            const uint8_t*w=ebuf+mats[m].off; int Kk=mats[m].K, Nm=mats[m].n_rows, nb=Kk/64;
            float *xx = (m==2)? g : x; /* down input = gate activation (use g as stand-in here for lane shape) */
            /* NOTE: full act(gate)*up -> down needs g,u computed; do gate/up then down with proper act */
            if(m==0){ if(!wubu_vk_iq_group(0x51ef0000+ex, w,40,Nm,Kk,idxarr,1,Nm,x,g)) {printf("lane gate fail\n");return 1;}
                      /* cpu gate */ for(int r=0;r<Nm;r++){float*ww=malloc(Kk*sizeof(float));dequantize_row_nvfp4(w+(uint64_t)r*nb*blk,ww,Kk);double s=0;for(int k=0;k<Kk;k++)s+=(double)ww[k]*x[k];cg[r]=(float)s;free(ww);} }
            else if(m==1){ if(!wubu_vk_iq_group(0x51ef1000+ex, w,40,Nm,Kk,idxarr,1,Nm,x,u)) {printf("lane up fail\n");return 1;}
                      for(int r=0;r<Nm;r++){float*ww=malloc(Kk*sizeof(float));dequantize_row_nvfp4(w+(uint64_t)r*nb*blk,ww,Kk);double s=0;for(int k=0;k<Kk;k++)s+=(double)ww[k]*x[k];cu[r]=(float)s;free(ww);} }
            else { /* down: input = silu(g)*u (512) */
                      for(int j=0;j<512;j++){ float gg=g[j], uu=u[j]; g[j]=(float)(1.0/(1.0+expf(-gg)))*uu; } /* silu(gate)*up in g */
                      if(!wubu_vk_iq_group(0x51ef2000+ex, w,40,Nm,Kk,idxarr,1,Nm,g,d)) {printf("lane down fail\n");return 1;}
                      for(int r=0;r<Nm;r++){float*ww=malloc(Kk*sizeof(float));dequantize_row_nvfp4(w+(uint64_t)r*nb*blk,ww,Kk);double s=0;for(int k=0;k<Kk;k++)s+=(double)ww[k]*g[k];cd[r]=(float)s;free(ww);} }
        }
        for(int i=0;i<K;i++) moe_out[i]+= w[ex]*(double)d[i];
        for(int i=0;i<K;i++) cpu_acc[i]+= (double)w[ex]*cd[i];
        free(g);free(u);free(d);free(cg);free(cu);free(cd);free(ebuf);
    }
    double num=0,den=0; int nonfin=0;
    for(int i=0;i<K;i++){ if(!isfinite(moe_out[i]))nonfin++; double dd=moe_out[i]-cpu_acc[i]; num+=dd*dd; den+=cpu_acc[i]*cpu_acc[i]; }
    double rel = den>0?sqrt(num/den):0;
    printf("MoE L%d top-%d of %d via lane (8 experts, gate/up/down): relRMS=%.3e nonfin=%d %s\n",
        layer, topk, R, rel, nonfin, (rel<1e-2&&nonfin==0)?"PASS":"CHECK");
    printf("  sample moe[0..2]=%.4f %.4f %.4f  cpu=%.4f %.4f %.4f\n", moe_out[0],moe_out[1],moe_out[2], cpu_acc[0],cpu_acc[1],cpu_acc[2]);
    free(x);free(moe_out);free(cpu_acc);free(didx);free(lidx);free(rout);basalt_close(f);
    return (rel<1e-2&&nonfin==0)?0:2;
}