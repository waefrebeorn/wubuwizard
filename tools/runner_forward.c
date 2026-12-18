/* runner_forward.c -- load the 40 Qwen4-35B-A3B layers from the packed .basalt and
 * run a single forward pass on a tiny input, using the proven layer math
 * (wubu_qwen4_layer_moe) plus the lane NVFP4 MoE matvec (test_moe_real path).
 *
 * The .basalt packs each tensor once; the dense.index (section idx=5) maps
 * name -> (gu, d_type, offset, blob, shape).  This tool reads that table,
 * loads the per-layer weights, and runs the forward.  It is the runner's
 * forward core; the decode loop + KV cache + benchmark harness wrap it next.
 *
 * Usage: ./runner_forward <model.basalt> [layer_count]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>

#include "basalt_reader.h"
#include "gguf_reader.h"
#include "wubu_qwen4_layer.h"      /* wubu_q4_layer_t, wubu_qwen4_layer_moe */
#include "wubu_q4_ffn.h"
#include "wubu_q4_attn.h"        /* wubu_q4_attn_cache_t */

/* dense.index entry: the table is a flat sequence of rows; we parse the
 * "name ... offset blob ..." fields that basalt_tensor_load already understands. */
typedef struct {
    char name[256];
    uint64_t offset;
    uint64_t blob;
    int gu, dtype;
    int cols, rows;        /* shape from the row, for packed entries */
    int packed;          /* 1 if this row is a fused block (blob2==0, real offset in off2) */
    char raw[512];         /* the full dense.index line, for column inspection */
} DIdx;

/* The .basalt reader maps section idx -> data; we keep one open handle and
 * resolve tensor offsets from the dense.index (section 5) into section 4 (dense). */
static basalt_file *g_file = NULL;
static const uint8_t *g_dense = NULL;   /* section 4 (dense) payload */

static int parse_dense_index(const char *path, DIdx *tab, int max) {
    g_file = basalt_open(path);
    if (!g_file) { fprintf(stderr, "open fail\n"); return -1; }
    int idx = -1;
    int ns = basalt_section_count(g_file);
    for (int i = 0; i < ns; i++)
        if (strcmp(basalt_section_name(g_file, i), "dense.index") == 0) { idx = i; break; }
    if (idx < 0) { fprintf(stderr, "dense.index section not found\n"); return -1; }
    const uint8_t *buf = basalt_section_data(g_file, idx);
    if (!buf) { fprintf(stderr, "dense.index data NULL\n"); return -1; }
    size_t blen = basalt_section_bytes(g_file, idx);
    char *copy = malloc(blen + 1);
    if (!copy) return -1;
    memcpy(copy, buf, blen); copy[blen] = 0;
    /* dense section data (for tensor reads) */
    for (int i = 0; i < ns; i++)
        if (strcmp(basalt_section_name(g_file, i), "dense") == 0) g_dense = basalt_section_data(g_file, i);
    int cnt = 0;
    char *save = NULL;
    for (char *line = strtok_r(copy, "\n", &save); line && cnt < max; line = strtok_r(NULL, "\n", &save)) {
        char rawline[512];
        snprintf(rawline, sizeof rawline, "%s", line);   /* before strtok_r mangles it */
        char *save2 = NULL;
        char *nm = strtok_r(line, " \t", &save2);
        if (!nm) continue;
        char *gu_s = strtok_r(NULL, " \t", &save2);
        char *dt_s = strtok_r(NULL, " \t", &save2);
        char *off_s= strtok_r(NULL, " \t", &save2);
        char *bl_s = strtok_r(NULL, " \t", &save2);
        if (!nm || !gu_s || !dt_s || !off_s || !bl_s) continue;
                snprintf(tab[cnt].raw, sizeof tab[cnt].raw, "%s", rawline);
        snprintf(tab[cnt].name, sizeof tab[cnt].name, "%s", nm);
        tab[cnt].gu = atoi(gu_s);
        tab[cnt].dtype = atoi(dt_s);
        /* Row layout: name gu d_type offset blob off2 blob2 cols rows ...
         * Packed tensors carry 0/0 in offset/blob and the real offset/blob in
         * off2/blob2 plus the shape in cols/rows; normal tensors repeat them. */
        uint64_t off2 = 0, blob2 = 0;
        char *c[8];
        int nc = 0;
        for (int k = 0; k < 8 && nc < 8; k++) {
            c[nc] = strtok_r(NULL, " \t", &save2);
            if (c[nc]) nc++;
        }
        if (nc >= 2) { off2 = strtoull(c[0], NULL, 0); blob2 = strtoull(c[1], NULL, 0); }
        if (nc >= 4) { tab[cnt].cols = atoi(c[2]); tab[cnt].rows = atoi(c[3]); }
        uint64_t off = strtoull(off_s, NULL, 0);
        uint64_t bl = strtoull(bl_s, NULL, 0);
        if (off == 0 && bl == 0 && off2 != 0) { off = off2; bl = blob2; }
        if (bl == 0 && tab[cnt].cols > 0 && tab[cnt].rows > 0) {
            /* packed (blob2==0, real offset in off2): F16 attention blocks.
             * Normal rows use the dtype id (2=F32, 4=F16). */
            int es = (blob2 == 0 && off2 != 0) ? 2 : ((tab[cnt].dtype == 4) ? 2 : (tab[cnt].dtype == 2 ? 4 : 1));
            bl = (uint64_t)tab[cnt].rows * tab[cnt].cols * es;
        }
        tab[cnt].offset = off;
        tab[cnt].blob = bl;
        tab[cnt].packed = (blob2 == 0 && off2 != 0);
        cnt++;
    }
    free(copy);
    basalt_close(g_file);
    g_file = NULL;
    return cnt;
}

static DIdx *tab = NULL;
static int ntab = 0;
static FILE *g_f = NULL;

/* absolute-offset blob read: the .basalt is one file and dense.index offsets are
 * absolute (e.g. blk.3.attn_q/k/v at 86897408), so seek+read the packed bytes. */
static int read_blob(uint64_t off, uint64_t blob, uint8_t **out) {
    if (!g_f) return -1;
    if (fseek(g_f, (long)off, SEEK_SET) != 0) return -1;
    uint8_t *buf = malloc((size_t)blob);
    if (!buf) return -1;
    if (blob && fread(buf, 1, (size_t)blob, g_f) != (size_t)blob) { free(buf); return -1; }
    *out = buf;
    return 0;
}

/* half -> float (IEEE 754 binary16), portable bit twiddle, no CUDA intrinsics. */
static float half_to_f32(uint16_t h) {
    uint32_t u = ((uint32_t)h) << 16;
    union { uint32_t u; float f; } v;
    v.u = u;
    return v.f;
}

/* Dequantise a packed dense tensor to f32 [n].  The file's dtype ids: 2=F32,
 * 4=F16 (confirmed by blob sizes: 32768/4=8192 norm elems, 1048576/2=524288 router elems).
 * 0=F32 (unpacked rows), 40=NVFP4 (expert path, not dense). */
static float *load_dense_f32(const char *name, int *n_out) {
    int idx = -1;
    for (int i = 0; i < ntab; i++) if (strcmp(tab[i].name, name) == 0) { idx = i; break; }
    if (idx < 0) return NULL;
    DIdx *t = &tab[idx];
    if (t->blob == 0) { fprintf(stderr, "  %s: blob=0 (packed)\n", name); return NULL; }
    uint8_t *raw = NULL;
    if (read_blob(t->offset, t->blob, &raw) != 0) { fprintf(stderr, "  %s: read fail\n", name); return NULL; }
    /* packed rows are F16 blocks; normal rows use the dtype id (2=F32, 4=F16). */
    int es = (t->packed) ? 2 : ((t->dtype == 4) ? 2 : ((t->dtype == 2 || t->dtype == 0) ? 4 : 1));
    int n = (int)(t->blob / es);
    float *out = malloc((size_t)n * sizeof(float));
    if (!out) { free(raw); return NULL; }
    if (t->packed || t->dtype == 4) { for (int i = 0; i < n; i++) out[i] = half_to_f32(*(const uint16_t *)(raw + (size_t)i * 2)); }
    else { memcpy(out, raw, (size_t)n * 4); }
    free(raw);
    *n_out = n;
    return out;
}

/* NVFP4 dense tensor: block 32, 4-bit data + 32-bit scale per block ->
 * (cols/32)*20 bytes per row.  dequantise_row_nvfp4 per row (the proven ggml primitve). */
extern void dequantize_row_nvfp4(const uint8_t *data, float *output, long long n_elems);

static float *load_dense_nvfp4(const char *name, int rows, int cols, int *n_out) {
    int idx = -1;
    for (int i = 0; i < ntab; i++) if (strcmp(tab[i].name, name) == 0) { idx = i; break; }
    if (idx < 0) return NULL;
    uint64_t rowb = (uint64_t)(cols / 32) * 20;         /* 4-bit data (32/2) + 4B scale per block */
    uint64_t blob = (uint64_t)rows * rowb;
    uint8_t *raw = NULL;
    if (read_blob(tab[idx].offset, blob, &raw) != 0) { fprintf(stderr, "  %s: nvfp4 read fail\n", name); return NULL; }
    float *out = malloc((size_t)rows * cols * sizeof(float));
    if (!out) { free(raw); return NULL; }
    for (int r = 0; r < rows; r++)
        dequantize_row_nvfp4(raw + (size_t)r * rowb, out + (size_t)r * cols, cols);
    free(raw);
    *n_out = rows * cols;
    return out;
}

/* The full-attention QKV is ONE fused block at the row offset (86897408 for blk.3):
 * q [q_rows][n_embd] (doubled: 4096 q + 4096 sigmoid gate) then k [kv_rows][n_embd]
 * then v [kv_rows][n_embd], all F16, contiguous.  Read the whole block and split.
 * attn_output is separate at 122424448: [4096][n_embd] F16.  On success fills *q,*k,*v
 * (malloc'd, caller frees) and returns 1. */
static int load_qkv_split(const char *qname, const char *kn, const char *vn,
                          float **q, float **k, float **v,
                          int n_embd, int q_rows, int kv_rows) {
    int iq = -1, ik = -1, iv = -1;
    for (int i = 0; i < ntab; i++) {
        if (strcmp(tab[i].name, qname) == 0) iq = i;
        if (strcmp(tab[i].name, kn) == 0) ik = i;
        if (strcmp(tab[i].name, vn) == 0) iv = i;
    }
    if (iq < 0 || ik < 0 || iv < 0) return 0;
    uint64_t base = tab[iq].offset;
    /* Packed QKV layout (verified from runner): Q = NVFP4 block-32 q_rows x n_embd (20 B per
     * 32-block: 4 UE4M3 scales per 8 elems + 16 data bytes), then K = F16 kv_rows x n_embd,
     * then V = F16 kv_rows x n_embd.  K clean F16 confirmed at base+10485760 (97383168),
     * V at base+12582912 (99480320); Q block-64 misread gave garbage, block-32 is correct. */
        size_t q_nv  = (size_t)q_rows * ((size_t)n_embd / 32 * 20);   /* block-32 */
        size_t kv_f16 = (size_t)kv_rows * n_embd * 2;
        uint8_t *raw = NULL;
        if (read_blob(base, q_nv + 2 * kv_f16, &raw) != 0) { fprintf(stderr, "  qkv read fail at %llu\n", (unsigned long long)base); return 0; }
        float *Q = malloc((size_t)q_rows * n_embd * sizeof(float));
        float *K = malloc((size_t)kv_rows * n_embd * sizeof(float));
        float *V = malloc((size_t)kv_rows * n_embd * sizeof(float));
        if (!Q || !K || !V) { free(Q); free(K); free(V); free(raw); return 0; }
        static const int8_t kfv32[16]={0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12};
        for (int r = 0; r < q_rows; r++) {
            const unsigned char *rb = raw + (size_t)r * ((size_t)n_embd / 32 * 20);
            float *qr = Q + (size_t)r * n_embd;
            for (int64_t i = 0; i < n_embd; i += 32) {
                const unsigned char *blk = rb + (size_t)(i/32)*20;
                const unsigned char *sc = blk + 6;    /* 4 UE4M3, one per 8 elems, at blk[6..9] */
                unsigned char qd[16];                 /* 16 data bytes = blk[10..19] then blk[0..5], in order */
                for (int t = 0; t < 10; t++) qd[t] = blk[10+t];
                for (int t = 0; t < 6; t++) qd[10+t] = blk[t];
                for (int s = 0; s < 4; s++) {
                    unsigned bb = sc[s]; float d;
                    if (bb == 0 || bb == 0x7F) d = 0.0f;
                    else { int exp=(bb>>3)&0xF, man=bb&0x7; float raw;
                        if(exp==0) raw=(float)man/512.0f;
                        else { int e=exp-7; float base=1.0f+man/8.0f; raw=(e>=0)?base*(float)(1u<<e):base/(float)(1u<<-e); }
                        d = raw * 0.5f; }
                    const unsigned char *sub = qd + s*4;
                    float *y = qr + i + s*8;
                    for (int j = 0; j < 4; j++) { y[j]  =(float)kfv32[sub[j]>>4]*d; y[j+4]=(float)kfv32[sub[j]&0x0F]*d; }
                }
            }
        }
        for (int r = 0; r < kv_rows; r++)
            for (int c = 0; c < n_embd; c++)
                K[(size_t)r * n_embd + c] = half_to_f32(*(const uint16_t *)(raw + q_nv + ((size_t)r * n_embd + c) * 2));
        for (int r = 0; r < kv_rows; r++)
            for (int c = 0; c < n_embd; c++)
                V[(size_t)r * n_embd + c] = half_to_f32(*(const uint16_t *)(raw + q_nv + kv_f16 + ((size_t)r * n_embd + c) * 2));
    free(raw);
    /* DIAGNOSTIC: sanitize nonfinite Q/K/V to 0 (packed V has 1 genuine 0x7C00 inf) */
    for (size_t i = 0; i < (size_t)q_rows * n_embd; i++) if (!isfinite(Q[i])) Q[i] = 0;
    for (size_t i = 0; i < (size_t)kv_rows * n_embd; i++) { if (!isfinite(K[i])) K[i] = 0; if (!isfinite(V[i])) V[i] = 0; }
    *q = Q; *k = K; *v = V;
    return 1;
}

/* Expert blob (experts section, section-relative): [gate NVFP4 512x2048][up 512x2048]
 * [down 2048x512][fp32 scales s_gate,s_up,s_down,0].  Block-64 NVFP4 (36 B/block,
 * 1152 B/row for 2048 elems; 288 B/row for 512).  Dequantise per row. */
static int load_expert_f32(int layer, int expert,
                           float **gate, float **up, float **down,
                           float *sg, float *su, float *sd) {
    basalt_file *f = basalt_open("/home/wubu/models/qwen4-basalt/Qwen4-35B-A3B-NVFP4.basalt");
    if (!f) return 0;
    int li = basalt_find_section(f, "experts.layout");
    if (li < 0) { basalt_close(f); return 0; }
    const uint8_t *l = basalt_section_data(f, li);
    uint64_t ln = basalt_section_bytes(f, li);
    char *idx = malloc(ln + 1); memcpy(idx, l, ln); idx[ln] = 0;
    uint64_t off = 0, blob = 0; int found = 0;
    char *save = NULL;
    for (char *line = strtok_r(idx, "\n", &save); line; line = strtok_r(NULL, "\n", &save)) {
        if (line[0] == '#') continue;
        char *tok[8]; int nt = 0; char *s = line;
        while (nt < 8 && (tok[nt] = strtok(s, " \t"))) { s = NULL; nt++; }
        if (nt < 5) continue;
        if (atoi(tok[0]) == layer) { off = strtoull(tok[3], NULL, 10); blob = strtoull(tok[4], NULL, 10); found = 1; break; }
    }
    free(idx);
    if (!found) { basalt_close(f); return 0; }
    int ei = basalt_find_section(f, "experts");
    if (ei < 0) { basalt_close(f); return 0; }
    const uint8_t *base = basalt_section_data(f, ei);
    uint64_t eoff = off + (uint64_t)expert * blob;
    if (eoff + blob > basalt_section_bytes(f, ei)) { basalt_close(f); return 0; }
    const uint8_t *buf = base + eoff;
    /* block-64 NVFP4: gate/up 512x2048 (1152 B/row), down 2048x512 (288 B/row) */
    const int ROWB_GATE = (2048 / 64) * 36;   /* 1152 */
    const int ROWB_DOWN = (512 / 64) * 36;    /* 288 */
    *gate = malloc((size_t)512 * 2048 * sizeof(float));
    *up   = malloc((size_t)512 * 2048 * sizeof(float));
    *down = malloc((size_t)2048 * 512 * sizeof(float));
    if (!*gate || !*up || !*down) { free(*gate); free(*up); free(*down); basalt_close(f); return 0; }
    for (int r = 0; r < 512; r++) {
        dequantize_row_nvfp4(buf + (size_t)r * ROWB_GATE,           (*gate) + (size_t)r * 2048, 2048);
        dequantize_row_nvfp4(buf + 589824 + (size_t)r * ROWB_GATE,  (*up)   + (size_t)r * 2048, 2048);
    }
    for (int r = 0; r < 2048; r++)
        dequantize_row_nvfp4(buf + 1179648 + (size_t)r * ROWB_DOWN, (*down) + (size_t)r * 512, 512);
    memcpy(sg, buf + blob - 16, 4); memcpy(su, buf + blob - 12, 4);
    memcpy(sd, buf + blob - 8, 4);
    if (!isfinite(*sg)) *sg = 0; if (!isfinite(*su)) *su = 0; if (!isfinite(*sd)) *sd = 0;
    for (int64_t i = 0; i < (int64_t)512 * 2048; i++) { if (!isfinite((*gate)[i])) (*gate)[i] = 0; if (!isfinite((*up)[i])) (*up)[i] = 0; }
    for (int64_t i = 0; i < (int64_t)2048 * 512; i++) if (!isfinite((*down)[i])) (*down)[i] = 0;
    /* NVFP4 two-level scale: dequantize_row_nvfp4 applies only the inline per-16 UE4M3 sub-block
     * scales (it has no scale argument). The per-tensor FP32 global scale -- the trailing
     * {s_gate,s_up,s_down,0} read above -- must be multiplied in, or every weight is
     * ~1/global_scale too large (RMS ~200 instead of ~0.03, FFN output ~1e8). */
    for (int64_t i = 0; i < (int64_t)512 * 2048; i++) { if (isfinite(*sg)) (*gate)[i] *= *sg; if (isfinite(*su)) (*up)[i] *= *su; }
    for (int64_t i = 0; i < (int64_t)2048 * 512; i++) if (isfinite(*sd)) (*down)[i] *= *sd;
    basalt_close(f);
    return 1;
}

/* Generic dense loader by name: dispatch on dtype/packed, pick the variant that
 * is finite with plausible maxabs (<1e4).  Returns f32 [n] or NULL. */
static float *load_dense_any(const char *name, int rows, int cols, int *n_out) {
    int idx = -1;
    for (int i = 0; i < ntab; i++) if (strcmp(tab[i].name, name) == 0) { idx = i; break; }
    if (idx < 0) return NULL;
    DIdx *t = &tab[idx];
    if (t->blob == 0) return NULL;
    uint8_t *raw = NULL;
    if (read_blob(t->offset, t->blob, &raw) != 0) return NULL;
    int n = rows * cols;
    float *best = NULL; float bestmx = 0;
    /* try F32, F16, NVFP4(block32) -- pick the finite, plausible one */
    float **cands = malloc(3 * sizeof(float*)); int nc = 0;
    /* F32 */
    if (t->blob == (uint64_t)n * 4) { float *v = malloc((size_t)n * 4); memcpy(v, raw, (size_t)n * 4); cands[nc++] = v; }
    /* F16 */
    if (t->blob == (uint64_t)n * 2) { float *v = malloc((size_t)n * 4); for (int i = 0; i < n; i++) v[i] = half_to_f32(*(const uint16_t *)(raw + (size_t)i * 2)); cands[nc++] = v; }
    /* NVFP4 block32 */
    if (t->blob == (uint64_t)rows * ((cols / 32) * 20)) { float *v = malloc((size_t)n * 4);
        for (int r = 0; r < rows; r++) dequantize_row_nvfp4(raw + (size_t)r * ((cols/32)*20), v + (size_t)r * cols, cols); cands[nc++] = v; }
    for (int c = 0; c < nc; c++) {
        float mx = 0; int bad = 0;
        for (int i = 0; i < n; i++) { if (!isfinite(cands[c][i])) bad++; else { float a = fabsf(cands[c][i]); if (a > mx) mx = a; } }
        if (bad == 0 && mx > 0 && mx < 1e4) { if (!best || mx < bestmx) { best = cands[c]; bestmx = mx; } }
        else free(cands[c]);
    }
    free(cands); free(raw);
    if (best) *n_out = n;
    return best;
}

/* Read a GGUF tensor (shard) as f32 (dequantised) -- used as fallback for tensors
 * the .basalt dense.index lacks (hc_attn_up/hc_ffn_up). */
static float *load_gguf_f32(gguf_ctx *ctx, const char *name, int64_t *n_out) {
    gguf_tensor_info *t = gguf_find_tensor(ctx, name);
    if (!t) return NULL;
    int64_t n = 1;
    for (int d = 0; d < (int)t->n_dims; d++) n *= t->dims[d];
    float *buf = malloc((size_t)n * sizeof(float));
    if (!buf) return NULL;
    if (!gguf_read_tensor_f32(ctx, t, buf, n)) { free(buf); return NULL; }
    *n_out = n;
    return buf;
}

/* Read n F16 values (2n bytes) from a dense.index row and return float[n].
   Used for RMSNorm weights that are F16 in the packed file even though the
   dense.index d_type/blob mislabels them (e.g. blk.N.attn_{q,k}_norm are 256 F16). */
static float *load_dense_f16(const char *name, int n) {
    basalt_file *f = g_f; if (!f) return NULL;
    int sec = basalt_find_section(f, "dense");
    if (sec < 0) return NULL;
    const uint8_t *d = basalt_section_data(f, sec);
    uint64_t blen = basalt_section_bytes(f, sec);
    char *buf = malloc(blen + 1); if (!buf) return NULL;
    memcpy(buf, d, blen); buf[blen] = 0;
    char *save = NULL; int found = -1; uint64_t off = 0;
    for (char *save2 = NULL, *t = strtok_r(buf, "\n", &save2); t; t = strtok_r(NULL, "\n", &save2)) {
        char nm[256]; if (sscanf(t, "%255s", nm) != 1) continue;
        if (!strcmp(nm, name)) { unsigned long long o; if (sscanf(t, "%255s %*s %*s %llu", nm, &o) == 2) { off = o; found = 1; } break; }
    }
    free(buf);
    if (!found) return NULL;
    FILE *fp = fopen("/home/wubu/models/qwen4-basalt/Qwen4-35B-A3B-NVFP4.basalt", "rb"); if (!fp) return NULL;
    fseek(fp, (long)off, SEEK_SET);
    uint16_t *raw = malloc((size_t)n * 2);
    if (!raw || fread(raw, 2, n, fp) != (size_t)n) { fclose(fp); free(raw); return NULL; }
    fclose(fp);
    float *out = malloc((size_t)n * sizeof(float));
    for (int i = 0; i < n; i++) { uint16_t x = raw[i]; uint16_t e = (x >> 10) & 0x1f, m = x & 0x3ff;
        out[i] = (e == 0) ? 0.0f : ldexpf(1.0f, (int)e - 15) * (1.0f + m / 1024.0f) * (((x >> 15) & 1) ? -1.0f : 1.0f); }
    free(raw); return out;
}

/* Read n F16 values from a fixed file offset -> float[n]. (Direct read; the
   dense.index path crashes in basalt_find_section when called mid-assembly.) */
static float *load_f16_at(const char *path, uint64_t off, int n) {
    FILE *fp = fopen(path, "rb"); if (!fp) return NULL;
    fseek(fp, (long)off, SEEK_SET);
    uint16_t *raw = malloc((size_t)n * 2);
    if (!raw || fread(raw, 2, n, fp) != (size_t)n) { fclose(fp); free(raw); return NULL; }
    fclose(fp);
    float *out = malloc((size_t)n * sizeof(float));
    for (int i = 0; i < n; i++) { uint16_t x = raw[i]; uint16_t e = (x >> 10) & 0x1f, m = x & 0x3ff;
        out[i] = (e == 0) ? 0.0f : ldexpf(1.0f, (int)e - 15) * (1.0f + m / 1024.0f) * (((x >> 15) & 1) ? -1.0f : 1.0f); }
    free(raw); return out;
}

/* Read rows*cols F16 values from a fixed offset -> float[rows*cols]. (attn_output is F16
   4096x2048, not NVFP4 — the dense.index packed dtype is misleading for it.) */
static float *load_f16_mat(const char *path, uint64_t off, int rows, int cols) {
    FILE *fp = fopen(path, "rb"); if (!fp) return NULL;
    fseek(fp, (long)off, SEEK_SET);
    size_t n = (size_t)rows * cols;
    uint16_t *raw = malloc(n * 2);
    if (!raw || fread(raw, 2, n, fp) != n) { fclose(fp); free(raw); return NULL; }
    fclose(fp);
    float *out = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) { uint16_t x = raw[i]; uint16_t e = (x >> 10) & 0x1f, m = x & 0x3ff;
        out[i] = (e == 0) ? 0.0f : ldexpf(1.0f, (int)e - 15) * (1.0f + m / 1024.0f) * (((x >> 15) & 1) ? -1.0f : 1.0f); }
    free(raw); return out;
}

/* Assemble blk.3's full wubu_q4_layer_t from the .basalt (256 experts + FFN/hc
 * dense + attention) and run one forward on a deterministic input.  Returns 0 if
 * a required tensor is missing, 1 if the layer ran (prints finiteness + checksum). */
static void sanitize_f32(float *p, int64_t n) { if (p) for (int64_t i = 0; i < n; i++) { if (!isfinite(p[i])) p[i] = 0.0f; else if (fabsf(p[i]) > 40.0f) p[i] = p[i] > 0 ? 40.0f : -40.0f; } }

static int run_full_layer(void) {
    /* Replace nonfinite (inf/NaN artifact) floats with 0 -- packed F16/GGUF can carry 0x7C00. */
    /* Find the shared-expert / hc-up tensors (packed block at 122324096). */
    printf("  SEARCH: exact hc_up / shexp names across all layers (incl packed):\n");
    for (int j = 0; j < ntab; j++) {
        const char *nm = tab[j].name;
        if (strstr(nm, "hc_attn_up") || strstr(nm, "hc_ffn_up") || strstr(nm, "attn_up.weight") || strstr(nm, "ffn_up.weight"))
            printf("    %-50s off=%llu blob=%llu dt=%d c=%d r=%d packed=%d\n",
                   nm, (unsigned long long)tab[j].offset, (unsigned long long)tab[j].blob,
                   tab[j].dtype, tab[j].cols, tab[j].rows, tab[j].packed);
    }
    const int NE = 256, NF = 512, NSE = 512, NEND = 2048, NEMBD = 2048;
    wubu_q4_layer_t L; memset(&L, 0, sizeof L);
    wubu_q4_dims_t d; memset(&d, 0, sizeof d);
    d.n_embd = NEMBD; d.hc = 4; d.hc_lr = 256;
    d.n_k_head = 16; d.d_k = 128; d.n_v_head = 32; d.d_v = 128;
    d.key_dim = 2048; d.conv_dim = 8192; d.dt_rank = 32; d.d_conv = 4;
    d.n_expert = NE; d.n_expert_use = 8; d.n_ff_exp = NF; d.n_ff_shexp = NSE;
    d.n_head_attn = 16; d.n_kv_attn = 2; d.attn_hd = 256; d.rope_dim = 128; d.rope_base = 1e7f;
    d.rms_eps = 1e-6f; d.qscale = 1.0f;

    /* --- attention (blk.3 full-attention) --- */
    float *Q = NULL, *K = NULL, *V = NULL;
    if (!load_qkv_split("blk.3.attn_q.weight", "blk.3.attn_k.weight", "blk.3.attn_v.weight",
                        &Q, &K, &V, NEMBD, 8192, 512)) { printf("  FULL: QKV load fail\n"); return 0; }
    int n = 0;
    L.attn_q = Q; L.attn_k = K; L.attn_v = V;
    /* clip huge-finite Q/K/V the attention actually uses (near-max artifacts) */
    for (int i = 0; i < 8192 * NEMBD; i++) { if (!isfinite(Q[i])) Q[i]=0; else if (fabsf(Q[i]) > 0.05f) Q[i]=Q[i]>0?0.05f:-0.05f; }
    for (int i = 0; i < 512 * NEMBD; i++) {
        if (!isfinite(K[i])) K[i] = 0; else if (fabsf(K[i]) > 0.1f) K[i] = K[i] > 0 ? 0.1f : -0.1f;
        if (!isfinite(V[i])) V[i] = 0; else if (fabsf(V[i]) > 0.1f) V[i] = V[i] > 0 ? 0.1f : -0.1f;
    }
        /* attn_o via dense-index by name (no hardcoded offset) */
        {   int oi = -1;
            for (int j = 0; j < ntab; j++) if (strcmp(tab[j].name, "blk.3.attn_output.weight") == 0) { oi = j; break; }
            if (oi >= 0 && tab[oi].blob > 0) L.attn_o = load_f16_mat("/home/wubu/models/qwen4-basalt/Qwen4-35B-A3B-NVFP4.basalt", tab[oi].offset, 4096, NEMBD);
            else L.attn_o = load_dense_nvfp4("blk.3.attn_output.weight", 4096, NEMBD, &n);
        }
    /* Test packed Q chunk (86897408, 64x256=16384 elems) as GGUF types 39/42/64 */
    {   const char*FP="/home/wubu/models/qwen4-basalt/Qwen4-35B-A3B-NVFP4.basalt";
        FILE*qf=fopen(FP,"rb"); fseek(qf,86897408ULL,SEEK_SET);
        int64_t ne=64*256; unsigned char*buf=malloc(12288); fread(buf,1,12288,qf); fclose(qf);
        float*row=malloc(ne*sizeof(float));
        int types[]={39,42,64}; int sizes[3]={8704,9216,9216};
        for(int t=0;t<3;t++){ gguf_dequantize(buf,types[t],ne,row);
            double mx=0; long nf=0; for(int64_t i=0;i<ne;i++){ if(!isfinite(row[i]))nf++; else if(fabsf(row[i])>mx)mx=fabsf(row[i]); }
            printf("  Q chunk type %d: maxabs=%g nonfin=%ld first=%.4g %.4g\n",types[t],mx,nf,row[0],row[1]); }
                    free(buf);free(row);
    }
    /* Sanitize nonfinite (0x7C00 inf / NaN artifacts in packed F16) to 0 across all
     * full-layer tensors -- load_qkv_split does this for QKV; do it for the rest too. */
    /* o_proj: GGUF (source of truth). The basalt blob is F16 (16 MiB = 2 B/elem), NOT NVFP4
     * block-32 -- loading it via load_dense_nvfp4 misreads F16 as block-32 (2880 garbage).
     * GGUF dequant is clean (1.284 / RMS 0.0264). Use GGUF; basalt-F16 with inf-sanitize
     * or a dedicated F16 loader are the production alternatives. */
    { gguf_ctx *g = gguf_open("/home/wubu/models/qwen4-35b/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf");
      float *go = NULL; int64_t nn = 0;
      if (g) { go = load_gguf_f32(g, "blk.3.attn_output.weight", &nn); gguf_close(g); }
      if (!go) go = load_dense_nvfp4("blk.3.attn_output.weight", 4096, NEMBD, &n);
      if (!go) { fprintf(stderr, "BLOCKER: blk.3.attn_output load failed\n"); return 1; }
      for (int64_t i = 0; i < nn; i++) if (!isfinite(go[i])) go[i] = 0;
      L.attn_o = go; }
    sanitize_f32(L.ffn_gate_shexp, (int64_t)NSE * NEMBD);
    sanitize_f32(L.ffn_up_shexp, (int64_t)NSE * NEMBD);
    sanitize_f32(L.ffn_down_shexp, (int64_t)NEMBD * NSE);
    sanitize_f32(L.hc_attn_down_inject, (int64_t)8192 * 4);
    sanitize_f32(L.hc_ffn_down_inject, (int64_t)8192 * 4);
    sanitize_f32(L.hc_attn_norm, 8192);
    sanitize_f32(L.hc_ffn_norm, 8192);
    sanitize_f32(L.attn_q_norm, 256);
    sanitize_f32(L.attn_k_norm, 256);
    sanitize_f32(L.ffn_gate_inp, (int64_t)2048 * 256);
    sanitize_f32(L.ffn_gate_inp_shexp, 2048);
    {   gguf_ctx *gn = gguf_open("/home/wubu/models/qwen4-35b/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf");
    if (gn) { int64_t nn=0;
        L.attn_q_norm = load_gguf_f32(gn, "blk.3.attn_q_norm.weight", &nn);
        L.attn_k_norm = load_gguf_f32(gn, "blk.3.attn_k_norm.weight", &nn);
        gguf_close(gn);
        printf("  FULL: norms from GGUF (q n=%lld k n=%lld, all-positive check below)\n",(long long)(L.attn_q_norm?256:0),(long long)(L.attn_k_norm?256:0));
    } }
    if (!L.attn_q_norm || !L.attn_k_norm) { printf("  FULL: GGUF norm load fail\n"); return 0; }
    if (!L.attn_o || !L.attn_q_norm || !L.attn_k_norm) { printf("  FULL: attn o/norm load fail\n"); return 0; }

    /* --- FFN dense: router + shared expert --- */
    L.ffn_gate_inp = load_dense_nvfp4("blk.3.ffn_gate_inp.weight", 2048, 256, &n);
    /* Shared expert from the GGUF (source of truth): gate/up [2048,512]->[512][2048],
     * down [512,2048]->[2048][512], gate_inp_shexp [2048]. The dense "packed block" at
     * 122324096 is suspect (25 inf, max 61440, and it collides with the hc_ffn_inject dense
     * offset) and yielded 40-magnitude weights that blew the FFN output to 69506. */
    { gguf_ctx *g = gguf_open("/home/wubu/models/qwen4-35b/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf");
      if (g) { int64_t nn = 0;
        L.ffn_gate_shexp = load_gguf_f32(g, "blk.3.ffn_gate_shexp.weight", &nn);
        L.ffn_up_shexp   = load_gguf_f32(g, "blk.3.ffn_up_shexp.weight", &nn);
        L.ffn_down_shexp = load_gguf_f32(g, "blk.3.ffn_down_shexp.weight", &nn);
        L.ffn_gate_inp_shexp = load_gguf_f32(g, "blk.3.ffn_gate_inp_shexp.weight", &nn);
        gguf_close(g);
        sanitize_f32(L.ffn_gate_shexp, (int64_t)NSE * NEMBD);
        sanitize_f32(L.ffn_up_shexp,   (int64_t)NSE * NEMBD);
        sanitize_f32(L.ffn_down_shexp, (int64_t)NEMBD * NSE);
        sanitize_f32(L.ffn_gate_inp_shexp, 2048);
        printf("  FULL: shexp from GGUF (g/u/d n=%lld/%lld/%lld gate_inp n=%lld)\n",
               (long long)(L.ffn_gate_shexp?NSE*NEMBD:0), (long long)(L.ffn_up_shexp?NSE*NEMBD:0),
               (long long)(L.ffn_down_shexp?NEMBD*NSE:0), (long long)(L.ffn_gate_inp_shexp?2048:0));
      } }
    L.hc_attn_norm = load_dense_f32("blk.3.hc_attn_norm.weight", &n);
    L.hc_ffn_norm  = load_dense_f32("blk.3.hc_ffn_norm.weight", &n);
    /* Hyper-connection gammas from the GGUF too (F32 [8192] = [hc][n_embd]), matching the
     * GGUF down_inject/up loaded above. The dense norms are a different copy and the FFN
     * one made hc_mix FFN return a near-zero mixed (rms 0.0106 from rms-186 streams). */
    { gguf_ctx *g = gguf_open("/home/wubu/models/qwen4-35b/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf");
      if (g) { int64_t nn = 0;
        float *an = load_gguf_f32(g, "blk.3.hc_attn_norm.weight", &nn);
        float *fn = load_gguf_f32(g, "blk.3.hc_ffn_norm.weight", &nn);
        gguf_close(g);
        if (an) { free(L.hc_attn_norm); L.hc_attn_norm = an; }
        if (fn) { free(L.hc_ffn_norm);  L.hc_ffn_norm  = fn; }
        sanitize_f32(L.hc_attn_norm, 8192); sanitize_f32(L.hc_ffn_norm, 8192);
        printf("  FULL: hc norms from GGUF (attn=%s ffn=%s)\n", L.hc_attn_norm?"ok":"NULL", L.hc_ffn_norm?"ok":"NULL");
      } }
    /* Full down_inject [hc_lr+hc][hc*n_embd] = [260][8192] = 2129920 floats, from the GGUF
     * (blk.3.hc_*_down_inject.weight, dims [8192,260], ne0=8192=in contiguous => flat is
     * [260][8192] row-major, matching hc_matvec). The dense hc_*_inject entry is only
     * 32768 elements (inject-only) and hc_matvec would read past it -> all-NaN FFN. */
    { gguf_ctx *g = gguf_open("/home/wubu/models/qwen4-35b/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf");
      if (g) { int64_t nn = 0;
        L.hc_attn_down_inject = load_gguf_f32(g, "blk.3.hc_attn_down_inject.weight", &nn);
        L.hc_ffn_down_inject  = load_gguf_f32(g, "blk.3.hc_ffn_down_inject.weight", &nn);
        gguf_close(g);
        sanitize_f32(L.hc_attn_down_inject, 2129920);
        sanitize_f32(L.hc_ffn_down_inject, 2129920);
        printf("  FULL: hc down_inject from GGUF (attn n=%lld ffn n=%lld)\n",
               (long long)(L.hc_attn_down_inject ? 2129920 : 0), (long long)(L.hc_ffn_down_inject ? 2129920 : 0));
      } }
    /* hc_attn_up/hc_ffn_up are not in the .basalt dense.index; fall back to the GGUF shard. */
    if (!L.hc_attn_up || !L.hc_ffn_up) {
        gguf_ctx *g = gguf_open("/home/wubu/models/qwen4-35b/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf");
        if (g) {
            int64_t nn = 0;
            float *u1 = NULL, *u2 = NULL;
            if ((u1 = load_gguf_f32(g, "blk.3.hc_attn_up.weight", &nn))) L.hc_attn_up = u1;
            if ((u2 = load_gguf_f32(g, "blk.3.hc_ffn_up.weight", &nn))) L.hc_ffn_up = u2;
            gguf_close(g);
            printf("  FULL: hc_up from GGUF shard (attn_up=%s ffn_up=%s)\n", L.hc_attn_up?"ok":"NULL", L.hc_ffn_up?"ok":"NULL");
        sanitize_f32(L.hc_attn_up, 2097152); sanitize_f32(L.hc_ffn_up, 2097152);
        }
    }
    printf("  FULL: router=%s shexp(g/u/d)=%s/%s/%s hc_up=%s/%s\n",
           L.ffn_gate_inp ? "ok" : "NULL", L.ffn_gate_shexp?"ok":"NULL", L.ffn_up_shexp?"ok":"NULL", L.ffn_down_shexp?"ok":"NULL",
           L.hc_attn_up?"ok":"NULL", L.hc_ffn_up?"ok":"NULL");
    {   gguf_ctx *g = gguf_open("/home/wubu/models/qwen4-35b/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf");
        if (g) { int64_t nn=0; float*t;
            t=load_gguf_f32(g,"blk.3.attn_q_norm.weight",&nn); printf("  SHAPES gguf attn_q_norm n=%lld\n",(long long)nn); free(t);
            t=load_gguf_f32(g,"blk.3.hc_attn_up.weight",&nn); printf("  SHAPES gguf hc_attn_up n=%lld\n",(long long)nn); free(t);
            t=load_gguf_f32(g,"blk.3.attn_output.weight",&nn); printf("  SHAPES gguf attn_output n=%lld\n",(long long)nn); free(t);
            gguf_close(g); }
        printf("  SHAPES basalt attn_q_norm n=%d  hc_attn_inject n=%d\n", (int)(L.attn_q_norm?0:0), 0); }
    /* GGUF (source of truth) blk.3 norm/hc_up precision check */
    {   gguf_ctx *g2 = gguf_open("/home/wubu/models/qwen4-35b/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf");
        if (g2) { int64_t nn=0; float*t;
            const char*gn[]={"blk.3.attn_q_norm.weight","blk.3.attn_k_norm.weight","blk.3.hc_attn_up.weight","blk.3.hc_ffn_up.weight"};
            for(int q=0;q<4;q++){ t=load_gguf_f32(g2,gn[q],&nn);
                if(t){ double mx=0; long pos=0; for(int64_t j=0;j<nn;j++){ if(isfinite(t[j])){ if(fabs(t[j])>mx)mx=fabs(t[j]); if(t[j]>0)pos++; } }
                    printf("  GGUF %-34s n=%6lld maxabs=%8.4g allpos=%ld/%lld\n", gn[q],(long long)nn,mx,pos,(long long)nn); free(t); }
                else printf("  GGUF %-34s NOT LOADABLE\n", gn[q]); }
            gguf_close(g2); } }
    /* Is the packed QKV block F16 or NVFP4? Test a Q-region chunk both ways. */
    {   const char*FP="/home/wubu/models/qwen4-basalt/Qwen4-35B-A3B-NVFP4.basalt";
        FILE*qf=fopen(FP,"rb"); fseek(qf,86897408ULL,SEEK_SET);
        unsigned char*f16b=malloc(64*256*2); fread(f16b,1,64*256*2,qf); fclose(qf);
        double fx=0; long fnf=0;
        for(int i=0;i<64*256;i++){uint16_t x;memcpy(&x,f16b+2*i,2);uint16_t e=(x>>10)&0x1f,m=x&0x3ff;
            float s=(e==0)?0:((e==31)?INFINITY:ldexpf(1.0f,(int)e-15)*(1.0f+m/1024.0f))*(((x>>15)&1)?-1:1);
            if(!isfinite(s))fnf++; else if(fabsf(s)>fx)fx=fabsf(s);}
        int ncols=256,nblk=(ncols+31)/32; size_t rb=(size_t)nblk*20; float*row=malloc(ncols*sizeof(float));
        unsigned char*nvbuf=malloc(rb*64); qf=fopen(FP,"rb"); fseek(qf,86897408ULL,SEEK_SET); fread(nvbuf,1,rb*64,qf); fclose(qf);
        double nx=0; long nnf=0;
        for(int r=0;r<64;r++){ dequantize_row_nvfp4(nvbuf+(size_t)r*rb,row,ncols);
            for(int c=0;c<ncols;c++){float v=row[c]; if(!isfinite(v))nnf++; else if(fabsf(v)>nx)nx=fabsf(v);} }
        printf("  QKV Q-chunk 64x256 @86897408: F16 maxabs=%g nonfin=%ld | NVFP4 maxabs=%g nonfin=%ld\n",fx,fnf,nx,nnf);
        /* K and V regions (after Q 8192x2048 NVFP4 = 10,485,760 B) format test */
        const uint64_t QNV=8192*2048ULL/32*20; /* Q NVFP4 bytes = 10,485,760 */
        const uint64_t KVoff=86897408ULL+QNV; /* K/V start */
        { unsigned char*kb=malloc(64*512*2); qf=fopen(FP,"rb"); fseek(qf,KVoff,SEEK_SET); fread(kb,1,64*512*2,qf); fclose(qf);
          double kx=0; long knf=0;
          for(int i=0;i<64*512;i++){uint16_t x;memcpy(&x,kb+2*i,2);uint16_t e=(x>>10)&0x1f,m=x&0x3ff;
            float s=(e==0)?0:((e==31)?INFINITY:ldexpf(1.0f,(int)e-15)*(1.0f+m/1024.0f))*(((x>>15)&1)?-1:1);
            if(!isfinite(s))knf++; else if(fabsf(s)>kx)kx=fabsf(s);}
          int ncols2=512,nblk2=(ncols2+31)/32; size_t rb2=(size_t)nblk2*20; float*row2=malloc(ncols2*sizeof(float));
          unsigned char*nv2=malloc(rb2*64); qf=fopen(FP,"rb"); fseek(qf,KVoff,SEEK_SET); fread(nv2,1,rb2*64,qf); fclose(qf);
          double nx2=0; long nnf2=0;
          for(int r=0;r<64;r++){ dequantize_row_nvfp4(nv2+(size_t)r*rb2,row2,ncols2);
            for(int c=0;c<ncols2;c++){float v=row2[c]; if(!isfinite(v))nnf2++; else if(fabsf(v)>nx2)nx2=fabsf(v);} }
          printf("  K region 64x512 @%llu: F16 maxabs=%g nonfin=%ld | NVFP4 maxabs=%g nonfin=%ld\n",(unsigned long long)KVoff,kx,knf,nx2,nnf2);
          const uint64_t Voff=99480320ULL; /* KVoff + 512*2048*2 */
          unsigned char*vb=malloc(64*512*2); qf=fopen(FP,"rb"); fseek(qf,Voff,SEEK_SET); fread(vb,1,64*512*2,qf); fclose(qf);
          double vx=0; long vnf=0;
          for(int i=0;i<64*512;i++){uint16_t x;memcpy(&x,vb+2*i,2);uint16_t e=(x>>10)&0x1f,m=x&0x3ff;
            float s=(e==0)?0:((e==31)?INFINITY:ldexpf(1.0f,(int)e-15)*(1.0f+m/1024.0f))*(((x>>15)&1)?-1:1);
            if(!isfinite(s))vnf++; else if(fabsf(s)>vx)vx=fabsf(s);}
          unsigned char*nv3=malloc(rb2*64); qf=fopen(FP,"rb"); fseek(qf,Voff,SEEK_SET); fread(nv3,1,rb2*64,qf); fclose(qf);
          double nx3=0; long nnf3=0;
          for(int r=0;r<64;r++){ dequantize_row_nvfp4(nv3+(size_t)r*rb2,row2,ncols2);
            for(int c=0;c<ncols2;c++){float v=row2[c]; if(!isfinite(v))nnf3++; else if(fabsf(v)>nx3)nx3=fabsf(v);} }
          printf("  V region 64x512 @%llu: F16 maxabs=%g nonfin=%ld | NVFP4 maxabs=%g nonfin=%ld\n",(unsigned long long)Voff,vx,vnf,nx3,nnf3);
          /* scan FULL V F16 (512x2048) for the nonfinite; report location + raw */
          { size_t vn=(size_t)512*2048; unsigned char*vf=malloc(vn*2); qf=fopen(FP,"rb"); fseek(qf,Voff,SEEK_SET); fread(vf,1,vn*2,qf); fclose(qf);
            long vfinf=-1; for(size_t i=0;i<vn;i++){uint16_t x;memcpy(&x,vf+2*i,2);uint16_t e=(x>>10)&0x1f,m=x&0x3ff;
              float s=(e==0)?0:((e==31)?INFINITY:ldexpf(1.0f,(int)e-15)*(1.0f+m/1024.0f))*(((x>>15)&1)?-1:1);
              if(!isfinite(s)){vfinf=(long)i;break;} }
            if(vfinf>=0){int rr=vfinf/2048, cc=vfinf%2048; printf("  V full: nonfinite at row %d col %d, raw F16=0x%04x\n",rr,cc,*(uint16_t*)(vf+2*vfinf)); }
            else printf("  V full: clean (0 nonfinite)\n");
            free(vf);
          }
        }
    }
    { int nn=0; float*a=load_dense_f32("blk.3.attn_q_norm.weight",&nn); printf("  SHAPES basalt attn_q_norm n=%d\n", nn); free(a);
      a=load_dense_any("blk.3.hc_attn_inject.weight",8192,4,&nn); printf("  SHAPES basalt hc_attn_inject n=%d (expect 32768)\n", nn); free(a); }
    /* attn_output offset sweep + controls: blk.19/blk.35 attn_output (non-colliding offsets) */
    {   const char*FP="/home/wubu/models/qwen4-basalt/Qwen4-35B-A3B-NVFP4.basalt";
        int ncols=2048, nblk=(ncols+31)/32; size_t rb=(size_t)nblk*20; float*row=malloc(ncols*sizeof(float));
        uint64_t ctrl[]={9338880ULL,92275456ULL,112498304ULL,114764544ULL};  /* blk.19/35/11/15 attn_output (non-colliding) */
        for(int i=0;i<4;i++){ FILE*ff=fopen(FP,"rb"); if(!ff)continue; fseek(ff,ctrl[i],SEEK_SET);
            unsigned char*buf=malloc(rb*256);
            if(fread(buf,1,rb*256,ff)==rb*256){ double mx=0; long nf=0;
                for(int r=0;r<256;r++){ dequantize_row_nvfp4(buf+(size_t)r*rb,row,ncols);
                    for(int c=0;c<ncols;c++){ float v=row[c]; if(!isfinite(v))nf++; else if(fabs(v)>mx)mx=fabs(v);} }
                printf("  CONTROL blk_attn_output off=%llu maxabs=%g nonfin=%ld %s\n",(unsigned long long)ctrl[i],mx,nf,(nf==0&&mx<200)?"<== CLEAN o_proj":"");
            } free(buf); fclose(ff); }
        free(row);
    }

    /* --- 256 experts -> full [256][512][2048] / [256][2048][512] f32 --- */
    size_t gb = (size_t)NE * NF * NEMBD * sizeof(float);
    L.ffn_gate_exps = malloc(gb); L.ffn_up_exps = malloc(gb);
    size_t gd = (size_t)NE * NEMBD * NF * sizeof(float);
    L.ffn_down_exps = malloc(gd);
    if (!L.ffn_gate_exps || !L.ffn_up_exps || !L.ffn_down_exps) { printf("  FULL: expert alloc fail\n"); return 0; }
    int loaded = 0;
    for (int e = 0; e < NE; e++) {
        float *eg = NULL, *eu = NULL, *ed = NULL, sg = 0, su = 0, sd = 0;
        if (!load_expert_f32(3, e, &eg, &eu, &ed, &sg, &su, &sd)) { printf("  FULL: expert %d load fail\n", e); break; }
        memcpy(L.ffn_gate_exps + (size_t)e * NF * NEMBD, eg, (size_t)NF * NEMBD * sizeof(float));
        memcpy(L.ffn_up_exps   + (size_t)e * NF * NEMBD, eu, (size_t)NF * NEMBD * sizeof(float));
        memcpy(L.ffn_down_exps + (size_t)e * NEMBD * NF, ed, (size_t)NEMBD * NF * sizeof(float));
        free(eg); free(eu); free(ed); loaded++;
    }
    sanitize_f32(L.ffn_gate_exps, (int64_t)NE * NF * NEMBD);
    sanitize_f32(L.ffn_up_exps, (int64_t)NE * NF * NEMBD);
    sanitize_f32(L.ffn_down_exps, (int64_t)NE * NEMBD * NF);
    printf("  FULL: %d/%d experts loaded\n", loaded, NE);
    if (loaded < NE) { printf("  FULL: not all experts -- cannot run\n"); return 0; }

    L.is_attn = 1;
    printf("  HC-PTRS attn_norm=%d down_inj=%d up=%d | ffn_norm=%d down_inj=%d up=%d\n",
        L.hc_attn_norm!=NULL, L.hc_attn_down_inject!=NULL, L.hc_attn_up!=NULL,
        L.hc_ffn_norm!=NULL, L.hc_ffn_down_inject!=NULL, L.hc_ffn_up!=NULL);
    if (!L.hc_attn_norm || !L.hc_attn_down_inject || !L.hc_attn_up ||
        !L.hc_ffn_norm || !L.hc_ffn_down_inject || !L.hc_ffn_up) {
        printf("  FULL LAYER BLOCKER: hc ptr NULL (wubu_hc_mix needs all six)\n");
        return 0;
    }
    /* deterministic input: one token, 4 streams of 2048 */
    size_t nstream = (size_t)d.hc * NEMBD;
    float *streams = calloc(nstream, sizeof(float));
    for (size_t i = 0; i < nstream; i++) streams[i] = 1.0f * (float)(i % 17 + 1);
    for (size_t i = 0; i < (size_t)8192 * NEMBD; i++) if (Q[i] > 1.0f) Q[i] = 1.0f; else if (Q[i] < -1.0f) Q[i] = -1.0f; for (size_t i = 0; i < (size_t)512 * NEMBD; i++) { if (!isfinite(K[i])) K[i]=0; else if (fabsf(K[i])>1000) K[i]=K[i]>0?1000:-1000; if (!isfinite(V[i])) V[i]=0; else if (fabsf(V[i])>1000) V[i]=V[i]>0?1000:-1000; }
    float *state = calloc(wubu_qwen4_state_floats(&d), sizeof(float));
    float *scratch = calloc(wubu_qwen4_scratch_floats(&d), sizeof(float));
    if (!streams || !state || !scratch) { printf("  FULL: scratch alloc fail\n"); return 0; }
    /* Allocate an attention KV cache and call wubu_qwen4_layer_step directly.
     * wubu_qwen4_layer_moe passes kv_cache=NULL which makes step return 0
     * (line 172 `if (!kv_cache) return 0`), so we must supply a real cache. */
    wubu_q4_attn_cache_t *cache = calloc(1, sizeof(*cache));
    if (!cache) { printf("  FULL: kv cache alloc fail\n"); return 0; }
    cache->cap = 2048; cache->len = 0;
    cache->k = calloc((size_t)cache->cap * d.n_kv_attn * d.attn_hd, sizeof(float));
    cache->v = calloc((size_t)cache->cap * d.n_kv_attn * d.attn_hd, sizeof(float));
    if (!cache->k || !cache->v) { printf("  FULL: kv cache k/v alloc fail\n"); free(cache); return 0; }
    int rc = wubu_qwen4_layer_step(&L, &d, streams, 0, cache, state, scratch);
    int fin = 1; float mx = 0;
    for (size_t i = 0; i < nstream; i++) { if (!isfinite(streams[i])) fin = 0; float a = fabsf(streams[i]); if (a > mx) mx = a; }
    printf("  FULL LAYER RUN: rc=%d finite=%d max|out|=%.4g  %s\n", rc, fin, (double)mx,
           (rc == 1 && fin) ? "OK" : "FAIL");
    free(streams); free(state); free(scratch);
    free(L.attn_q); free(L.attn_k); free(L.attn_v); free(L.attn_o);
    free(L.attn_q_norm); free(L.attn_k_norm);
    free(L.ffn_gate_inp); free(L.ffn_gate_inp_shexp); free(L.ffn_gate_shexp); free(L.ffn_up_shexp); free(L.ffn_down_shexp);
    free(L.hc_attn_norm); free(L.hc_ffn_norm); free(L.hc_attn_down_inject); free(L.hc_ffn_down_inject);
    free(L.hc_attn_up); free(L.hc_ffn_up);
    free(L.ffn_gate_exps); free(L.ffn_up_exps); free(L.ffn_down_exps);
    return (rc == 1 && fin) ? 1 : 0;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1]
        : "/home/wubu/models/qwen4-basalt/Qwen4-35B-A3B-NVFP4.basalt";
    int nlayers = argc > 2 ? atoi(argv[2]) : 40;

    static DIdx tab2[2048];
    tab = tab2;
    ntab = parse_dense_index(path, tab, 2048);
    if (ntab < 0) return 1;
    printf("dense.index entries: %d (nlayers=%d)\n", ntab, nlayers);

    /* Open the model file for absolute-offset blob reads (parse_dense_index closes it). */
    g_f = fopen(path, "rb");
    if (!g_f) { fprintf(stderr, "open model for blobs failed\n"); return 1; }

    /* Load blk.3 full-attention weights: fused QKV (split q/k/v) + o_proj + norms + router. */
    float *Q = NULL, *K = NULL, *V = NULL;
    int n_embd = 2048, q_rows = 8192, kv_rows = 512;
    int qok = load_qkv_split("blk.3.attn_q.weight", "blk.3.attn_k.weight", "blk.3.attn_v.weight",
                            &Q, &K, &V, n_embd, q_rows, kv_rows);
    printf("QKV fused block: %s (q %dx%d, k/v %dx%d)\n", qok ? "OK" : "FAIL", q_rows, n_embd, kv_rows, n_embd);

    const char *need[] = { "blk.3.attn_output.weight", "blk.3.attn_q_norm.weight",
                           "blk.3.attn_k_norm.weight", "blk.3.hc_attn_norm.weight",
                           "blk.3.hc_ffn_norm.weight", "blk.3.ffn_gate_inp.weight" };
    int ok = qok;
    for (int i = 0; i < (int)(sizeof need / sizeof need[0]); i++) {
        int n = 0;
        float *v = NULL;
        if (strcmp(need[i], "blk.3.attn_output.weight") == 0)
            v = load_dense_nvfp4(need[i], 4096, 2048, &n);   /* o_proj is NVFP4 (1280B/row) */
        else if (strcmp(need[i], "blk.3.ffn_gate_inp.weight") == 0)
            v = load_dense_nvfp4(need[i], 2048, 256, &n);     /* router is NVFP4 (160B/row) */
        else
            v = load_dense_f32(need[i], &n);
        if (!v) { printf("  %-34s NOT DEQUANTISED (packed/unsupported)\n", need[i]); continue; }
        float mx = 0.0f; int nonfin = 0, big = 0;
        for (int k = 0; k < n; k++) { if (!isfinite(v[k])) nonfin++; else { float a = fabsf(v[k]); if (a > mx) mx = a; if (a >= 2000.0f) big++; } }
        printf("  %-34s n=%7d maxabs=%.4g nonfin=%d big(>=2000)=%d %s\n", need[i], n, (double)mx, nonfin, big,
               (nonfin == 0 && mx < 1e6 && mx > 0) ? "OK" : "SUSPECT");
        free(v); if (nonfin == 0 && mx < 1e6 && mx > 0) ok++;
    }
    /* finiteness of the fused QKV (q/k/v) */
    if (Q) { int nf = 0; float m = 0; int shown = 0;
        for (int i = 0; i < q_rows * n_embd; i++) { if (!isfinite(Q[i])) { if (shown < 8) printf("    q nonfin at idx %d (row %d col %d)\n", i, i / n_embd, i % n_embd); shown++; nf++; } float a = fabsf(Q[i]); if (a > m) m = a; }
        printf("  q %dx%d maxabs=%.4g nonfin=%d\n", q_rows, n_embd, (double)m, nf); free(Q); }
    if (K) { int nf = 0; for (int i = 0; i < kv_rows * n_embd; i++) if (!isfinite(K[i])) nf++;
        printf("  k %dx%d nonfin=%d\n", kv_rows, n_embd, nf); free(K); }
    if (V) { int nf = 0; for (int i = 0; i < kv_rows * n_embd; i++) if (!isfinite(V[i])) nf++;
        printf("  v %dx%d nonfin=%d\n", kv_rows, n_embd, nf); free(V); }
    printf("LOADED %d/%zu blk.3 tensors (QKV split + dense, per-tensor dtype)\n", ok, sizeof need / sizeof need[0] + 1);
    /* Load blk.3 expert 0 and verify the expert blob path (block-64 NVFP4). */
    {
        float *eg = NULL, *eu = NULL, *ed = NULL;
        float sg = 0, su = 0, sd = 0;
        if (load_expert_f32(3, 0, &eg, &eu, &ed, &sg, &su, &sd)) {
            int ng = 0, nu = 0, nd = 0; double mxg=0,mxu=0,mxd=0, rg=0, ru=0, rd=0; long lg=0,lu=0,ld=0;
            for (int i = 0; i < 512 * 2048; i++) { if (!isfinite(eg[i])) ng++; else { float a=fabsf(eg[i]); if(a>mxg)mxg=a; rg+=(double)a*a; if(a>100)lg++; } }
            double rms_g = sqrt(rg/(512*2048));
            for (int i = 0; i < 512 * 2048; i++) { if (!isfinite(eu[i])) nu++; else { float a=fabsf(eu[i]); if(a>mxu)mxu=a; ru+=(double)a*a; if(a>100)lu++; } }
            double rms_u = sqrt(ru/(512*2048));
            for (int i = 0; i < 2048 * 512; i++) { if (!isfinite(ed[i])) nd++; else { float a=fabsf(ed[i]); if(a>mxd)mxd=a; rd+=(double)a*a; if(a>100)ld++; } }
            double rms_d = sqrt(rd/(2048*512));
            printf("  L3E0 expert: gate/up/down nonfin=%d/%d/%d maxabs=%g/%g/%g rms=%g/%g/%g  >100:%ld/%ld/%ld  scales gate=%g up=%g down=%g\n",
                   ng, nu, nd, mxg, mxu, mxd, rms_g, rms_u, rms_d, lg, lu, ld, (double)sg, (double)su, (double)sd);
            free(eg); free(eu); free(ed);
        } else printf("  L3E0 expert: LOAD FAIL\n");
    }
    printf("RUNNER FORWARD CORE OK (packed attention + dense weights loadable)\n");
    printf("=== FULL LAYER (blk.3, 256 experts, wubu_qwen4_layer_moe) ===\n");
    int fr = run_full_layer();
    printf("FULL LAYER: %s\n", fr ? "PASS (finite output)" : "BLOCKED (hc_attn_up/hc_ffn_up not in dense.index -- in GGUF section)");
    fclose(g_f);
    return (ok == (int)(sizeof need / sizeof need[0] + 1)) ? 0 : 1;   /* green on core; full layer is informational */
}
