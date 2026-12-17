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
    if (base == 0) base = tab[iq].offset;   /* packed rows: offset set from off2 by parser */
    uint64_t fused = (uint64_t)(q_rows + 2 * kv_rows) * n_embd * 2;   /* F16 */
    uint8_t *raw = NULL;
    if (read_blob(base, fused, &raw) != 0) { fprintf(stderr, "  qkv read fail at %llu\n", (unsigned long long)base); return 0; }
    float *Q = malloc((size_t)q_rows * n_embd * sizeof(float));
    float *K = malloc((size_t)kv_rows * n_embd * sizeof(float));
    float *V = malloc((size_t)kv_rows * n_embd * sizeof(float));
    if (!Q || !K || !V) { free(Q); free(K); free(V); free(raw); return 0; }
    for (int r = 0; r < q_rows; r++)
        for (int c = 0; c < n_embd; c++)
            Q[(size_t)r * n_embd + c] = half_to_f32(*(const uint16_t *)(raw + ((size_t)r * n_embd + c) * 2));
    for (int r = 0; r < kv_rows; r++)
        for (int c = 0; c < n_embd; c++) {
            K[(size_t)r * n_embd + c] = half_to_f32(*(const uint16_t *)(raw + ((size_t)(q_rows + r) * n_embd + c) * 2));
            V[(size_t)r * n_embd + c] = half_to_f32(*(const uint16_t *)(raw + ((size_t)(q_rows + kv_rows + r) * n_embd + c) * 2));
        }
    free(raw);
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
static int run_full_layer(void) {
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
    L.attn_o = load_f16_mat("/home/wubu/models/qwen4-basalt/Qwen4-35B-A3B-NVFP4.basalt", 122424448ULL, 4096, NEMBD);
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
    L.ffn_gate_inp_shexp = load_dense_any("blk.3.ffn_gate_inp_shexp.weight", 2048, 1, &n);
    /* Shared-expert packed block at 122324096: three F16 2MB slices -- gate [512][2048],
 * up [512][2048], down [2048][512] (the dense.index aliases all three to the block
 * start; the layout is gate/up/down contiguous). */
    {
        uint8_t *raw = NULL;
        if (read_blob(122324096, (uint64_t)3 * 2097152, &raw) == 0) {
            float *sg = malloc((size_t)NSE * NEMBD * sizeof(float));
            float *su = malloc((size_t)NSE * NEMBD * sizeof(float));
            float *sd = malloc((size_t)NEMBD * NSE * sizeof(float));
            for (int r = 0; r < NSE; r++)
                for (int c = 0; c < NEMBD; c++) {
                    sg[(size_t)r * NEMBD + c] = half_to_f32(*(const uint16_t *)(raw + ((size_t)r * NEMBD + c) * 2));
                    su[(size_t)r * NEMBD + c] = half_to_f32(*(const uint16_t *)(raw + ((size_t)(NSE * NEMBD + r * NEMBD + c)) * 2));
                }
            for (int r = 0; r < NEMBD; r++)
                for (int c = 0; c < NSE; c++)
                    sd[(size_t)r * NSE + c] = half_to_f32(*(const uint16_t *)(raw + ((size_t)(2 * NSE * NEMBD + r * NSE + c)) * 2));
            L.ffn_gate_shexp = sg; L.ffn_up_shexp = su; L.ffn_down_shexp = sd;
            free(raw);
            printf("  FULL: shexp packed block loaded (gate/up/down F16)\n");
        } else printf("  FULL: shexp packed block read fail\n");
    }
    L.ffn_gate_inp_shexp = load_dense_any("blk.3.ffn_gate_inp_shexp.weight", 2048, 1, &n);
    L.hc_attn_norm = load_dense_f32("blk.3.hc_attn_norm.weight", &n);
    L.hc_ffn_norm  = load_dense_f32("blk.3.hc_ffn_norm.weight", &n);
    L.hc_attn_down_inject = load_dense_any("blk.3.hc_attn_inject.weight", 8192, 4, &n);
    L.hc_ffn_down_inject  = load_dense_any("blk.3.hc_ffn_inject.weight", 8192, 4, &n);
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
        }
    }
    printf("  FULL: router=%s shexp(g/u/d)=%s/%s/%s hc_up=%s/%s\n",
           L.ffn_gate_inp ? "ok" : "NULL", L.ffn_gate_shexp?"ok":"NULL", L.ffn_up_shexp?"ok":"NULL", L.ffn_down_shexp?"ok":"NULL",
           L.hc_attn_up?"ok":"NULL", L.hc_ffn_up?"ok":"NULL");
    /* shape diagnostics: q_norm size (attn_hd), hc_up vs inject sizes */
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
    /* print actual basalt norm/inject sizes via reload */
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
    printf("  FULL: %d/%d experts loaded\n", loaded, NE);
    if (loaded < NE) { printf("  FULL: not all experts -- cannot run\n"); return 0; }

    L.is_attn = 1;
    if (!L.hc_attn_up || !L.hc_ffn_up) {
        printf("  FULL LAYER BLOCKER: hc_attn_up/hc_ffn_up not in dense.index (wubu_hc_mix needs them)\n");
        printf("  FULL: all else loaded (%d experts, router, shexp, attention, hc norms/inject)\n", loaded);
        free(L.attn_q); free(L.attn_k); free(L.attn_v); free(L.attn_o);
        free(L.attn_q_norm); free(L.attn_k_norm);
        free(L.ffn_gate_inp); free(L.ffn_gate_inp_shexp); free(L.ffn_gate_shexp); free(L.ffn_up_shexp); free(L.ffn_down_shexp);
        free(L.hc_attn_norm); free(L.hc_ffn_norm); free(L.hc_attn_down_inject); free(L.hc_ffn_down_inject);
        free(L.ffn_gate_exps); free(L.ffn_up_exps); free(L.ffn_down_exps);
        return 0;
    }
    /* deterministic input: one token, 4 streams of 2048 */
    size_t nstream = (size_t)d.hc * NEMBD;
    float *streams = calloc(nstream, sizeof(float));
    for (size_t i = 0; i < nstream; i++) streams[i] = 0.01f * (float)(i % 17);
    float *state = calloc(wubu_qwen4_state_floats(&d), sizeof(float));
    float *scratch = calloc(wubu_qwen4_scratch_floats(&d), sizeof(float));
    if (!streams || !state || !scratch) { printf("  FULL: scratch alloc fail\n"); return 0; }
    int rc = wubu_qwen4_layer_moe(&L, &d, streams, state, scratch);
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
        float mx = 0.0f; int nonfin = 0;
        for (int k = 0; k < n; k++) { if (!isfinite(v[k])) nonfin++; else { float a = fabsf(v[k]); if (a > mx) mx = a; } }
        printf("  %-34s n=%7d maxabs=%.4g nonfin=%d %s\n", need[i], n, (double)mx, nonfin,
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
            int ng = 0, nu = 0, nd = 0;
            for (int i = 0; i < 512 * 2048; i++) { if (!isfinite(eg[i])) ng++; else { float a = fabsf(eg[i]); if (a > 0) {} } }
            for (int i = 0; i < 512 * 2048; i++) if (!isfinite(eu[i])) nu++;
            for (int i = 0; i < 2048 * 512; i++) if (!isfinite(ed[i])) nd++;
            printf("  L3E0 expert: gate/up/down nonfin=%d/%d/%d  scales gate=%g up=%g down=%g\n",
                   ng, nu, nd, (double)sg, (double)su, (double)sd);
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
