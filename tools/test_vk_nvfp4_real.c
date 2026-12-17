/* test_vk_nvfp4_real.c — the REAL WEIGHTS inference gate: load expert L0E0's
 * [gate|up|down] NVFP4 blob from the .basalt (via the reader + experts.layout),
 * take the gate matrix (512x2048, ggml NVFP4 36B/64), run the LANE's ty40 group
 * matvec, and compare to a CPU dequant+gemv reference (dequantize_row_nvfp4).
 * Proves: reader -> experts.layout -> real NVFP4 blob -> lane GPU matvec -> correct. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include "basalt_reader.h"
#include "wubu_vk_lane.h"

/* ggml NVFP4 (36B/64) row dequantizer — the reference (same as the lane test). */
extern void dequantize_row_nvfp4(const uint8_t *data, float *output, long long n_elems);

static uint64_t load_blob(const basalt_file *f, const char *sec, uint64_t off, uint64_t len, uint8_t **out) {
    int i = basalt_find_section(f, sec);
    if (i < 0) return 0;
    const uint8_t *b = basalt_section_data(f, i);
    if (off + len > basalt_section_bytes(f, i)) return 0;
    *out = malloc(len); if (!*out) return 0;
    memcpy(*out, b + off, len); return len;
}

int main(int argc, char **argv) {
    const char *path = (argc > 1) ? argv[1]
        : "/home/wubu/models/qwen4-basalt/Qwen4-35B-A3B-NVFP4.basalt";
    int layer = (argc > 2) ? atoi(argv[2]) : 0;
    int expert = (argc > 3) ? atoi(argv[3]) : 0;
    basalt_file *f = basalt_open(path);
    if (!f) { fprintf(stderr, "FAIL open\n"); return 1; }

    /* experts.layout -> layer offset + per-expert blob */
    int li = basalt_find_section(f, "experts.layout");
    const uint8_t *l = basalt_section_data(f, li);
    uint64_t ln = basalt_section_bytes(f, li);
    char *idx = malloc(ln + 1); memcpy(idx, l, ln); idx[ln] = 0;
    char *save = NULL, *row = NULL;
    for (char *line = strtok_r(idx, "\n", &save); line; line = strtok_r(NULL, "\n", &save)) {
        if (line[0] == '#') continue;
        char *tok[8]; int nt = 0; char *s = line;
        while (nt < 8 && (tok[nt] = strtok(s, " \t"))) { s = NULL; nt++; }
        if (nt < 5) continue;
        if (atoi(tok[0]) == layer) { row = line; break; }
    }
    if (!row) { printf("layer %d not in layout\n", layer); return 1; }
    /* re-tokenize row: layer gu dt offset blob */
    char *t2[8]; int n2 = 0; char *s2 = row;
    while (n2 < 8 && (t2[n2] = strtok(s2, " \t"))) { s2 = NULL; n2++; }
    uint64_t off = strtoull(t2[3], NULL, 10), blob = strtoull(t2[4], NULL, 10);
    uint8_t *ebuf; uint64_t en = load_blob(f, "experts", off + (uint64_t)expert * blob, blob, &ebuf);
        if (!en) { printf("expert load fail\n"); return 1; }
        /* gate = first 589824 bytes (512x2048 NVFP4 36/64); down/tail follow */
        const int K = 2048, N = 512, nblk = K / 64, blk = 36;
        uint64_t gate_bytes = (uint64_t)N * nblk * blk;
        printf("expert L%d E%d blob=%llu  gate=%dx%d NVFP4 (%llu B)  tail_scales:",
            layer, expert, (unsigned long long)en, N, K, (unsigned long long)gate_bytes);
        float sg,su,sd,z; memcpy(&sg, ebuf+en-16,4); memcpy(&su,ebuf+en-12,4);
        memcpy(&sd,ebuf+en-8,4); memcpy(&z,ebuf+en-4,4);
        printf(" gate=%g up=%g down=%g pad=%g\n", sg,su,sd,z);

        /* lane ty40 group matvec on the real gate */
        float *x = malloc(K * sizeof(float));
        for (int i = 0; i < K; i++) x[i] = ((float)(rand() % 2000) / 1000.0f) - 1.0f;
        float *y = malloc(N * sizeof(float));
        int idxarr[1] = { 0 };
        int ok = wubu_vk_iq_group(0x51ef0e00, ebuf, 40, N, K, idxarr, 1, N, x, y);
        if (!ok) { printf("LANE MATVEC FAIL (returned 0)\n"); return 1; }

        /* CPU reference: dequant each row, gemv with x */
        float *yref = malloc(N * sizeof(float));
        for (int r = 0; r < N; r++) {
            float *w = malloc(K * sizeof(float));
            dequantize_row_nvfp4(ebuf + (uint64_t)r * nblk * blk, w, K);
            double s = 0; for (int k = 0; k < K; k++) s += (double)w[k] * x[k];
            yref[r] = (float)s; free(w);
        }
    double num = 0, den = 0; int nonfin = 0;
    for (int r = 0; r < N; r++) {
        if (!isfinite(y[r])) nonfin++;
        double d = y[r] - yref[r]; num += d*d; den += (double)yref[r]*yref[r];
    }
    double rel = den > 0 ? sqrt(num/den) : 0;
    printf("lane NVFP4 matvec on REAL gate (%dx%d): relRMS=%.3e maxabs-ish nonfin=%d %s\n",
        N, K, rel, nonfin, (rel < 1e-3 && nonfin == 0) ? "PASS" : "CHECK");
    printf("sample gpu[0..2]=%.5f %.5f %.5f  cpu[0..2]=%.5f %.5f %.5f\n",
        y[0],y[1],y[2], yref[0],yref[1],yref[2]);
    free(x); free(y); free(yref); free(expert); free(idx); basalt_close(f);
    return (rel < 1e-3 && nonfin == 0) ? 0 : 2;
}