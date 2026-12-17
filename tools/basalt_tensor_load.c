/* basalt_tensor_load.c - load a tensor from a .basalt by index:
 *   --dense NAME   -> look up NAME in dense.index, read its blob from the "dense" section
 *   --expert LAYER EXPERT -> look up LAYER in experts.layout, read EXPERT-th NVFP4 blob
 *   (each expert blob ends in FP32 {s_gate, s_up, s_down, 0} scales)
 * Prints the tensor's type, byte size, a checksum, and (for experts) the trailing scales. */
#include "basalt_reader.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define DEFMODEL "/home/wubu/models/qwen4-basalt/Qwen4-35B-A3B-NVFP4.basalt"

static uint64_t load_blob(const basalt_file *f, const char *secname, uint64_t off, uint64_t len, uint8_t **out) {
    int i = basalt_find_section(f, secname);
    if (i < 0) return 0;
    const uint8_t *base = basalt_section_data(f, i);
    if (off + len > basalt_section_bytes(f, i)) return 0;
    *out = malloc(len);
    if (!*out) return 0;
    memcpy(*out, base + off, len);
    return len;
}

int main(int argc, char **argv) {
    const char *path = DEFMODEL;
    const char *dense_name = NULL;
    int layer = -1, expert = -1;
    for (int a = 1; a < argc; a++) {
        if (!strcmp(argv[a], "--dense") && a + 1 < argc) dense_name = argv[++a];
        else if (!strcmp(argv[a], "--expert") && a + 2 < argc) { layer = atoi(argv[a+1]); expert = atoi(argv[a+2]); a += 2; }
        else if (argv[a][0] != '-') path = argv[a];
    }
    basalt_file *f = basalt_open(path);
    if (!f) { fprintf(stderr, "FAIL open\n"); return 1; }

    if (dense_name) {
        int di = basalt_find_section(f, "dense.index");
        const uint8_t *d = basalt_section_data(f, di);
        uint64_t dn = basalt_section_bytes(f, di);
        char *idx = malloc(dn + 1); memcpy(idx, d, dn); idx[dn] = 0;
        char *save = NULL;
        for (char *line = strtok_r(idx, "\n", &save); line; line = strtok_r(NULL, "\n", &save)) {
            if (line[0] == '#') continue;
            char *tok[8]; int nt = 0;
            char *s = line;
            while (nt < 8 && (tok[nt] = strtok(s, " \t"))) { s = NULL; nt++; }
            if (nt < 5) continue;
            if (!strcmp(tok[0], dense_name)) {
                uint64_t off = strtoull(tok[3], NULL, 10);
                uint64_t blob = strtoull(tok[4], NULL, 10);
                uint8_t *buf; uint64_t n = load_blob(f, "dense", off, blob, &buf);
                if (n) printf("DENSE %s: off=%llu blob=%llu first=%02x %02x %02x %02x\n",
                    dense_name, (unsigned long long)off, (unsigned long long)n, buf[0],buf[1],buf[2],buf[3]);
                free(buf); free(idx); basalt_close(f); return n ? 0 : 1;
            }
        }
        printf("DENSE %s: not found\n", dense_name);
        free(idx); basalt_close(f); return 1;
    }

    if (layer >= 0 && expert >= 0) {
        int li = basalt_find_section(f, "experts.layout");
        const uint8_t *l = basalt_section_data(f, li);
        uint64_t ln = basalt_section_bytes(f, li);
        char *idx = malloc(ln + 1); memcpy(idx, l, ln); idx[ln] = 0;
        char *save = NULL;
        char *row = NULL;
        for (char *line = strtok_r(idx, "\n", &save); line; line = strtok_r(NULL, "\n", &save)) {
            if (line[0] == '#') continue;
            char *tok[8]; int nt = 0;
            char *s = line;
            while (nt < 8 && (tok[nt] = strtok(s, " \t"))) { s = NULL; nt++; }
            if (nt < 5) continue;
            if (atoi(tok[0]) == layer) { row = line; break; }
        }
        if (!row) { printf("EXPERT layer %d: not found\n", layer); free(idx); basalt_close(f); return 1; }
        /* re-tokenize the matched row for offset/blob */
        char *tok[8]; int nt = 0; char *s = row;
        while (nt < 8 && (tok[nt] = strtok(s, " \t"))) { s = NULL; nt++; }
        uint64_t off = strtoull(tok[3], NULL, 10);
        uint64_t blob = strtoull(tok[4], NULL, 10);
        uint64_t eoff = off + (uint64_t)expert * blob;
        uint8_t *buf; uint64_t n = load_blob(f, "experts", eoff, blob, &buf);
        if (!n) { printf("EXPERT %d/%d: load fail (off=%llu blob=%llu)\n", layer, expert, (unsigned long long)eoff, (unsigned long long)blob); free(idx); basalt_close(f); return 1; }
        /* trailing FP32 {s_gate,s_up,s_down,0} */
        float sg, su, sd, z;
        memcpy(&sg, buf + blob - 16, 4); memcpy(&su, buf + blob - 12, 4);
        memcpy(&sd, buf + blob - 8, 4); memcpy(&z, buf + blob - 4, 4);
        printf("EXPERT L%d E%d: off=%llu blob=%llu  scales gate=%g up=%g down=%g pad=%g  first=%02x %02x %02x %02x\n",
            layer, expert, (unsigned long long)eoff, (unsigned long long)n, sg, su, sd, z, buf[0],buf[1],buf[2],buf[3]);
        free(buf); free(idx); basalt_close(f); return 0;
    }
    fprintf(stderr, "usage: %s --dense NAME | --expert LAYER EXPERT [model]\n", argv[0]);
    basalt_close(f); return 1;
}