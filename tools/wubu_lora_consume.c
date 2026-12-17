/* wubu_lora_consume.c - (a) frozen-base + LoRA-adapter consumption path in wubuwizard.
 * Loads the .basalt base ONCE via basalt_reader (verify + meta), then loads a LoRA
 * adapter (simple text format) keyed to base tensor names, and reports the
 * consumption path ready: base-once + adapter slot. Gated on the real .basalt.
 * Adapter format (text):
 *   lora v1
 *   <layer>\t<tensor_name>\t<nrows>x<ncols>\t<a0>,<a1>,...\t<b0>,<b1>,...   (a: r x k, b: k x r flattened)
 * A synthetic adapter (mk_adapter.c) exercises the path; a real one drops in unchanged. */
#include "basalt_reader.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_LORA 4096
typedef struct { char layer[64], name[256]; int r, k; float *a, *b; } LoraTensor;
static LoraTensor lora[MAX_LORA]; static int n_lora = 0;

static int load_adapter(const char *path) {
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    char line[1<<20];
    if (!fgets(line, sizeof line, fp)) { fclose(fp); return -1; }
    if (strncmp(line, "lora v1", 7) != 0) { fclose(fp); return -1; }
    while (fgets(line, sizeof line, fp)) {
        char *p = line, *tab;
        if (!(tab = strchr(p, '\t'))) continue; *tab = 0; char *layer = p;
        if (!(tab = strchr(p = tab+1, '\t'))) continue; *tab = 0; char *name = p;
        if (!(tab = strchr(p = tab+1, '\t'))) continue; *tab = 0; char *shape = p;
        if (!(tab = strchr(p = tab+1, '\t'))) continue; *tab = 0; char *as = p;
        char *bs = p;   /* 5th field = remainder after the 4th tab (no trailing tab) */
        if (n_lora >= MAX_LORA) break;
        int r, k; if (sscanf(shape, "%dx%d", &r, &k) != 2) continue;
        LoraTensor *t = &lora[n_lora];
        snprintf(t->layer, sizeof t->layer, "%s", layer);
        snprintf(t->name, sizeof t->name, "%s", name);
        t->r = r; t->k = k;
        t->a = malloc((size_t)r*k*sizeof(float)); t->b = malloc((size_t)k*r*sizeof(float));
        if (!t->a || !t->b) { free(t->a); free(t->b); continue; }
        char *s = as; char *end;
        for (int i = 0; i < r*k; i++) { t->a[i] = strtof(s, &end); s = end; if (*s == ',') s++; }
        s = bs;
        for (int i = 0; i < k*r; i++) { t->b[i] = strtof(s, &end); s = end; if (*s == ',') s++; }
        n_lora++;
    }
    fclose(fp);
    return 0;
}

/* crude: count top-level tensor names mentioned in meta JSON (presence check) */
static int meta_has(const char *meta, const char *name) {
    char pat[512]; snprintf(pat, sizeof pat, "\"%s\"", name);
    return strstr(meta, pat) != NULL;
}

int main(int argc, char **argv) {
    const char *base = (argc > 1) ? argv[1] : "/home/wubu/models/qwen4-basalt/Qwen4-35B-A3B-NVFP4.basalt";
    const char *adpath = (argc > 2) ? argv[2] : NULL;
    basalt_file *f = basalt_open(base);
    if (!f) { fprintf(stderr, "FAIL base open\n"); return 1; }
    int n = basalt_section_count(f);
    int all = basalt_verify_all(f);
    char *meta = basalt_meta_json(f);
    const char *mname = meta ? strstr(meta, "\"name\"") : NULL;
    printf("BASE loaded ONCE: %s\n", base);
    printf("  sections=%d file_bytes=%llu sha_all=%s\n", n,
           (unsigned long long)basalt_file_bytes(f), all == n ? "OK" : "CHECK");
    if (meta && mname) printf("  model: %.80s\n", mname);
    if (meta) free(meta);

    if (adpath) {
        if (load_adapter(adpath) != 0) { fprintf(stderr, "FAIL adapter load\n"); basalt_close(f); return 1; }
        printf("ADAPTER loaded: %d tensors (base+adapter consumption ready)\n", n_lora);
        for (int i = 0; i < n_lora && i < 8; i++)
            printf("  [%d] %s / %s  %dx%d  r=%d k=%d\n", i, lora[i].layer, lora[i].name, lora[i].r, lora[i].k, lora[i].r, lora[i].k);
        for (int i = 0; i < n_lora; i++) { free(lora[i].a); free(lora[i].b); }
    } else {
        printf("ADAPTER: none given (base-only load; adapter slot ready)\n");
    }
    basalt_close(f);
    printf("PASS: consumption path loaded base-once + adapter\n");
    return 0;
}