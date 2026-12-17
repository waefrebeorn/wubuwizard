/* basalt_selftest.c - prove wubuwizard can OPEN the real .basalt basalt loads
 * (magic/version/table/section offsets + SHA-256 + meta JSON). One load.
 * Default: verify meta + a sample (fast). --verify-all: hash every section. */
#include "basalt_reader.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    const char *path = (argc > 1) ? argv[1]
        : "/home/wubu/models/qwen4-basalt/Qwen4-35B-A3B-NVFP4.basalt";
    int full = (argc > 2 && strcmp(argv[2], "--verify-all") == 0);
    basalt_file *f = basalt_open(path);
    if (!f) { fprintf(stderr, "FAIL: cannot open/parse %s\n", path); return 1; }
    printf("OK open: %s\n", path);
    printf("  sections=%d file_bytes=%llu\n", basalt_section_count(f),
           (unsigned long long)basalt_file_bytes(f));
    int n = basalt_section_count(f);
    char *meta = basalt_meta_json(f);
    if (meta) {
        printf("  meta section: %zu bytes (JSON)\n", strlen(meta));
        const char *p = strstr(meta, "\"name\"");
        if (!p) p = strstr(meta, "\"model\"");
        if (p) printf("  meta: %.240s...\n", p);
        free(meta);
    } else printf("  WARN: no meta section\n");

    /* verify meta + a sample (or all with --verify-all), deduped */
    int checked = 0, fail = 0;
    int idx[512]; int ni = 0;
    idx[ni++] = basalt_find_section(f, "meta");
    int step = full ? 1 : (n > 64 ? n / 32 : 1);
    for (int i = step; i < n; i += step) if (ni < 512) idx[ni++] = i;
    if (full) { for (int i = 0; i < n; i++) { int seen = 0; for (int k = 0; k < ni; k++) if (idx[k] == i) { seen = 1; break; } if (!seen && ni < 512) idx[ni++] = i; } }
    for (int k = 0; k < ni; k++) {
        int i = idx[k];
        if (i < 0 || i >= n) continue;
        checked++;
        if (basalt_section_verify_sha(f, i) != 0) { fail++; printf("  MISMATCH: %s\n", basalt_section_name(f, i)); }
    }
    printf("  verified %d/%d sampled sections (failures=%d%s)\n", checked, n, fail, full ? " ALL" : " sample");
    basalt_close(f);
    if (fail) { printf("FAIL: %d sha mismatches\n", fail); return 1; }
    printf("PASS: wubuwizard can load the shared .basalt (one load, %d sections)\n", n);
    return 0;
}