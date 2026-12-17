/* basalt_meta_dump.c - write the .basalt meta JSON to a file (for the runner's
 * tensor map: every source tensor's type/shape/size/offset in the gguf section). */
#include "basalt_reader.h"
#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
    const char *path = (argc > 1) ? argv[1]
        : "/home/wubu/models/qwen4-basalt/Qwen4-35B-A3B-NVFP4.basalt";
    const char *out = (argc > 2) ? argv[2] : "/tmp/qwen4_meta.json";
    basalt_file *f = basalt_open(path);
    if (!f) { fprintf(stderr, "FAIL open\n"); return 1; }
    char *meta = basalt_meta_json(f);
    if (!meta) { fprintf(stderr, "FAIL meta\n"); basalt_close(f); return 1; }
    FILE *fp = fopen(out, "w");
    if (!fp) { fprintf(stderr, "FAIL write\n"); free(meta); basalt_close(f); return 1; }
    fputs(meta, fp);
    fclose(fp);
    printf("wrote %s (%zu bytes meta, %d sections)\n", out, strlen(meta), basalt_section_count(f));
    free(meta); basalt_close(f);
    return 0;
}