/* basalt_section_dump.c - write one .basalt section's raw bytes to a file
 * (so the gguf tensor directory can be parsed by a normal tool). */
#include "basalt_reader.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(int argc, char **argv) {
    const char *path = (argc > 1) ? argv[1]
        : "/home/wubu/models/qwen4-basalt/Qwen4-35B-A3B-NVFP4.basalt";
    const char *sec = (argc > 2) ? argv[2] : "gguf";
    const char *out = (argc > 3) ? argv[3] : "/tmp/gguf.bin";
    basalt_file *f = basalt_open(path);
    if (!f) { fprintf(stderr, "FAIL open\n"); return 1; }
    int i = basalt_find_section(f, sec);
    if (i < 0) { fprintf(stderr, "FAIL no section %s\n", sec); basalt_close(f); return 1; }
    const uint8_t *d = basalt_section_data(f, i);
    uint64_t n = basalt_section_bytes(f, i);
    FILE *fp = fopen(out, "wb");
    if (!fp) { fprintf(stderr, "FAIL write\n"); basalt_close(f); return 1; }
    if (fwrite(d, 1, n, fp) != n) { fprintf(stderr, "FAIL fwrite\n"); fclose(fp); basalt_close(f); return 1; }
    fclose(fp);
    printf("section '%s' idx=%d bytes=%llu -> %s\n", sec, i, (unsigned long long)n, out);
    basalt_close(f);
    return 0;
}