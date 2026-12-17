/* basalt_sections.c - list every .basalt section (name/offset/size). */
#include "basalt_reader.h"
#include <stdio.h>
int main(int argc, char **argv) {
    const char *path = (argc > 1) ? argv[1]
        : "/home/wubu/models/qwen4-basalt/Qwen4-35B-A3B-NVFP4.basalt";
    basalt_file *f = basalt_open(path);
    if (!f) { fprintf(stderr, "FAIL open\n"); return 1; }
    int n = basalt_section_count(f);
    printf("%d sections, file=%llu bytes\n", n, (unsigned long long)basalt_file_bytes(f));
    for (int i = 0; i < n; i++)
        printf("  [%2d] %-24s off=%12llu size=%12llu\n", i, basalt_section_name(f, i),
               (unsigned long long)basalt_section_offset(f, i),
               (unsigned long long)basalt_section_bytes(f, i));
    basalt_close(f);
    return 0;
}