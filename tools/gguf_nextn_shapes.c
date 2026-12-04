/* gguf_nextn_shapes.c — print the shapes of the NextN/MTP tensors straight from the file.
 *
 * Why this exists separately from tools/mtp_q4_probe.c: the shapes are a FACT OF THE FILE and need no model
 * layer. The probe asserts the loader's branch, but that link currently drags the whole model object set
 * (gen_text_cpu is red on unrelated providers), so shape truth is checked here and binding truth there.
 */
#include <stdio.h>
#include "gguf_reader.h"

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s model.gguf\n", argv[0]); return 2; }
    gguf_ctx *ctx = gguf_open(argv[1]);
    if (!ctx) { fprintf(stderr, "open failed\n"); return 2; }
    static const char *names[] = {
        "blk.40.nextn.hnorm.weight", "blk.40.nextn.enorm.weight", "blk.40.nextn.eh_proj.weight",
        "blk.40.nextn.shared_head_norm.weight", "blk.40.nextn.hc_head_norm.weight",
        "blk.40.nextn.hc_head_down.weight", "blk.40.nextn.hc_head_up.weight", NULL
    };
    int found = 0;
    for (int i = 0; names[i]; i++) {
        gguf_tensor_info *t = gguf_find_tensor(ctx, names[i]);
        if (!t) { printf("%-34s ABSENT\n", names[i]); continue; }
        found++;
        printf("%-34s type=%-3d dims=[%lld", names[i], t->ggml_type, (long long) t->dims[0]);
        for (int d = 1; d < t->n_dims; d++) printf(",%lld", (long long) t->dims[d]);
        printf("]\n");
    }
    gguf_close(ctx);
    return found ? 0 : 77;
}
