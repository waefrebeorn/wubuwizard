/* gguf_nextn_shapes.c — print the shapes of the NextN/MTP tensors straight from the file.
 *
 * Why this exists separately from tools/mtp_q4_probe.c: the shapes are a FACT OF THE FILE and need no model
 * layer. The probe asserts the loader's branch, but that link currently drags the whole model object set
 * (gen_text_cpu is red on unrelated providers), so shape truth is checked here and binding truth there.
 */
#include <stdio.h>
#include <string.h>
#include "gguf_reader.h"

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s model.gguf [tensor-prefix]\n", argv[0]); return 2; }
    gguf_ctx *ctx = gguf_open(argv[1]);
    if (!ctx) { fprintf(stderr, "open failed\n"); return 2; }
    static const char *names[] = {
        "blk.40.nextn.hnorm.weight", "blk.40.nextn.enorm.weight", "blk.40.nextn.eh_proj.weight",
        "blk.40.nextn.shared_head_norm.weight", "blk.40.nextn.hc_head_norm.weight",
        "blk.40.nextn.hc_head_down.weight", "blk.40.nextn.hc_head_up.weight", NULL
    };
    /* Optional prefix mode: list every tensor whose name starts with it (e.g. "blk.40."), which is how the
     * draft block's real weight set is enumerated instead of assumed from a paper. */
    if (argc >= 3) {
        int n = 0;
        for (int i = 0; i < ctx->n_tensors; i++) {
            gguf_tensor_info *t = &ctx->tensors[i];
            if (strncmp(t->name, argv[2], strlen(argv[2])) != 0) continue;
            n++;
            printf("%-38s type=%-3d dims=[%lld", t->name, t->ggml_type, (long long) t->dims[0]);
            for (int d = 1; d < t->n_dims; d++) printf(",%lld", (long long) t->dims[d]);
            printf("]\n");
        }
        printf("-- %d tensor(s) with prefix '%s'\n", n, argv[2]);
        gguf_close(ctx);
        return n ? 0 : 77;
    }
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
