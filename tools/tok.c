/* tok -- id<->text for the model's own vocabulary, so this engine and the reference oracle speak the same language.
 *
 * The oracle harness had a format gap: llama-simple prints TEXT, this engine prints TOKEN IDS, and there was no way to convert either
 * way without a detokeniser -- which meant "the two agree" could only be claimed for the text span the reference happened to cover.
 *
 * This reuses the tree's existing GGUF tokeniser (include/wubu_tokenizer.h) instead of writing a second vocabulary reader.
 *
 *   ./tools/tok dec <gguf> 371 151451 149879          -> text of those ids
 *   ./tools/tok enc <gguf> "The capital of Kazakhstan" -> ids, space separated
 *
 * With both directions present, the oracle run becomes exact: encode once, feed the SAME ids to both engines, decode both results.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "wubu_tokenizer.h"
#include "wubu_wall.h"

/* The telemetry globals wubu_iq_c11.c expects to exist in the final link (the same shim every bench in this tree needs). */
double in2_ty_sec[256]; long in2_ty_calls[256]; int in2_ty_par = 0; int in2_ty_depth = 0;
double in2_hires_now(void) { return wubu_wall_now(); }

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr,
                "usage: %s dec <gguf> <id> [id ...]\n"
                "       %s enc <gguf> <text>\n", argv[0], argv[0]);
        return 2;
    }
    const int decoding = strcmp(argv[1], "dec") == 0;
    wubu_tokenizer_t tok;
    if (!wubu_tokenizer_init_from_gguf(&tok, argv[2])) {
        fprintf(stderr, "tok: cannot read a vocabulary from %s\n", argv[2]);
        return 3;
    }

    int rc = 0;
    if (decoding) {
        int ids[8192], n = 0;
        for (int i = 3; i < argc && n < 8192; ++i) ids[n++] = atoi(argv[i]);
        char *out = (char *) malloc(1 << 20);
        if (!out) { wubu_tokenizer_free(&tok); return 4; }
        const int m = wubu_tokenizer_decode(&tok, ids, n, out, 1 << 20);
        if (m < 0) { fprintf(stderr, "tok: decode failed (%d)\n", m); rc = 5; }
        else { fwrite(out, 1, (size_t) m, stdout); fputc('\n', stdout); }
        free(out);
    } else {
        int *ids = (int *) malloc(sizeof(int) * 8192);
        if (!ids) { wubu_tokenizer_free(&tok); return 4; }
        const int n = wubu_tokenizer_encode(&tok, argv[3], ids, 8192);
        if (n < 0) { fprintf(stderr, "tok: encode failed (%d)\n", n); rc = 5; }
        else for (int i = 0; i < n; ++i) printf("%d%c", ids[i], i + 1 == n ? '\n' : ' ');
        free(ids);
    }
    wubu_tokenizer_free(&tok);
    return rc;
}
