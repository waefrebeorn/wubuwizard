/* gguf_roles -- the anatomy of a GGUF, grouped by ROLE rather than listed by name.
 *
 * A model file for an architecture this tree has never seen fails somewhere deep in a runner with one missing role. This
 * answers the question first: which roles does the file actually carry, on how many layers, at what shape and type.
 * "blk.7.attn_q.weight" and "blk.19.attn_q.weight" are one role counted twice, so a 40-layer file prints ~30 lines
 * instead of 1,200 -- and a role nobody implemented (hc_*, gdn*, qsa*, an n-gram table) can be seen at a glance.
 *
 * Usage: gguf_roles <file.gguf> [--verbose]
 *        --verbose also prints every tensor name and its byte size.
 */
#include "gguf_reader.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXROLE 256

typedef struct {
    char     suffix[160];
    int      count;
    int      layers;              /* how many distinct layer indices carry it */
    int      last_layer;
    int      n_dims;
    int64_t  dims[4];
    int      type;
    int64_t  bytes_one;
} role_t;

static const char *tyname(int t) {
    switch (t) {
        case 0: return "F32";   case 1: return "F16";   case 2: return "Q4_0";  case 3: return "Q4_1";
        case 8: return "Q8_0";  case 12: return "Q4_K"; case 13: return "Q5_K"; case 14: return "Q6_K";
        case 15: return "Q8_K"; case 16: return "IQ2_XXS"; case 17: return "IQ2_XS"; case 19: return "IQ1_S";
        case 20: return "IQ4_NL"; case 21: return "IQ3_S"; case 22: return "IQ2_S"; case 23: return "IQ4_XS";
        case 29: return "IQ1_M"; case 30: return "BF16"; case 40: return "NVFP4"; case 42: return "Q2_0";
        default: return "?";
    }
}

/* "blk.17.attn_q.weight" -> suffix "attn_q.weight", layer 17. A name without the prefix is its own global role. */
static int split_name(const char *name, char *suffix, size_t cap, int *layer) {
    *layer = -1;
    if (strncmp(name, "blk.", 4) == 0) {
        char *end = NULL;
        const long l = strtol(name + 4, &end, 10);
        if (end && *end == '.') {
            *layer = (int) l;
            snprintf(suffix, cap, "%s", end + 1);
            return 1;
        }
    }
    snprintf(suffix, cap, "%s", name);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <file.gguf> [--verbose]\n", argv[0]); return 2; }
    const int verbose = (argc > 2 && strcmp(argv[2], "--verbose") == 0);

    gguf_ctx *ctx = gguf_open(argv[1]);
    if (!ctx) { fprintf(stderr, "FAIL: cannot open %s\n", argv[1]); return 1; }

    role_t roles[MAXROLE];
    int nroles = 0;
    int n_layer_max = -1;

    for (int64_t i = 0; i < ctx->n_tensors; ++i) {
        gguf_tensor_info *t = &ctx->tensors[i];
        char suffix[160];
        int layer = -1;
        split_name(t->name, suffix, sizeof suffix, &layer);
        if (layer > n_layer_max) n_layer_max = layer;

        int found = -1;
        for (int r = 0; r < nroles; ++r) if (strcmp(roles[r].suffix, suffix) == 0) { found = r; break; }
        if (found < 0) {
            if (nroles >= MAXROLE) continue;
            found = nroles++;
            memset(&roles[found], 0, sizeof roles[found]);
            snprintf(roles[found].suffix, sizeof roles[found].suffix, "%s", suffix);
            roles[found].last_layer = -1;
            roles[found].n_dims = t->n_dims;
            for (int d = 0; d < 4 && d < t->n_dims; ++d) roles[found].dims[d] = t->dims[d];
            roles[found].type = t->ggml_type;
            /* bytes of one tensor, from the format's owner -- never a block size written here */
            int64_t n = 1;
            for (int d = 0; d < t->n_dims && d < 4; ++d) n *= t->dims[d];
            roles[found].bytes_one = gguf_raw_size(t->ggml_type, n);
        }
        roles[found].count++;
        if (layer >= 0 && layer != roles[found].last_layer) { roles[found].layers++; roles[found].last_layer = layer; }
        if (verbose) {
            int64_t n = 1;
            for (int d = 0; d < t->n_dims && d < 4; ++d) n *= t->dims[d];
            printf("  T %-52s %-8s [", t->name, tyname(t->ggml_type));
            for (int d = 0; d < t->n_dims; ++d) printf("%s%lld", d ? "," : "", (long long) t->dims[d]);
            printf("] %lld B\n", (long long) gguf_raw_size(t->ggml_type, n));
        }
    }

    printf("== %s\n", argv[1]);
    printf("   tensors=%lld  roles=%d  layers=%d\n\n", (long long) ctx->n_tensors, nroles, n_layer_max + 1);
    printf("   %-40s %5s %6s  %-9s %s\n", "ROLE", "TENS", "LAYERS", "TYPE", "SHAPE");
    for (int r = 0; r < nroles; ++r) {
        printf("   %-40s %5d %6d  %-9s [", roles[r].suffix, roles[r].count, roles[r].layers, tyname(roles[r].type));
        for (int d = 0; d < roles[r].n_dims; ++d) printf("%s%lld", d ? "," : "", (long long) roles[r].dims[d]);
        printf("]\n");
    }
    gguf_close(ctx);
    return 0;
}
