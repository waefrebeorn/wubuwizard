/* f16_capacity -- which models fit in which hole.
 *
 * The question this answers, in the user's words: "how does this allow packing of all AI tensor models into the
 * f16 slot cards and CPU needs". Given any GGUF, report what it costs natively, what it would cost as f16, and
 * which device budgets it physically fits into -- then state the ratio that decides whether f16 is worth it at
 * all, because that ratio (native bits/weight vs 16) is the whole argument.
 *
 * Reads headers only: no dequantisation, no payload read, so it runs in a second on any model.
 *
 * usage: f16_capacity <model.gguf> [more.gguf ...]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "gguf_reader.h"

typedef struct { const char *name; double gib; } budget_t;

/* usable bytes, not marketed bytes: drivers, context, activation and fragmentation are real */
static const budget_t BUDGETS[] = {
    { "RTX 5050 laptop (8 GB, 90%)",      8.0 * 0.90 },
    { "RTX 4090 / 5090 (24 GB, 90%)",    24.0 * 0.90 },
    { "RTX 6000 / H100 (80 GB, 90%)",    80.0 * 0.90 },
    { "this host's RAM (93 GB, 80%)",    93.0 * 0.80 },
    { NULL, 0 }
};

static int64_t ne_of(const gguf_tensor_info *t)
{
    int64_t n = 1;
    for (int d = 0; d < t->n_dims; ++d) n *= t->dims[d];
    return n;
}

/* bits per weight as the file actually stores it: raw bytes * 8 / elements */
static double bpw_of(gguf_ctx *ctx, int64_t *elems_out)
{
    int64_t elems = 0, bytes = 0;
    for (int64_t i = 0; i < ctx->n_tensors; ++i) {
        const gguf_tensor_info *t = &ctx->tensors[i];
        elems += ne_of(t);
        const int64_t raw = gguf_raw_size(t->ggml_type, ne_of(t));
        bytes += raw > 0 ? raw : ne_of(t) * 4;
    }
    if (elems_out) *elems_out = elems;
    return elems ? 8.0 * (double) bytes / (double) elems : 0.0;
}

int main(int argc, char **argv)
{
    if (argc < 2) { fprintf(stderr, "usage: %s <model.gguf> [...]\n", argv[0]); return 2; }

    for (int a = 1; a < argc; ++a) {
        gguf_ctx *ctx = gguf_open(argv[a]);
        if (!ctx) { fprintf(stderr, "%s: cannot open\n", argv[a]); continue; }

        int64_t elems = 0;
        const double bpw = bpw_of(ctx, &elems);
        const double native_gib = bpw * (double) elems / 8.0 / (1024.0 * 1024.0 * 1024.0);
        const double f16_gib = 16.0 * (double) elems / 8.0 / (1024.0 * 1024.0 * 1024.0);
        const double f32_gib = 32.0 * (double) elems / 8.0 / (1024.0 * 1024.0 * 1024.0);

        printf("=== %s\n", argv[a]);
        printf("  tensors                 : %lld\n", (long long) ctx->n_tensors);
        printf("  parameters              : %.3f G  (%lld)\n", (double) elems / 1e9, (long long) elems);
        printf("  native size             : %.2f GiB   at %.2f bits/weight\n", native_gib, bpw);
        printf("  as f16                  : %.2f GiB   (%.2fx the native size)\n", f16_gib, f16_gib / native_gib);
        printf("  as f32                  : %.2f GiB   (%.2fx the native size)\n", f32_gib, f32_gib / native_gib);
        printf("  f16 vs f32              : %.2fx smaller\n", f32_gib / f16_gib);

        /* the decision, stated as the ratio rather than a recommendation */
        const double traffic = 16.0 / bpw;
        printf("  memory traffic, f16/naive: %.2fx  -- %s\n", traffic,
               traffic <= 1.05 ? "f16 costs nothing in traffic and saves the decode: use it"
               : traffic <= 2.0 ? "f16 costs up to 2x traffic to remove the decode: measure, it can go either way"
                                : "f16 costs far more traffic than the decode it removes: it will lose on a memory-bound path");

        printf("  fits in:\n");
        for (int b = 0; BUDGETS[b].name; ++b) {
            const char *nat = native_gib <= BUDGETS[b].gib ? "yes" : "no ";
            const char *f16 = f16_gib <= BUDGETS[b].gib ? "yes" : "no ";
            printf("    %-30s %5.1f GiB usable   native:%s   f16:%s\n", BUDGETS[b].name, BUDGETS[b].gib, nat, f16);
        }
        gguf_close(ctx);
        printf("\n");
    }
    return 0;
}
