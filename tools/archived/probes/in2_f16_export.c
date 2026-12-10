/* in2_f16_export — materialise GGUF tensors as f16 sidecar files for the engine's resident f16 GPU lane.
 *
 * The lane (IN2_GPU_F16 in wubu_inkling2_fwd.c) scans IN2_F16_DIR for files named idxNNNN_<tensor>.f16, loads each
 * once and calls wubu_cuda_resident_f16_matvec so the weights stay resident on the card. Nothing in the tree produced
 * those files, which is why the lane could never be measured -- this is that missing producer.
 *
 * Conversion goes through wubu_f16_bits.h (integer-only, verified against hardware over 4M patterns). No second
 * converter lives here.
 *
 * usage: in2_f16_export <model.gguf> <out_dir> [max_tensors]
 *        in2_f16_export <model.gguf> --dry-run      (no writes: reports exact f16 size for ALL tensors)
 *        max_tensors limits the run (omitted = all dense tensors), useful for checking the layout before a full export.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <sys/stat.h>
#include "gguf_reader.h"
#include "wubu_f16_bits.h"

static int64_t n_elems_of(const gguf_tensor_info *t)
{
    int64_t n = 1;
    for (int d = 0; d < t->n_dims; ++d) n *= t->dims[d];
    return n;
}

/* The lane keys on idxNNNN_<name>.f16; keep the name filesystem-safe by replacing separators. */
static void safe_name(const char *in, char *out, size_t cap)
{
    size_t j = 0;
    for (size_t i = 0; in[i] && j + 1 < cap; ++i) {
        char c = in[i];
        out[j++] = (c == '/' || c == '\\' || c == ' ') ? '_' : c;
    }
    out[j] = '\0';
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: %s <model.gguf> <out_dir> [max_tensors]\n", argv[0]);
        return 2;
    }
    const char *gguf_path = argv[1];
    const char *out_dir   = argv[2];
    const int   dry       = (strcmp(out_dir, "--dry-run") == 0);
    const int   max_t     = (argc > 3) ? atoi(argv[3]) : -1;

    if (!dry) mkdir(out_dir, 0775);

    gguf_ctx *ctx = gguf_open(gguf_path);
    if (!ctx) { fprintf(stderr, "cannot open %s\n", gguf_path); return 1; }
    /* Map the data blob; gguf_read_tensor_f32 reads through it when present. */
    gguf_buffer_data(ctx);

    printf("tensors: %lld\n", (long long) ctx->n_tensors);

    int written = 0, skipped_exps = 0, failed = 0;
    int64_t total_elems = 0;
    for (int64_t i = 0; i < ctx->n_tensors; ++i) {
        if (max_t >= 0 && written >= max_t) break;
        gguf_tensor_info *t = &ctx->tensors[i];
        /* The resident GPU lane declines expert tensors, but the CPU slice path can serve them from a whole-tensor
         * sidecar at an element offset -- and they are the bulk of the FLOPs, so coverage without them is capped. */
        if (!dry && strstr(t->name, "exps") && !getenv("IN2_F16_EXPS")) { skipped_exps++; continue; }

        const int64_t ne = n_elems_of(t);
        if (ne <= 0) continue;
        if (dry) { total_elems += ne; written++; continue; }

        float *f32 = (float *) malloc((size_t) ne * sizeof(float));
        if (!f32) { fprintf(stderr, "oom for %s (%lld elems)\n", t->name, (long long) ne); failed++; continue; }

        if (gguf_read_tensor_f32(ctx, t, f32, ne) == 0) {   /* this API returns 0 on failure */
            fprintf(stderr, "read failed: %s\n", t->name);
            free(f32); failed++; continue;
        }

        uint16_t *h16 = (uint16_t *) malloc((size_t) ne * sizeof(uint16_t));
        if (!h16) { fprintf(stderr, "oom for %s\n", t->name); free(f32); failed++; continue; }
        for (int64_t k = 0; k < ne; ++k) {
            uint32_t bits;
            memcpy(&bits, &f32[k], 4);
            h16[k] = wubu_f16_bits_from_f32(bits);
        }
        free(f32);

        char nm[300], path[512];
        safe_name(t->name, nm, sizeof nm);
        snprintf(path, sizeof path, "%s/idx%04d_%s.f16", out_dir, (int) i, nm);

        FILE *f = fopen(path, "wb");
        if (!f) { fprintf(stderr, "cannot write %s\n", path); free(h16); failed++; continue; }
        /* Header first: the resident lane's reader (in2_f16_lookup) expects two int64 dimensions, then payload.
         * Writing bare f16 produced a directory the lane scanned and then rejected for every tensor, because
         * nb = d0*d1*2 never matched. dims[0] and the product of the rest reproduce ne exactly. */
        const int64_t hdr0 = t->n_dims > 0 ? t->dims[0] : ne;
        const int64_t hdr1 = (hdr0 > 0) ? (ne / hdr0) : 1;
        if (fwrite(&hdr0, sizeof hdr0, 1, f) != 1 || fwrite(&hdr1, sizeof hdr1, 1, f) != 1) {
            fprintf(stderr, "header write failed %s\n", path); fclose(f); free(h16); failed++; continue;
        }
        size_t w = fwrite(h16, sizeof(uint16_t), (size_t) ne, f);
        fclose(f);
        free(h16);

        if (w != (size_t) ne) { fprintf(stderr, "short write %s\n", path); failed++; continue; }
        written++;
        if (written <= 5 || (written % 100) == 0)
            printf("  wrote idx%04d_%s.f16  (%.1f MB, type %d)\n", (int) i, nm,
                   (double) ne * 2.0 / (1024.0 * 1024.0), t->ggml_type);
    }

    if (dry) {
        printf("DRY RUN: tensors=%lld elements=%lld (%.3f G params)\n",
               (long long) written, (long long) total_elems, (double) total_elems / 1e9);
        printf("         f16 size  = %.2f GiB  (2 bytes per element)\n", (double) total_elems * 2.0 / (1024.0*1024.0*1024.0));
        printf("         f32 size  = %.2f GiB\n", (double) total_elems * 4.0 / (1024.0*1024.0*1024.0));
        gguf_close(ctx);
        return 0;
    }
    gguf_close(ctx);
    printf("done: written=%d skipped_exps=%d failed=%d -> %s\n", written, skipped_exps, failed, out_dir);
    return failed ? 1 : 0;
}
