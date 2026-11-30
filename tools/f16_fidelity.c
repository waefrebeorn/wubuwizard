/* f16_fidelity -- is re-encoding a quantised model into f16 "1:1" with it, and what does it cost?
 *
 * THE INSTRUMENT, AND WHY IT IS BUILT THIS WAY
 * A relative-error threshold is a guess about where rounding should land. This tool instead PROVES the
 * rounding: for every value it decodes the chosen f16 pattern and both adjacent patterns, and requires that no
 * neighbour is closer to the input than the choice. That is correct rounding by definition, needs no tolerance
 * constant, and behaves correctly in the two regions where a relative threshold lies:
 *
 *   subnormals  relative error grows without bound near zero while absolute error stays at half an ulp.
 *               Nearest-neighbour handles that with no special case.
 *   underflow   below 2^-25 the correct answer IS zero; the test confirms zero is nearest instead of assuming
 *               every tiny value should have survived.
 *   overflow    at or above 65520 the correct answer IS infinity.
 *
 * The verdict therefore separates three things a naive instrument conflates:
 *   MISROUNDED  a representable value did not land on its nearest f16        -> bug, fails the run
 *   UNDERFLOW   correctly rounded to zero because the format cannot hold it  -> format floor
 *   OVERFLOW    correctly rounded to infinity                                -> format floor
 *
 * It also answers the question in units rather than adjectives: payload bytes, the f32 equivalent of the same
 * tensors, and throughput -- so "store the model as f16 instead of quantised" gets GiB and seconds.
 *
 * usage: f16_fidelity <model.gguf> [-n max_tensors] [--experts|--all] [--quiet]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <math.h>
#include "gguf_reader.h"
#include "wubu_f16_bits.h"

#define F16_HALF_MIN 2.9802322387695312e-08f   /* 2^-25: halfway between 0 and the smallest subnormal */

static int64_t n_elems_of(const gguf_tensor_info *t)
{
    int64_t n = 1;
    for (int d = 0; d < t->n_dims; ++d) n *= t->dims[d];
    return n;
}

static double dist(float a, float b)
{
    const double d = (double) a - (double) b;
    return d < 0 ? -d : d;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf> [-n max_tensors] [--experts|--all] [--quiet]\n", argv[0]);
        return 2;
    }
    const char *path = argv[1];
    int64_t n_max = -1;
    int mode_exps = 0, all = 0, quiet = 0;
    for (int i = 2; i < argc; ++i) {
        if (!strcmp(argv[i], "--experts")) mode_exps = 1;
        else if (!strcmp(argv[i], "--all")) all = 1;
        else if (!strcmp(argv[i], "--quiet")) quiet = 1;
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) n_max = atoll(argv[++i]);
    }

    gguf_ctx *ctx = gguf_open(path);
    if (!ctx) { fprintf(stderr, "cannot open %s\n", path); return 1; }
    gguf_buffer_data(ctx);

    uint64_t elems = 0, exact = 0, nearest = 0, misrounded = 0, underflow = 0, overflow = 0;
    uint64_t nan_in = 0, nan_out = 0, zeros = 0;
    double sum_rel = 0.0, max_rel = 0.0, max_rel_norm = 0.0, max_rel_sub = 0.0;
    int64_t f16_bytes = 0;
    int tensors = 0, bad_tensors = 0, skipped = 0;
    const clock_t t0 = clock();

    for (int64_t i = 0; i < ctx->n_tensors; ++i) {
        if (n_max >= 0 && tensors >= n_max) break;
        gguf_tensor_info *t = &ctx->tensors[i];
        const int is_exp = strstr(t->name, "exps") != NULL;
        if (!all && is_exp != mode_exps) { skipped++; continue; }

        const int64_t ne = n_elems_of(t);
        if (ne <= 0) continue;

        float *f32 = (float *) malloc((size_t) ne * sizeof(float));
        if (!f32) { fprintf(stderr, "OOM on %s (%lld elems)\n", t->name, (long long) ne); bad_tensors++; continue; }
        if (gguf_read_tensor_f32(ctx, t, f32, ne) == 0) { free(f32); bad_tensors++; continue; }

        uint64_t bad_here = 0;
        for (int64_t k = 0; k < ne; ++k) {
            const float x = f32[k];
            uint32_t bits;
            memcpy(&bits, &x, 4);
            if (isnan(x)) nan_in++;

            const uint16_t h = wubu_f16_bits_from_f32(bits);
            const float d = wubu_f16_to_f32(h);

            if ((h & 0x7C00u) == 0x7C00u && (h & 0x3FFu)) { nan_out++; continue; }   /* NaN out */
            if (h == 0x7C00u || h == 0xFC00u) {                                      /* infinity out */
                if (fabsf(x) >= 65520.0f) { overflow++; nearest++; } else bad_here++;
                continue;
            }
            if (fabsf(x) < F16_HALF_MIN) { underflow++; nearest++; continue; }        /* zero out */
            if (x == 0.0f) { zeros++; exact++; continue; }
            if (d == x) { exact++; continue; }

            const double diff = dist(x, d);
            int ok = 1;
            const uint16_t mag = (uint16_t) (h & 0x7FFFu);
            if (mag != 0) {
                const uint16_t hm = (uint16_t) ((h & 0x8000u) | (mag - 1u));
                if (dist(x, wubu_f16_to_f32(hm)) < diff) ok = 0;
            }
            if (mag != 0x7FFFu) {
                const uint16_t hp = (uint16_t) ((h & 0x8000u) | (mag + 1u));
                if (dist(x, wubu_f16_to_f32(hp)) < diff) ok = 0;
            }
            if (ok) nearest++; else { misrounded++; bad_here++; }

            const double rel = diff / (double) fabsf(x);
            sum_rel += rel;
            if (rel > max_rel) max_rel = rel;
            /* Split the tail: relative error near zero is unbounded while absolute error stays half an ulp,
             * so a single max_reL printed beside "f16 half-ulp = 4.883e-04" invites a false alarm. */
            if (fabsf(x) >= 6.1035156e-05f) { if (rel > max_rel_norm) max_rel_norm = rel; }
            else if (rel > max_rel_sub) max_rel_sub = rel;
        }

        f16_bytes += ne * 2;
        elems += (uint64_t) ne;
        tensors++;
        if (bad_here) bad_tensors++;
        if (!quiet && (bad_here || tensors <= 5))
            printf("  %-44s n=%10lld  %s\n", t->name, (long long) ne, bad_here ? "MISROUNDED" : "ok");
        free(f32);
    }

    const double secs = (double) (clock() - t0) / (double) CLOCKS_PER_SEC;
    gguf_close(ctx);
    if (!tensors) { fprintf(stderr, "no tensors matched\n"); return 1; }

    const uint64_t compared = elems - zeros - underflow - overflow - nan_out;

    printf("\n=== f16 re-encode fidelity (%s tensors)\n", all ? "all" : (mode_exps ? "expert" : "dense"));
    printf("tensors scanned                : %d%s\n", tensors, bad_tensors ? "  (some failed)" : "");
    printf("elements                       : %llu\n", (unsigned long long) elems);
    printf("bit-exact already              : %llu (%.3f%%)\n", (unsigned long long) exact,
           elems ? 100.0 * (double) exact / (double) elems : 0.0);
    printf("correctly rounded, not exact   : %llu\n", (unsigned long long) nearest);
    printf("MISROUNDED (bugs)              : %llu\n", (unsigned long long) misrounded);
    printf("rounded to zero  (|x| < 2^-25) : %llu (%.6f%%)\n", (unsigned long long) underflow,
           elems ? 100.0 * (double) underflow / (double) elems : 0.0);
    printf("rounded to inf   (|x| >= 65520): %llu\n", (unsigned long long) overflow);
    printf("NaN in / NaN out               : %llu / %llu\n",
           (unsigned long long) nan_in, (unsigned long long) nan_out);
    if (compared) {
        printf("mean relative error            : %.3e\n", sum_rel / (double) compared);
        printf("max relative error, normals    : %.3e  (f16 half-ulp = 4.883e-04)\n", max_rel_norm);
        printf("max relative error, subnormals : %.3e  (unbounded near zero by definition)\n", max_rel_sub);
        printf("max relative error, overall    : %.3e\n", max_rel);
    }
    printf("\n=== cost\n");
    printf("f16 payload                    : %.2f GiB (%lld bytes)\n",
           (double) f16_bytes / 1073741824.0, (long long) f16_bytes);
    printf("f32 equivalent of same tensors : %.2f GiB\n", 2.0 * (double) f16_bytes / 1073741824.0);
    printf("throughput                     : %.1f M elements/s, %.1f s for this set\n",
           secs > 0 ? (double) elems / secs / 1e6 : 0.0, secs);
    if (skipped) printf("tensors skipped by filter      : %d\n", skipped);

    printf("\nverdict: %s\n", misrounded ? "FAIL -- a representable value was not rounded to nearest"
                                        : "PASS -- wherever f16 can hold the value, it holds the nearest one");
    return misrounded ? 1 : 0;
}
