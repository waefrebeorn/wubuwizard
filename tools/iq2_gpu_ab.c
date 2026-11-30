/* iq2_gpu_ab.c -- one real IQ2_XXS tensor, CPU kernel versus GPU resident lane, same bytes.
 *
 * The f16 lane taught the lesson: a kernel can be exact in isolation and still fail end to end, and a lane can be
 * "correct" while computing a different arithmetic than the model. So this compares the two implementations on the
 * SAME quantised bytes, using the CPU kernel from gguf_reader.c as the reference (one owner, no second copy of the
 * dequantiser in the tool).
 *
 * usage: iq2_gpu_ab <model.gguf> <tensor-name> <lib.so> [rows]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <dlfcn.h>
#include <time.h>
#include "gguf_reader.h"

typedef int (*gpu_fn)(long long, const void *, unsigned long long, const float *, int, float *, int);

/* from gguf_reader.c -- the single owner of the IQ2_XXS CPU arithmetic */
extern float in2_dot_iq2_xxs_f32(const uint8_t *row, const float *x, int n_in);
extern float in2_dot_q6k_f32(const uint8_t *row, const float *x, int n_in);
extern float in2_dot_q8_0_f32(const uint8_t *row, const float *x, int n_in);

static float cpu_dot(const char *kind, const uint8_t *row, const float *x, int n_in)
{
    if (strcmp(kind, "q6k") == 0) return in2_dot_q6k_f32(row, x, n_in);
    if (strcmp(kind, "q8")  == 0) return in2_dot_q8_0_f32(row, x, n_in);
    return in2_dot_iq2_xxs_f32(row, x, n_in);
}

int main(int argc, char **argv)
{
    if (argc < 4) { fprintf(stderr, "usage: %s <model.gguf> <tensor> <lib.so> [rows]\n", argv[0]); return 2; }
    const int check = (argc > 4) ? atoi(argv[4]) : 24;
    const char *kind = (argc > 5) ? argv[5] : "iq2";
    const char *sym  = (argc > 6) ? argv[6] : "wubu_cuda_resident_iq2_matvec";

    gguf_ctx *ctx = gguf_open(argv[1]);
    if (!ctx) { fprintf(stderr, "cannot open %s\n", argv[1]); return 1; }
    gguf_buffer_data(ctx);

    gguf_tensor_info *t = NULL;
    for (int64_t i = 0; i < ctx->n_tensors; ++i)
        if (strstr(ctx->tensors[i].name, argv[2])) { t = &ctx->tensors[i]; break; }
    if (!t) { fprintf(stderr, "tensor %s not found\n", argv[2]); return 1; }

    const int64_t n_in = t->dims[0], n_out = t->dims[1];
    const size_t rb = gguf_raw_size(t->ggml_type, n_in);
    const int64_t nbytes = (int64_t)rb * n_out;
    /* The blob is already mapped: take the tensor's bytes in place, no second copy (a copy here would also mean the
     * GPU lane and the CPU reference could be reading different memory, which is exactly what this tool must exclude). */
    if (!ctx->data_blob) { fprintf(stderr, "no data blob\n"); return 1; }
    uint8_t *w = (uint8_t *)ctx->data_blob + (size_t)t->data_offset;

    printf("tensor %s  type=%d n_in=%lld n_out=%lld row_bytes=%zu total=%lld\n",
           t->name, (int)t->ggml_type, (long long)n_in, (long long)n_out, rb, (long long)nbytes);

    float *x = malloc((size_t)n_in * sizeof(float));
    for (int64_t i = 0; i < n_in; ++i) x[i] = sinf((float)i * 0.01f) + 0.25f * cosf((float)i * 0.017f);

    float *y_cpu = calloc((size_t)n_out, sizeof(float));
    float *y_gpu = calloc((size_t)n_out, sizeof(float));

    for (int64_t r = 0; r < check; ++r)
        y_cpu[r] = cpu_dot(kind, w + (size_t)r * rb, x, (int)n_in);

    void *h = dlopen(argv[3], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    gpu_fn fn = (gpu_fn)(size_t)dlsym(h, sym);
    if (!fn) { fprintf(stderr, "dlsym: %s\n", dlerror()); return 1; }

    const int rc = fn(0, w, (unsigned long long)nbytes, x, (int)n_in, y_gpu, (int)n_out);
    printf("  cpu=%s symbol=%s gpu rc=%d\n", kind, sym, rc);
    if (rc != 0) return 1;

    double worst = 0.0, scale = 0.0;
    for (int64_t r = 0; r < check; ++r) if (fabs((double)y_cpu[r]) > scale) scale = fabs((double)y_cpu[r]);
    if (scale <= 0) scale = 1.0;
    int bad = 0;
    for (int64_t r = 0; r < check; ++r) {
        const double den = fabs((double)y_cpu[r]) > 1e-9 ? fabs((double)y_cpu[r]) : scale;
        const double rel = fabs((double)y_cpu[r] - (double)y_gpu[r]) / den;
        if (rel > worst) worst = rel;
        if (rel > 1e-5) ++bad;
        if (r < 6) printf("  row %-4lld cpu %-16.8g gpu %-16.8g rel %.3e\n", (long long)r, y_cpu[r], y_gpu[r], rel);
    }
    /* Per-call cost in isolation: same tensor, same buffers, no engine around it. This is what the dispatch's
     * 396 us/call has to be compared against. */
    {
        struct timespec a, b;
        const int reps = 200;
        clock_gettime(CLOCK_MONOTONIC, &a);
        for (int i = 0; i < reps; ++i) fn(0, w, (unsigned long long)nbytes, x, (int)n_in, y_gpu, (int)n_out);
        clock_gettime(CLOCK_MONOTONIC, &b);
        const double us = ((double)(b.tv_sec - a.tv_sec) * 1e9 + (double)(b.tv_nsec - a.tv_nsec)) / 1e3 / reps;
        const double bytes = (double)nbytes;
        printf("  per-call %.1f us  (weights %.2f MB -> %.0f GB/s effective)\n", us, bytes / 1e6, bytes / (us * 1e3));
    }
    printf("  checked=%d bad(rel>1e-5)=%d worst_rel=%.3e   %s\n", check, bad, worst,
           worst < 1e-5 ? "GPU MATCHES CPU ARITHMETIC" : "DIVERGES");
    return 0;
}
