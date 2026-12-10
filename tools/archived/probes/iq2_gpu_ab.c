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
extern float in2_dot_iq4_xs_f32(const uint8_t *row, const float *x, int n_in);
extern void dequantize_row_q2_0(const unsigned char *data, float *output, long n_elems);
extern float in2_dot_iq2s_f32(const uint8_t *row, const float *x, int n_in);

static float cpu_dot(const char *kind, const uint8_t *row, const float *x, int n_in)
{
    if (strcmp(kind, "q4k") == 0) return in2_dot_q4k_f32(row, x, n_in);
    if (strcmp(kind, "q5k") == 0) {
        /* No fused CPU dot exists for Q5_K either: dequantise, then dot in double. */
        float *r = (float *)malloc((size_t)n_in * sizeof(float));
        if (!r) return 0.0f;
        gguf_dequantize(row, 13, (int64_t)n_in, r);
        double t = 0.0;
        for (int k = 0; k < n_in; ++k) t += (double)r[k] * (double)x[k];
        free(r);
        return (float)t;
    }
    if (strcmp(kind, "q6k") == 0) return in2_dot_q6k_f32(row, x, n_in);
    if (strcmp(kind, "q8")  == 0) return in2_dot_q8_0_f32(row, x, n_in);
    if (strcmp(kind, "iq4") == 0) return in2_dot_iq4_xs_f32(row, x, n_in);
    if (strcmp(kind, "iq2s") == 0) return in2_dot_iq2s_f32(row, x, n_in);
    if (strcmp(kind, "q2") == 0) {
        /* No fused CPU dot exists for Q2_0: the reference is dequantise-then-dot in double. */
        float *r = (float *)malloc((size_t)n_in * sizeof(float));
        if (!r) return 0.0f;
        dequantize_row_q2_0(row, r, (long)n_in);
        double t = 0.0;
        for (int k = 0; k < n_in; ++k) t += (double)r[k] * (double)x[k];
        free(r);
        return (float)t;
    }
    return in2_dot_iq2_xxs_f32(row, x, n_in);
}


/* --1to1 sweep: every tensor the GPU lane can serve, verified against its CPU owner. This is the "is anything not 1:1"
 * pass -- it exists because a kernel that matches on one tensor is a sample, not a proof, and the lane dispatches by
 * ggml_type so a per-type check on ONE tensor says nothing about the other tensors of that type. */
static int sweep(gguf_ctx *ctx, void *h)
{
    struct { int ty; const char *sym; const char *kind; } map[] = {
        {  8, "wubu_cuda_resident_q8_matvec",  "q8"  },
        { 14, "wubu_cuda_resident_q6k_matvec", "q6k" },
        { 12, "wubu_cuda_resident_q4k_matvec", "q4k" },
        { 13, "wubu_cuda_resident_q5k_matvec", "q5k" },
        { 16, "wubu_cuda_resident_iq2_matvec", "iq2" },
        { 23, "wubu_cuda_resident_iq4xs_matvec", "iq4" },
        { 42, "wubu_cuda_resident_q2_matvec",    "q2"  },
        { 22, "wubu_cuda_resident_iq2s_matvec",  "iq2s"},
    };
    int checked = 0, failed = 0, skipped = 0;
    for (int64_t i = 0; i < ctx->n_tensors; ++i) {
        gguf_tensor_info *t = &ctx->tensors[i];
        const char *sym = NULL, *kind = NULL;
        for (int m = 0; m < 8; ++m) if (t->ggml_type == map[m].ty) { sym = map[m].sym; kind = map[m].kind; }
        if (!sym) { ++skipped; continue; }
        /* exps tensors are NOT skipped any more: the expert slabs are the majority of the model by weight and a sweep
         * that avoids them verifies the 14% and calls the rest done. Only expert 0's rows are checked, which is enough
         * to prove the block layout -- every expert uses the same one. */
        const int64_t n_in = t->dims[0], n_out = t->dims[1];
        if (n_out <= 0 || n_in <= 0) { ++skipped; continue; }
        const size_t rb = gguf_raw_size(t->ggml_type, n_in);
        if (rb == 0) { ++skipped; continue; }
        uint8_t *w = (uint8_t *)ctx->data_blob + (size_t)t->data_offset;

        float *x = malloc((size_t)n_in * sizeof(float));
        for (int64_t k = 0; k < n_in; ++k) x[k] = sinf((float)k * 0.01f) + 0.25f * cosf((float)k * 0.017f);
        const int rows = (n_out < 8) ? (int)n_out : 8;
        float *yc = calloc((size_t)n_out, sizeof(float));
        float *yg = calloc((size_t)n_out, sizeof(float));
        for (int r = 0; r < rows; ++r) yc[r] = cpu_dot(kind, w + (size_t)r * rb, x, (int)n_in);

        void *fnp = dlsym(h, sym);
        if (!fnp) { printf("MISSING %s\n", sym); ++failed; free(x); free(yc); free(yg); continue; }
        const int rc = ((gpu_fn)(size_t)fnp)((long long)t->data_offset, w,
                                             (unsigned long long)rb * (unsigned long long)n_out,
                                             x, (int)n_in, yg, (int)n_out);
        double worst = 0.0;
        if (rc == 0) {
            double scale = 1.0;
            for (int r = 0; r < rows; ++r) if (fabs((double)yc[r]) > scale) scale = fabs((double)yc[r]);
            /* Scale-relative, not row-relative: dividing by a near-zero reference row makes an absolute error of
             * 1e-7 read as "1e-2 relative" and manufactures failures. The honest question is whether the error is
             * small against the magnitude of the row being computed. */
            for (int r = 0; r < rows; ++r) {
                const double rel = fabs((double)yc[r] - (double)yg[r]) / scale;
                if (rel > worst) worst = rel;
            }
        }
        const int ok = (rc == 0 && worst < 1e-5);
        printf("%-6s %-42s ty=%-3d n=%-7lld %s rc=%d worst=%.3e\n",
               ok ? "1:1" : "DIFF", t->name, (int)t->ggml_type, (long long)n_out,
               ok ? "PASS" : "FAIL", rc, worst);
        ++checked; if (!ok) ++failed;
        free(x); free(yc); free(yg);
    }
    printf("\n=== 1:1 SWEEP: %d checked, %d not 1:1, %d skipped ===\n", checked, failed, skipped);
    return failed ? 1 : 0;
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

    if (strcmp(argv[2], "--1to1") == 0) {
        void *hh = dlopen(argv[3], RTLD_NOW);
        if (!hh) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
        return sweep(ctx, hh);
    }

    /* --multi: exercise the batched expert entry on its own, with n DISTINCT activations pointing at one slab. If n=1
     * matches and n>1 does not, the batch indexing is wrong; if every n matches, the fault is in the engine's wiring
     * (the act arena's layout), which is the hypothesis currently written next to the disabled hook. */
    if (strcmp(argv[2], "--multi") == 0) {
        if (argc < 6) { fprintf(stderr, "usage: %s <model> --multi <lib.so> <tensor> <n> [rows]\n", argv[0]); return 2; }
        void *hh = dlopen(argv[3], RTLD_NOW);
        if (!hh) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
        typedef int (*multi_sig)(int, const long long *, const void *const *, const unsigned long long *,
                                 const float *const *, int, float **, int);
        multi_sig fn = (multi_sig)dlsym(hh, "wubu_cuda_resident_q2_multi");
        if (!fn) { fprintf(stderr, "no wubu_cuda_resident_q2_multi in %s\n", argv[3]); return 1; }
        gguf_tensor_info *mt = NULL;
        for (int64_t i = 0; i < ctx->n_tensors; ++i)
            if (strstr(ctx->tensors[i].name, argv[4])) { mt = &ctx->tensors[i]; break; }
        if (!mt) { fprintf(stderr, "tensor %s not found\n", argv[4]); return 1; }
        const int n = atoi(argv[5]);
        const int rows = (argc > 6) ? atoi(argv[6]) : 8;
        const int64_t n_in = mt->dims[0], n_out = mt->dims[1];
        const size_t rb = gguf_raw_size(mt->ggml_type, n_in);
        uint8_t *w = (uint8_t *)ctx->data_blob + (size_t)mt->data_offset;
        printf("multi: %s type=%d n=%d n_in=%lld n_out=%lld row_bytes=%zu\n",
               mt->name, (int)mt->ggml_type, n, (long long)n_in, (long long)n_out, rb);
        float *acts = malloc((size_t)n * (size_t)n_in * sizeof(float));
        for (int k = 0; k < n; ++k)
            for (int64_t i = 0; i < n_in; ++i)
                acts[(size_t)k * n_in + i] = (1.0f + 0.5f * (float)k) *
                    (sinf((float)i * 0.01f + (float)k) + 0.25f * cosf((float)i * 0.017f));
        const float *xs[64]; float *ys[64]; long long ids[64]; const void *ws[64]; unsigned long long wb[64];
        if (n > 64) { fprintf(stderr, "n too large\n"); return 2; }
        float *yg = calloc((size_t)n * (size_t)n_out, sizeof(float));
        for (int k = 0; k < n; ++k) {
            /* MULTI_SLABS=1: each k gets a DIFFERENT expert slab and its own id, which is what the engine does. Every
             * previous run gave all k the same slab, so multi-slab residency (eight distinct iq2_slot_get calls before
             * one launch loop) was never exercised. */
            if (getenv("MULTI_SLABS")) {
                ws[k] = w + (size_t)k * rb * (size_t)n_out;
                ids[k] = 100 + k;
            } else {
                ids[k] = 1; ws[k] = w;
            }
            wb[k] = (unsigned long long)rb * (unsigned long long)n_out;
            /* The engine passes the SAME activation for every expert of one token, while this probe has always used
             * distinct ones. If the kernel keys its upload on xs[0], only the distinct-activation case would work --
             * and that alone would explain the NaN in the engine. MULTI_SAME=1 exercises the engine's pattern. */
            xs[k] = getenv("MULTI_SAME") ? acts : (acts + (size_t)k * n_in);
            ys[k] = yg + (size_t)k * n_out;
        }
        const int rc = fn(n, ids, ws, wb, xs, (int)n_in, ys, (int)n_out);
        printf("multi rc=%d\n", rc);
        if (rc != 0) return 1;
        int bad = 0;
        for (int k = 0; k < n; ++k) {
            double worst = 0.0;
            for (int r = 0; r < rows; ++r) {
                const uint8_t *wrow = (const uint8_t *)ws[k] + (size_t)r * rb;
                const double c = cpu_dot("q2", wrow, xs[k], (int)n_in);
                const double g = ys[k][r];
                const double rel = fabs(c - g) / (fabs(c) > 1e-9 ? fabs(c) : 1.0);
                if (rel > worst) worst = rel;
            }
            printf("  k=%d worst_rel=%.3e %s\n", k, worst, worst < 1e-5 ? "MATCH" : "BAD");
            if (!(worst < 1e-5)) ++bad;
        }
        printf("=== multi: n=%d bad=%d\n", n, bad);
        return bad ? 1 : 0;
    }

    /* --defer: the fork/join question, measured on its own. N independent projections, issued (a) one synchronised
     * call each -- what the engine does today -- and (b) N submits plus ONE join. Same inputs, same kernels, so any
     * difference is submission shape and nothing else. */
    if (strcmp(argv[2], "--defer") == 0) {
        if (argc < 7) { fprintf(stderr, "usage: %s <model> --defer <lib> <tensor> <n> <kind> <sym>\n", argv[0]); return 2; }
        void *hh = dlopen(argv[3], RTLD_NOW);
        if (!hh) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
        typedef int (*one_sig)(long long, const void *, unsigned long long, const float *, int, float *, int);
        typedef int (*sub_sig)(int, long long, const void *, unsigned long long, const float *, int, float *, int);
        typedef int (*join_sig)(void);
        one_sig one = (one_sig)dlsym(hh, (argc > 7) ? argv[7] : argv[6]);
        sub_sig sub = (sub_sig)dlsym(hh, "wubu_cuda_lane_submit");
        join_sig join = (join_sig)dlsym(hh, "wubu_cuda_lane_join");
        if (!one || !sub || !join) { fprintf(stderr, "missing symbol (one=%p sub=%p join=%p)\n", (void*)one, (void*)sub, (void*)join); return 1; }
        gguf_tensor_info *mt = NULL;
        for (int64_t i = 0; i < ctx->n_tensors; ++i)
            if (strstr(ctx->tensors[i].name, argv[4])) { mt = &ctx->tensors[i]; break; }
        if (!mt) { fprintf(stderr, "tensor %s not found\n", argv[4]); return 1; }
        const int n = atoi(argv[5]);
        const int64_t n_in = mt->dims[0], n_out = mt->dims[1];
        const size_t rb = gguf_raw_size(mt->ggml_type, n_in);
        const unsigned long long wb = (unsigned long long)rb * (unsigned long long)n_out;
        uint8_t *w = (uint8_t *)ctx->data_blob + (size_t)mt->data_offset;
        printf("defer: %s ty=%d n=%d n_in=%lld n_out=%lld\n", mt->name, (int)mt->ggml_type, n,
               (long long)n_in, (long long)n_out);
        if (n > 32) { fprintf(stderr, "n too large\n"); return 2; }
        float *acts = malloc((size_t)n * (size_t)n_in * sizeof(float));
        float *y1 = calloc((size_t)n * (size_t)n_out, sizeof(float));
        float *y2 = calloc((size_t)n * (size_t)n_out, sizeof(float));
        for (int k = 0; k < n; ++k)
            for (int64_t i = 0; i < n_in; ++i)
                acts[(size_t)k * n_in + i] = (1.0f + 0.25f * (float)k) * sinf((float)i * 0.01f + (float)k);
        const int ty = (int)mt->ggml_type;
        struct timespec a, b;
        /* warm both paths once */
        for (int k = 0; k < n; ++k) (void)one(1, w, wb, acts + (size_t)k * n_in, (int)n_in, y1 + (size_t)k * n_out, (int)n_out);
        clock_gettime(CLOCK_MONOTONIC, &a);
        for (int rep = 0; rep < 3; ++rep)
            for (int k = 0; k < n; ++k) (void)one(1, w, wb, acts + (size_t)k * n_in, (int)n_in, y1 + (size_t)k * n_out, (int)n_out);
        clock_gettime(CLOCK_MONOTONIC, &b);
        const double seq_ms = 1e3 * ((double)(b.tv_sec - a.tv_sec) + 1e-9 * (double)(b.tv_nsec - a.tv_nsec)) / 3.0;
        clock_gettime(CLOCK_MONOTONIC, &a);
        for (int rep = 0; rep < 3; ++rep) {
            for (int k = 0; k < n; ++k) {
                const int rc = sub(ty, 1, w, wb, acts + (size_t)k * n_in, (int)n_in, y2 + (size_t)k * n_out, (int)n_out);
                if (rc != 0) { fprintf(stderr, "submit rc=%d at k=%d\n", rc, k); return 1; }
            }
            (void)join();
        }
        clock_gettime(CLOCK_MONOTONIC, &b);
        const double def_ms = 1e3 * ((double)(b.tv_sec - a.tv_sec) + 1e-9 * (double)(b.tv_nsec - a.tv_nsec)) / 3.0;
        int bad = 0;
        for (int k = 0; k < n; ++k)
            for (int64_t r = 0; r < n_out && r < 64; ++r) {
                const double u = y1[(size_t)k * n_out + r], v = y2[(size_t)k * n_out + r];
                if (!(fabs(u - v) <= 1e-6 * (fabs(u) > 1.0 ? fabs(u) : 1.0))) { ++bad; }
            }
        printf("  sequential %8.3f ms (%6.1f us/call)\n", seq_ms, 1000.0 * seq_ms / n);
        printf("  submit+join%8.3f ms (%6.1f us/call)  speedup %.2fx  mismatches %d\n",
               def_ms, 1000.0 * def_ms / n, seq_ms / (def_ms > 0 ? def_ms : 1e-9), bad);
        return 0;
    }

    /* --nt: does reading the weight ONCE for nt activations match reading it nt times, and what does it buy? */
    if (strcmp(argv[2], "--nt") == 0) {
        if (argc < 7) { fprintf(stderr, "usage: %s <model> --nt <lib> <tensor> <n> <sym_single> <sym_nt>\n", argv[0]); return 2; }
        void *hh = dlopen(argv[3], RTLD_NOW);
        if (!hh) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
        typedef int (*one_sig)(long long, const void *, unsigned long long, const float *, int, float *, int);
        typedef int (*nt_sig)(long long, const void *, unsigned long long, const float *, int, int, float *, int);
        one_sig one = (one_sig)dlsym(hh, argv[6]);
        nt_sig  ntf = (nt_sig)dlsym(hh, argv[7]);
        if (!one || !ntf) { fprintf(stderr, "missing symbol\n"); return 1; }
        gguf_tensor_info *mt = NULL;
        for (int64_t i = 0; i < ctx->n_tensors; ++i)
            if (strstr(ctx->tensors[i].name, argv[4])) { mt = &ctx->tensors[i]; break; }
        if (!mt) { fprintf(stderr, "tensor %s not found\n", argv[4]); return 1; }
        const int n = atoi(argv[5]);
        const int64_t n_in = mt->dims[0], n_out = mt->dims[1];
        const size_t rb = gguf_raw_size(mt->ggml_type, n_in);
        const unsigned long long wb = (unsigned long long)rb * (unsigned long long)n_out;
        uint8_t *w = (uint8_t *)ctx->data_blob + (size_t)mt->data_offset;
        printf("nt: %s ty=%d n=%d n_in=%lld n_out=%lld\n", mt->name, (int)mt->ggml_type, n,
               (long long)n_in, (long long)n_out);
        if (n > 8) { fprintf(stderr, "n>8\n"); return 2; }
        float *acts = malloc((size_t)n * (size_t)n_in * sizeof(float));
        float *y1 = calloc((size_t)n * (size_t)n_out, sizeof(float));
        float *y2 = calloc((size_t)n * (size_t)n_out, sizeof(float));
        for (int k = 0; k < n; ++k)
            for (int64_t i = 0; i < n_in; ++i)
                acts[(size_t)k * n_in + i] = (1.0f + 0.25f * (float)k) * sinf((float)i * 0.01f + (float)k);
        struct timespec a, b;
        for (int k = 0; k < n; ++k) (void)one(1, w, wb, acts + (size_t)k * n_in, (int)n_in, y1 + (size_t)k * n_out, (int)n_out);
        clock_gettime(CLOCK_MONOTONIC, &a);
        for (int rep = 0; rep < 3; ++rep)
            for (int k = 0; k < n; ++k)
                (void)one(1, w, wb, acts + (size_t)k * n_in, (int)n_in, y1 + (size_t)k * n_out, (int)n_out);
        clock_gettime(CLOCK_MONOTONIC, &b);
        const double one_ms = 1e3 * ((double)(b.tv_sec - a.tv_sec) + 1e-9 * (double)(b.tv_nsec - a.tv_nsec)) / 3.0;
        clock_gettime(CLOCK_MONOTONIC, &a);
        int ntrc = 0;
        for (int rep = 0; rep < 3; ++rep) ntrc = ntf(1, w, wb, acts, n, (int)n_in, y2, (int)n_out);
        if (ntrc != 0) { fprintf(stderr, "nt call rc=%d -- results below are from an untouched buffer\n", ntrc); }
        clock_gettime(CLOCK_MONOTONIC, &b);
        const double nt_ms = 1e3 * ((double)(b.tv_sec - a.tv_sec) + 1e-9 * (double)(b.tv_nsec - a.tv_nsec)) / 3.0;
        int bad = 0, exact = 1;
        double worst = 0.0;
        for (size_t i = 0; i < (size_t)n * (size_t)n_out; ++i) {
            const double u = y1[i], v = y2[i];
            if (u != v) exact = 0;
            const double rel = fabs(u - v) / (fabs(u) > 1.0 ? fabs(u) : 1.0);
            if (rel > worst) worst = rel;
            if (rel > 1e-5) ++bad;
        }
        printf("  per-token  %8.3f ms (%6.1f us/token)\n", one_ms, 1000.0 * one_ms / n);
        printf("  nt-aware   %8.3f ms (%6.1f us/token)  speedup %.2fx\n", nt_ms, 1000.0 * nt_ms / n, one_ms / (nt_ms > 0 ? nt_ms : 1e-9));
        printf("  bit-identical %s  worst_rel %.3e  over_tol %d\n", exact ? "YES" : "no", worst, bad);
        return 0;
    }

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
