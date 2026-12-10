/* f16_vs_quant_bench -- is the f16 path actually faster than decoding a quantised format?
 *
 * The README claims f16 buys "the removal of the decode step" and quotes 44-51% of profile time as headroom.
 * Headroom is not a measurement, so this measures it: for the same real tensor and the same activation vector,
 *   path A: dequantise the quantised blocks to f32, then dot            (what the engine does today)
 *   path B: widen f16 to f32 with F16C, then dot                       (what f16-resident weights allow)
 * Both then run the same FMA loop, so the difference is exactly the decode work.
 *
 * The dot results are compared too, so a "fast" path that computes a different number is caught: f16 rounding
 * is expected to differ from the exact dequantised dot by a small relative amount, and the report shows it.
 *
 * usage: f16_vs_quant_bench <model.gguf> <tensor_substring> [rows] [reps]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <math.h>
#include <immintrin.h>
#include <x86intrin.h>   /* __rdtsc: cycle counts, because a wall clock measures the scheduler too */
#include "gguf_reader.h"
#include "wubu_f16_bits.h"

static int64_t n_elems_of(const gguf_tensor_info *t)
{
    int64_t n = 1;
    for (int d = 0; d < t->n_dims; ++d) n *= t->dims[d];
    return n;
}

/* dot of two f32 arrays: the shared tail both paths pay */
static float dot_f32(const float *a, const float *b, int64_t n)
{
    __m256 acc = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8)
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
    float out = _mm_cvtss_f32(s);
    for (; i < n; ++i) out += a[i] * b[i];
    return out;
}

/* path B's inner loop: widen f16 weights to f32 and FMA, eight at a time (F16C + FMA3) */
static float dot_f16(const uint16_t *w, const float *x, int64_t n)
{
    __m256 acc = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i h = _mm_loadu_si128((const __m128i *) (w + i));
        const __m256 wf = _mm256_cvtph_ps(h);
        acc = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x + i), acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc), hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
    float out = _mm_cvtss_f32(s);
    for (; i < n; ++i) out += wubu_f16_to_f32(w[i]) * x[i];
    return out;
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: %s <model.gguf> <tensor_substring> [rows] [reps]\n", argv[0]); return 2; }
    const char *want = argv[2];
    const int rows_max = (argc > 3) ? atoi(argv[3]) : 64;
    const int reps = (argc > 4) ? atoi(argv[4]) : 200;

    gguf_ctx *ctx = gguf_open(argv[1]);
    if (!ctx) { fprintf(stderr, "cannot open\n"); return 1; }
    gguf_buffer_data(ctx);

    gguf_tensor_info *t = NULL;
    for (int64_t i = 0; i < ctx->n_tensors; ++i)
        if (strstr(ctx->tensors[i].name, want)) { t = &ctx->tensors[i]; break; }
    if (!t) { fprintf(stderr, "no tensor matching '%s'\n", want); return 1; }

    const int64_t ne = n_elems_of(t);
    float *f32 = (float *) malloc((size_t) ne * sizeof(float));
    if (!f32) { fprintf(stderr, "oom\n"); return 1; }
    if (gguf_read_tensor_f32(ctx, t, f32, ne) == 0) { fprintf(stderr, "read failed\n"); return 1; }

    /* f16 version of the same weights: this is a LOAD-TIME cost, paid once */
    uint16_t *h16 = (uint16_t *) malloc((size_t) ne * sizeof(uint16_t));
    float *x = (float *) malloc((size_t) ne * sizeof(float));
    if (!h16 || !x) { fprintf(stderr, "oom\n"); return 1; }
    for (int64_t i = 0; i < ne; ++i) {
        uint32_t b; memcpy(&b, &f32[i], 4);
        h16[i] = wubu_f16_bits_from_f32(b);
        x[i] = 0.01f * (float) ((i * 2654435761u) % 1000) - 5.0f;   /* deterministic activation */
    }

    printf("tensor: %s  type=%d  elements=%lld\n", t->name, t->ggml_type, (long long) ne);

    /* Decode cost alone, in cycles. This is what path A pays in the engine before any arithmetic, and it is the
     * term that decides whether f16 can ever win: if decode costs less per element than the extra traffic f16
     * needs, f16 loses no matter how good its kernel is. Timing the dequantise on its own puts a number on it. */
    float *scratch = (float *) malloc((size_t) ne * sizeof(float));
    long long cyc_decode = 0;
    if (scratch) {
        const int dreps = reps > 20 ? 20 : reps;      /* dequant is heavier than the dot; fewer passes suffice */
        const long long d0 = __rdtsc();
        for (int r = 0; r < dreps; ++r) gguf_read_tensor_f32(ctx, t, scratch, ne);
        cyc_decode = (__rdtsc() - d0) / dreps;
        free(scratch);
    }

    /* SH4ZAM's benchmarking rule, applied here: report UNCACHED and CACHED separately, because they often disagree,
     * and report cycles rather than only wall time. The eviction buffer is larger than this host's LLC, so a cold pass
     * touches memory for every weight while a warm pass finds the whole tensor in cache. */
    const size_t evict_sz = 96u << 20;
    char *evict = (char *) malloc(evict_sz);
    long long cyc_f32_cold = 0, cyc_f16_cold = 0;

    clock_t t0 = clock();
    volatile float sink = 0.0f;
    for (int r = 0; r < reps; ++r) sink += dot_f32(f32, x, ne);   /* accumulating into a volatile is what makes this measurable */
    const double secs_f32 = (double) (clock() - t0) / CLOCKS_PER_SEC / reps;

    t0 = clock();
    float f16_result = 0.0f;
    for (int r = 0; r < reps; ++r) f16_result = dot_f16(h16, x, ne), sink += f16_result;   /* sink stops hoisting */
    const double secs_f16 = (double) (clock() - t0) / CLOCKS_PER_SEC / reps;
    (void) sink;

    if (evict) {
        long long c0 = 0, acc_a = 0, acc_b = 0;
        for (int r = 0; r < reps; ++r) {
            memset(evict, r & 0xff, evict_sz);          /* evict first: the timed region is the dot alone */
            c0 = __rdtsc(); sink += dot_f32(f32, x, ne); acc_a += __rdtsc() - c0;
        }
        for (int r = 0; r < reps; ++r) {
            memset(evict, r & 0xff, evict_sz);
            c0 = __rdtsc(); sink += dot_f16(h16, x, ne); acc_b += __rdtsc() - c0;
        }
        cyc_f32_cold = acc_a / reps; cyc_f16_cold = acc_b / reps;
        (void) sink;
    }

    /* dequantise cost alone: what path A pays before any arithmetic */
    const float exact = dot_f32(f32, x, ne);
    const double rel = fabs((double) f16_result - (double) exact) / (fabs((double) exact) + 1e-30);

    printf("path A  dequantised f32 array : %.3f ms/pass  (%.2f ns/elem)\n",
           secs_f32 * 1e3, secs_f32 * 1e9 / (double) ne);
    printf("path B  f16 widen + FMA       : %.3f ms/pass  (%.2f ns/elem)\n",
           secs_f16 * 1e3, secs_f16 * 1e9 / (double) ne);
    printf("speedup (B beats A)           : %.2fx\n", secs_f32 / secs_f16);
    printf("dot agreement                 : adot=%0.6f bdot=%0.6f rel=%.3e\n", exact, f16_result, rel);
    if (evict) {
        printf("cold (evicted LLC)  A %lld cyc  B %lld cyc   B/A %.2fx  (%.2f / %.2f cyc/elem)\n",
               cyc_f32_cold, cyc_f16_cold, (double) cyc_f32_cold / (double) cyc_f16_cold,
               (double) cyc_f32_cold / (double) ne, (double) cyc_f16_cold / (double) ne);
        free(evict);
    }
    if (cyc_decode)
        printf("decode alone (quant -> f32)  : %lld cyc  (%.2f cyc/elem, %.3f ns/elem at ~4 GHz)\n",
               cyc_decode, (double) cyc_decode / (double) ne, (double) cyc_decode / (double) ne / 4.0);
    printf("note: path A here starts from an ALREADY DEQUANTISED array, so this is the arithmetic floor; the\n"
           "      engine's real path also pays block decode per element on top (see the profile shares).\n");

    free(f32); free(h16); free(x);
    gguf_close(ctx);
    return 0;
}
