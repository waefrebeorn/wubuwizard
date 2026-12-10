/* f16 weight materialisation -- see include/wubu_inkling2_w16.h for why this exists and where it does not help. */
#include "wubu_inkling2_w16.h"
#include "wubu_f16_bits.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

/* The dequant cache owner; f16 staging asks it for the f32 copy once and throws that copy away. */
float *in2_tensor_to_f32(gguf_ctx *ctx, const wubu_in2_tensor_t *t, int64_t *n_out);

/* ---- one row-major f16 GEMV ------------------------------------------------------------------------------------- */

static void w16_row_scalar(const unsigned short *W, const float *x, int n_in, int n_out, float *y)
{
    for (int o = 0; o < n_out; ++o) {
        const unsigned short *r = W + (size_t) o * (size_t) n_in;
        double acc = 0.0;
        for (int i = 0; i < n_in; ++i) {
            /* exact widening: every f16 is an f32, which is why this direction is lossless */
            acc += (double) wubu_f16_to_f32(r[i]) * (double) x[i];
        }
        y[o] = (float) acc;
    }
}

#if defined(__x86_64__) || defined(_M_X64)
static int w16_have_f16c(void)
{
    static int v = -1;
    if (v < 0) v = __builtin_cpu_supports("f16c") && __builtin_cpu_supports("avx2");
    return v;
}

/* Accumulate in two independent chains so the FMA latency hides behind the load; the tail is added in the same order
 * the scalar path uses so the two agree to within float rounding of the per-lane partial sums. */
static void w16_row_f16c(const unsigned short *W, const float *x, int n_in, int n_out, float *y)
{
    for (int o = 0; o < n_out; ++o) {
        const unsigned short *r = W + (size_t) o * (size_t) n_in;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
        int i = 0;
        for (; i + 15 < n_in; i += 16) {
            const __m256 v0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (r + i)));
            const __m256 v1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (r + i + 8)));
            a0 = _mm256_fmadd_ps(v0, _mm256_loadu_ps(x + i), a0);
            a1 = _mm256_fmadd_ps(v1, _mm256_loadu_ps(x + i + 8), a1);
        }
        for (; i + 7 < n_in; i += 8) {
            const __m256 v = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *) (r + i)));
            a0 = _mm256_fmadd_ps(v, _mm256_loadu_ps(x + i), a0);
        }
        a0 = _mm256_add_ps(a0, a1);
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        float acc = _mm_cvtss_f32(s);
        for (; i < n_in; ++i) acc += wubu_f16_to_f32(r[i]) * x[i];
        y[o] = acc;
    }
}
#endif

void in2_matvec_w16(const unsigned short *W, const float *x, int n_in, int n_out, float *y)
{
    if (!W || !x || !y || n_in <= 0 || n_out <= 0) return;
#if defined(__x86_64__) || defined(_M_X64)
    if (w16_have_f16c()) { w16_row_f16c(W, x, n_in, n_out, y); return; }
#endif
    w16_row_scalar(W, x, n_in, n_out, y);
}

/* ---- the f16 weight table --------------------------------------------------------------------------------------- */

#define IN2_W16_MAX 128

typedef struct {
    const void        *key;
    unsigned short    *h;
    int64_t            n;
} in2_w16_ent_t;

static in2_w16_ent_t in2_w16_tab[IN2_W16_MAX];
static int           in2_w16_n;
static size_t        in2_w16_bytes;
static size_t        in2_w16_budget;      /* bytes; IN2_W16_MB overrides, default 512 */
static unsigned long long in2_w16_packs;

void in2_w16_stats(unsigned long long *bytes, unsigned long long *entries)
{
    if (bytes)   *bytes   = in2_w16_bytes;
    if (entries) *entries = (unsigned long long) in2_w16_n;
}

/* Packing is wubu-f16-bits' job, not this file's: it proved ties-to-even exhaustively over all 2^32 f32 patterns and
 * F16C versus the integer encoder over the same domain, so calling it is both shorter and the only version with a proof
 * behind it. `unsigned short` and `uint16_t` are the same 16-bit cell here (both are the IEEE binary16 pattern). */
static void w16_pack(const float *src, unsigned short *dst, int64_t n)
{
    wubu_f16_pack_array(src, (uint16_t *) dst, (size_t) n);
}

const unsigned short *in2_tensor_w16(gguf_ctx *ctx, const wubu_in2_tensor_t *t)
{
    if (!ctx || !t || !t->info) return NULL;
    for (int i = 0; i < in2_w16_n; ++i)
        if (in2_w16_tab[i].key == t->info) return in2_w16_tab[i].h;

    if (in2_w16_budget == 0) {
        const char *e = getenv("IN2_W16_MB");
        in2_w16_budget = (size_t) (e ? atoi(e) : 512) * 1024u * 1024u;
    }
    if (in2_w16_n >= IN2_W16_MAX) return NULL;

    int64_t ne = 0;
    float *f = in2_tensor_to_f32(ctx, t, &ne);   /* caller owns this copy */
    if (!f || ne <= 0) { free(f); return NULL; }
    const size_t bytes = (size_t) ne * sizeof(unsigned short);
    if (in2_w16_bytes + bytes > in2_w16_budget) { free(f); return NULL; }

    unsigned short *h = (unsigned short *) malloc(bytes);
    if (!h) { free(f); return NULL; }
    w16_pack(f, h, ne);
    free(f);                                     /* the f32 staging copy dies here; only f16 is kept */

    in2_w16_tab[in2_w16_n].key = t->info;
    in2_w16_tab[in2_w16_n].h   = h;
    in2_w16_tab[in2_w16_n].n   = ne;
    ++in2_w16_n;
    in2_w16_bytes += bytes;
    ++in2_w16_packs;
    if (getenv("IN2_W16_TRACE"))
        fprintf(stderr, "W16 pack %-40s ne=%lld %.1f MB (table %.1f MB, %d entries)\n",
                t->info->name ? t->info->name : "?", (long long) ne, (double) bytes / 1048576.0,
                (double) in2_w16_bytes / 1048576.0, in2_w16_n);
    return h;
}
