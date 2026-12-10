/* iq1s_bench — the AVX2 IQ1_S dot this ledger has been asking for, with the tree's own dequantiser as the oracle.
 *
 * Block layout is quoted from src/gguf_reader.c:3120 dequantize_iq1_s_row, not from memory:
 *   50 bytes: d (f16) | qs[32] | qh[8 x uint16]
 *   per 32-element group ib:  dl = d*(2*((qh[ib]>>12)&7)+1),  delta = (qh[ib]&0x8000) ? -0.125 : +0.125
 *   idx = qs[ib*4+l] | (((qh[ib]>>(3*l))&7)<<8),  out[j] = dl*(grid[j] + delta)
 *
 * The grid is ternary {-1,0,1}, so the dot against q8_K needs no unpacking at all: sign-flip the q8 bytes with the grid and
 * sum. delta is a constant offset, so it never enters the multiply -- it is folded in once per group as delta * sum(q8).
 *
 * usage: iq1s_bench <gguf> <abs_offset> <rows> <K> [iters]
 * Prints row parity against gguf_dequantize and both timings.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <immintrin.h>
#include "gguf_reader.h"

#define QK 256
#define IQ1S_BYTES 50

extern const uint64_t *gguf_get_iq1s_grid(void);
extern void dequantize_iq1_s_row(const uint8_t *data, float *output, int64_t n_elems);

static double now(void)
{
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static inline float hsum_ps(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}

static inline int hsum_epi32(__m256i v)
{
    int32_t a[8]; _mm256_storeu_si256((__m256i *)(void *)a, v);
    return (int)(a[0] + a[1] + a[2] + a[3] + a[4] + a[5] + a[6] + a[7]);
}

/* One row of IQ1_S (nb blocks) against one q8_K activation of the same length. */
static float iq1s_dot_avx2(const uint8_t *row, const block_q8_K *y, int nb)
{
    const uint64_t *grid = gguf_get_iq1s_grid();
    const __m256i ones8 = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 facc[4] = { _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps() };
    float total = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const uint8_t *blk = row + (size_t)b * IQ1S_BYTES;
        uint16_t db; memcpy(&db, blk, 2);
        const float d = gguf_f16_to_f32(db);
        const uint8_t *qs = blk + 2;
        const uint16_t *qh = (const uint16_t *)(const void *)(blk + 34);
        const int8_t *q8 = y[b].qs;

        for (int ib = 0; ib < QK / 32; ++ib) {
            const float dl = d * (float)(2 * ((qh[ib] >> 12) & 7) + 1);
            const float delta = (qh[ib] & 0x8000) ? -0.125f : 0.125f;

            const uint64_t g0 = grid[qs[ib * 4 + 0] | (((qh[ib] >> 0) & 7) << 8)];
            const uint64_t g1 = grid[qs[ib * 4 + 1] | (((qh[ib] >> 3) & 7) << 8)];
            const uint64_t g2 = grid[qs[ib * 4 + 2] | (((qh[ib] >> 6) & 7) << 8)];
            const uint64_t g3 = grid[qs[ib * 4 + 3] | (((qh[ib] >> 9) & 7) << 8)];

            const __m256i g = _mm256_set_epi64x((long long)g3, (long long)g2, (long long)g1, (long long)g0);
            const __m256i q = _mm256_loadu_si256((const __m256i *)(const void *)(q8 + (size_t)ib * 32));

            const __m256i s = _mm256_sign_epi8(q, g);                    /* q * sign(grid), grid is ternary */
            const __m256i dot = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, s), ones16);
            const __m256i sum = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, q), ones16);

            /* Scale in VECTOR registers: a scalar hsum per group was 72 extracts a row and cost 5x the arithmetic. */
            /* Four independent accumulators: one chained facc made the kernel latency-bound (1->8 threads recovered
             * only 1.9x). The scale still applies per group, but the FMA chains no longer wait on each other. */
            facc[ib & 3] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot), _mm256_set1_ps(dl), facc[ib & 3]);
            facc[ib & 3] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sum), _mm256_set1_ps(dl * delta), facc[ib & 3]);
        }
        total += y[b].d * (hsum_ps(facc[0]) + hsum_ps(facc[1]) + hsum_ps(facc[2]) + hsum_ps(facc[3]));
        facc[0] = facc[1] = facc[2] = facc[3] = _mm256_setzero_ps();
    }
    return total;
}

/* The scorer the engine pays for today: dequantise the row to F32, then a scalar accumulation. */
static float iq1s_dot_f32ref(const uint8_t *row, const block_q8_K *y, int n)
{
    float *f = (float *)malloc((size_t)n * sizeof(float));
    float total = 0.0f;
    dequantize_iq1_s_row(row, f, n);
    for (int b = 0; b < n / QK; ++b) {
        const float ys = y[b].d;
        const int8_t *q8 = y[b].qs;
        float s = 0.0f;
        for (int j = 0; j < QK; ++j) s += f[b * QK + j] * (float)q8[j];
        total += ys * s;
    }
    free(f);
    return total;
}

int main(int argc, char **argv)
{
    if (argc < 5) {
        fprintf(stderr, "usage: %s <gguf> <abs_offset> <rows> <K> [iters]\n", argv[0]);
        return 2;
    }
    const char *path = argv[1];
    const long long off = atoll(argv[2]);
    const int rows = atoi(argv[3]);
    const int K = atoi(argv[4]);
    const int iters = (argc > 5) ? atoi(argv[5]) : 5;
    if (K % QK) { fprintf(stderr, "K must be a multiple of %d\n", QK); return 2; }

    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open"); return 2; }
    struct stat st; fstat(fd, &st);
    const uint8_t *map = (const uint8_t *)mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) { perror("mmap"); return 2; }

    const int nb = K / QK;
    const size_t rb = (size_t)nb * IQ1S_BYTES;
    if (off + (long long)rb * rows > st.st_size) { fprintf(stderr, "range past EOF\n"); return 2; }

    block_q8_K *y = (block_q8_K *)calloc((size_t)nb, sizeof(block_q8_K));
    if (!y) return 2;
    for (int b = 0; b < nb; ++b) {
        y[b].d = 0.01f * (float)((b % 7) + 1);
        for (int j = 0; j < QK; ++j) y[b].qs[j] = (int8_t)(((j * 37 + b * 11) % 255) - 127);
    }

    /* Parity: the tree's dequantiser decides, on four rows. */
    int bad = 0;
    for (int r = 0; r < 4 && r < rows; ++r) {
        const uint8_t *row = map + off + (size_t)r * rb;
        const float a = iq1s_dot_avx2(row, y, nb);
        const float c = iq1s_dot_f32ref(row, y, K);
        const float rel = fabsf(a - c) / (fabsf(c) > 1e-9f ? fabsf(c) : 1.0f);
        if (rel > 2e-5f) ++bad;
        printf("parity row %d: avx2 %.9g  ref %.9g  rel %.2e %s\n", r, a, c, rel, rel > 2e-5f ? "MISMATCH" : "OK");
    }
    if (bad) { printf("GATE: FAIL (%d of 4 rows)\n", bad); return 1; }

    double t0 = now();
    volatile float sink = 0.0f;
    for (int it = 0; it < iters; ++it)
        for (int r = 0; r < rows; ++r) sink += iq1s_dot_avx2(map + off + (size_t)r * rb, y, nb);
    const double tavx = now() - t0;

    t0 = now();
    for (int it = 0; it < iters; ++it)
        for (int r = 0; r < rows; ++r) sink += iq1s_dot_f32ref(map + off + (size_t)r * rb, y, K);
    const double tref = now() - t0;

    const double calls = (double)rows * (double)iters;
    const double mac = (double)rows * (double)K * (double)iters;
    printf("GATE: OK (4 of 4 rows)\n");
    printf("avx2   %.3f ms total  %.1f us/call  %.1f GMAC/s\n", tavx * 1e3, tavx * 1e6 / calls, mac / tavx / 1e9);
    printf("f32ref %.3f ms total  %.1f us/call  %.1f GMAC/s\n", tref * 1e3, tref * 1e6 / calls, mac / tref / 1e9);
    printf("speedup x%.2f   (sink %.6g)\n", tref / tavx, (double)sink);

    /* The comparison that decides integration: a whole 2304-row expert matvec, threaded, against the engine's measured
     * 361 us/call for the F32-materialising path. The f32 path writes 21 MB per call and reads 1 MB; this writes nothing. */
    for (int nth = 1; nth <= 8; nth *= 2) {
        const double t0m = now();
        volatile float s2 = 0.0f;
        #pragma omp parallel for num_threads(nth) schedule(static) reduction(+:s2)
        for (int r = 0; r < rows; ++r) s2 += iq1s_dot_avx2(map + off + (size_t)r * rb, y, nb);
        const double tm = now() - t0m;
        printf("matvec %d rows, %d threads: %.3f ms  (engine f32 path 0.361 ms)\n", rows, nth, tm * 1e3);
        (void)s2;
    }
    munmap((void *)map, (size_t)st.st_size);
    close(fd);
    free(y);
    return 0;
}
