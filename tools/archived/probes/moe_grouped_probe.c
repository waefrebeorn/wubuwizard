/* Does the batched rows primitive actually amortise the weight read?
 *
 * The expert-major refactor rests on one claim: in2_rows_q8_nt(..., X[nt][n_in], nt, Y) reads an
 * expert slab ONCE and multiplies it against every token row, so 16 tokens cost roughly one slab
 * stream instead of sixteen. If that claim is false on the CPU path, the refactor buys nothing and
 * must not be started -- which is the whole reason this probe exists.
 *
 * It fabricates a q8_0 slab (34 bytes per 32 values: f16 scale + 32 int8), runs the same token rows
 * two ways, checks the outputs agree, and reports both wall times. No GGUF, no model, no engine
 * state: the primitive is exercised exactly as the engine would call it.
 *
 * usage: moe_grouped_probe [n_out] [n_in] [nt] [reps]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include <math.h>

/* The pass-through exported by the engine for exactly this purpose (src/wubu_inkling2_fwd.c). */
int in2_rows_q8_nt_pub(int ty, const void *w, int64_t rb, int n_in, int n_out,
                       const float *X, int nt, float *Y);

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

static float f16_to_f32(uint16_t h)
{
    const int e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e == 0) return (float) m * (1.0f / 16777216.0f);
    if (e == 31) return m ? NAN : INFINITY;
    return ldexpf(1.0f + (float) m / 1024.0f, e - 15);
}

static uint16_t f32_to_f16(float f)
{
    union { float f; uint32_t u; } v; v.f = f;
    const uint32_t sign = (v.u >> 16) & 0x8000u;
    int e = (int) ((v.u >> 23) & 0xff) - 127 + 15;
    if (e <= 0) return (uint16_t) sign;
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    return (uint16_t) (sign | ((uint32_t) e << 10) | ((v.u >> 13) & 0x3ffu));
}

int main(int argc, char **argv)
{
    const int n_out = argc > 1 ? atoi(argv[1]) : 2304;
    const int n_in  = argc > 2 ? atoi(argv[2]) : 2304;
    const int nt    = argc > 3 ? atoi(argv[3]) : 16;
    const int reps  = argc > 4 ? atoi(argv[4]) : 20;
    const int nslab = argc > 5 ? atoi(argv[5]) : 16;   /* distinct slabs per rep: the working set must exceed L3
                                                       * or the probe measures cache hits, not weight streams */

    if ((n_in % 256) != 0) { fprintf(stderr, "n_in must be a multiple of 256\n"); return 2; }
    if (nt < 1 || nt > 1024) { fprintf(stderr, "nt out of range\n"); return 2; }

    const int nb = n_in / 32;                 /* q8_0 blocks per row */
    const int64_t rb = (int64_t) nb * 34;     /* bytes per row        */
    const int64_t wb = rb * n_out;
    unsigned char *w = (unsigned char *) malloc((size_t) wb * (size_t) nslab);
    float *X = (float *) malloc(sizeof(float) * (size_t) nt * (size_t) n_in);
    float *Yg = (float *) malloc(sizeof(float) * (size_t) nt * (size_t) n_out);
    float *Ys = (float *) malloc(sizeof(float) * (size_t) nt * (size_t) n_out);
    if (!w || !X || !Yg || !Ys) { fprintf(stderr, "oom\n"); return 2; }

    /* Deterministic, finite, and non-trivial: a slab of all zeros would make every timing a
     * measurement of nothing. */
    uint32_t s = 12345u;
    for (int sl = 0; sl < nslab; ++sl)
    for (int r = 0; r < n_out; ++r) {
        unsigned char *row = w + (int64_t) sl * wb + (int64_t) r * rb;
        for (int b = 0; b < nb; ++b) {
            float amax = 0.0f;
            int8_t q[32];
            for (int i = 0; i < 32; ++i) { s = s * 1664525u + 1013904223u; q[i] = (int8_t) ((s >> 24) - 128); if (fabsf((float) q[i]) > amax) amax = fabsf((float) q[i]); }
            (void) amax;                                  /* keep the magnitudes; scale is 1/127 */
            const float d = 1.0f / 127.0f;
            memcpy(row + b * 34, &(uint16_t){ f32_to_f16(d) }, 2);
            memcpy(row + b * 34 + 2, q, 32);
        }
    }
    for (size_t i = 0; i < (size_t) nt * (size_t) n_in; ++i) {
        s = s * 1664525u + 1013904223u;
        X[i] = (float) ((int32_t) (s >> 8) % 2001 - 1000) / 1000.0f;
    }

    /* Grouped: one call, all token rows. */
    const double t0 = now_s();
    int okg = 1;
    for (int it = 0; it < reps; ++it)
        okg &= in2_rows_q8_nt_pub(8, w + (int64_t) (it % nslab) * wb, rb, n_in, n_out, X, nt, Yg);
    const double tg = (now_s() - t0) / (double) reps;

    /* Per-row: the shape the engine's MoE path uses today. */
    const double t1 = now_s();
    int oks = 1;
    for (int it = 0; it < reps; ++it)
        for (int t = 0; t < nt; ++t)
            oks &= in2_rows_q8_nt_pub(8, w + (int64_t) (it % nslab) * wb, rb, n_in, n_out, X + (size_t) t * (size_t) n_in, 1,
                                      Ys + (size_t) t * (size_t) n_out);
    const double ts = (now_s() - t1) / (double) reps;

    if (!okg || !oks) { fprintf(stderr, "primitive declined (grouped=%d single=%d)\n", okg, oks); return 1; }

    double mx = 0.0, sc = 0.0;
    for (size_t i = 0; i < (size_t) nt * (size_t) n_out; ++i) {
        const double dd = fabs((double) Yg[i] - (double) Ys[i]);
        if (dd > mx) mx = dd;
        if (fabs((double) Ys[i]) > sc) sc = fabs((double) Ys[i]);
    }
    const double gb = (double) nt * (double) wb / 1e9;                 /* bytes of weight traffic per pass */
    const double ws = (double) wb * (double) nslab / 1e6;
    printf("PROBE n_out=%d n_in=%d nt=%d reps=%d slabs=%d working_set=%.1f MB (L3 must be exceeded)\n",
           n_out, n_in, nt, reps, nslab, ws);
    printf("PARITY max|d|=%.3e rel=%.3e refmax=%.3e\n", mx, sc > 0 ? mx / sc : 0.0, sc);
    printf("TIME   grouped %.3f ms (%.2f GB/s)  per-row %.3f ms (%.2f GB/s)  speedup %.2fx\n",
           tg * 1e3, tg > 0 ? gb / tg : 0.0, ts * 1e3, ts > 0 ? (double) nt * gb / ts : 0.0,
           tg > 0 ? ts / tg : 0.0);
    /* Sanity: if either path exceeds DRAM bandwidth the working set is still cached and the row is void. */
    printf("CHECK  %.1f GB/s DRAM ceiling; grouped %.1f GB/s %s\n", 50.7, tg > 0 ? gb / tg : 0.0,
           (tg > 0 && gb / tg > 55.0) ? "*** CACHED - VOID ***" : "ok");
    free(w); free(X); free(Yg); free(Ys);
    return mx > 1e-6 * (sc > 0 ? sc : 1.0) ? 1 : 0;
}
