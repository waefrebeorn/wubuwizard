/* iq2nt_probe -- does the IQ2_XXS nt kernel actually amortise the grid decode?
 *
 * The q8_0 probe said "batching does not batch" (1.04x) and that verdict shaped three refactors. But q8_0 has no
 * decode to amortise. In dot_nt_iq2_xxs_1 the four tab4 grid lookups sit OUTSIDE the token loop, so an nt call
 * should pay the decode once for nt tokens. This probe measures that on a fabricated IQ2_XXS slab, sized past L3
 * with a DRAM ceiling check, so the answer cannot come from cache residency.
 *
 * build: see the cc line in docs/INKLING2-BANDWIDTH-LEDGER.md; run: ./tools/iq2nt_probe <n_out> <n_in> <nt> <reps> <slabs>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>

extern int in2_rows_q8_nt_pub(int ty, const void *w, size_t rb, int n_in, int n_out,
                              const float *X, int nt, float *Y);

static double now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }

int main(int argc, char **argv)
{
    const int n_out = argc > 1 ? atoi(argv[1]) : 2304;   /* rows */
    const int n_in  = argc > 2 ? atoi(argv[2]) : 2304;   /* K (must be a multiple of 256) */
    const int nt    = argc > 3 ? atoi(argv[3]) : 16;
    const int reps  = argc > 4 ? atoi(argv[4]) : 16;
    const int nslab = argc > 5 ? atoi(argv[5]) : 16;
    const int nblk  = n_in / 256, bpb = 66;              /* block_iq2_xxs: half d + 32 u16 */
    const size_t rb = (size_t) nblk * bpb, wb = rb * (size_t) n_out;
    unsigned char *w = malloc(wb * (size_t) nslab);
    float *X = malloc(sizeof(float) * (size_t) n_in * (size_t) nt);
    float *Yg = malloc(sizeof(float) * (size_t) n_out * (size_t) nt);
    float *Ys = malloc(sizeof(float) * (size_t) n_out * (size_t) nt);
    if (!w || !X || !Yg || !Ys) { fprintf(stderr, "alloc\n"); return 1; }
    srand(1);
    for (size_t i = 0; i < wb * (size_t) nslab; ++i) w[i] = (unsigned char) (rand() & 0xff);
    /* d must be a sane fp16 per block or every dot is inf/nan: 0x2c00 = 0.0625 */
    for (int sl = 0; sl < nslab; ++sl)
        for (int r = 0; r < n_out; ++r) {
            unsigned char *row = w + (size_t) sl * wb + (size_t) r * rb;
            for (int b = 0; b < nblk; ++b) { row[b * bpb] = 0x00; row[b * bpb + 1] = 0x2c; }
        }
    for (size_t i = 0; i < (size_t) n_in * (size_t) nt; ++i) X[i] = (float) ((rand() % 2000) - 1000) / 1000.0f;

    /* correctness: nt in one call must equal nt separate one-token calls */
    int okg = in2_rows_q8_nt_pub(16, w, rb, n_in, n_out, X, nt, Yg);
    int oks = 1;
    for (int t = 0; t < nt; ++t)
        oks &= in2_rows_q8_nt_pub(16, w, rb, n_in, n_out, X + (size_t) t * (size_t) n_in, 1, Ys + (size_t) t * (size_t) n_out);
    double md = 0, mx = 0;
    for (size_t i = 0; i < (size_t) n_out * (size_t) nt; ++i) {
        double d = (double) Yg[i] - (double) Ys[i]; if (d < 0) d = -d;
        if (d > md) md = d;
        double a = (double) Ys[i]; if (a < 0) a = -a; if (a > mx) mx = a;
    }

    double tg = 1e30, ts = 1e30;
    for (int it = 0; it < reps; ++it) {              /* interleaved A/B: alternate every rep */
        const void *sl = w + (size_t) (it % nslab) * wb;
        double a = now();
        okg &= in2_rows_q8_nt_pub(16, sl, rb, n_in, n_out, X, nt, Yg);
        double b = now();
        for (int t = 0; t < nt; ++t)
            oks &= in2_rows_q8_nt_pub(16, sl, rb, n_in, n_out, X + (size_t) t * (size_t) n_in, 1, Ys + (size_t) t * (size_t) n_out);
        double c = now();
        if (b - a < tg) tg = b - a;
        if (c - b < ts) ts = c - b;
    }
    const double gb = (double) nt * (double) wb / 1e9, ws = (double) wb * (double) nslab / 1e6;
    printf("IQ2NT n_out=%d n_in=%d nt=%d slabs=%d working_set=%.1f MB\n", n_out, n_in, nt, nslab, ws);
    printf("PARITY max|d|=%.3e  (max|ref|=%.4g)  %s\n", md, mx, (okg && oks && md < 1e-4) ? "OK" : "MISMATCH");
    printf("TIME   nt-call %.3f ms (%.1f GB/s)  per-token %.3f ms  speedup %.2fx\n",
           tg * 1e3, tg > 0 ? gb / tg : 0.0, ts * 1e3, tg > 0 ? ts / tg : 0.0);
    printf("CHECK  DRAM 50.7 GB/s; nt-call %.1f GB/s %s\n", tg > 0 ? gb / tg : 0.0,
           (tg > 0 && gb / tg > 55.0) ? "*** CACHED - VOID ***" : "ok");
    free(w); free(X); free(Yg); free(Ys);
    return 0;
}
