/* NVFP4 card-vs-host parity. Builds a random 36-byte-block row (K=1152 => 18 blocks),
 * dequantises it with the shipped host reference and dots in double, then asks the card
 * for the same row and compares. A kernel is never trusted before this passes.
 *   gcc -O2 tools/nvfp4_parity.c src/wubu_dequant_fp4.c -Iinclude -ldl -lm -o /tmp/nvfp4_parity
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <dlfcn.h>

void dequantize_row_nvfp4(const unsigned char *data, float *output, long n_elems);

typedef int (*multi_fn)(int, const long long *, const void *const *, const unsigned long long *,
                        const float *const *, int, float **, int);

int main(int argc, char **argv)
{
    const int K = 1152, n_out = 8;              /* small n_out: the row is the unit under test */
    const int nbk = K / 64;                      /* 18 blocks */
    const size_t rb = (size_t) nbk * 36;         /* 648 B per row */
    unsigned char *w = malloc(rb * (size_t) n_out);
    float *x = malloc(sizeof(float) * (size_t) K);
    float *ref = malloc(sizeof(float) * (size_t) K);
    float *y = malloc(sizeof(float) * (size_t) n_out);
    if (!w || !x || !ref || !y) return 1;
    srand(argc > 1 ? atoi(argv[1]) : 7);
    for (size_t i = 0; i < rb * (size_t) n_out; ++i) w[i] = (unsigned char) (rand() & 0xFF);
    /* keep scales in range: 0x7F is skipped by the reference, and exp 0..15 is legal */
    for (int r = 0; r < n_out; ++r)
        for (int b = 0; b < nbk; ++b)
            for (int s = 0; s < 4; ++s) {
                unsigned char *sc = &w[(size_t) r * rb + (size_t) b * 36 + s];
                if (*sc == 0x7F) *sc = 0x40;
            }
    for (int i = 0; i < K; ++i) x[i] = (float) ((rand() % 2001) - 1000) / 500.0f;

    void *h = dlopen("/home/wubu/wubuos/src/brain/lib/libwubu_cuda.so", RTLD_NOW);
    if (!h) { printf("dlopen: %s\n", dlerror()); return 2; }
    multi_fn f = (multi_fn) dlsym(h, "wubu_cuda_resident_nvfp4_multi");
    if (!f) { printf("no symbol\n"); return 2; }

    const void *ws[1] = { w };
    unsigned long long wb[1] = { (unsigned long long) rb * (unsigned long long) n_out };
    const float *xs[1] = { x };
    float *ys[1] = { y };
    long long ids[1] = { 12345 };
    int rc = f(1, ids, ws, wb, xs, K, ys, n_out);
    if (rc != 0) { printf("rc=%d\n", rc); return 3; }

    double mx = 0, sc = 0;
    for (int r = 0; r < n_out; ++r) {
        dequantize_row_nvfp4(w + (size_t) r * rb, ref, K);
        double acc = 0.0;
        for (int i = 0; i < K; ++i) acc += (double) ref[i] * (double) x[i];
        double d = (double) y[r] - acc; if (d < 0) d = -d;
        if (d > mx) mx = d;
        double a = acc; if (a < 0) a = -a;
        if (a > sc) sc = a;
    }
    printf("NVFP4PARITY rows=%d rel=%.3e max=%.3e refmax=%.3e\n", n_out, sc > 0 ? mx / sc : 0.0, mx, sc);
    return 0;
}
