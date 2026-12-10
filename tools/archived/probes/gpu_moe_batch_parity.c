/* The batched expert lane: 8 selected experts, one launch, through wubu_cuda_moe_batch_res.
 *
 * The per-expert resident entry is 2.85x faster than the CPU per call and loses anyway, because 350 calls per token each
 * pay H2D + kernel + D2H + sync behind a global mutex. The batch entry gathers the selected experts device-to-device and
 * runs one kernel over n_exp x n_rows columns. This probe checks it does that correctly for IQ1_S (type 19, added this
 * session) against the same independent Python oracle, then times it against n_exp single calls.
 *
 * Build: gcc -O2 tools/gpu_moe_batch_parity.c -o tools/gpu_moe_batch_parity -ldl -lm
 * Run:   ./tools/gpu_moe_batch_parity lib/libwubu_cuda.so /tmp/iq1s_grid.bin /tmp/iq1s_e01.bin /tmp/iq1s_x.bin /tmp/iq1s_e01_ref.bin 2304 2304 2
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <dlfcn.h>
#include <time.h>

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double) t.tv_sec * 1e3 + (double) t.tv_nsec / 1e6;
}

static void *slurp(const char *p, size_t want)
{
    FILE *f = fopen(p, "rb");
    if (!f) { fprintf(stderr, "open %s\n", p); exit(2); }
    void *b = malloc(want);
    if (fread(b, 1, want, f) != want) { fprintf(stderr, "short read %s\n", p); exit(2); }
    fclose(f);
    return b;
}

int main(int argc, char **argv)
{
    if (argc < 9) {
        fprintf(stderr, "usage: %s <so> <grid.bin> <slabs.bin> <x.bin> <ref.bin> <K> <n_rows> <n_exp>\n", argv[0]);
        return 2;
    }
    const int K = atoi(argv[6]), NR = atoi(argv[7]), NE = atoi(argv[8]);
    const size_t nb = (size_t) K / 256, rb = nb * 50u, wb_each = rb * (size_t) NR;

    unsigned long long *grid = (unsigned long long *) slurp(argv[2], 2048 * sizeof(unsigned long long));
    unsigned char *slabs = (unsigned char *) slurp(argv[3], wb_each * (size_t) NE);
    float *x = (float *) slurp(argv[4], (size_t) K * sizeof(float));
    float *ref = (float *) slurp(argv[5], (size_t) NR * (size_t) NE * sizeof(float));
    float *y = (float *) calloc((size_t) NR * (size_t) NE, sizeof(float));

    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    typedef int (*up_t)(const void *);
    typedef int (*batch_t)(int, const long long *, const void *const *, int, size_t, const void *, int, float *, int, int);
    typedef int (*mv_t)(long long, const void *, unsigned long long, const float *, int, float *, int);
    up_t up = (up_t) dlsym(h, "wubu_cuda_upload_iq1s");
    batch_t batch = (batch_t) dlsym(h, "wubu_cuda_moe_batch_res");
    mv_t mv = (mv_t) dlsym(h, "wubu_cuda_resident_iq1s_matvec");
    if (!up || !batch || !mv) { fprintf(stderr, "missing symbol\n"); return 2; }
    if (up(grid)) { fprintf(stderr, "grid upload failed\n"); return 2; }

    long long idents[16];
    const void *ptrs[16];
    for (int i = 0; i < NE; ++i) { idents[i] = 0xB000 + i; ptrs[i] = slabs + (size_t) i * wb_each; }

    const double t0 = now();
    const int rc = batch(19, idents, ptrs, NE, wb_each, x, K * (int) sizeof(float), y, K, NR);
    const double t1 = now();
    printf("batch rc=%d  n_exp=%d  K=%d  rows/expert=%d  %.3f ms (cold, fills the resident tier)\n",
           rc, NE, K, NR, t1 - t0);
    if (rc) return 1;

    double mx = 0.0, nref = 0.0;
    int at = -1, bad = 0;
    for (int i = 0; i < NR * NE; ++i) {
        if (!isfinite(y[i]) || !isfinite(ref[i])) { ++bad; continue; }
        const double d = fabs((double) y[i] - (double) ref[i]);
        if (d > mx) { mx = d; at = i; }
        if (fabs((double) ref[i]) > nref) nref = fabs((double) ref[i]);
    }
    printf("max|d|=%.6g at col %d (max|ref|=%.6g) rel=%.3g non-finite=%d\n", mx, at, nref, nref > 0 ? mx / nref : mx, bad);
    const int ok = (bad == 0) && (mx <= 1e-4 * (nref > 1 ? nref : 1));
    printf("%s\n", ok ? "BATCH PARITY OK" : "BATCH PARITY FAIL");

    /* timing: batched (resident after the first call) against the same work as NE single calls */
    for (int r = 0; r < 3; ++r) batch(19, idents, ptrs, NE, wb_each, x, K * (int) sizeof(float), y, K, NR);
    const int reps = 100;
    const double b0 = now();
    for (int r = 0; r < reps; ++r) batch(19, idents, ptrs, NE, wb_each, x, K * (int) sizeof(float), y, K, NR);
    const double b1 = now();
    float *ys = (float *) calloc((size_t) NR, sizeof(float));
    const double s0 = now();
    for (int r = 0; r < reps; ++r)
        for (int i = 0; i < NE; ++i) mv(idents[i], ptrs[i], (unsigned long long) wb_each, x, K, ys, NR);
    const double s1 = now();
    const double bms = (b1 - b0) / reps, sms = (s1 - s0) / reps;
    printf("batched %.4f ms/call   singles %.4f ms/call (%.1fx)   per-expert: %.4f vs %.4f ms\n",
           bms, sms, sms / bms, bms / NE, sms / NE);
    return ok ? 0 : 1;
}
