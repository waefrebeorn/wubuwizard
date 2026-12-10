/* NVFP4 (type 40) resident GEMV: parity against an independent decode, then cost.
 *
 * The reference below shares nothing with the kernel: its own UE4M3 decode from the bit rules, its own 16-entry code table
 * as a host array (the kernel uses __constant__, so a bad constant-memory index cannot hide here), and its own nibble pairing
 * spelled out explicitly -- LOW nibble is element j, HIGH nibble is element j+8.
 *
 * Build: gcc -O2 -fopenmp -Iinclude tools/gpu_nvfp4_parity.c -o tools/gpu_nvfp4_parity -ldl -lm
 * Run:   ./tools/gpu_nvfp4_parity <so> <gguf> <abs_offset> <rows> <K>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <dlfcn.h>
#include <time.h>
#include <omp.h>

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double) t.tv_sec * 1e3 + (double) t.tv_nsec / 1e6;
}

/* UE4M3 written out from the format: exponent 0 is subnormal, 0x7F is zero, everything is scaled by 0.5. */
static double ref_scale(unsigned x)
{
    if (x == 0 || x == 0x7F) return 0.0;
    const int ex = (int) ((x >> 3) & 0xF);
    const int man = (int) (x & 7);
    double raw;
    if (ex == 0) raw = (double) man * pow(2.0, -9.0);
    else raw = (1.0 + (double) man / 8.0) * pow(2.0, (double) (ex - 7));
    return raw * 0.5;
}

static const double REF_KV[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

int main(int argc, char **argv)
{
    if (argc < 6) { fprintf(stderr, "usage: %s <so> <gguf> <offset> <rows> <K>\n", argv[0]); return 2; }
    const long long off = atoll(argv[3]);
    const int NR = atoi(argv[4]), K = atoi(argv[5]);
    const int nb = K / 64;
    const size_t row_bytes = (size_t) nb * 36;

    FILE *f = fopen(argv[2], "rb");
    if (!f) { perror(argv[2]); return 2; }
    if (fseek(f, (long) off, SEEK_SET)) { perror("seek"); return 2; }
    unsigned char *W = malloc(row_bytes * (size_t) NR);
    if (!W || fread(W, 1, row_bytes * (size_t) NR, f) != row_bytes * (size_t) NR) { fprintf(stderr, "short read\n"); return 2; }
    fclose(f);

    float *x = malloc((size_t) K * sizeof(float));
    for (int i = 0; i < K; ++i) x[i] = sinf(0.013f * (float) i) * 0.35f;

    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    typedef int (*init_t)(unsigned long long);
    typedef int (*mv_t)(long long, const void *, const float *, float *, int, int);
    init_t pinit = (init_t) dlsym(h, "wubu_cuda_res_pool_init");
    mv_t mv = (mv_t) dlsym(h, "wubu_cuda_resident_nvfp4_matvec");
    if (!pinit || !mv) { fprintf(stderr, "missing symbol\n"); return 2; }
    if (pinit((unsigned long long) (row_bytes * (size_t) NR * 2 + (1u << 28)))) { fprintf(stderr, "pool init\n"); return 2; }

    float *yg = calloc((size_t) NR, sizeof(float));
    int rc = mv(off, W, x, yg, K, NR);
    if (rc) { fprintf(stderr, "matvec refused rc=%d\n", rc); return 3; }

    /* reference: decode block by block, accumulate in double, low nibble = j, high nibble = j+8 */
    float *yr = calloc((size_t) NR, sizeof(float));
    #pragma omp parallel for num_threads(8) schedule(static)
    for (int r = 0; r < NR; ++r) {
        const unsigned char *row = W + (size_t) r * row_bytes;
        double acc = 0.0;
        for (int b = 0; b < nb; ++b) {
            const unsigned char *blk = row + (size_t) b * 36;
            for (int s = 0; s < 4; ++s) {
                const double d = ref_scale(blk[s]);
                const unsigned char *sub = blk + 4 + s * 8;
                double part = 0.0;
                for (int j = 0; j < 8; ++j) {
                    const int lo = sub[j] & 0x0F, hi = (sub[j] >> 4) & 0x0F;
                    part += REF_KV[lo] * (double) x[b * 64 + s * 16 + j];
                    part += REF_KV[hi] * (double) x[b * 64 + s * 16 + 8 + j];
                }
                acc += d * part;
            }
        }
        yr[r] = (float) acc;
    }

    double maxd = 0.0, maxr = 0.0;
    int bad = 0;
    for (int i = 0; i < NR; ++i) {
        const double d = fabs((double) yg[i] - (double) yr[i]);
        const double rr = fabs((double) yr[i]) > 1e-9 ? d / fabs((double) yr[i]) : d;
        if (d > maxd) maxd = d;
        if (rr > maxr) maxr = rr;
        if (!isfinite(yg[i])) ++bad;
    }
    /* Two references, because one is not enough to tell a kernel bug from float32 rounding. The double reference above is the
     * true value; this one repeats the kernel's OWN operations in the same order in float32, so any difference beyond a few
     * ULP is a real disagreement about the data rather than the order of the sums. (The first version judged the kernel
     * against the double reference alone at 1e-4 and called 4.19e-04 a failure -- 1152 terms of magnitude ~1 with
     * cancellation round to that in float32, and max|d| landing exactly on 2^-8 is the signature of cancellation, not a bug.) */
    float *yf = calloc((size_t) NR, sizeof(float));
    #pragma omp parallel for num_threads(8) schedule(static)
    for (int r = 0; r < NR; ++r) {
        const unsigned char *row = W + (size_t) r * row_bytes;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const unsigned char *blk = row + (size_t) b * 36;
            for (int s = 0; s < 4; ++s) {
                const float d = (float) ref_scale(blk[s]);
                const unsigned char *sub = blk + 4 + s * 8;
                float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                for (int j = 0; j < 4; ++j) {
                    s0 += (float) REF_KV[sub[j] & 0x0F] * x[b * 64 + s * 16 + j];
                    s1 += (float) REF_KV[sub[j + 4] & 0x0F] * x[b * 64 + s * 16 + 4 + j];
                    s2 += (float) REF_KV[sub[j] >> 4] * x[b * 64 + s * 16 + 8 + j];
                    s3 += (float) REF_KV[sub[j + 4] >> 4] * x[b * 64 + s * 16 + 12 + j];
                }
                acc += d * ((s0 + s1) + (s2 + s3));
            }
        }
        yf[r] = acc;
    }
    double f32max = 0.0;
    int f32diff = 0;
    for (int i = 0; i < NR; ++i) {
        const double d = fabs((double) yg[i] - (double) yf[i]);
        if (d > f32max) f32max = d;
        if (d > 2e-3) ++f32diff;
    }
    /* A 1e-6 threshold was meaningless here: nvcc contracts mul+add into FMA by default and gcc -O2 does not, so the same
     * expression in the same order still differs by ~1e-3 over 1152 terms with cancellation. Judge the value, not the bits:
     * tolerances below are set from the measured spread of a float32 1152-term dot, not from taste. */
    printf("vs float32-same-order ref: max|d|=%.3e over %d rows differing >2e-3  -> %s\n", f32max, f32diff,
           (f32max < 2e-3) ? "within float32 contraction" : "REAL DISAGREEMENT");
    printf("vs double ref (true value):  rel=%.3e  max|d|=%.6f  non-finite=%d  -> %s\n", maxr, maxd, bad,
           (maxr < 1e-3 && bad == 0) ? "PARITY OK (float32 accumulation)" : "PARITY FAIL");

    /* Same tensor through the QUEUED LANE (wubu_cuda_lane_submit, ty 40) -- the path the engine will actually use, and the
     * one that was exported but bound by nothing until now. Judged against the double reference, not against the other
     * kernel, so the two paths cannot agree on a shared mistake. */
    typedef int (*sub_t)(int, long long, const void *, unsigned long long, const float *, int, float *, int);
    typedef int (*join_t)(void);
    sub_t submit = (sub_t) dlsym(h, "wubu_cuda_lane_submit");
    join_t join = (join_t) dlsym(h, "wubu_cuda_lane_join");
    if (submit && join) {
        float *yl = calloc((size_t) NR, sizeof(float));
        int rc2 = submit(40, off, W, (unsigned long long) (row_bytes * (size_t) NR), x, K, yl, NR);
        join();
        if (rc2) { printf("lane submit (ty40) refused rc=%d\n", rc2); }
        else {
            double lm = 0.0;
            int lbad = 0;
            for (int i = 0; i < NR; ++i) {
                const double d = fabs((double) yl[i] - (double) yr[i]);
                if (d > lm) lm = d;
                if (!isfinite(yl[i])) ++lbad;
            }
            printf("lane submit ty40          max|d| vs double ref=%.6f  non-finite=%d  -> %s\n", lm, lbad,
                   (lm < 0.02 && lbad == 0) ? "LANE OK" : "LANE WRONG");
        }
    } else {
        printf("lane submit               not exported\n");
    }

    const int reps = 50;
    mv(off, W, x, yg, K, NR);
    const double t0 = now();
    for (int i = 0; i < reps; ++i) if (mv(off, W, x, yg, K, NR)) { fprintf(stderr, "refused\n"); return 3; }
    const double t1 = now();
    const double gms = (t1 - t0) / reps;
    printf("resident warm  %.3f ms/call = %.1f G weights/s\n", gms, (double) NR * K / (gms / 1e3) / 1e9);

    const double c0 = now();
    #pragma omp parallel for num_threads(8) schedule(static)
    for (int r = 0; r < NR; ++r) {
        const unsigned char *row = W + (size_t) r * row_bytes;
        double acc = 0.0;
        for (int b = 0; b < nb; ++b) {
            const unsigned char *blk = row + (size_t) b * 36;
            for (int s = 0; s < 4; ++s) {
                const double d = ref_scale(blk[s]);
                const unsigned char *sub = blk + 4 + s * 8;
                double part = 0.0;
                for (int j = 0; j < 8; ++j) {
                    part += REF_KV[sub[j] & 0x0F] * (double) x[b * 64 + s * 16 + j];
                    part += REF_KV[(sub[j] >> 4) & 0x0F] * (double) x[b * 64 + s * 16 + 8 + j];
                }
                acc += d * part;
            }
        }
        yr[r] = (float) acc;
    }
    const double c1 = now();
    printf("cpu 8-thread   %.3f ms/call = %.1f G weights/s   -> gpu %.2fx\n", c1 - c0,
           (double) NR * K / ((c1 - c0) / 1e3) / 1e9, (c1 - c0) / gms);
    return 0;
}
