/* One-tensor A/B for the f16 GPU lane.
 *
 * The lane computes wrong logits (max|d| 1.6-2.3 at both nt=1 and nt=3), so the defect is in the single-tensor
 * contract between sidecar bytes and kernel, not in the batched GEMM. This tool isolates exactly that contract:
 * same file, same activation, CPU reference from wubu_f16_bits.h versus the GPU export from libwubu_cuda.so.
 *
 * It also computes the TRANSPOSED reference, because a rows/cols swap is the classic way to get plausible-scale
 * garbage out of a square-ish matvec, and it reports which of the two the GPU output resembles.
 *
 * usage: f16_gpu_ab <sidecar.f16> <lib.so> [n_rows_to_check]
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <dlfcn.h>
#include "wubu_f16_bits.h"

typedef int (*gpu_fn)(long long, const void *, unsigned long long, const float *, int, float *, int);

static int cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y);
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: %s <sidecar.f16> <lib.so> [rows]\n", argv[0]); return 2; }
    const char *path = argv[1], *lib = argv[2];
    const int check = (argc > 3) ? atoi(argv[3]) : 16;

    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open"); return 1; }
    long long d0 = 0, d1 = 0;
    if (pread(fd, &d0, 8, 0) != 8 || pread(fd, &d1, 8, 8) != 8) { perror("pread"); return 1; }
    const long long nb = d0 * d1 * 2;
    void *m = mmap(NULL, (size_t)nb + 16, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) { perror("mmap"); return 1; }
    const uint16_t *w = (const uint16_t *)((const char *)m + 16);

    printf("sidecar %s\n  d0=%lld d1=%lld bytes=%lld\n", path, d0, d1, nb);

    /* x of length d0 (d0 is the contracting dimension if the export wrote dims[0]=n_in). */
    const int K = (int)d0, N = (int)d1;
    float *x = malloc((size_t)K * sizeof(float));
    for (int i = 0; i < K; ++i) x[i] = sinf((float)i * 0.01f) + 0.25f * cosf((float)i * 0.017f);

    float *y_cpu = calloc((size_t)N, sizeof(float));
    float *y_gpu = calloc((size_t)N, sizeof(float));
    float *y_tr  = calloc((size_t)N, sizeof(float));

    /* CPU reference: row r is w[r*K .. r*K+K), value = sum_k f16(w[r*K+k]) * x[k] -- the contract the kernel claims. */
    for (int r = 0; r < check; ++r) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) acc += (double)wubu_f16_to_f32(w[(size_t)r * K + k]) * x[k];
        y_cpu[r] = (float)acc;
    }
    (void)y_tr;
    double *srt = malloc((size_t)check * sizeof(double));
    for (int r = 0; r < check; ++r) srt[r] = fabs((double)y_cpu[r]);
    qsort(srt, (size_t)check, sizeof(double), cmp_double);
    const double scale = srt[check - 1] > 0 ? srt[check - 1] : 1.0;

    void *h = dlopen(lib, RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    const char *sym = (argc > 4) ? argv[4] : "wubu_cuda_resident_f16_matvec";
    gpu_fn fn = (gpu_fn)(size_t)dlsym(h, sym);
    if (!fn) { fprintf(stderr, "dlsym: %s\n", dlerror()); return 1; }

    /* ident 0 = fresh residency for this pointer; the lane keys residency by (ident, w). */
    const int rc = fn(0, (const void *)w, (unsigned long long)nb, x, K, y_gpu, N);
    printf("  symbol %s  gpu rc=%d\n", sym, rc);
    if (rc != 0) return 1;

    printf("  %-6s %-16s %-16s %-12s\n", "row", "cpu_ref", "gpu", "rel");
    int bad = 0;
    double worst = 0.0;
    for (int r = 0; r < check; ++r) {
        const double d = fabs((double)y_cpu[r] - (double)y_gpu[r]);
        const double rel = d / (fabs((double)y_cpu[r]) > 1e-9 ? fabs((double)y_cpu[r]) : scale);
        if (rel > worst) worst = rel;
        if (rel > 1e-3) ++bad;
        if (r < 6) printf("  %-6d %-16.6g %-16.6g %-12.3e\n", r, (double)y_cpu[r], (double)y_gpu[r], rel);
    }
    printf("  checked=%d bad(rel>1e-3)=%d worst_rel=%.3e\n", check, bad, worst);

    /* Is the GPU answer the TRANSPOSE? y_t[k] = sum_r w[r*K+k]*x2[r] needs x of length N; use the head of x repeated. */
    float *x2 = malloc((size_t)N * sizeof(float));
    for (int i = 0; i < N; ++i) x2[i] = x[i % K];
    double wt = 0.0;
    for (int c = 0; c < check && c < K; ++c) {
        double acc = 0.0;
        for (int r = 0; r < N; ++r) acc += (double)wubu_f16_to_f32(w[(size_t)r * K + c]) * x2[r];
        const double rel = fabs(acc - (double)y_gpu[c]) / (fabs(acc) > 1e-9 ? fabs(acc) : scale);
        if (rel > wt) wt = rel;
    }
    printf("  transpose-hypothesis worst_rel=%.3e  (%s)\n", wt, wt < 1e-3 ? "GPU IS TRANSPOSED" : "not a transpose");
    return bad ? 1 : 0;
}
