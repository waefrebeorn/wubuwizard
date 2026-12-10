/* Can the card do a whole LAYER faster than the CPU, when nothing synchronises inside it?
 *
 * This is the number the layer-resident design stands or falls on, and it is measurable with the kernels that already
 * exist: an IQ1_S gate_up (2304x2304) and a Q2_0 down (2304x1152) per expert, 8 experts, all queued on one stream with a
 * single synchronisation at the end of the layer -- which is what llama.cpp's graph split at a layer boundary does, and
 * what every per-op lane in this engine could not do.
 *
 * Compare against the engine's own measured cost: ~110 ms a token over 24 layers is ~4.6 ms of wall per layer.
 *
 * Build: gcc -O2 tools/gpu_layer_wall.c -o tools/gpu_layer_wall -ldl -lm
 * Run:   ./tools/gpu_layer_wall lib/libwubu_cuda.so /tmp/iq1s_grid.bin /tmp/iq1s_e8.bin /tmp/iq1s_x.bin <q2_0 tensor>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <dlfcn.h>
#include <time.h>
#include <math.h>

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double) t.tv_sec * 1e3 + (double) t.tv_nsec / 1e6;
}

int main(int argc, char **argv)
{
    if (argc < 6) { fprintf(stderr, "usage: %s <so> <grid> <iq1s_8exp> <x> <q2_0_8exp_file>\n", argv[0]); return 2; }
    const int K_GU = 2304, N_GU = 2304;      /* gate_up: 2304 x 2304 */
    const int K_DN = 1152, N_DN = 2304;      /* down:    1152 in, 2304 out */
    const size_t gu_need = (size_t) (K_GU / 256) * 50 * N_GU;
    const size_t dn_need = (size_t) (K_DN / 64) * 18 * N_DN;

    FILE *f = fopen(argv[3], "rb");
    if (!f) { perror(argv[3]); return 2; }
    unsigned char *gu = malloc(gu_need * 8);
    if (fread(gu, 1, gu_need * 8, f) != gu_need * 8) { fprintf(stderr, "short read iq1s\n"); return 2; }
    fclose(f);

    f = fopen(argv[5], "rb");
    if (!f) { perror(argv[5]); return 2; }
    unsigned char *dn = malloc(dn_need * 8);
    if (fread(dn, 1, dn_need * 8, f) != dn_need * 8) { fprintf(stderr, "short read q2_0\n"); return 2; }
    fclose(f);

    float *x = malloc((size_t) K_GU * sizeof(float));
    for (int i = 0; i < K_GU; ++i) x[i] = sinf(0.01f * (float) i) * 0.4f;

    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    void *cr = dlopen("libcudart.so.13", RTLD_NOW);
    if (!cr) cr = dlopen("libcudart.so.12", RTLD_NOW);
    if (!cr) { fprintf(stderr, "no cudart\n"); return 2; }

    typedef int (*up_t)(const void *);
    typedef int (*dev19_t)(const void *, const float *, float *, int, int, long long, int);
    typedef int (*dev42_t)(const void *, const float *, float *, int, int);
    typedef int (*sync_t)(void);
    typedef int (*malloc_t)(void **, size_t);
    typedef int (*memcpy_t)(void *, const void *, size_t, int);

    up_t up = (up_t) dlsym(h, "wubu_cuda_upload_iq1s");
    dev19_t d19 = (dev19_t) dlsym(h, "wubu_cuda_matvec_iq1s_dev");
    dev42_t d42 = (dev42_t) dlsym(h, "wubu_cuda_matvec_q2_0_dev");
    sync_t dsync = (sync_t) dlsym(cr, "cudaDeviceSynchronize");
    malloc_t dmalloc = (malloc_t) dlsym(cr, "cudaMalloc");
    memcpy_t dmemcpy = (memcpy_t) dlsym(cr, "cudaMemcpy");
    if (!up || !d19 || !d42 || !dsync || !dmalloc || !dmemcpy) { fprintf(stderr, "missing symbol\n"); return 2; }
    FILE *gf = fopen(argv[2], "rb");
    if (!gf) { perror(argv[2]); return 2; }
    unsigned char *grid = malloc(2048 * 8);
    if (fread(grid, 1, 2048 * 8, gf) != 2048 * 8) { fprintf(stderr, "short read grid\n"); return 2; }
    fclose(gf);
    if (up(grid)) { fprintf(stderr, "grid upload failed\n"); return 2; }

    void *d_gu = NULL, *d_dn = NULL, *d_x = NULL, *d_y = NULL, *d_a = NULL;
    if (dmalloc(&d_gu, gu_need * 8) || dmalloc(&d_dn, dn_need * 8) || dmalloc(&d_x, (size_t) K_GU * 4) ||
        dmalloc(&d_y, (size_t) N_DN * 4) || dmalloc(&d_a, (size_t) N_DN * 4)) { fprintf(stderr, "cudaMalloc\n"); return 2; }
    dmemcpy(d_gu, gu, gu_need * 8, 1);
    dmemcpy(d_dn, dn, dn_need * 8, 1);
    dmemcpy(d_x, x, (size_t) K_GU * 4, 1);

    const int reps = 30;
    /* one warm layer so allocation and page faults are not in the measurement */
    for (int e = 0; e < 8; ++e) {
        d19((const char *) d_gu + e * gu_need, (const float *) d_x, (float *) d_y, K_GU, N_GU, (long long) (K_GU / 256) * 50, 50);
        d42((const char *) d_dn + e * dn_need, (const float *) d_y, (float *) d_a, K_DN, N_DN);
    }
    dsync();

    const double t0 = now();
    for (int r = 0; r < reps; ++r) {
        for (int e = 0; e < 8; ++e) {
            const int r1 = d19((const char *) d_gu + e * gu_need, (const float *) d_x, (float *) d_y,
                               K_GU, N_GU, (long long) (K_GU / 256) * 50, 50);
            const int r2 = d42((const char *) d_dn + e * dn_need, (const float *) d_y, (float *) d_a, K_DN, N_DN);
            if (r1 || r2) { fprintf(stderr, "launch refused rc=%d/%d\n", r1, r2); return 3; }
        }
        if (dsync()) { fprintf(stderr, "sync failed\n"); return 3; }
    }
    const double t1 = now();
    /* Realistic variant: the activation is applied on the host between the two matvec stages, so a layer cannot be one
     * queue -- gate_up, sync, activate, down, sync. This is the number the engine can actually reach. */
    const double t2 = now();
    for (int r = 0; r < reps; ++r) {
        for (int e = 0; e < 8; ++e)
            if (d19((const char *) d_gu + e * gu_need, (const float *) d_x, (float *) d_y, K_GU, N_GU,
                    (long long) (K_GU / 256) * 50, 50)) { fprintf(stderr, "launch refused\n"); return 3; }
        if (dsync()) return 3;
        for (int e = 0; e < 8; ++e)
            if (d42((const char *) d_dn + e * dn_need, (const float *) d_y, (float *) d_a, K_DN, N_DN)) return 3;
        if (dsync()) return 3;
    }
    const double t3 = now();
    const double ms_two = (t3 - t2) / reps;
    const double ms_layer = (t1 - t0) / reps;
    const double gw = 8.0 * ((double) N_GU * K_GU + (double) N_DN * K_DN);
    printf("queued layer (8 gate_up + 8 down, one sync):     %.3f ms/layer, %.1f G weights/s\n", ms_layer,
           gw / (ms_layer / 1e3) / 1e9);
    printf("two-stage layer (sync, activate, sync):          %.3f ms/layer, %.1f G weights/s  <- engine-reachable\n",
           ms_two, gw / (ms_two / 1e3) / 1e9);
    printf("engine cpu: ~110 ms/token over 24 layers = %.1f ms/layer of wall\n", 110.0 / 24.0);
    printf("-> 24 all-expert-resident layers: %.1f ms/token one-sync, %.1f ms two-stage, vs %.0f ms today\n",
           24.0 * ms_layer, 24.0 * ms_two, 110.0);
    return 0;
}
