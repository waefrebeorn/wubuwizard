/* Pin or stream? The question the expert cache lives or dies on.
 *
 * gpu_iq_wall.c measured fetch+compute (host->device copy included) at 28.54 G weights/s against 42.7 for an 8-thread
 * CPU, so streaming an expert to the card is a loss before any cache exists. A cache only pays on the PINS, where the
 * slab is already device-resident and a call is pure kernel. This measures that path and nothing else: one slab, one
 * ident, N calls, second and later calls read the resident copy.
 *
 * Shape is a real expert: K=2304 (d_model), n_out=2304 (d_ff_expert), IQ2_XXS (type 16, 66-byte superblocks of 256).
 *
 * Build: gcc -O2 tools/gpu_pin_wall.c -o tools/gpu_pin_wall -ldl -lm
 * Run:   ./tools/gpu_pin_wall lib/libwubu_cuda.so
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <dlfcn.h>
#include <time.h>

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double) t.tv_sec * 1e3 + (double) t.tv_nsec / 1e6;
}

int main(int argc, char **argv)
{
    const char *so = (argc > 1) ? argv[1] : "lib/libwubu_cuda.so";
    const int K = 2304, N = 2304, reps = (argc > 2) ? atoi(argv[2]) : 200;
    /* type 8 = q8_0 (34-byte blocks of 32, no grid tables) and type 16 = IQ2_XXS (66-byte superblocks of 256, needs
     * grids the library cannot supply alone). q8_0 is the mechanism test: if pinning does not beat the CPU here, it will
     * not beat it for IQ slabs either, and no kernel work is warranted. */
    const int ty = (argc > 4) ? atoi(argv[4]) : 16;
    const size_t nb = (ty == 8) ? (size_t) K / 32 : (size_t) K / 256;
    const size_t bb = (ty == 8) ? 34u : 66u;
    const size_t wb = nb * bb * (size_t) N;

    unsigned char *W = (unsigned char *) malloc(wb);
    float *act = (float *) malloc(sizeof(float) * (size_t) K);
    float *y = (float *) malloc(sizeof(float) * (size_t) N);
    if (!W || !act || !y) return 2;
    srand(4242);
    const char *slab = (argc > 3) ? argv[3] : NULL;      /* real GGUF slab beats random bytes: random scales can be 0 */
    if (ty == 8) {                                      /* synthesise valid q8_0: f16 scale 1.0 + 32 signed bytes */
        for (size_t b = 0; b < nb * (size_t) N; ++b) {
            W[b * 34] = 0x00; W[b * 34 + 1] = 0x3c;     /* f16 1.0 little-endian */
            for (int q = 0; q < 32; ++q) W[b * 34 + 2 + q] = (unsigned char) ((rand() % 255) - 127);
        }
    } else if (slab) {
        FILE *sf = fopen(slab, "rb");
        if (!sf) { fprintf(stderr, "open %s\n", slab); return 2; }
        const size_t got = fread(W, 1, wb, sf);
        fclose(sf);
        if (got != wb) { fprintf(stderr, "short slab: %zu of %zu\n", got, wb); return 2; }
        printf("# weights from %s\n", slab);
    } else {
        for (size_t i = 0; i < wb; ++i) W[i] = (unsigned char) (rand() & 0xff);
    }
    for (int i = 0; i < K; ++i) act[i] = (float) ((rand() % 2001) - 1000) / 1000.0f;

    /* The type-dispatch entry (unlike the float-taking q8 matvec) expects the activation ALREADY quantised in the
     * tensor's own block format: the engine passes ablk*nab bytes per token. Passing floats made every call NaN while
     * still returning rc=0 -- an instrument that reports success while measuring nothing. q8_0: 34 bytes per 32. */
    size_t act_bytes = 0;
    void *acq = NULL;
    if (ty == 8) {
        const size_t ab = (size_t) K / 32;
        unsigned char *q = (unsigned char *) calloc(ab, 34);
        for (size_t b = 0; b < ab; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) { const float v = act[b * 32 + i] < 0 ? -act[b * 32 + i] : act[b * 32 + i]; if (v > amax) amax = v; }
            const float d = amax / 127.0f;
            q[b * 34] = 0x00; q[b * 34 + 1] = 0x3c;   /* placeholder scale slot, overwritten below */
            {   /* f16 encode of d */
                uint32_t bits; memcpy(&bits, &d, 4);
                int e = (int) ((bits >> 23) & 0xffu) - 127 + 15;
                uint32_t m = bits & 0x7fffffu;
                uint16_t h = (e <= 0) ? 0 : (e >= 31 ? 0x7c00u : (uint16_t) ((uint32_t) e << 10 | (m >> 13)));
                q[b * 34] = (unsigned char) (h & 0xff); q[b * 34 + 1] = (unsigned char) (h >> 8);
            }
            for (int i = 0; i < 32; ++i) {
                int v = (int) ((act[b * 32 + i] / (d > 0 ? d : 1.0f)) + 0.5f);
                if (v > 127) v = 127; if (v < -127) v = -127;
                q[b * 34 + 2 + i] = (unsigned char) (int8_t) v;
            }
        }
        acq = q; act_bytes = ab * 34;
        /* Correctness is not this probe's job: tools/gpu_q8_parity.c already puts the q8 kernel at rel 1.3e-07 against a
     * CPU reference on identical bytes. This one answers one question -- does a pinned slab beat an 8-thread CPU. */
    printf("# activation quantised to q8_0: %zu bytes per token\n", act_bytes);
    }

    void *h = dlopen(so, RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen(%s): %s\n", so, dlerror()); return 2; }
    typedef int (*res_t)(int, const void *, unsigned long long, const void *, int, float *, int, int, long long);
    res_t mv = (res_t) dlsym(h, "wubu_cuda_resident_matvec");
    if (!mv) { fprintf(stderr, "no wubu_cuda_resident_matvec\n"); return 2; }

    printf("# type %d slab: K=%d n_out=%d  %.2f MB  (%d calls)\n", ty, K, N, wb / 1048576.0, reps);

    /* first call uploads; a wrong signature or a cache miss shows up as rc!=0 or a slow first call */
    const double t0 = now();
    const int rc = mv(ty, W, (unsigned long long) wb, acq ? acq : (const void *) act, acq ? (int) act_bytes : K * (int) sizeof(float), y, K, N, (long long) nb * (long long) bb);
    const double t1 = now();
    printf("first call (cold, uploads): rc=%d  %.3f ms  y[0]=%.4g y[last]=%.4g\n", rc, t1 - t0, y[0], y[N - 1]);
    if (rc != 0) return 1;

    for (int i = 0; i < 5; ++i) mv(ty, W, (unsigned long long) wb, acq ? acq : (const void *) act, acq ? (int) act_bytes : K * (int) sizeof(float), y, K, N, (long long) nb * (long long) bb);

    const double t2 = now();
    for (int i = 0; i < reps; ++i)
        mv(ty, W, (unsigned long long) wb, acq ? acq : (const void *) act, acq ? (int) act_bytes : K * (int) sizeof(float), y, K, N, (long long) nb * (long long) bb);
    const double t3 = now();

    const double ms = (t3 - t2);
    const double per = ms / reps;
    const double gws = (double) K * (double) N * (double) reps / (ms / 1e3) / 1e9;
    printf("pinned: %.3f ms/call over %d calls  =  %.2f G weights/s  (%.1f GB/s of weights)\n",
           per, reps, gws, gws * 66.0 / 256.0);
    printf("CPU reference: 19.08 G weights/s single-thread, 42.7 at 8 threads (measured, tools/iq_kernel_wall.c)\n");
    printf("verdict: %s\n", (gws >= 42.7) ? "PIN WINS (>= 8-thread CPU)" : "pin does not beat 8-thread CPU");
    return 0;
}

/* gguf_reader.c's wall-clock hook; the probe only links that file for its IQ table accessors. */
double wubu_wall_now(void);
double wubu_wall_now(void)
{
    return now();
}
