/* Does the resident q8_0 device matvec agree with the CPU on the same bytes?
 *
 * IN2_GPU_Q=1 is the only GPU switch that changes the answer (IDS 149876 220 36838 ... against the oracle's
 * 220 41876 30911), so the fault is in that path. This probe separates the two possible causes instead of guessing:
 * it hands the SAME q8_0 bytes and the SAME activations to the device kernel and to a CPU reference, so a mismatch is
 * the kernel and a match is the engine's plumbing (ident cache, expert offsets, activation layout).
 *
 * Build: gcc -O2 -Iinclude tools/gpu_q8_parity.c -o tools/gpu_q8_parity -ldl -lm
 * Run:   ./tools/gpu_q8_parity lib/libwubu_cuda.so
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <dlfcn.h>

/* ggml q8_0 block: f16 scale + 32 signed bytes, 34 bytes per 32 weights. */
typedef struct { uint16_t d; int8_t qs[32]; } blk_q8_0;

static float f16_to_f32(uint16_t h)
{
    const uint32_t s = (uint32_t) (h >> 15) & 1u;
    const uint32_t e = (uint32_t) (h >> 10) & 0x1fu;
    const uint32_t m = (uint32_t) h & 0x3ffu;
    uint32_t b;
    if (e == 0) {
        if (m == 0) b = s << 31;
        else {
            int ex = -1; uint32_t mm = m;
            while (!(mm & 0x400u)) { mm <<= 1; ++ex; }
            mm &= 0x3ffu;
            b = (s << 31) | ((uint32_t) (127 - 15 - ex) << 23) | (mm << 13);
        }
    } else if (e == 31) {
        b = (s << 31) | 0x7f800000u | (m << 13);
    } else {
        b = (s << 31) | ((e - 15 + 127) << 23) | (m << 13);
    }
    float f; memcpy(&f, &b, 4); return f;
}

static uint16_t f32_to_f16(float f)
{
    uint32_t b; memcpy(&b, &f, 4);
    const uint32_t s = (b >> 31) & 1u;
    int32_t e = (int32_t) ((b >> 23) & 0xffu) - 127 + 15;
    uint32_t m = b & 0x7fffffu;
    if (e <= 0) return (uint16_t) (s << 15);
    if (e >= 31) return (uint16_t) ((s << 15) | 0x7c00u);
    return (uint16_t) ((s << 15) | ((uint32_t) e << 10) | (m >> 13));
}

int main(int argc, char **argv)
{
    const char *so = (argc > 1) ? argv[1] : "lib/libwubu_cuda.so";
    const int K = 256, N = 512;               /* n_in, n_out: real-ish dense projection shape */
    const size_t nb = (size_t) (K / 32);

    srand(12345);
    float *W = (float *) malloc((size_t) N * K * sizeof(float));
    float *x = (float *) malloc((size_t) K * sizeof(float));
    float *y_cpu = (float *) malloc((size_t) N * sizeof(float));
    float *y_gpu = (float *) calloc((size_t) N, sizeof(float));
    blk_q8_0 *Wq = (blk_q8_0 *) calloc((size_t) N * nb, sizeof(blk_q8_0));

    for (int i = 0; i < K; ++i) x[i] = (float) ((rand() % 2001) - 1000) / 1000.0f;
    for (int r = 0; r < N; ++r)
        for (int i = 0; i < K; ++i) W[(size_t) r * K + i] = (float) ((rand() % 2001) - 1000) / 1000.0f;

    /* quantise row-major into q8_0 exactly as ggml does: scale = max|x| / 127, q = round(x / scale) */
    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < K / 32; ++b) {
            blk_q8_0 *blk = &Wq[(size_t) r * nb + b];
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float v = fabsf(W[(size_t) r * K + b * 32 + i]);
                if (v > amax) amax = v;
            }
            const float d = amax / 127.0f;
            blk->d = f32_to_f16(d);
            for (int i = 0; i < 32; ++i) {
                const float v = W[(size_t) r * K + b * 32 + i] / d;
                int q = (int) lrintf(v);
                if (q > 127) q = 127; if (q < -127) q = -127;
                blk->qs[i] = (int8_t) q;
            }
        }
    }

    /* CPU reference over the SAME quantised bytes */
    for (int r = 0; r < N; ++r) {
        double acc = 0.0;
        for (int b = 0; b < K / 32; ++b) {
            const blk_q8_0 *blk = &Wq[(size_t) r * nb + b];
            const float d = f16_to_f32(blk->d);
            for (int i = 0; i < 32; ++i) acc += (double) d * (double) blk->qs[i] * (double) x[b * 32 + i];
        }
        y_cpu[r] = (float) acc;
    }

    void *h = dlopen(so, RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen(%s) failed: %s\n", so, dlerror()); return 2; }
    typedef int (*fn_t)(long long, const void *, unsigned long long, const float *, int, float *, int);
    fn_t mv = (fn_t) dlsym(h, "wubu_cuda_resident_q8_matvec");
    if (!mv) { fprintf(stderr, "no wubu_cuda_resident_q8_matvec: %s\n", dlerror()); return 2; }

    const int rc = mv(0xC0FFEE, Wq, (unsigned long long) N * nb * sizeof(blk_q8_0), x, K, y_gpu, N);
    printf("rc=%d  K=%d N=%d  bytes=%zu\n", rc, K, N, (size_t) N * nb * sizeof(blk_q8_0));

    double mx = 0.0; int at = -1; double nref = 0.0;
    for (int r = 0; r < N; ++r) {
        const double d = fabs((double) y_gpu[r] - (double) y_cpu[r]);
        if (d > mx) { mx = d; at = r; }
        if (fabs((double) y_cpu[r]) > nref) nref = fabs((double) y_cpu[r]);
    }
    printf("cpu[0]=%.6f gpu[0]=%.6f | cpu[1]=%.6f gpu[1]=%.6f\n", y_cpu[0], y_gpu[0], y_cpu[1], y_gpu[1]);
    printf("max|d|=%.6g at row %d (|cpu|max=%.6g) rel=%.3g\n", mx, at, nref, nref > 0 ? mx / nref : mx);
    printf("%s\n", (mx <= 1e-4 * (nref > 1 ? nref : 1)) ? "PARITY OK" : "PARITY FAIL");
    return (mx <= 1e-4 * (nref > 1 ? nref : 1)) ? 0 : 1;
}
