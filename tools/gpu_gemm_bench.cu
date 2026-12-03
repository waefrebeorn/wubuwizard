/* gpu_gemm_bench — does the card's GEMM actually pay, at the shape prefill needs?
 *
 * Calls the engine's own wrapper (wubu_cuda_matmul in libwubu_cuda.so, cuda_kernels.cu:29) rather than a lookalike, because the
 * whole point is whether *that* code path is fast. Shape is a prefill tile: M=1024 prompt tokens against a 2304x2304 projection,
 * which is one of the 96 dense projections the CPU does at 16.7 tok/s.
 *
 * usage: gpu_gemm_bench [M] [N] [K] [iters]
 */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <dlfcn.h>
#include <cublas_v2.h>

extern "C" int wubu_cuda_matmul(cublasHandle_t, const float *, int, int, const float *, int, float *, float, float);
typedef int (*matmul_fn)(cublasHandle_t, const float *, int, int, const float *, int, float *, float, float);

static double now(void)
{
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + 1e-9 * (double) ts.tv_nsec;
}

int main(int argc, char **argv)
{
    const int M = (argc > 1) ? atoi(argv[1]) : 1024;
    const int N = (argc > 2) ? atoi(argv[2]) : 2304;
    const int K = (argc > 3) ? atoi(argv[3]) : 2304;
    const int iters = (argc > 4) ? atoi(argv[4]) : 10;

    /* dlopen the SHIPPED library: this is the check that failed when wubu_cuda_matmul was in cuda_kernels.o but unlinked. */
    void *h = dlopen("lib/libwubu_cuda.so", RTLD_NOW);
    if (!h) h = dlopen("./libwubu_cuda.so", RTLD_NOW);
    if (!h) { fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
    matmul_fn mm = (matmul_fn) dlsym(h, "wubu_cuda_matmul");
    if (!mm) { fprintf(stderr, "dlsym: %s\n", dlerror()); return 2; }

    cublasHandle_t cb;
    if (cublasCreate(&cb) != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cublasCreate failed\n"); return 2; }

    const size_t na = (size_t) M * K, nb = (size_t) K * N, nc = (size_t) M * N;
    float *dA, *dB, *dC;
    if (cudaMalloc(&dA, na * 4) || cudaMalloc(&dB, nb * 4) || cudaMalloc(&dC, nc * 4)) {
        fprintf(stderr, "cudaMalloc failed\n"); return 2; }
    cudaMemset(dA, 0x3c, na * 4); cudaMemset(dB, 0x3c, nb * 4); cudaMemset(dC, 0, nc * 4);

    const double flops = 2.0 * (double) M * (double) N * (double) K;

    mm(cb, dA, M, K, dB, N, dC, 1.0f, 0.0f);   /* warm */
    cudaDeviceSynchronize();
    double t0 = now();
    for (int i = 0; i < iters; ++i) mm(cb, dA, M, K, dB, N, dC, 1.0f, 0.0f);
    cudaDeviceSynchronize();
    const double tf = (now() - t0) / iters;

    cublasSetMathMode(cb, CUBLAS_TF32_TENSOR_OP_MATH);
    mm(cb, dA, M, K, dB, N, dC, 1.0f, 0.0f);   /* warm */
    cudaDeviceSynchronize();
    t0 = now();
    for (int i = 0; i < iters; ++i) mm(cb, dA, M, K, dB, N, dC, 1.0f, 0.0f);
    cudaDeviceSynchronize();
    const double tt = (now() - t0) / iters;

    printf("GEMM M=%d N=%d K=%d  (%.1f GFLOP)\n", M, N, K, flops / 1e9);
    printf("  f32       %7.3f ms   %6.1f GFLOP/s   %.1f GMAC/s\n", tf * 1e3, flops / tf / 1e9, flops / 2 / tf / 1e9);
    printf("  TF32      %7.3f ms   %6.1f GFLOP/s   %.1f GMAC/s\n", tt * 1e3, flops / tt / 1e9, flops / 2 / tt / 1e9);
    printf("  CPU ref   2304x2304 x1024 at 16.7 tok/s prefill ~ 57 GMAC/s aggregate\n");
    return 0;
}
