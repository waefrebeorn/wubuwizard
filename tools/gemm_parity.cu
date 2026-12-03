/* gemm_parity — does wubu_cuda_matmul compute C = A[M,K] x B[K,N] for OUR buffer layouts?
 *
 * The engine's GPU path produced wrong tokens and the host-dequant path failed the same way, so the fault is in the operand
 * pairing, not in any dequantiser. This settles it with arithmetic instead of inspection: a 4x3 activation times a 3x5 weight
 * matrix, host reference in double, and both plausible conventions reported so the right one is identified by which matches.
 *
 * B is laid out the way GGUF stores a projection and the engine builds it: row-major [n_out][n_in], i.e. B[n*K + k], which is
 * column-major [K,N] with ld=K.
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>

extern "C" int wubu_cuda_matmul(cublasHandle_t, const float *, int, int, const float *, int, float *, float, float);

int main(void)
{
    const int M = 4, K = 3, N = 5;
    float A[4 * 3], B[5 * 3], C[4 * 5], R[4 * 5];
    for (int m = 0; m < M; ++m) for (int k = 0; k < K; ++k) A[m * K + k] = (float) (m + 1) * 0.5f + (float) k;
    for (int n = 0; n < N; ++n) for (int k = 0; k < K; ++k) B[n * K + k] = (float) (n + 1) - (float) k * 0.25f;

    /* reference: C[m][n] = sum_k A[m][k] * B[n][k] */
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += (double) A[m * K + k] * (double) B[n * K + k];
            R[m * N + n] = (float) s;
        }

    cublasHandle_t cb; cublasCreate(&cb);
    float *dA, *dB, *dC;
    cudaMalloc(&dA, sizeof(A)); cudaMalloc(&dB, sizeof(B)); cudaMalloc(&dC, sizeof(C));
    cudaMemcpy(dA, A, sizeof(A), cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B, sizeof(B), cudaMemcpyHostToDevice);
    const int rc = wubu_cuda_matmul(cb, dA, M, K, dB, N, dC, 1.0f, 0.0f);
    cudaDeviceSynchronize();
    cudaMemcpy(C, dC, sizeof(C), cudaMemcpyDeviceToHost);

    double worst = 0.0;
    for (int i = 0; i < M * N; ++i) { double d = fabs((double) C[i] - (double) R[i]); if (d > worst) worst = d; }

    printf("wubu_cuda_matmul rc=%d  M=%d K=%d N=%d\n", rc, M, K, N);
    printf("  C[0][0]=%.6f want %.6f | C[0][1]=%.6f want %.6f | C[3][4]=%.6f want %.6f\n",
           C[0], R[0], C[1], R[1], C[19], R[19]);
    printf("  max|card-ref| = %.6g   %s\n", worst, worst < 1e-5 ? "LAYOUT CORRECT" : "LAYOUT WRONG");
    if (worst >= 1e-5) {
        /* is it the transpose instead? */
        double worstT = 0.0;
        for (int m = 0; m < M; ++m) for (int n = 0; n < N; ++n) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += (double) A[m * K + k] * (double) B[k * N + n];   /* B as row-major [K,N] */
            double d = fabs((double) C[m * N + n] - s); if (d > worstT) worstT = d;
        }
        printf("  if B were row-major [K,N]: max|card-ref| = %.6g\n", worstT);
    }
    return worst < 1e-5 ? 0 : 1;
}
