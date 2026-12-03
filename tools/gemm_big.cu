/* gemm_big -- wubu_cuda_gemm_f32 at the shape the engine actually uses, away from the engine.
 *
 * The engine's card path segfaults on the first projection (ty=14, nt=256, 3072x2304) after proving the weight region readable at both
 * ends, so the fault is inside this entry point or the dequant loop above it. This calls the entry point alone, with a known answer
 * (A = all ones, B = identity-ish rows), so a crash here is the function and a wrong number here is the operand layout.
 *
 *   ./gemm_big [M] [N] [K]
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

extern "C" int wubu_cuda_gemm_f32(const float *, int, int, const float *, int, float *);

int main(int argc, char **argv)
{
    const int M = argc > 1 ? atoi(argv[1]) : 256;
    const int N = argc > 2 ? atoi(argv[2]) : 3072;
    const int K = argc > 3 ? atoi(argv[3]) : 2304;
    printf("gemm_f32 M=%d N=%d K=%d  (A %d floats, B %d floats, C %d floats)\n", M, N, K, M * K, N * K, M * N);

    float *A = (float *) malloc(sizeof(float) * (size_t) M * K);
    float *B = (float *) malloc(sizeof(float) * (size_t) N * K);
    float *C = (float *) malloc(sizeof(float) * (size_t) M * N);
    if (!A || !B || !C) return 2;
    for (size_t i = 0; i < (size_t) M * K; ++i) A[i] = 1.0f;          /* every activation 1.0 */
    for (size_t i = 0; i < (size_t) N * K; ++i) B[i] = 1.0f / (float) K; /* each output should be exactly 1.0 */
    for (size_t i = 0; i < (size_t) M * N; ++i) C[i] = -12345.0f;      /* sentinel: a value left here means C untouched */

    printf("  calling (this is where the engine dies)...\n"); fflush(stdout);
    const int rc = wubu_cuda_gemm_f32(A, M, K, B, N, C);
    printf("  rc=%d (0 = success)\n", rc); fflush(stdout);

    double worst = 0.0; int touched = 0;
    for (size_t i = 0; i < (size_t) M * N; ++i) {
        if (C[i] != -12345.0f) ++touched;
        const double d = fabs((double) C[i] - 1.0);
        if (d > worst) worst = d;
    }
    printf("  C[0]=%.6f C[last]=%.6f  cells written=%zu/%zu  max|C-1| = %.6g\n",
           C[0], C[(size_t) M * N - 1], (size_t) touched, (size_t) M * N, worst);
    printf("  VERDICT: %s\n",
           (touched == (size_t) M * N && worst < 1e-3) ? "entry point correct at engine shape"
                                                       : "entry point WRONG at engine shape");
    free(A); free(B); free(C);
    return 0;
}
