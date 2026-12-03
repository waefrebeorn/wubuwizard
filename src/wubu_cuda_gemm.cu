/* wubu_cuda_gemm.cu — the one owner of the GGUF-layout GEMM.
 *
 * Moved here from src/cuda_kernels.cu, where it had been written, compiled into an object on Nov 30, and then never linked into
 * libwubu_cuda.so: `nm -D lib/libwubu_cuda.so` listed 104 wubu_cuda_* symbols and none of them this one, so dlsym failed and every
 * GPU experiment in that session went through the per-type GEMV lanes instead -- never touching the only path with tensor-core
 * throughput. Measured through this wrapper at the prefill tile (1024x2304x2304): 2333 GFLOP/s f32, 2427 TF32, i.e. 1167-1213 GMAC/s
 * against the CPU engine's 57 GMAC/s.
 *
 * The layout handling is the whole point and must not be "simplified": GGUF stores a projection as [K,N] column-major (B_col[k][n] at
 * index k + n*K) while activations are row-major [M,K]. The call below is the correct pairing -- op(A)=T, op(B)=N, both with ld=K.
 */
#include <cublas_v2.h>

extern "C" int wubu_cuda_matmul(cublasHandle_t handle,
                                const float *A, int M, int K,
                                const float *B, int N,
                                float *C, float alpha, float beta) {
    // A is [M,K] row-major: A_row[m][k] at index m*K + k.
    // B is [K,N] column-major (GGUF layout): B_col[k][n] at index k + n*K.
    // C is [M,N] row-major output: C_row[m][n] = sum_k A_row[m][k] * B_col[k][n].
    //
    // In column-major terms:
    //   A_col[K,M] = A_row[M,K]^T  (ld=K)
    //   B_col[K,N] = stored as-is   (ld=K)
    //   Desired: C_col[N,M] = B_col^T[N,K] @ A_col[K,M]
    return cublasSgemm(handle,
                       CUBLAS_OP_T, CUBLAS_OP_N,
                       N, M, K,
                       &alpha,
                       B, K,   // B is [K,N] col-major, transposed -> B^T[N,K], ld=K
                       A, K,   // A is [M,K] row-major -> A_col[K,M], ld=K
                       &beta,
                       C, N);  // C is M x N row-major -> C_col[N,M], ld=N
}
