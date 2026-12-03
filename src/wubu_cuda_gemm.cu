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
#include <cuda_runtime.h>
#include <stdlib.h>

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

/* ---- host-in / host-out convenience entry: the engine has f32 activations and quantised weights, and no desire to manage
 * device buffers. One owner for the device side, grown on demand, freed at exit.
 *
 * Returns 0 on success, negative on any device failure. The caller times it and decides whether the result is fast enough;
 * this function does not lie about speed. */
static cublasHandle_t g_cb;
static int g_cb_init;
static float *g_dA, *g_dB, *g_dC;
static size_t g_cA, g_cB, g_cC;

static int gemm_reserve(float **buf, size_t *cap, size_t need) {
    if (need <= *cap) return 0;
    if (*buf) { cudaFree(*buf); *buf = 0; *cap = 0; }
    if (cudaMalloc((void **) buf, need * sizeof(float)) != cudaSuccess) { *buf = 0; return -1; }
    *cap = need;
    return 0;
}

extern "C" int wubu_cuda_gemm_f32(const float *A, int M, int K, const float *B, int N, float *C) {
    if (M <= 0 || N <= 0 || K <= 0) return -2;
    if (!g_cb_init) {
        if (cublasCreate(&g_cb) != CUBLAS_STATUS_SUCCESS) return -3;
        g_cb_init = 1;
    }
    const size_t na = (size_t) M * K, nb = (size_t) K * N, nc = (size_t) M * N;
    if (gemm_reserve(&g_dA, &g_cA, na) || gemm_reserve(&g_dB, &g_cB, nb) || gemm_reserve(&g_dC, &g_cC, nc)) return -4;
    if (cudaMemcpy(g_dA, A, na * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return -5;
    if (cudaMemcpy(g_dB, B, nb * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return -6;
    if (wubu_cuda_matmul(g_cb, g_dA, M, K, g_dB, N, g_dC, 1.0f, 0.0f) != 0) return -7;
    if (cudaDeviceSynchronize() != cudaSuccess) return -8;
    if (cudaMemcpy(C, g_dC, nc * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return -9;
    return 0;
}

/* Free the device buffers: called at engine shutdown so valgrind on a short run stays clean. */
extern "C" void wubu_cuda_gemm_release(void) {
    if (g_dA) { cudaFree(g_dA); g_dA = 0; g_cA = 0; }
    if (g_dB) { cudaFree(g_dB); g_dB = 0; g_cB = 0; }
    if (g_dC) { cudaFree(g_dC); g_dC = 0; g_cC = 0; }
    if (g_cb_init) { cublasDestroy(g_cb); g_cb_init = 0; }
}
