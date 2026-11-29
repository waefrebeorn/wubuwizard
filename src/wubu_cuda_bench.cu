/* wubu_cuda_bench.cu -- the shape/launch/transfer sweeps, split out of wubu_cuda_quant.cu.
 *
 * These are dev instruments, not engine paths: nothing in the model calls them. They were
 * the largest contiguous self-contained region in the file (315 lines) and the natural
 * first candidate for a second device translation unit.
 */
#include "wubu_cuda_shared.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Shape sweep: the engine's o-projection (3840 columns, K=3072) reaches only 18 GB/s
 * while the FFN shape reaches 82-100. Measure the kernel alone at each shape used by the
 * 12B model, so "shape" and "serialisation" stop being guesses. */
WUBU_EXPORT int wubu_cuda_bench_shapes(void)
{
    static const struct { int n_cols, K; const char *name; } shapes[] = {
        { 15360, 3840, "ffn gate/up/down" },
        {  3840, 3072, "attn out (o proj)" },
        {  3072, 3840, "attn q" },
        {  1024, 3840, "attn k/v" },
    };
    for (int s = 0; s < 4; ++s) {
        const int N = shapes[s].n_cols, K = shapes[s].K;
        const int cbytes = 82 * (K / QK_K);
        const size_t wb = (size_t)N * cbytes;
        uint8_t *h_w = (uint8_t *)malloc(wb);
        float *h_x = (float *)malloc(sizeof(float) * K);
        float *h_y = (float *)malloc(sizeof(float) * N);
        if (!h_w || !h_x || !h_y) return -1;
        memset(h_w, 0x44, wb);
        for (int i = 0; i < K; ++i) h_x[i] = (float)(i % 9) * 0.02f;
        void *d_w[3] = { NULL, NULL, NULL }, *d_x = NULL, *d_q8 = NULL;
        float *d_y = NULL;
        int ok = 1;
        for (int b = 0; b < 3; ++b) {
            if (cudaMalloc(&d_w[b], wb) != cudaSuccess) { ok = 0; break; }
            cudaMemcpy(d_w[b], h_w, wb, cudaMemcpyHostToDevice);
        }
        if (ok && cudaMalloc((void **)&d_x, sizeof(float) * K) != cudaSuccess) ok = 0;
        if (ok && cudaMalloc(&d_q8, (size_t)(K / QK_K + 1) * 292) != cudaSuccess) ok = 0;
        if (ok && cudaMalloc((void **)&d_y, sizeof(float) * N) != cudaSuccess) ok = 0;
        if (ok) {
            cudaMemcpy(d_x, (const void *)h_x, sizeof(float) * K, cudaMemcpyHostToDevice);
            quantize_q8k_kernel<<<K / QK_K, 32>>>((const float *)d_x, (c_q8_k *)d_q8, K, 0, 0);
            const int wpb = 8;
            const int blocks = (N + wpb - 1) / wpb;
            cudaDeviceSynchronize();
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            const int iters = 50;
            cudaEventRecord(e0);
            for (int it = 0; it < iters; ++it)
                iq2s_matvec_v3_kernel<<<blocks, wpb * 32>>>((const uint8_t *)d_w[it % 3],
                    (const c_q8_k *)d_q8, d_y, cbytes, K / QK_K, N);
            cudaEventRecord(e1); cudaEventSynchronize(e1);
            float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
            const double per = ms / iters;
            printf("[SHAPE] %-18s N=%5d K=%4d  %.3f ms  %.1f GB/s  (%.1f MB)\n",
                   shapes[s].name, N, K, per, (double)wb / per / 1e6, (double)wb / 1e6);
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }
        for (int b = 0; b < 3; ++b) if (d_w[b]) cudaFree(d_w[b]);
        if (d_x) cudaFree(d_x);
        if (d_q8) cudaFree(d_q8);
        if (d_y) cudaFree(d_y);
        free(h_w); free(h_x); free(h_y);
    }
    return 0;
}

/* Host<->device transfer cost for the per-matvec vectors (12 KB up, 15 KB down), pageable
 * versus pinned. The o-projection spends ~0.21 ms per layer in upload + q8k + submit +
 * download, so the fraction that is transfer setup decides whether pinned staging is
 * worth the extra code. */
WUBU_EXPORT int wubu_cuda_bench_xfer(int iters)
{
    const int nu = 3072;   /* floats uploaded per matvec (hidden)      */
    const int nd = 3840;   /* floats downloaded per matvec (out cols)  */
    float *h_u = (float *)malloc(sizeof(float) * nu);
    float *h_d = (float *)malloc(sizeof(float) * nd);
    float *h_u_pin = NULL, *h_d_pin = NULL;
    void *d_u = NULL, *d_d = NULL;
    if (!h_u || !h_d) return -1;
    for (int i = 0; i < nu; ++i) h_u[i] = (float)i;
    if (cudaMalloc(&d_u, sizeof(float) * nu) != cudaSuccess) return -2;
    if (cudaMalloc(&d_d, sizeof(float) * nd) != cudaSuccess) return -2;
    cudaHostAlloc((void **)&h_u_pin, sizeof(float) * nu, cudaHostAllocDefault);
    cudaHostAlloc((void **)&h_d_pin, sizeof(float) * nd, cudaHostAllocDefault);

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);

    /* pageable, one upload + one download, as the engine does it today */
    cudaEventRecord(e0);
    for (int it = 0; it < iters; ++it) {
        cudaMemcpy(d_u, h_u, sizeof(float) * nu, cudaMemcpyHostToDevice);
        cudaMemcpy(h_d, d_d, sizeof(float) * nd, cudaMemcpyDeviceToHost);
    }
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
    const double pageable = ms / iters;

    /* pinned + async on one stream, single sync at the end of the pair */
    cudaStream_t st;
    cudaStreamCreate(&st);
    cudaEventRecord(e0);
    for (int it = 0; it < iters; ++it) {
        memcpy(h_u_pin, h_u, sizeof(float) * nu);
        cudaMemcpyAsync(d_u, h_u_pin, sizeof(float) * nu, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(h_d_pin, d_d, sizeof(float) * nd, cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        memcpy(h_d, h_d_pin, sizeof(float) * nd);
    }
    cudaEventRecord(e1); cudaEventSynchronize(e1);
    cudaEventElapsedTime(&ms, e0, e1);
    const double pinned = ms / iters;

    printf("[XFER] up %d B + down %d B: pageable %.3f ms, pinned+async %.3f ms (%.1fx)\n",
           nu * 4, nd * 4, pageable, pinned, pageable / (pinned > 0 ? pinned : 1e-9));
    printf("[XFER] at 202 matvecs/token that is %.1f ms vs %.1f ms\n",
           pageable * 202.0, pinned * 202.0);

    cudaStreamDestroy(st);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFreeHost(h_u_pin); cudaFreeHost(h_d_pin);
    cudaFree(d_u); cudaFree(d_d);
    free(h_u); free(h_d);
    return 0;
}

/* Launch-shape sweep for the IQ2_S warp-per-column kernel: the same matvec at
 * different warps-per-block, to see whether the 76 GB/s streaming rate is a
 * concurrency limit (fixable by launch shape) or a per-warp read pattern limit
 * (needs a different kernel). */
static double ev_ms(cudaEvent_t a, cudaEvent_t b)
{
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, a, b);
    return (double)ms;
}

/* Is the short-K wide-N shape (the o-projection: K=2560, N=3840) limited by the kernel or
 * by the round trip? Three rotating buffers so streaming is not masked by L2. */
WUBU_EXPORT int wubu_cuda_bench_oproj(int iters)
{
    const int K = 2560, N = 3840;
    const int nb = K / QK_K;
    const size_t row = (size_t)nb * 82;
    enum { NBUF = 48 };   /* 48 separate 3.1 MB allocations, like the engine's tensors */
    void *d_w[NBUF];
    float *h_x = NULL, *d_x = NULL, *d_y = NULL, *h_y = NULL;
    void *d_q8 = NULL;
    if (iters <= 0) iters = 20;
    for (int i = 0; i < NBUF; ++i) d_w[i] = NULL;
    for (int i = 0; i < NBUF; ++i)
        if (cudaMalloc(&d_w[i], row * N) != cudaSuccess) return -1;
    if (cudaHostAlloc((void **)&h_x, sizeof(float) * K, cudaHostAllocDefault) != cudaSuccess) return -1;
    if (cudaHostAlloc((void **)&h_y, sizeof(float) * N, cudaHostAllocDefault) != cudaSuccess) return -1;
    if (cudaMalloc(&d_x, sizeof(float) * K) != cudaSuccess) return -1;
    if (cudaMalloc(&d_y, sizeof(float) * N) != cudaSuccess) return -1;
    if (cudaMalloc(&d_q8, (size_t)(nb + 1) * sizeof(c_q8_k)) != cudaSuccess) return -1;
    for (int i = 0; i < K; ++i) h_x[i] = (float)i * 0.001f;
    for (int i = 0; i < NBUF; ++i) {
        uint8_t *blk = (uint8_t *)malloc(row * N);
        for (size_t b = 0; b < row * N; ++b) blk[b] = (uint8_t)(b * 2654435761u);
        cudaMemcpy(d_w[i], blk, row * N, cudaMemcpyHostToDevice);
        free(blk);
    }
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    double up = 0, q8t = 0, kern = 0, down = 0;
    for (int it = 0; it < iters; ++it) {
        cudaEventRecord(e0);
        cudaMemcpyAsync(d_x, h_x, sizeof(float) * K, cudaMemcpyHostToDevice);
        cudaEventRecord(e1); cudaEventSynchronize(e1); up += ev_ms(e0, e1);
        cudaEventRecord(e0);
        quantize_q8k_kernel<<<nb, 32>>>(d_x, (c_q8_k *)d_q8, K, 0, 0);
        cudaEventRecord(e1); cudaEventSynchronize(e1); q8t += ev_ms(e0, e1);
        cudaEventRecord(e0);
        const int wpb = 8, blocks = (N + wpb - 1) / wpb;
        iq2s_matvec_v3_kernel<<<blocks, wpb * 32>>>((const uint8_t *)d_w[it % NBUF],
                                                    (const c_q8_k *)d_q8, d_y, (int64_t)row, nb, N);
        cudaEventRecord(e1); cudaEventSynchronize(e1); kern += ev_ms(e0, e1);
        cudaEventRecord(e0);
        cudaMemcpyAsync(h_y, d_y, sizeof(float) * N, cudaMemcpyDeviceToHost);
        cudaEventRecord(e1); cudaEventSynchronize(e1); down += ev_ms(e0, e1);
    }
    const double total = up + q8t + kern + down;
    printf("[BENCH] %d iters oproj %dx%d: upload %.3f, q8k %.3f, kernel %.3f, download %.3f ms;"
           " total %.3f ms/call; kernel rate %.1f GB/s; at 48 calls/token %.1f ms\n",
           iters, K, N, up / iters, q8t / iters, kern / iters, down / iters, total / iters,
           ((double)row * N / (kern / iters)) / 1e6, total / iters * 48.0);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    for (int i = 0; i < NBUF; ++i) cudaFree(d_w[i]);
    cudaFreeHost(h_x); cudaFreeHost(h_y); cudaFree(d_x); cudaFree(d_y); cudaFree(d_q8);
    return 0;
}

WUBU_EXPORT int wubu_cuda_bench_wpb(void)
{
    const int K = 3840, N = 15360;
    const int cbytes = 82 * (K / QK_K);
    const size_t wb = (size_t)N * cbytes;
    uint8_t *h_w = (uint8_t *)malloc(wb);
    float *h_x = (float *)malloc(sizeof(float) * K);
    float *h_y = (float *)malloc(sizeof(float) * N);
    if (!h_w || !h_x || !h_y) return -1;
    memset(h_w, 0x33, wb);
    for (int i = 0; i < K; ++i) h_x[i] = (float)(i % 11) * 0.02f;

    void *d_w[3] = { NULL, NULL, NULL };
    void *d_x = NULL, *d_q8 = NULL;
    float *d_y = NULL;
    for (int b = 0; b < 3; ++b) {
        if (cudaMalloc(&d_w[b], wb) != cudaSuccess) return -2;
        cudaMemcpy(d_w[b], h_w, wb, cudaMemcpyHostToDevice);
    }
    if (cudaMalloc((void **)&d_x, sizeof(float) * K) != cudaSuccess) return -2;
    if (cudaMalloc(&d_q8, (size_t)(K / QK_K + 1) * 292) != cudaSuccess) return -2;
    if (cudaMalloc((void **)&d_y, sizeof(float) * N) != cudaSuccess) return -2;
    cudaMemcpy(d_x, (const void *)h_x, sizeof(float) * K, cudaMemcpyHostToDevice);
    quantize_q8k_kernel<<<K / QK_K, 32>>>((const float *)d_x, (c_q8_k *)d_q8, K, 0, 0);


    const int wpbs[4] = { 2, 4, 8, 16 };
    for (int c = 0; c < 4; ++c) {
        const int wpb = wpbs[c];
        const int blocks = (N + wpb - 1) / wpb;
        iq2s_matvec_v3_kernel<<<blocks, wpb * 32>>>((const uint8_t *)d_w[0], (const c_q8_k *)d_q8,
                                                    d_y, cbytes, K / QK_K, N);
        cudaDeviceSynchronize();
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        const int iters = 30;
        cudaEventRecord(e0);
        for (int it = 0; it < iters; ++it)
            iq2s_matvec_v3_kernel<<<blocks, wpb * 32>>>((const uint8_t *)d_w[it % 3], (const c_q8_k *)d_q8,
                                                        d_y, cbytes, K / QK_K, N);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        const double per = ms / iters;
        printf("[WPB] warps/block=%2d blocks=%5d  %.3f ms/call  %.1f GB/s\n",
               wpb, blocks, per, (double)wb / per / 1e6);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }

    for (int b = 0; b < 3; ++b) cudaFree(d_w[b]);
    cudaFree(d_x); cudaFree(d_q8); cudaFree(d_y);
    free(h_w); free(h_x); free(h_y);
    return 0;
}

WUBU_EXPORT int wubu_cuda_bench_stages(int iters)
{
    const int K = 3840, N = 15360;
    const int cbytes = 82 * (K / QK_K);
    const size_t wb = (size_t)N * cbytes;
    uint8_t *h_w = (uint8_t *)malloc(wb);
    float *h_x = (float *)malloc(sizeof(float) * K);
    float *h_y = (float *)malloc(sizeof(float) * N);
    if (!h_w || !h_x || !h_y) { free(h_w); free(h_x); free(h_y); return -1; }
    memset(h_w, 0x21, wb);
    for (int i = 0; i < K; ++i) h_x[i] = (float)(i % 13) * 0.01f;

    /* Three distinct weight buffers, rotated, so consecutive iterations never hit
     * L2: a single buffer re-read 20 times reports ~240 GB/s and hides the real
     * streaming rate (which is what the engine actually gets). */
    void *d_w3[3] = { NULL, NULL, NULL };
    void *d_w = NULL, *d_x = NULL, *d_q8 = NULL;
    float *d_y = NULL;
    for (int b = 0; b < 3; ++b) {
        if (cudaMalloc(&d_w3[b], wb) != cudaSuccess) return -2;
        cudaMemcpy(d_w3[b], h_w, wb, cudaMemcpyHostToDevice);
    }
    if (cudaMalloc(&d_w, wb) != cudaSuccess) { free(h_w); free(h_x); free(h_y); return -2; }
    if (cudaMalloc((void **)&d_x, sizeof(float) * K) != cudaSuccess) return -2;
    if (cudaMalloc(&d_q8, (size_t)(K / QK_K + 1) * 292) != cudaSuccess) return -2;
    if (cudaMalloc(&d_y, sizeof(float) * N) != cudaSuccess) return -2;
    cudaMemcpy(d_w, h_w, wb, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    double t_up = 0, t_q8 = 0, t_k = 0, t_dn = 0;

    for (int it = 0; it < iters; ++it) {
        cudaEventRecord(e0);
        cudaMemcpy(d_x, (const void *)h_x, sizeof(float) * K, cudaMemcpyHostToDevice);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms = 0; cudaEventElapsedTime(&ms, e0, e1); t_up += ms;

        cudaEventRecord(e0);
        /* Same shape the engine uses (one warp per K-block); the earlier 1-block
         * launch made q8k look 10x more expensive than it is. */
        quantize_q8k_kernel<<<K / QK_K, 32>>>((const float *)d_x, (c_q8_k *)d_q8, K, 0, 0);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        cudaEventElapsedTime(&ms, e0, e1); t_q8 += ms;

        cudaEventRecord(e0);
        iq2s_matvec_v3_kernel<<<(N + 7) / 8, 8 * 32>>>((const uint8_t *)d_w3[it % 3], (const c_q8_k *)d_q8,
                                                       d_y, cbytes, K / QK_K, N);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        cudaEventElapsedTime(&ms, e0, e1); t_k += ms;

        cudaEventRecord(e0);
        cudaMemcpy(h_y, d_y, sizeof(float) * N, cudaMemcpyDeviceToHost);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        cudaEventElapsedTime(&ms, e0, e1); t_dn += ms;
    }
    printf("[BENCH] %d iters of %dx%d IQ2_S: upload %.3f ms, q8k %.3f ms, kernel %.3f ms, download %.3f ms\n",
           iters, N, K, t_up / iters, t_q8 / iters, t_k / iters, t_dn / iters);
    {
        const double per = (t_up + t_q8 + t_k + t_dn) / iters;
        printf("[BENCH] total %.3f ms/call; at 336 calls/token that is %.1f ms\n", per, per * 336.0);
        printf("[BENCH] effective streaming rate %.1f GB/s (%.1f MB per call)\n",
               (double)wb / (t_k / iters) / 1e6, (double)wb / 1e6);
    }

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_q8); cudaFree(d_y);
    free(h_w); free(h_x); free(h_y);
    return 0;
}
