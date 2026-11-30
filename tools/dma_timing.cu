/* dma_timing -- what a copy costs, by itself, at the sizes the engine actually moves.
 *
 * The engine's per-call cost was quoted as "396 us" and then "345 us" without ever separating the copy from the kernel.
 * This measures the three pieces independently at real sizes: activation in (K floats), result out (n_out floats), and a
 * head-sized result. Pinned vs pageable, because the driver stages pageable buffers through its own pinned memory and
 * that is where the difference lives.
 *
 * usage: dma_timing [reps]
 */
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

static float ms_of(cudaEvent_t a, cudaEvent_t b) { float m = 0.f; cudaEventElapsedTime(&m, a, b); return m; }

static void bench(const char *label, size_t bytes, int pinned, int reps, int h2d)
{
    void *h = NULL, *d = NULL;
    if (pinned) { if (cudaHostAlloc(&h, bytes, cudaHostAllocDefault) != cudaSuccess) { printf("%-28s alloc failed\n", label); return; } }
    else        { h = malloc(bytes); }
    if (cudaMalloc(&d, bytes) != cudaSuccess) { printf("%-28s dmalloc failed\n", label); return; }
    if (h && !pinned) memset(h, 0, bytes);
    cudaStream_t s; cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);

    /* warm */
    for (int i = 0; i < 5; ++i) {
        if (h2d) cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, s);
        else     cudaMemcpyAsync(h, d, bytes, cudaMemcpyDeviceToHost, s);
    }
    cudaStreamSynchronize(s);

    cudaEventRecord(e0, s);
    for (int i = 0; i < reps; ++i) {
        if (h2d) cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, s);
        else     cudaMemcpyAsync(h, d, bytes, cudaMemcpyDeviceToHost, s);
    }
    cudaEventRecord(e1, s);
    cudaStreamSynchronize(s);
    const double ms = ms_of(e0, e1) / reps;
    const double gbs = (bytes / 1e9) / (ms / 1e3);
    printf("%-30s %8.1f KB  %8.2f us  %7.1f GB/s\n", label, bytes / 1024.0, ms * 1000.0, gbs);

    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaStreamDestroy(s); cudaFree(d);
    if (pinned) cudaFreeHost(h); else free(h);
}

int main(int argc, char **argv)
{
    const int reps = (argc > 1) ? atoi(argv[1]) : 200;
    printf("DMA timing, %d reps each, sizes taken from the engine's own calls\n", reps);
    printf("--- activation in (H2D): K floats\n");
    bench("H2D pageable  K=2304", 2304 * 4, 0, reps, 1);
    bench("H2D pinned    K=2304", 2304 * 4, 1, reps, 1);
    printf("--- result out (D2H): n_out floats\n");
    bench("D2H pageable  n_out=1024", 1024 * 4, 0, reps, 0);
    bench("D2H pinned    n_out=1024", 1024 * 4, 1, reps, 0);
    bench("D2H pageable  n_out=3072", 3072 * 4, 0, reps, 0);
    bench("D2H pinned    n_out=3072", 3072 * 4, 1, reps, 0);
    bench("D2H pinned    n_out=201024", 201024 * 4, 1, reps, 0);
    printf("--- a whole weight tensor, for scale comparison\n");
    bench("H2D pinned    5.81 MB (Q6_K)", 5810000, 1, reps / 4, 1);
    return 0;
}
