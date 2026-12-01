/* How much VRAM can this process actually commit, with the desktop running?
 *
 * The feasibility doc says the expert set (6.753 GiB) fits in 7.96 GiB of VRAM. That is arithmetic
 * against the CARD's total; what matters is what a process can get while Cinnamon/Xorg and whatever
 * else holds allocations. This walks down from the full expert set until cudaMalloc succeeds, then
 * keeps the allocation alive and touches it, because a driver will happily hand out an address it
 * cannot back.
 */
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>

int main(void)
{
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    printf("VRAM total %.3f GiB, free %.3f GiB (driver view, this process holding nothing)\n",
           total_b / 1073741824.0, free_b / 1073741824.0);

    /* The expert set, exactly: 6.753 GiB. */
    const size_t expert_set = (size_t)(6.753 * 1073741824.0);
    size_t want = expert_set;
    void *p = nullptr;
    int tries = 0;
    while (want >= (size_t)1 << 30 && cudaMalloc(&p, want) != cudaSuccess) {
        cudaGetLastError();
        want = (size_t)(want * 0.95);
        tries++;
    }
    if (!p) { printf("could not allocate even 1 GiB\n"); return 1; }

    printf("allocated %.3f GiB after %d attempt(s)%s\n", want / 1073741824.0, tries + 1,
           want < expert_set ? "  <-- LESS THAN THE 6.753 GiB EXPERT SET" : "  (expert set fits)");

    /* Commit it: touch every 4 KiB page so the driver must back the whole range. */
    cudaMemset(p, 0, want);
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { printf("memset failed: %s\n", cudaGetErrorString(e)); return 1; }

    cudaMemGetInfo(&free_b, &total_b);
    printf("after committing: free %.3f GiB of %.3f GiB -> this process holds %.3f GiB\n",
           free_b / 1073741824.0, total_b / 1073741824.0,
           (total_b - free_b) / 1073741824.0);

    /* Upload bandwidth at this scale: pageable host memory, 1 GiB at a time. */
    const size_t chunk = (size_t)1 << 30;
    char *h = (char *)malloc(chunk);
    if (!h) { printf("host alloc failed\n"); return 1; }
    cudaEvent_t a0, a1; cudaEventCreate(&a0); cudaEventCreate(&a1);
    cudaEventRecord(a0);
    size_t done = 0;
    for (; done + chunk <= want; done += chunk)
        cudaMemcpy((char *)p + done, h, chunk, cudaMemcpyHostToDevice);
    cudaEventRecord(a1); cudaEventSynchronize(a1);
    float ms = 0; cudaEventElapsedTime(&ms, a0, a1);
    printf("pageable H2D upload %.3f GiB in %.1f ms = %.2f GB/s\n",
           done / 1073741824.0, ms, done / (ms * 1e6));
    printf("=> filling the expert set ahead of time costs ~%.1f s\n",
           (expert_set / 1073741824.0) / (done / (ms * 1e6) / 1.0) );

    cudaFree(p); free(h);
    return 0;
}
