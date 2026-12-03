/* Residency arena for expert weights: one allocation, slab table keyed by a full 64-bit ident.
 *
 * Why this and not more slots in the per-kernel caches: the model's expert set is 7.25 GB over 88 tensors (measured), which
 * fits in one cudaMalloc with 0.76 GB to spare, while the per-kernel caches key on (ident % SLOTS) and evict each other --
 * the q2_0 cache even shipped a collision bug that silently returned another expert's weights until the oracle gate caught
 * it. One arena, exact idents, no eviction once the set is loaded.
 *
 * Named res_pool, not pool: wubu_cuda_pool_stats already exists in wubu_cuda_quant.cu as a different function, and two
extern "C" definitions of one name is a link error, not a shadow.
 *
 * The arena is a bump allocator: slabs are uploaded once at load and never freed, which is the whole point of residency.
 */
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mutex>

typedef struct {
    long long ident;
    size_t off, bytes;
    int used;
} pent;

#define POOL_SLOTS 16384        /* power of two; linear probing, 88..3072 live entries */

static unsigned char *g_arena;
static size_t g_cap, g_used;
static pent *g_idx;
static int g_count;
static std::mutex g_mtx;

static inline size_t hash_ident(long long id)
{
    unsigned long long h = (unsigned long long) id * 0x9E3779B97F4A7C15ull;
    return (size_t) ((h >> 24) & (POOL_SLOTS - 1));
}

extern "C" int wubu_cuda_res_pool_init(unsigned long long bytes)
{
    std::lock_guard<std::mutex> g(g_mtx);
    if (g_arena) return 0;
    if (bytes == 0) return -2;
    if (cudaMalloc((void **) &g_arena, (size_t) bytes) != cudaSuccess) {
        g_arena = NULL;
        return -1;
    }
    g_cap = (size_t) bytes;
    g_used = 0;
    g_count = 0;
    g_idx = (pent *) calloc(POOL_SLOTS, sizeof(pent));
    if (!g_idx) { cudaFree(g_arena); g_arena = NULL; return -1; }
    return 0;
}

/* Upload once. Returns the device pointer, or NULL on failure. A second put() of the same ident returns the first. */
extern "C" void *wubu_cuda_res_pool_put(long long ident, const void *h, unsigned long long bytes)
{
    if (!h || !bytes) return NULL;
    std::lock_guard<std::mutex> g(g_mtx);
    if (!g_arena) return NULL;

    size_t i = hash_ident(ident);
    for (size_t probe = 0; probe < POOL_SLOTS; ++probe) {
        pent &e = g_idx[i];
        if (e.used && e.ident == ident) return g_arena + e.off;
        if (!e.used) {
            if (g_used + (size_t) bytes > g_cap) return NULL;
            if (cudaMemcpy(g_arena + g_used, h, (size_t) bytes, cudaMemcpyHostToDevice) != cudaSuccess) return NULL;
            e.ident = ident; e.off = g_used; e.bytes = (size_t) bytes; e.used = 1;
            g_used += (size_t) bytes;
            ++g_count;
            return g_arena + e.off;
        }
        i = (i + 1) & (POOL_SLOTS - 1);
    }
    return NULL;
}

/* Look up without uploading: NULL means "not resident", which a caller must treat as a miss and fall back, never as zero. */
extern "C" void *wubu_cuda_res_pool_get(long long ident, unsigned long long *bytes)
{
    if (!g_arena) return NULL;
    size_t i = hash_ident(ident);
    for (size_t probe = 0; probe < POOL_SLOTS; ++probe) {
        const pent &e = g_idx[i];
        if (!e.used) return NULL;
        if (e.ident == ident) { if (bytes) *bytes = (unsigned long long) e.bytes; return g_arena + e.off; }
        i = (i + 1) & (POOL_SLOTS - 1);
    }
    return NULL;
}

extern "C" int wubu_cuda_res_pool_stats(unsigned long long *cap, unsigned long long *used, int *count)
{
    if (cap) *cap = (unsigned long long) g_cap;
    if (used) *used = (unsigned long long) g_used;
    if (count) *count = g_count;
    return 0;
}

extern "C" void wubu_cuda_res_pool_free(void)
{
    std::lock_guard<std::mutex> g(g_mtx);
    if (g_arena) cudaFree(g_arena);
    g_arena = NULL; g_cap = g_used = 0; g_count = 0;
    free(g_idx); g_idx = NULL;
}
