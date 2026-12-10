/* Test: wubu_affinity (Areas J/K — CPU/NUMA pinning + hugepages). */
#include "wubu_affinity.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>

int main(void) {
    int n = wubu_affinity_n_cpus();
    printf("online CPUs = %d\n", n);
    assert(n >= 1);

    /* One CPU per physical core: every chosen CPU must be the lowest thread of its own core.
     * The old "first half of online CPUs" heuristic failed this on an 8P+8E+HT part, where it
     * picked 12 CPUs = 6 cores x 2 hyperthreads. */
    int pinned[64];
    int k = wubu_affinity_pin_pcores(pinned, 64);
    printf("pinned %d physical cores (first core=%d)\n", k, k > 0 ? pinned[0] : -1);
    assert(k > 0);
    for (int i = 0; i < k; i++) {
        char path[96], buf[256];
        snprintf(path, sizeof path,
                 "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", pinned[i]);
        FILE *fp = fopen(path, "r");
        assert(fp != NULL);
        assert(fgets(buf, sizeof buf, fp) != NULL);
        fclose(fp);
        assert(atoi(buf) == pinned[i]);       /* lowest sibling of its core => one per core */
        for (int j = 0; j < i; j++) assert(pinned[j] != pinned[i]);
    }
    printf("numa nodes = %d\n", wubu_numa_node_count());

    /* NUMA alloc + write + read back. */
    size_t bytes = 1 << 20; /* 1 MB */
    float *buf = (float *)wubu_numa_alloc(bytes, 0);
    assert(buf != NULL);
    for (int i = 0; i < (int)(bytes / sizeof(float)); i += 1023) buf[i] = (float)i;
    assert(buf[0] == 0.0f);
    wubu_numa_free(buf);

    /* Hugepage alloc. */
    void *hp = wubu_huge_alloc(1 << 22);
    printf("hugepage alloc %s\n", hp ? "OK" : "FAILED");
    assert(hp != NULL);
    free(hp);

    printf("ALL AFFINITY TESTS PASSED\n");
    return 0;
}
