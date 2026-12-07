/*
 * wubu_dims_gpu.cu -- mirror the host WUBU_DIMS global into the CUDA
 * __constant__ symbol WUBU_DIMS_DEV so device kernels (which cannot read a
 * host global) see the active model dimensions.
 *
 * C11/CUDA, self-contained: only depends on wubu_dims.h.
 */
#include "wubu_dims.h"
#include <stdio.h>

// The device-side constant the kernels read (via the WUBU_DIMS macro under
// __CUDA_ARCH__). Defined exactly once, here. NOTE: in this whole-program
// (no -rdc) build the cross-TU __constant__ mirror does NOT reliably
// register (cudaMemcpyToSymbol: "invalid device symbol"; device reads
// see zeros — proven 2026-12-06). Kernels must take dims as PARAMETERS;
// this mirror is retained only for TUs that already work with it.
extern __constant__ wubu_dims_t WUBU_DIMS_DEV;

/* This TU has no real kernels, so nvcc may emit no fatbin registration at
 * all — then WUBU_DIMS_DEV never registers as a device symbol and every
 * OTHER module referencing it fails to launch ("invalid device symbol",
 * proven 2026-12-06: quant/dequant/attention kernels in cuda_kernels.cu
 * silently never ran). This dummy kernel forces fatbin emission. */
__global__ void wubu_dims_gpu_touch(void) {
    volatile int sink = WUBU_DIMS.d_model;
    (void)sink;
}

// Host-callable: push the current host WUBU_DIMS into device constant memory.
// Safe to call any time the dims change (loader sets them before GPU work).
void wubu_dims_sync_gpu(void) {
    /* Force this TU's module to load/register first: cudaMemcpyToSymbol
     * cannot resolve WUBU_DIMS_DEV until the defining module is loaded
     * ("invalid device symbol" otherwise — sync is called from the loader
     * before any kernel in this module has launched). */
    wubu_dims_gpu_touch<<<1, 1>>>();
    cudaError_t e = cudaMemcpyToSymbol(WUBU_DIMS_DEV, &WUBU_DIMS,
                                       sizeof(wubu_dims_t), 0,
                                       cudaMemcpyHostToDevice);
    if (e != cudaSuccess)
        fprintf(stderr, "wubu_dims_sync_gpu: cudaMemcpyToSymbol failed: %s\n",
                cudaGetErrorString(e));
}
