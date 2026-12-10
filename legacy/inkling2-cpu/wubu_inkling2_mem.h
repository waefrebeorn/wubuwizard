/* Allocator contract for the Inkling-2 engine - see src/wubu_inkling2_mem.c for the reason it exists */
#ifndef WUBU_INKLING2_MEM_H
#define WUBU_INKLING2_MEM_H

#include <stddef.h>

/* Idempotent. Pins glibc's mmap/trim thresholds and bounds the arena count so freed scratch returns to the kernel. */
void   in2_pool_boot(void);

/* malloc_trim(0) - the cheap way to hand back whatever the allocator is still holding. */
void   in2_pool_trim(void);

/* mallinfo2 one-liner when WUBU_POOL_TRACE is set: live bytes vs mmapped bytes, i.e. leak vs retention. */
void   in2_pool_stats(const char *tag);

/* Per-thread bump arena: call in2_pool_reset() once per forward pass, then allocate the forward's scratch from here
 * instead of malloc/free. Memory is reused across tokens, so the steady state costs no allocator traffic at all. */
void  *in2_pool_alloc(size_t n);
void   in2_pool_reset(void);
size_t in2_pool_bytes(void);
void   in2_pool_free_all(void);

#endif
