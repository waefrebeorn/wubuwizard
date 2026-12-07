/* wubu_kv_ssd.h -- file-backed KV block store (SSD tier, G17 piece 1).
 *
 * Slermed shape from MiniMax MFlashKV (MIT, Dec 2026): KV lives in fixed
 * blocks on NVMe; only hot blocks stay in VRAM. Their transport is a custom
 * kernel module + GPU-driven queue pairs; THIS box uses the plain shape:
 * a regular file of fixed-size blocks accessed with pread/pwrite (the
 * LMCache "posix" engine pattern). io_uring fixed buffers + O_DIRECT with
 * 4 KiB alignment is the documented v2 (registered buffers charge
 * RLIMIT_MEMLOCK; offsets/lengths must be block-aligned).
 *
 * Semantics: block i occupies file range [i*block_bytes, (i+1)*block_bytes).
 * Reading a never-written block yields zeros (sparse file). Writes are
 * full-block and atomicity is NOT promised across crashes -- callers that
 * need durability fsync the fd themselves (wubu_kv_ssd_sync).
 */
#ifndef WUBU_KV_SSD_H
#define WUBU_KV_SSD_H

#include <stddef.h>
#include <stdint.h>
#include <pthread.h>

typedef struct {
    int fd;
    size_t block_bytes;
    pthread_mutex_t mtx;
} wubu_kv_ssd_t;

/* Open (create if needed) the store at path. block_bytes must be a nonzero
 * multiple of 512 (sector); 4096 is recommended (NVMe page / O_DIRECT ready).
 * Returns 0 ok, -1 bad args, -2 open failure. */
int wubu_kv_ssd_open(wubu_kv_ssd_t *s, const char *path, size_t block_bytes);

/* Write one full block. Returns 0 ok, -1 bad args, -2 I/O error. */
int wubu_kv_ssd_put(wubu_kv_ssd_t *s, uint64_t block_idx, const void *buf);

/* Read one full block; unwritten regions read as zeros. Returns 0/-1/-2. */
int wubu_kv_ssd_get(wubu_kv_ssd_t *s, uint64_t block_idx, void *buf);

int wubu_kv_ssd_sync(wubu_kv_ssd_t *s);
void wubu_kv_ssd_close(wubu_kv_ssd_t *s);

#endif /* WUBU_KV_SSD_H */
