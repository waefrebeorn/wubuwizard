/* wubu_kv_ssd.c -- see wubu_kv_ssd.h. Sync pread/pwrite v1 (posix engine);
 * io_uring fixed-buffer async is v2 once the engine block table exists. */
#include "wubu_kv_ssd.h"

#include <errno.h>
#include <fcntl.h>
#include <string.h>
#include <unistd.h>

int wubu_kv_ssd_open(wubu_kv_ssd_t *s, const char *path, size_t block_bytes)
{
    if (!s || !path || block_bytes == 0 || (block_bytes % 512) != 0) return -1;
    memset(s, 0, sizeof *s);
    s->fd = open(path, O_RDWR | O_CREAT, 0644);
    if (s->fd < 0) return -2;
    s->block_bytes = block_bytes;
    pthread_mutex_init(&s->mtx, NULL);
    return 0;
}

static int full_rw(wubu_kv_ssd_t *s, uint64_t off, void *buf, int wr)
{
    size_t done = 0;
    while (done < s->block_bytes) {
        ssize_t r;
        if (wr) r = pwrite(s->fd, (const char *) buf + done, s->block_bytes - done, (off_t) (off + done));
        else    r = pread(s->fd, (char *) buf + done, s->block_bytes - done, (off_t) (off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -2;
        }
        if (r == 0) {   /* EOF: unwritten sparse region reads as zeros */
            if (!wr) memset((char *) buf + done, 0, s->block_bytes - done);
            break;
        }
        done += (size_t) r;
    }
    return 0;
}

int wubu_kv_ssd_put(wubu_kv_ssd_t *s, uint64_t block_idx, const void *buf)
{
    if (!s || !buf || s->fd < 0) return -1;
    pthread_mutex_lock(&s->mtx);
    const int rc = full_rw(s, block_idx * (uint64_t) s->block_bytes, (void *) buf, 1);
    pthread_mutex_unlock(&s->mtx);
    return rc;
}

int wubu_kv_ssd_get(wubu_kv_ssd_t *s, uint64_t block_idx, void *buf)
{
    if (!s || !buf || s->fd < 0) return -1;
    pthread_mutex_lock(&s->mtx);
    const int rc = full_rw(s, block_idx * (uint64_t) s->block_bytes, buf, 0);
    pthread_mutex_unlock(&s->mtx);
    return rc;
}

int wubu_kv_ssd_sync(wubu_kv_ssd_t *s)
{
    if (!s || s->fd < 0) return -1;
    pthread_mutex_lock(&s->mtx);
    const int rc = fsync(s->fd) == 0 ? 0 : -2;
    pthread_mutex_unlock(&s->mtx);
    return rc;
}

void wubu_kv_ssd_close(wubu_kv_ssd_t *s)
{
    if (!s) return;
    if (s->fd >= 0) close(s->fd);
    s->fd = -1;
    pthread_mutex_destroy(&s->mtx);
}
