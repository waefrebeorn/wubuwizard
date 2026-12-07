/* test_kv_ssd.c -- gates for the file-backed KV block store (wubu_kv_ssd.c):
 * round-trip, sparse zero blocks, overwrite, persistence across reopen. */
#include "wubu_kv_ssd.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int g_pass, g_fail;
#define CHECK(cond, ...) do { \
    if (cond) { ++g_pass; } else { ++g_fail; \
        fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } \
} while (0)

#define PATH "/tmp/wubu_kv_ssd_test.bin"
#define BB 4096

static void fill(unsigned char *b, unsigned seed)
{
    for (int i = 0; i < BB; ++i) b[i] = (unsigned char) ((seed + (unsigned) i * 31u) & 0xFFu);
}

int main(void)
{
    unlink(PATH);
    wubu_kv_ssd_t s;
    unsigned char *a = (unsigned char *) malloc(BB);
    unsigned char *b = (unsigned char *) malloc(BB);
    unsigned char *z = (unsigned char *) calloc(1, BB);
    CHECK(a && b && z, "alloc");

    /* bad args decline */
    CHECK(wubu_kv_ssd_open(&s, PATH, 0) == -1, "block_bytes=0 must decline");
    CHECK(wubu_kv_ssd_open(&s, PATH, 700) == -1, "non-512-multiple must decline");
    CHECK(wubu_kv_ssd_open(&s, NULL, BB) == -1, "NULL path must decline");
    CHECK(wubu_kv_ssd_open(&s, PATH, BB) == 0, "open");
    CHECK(wubu_kv_ssd_put(&s, 0, NULL) == -1, "NULL buf put must decline");
    CHECK(wubu_kv_ssd_get(&s, 0, NULL) == -1, "NULL buf get must decline");

    /* round-trip + sparse + overwrite */
    fill(a, 7);
    CHECK(wubu_kv_ssd_put(&s, 0, a) == 0, "put 0");
    fill(a, 99);
    CHECK(wubu_kv_ssd_put(&s, 5, a) == 0, "put 5 (sparse)");
    memset(b, 0xEE, BB);
    CHECK(wubu_kv_ssd_get(&s, 0, b) == 0 && memcmp(b, a, BB) != 0, "get 0 is block0 not block5 (sanity)");
    fill(a, 7);
    CHECK(wubu_kv_ssd_get(&s, 0, b) == 0 && memcmp(b, a, BB) == 0, "get 0 round-trips");
    fill(a, 99);
    CHECK(wubu_kv_ssd_get(&s, 5, b) == 0 && memcmp(b, a, BB) == 0, "get 5 round-trips");
    CHECK(wubu_kv_ssd_get(&s, 3, b) == 0 && memcmp(b, z, BB) == 0, "unwritten block 3 reads zeros");
    fill(a, 42);
    CHECK(wubu_kv_ssd_put(&s, 0, a) == 0, "overwrite 0");
    CHECK(wubu_kv_ssd_get(&s, 0, b) == 0 && memcmp(b, a, BB) == 0, "overwrite reads back new data");
    CHECK(wubu_kv_ssd_sync(&s) == 0, "sync");
    wubu_kv_ssd_close(&s);

    /* persistence across reopen */
    CHECK(wubu_kv_ssd_open(&s, PATH, BB) == 0, "reopen");
    fill(a, 42);
    CHECK(wubu_kv_ssd_get(&s, 0, b) == 0 && memcmp(b, a, BB) == 0, "persisted block 0");
    fill(a, 99);
    CHECK(wubu_kv_ssd_get(&s, 5, b) == 0 && memcmp(b, a, BB) == 0, "persisted block 5");
    CHECK(wubu_kv_ssd_get(&s, 3, b) == 0 && memcmp(b, z, BB) == 0, "persisted hole still zeros");
    wubu_kv_ssd_close(&s);

    free(a); free(b); free(z);
    unlink(PATH);
    printf("test_kv_ssd: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail != 0;
}
