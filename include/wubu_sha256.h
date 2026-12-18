/*
 * wubu_sha256.h -- SHA-256 (FIPS 180-4), self-contained, C11, libc only.
 *
 * SHA-256 is the hash Noise's chaining value and HKDF use, and the hash
 * behind SHA-256 content identifiers.  Unlike SHA-1 this one is not marked
 * broken: it is the primitive the swarm's new crypto leg stands on.
 *
 * Freestanding C11: no malloc, no hosted APIs.  Streaming API so a large
 * transcript never has to be buffered whole.
 */
#ifndef WUBU_SHA256_H
#define WUBU_SHA256_H

#include <stddef.h>
#include <stdint.h>

#define WUBU_SHA256_SZ 32u

#define WUBU_SHA256_CTX_SZ ((size_t)sizeof(wubu_sha256_ctx))

/* Opaque-ish but caller-allocatable: the size is part of the contract. */
typedef struct wubu_sha256_ctx {
    uint32_t h[8];
    uint64_t len;   /* total bytes fed, including any still buffered */
    uint8_t buf[64];
    size_t idx;
} wubu_sha256_ctx;

/* One-shot: digest of len bytes at data into out (>= 32 bytes).  Returns 0. */
int wubu_sha256(const void *data, size_t len, uint8_t out[WUBU_SHA256_SZ]);

void wubu_sha256_init(wubu_sha256_ctx *c);
void wubu_sha256_update(wubu_sha256_ctx *c, const void *data, size_t len);
void wubu_sha256_final(wubu_sha256_ctx *c, uint8_t out[WUBU_SHA256_SZ]);

/* Lowercase hex, 64 chars plus nul.  Returns 0. */
int wubu_sha256_hex(const uint8_t digest[WUBU_SHA256_SZ], char out[65]);

#endif /* WUBU_SHA256_H */