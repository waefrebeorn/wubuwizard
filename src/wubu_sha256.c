/*
 * wubu_sha256.c -- SHA-256 (FIPS 180-4), self-contained.
 *
 * Standard Merkle-Damgård construction, 64-byte block, schedule built per
 * block.  The context is 104 bytes so callers can keep it in a struct or a
 * byte array with no allocation.
 */
#include "wubu_sha256.h"

#include <string.h>

static const uint32_t K256[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

#define ROR32(x, n) (((x) >> (n)) | ((x) << (32 - (n))))

static void sha256_transform(wubu_sha256_ctx *c, const uint8_t block[64]) {
    uint32_t w[64];
    uint32_t a, b, cc, d, e, f, g, h;

    for (int i = 0; i < 16; i++)
        w[i] = ((uint32_t)block[i * 4] << 24) | ((uint32_t)block[i * 4 + 1] << 16) |
               ((uint32_t)block[i * 4 + 2] << 8) | (uint32_t)block[i * 4 + 3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = ROR32(w[i - 15], 7) ^ ROR32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = ROR32(w[i - 2], 17) ^ ROR32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    a = c->h[0]; b = c->h[1]; cc = c->h[2]; d = c->h[3];
    e = c->h[4]; f = c->h[5]; g = c->h[6]; h = c->h[7];

    for (int i = 0; i < 64; i++) {
        uint32_t S1 = ROR32(e, 6) ^ ROR32(e, 11) ^ ROR32(e, 25);
        uint32_t ch = (e & f) ^ (~e & g);
        uint32_t temp1 = h + S1 + ch + K256[i] + w[i];
        uint32_t S0 = ROR32(a, 2) ^ ROR32(a, 13) ^ ROR32(a, 22);
        uint32_t maj = (a & b) ^ (a & cc) ^ (b & cc);
        uint32_t temp2 = S0 + maj;

        h = g; g = f; f = e; e = d + temp1;
        d = cc; cc = b; b = a; a = temp1 + temp2;
    }

    c->h[0] += a; c->h[1] += b; c->h[2] += cc; c->h[3] += d;
    c->h[4] += e; c->h[5] += f; c->h[6] += g; c->h[7] += h;
}

static void sha256_init_ctx(wubu_sha256_ctx *c) {
    c->h[0] = 0x6a09e667u; c->h[1] = 0xbb67ae85u;
    c->h[2] = 0x3c6ef372u; c->h[3] = 0xa54ff53au;
    c->h[4] = 0x510e527fu; c->h[5] = 0x9b05688cu;
    c->h[6] = 0x1f83d9abu; c->h[7] = 0x5be0cd19u;
    c->len = 0;
    c->idx = 0;
}

/* A buffer that filled exactly must be folded before padding; otherwise the
 * final block would see idx == 64 and the length field would underflow. */
static void sha256_flush(wubu_sha256_ctx *c) {
    if (c->idx == 64) {
        sha256_transform(c, c->buf);
        c->idx = 0;
    }
}

static void sha256_blocks(wubu_sha256_ctx *c, const uint8_t *p, size_t n) {
    while (n) {
        if (c->idx == 64) {
            sha256_transform(c, c->buf);
            c->idx = 0;
        }
        size_t take = 64 - c->idx;
        if (take > n) take = n;
        memcpy(c->buf + c->idx, p, take);
        c->idx += take;
        c->len += take;
        p += take;
        n -= take;
    }
    sha256_flush(c);
}

int wubu_sha256(const void *data, size_t len, uint8_t out[WUBU_SHA256_SZ]) {
    wubu_sha256_ctx c;
    if (!out || !data) return -1;
    sha256_init_ctx(&c);
    if (data && len) sha256_blocks(&c, (const uint8_t *)data, len);
    sha256_flush(&c);
    uint8_t *blk = c.buf;
    size_t i = c.idx;
    blk[i++] = 0x80;
    uint64_t bits = c.len * 8u;
    if (i <= 56) {
        memset(blk + i, 0, 56 - i);
        for (int k = 0; k < 8; k++) blk[56 + k] = (uint8_t)(bits >> (56 - 8 * k));
        sha256_transform(&c, blk);
    } else {
        memset(blk + i, 0, 64 - i);
        sha256_transform(&c, blk);
        memset(blk, 0, 56);
        for (int k = 0; k < 8; k++) blk[56 + k] = (uint8_t)(bits >> (56 - 8 * k));
        sha256_transform(&c, blk);
    }
    for (int k = 0; k < 8; k++) {
        out[k * 4] = (uint8_t)(c.h[k] >> 24);
        out[k * 4 + 1] = (uint8_t)(c.h[k] >> 16);
        out[k * 4 + 2] = (uint8_t)(c.h[k] >> 8);
        out[k * 4 + 3] = (uint8_t)c.h[k];
    }
    return 0;
}

void wubu_sha256_init(wubu_sha256_ctx *c) { sha256_init_ctx(c); }

void wubu_sha256_update(wubu_sha256_ctx *c, const void *data, size_t len) {
    if (!data || !len) return;
    sha256_blocks(c, (const uint8_t *)data, len);
}

void wubu_sha256_final(wubu_sha256_ctx *c, uint8_t out[WUBU_SHA256_SZ]) {
    sha256_flush(c);
    uint8_t *blk = c->buf;
    size_t i = c->idx;
    blk[i++] = 0x80;
    uint64_t bits = c->len * 8u;
    if (i <= 56) {
        memset(blk + i, 0, 56 - i);
        for (int k = 0; k < 8; k++) blk[56 + k] = (uint8_t)(bits >> (56 - 8 * k));
        sha256_transform(c, blk);
    } else {
        memset(blk + i, 0, 64 - i);
        sha256_transform(c, blk);
        memset(blk, 0, 56);
        for (int k = 0; k < 8; k++) blk[56 + k] = (uint8_t)(bits >> (56 - 8 * k));
        sha256_transform(c, blk);
    }
    for (int k = 0; k < 8; k++) {
        out[k * 4] = (uint8_t)(c->h[k] >> 24);
        out[k * 4 + 1] = (uint8_t)(c->h[k] >> 16);
        out[k * 4 + 2] = (uint8_t)(c->h[k] >> 8);
        out[k * 4 + 3] = (uint8_t)c->h[k];
    }
}

int wubu_sha256_hex(const uint8_t digest[WUBU_SHA256_SZ], char out[65]) {
    static const char hx[] = "0123456789abcdef";
    if (!digest || !out) return -1;
    for (int i = 0; i < 32; i++) {
        out[i * 2] = hx[digest[i] >> 4];
        out[i * 2 + 1] = hx[digest[i] & 0xf];
    }
    out[64] = '\0';
    return 0;
}