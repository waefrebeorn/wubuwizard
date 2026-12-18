/*
 * wubu_chacha20poly1305.c -- ChaCha20 + Poly1305 (RFC 8439) and the
 * AEAD_CHACHA20_POLY1305 construction, self-contained C11.
 *
 * ChaCha20 (RFC 8439 §2.3/2.4): 20 rounds, 32-bit block counter, 96-bit nonce.
 * Poly1305 (RFC 8439 §2.5): 128-bit r (clamped), 128-bit s, 130-bit modulus
 * P = 2^130 - 5.  The arithmetic below uses base-2^32 limbs and a schoolbook
 * product folded with 2^130 == 5 (mod P); it is written out so the reduction
 * can be checked by eye, and it is gated against the RFC vectors.
 *
 * AEAD (RFC 8439 §2.8): the Poly1305 one-time key is the first 32 bytes of
 * the ChaCha20 block with counter 0; the ciphertext stream starts at counter
 * 1.  The MAC input is the AAD zero-padded to a multiple of 16, then the
 * ciphertext zero-padded to a multiple of 16 -- one continuous Poly1305
 * message, with the zeros inside it (RFC 8439 §2.8.2's 144-byte input).  A
 * decryption verifies the tag before writing a single plaintext byte.
 */
#include "wubu_chacha20poly1305.h"

#include <string.h>

#define ROTL32(v, n) (((v) << (n)) | ((v) >> (32 - (n))))

/* ------------------------------------------------------------------ */
/* ChaCha20                                                            */
/* ------------------------------------------------------------------ */

static const uint32_t WUBU_CHACHA_CONSTANTS[4] = {
    0x61707865u, 0x3320646eu, 0x79622d32u, 0x6b206574u
};

static void chacha_quarter_round(uint32_t s[16], int a, int b, int c, int d)
{
    s[a] += s[b]; s[d] = ROTL32(s[d] ^ s[a], 16);
    s[c] += s[d]; s[b] = ROTL32(s[b] ^ s[c], 12);
    s[a] += s[b]; s[d] = ROTL32(s[d] ^ s[a], 8);
    s[c] += s[d]; s[b] = ROTL32(s[b] ^ s[c], 7);
}

static void load_state(const uint8_t key[32], uint32_t counter,
                       const uint8_t nonce[12], uint32_t state[16])
{
    for (int i = 0; i < 4; i++)
        state[i] = WUBU_CHACHA_CONSTANTS[i];
    for (int i = 0; i < 8; i++) {
        state[4 + i] = (uint32_t)key[4 * i] | ((uint32_t)key[4 * i + 1] << 8) |
                       ((uint32_t)key[4 * i + 2] << 16) | ((uint32_t)key[4 * i + 3] << 24);
    }
    state[12] = counter;
    for (int i = 0; i < 3; i++)
        state[13 + i] = (uint32_t)nonce[4 * i] | ((uint32_t)nonce[4 * i + 1] << 8) |
                        ((uint32_t)nonce[4 * i + 2] << 16) | ((uint32_t)nonce[4 * i + 3] << 24);
}

static void store_state(uint32_t state[16], uint8_t out[64])
{
    for (int i = 0; i < 16; i++) {
        out[4 * i]     = (uint8_t)(state[i]);
        out[4 * i + 1] = (uint8_t)(state[i] >> 8);
        out[4 * i + 2] = (uint8_t)(state[i] >> 16);
        out[4 * i + 3] = (uint8_t)(state[i] >> 24);
    }
}

int wubu_chacha20_block(const uint8_t key[WUBU_CHACHA20_KEY_SZ], uint32_t counter,
                        const uint8_t nonce[WUBU_CHACHA20_NONCE_SZ],
                        uint8_t out[WUBU_CHACHA20_BLOCK_SZ])
{
    if (!key || !nonce || !out) return -1;

    uint32_t state[16];
    load_state(key, counter, nonce, state);
    uint32_t working[16];
    memcpy(working, state, sizeof working);

    for (int i = 0; i < 10; i++) {
        /* column rounds */
        chacha_quarter_round(working, 0, 4,  8, 12);
        chacha_quarter_round(working, 1, 5,  9, 13);
        chacha_quarter_round(working, 2, 6, 10, 14);
        chacha_quarter_round(working, 3, 7, 11, 15);
        /* diagonal rounds */
        chacha_quarter_round(working, 0, 5, 10, 15);
        chacha_quarter_round(working, 1, 6, 11, 12);
        chacha_quarter_round(working, 2, 7,  8, 13);
        chacha_quarter_round(working, 3, 4,  9, 14);
    }

    for (int i = 0; i < 16; i++)
        working[i] += state[i];
    store_state(working, out);
    return 0;
}

int wubu_chacha20_xor(const uint8_t key[WUBU_CHACHA20_KEY_SZ], uint32_t counter,
                      const uint8_t nonce[WUBU_CHACHA20_NONCE_SZ],
                      const uint8_t *in, size_t len, uint8_t *out)
{
    if ((!in || !out) && len != 0) return -1;
    if (!key || !nonce) return -1;

    size_t i = 0;
    while (i < len) {
        uint8_t ks[WUBU_CHACHA20_BLOCK_SZ];
        if (wubu_chacha20_block(key, counter, nonce, ks) != 0) return -1;
        size_t take = len - i;
        if (take > sizeof ks) take = sizeof ks;
        for (size_t j = 0; j < take; j++)
            out[i + j] = (uint8_t)(in[i + j] ^ ks[j]);
        i += take;
        counter++;
    }
    return 0;
}

int wubu_chacha20_encrypt(const uint8_t key[WUBU_CHACHA20_KEY_SZ], uint32_t counter,
                          const uint8_t nonce[WUBU_CHACHA20_NONCE_SZ],
                          const uint8_t *in, size_t len, uint8_t *out)
{
    return wubu_chacha20_xor(key, counter, nonce, in, len, out);
}

int wubu_chacha20_decrypt(const uint8_t key[WUBU_CHACHA20_KEY_SZ], uint32_t counter,
                          const uint8_t nonce[WUBU_CHACHA20_NONCE_SZ],
                          const uint8_t *in, size_t len, uint8_t *out)
{
    /* ChaCha20 is its own inverse; the name documents the call site. */
    return wubu_chacha20_xor(key, counter, nonce, in, len, out);
}

/* ------------------------------------------------------------------ */
/* Poly1305                                                            */
/* ------------------------------------------------------------------ */

/* 9 base-2^32 limbs: enough for a 251-bit product (acc < 2^130, r < 2^121)
 * and for the folded result (< 2^161). */
#define WUBU_POLY_LIMBS 9

/* P = 2^130 - 5 in base 2^32. */
static const uint32_t WUBU_POLY_P[WUBU_POLY_LIMBS] = {
    0xfffffffbu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0x00000003u,
    0, 0, 0, 0
};

static void wubu_u288_zero(uint32_t *v)
{
    for (int i = 0; i < WUBU_POLY_LIMBS; i++) v[i] = 0;
}

/* out = a * b (schoolbook, base 2^32).  a has an limbs, b has bn. */
static void wubu_u288_mul(const uint32_t *a, int an, const uint32_t *b, int bn,
                          uint32_t *out)
{
    uint32_t tmp[WUBU_POLY_LIMBS];
    wubu_u288_zero(tmp);

    for (int i = 0; i < an; i++) {
        uint64_t carry = 0;
        for (int j = 0; j < bn; j++) {
            /* prod + tmp + carry must not overflow 64 bits: split the
             * product and add the small parts separately.  a[i]*b[j] can be
             * near 2^64 (all-ones limbs), so a plain sum overflows. */
            uint64_t prod = (uint64_t)a[i] * b[j];
            uint64_t s = (uint64_t)tmp[i + j] + carry;   /* < 2^33 */
            uint64_t sum = (prod & 0xffffffffu) + s;      /* < 2^34 */
            tmp[i + j] = (uint32_t)sum;
            carry = (prod >> 32) + (sum >> 32);
        }
        int k = i + bn;
        while (carry != 0 && k < WUBU_POLY_LIMBS) {
            uint64_t cur = (uint64_t)tmp[k] + carry;
            tmp[k] = (uint32_t)cur;
            carry = cur >> 32;
            k++;
        }
    }
    memcpy(out, tmp, sizeof tmp);
}

/* out = a * m for a small unsigned m (used for the factor 5). */
static void wubu_u288_mul_small(const uint32_t *a, uint32_t m, uint32_t *out)
{
    uint32_t tmp[WUBU_POLY_LIMBS];
    wubu_u288_zero(tmp);
    uint64_t carry = 0;
    for (int i = 0; i < WUBU_POLY_LIMBS; i++) {
        uint64_t cur = (uint64_t)a[i] * m + carry;
        tmp[i] = (uint32_t)cur;
        carry = cur >> 32;
    }
    memcpy(out, tmp, sizeof tmp);
}

static void wubu_u288_add(uint32_t *dst, const uint32_t *src)
{
    uint64_t carry = 0;
    for (int i = 0; i < WUBU_POLY_LIMBS; i++) {
        uint64_t cur = (uint64_t)dst[i] + src[i] + carry;
        dst[i] = (uint32_t)cur;
        carry = cur >> 32;
    }
}

/* out = a - b; returns 1 if a < b (borrow), 0 otherwise. */
static int wubu_u288_sub(const uint32_t *a, const uint32_t *b, uint32_t *out)
{
    uint64_t borrow = 0;
    for (int i = 0; i < WUBU_POLY_LIMBS; i++) {
        uint64_t ai = a[i];
        uint64_t bi = (uint64_t)b[i] + borrow;
        if (ai < bi) {
            out[i] = (uint32_t)(ai + (1ull << 32) - bi);
            borrow = 1;
        } else {
            out[i] = (uint32_t)(ai - bi);
            borrow = 0;
        }
    }
    return borrow != 0;
}

/* v <- (v mod 2^130) + 5 * (v >> 130), the one folding step for P. */
static void wubu_u288_fold_p(uint32_t *v)
{
    uint32_t lo[WUBU_POLY_LIMBS] = {0};
    uint32_t hi[WUBU_POLY_LIMBS] = {0};
    uint32_t t[WUBU_POLY_LIMBS] = {0};

    lo[0] = v[0]; lo[1] = v[1]; lo[2] = v[2]; lo[3] = v[3];
    lo[4] = v[4] & 0x00000003u;              /* low 130 bits: limbs 0..3 + 2 bits */
    /* hi = v >> 130.  130 = 4*32 + 2, so every limb above 4 bleeds two bits
     * into the previous one; dropping those shifts is the classic bug here. */
    hi[0] = (v[4] >> 2) | (v[5] << 30);
    hi[1] = (v[5] >> 2) | (v[6] << 30);
    hi[2] = (v[6] >> 2) | (v[7] << 30);
    hi[3] = (v[7] >> 2) | (v[8] << 30);
    hi[4] = v[8] >> 2;

    wubu_u288_mul_small(hi, 5, t);
    wubu_u288_add(t, lo);
    memcpy(v, t, sizeof t);
}

static int wubu_u288_ge_p(const uint32_t *v)
{
    uint32_t t[WUBU_POLY_LIMBS];
    memcpy(t, v, sizeof t);
    return !wubu_u288_sub(t, WUBU_POLY_P, t);
}

/* v <- v mod P.  Requires v to fit in 9 limbs (it does: products are < 2^251,
 * folds are < 2^161). */
static void wubu_u288_mod_p(uint32_t *v)
{
    for (;;) {
        int above = (v[5] != 0 || v[6] != 0 || v[7] != 0 || v[8] != 0 ||
                     (v[4] & 0xfffffffcu) != 0);
        if (above) {
            wubu_u288_fold_p(v);
            continue;
        }
        if (wubu_u288_ge_p(v)) {
            uint32_t t[WUBU_POLY_LIMBS];
            memcpy(t, v, sizeof t);
            if (!wubu_u288_sub(t, WUBU_POLY_P, t)) {
                memcpy(v, t, sizeof t);
                continue;
            }
        }
        return;
    }
}

static uint32_t load_le32(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static void store_le32(uint32_t x, uint8_t *p)
{
    p[0] = (uint8_t)x;
    p[1] = (uint8_t)(x >> 8);
    p[2] = (uint8_t)(x >> 16);
    p[3] = (uint8_t)(x >> 24);
}

/* Add one full 16-byte block (the 0x01 terminator, if this is a final
 * partial block, is already inside the 16 bytes) to the accumulator and
 * multiply by r mod P. */
static void poly1305_block(wubu_poly1305_ctx *ctx, const uint8_t block[16])
{
    uint32_t add[WUBU_POLY_LIMBS] = {0};
    for (int i = 0; i < 4; i++)
        add[i] = load_le32(block + 4 * i);

    uint64_t carry = 0;
    for (int i = 0; i < 5; i++) {
        uint64_t cur = (uint64_t)ctx->acc[i] + add[i] + carry;
        ctx->acc[i] = (uint32_t)cur;
        carry = cur >> 32;
    }

    uint32_t prod[WUBU_POLY_LIMBS];
    wubu_u288_mul(ctx->acc, 5, ctx->r, 4, prod);
    wubu_u288_mod_p(prod);
    memcpy(ctx->acc, prod, sizeof prod);
}

/* Full 16-byte block WITH the 0x01 terminator at bit 128 (scheme A:
 * every 16-byte chunk gets a 0x01 after its data; for a full chunk that is
 * the high bit, 2^128).  Used for all complete blocks in wubu_poly1305_update. */
static void poly1305_block_full(wubu_poly1305_ctx *ctx, const uint8_t block[16])
{
    uint32_t add[WUBU_POLY_LIMBS] = {0};
    for (int i = 0; i < 4; i++)
        add[i] = load_le32(block + 4 * i);

    uint64_t carry = 0;
    for (int i = 0; i < 5; i++) {
        uint64_t cur = (uint64_t)ctx->acc[i] + add[i] + carry;
        ctx->acc[i] = (uint32_t)cur;
        carry = cur >> 32;
    }
    /* the 0x01 terminator: bit 128 == limb 4, bit 0 */
    for (int i = 4; i < WUBU_POLY_LIMBS; i++) {
        uint64_t cur = (uint64_t)ctx->acc[i] + carry + (i == 4 ? 1u : 0u);
        ctx->acc[i] = (uint32_t)cur;
        carry = cur >> 32;
        if (!carry) break;
    }

    uint32_t prod[WUBU_POLY_LIMBS];
    wubu_u288_mul(ctx->acc, 5, ctx->r, 4, prod);
    wubu_u288_mod_p(prod);
    memcpy(ctx->acc, prod, sizeof prod);
}

int wubu_poly1305_init(wubu_poly1305_ctx *ctx, const uint8_t key[WUBU_POLY1305_KEY_SZ])
{
    if (!ctx || !key) return -1;

    uint8_t rbytes[16];
    memcpy(rbytes, key, 16);
    /* Clamp r: clear the top four bits of bytes 3,7,11,15 and the bottom two
     * bits of bytes 4,8,12 (RFC 8439 §2.5.2). */
    rbytes[3] &= 0x0fu; rbytes[7] &= 0x0fu;
    rbytes[11] &= 0x0fu; rbytes[15] &= 0x0fu;
    rbytes[4] &= 0xfcu; rbytes[8] &= 0xfcu; rbytes[12] &= 0xfcu;

    for (int i = 0; i < 4; i++) {
        ctx->r[i] = load_le32(rbytes + 4 * i);
        ctx->s[i] = load_le32(key + 16 + 4 * i);
    }
    wubu_u288_zero(ctx->acc);
    ctx->buflen = 0;
    ctx->total = 0;
    ctx->finalized = 0;
    return 0;
}

int wubu_poly1305_update(wubu_poly1305_ctx *ctx, const uint8_t *msg, size_t len)
{
    if (!ctx) return -1;
    if (ctx->finalized) return -1;
    if ((!msg && len != 0) || (len && !msg)) return -1;
    if (len) ctx->total += len;

    size_t i = 0;
    while (i < len) {
        size_t take = sizeof ctx->buf - ctx->buflen;
        if (take > len - i) take = len - i;
        memcpy(ctx->buf + ctx->buflen, msg + i, take);
        ctx->buflen += take;
        i += take;

        if (ctx->buflen == sizeof ctx->buf) {
            poly1305_block_full(ctx, ctx->buf);   /* full block: 0x01 at bit 128 */
            ctx->buflen = 0;
        }
    }
    return 0;
}

int wubu_poly1305_final(wubu_poly1305_ctx *ctx, uint8_t tag[WUBU_POLY1305_TAG_SZ])
{
    if (!ctx || !tag) return -1;
    if (ctx->finalized) return -1;

    if (ctx->buflen != 0) {
        uint8_t block[16];
        memset(block, 0, sizeof block);
        memcpy(block, ctx->buf, ctx->buflen);
        block[ctx->buflen] = 0x01;   /* terminator only in a partial block */
        poly1305_block(ctx, block);
        ctx->buflen = 0;
    }
    /* Exact multiple of 16 (or empty): every full block already carried its
     * 0x01 at bit 128 in poly1305_block_full, and scheme A adds no extra
     * final block.  Empty -> acc==0, so tag == s.  (A lone 0x01 block here
     * would corrupt exact-multiple tags; the terminator lives in the blocks.) */

    /* (acc + s) mod 2^128: the high limbs of acc are dropped. */
    uint64_t carry = 0;
    for (int i = 0; i < 4; i++) {
        uint64_t cur = (uint64_t)ctx->acc[i] + ctx->s[i] + carry;
        store_le32((uint32_t)cur, tag + 4 * i);
        carry = cur >> 32;
    }
    ctx->finalized = 1;
    return 0;
}

int wubu_poly1305(const uint8_t key[WUBU_POLY1305_KEY_SZ], const uint8_t *msg,
                  size_t len, uint8_t tag[WUBU_POLY1305_TAG_SZ])
{
    if ((!msg && len != 0) || (len && !msg) || !tag) return -1;
    if (!key) return -1;

    wubu_poly1305_ctx ctx;
    if (wubu_poly1305_init(&ctx, key) != 0) return -1;
    if (len && wubu_poly1305_update(&ctx, msg, len) != 0) return -1;
    return wubu_poly1305_final(&ctx, tag);
}

/* ------------------------------------------------------------------ */
/* AEAD_CHACHA20_POLY1305                                              */
/* ------------------------------------------------------------------ */

static int poly1305_key_from(const uint8_t key[32], const uint8_t nonce[12],
                             uint8_t poly_key[32])
{
    uint8_t block[WUBU_CHACHA20_BLOCK_SZ];
    if (wubu_chacha20_block(key, 0, nonce, block) != 0) return -1;
    memcpy(poly_key, block, 32);
    return 0;
}

/* Feed bytes to the MAC input stream, buffering the partial 16-byte block. */
static int mac_feed(wubu_poly1305_ctx *mac, uint8_t *buf, size_t *blen,
                   const uint8_t *data, size_t len)
{
    size_t i = 0;
    while (i < len) {
        size_t take = 16 - *blen;
        if (take > len - i) take = len - i;
        memcpy(buf + *blen, data + i, take);
        *blen += take;
        i += take;
        if (*blen == 16) {
            if (wubu_poly1305_update(mac, buf, 16) != 0) return -1;
            *blen = 0;
        }
    }
    return 0;
}

/* Zero-pad the partial block to 16 and hand it to the MAC.  This is the
 * RFC 8439 §2.8.2 padding: zeros inside the MAC message, not a new block. */
static int mac_pad_zeros(wubu_poly1305_ctx *mac, uint8_t *buf, size_t *blen)
{
    if (*blen == 0) return 0;
    uint8_t zeros[16] = {0};
    size_t take = 16 - *blen;
    memcpy(buf + *blen, zeros, take);
    *blen = 0;
    return wubu_poly1305_update(mac, buf, 16);
}

static int aead_compute_tag(const uint8_t key[32], const uint8_t nonce[12],
                           const uint8_t *aad, size_t aad_len,
                           const uint8_t *ct, size_t ct_len, uint8_t tag[16])
{
    uint8_t poly_key[32];
    if (poly1305_key_from(key, nonce, poly_key) != 0) return -1;

    wubu_poly1305_ctx mac;
    uint8_t buf[16] = {0};
    size_t blen = 0;
    if (wubu_poly1305_init(&mac, poly_key) != 0) return -1;

    if (aad_len && mac_feed(&mac, buf, &blen, aad, aad_len) != 0) return -1;
    if (mac_pad_zeros(&mac, buf, &blen) != 0) return -1;
    if (ct_len && mac_feed(&mac, buf, &blen, ct, ct_len) != 0) return -1;
    if (mac_pad_zeros(&mac, buf, &blen) != 0) return -1;
    /* RFC 8439 §2.8.2: the MAC message ends with the 64-bit lengths. */
    uint8_t lens[16];
    for (int i = 0; i < 8; i++) {
        lens[i]     = (uint8_t)((aad_len >> (8 * i)) & 0xff);
        lens[8 + i] = (uint8_t)((ct_len  >> (8 * i)) & 0xff);
    }
    if (mac_feed(&mac, buf, &blen, lens, sizeof lens) != 0) return -1;
    return wubu_poly1305_final(&mac, tag);
}

int wubu_consttime_memeq(const uint8_t *a, const uint8_t *b, size_t n)
{
    if (!a || !b) return n == 0 ? 1 : 0;
    uint8_t diff = 0;
    for (size_t i = 0; i < n; i++)
        diff |= (uint8_t)(a[i] ^ b[i]);
    /* diff==0 iff equal. Fold to 1 (equal) / 0 (different), branchless:
     * (diff-1u)>>31 is 1 only when diff==0 (unsigned underflow), else 0.
     * The per-byte loop is data-independent (no early exit, no per-byte branch). */
    return (int)((diff - 1u) >> 31);
}

struct wubu_chacha20poly1305_ctx {
    uint8_t key[32];
    uint8_t nonce[12];
    uint8_t poly_key[32];
    uint32_t counter;         /* next ChaCha20 block for the ciphertext */
    uint8_t ks[WUBU_CHACHA20_BLOCK_SZ];
    size_t ks_len;
    size_t ks_pos;
    uint8_t ct_block[WUBU_CHACHA20_BLOCK_SZ];
    size_t ct_len;
    size_t ct_out_off;   /* output offset of full blocks written to ct (streaming contract) */
    uint8_t mac_buf[16];
    size_t mac_len;
    uint64_t total_aad_len;   /* cumulative AAD bytes, for the RFC length block */
    uint64_t total_ct_len;    /* cumulative ciphertext bytes, for the length block */
    wubu_poly1305_ctx mac;
    int phase;                /* 0 AAD, 1 CT, 2 finished */
};

int wubu_chacha20poly1305_init(wubu_chacha20poly1305_ctx *ctx,
                              const uint8_t key[WUBU_CHACHA20_KEY_SZ],
                              const uint8_t nonce[WUBU_CHACHA20_NONCE_SZ])
{
    if (!ctx || !key || !nonce) return -1;

    memset(ctx, 0, sizeof *ctx);
    memcpy(ctx->key, key, 32);
    memcpy(ctx->nonce, nonce, 12);
    if (poly1305_key_from(key, nonce, ctx->poly_key) != 0) return -1;
    ctx->counter = 1;          /* block 0 is the Poly1305 key */
    ctx->phase = 0;
    if (wubu_poly1305_init(&ctx->mac, ctx->poly_key) != 0) return -1;
    return 0;
}

int wubu_chacha20poly1305_update_aad(wubu_chacha20poly1305_ctx *ctx,
                                    const uint8_t *aad, size_t aad_len)
{
    if (!ctx) return -1;
    if (ctx->phase != 0) return -1;
    if ((!aad && aad_len != 0) || (aad_len && !aad)) return -1;
    if (aad_len == 0) return 0;
    ctx->total_aad_len += aad_len;
    return mac_feed(&ctx->mac, ctx->mac_buf, &ctx->mac_len, aad, aad_len);
}

int wubu_chacha20poly1305_update_ct(wubu_chacha20poly1305_ctx *ctx,
                                   const uint8_t *pt, size_t pt_len, uint8_t *ct)
{
    if (!ctx) return -1;
    if (ctx->phase == 2) return -1;
    if ((!pt && pt_len != 0) || (pt_len && !pt)) return -1;
    if (pt_len == 0) return 0;
    if (!ct) return -1;
    if (ctx->phase == 0) {
        /* The AAD is its own MAC message: zero-pad it to a block boundary
         * before the ciphertext starts (RFC 8439 §2.8.2), then switch to CT. */
        if (mac_pad_zeros(&ctx->mac, ctx->mac_buf, &ctx->mac_len) != 0) return -1;
        ctx->phase = 1;
    }

    size_t i = 0;
    while (i < pt_len) {
        uint8_t block[WUBU_CHACHA20_BLOCK_SZ];
        size_t take = pt_len - i;
        if (take > sizeof block) take = sizeof block;

        /* fill the keystream buffer for this run */
        size_t made = 0;
        while (made < take) {
            if (ctx->ks_pos == ctx->ks_len) {
                if (wubu_chacha20_block(ctx->key, ctx->counter, ctx->nonce, ctx->ks) != 0)
                    return -1;
                ctx->counter++;
                ctx->ks_len = sizeof ctx->ks;
                ctx->ks_pos = 0;
            }
            size_t want = take - made;
            if (want > ctx->ks_len - ctx->ks_pos) want = ctx->ks_len - ctx->ks_pos;
            for (size_t j = 0; j < want; j++)
                block[made + j] = (uint8_t)(pt[i + made + j] ^ ctx->ks[ctx->ks_pos + j]);
            ctx->ks_pos += want;
            made += want;
        }

        /* the MAC sees the ciphertext, not the plaintext */
        if (mac_feed(&ctx->mac, ctx->mac_buf, &ctx->mac_len, block, take) != 0)
            return -1;

        memcpy(ctx->ct_block + ctx->ct_len, block, take);
        ctx->ct_len += take;
        i += take;

        if (ctx->ct_len == sizeof ctx->ct_block) {
            memcpy(ct + ctx->ct_out_off, ctx->ct_block, sizeof ctx->ct_block);
            ctx->ct_out_off += sizeof ctx->ct_block;
            ctx->ct_len = 0;
        }
    }
    ctx->total_ct_len += pt_len;
    return 0;
}

int wubu_chacha20poly1305_final(wubu_chacha20poly1305_ctx *ctx,
                               uint8_t *ct_tail, size_t *ct_tail_len,
                               uint8_t tag[WUBU_CHACHA20POLY1305_TAG_SZ])
{
    if (!ctx || !ct_tail || !ct_tail_len || !tag) return -1;
    if (ctx->phase == 2) return -1;

    if (ctx->phase == 0) ctx->phase = 1;
    if (mac_pad_zeros(&ctx->mac, ctx->mac_buf, &ctx->mac_len) != 0) return -1;

    /* RFC 8439 §2.8.2: the MAC input ends with the 16-bit length block
     * (LE64 len(aad) || LE64 len(ct)). The one-shot aead_compute_tag feeds it;
     * the streaming path must too, or its tag differs from the one-shot. */
    uint8_t lens[16];
    for (int i = 0; i < 8; i++) {
        lens[i]     = (uint8_t)(ctx->total_aad_len >> (8 * i));
        lens[8 + i] = (uint8_t)(ctx->total_ct_len >> (8 * i));
    }
    if (mac_feed(&ctx->mac, ctx->mac_buf, &ctx->mac_len, lens, sizeof lens) != 0) return -1;

    memcpy(ct_tail, ctx->ct_block, ctx->ct_len);
    *ct_tail_len = ctx->ct_len;
    ctx->ct_len = 0;

    if (wubu_poly1305_final(&ctx->mac, tag) != 0) return -1;
    ctx->phase = 2;
    return 0;
}


int wubu_chacha20poly1305_encrypt(
    const uint8_t key[WUBU_CHACHA20_KEY_SZ], const uint8_t nonce[WUBU_CHACHA20_NONCE_SZ],
    const uint8_t *aad, size_t aad_len,
    const uint8_t *pt, size_t pt_len,
    uint8_t *ct, uint8_t tag[WUBU_CHACHA20POLY1305_TAG_SZ])
{
    if (!key || !nonce || !tag) return -1;
    if ((!aad && aad_len != 0) || (aad_len && !aad)) return -1;
    if ((!pt && pt_len != 0) || (pt_len && !pt)) return -1;
    if (pt_len && !ct) return -1;
    if (pt_len == 0 && !ct) { /* still need tag-only */ }
    /* ciphertext = ChaCha20 counter-1 keystream XOR plaintext (block 0 is the
     * Poly1305 key, so the body starts at counter 1) */
    if (pt_len > 0 && wubu_chacha20_xor(key, 1, nonce, pt, pt_len, ct) != 0) return -1;
    /* tag = Poly1305(poly_key, aad||pad||ct||pad||len(aad)||len(ct)) */
    if (aead_compute_tag(key, nonce, aad, aad_len, ct, pt_len, tag) != 0) return -1;
    return 0;
}

int wubu_chacha20poly1305_decrypt(
    const uint8_t key[WUBU_CHACHA20_KEY_SZ], const uint8_t nonce[WUBU_CHACHA20_NONCE_SZ],
    const uint8_t *aad, size_t aad_len,
    const uint8_t *ct, size_t ct_len, const uint8_t tag[WUBU_CHACHA20POLY1305_TAG_SZ],
    uint8_t *pt)
{
    if (!key || !nonce || !ct || !tag) return -1;
    if ((!aad && aad_len != 0) || (aad_len && !aad)) return -1;
    if ((!pt && ct_len != 0) || (ct_len && !pt)) return -1;
    uint8_t expected[WUBU_CHACHA20POLY1305_TAG_SZ];
    if (aead_compute_tag(key, nonce, aad, aad_len, ct, ct_len, expected) != 0) return -1;
    /* verify before touching plaintext (constant time) */
    if (!wubu_consttime_memeq(expected, tag, WUBU_CHACHA20POLY1305_TAG_SZ)) return -1;
    if (ct_len > 0 && wubu_chacha20_xor(key, 1, nonce, ct, ct_len, pt) != 0) return -1;
    return 0;
}
