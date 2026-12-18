/*
 * wubu_hkdf.c -- HKDF (RFC 5869) with SHA-256, C11, freestanding.
 *
 * HMAC-SHA256 is implemented here (static) because RFC 5869 is the only
 * current consumer and no HMAC exists yet in the tree; it is built on the
 * existing wubu_sha256.  The HKDF construct itself is the standard
 * extract-then-expand from RFC 5869 §2/§3, re-derived from the spec, not
 * copied from a third-party implementation.
 */
#include "wubu_hkdf.h"
#include "wubu_sha256.h"

#include <string.h>

/* HMAC-SHA256 with the ipad/opad blocks precomputed, so HKDF-Expand can feed
 * the message in pieces (T(i-1) || info || i) without a large stack buffer. */
static void hkdf_hmac_keys(const uint8_t *key, size_t key_len,
                           uint8_t ipad[64], uint8_t opad[64])
{
    uint8_t k[64];
    memset(k, 0, sizeof k);
    if (key_len > 64) {
        wubu_sha256(key, key_len, k);   /* long key: hash it first */
    } else if (key_len > 0) {
        memcpy(k, key, key_len);
    }
    for (int i = 0; i < 64; i++) {
        ipad[i] = (uint8_t)(k[i] ^ 0x36);
        opad[i] = (uint8_t)(k[i] ^ 0x5c);
    }
}

/* HMAC-SHA256 over the concatenation p1||p2||p3 (any may be NULL/0). */
static int hkdf_hmac(const uint8_t ipad[64], const uint8_t opad[64],
                     const uint8_t *p1, size_t l1,
                     const uint8_t *p2, size_t l2,
                     const uint8_t *p3, size_t l3,
                     uint8_t out[WUBU_HKDF_SHA256_SZ])
{
    wubu_sha256_ctx c;
    uint8_t inner[WUBU_SHA256_SZ];
    wubu_sha256_init(&c);
    wubu_sha256_update(&c, ipad, 64);
    if (p1 && l1) wubu_sha256_update(&c, p1, l1);
    if (p2 && l2) wubu_sha256_update(&c, p2, l2);
    if (p3 && l3) wubu_sha256_update(&c, p3, l3);
    wubu_sha256_final(&c, inner);
    wubu_sha256_init(&c);
    wubu_sha256_update(&c, opad, 64);
    wubu_sha256_update(&c, inner, WUBU_SHA256_SZ);
    wubu_sha256_final(&c, out);
    return 0;
}

int wubu_hkdf_extract(const uint8_t *salt, size_t salt_len,
                      const uint8_t *ikm, size_t ikm_len,
                      uint8_t prk[WUBU_HKDF_SHA256_SZ])
{
    if (!ikm && ikm_len) return -1;
    if (!prk) return -1;
    uint8_t zero[32];
    memset(zero, 0, sizeof zero);
    const uint8_t *salt_key = salt;
    size_t salt_key_len = salt_len;
    if ((!salt && !salt_len) || salt_len == 0) {
        salt_key = zero;
        salt_key_len = sizeof zero;
    }
    uint8_t ipad[64], opad[64];
    hkdf_hmac_keys(salt_key, salt_key_len, ipad, opad);
    return hkdf_hmac(ipad, opad, ikm, ikm_len, NULL, 0, NULL, 0, prk);
}

int wubu_hkdf_expand(const uint8_t prk[WUBU_HKDF_SHA256_SZ],
                     const uint8_t *info, size_t info_len,
                     uint8_t *okm, size_t L)
{
    if (!prk) return -1;
    if (!okm && L) return -1;
    if (L > 255u * WUBU_HKDF_SHA256_SZ) return -1;
    if (!info && info_len) return -1;

    uint8_t ipad[64], opad[64];
    hkdf_hmac_keys(prk, WUBU_HKDF_SHA256_SZ, ipad, opad);

    size_t done = 0;
    uint8_t t[WUBU_HKDF_SHA256_SZ];
    size_t tlen = 0;
    for (uint8_t counter = 1; done < L; counter++) {
        uint8_t one = counter;
        hkdf_hmac(ipad, opad,
                  (done > 0 ? t : NULL), (done > 0 ? tlen : 0),
                  info, info_len,
                  &one, 1, t);
        tlen = WUBU_HKDF_SHA256_SZ;
        size_t take = (L - done < WUBU_HKDF_SHA256_SZ)
                          ? (L - done) : WUBU_HKDF_SHA256_SZ;
        memcpy(okm + done, t, take);
        done += take;
    }
    return 0;
}

int wubu_hkdf(const uint8_t *salt, size_t salt_len,
              const uint8_t *ikm, size_t ikm_len,
              const uint8_t *info, size_t info_len,
              uint8_t *okm, size_t L)
{
    if (!okm && L) return -1;
    uint8_t prk[WUBU_HKDF_SHA256_SZ];
    if (wubu_hkdf_extract(salt, salt_len, ikm, ikm_len, prk) != 0) return -1;
    return wubu_hkdf_expand(prk, info, info_len, okm, L);
}