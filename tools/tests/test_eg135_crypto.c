/*
 * test_eg135_crypto.c -- EG-135 gate: ChaCha20-Poly1305 (RFC 8439 §2.8.2)
 *                       + HKDF-SHA-256 (RFC 5869 Appendix A.1/A.2/A.3).
 *
 * AEAD uses the exact RFC 8439 §2.8.2 vector: nonce = 070000004041424344454647
 * (the 32-bit fixed-common part || the 8-byte IV, per the RFC's setup state),
 * the 114-byte "Ladies and Gentlemen..." plaintext, the RFC ciphertext and the
 * RFC tag 1ae10b594f09e26a7e902ecbd0600691 (computed with the clamped Poly1305
 * r).  We assert encrypt reproduces the RFC ct+tag, decrypt round-trips, and
 * tampered ct/aad are rejected.
 *
 * HKDF asserts PRK and OKM against RFC 5869 A.1/A.2/A.3 (SHA-256).
 */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#include "wubu_chacha20poly1305.h"
#include "wubu_hkdf.h"

/* White-box: pull in the implementation so the opaque streaming context and
 * the streaming path are testable alongside the one-shot API (same translation
 * unit, so no duplicate symbols and no separate link of the .c). */
#define static
#include "wubu_chacha20poly1305.c"
#undef static

static int fails = 0;
static void chk(const char *name, int ok)
{
    printf("%s %s\n", ok ? "ok  :" : "FAIL:", name);
    if (!ok) fails++;
}

static void bfh(const char *h, uint8_t *b, int n)
{
    for (int i = 0; i < n; i++) {
        unsigned v;
        sscanf(h + 2 * i, "%2x", &v);
        b[i] = (unsigned char)v;
    }
}

static void hex(const uint8_t *b, int n, char out[65])
{
    static const char d[] = "0123456789abcdef";
    for (int i = 0; i < n; i++) { out[2*i] = d[b[i] >> 4]; out[2*i+1] = d[b[i] & 15]; }
    out[2*n] = 0;
}

/* Streaming encrypt: assemble the full ciphertext (full blocks via update_ct,
 * trailing partial block via final) and the tag.  Used to prove the streaming
 * path (which was missing the RFC 8439 length block) matches the one-shot. */
static void stream_encrypt(const uint8_t key[32], const uint8_t nonce[12],
                           const uint8_t *aad, size_t aad_len,
                           const uint8_t *pt, size_t pt_len,
                           uint8_t *ct, uint8_t tag[16])
{
    wubu_chacha20poly1305_ctx c;
    wubu_chacha20poly1305_init(&c, key, nonce);
    wubu_chacha20poly1305_update_aad(&c, aad, aad_len);
    uint8_t tail[128];
    size_t tlen = 0;
    wubu_chacha20poly1305_update_ct(&c, pt, pt_len, ct);
    wubu_chacha20poly1305_final(&c, tail, &tlen, tag);
    size_t full = pt_len - (pt_len % 64);
    if (pt_len % 64 == 0) full = pt_len;
    if (tlen) memcpy(ct + full, tail, tlen);
}

/* ---- RFC 8439 §2.8.2 AEAD ---- */
static void test_aead_282(void)
{
    uint8_t k[32];
    bfh("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f", k, 32);
    uint8_t nonce[12];
    bfh("070000004041424344454647", nonce, 12);   /* fixed-common || IV */
    uint8_t aad[12];
    bfh("50515253c0c1c2c3c4c5c6c7", aad, 12);

    uint8_t pt[256];
    /* Exact 114-byte RFC 8439 §2.8.2 plaintext, from the RFC hex dump. */
    bfh("4c616469657320616e642047656e746c"
        "656d656e206f662074686520636c6173"
        "73206f66202739393a20496620492063"
        "6f756c64206f6666657220796f75206f"
        "6e6c79206f6e652074697020666f7220"
        "746865206675747572652c2073756e73"
        "637265656e20776f756c642062652069"
        "742e", pt, 114);
    size_t ptlen = 114;
    chk("2.8.2 pt length == 114", ptlen == 114);

    uint8_t ct[256], tag[16];
    int rc = wubu_chacha20poly1305_encrypt(k, nonce, aad, 12,
                                          (const uint8_t *)pt, ptlen, ct, tag);
    chk("2.8.2 encrypt rc == 0", rc == 0);

    static const char rct_hex[] =
        "d31a8d34648e60db7b86afbc53ef7ec2a4aded51296e08fea9e2b5a736ee62d6"
        "3dbea45e8ca9671282fafb69da92728b1a71de0a9e060b2905d6a5b67ecd3b"
        "3692ddbd7f2d778b8c9803aee328091b58fab324e4fad675945585808b4831"
        "d7bc3ff4def08e4b7a9de576d26586cec64b6116";
    static const char rtag_hex[] = "1ae10b594f09e26a7e902ecbd0600691";
    uint8_t rct[114], rtag[16];
    bfh(rct_hex, rct, 114);
    bfh(rtag_hex, rtag, 16);
    chk("2.8.2 ct == RFC (114B)", memcmp(ct, rct, 114) == 0);
    chk("2.8.2 tag == RFC 1ae10b59 (16B)", memcmp(tag, rtag, 16) == 0);

    uint8_t pt2[256];
    rc = wubu_chacha20poly1305_decrypt(k, nonce, aad, 12, ct, ptlen, tag, pt2);
    chk("2.8.2 decrypt roundtrip == pt", rc == 0 && memcmp(pt2, pt, ptlen) == 0);

    uint8_t ct2[256];
    memcpy(ct2, ct, 114);
    ct2[10] ^= 0x01;
    chk("2.8.2 tampered ct rejected",
        wubu_chacha20poly1305_decrypt(k, nonce, aad, 12, ct2, 114, tag, pt2) != 0);

    uint8_t aad2[16];
    memcpy(aad2, aad, 12);
    aad2[0] ^= 0x01;
    chk("2.8.2 tampered aad rejected",
        wubu_chacha20poly1305_decrypt(k, nonce, aad2, 12, ct, 114, tag, pt2) != 0);
}

/* ---- streaming path must match the one-shot and the RFC vector ---- */
static void test_streaming_282(void)
{
    uint8_t k[32];
    bfh("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f", k, 32);
    uint8_t nonce[12];
    bfh("070000004041424344454647", nonce, 12);
    uint8_t aad[12];
    bfh("50515253c0c1c2c3c4c5c6c7", aad, 12);

    uint8_t pt[256];
    bfh("4c616469657320616e642047656e746c"
        "656d656e206f662074686520636c6173"
        "73206f66202739393a20496620492063"
        "6f756c64206f6666657220796f75206f"
        "6e6c79206f6e652074697020666f7220"
        "746865206675747572652c2073756e73"
        "637265656e20776f756c642062652069"
        "742e", pt, 114);

    uint8_t rct[114], rtag[16];
    bfh("d31a8d34648e60db7b86afbc53ef7ec2a4aded51296e08fea9e2b5a736ee62d6"
        "3dbea45e8ca9671282fafb69da92728b1a71de0a9e060b2905d6a5b67ecd3b"
        "3692ddbd7f2d778b8c9803aee328091b58fab324e4fad675945585808b4831"
        "d7bc3ff4def08e4b7a9de576d26586cec64b6116", rct, 114);
    bfh("1ae10b594f09e26a7e902ecbd0600691", rtag, 16);

    uint8_t ct[256], tag[16], ct1[256], tag1[16];
    stream_encrypt(k, nonce, aad, 12, pt, 114, ct, tag);
    wubu_chacha20poly1305_encrypt(k, nonce, aad, 12, pt, 114, ct1, tag1);

    chk("streaming ct == RFC (114B)", memcmp(ct, rct, 114) == 0);
    chk("streaming tag == RFC 1ae10b59 (16B)", memcmp(tag, rtag, 16) == 0);
    chk("streaming == one-shot ct", memcmp(ct, ct1, 114) == 0);
    chk("streaming == one-shot tag", memcmp(tag, tag1, 16) == 0);

    /* streaming encrypt then one-shot decrypt round-trips */
    uint8_t pt2[256];
    int rc = wubu_chacha20poly1305_decrypt(k, nonce, aad, 12, ct, 114, tag, pt2);
    chk("stream->one-shot decrypt roundtrip == pt", rc == 0 && memcmp(pt2, pt, 114) == 0);
}

/* ---- RFC 5869 HKDF-SHA-256 Appendix A ---- */
static void test_hkdf(const char *name,
                      const char *ikm_hex, size_t ikm_len,
                      const char *salt_hex, size_t salt_len,
                      const char *info_hex, size_t info_len,
                      size_t L,
                      const char *prk_hex, const char *okm_hex)
{
    uint8_t ikm[256], salt[256], info[256];
    if (ikm_len)  bfh(ikm_hex, ikm, ikm_len);
    if (salt_len) bfh(salt_hex, salt, salt_len);
    if (info_len) bfh(info_hex, info, info_len);

    uint8_t prk[32], okm[256];
    if (wubu_hkdf_extract(salt_len ? salt : NULL, salt_len, ikm, ikm_len, prk) != 0) {
        chk(name, 0); return;
    }
    char prk_hex_got[65];
    hex(prk, 32, prk_hex_got);
    chk(name, strcmp(prk_hex_got, prk_hex) == 0);

    if (wubu_hkdf_expand(prk, info_len ? info : NULL, info_len, okm, L) != 0) {
        chk(name, 0); return;
    }
    char okm_hex_got[2*L + 1];
    hex(okm, L, okm_hex_got);
    chk(name, strcmp(okm_hex_got, okm_hex) == 0);

    /* one-shot must match the split extract+expand */
    uint8_t okm2[256];
    if (wubu_hkdf(salt_len ? salt : NULL, salt_len, ikm, ikm_len,
                  info_len ? info : NULL, info_len, okm2, L) == 0
        && memcmp(okm2, okm, L) == 0)
        chk(name, 1);
    else
        chk(name, 0);
}

int main(void)
{
    test_aead_282();
    test_streaming_282();

    /* A.1: 22-byte IKM, 13-byte salt, 10-byte info, L=42 (SHA-256) */
    test_hkdf("HKDF A.1 PRK+OKM",
        "0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b", 22,
        "000102030405060708090a0b0c", 13,
        "f0f1f2f3f4f5f6f7f8f9", 10, 42,
        "077709362c2e32df0ddc3f0dc47bba6390b6c73bb50f9c3122ec844ad7c2b3e5",
        "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf"
        "34007208d5b887185865");

    /* A.2: 80-byte IKM/salt/info, L=82 (SHA-256) */
    test_hkdf("HKDF A.2 PRK+OKM",
        "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f"
        "202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f"
        "404142434445464748494a4b4c4d4e4f", 80,
        "606162636465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f"
        "808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f"
        "a0a1a2a3a4a5a6a7a8a9aaabacadaeaf", 80,
        "b0b1b2b3b4b5b6b7b8b9babbbcbdbebfc0c1c2c3c4c5c6c7c8c9cacbcccdcecf"
        "d0d1d2d3d4d5d6d7d8d9dadbdcdddedfe0e1e2e3e4e5e6e7e8e9eaebecedeeef"
        "f0f1f2f3f4f5f6f7f8f9fafbfcfdfeff", 80, 82,
        "06a6b88c5853361a06104c9ceb35b45cef760014904671014a193f40c15fc244",
        "b11e398dc80327a1c8e7f78c596a49344f012eda2d4efad8a050cc4c19afa97c"
        "59045a99cac7827271cb41c65e590e09da3275600c2f09b8367793a9aca3db71"
        "cc30c58179ec3e87c14c01d5c1f3434f1d87");

    /* A.3: 22-byte IKM, zero-length salt/info, L=42 (SHA-256) */
    test_hkdf("HKDF A.3 PRK+OKM",
        "0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b", 22,
        "", 0,
        "", 0, 42,
        "19ef24a32c717b167f33a91d6f648bdf96596776afdb6377ac434c1c293ccb04",
        "8da4e775a563c18f715f802a063c5a31b8a11f5c5ee1879ec3454e5f3c738d2d"
        "9d201395faa4b61a96c8");

    printf("\n%s (%d fails)\n", fails == 0 ? "EG-135 PASS" : "EG-135 FAIL", fails);
    return fails != 0;
}