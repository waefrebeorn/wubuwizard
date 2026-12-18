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


/* ---- independent-oracle edge cases ----
 * Expected ct/tag/PRK/OKM below were generated by independent implementations
 * (Python `cryptography` ChaCha20Poly1305 and a pure-python HKDF-SHA256 built on
 * hmac/hashlib), NOT by this tree, so these are real external oracles: empty
 * AAD, empty plaintext (tag-only), block boundaries (65/129), HKDF L=1 / 2-block
 * / 3-block / the 255-block max (8160, pinned via start/mid/tail slices), and
 * empty salt+info. A mismatch is a genuine bug, not self-consistency. */

static uint8_t g_key[32], g_nonce[12], g_aad12[12];

static void fill_repeat(uint8_t *buf, size_t len, unsigned char v)
{
    for (size_t i = 0; i < len; i++) buf[i] = v;
}

static void chk_aead_oracle(const char *name,
    const uint8_t *aad, size_t aad_len,
    const uint8_t *pt, size_t pt_len,
    const char *exp_ct_hex, const char *exp_tag_hex)
{
    uint8_t ct[1024], tag[16], ct2[1024], tag2[16], pt2[1024];
    int rc = wubu_chacha20poly1305_encrypt(g_key, g_nonce, aad, aad_len, pt, pt_len, ct, tag);
    if (rc != 0) { chk(name, 0); return; }

    uint8_t e_ct[1024];
    size_t e_ct_len = strlen(exp_ct_hex) / 2;
    if (e_ct_len) bfh(exp_ct_hex, e_ct, e_ct_len);
    int ct_ok = (e_ct_len == pt_len) && (e_ct_len == 0 || memcmp(ct, e_ct, e_ct_len) == 0);
    uint8_t e_tag[16];
    bfh(exp_tag_hex, e_tag, 16);
    int tag_ok = memcmp(tag, e_tag, 16) == 0;
    char nm[160];
    snprintf(nm, sizeof nm, "%s ct/tag == oracle", name);
    chk(nm, ct_ok && tag_ok);

    stream_encrypt(g_key, g_nonce, aad, aad_len, pt, pt_len, ct2, tag2);
    snprintf(nm, sizeof nm, "%s streaming == one-shot", name);
    chk(nm, memcmp(ct, ct2, pt_len) == 0 && memcmp(tag, tag2, 16) == 0);

    rc = wubu_chacha20poly1305_decrypt(g_key, g_nonce, aad, aad_len, ct, pt_len, tag, pt2);
    snprintf(nm, sizeof nm, "%s decrypt roundtrip", name);
    chk(nm, rc == 0 && memcmp(pt2, pt, pt_len) == 0);

    if (pt_len > 0) {
        uint8_t ctb[1024];
        memcpy(ctb, ct, pt_len);
        ctb[0] ^= 0x01;
        snprintf(nm, sizeof nm, "%s tampered ct rejected", name);
        chk(nm, wubu_chacha20poly1305_decrypt(g_key, g_nonce, aad, aad_len, ctb, pt_len, tag, pt2) != 0);
    }
    if (aad_len > 0) {
        uint8_t aadb[64];
        memcpy(aadb, aad, aad_len);
        aadb[0] ^= 0x01;
        snprintf(nm, sizeof nm, "%s tampered aad rejected", name);
        chk(nm, wubu_chacha20poly1305_decrypt(g_key, g_nonce, aadb, aad_len, ct, pt_len, tag, pt2) != 0);
    }
}

static void chk_hkdf_oracle(const char *name,
    const char *ikm_hex, size_t ikm_len,
    const char *salt_hex, size_t salt_len,
    const char *info_hex, size_t info_len,
    size_t L, const char *exp_okm_hex)
{
    uint8_t ikm[256], salt[256], info[256], okm[1024], okm2[1024], e[1024];
    if (ikm_len) bfh(ikm_hex, ikm, ikm_len);
    if (salt_len) bfh(salt_hex, salt, salt_len);
    if (info_len) bfh(info_hex, info, info_len);
    uint8_t prk[32];
    if (wubu_hkdf_extract(salt_len ? salt : NULL, salt_len, ikm, ikm_len, prk) != 0) { chk(name, 0); return; }
    if (wubu_hkdf_expand(prk, info_len ? info : NULL, info_len, okm, L) != 0) { chk(name, 0); return; }
    bfh(exp_okm_hex, e, L);
    chk(name, memcmp(okm, e, L) == 0);
    if (wubu_hkdf(salt_len ? salt : NULL, salt_len, ikm, ikm_len,
                  info_len ? info : NULL, info_len, okm2, L) == 0
        && memcmp(okm, okm2, L) == 0)
        chk(name, 1);
    else
        chk(name, 0);
}

static void test_aead_oracle_edge(void)
{
    bfh("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f", g_key, 32);
    bfh("070000004041424344454647", g_nonce, 12);
    bfh("50515253c0c1c2c3c4c5c6c7", g_aad12, 12);

    static const char pt114_hex[] =
        "4c616469657320616e642047656e746c"
        "656d656e206f662074686520636c6173"
        "73206f66202739393a20496620492063"
        "6f756c64206f6666657220796f75206f"
        "6e6c79206f6e652074697020666f7220"
        "746865206675747572652c2073756e73"
        "637265656e20776f756c642062652069"
        "742e";
    uint8_t pt[256], pt65[65], pt129[129];
    bfh(pt114_hex, pt, 114);
    fill_repeat(pt65, 65, 0x41);
    fill_repeat(pt129, 129, 0x42);

    /* empty AAD: ct is AAD-independent (== RFC ct) but the tag differs
     * (length block LE64(0)||LE64(114)). */
    chk_aead_oracle("AEAD edge aad0_pt114", g_aad12, 0, pt, 114,
        "d31a8d34648e60db7b86afbc53ef7ec2a4aded51296e08fea9e2b5a736ee62d6"
        "3dbea45e8ca9671282fafb69da92728b1a71de0a9e060b2905d6a5b67ecd3b"
        "3692ddbd7f2d778b8c9803aee328091b58fab324e4fad675945585808b4831"
        "d7bc3ff4def08e4b7a9de576d26586cec64b6116",
        "6a23a4681fd59456aea1d29f82477216");
    /* tag-only: RFC AAD, empty plaintext */
    chk_aead_oracle("AEAD edge aad12_pt0", g_aad12, 12, pt, 0,
        "", "e622e5647a38d967a7ecbcb46c7f675c");
    /* tag-only: empty AAD + empty plaintext (both lengths zero) */
    chk_aead_oracle("AEAD edge aad0_pt0", g_aad12, 0, pt, 0,
        "", "a0784d7a4716f3feb4f64e7f4b39bf04");
    /* 65-byte block boundary (64+1), empty AAD / RFC AAD: ct identical, tags differ */
    chk_aead_oracle("AEAD edge aad0_pt65", g_aad12, 0, pt65, 65,
        "de3aa81c40bc01fb54a3ceba77c04bef8081c97e48402f9f9ccb91c614c342e4"
        "0fdf8a79edcf1f6af99bf34ebb9a13a93445f32fff282c0e21e5c48e50f95a18bd",
        "0797592763e835e812b302f93fb146b1");
    chk_aead_oracle("AEAD edge aad12_pt65", g_aad12, 12, pt65, 65,
        "de3aa81c40bc01fb54a3ceba77c04bef8081c97e48402f9f9ccb91c614c342e4"
        "0fdf8a79edcf1f6af99bf34ebb9a13a93445f32fff282c0e21e5c48e50f95a18bd",
        "263ea5677270531a1425ad3ba5d98eb6");
    /* 129-byte (2 blocks + 1), RFC AAD */
    chk_aead_oracle("AEAD edge aad12_pt129", g_aad12, 12, pt129, 129,
        "dd39ab1f43bf02f857a0cdb974c348ec8382ca7d4b432c9c9fc892c517c041e7"
        "0cdc897aeecc1c69fa98f04db89910aa3746f02cfc2b2f0d22e6c78d53fa591b"
        "bef3861d005baceeae289c810c242b3acc990386dee143a365a2eee97906fb8d"
        "1ec4f9d7a2294fb0d258f407a6e9a460577a4e418c772e95e43421b99fadbd26"
        "37",
        "6352cd9b9208df55ff67875e92dfee58");
}

static void test_hkdf_oracle_edge(void)
{
    static const char ikm1[]  = "0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b0b"; /* 22 x 0b */
    static const char salt13[] = "000102030405060708090a0b0c";
    static const char info10[] = "f0f1f2f3f4f5f6f7f8f9";

    chk_hkdf_oracle("HKDF edge L=1", ikm1, 21, salt13, 13, info10, 10, 1, "8a");
    chk_hkdf_oracle("HKDF edge L=32 (1-block)", ikm1, 21, salt13, 13, info10, 10, 32,
        "8a343ebf7af154aef74eb9befa06127aefc81ce04df181d10ceca10853eda9ec");
    chk_hkdf_oracle("HKDF edge L=33 (2-block)", ikm1, 21, salt13, 13, info10, 10, 33,
        "8a343ebf7af154aef74eb9befa06127aefc81ce04df181d10ceca10853eda9ec02");
    chk_hkdf_oracle("HKDF edge L=80 (3-block)", ikm1, 21, salt13, 13, info10, 10, 80,
        "8a343ebf7af154aef74eb9befa06127aefc81ce04df181d10ceca10853eda9ec0255f649fa8f7f6e9e666ba46f402b7d001a124741702aadd0a3b91cac0e7e2c0ae39707bc662a23bd1efb7fdc0e83ee");
    /* empty salt + empty info, L=33 (2-block) */
    chk_hkdf_oracle("HKDF edge empty salt+info L=33", ikm1, 21, "", 0, "", 0, 33,
        "5770cf719dc783dc42674b3a8c2fd3b95d7ce67ecd10f35234434c6520b44e7d57");
    /* empty salt, info10, L=80 */
    chk_hkdf_oracle("HKDF edge empty salt L=80", ikm1, 21, "", 0, info10, 10, 80,
        "683316ac1e2c4a91162e93d49fb5347750ed16f6ed394c643fa22a9554c58e507ef2b237153d553a1eff684fb4ff05ec40c2885b9dcf945b40f474a7e5de5530835cd5cf32b4304df8c55970f8dc8cee");

    /* L=8160 (255-block max): pin start/mid/tail slices + length + one-shot==split */
    {
        uint8_t ikm[256], salt[256], info[256], prk[32];
        uint8_t okm[8160], okm2[8160];
        bfh(ikm1, ikm, 21);
        bfh(salt13, salt, 13);
        bfh(info10, info, 10);
        if (wubu_hkdf_extract(salt, 13, ikm, 21, prk) == 0
            && wubu_hkdf_expand(prk, info, 10, okm, 8160) == 0) {
            static const char s0[]  = "8a343ebf7af154aef74eb9befa06127aefc81ce04df181d10ceca10853eda9ec0255f649fa8f7f6e9e666ba46f402b7d001a124741702aadd0a3b91cac0e7e2c0ae39707bc662a23bd1efb7fdc0e83ee";
            static const char s1[]  = "ae124b78f66101ffc7c785354edd4df0cfeefb0d6d3a5b0634ae530ac283f78efa8768367aa6658d59370898ccf6271a271af24ceaa3abe89376f4f68fb6a58ace3706d429249cc40fc8c257b61fdaaf";
            static const char s2[]  = "4b1d5e9fe1873d73082baaed6f31b772978ce9c64ff537c3b3f35c9f224ae70f33975c064d8f99d02aa6158053f5dd68970e13e281a71152b59d656e63887d8c1edf623943b3fb8c080b67c8071f2544";
            static const char s3[]  = "613300a6d207e850";
            uint8_t e[80];
            int ok = 1;
            bfh(s0, e, 80); ok &= memcmp(okm, e, 80) == 0;          /* [0:80] */
            bfh(s1, e, 80); ok &= memcmp(okm + 80, e, 80) == 0;     /* [80:160] */
            bfh(s2, e, 80); ok &= memcmp(okm + 4000, e, 80) == 0;   /* [4000:4080] */
            bfh(s3, e, 8);  ok &= memcmp(okm + 8152, e, 8) == 0;    /* [8152:8160] counter-255 tail */
            chk("HKDF edge L=8160 max slices + length", ok);
            if (wubu_hkdf(salt, 13, ikm, 21, info, 10, okm2, 8160) == 0
                && memcmp(okm, okm2, 8160) == 0)
                chk("HKDF edge L=8160 one-shot == split", 1);
            else
                chk("HKDF edge L=8160 one-shot == split", 0);
        } else {
            chk("HKDF edge L=8160 max slices + length", 0);
            chk("HKDF edge L=8160 one-shot == split", 0);
        }
    }
}

int main(void)
{
    test_aead_282();
    test_streaming_282();
    test_aead_oracle_edge();
    test_hkdf_oracle_edge();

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