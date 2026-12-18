/* EG-136: secure channel (ephemeral X25519 + HKDF-SHA-256 + ChaCha20-Poly1305).
 *
 * Vectors: RFC 7748 6.1 DH (a/pub_a/b/pub_b/K) and 5.2 function vectors; the
 * derived keys and expected ciphertexts come from an independent HKDF/
 * ChaCha20-Poly1305 implementation (Python) over the RFC 7748 shared secret
 * and transcript, so they are external oracles, not self-consistency.
 */
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include "wubu_secure_channel.h"
#include "wubu_x25519.h"

static int failures = 0;
static void chk(const char *name, int ok) { printf("%s : %s\n", ok ? "ok  " : "FAIL", name); if (!ok) failures++; }

static void bfh(const char *hex, uint8_t *out, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        unsigned int v = 0;
        sscanf(hex + 2 * i, "%2x", &v);
        out[i] = (uint8_t)v;
    }
}
static int heq(const uint8_t *buf, const char *hex, size_t n)
{
    uint8_t e[512];
    if (n * 2 > sizeof e) return 0;
    bfh(hex, e, n);
    return memcmp(buf, e, n) == 0;
}

/* RFC 7748 6.1 DH test vector */
static const char HEX_A[]    = "77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a";
static const char HEX_PUNA[] = "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a";
static const char HEX_B[]    = "5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb";
static const char HEX_PUNB[] = "de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f";
static const char HEX_K[]    = "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742";

/* independent key-schedule + ciphertext oracles (RFC 7748 K, transcript=pub_a||pub_b) */
static const char HEX_C2S[] = "eac9c2f5cb1862706522fcaab6256aa4da4d7d88866f296afba276d7343f7ba5";
static const char HEX_S2C[] = "3ca7ef4f95216ec14dcab1514731eac08e3bb6ddc4402c988fd5c310bf691185";
static const char HEX_CT0_C2S_HELLO[] = "134237535eb0dacad1a1caa36b7aac9efd176d79ec"; /* "hello", c2s, ctr0 */
static const char HEX_CT1_C2S_WORLD[] = "d8fe6b30b64d40f41f8c7090d06816ba634cd70ebd75"; /* "world!", c2s, ctr1 */
static const char HEX_CT0_S2C_HI[]    = "2f0396ec10a497af33e919e6169db5677f54"; /* "hi", s2c, ctr0 */

static void test_x25519_vectors(void)
{
    uint8_t out[32], exp[32], s[32], u[32];
    /* 5.2 vector 1 */
    bfh("a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4", s, 32);
    bfh("e6db6867583030db3594c1a424b15f7c726624ec26b3353b10a903a6d0ab1c4c", u, 32);
    bfh("c3da55379de9c6908e94ea4df28d084f32eccf03491c71f754b4075577a28552", exp, 32);
    chk("X25519 5.2 vec1", wubu_x25519(out, s, u) == WUBU_X25519_OK && memcmp(out, exp, 32) == 0);
    /* 5.2 vector 2 */
    bfh("4b66e9d4d1b4673c5ad22691957d6af5c11b6421e0ea01d42ca4169e7918ba0d", s, 32);
    bfh("e5210f12786811d3f4b7959d0538ae2c31dbe7106fc03c3efc4cd549c715a493", u, 32);
    bfh("95cbde9476e8907d7aade45cb4b873f88b595a68799fa152e6f8f7647aac7957", exp, 32);
    chk("X25519 5.2 vec2", wubu_x25519(out, s, u) == WUBU_X25519_OK && memcmp(out, exp, 32) == 0);
}

static void test_rfc7748_dh(void)
{
    uint8_t a[32], b[32], pa[32], pb[32], K[32], shared[32], zero[32];
    bfh(HEX_A, a, 32); bfh(HEX_PUNA, pa, 32); bfh(HEX_B, b, 32);
    bfh(HEX_PUNB, pb, 32); bfh(HEX_K, K, 32); memset(zero, 0, sizeof zero);
    chk("RFC7748 DH X25519(a,pub_b)==K", wubu_x25519(shared, a, pb) == WUBU_X25519_OK && memcmp(shared, K, 32) == 0);
    chk("RFC7748 DH X25519(b,pub_a)==K", wubu_x25519(shared, b, pa) == WUBU_X25519_OK && memcmp(shared, K, 32) == 0);
    memset(shared, 0xAA, sizeof shared);
    int rc = wubu_x25519(shared, a, zero);
    chk("RFC7748 low-order/all-zero -> LOW_ORDER + zeroed",
        rc == WUBU_X25519_LOW_ORDER && shared[0] == 0 && shared[31] == 0);
}

static void test_key_schedule(void)
{
    uint8_t a[32], b[32], pa[32], pb[32];
    uint8_t c2s[32], s2c[32], c2s2[32], s2c2[32];
    bfh(HEX_A, a, 32); bfh(HEX_B, b, 32); bfh(HEX_PUNA, pa, 32); bfh(HEX_PUNB, pb, 32);
    wubu_sc init, resp;
    chk("key schedule: init initiator", wubu_sc_init(&init, 1, a, pb) == WUBU_SC_OK);
    chk("key schedule: init responder", wubu_sc_init(&resp, 0, b, pa) == WUBU_SC_OK);
    chk("key schedule: export c2s == oracle", wubu_sc_keys(&init, c2s, s2c) == WUBU_SC_OK && heq(c2s, HEX_C2S, 32));
    chk("key schedule: export s2c == oracle", heq(s2c, HEX_S2C, 32));
    chk("key schedule: responder c2s == oracle", wubu_sc_keys(&resp, c2s2, s2c2) == WUBU_SC_OK
        && heq(c2s2, HEX_C2S, 32) && heq(s2c2, HEX_S2C, 32));
    chk("key schedule: both sides agree", memcmp(c2s, c2s2, 32) == 0 && memcmp(s2c, s2c2, 32) == 0);
}

static void test_roundtrip_oracle(void)
{
    uint8_t a[32], b[32], pa[32], pb[32];
    uint8_t pt[256], ct[512];
    size_t ptlen, ctlen;
    bfh(HEX_A, a, 32); bfh(HEX_B, b, 32); bfh(HEX_PUNA, pa, 32); bfh(HEX_PUNB, pb, 32);
    wubu_sc init, resp;
    wubu_sc_init(&init, 1, a, pb);
    wubu_sc_init(&resp, 0, b, pa);

    memset(pt, 0, sizeof pt); memcpy(pt, "hello", 5);
    ctlen = sizeof ct;
    chk("roundtrip: init.send('hello') == oracle ct0", wubu_sc_send(&init, pt, 5, ct, &ctlen) == WUBU_SC_OK
        && ctlen == 21 && heq(ct, HEX_CT0_C2S_HELLO, 21));
    ptlen = sizeof pt;
    chk("roundtrip: resp.recv('hello')", wubu_sc_recv(&resp, ct, ctlen, pt, &ptlen) == WUBU_SC_OK && ptlen == 5 && memcmp(pt, "hello", 5) == 0);

    memset(pt, 0, sizeof pt); memcpy(pt, "world!", 6);
    ctlen = sizeof ct;
    chk("roundtrip: init.send('world!') == oracle ct1", wubu_sc_send(&init, pt, 6, ct, &ctlen) == WUBU_SC_OK
        && ctlen == 22 && heq(ct, HEX_CT1_C2S_WORLD, 22));
    ptlen = sizeof pt;
    chk("roundtrip: resp.recv('world!')", wubu_sc_recv(&resp, ct, ctlen, pt, &ptlen) == WUBU_SC_OK && ptlen == 6 && memcmp(pt, "world!", 6) == 0);

    memset(pt, 0, sizeof pt); memcpy(pt, "hi", 2);
    ctlen = sizeof ct;
    chk("roundtrip: resp.send('hi') == oracle ct0_s2c", wubu_sc_send(&resp, pt, 2, ct, &ctlen) == WUBU_SC_OK
        && ctlen == 18 && heq(ct, HEX_CT0_S2C_HI, 18));
    ptlen = sizeof pt;
    chk("roundtrip: init.recv('hi')", wubu_sc_recv(&init, ct, ctlen, pt, &ptlen) == WUBU_SC_OK && ptlen == 2 && memcmp(pt, "hi", 2) == 0);

    const char *msgs_i[] = { "three", "four", "five" };
    const char *msgs_r[] = { "six", "seven" };
    int ok = 1;
    for (int i = 0; i < 3; i++) {
        memset(pt, 0, sizeof pt); size_t l = strlen(msgs_i[i]); memcpy(pt, msgs_i[i], l);
        ctlen = sizeof ct;
        if (wubu_sc_send(&init, pt, l, ct, &ctlen) != WUBU_SC_OK) ok = 0;
        ptlen = sizeof pt;
        if (wubu_sc_recv(&resp, ct, ctlen, pt, &ptlen) != WUBU_SC_OK || ptlen != l || memcmp(pt, msgs_i[i], l) != 0) ok = 0;
    }
    for (int i = 0; i < 2; i++) {
        memset(pt, 0, sizeof pt); size_t l = strlen(msgs_r[i]); memcpy(pt, msgs_r[i], l);
        ctlen = sizeof ct;
        if (wubu_sc_send(&resp, pt, l, ct, &ctlen) != WUBU_SC_OK) ok = 0;
        ptlen = sizeof pt;
        if (wubu_sc_recv(&init, ct, ctlen, pt, &ptlen) != WUBU_SC_OK || ptlen != l || memcmp(pt, msgs_r[i], l) != 0) ok = 0;
    }
    chk("roundtrip: multi-message both directions + counters", ok);
}

static void test_tamper_reject(void)
{
    uint8_t a[32], b[32], pa[32], pb[32];
    uint8_t pt[256], ct[512], ct_orig[512];
    size_t ptlen, ctlen;
    bfh(HEX_A, a, 32); bfh(HEX_B, b, 32); bfh(HEX_PUNA, pa, 32); bfh(HEX_PUNB, pb, 32);
    wubu_sc init, resp;
    wubu_sc_init(&init, 1, a, pb);
    wubu_sc_init(&resp, 0, b, pa);
    memset(pt, 0, sizeof pt); memcpy(pt, "integrity-check", 14);
    ctlen = sizeof ct;
    wubu_sc_send(&init, pt, 14, ct_orig, &ctlen);
    memcpy(ct, ct_orig, ctlen);
    ct[10] ^= 0x01;   /* flip a ciphertext bit on the copy */
    ptlen = sizeof pt;
    chk("tamper: flipped ciphertext rejected (counter NOT advanced)",
        wubu_sc_recv(&resp, ct, ctlen, pt, &ptlen) == WUBU_SC_DECRYPT);
    /* the original un-tampered counter-0 record still decrypts -> the failed recv did not consume the counter */
    ptlen = sizeof pt;
    chk("tamper: original valid record still decrypts after failed recv (counter not advanced)",
        wubu_sc_recv(&resp, ct_orig, ctlen, pt, &ptlen) == WUBU_SC_OK && ptlen == 14);
}

static void test_replay_reject(void)
{
    uint8_t a[32], b[32], pa[32], pb[32];
    uint8_t pt[256], ct[512], ct0[512];
    size_t ptlen, ctlen;
    bfh(HEX_A, a, 32); bfh(HEX_B, b, 32); bfh(HEX_PUNA, pa, 32); bfh(HEX_PUNB, pb, 32);
    wubu_sc init, resp;
    wubu_sc_init(&init, 1, a, pb);
    wubu_sc_init(&resp, 0, b, pa);
    memset(pt, 0, sizeof pt); memcpy(pt, "replay-me", 9);
    ctlen = sizeof ct;
    wubu_sc_send(&init, pt, 9, ct0, &ctlen);
    ptlen = sizeof pt;
    chk("replay: first delivery ok", wubu_sc_recv(&resp, ct0, ctlen, pt, &ptlen) == WUBU_SC_OK);
    ptlen = sizeof pt;
    chk("replay: resent old record rejected", wubu_sc_recv(&resp, ct0, ctlen, pt, &ptlen) == WUBU_SC_DECRYPT);
}

static void test_directional_separation(void)
{
    uint8_t a[32], b[32], pa[32], pb[32];
    uint8_t pt[256], ct[512];
    size_t ptlen, ctlen;
    bfh(HEX_A, a, 32); bfh(HEX_B, b, 32); bfh(HEX_PUNA, pa, 32); bfh(HEX_PUNB, pb, 32);
    wubu_sc init, resp;
    wubu_sc_init(&init, 1, a, pb);
    wubu_sc_init(&resp, 0, b, pa);
    memset(pt, 0, sizeof pt); memcpy(pt, "wrong-way", 9);
    ctlen = sizeof ct;
    wubu_sc_send(&init, pt, 9, ct, &ctlen);
    ptlen = sizeof pt;
    chk("direction: initiator cannot open its own outbound record",
        wubu_sc_recv(&init, ct, ctlen, pt, &ptlen) == WUBU_SC_DECRYPT);
    ptlen = sizeof pt;
    chk("direction: responder opens the same record",
        wubu_sc_recv(&resp, ct, ctlen, pt, &ptlen) == WUBU_SC_OK && ptlen == 9);
}

static void test_low_order_reject(void)
{
    uint8_t a[32], zero[32];
    uint8_t c2s[32], s2c[32];
    wubu_sc bad;
    bfh(HEX_A, a, 32); memset(zero, 0, sizeof zero); memset(c2s, 0xAA, 32); memset(s2c, 0xAA, 32);
    chk("low-order: init with all-zero peer pub refused",
        wubu_sc_init(&bad, 1, a, zero) == WUBU_SC_LOW_ORDER);
    wubu_sc_keys(&bad, c2s, s2c);
    chk("low-order: refused session keys are zero", c2s[0] == 0 && c2s[31] == 0 && s2c[0] == 0 && s2c[31] == 0);
}

int main(void)
{
    test_x25519_vectors();
    test_rfc7748_dh();
    test_key_schedule();
    test_roundtrip_oracle();
    test_tamper_reject();
    test_replay_reject();
    test_directional_separation();
    test_low_order_reject();
    printf("\nEG-136 %s (%d fails)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
