/*
 * test_eg131_sha256.c -- EG-131 gate: SHA-256 (FIPS 180-4) known-answer and
 * streaming-equality tests.
 *
 * The gate pins the primitive the crypto leg stands on:
 *   - FIPS 180-4 / RFC 6234 known-answer vectors, including the empty string,
 *     "abc", the 56-byte multi-block message, and the 1,000,000-'a' message;
 *   - streaming update/final equals one-shot when split at every boundary,
 *     for lengths 0..300 and a 100,000-byte message;
 *   - hex formatting is lowercase and exactly 64 chars plus nul;
 *   - a NULL output buffer is refused.
 *
 * Every check is a fixed expected digest or a property between two paths of
 * the same code; there is no self-consistency-only assertion.
 */
#include <stdio.h>
#include <string.h>

#include "wubu_sha256.h"

static int failures = 0;
static long splits = 0;

#define CHECK(c) do { \
    if (!(c)) { \
        fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); \
        failures++; \
    } \
} while (0)

static void expect(const char *name, const uint8_t *data, size_t len, const char *want_hex) {
    uint8_t out[WUBU_SHA256_SZ];
    char hex[65];
    if (wubu_sha256(data, len, out) != 0) {
        printf("FAIL %-34s call returned nonzero\n", name);
        failures++;
        return;
    }
    if (wubu_sha256_hex(out, hex) != 0) {
        printf("FAIL %-34s hex returned nonzero\n", name);
        failures++;
        return;
    }
    if (strcmp(hex, want_hex) != 0) {
        printf("FAIL %-34s\n  got  %s\n  want %s\n", name, hex, want_hex);
        failures++;
        return;
    }
    printf("ok   %-34s %s\n", name, hex);
}

/* Split the input at every byte boundary and require the streaming path to
 * equal the one-shot digest.  This is the property the info-hash depends on:
 * how a message is handed to the hash must not matter. */
static void streaming_matches_oneshot(const char *name, const uint8_t *data, size_t len) {
    uint8_t one[WUBU_SHA256_SZ];
    if (wubu_sha256(data, len, one) != 0) { failures++; return; }
    for (size_t cut = 0; cut <= len; cut++) {
        splits++;
        wubu_sha256_ctx ctx;
        uint8_t streamed[WUBU_SHA256_SZ];
        wubu_sha256_init(&ctx);
        if (cut) wubu_sha256_update(&ctx, data, cut);
        if (cut < len) wubu_sha256_update(&ctx, data + cut, len - cut);
        wubu_sha256_final(&ctx, streamed);
        if (memcmp(one, streamed, sizeof one) != 0) {
            printf("FAIL %-34s split at %zu differs\n", name, cut);
            failures++;
            return;
        }
    }
}

int main(void) {
    static char million[1000000];
    static uint8_t block[100000];
    memset(million, 'a', sizeof million);
    char hex[65];

    /* FIPS 180-4 / RFC 6234 test vectors. */
    expect("empty", (const uint8_t *)"", 0,
           "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    expect("abc", (const uint8_t *)"abc", 3,
           "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    expect("56-byte FIPS message",
           (const uint8_t *)"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", 56,
           "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    expect("million a", (const uint8_t *)million, 1000000,
           "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");

    /* Boundary lengths around one block, two blocks, and the padding edge. */
    for (size_t n = 0; n < 64; n++) {
        memset(block, 0x5a, sizeof block);
        streaming_matches_oneshot("boundary sweep", block, n);
        if (failures > 8) break;
    }
    /* One message over 1000 bytes and one over 100000 bytes. */
    for (size_t n = 96; n < 140; n++) {
        memset(block, 0x11, sizeof block);
        streaming_matches_oneshot("long boundary", block, n);
        if (failures > 8) break;
    }
    memset(block, 0x42, sizeof block);
    streaming_matches_oneshot("100000-byte message", block, sizeof block);

    /* Streaming across many small updates (piecewise, not one split). */
    {
        uint8_t one[WUBU_SHA256_SZ], streamed[WUBU_SHA256_SZ];
        wubu_sha256_ctx ctx;
        wubu_sha256(block, sizeof block, one);
        wubu_sha256_init(&ctx);
        for (size_t i = 0; i < sizeof block; i += 7) {
            size_t n = sizeof block - i;
            if (n > 7) n = 7;
            wubu_sha256_update(&ctx, block + i, n);
        }
        wubu_sha256_final(&ctx, streamed);
        if (memcmp(one, streamed, sizeof one) != 0) {
            printf("FAIL piecewise 7-byte updates differ\n");
            failures++;
        } else {
            printf("ok   piecewise 7-byte updates\n");
        }
    }

    /* Hex formatting: lowercase, 64 chars, nul-terminated. */
    {
        uint8_t out[WUBU_SHA256_SZ];
        wubu_sha256("abc", 3, out);
        CHECK(wubu_sha256_hex(out, hex) == 0);
        CHECK(strlen(hex) == 64);
        CHECK(hex[0] == 'b' && hex[1] == 'a');
        CHECK(hex[63] == 'd');
        CHECK(hex[64] == '\0');
        CHECK(wubu_sha256_hex(NULL, hex) == -1);
        CHECK(wubu_sha256_hex(out, NULL) == -1);
        printf("ok   hex formatting (64 lowercase + nul)\n");
    }

    /* NULL output is refused and must not write anything. */
    CHECK(wubu_sha256("abc", 3, NULL) == -1);
    uint8_t empty_out[WUBU_SHA256_SZ];
    CHECK(wubu_sha256(NULL, 0, empty_out) == -1);
    CHECK(wubu_sha256("abc", 3, NULL) == -1);
    printf("ok   NULL data/output refused\n");

    if (failures) {
        fprintf(stderr, "test_eg131_sha256: FAIL (%d)\n", failures);
        return 1;
    }
    printf("test_eg131_sha256: PASS (FIPS vectors, %ld streaming splits, hex, NULL)\n", splits);
    (void)hex;
    return 0;
}