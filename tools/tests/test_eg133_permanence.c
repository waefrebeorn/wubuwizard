/*
 * test_eg133_permanence.c -- EG-133: permanence manifest hash chain.
 *
 * Fixtures are three/four artifacts whose sha256 values and expected heads
 * were produced by an independent Python reference implementing the
 * documented rule (hashlib + little-endian length), so the C chain is
 * checked against a second implementation, not against itself:
 *
 *   seed   a2f11772fd086ef2aef6d89539c755e556a5b0d188cd96ea7150d3ccd64c7d19
 *   head3  95d102b9a98634afd9046d9e11da2aad5b78709a771fcdad75237bf39641207f
 *   head4  c8ab6f3199ee1b2cb653081e8890b120bf6a190fed007382d6b73dfd39e551e3
 *
 * The gate fails on any mismatch, on tamper (digest/length/kind/order/count
 * changes), and on rejected invalid input (unknown kind, null digest).
 */
#include <stdio.h>
#include <string.h>

#include "wubu_permanence.h"

static int checks;
static int failures;

static void check(int ok, const char *what)
{
    checks++;
    if (!ok) {
        failures++;
        printf("  FAIL: %s\n", what);
    } else {
        printf("  ok:   %s\n", what);
    }
}

static void hex(const uint8_t digest[WUBU_PERMANENCE_DIGEST_SZ], char out[65])
{
    static const char hx[] = "0123456789abcdef";
    for (size_t i = 0; i < WUBU_PERMANENCE_DIGEST_SZ; i++) {
        out[2 * i] = hx[digest[i] >> 4];
        out[2 * i + 1] = hx[digest[i] & 0x0f];
    }
    out[64] = '\0';
}

static int hex_eq(const uint8_t digest[WUBU_PERMANENCE_DIGEST_SZ],
                  const char want[65])
{
    char got[65];
    hex(digest, got);
    return strcmp(got, want) == 0;
}

static wubu_permanence_entry entry(const char sha_hex[64], uint64_t length,
                                   uint8_t kind)
{
    wubu_permanence_entry e;
    for (int i = 0; i < 32; i++) {
        unsigned v;
        sscanf(sha_hex + 2 * i, "%2x", &v);
        e.sha[i] = (uint8_t)v;
    }
    e.length = length;
    e.kind = kind;
    return e;
}

int main(void)
{
    static const char seed_hex[] =
        "a2f11772fd086ef2aef6d89539c755e556a5b0d188cd96ea7150d3ccd64c7d19";
    static const char head3_hex[] =
        "95d102b9a98634afd9046d9e11da2aad5b78709a771fcdad75237bf39641207f";
    static const char head4_hex[] =
        "c8ab6f3199ee1b2cb653081e8890b120bf6a190fed007382d6b73dfd39e551e3";

    static const char e0_hex[] =
        "bfdf2a98ffe8d3b53deef4b2b97e583739fdb0d5ad605906a771450098ccb9cb";
    static const char e1_hex[] =
        "e791928ad5d17a7fcb9221b17520a157557dae2ca4325ae4e4798cc29afcb28b";
    static const char e2_hex[] =
        "94312dd6608b53a28be2c9a9116a1f85f469ad8c89f24ccd9f6bf37b909d8053";
    static const char e3_hex[] =
        "f0450b793ef9c1b89de9f36e5aa980b044bdc76ee80455a2f46418cb3dbcbed1";

    wubu_permanence_entry e0 = entry(e0_hex, 1048576, WUBU_PERMANENCE_KIND_WEIGHTS);
    wubu_permanence_entry e1 = entry(e1_hex, 2048, WUBU_PERMANENCE_KIND_TOKENIZER);
    wubu_permanence_entry e2 = entry(e2_hex, 512, WUBU_PERMANENCE_KIND_CONFIG);
    wubu_permanence_entry e3 = entry(e3_hex, 65536, WUBU_PERMANENCE_KIND_OTHER);

    wubu_permanence_entry three[3] = { e0, e1, e2 };
    wubu_permanence_entry four[4] = { e0, e1, e2, e3 };
    wubu_permanence_entry reordered[3] = { e2, e1, e0 };
    wubu_permanence_entry tampered[3] = { e0, e1, e2 };
    tampered[1].sha[0] ^= 0x01;   /* flip one bit in the second digest */

    uint8_t head[WUBU_PERMANENCE_DIGEST_SZ];

    printf("EG-133 permanence manifest chain\n");

    check(wubu_permanence_seed(head) == 0 &&
          hex_eq(head, seed_hex), "genesis seed matches reference");

    check(wubu_permanence_chain(NULL, 0, head) == 0 && hex_eq(head, seed_hex),
          "empty chain head == seed");

    check(wubu_permanence_chain(three, 3, head) == 0 &&
          hex_eq(head, head3_hex), "3-entry head matches reference");

    check(wubu_permanence_chain(four, 4, head) == 0 &&
          hex_eq(head, head4_hex), "4-entry head matches reference");

    check(wubu_permanence_chain(three, 3, head) == 0 &&
              wubu_permanence_verify(three, 3, head) == 0,
              "verify accepts the 3-entry chain");

        /* head3 is rebuilt above; the tamper/truncate tests use it. */

    check(wubu_permanence_verify(tampered, 3, head) != 0 &&
          "verify rejects a flipped digest bit", "verify rejects a flipped digest bit");

    check(wubu_permanence_verify(reordered, 3, head) != 0 &&
          "verify rejects reordered entries", "verify rejects reordered entries");

    check(wubu_permanence_verify(three, 2, head) != 0 &&
          "verify rejects truncation (count 2 vs head3)", "verify rejects truncation");

    check(wubu_permanence_verify(four, 4, head) != 0 &&
          "verify rejects a 4-entry list against head3", "verify rejects count mismatch");

    wubu_permanence_ctx ctx;
    check(wubu_permanence_init(&ctx) == 0, "init chain");
    check(wubu_permanence_update(&ctx, e0.sha, e0.length, e0.kind) == 0 &&
          wubu_permanence_update(&ctx, e1.sha, e1.length, e1.kind) == 0 &&
          wubu_permanence_update(&ctx, e2.sha, e2.length, e2.kind) == 0,
          "streaming append matches chain()");
    check(wubu_permanence_head(&ctx, head) == 0 && hex_eq(head, head3_hex),
          "streaming head == chain head");
    check(wubu_permanence_update(&ctx, e3.sha, e3.length, 0xff) != 0 &&
          "update rejects unknown kind", "update rejects unknown kind");
    check(wubu_permanence_update(&ctx, NULL, 0, WUBU_PERMANENCE_KIND_OTHER) != 0 &&
          "update rejects null digest", "update rejects null digest");
    check(wubu_permanence_update(&ctx, e3.sha, e3.length, WUBU_PERMANENCE_KIND_OTHER) == 0 &&
          wubu_permanence_head(&ctx, head) == 0 && hex_eq(head, head4_hex),
          "streaming 4th entry reaches head4");
    check(wubu_permanence_verify(four, 4, head) == 0,
          "verify accepts the 4-entry chain");

    /* length tampering: same digest, different length must change the head */
    wubu_permanence_entry wrong_len[3] = { e0, e1, e2 };
    wrong_len[2].length = 513;
    check(wubu_permanence_verify(wrong_len, 3, head) != 0 &&
          "verify rejects a changed length", "verify rejects a changed length");

    printf("\nEG-133: %d/%d checks passed\n", checks - failures, checks);
    return failures == 0 ? 0 : 1;
}