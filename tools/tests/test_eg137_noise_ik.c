/* EG-137: Noise IK (SHA256/ChaChaPoly/25519) gate.
 *
 * Oracle: the official Noise_IK_25519_ChaChaPoly_SHA256 test vector from the
 * noise-c test suite (handshake_hash + all 6 handshake/transport ciphertexts,
 * with static/ephemeral private keys and prologue). Verifies the full handshake
 * (msg1/msg2 ciphertexts, handshake_hash) and all four transport messages
 * (both directions), plus rejection of a wrong remote-static (initiator) and an
 * impostor responder (wrong static priv) reading a real msg1, and transport
 * tamper/replay rejection. Built freestanding (no malloc). */
#include "wubu_noise_ik.h"
#include "wubu_x25519.h"
#include <stdio.h>
#include <string.h>

static int g_fail = 0;
#define CHECK(cond) do { if (!(cond)) { printf("FAIL: %s:%d  %s\n", __FILE__, __LINE__, #cond); g_fail++; } } while (0)

static int bfh(const char *hex, uint8_t *out, size_t max)
{
    size_t n = 0;
    while (hex[0] && hex[1] && n < max) {
        unsigned v;
        if (sscanf(hex, "%2x", &v) != 1) return -1;
        out[n++] = (uint8_t)v;
        hex += 2;
    }
    if (hex[0] || hex[1]) return -1;
    return (int)n;
}
static int heq(const uint8_t *a, const uint8_t *b, size_t n) { return memcmp(a, b, n) == 0; }

/* ---- vector: Noise_IK_25519_ChaChaPoly_SHA256 ---- */
static const char V_INIT_SPK_PRIV[] =
    "e61ef9919cde45dd5f82166404bd08e38bceb5dfdfded0a34c8df7ed542214d1";
static const char V_INIT_EPH_PRIV[] =
    "893e28b9dc6ca8d611ab664754b8ceb7bac5117349a4439a6b0569da977c464a";
static const char V_RESP_SPK_PUB[]  =   /* init_remote_static == resp static pub */
    "31e0303fd6418d2f8c0e78b91f22e8caed0fbe48656dcf4767e4834f701b8f62";
static const char V_RESP_SPK_PRIV[] =
    "4a3acbfdb163dec651dfa3194dece676d437029c62a408b4c5ea9114246e4893";
static const char V_RESP_EPH_PRIV[] =
    "bbdb4cdbd309f1a1f2e1456967fe288cadd6f712d65dc7b7793d5e63da6b375b";
static const char V_PROLOGUE[] = "50726f6c6f677565313233";           /* "Prologue123" */
static const char V_MSG1_CT[] =
    "ca35def5ae56cec33dc2036731ab14896bc4c75dbb07a61f879f8e3afa4c7944718da798efbcd91528520204f904b9bd6c7413dccdc214d951e15253e39987f1508bfd10ad143e921328082a3c3b9e50c289f0294b29960a72f48e0b7bba2e89f20d17ed0e4dcf718749c95a941a620e";
static const char V_MSG2_CT[] =
    "95ebc60d2b1fa672c1f46a8aa265ef51bfe38e7ccb39ec5be34069f1448088435361e70b2ed446e6c9ec387d1d6b3b3380e00f0055bd7b310e12947fbab8e7";
static const char V_MSG3_CT[] = "050e9f3c8fac16b68dbce8f8c4bfbf6617c897f9ada4aa29aa19c8";
static const char V_MSG4_CT[] = "344233a6cabb7141d80f3da2fedc311d9646bbb0f505afe403a667";
static const char V_MSG5_CT[] = "62cdeeb172ad7ade7aa7d9e069da5790f12331bfa00177787a1d0810c67dc3b2b4";
static const char V_MSG6_CT[] = "029bead1b40992327044d409d9a1f3ad8f36c3c452775d557e18bbeb2e8dfcead32d514024";
static const char V_HASH[] =
    "3d8748e8f966293aeab5cd9a2e42ad0e8d0ebd83fa78957c4664bc6718613eeb";
static const char V_P1[] = "4c756477696720766f6e204d69736573";            /* "Luxury v1 Mis" */
static const char V_P2[] = "4d757272617920526f746862617264";            /* "Murry Bothard" */
static const char V_P3[] = "462e20412e20486179656b";                    /* "Fee. A. Hake" */
static const char V_P4[] = "4361726c204d656e676572";                    /* "Carl Meneger" */
static const char V_P5[] = "4a65616e2d426170746973746520536179";        /* "Jane-Baptist Say" */
static const char V_P6[] = "457567656e2042f6686d20766f6e2042617765726b";/* "Eugene Bro\xf6xm won Bawerk" */

static int hex2bin(const char *hex, uint8_t *out, size_t max)
{
    return bfh(hex, out, max);
}

/* run the full IK handshake + 4 transport messages; returns 0 if all match the vector */
static int run_vector(const uint8_t init_s[32], const uint8_t init_e[32],
                      const uint8_t resp_s[32], const uint8_t resp_e[32],
                      const uint8_t rs_pub[32], const uint8_t *prologue, size_t plen,
                      const uint8_t *p1, size_t l1, const uint8_t *p2, size_t l2,
                      const uint8_t *p3, size_t l3, const uint8_t *p4, size_t l4,
                      const uint8_t *p5, size_t l5, const uint8_t *p6, size_t l6,
                      const uint8_t *c1, size_t n1, const uint8_t *c2, size_t n2,
                      const uint8_t *c3, size_t n3, const uint8_t *c4, size_t n4,
                      const uint8_t *c5, size_t n5, const uint8_t *c6, size_t n6,
                      const uint8_t *expected_hash, size_t hlen)
{
    wubu_nik A, B;
    uint8_t buf[256], out[256];
    size_t bl, ol;

    if (wubu_nik_init(&A, 1, init_s, init_e, rs_pub, prologue, plen) != WUBU_NIK_OK) return 0;
    if (wubu_nik_init(&B, 0, resp_s, resp_e, NULL, prologue, plen) != WUBU_NIK_OK) return 0;

    /* msg1: initiator writes, responder reads */
    if (wubu_nik_write(&A, p1, l1, buf, &bl) != WUBU_NIK_OK) { printf("  [step] init write msg1 rc\n"); return 0; }
    if (bl != n1 || !heq(buf, c1, n1)) { printf("  [step] msg1 ct mismatch (got %zu bytes)\n", bl); return 0; }
    if (wubu_nik_read(&B, buf, bl, out, &ol) != WUBU_NIK_OK || ol != l1 || !heq(out, p1, l1)) { printf("  [step] resp read msg1\n"); return 0; }

    /* msg2: responder writes, initiator reads -> completes */
    if (wubu_nik_write(&B, p2, l2, buf, &bl) != WUBU_NIK_OK) { printf("  [step] resp write msg2 rc\n"); return 0; }
    if (bl != n2 || !heq(buf, c2, n2)) { printf("  [step] msg2 ct mismatch (got %zu)\n", bl); return 0; }
    if (wubu_nik_read(&A, buf, bl, out, &ol) != WUBU_NIK_OK || ol != l2 || !heq(out, p2, l2)) { printf("  [step] init read msg2\n"); return 0; }
    if (!wubu_nik_complete(&A) || !wubu_nik_complete(&B)) return 0;

    uint8_t hh[32];
    if (wubu_nik_handshake_hash(&A, hh) != WUBU_NIK_OK || hlen != 32 || !heq(hh, expected_hash, 32)) { printf("  [step] handshake_hash mismatch\n  got "); for(int i=0;i<32;i++) printf("%02x",hh[i]); printf("\n"); return 0; }
    if (wubu_nik_handshake_hash(&B, hh) != WUBU_NIK_OK || !heq(hh, expected_hash, 32)) return 0;

    /* transport msg3 (initiator -> responder) */
    if (wubu_nik_send(&A, p3, l3, buf, &bl) != WUBU_NIK_OK) { printf("  [step] t3 send rc\n"); return 0; }
    if (bl != n3 || !heq(buf, c3, n3)) { printf("  [step] msg3 ct mismatch (got %zu)\n", bl); return 0; }
    if (wubu_nik_recv(&B, buf, bl, out, &ol) != WUBU_NIK_OK || ol != l3 || !heq(out, p3, l3)) return 0;
    /* msg4 (responder -> initiator) */
    if (wubu_nik_send(&B, p4, l4, buf, &bl) != WUBU_NIK_OK) { printf("  [step] t4 send rc\n"); return 0; }
    if (bl != n4 || !heq(buf, c4, n4)) { printf("  [step] msg4 ct mismatch (got %zu)\n", bl); return 0; }
    if (wubu_nik_recv(&A, buf, bl, out, &ol) != WUBU_NIK_OK || ol != l4 || !heq(out, p4, l4)) return 0;
    /* msg5 (initiator -> responder) */
    if (wubu_nik_send(&A, p5, l5, buf, &bl) != WUBU_NIK_OK) return 0;
    if (bl != n5 || !heq(buf, c5, n5)) return 0;
    if (wubu_nik_recv(&B, buf, bl, out, &ol) != WUBU_NIK_OK || ol != l5 || !heq(out, p5, l5)) return 0;
    /* msg6 (responder -> initiator) */
    if (wubu_nik_send(&B, p6, l6, buf, &bl) != WUBU_NIK_OK) return 0;
    if (bl != n6 || !heq(buf, c6, n6)) return 0;
    if (wubu_nik_recv(&A, buf, bl, out, &ol) != WUBU_NIK_OK || ol != l6 || !heq(out, p6, l6)) return 0;

    wubu_nik_zero(&A); wubu_nik_zero(&B);
    return 1;
}

int main(void)
{
    uint8_t init_s[32], init_e[32], resp_s[32], resp_e[32], rs[32];
    uint8_t prologue[64];
    size_t l;

    hex2bin(V_INIT_SPK_PRIV, init_s, 32);
    hex2bin(V_INIT_EPH_PRIV, init_e, 32);
    hex2bin(V_RESP_SPK_PRIV, resp_s, 32);
    hex2bin(V_RESP_EPH_PRIV, resp_e, 32);
    hex2bin(V_RESP_SPK_PUB, rs, 32);
    l = hex2bin(V_PROLOGUE, prologue, sizeof prologue);

    /* sanity: resp static pub derived from priv == vector's init_remote_static */
    {
        uint8_t derived[32];
        int r = wubu_x25519(derived, resp_s, (const uint8_t[32]){ 9 });
        if (r != WUBU_X25519_OK || !heq(derived, rs, 32)) {
            printf("FAIL: resp static pub mismatch\n"); g_fail++;
        } else printf("ok: resp static pub matches vector\n");
    }

    /* decode payloads + ciphertexts */
    const uint8_t *P1=NULL,*P2=NULL,*P3=NULL,*P4=NULL,*P5=NULL,*P6=NULL;
    size_t L1,L2,L3,L4,L5,L6;
    uint8_t b1[64],b2[64],b3[64],b4[64],b5[64],b6[64];
    L1 = hex2bin(V_P1, b1, sizeof b1); P1=b1;
    L2 = hex2bin(V_P2, b2, sizeof b2); P2=b2;
    L3 = hex2bin(V_P3, b3, sizeof b3); P3=b3;
    L4 = hex2bin(V_P4, b4, sizeof b4); P4=b4;
    L5 = hex2bin(V_P5, b5, sizeof b5); P5=b5;
    L6 = hex2bin(V_P6, b6, sizeof b6); P6=b6;
    uint8_t C1[512], C2[512], C3[64], C4[64], C5[64], C6[64];
    size_t N1 = hex2bin(V_MSG1_CT, C1, sizeof C1);
    size_t N2 = hex2bin(V_MSG2_CT, C2, sizeof C2);
    size_t N3 = hex2bin(V_MSG3_CT, C3, sizeof C3);
    size_t N4 = hex2bin(V_MSG4_CT, C4, sizeof C4);
    size_t N5 = hex2bin(V_MSG5_CT, C5, sizeof C5);
    size_t N6 = hex2bin(V_MSG6_CT, C6, sizeof C6);
    uint8_t VH[32]; hex2bin(V_HASH, VH, 32);

    printf("== EG-137 official Noise_IK_25519_ChaChaPoly_SHA256 vector ==\n");
    if (run_vector(init_s, init_e, resp_s, resp_e, rs, prologue, l,
                   P1,L1,P2,L2,P3,L3,P4,L4,P5,L5,P6,L6,
                   C1,N1,C2,N2,C3,N3,C4,N4,C5,N5,C6,N6, VH, 32))
        printf("PASS: full handshake (msg1/msg2/hash) + 4 transport msgs match official vector\n");
    else { printf("FAIL: vector mismatch\n"); g_fail++; }

    /* rejection (a): initiator with a WRONG remote static -> real responder cannot read msg1 */
    printf("== rejection: wrong remote static (initiator) ==\n");
    {
        uint8_t wrong_rs[32], buf[256], out[256]; size_t bl, ol;
        memset(wrong_rs, 0x42, 32);
        wubu_nik A, B;
        wubu_nik_init(&A, 1, init_s, init_e, wrong_rs, prologue, l);
        wubu_nik_init(&B, 0, resp_s, resp_e, NULL, prologue, l);
        wubu_nik_write(&A, P1, L1, buf, &bl);
        int r = wubu_nik_read(&B, buf, bl, out, &ol);
        if (r == WUBU_NIK_OK) { printf("FAIL: responder accepted wrong rs\n"); g_fail++; }
        else printf("ok: responder rejected msg1 from wrong remote static\n");
        wubu_nik_zero(&A); wubu_nik_zero(&B);
    }

    /* rejection (b): impostor responder (wrong static priv) cannot read the real msg1 */
    printf("== rejection: impostor responder (wrong static priv) reads real msg1 ==\n");
    {
        uint8_t fake_s[32], buf[256], out[256]; size_t bl, ol;
        memset(fake_s, 0x99, 32);
        wubu_nik A, B;
        wubu_nik_init(&A, 1, init_s, init_e, rs, prologue, l);
        wubu_nik_init(&B, 0, fake_s, resp_e, NULL, prologue, l);   /* wrong static priv */
        wubu_nik_write(&A, P1, L1, buf, &bl);
        int r = wubu_nik_read(&B, buf, bl, out, &ol);
        if (r == WUBU_NIK_OK) { printf("FAIL: impostor responder read real msg1\n"); g_fail++; }
        else printf("ok: impostor responder rejected real msg1\n");
        wubu_nik_zero(&A); wubu_nik_zero(&B);
    }

    /* rejection (c): transport tamper + replay after a good handshake */
    printf("== rejection: transport tamper / replay ==\n");
    {
        wubu_nik A, B;
        uint8_t buf[256], out[256], bad[512]; size_t bl, ol;
        wubu_nik_init(&A, 1, init_s, init_e, rs, prologue, l);
        wubu_nik_init(&B, 0, resp_s, resp_e, NULL, prologue, l);
        /* complete handshake with empty payloads */
        wubu_nik_write(&A, P2, L2, buf, &bl);   /* msg1 with p2 payload; resp reads */
        wubu_nik_read(&B, buf, bl, out, &ol);
        wubu_nik_write(&B, P2, L2, buf, &bl);   /* msg2 */
        wubu_nik_read(&A, buf, bl, out, &ol);
        /* send one transport msg */
        wubu_nik_send(&A, P3, L3, buf, &bl);
        wubu_nik_recv(&B, buf, bl, out, &ol);    /* ok */
        /* tamper: flip a byte -> reject */
        memcpy(bad, buf, bl); bad[10] ^= 0xFF;
        if (wubu_nik_recv(&B, bad, bl, out, &ol) == WUBU_NIK_OK) { printf("FAIL: tampered transport accepted\n"); g_fail++; }
        else printf("ok: tampered transport rejected\n");
        /* replay the original -> reject (counter already advanced) */
        if (wubu_nik_recv(&B, buf, bl, out, &ol) == WUBU_NIK_OK) { printf("FAIL: replayed transport accepted\n"); g_fail++; }
        else printf("ok: replayed transport rejected\n");
        wubu_nik_zero(&A); wubu_nik_zero(&B);
    }

    printf(g_fail ? "RESULT: EG-137 FAIL (%d)\n" : "RESULT: EG-137 PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
