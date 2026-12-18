/* wubu_secure_channel.c -- see wubu_secure_channel.h for the design and the
 * authentication caveat. Reuses the tree's one-owner primitives: X25519
 * (../runtime/wubu_x25519.c), HKDF-SHA-256 (wubu_hkdf.c), ChaCha20-Poly1305
 * (wubu_chacha20poly1305.c). */
#include "wubu_secure_channel.h"
#include "wubu_x25519.h"
#include "wubu_hkdf.h"
#include "wubu_chacha20poly1305.h"
#include <string.h>

#define SC_LABEL_C2S   "wubu-sc c2s v1"
#define SC_LABEL_S2C   "wubu-sc s2c v1"
#define SC_LABEL_LEN   14
#define SC_TRANSCRIPT_SZ 64
#define SC_TAG_SZ      16
#define SC_NONCE_SZ    12

static const uint8_t SC_BASEPOINT[32] = { 9 };  /* u=9 little-endian, rest zero */

static void sc_nonce(uint8_t nonce[SC_NONCE_SZ], uint64_t counter)
{
    memset(nonce, 0, 4);
    for (int i = 0; i < 8; i++) nonce[4 + i] = (uint8_t)(counter >> (8 * i));
}

int wubu_sc_pub(const uint8_t eph_priv[32], uint8_t eph_pub[32])
{
    if (!eph_priv || !eph_pub) return WUBU_SC_ARGS;
    return wubu_x25519(eph_pub, eph_priv, SC_BASEPOINT);
}

int wubu_sc_init(wubu_sc *s, int is_initiator,
                 const uint8_t eph_priv[32], const uint8_t peer_eph_pub[32])
{
    if (!s || !eph_priv || !peer_eph_pub) return WUBU_SC_ARGS;
    memset(s, 0, sizeof *s);
    s->is_initiator = is_initiator ? 1 : 0;

    uint8_t my_pub[32], shared[32], prk[32], zero32[32];
    if (wubu_x25519(my_pub, eph_priv, SC_BASEPOINT) != WUBU_X25519_OK)
        return WUBU_SC_LOW_ORDER;
    if (wubu_x25519(shared, eph_priv, peer_eph_pub) != WUBU_X25519_OK)
        return WUBU_SC_LOW_ORDER;   /* all-zero / low-order peer: refuse */

    /* transcript = initiator_pub || responder_pub (canonical ordering) */
    if (s->is_initiator) {
        memcpy(s->transcript, my_pub, 32);
        memcpy(s->transcript + 32, peer_eph_pub, 32);
    } else {
        memcpy(s->transcript, peer_eph_pub, 32);
        memcpy(s->transcript + 32, my_pub, 32);
    }

    /* key schedule: prk = HKDF-Extract(0, shared); keys = Expand(prk, label||transcript) */
    memset(zero32, 0, sizeof zero32);
    if (wubu_hkdf_extract(zero32, sizeof zero32, shared, sizeof shared, prk) != 0)
        return WUBU_SC_ARGS;

    uint8_t info[SC_LABEL_LEN + SC_TRANSCRIPT_SZ];
    memcpy(info, SC_LABEL_C2S, SC_LABEL_LEN);
    memcpy(info + SC_LABEL_LEN, s->transcript, SC_TRANSCRIPT_SZ);
    if (wubu_hkdf_expand(prk, info, sizeof info, s->c2s_key, 32) != 0)
        return WUBU_SC_ARGS;
    memcpy(info, SC_LABEL_S2C, SC_LABEL_LEN);
    memcpy(info + SC_LABEL_LEN, s->transcript, SC_TRANSCRIPT_SZ);
    if (wubu_hkdf_expand(prk, info, sizeof info, s->s2c_key, 32) != 0)
        return WUBU_SC_ARGS;

    memset(my_pub, 0, sizeof my_pub);
    memset(shared, 0, sizeof shared);
    memset(prk, 0, sizeof prk);
    memset(zero32, 0, sizeof zero32);
    return WUBU_SC_OK;
}

int wubu_sc_send(wubu_sc *s, const uint8_t *pt, size_t ptlen,
                 uint8_t *ct, size_t *ctlen)
{
    if (!s || !ct || !ctlen || (!pt && ptlen != 0)) return WUBU_SC_ARGS;
    const uint8_t *key = s->is_initiator ? s->c2s_key : s->s2c_key;
    uint8_t nonce[SC_NONCE_SZ], tag[SC_TAG_SZ];
    sc_nonce(nonce, s->out_counter);
    int rc = wubu_chacha20poly1305_encrypt(key, nonce, s->transcript,
                    SC_TRANSCRIPT_SZ, pt, ptlen, ct, tag);
    if (rc != 0) return WUBU_SC_ARGS;
    memcpy(ct + ptlen, tag, SC_TAG_SZ);
    s->out_counter++;
    *ctlen = ptlen + SC_TAG_SZ;
    return WUBU_SC_OK;
}

int wubu_sc_recv(wubu_sc *s, const uint8_t *ct, size_t ctlen,
                 uint8_t *pt, size_t *ptlen)
{
    if (!s || !ctlen || !pt || !ptlen) return WUBU_SC_ARGS;
    if (ctlen < SC_TAG_SZ) return WUBU_SC_DECRYPT;
    size_t ptlen_ = ctlen - SC_TAG_SZ;
    const uint8_t *key = s->is_initiator ? s->s2c_key : s->c2s_key;
    uint8_t nonce[SC_NONCE_SZ], tag[SC_TAG_SZ];
    sc_nonce(nonce, s->in_counter);
    memcpy(tag, ct + ptlen_, SC_TAG_SZ);
    int rc = wubu_chacha20poly1305_decrypt(key, nonce, s->transcript,
                    SC_TRANSCRIPT_SZ, ct, ptlen_, tag, pt);
    if (rc != 0) return WUBU_SC_DECRYPT;   /* tamper/replay/order: do NOT advance */
    s->in_counter++;
    *ptlen = ptlen_;
    return WUBU_SC_OK;
}

int wubu_sc_keys(const wubu_sc *s, uint8_t c2s_key[32], uint8_t s2c_key[32])
{
    if (!s || !c2s_key || !s2c_key) return WUBU_SC_ARGS;
    memcpy(c2s_key, s->c2s_key, 32);
    memcpy(s2c_key, s->s2c_key, 32);
    return WUBU_SC_OK;
}
