/* wubu_noise_ik.c -- see wubu_noise_ik.h. Faithful Noise IK (SHA256/
 * ChaChaPoly/25519): SymmetricState (ck/h/k/n), MixKey=HKDF(ck,input,2) with
 * salt=ck, MixHash, EncryptAndHash/DecryptAndHash (AAD=h, nonce=4zero||LE64(n)),
 * Split (transport keys HKDF(ck,empty,2)), and the two IK messages per role,
 * using the spec's per-role token/DH rules. Reuses the tree's primitives. */
#include "wubu_noise_ik.h"
#include "wubu_x25519.h"
#include "wubu_hkdf.h"
#include "wubu_chacha20poly1305.h"
#include "wubu_sha256.h"
#include <string.h>

#define WUBU_NIK_PROTO "Noise_IK_25519_ChaChaPoly_SHA256"   /* 32 bytes == HASHLEN */
#define WUBU_NIK_HLEN 32
#define WUBU_NIK_TAG 16
#define WUBU_NIK_NONCE 12

static const uint8_t WUBU_NIK_BASEPOINT[32] = { 9 };  /* u=9 LE, rest zero */
static const uint8_t WUBU_NIK_EMPTY[1] = { 0 };

static void cn_nonce(uint8_t nonce[WUBU_NIK_NONCE], uint64_t n)
{
    memset(nonce, 0, 4);
    for (int i = 0; i < 8; i++) nonce[4 + i] = (uint8_t)(n >> (8 * i));
}

/* HKDF(ck, ikm, 2) -> 64 bytes (ck = out[0:32], k = out[32:64]) */
static void hkdf2(const uint8_t ck[32], const uint8_t *ikm, size_t ikm_len, uint8_t out64[64])
{
    uint8_t prk[32];
    const uint8_t *ikm_p = ikm ? ikm : WUBU_NIK_EMPTY;
    wubu_hkdf_extract(ck, 32, ikm_p, ikm_len, prk);
    wubu_hkdf_expand(prk, WUBU_NIK_EMPTY, 0, out64, 64);
    memset(prk, 0, sizeof prk);
}

static int dh(uint8_t out[32], const uint8_t priv[32], const uint8_t pub[32])
{
    return (wubu_x25519(out, priv, pub) == WUBU_X25519_OK) ? 0 : -1;
}

static void mix_key(wubu_nik *h, const uint8_t input[32])
{
    uint8_t t[64];
    hkdf2(h->ck, input, 32, t);
    memcpy(h->ck, t, 32);
    memcpy(h->k, t + 32, 32);
    h->has_k = 1;
    h->n = 0;
    memset(t, 0, sizeof t);
}

static void mix_hash(wubu_nik *h, const uint8_t *data, size_t len)
{
    uint8_t nh[32];
    wubu_sha256_ctx c;
    wubu_sha256_init(&c);
    wubu_sha256_update(&c, h->h, 32);
    wubu_sha256_update(&c, data, len);
    wubu_sha256_final(&c, nh);
    memcpy(h->h, nh, 32);
    memset(nh, 0, sizeof nh);
}

/* append EncryptAndHash(pt) -> ct||tag, mix_hash(ct||tag), n++; returns new offset or -1 */
static int encrypt_and_hash(wubu_nik *h, const uint8_t *pt, size_t ptlen,
                            uint8_t *buf, size_t off)
{
    if (!h->has_k) {                 /* cleartext (k empty): ciphertext == plaintext */
        memcpy(buf + off, pt, ptlen);
        mix_hash(h, buf + off, ptlen);
        return (int)(off + ptlen);
    }
    uint8_t nonce[WUBU_NIK_NONCE], tag[WUBU_NIK_TAG], ct[512];
    cn_nonce(nonce, h->n);
    if (wubu_chacha20poly1305_encrypt(h->k, nonce, h->h, WUBU_NIK_HLEN,
                                     pt, ptlen, ct, tag) != 0)
        return -1;
    memcpy(buf + off, ct, ptlen);
    memcpy(buf + off + ptlen, tag, WUBU_NIK_TAG);
    mix_hash(h, buf + off, ptlen + WUBU_NIK_TAG);
    h->n++;
    return (int)(off + ptlen + WUBU_NIK_TAG);
}

/* decrypt_and_hash(msg ct||tag at msg, msglen) -> pt; mixes ct||tag, n++ on success.
 * returns consumed length (msglen) or -1. */
static int decrypt_and_hash(wubu_nik *h, const uint8_t *msg, size_t msglen,
                            uint8_t *pt, size_t *ptlen)
{
    if (!h->has_k) {
        memcpy(pt, msg, msglen);
        mix_hash(h, msg, msglen);
        *ptlen = msglen;
        return (int)msglen;
    }
    if (msglen < WUBU_NIK_TAG) return -1;
    size_t clen = msglen - WUBU_NIK_TAG;
    uint8_t nonce[WUBU_NIK_NONCE], tag[WUBU_NIK_TAG];
    cn_nonce(nonce, h->n);
    memcpy(tag, msg + clen, WUBU_NIK_TAG);
    if (wubu_chacha20poly1305_decrypt(h->k, nonce, h->h, WUBU_NIK_HLEN,
                                     msg, clen, tag, pt) != 0)
        return -1;                    /* do not advance n */
    mix_hash(h, msg, msglen);
    h->n++;
    *ptlen = clen;
    return (int)msglen;
}

static int write_msg1_init(wubu_nik *h, const uint8_t *payload, size_t plen,
                           uint8_t *buf, size_t *buflen)
{
    size_t off = 0;
    memcpy(buf + off, h->e_pub, 32); off += 32; mix_hash(h, h->e_pub, 32);   /* e */
    { uint8_t d[32]; if (dh(d, h->e_priv, h->rs) != 0) return -1; mix_key(h, d); memset(d, 0, 32); } /* es */
    off = (size_t)encrypt_and_hash(h, h->s_pub, 32, buf, off); if ((long)off < 0) return -1; /* s */
    { uint8_t d[32]; if (dh(d, h->s_priv, h->rs) != 0) return -1; mix_key(h, d); memset(d, 0, 32); } /* ss */
    off = (size_t)encrypt_and_hash(h, payload, plen, buf, off); if ((long)off < 0) return -1;
    *buflen = off;
    return 0;
}

static int write_msg2_resp(wubu_nik *h, const uint8_t *payload, size_t plen,
                           uint8_t *buf, size_t *buflen)
{
    size_t off = 0;
    memcpy(buf + off, h->e_pub, 32); off += 32; mix_hash(h, h->e_pub, 32);   /* e */
    { uint8_t d[32]; if (dh(d, h->e_priv, h->re) != 0) return -1; mix_key(h, d); memset(d, 0, 32); } /* ee */
    { uint8_t d[32]; if (dh(d, h->e_priv, h->rs) != 0) return -1; mix_key(h, d); memset(d, 0, 32); } /* se (writer responder = DH(e,rs)) */
    off = (size_t)encrypt_and_hash(h, payload, plen, buf, off); if ((long)off < 0) return -1;
    *buflen = off;
    return 0;
}

static int read_msg1_resp(wubu_nik *h, const uint8_t *msg, size_t msglen,
                          uint8_t *payload, size_t *payloadlen)
{
    size_t off = 0;
    if (msglen - off < 32) return -1;
    memcpy(h->re, msg + off, 32); off += 32; mix_hash(h, h->re, 32);          /* e */
    { uint8_t d[32]; if (dh(d, h->s_priv, h->re) != 0) return -1; mix_key(h, d); memset(d, 0, 32); } /* es */
    if (msglen - off < 32 + WUBU_NIK_TAG) return -1;
    {
        size_t rs_len = 0;
        if (decrypt_and_hash(h, msg + off, 32 + WUBU_NIK_TAG, h->rs, &rs_len) < 0)
            return -1;
        if (rs_len != 32) return -1;
    }
    off += 32 + WUBU_NIK_TAG;
    { uint8_t d[32]; if (dh(d, h->s_priv, h->rs) != 0) return -1; mix_key(h, d); memset(d, 0, 32); } /* ss */
    if (decrypt_and_hash(h, msg + off, msglen - off, payload, payloadlen) < 0)
        return -1;
    return 0;
}

static int read_msg2_init(wubu_nik *h, const uint8_t *msg, size_t msglen,
                          uint8_t *payload, size_t *payloadlen)
{
    size_t off = 0;
    if (msglen - off < 32) return -1;
    memcpy(h->re, msg + off, 32); off += 32; mix_hash(h, h->re, 32);          /* e */
    { uint8_t d[32]; if (dh(d, h->e_priv, h->re) != 0) return -1; mix_key(h, d); memset(d, 0, 32); } /* ee */
    { uint8_t d[32]; if (dh(d, h->s_priv, h->re) != 0) return -1; mix_key(h, d); memset(d, 0, 32); } /* se (reader init = DH(s,re)) */
    if (decrypt_and_hash(h, msg + off, msglen - off, payload, payloadlen) < 0)
        return -1;
    return 0;
}

static void nik_split(wubu_nik *h)
{
    uint8_t t[64];
    hkdf2(h->ck, NULL, 0, t);        /* Split: HKDF(ck, empty, 2) */
    memcpy(h->c1_k, t, 32);
    memcpy(h->c2_k, t + 32, 32);
    h->c1_n = h->c2_n = 0;
    memcpy(h->handshake_hash, h->h, 32);
    h->transport_ready = 1;
    memset(t, 0, sizeof t);
}

int wubu_nik_init(wubu_nik *h, int is_initiator,
                  const uint8_t s_priv[32], const uint8_t e_priv[32],
                  const uint8_t rs[32],
                  const uint8_t *prologue, size_t prologue_len)
{
    if (!h || !s_priv || !e_priv) return WUBU_NIK_ARGS;
    memset(h, 0, sizeof *h);
    h->role = is_initiator ? 1 : 0;
    memcpy(h->s_priv, s_priv, 32);
    memcpy(h->e_priv, e_priv, 32);
    if (wubu_x25519(h->s_pub, s_priv, WUBU_NIK_BASEPOINT) != WUBU_X25519_OK) return WUBU_NIK_LOW_ORDER;
    if (wubu_x25519(h->e_pub, e_priv, WUBU_NIK_BASEPOINT) != WUBU_X25519_OK) return WUBU_NIK_LOW_ORDER;
    if (is_initiator && rs) memcpy(h->rs, rs, 32);

    /* InitializeSymmetric(protocol_name): 32-byte name == HASHLEN */
    memcpy(h->h, WUBU_NIK_PROTO, WUBU_NIK_HLEN);
    memcpy(h->ck, h->h, WUBU_NIK_HLEN);
    h->has_k = 0; h->n = 0;
    if (prologue_len) mix_hash(h, prologue, prologue_len);
    /* pre-message `<- s`: the responder static public key, mixed by BOTH
     * parties in Initialize (spec 5.3). The initiator has it as the rs
     * parameter; the responder mixes its own static public key (== rs). */
    if (is_initiator) { if (rs) mix_hash(h, rs, 32); }
    else mix_hash(h, h->s_pub, 32);
    return WUBU_NIK_OK;
}

int wubu_nik_write(wubu_nik *h, const uint8_t *payload, size_t payload_len,
                   uint8_t *buf, size_t *buf_len)
{
    if (!h || !buf || !buf_len || (!payload && payload_len != 0)) return WUBU_NIK_ARGS;
    int rc;
    if (h->role == 1 && h->msg_done == 0) rc = write_msg1_init(h, payload, payload_len, buf, buf_len);
    else if (h->role == 0 && h->msg_done == 1) rc = write_msg2_resp(h, payload, payload_len, buf, buf_len);
    else return WUBU_NIK_STATE;
    if (rc != 0) return WUBU_NIK_LOW_ORDER;
    h->msg_done++;
    if (h->msg_done == 2) nik_split(h);
    return WUBU_NIK_OK;
}

int wubu_nik_read(wubu_nik *h, const uint8_t *msg, size_t msg_len,
                  uint8_t *payload, size_t *payload_len)
{
    if (!h || !msg || !payload_len || (!msg && msg_len != 0)) return WUBU_NIK_ARGS;
    int rc;
    if (h->role == 0 && h->msg_done == 0) rc = read_msg1_resp(h, msg, msg_len, payload, payload_len);
    else if (h->role == 1 && h->msg_done == 1) rc = read_msg2_init(h, msg, msg_len, payload, payload_len);
    else return WUBU_NIK_STATE;
    if (rc != 0) return WUBU_NIK_DECRYPT;
    h->msg_done++;
    if (h->msg_done == 2) nik_split(h);
    return WUBU_NIK_OK;
}

int wubu_nik_send(wubu_nik *h, const uint8_t *pt, size_t ptlen,
                  uint8_t *ct, size_t *ctlen)
{
    if (!h || !ct || !ctlen || (!pt && ptlen != 0) || !h->transport_ready) return WUBU_NIK_STATE;
    uint8_t *k = h->role ? h->c1_k : h->c2_k;          /* init sends c1, resp sends c2 */
    uint64_t *n = h->role ? &h->c1_n : &h->c2_n;
    uint8_t nonce[WUBU_NIK_NONCE], tag[WUBU_NIK_TAG];
    cn_nonce(nonce, *n);
    if (wubu_chacha20poly1305_encrypt(k, nonce, NULL, 0, pt, ptlen, ct, tag) != 0)
        return WUBU_NIK_ARGS;
    memcpy(ct + ptlen, tag, WUBU_NIK_TAG);
    (*n)++;
    *ctlen = ptlen + WUBU_NIK_TAG;
    return WUBU_NIK_OK;
}

int wubu_nik_recv(wubu_nik *h, const uint8_t *ct, size_t ctlen,
                  uint8_t *pt, size_t *ptlen)
{
    if (!h || !ctlen || !pt || !ptlen || !h->transport_ready) return WUBU_NIK_STATE;
    if (ctlen < WUBU_NIK_TAG) return WUBU_NIK_DECRYPT;
    uint8_t *k = h->role ? h->c2_k : h->c1_k;          /* init recv c2, resp recv c1 */
    uint64_t *n = h->role ? &h->c2_n : &h->c1_n;
    size_t clen = ctlen - WUBU_NIK_TAG;
    uint8_t nonce[WUBU_NIK_NONCE], tag[WUBU_NIK_TAG];
    cn_nonce(nonce, *n);
    memcpy(tag, ct + clen, WUBU_NIK_TAG);
    if (wubu_chacha20poly1305_decrypt(k, nonce, NULL, 0, ct, clen, tag, pt) != 0)
        return WUBU_NIK_DECRYPT;                   /* no counter advance on failure */
    (*n)++;
    *ptlen = clen;
    return WUBU_NIK_OK;
}

int wubu_nik_handshake_hash(const wubu_nik *h, uint8_t out[32])
{
    if (!h || !out) return WUBU_NIK_ARGS;
    memcpy(out, h->handshake_hash, 32);
    return WUBU_NIK_OK;
}

int wubu_nik_complete(const wubu_nik *h)
{
    return h ? h->transport_ready : 0;
}

void wubu_nik_zero(wubu_nik *h)
{
    if (h) memset(h, 0, sizeof *h);
}
