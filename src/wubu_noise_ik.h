/* wubu_noise_ik.h -- Noise IK handshake (SHA256/ChaChaPoly/25519) + transport.
 *
 * Implements the Noise IK pattern (noiseprotocol.org) with X25519 DH,
 * ChaCha20-Poly1305 AEAD, and SHA-256/HMAC-SHA256 (HKDF). IK pre-messages the
 * responder's static public key (known to the initiator), so the INITIATOR
 * authenticates the RESPONDER; the handshake mixes ephemeral and static DHs
 * (e, es, s, ss / e, ee, se) into a chaining key and handshake hash, and
 * derives two directional transport CipherStates via Split().
 *
 * The handshake is oracle-gated against the official
 * Noise_IK_25519_ChaChaPoly_SHA256 test vector (noise-c). An impostor without
 * the peer's static private key cannot complete the handshake (wrong static /
 * wrong remote-static is rejected), and transport records are authenticated
 * with counter nonces and the handshake transcript as AAD context (replay /
 * tamper / reorder rejected).
 *
 * Reuses the tree's one-owner primitives: wubu_x25519 (../runtime),
 * wubu_chacha20poly1305, wubu_hkdf (HMAC-SHA256), wubu_sha256. No new crypto.
 */
#ifndef WUBU_NOISE_IK_H
#define WUBU_NOISE_IK_H

#include <stdint.h>
#include <stddef.h>

enum {
    WUBU_NIK_OK = 0,
    WUBU_NIK_ARGS = -1,
    WUBU_NIK_LOW_ORDER = -2,   /* a DH produced an all-zero secret */
    WUBU_NIK_DECRYPT = -3,     /* AEAD open failed (tamper / wrong key / replay) */
    WUBU_NIK_STATE = -4        /* wrong turn or transport not ready */
};

typedef struct wubu_nik {
    /* SymmetricState (handshake) */
    uint8_t ck[32];
    uint8_t h[32];
    uint8_t k[32];
    int has_k;
    uint64_t n;
    /* local / remote keys */
    uint8_t s_priv[32], s_pub[32];
    uint8_t e_priv[32], e_pub[32];
    uint8_t rs[32], re[32];
    int role;                  /* 1 initiator, 0 responder */
    uint64_t msg_done;         /* 0,1,2 (2 == handshake complete / split) */
    /* transport (after Split) */
    uint8_t c1_k[32], c2_k[32];
    uint64_t c1_n, c2_n;
    int transport_ready;
    uint8_t handshake_hash[32];
} wubu_nik;

/* rs = remote static public key (used by the initiator for the IK pre-message;
 * ignored by the responder). prologue may be NULL/0. */
int wubu_nik_init(wubu_nik *h, int is_initiator,
                  const uint8_t s_priv[32], const uint8_t e_priv[32],
                  const uint8_t rs[32],
                  const uint8_t *prologue, size_t prologue_len);

/* Write the next handshake message this role sends (initiator: msg1,
 * responder: msg2). buf must be >= 256 bytes; *buf_len set on success. */
int wubu_nik_write(wubu_nik *h, const uint8_t *payload, size_t payload_len,
                   uint8_t *buf, size_t *buf_len);

/* Read the next handshake message this role receives (responder: msg1,
 * initiator: msg2). On the final message the handshake completes and splits to
 * transport. Returns WUBU_NIK_DECRYPT on AEAD failure (no state advance). */
int wubu_nik_read(wubu_nik *h, const uint8_t *msg, size_t msg_len,
                  uint8_t *payload, size_t *payload_len);

/* Transport (after the handshake completes). Initiator sends with c1 /
 * receives with c2; responder sends with c2 / receives with c1. Nonce is a
 * per-direction counter; AAD empty. */
int wubu_nik_send(wubu_nik *h, const uint8_t *pt, size_t ptlen,
                  uint8_t *ct, size_t *ctlen);      /* ct must hold ptlen+16 */
int wubu_nik_recv(wubu_nik *h, const uint8_t *ct, size_t ctlen,
                  uint8_t *pt, size_t *ptlen);      /* pt must hold ctlen-16 */

int wubu_nik_handshake_hash(const wubu_nik *h, uint8_t out[32]);
int wubu_nik_complete(const wubu_nik *h);
void wubu_nik_zero(wubu_nik *h);

#endif
