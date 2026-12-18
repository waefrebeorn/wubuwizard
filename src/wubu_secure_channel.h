/* wubu_secure_channel.h -- minimal ephemeral-DH secure channel.
 *
 * Two parties exchange ephemeral X25519 public keys; both derive the same
 * shared secret (refusing a low-order/all-zero peer), then derive directional
 * ChaCha20-Poly1305 keys bound to the handshake transcript (TLS 1.3 / Noise
 * inspired: HKDF-Extract(salt=0, ikm=shared) then HKDF-Expand with
 * label||transcript). Records are AEAD-protected with a 96-bit nonce
 * (4 zero bytes || LE64 per-direction counter) and the transcript as AAD.
 *
 * The receiver expects the next counter strictly, so a tampered, replayed or
 * reordered record is rejected (WUBU_SC_DECRYPT) and does not advance the
 * counter. This gives confidentiality + integrity and replay/order rejection.
 *
 * AUTHENTICATION: this primitive resists passive attackers and tampering, and
 * active attackers ONLY IF the ephemeral public keys are authenticated
 * (pre-shared/static keys or a signed binding). An unauthenticated exchange
 * is man-in-the-middle-able. Wire the caller's authentication (or a
 * static-key / Noise-IK handshake) before use against an active adversary.
 */
#ifndef WUBU_SECURE_CHANNEL_H
#define WUBU_SECURE_CHANNEL_H

#include <stdint.h>
#include <stddef.h>

enum {
    WUBU_SC_OK = 0,
    WUBU_SC_ARGS = -1,
    WUBU_SC_LOW_ORDER = -2,   /* peer ephemeral pub gave an all-zero DH: refuse */
    WUBU_SC_DECRYPT = -3      /* AEAD open failed: tamper / replay / wrong key / order */
};

typedef struct wubu_sc {
    uint8_t c2s_key[32];      /* initiator -> responder */
    uint8_t s2c_key[32];      /* responder -> initiator */
    uint8_t transcript[64];   /* initiator_pub || responder_pub (AAD + key binding) */
    int is_initiator;
    uint64_t out_counter;     /* my outbound record counter */
    uint64_t in_counter;      /* my inbound record counter (expected next) */
} wubu_sc;

int wubu_sc_pub(const uint8_t eph_priv[32], uint8_t eph_pub[32]);

int wubu_sc_init(wubu_sc *s, int is_initiator,
                 const uint8_t eph_priv[32], const uint8_t peer_eph_pub[32]);

int wubu_sc_send(wubu_sc *s, const uint8_t *pt, size_t ptlen,
                 uint8_t *ct, size_t *ctlen);   /* ct must hold ptlen+16 */

int wubu_sc_recv(wubu_sc *s, const uint8_t *ct, size_t ctlen,
                 uint8_t *pt, size_t *ptlen);      /* pt must hold ctlen-16 */

/* Export the derived directional keys (testing / integration / inspection). */
int wubu_sc_keys(const wubu_sc *s, uint8_t c2s_key[32], uint8_t s2c_key[32]);

#endif
