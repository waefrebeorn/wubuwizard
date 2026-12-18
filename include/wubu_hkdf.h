/*
 * wubu_hkdf.h -- HKDF (RFC 5869) with SHA-256, C11, freestanding, libc only.
 *
 * HKDF-Extract and HKDF-Expand, plus a one-shot extract-then-expand, built on
 * the existing wubu_sha256 (no new hash, no malloc, no third-party code).
 * SHA-256 only; the SHA-1 vectors in RFC 5869 Appendix A are out of scope
 * (SHA-1 is not used anywhere in the wubuwizard crypto leg).
 *
 * Freestanding C11: no malloc, no hosted APIs.  L must satisfy
 * L <= 255 * 32 (the HKDF-Expand limit for SHA-256).
 */
#ifndef WUBU_HKDF_H
#define WUBU_HKDF_H

#include <stddef.h>
#include <stdint.h>

#define WUBU_HKDF_SHA256_SZ 32u

/* HKDF-Extract: PRK = HMAC-SHA256(salt, IKM).
 * A NULL/zero-length salt is replaced by HashLen (32) zero bytes, per RFC 5869.
 * Returns 0 on success. */
int wubu_hkdf_extract(const uint8_t *salt, size_t salt_len,
                      const uint8_t *ikm, size_t ikm_len,
                      uint8_t prk[WUBU_HKDF_SHA256_SZ]);

/* HKDF-Expand: OKM = first L bytes of HKDF-Expand(PRK, info, L).
 * Returns 0 on success, -1 if L > 255*32 or prk/info are NULL when required. */
int wubu_hkdf_expand(const uint8_t prk[WUBU_HKDF_SHA256_SZ],
                     const uint8_t *info, size_t info_len,
                     uint8_t *okm, size_t L);

/* One-shot HKDF: extract then expand.  Same argument contract as above;
 * returns 0 on success, -1 on invalid L or NULL inputs. */
int wubu_hkdf(const uint8_t *salt, size_t salt_len,
              const uint8_t *ikm, size_t ikm_len,
              const uint8_t *info, size_t info_len,
              uint8_t *okm, size_t L);

#endif /* WUBU_HKDF_H */