/*
 * wubu_permanence.h -- append-only permanence manifest for the swarm, C11.
 *
 * A permanence manifest binds a set of model artifacts (each a content
 * digest, a byte length, and a kind) to an immutable head hash.  Entry i
 * is chained as
 *
 *     record_i = SHA-256( head_{i-1} || entry_sha_i || u64le(length_i) || kind_i )
 *     head_i   = record_i
 *     head_0   = SHA-256("wubu-permanence/v1")        (the genesis anchor)
 *
 * so the head is a commitment to the whole ordered list: changing any
 * digest, length, kind, position, or count changes the head, and a
 * verifier can detect truncation by recomputing the chain and comparing.
 * This is the metadata leg behind DePIN permanence claims (the artifact
 * set a provider pins and serves), not a proof-of-storage or a consensus
 * vote; it is a tamper-evident hash chain, nothing stronger.
 *
 * Freestanding C11: no malloc, no hosted APIs.  Uses wubu_sha256 (EG-131).
 */
#ifndef WUBU_PERMANENCE_H
#define WUBU_PERMANENCE_H

#include <stddef.h>
#include <stdint.h>

#define WUBU_PERMANENCE_DIGEST_SZ 32u

/* Artifact kinds.  Unknown kinds are rejected by update/verify so a
 * manifest can never silently carry an untyped entry. */
#define WUBU_PERMANENCE_KIND_WEIGHTS 0u
#define WUBU_PERMANENCE_KIND_TOKENIZER 1u
#define WUBU_PERMANENCE_KIND_CONFIG 2u
#define WUBU_PERMANENCE_KIND_OTHER 3u

typedef struct wubu_permanence_entry {
    uint8_t sha[WUBU_PERMANENCE_DIGEST_SZ]; /* content digest */
    uint64_t length;                             /* artifact size in bytes */
    uint8_t kind;                                /* WUBU_PERMANENCE_KIND_* */
} wubu_permanence_entry;

typedef struct wubu_permanence_ctx {
    uint8_t head[WUBU_PERMANENCE_DIGEST_SZ]; /* current chain head */
    uint64_t count;                         /* entries appended */
} wubu_permanence_ctx;

/* Genesis anchor: SHA-256("wubu-permanence/v1").  Returns 0. */
int wubu_permanence_seed(uint8_t out[WUBU_PERMANENCE_DIGEST_SZ]);

/* Start an empty chain (head = seed, count = 0).  Returns 0. */
int wubu_permanence_init(wubu_permanence_ctx *ctx);

/* Append one entry and advance the head.  Rejects a null entry_sha, an
 * invalid kind, or a null ctx; returns 0 on success, -1 otherwise. */
int wubu_permanence_update(wubu_permanence_ctx *ctx,
                           const uint8_t entry_sha[WUBU_PERMANENCE_DIGEST_SZ],
                           uint64_t entry_length, uint8_t kind);

/* Copy the current head.  Returns 0. */
int wubu_permanence_head(const wubu_permanence_ctx *ctx,
                         uint8_t out[WUBU_PERMANENCE_DIGEST_SZ]);

/* Recompute the chain from the genesis anchor and compare to head.
 * Returns 0 iff the ordered entries hash to head (and every kind is
 * valid); -1 on null args, an invalid kind, or any mismatch/tamper. */
int wubu_permanence_verify(const wubu_permanence_entry *entries, size_t count,
                           const uint8_t head[WUBU_PERMANENCE_DIGEST_SZ]);

/* Convenience: hash the whole list in one call.  Returns 0 and writes the
 * head, or -1 on null/invalid input. */
int wubu_permanence_chain(const wubu_permanence_entry *entries, size_t count,
                          uint8_t out_head[WUBU_PERMANENCE_DIGEST_SZ]);

#endif /* WUBU_PERMANENCE_H */