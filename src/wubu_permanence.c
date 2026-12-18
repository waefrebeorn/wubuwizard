/*
 * wubu_permanence.c -- append-only permanence manifest, C11, libc only.
 *
 * Chain rule (see wubu_permanence.h):
 *   head_0 = SHA-256("wubu-permanence/v1")
 *   head_i = SHA-256(head_{i-1} || entry_sha_i || u64le(length_i) || kind_i)
 *
 * No allocation, no hosted APIs.  The record is a fixed 73-byte stack
 * buffer: 32 (prev head) + 32 (entry sha) + 8 (little-endian length) + 1
 * (kind).  Lengths are written little-endian so the encoding is
 * independent of the host byte order.
 */
#include "wubu_permanence.h"

#include "wubu_sha256.h"

#include <string.h>

#define WUBU_PERMANENCE_RECORD_SZ \
    (WUBU_PERMANENCE_DIGEST_SZ * 2u + sizeof(uint64_t) + 1u)

static int kind_valid(uint8_t kind)
{
    return kind <= WUBU_PERMANENCE_KIND_OTHER;
}

int wubu_permanence_seed(uint8_t out[WUBU_PERMANENCE_DIGEST_SZ])
{
    static const char domain[] = "wubu-permanence/v1";
    if (!out) return -1;
    return wubu_sha256(domain, sizeof domain - 1u, out);
}

int wubu_permanence_init(wubu_permanence_ctx *ctx)
{
    if (!ctx) return -1;
    if (wubu_permanence_seed(ctx->head) != 0) return -1;
    ctx->count = 0;
    return 0;
}

int wubu_permanence_update(wubu_permanence_ctx *ctx,
                           const uint8_t entry_sha[WUBU_PERMANENCE_DIGEST_SZ],
                           uint64_t entry_length, uint8_t kind)
{
    uint8_t record[WUBU_PERMANENCE_RECORD_SZ];

    if (!ctx || !entry_sha || !kind_valid(kind)) return -1;

    /* prev head (32) || entry sha (32) || length LE (8) || kind (1) */
    memcpy(record, ctx->head, WUBU_PERMANENCE_DIGEST_SZ);
    memcpy(record + WUBU_PERMANENCE_DIGEST_SZ, entry_sha,
           WUBU_PERMANENCE_DIGEST_SZ);
    for (size_t i = 0; i < sizeof(uint64_t); i++)
        record[WUBU_PERMANENCE_DIGEST_SZ * 2u + i] =
            (uint8_t)(entry_length >> (8u * i));
    record[WUBU_PERMANENCE_RECORD_SZ - 1u] = kind;

    if (wubu_sha256(record, sizeof record, ctx->head) != 0) return -1;
    ctx->count++;
    return 0;
}

int wubu_permanence_head(const wubu_permanence_ctx *ctx,
                         uint8_t out[WUBU_PERMANENCE_DIGEST_SZ])
{
    if (!ctx || !out) return -1;
    memcpy(out, ctx->head, WUBU_PERMANENCE_DIGEST_SZ);
    return 0;
}

int wubu_permanence_chain(const wubu_permanence_entry *entries, size_t count,
                          uint8_t out_head[WUBU_PERMANENCE_DIGEST_SZ])
{
    wubu_permanence_ctx ctx;

    if (!out_head) return -1;
    if (count && !entries) return -1;
    if (wubu_permanence_init(&ctx) != 0) return -1;

    for (size_t i = 0; i < count; i++) {
        if (wubu_permanence_update(&ctx, entries[i].sha, entries[i].length,
                                   entries[i].kind) != 0)
            return -1;
    }
    return wubu_permanence_head(&ctx, out_head);
}

int wubu_permanence_verify(const wubu_permanence_entry *entries, size_t count,
                           const uint8_t head[WUBU_PERMANENCE_DIGEST_SZ])
{
    wubu_permanence_ctx ctx;

    if (!head || (count && !entries)) return -1;
    if (wubu_permanence_init(&ctx) != 0) return -1;

    for (size_t i = 0; i < count; i++) {
        if (wubu_permanence_update(&ctx, entries[i].sha, entries[i].length,
                                   entries[i].kind) != 0)
            return -1;
    }
    return memcmp(ctx.head, head, WUBU_PERMANENCE_DIGEST_SZ) == 0 ? 0 : -1;
}